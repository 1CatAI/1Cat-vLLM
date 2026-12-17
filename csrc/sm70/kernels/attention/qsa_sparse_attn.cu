// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Attention: Qwen4 QSA Sparse Paged Attention + Indexer
// Helpers. Attends over topk_pages [num_tokens, topk_num_pages] logical KV
// pages with strict causal masking (kv_pos <= query_positions[t] && kv_pos <
// seq_lens[seq]). Supports FP16, INT8 per-token-head (#1740), and FP8 E4M3 KV
// codecs; specialized GQA-cooperative zero-spill kernels for head_dim = 256 /
// 128 / 64 + general fallback. STRICT HYGIENE: Zero Torch / ATen / c10 / Python
// headers. Zero env-var lookups. Zero local-memory stack spills (LOCAL == 0,
// STACK == 0), regs <= 128 on SM70.


#include "qsa_common.cuh"
#include "tq4_nc_common.cuh"

namespace {

// ============================================================================
// Explicit Register Vectors (NO arrays -> guaranteed LOCAL == 0 on SM70!)
// ============================================================================

template <int kElems>
struct QsaRegVec;

template <>
struct QsaRegVec<2> {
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
    const half2 h = __ldg(reinterpret_cast<const half2*>(ptr));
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

  __device__ __forceinline__ float dot(const QsaRegVec<2>& o) const {
    return fmaf(v0, o.v0, v1 * o.v1);
  }

  __device__ __forceinline__ void fma_into(float p, const QsaRegVec<2>& v) {
    v0 = fmaf(p, v.v0, v0);
    v1 = fmaf(p, v.v1, v1);
  }

  __device__ __forceinline__ void store_half(__half* ptr, float inv_l) const {
    *reinterpret_cast<half2*>(ptr) = __floats2half2_rn(v0 * inv_l, v1 * inv_l);
  }

  __device__ __forceinline__ void store_fp32(float* ptr, float inv_l) const {
    ptr[0] = v0 * inv_l;
    ptr[1] = v1 * inv_l;
  }

  __device__ __forceinline__ void load_fp32(const float* ptr) {
    v0 = __ldg(ptr + 0);
    v1 = __ldg(ptr + 1);
  }
};

template <>
struct QsaRegVec<4> {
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
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(ptr));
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
      v0 = static_cast<float>(static_cast<int8_t>(packed & 0xFFu)) * kv_scale;
      v1 = static_cast<float>(static_cast<int8_t>((packed >> 8) & 0xFFu)) *
           kv_scale;
      v2 = static_cast<float>(static_cast<int8_t>((packed >> 16) & 0xFFu)) *
           kv_scale;
      v3 = static_cast<float>(static_cast<int8_t>((packed >> 24) & 0xFFu)) *
           kv_scale;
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

  __device__ __forceinline__ float dot(const QsaRegVec<4>& o) const {
    return fmaf(v0, o.v0, fmaf(v1, o.v1, fmaf(v2, o.v2, v3 * o.v3)));
  }

  __device__ __forceinline__ void fma_into(float p, const QsaRegVec<4>& v) {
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

  __device__ __forceinline__ void load_fp32(const float* ptr) {
    const float4 r = __ldg(reinterpret_cast<const float4*>(ptr));
    v0 = r.x;
    v1 = r.y;
    v2 = r.z;
    v3 = r.w;
  }
};

template <>
struct QsaRegVec<8> {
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
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(ptr));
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
      const uint32_t lo = packed.x;
      const uint32_t hi = packed.y;
      v0 = static_cast<float>(static_cast<int8_t>(lo & 0xFFu)) * kv_scale;
      v1 =
          static_cast<float>(static_cast<int8_t>((lo >> 8) & 0xFFu)) * kv_scale;
      v2 = static_cast<float>(static_cast<int8_t>((lo >> 16) & 0xFFu)) *
           kv_scale;
      v3 = static_cast<float>(static_cast<int8_t>((lo >> 24) & 0xFFu)) *
           kv_scale;
      v4 = static_cast<float>(static_cast<int8_t>(hi & 0xFFu)) * kv_scale;
      v5 =
          static_cast<float>(static_cast<int8_t>((hi >> 8) & 0xFFu)) * kv_scale;
      v6 = static_cast<float>(static_cast<int8_t>((hi >> 16) & 0xFFu)) *
           kv_scale;
      v7 = static_cast<float>(static_cast<int8_t>((hi >> 24) & 0xFFu)) *
           kv_scale;
    } else if constexpr (kCodec == ONECAT_KV_TQ4_NC) {
      const uint32_t packed = __ldg(reinterpret_cast<const uint32_t*>(
          static_cast<const uint8_t*>(base) + (elem_off >> 1)));
      onecat::tq4::decode8_rot_f32(packed, kv_scale, v0, v1, v2, v3, v4, v5, v6,
                                   v7);
    } else {
      const uint2 packed = __ldg(reinterpret_cast<const uint2*>(
          static_cast<const uint8_t*>(base) + elem_off));
      const uint32_t lo = packed.x;
      const uint32_t hi = packed.y;
      v0 = fp8_e4m3fn_to_f32(static_cast<uint8_t>(lo & 0xFFu)) * kv_scale;
      v1 =
          fp8_e4m3fn_to_f32(static_cast<uint8_t>((lo >> 8) & 0xFFu)) * kv_scale;
      v2 = fp8_e4m3fn_to_f32(static_cast<uint8_t>((lo >> 16) & 0xFFu)) *
           kv_scale;
      v3 = fp8_e4m3fn_to_f32(static_cast<uint8_t>((lo >> 24) & 0xFFu)) *
           kv_scale;
      v4 = fp8_e4m3fn_to_f32(static_cast<uint8_t>(hi & 0xFFu)) * kv_scale;
      v5 =
          fp8_e4m3fn_to_f32(static_cast<uint8_t>((hi >> 8) & 0xFFu)) * kv_scale;
      v6 = fp8_e4m3fn_to_f32(static_cast<uint8_t>((hi >> 16) & 0xFFu)) *
           kv_scale;
      v7 = fp8_e4m3fn_to_f32(static_cast<uint8_t>((hi >> 24) & 0xFFu)) *
           kv_scale;
    }
  }

  __device__ __forceinline__ float dot(const QsaRegVec<8>& o) const {
    float s = fmaf(v0, o.v0, fmaf(v1, o.v1, fmaf(v2, o.v2, v3 * o.v3)));
    s = fmaf(v4, o.v4, fmaf(v5, o.v5, fmaf(v6, o.v6, fmaf(v7, o.v7, s))));
    return s;
  }

  __device__ __forceinline__ void fma_into(float p, const QsaRegVec<8>& v) {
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

  __device__ __forceinline__ void load_fp32(const float* ptr) {
    const float4 lo = __ldg(reinterpret_cast<const float4*>(ptr));
    const float4 hi = __ldg(reinterpret_cast<const float4*>(ptr + 4));
    v0 = lo.x;
    v1 = lo.y;
    v2 = lo.z;
    v3 = lo.w;
    v4 = hi.x;
    v5 = hi.y;
    v6 = hi.z;
    v7 = hi.w;
  }
};

// ============================================================================
// 1A. GQA-Cooperative Split-K QSA Sparse Paged Attention (head_dim =
// 64/128/256)
//     Grid: (num_kv_heads * q_groups_per_kv, num_tokens, num_splits)
//     4 warps/CTA -> each warp handles one distinct q_head sharing the SAME KV
//     head! Zero SMEM merge, L1 broadcast across 4 Q heads (4x less HBM KV
//     traffic!), LOCAL == 0, regs ~ 64 (well under 128).
// ============================================================================

template <int kHeadDim, OnecatKvCodec kCodec>
__global__ __launch_bounds__(128, 4) void qsa_sparse_gqa_splitk_kernel(
    const __half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ topk_pages,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_positions, __half* __restrict__ output,
    float* __restrict__ partial_out, float* __restrict__ partial_m,
    float* __restrict__ partial_l, int32_t num_seqs, int32_t num_tokens,
    int32_t topk_num_pages, int32_t max_blocks_per_seq, int32_t num_q_heads,
    int32_t num_kv_heads, int32_t block_size, float softmax_scale,
    int32_t num_splits) {
  constexpr int kElems = kHeadDim / 32;

  const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  const int32_t gqa_ratio = num_q_heads / num_kv_heads;
  const int32_t groups_per_kv = (gqa_ratio + 3) >> 2;
  const int32_t group_linear = static_cast<int32_t>(blockIdx.y);
  const int32_t kv_head = group_linear / groups_per_kv;
  const int32_t sub_group = group_linear - kv_head * groups_per_kv;
  const int32_t q_local_in_kv = sub_group * 4 + warp;
  if (kv_head >= num_kv_heads || q_local_in_kv >= gqa_ratio) {
    return;
  }
  const int32_t q_head = kv_head * gqa_ratio + q_local_in_kv;
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t split = static_cast<int32_t>(blockIdx.z);
  if (tok >= num_tokens || split >= num_splits) {
    return;
  }

  const int32_t seq = __ldg(token_to_seq + tok);
  const int32_t q_pos = __ldg(query_positions + tok);
  const int32_t seq_len =
      (seq >= 0 && seq < num_seqs) ? __ldg(seq_lens + seq) : 0;
  const int32_t max_valid_pos = (q_pos + 1 < seq_len) ? (q_pos + 1) : seq_len;

  const int32_t pages_per_split =
      (topk_num_pages + num_splits - 1) / num_splits;
  const int32_t p_start = split * pages_per_split;
  const int32_t p_end = (p_start + pages_per_split < topk_num_pages)
                            ? (p_start + pages_per_split)
                            : topk_num_pages;

  QsaRegVec<kElems> q_reg;
  q_reg.load_half(
      q + (static_cast<int64_t>(tok) * num_q_heads + q_head) * kHeadDim +
      lane * kElems);
  q_reg.scale(softmax_scale);
  if constexpr (kCodec == ONECAT_KV_TQ4_NC && kElems == 8) {
    onecat::tq4::h8_reg_norm(q_reg.v0, q_reg.v1, q_reg.v2, q_reg.v3, q_reg.v4,
                             q_reg.v5, q_reg.v6, q_reg.v7);
  }

  QsaRegVec<kElems> o_reg;
  o_reg.zero();
  float m_val = -FLT_MAX;
  float l_val = 0.0f;

  if (seq >= 0 && seq < num_seqs && max_valid_pos > 0 && p_start < p_end) {
    const int32_t* seq_bt =
        block_table + static_cast<int64_t>(seq) * max_blocks_per_seq;
    const int32_t* tok_pages =
        topk_pages + static_cast<int64_t>(tok) * topk_num_pages;

    for (int32_t p = p_start; p < p_end; ++p) {
      const int32_t logical_page = __ldg(tok_pages + p);
      if (logical_page < 0 || logical_page >= max_blocks_per_seq) {
        continue;
      }
      const int32_t page_pos_base = logical_page * block_size;
      if (page_pos_base >= max_valid_pos) {
        continue;
      }
      const int32_t phys_block = __ldg(seq_bt + logical_page);
      if (phys_block < 0) {
        continue;
      }
      int32_t limit_off = max_valid_pos - page_pos_base;
      if (limit_off > block_size) {
        limit_off = block_size;
      }

      const int64_t block_tok_base =
          static_cast<int64_t>(phys_block) * block_size;
      for (int32_t off = 0; off < limit_off; ++off) {
        const int64_t kv_tok_head =
            (block_tok_base + off) * num_kv_heads + kv_head;
        const int64_t kv_elem_off = kv_tok_head * kHeadDim + lane * kElems;

        float ks = 1.0f;
        float vs = 1.0f;
        if constexpr (kCodec != ONECAT_KV_FP16) {
          ks = __ldg(k_scales + kv_tok_head);
          vs = __ldg(v_scales + kv_tok_head);
        }

        QsaRegVec<kElems> kv_reg;
        kv_reg.template load_kv<kCodec>(k_cache, kv_elem_off, ks);
        const float score = warp_reduce_sum(q_reg.dot(kv_reg));

        const float m_new = fmaxf(m_val, score);
        const float exp_old = (l_val > 0.0f) ? __expf(m_val - m_new) : 0.0f;
        const float p_w = __expf(score - m_new);
        o_reg.scale(exp_old);

        kv_reg.template load_kv<kCodec>(v_cache, kv_elem_off, vs);
        o_reg.fma_into(p_w, kv_reg);
        l_val = fmaf(l_val, exp_old, p_w);
        m_val = m_new;
      }
    }
  }

  if (num_splits == 1) {
    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    if constexpr (kCodec == ONECAT_KV_TQ4_NC && kElems == 8) {
      onecat::tq4::h8_reg_norm(o_reg.v0, o_reg.v1, o_reg.v2, o_reg.v3, o_reg.v4,
                               o_reg.v5, o_reg.v6, o_reg.v7);
    }
    o_reg.store_half(
        output + (static_cast<int64_t>(tok) * num_q_heads + q_head) * kHeadDim +
            lane * kElems,
        inv_l);
  } else {
    const int64_t slot_idx =
        (static_cast<int64_t>(tok) * num_q_heads + q_head) * num_splits + split;
    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    o_reg.store_fp32(partial_out + slot_idx * kHeadDim + lane * kElems, inv_l);
    if (lane == 0) {
      partial_m[slot_idx] = (l_val > 0.0f) ? m_val : -FLT_MAX;
      partial_l[slot_idx] = l_val;
    }
  }
}

// High-throughput Page-16 Cooperative SMEM QSA Sparse Kernel (head_dim=256,
// FP16, block_size=16, gqa%4==0):
//   - Lockstep 128-thread vectorized uint4 load of K+V page ONCE into SMEM (4x
//     fewer KV HBM reads!)
//   - Optional runtime `min_sparse_kv_len` early-exit (for CUDA Graph short
//     contexts handled by qsa_dense_g4_m8_w8_kernel!) and optional fused
//     `q_gate` sigmoid epilogue.
//   - LOCAL == 0, STACK == 0, regs <= 72!
__device__ __forceinline__ uint4 apply_gate_u4(float v0, float v1, float v2,
                                               float v3, float v4, float v5,
                                               float v6, float v7, float inv_l,
                                               const __half* gate_ptr) {
  float o0 = v0 * inv_l, o1 = v1 * inv_l, o2 = v2 * inv_l, o3 = v3 * inv_l;
  float o4 = v4 * inv_l, o5 = v5 * inv_l, o6 = v6 * inv_l, o7 = v7 * inv_l;
  if (gate_ptr != nullptr) {
    const uint4 gr = __ldg(reinterpret_cast<const uint4*>(gate_ptr));
    const half2 g01 = *reinterpret_cast<const half2*>(&gr.x);
    const half2 g23 = *reinterpret_cast<const half2*>(&gr.y);
    const half2 g45 = *reinterpret_cast<const half2*>(&gr.z);
    const half2 g67 = *reinterpret_cast<const half2*>(&gr.w);
    o0 = __half2float(__float2half_rn(o0)) / (1.0f + __expf(-__low2float(g01)));
    o1 = __half2float(__float2half_rn(o1)) / (1.0f + __expf(-__high2float(g01)));
    o2 = __half2float(__float2half_rn(o2)) / (1.0f + __expf(-__low2float(g23)));
    o3 = __half2float(__float2half_rn(o3)) / (1.0f + __expf(-__high2float(g23)));
    o4 = __half2float(__float2half_rn(o4)) / (1.0f + __expf(-__low2float(g45)));
    o5 = __half2float(__float2half_rn(o5)) / (1.0f + __expf(-__high2float(g45)));
    o6 = __half2float(__float2half_rn(o6)) / (1.0f + __expf(-__low2float(g67)));
    o7 = __half2float(__float2half_rn(o7)) / (1.0f + __expf(-__high2float(g67)));
  }
  const half2 h01 = __floats2half2_rn(o0, o1);
  const half2 h23 = __floats2half2_rn(o2, o3);
  const half2 h45 = __floats2half2_rn(o4, o5);
  const half2 h67 = __floats2half2_rn(o6, o7);
  uint4 out_v;
  out_v.x = *reinterpret_cast<const uint32_t*>(&h01);
  out_v.y = *reinterpret_cast<const uint32_t*>(&h23);
  out_v.z = *reinterpret_cast<const uint32_t*>(&h45);
  out_v.w = *reinterpret_cast<const uint32_t*>(&h67);
  return out_v;
}

__global__
__launch_bounds__(128, 4) void qsa_sparse_gqa_page16_smem_d256_fp16_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ topk_pages,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_positions,
    const __half* __restrict__ q_gate, __half* __restrict__ output,
    float* __restrict__ partial_out, float* __restrict__ partial_m,
    float* __restrict__ partial_l, int32_t num_seqs, int32_t num_tokens,
    int32_t topk_num_pages, int32_t max_blocks_per_seq, int32_t num_q_heads,
    int32_t num_kv_heads, float softmax_scale, int32_t num_splits,
    int32_t min_sparse_kv_len) {
  __shared__ alignas(16) __half s_k[16][256];
  __shared__ alignas(16) __half s_v[16][256];
  __shared__ float s_scores[4][16];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gqa_ratio = num_q_heads / num_kv_heads;
  const int32_t groups_per_kv = gqa_ratio >> 2;
  const int32_t group_linear = static_cast<int32_t>(blockIdx.y);
  const int32_t kv_head = group_linear / groups_per_kv;
  const int32_t sub_group = group_linear - kv_head * groups_per_kv;
  const int32_t q_head = kv_head * gqa_ratio + sub_group * 4 + warp;
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t split = static_cast<int32_t>(blockIdx.z);
  if (kv_head >= num_kv_heads || tok >= num_tokens || split >= num_splits) {
    return;
  }

  const int32_t seq = __ldg(token_to_seq + tok);
  const int32_t seq_len =
      (seq >= 0 && seq < num_seqs) ? __ldg(seq_lens + seq) : 0;
  // Runtime CUDA-Graph early exit when short context was handled by dense path!
  if (min_sparse_kv_len > 0 && seq_len <= min_sparse_kv_len) {
    return;
  }
  const int32_t q_pos = __ldg(query_positions + tok);
  const int32_t max_valid_pos = (q_pos + 1 < seq_len) ? (q_pos + 1) : seq_len;

  const int32_t pages_per_split =
      (topk_num_pages + num_splits - 1) / num_splits;
  const int32_t p_start = split * pages_per_split;
  const int32_t p_end = (p_start + pages_per_split < topk_num_pages)
                            ? (p_start + pages_per_split)
                            : topk_num_pages;

  QsaRegVec<8> q_reg;
  q_reg.load_half(q + (static_cast<int64_t>(tok) * num_q_heads + q_head) * 256 +
                  lane * 8);
  q_reg.scale(softmax_scale);

  QsaRegVec<8> o_reg;
  o_reg.zero();
  float m_val = -FLT_MAX;
  float l_val = 0.0f;

  if (seq >= 0 && seq < num_seqs && max_valid_pos > 0 && p_start < p_end) {
    const int32_t* seq_bt =
        block_table + static_cast<int64_t>(seq) * max_blocks_per_seq;
    const int32_t* tok_pages =
        topk_pages + static_cast<int64_t>(tok) * topk_num_pages;

    for (int32_t p = p_start; p < p_end; ++p) {
      const int32_t logical_page = __ldg(tok_pages + p);
      if (logical_page < 0 || logical_page >= max_blocks_per_seq) {
        continue;
      }
      const int32_t page_pos_base = logical_page * 16;
      if (page_pos_base >= max_valid_pos) {
        continue;
      }
      const int32_t phys_block = __ldg(seq_bt + logical_page);
      if (phys_block < 0) {
        continue;
      }
      int32_t limit_off = max_valid_pos - page_pos_base;
      if (limit_off > 16) {
        limit_off = 16;
      }

      // Lockstep 128-thread cooperative vectorized load of 16 KV tokens into
      // SMEM.
      const int64_t block_tok_base = static_cast<int64_t>(phys_block) * 16;
#pragma unroll
      for (int32_t step = 0; step < 4; ++step) {
        const int32_t g = (step << 7) + tid;
        const int32_t off = g >> 5;
        const int32_t d8 = (g & 31) << 3;
        if (off < limit_off) {
          const int64_t kv_elem =
              ((block_tok_base + off) * num_kv_heads + kv_head) * 256 + d8;
          *reinterpret_cast<uint4*>(&s_k[off][d8]) =
              __ldg(reinterpret_cast<const uint4*>(k_cache + kv_elem));
          *reinterpret_cast<uint4*>(&s_v[off][d8]) =
              __ldg(reinterpret_cast<const uint4*>(v_cache + kv_elem));
        }
      }
      __syncthreads();

      // 1. Compute all `limit_off` QK dot products for this warp's Q head.
      float m_page = -FLT_MAX;
      for (int32_t off = 0; off < limit_off; ++off) {
        const uint4 raw = *reinterpret_cast<const uint4*>(&s_k[off][lane * 8]);
        const half2 h01 = *reinterpret_cast<const half2*>(&raw.x);
        const half2 h23 = *reinterpret_cast<const half2*>(&raw.y);
        const half2 h45 = *reinterpret_cast<const half2*>(&raw.z);
        const half2 h67 = *reinterpret_cast<const half2*>(&raw.w);
        const float dot_part = fmaf(
            q_reg.v0, __low2float(h01),
            fmaf(q_reg.v1, __high2float(h01),
                 fmaf(q_reg.v2, __low2float(h23),
                      fmaf(q_reg.v3, __high2float(h23),
                           fmaf(q_reg.v4, __low2float(h45),
                                fmaf(q_reg.v5, __high2float(h45),
                                     fmaf(q_reg.v6, __low2float(h67),
                                          q_reg.v7 * __high2float(h67))))))));
        const float score = warp_reduce_sum(dot_part);
        if (lane == 0) {
          s_scores[warp][off] = score;
          m_page = fmaxf(m_page, score);
        }
      }
      m_page = __shfl_sync(0xFFFFFFFFu, m_page, 0);

      // 2. Block-16 online softmax: rescale running O ONCE per page + parallel
      // 16-lane exp!
      const float m_new = fmaxf(m_val, m_page);
      const float exp_old = (l_val > 0.0f) ? __expf(m_val - m_new) : 0.0f;
      o_reg.scale(exp_old);
      const float p_lane =
          (lane < limit_off) ? __expf(s_scores[warp][lane] - m_new) : 0.0f;
      const float l_page = warp_reduce_sum(p_lane);
      l_val = fmaf(l_val, exp_old, l_page);
      m_val = m_new;

      // 3. Accumulate P * V from SMEM (broadcast p_w via warp shuffle, zero
      // extra exp!).
      for (int32_t off = 0; off < limit_off; ++off) {
        const float p_w = __shfl_sync(0xFFFFFFFFu, p_lane, off);
        const uint4 raw = *reinterpret_cast<const uint4*>(&s_v[off][lane * 8]);
        const half2 h01 = *reinterpret_cast<const half2*>(&raw.x);
        const half2 h23 = *reinterpret_cast<const half2*>(&raw.y);
        const half2 h45 = *reinterpret_cast<const half2*>(&raw.z);
        const half2 h67 = *reinterpret_cast<const half2*>(&raw.w);
        o_reg.v0 = fmaf(p_w, __low2float(h01), o_reg.v0);
        o_reg.v1 = fmaf(p_w, __high2float(h01), o_reg.v1);
        o_reg.v2 = fmaf(p_w, __low2float(h23), o_reg.v2);
        o_reg.v3 = fmaf(p_w, __high2float(h23), o_reg.v3);
        o_reg.v4 = fmaf(p_w, __low2float(h45), o_reg.v4);
        o_reg.v5 = fmaf(p_w, __high2float(h45), o_reg.v5);
        o_reg.v6 = fmaf(p_w, __low2float(h67), o_reg.v6);
        o_reg.v7 = fmaf(p_w, __high2float(h67), o_reg.v7);
      }
      __syncthreads();
    }
  }

  if (num_splits == 1) {
    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    const int64_t out_off =
        (static_cast<int64_t>(tok) * num_q_heads + q_head) * 256 + lane * 8;
    const __half* gate_ptr = (q_gate != nullptr) ? (q_gate + out_off) : nullptr;
    *reinterpret_cast<uint4*>(output + out_off) = apply_gate_u4(
        o_reg.v0, o_reg.v1, o_reg.v2, o_reg.v3, o_reg.v4, o_reg.v5, o_reg.v6,
        o_reg.v7, inv_l, gate_ptr);
  } else {
    const int64_t slot_idx =
        (static_cast<int64_t>(tok) * num_q_heads + q_head) * num_splits + split;
    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    o_reg.store_fp32(partial_out + slot_idx * 256 + lane * 8, inv_l);
    if (lane == 0) {
      partial_m[slot_idx] = (l_val > 0.0f) ? m_val : -FLT_MAX;
      partial_l[slot_idx] = l_val;
    }
  }
}


template <int kHeadDim, bool kUnrotateH8 = false>
__global__ __launch_bounds__(128, 4) void qsa_sparse_splitk_combine_kernel(
    const float* __restrict__ partial_out, const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ seq_lens, const __half* __restrict__ q_gate,
    __half* __restrict__ output, int32_t num_seqs, int32_t num_tokens,
    int32_t num_q_heads, int32_t num_splits, int32_t min_sparse_kv_len) {
  constexpr int kElems = kHeadDim / 32;
  const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  const int32_t row_head = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  const int32_t total = num_tokens * num_q_heads;
  if (row_head >= total) {
    return;
  }
  if (min_sparse_kv_len > 0 && token_to_seq != nullptr && seq_lens != nullptr) {
    const int32_t tok = row_head / num_q_heads;
    const int32_t seq = __ldg(token_to_seq + tok);
    const int32_t seq_len =
        (seq >= 0 && seq < num_seqs) ? __ldg(seq_lens + seq) : 0;
    if (seq_len <= min_sparse_kv_len) {
      return;
    }
  }

  const int64_t base_slot = static_cast<int64_t>(row_head) * num_splits;
  float m_max = -FLT_MAX;
  for (int32_t s = 0; s < num_splits; ++s) {
    const float ls = __ldg(partial_l + base_slot + s);
    if (ls > 0.0f) {
      m_max = fmaxf(m_max, __ldg(partial_m + base_slot + s));
    }
  }

  QsaRegVec<kElems> acc;
  acc.zero();
  float l_tot = 0.0f;
  if (m_max > -FLT_MAX * 0.5f) {
    for (int32_t s = 0; s < num_splits; ++s) {
      const float ls = __ldg(partial_l + base_slot + s);
      if (ls <= 0.0f) {
        continue;
      }
      const float ms = __ldg(partial_m + base_slot + s);
      const float w = ls * __expf(ms - m_max);
      QsaRegVec<kElems> po;
      po.load_fp32(partial_out + (base_slot + s) * kHeadDim + lane * kElems);
      acc.fma_into(w, po);
      l_tot += w;
    }
  }

  const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
  const int64_t out_off =
      static_cast<int64_t>(row_head) * kHeadDim + lane * kElems;
  if constexpr (kHeadDim == 256) {
    if constexpr (kUnrotateH8) {
      onecat::tq4::h8_reg_norm(acc.v0, acc.v1, acc.v2, acc.v3, acc.v4, acc.v5,
                               acc.v6, acc.v7);
    }
    const __half* gate_ptr = (q_gate != nullptr) ? (q_gate + out_off) : nullptr;
    *reinterpret_cast<uint4*>(output + out_off) = apply_gate_u4(
        acc.v0, acc.v1, acc.v2, acc.v3, acc.v4, acc.v5, acc.v6, acc.v7, inv_l,
        gate_ptr);
  } else {
    acc.store_half(output + out_off, inv_l);
  }
}

// ============================================================================
// 1B. General Fallback QSA Sparse Paged Attention (Arbitrary head_dim)
// ============================================================================

template <OnecatKvCodec kCodec>
__global__ __launch_bounds__(128, 2) void qsa_sparse_general_kernel(
    const __half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ topk_pages,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_positions, __half* __restrict__ output,
    int32_t num_seqs, int32_t num_tokens, int32_t topk_num_pages,
    int32_t max_blocks_per_seq, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, int32_t block_size, float softmax_scale) {
  extern __shared__ float s_acc[];

  const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  const int32_t row_head = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  const int32_t total = num_tokens * num_q_heads;
  if (row_head >= total) {
    return;
  }
  const int32_t tok = row_head / num_q_heads;
  const int32_t q_head = row_head - tok * num_q_heads;
  const int32_t kv_head = q_head / (num_q_heads / num_kv_heads);

  float* my_acc = s_acc + static_cast<size_t>(warp) * head_dim;
  for (int32_t d = lane; d < head_dim; d += 32) {
    my_acc[d] = 0.0f;
  }

  const int32_t seq = __ldg(token_to_seq + tok);
  const int32_t q_pos = __ldg(query_positions + tok);
  const int32_t seq_len =
      (seq >= 0 && seq < num_seqs) ? __ldg(seq_lens + seq) : 0;
  const int32_t max_valid_pos = (q_pos + 1 < seq_len) ? (q_pos + 1) : seq_len;

  const __half* q_ptr = q + static_cast<int64_t>(row_head) * head_dim;

  float m_val = -FLT_MAX;
  float l_val = 0.0f;

  if (seq >= 0 && seq < num_seqs && max_valid_pos > 0) {
    const int32_t* seq_bt =
        block_table + static_cast<int64_t>(seq) * max_blocks_per_seq;
    const int32_t* tok_pages =
        topk_pages + static_cast<int64_t>(tok) * topk_num_pages;

    for (int32_t p = 0; p < topk_num_pages; ++p) {
      const int32_t logical_page = __ldg(tok_pages + p);
      if (logical_page < 0 || logical_page >= max_blocks_per_seq) {
        continue;
      }
      const int32_t page_pos_base = logical_page * block_size;
      if (page_pos_base >= max_valid_pos) {
        continue;
      }
      const int32_t phys_block = __ldg(seq_bt + logical_page);
      if (phys_block < 0) {
        continue;
      }
      int32_t limit_off = max_valid_pos - page_pos_base;
      if (limit_off > block_size) {
        limit_off = block_size;
      }

      const int64_t block_tok_base =
          static_cast<int64_t>(phys_block) * block_size;
      for (int32_t off = 0; off < limit_off; ++off) {
        const int64_t kv_tok_head =
            (block_tok_base + off) * num_kv_heads + kv_head;
        const int64_t kv_base = kv_tok_head * head_dim;

        float ks = 1.0f;
        float vs = 1.0f;
        if constexpr (kCodec != ONECAT_KV_FP16) {
          ks = __ldg(k_scales + kv_tok_head);
          vs = __ldg(v_scales + kv_tok_head);
        }

        float dot = 0.0f;
        for (int32_t d = lane; d < head_dim; d += 32) {
          const float qv = __half2float(__ldg(q_ptr + d));
          float kv_f = 0.0f;
          if constexpr (kCodec == ONECAT_KV_FP16) {
            kv_f = __half2float(
                __ldg(static_cast<const __half*>(k_cache) + kv_base + d));
          } else if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
            kv_f = static_cast<float>(__ldg(
                       static_cast<const int8_t*>(k_cache) + kv_base + d)) *
                   ks;
          } else {
            kv_f = fp8_e4m3fn_to_f32(__ldg(
                       static_cast<const uint8_t*>(k_cache) + kv_base + d)) *
                   ks;
          }
          dot = fmaf(qv, kv_f, dot);
        }
        const float score = warp_reduce_sum(dot) * softmax_scale;

        const float m_new = fmaxf(m_val, score);
        const float exp_old = (l_val > 0.0f) ? __expf(m_val - m_new) : 0.0f;
        const float p_w = __expf(score - m_new);
        for (int32_t d = lane; d < head_dim; d += 32) {
          float vv_f = 0.0f;
          if constexpr (kCodec == ONECAT_KV_FP16) {
            vv_f = __half2float(
                __ldg(static_cast<const __half*>(v_cache) + kv_base + d));
          } else if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
            vv_f = static_cast<float>(__ldg(
                       static_cast<const int8_t*>(v_cache) + kv_base + d)) *
                   vs;
          } else {
            vv_f = fp8_e4m3fn_to_f32(__ldg(
                       static_cast<const uint8_t*>(v_cache) + kv_base + d)) *
                   vs;
          }
          my_acc[d] = fmaf(p_w, vv_f, my_acc[d] * exp_old);
        }
        l_val = fmaf(l_val, exp_old, p_w);
        m_val = m_new;
      }
    }
  }

  const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
  __half* out_ptr = output + static_cast<int64_t>(row_head) * head_dim;
  for (int32_t d = lane; d < head_dim; d += 32) {
    out_ptr[d] = __float2half_rn(my_acc[d] * inv_l);
  }
}

template <int kHeadDim, OnecatKvCodec kCodec>
OnecatStatus dispatch_qsa_sparse_specialized(const OnecatQsaSparseAttnDesc* d,
                                             cudaStream_t stream) {
  const int32_t gqa_ratio = d->num_q_heads / d->num_kv_heads;
  const int32_t groups_per_kv = (gqa_ratio + 3) >> 2;
  const int32_t grid_x = d->num_kv_heads * groups_per_kv;

  int32_t num_splits = 1;
  const int32_t base_ctas = grid_x * d->num_tokens;
  if (base_ctas < 64 && d->topk_num_pages >= 8 && d->workspace != nullptr) {
    int32_t target = (base_ctas <= 4) ? 16 : ((base_ctas <= 16) ? 8 : 4);
    if (target > d->topk_num_pages / 2) {
      target = d->topk_num_pages / 2;
    }
    if (target < 1) {
      target = 1;
    }
    const size_t per_split_bytes =
        static_cast<size_t>(d->num_tokens) * d->num_q_heads *
        (static_cast<size_t>(kHeadDim) + 2u) * sizeof(float);
    while (target > 1 && static_cast<size_t>(target) * per_split_bytes + 512u >
                             d->workspace_bytes) {
      target >>= 1;
    }
    num_splits = target;
  }

  float* partial_out = nullptr;
  float* partial_m = nullptr;
  float* partial_l = nullptr;
  if (num_splits > 1) {
    auto* base = static_cast<uint8_t*>(d->workspace);
    const size_t total_slots =
        static_cast<size_t>(d->num_tokens) * d->num_q_heads * num_splits;
    const size_t out_bytes =
        ((total_slots * kHeadDim * sizeof(float) + 255u) & ~size_t(255));
    const size_t ml_bytes =
        ((total_slots * sizeof(float) + 255u) & ~size_t(255));
    partial_out = reinterpret_cast<float*>(base);
    partial_m = reinterpret_cast<float*>(base + out_bytes);
    partial_l = reinterpret_cast<float*>(base + out_bytes + ml_bytes);
  }

  const dim3 grid(static_cast<unsigned int>(d->num_tokens),
                  static_cast<unsigned int>(grid_x),
                  static_cast<unsigned int>(num_splits));
  if constexpr (kHeadDim == 256 && kCodec == ONECAT_KV_FP16) {
    if (d->block_size == 16 && (gqa_ratio & 3) == 0) {
      if (d->num_tokens >= 32 && d->topk_num_pages <= 192 &&
          d->workspace != nullptr) {
        const int32_t num_groups = (d->num_tokens + 15) >> 4;
        int32_t max_u = 16 * d->topk_num_pages;
        if (max_u > kQsaUnionHashCap) max_u = kQsaUnionHashCap;
        const size_t need_bytes =
            static_cast<size_t>(num_groups) * max_u * 10u +
            static_cast<size_t>(num_groups) * 4u + 1024u;
        if (d->workspace_bytes >= need_bytes) {
          return onecat::qsa_detail::launch_qsa_sparse_prefill_union_d256(d, nullptr, stream);
        }
      }
      qsa_sparse_gqa_page16_smem_d256_fp16_kernel<<<grid, 128, 0, stream>>>(
          static_cast<const __half*>(d->q),
          static_cast<const __half*>(d->k_cache),
          static_cast<const __half*>(d->v_cache), d->block_table, d->topk_pages,
          d->token_to_seq, d->seq_lens, d->query_positions, nullptr,
          static_cast<__half*>(d->output), partial_out, partial_m, partial_l,
          d->num_seqs, d->num_tokens, d->topk_num_pages, d->max_blocks_per_seq,
          d->num_q_heads, d->num_kv_heads, d->softmax_scale, num_splits, 0);
      OnecatStatus st = onecat::detail::check_cuda(
          cudaGetLastError(), "onecat_qsa_sparse_attention(d256_fp16)");
      if (st != ONECAT_OK) {
        return st;
      }
      if (num_splits > 1) {
        const int32_t total_rh = d->num_tokens * d->num_q_heads;
        const unsigned int c_blocks =
            static_cast<unsigned int>((total_rh + 3) / 4);
        qsa_sparse_splitk_combine_kernel<kHeadDim>
            <<<c_blocks, 128, 0, stream>>>(
                partial_out, partial_m, partial_l, nullptr, nullptr, nullptr,
                static_cast<__half*>(d->output), d->num_seqs, d->num_tokens,
                d->num_q_heads, num_splits, 0);
        return onecat::detail::check_cuda(
            cudaGetLastError(), "onecat_qsa_sparse_attention(splitk_combine)");
      }
      return ONECAT_OK;
    }
  }
  qsa_sparse_gqa_splitk_kernel<kHeadDim, kCodec><<<grid, 128, 0, stream>>>(
      static_cast<const __half*>(d->q), d->k_cache, d->v_cache,
      static_cast<const float*>(d->k_scales),
      static_cast<const float*>(d->v_scales), d->block_table, d->topk_pages,
      d->token_to_seq, d->seq_lens, d->query_positions,
      static_cast<__half*>(d->output), partial_out, partial_m, partial_l,
      d->num_seqs, d->num_tokens, d->topk_num_pages, d->max_blocks_per_seq,
      d->num_q_heads, d->num_kv_heads, d->block_size, d->softmax_scale,
      num_splits);
  OnecatStatus st = onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_qsa_sparse_attention(gqa_splitk)");
  if (st != ONECAT_OK) {
    return st;
  }

  if (num_splits > 1) {
    const int32_t total_rh = d->num_tokens * d->num_q_heads;
    const unsigned int c_blocks = static_cast<unsigned int>((total_rh + 3) / 4);
    qsa_sparse_splitk_combine_kernel<kHeadDim, kCodec == ONECAT_KV_TQ4_NC>
        <<<c_blocks, 128, 0, stream>>>(
        partial_out, partial_m, partial_l, nullptr, nullptr, nullptr,
        static_cast<__half*>(d->output), d->num_seqs, d->num_tokens,
        d->num_q_heads, num_splits, 0);
    return onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_qsa_sparse_attention(splitk_combine)");
  }
  return ONECAT_OK;
}

template <OnecatKvCodec kCodec>
OnecatStatus dispatch_qsa_sparse_codec(const OnecatQsaSparseAttnDesc* d,
                                       cudaStream_t stream) {
  if (d->head_dim == 256) {
    return dispatch_qsa_sparse_specialized<256, kCodec>(d, stream);
  }
  if constexpr (kCodec == ONECAT_KV_TQ4_NC) {
    onecat::detail::set_last_error(
        "onecat_qsa_sparse_attention: ONECAT_KV_TQ4_NC requires head_dim==256");
    return ONECAT_ERR_UNSUPPORTED;
  } else {
    if (d->head_dim == 128) {
      return dispatch_qsa_sparse_specialized<128, kCodec>(d, stream);
    }
    if (d->head_dim == 64) {
      return dispatch_qsa_sparse_specialized<64, kCodec>(d, stream);
    }
    const int32_t total_rh = d->num_tokens * d->num_q_heads;
    const unsigned int blocks = static_cast<unsigned int>((total_rh + 3) / 4);
    const size_t smem = static_cast<size_t>(4 * d->head_dim) * sizeof(float);
    qsa_sparse_general_kernel<kCodec><<<blocks, 128, smem, stream>>>(
        static_cast<const __half*>(d->q), d->k_cache, d->v_cache,
        static_cast<const float*>(d->k_scales),
        static_cast<const float*>(d->v_scales), d->block_table, d->topk_pages,
        d->token_to_seq, d->seq_lens, d->query_positions,
        static_cast<__half*>(d->output), d->num_seqs, d->num_tokens,
        d->topk_num_pages, d->max_blocks_per_seq, d->num_q_heads,
        d->num_kv_heads, d->head_dim, d->block_size, d->softmax_scale);
    return onecat::detail::check_cuda(cudaGetLastError(),
                                      "onecat_qsa_sparse_attention(general)");
  }
}


}  // namespace

namespace onecat::qsa_detail {

OnecatStatus launch_qsa_sparse_decode_gated_page16_fallback(
    const OnecatQsaSparseAttnDesc* desc, const void* q_gate,
    int32_t min_sparse_kv_len, cudaStream_t cu_stream) {
  const int32_t gqa_ratio = desc->num_q_heads / desc->num_kv_heads;
  const int32_t groups_per_kv = gqa_ratio >> 2;
  const int32_t grid_x = desc->num_kv_heads * groups_per_kv;

  int32_t num_splits = 1;
  const int32_t base_ctas = grid_x * desc->num_tokens;
  if (base_ctas < 64 && desc->topk_num_pages >= 8 &&
      desc->workspace != nullptr) {
    int32_t target = (base_ctas <= 4) ? 16 : ((base_ctas <= 16) ? 8 : 4);
    if (target > desc->topk_num_pages / 2) target = desc->topk_num_pages / 2;
    if (target < 1) target = 1;
    const size_t per_split_bytes =
        static_cast<size_t>(desc->num_tokens) * desc->num_q_heads *
        (256u + 2u) * sizeof(float);
    while (target > 1 && static_cast<size_t>(target) * per_split_bytes + 512u >
                             desc->workspace_bytes) {
      target >>= 1;
    }
    num_splits = target;
  }

  float* partial_out = nullptr;
  float* partial_m = nullptr;
  float* partial_l = nullptr;
  if (num_splits > 1) {
    auto* base = static_cast<uint8_t*>(desc->workspace);
    const size_t total_slots =
        static_cast<size_t>(desc->num_tokens) * desc->num_q_heads * num_splits;
    const size_t out_bytes =
        ((total_slots * 256u * sizeof(float) + 255u) & ~size_t(255));
    const size_t ml_bytes =
        ((total_slots * sizeof(float) + 255u) & ~size_t(255));
    partial_out = reinterpret_cast<float*>(base);
    partial_m = reinterpret_cast<float*>(base + out_bytes);
    partial_l = reinterpret_cast<float*>(base + out_bytes + ml_bytes);
  }

  const dim3 grid(static_cast<unsigned int>(desc->num_tokens),
                  static_cast<unsigned int>(grid_x),
                  static_cast<unsigned int>(num_splits));
  qsa_sparse_gqa_page16_smem_d256_fp16_kernel<<<grid, 128, 0, cu_stream>>>(
      static_cast<const __half*>(desc->q),
      static_cast<const __half*>(desc->k_cache),
      static_cast<const __half*>(desc->v_cache), desc->block_table,
      desc->topk_pages, desc->token_to_seq, desc->seq_lens,
      desc->query_positions, static_cast<const __half*>(q_gate),
      static_cast<__half*>(desc->output), partial_out, partial_m, partial_l,
      desc->num_seqs, desc->num_tokens, desc->topk_num_pages,
      desc->max_blocks_per_seq, desc->num_q_heads, desc->num_kv_heads,
      desc->softmax_scale, num_splits, min_sparse_kv_len);
  OnecatStatus st = onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_qsa_sparse_decode_gated(page16)");
  if (st != ONECAT_OK) return st;

  if (num_splits > 1) {
    const int32_t total_rh = desc->num_tokens * desc->num_q_heads;
    const unsigned int c_blocks = static_cast<unsigned int>((total_rh + 3) / 4);
    qsa_sparse_splitk_combine_kernel<256><<<c_blocks, 128, 0, cu_stream>>>(
        partial_out, partial_m, partial_l, desc->token_to_seq, desc->seq_lens,
        static_cast<const __half*>(q_gate), static_cast<__half*>(desc->output),
        desc->num_seqs, desc->num_tokens, desc->num_q_heads, num_splits,
        min_sparse_kv_len);
    return onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_qsa_sparse_decode_gated(combine)");
  }
  return ONECAT_OK;
}

}  // namespace onecat::qsa_detail

// ============================================================================
// Public C ABI Export
// ============================================================================

extern "C" {

OnecatStatus onecat_qsa_sparse_attention(OnecatSession sess,
                                         const OnecatQsaSparseAttnDesc* desc,
                                         OnecatStream stream) {
  (void)sess;
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_qsa_sparse_attention: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_seqs < 0 || desc->num_tokens < 0 || desc->topk_num_pages < 0 ||
      desc->max_blocks_per_seq <= 0 || desc->num_q_heads <= 0 ||
      desc->num_kv_heads <= 0 ||
      (desc->num_q_heads % desc->num_kv_heads) != 0 || desc->head_dim <= 0 ||
      desc->block_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_qsa_sparse_attention: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_seqs == 0 || desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  if (desc->q == nullptr || desc->k_cache == nullptr ||
      desc->v_cache == nullptr || desc->block_table == nullptr ||
      desc->topk_pages == nullptr || desc->token_to_seq == nullptr ||
      desc->seq_lens == nullptr || desc->query_positions == nullptr ||
      desc->output == nullptr) {
    onecat::detail::set_last_error("onecat_qsa_sparse_attention: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->kv_codec != ONECAT_KV_FP16 &&
      (desc->k_scales == nullptr || desc->v_scales == nullptr)) {
    onecat::detail::set_last_error(
        "onecat_qsa_sparse_attention: quantized KV requires k_scales/v_scales");
    return ONECAT_ERR_INVALID_ARG;
  }

  const int target_dev = (sess != nullptr)
                             ? onecat::detail::unwrap_device(sess)
                             : onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(target_dev);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_qsa_sparse_attention");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  switch (desc->kv_codec) {
    case ONECAT_KV_FP16:
      return dispatch_qsa_sparse_codec<ONECAT_KV_FP16>(desc, cu_stream);
    case ONECAT_KV_INT8_PER_TOKEN_HEAD:
      return dispatch_qsa_sparse_codec<ONECAT_KV_INT8_PER_TOKEN_HEAD>(
          desc, cu_stream);
    case ONECAT_KV_FP8_E4M3:
      return dispatch_qsa_sparse_codec<ONECAT_KV_FP8_E4M3>(desc, cu_stream);
    case ONECAT_KV_TQ4_NC:
      return dispatch_qsa_sparse_codec<ONECAT_KV_TQ4_NC>(desc, cu_stream);
    default:
      onecat::detail::set_last_error(
          "onecat_qsa_sparse_attention: unsupported kv_codec");
      return ONECAT_ERR_UNSUPPORTED;
  }
}


}  // extern "C"
