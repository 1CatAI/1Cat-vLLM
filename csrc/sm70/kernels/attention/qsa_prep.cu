// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Attention: Qwen4 QSA Pre-Indexer & Fused QK-Norm +
// NeoX RoPE + KV Write + Pre-Index Kernels. Zero getenv, LOCAL == 0 on SM70.

#include "qsa_common.cuh"
#include "tq4_nc_common.cuh"

namespace {

// ============================================================================
// 2. Qwen4 QSA Pre-Indexer Helpers (idx_heads=4, idx_dim=128, rotary_dim=64,
//    compress_ratio=4, GemmaRMSNorm + NeoX RoPE, ZERO SMEM / ZERO LMEM!)
// ============================================================================

__device__ __forceinline__ void rmsnorm_neox_rope_d128_r64_warp(
    float& v0, float& v1, float& v2, float& v3, const __half* norm_w,
    const float* cos_sin_row, int32_t lane, float eps) {
  float ss = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3)));
  ss = warp_reduce_sum(ss);
  const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);

  const uint2 wraw = __ldg(reinterpret_cast<const uint2*>(norm_w) + lane);
  const half2 w01 = *reinterpret_cast<const half2*>(&wraw.x);
  const half2 w23 = *reinterpret_cast<const half2*>(&wraw.y);
  v0 = v0 * inv_rms * (1.0f + __low2float(w01));
  v1 = v1 * inv_rms * (1.0f + __high2float(w01));
  v2 = v2 * inv_rms * (1.0f + __low2float(w23));
  v3 = v3 * inv_rms * (1.0f + __high2float(w23));

  // NeoX RoPE on dims 0..63: lanes 0..7 hold dims 0..31, lanes 8..15 hold
  // dims 32..63. Partner is lane ^ 8 -> exact exchange in 4 warp shuffles, zero
  // SMEM!
  const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, 8);
  const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, 8);
  const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, 8);
  const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, 8);

  if (lane < 16) {
    const int32_t sub = (lane & 7) * 4;
    const float4 c4 = __ldg(reinterpret_cast<const float4*>(cos_sin_row + sub));
    const float4 s4 =
        __ldg(reinterpret_cast<const float4*>(cos_sin_row + 32 + sub));
    if (lane < 8) {
      v0 = fmaf(v0, c4.x, -p0 * s4.x);
      v1 = fmaf(v1, c4.y, -p1 * s4.y);
      v2 = fmaf(v2, c4.z, -p2 * s4.z);
      v3 = fmaf(v3, c4.w, -p3 * s4.w);
    } else {
      v0 = fmaf(v0, c4.x, p0 * s4.x);
      v1 = fmaf(v1, c4.y, p1 * s4.y);
      v2 = fmaf(v2, c4.z, p2 * s4.z);
      v3 = fmaf(v3, c4.w, p3 * s4.w);
    }
  }
}

__global__ __launch_bounds__(128, 4) void qsa_pre_index_q_d128_r64_kernel(
    const __half* __restrict__ qk_raw,  // [T, (idx_heads + 1) * 128]
    const __half* __restrict__ q_norm_w,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ positions, __half* __restrict__ q_idx_out,
    int32_t num_tokens, int32_t idx_heads, float rms_eps) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  const int32_t row_head = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  const int32_t total = num_tokens * idx_heads;
  if (row_head >= total) {
    return;
  }
  const int32_t tok = row_head / idx_heads;
  const int32_t h = row_head - tok * idx_heads;
  const int32_t pos = __ldg(positions + tok);
  const int32_t safe_pos = (pos >= 0) ? pos : 0;

  const __half* src = qk_raw +
                      (static_cast<int64_t>(tok) * (idx_heads + 1) + h) * 128 +
                      lane * 4;
  const uint2 qraw = __ldg(reinterpret_cast<const uint2*>(src));
  const half2 q01 = *reinterpret_cast<const half2*>(&qraw.x);
  const half2 q23 = *reinterpret_cast<const half2*>(&qraw.y);
  float v0 = __low2float(q01);
  float v1 = __high2float(q01);
  float v2 = __low2float(q23);
  float v3 = __high2float(q23);

  rmsnorm_neox_rope_d128_r64_warp(
      v0, v1, v2, v3, q_norm_w,
      cos_sin_cache + static_cast<int64_t>(safe_pos) * 64, lane, rms_eps);

  const half2 o01 = __floats2half2_rn(v0, v1);
  const half2 o23 = __floats2half2_rn(v2, v3);
  uint2 out_v;
  out_v.x = *reinterpret_cast<const unsigned int*>(&o01);
  out_v.y = *reinterpret_cast<const unsigned int*>(&o23);
  *reinterpret_cast<uint2*>(q_idx_out + static_cast<int64_t>(row_head) * 128 +
                            lane * 4) = out_v;
}

__global__
__launch_bounds__(128, 4) void qsa_pre_index_k_compress_d128_r64_kernel(
    const __half* __restrict__ qk_raw,  // [T, (idx_heads + 1) * 128]
    const __half* __restrict__ k_norm_w,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ state_slots,
    const __half* __restrict__ raw_k_ring,  // [max_slots, 4, 128]
    __half* __restrict__ k_idx_cache,  // [num_blocks, page_size_idx, 1, 128]
    int32_t num_seqs, int32_t num_tokens, int32_t idx_heads,
    int32_t page_size_idx, int32_t max_pages, float rms_eps) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  const int32_t tok = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (tok >= num_tokens) {
    return;
  }

  const int32_t pos = __ldg(positions + tok);
  // Only every 4th token (pos == 3, 7, 11, ...) completes a 4-token compressed
  // group.
  if (pos < 3 || ((pos + 1) & 3) != 0) {
    return;
  }

  const int32_t seq = find_seq_for_token(tok, query_start_loc, num_seqs);
  const int32_t seq_start = __ldg(query_start_loc + seq);
  const int32_t slot = __ldg(state_slots + seq);
  if (slot < 0) {
    return;
  }
  const int32_t cblock = pos >> 2;
  const int32_t logical_page = cblock / page_size_idx;
  const int32_t page_off = cblock - logical_page * page_size_idx;
  if (logical_page < 0 || logical_page >= max_pages) {
    return;
  }
  const int32_t phys_block =
      __ldg(block_table + static_cast<int64_t>(seq) * max_pages + logical_page);
  if (phys_block < 0) {
    return;
  }

  const int32_t chunk_start_pos = pos - (tok - seq_start);
  const int32_t qk_stride = (idx_heads + 1) * 128;
  const int32_t k_col_off = idx_heads * 128;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
  for (int32_t g = 0; g < 4; ++g) {
    const int32_t p = pos - 3 + g;
    const __half* src_ptr;
    if (p >= chunk_start_pos) {
      const int32_t r = seq_start + (p - chunk_start_pos);
      src_ptr =
          qk_raw + static_cast<int64_t>(r) * qk_stride + k_col_off + lane * 4;
    } else {
      src_ptr = raw_k_ring + (static_cast<int64_t>(slot) * 4 + (p & 3)) * 128 +
                lane * 4;
    }
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(src_ptr));
    const half2 h01 = *reinterpret_cast<const half2*>(&raw.x);
    const half2 h23 = *reinterpret_cast<const half2*>(&raw.y);
    a0 += __low2float(h01);
    a1 += __high2float(h01);
    a2 += __low2float(h23);
    a3 += __high2float(h23);
  }
  a0 *= 0.25f;
  a1 *= 0.25f;
  a2 *= 0.25f;
  a3 *= 0.25f;

  // Apply GemmaRMSNorm(k_layernorm) + NeoX RoPE at first_position = pos - 3.
  const int32_t first_pos = pos - 3;
  rmsnorm_neox_rope_d128_r64_warp(
      a0, a1, a2, a3, k_norm_w,
      cos_sin_cache + static_cast<int64_t>(first_pos) * 64, lane, rms_eps);

  const half2 o01 = __floats2half2_rn(a0, a1);
  const half2 o23 = __floats2half2_rn(a2, a3);
  uint2 out_v;
  out_v.x = *reinterpret_cast<const unsigned int*>(&o01);
  out_v.y = *reinterpret_cast<const unsigned int*>(&o23);
  const int64_t dst_off =
      (static_cast<int64_t>(phys_block) * page_size_idx + page_off) * 128 +
      lane * 4;
  *reinterpret_cast<uint2*>(k_idx_cache + dst_off) = out_v;
}

__global__ __launch_bounds__(128, 4) void qsa_pre_index_k_ring_update_kernel(
    const __half* __restrict__ qk_raw, const int32_t* __restrict__ positions,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ out_state_slots,
    __half* __restrict__ raw_k_ring,  // [max_slots, 4, 128]
    int32_t num_seqs, int32_t idx_heads) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  const int32_t seq = static_cast<int32_t>(blockIdx.x) * 4 + warp;
  if (seq >= num_seqs) {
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

  const int32_t qk_stride = (idx_heads + 1) * 128;
  const int32_t k_col_off = idx_heads * 128;

  if (out_state_slots == nullptr) {
    const int32_t keep = (seq_len < 4) ? seq_len : 4;
    for (int32_t i = 0; i < keep; ++i) {
      const int32_t tok = seq_end - keep + i;
      const int32_t pos = __ldg(positions + tok);
      if (pos < 0) {
        continue;
      }
      const __half* src =
          qk_raw + static_cast<int64_t>(tok) * qk_stride + k_col_off + lane * 4;
      const uint2 raw = __ldg(reinterpret_cast<const uint2*>(src));
      *reinterpret_cast<uint2*>(
          raw_k_ring + (static_cast<int64_t>(in_slot) * 4 + (pos & 3)) * 128 +
          lane * 4) = raw;
    }
  } else {
    // Snapshot initial 4 ring entries in scalar regs (zero lmem!).
    const uint2 r0 = __ldg(reinterpret_cast<const uint2*>(
        raw_k_ring + (static_cast<int64_t>(in_slot) * 4 + 0) * 128 + lane * 4));
    const uint2 r1 = __ldg(reinterpret_cast<const uint2*>(
        raw_k_ring + (static_cast<int64_t>(in_slot) * 4 + 1) * 128 + lane * 4));
    const uint2 r2 = __ldg(reinterpret_cast<const uint2*>(
        raw_k_ring + (static_cast<int64_t>(in_slot) * 4 + 2) * 128 + lane * 4));
    const uint2 r3 = __ldg(reinterpret_cast<const uint2*>(
        raw_k_ring + (static_cast<int64_t>(in_slot) * 4 + 3) * 128 + lane * 4));
    uint2 cur0 = r0, cur1 = r1, cur2 = r2, cur3 = r3;
    for (int32_t step = 0; step < seq_len; ++step) {
      const int32_t tok = seq_start + step;
      const int32_t pos = __ldg(positions + tok);
      if (pos >= 0) {
        const __half* src = qk_raw + static_cast<int64_t>(tok) * qk_stride +
                            k_col_off + lane * 4;
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(src));
        const int32_t idx = pos & 3;
        if (idx == 0)
          cur0 = raw;
        else if (idx == 1)
          cur1 = raw;
        else if (idx == 2)
          cur2 = raw;
        else
          cur3 = raw;
      }
      const int32_t dst_slot = __ldg(out_state_slots + tok);
      if (dst_slot >= 0) {
        *reinterpret_cast<uint2*>(
            raw_k_ring + (static_cast<int64_t>(dst_slot) * 4 + 0) * 128 +
            lane * 4) = cur0;
        *reinterpret_cast<uint2*>(
            raw_k_ring + (static_cast<int64_t>(dst_slot) * 4 + 1) * 128 +
            lane * 4) = cur1;
        *reinterpret_cast<uint2*>(
            raw_k_ring + (static_cast<int64_t>(dst_slot) * 4 + 2) * 128 +
            lane * 4) = cur2;
        *reinterpret_cast<uint2*>(
            raw_k_ring + (static_cast<int64_t>(dst_slot) * 4 + 3) * 128 +
            lane * 4) = cur3;
      }
    }
  }
}

// Single-launch fused decode/verify QSA pre-indexer: combines Q norm+RoPE,
// 4-token K-compress norm+RoPE -> k_idx_cache, and raw_k_ring state update
// (in-place or speculative out_state_slots) into 1 launch (ZERO lmem!).
// Uses 8 warps/CTA (256 threads): 1 warp per token step for seq_len <= 8 so all
// speculative ring-state writes & compressed-K updates execute in parallel!
__global__
__launch_bounds__(256, 4) void qsa_pre_index_decode_fused_d128_r64_kernel(
    const __half* __restrict__ qk_raw, const __half* __restrict__ q_norm_w,
    const __half* __restrict__ k_norm_w,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ out_state_slots,
    __half* __restrict__ raw_k_ring, __half* __restrict__ k_idx_cache,
    __half* __restrict__ q_idx_out, int32_t num_seqs, int32_t num_tokens,
    int32_t idx_heads, int32_t page_size_idx, int32_t max_pages,
    int32_t q_blocks, float rms_eps) {
  __shared__ __align__(16) uint2 s_old[4][32];
  __shared__ __align__(16) uint2 s_new[8][32];
  __shared__ int32_t s_pos[8];

  const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  const int32_t bx = static_cast<int32_t>(blockIdx.x);

  if (bx < q_blocks) {
    const int32_t row_head = bx * 8 + warp;
    if (row_head >= num_tokens * idx_heads) return;
    const int32_t tok = row_head / idx_heads;
    const int32_t h = row_head - tok * idx_heads;
    const int32_t pos = __ldg(positions + tok);
    const int32_t safe_pos = (pos >= 0) ? pos : 0;
    const __half* src = qk_raw +
                        (static_cast<int64_t>(tok) * (idx_heads + 1) + h) * 128 +
                        lane * 4;
    const uint2 qraw = __ldg(reinterpret_cast<const uint2*>(src));
    const half2 q01 = *reinterpret_cast<const half2*>(&qraw.x);
    const half2 q23 = *reinterpret_cast<const half2*>(&qraw.y);
    float v0 = __low2float(q01), v1 = __high2float(q01);
    float v2 = __low2float(q23), v3 = __high2float(q23);
    rmsnorm_neox_rope_d128_r64_warp(
        v0, v1, v2, v3, q_norm_w,
        cos_sin_cache + static_cast<int64_t>(safe_pos) * 64, lane, rms_eps);
    const half2 o01 = __floats2half2_rn(v0, v1);
    const half2 o23 = __floats2half2_rn(v2, v3);
    uint2 out_v;
    out_v.x = *reinterpret_cast<const unsigned int*>(&o01);
    out_v.y = *reinterpret_cast<const unsigned int*>(&o23);
    *reinterpret_cast<uint2*>(q_idx_out + static_cast<int64_t>(row_head) * 128 +
                              lane * 4) = out_v;
    return;
  }

  const int32_t seq = bx - q_blocks;
  if (seq >= num_seqs) return;
  const int32_t in_slot = __ldg(state_slots + seq);
  if (in_slot < 0) return;
  const int32_t seq_start = __ldg(query_start_loc + seq);
  const int32_t seq_end = __ldg(query_start_loc + seq + 1);
  const int32_t seq_len = seq_end - seq_start;
  if (seq_len <= 0) return;

  const int32_t qk_stride = (idx_heads + 1) * 128;
  const int32_t k_col_off = idx_heads * 128;

  // Fast 8-warp parallel path for speculative decode/verify (seq_len <= 8):
  // All <= 8 steps compute their ring state, compressed-K writes, and
  // out_state_slots writes simultaneously in O(1) latency!
  if (seq_len <= 8) {
    if (warp < 4) {
      s_old[warp][lane] = __ldg(reinterpret_cast<const uint2*>(
          raw_k_ring + (static_cast<int64_t>(in_slot) * 4 + warp) * 128 +
          lane * 4));
    }
    if (warp < seq_len) {
      const int32_t tok = seq_start + warp;
      const int32_t pos = __ldg(positions + tok);
      if (lane == 0) s_pos[warp] = pos;
      if (pos >= 0) {
        s_new[warp][lane] = __ldg(reinterpret_cast<const uint2*>(
            qk_raw + static_cast<int64_t>(tok) * qk_stride + k_col_off +
            lane * 4));
      }
    }
    __syncthreads();

    if (warp < seq_len) {
      int32_t src0 = -1, src1 = -1, src2 = -1, src3 = -1;
      for (int32_t s = 0; s <= warp; ++s) {
        const int32_t ps = s_pos[s];
        if (ps >= 0) {
          const int32_t m = ps & 3;
          if (m == 0)
            src0 = s;
          else if (m == 1)
            src1 = s;
          else if (m == 2)
            src2 = s;
          else
            src3 = s;
        }
      }
      const uint2 cur0 = (src0 >= 0) ? s_new[src0][lane] : s_old[0][lane];
      const uint2 cur1 = (src1 >= 0) ? s_new[src1][lane] : s_old[1][lane];
      const uint2 cur2 = (src2 >= 0) ? s_new[src2][lane] : s_old[2][lane];
      const uint2 cur3 = (src3 >= 0) ? s_new[src3][lane] : s_old[3][lane];

      const int32_t pos = s_pos[warp];
      if (pos >= 3 && (pos & 3) == 3) {
        const int32_t cblock = pos >> 2;
        const int32_t logical_page = cblock / page_size_idx;
        const int32_t page_off = cblock - logical_page * page_size_idx;
        if (logical_page >= 0 && logical_page < max_pages) {
          const int32_t phys_block = __ldg(
              block_table + static_cast<int64_t>(seq) * max_pages +
              logical_page);
          if (phys_block >= 0) {
            const half2 a01 = *reinterpret_cast<const half2*>(&cur0.x);
            const half2 a23 = *reinterpret_cast<const half2*>(&cur0.y);
            const half2 b01 = *reinterpret_cast<const half2*>(&cur1.x);
            const half2 b23 = *reinterpret_cast<const half2*>(&cur1.y);
            const half2 c01 = *reinterpret_cast<const half2*>(&cur2.x);
            const half2 c23 = *reinterpret_cast<const half2*>(&cur2.y);
            const half2 d01 = *reinterpret_cast<const half2*>(&cur3.x);
            const half2 d23 = *reinterpret_cast<const half2*>(&cur3.y);
            float v0 = (__low2float(a01) + __low2float(b01) + __low2float(c01) +
                        __low2float(d01)) *
                       0.25f;
            float v1 = (__high2float(a01) + __high2float(b01) +
                        __high2float(c01) + __high2float(d01)) *
                       0.25f;
            float v2 = (__low2float(a23) + __low2float(b23) + __low2float(c23) +
                        __low2float(d23)) *
                       0.25f;
            float v3 = (__high2float(a23) + __high2float(b23) +
                        __high2float(c23) + __high2float(d23)) *
                       0.25f;
            rmsnorm_neox_rope_d128_r64_warp(
                v0, v1, v2, v3, k_norm_w,
                cos_sin_cache + static_cast<int64_t>(pos - 3) * 64, lane,
                rms_eps);
            const half2 o01 = __floats2half2_rn(v0, v1);
            const half2 o23 = __floats2half2_rn(v2, v3);
            uint2 out_v;
            out_v.x = *reinterpret_cast<const unsigned int*>(&o01);
            out_v.y = *reinterpret_cast<const unsigned int*>(&o23);
            const int64_t dst_off =
                (static_cast<int64_t>(phys_block) * page_size_idx + page_off) *
                    128 +
                lane * 4;
            *reinterpret_cast<uint2*>(k_idx_cache + dst_off) = out_v;
          }
        }
      }

      if (out_state_slots != nullptr) {
        const int32_t dst_slot = __ldg(out_state_slots + seq_start + warp);
        if (dst_slot >= 0) {
          *reinterpret_cast<uint2*>(
              raw_k_ring + (static_cast<int64_t>(dst_slot) * 4 + 0) * 128 +
              lane * 4) = cur0;
          *reinterpret_cast<uint2*>(
              raw_k_ring + (static_cast<int64_t>(dst_slot) * 4 + 1) * 128 +
              lane * 4) = cur1;
          *reinterpret_cast<uint2*>(
              raw_k_ring + (static_cast<int64_t>(dst_slot) * 4 + 2) * 128 +
              lane * 4) = cur2;
          *reinterpret_cast<uint2*>(
              raw_k_ring + (static_cast<int64_t>(dst_slot) * 4 + 3) * 128 +
              lane * 4) = cur3;
        }
      } else if (warp == seq_len - 1) {
        *reinterpret_cast<uint2*>(
            raw_k_ring + (static_cast<int64_t>(in_slot) * 4 + 0) * 128 +
            lane * 4) = cur0;
        *reinterpret_cast<uint2*>(
            raw_k_ring + (static_cast<int64_t>(in_slot) * 4 + 1) * 128 +
            lane * 4) = cur1;
        *reinterpret_cast<uint2*>(
            raw_k_ring + (static_cast<int64_t>(in_slot) * 4 + 2) * 128 +
            lane * 4) = cur2;
        *reinterpret_cast<uint2*>(
            raw_k_ring + (static_cast<int64_t>(in_slot) * 4 + 3) * 128 +
            lane * 4) = cur3;
      }
    }
    return;
  }

  // Fallback for small prefill with seq_len > 8 (warp 0 runs sequentially).
  if (warp != 0) return;

  uint2 cur0 = __ldg(reinterpret_cast<const uint2*>(
      raw_k_ring + (static_cast<int64_t>(in_slot) * 4 + 0) * 128 + lane * 4));
  uint2 cur1 = __ldg(reinterpret_cast<const uint2*>(
      raw_k_ring + (static_cast<int64_t>(in_slot) * 4 + 1) * 128 + lane * 4));
  uint2 cur2 = __ldg(reinterpret_cast<const uint2*>(
      raw_k_ring + (static_cast<int64_t>(in_slot) * 4 + 2) * 128 + lane * 4));
  uint2 cur3 = __ldg(reinterpret_cast<const uint2*>(
      raw_k_ring + (static_cast<int64_t>(in_slot) * 4 + 3) * 128 + lane * 4));

  for (int32_t step = 0; step < seq_len; ++step) {
    const int32_t tok = seq_start + step;
    const int32_t pos = __ldg(positions + tok);
    if (pos >= 0) {
      const __half* src = qk_raw + static_cast<int64_t>(tok) * qk_stride +
                          k_col_off + lane * 4;
      const uint2 raw = __ldg(reinterpret_cast<const uint2*>(src));
      const int32_t idx = pos & 3;
      if (idx == 0)
        cur0 = raw;
      else if (idx == 1)
        cur1 = raw;
      else if (idx == 2)
        cur2 = raw;
      else
        cur3 = raw;

      if (pos >= 3 && idx == 3) {
        const int32_t cblock = pos >> 2;
        const int32_t logical_page = cblock / page_size_idx;
        const int32_t page_off = cblock - logical_page * page_size_idx;
        if (logical_page >= 0 && logical_page < max_pages) {
          const int32_t phys_block = __ldg(
              block_table + static_cast<int64_t>(seq) * max_pages + logical_page);
          if (phys_block >= 0) {
            const half2 a01 = *reinterpret_cast<const half2*>(&cur0.x);
            const half2 a23 = *reinterpret_cast<const half2*>(&cur0.y);
            const half2 b01 = *reinterpret_cast<const half2*>(&cur1.x);
            const half2 b23 = *reinterpret_cast<const half2*>(&cur1.y);
            const half2 c01 = *reinterpret_cast<const half2*>(&cur2.x);
            const half2 c23 = *reinterpret_cast<const half2*>(&cur2.y);
            const half2 d01 = *reinterpret_cast<const half2*>(&cur3.x);
            const half2 d23 = *reinterpret_cast<const half2*>(&cur3.y);
            float v0 = (__low2float(a01) + __low2float(b01) + __low2float(c01) +
                        __low2float(d01)) *
                       0.25f;
            float v1 = (__high2float(a01) + __high2float(b01) +
                        __high2float(c01) + __high2float(d01)) *
                       0.25f;
            float v2 = (__low2float(a23) + __low2float(b23) + __low2float(c23) +
                        __low2float(d23)) *
                       0.25f;
            float v3 = (__high2float(a23) + __high2float(b23) +
                        __high2float(c23) + __high2float(d23)) *
                       0.25f;
            rmsnorm_neox_rope_d128_r64_warp(
                v0, v1, v2, v3, k_norm_w,
                cos_sin_cache + static_cast<int64_t>(pos - 3) * 64, lane,
                rms_eps);
            const half2 o01 = __floats2half2_rn(v0, v1);
            const half2 o23 = __floats2half2_rn(v2, v3);
            uint2 out_v;
            out_v.x = *reinterpret_cast<const unsigned int*>(&o01);
            out_v.y = *reinterpret_cast<const unsigned int*>(&o23);
            const int64_t dst_off =
                (static_cast<int64_t>(phys_block) * page_size_idx + page_off) *
                    128 +
                lane * 4;
            *reinterpret_cast<uint2*>(k_idx_cache + dst_off) = out_v;
          }
        }
      }
    }
    if (out_state_slots != nullptr) {
      const int32_t dst_slot = __ldg(out_state_slots + tok);
      if (dst_slot >= 0) {
        *reinterpret_cast<uint2*>(
            raw_k_ring + (static_cast<int64_t>(dst_slot) * 4 + 0) * 128 +
            lane * 4) = cur0;
        *reinterpret_cast<uint2*>(
            raw_k_ring + (static_cast<int64_t>(dst_slot) * 4 + 1) * 128 +
            lane * 4) = cur1;
        *reinterpret_cast<uint2*>(
            raw_k_ring + (static_cast<int64_t>(dst_slot) * 4 + 2) * 128 +
            lane * 4) = cur2;
        *reinterpret_cast<uint2*>(
            raw_k_ring + (static_cast<int64_t>(dst_slot) * 4 + 3) * 128 +
            lane * 4) = cur3;
      }
    }
  }
  if (out_state_slots == nullptr) {
    *reinterpret_cast<uint2*>(
        raw_k_ring + (static_cast<int64_t>(in_slot) * 4 + 0) * 128 + lane * 4) =
        cur0;
    *reinterpret_cast<uint2*>(
        raw_k_ring + (static_cast<int64_t>(in_slot) * 4 + 1) * 128 + lane * 4) =
        cur1;
    *reinterpret_cast<uint2*>(
        raw_k_ring + (static_cast<int64_t>(in_slot) * 4 + 2) * 128 + lane * 4) =
        cur2;
    *reinterpret_cast<uint2*>(
        raw_k_ring + (static_cast<int64_t>(in_slot) * 4 + 3) * 128 + lane * 4) =
        cur3;
  }
}

// Branchless finite FP32 -> OCP FP8 E4M3FN round-to-nearest-even (max 448.0).
// Bit-exact match with rope_kv.cu fp32_to_fp8_e4m3fn.
__device__ __forceinline__ uint8_t qsa_fp32_to_fp8_e4m3fn(float x) {
  if (isnan(x)) return 0u;
  const uint32_t raw_bits = __float_as_uint(x);
  const uint32_t sign = (raw_bits >> 24) & 0x80u;
  const float val = fminf(fabsf(x), 448.0f);
  const uint32_t bits = __float_as_uint(val);
  const uint32_t rounded = (bits + 0x7FFFFu + ((bits >> 20) & 1u)) >> 20;
  int32_t normal = static_cast<int32_t>(rounded) - 960;
  normal = (normal < 8) ? 8 : ((normal > 126) ? 126 : normal);
  int32_t sub = __float2int_rn(val * 512.0f);
  sub = (sub < 0) ? 0 : ((sub > 8) ? 8 : sub);
  const uint32_t mag = (val < 0.015625f) ? static_cast<uint32_t>(sub)
                                         : static_cast<uint32_t>(normal);
  return static_cast<uint8_t>(sign | mag);
}

// Single-launch fused QSA QK-norm + NeoX-RoPE + FP16/INT8/FP8 KV-cache write +
// QSA pre-indexer (D=256, rotary_dim=64, idx_dim=128). Runs kv_blocks CTAs for
// Q/K/V and (q_blocks + num_seqs) CTAs for QSA pre-indexer in parallel on
// idle SMs, hiding 100% of qsa_pre_index latency (~60-140 us/rd!).
template <OnecatKvCodec kCodec>
__global__ __launch_bounds__(256, 4) void
qsa_qk_norm_rope_kv_write_and_pre_index_d256_r64_kernel(
    __half* __restrict__ q, __half* __restrict__ k,
    const __half* __restrict__ v, const __half* __restrict__ q_norm_w,
    const __half* __restrict__ k_norm_w,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ slot_mapping, void* __restrict__ k_cache,
    void* __restrict__ v_cache, float* __restrict__ k_scales,
    float* __restrict__ v_scales, const __half* __restrict__ qk_raw,
    const __half* __restrict__ idx_q_norm_w,
    const __half* __restrict__ idx_k_norm_w,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ out_state_slots,
    __half* __restrict__ raw_k_ring, __half* __restrict__ k_idx_cache,
    __half* __restrict__ q_idx_out, int32_t num_seqs, int32_t num_tokens,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t idx_heads,
    int32_t page_size_idx, int32_t max_pages, int32_t kv_blocks,
    int32_t q_blocks, float rms_eps, bool gemma_norm) {
  __shared__ union {
    struct {
      float buf[256];
      float warp[8];
      float warp_v[8];
    } kv;
    struct {
      __align__(16) uint2 old_k[4][32];
      __align__(16) uint2 new_k[8][32];
      int32_t pos[8];
    } idx;
  } sm;

  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  if (bx < kv_blocks) {
    const int32_t total_heads = num_q_heads + num_kv_heads;
    const int32_t tok = bx / total_heads;
    const int32_t head_global = bx - tok * total_heads;
    const bool is_q = head_global < num_q_heads;
    const int32_t head_idx = is_q ? head_global : (head_global - num_q_heads);

    __half* target =
        is_q ? (q + (static_cast<int64_t>(tok) * num_q_heads + head_idx) * 256)
             : (k + (static_cast<int64_t>(tok) * num_kv_heads + head_idx) * 256);
    const __half* nw = is_q ? q_norm_w : k_norm_w;

    const float val = __half2float(__ldg(target + tid));
    sm.kv.buf[tid] = val;
    if (nw != nullptr) {
      float sq = val * val;
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        sq += __shfl_down_sync(0xffffffffu, sq, offset);
      }
      if (lane == 0) sm.kv.warp[warp] = sq;
      __syncthreads();
      float wsum = (lane < 8) ? sm.kv.warp[lane] : 0.0f;
#pragma unroll
      for (int offset = 4; offset > 0; offset >>= 1) {
        wsum += __shfl_down_sync(0xffffffffu, wsum, offset);
      }
      const float rstd =
          rsqrtf(__shfl_sync(0xffffffffu, wsum, 0) * (1.0f / 256.0f) + rms_eps);
      float w = __half2float(__ldg(nw + tid));
      if (gemma_norm) w += 1.0f;
      sm.kv.buf[tid] = val * rstd * w;
    }
    __syncthreads();

    if (tid < 32) {
      const int32_t pos = __ldg(positions + tok);
      const float* cos_ptr = cos_sin_cache + static_cast<int64_t>(pos) * 64;
      const float c = __ldg(cos_ptr + tid);
      const float s = __ldg(cos_ptr + 32 + tid);
      const float x1 = sm.kv.buf[tid];
      const float x2 = sm.kv.buf[tid + 32];
      sm.kv.buf[tid] = fmaf(x1, c, -x2 * s);
      sm.kv.buf[tid + 32] = fmaf(x2, c, x1 * s);
    }
    __syncthreads();

    const float out_f = sm.kv.buf[tid];
    const __half out_h = __float2half_rn(out_f);
    target[tid] = out_h;
    if (!is_q) {
      const int32_t slot = __ldg(slot_mapping + tok);
      if (slot >= 0) {
        const int64_t slot_head_idx =
            static_cast<int64_t>(slot) * num_kv_heads + head_idx;
        const int64_t kv_base = slot_head_idx * 256;
        const __half* v_src =
            v + (static_cast<int64_t>(tok) * num_kv_heads + head_idx) * 256;
        if constexpr (kCodec == ONECAT_KV_FP16) {
          static_cast<__half*>(k_cache)[kv_base + tid] = out_h;
          static_cast<__half*>(v_cache)[kv_base + tid] = __ldg(v_src + tid);
        } else if constexpr (kCodec == ONECAT_KV_TQ4_NC) {
          const float vv = __half2float(__ldg(v_src + tid));
          const float rk = onecat::tq4::h8_warp_norm(out_f, lane);
          const float rv = onecat::tq4::h8_warp_norm(vv, lane);
          float k_ss = rk * rk;
          float v_ss = rv * rv;
#pragma unroll
          for (int offset = 16; offset > 0; offset >>= 1) {
            k_ss += __shfl_xor_sync(0xffffffffu, k_ss, offset);
            v_ss += __shfl_xor_sync(0xffffffffu, v_ss, offset);
          }
          if (lane == 0) {
            sm.kv.warp[warp] = k_ss;
            sm.kv.warp_v[warp] = v_ss;
          }
          __syncthreads();
          float kw = (lane < 8) ? sm.kv.warp[lane] : 0.0f;
          float vw = (lane < 8) ? sm.kv.warp_v[lane] : 0.0f;
#pragma unroll
          for (int offset = 4; offset > 0; offset >>= 1) {
            kw += __shfl_xor_sync(0xffffffffu, kw, offset);
            vw += __shfl_xor_sync(0xffffffffu, vw, offset);
          }
          const float k_norm_sq = __shfl_sync(0xffffffffu, kw, 0);
          const float v_norm_sq = __shfl_sync(0xffffffffu, vw, 0);
          const float k_inv_rms =
              rsqrtf(fmaxf(k_norm_sq * (1.0f / 256.0f), 1e-12f));
          const float v_inv_rms =
              rsqrtf(fmaxf(v_norm_sq * (1.0f / 256.0f), 1e-12f));
          const uint8_t qk = onecat::tq4::quantize_scalar(rk * k_inv_rms);
          const uint8_t qv = onecat::tq4::quantize_scalar(rv * v_inv_rms);
          const float ck = onecat::tq4::centroid(qk);
          const float cv = onecat::tq4::centroid(qv);
          float qk_ss = ck * ck;
          float qv_ss = cv * cv;
#pragma unroll
          for (int offset = 16; offset > 0; offset >>= 1) {
            qk_ss += __shfl_xor_sync(0xffffffffu, qk_ss, offset);
            qv_ss += __shfl_xor_sync(0xffffffffu, qv_ss, offset);
          }
          __syncthreads();
          if (lane == 0) {
            sm.kv.warp[warp] = qk_ss;
            sm.kv.warp_v[warp] = qv_ss;
          }
          __syncthreads();
          float qkw = (lane < 8) ? sm.kv.warp[lane] : 0.0f;
          float qvw = (lane < 8) ? sm.kv.warp_v[lane] : 0.0f;
#pragma unroll
          for (int offset = 4; offset > 0; offset >>= 1) {
            qkw += __shfl_xor_sync(0xffffffffu, qkw, offset);
            qvw += __shfl_xor_sync(0xffffffffu, qvw, offset);
          }
          const float qk_norm_sq = __shfl_sync(0xffffffffu, qkw, 0);
          const float qv_norm_sq = __shfl_sync(0xffffffffu, qvw, 0);
          const uint32_t qk_hi =
              __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(qk), 1);
          const uint32_t qv_hi =
              __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(qv), 1);
          if ((tid & 1) == 0) {
            const int64_t byte_off = (kv_base >> 1) + (tid >> 1);
            static_cast<uint8_t*>(k_cache)[byte_off] =
                static_cast<uint8_t>((static_cast<uint32_t>(qk) & 15u) |
                                     ((qk_hi & 15u) << 4));
            static_cast<uint8_t*>(v_cache)[byte_off] =
                static_cast<uint8_t>((static_cast<uint32_t>(qv) & 15u) |
                                     ((qv_hi & 15u) << 4));
          }
          if (tid == 0) {
            k_scales[slot_head_idx] =
                (k_norm_sq > 1e-12f)
                    ? sqrtf(k_norm_sq / fmaxf(qk_norm_sq, 1e-12f))
                    : 0.0f;
            v_scales[slot_head_idx] =
                (v_norm_sq > 1e-12f)
                    ? sqrtf(v_norm_sq / fmaxf(qv_norm_sq, 1e-12f))
                    : 0.0f;
          }
        } else {
          const float vv = __half2float(__ldg(v_src + tid));
          float k_amax = fabsf(out_f);
          float v_amax = fabsf(vv);
#pragma unroll
          for (int offset = 16; offset > 0; offset >>= 1) {
            k_amax = fmaxf(k_amax, __shfl_xor_sync(0xffffffffu, k_amax, offset));
            v_amax = fmaxf(v_amax, __shfl_xor_sync(0xffffffffu, v_amax, offset));
          }
          if (lane == 0) {
            sm.kv.warp[warp] = k_amax;
            sm.kv.warp_v[warp] = v_amax;
          }
          __syncthreads();
          float kw = (lane < 8) ? sm.kv.warp[lane] : 0.0f;
          float vw = (lane < 8) ? sm.kv.warp_v[lane] : 0.0f;
#pragma unroll
          for (int offset = 4; offset > 0; offset >>= 1) {
            kw = fmaxf(kw, __shfl_xor_sync(0xffffffffu, kw, offset));
            vw = fmaxf(vw, __shfl_xor_sync(0xffffffffu, vw, offset));
          }
          const float k_max = __shfl_sync(0xffffffffu, kw, 0);
          const float v_max = __shfl_sync(0xffffffffu, vw, 0);
          if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
            const float k_scale = fmaxf(k_max * (1.0f / 127.0f), 1e-6f);
            const float v_scale = fmaxf(v_max * (1.0f / 127.0f), 1e-6f);
            const float k_inv = 1.0f / k_scale;
            const float v_inv = 1.0f / v_scale;
            const float qk = fminf(fmaxf(rintf(out_f * k_inv), -127.0f), 127.0f);
            const float qv = fminf(fmaxf(rintf(vv * v_inv), -127.0f), 127.0f);
            static_cast<int8_t*>(k_cache)[kv_base + tid] =
                static_cast<int8_t>(static_cast<int32_t>(qk));
            static_cast<int8_t*>(v_cache)[kv_base + tid] =
                static_cast<int8_t>(static_cast<int32_t>(qv));
            if (tid == 0) {
              k_scales[slot_head_idx] = k_scale;
              v_scales[slot_head_idx] = v_scale;
            }
          } else {
            const float k_scale = fmaxf(k_max * (1.0f / 448.0f), 1e-6f);
            const float v_scale = fmaxf(v_max * (1.0f / 448.0f), 1e-6f);
            const float k_inv = 1.0f / k_scale;
            const float v_inv = 1.0f / v_scale;
            static_cast<uint8_t*>(k_cache)[kv_base + tid] =
                qsa_fp32_to_fp8_e4m3fn(out_f * k_inv);
            static_cast<uint8_t*>(v_cache)[kv_base + tid] =
                qsa_fp32_to_fp8_e4m3fn(vv * v_inv);
            if (tid == 0) {
              k_scales[slot_head_idx] = k_scale;
              v_scales[slot_head_idx] = v_scale;
            }
          }
        }
      }
    }
    return;
  }

  const int32_t ibx = bx - kv_blocks;
  if (ibx < q_blocks) {
    const int32_t row_head = ibx * 8 + warp;
    if (row_head >= num_tokens * idx_heads) return;
    const int32_t tok = row_head / idx_heads;
    const int32_t h = row_head - tok * idx_heads;
    const int32_t pos = __ldg(positions + tok);
    const int32_t safe_pos = (pos >= 0) ? pos : 0;
    const __half* src =
        qk_raw + (static_cast<int64_t>(tok) * (idx_heads + 1) + h) * 128 +
        lane * 4;
    const uint2 qraw = __ldg(reinterpret_cast<const uint2*>(src));
    const half2 q01 = *reinterpret_cast<const half2*>(&qraw.x);
    const half2 q23 = *reinterpret_cast<const half2*>(&qraw.y);
    float v0 = __low2float(q01), v1 = __high2float(q01);
    float v2 = __low2float(q23), v3 = __high2float(q23);
    rmsnorm_neox_rope_d128_r64_warp(
        v0, v1, v2, v3, idx_q_norm_w,
        cos_sin_cache + static_cast<int64_t>(safe_pos) * 64, lane, rms_eps);
    const half2 o01 = __floats2half2_rn(v0, v1);
    const half2 o23 = __floats2half2_rn(v2, v3);
    uint2 out_v;
    out_v.x = *reinterpret_cast<const unsigned int*>(&o01);
    out_v.y = *reinterpret_cast<const unsigned int*>(&o23);
    *reinterpret_cast<uint2*>(q_idx_out + static_cast<int64_t>(row_head) * 128 +
                              lane * 4) = out_v;
    return;
  }

  const int32_t seq = ibx - q_blocks;
  if (seq >= num_seqs) return;
  const int32_t in_slot = __ldg(state_slots + seq);
  if (in_slot < 0) return;
  const int32_t seq_start = __ldg(query_start_loc + seq);
  const int32_t seq_end = __ldg(query_start_loc + seq + 1);
  const int32_t seq_len = seq_end - seq_start;
  if (seq_len <= 0 || seq_len > 8) return;

  const int32_t qk_stride = (idx_heads + 1) * 128;
  const int32_t k_col_off = idx_heads * 128;

  if (warp < 4) {
    sm.idx.old_k[warp][lane] = __ldg(reinterpret_cast<const uint2*>(
        raw_k_ring + (static_cast<int64_t>(in_slot) * 4 + warp) * 128 +
        lane * 4));
  }
  if (warp < seq_len) {
    const int32_t tok = seq_start + warp;
    const int32_t pos = __ldg(positions + tok);
    if (lane == 0) sm.idx.pos[warp] = pos;
    if (pos >= 0) {
      sm.idx.new_k[warp][lane] = __ldg(reinterpret_cast<const uint2*>(
          qk_raw + static_cast<int64_t>(tok) * qk_stride + k_col_off +
          lane * 4));
    }
  }
  __syncthreads();

  if (warp < seq_len) {
    int32_t src0 = -1, src1 = -1, src2 = -1, src3 = -1;
    for (int32_t s = 0; s <= warp; ++s) {
      const int32_t ps = sm.idx.pos[s];
      if (ps >= 0) {
        const int32_t m = ps & 3;
        if (m == 0)
          src0 = s;
        else if (m == 1)
          src1 = s;
        else if (m == 2)
          src2 = s;
        else
          src3 = s;
      }
    }
    const uint2 cur0 = (src0 >= 0) ? sm.idx.new_k[src0][lane] : sm.idx.old_k[0][lane];
    const uint2 cur1 = (src1 >= 0) ? sm.idx.new_k[src1][lane] : sm.idx.old_k[1][lane];
    const uint2 cur2 = (src2 >= 0) ? sm.idx.new_k[src2][lane] : sm.idx.old_k[2][lane];
    const uint2 cur3 = (src3 >= 0) ? sm.idx.new_k[src3][lane] : sm.idx.old_k[3][lane];

    const int32_t pos = sm.idx.pos[warp];
    if (pos >= 3 && (pos & 3) == 3) {
      const int32_t cblock = pos >> 2;
      const int32_t logical_page = cblock / page_size_idx;
      const int32_t page_off = cblock - logical_page * page_size_idx;
      if (logical_page >= 0 && logical_page < max_pages) {
        const int32_t phys_block = __ldg(
            block_table + static_cast<int64_t>(seq) * max_pages + logical_page);
        if (phys_block >= 0) {
          const half2 a01 = *reinterpret_cast<const half2*>(&cur0.x);
          const half2 a23 = *reinterpret_cast<const half2*>(&cur0.y);
          const half2 b01 = *reinterpret_cast<const half2*>(&cur1.x);
          const half2 b23 = *reinterpret_cast<const half2*>(&cur1.y);
          const half2 c01 = *reinterpret_cast<const half2*>(&cur2.x);
          const half2 c23 = *reinterpret_cast<const half2*>(&cur2.y);
          const half2 d01 = *reinterpret_cast<const half2*>(&cur3.x);
          const half2 d23 = *reinterpret_cast<const half2*>(&cur3.y);
          float v0 = (__low2float(a01) + __low2float(b01) + __low2float(c01) +
                      __low2float(d01)) *
                     0.25f;
          float v1 = (__high2float(a01) + __high2float(b01) + __high2float(c01) +
                      __high2float(d01)) *
                     0.25f;
          float v2 = (__low2float(a23) + __low2float(b23) + __low2float(c23) +
                      __low2float(d23)) *
                     0.25f;
          float v3 = (__high2float(a23) + __high2float(b23) + __high2float(c23) +
                      __high2float(d23)) *
                     0.25f;
          rmsnorm_neox_rope_d128_r64_warp(
              v0, v1, v2, v3, idx_k_norm_w,
              cos_sin_cache + static_cast<int64_t>(pos - 3) * 64, lane, rms_eps);
          const half2 o01 = __floats2half2_rn(v0, v1);
          const half2 o23 = __floats2half2_rn(v2, v3);
          uint2 out_v;
          out_v.x = *reinterpret_cast<const unsigned int*>(&o01);
          out_v.y = *reinterpret_cast<const unsigned int*>(&o23);
          const int64_t dst_off =
              (static_cast<int64_t>(phys_block) * page_size_idx + page_off) *
                  128 +
              lane * 4;
          *reinterpret_cast<uint2*>(k_idx_cache + dst_off) = out_v;
        }
      }
    }

    if (out_state_slots != nullptr) {
      const int32_t dst_slot = __ldg(out_state_slots + seq_start + warp);
      if (dst_slot >= 0) {
        *reinterpret_cast<uint2*>(
            raw_k_ring + (static_cast<int64_t>(dst_slot) * 4 + 0) * 128 +
            lane * 4) = cur0;
        *reinterpret_cast<uint2*>(
            raw_k_ring + (static_cast<int64_t>(dst_slot) * 4 + 1) * 128 +
            lane * 4) = cur1;
        *reinterpret_cast<uint2*>(
            raw_k_ring + (static_cast<int64_t>(dst_slot) * 4 + 2) * 128 +
            lane * 4) = cur2;
        *reinterpret_cast<uint2*>(
            raw_k_ring + (static_cast<int64_t>(dst_slot) * 4 + 3) * 128 +
            lane * 4) = cur3;
      }
    } else if (warp == seq_len - 1) {
      *reinterpret_cast<uint2*>(
          raw_k_ring + (static_cast<int64_t>(in_slot) * 4 + 0) * 128 +
          lane * 4) = cur0;
      *reinterpret_cast<uint2*>(
          raw_k_ring + (static_cast<int64_t>(in_slot) * 4 + 1) * 128 +
          lane * 4) = cur1;
      *reinterpret_cast<uint2*>(
          raw_k_ring + (static_cast<int64_t>(in_slot) * 4 + 2) * 128 +
          lane * 4) = cur2;
      *reinterpret_cast<uint2*>(
          raw_k_ring + (static_cast<int64_t>(in_slot) * 4 + 3) * 128 +
          lane * 4) = cur3;
    }
  }
}


}  // namespace

// ============================================================================
// Public C ABI Exports
// ============================================================================

extern "C" {

OnecatStatus onecat_attn_qsa_pre_index_fp16(const OnecatQsaPreIndexDesc* desc,
                                            OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_attn_qsa_pre_index_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_seqs = desc->num_seqs;
  const int32_t num_tokens = desc->num_tokens;
  const int32_t idx_heads = desc->idx_heads;
  const int32_t idx_dim = desc->idx_dim;
  const int32_t rotary_dim = desc->rotary_dim;
  const int32_t page_size_idx = desc->page_size_idx;
  const int32_t max_pages = desc->max_pages;
  const float rms_eps = desc->rms_eps;
  const bool compute_q = desc->compute_q;
  const bool write_ring = desc->write_ring;
  if (num_seqs < 0 || num_tokens < 0 || idx_heads <= 0 || idx_dim != 128 ||
      rotary_dim != 64 || page_size_idx <= 0 || max_pages <= 0) {
    onecat::detail::set_last_error(
        "onecat_attn_qsa_pre_index_fp16: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_seqs == 0 || num_tokens == 0) {
    return ONECAT_OK;
  }
  if (desc->qk_raw == nullptr || desc->q_norm_w == nullptr ||
      desc->k_norm_w == nullptr || desc->cos_sin_cache == nullptr ||
      desc->positions == nullptr || desc->query_start_loc == nullptr ||
      desc->block_table == nullptr || desc->state_slots == nullptr ||
      desc->raw_k_ring == nullptr || desc->k_idx_cache == nullptr ||
      (compute_q && desc->q_idx_out == nullptr)) {
    onecat::detail::set_last_error(
        "onecat_attn_qsa_pre_index_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_attn_qsa_pre_index_fp16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  if (num_tokens <= 64 && write_ring) {
    const int32_t q_blocks =
        compute_q ? ((num_tokens * idx_heads + 7) / 8) : 0;
    const int32_t r_blocks = num_seqs;
    const unsigned int total_blocks =
        static_cast<unsigned int>(q_blocks + r_blocks);
    qsa_pre_index_decode_fused_d128_r64_kernel<<<total_blocks, 256, 0,
                                                 cu_stream>>>(
        static_cast<const __half*>(desc->qk_raw),
        static_cast<const __half*>(desc->q_norm_w),
        static_cast<const __half*>(desc->k_norm_w),
        static_cast<const float*>(desc->cos_sin_cache), desc->positions,
        desc->query_start_loc, desc->block_table, desc->state_slots,
        desc->out_state_slots, static_cast<__half*>(desc->raw_k_ring),
        static_cast<__half*>(desc->k_idx_cache),
        static_cast<__half*>(desc->q_idx_out), num_seqs, num_tokens, idx_heads,
        page_size_idx, max_pages, q_blocks, rms_eps);
    return onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_attn_qsa_pre_index_fp16(fused)");
  }

  if (compute_q) {
    const int32_t total_qh = num_tokens * idx_heads;
    const unsigned int q_blocks = static_cast<unsigned int>((total_qh + 3) / 4);
    qsa_pre_index_q_d128_r64_kernel<<<q_blocks, 128, 0, cu_stream>>>(
        static_cast<const __half*>(desc->qk_raw),
        static_cast<const __half*>(desc->q_norm_w),
        static_cast<const float*>(desc->cos_sin_cache), desc->positions,
        static_cast<__half*>(desc->q_idx_out), num_tokens, idx_heads, rms_eps);
    OnecatStatus st = onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_attn_qsa_pre_index_fp16(q)");
    if (st != ONECAT_OK) {
      return st;
    }
  }

  const unsigned int k_blocks = static_cast<unsigned int>((num_tokens + 3) / 4);
  qsa_pre_index_k_compress_d128_r64_kernel<<<k_blocks, 128, 0, cu_stream>>>(
      static_cast<const __half*>(desc->qk_raw),
      static_cast<const __half*>(desc->k_norm_w),
      static_cast<const float*>(desc->cos_sin_cache), desc->positions,
      desc->query_start_loc, desc->block_table, desc->state_slots,
      static_cast<const __half*>(desc->raw_k_ring),
      static_cast<__half*>(desc->k_idx_cache), num_seqs, num_tokens, idx_heads,
      page_size_idx, max_pages, rms_eps);
  OnecatStatus st2 = onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_attn_qsa_pre_index_fp16(k_compress)");
  if (st2 != ONECAT_OK) {
    return st2;
  }

  if (write_ring) {
    const unsigned int r_blocks = static_cast<unsigned int>((num_seqs + 3) / 4);
    qsa_pre_index_k_ring_update_kernel<<<r_blocks, 128, 0, cu_stream>>>(
        static_cast<const __half*>(desc->qk_raw), desc->positions,
        desc->query_start_loc, desc->state_slots, desc->out_state_slots,
        static_cast<__half*>(desc->raw_k_ring), num_seqs, idx_heads);
    return onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_attn_qsa_pre_index_fp16(ring_update)");
  }
  return ONECAT_OK;
}

OnecatStatus onecat_qsa_qk_norm_rope_kv_write_and_pre_index_quant(
    const OnecatQsaFusedPrepDesc* desc, OnecatKvCodec kv_codec,
    float* k_scales, float* v_scales, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_qsa_qk_norm_rope_kv_write_and_pre_index_quant: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_seqs = desc->num_seqs;
  const int32_t num_tokens = desc->num_tokens;
  if (num_seqs == 0 || num_tokens == 0) return ONECAT_OK;
  const bool needs_scales = (kv_codec == ONECAT_KV_INT8_PER_TOKEN_HEAD ||
                             kv_codec == ONECAT_KV_FP8_E4M3 ||
                             kv_codec == ONECAT_KV_TQ4_NC);
  if (kv_codec != ONECAT_KV_FP16 && !needs_scales) {
    onecat::detail::set_last_error(
        "onecat_qsa_qk_norm_rope_kv_write_and_pre_index_quant: unsupported codec");
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (desc->q == nullptr || desc->k == nullptr || desc->v == nullptr ||
      desc->cos_sin_cache == nullptr || desc->positions == nullptr ||
      desc->slot_mapping == nullptr || desc->k_cache == nullptr ||
      desc->v_cache == nullptr || desc->qk_raw == nullptr ||
      desc->idx_k_norm_w == nullptr || desc->query_start_loc == nullptr ||
      desc->block_table == nullptr || desc->state_slots == nullptr ||
      desc->raw_k_ring == nullptr || desc->k_idx_cache == nullptr ||
      (needs_scales && (k_scales == nullptr || v_scales == nullptr)) ||
      (desc->compute_q &&
       (desc->idx_q_norm_w == nullptr || desc->q_idx_out == nullptr))) {
    onecat::detail::set_last_error(
        "onecat_qsa_qk_norm_rope_kv_write_and_pre_index_quant: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_qsa_qk_norm_rope_kv_write_and_pre_index_quant");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t kv_blocks =
      num_tokens * (desc->num_q_heads + desc->num_kv_heads);
  const int32_t q_blocks =
      desc->compute_q ? ((num_tokens * desc->idx_heads + 7) / 8) : 0;
  const int32_t total_blocks = kv_blocks + q_blocks + num_seqs;
  auto launch = [&](auto codec_tag) {
    constexpr OnecatKvCodec kCodec = decltype(codec_tag)::value;
    qsa_qk_norm_rope_kv_write_and_pre_index_d256_r64_kernel<kCodec><<<
        static_cast<unsigned int>(total_blocks), 256u, 0, cu_stream>>>(
        static_cast<__half*>(desc->q), static_cast<__half*>(desc->k),
        static_cast<const __half*>(desc->v),
        static_cast<const __half*>(desc->q_norm_w),
        static_cast<const __half*>(desc->k_norm_w),
        static_cast<const float*>(desc->cos_sin_cache), desc->positions,
        desc->slot_mapping, desc->k_cache, desc->v_cache, k_scales, v_scales,
        static_cast<const __half*>(desc->qk_raw),
        static_cast<const __half*>(desc->idx_q_norm_w),
        static_cast<const __half*>(desc->idx_k_norm_w), desc->query_start_loc,
        desc->block_table, desc->state_slots, desc->out_state_slots,
        static_cast<__half*>(desc->raw_k_ring),
        static_cast<__half*>(desc->k_idx_cache),
        static_cast<__half*>(desc->q_idx_out), num_seqs, num_tokens,
        desc->num_q_heads, desc->num_kv_heads, desc->idx_heads,
        desc->page_size_idx, desc->max_pages, kv_blocks, q_blocks,
        desc->rms_eps, desc->gemma_norm);
  };
  if (kv_codec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
    launch(std::integral_constant<OnecatKvCodec, ONECAT_KV_INT8_PER_TOKEN_HEAD>{});
  } else if (kv_codec == ONECAT_KV_FP8_E4M3) {
    launch(std::integral_constant<OnecatKvCodec, ONECAT_KV_FP8_E4M3>{});
  } else if (kv_codec == ONECAT_KV_TQ4_NC) {
    launch(std::integral_constant<OnecatKvCodec, ONECAT_KV_TQ4_NC>{});
  } else {
    launch(std::integral_constant<OnecatKvCodec, ONECAT_KV_FP16>{});
  }
  return onecat::detail::check_cuda(
      cudaGetLastError(),
      "onecat_qsa_qk_norm_rope_kv_write_and_pre_index_quant");
}

OnecatStatus onecat_qsa_qk_norm_rope_kv_write_and_pre_index_fp16(
    const OnecatQsaFusedPrepDesc* desc, OnecatStream stream) {
  return onecat_qsa_qk_norm_rope_kv_write_and_pre_index_quant(
      desc, ONECAT_KV_FP16, nullptr, nullptr, stream);
}

}  // extern "C"
