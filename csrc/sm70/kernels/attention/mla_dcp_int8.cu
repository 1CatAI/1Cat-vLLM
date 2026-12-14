// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 Attention: MLA FP16 Sliding Window Ring, Per-64-Group
// Symmetric INT8 Paged Latent KV, DCP-Sharded HMMA884 Attention & FP32 LSE /
// Sink / Inverse-RoPE Combine (SM70 Volta AOT).
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0 on SM70.

#include "mla_common.cuh"
#include "comm/comm_internal.hpp"

namespace {

__host__ __device__ __forceinline__ int32_t mla_dcp_pow2_shift(int32_t x) {
  int32_t s = 0;
  while ((1 << s) < x && s < 16) ++s;
  return s;
}

__device__ __forceinline__ int32_t mla_dcp_filter_block(
    int32_t vb, int32_t dcp_mask, int32_t dcp_shift, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block) {
  if (vb < 0) return -1;
  if (vb == virtual_dummy_block) return phys_dummy_block;
  if (dcp_mask == 0) return vb;
  return ((vb & dcp_mask) == dcp_rank) ? (vb >> dcp_shift) : -1;
}

__device__ __forceinline__ uint4 dequant_i8x8_to_h2x4(uint2 raw8, float sc) {
  const int32_t w0 = static_cast<int32_t>(raw8.x), w1 = static_cast<int32_t>(raw8.y);
  const half2 h0 = __floats2half2_rn(float(int8_t(w0 & 0xFF)) * sc, float(int8_t((w0 >> 8) & 0xFF)) * sc);
  const half2 h1 = __floats2half2_rn(float(int8_t((w0 >> 16) & 0xFF)) * sc, float(int8_t((w0 >> 24) & 0xFF)) * sc);
  const half2 h2 = __floats2half2_rn(float(int8_t(w1 & 0xFF)) * sc, float(int8_t((w1 >> 8) & 0xFF)) * sc);
  const half2 h3 = __floats2half2_rn(float(int8_t((w1 >> 16) & 0xFF)) * sc, float(int8_t((w1 >> 24) & 0xFF)) * sc);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
}

// ============================================================================
// 1. Fused Sliding Window Ring Prep & Prefill Tail Commit
// ============================================================================

__global__ __launch_bounds__(128, 4) void mla_ring_prep_fp16_kernel(
    __half* __restrict__ q_inout, const __half* __restrict__ kv_raw_fp16,
    const __half* __restrict__ kv_norm_w_fp16,
    __half* __restrict__ kv_normed_out_fp16, __half* __restrict__ win_ring_fp16,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ positions, int32_t num_tokens,
    int32_t num_q_heads, int32_t win_ring_len, int32_t max_position,
    float norm_eps, int32_t direct_ring_write) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t y_blk = static_cast<int32_t>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int32_t pos = __ldg(positions + tok);
  int32_t rp = pos;
  if (rp < 0) rp = 0;
  if (rp >= max_position) rp = max_position - 1;
  const float* cs = cos_sin_cache + static_cast<int64_t>(rp) * 64;

  if (y_blk > 0) {
    const int32_t h = (y_blk - 1) * 4 + warp;
    if (h >= num_q_heads) return;
    const float c = __ldg(cs + lane);
    const float s = __ldg(cs + 32 + lane);
    __half* ptr = q_inout +
                  (static_cast<int64_t>(tok) * num_q_heads + h) * 512 + 448 +
                  lane * 2;
    const float a = __half2float(ptr[0]);
    const float b = __half2float(ptr[1]);
    ptr[0] = __float2half_rn(a * c - b * s);
    ptr[1] = __float2half_rn(a * s + b * c);
    return;
  }

  __shared__ alignas(16) __half s_kv[512];
  __shared__ float s_red[4];

  const __half* src = kv_raw_fp16 + static_cast<int64_t>(tok) * 512;
  const uint2 xu = __ldg(reinterpret_cast<const uint2*>(src) + tid);
  const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&xu.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&xu.y));
  const float sq =
      fmaf(f1.y, f1.y, fmaf(f1.x, f1.x, fmaf(f0.y, f0.y, f0.x * f0.x)));
  const float tot_sq = v41_block_reduce_sum<4>(sq, s_red);
  const float inv_rms = rsqrtf(tot_sq * (1.0f / 512.0f) + norm_eps);

  const uint2 wu = __ldg(reinterpret_cast<const uint2*>(kv_norm_w_fp16) + tid);
  const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&wu.x));
  const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&wu.y));
  const half2 h0 =
      __floats2half2_rn(f0.x * inv_rms * w0.x, f0.y * inv_rms * w0.y);
  const half2 h1 =
      __floats2half2_rn(f1.x * inv_rms * w1.x, f1.y * inv_rms * w1.y);
  reinterpret_cast<uint2*>(s_kv)[tid] =
      make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                 *reinterpret_cast<const uint32_t*>(&h1));
  __syncthreads();

  if (tid < 32) {
    const float c = __ldg(cs + tid);
    const float s = __ldg(cs + 32 + tid);
    const float a = __half2float(s_kv[448 + tid * 2]);
    const float b = __half2float(s_kv[448 + tid * 2 + 1]);
    s_kv[448 + tid * 2] = __float2half_rn(a * c - b * s);
    s_kv[448 + tid * 2 + 1] = __float2half_rn(a * s + b * c);
  }
  __syncthreads();

  if (tid < 64) {
    const uint4 val = reinterpret_cast<const uint4*>(s_kv)[tid];
    if (kv_normed_out_fp16 != nullptr) {
      reinterpret_cast<uint4*>(kv_normed_out_fp16 +
                               static_cast<int64_t>(tok) * 512)[tid] = val;
    }
    if (direct_ring_write != 0 && win_ring_fp16 != nullptr && pos >= 0) {
      const int32_t seq = __ldg(token_to_seq + tok);
      if (seq >= 0) {
        const int32_t slot = __ldg(state_slots + seq);
        if (slot >= 0) {
          __half* dst = win_ring_fp16 +
                        (static_cast<int64_t>(slot) * win_ring_len + (pos % win_ring_len)) * 512;
          reinterpret_cast<uint4*>(dst)[tid] = val;
        }
      }
    }
  }
}

__global__ __launch_bounds__(256, 4) void mla_ring_commit_fp16_kernel(
    const __half* __restrict__ kv_normed_fp16, __half* __restrict__ win_ring_fp16,
    const int32_t* __restrict__ query_start_loc, const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ positions, int32_t num_seqs,
    int32_t window_size, int32_t win_ring_len) {
  const int32_t seq = static_cast<int32_t>(blockIdx.x);
  if (seq >= num_seqs) return;
  const int32_t slot = __ldg(state_slots + seq);
  if (slot < 0) return;
  const int32_t q_start = __ldg(query_start_loc + seq), q_end = __ldg(query_start_loc + seq + 1);
  if (q_end <= q_start) return;
  const int32_t commit_start = max(q_start, q_end - window_size);
  const int32_t tid = static_cast<int32_t>(threadIdx.x), row_off = tid >> 6, u4_idx = tid & 63;
  __half* slot_ring = win_ring_fp16 + static_cast<int64_t>(slot) * win_ring_len * 512;
  for (int32_t t_base = commit_start; t_base < q_end; t_base += 4) {
    const int32_t tok = t_base + row_off;
    if (tok < q_end) {
      const int32_t pos = __ldg(positions + tok);
      if (pos >= 0) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(kv_normed_fp16 + static_cast<int64_t>(tok) * 512) + u4_idx);
        reinterpret_cast<uint4*>(slot_ring + static_cast<int64_t>(pos % win_ring_len) * 512)[u4_idx] = v;
      }
    }
  }
}

// 2. Per-64-Group Symmetric INT8 Paged Latent Write (1 warp/group, zero SMEM).
__global__ __launch_bounds__(256, 4) void mla_paged_latent_write_int8_kernel(
    const __half* __restrict__ src_fp16, int8_t* __restrict__ kv_cache_i8,
    float* __restrict__ kv_scales_fp32, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq, const int32_t* __restrict__ positions,
    int32_t num_tokens, int32_t max_blocks_per_seq, int32_t block_size, int32_t ratio,
    int32_t dim, int32_t dcp_mask, int32_t dcp_shift, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t pos = __ldg(positions + tok);
  if (pos < 0 || ((pos + 1) % ratio != 0)) return;
  const int32_t seq = __ldg(token_to_seq + tok);
  if (seq < 0) return;
  const int32_t lb = pos / block_size;
  if (lb < 0 || lb >= max_blocks_per_seq) return;
  const int32_t vb = __ldg(block_table + static_cast<int64_t>(seq) * max_blocks_per_seq + lb);
  const int32_t pb = mla_dcp_filter_block(vb, dcp_mask, dcp_shift, dcp_rank, virtual_dummy_block, phys_dummy_block);
  if (pb < 0) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x), grp = tid >> 5, lane = tid & 31, num_groups = dim >> 6;
  if (grp >= num_groups) return;
  const int64_t dst_row = static_cast<int64_t>(pb) * (block_size / ratio) + ((pos % block_size) / ratio);
  const float2 fv = __half22float2(__ldg(reinterpret_cast<const half2*>(
      src_fp16 + static_cast<int64_t>(tok) * dim + grp * 64 + lane * 2)));
  float amax = fmaxf(fabsf(fv.x), fabsf(fv.y));
#pragma unroll
  for (int delta = 16; delta > 0; delta >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, delta));
  const float scale = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 1.0f;
  const float inv_scale = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
  const int32_t q0 = max(-127, min(127, __float2int_rn(fv.x * inv_scale)));
  const int32_t q1 = max(-127, min(127, __float2int_rn(fv.y * inv_scale)));
  reinterpret_cast<uint16_t*>(kv_cache_i8 + dst_row * dim + grp * 64)[lane] =
      static_cast<uint16_t>((q0 & 0xFF) | ((q1 & 0xFF) << 8));
  if (lane == 0) kv_scales_fp32[dst_row * num_groups + grp] = scale;
}

__global__ __launch_bounds__(256, 4) void kv_block_copy_bytes_kernel(
    uint8_t* __restrict__ cache_bytes, const int32_t* __restrict__ src_vblocks,
    const int32_t* __restrict__ dst_vblocks, int32_t num_pairs, int32_t bytes_per_block,
    int32_t dcp_mask, int32_t dcp_shift, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block) {
  const int32_t pair = static_cast<int32_t>(blockIdx.x);
  if (pair >= num_pairs) return;
  const int32_t spb = mla_dcp_filter_block(__ldg(src_vblocks + pair), dcp_mask, dcp_shift, dcp_rank, virtual_dummy_block, phys_dummy_block);
  const int32_t dpb = mla_dcp_filter_block(__ldg(dst_vblocks + pair), dcp_mask, dcp_shift, dcp_rank, virtual_dummy_block, phys_dummy_block);
  if (spb < 0 || dpb < 0 || spb == dpb) return;
  const uint8_t* src = cache_bytes + static_cast<int64_t>(spb) * bytes_per_block;
  uint8_t* dst = cache_bytes + static_cast<int64_t>(dpb) * bytes_per_block;
  const int32_t tid = static_cast<int32_t>(threadIdx.x), n_u4 = bytes_per_block >> 4;
  for (int32_t i = tid; i < n_u4; i += 256)
    reinterpret_cast<uint4*>(dst)[i] = __ldg(reinterpret_cast<const uint4*>(src) + i);
  for (int32_t i = (n_u4 << 4) + tid; i < bytes_per_block; i += 256) dst[i] = src[i];
}

// ============================================================================
// 3. Volta HMMA884 DCP-Sharded INT8 MLA Attention (H=16/group, D=512, KC=32)
//    - Window keys (<=128 FP16) evenly partitioned in 16-key chunks across DCP
//      ranks (exact 32 keys/rank on DCP=4; reads kv_normed for wp >= first_pos
//      during prefill, win_ring for historical wp < first_pos).
//    - Compressed Top-K keys (<=512) warp-ballot compacted per DCP rank so
//      SMEM ks[32][520] is 100% dense (0 wasted TensorCore tiles!).
//    - Outputs normalized FP16 O_local and exact FP32 LSE_local per head group.
//    - Dynamic SMEM = 45,824 B + 2,880 B static <= 49,152 B -> 2 CTAs/SM, lmem=0!
// ============================================================================

__device__ __forceinline__ void mla_dcp_compact_keys(
    int lane, int32_t seq, int32_t pos, int32_t slot, int32_t tok,
    int32_t window_size, int32_t ratio, int32_t block_size,
    int32_t max_blocks_per_seq, int32_t topk, int32_t dcp_mask,
    int32_t dcp_shift, int32_t dcp_rank, int32_t virtual_dummy_block,
    int32_t phys_dummy_block, const int8_t* comp_cache_i8,
    const float* comp_scales_fp32, const int32_t* block_table,
    const int32_t* topk_indices, int32_t* s_win_pos, int32_t* s_comp_rows,
    int32_t& s_local_win_n, int32_t& s_local_comp_n) {
  const int32_t win_start = (pos >= window_size) ? (pos - window_size + 1) : 0;
  const int32_t win_cap =
      min((seq >= 0 && pos >= 0 && slot >= 0) ? (pos - win_start + 1) : 0, 128);
  int32_t wn = 0;
  for (int32_t base = 0; base < win_cap; base += 32) {
    const int32_t ki = base + lane;
    const bool take = (ki < win_cap) &&
                      (dcp_mask == 0 || (((ki >> 4) & dcp_mask) == dcp_rank));
    const unsigned mask = __ballot_sync(0xFFFFFFFFu, take);
    if (take) s_win_pos[wn + __popc(mask & ((1u << lane) - 1u))] = win_start + ki;
    wn += __popc(mask);
  }
  if (lane == 0) s_local_win_n = wn;

  int32_t cn = 0;
  const int32_t comp_limit =
      (seq >= 0 && pos >= 0 && ratio > 0) ? ((pos + 1) / ratio) : 0;
  const int32_t comp_bs =
      (ratio > 0) ? max(1, block_size / ratio) : max(1, block_size);
  const int32_t tk_cap =
      (ratio > 0 && comp_cache_i8 != nullptr && comp_scales_fp32 != nullptr &&
       topk_indices != nullptr && comp_limit > 0)
          ? min(topk, 512)
          : 0;
  const int32_t* seq_bt =
      (seq >= 0) ? (block_table + static_cast<int64_t>(seq) * max_blocks_per_seq)
                 : nullptr;
  const int32_t* tok_topk =
      (tk_cap > 0) ? (topk_indices + static_cast<int64_t>(tok) * topk) : nullptr;
  for (int32_t base = 0; base < tk_cap; base += 32) {
    const int32_t i = base + lane;
    int32_t row_idx = -1;
    if (i < tk_cap && seq_bt != nullptr) {
      const int32_t tk = __ldg(tok_topk + i);
      if (tk >= 0 && tk < comp_limit) {
        const int32_t lb = (comp_bs == 8) ? (tk >> 3)
                                          : ((comp_bs == 16) ? (tk >> 4) : (tk / comp_bs));
        const int32_t off = (comp_bs == 8) ? (tk & 7)
                                           : ((comp_bs == 16) ? (tk & 15) : (tk - lb * comp_bs));
        if (lb >= 0 && lb < max_blocks_per_seq) {
          const int32_t pb = mla_dcp_filter_block(
              __ldg(seq_bt + lb), dcp_mask, dcp_shift, dcp_rank,
              virtual_dummy_block, phys_dummy_block);
          if (pb >= 0) row_idx = pb * comp_bs + off;
        }
      }
    }
    const bool take = (row_idx >= 0);
    const unsigned mask = __ballot_sync(0xFFFFFFFFu, take);
    if (take) s_comp_rows[cn + __popc(mask & ((1u << lane) - 1u))] = row_idx;
    cn += __popc(mask);
  }
  if (lane == 0) s_local_comp_n = cn;
}

__device__ __forceinline__ void mla_dcp_load_kv_tile(
    int tid, int32_t kb, int32_t count, int32_t local_win_n, int32_t q_start,
    int32_t first_pos, int32_t win_ring_len, const __half* kv_normed_fp16,
    const __half* slot_ring, const int8_t* comp_cache_i8,
    const float* comp_scales_fp32, const int32_t* s_win_pos,
    const int32_t* s_comp_rows, __half* ks) {
  constexpr int D = 512, KLD = D + 8, NT = 256;
  for (int half_k = 0; half_k < 2; ++half_k) {
    uint4 v[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int i = tid + u * NT, j = half_k * 16 + (i >> 6), c = (i & 63) * 8;
      if (j < count) {
        const int32_t ki = kb + j;
        if (ki < local_win_n) {
          const int32_t wp = s_win_pos[ki];
          const __half* src =
              (kv_normed_fp16 != nullptr && wp >= first_pos)
                  ? (kv_normed_fp16 + static_cast<int64_t>(q_start + (wp - first_pos)) * D + c)
                  : (slot_ring + static_cast<int64_t>(wp % win_ring_len) * D + c);
          v[u] = __ldg(reinterpret_cast<const uint4*>(src));
        } else {
          const int32_t row = s_comp_rows[ki - local_win_n];
          const uint2 raw8 = __ldg(reinterpret_cast<const uint2*>(
              comp_cache_i8 + static_cast<int64_t>(row) * D + c));
          const float sc = __ldg(comp_scales_fp32 + static_cast<int64_t>(row) * 8 + (c >> 6));
          v[u] = dequant_i8x8_to_h2x4(raw8, sc);
        }
      } else {
        v[u] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int i = tid + u * NT, j = half_k * 16 + (i >> 6), c = (i & 63) * 8;
      *reinterpret_cast<uint4*>(ks + j * KLD + c) = v[u];
    }
  }
}

template <bool UseSplitK>
__global__ __launch_bounds__(256, 2) void mla_dcp_int8_hmma_kernel(
    const __half* __restrict__ q_fp16, const __half* __restrict__ win_ring_fp16,
    const __half* __restrict__ kv_normed_fp16,
    const int8_t* __restrict__ comp_cache_i8,
    const float* __restrict__ comp_scales_fp32,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ topk_indices, void* __restrict__ out_local_fp16,
    float* __restrict__ lse_local_fp32, __half* __restrict__ split_o_fp16,
    float* __restrict__ split_lse_fp32, int64_t peer_stride_bytes,
    int32_t num_tokens, int32_t token_offset, int32_t max_blocks_per_seq,
    int32_t block_size, int32_t ratio, int32_t window_size,
    int32_t win_ring_len, int32_t topk, int32_t dcp_size, int32_t dcp_mask,
    int32_t dcp_shift, int32_t dcp_rank, int32_t virtual_dummy_block,
    int32_t phys_dummy_block, float softmax_scale, int32_t num_splits) {
  using namespace nvcuda;
  constexpr int H = 16, D = 512, KLD = D + 8, KC = 32, SLD = 20, PLD = KC + 8;
  constexpr int NT = 256, TKW = 8;

  extern __shared__ __align__(128) unsigned char dsm[];
  half* ks = reinterpret_cast<half*>(dsm);                 // 33,280 B
  float* sc8 = reinterpret_cast<float*>(ks + KC * KLD);    // 10,240 B
  float* sc_h0 = sc8 + 8 * H * SLD;                        //  1,024 B
  half* ps = reinterpret_cast<half*>(sc_h0 + H * 16);      //  1,280 B

  __shared__ int32_t s_win_pos[128];                       //    512 B
  __shared__ int32_t s_comp_rows[512];                     //  2,048 B
  __shared__ int32_t s_local_win_n;
  __shared__ int32_t s_local_comp_n;
  __shared__ float run_m[H];
  __shared__ float run_l[H];
  __shared__ float alpha_sh[H];
  __shared__ unsigned any_rescale;

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t grp = static_cast<int32_t>(blockIdx.y);
  const int32_t split_id = UseSplitK ? static_cast<int32_t>(blockIdx.z) : 0;
  if (tok >= num_tokens || grp >= dcp_size) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int32_t global_tok = token_offset + tok;
  const int32_t seq = __ldg(token_to_seq + tok);
  const int32_t pos = __ldg(positions + global_tok);
  const int32_t slot = (seq >= 0) ? __ldg(state_slots + seq) : -1;
  const int32_t q_start = (seq >= 0) ? __ldg(query_start_loc + seq) : 0;
  const int32_t first_pos =
      (seq >= 0 && kv_normed_fp16 != nullptr) ? __ldg(positions + q_start)
                                              : INT_MAX;

  // 1. Warp 0 compacts owned window positions & owned INT8 compressed rows.
  if (warp == 0) {
    mla_dcp_compact_keys(lane, seq, pos, slot, tok, window_size, ratio,
                         block_size, max_blocks_per_seq, topk, dcp_mask,
                         dcp_shift, dcp_rank, virtual_dummy_block,
                         phys_dummy_block, comp_cache_i8, comp_scales_fp32,
                         block_table, topk_indices, s_win_pos, s_comp_rows,
                         s_local_win_n, s_local_comp_n);
  }

  // Stage Q[16, 512] for head-group `grp` and preload `qa[4]` into registers.
  const half* qt =
      q_fp16 +
      (static_cast<size_t>(grp) * num_tokens + tok) * H * D;
  for (int i = tid; i < H * (D / 8); i += NT) {
    const int h = i / (D / 8);
    const int c = (i % (D / 8)) * 8;
    *reinterpret_cast<uint4*>(ks + h * KLD + c) =
        __ldg(reinterpret_cast<const uint4*>(qt + h * D + c));
  }
  if (tid < H) {
    run_m[tid] = -1e30f;
    run_l[tid] = 0.0f;
  }
  if (tid < 256) sc_h0[tid] = static_cast<float>(tid >> 4);
  __syncthreads();

  const int32_t local_win_n = s_local_win_n;
  const int32_t local_comp_n = s_local_comp_n;
  const int32_t total_keys = local_win_n + local_comp_n;
  const int32_t k_begin =
      UseSplitK ? ((total_keys * split_id) / num_splits) : 0;
  const int32_t k_end =
      UseSplitK ? ((total_keys * (split_id + 1)) / num_splits) : total_keys;

  // Empty split / empty rank shard fast exit: emit LSE=-1e30f & zero O.
  if (k_begin >= k_end) {
    if constexpr (UseSplitK) {
      const size_t sidx =
          (static_cast<size_t>(grp) * num_tokens + tok) * num_splits + split_id;
      if (tid < H) split_lse_fp32[sidx * H + tid] = -1e30f;
    } else {
      auto* out_slot = reinterpret_cast<__half*>(
          static_cast<uint8_t*>(out_local_fp16) +
          static_cast<int64_t>(grp) * peer_stride_bytes);
      auto* lse_slot = reinterpret_cast<float*>(
          reinterpret_cast<uint8_t*>(lse_local_fp32) +
          static_cast<int64_t>(grp) * peer_stride_bytes);
      if (tid < H) lse_slot[static_cast<size_t>(tok) * H + tid] = -1e30f;
      __half* o_tok = out_slot + static_cast<size_t>(tok) * H * D;
      for (int i = tid; i < H * (D / 8); i += NT) {
        reinterpret_cast<uint4*>(o_tok)[i] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    return;
  }

  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> qa[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    wmma::load_matrix_sync(qa[j], ks + warp * 64 + j * 16, KLD);
  }
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> rid_frag;
  wmma::load_matrix_sync(rid_frag, sc_h0, 16, wmma::mem_row_major);
  uint32_t frag_row_packed = 0u;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    frag_row_packed |=
        (static_cast<uint32_t>(static_cast<int>(rid_frag.x[i])) & 15u)
        << (i * 4);
  }
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> oacc[4];
#pragma unroll
  for (int ti = 0; ti < 4; ++ti) wmma::fill_fragment(oacc[ti], 0.0f);
  __syncthreads();

  const __half* slot_ring =
      (slot >= 0) ? (win_ring_fp16 +
                     static_cast<int64_t>(slot) * win_ring_len * D)
                  : nullptr;

  for (int32_t kb = k_begin; kb < k_end; kb += KC) {
    const int32_t count = min(KC, k_end - kb);
    const unsigned lm =
        (count >= 32) ? 0xFFFFFFFFu : ((1u << count) - 1u);

    // Load up to 32 keys into ks[32][520] (FP16 window or INT8 group-64 comp).
    mla_dcp_load_kv_tile(tid, kb, count, local_win_n, q_start, first_pos,
                         win_ring_len, kv_normed_fp16, slot_ring, comp_cache_i8,
                         comp_scales_fp32, s_win_pos, s_comp_rows, ks);
    __syncthreads();

    // 2. Q * K^T via Volta HMMA884 (3 barriers per 32 keys).
    {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
      wmma::fill_fragment(acc, 0.0f);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int d = warp * 64 + j * 16;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
        wmma::load_matrix_sync(b, ks + d, KLD);
        wmma::mma_sync(acc, qa[j], b, acc);
      }
      wmma::store_matrix_sync(sc8 + warp * H * SLD, acc, SLD,
                              wmma::mem_row_major);
      __syncthreads();
      {
        const int h = tid >> 4;
        const int k = tid & 15;
        const int o = h * SLD + k;
        float s = 0.0f;
#pragma unroll
        for (int p = 0; p < 8; ++p) s += sc8[p * H * SLD + o];
        sc_h0[tid] = s;
      }
      __syncthreads();

      wmma::fill_fragment(acc, 0.0f);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int d = warp * 64 + j * 16;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
        wmma::load_matrix_sync(b, ks + 16 * KLD + d, KLD);
        wmma::mma_sync(acc, qa[j], b, acc);
      }
      wmma::store_matrix_sync(sc8 + warp * H * SLD, acc, SLD,
                              wmma::mem_row_major);
      if (tid == 0) any_rescale = 0u;
      __syncthreads();
    }

    // 3. 32-lane online softmax over the 32 keys (2 heads/warp).
    {
      const bool live = ((lm >> lane) & 1u) != 0u;
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int h = warp + pass * 8;
        float raw;
        if (lane < 16) {
          raw = sc_h0[h * 16 + lane];
        } else {
          const int o = h * SLD + (lane - 16);
          raw = 0.0f;
#pragma unroll
          for (int p = 0; p < 8; ++p) raw += sc8[p * H * SLD + o];
        }
        const float sv = live ? (raw * softmax_scale) : -INFINITY;
        float m = sv;
#pragma unroll
        for (int x = 16; x > 0; x >>= 1) {
          m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, x));
        }
        const float m_old = run_m[h];
        const float l_old = run_l[h];
        const float m_new = (l_old > 0.0f) ? fmaxf(m_old, m) : m;
        const float e = live ? __expf(sv - m_new) : 0.0f;
        float l = e;
#pragma unroll
        for (int x = 16; x > 0; x >>= 1) {
          l += __shfl_xor_sync(0xFFFFFFFFu, l, x);
        }
        ps[h * PLD + lane] = __float2half(e);
        if (lane == 0) {
          const bool changed = (l_old > 0.0f) && (m_new > m_old);
          const float a = changed ? __expf(m_old - m_new) : 1.0f;
          if (changed) any_rescale = 1u;
          alpha_sh[h] = a;
          run_l[h] = l_old * a + l;
          run_m[h] = m_new;
        }
      }
    }
    __syncthreads();

    // 4. Conditional rescale + P * V (K == V single load!).
    if (any_rescale) {
      float al[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        al[i] = alpha_sh[(frag_row_packed >> (i * 4)) & 15u];
      }
#pragma unroll
      for (int ti = 0; ti < 4; ++ti) {
#pragma unroll
        for (int i = 0; i < 8; ++i) oacc[ti].x[i] *= al[i];
      }
    }
    {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pa;
      wmma::load_matrix_sync(pa, ps, PLD);
#pragma unroll
      for (int ti = 0; ti < 4; ++ti) {
        const int tile = warp + ti * TKW;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
        wmma::load_matrix_sync(b, ks + tile * 16, KLD);
        wmma::mma_sync(oacc[ti], pa, b, oacc[ti]);
      }
      if (count > 16) {
        wmma::load_matrix_sync(pa, ps + 16, PLD);
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
          const int tile = warp + ti * TKW;
          wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
          wmma::load_matrix_sync(b, ks + 16 * KLD + tile * 16, KLD);
          wmma::mma_sync(oacc[ti], pa, b, oacc[ti]);
        }
      }
    }
    __syncthreads();
  }

  // 5. Normalize & emit (O_local, LSE_local) or Split-K partial buffers.
  float invl[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float lv = run_l[(frag_row_packed >> (i * 4)) & 15u];
    invl[i] = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
  }

  __half* o_dst = nullptr;
  float* lse_dst = nullptr;
  if constexpr (UseSplitK) {
    const size_t sidx =
        (static_cast<size_t>(grp) * num_tokens + tok) * num_splits + split_id;
    o_dst = split_o_fp16 + sidx * H * D;
    lse_dst = split_lse_fp32 + sidx * H;
  } else {
    auto* out_slot = reinterpret_cast<__half*>(
        static_cast<uint8_t*>(out_local_fp16) +
        static_cast<int64_t>(grp) * peer_stride_bytes);
    auto* lse_slot = reinterpret_cast<float*>(
        reinterpret_cast<uint8_t*>(lse_local_fp32) +
        static_cast<int64_t>(grp) * peer_stride_bytes);
    o_dst = out_slot + static_cast<size_t>(tok) * H * D;
    lse_dst = lse_slot + static_cast<size_t>(tok) * H;
  }
  if (tid < H) {
    const float lv = run_l[tid];
    lse_dst[tid] = (lv > 0.0f) ? (run_m[tid] + logf(lv)) : -1e30f;
  }

  float* stg = reinterpret_cast<float*>(dsm) + warp * 256;
#pragma unroll
  for (int ti = 0; ti < 4; ++ti) {
    const int tile = warp + ti * TKW;
#pragma unroll
    for (int i = 0; i < 8; ++i) oacc[ti].x[i] *= invl[i];
    wmma::store_matrix_sync(stg, oacc[ti], 16, wmma::mem_row_major);
    __syncwarp();
    for (int i = lane; i < 128; i += 32) {
      const int r = i >> 3;
      const int c2 = (i & 7) * 2;
      *reinterpret_cast<half2*>(o_dst + r * D + tile * 16 + c2) =
          __floats2half2_rn(stg[r * 16 + c2], stg[r * 16 + c2 + 1]);
    }
    __syncwarp();
  }
}

__device__ __forceinline__ void mla_mma_m8n8k4_rc(float c[8], uint32_t a0,
                                                  uint32_t a1, uint32_t b0,
                                                  uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]),
        "+f"(c[6]), "+f"(c[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mla_mma_m8n8k4_rr(float c[8], uint32_t a0,
                                                  uint32_t a1, uint32_t b0,
                                                  uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]),
        "+f"(c[6]), "+f"(c[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

struct MlaP2pPeers4 {
  const __half* q[4];
  void* out[4];
  float* lse[4];
};

template <typename T>
__device__ __forceinline__ T mla_pick4(int g, const T a[4]) {
  return (g == 0) ? a[0] : ((g == 1) ? a[1] : ((g == 2) ? a[2] : a[3]));
}

__device__ __forceinline__ uint4 mla_ld_cg_v4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ void mla_st_cg_v4(uint4* p, uint4 v) {
  asm volatile("st.global.cg.v4.u32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ void mla_st_cg_f32(float* p, float v) {
  asm volatile("st.global.cg.f32 [%0], %1;" : : "l"(p), "f"(v) : "memory");
}

// High-throughput 64-head/CTA SM70 HMMA884 Flash-MLA Prefill/Batch Kernel:
// processes ALL 4 DCP head-groups (64 heads) in 1 CTA (512 threads, 16 warps):
//   - Q[64,512] resident ONCE in XOR-swizzled 64 KiB SMEM (ZERO Q HBM/L2 reloads!)
//   - DirectP2p=true reads Q and pushes coalesced 128B O+LSE directly over NVLink
//     (zero AG Q / A2A O+LSE launches, 2x faster end-to-end DCP prefill!)
//   - 93.4 KiB total SMEM <= 96 KiB, 16 warps/SM, <=128 regs, lmem == 0B!
template <bool DirectP2p>
__global__ __launch_bounds__(512, 1) void mla_dcp_int8_fused64_hmma_kernel(
    const __half* __restrict__ q_fp16, MlaP2pPeers4 peers,
    const __half* __restrict__ win_ring_fp16,
    const __half* __restrict__ kv_normed_fp16,
    const int8_t* __restrict__ comp_cache_i8,
    const float* __restrict__ comp_scales_fp32,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ topk_indices, void* __restrict__ out_local_fp16,
    float* __restrict__ lse_local_fp32, int64_t peer_stride_bytes,
    int32_t num_tokens, int32_t token_offset, int32_t max_blocks_per_seq,
    int32_t block_size, int32_t ratio, int32_t window_size,
    int32_t win_ring_len, int32_t topk, int32_t dcp_size, int32_t dcp_mask,
    int32_t dcp_shift, int32_t dcp_rank, int32_t virtual_dummy_block,
    int32_t phys_dummy_block, float softmax_scale) {
  constexpr int H = 16, H4 = 64, D = 512, KC = 16, NT = 512;
  constexpr int QKLD = 20, PLD = 24;
  extern __shared__ unsigned char dsm[];
  __half* qs = reinterpret_cast<__half*>(dsm);                             // 65,536 B
  __half* ks = reinterpret_cast<__half*>(dsm + sizeof(__half) * H4 * D);   // 16,384 B
  float* s_qk = reinterpret_cast<float*>(
      dsm + sizeof(__half) * (H4 + KC) * D);                               //  5,120 B
  __half* ps = reinterpret_cast<__half*>(
      dsm + sizeof(__half) * (H4 + KC) * D + sizeof(float) * H4 * QKLD);   //  3,072 B
  __shared__ int32_t s_win_pos[128], s_comp_rows[512];
  __shared__ int32_t s_local_win_n, s_local_comp_n;
  __shared__ float run_m[H4], run_l[H4], alpha_sh[H4];
  __shared__ unsigned any_rescale;

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens || dcp_size != 4) return;
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int32_t global_tok = token_offset + tok;
  const int32_t seq = __ldg(token_to_seq + tok);
  const int32_t pos = __ldg(positions + global_tok);
  const int32_t slot = (seq >= 0) ? __ldg(state_slots + seq) : -1;
  const int32_t q_start = (seq >= 0) ? __ldg(query_start_loc + seq) : 0;
  const int32_t first_pos =
      (seq >= 0 && kv_normed_fp16 != nullptr) ? __ldg(positions + q_start) : INT_MAX;

  if (warp == 0) {
    mla_dcp_compact_keys(lane, seq, pos, slot, tok, window_size, ratio,
                         block_size, max_blocks_per_seq, topk, dcp_mask,
                         dcp_shift, dcp_rank, virtual_dummy_block,
                         phys_dummy_block, comp_cache_i8, comp_scales_fp32,
                         block_table, topk_indices, s_win_pos, s_comp_rows,
                         s_local_win_n, s_local_comp_n);
  }
  // Load ALL 64 Q heads ONCE into XOR-swizzled SMEM (warp-striped across all 3 NVLink peers + local HBM!).
  if constexpr (DirectP2p) {
    const int pair = tid >> 6, c = (tid & 63) << 3;
    const int g = ((pair & 3) + dcp_rank) & 3;
    const __half* qp = mla_pick4(g, peers.q) + static_cast<size_t>(tok) * H * D + c;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int hl = (u << 1) | (pair >> 2), h = (g << 4) | hl;
      const auto* sp = reinterpret_cast<const uint4*>(qp + hl * D);
      *reinterpret_cast<uint4*>(qs + h * D + (c ^ ((h & 7) << 3))) =
          (g == dcp_rank) ? __ldg(sp) : mla_ld_cg_v4(sp);
    }
  } else {
    for (int i = tid; i < H4 * (D / 8); i += NT) {
      const int h = i >> 6, c = (i & 63) << 3;
      *reinterpret_cast<uint4*>(qs + h * D + (c ^ ((h & 7) << 3))) = __ldg(reinterpret_cast<const uint4*>(
          q_fp16 + ((static_cast<size_t>(h >> 4) * num_tokens + tok) * H + (h & 15)) * D + c));
    }
  }
  if (tid < H4) { run_m[tid] = -1e30f; run_l[tid] = 0.0f; }
  __syncthreads();

  const int32_t local_win_n = s_local_win_n, total_keys = local_win_n + s_local_comp_n;
  if (total_keys <= 0) {
    if (tid < H4) {
      const int g = tid >> 4, hl = tid & 15;
      float* ls = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(
          DirectP2p ? mla_pick4(g, peers.lse) : lse_local_fp32) +
          static_cast<int64_t>(DirectP2p ? dcp_rank : g) * peer_stride_bytes) +
          static_cast<size_t>(tok) * H + hl;
      if (DirectP2p && g != dcp_rank) mla_st_cg_f32(ls, -1e30f);
      else *ls = -1e30f;
    }
    for (int i = tid; i < H4 * (D / 8); i += NT) {
      const int g = DirectP2p ? (((i >> 10) + dcp_rank) & 3) : (i >> 10), o = i & 1023;
      auto* os = reinterpret_cast<uint4*>(reinterpret_cast<__half*>(
          static_cast<uint8_t*>(DirectP2p ? mla_pick4(g, peers.out) : out_local_fp16) +
          static_cast<int64_t>(DirectP2p ? dcp_rank : g) * peer_stride_bytes) +
          static_cast<size_t>(tok) * H * D) + o;
      if (DirectP2p && g != dcp_rank) mla_st_cg_v4(os, make_uint4(0u, 0u, 0u, 0u));
      else *os = make_uint4(0u, 0u, 0u, 0u);
    }
    return;
  }

  const int quad = (lane >> 2) & 3;
  const int in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int r_even = ((lane & 16) >> 2) + (lane & 1), r_odd = r_even + 2;
  const __half* slot_ring =
      (slot >= 0) ? (win_ring_fp16 + static_cast<int64_t>(slot) * win_ring_len * D) : nullptr;

  float o[4][2][8];
#pragma unroll
  for (int hm = 0; hm < 4; ++hm)
#pragma unroll
    for (int dn = 0; dn < 2; ++dn)
#pragma unroll
      for (int i = 0; i < 8; ++i) o[hm][dn][i] = 0.0f;

  auto load_kv_tile = [&](int32_t kb_cur, int32_t cnt_cur, uint4 (&dst)[2]) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int i = tid + u * NT, j = i >> 6, c = (i & 63) << 3;
      if (j < cnt_cur) {
        const int32_t ki = kb_cur + j;
        if (ki < local_win_n) {
          const int32_t wp = s_win_pos[ki];
          const __half* src =
              (kv_normed_fp16 != nullptr && wp >= first_pos)
                  ? (kv_normed_fp16 + static_cast<int64_t>(q_start + (wp - first_pos)) * D + c)
                  : (slot_ring + static_cast<int64_t>(wp % win_ring_len) * D + c);
          dst[u] = __ldg(reinterpret_cast<const uint4*>(src));
        } else {
          const int32_t row = s_comp_rows[ki - local_win_n];
          const uint2 raw8 = __ldcs(reinterpret_cast<const uint2*>(
              comp_cache_i8 + static_cast<int64_t>(row) * D + c));
          const float sc = __ldg(comp_scales_fp32 + static_cast<int64_t>(row) * 8 + (c >> 6));
          dst[u] = dequant_i8x8_to_h2x4(raw8, sc);
        }
      } else {
        dst[u] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  uint4 kv[2];
  load_kv_tile(0, min(KC, total_keys), kv);

  for (int32_t kb = 0; kb < total_keys; kb += KC) {
    const int32_t count = min(KC, total_keys - kb);
    // 1. Commit prefetched KV tile into XOR-swizzled ks[16][512], then launch
    //    NEXT tile's global loads BEFORE Q@K + softmax + P@V to hide DRAM latency!
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int i = tid + u * NT, j = i >> 6, c = (i & 63) << 3;
      *reinterpret_cast<uint4*>(ks + j * D + (c ^ ((j & 7) << 3))) = kv[u];
    }
    if (tid == 0) any_rescale = 0u;
    __syncthreads();
    if (kb + KC < total_keys) {
      load_kv_tile(kb + KC, min(KC, total_keys - (kb + KC)), kv);
    }

    // 2. Q[64,512] @ K[16,512]^T: 100% SMEM->HMMA, quad-pair XOR-8 reduces D=256!
    {
      const int wm = warp >> 1, wk = warp & 1;
      const int q_h = wm * 8 + in_quad, q_swz = (q_h & 7) << 3;
      const int k_r = (quad & 1) * 8 + in_quad, k_swz = (k_r & 7) << 3;
      const int d_base = wk * 256 + (quad >> 1) * 128;
      const int c_col16 = (quad & 1) * 8 + (lane & 2);
      float s[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      const __half* q_row = qs + q_h * D;
      const __half* k_row = ks + k_r * D;
#pragma unroll 2
      for (int d = 0; d < 128; d += 8) {
        const int c0 = d_base + d;
        const uint4 q01 = *reinterpret_cast<const uint4*>(q_row + (c0 ^ q_swz));
        const uint4 k01 = *reinterpret_cast<const uint4*>(k_row + (c0 ^ k_swz));
        mla_mma_m8n8k4_rc(s, q01.x, q01.y, k01.x, k01.y);
        mla_mma_m8n8k4_rc(s, q01.z, q01.w, k01.z, k01.w);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) s[i] += __shfl_xor_sync(0xFFFFFFFFu, s[i], 8);
      const int he = wm * 8 + r_even, ho = wm * 8 + r_odd;
      if (wk == 1 && quad < 2) {
        s_qk[he * QKLD + c_col16 + 0] = s[0]; s_qk[he * QKLD + c_col16 + 1] = s[1];
        s_qk[he * QKLD + c_col16 + 4] = s[4]; s_qk[he * QKLD + c_col16 + 5] = s[5];
        s_qk[ho * QKLD + c_col16 + 0] = s[2]; s_qk[ho * QKLD + c_col16 + 1] = s[3];
        s_qk[ho * QKLD + c_col16 + 4] = s[6]; s_qk[ho * QKLD + c_col16 + 5] = s[7];
      }
      __syncthreads();

      // 3. In-warp 16-key online softmax across all 64 heads (wk == 0 warps).
      if (wk == 0) {
        auto finish_row = [&](int h, float v0, float v1, float v2, float v3) {
          const float sv0 = (c_col16 + 0 < count) ? ((v0 + s_qk[h * QKLD + c_col16 + 0]) * softmax_scale) : -INFINITY;
          const float sv1 = (c_col16 + 1 < count) ? ((v1 + s_qk[h * QKLD + c_col16 + 1]) * softmax_scale) : -INFINITY;
          const float sv2 = (c_col16 + 4 < count) ? ((v2 + s_qk[h * QKLD + c_col16 + 4]) * softmax_scale) : -INFINITY;
          const float sv3 = (c_col16 + 5 < count) ? ((v3 + s_qk[h * QKLD + c_col16 + 5]) * softmax_scale) : -INFINITY;
          float mx = fmaxf(fmaxf(sv0, sv1), fmaxf(sv2, sv3));
          mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
          mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
          const float m_old = run_m[h], l_old = run_l[h];
          const float m_new = (l_old > 0.0f) ? fmaxf(m_old, mx) : mx;
          const float e0 = (c_col16 + 0 < count) ? __expf(sv0 - m_new) : 0.0f;
          const float e1 = (c_col16 + 1 < count) ? __expf(sv1 - m_new) : 0.0f;
          const float e2 = (c_col16 + 4 < count) ? __expf(sv2 - m_new) : 0.0f;
          const float e3 = (c_col16 + 5 < count) ? __expf(sv3 - m_new) : 0.0f;
          float ls = (e0 + e1) + (e2 + e3);
          ls += __shfl_xor_sync(0xFFFFFFFFu, ls, 2);
          ls += __shfl_xor_sync(0xFFFFFFFFu, ls, 4);
          if (quad < 2) {
            *reinterpret_cast<half2*>(ps + h * PLD + c_col16 + 0) = __floats2half2_rn(e0, e1);
            *reinterpret_cast<half2*>(ps + h * PLD + c_col16 + 4) = __floats2half2_rn(e2, e3);
          }
          if (quad == 0 && (lane & 2) == 0) {
            const bool chg = (l_old > 0.0f) && (m_new > m_old);
            const float a = chg ? __expf(m_old - m_new) : 1.0f;
            if (chg) any_rescale = 1u;
            alpha_sh[h] = a;
            run_l[h] = l_old * a + ls;
            run_m[h] = m_new;
          }
        };
        finish_row(he, s[0], s[1], s[4], s[5]);
        finish_row(ho, s[2], s[3], s[6], s[7]);
      }
      __syncthreads();
    }

    // 4. Conditional rescale + P[64,16] @ V[16,512] (bank-free XOR-swizzled ks!).
    {
      const int wh = warp >> 3, d_warp = (warp & 7) * 64;
      const int v_k_sub = lane & 3, v_col_sub = quad * 8 + ((lane & 16) >> 2);
      if (any_rescale) {
#pragma unroll
        for (int hm = 0; hm < 4; ++hm) {
          const float ae = alpha_sh[wh * 32 + hm * 8 + r_even];
          const float ao = alpha_sh[wh * 32 + hm * 8 + r_odd];
#pragma unroll
          for (int dn = 0; dn < 2; ++dn) {
            o[hm][dn][0] *= ae; o[hm][dn][1] *= ae; o[hm][dn][4] *= ae; o[hm][dn][5] *= ae;
            o[hm][dn][2] *= ao; o[hm][dn][3] *= ao; o[hm][dn][6] *= ao; o[hm][dn][7] *= ao;
          }
        }
      }
      const int k_lim = (count + 3) & ~3;
      for (int ks_sub = 0; ks_sub < k_lim; ks_sub += 4) {
        const int vr = ks_sub + v_k_sub, v_swz = (vr & 7) << 3;
        const uint2 vv0 = *reinterpret_cast<const uint2*>(ks + vr * D + ((d_warp + v_col_sub) ^ v_swz));
        const uint2 vv1 = *reinterpret_cast<const uint2*>(ks + vr * D + ((d_warp + 32 + v_col_sub) ^ v_swz));
#pragma unroll
        for (int hm = 0; hm < 4; ++hm) {
          const uint2 pa = *reinterpret_cast<const uint2*>(ps + (wh * 32 + hm * 8 + in_quad) * PLD + ks_sub);
          mla_mma_m8n8k4_rr(o[hm][0], pa.x, pa.y, vv0.x, vv0.y);
          mla_mma_m8n8k4_rr(o[hm][1], pa.x, pa.y, vv1.x, vv1.y);
        }
      }
      __syncthreads();
    }
  }

  // 5. Epilogue: DirectP2p stages O in qs[] SMEM -> coalesced 128-bit NVLink
  //    push straight to peers; local mode writes half2 directly to out_local.
  if (tid < H4) {
    const int g = tid >> 4, hl = tid & 15;
    const float lv = run_l[tid], lse_v = (lv > 0.0f) ? (run_m[tid] + logf(lv)) : -1e30f;
    float* lb = DirectP2p ? mla_pick4(g, peers.lse) : lse_local_fp32;
    float* ls = reinterpret_cast<float*>(
        reinterpret_cast<uint8_t*>(lb) +
        static_cast<int64_t>(DirectP2p ? dcp_rank : g) * peer_stride_bytes) +
        static_cast<size_t>(tok) * H + hl;
    if (DirectP2p && g != dcp_rank) mla_st_cg_f32(ls, lse_v);
    else *ls = lse_v;
  }
  const int wh = warp >> 3, d_warp = (warp & 7) * 64, c_col32 = quad * 8 + (lane & 2);
  if constexpr (DirectP2p) {
#pragma unroll
    for (int hm = 0; hm < 4; ++hm) {
      const int h0 = wh * 32 + hm * 8 + r_even, h2 = wh * 32 + hm * 8 + r_odd;
      const float inv0 = (run_l[h0] > 0.0f) ? (1.0f / run_l[h0]) : 0.0f;
      const float inv2 = (run_l[h2] > 0.0f) ? (1.0f / run_l[h2]) : 0.0f;
      __half* s0 = qs + h0 * D + d_warp + c_col32;
      __half* s2 = qs + h2 * D + d_warp + c_col32;
#pragma unroll
      for (int dn = 0; dn < 2; ++dn) {
        const int doff = dn * 32;
        *reinterpret_cast<half2*>(s0 + doff + 0) = __floats2half2_rn(o[hm][dn][0] * inv0, o[hm][dn][1] * inv0);
        *reinterpret_cast<half2*>(s0 + doff + 4) = __floats2half2_rn(o[hm][dn][4] * inv0, o[hm][dn][5] * inv0);
        *reinterpret_cast<half2*>(s2 + doff + 0) = __floats2half2_rn(o[hm][dn][2] * inv2, o[hm][dn][3] * inv2);
        *reinterpret_cast<half2*>(s2 + doff + 4) = __floats2half2_rn(o[hm][dn][6] * inv2, o[hm][dn][7] * inv2);
      }
    }
    __syncthreads();
    const int pair = tid >> 6, c = (tid & 63) << 3;
    const int g = ((pair & 3) + dcp_rank) & 3;
    __half* dst_b = reinterpret_cast<__half*>(
        static_cast<uint8_t*>(mla_pick4(g, peers.out)) +
        static_cast<int64_t>(dcp_rank) * peer_stride_bytes) +
        static_cast<size_t>(tok) * H * D + c;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int hl = (u << 1) | (pair >> 2), h = (g << 4) | hl;
      const uint4 v = *reinterpret_cast<const uint4*>(qs + h * D + c);
      auto* dp = reinterpret_cast<uint4*>(dst_b + hl * D);
      if (g == dcp_rank) *dp = v;
      else mla_st_cg_v4(dp, v);
    }
  } else {
    const int g_base = wh * 2;
    __half* o_dst0 = reinterpret_cast<__half*>(static_cast<uint8_t*>(out_local_fp16) + static_cast<int64_t>(g_base) * peer_stride_bytes) + static_cast<size_t>(tok) * H * D;
    __half* o_dst1 = reinterpret_cast<__half*>(static_cast<uint8_t*>(out_local_fp16) + static_cast<int64_t>(g_base + 1) * peer_stride_bytes) + static_cast<size_t>(tok) * H * D;
#pragma unroll
    for (int hm = 0; hm < 4; ++hm) {
      const int h0 = wh * 32 + hm * 8 + r_even, h2 = wh * 32 + hm * 8 + r_odd;
      const float inv0 = (run_l[h0] > 0.0f) ? (1.0f / run_l[h0]) : 0.0f;
      const float inv2 = (run_l[h2] > 0.0f) ? (1.0f / run_l[h2]) : 0.0f;
      __half* dst0 = (hm < 2 ? o_dst0 : o_dst1) + (h0 & 15) * D + d_warp + c_col32;
      __half* dst2 = (hm < 2 ? o_dst0 : o_dst1) + (h2 & 15) * D + d_warp + c_col32;
#pragma unroll
      for (int dn = 0; dn < 2; ++dn) {
        const int doff = dn * 32;
        *reinterpret_cast<half2*>(dst0 + doff + 0) = __floats2half2_rn(o[hm][dn][0] * inv0, o[hm][dn][1] * inv0);
        *reinterpret_cast<half2*>(dst0 + doff + 4) = __floats2half2_rn(o[hm][dn][4] * inv0, o[hm][dn][5] * inv0);
        *reinterpret_cast<half2*>(dst2 + doff + 0) = __floats2half2_rn(o[hm][dn][2] * inv2, o[hm][dn][3] * inv2);
        *reinterpret_cast<half2*>(dst2 + doff + 4) = __floats2half2_rn(o[hm][dn][6] * inv2, o[hm][dn][7] * inv2);
      }
    }
  }
}

__global__ __launch_bounds__(128, 4) void mla_dcp_splitk_reduce_kernel(
    const __half* __restrict__ split_o_fp16,
    const float* __restrict__ split_lse_fp32, void* __restrict__ out_local_fp16,
    float* __restrict__ lse_local_fp32, int64_t peer_stride_bytes,
    int32_t num_tokens, int32_t dcp_size, int32_t num_splits) {
  constexpr int H = 16;
  constexpr int D = 512;
  __shared__ float s_w[16];
  __shared__ float s_inv_z;

  const int32_t tg = static_cast<int32_t>(blockIdx.x);
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  if (tg >= num_tokens * dcp_size || h >= H) return;

  const int32_t grp = tg / num_tokens;
  const int32_t tok = tg - grp * num_tokens;
  const size_t base_s = static_cast<size_t>(tg) * num_splits;

  if (tid == 0) {
    float g_max = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
      const float lv = split_lse_fp32[(base_s + s) * H + h];
      if (lv > -1e20f) g_max = fmaxf(g_max, lv);
    }
    float z = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
      const float lv = split_lse_fp32[(base_s + s) * H + h];
      const float w = (lv > -1e20f) ? expf(lv - g_max) : 0.0f;
      s_w[s] = w;
      z += w;
    }
    auto* lse_slot = reinterpret_cast<float*>(
        reinterpret_cast<uint8_t*>(lse_local_fp32) +
        static_cast<int64_t>(grp) * peer_stride_bytes);
    lse_slot[static_cast<size_t>(tok) * H + h] =
        (z > 0.0f) ? (g_max + logf(z)) : -1e30f;
    s_inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
  }
  __syncthreads();

  const int d = tid * 4;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (int s = 0; s < num_splits; ++s) {
    const float w = s_w[s];
    if (w == 0.0f) continue;
    const uint2 v = *reinterpret_cast<const uint2*>(
        split_o_fp16 + ((base_s + s) * H + h) * D + d);
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
    a0 = fmaf(w, f0.x, a0);
    a1 = fmaf(w, f0.y, a1);
    a2 = fmaf(w, f1.x, a2);
    a3 = fmaf(w, f1.y, a3);
  }
  const float inv = s_inv_z;
  auto* out_slot = reinterpret_cast<__half*>(
      static_cast<uint8_t*>(out_local_fp16) +
      static_cast<int64_t>(grp) * peer_stride_bytes);
  auto* dst = reinterpret_cast<half2*>(
      out_slot + (static_cast<size_t>(tok) * H + h) * D + d);
  dst[0] = __floats2half2_rn(a0 * inv, a1 * inv);
  dst[1] = __floats2half2_rn(a2 * inv, a3 * inv);
}

// ============================================================================
// 4. DCP Shard FP32 LSE Combine + Attn-Sink + Fused Inverse Tail-64 RoPE
// ============================================================================

__global__ __launch_bounds__(128, 4) void mla_dcp_combine_invrope_kernel(
    const void* __restrict__ out_partials_fp16,
    const float* __restrict__ lse_partials_fp32,
    const float* __restrict__ attn_sink_fp32,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ positions, __half* __restrict__ out_fp16,
    int64_t peer_stride_bytes, int32_t num_tokens, int32_t num_q_heads,
    int32_t num_shards, int32_t max_position, int32_t group2_layout,
    int32_t out_group_stride_tokens, int32_t out_token_offset) {
  constexpr int D = 512;
  __shared__ float s_w[8];
  __shared__ float s_inv_z;

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  if (tok >= num_tokens || h >= num_q_heads) return;

  if (tid == 0) {
    const float sink =
        (attn_sink_fp32 != nullptr) ? __ldg(attn_sink_fp32 + h) : -1e30f;
    float g_max = sink;
    for (int s = 0; s < num_shards; ++s) {
      const float* lse_s = reinterpret_cast<const float*>(
          reinterpret_cast<const uint8_t*>(lse_partials_fp32) +
          static_cast<int64_t>(s) * peer_stride_bytes);
      const float lv = lse_s[static_cast<size_t>(tok) * num_q_heads + h];
      if (lv > -1e20f) g_max = fmaxf(g_max, lv);
    }
    float z = (sink > -1e20f) ? expf(sink - g_max) : 0.0f;
    for (int s = 0; s < num_shards; ++s) {
      const float* lse_s = reinterpret_cast<const float*>(
          reinterpret_cast<const uint8_t*>(lse_partials_fp32) +
          static_cast<int64_t>(s) * peer_stride_bytes);
      const float lv = lse_s[static_cast<size_t>(tok) * num_q_heads + h];
      const float w = (lv > -1e20f) ? expf(lv - g_max) : 0.0f;
      s_w[s] = w;
      z += w;
    }
    s_inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
  }
  __syncthreads();

  const int d = tid * 4;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (int s = 0; s < num_shards; ++s) {
    const float w = s_w[s];
    if (w == 0.0f) continue;
    const __half* out_s = reinterpret_cast<const __half*>(
        static_cast<const uint8_t*>(out_partials_fp16) +
        static_cast<int64_t>(s) * peer_stride_bytes);
    const uint2 v = *reinterpret_cast<const uint2*>(
        out_s + (static_cast<size_t>(tok) * num_q_heads + h) * D + d);
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
    a0 = fmaf(w, f0.x, a0);
    a1 = fmaf(w, f0.y, a1);
    a2 = fmaf(w, f1.x, a2);
    a3 = fmaf(w, f1.y, a3);
  }

  const float inv = s_inv_z;
  float v0 = a0 * inv;
  float v1 = a1 * inv;
  float v2 = a2 * inv;
  float v3 = a3 * inv;

  if (cos_sin_cache != nullptr && d >= D - 64) {
    v0 = __half2float(__float2half_rn(v0));
    v1 = __half2float(__float2half_rn(v1));
    v2 = __half2float(__float2half_rn(v2));
    v3 = __half2float(__float2half_rn(v3));
    int32_t rp = __ldg(positions + tok);
    if (rp < 0) rp = 0;
    if (rp >= max_position) rp = max_position - 1;
    const float* cs = cos_sin_cache + static_cast<int64_t>(rp) * 64;
    const int p0 = (d - (D - 64)) >> 1;
    const int p1 = p0 + 1;
    const float c0 = __ldg(cs + p0), s0 = -__ldg(cs + 32 + p0);
    const float c1 = __ldg(cs + p1), s1 = -__ldg(cs + 32 + p1);
    const float r0 = v0 * c0 - v1 * s0;
    const float r1 = v0 * s0 + v1 * c0;
    const float r2 = v2 * c1 - v3 * s1;
    const float r3 = v2 * s1 + v3 * c1;
    v0 = r0;
    v1 = r1;
    v2 = r2;
    v3 = r3;
  }

  const size_t out_off = (group2_layout != 0 && num_q_heads == 16)
      ? ((static_cast<size_t>(h >> 3) * out_group_stride_tokens + (out_token_offset + tok)) * 8 + (h & 7)) * D + d
      : (static_cast<size_t>(out_token_offset + tok) * num_q_heads + h) * D + d;
  auto* dst = reinterpret_cast<half2*>(out_fp16 + out_off);
  dst[0] = __floats2half2_rn(v0, v1);
  dst[1] = __floats2half2_rn(v2, v3);
}

template <typename KernelFn>
void ensure_max_smem(KernelFn fn, std::atomic<uint32_t>& mask, uint32_t bit, int bytes) {
  if (bit == 0u || (mask.load(std::memory_order_relaxed) & bit) == 0u) {
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    if (bit != 0u) mask.fetch_or(bit, std::memory_order_relaxed);
  }
}
}  // namespace

// ============================================================================
// C ABI Exports
// ============================================================================

extern "C" {

OnecatStatus onecat_attn_mla_ring_prep_fp16(const OnecatMlaRingPrepDesc* desc,
                                            OnecatStream stream) {
  if (!desc) { onecat::detail::set_last_error("onecat_attn_mla_ring_prep_fp16: null desc"); return ONECAT_ERR_INVALID_ARG; }
  if (desc->num_tokens <= 0) return ONECAT_OK;
  if (!desc->q_inout || !desc->kv_raw_fp16 || !desc->kv_norm_w_fp16 ||
      !desc->cos_sin_cache || !desc->positions || desc->num_q_heads <= 0 ||
      desc->head_dim != 512 || desc->max_position <= 0 ||
      (desc->direct_ring_write != 0 &&
       (!desc->win_ring_fp16 || !desc->token_to_seq || !desc->state_slots ||
        desc->win_ring_len <= 0))) {
    onecat::detail::set_last_error("onecat_attn_mla_ring_prep_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess)
    return onecat::detail::check_cuda(dev_guard.err, "onecat_attn_mla_ring_prep_fp16");
  const dim3 grid(static_cast<unsigned int>(desc->num_tokens),
                  static_cast<unsigned int>(1 + (desc->num_q_heads + 3) / 4));
  mla_ring_prep_fp16_kernel<<<grid, 128, 0, onecat::detail::unwrap_stream(stream)>>>(
      static_cast<__half*>(desc->q_inout), static_cast<const __half*>(desc->kv_raw_fp16),
      static_cast<const __half*>(desc->kv_norm_w_fp16), static_cast<__half*>(desc->kv_normed_out_fp16),
      static_cast<__half*>(desc->win_ring_fp16), desc->cos_sin_cache, desc->token_to_seq,
      desc->state_slots, desc->positions, desc->num_tokens, desc->num_q_heads,
      desc->win_ring_len, desc->max_position, desc->norm_eps, desc->direct_ring_write);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_attn_mla_ring_prep_fp16");
}

OnecatStatus onecat_attn_mla_ring_commit_fp16(const OnecatMlaRingCommitDesc* desc,
                                              OnecatStream stream) {
  if (!desc) { onecat::detail::set_last_error("onecat_attn_mla_ring_commit_fp16: null desc"); return ONECAT_ERR_INVALID_ARG; }
  if (desc->num_seqs <= 0) return ONECAT_OK;
  if (!desc->kv_normed_fp16 || !desc->win_ring_fp16 || !desc->query_start_loc ||
      !desc->state_slots || !desc->positions || desc->window_size <= 0 || desc->win_ring_len <= 0) {
    onecat::detail::set_last_error("onecat_attn_mla_ring_commit_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess)
    return onecat::detail::check_cuda(dev_guard.err, "onecat_attn_mla_ring_commit_fp16");
  mla_ring_commit_fp16_kernel<<<static_cast<unsigned int>(desc->num_seqs), 256, 0,
                                onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const __half*>(desc->kv_normed_fp16), static_cast<__half*>(desc->win_ring_fp16),
      desc->query_start_loc, desc->state_slots, desc->positions, desc->num_seqs,
      desc->window_size, desc->win_ring_len);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_attn_mla_ring_commit_fp16");
}

OnecatStatus onecat_attn_paged_latent_write_int8(const OnecatPagedLatentInt8WriteDesc* desc,
                                                 OnecatStream stream) {
  if (!desc) { onecat::detail::set_last_error("onecat_attn_paged_latent_write_int8: null desc"); return ONECAT_ERR_INVALID_ARG; }
  if (desc->num_tokens <= 0) return ONECAT_OK;
  const int32_t dcp_size = (desc->dcp_size > 0) ? desc->dcp_size : 1;
  if (!desc->src_fp16 || !desc->kv_cache_i8 || !desc->kv_scales_fp32 || !desc->block_table ||
      !desc->token_to_seq || !desc->positions || desc->max_blocks_per_seq <= 0 ||
      desc->block_size <= 0 || (desc->ratio != 1 && desc->ratio != 2) ||
      (desc->block_size % desc->ratio) != 0 || desc->dim <= 0 || (desc->dim % 64) != 0 ||
      desc->dim > 512 || (dcp_size & (dcp_size - 1)) != 0 || desc->dcp_rank < 0 ||
      desc->dcp_rank >= dcp_size) {
    onecat::detail::set_last_error("onecat_attn_paged_latent_write_int8: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess)
    return onecat::detail::check_cuda(dev_guard.err, "onecat_attn_paged_latent_write_int8");
  const int32_t threads = (desc->dim >> 6) * 32;  // 256 for 512, 64 for 128
  mla_paged_latent_write_int8_kernel<<<static_cast<unsigned int>(desc->num_tokens),
                                       static_cast<unsigned int>(threads), 0,
                                       onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const __half*>(desc->src_fp16), static_cast<int8_t*>(desc->kv_cache_i8),
      desc->kv_scales_fp32, desc->block_table, desc->token_to_seq, desc->positions,
      desc->num_tokens, desc->max_blocks_per_seq, desc->block_size, desc->ratio, desc->dim,
      dcp_size - 1, mla_dcp_pow2_shift(dcp_size), desc->dcp_rank,
      desc->virtual_dummy_block, desc->phys_dummy_block);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_attn_paged_latent_write_int8");
}

OnecatStatus onecat_kv_block_copy_bytes(void* cache_bytes, const int32_t* src_vblocks,
                                        const int32_t* dst_vblocks, int32_t num_pairs,
                                        int32_t bytes_per_block, int32_t dcp_size,
                                        int32_t dcp_rank, int32_t virtual_dummy_block,
                                        int32_t phys_dummy_block, OnecatStream stream) {
  if (num_pairs <= 0 || bytes_per_block <= 0) return ONECAT_OK;
  const int32_t ds = (dcp_size > 0) ? dcp_size : 1;
  if (!cache_bytes || !src_vblocks || !dst_vblocks || (ds & (ds - 1)) != 0 ||
      dcp_rank < 0 || dcp_rank >= ds) {
    onecat::detail::set_last_error("onecat_kv_block_copy_bytes: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess)
    return onecat::detail::check_cuda(dev_guard.err, "onecat_kv_block_copy_bytes");
  kv_block_copy_bytes_kernel<<<static_cast<unsigned int>(num_pairs), 256, 0,
                               onecat::detail::unwrap_stream(stream)>>>(
      static_cast<uint8_t*>(cache_bytes), src_vblocks, dst_vblocks, num_pairs,
      bytes_per_block, ds - 1, mla_dcp_pow2_shift(ds), dcp_rank,
      virtual_dummy_block, phys_dummy_block);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_kv_block_copy_bytes");
}

OnecatStatus onecat_attn_mla_dcp_int8(OnecatSession sess,
                                      const OnecatMlaDcpInt8AttnDesc* desc,
                                      OnecatStream stream) {
  if (!desc) { onecat::detail::set_last_error("onecat_attn_mla_dcp_int8: null desc"); return ONECAT_ERR_INVALID_ARG; }
  if (desc->num_tokens <= 0) return ONECAT_OK;
  const int32_t dcp_size = (desc->dcp_size > 0) ? desc->dcp_size : 1;
  if (!desc->q_fp16 || !desc->win_ring_fp16 || !desc->token_to_seq ||
      !desc->query_start_loc || !desc->state_slots || !desc->positions ||
      !desc->out_local_fp16 || !desc->lse_local_fp32 || desc->local_q_heads != 16 ||
      desc->head_dim != 512 || desc->block_size <= 0 || desc->window_size <= 0 ||
      desc->win_ring_len <= 0 || (desc->ratio != 0 && desc->ratio != 1 && desc->ratio != 2) ||
      (desc->ratio > 0 && (!desc->block_table || desc->max_blocks_per_seq <= 0)) ||
      (dcp_size & (dcp_size - 1)) != 0 || dcp_size > 8 || desc->dcp_rank < 0 ||
      desc->dcp_rank >= dcp_size) {
    onecat::detail::set_last_error("onecat_attn_mla_dcp_int8: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int target_dev = (sess != nullptr) ? onecat::detail::unwrap_device(sess)
                                           : onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(target_dev);
  if (dev_guard.err != cudaSuccess)
    return onecat::detail::check_cuda(dev_guard.err, "onecat_attn_mla_dcp_int8");
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  constexpr int kDynSmem = static_cast<int>(
      sizeof(half) * (32 * 520) + sizeof(float) * (8 * 16 * 20 + 16 * 16) +
      sizeof(half) * (16 * 40));
  const int32_t dcp_mask = dcp_size - 1, dcp_shift = mla_dcp_pow2_shift(dcp_size);
  int32_t num_splits = 1;
  const int32_t base_ctas = desc->num_tokens * dcp_size;
  if (desc->ratio > 0 && base_ctas < 64 && desc->workspace != nullptr) {
    const int32_t desired = (base_ctas <= 8) ? 8 : ((base_ctas <= 32) ? 4 : 2);
    const size_t total_slots = static_cast<size_t>(base_ctas) * desired;
    const size_t lse_bytes = ((total_slots * 16u * sizeof(float) + 255u) & ~size_t(255u));
    if (lse_bytes + total_slots * 16u * 512u * sizeof(__half) <= desc->workspace_bytes)
      num_splits = desired;
  }
  static std::atomic<uint32_t> smem_mask_0{0u}, smem_mask_1{0u}, smem_mask_f64{0u};
  const uint32_t dev_bit = (target_dev >= 0 && target_dev < 32) ? (1u << target_dev) : 0u;
  if (num_splits == 1 && dcp_size == 4 && desc->num_tokens >= 16) {
    constexpr int kDynSmem64 = static_cast<int>(
        sizeof(half) * ((64 + 16) * 512) + sizeof(float) * (64 * 20) + sizeof(half) * (64 * 24));
    ensure_max_smem(mla_dcp_int8_fused64_hmma_kernel<false>, smem_mask_f64, dev_bit, kDynSmem64);
    const MlaP2pPeers4 empty_peers{};
    mla_dcp_int8_fused64_hmma_kernel<false><<<static_cast<unsigned int>(desc->num_tokens), 512, kDynSmem64, cu_stream>>>(
        static_cast<const __half*>(desc->q_fp16), empty_peers, static_cast<const __half*>(desc->win_ring_fp16),
        static_cast<const __half*>(desc->kv_normed_fp16), static_cast<const int8_t*>(desc->comp_cache_i8),
        desc->comp_scales_fp32, desc->block_table, desc->token_to_seq, desc->query_start_loc,
        desc->state_slots, desc->positions, desc->topk_indices, desc->out_local_fp16,
        desc->lse_local_fp32, desc->peer_stride_bytes, desc->num_tokens, desc->token_offset,
        desc->max_blocks_per_seq, desc->block_size, desc->ratio, desc->window_size,
        desc->win_ring_len, desc->topk, dcp_size, dcp_mask, dcp_shift, desc->dcp_rank,
        desc->virtual_dummy_block, desc->phys_dummy_block, desc->softmax_scale);
    return onecat::detail::check_cuda(cudaGetLastError(), "onecat_attn_mla_dcp_int8(fused64)");
  }
  if (num_splits > 1) {
    ensure_max_smem(mla_dcp_int8_hmma_kernel<true>, smem_mask_1, dev_bit, kDynSmem);
    const size_t total_slots = static_cast<size_t>(base_ctas) * num_splits;
    const size_t lse_bytes = ((total_slots * 16u * sizeof(float) + 255u) & ~size_t(255u));
    auto* ws = static_cast<uint8_t*>(desc->workspace);
    auto* split_lse = reinterpret_cast<float*>(ws);
    auto* split_o = reinterpret_cast<__half*>(ws + lse_bytes);
    const dim3 grid(static_cast<unsigned int>(desc->num_tokens),
                    static_cast<unsigned int>(dcp_size), static_cast<unsigned int>(num_splits));
    mla_dcp_int8_hmma_kernel<true><<<grid, 256, kDynSmem, cu_stream>>>(
        static_cast<const __half*>(desc->q_fp16), static_cast<const __half*>(desc->win_ring_fp16),
        static_cast<const __half*>(desc->kv_normed_fp16), static_cast<const int8_t*>(desc->comp_cache_i8),
        desc->comp_scales_fp32, desc->block_table, desc->token_to_seq, desc->query_start_loc,
        desc->state_slots, desc->positions, desc->topk_indices, desc->out_local_fp16,
        desc->lse_local_fp32, split_o, split_lse, desc->peer_stride_bytes, desc->num_tokens,
        desc->token_offset, desc->max_blocks_per_seq, desc->block_size, desc->ratio,
        desc->window_size, desc->win_ring_len, desc->topk, dcp_size, dcp_mask, dcp_shift,
        desc->dcp_rank, desc->virtual_dummy_block, desc->phys_dummy_block, desc->softmax_scale,
        num_splits);
    OnecatStatus st = onecat::detail::check_cuda(cudaGetLastError(), "onecat_attn_mla_dcp_int8(splitk)");
    if (st != ONECAT_OK) return st;
    mla_dcp_splitk_reduce_kernel<<<dim3(static_cast<unsigned int>(base_ctas), 16u), 128, 0, cu_stream>>>(
        split_o, split_lse, desc->out_local_fp16, desc->lse_local_fp32,
        desc->peer_stride_bytes, desc->num_tokens, dcp_size, num_splits);
    return onecat::detail::check_cuda(cudaGetLastError(), "onecat_attn_mla_dcp_int8(reduce)");
  }
  ensure_max_smem(mla_dcp_int8_hmma_kernel<false>, smem_mask_0, dev_bit, kDynSmem);
  const dim3 grid(static_cast<unsigned int>(desc->num_tokens), static_cast<unsigned int>(dcp_size));
  mla_dcp_int8_hmma_kernel<false><<<grid, 256, kDynSmem, cu_stream>>>(
      static_cast<const __half*>(desc->q_fp16), static_cast<const __half*>(desc->win_ring_fp16),
      static_cast<const __half*>(desc->kv_normed_fp16), static_cast<const int8_t*>(desc->comp_cache_i8),
      desc->comp_scales_fp32, desc->block_table, desc->token_to_seq, desc->query_start_loc,
      desc->state_slots, desc->positions, desc->topk_indices, desc->out_local_fp16,
      desc->lse_local_fp32, nullptr, nullptr, desc->peer_stride_bytes, desc->num_tokens,
      desc->token_offset, desc->max_blocks_per_seq, desc->block_size, desc->ratio,
      desc->window_size, desc->win_ring_len, desc->topk, dcp_size, dcp_mask, dcp_shift,
      desc->dcp_rank, desc->virtual_dummy_block, desc->phys_dummy_block, desc->softmax_scale, 1);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_attn_mla_dcp_int8");
}

OnecatStatus onecat_attn_mla_dcp_int8_p2p(
    OnecatSession sess, OnecatComm comm,
    const OnecatMlaDcpInt8AttnDesc* desc, OnecatStream stream) {
  if (!desc) { onecat::detail::set_last_error("onecat_attn_mla_dcp_int8_p2p: null desc"); return ONECAT_ERR_INVALID_ARG; }
  if (desc->num_tokens <= 0) return ONECAT_OK;
  if (!comm || !desc->q_fp16 || !desc->win_ring_fp16 || !desc->token_to_seq ||
      !desc->query_start_loc || !desc->state_slots || !desc->positions ||
      !desc->out_local_fp16 || !desc->lse_local_fp32 || desc->local_q_heads != 16 ||
      desc->head_dim != 512 || desc->dcp_size != 4 || desc->num_tokens < 16 ||
      desc->dcp_rank < 0 || desc->dcp_rank >= 4 || desc->block_size <= 0 ||
      desc->window_size <= 0 || desc->win_ring_len <= 0 ||
      (desc->ratio != 0 && desc->ratio != 1 && desc->ratio != 2) ||
      (desc->ratio > 0 && (!desc->block_table || desc->max_blocks_per_seq <= 0))) {
    onecat::detail::set_last_error("onecat_attn_mla_dcp_int8_p2p: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int target_dev = (sess != nullptr) ? onecat::detail::unwrap_device(sess)
                                           : onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(target_dev);
  if (dev_guard.err != cudaSuccess)
    return onecat::detail::check_cuda(dev_guard.err, "onecat_attn_mla_dcp_int8_p2p");
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(cu_stream, &cap_st) == cudaSuccess &&
      cap_st != cudaStreamCaptureStatusNone) {
    onecat::detail::set_last_error("onecat_attn_mla_dcp_int8_p2p: unsupported during CUDA graph capture");
    return ONECAT_ERR_UNSUPPORTED;
  }
  // Preload module + set SMEM attribute BEFORE any cross-GPU barrier (CUDA 12 lazy-load safe!).
  static std::atomic<uint32_t> smem_mask_p2p{0u};
  const uint32_t dev_bit = (target_dev >= 0 && target_dev < 32) ? (1u << target_dev) : 0u;
  constexpr int kDynSmem64 = static_cast<int>(
      sizeof(half) * ((64 + 16) * 512) + sizeof(float) * (64 * 20) + sizeof(half) * (64 * 24));
  ensure_max_smem(mla_dcp_int8_fused64_hmma_kernel<true>, smem_mask_p2p, dev_bit, kDynSmem64);
  const void* q_arr[onecat::comm::kMaxP2PRanks] = {};
  void* o_arr[onecat::comm::kMaxP2PRanks] = {};
  void* l_arr[onecat::comm::kMaxP2PRanks] = {};
  if (!onecat::comm::p2p_exchange_3ptrs(comm, desc->q_fp16, desc->out_local_fp16,
                                        desc->lse_local_fp32, q_arr, o_arr, l_arr)) {
    onecat::detail::set_last_error("onecat_attn_mla_dcp_int8_p2p: requires 4-GPU local full-mesh NVLink P2P");
    return ONECAT_ERR_UNSUPPORTED;
  }
  MlaP2pPeers4 peers{};
  for (int r = 0; r < 4; ++r) {
    peers.q[r] = static_cast<const __half*>(q_arr[r]);
    peers.out[r] = o_arr[r];
    peers.lse[r] = static_cast<float*>(l_arr[r]);
  }
  OnecatStatus st = onecat::comm::p2p_barrier(comm, stream);
  if (st != ONECAT_OK) return st;
  mla_dcp_int8_fused64_hmma_kernel<true><<<static_cast<unsigned int>(desc->num_tokens), 512, kDynSmem64, cu_stream>>>(
      nullptr, peers, static_cast<const __half*>(desc->win_ring_fp16),
      static_cast<const __half*>(desc->kv_normed_fp16), static_cast<const int8_t*>(desc->comp_cache_i8),
      desc->comp_scales_fp32, desc->block_table, desc->token_to_seq, desc->query_start_loc,
      desc->state_slots, desc->positions, desc->topk_indices, nullptr, nullptr,
      desc->peer_stride_bytes, desc->num_tokens, desc->token_offset,
      desc->max_blocks_per_seq, desc->block_size, desc->ratio, desc->window_size,
      desc->win_ring_len, desc->topk, 4, 3, 2, desc->dcp_rank,
      desc->virtual_dummy_block, desc->phys_dummy_block, desc->softmax_scale);
  st = onecat::detail::check_cuda(cudaGetLastError(), "onecat_attn_mla_dcp_int8_p2p");
  if (st != ONECAT_OK) return st;
  return onecat::comm::p2p_barrier(comm, stream);
}

OnecatStatus onecat_attn_mla_dcp_combine_invrope(const OnecatMlaDcpCombineDesc* desc,
                                                 OnecatStream stream) {
  if (!desc) { onecat::detail::set_last_error("onecat_attn_mla_dcp_combine_invrope: null desc"); return ONECAT_ERR_INVALID_ARG; }
  if (desc->num_tokens <= 0) return ONECAT_OK;
  if (!desc->out_partials_fp16 || !desc->lse_partials_fp32 || !desc->out_fp16 ||
      desc->num_q_heads <= 0 || desc->head_dim != 512 || desc->num_shards <= 0 ||
      desc->num_shards > 8 || (desc->cos_sin_cache && (!desc->positions || desc->max_position <= 0))) {
    onecat::detail::set_last_error("onecat_attn_mla_dcp_combine_invrope: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess)
    return onecat::detail::check_cuda(dev_guard.err, "onecat_attn_mla_dcp_combine_invrope");
  const int32_t grp_stride =
      (desc->out_group_stride_tokens > 0) ? desc->out_group_stride_tokens : desc->num_tokens;
  const dim3 grid(static_cast<unsigned int>(desc->num_tokens),
                  static_cast<unsigned int>(desc->num_q_heads));
  mla_dcp_combine_invrope_kernel<<<grid, 128, 0, onecat::detail::unwrap_stream(stream)>>>(
      desc->out_partials_fp16, desc->lse_partials_fp32, desc->attn_sink_fp32,
      desc->cos_sin_cache, desc->positions, static_cast<__half*>(desc->out_fp16),
      desc->peer_stride_bytes, desc->num_tokens, desc->num_q_heads, desc->num_shards,
      desc->max_position, desc->group2_layout, grp_stride, desc->out_token_offset);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_attn_mla_dcp_combine_invrope");
}

}  // extern "C"
