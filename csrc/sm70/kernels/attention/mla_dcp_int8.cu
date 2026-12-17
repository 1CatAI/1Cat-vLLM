// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 Attention: MLA FP16 Sliding Window Ring, Per-64-Group
// Symmetric INT8 Paged Latent KV, DCP-Sharded HMMA884 Attention & FP32 LSE /
// Sink / Inverse-RoPE Combine (SM70 Volta AOT).
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0 on SM70.

#include "mla_dcp_int8_common.cuh"

namespace {

using namespace onecat::mla_detail;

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

__global__ __launch_bounds__(256) void kv_block_transfer_bytes_kernel(
    uint8_t* __restrict__ cache_bytes, uint8_t* __restrict__ linear_bytes,
    const int32_t* __restrict__ phys_blocks, int32_t num_blocks,
    int32_t bytes_per_block, int32_t is_scatter) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x);
  if (idx >= num_blocks) return;
  const int32_t pb = __ldg(phys_blocks + idx);
  if (pb < 0) return;
  uint8_t* paged = cache_bytes + static_cast<int64_t>(pb) * bytes_per_block;
  uint8_t* linear = linear_bytes + static_cast<int64_t>(idx) * bytes_per_block;
  const uint8_t* src = is_scatter ? linear : paged;
  uint8_t* dst = is_scatter ? paged : linear;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const bool aligned16 = ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);
  int32_t tail_start = 0;
  if (aligned16) {
    const int32_t n_u4 = bytes_per_block >> 4;
    for (int32_t i = tid; i < n_u4; i += 256) {
      reinterpret_cast<uint4*>(dst)[i] = __ldg(reinterpret_cast<const uint4*>(src) + i);
    }
    tail_start = n_u4 << 4;
  }
  for (int32_t i = tail_start + tid; i < bytes_per_block; i += 256) {
    dst[i] = src[i];
  }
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

template <bool UseSplitK, bool DirectPushOut = false>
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
    float* __restrict__ split_lse_fp32, MlaP2pPeers4 peers,
    int64_t peer_stride_bytes,
    int32_t num_tokens, int32_t token_offset, int32_t max_blocks_per_seq,
    int32_t block_size, int32_t ratio, int32_t window_size,
    int32_t win_ring_len, int32_t topk, int32_t dcp_size, int32_t dcp_mask,
    int32_t dcp_shift, int32_t dcp_rank, int32_t virtual_dummy_block,
    int32_t phys_dummy_block, float softmax_scale, int32_t num_splits) {
  static_assert(!(UseSplitK && DirectPushOut),
                "DirectPushOut applies only to non-SplitK direct emit");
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
  const int32_t raw_grp = static_cast<int32_t>(blockIdx.y);
  const int32_t split_id = UseSplitK ? static_cast<int32_t>(blockIdx.z) : 0;
  if (tok >= num_tokens || raw_grp >= dcp_size) return;
  const int32_t grp = DirectPushOut ? ((raw_grp + dcp_rank) & 3) : raw_grp;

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
    } else if constexpr (DirectPushOut) {
      auto* out_slot = reinterpret_cast<__half*>(
          static_cast<uint8_t*>(mla_pick4(grp, peers.out)) +
          static_cast<int64_t>(dcp_rank) * peer_stride_bytes);
      auto* lse_slot = reinterpret_cast<float*>(
          reinterpret_cast<uint8_t*>(mla_pick4(grp, peers.lse)) +
          static_cast<int64_t>(dcp_rank) * peer_stride_bytes);
      if (tid < H) {
        float* ls = lse_slot + static_cast<size_t>(tok) * H + tid;
        if (grp != dcp_rank) mla_st_cg_f32(ls, -1e30f);
        else *ls = -1e30f;
      }
      uint4* o_tok = reinterpret_cast<uint4*>(
          out_slot + static_cast<size_t>(tok) * H * D);
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      for (int i = tid; i < H * (D / 8); i += NT) {
        if (grp != dcp_rank) mla_st_cg_v4(o_tok + i, z);
        else o_tok[i] = z;
      }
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
  } else if constexpr (DirectPushOut) {
    auto* out_slot = reinterpret_cast<__half*>(
        static_cast<uint8_t*>(mla_pick4(grp, peers.out)) +
        static_cast<int64_t>(dcp_rank) * peer_stride_bytes);
    auto* lse_slot = reinterpret_cast<float*>(
        reinterpret_cast<uint8_t*>(mla_pick4(grp, peers.lse)) +
        static_cast<int64_t>(dcp_rank) * peer_stride_bytes);
    o_dst = out_slot + static_cast<size_t>(tok) * H * D;
    lse_dst = lse_slot + static_cast<size_t>(tok) * H;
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
    const float lse_v = (lv > 0.0f) ? (run_m[tid] + logf(lv)) : -1e30f;
    if constexpr (DirectPushOut) {
      if (grp != dcp_rank) mla_st_cg_f32(lse_dst + tid, lse_v);
      else lse_dst[tid] = lse_v;
    } else {
      lse_dst[tid] = lse_v;
    }
  }

  float* stg = reinterpret_cast<float*>(dsm) + warp * 256;
  __half* o_write =
      DirectPushOut ? reinterpret_cast<__half*>(dsm + 8192) : o_dst;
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
      *reinterpret_cast<half2*>(o_write + r * D + tile * 16 + c2) =
          __floats2half2_rn(stg[r * 16 + c2], stg[r * 16 + c2 + 1]);
    }
    __syncwarp();
  }
  if constexpr (DirectPushOut) {
    __syncthreads();
    const uint4* src_v = reinterpret_cast<const uint4*>(o_write);
    uint4* dst_v = reinterpret_cast<uint4*>(o_dst);
    for (int i = tid; i < H * (D / 8); i += NT) {
      const uint4 v = src_v[i];
      if (grp != dcp_rank) mla_st_cg_v4(dst_v + i, v);
      else dst_v[i] = v;
    }
  }
}


template <bool DirectPushOut = false>
__global__ __launch_bounds__(64, 8) void mla_dcp_splitk_reduce_kernel(
    const __half* __restrict__ split_o_fp16,
    const float* __restrict__ split_lse_fp32, void* __restrict__ out_local_fp16,
    float* __restrict__ lse_local_fp32, MlaP2pPeers4 peers,
    int64_t peer_stride_bytes, int32_t num_tokens, int32_t dcp_size,
    int32_t dcp_rank, int32_t num_splits) {
  constexpr int H = 16;
  constexpr int D = 512;
  __shared__ float s_w[16];
  __shared__ float s_inv_z;

  const int32_t tg_raw = static_cast<int32_t>(blockIdx.x);
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  if (tg_raw >= num_tokens * dcp_size || h >= H) return;

  const int32_t raw_grp = tg_raw / num_tokens;
  const int32_t tok = tg_raw - raw_grp * num_tokens;
  const int32_t grp = DirectPushOut ? ((raw_grp + dcp_rank) & 3) : raw_grp;
  const size_t base_s =
      (static_cast<size_t>(grp) * num_tokens + tok) * num_splits;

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
    const float lse_v = (z > 0.0f) ? (g_max + logf(z)) : -1e30f;
    if constexpr (DirectPushOut) {
      float* ls = reinterpret_cast<float*>(
          reinterpret_cast<uint8_t*>(mla_pick4(grp, peers.lse)) +
          static_cast<int64_t>(dcp_rank) * peer_stride_bytes) +
          static_cast<size_t>(tok) * H + h;
      if (grp != dcp_rank) mla_st_cg_f32(ls, lse_v);
      else *ls = lse_v;
    } else {
      auto* lse_slot = reinterpret_cast<float*>(
          reinterpret_cast<uint8_t*>(lse_local_fp32) +
          static_cast<int64_t>(grp) * peer_stride_bytes);
      lse_slot[static_cast<size_t>(tok) * H + h] = lse_v;
    }
    s_inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
  }
  __syncthreads();

  const int d = tid * 8;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  for (int s = 0; s < num_splits; ++s) {
    const float w = s_w[s];
    if (w == 0.0f) continue;
    const uint4 v = *reinterpret_cast<const uint4*>(
        split_o_fp16 + ((base_s + s) * H + h) * D + d);
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
    a0 = fmaf(w, f0.x, a0); a1 = fmaf(w, f0.y, a1);
    a2 = fmaf(w, f1.x, a2); a3 = fmaf(w, f1.y, a3);
    a4 = fmaf(w, f2.x, a4); a5 = fmaf(w, f2.y, a5);
    a6 = fmaf(w, f3.x, a6); a7 = fmaf(w, f3.y, a7);
  }
  const float inv = s_inv_z;
  const half2 h0 = __floats2half2_rn(a0 * inv, a1 * inv);
  const half2 h1 = __floats2half2_rn(a2 * inv, a3 * inv);
  const half2 h2 = __floats2half2_rn(a4 * inv, a5 * inv);
  const half2 h3 = __floats2half2_rn(a6 * inv, a7 * inv);
  const uint4 out_v = make_uint4(
      *reinterpret_cast<const uint32_t*>(&h0),
      *reinterpret_cast<const uint32_t*>(&h1),
      *reinterpret_cast<const uint32_t*>(&h2),
      *reinterpret_cast<const uint32_t*>(&h3));
  if constexpr (DirectPushOut) {
    auto* dst = reinterpret_cast<uint4*>(
        reinterpret_cast<__half*>(
            static_cast<uint8_t*>(mla_pick4(grp, peers.out)) +
            static_cast<int64_t>(dcp_rank) * peer_stride_bytes) +
        (static_cast<size_t>(tok) * H + h) * D + d);
    if (grp != dcp_rank) mla_st_cg_v4(dst, out_v);
    else *dst = out_v;
  } else {
    auto* out_slot = reinterpret_cast<__half*>(
        static_cast<uint8_t*>(out_local_fp16) +
        static_cast<int64_t>(grp) * peer_stride_bytes);
    *reinterpret_cast<uint4*>(
        out_slot + (static_cast<size_t>(tok) * H + h) * D + d) = out_v;
  }
}

// ============================================================================
// 4. DCP Shard FP32 LSE Combine + Attn-Sink + Fused Inverse Tail-64 RoPE
// ============================================================================

__global__ __launch_bounds__(64, 8) void mla_dcp_combine_invrope_kernel(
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

  const int d = tid * 8;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  for (int s = 0; s < num_shards; ++s) {
    const float w = s_w[s];
    if (w == 0.0f) continue;
    const __half* out_s = reinterpret_cast<const __half*>(
        static_cast<const uint8_t*>(out_partials_fp16) +
        static_cast<int64_t>(s) * peer_stride_bytes);
    const uint4 v = __ldcs(reinterpret_cast<const uint4*>(
        out_s + (static_cast<size_t>(tok) * num_q_heads + h) * D + d));
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
    a0 = fmaf(w, f0.x, a0); a1 = fmaf(w, f0.y, a1);
    a2 = fmaf(w, f1.x, a2); a3 = fmaf(w, f1.y, a3);
    a4 = fmaf(w, f2.x, a4); a5 = fmaf(w, f2.y, a5);
    a6 = fmaf(w, f3.x, a6); a7 = fmaf(w, f3.y, a7);
  }

  const float inv = s_inv_z;
  float v0 = a0 * inv, v1 = a1 * inv, v2 = a2 * inv, v3 = a3 * inv;
  float v4 = a4 * inv, v5 = a5 * inv, v6 = a6 * inv, v7 = a7 * inv;

  if (cos_sin_cache != nullptr && d >= D - 64) {
    int32_t rp = __ldg(positions + tok);
    if (rp < 0) rp = 0;
    if (rp >= max_position) rp = max_position - 1;
    const float* cs = cos_sin_cache + static_cast<int64_t>(rp) * 64;
    const int p0 = (d - (D - 64)) >> 1;
    auto rot_pair = [&](float& x, float& y, int pi) {
      x = __half2float(__float2half_rn(x));
      y = __half2float(__float2half_rn(y));
      const float c = __ldg(cs + pi), s = -__ldg(cs + 32 + pi);
      const float rx = x * c - y * s, ry = x * s + y * c;
      x = rx; y = ry;
    };
    rot_pair(v0, v1, p0 + 0);
    rot_pair(v2, v3, p0 + 1);
    rot_pair(v4, v5, p0 + 2);
    rot_pair(v6, v7, p0 + 3);
  }

  const size_t out_off = (group2_layout != 0 && num_q_heads == 16)
      ? ((static_cast<size_t>(h >> 3) * out_group_stride_tokens + (out_token_offset + tok)) * 8 + (h & 7)) * D + d
      : (static_cast<size_t>(out_token_offset + tok) * num_q_heads + h) * D + d;
  const half2 h0 = __floats2half2_rn(v0, v1);
  const half2 h1 = __floats2half2_rn(v2, v3);
  const half2 h2 = __floats2half2_rn(v4, v5);
  const half2 h3 = __floats2half2_rn(v6, v7);
  *reinterpret_cast<uint4*>(out_fp16 + out_off) = make_uint4(
      *reinterpret_cast<const uint32_t*>(&h0),
      *reinterpret_cast<const uint32_t*>(&h1),
      *reinterpret_cast<const uint32_t*>(&h2),
      *reinterpret_cast<const uint32_t*>(&h3));
}

constexpr int kDynSmemHmma16 = static_cast<int>(
    sizeof(half) * (32 * 520) + sizeof(float) * (8 * 16 * 20 + 16 * 16) +
    sizeof(half) * (16 * 40));
std::atomic<uint32_t> g_smem_mask_hmma0{0u};
std::atomic<uint32_t> g_smem_mask_hmma1{0u};
std::atomic<uint32_t> g_smem_mask_hmma_p2p{0u};

}  // namespace

namespace onecat::mla_detail {

void preload_mla_dcp_hmma_p2p_smem(int target_dev) {
  const uint32_t dev_bit =
      (target_dev >= 0 && target_dev < 32) ? (1u << target_dev) : 0u;
  mla_ensure_max_smem(mla_dcp_int8_hmma_kernel<true, false>, g_smem_mask_hmma1,
                      dev_bit, kDynSmemHmma16);
  mla_ensure_max_smem(mla_dcp_int8_hmma_kernel<false, true>,
                      g_smem_mask_hmma_p2p, dev_bit, kDynSmemHmma16);
}

OnecatStatus launch_mla_dcp_hmma_p2p_out(
    const OnecatMlaDcpInt8AttnDesc* desc, const __half* q_ag_fp16,
    const MlaP2pPeers4& peers, uint8_t* split_ws, size_t split_ws_bytes,
    int target_dev, cudaStream_t cu_stream) {
  const uint32_t dev_bit =
      (target_dev >= 0 && target_dev < 32) ? (1u << target_dev) : 0u;
  const int32_t base_ctas = desc->num_tokens * 4;
  int32_t num_splits = 1;
  if (base_ctas < 64 && split_ws != nullptr) {
    const int32_t desired = (base_ctas <= 8) ? 8 : ((base_ctas <= 32) ? 4 : 2);
    const size_t total_slots = static_cast<size_t>(base_ctas) * desired;
    const size_t lse_bytes =
        ((total_slots * 16u * sizeof(float) + 255u) & ~size_t(255u));
    if (lse_bytes + total_slots * 16u * 512u * sizeof(__half) <= split_ws_bytes) {
      num_splits = desired;
    }
  }
  if (num_splits > 1) {
    mla_ensure_max_smem(mla_dcp_int8_hmma_kernel<true, false>,
                        g_smem_mask_hmma1, dev_bit, kDynSmemHmma16);
    const size_t total_slots = static_cast<size_t>(base_ctas) * num_splits;
    const size_t lse_bytes =
        ((total_slots * 16u * sizeof(float) + 255u) & ~size_t(255u));
    auto* split_lse = reinterpret_cast<float*>(split_ws);
    auto* split_o = reinterpret_cast<__half*>(split_ws + lse_bytes);
    const dim3 grid(static_cast<unsigned int>(desc->num_tokens), 4u,
                    static_cast<unsigned int>(num_splits));
    const MlaP2pPeers4 empty_peers{};
    mla_dcp_int8_hmma_kernel<true, false>
        <<<grid, 256, kDynSmemHmma16, cu_stream>>>(
            q_ag_fp16, static_cast<const __half*>(desc->win_ring_fp16),
            static_cast<const __half*>(desc->kv_normed_fp16),
            static_cast<const int8_t*>(desc->comp_cache_i8),
            desc->comp_scales_fp32, desc->block_table, desc->token_to_seq,
            desc->query_start_loc, desc->state_slots, desc->positions,
            desc->topk_indices, nullptr, nullptr, split_o, split_lse,
            empty_peers, desc->peer_stride_bytes, desc->num_tokens,
            desc->token_offset, desc->max_blocks_per_seq, desc->block_size,
            desc->ratio, desc->window_size, desc->win_ring_len, desc->topk, 4,
            3, 2, desc->dcp_rank, desc->virtual_dummy_block,
            desc->phys_dummy_block, desc->softmax_scale, num_splits);
    OnecatStatus st = onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_attn_mla_dcp_int8_p2p(hmma_splitk)");
    if (st != ONECAT_OK) return st;
    mla_dcp_splitk_reduce_kernel<true>
        <<<dim3(static_cast<unsigned int>(base_ctas), 16u), 64, 0, cu_stream>>>(
            split_o, split_lse, nullptr, nullptr, peers,
            desc->peer_stride_bytes, desc->num_tokens, 4, desc->dcp_rank,
            num_splits);
    return onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_attn_mla_dcp_int8_p2p(hmma_reduce)");
  }
  mla_ensure_max_smem(mla_dcp_int8_hmma_kernel<false, true>,
                      g_smem_mask_hmma_p2p, dev_bit, kDynSmemHmma16);
  const dim3 grid(static_cast<unsigned int>(desc->num_tokens), 4u);
  mla_dcp_int8_hmma_kernel<false, true>
      <<<grid, 256, kDynSmemHmma16, cu_stream>>>(
          q_ag_fp16, static_cast<const __half*>(desc->win_ring_fp16),
          static_cast<const __half*>(desc->kv_normed_fp16),
          static_cast<const int8_t*>(desc->comp_cache_i8),
          desc->comp_scales_fp32, desc->block_table, desc->token_to_seq,
          desc->query_start_loc, desc->state_slots, desc->positions,
          desc->topk_indices, nullptr, nullptr, nullptr, nullptr, peers,
          desc->peer_stride_bytes, desc->num_tokens, desc->token_offset,
          desc->max_blocks_per_seq, desc->block_size, desc->ratio,
          desc->window_size, desc->win_ring_len, desc->topk, 4, 3, 2,
          desc->dcp_rank, desc->virtual_dummy_block, desc->phys_dummy_block,
          desc->softmax_scale, 1);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_attn_mla_dcp_int8_p2p(hmma_p2p)");
}

}  // namespace onecat::mla_detail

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

OnecatStatus onecat_kv_block_transfer_bytes(const OnecatKvBlockTransferDesc* desc,
                                            OnecatStream stream) {
  if (!desc) {
    onecat::detail::set_last_error("onecat_kv_block_transfer_bytes: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_blocks <= 0 || desc->bytes_per_block <= 0) return ONECAT_OK;
  if (!desc->cache_bytes || !desc->linear_bytes || !desc->phys_blocks) {
    onecat::detail::set_last_error("onecat_kv_block_transfer_bytes: null buffer pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_kv_block_transfer_bytes");
  }
  kv_block_transfer_bytes_kernel<<<static_cast<unsigned int>(desc->num_blocks), 256, 0,
                                   onecat::detail::unwrap_stream(stream)>>>(
      static_cast<uint8_t*>(desc->cache_bytes), static_cast<uint8_t*>(desc->linear_bytes),
      desc->phys_blocks, desc->num_blocks, desc->bytes_per_block,
      desc->is_scatter != 0 ? 1 : 0);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_kv_block_transfer_bytes");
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
  const uint32_t dev_bit = (target_dev >= 0 && target_dev < 32) ? (1u << target_dev) : 0u;
  if (num_splits == 1 && dcp_size == 4 && desc->num_tokens >= 16) {
    return launch_mla_dcp_fused64_local(desc, target_dev, dcp_size, dcp_mask,
                                        dcp_shift, cu_stream);
  }
  const MlaP2pPeers4 empty_peers{};
  if (num_splits > 1) {
    mla_ensure_max_smem(mla_dcp_int8_hmma_kernel<true, false>, g_smem_mask_hmma1, dev_bit, kDynSmemHmma16);
    const size_t total_slots = static_cast<size_t>(base_ctas) * num_splits;
    const size_t lse_bytes = ((total_slots * 16u * sizeof(float) + 255u) & ~size_t(255u));
    auto* ws = static_cast<uint8_t*>(desc->workspace);
    auto* split_lse = reinterpret_cast<float*>(ws);
    auto* split_o = reinterpret_cast<__half*>(ws + lse_bytes);
    const dim3 grid(static_cast<unsigned int>(desc->num_tokens),
                    static_cast<unsigned int>(dcp_size), static_cast<unsigned int>(num_splits));
    mla_dcp_int8_hmma_kernel<true, false><<<grid, 256, kDynSmemHmma16, cu_stream>>>(
        static_cast<const __half*>(desc->q_fp16), static_cast<const __half*>(desc->win_ring_fp16),
        static_cast<const __half*>(desc->kv_normed_fp16), static_cast<const int8_t*>(desc->comp_cache_i8),
        desc->comp_scales_fp32, desc->block_table, desc->token_to_seq, desc->query_start_loc,
        desc->state_slots, desc->positions, desc->topk_indices, desc->out_local_fp16,
        desc->lse_local_fp32, split_o, split_lse, empty_peers, desc->peer_stride_bytes,
        desc->num_tokens, desc->token_offset, desc->max_blocks_per_seq, desc->block_size,
        desc->ratio, desc->window_size, desc->win_ring_len, desc->topk, dcp_size, dcp_mask,
        dcp_shift, desc->dcp_rank, desc->virtual_dummy_block, desc->phys_dummy_block,
        desc->softmax_scale, num_splits);
    OnecatStatus st = onecat::detail::check_cuda(cudaGetLastError(), "onecat_attn_mla_dcp_int8(splitk)");
    if (st != ONECAT_OK) return st;
    mla_dcp_splitk_reduce_kernel<false><<<dim3(static_cast<unsigned int>(base_ctas), 16u), 64, 0, cu_stream>>>(
        split_o, split_lse, desc->out_local_fp16, desc->lse_local_fp32, empty_peers,
        desc->peer_stride_bytes, desc->num_tokens, dcp_size, desc->dcp_rank, num_splits);
    return onecat::detail::check_cuda(cudaGetLastError(), "onecat_attn_mla_dcp_int8(reduce)");
  }
  mla_ensure_max_smem(mla_dcp_int8_hmma_kernel<false, false>, g_smem_mask_hmma0, dev_bit, kDynSmemHmma16);
  const dim3 grid(static_cast<unsigned int>(desc->num_tokens), static_cast<unsigned int>(dcp_size));
  mla_dcp_int8_hmma_kernel<false, false><<<grid, 256, kDynSmemHmma16, cu_stream>>>(
      static_cast<const __half*>(desc->q_fp16), static_cast<const __half*>(desc->win_ring_fp16),
      static_cast<const __half*>(desc->kv_normed_fp16), static_cast<const int8_t*>(desc->comp_cache_i8),
      desc->comp_scales_fp32, desc->block_table, desc->token_to_seq, desc->query_start_loc,
      desc->state_slots, desc->positions, desc->topk_indices, desc->out_local_fp16,
      desc->lse_local_fp32, nullptr, nullptr, empty_peers, desc->peer_stride_bytes,
      desc->num_tokens, desc->token_offset, desc->max_blocks_per_seq, desc->block_size,
      desc->ratio, desc->window_size, desc->win_ring_len, desc->topk, dcp_size, dcp_mask,
      dcp_shift, desc->dcp_rank, desc->virtual_dummy_block, desc->phys_dummy_block,
      desc->softmax_scale, 1);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_attn_mla_dcp_int8");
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
  mla_dcp_combine_invrope_kernel<<<grid, 64, 0, onecat::detail::unwrap_stream(stream)>>>(
      desc->out_partials_fp16, desc->lse_partials_fp32, desc->attn_sink_fp32,
      desc->cos_sin_cache, desc->positions, static_cast<__half*>(desc->out_fp16),
      desc->peer_stride_bytes, desc->num_tokens, desc->num_q_heads, desc->num_shards,
      desc->max_position, desc->group2_layout, grp_stride, desc->out_token_offset);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_attn_mla_dcp_combine_invrope");
}

}  // extern "C"
