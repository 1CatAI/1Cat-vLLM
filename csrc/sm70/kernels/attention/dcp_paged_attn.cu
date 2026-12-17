// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Attention: Decode Context Parallelism (DCP) Sharded Local
// Paged & QSA-Sparse Attention + Exact FP32 LSE Output on SM70 (Tesla V100).
//   - Virtual block_table GPU filter: owns blocks where (vb & dcp_mask) == dcp_rank
//   - Volta HMMA884 Tensor-Core GQA-Packed D=256 Prefill & Verify-SplitK kernel
//     (BM=64, BN=32, owned-block compaction -> 100% Tensor Core util, 0.5x KV HBM!)
//   - 128-Split Cooperative 8-Warp GQA Decode / QSA-Sparse kernel with block-level
//     parallel exp2 softmax (1x rescale per 16 tokens, saturating all 80 V100 SMs!)
//   - Supports Dense Paged + QSA Sparse (`topk_pages`), FP16 / FP8_E4M3 / INT8 KV
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0B.

#include "dcp_hmma_common.cuh"

#include <atomic>

namespace {

using onecat::dcp_detail::DcpHmmaD256Smem;
using onecat::dcp_detail::DcpRegVec;
using onecat::dcp_detail::dcp_filter_block;
using onecat::dcp_detail::dcp_load_kv_tile_32x256_256t;
using onecat::dcp_detail::dcp_pow2_shift;
using onecat::dcp_detail::dcp_splitk_reduce_kernel;
using onecat::dcp_detail::kDcpLn2;
using onecat::dcp_detail::kDcpLog2E;
using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;

// Cooperatively loads a [valid_len, kHeadDim] KV block from HBM2 into SMEM as FP16.
template <int kHeadDim, OnecatKvCodec kCodec>
__device__ __forceinline__ void load_kv_block_smem(
    __half* __restrict__ s_k, __half* __restrict__ s_v,
    float* __restrict__ s_ks, float* __restrict__ s_vs,
    const void* __restrict__ k_cache, const void* __restrict__ v_cache,
    const float* __restrict__ k_scales, const float* __restrict__ v_scales,
    int32_t phys_blk, int32_t valid_len, int32_t block_size,
    int32_t num_kv_heads, int32_t kvh, int32_t tid) {
  constexpr int kThreads = 256;
  constexpr int kVecD = kHeadDim / 8;
  const int32_t total_vecs = valid_len * kVecD;
  if constexpr (kCodec == ONECAT_KV_FP16) {
    const __half* kc = static_cast<const __half*>(k_cache);
    const __half* vc = static_cast<const __half*>(v_cache);
    for (int32_t idx = tid; idx < total_vecs; idx += kThreads) {
      const int32_t t = idx / kVecD;
      const int32_t d8 = idx - t * kVecD;
      const int64_t slot_h =
          (static_cast<int64_t>(phys_blk) * block_size + t) * num_kv_heads + kvh;
      const int64_t base = slot_h * kHeadDim + d8 * 8;
      *reinterpret_cast<uint4*>(s_k + t * kHeadDim + d8 * 8) =
          __ldg(reinterpret_cast<const uint4*>(kc + base));
      *reinterpret_cast<uint4*>(s_v + t * kHeadDim + d8 * 8) =
          __ldg(reinterpret_cast<const uint4*>(vc + base));
    }
    if (tid < valid_len) {
      s_ks[tid] = 1.0f;
      s_vs[tid] = 1.0f;
    }
  } else {
    constexpr int kVec16 = kHeadDim / 16;
    constexpr float kScaleMul =
        (kCodec == ONECAT_KV_FP8_E4M3) ? 256.0f : 1.0f;
    const int32_t total_v16 = valid_len * kVec16;
    if (tid < valid_len) {
      const int64_t slot_h =
          (static_cast<int64_t>(phys_blk) * block_size + tid) * num_kv_heads + kvh;
      s_ks[tid] = ((k_scales != nullptr) ? __ldg(k_scales + slot_h) : 1.0f) * kScaleMul;
      s_vs[tid] = ((v_scales != nullptr) ? __ldg(v_scales + slot_h) : 1.0f) * kScaleMul;
    }
    const uint8_t* kc_u8 = static_cast<const uint8_t*>(k_cache);
    const uint8_t* vc_u8 = static_cast<const uint8_t*>(v_cache);
    for (int32_t idx = tid; idx < total_v16; idx += kThreads) {
      const int32_t t = idx / kVec16;
      const int32_t d16 = idx - t * kVec16;
      const int64_t slot_h =
          (static_cast<int64_t>(phys_blk) * block_size + t) * num_kv_heads + kvh;
      __half* dk = s_k + t * kHeadDim + d16 * 16;
      __half* dv = s_v + t * kHeadDim + d16 * 16;
      if constexpr (kCodec == ONECAT_KV_TQ4_NC) {
        const int64_t base4 = slot_h * (kHeadDim / 2) + d16 * 8;
        const uint2 rk4 = __ldg(reinterpret_cast<const uint2*>(kc_u8 + base4));
        const uint2 rv4 = __ldg(reinterpret_cast<const uint2*>(vc_u8 + base4));
        uint2 lo, hi;
        onecat::tq4::decode8_h8_unit_half2(rk4.x, lo, hi);
        *reinterpret_cast<uint4*>(dk) = make_uint4(lo.x, lo.y, hi.x, hi.y);
        onecat::tq4::decode8_h8_unit_half2(rk4.y, lo, hi);
        *reinterpret_cast<uint4*>(dk + 8) = make_uint4(lo.x, lo.y, hi.x, hi.y);
        onecat::tq4::decode8_h8_unit_half2(rv4.x, lo, hi);
        *reinterpret_cast<uint4*>(dv) = make_uint4(lo.x, lo.y, hi.x, hi.y);
        onecat::tq4::decode8_h8_unit_half2(rv4.y, lo, hi);
        *reinterpret_cast<uint4*>(dv + 8) = make_uint4(lo.x, lo.y, hi.x, hi.y);
      } else {
        const int64_t base = slot_h * kHeadDim + d16 * 16;
        const uint4 rk = __ldg(reinterpret_cast<const uint4*>(kc_u8 + base));
        const uint4 rv = __ldg(reinterpret_cast<const uint4*>(vc_u8 + base));
        if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
        *reinterpret_cast<uint4*>(dk) = make_uint4(
            int8x2_to_half2_exact(rk.x, 0x4140u),
            int8x2_to_half2_exact(rk.x, 0x4342u),
            int8x2_to_half2_exact(rk.y, 0x4140u),
            int8x2_to_half2_exact(rk.y, 0x4342u));
        *reinterpret_cast<uint4*>(dk + 8) = make_uint4(
            int8x2_to_half2_exact(rk.z, 0x4140u),
            int8x2_to_half2_exact(rk.z, 0x4342u),
            int8x2_to_half2_exact(rk.w, 0x4140u),
            int8x2_to_half2_exact(rk.w, 0x4342u));
        *reinterpret_cast<uint4*>(dv) = make_uint4(
            int8x2_to_half2_exact(rv.x, 0x4140u),
            int8x2_to_half2_exact(rv.x, 0x4342u),
            int8x2_to_half2_exact(rv.y, 0x4140u),
            int8x2_to_half2_exact(rv.y, 0x4342u));
        *reinterpret_cast<uint4*>(dv + 8) = make_uint4(
            int8x2_to_half2_exact(rv.z, 0x4140u),
            int8x2_to_half2_exact(rv.z, 0x4342u),
            int8x2_to_half2_exact(rv.w, 0x4140u),
            int8x2_to_half2_exact(rv.w, 0x4342u));
      } else {
        *reinterpret_cast<uint4*>(dk) = make_uint4(
            e4m3x2_to_half2_div256(rk.x, 0x4140u),
            e4m3x2_to_half2_div256(rk.x, 0x4342u),
            e4m3x2_to_half2_div256(rk.y, 0x4140u),
            e4m3x2_to_half2_div256(rk.y, 0x4342u));
        *reinterpret_cast<uint4*>(dk + 8) = make_uint4(
            e4m3x2_to_half2_div256(rk.z, 0x4140u),
            e4m3x2_to_half2_div256(rk.z, 0x4342u),
            e4m3x2_to_half2_div256(rk.w, 0x4140u),
            e4m3x2_to_half2_div256(rk.w, 0x4342u));
        *reinterpret_cast<uint4*>(dv) = make_uint4(
            e4m3x2_to_half2_div256(rv.x, 0x4140u),
            e4m3x2_to_half2_div256(rv.x, 0x4342u),
            e4m3x2_to_half2_div256(rv.y, 0x4140u),
            e4m3x2_to_half2_div256(rv.y, 0x4342u));
        *reinterpret_cast<uint4*>(dv + 8) = make_uint4(
            e4m3x2_to_half2_div256(rv.z, 0x4140u),
            e4m3x2_to_half2_div256(rv.z, 0x4342u),
            e4m3x2_to_half2_div256(rv.w, 0x4140u),
            e4m3x2_to_half2_div256(rv.w, 0x4342u));
        }
      }
    }
  }
}

// ============================================================================
// 1. SOTA Volta HMMA884 GQA-Packed D=256 DCP Prefill & Verify-SplitK Kernel
//    BM=64 (8 warps x 8 Q rows), BN=32 (2 compacted owned KV blocks), 256t.
//    - Prefill (kSplitK=false): packs (64 / gqa_ratio) tokens x gqa_ratio Q
//      heads per CTA (8 tokens x 8 Q heads on Qwen4/Qwen3.5 TP4 -> 0.5x KV!).
//    - Verify (kSplitK=true): packs ALL verify tokens (<= 8) x ALL 8 Q heads
//      of one sequence into ONE CTA + Split-K across all 80 V100 SMs!
//    - Compacts owned KV blocks into dense 32-token HMMA tiles (100% TC util).
//    - regs <= 128, lmem == 0B, SMEM = 54.0 KiB (<= 64 KiB opt-in on SM70).
// ============================================================================

template <OnecatKvCodec kCodec, bool kSplitK>
__global__ __launch_bounds__(256, 1) void dcp_hmma_d256_kernel(
    const __half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc,
    uint8_t* __restrict__ out_local, uint8_t* __restrict__ lse_local,
    float* __restrict__ split_o, float* __restrict__ split_lse,
    int64_t out_stride_bytes, int64_t lse_stride_bytes, int32_t num_tokens,
    int32_t max_blocks_per_seq, int32_t dcp_size, int32_t dcp_mask,
    int32_t dcp_shift, int32_t dcp_rank, int32_t v_dummy, int32_t p_dummy,
    int32_t local_q_heads, int32_t num_kv_heads, int32_t block_size,
    int32_t num_splits, int32_t num_q_tiles, float softmax_scale,
    bool is_causal) {
  extern __shared__ __align__(16) char raw_smem[];
  auto& sm = *reinterpret_cast<DcpHmmaD256Smem*>(raw_smem);

  constexpr int32_t kBM = 64;
  constexpr int32_t kBN = 32;
  constexpr int32_t kThreads = 256;

  const int32_t kv_head = static_cast<int32_t>(blockIdx.y);
  const int32_t q_per_kv_local = local_q_heads / num_kv_heads;
  const int32_t gqa_ratio = dcp_size * q_per_kv_local;
  const int32_t toks_per_tile = kBM / gqa_ratio;

  const int32_t lin_x = static_cast<int32_t>(blockIdx.x);
  const int32_t seq = kSplitK ? lin_x : (lin_x / num_q_tiles);
  const int32_t q_tile_idx = kSplitK ? 0 : (lin_x - seq * num_q_tiles);
  const int32_t split_id = kSplitK ? static_cast<int32_t>(blockIdx.z) : 0;
  const int32_t tok_tile_base =
      kSplitK ? 0 : (((num_q_tiles - 1) - q_tile_idx) * toks_per_tile);

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;  // 0..7
  const int32_t lane = tid & 31;

  const int32_t q_start = __ldg(query_start_loc + seq);
  const int32_t q_len = __ldg(query_start_loc + seq + 1) - q_start;
  if (tok_tile_base >= q_len) return;

  const int32_t kv_len = __ldg(seq_lens + seq);
  const int32_t tok_tile_end = min(q_len, tok_tile_base + toks_per_tile);
  const int32_t prefix_len = kv_len - q_len;
  const int32_t q_pos_max = prefix_len + (tok_tile_end - 1);
  const int32_t tile_kv_hi = is_causal ? min(kv_len, q_pos_max + 1) : kv_len;

  // Dynamic per-sequence Split-K inside CUDA Graphs: at short contexts (e.g.
  // <= 256 tokens while graph_max_kv_len=32768), eff_splits=1 writes directly
  // to out_local/lse_local and emits a +INF sentinel at sp=0 so reduce exits
  // immediately (zero split_o HBM traffic!).
  const int32_t total_pages =
      (tile_kv_hi > 0) ? ((tile_kv_hi + block_size - 1) / block_size) : 0;
  const int32_t eff_splits =
      kSplitK ? max(1, min(num_splits, (total_pages + 15) >> 4)) : 1;
  if (kSplitK && split_id >= eff_splits) {
    return;
  }

  // Stage flat Q row index into dead s_kv (512B) so Q load needs zero divides.
  int64_t* s_q_row_tmp = reinterpret_cast<int64_t*>(&sm.s_kv[0][0]);
  if (tid < kBM) {
    const int32_t qi_local = tid / gqa_ratio;
    const int32_t qh_in_g = tid - qi_local * gqa_ratio;
    const int32_t tok_idx = tok_tile_base + qi_local;
    if (qi_local < toks_per_tile && tok_idx < q_len) {
      const int32_t sub_r = qh_in_g / q_per_kv_local;
      const int32_t lqh = kv_head * q_per_kv_local + (qh_in_g - sub_r * q_per_kv_local);
      s_q_row_tmp[tid] =
          (static_cast<int64_t>(sub_r) * num_tokens + (q_start + tok_idx)) * local_q_heads + lqh;
      sm.s_q_lo[tid] = 0;
      sm.s_q_hi[tid] = is_causal ? min(kv_len, prefix_len + tok_idx + 1) : kv_len;
    } else {
      s_q_row_tmp[tid] = -1;
      sm.s_q_lo[tid] = 0;
      sm.s_q_hi[tid] = 0;
    }
  }
  __syncthreads();

  // Cooperatively stage Q[64, 256] into XOR-swizzled sm.s_q.
#pragma unroll 1
  for (int32_t g = tid; g < kBM * 32; g += kThreads) {
    const int32_t r = g >> 5;
    const int32_t c8 = g & 31;
    const int64_t qr = s_q_row_tmp[r];
    uint2 u_lo = make_uint2(0u, 0u);
    uint2 u_hi = make_uint2(0u, 0u);
    if (qr >= 0) {
      const uint4 raw = __ldg(reinterpret_cast<const uint4*>(q + (qr << 8) + (c8 << 3)));
      u_lo = make_uint2(raw.x, raw.y);
      u_hi = make_uint2(raw.z, raw.w);
    }
    *reinterpret_cast<uint2*>(&sm.s_q[r][swizzle_c4(r, (c8 << 1) + 0) << 2]) = u_lo;
    *reinterpret_cast<uint2*>(&sm.s_q[r][swizzle_c4(r, (c8 << 1) + 1) << 2]) = u_hi;
  }

  const int32_t pages_per_split =
      kSplitK ? ((total_pages + eff_splits - 1) / eff_splits) : total_pages;
  const int32_t lp_beg = kSplitK ? (split_id * pages_per_split) : 0;
  const int32_t lp_end = kSplitK ? min(total_pages, lp_beg + pages_per_split) : total_pages;
  if (tid == 0) {
    sm.s_lp_cursor = lp_beg;
  }
  __syncthreads();

  const int32_t quad = (lane >> 2) & 3;
  const int32_t in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int32_t q_row_smem = warp * 8 + in_quad;
  const int32_t k_row0 = quad * 8 + in_quad;
  const int32_t r_e = warp * 8 + ((lane & 16) >> 2) + (lane & 1);
  const int32_t c0 = quad * 8 + (lane & 2);
  const int32_t v_k_sub = lane & 3;
  const int32_t pv_base_c4 = quad * 2 + ((lane & 16) >> 4);
  const int32_t qm = swizzle_c4(q_row_smem, 0);
  const int32_t km0 = swizzle_c4(k_row0, 0);
  const float scale_log2 = softmax_scale * kDcpLog2E;

  FlashOAccum<256> o_acc;
  o_acc.zero();
  float m_e = -FLT_MAX;
  float l_e = 0.0f;
  float m_o = -FLT_MAX;
  float l_o = 0.0f;

  const int32_t* seq_blocks =
      block_table + static_cast<int64_t>(seq) * max_blocks_per_seq;
  const int32_t blocks_per_tile = (block_size == 16) ? 2 : 1;

  while (true) {
    // 1. Compact up to 2 owned KV blocks (32 owned KV tokens) into one dense HMMA tile.
    if (tid == 0) {
      int32_t found = 0;
      int32_t lp = sm.s_lp_cursor;
      while (lp < lp_end && found < blocks_per_tile) {
        const int32_t vb = (lp < max_blocks_per_seq) ? __ldg(seq_blocks + lp) : -1;
        const int32_t pb = dcp_filter_block(vb, dcp_mask, dcp_shift, dcp_rank, v_dummy, p_dummy);
        if (pb >= 0) {
          sm.s_blk_lp[found] = lp;
          sm.s_blk_pb[found] = pb;
          ++found;
        }
        ++lp;
      }
      if (found < 2) sm.s_blk_pb[1] = -1;
      if (found < 1) sm.s_blk_pb[0] = -1;
      sm.s_lp_cursor = lp;
    }
    __syncthreads();
    if (sm.s_blk_pb[0] < 0) break;

    if (tid < kBN) {
      const int32_t bi = (block_size == 16) ? (tid >> 4) : 0;
      const int32_t boff = (block_size == 16) ? (tid & 15) : tid;
      const int32_t pb = (boff < block_size) ? sm.s_blk_pb[bi] : -1;
      uint8_t valid = 0u;
      int32_t kv_pos = -1;
      int64_t sh = 0;
      float ks = scale_log2;
      float vs = 1.0f;
      if (pb >= 0) {
        kv_pos = sm.s_blk_lp[bi] * block_size + boff;
        if (kv_pos < tile_kv_hi) {
          valid = 1u;
          sh = (static_cast<int64_t>(pb) * block_size + boff) * num_kv_heads + kv_head;
          if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
            ks = __ldg(k_scales + sh) * scale_log2;
            vs = __ldg(v_scales + sh) * 128.0f;
          } else if constexpr (kCodec == ONECAT_KV_FP8_E4M3) {
            ks = __ldg(k_scales + sh) * (256.0f * scale_log2);
            vs = __ldg(v_scales + sh) * 256.0f;
          } else if constexpr (kCodec == ONECAT_KV_TQ4_NC) {
            ks = __ldg(k_scales + sh) * scale_log2;
            vs = __ldg(v_scales + sh);
          }
        }
      }
      sm.s_valid[tid] = valid;
      sm.s_kv_pos[tid] = kv_pos;
      sm.s_slot_head[tid] = sh;
      sm.s_ks[tid] = ks;
      sm.s_vs[tid] = vs;
    }
    __syncthreads();

    // 2. Stage K[32, 256] into swizzled sm.s_kv.
    dcp_load_kv_tile_32x256_256t<kCodec>(&sm.s_kv[0][0], k_cache, sm.s_slot_head,
                                         sm.s_valid, tid);
    __syncthreads();

    // 3. QK^T via Volta HMMA884: S[64, 32] = Q[64, 256] @ K[32, 256]^T.
    MmaTile8x32 s_lo;
    s_lo.zero();
    const __half* q_ptr = &sm.s_q[q_row_smem][0];
    const __half* k0_ptr = &sm.s_kv[k_row0][0];
#pragma unroll 1
    for (int32_t dc4 = 0; dc4 < 64; ++dc4) {
      const uint2 qa = *reinterpret_cast<const uint2*>(q_ptr + ((dc4 ^ qm) << 2));
      const uint2 kb0 = *reinterpret_cast<const uint2*>(k0_ptr + ((dc4 ^ km0) << 2));
      s_lo.mma_rc(qa.x, qa.y, kb0.x, kb0.y);
    }

    // 4. Online Softmax over the 32 compacted owned KV columns into sm.s_p[64][36].
    auto softmax_row = [&](int32_t row, float a0, float a1, float a4, float a5,
                           float& m_cur, float& l_cur) -> float {
      const int32_t lo = sm.s_q_lo[row];
      const int32_t hi = sm.s_q_hi[row];
      const int32_t kv0 = sm.s_kv_pos[c0 + 0];
      const int32_t kv1 = sm.s_kv_pos[c0 + 1];
      const int32_t kv4 = sm.s_kv_pos[c0 + 4];
      const int32_t kv5 = sm.s_kv_pos[c0 + 5];
      const bool ok0 = (sm.s_valid[c0 + 0] != 0u) && (kv0 >= lo) && (kv0 < hi);
      const bool ok1 = (sm.s_valid[c0 + 1] != 0u) && (kv1 >= lo) && (kv1 < hi);
      const bool ok4 = (sm.s_valid[c0 + 4] != 0u) && (kv4 >= lo) && (kv4 < hi);
      const bool ok5 = (sm.s_valid[c0 + 5] != 0u) && (kv5 >= lo) && (kv5 < hi);

      const float s0 = ok0 ? (a0 * ((kCodec == ONECAT_KV_FP16) ? scale_log2 : sm.s_ks[c0 + 0])) : -FLT_MAX;
      const float s1 = ok1 ? (a1 * ((kCodec == ONECAT_KV_FP16) ? scale_log2 : sm.s_ks[c0 + 1])) : -FLT_MAX;
      const float s4 = ok4 ? (a4 * ((kCodec == ONECAT_KV_FP16) ? scale_log2 : sm.s_ks[c0 + 4])) : -FLT_MAX;
      const float s5 = ok5 ? (a5 * ((kCodec == ONECAT_KV_FP16) ? scale_log2 : sm.s_ks[c0 + 5])) : -FLT_MAX;

      const float tile_max = row_reduce_max_8(fmaxf(fmaxf(s0, s1), fmaxf(s4, s5)));
      const bool has = (tile_max > -1e30f);
      const float m_new = has ? fmaxf(m_cur, tile_max) : m_cur;
      const float alpha = has ? ((l_cur > 0.0f) ? fast_exp2(m_cur - m_new) : 0.0f) : 1.0f;

      const float p0 = (has && ok0) ? fast_exp2(s0 - m_new) : 0.0f;
      const float p1 = (has && ok1) ? fast_exp2(s1 - m_new) : 0.0f;
      const float p4 = (has && ok4) ? fast_exp2(s4 - m_new) : 0.0f;
      const float p5 = (has && ok5) ? fast_exp2(s5 - m_new) : 0.0f;
      const float tile_l = row_reduce_sum_8((p0 + p1) + (p4 + p5));
      if (has) {
        l_cur = fmaf(l_cur, alpha, tile_l);
        m_cur = m_new;
      }
      if constexpr (kCodec == ONECAT_KV_FP16) {
        *reinterpret_cast<half2*>(&sm.s_p[row][c0 + 0]) = __floats2half2_rn(p0, p1);
        *reinterpret_cast<half2*>(&sm.s_p[row][c0 + 4]) = __floats2half2_rn(p4, p5);
      } else {
        *reinterpret_cast<half2*>(&sm.s_p[row][c0 + 0]) =
            __floats2half2_rn(p0 * sm.s_vs[c0 + 0], p1 * sm.s_vs[c0 + 1]);
        *reinterpret_cast<half2*>(&sm.s_p[row][c0 + 4]) =
            __floats2half2_rn(p4 * sm.s_vs[c0 + 4], p5 * sm.s_vs[c0 + 5]);
      }
      return alpha;
    };

    const float alpha_e = softmax_row(r_e, s_lo.v0, s_lo.v1, s_lo.v4, s_lo.v5, m_e, l_e);
    const float alpha_o = softmax_row(r_e + 2, s_lo.v2, s_lo.v3, s_lo.v6, s_lo.v7, m_o, l_o);
    o_acc.scale_rows(alpha_e, alpha_o);
    __syncthreads();

    // 5. Stage V[32, 256] into swizzled sm.s_kv.
    dcp_load_kv_tile_32x256_256t<kCodec>(&sm.s_kv[0][0], v_cache, sm.s_slot_head,
                                         sm.s_valid, tid);
    __syncthreads();

    // 6. Full-D PV via Volta HMMA884: O[64, 256] += P[64, 32] @ V[32, 256].
    //    Unroll 1 + 2-tile streaming keeps regs strictly <= 128 (0B lmem)!
    const __half* p_row = &sm.s_p[q_row_smem][0];
#pragma unroll 1
    for (int32_t kt = 0; kt < kBN; kt += 4) {
      const uint2 pa = *reinterpret_cast<const uint2*>(p_row + kt);
      const int32_t v_row = kt + v_k_sub;
      const __half* v_ptr = &sm.s_kv[v_row][0];
      const int32_t vm = swizzle_c4(v_row, 0);
      const uint2 vb0 = *reinterpret_cast<const uint2*>(v_ptr + (((0 + pv_base_c4) ^ vm) << 2));
      const uint2 vb1 = *reinterpret_cast<const uint2*>(v_ptr + (((8 + pv_base_c4) ^ vm) << 2));
      o_acc.t0.mma_rr(pa.x, pa.y, vb0.x, vb0.y);
      o_acc.t1.mma_rr(pa.x, pa.y, vb1.x, vb1.y);
      const uint2 vb2 = *reinterpret_cast<const uint2*>(v_ptr + (((16 + pv_base_c4) ^ vm) << 2));
      const uint2 vb3 = *reinterpret_cast<const uint2*>(v_ptr + (((24 + pv_base_c4) ^ vm) << 2));
      o_acc.t2.mma_rr(pa.x, pa.y, vb2.x, vb2.y);
      o_acc.t3.mma_rr(pa.x, pa.y, vb3.x, vb3.y);
      const uint2 vb4 = *reinterpret_cast<const uint2*>(v_ptr + (((32 + pv_base_c4) ^ vm) << 2));
      const uint2 vb5 = *reinterpret_cast<const uint2*>(v_ptr + (((40 + pv_base_c4) ^ vm) << 2));
      o_acc.t4.mma_rr(pa.x, pa.y, vb4.x, vb4.y);
      o_acc.t5.mma_rr(pa.x, pa.y, vb5.x, vb5.y);
      const uint2 vb6 = *reinterpret_cast<const uint2*>(v_ptr + (((48 + pv_base_c4) ^ vm) << 2));
      const uint2 vb7 = *reinterpret_cast<const uint2*>(v_ptr + (((56 + pv_base_c4) ^ vm) << 2));
      o_acc.t6.mma_rr(pa.x, pa.y, vb6.x, vb6.y);
      o_acc.t7.mma_rr(pa.x, pa.y, vb7.x, vb7.y);
    }
    __syncthreads();
  }

  // 7. Epilogue: natural-log LSE (`(m_log2 + log2(l)) * ln(2)`) + strided output or Split-K store.
  constexpr float kVDiv = (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) ? 128.0f : 1.0f;
  const float inv_l_e = (l_e > 0.0f) ? (1.0f / (l_e * kVDiv)) : 0.0f;
  const float inv_l_o = (l_o > 0.0f) ? (1.0f / (l_o * kVDiv)) : 0.0f;
  const float lse_e = (l_e > 0.0f) ? ((m_e + __log2f(l_e)) * kDcpLn2) : -INFINITY;
  const float lse_o = (l_o > 0.0f) ? ((m_o + __log2f(l_o)) * kDcpLn2) : -INFINITY;

  // Recompute row metadata into dead sm.s_kv to avoid holding it in registers across the loop.
  int32_t* s_sub_r = reinterpret_cast<int32_t*>(&sm.s_kv[0][0]);
  int64_t* s_row_in_sub = reinterpret_cast<int64_t*>(&sm.s_kv[2][0]);
  if (tid < kBM) {
    const int32_t qi_local = tid / gqa_ratio;
    const int32_t qh_in_g = tid - qi_local * gqa_ratio;
    const int32_t tok_idx = tok_tile_base + qi_local;
    if (qi_local < toks_per_tile && tok_idx < q_len) {
      const int32_t sub_r = qh_in_g / q_per_kv_local;
      const int32_t lqh = kv_head * q_per_kv_local + (qh_in_g - sub_r * q_per_kv_local);
      s_sub_r[tid] = sub_r;
      s_row_in_sub[tid] = static_cast<int64_t>(q_start + tok_idx) * local_q_heads + lqh;
    } else {
      s_sub_r[tid] = -1;
      s_row_in_sub[tid] = -1;
    }
  }
  __syncthreads();

  if constexpr (kSplitK) {
    if (eff_splits == 1) {
      o_acc.store_half_smem(&sm.s_q[0][0], r_e, r_e + 2, c0, inv_l_e, inv_l_o);
      const int64_t total_heads = static_cast<int64_t>(dcp_size) * local_q_heads;
      if ((lane & 14) == 0) {
        if (s_sub_r[r_e] >= 0) {
          const int64_t rsub = s_row_in_sub[r_e];
          reinterpret_cast<float*>(lse_local + s_sub_r[r_e] * lse_stride_bytes)[rsub] = lse_e;
          const int64_t tok = rsub / local_q_heads;
          const int64_t lqh = rsub - tok * local_q_heads;
          const int64_t g_qh = static_cast<int64_t>(s_sub_r[r_e]) * local_q_heads + lqh;
          split_lse[(tok * total_heads + g_qh) * num_splits] = INFINITY;
        }
        if (s_sub_r[r_e + 2] >= 0) {
          const int64_t rsub = s_row_in_sub[r_e + 2];
          reinterpret_cast<float*>(lse_local + s_sub_r[r_e + 2] * lse_stride_bytes)[rsub] = lse_o;
          const int64_t tok = rsub / local_q_heads;
          const int64_t lqh = rsub - tok * local_q_heads;
          const int64_t g_qh = static_cast<int64_t>(s_sub_r[r_e + 2]) * local_q_heads + lqh;
          split_lse[(tok * total_heads + g_qh) * num_splits] = INFINITY;
        }
      }
      __syncthreads();
#pragma unroll 1
      for (int32_t g = tid; g < kBM * 32; g += kThreads) {
        const int32_t r = g >> 5;
        const int32_t c8 = g & 31;
        const int32_t sr = s_sub_r[r];
        if (sr >= 0) {
          __half* dst = reinterpret_cast<__half*>(out_local + sr * out_stride_bytes) +
                        (s_row_in_sub[r] << 8) + (c8 << 3);
          *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(&sm.s_q[r][c8 << 3]);
        }
      }
      return;
    }
    const int64_t total_heads = static_cast<int64_t>(dcp_size) * local_q_heads;
    const bool act_e = (s_sub_r[r_e] >= 0);
    const bool act_o = (s_sub_r[r_e + 2] >= 0);
    int64_t sp_e = 0, sp_o = 0;
    if (act_e) {
      const int64_t rsub = s_row_in_sub[r_e];
      const int64_t tok = rsub / local_q_heads;
      const int64_t lqh = rsub - tok * local_q_heads;
      const int64_t g_qh = static_cast<int64_t>(s_sub_r[r_e]) * local_q_heads + lqh;
      sp_e = (tok * total_heads + g_qh) * num_splits + split_id;
    }
    if (act_o) {
      const int64_t rsub = s_row_in_sub[r_e + 2];
      const int64_t tok = rsub / local_q_heads;
      const int64_t lqh = rsub - tok * local_q_heads;
      const int64_t g_qh = static_cast<int64_t>(s_sub_r[r_e + 2]) * local_q_heads + lqh;
      sp_o = (tok * total_heads + g_qh) * num_splits + split_id;
    }
    o_acc.store_fp32_global(
        act_e ? (split_o + (sp_e << 8)) : nullptr,
        act_o ? (split_o + (sp_o << 8)) : nullptr,
        act_e, act_o, c0, inv_l_e, inv_l_o);
    if ((lane & 14) == 0) {
      if (act_e) {
        split_lse[sp_e] = lse_e;
        if (split_id == 0 && eff_splits < num_splits) {
          split_lse[sp_e + eff_splits] = INFINITY;
        }
      }
      if (act_o) {
        split_lse[sp_o] = lse_o;
        if (split_id == 0 && eff_splits < num_splits) {
          split_lse[sp_o + eff_splits] = INFINITY;
        }
      }
    }
  } else {
    o_acc.store_half_smem(&sm.s_q[0][0], r_e, r_e + 2, c0, inv_l_e, inv_l_o);
    if ((lane & 14) == 0) {
      if (s_sub_r[r_e] >= 0) {
        float* lp = reinterpret_cast<float*>(lse_local + s_sub_r[r_e] * lse_stride_bytes) +
                    s_row_in_sub[r_e];
        lp[0] = lse_e;
      }
      if (s_sub_r[r_e + 2] >= 0) {
        float* lp = reinterpret_cast<float*>(lse_local + s_sub_r[r_e + 2] * lse_stride_bytes) +
                    s_row_in_sub[r_e + 2];
        lp[0] = lse_o;
      }
    }
    __syncthreads();
#pragma unroll 1
    for (int32_t g = tid; g < kBM * 32; g += kThreads) {
      const int32_t r = g >> 5;
      const int32_t c8 = g & 31;
      const int32_t sr = s_sub_r[r];
      if (sr >= 0) {
        __half* dst = reinterpret_cast<__half*>(out_local + sr * out_stride_bytes) +
                      (s_row_in_sub[r] << 8) + (c8 << 3);
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(&sm.s_q[r][c8 << 3]);
      }
    }
  }
}

// ============================================================================
// 2. 128-Split Cooperative 8-Warp GQA Decode / QSA-Sparse Kernel
//    Block-level parallel exp2 softmax (1x rescale per 16 tokens, 8x KV reuse).
//    Grid: (num_tokens, num_kv_heads * q_tiles, num_splits)
// ============================================================================

template <int kHeadDim, OnecatKvCodec kCodec, bool kSparse>
__global__ __launch_bounds__(256, 2) void dcp_decode_splitk_kernel(
    const __half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ topk_pages, const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ query_positions,
    uint8_t* __restrict__ out_local, uint8_t* __restrict__ lse_local,
    float* __restrict__ split_o, float* __restrict__ split_lse,
    int64_t out_stride_bytes, int64_t lse_stride_bytes, int32_t num_seqs,
    int32_t num_tokens, int32_t max_blocks_per_seq, int32_t topk_num_pages,
    int32_t dcp_size, int32_t dcp_mask, int32_t dcp_shift, int32_t dcp_rank,
    int32_t v_dummy, int32_t p_dummy, int32_t local_q_heads,
    int32_t num_kv_heads, int32_t q_tiles, int32_t block_size,
    int32_t num_splits, float softmax_scale, bool is_causal) {
  constexpr int kElems = kHeadDim / 32;
  __shared__ __align__(16) __half s_k[16 * kHeadDim];
  __shared__ __align__(16) __half s_v[16 * kHeadDim];
  __shared__ float s_ks[16];
  __shared__ float s_vs[16];
  __shared__ float s_scores[8][16];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t kvh = static_cast<int32_t>(blockIdx.y) / q_tiles;
  const int32_t q_tile = static_cast<int32_t>(blockIdx.y) - kvh * q_tiles;
  const int32_t split_id = static_cast<int32_t>(blockIdx.z);
  if (tok >= num_tokens) return;

  const int32_t seq = find_seq_for_token(tok, query_start_loc, num_seqs);
  const int32_t q_start = __ldg(query_start_loc + seq);
  const int32_t q_len = __ldg(query_start_loc + seq + 1) - q_start;
  const int32_t slen = __ldg(seq_lens + seq);
  int32_t kv_limit = slen;
  if (kSparse && query_positions != nullptr) {
    kv_limit = min(slen, __ldg(query_positions + tok) + 1);
  } else if (is_causal) {
    kv_limit = min(slen, slen - q_len + (tok - q_start) + 1);
  }

  const int32_t q_per_kv_local = local_q_heads / num_kv_heads;
  const int32_t group_q = dcp_size * q_per_kv_local;
  const int32_t g_qh_in_kv = q_tile * 8 + warp;
  const bool active_warp = (g_qh_in_kv < group_q);
  const int32_t sub_r = active_warp ? (g_qh_in_kv / q_per_kv_local) : 0;
  const int32_t local_qh =
      active_warp ? (kvh * q_per_kv_local + (g_qh_in_kv - sub_r * q_per_kv_local)) : 0;

  const float scale_log2 = softmax_scale * kDcpLog2E;
  DcpRegVec<kElems> q_reg, acc;
  acc.zero();
  if (active_warp) {
    const int64_t q_row =
        (static_cast<int64_t>(sub_r) * num_tokens + tok) * local_q_heads + local_qh;
    q_reg.load_half(q + q_row * kHeadDim + lane * kElems);
    q_reg.scale(scale_log2);
  } else {
    q_reg.zero();
  }

  float m_i = -INFINITY;
  float l_i = 0.0f;

  const int32_t active_pages =
      (kv_limit > 0) ? ((kv_limit + block_size - 1) / block_size) : 0;
  const bool seq_dense = !kSparse || (active_pages <= topk_num_pages);
  const int32_t total_pages = seq_dense ? active_pages : topk_num_pages;
  const int32_t eff_splits =
      (num_splits > 1) ? max(1, min(num_splits, (total_pages + 3) >> 2)) : 1;
  if (num_splits > 1 && split_id >= eff_splits) return;
  const int32_t pages_per_split = (total_pages + eff_splits - 1) / eff_splits;
  const int32_t p_beg = split_id * pages_per_split;
  const int32_t p_end = min(total_pages, p_beg + pages_per_split);
  const int32_t* bt_row = block_table + static_cast<int64_t>(seq) * max_blocks_per_seq;
  const int32_t* tk_row =
      !seq_dense ? (topk_pages + static_cast<int64_t>(tok) * topk_num_pages) : nullptr;

  for (int32_t p = p_beg; p < p_end; ++p) {
    const int32_t lp = !seq_dense ? __ldg(tk_row + p) : p;
    if (lp < 0 || lp >= max_blocks_per_seq) continue;
    const int32_t key_base = lp * block_size;
    if (key_base >= kv_limit) continue;
    const int32_t vb = __ldg(bt_row + lp);
    const int32_t pb = dcp_filter_block(vb, dcp_mask, dcp_shift, dcp_rank, v_dummy, p_dummy);
    if (pb < 0) continue;

    const int32_t valid_len = min(block_size, kv_limit - key_base);
    load_kv_block_smem<kHeadDim, kCodec>(s_k, s_v, s_ks, s_vs, k_cache, v_cache,
                                         k_scales, v_scales, pb, valid_len,
                                         block_size, num_kv_heads, kvh, tid);
    __syncthreads();

    if (active_warp) {
      float blk_max = -INFINITY;
      for (int32_t t = 0; t < valid_len; ++t) {
        DcpRegVec<kElems> k_vec;
        k_vec.load_half(s_k + t * kHeadDim + lane * kElems);
        float score = warp_reduce_sum(q_reg.dot(k_vec));
        if constexpr (kCodec != ONECAT_KV_FP16) {
          score *= s_ks[t];
        }
        blk_max = fmaxf(blk_max, score);
        if (lane == 0) {
          s_scores[warp][t] = score;
        }
      }
      __syncwarp();
      const float new_m = fmaxf(m_i, blk_max);
      const float exp_prev = isfinite(m_i) ? fast_exp2(m_i - new_m) : 0.0f;
      acc.scale(exp_prev);

      float p_lane = 0.0f;
      if (lane < valid_len) {
        p_lane = fast_exp2(s_scores[warp][lane] - new_m);
        s_scores[warp][lane] = (kCodec == ONECAT_KV_FP16) ? p_lane : (p_lane * s_vs[lane]);
      }
      const float blk_l = warp_reduce_sum(p_lane);
      l_i = fmaf(l_i, exp_prev, blk_l);
      m_i = new_m;
      __syncwarp();

      for (int32_t t = 0; t < valid_len; ++t) {
        DcpRegVec<kElems> v_vec;
        v_vec.load_half(s_v + t * kHeadDim + lane * kElems);
        acc.fma_into(s_scores[warp][t], v_vec);
      }
    }
    __syncthreads();
  }

  if (!active_warp) return;

  const bool has_keys = (l_i > 0.0f) && isfinite(m_i);
  const float inv_l = has_keys ? (1.0f / l_i) : 0.0f;
  const float lse_val = has_keys ? ((m_i + __log2f(l_i)) * kDcpLn2) : -INFINITY;

  if (num_splits == 1) {
    const int64_t row_in_sub = static_cast<int64_t>(tok) * local_q_heads + local_qh;
    __half* o_dst = reinterpret_cast<__half*>(out_local + sub_r * out_stride_bytes) +
                    row_in_sub * kHeadDim;
    float* l_dst = reinterpret_cast<float*>(lse_local + sub_r * lse_stride_bytes) +
                   row_in_sub;
    acc.store_half(o_dst + lane * kElems, inv_l);
    if (lane == 0) l_dst[0] = lse_val;
  } else {
    const int64_t total_heads = static_cast<int64_t>(dcp_size) * local_q_heads;
    const int64_t g_qh = static_cast<int64_t>(sub_r) * local_q_heads + local_qh;
    const int64_t sp_idx =
        (static_cast<int64_t>(tok) * total_heads + g_qh) * num_splits + split_id;
    acc.store_fp32(split_o + sp_idx * kHeadDim + lane * kElems, inv_l);
    if (lane == 0) {
      split_lse[sp_idx] = lse_val;
      if (split_id == 0 && eff_splits < num_splits) {
        split_lse[sp_idx + eff_splits] = INFINITY;
      }
    }
  }
}

// ============================================================================
// 3. Generic 8-Warp Causal Prefill Fallback (D=64/128 or large GQA > 64)
// ============================================================================

template <int kHeadDim, OnecatKvCodec kCodec>
__global__ __launch_bounds__(256, 2) void dcp_prefill_scalar_kernel(
    const __half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc,
    uint8_t* __restrict__ out_local, uint8_t* __restrict__ lse_local,
    int64_t out_stride_bytes, int64_t lse_stride_bytes, int32_t num_tokens,
    int32_t max_blocks_per_seq, int32_t dcp_mask, int32_t dcp_shift,
    int32_t dcp_rank, int32_t v_dummy, int32_t p_dummy, int32_t local_q_heads,
    int32_t num_kv_heads, int32_t block_size, int32_t num_q_tiles,
    float softmax_scale, bool is_causal) {
  constexpr int kElems = kHeadDim / 32;
  __shared__ __align__(16) __half s_k[16 * kHeadDim];
  __shared__ __align__(16) __half s_v[16 * kHeadDim];
  __shared__ float s_ks[16];
  __shared__ float s_vs[16];
  __shared__ float s_scores[8][16];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t lin_x = static_cast<int32_t>(blockIdx.x);
  const int32_t seq = lin_x / num_q_tiles;
  const int32_t q_tile_base = (lin_x - seq * num_q_tiles) * 8;
  const int32_t g_qh = static_cast<int32_t>(blockIdx.y);

  const int32_t q_start = __ldg(query_start_loc + seq);
  const int32_t q_len = __ldg(query_start_loc + seq + 1) - q_start;
  if (q_tile_base >= q_len) return;

  const int32_t slen = __ldg(seq_lens + seq);
  const int32_t q_off = q_tile_base + warp;
  const bool active = (q_off < q_len);
  const int32_t tok = q_start + q_off;
  const int32_t kv_limit_w =
      active ? (is_causal ? min(slen, slen - q_len + q_off + 1) : slen) : 0;
  const int32_t max_q_off_tile = min(q_tile_base + 7, q_len - 1);
  const int32_t tile_kv_limit =
      is_causal ? min(slen, slen - q_len + max_q_off_tile + 1) : slen;

  const int32_t sub_r = g_qh / local_q_heads;
  const int32_t local_qh = g_qh - sub_r * local_q_heads;
  const int32_t kvh = local_qh / (local_q_heads / num_kv_heads);

  DcpRegVec<kElems> q_reg, acc;
  acc.zero();
  if (active) {
    const int64_t q_row =
        (static_cast<int64_t>(sub_r) * num_tokens + tok) * local_q_heads + local_qh;
    q_reg.load_half(q + q_row * kHeadDim + lane * kElems);
    q_reg.scale(softmax_scale * kDcpLog2E);
  } else {
    q_reg.zero();
  }

  float m_i = -INFINITY;
  float l_i = 0.0f;
  const int32_t num_pages =
      (tile_kv_limit > 0) ? ((tile_kv_limit + block_size - 1) / block_size) : 0;
  const int32_t* bt_row = block_table + static_cast<int64_t>(seq) * max_blocks_per_seq;

  for (int32_t lp = 0; lp < num_pages; ++lp) {
    const int32_t vb = __ldg(bt_row + lp);
    const int32_t pb = dcp_filter_block(vb, dcp_mask, dcp_shift, dcp_rank, v_dummy, p_dummy);
    if (pb < 0) continue;

    const int32_t key_base = lp * block_size;
    const int32_t tile_valid = min(block_size, tile_kv_limit - key_base);
    load_kv_block_smem<kHeadDim, kCodec>(s_k, s_v, s_ks, s_vs, k_cache, v_cache,
                                         k_scales, v_scales, pb, tile_valid,
                                         block_size, num_kv_heads, kvh, tid);
    __syncthreads();

    if (active && key_base < kv_limit_w) {
      const int32_t w_valid = min(tile_valid, kv_limit_w - key_base);
      float blk_max = -INFINITY;
      for (int32_t t = 0; t < w_valid; ++t) {
        DcpRegVec<kElems> k_vec;
        k_vec.load_half(s_k + t * kHeadDim + lane * kElems);
        float score = warp_reduce_sum(q_reg.dot(k_vec));
        if constexpr (kCodec != ONECAT_KV_FP16) score *= s_ks[t];
        blk_max = fmaxf(blk_max, score);
        if (lane == 0) s_scores[warp][t] = score;
      }
      __syncwarp();
      const float new_m = fmaxf(m_i, blk_max);
      const float exp_prev = isfinite(m_i) ? fast_exp2(m_i - new_m) : 0.0f;
      acc.scale(exp_prev);
      float p_lane = 0.0f;
      if (lane < w_valid) {
        p_lane = fast_exp2(s_scores[warp][lane] - new_m);
        s_scores[warp][lane] = (kCodec == ONECAT_KV_FP16) ? p_lane : (p_lane * s_vs[lane]);
      }
      l_i = fmaf(l_i, exp_prev, warp_reduce_sum(p_lane));
      m_i = new_m;
      __syncwarp();
      for (int32_t t = 0; t < w_valid; ++t) {
        DcpRegVec<kElems> v_vec;
        v_vec.load_half(s_v + t * kHeadDim + lane * kElems);
        acc.fma_into(s_scores[warp][t], v_vec);
      }
    }
    __syncthreads();
  }

  if (!active) return;
  const bool has_keys = (l_i > 0.0f) && isfinite(m_i);
  const float inv_l = has_keys ? (1.0f / l_i) : 0.0f;
  const float lse_val = has_keys ? ((m_i + __log2f(l_i)) * kDcpLn2) : -INFINITY;
  const int64_t row_in_sub = static_cast<int64_t>(tok) * local_q_heads + local_qh;
  __half* o_dst = reinterpret_cast<__half*>(out_local + sub_r * out_stride_bytes) +
                  row_in_sub * kHeadDim;
  float* l_dst = reinterpret_cast<float*>(lse_local + sub_r * lse_stride_bytes) +
                 row_in_sub;
  acc.store_half(o_dst + lane * kElems, inv_l);
  if (lane == 0) l_dst[0] = lse_val;
}

template <OnecatKvCodec kCodec>
inline void dcp_ensure_hmma_smem(int dev_id) {
  static std::atomic<uint32_t> s_done{0u};
  const uint32_t bit = (dev_id >= 0 && dev_id < 32) ? (1u << dev_id) : 0u;
  if (bit != 0u && (s_done.load(std::memory_order_acquire) & bit) != 0u) {
    return;
  }
  constexpr int kSmem = static_cast<int>(sizeof(DcpHmmaD256Smem));
  const cudaError_t e0 = cudaFuncSetAttribute(
      dcp_hmma_d256_kernel<kCodec, false>,
      cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
  const cudaError_t e1 = cudaFuncSetAttribute(
      dcp_hmma_d256_kernel<kCodec, true>,
      cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
  if (bit != 0u && e0 == cudaSuccess && e1 == cudaSuccess) {
    s_done.fetch_or(bit, std::memory_order_release);
  }
}

template <int kHeadDim, OnecatKvCodec kCodec>
OnecatStatus dispatch_dcp_paged_lse(const OnecatDcpPagedLseDesc* d, int dev_id,
                                    cudaStream_t cu_stream,
                                    const void** out_split_o,
                                    const float** out_split_lse,
                                    int32_t* out_num_splits) {
  if (out_split_o != nullptr) *out_split_o = nullptr;
  if (out_split_lse != nullptr) *out_split_lse = nullptr;
  if (out_num_splits != nullptr) *out_num_splits = 0;
  const int32_t dcp_mask = d->dcp_size - 1;
  const int32_t dcp_shift = dcp_pow2_shift(d->dcp_size);
  const int64_t rows_per_sub =
      static_cast<int64_t>(d->num_tokens) * d->local_q_heads;
  const int64_t out_stride =
      (d->peer_stride_bytes > 0) ? d->peer_stride_bytes
                                 : rows_per_sub * kHeadDim * sizeof(__half);
  const int64_t lse_stride =
      (d->peer_stride_bytes > 0) ? d->peer_stride_bytes
                                 : rows_per_sub * sizeof(float);
  uint8_t* out_u8 = static_cast<uint8_t*>(d->out_local);
  uint8_t* lse_u8 = reinterpret_cast<uint8_t*>(d->lse_local);
  const __half* q_ptr = static_cast<const __half*>(d->q);
  const bool is_sparse = (d->topk_pages != nullptr && d->topk_num_pages > 0);
  const int32_t q_per_kv_local = d->local_q_heads / d->num_kv_heads;
  const int32_t group_q = d->dcp_size * q_per_kv_local;
  const int64_t total_rows =
      static_cast<int64_t>(d->num_tokens) * d->dcp_size * d->local_q_heads;

  // Path A: SOTA Volta HMMA884 Tensor-Core D=256 Prefill (dense & sparse),
  //         MTP/DFlash2 Multi-Token Verify (dense), and QSA Sparse Union-Page!
  //         Supports ALL `1 <= group_q <= 64` (including Flash-Next `group_q=12`,
  //         where `tile_toks = 64 / 12 = 5` and trailing rows 60..63 are masked).
  if constexpr (kHeadDim == 256) {
    const bool sparse_hmma_ok =
        is_sparse && (d->block_size == 16) && (group_q >= 1) && (group_q <= 64) &&
        (d->max_q_len >= 1) && (d->topk_num_pages <= 256);
    if (sparse_hmma_ok) {
      const OnecatStatus sp_st =
          onecat::dcp_detail::launch_dcp_sparse_hmma_d256(
              d, dev_id, cu_stream, out_split_o, out_split_lse, out_num_splits);
      if (sp_st != ONECAT_ERR_UNSUPPORTED) {
        return sp_st;
      }
    }
    dcp_ensure_hmma_smem<kCodec>(dev_id);
    const bool hmma_gqa_ok =
        !is_sparse && (d->block_size == 16) && (group_q >= 1) && (group_q <= 64);
    if (hmma_gqa_ok) {
      const int32_t toks_per_tile = 64 / group_q;
      constexpr size_t kSmem = sizeof(DcpHmmaD256Smem);
      if (d->max_q_len > toks_per_tile) {
        const int32_t num_q_tiles = ceil_div(d->max_q_len, toks_per_tile);
        const dim3 grid(
            static_cast<uint32_t>(d->num_seqs) *
                static_cast<uint32_t>(num_q_tiles),
            static_cast<uint32_t>(d->num_kv_heads), 1u);
        dcp_hmma_d256_kernel<kCodec, false><<<grid, 256, kSmem, cu_stream>>>(
            q_ptr, d->k_cache, d->v_cache, d->k_scales, d->v_scales,
            d->block_table, d->seq_lens, d->query_start_loc, out_u8, lse_u8,
            nullptr, nullptr, out_stride, lse_stride, d->num_tokens,
            d->max_blocks_per_seq, d->dcp_size, dcp_mask, dcp_shift, d->dcp_rank,
            d->virtual_dummy_block, d->phys_dummy_block, d->local_q_heads,
            d->num_kv_heads, d->block_size, 1, num_q_tiles, d->softmax_scale,
            d->is_causal);
        return check_kernel_launch("onecat_attn_dcp_paged_lse(hmma_prefill)");
      }
      if (d->max_q_len > 1) {
        // Multi-token MTP/DFlash2 Verify: pack ALL (q_len x group_q <= 64) Q rows into 1 CTA
        // with Split-K across V100 SMs -> 1.0x owned KV read (= 0.5x baseline KV traffic)!
        const int32_t base_ctas = d->num_seqs * d->num_kv_heads;
        const int32_t total_pages = ceil_div(d->max_kv_len, d->block_size);
        const int32_t owned_pages = ceil_div(total_pages, d->dcp_size);
        int32_t num_splits = 1;
        if (d->workspace != nullptr && d->workspace_bytes > 0 && base_ctas < 80 &&
            owned_pages >= 4) {
          const int32_t target = min(80, ceil_div(128, max(1, base_ctas)));
          const int32_t by_pages = max(1, owned_pages / 4);
          const size_t bytes_per_split =
              static_cast<size_t>(total_rows) * (kHeadDim + 1) * sizeof(float);
          const int32_t by_ws =
              (bytes_per_split > 0)
                  ? static_cast<int32_t>(d->workspace_bytes / bytes_per_split)
                  : 1;
          num_splits = max(1, min(target, min(by_pages, by_ws)));
        }
        if (num_splits == 1) {
          const dim3 grid(static_cast<uint32_t>(d->num_seqs),
                          static_cast<uint32_t>(d->num_kv_heads), 1u);
          dcp_hmma_d256_kernel<kCodec, false><<<grid, 256, kSmem, cu_stream>>>(
              q_ptr, d->k_cache, d->v_cache, d->k_scales, d->v_scales,
              d->block_table, d->seq_lens, d->query_start_loc, out_u8, lse_u8,
              nullptr, nullptr, out_stride, lse_stride, d->num_tokens,
              d->max_blocks_per_seq, d->dcp_size, dcp_mask, dcp_shift,
              d->dcp_rank, d->virtual_dummy_block, d->phys_dummy_block,
              d->local_q_heads, d->num_kv_heads, d->block_size, 1, 1,
              d->softmax_scale, d->is_causal);
          return check_kernel_launch("onecat_attn_dcp_paged_lse(hmma_verify1)");
        }
        float* split_o = static_cast<float*>(d->workspace);
        float* split_lse = split_o + total_rows * num_splits * kHeadDim;
        const dim3 grid(static_cast<uint32_t>(d->num_seqs),
                        static_cast<uint32_t>(d->num_kv_heads),
                        static_cast<uint32_t>(num_splits));
        dcp_hmma_d256_kernel<kCodec, true><<<grid, 256, kSmem, cu_stream>>>(
            q_ptr, d->k_cache, d->v_cache, d->k_scales, d->v_scales,
            d->block_table, d->seq_lens, d->query_start_loc, out_u8, lse_u8,
            split_o, split_lse, out_stride, lse_stride, d->num_tokens,
            d->max_blocks_per_seq, d->dcp_size, dcp_mask, dcp_shift, d->dcp_rank,
            d->virtual_dummy_block, d->phys_dummy_block, d->local_q_heads,
            d->num_kv_heads, d->block_size, num_splits, 1, d->softmax_scale,
            d->is_causal);
        OnecatStatus st =
            check_kernel_launch("onecat_attn_dcp_paged_lse(hmma_verify_splitk)");
        if (st != ONECAT_OK) return st;
        const dim3 rgrid(static_cast<uint32_t>(total_rows));
        dcp_splitk_reduce_kernel<kHeadDim><<<rgrid, 256, 0, cu_stream>>>(
            split_o, split_lse, out_u8, lse_u8, out_stride, lse_stride,
            d->num_tokens, d->dcp_size, d->local_q_heads, num_splits);
        return check_kernel_launch("onecat_attn_dcp_paged_lse(hmma_verify_reduce)");
      }
    }
  }

  // Path B: Scalar Prefill Fallback (D=64/128 or non-power-of-2 GQA)
  if (!is_sparse && d->max_q_len > 8) {
    const int32_t num_q_tiles = ceil_div(d->max_q_len, 8);
    const dim3 grid(
        static_cast<uint32_t>(d->num_seqs) *
            static_cast<uint32_t>(num_q_tiles),
        static_cast<uint32_t>(d->dcp_size * d->local_q_heads), 1u);
    dcp_prefill_scalar_kernel<kHeadDim, kCodec><<<grid, 256, 0, cu_stream>>>(
        q_ptr, d->k_cache, d->v_cache, d->k_scales, d->v_scales, d->block_table,
        d->seq_lens, d->query_start_loc, out_u8, lse_u8, out_stride, lse_stride,
        d->num_tokens, d->max_blocks_per_seq, dcp_mask, dcp_shift, d->dcp_rank,
        d->virtual_dummy_block, d->phys_dummy_block, d->local_q_heads,
        d->num_kv_heads, d->block_size, num_q_tiles, d->softmax_scale,
        d->is_causal);
    return check_kernel_launch("onecat_attn_dcp_paged_lse(prefill)");
  }

  // Path C: 128-Split Cooperative 8-Warp GQA Decode / QSA Sparse Kernel
  const int32_t q_tiles = ceil_div(group_q, 8);
  const int32_t base_ctas = d->num_tokens * d->num_kv_heads * q_tiles;
  const int32_t total_pages =
      is_sparse ? d->topk_num_pages : ceil_div(d->max_kv_len, d->block_size);
  const int32_t owned_pages = ceil_div(total_pages, d->dcp_size);
  int32_t num_splits = 1;
  if (d->workspace != nullptr && d->workspace_bytes > 0 && base_ctas < 80 &&
      owned_pages >= 4) {
    const int32_t target = min(128, ceil_div(160, max(1, base_ctas)));
    const int32_t by_pages = max(1, owned_pages / 2);
    const size_t bytes_per_split =
        static_cast<size_t>(total_rows) * (kHeadDim + 1) * sizeof(float);
    const int32_t by_ws =
        (bytes_per_split > 0)
            ? static_cast<int32_t>(d->workspace_bytes / bytes_per_split)
            : 1;
    num_splits = max(1, min(target, min(by_pages, by_ws)));
  }

  float* split_o = (num_splits > 1) ? static_cast<float*>(d->workspace) : nullptr;
  float* split_lse =
      (num_splits > 1) ? (split_o + total_rows * num_splits * kHeadDim) : nullptr;

  const dim3 grid(d->num_tokens, d->num_kv_heads * q_tiles, num_splits);
  if (is_sparse) {
    dcp_decode_splitk_kernel<kHeadDim, kCodec, true><<<grid, 256, 0, cu_stream>>>(
        q_ptr, d->k_cache, d->v_cache, d->k_scales, d->v_scales, d->block_table,
        d->topk_pages, d->seq_lens, d->query_start_loc, d->query_positions,
        out_u8, lse_u8, split_o, split_lse, out_stride, lse_stride, d->num_seqs,
        d->num_tokens, d->max_blocks_per_seq, d->topk_num_pages, d->dcp_size,
        dcp_mask, dcp_shift, d->dcp_rank, d->virtual_dummy_block,
        d->phys_dummy_block, d->local_q_heads, d->num_kv_heads, q_tiles,
        d->block_size, num_splits, d->softmax_scale, d->is_causal);
  } else {
    dcp_decode_splitk_kernel<kHeadDim, kCodec, false><<<grid, 256, 0, cu_stream>>>(
        q_ptr, d->k_cache, d->v_cache, d->k_scales, d->v_scales, d->block_table,
        nullptr, d->seq_lens, d->query_start_loc, d->query_positions, out_u8,
        lse_u8, split_o, split_lse, out_stride, lse_stride, d->num_seqs,
        d->num_tokens, d->max_blocks_per_seq, 0, d->dcp_size, dcp_mask,
        dcp_shift, d->dcp_rank, d->virtual_dummy_block, d->phys_dummy_block,
        d->local_q_heads, d->num_kv_heads, q_tiles, d->block_size, num_splits,
        d->softmax_scale, d->is_causal);
  }
  OnecatStatus st = check_kernel_launch("onecat_attn_dcp_paged_lse(decode)");
  if (st != ONECAT_OK || num_splits == 1) {
    return st;
  }

  const dim3 rgrid(static_cast<uint32_t>(total_rows));
  dcp_splitk_reduce_kernel<kHeadDim><<<rgrid, 256, 0, cu_stream>>>(
      split_o, split_lse, out_u8, lse_u8, out_stride, lse_stride, d->num_tokens,
      d->dcp_size, d->local_q_heads, num_splits);
  return check_kernel_launch("onecat_attn_dcp_paged_lse(splitk_reduce)");
}

template <int kHeadDim>
OnecatStatus dispatch_dcp_codec(const OnecatDcpPagedLseDesc* d, int dev_id,
                                cudaStream_t cu_stream,
                                const void** out_split_o,
                                const float** out_split_lse,
                                int32_t* out_num_splits) {
  switch (d->kv_codec) {
    case ONECAT_KV_FP16:
      return dispatch_dcp_paged_lse<kHeadDim, ONECAT_KV_FP16>(
          d, dev_id, cu_stream, out_split_o, out_split_lse, out_num_splits);
    case ONECAT_KV_FP8_E4M3:
      return dispatch_dcp_paged_lse<kHeadDim, ONECAT_KV_FP8_E4M3>(
          d, dev_id, cu_stream, out_split_o, out_split_lse, out_num_splits);
    case ONECAT_KV_INT8_PER_TOKEN_HEAD:
      return dispatch_dcp_paged_lse<kHeadDim, ONECAT_KV_INT8_PER_TOKEN_HEAD>(
          d, dev_id, cu_stream, out_split_o, out_split_lse, out_num_splits);
    case ONECAT_KV_TQ4_NC:
      if constexpr (kHeadDim == 256) {
        return dispatch_dcp_paged_lse<256, ONECAT_KV_TQ4_NC>(
            d, dev_id, cu_stream, out_split_o, out_split_lse, out_num_splits);
      }
      onecat::detail::set_last_error(
          "onecat_attn_dcp_paged_lse: ONECAT_KV_TQ4_NC requires head_dim==256");
      return ONECAT_ERR_UNSUPPORTED;
    default:
      onecat::detail::set_last_error(
          "onecat_attn_dcp_paged_lse: unsupported kv_codec");
      return ONECAT_ERR_UNSUPPORTED;
  }
}

}  // namespace

extern "C" {

OnecatStatus onecat_attn_dcp_paged_lse_defer_splitk(
    OnecatSession sess, const OnecatDcpPagedLseDesc* desc,
    const void** out_split_o, const float** out_split_lse,
    int32_t* out_num_splits, OnecatStream stream) {
  if (out_split_o != nullptr) *out_split_o = nullptr;
  if (out_split_lse != nullptr) *out_split_lse = nullptr;
  if (out_num_splits != nullptr) *out_num_splits = 0;
  if (desc == nullptr || desc->q == nullptr || desc->k_cache == nullptr ||
      desc->v_cache == nullptr || desc->block_table == nullptr ||
      desc->seq_lens == nullptr || desc->query_start_loc == nullptr ||
      desc->out_local == nullptr || desc->lse_local == nullptr) {
    onecat::detail::set_last_error(
        "onecat_attn_dcp_paged_lse: null descriptor or pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_seqs <= 0 || desc->num_tokens <= 0) {
    return ONECAT_OK;
  }
  if (desc->dcp_size < 2 || (desc->dcp_size & (desc->dcp_size - 1)) != 0 ||
      desc->dcp_rank < 0 || desc->dcp_rank >= desc->dcp_size ||
      desc->block_size <= 0 || desc->block_size > 16 ||
      desc->local_q_heads <= 0 || desc->num_kv_heads <= 0 ||
      (desc->local_q_heads % desc->num_kv_heads) != 0) {
    onecat::detail::set_last_error(
        "onecat_attn_dcp_paged_lse: invalid geometry or dcp_size/dcp_rank");
    return ONECAT_ERR_INVALID_ARG;
  }

  const int target_dev = (sess != nullptr)
                             ? onecat::detail::unwrap_device(sess)
                             : onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(target_dev);
  ONECAT_CUDA_CHECK(dev_guard.err);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  switch (desc->head_dim) {
    case 64:
      return dispatch_dcp_codec<64>(desc, target_dev, cu_stream, out_split_o,
                                    out_split_lse, out_num_splits);
    case 128:
      return dispatch_dcp_codec<128>(desc, target_dev, cu_stream, out_split_o,
                                     out_split_lse, out_num_splits);
    case 256:
      return dispatch_dcp_codec<256>(desc, target_dev, cu_stream, out_split_o,
                                     out_split_lse, out_num_splits);
    default:
      onecat::detail::set_last_error(
          "onecat_attn_dcp_paged_lse: supported head_dim values are 64, 128, 256");
      return ONECAT_ERR_UNSUPPORTED;
  }
}

OnecatStatus onecat_attn_dcp_paged_lse(OnecatSession sess,
                                       const OnecatDcpPagedLseDesc* desc,
                                       OnecatStream stream) {
  return onecat_attn_dcp_paged_lse_defer_splitk(sess, desc, nullptr, nullptr,
                                                nullptr, stream);
}

}  // extern "C"
