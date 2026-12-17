// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 Attention: Volta HMMA884 Union-Page Sparse DCP Prefill &
// Verify Kernel (D=256, Page16, FP16 / FP8_E4M3 / INT8 KV, C=1..64, Q=1..4096).
//   - Stage 1: Per-(seq, q_tile) direct SMEM bitset/bytemap union builder
//     (<=32768 pages [512K ctx] for u8, <=16384 pages [256K ctx] for u16) with
//     warp-ballot compaction & hash fallback; short-seq dense fast path.
//   - Stage 2:
//       * Prefill (max_q_len > 8, group_q <= 64): 512t (16 warps/SM) Split-D
//         BM=64 BN=64 HMMA884 kernel (<= 96 KiB SMEM, 4 pages/tile, register-
//         pipelined K/V overlap, dual-accum QK^T, 16-warp 1-row/warp softmax).
//       * Prefill fallback (group_q == 128): 512t BM=128 BN=32 HMMA884 kernel.
//       * Decode/Verify (Split-K up to 80 splits = 1 full wave on V100):
//         512t (16 warps/SM) Split-D 2x128 BN=64 HMMA884 (1-pass FP32 STG.128
//         split_o with empty-row skipping, >= 2 pages/split, K0/Q-stage overlap).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0B.

#include "dcp_hmma_common.cuh"

namespace onecat::dcp_detail {
namespace {

// ============================================================================
// Stage 1: 512-Thread Zero-Scan 8-Token (uint8_t) Union Builder (lmem == 0B)
// ============================================================================

__global__ __launch_bounds__(512, 2) void dcp_sparse_union_pages_u8_kernel(
    const int32_t* __restrict__ topk_pages,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ query_positions,
    int32_t* __restrict__ u_pages, int32_t* __restrict__ u_pblks,
    uint8_t* __restrict__ u_mask, int32_t* __restrict__ u_cnt,
    int32_t num_seqs, int32_t num_q_tiles, int32_t topk_num_pages,
    int32_t max_blocks_per_seq, int32_t block_size, int32_t tile_toks,
    int32_t u_stride, int32_t dcp_mask, int32_t dcp_shift, int32_t dcp_rank,
    int32_t v_dummy, int32_t p_dummy, bool is_causal) {
  constexpr int32_t kThreads = 512;
  constexpr int32_t kMaxHashCap = 4096;
  constexpr int32_t kMaxUnique = 2048;
  constexpr int32_t kMaxToks = 8;
  constexpr int32_t kMaskWords = kMaxHashCap / 4;
  constexpr int32_t kBsWords = 8192;  // 32 KiB: 32768 pages (512K ctx)
  constexpr int32_t kDirectMaxPages = kBsWords * 4;
  __shared__ __align__(16) union {
    struct {
      uint32_t s_bs[kBsWords];
      uint16_t s_used_lp[kMaxUnique];
    } dir;
    struct {
      int32_t s_ht_key[kMaxHashCap];
      uint32_t s_ht_mask[kMaskWords];
      uint16_t s_used_slots[kMaxUnique];
    } ht;
  } sm;
  __shared__ int32_t s_warp_cnt[16];
  __shared__ int32_t s_u_cnt;
  __shared__ int32_t s_tile_kv_hi;

  const int32_t tile_id = static_cast<int32_t>(blockIdx.x);
  const int32_t seq = tile_id / num_q_tiles;
  const int32_t q_tile_idx = tile_id - seq * num_q_tiles;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  if (seq >= num_seqs) return;

  const int32_t q_start = __ldg(query_start_loc + seq);
  const int32_t q_len_raw = __ldg(query_start_loc + seq + 1) - q_start;
  const int32_t tok_tile_base = q_tile_idx * tile_toks;
  const int32_t nt = min(max(0, q_len_raw - tok_tile_base), min(tile_toks, kMaxToks));
  const int32_t slen = __ldg(seq_lens + seq);
  const int32_t seq_active_pages =
      (slen > 0) ? min(max_blocks_per_seq, (slen + block_size - 1) / block_size) : 0;

  if (nt <= 0 || seq_active_pages <= 0) {
    if (tid == 0) u_cnt[tile_id] = 0;
    return;
  }

  const bool prezero_bs =
      (seq_active_pages > topk_num_pages) && (seq_active_pages <= kDirectMaxPages);
  if (prezero_bs) {
    uint4* const bs4 = reinterpret_cast<uint4*>(sm.dir.s_bs);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    if (seq_active_pages <= 8192) {
      bs4[tid] = z4;  // 8 KiB per-token bitplane s_tok_bits[256][8]
    } else {
      const int32_t n_u4 = (seq_active_pages + 15) >> 4;
      for (int32_t i = tid; i < n_u4; i += kThreads) bs4[i] = z4;
    }
  }
  if (query_positions != nullptr) {
    if (warp == 0) {
      int32_t m_hi = 0;
      if (lane < nt) {
        const int32_t qp = __ldg(query_positions + q_start + tok_tile_base + lane);
        m_hi = min(slen, max(0, qp + 1));
      }
#pragma unroll
      for (int32_t off = 4; off > 0; off >>= 1) {
        m_hi = max(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, off));
      }
      if (lane == 0) {
        s_tile_kv_hi = m_hi;
        s_u_cnt = 0;
      }
    }
  } else if (tid == 0) {
    s_tile_kv_hi = is_causal
                       ? min(slen, max(0, (slen - q_len_raw) + tok_tile_base + nt))
                       : slen;
    s_u_cnt = 0;
  }
  __syncthreads();

  const int32_t tile_kv_hi = s_tile_kv_hi;
  const int32_t tile_active_pages =
      (tile_kv_hi > 0) ? min(max_blocks_per_seq, (tile_kv_hi + block_size - 1) / block_size) : 0;
  if (tile_active_pages <= 0) {
    if (tid == 0) u_cnt[tile_id] = 0;
    return;
  }

  int32_t* const tile_u_pages = u_pages + static_cast<int64_t>(tile_id) * u_stride;
  int32_t* const tile_u_pblks = u_pblks + static_cast<int64_t>(tile_id) * u_stride;
  uint8_t* const tile_u_mask = u_mask + static_cast<int64_t>(tile_id) * u_stride;
  const int32_t* const bt_row =
      block_table + static_cast<int64_t>(seq) * max_blocks_per_seq;

  if (seq_active_pages <= topk_num_pages) {
    for (int32_t lp_base = 0; lp_base < tile_active_pages; lp_base += kThreads) {
      const int32_t lp = lp_base + tid;
      int32_t pb = -1;
      if (lp < tile_active_pages) {
        const int32_t vb = __ldg(bt_row + lp);
        pb = dcp_filter_block(vb, dcp_mask, dcp_shift, dcp_rank, v_dummy, p_dummy);
      }
      const uint32_t ballot = __ballot_sync(0xffffffffu, pb >= 0);
      const int32_t w_cnt = __popc(ballot);
      const int32_t l_off = __popc(ballot & ((1u << lane) - 1u));
      if (lane == 0) s_warp_cnt[warp] = w_cnt;
      __syncthreads();
      if (tid == 0) {
        int32_t run = s_u_cnt;
#pragma unroll
        for (int w = 0; w < 16; ++w) {
          const int32_t c = s_warp_cnt[w];
          s_warp_cnt[w] = run;
          run += c;
        }
        s_u_cnt = run;
      }
      __syncthreads();
      if (pb >= 0) {
        const int32_t pos = s_warp_cnt[warp] + l_off;
        if (pos < u_stride) {
          tile_u_pages[pos] = lp;
          tile_u_pblks[pos] = pb;
          tile_u_mask[pos] = static_cast<uint8_t>(0xffu);
        }
      }
      __syncthreads();
    }
    if (tid == 0) u_cnt[tile_id] = (s_u_cnt < u_stride) ? s_u_cnt : u_stride;
    return;
  }

  const int32_t* const tile_topk =
      topk_pages + static_cast<int64_t>(q_start + tok_tile_base) * topk_num_pages;
  const int32_t n_chunks = (topk_num_pages + 31) >> 5;

  // Fast single-pass direct SMEM bitplane/bytemap (<= 32768 pages = 512K ctx):
  //   - <= 8192 pages (<= 128K ctx): per-token bank-conflict-free bitplane
  //     s_tok_bits[256][8] (8 KiB -> zero cross-token atomicOr contention,
  //     1-pass 2-barrier ascending scan for <=64K ctx, 100% bit-exact order).
  //   - 8193..32768 pages (256K-512K ctx): compact s_used_lp + bitonic sort.
  if (tile_active_pages <= kDirectMaxPages) {
    constexpr int32_t kFastScanMaxPages = 8192;
    const bool fast_bitmap_scan = (tile_active_pages <= kFastScanMaxPages);
    auto* const s_tok_bits =
        reinterpret_cast<uint32_t (*)[8]>(sm.dir.s_bs);
    if (!prezero_bs) {
      uint4* const bs4 = reinterpret_cast<uint4*>(sm.dir.s_bs);
      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
      if (fast_bitmap_scan) {
        bs4[tid] = z4;
      } else {
        const int32_t n_u4 = (tile_active_pages + 15) >> 4;
        for (int32_t i = tid; i < n_u4; i += kThreads) bs4[i] = z4;
      }
      __syncthreads();
    }

    auto emit_owned = [&](int32_t lp, int32_t pb, int32_t r, uint32_t r_bit) {
      if (fast_bitmap_scan) {
        if (pb >= 0) {
          atomicOr(&s_tok_bits[lp >> 5][r], 1u << static_cast<uint32_t>(lp & 31));
        }
        return;
      }
      bool is_new = false;
      if (pb >= 0) {
        const uint32_t sh = static_cast<uint32_t>(lp & 3) << 3;
        const uint32_t prev = atomicOr(&sm.dir.s_bs[lp >> 2], r_bit << sh);
        is_new = (((prev >> sh) & 0xffu) == 0u);
      }
      const uint32_t bm = __ballot_sync(0xffffffffu, is_new);
      if (is_new) {
        const int leader = __ffs(bm) - 1;
        int32_t base = 0;
        if (lane == leader) base = atomicAdd(&s_u_cnt, __popc(bm));
        base = __shfl_sync(bm, base, leader);
        const int32_t pos = base + __popc(bm & ((1u << lane) - 1u));
        if (pos < u_stride && pos < kMaxUnique) {
          sm.dir.s_used_lp[pos] = static_cast<uint16_t>(lp);
        }
      }
    };

    if (nt == 8 && topk_num_pages == 256) {
      const int32_t r = warp >> 1;
      const int32_t sub = warp & 1;
      const uint32_t r_bit = 1u << static_cast<uint32_t>(r);
      const int32_t* const tok_topk = tile_topk + static_cast<int64_t>(r) * 256;
      const int32_t c0 = ((sub << 2) + r) & 7;
      const int32_t c1 = (c0 + 1) & 7;
      const int32_t c2 = (c0 + 2) & 7;
      const int32_t c3 = (c0 + 3) & 7;
      const int32_t lp0 = __ldg(tok_topk + (c0 << 5) + lane);
      const int32_t lp1 = __ldg(tok_topk + (c1 << 5) + lane);
      const int32_t lp2 = __ldg(tok_topk + (c2 << 5) + lane);
      const int32_t lp3 = __ldg(tok_topk + (c3 << 5) + lane);
      const bool ok0 = (lp0 >= 0 && lp0 < tile_active_pages);
      const bool ok1 = (lp1 >= 0 && lp1 < tile_active_pages);
      const bool ok2 = (lp2 >= 0 && lp2 < tile_active_pages);
      const bool ok3 = (lp3 >= 0 && lp3 < tile_active_pages);
      const int32_t vb0 = ok0 ? __ldg(bt_row + lp0) : -1;
      const int32_t vb1 = ok1 ? __ldg(bt_row + lp1) : -1;
      const int32_t vb2 = ok2 ? __ldg(bt_row + lp2) : -1;
      const int32_t vb3 = ok3 ? __ldg(bt_row + lp3) : -1;
      const int32_t pb0 = ok0 ? dcp_filter_block(vb0, dcp_mask, dcp_shift, dcp_rank, v_dummy, p_dummy) : -1;
      const int32_t pb1 = ok1 ? dcp_filter_block(vb1, dcp_mask, dcp_shift, dcp_rank, v_dummy, p_dummy) : -1;
      const int32_t pb2 = ok2 ? dcp_filter_block(vb2, dcp_mask, dcp_shift, dcp_rank, v_dummy, p_dummy) : -1;
      const int32_t pb3 = ok3 ? dcp_filter_block(vb3, dcp_mask, dcp_shift, dcp_rank, v_dummy, p_dummy) : -1;
      emit_owned(lp0, pb0, r, r_bit);
      emit_owned(lp1, pb1, r, r_bit);
      emit_owned(lp2, pb2, r, r_bit);
      emit_owned(lp3, pb3, r, r_bit);
    } else if (nt == 8 && topk_num_pages > 96 && topk_num_pages <= 160) {
      const int32_t r = warp >> 1;
      const int32_t sub = warp & 1;
      const uint32_t r_bit = 1u << static_cast<uint32_t>(r);
      const int32_t* const tok_topk =
          tile_topk + static_cast<int64_t>(r) * topk_num_pages;
      const int32_t r_mod = (r >= n_chunks) ? (r - n_chunks) : r;
      int32_t c0 = sub * 2 + r_mod;
      if (c0 >= n_chunks) c0 -= n_chunks;
      int32_t c1 = c0 + 1;
      if (c1 >= n_chunks) c1 -= n_chunks;
      const bool do_c2 = (sub == 0) && (n_chunks == 5);
      int32_t c2 = 4 + r_mod;
      if (c2 >= n_chunks) c2 -= n_chunks;
      const int32_t p0 = (c0 << 5) + lane;
      const int32_t p1 = (c1 << 5) + lane;
      const int32_t p2 = do_c2 ? ((c2 << 5) + lane) : topk_num_pages;
      const int32_t lp0 = (p0 < topk_num_pages) ? __ldg(tok_topk + p0) : -1;
      const int32_t lp1 = (p1 < topk_num_pages) ? __ldg(tok_topk + p1) : -1;
      const int32_t lp2 = (p2 < topk_num_pages) ? __ldg(tok_topk + p2) : -1;
      const bool ok0 = (lp0 >= 0 && lp0 < tile_active_pages);
      const bool ok1 = (lp1 >= 0 && lp1 < tile_active_pages);
      const bool ok2 = (lp2 >= 0 && lp2 < tile_active_pages);
      const int32_t vb0 = ok0 ? __ldg(bt_row + lp0) : -1;
      const int32_t vb1 = ok1 ? __ldg(bt_row + lp1) : -1;
      const int32_t vb2 = ok2 ? __ldg(bt_row + lp2) : -1;
      const int32_t pb0 = ok0 ? dcp_filter_block(vb0, dcp_mask, dcp_shift, dcp_rank, v_dummy, p_dummy) : -1;
      const int32_t pb1 = ok1 ? dcp_filter_block(vb1, dcp_mask, dcp_shift, dcp_rank, v_dummy, p_dummy) : -1;
      const int32_t pb2 = ok2 ? dcp_filter_block(vb2, dcp_mask, dcp_shift, dcp_rank, v_dummy, p_dummy) : -1;
      emit_owned(lp0, pb0, r, r_bit);
      emit_owned(lp1, pb1, r, r_bit);
      if (do_c2) emit_owned(lp2, pb2, r, r_bit);
    } else {
      const int32_t wpt = 16 / nt;
      if (warp < nt * wpt) {
        const int32_t r = warp / wpt;
        const int32_t sub_w = warp - r * wpt;
        const uint32_t r_bit = 1u << static_cast<uint32_t>(r);
        const int32_t r_mod = (r >= n_chunks) ? (r % n_chunks) : r;
        const int32_t* const tok_topk =
            tile_topk + static_cast<int64_t>(r) * topk_num_pages;
        for (int32_t c = sub_w; c < n_chunks; c += wpt) {
          int32_t ci = c + r_mod;
          if (ci >= n_chunks) ci -= n_chunks;
          const int32_t p = (ci << 5) + lane;
          int32_t lp = -1, pb = -1;
          if (p < topk_num_pages) {
            lp = __ldg(tok_topk + p);
            if (lp >= 0 && lp < tile_active_pages) {
              pb = dcp_filter_block(__ldg(bt_row + lp), dcp_mask, dcp_shift,
                                    dcp_rank, v_dummy, p_dummy);
            }
          }
          emit_owned(lp, pb, r, r_bit);
        }
      }
    }
    __syncthreads();

    if (fast_bitmap_scan) {
      const int32_t n_bwords = (tile_active_pages + 31) >> 5;
      const int32_t max_emit = min(u_stride, kMaxUnique);
      int32_t run_base = 0;
      for (int32_t w_base = 0; w_base < n_bwords && run_base < max_emit;
           w_base += 128) {
        const int32_t w_idx = w_base + (tid >> 2);
        const uint32_t byte_sh = static_cast<uint32_t>(tid & 3) << 3;
        uint32_t m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u;
        uint32_t m4 = 0u, m5 = 0u, m6 = 0u, m7 = 0u;
        if (w_idx < n_bwords) {
          const uint4 lo = *reinterpret_cast<const uint4*>(&s_tok_bits[w_idx][0]);
          const uint4 hi = *reinterpret_cast<const uint4*>(&s_tok_bits[w_idx][4]);
          m0 = (lo.x >> byte_sh) & 0xffu;
          m1 = (lo.y >> byte_sh) & 0xffu;
          m2 = (lo.z >> byte_sh) & 0xffu;
          m3 = (lo.w >> byte_sh) & 0xffu;
          m4 = (hi.x >> byte_sh) & 0xffu;
          m5 = (hi.y >> byte_sh) & 0xffu;
          m6 = (hi.z >> byte_sh) & 0xffu;
          m7 = (hi.w >> byte_sh) & 0xffu;
        }
        uint32_t any = m0 | m1 | m2 | m3 | m4 | m5 | m6 | m7;
        const int32_t c = __popc(any);
        int32_t w_inc = c;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
          const int32_t pv = __shfl_up_sync(0xffffffffu, w_inc, off);
          if (lane >= off) w_inc += pv;
        }
        if (lane == 31) s_warp_cnt[warp] = w_inc;
        __syncthreads();
        int32_t warp_base = 0;
        int32_t chunk_tot = 0;
#pragma unroll
        for (int w = 0; w < 16; ++w) {
          const int32_t wc = s_warp_cnt[w];
          if (w < warp) warp_base += wc;
          chunk_tot += wc;
        }
        if (any != 0u) {
          int32_t pos = run_base + warp_base + w_inc - c;
          const int32_t lp0 = (w_idx << 5) | static_cast<int32_t>(byte_sh);
          while (any != 0u) {
            const int32_t bit = __ffs(static_cast<int>(any)) - 1;
            any &= (any - 1u);
            if (pos < max_emit) {
              const int32_t lp = lp0 + bit;
              const uint32_t msk =
                  ((m0 >> bit) & 1u) | (((m1 >> bit) & 1u) << 1) |
                  (((m2 >> bit) & 1u) << 2) | (((m3 >> bit) & 1u) << 3) |
                  (((m4 >> bit) & 1u) << 4) | (((m5 >> bit) & 1u) << 5) |
                  (((m6 >> bit) & 1u) << 6) | (((m7 >> bit) & 1u) << 7);
              tile_u_pages[pos] = lp;
              tile_u_pblks[pos] = dcp_filter_block(
                  __ldg(bt_row + lp), dcp_mask, dcp_shift, dcp_rank, v_dummy,
                  p_dummy);
              tile_u_mask[pos] = static_cast<uint8_t>(msk);
            }
            ++pos;
          }
        }
        run_base += chunk_tot;
        if (w_base + 128 < n_bwords && run_base < max_emit) {
          __syncthreads();
        }
      }
      if (tid == 0) u_cnt[tile_id] = min(run_base, max_emit);
      return;
    }

    const int32_t cnt = min(s_u_cnt, min(u_stride, kMaxUnique));
    // Sort unique logical pages ascending in SMEM so online-softmax reduction
    // order in Stage 2 is 100% deterministic regardless of warp scheduling.
    if (cnt > 1) {
      int32_t pad_n = 1;
      while (pad_n < cnt) pad_n <<= 1;
      for (int32_t i = cnt + tid; i < pad_n; i += kThreads) {
        sm.dir.s_used_lp[i] = 0xffffu;
      }
      __syncthreads();
      const int32_t half_n = pad_n >> 1;
      for (int32_t k = 2; k <= pad_n; k <<= 1) {
        for (int32_t j = k >> 1; j > 0; j >>= 1) {
          for (int32_t pair = tid; pair < half_n; pair += kThreads) {
            const int32_t lo = (pair & (j - 1)) | ((pair & ~(j - 1)) << 1);
            const int32_t hi = lo | j;
            const uint16_t a = sm.dir.s_used_lp[lo];
            const uint16_t b = sm.dir.s_used_lp[hi];
            const bool asc = ((lo & k) == 0);
            if (asc ? (a > b) : (a < b)) {
              sm.dir.s_used_lp[lo] = b;
              sm.dir.s_used_lp[hi] = a;
            }
          }
          __syncthreads();
        }
      }
    }
    for (int32_t i = tid; i < cnt; i += kThreads) {
      const int32_t lp = static_cast<int32_t>(sm.dir.s_used_lp[i]);
      const int32_t pb = dcp_filter_block(
          __ldg(bt_row + lp), dcp_mask, dcp_shift, dcp_rank, v_dummy, p_dummy);
      tile_u_pages[i] = lp;
      tile_u_pblks[i] = pb;
      tile_u_mask[i] = static_cast<uint8_t>(
          (sm.dir.s_bs[lp >> 2] >> ((lp & 3) << 3)) & 0xffu);
    }
    if (tid == 0) u_cnt[tile_id] = cnt;
    return;
  }

  // Hash-table fallback for >512K ctx.
  const int32_t total = nt * topk_num_pages;
  const int32_t ht_cap = (total <= 256)
                             ? 512
                             : ((total <= 512)
                                    ? 1024
                                    : ((total <= 1280) ? 2048 : kMaxHashCap));
  const uint32_t ht_mask = static_cast<uint32_t>(ht_cap - 1);
  const int32_t ht_q = ht_cap >> 2;
  int4* const hk4 = reinterpret_cast<int4*>(sm.ht.s_ht_key);
  const int4 neg1 = make_int4(-1, -1, -1, -1);
  for (int32_t i = tid; i < ht_q; i += kThreads) {
    hk4[i] = neg1;
    sm.ht.s_ht_mask[i] = 0u;
  }
  __syncthreads();

  auto ht_or_mask = [&](uint32_t slot, uint32_t r_bit) {
    atomicOr(&sm.ht.s_ht_mask[slot >> 2], r_bit << ((slot & 3u) << 3));
  };
  auto insert_one = [&](int32_t lp, int32_t pb, uint32_t r_bit) {
    uint32_t slot = (static_cast<uint32_t>(lp) * 2654435761u) & ht_mask;
    for (int32_t probe = 0; probe < ht_cap; ++probe) {
      const int32_t cur =
          *reinterpret_cast<volatile int32_t*>(&sm.ht.s_ht_key[slot]);
      if (cur == lp) {
        ht_or_mask(slot, r_bit);
        break;
      }
      if (cur == -1) {
        const int32_t prev = atomicCAS(&sm.ht.s_ht_key[slot], -1, lp);
        if (prev == -1) {
          ht_or_mask(slot, r_bit);
          const int32_t pos = atomicAdd(&s_u_cnt, 1);
          if (pos < u_stride && pos < kMaxUnique) {
            sm.ht.s_used_slots[pos] = static_cast<uint16_t>(slot);
          }
          break;
        }
        if (prev == lp) {
          ht_or_mask(slot, r_bit);
          break;
        }
      }
      slot = (slot + 1u) & ht_mask;
    }
  };

  const int32_t wpt = 16 / nt;
  if (warp < nt * wpt) {
    const int32_t r = warp / wpt;
    const int32_t sub_w = warp - r * wpt;
    const uint32_t r_bit = 1u << static_cast<uint32_t>(r);
    const int32_t* const tok_topk =
        tile_topk + static_cast<int64_t>(r) * topk_num_pages;
    for (int32_t c = sub_w; c < n_chunks; c += wpt) {
      const int32_t p = (((c + r) % n_chunks) << 5) + lane;
      if (p >= topk_num_pages) continue;
      const int32_t lp = __ldg(tok_topk + p);
      if (lp < 0 || lp >= tile_active_pages) continue;
      const int32_t pb = dcp_filter_block(
          __ldg(bt_row + lp), dcp_mask, dcp_shift, dcp_rank, v_dummy, p_dummy);
      if (pb >= 0) insert_one(lp, pb, r_bit);
    }
  }
  __syncthreads();

  const int32_t cnt = min(s_u_cnt, min(u_stride, kMaxUnique));
  if (cnt > 1) {
    int32_t pad_n = 1;
    while (pad_n < cnt) pad_n <<= 1;
    for (int32_t i = cnt + tid; i < pad_n; i += kThreads) {
      sm.ht.s_used_slots[i] = 0xffffu;
    }
    __syncthreads();
    const int32_t half_n = pad_n >> 1;
    for (int32_t k = 2; k <= pad_n; k <<= 1) {
      for (int32_t j = k >> 1; j > 0; j >>= 1) {
        for (int32_t pair = tid; pair < half_n; pair += kThreads) {
          const int32_t lo = (pair & (j - 1)) | ((pair & ~(j - 1)) << 1);
          const int32_t hi = lo | j;
          const uint16_t sa = sm.ht.s_used_slots[lo];
          const uint16_t sb = sm.ht.s_used_slots[hi];
          const int32_t ka = (sa == 0xffffu) ? 0x7fffffff : sm.ht.s_ht_key[sa];
          const int32_t kb = (sb == 0xffffu) ? 0x7fffffff : sm.ht.s_ht_key[sb];
          const bool asc = ((lo & k) == 0);
          if (asc ? (ka > kb) : (ka < kb)) {
            sm.ht.s_used_slots[lo] = sb;
            sm.ht.s_used_slots[hi] = sa;
          }
        }
        __syncthreads();
      }
    }
  }
  for (int32_t i = tid; i < cnt; i += kThreads) {
    const uint32_t sl = static_cast<uint32_t>(sm.ht.s_used_slots[i]);
    const int32_t lp = sm.ht.s_ht_key[sl];
    const int32_t pb = dcp_filter_block(
        __ldg(bt_row + lp), dcp_mask, dcp_shift, dcp_rank, v_dummy, p_dummy);
    tile_u_pages[i] = lp;
    tile_u_pblks[i] = pb;
    tile_u_mask[i] = static_cast<uint8_t>(
        (sm.ht.s_ht_mask[sl >> 2] >> ((sl & 3u) << 3)) & 0xffu);
  }
  if (tid == 0) u_cnt[tile_id] = cnt;
}

// ============================================================================
// Stage 2A: High-TFLOP/s 512t (16-Warp) Split-D 2x128 BM=64 BN=64 Prefill
//           Kernel (4 pages/tile, register-pipelined K/V overlap, dual-accum
//           QK^T, 16-warp 1-row/warp softmax, <= 96 KiB SMEM, lmem == 0B)
//           + BM=128 BN=32 Fallback (group_q == 128).
// ============================================================================

template <OnecatKvCodec kCodec, bool kSplitK = false>
__global__ __launch_bounds__(512, 1) void dcp_sparse_hmma_d256_prefill_bn64_kernel(
    const __half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ u_pages, const int32_t* __restrict__ u_pblks,
    const uint8_t* __restrict__ u_mask, const int32_t* __restrict__ u_cnt,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ query_positions,
    uint8_t* __restrict__ out_local, uint8_t* __restrict__ lse_local,
    __half* __restrict__ split_o, float* __restrict__ split_lse,
    int64_t out_stride_bytes, int64_t lse_stride_bytes, int32_t num_tokens,
    int32_t u_stride, int32_t dcp_size, int32_t local_q_heads,
    int32_t num_kv_heads, int32_t block_size, int32_t num_splits,
    int32_t num_q_tiles, float softmax_scale, bool is_causal) {
  constexpr int32_t kBM = 64;
  constexpr int32_t kBN = 64;

  extern __shared__ __align__(16) char raw_smem[];
  auto& sm = *reinterpret_cast<DcpSparsePrefillD256Bm64Bn64Smem*>(raw_smem);

  const int32_t lin_x = static_cast<int32_t>(blockIdx.x);
  const int32_t seq = lin_x / num_q_tiles;
  const int32_t raw_qt = lin_x - seq * num_q_tiles;
  const int32_t q_tile_idx =
      (num_q_tiles > 1) ? ((num_q_tiles - 1) - raw_qt) : raw_qt;
  const int32_t tile_id = seq * num_q_tiles + q_tile_idx;
  const int32_t kv_head = static_cast<int32_t>(blockIdx.y);
  const int32_t split_id = kSplitK ? static_cast<int32_t>(blockIdx.z) : 0;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wid = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t d_half = wid >> 3;
  const int32_t q_w = wid & 7;

  const int32_t q_per_kv_local = local_q_heads / num_kv_heads;
  const int32_t gqa_ratio = dcp_size * q_per_kv_local;
  const int32_t tile_toks = min(kBM / gqa_ratio, 8);
  const int32_t tok_tile_base = q_tile_idx * tile_toks;

  const int32_t q_start = __ldg(query_start_loc + seq);
  const int32_t q_len = __ldg(query_start_loc + seq + 1) - q_start;
  if (tok_tile_base >= q_len) return;

  const int32_t owned_cnt = __ldg(u_cnt + tile_id);
  const int32_t eff_splits =
      kSplitK ? ((owned_cnt <= 2) ? 1 : max(1, min(num_splits, (owned_cnt + 1) >> 1)))
              : 1;
  if (kSplitK && split_id >= eff_splits) return;
  const int32_t q_div = kSplitK ? (owned_cnt / eff_splits) : owned_cnt;
  const int32_t q_rem = kSplitK ? (owned_cnt - q_div * eff_splits) : 0;
  const int32_t u_beg = kSplitK ? (split_id * q_div + min(split_id, q_rem)) : 0;
  const int32_t u_end =
      kSplitK ? (u_beg + q_div + ((split_id < q_rem) ? 1 : 0)) : owned_cnt;

  const int32_t kv_len = __ldg(seq_lens + seq);
  const int32_t prefix_len = kv_len - q_len;

  const float scale_log2 = softmax_scale * kDcpLog2E;
  auto resolve_u4_meta = [&](int32_t u_idx, int32_t slot) {
    if (tid < kBN) {
      const int32_t bi = tid >> 4;
      const int32_t boff = tid & 15;
      const int32_t ui = u_idx + bi;
      uint8_t valid = 0u;
      int32_t kv_pos = 0x7fffffff;
      int64_t sh = 0;
      float ks = scale_log2;
      float vs = 1.0f;
      uint8_t msk = 0u;
      if (ui < u_end) {
        const int64_t u_off = static_cast<int64_t>(tile_id) * u_stride + ui;
        const int32_t lp = __ldg(u_pages + u_off);
        const int32_t pb = __ldg(u_pblks + u_off);
        msk = __ldg(u_mask + u_off);
        if (pb >= 0) {
          const int32_t kp = lp * block_size + boff;
          if (kp < kv_len) {
            valid = 1u;
            kv_pos = kp;
            sh = (static_cast<int64_t>(pb) * block_size + boff) * num_kv_heads +
                 kv_head;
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
      }
      sm.s_valid[slot][tid] = valid;
      sm.s_kv_pos[slot][tid] = kv_pos;
      sm.s_slot_head[slot][tid] = sh;
      sm.s_ks[slot][tid] = ks;
      sm.s_vs[slot][tid] = vs;
      if (boff == 0) sm.s_blk_msk[slot][bi] = msk;
    }
  };

  int64_t* s_q_row_tmp = reinterpret_cast<int64_t*>(
      kSplitK ? static_cast<void*>(&sm.s_lo[0][0]) : static_cast<void*>(&sm.s_kv[0][0]));
  const int32_t qi_tid = kSplitK ? (tid - 64) : tid;
  if (qi_tid >= 0 && qi_tid < kBM) {
    const int32_t qi_local = qi_tid / gqa_ratio;
    const int32_t qh_in_g = qi_tid - qi_local * gqa_ratio;
    const int32_t tok_idx = tok_tile_base + qi_local;
    if (qi_local < tile_toks && tok_idx < q_len) {
      const int32_t sub_r = qh_in_g / q_per_kv_local;
      const int32_t lqh =
          kv_head * q_per_kv_local + (qh_in_g - sub_r * q_per_kv_local);
      const int32_t tok = q_start + tok_idx;
      s_q_row_tmp[qi_tid] =
          (static_cast<int64_t>(sub_r) * num_tokens + tok) * local_q_heads + lqh;
      if (query_positions != nullptr) {
        sm.s_q_hi[qi_tid] = min(kv_len, max(0, __ldg(query_positions + tok) + 1));
      } else {
        sm.s_q_hi[qi_tid] =
            is_causal ? min(kv_len, prefix_len + tok_idx + 1) : kv_len;
      }
      sm.s_row_tok_bit[qi_tid] = static_cast<uint8_t>(1u << qi_local);
    } else {
      s_q_row_tmp[qi_tid] = -1;
      sm.s_q_hi[qi_tid] = 0;
      sm.s_row_tok_bit[qi_tid] = 0u;
    }
  }
  if constexpr (kSplitK) {
    if (u_beg < u_end) resolve_u4_meta(u_beg, 0);
  }
  __syncthreads();

  DcpKvPrefillBuf<kCodec> kv_buf;
  if constexpr (kSplitK) {
    if (u_beg < u_end) {
      kv_buf.template load<true>(k_cache, sm.s_slot_head[0], sm.s_valid[0], wid, lane);
    }
  }

#pragma unroll
  for (int32_t k = 0; k < 4; ++k) {
    const int32_t r = wid + (k << 4);
    const int64_t qr = s_q_row_tmp[r];
    *reinterpret_cast<uint4*>(&sm.s_q[r][lane << 3]) =
        (qr >= 0) ? __ldg(reinterpret_cast<const uint4*>(
                        q + (qr << 8) + (lane << 3)))
                  : make_uint4(0u, 0u, 0u, 0u);
  }

  if constexpr (!kSplitK) {
    if (u_beg < u_end) resolve_u4_meta(u_beg, 0);
    __syncthreads();
  }

  const int32_t quad = (lane >> 2) & 3;
  const int32_t in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int32_t q_row_smem = q_w * 8 + in_quad;
  const int32_t k_row0 = quad * 8 + in_quad;
  const int32_t k_row1 = 32 + k_row0;
  const int32_t r_e = q_w * 8 + ((lane & 16) >> 2) + (lane & 1);
  const int32_t r_o = r_e + 2;
  const int32_t r_my = (d_half == 0) ? r_e : r_o;
  const int32_t c0 = quad * 8 + (lane & 2);
  const int32_t c_hi = c0 + 32;
  const int32_t p_lo = c0 >> 4;
  const int32_t p_hi = p_lo + 2;
  const int32_t v_k_sub = lane & 3;
  const int32_t d_c4_base = d_half << 5;
  const int32_t pv_base_c4 = d_c4_base + quad * 2 + ((lane & 16) >> 4);
  const int32_t km0 = swizzle_c4(k_row0, 0);
  const int32_t km1 = swizzle_c4(k_row1, 0);
  const int32_t my_q_hi = sm.s_q_hi[r_my];
  const uint8_t my_tok_bit = sm.s_row_tok_bit[r_my];
  // Uniform warp-wide union of token bits for rows [q_w*8 .. q_w*8+7]
  // (identical across d_half=0 and d_half=1 of the same q_w).
  uint32_t w_tok_mask = static_cast<uint32_t>(sm.s_row_tok_bit[q_row_smem]);
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    w_tok_mask |= __shfl_xor_sync(0xffffffffu, w_tok_mask, off);
  }

  const __half* q_ptr = &sm.s_q[q_row_smem][d_half << 7];
  const __half* k0_ptr = &sm.s_kv[k_row0][0];
  const __half* k1_ptr = &sm.s_kv[k_row1][0];
  const __half* p_row = &sm.s_p[q_row_smem][0];

  FlashOAccum<128> o_acc;
  o_acc.zero();
  float m_my = -FLT_MAX;
  float l_my = 0.0f;

  if (u_beg < u_end) {
    if constexpr (!kSplitK) {
      kv_buf.load(k_cache, sm.s_slot_head[0], sm.s_valid[0], wid, lane);
    }
    kv_buf.store_swizzled(&sm.s_kv[0][0], wid, lane);
    __syncthreads();

    int32_t cur_slot = 0;
    for (int32_t u = u_beg; u < u_end; u += 4) {
      const int32_t next_slot = cur_slot ^ 1;
      const int32_t next_u = u + 4;

      kv_buf.template load<kSplitK>(v_cache, sm.s_slot_head[cur_slot], sm.s_valid[cur_slot], wid,
                  lane);

      const uint32_t p_vis_bits =
          (((sm.s_blk_msk[cur_slot][0] & w_tok_mask) != 0u) ? 1u : 0u) |
          (((sm.s_blk_msk[cur_slot][1] & w_tok_mask) != 0u) ? 2u : 0u) |
          (((sm.s_blk_msk[cur_slot][2] & w_tok_mask) != 0u) ? 4u : 0u) |
          (((sm.s_blk_msk[cur_slot][3] & w_tok_mask) != 0u) ? 8u : 0u);
      const bool do_lo = (p_vis_bits & 3u) != 0u;
      const bool do_hi = (p_vis_bits & 12u) != 0u;

      float a0 = 0.0f, a1 = 0.0f, a4 = 0.0f, a5 = 0.0f;
      float b0 = 0.0f, b1 = 0.0f, b4 = 0.0f, b5 = 0.0f;
      if (do_lo || do_hi) {
        MmaTile8x32 s_lo;
        MmaTile8x32 s_hi;
        s_lo.zero();
        s_hi.zero();
        if (do_lo && do_hi) {
#pragma unroll 1
          for (int32_t k_u4 = 0; k_u4 < 16; ++k_u4) {
            const uint4 qa =
                *reinterpret_cast<const uint4*>(q_ptr + (k_u4 << 3));
            const int32_t dc4_0 = d_c4_base + (k_u4 << 1);
            const uint2 kb0_a =
                *reinterpret_cast<const uint2*>(k0_ptr + ((dc4_0 ^ km0) << 2));
            const uint2 kb1_a =
                *reinterpret_cast<const uint2*>(k1_ptr + ((dc4_0 ^ km1) << 2));
            s_lo.mma_rc(qa.x, qa.y, kb0_a.x, kb0_a.y);
            s_hi.mma_rc(qa.x, qa.y, kb1_a.x, kb1_a.y);

            const int32_t dc4_1 = dc4_0 + 1;
            const uint2 kb0_b =
                *reinterpret_cast<const uint2*>(k0_ptr + ((dc4_1 ^ km0) << 2));
            const uint2 kb1_b =
                *reinterpret_cast<const uint2*>(k1_ptr + ((dc4_1 ^ km1) << 2));
            s_lo.mma_rc(qa.z, qa.w, kb0_b.x, kb0_b.y);
            s_hi.mma_rc(qa.z, qa.w, kb1_b.x, kb1_b.y);
          }
          if (d_half == 0) {
            *reinterpret_cast<float2*>(&sm.s_lo[r_o][c0 + 0]) =
                make_float2(s_lo.v2, s_lo.v3);
            *reinterpret_cast<float2*>(&sm.s_lo[r_o][c0 + 4]) =
                make_float2(s_lo.v6, s_lo.v7);
            *reinterpret_cast<float2*>(&sm.s_lo[r_o][c_hi + 0]) =
                make_float2(s_hi.v2, s_hi.v3);
            *reinterpret_cast<float2*>(&sm.s_lo[r_o][c_hi + 4]) =
                make_float2(s_hi.v6, s_hi.v7);
            a0 = s_lo.v0; a1 = s_lo.v1; a4 = s_lo.v4; a5 = s_lo.v5;
            b0 = s_hi.v0; b1 = s_hi.v1; b4 = s_hi.v4; b5 = s_hi.v5;
          } else {
            *reinterpret_cast<float2*>(&sm.s_lo[r_e][c0 + 0]) =
                make_float2(s_lo.v0, s_lo.v1);
            *reinterpret_cast<float2*>(&sm.s_lo[r_e][c0 + 4]) =
                make_float2(s_lo.v4, s_lo.v5);
            *reinterpret_cast<float2*>(&sm.s_lo[r_e][c_hi + 0]) =
                make_float2(s_hi.v0, s_hi.v1);
            *reinterpret_cast<float2*>(&sm.s_lo[r_e][c_hi + 4]) =
                make_float2(s_hi.v4, s_hi.v5);
            a0 = s_lo.v2; a1 = s_lo.v3; a4 = s_lo.v6; a5 = s_lo.v7;
            b0 = s_hi.v2; b1 = s_hi.v3; b4 = s_hi.v6; b5 = s_hi.v7;
          }
        } else {
          const __half* k_one = do_lo ? k0_ptr : k1_ptr;
          const int32_t km_one = do_lo ? km0 : km1;
#pragma unroll 1
          for (int32_t k_u4 = 0; k_u4 < 16; ++k_u4) {
            const uint4 qa =
                *reinterpret_cast<const uint4*>(q_ptr + (k_u4 << 3));
            const int32_t dc4_0 = d_c4_base + (k_u4 << 1);
            const uint2 kb_a = *reinterpret_cast<const uint2*>(
                k_one + ((dc4_0 ^ km_one) << 2));
            const uint2 kb_b = *reinterpret_cast<const uint2*>(
                k_one + (((dc4_0 + 1) ^ km_one) << 2));
            s_lo.mma_rc(qa.x, qa.y, kb_a.x, kb_a.y);
            s_hi.mma_rc(qa.z, qa.w, kb_b.x, kb_b.y);
          }
          s_lo.v0 += s_hi.v0; s_lo.v1 += s_hi.v1;
          s_lo.v2 += s_hi.v2; s_lo.v3 += s_hi.v3;
          s_lo.v4 += s_hi.v4; s_lo.v5 += s_hi.v5;
          s_lo.v6 += s_hi.v6; s_lo.v7 += s_hi.v7;
          const int32_t c_dst = do_lo ? c0 : c_hi;
          if (d_half == 0) {
            *reinterpret_cast<float2*>(&sm.s_lo[r_o][c_dst + 0]) =
                make_float2(s_lo.v2, s_lo.v3);
            *reinterpret_cast<float2*>(&sm.s_lo[r_o][c_dst + 4]) =
                make_float2(s_lo.v6, s_lo.v7);
            if (do_lo) {
              a0 = s_lo.v0; a1 = s_lo.v1; a4 = s_lo.v4; a5 = s_lo.v5;
            } else {
              b0 = s_lo.v0; b1 = s_lo.v1; b4 = s_lo.v4; b5 = s_lo.v5;
            }
          } else {
            *reinterpret_cast<float2*>(&sm.s_lo[r_e][c_dst + 0]) =
                make_float2(s_lo.v0, s_lo.v1);
            *reinterpret_cast<float2*>(&sm.s_lo[r_e][c_dst + 4]) =
                make_float2(s_lo.v4, s_lo.v5);
            if (do_lo) {
              a0 = s_lo.v2; a1 = s_lo.v3; a4 = s_lo.v6; a5 = s_lo.v7;
            } else {
              b0 = s_lo.v2; b1 = s_lo.v3; b4 = s_lo.v6; b5 = s_lo.v7;
            }
          }
        }
      }

      if (next_u < u_end) resolve_u4_meta(next_u, next_slot);
      __syncthreads();  // Barrier #1: K_cur dead, sm.s_lo & meta[next] ready

      kv_buf.store_swizzled(&sm.s_kv[0][0], wid, lane);

      float alpha_my = 1.0f;
      if (do_lo || do_hi) {
        if (do_lo) {
          const float2 p01 =
              *reinterpret_cast<const float2*>(&sm.s_lo[r_my][c0 + 0]);
          const float2 p45 =
              *reinterpret_cast<const float2*>(&sm.s_lo[r_my][c0 + 4]);
          a0 += p01.x; a1 += p01.y; a4 += p45.x; a5 += p45.y;
        }
        if (do_hi) {
          const float2 q01 =
              *reinterpret_cast<const float2*>(&sm.s_lo[r_my][c_hi + 0]);
          const float2 q45 =
              *reinterpret_cast<const float2*>(&sm.s_lo[r_my][c_hi + 4]);
          b0 += q01.x; b1 += q01.y; b4 += q45.x; b5 += q45.y;
        }

        const int32_t* cur_pos = sm.s_kv_pos[cur_slot];
        const float* cur_ks = sm.s_ks[cur_slot];
        const bool vis_lo =
            do_lo && ((sm.s_blk_msk[cur_slot][p_lo] & my_tok_bit) != 0u);
        const bool vis_hi =
            do_hi && ((sm.s_blk_msk[cur_slot][p_hi] & my_tok_bit) != 0u);
        // Invalid slots store kv_pos == 0x7fffffff, so cur_pos[c] < my_q_hi
        // checks both validity and causal bound in one SMEM load.
        const bool ok0 = vis_lo && (cur_pos[c0 + 0] < my_q_hi);
        const bool ok1 = vis_lo && (cur_pos[c0 + 1] < my_q_hi);
        const bool ok4 = vis_lo && (cur_pos[c0 + 4] < my_q_hi);
        const bool ok5 = vis_lo && (cur_pos[c0 + 5] < my_q_hi);
        const bool ok32 = vis_hi && (cur_pos[c_hi + 0] < my_q_hi);
        const bool ok33 = vis_hi && (cur_pos[c_hi + 1] < my_q_hi);
        const bool ok36 = vis_hi && (cur_pos[c_hi + 4] < my_q_hi);
        const bool ok37 = vis_hi && (cur_pos[c_hi + 5] < my_q_hi);

        auto sc_col = [&](float v, int32_t c, bool ok) -> float {
          if (!ok) return -FLT_MAX;
          return v * ((kCodec == ONECAT_KV_FP16) ? scale_log2 : cur_ks[c]);
        };
        const float s0 = sc_col(a0, c0 + 0, ok0), s1 = sc_col(a1, c0 + 1, ok1);
        const float s4 = sc_col(a4, c0 + 4, ok4), s5 = sc_col(a5, c0 + 5, ok5);
        const float s32 = sc_col(b0, c_hi + 0, ok32),
                    s33 = sc_col(b1, c_hi + 1, ok33);
        const float s36 = sc_col(b4, c_hi + 4, ok36),
                    s37 = sc_col(b5, c_hi + 5, ok37);

        const float tile_max = row_reduce_max_8(
            fmaxf(fmaxf(fmaxf(s0, s1), fmaxf(s4, s5)),
                  fmaxf(fmaxf(s32, s33), fmaxf(s36, s37))));
        const bool has = (tile_max > -1e30f);
        const float m_new = has ? fmaxf(m_my, tile_max) : m_my;
        alpha_my =
            has ? ((l_my > 0.0f)
                       ? ((m_new > m_my) ? fast_exp2(m_my - m_new) : 1.0f)
                       : 0.0f)
                : 1.0f;

        const float p0 = (has && ok0) ? fast_exp2(s0 - m_new) : 0.0f;
        const float p1 = (has && ok1) ? fast_exp2(s1 - m_new) : 0.0f;
        const float p4 = (has && ok4) ? fast_exp2(s4 - m_new) : 0.0f;
        const float p5 = (has && ok5) ? fast_exp2(s5 - m_new) : 0.0f;
        const float p32 = (has && ok32) ? fast_exp2(s32 - m_new) : 0.0f;
        const float p33 = (has && ok33) ? fast_exp2(s33 - m_new) : 0.0f;
        const float p36 = (has && ok36) ? fast_exp2(s36 - m_new) : 0.0f;
        const float p37 = (has && ok37) ? fast_exp2(s37 - m_new) : 0.0f;
        const float tile_l = row_reduce_sum_8(((p0 + p1) + (p4 + p5)) +
                                              ((p32 + p33) + (p36 + p37)));
        if (has) {
          l_my = fmaf(l_my, alpha_my, tile_l);
          m_my = m_new;
        }

        auto store_p2 = [&](int32_t col, float pa, float pb, bool oka,
                            bool okb) {
          if constexpr (kCodec == ONECAT_KV_FP16) {
            (void)oka; (void)okb;
            *reinterpret_cast<half2*>(&sm.s_p[r_my][col]) =
                __floats2half2_rn(pa, pb);
          } else {
            const float* cur_vs = sm.s_vs[cur_slot];
            *reinterpret_cast<half2*>(&sm.s_p[r_my][col]) = __floats2half2_rn(
                (has && oka) ? (pa * cur_vs[col + 0]) : 0.0f,
                (has && okb) ? (pb * cur_vs[col + 1]) : 0.0f);
          }
        };
        if (do_lo) {
          store_p2(c0 + 0, p0, p1, ok0, ok1);
          store_p2(c0 + 4, p4, p5, ok4, ok5);
        }
        if (do_hi) {
          store_p2(c_hi + 0, p32, p33, ok32, ok33);
          store_p2(c_hi + 4, p36, p37, ok36, ok37);
        }
      }
      if ((lane & 14) == 0) sm.s_alpha[r_my] = alpha_my;
      __syncthreads();  // Barrier #2: V_cur, sm.s_p, sm.s_alpha ready

      if (next_u < u_end) {
        kv_buf.template load<kSplitK>(k_cache, sm.s_slot_head[next_slot], sm.s_valid[next_slot],
                    wid, lane);
      }

      if (p_vis_bits != 0u) {
        const float alpha_e = (d_half == 0) ? alpha_my : sm.s_alpha[r_e];
        const float alpha_o = (d_half == 1) ? alpha_my : sm.s_alpha[r_o];
        if (alpha_e != 1.0f || alpha_o != 1.0f) {
          o_acc.scale_rows(alpha_e, alpha_o);
        }

        auto pv_substep = [&](int32_t v_row, uint32_t pa0, uint32_t pa1) {
          const __half* v_ptr = &sm.s_kv[v_row][0];
          const int32_t vm = swizzle_c4(v_row, 0);
          const uint2 vb0 = *reinterpret_cast<const uint2*>(
              v_ptr + (((0 + pv_base_c4) ^ vm) << 2));
          const uint2 vb1 = *reinterpret_cast<const uint2*>(
              v_ptr + (((8 + pv_base_c4) ^ vm) << 2));
          const uint2 vb2 = *reinterpret_cast<const uint2*>(
              v_ptr + (((16 + pv_base_c4) ^ vm) << 2));
          const uint2 vb3 = *reinterpret_cast<const uint2*>(
              v_ptr + (((24 + pv_base_c4) ^ vm) << 2));
          o_acc.t0.mma_rr(pa0, pa1, vb0.x, vb0.y);
          o_acc.t1.mma_rr(pa0, pa1, vb1.x, vb1.y);
          o_acc.t2.mma_rr(pa0, pa1, vb2.x, vb2.y);
          o_acc.t3.mma_rr(pa0, pa1, vb3.x, vb3.y);
        };
        if (p_vis_bits == 15u) {
#pragma unroll 1
          for (int32_t kt = 0; kt < kBN; kt += 8) {
            const uint4 pa = *reinterpret_cast<const uint4*>(p_row + kt);
            pv_substep(kt + v_k_sub, pa.x, pa.y);
            pv_substep(kt + 4 + v_k_sub, pa.z, pa.w);
          }
        } else {
#pragma unroll 1
          for (int32_t bi = 0; bi < 4; ++bi) {
            if ((p_vis_bits & (1u << bi)) == 0u) continue;
            const int32_t kt0 = bi << 4;
            const uint4 pa0 = *reinterpret_cast<const uint4*>(p_row + kt0);
            pv_substep(kt0 + v_k_sub, pa0.x, pa0.y);
            pv_substep(kt0 + 4 + v_k_sub, pa0.z, pa0.w);
            const uint4 pa1 = *reinterpret_cast<const uint4*>(p_row + kt0 + 8);
            pv_substep(kt0 + 8 + v_k_sub, pa1.x, pa1.y);
            pv_substep(kt0 + 12 + v_k_sub, pa1.z, pa1.w);
          }
        }
      }

      cur_slot = next_slot;
      if (next_u < u_end) {
        __syncthreads();  // Barrier #3: V_cur dead
        kv_buf.store_swizzled(&sm.s_kv[0][0], wid, lane);
        __syncthreads();  // Barrier #4: K_next ready
      }
    }
  }

  constexpr float kVDiv =
      (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) ? 128.0f : 1.0f;
  const float lse_my =
      (l_my > 0.0f) ? ((m_my + __log2f(l_my)) * kDcpLn2) : -INFINITY;
  float* s_inv_l = &sm.s_lo[0][0];
  int32_t* s_sub_r = reinterpret_cast<int32_t*>(&sm.s_lo[2][0]);
  int64_t* s_row_in_sub = reinterpret_cast<int64_t*>(&sm.s_lo[4][0]);
  int64_t* s_sp = reinterpret_cast<int64_t*>(&sm.s_lo[8][0]);
  if ((lane & 14) == 0) {
    s_inv_l[r_my] = (l_my > 0.0f) ? (1.0f / (l_my * kVDiv)) : 0.0f;
  }
  const int32_t lin_ep = static_cast<int32_t>(blockIdx.x);
  const int32_t seq_ep = lin_ep / num_q_tiles;
  const int32_t raw_qt_ep = lin_ep - seq_ep * num_q_tiles;
  const int32_t qt_ep = (num_q_tiles > 1) ? ((num_q_tiles - 1) - raw_qt_ep) : raw_qt_ep;
  const int32_t q_start_ep = __ldg(query_start_loc + seq_ep);
  const int32_t q_len_ep = __ldg(query_start_loc + seq_ep + 1) - q_start_ep;
  const int32_t q_per_kv_ep = local_q_heads / num_kv_heads;
  const int32_t gqa_ep = dcp_size * q_per_kv_ep;
  const int32_t tile_toks_ep = min(kBM / gqa_ep, 8);
  const int32_t tok_base_ep = qt_ep * tile_toks_ep;
  if (tid < kBM) {
    const int32_t qi_local = tid / gqa_ep;
    const int32_t qh_in_g = tid - qi_local * gqa_ep;
    const int32_t tok_idx = tok_base_ep + qi_local;
    if (qi_local < tile_toks_ep && tok_idx < q_len_ep) {
      const int32_t sub_r = qh_in_g / q_per_kv_ep;
      const int32_t lqh = kv_head * q_per_kv_ep + (qh_in_g - sub_r * q_per_kv_ep);
      const int64_t rsub =
          static_cast<int64_t>(q_start_ep + tok_idx) * local_q_heads + lqh;
      s_sub_r[tid] = sub_r;
      s_row_in_sub[tid] = rsub;
      if constexpr (kSplitK) {
        const int64_t total_heads = static_cast<int64_t>(dcp_size) * local_q_heads;
        const int64_t g_qh = static_cast<int64_t>(sub_r) * local_q_heads + lqh;
        s_sp[tid] =
            (static_cast<int64_t>(q_start_ep + tok_idx) * total_heads + g_qh) *
                num_splits +
            split_id;
      }
    } else {
      s_sub_r[tid] = -1;
      s_row_in_sub[tid] = -1;
      if constexpr (kSplitK) s_sp[tid] = -1;
    }
  }
  __syncthreads();

  const float inv_l_e = s_inv_l[r_e];
  const float inv_l_o = s_inv_l[r_o];
  const int32_t d_col_base = (d_half << 7) + c0;

  if constexpr (kSplitK) {
    if (eff_splits > 1) {
      if ((lane & 14) == 0) {
        const int64_t sp = s_sp[r_my];
        if (sp >= 0) {
          split_lse[sp] = lse_my;
          if (split_id == 0 && eff_splits < num_splits) {
            split_lse[sp + eff_splits] = INFINITY;
          }
          if (l_my <= 0.0f) s_sp[r_my] = -1;
        }
      }
      if (inv_l_e > 0.0f || inv_l_o > 0.0f) {
        o_acc.t0.store_half_smem(&sm.s_q[0][0], 264, r_e, r_o, d_col_base + 0, inv_l_e, inv_l_o);
        o_acc.t1.store_half_smem(&sm.s_q[0][0], 264, r_e, r_o, d_col_base + 32, inv_l_e, inv_l_o);
        o_acc.t2.store_half_smem(&sm.s_q[0][0], 264, r_e, r_o, d_col_base + 64, inv_l_e, inv_l_o);
        o_acc.t3.store_half_smem(&sm.s_q[0][0], 264, r_e, r_o, d_col_base + 96, inv_l_e, inv_l_o);
      }
      __syncthreads();
#pragma unroll
      for (int32_t g = tid; g < 64 * 32; g += 512) {
        const int32_t lr = g >> 5;
        const int32_t c8 = g & 31;
        const int64_t sp = s_sp[lr];
        if (sp >= 0) {
          *reinterpret_cast<uint4*>(split_o + (sp << 8) + (c8 << 3)) =
              *reinterpret_cast<const uint4*>(&sm.s_q[lr][c8 << 3]);
        }
      }
      return;
    }
  }

  o_acc.t0.store_half_smem(&sm.s_q[0][0], 264, r_e, r_o, d_col_base + 0, inv_l_e, inv_l_o);
  o_acc.t1.store_half_smem(&sm.s_q[0][0], 264, r_e, r_o, d_col_base + 32, inv_l_e, inv_l_o);
  o_acc.t2.store_half_smem(&sm.s_q[0][0], 264, r_e, r_o, d_col_base + 64, inv_l_e, inv_l_o);
  o_acc.t3.store_half_smem(&sm.s_q[0][0], 264, r_e, r_o, d_col_base + 96, inv_l_e, inv_l_o);
  if ((lane & 14) == 0 && s_sub_r[r_my] >= 0) {
    reinterpret_cast<float*>(
        lse_local + s_sub_r[r_my] * lse_stride_bytes)[s_row_in_sub[r_my]] = lse_my;
    if constexpr (kSplitK) {
      split_lse[s_sp[r_my]] = INFINITY;
    }
  }
  __syncthreads();
#pragma unroll
  for (int32_t k = 0; k < 4; ++k) {
    const int32_t r = wid + (k << 4);
    const int32_t sr = s_sub_r[r];
    if (sr >= 0) {
      __half* dst = reinterpret_cast<__half*>(out_local + sr * out_stride_bytes) +
                    (s_row_in_sub[r] << 8) + (lane << 3);
      *reinterpret_cast<uint4*>(dst) =
          *reinterpret_cast<const uint4*>(&sm.s_q[r][lane << 3]);
    }
  }
}

// 8-way parallel LDG.128 FP16 Split-K reducer (FP32 accumulation, lmem == 0).
// Halves split_o footprint (1.44-2.62 MiB fits in Volta 6 MiB L2) and reads
// with __ldcs to avoid dirty L2 writeback on downstream HCX kernels.
__global__ __launch_bounds__(256, 2) void dcp_sparse_splitk_reduce_f16_d256_kernel(
    const __half* __restrict__ split_o, const float* __restrict__ split_lse,
    uint8_t* __restrict__ out_local, uint8_t* __restrict__ lse_local,
    int64_t out_stride_bytes, int64_t lse_stride_bytes, int32_t num_tokens,
    int32_t dcp_size, int32_t local_q_heads, int32_t num_splits) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t grp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t total_heads = dcp_size * local_q_heads;
  if (row >= num_tokens * total_heads) return;
  const int32_t tok = row / total_heads;
  const int32_t g_qh = row - tok * total_heads;
  const int32_t sub_r = g_qh / local_q_heads;
  const int32_t lqh = g_qh - sub_r * local_q_heads;
  const float* lse_row = split_lse + static_cast<int64_t>(row) * num_splits;
  if (__ldg(lse_row) == INFINITY) return;

  __shared__ float s_w[128];
  __shared__ uint16_t s_idx[128];
  __shared__ float s_part[8][256];
  __shared__ float s_inv_sum;
  __shared__ int32_t s_nz;

  if (grp == 0) {
    float ls[4];
    int32_t eff = num_splits;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int32_t s = k * 32 + lane;
      ls[k] = (s < num_splits) ? __ldg(lse_row + s) : INFINITY;
      const uint32_t inf_m =
          __ballot_sync(0xffffffffu, s < num_splits && ls[k] == INFINITY);
      if (inf_m != 0u && eff == num_splits) {
        eff = k * 32 + __ffs(static_cast<int>(inf_m)) - 1;
      }
    }
    float mm = -INFINITY;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      if (k * 32 + lane < eff) mm = fmaxf(mm, ls[k]);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      mm = fmaxf(mm, __shfl_xor_sync(0xffffffffu, mm, off));
    }
    float se = 0.0f;
    int32_t nz = 0;
    if (mm > -INFINITY) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int32_t s = k * 32 + lane;
        const bool ok = (s < eff && ls[k] > -INFINITY);
        const float w = ok ? expf(ls[k] - mm) : 0.0f;
        se += w;
        const uint32_t m = __ballot_sync(0xffffffffu, ok && w > 0.0f);
        if (ok && w > 0.0f) {
          const int32_t p = nz + __popc(m & ((1u << lane) - 1u));
          s_w[p] = w;
          s_idx[p] = static_cast<uint16_t>(s);
        }
        nz += __popc(m);
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        se += __shfl_xor_sync(0xffffffffu, se, off);
      }
    }
    if (lane == 0) {
      s_nz = nz;
      s_inv_sum = (se > 0.0f) ? (1.0f / se) : 0.0f;
      const int64_t rsub = static_cast<int64_t>(tok) * local_q_heads + lqh;
      reinterpret_cast<float*>(lse_local + sub_r * lse_stride_bytes)[rsub] =
          (se > 0.0f) ? (mm + logf(se)) : -INFINITY;
    }
  }
  __syncthreads();

  const int32_t nz = s_nz;
  float a[8] = {};
  const uint4* o_base = reinterpret_cast<const uint4*>(split_o) +
                        static_cast<int64_t>(row) * num_splits * 32 + lane;
  auto acc_u4 = [&](float w, uint4 v) {
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
    a[0] = fmaf(w, f0.x, a[0]); a[1] = fmaf(w, f0.y, a[1]);
    a[2] = fmaf(w, f1.x, a[2]); a[3] = fmaf(w, f1.y, a[3]);
    a[4] = fmaf(w, f2.x, a[4]); a[5] = fmaf(w, f2.y, a[5]);
    a[6] = fmaf(w, f3.x, a[6]); a[7] = fmaf(w, f3.y, a[7]);
  };
  int32_t k = grp;
  for (; k + 8 < nz; k += 16) {
    const float w0 = s_w[k];
    const float w1 = s_w[k + 8];
    const uint4 v0 = __ldcs(o_base + static_cast<int64_t>(s_idx[k]) * 32);
    const uint4 v1 = __ldcs(o_base + static_cast<int64_t>(s_idx[k + 8]) * 32);
    acc_u4(w0, v0);
    acc_u4(w1, v1);
  }
  if (k < nz) {
    acc_u4(s_w[k], __ldcs(o_base + static_cast<int64_t>(s_idx[k]) * 32));
  }
  *reinterpret_cast<float4*>(&s_part[grp][lane * 8 + 0]) =
      make_float4(a[0], a[1], a[2], a[3]);
  *reinterpret_cast<float4*>(&s_part[grp][lane * 8 + 4]) =
      make_float4(a[4], a[5], a[6], a[7]);
  __syncthreads();

  const float sum =
      ((s_part[0][tid] + s_part[1][tid]) + (s_part[2][tid] + s_part[3][tid])) +
      ((s_part[4][tid] + s_part[5][tid]) + (s_part[6][tid] + s_part[7][tid]));
  const int64_t rsub = static_cast<int64_t>(tok) * local_q_heads + lqh;
  reinterpret_cast<__half*>(out_local + sub_r * out_stride_bytes)[rsub * 256 + tid] =
      __float2half_rn(sum * s_inv_sum);
}

template <OnecatKvCodec kCodec>
inline void dcp_sparse_ensure_smem(int dev_id) {
  static std::atomic<uint32_t> s_done{0u};
  const uint32_t bit = (dev_id >= 0 && dev_id < 32) ? (1u << dev_id) : 0u;
  if (bit != 0u && (s_done.load(std::memory_order_acquire) & bit) != 0u) return;

  constexpr int kSmemBn64 =
      static_cast<int>(sizeof(DcpSparsePrefillD256Bm64Bn64Smem));
  const cudaError_t eu0 = cudaFuncSetAttribute(
      dcp_sparse_union_pages_u8_kernel,
      cudaFuncAttributePreferredSharedMemoryCarveout, 50);
  const cudaError_t e0a = cudaFuncSetAttribute(
      dcp_sparse_hmma_d256_prefill_bn64_kernel<kCodec, false>,
      cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  const cudaError_t e0 = cudaFuncSetAttribute(
      dcp_sparse_hmma_d256_prefill_bn64_kernel<kCodec, false>,
      cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBn64);
  const cudaError_t e1a = cudaFuncSetAttribute(
      dcp_sparse_hmma_d256_prefill_bn64_kernel<kCodec, true>,
      cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  const cudaError_t e1 = cudaFuncSetAttribute(
      dcp_sparse_hmma_d256_prefill_bn64_kernel<kCodec, true>,
      cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBn64);
  if (bit != 0u && eu0 == cudaSuccess && e0a == cudaSuccess &&
      e0 == cudaSuccess && e1a == cudaSuccess && e1 == cudaSuccess) {
    s_done.fetch_or(bit, std::memory_order_release);
  }
}

template <OnecatKvCodec kCodec>
OnecatStatus launch_dcp_sparse_hmma_typed(const OnecatDcpPagedLseDesc* d,
                                          int dev_id, cudaStream_t cu_stream,
                                          const void** out_split_o,
                                          const float** out_split_lse,
                                          int32_t* out_num_splits) {
  if (out_split_o != nullptr) *out_split_o = nullptr;
  if (out_split_lse != nullptr) *out_split_lse = nullptr;
  if (out_num_splits != nullptr) *out_num_splits = 0;
  const int32_t dcp_mask = d->dcp_size - 1;
  const int32_t dcp_shift = dcp_pow2_shift(d->dcp_size);
  const int32_t q_per_kv_local = d->local_q_heads / d->num_kv_heads;
  const int32_t group_q = d->dcp_size * q_per_kv_local;
  const int64_t rows_per_sub = static_cast<int64_t>(d->num_tokens) * d->local_q_heads;
  const int64_t out_stride =
      (d->peer_stride_bytes > 0) ? d->peer_stride_bytes : rows_per_sub * 256 * sizeof(__half);
  const int64_t lse_stride =
      (d->peer_stride_bytes > 0) ? d->peer_stride_bytes : rows_per_sub * sizeof(float);
  uint8_t* out_u8 = static_cast<uint8_t*>(d->out_local);
  uint8_t* lse_u8 = reinterpret_cast<uint8_t*>(d->lse_local);
  const __half* q_ptr = static_cast<const __half*>(d->q);

  // BM=64 (tile_toks<=8) 512t Split-D 2x128 BN=64 HMMA884 for BOTH Prefill
  // and Split-K Decode/Verify (up to 80 splits = 1 full wave on V100).
  const int32_t tile_toks = min(64 / group_q, 8);
  const int32_t num_q_tiles = (tile_toks > 0) ? ceil_div(d->max_q_len, tile_toks) : 0;
  const int32_t total_tiles = d->num_seqs * num_q_tiles;
  const int32_t max_rows_per_tile = min(d->max_q_len, tile_toks);
  const int32_t u_stride = max_rows_per_tile * d->topk_num_pages;
  if (tile_toks > 0 && total_tiles > 0 && u_stride > 0 && u_stride <= 2048) {
    const size_t total_u =
        static_cast<size_t>(total_tiles) * static_cast<size_t>(u_stride);
    const size_t u_pages_bytes = ((total_u * sizeof(int32_t) + 255u) & ~size_t(255));
    const size_t u_pblks_bytes = u_pages_bytes;
    const size_t u_mask_bytes = ((total_u * sizeof(uint8_t) + 255u) & ~size_t(255));
    const size_t u_cnt_bytes =
        ((static_cast<size_t>(total_tiles) * sizeof(int32_t) + 255u) & ~size_t(255));
    const size_t meta_bytes = u_pages_bytes + u_pblks_bytes + u_mask_bytes + u_cnt_bytes;
    if (d->workspace == nullptr || d->workspace_bytes < meta_bytes) {
      return ONECAT_ERR_UNSUPPORTED;
    }

    auto* ws = static_cast<uint8_t*>(d->workspace);
    int32_t* u_pages = reinterpret_cast<int32_t*>(ws);
    int32_t* u_pblks = reinterpret_cast<int32_t*>(ws + u_pages_bytes);
    uint8_t* u_mask = ws + u_pages_bytes + u_pblks_bytes;
    int32_t* u_cnt =
        reinterpret_cast<int32_t*>(ws + u_pages_bytes + u_pblks_bytes + u_mask_bytes);

    dcp_sparse_ensure_smem<kCodec>(dev_id);
    dcp_sparse_union_pages_u8_kernel<<<
        static_cast<unsigned int>(total_tiles), 512, 0, cu_stream>>>(
        d->topk_pages, d->block_table, d->seq_lens, d->query_start_loc,
        d->query_positions, u_pages, u_pblks, u_mask, u_cnt, d->num_seqs,
        num_q_tiles, d->topk_num_pages, d->max_blocks_per_seq, d->block_size,
        tile_toks, u_stride, dcp_mask, dcp_shift, d->dcp_rank,
        d->virtual_dummy_block, d->phys_dummy_block, d->is_causal);
    OnecatStatus st = check_kernel_launch("onecat_attn_dcp_paged_lse(sparse_union)");
    if (st != ONECAT_OK) return st;

    const int64_t total_rows =
        static_cast<int64_t>(d->num_tokens) * d->dcp_size * d->local_q_heads;

    const int32_t base_ctas = total_tiles * d->num_kv_heads;
    const size_t rem_ws = d->workspace_bytes - meta_bytes;
    const bool want_splitk = rem_ws > 0 && base_ctas < 64;
    int32_t num_splits = 1;
    if (want_splitk) {
      constexpr int32_t kMaxSplits = 80;
      const int32_t target = min(kMaxSplits, ceil_div(80, max(1, base_ctas)));
      const int32_t by_pages =
          min(kMaxSplits,
              max(1, ceil_div(max_rows_per_tile * d->topk_num_pages,
                              d->dcp_size * 2)));
      const size_t bytes_per_split =
          static_cast<size_t>(total_rows) * (256 * sizeof(__half) + sizeof(float));
      const int32_t by_ws =
          (bytes_per_split > 0)
              ? static_cast<int32_t>(
                    std::min<size_t>(static_cast<size_t>(kMaxSplits),
                                     rem_ws / bytes_per_split))
              : 1;
      num_splits = max(1, min(target, min(by_pages, by_ws)));
    }

    constexpr size_t kSmemBn64 = sizeof(DcpSparsePrefillD256Bm64Bn64Smem);
    if (num_splits == 1) {
      const dim3 grid(static_cast<uint32_t>(total_tiles),
                      static_cast<uint32_t>(d->num_kv_heads), 1u);
      dcp_sparse_hmma_d256_prefill_bn64_kernel<kCodec, false>
          <<<grid, 512, kSmemBn64, cu_stream>>>(
              q_ptr, d->k_cache, d->v_cache, d->k_scales, d->v_scales, u_pages,
              u_pblks, u_mask, u_cnt, d->seq_lens, d->query_start_loc,
              d->query_positions, out_u8, lse_u8, nullptr, nullptr, out_stride,
              lse_stride, d->num_tokens, u_stride, d->dcp_size, d->local_q_heads,
              d->num_kv_heads, d->block_size, 1, num_q_tiles, d->softmax_scale,
              d->is_causal);
      return check_kernel_launch("onecat_attn_dcp_paged_lse(sparse_hmma_bn64)");
    }

    __half* split_o = reinterpret_cast<__half*>(ws + meta_bytes);
    const size_t split_o_bytes =
        static_cast<size_t>(total_rows) * num_splits * 256 * sizeof(__half);
    float* split_lse = reinterpret_cast<float*>(ws + meta_bytes + split_o_bytes);
    const dim3 grid(static_cast<uint32_t>(total_tiles),
                    static_cast<uint32_t>(d->num_kv_heads),
                    static_cast<uint32_t>(num_splits));
    dcp_sparse_hmma_d256_prefill_bn64_kernel<kCodec, true>
        <<<grid, 512, kSmemBn64, cu_stream>>>(
            q_ptr, d->k_cache, d->v_cache, d->k_scales, d->v_scales,
            u_pages, u_pblks, u_mask, u_cnt, d->seq_lens, d->query_start_loc,
            d->query_positions, out_u8, lse_u8, split_o, split_lse, out_stride,
            lse_stride, d->num_tokens, u_stride, d->dcp_size, d->local_q_heads,
            d->num_kv_heads, d->block_size, num_splits, num_q_tiles,
            d->softmax_scale, d->is_causal);
    st = check_kernel_launch("onecat_attn_dcp_paged_lse(sparse_hmma_bn64_splitk)");
    if (st != ONECAT_OK) return st;

    if (out_split_o != nullptr && out_split_lse != nullptr &&
        out_num_splits != nullptr && d->dcp_size == 2 &&
        static_cast<int64_t>(d->num_tokens) * d->local_q_heads <= 384 &&
        num_splits <= 80) {
      *out_split_o = split_o;
      *out_split_lse = split_lse;
      *out_num_splits = num_splits;
      return ONECAT_OK;
    }

    const dim3 rgrid(static_cast<uint32_t>(total_rows));
    dcp_sparse_splitk_reduce_f16_d256_kernel<<<rgrid, 256, 0, cu_stream>>>(
        split_o, split_lse, out_u8, lse_u8, out_stride, lse_stride,
        d->num_tokens, d->dcp_size, d->local_q_heads, num_splits);
    return check_kernel_launch("onecat_attn_dcp_paged_lse(sparse_hmma_reduce)");
  }

  return ONECAT_ERR_UNSUPPORTED;
}

}  // namespace

OnecatStatus launch_dcp_sparse_hmma_d256(const OnecatDcpPagedLseDesc* d,
                                         int dev_id, cudaStream_t cu_stream,
                                         const void** out_split_o,
                                         const float** out_split_lse,
                                         int32_t* out_num_splits) {
  switch (d->kv_codec) {
    case ONECAT_KV_FP16:
      return launch_dcp_sparse_hmma_typed<ONECAT_KV_FP16>(
          d, dev_id, cu_stream, out_split_o, out_split_lse, out_num_splits);
    case ONECAT_KV_FP8_E4M3:
      return launch_dcp_sparse_hmma_typed<ONECAT_KV_FP8_E4M3>(
          d, dev_id, cu_stream, out_split_o, out_split_lse, out_num_splits);
    case ONECAT_KV_INT8_PER_TOKEN_HEAD:
      return launch_dcp_sparse_hmma_typed<ONECAT_KV_INT8_PER_TOKEN_HEAD>(
          d, dev_id, cu_stream, out_split_o, out_split_lse, out_num_splits);
    case ONECAT_KV_TQ4_NC:
      return launch_dcp_sparse_hmma_typed<ONECAT_KV_TQ4_NC>(
          d, dev_id, cu_stream, out_split_o, out_split_lse, out_num_splits);
    default:
      return ONECAT_ERR_UNSUPPORTED;
  }
}

}  // namespace onecat::dcp_detail
