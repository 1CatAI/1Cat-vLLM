// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Attention: Qwen4 C=1 M<=8 Union-Page HMMA884 Sparse
// Decode (Page16, D=256, FP16). Zero getenv, regs <= 128, LOCAL == 0 on SM70.

#include "qsa_common.cuh"

#include <atomic>

namespace {

__device__ unsigned g_qsa_sparse_h1_done[kQsaDenseMaxGroups];
__device__ unsigned g_qsa_sparse_h1_bar_arr[kQsaDenseMaxGroups];
__device__ unsigned g_qsa_sparse_h1_bar_epoch[kQsaDenseMaxGroups];

// ============================================================================
// 4. Qwen4 C=1 M<=8 Union-Page HMMA884 Sparse Decode (Page16, D=256, FP16)
//    Absorbed from v1.6.1 qsa_device_history_sm70.cu (qsa_sparse_m8_h1_tc):
//    - Deduplicates <=8 speculative tokens' topk pages into compact union list
//      (typical U ~ 145 unique pages vs 8*128 = 1024 -> 7x less KV traffic!)
//    - 2 unique page16s (32 KV tokens) per tile, 8-warp SplitD=8 HMMA884 +
//      32-SM CoopMerge + fused q_gate sigmoid -> ~25-32 us vs 106.7 us!
// ============================================================================

struct QsaSparseH1Args {
  const __half* q;
  const __half* kc;
  const __half* vc;
  const int32_t* block_table;
  const int32_t* seq_lens;
  const int32_t* query_positions;
  const __half* gate;
  const int32_t* u_pages;
  const uint8_t* u_mask;
  const int32_t* u_meta;  // [B, 3]: {U, t0, nt}
  __half* out;
  __half* ws_o;
  float* ws_ml;
  int64_t sq_row, sq_head, sk_block, sk_tok, sk_head, sv_block, sv_tok, sv_head;
  int64_t so_row, so_head, sg_row, sg_head;
  int32_t stab, T, B, HQ, HK, gqa_ratio, S, u_stride, min_sparse_kv_len, allow_coop;
  float scale_log2;
};

__device__ __forceinline__ void qs_fast_req_rows_warp(
    const int32_t* __restrict__ token_to_seq, int32_t nreq, int32_t num_tokens,
    int32_t req, int32_t lane, int32_t& t0, int32_t& nt) {
  if (nreq == 1) {
    t0 = 0;
    nt = num_tokens;
  } else if (num_tokens <= 32) {
    const bool match =
        (lane < num_tokens) && (__ldg(token_to_seq + lane) == req);
    const unsigned msk = __ballot_sync(0xffffffffu, match);
    nt = __popc(msk);
    t0 = nt > 0 ? (__ffs(msk) - 1) : 0;
  } else if (num_tokens <= 64) {
    const bool m0 = (__ldg(token_to_seq + lane) == req);
    const bool m1 =
        (32 + lane < num_tokens) && (__ldg(token_to_seq + 32 + lane) == req);
    const unsigned msk0 = __ballot_sync(0xffffffffu, m0);
    const unsigned msk1 = __ballot_sync(0xffffffffu, m1);
    nt = __popc(msk0) + __popc(msk1);
    t0 = (msk0 != 0u) ? (__ffs(msk0) - 1)
                      : (msk1 != 0u ? (31 + __ffs(msk1)) : 0);
  } else if (num_tokens <= 128) {
    int32_t first = -1, cnt = 0;
#pragma unroll
    for (int32_t b = 0; b < 4; ++b) {
      const int32_t idx = b * 32 + lane;
      const bool m = (idx < num_tokens) && (__ldg(token_to_seq + idx) == req);
      const unsigned msk = __ballot_sync(0xffffffffu, m);
      if (msk != 0u && first < 0) first = b * 32 + (__ffs(msk) - 1);
      cnt += __popc(msk);
    }
    t0 = cnt > 0 ? first : 0;
    nt = cnt;
  } else {
    int32_t first = -1, cnt = 0;
    for (int32_t base = 0; base < num_tokens; base += 32) {
      const int32_t idx = base + lane;
      const bool m = (idx < num_tokens) && (__ldg(token_to_seq + idx) == req);
      const unsigned msk = __ballot_sync(0xffffffffu, m);
      if (msk != 0u && first < 0) first = base + (__ffs(msk) - 1);
      cnt += __popc(msk);
    }
    t0 = cnt > 0 ? first : 0;
    nt = cnt;
  }
}

__device__ __forceinline__ void qs_write_gated_out4(const QsaSparseH1Args& a,
                                                    int32_t t, int32_t h,
                                                    int32_t c4, float4 num,
                                                    float inv_den) {
  float o0 = num.x * inv_den, o1 = num.y * inv_den;
  float o2 = num.z * inv_den, o3 = num.w * inv_den;
  if (a.gate != nullptr) {
    const __half* gp = a.gate + static_cast<int64_t>(t) * a.sg_row +
                       static_cast<int64_t>(h) * a.sg_head + c4;
    const uint2 gv = __ldg(reinterpret_cast<const uint2*>(gp));
    const half2 g01 = *reinterpret_cast<const half2*>(&gv.x);
    const half2 g23 = *reinterpret_cast<const half2*>(&gv.y);
    o0 = __half2float(__float2half_rn(o0)) / (1.0f + __expf(-__low2float(g01)));
    o1 = __half2float(__float2half_rn(o1)) / (1.0f + __expf(-__high2float(g01)));
    o2 = __half2float(__float2half_rn(o2)) / (1.0f + __expf(-__low2float(g23)));
    o3 = __half2float(__float2half_rn(o3)) / (1.0f + __expf(-__high2float(g23)));
  }
  const half2 h01 = __floats2half2_rn(o0, o1);
  const half2 h23 = __floats2half2_rn(o2, o3);
  uint2 out_u2;
  out_u2.x = *reinterpret_cast<const uint32_t*>(&h01);
  out_u2.y = *reinterpret_cast<const uint32_t*>(&h23);
  __half* out_p = a.out + static_cast<int64_t>(t) * a.so_row +
                  static_cast<int64_t>(h) * a.so_head + c4;
  *reinterpret_cast<uint2*>(out_p) = out_u2;
}

__global__ __launch_bounds__(256, 2) void qsa_topk_pages_union_m8_kernel(
    const int32_t* __restrict__ topk_pages,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ seq_lens, int32_t* __restrict__ u_pages,
    uint8_t* __restrict__ u_mask, int32_t* __restrict__ u_meta,
    int32_t num_seqs, int32_t num_tokens, int32_t topk_num_pages,
    int32_t max_blocks_per_seq, int32_t u_stride, int32_t min_sparse_kv_len) {
  constexpr int kHashCap = 4096;
  constexpr int kBitmaskMaxPages = kHashCap * 4;  // 16,384 pages (256K ctx)
  __shared__ int32_t s_ht_key[kHashCap];
  __shared__ uint32_t s_ht_mask[kHashCap];
  __shared__ int32_t s_u_cnt;
  __shared__ int32_t s_t0;
  __shared__ int32_t s_nt;

  const int32_t req = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  if (req >= num_seqs) return;

  if (tid < 32) {
    int32_t t0_v = 0, nt_v = 0;
    qs_fast_req_rows_warp(token_to_seq, num_seqs, num_tokens, req, lane, t0_v,
                          nt_v);
    if (lane == 0) {
      s_t0 = t0_v;
      s_nt = (nt_v <= 8) ? nt_v : 8;
    }
  }
  __syncthreads();

  const int32_t t0 = s_t0;
  const int32_t nt = s_nt;
  const int32_t seq_len = __ldg(seq_lens + req);
  if (nt <= 0 || (min_sparse_kv_len > 0 && seq_len <= min_sparse_kv_len)) {
    if (tid == 0) {
      u_meta[req * 3 + 0] = 0;
      u_meta[req * 3 + 1] = t0;
      u_meta[req * 3 + 2] = nt;
    }
    return;
  }

  const int32_t* const req_topk =
      topk_pages + static_cast<int64_t>(t0) * topk_num_pages;
  int32_t* const req_u_pages = u_pages + static_cast<int64_t>(req) * u_stride;
  uint8_t* const req_u_mask = u_mask + static_cast<int64_t>(req) * u_stride;
  const int32_t total = nt * topk_num_pages;

  // Fast direct bitmask union for active_pages <= 16,384 (up to 256K context at
  // block_size=16, fixing the 4096/4097 off-by-1 cliff at 64K): reuses existing
  // 16 KiB s_ht_mask (0 extra SMEM), zero hash probing, zero atomicCAS (~2 us!).
  const int32_t active_pages =
      (seq_len > 0) ? min(max_blocks_per_seq, (seq_len + 15) >> 4) : 0;
  if (active_pages <= kBitmaskMaxPages) {
    const int32_t num_words = (active_pages + 3) >> 2;
    for (int32_t w = tid; w < num_words; w += 256) {
      s_ht_mask[w] = 0u;
    }
    if (tid == 0) s_u_cnt = 0;
    __syncthreads();

    for (int32_t idx = tid; idx < total; idx += 256) {
      const int32_t r = idx / topk_num_pages;
      const int32_t lp = __ldg(req_topk + idx);
      if (lp >= 0 && lp < active_pages) {
        atomicOr(&s_ht_mask[lp >> 2], 1u << (((lp & 3) << 3) + r));
      }
    }
    __syncthreads();

    for (int32_t w_iter = 0; w_iter < num_words; w_iter += 256) {
      const int32_t w = w_iter + tid;
      const uint32_t v = (w < num_words) ? s_ht_mask[w] : 0u;
      int32_t n_nz = 0;
      if (v != 0u) {
        if (v & 0x000000ffu) ++n_nz;
        if (v & 0x0000ff00u) ++n_nz;
        if (v & 0x00ff0000u) ++n_nz;
        if (v & 0xff000000u) ++n_nz;
      }
      int32_t w_scan = n_nz;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int32_t prev = __shfl_up_sync(0xffffffffu, w_scan, off);
        if (lane >= off) w_scan += prev;
      }
      int32_t warp_base = 0;
      if (lane == 31 && w_scan > 0) {
        warp_base = atomicAdd(&s_u_cnt, w_scan);
      }
      warp_base = __shfl_sync(0xffffffffu, warp_base, 31);
      if (v != 0u) {
        int32_t pos = warp_base + w_scan - n_nz;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const uint32_t m = (v >> (b * 8)) & 0xffu;
          if (m != 0u && pos < u_stride) {
            req_u_pages[pos] = (w << 2) + b;
            req_u_mask[pos] = static_cast<uint8_t>(m);
            ++pos;
          }
        }
      }
    }
    __syncthreads();
    if (tid == 0) {
      u_meta[req * 3 + 0] = (s_u_cnt < u_stride) ? s_u_cnt : u_stride;
      u_meta[req * 3 + 1] = t0;
      u_meta[req * 3 + 2] = nt;
    }
    return;
  }

  for (int32_t i = tid; i < kHashCap; i += 256) {
    s_ht_key[i] = -1;
    s_ht_mask[i] = 0u;
  }
  __syncthreads();

  for (int32_t idx = tid; idx < total; idx += 256) {
    const int32_t r = idx / topk_num_pages;
    const int32_t lp = __ldg(req_topk + idx);
    if (lp < 0 || lp >= max_blocks_per_seq) continue;
    uint32_t slot =
        (static_cast<uint32_t>(lp) * 2654435761u) & (kHashCap - 1u);
    for (int probe = 0; probe < kHashCap; ++probe) {
      const int32_t cur = *reinterpret_cast<volatile int32_t*>(&s_ht_key[slot]);
      if (cur == lp) {
        atomicOr(&s_ht_mask[slot], 1u << r);
        break;
      }
      if (cur == -1) {
        const int32_t prev = atomicCAS(&s_ht_key[slot], -1, lp);
        if (prev == -1 || prev == lp) {
          atomicOr(&s_ht_mask[slot], 1u << r);
          break;
        }
      }
      slot = (slot + 1u) & (kHashCap - 1u);
    }
  }
  if (tid == 0) s_u_cnt = 0;
  __syncthreads();

  for (int32_t i = tid; i < kHashCap; i += 256) {
    const int32_t lp = s_ht_key[i];
    if (lp >= 0) {
      const int32_t pos = atomicAdd(&s_u_cnt, 1);
      if (pos < u_stride) {
        req_u_pages[pos] = lp;
        req_u_mask[pos] = static_cast<uint8_t>(s_ht_mask[i]);
      }
    }
  }
  __syncthreads();

  if (tid == 0) {
    u_meta[req * 3 + 0] = (s_u_cnt < u_stride) ? s_u_cnt : u_stride;
    u_meta[req * 3 + 1] = t0;
    u_meta[req * 3 + 2] = nt;
  }
}

struct __align__(16) QsaSparseH1M8W8Smem {
  union {
    __half kvs[kQsaDenseKT][kQsaDenseQLD];  // 16,896 B (2 pages = 32 KV toks)
    float os[8][kQsaDenseOLD];              //  8,320 B
  };
  union {
    float ss[8][8][kQsaDenseSLD];  // 9,216 B
    struct {
      float cw[kQsaDenseMaxSplits];
      float c_inv_den;
    };
  };
  __half ps[8][kQsaDenseKT];  // 512 B
  float m_r[8];
  float l_r[8];
  float al_r[8];
  int32_t tile_lp[2];
  uint8_t tile_msk[2];
  bool s_go;
};
static_assert(sizeof(QsaSparseH1M8W8Smem) <= 32768,
              "QsaSparseH1M8W8Smem must fit in 32 KiB for 2 CTAs/SM & 64K L1");

__global__ __launch_bounds__(256, 2) void qsa_sparse_m8_h1_page16_tc_kernel(
    QsaSparseH1Args a) {
  __shared__ QsaSparseH1M8W8Smem sm;

  // Grid: dim3(HQ, S, B) -> all Q heads of (req, split) co-launch & hit L2 on KV!
  const int32_t qh = static_cast<int32_t>(blockIdx.x);
  const int32_t split = static_cast<int32_t>(blockIdx.y);
  const int32_t req = static_cast<int32_t>(blockIdx.z);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t c8 = lane << 3;

  const int32_t seq_len = __ldg(a.seq_lens + req);
  if (a.min_sparse_kv_len > 0 && seq_len <= a.min_sparse_kv_len) {
    return;
  }

  const int32_t U = __ldg(a.u_meta + req * 3 + 0);
  const int32_t t0 = __ldg(a.u_meta + req * 3 + 1);
  const int32_t nt = __ldg(a.u_meta + req * 3 + 2);
  if (U <= 0 || seq_len <= 0 || nt <= 0) {
    if (split == 0 && warp < nt) {
      __half* out_p = a.out + static_cast<int64_t>(t0 + warp) * a.so_row +
                      static_cast<int64_t>(qh) * a.so_head + c8;
      *reinterpret_cast<uint4*>(out_p) = make_uint4(0u, 0u, 0u, 0u);
    }
    return;
  }

  const int32_t ntiles = (U + 1) >> 1;
  const int32_t active_splits = min(a.S, ntiles);
  if (split >= active_splits) return;

  const int32_t q_tiles = ntiles / active_splits;
  const int32_t rem_tiles = ntiles % active_splits;
  const int32_t t_beg = split * q_tiles + min(split, rem_tiles);
  const int32_t t_end = t_beg + q_tiles + (split < rem_tiles ? 1 : 0);
  const int32_t u0 = t_beg * 2;
  const int32_t u1 = min(U, t_end * 2);

  const int32_t kvh = (a.gqa_ratio == 4)
                          ? (qh >> 2)
                          : ((a.gqa_ratio == 8) ? (qh >> 3)
                                                : (qh / a.gqa_ratio));
  const int32_t group_idx = req * a.HQ + qh;
  const int32_t* bt = a.block_table + static_cast<int64_t>(req) * a.stab;
  const int32_t* u_pages_req = a.u_pages + static_cast<int64_t>(req) * a.u_stride;
  const uint8_t* u_mask_req = a.u_mask + static_cast<int64_t>(req) * a.u_stride;
  const int64_t k_head_off = static_cast<int64_t>(kvh) * a.sk_head;
  const int64_t v_head_off = static_cast<int64_t>(kvh) * a.sv_head;

  auto load_sparse_tile = [&](int32_t u_base, uint4 (&rk)[4], uint4 (&rv)[4],
                              int32_t& lp0, int32_t& lp1, uint8_t& mk0,
                              uint8_t& mk1) {
    lp0 = (u_base < u1) ? __ldg(u_pages_req + u_base) : -1;
    mk0 = (u_base < u1) ? __ldg(u_mask_req + u_base) : 0u;
    lp1 = (u_base + 1 < u1) ? __ldg(u_pages_req + u_base + 1) : -1;
    mk1 = (u_base + 1 < u1) ? __ldg(u_mask_req + u_base + 1) : 0u;
    const int64_t p0 =
        (lp0 >= 0 && lp0 < a.stab) ? static_cast<int64_t>(__ldg(bt + lp0)) : -1;
    const int64_t p1 =
        (lp1 >= 0 && lp1 < a.stab) ? static_cast<int64_t>(__ldg(bt + lp1)) : -1;
    const __half* k0_base =
        (p0 >= 0) ? (a.kc + p0 * a.sk_block + k_head_off + c8) : nullptr;
    const __half* v0_base =
        (p0 >= 0) ? (a.vc + p0 * a.sv_block + v_head_off + c8) : nullptr;
    const __half* k1_base =
        (p1 >= 0) ? (a.kc + p1 * a.sk_block + k_head_off + c8) : nullptr;
    const __half* v1_base =
        (p1 >= 0) ? (a.vc + p1 * a.sv_block + v_head_off + c8) : nullptr;
#pragma unroll
    for (int32_t g = 0; g < 4; ++g) {
      const int32_t off = (g & 1) * 8 + warp;
      const int32_t lp = (g < 2) ? lp0 : lp1;
      const int32_t key_pos = lp * 16 + off;
      const __half* kp = (g < 2) ? k0_base : k1_base;
      const __half* vp = (g < 2) ? v0_base : v1_base;
      if (lp >= 0 && kp != nullptr && key_pos < seq_len) {
        rk[g] = __ldg(reinterpret_cast<const uint4*>(kp + off * a.sk_tok));
        rv[g] = __ldg(reinterpret_cast<const uint4*>(vp + off * a.sv_tok));
      } else {
        rk[g] = make_uint4(0u, 0u, 0u, 0u);
        rv[g] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  uint4 rk_reg[4], rv_reg[4];
  int32_t cur_lp0 = -1, cur_lp1 = -1;
  uint8_t cur_mk0 = 0u, cur_mk1 = 0u;
  load_sparse_tile(u0, rk_reg, rv_reg, cur_lp0, cur_lp1, cur_mk0, cur_mk1);

  const int32_t quad = (lane >> 2) & 3;
  const int32_t in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int32_t d_off = warp * 32;

  uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 q2 = make_uint4(0u, 0u, 0u, 0u), q3 = make_uint4(0u, 0u, 0u, 0u);
  if (in_quad < nt) {
    const __half* qp = a.q + static_cast<int64_t>(t0 + in_quad) * a.sq_row +
                       static_cast<int64_t>(qh) * a.sq_head + d_off;
    q0 = __ldg(reinterpret_cast<const uint4*>(qp + 0));
    q1 = __ldg(reinterpret_cast<const uint4*>(qp + 8));
    q2 = __ldg(reinterpret_cast<const uint4*>(qp + 16));
    q3 = __ldg(reinterpret_cast<const uint4*>(qp + 24));
  }

  const int32_t raw_pos =
      (warp < nt) ? __ldg(a.query_positions + t0 + warp) : -1;
  const int32_t my_lim = (raw_pos < seq_len) ? raw_pos : (seq_len - 1);

  if (tid < 8) {
    sm.m_r[tid] = -1.0e20f;
    sm.l_r[tid] = 0.0f;
  }
  if (tid == 0) {
    sm.tile_lp[0] = cur_lp0;
    sm.tile_lp[1] = cur_lp1;
    sm.tile_msk[0] = cur_mk0;
    sm.tile_msk[1] = cur_mk1;
  }
#pragma unroll
  for (int32_t g = 0; g < 4; ++g) {
    *reinterpret_cast<uint4*>(&sm.kvs[g * 8 + warp][c8]) = rk_reg[g];
  }
  __syncthreads();

  float o_acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float o_acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const int32_t k_row = quad * 8 + in_quad;
  const int32_t r_even = ((lane & 16) >> 2) + (lane & 1);
  const int32_t v_col0 = d_off + (quad & 1) * 8 + ((lane & 16) >> 2);
  const int32_t v_col1 = v_col0 + 16;
  const int32_t kt_half = (quad >> 1) * 16;
  const int32_t v_k_sub = lane & 3;

  for (int32_t u_cur = u0; u_cur < u1; u_cur += 2) {
    const bool has_next = (u_cur + 2 < u1);

    const uint4 bk0 =
        *reinterpret_cast<const uint4*>(&sm.kvs[k_row][d_off + 0]);
    const uint4 bk1 =
        *reinterpret_cast<const uint4*>(&sm.kvs[k_row][d_off + 8]);
    const uint4 bk2 =
        *reinterpret_cast<const uint4*>(&sm.kvs[k_row][d_off + 16]);
    const uint4 bk3 =
        *reinterpret_cast<const uint4*>(&sm.kvs[k_row][d_off + 24]);
    float s_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    qsa_mma_m8n8k4_rc(s_acc, q0.x, q0.y, bk0.x, bk0.y);
    qsa_mma_m8n8k4_rc(s_acc, q0.z, q0.w, bk0.z, bk0.w);
    qsa_mma_m8n8k4_rc(s_acc, q1.x, q1.y, bk1.x, bk1.y);
    qsa_mma_m8n8k4_rc(s_acc, q1.z, q1.w, bk1.z, bk1.w);
    qsa_mma_m8n8k4_rc(s_acc, q2.x, q2.y, bk2.x, bk2.y);
    qsa_mma_m8n8k4_rc(s_acc, q2.z, q2.w, bk2.z, bk2.w);
    qsa_mma_m8n8k4_rc(s_acc, q3.x, q3.y, bk3.x, bk3.y);
    qsa_mma_m8n8k4_rc(s_acc, q3.z, q3.w, bk3.z, bk3.w);

#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t r = (i & 2) + ((lane & 16) >> 2) + (lane & 1);
      const int32_t c = quad * 8 + ((i & 1) | (lane & 2) | (i & 4));
      sm.ss[warp][r][c] = s_acc[i];
    }
    __syncthreads();

#pragma unroll
    for (int32_t g = 0; g < 4; ++g) {
      *reinterpret_cast<uint4*>(&sm.kvs[g * 8 + warp][c8]) = rv_reg[g];
    }
    int32_t nxt_lp0 = -1, nxt_lp1 = -1;
    uint8_t nxt_mk0 = 0u, nxt_mk1 = 0u;
    if (has_next) {
      load_sparse_tile(u_cur + 2, rk_reg, rv_reg, nxt_lp0, nxt_lp1, nxt_mk0,
                       nxt_mk1);
    }

    const int32_t p_in_t = lane >> 4;
    const int32_t lp = sm.tile_lp[p_in_t];
    const uint8_t mk = sm.tile_msk[p_in_t];
    const int32_t key_pos = lp * 16 + (lane & 15);
    const bool ok = (warp < nt) && (lp >= 0) && (key_pos < seq_len) &&
                    (key_pos <= my_lim) && (((mk >> warp) & 1u) != 0u);
    if (__any_sync(0xffffffffu, ok)) {
      const float sum_d = ((sm.ss[0][warp][lane] + sm.ss[1][warp][lane]) +
                           (sm.ss[2][warp][lane] + sm.ss[3][warp][lane])) +
                          ((sm.ss[4][warp][lane] + sm.ss[5][warp][lane]) +
                           (sm.ss[6][warp][lane] + sm.ss[7][warp][lane]));
      const float sc = ok ? (sum_d * a.scale_log2) : -1.0e20f;
      float mx = sc;
#pragma unroll
      for (int32_t o = 16; o > 0; o >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
      }
      const float m_old = sm.m_r[warp];
      const float m_new = fmaxf(m_old, mx);
      const float p_val =
          (ok && m_new > -1.0e19f) ? qsa_fast_exp2(sc - m_new) : 0.0f;
      sm.ps[warp][lane] = __float2half_rn(p_val);
      float sum_p = p_val;
#pragma unroll
      for (int32_t o = 16; o > 0; o >>= 1) {
        sum_p += __shfl_xor_sync(0xffffffffu, sum_p, o);
      }
      if (lane == 0) {
        const float alpha = (m_old > -1.0e19f && m_new > -1.0e19f)
                                ? qsa_fast_exp2(m_old - m_new)
                                : 0.0f;
        sm.l_r[warp] = sm.l_r[warp] * alpha + sum_p;
        sm.m_r[warp] = m_new;
        sm.al_r[warp] = alpha;
      }
    } else {
      sm.ps[warp][lane] = __float2half_rn(0.0f);
      if (lane == 0) sm.al_r[warp] = 1.0f;
    }
    __syncthreads();

    if (u_cur > u0) {
      const float a_even = sm.al_r[r_even];
      const float a_odd = sm.al_r[r_even + 2];
      o_acc0[0] *= a_even;
      o_acc0[1] *= a_even;
      o_acc0[4] *= a_even;
      o_acc0[5] *= a_even;
      o_acc0[2] *= a_odd;
      o_acc0[3] *= a_odd;
      o_acc0[6] *= a_odd;
      o_acc0[7] *= a_odd;
      o_acc1[0] *= a_even;
      o_acc1[1] *= a_even;
      o_acc1[4] *= a_even;
      o_acc1[5] *= a_even;
      o_acc1[2] *= a_odd;
      o_acc1[3] *= a_odd;
      o_acc1[6] *= a_odd;
      o_acc1[7] *= a_odd;
    }
#pragma unroll
    for (int32_t kt_sub = 0; kt_sub < 16; kt_sub += 4) {
      const int32_t kt_idx = kt_half + kt_sub;
      const uint2 pa = *reinterpret_cast<const uint2*>(&sm.ps[in_quad][kt_idx]);
      const uint2 vb0 =
          *reinterpret_cast<const uint2*>(&sm.kvs[kt_idx + v_k_sub][v_col0]);
      const uint2 vb1 =
          *reinterpret_cast<const uint2*>(&sm.kvs[kt_idx + v_k_sub][v_col1]);
      qsa_mma_m8n8k4_rr(o_acc0, pa.x, pa.y, vb0.x, vb0.y);
      qsa_mma_m8n8k4_rr(o_acc1, pa.x, pa.y, vb1.x, vb1.y);
    }
    if (has_next) {
      __syncthreads();
      if (tid == 0) {
        sm.tile_lp[0] = nxt_lp0;
        sm.tile_lp[1] = nxt_lp1;
        sm.tile_msk[0] = nxt_mk0;
        sm.tile_msk[1] = nxt_mk1;
      }
#pragma unroll
      for (int32_t g = 0; g < 4; ++g) {
        *reinterpret_cast<uint4*>(&sm.kvs[g * 8 + warp][c8]) = rk_reg[g];
      }
      __syncthreads();
    }
  }

#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    o_acc0[i] += __shfl_xor_sync(0xffffffffu, o_acc0[i], 8);
    o_acc1[i] += __shfl_xor_sync(0xffffffffu, o_acc1[i], 8);
  }
  __syncthreads();
  if (quad < 2) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t r = (i & 2) + ((lane & 16) >> 2) + (lane & 1);
      const int32_t c = d_off + quad * 8 + ((i & 1) | (lane & 2) | (i & 4));
      sm.os[r][c] = o_acc0[i];
      sm.os[r][c + 16] = o_acc1[i];
    }
  }
  __syncthreads();

  const int32_t c4_lo = lane << 2;
  const int32_t c4_hi = 128 + c4_lo;
  if (active_splits == 1) {
    if (warp < nt) {
      const float den = sm.l_r[warp];
      const float inv_den = den > 0.f ? (1.f / fmaxf(den, 1.0e-20f)) : 0.f;
      const float4 v_lo = *reinterpret_cast<const float4*>(&sm.os[warp][c4_lo]);
      const float4 v_hi = *reinterpret_cast<const float4*>(&sm.os[warp][c4_hi]);
      qs_write_gated_out4(a, t0 + warp, qh, c4_lo, v_lo, inv_den);
      qs_write_gated_out4(a, t0 + warp, qh, c4_hi, v_hi, inv_den);
    }
    return;
  }

  uint4* const wo_split_u4 = reinterpret_cast<uint4*>(
      a.ws_o +
      (static_cast<int64_t>(group_idx) * a.S + split) * (8 * kQsaDenseD));
  if (warp < nt) {
    const float den = sm.l_r[warp];
    if (den > 0.f) {
      const float inv_l = 1.f / fmaxf(den, 1.0e-24f);
      const float4 vl = *reinterpret_cast<const float4*>(&sm.os[warp][c8]);
      const float4 vh = *reinterpret_cast<const float4*>(&sm.os[warp][c8 + 4]);
      const half2 h01 = __floats2half2_rn(vl.x * inv_l, vl.y * inv_l);
      const half2 h23 = __floats2half2_rn(vl.z * inv_l, vl.w * inv_l);
      const half2 h45 = __floats2half2_rn(vh.x * inv_l, vh.y * inv_l);
      const half2 h67 = __floats2half2_rn(vh.z * inv_l, vh.w * inv_l);
      const uint4 out_u4 = make_uint4(
          *reinterpret_cast<const unsigned*>(&h01),
          *reinterpret_cast<const unsigned*>(&h23),
          *reinterpret_cast<const unsigned*>(&h45),
          *reinterpret_cast<const unsigned*>(&h67));
      qd_stcg_u4(wo_split_u4 + warp * 32 + lane, out_u4);
    }
  }
  if (tid < nt) {
    float2* bml = reinterpret_cast<float2*>(a.ws_ml) +
                  (static_cast<int64_t>(group_idx) * 8 + tid) * a.S;
    qd_stcg_f2(bml + split, make_float2(sm.m_r[tid], sm.l_r[tid]));
  }
  __threadfence();
  __syncthreads();

  if (a.allow_coop && active_splits >= 7) {
    const bool half_d_mode = (active_splits >= 16);
    const int32_t merge_jobs = half_d_mode ? (nt * 2) : nt;
    if (tid == 0) {
      unsigned cur_ep, prev;
      asm volatile(
          "ld.acquire.gpu.global.u32 %0, [%2];\n\t"
          "atom.acq_rel.gpu.global.add.u32 %1, [%3], 1;"
          : "=r"(cur_ep), "=r"(prev)
          : "l"(&g_qsa_sparse_h1_bar_epoch[group_idx]),
            "l"(&g_qsa_sparse_h1_bar_arr[group_idx])
          : "memory");
      if (prev == static_cast<unsigned>(active_splits - 1)) {
        asm volatile(
            "st.global.cg.u32 [%0], 0;\n\t"
            "st.release.gpu.global.u32 [%1], %2;"
            :
            : "l"(&g_qsa_sparse_h1_bar_arr[group_idx]),
              "l"(&g_qsa_sparse_h1_bar_epoch[group_idx]), "r"(cur_ep + 1u)
            : "memory");
        sm.s_go = (split < merge_jobs);
      } else if (split < merge_jobs) {
        const long long t_start = clock64();
        unsigned ep_now;
        do {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                       : "=r"(ep_now)
                       : "l"(&g_qsa_sparse_h1_bar_epoch[group_idx])
                       : "memory");
          if (clock64() - t_start > 4000000000LL) __trap();
        } while (ep_now == cur_ep);
        sm.s_go = true;
      } else {
        sm.s_go = false;
      }
    }
    __syncthreads();
    if (!sm.s_go) return;

    const int32_t sw = tid >> 5;
    if (half_d_mode) {
      const int32_t r = split >> 1;
      const int32_t half_d = split & 1;
      const int32_t c4_d = half_d * 128 + (lane << 2);
      if (warp == 0) {
        const float2* bml =
            reinterpret_cast<const float2*>(a.ws_ml) +
            (static_cast<int64_t>(group_idx) * 8 + r) * a.S;
        const float2 ml0 = (lane < active_splits) ? qd_ldcg_f2(bml + lane)
                                                  : make_float2(-1.0e30f, 0.f);
        const float2 ml1 = (32 + lane < active_splits)
                               ? qd_ldcg_f2(bml + 32 + lane)
                               : make_float2(-1.0e30f, 0.f);
        float M = fmaxf((ml0.y > 0.f) ? ml0.x : -1.0e30f,
                        (ml1.y > 0.f) ? ml1.x : -1.0e30f);
#pragma unroll
        for (int32_t o = 16; o > 0; o >>= 1) {
          M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
        }
        const float w0 =
            (ml0.y > 0.f) ? (qsa_fast_exp2(ml0.x - M) * ml0.y) : 0.f;
        const float w1 =
            (ml1.y > 0.f) ? (qsa_fast_exp2(ml1.x - M) * ml1.y) : 0.f;
        sm.cw[lane] = w0;
        sm.cw[32 + lane] = w1;
        float den = w0 + w1;
#pragma unroll
        for (int32_t o = 16; o > 0; o >>= 1) {
          den += __shfl_xor_sync(0xffffffffu, den, o);
        }
        if (lane == 0) {
          sm.c_inv_den = den > 0.f ? (1.f / fmaxf(den, 1.0e-20f)) : 0.f;
        }
      }
      __syncthreads();

      const uint2* row_u2 = reinterpret_cast<const uint2*>(
          a.ws_o + static_cast<int64_t>(group_idx) * a.S * (8 * kQsaDenseD) +
          r * kQsaDenseD + c4_d);
      constexpr int32_t kStrideU2 = 8 * 64;
      float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int32_t s = sw; s < active_splits; s += 8) {
        const float w = sm.cw[s];
        if (w > 0.f) {
          const uint2 v = qd_ldcg_u2(row_u2 + s * kStrideU2);
          const float2 f01 =
              __half22float2(*reinterpret_cast<const half2*>(&v.x));
          const float2 f23 =
              __half22float2(*reinterpret_cast<const half2*>(&v.y));
          acc.x = fmaf(w, f01.x, acc.x);
          acc.y = fmaf(w, f01.y, acc.y);
          acc.z = fmaf(w, f23.x, acc.z);
          acc.w = fmaf(w, f23.y, acc.w);
        }
      }
      *reinterpret_cast<float4*>(&sm.os[sw][lane << 2]) = acc;
      __syncthreads();

      if (sw == 0) {
        const float4 l1 = *reinterpret_cast<const float4*>(&sm.os[1][lane << 2]);
        const float4 l2 = *reinterpret_cast<const float4*>(&sm.os[2][lane << 2]);
        const float4 l3 = *reinterpret_cast<const float4*>(&sm.os[3][lane << 2]);
        const float4 l4 = *reinterpret_cast<const float4*>(&sm.os[4][lane << 2]);
        const float4 l5 = *reinterpret_cast<const float4*>(&sm.os[5][lane << 2]);
        const float4 l6 = *reinterpret_cast<const float4*>(&sm.os[6][lane << 2]);
        const float4 l7 = *reinterpret_cast<const float4*>(&sm.os[7][lane << 2]);
        const float4 sum_v = make_float4(
            ((acc.x + l1.x) + (l2.x + l3.x)) + ((l4.x + l5.x) + (l6.x + l7.x)),
            ((acc.y + l1.y) + (l2.y + l3.y)) + ((l4.y + l5.y) + (l6.y + l7.y)),
            ((acc.z + l1.z) + (l2.z + l3.z)) + ((l4.z + l5.z) + (l6.z + l7.z)),
            ((acc.w + l1.w) + (l2.w + l3.w)) + ((l4.w + l5.w) + (l6.w + l7.w)));
        qs_write_gated_out4(a, t0 + r, qh, c4_d, sum_v, sm.c_inv_den);
      }
      return;
    }

    constexpr int32_t kStrideU4 = 8 * 32;
    for (int32_t r = split; r < nt; r += active_splits) {
      if (warp == 0) {
        const float2* bml =
            reinterpret_cast<const float2*>(a.ws_ml) +
            (static_cast<int64_t>(group_idx) * 8 + r) * a.S;
        const float2 ml0 = (lane < active_splits) ? qd_ldcg_f2(bml + lane)
                                                  : make_float2(-1.0e30f, 0.f);
        const float2 ml1 = (32 + lane < active_splits)
                               ? qd_ldcg_f2(bml + 32 + lane)
                               : make_float2(-1.0e30f, 0.f);
        float M = fmaxf((ml0.y > 0.f) ? ml0.x : -1.0e30f,
                        (ml1.y > 0.f) ? ml1.x : -1.0e30f);
#pragma unroll
        for (int32_t o = 16; o > 0; o >>= 1) {
          M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
        }
        const float w0 =
            (ml0.y > 0.f) ? (qsa_fast_exp2(ml0.x - M) * ml0.y) : 0.f;
        const float w1 =
            (ml1.y > 0.f) ? (qsa_fast_exp2(ml1.x - M) * ml1.y) : 0.f;
        sm.cw[lane] = w0;
        sm.cw[32 + lane] = w1;
        float den = w0 + w1;
#pragma unroll
        for (int32_t o = 16; o > 0; o >>= 1) {
          den += __shfl_xor_sync(0xffffffffu, den, o);
        }
        if (lane == 0) {
          sm.c_inv_den = den > 0.f ? (1.f / fmaxf(den, 1.0e-20f)) : 0.f;
        }
      }
      __syncthreads();

      const uint4* row_u4 = reinterpret_cast<const uint4*>(
          a.ws_o + static_cast<int64_t>(group_idx) * a.S * (8 * kQsaDenseD) +
          r * kQsaDenseD + c8);
      float4 acc_lo = make_float4(0.f, 0.f, 0.f, 0.f);
      float4 acc_hi = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int32_t s = sw; s < active_splits; s += 8) {
        const float w = sm.cw[s];
        if (w > 0.f) {
          const uint4 v = qd_ldcg_u4(row_u4 + s * kStrideU4);
          const float2 f01 =
              __half22float2(*reinterpret_cast<const half2*>(&v.x));
          const float2 f23 =
              __half22float2(*reinterpret_cast<const half2*>(&v.y));
          const float2 f45 =
              __half22float2(*reinterpret_cast<const half2*>(&v.z));
          const float2 f67 =
              __half22float2(*reinterpret_cast<const half2*>(&v.w));
          acc_lo.x = fmaf(w, f01.x, acc_lo.x);
          acc_lo.y = fmaf(w, f01.y, acc_lo.y);
          acc_lo.z = fmaf(w, f23.x, acc_lo.z);
          acc_lo.w = fmaf(w, f23.y, acc_lo.w);
          acc_hi.x = fmaf(w, f45.x, acc_hi.x);
          acc_hi.y = fmaf(w, f45.y, acc_hi.y);
          acc_hi.z = fmaf(w, f67.x, acc_hi.z);
          acc_hi.w = fmaf(w, f67.y, acc_hi.w);
        }
      }
      *reinterpret_cast<float4*>(&sm.os[sw][c8]) = acc_lo;
      *reinterpret_cast<float4*>(&sm.os[sw][c8 + 4]) = acc_hi;
      __syncthreads();

      if (sw == 0) {
        const float4 l1 = *reinterpret_cast<const float4*>(&sm.os[1][c8]);
        const float4 l2 = *reinterpret_cast<const float4*>(&sm.os[2][c8]);
        const float4 l3 = *reinterpret_cast<const float4*>(&sm.os[3][c8]);
        const float4 l4 = *reinterpret_cast<const float4*>(&sm.os[4][c8]);
        const float4 l5 = *reinterpret_cast<const float4*>(&sm.os[5][c8]);
        const float4 l6 = *reinterpret_cast<const float4*>(&sm.os[6][c8]);
        const float4 l7 = *reinterpret_cast<const float4*>(&sm.os[7][c8]);
        const float4 sum_lo = make_float4(
            ((acc_lo.x + l1.x) + (l2.x + l3.x)) +
                ((l4.x + l5.x) + (l6.x + l7.x)),
            ((acc_lo.y + l1.y) + (l2.y + l3.y)) +
                ((l4.y + l5.y) + (l6.y + l7.y)),
            ((acc_lo.z + l1.z) + (l2.z + l3.z)) +
                ((l4.z + l5.z) + (l6.z + l7.z)),
            ((acc_lo.w + l1.w) + (l2.w + l3.w)) +
                ((l4.w + l5.w) + (l6.w + l7.w)));
        const float4 h1 = *reinterpret_cast<const float4*>(&sm.os[1][c8 + 4]);
        const float4 h2 = *reinterpret_cast<const float4*>(&sm.os[2][c8 + 4]);
        const float4 h3 = *reinterpret_cast<const float4*>(&sm.os[3][c8 + 4]);
        const float4 h4 = *reinterpret_cast<const float4*>(&sm.os[4][c8 + 4]);
        const float4 h5 = *reinterpret_cast<const float4*>(&sm.os[5][c8 + 4]);
        const float4 h6 = *reinterpret_cast<const float4*>(&sm.os[6][c8 + 4]);
        const float4 h7 = *reinterpret_cast<const float4*>(&sm.os[7][c8 + 4]);
        const float4 sum_hi = make_float4(
            ((acc_hi.x + h1.x) + (h2.x + h3.x)) +
                ((h4.x + h5.x) + (h6.x + h7.x)),
            ((acc_hi.y + h1.y) + (h2.y + h3.y)) +
                ((h4.y + h5.y) + (h6.y + h7.y)),
            ((acc_hi.z + h1.z) + (h2.z + h3.z)) +
                ((h4.z + h5.z) + (h6.z + h7.z)),
            ((acc_hi.w + h1.w) + (h2.w + h3.w)) +
                ((h4.w + h5.w) + (h6.w + h7.w)));
        qs_write_gated_out4(a, t0 + r, qh, c8, sum_lo, sm.c_inv_den);
        qs_write_gated_out4(a, t0 + r, qh, c8 + 4, sum_hi, sm.c_inv_den);
      }
      if (r + active_splits < nt) __syncthreads();
    }
    return;
  }

  // Single-last-CTA merge (zero spin-wait; deadlock-free on any SM count for 2 <= active_splits <= 32).
  if (tid == 0) {
    unsigned prev;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(prev)
                 : "l"(&g_qsa_sparse_h1_done[group_idx])
                 : "memory");
    const bool last = (prev == static_cast<unsigned>(active_splits - 1));
    sm.s_go = last;
    if (last) {
      asm volatile("st.global.cg.u32 [%0], 0;"
                   :
                   : "l"(&g_qsa_sparse_h1_done[group_idx])
                   : "memory");
    }
  }
  __syncthreads();
  if (!sm.s_go) return;
  __threadfence();

  if (warp < nt) {
    constexpr int32_t kStrideU4 = 8 * 32;
    const float2* bml =
        reinterpret_cast<const float2*>(a.ws_ml) +
        (static_cast<int64_t>(group_idx) * 8 + warp) * a.S;
    const float2 ml = (lane < active_splits) ? qd_ldcg_f2(bml + lane)
                                             : make_float2(-1.0e30f, 0.f);
    float M = (ml.y > 0.f) ? ml.x : -1.0e30f;
#pragma unroll
    for (int32_t o = 16; o > 0; o >>= 1) {
      M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
    }
    const float my_w = (ml.y > 0.f) ? (qsa_fast_exp2(ml.x - M) * ml.y) : 0.f;
    float den = my_w;
#pragma unroll
    for (int32_t o = 16; o > 0; o >>= 1) {
      den += __shfl_xor_sync(0xffffffffu, den, o);
    }
    const float inv_den = den > 0.f ? (1.f / fmaxf(den, 1.0e-20f)) : 0.f;
    const uint4* row_u4 = reinterpret_cast<const uint4*>(
        a.ws_o + static_cast<int64_t>(group_idx) * a.S * (8 * kQsaDenseD) +
        warp * kQsaDenseD + c8);
    float4 acc_lo = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 acc_hi = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int32_t s = 0; s < active_splits; ++s) {
      const float sw = __shfl_sync(0xffffffffu, my_w, s);
      if (sw > 0.f) {
        const uint4 v = qd_ldcg_u4(row_u4 + s * kStrideU4);
        const float2 f01 =
            __half22float2(*reinterpret_cast<const half2*>(&v.x));
        const float2 f23 =
            __half22float2(*reinterpret_cast<const half2*>(&v.y));
        const float2 f45 =
            __half22float2(*reinterpret_cast<const half2*>(&v.z));
        const float2 f67 =
            __half22float2(*reinterpret_cast<const half2*>(&v.w));
        acc_lo.x = fmaf(sw, f01.x, acc_lo.x);
        acc_lo.y = fmaf(sw, f01.y, acc_lo.y);
        acc_lo.z = fmaf(sw, f23.x, acc_lo.z);
        acc_lo.w = fmaf(sw, f23.y, acc_lo.w);
        acc_hi.x = fmaf(sw, f45.x, acc_hi.x);
        acc_hi.y = fmaf(sw, f45.y, acc_hi.y);
        acc_hi.z = fmaf(sw, f67.x, acc_hi.z);
        acc_hi.w = fmaf(sw, f67.y, acc_hi.w);
      }
    }
    qs_write_gated_out4(a, t0 + warp, qh, c8, acc_lo, inv_den);
    qs_write_gated_out4(a, t0 + warp, qh, c8 + 4, acc_hi, inv_den);
  }
}


}  // namespace

// ============================================================================
// Public C ABI Export
// ============================================================================

extern "C" {

OnecatStatus onecat_qsa_sparse_decode_gated(
    OnecatSession sess, const OnecatQsaSparseAttnDesc* desc, const void* q_gate,
    int32_t min_sparse_kv_len, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_qsa_sparse_decode_gated: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_seqs == 0 || desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  if (desc->head_dim != 256 || desc->block_size != 16 ||
      desc->kv_codec != ONECAT_KV_FP16 || desc->num_q_heads <= 0 ||
      desc->num_kv_heads <= 0 ||
      (desc->num_q_heads % (desc->num_kv_heads * 4)) != 0) {
    onecat::detail::set_last_error(
        "onecat_qsa_sparse_decode_gated: requires D=256 FP16 page16 gqa%4==0");
    return ONECAT_ERR_UNSUPPORTED;
  }

  const int target_dev = (sess != nullptr)
                             ? onecat::detail::unwrap_device(sess)
                             : onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(target_dev);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_qsa_sparse_decode_gated");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  // Fast Batched B=1..64, M_per_req<=8 Union-Page HMMA884 Sparse Decode
  // (deduplicates <=8 spec tokens per request -> ~7x less KV traffic across
  // C1..C64; B<=16 uses CoopMerge <=128 CTAs; B=32..64 uses eff_splits=1 with zero barrier).
  const int32_t total_groups = desc->num_seqs * desc->num_q_heads;
  if (desc->num_seqs >= 1 && desc->num_seqs <= 64 &&
      desc->num_tokens <= desc->num_seqs * 8 &&
      (desc->num_q_heads % (desc->num_kv_heads * 4)) == 0 &&
      total_groups <= kQsaDenseMaxGroups && desc->topk_num_pages > 0 &&
      desc->topk_num_pages <= 256 && desc->workspace != nullptr) {
    const int32_t max_rows_per_seq =
        (desc->num_seqs == 1) ? desc->num_tokens : 8;
    const int32_t u_stride = max_rows_per_seq * desc->topk_num_pages;
    // Mini-PD v2 Green Context deadlock safety:
    // - B=1, HQ<=4 (Qwen4-35B): 64 CTAs (S=16 -> 32 SMs @ 2 CTAs/SM, half_d CoopMerge).
    // - B=1, HQ>=5 (Flash-Next): <=78 CTAs (S=13 -> 39 SMs <= 40 SMs @ 2 CTAs/SM, CoopMerge).
    // - B>=2: keep full 128-CTA Split-K parallelism on MainOnly while using zero-spin-wait
    //   single-last-CTA merge whenever grid > 64 CTAs so any >=32-SM Green Context is 100% safe.
    int32_t eff_splits = (desc->num_seqs == 1)
                             ? (((desc->num_q_heads <= 4) ? 64 : 80) /
                                desc->num_q_heads)
                             : (128 / total_groups);
    if (eff_splits > kQsaDenseMaxSplits) eff_splits = kQsaDenseMaxSplits;
    if (eff_splits < 1) eff_splits = 1;
    const size_t total_u_elems =
        static_cast<size_t>(desc->num_seqs) * static_cast<size_t>(u_stride);
    const size_t u_pages_bytes =
        ((total_u_elems * sizeof(int32_t) + 255u) & ~size_t(255));
    const size_t u_mask_bytes =
        ((total_u_elems * sizeof(uint8_t) + 255u) & ~size_t(255));
    const size_t u_meta_bytes =
        ((static_cast<size_t>(desc->num_seqs) * 3u * sizeof(int32_t) + 255u) &
         ~size_t(255));
    const size_t meta_bytes = u_pages_bytes + u_mask_bytes + u_meta_bytes;
    const size_t per_split_bytes =
        static_cast<size_t>(total_groups) *
        (8u * kQsaDenseD * sizeof(__half) + 8u * 2u * sizeof(float));
    while (eff_splits > 1 &&
           meta_bytes + static_cast<size_t>(eff_splits) * per_split_bytes +
                   512u >
               desc->workspace_bytes) {
      eff_splits >>= 1;
    }
    if (meta_bytes + static_cast<size_t>(eff_splits) * per_split_bytes + 512u <=
        desc->workspace_bytes) {
      static std::atomic<uint32_t> s_sparse_h1_mask{0u};
      const uint32_t dev_bit =
          (target_dev >= 0 && target_dev < 32) ? (1u << target_dev) : 0u;
      if (dev_bit != 0u &&
          (s_sparse_h1_mask.load(std::memory_order_acquire) & dev_bit) == 0u) {
        // 64 KiB SMEM + 64 KiB L1 -> guarantees 2 CTAs/SM for CoopMerge (160
        // resident CTAs) while maximizing L1 cache for KV reads!
        if (cudaFuncSetAttribute(qsa_sparse_m8_h1_page16_tc_kernel,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 66) == cudaSuccess) {
          s_sparse_h1_mask.fetch_or(dev_bit, std::memory_order_release);
        }
      }
      auto* base = static_cast<uint8_t*>(desc->workspace);
      int32_t* u_pages = reinterpret_cast<int32_t*>(base);
      uint8_t* u_mask = base + u_pages_bytes;
      int32_t* u_meta =
          reinterpret_cast<int32_t*>(base + u_pages_bytes + u_mask_bytes);
      const size_t ws_o_bytes =
          ((static_cast<size_t>(total_groups) * eff_splits * 8u * kQsaDenseD *
                sizeof(__half) +
            255u) &
           ~size_t(255));
      __half* ws_o = reinterpret_cast<__half*>(base + meta_bytes);
      float* ws_ml = reinterpret_cast<float*>(base + meta_bytes + ws_o_bytes);

      qsa_topk_pages_union_m8_kernel<<<static_cast<unsigned int>(desc->num_seqs),
                                       256, 0, cu_stream>>>(
          desc->topk_pages, desc->token_to_seq, desc->seq_lens, u_pages, u_mask,
          u_meta, desc->num_seqs, desc->num_tokens, desc->topk_num_pages,
          desc->max_blocks_per_seq, u_stride, min_sparse_kv_len);
      OnecatStatus st_u = onecat::detail::check_cuda(
          cudaGetLastError(), "onecat_qsa_sparse_decode_gated(union_m8)");
      if (st_u != ONECAT_OK) return st_u;

      QsaSparseH1Args a{};
      a.q = static_cast<const __half*>(desc->q);
      a.kc = static_cast<const __half*>(desc->k_cache);
      a.vc = static_cast<const __half*>(desc->v_cache);
      a.block_table = desc->block_table;
      a.seq_lens = desc->seq_lens;
      a.query_positions = desc->query_positions;
      a.gate = static_cast<const __half*>(q_gate);
      a.u_pages = u_pages;
      a.u_mask = u_mask;
      a.u_meta = u_meta;
      a.out = static_cast<__half*>(desc->output);
      a.ws_o = ws_o;
      a.ws_ml = ws_ml;
      a.sq_head = kQsaDenseD;
      a.sq_row = static_cast<int64_t>(desc->num_q_heads) * kQsaDenseD;
      a.sk_head = kQsaDenseD;
      a.sk_tok = static_cast<int64_t>(desc->num_kv_heads) * kQsaDenseD;
      a.sk_block = static_cast<int64_t>(desc->block_size) * a.sk_tok;
      a.sv_head = kQsaDenseD;
      a.sv_tok = a.sk_tok;
      a.sv_block = a.sk_block;
      a.so_head = kQsaDenseD;
      a.so_row = a.sq_row;
      a.sg_head = kQsaDenseD;
      a.sg_row = a.sq_row;
      a.stab = desc->max_blocks_per_seq;
      a.T = desc->num_tokens;
      a.B = desc->num_seqs;
      a.HQ = desc->num_q_heads;
      a.HK = desc->num_kv_heads;
      a.gqa_ratio = desc->num_q_heads / desc->num_kv_heads;
      a.S = eff_splits;
      a.u_stride = u_stride;
      a.min_sparse_kv_len = min_sparse_kv_len;
      const int32_t coop_cta_budget =
          (desc->num_seqs == 1 && desc->num_q_heads > 4) ? 80 : 64;
      a.allow_coop = (total_groups * eff_splits <= coop_cta_budget) ? 1 : 0;
      a.scale_log2 = desc->softmax_scale * 1.4426950408889634074f;

      const dim3 grid_tc(static_cast<unsigned int>(desc->num_q_heads),
                         static_cast<unsigned int>(eff_splits),
                         static_cast<unsigned int>(desc->num_seqs));
      qsa_sparse_m8_h1_page16_tc_kernel<<<grid_tc, 256, 0, cu_stream>>>(a);
      return onecat::detail::check_cuda(
          cudaGetLastError(), "onecat_qsa_sparse_decode_gated(m8_h1_tc)");
    }
  }

  return onecat::qsa_detail::launch_qsa_sparse_decode_gated_page16_fallback(
      desc, q_gate, min_sparse_kv_len, cu_stream);
}

}  // extern "C"
