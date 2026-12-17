// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Attention: QSA Dense G=4 & H=1 M<=8 Split-K Decode.
// Zero getenv, regs <= 128, LOCAL == 0 on SM70.

#include "qsa_common.cuh"

#include <atomic>

namespace {

// ============================================================================
// 1A-3. SOTA Volta SM70 QSA Dense G=4 M<=8 Split-K Decode (absorbed from
//       v1.6.1 qsa_dense_sm70.cu: qsa_dense_g4_m8_w8_kernel)
//       - Packs 4 Q heads x <=8 verify tokens = 32 Q rows per CTA (1.0x KV!)
//       - Runtime-gated on seq_lens[req] <= max_dense_kv_len (CUDA-Graph safe!)
//       - Optional fused q_gate sigmoid epilogue, regs <= 128, LOCAL == 0!
// ============================================================================

__device__ unsigned g_qsa_dense_g4_done[kQsaDenseMaxGroups];
__device__ unsigned g_qsa_dense_h1_done[kQsaDenseMaxGroups];
__device__ unsigned g_qsa_dense_h1_bar_arr[kQsaDenseMaxGroups];
__device__ unsigned g_qsa_dense_h1_bar_epoch[kQsaDenseMaxGroups];

struct QsaDenseG4Args {
  const __half* q;
  const __half* kc;
  const __half* vc;
  const int32_t* block_table;
  const int32_t* token_to_seq;
  const int32_t* seq_lens;
  const int32_t* query_positions;
  const __half* gate;
  __half* out;
  __half* ws_o;
  float* ws_ml;
  int64_t sq_row, sq_head, sk_block, sk_tok, sk_head, sv_block, sv_tok, sv_head;
  int64_t so_row, so_head, sg_row, sg_head;
  int32_t stab, T, HQ, HK, gqa_ratio, g4_per_kv, BS, S, max_dense_kv_len;
  float scale_log2;
};


__device__ __forceinline__ void qd_fast_req_rows_warp(const QsaDenseG4Args& a,
                                                      int32_t nreq, int32_t req,
                                                      int32_t lane, int32_t& t0,
                                                      int32_t& nt) {
  if (nreq == 1) {
    t0 = 0;
    nt = a.T;
  } else if (a.T <= 32) {
    const bool match = (lane < a.T) && (__ldg(a.token_to_seq + lane) == req);
    const unsigned msk = __ballot_sync(0xffffffffu, match);
    nt = __popc(msk);
    t0 = nt > 0 ? (__ffs(msk) - 1) : 0;
  } else if (a.T <= 64) {
    const bool m0 = (__ldg(a.token_to_seq + lane) == req);
    const bool m1 =
        (32 + lane < a.T) && (__ldg(a.token_to_seq + 32 + lane) == req);
    const unsigned msk0 = __ballot_sync(0xffffffffu, m0);
    const unsigned msk1 = __ballot_sync(0xffffffffu, m1);
    nt = __popc(msk0) + __popc(msk1);
    t0 = (msk0 != 0u) ? (__ffs(msk0) - 1)
                      : (msk1 != 0u ? (31 + __ffs(msk1)) : 0);
  } else if (a.T <= 128) {
    int32_t first = -1, cnt = 0;
#pragma unroll
    for (int32_t b = 0; b < 4; ++b) {
      const int32_t idx = b * 32 + lane;
      const bool m = (idx < a.T) && (__ldg(a.token_to_seq + idx) == req);
      const unsigned msk = __ballot_sync(0xffffffffu, m);
      if (msk != 0u && first < 0) first = b * 32 + (__ffs(msk) - 1);
      cnt += __popc(msk);
    }
    t0 = cnt > 0 ? first : 0;
    nt = cnt;
  } else {
    int32_t first = -1, cnt = 0;
    for (int32_t base = 0; base < a.T; base += 32) {
      const int32_t idx = base + lane;
      const bool m = (idx < a.T) && (__ldg(a.token_to_seq + idx) == req);
      const unsigned msk = __ballot_sync(0xffffffffu, m);
      if (msk != 0u && first < 0) first = base + (__ffs(msk) - 1);
      cnt += __popc(msk);
    }
    t0 = cnt > 0 ? first : 0;
    nt = cnt;
  }
}

__device__ __forceinline__ void qd_write_gated_out4(const QsaDenseG4Args& a,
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


struct __align__(16) QsaDenseH1M8W8Smem {
  union {
    __half kvs[kQsaDenseKT][kQsaDenseQLD];  // 16,896 B (K in P1, V in P3)
    float os[8][kQsaDenseOLD];              //  8,320 B (epilogue / coop merge)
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
  bool s_go;
};
static_assert(sizeof(QsaDenseH1M8W8Smem) <= 32768,
              "QsaDenseH1M8W8Smem must fit in 32 KiB for 2 CTAs/SM & 64K L1");

// 1-Q-head-per-CTA Split-K + 32-SM CoopMerge kernel for C=1 (nreq == 1):
// Register-resident Q, 8-warp SplitD=8 Q@K^T, 4x more CTAs on V100 (48 CTAs @
// seq=384), FP16 ws_o, 32-SM distributed cooperative merge (~10-12 us vs 40 us).
__global__ __launch_bounds__(256, 2) void qsa_dense_h1_m8_w8_kernel(
    QsaDenseG4Args a, int32_t nreq) {
  __shared__ QsaDenseH1M8W8Smem sm;

  const int32_t split = static_cast<int32_t>(blockIdx.x);
  const int32_t qh = static_cast<int32_t>(blockIdx.y);
  const int32_t req = static_cast<int32_t>(blockIdx.z);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t seq_len = __ldg(a.seq_lens + req);
  if (a.max_dense_kv_len > 0 && seq_len > a.max_dense_kv_len) {
    return;
  }

  int32_t t0 = 0, nt = 0;
  qd_fast_req_rows_warp(a, nreq, req, lane, t0, nt);
  if (nt <= 0) return;
  if (nt > 8) nt = 8;

  const int32_t raw_pos =
      (lane < nt) ? __ldg(a.query_positions + t0 + lane) : -1;
  const int32_t lane_pos = (raw_pos < seq_len) ? raw_pos : (seq_len - 1);
  int32_t maxpos = lane_pos;
  maxpos = max(maxpos, __shfl_xor_sync(0xffffffffu, maxpos, 1));
  maxpos = max(maxpos, __shfl_xor_sync(0xffffffffu, maxpos, 2));
  maxpos = max(maxpos, __shfl_xor_sync(0xffffffffu, maxpos, 4));
  maxpos = max(maxpos, __shfl_xor_sync(0xffffffffu, maxpos, 8));
  maxpos = max(maxpos, __shfl_xor_sync(0xffffffffu, maxpos, 16));
  const int32_t my_lim = __shfl_sync(0xffffffffu, lane_pos, warp);

  const int32_t nkeys = maxpos + 1;
  const int32_t c8 = lane << 3;
  if (nkeys <= 0) {
    if (split == 0 && warp < nt) {
      __half* out_p = a.out + static_cast<int64_t>(t0 + warp) * a.so_row +
                      static_cast<int64_t>(qh) * a.so_head + c8;
      *reinterpret_cast<uint4*>(out_p) = make_uint4(0u, 0u, 0u, 0u);
    }
    return;
  }

  const int32_t ntiles = (nkeys + kQsaDenseKT - 1) / kQsaDenseKT;
  const int32_t active_splits = min(a.S, ntiles);
  if (split >= active_splits) return;

  const int32_t q_tiles = ntiles / active_splits;
  const int32_t rem_tiles = ntiles % active_splits;
  const int32_t t_beg = split * q_tiles + min(split, rem_tiles);
  const int32_t t_end = t_beg + q_tiles + (split < rem_tiles ? 1 : 0);
  const int32_t k0 = t_beg * kQsaDenseKT;
  const int32_t k1 = min(nkeys, t_end * kQsaDenseKT);

  const int32_t kvh = (a.gqa_ratio == 4)
                          ? (qh >> 2)
                          : ((a.gqa_ratio == 8) ? (qh >> 3)
                                                : (qh / a.gqa_ratio));
  const int32_t group_idx = req * a.HQ + qh;
  const int32_t* bt = a.block_table + static_cast<int64_t>(req) * a.stab;
  const bool pow2_bs = (a.BS & (a.BS - 1)) == 0;
  const int32_t bs_shift = __ffs(a.BS) - 1;
  const int32_t bs_mask = a.BS - 1;
  const int64_t k_head_off = static_cast<int64_t>(kvh) * a.sk_head;
  const int64_t v_head_off = static_cast<int64_t>(kvh) * a.sv_head;

  auto load_kv_tile = [&](int32_t kb_base, uint4 (&rk)[4], uint4 (&rv)[4]) {
    if (a.BS == 16) {
      const int32_t blk0 = kb_base >> 4;
      const int32_t blk1 = blk0 + 1;
      const int64_t p0 =
          (blk0 >= 0 && blk0 < a.stab) ? static_cast<int64_t>(__ldg(bt + blk0)) : -1;
      const int64_t p1 =
          (blk1 >= 0 && blk1 < a.stab) ? static_cast<int64_t>(__ldg(bt + blk1)) : -1;
      const __half* k0_base = (p0 >= 0) ? (a.kc + p0 * a.sk_block + k_head_off + c8) : nullptr;
      const __half* v0_base = (p0 >= 0) ? (a.vc + p0 * a.sv_block + v_head_off + c8) : nullptr;
      const __half* k1_base = (p1 >= 0) ? (a.kc + p1 * a.sk_block + k_head_off + c8) : nullptr;
      const __half* v1_base = (p1 >= 0) ? (a.vc + p1 * a.sv_block + v_head_off + c8) : nullptr;
#pragma unroll
      for (int32_t g = 0; g < 4; ++g) {
        const int32_t key = kb_base + g * 8 + warp;
        const int32_t off = (g & 1) * 8 + warp;
        const __half* kp = (g < 2) ? k0_base : k1_base;
        const __half* vp = (g < 2) ? v0_base : v1_base;
        if (key < k1 && kp != nullptr) {
          rk[g] = __ldg(reinterpret_cast<const uint4*>(kp + off * a.sk_tok));
          rv[g] = __ldg(reinterpret_cast<const uint4*>(vp + off * a.sv_tok));
        } else {
          rk[g] = make_uint4(0u, 0u, 0u, 0u);
          rv[g] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      return;
    }
#pragma unroll
    for (int32_t g = 0; g < 4; ++g) {
      const int32_t key = kb_base + g * 8 + warp;
      uint4 kv = make_uint4(0u, 0u, 0u, 0u);
      uint4 vv = make_uint4(0u, 0u, 0u, 0u);
      if (key < k1) {
        const int32_t blk = pow2_bs ? (key >> bs_shift) : (key / a.BS);
        const int32_t off = pow2_bs ? (key & bs_mask) : (key % a.BS);
        if (blk >= 0 && blk < a.stab) {
          const int64_t page = __ldg(bt + blk);
          if (page >= 0) {
            kv = __ldg(reinterpret_cast<const uint4*>(
                a.kc + page * a.sk_block + off * a.sk_tok + k_head_off + c8));
            vv = __ldg(reinterpret_cast<const uint4*>(
                a.vc + page * a.sv_block + off * a.sv_tok + v_head_off + c8));
          }
        }
      }
      rk[g] = kv;
      rv[g] = vv;
    }
  };

  uint4 rk_reg[4], rv_reg[4];
  load_kv_tile(k0, rk_reg, rv_reg);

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

  if (tid < 8) {
    sm.m_r[tid] = -1.0e20f;
    sm.l_r[tid] = 0.0f;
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

  for (int32_t kb = k0; kb < k1; kb += kQsaDenseKT) {
    const bool has_next = (kb + kQsaDenseKT < k1);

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
    if (has_next) {
      load_kv_tile(kb + kQsaDenseKT, rk_reg, rv_reg);
    }

    const int32_t key = kb + lane;
    const bool ok = (warp < nt) && (key <= my_lim) && (key < k1);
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
    mx = fmaxf(m_old, mx);
    const float p_val = ok ? qsa_fast_exp2(sc - mx) : 0.0f;
    sm.ps[warp][lane] = __float2half_rn(p_val);
    float sum_p = p_val;
#pragma unroll
    for (int32_t o = 16; o > 0; o >>= 1) {
      sum_p += __shfl_xor_sync(0xffffffffu, sum_p, o);
    }
    if (lane == 0) {
      const float alpha = qsa_fast_exp2(m_old - mx);
      sm.l_r[warp] = sm.l_r[warp] * alpha + sum_p;
      sm.m_r[warp] = mx;
      sm.al_r[warp] = alpha;
    }
    __syncthreads();

    if (kb > k0) {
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
      qd_write_gated_out4(a, t0 + warp, qh, c4_lo, v_lo, inv_den);
      qd_write_gated_out4(a, t0 + warp, qh, c4_hi, v_hi, inv_den);
    }
    return;
  }

  // Normalized FP16 ws_o: [groups][S][8][256] (8 KiB/split -> 2x less L2!)
  uint4* const wo_split_u4 = reinterpret_cast<uint4*>(
      a.ws_o + (static_cast<int64_t>(group_idx) * a.S + split) * (8 * kQsaDenseD));
  if (warp < nt) {
    const float den = sm.l_r[warp];
    const float inv_l = (den > 0.f) ? (1.f / fmaxf(den, 1.0e-24f)) : 0.f;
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
  if (tid < nt) {
    float2* bml = reinterpret_cast<float2*>(a.ws_ml) +
                  (static_cast<int64_t>(group_idx) * 8 + tid) * a.S;
    qd_stcg_f2(bml + split, make_float2(sm.m_r[tid], sm.l_r[tid]));
  }
  __threadfence();
  __syncthreads();

  if (active_splits >= 7) {
    // 64-SM Half-D Distributed Cooperative Merge (when active_splits >= 16) or
    // 32-SM Full-D CoopMerge (7 <= active_splits < 16).
    const bool half_d_mode = (active_splits >= 16);
    const int32_t merge_jobs = half_d_mode ? (nt * 2) : nt;
    if (tid == 0) {
      unsigned cur_ep, prev;
      asm volatile(
          "ld.acquire.gpu.global.u32 %0, [%2];\n\t"
          "atom.acq_rel.gpu.global.add.u32 %1, [%3], 1;"
          : "=r"(cur_ep), "=r"(prev)
          : "l"(&g_qsa_dense_h1_bar_epoch[group_idx]),
            "l"(&g_qsa_dense_h1_bar_arr[group_idx])
          : "memory");
      if (prev == static_cast<unsigned>(active_splits - 1)) {
        asm volatile(
            "st.global.cg.u32 [%0], 0;\n\t"
            "st.release.gpu.global.u32 [%1], %2;"
            :
            : "l"(&g_qsa_dense_h1_bar_arr[group_idx]),
              "l"(&g_qsa_dense_h1_bar_epoch[group_idx]), "r"(cur_ep + 1u)
            : "memory");
        sm.s_go = (split < merge_jobs);
      } else if (split < merge_jobs) {
        const long long t_start = clock64();
        unsigned ep_now;
        do {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                       : "=r"(ep_now)
                       : "l"(&g_qsa_dense_h1_bar_epoch[group_idx])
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

    const int32_t sw = tid >> 5;  // 0..7 (8 parallel split-workers per row!)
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
        const uint2 v = qd_ldcg_u2(row_u2 + s * kStrideU2);
        const float w = sm.cw[s];
        const float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
        const float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
        acc.x = fmaf(w, f01.x, acc.x);
        acc.y = fmaf(w, f01.y, acc.y);
        acc.z = fmaf(w, f23.x, acc.z);
        acc.w = fmaf(w, f23.y, acc.w);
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
        qd_write_gated_out4(a, t0 + r, qh, c4_d, sum_v, sm.c_inv_den);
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
        const uint4 v = qd_ldcg_u4(row_u4 + s * kStrideU4);
        const float w = sm.cw[s];
        const float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
        const float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
        const float2 f45 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
        const float2 f67 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
        acc_lo.x = fmaf(w, f01.x, acc_lo.x);
        acc_lo.y = fmaf(w, f01.y, acc_lo.y);
        acc_lo.z = fmaf(w, f23.x, acc_lo.z);
        acc_lo.w = fmaf(w, f23.y, acc_lo.w);
        acc_hi.x = fmaf(w, f45.x, acc_hi.x);
        acc_hi.y = fmaf(w, f45.y, acc_hi.y);
        acc_hi.z = fmaf(w, f67.x, acc_hi.z);
        acc_hi.w = fmaf(w, f67.y, acc_hi.w);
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
            ((acc_lo.x + l1.x) + (l2.x + l3.x)) + ((l4.x + l5.x) + (l6.x + l7.x)),
            ((acc_lo.y + l1.y) + (l2.y + l3.y)) + ((l4.y + l5.y) + (l6.y + l7.y)),
            ((acc_lo.z + l1.z) + (l2.z + l3.z)) + ((l4.z + l5.z) + (l6.z + l7.z)),
            ((acc_lo.w + l1.w) + (l2.w + l3.w)) + ((l4.w + l5.w) + (l6.w + l7.w)));
        const float4 h1 = *reinterpret_cast<const float4*>(&sm.os[1][c8 + 4]);
        const float4 h2 = *reinterpret_cast<const float4*>(&sm.os[2][c8 + 4]);
        const float4 h3 = *reinterpret_cast<const float4*>(&sm.os[3][c8 + 4]);
        const float4 h4 = *reinterpret_cast<const float4*>(&sm.os[4][c8 + 4]);
        const float4 h5 = *reinterpret_cast<const float4*>(&sm.os[5][c8 + 4]);
        const float4 h6 = *reinterpret_cast<const float4*>(&sm.os[6][c8 + 4]);
        const float4 h7 = *reinterpret_cast<const float4*>(&sm.os[7][c8 + 4]);
        const float4 sum_hi = make_float4(
            ((acc_hi.x + h1.x) + (h2.x + h3.x)) + ((h4.x + h5.x) + (h6.x + h7.x)),
            ((acc_hi.y + h1.y) + (h2.y + h3.y)) + ((h4.y + h5.y) + (h6.y + h7.y)),
            ((acc_hi.z + h1.z) + (h2.z + h3.z)) + ((h4.z + h5.z) + (h6.z + h7.z)),
            ((acc_hi.w + h1.w) + (h2.w + h3.w)) + ((h4.w + h5.w) + (h6.w + h7.w)));
        qd_write_gated_out4(a, t0 + r, qh, c8, sum_lo, sm.c_inv_den);
        qd_write_gated_out4(a, t0 + r, qh, c8 + 4, sum_hi, sm.c_inv_den);
      }
      if (r + active_splits < nt) __syncthreads();
    }
    return;
  }

  // Single-last-CTA merge for 2 <= active_splits <= 6 (all 8 rows in parallel!)
  if (tid == 0) {
    unsigned prev;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(prev)
                 : "l"(&g_qsa_dense_h1_done[group_idx])
                 : "memory");
    const bool last = (prev == static_cast<unsigned>(active_splits - 1));
    sm.s_go = last;
    if (last) {
      asm volatile("st.global.cg.u32 [%0], 0;"
                   :
                   : "l"(&g_qsa_dense_h1_done[group_idx])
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
    const uint4* base_u4 = reinterpret_cast<const uint4*>(
        a.ws_o + static_cast<int64_t>(group_idx) * a.S * (8 * kQsaDenseD) +
        warp * kQsaDenseD + c8);
    float4 acc_lo = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 acc_hi = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int32_t s = 0; s < active_splits; ++s) {
      const uint4 v = qd_ldcg_u4(base_u4 + s * kStrideU4);
      const float sw = __shfl_sync(0xffffffffu, my_w, s);
      const float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
      const float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
      const float2 f45 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
      const float2 f67 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
      acc_lo.x = fmaf(sw, f01.x, acc_lo.x);
      acc_lo.y = fmaf(sw, f01.y, acc_lo.y);
      acc_lo.z = fmaf(sw, f23.x, acc_lo.z);
      acc_lo.w = fmaf(sw, f23.y, acc_lo.w);
      acc_hi.x = fmaf(sw, f45.x, acc_hi.x);
      acc_hi.y = fmaf(sw, f45.y, acc_hi.y);
      acc_hi.z = fmaf(sw, f67.x, acc_hi.z);
      acc_hi.w = fmaf(sw, f67.y, acc_hi.w);
    }
    qd_write_gated_out4(a, t0 + warp, qh, c8, acc_lo, inv_den);
    qd_write_gated_out4(a, t0 + warp, qh, c8 + 4, acc_hi, inv_den);
  }
}

struct __align__(16) QsaDenseG4M8W8Smem {
  union {
    __half qs[32][kQsaDenseQLD];
    float merge_w[8][kQsaDenseMaxSplits];
  };
  union {
    __half kvs[kQsaDenseKT][kQsaDenseQLD];
    float os[8][kQsaDenseOLD];
  };
  float ss[2][4][8][kQsaDenseSLD];
  alignas(16) __half ps[32][40];
  float m_r[32];
  float l_r[32];
  float al_r[32];
  bool s_go;
};
static_assert(sizeof(QsaDenseG4M8W8Smem) <= 49152,
              "QsaDenseG4M8W8Smem must fit in 48 KiB static SMEM");

__global__ __launch_bounds__(256, 2) void qsa_dense_g4_m8_w8_kernel(
    QsaDenseG4Args a, int32_t nreq) {
  __shared__ QsaDenseG4M8W8Smem sm;

  const int32_t split = static_cast<int32_t>(blockIdx.x);
  const int32_t g4_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t kvh = (a.g4_per_kv == 1) ? g4_idx : (g4_idx / a.g4_per_kv);
  const int32_t q_head_base = g4_idx * 4;
  const int32_t req = static_cast<int32_t>(blockIdx.z);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t seq_len = __ldg(a.seq_lens + req);
  // Runtime CUDA-Graph early exit when long context uses sparse pipeline!
  if (a.max_dense_kv_len > 0 && seq_len > a.max_dense_kv_len) {
    return;
  }

  int32_t t0 = 0, nt = 0;
  qd_fast_req_rows_warp(a, nreq, req, lane, t0, nt);
  if (nt <= 0) return;
  if (nt > 8) nt = 8;

  const int32_t raw_pos =
      (lane < nt) ? __ldg(a.query_positions + t0 + lane) : -1;
  const int32_t lane_pos =
      (raw_pos < seq_len) ? raw_pos : (seq_len - 1);
  int32_t maxpos = lane_pos;
  maxpos = max(maxpos, __shfl_xor_sync(0xffffffffu, maxpos, 1));
  maxpos = max(maxpos, __shfl_xor_sync(0xffffffffu, maxpos, 2));
  maxpos = max(maxpos, __shfl_xor_sync(0xffffffffu, maxpos, 4));
  maxpos = max(maxpos, __shfl_xor_sync(0xffffffffu, maxpos, 8));
  maxpos = max(maxpos, __shfl_xor_sync(0xffffffffu, maxpos, 16));
  const int32_t my_lim = __shfl_sync(0xffffffffu, lane_pos, warp);

  const int32_t nkeys = maxpos + 1;
  const int32_t c8 = lane << 3;
  if (nkeys <= 0) {
    if (split == 0 && warp < nt) {
#pragma unroll
      for (int32_t gh = 0; gh < 4; ++gh) {
        __half* out_p = a.out + static_cast<int64_t>(t0 + warp) * a.so_row +
                        static_cast<int64_t>(q_head_base + gh) * a.so_head + c8;
        *reinterpret_cast<uint4*>(out_p) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    return;
  }

  const int32_t ntiles = (nkeys + kQsaDenseKT - 1) / kQsaDenseKT;
  const int32_t active_splits = min(a.S, ntiles);
  if (split >= active_splits) return;

  const int32_t q_tiles = ntiles / active_splits;
  const int32_t rem_tiles = ntiles % active_splits;
  const int32_t t_beg = split * q_tiles + min(split, rem_tiles);
  const int32_t t_end = t_beg + q_tiles + (split < rem_tiles ? 1 : 0);
  const int32_t k0 = t_beg * kQsaDenseKT;
  const int32_t k1 = min(nkeys, t_end * kQsaDenseKT);

  const int32_t group_idx =
      static_cast<int32_t>(req * static_cast<int32_t>(gridDim.y) + g4_idx);
  const int32_t* bt = a.block_table + static_cast<int64_t>(req) * a.stab;
  const bool pow2_bs = (a.BS & (a.BS - 1)) == 0;
  const int32_t bs_shift = __ffs(a.BS) - 1;
  const int32_t bs_mask = a.BS - 1;
  const int64_t k_head_off = static_cast<int64_t>(kvh) * a.sk_head;
  const int64_t v_head_off = static_cast<int64_t>(kvh) * a.sv_head;

  auto load_kv_tile = [&](int32_t kb_base, uint4 (&rk)[4], uint4 (&rv)[4]) {
    if (a.BS == 16) {
      const int32_t blk0 = kb_base >> 4;
      const int32_t blk1 = blk0 + 1;
      const int64_t p0 =
          (blk0 >= 0 && blk0 < a.stab) ? static_cast<int64_t>(__ldg(bt + blk0)) : -1;
      const int64_t p1 =
          (blk1 >= 0 && blk1 < a.stab) ? static_cast<int64_t>(__ldg(bt + blk1)) : -1;
      const __half* k0_base = (p0 >= 0) ? (a.kc + p0 * a.sk_block + k_head_off + c8) : nullptr;
      const __half* v0_base = (p0 >= 0) ? (a.vc + p0 * a.sv_block + v_head_off + c8) : nullptr;
      const __half* k1_base = (p1 >= 0) ? (a.kc + p1 * a.sk_block + k_head_off + c8) : nullptr;
      const __half* v1_base = (p1 >= 0) ? (a.vc + p1 * a.sv_block + v_head_off + c8) : nullptr;
#pragma unroll
      for (int32_t g = 0; g < 4; ++g) {
        const int32_t key = kb_base + g * 8 + warp;
        const int32_t off = (g & 1) * 8 + warp;
        const __half* kp = (g < 2) ? k0_base : k1_base;
        const __half* vp = (g < 2) ? v0_base : v1_base;
        if (key < k1 && kp != nullptr) {
          rk[g] = __ldg(reinterpret_cast<const uint4*>(kp + off * a.sk_tok));
          rv[g] = __ldg(reinterpret_cast<const uint4*>(vp + off * a.sv_tok));
        } else {
          rk[g] = make_uint4(0u, 0u, 0u, 0u);
          rv[g] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      return;
    }
#pragma unroll
    for (int32_t g = 0; g < 4; ++g) {
      const int32_t key = kb_base + g * 8 + warp;
      uint4 kv = make_uint4(0u, 0u, 0u, 0u);
      uint4 vv = make_uint4(0u, 0u, 0u, 0u);
      if (key < k1) {
        const int32_t blk = pow2_bs ? (key >> bs_shift) : (key / a.BS);
        const int32_t off = pow2_bs ? (key & bs_mask) : (key % a.BS);
        if (blk >= 0 && blk < a.stab) {
          const int64_t page = __ldg(bt + blk);
          if (page >= 0) {
            kv = __ldg(reinterpret_cast<const uint4*>(
                a.kc + page * a.sk_block + off * a.sk_tok + k_head_off + c8));
            vv = __ldg(reinterpret_cast<const uint4*>(
                a.vc + page * a.sv_block + off * a.sv_tok + v_head_off + c8));
          }
        }
      }
      rk[g] = kv;
      rv[g] = vv;
    }
  };

  uint4 rk_reg[4], rv_reg[4];
  load_kv_tile(k0, rk_reg, rv_reg);

#pragma unroll
  for (int32_t gh = 0; gh < 4; ++gh) {
    uint4 qv = make_uint4(0u, 0u, 0u, 0u);
    if (warp < nt) {
      const __half* qp = a.q + static_cast<int64_t>(t0 + warp) * a.sq_row +
                         static_cast<int64_t>(q_head_base + gh) * a.sq_head + c8;
      qv = __ldg(reinterpret_cast<const uint4*>(qp));
    }
    *reinterpret_cast<uint4*>(&sm.qs[gh * 8 + warp][c8]) = qv;
  }

  if (tid < 32) {
    sm.m_r[tid] = -1.0e20f;
    sm.l_r[tid] = 0.0f;
  }
#pragma unroll
  for (int32_t g = 0; g < 4; ++g) {
    *reinterpret_cast<uint4*>(&sm.kvs[g * 8 + warp][c8]) = rk_reg[g];
  }
  __syncthreads();

  float o_acc[4][8];
#pragma unroll
  for (int32_t gh = 0; gh < 4; ++gh) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) o_acc[gh][i] = 0.0f;
  }

  const int32_t quad = (lane >> 2) & 3;
  const int32_t in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int32_t qh_w = warp >> 1;
  const int32_t dh_w = warp & 1;
  const int32_t q_row_p1 = qh_w * 8 + in_quad;
  const int32_t k_row_p1 = quad * 8 + in_quad;
  const int32_t d_off_p3 = warp * 32;
  const int32_t r_even = ((lane & 16) >> 2) + (lane & 1);
  const int32_t v_col = d_off_p3 + quad * 8 + ((lane & 16) >> 2);
  const int32_t v_k_sub = lane & 3;

  for (int32_t kb = k0; kb < k1; kb += kQsaDenseKT) {
    const bool has_next = (kb + kQsaDenseKT < k1);

    // Phase 1: Q @ K^T across all 32 rows (SplitD=2, 128 dims/warp).
    float s_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int32_t dc = 0; dc < 4; ++dc) {
      const int32_t d_c = dh_w * 128 + dc * 32;
      const uint4 q0 =
          *reinterpret_cast<const uint4*>(&sm.qs[q_row_p1][d_c + 0]);
      const uint4 q1 =
          *reinterpret_cast<const uint4*>(&sm.qs[q_row_p1][d_c + 8]);
      const uint4 q2 =
          *reinterpret_cast<const uint4*>(&sm.qs[q_row_p1][d_c + 16]);
      const uint4 q3 =
          *reinterpret_cast<const uint4*>(&sm.qs[q_row_p1][d_c + 24]);
      const uint4 bk0 =
          *reinterpret_cast<const uint4*>(&sm.kvs[k_row_p1][d_c + 0]);
      const uint4 bk1 =
          *reinterpret_cast<const uint4*>(&sm.kvs[k_row_p1][d_c + 8]);
      const uint4 bk2 =
          *reinterpret_cast<const uint4*>(&sm.kvs[k_row_p1][d_c + 16]);
      const uint4 bk3 =
          *reinterpret_cast<const uint4*>(&sm.kvs[k_row_p1][d_c + 24]);
      qsa_mma_m8n8k4_rc(s_acc, q0.x, q0.y, bk0.x, bk0.y);
      qsa_mma_m8n8k4_rc(s_acc, q0.z, q0.w, bk0.z, bk0.w);
      qsa_mma_m8n8k4_rc(s_acc, q1.x, q1.y, bk1.x, bk1.y);
      qsa_mma_m8n8k4_rc(s_acc, q1.z, q1.w, bk1.z, bk1.w);
      qsa_mma_m8n8k4_rc(s_acc, q2.x, q2.y, bk2.x, bk2.y);
      qsa_mma_m8n8k4_rc(s_acc, q2.z, q2.w, bk2.z, bk2.w);
      qsa_mma_m8n8k4_rc(s_acc, q3.x, q3.y, bk3.x, bk3.y);
      qsa_mma_m8n8k4_rc(s_acc, q3.z, q3.w, bk3.z, bk3.w);
    }
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t r = (i & 2) + ((lane & 16) >> 2) + (lane & 1);
      const int32_t c = quad * 8 + ((i & 1) | (lane & 2) | (i & 4));
      sm.ss[dh_w][qh_w][r][c] = s_acc[i];
    }
    __syncthreads();

#pragma unroll
    for (int32_t g = 0; g < 4; ++g) {
      *reinterpret_cast<uint4*>(&sm.kvs[g * 8 + warp][c8]) = rv_reg[g];
    }
    if (has_next) {
      load_kv_tile(kb + kQsaDenseKT, rk_reg, rv_reg);
    }

    // Phase 2: 1-key/lane Online Softmax across all 4 heads.
    const int32_t key = kb + lane;
    const bool ok = (warp < nt) && (key <= my_lim) && (key < k1);
#pragma unroll
    for (int32_t gh = 0; gh < 4; ++gh) {
      const int32_t r32 = gh * 8 + warp;
      const float sum_d = sm.ss[0][gh][warp][lane] + sm.ss[1][gh][warp][lane];
      const float sc = ok ? (sum_d * a.scale_log2) : -1.0e20f;
      float mx = sc;
#pragma unroll
      for (int32_t o = 16; o > 0; o >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
      }
      const float m_old = sm.m_r[r32];
      mx = fmaxf(m_old, mx);
      const float p_val = ok ? qsa_fast_exp2(sc - mx) : 0.0f;
      sm.ps[r32][lane] = __float2half_rn(p_val);
      float sum_p = p_val;
#pragma unroll
      for (int32_t o = 16; o > 0; o >>= 1) {
        sum_p += __shfl_xor_sync(0xffffffffu, sum_p, o);
      }
      if (lane == 0) {
        const float alpha = qsa_fast_exp2(m_old - mx);
        sm.l_r[r32] = sm.l_r[r32] * alpha + sum_p;
        sm.m_r[r32] = mx;
        sm.al_r[r32] = alpha;
      }
    }
    __syncthreads();

    // Phase 3: Rescale + P @ V across all 4 heads (reusing V fragments 4x!).
    if (kb > k0) {
#pragma unroll
      for (int32_t gh = 0; gh < 4; ++gh) {
        const float a_even = sm.al_r[gh * 8 + r_even];
        const float a_odd = sm.al_r[gh * 8 + r_even + 2];
        o_acc[gh][0] *= a_even;
        o_acc[gh][1] *= a_even;
        o_acc[gh][4] *= a_even;
        o_acc[gh][5] *= a_even;
        o_acc[gh][2] *= a_odd;
        o_acc[gh][3] *= a_odd;
        o_acc[gh][6] *= a_odd;
        o_acc[gh][7] *= a_odd;
      }
    }
#pragma unroll
    for (int32_t kt_idx = 0; kt_idx < 32; kt_idx += 4) {
      const uint2 vb =
          *reinterpret_cast<const uint2*>(&sm.kvs[kt_idx + v_k_sub][v_col]);
#pragma unroll
      for (int32_t gh = 0; gh < 4; ++gh) {
        const uint2 pa =
            *reinterpret_cast<const uint2*>(&sm.ps[gh * 8 + in_quad][kt_idx]);
        qsa_mma_m8n8k4_rr(o_acc[gh], pa.x, pa.y, vb.x, vb.y);
      }
    }

    if (has_next) {
      __syncthreads();
#pragma unroll
      for (int32_t g = 0; g < 4; ++g) {
        *reinterpret_cast<uint4*>(&sm.kvs[g * 8 + warp][c8]) = rk_reg[g];
      }
      __syncthreads();
    }
  }

  const int32_t c4_lo = lane << 2;
  const int32_t c4_hi = 128 + c4_lo;
  if (active_splits == 1) {
#pragma unroll
    for (int32_t gh = 0; gh < 4; ++gh) {
      __syncthreads();
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t r = (i & 2) + ((lane & 16) >> 2) + (lane & 1);
        const int32_t c = d_off_p3 + quad * 8 + ((i & 1) | (lane & 2) | (i & 4));
        sm.os[r][c] = o_acc[gh][i];
      }
      __syncthreads();
      if (warp < nt) {
        const float den = sm.l_r[gh * 8 + warp];
        const float inv_den = den > 0.f ? (1.f / fmaxf(den, 1.0e-20f)) : 0.f;
        const float4 v_lo =
            *reinterpret_cast<const float4*>(&sm.os[warp][c4_lo]);
        const float4 v_hi =
            *reinterpret_cast<const float4*>(&sm.os[warp][c4_hi]);
        qd_write_gated_out4(a, t0 + warp, q_head_base + gh, c4_lo, v_lo,
                            inv_den);
        qd_write_gated_out4(a, t0 + warp, q_head_base + gh, c4_hi, v_hi,
                            inv_den);
      }
    }
    return;
  }

  uint4* const wo_split_u4 = reinterpret_cast<uint4*>(
      a.ws_o + (static_cast<int64_t>(group_idx) * a.S + split) *
                   (kQsaDenseRT * kQsaDenseD));

#pragma unroll
  for (int32_t gh = 0; gh < 4; ++gh) {
    __syncthreads();
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t r = (i & 2) + ((lane & 16) >> 2) + (lane & 1);
      const int32_t c = d_off_p3 + quad * 8 + ((i & 1) | (lane & 2) | (i & 4));
      sm.os[r][c] = o_acc[gh][i];
    }
    __syncthreads();
    if (warp < nt) {
      const int32_t r32 = gh * 8 + warp;
      const float den = sm.l_r[r32];
      const float inv_l = (den > 0.f) ? (1.f / fmaxf(den, 1.0e-24f)) : 0.f;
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
      qd_stcg_u4(wo_split_u4 + r32 * 32 + lane, out_u4);
    }
  }
  if (tid < 32 && (tid & 7) < nt) {
    float2* bml = reinterpret_cast<float2*>(a.ws_ml) +
                  (static_cast<int64_t>(group_idx) * kQsaDenseRT + tid) * a.S;
    qd_stcg_f2(bml + split, make_float2(sm.m_r[tid], sm.l_r[tid]));
  }
  __threadfence();
  __syncthreads();

  if (tid == 0) {
    unsigned prev;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(prev)
                 : "l"(&g_qsa_dense_g4_done[group_idx])
                 : "memory");
    const bool last = (prev == static_cast<unsigned>(active_splits - 1));
    sm.s_go = last;
    if (last) {
      asm volatile("st.global.cg.u32 [%0], 0;"
                   :
                   : "l"(&g_qsa_dense_g4_done[group_idx])
                   : "memory");
    }
  }
  __syncthreads();
  if (!sm.s_go) return;
  __threadfence();

  if (warp < nt) {
    constexpr int32_t kStrideU4 = kQsaDenseRT * 32;
    for (int32_t gh = 0; gh < 4; ++gh) {
      const int32_t r32 = gh * 8 + warp;
      const float2* bml =
          reinterpret_cast<const float2*>(a.ws_ml) +
          (static_cast<int64_t>(group_idx) * kQsaDenseRT + r32) * a.S;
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
      const float w0 = (ml0.y > 0.f) ? (qsa_fast_exp2(ml0.x - M) * ml0.y) : 0.f;
      const float w1 = (ml1.y > 0.f) ? (qsa_fast_exp2(ml1.x - M) * ml1.y) : 0.f;
      sm.merge_w[warp][lane] = w0;
      sm.merge_w[warp][32 + lane] = w1;
      __syncwarp();
      float den = w0 + w1;
#pragma unroll
      for (int32_t o = 16; o > 0; o >>= 1) {
        den += __shfl_xor_sync(0xffffffffu, den, o);
      }
      const float inv_den = den > 0.f ? (1.f / fmaxf(den, 1.0e-20f)) : 0.f;

      const uint4* base_u4 = reinterpret_cast<const uint4*>(
          a.ws_o +
          static_cast<int64_t>(group_idx) * a.S * (kQsaDenseRT * kQsaDenseD) +
          r32 * kQsaDenseD + c8);
      float4 acc_lo = make_float4(0.f, 0.f, 0.f, 0.f);
      float4 acc_hi = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int32_t s = 0; s < active_splits; ++s) {
        const uint4 v = qd_ldcg_u4(base_u4 + s * kStrideU4);
        const float sw = sm.merge_w[warp][s];
        const float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
        const float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
        const float2 f45 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
        const float2 f67 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
        acc_lo.x = fmaf(sw, f01.x, acc_lo.x);
        acc_lo.y = fmaf(sw, f01.y, acc_lo.y);
        acc_lo.z = fmaf(sw, f23.x, acc_lo.z);
        acc_lo.w = fmaf(sw, f23.y, acc_lo.w);
        acc_hi.x = fmaf(sw, f45.x, acc_hi.x);
        acc_hi.y = fmaf(sw, f45.y, acc_hi.y);
        acc_hi.z = fmaf(sw, f67.x, acc_hi.z);
        acc_hi.w = fmaf(sw, f67.y, acc_hi.w);
      }
      qd_write_gated_out4(a, t0 + warp, q_head_base + gh, c8, acc_lo, inv_den);
      qd_write_gated_out4(a, t0 + warp, q_head_base + gh, c8 + 4, acc_hi,
                          inv_den);
      __syncwarp();
    }
  }
}


}  // namespace

// ============================================================================
// Public C ABI Export
// ============================================================================

extern "C" {

OnecatStatus onecat_qsa_dense_decode_g4_m8_fp16(
    const OnecatQsaDenseDecodeDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_qsa_dense_decode_g4_m8_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_seqs = desc->num_seqs;
  const int32_t num_tokens = desc->num_tokens;
  const int32_t max_blocks_per_seq = desc->max_blocks_per_seq;
  const int32_t num_q_heads = desc->num_q_heads;
  const int32_t num_kv_heads = desc->num_kv_heads;
  const int32_t block_size = desc->block_size;
  if (num_seqs == 0 || num_tokens == 0) {
    return ONECAT_OK;
  }
  if (desc->q == nullptr || desc->k_cache == nullptr ||
      desc->v_cache == nullptr || desc->block_table == nullptr ||
      desc->token_to_seq == nullptr || desc->seq_lens == nullptr ||
      desc->query_positions == nullptr || desc->output == nullptr ||
      desc->workspace == nullptr || num_seqs < 0 || num_tokens < 0 ||
      num_q_heads <= 0 || num_kv_heads <= 0 ||
      (num_q_heads % (num_kv_heads * 4)) != 0 || block_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_qsa_dense_decode_g4_m8_fp16: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t gqa_ratio = num_q_heads / num_kv_heads;
  const int32_t g4_per_kv = gqa_ratio >> 2;
  const int32_t num_g4 = num_q_heads >> 2;
  if (static_cast<int64_t>(num_seqs) * num_g4 > kQsaDenseMaxGroups) {
    onecat::detail::set_last_error(
        "onecat_qsa_dense_decode_g4_m8_fp16: num_seqs * num_g4 exceeds limit");
    return ONECAT_ERR_INVALID_ARG;
  }

  const int target_dev = onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(target_dev);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_qsa_dense_decode_g4_m8_fp16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  const bool use_h1 =
      (num_seqs == 1 && num_seqs * num_q_heads <= kQsaDenseMaxGroups);
  {
    static std::atomic<uint32_t> s_h1_carveout_mask{0u};
    static std::atomic<uint32_t> s_g4_carveout_mask{0u};
    const uint32_t dev_bit =
        (target_dev >= 0 && target_dev < 32) ? (1u << target_dev) : 0u;
    if (dev_bit != 0u) {
      if (use_h1 &&
          (s_h1_carveout_mask.load(std::memory_order_acquire) & dev_bit) ==
              0u) {
        if (cudaFuncSetAttribute(qsa_dense_h1_m8_w8_kernel,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 67) == cudaSuccess) {
          s_h1_carveout_mask.fetch_or(dev_bit, std::memory_order_release);
        }
      } else if (!use_h1 &&
                 (s_g4_carveout_mask.load(std::memory_order_acquire) &
                  dev_bit) == 0u) {
        if (cudaFuncSetAttribute(qsa_dense_g4_m8_w8_kernel,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 100) == cudaSuccess) {
          s_g4_carveout_mask.fetch_or(dev_bit, std::memory_order_release);
        }
      }
    }
  }

  const int32_t groups =
      use_h1 ? (num_seqs * num_q_heads) : (num_seqs * num_g4);
  const int32_t rt_per_group = use_h1 ? 8 : kQsaDenseRT;
  int32_t eff_splits = kQsaDenseMaxSplits;
  // Cap CoopMerge grid at <= 64 CTAs for groups<=4 (32 SMs x 2 CTAs/SM) or <= 78 CTAs for
  // groups==6 (39 SMs x 2 CTAs/SM) so captured Qwen4/Flash-Next decode graphs remain 100%
  // simultaneously resident inside 32-SM / 40-SM complementary Mini-PD Green Contexts.
  // (`!use_h1` / B>=2 uses single-last-CTA merge with zero spin-wait barrier.)
  const int32_t max_grid_ctas = use_h1 ? ((groups <= 4) ? 64 : 78) : 128;
  if (groups * eff_splits > max_grid_ctas) {
    eff_splits = max_grid_ctas / groups;
    if (eff_splits < 1) eff_splits = 1;
  }
  const size_t per_split_bytes =
      static_cast<size_t>(groups) *
      (static_cast<size_t>(rt_per_group) * kQsaDenseD * sizeof(__half) +
       static_cast<size_t>(rt_per_group) * 2 * sizeof(float));
  while (eff_splits > 1 &&
         static_cast<size_t>(eff_splits) * per_split_bytes + 512u >
             desc->workspace_bytes) {
    eff_splits >>= 1;
  }
  if (static_cast<size_t>(eff_splits) * per_split_bytes + 512u >
      desc->workspace_bytes) {
    onecat::detail::set_last_error(
        "onecat_qsa_dense_decode_g4_m8_fp16: workspace too small");
    return ONECAT_ERR_INVALID_ARG;
  }

  auto* ws_base = static_cast<uint8_t*>(desc->workspace);
  const size_t ws_o_bytes =
      ((static_cast<size_t>(groups) * eff_splits * rt_per_group * kQsaDenseD *
            sizeof(__half) +
        255u) &
       ~size_t(255));

  QsaDenseG4Args a{};
  a.q = static_cast<const __half*>(desc->q);
  a.kc = static_cast<const __half*>(desc->k_cache);
  a.vc = static_cast<const __half*>(desc->v_cache);
  a.block_table = desc->block_table;
  a.token_to_seq = desc->token_to_seq;
  a.seq_lens = desc->seq_lens;
  a.query_positions = desc->query_positions;
  a.gate = static_cast<const __half*>(desc->q_gate);
  a.out = static_cast<__half*>(desc->output);
  a.ws_o = reinterpret_cast<__half*>(ws_base);
  a.ws_ml = reinterpret_cast<float*>(ws_base + ws_o_bytes);
  a.sq_head = kQsaDenseD;
  a.sq_row = static_cast<int64_t>(num_q_heads) * kQsaDenseD;
  a.sk_head = kQsaDenseD;
  a.sk_tok = static_cast<int64_t>(num_kv_heads) * kQsaDenseD;
  a.sk_block = static_cast<int64_t>(block_size) * a.sk_tok;
  a.sv_head = kQsaDenseD;
  a.sv_tok = a.sk_tok;
  a.sv_block = a.sk_block;
  a.so_head = kQsaDenseD;
  a.so_row = a.sq_row;
  a.sg_head = kQsaDenseD;
  a.sg_row = a.sq_row;
  a.stab = max_blocks_per_seq;
  a.T = num_tokens;
  a.HQ = num_q_heads;
  a.HK = num_kv_heads;
  a.gqa_ratio = gqa_ratio;
  a.g4_per_kv = g4_per_kv;
  a.BS = block_size;
  a.S = eff_splits;
  a.max_dense_kv_len = desc->max_dense_kv_len;
  a.scale_log2 = desc->softmax_scale * 1.4426950408889634074f;

  if (use_h1) {
    const dim3 grid(static_cast<unsigned int>(eff_splits),
                    static_cast<unsigned int>(num_q_heads),
                    static_cast<unsigned int>(num_seqs));
    qsa_dense_h1_m8_w8_kernel<<<grid, 256, 0, cu_stream>>>(a, num_seqs);
    return onecat::detail::check_cuda(cudaGetLastError(),
                                      "onecat_qsa_dense_decode_h1_m8_fp16");
  }
  const dim3 grid(static_cast<unsigned int>(eff_splits),
                  static_cast<unsigned int>(num_g4),
                  static_cast<unsigned int>(num_seqs));
  qsa_dense_g4_m8_w8_kernel<<<grid, 256, 0, cu_stream>>>(a, num_seqs);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_qsa_dense_decode_g4_m8_fp16");
}

}  // extern "C"
