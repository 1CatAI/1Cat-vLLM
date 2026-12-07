// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// QSA short-context decode attention for SM70 (contexts within the indexer
// budget, where QSA selects every visible token). Dense causal paged attention
// over [0, pos] per query token, single-launch split-K flash-decoding with
// in-kernel last-CTA L2 merge.
#include <torch/all.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;

namespace qd {
constexpr int D = 256, RT = 32, KT = 32;
constexpr int QLD = D + 8, PLD = KT + 8, SLD = KT + 4, OLD = D + 4;
constexpr int kMaxFusedGroups = 1024;
constexpr int kMaxFusedSplits = 32;

struct Args {
  const half* q;
  const half* kc;
  const half* vc;
  const int* block_table;
  const int* token_to_req;
  const int* pos;
  const int64_t* pos64;
  half* out;
  const half* gate;
  float* ws_o;   // [nreq * HK][S][RT][D]
  float* ws_ml;  // [nreq * HK][RT][S][2] (or [nreq * HK][S][RT][2] in fallback)
  long long sq_row, sq_head, sk_block, sk_tok, sk_head, sv_block, sv_tok,
      sv_head, so_row, so_head, sg_row, sg_head;
  int stab, T, G, HQ, BS, S;
  float scale_log2;
};

__device__ __forceinline__ int get_pos(const Args& a, int t) {
  return a.pos64 ? static_cast<int>(__ldg(a.pos64 + t)) : __ldg(a.pos + t);
}

__device__ __forceinline__ void request_rows(const Args& a, int req, int& t0,
                                             int& nt) {
  t0 = -1;
  nt = 0;
  for (int t = 0; t < a.T; ++t)
    if (__ldg(a.token_to_req + t) == req) {
      if (t0 < 0) t0 = t;
      ++nt;
    }
}

__device__ __forceinline__ void fast_request_rows_warp(const Args& a, int nreq,
                                                       int req, int lane,
                                                       int& t0, int& nt) {
  if (nreq == 1) {
    t0 = 0;
    nt = a.T;
  } else if (a.T <= 32) {
    const bool match = (lane < a.T) && (__ldg(a.token_to_req + lane) == req);
    const unsigned msk = __ballot_sync(0xffffffffu, match);
    nt = __popc(msk);
    t0 = nt > 0 ? (__ffs(msk) - 1) : 0;
  } else if (a.T <= 64) {
    const bool m0 = (__ldg(a.token_to_req + lane) == req);
    const bool m1 =
        (32 + lane < a.T) && (__ldg(a.token_to_req + 32 + lane) == req);
    const unsigned msk0 = __ballot_sync(0xffffffffu, m0);
    const unsigned msk1 = __ballot_sync(0xffffffffu, m1);
    nt = __popc(msk0) + __popc(msk1);
    t0 = (msk0 != 0u) ? (__ffs(msk0) - 1)
                      : (msk1 != 0u ? (31 + __ffs(msk1)) : 0);
  } else if (a.T <= 128) {
    int first = -1, cnt = 0;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const int idx = b * 32 + lane;
      const bool m = (idx < a.T) && (__ldg(a.token_to_req + idx) == req);
      const unsigned msk = __ballot_sync(0xffffffffu, m);
      if (msk != 0u && first < 0) first = b * 32 + (__ffs(msk) - 1);
      cnt += __popc(msk);
    }
    t0 = cnt > 0 ? first : 0;
    nt = cnt;
  } else {
    request_rows(a, req, t0, nt);
  }
}

__device__ unsigned g_qsa_dense_done[kMaxFusedGroups];

__device__ __forceinline__ void stcg_f4(float4* p, float4 v) {
  asm volatile("st.global.cg.v4.f32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
}

__device__ __forceinline__ float4 ldcg_f4(const float4* p) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ void stcg_f2(float2* p, float2 v) {
  asm volatile("st.global.cg.v2.f32 [%0], {%1,%2};"
               :
               : "l"(p), "f"(v.x), "f"(v.y)
               : "memory");
}

__device__ __forceinline__ float2 ldcg_f2(const float2* p) {
  float2 v;
  asm volatile("ld.global.cg.v2.f32 {%0,%1}, [%2];"
               : "=f"(v.x), "=f"(v.y)
               : "l"(p));
  return v;
}

__device__ __forceinline__ void write_gated_out4(const Args& a, int t, int h,
                                                 int c4, float4 num,
                                                 float inv_den) {
  const float vals[4] = {num.x * inv_den, num.y * inv_den, num.z * inv_den,
                         num.w * inv_den};
  uint2 out_u2;
  half* oh = reinterpret_cast<half*>(&out_u2);
  if (a.gate) {
    const half* gp = a.gate + t * a.sg_row + h * a.sg_head + c4;
    if ((reinterpret_cast<uintptr_t>(gp) & 7u) == 0) {
      const uint2 gv = __ldg(reinterpret_cast<const uint2*>(gp));
      const half* gh = reinterpret_cast<const half*>(&gv);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float o = __half2float(__float2half_rn(vals[j]));
        const float g = __half2float(gh[j]);
        oh[j] = __float2half_rn(o * (1.f / (1.f + __expf(-g))));
      }
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float o = __half2float(__float2half_rn(vals[j]));
        const float g = __half2float(__ldg(gp + j));
        oh[j] = __float2half_rn(o * (1.f / (1.f + __expf(-g))));
      }
    }
  } else {
#pragma unroll
    for (int j = 0; j < 4; ++j) oh[j] = __float2half_rn(vals[j]);
  }
  half* out_p = a.out + t * a.so_row + h * a.so_head + c4;
  if ((reinterpret_cast<uintptr_t>(out_p) & 7u) == 0) {
    *reinterpret_cast<uint2*>(out_p) = out_u2;
  } else {
#pragma unroll
    for (int j = 0; j < 4; ++j) out_p[j] = oh[j];
  }
}

struct __align__(16) FusedSmem {
  union {
    struct {
      half kvs[KT * QLD];  // 16,896 B (qs in prologue, ks in P1, ss23 in P2, vs
                           // in P3)
      float ss01[2 * RT * SLD];  //  9,216 B
      half ps[RT * PLD];         //  2,560 B
    };
    float os_half[16 * OLD];  // 16,640 B
    struct {
      float s_w[RT][kMaxFusedSplits];  // 4,096 B
      float s_inv_den[RT];             //   128 B
    };
  };
  float m_r[RT];
  float l_r[RT];
  float al_r[RT];
  int lim_r[RT];
  long long s_kbase[KT];
  long long s_vbase[KT];
  int s_t0;
  int s_nt;
  int s_maxpos;
  bool s_is_last;
};

__device__ unsigned g_qsa_bar_arr[kMaxFusedGroups];
__device__ unsigned g_qsa_bar_epoch[kMaxFusedGroups];

__device__ __forceinline__ void mma_m8n8k4_rc(float (&c)[8], uint32_t a0,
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

__device__ __forceinline__ void mma_m8n8k4_rr(float (&c)[8], uint32_t a0,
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

struct __align__(16) M8W8Smem {
  union {
    half kvs[KT][QLD];  // [32][264] half = 16,896 B (K in P1, V in P3)
    float os[8][OLD];   // [8][260] float =  8,320 B (epilogue / coop reduce)
  };
  union {
    float ss[8][8][SLD];  // [8][8][36] float = 9,216 B
    struct {
      float cw[kMaxFusedSplits];
      float c_inv_den;
    };
  };
  half ps[8][KT];  // [8][32] half = 512 B
  float m_r[8];
  float l_r[8];
  float al_r[8];
  bool s_go;
};

template <bool CoopMerge>
__global__ void __launch_bounds__(256, 2)
    qsa_dense_m8_w8_kernel(Args a, int nreq, int max_r) {
  __shared__ M8W8Smem sm;

  const int split = blockIdx.x;
  const int qh = blockIdx.y;
  const int req = blockIdx.z;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Fast warp-parallel request_rows + maxpos (zero serial global-load chain!)
  int t0 = 0, nt = 0;
  fast_request_rows_warp(a, nreq, req, lane, t0, nt);
  if (nt <= 0) return;

  const int lane_pos = (lane < nt) ? get_pos(a, t0 + lane) : -1;
  int maxpos = lane_pos;
  maxpos = max(maxpos, __shfl_xor_sync(0xffffffffu, maxpos, 1));
  maxpos = max(maxpos, __shfl_xor_sync(0xffffffffu, maxpos, 2));
  maxpos = max(maxpos, __shfl_xor_sync(0xffffffffu, maxpos, 4));
  maxpos = max(maxpos, __shfl_xor_sync(0xffffffffu, maxpos, 8));
  maxpos = max(maxpos, __shfl_xor_sync(0xffffffffu, maxpos, 16));
  const int my_lim = __shfl_sync(0xffffffffu, lane_pos, warp);

  const int nkeys = maxpos + 1;
  if (nkeys <= 0) {
    if (split == 0 && warp < nt) {
      const int c8 = lane << 3;
      half* out_p = a.out + (t0 + warp) * a.so_row + qh * a.so_head + c8;
      if ((reinterpret_cast<uintptr_t>(out_p) & 15u) == 0) {
        *reinterpret_cast<uint4*>(out_p) = make_uint4(0, 0, 0, 0);
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) out_p[j] = __float2half_rn(0.f);
      }
    }
    return;
  }

  const int ntiles = (nkeys + KT - 1) / KT;
  const int active_splits = min(a.S, ntiles);
  if (split >= active_splits) return;

  const int q_tiles = ntiles / active_splits;
  const int rem_tiles = ntiles % active_splits;
  const int t_beg = split * q_tiles + min(split, rem_tiles);
  const int t_end = t_beg + q_tiles + (split < rem_tiles ? 1 : 0);
  const int k0 = t_beg * KT;
  const int k1 = min(nkeys, t_end * KT);

  const int kvh = qh / a.G;
  const int group_idx = req * a.HQ + qh;
  const int* bt = a.block_table + req * a.stab;
  const bool pow2_bs = (a.BS & (a.BS - 1)) == 0;
  const int bs_shift = __ffs(a.BS) - 1;
  const int bs_mask = a.BS - 1;
  const long long k_head_off = static_cast<long long>(kvh) * a.sk_head;
  const long long v_head_off = static_cast<long long>(kvh) * a.sv_head;
  const int c8 = lane << 3;

  auto load_kv_tile = [&](int kb_base, uint4(&rk)[4], uint4(&rv)[4]) {
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const int key = kb_base + g * 8 + warp;
      if (key < k1) {
        const int blk = pow2_bs ? (key >> bs_shift) : (key / a.BS);
        const int off = pow2_bs ? (key & bs_mask) : (key % a.BS);
        const long long page = __ldg(bt + blk);
        rk[g] = __ldg(reinterpret_cast<const uint4*>(
            a.kc + page * a.sk_block + off * a.sk_tok + k_head_off + c8));
        rv[g] = __ldg(reinterpret_cast<const uint4*>(
            a.vc + page * a.sv_block + off * a.sv_tok + v_head_off + c8));
      } else {
        rk[g] = make_uint4(0, 0, 0, 0);
        rv[g] = make_uint4(0, 0, 0, 0);
      }
    }
  };

  // Issue BOTH K and V of tile 0 together in one single HBM burst!
  uint4 rk_reg[4], rv_reg[4];
  load_kv_tile(k0, rk_reg, rv_reg);

  const int quad = (lane >> 2) & 3;
  const int in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int d_off = warp * 32;

  uint4 q0 = make_uint4(0, 0, 0, 0), q1 = make_uint4(0, 0, 0, 0);
  uint4 q2 = make_uint4(0, 0, 0, 0), q3 = make_uint4(0, 0, 0, 0);
  if (in_quad < nt) {
    const half* qp = a.q + (t0 + in_quad) * a.sq_row + qh * a.sq_head + d_off;
    if ((reinterpret_cast<uintptr_t>(qp) & 15u) == 0) {
      q0 = __ldg(reinterpret_cast<const uint4*>(qp + 0));
      q1 = __ldg(reinterpret_cast<const uint4*>(qp + 8));
      q2 = __ldg(reinterpret_cast<const uint4*>(qp + 16));
      q3 = __ldg(reinterpret_cast<const uint4*>(qp + 24));
    } else {
      half* h0 = reinterpret_cast<half*>(&q0);
      half* h1 = reinterpret_cast<half*>(&q1);
      half* h2 = reinterpret_cast<half*>(&q2);
      half* h3 = reinterpret_cast<half*>(&q3);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        h0[j] = __ldg(qp + j);
        h1[j] = __ldg(qp + 8 + j);
        h2[j] = __ldg(qp + 16 + j);
        h3[j] = __ldg(qp + 24 + j);
      }
    }
  }

  if (tid < 8) {
    sm.m_r[tid] = -1.0e20f;
    sm.l_r[tid] = 0.0f;
  }
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    *reinterpret_cast<uint4*>(&sm.kvs[g * 8 + warp][c8]) = rk_reg[g];
  }
  __syncthreads();

  float o_acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float o_acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const int k_row = quad * 8 + in_quad;
  const int r_even = ((lane & 16) >> 2) + (lane & 1);
  const int v_col0 = d_off + (quad & 1) * 8 + ((lane & 16) >> 2);
  const int v_col1 = v_col0 + 16;
  const int kt_half = (quad >> 1) * 16;
  const int v_k_sub = lane & 3;

  for (int kb = k0; kb < k1; kb += KT) {
    const bool has_next = (kb + KT < k1);

    // Phase 1: Q @ K^T (8 warps, 32 dims/warp, register Q x SMEM K)
    const uint4 bk0 =
        *reinterpret_cast<const uint4*>(&sm.kvs[k_row][d_off + 0]);
    const uint4 bk1 =
        *reinterpret_cast<const uint4*>(&sm.kvs[k_row][d_off + 8]);
    const uint4 bk2 =
        *reinterpret_cast<const uint4*>(&sm.kvs[k_row][d_off + 16]);
    const uint4 bk3 =
        *reinterpret_cast<const uint4*>(&sm.kvs[k_row][d_off + 24]);
    float s_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    mma_m8n8k4_rc(s_acc, q0.x, q0.y, bk0.x, bk0.y);
    mma_m8n8k4_rc(s_acc, q0.z, q0.w, bk0.z, bk0.w);
    mma_m8n8k4_rc(s_acc, q1.x, q1.y, bk1.x, bk1.y);
    mma_m8n8k4_rc(s_acc, q1.z, q1.w, bk1.z, bk1.w);
    mma_m8n8k4_rc(s_acc, q2.x, q2.y, bk2.x, bk2.y);
    mma_m8n8k4_rc(s_acc, q2.z, q2.w, bk2.z, bk2.w);
    mma_m8n8k4_rc(s_acc, q3.x, q3.y, bk3.x, bk3.y);
    mma_m8n8k4_rc(s_acc, q3.z, q3.w, bk3.z, bk3.w);

#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = (i & 2) + ((lane & 16) >> 2) + (lane & 1);
      const int c = quad * 8 + ((i & 1) | (lane & 2) | (i & 4));
      sm.ss[warp][r][c] = s_acc[i];
    }
    __syncthreads();

    // Commit already-fetched V into kvs, and prefetch NEXT tile's K+V!
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      *reinterpret_cast<uint4*>(&sm.kvs[g * 8 + warp][c8]) = rv_reg[g];
    }
    if (has_next) {
      load_kv_tile(kb + KT, rk_reg, rv_reg);
    }

    // Phase 2: 1-key/lane Softmax
    const int key = kb + lane;
    const bool ok = (warp < nt) && (key <= my_lim) && (key < k1);
    const float sum_d = ((sm.ss[0][warp][lane] + sm.ss[1][warp][lane]) +
                         (sm.ss[2][warp][lane] + sm.ss[3][warp][lane])) +
                        ((sm.ss[4][warp][lane] + sm.ss[5][warp][lane]) +
                         (sm.ss[6][warp][lane] + sm.ss[7][warp][lane]));
    const float sc = ok ? (sum_d * a.scale_log2) : -1.0e20f;
    float mx = sc;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    }
    const float m_old = sm.m_r[warp];
    mx = fmaxf(m_old, mx);
    const float p_val = ok ? exp2f(sc - mx) : 0.0f;
    sm.ps[warp][lane] = __float2half_rn(p_val);
    float sum_p = p_val;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      sum_p += __shfl_xor_sync(0xffffffffu, sum_p, o);
    }
    if (lane == 0) {
      const float alpha = exp2f(m_old - mx);
      sm.l_r[warp] = sm.l_r[warp] * alpha + sum_p;
      sm.m_r[warp] = mx;
      sm.al_r[warp] = alpha;
    }
    __syncthreads();

    // Phase 3: Rescale + P @ V (overlapped with next tile's K+V HBM loads!)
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
    for (int kt_sub = 0; kt_sub < 16; kt_sub += 4) {
      const int kt_idx = kt_half + kt_sub;
      const uint2 pa = *reinterpret_cast<const uint2*>(&sm.ps[in_quad][kt_idx]);
      const uint2 vb0 =
          *reinterpret_cast<const uint2*>(&sm.kvs[kt_idx + v_k_sub][v_col0]);
      const uint2 vb1 =
          *reinterpret_cast<const uint2*>(&sm.kvs[kt_idx + v_k_sub][v_col1]);
      mma_m8n8k4_rr(o_acc0, pa.x, pa.y, vb0.x, vb0.y);
      mma_m8n8k4_rr(o_acc1, pa.x, pa.y, vb1.x, vb1.y);
    }
    if (has_next) {
      __syncthreads();
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        *reinterpret_cast<uint4*>(&sm.kvs[g * 8 + warp][c8]) = rk_reg[g];
      }
      __syncthreads();
    }
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    o_acc0[i] += __shfl_xor_sync(0xffffffffu, o_acc0[i], 8);
    o_acc1[i] += __shfl_xor_sync(0xffffffffu, o_acc1[i], 8);
  }

  __syncthreads();
  if (quad < 2) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = (i & 2) + ((lane & 16) >> 2) + (lane & 1);
      const int c = d_off + quad * 8 + ((i & 1) | (lane & 2) | (i & 4));
      sm.os[r][c] = o_acc0[i];
      sm.os[r][c + 16] = o_acc1[i];
    }
  }
  __syncthreads();

  const int c4_lo = lane << 2;
  const int c4_hi = 128 + c4_lo;
  if (active_splits == 1) {
    if (warp < nt) {
      const float den = sm.l_r[warp];
      const float inv_den = den > 0.f ? (1.f / fmaxf(den, 1.0e-20f)) : 0.f;
      const float4 v_lo = *reinterpret_cast<const float4*>(&sm.os[warp][c4_lo]);
      const float4 v_hi = *reinterpret_cast<const float4*>(&sm.os[warp][c4_hi]);
      write_gated_out4(a, t0 + warp, qh, c4_lo, v_lo, inv_den);
      write_gated_out4(a, t0 + warp, qh, c4_hi, v_hi, inv_den);
    }
    return;
  }

  float* wo_split =
      a.ws_o + (static_cast<long long>(group_idx) * a.S + split) * (max_r * D);
  if (warp < nt) {
    stcg_f4(reinterpret_cast<float4*>(wo_split + warp * D + c4_lo),
            *reinterpret_cast<const float4*>(&sm.os[warp][c4_lo]));
    stcg_f4(reinterpret_cast<float4*>(wo_split + warp * D + c4_hi),
            *reinterpret_cast<const float4*>(&sm.os[warp][c4_hi]));
  }
  if (tid < nt) {
    float2* bml = reinterpret_cast<float2*>(a.ws_ml) +
                  (static_cast<long long>(group_idx) * max_r + tid) * a.S;
    stcg_f2(bml + split, make_float2(sm.m_r[tid], sm.l_r[tid]));
  }
  __syncthreads();

  if (CoopMerge && active_splits >= 7) {
    // 32-SM Distributed Cooperative Merge: CTAs split >= nt exit immediately;
    // CTAs 0..min(active_splits, nt)-1 each merge 1 row across all 256 threads!
    if (tid == 0) {
      __threadfence();
      unsigned cur_ep, prev;
      asm volatile(
          "ld.acquire.gpu.global.u32 %0, [%2];\n\t"
          "atom.acq_rel.gpu.global.add.u32 %1, [%3], 1;"
          : "=r"(cur_ep), "=r"(prev)
          : "l"(&g_qsa_bar_epoch[group_idx]), "l"(&g_qsa_bar_arr[group_idx])
          : "memory");
      if (prev == static_cast<unsigned>(active_splits - 1)) {
        asm volatile(
            "st.global.cg.u32 [%0], 0;\n\t"
            "st.release.gpu.global.u32 [%1], %2;"
            :
            : "l"(&g_qsa_bar_arr[group_idx]), "l"(&g_qsa_bar_epoch[group_idx]),
              "r"(cur_ep + 1u)
            : "memory");
        sm.s_go = (split < nt);
      } else if (split < nt) {
        const long long t_start = clock64();
        unsigned ep_now;
        do {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                       : "=r"(ep_now)
                       : "l"(&g_qsa_bar_epoch[group_idx])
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

    const int sw = tid >> 6;    // 0..3 (4 parallel split-workers per row!)
    const int col4 = tid & 63;  // 0..63 (full 256-dim row coalesced!)
    const int c4 = col4 << 2;
    const int stride_f4 = max_r * 64;

    for (int r = split; r < nt; r += active_splits) {
      if (warp == 0) {
        const float2* bml =
            reinterpret_cast<const float2*>(a.ws_ml) +
            (static_cast<long long>(group_idx) * max_r + r) * a.S;
        const float2 ml = (lane < active_splits) ? ldcg_f2(bml + lane)
                                                 : make_float2(-1.0e30f, 0.f);
        float M = (ml.y > 0.f) ? ml.x : -1.0e30f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
        }
        const float w = (ml.y > 0.f) ? exp2f(ml.x - M) : 0.f;
        if (lane < kMaxFusedSplits) sm.cw[lane] = w;
        float den = w * ml.y;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          den += __shfl_xor_sync(0xffffffffu, den, o);
        }
        if (lane == 0) {
          sm.c_inv_den = den > 0.f ? (1.f / fmaxf(den, 1.0e-20f)) : 0.f;
        }
      }
      __syncthreads();

      const float4* row_o4 = reinterpret_cast<const float4*>(
          a.ws_o + static_cast<long long>(group_idx) * a.S * (max_r * D) +
          r * D + c4);
      float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int s = sw; s < active_splits; s += 4) {
        const float4 v = ldcg_f4(row_o4 + s * stride_f4);
        const float w = sm.cw[s];
        acc.x = fmaf(w, v.x, acc.x);
        acc.y = fmaf(w, v.y, acc.y);
        acc.z = fmaf(w, v.z, acc.z);
        acc.w = fmaf(w, v.w, acc.w);
      }
      *reinterpret_cast<float4*>(&sm.os[sw][c4]) = acc;
      __syncthreads();

      if (sw == 0) {
        const float4 a0 = *reinterpret_cast<const float4*>(&sm.os[0][c4]);
        const float4 a1 = *reinterpret_cast<const float4*>(&sm.os[1][c4]);
        const float4 a2 = *reinterpret_cast<const float4*>(&sm.os[2][c4]);
        const float4 a3 = *reinterpret_cast<const float4*>(&sm.os[3][c4]);
        const float4 sum4 = make_float4(
            (a0.x + a1.x) + (a2.x + a3.x), (a0.y + a1.y) + (a2.y + a3.y),
            (a0.z + a1.z) + (a2.z + a3.z), (a0.w + a1.w) + (a2.w + a3.w));
        write_gated_out4(a, t0 + r, qh, c4, sum4, sm.c_inv_den);
      }
      if (r + active_splits < nt) __syncthreads();
    }
    return;
  }

  // Lock-free single-last-CTA per (req, qh) fallback for short seqs / large
  // grids
  if (tid == 0) {
    __threadfence();
    unsigned prev;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(prev)
                 : "l"(&g_qsa_dense_done[group_idx])
                 : "memory");
    const bool last = (prev == static_cast<unsigned>(active_splits - 1));
    sm.s_go = last;
    if (last) {
      asm volatile("st.global.cg.u32 [%0], 0;"
                   :
                   : "l"(&g_qsa_dense_done[group_idx])
                   : "memory");
    }
  }
  __syncthreads();
  if (!sm.s_go) return;

  if (warp < nt) {
    const float2* bml =
        reinterpret_cast<const float2*>(a.ws_ml) +
        (static_cast<long long>(group_idx) * max_r + warp) * a.S;
    const float2 ml = (lane < active_splits) ? ldcg_f2(bml + lane)
                                             : make_float2(-1.0e30f, 0.f);
    float M = (ml.y > 0.f) ? ml.x : -1.0e30f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
    }
    const float my_w = (ml.y > 0.f) ? exp2f(ml.x - M) : 0.f;
    float den = my_w * ml.y;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      den += __shfl_xor_sync(0xffffffffu, den, o);
    }
    const float inv_den = den > 0.f ? (1.f / fmaxf(den, 1.0e-20f)) : 0.f;

    const int stride_f4 = max_r * 64;
    const float4* base_lo = reinterpret_cast<const float4*>(
        a.ws_o + static_cast<long long>(group_idx) * a.S * (max_r * D) +
        warp * D + c4_lo);
    const float4* base_hi = base_lo + 32;
    float4 acc_lo = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 acc_hi = make_float4(0.f, 0.f, 0.f, 0.f);
    int s = 0;
    for (; s + 3 < active_splits; s += 4) {
      const float4 l0 = ldcg_f4(base_lo + (s + 0) * stride_f4);
      const float4 h0 = ldcg_f4(base_hi + (s + 0) * stride_f4);
      const float4 l1 = ldcg_f4(base_lo + (s + 1) * stride_f4);
      const float4 h1 = ldcg_f4(base_hi + (s + 1) * stride_f4);
      const float4 l2 = ldcg_f4(base_lo + (s + 2) * stride_f4);
      const float4 h2 = ldcg_f4(base_hi + (s + 2) * stride_f4);
      const float4 l3 = ldcg_f4(base_lo + (s + 3) * stride_f4);
      const float4 h3 = ldcg_f4(base_hi + (s + 3) * stride_f4);
      const float w0 = __shfl_sync(0xffffffffu, my_w, s + 0);
      const float w1 = __shfl_sync(0xffffffffu, my_w, s + 1);
      const float w2 = __shfl_sync(0xffffffffu, my_w, s + 2);
      const float w3 = __shfl_sync(0xffffffffu, my_w, s + 3);
      acc_lo.x = fmaf(w3, l3.x,
                      fmaf(w2, l2.x, fmaf(w1, l1.x, fmaf(w0, l0.x, acc_lo.x))));
      acc_lo.y = fmaf(w3, l3.y,
                      fmaf(w2, l2.y, fmaf(w1, l1.y, fmaf(w0, l0.y, acc_lo.y))));
      acc_lo.z = fmaf(w3, l3.z,
                      fmaf(w2, l2.z, fmaf(w1, l1.z, fmaf(w0, l0.z, acc_lo.z))));
      acc_lo.w = fmaf(w3, l3.w,
                      fmaf(w2, l2.w, fmaf(w1, l1.w, fmaf(w0, l0.w, acc_lo.w))));
      acc_hi.x = fmaf(w3, h3.x,
                      fmaf(w2, h2.x, fmaf(w1, h1.x, fmaf(w0, h0.x, acc_hi.x))));
      acc_hi.y = fmaf(w3, h3.y,
                      fmaf(w2, h2.y, fmaf(w1, h1.y, fmaf(w0, h0.y, acc_hi.y))));
      acc_hi.z = fmaf(w3, h3.z,
                      fmaf(w2, h2.z, fmaf(w1, h1.z, fmaf(w0, h0.z, acc_hi.z))));
      acc_hi.w = fmaf(w3, h3.w,
                      fmaf(w2, h2.w, fmaf(w1, h1.w, fmaf(w0, h0.w, acc_hi.w))));
    }
    for (; s < active_splits; ++s) {
      const float4 l0 = ldcg_f4(base_lo + s * stride_f4);
      const float4 h0 = ldcg_f4(base_hi + s * stride_f4);
      const float w0 = __shfl_sync(0xffffffffu, my_w, s);
      acc_lo.x = fmaf(w0, l0.x, acc_lo.x);
      acc_lo.y = fmaf(w0, l0.y, acc_lo.y);
      acc_lo.z = fmaf(w0, l0.z, acc_lo.z);
      acc_lo.w = fmaf(w0, l0.w, acc_lo.w);
      acc_hi.x = fmaf(w0, h0.x, acc_hi.x);
      acc_hi.y = fmaf(w0, h0.y, acc_hi.y);
      acc_hi.z = fmaf(w0, h0.z, acc_hi.z);
      acc_hi.w = fmaf(w0, h0.w, acc_hi.w);
    }
    write_gated_out4(a, t0 + warp, qh, c4_lo, acc_lo, inv_den);
    write_gated_out4(a, t0 + warp, qh, c4_hi, acc_hi, inv_den);
  }
}

// G=4 packed Q-head Split-K kernel for B >= 2 (256 threads = 8 warps, 2 CTAs/SM
// = 160 CTAs/wave): packs all G=4 query heads x <=8 query tokens = 32 query
// rows into 1 CTA per (split, kvh, req), streaming HK KV strictly 1x from HBM2
// and multiplying against all 32 query rows via mma.sync.m8n8k4.
constexpr int kMaxG4Splits = 64;
constexpr int kMaxG4WsSlots = 160;
__device__ float g_qsa_g4_ws_o[kMaxG4WsSlots * RT * D];
__device__ float g_qsa_g4_ws_ml[kMaxG4WsSlots * RT * 2];

struct __align__(16) G4M8W8Smem {
  union {
    half qs[32][QLD];
    float merge_w[8][kMaxG4Splits];
  };
  union {
    half kvs[KT][QLD];
    float os[8][OLD];
  };
  float ss[2][4][8][SLD];
  alignas(16) half ps[32][40];
  float m_r[32];
  float l_r[32];
  float al_r[32];
  bool s_go;
};

__global__ void __launch_bounds__(256, 2)
    qsa_dense_g4_m8_w8_kernel(Args a, int nreq) {
  __shared__ G4M8W8Smem sm;

  const int split = blockIdx.x;
  const int kvh = blockIdx.y;
  const int req = blockIdx.z;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  int t0 = 0, nt = 0;
  fast_request_rows_warp(a, nreq, req, lane, t0, nt);
  if (nt <= 0) return;
  if (nt > 8) nt = 8;

  const int lane_pos = (lane < nt) ? get_pos(a, t0 + lane) : -1;
  int maxpos = lane_pos;
  maxpos = max(maxpos, __shfl_xor_sync(0xffffffffu, maxpos, 1));
  maxpos = max(maxpos, __shfl_xor_sync(0xffffffffu, maxpos, 2));
  maxpos = max(maxpos, __shfl_xor_sync(0xffffffffu, maxpos, 4));
  maxpos = max(maxpos, __shfl_xor_sync(0xffffffffu, maxpos, 8));
  maxpos = max(maxpos, __shfl_xor_sync(0xffffffffu, maxpos, 16));
  const int my_lim = __shfl_sync(0xffffffffu, lane_pos, warp);

  const int nkeys = maxpos + 1;
  const int c8 = lane << 3;
  if (nkeys <= 0) {
    if (split == 0 && warp < nt) {
#pragma unroll
      for (int gh = 0; gh < 4; ++gh) {
        half* out_p = a.out + static_cast<long long>(t0 + warp) * a.so_row +
                      static_cast<long long>(kvh * 4 + gh) * a.so_head + c8;
        if ((reinterpret_cast<uintptr_t>(out_p) & 15u) == 0) {
          *reinterpret_cast<uint4*>(out_p) = make_uint4(0, 0, 0, 0);
        } else {
#pragma unroll
          for (int j = 0; j < 8; ++j) out_p[j] = __float2half_rn(0.f);
        }
      }
    }
    return;
  }

  const int ntiles = (nkeys + KT - 1) / KT;
  const int active_splits = min(a.S, ntiles);
  if (split >= active_splits) return;

  const int q_tiles = ntiles / active_splits;
  const int rem_tiles = ntiles % active_splits;
  const int t_beg = split * q_tiles + min(split, rem_tiles);
  const int t_end = t_beg + q_tiles + (split < rem_tiles ? 1 : 0);
  const int k0 = t_beg * KT;
  const int k1 = min(nkeys, t_end * KT);

  const int group_idx = static_cast<int>(req * gridDim.y + kvh);
  const int* bt = a.block_table + req * a.stab;
  const bool pow2_bs = (a.BS & (a.BS - 1)) == 0;
  const int bs_shift = __ffs(a.BS) - 1;
  const int bs_mask = a.BS - 1;
  const long long k_head_off = static_cast<long long>(kvh) * a.sk_head;
  const long long v_head_off = static_cast<long long>(kvh) * a.sv_head;

  auto load_kv_tile = [&](int kb_base, uint4(&rk)[4], uint4(&rv)[4]) {
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const int key = kb_base + g * 8 + warp;
      if (key < k1) {
        const int blk = pow2_bs ? (key >> bs_shift) : (key / a.BS);
        const int off = pow2_bs ? (key & bs_mask) : (key % a.BS);
        const long long page = __ldg(bt + blk);
        rk[g] = __ldg(reinterpret_cast<const uint4*>(
            a.kc + page * a.sk_block + off * a.sk_tok + k_head_off + c8));
        rv[g] = __ldg(reinterpret_cast<const uint4*>(
            a.vc + page * a.sv_block + off * a.sv_tok + v_head_off + c8));
      } else {
        rk[g] = make_uint4(0, 0, 0, 0);
        rv[g] = make_uint4(0, 0, 0, 0);
      }
    }
  };

  uint4 rk_reg[4], rv_reg[4];
  load_kv_tile(k0, rk_reg, rv_reg);

#pragma unroll
  for (int gh = 0; gh < 4; ++gh) {
    uint4 qv = make_uint4(0, 0, 0, 0);
    if (warp < nt) {
      const half* qp = a.q + static_cast<long long>(t0 + warp) * a.sq_row +
                       static_cast<long long>(kvh * 4 + gh) * a.sq_head + c8;
      if ((reinterpret_cast<uintptr_t>(qp) & 15u) == 0) {
        qv = __ldg(reinterpret_cast<const uint4*>(qp));
      } else {
        half* qh_p = reinterpret_cast<half*>(&qv);
#pragma unroll
        for (int j = 0; j < 8; ++j) qh_p[j] = __ldg(qp + j);
      }
    }
    *reinterpret_cast<uint4*>(&sm.qs[gh * 8 + warp][c8]) = qv;
  }

  if (tid < 32) {
    sm.m_r[tid] = -1.0e20f;
    sm.l_r[tid] = 0.0f;
  }
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    *reinterpret_cast<uint4*>(&sm.kvs[g * 8 + warp][c8]) = rk_reg[g];
  }
  __syncthreads();

  float o_acc[4][8];
#pragma unroll
  for (int gh = 0; gh < 4; ++gh) {
#pragma unroll
    for (int i = 0; i < 8; ++i) o_acc[gh][i] = 0.0f;
  }

  const int quad = (lane >> 2) & 3;
  const int in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int qh_w = warp >> 1;
  const int dh_w = warp & 1;
  const int q_row_p1 = qh_w * 8 + in_quad;
  const int k_row_p1 = quad * 8 + in_quad;
  const int d_off_p3 = warp * 32;
  const int r_even = ((lane & 16) >> 2) + (lane & 1);
  const int v_col = d_off_p3 + quad * 8 + ((lane & 16) >> 2);
  const int v_k_sub = lane & 3;

  for (int kb = k0; kb < k1; kb += KT) {
    const bool has_next = (kb + KT < k1);

    // Phase 1: Q @ K^T across all 32 rows (SplitD=2, 128 dims/warp)
    float s_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int dc = 0; dc < 4; ++dc) {
      const int d_c = dh_w * 128 + dc * 32;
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
      mma_m8n8k4_rc(s_acc, q0.x, q0.y, bk0.x, bk0.y);
      mma_m8n8k4_rc(s_acc, q0.z, q0.w, bk0.z, bk0.w);
      mma_m8n8k4_rc(s_acc, q1.x, q1.y, bk1.x, bk1.y);
      mma_m8n8k4_rc(s_acc, q1.z, q1.w, bk1.z, bk1.w);
      mma_m8n8k4_rc(s_acc, q2.x, q2.y, bk2.x, bk2.y);
      mma_m8n8k4_rc(s_acc, q2.z, q2.w, bk2.z, bk2.w);
      mma_m8n8k4_rc(s_acc, q3.x, q3.y, bk3.x, bk3.y);
      mma_m8n8k4_rc(s_acc, q3.z, q3.w, bk3.z, bk3.w);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = (i & 2) + ((lane & 16) >> 2) + (lane & 1);
      const int c = quad * 8 + ((i & 1) | (lane & 2) | (i & 4));
      sm.ss[dh_w][qh_w][r][c] = s_acc[i];
    }
    __syncthreads();

#pragma unroll
    for (int g = 0; g < 4; ++g) {
      *reinterpret_cast<uint4*>(&sm.kvs[g * 8 + warp][c8]) = rv_reg[g];
    }
    if (has_next) {
      load_kv_tile(kb + KT, rk_reg, rv_reg);
    }

    // Phase 2: 1-key/lane Online Softmax across all 4 heads
    const int key = kb + lane;
    const bool ok = (warp < nt) && (key <= my_lim) && (key < k1);
#pragma unroll
    for (int gh = 0; gh < 4; ++gh) {
      const int r32 = gh * 8 + warp;
      const float sum_d = sm.ss[0][gh][warp][lane] + sm.ss[1][gh][warp][lane];
      const float sc = ok ? (sum_d * a.scale_log2) : -1.0e20f;
      float mx = sc;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
      }
      const float m_old = sm.m_r[r32];
      mx = fmaxf(m_old, mx);
      const float p_val = ok ? exp2f(sc - mx) : 0.0f;
      sm.ps[r32][lane] = __float2half_rn(p_val);
      float sum_p = p_val;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        sum_p += __shfl_xor_sync(0xffffffffu, sum_p, o);
      }
      if (lane == 0) {
        const float alpha = exp2f(m_old - mx);
        sm.l_r[r32] = sm.l_r[r32] * alpha + sum_p;
        sm.m_r[r32] = mx;
        sm.al_r[r32] = alpha;
      }
    }
    __syncthreads();

    // Phase 3: Rescale + P @ V across all 4 heads (reusing V fragments 4x!)
    if (kb > k0) {
#pragma unroll
      for (int gh = 0; gh < 4; ++gh) {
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
    for (int kt_idx = 0; kt_idx < 32; kt_idx += 4) {
      const uint2 vb =
          *reinterpret_cast<const uint2*>(&sm.kvs[kt_idx + v_k_sub][v_col]);
#pragma unroll
      for (int gh = 0; gh < 4; ++gh) {
        const uint2 pa =
            *reinterpret_cast<const uint2*>(&sm.ps[gh * 8 + in_quad][kt_idx]);
        mma_m8n8k4_rr(o_acc[gh], pa.x, pa.y, vb.x, vb.y);
      }
    }

    if (has_next) {
      __syncthreads();
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        *reinterpret_cast<uint4*>(&sm.kvs[g * 8 + warp][c8]) = rk_reg[g];
      }
      __syncthreads();
    }
  }

  const int c4_lo = lane << 2;
  const int c4_hi = 128 + c4_lo;
  if (active_splits == 1) {
#pragma unroll
    for (int gh = 0; gh < 4; ++gh) {
      __syncthreads();
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r = (i & 2) + ((lane & 16) >> 2) + (lane & 1);
        const int c = d_off_p3 + quad * 8 + ((i & 1) | (lane & 2) | (i & 4));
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
        write_gated_out4(a, t0 + warp, kvh * 4 + gh, c4_lo, v_lo, inv_den);
        write_gated_out4(a, t0 + warp, kvh * 4 + gh, c4_hi, v_hi, inv_den);
      }
    }
    return;
  }

  float* const ws_o_ptr = a.ws_o ? a.ws_o : g_qsa_g4_ws_o;
  float* const ws_ml_ptr = a.ws_ml ? a.ws_ml : g_qsa_g4_ws_ml;
  float* const wo_split =
      ws_o_ptr + (static_cast<long long>(group_idx) * a.S + split) * (RT * D);

#pragma unroll
  for (int gh = 0; gh < 4; ++gh) {
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = (i & 2) + ((lane & 16) >> 2) + (lane & 1);
      const int c = d_off_p3 + quad * 8 + ((i & 1) | (lane & 2) | (i & 4));
      sm.os[r][c] = o_acc[gh][i];
    }
    __syncthreads();
    if (warp < nt) {
      const int r32 = gh * 8 + warp;
      stcg_f4(reinterpret_cast<float4*>(wo_split + r32 * D + c4_lo),
              *reinterpret_cast<const float4*>(&sm.os[warp][c4_lo]));
      stcg_f4(reinterpret_cast<float4*>(wo_split + r32 * D + c4_hi),
              *reinterpret_cast<const float4*>(&sm.os[warp][c4_hi]));
    }
  }
  if (tid < 32 && (tid & 7) < nt) {
    float2* bml = reinterpret_cast<float2*>(ws_ml_ptr) +
                  (static_cast<long long>(group_idx) * RT + tid) * a.S;
    stcg_f2(bml + split, make_float2(sm.m_r[tid], sm.l_r[tid]));
  }
  __syncthreads();

  if (tid == 0) {
    __threadfence();
    unsigned prev;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(prev)
                 : "l"(&g_qsa_dense_done[group_idx])
                 : "memory");
    const bool last = (prev == static_cast<unsigned>(active_splits - 1));
    sm.s_go = last;
    if (last) {
      asm volatile("st.global.cg.u32 [%0], 0;"
                   :
                   : "l"(&g_qsa_dense_done[group_idx])
                   : "memory");
    }
  }
  __syncthreads();
  if (!sm.s_go) return;
  __threadfence();

  if (warp < nt) {
    constexpr int kStrideF4 = RT * 64;
    for (int gh = 0; gh < 4; ++gh) {
      const int r32 = gh * 8 + warp;
      const float2* bml = reinterpret_cast<const float2*>(ws_ml_ptr) +
                          (static_cast<long long>(group_idx) * RT + r32) * a.S;
      const float2 ml0 = (lane < active_splits) ? ldcg_f2(bml + lane)
                                                : make_float2(-1.0e30f, 0.f);
      const float2 ml1 = (32 + lane < active_splits)
                             ? ldcg_f2(bml + 32 + lane)
                             : make_float2(-1.0e30f, 0.f);
      float M = fmaxf((ml0.y > 0.f) ? ml0.x : -1.0e30f,
                      (ml1.y > 0.f) ? ml1.x : -1.0e30f);
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
      }
      const float w0 = (ml0.y > 0.f) ? exp2f(ml0.x - M) : 0.f;
      const float w1 = (ml1.y > 0.f) ? exp2f(ml1.x - M) : 0.f;
      sm.merge_w[warp][lane] = w0;
      sm.merge_w[warp][32 + lane] = w1;
      __syncwarp();
      float den = w0 * ml0.y + w1 * ml1.y;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        den += __shfl_xor_sync(0xffffffffu, den, o);
      }
      const float inv_den = den > 0.f ? (1.f / fmaxf(den, 1.0e-20f)) : 0.f;

      const float4* base_lo = reinterpret_cast<const float4*>(
          ws_o_ptr + static_cast<long long>(group_idx) * a.S * (RT * D) +
          r32 * D + c4_lo);
      const float4* base_hi = base_lo + 32;
      float4 acc_lo = make_float4(0.f, 0.f, 0.f, 0.f);
      float4 acc_hi = make_float4(0.f, 0.f, 0.f, 0.f);
      int s = 0;
      for (; s + 3 < active_splits; s += 4) {
        const float4 l0 = ldcg_f4(base_lo + (s + 0) * kStrideF4);
        const float4 h0 = ldcg_f4(base_hi + (s + 0) * kStrideF4);
        const float4 l1 = ldcg_f4(base_lo + (s + 1) * kStrideF4);
        const float4 h1 = ldcg_f4(base_hi + (s + 1) * kStrideF4);
        const float4 l2 = ldcg_f4(base_lo + (s + 2) * kStrideF4);
        const float4 h2 = ldcg_f4(base_hi + (s + 2) * kStrideF4);
        const float4 l3 = ldcg_f4(base_lo + (s + 3) * kStrideF4);
        const float4 h3 = ldcg_f4(base_hi + (s + 3) * kStrideF4);
        const float sw0 = sm.merge_w[warp][s + 0];
        const float sw1 = sm.merge_w[warp][s + 1];
        const float sw2 = sm.merge_w[warp][s + 2];
        const float sw3 = sm.merge_w[warp][s + 3];
        acc_lo.x =
            fmaf(sw3, l3.x,
                 fmaf(sw2, l2.x, fmaf(sw1, l1.x, fmaf(sw0, l0.x, acc_lo.x))));
        acc_lo.y =
            fmaf(sw3, l3.y,
                 fmaf(sw2, l2.y, fmaf(sw1, l1.y, fmaf(sw0, l0.y, acc_lo.y))));
        acc_lo.z =
            fmaf(sw3, l3.z,
                 fmaf(sw2, l2.z, fmaf(sw1, l1.z, fmaf(sw0, l0.z, acc_lo.z))));
        acc_lo.w =
            fmaf(sw3, l3.w,
                 fmaf(sw2, l2.w, fmaf(sw1, l1.w, fmaf(sw0, l0.w, acc_lo.w))));
        acc_hi.x =
            fmaf(sw3, h3.x,
                 fmaf(sw2, h2.x, fmaf(sw1, h1.x, fmaf(sw0, h0.x, acc_hi.x))));
        acc_hi.y =
            fmaf(sw3, h3.y,
                 fmaf(sw2, h2.y, fmaf(sw1, h1.y, fmaf(sw0, h0.y, acc_hi.y))));
        acc_hi.z =
            fmaf(sw3, h3.z,
                 fmaf(sw2, h2.z, fmaf(sw1, h1.z, fmaf(sw0, h0.z, acc_hi.z))));
        acc_hi.w =
            fmaf(sw3, h3.w,
                 fmaf(sw2, h2.w, fmaf(sw1, h1.w, fmaf(sw0, h0.w, acc_hi.w))));
      }
      for (; s < active_splits; ++s) {
        const float4 l0 = ldcg_f4(base_lo + s * kStrideF4);
        const float4 h0 = ldcg_f4(base_hi + s * kStrideF4);
        const float sw0 = sm.merge_w[warp][s];
        acc_lo.x = fmaf(sw0, l0.x, acc_lo.x);
        acc_lo.y = fmaf(sw0, l0.y, acc_lo.y);
        acc_lo.z = fmaf(sw0, l0.z, acc_lo.z);
        acc_lo.w = fmaf(sw0, l0.w, acc_lo.w);
        acc_hi.x = fmaf(sw0, h0.x, acc_hi.x);
        acc_hi.y = fmaf(sw0, h0.y, acc_hi.y);
        acc_hi.z = fmaf(sw0, h0.z, acc_hi.z);
        acc_hi.w = fmaf(sw0, h0.w, acc_hi.w);
      }
      write_gated_out4(a, t0 + warp, kvh * 4 + gh, c4_lo, acc_lo, inv_den);
      write_gated_out4(a, t0 + warp, kvh * 4 + gh, c4_hi, acc_hi, inv_den);
      __syncwarp();
    }
  }
}

// Single-launch SM70 Split-K QSA Dense kernel (SHARED = 29,728 B <= 32 KiB ->
// full 64 KiB L1 cache & zero SMEM carveout switch; register-resident Q & O;
// 16-warp SplitD=4 Q@K^T; 16-warp P@V; coalesced warp-parallel in-CTA L2
// merge).
__global__ void __launch_bounds__(512, 1) qsa_dense_fused_w16_kernel(Args a) {
  __shared__ FusedSmem sm;

  const int split = blockIdx.x, kvh = blockIdx.y, req = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  if (tid == 0) {
    int t0, nt;
    request_rows(a, req, t0, nt);
    int maxpos = -1;
    for (int t = t0; t < t0 + nt; ++t) maxpos = max(maxpos, get_pos(a, t));
    sm.s_t0 = t0;
    sm.s_nt = nt;
    sm.s_maxpos = maxpos;
  }
  __syncthreads();

  const int t0 = sm.s_t0;
  const int nt = sm.s_nt;
  const int rows = nt * a.G;
  if (rows <= 0) return;

  const int nkeys = sm.s_maxpos + 1;
  if (nkeys <= 0) {
    if (split == 0) {
      for (int idx = tid; idx < rows * (D / 4); idx += 512) {
        const int r = idx >> 6, c4 = (idx & 63) << 2;
        const int t = t0 + r / a.G, h = kvh * a.G + r % a.G;
        half* out_p = a.out + t * a.so_row + h * a.so_head + c4;
        if ((reinterpret_cast<uintptr_t>(out_p) & 7u) == 0) {
          *reinterpret_cast<uint2*>(out_p) = make_uint2(0u, 0u);
        } else {
#pragma unroll
          for (int j = 0; j < 4; ++j) out_p[j] = __float2half_rn(0.f);
        }
      }
    }
    return;
  }

  const int ntiles = (nkeys + KT - 1) / KT;
  const int active_splits = min(a.S, ntiles);
  if (split >= active_splits) return;

  const int q_tiles = ntiles / active_splits;
  const int rem_tiles = ntiles % active_splits;
  const int t_beg = split * q_tiles + min(split, rem_tiles);
  const int t_end = t_beg + q_tiles + (split < rem_tiles ? 1 : 0);
  const int k0 = t_beg * KT;
  const int k1 = min(nkeys, t_end * KT);

  const int* bt = a.block_table + req * a.stab;
  const bool pow2_bs = (a.BS & (a.BS - 1)) == 0;
  const int bs_shift = __ffs(a.BS) - 1;
  const int bs_mask = a.BS - 1;
  const long long k_head_off = static_cast<long long>(kvh) * a.sk_head;
  const long long v_head_off = static_cast<long long>(kvh) * a.sv_head;

  const int j0 = warp;
  const int j1 = warp + 16;
  const int c = lane << 3;
  auto calc_kv_base = [&](int key, long long& kb_out, long long& vb_out) {
    if (key < k1) {
      const int blk = pow2_bs ? (key >> bs_shift) : (key / a.BS);
      const int off = pow2_bs ? (key & bs_mask) : (key % a.BS);
      const long long page = __ldg(bt + blk);
      kb_out = page * a.sk_block + off * a.sk_tok + k_head_off;
      vb_out = page * a.sv_block + off * a.sv_tok + v_head_off;
    } else {
      kb_out = -1;
      vb_out = -1;
    }
  };

  // Overlap tile-0 K/V HBM2 loads with Q staging into kvs.
  long long kb0, vb0, kb1, vb1;
  calc_kv_base(k0 + j0, kb0, vb0);
  calc_kv_base(k0 + j1, kb1, vb1);
  uint4 rk0 = (kb0 >= 0) ? __ldg(reinterpret_cast<const uint4*>(a.kc + kb0 + c))
                         : make_uint4(0, 0, 0, 0);
  uint4 rv0 = (vb0 >= 0) ? __ldg(reinterpret_cast<const uint4*>(a.vc + vb0 + c))
                         : make_uint4(0, 0, 0, 0);
  uint4 rk1 = (kb1 >= 0) ? __ldg(reinterpret_cast<const uint4*>(a.kc + kb1 + c))
                         : make_uint4(0, 0, 0, 0);
  uint4 rv1 = (vb1 >= 0) ? __ldg(reinterpret_cast<const uint4*>(a.vc + vb1 + c))
                         : make_uint4(0, 0, 0, 0);

#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int i = tid + it * 512;
    const int r = i >> 5, cc = (i & 31) << 3;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (r < rows) {
      const int t = t0 + r / a.G, h = kvh * a.G + r % a.G;
      const half* qp = a.q + t * a.sq_row + h * a.sq_head + cc;
      if ((reinterpret_cast<uintptr_t>(qp) & 15u) == 0) {
        v = __ldg(reinterpret_cast<const uint4*>(qp));
      } else {
        half* vh = reinterpret_cast<half*>(&v);
#pragma unroll
        for (int j = 0; j < 8; ++j) vh[j] = __ldg(qp + j);
      }
    }
    *reinterpret_cast<uint4*>(sm.kvs + r * QLD + cc) = v;
  }
  if (tid < RT) {
    sm.lim_r[tid] = tid < rows ? get_pos(a, t0 + tid / a.G) : -1;
    sm.m_r[tid] = -1.0e20f;
    sm.l_r[tid] = 0.f;
  }
  __syncthreads();

  // Keep Q fragments permanently in registers across all K tiles!
  const int d_part = warp >> 2;    // 0..3 (SplitD = 4, 64 dims/warp)
  const int tr = (warp >> 1) & 1;  // 0..1
  const int tc = warp & 1;         // 0..1
  const int k_beg = d_part * 64;
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> q_frag[4];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    wmma::load_matrix_sync(q_frag[s], sm.kvs + tr * 16 * QLD + k_beg + s * 16,
                           QLD);
  }
  __syncthreads();

  // Commit tile-0 K into kvs; keep tile-0 V in rv0/rv1 registers until Phase 3.
  *reinterpret_cast<uint4*>(sm.kvs + j0 * QLD + c) = rk0;
  *reinterpret_cast<uint4*>(sm.kvs + j1 * QLD + c) = rk1;
  __syncthreads();

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_acc0, o_acc1;
  wmma::fill_fragment(o_acc0, 0.f);
  wmma::fill_fragment(o_acc1, 0.f);
  const int row0 = (lane & 1) | ((lane & 16) >> 2) | ((lane & 4) << 1);
  const int row2 = row0 + 2;

  for (int kb = k0; kb < k1; kb += KT) {
    const bool has_next = (kb + KT < k1);

    // Phase 1: ALL 16 warps compute S = Q @ K^T (SplitD=4, 4 WMMAs/warp!).
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_acc;
    wmma::fill_fragment(s_acc, 0.f);
    {
      wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb;
      wmma::load_matrix_sync(fb, sm.kvs + tc * 16 * QLD + k_beg + 0, QLD);
      wmma::mma_sync(s_acc, q_frag[0], fb, s_acc);
      wmma::load_matrix_sync(fb, sm.kvs + tc * 16 * QLD + k_beg + 16, QLD);
      wmma::mma_sync(s_acc, q_frag[1], fb, s_acc);
      wmma::load_matrix_sync(fb, sm.kvs + tc * 16 * QLD + k_beg + 32, QLD);
      wmma::mma_sync(s_acc, q_frag[2], fb, s_acc);
      wmma::load_matrix_sync(fb, sm.kvs + tc * 16 * QLD + k_beg + 48, QLD);
      wmma::mma_sync(s_acc, q_frag[3], fb, s_acc);
    }
    if (has_next && tid < KT) {
      long long nkb, nvb;
      calc_kv_base(kb + KT + tid, nkb, nvb);
      sm.s_kbase[tid] = nkb;
      sm.s_vbase[tid] = nvb;
    }
    if (d_part < 2) {
      wmma::store_matrix_sync(
          sm.ss01 + d_part * (RT * SLD) + tr * 16 * SLD + tc * 16, s_acc, SLD,
          wmma::mem_row_major);
    }
    __syncthreads();
    float* const ss23 = reinterpret_cast<float*>(sm.kvs);
    if (d_part >= 2) {
      wmma::store_matrix_sync(
          ss23 + (d_part - 2) * (RT * SLD) + tr * 16 * SLD + tc * 16, s_acc,
          SLD, wmma::mem_row_major);
    }
    __syncthreads();

    // Phase 2: Online softmax (warps 0..7) + early next-tile K/V loads
    // (warps 8..15).
    uint4 nk0, nv0, nk1, nv1;
    if (warp >= 8 && has_next) {
      const long long nkb0 = sm.s_kbase[j0], nvb0 = sm.s_vbase[j0];
      const long long nkb1 = sm.s_kbase[j1], nvb1 = sm.s_vbase[j1];
      nk0 = (nkb0 >= 0) ? __ldg(reinterpret_cast<const uint4*>(a.kc + nkb0 + c))
                        : make_uint4(0, 0, 0, 0);
      nv0 = (nvb0 >= 0) ? __ldg(reinterpret_cast<const uint4*>(a.vc + nvb0 + c))
                        : make_uint4(0, 0, 0, 0);
      nk1 = (nkb1 >= 0) ? __ldg(reinterpret_cast<const uint4*>(a.kc + nkb1 + c))
                        : make_uint4(0, 0, 0, 0);
      nv1 = (nvb1 >= 0) ? __ldg(reinterpret_cast<const uint4*>(a.vc + nvb1 + c))
                        : make_uint4(0, 0, 0, 0);
    }
    if (tid < RT * 8) {
      const int r = tid >> 3, g = tid & 7, lim = sm.lim_r[r];
      const int j_off = g * 4;
      const int s_off = r * SLD + j_off;
      const float4 s0v = *reinterpret_cast<const float4*>(sm.ss01 + s_off);
      const float4 s1v =
          *reinterpret_cast<const float4*>(sm.ss01 + RT * SLD + s_off);
      const float4 s2v = *reinterpret_cast<const float4*>(ss23 + s_off);
      const float4 s3v =
          *reinterpret_cast<const float4*>(ss23 + RT * SLD + s_off);
      const int klim = min(lim, k1 - 1);
      float sc0 = (kb + j_off + 0 <= klim)
                      ? ((s0v.x + s1v.x) + (s2v.x + s3v.x)) * a.scale_log2
                      : -1.0e20f;
      float sc1 = (kb + j_off + 1 <= klim)
                      ? ((s0v.y + s1v.y) + (s2v.y + s3v.y)) * a.scale_log2
                      : -1.0e20f;
      float sc2 = (kb + j_off + 2 <= klim)
                      ? ((s0v.z + s1v.z) + (s2v.z + s3v.z)) * a.scale_log2
                      : -1.0e20f;
      float sc3 = (kb + j_off + 3 <= klim)
                      ? ((s0v.w + s1v.w) + (s2v.w + s3v.w)) * a.scale_log2
                      : -1.0e20f;
      float mx = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
      const float m_old = sm.m_r[r];
      mx = fmaxf(m_old, mx);
      const float p0 = (kb + j_off + 0 <= klim) ? exp2f(sc0 - mx) : 0.f;
      const float p1 = (kb + j_off + 1 <= klim) ? exp2f(sc1 - mx) : 0.f;
      const float p2 = (kb + j_off + 2 <= klim) ? exp2f(sc2 - mx) : 0.f;
      const float p3 = (kb + j_off + 3 <= klim) ? exp2f(sc3 - mx) : 0.f;
      *reinterpret_cast<half2*>(sm.ps + r * PLD + j_off + 0) =
          __floats2half2_rn(p0, p1);
      *reinterpret_cast<half2*>(sm.ps + r * PLD + j_off + 2) =
          __floats2half2_rn(p2, p3);
      float sum = (p0 + p1) + (p2 + p3);
      sum += __shfl_xor_sync(0xffffffffu, sum, 1);
      sum += __shfl_xor_sync(0xffffffffu, sum, 2);
      sum += __shfl_xor_sync(0xffffffffu, sum, 4);
      if (g == 0) {
        const float alpha = exp2f(m_old - mx);
        sm.l_r[r] = sm.l_r[r] * alpha + sum;
        sm.m_r[r] = mx;
        sm.al_r[r] = alpha;
      }
      if (has_next) {
        const long long nkb0 = sm.s_kbase[j0], nvb0 = sm.s_vbase[j0];
        const long long nkb1 = sm.s_kbase[j1], nvb1 = sm.s_vbase[j1];
        nk0 = (nkb0 >= 0)
                  ? __ldg(reinterpret_cast<const uint4*>(a.kc + nkb0 + c))
                  : make_uint4(0, 0, 0, 0);
        nv0 = (nvb0 >= 0)
                  ? __ldg(reinterpret_cast<const uint4*>(a.vc + nvb0 + c))
                  : make_uint4(0, 0, 0, 0);
        nk1 = (nkb1 >= 0)
                  ? __ldg(reinterpret_cast<const uint4*>(a.kc + nkb1 + c))
                  : make_uint4(0, 0, 0, 0);
        nv1 = (nvb1 >= 0)
                  ? __ldg(reinterpret_cast<const uint4*>(a.vc + nvb1 + c))
                  : make_uint4(0, 0, 0, 0);
      }
    }
    __syncthreads();

    // Commit current tile V into kvs.
    *reinterpret_cast<uint4*>(sm.kvs + j0 * QLD + c) = rv0;
    *reinterpret_cast<uint4*>(sm.kvs + j1 * QLD + c) = rv1;
    __syncthreads();

    // Phase 3: Rescale + O += P @ V across all 16 warps (overlapped with
    // nk/nv).
    if (kb > k0) {
      const float a0 = sm.al_r[row0], a2 = sm.al_r[row2];
      o_acc0.x[0] *= a0;
      o_acc0.x[1] *= a0;
      o_acc0.x[4] *= a0;
      o_acc0.x[5] *= a0;
      o_acc0.x[2] *= a2;
      o_acc0.x[3] *= a2;
      o_acc0.x[6] *= a2;
      o_acc0.x[7] *= a2;
      if (rows > 16) {
        const float b0 = sm.al_r[16 + row0], b2 = sm.al_r[16 + row2];
        o_acc1.x[0] *= b0;
        o_acc1.x[1] *= b0;
        o_acc1.x[4] *= b0;
        o_acc1.x[5] *= b0;
        o_acc1.x[2] *= b2;
        o_acc1.x[3] *= b2;
        o_acc1.x[6] *= b2;
        o_acc1.x[7] *= b2;
      }
    }
    {
      wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb0;
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa0;
      wmma::load_matrix_sync(fb0, sm.kvs + 0 * QLD + warp * 16, QLD);
      wmma::load_matrix_sync(fa0, sm.ps + 0 * PLD + 0, PLD);
      wmma::mma_sync(o_acc0, fa0, fb0, o_acc0);
      if (rows > 16) {
        wmma::load_matrix_sync(fa0, sm.ps + 16 * PLD + 0, PLD);
        wmma::mma_sync(o_acc1, fa0, fb0, o_acc1);
      }
      wmma::load_matrix_sync(fb0, sm.kvs + 16 * QLD + warp * 16, QLD);
      wmma::load_matrix_sync(fa0, sm.ps + 0 * PLD + 16, PLD);
      wmma::mma_sync(o_acc0, fa0, fb0, o_acc0);
      if (rows > 16) {
        wmma::load_matrix_sync(fa0, sm.ps + 16 * PLD + 16, PLD);
        wmma::mma_sync(o_acc1, fa0, fb0, o_acc1);
      }
    }

    if (has_next) {
      __syncthreads();
      *reinterpret_cast<uint4*>(sm.kvs + j0 * QLD + c) = nk0;
      *reinterpret_cast<uint4*>(sm.kvs + j1 * QLD + c) = nk1;
      rv0 = nv0;
      rv1 = nv1;
      __syncthreads();
    }
  }

  // ---- Epilogue & Fused Merge ----
  if (active_splits == 1) {
    __syncthreads();
    wmma::store_matrix_sync(sm.os_half + warp * 16, o_acc0, OLD,
                            wmma::mem_row_major);
    __syncthreads();
    const int r_slot = tid >> 6;
    const int c4 = (tid & 63) << 2;
    const int n0 = min(rows, 16);
    for (int r = r_slot; r < n0; r += 8) {
      const float den = sm.l_r[r];
      const float inv_den = den > 0.f ? (1.f / fmaxf(den, 1.0e-20f)) : 0.f;
      const float4 num =
          *reinterpret_cast<const float4*>(sm.os_half + r * OLD + c4);
      write_gated_out4(a, t0 + r / a.G, kvh * a.G + r % a.G, c4, num, inv_den);
    }
    if (rows > 16) {
      __syncthreads();
      wmma::store_matrix_sync(sm.os_half + warp * 16, o_acc1, OLD,
                              wmma::mem_row_major);
      __syncthreads();
      for (int r16 = r_slot; 16 + r16 < rows; r16 += 8) {
        const int r = 16 + r16;
        const float den = sm.l_r[r];
        const float inv_den = den > 0.f ? (1.f / fmaxf(den, 1.0e-20f)) : 0.f;
        const float4 num =
            *reinterpret_cast<const float4*>(sm.os_half + r16 * OLD + c4);
        write_gated_out4(a, t0 + r / a.G, kvh * a.G + r % a.G, c4, num,
                         inv_den);
      }
    }
    return;
  }

  const int group_idx = static_cast<int>(req * gridDim.y + kvh);
  const long long grp_o_base =
      static_cast<long long>(group_idx) * a.S * (RT * D);
  float4* wo_split4 = reinterpret_cast<float4*>(
      a.ws_o + grp_o_base + static_cast<long long>(split) * (RT * D));

  __syncthreads();
  wmma::store_matrix_sync(sm.os_half + warp * 16, o_acc0, OLD,
                          wmma::mem_row_major);
  __syncthreads();
  const int n0 = min(rows, 16);
  for (int i = tid; i < n0 * 64; i += 512) {
    const int r = i >> 6, c4 = (i & 63) << 2;
    stcg_f4(wo_split4 + i,
            *reinterpret_cast<const float4*>(sm.os_half + r * OLD + c4));
  }
  if (rows > 16) {
    __syncthreads();
    wmma::store_matrix_sync(sm.os_half + warp * 16, o_acc1, OLD,
                            wmma::mem_row_major);
    __syncthreads();
    const int n1 = rows - 16;
    for (int i = tid; i < n1 * 64; i += 512) {
      const int r16 = i >> 6, c4 = (i & 63) << 2;
      stcg_f4(wo_split4 + 16 * 64 + i,
              *reinterpret_cast<const float4*>(sm.os_half + r16 * OLD + c4));
    }
  }
  if (tid < rows) {
    float2* bml = reinterpret_cast<float2*>(a.ws_ml) +
                  (static_cast<long long>(group_idx) * RT + tid) * a.S;
    stcg_f2(bml + split, make_float2(sm.m_r[tid], sm.l_r[tid]));
  }
  __syncthreads();

  if (tid == 0) {
    __threadfence();
    unsigned prev;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(prev)
                 : "l"(&g_qsa_dense_done[group_idx])
                 : "memory");
    const bool last = (prev == static_cast<unsigned>(active_splits - 1));
    sm.s_is_last = last;
    if (last) {
      asm volatile("st.global.cg.u32 [%0], 0;"
                   :
                   : "l"(&g_qsa_dense_done[group_idx])
                   : "memory");
    }
  }
  __syncthreads();
  if (!sm.s_is_last) return;
  __threadfence();

  // Warp-parallel reduction of (m, l) across active_splits (16 warps -> <=2
  // rows/warp)
  for (int r = warp; r < rows; r += 16) {
    const float2* bml = reinterpret_cast<const float2*>(a.ws_ml) +
                        (static_cast<long long>(group_idx) * RT + r) * a.S;
    const float2 ml = (lane < active_splits) ? ldcg_f2(bml + lane)
                                             : make_float2(-1.0e30f, 0.f);
    float M = (ml.y > 0.f) ? ml.x : -1.0e30f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
    }
    const float w = (ml.y > 0.f) ? exp2f(ml.x - M) : 0.f;
    if (lane < kMaxFusedSplits) sm.s_w[r][lane] = w;
    float den = w * ml.y;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      den += __shfl_xor_sync(0xffffffffu, den, o);
    }
    if (lane == 0) {
      sm.s_inv_den[r] = den > 0.f ? (1.f / fmaxf(den, 1.0e-20f)) : 0.f;
    }
  }
  __syncthreads();

  // 100% coalesced 4-split-unrolled L2 accumulation (64 threads = 256
  // floats/row!)
  const int r_slot = tid >> 6;
  const int col4 = tid & 63;
  const int c4 = col4 << 2;
  const float4* grp_o4 = reinterpret_cast<const float4*>(a.ws_o + grp_o_base);

  for (int r = r_slot; r < rows; r += 8) {
    const float4* row_o4 = grp_o4 + r * 64 + col4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    int s = 0;
    for (; s + 3 < active_splits; s += 4) {
      const float4 v0 = ldcg_f4(row_o4 + (s + 0) * (RT * 64));
      const float4 v1 = ldcg_f4(row_o4 + (s + 1) * (RT * 64));
      const float4 v2 = ldcg_f4(row_o4 + (s + 2) * (RT * 64));
      const float4 v3 = ldcg_f4(row_o4 + (s + 3) * (RT * 64));
      const float w0 = sm.s_w[r][s + 0];
      const float w1 = sm.s_w[r][s + 1];
      const float w2 = sm.s_w[r][s + 2];
      const float w3 = sm.s_w[r][s + 3];
      acc.x =
          fmaf(w3, v3.x, fmaf(w2, v2.x, fmaf(w1, v1.x, fmaf(w0, v0.x, acc.x))));
      acc.y =
          fmaf(w3, v3.y, fmaf(w2, v2.y, fmaf(w1, v1.y, fmaf(w0, v0.y, acc.y))));
      acc.z =
          fmaf(w3, v3.z, fmaf(w2, v2.z, fmaf(w1, v1.z, fmaf(w0, v0.z, acc.z))));
      acc.w =
          fmaf(w3, v3.w, fmaf(w2, v2.w, fmaf(w1, v1.w, fmaf(w0, v0.w, acc.w))));
    }
    for (; s < active_splits; ++s) {
      const float4 v0 = ldcg_f4(row_o4 + s * (RT * 64));
      const float w0 = sm.s_w[r][s];
      acc.x = fmaf(w0, v0.x, acc.x);
      acc.y = fmaf(w0, v0.y, acc.y);
      acc.z = fmaf(w0, v0.z, acc.z);
      acc.w = fmaf(w0, v0.w, acc.w);
    }
    write_gated_out4(a, t0 + r / a.G, kvh * a.G + r % a.G, c4, acc,
                     sm.s_inv_den[r]);
  }
}

// Fallback partial+merge for splits > 32 or nreq*HK > 1024
template <int NW>
__global__ void __launch_bounds__(32 * NW, 1) partial(Args a) {
  extern __shared__ __align__(16) unsigned char smem[];
  half* qs = reinterpret_cast<half*>(smem);
  half* ks = qs + RT * QLD;
  half* vs = ks + KT * QLD;
  half* ps = vs + KT * QLD;
  float* ss = reinterpret_cast<float*>(ps + RT * PLD);
  float* ss1 = ss + (NW >= 8 ? RT * SLD : 0);
  float* os = ss1 + RT * SLD;
  __shared__ float m_r[RT], l_r[RT], al_r[RT];
  __shared__ int lim_r[RT];
  const int split = blockIdx.x, kvh = blockIdx.y, req = blockIdx.z,
            tid = threadIdx.x, warp = tid / 32;
  int t0, nt;
  request_rows(a, req, t0, nt);
  const int rows = nt * a.G;
  int maxpos = -1;
  for (int t = t0; t < t0 + nt; ++t) maxpos = max(maxpos, get_pos(a, t));
  const int nkeys = maxpos + 1;
  const int per = ((nkeys + a.S - 1) / a.S + KT - 1) / KT * KT;
  const int k0 = split * per, k1 = min(nkeys, k0 + per);
  float* wml =
      a.ws_ml +
      ((static_cast<long long>(req) * gridDim.y + kvh) * a.S + split) * RT * 2;
  if (k0 >= k1) {
    if (tid < RT) {
      wml[tid * 2] = -1.0e20f;
      wml[tid * 2 + 1] = 0.f;
    }
    return;
  }
  for (int i = tid; i < RT * (D / 8); i += blockDim.x) {
    const int r = i / (D / 8), c = (i % (D / 8)) * 8;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (r < rows) {
      const int t = t0 + r / a.G, h = kvh * a.G + r % a.G;
      v = *reinterpret_cast<const uint4*>(a.q + t * a.sq_row + h * a.sq_head +
                                          c);
    }
    *reinterpret_cast<uint4*>(qs + r * QLD + c) = v;
  }
  if (tid < RT) {
    lim_r[tid] = tid < rows ? get_pos(a, t0 + tid / a.G) : -1;
    m_r[tid] = -1.0e20f;
    l_r[tid] = 0.f;
  }
  __syncthreads();
  const int* bt = a.block_table + req * a.stab;
  for (int kb = k0; kb < k1; kb += KT) {
    for (int i = tid; i < KT * (D / 8); i += blockDim.x) {
      const int j = i / (D / 8), c = (i % (D / 8)) * 8, key = kb + j;
      uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
      if (key < k1) {
        const long long page = bt[key / a.BS], off = key % a.BS;
        kv = *reinterpret_cast<const uint4*>(
            a.kc + page * a.sk_block + off * a.sk_tok + kvh * a.sk_head + c);
        vv = *reinterpret_cast<const uint4*>(
            a.vc + page * a.sv_block + off * a.sv_tok + kvh * a.sv_head + c);
      }
      *reinterpret_cast<uint4*>(ks + j * QLD + c) = kv;
      *reinterpret_cast<uint4*>(vs + j * QLD + c) = vv;
    }
    __syncthreads();
    if constexpr (NW >= 8) {
      if (warp < 8) {
        const int half_d = warp >> 2;
        const int tile_w = warp & 3;
        const int tr = tile_w >> 1, tc = tile_w & 1;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.f);
        const int k_beg = half_d * (D / 2);
#pragma unroll 1
        for (int k = k_beg; k < k_beg + (D / 2); k += 16) {
          wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
          wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb;
          wmma::load_matrix_sync(fa, qs + tr * 16 * QLD + k, QLD);
          wmma::load_matrix_sync(fb, ks + tc * 16 * QLD + k, QLD);
          wmma::mma_sync(acc, fa, fb, acc);
        }
        float* const dst = half_d ? ss1 : ss;
        wmma::store_matrix_sync(dst + tr * 16 * SLD + tc * 16, acc, SLD,
                                wmma::mem_row_major);
      }
    } else if (warp < 4) {
      const int tr = warp >> 1, tc = warp & 1;
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
      wmma::fill_fragment(acc, 0.f);
#pragma unroll 1
      for (int k = 0; k < D; k += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb;
        wmma::load_matrix_sync(fa, qs + tr * 16 * QLD + k, QLD);
        wmma::load_matrix_sync(fb, ks + tc * 16 * QLD + k, QLD);
        wmma::mma_sync(acc, fa, fb, acc);
      }
      wmma::store_matrix_sync(ss + tr * 16 * SLD + tc * 16, acc, SLD,
                              wmma::mem_row_major);
    }
    __syncthreads();
    if constexpr (NW >= 8) {
      if (tid < RT * 8) {
        const int r = tid >> 3, g = tid & 7, lim = lim_r[r];
        const int j0 = g * 4;
        const int s_off = r * SLD + j0;
        const float4 s0v = *reinterpret_cast<const float4*>(ss + s_off);
        const float4 s1v = *reinterpret_cast<const float4*>(ss1 + s_off);
        float sc0 = (kb + j0 + 0 <= lim && kb + j0 + 0 < k1)
                        ? (s0v.x + s1v.x) * a.scale_log2
                        : -1.0e20f;
        float sc1 = (kb + j0 + 1 <= lim && kb + j0 + 1 < k1)
                        ? (s0v.y + s1v.y) * a.scale_log2
                        : -1.0e20f;
        float sc2 = (kb + j0 + 2 <= lim && kb + j0 + 2 < k1)
                        ? (s0v.z + s1v.z) * a.scale_log2
                        : -1.0e20f;
        float sc3 = (kb + j0 + 3 <= lim && kb + j0 + 3 < k1)
                        ? (s0v.w + s1v.w) * a.scale_log2
                        : -1.0e20f;
        float mx = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
        const float m_old = m_r[r];
        mx = fmaxf(m_old, mx);
        const float p0 =
            (kb + j0 + 0 <= lim && kb + j0 + 0 < k1) ? exp2f(sc0 - mx) : 0.f;
        const float p1 =
            (kb + j0 + 1 <= lim && kb + j0 + 1 < k1) ? exp2f(sc1 - mx) : 0.f;
        const float p2 =
            (kb + j0 + 2 <= lim && kb + j0 + 2 < k1) ? exp2f(sc2 - mx) : 0.f;
        const float p3 =
            (kb + j0 + 3 <= lim && kb + j0 + 3 < k1) ? exp2f(sc3 - mx) : 0.f;
        ps[r * PLD + j0 + 0] = __float2half_rn(p0);
        ps[r * PLD + j0 + 1] = __float2half_rn(p1);
        ps[r * PLD + j0 + 2] = __float2half_rn(p2);
        ps[r * PLD + j0 + 3] = __float2half_rn(p3);
        float sum = (p0 + p1) + (p2 + p3);
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        sum += __shfl_xor_sync(0xffffffffu, sum, 4);
        if (g == 0) {
          const float alpha = exp2f(m_old - mx);
          l_r[r] = l_r[r] * alpha + sum;
          m_r[r] = mx;
          al_r[r] = alpha;
        }
      }
    } else if (tid < RT) {
      const int r = tid, lim = lim_r[r];
      float mx = m_r[r];
      float sc[KT];
#pragma unroll
      for (int j = 0; j < KT; ++j) {
        const bool ok = kb + j <= lim && kb + j < k1;
        sc[j] = ok ? ss[r * SLD + j] * a.scale_log2 : -1.0e20f;
        mx = fmaxf(mx, sc[j]);
      }
      const float alpha = exp2f(m_r[r] - mx);
      float sum = 0.f;
#pragma unroll
      for (int j = 0; j < KT; ++j) {
        const bool ok = kb + j <= lim && kb + j < k1;
        const float p = ok ? exp2f(sc[j] - mx) : 0.f;
        sum += p;
        ps[r * PLD + j] = __float2half_rn(p);
      }
      l_r[r] = l_r[r] * alpha + sum;
      m_r[r] = mx;
      al_r[r] = alpha;
    }
    __syncthreads();
    if (kb > k0) {
      for (int i = tid; i < RT * (D / 4); i += blockDim.x) {
        const int r = i / (D / 4);
        const int c4 = (i % (D / 4)) * 4;
        const float al = al_r[r];
        float4* const op4 = reinterpret_cast<float4*>(os + r * OLD + c4);
        float4 v = *op4;
        v.x *= al;
        v.y *= al;
        v.z *= al;
        v.w *= al;
        *op4 = v;
      }
      __syncthreads();
    }
    for (int tt = warp; tt < 2 * (D / 16); tt += NW) {
      const int tr = tt / (D / 16), tc = tt % (D / 16);
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
      if (kb > k0) {
        wmma::load_matrix_sync(acc, os + tr * 16 * OLD + tc * 16, OLD,
                               wmma::mem_row_major);
      } else {
        wmma::fill_fragment(acc, 0.f);
      }
#pragma unroll
      for (int k = 0; k < KT; k += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
        wmma::load_matrix_sync(fa, ps + tr * 16 * PLD + k, PLD);
        wmma::load_matrix_sync(fb, vs + k * QLD + tc * 16, QLD);
        wmma::mma_sync(acc, fa, fb, acc);
      }
      wmma::store_matrix_sync(os + tr * 16 * OLD + tc * 16, acc, OLD,
                              wmma::mem_row_major);
    }
    __syncthreads();
  }
  float* wo =
      a.ws_o +
      ((static_cast<long long>(req) * gridDim.y + kvh) * a.S + split) * RT * D;
  for (int i = tid; i < RT * (D / 4); i += blockDim.x) {
    const int r = i / (D / 4);
    const int c4 = (i % (D / 4)) * 4;
    reinterpret_cast<float4*>(wo)[i] =
        *reinterpret_cast<const float4*>(os + r * OLD + c4);
  }
  if (tid < RT) {
    wml[tid * 2] = m_r[tid];
    wml[tid * 2 + 1] = l_r[tid];
  }
}

__global__ void __launch_bounds__(64, 8) merge(Args a) {
  constexpr int MAXS = 128;
  __shared__ float w_s[MAXS], s_den;
  __shared__ int s_active;
  const int r = blockIdx.x, kvh = blockIdx.y, req = blockIdx.z,
            tid = threadIdx.x;
  int t0, nt;
  request_rows(a, req, t0, nt);
  if (r >= nt * a.G) return;
  const long long base = (static_cast<long long>(req) * gridDim.y + kvh) * a.S;
  if (tid < 32) {
    float M = -1.0e30f;
    int last_act = -1;
    for (int s = tid; s < a.S; s += 32) {
      const float2 ml = __ldg(reinterpret_cast<const float2*>(
          a.ws_ml + (base + s) * RT * 2 + r * 2));
      if (ml.y > 0.f) {
        M = fmaxf(M, ml.x);
        last_act = max(last_act, s);
      }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
      last_act = max(last_act, __shfl_xor_sync(0xffffffffu, last_act, o));
    }
    float den = 0.f;
    for (int s = tid; s <= last_act; s += 32) {
      const float2 ml = __ldg(reinterpret_cast<const float2*>(
          a.ws_ml + (base + s) * RT * 2 + r * 2));
      const float w = ml.y > 0.f ? exp2f(ml.x - M) : 0.f;
      w_s[s] = w;
      den += w * ml.y;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) den += __shfl_xor_sync(0xffffffffu, den, o);
    if (tid == 0) {
      s_den = den;
      s_active = last_act + 1;
    }
  }
  __syncthreads();
  const int act = s_active;
  const int c4 = tid * 4;
  float4 num = make_float4(0.f, 0.f, 0.f, 0.f);
  const float* op = a.ws_o + base * RT * D + r * D + c4;
  for (int s = 0; s < act; ++s) {
    const float w = w_s[s];
    if (w > 0.f) {
      const float4 v = __ldg(reinterpret_cast<const float4*>(
          op + static_cast<long long>(s) * RT * D));
      num.x += w * v.x;
      num.y += w * v.y;
      num.z += w * v.z;
      num.w += w * v.w;
    }
  }
  const float den = s_den;
  const float inv_den = den > 0.f ? (1.f / fmaxf(den, 1.0e-20f)) : 0.f;
  write_gated_out4(a, t0 + r / a.G, kvh * a.G + r % a.G, c4, num, inv_den);
}
}  // namespace qd

void qsa_dense_decode_sm70_out(torch::Tensor out, torch::Tensor q,
                               torch::Tensor kc, torch::Tensor vc,
                               torch::Tensor block_table,
                               torch::Tensor token_to_req, torch::Tensor pos,
                               std::optional<torch::Tensor> gate,
                               torch::Tensor ws_o, torch::Tensor ws_ml,
                               int64_t nreq, int64_t splits, int64_t nw) {
  qd::Args a{};
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == torch::kFloat16 &&
                  kc.scalar_type() == torch::kFloat16 &&
                  vc.scalar_type() == torch::kFloat16 &&
                  out.scalar_type() == torch::kFloat16,
              "qsa dense decode requires FP16 tensors");
  TORCH_CHECK(
      block_table.scalar_type() == torch::kInt32 &&
          token_to_req.scalar_type() == torch::kInt32 &&
          (pos.scalar_type() == torch::kInt32 ||
           pos.scalar_type() == torch::kInt64),
      "qsa dense decode requires int32 metadata (pos may be int32/int64)");
  TORCH_CHECK(kc.size(3) == qd::D && vc.size(3) == qd::D && q.size(2) == qd::D,
              "head size must be 256");
  const c10::cuda::CUDAGuard guard(q.device());
  a.q = reinterpret_cast<const half*>(q.data_ptr());
  a.kc = reinterpret_cast<const half*>(kc.data_ptr());
  a.vc = reinterpret_cast<const half*>(vc.data_ptr());
  a.block_table = block_table.data_ptr<int>();
  a.token_to_req = token_to_req.data_ptr<int>();
  if (pos.scalar_type() == torch::kInt64) {
    a.pos = nullptr;
    a.pos64 = pos.data_ptr<int64_t>();
  } else {
    a.pos = pos.data_ptr<int>();
    a.pos64 = nullptr;
  }
  a.out = reinterpret_cast<half*>(out.data_ptr());
  a.gate = gate ? reinterpret_cast<const half*>(gate->data_ptr()) : nullptr;
  a.ws_o = ws_o.data_ptr<float>();
  a.ws_ml = ws_ml.data_ptr<float>();
  a.sq_row = q.stride(0);
  a.sq_head = q.stride(1);
  a.sk_block = kc.stride(0);
  a.sk_tok = kc.stride(1);
  a.sk_head = kc.stride(2);
  a.sv_block = vc.stride(0);
  a.sv_tok = vc.stride(1);
  a.sv_head = vc.stride(2);
  a.so_row = out.stride(0);
  a.so_head = out.stride(1);
  if (gate) {
    a.sg_row = gate->stride(0);
    a.sg_head = gate->stride(1);
  }
  a.stab = block_table.stride(0);
  a.T = q.size(0);
  a.HQ = q.size(1);
  const int HK = kc.size(2);
  a.G = a.HQ / HK;
  a.BS = kc.size(1);
  a.S = splits;
  a.scale_log2 =
      (1.0f / sqrtf(static_cast<float>(qd::D))) * 1.4426950408889634f;
  TORCH_CHECK(a.G > 0 && a.G <= qd::RT && (nreq > 1 || a.T <= qd::RT / a.G),
              "rows per request must fit in 32");
  TORCH_CHECK(splits >= 1 && splits <= 128, "splits");
  TORCH_CHECK(ws_o.numel() >= nreq * HK * splits * qd::RT * qd::D &&
              ws_ml.numel() >= nreq * HK * splits * qd::RT * 2);
  auto st = at::cuda::getCurrentCUDAStream();
  constexpr bool disable_fused = false;
  const int max_r_qh = std::min(8, qd::RT / a.G);
  if (!disable_fused && nreq >= 2 && a.G == 4 && splits <= qd::kMaxG4Splits &&
      nreq * HK <= qd::kMaxFusedGroups) {
    static bool init_g4_carveout[16] = {};
    const int dev = q.device().index();
    if (dev >= 0 && dev < 16 && !init_g4_carveout[dev]) {
      cudaFuncSetAttribute(qd::qsa_dense_g4_m8_w8_kernel,
                           cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      init_g4_carveout[dev] = true;
    }
    const int groups = static_cast<int>(nreq * HK);
    int eff_splits = static_cast<int>(splits);
    if (splits == 16 && groups <= 8) {
      eff_splits = (groups == 2) ? 40 : ((groups == 3) ? 26 : 20);
    }
    qd::Args a_g4 = a;
    a_g4.S = eff_splits;
    const int64_t req_o =
        static_cast<int64_t>(groups) * eff_splits * qd::RT * qd::D;
    const int64_t req_ml =
        static_cast<int64_t>(groups) * eff_splits * qd::RT * 2;
    if (ws_o.numel() < req_o || ws_ml.numel() < req_ml) {
      TORCH_CHECK(groups * eff_splits <= qd::kMaxG4WsSlots,
                  "qsa_dense_g4 workspace slot overflow");
      a_g4.ws_o = nullptr;
      a_g4.ws_ml = nullptr;
    }
    qd::qsa_dense_g4_m8_w8_kernel<<<dim3(eff_splits, HK, nreq), 256, 0, st>>>(
        a_g4, static_cast<int>(nreq));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  if (!disable_fused && splits <= qd::kMaxFusedSplits &&
      (a.G >= 4 || (nreq == 1 && a.T <= max_r_qh)) &&
      nreq * a.HQ <= qd::kMaxFusedGroups) {
    static int num_sms[16] = {};
    const int dev = q.device().index();
    if (dev >= 0 && dev < 16 && num_sms[dev] == 0) {
      num_sms[dev] =
          at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
      cudaFuncSetAttribute(qd::qsa_dense_m8_w8_kernel<true>,
                           cudaFuncAttributePreferredSharedMemoryCarveout, 33);
      cudaFuncSetAttribute(qd::qsa_dense_m8_w8_kernel<false>,
                           cudaFuncAttributePreferredSharedMemoryCarveout, 33);
    }
    const int sms = (dev >= 0 && dev < 16) ? num_sms[dev] : 80;
    constexpr bool disable_coop = false;
    if (!disable_coop && splits * a.HQ * nreq <= sms) {
      qd::qsa_dense_m8_w8_kernel<true>
          <<<dim3(splits, a.HQ, nreq), 256, 0, st>>>(a, static_cast<int>(nreq),
                                                     max_r_qh);
    } else {
      qd::qsa_dense_m8_w8_kernel<false>
          <<<dim3(splits, a.HQ, nreq), 256, 0, st>>>(a, static_cast<int>(nreq),
                                                     max_r_qh);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  if (!disable_fused && splits <= qd::kMaxFusedSplits &&
      nreq * HK <= qd::kMaxFusedGroups) {
    static bool init_carveout[16] = {};
    const int dev = q.device().index();
    if (dev >= 0 && dev < 16 && !init_carveout[dev]) {
      cudaFuncSetAttribute(qd::qsa_dense_fused_w16_kernel,
                           cudaFuncAttributePreferredSharedMemoryCarveout, 33);
      init_carveout[dev] = true;
    }
    qd::qsa_dense_fused_w16_kernel<<<dim3(splits, HK, nreq), 512, 0, st>>>(a);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  auto go = [&](auto w) {
    constexpr int NWV = decltype(w)::value;
    const size_t sm =
        (qd::RT * qd::QLD + 2 * qd::KT * qd::QLD + qd::RT * qd::PLD) * 2 +
        ((NWV >= 8 ? 2 : 1) * qd::RT * qd::SLD + qd::RT * qd::OLD) * 4;
    static bool init[16] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (!init[dev & 15]) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(
          qd::partial<NWV>, cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(sm)));
      init[dev & 15] = true;
    }
    qd::partial<NWV><<<dim3(splits, HK, nreq), 32 * NWV, sm, st>>>(a);
  };
  if (nw == 16)
    go(std::integral_constant<int, 16>{});
  else if (nw == 8)
    go(std::integral_constant<int, 8>{});
  else
    go(std::integral_constant<int, 4>{});
  qd::merge<<<dim3(qd::RT, HK, nreq), 64, 0, st>>>(a);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace qpi {

__device__ __forceinline__ int64_t load_idx(const void* ptr, bool is_i64,
                                            int64_t off) {
  return is_i64 ? static_cast<const int64_t*>(ptr)[off]
                : static_cast<int64_t>(static_cast<const int32_t*>(ptr)[off]);
}

template <bool CosIsHalf>
__device__ __forceinline__ void norm_rope_d128(
    float x0, float x1, float x2, float x3, int64_t pos_t, int64_t pos_h,
    int64_t pos_w, const void* __restrict__ cos_sin_ptr, int64_t cos_sin_stride,
    const half* __restrict__ norm_w, float eps, bool is_mrope, int mrope_h,
    int mrope_w, half& o0, half& o1, half& o2, half& o3) {
  const int lane = threadIdx.x & 31;
  float sq = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
#pragma unroll
  for (int s = 16; s > 0; s >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, s);
  }
  const float rrms = rsqrtf(sq * (1.0f / 128.0f) + eps);
  const float w0 = __half2float(__ldg(norm_w + lane)) + 1.0f;
  const float w1 = __half2float(__ldg(norm_w + lane + 32)) + 1.0f;
  const float w2 = __half2float(__ldg(norm_w + lane + 64)) + 1.0f;
  const float w3 = __half2float(__ldg(norm_w + lane + 96)) + 1.0f;

  int64_t pos = pos_t;
  if (is_mrope) {
    const int rem = lane % 3;
    if (rem == 1 && lane <= 3 * mrope_h) {
      pos = pos_h;
    } else if (rem == 2 && lane <= 3 * mrope_w) {
      pos = pos_w;
    }
  }
  const int64_t cs_off = pos * cos_sin_stride + lane;
  if constexpr (CosIsHalf) {
    const half* cs = static_cast<const half*>(cos_sin_ptr);
    const half ch = __ldg(cs + cs_off);
    const half sh = __ldg(cs + cs_off + 32);
    const half r0 = __float2half_rn(x0 * rrms * w0);
    const half r1 = __float2half_rn(x1 * rrms * w1);
    o0 = __hsub(__hmul(r0, ch), __hmul(r1, sh));
    o1 = __hadd(__hmul(r1, ch), __hmul(r0, sh));
    o2 = __float2half_rn(x2 * rrms * w2);
    o3 = __float2half_rn(x3 * rrms * w3);
  } else {
    const float* cs = static_cast<const float*>(cos_sin_ptr);
    const float cf = __ldg(cs + cs_off);
    const float sf = __ldg(cs + cs_off + 32);
    const float r0 = x0 * rrms * w0;
    const float r1 = x1 * rrms * w1;
    o0 = __float2half_rn(r0 * cf - r1 * sf);
    o1 = __float2half_rn(r1 * cf + r0 * sf);
    o2 = __float2half_rn(x2 * rrms * w2);
    o3 = __float2half_rn(x3 * rrms * w3);
  }
}

struct PreIdxArgs {
  const half* q;
  int64_t q_st0;
  const half* k;
  int64_t k_st0;
  const void* pos;
  bool pos_i64;
  int64_t pos_st_axis, pos_st_tok;
  const void* q_pos;
  bool q_pos_i64;
  int64_t q_pos_st_axis, q_pos_st_tok;
  const void* cos_sin;
  int64_t cos_sin_rows;
  const half* q_nw;
  const half* k_nw;
  float eps;
  half* q_out;
  int64_t q_out_st0, q_out_st1;
  half* state_cache;
  int64_t sc_st0, sc_st1;
  const void* state_slots;
  bool state_slots_i64;
  const void* state_table;
  bool state_table_i64;
  int64_t state_table_st0;
  const void* query_start_loc;
  bool qsl_i64;
  const void* logical_pos;
  bool lpos_i64;
  const void* comp_slots;
  bool cslots_i64;
  const void* k_work_meta;
  bool kwm_i64;
  half* comp_cache;
  int64_t cc_st0, cc_st1;
  int num_tokens, q_num_tokens, num_state_blocks, num_comp_blocks;
  int num_k_work, hq, compress_ratio, state_size, comp_page_size;
  int mrope_h, mrope_w;
  bool is_2d_pos, is_k_mrope, cache_has_rope_pos;
};

template <bool CosIsHalf>
__global__ void __launch_bounds__(256, 2)
    qsa_pre_indexer_d128_kernel(PreIdxArgs a) {
  const int pid = blockIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  if (pid >= a.num_k_work) {
    const int tok = pid - a.num_k_work;
    if (tok >= a.q_num_tokens || warp >= a.hq) return;
    const half* qp = a.q + static_cast<int64_t>(tok) * a.q_st0 + warp * 128;
    const float x0 = __half2float(__ldg(qp + lane));
    const float x1 = __half2float(__ldg(qp + lane + 32));
    const float x2 = __half2float(__ldg(qp + lane + 64));
    const float x3 = __half2float(__ldg(qp + lane + 96));
    const int64_t pt = load_idx(a.q_pos, a.q_pos_i64,
                                static_cast<int64_t>(tok) * a.q_pos_st_tok);
    int64_t ph = pt, pw = pt;
    if (a.is_2d_pos) {
      ph = load_idx(
          a.q_pos, a.q_pos_i64,
          a.q_pos_st_axis + static_cast<int64_t>(tok) * a.q_pos_st_tok);
      pw = load_idx(
          a.q_pos, a.q_pos_i64,
          2 * a.q_pos_st_axis + static_cast<int64_t>(tok) * a.q_pos_st_tok);
    }
    half o0, o1, o2, o3;
    norm_rope_d128<CosIsHalf>(x0, x1, x2, x3, pt, ph, pw, a.cos_sin, 64, a.q_nw,
                              a.eps, a.is_2d_pos, a.mrope_h, a.mrope_w, o0, o1,
                              o2, o3);
    half* qop = a.q_out + static_cast<int64_t>(tok) * a.q_out_st0 +
                static_cast<int64_t>(warp) * a.q_out_st1;
    qop[lane] = o0;
    qop[lane + 32] = o1;
    qop[lane + 64] = o2;
    qop[lane + 96] = o3;
    return;
  }

  // K work CTA: warp 0 handles compression, then all 8 warps commit raw state.
  const int64_t request = load_idx(a.k_work_meta, a.kwm_i64, pid * 2);
  const int64_t work_in_req = load_idx(a.k_work_meta, a.kwm_i64, pid * 2 + 1);
  if (request < 0) return;

  const int64_t q_start = load_idx(a.query_start_loc, a.qsl_i64, request);
  const int64_t q_end = load_idx(a.query_start_loc, a.qsl_i64, request + 1);
  const int64_t q_len = q_end - q_start;
  const int64_t chunk_end = load_idx(a.logical_pos, a.lpos_i64, q_end - 1);
  const int64_t chunk_start = chunk_end - q_len + 1;
  const int64_t num_groups =
      (chunk_end + 1) / a.compress_ratio - chunk_start / a.compress_ratio;

  __shared__ float s_pool[8][128];
  const bool do_comp = (work_in_req < num_groups);
  int64_t cslot = -1;
  int64_t first_pos = 0;
  int64_t safe_sblk = 0;
  bool sblk_ok = false;
  bool valid = false;

  if (do_comp) {
    const int64_t first_boundary =
        ((chunk_start + a.compress_ratio) / a.compress_ratio) *
            a.compress_ratio -
        1;
    const int64_t end_pos = first_boundary + work_in_req * a.compress_ratio;
    first_pos = end_pos - (a.compress_ratio - 1);
    const int64_t b_tok = q_start + end_pos - chunk_start;
    const bool valid_tok =
        (b_tok >= q_start) && (b_tok < q_end) && (b_tok < a.num_tokens);
    cslot = valid_tok ? load_idx(a.comp_slots, a.cslots_i64, b_tok) : -1;
    valid =
        valid_tok && (cslot >= 0) &&
        (cslot < static_cast<int64_t>(a.num_comp_blocks) * a.comp_page_size);
    if (valid) {
      const int64_t sblk = load_idx(a.state_table, a.state_table_i64,
                                    request * a.state_table_st0);
      sblk_ok = (sblk >= 0) && (sblk < a.num_state_blocks);
      safe_sblk = sblk > 0 ? sblk : 0;
      float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
      for (int g = warp; g < a.compress_ratio; g += 8) {
        const int64_t sp = first_pos + g;
        if (sp >= chunk_start) {
          const int64_t st = q_start + sp - chunk_start;
          if (st >= q_start && st < q_end && st < a.num_tokens) {
            const half* kp = a.k + st * a.k_st0;
            s0 += __half2float(__ldg(kp + lane));
            s1 += __half2float(__ldg(kp + lane + 32));
            s2 += __half2float(__ldg(kp + lane + 64));
            s3 += __half2float(__ldg(kp + lane + 96));
          }
        } else if (sblk_ok) {
          const half* cp = a.state_cache + safe_sblk * a.sc_st0 +
                           (sp % a.state_size) * a.sc_st1;
          s0 += __half2float(cp[lane]);
          s1 += __half2float(cp[lane + 32]);
          s2 += __half2float(cp[lane + 64]);
          s3 += __half2float(cp[lane + 96]);
        }
      }
      s_pool[warp][lane] = s0;
      s_pool[warp][lane + 32] = s1;
      s_pool[warp][lane + 64] = s2;
      s_pool[warp][lane + 96] = s3;
    }
    __syncthreads();

    if (warp == 0 && valid) {
      float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        s0 += s_pool[w][lane];
        s1 += s_pool[w][lane + 32];
        s2 += s_pool[w][lane + 64];
        s3 += s_pool[w][lane + 96];
      }
      const float inv_cr = 1.0f / static_cast<float>(a.compress_ratio);
      const float p0 = __half2float(__float2half_rn(s0 * inv_cr));
      const float p1 = __half2float(__float2half_rn(s1 * inv_cr));
      const float p2 = __half2float(__float2half_rn(s2 * inv_cr));
      const float p3 = __half2float(__float2half_rn(s3 * inv_cr));

      int64_t pt = first_pos, ph = first_pos, pw = first_pos;
      if (a.cache_has_rope_pos) {
        if (first_pos >= chunk_start) {
          const int64_t ft = q_start + first_pos - chunk_start;
          if (ft >= q_start && ft < q_end && ft < a.num_tokens) {
            pt = load_idx(a.pos, a.pos_i64, ft * a.pos_st_tok);
            if (a.is_2d_pos) {
              ph =
                  load_idx(a.pos, a.pos_i64, a.pos_st_axis + ft * a.pos_st_tok);
              pw = load_idx(a.pos, a.pos_i64,
                            2 * a.pos_st_axis + ft * a.pos_st_tok);
            } else {
              ph = pt;
              pw = pt;
            }
          } else {
            pt = ph = pw = 0;
          }
        } else if (sblk_ok) {
          const int64_t* tail = reinterpret_cast<const int64_t*>(
              a.state_cache + safe_sblk * a.sc_st0 +
              (first_pos % a.state_size) * a.sc_st1 + 128);
          const int64_t max_r = a.cos_sin_rows - 1;
          pt = min(max(tail[0], int64_t(0)), max_r);
          ph = min(max(tail[1], int64_t(0)), max_r);
          pw = min(max(tail[2], int64_t(0)), max_r);
        } else {
          pt = ph = pw = 0;
        }
      }
      half o0, o1, o2, o3;
      norm_rope_d128<CosIsHalf>(p0, p1, p2, p3, pt, ph, pw, a.cos_sin, 64,
                                a.k_nw, a.eps, a.is_k_mrope, a.mrope_h,
                                a.mrope_w, o0, o1, o2, o3);
      const int64_t cblk = cslot / a.comp_page_size;
      const int64_t crow = cslot % a.comp_page_size;
      half* dst = a.comp_cache + cblk * a.cc_st0 + crow * a.cc_st1;
      dst[lane] = o0;
      dst[lane + 32] = o1;
      dst[lane + 64] = o2;
      dst[lane + 96] = o3;
    }

    // Wait for warp 0 to finish reading state_cache tail before overwriting
    // ring
    __syncthreads();
  }

  if (work_in_req == 0) {
    const int64_t num_state_rows =
        q_len < a.state_size ? q_len : static_cast<int64_t>(a.state_size);
    for (int64_t so = warp; so < num_state_rows; so += 8) {
      const int64_t tok = q_end - num_state_rows + so;
      if (tok < q_start || tok >= q_end || tok >= a.num_tokens) continue;
      const int64_t slot = load_idx(a.state_slots, a.state_slots_i64, tok);
      if (slot < 0 ||
          slot >= static_cast<int64_t>(a.num_state_blocks) * a.state_size) {
        continue;
      }
      half* srow = a.state_cache + (slot / a.state_size) * a.sc_st0 +
                   (slot % a.state_size) * a.sc_st1;
      const half* kp = a.k + tok * a.k_st0;
      // 32 lanes x 8B uint2 = 256B = 128 halves coalesced (8B-safe even when
      // sc_st1 = 140 halves = 280B with 24B RoPE tail).
      if (((reinterpret_cast<uintptr_t>(srow) |
            reinterpret_cast<uintptr_t>(kp)) &
           7u) == 0) {
        reinterpret_cast<uint2*>(srow)[lane] =
            __ldg(reinterpret_cast<const uint2*>(kp) + lane);
      } else {
        srow[lane] = __ldg(kp + lane);
        srow[lane + 32] = __ldg(kp + lane + 32);
        srow[lane + 64] = __ldg(kp + lane + 64);
        srow[lane + 96] = __ldg(kp + lane + 96);
      }
      if (a.cache_has_rope_pos && lane == 0) {
        const int64_t pt = load_idx(a.pos, a.pos_i64, tok * a.pos_st_tok);
        int64_t ph = pt, pw = pt;
        if (a.is_2d_pos) {
          ph = load_idx(a.pos, a.pos_i64, a.pos_st_axis + tok * a.pos_st_tok);
          pw = load_idx(a.pos, a.pos_i64,
                        2 * a.pos_st_axis + tok * a.pos_st_tok);
        }
        int64_t* tail = reinterpret_cast<int64_t*>(srow + 128);
        tail[0] = pt;
        tail[1] = ph;
        tail[2] = pw;
      }
    }
  }
}

void qsa_pre_indexer_sm70_out(
    torch::Tensor q, torch::Tensor k, torch::Tensor positions,
    torch::Tensor q_positions, torch::Tensor cos_sin_cache,
    torch::Tensor q_norm_weight, torch::Tensor k_norm_weight, double eps,
    torch::Tensor q_out, torch::Tensor state_cache, torch::Tensor state_slots,
    torch::Tensor state_block_table, torch::Tensor query_start_loc,
    torch::Tensor logical_positions, torch::Tensor compressed_cache,
    torch::Tensor compressed_slots, torch::Tensor k_work_metadata,
    int64_t compress_ratio, int64_t mrope_h, int64_t mrope_w, bool is_k_mrope,
    bool cache_has_rope_pos, bool skip_q) {
  const c10::cuda::CUDAGuard guard(k.device());
  const int num_tokens = static_cast<int>(k.size(0));
  if (num_tokens == 0) return;
  const int q_num_tokens = static_cast<int>(q.size(0));
  const int hq = static_cast<int>(q_out.size(1));
  const int head_dim = static_cast<int>(q_out.size(2));
  TORCH_CHECK(head_dim == 128 && hq <= 8 && q.scalar_type() == at::kHalf &&
                  k.scalar_type() == at::kHalf &&
                  q_out.scalar_type() == at::kHalf &&
                  state_cache.scalar_type() == at::kHalf &&
                  compressed_cache.scalar_type() == at::kHalf,
              "qsa_pre_indexer_sm70_out requires FP16 D=128 HQ<=8");
  PreIdxArgs a{};
  a.q = reinterpret_cast<const half*>(q.data_ptr());
  a.q_st0 = q.stride(0);
  a.k = reinterpret_cast<const half*>(k.data_ptr());
  a.k_st0 = k.stride(0);
  a.is_2d_pos = positions.dim() == 2;
  a.pos = positions.data_ptr();
  a.pos_i64 = positions.scalar_type() == at::kLong;
  a.pos_st_axis = a.is_2d_pos ? positions.stride(0) : 0;
  a.pos_st_tok = a.is_2d_pos ? positions.stride(1) : positions.stride(0);
  a.q_pos = q_positions.data_ptr();
  a.q_pos_i64 = q_positions.scalar_type() == at::kLong;
  a.q_pos_st_axis = a.is_2d_pos ? q_positions.stride(0) : 0;
  a.q_pos_st_tok = a.is_2d_pos ? q_positions.stride(1) : q_positions.stride(0);
  a.cos_sin = cos_sin_cache.data_ptr();
  a.cos_sin_rows = cos_sin_cache.size(0);
  a.q_nw = reinterpret_cast<const half*>(q_norm_weight.data_ptr());
  a.k_nw = reinterpret_cast<const half*>(k_norm_weight.data_ptr());
  a.eps = static_cast<float>(eps);
  a.q_out = reinterpret_cast<half*>(q_out.data_ptr());
  a.q_out_st0 = q_out.stride(0);
  a.q_out_st1 = q_out.stride(1);
  a.state_cache = reinterpret_cast<half*>(state_cache.data_ptr());
  a.sc_st0 = state_cache.stride(0);
  a.sc_st1 = state_cache.stride(1);
  a.state_slots = state_slots.data_ptr();
  a.state_slots_i64 = state_slots.scalar_type() == at::kLong;
  a.state_table = state_block_table.data_ptr();
  a.state_table_i64 = state_block_table.scalar_type() == at::kLong;
  a.state_table_st0 = state_block_table.stride(0);
  a.query_start_loc = query_start_loc.data_ptr();
  a.qsl_i64 = query_start_loc.scalar_type() == at::kLong;
  a.logical_pos = logical_positions.data_ptr();
  a.lpos_i64 = logical_positions.scalar_type() == at::kLong;
  a.comp_slots = compressed_slots.data_ptr();
  a.cslots_i64 = compressed_slots.scalar_type() == at::kLong;
  a.k_work_meta = k_work_metadata.data_ptr();
  a.kwm_i64 = k_work_metadata.scalar_type() == at::kLong;
  a.comp_cache = reinterpret_cast<half*>(compressed_cache.data_ptr());
  a.cc_st0 = compressed_cache.stride(0);
  a.cc_st1 = compressed_cache.stride(1);
  a.num_tokens = num_tokens;
  a.q_num_tokens = q_num_tokens;
  a.num_state_blocks = static_cast<int>(state_cache.size(0));
  a.num_comp_blocks = static_cast<int>(compressed_cache.size(0));
  a.num_k_work = static_cast<int>(k_work_metadata.size(0));
  a.hq = hq;
  a.compress_ratio = static_cast<int>(compress_ratio);
  a.state_size = static_cast<int>(state_cache.size(1));
  a.comp_page_size = static_cast<int>(compressed_cache.size(1));
  a.mrope_h = static_cast<int>(mrope_h);
  a.mrope_w = static_cast<int>(mrope_w);
  a.is_k_mrope = is_k_mrope;
  a.cache_has_rope_pos = cache_has_rope_pos;

  const int grid = a.num_k_work + (skip_q ? 0 : q_num_tokens);
  if (grid <= 0) return;
  auto st = at::cuda::getCurrentCUDAStream();
  if (cos_sin_cache.scalar_type() == at::kHalf) {
    qsa_pre_indexer_d128_kernel<true><<<grid, 256, 0, st>>>(a);
  } else {
    TORCH_CHECK(cos_sin_cache.scalar_type() == at::kFloat,
                "qsa_pre_indexer_sm70_out: cos_sin_cache must be fp16 or fp32");
    qsa_pre_indexer_d128_kernel<false><<<grid, 256, 0, st>>>(a);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

struct FusedDensePrepIdxArgs {
  // Main QSA D=256 prep (warps 0..main_hq)
  const half* qkv;
  int ld_qkv;
  const void* prep_cos_sin;
  int prep_rot;
  const half* prep_qw;
  const half* prep_kw;
  float prep_eps;
  half* prep_query;
  half* kc;
  half* vc;
  const void* main_slots;
  bool main_slots_i64;
  int64_t main_slots_st0;
  int main_bs;
  int64_t sk_block, sk_tok, sv_block, sv_tok;
  int main_hq;

  // Pre-indexer D=128 K-work (skip_q=true)
  const half* idx_k;
  int64_t idx_k_st0;
  const void* pos;
  bool pos_i64;
  int64_t pos_st_axis, pos_st_tok;
  const void* idx_cos_sin;
  int64_t idx_cos_sin_rows;
  const half* idx_k_nw;
  float idx_eps;
  half* state_cache;
  int64_t sc_st0, sc_st1;
  const void* state_slots;
  bool state_slots_i64;
  const void* state_table;
  bool state_table_i64;
  int64_t state_table_st0;
  const void* query_start_loc;
  bool qsl_i64;
  const void* logical_pos;
  bool lpos_i64;
  const void* comp_slots;
  bool cslots_i64;
  const void* k_work_meta;
  bool kwm_i64;
  half* comp_cache;
  int64_t cc_st0, cc_st1;
  int num_tokens, num_state_blocks, num_comp_blocks;
  int num_k_work, compress_ratio, state_size, comp_page_size;
  int mrope_h, mrope_w;
  bool is_2d_pos, is_k_mrope, cache_has_rope_pos;
};

template <bool PrepCosHalf, bool IdxCosHalf>
__global__ void __launch_bounds__(256, 4)
    qsa_dense_pre_indexer_and_prep_d128_kernel(FusedDensePrepIdxArgs a) {
  const int bid = blockIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  if (bid < a.num_tokens) {
    // Main QSA D=256 prep (bit-exact to qp::prep, native int32/int64 pos &
    // slot)
    constexpr int D = 256;
    if (warp > a.main_hq) return;
    const int t = bid;
    const bool is_k = (warp == a.main_hq);
    const half* src = a.qkv + static_cast<int64_t>(t) * a.ld_qkv +
                      (is_k ? a.main_hq * 2 * D : warp * 2 * D) + lane * 8;
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(src));
    const half* xh = reinterpret_cast<const half*>(&raw);
    const half* w = (is_k ? a.prep_kw : a.prep_qw) + lane * 8;
    const uint4 wraw = __ldg(reinterpret_cast<const uint4*>(w));
    const half* wh = reinterpret_cast<const half*>(&wraw);
    float x[8], ss = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      x[j] = __half2float(xh[j]);
      ss += x[j] * x[j];
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv = rsqrtf(ss / D + a.prep_eps);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      x[j] = __half2float(
          __float2half_rn(x[j] * inv * (1.f + __half2float(wh[j]))));
    }
    const int half_rot = a.prep_rot >> 1;
    const int d0 = lane << 3;
    const int sh_off = half_rot >> 3;
    float px[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float up = __shfl_down_sync(0xffffffffu, x[j], sh_off);
      const float dn = __shfl_up_sync(0xffffffffu, x[j], sh_off);
      px[j] = (d0 < half_rot) ? up : dn;
    }
    if (d0 < a.prep_rot) {
      const int64_t p =
          load_idx(a.pos, a.pos_i64, static_cast<int64_t>(t) * a.pos_st_tok);
      const bool first = d0 < half_rot;
      const int i0 = first ? d0 : (d0 - half_rot);
      if constexpr (PrepCosHalf) {
        const half* cs =
            static_cast<const half*>(a.prep_cos_sin) + p * a.prep_rot;
        if ((reinterpret_cast<uintptr_t>(cs + i0) & 15u) == 0 &&
            (reinterpret_cast<uintptr_t>(cs + half_rot + i0) & 15u) == 0) {
          const uint4 cv = __ldg(reinterpret_cast<const uint4*>(cs + i0));
          const uint4 sv =
              __ldg(reinterpret_cast<const uint4*>(cs + half_rot + i0));
          const half* ch = reinterpret_cast<const half*>(&cv);
          const half* sh = reinterpret_cast<const half*>(&sv);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const float c = __half2float(ch[j]);
            const float s = __half2float(sh[j]);
            x[j] = first ? x[j] * c - px[j] * s : x[j] * c + px[j] * s;
          }
        } else {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const float c = __half2float(__ldg(cs + i0 + j));
            const float s = __half2float(__ldg(cs + half_rot + i0 + j));
            x[j] = first ? x[j] * c - px[j] * s : x[j] * c + px[j] * s;
          }
        }
      } else {
        const float* cs =
            static_cast<const float*>(a.prep_cos_sin) + p * a.prep_rot;
        if ((reinterpret_cast<uintptr_t>(cs + i0) & 15u) == 0 &&
            (reinterpret_cast<uintptr_t>(cs + half_rot + i0) & 15u) == 0) {
          const float4 c0 = __ldg(reinterpret_cast<const float4*>(cs + i0));
          const float4 c1 = __ldg(reinterpret_cast<const float4*>(cs + i0 + 4));
          const float4 s0 =
              __ldg(reinterpret_cast<const float4*>(cs + half_rot + i0));
          const float4 s1 =
              __ldg(reinterpret_cast<const float4*>(cs + half_rot + i0 + 4));
          const float cf[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
          const float sf[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            x[j] = first ? x[j] * cf[j] - px[j] * sf[j]
                         : x[j] * cf[j] + px[j] * sf[j];
          }
        } else {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const float c = __ldg(cs + i0 + j);
            const float s = __ldg(cs + half_rot + i0 + j);
            x[j] = first ? x[j] * c - px[j] * s : x[j] * c + px[j] * s;
          }
        }
      }
    }
    uint4 outv;
    half* oh = reinterpret_cast<half*>(&outv);
#pragma unroll
    for (int j = 0; j < 8; ++j) oh[j] = __float2half_rn(x[j]);
    if (!is_k) {
      *reinterpret_cast<uint4*>(
          a.prep_query + (static_cast<int64_t>(t) * a.main_hq + warp) * D +
          lane * 8) = outv;
    } else {
      const int64_t sl =
          load_idx(a.main_slots, a.main_slots_i64, t * a.main_slots_st0);
      if (sl >= 0) {
        const bool pow2 = (a.main_bs & (a.main_bs - 1)) == 0;
        const int bsh = __ffs(a.main_bs) - 1;
        const int64_t blk = pow2 ? (sl >> bsh) : (sl / a.main_bs);
        const int64_t off = pow2 ? (sl & (a.main_bs - 1)) : (sl % a.main_bs);
        *reinterpret_cast<uint4*>(a.kc + blk * a.sk_block + off * a.sk_tok +
                                  lane * 8) = outv;
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(
            a.qkv + static_cast<int64_t>(t) * a.ld_qkv + a.main_hq * 2 * D + D +
            lane * 8));
        *reinterpret_cast<uint4*>(a.vc + blk * a.sv_block + off * a.sv_tok +
                                  lane * 8) = v;
      }
    }
    return;
  }

  // Pre-indexer D=128 K-work CTA (bit-exact to qsa_pre_indexer_d128_kernel)
  const int pid = bid - a.num_tokens;
  const int64_t request = load_idx(a.k_work_meta, a.kwm_i64, pid * 2);
  const int64_t work_in_req = load_idx(a.k_work_meta, a.kwm_i64, pid * 2 + 1);
  if (request < 0) return;

  const int64_t q_start = load_idx(a.query_start_loc, a.qsl_i64, request);
  const int64_t q_end = load_idx(a.query_start_loc, a.qsl_i64, request + 1);
  const int64_t q_len = q_end - q_start;
  const int64_t chunk_end = load_idx(a.logical_pos, a.lpos_i64, q_end - 1);
  const int64_t chunk_start = chunk_end - q_len + 1;
  const int64_t num_groups =
      (chunk_end + 1) / a.compress_ratio - chunk_start / a.compress_ratio;

  __shared__ float s_pool[8][128];
  const bool do_comp = (work_in_req < num_groups);
  if (do_comp) {
    const int64_t first_boundary =
        ((chunk_start + a.compress_ratio) / a.compress_ratio) *
            a.compress_ratio -
        1;
    const int64_t end_pos = first_boundary + work_in_req * a.compress_ratio;
    const int64_t first_pos = end_pos - (a.compress_ratio - 1);
    const int64_t b_tok = q_start + end_pos - chunk_start;
    const bool valid_tok =
        (b_tok >= q_start) && (b_tok < q_end) && (b_tok < a.num_tokens);
    const int64_t cslot =
        valid_tok ? load_idx(a.comp_slots, a.cslots_i64, b_tok) : -1;
    const bool valid =
        valid_tok && (cslot >= 0) &&
        (cslot < static_cast<int64_t>(a.num_comp_blocks) * a.comp_page_size);
    int64_t safe_sblk = 0;
    bool sblk_ok = false;
    if (valid) {
      const int64_t sblk = load_idx(a.state_table, a.state_table_i64,
                                    request * a.state_table_st0);
      sblk_ok = (sblk >= 0) && (sblk < a.num_state_blocks);
      safe_sblk = sblk > 0 ? sblk : 0;
      float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
      for (int g = warp; g < a.compress_ratio; g += 8) {
        const int64_t sp = first_pos + g;
        if (sp >= chunk_start) {
          const int64_t st = q_start + sp - chunk_start;
          if (st >= q_start && st < q_end && st < a.num_tokens) {
            const half* kp = a.idx_k + st * a.idx_k_st0;
            s0 += __half2float(__ldg(kp + lane));
            s1 += __half2float(__ldg(kp + lane + 32));
            s2 += __half2float(__ldg(kp + lane + 64));
            s3 += __half2float(__ldg(kp + lane + 96));
          }
        } else if (sblk_ok) {
          const half* cp = a.state_cache + safe_sblk * a.sc_st0 +
                           (sp % a.state_size) * a.sc_st1;
          s0 += __half2float(cp[lane]);
          s1 += __half2float(cp[lane + 32]);
          s2 += __half2float(cp[lane + 64]);
          s3 += __half2float(cp[lane + 96]);
        }
      }
      s_pool[warp][lane] = s0;
      s_pool[warp][lane + 32] = s1;
      s_pool[warp][lane + 64] = s2;
      s_pool[warp][lane + 96] = s3;
    }
    __syncthreads();

    if (warp == 0 && valid) {
      float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        s0 += s_pool[w][lane];
        s1 += s_pool[w][lane + 32];
        s2 += s_pool[w][lane + 64];
        s3 += s_pool[w][lane + 96];
      }
      const float inv_cr = 1.0f / static_cast<float>(a.compress_ratio);
      const float p0 = __half2float(__float2half_rn(s0 * inv_cr));
      const float p1 = __half2float(__float2half_rn(s1 * inv_cr));
      const float p2 = __half2float(__float2half_rn(s2 * inv_cr));
      const float p3 = __half2float(__float2half_rn(s3 * inv_cr));

      int64_t pt = first_pos, ph = first_pos, pw = first_pos;
      if (a.cache_has_rope_pos) {
        if (first_pos >= chunk_start) {
          const int64_t ft = q_start + first_pos - chunk_start;
          if (ft >= q_start && ft < q_end && ft < a.num_tokens) {
            pt = load_idx(a.pos, a.pos_i64, ft * a.pos_st_tok);
            if (a.is_2d_pos) {
              ph =
                  load_idx(a.pos, a.pos_i64, a.pos_st_axis + ft * a.pos_st_tok);
              pw = load_idx(a.pos, a.pos_i64,
                            2 * a.pos_st_axis + ft * a.pos_st_tok);
            } else {
              ph = pt;
              pw = pt;
            }
          } else {
            pt = ph = pw = 0;
          }
        } else if (sblk_ok) {
          const int64_t* tail = reinterpret_cast<const int64_t*>(
              a.state_cache + safe_sblk * a.sc_st0 +
              (first_pos % a.state_size) * a.sc_st1 + 128);
          const int64_t max_r = a.idx_cos_sin_rows - 1;
          pt = min(max(tail[0], int64_t(0)), max_r);
          ph = min(max(tail[1], int64_t(0)), max_r);
          pw = min(max(tail[2], int64_t(0)), max_r);
        } else {
          pt = ph = pw = 0;
        }
      }
      half o0, o1, o2, o3;
      norm_rope_d128<IdxCosHalf>(p0, p1, p2, p3, pt, ph, pw, a.idx_cos_sin, 64,
                                 a.idx_k_nw, a.idx_eps, a.is_k_mrope, a.mrope_h,
                                 a.mrope_w, o0, o1, o2, o3);
      const int64_t cblk = cslot / a.comp_page_size;
      const int64_t crow = cslot % a.comp_page_size;
      half* dst = a.comp_cache + cblk * a.cc_st0 + crow * a.cc_st1;
      dst[lane] = o0;
      dst[lane + 32] = o1;
      dst[lane + 64] = o2;
      dst[lane + 96] = o3;
    }
    __syncthreads();
  }

  if (work_in_req == 0) {
    const int64_t num_state_rows =
        q_len < a.state_size ? q_len : static_cast<int64_t>(a.state_size);
    for (int64_t so = warp; so < num_state_rows; so += 8) {
      const int64_t tok = q_end - num_state_rows + so;
      if (tok < q_start || tok >= q_end || tok >= a.num_tokens) continue;
      const int64_t slot = load_idx(a.state_slots, a.state_slots_i64, tok);
      if (slot < 0 ||
          slot >= static_cast<int64_t>(a.num_state_blocks) * a.state_size) {
        continue;
      }
      half* srow = a.state_cache + (slot / a.state_size) * a.sc_st0 +
                   (slot % a.state_size) * a.sc_st1;
      const half* kp = a.idx_k + tok * a.idx_k_st0;
      if (((reinterpret_cast<uintptr_t>(srow) |
            reinterpret_cast<uintptr_t>(kp)) &
           7u) == 0) {
        reinterpret_cast<uint2*>(srow)[lane] =
            __ldg(reinterpret_cast<const uint2*>(kp) + lane);
      } else {
        srow[lane] = __ldg(kp + lane);
        srow[lane + 32] = __ldg(kp + lane + 32);
        srow[lane + 64] = __ldg(kp + lane + 64);
        srow[lane + 96] = __ldg(kp + lane + 96);
      }
      if (a.cache_has_rope_pos && lane == 0) {
        const int64_t pt = load_idx(a.pos, a.pos_i64, tok * a.pos_st_tok);
        int64_t ph = pt, pw = pt;
        if (a.is_2d_pos) {
          ph = load_idx(a.pos, a.pos_i64, a.pos_st_axis + tok * a.pos_st_tok);
          pw = load_idx(a.pos, a.pos_i64,
                        2 * a.pos_st_axis + tok * a.pos_st_tok);
        }
        int64_t* tail = reinterpret_cast<int64_t*>(srow + 128);
        tail[0] = pt;
        tail[1] = ph;
        tail[2] = pw;
      }
    }
  }
}

void qsa_dense_pre_indexer_and_prep_sm70_out(
    torch::Tensor qkv, torch::Tensor prep_cos_sin_cache,
    torch::Tensor prep_q_norm_weight, torch::Tensor prep_k_norm_weight,
    double prep_eps, torch::Tensor prep_query_out, torch::Tensor main_key_cache,
    torch::Tensor main_value_cache, torch::Tensor main_slot_mapping,
    torch::Tensor idx_k, torch::Tensor positions,
    torch::Tensor idx_cos_sin_cache, torch::Tensor idx_k_norm_weight,
    double idx_eps, torch::Tensor state_cache, torch::Tensor state_slots,
    torch::Tensor state_block_table, torch::Tensor query_start_loc,
    torch::Tensor logical_positions, torch::Tensor compressed_cache,
    torch::Tensor compressed_slots, torch::Tensor k_work_metadata,
    int64_t compress_ratio, int64_t mrope_h, int64_t mrope_w, bool is_k_mrope,
    bool cache_has_rope_pos) {
  const c10::cuda::CUDAGuard guard(qkv.device());
  const int num_tokens = static_cast<int>(qkv.size(0));
  if (num_tokens == 0) return;
  const int main_hq = static_cast<int>(prep_query_out.size(1));
  const int prep_rot = static_cast<int>(prep_cos_sin_cache.size(1));
  TORCH_CHECK(prep_query_out.size(0) == num_tokens &&
                  prep_query_out.size(2) == 256 &&
                  prep_query_out.is_contiguous() && main_hq >= 1 &&
                  main_hq <= 7 && qkv.stride(1) == 1 && prep_rot % 16 == 0 &&
                  prep_rot <= 256 && main_key_cache.size(2) == 1,
              "qsa_dense_pre_indexer_and_prep_sm70_out invalid prep shape");
  TORCH_CHECK(qkv.stride(0) % 8 == 0 && main_key_cache.stride(0) % 8 == 0 &&
                  main_key_cache.stride(1) % 8 == 0 &&
                  main_value_cache.stride(0) % 8 == 0 &&
                  main_value_cache.stride(1) % 8 == 0 &&
                  prep_cos_sin_cache.is_contiguous(),
              "qsa_dense_pre_indexer_and_prep_sm70_out requires 16B alignment");
  TORCH_CHECK(idx_k.size(0) == num_tokens && idx_k.size(1) == 128 &&
                  qkv.scalar_type() == at::kHalf &&
                  idx_k.scalar_type() == at::kHalf &&
                  prep_query_out.scalar_type() == at::kHalf &&
                  main_key_cache.scalar_type() == at::kHalf &&
                  main_value_cache.scalar_type() == at::kHalf &&
                  state_cache.scalar_type() == at::kHalf &&
                  compressed_cache.scalar_type() == at::kHalf,
              "qsa_dense_pre_indexer_and_prep_sm70_out requires FP16 tensors");
  TORCH_CHECK((main_slot_mapping.scalar_type() == at::kLong ||
               main_slot_mapping.scalar_type() == at::kInt) &&
                  (positions.scalar_type() == at::kLong ||
                   positions.scalar_type() == at::kInt),
              "qsa_dense_pre_indexer_and_prep_sm70_out requires int32/int64 "
              "positions and slots");
  const bool prep_cs_half = (prep_cos_sin_cache.scalar_type() == at::kHalf);
  const bool idx_cs_half = (idx_cos_sin_cache.scalar_type() == at::kHalf);
  TORCH_CHECK(
      (prep_cs_half || prep_cos_sin_cache.scalar_type() == at::kFloat) &&
          (idx_cs_half || idx_cos_sin_cache.scalar_type() == at::kFloat),
      "qsa_dense_pre_indexer_and_prep_sm70_out requires fp16/fp32 "
      "cos_sin_cache");

  FusedDensePrepIdxArgs a{};
  a.qkv = reinterpret_cast<const half*>(qkv.data_ptr());
  a.ld_qkv = static_cast<int>(qkv.stride(0));
  a.prep_cos_sin = prep_cos_sin_cache.data_ptr();
  a.prep_rot = prep_rot;
  a.prep_qw = reinterpret_cast<const half*>(prep_q_norm_weight.data_ptr());
  a.prep_kw = reinterpret_cast<const half*>(prep_k_norm_weight.data_ptr());
  a.prep_eps = static_cast<float>(prep_eps);
  a.prep_query = reinterpret_cast<half*>(prep_query_out.data_ptr());
  a.kc = reinterpret_cast<half*>(main_key_cache.data_ptr());
  a.vc = reinterpret_cast<half*>(main_value_cache.data_ptr());
  a.main_slots = main_slot_mapping.data_ptr();
  a.main_slots_i64 = (main_slot_mapping.scalar_type() == at::kLong);
  a.main_slots_st0 = main_slot_mapping.stride(0);
  a.main_bs = static_cast<int>(main_key_cache.size(1));
  a.sk_block = main_key_cache.stride(0);
  a.sk_tok = main_key_cache.stride(1);
  a.sv_block = main_value_cache.stride(0);
  a.sv_tok = main_value_cache.stride(1);
  a.main_hq = main_hq;

  a.idx_k = reinterpret_cast<const half*>(idx_k.data_ptr());
  a.idx_k_st0 = idx_k.stride(0);
  a.is_2d_pos = (positions.dim() == 2);
  a.pos = positions.data_ptr();
  a.pos_i64 = (positions.scalar_type() == at::kLong);
  a.pos_st_axis = a.is_2d_pos ? positions.stride(0) : 0;
  a.pos_st_tok = a.is_2d_pos ? positions.stride(1) : positions.stride(0);
  a.idx_cos_sin = idx_cos_sin_cache.data_ptr();
  a.idx_cos_sin_rows = idx_cos_sin_cache.size(0);
  a.idx_k_nw = reinterpret_cast<const half*>(idx_k_norm_weight.data_ptr());
  a.idx_eps = static_cast<float>(idx_eps);
  a.state_cache = reinterpret_cast<half*>(state_cache.data_ptr());
  a.sc_st0 = state_cache.stride(0);
  a.sc_st1 = state_cache.stride(1);
  a.state_slots = state_slots.data_ptr();
  a.state_slots_i64 = (state_slots.scalar_type() == at::kLong);
  a.state_table = state_block_table.data_ptr();
  a.state_table_i64 = (state_block_table.scalar_type() == at::kLong);
  a.state_table_st0 = state_block_table.stride(0);
  a.query_start_loc = query_start_loc.data_ptr();
  a.qsl_i64 = (query_start_loc.scalar_type() == at::kLong);
  a.logical_pos = logical_positions.data_ptr();
  a.lpos_i64 = (logical_positions.scalar_type() == at::kLong);
  a.comp_slots = compressed_slots.data_ptr();
  a.cslots_i64 = (compressed_slots.scalar_type() == at::kLong);
  a.k_work_meta = k_work_metadata.data_ptr();
  a.kwm_i64 = (k_work_metadata.scalar_type() == at::kLong);
  a.comp_cache = reinterpret_cast<half*>(compressed_cache.data_ptr());
  a.cc_st0 = compressed_cache.stride(0);
  a.cc_st1 = compressed_cache.stride(1);
  a.num_tokens = num_tokens;
  a.num_state_blocks = static_cast<int>(state_cache.size(0));
  a.num_comp_blocks = static_cast<int>(compressed_cache.size(0));
  a.num_k_work = static_cast<int>(k_work_metadata.size(0));
  a.compress_ratio = static_cast<int>(compress_ratio);
  a.state_size = static_cast<int>(state_cache.size(1));
  a.comp_page_size = static_cast<int>(compressed_cache.size(1));
  a.mrope_h = static_cast<int>(mrope_h);
  a.mrope_w = static_cast<int>(mrope_w);
  a.is_k_mrope = is_k_mrope;
  a.cache_has_rope_pos = cache_has_rope_pos;

  const int grid = num_tokens + a.num_k_work;
  auto st = at::cuda::getCurrentCUDAStream();
  if (prep_cs_half && idx_cs_half) {
    qsa_dense_pre_indexer_and_prep_d128_kernel<true, true>
        <<<grid, 256, 0, st>>>(a);
  } else if (prep_cs_half) {
    qsa_dense_pre_indexer_and_prep_d128_kernel<true, false>
        <<<grid, 256, 0, st>>>(a);
  } else if (idx_cs_half) {
    qsa_dense_pre_indexer_and_prep_d128_kernel<false, true>
        <<<grid, 256, 0, st>>>(a);
  } else {
    qsa_dense_pre_indexer_and_prep_d128_kernel<false, false>
        <<<grid, 256, 0, st>>>(a);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace qpi

TORCH_LIBRARY_FRAGMENT(_C, m) {
  m.def(
      "qsa_pre_indexer_sm70_out(Tensor q, Tensor k, Tensor positions, Tensor "
      "q_positions, Tensor cos_sin_cache, Tensor q_norm_weight, Tensor "
      "k_norm_weight, float eps, Tensor(a!) q_out, Tensor(b!) state_cache, "
      "Tensor state_slots, Tensor state_block_table, Tensor query_start_loc, "
      "Tensor logical_positions, Tensor(c!) compressed_cache, Tensor "
      "compressed_slots, Tensor k_work_metadata, int compress_ratio, int "
      "mrope_h, int mrope_w, bool is_k_mrope, bool cache_has_rope_pos, bool "
      "skip_q) -> ()");
  m.def(
      "qsa_dense_pre_indexer_and_prep_sm70_out(Tensor qkv, Tensor "
      "prep_cos_sin_cache, Tensor prep_q_norm_weight, Tensor "
      "prep_k_norm_weight, float prep_eps, Tensor(a!) prep_query_out, "
      "Tensor(b!) main_key_cache, Tensor(c!) main_value_cache, Tensor "
      "main_slot_mapping, Tensor idx_k, Tensor positions, Tensor "
      "idx_cos_sin_cache, Tensor idx_k_norm_weight, float idx_eps, Tensor(d!) "
      "state_cache, Tensor state_slots, Tensor state_block_table, Tensor "
      "query_start_loc, Tensor logical_positions, Tensor(e!) compressed_cache, "
      "Tensor compressed_slots, Tensor k_work_metadata, int compress_ratio, "
      "int mrope_h, int mrope_w, bool is_k_mrope, bool cache_has_rope_pos) -> "
      "()");
}
TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("qsa_pre_indexer_sm70_out", &qpi::qsa_pre_indexer_sm70_out);
  m.impl("qsa_dense_pre_indexer_and_prep_sm70_out",
         &qpi::qsa_dense_pre_indexer_and_prep_sm70_out);
}
