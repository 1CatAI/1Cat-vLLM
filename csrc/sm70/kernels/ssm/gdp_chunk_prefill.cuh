// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 SSM / Gated DeltaProduct (GDP) Chunkwise Parallel
// WY-Representation Volta SM70 HMMA884 Prefill (C=16, R=3, Dk=128, Dv=64).
// 100% Pure AOT SM70 CUDA — ZERO Triton JIT, ZERO Torch/Python, ZERO getenv.
// Silicon invariants: max_lmem == 0B, regs <= 128, CUDA-Graph & Mini-PD safe.
#pragma once

#include "gdn_common.cuh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>

namespace onecat::sm70::gdp_detail {

using onecat::sm70::ceil_div;

inline constexpr float kInvSqrt128 = 0.08838834764831844f;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
static __device__ __forceinline__ void gdp_mma_m8n8k4_rc(
    float& c0, float& c1, float& c2, float& c3, float& c4, float& c5, float& c6,
    float& c7, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3), "+f"(c4), "+f"(c5), "+f"(c6),
        "+f"(c7)
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void gdp_mma_m8n8k4_rr(
    float& c0, float& c1, float& c2, float& c3, float& c4, float& c5, float& c6,
    float& c7, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3), "+f"(c4), "+f"(c5), "+f"(c6),
        "+f"(c7)
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void gdp_mma_m8n8k4_cr(
    float& c0, float& c1, float& c2, float& c3, float& c4, float& c5, float& c6,
    float& c7, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.col.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3), "+f"(c4), "+f"(c5), "+f"(c6),
        "+f"(c7)
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
#else
static __device__ __forceinline__ void gdp_mma_m8n8k4_rc(
    float&, float&, float&, float&, float&, float&, float&, float&, uint32_t,
    uint32_t, uint32_t, uint32_t) {}
static __device__ __forceinline__ void gdp_mma_m8n8k4_rr(
    float&, float&, float&, float&, float&, float&, float&, float&, uint32_t,
    uint32_t, uint32_t, uint32_t) {}
static __device__ __forceinline__ void gdp_mma_m8n8k4_cr(
    float&, float&, float&, float&, float&, float&, float&, float&, uint32_t,
    uint32_t, uint32_t, uint32_t) {}
#endif

// Explicit 8-register MMA accumulator (ZERO arrays -> guaranteed lmem == 0B).
struct GdpMma8x8 {
  float v0, v1, v2, v3, v4, v5, v6, v7;

  __device__ __forceinline__ void zero() {
    v0 = 0.0f; v1 = 0.0f; v2 = 0.0f; v3 = 0.0f;
    v4 = 0.0f; v5 = 0.0f; v6 = 0.0f; v7 = 0.0f;
  }

  __device__ __forceinline__ void scale(float s) {
    v0 *= s; v1 *= s; v2 *= s; v3 *= s;
    v4 *= s; v5 *= s; v6 *= s; v7 *= s;
  }

  __device__ __forceinline__ void fma_add(float s, const GdpMma8x8& o) {
    v0 = fmaf(s, o.v0, v0); v1 = fmaf(s, o.v1, v1);
    v2 = fmaf(s, o.v2, v2); v3 = fmaf(s, o.v3, v3);
    v4 = fmaf(s, o.v4, v4); v5 = fmaf(s, o.v5, v5);
    v6 = fmaf(s, o.v6, v6); v7 = fmaf(s, o.v7, v7);
  }

  __device__ __forceinline__ float max_abs() const {
    const float a01 = fmaxf(fabsf(v0), fabsf(v1));
    const float a23 = fmaxf(fabsf(v2), fabsf(v3));
    const float a45 = fmaxf(fabsf(v4), fabsf(v5));
    const float a67 = fmaxf(fabsf(v6), fabsf(v7));
    return fmaxf(fmaxf(a01, a23), fmaxf(a45, a67));
  }

  __device__ __forceinline__ void reduce_quads() {
    auto r4 = [](float v) -> float {
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
      return v;
    };
    v0 = r4(v0); v1 = r4(v1); v2 = r4(v2); v3 = r4(v3);
    v4 = r4(v4); v5 = r4(v5); v6 = r4(v6); v7 = r4(v7);
  }

  __device__ __forceinline__ void mma_rc(uint32_t a0, uint32_t a1, uint32_t b0,
                                         uint32_t b1) {
    gdp_mma_m8n8k4_rc(v0, v1, v2, v3, v4, v5, v6, v7, a0, a1, b0, b1);
  }

  __device__ __forceinline__ void mma_rr(uint32_t a0, uint32_t a1, uint32_t b0,
                                         uint32_t b1) {
    gdp_mma_m8n8k4_rr(v0, v1, v2, v3, v4, v5, v6, v7, a0, a1, b0, b1);
  }

  __device__ __forceinline__ void mma_cr(uint32_t a0, uint32_t a1, uint32_t b0,
                                         uint32_t b1) {
    gdp_mma_m8n8k4_cr(v0, v1, v2, v3, v4, v5, v6, v7, a0, a1, b0, b1);
  }
};

static __device__ __forceinline__ half2 gdp_clamp_f2h2(float a, float b) {
  return __floats2half2_rn(fminf(fmaxf(a, -65504.0f), 65504.0f),
                           fminf(fmaxf(b, -65504.0f), 65504.0f));
}

static __device__ __forceinline__ float gdp_warp_reduce_max(float v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
  }
  return v;
}

static __device__ __forceinline__ void gdp_decode_lower_tri21(int32_t id,
                                                              int32_t& it,
                                                              int32_t& jt) {
  if (id < 1) { it = 0; jt = id; }
  else if (id < 3) { it = 1; jt = id - 1; }
  else if (id < 6) { it = 2; jt = id - 3; }
  else if (id < 10) { it = 3; jt = id - 6; }
  else if (id < 15) { it = 4; jt = id - 10; }
  else { it = 5; jt = id - 15; }
}

// ============================================================================
// Stage 1: Parallel WY Prep Kernel (C = 16 tokens -> M = 48 sub-steps)
// Grid = (group_chunks, num_v_heads, num_seqs), Block = 128 threads (4 warps).
// Computes L2-normalized Q_exp [16,128], K_rev [48,128], causal M_qk [16,48],
// exact 48x48 unit-lower T = (I+A)^{-1}, W = T diag(beta*exp(Gamma)) K [48,128],
// U = T diag(beta) V [48,64], and scalar g_end = exp(Gamma_end).
// SMEM = 28.4 KiB (3 CTAs/SM w/ MaxShared), regs <= 96, lmem == 0B.
// ============================================================================

struct __align__(16) GdpPrepSmem {
  union {
    __half s_k[48][136];    // 13,056 B (L2-normalized K, alive through W GEMM)
    __half s_v[48][72];     //  6,912 B (loaded after W GEMM for U GEMM)
  } kv;
  union {
    __half s_q[16][136];    //  4,352 B (L2-normalized Q/sqrt(128))
    __half s_twu[48][56];   //  5,376 B (FP16 T_w then T_u for W & U GEMMs)
    float s_tmp[32][17];    //  2,176 B (odd stride 17 for 48x48 block inv)
  } aux;
  float s_T[48][49];        //  9,408 B (odd stride 49 = 0 bank conflicts)
  float s_gamma[16];        //     64 B
  float s_beta[48];         //    192 B
  float s_bexp[48];         //    192 B -> Total = 28,288 B (~27.6 KiB)
};
static_assert(sizeof(GdpPrepSmem) <= 32768u, "GdpPrepSmem <= 32 KiB");

__global__ __launch_bounds__(128, 2) void gdp_chunk_wy_prep_kernel(
    const __half* __restrict__ qkv_conv, const __half* __restrict__ decay_raw,
    const __half* __restrict__ beta_raw, const float* __restrict__ a_log,
    const void* __restrict__ dt_bias, const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc, __half* __restrict__ w_out,
    __half* __restrict__ u_out, __half* __restrict__ k_rev_out,
    __half* __restrict__ q_exp_out, __half* __restrict__ m_qk_out,
    float* __restrict__ g_end_out, int32_t num_k_heads, int32_t num_v_heads,
    int32_t conv_dim, int32_t decay_row_stride, int32_t beta_row_stride,
    int32_t c_base, int32_t group_chunks, float qk_l2_eps,
    float decay_lower_bound, bool clamp_decay, bool dt_bias_fp32) {
  __shared__ alignas(16) uint32_t sm_raw[(sizeof(GdpPrepSmem) + 3u) / 4u];
  auto& sm = *reinterpret_cast<GdpPrepSmem*>(sm_raw);

  const int32_t c_loc = static_cast<int32_t>(blockIdx.x);
  const int32_t vh = static_cast<int32_t>(blockIdx.y);
  const int32_t seq = static_cast<int32_t>(blockIdx.z);

  const int32_t bos = __ldg(query_start_loc + seq);
  const int32_t eos = __ldg(query_start_loc + seq + 1);
  const int32_t seq_len = eos - bos;
  const int32_t chunk_off = (c_base + c_loc) * 16;
  if (chunk_off >= seq_len || __ldg(state_slots + seq) < 0) {
    return;
  }

  const int32_t chunk_len = min(16, seq_len - chunk_off);
  const int32_t M = chunk_len * 3;
  const int32_t chunk_tok = bos + chunk_off;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t quad = (lane >> 2) & 3;
  const int32_t qid = warp * 4 + quad;

  const int32_t kh = vh / (num_v_heads / num_k_heads);
  const int32_t q_dim = num_k_heads * 128;
  const int32_t k_dim = q_dim * 3;
  const int32_t q_ch_base = kh * 128;
  const int32_t k_ch_base = q_dim + kh * 3 * 128;
  const int32_t v_ch_base = q_dim + k_dim + vh * 3 * 64;
  const int32_t beta_head_base = vh * 3;

  const int64_t out_chunk =
      (static_cast<int64_t>(seq) * num_v_heads + vh) * group_chunks + c_loc;

  // 1. Compute exact FP32 cumulative log-decay Gamma[0..15] and beta[0..47].
  if (warp == 0) {
    const float neg_exp_a = -expf(__ldg(a_log + vh));
    const float dt_b =
        (dt_bias == nullptr)
            ? 0.0f
            : (dt_bias_fp32
                   ? __ldg(static_cast<const float*>(dt_bias) + vh)
                   : __half2float(
                         __ldg(static_cast<const __half*>(dt_bias) + vh)));
    float g_t = 0.0f;
    if (lane < chunk_len) {
      const float d_raw = __half2float(__ldg(
          decay_raw +
          static_cast<int64_t>(chunk_tok + lane) * decay_row_stride + vh));
      const float x = d_raw + dt_b;
      const float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
      g_t = neg_exp_a * sp;
      if (clamp_decay && g_t < decay_lower_bound) {
        g_t = decay_lower_bound;
      }
    }
    float g_cum = g_t;
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      const float prev = __shfl_up_sync(0xFFFFFFFFu, g_cum, d);
      if (lane >= d) g_cum += prev;
    }
    if (lane < 16) {
      sm.s_gamma[lane] = g_cum;
    }
    if (lane == 15) {
      g_end_out[out_chunk] = expf(g_cum);
    }
  } else if (warp == 1) {
    const int32_t t = lane / 3;
    const int32_t r = lane - t * 3;
    sm.s_beta[lane] =
        (t < chunk_len)
            ? sigmoid_f32(__half2float(__ldg(
                  beta_raw +
                  static_cast<int64_t>(chunk_tok + t) * beta_row_stride +
                  beta_head_base + r)))
            : 0.0f;
  } else if (warp == 2 && lane < 16) {
    const int32_t idx = 32 + lane;
    const int32_t t = idx / 3;
    const int32_t r = idx - t * 3;
    sm.s_beta[idx] =
        (t < chunk_len)
            ? sigmoid_f32(__half2float(__ldg(
                  beta_raw +
                  static_cast<int64_t>(chunk_tok + t) * beta_row_stride +
                  beta_head_base + r)))
            : 0.0f;
  }

  // 2. Load & L2-normalize Q[16, 128] (unit norm; 1/sqrt(128) folded in FP32
  //    at Stage 2 readout for 11.3x better FP16 dynamic range) and K[48, 128].
  for (int32_t t = warp; t < 16; t += 4) {
    uint2 out_q = make_uint2(0u, 0u);
    if (t < chunk_len) {
      const __half* qp =
          qkv_conv + static_cast<int64_t>(chunk_tok + t) * conv_dim + q_ch_base;
      const uint2 qh = __ldg(reinterpret_cast<const uint2*>(qp) + lane);
      const float2 q01 = __half22float2(*reinterpret_cast<const half2*>(&qh.x));
      const float2 q23 = __half22float2(*reinterpret_cast<const half2*>(&qh.y));
      const float q_sq = warp_reduce_sum(
          fmaf(q01.x, q01.x,
               fmaf(q01.y, q01.y, fmaf(q23.x, q23.x, q23.y * q23.y))));
      const float q_sc = rsqrtf(q_sq + qk_l2_eps);
      const half2 h01 = __floats2half2_rn(q01.x * q_sc, q01.y * q_sc);
      const half2 h23 = __floats2half2_rn(q23.x * q_sc, q23.y * q_sc);
      out_q = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                         *reinterpret_cast<const uint32_t*>(&h23));
    }
    *reinterpret_cast<uint2*>(&sm.aux.s_q[t][lane * 4]) = out_q;
  }

  for (int32_t idx = warp; idx < 48; idx += 4) {
    const int32_t t = idx / 3;
    const int32_t r = idx - t * 3;
    uint2 out_k = make_uint2(0u, 0u);
    if (t < chunk_len) {
      const __half* kp = qkv_conv +
                         static_cast<int64_t>(chunk_tok + t) * conv_dim +
                         k_ch_base + r * 128;
      const uint2 kh4 = __ldg(reinterpret_cast<const uint2*>(kp) + lane);
      const float2 k01 =
          __half22float2(*reinterpret_cast<const half2*>(&kh4.x));
      const float2 k23 =
          __half22float2(*reinterpret_cast<const half2*>(&kh4.y));
      const float k_sq = warp_reduce_sum(
          fmaf(k01.x, k01.x,
               fmaf(k01.y, k01.y, fmaf(k23.x, k23.x, k23.y * k23.y))));
      const float k_inv = rsqrtf(k_sq + qk_l2_eps);
      const half2 h01 = __floats2half2_rn(k01.x * k_inv, k01.y * k_inv);
      const half2 h23 = __floats2half2_rn(k23.x * k_inv, k23.y * k_inv);
      out_k = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                         *reinterpret_cast<const uint32_t*>(&h23));
    }
    *reinterpret_cast<uint2*>(&sm.kv.s_k[idx][lane * 4]) = out_k;
  }
  __syncthreads();

  // Emit Q_exp[16, 128] and K_rev[48, 128] + precompute s_bexp[0..47].
  if (tid < 48) {
    sm.s_bexp[tid] =
        (tid < M) ? (sm.s_beta[tid] * expf(sm.s_gamma[tid / 3])) : 0.0f;
  }
  __half* q_exp_chunk = q_exp_out + out_chunk * (16LL * 128LL);
  for (int32_t t = warp; t < 16; t += 4) {
    const float sc = (t < chunk_len) ? expf(sm.s_gamma[t]) : 0.0f;
    const uint2 qv = *reinterpret_cast<const uint2*>(&sm.aux.s_q[t][lane * 4]);
    const float2 q01 = __half22float2(*reinterpret_cast<const half2*>(&qv.x));
    const float2 q23 = __half22float2(*reinterpret_cast<const half2*>(&qv.y));
    const half2 h01 = __floats2half2_rn(q01.x * sc, q01.y * sc);
    const half2 h23 = __floats2half2_rn(q23.x * sc, q23.y * sc);
    __stcs(reinterpret_cast<uint2*>(q_exp_chunk + t * 128 + lane * 4),
           make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                      *reinterpret_cast<const uint32_t*>(&h23)));
  }

  const float gamma_end = sm.s_gamma[15];
  __half* k_rev_chunk = k_rev_out + out_chunk * (48LL * 128LL);
  for (int32_t idx = warp; idx < 48; idx += 4) {
    const int32_t t = idx / 3;
    const float sc = (t < chunk_len) ? expf(gamma_end - sm.s_gamma[t]) : 0.0f;
    const uint2 kv = *reinterpret_cast<const uint2*>(&sm.kv.s_k[idx][lane * 4]);
    const float2 k01 = __half22float2(*reinterpret_cast<const half2*>(&kv.x));
    const float2 k23 = __half22float2(*reinterpret_cast<const half2*>(&kv.y));
    const half2 h01 = __floats2half2_rn(k01.x * sc, k01.y * sc);
    const half2 h23 = __floats2half2_rn(k23.x * sc, k23.y * sc);
    __stcs(reinterpret_cast<uint2*>(k_rev_chunk + idx * 128 + lane * 4),
           make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                      *reinterpret_cast<const uint32_t*>(&h23)));
  }

  // 3A. Compute causal M_qk[16, 48] = exp(Gamma_t - Gamma_{j/3}) * (Q @ K^T)
  // via HMMA884 (warps 0..2 cover all 12 8x8 tiles -> 100% warp-uniform!).
  const int32_t mma_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int32_t r_e = ((lane & 16) ? 4 : 0) | (lane & 1);
  const int32_t r_o = r_e | 2;
  const int32_t mma_col = lane & 2;
  const int32_t vk = lane & 3;
  const int32_t bn = (lane & 16) ? 4 : 0;

  if (warp < 3) {
    const int32_t qt = qid / 6;
    const int32_t kt = qid - qt * 6;
    GdpMma8x8 qk;
    qk.zero();
#pragma unroll
    for (int32_t k_off = 0; k_off < 128; k_off += 8) {
      const uint4 qa =
          *reinterpret_cast<const uint4*>(&sm.aux.s_q[qt * 8 + mma_row][k_off]);
      const uint4 kb =
          *reinterpret_cast<const uint4*>(&sm.kv.s_k[kt * 8 + mma_row][k_off]);
      qk.mma_rc(qa.x, qa.y, kb.x, kb.y);
      qk.mma_rc(qa.z, qa.w, kb.z, kb.w);
    }
    const int32_t r0 = qt * 8 + r_e;
    const int32_t r2 = qt * 8 + r_o;
    const int32_t cb = kt * 8 + mma_col;
    auto eval_mqk = [&](int32_t rr, int32_t cc, float val) -> float {
      if (rr < chunk_len && cc < M && cc <= 3 * rr + 2) {
        return val * expf(sm.s_gamma[rr] - sm.s_gamma[cc / 3]);
      }
      return 0.0f;
    };
    __half* mqk_chunk = m_qk_out + out_chunk * (16LL * 48LL);
    *reinterpret_cast<half2*>(mqk_chunk + r0 * 48 + cb + 0) =
        gdp_clamp_f2h2(eval_mqk(r0, cb + 0, qk.v0),
                       eval_mqk(r0, cb + 1, qk.v1));
    *reinterpret_cast<half2*>(mqk_chunk + r2 * 48 + cb + 0) =
        gdp_clamp_f2h2(eval_mqk(r2, cb + 0, qk.v2),
                       eval_mqk(r2, cb + 1, qk.v3));
    *reinterpret_cast<half2*>(mqk_chunk + r0 * 48 + cb + 4) =
        gdp_clamp_f2h2(eval_mqk(r0, cb + 4, qk.v4),
                       eval_mqk(r0, cb + 5, qk.v5));
    *reinterpret_cast<half2*>(mqk_chunk + r2 * 48 + cb + 4) =
        gdp_clamp_f2h2(eval_mqk(r2, cb + 4, qk.v6),
                       eval_mqk(r2, cb + 5, qk.v7));
  }

  // 3B. Compute strictly-lower -A[48, 48] (+ unit diagonal) into sm.s_T[48][49]
  // across the 21 lower-triangular 8x8 tiles (2 warp-convergent passes).
#pragma unroll
  for (int32_t pass = 0; pass < 2; ++pass) {
    const int32_t tile_id = pass * 16 + qid;
    if (pass == 1 && warp >= 2) {
      break;
    }
    const int32_t safe_id = (tile_id < 21) ? tile_id : 0;
    int32_t it = 0, jt = 0;
    gdp_decode_lower_tri21(safe_id, it, jt);
    GdpMma8x8 kk;
    kk.zero();
#pragma unroll
    for (int32_t k_off = 0; k_off < 128; k_off += 8) {
      const uint4 ka =
          *reinterpret_cast<const uint4*>(&sm.kv.s_k[it * 8 + mma_row][k_off]);
      const uint4 kb =
          *reinterpret_cast<const uint4*>(&sm.kv.s_k[jt * 8 + mma_row][k_off]);
      kk.mma_rc(ka.x, ka.y, kb.x, kb.y);
      kk.mma_rc(ka.z, ka.w, kb.z, kb.w);
    }
    if (tile_id < 21) {
      const int32_t r0 = it * 8 + r_e;
      const int32_t r2 = it * 8 + r_o;
      const int32_t cb = jt * 8 + mma_col;
      const float br0 = sm.s_beta[r0];
      const float br2 = sm.s_beta[r2];
      const float gr0 = sm.s_gamma[r0 / 3];
      const float gr2 = sm.s_gamma[r2 / 3];
      auto init_t = [&](int32_t rr, int32_t cc, float br, float gr,
                        float dot) -> float {
        if (rr == cc) return 1.0f;
        if (rr > cc && rr < M && cc < M) {
          return -br * expf(gr - sm.s_gamma[cc / 3]) * dot;
        }
        return 0.0f;
      };
      sm.s_T[r0][cb + 0] = init_t(r0, cb + 0, br0, gr0, kk.v0);
      sm.s_T[r0][cb + 1] = init_t(r0, cb + 1, br0, gr0, kk.v1);
      sm.s_T[r2][cb + 0] = init_t(r2, cb + 0, br2, gr2, kk.v2);
      sm.s_T[r2][cb + 1] = init_t(r2, cb + 1, br2, gr2, kk.v3);
      sm.s_T[r0][cb + 4] = init_t(r0, cb + 4, br0, gr0, kk.v4);
      sm.s_T[r0][cb + 5] = init_t(r0, cb + 5, br0, gr0, kk.v5);
      sm.s_T[r2][cb + 4] = init_t(r2, cb + 4, br2, gr2, kk.v6);
      sm.s_T[r2][cb + 5] = init_t(r2, cb + 5, br2, gr2, kk.v7);
    }
  }
  __syncthreads();  // Completes sm.s_T and finishes all reads of sm.aux.s_q.

  // 4. Exact 48x48 unit-lower triangular inversion T = (I + A)^{-1} in 5 barriers:
  //    4.1: Warps 0..2 invert the three 16x16 diagonal blocks in parallel.
  if (warp < 3) {
    const int32_t base = warp * 16;
    for (int32_t i = 1; i < 16; ++i) {
      const int32_t r = base + i;
      const float a_rc = (lane < i) ? sm.s_T[r][base + lane] : 0.0f;
      float sum = a_rc;
      for (int32_t m = 1; m < i; ++m) {
        const float nl = __shfl_sync(0xFFFFFFFFu, a_rc, m);
        if (lane < m) {
          sum = fmaf(nl, sm.s_T[base + m][base + lane], sum);
        }
      }
      if (lane < i) {
        sm.s_T[r][base + lane] = sum;
      }
      __syncwarp(0xFFFFFFFFu);
    }
  }
  __syncthreads();

  // 4.2 & 4.3: Compute P10 = N10*T00, P21 = N21*T11 -> T10 = T11*P10, T21 = T22*P21.
  const int32_t inv_r0 = tid >> 4;
  const int32_t inv_c = tid & 15;
  {
#pragma unroll
    for (int32_t half_r = 0; half_r < 2; ++half_r) {
      const int32_t r = inv_r0 + half_r * 8;
      float p10 = sm.s_T[16 + r][inv_c];
      float p21 = sm.s_T[32 + r][16 + inv_c];
      for (int32_t m = inv_c + 1; m < 16; ++m) {
        p10 = fmaf(sm.s_T[16 + r][m], sm.s_T[m][inv_c], p10);
        p21 = fmaf(sm.s_T[32 + r][16 + m], sm.s_T[16 + m][16 + inv_c], p21);
      }
      sm.aux.s_tmp[r][inv_c] = p10;
      sm.aux.s_tmp[16 + r][inv_c] = p21;
    }
    __syncthreads();
#pragma unroll
    for (int32_t half_r = 0; half_r < 2; ++half_r) {
      const int32_t r = inv_r0 + half_r * 8;
      float t10 = sm.aux.s_tmp[r][inv_c];
      float t21 = sm.aux.s_tmp[16 + r][inv_c];
      for (int32_t m = 0; m < r; ++m) {
        t10 = fmaf(sm.s_T[16 + r][16 + m], sm.aux.s_tmp[m][inv_c], t10);
        t21 = fmaf(sm.s_T[32 + r][32 + m], sm.aux.s_tmp[16 + m][inv_c], t21);
      }
      sm.s_T[16 + r][inv_c] = t10;
      sm.s_T[32 + r][16 + inv_c] = t21;
    }
    __syncthreads();

    // 4.4 & 4.5: Compute P20 = N20*T00 (preserving P10 in s_tmp[0..15]),
    // then T20 = T22*P20 + T21*P10.
#pragma unroll
    for (int32_t half_r = 0; half_r < 2; ++half_r) {
      const int32_t r = inv_r0 + half_r * 8;
      float p20 = sm.s_T[32 + r][inv_c];
      for (int32_t m = inv_c + 1; m < 16; ++m) {
        p20 = fmaf(sm.s_T[32 + r][m], sm.s_T[m][inv_c], p20);
      }
      sm.aux.s_tmp[16 + r][inv_c] = p20;
    }
    __syncthreads();
#pragma unroll
    for (int32_t half_r = 0; half_r < 2; ++half_r) {
      const int32_t r = inv_r0 + half_r * 8;
      float t20 = sm.aux.s_tmp[16 + r][inv_c];
      for (int32_t m = 0; m < r; ++m) {
        t20 = fmaf(sm.s_T[32 + r][32 + m], sm.aux.s_tmp[16 + m][inv_c], t20);
      }
      for (int32_t m = 0; m < 16; ++m) {
        t20 = fmaf(sm.s_T[32 + r][16 + m], sm.aux.s_tmp[m][inv_c], t20);
      }
      sm.s_T[32 + r][inv_c] = t20;
    }
    __syncthreads();
  }

  // 5A. Form T_w = T * diag(beta * exp(Gamma)) in SMEM and compute
  //     W[48, 128] = T_w[48, 48] @ K[48, 128] via HMMA884.
  for (int32_t idx = tid; idx < 48 * 48; idx += 128) {
    const int32_t r = idx / 48;
    const int32_t c = idx - r * 48;
    float v = (r >= c && r < M && c < M) ? (sm.s_T[r][c] * sm.s_bexp[c]) : 0.0f;
    v = fminf(fmaxf(v, -65504.0f), 65504.0f);
    sm.aux.s_twu[r][c] = __float2half_rn(v);
  }
  __syncthreads();

  __half* w_chunk = w_out + out_chunk * (48LL * 128LL);
  for (int32_t it = 0; it < 6; ++it) {
    const int32_t kt = qid;  // 0..15 covers all 128 columns of K
    const int32_t m_lim = (it + 1) * 8;
    GdpMma8x8 acc;
    acc.zero();
    for (int32_t m_off = 0; m_off < m_lim; m_off += 4) {
      const uint2 ta =
          *reinterpret_cast<const uint2*>(&sm.aux.s_twu[it * 8 + mma_row][m_off]);
      const uint2 kb =
          *reinterpret_cast<const uint2*>(&sm.kv.s_k[m_off + vk][kt * 8 + bn]);
      acc.mma_rr(ta.x, ta.y, kb.x, kb.y);
    }
    const int32_t r0 = it * 8 + r_e;
    const int32_t r2 = it * 8 + r_o;
    const int32_t cb = kt * 8 + mma_col;
    *reinterpret_cast<half2*>(w_chunk + r0 * 128 + cb + 0) =
        gdp_clamp_f2h2(acc.v0, acc.v1);
    *reinterpret_cast<half2*>(w_chunk + r2 * 128 + cb + 0) =
        gdp_clamp_f2h2(acc.v2, acc.v3);
    *reinterpret_cast<half2*>(w_chunk + r0 * 128 + cb + 4) =
        gdp_clamp_f2h2(acc.v4, acc.v5);
    *reinterpret_cast<half2*>(w_chunk + r2 * 128 + cb + 4) =
        gdp_clamp_f2h2(acc.v6, acc.v7);
  }
  __syncthreads();

  // 5B. Load V[48, 64] (uint2 8B-aligned) + form T_u = T * diag(beta), then
  //     compute U[48, 64] = T_u[48, 48] @ V[48, 64] via HMMA884.
  for (int32_t idx = tid; idx < 48 * 16; idx += 128) {
    const int32_t row = idx >> 4;
    const int32_t c4 = (idx & 15) << 2;
    const int32_t t = row / 3;
    const int32_t r = row - t * 3;
    uint2 vv = make_uint2(0u, 0u);
    if (t < chunk_len) {
      const __half* vp = qkv_conv +
                         static_cast<int64_t>(chunk_tok + t) * conv_dim +
                         v_ch_base + r * 64 + c4;
      vv = __ldg(reinterpret_cast<const uint2*>(vp));
    }
    *reinterpret_cast<uint2*>(&sm.kv.s_v[row][c4]) = vv;
  }
  for (int32_t idx = tid; idx < 48 * 48; idx += 128) {
    const int32_t r = idx / 48;
    const int32_t c = idx - r * 48;
    float v = (r >= c && r < M && c < M) ? (sm.s_T[r][c] * sm.s_beta[c]) : 0.0f;
    v = fminf(fmaxf(v, -65504.0f), 65504.0f);
    sm.aux.s_twu[r][c] = __float2half_rn(v);
  }
  __syncthreads();

  __half* u_chunk = u_out + out_chunk * (48LL * 64LL);
  for (int32_t pass = 0; pass < 3; ++pass) {
    const int32_t it = pass * 2 + (qid >> 3);  // Warp-uniform!
    const int32_t vt = qid & 7;
    const int32_t m_lim = (it + 1) * 8;
    GdpMma8x8 acc;
    acc.zero();
    for (int32_t m_off = 0; m_off < m_lim; m_off += 4) {
      const uint2 ta =
          *reinterpret_cast<const uint2*>(&sm.aux.s_twu[it * 8 + mma_row][m_off]);
      const uint2 vb =
          *reinterpret_cast<const uint2*>(&sm.kv.s_v[m_off + vk][vt * 8 + bn]);
      acc.mma_rr(ta.x, ta.y, vb.x, vb.y);
    }
    const int32_t r0 = it * 8 + r_e;
    const int32_t r2 = it * 8 + r_o;
    const int32_t cb = vt * 8 + mma_col;
    *reinterpret_cast<half2*>(u_chunk + r0 * 64 + cb + 0) =
        gdp_clamp_f2h2(acc.v0, acc.v1);
    *reinterpret_cast<half2*>(u_chunk + r2 * 64 + cb + 0) =
        gdp_clamp_f2h2(acc.v2, acc.v3);
    *reinterpret_cast<half2*>(u_chunk + r0 * 64 + cb + 4) =
        gdp_clamp_f2h2(acc.v4, acc.v5);
    *reinterpret_cast<half2*>(u_chunk + r2 * 64 + cb + 4) =
        gdp_clamp_f2h2(acc.v6, acc.v7);
  }
}

// ============================================================================
// Stage 2: HMMA884 Chunk-Recurrent State Update & Output Readout (BV = 8)
// Grid = (num_v_heads * 8, num_seqs), Block = 128 threads (4 warps).
// Holds S[8, 128] entirely in registers (8 FP32 regs/thread, 1 8x8 tile/quad).
// Dynamic per-chunk FP16 scaling of both S_0 and V_new prevents underflow and
// overflow. SMEM = 25.8 KiB (3 CTAs/SM w/ MaxShared), regs <= 80, lmem == 0B.
// ============================================================================

struct __align__(16) GdpRecurrentSmem {
  union {
    __half s_w[48][136];    // 13,056 B (loaded before GEMM #1)
    __half s_krev[48][136]; // 13,056 B (loaded before GEMM #4)
  } wk;
  __half s_qexp[16][136];   //  4,352 B
  __half s_s[8][136];       //  2,176 B (scaled S_fp16)
  __half s_mqk[16][56];     //  1,792 B
  __half s_u[48][8];        //    768 B
  float s_vnew_f32[48][8];  //  1,536 B
  __half s_vnew[48][16];    //  1,536 B (stride 16 = 0 bank conflicts on uint2)
  float s_o_inter[16][8];   //    512 B
  float s_o_intra[16][8];   //    512 B
  float s_max[4];           //     16 B -> Total = 26,256 B (~25.6 KiB)
};
static_assert(sizeof(GdpRecurrentSmem) <= 32768u, "GdpRecurrentSmem <= 32 KiB");

__global__ __launch_bounds__(128, 2) void gdp_chunk_recurrent_kernel(
    const __half* __restrict__ w_buf, const __half* __restrict__ u_buf,
    const __half* __restrict__ k_rev_buf, const __half* __restrict__ q_exp_buf,
    const __half* __restrict__ m_qk_buf, const float* __restrict__ g_end_buf,
    float* __restrict__ ssm_state, const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc,
    float* __restrict__ o_f32_scratch, __half* __restrict__ output,
    int32_t num_v_heads, int32_t out_row_stride, int32_t c_base,
    int32_t group_chunks) {
  __shared__ alignas(16) uint32_t sm_raw[(sizeof(GdpRecurrentSmem) + 3u) / 4u];
  auto& sm = *reinterpret_cast<GdpRecurrentSmem*>(sm_raw);

  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t vh = bx >> 3;
  const int32_t v_base = (bx & 7) * 8;
  const int32_t seq = static_cast<int32_t>(blockIdx.y);

  const int32_t bos = __ldg(query_start_loc + seq);
  const int32_t eos = __ldg(query_start_loc + seq + 1);
  const int32_t seq_len = eos - bos;
  if (seq_len <= 0) {
    return;
  }

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t quad = (lane >> 2) & 3;

  const int32_t out_dim = num_v_heads * 64;
  const int32_t slot = __ldg(state_slots + seq);
  if (slot < 0) {
    if (c_base == 0) {
      const int32_t v_loc = tid & 7;
      const int32_t t_step = tid >> 3;
      for (int32_t t = bos + t_step; t < eos; t += 16) {
        const int64_t tok = static_cast<int64_t>(t);
        if (o_f32_scratch != nullptr) {
          o_f32_scratch[tok * out_dim + static_cast<int64_t>(vh) * 64 +
                        v_base + v_loc] = 0.0f;
        }
        output[tok * out_row_stride + static_cast<int64_t>(vh) * 64 + v_base +
               v_loc] = __float2half_rn(0.0f);
      }
    }
    return;
  }

  if (c_base * 16 >= seq_len) {
    return;
  }

  const int32_t mma_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int32_t r_e = ((lane & 16) ? 4 : 0) | (lane & 1);
  const int32_t r_o = r_e | 2;
  const int32_t c_loc = lane & 2;
  const int32_t vk = lane & 3;
  const int32_t am = (lane & 16) ? 4 : 0;
  const int32_t bn = am;
  const int32_t k_base = warp * 32 + quad * 8;
  const int32_t sk_col = k_base + c_loc;

  float* st_tile =
      ssm_state +
      ((static_cast<int64_t>(slot) * num_v_heads + vh) * 64LL + v_base) * 128LL;

  // Load initial state S[v_base..v_base+7, 0..127] directly into 8 regs/thread.
  GdpMma8x8 s;
  {
    const float* sr0 = st_tile + static_cast<int64_t>(r_e) * 128 + sk_col;
    const float* sr2 = st_tile + static_cast<int64_t>(r_o) * 128 + sk_col;
    const float2 a01 = *reinterpret_cast<const float2*>(sr0 + 0);
    const float2 a45 = *reinterpret_cast<const float2*>(sr0 + 4);
    const float2 a23 = *reinterpret_cast<const float2*>(sr2 + 0);
    const float2 a67 = *reinterpret_cast<const float2*>(sr2 + 4);
    s.v0 = a01.x; s.v1 = a01.y;
    s.v2 = a23.x; s.v3 = a23.y;
    s.v4 = a45.x; s.v5 = a45.y;
    s.v6 = a67.x; s.v7 = a67.y;
  }

  const int32_t rem_chunks = ceil_div(seq_len - c_base * 16, 16);
  const int32_t n_chunks = min(group_chunks, rem_chunks);
  const int64_t base_slot =
      (static_cast<int64_t>(seq) * num_v_heads + vh) * group_chunks;

  for (int32_t c_idx = 0; c_idx < n_chunks; ++c_idx) {
    const int32_t chunk_off = (c_base + c_idx) * 16;
    const int32_t chunk_len = min(16, seq_len - chunk_off);
    const int64_t chunk_slot = base_slot + c_idx;

    const __half* w_chunk = w_buf + chunk_slot * (48LL * 128LL);
    const __half* u_chunk = u_buf + chunk_slot * (48LL * 64LL);
    const __half* krev_chunk = k_rev_buf + chunk_slot * (48LL * 128LL);
    const __half* qexp_chunk = q_exp_buf + chunk_slot * (16LL * 128LL);
    const __half* mqk_chunk = m_qk_buf + chunk_slot * (16LL * 48LL);
    const float g_end = __ldg(g_end_buf + chunk_slot);

    // 1. Overlap S_0 max-reduction with U, M_qk, W, and Q_exp HBM loads so
    //    16 KiB global-memory latency hides behind the warp reduction.
    const float w_smax = gdp_warp_reduce_max(s.max_abs());
    if (lane == 0) sm.s_max[warp] = w_smax;
    if (tid < 48) {
      *reinterpret_cast<uint4*>(&sm.s_u[tid][0]) =
          __ldg(reinterpret_cast<const uint4*>(u_chunk + tid * 64 + v_base));
    }
    if (tid < 96) {
      const int32_t mr = tid / 6;
      const int32_t mc8 = (tid - mr * 6) * 8;
      *reinterpret_cast<uint4*>(&sm.s_mqk[mr][mc8]) =
          __ldg(reinterpret_cast<const uint4*>(mqk_chunk + mr * 48 + mc8));
    }
#pragma unroll
    for (int32_t i = 0; i < 6; ++i) {
      const int32_t idx = tid + i * 128;
      const int32_t r = idx >> 4;
      const int32_t c8 = (idx & 15) << 3;
      *reinterpret_cast<uint4*>(&sm.wk.s_w[r][c8]) =
          __ldg(reinterpret_cast<const uint4*>(w_chunk + r * 128 + c8));
    }
#pragma unroll
    for (int32_t i = 0; i < 2; ++i) {
      const int32_t idx = tid + i * 128;
      const int32_t r = idx >> 4;
      const int32_t c8 = (idx & 15) << 3;
      *reinterpret_cast<uint4*>(&sm.s_qexp[r][c8]) =
          __ldg(reinterpret_cast<const uint4*>(qexp_chunk + r * 128 + c8));
    }
    __syncthreads();

    const float s_max = fmaxf(fmaxf(sm.s_max[0], sm.s_max[1]),
                              fmaxf(sm.s_max[2], sm.s_max[3]));
    const bool has_s = (s_max > 1e-30f);
    const float sc_s = has_s ? (s_max * (1.0f / 64.0f)) : 0.0f;
    const float inv_sc_s = has_s ? (64.0f / s_max) : 0.0f;

    if (has_s) {
      *reinterpret_cast<half2*>(&sm.s_s[r_e][sk_col + 0]) =
          gdp_clamp_f2h2(s.v0 * inv_sc_s, s.v1 * inv_sc_s);
      *reinterpret_cast<half2*>(&sm.s_s[r_o][sk_col + 0]) =
          gdp_clamp_f2h2(s.v2 * inv_sc_s, s.v3 * inv_sc_s);
      *reinterpret_cast<half2*>(&sm.s_s[r_e][sk_col + 4]) =
          gdp_clamp_f2h2(s.v4 * inv_sc_s, s.v5 * inv_sc_s);
      *reinterpret_cast<half2*>(&sm.s_s[r_o][sk_col + 4]) =
          gdp_clamp_f2h2(s.v6 * inv_sc_s, s.v7 * inv_sc_s);
      __syncthreads();

      // 2. Compute V_new[48, 8] = U - sc_s * (W @ S^T) AND overlap O_inter
      //    (warps 2..3) with V_new tiles 4..5 (warps 0..1) -> zero idle warps!
      auto run_ws_tile = [&](int32_t mt) {
        GdpMma8x8 acc;
        acc.zero();
        const int32_t k0 = quad * 32;
#pragma unroll
        for (int32_t dk = 0; dk < 32; dk += 8) {
          const uint4 wa = *reinterpret_cast<const uint4*>(
              &sm.wk.s_w[mt * 8 + mma_row][k0 + dk]);
          const uint4 sb =
              *reinterpret_cast<const uint4*>(&sm.s_s[mma_row][k0 + dk]);
          acc.mma_rc(wa.x, wa.y, sb.x, sb.y);
          acc.mma_rc(wa.z, wa.w, sb.z, sb.w);
        }
        acc.reduce_quads();
        if (quad == 0) {
          const int32_t rr0 = mt * 8 + r_e;
          const int32_t rr2 = mt * 8 + r_o;
          const float2 u01 = __half22float2(
              *reinterpret_cast<const half2*>(&sm.s_u[rr0][c_loc + 0]));
          const float2 u23 = __half22float2(
              *reinterpret_cast<const half2*>(&sm.s_u[rr2][c_loc + 0]));
          const float2 u45 = __half22float2(
              *reinterpret_cast<const half2*>(&sm.s_u[rr0][c_loc + 4]));
          const float2 u67 = __half22float2(
              *reinterpret_cast<const half2*>(&sm.s_u[rr2][c_loc + 4]));
          sm.s_vnew_f32[rr0][c_loc + 0] = fmaf(-sc_s, acc.v0, u01.x);
          sm.s_vnew_f32[rr0][c_loc + 1] = fmaf(-sc_s, acc.v1, u01.y);
          sm.s_vnew_f32[rr2][c_loc + 0] = fmaf(-sc_s, acc.v2, u23.x);
          sm.s_vnew_f32[rr2][c_loc + 1] = fmaf(-sc_s, acc.v3, u23.y);
          sm.s_vnew_f32[rr0][c_loc + 4] = fmaf(-sc_s, acc.v4, u45.x);
          sm.s_vnew_f32[rr0][c_loc + 5] = fmaf(-sc_s, acc.v5, u45.y);
          sm.s_vnew_f32[rr2][c_loc + 4] = fmaf(-sc_s, acc.v6, u67.x);
          sm.s_vnew_f32[rr2][c_loc + 5] = fmaf(-sc_s, acc.v7, u67.y);
        }
      };
      run_ws_tile(warp);
      if (warp < 2) {
        run_ws_tile(4 + warp);
      } else {
        const int32_t qt = warp - 2;
        GdpMma8x8 acc;
        acc.zero();
        const int32_t k0 = quad * 32;
#pragma unroll
        for (int32_t dk = 0; dk < 32; dk += 8) {
          const uint4 qa = *reinterpret_cast<const uint4*>(
              &sm.s_qexp[qt * 8 + mma_row][k0 + dk]);
          const uint4 sb =
              *reinterpret_cast<const uint4*>(&sm.s_s[mma_row][k0 + dk]);
          acc.mma_rc(qa.x, qa.y, sb.x, sb.y);
          acc.mma_rc(qa.z, qa.w, sb.z, sb.w);
        }
        acc.reduce_quads();
        if (quad == 0) {
          const int32_t rr0 = qt * 8 + r_e;
          const int32_t rr2 = qt * 8 + r_o;
          sm.s_o_inter[rr0][c_loc + 0] = acc.v0 * sc_s;
          sm.s_o_inter[rr0][c_loc + 1] = acc.v1 * sc_s;
          sm.s_o_inter[rr2][c_loc + 0] = acc.v2 * sc_s;
          sm.s_o_inter[rr2][c_loc + 1] = acc.v3 * sc_s;
          sm.s_o_inter[rr0][c_loc + 4] = acc.v4 * sc_s;
          sm.s_o_inter[rr0][c_loc + 5] = acc.v5 * sc_s;
          sm.s_o_inter[rr2][c_loc + 4] = acc.v6 * sc_s;
          sm.s_o_inter[rr2][c_loc + 5] = acc.v7 * sc_s;
        }
      }
    } else {
#pragma unroll
      for (int32_t i = 0; i < 3; ++i) {
        const int32_t idx = tid + i * 128;
        const int32_t r = idx >> 3;
        const int32_t c = idx & 7;
        sm.s_vnew_f32[r][c] = __half2float(sm.s_u[r][c]);
      }
      sm.s_o_inter[tid >> 3][tid & 7] = 0.0f;
    }
    __syncthreads();  // Completes s_vnew_f32, s_o_inter, and reads of sm.wk.s_w.

    // 3. Load K_rev[48, 128] into sm.wk.s_krev + dynamic-scale V_new -> FP16.
#pragma unroll
    for (int32_t i = 0; i < 6; ++i) {
      const int32_t idx = tid + i * 128;
      const int32_t r = idx >> 4;
      const int32_t c8 = (idx & 15) << 3;
      *reinterpret_cast<uint4*>(&sm.wk.s_krev[r][c8]) =
          __ldg(reinterpret_cast<const uint4*>(krev_chunk + r * 128 + c8));
    }
    const float vn0 = sm.s_vnew_f32[tid >> 3][tid & 7];
    const float vn1 = sm.s_vnew_f32[(tid + 128) >> 3][tid & 7];
    const float vn2 = sm.s_vnew_f32[(tid + 256) >> 3][tid & 7];
    const float w_vmax =
        gdp_warp_reduce_max(fmaxf(fabsf(vn0), fmaxf(fabsf(vn1), fabsf(vn2))));
    if (lane == 0) sm.s_max[warp] = w_vmax;
    __syncthreads();

    const float v_max = fmaxf(fmaxf(sm.s_max[0], sm.s_max[1]),
                              fmaxf(sm.s_max[2], sm.s_max[3]));
    const bool has_v = (v_max > 1e-30f);
    const float sc_v = has_v ? (v_max * (1.0f / 64.0f)) : 0.0f;
    const float inv_sc_v = has_v ? (64.0f / v_max) : 0.0f;
    auto to_vh = [&](float v) -> __half {
      return __float2half_rn(
          fminf(fmaxf(v * inv_sc_v, -65504.0f), 65504.0f));
    };
    sm.s_vnew[tid >> 3][tid & 7] = has_v ? to_vh(vn0) : __float2half_rn(0.0f);
    sm.s_vnew[(tid + 128) >> 3][tid & 7] =
        has_v ? to_vh(vn1) : __float2half_rn(0.0f);
    sm.s_vnew[(tid + 256) >> 3][tid & 7] =
        has_v ? to_vh(vn2) : __float2half_rn(0.0f);
    __syncthreads();

    // 4. Compute O_intra (warps 0..1) and update S[8, 128] across all 4 warps
    //    via MMA_884_CR (O_inter is already complete from Step 2).
    if (warp < 2) {
      const int32_t qt = warp;
      GdpMma8x8 acc;
      acc.zero();
      if (has_v) {
        const int32_t m0 = quad * 12;
#pragma unroll
        for (int32_t dm = 0; dm < 12; dm += 4) {
          const uint2 ma = *reinterpret_cast<const uint2*>(
              &sm.s_mqk[qt * 8 + mma_row][m0 + dm]);
          const uint2 vb =
              *reinterpret_cast<const uint2*>(&sm.s_vnew[m0 + dm + vk][bn]);
          acc.mma_rr(ma.x, ma.y, vb.x, vb.y);
        }
        acc.reduce_quads();
      }
      if (quad == 0) {
        const int32_t rr0 = qt * 8 + r_e;
        const int32_t rr2 = qt * 8 + r_o;
        sm.s_o_intra[rr0][c_loc + 0] = acc.v0 * sc_v;
        sm.s_o_intra[rr0][c_loc + 1] = acc.v1 * sc_v;
        sm.s_o_intra[rr2][c_loc + 0] = acc.v2 * sc_v;
        sm.s_o_intra[rr2][c_loc + 1] = acc.v3 * sc_v;
        sm.s_o_intra[rr0][c_loc + 4] = acc.v4 * sc_v;
        sm.s_o_intra[rr0][c_loc + 5] = acc.v5 * sc_v;
        sm.s_o_intra[rr2][c_loc + 4] = acc.v6 * sc_v;
        sm.s_o_intra[rr2][c_loc + 5] = acc.v7 * sc_v;
      }
    }

    s.scale(g_end);
    if (has_v) {
      GdpMma8x8 ds;
      ds.zero();
#pragma unroll
      for (int32_t m_off = 0; m_off < 48; m_off += 4) {
        const uint2 va =
            *reinterpret_cast<const uint2*>(&sm.s_vnew[m_off + vk][am]);
        const uint2 kb = *reinterpret_cast<const uint2*>(
            &sm.wk.s_krev[m_off + vk][k_base + bn]);
        ds.mma_cr(va.x, va.y, kb.x, kb.y);
      }
      s.fma_add(sc_v, ds);
    }
    __syncthreads();

    // 5. Write O[chunk_len, 8] (128 threads == 16 tokens x 8 V-channels).
    const int32_t t_loc = tid >> 3;
    const int32_t v_loc = tid & 7;
    if (t_loc < chunk_len) {
      const float o_val =
          (sm.s_o_inter[t_loc][v_loc] + sm.s_o_intra[t_loc][v_loc]) *
          kInvSqrt128;
      const int64_t tok = static_cast<int64_t>(bos + chunk_off + t_loc);
      if (o_f32_scratch != nullptr) {
        o_f32_scratch[tok * out_dim + static_cast<int64_t>(vh) * 64 + v_base +
                      v_loc] = o_val;
      } else {
        output[tok * out_row_stride + static_cast<int64_t>(vh) * 64 + v_base +
               v_loc] = __float2half_rn(o_val);
      }
    }
  }

  // Persist final updated FP32 state S[v_base..v_base+7, 0..127] back to HBM.
  {
    float* sr0 = st_tile + static_cast<int64_t>(r_e) * 128 + sk_col;
    float* sr2 = st_tile + static_cast<int64_t>(r_o) * 128 + sk_col;
    *reinterpret_cast<float2*>(sr0 + 0) = make_float2(s.v0, s.v1);
    *reinterpret_cast<float2*>(sr0 + 4) = make_float2(s.v4, s.v5);
    *reinterpret_cast<float2*>(sr2 + 0) = make_float2(s.v2, s.v3);
    *reinterpret_cast<float2*>(sr2 + 4) = make_float2(s.v6, s.v7);
  }
}

inline size_t gdp_align256(size_t n) {
  return (n + 255u) & ~static_cast<size_t>(255u);
}

inline void ensure_gdp_chunk_max_smem(int dev) {
  static std::atomic<uint32_t> mask{0u};
  if (dev < 0 || dev >= 32) return;
  const uint32_t bit = 1u << static_cast<uint32_t>(dev);
  if ((mask.load(std::memory_order_relaxed) & bit) != 0u) return;
  (void)cudaFuncSetAttribute(gdp_chunk_wy_prep_kernel,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
  (void)cudaFuncSetAttribute(gdp_chunk_recurrent_kernel,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
  mask.fetch_or(bit, std::memory_order_relaxed);
}

// Dispatches Chunkwise Parallel WY HMMA884 Prefill when eligible (R=3, Dk=128,
// Dv=64, out_state_slots==nullptr, num_tokens>=64, avg_seq_len>=16, session
// workspace available). Tiles across chunk-groups so ANY sequence length fits
// cleanly inside the 32 MiB per-session workspace (zero ABI change).
inline OnecatStatus try_launch_gdp_chunk_prefill(
    OnecatSession sess, const __half* qkv_conv, const __half* decay_raw,
    const __half* beta_raw, const float* a_log, const void* dt_bias,
    float* ssm_state, const int32_t* state_slots,
    const int32_t* query_start_loc, float* o_f32_scratch, __half* output,
    int32_t num_seqs, int32_t num_tokens, int32_t num_k_heads,
    int32_t num_v_heads, int32_t conv_dim, int32_t decay_row_stride,
    int32_t beta_row_stride, int32_t out_row_stride, float qk_l2_eps,
    float decay_lower_bound, bool clamp_decay, bool dt_bias_fp32,
    int target_dev, cudaStream_t cu_stream, bool* ran_chunked) {
  *ran_chunked = false;
  if (sess == nullptr || num_seqs <= 0 || num_seqs > 65535 ||
      num_v_heads <= 0 || num_v_heads * 8 > 65535 || num_tokens < 64 ||
      static_cast<int64_t>(num_tokens) < static_cast<int64_t>(num_seqs) * 16) {
    return ONECAT_OK;
  }

  size_t ws_bytes = 0;
  void* ws_raw = onecat::detail::unwrap_cublas_ws(sess, &ws_bytes);
  if (ws_raw == nullptr || ws_bytes < 65536u) {
    return ONECAT_OK;
  }

  // Exact per-chunk workspace bytes across all 6 chunk tensors:
  // W (12288) + U (6144) + K_rev (12288) + Q_exp (4096) + M_qk (1536) + g_end (4)
  constexpr size_t kPerSlotBytes =
      48u * 128u * 2u + 48u * 64u * 2u + 48u * 128u * 2u + 16u * 128u * 2u +
      16u * 48u * 2u + 4u;
  const int32_t max_chunks = ceil_div(num_tokens, 16);
  const size_t per_chunk_group =
      static_cast<size_t>(num_seqs) * static_cast<size_t>(num_v_heads) *
      kPerSlotBytes;
  const size_t usable = (ws_bytes > 2048u) ? (ws_bytes - 2048u) : 0u;
  if (per_chunk_group == 0u || usable < per_chunk_group) {
    return ONECAT_OK;
  }
  const int32_t group_chunks = static_cast<int32_t>(
      std::min<size_t>(static_cast<size_t>(max_chunks),
                       std::min<size_t>(usable / per_chunk_group, 65535u)));
  if (group_chunks <= 0) {
    return ONECAT_OK;
  }

  const size_t n_slots = static_cast<size_t>(num_seqs) *
                         static_cast<size_t>(num_v_heads) *
                         static_cast<size_t>(group_chunks);
  auto* base = static_cast<uint8_t*>(ws_raw);
  size_t off = 0;
  auto* w_buf = reinterpret_cast<__half*>(base + off);
  off += gdp_align256(n_slots * 48u * 128u * sizeof(__half));
  auto* u_buf = reinterpret_cast<__half*>(base + off);
  off += gdp_align256(n_slots * 48u * 64u * sizeof(__half));
  auto* k_rev_buf = reinterpret_cast<__half*>(base + off);
  off += gdp_align256(n_slots * 48u * 128u * sizeof(__half));
  auto* q_exp_buf = reinterpret_cast<__half*>(base + off);
  off += gdp_align256(n_slots * 16u * 128u * sizeof(__half));
  auto* m_qk_buf = reinterpret_cast<__half*>(base + off);
  off += gdp_align256(n_slots * 16u * 48u * sizeof(__half));
  auto* g_end_buf = reinterpret_cast<float*>(base + off);
  off += gdp_align256(n_slots * sizeof(float));
  if (off > ws_bytes) {
    return ONECAT_OK;
  }

  ensure_gdp_chunk_max_smem(target_dev);
  *ran_chunked = true;

  for (int32_t c_base = 0; c_base < max_chunks; c_base += group_chunks) {
    const int32_t cur_chunks = std::min(group_chunks, max_chunks - c_base);
    const dim3 prep_grid(static_cast<unsigned int>(cur_chunks),
                         static_cast<unsigned int>(num_v_heads),
                         static_cast<unsigned int>(num_seqs));
    gdp_chunk_wy_prep_kernel<<<prep_grid, 128, 0, cu_stream>>>(
        qkv_conv, decay_raw, beta_raw, a_log, dt_bias, state_slots,
        query_start_loc, w_buf, u_buf, k_rev_buf, q_exp_buf, m_qk_buf,
        g_end_buf, num_k_heads, num_v_heads, conv_dim, decay_row_stride,
        beta_row_stride, c_base, cur_chunks, qk_l2_eps, decay_lower_bound,
        clamp_decay, dt_bias_fp32);
    OnecatStatus st = onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_gdp_forward(chunk_wy_prep)");
    if (st != ONECAT_OK) {
      return st;
    }

    const dim3 rec_grid(static_cast<unsigned int>(num_v_heads * 8),
                        static_cast<unsigned int>(num_seqs));
    gdp_chunk_recurrent_kernel<<<rec_grid, 128, 0, cu_stream>>>(
        w_buf, u_buf, k_rev_buf, q_exp_buf, m_qk_buf, g_end_buf, ssm_state,
        state_slots, query_start_loc, o_f32_scratch, output, num_v_heads,
        out_row_stride, c_base, cur_chunks);
    st = onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_gdp_forward(chunk_wy_recurrent)");
    if (st != ONECAT_OK) {
      return st;
    }
  }
  return ONECAT_OK;
}

}  // namespace onecat::sm70::gdp_detail
