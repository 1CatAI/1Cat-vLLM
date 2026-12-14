// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// GDN target-verification recurrent update (sigmoid gating + gated delta rule)
// for SM70. Same contract as fused_sigmoid_gating_delta_rule_update_mixed_qkv
// on the spec-decode route: packed [T, q | k | v] fp16 rows, cu_seqlens,
// per-token state slots [N, S], num_accepted_tokens, fp32 state [slots, HV, V,
// K] updated in place for every token, o [T, HV, V] fp16.
//
// Each CTA cooperatively precomputes all T step Q/K L2 normalizations, gating
// scalars, and V/replay slices into shared memory in parallel across warps
// while initial state loads are in flight from HBM, keeping the serial T-step
// recurrence free of global-memory stalls and low in register pressure.
#include <torch/all.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace {
constexpr int KD = 128, TMAX = 16, REPLAY_TMAX = 8;

__device__ __forceinline__ float tof(float v) { return v; }
__device__ __forceinline__ float tof(half v) { return __half2float(v); }

struct P {
  const half* qkv;
  const half* a;
  const half* b;
  float* state;
  half* o;
  const int* cu;
  const int* idx;
  const int* nacc;
  long long s_state;  // state slot stride (elements)
  int num_slots;      // state.size(0)
  int s_idx;          // ssm_state_indices row stride
  int qkv_stride;
  int H, HV;
  int lda, ldb;  // row strides of a / b (elements), HV when contiguous
  float scale;
  // replay mode: rbuf holds two sides x nmax sequences of the previous/current
  // round's normalized k [TMAX][H][KD], raw v [TMAX][HV][KD] and (decay, beta)
  // [TMAX][HV][2], fp32.
  float* rbuf;
  const int* rn;  // tokens of the previous round to replay (its accepted
                  // count), per sequence
  unsigned* ctr;  // [round, finished CTAs]
  int nmax;
  // Per-sequence replay slot and buffer side: rmap[n] = 2 * slot + side.
  // The round writes side `side` and replays side `side ^ 1`. Null: the
  // shared round counter `ctr` selects the side and slot = n.
  const int* rmap;
  // Current-round token index whose state is also stored to state slot
  // cks[n] (an aligned prefix checkpoint inside the round), -1 for none.
  // ckt[n] == -1 with cks[n] >= 0 stores the replayed state instead (the
  // round starts on the checkpoint boundary).
  const int* ckt;
  const int* cks;
  // Optional fused gated-RMSNorm epilogue (last CTA per head runs exact
  // 1-warp/token norm in-place on p.o using strided p.z).
  const half* z;
  long long z_row_stride;
  const void* norm_w;
  bool norm_w_f32;
  float norm_eps;
  // Optional fused 4-tap causal conv1d + SiLU + conv_state update (eliminates
  // separate conv1d launch and mixed_qkv HBM write/read roundtrip).
  half* conv_state;
  const half* conv_w;
  const int* conv_acc;
  int conv_state_len;
  int conv_w_rs, conv_w_cs;
  long long conv_st_seq_s, conv_st_dim_s, conv_st_tok_s;
  // Precomputed log2 shifts for power-of-2 HV and (HV / H); -1 otherwise.
  int hv_shift, gqa_shift;
};

constexpr int kMaxFusedNormHeads = 4096;
__device__ unsigned g_gdn_verify_norm_done[kMaxFusedNormHeads];
__device__ unsigned g_gdn_verify_conv_done[kMaxFusedNormHeads];

__device__ __forceinline__ void prefetch_l2(const void* addr) {
  asm volatile("prefetch.global.L2 [%0];" ::"l"(addr));
}

__device__ __forceinline__ void gdn_verify_run_fused_norm(const P& p, int bos,
                                                          int Tc, int hv,
                                                          int warp, int lane,
                                                          int warps) {
  if (warp >= Tc) return;
  float w0, w1, w2, w3;
  if (p.norm_w_f32) {
    const float4 wv = __ldg(reinterpret_cast<const float4*>(p.norm_w) + lane);
    w0 = wv.x;
    w1 = wv.y;
    w2 = wv.z;
    w3 = wv.w;
  } else {
    const uint2 wv = __ldg(reinterpret_cast<const uint2*>(p.norm_w) + lane);
    const half2 w01 = *reinterpret_cast<const half2*>(&wv.x);
    const half2 w23 = *reinterpret_cast<const half2*>(&wv.y);
    w0 = __low2float(w01);
    w1 = __high2float(w01);
    w2 = __low2float(w23);
    w3 = __high2float(w23);
  }
  const bool is_sigmoid = p.norm_eps < 0.0f;
  const float eps = is_sigmoid ? -p.norm_eps : p.norm_eps;
  for (int t = warp; t < Tc; t += warps) {
    const long long o_off = ((long long)(bos + t) * p.HV + hv) * KD + lane * 4;
    const long long z_off =
        (long long)(bos + t) * p.z_row_stride + (long long)hv * KD + lane * 4;
    const uint2 xv = __ldcg(reinterpret_cast<const uint2*>(p.o + o_off));
    const uint2 zv = __ldg(reinterpret_cast<const uint2*>(p.z + z_off));
    const half2 x01 = *reinterpret_cast<const half2*>(&xv.x);
    const half2 x23 = *reinterpret_cast<const half2*>(&xv.y);
    const float x0 = __low2float(x01), x1 = __high2float(x01);
    const float x2 = __low2float(x23), x3 = __high2float(x23);
    float sq = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3)));
    const half2 z01 = *reinterpret_cast<const half2*>(&zv.x);
    const half2 z23 = *reinterpret_cast<const half2*>(&zv.y);
    const float z0 = __low2float(z01), z1 = __high2float(z01);
    const float z2 = __low2float(z23), z3 = __high2float(z23);
    const float e0 = __fadd_rn(1.0f, __expf(-z0));
    const float e1 = __fadd_rn(1.0f, __expf(-z1));
    const float e2 = __fadd_rn(1.0f, __expf(-z2));
    const float e3 = __fadd_rn(1.0f, __expf(-z3));
    const float g0 = __fdividef(is_sigmoid ? 1.0f : z0, e0);
    const float g1 = __fdividef(is_sigmoid ? 1.0f : z1, e1);
    const float g2 = __fdividef(is_sigmoid ? 1.0f : z2, e2);
    const float g3 = __fdividef(is_sigmoid ? 1.0f : z3, e3);
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
      sq += __shfl_xor_sync(0xffffffffu, sq, s);
    }
    const float rstd = rsqrtf(fmaf(sq, 1.0f / 128.0f, eps));
    const float y0 = (x0 * rstd) * (w0 * g0);
    const float y1 = (x1 * rstd) * (w1 * g1);
    const float y2 = (x2 * rstd) * (w2 * g2);
    const float y3 = (x3 * rstd) * (w3 * g3);
    const half2 o01 = __floats2half2_rn(y0, y1);
    const half2 o23 = __floats2half2_rn(y2, y3);
    uint2 ov;
    ov.x = *reinterpret_cast<const unsigned*>(&o01);
    ov.y = *reinterpret_cast<const unsigned*>(&o23);
    *reinterpret_cast<uint2*>(p.o + o_off) = ov;
  }
}

__device__ __forceinline__ long long seq_floats(int H, int HV) {
  return (long long)REPLAY_TMAX * (H * KD + HV * KD + HV * 2);
}

// Replay mode: the last CTA to finish advances the round counter (selects the
// buffer side).
__device__ __forceinline__ void round_done(const P& p) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    if (atomicAdd(p.ctr + 1, 1u) == gridDim.x * gridDim.y - 1) {
      p.ctr[1] = 0;
      __threadfence();
      atomicAdd(p.ctr, 1u);
    }
  }
}

__device__ __forceinline__ void stcg_half(half* ptr, half val) {
  unsigned short bits = __half_as_ushort(val);
  asm volatile("st.global.cg.u16 [%0], %1;" ::"l"(ptr), "h"(bits) : "memory");
}

__device__ __forceinline__ void stcg_half2(half* ptr, half2 val) {
  unsigned bits = *reinterpret_cast<const unsigned*>(&val);
  asm volatile("st.global.cg.u32 [%0], %1;" ::"l"(ptr), "r"(bits) : "memory");
}

__device__ __forceinline__ void stcg_uint2(void* ptr, uint2 val) {
  asm volatile("st.global.cg.v2.u32 [%0], {%1, %2};" ::"l"(ptr), "r"(val.x),
               "r"(val.y)
               : "memory");
}

__device__ __forceinline__ void stcs_f4(float4* ptr, float4 val) {
  asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(ptr),
               "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w)
               : "memory");
}

__device__ __forceinline__ void stcs_f2(float2* ptr, float2 val) {
  asm volatile("st.global.cs.v2.f32 [%0], {%1, %2};" ::"l"(ptr), "f"(val.x),
               "f"(val.y)
               : "memory");
}

__device__ __forceinline__ unsigned atomic_add_acq_rel_gpu(unsigned* addr,
                                                           unsigned val) {
  unsigned prev;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(prev)
               : "l"(addr), "r"(val)
               : "memory");
  return prev;
}

__device__ __forceinline__ float conv4_dot_h2(half c0, half c1, half c2,
                                              half xt, half2 w01, half2 w23) {
  const half2 p01 = __hmul2(__halves2half2(c0, c1), w01);
  const half2 p23 = __hmul2(__halves2half2(c2, xt), w23);
  const float2 f01 = __half22float2(p01);
  const float2 f23 = __half22float2(p23);
  float acc = __fadd_rn(0.0f, f01.x);
  acc = __fadd_rn(acc, f01.y);
  acc = __fadd_rn(acc, f23.x);
  acc = __fadd_rn(acc, f23.y);
  return acc;
}

__device__ __forceinline__ float silu_h16_f(float acc) {
  acc = __fdividef(acc, __fadd_rn(1.0f, __expf(-acc)));
  return __half2float(__float2half_rn(acc));
}

// 6 strictly lower-triangular pairs (t, m) per 4-step chunk:
// (1,0), (2,0), (2,1), (3,0), (3,1), (3,2).
__device__ __constant__ uint8_t kGdn4T[6] = {1, 2, 2, 3, 3, 3};
__device__ __constant__ uint8_t kGdn4M[6] = {0, 0, 1, 0, 1, 2};

// ---------------------------------------------------------------------------
// U5-5: 1-CTA-per-head, 32-warp (1024-thread), 1-pass, 8-step full-WY
// gdn_verify SM70 kernel.
//
// The WY (UT-transform) form keeps every token's rank-1 update vector u[m] in
// shared memory, so the whole 8-step recurrence is expressed as
//   S_t = P_cum[t] * S_{-1} + sum_{m<=t} (prod_{j=m+1..t} g_j) u_m k_m^T
// and the verify never touches the fp32 state registers again.  That buys
// three things over the 2-step 16-lane path:
//   * the Gram matrix is built by 28 warps in parallel (one off-diagonal
//     (t, m) pair per warp) instead of 8 warps walking 8 rows,
//   * the 128-wide dot products are reduced with a packed butterfly
//     (6 SHFL for 4 rows, 9 SHFL for 4 k-rows + 4 q-rows at once),
//   * the gated RMSNorm runs straight out of shared memory, so there is no
//     norm atomic and no L2 round trip of `o`.
//
// Selected by default for N * HV >= 32 (C >= 4); smaller batches keep the
// 2-step 16-lane path.
// ---------------------------------------------------------------------------

// 28 strictly lower-triangular pairs (t, m) with 0 <= m < t < 8.
__device__ __constant__ uint8_t kU55PairT[28] = {1, 2, 2, 3, 3, 3, 4, 4, 4, 4,
                                                 5, 5, 5, 5, 5, 6, 6, 6, 6, 6,
                                                 6, 7, 7, 7, 7, 7, 7, 7};
__device__ __constant__ uint8_t kU55PairM[28] = {0, 0, 1, 0, 1, 2, 0, 1, 2, 3,
                                                 0, 1, 2, 3, 4, 0, 1, 2, 3, 4,
                                                 5, 0, 1, 2, 3, 4, 5, 6};

// Butterfly reduction of 4 independent 128-wide dot products.  Lane j (j < 4)
// ends up with the full sum of v_j over all 32 lanes; 6 SHFL.
__device__ __forceinline__ float u55_reduce4_packed(float v0, float v1,
                                                    float v2, float v3,
                                                    int lane) {
  const float s0 = (lane & 1) ? v0 : v1;
  const float s2 = (lane & 1) ? v2 : v3;
  const float a0 = ((lane & 1) ? v1 : v0) + __shfl_xor_sync(0xffffffffu, s0, 1);
  const float a2 = ((lane & 1) ? v3 : v2) + __shfl_xor_sync(0xffffffffu, s2, 1);
  const float s = (lane & 2) ? a0 : a2;
  float val = ((lane & 2) ? a2 : a0) + __shfl_xor_sync(0xffffffffu, s, 2);
  val += __shfl_xor_sync(0xffffffffu, val, 4);
  val += __shfl_xor_sync(0xffffffffu, val, 8);
  val += __shfl_xor_sync(0xffffffffu, val, 16);
  return val;
}

// Same butterfly for 4 k-rows and 4 q-rows at once: lane j (j < 4) holds the
// full k-row sum and lane 4 + j the full q-row sum; 9 SHFL.
__device__ __forceinline__ float u55_reduce8_packed(float k0, float k1,
                                                    float k2, float k3,
                                                    float q0, float q1,
                                                    float q2, float q3,
                                                    int lane) {
  const float sk0 = (lane & 1) ? k0 : k1;
  const float sk2 = (lane & 1) ? k2 : k3;
  const float sq0 = (lane & 1) ? q0 : q1;
  const float sq2 = (lane & 1) ? q2 : q3;
  const float ak0 =
      ((lane & 1) ? k1 : k0) + __shfl_xor_sync(0xffffffffu, sk0, 1);
  const float ak2 =
      ((lane & 1) ? k3 : k2) + __shfl_xor_sync(0xffffffffu, sk2, 1);
  const float aq0 =
      ((lane & 1) ? q1 : q0) + __shfl_xor_sync(0xffffffffu, sq0, 1);
  const float aq2 =
      ((lane & 1) ? q3 : q2) + __shfl_xor_sync(0xffffffffu, sq2, 1);
  const float sk = (lane & 2) ? ak0 : ak2;
  const float sq = (lane & 2) ? aq0 : aq2;
  const float bk =
      ((lane & 2) ? ak2 : ak0) + __shfl_xor_sync(0xffffffffu, sk, 2);
  const float bq =
      ((lane & 2) ? aq2 : aq0) + __shfl_xor_sync(0xffffffffu, sq, 2);
  const float s = (lane & 4) ? bk : bq;
  float val = ((lane & 4) ? bq : bk) + __shfl_xor_sync(0xffffffffu, s, 4);
  val += __shfl_xor_sync(0xffffffffu, val, 8);
  val += __shfl_xor_sync(0xffffffffu, val, 16);
  return val;
}

// One CTA per (sequence, head): 32 warps x 4 state rows = 128 rows.
struct GdnVerifyU55Smem {
  alignas(16) float q[8][KD];
  alignas(16) float k[8][KD];
  alignas(16) float rk[8][KD];
  alignas(16) float v[8][KD];
  alignas(16) float rv[8][KD];
  alignas(16) float u[8][KD];
  alignas(16) half o_h[8][KD];
  alignas(16) half qk_conv_wb[10][2 * KD];
  float2 gb[8];
  float2 rgb[8];
  float P_cum[8];
  float W_kk[8][8];
  float W_qk[8][8];
  float rP_cum[8];
  float rW_kk[8][8];
  float rW_upd[8];
  float rG_tot;
  bool is_last_conv;
};

template <int TT, int CTA_ROWS, bool REPLAY, bool FusedConv = false>
struct GdnVerifySmem {
  alignas(16) float q[TT][KD];
  alignas(16) float k[TT][KD];
  alignas(16) float rk[REPLAY ? REPLAY_TMAX : 1][KD];
  alignas(16) float v[TT][CTA_ROWS];
  alignas(16) float rv[REPLAY ? REPLAY_TMAX : 1][CTA_ROWS];
  alignas(16) half o_buf[TT][CTA_ROWS];
  alignas(16) half vseq[FusedConv ? (3 + TT) : 1][FusedConv ? CTA_ROWS : 1];
  alignas(16) half vw[FusedConv ? 4 : 1][FusedConv ? CTA_ROWS : 1];
  float2 gb[TT];
  float2 rgb[REPLAY ? REPLAY_TMAX : 1];
  float kq[TT];
  float kk4[REPLAY ? 2 : 1][REPLAY ? 6 : 1];
  float kq4[REPLAY ? 2 : 1][REPLAY ? 6 : 1];
  float rkk4[REPLAY ? 2 : 1][REPLAY ? 6 : 1];
};

struct GdnVerify2StepSmem {
  alignas(16) float q[8][KD];
  alignas(16) float k[8][KD];
  alignas(16) float rk[REPLAY_TMAX][KD];
  alignas(16) float v[8][16];
  alignas(16) float rv[REPLAY_TMAX][16];
  alignas(16) half vseq[11][16];
  alignas(16) half vw[4][16];
  float2 gb[8];
  float2 rgb[REPLAY_TMAX];
  float kq[8];
};

template <typename TA, typename TD, int WARPS, int ROWS, bool REPLAY, int TT,
          bool FusedNorm = false, bool FusedConv = false>
__global__ __launch_bounds__(WARPS * 32, (WARPS <= 4 ? 4 : 2)) void gdn_verify(
    P p, const TA* __restrict__ A_log, const TD* __restrict__ dt_bias) {
  constexpr int CTA_ROWS = WARPS * ROWS;
  constexpr bool USE_2STEP_16LANE =
      REPLAY && FusedNorm && (WARPS == 8) && (ROWS == 2) && (TT == 8);
  if constexpr (USE_2STEP_16LANE) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    int n, hv, h, gqa_ratio;
    bool is_h_owner;
    if (__builtin_expect(p.hv_shift >= 0 && p.gqa_shift >= 0, 1)) {
      n = blockIdx.y >> p.hv_shift;
      hv = blockIdx.y & ((1 << p.hv_shift) - 1);
      h = hv >> p.gqa_shift;
      gqa_ratio = 1 << p.gqa_shift;
      is_h_owner = (hv & (gqa_ratio - 1)) == 0;
    } else {
      n = blockIdx.y / p.HV;
      hv = blockIdx.y - n * p.HV;
      gqa_ratio = p.HV / p.H;
      h = hv / gqa_ratio;
      is_h_owner = (hv - h * gqa_ratio) == 0;
    }

    const int bos = __ldg(p.cu + n), T = __ldg(p.cu + n + 1) - bos;
    const int R0 = min(__ldg(p.rn + n), REPLAY_TMAX);
    if (T <= 0 && R0 <= 0) {
      if (!p.rmap) round_done(p);
      return;
    }
    const int slot0 = (0 < p.s_idx) ? __ldg(p.idx + n * p.s_idx) : -1;
    if (slot0 < 0 || slot0 >= p.num_slots) {
      if constexpr (FusedNorm) {
        const int cta_row0_pad = blockIdx.x * CTA_ROWS;
        const int Tc_pad = min(T, TT);
        if (tid < Tc_pad * CTA_ROWS) {
          const int pt = tid >> 4, pc = tid & 15;
          p.o[((long long)(bos + pt) * p.HV + hv) * KD + cta_row0_pad + pc] =
              __float2half(0.0f);
        }
      }
      if (!p.rmap) round_done(p);
      return;
    }
    const int rmap_n = p.rmap ? __ldg(p.rmap + n) : 0;
    const int rs = p.rmap ? (rmap_n >> 1) : n;
    if (rs < 0 || rs >= p.nmax) {
      if (!p.rmap) round_done(p);
      return;
    }

    const int cta_row0 = blockIdx.x * CTA_ROWS;
    const int cta_vo = 2 * p.H * KD + hv * KD + cta_row0;
    const int hw = lane >> 4, l16 = lane & 15;
    const int my_row_16 = cta_row0 + warp * 2 + hw;
    const int row0 = cta_row0 + warp * ROWS;

    // Issue cold-L2 HBM state loads immediately while conv1d/L2-norm execute.
    const long long st_row_off = ((long long)hv * KD + my_row_16) * KD;
    const float4* sp = reinterpret_cast<const float4*>(
        p.state + slot0 * p.s_state + st_row_off);
    float4 st0 = __ldcs(sp + l16);
    float4 st1 = __ldcs(sp + 16 + l16);

    const int Tc = min(T, TT);
    if constexpr (FusedNorm) {
      if (blockIdx.x == 0 && Tc > 0) {
        if (warp < Tc && (lane & 3) == 0) {
          prefetch_l2(p.z + (long long)(bos + warp) * p.z_row_stride +
                      (long long)hv * KD + lane * 4);
        }
        if (blockIdx.y == 0 && warp == 0 && (lane & 3) == 0) {
          prefetch_l2(reinterpret_cast<const char*>(p.norm_w) +
                      lane * (p.norm_w_f32 ? 16 : 8));
        }
      }
    }

    __shared__ GdnVerify2StepSmem smem;
    __shared__ bool is_last_conv;

    const unsigned side =
        p.rmap ? (unsigned)(rmap_n & 1) : (__ldcg(p.ctr) & 1u);
    const long long SEQ = seq_floats(p.H, p.HV);
    float* cur = p.rbuf + ((long long)side * p.nmax + rs) * SEQ;
    const float* prv = p.rbuf + ((long long)(side ^ 1u) * p.nmax + rs) * SEQ;

    if (warp < R0) {
      *reinterpret_cast<float4*>(&smem.rk[warp][lane * 4]) = __ldg(
          reinterpret_cast<const float4*>(prv + (warp * p.H + h) * KD) + lane);
      if (lane < CTA_ROWS) {
        smem.rv[warp][lane] = __ldg(prv + REPLAY_TMAX * p.H * KD +
                                    (warp * p.HV + hv) * KD + cta_row0 + lane);
      }
      if (lane == 0) {
        smem.rgb[warp] = __ldg(reinterpret_cast<const float2*>(
                                   prv + REPLAY_TMAX * (p.H + p.HV) * KD) +
                               warp * p.HV + hv);
      }
    }

    // Single-warp gating (Warp 7 lanes 0..Tc-1 -> 8x fewer MUFU warp issues).
    if (warp == 7 && lane < Tc) {
      const float negA = -__expf(tof(__ldg(A_log + hv)));
      const float dtb = tof(__ldg(dt_bias + hv));
      const float ar = __half2float(__ldg(p.a + (bos + lane) * p.lda + hv));
      const float br = __half2float(__ldg(p.b + (bos + lane) * p.ldb + hv));
      const float x = ar + dtb;
      const float sp_val = x <= 20.f ? __logf(1.f + __expf(x)) : x;
      smem.gb[lane] = make_float2(__expf(negA * sp_val),
                                  __fdividef(1.f, 1.f + __expf(-br)));
    }

    half* qk_st_base = nullptr;
    half2 qk_col12 = __halves2half2(__float2half(0.0f), __float2half(0.0f));
    half2 qk_r01 = qk_col12, qk_r23 = qk_col12, qk_r45 = qk_col12,
          qk_r67 = qk_col12;
    bool conv_ok = false;

    if (Tc > 0) {
      const bool is_k = tid >= KD;
      const int c_local = tid & (KD - 1);
      const int qk_ch = (is_k ? p.H * KD : 0) + h * KD + c_local;
      if constexpr (FusedConv) {
        const int acc_off = __ldg(p.conv_acc + n) - 1;
        conv_ok = (acc_off >= 0 && (acc_off + 2) < p.conv_state_len &&
                   (2 + Tc) <= p.conv_state_len);
        const bool w_vec4 = (p.conv_w_cs == 1) && ((p.conv_w_rs & 3) == 0) &&
                            ((reinterpret_cast<uintptr_t>(p.conv_w) & 7u) == 0);
        if (warp < Tc && lane < CTA_ROWS) {
          const half vxt =
              __ldg(p.qkv + static_cast<long long>(bos + warp) * p.qkv_stride +
                    cta_vo + lane);
          if (conv_ok)
            smem.vseq[3 + warp][lane] = vxt;
          else
            smem.v[warp][lane] = __half2float(vxt);
        }
        if (conv_ok && warp < 4 && lane >= 16) {
          const int v_mc = lane - 16;
          const int v_ch = cta_vo + v_mc;
          if (warp < 3) {
            const half* vst_r =
                p.conv_state + static_cast<long long>(slot0) * p.conv_st_seq_s +
                static_cast<long long>(v_ch) * p.conv_st_dim_s;
            smem.vseq[warp][v_mc] = vst_r[(acc_off + warp) * p.conv_st_tok_s];
          } else {
            const half* vwb =
                p.conv_w + static_cast<long long>(v_ch) * p.conv_w_rs;
            if (w_vec4) {
              const uint2 vw4 = __ldg(reinterpret_cast<const uint2*>(vwb));
              const half* vwh = reinterpret_cast<const half*>(&vw4);
              smem.vw[0][v_mc] = vwh[0];
              smem.vw[1][v_mc] = vwh[1];
              smem.vw[2][v_mc] = vwh[2];
              smem.vw[3][v_mc] = vwh[3];
            } else {
              smem.vw[0][v_mc] = __ldg(vwb + 0 * p.conv_w_cs);
              smem.vw[1][v_mc] = __ldg(vwb + 1 * p.conv_w_cs);
              smem.vw[2][v_mc] = __ldg(vwb + 2 * p.conv_w_cs);
              smem.vw[3][v_mc] = __ldg(vwb + 3 * p.conv_w_cs);
            }
          }
        }
        if (conv_ok) {
          qk_st_base = p.conv_state +
                       static_cast<long long>(slot0) * p.conv_st_seq_s +
                       static_cast<long long>(qk_ch) * p.conv_st_dim_s;
          const half c0 = qk_st_base[(acc_off + 0) * p.conv_st_tok_s];
          const half c1 = qk_st_base[(acc_off + 1) * p.conv_st_tok_s];
          const half c2 = qk_st_base[(acc_off + 2) * p.conv_st_tok_s];
          qk_col12 = __halves2half2(c1, c2);
          const half* wb =
              p.conv_w + static_cast<long long>(qk_ch) * p.conv_w_rs;
          half2 w01, w23;
          if (w_vec4) {
            const uint2 w4 = __ldg(reinterpret_cast<const uint2*>(wb));
            w01 = *reinterpret_cast<const half2*>(&w4.x);
            w23 = *reinterpret_cast<const half2*>(&w4.y);
          } else {
            w01 = __halves2half2(__ldg(wb + 0 * p.conv_w_cs),
                                 __ldg(wb + 1 * p.conv_w_cs));
            w23 = __halves2half2(__ldg(wb + 2 * p.conv_w_cs),
                                 __ldg(wb + 3 * p.conv_w_cs));
          }
          float* dst_row = is_k ? &smem.k[0][c_local] : &smem.q[0][c_local];
          const half* qkv_col =
              p.qkv + static_cast<long long>(bos) * p.qkv_stride + qk_ch;
          const half r0 = (0 < Tc) ? __ldg(qkv_col + 0LL * p.qkv_stride)
                                   : __float2half(0.f);
          const half r1 = (1 < Tc) ? __ldg(qkv_col + 1LL * p.qkv_stride)
                                   : __float2half(0.f);
          const half r2 = (2 < Tc) ? __ldg(qkv_col + 2LL * p.qkv_stride)
                                   : __float2half(0.f);
          const half r3 = (3 < Tc) ? __ldg(qkv_col + 3LL * p.qkv_stride)
                                   : __float2half(0.f);
          const half r4 = (4 < Tc) ? __ldg(qkv_col + 4LL * p.qkv_stride)
                                   : __float2half(0.f);
          const half r5 = (5 < Tc) ? __ldg(qkv_col + 5LL * p.qkv_stride)
                                   : __float2half(0.f);
          const half r6 = (6 < Tc) ? __ldg(qkv_col + 6LL * p.qkv_stride)
                                   : __float2half(0.f);
          const half r7 = (7 < Tc) ? __ldg(qkv_col + 7LL * p.qkv_stride)
                                   : __float2half(0.f);
          qk_r01 = __halves2half2(r0, r1);
          qk_r23 = __halves2half2(r2, r3);
          qk_r45 = __halves2half2(r4, r5);
          qk_r67 = __halves2half2(r6, r7);
          const float a0 = conv4_dot_h2(c0, c1, c2, r0, w01, w23);
          const float a1 = conv4_dot_h2(c1, c2, r0, r1, w01, w23);
          const float a2 = conv4_dot_h2(c2, r0, r1, r2, w01, w23);
          const float a3 = conv4_dot_h2(r0, r1, r2, r3, w01, w23);
          if (0 < Tc) dst_row[0 * KD] = silu_h16_f(a0);
          if (1 < Tc) dst_row[1 * KD] = silu_h16_f(a1);
          if (2 < Tc) dst_row[2 * KD] = silu_h16_f(a2);
          if (3 < Tc) dst_row[3 * KD] = silu_h16_f(a3);
          if (Tc > 4) {
            const float a4 = conv4_dot_h2(r1, r2, r3, r4, w01, w23);
            const float a5 = conv4_dot_h2(r2, r3, r4, r5, w01, w23);
            const float a6 = conv4_dot_h2(r3, r4, r5, r6, w01, w23);
            const float a7 = conv4_dot_h2(r4, r5, r6, r7, w01, w23);
            if (4 < Tc) dst_row[4 * KD] = silu_h16_f(a4);
            if (5 < Tc) dst_row[5 * KD] = silu_h16_f(a5);
            if (6 < Tc) dst_row[6 * KD] = silu_h16_f(a6);
            if (7 < Tc) dst_row[7 * KD] = silu_h16_f(a7);
          }
        } else {
          for (int t = 0; t < Tc; ++t) {
            const float vf = __half2float(
                __ldg(p.qkv + static_cast<long long>(bos + t) * p.qkv_stride +
                      qk_ch));
            if (is_k)
              smem.k[t][c_local] = vf;
            else
              smem.q[t][c_local] = vf;
          }
        }
      } else {
        if (warp < Tc && lane < CTA_ROWS) {
          smem.v[warp][lane] = __half2float(
              __ldg(p.qkv + static_cast<long long>(bos + warp) * p.qkv_stride +
                    cta_vo + lane));
        }
        for (int t = 0; t < Tc; ++t) {
          const float vf = __half2float(__ldg(
              p.qkv + static_cast<long long>(bos + t) * p.qkv_stride + qk_ch));
          if (is_k)
            smem.k[t][c_local] = vf;
          else
            smem.q[t][c_local] = vf;
        }
      }
      __syncthreads();

      if constexpr (FusedConv) {
        if (conv_ok && tid == 0) {
          const unsigned total_h_ctas =
              gridDim.x * static_cast<unsigned>(gqa_ratio);
          const unsigned key_idx = static_cast<unsigned>(n * p.H + h);
          const unsigned prev = atomicAdd(&g_gdn_verify_conv_done[key_idx], 1u);
          is_last_conv = (prev == total_h_ctas - 1u);
          if (is_last_conv) g_gdn_verify_conv_done[key_idx] = 0u;
        }
      }

      if (warp < Tc) {
        if constexpr (FusedConv) {
          if (conv_ok && lane < CTA_ROWS) {
            const half2 vw01 =
                __halves2half2(smem.vw[0][lane], smem.vw[1][lane]);
            const half2 vw23 =
                __halves2half2(smem.vw[2][lane], smem.vw[3][lane]);
            smem.v[warp][lane] = silu_h16_f(conv4_dot_h2(
                smem.vseq[warp + 0][lane], smem.vseq[warp + 1][lane],
                smem.vseq[warp + 2][lane], smem.vseq[warp + 3][lane], vw01,
                vw23));
          }
        }
        const float4 q4 =
            *reinterpret_cast<const float4*>(&smem.q[warp][lane * 4]);
        const float4 k4 =
            *reinterpret_cast<const float4*>(&smem.k[warp][lane * 4]);
        float sq =
            fmaf(q4.x, q4.x, fmaf(q4.y, q4.y, fmaf(q4.z, q4.z, q4.w * q4.w)));
        float sk =
            fmaf(k4.x, k4.x, fmaf(k4.y, k4.y, fmaf(k4.z, k4.z, k4.w * k4.w)));
        float skq =
            fmaf(q4.x, k4.x, fmaf(q4.y, k4.y, fmaf(q4.z, k4.z, q4.w * k4.w)));
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
          sq += __shfl_xor_sync(0xffffffffu, sq, s);
          sk += __shfl_xor_sync(0xffffffffu, sk, s);
          skq += __shfl_xor_sync(0xffffffffu, skq, s);
        }
        const float rq = rsqrtf(sq + 1e-6f) * p.scale, rk = rsqrtf(sk + 1e-6f);
        if (lane == 0) smem.kq[warp] = skq * rq * rk;
        *reinterpret_cast<float4*>(&smem.q[warp][lane * 4]) =
            make_float4(q4.x * rq, q4.y * rq, q4.z * rq, q4.w * rq);
        *reinterpret_cast<float4*>(&smem.k[warp][lane * 4]) =
            make_float4(k4.x * rk, k4.y * rk, k4.z * rk, k4.w * rk);
      }
    }
    __syncthreads();

    const int ckt_n = p.ckt ? __ldg(p.ckt + n) : -1;
    const int cks_n = p.ckt ? __ldg(p.cks + n) : -1;

    // 2-step chunked 16-lane Replay recurrence (zero Gram barrier, 4-stage
    // SHFL)
    if (R0 > 0) {
      int t = 0;
#pragma unroll 1
      for (; t + 1 < R0; t += 2) {
        const float2 rgb0 = smem.rgb[t], rgb1 = smem.rgb[t + 1];
        const float g0 = rgb0.x, b0 = rgb0.y, g1 = rgb1.x, b1 = rgb1.y;
        const float g01 = g0 * g1;
        const float4 k0a =
            *reinterpret_cast<const float4*>(&smem.rk[t][l16 * 4]);
        const float4 k0b =
            *reinterpret_cast<const float4*>(&smem.rk[t][64 + l16 * 4]);
        const float4 k1a =
            *reinterpret_cast<const float4*>(&smem.rk[t + 1][l16 * 4]);
        const float4 k1b =
            *reinterpret_cast<const float4*>(&smem.rk[t + 1][64 + l16 * 4]);
        float d0 = fmaf(st0.x, k0a.x,
                        fmaf(st0.y, k0a.y, fmaf(st0.z, k0a.z, st0.w * k0a.w))) +
                   fmaf(st1.x, k0b.x,
                        fmaf(st1.y, k0b.y, fmaf(st1.z, k0b.z, st1.w * k0b.w)));
        float d1 = fmaf(st0.x, k1a.x,
                        fmaf(st0.y, k1a.y, fmaf(st0.z, k1a.z, st0.w * k1a.w))) +
                   fmaf(st1.x, k1b.x,
                        fmaf(st1.y, k1b.y, fmaf(st1.z, k1b.z, st1.w * k1b.w)));
        float c10 =
            fmaf(k1a.x, k0a.x,
                 fmaf(k1a.y, k0a.y, fmaf(k1a.z, k0a.z, k1a.w * k0a.w))) +
            fmaf(k1b.x, k0b.x,
                 fmaf(k1b.y, k0b.y, fmaf(k1b.z, k0b.z, k1b.w * k0b.w)));
#pragma unroll
        for (int s = 8; s > 0; s >>= 1) {
          d0 += __shfl_xor_sync(0xffffffffu, d0, s);
          d1 += __shfl_xor_sync(0xffffffffu, d1, s);
          c10 += __shfl_xor_sync(0xffffffffu, c10, s);
        }
        const int r = warp * 2 + hw;
        const float u0 = (smem.rv[t][r] - g0 * d0) * b0;
        const float u1 =
            (smem.rv[t + 1][r] - fmaf(g1 * c10, u0, g01 * d1)) * b1;
        const float w0 = g1 * u0;
        st0.x = fmaf(u1, k1a.x, fmaf(w0, k0a.x, g01 * st0.x));
        st0.y = fmaf(u1, k1a.y, fmaf(w0, k0a.y, g01 * st0.y));
        st0.z = fmaf(u1, k1a.z, fmaf(w0, k0a.z, g01 * st0.z));
        st0.w = fmaf(u1, k1a.w, fmaf(w0, k0a.w, g01 * st0.w));
        st1.x = fmaf(u1, k1b.x, fmaf(w0, k0b.x, g01 * st1.x));
        st1.y = fmaf(u1, k1b.y, fmaf(w0, k0b.y, g01 * st1.y));
        st1.z = fmaf(u1, k1b.z, fmaf(w0, k0b.z, g01 * st1.z));
        st1.w = fmaf(u1, k1b.w, fmaf(w0, k0b.w, g01 * st1.w));
      }
      if (t < R0) {
        const float2 rgb = smem.rgb[t];
        const float4 ka =
            *reinterpret_cast<const float4*>(&smem.rk[t][l16 * 4]);
        const float4 kb =
            *reinterpret_cast<const float4*>(&smem.rk[t][64 + l16 * 4]);
        float d = fmaf(st0.x, ka.x,
                       fmaf(st0.y, ka.y, fmaf(st0.z, ka.z, st0.w * ka.w))) +
                  fmaf(st1.x, kb.x,
                       fmaf(st1.y, kb.y, fmaf(st1.z, kb.z, st1.w * kb.w)));
#pragma unroll
        for (int s = 8; s > 0; s >>= 1) d += __shfl_xor_sync(0xffffffffu, d, s);
        const float u = (smem.rv[t][warp * 2 + hw] - rgb.x * d) * rgb.y;
        st0.x = fmaf(u, ka.x, rgb.x * st0.x);
        st0.y = fmaf(u, ka.y, rgb.x * st0.y);
        st0.z = fmaf(u, ka.z, rgb.x * st0.z);
        st0.w = fmaf(u, ka.w, rgb.x * st0.w);
        st1.x = fmaf(u, kb.x, rgb.x * st1.x);
        st1.y = fmaf(u, kb.y, rgb.x * st1.y);
        st1.z = fmaf(u, kb.z, rgb.x * st1.z);
        st1.w = fmaf(u, kb.w, rgb.x * st1.w);
      }
      const int rcs = (ckt_n < 0 && p.ckt) ? cks_n : -1;
      stcs_f4(
          reinterpret_cast<float4*>(p.state + slot0 * p.s_state + st_row_off) +
              l16,
          st0);
      stcs_f4(
          reinterpret_cast<float4*>(p.state + slot0 * p.s_state + st_row_off) +
              16 + l16,
          st1);
      if (rcs >= 0) {
        stcs_f4(
            reinterpret_cast<float4*>(p.state + rcs * p.s_state + st_row_off) +
                l16,
            st0);
        stcs_f4(
            reinterpret_cast<float4*>(p.state + rcs * p.s_state + st_row_off) +
                16 + l16,
            st1);
      }
    }

    // 2-step chunked 16-lane Verify recurrence with direct stcg_half2 output
    auto emit_o_h2 = [&](int t_idx, float v0, float v1) {
      half* o_ptr = p.o + ((long long)(bos + t_idx) * p.HV + hv) * KD + row0;
      const half2 h2 = __floats2half2_rn(v0, v1);
      if constexpr (FusedNorm)
        stcg_half2(o_ptr, h2);
      else
        *reinterpret_cast<half2*>(o_ptr) = h2;
    };

    int tv = 0;
#pragma unroll 1
    for (; tv + 1 < Tc; tv += 2) {
      if (cks_n >= 0 && ckt_n == tv) break;
      const float2 gb0 = smem.gb[tv], gb1 = smem.gb[tv + 1];
      const float g0 = gb0.x, b0 = gb0.y, g1 = gb1.x, b1 = gb1.y;
      const float g01 = g0 * g1;
      const float kq0 = smem.kq[tv], kq1 = smem.kq[tv + 1];
      const bool ck1 = (ckt_n == tv + 1) && (cks_n >= 0);
      const bool need_hs = (tv + 2 < Tc) || ck1;
      const float4 k0a = *reinterpret_cast<const float4*>(&smem.k[tv][l16 * 4]);
      const float4 k0b =
          *reinterpret_cast<const float4*>(&smem.k[tv][64 + l16 * 4]);
      float d0 = fmaf(st0.x, k0a.x,
                      fmaf(st0.y, k0a.y, fmaf(st0.z, k0a.z, st0.w * k0a.w))) +
                 fmaf(st1.x, k0b.x,
                      fmaf(st1.y, k0b.y, fmaf(st1.z, k0b.z, st1.w * k0b.w)));
      float oq0, oq1, m10;
      {
        const float4 q0a =
            *reinterpret_cast<const float4*>(&smem.q[tv][l16 * 4]);
        const float4 q0b =
            *reinterpret_cast<const float4*>(&smem.q[tv][64 + l16 * 4]);
        oq0 = fmaf(st0.x, q0a.x,
                   fmaf(st0.y, q0a.y, fmaf(st0.z, q0a.z, st0.w * q0a.w))) +
              fmaf(st1.x, q0b.x,
                   fmaf(st1.y, q0b.y, fmaf(st1.z, q0b.z, st1.w * q0b.w)));
      }
      {
        const float4 q1a =
            *reinterpret_cast<const float4*>(&smem.q[tv + 1][l16 * 4]);
        const float4 q1b =
            *reinterpret_cast<const float4*>(&smem.q[tv + 1][64 + l16 * 4]);
        oq1 = fmaf(st0.x, q1a.x,
                   fmaf(st0.y, q1a.y, fmaf(st0.z, q1a.z, st0.w * q1a.w))) +
              fmaf(st1.x, q1b.x,
                   fmaf(st1.y, q1b.y, fmaf(st1.z, q1b.z, st1.w * q1b.w)));
        m10 = fmaf(q1a.x, k0a.x,
                   fmaf(q1a.y, k0a.y, fmaf(q1a.z, k0a.z, q1a.w * k0a.w))) +
              fmaf(q1b.x, k0b.x,
                   fmaf(q1b.y, k0b.y, fmaf(q1b.z, k0b.z, q1b.w * k0b.w)));
      }
      const float4 k1a =
          *reinterpret_cast<const float4*>(&smem.k[tv + 1][l16 * 4]);
      const float4 k1b =
          *reinterpret_cast<const float4*>(&smem.k[tv + 1][64 + l16 * 4]);
      float d1 = fmaf(st0.x, k1a.x,
                      fmaf(st0.y, k1a.y, fmaf(st0.z, k1a.z, st0.w * k1a.w))) +
                 fmaf(st1.x, k1b.x,
                      fmaf(st1.y, k1b.y, fmaf(st1.z, k1b.z, st1.w * k1b.w)));
      float c10 = fmaf(k1a.x, k0a.x,
                       fmaf(k1a.y, k0a.y, fmaf(k1a.z, k0a.z, k1a.w * k0a.w))) +
                  fmaf(k1b.x, k0b.x,
                       fmaf(k1b.y, k0b.y, fmaf(k1b.z, k0b.z, k1b.w * k0b.w)));
#pragma unroll
      for (int s = 8; s > 0; s >>= 1) {
        d0 += __shfl_xor_sync(0xffffffffu, d0, s);
        d1 += __shfl_xor_sync(0xffffffffu, d1, s);
        oq0 += __shfl_xor_sync(0xffffffffu, oq0, s);
        oq1 += __shfl_xor_sync(0xffffffffu, oq1, s);
        c10 += __shfl_xor_sync(0xffffffffu, c10, s);
        m10 += __shfl_xor_sync(0xffffffffu, m10, s);
      }
      const int r = warp * 2 + hw;
      const float u0 = (smem.v[tv][r] - g0 * d0) * b0;
      const float o0 = fmaf(u0, kq0, g0 * oq0);
      const float u1 = (smem.v[tv + 1][r] - fmaf(g1 * c10, u0, g01 * d1)) * b1;
      const float o1 = fmaf(u1, kq1, fmaf(g1 * m10, u0, g01 * oq1));
      const float o0_hi = __shfl_xor_sync(0xffffffffu, o0, 16);
      const float o1_hi = __shfl_xor_sync(0xffffffffu, o1, 16);
      if (lane == 0) {
        emit_o_h2(tv, o0, o0_hi);
        emit_o_h2(tv + 1, o1, o1_hi);
      }
      if (need_hs) {
        const float w0 = g1 * u0;
        st0.x = fmaf(u1, k1a.x, fmaf(w0, k0a.x, g01 * st0.x));
        st0.y = fmaf(u1, k1a.y, fmaf(w0, k0a.y, g01 * st0.y));
        st0.z = fmaf(u1, k1a.z, fmaf(w0, k0a.z, g01 * st0.z));
        st0.w = fmaf(u1, k1a.w, fmaf(w0, k0a.w, g01 * st0.w));
        st1.x = fmaf(u1, k1b.x, fmaf(w0, k0b.x, g01 * st1.x));
        st1.y = fmaf(u1, k1b.y, fmaf(w0, k0b.y, g01 * st1.y));
        st1.z = fmaf(u1, k1b.z, fmaf(w0, k0b.z, g01 * st1.z));
        st1.w = fmaf(u1, k1b.w, fmaf(w0, k0b.w, g01 * st1.w));
        if (ck1) {
          stcs_f4(reinterpret_cast<float4*>(p.state + cks_n * p.s_state +
                                            st_row_off) +
                      l16,
                  st0);
          stcs_f4(reinterpret_cast<float4*>(p.state + cks_n * p.s_state +
                                            st_row_off) +
                      16 + l16,
                  st1);
        }
      }
    }
    for (; tv < Tc; ++tv) {
      const float2 gb = smem.gb[tv];
      const float kq = smem.kq[tv];
      const bool ck = (ckt_n == tv) && (cks_n >= 0);
      const bool need_hs = (tv + 1 < Tc) || ck;
      const float4 qa = *reinterpret_cast<const float4*>(&smem.q[tv][l16 * 4]);
      const float4 qb =
          *reinterpret_cast<const float4*>(&smem.q[tv][64 + l16 * 4]);
      const float4 ka = *reinterpret_cast<const float4*>(&smem.k[tv][l16 * 4]);
      const float4 kb =
          *reinterpret_cast<const float4*>(&smem.k[tv][64 + l16 * 4]);
      float d =
          fmaf(st0.x, ka.x,
               fmaf(st0.y, ka.y, fmaf(st0.z, ka.z, st0.w * ka.w))) +
          fmaf(st1.x, kb.x, fmaf(st1.y, kb.y, fmaf(st1.z, kb.z, st1.w * kb.w)));
      float oq =
          fmaf(st0.x, qa.x,
               fmaf(st0.y, qa.y, fmaf(st0.z, qa.z, st0.w * qa.w))) +
          fmaf(st1.x, qb.x, fmaf(st1.y, qb.y, fmaf(st1.z, qb.z, st1.w * qb.w)));
#pragma unroll
      for (int s = 8; s > 0; s >>= 1) {
        d += __shfl_xor_sync(0xffffffffu, d, s);
        oq += __shfl_xor_sync(0xffffffffu, oq, s);
      }
      const float u = (smem.v[tv][warp * 2 + hw] - gb.x * d) * gb.y;
      const float ov = fmaf(u, kq, gb.x * oq);
      const float ov_hi = __shfl_xor_sync(0xffffffffu, ov, 16);
      if (lane == 0) emit_o_h2(tv, ov, ov_hi);
      if (need_hs) {
        st0.x = fmaf(u, ka.x, gb.x * st0.x);
        st0.y = fmaf(u, ka.y, gb.x * st0.y);
        st0.z = fmaf(u, ka.z, gb.x * st0.z);
        st0.w = fmaf(u, ka.w, gb.x * st0.w);
        st1.x = fmaf(u, kb.x, gb.x * st1.x);
        st1.y = fmaf(u, kb.y, gb.x * st1.y);
        st1.z = fmaf(u, kb.z, gb.x * st1.z);
        st1.w = fmaf(u, kb.w, gb.x * st1.w);
        if (ck) {
          stcs_f4(reinterpret_cast<float4*>(p.state + cks_n * p.s_state +
                                            st_row_off) +
                      l16,
                  st0);
          stcs_f4(reinterpret_cast<float4*>(p.state + cks_n * p.s_state +
                                            st_row_off) +
                      16 + l16,
                  st1);
        }
      }
    }

    if constexpr (FusedNorm) {
      if (Tc > 0) {
        __syncthreads();
        __shared__ bool is_last;
        if (tid == 0) {
          const unsigned prev =
              atomic_add_acq_rel_gpu(&g_gdn_verify_norm_done[blockIdx.y], 1u);
          is_last = (prev == gridDim.x - 1u);
          if (is_last) g_gdn_verify_norm_done[blockIdx.y] = 0u;
        }
        __syncthreads();
        if (is_last) {
          gdn_verify_run_fused_norm(p, bos, Tc, hv, warp, lane, WARPS);
        }
      }
    }

    // Deferred non-critical global stores (overlapped with FusedNorm on 7/8
    // CTAs).
    if (Tc > 0) {
      if (tid < Tc * 4) {
        const int vt = tid >> 2, vc4 = (tid & 3) * 4;
        stcs_f4(
            reinterpret_cast<float4*>(cur + REPLAY_TMAX * p.H * KD +
                                      (vt * p.HV + hv) * KD + cta_row0 + vc4),
            *reinterpret_cast<const float4*>(&smem.v[vt][vc4]));
      }
      if (blockIdx.x == 0 && warp < Tc) {
        if (is_h_owner) {
          stcs_f4(reinterpret_cast<float4*>(cur + (warp * p.H + h) * KD) + lane,
                  *reinterpret_cast<const float4*>(&smem.k[warp][lane * 4]));
        }
        if (lane == 0) {
          stcs_f2(
              reinterpret_cast<float2*>(cur + REPLAY_TMAX * (p.H + p.HV) * KD) +
                  warp * p.HV + hv,
              smem.gb[warp]);
        }
      }
      if constexpr (FusedConv) {
        if (conv_ok) {
          if (warp < Tc && lane < CTA_ROWS) {
            half* vst = p.conv_state +
                        static_cast<long long>(slot0) * p.conv_st_seq_s +
                        static_cast<long long>(cta_vo + lane) * p.conv_st_dim_s;
            vst[(2 + warp) * p.conv_st_tok_s] = smem.vseq[warp + 3][lane];
            if (warp == 0) {
              vst[0 * p.conv_st_tok_s] = smem.vseq[1][lane];
              vst[1 * p.conv_st_tok_s] = smem.vseq[2][lane];
            }
          }
          if (is_last_conv) {
            auto st_qk = [&](int p2, half2 r2) {
              const int t0 = p2 * 2;
              if (p.conv_st_tok_s == 1 &&
                  ((reinterpret_cast<uintptr_t>(qk_st_base) & 3u) == 0)) {
                if (t0 + 1 < Tc)
                  *reinterpret_cast<half2*>(qk_st_base + 2 + t0) = r2;
                else if (t0 < Tc)
                  qk_st_base[2 + t0] = __low2half(r2);
              } else {
                if (t0 < Tc)
                  qk_st_base[(2 + t0) * p.conv_st_tok_s] = __low2half(r2);
                if (t0 + 1 < Tc)
                  qk_st_base[(3 + t0) * p.conv_st_tok_s] = __high2half(r2);
              }
            };
            if (p.conv_st_tok_s == 1 &&
                ((reinterpret_cast<uintptr_t>(qk_st_base) & 3u) == 0)) {
              *reinterpret_cast<half2*>(qk_st_base + 0) = qk_col12;
            } else {
              qk_st_base[0 * p.conv_st_tok_s] = __low2half(qk_col12);
              qk_st_base[1 * p.conv_st_tok_s] = __high2half(qk_col12);
            }
            st_qk(0, qk_r01);
            st_qk(1, qk_r23);
            st_qk(2, qk_r45);
            st_qk(3, qk_r67);
          }
        }
      }
    }
    if (!p.rmap) round_done(p);
    return;
  } else {
    constexpr bool USE_4STEP =
        REPLAY && FusedNorm && (WARPS == 8) && (ROWS <= 2);
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int n = blockIdx.y / p.HV, hv = blockIdx.y % p.HV,
              h = hv / (p.HV / p.H);
    const int bos = __ldg(p.cu + n), T = __ldg(p.cu + n + 1) - bos;
    // Replay mode commits the previous round even without current tokens.
    const int R0 = REPLAY ? min(__ldg(p.rn + n), REPLAY_TMAX) : 0;
    if (T <= 0 && R0 <= 0) {
      if (REPLAY && !p.rmap) round_done(p);
      return;
    }
    const int acc_idx = REPLAY ? 0 : (p.nacc ? __ldg(p.nacc + n) - 1 : 0);
    const int slot0 = (acc_idx >= 0 && acc_idx < p.s_idx)
                          ? __ldg(p.idx + n * p.s_idx + acc_idx)
                          : -1;
    if (slot0 < 0 || slot0 >= p.num_slots) {
      if constexpr (FusedNorm) {
        const int cta_row0_pad = blockIdx.x * CTA_ROWS;
        const int row0_pad = cta_row0_pad + warp * ROWS;
        const int Tc_pad = min(T, TT);
        if (lane < ROWS) {
          const half zero_h = __float2half(0.0f);
          for (int t = 0; t < Tc_pad; ++t) {
            p.o[((long long)(bos + t) * p.HV + hv) * KD + row0_pad + lane] =
                zero_h;
          }
        }
      }
      if (REPLAY && !p.rmap) round_done(p);
      return;
    }

    const int rmap_n = (REPLAY && p.rmap) ? __ldg(p.rmap + n) : 0;
    const int rs = (REPLAY && p.rmap) ? (rmap_n >> 1) : n;
    if constexpr (REPLAY) {
      if (rs < 0 || rs >= p.nmax) {
        if (!p.rmap) round_done(p);
        return;
      }
    }

    const int cta_row0 = blockIdx.x * CTA_ROWS;
    const int row0 = cta_row0 + warp * ROWS;
    const int qo = h * KD + lane * 4, ko = p.H * KD + h * KD + lane * 4,
              cta_vo = 2 * p.H * KD + hv * KD + cta_row0;

    // Issue streaming state loads immediately so HBM latency overlaps with
    // parallel Q/K/V/gate/Gram precompute without evicting hot L2 inputs.
    float4 st[ROWS];
#pragma unroll
    for (int j = 0; j < ROWS; ++j) {
      st[j] = __ldcs(reinterpret_cast<const float4*>(
                         p.state + slot0 * p.s_state +
                         ((long long)hv * KD + row0 + j) * KD) +
                     lane);
    }

    const int Tc = min(T, TT);
    // Warm L2 with z and norm_w during prologue so the epilogue norm avoids
    // cold HBM fetch stalls on the serial tail CTA.
    if constexpr (FusedNorm) {
      if (blockIdx.x == 0 && Tc > 0) {
        for (int t = warp; t < Tc; t += WARPS) {
          if ((lane & 3) == 0) {
            const long long z_off = (long long)(bos + t) * p.z_row_stride +
                                    (long long)hv * KD + lane * 4;
            prefetch_l2(p.z + z_off);
          }
        }
        if (blockIdx.y == 0 && warp == 0 && (lane & 3) == 0) {
          prefetch_l2(reinterpret_cast<const char*>(p.norm_w) +
                      lane * (p.norm_w_f32 ? 16 : 8));
        }
      }
    }

    __shared__ GdnVerifySmem<TT, CTA_ROWS, REPLAY, FusedConv> smem;
    __shared__ bool is_last_conv;

    const unsigned side =
        !REPLAY ? 0u : (p.rmap ? (unsigned)(rmap_n & 1) : (__ldcg(p.ctr) & 1u));
    const long long SEQ = seq_floats(p.H, p.HV);
    float* cur =
        REPLAY ? p.rbuf + ((long long)side * p.nmax + rs) * SEQ : nullptr;
    const float* prv =
        REPLAY ? p.rbuf + ((long long)(side ^ 1u) * p.nmax + rs) * SEQ
               : nullptr;

    if constexpr (REPLAY) {
      for (int t = warp; t < R0; t += WARPS) {
        const float4 rk4 = __ldg(
            reinterpret_cast<const float4*>(prv + (t * p.H + h) * KD) + lane);
        *reinterpret_cast<float4*>(&smem.rk[t][lane * 4]) = rk4;
        if (lane < CTA_ROWS) {
          smem.rv[t][lane] = __ldg(prv + REPLAY_TMAX * p.H * KD +
                                   (t * p.HV + hv) * KD + cta_row0 + lane);
        }
        if (lane == 0) {
          smem.rgb[t] = __ldg(reinterpret_cast<const float2*>(
                                  prv + REPLAY_TMAX * (p.H + p.HV) * KD) +
                              t * p.HV + hv);
        }
      }
    }

    half* qk_st_base = nullptr;
    half2 qk_col12 = __halves2half2(__float2half(0.0f), __float2half(0.0f));
    half2 qk_raw2[FusedConv ? ((TT + 1) / 2) : 1];
    bool conv_ok = false;

    if (Tc > 0) {
      if constexpr (FusedConv) {
        static_assert(WARPS == 8,
                      "FusedConv requires WARPS == 8 (256 threads)");
        const int acc_off = __ldg(p.conv_acc + n) - 1;
        conv_ok = (acc_off >= 0 && (acc_off + 2) < p.conv_state_len &&
                   (2 + Tc) <= p.conv_state_len);
        const bool w_vec4 = (p.conv_w_cs == 1) && ((p.conv_w_rs & 3) == 0) &&
                            ((reinterpret_cast<uintptr_t>(p.conv_w) & 7u) == 0);
        // Phase 1 (READ-ONLY on conv_state):
        // 1a. Preload all Tc Q/K raw inputs + conv_state + conv_w in parallel
        //     (maximizes memory-level parallelism while st[ROWS] loads).
        const bool is_k = tid >= KD;
        const int c_local = tid & (KD - 1);
        const int qk_ch = (is_k ? p.H * KD : 0) + h * KD + c_local;
        // 1b. Parallel V staging: warps 0..3 (or all 256 threads if
        // CTA_ROWS=32)
        //     preload all Tc * CTA_ROWS V raw values; a disjoint warp preloads
        //     V conv_state[acc_off+0..2] and V conv_w[0..3] into smem.
        const int v_total = Tc * CTA_ROWS;
        const int v_t = tid / CTA_ROWS;
        const int v_c = tid - v_t * CTA_ROWS;
        if (tid < v_total) {
          const half vxt =
              __ldg(p.qkv + static_cast<long long>(bos + v_t) * p.qkv_stride +
                    cta_vo + v_c);
          if (conv_ok) {
            smem.vseq[3 + v_t][v_c] = vxt;
          } else {
            const float vf = __half2float(vxt);
            smem.v[v_t][v_c] = vf;
            if constexpr (REPLAY) {
              __stcg(cur + REPLAY_TMAX * p.H * KD + (v_t * p.HV + hv) * KD +
                         cta_row0 + v_c,
                     vf);
            }
          }
        }
        const int v_meta_base = (CTA_ROWS <= 16) ? 128 : 0;
        const int v_mc = tid - v_meta_base;
        if (conv_ok && v_mc >= 0 && v_mc < CTA_ROWS) {
          const int v_ch = cta_vo + v_mc;
          const half* vst_r = p.conv_state +
                              static_cast<long long>(slot0) * p.conv_st_seq_s +
                              static_cast<long long>(v_ch) * p.conv_st_dim_s;
          smem.vseq[0][v_mc] = vst_r[(acc_off + 0) * p.conv_st_tok_s];
          smem.vseq[1][v_mc] = vst_r[(acc_off + 1) * p.conv_st_tok_s];
          smem.vseq[2][v_mc] = vst_r[(acc_off + 2) * p.conv_st_tok_s];
          const half* vwb =
              p.conv_w + static_cast<long long>(v_ch) * p.conv_w_rs;
          if (w_vec4) {
            const uint2 vw4 = __ldg(reinterpret_cast<const uint2*>(vwb));
            const half* vwh = reinterpret_cast<const half*>(&vw4);
            smem.vw[0][v_mc] = vwh[0];
            smem.vw[1][v_mc] = vwh[1];
            smem.vw[2][v_mc] = vwh[2];
            smem.vw[3][v_mc] = vwh[3];
          } else {
            smem.vw[0][v_mc] = __ldg(vwb + 0 * p.conv_w_cs);
            smem.vw[1][v_mc] = __ldg(vwb + 1 * p.conv_w_cs);
            smem.vw[2][v_mc] = __ldg(vwb + 2 * p.conv_w_cs);
            smem.vw[3][v_mc] = __ldg(vwb + 3 * p.conv_w_cs);
          }
        }
        if (conv_ok) {
          qk_st_base = p.conv_state +
                       static_cast<long long>(slot0) * p.conv_st_seq_s +
                       static_cast<long long>(qk_ch) * p.conv_st_dim_s;
          half c0 = qk_st_base[(acc_off + 0) * p.conv_st_tok_s];
          half c1 = qk_st_base[(acc_off + 1) * p.conv_st_tok_s];
          half c2 = qk_st_base[(acc_off + 2) * p.conv_st_tok_s];
          qk_col12 = __halves2half2(c1, c2);
          const half* wb =
              p.conv_w + static_cast<long long>(qk_ch) * p.conv_w_rs;
          half2 w01, w23;
          if (w_vec4) {
            const uint2 w4 = __ldg(reinterpret_cast<const uint2*>(wb));
            w01 = *reinterpret_cast<const half2*>(&w4.x);
            w23 = *reinterpret_cast<const half2*>(&w4.y);
          } else {
            w01 = __halves2half2(__ldg(wb + 0 * p.conv_w_cs),
                                 __ldg(wb + 1 * p.conv_w_cs));
            w23 = __halves2half2(__ldg(wb + 2 * p.conv_w_cs),
                                 __ldg(wb + 3 * p.conv_w_cs));
          }
          float* dst_row = is_k ? &smem.k[0][c_local] : &smem.q[0][c_local];
          bool done_fast8 = false;
          if constexpr (TT == 8) {
            if (Tc == 8) {
              done_fast8 = true;
              const half* qkv_col =
                  p.qkv + static_cast<long long>(bos) * p.qkv_stride + qk_ch;
              const half r0 = __ldg(qkv_col + 0LL * p.qkv_stride);
              const half r1 = __ldg(qkv_col + 1LL * p.qkv_stride);
              const half r2 = __ldg(qkv_col + 2LL * p.qkv_stride);
              const half r3 = __ldg(qkv_col + 3LL * p.qkv_stride);
              const half r4 = __ldg(qkv_col + 4LL * p.qkv_stride);
              const half r5 = __ldg(qkv_col + 5LL * p.qkv_stride);
              const half r6 = __ldg(qkv_col + 6LL * p.qkv_stride);
              const half r7 = __ldg(qkv_col + 7LL * p.qkv_stride);
              qk_raw2[0] = __halves2half2(r0, r1);
              qk_raw2[1] = __halves2half2(r2, r3);
              qk_raw2[2] = __halves2half2(r4, r5);
              qk_raw2[3] = __halves2half2(r6, r7);
              // 4-wide ILP batches overlap HMUL2, MUFU.EX2, MUFU.RCP, and STS.
              const float a0 = conv4_dot_h2(c0, c1, c2, r0, w01, w23);
              const float a1 = conv4_dot_h2(c1, c2, r0, r1, w01, w23);
              const float a2 = conv4_dot_h2(c2, r0, r1, r2, w01, w23);
              const float a3 = conv4_dot_h2(r0, r1, r2, r3, w01, w23);
              const float e0 = __fadd_rn(1.0f, __expf(-a0));
              const float e1 = __fadd_rn(1.0f, __expf(-a1));
              const float e2 = __fadd_rn(1.0f, __expf(-a2));
              const float e3 = __fadd_rn(1.0f, __expf(-a3));
              dst_row[0 * KD] =
                  __half2float(__float2half_rn(__fdividef(a0, e0)));
              dst_row[1 * KD] =
                  __half2float(__float2half_rn(__fdividef(a1, e1)));
              dst_row[2 * KD] =
                  __half2float(__float2half_rn(__fdividef(a2, e2)));
              dst_row[3 * KD] =
                  __half2float(__float2half_rn(__fdividef(a3, e3)));

              const float a4 = conv4_dot_h2(r1, r2, r3, r4, w01, w23);
              const float a5 = conv4_dot_h2(r2, r3, r4, r5, w01, w23);
              const float a6 = conv4_dot_h2(r3, r4, r5, r6, w01, w23);
              const float a7 = conv4_dot_h2(r4, r5, r6, r7, w01, w23);
              const float e4 = __fadd_rn(1.0f, __expf(-a4));
              const float e5 = __fadd_rn(1.0f, __expf(-a5));
              const float e6 = __fadd_rn(1.0f, __expf(-a6));
              const float e7 = __fadd_rn(1.0f, __expf(-a7));
              dst_row[4 * KD] =
                  __half2float(__float2half_rn(__fdividef(a4, e4)));
              dst_row[5 * KD] =
                  __half2float(__float2half_rn(__fdividef(a5, e5)));
              dst_row[6 * KD] =
                  __half2float(__float2half_rn(__fdividef(a6, e6)));
              dst_row[7 * KD] =
                  __half2float(__float2half_rn(__fdividef(a7, e7)));
            }
          }
          if (!done_fast8) {
#pragma unroll
            for (int p2 = 0; p2 < (TT + 1) / 2; ++p2) {
              const int t0 = p2 * 2, t1 = p2 * 2 + 1;
              const half r0 =
                  (t0 < Tc)
                      ? __ldg(p.qkv +
                              static_cast<long long>(bos + t0) * p.qkv_stride +
                              qk_ch)
                      : __float2half(0.0f);
              const half r1 =
                  (t1 < Tc)
                      ? __ldg(p.qkv +
                              static_cast<long long>(bos + t1) * p.qkv_stride +
                              qk_ch)
                      : __float2half(0.0f);
              qk_raw2[p2] = __halves2half2(r0, r1);
              if (t0 < Tc) {
                dst_row[t0 * KD] =
                    silu_h16_f(conv4_dot_h2(c0, c1, c2, r0, w01, w23));
                c0 = c1;
                c1 = c2;
                c2 = r0;
              }
              if (t1 < Tc) {
                dst_row[t1 * KD] =
                    silu_h16_f(conv4_dot_h2(c0, c1, c2, r1, w01, w23));
                c0 = c1;
                c1 = c2;
                c2 = r1;
              }
            }
          }
        } else {
          for (int t = 0; t < Tc; ++t) {
            const float vf = __half2float(
                __ldg(p.qkv + static_cast<long long>(bos + t) * p.qkv_stride +
                      qk_ch));
            if (is_k)
              smem.k[t][c_local] = vf;
            else
              smem.q[t][c_local] = vf;
          }
        }
        // Sync 1: all conv_state reads (Q/K and V) and smem staging complete.
        __syncthreads();

        // Phase 2:
        // 2a. Relaxed atomic arrival for Q/K conv_state commit (all conv_state
        //     reads were already consumed before Sync 1; commit is deferred to
        //     kernel exit so it overlaps with FusedNorm on another SM).
        if (conv_ok && tid == 0) {
          const unsigned total_h_ctas =
              gridDim.x * static_cast<unsigned>(p.HV / p.H);
          const unsigned key_idx = static_cast<unsigned>(n * p.H + h);
          const unsigned prev = atomicAdd(&g_gdn_verify_conv_done[key_idx], 1u);
          is_last_conv = (prev == total_h_ctas - 1u);
          if (is_last_conv) g_gdn_verify_conv_done[key_idx] = 0u;
        }
        // 2b. Single-step parallel V conv1d + SiLU + V conv_state update.
        if (conv_ok) {
          if (tid < v_total) {
            const half2 vw01 = __halves2half2(smem.vw[0][v_c], smem.vw[1][v_c]);
            const half2 vw23 = __halves2half2(smem.vw[2][v_c], smem.vw[3][v_c]);
            const float vf = silu_h16_f(conv4_dot_h2(
                smem.vseq[v_t + 0][v_c], smem.vseq[v_t + 1][v_c],
                smem.vseq[v_t + 2][v_c], smem.vseq[v_t + 3][v_c], vw01, vw23));
            smem.v[v_t][v_c] = vf;
            if constexpr (REPLAY) {
              __stcg(cur + REPLAY_TMAX * p.H * KD + (v_t * p.HV + hv) * KD +
                         cta_row0 + v_c,
                     vf);
            }
            half* vst = p.conv_state +
                        static_cast<long long>(slot0) * p.conv_st_seq_s +
                        static_cast<long long>(cta_vo + v_c) * p.conv_st_dim_s;
            vst[(2 + v_t) * p.conv_st_tok_s] = smem.vseq[v_t + 3][v_c];
          }
          if (v_mc >= 0 && v_mc < CTA_ROWS) {
            half* vst = p.conv_state +
                        static_cast<long long>(slot0) * p.conv_st_seq_s +
                        static_cast<long long>(cta_vo + v_mc) * p.conv_st_dim_s;
            vst[0 * p.conv_st_tok_s] = smem.vseq[1][v_mc];
            vst[1 * p.conv_st_tok_s] = smem.vseq[2][v_mc];
          }
        }
        // 2c. L2-normalize smem.q/k and compute gating scalars across warps.
        float negA = 0.0f, dtb = 0.0f;
        if (lane == 0) {
          negA = -expf(tof(__ldg(A_log + hv)));
          dtb = tof(__ldg(dt_bias + hv));
        }
        for (int t = warp; t < Tc; t += WARPS) {
          half a_raw, b_raw;
          if (lane == 0) {
            a_raw = __ldg(p.a + (bos + t) * p.lda + hv);
            b_raw = __ldg(p.b + (bos + t) * p.ldb + hv);
          }
          const float4 q4 =
              *reinterpret_cast<const float4*>(&smem.q[t][lane * 4]);
          const float4 k4 =
              *reinterpret_cast<const float4*>(&smem.k[t][lane * 4]);
          float q[4] = {q4.x, q4.y, q4.z, q4.w};
          float k[4] = {k4.x, k4.y, k4.z, k4.w};
          float sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
          float sk = k[0] * k[0] + k[1] * k[1] + k[2] * k[2] + k[3] * k[3];
          float skq = q[0] * k[0] + q[1] * k[1] + q[2] * k[2] + q[3] * k[3];
#pragma unroll
          for (int s = 16; s > 0; s >>= 1) {
            sq += __shfl_xor_sync(0xffffffff, sq, s);
            sk += __shfl_xor_sync(0xffffffff, sk, s);
            skq += __shfl_xor_sync(0xffffffff, skq, s);
          }
          const float rq = rsqrtf(sq + 1e-6f) * p.scale,
                      rk = rsqrtf(sk + 1e-6f);
          if (lane == 0) smem.kq[t] = skq * rq * rk;
#pragma unroll
          for (int e = 0; e < 4; ++e) q[e] *= rq, k[e] *= rk;
          *reinterpret_cast<float4*>(&smem.q[t][lane * 4]) =
              make_float4(q[0], q[1], q[2], q[3]);
          *reinterpret_cast<float4*>(&smem.k[t][lane * 4]) =
              make_float4(k[0], k[1], k[2], k[3]);
          if (lane == 0) {
            const float ar = __half2float(a_raw);
            const float br = __half2float(b_raw);
            const float x = ar + dtb;
            const float sp = x <= 20.f ? logf(1.f + expf(x)) : x;
            const float decay = expf(negA * sp);
            const float beta = 1.f / (1.f + expf(-br));
            smem.gb[t] = make_float2(decay, beta);
            if constexpr (REPLAY) {
              if (blockIdx.x == 0) {
                __stcg(reinterpret_cast<float2*>(cur + REPLAY_TMAX *
                                                           (p.H + p.HV) * KD) +
                           t * p.HV + hv,
                       make_float2(decay, beta));
              }
            }
          }
          if constexpr (REPLAY) {
            if (blockIdx.x == 0 && hv % (p.HV / p.H) == 0) {
              __stcg(reinterpret_cast<float4*>(cur + (t * p.H + h) * KD) + lane,
                     make_float4(k[0], k[1], k[2], k[3]));
            }
          }
        }
      } else {
        float negA = 0.0f, dtb = 0.0f;
        if (lane == 0) {
          negA = -expf(tof(__ldg(A_log + hv)));
          dtb = tof(__ldg(dt_bias + hv));
        }
        for (int t = warp; t < Tc; t += WARPS) {
          half a_raw, b_raw;
          if (lane == 0) {
            a_raw = __ldg(p.a + (bos + t) * p.lda + hv);
            b_raw = __ldg(p.b + (bos + t) * p.ldb + hv);
          }
          const half* row = p.qkv + (long long)(bos + t) * p.qkv_stride;
          const uint2 qr = *reinterpret_cast<const uint2*>(row + qo);
          const uint2 kr = *reinterpret_cast<const uint2*>(row + ko);
          if (lane < CTA_ROWS) {
            const float vf = __half2float(__ldg(row + cta_vo + lane));
            smem.v[t][lane] = vf;
            if constexpr (REPLAY) {
              __stcg(cur + REPLAY_TMAX * p.H * KD + (t * p.HV + hv) * KD +
                         cta_row0 + lane,
                     vf);
            }
          }
          float q[4], k[4];
          {
            const half2 q01 = *reinterpret_cast<const half2*>(&qr.x),
                        q23 = *reinterpret_cast<const half2*>(&qr.y);
            const half2 k01 = *reinterpret_cast<const half2*>(&kr.x),
                        k23 = *reinterpret_cast<const half2*>(&kr.y);
            q[0] = __low2float(q01), q[1] = __high2float(q01),
            q[2] = __low2float(q23), q[3] = __high2float(q23);
            k[0] = __low2float(k01), k[1] = __high2float(k01),
            k[2] = __low2float(k23), k[3] = __high2float(k23);
          }
          float sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
          float sk = k[0] * k[0] + k[1] * k[1] + k[2] * k[2] + k[3] * k[3];
          float skq = q[0] * k[0] + q[1] * k[1] + q[2] * k[2] + q[3] * k[3];
#pragma unroll
          for (int s = 16; s > 0; s >>= 1) {
            sq += __shfl_xor_sync(0xffffffff, sq, s);
            sk += __shfl_xor_sync(0xffffffff, sk, s);
            skq += __shfl_xor_sync(0xffffffff, skq, s);
          }
          const float rq = rsqrtf(sq + 1e-6f) * p.scale,
                      rk = rsqrtf(sk + 1e-6f);
          if (lane == 0) smem.kq[t] = skq * rq * rk;
#pragma unroll
          for (int e = 0; e < 4; ++e) q[e] *= rq, k[e] *= rk;
          *reinterpret_cast<float4*>(&smem.q[t][lane * 4]) =
              make_float4(q[0], q[1], q[2], q[3]);
          *reinterpret_cast<float4*>(&smem.k[t][lane * 4]) =
              make_float4(k[0], k[1], k[2], k[3]);

          if (lane == 0) {
            const float ar = __half2float(a_raw);
            const float br = __half2float(b_raw);
            const float x = ar + dtb;
            const float sp = x <= 20.f ? logf(1.f + expf(x)) : x;
            const float decay = expf(negA * sp);
            const float beta = 1.f / (1.f + expf(-br));
            smem.gb[t] = make_float2(decay, beta);
            if constexpr (REPLAY) {
              if (blockIdx.x == 0) {
                __stcg(reinterpret_cast<float2*>(cur + REPLAY_TMAX *
                                                           (p.H + p.HV) * KD) +
                           t * p.HV + hv,
                       make_float2(decay, beta));
              }
            }
          }
          if constexpr (REPLAY) {
            if (blockIdx.x == 0 && hv % (p.HV / p.H) == 0) {
              __stcg(reinterpret_cast<float4*>(cur + (t * p.H + h) * KD) + lane,
                     make_float4(k[0], k[1], k[2], k[3]));
            }
          }
        }
      }
    }
    __syncthreads();

    // Commit Q/K conv_state right after Sync 2 while state HBM loads are still
    // completing: all CTAs finished reading conv_state before Sync 1 and the
    // arrival atomic ran before Sync 2, so committing here frees qk_st_base +
    // qk_col12 + qk_raw2 (~16 live registers) across the Gram + recurrence
    // body.
    if constexpr (FusedConv) {
      if (Tc > 0 && conv_ok && is_last_conv) {
        if (p.conv_st_tok_s == 1 &&
            ((reinterpret_cast<uintptr_t>(qk_st_base) & 3u) == 0)) {
          *reinterpret_cast<half2*>(qk_st_base + 0) = qk_col12;
#pragma unroll
          for (int p2 = 0; p2 < (TT + 1) / 2; ++p2) {
            const int t0 = p2 * 2;
            if (t0 + 1 < Tc) {
              *reinterpret_cast<half2*>(qk_st_base + 2 + t0) = qk_raw2[p2];
            } else if (t0 < Tc) {
              qk_st_base[2 + t0] = __low2half(qk_raw2[p2]);
            }
          }
        } else {
          qk_st_base[0 * p.conv_st_tok_s] = __low2half(qk_col12);
          qk_st_base[1 * p.conv_st_tok_s] = __high2half(qk_col12);
#pragma unroll
          for (int p2 = 0; p2 < (TT + 1) / 2; ++p2) {
            const int t0 = p2 * 2;
            if (t0 < Tc)
              qk_st_base[(2 + t0) * p.conv_st_tok_s] = __low2half(qk_raw2[p2]);
            if (t0 + 1 < Tc)
              qk_st_base[(3 + t0) * p.conv_st_tok_s] = __high2half(qk_raw2[p2]);
          }
        }
      }
    }

    // Single-wave 4x4 block Gram matrix precompute for exact 4-step chunked
    // recurrence (overlaps with cold-L2 HBM state load).
    if constexpr (USE_4STEP) {
      float kk_a = 0.f, kq_a = 0.f, kk_b = 0.f, kq_b = 0.f;
      float rkk_a = 0.f, rkk_b = 0.f;
      const int blk_a = (warp >= 6) ? 1 : 0;
      const int p_a = (warp >= 6) ? (warp - 6) : warp;
      const bool do_a = (blk_a == 0) ? (Tc >= 4) : (TT >= 8 && Tc >= 8);
      if (do_a) {
        const int t = blk_a * 4 + kGdn4T[p_a], m = blk_a * 4 + kGdn4M[p_a];
        const float4 kt =
            *reinterpret_cast<const float4*>(&smem.k[t][lane * 4]);
        const float4 qt =
            *reinterpret_cast<const float4*>(&smem.q[t][lane * 4]);
        const float4 km =
            *reinterpret_cast<const float4*>(&smem.k[m][lane * 4]);
        kk_a = kt.x * km.x + kt.y * km.y + kt.z * km.z + kt.w * km.w;
        kq_a = qt.x * km.x + qt.y * km.y + qt.z * km.z + qt.w * km.w;
      }
      const bool do_b = (TT >= 8) && (warp < 4) && (Tc >= 8);
      const int p_b = warp + 2;
      if (do_b) {
        const int t = 4 + kGdn4T[p_b], m = 4 + kGdn4M[p_b];
        const float4 kt =
            *reinterpret_cast<const float4*>(&smem.k[t][lane * 4]);
        const float4 qt =
            *reinterpret_cast<const float4*>(&smem.q[t][lane * 4]);
        const float4 km =
            *reinterpret_cast<const float4*>(&smem.k[m][lane * 4]);
        kk_b = kt.x * km.x + kt.y * km.y + kt.z * km.z + kt.w * km.w;
        kq_b = qt.x * km.x + qt.y * km.y + qt.z * km.z + qt.w * km.w;
      }
      const bool do_ra = (warp < 6) && (R0 >= 4);
      if (do_ra) {
        const int t = kGdn4T[warp], m = kGdn4M[warp];
        const float4 kt =
            *reinterpret_cast<const float4*>(&smem.rk[t][lane * 4]);
        const float4 km =
            *reinterpret_cast<const float4*>(&smem.rk[m][lane * 4]);
        rkk_a = kt.x * km.x + kt.y * km.y + kt.z * km.z + kt.w * km.w;
      }
      const bool do_rb = (warp < 6) && (R0 >= 8);
      if (do_rb) {
        const int t = 4 + kGdn4T[warp], m = 4 + kGdn4M[warp];
        const float4 kt =
            *reinterpret_cast<const float4*>(&smem.rk[t][lane * 4]);
        const float4 km =
            *reinterpret_cast<const float4*>(&smem.rk[m][lane * 4]);
        rkk_b = kt.x * km.x + kt.y * km.y + kt.z * km.z + kt.w * km.w;
      }
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) {
        kk_a += __shfl_xor_sync(0xffffffff, kk_a, s);
        kq_a += __shfl_xor_sync(0xffffffff, kq_a, s);
        kk_b += __shfl_xor_sync(0xffffffff, kk_b, s);
        kq_b += __shfl_xor_sync(0xffffffff, kq_b, s);
        rkk_a += __shfl_xor_sync(0xffffffff, rkk_a, s);
        rkk_b += __shfl_xor_sync(0xffffffff, rkk_b, s);
      }
      if (lane == 0) {
        if (do_a) {
          smem.kk4[blk_a][p_a] = kk_a;
          smem.kq4[blk_a][p_a] = kq_a;
        }
        if (do_b) {
          smem.kk4[1][p_b] = kk_b;
          smem.kq4[1][p_b] = kq_b;
        }
        if (do_ra) smem.rkk4[0][warp] = rkk_a;
        if (do_rb) smem.rkk4[1][warp] = rkk_b;
      }
      __syncthreads();
    }

    const int ckt_n = (REPLAY && p.ckt) ? __ldg(p.ckt + n) : -1;
    const int cks_n = (REPLAY && p.ckt) ? __ldg(p.cks + n) : -1;

    auto store_o_smem = [&](int t_idx, const float ov[ROWS]) {
      if (lane == 0) {
        if constexpr (ROWS == 2) {
          *reinterpret_cast<half2*>(&smem.o_buf[t_idx][warp * ROWS]) =
              __floats2half2_rn(ov[0], ov[1]);
        } else if constexpr (ROWS == 4) {
          const half2 h01 = __floats2half2_rn(ov[0], ov[1]);
          const half2 h23 = __floats2half2_rn(ov[2], ov[3]);
          uint2 u;
          u.x = *reinterpret_cast<const unsigned*>(&h01);
          u.y = *reinterpret_cast<const unsigned*>(&h23);
          *reinterpret_cast<uint2*>(&smem.o_buf[t_idx][warp * ROWS]) = u;
        } else {
          smem.o_buf[t_idx][warp * ROWS] = __float2half_rn(ov[0]);
        }
      }
    };

    float hs[ROWS][4];
#pragma unroll
    for (int j = 0; j < ROWS; ++j) {
      hs[j][0] = st[j].x;
      hs[j][1] = st[j].y;
      hs[j][2] = st[j].z;
      hs[j][3] = st[j].w;
    }

    if constexpr (REPLAY) {
      if (R0 > 0) {
        int t = 0;
        if constexpr (USE_4STEP) {
          for (int blk = 0; t + 3 < R0; t += 4, ++blk) {
            float d0[ROWS], d1[ROWS], d2[ROWS], d3[ROWS];
            {
              const float4 k0 =
                  *reinterpret_cast<const float4*>(&smem.rk[t + 0][lane * 4]);
              const float4 k1 =
                  *reinterpret_cast<const float4*>(&smem.rk[t + 1][lane * 4]);
              const float4 k2 =
                  *reinterpret_cast<const float4*>(&smem.rk[t + 2][lane * 4]);
              const float4 k3 =
                  *reinterpret_cast<const float4*>(&smem.rk[t + 3][lane * 4]);
#pragma unroll
              for (int j = 0; j < ROWS; ++j) {
                d0[j] = hs[j][0] * k0.x + hs[j][1] * k0.y + hs[j][2] * k0.z +
                        hs[j][3] * k0.w;
                d1[j] = hs[j][0] * k1.x + hs[j][1] * k1.y + hs[j][2] * k1.z +
                        hs[j][3] * k1.w;
                d2[j] = hs[j][0] * k2.x + hs[j][1] * k2.y + hs[j][2] * k2.z +
                        hs[j][3] * k2.w;
                d3[j] = hs[j][0] * k3.x + hs[j][1] * k3.y + hs[j][2] * k3.z +
                        hs[j][3] * k3.w;
              }
            }
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
#pragma unroll
              for (int j = 0; j < ROWS; ++j) {
                d0[j] += __shfl_xor_sync(0xffffffff, d0[j], s);
                d1[j] += __shfl_xor_sync(0xffffffff, d1[j], s);
                d2[j] += __shfl_xor_sync(0xffffffff, d2[j], s);
                d3[j] += __shfl_xor_sync(0xffffffff, d3[j], s);
              }
            }
            const float g0 = smem.rgb[t + 0].x, b0 = smem.rgb[t + 0].y;
            const float g1 = smem.rgb[t + 1].x, b1 = smem.rgb[t + 1].y;
            const float g2 = smem.rgb[t + 2].x, b2 = smem.rgb[t + 2].y;
            const float g3 = smem.rgb[t + 3].x, b3 = smem.rgb[t + 3].y;
            const float g01 = g0 * g1, g012 = g01 * g2, g0123 = g012 * g3;
            const float g12 = g1 * g2, g123 = g12 * g3, g23 = g2 * g3;
            const float c10 = smem.rkk4[blk][0];
            const float c20 = smem.rkk4[blk][1], c21 = smem.rkk4[blk][2];
            const float c30 = smem.rkk4[blk][3], c31 = smem.rkk4[blk][4],
                        c32 = smem.rkk4[blk][5];
            const float4 k0 =
                *reinterpret_cast<const float4*>(&smem.rk[t + 0][lane * 4]);
            const float4 k1 =
                *reinterpret_cast<const float4*>(&smem.rk[t + 1][lane * 4]);
            const float4 k2 =
                *reinterpret_cast<const float4*>(&smem.rk[t + 2][lane * 4]);
            const float4 k3 =
                *reinterpret_cast<const float4*>(&smem.rk[t + 3][lane * 4]);
#pragma unroll
            for (int j = 0; j < ROWS; ++j) {
              const int r = warp * ROWS + j;
              const float u0 = (smem.rv[t + 0][r] - g0 * d0[j]) * b0;
              const float u1 =
                  (smem.rv[t + 1][r] - fmaf(g1 * c10, u0, g01 * d1[j])) * b1;
              const float u2 =
                  (smem.rv[t + 2][r] -
                   fmaf(g2 * c21, u1, fmaf(g12 * c20, u0, g012 * d2[j]))) *
                  b2;
              const float u3 =
                  (smem.rv[t + 3][r] -
                   fmaf(g3 * c32, u2,
                        fmaf(g23 * c31, u1,
                             fmaf(g123 * c30, u0, g0123 * d3[j])))) *
                  b3;
              const float w0 = g123 * u0, w1 = g23 * u1, w2 = g3 * u2;
              hs[j][0] =
                  fmaf(u3, k3.x,
                       fmaf(w2, k2.x,
                            fmaf(w1, k1.x, fmaf(w0, k0.x, g0123 * hs[j][0]))));
              hs[j][1] =
                  fmaf(u3, k3.y,
                       fmaf(w2, k2.y,
                            fmaf(w1, k1.y, fmaf(w0, k0.y, g0123 * hs[j][1]))));
              hs[j][2] =
                  fmaf(u3, k3.z,
                       fmaf(w2, k2.z,
                            fmaf(w1, k1.z, fmaf(w0, k0.z, g0123 * hs[j][2]))));
              hs[j][3] =
                  fmaf(u3, k3.w,
                       fmaf(w2, k2.w,
                            fmaf(w1, k1.w, fmaf(w0, k0.w, g0123 * hs[j][3]))));
            }
          }
        }
        for (; t < R0; ++t) {
          const float4 rk4 =
              *reinterpret_cast<const float4*>(&smem.rk[t][lane * 4]);
          const float2 rgb = smem.rgb[t];
          float d[ROWS];
#pragma unroll
          for (int j = 0; j < ROWS; ++j) {
            d[j] = hs[j][0] * rk4.x + hs[j][1] * rk4.y + hs[j][2] * rk4.z +
                   hs[j][3] * rk4.w;
          }
#pragma unroll
          for (int s = 16; s > 0; s >>= 1)
#pragma unroll
            for (int j = 0; j < ROWS; ++j)
              d[j] += __shfl_xor_sync(0xffffffff, d[j], s);
#pragma unroll
          for (int j = 0; j < ROWS; ++j) {
            const float u =
                (smem.rv[t][warp * ROWS + j] - rgb.x * d[j]) * rgb.y;
            hs[j][0] = fmaf(u, rk4.x, rgb.x * hs[j][0]);
            hs[j][1] = fmaf(u, rk4.y, rgb.x * hs[j][1]);
            hs[j][2] = fmaf(u, rk4.z, rgb.x * hs[j][2]);
            hs[j][3] = fmaf(u, rk4.w, rgb.x * hs[j][3]);
          }
        }
        const int rcs = (ckt_n < 0 && p.ckt) ? cks_n : -1;
#pragma unroll
        for (int j = 0; j < ROWS; ++j) {
          const float4 v4 = make_float4(hs[j][0], hs[j][1], hs[j][2], hs[j][3]);
          const long long off = ((long long)hv * KD + row0 + j) * KD;
          stcs_f4(reinterpret_cast<float4*>(p.state + slot0 * p.s_state + off) +
                      lane,
                  v4);
          if (rcs >= 0) {
            stcs_f4(reinterpret_cast<float4*>(p.state + rcs * p.s_state + off) +
                        lane,
                    v4);
          }
        }
      }
    }

    if constexpr (USE_4STEP) {
      auto run_verify_4 = [&](int t, int blk, bool update_hs, bool store_ck3) {
        float d0[ROWS], d1[ROWS], d2[ROWS], d3[ROWS];
        float q0[ROWS], q1[ROWS], q2[ROWS], q3[ROWS];
        {
          const float4 k0 =
              *reinterpret_cast<const float4*>(&smem.k[t + 0][lane * 4]);
          const float4 k1 =
              *reinterpret_cast<const float4*>(&smem.k[t + 1][lane * 4]);
          const float4 k2 =
              *reinterpret_cast<const float4*>(&smem.k[t + 2][lane * 4]);
          const float4 k3 =
              *reinterpret_cast<const float4*>(&smem.k[t + 3][lane * 4]);
#pragma unroll
          for (int j = 0; j < ROWS; ++j) {
            d0[j] = hs[j][0] * k0.x + hs[j][1] * k0.y + hs[j][2] * k0.z +
                    hs[j][3] * k0.w;
            d1[j] = hs[j][0] * k1.x + hs[j][1] * k1.y + hs[j][2] * k1.z +
                    hs[j][3] * k1.w;
            d2[j] = hs[j][0] * k2.x + hs[j][1] * k2.y + hs[j][2] * k2.z +
                    hs[j][3] * k2.w;
            d3[j] = hs[j][0] * k3.x + hs[j][1] * k3.y + hs[j][2] * k3.z +
                    hs[j][3] * k3.w;
          }
        }
        {
          const float4 p0 =
              *reinterpret_cast<const float4*>(&smem.q[t + 0][lane * 4]);
          const float4 p1 =
              *reinterpret_cast<const float4*>(&smem.q[t + 1][lane * 4]);
          const float4 p2 =
              *reinterpret_cast<const float4*>(&smem.q[t + 2][lane * 4]);
          const float4 p3 =
              *reinterpret_cast<const float4*>(&smem.q[t + 3][lane * 4]);
#pragma unroll
          for (int j = 0; j < ROWS; ++j) {
            q0[j] = hs[j][0] * p0.x + hs[j][1] * p0.y + hs[j][2] * p0.z +
                    hs[j][3] * p0.w;
            q1[j] = hs[j][0] * p1.x + hs[j][1] * p1.y + hs[j][2] * p1.z +
                    hs[j][3] * p1.w;
            q2[j] = hs[j][0] * p2.x + hs[j][1] * p2.y + hs[j][2] * p2.z +
                    hs[j][3] * p2.w;
            q3[j] = hs[j][0] * p3.x + hs[j][1] * p3.y + hs[j][2] * p3.z +
                    hs[j][3] * p3.w;
          }
        }
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
#pragma unroll
          for (int j = 0; j < ROWS; ++j) {
            d0[j] += __shfl_xor_sync(0xffffffff, d0[j], s);
            d1[j] += __shfl_xor_sync(0xffffffff, d1[j], s);
            d2[j] += __shfl_xor_sync(0xffffffff, d2[j], s);
            d3[j] += __shfl_xor_sync(0xffffffff, d3[j], s);
            q0[j] += __shfl_xor_sync(0xffffffff, q0[j], s);
            q1[j] += __shfl_xor_sync(0xffffffff, q1[j], s);
            q2[j] += __shfl_xor_sync(0xffffffff, q2[j], s);
            q3[j] += __shfl_xor_sync(0xffffffff, q3[j], s);
          }
        }
        const float g0 = smem.gb[t + 0].x, b0 = smem.gb[t + 0].y;
        const float g1 = smem.gb[t + 1].x, b1 = smem.gb[t + 1].y;
        const float g2 = smem.gb[t + 2].x, b2 = smem.gb[t + 2].y;
        const float g3 = smem.gb[t + 3].x, b3 = smem.gb[t + 3].y;
        const float g01 = g0 * g1, g012 = g01 * g2, g0123 = g012 * g3;
        const float g12 = g1 * g2, g123 = g12 * g3, g23 = g2 * g3;
        const float c10 = smem.kk4[blk][0];
        const float c20 = smem.kk4[blk][1], c21 = smem.kk4[blk][2];
        const float c30 = smem.kk4[blk][3], c31 = smem.kk4[blk][4],
                    c32 = smem.kk4[blk][5];
        const float f10 = smem.kq4[blk][0];
        const float f20 = smem.kq4[blk][1], f21 = smem.kq4[blk][2];
        const float f30 = smem.kq4[blk][3], f31 = smem.kq4[blk][4],
                    f32 = smem.kq4[blk][5];
        const float kq0 = smem.kq[t + 0], kq1 = smem.kq[t + 1],
                    kq2 = smem.kq[t + 2], kq3 = smem.kq[t + 3];
        float ov0[ROWS], ov1[ROWS], ov2[ROWS], ov3[ROWS];
        float u0a[ROWS], u1a[ROWS], u2a[ROWS], u3a[ROWS];
#pragma unroll
        for (int j = 0; j < ROWS; ++j) {
          const int r = warp * ROWS + j;
          const float u0 = (smem.v[t + 0][r] - g0 * d0[j]) * b0;
          const float u1 =
              (smem.v[t + 1][r] - fmaf(g1 * c10, u0, g01 * d1[j])) * b1;
          const float u2 =
              (smem.v[t + 2][r] -
               fmaf(g2 * c21, u1, fmaf(g12 * c20, u0, g012 * d2[j]))) *
              b2;
          const float u3 =
              (smem.v[t + 3][r] -
               fmaf(g3 * c32, u2,
                    fmaf(g23 * c31, u1, fmaf(g123 * c30, u0, g0123 * d3[j])))) *
              b3;
          ov0[j] = fmaf(u0, kq0, g0 * q0[j]);
          ov1[j] = fmaf(u1, kq1, fmaf(g1 * f10, u0, g01 * q1[j]));
          ov2[j] = fmaf(u2, kq2,
                        fmaf(g2 * f21, u1, fmaf(g12 * f20, u0, g012 * q2[j])));
          ov3[j] = fmaf(
              u3, kq3,
              fmaf(g3 * f32, u2,
                   fmaf(g23 * f31, u1, fmaf(g123 * f30, u0, g0123 * q3[j]))));
          u0a[j] = u0;
          u1a[j] = u1;
          u2a[j] = u2;
          u3a[j] = u3;
        }
        store_o_smem(t + 0, ov0);
        store_o_smem(t + 1, ov1);
        store_o_smem(t + 2, ov2);
        store_o_smem(t + 3, ov3);
        if (update_hs) {
          const float4 k0 =
              *reinterpret_cast<const float4*>(&smem.k[t + 0][lane * 4]);
          const float4 k1 =
              *reinterpret_cast<const float4*>(&smem.k[t + 1][lane * 4]);
          const float4 k2 =
              *reinterpret_cast<const float4*>(&smem.k[t + 2][lane * 4]);
          const float4 k3 =
              *reinterpret_cast<const float4*>(&smem.k[t + 3][lane * 4]);
#pragma unroll
          for (int j = 0; j < ROWS; ++j) {
            const float w0 = g123 * u0a[j], w1 = g23 * u1a[j], w2 = g3 * u2a[j],
                        w3 = u3a[j];
            hs[j][0] =
                fmaf(w3, k3.x,
                     fmaf(w2, k2.x,
                          fmaf(w1, k1.x, fmaf(w0, k0.x, g0123 * hs[j][0]))));
            hs[j][1] =
                fmaf(w3, k3.y,
                     fmaf(w2, k2.y,
                          fmaf(w1, k1.y, fmaf(w0, k0.y, g0123 * hs[j][1]))));
            hs[j][2] =
                fmaf(w3, k3.z,
                     fmaf(w2, k2.z,
                          fmaf(w1, k1.z, fmaf(w0, k0.z, g0123 * hs[j][2]))));
            hs[j][3] =
                fmaf(w3, k3.w,
                     fmaf(w2, k2.w,
                          fmaf(w1, k1.w, fmaf(w0, k0.w, g0123 * hs[j][3]))));
            if (store_ck3) {
              stcs_f4(reinterpret_cast<float4*>(
                          p.state + cks_n * p.s_state +
                          ((long long)hv * KD + row0 + j) * KD) +
                          lane,
                      make_float4(hs[j][0], hs[j][1], hs[j][2], hs[j][3]));
            }
          }
        }
      };

      bool done_fast8_v = false;
      if constexpr (TT == 8) {
        if (Tc == 8 && cks_n < 0) {
          done_fast8_v = true;
          run_verify_4(0, 0, true, false);
          run_verify_4(4, 1, false, false);
        }
      }
      if (!done_fast8_v) {
        int t = 0;
        for (int blk = 0; t + 3 < Tc; t += 4, ++blk) {
          const bool ck_inside =
              (cks_n >= 0) && (ckt_n >= t) && (ckt_n < t + 3);
          if (ck_inside) break;
          const bool ck3 = (cks_n >= 0) && (ckt_n == t + 3);
          run_verify_4(t, blk, (t + 4 < Tc) || ck3, ck3);
        }
        for (; t < Tc; ++t) {
          const float4 q4 =
              *reinterpret_cast<const float4*>(&smem.q[t][lane * 4]);
          const float4 k4 =
              *reinterpret_cast<const float4*>(&smem.k[t][lane * 4]);
          const float2 gb = smem.gb[t];
          const float kq = smem.kq[t];
          float d[ROWS], oq[ROWS];
#pragma unroll
          for (int j = 0; j < ROWS; ++j) {
            d[j] = hs[j][0] * k4.x + hs[j][1] * k4.y + hs[j][2] * k4.z +
                   hs[j][3] * k4.w;
            oq[j] = hs[j][0] * q4.x + hs[j][1] * q4.y + hs[j][2] * q4.z +
                    hs[j][3] * q4.w;
          }
#pragma unroll
          for (int s = 16; s > 0; s >>= 1) {
#pragma unroll
            for (int j = 0; j < ROWS; ++j) {
              d[j] += __shfl_xor_sync(0xffffffff, d[j], s);
              oq[j] += __shfl_xor_sync(0xffffffff, oq[j], s);
            }
          }
          const bool ck = (ckt_n == t) && (cks_n >= 0);
          const bool need_hs = (t + 1 < Tc) || ck;
          float ov[ROWS];
#pragma unroll
          for (int j = 0; j < ROWS; ++j) {
            const float u = (smem.v[t][warp * ROWS + j] - gb.x * d[j]) * gb.y;
            if (need_hs) {
              hs[j][0] = fmaf(u, k4.x, gb.x * hs[j][0]);
              hs[j][1] = fmaf(u, k4.y, gb.x * hs[j][1]);
              hs[j][2] = fmaf(u, k4.z, gb.x * hs[j][2]);
              hs[j][3] = fmaf(u, k4.w, gb.x * hs[j][3]);
            }
            ov[j] = fmaf(u, kq, gb.x * oq[j]);
            if (ck) {
              stcs_f4(reinterpret_cast<float4*>(
                          p.state + cks_n * p.s_state +
                          ((long long)hv * KD + row0 + j) * KD) +
                          lane,
                      make_float4(hs[j][0], hs[j][1], hs[j][2], hs[j][3]));
            }
          }
          store_o_smem(t, ov);
        }
      }
    } else {
      for (int t = 0; t < Tc; ++t) {
        const float4 q4 =
            *reinterpret_cast<const float4*>(&smem.q[t][lane * 4]);
        const float4 k4 =
            *reinterpret_cast<const float4*>(&smem.k[t][lane * 4]);
        const float2 gb = smem.gb[t];
        const float kq = smem.kq[t];
        float d[ROWS], oq[ROWS];
#pragma unroll
        for (int j = 0; j < ROWS; ++j) {
          d[j] = hs[j][0] * k4.x + hs[j][1] * k4.y + hs[j][2] * k4.z +
                 hs[j][3] * k4.w;
          oq[j] = hs[j][0] * q4.x + hs[j][1] * q4.y + hs[j][2] * q4.z +
                  hs[j][3] * q4.w;
        }
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
#pragma unroll
          for (int j = 0; j < ROWS; ++j) {
            d[j] += __shfl_xor_sync(0xffffffff, d[j], s);
            oq[j] += __shfl_xor_sync(0xffffffff, oq[j], s);
          }
        }
        const int sl =
            REPLAY ? ((ckt_n == t) ? cks_n : -1) : p.idx[n * p.s_idx + t];
        const bool need_hs = (t + 1 < Tc) || (sl >= 0);
        float ov[ROWS];
#pragma unroll
        for (int j = 0; j < ROWS; ++j) {
          const float u = (smem.v[t][warp * ROWS + j] - gb.x * d[j]) * gb.y;
          if (need_hs) {
            hs[j][0] = fmaf(u, k4.x, gb.x * hs[j][0]);
            hs[j][1] = fmaf(u, k4.y, gb.x * hs[j][1]);
            hs[j][2] = fmaf(u, k4.z, gb.x * hs[j][2]);
            hs[j][3] = fmaf(u, k4.w, gb.x * hs[j][3]);
          }
          ov[j] = fmaf(u, kq, gb.x * oq[j]);
        }
        store_o_smem(t, ov);
        if (sl >= 0) {
#pragma unroll
          for (int j = 0; j < ROWS; ++j)
            stcs_f4(reinterpret_cast<float4*>(p.state + sl * p.s_state +
                                              ((long long)hv * KD + row0 + j) *
                                                  KD) +
                        lane,
                    make_float4(hs[j][0], hs[j][1], hs[j][2], hs[j][3]));
        }
      }
    }

    // Burst-store buffered outputs p.o outside the recurrence loop (eliminates
    // inline stcg memory clobbers and packs 2x/4x wider global stores).
    __syncwarp();
    if (Tc > 0 && lane < Tc) {
      half* o_ptr = p.o + ((long long)(bos + lane) * p.HV + hv) * KD + row0;
      if constexpr (ROWS == 2) {
        const half2 v =
            *reinterpret_cast<const half2*>(&smem.o_buf[lane][warp * ROWS]);
        if constexpr (FusedNorm)
          stcg_half2(o_ptr, v);
        else
          *reinterpret_cast<half2*>(o_ptr) = v;
      } else if constexpr (ROWS == 4) {
        const uint2 v =
            *reinterpret_cast<const uint2*>(&smem.o_buf[lane][warp * ROWS]);
        if constexpr (FusedNorm)
          stcg_uint2(o_ptr, v);
        else
          *reinterpret_cast<uint2*>(o_ptr) = v;
      } else {
        const half v = smem.o_buf[lane][warp * ROWS];
        if constexpr (FusedNorm)
          stcg_half(o_ptr, v);
        else
          *o_ptr = v;
      }
    }

    if constexpr (FusedNorm) {
      if (Tc > 0) {
        __syncthreads();
        __shared__ bool is_last;
        if (tid == 0) {
          const unsigned prev =
              atomic_add_acq_rel_gpu(&g_gdn_verify_norm_done[blockIdx.y], 1u);
          is_last = (prev == gridDim.x - 1u);
          if (is_last) g_gdn_verify_norm_done[blockIdx.y] = 0u;
        }
        __syncthreads();
        if (is_last) {
          gdn_verify_run_fused_norm(p, bos, Tc, hv, warp, lane, WARPS);
        }
      }
    }

    if (REPLAY && !p.rmap) round_done(p);
  }
}

// U5-5 full-WY kernel: one CTA per (sequence, head), 32 warps, 1024 threads.
template <typename TA, typename TD, bool FusedConv>
__global__ __launch_bounds__(1024, 1) void gdn_verify_u55_wy_1cta_kernel(
    P p, const TA* __restrict__ A_log, const TD* __restrict__ dt_bias) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  int n, hv, h, gqa_ratio;
  bool is_h_owner;
  if (__builtin_expect(p.hv_shift >= 0 && p.gqa_shift >= 0, 1)) {
    n = blockIdx.y >> p.hv_shift;
    hv = blockIdx.y & ((1 << p.hv_shift) - 1);
    h = hv >> p.gqa_shift;
    gqa_ratio = 1 << p.gqa_shift;
    is_h_owner = (hv & (gqa_ratio - 1)) == 0;
  } else {
    n = blockIdx.y / p.HV;
    hv = blockIdx.y - n * p.HV;
    gqa_ratio = p.HV / p.H;
    h = hv / gqa_ratio;
    is_h_owner = (hv - h * gqa_ratio) == 0;
  }

  const int bos = __ldg(p.cu + n);
  const int T = __ldg(p.cu + n + 1) - bos;
  const int Tc = min(T, 8);
  const int R0 = min(__ldg(p.rn + n), REPLAY_TMAX);
  if (T <= 0 && R0 <= 0) {
    if (!p.rmap) round_done(p);
    return;
  }
  const int slot0 = (0 < p.s_idx) ? __ldg(p.idx + n * p.s_idx) : -1;
  if (slot0 < 0 || slot0 >= p.num_slots) {
    // Padding request: zero the whole 128-wide output row of every token.
    if (warp < Tc) {
      const long long off =
          ((long long)(bos + warp) * p.HV + hv) * KD + lane * 4;
      *reinterpret_cast<uint2*>(p.o + off) = make_uint2(0u, 0u);
    }
    if (!p.rmap) round_done(p);
    return;
  }
  const int rmap_n = p.rmap ? __ldg(p.rmap + n) : 0;
  const int rs = p.rmap ? (rmap_n >> 1) : n;
  if (rs < 0 || rs >= p.nmax) {
    if (!p.rmap) round_done(p);
    return;
  }

  // 4 state rows per warp; the 32 warps cover all 128 V rows of this head.
  const int row0 = warp * 4;
  const long long st_row_off = ((long long)hv * KD + row0) * KD;
  const float4* sp =
      reinterpret_cast<const float4*>(p.state + slot0 * p.s_state + st_row_off);
  // Issue all 128 rows of state HBM loads immediately.
  float4 st0 = __ldcs(sp + lane);
  float4 st1 = __ldcs(sp + 32 + lane);
  float4 st2 = __ldcs(sp + 64 + lane);
  float4 st3 = __ldcs(sp + 96 + lane);

  // Warm L2 with z / norm_w on the warps that stay idle in this phase.
  if (warp >= 24) {
    const int t = warp - 24;
    if (t < Tc && (lane & 3) == 0) {
      prefetch_l2(p.z + (long long)(bos + t) * p.z_row_stride +
                  (long long)hv * KD + lane * 4);
    }
    if (warp == 31 && (lane & 3) == 0) {
      prefetch_l2(reinterpret_cast<const char*>(p.norm_w) +
                  lane * (p.norm_w_f32 ? 16 : 8));
    }
  }

  __shared__ GdnVerifyU55Smem smem;

  const unsigned side = p.rmap ? (unsigned)(rmap_n & 1) : (__ldcg(p.ctr) & 1u);
  const long long SEQ = seq_floats(p.H, p.HV);
  float* cur = p.rbuf + ((long long)side * p.nmax + rs) * SEQ;
  const float* prv = p.rbuf + ((long long)(side ^ 1u) * p.nmax + rs) * SEQ;

  // ---- replay-side loads (warps 12..19) ---------------------------------
  if (warp >= 12 && warp < 12 + R0) {
    const int rw = warp - 12;
    *reinterpret_cast<float4*>(&smem.rk[rw][lane * 4]) = __ldg(
        reinterpret_cast<const float4*>(prv + (rw * p.H + h) * KD) + lane);
    *reinterpret_cast<float4*>(&smem.rv[rw][lane * 4]) =
        __ldg(reinterpret_cast<const float4*>(prv + REPLAY_TMAX * p.H * KD +
                                              (rw * p.HV + hv) * KD) +
              lane);
    if (lane == 0) {
      smem.rgb[rw] = __ldg(reinterpret_cast<const float2*>(
                               prv + REPLAY_TMAX * (p.H + p.HV) * KD) +
                           rw * p.HV + hv);
    }
  }

  // ---- gating (warp 20) -------------------------------------------------
  if (warp == 20 && lane < Tc) {
    const float negA = -__expf(tof(__ldg(A_log + hv)));
    const float dtb = tof(__ldg(dt_bias + hv));
    const float ar =
        __half2float(__ldg(p.a + (long long)(bos + lane) * p.lda + hv));
    const float br =
        __half2float(__ldg(p.b + (long long)(bos + lane) * p.ldb + hv));
    const float x = ar + dtb;
    const float sp_val = x <= 20.f ? __logf(1.f + __expf(x)) : x;
    const float2 gbv =
        make_float2(__expf(negA * sp_val), __fdividef(1.f, 1.f + __expf(-br)));
    smem.gb[lane] = gbv;
    stcs_f2(reinterpret_cast<float2*>(cur + REPLAY_TMAX * (p.H + p.HV) * KD) +
                lane * p.HV + hv,
            gbv);
  }

  // ---- Q/K/V, with the optional fused causal conv1d ----------------------
  int acc_off = -1;
  bool conv_ok = false;
  if constexpr (FusedConv) {
    acc_off = __ldg(p.conv_acc + n) - 1;
    conv_ok = (acc_off >= 0 && (acc_off + 2) < p.conv_state_len &&
               (2 + Tc) <= p.conv_state_len);
  }

  if (Tc > 0) {
    if constexpr (!FusedConv) {
      if (warp < Tc) {
        const half* row_ptr = p.qkv + (long long)(bos + warp) * p.qkv_stride;
        const uint2 qv =
            __ldg(reinterpret_cast<const uint2*>(row_ptr + h * KD) + lane);
        const uint2 kv = __ldg(
            reinterpret_cast<const uint2*>(row_ptr + (p.H + h) * KD) + lane);
        const uint2 vv = __ldg(
            reinterpret_cast<const uint2*>(row_ptr + (2 * p.H + hv) * KD) +
            lane);
        const half2 q01 = *reinterpret_cast<const half2*>(&qv.x);
        const half2 q23 = *reinterpret_cast<const half2*>(&qv.y);
        const half2 k01 = *reinterpret_cast<const half2*>(&kv.x);
        const half2 k23 = *reinterpret_cast<const half2*>(&kv.y);
        const half2 v01 = *reinterpret_cast<const half2*>(&vv.x);
        const half2 v23 = *reinterpret_cast<const half2*>(&vv.y);
        const float4 q4 = make_float4(__low2float(q01), __high2float(q01),
                                      __low2float(q23), __high2float(q23));
        const float4 k4 = make_float4(__low2float(k01), __high2float(k01),
                                      __low2float(k23), __high2float(k23));
        const float4 v4 = make_float4(__low2float(v01), __high2float(v01),
                                      __low2float(v23), __high2float(v23));
        float sq =
            fmaf(q4.x, q4.x, fmaf(q4.y, q4.y, fmaf(q4.z, q4.z, q4.w * q4.w)));
        float sk =
            fmaf(k4.x, k4.x, fmaf(k4.y, k4.y, fmaf(k4.z, k4.z, k4.w * k4.w)));
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
          sq += __shfl_xor_sync(0xffffffffu, sq, s);
          sk += __shfl_xor_sync(0xffffffffu, sk, s);
        }
        const float rq = rsqrtf(sq + 1e-6f) * p.scale;
        const float rk = rsqrtf(sk + 1e-6f);
        const float4 kn =
            make_float4(k4.x * rk, k4.y * rk, k4.z * rk, k4.w * rk);
        *reinterpret_cast<float4*>(&smem.q[warp][lane * 4]) =
            make_float4(q4.x * rq, q4.y * rq, q4.z * rq, q4.w * rq);
        *reinterpret_cast<float4*>(&smem.k[warp][lane * 4]) = kn;
        *reinterpret_cast<float4*>(&smem.v[warp][lane * 4]) = v4;
        // Commit this round's v / k / gate to the replay buffer.
        stcs_f4(reinterpret_cast<float4*>(cur + REPLAY_TMAX * p.H * KD +
                                          (warp * p.HV + hv) * KD) +
                    lane,
                v4);
        if (is_h_owner) {
          stcs_f4(reinterpret_cast<float4*>(cur + (warp * p.H + h) * KD) + lane,
                  kn);
        }
      }
    } else {
      if (conv_ok) {
        // Threads 0..383 cover the 128 Q + 128 K + 128 V channels.
        if (tid < 384) {
          const int seg = tid >> 7;
          const int cl = tid & 127;
          const int ch = (seg == 0) ? (h * KD + cl)
                                    : ((seg == 1) ? (p.H + h) * KD + cl
                                                  : (2 * p.H + hv) * KD + cl);
          half* base = p.conv_state + (long long)slot0 * p.conv_st_seq_s +
                       (long long)ch * p.conv_st_dim_s;
          const half c0 = base[(acc_off + 0) * p.conv_st_tok_s];
          const half c1 = base[(acc_off + 1) * p.conv_st_tok_s];
          const half c2 = base[(acc_off + 2) * p.conv_st_tok_s];
          const bool w_vec4 = (p.conv_w_cs == 1) && ((p.conv_w_rs & 3) == 0) &&
                              ((reinterpret_cast<uintptr_t>(p.conv_w) & 7u) == 0);
          const half* wb = p.conv_w + (long long)ch * p.conv_w_rs;
          half2 w01, w23;
          if (w_vec4) {
            const uint2 w4 = __ldg(reinterpret_cast<const uint2*>(wb));
            w01 = *reinterpret_cast<const half2*>(&w4.x);
            w23 = *reinterpret_cast<const half2*>(&w4.y);
          } else {
            w01 = __halves2half2(__ldg(wb + 0 * p.conv_w_cs),
                                 __ldg(wb + 1 * p.conv_w_cs));
            w23 = __halves2half2(__ldg(wb + 2 * p.conv_w_cs),
                                 __ldg(wb + 3 * p.conv_w_cs));
          }
          const half* qc = p.qkv + (long long)bos * p.qkv_stride + ch;
          const half r0 =
              (0 < Tc) ? __ldg(qc + 0LL * p.qkv_stride) : __float2half(0.f);
          const half r1 =
              (1 < Tc) ? __ldg(qc + 1LL * p.qkv_stride) : __float2half(0.f);
          const half r2 =
              (2 < Tc) ? __ldg(qc + 2LL * p.qkv_stride) : __float2half(0.f);
          const half r3 =
              (3 < Tc) ? __ldg(qc + 3LL * p.qkv_stride) : __float2half(0.f);
          const half r4 =
              (4 < Tc) ? __ldg(qc + 4LL * p.qkv_stride) : __float2half(0.f);
          const half r5 =
              (5 < Tc) ? __ldg(qc + 5LL * p.qkv_stride) : __float2half(0.f);
          const half r6 =
              (6 < Tc) ? __ldg(qc + 6LL * p.qkv_stride) : __float2half(0.f);
          const half r7 =
              (7 < Tc) ? __ldg(qc + 7LL * p.qkv_stride) : __float2half(0.f);
          float* dst = (seg == 0)
                           ? &smem.q[0][cl]
                           : ((seg == 1) ? &smem.k[0][cl] : &smem.v[0][cl]);
          if (0 < Tc)
            dst[0 * KD] = silu_h16_f(conv4_dot_h2(c0, c1, c2, r0, w01, w23));
          if (1 < Tc)
            dst[1 * KD] = silu_h16_f(conv4_dot_h2(c1, c2, r0, r1, w01, w23));
          if (2 < Tc)
            dst[2 * KD] = silu_h16_f(conv4_dot_h2(c2, r0, r1, r2, w01, w23));
          if (3 < Tc)
            dst[3 * KD] = silu_h16_f(conv4_dot_h2(r0, r1, r2, r3, w01, w23));
          if (4 < Tc)
            dst[4 * KD] = silu_h16_f(conv4_dot_h2(r1, r2, r3, r4, w01, w23));
          if (5 < Tc)
            dst[5 * KD] = silu_h16_f(conv4_dot_h2(r2, r3, r4, r5, w01, w23));
          if (6 < Tc)
            dst[6 * KD] = silu_h16_f(conv4_dot_h2(r3, r4, r5, r6, w01, w23));
          if (7 < Tc)
            dst[7 * KD] = silu_h16_f(conv4_dot_h2(r4, r5, r6, r7, w01, w23));
          if (seg == 2) {
            // V channels belong to this head alone: refresh them right away.
            if (p.conv_st_tok_s == 1 &&
                ((reinterpret_cast<uintptr_t>(base) & 3u) == 0)) {
              *reinterpret_cast<half2*>(base) = __halves2half2(c1, c2);
            } else {
              base[0 * p.conv_st_tok_s] = c1;
              base[1 * p.conv_st_tok_s] = c2;
            }
            if (0 < Tc) base[(2 + 0) * p.conv_st_tok_s] = r0;
            if (1 < Tc) base[(2 + 1) * p.conv_st_tok_s] = r1;
            if (2 < Tc) base[(2 + 2) * p.conv_st_tok_s] = r2;
            if (3 < Tc) base[(2 + 3) * p.conv_st_tok_s] = r3;
            if (4 < Tc) base[(2 + 4) * p.conv_st_tok_s] = r4;
            if (5 < Tc) base[(2 + 5) * p.conv_st_tok_s] = r5;
            if (6 < Tc) base[(2 + 6) * p.conv_st_tok_s] = r6;
            if (7 < Tc) base[(2 + 7) * p.conv_st_tok_s] = r7;
          } else {
            // Stage Q/K conv writeback in SMEM so idle warps 8..15 commit it
            // overlapped with FusedNorm without reloading global memory.
            smem.qk_conv_wb[0][tid] = c1;
            smem.qk_conv_wb[1][tid] = c2;
            smem.qk_conv_wb[2][tid] = r0;
            smem.qk_conv_wb[3][tid] = r1;
            smem.qk_conv_wb[4][tid] = r2;
            smem.qk_conv_wb[5][tid] = r3;
            smem.qk_conv_wb[6][tid] = r4;
            smem.qk_conv_wb[7][tid] = r5;
            smem.qk_conv_wb[8][tid] = r6;
            smem.qk_conv_wb[9][tid] = r7;
          }
        }
      } else {
        // conv_ok == false fallback: read raw qkv into smem (matches upstream).
        if (warp < Tc) {
          const half* row_ptr = p.qkv + (long long)(bos + warp) * p.qkv_stride;
          const uint2 qv =
              __ldg(reinterpret_cast<const uint2*>(row_ptr + h * KD) + lane);
          const uint2 kv = __ldg(
              reinterpret_cast<const uint2*>(row_ptr + (p.H + h) * KD) + lane);
          const uint2 vv = __ldg(
              reinterpret_cast<const uint2*>(row_ptr + (2 * p.H + hv) * KD) +
              lane);
          const half2 q01 = *reinterpret_cast<const half2*>(&qv.x);
          const half2 q23 = *reinterpret_cast<const half2*>(&qv.y);
          const half2 k01 = *reinterpret_cast<const half2*>(&kv.x);
          const half2 k23 = *reinterpret_cast<const half2*>(&kv.y);
          const half2 v01 = *reinterpret_cast<const half2*>(&vv.x);
          const half2 v23 = *reinterpret_cast<const half2*>(&vv.y);
          *reinterpret_cast<float4*>(&smem.q[warp][lane * 4]) =
              make_float4(__low2float(q01), __high2float(q01),
                          __low2float(q23), __high2float(q23));
          *reinterpret_cast<float4*>(&smem.k[warp][lane * 4]) =
              make_float4(__low2float(k01), __high2float(k01),
                          __low2float(k23), __high2float(k23));
          *reinterpret_cast<float4*>(&smem.v[warp][lane * 4]) =
              make_float4(__low2float(v01), __high2float(v01),
                          __low2float(v23), __high2float(v23));
        }
      }
    }
  }
  __syncthreads();

  if constexpr (FusedConv) {
    if (tid == 0) {
      bool last = false;
      // The counter only advances for sequences that carry tokens, so a
      // token-less sequence leaves the shared Q/K conv_state untouched.
      if (conv_ok && Tc > 0) {
        const unsigned key = (unsigned)(n * p.H + h);
        const unsigned prev =
            atomic_add_acq_rel_gpu(&g_gdn_verify_conv_done[key], 1u);
        last = (prev == (unsigned)gqa_ratio - 1u);
        if (last) g_gdn_verify_conv_done[key] = 0u;
      }
      smem.is_last_conv = last;
    }
    if (warp < Tc) {
      const float4 q4 =
          *reinterpret_cast<const float4*>(&smem.q[warp][lane * 4]);
      const float4 k4 =
          *reinterpret_cast<const float4*>(&smem.k[warp][lane * 4]);
      float sq =
          fmaf(q4.x, q4.x, fmaf(q4.y, q4.y, fmaf(q4.z, q4.z, q4.w * q4.w)));
      float sk =
          fmaf(k4.x, k4.x, fmaf(k4.y, k4.y, fmaf(k4.z, k4.z, k4.w * k4.w)));
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, s);
        sk += __shfl_xor_sync(0xffffffffu, sk, s);
      }
      const float rq = rsqrtf(sq + 1e-6f) * p.scale;
      const float rk = rsqrtf(sk + 1e-6f);
      const float4 kn = make_float4(k4.x * rk, k4.y * rk, k4.z * rk, k4.w * rk);
      *reinterpret_cast<float4*>(&smem.q[warp][lane * 4]) =
          make_float4(q4.x * rq, q4.y * rq, q4.z * rq, q4.w * rq);
      *reinterpret_cast<float4*>(&smem.k[warp][lane * 4]) = kn;
      const float4 v4 =
          *reinterpret_cast<const float4*>(&smem.v[warp][lane * 4]);
      stcs_f4(reinterpret_cast<float4*>(cur + REPLAY_TMAX * p.H * KD +
                                        (warp * p.HV + hv) * KD) +
                  lane,
              v4);
      if (is_h_owner) {
        stcs_f4(reinterpret_cast<float4*>(cur + (warp * p.H + h) * KD) + lane,
                kn);
      }
    }
    __syncthreads();
  }

  // ---- Gram matrix: 28 warps for the off-diagonal pairs, 4 for the rest --
  if (warp < 28) {
    const int t = kU55PairT[warp];
    const int m = kU55PairM[warp];
    if (t < Tc) {
      const float4 qt = *reinterpret_cast<const float4*>(&smem.q[t][lane * 4]);
      const float4 kt = *reinterpret_cast<const float4*>(&smem.k[t][lane * 4]);
      const float4 km = *reinterpret_cast<const float4*>(&smem.k[m][lane * 4]);
      float dk =
          fmaf(kt.x, km.x, fmaf(kt.y, km.y, fmaf(kt.z, km.z, kt.w * km.w)));
      float dq =
          fmaf(qt.x, km.x, fmaf(qt.y, km.y, fmaf(qt.z, km.z, qt.w * km.w)));
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) {
        dk += __shfl_xor_sync(0xffffffffu, dk, s);
        dq += __shfl_xor_sync(0xffffffffu, dq, s);
      }
      if (lane == 0) {
        float p_tm = 1.0f;
        for (int j = m + 1; j <= t; ++j) p_tm *= smem.gb[j].x;
        smem.W_kk[t][m] = p_tm * dk;
        smem.W_qk[t][m] = p_tm * dq;
      }
    }
    if (t < R0) {
      const float4 rkt =
          *reinterpret_cast<const float4*>(&smem.rk[t][lane * 4]);
      const float4 rkm =
          *reinterpret_cast<const float4*>(&smem.rk[m][lane * 4]);
      float dk = fmaf(rkt.x, rkm.x,
                      fmaf(rkt.y, rkm.y, fmaf(rkt.z, rkm.z, rkt.w * rkm.w)));
#pragma unroll
      for (int s = 16; s > 0; s >>= 1)
        dk += __shfl_xor_sync(0xffffffffu, dk, s);
      if (lane == 0) {
        float rp = 1.0f;
        for (int j = m + 1; j <= t; ++j) rp *= smem.rgb[j].x;
        smem.rW_kk[t][m] = rp * dk;
      }
    }
  } else {
    const int t_base = (warp - 28) * 2;
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int t = t_base + kk;
      if (t < Tc) {
        const float4 qt =
            *reinterpret_cast<const float4*>(&smem.q[t][lane * 4]);
        const float4 kt =
            *reinterpret_cast<const float4*>(&smem.k[t][lane * 4]);
        float dq =
            fmaf(qt.x, kt.x, fmaf(qt.y, kt.y, fmaf(qt.z, kt.z, qt.w * kt.w)));
#pragma unroll
        for (int s = 16; s > 0; s >>= 1)
          dq += __shfl_xor_sync(0xffffffffu, dq, s);
        if (lane == 0) {
          smem.W_qk[t][t] = dq;
          float pc = 1.0f;
          for (int j = 0; j <= t; ++j) pc *= smem.gb[j].x;
          smem.P_cum[t] = pc;
        }
      }
      if (t < R0 && lane == 0) {
        float rpc = 1.0f;
        for (int j = 0; j <= t; ++j) rpc *= smem.rgb[j].x;
        smem.rP_cum[t] = rpc;
        float wu = 1.0f;
        for (int j = t + 1; j < R0; ++j) wu *= smem.rgb[j].x;
        smem.rW_upd[t] = wu;
        if (t == R0 - 1) smem.rG_tot = rpc;
      }
    }
  }
  __syncthreads();

  const int ckt_n = p.ckt ? __ldg(p.ckt + n) : -1;
  const int cks_n = p.ckt ? __ldg(p.cks + n) : -1;

  // ---- replay commit (closed-form WY) -----------------------------------
  if (R0 > 0) {
#pragma unroll 1
    for (int t = 0; t < R0; ++t) {
      const float4 rkt =
          *reinterpret_cast<const float4*>(&smem.rk[t][lane * 4]);
      const float d0 = fmaf(
          st0.x, rkt.x, fmaf(st0.y, rkt.y, fmaf(st0.z, rkt.z, st0.w * rkt.w)));
      const float d1 = fmaf(
          st1.x, rkt.x, fmaf(st1.y, rkt.y, fmaf(st1.z, rkt.z, st1.w * rkt.w)));
      const float d2 = fmaf(
          st2.x, rkt.x, fmaf(st2.y, rkt.y, fmaf(st2.z, rkt.z, st2.w * rkt.w)));
      const float d3 = fmaf(
          st3.x, rkt.x, fmaf(st3.y, rkt.y, fmaf(st3.z, rkt.z, st3.w * rkt.w)));
      const float dj = u55_reduce4_packed(d0, d1, d2, d3, lane);
      if (lane < 4) {
        float acc = smem.rv[t][row0 + lane] - smem.rP_cum[t] * dj;
#pragma unroll 1
        for (int m = 0; m < t; ++m) {
          acc = fmaf(-smem.rW_kk[t][m], smem.u[m][row0 + lane], acc);
        }
        smem.u[t][row0 + lane] = acc * smem.rgb[t].y;
      }
    }
    __syncwarp();
    const float rG = smem.rG_tot;
    st0.x *= rG;
    st0.y *= rG;
    st0.z *= rG;
    st0.w *= rG;
    st1.x *= rG;
    st1.y *= rG;
    st1.z *= rG;
    st1.w *= rG;
    st2.x *= rG;
    st2.y *= rG;
    st2.z *= rG;
    st2.w *= rG;
    st3.x *= rG;
    st3.y *= rG;
    st3.z *= rG;
    st3.w *= rG;
#pragma unroll 1
    for (int m = 0; m < R0; ++m) {
      const float4 rkm =
          *reinterpret_cast<const float4*>(&smem.rk[m][lane * 4]);
      const float wm = smem.rW_upd[m];
      const float c0 = wm * smem.u[m][row0 + 0];
      const float c1 = wm * smem.u[m][row0 + 1];
      const float c2 = wm * smem.u[m][row0 + 2];
      const float c3 = wm * smem.u[m][row0 + 3];
      st0.x = fmaf(c0, rkm.x, st0.x);
      st0.y = fmaf(c0, rkm.y, st0.y);
      st0.z = fmaf(c0, rkm.z, st0.z);
      st0.w = fmaf(c0, rkm.w, st0.w);
      st1.x = fmaf(c1, rkm.x, st1.x);
      st1.y = fmaf(c1, rkm.y, st1.y);
      st1.z = fmaf(c1, rkm.z, st1.z);
      st1.w = fmaf(c1, rkm.w, st1.w);
      st2.x = fmaf(c2, rkm.x, st2.x);
      st2.y = fmaf(c2, rkm.y, st2.y);
      st2.z = fmaf(c2, rkm.z, st2.z);
      st2.w = fmaf(c2, rkm.w, st2.w);
      st3.x = fmaf(c3, rkm.x, st3.x);
      st3.y = fmaf(c3, rkm.y, st3.y);
      st3.z = fmaf(c3, rkm.z, st3.z);
      st3.w = fmaf(c3, rkm.w, st3.w);
    }
    stcs_f4(
        reinterpret_cast<float4*>(p.state + slot0 * p.s_state + st_row_off) +
            lane,
        st0);
    stcs_f4(
        reinterpret_cast<float4*>(p.state + slot0 * p.s_state + st_row_off) +
            32 + lane,
        st1);
    stcs_f4(
        reinterpret_cast<float4*>(p.state + slot0 * p.s_state + st_row_off) +
            64 + lane,
        st2);
    stcs_f4(
        reinterpret_cast<float4*>(p.state + slot0 * p.s_state + st_row_off) +
            96 + lane,
        st3);
    if (ckt_n < 0 && cks_n >= 0) {
      stcs_f4(
          reinterpret_cast<float4*>(p.state + cks_n * p.s_state + st_row_off) +
              lane,
          st0);
      stcs_f4(
          reinterpret_cast<float4*>(p.state + cks_n * p.s_state + st_row_off) +
              32 + lane,
          st1);
      stcs_f4(
          reinterpret_cast<float4*>(p.state + cks_n * p.s_state + st_row_off) +
              64 + lane,
          st2);
      stcs_f4(
          reinterpret_cast<float4*>(p.state + cks_n * p.s_state + st_row_off) +
              96 + lane,
          st3);
    }
  }

  // ---- verify (full WY, no state update) --------------------------------
  if (Tc > 0) {
#pragma unroll 1
    for (int t = 0; t < Tc; ++t) {
      const float4 kt = *reinterpret_cast<const float4*>(&smem.k[t][lane * 4]);
      const float4 qt = *reinterpret_cast<const float4*>(&smem.q[t][lane * 4]);
      const float dk0 =
          fmaf(st0.x, kt.x, fmaf(st0.y, kt.y, fmaf(st0.z, kt.z, st0.w * kt.w)));
      const float dk1 =
          fmaf(st1.x, kt.x, fmaf(st1.y, kt.y, fmaf(st1.z, kt.z, st1.w * kt.w)));
      const float dk2 =
          fmaf(st2.x, kt.x, fmaf(st2.y, kt.y, fmaf(st2.z, kt.z, st2.w * kt.w)));
      const float dk3 =
          fmaf(st3.x, kt.x, fmaf(st3.y, kt.y, fmaf(st3.z, kt.z, st3.w * kt.w)));
      const float dq0 =
          fmaf(st0.x, qt.x, fmaf(st0.y, qt.y, fmaf(st0.z, qt.z, st0.w * qt.w)));
      const float dq1 =
          fmaf(st1.x, qt.x, fmaf(st1.y, qt.y, fmaf(st1.z, qt.z, st1.w * qt.w)));
      const float dq2 =
          fmaf(st2.x, qt.x, fmaf(st2.y, qt.y, fmaf(st2.z, qt.z, st2.w * qt.w)));
      const float dq3 =
          fmaf(st3.x, qt.x, fmaf(st3.y, qt.y, fmaf(st3.z, qt.z, st3.w * qt.w)));
      const float red =
          u55_reduce8_packed(dk0, dk1, dk2, dk3, dq0, dq1, dq2, dq3, lane);
      const float dqj = __shfl_xor_sync(0xffffffffu, red, 4);
      if (lane < 4) {
        const float pt = smem.P_cum[t];
        float acc_u = smem.v[t][row0 + lane] - pt * red;
#pragma unroll 1
        for (int m = 0; m < t; ++m) {
          acc_u = fmaf(-smem.W_kk[t][m], smem.u[m][row0 + lane], acc_u);
        }
        const float ut = acc_u * smem.gb[t].y;
        smem.u[t][row0 + lane] = ut;
        float acc_o = pt * dqj;
#pragma unroll 1
        for (int m = 0; m <= t; ++m) {
          acc_o = fmaf(smem.W_qk[t][m], smem.u[m][row0 + lane], acc_o);
        }
        smem.o_h[t][row0 + lane] = __float2half_rn(acc_o);
      }
    }
  }

  // ---- checkpoint: exact rank-(ckt_n + 1) state --------------------------
  if (__builtin_expect(
          p.ckt != nullptr && cks_n >= 0 && ckt_n >= 0 && ckt_n < Tc, 0)) {
    __syncwarp();
    const int ck = ckt_n;
    const float pc = smem.P_cum[ck];
    st0.x *= pc;
    st0.y *= pc;
    st0.z *= pc;
    st0.w *= pc;
    st1.x *= pc;
    st1.y *= pc;
    st1.z *= pc;
    st1.w *= pc;
    st2.x *= pc;
    st2.y *= pc;
    st2.z *= pc;
    st2.w *= pc;
    st3.x *= pc;
    st3.y *= pc;
    st3.z *= pc;
    st3.w *= pc;
    float gp = 1.0f;
#pragma unroll 1
    for (int m = ck; m >= 0; --m) {
      if (m < ck) gp *= smem.gb[m + 1].x;
      const float4 km = *reinterpret_cast<const float4*>(&smem.k[m][lane * 4]);
      const float u0 = smem.u[m][row0 + 0];
      const float u1 = smem.u[m][row0 + 1];
      const float u2 = smem.u[m][row0 + 2];
      const float u3 = smem.u[m][row0 + 3];
      st0.x = fmaf(gp * u0, km.x, st0.x);
      st0.y = fmaf(gp * u0, km.y, st0.y);
      st0.z = fmaf(gp * u0, km.z, st0.z);
      st0.w = fmaf(gp * u0, km.w, st0.w);
      st1.x = fmaf(gp * u1, km.x, st1.x);
      st1.y = fmaf(gp * u1, km.y, st1.y);
      st1.z = fmaf(gp * u1, km.z, st1.z);
      st1.w = fmaf(gp * u1, km.w, st1.w);
      st2.x = fmaf(gp * u2, km.x, st2.x);
      st2.y = fmaf(gp * u2, km.y, st2.y);
      st2.z = fmaf(gp * u2, km.z, st2.z);
      st2.w = fmaf(gp * u2, km.w, st2.w);
      st3.x = fmaf(gp * u3, km.x, st3.x);
      st3.y = fmaf(gp * u3, km.y, st3.y);
      st3.z = fmaf(gp * u3, km.z, st3.z);
      st3.w = fmaf(gp * u3, km.w, st3.w);
    }
    stcs_f4(
        reinterpret_cast<float4*>(p.state + cks_n * p.s_state + st_row_off) +
            lane,
        st0);
    stcs_f4(
        reinterpret_cast<float4*>(p.state + cks_n * p.s_state + st_row_off) +
            32 + lane,
        st1);
    stcs_f4(
        reinterpret_cast<float4*>(p.state + cks_n * p.s_state + st_row_off) +
            64 + lane,
        st2);
    stcs_f4(
        reinterpret_cast<float4*>(p.state + cks_n * p.s_state + st_row_off) +
            96 + lane,
        st3);
  }

  __syncthreads();

  // ---- epilogue: in-SMEM gated RMSNorm ----------------------------------
  if (warp < Tc) {
    float w0, w1, w2, w3;
    if (p.norm_w_f32) {
      const float4 wv = __ldg(reinterpret_cast<const float4*>(p.norm_w) + lane);
      w0 = wv.x;
      w1 = wv.y;
      w2 = wv.z;
      w3 = wv.w;
    } else {
      const uint2 wv = __ldg(reinterpret_cast<const uint2*>(p.norm_w) + lane);
      const half2 w01 = *reinterpret_cast<const half2*>(&wv.x);
      const half2 w23 = *reinterpret_cast<const half2*>(&wv.y);
      w0 = __low2float(w01);
      w1 = __high2float(w01);
      w2 = __low2float(w23);
      w3 = __high2float(w23);
    }
    const bool is_sigmoid = p.norm_eps < 0.0f;
    const float eps = is_sigmoid ? -p.norm_eps : p.norm_eps;
    const uint2 xv = *reinterpret_cast<const uint2*>(&smem.o_h[warp][lane * 4]);
    const long long o_off =
        ((long long)(bos + warp) * p.HV + hv) * KD + lane * 4;
    const long long z_off = (long long)(bos + warp) * p.z_row_stride +
                            (long long)hv * KD + lane * 4;
    const uint2 zv = __ldg(reinterpret_cast<const uint2*>(p.z + z_off));
    const half2 x01 = *reinterpret_cast<const half2*>(&xv.x);
    const half2 x23 = *reinterpret_cast<const half2*>(&xv.y);
    const float x0 = __low2float(x01), x1 = __high2float(x01);
    const float x2 = __low2float(x23), x3 = __high2float(x23);
    float sq = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3)));
    const half2 z01 = *reinterpret_cast<const half2*>(&zv.x);
    const half2 z23 = *reinterpret_cast<const half2*>(&zv.y);
    const float z0 = __low2float(z01), z1 = __high2float(z01);
    const float z2 = __low2float(z23), z3 = __high2float(z23);
    const float e0 = __fadd_rn(1.0f, __expf(-z0));
    const float e1 = __fadd_rn(1.0f, __expf(-z1));
    const float e2 = __fadd_rn(1.0f, __expf(-z2));
    const float e3 = __fadd_rn(1.0f, __expf(-z3));
    const float g0 = __fdividef(is_sigmoid ? 1.0f : z0, e0);
    const float g1 = __fdividef(is_sigmoid ? 1.0f : z1, e1);
    const float g2 = __fdividef(is_sigmoid ? 1.0f : z2, e2);
    const float g3 = __fdividef(is_sigmoid ? 1.0f : z3, e3);
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, s);
    const float rstd = rsqrtf(fmaf(sq, 1.0f / 128.0f, eps));
    const float y0 = (x0 * rstd) * (w0 * g0);
    const float y1 = (x1 * rstd) * (w1 * g1);
    const float y2 = (x2 * rstd) * (w2 * g2);
    const float y3 = (x3 * rstd) * (w3 * g3);
    const half2 o01 = __floats2half2_rn(y0, y1);
    const half2 o23 = __floats2half2_rn(y2, y3);
    uint2 ov;
    ov.x = *reinterpret_cast<const unsigned*>(&o01);
    ov.y = *reinterpret_cast<const unsigned*>(&o23);
    *reinterpret_cast<uint2*>(p.o + o_off) = ov;
  }

  // ---- shared Q/K conv_state writeback (overlapped on idle warps 8..15) --
  if constexpr (FusedConv) {
    if (conv_ok && smem.is_last_conv && tid >= 256 && tid < 512) {
      const int idx = tid - 256;
      const int seg = idx >> 7;
      const int cl = idx & 127;
      const int ch = (seg == 0) ? (h * KD + cl) : ((p.H + h) * KD + cl);
      half* base = p.conv_state + (long long)slot0 * p.conv_st_seq_s +
                   (long long)ch * p.conv_st_dim_s;
      const half c1 = smem.qk_conv_wb[0][idx];
      const half c2 = smem.qk_conv_wb[1][idx];
      if (p.conv_st_tok_s == 1 &&
          ((reinterpret_cast<uintptr_t>(base) & 3u) == 0)) {
        *reinterpret_cast<half2*>(base) = __halves2half2(c1, c2);
      } else {
        base[0 * p.conv_st_tok_s] = c1;
        base[1 * p.conv_st_tok_s] = c2;
      }
      if (0 < Tc) base[(2 + 0) * p.conv_st_tok_s] = smem.qk_conv_wb[2][idx];
      if (1 < Tc) base[(2 + 1) * p.conv_st_tok_s] = smem.qk_conv_wb[3][idx];
      if (2 < Tc) base[(2 + 2) * p.conv_st_tok_s] = smem.qk_conv_wb[4][idx];
      if (3 < Tc) base[(2 + 3) * p.conv_st_tok_s] = smem.qk_conv_wb[5][idx];
      if (4 < Tc) base[(2 + 4) * p.conv_st_tok_s] = smem.qk_conv_wb[6][idx];
      if (5 < Tc) base[(2 + 5) * p.conv_st_tok_s] = smem.qk_conv_wb[7][idx];
      if (6 < Tc) base[(2 + 6) * p.conv_st_tok_s] = smem.qk_conv_wb[8][idx];
      if (7 < Tc) base[(2 + 7) * p.conv_st_tok_s] = smem.qk_conv_wb[9][idx];
    }
  }

  if (!p.rmap) round_done(p);
}
}  // namespace

template <bool FusedNorm, bool FusedConv = false>
static void sm70_gdn_verify_impl(
    torch::Tensor qkv, torch::Tensor a, torch::Tensor b, torch::Tensor A_log,
    torch::Tensor dt_bias, torch::Tensor state, torch::Tensor o,
    torch::Tensor cu, torch::Tensor idx, std::optional<torch::Tensor> nacc,
    int64_t H, int64_t HV, double scale, int64_t cfg,
    std::optional<torch::Tensor> rbuf, std::optional<torch::Tensor> rn,
    std::optional<torch::Tensor> ctr, int64_t tmax,
    std::optional<torch::Tensor> rmap, std::optional<torch::Tensor> ckt,
    std::optional<torch::Tensor> cks,
    std::optional<torch::Tensor> z = std::nullopt,
    std::optional<torch::Tensor> norm_w = std::nullopt, double norm_eps = 1e-6,
    std::optional<torch::Tensor> conv_state = std::nullopt,
    std::optional<torch::Tensor> conv_w = std::nullopt,
    std::optional<torch::Tensor> conv_acc = std::nullopt) {
  const c10::cuda::CUDAGuard guard(qkv.device());
  const bool replay = rbuf.has_value();
  const int max_t = replay ? REPLAY_TMAX : TMAX;
  TORCH_CHECK(tmax >= 1 && tmax <= max_t);
  TORCH_CHECK(state.dtype() == torch::kFloat32 && state.size(-1) == KD &&
              state.size(-2) == KD);
  TORCH_CHECK(qkv.stride(1) == 1 && qkv.dtype() == torch::kHalf &&
                  qkv.stride(0) % 4 == 0 &&
                  reinterpret_cast<uintptr_t>(qkv.data_ptr()) % 8 == 0,
              "qkv must be fp16 with 8-byte aligned rows");
  const int N = cu.size(0) - 1;
  TORCH_CHECK(qkv.size(0) <= N * max_t);
  P p{};
  p.qkv = reinterpret_cast<const half*>(qkv.data_ptr());
  p.a = reinterpret_cast<const half*>(a.data_ptr());
  p.b = reinterpret_cast<const half*>(b.data_ptr());
  p.state = state.data_ptr<float>();
  p.o = reinterpret_cast<half*>(o.data_ptr());
  p.cu = cu.data_ptr<int>();
  p.idx = idx.data_ptr<int>();
  p.nacc = nacc ? nacc->data_ptr<int>() : nullptr;
  p.s_state = state.stride(0);
  p.num_slots = static_cast<int>(state.size(0));
  p.s_idx = idx.dim() == 2 ? idx.stride(0) : 1;
  p.qkv_stride = qkv.stride(0);
  p.H = H;
  p.HV = HV;
  auto pow2_shift = [](int64_t v) -> int {
    if (v <= 0 || (v & (v - 1)) != 0) return -1;
    int s = 0;
    while ((int64_t(1) << s) < v) ++s;
    return s;
  };
  p.hv_shift = pow2_shift(HV);
  p.gqa_shift = (H > 0 && (HV % H) == 0) ? pow2_shift(HV / H) : -1;
  p.scale = static_cast<float>(scale);
  p.lda = a.dim() == 2 ? a.stride(0) : HV;
  p.ldb = b.dim() == 2 ? b.stride(0) : HV;
  TORCH_CHECK(a.stride(-1) == 1 && b.stride(-1) == 1,
              "a/b must be unit-stride in the head dim");
  if constexpr (FusedNorm) {
    TORCH_CHECK(z.has_value() && norm_w.has_value());
    TORCH_CHECK(z->dim() == 3 && z->dtype() == torch::kHalf &&
                    z->size(1) == HV && z->size(2) == KD && z->stride(2) == 1 &&
                    z->stride(1) == KD && z->stride(0) % 4 == 0 &&
                    reinterpret_cast<uintptr_t>(z->data_ptr()) % 8 == 0,
                "z must be fp16 [T, HV, 128] with 8-byte aligned rows");
    TORCH_CHECK(norm_w->dim() == 1 && norm_w->size(0) == KD &&
                norm_w->is_contiguous() &&
                (norm_w->dtype() == torch::kFloat32 ||
                 norm_w->dtype() == torch::kHalf));
    p.z = reinterpret_cast<const half*>(z->data_ptr());
    p.z_row_stride = z->stride(0);
    p.norm_w = norm_w->data_ptr();
    p.norm_w_f32 = (norm_w->dtype() == torch::kFloat32);
    p.norm_eps = static_cast<float>(norm_eps);
    TORCH_CHECK(N * HV <= kMaxFusedNormHeads,
                "Fused GDN verify norm exceeds static head counter capacity");
  }
  if constexpr (FusedConv) {
    TORCH_CHECK(replay && conv_state.has_value() && conv_w.has_value() &&
                conv_acc.has_value());
    TORCH_CHECK(conv_state->dtype() == torch::kHalf &&
                conv_w->dtype() == torch::kHalf &&
                conv_acc->dtype() == torch::kInt32);
    TORCH_CHECK(conv_state->dim() == 3 &&
                conv_state->size(1) == (2 * H + HV) * KD &&
                conv_w->dim() == 2 && conv_w->size(0) == (2 * H + HV) * KD &&
                conv_w->size(1) == 4 && conv_acc->is_contiguous() &&
                conv_acc->numel() >= N);
    TORCH_CHECK(N * H <= kMaxFusedNormHeads,
                "Fused GDN conv exceeds static key-head counter capacity");
    p.conv_state = reinterpret_cast<half*>(conv_state->data_ptr());
    p.conv_w = reinterpret_cast<const half*>(conv_w->data_ptr());
    p.conv_acc = conv_acc->data_ptr<int>();
    p.conv_state_len = static_cast<int>(conv_state->size(2));
    p.conv_w_rs = static_cast<int>(conv_w->stride(0));
    p.conv_w_cs = static_cast<int>(conv_w->stride(1));
    p.conv_st_seq_s = conv_state->stride(0);
    p.conv_st_dim_s = conv_state->stride(1);
    p.conv_st_tok_s = conv_state->stride(2);
  }
  if (replay) {
    TORCH_CHECK(rn && (ctr || rmap) && rbuf->dtype() == torch::kFloat32);
    p.rbuf = rbuf->data_ptr<float>();
    p.rn = rn->data_ptr<int>();
    p.ctr = ctr ? reinterpret_cast<unsigned*>(ctr->data_ptr<int>()) : nullptr;
    const long long seq = (long long)REPLAY_TMAX * (H * KD + HV * KD + HV * 2);
    p.nmax = static_cast<int>(rbuf->numel() / (2 * seq));
    TORCH_CHECK(rmap || p.nmax >= N, "replay buffer too small");
    if (rmap) {
      TORCH_CHECK(rmap->dtype() == torch::kInt32 && rmap->numel() >= N);
      p.rmap = rmap->data_ptr<int>();
    }
    TORCH_CHECK(ckt.has_value() == cks.has_value());
    if (ckt) {
      TORCH_CHECK(ckt->dtype() == torch::kInt32 &&
                  cks->dtype() == torch::kInt32 && ckt->numel() >= N &&
                  cks->numel() >= N);
      p.ckt = ckt->data_ptr<int>();
      p.cks = cks->data_ptr<int>();
    }
  }
  auto stream = at::cuda::getCurrentCUDAStream();
  if constexpr (FusedNorm) {
    const bool use_wy_1cta = (FusedConv || replay) && (cfg == 1) &&
                             (tmax <= 8) && (N * HV >= 32) && (HV >= H) &&
                             (HV % H == 0) &&
                             (!FusedConv || (N * H <= kMaxFusedNormHeads));
    if (use_wy_1cta) {
      const dim3 u55_grid(1, N * HV, 1);
      if (A_log.dtype() == torch::kFloat32 &&
          dt_bias.dtype() == torch::kFloat32) {
        gdn_verify_u55_wy_1cta_kernel<float, float, FusedConv>
            <<<u55_grid, 1024, 0, stream>>>(p, A_log.data_ptr<float>(),
                                            dt_bias.data_ptr<float>());
      } else if (A_log.dtype() == torch::kFloat32 &&
                 dt_bias.dtype() == torch::kHalf) {
        gdn_verify_u55_wy_1cta_kernel<float, half, FusedConv>
            <<<u55_grid, 1024, 0, stream>>>(
                p, A_log.data_ptr<float>(),
                reinterpret_cast<const half*>(dt_bias.data_ptr()));
      } else if (A_log.dtype() == torch::kHalf &&
                 dt_bias.dtype() == torch::kHalf) {
        gdn_verify_u55_wy_1cta_kernel<half, half, FusedConv>
            <<<u55_grid, 1024, 0, stream>>>(
                p, reinterpret_cast<const half*>(A_log.data_ptr()),
                reinterpret_cast<const half*>(dt_bias.data_ptr()));
      } else {
        TORCH_CHECK(false, "A_log/dt_bias dtypes");
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
  }
  auto go3 = [&](auto wr, auto rp, auto tt) {
    constexpr int W = decltype(wr)::first_type::value,
                  R = decltype(wr)::second_type::value;
    constexpr bool RP = decltype(rp)::value;
    constexpr int TTV = decltype(tt)::value;
    const dim3 grid(KD / (W * R), N * HV);
    if (A_log.dtype() == torch::kFloat32 && dt_bias.dtype() == torch::kFloat32)
      gdn_verify<float, float, W, R, RP, TTV, FusedNorm, FusedConv>
          <<<grid, W * 32, 0, stream>>>(p, A_log.data_ptr<float>(),
                                        dt_bias.data_ptr<float>());
    else if (A_log.dtype() == torch::kFloat32 &&
             dt_bias.dtype() == torch::kHalf)
      gdn_verify<float, half, W, R, RP, TTV, FusedNorm, FusedConv>
          <<<grid, W * 32, 0, stream>>>(
              p, A_log.data_ptr<float>(),
              reinterpret_cast<const half*>(dt_bias.data_ptr()));
    else if (A_log.dtype() == torch::kHalf && dt_bias.dtype() == torch::kHalf)
      gdn_verify<half, half, W, R, RP, TTV, FusedNorm, FusedConv>
          <<<grid, W * 32, 0, stream>>>(
              p, reinterpret_cast<const half*>(A_log.data_ptr()),
              reinterpret_cast<const half*>(dt_bias.data_ptr()));
    else
      TORCH_CHECK(false, "A_log/dt_bias dtypes");
  };
  auto go2 = [&](auto wr, auto rp) {
    if constexpr (decltype(rp)::value) {
      if (tmax <= 5)
        go3(wr, rp, std::integral_constant<int, 5>{});
      else
        go3(wr, rp, std::integral_constant<int, 8>{});
    } else {
      if (tmax <= 5)
        go3(wr, rp, std::integral_constant<int, 5>{});
      else if (tmax <= 8)
        go3(wr, rp, std::integral_constant<int, 8>{});
      else
        go3(wr, rp, std::integral_constant<int, 16>{});
    }
  };
  auto go = [&](auto wr) {
    if constexpr (FusedConv) {
      go2(wr, std::true_type{});
    } else if (replay) {
      go2(wr, std::true_type{});
    } else {
      go2(wr, std::false_type{});
    }
  };
  switch (cfg) {
    case 1:
      if (HV <= 8 || (N == 1 && HV >= 12)) {
        // R=2, REG=64, STACK=0 (2-4 CTAs/SM = 160-320 CTAs/wave on 80-SM Volta,
        // USE_2STEP_16LANE = true): 1-wave 64 CTAs at B=1, 1-wave 128 CTAs at
        // B=2, and full 2-step 16-lane WY recurrence across B=1..8 without
        // dropping to the 1-CTA/SM 1-step serial R=4 fallback.
        go(std::pair<std::integral_constant<int, 8>,
                     std::integral_constant<int, 2>>{});
      } else {
        go(std::pair<std::integral_constant<int, 8>,
                     std::integral_constant<int, 4>>{});
      }
      break;
    case 2:
      go(std::pair<std::integral_constant<int, 8>,
                   std::integral_constant<int, 1>>{});
      break;
    case 3:
      go(std::pair<std::integral_constant<int, 8>,
                   std::integral_constant<int, 4>>{});
      break;
    default:
      TORCH_CHECK(false, "cfg");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm70_gdn_verify_out(torch::Tensor qkv, torch::Tensor a, torch::Tensor b,
                         torch::Tensor A_log, torch::Tensor dt_bias,
                         torch::Tensor state, torch::Tensor o, torch::Tensor cu,
                         torch::Tensor idx, std::optional<torch::Tensor> nacc,
                         int64_t H, int64_t HV, double scale, int64_t cfg,
                         std::optional<torch::Tensor> rbuf,
                         std::optional<torch::Tensor> rn,
                         std::optional<torch::Tensor> ctr, int64_t tmax,
                         std::optional<torch::Tensor> rmap,
                         std::optional<torch::Tensor> ckt,
                         std::optional<torch::Tensor> cks) {
  sm70_gdn_verify_impl<false>(qkv, a, b, A_log, dt_bias, state, o, cu, idx,
                              nacc, H, HV, scale, cfg, rbuf, rn, ctr, tmax,
                              rmap, ckt, cks);
}

void sm70_gdn_verify_gated_norm_out(
    torch::Tensor qkv, torch::Tensor a, torch::Tensor b, torch::Tensor A_log,
    torch::Tensor dt_bias, torch::Tensor state, torch::Tensor o,
    torch::Tensor cu, torch::Tensor idx, std::optional<torch::Tensor> nacc,
    int64_t H, int64_t HV, double scale, int64_t cfg,
    std::optional<torch::Tensor> rbuf, std::optional<torch::Tensor> rn,
    std::optional<torch::Tensor> ctr, int64_t tmax,
    std::optional<torch::Tensor> rmap, std::optional<torch::Tensor> ckt,
    std::optional<torch::Tensor> cks, torch::Tensor z, torch::Tensor norm_w,
    double norm_eps) {
  sm70_gdn_verify_impl<true, false>(qkv, a, b, A_log, dt_bias, state, o, cu,
                                    idx, nacc, H, HV, scale, cfg, rbuf, rn, ctr,
                                    tmax, rmap, ckt, cks, z, norm_w, norm_eps);
}

void sm70_gdn_verify_conv_gated_norm_out(
    torch::Tensor qkv, torch::Tensor a, torch::Tensor b, torch::Tensor A_log,
    torch::Tensor dt_bias, torch::Tensor state, torch::Tensor o,
    torch::Tensor cu, torch::Tensor idx, std::optional<torch::Tensor> nacc,
    int64_t H, int64_t HV, double scale, int64_t cfg,
    std::optional<torch::Tensor> rbuf, std::optional<torch::Tensor> rn,
    std::optional<torch::Tensor> ctr, int64_t tmax,
    std::optional<torch::Tensor> rmap, std::optional<torch::Tensor> ckt,
    std::optional<torch::Tensor> cks, torch::Tensor z, torch::Tensor norm_w,
    double norm_eps, torch::Tensor conv_state, torch::Tensor conv_w,
    torch::Tensor conv_acc) {
  sm70_gdn_verify_impl<true, true>(qkv, a, b, A_log, dt_bias, state, o, cu, idx,
                                   nacc, H, HV, scale, cfg, rbuf, rn, ctr, tmax,
                                   rmap, ckt, cks, z, norm_w, norm_eps,
                                   conv_state, conv_w, conv_acc);
}

namespace {
template <typename WeightT, int WarpsPerBlock>
__global__ __launch_bounds__(
    WarpsPerBlock * 32,
    WarpsPerBlock == 1
        ? 16
        : 8) void sm70_gdn_rmsnorm_gated_128_kernel(const half* __restrict__ x,
                                                    const half* __restrict__ z,
                                                    const WeightT* __restrict__ w,
                                                    half* __restrict__ out,
                                                    int num_tokens,
                                                    int num_heads,
                                                    long long z_row_stride,
                                                    float eps) {
  const int warp_global = blockIdx.x * WarpsPerBlock + (threadIdx.x >> 5);
  const int total_heads = num_tokens * num_heads;
  if (warp_global >= total_heads) return;
  const int lane = threadIdx.x & 31;
  const int tok = warp_global / num_heads;
  const int head = warp_global - tok * num_heads;
  const long long x_off = static_cast<long long>(warp_global) * 128 + lane * 4;
  const long long z_off = static_cast<long long>(tok) * z_row_stride +
                          static_cast<long long>(head) * 128 + lane * 4;
  const uint2 xv = *reinterpret_cast<const uint2*>(x + x_off);
  const uint2 zv = *reinterpret_cast<const uint2*>(z + z_off);
  const half2 x01 = *reinterpret_cast<const half2*>(&xv.x);
  const half2 x23 = *reinterpret_cast<const half2*>(&xv.y);
  const half2 z01 = *reinterpret_cast<const half2*>(&zv.x);
  const half2 z23 = *reinterpret_cast<const half2*>(&zv.y);
  const float x0 = __low2float(x01), x1 = __high2float(x01);
  const float x2 = __low2float(x23), x3 = __high2float(x23);
  const float z0 = __low2float(z01), z1 = __high2float(z01);
  const float z2 = __low2float(z23), z3 = __high2float(z23);
  float w0, w1, w2, w3;
  if constexpr (std::is_same_v<WeightT, float>) {
    const float4 w4 = __ldg(reinterpret_cast<const float4*>(w + lane * 4));
    w0 = w4.x;
    w1 = w4.y;
    w2 = w4.z;
    w3 = w4.w;
  } else {
    const uint2 wv = __ldg(reinterpret_cast<const uint2*>(w + lane * 4));
    const half2 w01 = *reinterpret_cast<const half2*>(&wv.x);
    const half2 w23 = *reinterpret_cast<const half2*>(&wv.y);
    w0 = __low2float(w01);
    w1 = __high2float(w01);
    w2 = __low2float(w23);
    w3 = __high2float(w23);
  }
  // Match sm70_rmsnorm_gated_exact_out (ATen vector4) bit-for-bit:
  // separate squares, left-to-right __fadd_rn, descending __shfl_down_sync,
  // native expf/div, and exact pointwise FP32 rounding boundaries.
  float sq = 0.0f;
  sq = __fadd_rn(sq, __fmul_rn(x0, x0));
  sq = __fadd_rn(sq, __fmul_rn(x1, x1));
  sq = __fadd_rn(sq, __fmul_rn(x2, x2));
  sq = __fadd_rn(sq, __fmul_rn(x3, x3));
#pragma unroll
  for (int s = 16; s > 0; s >>= 1) {
    sq = __fadd_rn(sq, __shfl_down_sync(0xffffffffu, sq, s));
  }
  sq = __shfl_sync(0xffffffffu, sq, 0);
  const float mean = __fmul_rn(sq, 1.0f / 128.0f);
  const float rstd = rsqrtf(__fadd_rn(mean, eps));
  const float y0 = __fmul_rn(__fmul_rn(__fmul_rn(x0, rstd), w0),
                             z0 / __fadd_rn(1.0f, expf(-z0)));
  const float y1 = __fmul_rn(__fmul_rn(__fmul_rn(x1, rstd), w1),
                             z1 / __fadd_rn(1.0f, expf(-z1)));
  const float y2 = __fmul_rn(__fmul_rn(__fmul_rn(x2, rstd), w2),
                             z2 / __fadd_rn(1.0f, expf(-z2)));
  const float y3 = __fmul_rn(__fmul_rn(__fmul_rn(x3, rstd), w3),
                             z3 / __fadd_rn(1.0f, expf(-z3)));
  const half2 o01 = __floats2half2_rn(y0, y1);
  const half2 o23 = __floats2half2_rn(y2, y3);
  uint2 ov;
  ov.x = *reinterpret_cast<const unsigned*>(&o01);
  ov.y = *reinterpret_cast<const unsigned*>(&o23);
  *reinterpret_cast<uint2*>(out + x_off) = ov;
}

// Native SM70 CUDA speculative causal-conv1d (width=4, SiLU, varlen, in-place
// strided QKV) + core_out zeroing. Bit-exact with Triton
// _causal_conv1d_update_kernel (FP16 product -> FP32 accumulate -> acc / (1 +
// exp(-acc))), zero local memory.
template <int BlockThreads>
__global__
__launch_bounds__(BlockThreads, BlockThreads == 32 ? 32 : 16) void sm70_gdn_causal_conv1d_spec_w4_kernel(
    half* __restrict__ qkv, const half* __restrict__ weight,
    half* __restrict__ conv_state, const int* __restrict__ state_indices,
    const int* __restrict__ accepted, const int* __restrict__ cu,
    half* __restrict__ core_out, int batch, int rows, int channels,
    int max_tokens, int num_cache_lines, int state_len, long long idx_stride,
    long long x_row_stride, int w_row_stride, int w_col_stride,
    long long st_seq_stride, long long st_dim_stride, long long st_tok_stride,
    int value_width) {
  const int seq = blockIdx.x;
  const int ch = blockIdx.y * BlockThreads + threadIdx.x;
  if (seq >= batch || ch >= channels) return;

  // Match _conv_gate_zero_kernel contract: zero core_out for all rows before
  // any pad/empty early return.
  if (ch < value_width) {
    const half zero_h = __float2half(0.0f);
    for (int t = 0; t < max_tokens; ++t) {
      core_out[static_cast<long long>(seq * max_tokens + t) * value_width +
               ch] = zero_h;
    }
  }

  const int slot = state_indices[static_cast<long long>(seq) * idx_stride];
  if (slot < 0 || slot >= num_cache_lines) return;
  const int bos = cu[seq];
  const int eos = cu[seq + 1];
  const int seqlen = eos - bos;
  if (bos < 0 || eos > rows || seqlen <= 0 || seqlen > TMAX ||
      (2 + seqlen) > state_len)
    return;
  const int acc_off = accepted[seq] - 1;
  if (acc_off < 0 || (acc_off + 2) >= state_len) return;

  half* st_base = conv_state + static_cast<long long>(slot) * st_seq_stride +
                  static_cast<long long>(ch) * st_dim_stride;
  // Read initial 3 history columns at acc_off + {0, 1, 2}.
  half col0 = st_base[(acc_off + 0) * st_tok_stride];
  half col1 = st_base[(acc_off + 1) * st_tok_stride];
  half col2 = st_base[(acc_off + 2) * st_tok_stride];

  // Since state_len = max_tokens + 2, eff_state_len = seqlen + 2 and
  // keep_hist = eff_state_len - seqlen = 2: new_conv_state[0..1] = (col1, col2)
  // and new_conv_state[2..2+seqlen-1] = x_in[0..seqlen-1].
  st_base[0 * st_tok_stride] = col1;
  st_base[1 * st_tok_stride] = col2;

  // Load 4-tap conv weights.
  const half* w_base = weight + static_cast<long long>(ch) * w_row_stride;
  const half w0 = __ldg(w_base + 0 * w_col_stride);
  const half w1 = __ldg(w_base + 1 * w_col_stride);
  const half w2 = __ldg(w_base + 2 * w_col_stride);
  const half w3 = __ldg(w_base + 3 * w_col_stride);

  // Update conv_state[2..] and compute exact 4-tap conv + SiLU in-place.
  for (int t = 0; t < seqlen; ++t) {
    const long long row_off =
        static_cast<long long>(bos + t) * x_row_stride + ch;
    const half xt = qkv[row_off];
    st_base[(2 + t) * st_tok_stride] = xt;
    float acc = 0.0f;
    acc = __fadd_rn(acc, __half2float(__hmul(col0, w0)));
    acc = __fadd_rn(acc, __half2float(__hmul(col1, w1)));
    acc = __fadd_rn(acc, __half2float(__hmul(col2, w2)));
    acc = __fadd_rn(acc, __half2float(__hmul(xt, w3)));
    col0 = col1;
    col1 = col2;
    col2 = xt;
    // Match Triton tl.exp(-acc) (ex2.approx.f32) and div.full.f32 bit-for-bit.
    acc = __fdividef(acc, __fadd_rn(1.0f, __expf(-acc)));
    qkv[row_off] = __float2half_rn(acc);
  }
}
}  // namespace

void sm70_gdn_causal_conv1d_spec_out(torch::Tensor qkv, torch::Tensor weight,
                                     torch::Tensor conv_state,
                                     torch::Tensor state_indices,
                                     torch::Tensor accepted, torch::Tensor cu,
                                     torch::Tensor core_out) {
  const c10::cuda::CUDAGuard guard(qkv.device());
  const int rows = static_cast<int>(qkv.size(0));
  const int channels = static_cast<int>(qkv.size(1));
  const int batch = static_cast<int>(state_indices.numel());
  TORCH_CHECK(batch > 0 && rows % batch == 0);
  const int max_tokens = rows / batch;
  TORCH_CHECK(1 <= max_tokens && max_tokens <= TMAX && qkv.stride(1) == 1);
  TORCH_CHECK(qkv.dtype() == torch::kHalf && weight.dtype() == torch::kHalf &&
              conv_state.dtype() == torch::kHalf &&
              core_out.dtype() == torch::kHalf);
  TORCH_CHECK(state_indices.dtype() == torch::kInt32 &&
              accepted.dtype() == torch::kInt32 && cu.dtype() == torch::kInt32);
  TORCH_CHECK(weight.size(0) == channels && weight.size(1) == 4);
  TORCH_CHECK(core_out.is_contiguous());
  const int value_width = static_cast<int>(core_out.size(1) * core_out.size(2));
  const int num_cache_lines = static_cast<int>(conv_state.size(0));
  const int state_len = static_cast<int>(conv_state.size(2));
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (batch <= 2) {
    const dim3 grid(batch, (channels + 31) / 32);
    sm70_gdn_causal_conv1d_spec_w4_kernel<32><<<grid, 32, 0, stream>>>(
        reinterpret_cast<half*>(qkv.data_ptr()),
        reinterpret_cast<const half*>(weight.data_ptr()),
        reinterpret_cast<half*>(conv_state.data_ptr()),
        state_indices.data_ptr<int>(), accepted.data_ptr<int>(),
        cu.data_ptr<int>(), reinterpret_cast<half*>(core_out.data_ptr()), batch,
        rows, channels, max_tokens, num_cache_lines, state_len,
        state_indices.stride(0), qkv.stride(0),
        static_cast<int>(weight.stride(0)), static_cast<int>(weight.stride(1)),
        conv_state.stride(0), conv_state.stride(1), conv_state.stride(2),
        value_width);
  } else {
    const dim3 grid(batch, (channels + 63) / 64);
    sm70_gdn_causal_conv1d_spec_w4_kernel<64><<<grid, 64, 0, stream>>>(
        reinterpret_cast<half*>(qkv.data_ptr()),
        reinterpret_cast<const half*>(weight.data_ptr()),
        reinterpret_cast<half*>(conv_state.data_ptr()),
        state_indices.data_ptr<int>(), accepted.data_ptr<int>(),
        cu.data_ptr<int>(), reinterpret_cast<half*>(core_out.data_ptr()), batch,
        rows, channels, max_tokens, num_cache_lines, state_len,
        state_indices.stride(0), qkv.stride(0),
        static_cast<int>(weight.stride(0)), static_cast<int>(weight.stride(1)),
        conv_state.stride(0), conv_state.stride(1), conv_state.stride(2),
        value_width);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm70_gdn_rmsnorm_gated_out(torch::Tensor x, torch::Tensor z,
                                torch::Tensor weight, torch::Tensor out,
                                double eps) {
  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(x.dim() == 3 && z.dim() == 3 && out.dim() == 3);
  TORCH_CHECK(x.size(2) == 128 && z.sizes() == x.sizes() &&
              out.sizes() == x.sizes());
  TORCH_CHECK(x.dtype() == torch::kHalf && z.dtype() == torch::kHalf &&
              out.dtype() == torch::kHalf);
  TORCH_CHECK(x.is_contiguous() && out.is_contiguous() && z.stride(2) == 1 &&
              z.stride(1) == 128 && z.stride(0) % 4 == 0 &&
              reinterpret_cast<uintptr_t>(z.data_ptr()) % 8 == 0);
  TORCH_CHECK(weight.dim() == 1 && weight.size(0) == 128 &&
              weight.is_contiguous());
  const int num_tokens = static_cast<int>(x.size(0));
  const int num_heads = static_cast<int>(x.size(1));
  const int total_heads = num_tokens * num_heads;
  if (total_heads == 0) return;
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto* x_ptr = reinterpret_cast<const half*>(x.data_ptr());
  const auto* z_ptr = reinterpret_cast<const half*>(z.data_ptr());
  auto* out_ptr = reinterpret_cast<half*>(out.data_ptr());
  const long long z_row_stride = z.stride(0);
  const float eps_f = static_cast<float>(eps);
  if (total_heads <= 160) {
    if (weight.dtype() == torch::kFloat32) {
      sm70_gdn_rmsnorm_gated_128_kernel<float, 1>
          <<<total_heads, 32, 0, stream>>>(
              x_ptr, z_ptr, weight.data_ptr<float>(), out_ptr, num_tokens,
              num_heads, z_row_stride, eps_f);
    } else if (weight.dtype() == torch::kHalf) {
      sm70_gdn_rmsnorm_gated_128_kernel<half, 1>
          <<<total_heads, 32, 0, stream>>>(
              x_ptr, z_ptr, reinterpret_cast<const half*>(weight.data_ptr()),
              out_ptr, num_tokens, num_heads, z_row_stride, eps_f);
    } else {
      TORCH_CHECK(false,
                  "sm70_gdn_rmsnorm_gated_out weight must be fp16 or fp32");
    }
  } else {
    const int blocks = (total_heads + 3) / 4;
    if (weight.dtype() == torch::kFloat32) {
      sm70_gdn_rmsnorm_gated_128_kernel<float, 4><<<blocks, 128, 0, stream>>>(
          x_ptr, z_ptr, weight.data_ptr<float>(), out_ptr, num_tokens,
          num_heads, z_row_stride, eps_f);
    } else if (weight.dtype() == torch::kHalf) {
      sm70_gdn_rmsnorm_gated_128_kernel<half, 4><<<blocks, 128, 0, stream>>>(
          x_ptr, z_ptr, reinterpret_cast<const half*>(weight.data_ptr()),
          out_ptr, num_tokens, num_heads, z_row_stride, eps_f);
    } else {
      TORCH_CHECK(false,
                  "sm70_gdn_rmsnorm_gated_out weight must be fp16 or fp32");
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {
// Fused single-launch local top-1 + hot_ids remap for MTP draft head
// (replaces segments + merge + _remap_hot_pair_ids: 3 launches -> 1).
__global__ __launch_bounds__(512, 2) void sm70_mtp_hot_local_top1_kernel(
    float* __restrict__ pairs, const half* __restrict__ logits,
    const int* __restrict__ hot_ids, int hot_count) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const half* row_ptr = logits + static_cast<long long>(row) * hot_count;
  float best_val = -INFINITY;
  int best_idx = 0;
  const int vec_count = hot_count >> 2;
  const uint2* vptr = reinterpret_cast<const uint2*>(row_ptr);
  for (int vi = tid; vi < vec_count; vi += 512) {
    const uint2 raw = __ldg(vptr + vi);
    const half2 h01 = *reinterpret_cast<const half2*>(&raw.x);
    const half2 h23 = *reinterpret_cast<const half2*>(&raw.y);
    const float vals[4] = {__low2float(h01), __high2float(h01),
                           __low2float(h23), __high2float(h23)};
    const int base = vi << 2;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float v = vals[j];
      const int idx = base + j;
      if (v > best_val || (v == best_val && idx < best_idx)) {
        best_val = v;
        best_idx = idx;
      }
    }
  }
  for (int idx = (vec_count << 2) + tid; idx < hot_count; idx += 512) {
    const float v = __half2float(__ldg(row_ptr + idx));
    if (v > best_val || (v == best_val && idx < best_idx)) {
      best_val = v;
      best_idx = idx;
    }
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float ov = __shfl_down_sync(0xffffffffu, best_val, offset);
    const int oi = __shfl_down_sync(0xffffffffu, best_idx, offset);
    if (ov > best_val || (ov == best_val && oi < best_idx)) {
      best_val = ov;
      best_idx = oi;
    }
  }
  __shared__ float s_val[16];
  __shared__ int s_idx[16];
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) {
    s_val[warp] = best_val;
    s_idx[warp] = best_idx;
  }
  __syncthreads();
  if (warp == 0) {
    float bv = lane < 16 ? s_val[lane] : -INFINITY;
    int bi = lane < 16 ? s_idx[lane] : hot_count;
#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
      const float ov = __shfl_down_sync(0xffffffffu, bv, offset);
      const int oi = __shfl_down_sync(0xffffffffu, bi, offset);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      pairs[row * 2 + 0] = bv;
      pairs[row * 2 + 1] = static_cast<float>(hot_ids[bi]);
    }
  }
}
}  // namespace

void sm70_mtp_hot_local_top1_out(torch::Tensor pairs, torch::Tensor logits,
                                 torch::Tensor hot_ids) {
  const c10::cuda::CUDAGuard guard(logits.device());
  TORCH_CHECK(logits.dim() == 2 && logits.dtype() == torch::kHalf &&
              logits.is_contiguous());
  TORCH_CHECK(pairs.dim() == 2 && pairs.size(0) == logits.size(0) &&
              pairs.size(1) == 2 && pairs.dtype() == torch::kFloat32 &&
              pairs.is_contiguous());
  TORCH_CHECK(hot_ids.dim() == 1 && hot_ids.size(0) == logits.size(1) &&
              hot_ids.dtype() == torch::kInt32 && hot_ids.is_contiguous());
  const int rows = static_cast<int>(logits.size(0));
  const int hot_count = static_cast<int>(logits.size(1));
  if (rows == 0 || hot_count == 0) return;
  TORCH_CHECK(hot_count % 4 == 0 &&
                  reinterpret_cast<uintptr_t>(logits.data_ptr()) % 8 == 0,
              "sm70_mtp_hot_local_top1_out requires 8-byte aligned rows and "
              "hot_count % 4 == 0");
  const auto stream = at::cuda::getCurrentCUDAStream();
  sm70_mtp_hot_local_top1_kernel<<<rows, 512, 0, stream>>>(
      pairs.data_ptr<float>(), reinterpret_cast<const half*>(logits.data_ptr()),
      hot_ids.data_ptr<int>(), hot_count);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {
template <bool Pow2>
__global__ __launch_bounds__(1024, 2) void sm70_qsa_localize_dcp_kernel(
    const int32_t* __restrict__ src, int32_t* __restrict__ dst,
    int64_t src_stride, int64_t dst_stride, int width, int world, int rank,
    int interleave, int log2_inter, int log2_wi, int world_mask,
    int inter_mask) {
  const int row = blockIdx.x;
  const int t = threadIdx.x;
  const int warp = t >> 5;
  const int lane = t & 31;
  const int32_t* srow = src + row * src_stride;
  int32_t* drow = dst + row * dst_stride;
  __shared__ int s_wcnt[32];
  __shared__ int s_woff[32];
  __shared__ int s_chunk_total;

  int base_pos = 0;
  for (int base = 0; base < width; base += 1024) {
    const int c = base + t;
    const int tok = (c < width) ? __ldg(srow + c) : -1;
    bool owned = false;
    int local_tok = -1;
    if (tok >= 0) {
      if constexpr (Pow2) {
        owned = (((tok >> log2_inter) & world_mask) == rank);
        if (owned) {
          local_tok = ((tok >> log2_wi) << log2_inter) | (tok & inter_mask);
        }
      } else {
        owned = (((tok / interleave) % world) == rank);
        if (owned) {
          local_tok =
              (tok / (world * interleave)) * interleave + (tok % interleave);
        }
      }
    }
    const unsigned mask = __ballot_sync(0xffffffffu, owned);
    const int lane_off = __popc(mask & ((1u << lane) - 1u));
    if (lane == 0) s_wcnt[warp] = __popc(mask);
    __syncthreads();
    if (warp == 0) {
      int v = s_wcnt[lane];
      const int orig = v;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int prev = __shfl_up_sync(0xffffffffu, v, off);
        if (lane >= off) v += prev;
      }
      s_woff[lane] = v - orig;
      if (lane == 31) s_chunk_total = v;
    }
    __syncthreads();
    if (owned) {
      drow[base_pos + s_woff[warp] + lane_off] = local_tok;
    }
    base_pos += s_chunk_total;
    if (base + 1024 < width) __syncthreads();
  }
  for (int c = base_pos + t; c < width; c += 1024) {
    drow[c] = -1;
  }
}
}  // namespace

void sm70_qsa_localize_dcp_out(torch::Tensor src, torch::Tensor dst,
                               int64_t dcp_world_size, int64_t dcp_rank,
                               int64_t interleave_size) {
  const c10::cuda::CUDAGuard guard(src.device());
  const int rows = static_cast<int>(src.size(0));
  const int width = static_cast<int>(src.size(1));
  if (rows == 0 || width == 0) return;
  TORCH_CHECK(src.dim() == 2 && dst.dim() == 2 && src.sizes() == dst.sizes() &&
              src.dtype() == torch::kInt32 && dst.dtype() == torch::kInt32 &&
              src.stride(1) == 1 && dst.stride(1) == 1);
  const int world = static_cast<int>(dcp_world_size);
  const int rank = static_cast<int>(dcp_rank);
  const int inter = static_cast<int>(interleave_size);
  const bool pow2 = (world > 0 && (world & (world - 1)) == 0 && inter > 0 &&
                     (inter & (inter - 1)) == 0);
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (pow2) {
    const int log2_i = __builtin_ctz(inter);
    const int log2_w = __builtin_ctz(world);
    sm70_qsa_localize_dcp_kernel<true><<<rows, 1024, 0, stream>>>(
        src.data_ptr<int32_t>(), dst.data_ptr<int32_t>(), src.stride(0),
        dst.stride(0), width, world, rank, inter, log2_i, log2_i + log2_w,
        world - 1, inter - 1);
  } else {
    sm70_qsa_localize_dcp_kernel<false><<<rows, 1024, 0, stream>>>(
        src.data_ptr<int32_t>(), dst.data_ptr<int32_t>(), src.stride(0),
        dst.stride(0), width, world, rank, inter, 0, 0, 0, 0);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {
__device__ __forceinline__ float sm70_dot_u4_tree_fp16_fp32(const uint4& xv,
                                                            const uint4& wv) {
  const half2* xh = reinterpret_cast<const half2*>(&xv);
  const half2* wh = reinterpret_cast<const half2*>(&wv);
  const float2 a0 = __half22float2(xh[0]), b0 = __half22float2(wh[0]);
  const float2 a1 = __half22float2(xh[1]), b1 = __half22float2(wh[1]);
  const float2 a2 = __half22float2(xh[2]), b2 = __half22float2(wh[2]);
  const float2 a3 = __half22float2(xh[3]), b3 = __half22float2(wh[3]);
  return (fmaf(a0.x, b0.x, a0.y * b0.y) + fmaf(a1.x, b1.x, a1.y * b1.y)) +
         (fmaf(a2.x, b2.x, a2.y * b2.y) + fmaf(a3.x, b3.x, a3.y * b3.y));
}

template <typename IdxT, bool FixedK2048>
__global__
__launch_bounds__(256, FixedK2048 ? 8 : 4) void sm70_indexed_fp32_logits_kernel(
    float* __restrict__ out, const half* __restrict__ x,
    const half* __restrict__ w, const IdxT* __restrict__ ids, int C, int K,
    int64_t start, int64_t vocab_rows) {
  const int row = blockIdx.x;
  const int c = blockIdx.y;
  const int tid = threadIdx.x;
  const int64_t tok =
      static_cast<int64_t>(ids[static_cast<int64_t>(row) * C + c]) - start;
  if (tok < 0 || tok >= vocab_rows) return;
  float acc = 0.0f;
  if constexpr (FixedK2048) {
    const uint4* xp =
        reinterpret_cast<const uint4*>(x + static_cast<int64_t>(row) * 2048);
    const uint4* wp = reinterpret_cast<const uint4*>(w + tok * 2048);
    const uint4 x0 = xp[tid];
    const uint4 w0 = wp[tid];
    acc = sm70_dot_u4_tree_fp16_fp32(x0, w0);
  } else {
    const int vec_k = K >> 3;
    const uint4* xp =
        reinterpret_cast<const uint4*>(x + static_cast<int64_t>(row) * K);
    const uint4* wp = reinterpret_cast<const uint4*>(w + tok * K);
    for (int i = tid; i < vec_k; i += 256) {
      acc += sm70_dot_u4_tree_fp16_fp32(xp[i], wp[i]);
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_xor_sync(0xffffffffu, acc, off);
  }
  __shared__ float sm[8];
  if ((tid & 31) == 0) sm[tid >> 5] = acc;
  __syncthreads();
  if (tid == 0) {
    out[static_cast<int64_t>(row) * C + c] =
        ((sm[0] + sm[1]) + (sm[2] + sm[3])) +
        ((sm[4] + sm[5]) + (sm[6] + sm[7]));
  }
}

template <typename T>
__device__ __forceinline__ float2 sm70_load_pair_f32(const T* ptr) {
  if constexpr (std::is_same_v<T, half>) {
    return __half22float2(__ldg(reinterpret_cast<const half2*>(ptr)));
  } else {
    return __ldg(reinterpret_cast<const float2*>(ptr));
  }
}

template <typename T>
__device__ __forceinline__ float4 sm70_load_quad_f32(const T* ptr) {
  if constexpr (std::is_same_v<T, half>) {
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(ptr));
    const half2* h2 = reinterpret_cast<const half2*>(&u);
    const float2 lo = __half22float2(h2[0]);
    const float2 hi = __half22float2(h2[1]);
    return make_float4(lo.x, lo.y, hi.x, hi.y);
  } else {
    return __ldg(reinterpret_cast<const float4*>(ptr));
  }
}

// 1-warp (32 thr) per CTA, grid=(num_tokens, q_ctas + nkv + (StoreCache ? nkv :
// 0)):
// - Q CTAs (g < q_ctas): 2 Q heads per warp (16 lanes/head, uint2 + float4,
//   4-stage sub-warp butterfly reduction).
// - K CTAs (q_ctas <= g < q_ctas + nkv): 1 K head per warp (32 lanes, writes
//   k_out + key_cache).
// - V CTAs (g >= q_ctas + nkv): 1 V head per warp (32 lanes, copies V to
//   value_cache in parallel on a separate SM with zero divergence).
template <typename WeightT, typename PosT, typename CsT, bool StoreCache>
__global__
__launch_bounds__(32, 32) void sm70_dflash2_qk_norm_rope_cache_kernel(
    const half* __restrict__ raw, const WeightT* __restrict__ qw,
    const WeightT* __restrict__ kw, const PosT* __restrict__ positions,
    const CsT* __restrict__ cos_sin, half* __restrict__ q_out,
    half* __restrict__ k_out, half* __restrict__ key_cache,
    half* __restrict__ value_cache, const int64_t* __restrict__ slots, int nq,
    int nkv, int q_ctas, int64_t raw_stride, int64_t q_stride, int64_t k_stride,
    int64_t cache_rows, int page_size, int page_shift, int page_mask,
    int64_t kc_s0, int64_t kc_s1, int64_t kc_s2, int64_t vc_s0, int64_t vc_s1,
    int64_t vc_s2, int num_slots, int64_t cache_tokens, float eps) {
  const int tok = blockIdx.x;
  const int g = blockIdx.y;
  const int lane = threadIdx.x;
  const half* raw_row = raw + static_cast<int64_t>(tok) * raw_stride;

  // Dedicated V -> value_cache CTA(s)
  if constexpr (StoreCache) {
    if (g >= q_ctas + nkv) {
      const int kv_h = g - (q_ctas + nkv);
      if (tok >= num_slots) return;
      const int64_t slot = __ldg(slots + tok);
      if (slot < 0 || slot >= cache_tokens) return;
      const int d2 = lane * 2;
      const half* v_src = raw_row + static_cast<int64_t>(nq + nkv + kv_h) * 128;
      const half2 vlo = __ldg(reinterpret_cast<const half2*>(v_src + d2));
      const half2 vhi = __ldg(reinterpret_cast<const half2*>(v_src + 64 + d2));
      const int64_t blk =
          (page_shift >= 0) ? (slot >> page_shift) : (slot / page_size);
      const int64_t off =
          (page_shift >= 0) ? (slot & page_mask) : (slot - blk * page_size);
      half* vc_dst = value_cache + blk * vc_s0 + off * vc_s1 +
                     static_cast<int64_t>(kv_h) * vc_s2;
      *reinterpret_cast<half2*>(vc_dst + d2) = vlo;
      *reinterpret_cast<half2*>(vc_dst + 64 + d2) = vhi;
      return;
    }
  }

  // K CTA(s): 32 lanes per head
  if (g >= q_ctas) {
    const int kv_h = g - q_ctas;
    const int d2 = lane * 2;
    int64_t pos = static_cast<int64_t>(__ldg(positions + tok));
    int64_t slot = -1;
    if constexpr (StoreCache) {
      if (tok < num_slots) slot = __ldg(slots + tok);
    }
    const half* src_h = raw_row + static_cast<int64_t>(nq + kv_h) * 128;
    const half2 rlo = __ldg(reinterpret_cast<const half2*>(src_h + d2));
    const half2 rhi = __ldg(reinterpret_cast<const half2*>(src_h + 64 + d2));
    const float2 wl = sm70_load_pair_f32(kw + d2);
    const float2 wh = sm70_load_pair_f32(kw + 64 + d2);

    if (pos < 0) pos += cache_rows;
    float2 c2 = make_float2(0.0f, 0.0f);
    float2 s2 = make_float2(0.0f, 0.0f);
    if (pos >= 0 && pos < cache_rows) {
      const CsT* cs_row = cos_sin + pos * 128;
      c2 = sm70_load_pair_f32(cs_row + d2);
      s2 = sm70_load_pair_f32(cs_row + 64 + d2);
    }

    const float2 x = __half22float2(rlo);
    const float2 y = __half22float2(rhi);
    float sq = __fadd_rn(__fadd_rn(__fmul_rn(x.x, x.x), __fmul_rn(x.y, x.y)),
                         __fadd_rn(__fmul_rn(y.x, y.x), __fmul_rn(y.y, y.y)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, off));
    }
    const float inv = rsqrtf(__fadd_rn(__fmul_rn(sq, 1.0f / 128.0f), eps));

    const float nl0 =
        __half2float(__float2half_rn(__fmul_rn(__fmul_rn(x.x, inv), wl.x)));
    const float nl1 =
        __half2float(__float2half_rn(__fmul_rn(__fmul_rn(x.y, inv), wl.y)));
    const float nh0 =
        __half2float(__float2half_rn(__fmul_rn(__fmul_rn(y.x, inv), wh.x)));
    const float nh1 =
        __half2float(__float2half_rn(__fmul_rn(__fmul_rn(y.y, inv), wh.y)));

    const half2 olo = __floats2half2_rn(
        __fadd_rn(__fmul_rn(nl0, c2.x), __fmul_rn(-nh0, s2.x)),
        __fadd_rn(__fmul_rn(nl1, c2.y), __fmul_rn(-nh1, s2.y)));
    const half2 ohi = __floats2half2_rn(
        __fadd_rn(__fmul_rn(nh0, c2.x), __fmul_rn(nl0, s2.x)),
        __fadd_rn(__fmul_rn(nh1, c2.y), __fmul_rn(nl1, s2.y)));

    half* dst = k_out + static_cast<int64_t>(tok) * k_stride +
                static_cast<int64_t>(kv_h) * 128;
    *reinterpret_cast<half2*>(dst + d2) = olo;
    *reinterpret_cast<half2*>(dst + 64 + d2) = ohi;

    if constexpr (StoreCache) {
      if (slot >= 0 && slot < cache_tokens) {
        const int64_t blk =
            (page_shift >= 0) ? (slot >> page_shift) : (slot / page_size);
        const int64_t off =
            (page_shift >= 0) ? (slot & page_mask) : (slot - blk * page_size);
        half* kc_dst = key_cache + blk * kc_s0 + off * kc_s1 +
                       static_cast<int64_t>(kv_h) * kc_s2;
        *reinterpret_cast<half2*>(kc_dst + d2) = olo;
        *reinterpret_cast<half2*>(kc_dst + 64 + d2) = ohi;
      }
    }
    return;
  }

  // Q CTA(s): 2 Q heads packed per warp (16 lanes/head, uint2 + float4)
  const int h = g * 2 + (lane >> 4);
  if (h >= nq) return;
  const int lane16 = lane & 15;
  const int d4 = lane16 * 4;

  int64_t pos = static_cast<int64_t>(__ldg(positions + tok));
  const half* src_h = raw_row + static_cast<int64_t>(h) * 128;
  const uint2 r_lo_u = __ldg(reinterpret_cast<const uint2*>(src_h + d4));
  const uint2 r_hi_u = __ldg(reinterpret_cast<const uint2*>(src_h + 64 + d4));
  const float4 wl = sm70_load_quad_f32(qw + d4);
  const float4 wh = sm70_load_quad_f32(qw + 64 + d4);

  if (pos < 0) pos += cache_rows;
  float4 c4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 s4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (pos >= 0 && pos < cache_rows) {
    const CsT* cs_row = cos_sin + pos * 128;
    c4 = sm70_load_quad_f32(cs_row + d4);
    s4 = sm70_load_quad_f32(cs_row + 64 + d4);
  }

  const half2* rlo2 = reinterpret_cast<const half2*>(&r_lo_u);
  const half2* rhi2 = reinterpret_cast<const half2*>(&r_hi_u);
  const float2 x01 = __half22float2(rlo2[0]);
  const float2 x23 = __half22float2(rlo2[1]);
  const float2 y01 = __half22float2(rhi2[0]);
  const float2 y23 = __half22float2(rhi2[1]);

  float sq = __fadd_rn(
      __fadd_rn(__fadd_rn(__fmul_rn(x01.x, x01.x), __fmul_rn(x01.y, x01.y)),
                __fadd_rn(__fmul_rn(x23.x, x23.x), __fmul_rn(x23.y, x23.y))),
      __fadd_rn(__fadd_rn(__fmul_rn(y01.x, y01.x), __fmul_rn(y01.y, y01.y)),
                __fadd_rn(__fmul_rn(y23.x, y23.x), __fmul_rn(y23.y, y23.y))));
  sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, 8));
  sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, 4));
  sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, 2));
  sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, 1));
  const float inv = rsqrtf(__fadd_rn(__fmul_rn(sq, 1.0f / 128.0f), eps));

  const float nl0 =
      __half2float(__float2half_rn(__fmul_rn(__fmul_rn(x01.x, inv), wl.x)));
  const float nl1 =
      __half2float(__float2half_rn(__fmul_rn(__fmul_rn(x01.y, inv), wl.y)));
  const float nl2 =
      __half2float(__float2half_rn(__fmul_rn(__fmul_rn(x23.x, inv), wl.z)));
  const float nl3 =
      __half2float(__float2half_rn(__fmul_rn(__fmul_rn(x23.y, inv), wl.w)));
  const float nh0 =
      __half2float(__float2half_rn(__fmul_rn(__fmul_rn(y01.x, inv), wh.x)));
  const float nh1 =
      __half2float(__float2half_rn(__fmul_rn(__fmul_rn(y01.y, inv), wh.y)));
  const float nh2 =
      __half2float(__float2half_rn(__fmul_rn(__fmul_rn(y23.x, inv), wh.z)));
  const float nh3 =
      __half2float(__float2half_rn(__fmul_rn(__fmul_rn(y23.y, inv), wh.w)));

  uint2 out_lo_u, out_hi_u;
  half2* olo2 = reinterpret_cast<half2*>(&out_lo_u);
  half2* ohi2 = reinterpret_cast<half2*>(&out_hi_u);
  olo2[0] =
      __floats2half2_rn(__fadd_rn(__fmul_rn(nl0, c4.x), __fmul_rn(-nh0, s4.x)),
                        __fadd_rn(__fmul_rn(nl1, c4.y), __fmul_rn(-nh1, s4.y)));
  olo2[1] =
      __floats2half2_rn(__fadd_rn(__fmul_rn(nl2, c4.z), __fmul_rn(-nh2, s4.z)),
                        __fadd_rn(__fmul_rn(nl3, c4.w), __fmul_rn(-nh3, s4.w)));
  ohi2[0] =
      __floats2half2_rn(__fadd_rn(__fmul_rn(nh0, c4.x), __fmul_rn(nl0, s4.x)),
                        __fadd_rn(__fmul_rn(nh1, c4.y), __fmul_rn(nl1, s4.y)));
  ohi2[1] =
      __floats2half2_rn(__fadd_rn(__fmul_rn(nh2, c4.z), __fmul_rn(nl2, s4.z)),
                        __fadd_rn(__fmul_rn(nh3, c4.w), __fmul_rn(nl3, s4.w)));

  half* dst = q_out + static_cast<int64_t>(tok) * q_stride +
              static_cast<int64_t>(h) * 128;
  *reinterpret_cast<uint2*>(dst + d4) = out_lo_u;
  *reinterpret_cast<uint2*>(dst + 64 + d4) = out_hi_u;
}
}  // namespace

void sm70_indexed_fp32_logits_out(torch::Tensor out, torch::Tensor x,
                                  torch::Tensor weight,
                                  torch::Tensor candidate_ids, int64_t start) {
  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(x.dim() == 2 && weight.dim() == 2 && candidate_ids.dim() == 2 &&
              out.dim() == 2);
  TORCH_CHECK(x.dtype() == torch::kHalf && weight.dtype() == torch::kHalf &&
              out.dtype() == torch::kFloat32);
  TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() &&
              candidate_ids.is_contiguous() && out.is_contiguous());
  const int rows = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  const int C = static_cast<int>(candidate_ids.size(1));
  TORCH_CHECK(weight.size(1) == K && candidate_ids.size(0) == rows &&
              out.size(0) == rows && out.size(1) == C);
  TORCH_CHECK(K % 8 == 0 && K <= 8192 &&
                  reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16 == 0,
              "sm70_indexed_fp32_logits_out requires 16-byte aligned rows and "
              "K % 8 == 0 && K <= 8192");
  if (rows == 0 || C == 0) return;
  if (K == 0) {
    out.zero_();
    return;
  }
  const int64_t vocab_rows = weight.size(0);
  const auto stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid(rows, C);
  auto* out_ptr = out.data_ptr<float>();
  const auto* x_ptr = reinterpret_cast<const half*>(x.data_ptr());
  const auto* w_ptr = reinterpret_cast<const half*>(weight.data_ptr());
  if (candidate_ids.dtype() == torch::kInt64) {
    const auto* ids_ptr = candidate_ids.data_ptr<int64_t>();
    if (K == 2048) {
      sm70_indexed_fp32_logits_kernel<int64_t, true><<<grid, 256, 0, stream>>>(
          out_ptr, x_ptr, w_ptr, ids_ptr, C, K, start, vocab_rows);
    } else {
      sm70_indexed_fp32_logits_kernel<int64_t, false><<<grid, 256, 0, stream>>>(
          out_ptr, x_ptr, w_ptr, ids_ptr, C, K, start, vocab_rows);
    }
  } else if (candidate_ids.dtype() == torch::kInt32) {
    const auto* ids_ptr = candidate_ids.data_ptr<int32_t>();
    if (K == 2048) {
      sm70_indexed_fp32_logits_kernel<int32_t, true><<<grid, 256, 0, stream>>>(
          out_ptr, x_ptr, w_ptr, ids_ptr, C, K, start, vocab_rows);
    } else {
      sm70_indexed_fp32_logits_kernel<int32_t, false><<<grid, 256, 0, stream>>>(
          out_ptr, x_ptr, w_ptr, ids_ptr, C, K, start, vocab_rows);
    }
  } else {
    TORCH_CHECK(false,
                "sm70_indexed_fp32_logits_out requires int32 or int64 ids");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm70_dflash2_qk_norm_rope_cache_out(
    torch::Tensor raw, torch::Tensor q_out, torch::Tensor k_out,
    torch::Tensor qw, torch::Tensor kw, torch::Tensor positions,
    torch::Tensor cos_sin, std::optional<torch::Tensor> key_cache,
    std::optional<torch::Tensor> value_cache,
    std::optional<torch::Tensor> slots, double eps) {
  const c10::cuda::CUDAGuard guard(raw.device());
  TORCH_CHECK(raw.dim() == 2 && q_out.dim() == 2 && k_out.dim() == 2);
  TORCH_CHECK(raw.dtype() == torch::kHalf && q_out.dtype() == torch::kHalf &&
              k_out.dtype() == torch::kHalf);
  TORCH_CHECK(raw.stride(1) == 1 && q_out.stride(1) == 1 &&
              k_out.stride(1) == 1 && raw.stride(0) % 4 == 0 &&
              q_out.stride(0) % 4 == 0 && k_out.stride(0) % 2 == 0 &&
              reinterpret_cast<uintptr_t>(raw.data_ptr()) % 8 == 0 &&
              reinterpret_cast<uintptr_t>(q_out.data_ptr()) % 8 == 0 &&
              reinterpret_cast<uintptr_t>(k_out.data_ptr()) % 4 == 0);
  TORCH_CHECK(qw.dim() == 1 && kw.dim() == 1 && qw.size(0) == 128 &&
              kw.size(0) == 128 && qw.is_contiguous() && kw.is_contiguous() &&
              qw.dtype() == kw.dtype());
  TORCH_CHECK(positions.dim() == 1 && positions.is_contiguous() &&
              positions.size(0) == raw.size(0));
  TORCH_CHECK(cos_sin.dim() == 2 && cos_sin.size(1) == 128 &&
              cos_sin.is_contiguous());
  const int num_tokens = static_cast<int>(raw.size(0));
  if (num_tokens == 0) return;
  TORCH_CHECK(q_out.size(0) == num_tokens && k_out.size(0) == num_tokens &&
              q_out.size(1) % 128 == 0 && k_out.size(1) % 128 == 0);
  const int nq = static_cast<int>(q_out.size(1) / 128);
  const int nkv = static_cast<int>(k_out.size(1) / 128);
  const bool store_cache =
      key_cache.has_value() && value_cache.has_value() && slots.has_value();
  const int q_ctas = (nq + 1) >> 1;
  const int grid_y = q_ctas + nkv + (store_cache ? nkv : 0);
  if (grid_y == 0) return;
  half* kc_ptr = nullptr;
  half* vc_ptr = nullptr;
  const int64_t* slot_ptr = nullptr;
  int page_size = 1;
  int page_shift = 0;
  int page_mask = 0;
  int64_t kc_s0 = 0, kc_s1 = 0, kc_s2 = 0;
  int64_t vc_s0 = 0, vc_s1 = 0, vc_s2 = 0;
  int num_slots = 0;
  int64_t cache_tokens = 0;
  if (store_cache) {
    TORCH_CHECK(
        key_cache->dim() == 4 && value_cache->dim() == 4 &&
        key_cache->dtype() == torch::kHalf &&
        value_cache->dtype() == torch::kHalf &&
        key_cache->sizes() == value_cache->sizes() &&
        key_cache->size(2) == nkv && key_cache->size(3) == 128 &&
        key_cache->stride(3) == 1 && value_cache->stride(3) == 1 &&
        key_cache->stride(0) % 2 == 0 && key_cache->stride(1) % 2 == 0 &&
        key_cache->stride(2) % 2 == 0 && value_cache->stride(0) % 2 == 0 &&
        value_cache->stride(1) % 2 == 0 && value_cache->stride(2) % 2 == 0 &&
        reinterpret_cast<uintptr_t>(key_cache->data_ptr()) % 4 == 0 &&
        reinterpret_cast<uintptr_t>(value_cache->data_ptr()) % 4 == 0);
    TORCH_CHECK(slots->dim() == 1 && slots->dtype() == torch::kInt64 &&
                slots->is_contiguous());
    kc_ptr = reinterpret_cast<half*>(key_cache->data_ptr());
    vc_ptr = reinterpret_cast<half*>(value_cache->data_ptr());
    slot_ptr = slots->data_ptr<int64_t>();
    page_size = static_cast<int>(key_cache->size(1));
    if (page_size > 0 && (page_size & (page_size - 1)) == 0) {
      page_shift = __builtin_ctz(page_size);
      page_mask = page_size - 1;
    } else {
      page_shift = -1;
      page_mask = 0;
    }
    kc_s0 = key_cache->stride(0);
    kc_s1 = key_cache->stride(1);
    kc_s2 = key_cache->stride(2);
    vc_s0 = value_cache->stride(0);
    vc_s1 = value_cache->stride(1);
    vc_s2 = value_cache->stride(2);
    num_slots = static_cast<int>(slots->numel());
    cache_tokens = key_cache->size(0) * key_cache->size(1);
  }
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto* raw_ptr = reinterpret_cast<const half*>(raw.data_ptr());
  auto* q_ptr = reinterpret_cast<half*>(q_out.data_ptr());
  auto* k_ptr = reinterpret_cast<half*>(k_out.data_ptr());
  const int64_t raw_stride = raw.stride(0);
  const int64_t q_stride = q_out.stride(0);
  const int64_t k_stride = k_out.stride(0);
  const int64_t cache_rows = cos_sin.size(0);
  const float eps_f = static_cast<float>(eps);
  const dim3 grid(num_tokens, grid_y);

  auto launch = [&](auto w_tag, auto p_tag, auto c_tag, auto sc_tag) {
    using WT = decltype(w_tag);
    using PT = decltype(p_tag);
    using CT = decltype(c_tag);
    constexpr bool SC = decltype(sc_tag)::value;
    sm70_dflash2_qk_norm_rope_cache_kernel<WT, PT, CT, SC>
        <<<grid, 32, 0, stream>>>(
            raw_ptr, reinterpret_cast<const WT*>(qw.data_ptr()),
            reinterpret_cast<const WT*>(kw.data_ptr()),
            reinterpret_cast<const PT*>(positions.data_ptr()),
            reinterpret_cast<const CT*>(cos_sin.data_ptr()), q_ptr, k_ptr,
            kc_ptr, vc_ptr, slot_ptr, nq, nkv, q_ctas, raw_stride, q_stride,
            k_stride, cache_rows, page_size, page_shift, page_mask, kc_s0,
            kc_s1, kc_s2, vc_s0, vc_s1, vc_s2, num_slots, cache_tokens, eps_f);
  };
  auto dispatch_sc = [&](auto w_tag, auto p_tag, auto c_tag) {
    if (store_cache) {
      launch(w_tag, p_tag, c_tag, std::true_type{});
    } else {
      launch(w_tag, p_tag, c_tag, std::false_type{});
    }
  };
  auto dispatch_cs = [&](auto w_tag, auto p_tag) {
    if (cos_sin.dtype() == torch::kFloat32) {
      dispatch_sc(w_tag, p_tag, float{});
    } else if (cos_sin.dtype() == torch::kHalf) {
      dispatch_sc(w_tag, p_tag, half{});
    } else {
      TORCH_CHECK(false, "cos_sin must be fp32 or fp16");
    }
  };
  auto dispatch_pos = [&](auto w_tag) {
    if (positions.dtype() == torch::kInt64) {
      dispatch_cs(w_tag, int64_t{});
    } else if (positions.dtype() == torch::kInt32) {
      dispatch_cs(w_tag, int32_t{});
    } else {
      TORCH_CHECK(false, "positions must be int64 or int32");
    }
  };
  if (qw.dtype() == torch::kHalf) {
    dispatch_pos(half{});
  } else if (qw.dtype() == torch::kFloat32) {
    dispatch_pos(float{});
  } else {
    TORCH_CHECK(false, "qw/kw must be fp16 or fp32");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

TORCH_LIBRARY_FRAGMENT(_C, ops) {
  ops.def(
      "sm70_indexed_fp32_logits_out(Tensor(a!) out, Tensor x, Tensor weight, "
      "Tensor candidate_ids, int start) -> ()");
  ops.impl("sm70_indexed_fp32_logits_out", torch::kCUDA,
           &sm70_indexed_fp32_logits_out);
  ops.def(
      "sm70_dflash2_qk_norm_rope_cache_out(Tensor raw, Tensor(a!) q_out, "
      "Tensor(b!) k_out, Tensor qw, Tensor kw, Tensor positions, "
      "Tensor cos_sin, Tensor(c!)? key_cache, Tensor(d!)? value_cache, "
      "Tensor? slots, float eps) -> ()");
  ops.impl("sm70_dflash2_qk_norm_rope_cache_out", torch::kCUDA,
           &sm70_dflash2_qk_norm_rope_cache_out);
  ops.def(
      "sm70_qsa_localize_dcp_out(Tensor src, Tensor(a!) dst, "
      "int dcp_world_size, int dcp_rank, int interleave_size) -> ()");
  ops.impl("sm70_qsa_localize_dcp_out", torch::kCUDA,
           &sm70_qsa_localize_dcp_out);
  ops.def(
      "sm70_gdn_rmsnorm_gated_out(Tensor x, Tensor z, Tensor weight, "
      "Tensor(a!) out, float eps) -> ()");
  ops.impl("sm70_gdn_rmsnorm_gated_out", torch::kCUDA,
           &sm70_gdn_rmsnorm_gated_out);
  ops.def(
      "sm70_gdn_causal_conv1d_spec_out(Tensor(a!) qkv, Tensor weight, "
      "Tensor(b!) conv_state, Tensor state_indices, Tensor accepted, "
      "Tensor cu, Tensor(c!) core_out) -> ()");
  ops.impl("sm70_gdn_causal_conv1d_spec_out", torch::kCUDA,
           &sm70_gdn_causal_conv1d_spec_out);
  ops.def(
      "sm70_mtp_hot_local_top1_out(Tensor(a!) pairs, Tensor logits, "
      "Tensor hot_ids) -> ()");
  ops.impl("sm70_mtp_hot_local_top1_out", torch::kCUDA,
           &sm70_mtp_hot_local_top1_out);
  ops.def(
      "sm70_gdn_verify_gated_norm_out(Tensor qkv, Tensor a, Tensor b, "
      "Tensor A_log, Tensor dt_bias, Tensor(a!) state, Tensor(b!) o, "
      "Tensor cu, Tensor idx, Tensor? nacc, int H, int HV, float scale, "
      "int cfg, Tensor? rbuf, Tensor? rn, Tensor? ctr, int tmax, "
      "Tensor? rmap, Tensor? ckt, Tensor? cks, Tensor z, Tensor norm_w, "
      "float norm_eps) -> ()");
  ops.impl("sm70_gdn_verify_gated_norm_out", torch::kCUDA,
           &sm70_gdn_verify_gated_norm_out);
  ops.def(
      "sm70_gdn_verify_conv_gated_norm_out(Tensor qkv, Tensor a, Tensor b, "
      "Tensor A_log, Tensor dt_bias, Tensor(a!) state, Tensor(b!) o, "
      "Tensor cu, Tensor idx, Tensor? nacc, int H, int HV, float scale, "
      "int cfg, Tensor? rbuf, Tensor? rn, Tensor? ctr, int tmax, "
      "Tensor? rmap, Tensor? ckt, Tensor? cks, Tensor z, Tensor norm_w, "
      "float norm_eps, Tensor(c!) conv_state, Tensor conv_w, "
      "Tensor conv_acc) -> ()");
  ops.impl("sm70_gdn_verify_conv_gated_norm_out", torch::kCUDA,
           &sm70_gdn_verify_conv_gated_norm_out);
}
