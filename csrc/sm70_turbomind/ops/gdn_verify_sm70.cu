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
};

constexpr int kMaxFusedNormHeads = 4096;
__device__ unsigned g_gdn_verify_norm_done[kMaxFusedNormHeads];
__device__ unsigned g_gdn_verify_conv_done[kMaxFusedNormHeads];

__device__ __forceinline__ void gdn_verify_run_fused_norm(const P& p, int bos,
                                                          int Tc, int hv,
                                                          int warp, int lane,
                                                          int warps) {
  for (int t = warp; t < Tc; t += warps) {
    const long long o_off = ((long long)(bos + t) * p.HV + hv) * KD + lane * 4;
    const long long z_off =
        (long long)(bos + t) * p.z_row_stride + (long long)hv * KD + lane * 4;
    const uint2 xv = __ldcg(reinterpret_cast<const uint2*>(p.o + o_off));
    const uint2 zv = __ldg(reinterpret_cast<const uint2*>(p.z + z_off));
    const half2 x01 = *reinterpret_cast<const half2*>(&xv.x);
    const half2 x23 = *reinterpret_cast<const half2*>(&xv.y);
    const half2 z01 = *reinterpret_cast<const half2*>(&zv.x);
    const half2 z23 = *reinterpret_cast<const half2*>(&zv.y);
    const float x0 = __low2float(x01), x1 = __high2float(x01);
    const float x2 = __low2float(x23), x3 = __high2float(x23);
    const float z0 = __low2float(z01), z1 = __high2float(z01);
    const float z2 = __low2float(z23), z3 = __high2float(z23);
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
    const bool is_sigmoid = p.norm_eps < 0.0f;
    const float eps = is_sigmoid ? -p.norm_eps : p.norm_eps;
    const float mean = __fmul_rn(sq, 1.0f / 128.0f);
    const float rstd = rsqrtf(__fadd_rn(mean, eps));
    const float g0 = is_sigmoid ? (1.0f / __fadd_rn(1.0f, expf(-z0)))
                                : (z0 / __fadd_rn(1.0f, expf(-z0)));
    const float g1 = is_sigmoid ? (1.0f / __fadd_rn(1.0f, expf(-z1)))
                                : (z1 / __fadd_rn(1.0f, expf(-z1)));
    const float g2 = is_sigmoid ? (1.0f / __fadd_rn(1.0f, expf(-z2)))
                                : (z2 / __fadd_rn(1.0f, expf(-z2)));
    const float g3 = is_sigmoid ? (1.0f / __fadd_rn(1.0f, expf(-z3)))
                                : (z3 / __fadd_rn(1.0f, expf(-z3)));
    const float y0 = __fmul_rn(__fmul_rn(__fmul_rn(x0, rstd), w0), g0);
    const float y1 = __fmul_rn(__fmul_rn(__fmul_rn(x1, rstd), w1), g1);
    const float y2 = __fmul_rn(__fmul_rn(__fmul_rn(x2, rstd), w2), g2);
    const float y3 = __fmul_rn(__fmul_rn(__fmul_rn(x3, rstd), w3), g3);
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

template <int TT, int CTA_ROWS, bool REPLAY>
struct GdnVerifySmem {
  alignas(16) float q[TT][KD];
  alignas(16) float k[TT][KD];
  alignas(16) float rk[REPLAY ? REPLAY_TMAX : 1][KD];
  alignas(16) float v[TT][CTA_ROWS];
  alignas(16) float rv[REPLAY ? REPLAY_TMAX : 1][CTA_ROWS];
  float2 gb[TT];
  float2 rgb[REPLAY ? REPLAY_TMAX : 1];
};

template <typename TA, typename TD, int WARPS, int ROWS, bool REPLAY, int TT,
          bool FusedNorm = false, bool FusedConv = false>
__global__ __launch_bounds__(WARPS * 32, (WARPS <= 4 ? 8 : 4)) void gdn_verify(
    P p, const TA* __restrict__ A_log, const TD* __restrict__ dt_bias) {
  constexpr int CTA_ROWS = WARPS * ROWS;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n = blockIdx.y / p.HV, hv = blockIdx.y % p.HV,
            h = hv / (p.HV / p.H);
  const int bos = p.cu[n], T = p.cu[n + 1] - bos;
  // Replay mode commits the previous round even without current tokens.
  const int R0 = REPLAY ? min(p.rn[n], REPLAY_TMAX) : 0;
  if (T <= 0 && R0 <= 0) {
    if (REPLAY && !p.rmap) round_done(p);
    return;
  }
  const int acc_idx = REPLAY ? 0 : (p.nacc ? p.nacc[n] - 1 : 0);
  const int slot0 =
      (acc_idx >= 0 && acc_idx < p.s_idx) ? p.idx[n * p.s_idx + acc_idx] : -1;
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

  const int rs = REPLAY && p.rmap ? (p.rmap[n] >> 1) : n;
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

  // Issue state loads immediately so HBM latency overlaps with parallel
  // Q/K/V/gate precompute across the CTA's warps.
  float4 st[ROWS];
#pragma unroll
  for (int j = 0; j < ROWS; ++j) {
    st[j] = __ldcg(
        reinterpret_cast<const float4*>(p.state + slot0 * p.s_state +
                                        ((long long)hv * KD + row0 + j) * KD) +
        lane);
  }

  __shared__ GdnVerifySmem<TT, CTA_ROWS, REPLAY> smem;

  const unsigned side =
      !REPLAY ? 0u
              : (p.rmap ? (unsigned)(p.rmap[n] & 1) : (__ldcg(p.ctr) & 1u));
  const long long SEQ = seq_floats(p.H, p.HV);
  float* cur =
      REPLAY ? p.rbuf + ((long long)side * p.nmax + rs) * SEQ : nullptr;
  const float* prv =
      REPLAY ? p.rbuf + ((long long)(side ^ 1u) * p.nmax + rs) * SEQ : nullptr;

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

  const int Tc = min(T, TT);
  half* qk_st_base = nullptr;
  half qk_col1 = __float2half(0.0f), qk_col2 = __float2half(0.0f);
  half qk_raw[FusedConv ? TT : 1];
  bool conv_ok = false;

  if (Tc > 0) {
    const float negA = -expf(tof(A_log[hv]));
    const float dtb = tof(dt_bias[hv]);
    if constexpr (FusedConv) {
      static_assert(WARPS == 8, "FusedConv requires WARPS == 8 (256 threads)");
      const int tid = threadIdx.x;
      const int acc_off = p.conv_acc[n] - 1;
      conv_ok = (acc_off >= 0 && (acc_off + 2) < p.conv_state_len &&
                 (2 + Tc) <= p.conv_state_len);
      // 1. All 256 threads compute 4-tap conv1d + SiLU for Q (tid<128) and K
      // (tid>=128) in registers while st[ROWS] loads from HBM. conv_state is
      // read-only here; the last CTA per (n, h) commits Q/K conv_state at exit.
      const bool is_k = tid >= KD;
      const int c_local = tid & (KD - 1);
      const int qk_ch = (is_k ? p.H * KD : 0) + h * KD + c_local;
      if (conv_ok) {
        qk_st_base = p.conv_state +
                     static_cast<long long>(slot0) * p.conv_st_seq_s +
                     static_cast<long long>(qk_ch) * p.conv_st_dim_s;
        half c0 = qk_st_base[(acc_off + 0) * p.conv_st_tok_s];
        half c1 = qk_st_base[(acc_off + 1) * p.conv_st_tok_s];
        half c2 = qk_st_base[(acc_off + 2) * p.conv_st_tok_s];
        qk_col1 = c1;
        qk_col2 = c2;
        const half* wb = p.conv_w + static_cast<long long>(qk_ch) * p.conv_w_rs;
        const half w0 = __ldg(wb + 0 * p.conv_w_cs);
        const half w1 = __ldg(wb + 1 * p.conv_w_cs);
        const half w2 = __ldg(wb + 2 * p.conv_w_cs);
        const half w3 = __ldg(wb + 3 * p.conv_w_cs);
        for (int t = 0; t < Tc; ++t) {
          const half xt = __ldg(
              p.qkv + static_cast<long long>(bos + t) * p.qkv_stride + qk_ch);
          qk_raw[t] = xt;
          float acc = 0.0f;
          acc = __fadd_rn(acc, __half2float(__hmul(c0, w0)));
          acc = __fadd_rn(acc, __half2float(__hmul(c1, w1)));
          acc = __fadd_rn(acc, __half2float(__hmul(c2, w2)));
          acc = __fadd_rn(acc, __half2float(__hmul(xt, w3)));
          c0 = c1;
          c1 = c2;
          c2 = xt;
          acc = __fdividef(acc, __fadd_rn(1.0f, __expf(-acc)));
          const float vf = __half2float(__float2half_rn(acc));
          if (is_k)
            smem.k[t][c_local] = vf;
          else
            smem.q[t][c_local] = vf;
        }
      } else {
        for (int t = 0; t < Tc; ++t) {
          const float vf = __half2float(__ldg(
              p.qkv + static_cast<long long>(bos + t) * p.qkv_stride + qk_ch));
          if (is_k)
            smem.k[t][c_local] = vf;
          else
            smem.q[t][c_local] = vf;
        }
      }
      // 2. Disjoint V slice [cta_row0 .. +CTA_ROWS): conv1d + immediate
      // conv_state update (unique owner per (n, hv, blockIdx.x), zero race).
      if (warp == 0 && lane < CTA_ROWS) {
        const int v_ch = cta_vo + lane;
        if (conv_ok) {
          half* vst = p.conv_state +
                      static_cast<long long>(slot0) * p.conv_st_seq_s +
                      static_cast<long long>(v_ch) * p.conv_st_dim_s;
          half c0 = vst[(acc_off + 0) * p.conv_st_tok_s];
          half c1 = vst[(acc_off + 1) * p.conv_st_tok_s];
          half c2 = vst[(acc_off + 2) * p.conv_st_tok_s];
          vst[0 * p.conv_st_tok_s] = c1;
          vst[1 * p.conv_st_tok_s] = c2;
          const half* wb =
              p.conv_w + static_cast<long long>(v_ch) * p.conv_w_rs;
          const half w0 = __ldg(wb + 0 * p.conv_w_cs);
          const half w1 = __ldg(wb + 1 * p.conv_w_cs);
          const half w2 = __ldg(wb + 2 * p.conv_w_cs);
          const half w3 = __ldg(wb + 3 * p.conv_w_cs);
          for (int t = 0; t < Tc; ++t) {
            const half xt = __ldg(
                p.qkv + static_cast<long long>(bos + t) * p.qkv_stride + v_ch);
            vst[(2 + t) * p.conv_st_tok_s] = xt;
            float acc = 0.0f;
            acc = __fadd_rn(acc, __half2float(__hmul(c0, w0)));
            acc = __fadd_rn(acc, __half2float(__hmul(c1, w1)));
            acc = __fadd_rn(acc, __half2float(__hmul(c2, w2)));
            acc = __fadd_rn(acc, __half2float(__hmul(xt, w3)));
            c0 = c1;
            c1 = c2;
            c2 = xt;
            acc = __fdividef(acc, __fadd_rn(1.0f, __expf(-acc)));
            const float vf = __half2float(__float2half_rn(acc));
            smem.v[t][lane] = vf;
            if constexpr (REPLAY) {
              __stcg(cur + REPLAY_TMAX * p.H * KD + (t * p.HV + hv) * KD +
                         cta_row0 + lane,
                     vf);
            }
          }
        } else {
          for (int t = 0; t < Tc; ++t) {
            const float vf = __half2float(__ldg(
                p.qkv + static_cast<long long>(bos + t) * p.qkv_stride + v_ch));
            smem.v[t][lane] = vf;
            if constexpr (REPLAY) {
              __stcg(cur + REPLAY_TMAX * p.H * KD + (t * p.HV + hv) * KD +
                         cta_row0 + lane,
                     vf);
            }
          }
        }
      }
      __syncthreads();
      // 3. L2-normalize smem.q/k and compute gating scalars across warps.
      for (int t = warp; t < Tc; t += WARPS) {
        const float4 q4 =
            *reinterpret_cast<const float4*>(&smem.q[t][lane * 4]);
        const float4 k4 =
            *reinterpret_cast<const float4*>(&smem.k[t][lane * 4]);
        float q[4] = {q4.x, q4.y, q4.z, q4.w};
        float k[4] = {k4.x, k4.y, k4.z, k4.w};
        float sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
        float sk = k[0] * k[0] + k[1] * k[1] + k[2] * k[2] + k[3] * k[3];
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
          sq += __shfl_xor_sync(0xffffffff, sq, s);
          sk += __shfl_xor_sync(0xffffffff, sk, s);
        }
        const float rq = rsqrtf(sq + 1e-6f) * p.scale, rk = rsqrtf(sk + 1e-6f);
#pragma unroll
        for (int e = 0; e < 4; ++e) q[e] *= rq, k[e] *= rk;
        *reinterpret_cast<float4*>(&smem.q[t][lane * 4]) =
            make_float4(q[0], q[1], q[2], q[3]);
        *reinterpret_cast<float4*>(&smem.k[t][lane * 4]) =
            make_float4(k[0], k[1], k[2], k[3]);
        const float ar = __half2float(p.a[(bos + t) * p.lda + hv]);
        const float br = __half2float(p.b[(bos + t) * p.ldb + hv]);
        const float x = ar + dtb;
        const float sp = x <= 20.f ? logf(1.f + expf(x)) : x;
        const float decay = expf(negA * sp);
        const float beta = 1.f / (1.f + expf(-br));
        if (lane == 0) {
          smem.gb[t] = make_float2(decay, beta);
        }
        if constexpr (REPLAY) {
          if (blockIdx.x == 0 && hv % (p.HV / p.H) == 0) {
            __stcg(reinterpret_cast<float4*>(cur + (t * p.H + h) * KD) + lane,
                   make_float4(k[0], k[1], k[2], k[3]));
          }
          if (blockIdx.x == 0 && lane == 0) {
            __stcg(reinterpret_cast<float2*>(cur +
                                             REPLAY_TMAX * (p.H + p.HV) * KD) +
                       t * p.HV + hv,
                   make_float2(decay, beta));
          }
        }
      }
    } else {
      for (int t = warp; t < Tc; t += WARPS) {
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
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
          sq += __shfl_xor_sync(0xffffffff, sq, s);
          sk += __shfl_xor_sync(0xffffffff, sk, s);
        }
        const float rq = rsqrtf(sq + 1e-6f) * p.scale, rk = rsqrtf(sk + 1e-6f);
#pragma unroll
        for (int e = 0; e < 4; ++e) q[e] *= rq, k[e] *= rk;
        *reinterpret_cast<float4*>(&smem.q[t][lane * 4]) =
            make_float4(q[0], q[1], q[2], q[3]);
        *reinterpret_cast<float4*>(&smem.k[t][lane * 4]) =
            make_float4(k[0], k[1], k[2], k[3]);

        const float ar = __half2float(p.a[(bos + t) * p.lda + hv]);
        const float br = __half2float(p.b[(bos + t) * p.ldb + hv]);
        const float x = ar + dtb;
        const float sp = x <= 20.f ? logf(1.f + expf(x)) : x;
        const float decay = expf(negA * sp);
        const float beta = 1.f / (1.f + expf(-br));
        if (lane == 0) {
          smem.gb[t] = make_float2(decay, beta);
        }
        if constexpr (REPLAY) {
          if (blockIdx.x == 0 && hv % (p.HV / p.H) == 0) {
            __stcg(reinterpret_cast<float4*>(cur + (t * p.H + h) * KD) + lane,
                   make_float4(k[0], k[1], k[2], k[3]));
          }
          if (blockIdx.x == 0 && lane == 0) {
            __stcg(reinterpret_cast<float2*>(cur +
                                             REPLAY_TMAX * (p.H + p.HV) * KD) +
                       t * p.HV + hv,
                   make_float2(decay, beta));
          }
        }
      }
    }
  }
  __syncthreads();

  float hs[ROWS][4];
#pragma unroll
  for (int j = 0; j < ROWS; ++j) {
    hs[j][0] = st[j].x;
    hs[j][1] = st[j].y;
    hs[j][2] = st[j].z;
    hs[j][3] = st[j].w;
  }

  if constexpr (REPLAY) {
    for (int t = 0; t < R0; ++t) {
      const float4 rk4 =
          *reinterpret_cast<const float4*>(&smem.rk[t][lane * 4]);
      const float2 rgb = smem.rgb[t];
      const float k[4] = {rk4.x, rk4.y, rk4.z, rk4.w};
      float d[ROWS];
#pragma unroll
      for (int j = 0; j < ROWS; ++j) {
#pragma unroll
        for (int e = 0; e < 4; ++e) hs[j][e] *= rgb.x;
        d[j] = hs[j][0] * k[0] + hs[j][1] * k[1] + hs[j][2] * k[2] +
               hs[j][3] * k[3];
      }
#pragma unroll
      for (int s = 16; s > 0; s >>= 1)
#pragma unroll
        for (int j = 0; j < ROWS; ++j)
          d[j] += __shfl_xor_sync(0xffffffff, d[j], s);
#pragma unroll
      for (int j = 0; j < ROWS; ++j) {
        const float u = (smem.rv[t][warp * ROWS + j] - d[j]) * rgb.y;
#pragma unroll
        for (int e = 0; e < 4; ++e) hs[j][e] += u * k[e];
      }
    }
    if (R0 > 0) {
      // ckt == -1 with a checkpoint slot: the round starts on a Mamba block
      // boundary, so the replayed state is that block's checkpoint (the
      // previous round ended on the boundary and stored none, its slot being
      // the running one).
      const int rcs = p.ckt && p.ckt[n] < 0 ? p.cks[n] : -1;
#pragma unroll
      for (int j = 0; j < ROWS; ++j) {
        const float4 v4 = make_float4(hs[j][0], hs[j][1], hs[j][2], hs[j][3]);
        const long long off = ((long long)hv * KD + row0 + j) * KD;
        __stcg(
            reinterpret_cast<float4*>(p.state + slot0 * p.s_state + off) + lane,
            v4);
        if (rcs >= 0) {
          __stcg(
              reinterpret_cast<float4*>(p.state + rcs * p.s_state + off) + lane,
              v4);
        }
      }
    }
  }

  for (int t = 0; t < Tc; ++t) {
    const float4 q4 = *reinterpret_cast<const float4*>(&smem.q[t][lane * 4]);
    const float4 k4 = *reinterpret_cast<const float4*>(&smem.k[t][lane * 4]);
    const float2 gb = smem.gb[t];
    const float q[4] = {q4.x, q4.y, q4.z, q4.w};
    const float k[4] = {k4.x, k4.y, k4.z, k4.w};
    float d[ROWS];
#pragma unroll
    for (int j = 0; j < ROWS; ++j) {
#pragma unroll
      for (int e = 0; e < 4; ++e) hs[j][e] *= gb.x;
      d[j] =
          hs[j][0] * k[0] + hs[j][1] * k[1] + hs[j][2] * k[2] + hs[j][3] * k[3];
    }
#pragma unroll
    for (int s = 16; s > 0; s >>= 1)
#pragma unroll
      for (int j = 0; j < ROWS; ++j)
        d[j] += __shfl_xor_sync(0xffffffff, d[j], s);
    float ov[ROWS];
#pragma unroll
    for (int j = 0; j < ROWS; ++j) {
      const float u = (smem.v[t][warp * ROWS + j] - d[j]) * gb.y;
#pragma unroll
      for (int e = 0; e < 4; ++e) hs[j][e] += u * k[e];
      ov[j] =
          hs[j][0] * q[0] + hs[j][1] * q[1] + hs[j][2] * q[2] + hs[j][3] * q[3];
    }
#pragma unroll
    for (int s = 16; s > 0; s >>= 1)
#pragma unroll
      for (int j = 0; j < ROWS; ++j)
        ov[j] += __shfl_xor_sync(0xffffffff, ov[j], s);
    if (lane < ROWS) {
      float mine = ov[0];
#pragma unroll
      for (int j = 1; j < ROWS; ++j)
        if (lane == j) mine = ov[j];
      p.o[((long long)(bos + t) * p.HV + hv) * KD + row0 + lane] =
          __float2half_rn(mine);
    }
    const int sl = REPLAY ? (p.ckt && p.ckt[n] == t ? p.cks[n] : -1)
                          : p.idx[n * p.s_idx + t];
    if (sl >= 0) {
#pragma unroll
      for (int j = 0; j < ROWS; ++j)
        __stcg(reinterpret_cast<float4*>(p.state + sl * p.s_state +
                                         ((long long)hv * KD + row0 + j) * KD) +
                   lane,
               make_float4(hs[j][0], hs[j][1], hs[j][2], hs[j][3]));
    }
  }
  if constexpr (FusedNorm) {
    if (Tc > 0) {
      __threadfence();
      __syncthreads();
      __shared__ bool is_last;
      if (threadIdx.x == 0) {
        const unsigned prev =
            atomicAdd(&g_gdn_verify_norm_done[blockIdx.y], 1u);
        is_last = (prev == gridDim.x - 1u);
        if (is_last) g_gdn_verify_norm_done[blockIdx.y] = 0u;
      }
      __syncthreads();
      if (is_last) {
        gdn_verify_run_fused_norm(p, bos, Tc, hv, warp, lane, WARPS);
      }
    }
  }
  if constexpr (FusedConv) {
    if (Tc > 0 && conv_ok) {
      __syncthreads();
      __shared__ bool is_last_conv;
      if (threadIdx.x == 0) {
        const unsigned total_h_ctas =
            gridDim.x * static_cast<unsigned>(p.HV / p.H);
        const unsigned key_idx = static_cast<unsigned>(n * p.H + h);
        const unsigned prev = atomicAdd(&g_gdn_verify_conv_done[key_idx], 1u);
        is_last_conv = (prev == total_h_ctas - 1u);
        if (is_last_conv) g_gdn_verify_conv_done[key_idx] = 0u;
      }
      __syncthreads();
      if (is_last_conv) {
        qk_st_base[0 * p.conv_st_tok_s] = qk_col1;
        qk_st_base[1 * p.conv_st_tok_s] = qk_col2;
        for (int t = 0; t < Tc; ++t) {
          qk_st_base[(2 + t) * p.conv_st_tok_s] = qk_raw[t];
        }
      }
    }
  }
  if (REPLAY && !p.rmap) round_done(p);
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
      if (N == 1 && HV <= 8) {
        go(std::pair<std::integral_constant<int, 8>,
                     std::integral_constant<int, 1>>{});
      } else if (N == 1 && HV >= 12) {
        go(std::pair<std::integral_constant<int, 8>,
                     std::integral_constant<int, 2>>{});
      } else {
        go(std::pair<std::integral_constant<int, 8>,
                     std::integral_constant<int, 4>>{});
      }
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

TORCH_LIBRARY_FRAGMENT(_C, ops) {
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
