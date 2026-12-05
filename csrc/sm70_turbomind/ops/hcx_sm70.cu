// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// HCX: one-launch TP4 "all-reduce -> HC combine+RMSNorm -> HC down -> HC up"
// for Qwen3.8 Flash-Next on SM70 (M <= 40, in 8-row groups). Replaces
// cube_allreduce +
// _hc_combine_norm + down3 + up3.
//
// Each rank runs 80 CTAs; CTA i owns hidden columns [32i, 32i+32) of every HC
// stream.
//   1. Recursive-doubling all-reduce of the block output over r^1 and r^2
//   (FP32, symmetric adds,
//      so all ranks hold bit-identical sums), optionally adding a second local
//      partial first.
//   2. Combine (res + block * 2*sigmoid(inj/4)) and per-(row, stream) partial
//   sum of squares.
//   3. Intra-GPU flag barrier, rrms, gemma RMSNorm -> xn (kept in smem +
//   global).
//   4. HC down partial over the CTA's own 128 K rows (weights prefetched into
//   registers at
//      kernel start); intra-GPU barrier; deterministic split-K reduction; SiLU;
//      LL push of the rank's 80 lora (+4 injection) columns to r^1/r^2, forward
//      of r^1's columns to r^2.
//   5. HC up for the rank's 640 hidden columns (weights prefetched), gate-mix
//   with xn, LL push
//      of the hidden slice, forward, collect.
// Cross-GPU words are 8-byte {payload, 32-bit epoch tag}; only direct peers
// r^1, r^2 are written.
#include <torch/all.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <vector>
namespace dmvns {
#include "gguf_dmv13_core.cuh"
}  // namespace dmvns

namespace hcx {
using dmvns::body6;
using dmvns::Seg;
constexpr int HD = 2560, KD = 10240, NC = 80, LW = 336;
// Exchange words per 8-row group: all-reduce slots, lora rows, hidden rows.
constexpr int AR_WORDS = 4 * NC * 256, LORA_WORDS = 8 * LW,
              HB_WORDS = 8 * HD / 2;
constexpr int MAX_M = 40;

struct Args {
  const half* p0;
  const half* p1;
  const half* res;
  const half* inj;
  const half* nw;
  int nw_full;
  float eps;
  const uint4* wd;
  const uint4* wu;
  half* res_out;
  half* blk_out;
  half* inj_out;
  half* xn;
  float* sq;
  float* dpart;
  unsigned* bar;
  unsigned* seq;
  unsigned long long* dbg;
  uint2* ar[4];
  uint2* lora[4];
  uint2* hb[4];
  int rank;
  int M;
  // fused producer GEMV (OF >= 0): x [M, oldx], packed weight tiles in seg, K =
  // 128 * oG
  const half* ox;
  int oldx;
  int oG;
  Seg oseg;
  // optional gated RMSNorm on the producer input (GDN): x = core [M, K] fp16, z
  // [M, K] (row stride ldz), weight [128], per (token, 128-wide head)
  const half* gz;
  int ldz;
  const half* gw;
  float geps;
  half* gscr;  // [M][K] scratch for the normalized producer input
};

__device__ __forceinline__ void mma(float (&d)[8], uint32_t a0, uint32_t a1,
                                    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
        "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned ldv(const unsigned* p) {
  unsigned v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ void st1(unsigned* p, unsigned v) {
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ unsigned poll1_tag16(const unsigned* p,
                                                unsigned tag16) {
  unsigned v;
  const long long t0 = clock64();
  do {
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
    if (clock64() - t0 > 4000000000LL) __trap();
  } while ((v >> 16) != tag16);
  return v & 0xffffu;
}
__device__ __forceinline__ void st2(uint2* p, unsigned a, unsigned tag) {
  asm volatile("st.volatile.global.v2.u32 [%0], {%1,%2};" ::"l"(p), "r"(a),
               "r"(tag)
               : "memory");
}
__device__ __forceinline__ void st4(uint2* p, unsigned a, unsigned b,
                                    unsigned tag) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(p),
               "r"(a), "r"(tag), "r"(b), "r"(tag)
               : "memory");
}
__device__ __forceinline__ void st_vol4(uint4* p, uint4 v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(p),
               "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}
__device__ __forceinline__ uint4 poll_vol4_tag16(const uint4* p,
                                                 unsigned tag16) {
  uint4 v;
  const long long t0 = clock64();
  do {
    asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    if (clock64() - t0 > 4000000000LL) __trap();
  } while ((v.x >> 16) != tag16 || (v.y >> 16) != tag16 ||
           (v.z >> 16) != tag16 || (v.w >> 16) != tag16);
  return v;
}
__device__ __forceinline__ unsigned poll2(const uint2* p, unsigned tag) {
  unsigned a, b;
  const long long t0 = clock64();
  do {
    asm volatile("ld.volatile.global.v2.u32 {%0,%1}, [%2];"
                 : "=r"(a), "=r"(b)
                 : "l"(p));
    if (clock64() - t0 > 4000000000LL) __trap();
  } while (b != tag);
  return a;
}
__device__ __forceinline__ uint2 poll4(const uint2* p, unsigned tag) {
  unsigned a, b, c, d;
  const long long t0 = clock64();
  do {
    asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                 : "l"(p));
    if (clock64() - t0 > 4000000000LL) __trap();
  } while (b != tag || d != tag);
  return make_uint2(a, c);
}
// Ordered non-coherent 16-byte load: volatile asm keeps it ahead of the later
// polling asm.
__device__ __forceinline__ uint4 ldgv(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
}
__device__ __forceinline__ float4 ldcg4(const float4* p) {
  float4 r;
  asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
               : "l"(p));
  return r;
}
__device__ __forceinline__ void pf_l2(const void* p) {
  asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
}
__device__ __forceinline__ float sigm(float x) {
  return 1.0f / (1.0f + __expf(-x));
}
__device__ __forceinline__ float divf(float a, float b) {
  float r;
  asm("div.full.f32 %0,%1,%2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ void grid_bar(unsigned* bar, unsigned target) {
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    atomicAdd(bar, 1u);
    const long long t0 = clock64();
    while (ldv(bar) < target)
      if (clock64() - t0 > 4000000000LL) __trap();
    __threadfence();
  }
  __syncthreads();
}

// A persistent counter avoids the end-of-kernel arrival/reset phase. Signed
// differences handle uint32 wrap while fewer than 2^31 arrivals are in flight.
__device__ __forceinline__ void grid_bar_epoch(unsigned* bar, unsigned target) {
  // CTA synchronization publishes each producer's writes to its leader.
  // The acquire/release RMW chain and acquire load carry those writes to
  // every consumer leader; the final CTA barrier distributes visibility.
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned value;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(value)
                 : "l"(bar)
                 : "memory");
    const auto start = clock64();
    do {
      asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                   : "=r"(value)
                   : "l"(bar)
                   : "memory");
      if (clock64() - start > 4000000000LL) __trap();
    } while (static_cast<int>(value - target) < 0);
  }
  __syncthreads();
}

__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long v;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v));
  return v;
}
#define TS(k) \
  if (a.dbg && threadIdx.x == 0) a.dbg[blockIdx.x * 16 + (k)] = gtime()

// FULL: full-mesh NVLink (every pair direct). One-shot all-reduce and direct
// pushes to all three peers, no forwarding hop. Sums use the fixed order (v0 +
// v1) + (v2 + v3) on every rank, the same value the two-hop recursive doubling
// produces.
template <bool FULL, int OF, bool LOCAL_SCHEDULE = false, int HD_T = 2560>
__global__ __launch_bounds__(256, 1) void hcx_kernel(Args a) {
  constexpr int KD_T = 4 * HD_T;
  constexpr int NC_T = HD_T / 32;
  constexpr int LORA_T = HD_T / 8;
  constexpr int LOCAL_LORA = LORA_T / 4;
  constexpr int LW_T = LORA_T + 16;
  constexpr int LORA_INJ = LORA_T + 4;
  constexpr int UP_WARPS = LORA_T / 64;
  constexpr int UP_W0 = 8 - UP_WARPS;
  constexpr int SLICE_W = HD_T / 4;
  constexpr int J_CNT = (NC_T + 31) / 32;
  constexpr int AR_W = 4 * NC_T * 256;
  constexpr int LORA_W = 8 * LW_T;
  constexpr int HB_W = 8 * HD_T / 2;
  TS(0);
  const int i = blockIdx.x, t = threadIdx.x, warp = t >> 5, lane = t & 31;
  const int MT = a.M, rk = a.rank, p1 = rk ^ 1, p2 = rk ^ 2, p3 = rk ^ 3;
  const unsigned ep = ldv(a.seq), tag = ep + 1;
  const unsigned base = LOCAL_SCHEDULE ? ldv(a.bar + 3) : 0;
  const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0), quad = (lane >> 2) & 3;
  // Rows are processed in groups of eight (the MMA row tile). Each group has
  // its own exchange slots and scratch, and the weights stay in registers.
  const int groups = (MT + 7) / 8;
  const unsigned gbar = (OF >= 0 && a.gz) ? NC_T : 0;
  constexpr bool PACKED_LL =
      (LOCAL_SCHEDULE && OF == -1 && FULL && HD_T == 2048);
  const unsigned page16 = tag & 1u;
  const unsigned tag16 = ((ep >> 1) % 65535u) + 1u;
  uint4 dlo[4], dhi[4], ulo[4], uhi[4];
  for (int grp = 0; grp < groups; ++grp) {
    const int M = min(8, MT - grp * 8), r0 = grp * 8;
    const unsigned bb = grp * (gbar + 2 * NC_T);
    const half* const p0 = a.p0 + r0 * HD_T;
    const half* const pp1 = a.p1 ? a.p1 + r0 * HD_T : nullptr;
    const half* const res = a.res + r0 * KD_T;
    half* const res_out = a.res_out + r0 * KD_T;
    const half* const inj = a.inj + r0 * 4;
    half* const inj_out = a.inj_out + r0 * 4;
    half* const xn = a.xn + r0 * KD_T;
    half* const blk_out = a.blk_out + r0 * HD_T;
    float* const sq = a.sq + grp * NC_T * 8 * 4;
    float* const dpart = a.dpart + grp * NC_T * 8 * 96 * 4;
    uint2* ar[4];
    uint2* lora[4];
    uint2* hb[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      ar[q] = a.ar[q] + grp * AR_W;
      lora[q] = a.lora[q] + grp * LORA_W;
      hb[q] = a.hb[q] + grp * HB_W;
    }
    const half* const ox = a.ox ? a.ox + r0 * a.oldx : nullptr;
    const half* const gz = a.gz ? a.gz + r0 * a.ldz : nullptr;
    half* const gscr = a.gscr ? a.gscr + r0 * a.oG * 128 : nullptr;
    // ---- 1. all-reduce of the block output for columns [32i, 32i + 32). The
    // partial is loaded and pushed before the weight prefetch is issued, so the
    // cross-GPU stores are not queued behind it.
    const int row = warp, col = 32 * i + lane;
    const bool act = row < M;
    float v = 0.f;
    if constexpr (OF >= 0) {
      // HC weights are needed only after the producer: warm them into L2 behind
      // the GEMV stream.
      if (warp < 6)
        pf_l2(reinterpret_cast<const char*>(a.wd + (i * 6 + warp) * 4 * 64) +
              lane * 128);
      if (warp >= UP_W0)
        pf_l2(reinterpret_cast<const char*>(
                  a.wu + (i * UP_WARPS + warp - UP_W0) * 4 * 64) +
              lane * 128);
      extern __shared__ uint4 dsm[];
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      const int Kp = a.oG * 128;
      if (gz) {
        // rmsnorm_gated_exact (SiLU gate): (token, head) rows of 128 spread
        // over all CTAs, one warp per row, arithmetic identical to the
        // production kernel; published to a global scratch.
        const int heads = Kp / 128, nrows = M * heads;
        const uint2 wv = *reinterpret_cast<const uint2*>(a.gw + lane * 4);
        for (int rr = i * 8 + warp; rr < nrows; rr += NC_T * 8) {
          const int tok = rr / heads, hd = rr % heads;
          const uint2 xv = __ldg(reinterpret_cast<const uint2*>(
              ox + tok * a.oldx + hd * 128 + lane * 4));
          const uint2 zv = __ldg(reinterpret_cast<const uint2*>(
              gz + tok * a.ldz + hd * 128 + lane * 4));
          const half* xh = reinterpret_cast<const half*>(&xv);
          const half* zh = reinterpret_cast<const half*>(&zv);
          const half* wh = reinterpret_cast<const half*>(&wv);
          float values[4], gates[4], weights[4], sum = 0.0f;
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            values[q] = __half2float(xh[q]);
            gates[q] = __half2float(zh[q]);
            weights[q] = __half2float(wh[q]);
            sum = __fadd_rn(sum, __fmul_rn(values[q], values[q]));
          }
          for (int off = 16; off > 0; off >>= 1)
            sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffU, sum, off));
          sum = __shfl_sync(0xffffffffU, sum, 0);
          const float mean = __fmul_rn(sum, 1.0f / 128);
          const float inverse = rsqrtf(__fadd_rn(mean, a.geps));
          half outv[4];
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const float normalized =
                __fmul_rn(__fmul_rn(values[q], inverse), weights[q]);
            const float denominator = __fadd_rn(1.0f, expf(-gates[q]));
            outv[q] =
                __float2half_rn(__fmul_rn(normalized, gates[q] / denominator));
          }
          __stcg(
              reinterpret_cast<uint2*>(gscr + tok * Kp + hd * 128 + lane * 4),
              *reinterpret_cast<uint2*>(outv));
        }
        grid_bar(a.bar, bb + NC_T);
      }
      body6<OF, 8, 1>(a.oseg, i, true, warp, 0, 0, a.oG, 4 * a.oG, a.oG,
                      gz ? gscr : ox, gz ? Kp : a.oldx, M, dsm, nullptr, acc,
                      nullptr);
      __syncthreads();
      float* red = reinterpret_cast<float*>(dsm);
#pragma unroll
      for (int e = 0; e < 8; ++e) red[warp * 256 + lane * 8 + e] = acc[e];
      __syncthreads();
      float sum = 0.f;
#pragma unroll
      for (int k = 0; k < 8; ++k) sum += red[k * 256 + t];
      __syncthreads();
      {
        const int lv = t >> 3, e = t & 7;
        const int token = (e & 2) | ((lv & 16) ? 4 : 0) | (lv & 1);
        const int c = ((lv >> 2) & 3) * 8 +
                      ((e & 1) | (((lv >> 1) & 1) << 1) | ((e >> 2) << 2));
        red[token * 32 + c] = __half2float(__float2half_rn(sum));
      }
      __syncthreads();
      if (act) v = red[row * 32 + lane];
    }
    if (act) {
      if constexpr (PACKED_LL) {
        half loc_h = p0[row * HD_T + col];
        if (pp1) {
          loc_h = __float2half_rn(fminf(
              fmaxf(__half2float(loc_h) + __half2float(pp1[row * HD_T + col]),
                    -65504.f),
              65504.f));
        }
        v = __half2float(loc_h);
        const unsigned pkt =
            (tag16 << 16) | static_cast<unsigned>(__half_as_ushort(loc_h));
        const size_t mine =
            static_cast<size_t>(page16) * AR_W + (rk * NC_T + i) * 256 + t;
        st1(reinterpret_cast<unsigned*>(ar[p1]) + mine, pkt);
        st1(reinterpret_cast<unsigned*>(ar[p2]) + mine, pkt);
        st1(reinterpret_cast<unsigned*>(ar[p3]) + mine, pkt);
      } else {
        if constexpr (OF == -1) v = __half2float(p0[row * HD_T + col]);
        if (pp1) v += __half2float(pp1[row * HD_T + col]);
        if (FULL) {
          const int mine =
              (rk * NC_T + i) * 256 +
              t;  // slot of source rank s: (s * NC_T + i) * 256 + t
          st2(ar[p1] + mine, __float_as_uint(v), tag);
          st2(ar[p2] + mine, __float_as_uint(v), tag);
          st2(ar[p3] + mine, __float_as_uint(v), tag);
        } else {
          st2(ar[p1] + i * 256 + t, __float_as_uint(v), tag);
        }
      }
    }
    // Small operands of the combine are loaded before the weight prefetch as
    // well.
    half resv[4], nwv[4];
    float g[4];
    if (act) {
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        resv[b] = res[row * KD_T + b * HD_T + col];
        nwv[b] = a.nw[a.nw_full ? b * HD_T + col : col];
        g[b] = __half2float(inj[row * 4 + b]);
      }
      asm volatile(
          "" ::"h"(__half_as_ushort(resv[0])), "h"(__half_as_ushort(resv[1])),
          "h"(__half_as_ushort(resv[2])), "h"(__half_as_ushort(resv[3])),
          "h"(__half_as_ushort(nwv[0])), "h"(__half_as_ushort(nwv[3])),
          "f"(g[0]), "f"(g[3]));
#pragma unroll
      for (int b = 0; b < 4; ++b) g[b] = 2.0f * sigm(g[b] / 4.0f);
    }
    // ---- weight prefetch (independent of every exchange)
    if (grp == 0 && warp < 6) {
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint4* p = a.wd + ((i * 6 + warp) * 4 + s) * 64;
        dlo[s] = ldgv(p + lane);
        dhi[s] = ldgv(p + 32 + lane);
      }
    }
    // Up weights use one 128-byte line per lane (UP_WARPS x 4 KB).
    // The local schedule delays these requests until down weights are ready.
    if (!LOCAL_SCHEDULE && warp >= UP_W0) {
      const char* p = reinterpret_cast<const char*>(
          a.wu + (i * UP_WARPS + warp - UP_W0) * 4 * 64);
      pf_l2(p + lane * 128);
    }
    if (act) {
      if constexpr (PACKED_LL) {
        const unsigned* ar32_rk = reinterpret_cast<const unsigned*>(ar[rk]) +
                                  static_cast<size_t>(page16) * AR_W;
        unsigned u1, u2, u3;
        const auto start = clock64();
        do {
          asm volatile("ld.volatile.global.u32 %0, [%1];"
                       : "=r"(u1)
                       : "l"(ar32_rk + (p1 * NC_T + i) * 256 + t));
          asm volatile("ld.volatile.global.u32 %0, [%1];"
                       : "=r"(u2)
                       : "l"(ar32_rk + (p2 * NC_T + i) * 256 + t));
          asm volatile("ld.volatile.global.u32 %0, [%1];"
                       : "=r"(u3)
                       : "l"(ar32_rk + (p3 * NC_T + i) * 256 + t));
          if (clock64() - start > 4000000000LL) __trap();
        } while ((u1 >> 16) != tag16 || (u2 >> 16) != tag16 ||
                 (u3 >> 16) != tag16);
        const float x1 = __half2float(__ushort_as_half(u1 & 0xffffu));
        const float x2 = __half2float(__ushort_as_half(u2 & 0xffffu));
        const float x3 = __half2float(__ushort_as_half(u3 & 0xffffu));
        // Preserve (rank0 + rank1) + (rank2 + rank3), including operand order.
        const float near = (rk & 1) ? x1 + v : v + x1;
        const float far = (rk & 1) ? x3 + x2 : x2 + x3;
        v = (rk & 2) ? far + near : near + far;
      } else if constexpr (LOCAL_SCHEDULE) {
        // Issue the three independent peer loads before checking their tags.
        unsigned u1, u2, u3, e1, e2, e3;
        const auto start = clock64();
        do {
          asm volatile("ld.volatile.global.v2.u32 {%0,%1}, [%2];"
                       : "=r"(u1), "=r"(e1)
                       : "l"(ar[rk] + (p1 * NC_T + i) * 256 + t));
          asm volatile("ld.volatile.global.v2.u32 {%0,%1}, [%2];"
                       : "=r"(u2), "=r"(e2)
                       : "l"(ar[rk] + (p2 * NC_T + i) * 256 + t));
          asm volatile("ld.volatile.global.v2.u32 {%0,%1}, [%2];"
                       : "=r"(u3), "=r"(e3)
                       : "l"(ar[rk] + (p3 * NC_T + i) * 256 + t));
          if (clock64() - start > 4000000000LL) __trap();
        } while (e1 != tag || e2 != tag || e3 != tag);
        const float x1 = __uint_as_float(u1), x2 = __uint_as_float(u2),
                    x3 = __uint_as_float(u3);
        // Preserve (rank0 + rank1) + (rank2 + rank3), including operand order.
        const float near = (rk & 1) ? x1 + v : v + x1;
        const float far = (rk & 1) ? x3 + x2 : x2 + x3;
        v = (rk & 2) ? far + near : near + far;
      } else if (FULL) {
        float x[4];
#pragma unroll
        for (int s = 0; s < 4; ++s)
          x[s] = s == rk ? v
                         : __uint_as_float(
                               poll2(ar[rk] + (s * NC_T + i) * 256 + t, tag));
        v = (x[0] + x[1]) + (x[2] + x[3]);
      } else {
        v = v + __uint_as_float(poll2(ar[rk] + i * 256 + t, tag));
        const int slot = (NC_T + i) * 256 + t;
        st2(ar[p2] + slot, __float_as_uint(v), tag);
        v = v + __uint_as_float(poll2(ar[rk] + slot, tag));
      }
    }
    __shared__ __align__(16) half xs[8][128 + 8];
    __shared__ __align__(16) half ls[8][LORA_T + 8];
    __shared__ float red[6][8][LOCAL_SCHEDULE ? 33 : 32];
    __shared__ __align__(16) half tout[8][8];
    __shared__ float rr[8][4];
    TS(1);
    // ---- 2. combine; pre-scale each CTA's 32-col tile by its local RMS so
    // fp16(o / lsc * (1 + w)) neither clips large residuals nor underflows
    // small streams before the cross-CTA rrms is known.
    float o[4];
    {
      const float B =
          __half2float(__float2half_rn(fminf(fmaxf(v, -65504.f), 65504.f)));
      float sums[4];
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const float h_f =
            fminf(fmaxf(__half2float(resv[b]) + B * g[b], -65504.f), 65504.f);
        const half h = __float2half_rn(h_f);
        o[b] = __half2float(h);
        if (act) res_out[row * KD_T + b * HD_T + col] = h;
        sums[b] = act ? o[b] * o[b] : 0.f;
      }
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) {
#pragma unroll
        for (int b = 0; b < 4; ++b)
          sums[b] += __shfl_xor_sync(0xffffffff, sums[b], s);
      }
      if (lane == 0 && act) {
        *reinterpret_cast<float4*>(sq + (i * 8 + row) * 4) =
            make_float4(sums[0], sums[1], sums[2], sums[3]);
      }
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const float inv_lsc = rsqrtf(sums[b] * (1.f / 32.f) + a.eps);
        const float lsc = __frcp_rn(inv_lsc);
        if (lane == 0) rr[row][b] = act ? lsc : 0.f;
        const float o_scaled = o[b] * inv_lsc;
        const float xs_f =
            fminf(fmaxf(o_scaled + o_scaled * __half2float(nwv[b]), -65504.f),
                  65504.f);
        xs[row][b * 32 + lane] =
            act ? __float2half_rn(xs_f) : __float2half_rn(0.f);
      }
    }
    __syncthreads();
    TS(2);
    if (LOCAL_SCHEDULE && warp >= UP_W0) {
      const char* p = reinterpret_cast<const char*>(
          a.wu + (i * UP_WARPS + warp - UP_W0) * 4 * 64);
      pf_l2(p + lane * 128);
    }
    // ---- 3. per-stream HC down partials over this CTA's 128 K rows (stream b
    // = k_local / 32), rescaled in FP32 by each stream's local RMS lsc
    if (warp < 6) {
      const int tile = warp >> 1, kh = warp & 1;
      float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
            acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int k = (kh * 4 + s) * 16;
        const uint4 x0 = *reinterpret_cast<const uint4*>(&xs[r8][k]);
        const uint4 x1 = *reinterpret_cast<const uint4*>(&xs[r8][k + 8]);
        float (&acc)[8] = s < 2 ? acc0 : acc1;
        mma(acc, x0.x, x0.y, dlo[s].x, dlo[s].y);
        mma(acc, x0.z, x0.w, dlo[s].z, dlo[s].w);
        mma(acc, x1.x, x1.y, dhi[s].x, dhi[s].y);
        mma(acc, x1.z, x1.w, dhi[s].z, dhi[s].w);
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int rw = (e & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int n = tile * 32 + quad * 8 +
                      ((e & 1) | (((lane >> 1) & 1) << 1) | ((e >> 2) << 2));
        if (rw < M) {
          *reinterpret_cast<float2*>(dpart + ((i * 8 + rw) * 96 + n) * 4 +
                                     2 * kh) =
              make_float2(acc0[e] * rr[rw][2 * kh],
                          acc1[e] * rr[rw][2 * kh + 1]);
        }
      }
    }
    TS(3);
    const unsigned gb = (OF >= 0 && gz) ? NC_T : 0;
    if constexpr (LOCAL_SCHEDULE)
      grid_bar_epoch(a.bar + 2, base + grp * 2 * NC_T + NC_T);
    else
      grid_bar(a.bar, bb + gb + NC_T);
    TS(4);
    // The split-K partials of this warp's first output do not depend on rrms:
    // load them now so the two L2 round trips (sq for rrms, dpart for the
    // reduction) overlap.
    auto valid = [](int q, int n) {
      return n < LOCAL_LORA || (q == 3 && n < LOCAL_LORA + 4);
    };
    const int oi0 = i + NC_T * warp;
    const bool has0 = oi0 < M * 96 && valid(rk, oi0 % 96);
    float4 pre[J_CNT];
#pragma unroll
    for (int j = 0; j < J_CNT; ++j)
      pre[j] = has0 && lane + 32 * j < NC_T
                   ? ldcg4(reinterpret_cast<const float4*>(dpart) +
                           ((lane + 32 * j) * 8 + oi0 / 96) * 96 + oi0 % 96)
                   : make_float4(0.f, 0.f, 0.f, 0.f);
    // ---- 4. rrms; xn for the up mix; split-K + stream reduction lora = sum_b
    // rrms_b * P_b
    if (act) {
      float4 qs[J_CNT];
#pragma unroll
      for (int j = 0; j < J_CNT; ++j)
        qs[j] = lane + 32 * j < NC_T
                    ? __ldcg(reinterpret_cast<const float4*>(sq) +
                             (lane + 32 * j) * 8 + row)
                    : make_float4(0.f, 0.f, 0.f, 0.f);
      float sums[4] = {0.f, 0.f, 0.f, 0.f};
      if constexpr (LOCAL_SCHEDULE) {
#pragma unroll
        for (int j = 0; j < J_CNT; ++j) {
          sums[0] += qs[j].x;
          sums[1] += qs[j].y;
          sums[2] += qs[j].z;
          sums[3] += qs[j].w;
        }
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
#pragma unroll
          for (int b = 0; b < 4; ++b)
            sums[b] += __shfl_xor_sync(0xffffffff, sums[b], s);
        }
      }
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        float q;
        if constexpr (LOCAL_SCHEDULE) {
          q = sums[b];
        } else {
          auto comp = [&](const float4& f) {
            return b == 0 ? f.x : b == 1 ? f.y : b == 2 ? f.z : f.w;
          };
          q = 0.f;
#pragma unroll
          for (int j = 0; j < J_CNT; ++j) q += comp(qs[j]);
#pragma unroll
          for (int s = 16; s > 0; s >>= 1)
            q += __shfl_xor_sync(0xffffffff, q, s);
        }
        const float rrms = rsqrtf(q / HD_T + a.eps);
        if (lane == 0) rr[row][b] = rrms;
        float y = o[b] * rrms;
        y += y * __half2float(nwv[b]);
        xn[row * KD_T + b * HD_T + col] = __float2half_rn(y);
      }
    }
    __syncthreads();
    TS(9);
    auto gcol = [](int q, int n) {
      return n < LOCAL_LORA ? q * LOCAL_LORA + n : LORA_T + n - LOCAL_LORA;
    };
    for (int oi = i + NC_T * warp; oi < M * 96; oi += NC_T * 8) {
      const int rw = oi / 96, n = oi % 96;
      if (!valid(rk, n)) continue;
      float pb[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int j = 0; j < J_CNT; ++j)
        if (lane + 32 * j < NC_T) {
          const float4 pv =
              oi == oi0 ? pre[j]
                        : __ldcg(reinterpret_cast<const float4*>(dpart) +
                                 ((lane + 32 * j) * 8 + rw) * 96 + n);
          pb[0] += pv.x;
          pb[1] += pv.y;
          pb[2] += pv.z;
          pb[3] += pv.w;
        }
#pragma unroll
      for (int s = 16; s > 0; s >>= 1)
#pragma unroll
        for (int b = 0; b < 4; ++b)
          pb[b] += __shfl_xor_sync(0xffffffff, pb[b], s);
      float q = 0.f;
#pragma unroll
      for (int b = 0; b < 4; ++b) q = fmaf(rr[rw][b], pb[b], q);
      half hv;
      if (n < LOCAL_LORA) {
        const float xx = q * 0.25f;
        hv = __float2half_rn(xx * sigm(xx));
      } else {
        hv = __float2half_rn(q);
      }
      if (oi == oi0) TS(10);
      const int pos = rw * LW_T + gcol(rk, n);
      const unsigned w = __half_as_ushort(hv);
      if constexpr (PACKED_LL) {
        const unsigned pkt = (tag16 << 16) | w;
        const size_t lpos = static_cast<size_t>(page16) * LORA_W + pos;
        if (lane == 0) st1(reinterpret_cast<unsigned*>(lora[rk]) + lpos, pkt);
        if (lane == 1) st1(reinterpret_cast<unsigned*>(lora[p1]) + lpos, pkt);
        if (lane == 2) st1(reinterpret_cast<unsigned*>(lora[p2]) + lpos, pkt);
        if (lane == 3) st1(reinterpret_cast<unsigned*>(lora[p3]) + lpos, pkt);
      } else {
        if (lane == 0) st2(lora[rk] + pos, w, tag);
        if (lane == 1) st2(lora[p1] + pos, w, tag);
        if (lane == 2) st2(lora[p2] + pos, w, tag);
        if (FULL && lane == 3) st2(lora[p3] + pos, w, tag);
      }
    }
    TS(5);
    if (grp == 0 && warp >= UP_W0) {
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint4* p = a.wu + ((i * UP_WARPS + warp - UP_W0) * 4 + s) * 64;
        ulo[s] = ldgv(p + lane);
        uhi[s] = ldgv(p + 32 + lane);
      }
    }
    // ---- 5. HC up: collect the full lora, then gate-mix the rank's hidden
    // slice Each CTA polls a 1/NC_T share of the lora + injection words, then
    // one intra-GPU barrier, then every CTA bulk-reads the (now complete)
    // buffer. Avoids NC_T CTAs spinning on the same lines. The poll pass also
    // forwards r^1's columns to r^2 (r^2's diagonal).
    if constexpr (PACKED_LL) {
      const unsigned* lora32_rk = reinterpret_cast<const unsigned*>(lora[rk]) +
                                  static_cast<size_t>(page16) * LORA_W;
      for (int idx = i * 256 + t; idx < M * LORA_INJ; idx += NC_T * 256) {
        const int pos = (idx / LORA_INJ) * LW_T + idx % LORA_INJ;
        (void)poll1_tag16(lora32_rk + pos, tag16);
      }
      grid_bar_epoch(a.bar + 2, base + grp * 2 * NC_T + 2 * NC_T);
      for (int idx = t; idx < M * LORA_T; idx += 256) {
        const int rw = idx / LORA_T, c = idx % LORA_T;
        ls[rw][c] = __ushort_as_half(static_cast<unsigned short>(
            __ldcg(lora32_rk + rw * LW_T + c) & 0xffffu));
      }
      for (int idx = t; idx < (8 - M) * LORA_T; idx += 256)
        ls[M + idx / LORA_T][idx % LORA_T] = __float2half_rn(0.f);
      if (i == 0 && t < M * 4)
        inj_out[t] = __ushort_as_half(static_cast<unsigned short>(
            __ldcg(lora32_rk + (t >> 2) * LW_T + LORA_T + (t & 3)) & 0xffffu));
    } else {
      for (int idx = i * 256 + t; idx < M * LORA_INJ; idx += NC_T * 256) {
        const int pos = (idx / LORA_INJ) * LW_T + idx % LORA_INJ,
                  c = idx % LORA_INJ;
        const unsigned w = poll2(lora[rk] + pos, tag);
        if (!FULL &&
            ((c >= LOCAL_LORA * p1 && c < LOCAL_LORA * p1 + LOCAL_LORA) ||
             (p1 == 3 && c >= LORA_T)))
          st2(lora[p2] + pos, w, tag);
      }
      if constexpr (LOCAL_SCHEDULE)
        grid_bar_epoch(a.bar + 2, base + grp * 2 * NC_T + 2 * NC_T);
      else
        grid_bar(a.bar, bb + gb + 2 * NC_T);
      for (int idx = t; idx < M * LORA_T; idx += 256) {
        const int rw = idx / LORA_T, c = idx % LORA_T;
        ls[rw][c] = __ushort_as_half(
            static_cast<unsigned short>(__ldcg(lora[rk] + rw * LW_T + c).x));
      }
      for (int idx = t; idx < (8 - M) * LORA_T; idx += 256)
        ls[M + idx / LORA_T][idx % LORA_T] = __float2half_rn(0.f);
      if (i == 0 && t < M * 4)
        inj_out[t] = __ushort_as_half(static_cast<unsigned short>(
            __ldcg(lora[rk] + (t >> 2) * LW_T + LORA_T + (t & 3)).x));
    }
    __syncthreads();
    TS(6);
    if (warp >= UP_W0) {
      const int uw = warp - UP_W0;
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int k = (uw * 4 + s) * 16;
        const uint4 x0 = *reinterpret_cast<const uint4*>(&ls[r8][k]);
        const uint4 x1 = *reinterpret_cast<const uint4*>(&ls[r8][k + 8]);
        mma(acc, x0.x, x0.y, ulo[s].x, ulo[s].y);
        mma(acc, x0.z, x0.w, ulo[s].z, ulo[s].w);
        mma(acc, x1.x, x1.y, uhi[s].x, uhi[s].y);
        mma(acc, x1.z, x1.w, uhi[s].z, uhi[s].w);
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        if constexpr (LOCAL_SCHEDULE) {
          const int rw = (e & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
          const int hh = (e & 1) | (lane & 2) | (e & 4);
          // The padded row stride avoids bank conflicts for both layouts.
          red[uw][rw][quad * 8 + hh] = acc[e];
        } else {
          red[uw][e][lane] = acc[e];
        }
      }
    }
    __syncthreads();
    if constexpr (LOCAL_SCHEDULE) {
      // One warp owns a row, including all four streams for each hidden column.
      // It retains the UP_WARPS-part sum and four-stream FMA order, then sends
      // the packed output directly without another shared-memory rendezvous.
      if (warp < M) {
        const int hh = lane & 7, stream = lane >> 3;
        float acc = red[0][warp][lane];
#pragma unroll
        for (int q = 1; q < UP_WARPS; ++q) acc += red[q][warp][lane];
        const int h = SLICE_W * rk + 8 * i + hh;
        const float sg = sigm(__half2float(__float2half_rn(acc)));
        const float xv =
            __half2float(__ldcg(xn + warp * KD_T + stream * HD_T + h));
        float mixed = 0.f;
#pragma unroll
        for (int b = 0; b < 4; ++b)
          mixed = fmaf(__shfl_sync(0xffffffff, sg, b * 8 + hh),
                       __shfl_sync(0xffffffff, xv, b * 8 + hh), mixed);
        const unsigned bits = __half_as_ushort(__float2half_rn(mixed * 0.25f));
        const unsigned packed =
            bits | (__shfl_down_sync(0xffffffff, bits, 1) << 16);
        const unsigned upper = __shfl_down_sync(0xffffffff, packed, 2);
        if (lane < 8 && !(lane & 3)) {
          st4(hb[p1] + (warp * HD_T + h) / 2, packed, upper, tag);
          st4(hb[p2] + (warp * HD_T + h) / 2, packed, upper, tag);
          st4(hb[p3] + (warp * HD_T + h) / 2, packed, upper, tag);
          *reinterpret_cast<uint2*>(blk_out + warp * HD_T + h) =
              make_uint2(packed, upper);
        }
      }
      TS(7);
    } else {
      if (warp == 0) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          float acc = red[0][e][lane];
#pragma unroll
          for (int q = 1; q < UP_WARPS; ++q) acc += red[q][e][lane];
          const int rw = (e & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
          const int hh = (e & 1) | (((lane >> 1) & 1) << 1) | ((e >> 2) << 2);
          const int h = SLICE_W * rk + 8 * i + hh;
          const float sg = sigm(__half2float(__float2half_rn(acc)));
          const float xv =
              rw < M ? __half2float(__ldcg(xn + rw * KD_T + quad * HD_T + h))
                     : 0.f;
          float mixed = 0.f;
#pragma unroll
          for (int b = 0; b < 4; ++b) {
            const int src = (lane & ~12) | (b << 2);
            mixed = fmaf(__shfl_sync(0xffffffff, sg, src),
                         __shfl_sync(0xffffffff, xv, src), mixed);
          }
          if (quad == 0) tout[rw][hh] = __float2half_rn(divf(mixed, 4.0f));
        }
      }
      __syncthreads();
      TS(7);
      // push own 8 hidden columns (two 8-byte LL words per 4 halves) to r^1,
      // r^2 and the local output
      if (t < 2 * M) {
        const int rw = t >> 1, h4 = (t & 1) * 4, h = SLICE_W * rk + 8 * i + h4;
        const uint2 d = *reinterpret_cast<const uint2*>(&tout[rw][h4]);
        st4(hb[p1] + (rw * HD_T + h) / 2, d.x, d.y, tag);
        st4(hb[p2] + (rw * HD_T + h) / 2, d.x, d.y, tag);
        if (FULL) st4(hb[p3] + (rw * HD_T + h) / 2, d.x, d.y, tag);
        *reinterpret_cast<uint2*>(blk_out + rw * HD_T + h) = d;
      }
    }
    if (FULL) {
      if (t >= 32 && t < 32 + 6 * M) {  // collect the three peer slices
        const int u = t - 32, k = u % 3,
                  src = k == 0   ? p1
                        : k == 1 ? p2
                                 : p3,
                  rw = (u / 3) >> 1;
        const int h = SLICE_W * src + 8 * i + ((u / 3) & 1) * 4;
        const uint2 d = poll4(hb[rk] + (rw * HD_T + h) / 2, tag);
        *reinterpret_cast<uint2*>(blk_out + rw * HD_T + h) = d;
      }
    } else {
      if (t >= 32 && t < 32 + 2 * M) {  // forward r^1's slice to r^2
        const int u = t - 32, rw = u >> 1,
                  h = SLICE_W * p1 + 8 * i + (u & 1) * 4;
        const uint2 d = poll4(hb[rk] + (rw * HD_T + h) / 2, tag);
        st4(hb[p2] + (rw * HD_T + h) / 2, d.x, d.y, tag);
        *reinterpret_cast<uint2*>(blk_out + rw * HD_T + h) = d;
      }
      if (t >= 64 && t < 64 + 4 * M) {  // collect r^2 and r^3 slices
        const int u = t - 64, src = (u & 2) ? p3 : p2, rw = u >> 2,
                  h = SLICE_W * src + 8 * i + (u & 1) * 4;
        const uint2 d = poll4(hb[rk] + (rw * HD_T + h) / 2, tag);
        *reinterpret_cast<uint2*>(blk_out + rw * HD_T + h) = d;
      }
    }
    // Shared staging is reused by the next group.
    __syncthreads();
  }  // row group
  TS(8);
  if constexpr (LOCAL_SCHEDULE) {
    // All CTAs read ep/base before the first grid barrier completes. The next
    // same-stream kernel starts after every CTA finishes, so one writer can
    // publish the next epoch without an arrival counter or final CTA join.
    // Separate counter words keep interleaved legacy/local calls valid.
    if (i == 0 && t == 0) {
      a.bar[3] = base + 2 * NC_T * groups;
      a.seq[0] = tag;
    }
  } else if (t == 0) {
    __threadfence();
    if (atomicAdd(a.bar + 1, 1u) == NC_T - 1) {
      a.bar[0] = 0;
      a.bar[1] = 0;
      __threadfence();
      atomicExch(a.seq, ep + 1);
    }
  }
}
// Dedicated H=2048, M<=8, full-mesh, local-schedule HCX kernel.
// QPN8_MODE: 0 = plain p0/p1, 1 = fused K=1024->N=2048 row-group INT8 QPN8
// (ofmt=100), 2 = fused K=1024->N=2048 block-128x128 FP8 QPN8 (ofmt=101).
// Eliminates 40 separate out_proj/o_proj launches + p0 HBM roundtrips,
// multi-group loop/register bloat, dead wd tile-2 on ranks 0..2, uncoalesced
// sq/dpart striding, 512->768 Stage-4 modulo loop, scalar lora pushes, and
// Grid Barrier #2 (when M==8 via CTA-0 lora_rk poll + release).
__device__ __forceinline__ void fp8x8_to_half2x4_hcx(uint2 q, half2 out[4]) {
  constexpr unsigned kSign = 0x80008000u;
  constexpr unsigned kExponentMantissa = 0x3f803f80u;
  unsigned permuted[4];
  permuted[0] = __byte_perm(q.x, q.y, 0x0400);
  permuted[1] = __byte_perm(q.x, q.y, 0x0501);
  permuted[2] = __byte_perm(q.x, q.y, 0x0602);
  permuted[3] = __byte_perm(q.x, q.y, 0x0703);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const unsigned value =
        ((permuted[k] << 8) & kSign) | ((permuted[k] << 7) & kExponentMantissa);
    out[k] = *reinterpret_cast<const half2*>(&value);
  }
}

__device__ __forceinline__ void int8x8_to_half2x4_hcx(uint2 q, half2 out[4]) {
  constexpr unsigned kMask = 0x00ff00ffu;
  constexpr unsigned kExp8 = 0x48004800u;
  const half2 kNine = __float2half2_rn(9.0f);
  unsigned permuted[4];
  permuted[0] = (__byte_perm(q.x, q.y, 0x0400) & kMask) | kExp8;
  permuted[1] = (__byte_perm(q.x, q.y, 0x0501) & kMask) | kExp8;
  permuted[2] = (__byte_perm(q.x, q.y, 0x0602) & kMask) | kExp8;
  permuted[3] = (__byte_perm(q.x, q.y, 0x0703) & kMask) | kExp8;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    out[k] = __hsub2(*reinterpret_cast<const half2*>(&permuted[k]), kNine);
  }
}

template <int QPN8_MODE = 0>
__global__ __launch_bounds__(256, 1) void hcx_kernel_h2048_m8(Args a) {
  constexpr int HD_T = 2048;
  constexpr int KD_T = 8192;
  constexpr int NC_T = 64;
  constexpr int LORA_T = 256;
  constexpr int LOCAL_LORA = 64;
  constexpr int LW_PACKED = 260;  // 65 uint4s/row (64 lora + 1 inj)
  constexpr int SLICE_W = 512;
  constexpr int AR_W = 4 * NC_T * 256;
  constexpr int LORA_W = 8 * LW_PACKED;

  TS(0);
  const int i = blockIdx.x, t = threadIdx.x, warp = t >> 5, lane = t & 31;
  const int M = a.M, rk = a.rank, p1 = rk ^ 1, p2 = rk ^ 2, p3 = rk ^ 3;
  const unsigned ep = ldv(a.seq), tag = ep + 1u;
  const unsigned base = ldv(a.bar + 3);
  const unsigned page16 = tag & 1u;
  const unsigned tag16 = ((ep >> 1) % 65535u) + 1u;
  const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0), quad = (lane >> 2) & 3;

  unsigned* const ar_rk = reinterpret_cast<unsigned*>(a.ar[rk]) +
                          static_cast<size_t>(page16) * AR_W;
  unsigned* const ar_p1 = reinterpret_cast<unsigned*>(a.ar[p1]) +
                          static_cast<size_t>(page16) * AR_W;
  unsigned* const ar_p2 = reinterpret_cast<unsigned*>(a.ar[p2]) +
                          static_cast<size_t>(page16) * AR_W;
  unsigned* const ar_p3 = reinterpret_cast<unsigned*>(a.ar[p3]) +
                          static_cast<size_t>(page16) * AR_W;
  unsigned* const lora_rk = reinterpret_cast<unsigned*>(a.lora[rk]) +
                            static_cast<size_t>(page16) * LORA_W;
  unsigned* const lora_p1 = reinterpret_cast<unsigned*>(a.lora[p1]) +
                            static_cast<size_t>(page16) * LORA_W;
  unsigned* const lora_p2 = reinterpret_cast<unsigned*>(a.lora[p2]) +
                            static_cast<size_t>(page16) * LORA_W;
  unsigned* const lora_p3 = reinterpret_cast<unsigned*>(a.lora[p3]) +
                            static_cast<size_t>(page16) * LORA_W;
  uint2* const hb_rk = a.hb[rk];
  uint2* const hb_p1 = a.hb[p1];
  uint2* const hb_p2 = a.hb[p2];
  uint2* const hb_p3 = a.hb[p3];

  __shared__ __align__(16) half xs[8][128 + 8];
  __shared__ union {
    struct {
      __align__(16) half ls[8][LORA_T + 8];
      float red[4][8][33];
    } st5;
    float o_part[8][256];
  } sh;
  __shared__ float rr[8][4];
  __shared__ __align__(16) half s_oscale[8][32];
  __shared__ __align__(16) unsigned s_lora_pkt[8];
  __shared__ __align__(16) unsigned s_inj_pkt[4];

  const int wd_warps = (rk == 3) ? 6 : 4;
  const int row = warp, col = 32 * i + lane;
  const bool act = row < M;
  float v = 0.f;

  // ---- 0. Optional fused K=1024 -> N=2048 QPN8 output projection.
  // Each of the 8 warps owns exactly one K=128 scale group (kb = warp), so
  // dequantize + MMA runs with ZERO __hmul2 inside the 8-step loop and applies
  // the exact FP32 scale during the 8-warp reduction.
  if constexpr (QPN8_MODE > 0) {
    if (warp < wd_warps) {
      pf_l2(reinterpret_cast<const char*>(a.wd + (i * 6 + warp) * 4 * 64) +
            lane * 128);
    }
    const half* const oscale = reinterpret_cast<const half*>(a.oseg.scale);
    half my_oscale = __float2half_rn(0.f);
    if constexpr (QPN8_MODE == 1) {
      my_oscale = __ldg(oscale + static_cast<size_t>(warp) * HD_T + col);
    } else if (lane == 0) {
      my_oscale = __ldg(oscale + static_cast<size_t>(warp) * NC_T + i);
    }
    const uint4* const code_ptr =
        a.oseg.codes + static_cast<size_t>(i) * 64 * 32 + lane;
    const half* const ox_row =
        (r8 < M) ? (a.ox + static_cast<size_t>(r8) * a.oldx) : nullptr;
    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint4 packed_cur = __ldcs(code_ptr + static_cast<size_t>(warp * 8) * 32);
#pragma unroll 4
    for (int step = 0; step < 8; ++step) {
      const int g = warp * 8 + step;
      uint4 packed_nxt;
      if (step < 7) {
        packed_nxt = __ldcs(code_ptr + static_cast<size_t>(g + 1) * 32);
      }
      uint4 a01 = make_uint4(0u, 0u, 0u, 0u);
      uint4 a23 = make_uint4(0u, 0u, 0u, 0u);
      if (ox_row) {
        a01 = __ldg(reinterpret_cast<const uint4*>(ox_row + g * 16));
        a23 = __ldg(reinterpret_cast<const uint4*>(ox_row + g * 16 + 8));
      }
      half2 bw[8];
      if constexpr (QPN8_MODE == 1) {
        int8x8_to_half2x4_hcx(make_uint2(packed_cur.x, packed_cur.y), bw + 0);
        int8x8_to_half2x4_hcx(make_uint2(packed_cur.z, packed_cur.w), bw + 4);
      } else {
        fp8x8_to_half2x4_hcx(make_uint2(packed_cur.x, packed_cur.y), bw + 0);
        fp8x8_to_half2x4_hcx(make_uint2(packed_cur.z, packed_cur.w), bw + 4);
      }
      if (step < 7) packed_cur = packed_nxt;
      const unsigned* const B = reinterpret_cast<const unsigned*>(bw);
      mma(acc0, a01.x, a01.y, B[0], B[1]);
      mma(acc1, a01.z, a01.w, B[2], B[3]);
      mma(acc0, a23.x, a23.y, B[4], B[5]);
      mma(acc1, a23.z, a23.w, B[6], B[7]);
    }
    if constexpr (QPN8_MODE == 1) {
      s_oscale[warp][lane] = my_oscale;
    } else if (lane == 0) {
      s_oscale[warp][0] = my_oscale;
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int out_row = (e & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int out_col = (e & 1) | (((lane >> 1) & 1) << 1) | ((e >> 2) << 2);
      sh.o_part[warp][out_row * 32 + quad * 8 + out_col] = acc0[e] + acc1[e];
    }
    __syncthreads();
    if (act) {
      float sum = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        const half sv = (QPN8_MODE == 1) ? s_oscale[w][lane] : s_oscale[w][0];
        sum = fmaf(sh.o_part[w][t], __half2float(sv), sum);
      }
      half loc_h = __float2half_rn(fminf(fmaxf(sum, -65504.f), 65504.f));
      if (a.p1) {
        loc_h = __float2half_rn(fminf(
            fmaxf(__half2float(loc_h) + __half2float(a.p1[row * HD_T + col]),
                  -65504.f),
            65504.f));
      }
      v = __half2float(loc_h);
      const unsigned pkt =
          (tag16 << 16) | static_cast<unsigned>(__half_as_ushort(loc_h));
      const int mine = (rk * NC_T + i) * 256 + t;
      st1(ar_p1 + mine, pkt);
      st1(ar_p2 + mine, pkt);
      st1(ar_p3 + mine, pkt);
    }
  } else {
    // ---- 1. All-reduce push of block output for columns [32i, 32i + 32)
    if (act) {
      half loc_h = a.p0[row * HD_T + col];
      if (a.p1) {
        loc_h = __float2half_rn(fminf(
            fmaxf(__half2float(loc_h) + __half2float(a.p1[row * HD_T + col]),
                  -65504.f),
            65504.f));
      }
      v = __half2float(loc_h);
      const unsigned pkt =
          (tag16 << 16) | static_cast<unsigned>(__half_as_ushort(loc_h));
      const int mine = (rk * NC_T + i) * 256 + t;
      st1(ar_p1 + mine, pkt);
      st1(ar_p2 + mine, pkt);
      st1(ar_p3 + mine, pkt);
    }
  }

  // Load combine operands before weight prefetch.
  half resv[4], nwv[4];
  float g[4];
  if (act) {
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      resv[b] = a.res[row * KD_T + b * HD_T + col];
      nwv[b] = a.nw[a.nw_full ? b * HD_T + col : col];
      g[b] = __half2float(a.inj[row * 4 + b]);
    }
    asm volatile("" ::"h"(__half_as_ushort(resv[0])),
                 "h"(__half_as_ushort(resv[1])), "h"(__half_as_ushort(resv[2])),
                 "h"(__half_as_ushort(resv[3])), "h"(__half_as_ushort(nwv[0])),
                 "h"(__half_as_ushort(nwv[3])), "f"(g[0]), "f"(g[3]));
#pragma unroll
    for (int b = 0; b < 4; ++b) g[b] = 2.0f * sigm(g[b] / 4.0f);
  }

  // Prefetch HC down weights only for active warps (strip dead tile-2 on rk<3).
  // wlo/whi are reused for HC up weights after Stage 3 completes.
  uint4 wlo[4], whi[4];
  if (warp < wd_warps) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint4* p = a.wd + ((i * 6 + warp) * 4 + s) * 64;
      wlo[s] = ldgv(p + lane);
      whi[s] = ldgv(p + 32 + lane);
    }
  }

  // Interleaved early-exit poll of all three peers so each peer is read once
  // it arrives.
  if (act) {
    const unsigned* const a1 = ar_rk + (p1 * NC_T + i) * 256 + t;
    const unsigned* const a2 = ar_rk + (p2 * NC_T + i) * 256 + t;
    const unsigned* const a3 = ar_rk + (p3 * NC_T + i) * 256 + t;
    unsigned u1 = 0u, u2 = 0u, u3 = 0u;
    bool ok1 = false, ok2 = false, ok3 = false;
    const auto start = clock64();
    while (!(ok1 && ok2 && ok3)) {
      if (!ok1) {
        asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(u1) : "l"(a1));
        ok1 = (u1 >> 16) == tag16;
      }
      if (!ok2) {
        asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(u2) : "l"(a2));
        ok2 = (u2 >> 16) == tag16;
      }
      if (!ok3) {
        asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(u3) : "l"(a3));
        ok3 = (u3 >> 16) == tag16;
      }
      if (!(ok1 && ok2 && ok3) && clock64() - start > 4000000000LL) __trap();
    }
    const float x1 = __half2float(__ushort_as_half(u1 & 0xffffu));
    const float x2 = __half2float(__ushort_as_half(u2 & 0xffffu));
    const float x3 = __half2float(__ushort_as_half(u3 & 0xffffu));
    const float near = (rk & 1) ? x1 + v : v + x1;
    const float far = (rk & 1) ? x3 + x2 : x2 + x3;
    v = (rk & 2) ? far + near : near + far;
  }

  TS(1);

  // ---- 2. Combine + coalesced sq_t[row][i] + pre-scaled xs
  float4* const sq4 = reinterpret_cast<float4*>(a.sq);
  float o[4];
  {
    const float B =
        __half2float(__float2half_rn(fminf(fmaxf(v, -65504.f), 65504.f)));
    float sums[4];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const float h_f =
          fminf(fmaxf(__half2float(resv[b]) + B * g[b], -65504.f), 65504.f);
      const half h = __float2half_rn(h_f);
      o[b] = __half2float(h);
      if (act) a.res_out[row * KD_T + b * HD_T + col] = h;
      sums[b] = act ? o[b] * o[b] : 0.f;
    }
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
#pragma unroll
      for (int b = 0; b < 4; ++b)
        sums[b] += __shfl_xor_sync(0xffffffff, sums[b], s);
    }
    if (lane == 0 && act) {
      sq4[row * NC_T + i] = make_float4(sums[0], sums[1], sums[2], sums[3]);
    }
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const float inv_lsc = rsqrtf(sums[b] * (1.f / 32.f) + a.eps);
      const float lsc = __frcp_rn(inv_lsc);
      if (lane == 0) rr[row][b] = act ? lsc : 0.f;
      const float o_scaled = o[b] * inv_lsc;
      const float xs_f = fminf(
          fmaxf(o_scaled + o_scaled * __half2float(nwv[b]), -65504.f), 65504.f);
      xs[row][b * 32 + lane] =
          act ? __float2half_rn(xs_f) : __float2half_rn(0.f);
    }
  }
  __syncthreads();
  TS(2);

  // Warm HC up weights into L2 while down MMA runs.
  if (warp >= 4) {
    const char* p =
        reinterpret_cast<const char*>(a.wu + (i * 4 + (warp - 4)) * 4 * 64);
    pf_l2(p + lane * 128);
  }

  // ---- 3. HC down MMA -> coalesced dpart_t[rw][n][i][4]
  const int max_n = (rk == 3) ? 68 : 64;
  if (warp < wd_warps) {
    const int tile = warp >> 1, kh = warp & 1;
    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int k = (kh * 4 + s) * 16;
      const uint4 x0 = *reinterpret_cast<const uint4*>(&xs[r8][k]);
      const uint4 x1 = *reinterpret_cast<const uint4*>(&xs[r8][k + 8]);
      float (&acc)[8] = s < 2 ? acc0 : acc1;
      mma(acc, x0.x, x0.y, wlo[s].x, wlo[s].y);
      mma(acc, x0.z, x0.w, wlo[s].z, wlo[s].w);
      mma(acc, x1.x, x1.y, whi[s].x, whi[s].y);
      mma(acc, x1.z, x1.w, whi[s].z, whi[s].w);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int rw = (e & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int n = tile * 32 + quad * 8 +
                    ((e & 1) | (((lane >> 1) & 1) << 1) | ((e >> 2) << 2));
      if (rw < M && n < max_n) {
        *reinterpret_cast<float2*>(a.dpart + ((rw * 68 + n) * NC_T + i) * 4 +
                                   2 * kh) =
            make_float2(acc0[e] * rr[rw][2 * kh], acc1[e] * rr[rw][2 * kh + 1]);
      }
    }
  }
  TS(3);
  grid_bar_epoch(a.bar + 2, base + NC_T);
  TS(4);

  // ---- 4. Exact 1:1 512-warp Stage 4 + coalesced sq_t rrms + coalesced lora
  // push
  const int rw4 = i >> 3;
  const int blk8 = i & 7;
  const int n4 = blk8 * 8 + warp;
  const bool has4 = rw4 < M;
  const float4* const dp4 = reinterpret_cast<const float4*>(a.dpart);

  // Overlap coalesced dpart_t preload with sq_t rrms loads.
  const float4 pre0 = has4 ? ldcg4(dp4 + (rw4 * 68 + n4) * NC_T + lane)
                           : make_float4(0.f, 0.f, 0.f, 0.f);
  const float4 pre1 = has4 ? ldcg4(dp4 + (rw4 * 68 + n4) * NC_T + 32 + lane)
                           : make_float4(0.f, 0.f, 0.f, 0.f);

  float rrms_reg[4] = {0.f, 0.f, 0.f, 0.f};
  if (act) {
    const float4 q0 = __ldcg(sq4 + row * NC_T + lane);
    const float4 q1 = __ldcg(sq4 + row * NC_T + 32 + lane);
    float sums[4] = {q0.x + q1.x, q0.y + q1.y, q0.z + q1.z, q0.w + q1.w};
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
#pragma unroll
      for (int b = 0; b < 4; ++b)
        sums[b] += __shfl_xor_sync(0xffffffff, sums[b], s);
    }
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const float rrms = rsqrtf(sums[b] * (1.f / 2048.f) + a.eps);
      rrms_reg[b] = rrms;
      if (lane == 0) rr[row][b] = rrms;
    }
  }
  __syncthreads();
  TS(9);

  if (has4) {
    float pb[4] = {pre0.x + pre1.x, pre0.y + pre1.y, pre0.z + pre1.z,
                   pre0.w + pre1.w};
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
#pragma unroll
      for (int b = 0; b < 4; ++b)
        pb[b] += __shfl_xor_sync(0xffffffff, pb[b], s);
    }
    float q = 0.f;
#pragma unroll
    for (int b = 0; b < 4; ++b) q = fmaf(rr[rw4][b], pb[b], q);
    const float xx = q * 0.25f;
    const half hv = __float2half_rn(xx * sigm(xx));
    if (lane == 0) {
      s_lora_pkt[warp] =
          (tag16 << 16) | static_cast<unsigned>(__half_as_ushort(hv));
    }
    if (rk == 3 && blk8 == 0 && warp < 4) {
      const float4 ip0 = ldcg4(dp4 + (rw4 * 68 + 64 + warp) * NC_T + lane);
      const float4 ip1 = ldcg4(dp4 + (rw4 * 68 + 64 + warp) * NC_T + 32 + lane);
      float ipb[4] = {ip0.x + ip1.x, ip0.y + ip1.y, ip0.z + ip1.z,
                      ip0.w + ip1.w};
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) {
#pragma unroll
        for (int b = 0; b < 4; ++b)
          ipb[b] += __shfl_xor_sync(0xffffffff, ipb[b], s);
      }
      float iq = 0.f;
#pragma unroll
      for (int b = 0; b < 4; ++b) iq = fmaf(rr[rw4][b], ipb[b], iq);
      const half ihv = __float2half_rn(iq);
      if (lane == 0) {
        s_inj_pkt[warp] =
            (tag16 << 16) | static_cast<unsigned>(__half_as_ushort(ihv));
      }
    }
  }
  __syncthreads();
  TS(10);

  // Push remote peers FIRST with 16-byte coalesced st_vol4 so NVLink flight
  // overlaps with xn stores and wu register loads.
  const size_t lbase =
      static_cast<size_t>(rw4) * LW_PACKED + rk * LOCAL_LORA + blk8 * 8;
  if (has4) {
    if (t < 6) {
      const int chunk = t & 1;
      const uint4 pv = *reinterpret_cast<const uint4*>(&s_lora_pkt[chunk * 4]);
      unsigned* const dst = (t < 2) ? lora_p1 : ((t < 4) ? lora_p2 : lora_p3);
      st_vol4(reinterpret_cast<uint4*>(dst + lbase + chunk * 4), pv);
    } else if (rk == 3 && blk8 == 0 && t < 9) {
      const uint4 iv = *reinterpret_cast<const uint4*>(&s_inj_pkt[0]);
      unsigned* const dst = (t == 6) ? lora_p1 : ((t == 7) ? lora_p2 : lora_p3);
      st_vol4(reinterpret_cast<uint4*>(
                  dst + static_cast<size_t>(rw4) * LW_PACKED + LORA_T),
              iv);
    }
  }

  // Overlap xn global writes and wu weight loads with peer NVLink flight.
  if (act) {
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      float y = o[b] * rrms_reg[b];
      y += y * __half2float(nwv[b]);
      a.xn[row * KD_T + b * HD_T + col] = __float2half_rn(y);
    }
  }
  if (warp >= 4) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint4* p = a.wu + ((i * 4 + (warp - 4)) * 4 + s) * 64;
      wlo[s] = ldgv(p + lane);
      whi[s] = ldgv(p + 32 + lane);
    }
  }

  // Publish xn to L2 before publishing local lora_rk so CTA-0's poll of
  // lora_rk (for M==8) strictly guarantees all 64 CTAs' xn stores are visible.
  __syncthreads();
  __threadfence();
  if (has4) {
    if (t < 2) {
      st_vol4(reinterpret_cast<uint4*>(lora_rk + lbase + t * 4),
              *reinterpret_cast<const uint4*>(&s_lora_pkt[t * 4]));
    } else if (rk == 3 && blk8 == 0 && t == 2) {
      st_vol4(reinterpret_cast<uint4*>(
                  lora_rk + static_cast<size_t>(rw4) * LW_PACKED + LORA_T),
              *reinterpret_cast<const uint4*>(&s_inj_pkt[0]));
    }
  }
  TS(5);

  // ---- 5. CTA-0 polls all M*65 uint4s of lora_rk.
  // When M==8 every CTA wrote to lora_rk after __threadfence(), so a single
  // release store on a.bar[4] replaces Grid Barrier #2 without 64-CTA L2 poll
  // contention.
  if (i == 0) {
    const uint4* const lora_rk4 = reinterpret_cast<const uint4*>(lora_rk);
    for (int idx = t; idx < M * 65; idx += 256) {
      (void)poll_vol4_tag16(lora_rk4 + idx, tag16);
    }
    if (M == 8) {
      __syncthreads();
      if (t == 0) {
        asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(a.bar + 4),
                     "r"(tag)
                     : "memory");
      }
    }
  }
  if (M == 8) {
    if (i != 0) {
      if (t == 0) {
        unsigned v_bar;
        const long long start = clock64();
        do {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                       : "=r"(v_bar)
                       : "l"(a.bar + 4)
                       : "memory");
          if (clock64() - start > 4000000000LL) __trap();
        } while (v_bar != tag);
      }
      __syncthreads();
    }
  } else {
    grid_bar_epoch(a.bar + 2, base + 2 * NC_T);
  }

  // Vectorized uint4 -> uint2 (4 halves) bulk load of ls from L2.
  for (int idx = t; idx < M * 64; idx += 256) {
    const int rw = idx >> 6, c4 = (idx & 63) << 2;
    const uint4 pk = __ldcg(reinterpret_cast<const uint4*>(
        lora_rk + static_cast<size_t>(rw) * LW_PACKED + c4));
    uint2 h4;
    h4.x = (pk.x & 0xffffu) | ((pk.y & 0xffffu) << 16);
    h4.y = (pk.z & 0xffffu) | ((pk.w & 0xffffu) << 16);
    *reinterpret_cast<uint2*>(&sh.st5.ls[rw][c4]) = h4;
  }
  for (int idx = t; idx < (8 - M) * 64; idx += 256) {
    const int rw = M + (idx >> 6), c4 = (idx & 63) << 2;
    *reinterpret_cast<uint2*>(&sh.st5.ls[rw][c4]) = make_uint2(0u, 0u);
  }
  if (i == 0 && t < M) {
    const uint4 pk = __ldcg(reinterpret_cast<const uint4*>(
        lora_rk + static_cast<size_t>(t) * LW_PACKED + LORA_T));
    uint2 h4;
    h4.x = (pk.x & 0xffffu) | ((pk.y & 0xffffu) << 16);
    h4.y = (pk.z & 0xffffu) | ((pk.w & 0xffffu) << 16);
    *reinterpret_cast<uint2*>(a.inj_out + t * 4) = h4;
  }
  __syncthreads();
  TS(6);

  // HC up MMA (warps 4..7).
  if (warp >= 4) {
    const int uw = warp - 4;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int k = (uw * 4 + s) * 16;
      const uint4 x0 = *reinterpret_cast<const uint4*>(&sh.st5.ls[r8][k]);
      const uint4 x1 = *reinterpret_cast<const uint4*>(&sh.st5.ls[r8][k + 8]);
      mma(acc, x0.x, x0.y, wlo[s].x, wlo[s].y);
      mma(acc, x0.z, x0.w, wlo[s].z, wlo[s].w);
      mma(acc, x1.x, x1.y, whi[s].x, whi[s].y);
      mma(acc, x1.z, x1.w, whi[s].z, whi[s].w);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int rw = (e & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int hh = (e & 1) | (lane & 2) | (e & 4);
      sh.st5.red[uw][rw][quad * 8 + hh] = acc[e];
    }
  }
  __syncthreads();

  // Gate-mix + parallelized 6-lane hb peer push + ordered 6-lane hb peer poll.
  if (warp < M) {
    const int hh = lane & 7, stream = lane >> 3;
    float acc = sh.st5.red[0][warp][lane] + sh.st5.red[1][warp][lane] +
                sh.st5.red[2][warp][lane] + sh.st5.red[3][warp][lane];
    const int h = SLICE_W * rk + 8 * i + hh;
    const float sg = sigm(__half2float(__float2half_rn(acc)));
    const float xv =
        __half2float(__ldcg(a.xn + warp * KD_T + stream * HD_T + h));
    float mixed = 0.f;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      mixed = fmaf(__shfl_sync(0xffffffff, sg, b * 8 + hh),
                   __shfl_sync(0xffffffff, xv, b * 8 + hh), mixed);
    }
    const unsigned bits = __half_as_ushort(__float2half_rn(mixed * 0.25f));
    const unsigned packed =
        bits | (__shfl_down_sync(0xffffffff, bits, 1) << 16);
    const unsigned upper = __shfl_down_sync(0xffffffff, packed, 2);

    const int src_lane = (lane & 1) * 4;
    const unsigned pk = __shfl_sync(0xffffffff, packed, src_lane);
    const unsigned up = __shfl_sync(0xffffffff, upper, src_lane);
    if (lane < 8) {
      const int h4 = (lane & 1) * 4;
      const int h_own = SLICE_W * rk + 8 * i + h4;
      const int hb_off = (warp * HD_T + h_own) / 2;
      if (lane < 2) {
        st4(hb_p1 + hb_off, pk, up, tag);
      } else if (lane < 4) {
        st4(hb_p2 + hb_off, pk, up, tag);
      } else if (lane < 6) {
        st4(hb_p3 + hb_off, pk, up, tag);
      } else {
        *reinterpret_cast<uint2*>(a.blk_out + warp * HD_T + h_own) =
            make_uint2(pk, up);
      }
    }
    if (lane < 6) {
      const int src = (lane < 2) ? p1 : ((lane < 4) ? p2 : p3);
      const int h4 = (lane & 1) * 4;
      const int h_peer = SLICE_W * src + 8 * i + h4;
      const uint2 d = poll4(hb_rk + (warp * HD_T + h_peer) / 2, tag);
      *reinterpret_cast<uint2*>(a.blk_out + warp * HD_T + h_peer) = d;
    }
  }
  TS(7);
  TS(8);
  if (i == 0 && t == 0) {
    a.bar[3] = base + (M == 8 ? NC_T : 2 * NC_T);
    a.seq[0] = tag;
  }
}
#include "hcx_batch_sm70.cuh"
}  // namespace hcx

void sm70_hcx_out(
    torch::Tensor p0, std::optional<torch::Tensor> p1, torch::Tensor res,
    torch::Tensor inj, torch::Tensor nw, double eps, torch::Tensor wd,
    torch::Tensor wu, torch::Tensor res_out, torch::Tensor blk_out,
    torch::Tensor inj_out, torch::Tensor xn, torch::Tensor sq,
    torch::Tensor dpart, torch::Tensor bar, torch::Tensor seq,
    std::vector<int64_t> ar, std::vector<int64_t> lora, std::vector<int64_t> hb,
    int64_t rank, std::optional<torch::Tensor> dbg, int64_t full,
    std::optional<torch::Tensor> ox, std::optional<torch::Tensor> ocodes,
    std::optional<torch::Tensor> ohigh, std::optional<torch::Tensor> oscale,
    int64_t ofmt, std::optional<torch::Tensor> gz,
    std::optional<torch::Tensor> gw, double geps,
    std::optional<torch::Tensor> gscr, bool local_schedule) {
  const c10::cuda::CUDAGuard guard(p0.device());
  hcx::Args a{};
  a.p0 = reinterpret_cast<const half*>(p0.data_ptr());
  a.p1 = p1 ? reinterpret_cast<const half*>(p1->data_ptr()) : nullptr;
  a.res = reinterpret_cast<const half*>(res.data_ptr());
  a.inj = reinterpret_cast<const half*>(inj.data_ptr());
  a.nw = reinterpret_cast<const half*>(nw.data_ptr());
  const int hd = static_cast<int>(p0.size(1));
  TORCH_CHECK(hd == 2560 || hd == 2048,
              "HCX: hidden_size must be 2560 or 2048");
  a.nw_full = nw.numel() == 4 * hd;
  a.eps = static_cast<float>(eps);
  a.wd = reinterpret_cast<const uint4*>(wd.data_ptr());
  a.wu = reinterpret_cast<const uint4*>(wu.data_ptr());
  a.res_out = reinterpret_cast<half*>(res_out.data_ptr());
  a.blk_out = reinterpret_cast<half*>(blk_out.data_ptr());
  a.inj_out = reinterpret_cast<half*>(inj_out.data_ptr());
  a.xn = reinterpret_cast<half*>(xn.data_ptr());
  a.sq = sq.data_ptr<float>();
  a.dpart = dpart.data_ptr<float>();
  a.bar = reinterpret_cast<unsigned*>(bar.data_ptr<int>());
  a.seq = reinterpret_cast<unsigned*>(seq.data_ptr<int>());
  for (int q = 0; q < 4; ++q) {
    a.ar[q] = reinterpret_cast<uint2*>(ar[q]);
    a.lora[q] = reinterpret_cast<uint2*>(lora[q]);
    a.hb[q] = reinterpret_cast<uint2*>(hb[q]);
  }
  a.rank = static_cast<int>(rank);
  a.dbg = dbg ? reinterpret_cast<unsigned long long*>(dbg->data_ptr<int64_t>())
              : nullptr;
  a.M = static_cast<int>(p0.size(0));
  TORCH_CHECK(a.M >= 1 && a.M <= hcx::MAX_M, "HCX: M1..40");
  auto st = at::cuda::getCurrentCUDAStream();
  if (ox) {
    a.ox = reinterpret_cast<const half*>(ox->data_ptr());
    a.oldx = static_cast<int>(ox->stride(0));
    TORCH_CHECK(ox->size(1) % 128 == 0 && ox->size(0) == a.M);
    a.oG = static_cast<int>(ox->size(1) / 128);
    a.oseg.codes = reinterpret_cast<const uint4*>(ocodes->data_ptr());
    a.oseg.high = ohigh->numel()
                      ? reinterpret_cast<const uint4*>(ohigh->data_ptr())
                      : nullptr;
    a.oseg.scale = reinterpret_cast<const uint4*>(oscale->data_ptr());
    a.oseg.n = hcx::HD;
    a.oseg.fmt = static_cast<int>(ofmt);
  }
  if (gz) {
    TORCH_CHECK(ox && gw && gw->numel() == 128 && gz->stride(1) == 1 &&
                ox->size(1) % 128 == 0);
    a.gz = reinterpret_cast<const half*>(gz->data_ptr());
    a.ldz = static_cast<int>(gz->stride(0));
    a.gw = reinterpret_cast<const half*>(gw->data_ptr());
    a.geps = static_cast<float>(geps);
    TORCH_CHECK(gscr && gscr->numel() >= ox->numel());
    a.gscr = reinterpret_cast<half*>(gscr->data_ptr());
  }
  const size_t sm = (ox && ofmt < 100) ? 8 * 256 * 16 : 0;
  static bool attr_dev[16] = {};
  int cur_dev = 0;
  cudaGetDevice(&cur_dev);
  if (!attr_dev[cur_dev]) {
    for (auto f : {(const void*)hcx::hcx_kernel<true, dmvns::Q4K>,
                   (const void*)hcx::hcx_kernel<false, dmvns::Q4K>,
                   (const void*)hcx::hcx_kernel<true, dmvns::Q5K>,
                   (const void*)hcx::hcx_kernel<false, dmvns::Q5K>,
                   (const void*)hcx::hcx_kernel<true, dmvns::Q6K>,
                   (const void*)hcx::hcx_kernel<false, dmvns::Q6K>,
                   (const void*)hcx::hcx_kernel<true, dmvns::Q8>,
                   (const void*)hcx::hcx_kernel<false, dmvns::Q8>,
                   (const void*)hcx::hcx_kernel<true, dmvns::Q4K, true>,
                   (const void*)hcx::hcx_kernel<true, dmvns::Q6K, true>})
      C10_CUDA_CHECK(cudaFuncSetAttribute(
          f, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024));
    // The batch kernel stages every row group statically (~44 KB); the
    // producer needs 32 KB of dynamic memory (96 KB per CTA in total).
    for (auto f : {(const void*)hcx::hcx_batch_kernel<true, dmvns::Q4K>,
                   (const void*)hcx::hcx_batch_kernel<false, dmvns::Q4K>,
                   (const void*)hcx::hcx_batch_kernel<true, dmvns::Q5K>,
                   (const void*)hcx::hcx_batch_kernel<false, dmvns::Q5K>,
                   (const void*)hcx::hcx_batch_kernel<true, dmvns::Q6K>,
                   (const void*)hcx::hcx_batch_kernel<false, dmvns::Q6K>,
                   (const void*)hcx::hcx_batch_kernel<true, dmvns::Q8>,
                   (const void*)hcx::hcx_batch_kernel<false, dmvns::Q8>})
      C10_CUDA_CHECK(cudaFuncSetAttribute(
          f, cudaFuncAttributeMaxDynamicSharedMemorySize, 48 * 1024));
    attr_dev[cur_dev] = true;
  }
#define HCXO_GO(F, O) hcx::hcx_batch_kernel<F, O><<<hcx::NC, 256, sm, st>>>(a)
#define HCXO_F(O)     \
  if (full)           \
    HCXO_GO(true, O); \
  else                \
    HCXO_GO(false, O);
  if (hd == 2048) {
    TORCH_CHECK(a.M >= 1 && a.M <= 8, "HCX H=2048: requires M 1..8");
    if (ox) {
      TORCH_CHECK(full && local_schedule && bar.numel() >= 5 && !gz &&
                      a.oG == 8 && (ofmt == 100 || ofmt == 101),
                  "HCX H=2048 fused oproj requires full-mesh local_schedule "
                  "K=1024 QPN8 (ofmt 100|101)");
      if (ofmt == 100) {
        hcx::hcx_kernel_h2048_m8<1><<<64, 256, 0, st>>>(a);
      } else {
        hcx::hcx_kernel_h2048_m8<2><<<64, 256, 0, st>>>(a);
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
    if (full && local_schedule) {
      TORCH_CHECK(bar.numel() >= 4,
                  "HCX local schedule needs four counter words");
      if (bar.numel() >= 5) {
        hcx::hcx_kernel_h2048_m8<0><<<64, 256, 0, st>>>(a);
      } else {
        hcx::hcx_kernel<true, -1, true, 2048><<<64, 256, 0, st>>>(a);
      }
    } else if (full) {
      hcx::hcx_kernel<true, -1, false, 2048><<<64, 256, 0, st>>>(a);
    } else {
      hcx::hcx_kernel<false, -1, false, 2048><<<64, 256, 0, st>>>(a);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  if (!ox) {
    if (full && local_schedule) {
      TORCH_CHECK(bar.numel() >= 4,
                  "HCX local schedule needs four counter words");
      switch ((a.M + 7) / 8) {
        case 1:
          hcx::hcx_kernel<true, -1, true><<<hcx::NC, 256, 0, st>>>(a);
          break;
        case 2:
          hcx::hcx_batch_kernel<true, -1, 2, true><<<hcx::NC, 256, 0, st>>>(a);
          break;
        case 3:
          hcx::hcx_batch_kernel<true, -1, 3, true><<<hcx::NC, 256, 0, st>>>(a);
          break;
        case 4:
          hcx::hcx_batch_kernel<true, -1, 4, true><<<hcx::NC, 256, 0, st>>>(a);
          break;
        case 5:
          hcx::hcx_batch_kernel<true, -1, 5, true><<<hcx::NC, 256, 0, st>>>(a);
          break;
        default:
          TORCH_CHECK(false, "HCX: M1..40");
      }
    } else {
      // The plain (no producer) batch kernel is specialized per group count.
      switch ((a.M + 7) / 8) {
#define HCXB_G(G)                                                       \
  case G:                                                               \
    if (full)                                                           \
      hcx::hcx_batch_kernel<true, -1, G><<<hcx::NC, 256, sm, st>>>(a);  \
    else                                                                \
      hcx::hcx_batch_kernel<false, -1, G><<<hcx::NC, 256, sm, st>>>(a); \
    break;
        HCXB_G(1)
        HCXB_G(2)
        HCXB_G(3)
        HCXB_G(4)
        HCXB_G(5)
#undef HCXB_G
        default:
          TORCH_CHECK(false, "HCX: M1..40");
      }
    }
  } else if (full && local_schedule && !gz &&
             (ofmt == dmvns::Q4K || ofmt == dmvns::Q6K)) {
    // The producer uses the same eight-warp reduction as the reference path.
    // Gated normalization has a separate legacy barrier and is not covered by
    // the two-phase local counter protocol.
    TORCH_CHECK(bar.numel() >= 4,
                "HCXO local schedule needs four counter words");
    if (ofmt == dmvns::Q4K)
      hcx::hcx_kernel<true, dmvns::Q4K, true><<<hcx::NC, 256, sm, st>>>(a);
    else
      hcx::hcx_kernel<true, dmvns::Q6K, true><<<hcx::NC, 256, sm, st>>>(a);
  } else if (ofmt == dmvns::Q4K) {
    HCXO_F(dmvns::Q4K)
  } else if (ofmt == dmvns::Q5K) {
    HCXO_F(dmvns::Q5K)
  } else if (ofmt == dmvns::Q6K) {
    HCXO_F(dmvns::Q6K)
  } else if (ofmt == dmvns::Q8) {
    HCXO_F(dmvns::Q8)
  } else
    TORCH_CHECK(false, "hcxo: unsupported producer format");
#undef HCXO_F
#undef HCXO_GO
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Small-M dense_mv projection over packed GGUF planes, with an optional FP16
// projection of the same input computed by extra CTAs of the same launch.
void sm70_dmv13_out(torch::Tensor x, std::vector<torch::Tensor> codes,
                    std::vector<torch::Tensor> high,
                    std::vector<torch::Tensor> scale,
                    std::vector<torch::Tensor> out, std::vector<int64_t> fmt,
                    std::vector<int64_t> n, int64_t K, int64_t split,
                    int64_t warps, torch::Tensor ws, torch::Tensor cnt,
                    int64_t tp, std::optional<torch::Tensor> extra_weight,
                    std::optional<torch::Tensor> extra_out) {
  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(x.size(0) >= 1 && x.size(0) <= 8, "sm70_dmv13_out: M1..8");
  dmvns::run(x, codes, high, scale, out, fmt, n, K, split, warps, ws, cnt, tp,
             std::nullopt, std::nullopt, extra_weight, extra_out);
}
