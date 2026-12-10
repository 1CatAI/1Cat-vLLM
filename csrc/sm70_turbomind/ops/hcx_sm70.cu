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
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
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
__device__ __forceinline__ uint4 ldcsv(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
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
    if (static_cast<int>((value + 1u) - target) < 0) {
      const auto start = clock64();
      unsigned iter = 0u;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                     : "=r"(value)
                     : "l"(bar)
                     : "memory");
        if (((++iter & 0xffffu) == 0u) && (clock64() - start > 4000000000LL))
          __trap();
      } while (static_cast<int>(value - target) < 0);
    }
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

struct Args1Hop {
  const half* p0;
  const half* p1;
  const half* res;
  const half* inj;
  const half* nw;
  int nw_full;
  float eps;
  const uint4*
      wd_q8;          // [64, wd_warps, 4, 32] uint4 (512 KB rk<3, 768 KB rk==3)
  const half* wd_sc;  // [64, wd_warps, 2, 32] half (16 KB rk<3, 24 KB rk==3)
  const uint4*
      wu_q8;          // [64, 4, 4, 32] uint4 (512 KB, interleaved 8 cols/rank!)
  const half* wu_sc;  // [64, 4, 32] half (16 KB)
  half* res_out;
  half* blk_out;
  half* inj_out;
  float* sq;     // [8, 64, 4] float
  float* dpart;  // [8, 68, 64, 4] float (557 KB L2-resident!)
  unsigned* bar;
  unsigned* seq;
  uint4* ar[4];    // 4-page 0x7f7f-sentinel ring: [4][4][64][32] uint4 (512 KB)
  uint4* lora[4];  // 4-page 0x7f7f-sentinel ring: [4][8][33] uint4 (16.9 KB)
  uint4* hb[4];    // 4-page 0x7f7f-sentinel ring: [4][4][64][8] uint4 (128 KB)
  int rank;
  int M;
  // Optional fused Stage-0 K=1024->N=2048 QPN8 out_proj
  const half* ox;
  int oldx;
  Seg oseg;
  // Optional opt-in 8-stage %globaltimer ring buffer (nullptr when off)
  uint64_t* prof;
};

__device__ __forceinline__ uint64_t gtime_ns_1hop() {
  uint64_t t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ uint2 ldcg2(const uint2* p) {
  uint2 r;
  asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];"
               : "=r"(r.x), "=r"(r.y)
               : "l"(p));
  return r;
}

__device__ __forceinline__ bool has_sentinel_u32_1hop(uint32_t w) {
  return __vcmpeq2(w, 0x7f7f7f7fu) != 0u;
}

__device__ __forceinline__ bool has_sentinel_u4_1hop(const uint4& v) {
  constexpr uint32_t s = 0x7f7f7f7fu;
  return (__vcmpeq2(v.x, s) | __vcmpeq2(v.y, s) | __vcmpeq2(v.z, s) |
          __vcmpeq2(v.w, s)) != 0u;
}

__device__ __forceinline__ uint16_t escape_sentinel_u16_1hop(uint16_t bits) {
  return (bits == 0x7f7fu) ? static_cast<uint16_t>(0x7e00u) : bits;
}

// Sharded K=32/K=64 INT8 + Interleaved-Zero-XN + 2B-Sentinel HCX kernel for
// H=2048, M<=8, TP4 full-mesh.
//   - 2x smaller HBM weight footprint (1.05 MB vs 2.10 MB sharded FP16!)
//   - 2x smaller NVLink payload on ALL 3 hops (ar, lora, hb) via 16B coalesced
//     0x7f7f-sentinel uint4 packets (no 4B tags, no clock64() per spin)
//   - Interleaved column sharding (rank rk owns cols 32*i + 8*rk + [0..7])
//     keeps o[4], nwv[4], rrms_reg[4] 100% register-resident inside CTA i ->
//     ZERO a.xn global write/read, ZERO __threadfence(), ZERO CTA-0 serial
//     lora poll, ZERO a.bar[4] extra barrier!
// QPN8_MODE:
//   0 = plain p0/p1
//   1 = fused K=1024->N=2048 row-group INT8 QPN8 out_proj (ofmt=100)
//   2 = fused K=1024->N=2048 block-128x128 FP8 QPN8 out_proj (ofmt=101)
//   3 = plain p0 already pushed into peer ar by producer (skip ar push!)
template <int QPN8_MODE = 0, bool HALF4_DPART = false, bool PROF = false>
__global__ __launch_bounds__(256, 1) void hcx_kernel_h2048_m8_1hop(Args1Hop a) {
  constexpr int HD_T = 2048;
  constexpr int KD_T = 8192;
  constexpr int NC_T = 64;
  constexpr int LORA_T = 256;
  constexpr int LW_U4 = 33;  // 32 lora uint4s + 1 inj uint4 per row
  constexpr size_t AR_PAGE_U4 = 4u * NC_T * 32u;  // 8192 uint4s = 128 KB/page
  constexpr size_t LORA_PAGE_U4 = 8u * LW_U4;     // 264 uint4s = 4224 B/page
  constexpr size_t HB_PAGE_U4 = 4u * NC_T * 8u;   // 2048 uint4s = 32 KB/page

  const int i = blockIdx.x, t = threadIdx.x, warp = t >> 5, lane = t & 31;
  uint64_t pt0 = 0, pt1 = 0, pt2 = 0, pt3 = 0, pt4 = 0, pt5 = 0, pt6 = 0;
  if constexpr (PROF) {
    if (i == 0 && t == 0) pt0 = gtime_ns_1hop();
  }
  const int M = a.M, rk = a.rank, p1 = rk ^ 1, p2 = rk ^ 2, p3 = rk ^ 3;
  const unsigned ep = ldv(a.seq), tag = ep + 1u;
  const unsigned base = ldv(a.bar + 3);
  const unsigned page4 = tag & 3u;
  const unsigned clr_page4 = (tag + 2u) & 3u;
  const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0), quad = (lane >> 2) & 3;
  const int c0 = quad * 8 + ((lane >> 1) & 1) * 2;
  constexpr int wd_warps = 4;
  const int row = warp, col = 32 * i + lane;
  const bool act = row < M;
  const int n_ar4 = M * 4;

  const size_t ar_poff = static_cast<size_t>(page4) * AR_PAGE_U4;
  uint4* const ar_rk_base = a.ar[rk] + ar_poff;
  uint4* const ar_p1 = a.ar[p1] + ar_poff + (rk * NC_T + i) * 32;
  uint4* const ar_p2 = a.ar[p2] + ar_poff + (rk * NC_T + i) * 32;
  uint4* const ar_p3 = a.ar[p3] + ar_poff + (rk * NC_T + i) * 32;
  uint4* const ar_rk_p1 = ar_rk_base + (p1 * NC_T + i) * 32;
  uint4* const ar_rk_p2 = ar_rk_base + (p2 * NC_T + i) * 32;
  uint4* const ar_rk_p3 = ar_rk_base + (p3 * NC_T + i) * 32;

  const size_t lora_poff = static_cast<size_t>(page4) * LORA_PAGE_U4;
  uint4* const lora_rk = a.lora[rk] + lora_poff;
  uint4* const lora_p1 = a.lora[p1] + lora_poff;
  uint4* const lora_p2 = a.lora[p2] + lora_poff;
  uint4* const lora_p3 = a.lora[p3] + lora_poff;

  const size_t hb_poff = static_cast<size_t>(page4) * HB_PAGE_U4;
  uint4* const hb_rk_base = a.hb[rk] + hb_poff;
  uint4* const hb_p1 = a.hb[p1] + hb_poff + (rk * NC_T + i) * 8;
  uint4* const hb_p2 = a.hb[p2] + hb_poff + (rk * NC_T + i) * 8;
  uint4* const hb_p3 = a.hb[p3] + hb_poff + (rk * NC_T + i) * 8;
  uint4* const hb_rk_p1 = hb_rk_base + (p1 * NC_T + i) * 8;
  uint4* const hb_rk_p2 = hb_rk_base + (p2 * NC_T + i) * 8;
  uint4* const hb_rk_p3 = hb_rk_base + (p3 * NC_T + i) * 8;

  __shared__ __align__(16) half xs[8][128 + 8];
  __shared__ __align__(16) uint16_t s_ar[8][32];
  __shared__ __align__(16) uint16_t s_peer[3][8][32];
  __shared__ union {
    float o_part[8][256];
    struct {
      __align__(16) half dp[8][64][4];
      __align__(16) half dp_inj[8][4];
    } st3;
    float st4_red[8][8];
    struct {
      __align__(16) half ls[8][LORA_T + 8];
      float red[4][8][33];
      __align__(16) uint16_t s_hb[8][8];
    } st5;
  } sh;
  __shared__ float rr[8][4];
  __shared__ __align__(16) half s_oscale[8][32];
  __shared__ __align__(16) uint16_t s_lora_h[8];
  __shared__ __align__(16) uint16_t s_inj_h[8];
  __shared__ __align__(16) uint16_t s_inj_all[4][8];

  float v = 0.f;

  // ---- Stage 0 & 1a: Optional fused out_proj + 16B coalesced 2B-sentinel push
  if constexpr (QPN8_MODE == 1 || QPN8_MODE == 2) {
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
    uint16_t loc_bits = 0u;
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
      loc_bits = escape_sentinel_u16_1hop(__half_as_ushort(loc_h));
    }
    s_ar[row][lane] = loc_bits;
    __syncthreads();
    if (warp < 3 && lane < n_ar4) {
      uint4* const dst = (warp == 0) ? ar_p1 : ((warp == 1) ? ar_p2 : ar_p3);
      st_vol4(dst + lane, reinterpret_cast<const uint4*>(&s_ar[0][0])[lane]);
    }
  } else if constexpr (QPN8_MODE == 0) {
    uint16_t loc_bits = 0u;
    if (act) {
      half loc_h = a.p0[row * HD_T + col];
      if (a.p1) {
        loc_h = __float2half_rn(fminf(
            fmaxf(__half2float(loc_h) + __half2float(a.p1[row * HD_T + col]),
                  -65504.f),
            65504.f));
      }
      v = __half2float(loc_h);
      loc_bits = escape_sentinel_u16_1hop(__half_as_ushort(loc_h));
    }
    s_ar[row][lane] = loc_bits;
    __syncthreads();
    if (warp < 3 && lane < n_ar4) {
      uint4* const dst = (warp == 0) ? ar_p1 : ((warp == 1) ? ar_p2 : ar_p3);
      st_vol4(dst + lane, reinterpret_cast<const uint4*>(&s_ar[0][0])[lane]);
    }
  } else {
    if (act) {
      v = __half2float(a.p0[row * HD_T + col]);
    }
  }
  if constexpr (PROF) {
    if (i == 0 && t == 0) pt1 = gtime_ns_1hop();
  }

  // ---- Stage 1b: Overlap combine operands + sharded INT8 wd (0.52 MB) +
  // clear lora_rk[(tag+2)&3] (by CTA 0) while ar flies over NVLink!
  if (i == 0) {
    uint4* const lora_clr =
        a.lora[rk] + static_cast<size_t>(clr_page4) * LORA_PAGE_U4;
    const uint4 sent =
        make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu);
    st_vol4(lora_clr + t, sent);
    if (t < 8) st_vol4(lora_clr + 256 + t, sent);
  }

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

  // Preload sharded INT8 wd (warps 0..3) and rank-balanced exact FP16 inj_w
  // (warps 4..7, 1 stream per warp -> 100% balanced across all 4 ranks!)
  uint4 wreg[4];
  half wd_sc0 = __float2half_rn(0.f), wd_sc1 = __float2half_rn(0.f);
  half inj_w_h = __float2half_rn(0.f);
  if (warp < wd_warps) {
    const uint4* const wp =
        a.wd_q8 + static_cast<size_t>(i * wd_warps + warp) * 4 * 32 + lane;
#pragma unroll
    for (int s = 0; s < 4; ++s) wreg[s] = ldgv(wp + s * 32);
    const half* const sp =
        a.wd_sc + static_cast<size_t>(i * wd_warps + warp) * 2 * 32 + lane;
    wd_sc0 = __ldg(sp);
    wd_sc1 = __ldg(sp + 32);
  } else {
    const half* const inj_w_base = a.wd_sc + 16384;
    inj_w_h =
        __ldg(inj_w_base + static_cast<size_t>(i * 4 + (warp - 4)) * 32 + lane);
  }

  // ---- Stage 1c: 3-warp parallel 16B-coalesced ar poll + immediate clear
  if (warp < 3 && lane < n_ar4) {
    uint4* const src =
        (warp == 0) ? ar_rk_p1 : ((warp == 1) ? ar_rk_p2 : ar_rk_p3);
    uint4 pv;
    const long long start = clock64();
    unsigned iter = 0u;
    do {
      asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(pv.x), "=r"(pv.y), "=r"(pv.z), "=r"(pv.w)
                   : "l"(src + lane));
      if (((++iter & 0xffffu) == 0u) && (clock64() - start > 4000000000LL))
        __trap();
    } while (has_sentinel_u4_1hop(pv));
    st_vol4(src + lane,
            make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu));
    reinterpret_cast<uint4*>(&s_peer[warp][0][0])[lane] = pv;
  }
  __syncthreads();
  if constexpr (PROF) {
    if (i == 0 && t == 0) pt2 = gtime_ns_1hop();
  }

  if (act) {
    const float x1 = __half2float(__ushort_as_half(s_peer[0][row][lane]));
    const float x2 = __half2float(__ushort_as_half(s_peer[1][row][lane]));
    const float x3 = __half2float(__ushort_as_half(s_peer[2][row][lane]));
    const float near = (rk & 1) ? x1 + v : v + x1;
    const float far = (rk & 1) ? x3 + x2 : x2 + x3;
    v = (rk & 2) ? far + near : near + far;
  }

  // ---- Stage 2: Combine + sq4 + xs; keep o[4] & nwv[4] in registers!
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
      // Note: a.res_out write (128 KB) is deferred to Stage 5c after hb push
      // so grid_bar_epoch never stalls flushing res_out to L2/HBM!
      sums[b] = act ? o[b] * o[b] : 0.f;
    }
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
#pragma unroll
      for (int b = 0; b < 4; ++b)
        sums[b] += __shfl_xor_sync(0xffffffffu, sums[b], s);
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

  // ---- Stage 3: Balanced 4-warp INT8 wd MMA (warps 0..3) + exact FP16 inj
  // dot product & wu L2 warm (warps 4..7, 100% overlapped!)
  if (warp < wd_warps) {
    const int tile = warp >> 1, kh = warp & 1;
    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int k = (kh * 4 + s) * 16;
      const uint4 x0 = *reinterpret_cast<const uint4*>(&xs[r8][k]);
      const uint4 x1 = *reinterpret_cast<const uint4*>(&xs[r8][k + 8]);
      half2 bw[8];
      int8x8_to_half2x4_hcx(make_uint2(wreg[s].x, wreg[s].y), bw + 0);
      int8x8_to_half2x4_hcx(make_uint2(wreg[s].z, wreg[s].w), bw + 4);
      const unsigned* const B = reinterpret_cast<const unsigned*>(bw);
      float (&acc)[8] = (s < 2) ? acc0 : acc1;
      mma(acc, x0.x, x0.y, B[0], B[1]);
      mma(acc, x0.z, x0.w, B[2], B[3]);
      mma(acc, x1.x, x1.y, B[4], B[5]);
      mma(acc, x1.z, x1.w, B[6], B[7]);
    }
    const float s0f = __half2float(wd_sc0);
    const float s1f = __half2float(wd_sc1);
    const float s0_0 = __shfl_sync(0xffffffffu, s0f, c0);
    const float s0_1 = __shfl_sync(0xffffffffu, s0f, c0 + 1);
    const float s0_2 = __shfl_sync(0xffffffffu, s0f, c0 + 4);
    const float s0_3 = __shfl_sync(0xffffffffu, s0f, c0 + 5);
    const float s1_0 = __shfl_sync(0xffffffffu, s1f, c0);
    const float s1_1 = __shfl_sync(0xffffffffu, s1f, c0 + 1);
    const float s1_2 = __shfl_sync(0xffffffffu, s1f, c0 + 4);
    const float s1_3 = __shfl_sync(0xffffffffu, s1f, c0 + 5);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int rw = (e & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int n = tile * 32 + quad * 8 +
                    ((e & 1) | (((lane >> 1) & 1) << 1) | ((e >> 2) << 2));
      if (rw < M) {
        const float sc0e =
            (e & 4) ? ((e & 1) ? s0_3 : s0_2) : ((e & 1) ? s0_1 : s0_0);
        const float sc1e =
            (e & 4) ? ((e & 1) ? s1_3 : s1_2) : ((e & 1) ? s1_1 : s1_0);
        if constexpr (HALF4_DPART) {
          *reinterpret_cast<half2*>(&sh.st3.dp[rw][n][2 * kh]) =
              __floats2half2_rn(acc0[e] * sc0e * rr[rw][2 * kh],
                                acc1[e] * sc1e * rr[rw][2 * kh + 1]);
        } else {
          *reinterpret_cast<float2*>(a.dpart + ((rw * 68 + n) * NC_T + i) * 4 +
                                     2 * kh) =
              make_float2(acc0[e] * sc0e * rr[rw][2 * kh],
                          acc1[e] * sc1e * rr[rw][2 * kh + 1]);
        }
      }
    }
  } else {
    const int b = warp - 4;
    const char* const p = reinterpret_cast<const char*>(
        a.wu_q8 + static_cast<size_t>(i * 4 + b) * 4 * 32);
    pf_l2(p + lane * 64);
    const float iw = __half2float(inj_w_h);
    for (int rw = 0; rw < M; ++rw) {
      float acc_i = __half2float(xs[rw][b * 32 + lane]) * iw;
#pragma unroll
      for (int s = 16; s > 0; s >>= 1)
        acc_i += __shfl_xor_sync(0xffffffffu, acc_i, s);
      if (lane == 0) {
        const float v_inj = acc_i * rr[rw][b];
        if constexpr (HALF4_DPART) {
          sh.st3.dp_inj[rw][b] = __float2half_rn(v_inj);
        } else {
          a.dpart[((rw * 68 + 64) * NC_T + i) * 4 + b] = v_inj;
        }
      }
    }
  }
  if constexpr (HALF4_DPART) {
    // 100%-coalesced 16B uint4 dump: 4 adjacent threads write 64 consecutive
    // bytes for (rw_d, blk8_d, i) -> ZERO 4B RMW scatter!
    __syncthreads();
    const int rw_d = t >> 5;
    if (rw_d < M) {
      const int blk8_d = (t >> 2) & 7;
      const int v = t & 3;
      const uint4 val = reinterpret_cast<const uint4*>(&sh.st3.dp[0][0][0])[t];
      reinterpret_cast<uint4*>(
          a.dpart)[((rw_d * 8 + blk8_d) * NC_T + i) * 4 + v] = val;
    }
    if (t < M) {
      reinterpret_cast<uint2*>(a.dpart)[32768 + t * NC_T + i] =
          reinterpret_cast<const uint2*>(&sh.st3.dp_inj[t][0])[0];
    }
  }

  // ---- Grid Barrier #1: sq4 & dpart ready in L2
  grid_bar_epoch(a.bar + 2, base + NC_T);
  if constexpr (PROF) {
    if (i == 0 && t == 0) pt3 = gtime_ns_1hop();
  }

  // ---- Stage 4: Coalesced 16B uint4 reduction + rrms + 16B 2B-sentinel lora
  // push
  const int rw4 = i >> 3;
  const int blk8 = i & 7;
  const int n4 = blk8 * 8 + warp;
  const bool has4 = rw4 < M;
  const float4* const dp4 = reinterpret_cast<const float4*>(a.dpart);

  uint4 dpack = make_uint4(0u, 0u, 0u, 0u);
  float4 pre0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 pre1 = make_float4(0.f, 0.f, 0.f, 0.f);
  if (has4) {
    if constexpr (HALF4_DPART) {
      // 1-shot 100%-coalesced 16B uint4 load of entire 4 KB slice [rw4][blk8]!
      dpack = __ldcg(reinterpret_cast<const uint4*>(a.dpart) +
                     (rw4 * 8 + blk8) * NC_T * 4 + t);
    } else {
      pre0 = ldcg4(dp4 + (rw4 * 68 + n4) * NC_T + lane);
      pre1 = ldcg4(dp4 + (rw4 * 68 + n4) * NC_T + 32 + lane);
    }
  }

  float rrms_reg[4] = {0.f, 0.f, 0.f, 0.f};
  if (act) {
    const float4 q0 = __ldcg(sq4 + row * NC_T + lane);
    const float4 q1 = __ldcg(sq4 + row * NC_T + 32 + lane);
    float sums[4] = {q0.x + q1.x, q0.y + q1.y, q0.z + q1.z, q0.w + q1.w};
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
#pragma unroll
      for (int b = 0; b < 4; ++b)
        sums[b] += __shfl_xor_sync(0xffffffffu, sums[b], s);
    }
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const float rrms = rsqrtf(sums[b] * (1.f / 2048.f) + a.eps);
      rrms_reg[b] = rrms;
      if (lane == 0) rr[row][b] = rrms;
    }
  }
  __syncthreads();

  if (has4) {
    if constexpr (HALF4_DPART) {
      const float2 f0a =
          __half22float2(*reinterpret_cast<const half2*>(&dpack.x));
      const float2 f0b =
          __half22float2(*reinterpret_cast<const half2*>(&dpack.y));
      const float2 f1a =
          __half22float2(*reinterpret_cast<const half2*>(&dpack.z));
      const float2 f1b =
          __half22float2(*reinterpret_cast<const half2*>(&dpack.w));
      const float r0 = rr[rw4][0], r1 = rr[rw4][1], r2 = rr[rw4][2],
                  r3 = rr[rw4][3];
      float q_even =
          fmaf(r3, f0b.y, fmaf(r2, f0b.x, fmaf(r1, f0a.y, r0 * f0a.x)));
      float q_odd =
          fmaf(r3, f1b.y, fmaf(r2, f1b.x, fmaf(r1, f1a.y, r0 * f1a.x)));
      q_even += __shfl_xor_sync(0xffffffffu, q_even, 4);
      q_even += __shfl_xor_sync(0xffffffffu, q_even, 8);
      q_even += __shfl_xor_sync(0xffffffffu, q_even, 16);
      q_odd += __shfl_xor_sync(0xffffffffu, q_odd, 4);
      q_odd += __shfl_xor_sync(0xffffffffu, q_odd, 8);
      q_odd += __shfl_xor_sync(0xffffffffu, q_odd, 16);
      if (lane < 4) {
        sh.st4_red[warp][lane * 2 + 0] = q_even;
        sh.st4_red[warp][lane * 2 + 1] = q_odd;
      }
    } else {
      float pb[4] = {pre0.x + pre1.x, pre0.y + pre1.y, pre0.z + pre1.z,
                     pre0.w + pre1.w};
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) {
#pragma unroll
        for (int b = 0; b < 4; ++b)
          pb[b] += __shfl_xor_sync(0xffffffffu, pb[b], s);
      }
      float q = 0.f;
#pragma unroll
      for (int b = 0; b < 4; ++b) q = fmaf(rr[rw4][b], pb[b], q);
      const float xx = q * 0.25f;
      const half hv = __float2half_rn(xx * sigm(xx));
      if (lane == 0) {
        s_lora_h[warp] = escape_sentinel_u16_1hop(__half_as_ushort(hv));
      }
    }
  }
  // Balanced 1-column-per-rank inj reduction on CTA 63 (0 work on CTA 0!).
  if (i == 63) {
    if (warp < M) {
      float4 ip0, ip1;
      if constexpr (HALF4_DPART) {
        const uint2* const dph_inj =
            reinterpret_cast<const uint2*>(a.dpart) + 32768;
        const uint2 ih0 = ldcg2(dph_inj + warp * NC_T + lane);
        const uint2 ih1 = ldcg2(dph_inj + warp * NC_T + 32 + lane);
        const float2 g0a =
            __half22float2(*reinterpret_cast<const half2*>(&ih0.x));
        const float2 g0b =
            __half22float2(*reinterpret_cast<const half2*>(&ih0.y));
        const float2 g1a =
            __half22float2(*reinterpret_cast<const half2*>(&ih1.x));
        const float2 g1b =
            __half22float2(*reinterpret_cast<const half2*>(&ih1.y));
        ip0 = make_float4(g0a.x, g0a.y, g0b.x, g0b.y);
        ip1 = make_float4(g1a.x, g1a.y, g1b.x, g1b.y);
      } else {
        ip0 = ldcg4(dp4 + (warp * 68 + 64) * NC_T + lane);
        ip1 = ldcg4(dp4 + (warp * 68 + 64) * NC_T + 32 + lane);
      }
      float ipb[4] = {ip0.x + ip1.x, ip0.y + ip1.y, ip0.z + ip1.z,
                      ip0.w + ip1.w};
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) {
#pragma unroll
        for (int b = 0; b < 4; ++b)
          ipb[b] += __shfl_xor_sync(0xffffffffu, ipb[b], s);
      }
      float iq = 0.f;
#pragma unroll
      for (int b = 0; b < 4; ++b) iq = fmaf(rr[warp][b], ipb[b], iq);
      const half ihv = __float2half_rn(iq);
      if (lane == 0) {
        s_inj_h[warp] = escape_sentinel_u16_1hop(__half_as_ushort(ihv));
      }
    } else if (lane == 0) {
      s_inj_h[warp] = 0u;
    }
  }
  __syncthreads();

  // Push 1 single uint4 (16B = 8 halves) to all 3 peers + own lora_rk!
  // Contiguous layout: lora rows [0..7]*32 + [0..31], rank inj at 256 + rk.
  if (has4) {
    if constexpr (HALF4_DPART) {
      if (warp == 0) {
        if (lane < 8) {
          float q = sh.st4_red[0][lane] + sh.st4_red[1][lane] +
                    sh.st4_red[2][lane] + sh.st4_red[3][lane] +
                    sh.st4_red[4][lane] + sh.st4_red[5][lane] +
                    sh.st4_red[6][lane] + sh.st4_red[7][lane];
          const float xx = q * 0.25f;
          const half hv = __float2half_rn(xx * sigm(xx));
          s_lora_h[lane] = escape_sentinel_u16_1hop(__half_as_ushort(hv));
        }
        __syncwarp();
        if (lane < 4) {
          const int l_u4_off = rw4 * 32 + rk * 8 + blk8;
          const uint4 pv = *reinterpret_cast<const uint4*>(&s_lora_h[0]);
          uint4* const dst =
              (lane == 0)
                  ? lora_p1
                  : ((lane == 1) ? lora_p2 : ((lane == 2) ? lora_p3 : lora_rk));
          st_vol4(dst + l_u4_off, pv);
        }
      }
    } else if (t < 4) {
      const int l_u4_off = rw4 * 32 + rk * 8 + blk8;
      const uint4 pv = *reinterpret_cast<const uint4*>(&s_lora_h[0]);
      uint4* const dst =
          (t == 0) ? lora_p1
                   : ((t == 1) ? lora_p2 : ((t == 2) ? lora_p3 : lora_rk));
      st_vol4(dst + l_u4_off, pv);
    }
  }
  if (i == 63 && t >= 4 && t < 8) {
    const uint4 iv = *reinterpret_cast<const uint4*>(&s_inj_h[0]);
    uint4* const dst =
        (t == 4) ? lora_p1
                 : ((t == 5) ? lora_p2 : ((t == 6) ? lora_p3 : lora_rk));
    st_vol4(dst + 256 + rk, iv);
  }

  if constexpr (PROF) {
    if (i == 0 && t == 0) pt4 = gtime_ns_1hop();
  }

  // Overlap sharded INT8 wu register preload (0.52 MB) with lora NVLink flight!
  // On CTA 0, warps 0..3 poll lora & release bar[4] via bar.sync 1,128 WHILE
  // warps 4..7 preload wu_q8 in parallel (zero bar[4] delay AND zero s5b
  // stall!).
  half wu_sc_h = __float2half_rn(0.f);
  if (i != 0 && warp >= 4) {
    const int uw = warp - 4;
    const uint4* const up =
        a.wu_q8 + static_cast<size_t>(i * 4 + uw) * 4 * 32 + lane;
#pragma unroll
    for (int s = 0; s < 4; ++s) wreg[s] = ldgv(up + s * 32);
    wu_sc_h = __ldg(a.wu_sc + static_cast<size_t>(i * 4 + uw) * 32 + lane);
  }

  // ---- Stage 5a: CTA-0 warp-split 2B-sentinel lora poll + bar[4] release
  if (i == 0) {
    if (warp < 4) {
      // Each of warps 0..3 polls 2 rows (warp and warp+4) of contiguous lora_rk
      const int rw0 = warp;
      const int rw1 = warp + 4;
      uint4 lv0 = make_uint4(0u, 0u, 0u, 0u);
      uint4 lv1 = make_uint4(0u, 0u, 0u, 0u);
      if (rw0 < M) {
        const uint4* const lp0 = lora_rk + rw0 * 32 + lane;
        const long long start = clock64();
        unsigned iter = 0u;
        do {
          asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(lv0.x), "=r"(lv0.y), "=r"(lv0.z), "=r"(lv0.w)
                       : "l"(lp0));
          if (((++iter & 0xffffu) == 0u) && (clock64() - start > 4000000000LL))
            __trap();
        } while (has_sentinel_u4_1hop(lv0));
      }
      *reinterpret_cast<uint4*>(&sh.st5.ls[rw0][lane * 8]) = lv0;
      if (rw1 < M) {
        const uint4* const lp1 = lora_rk + rw1 * 32 + lane;
        const long long start = clock64();
        unsigned iter = 0u;
        do {
          asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(lv1.x), "=r"(lv1.y), "=r"(lv1.z), "=r"(lv1.w)
                       : "l"(lp1));
          if (((++iter & 0xffffu) == 0u) && (clock64() - start > 4000000000LL))
            __trap();
        } while (has_sentinel_u4_1hop(lv1));
      }
      *reinterpret_cast<uint4*>(&sh.st5.ls[rw1][lane * 8]) = lv1;
      asm volatile("bar.sync 1, 128;" ::: "memory");
      if (t == 0) {
        asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(a.bar + 4),
                     "r"(tag)
                     : "memory");
      }
    } else {
      const int uw = warp - 4;
      const uint4* const up = a.wu_q8 + static_cast<size_t>(uw) * 4 * 32 + lane;
#pragma unroll
      for (int s = 0; s < 4; ++s) wreg[s] = ldgv(up + s * 32);
      wu_sc_h = __ldg(a.wu_sc + static_cast<size_t>(uw) * 32 + lane);
    }
    __syncthreads();
  } else {
    if (t == 0) {
      unsigned v_bar;
      const long long start = clock64();
      unsigned iter = 0u;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                     : "=r"(v_bar)
                     : "l"(a.bar + 4)
                     : "memory");
        if (((++iter & 0xffffu) == 0u) && (clock64() - start > 4000000000LL))
          __trap();
      } while (v_bar != tag);
    }
    __syncthreads();
    const int rw_ls = t >> 5;
    const int c8 = t & 31;
    uint4 lv = make_uint4(0u, 0u, 0u, 0u);
    if (rw_ls < M) {
      lv = __ldcg(lora_rk + rw_ls * 32 + c8);
    }
    *reinterpret_cast<uint4*>(&sh.st5.ls[rw_ls][c8 * 8]) = lv;
    __syncthreads();
  }
  if constexpr (PROF) {
    if (i == 0 && t == 0) pt5 = gtime_ns_1hop();
  }

  // ---- Stage 5b: Sharded INT8 wu MMA (warps 4..7) + overlapped CTA-0 inj
  // poll & write (warp 0, zero bar[4] delay!)
  if (i == 0 && warp == 0) {
    if (lane < 4) {
      const uint4* const ip = lora_rk + 256 + lane;
      uint4 iv;
      const long long start = clock64();
      unsigned iter = 0u;
      do {
        asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(iv.x), "=r"(iv.y), "=r"(iv.z), "=r"(iv.w)
                     : "l"(ip));
        if (((++iter & 0xffffu) == 0u) && (clock64() - start > 4000000000LL))
          __trap();
      } while (has_sentinel_u4_1hop(iv));
      *reinterpret_cast<uint4*>(&s_inj_all[lane][0]) = iv;
    }
    __syncwarp();
    if (lane < M * 4) {
      const int r_i = lane >> 2;
      const int c_i = lane & 3;
      a.inj_out[r_i * 4 + c_i] = __ushort_as_half(s_inj_all[c_i][r_i]);
    }
  }
  if (warp >= 4) {
    const int uw = warp - 4;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int k = (uw * 4 + s) * 16;
      const uint4 x0 = *reinterpret_cast<const uint4*>(&sh.st5.ls[r8][k]);
      const uint4 x1 = *reinterpret_cast<const uint4*>(&sh.st5.ls[r8][k + 8]);
      half2 bw[8];
      int8x8_to_half2x4_hcx(make_uint2(wreg[s].x, wreg[s].y), bw + 0);
      int8x8_to_half2x4_hcx(make_uint2(wreg[s].z, wreg[s].w), bw + 4);
      const unsigned* const B = reinterpret_cast<const unsigned*>(bw);
      mma(acc, x0.x, x0.y, B[0], B[1]);
      mma(acc, x0.z, x0.w, B[2], B[3]);
      mma(acc, x1.x, x1.y, B[4], B[5]);
      mma(acc, x1.z, x1.w, B[6], B[7]);
    }
    const float sc_f = __half2float(wu_sc_h);
    const float sc0 = __shfl_sync(0xffffffffu, sc_f, c0);
    const float sc1 = __shfl_sync(0xffffffffu, sc_f, c0 + 1);
    const float sc2 = __shfl_sync(0xffffffffu, sc_f, c0 + 4);
    const float sc3 = __shfl_sync(0xffffffffu, sc_f, c0 + 5);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int rw = (e & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int hh = (e & 1) | (((lane >> 1) & 1) << 1) | ((e >> 2) << 2);
      const float sc_e =
          (e & 4) ? ((e & 1) ? sc3 : sc2) : ((e & 1) ? sc1 : sc0);
      sh.st5.red[uw][rw][quad * 8 + hh] = acc[e] * sc_e;
    }
  }
  __syncthreads();
  if constexpr (PROF) {
    if (i == 0 && t == 0) pt6 = gtime_ns_1hop();
  }

  // ---- Stage 5c: Register-resident xn gate-mix + 128B 2B-sentinel hb exchange
  if (act && (lane >> 3) == rk) {
    const int h8 = lane & 7;
    float mixed = 0.f;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const float u_val =
          sh.st5.red[0][row][b * 8 + h8] + sh.st5.red[1][row][b * 8 + h8] +
          sh.st5.red[2][row][b * 8 + h8] + sh.st5.red[3][row][b * 8 + h8];
      const float sg = sigm(__half2float(__float2half_rn(u_val)));
      float y = o[b] * rrms_reg[b];
      y += y * __half2float(nwv[b]);
      const float xv = __half2float(__float2half_rn(y));
      mixed = fmaf(sg, xv, mixed);
    }
    const half out_h = __float2half_rn(mixed * 0.25f);
    a.blk_out[row * HD_T + col] = out_h;
    sh.st5.s_hb[row][h8] = escape_sentinel_u16_1hop(__half_as_ushort(out_h));
  }
  __syncthreads();

  if (warp < 3 && lane < M) {
    uint4* const dst = (warp == 0) ? hb_p1 : ((warp == 1) ? hb_p2 : hb_p3);
    st_vol4(dst + lane,
            reinterpret_cast<const uint4*>(&sh.st5.s_hb[0][0])[lane]);
  }
  // Deferred a.res_out write (128 KB): overlapped with hb NVLink flight and
  // completely off grid_bar_epoch's memory-barrier critical path!
  if (act) {
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      a.res_out[row * KD_T + b * HD_T + col] = __float2half_rn(o[b]);
    }
  }
  if (warp < 3 && lane < M) {
    uint4* const src =
        (warp == 0) ? hb_rk_p1 : ((warp == 1) ? hb_rk_p2 : hb_rk_p3);
    const int src_rk = (warp == 0) ? p1 : ((warp == 1) ? p2 : p3);
    uint4 pv;
    const long long start = clock64();
    unsigned iter = 0u;
    do {
      asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(pv.x), "=r"(pv.y), "=r"(pv.z), "=r"(pv.w)
                   : "l"(src + lane));
      if (((++iter & 0xffffu) == 0u) && (clock64() - start > 4000000000LL))
        __trap();
    } while (has_sentinel_u4_1hop(pv));
    st_vol4(src + lane,
            make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu));
    *reinterpret_cast<uint4*>(a.blk_out + lane * HD_T + 32 * i + 8 * src_rk) =
        pv;
  }

  if constexpr (PROF) {
    if (i == 0) {
      __syncthreads();
      if (t == 0 && a.prof != nullptr) {
        const uint64_t pt7 = gtime_ns_1hop();
        uint64_t* const rec = a.prof + static_cast<size_t>(tag & 511u) * 10u;
        rec[0] = static_cast<uint64_t>(QPN8_MODE);
        rec[1] = static_cast<uint64_t>(tag);
        rec[2] = pt0;
        rec[3] = pt1;
        rec[4] = pt2;
        rec[5] = pt3;
        rec[6] = pt4;
        rec[7] = pt5;
        rec[8] = pt6;
        rec[9] = pt7;
      }
    }
  }

  if (i == 0 && t == 0) {
    a.bar[3] = base + NC_T;
    a.seq[0] = tag;
  }
}

// 16-warp/CTA (<<<64, 512>>>) 1-hop HCX kernel for H=2048, M<=8, TP4 full-mesh.
// Doubles active warps per SM (1024 warps GPU-wide, <=128 regs/thread, 1
// CTA/SM, STACK: 0):
//   - Stage 0 o_proj: 16 warps x 4 groups + 2-deep uint4 prefetch (2x MLP!)
//   - Stage 1b/3 wd: 8 warps x 2 uint4s (halves wreg regs, 2x wd throughput),
//     8 warps for inj (4 rows/warp), 100% L2 sector prefetch of wu_q8
//   - Stage 4: CTA-0 warps 8..15 reduce+push inj in parallel (no CTA-63 skew!)
//   - Stage 5a/5b: CTA-0 warps 0..7 poll all 8 lora rows in 1 parallel shot
//     while warps 8..15 preload wu_q8 (2 uint4s/warp) & run 2x faster wu MMA
//   - Stage 5c: deferred ar_rk sentinel clear in warps 12..14 (off grid_bar!)
#ifndef OPT_DPART_XOR_SWIZZLE
  #define OPT_DPART_XOR_SWIZZLE 1
#endif
#ifndef OPT_OPROJ_HBM_STAGGER
  #define OPT_OPROJ_HBM_STAGGER 2
#endif
#ifndef OPT_WD_WU_HBM_STAGGER
  #define OPT_WD_WU_HBM_STAGGER 0
#endif
#ifndef OPT_M1_EARLY_WD_BEFORE_SYNC
  #define OPT_M1_EARLY_WD_BEFORE_SYNC 0
#endif
#ifndef OPT_AR_3WARP_COALESCED
  #define OPT_AR_3WARP_COALESCED 0
#endif
#ifndef OPT_NONVOL_LDCS
  #define OPT_NONVOL_LDCS 0
#endif
#ifndef OPT_SINGLE_BASE_ONLY
  #define OPT_SINGLE_BASE_ONLY 0
#endif
#ifndef OPT_OPROJ_SINGLE_LOOP
  #define OPT_OPROJ_SINGLE_LOOP 0
#endif
#ifndef OPT_OH2_REG
  #define OPT_OH2_REG 0
#endif
#ifndef OPT_FLOAT2_SMEM_ST
  #define OPT_FLOAT2_SMEM_ST 0
#endif
#ifndef OPT_FAST_S5C_SIGM
  #define OPT_FAST_S5C_SIGM 0
#endif
#ifndef OPT_FAST_S4_SIGM
  #define OPT_FAST_S4_SIGM 0
#endif

__device__ __forceinline__ unsigned ld_local_u32(const unsigned* p) {
  unsigned v;
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ half ld_res_half(const half* p) {
  unsigned short v;
  asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return __ushort_as_half(v);
}

__device__ __forceinline__ void st_res_half(half* p, half h) {
  unsigned short v = __half_as_ushort(h);
  asm volatile("st.global.cs.u16 [%0], %1;" ::"l"(p), "h"(v) : "memory");
}

__device__ __forceinline__ void load_w4_rot(uint4* wreg, const uint4* wp,
                                            int rot) {
  (void)rot;
  wreg[0] = ldcsv(wp + 0 * 32);
  wreg[1] = ldcsv(wp + 1 * 32);
  wreg[2] = ldcsv(wp + 2 * 32);
  wreg[3] = ldcsv(wp + 3 * 32);
}

__device__ __forceinline__ float fast_rsqrtf(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float fast_rcpf(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float fast_sigm(float x) {
  return fast_rcpf(1.0f + __expf(-x));
}

__device__ __forceinline__ int dp_swz_np(int np, int rw, int b_out) {
  return np ^ ((rw & 1) << 1) ^ ((rw & 4) << 2) ^ ((b_out << 3) & 0x1c);
}

__device__ __forceinline__ int lora_off_u4(int rw, int c32) {
  return (rw * 4 + (c32 >> 3)) * 16 + (c32 & 7);
}

__device__ __forceinline__ int inj_off_u4(int rk_slot) {
  return rk_slot * 16 + 8;
}

template <int QPN8_MODE = 0, bool PROF = false, bool FP16_W = false>
__global__ __launch_bounds__(512,
                             1) void hcx_kernel_h2048_m8_1hop_w16(Args1Hop a) {
  constexpr int HD_T = 2048;
  constexpr int KD_T = 8192;
  constexpr int NC_T = 64;
  constexpr int LORA_T = 256;
  constexpr int inj_cta = NC_T - 1;
  constexpr size_t AR_PAGE_U4 = 4u * NC_T * 32u;
  constexpr size_t LORA_PAGE_U4 = 512u;  // 8192 B/page * 4 = 32768 B (exact!)
  constexpr size_t HB_PAGE_U4 = 4u * NC_T * 8u;
#if OPT_FLOAT2_SMEM_ST
  constexpr int RED_LD = 34;
#else
  constexpr int RED_LD = 33;
#endif

  const int i = blockIdx.x, t = threadIdx.x, warp = t >> 5, lane = t & 31;
  uint64_t pt0 = 0, pt1 = 0, pt2 = 0, pt3 = 0, pt4 = 0, pt5 = 0, pt6 = 0;
  if constexpr (PROF) {
    if (i == 0 && t == 0) pt0 = gtime_ns_1hop();
  }
  const int M = a.M, rk = a.rank, p1 = rk ^ 1, p2 = rk ^ 2, p3 = rk ^ 3;
  const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0), quad = (lane >> 2) & 3;
  const int c0 = quad * 8 + ((lane >> 1) & 1) * 2;
  const int row = warp, col = 32 * i + lane;
  const bool act = (warp < M);
  const int n_ar4 = M * 4;

  uint4 wreg[FP16_W ? 4 : 2];
  half wd_sc_h = __float2half_rn(0.f);
  if constexpr (QPN8_MODE == 0 || QPN8_MODE == 3) {
    if (warp >= 8) {
      const int dw = warp - 8;
      if constexpr (FP16_W) {
        const uint4* const wp =
            a.wd_q8 + static_cast<size_t>(i * 8 + dw) * 4 * 32 + lane;
#if OPT_WD_WU_HBM_STAGGER == 2
        load_w4_rot(wreg, wp, i + dw);
#else
        load_w4_rot(wreg, wp, i);
#endif
        if (i == 0 || i == NC_T - 1) {
          const char* const up_pf = reinterpret_cast<const char*>(
              a.wu_q8 + static_cast<size_t>(i * 8 + dw) * 4 * 32);
          pf_l2(up_pf + lane * 32);
          pf_l2(up_pf + (32 + lane) * 32);
        }
      } else {
        const int wd_w = dw >> 1;
        const int shalf = dw & 1;
        const uint4* const wp =
            a.wd_q8 + static_cast<size_t>(i * 4 + wd_w) * 4 * 32 + lane;
        wreg[0] = ldgv(wp + (shalf * 2 + 0) * 32);
        wreg[1] = ldgv(wp + (shalf * 2 + 1) * 32);
        wd_sc_h = __ldg(a.wd_sc + static_cast<size_t>(i * 4 + wd_w) * 2 * 32 +
                        shalf * 32 + lane);
      }
    }
  }

  __shared__ __align__(16) half xs[8][128 + 8];
  __shared__ __align__(16) uint16_t s_ar[8][32];
  __shared__ __align__(16) uint16_t s_peer[3][8][32];
  __shared__ union {
    __align__(16) float o_part[16][8][RED_LD];
    struct {
      __align__(16) half2 dp_h2[4][8][32];
      __align__(16) half dp_inj[8][4];
    } st3;
    __align__(16) float st4_red4[8][4][8];
    struct {
      __align__(16) half ls[8][LORA_T + 8];
      __align__(16) float red[8][8][RED_LD];
      __align__(16) uint16_t s_hb[8][8];
    } st5;
  } sh;
  __shared__ float rr[8][4];
  __shared__ float s_oscale_f[8][32];
  __shared__ __align__(16) uint16_t s_inj_h[8];
  __shared__ __align__(16) uint16_t s_inj_all[4][8];

  unsigned ep = 0u, tag = 0u, base = 0u, page4 = 0u, clr_page4 = 0u;
  if constexpr (QPN8_MODE != 1 && QPN8_MODE != 2) {
    ep = ld_local_u32(a.seq);
    tag = ep + 1u;
#if !OPT_SINGLE_BASE_ONLY
    base = ld_local_u32(a.bar + 3);
#endif
    page4 = tag & 3u;
    clr_page4 = (tag + 2u) & 3u;
  }

  float v = 0.f;

  // ---- Stage 0 & 1a: 16-warp fused out_proj
  if constexpr (QPN8_MODE == 1 || QPN8_MODE == 2) {
    const int kb = warp >> 1;
    const int kh_o = warp & 1;
    const half* const oscale = reinterpret_cast<const half*>(a.oseg.scale);
    const uint4* const code_ptr =
        a.oseg.codes + static_cast<size_t>(i) * 64 * 32 + lane;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int g_base = warp * 4;
    half my_oscale = __float2half_rn(0.f);
    if (kh_o == 0) {
      if constexpr (QPN8_MODE == 1) {
        my_oscale = __ldg(oscale + static_cast<size_t>(kb) * HD_T + col);
      } else if (lane == 0) {
        my_oscale = __ldg(oscale + static_cast<size_t>(kb) * NC_T + i);
      }
    }
#if OPT_OPROJ_SINGLE_LOOP
    {
      const half* const ox_row =
          (r8 < M) ? (a.ox + static_cast<size_t>(r8) * a.oldx) : nullptr;
      uint4 p0 = __ldcs(code_ptr + static_cast<size_t>(g_base + 0) * 32);
      uint4 p1_c = __ldcs(code_ptr + static_cast<size_t>(g_base + 1) * 32);
      uint4 a01_0 = make_uint4(0u, 0u, 0u, 0u),
            a23_0 = make_uint4(0u, 0u, 0u, 0u);
      uint4 a01_1 = make_uint4(0u, 0u, 0u, 0u),
            a23_1 = make_uint4(0u, 0u, 0u, 0u);
      if (ox_row) {
        a01_0 =
            __ldg(reinterpret_cast<const uint4*>(ox_row + (g_base + 0) * 16));
        a23_0 = __ldg(
            reinterpret_cast<const uint4*>(ox_row + (g_base + 0) * 16 + 8));
        a01_1 =
            __ldg(reinterpret_cast<const uint4*>(ox_row + (g_base + 1) * 16));
        a23_1 = __ldg(
            reinterpret_cast<const uint4*>(ox_row + (g_base + 1) * 16 + 8));
      }
  #pragma unroll
      for (int step = 0; step < 4; ++step) {
        const uint4 pcur = (step == 0) ? p0 : p1_c;
        const uint4 a01 = (step == 0) ? a01_0 : a01_1;
        const uint4 a23 = (step == 0) ? a23_0 : a23_1;
        uint4 pnxt = make_uint4(0u, 0u, 0u, 0u);
        uint4 na01 = make_uint4(0u, 0u, 0u, 0u),
              na23 = make_uint4(0u, 0u, 0u, 0u);
        if (step < 2) {
          pnxt = __ldcs(code_ptr + static_cast<size_t>(g_base + step + 2) * 32);
          if (ox_row) {
            na01 = __ldg(reinterpret_cast<const uint4*>(
                ox_row + (g_base + step + 2) * 16));
            na23 = __ldg(reinterpret_cast<const uint4*>(
                ox_row + (g_base + step + 2) * 16 + 8));
          }
        }
        half2 bw[8];
        if constexpr (QPN8_MODE == 1) {
          int8x8_to_half2x4_hcx(make_uint2(pcur.x, pcur.y), bw + 0);
          int8x8_to_half2x4_hcx(make_uint2(pcur.z, pcur.w), bw + 4);
        } else {
          fp8x8_to_half2x4_hcx(make_uint2(pcur.x, pcur.y), bw + 0);
          fp8x8_to_half2x4_hcx(make_uint2(pcur.z, pcur.w), bw + 4);
        }
        const unsigned* const B = reinterpret_cast<const unsigned*>(bw);
        mma(acc, a01.x, a01.y, B[0], B[1]);
        mma(acc, a01.z, a01.w, B[2], B[3]);
        mma(acc, a23.x, a23.y, B[4], B[5]);
        mma(acc, a23.z, a23.w, B[6], B[7]);
        if (step == 0) {
          p0 = pnxt;
          a01_0 = na01;
          a23_0 = na23;
        } else if (step == 1) {
          p1_c = p0;
          p0 = pnxt;
          a01_1 = a01_0;
          a23_1 = a23_0;
          a01_0 = na01;
          a23_0 = na23;
        } else if (step == 2) {
          p1_c = p0;
          a01_1 = a01_0;
          a23_1 = a23_0;
        }
      }
    }
#else
    if (M == 8) {
      const half* const ox_row = a.ox + static_cast<size_t>(r8) * a.oldx;
  #if OPT_OPROJ_HBM_STAGGER == 1
      const int s_rot = i & 3;
      const int st0 = s_rot;
      const int st1 = (s_rot + 1) & 3;
      const int st2 = (s_rot + 2) & 3;
      const int st3 = (s_rot + 3) & 3;
  #elif OPT_OPROJ_HBM_STAGGER == 2
      const int s_rot = (i + (warp >> 2)) & 3;
      const int st0 = s_rot;
      const int st1 = (s_rot + 1) & 3;
      const int st2 = (s_rot + 2) & 3;
      const int st3 = (s_rot + 3) & 3;
  #else
      constexpr int st0 = 0, st1 = 1, st2 = 2, st3 = 3;
  #endif
      uint4 p0 = __ldcs(code_ptr + static_cast<size_t>(g_base + st0) * 32);
      uint4 p1_c = __ldcs(code_ptr + static_cast<size_t>(g_base + st1) * 32);
      uint4 a01_0 =
          __ldg(reinterpret_cast<const uint4*>(ox_row + (g_base + st0) * 16));
      uint4 a23_0 = __ldg(
          reinterpret_cast<const uint4*>(ox_row + (g_base + st0) * 16 + 8));
      uint4 a01_1 =
          __ldg(reinterpret_cast<const uint4*>(ox_row + (g_base + st1) * 16));
      uint4 a23_1 = __ldg(
          reinterpret_cast<const uint4*>(ox_row + (g_base + st1) * 16 + 8));
  #pragma unroll
      for (int step = 0; step < 4; ++step) {
        const uint4 pcur = (step == 0) ? p0 : p1_c;
        const uint4 a01 = (step == 0) ? a01_0 : a01_1;
        const uint4 a23 = (step == 0) ? a23_0 : a23_1;
        uint4 pnxt = make_uint4(0u, 0u, 0u, 0u);
        uint4 na01 = make_uint4(0u, 0u, 0u, 0u);
        uint4 na23 = make_uint4(0u, 0u, 0u, 0u);
        if (step < 2) {
          const int sn = (step == 0) ? st2 : st3;
          pnxt = __ldcs(code_ptr + static_cast<size_t>(g_base + sn) * 32);
          na01 = __ldg(
              reinterpret_cast<const uint4*>(ox_row + (g_base + sn) * 16));
          na23 = __ldg(
              reinterpret_cast<const uint4*>(ox_row + (g_base + sn) * 16 + 8));
        }
        half2 bw[8];
        if constexpr (QPN8_MODE == 1) {
          int8x8_to_half2x4_hcx(make_uint2(pcur.x, pcur.y), bw + 0);
          int8x8_to_half2x4_hcx(make_uint2(pcur.z, pcur.w), bw + 4);
        } else {
          fp8x8_to_half2x4_hcx(make_uint2(pcur.x, pcur.y), bw + 0);
          fp8x8_to_half2x4_hcx(make_uint2(pcur.z, pcur.w), bw + 4);
        }
        const unsigned* const B = reinterpret_cast<const unsigned*>(bw);
        mma(acc, a01.x, a01.y, B[0], B[1]);
        mma(acc, a01.z, a01.w, B[2], B[3]);
        mma(acc, a23.x, a23.y, B[4], B[5]);
        mma(acc, a23.z, a23.w, B[6], B[7]);
        if (step == 0) {
          p0 = pnxt;
          a01_0 = na01;
          a23_0 = na23;
        } else if (step == 1) {
          p1_c = p0;
          p0 = pnxt;
          a01_1 = a01_0;
          a23_1 = a23_0;
          a01_0 = na01;
          a23_0 = na23;
        } else if (step == 2) {
          p1_c = p0;
          a01_1 = a01_0;
          a23_1 = a23_0;
        }
      }
    } else {
      const half* const ox_row =
          (r8 < M) ? (a.ox + static_cast<size_t>(r8) * a.oldx) : nullptr;
  #if OPT_OPROJ_HBM_STAGGER == 1
      const int s_rot = i & 3;
      const int st0 = s_rot, st1 = (s_rot + 1) & 3, st2 = (s_rot + 2) & 3,
                st3 = (s_rot + 3) & 3;
  #elif OPT_OPROJ_HBM_STAGGER == 2
      const int s_rot = (i + (warp >> 2)) & 3;
      const int st0 = s_rot, st1 = (s_rot + 1) & 3, st2 = (s_rot + 2) & 3,
                st3 = (s_rot + 3) & 3;
  #else
      constexpr int st0 = 0, st1 = 1, st2 = 2, st3 = 3;
  #endif
      uint4 p0 = __ldcs(code_ptr + static_cast<size_t>(g_base + st0) * 32);
      uint4 p1_c = __ldcs(code_ptr + static_cast<size_t>(g_base + st1) * 32);
      uint4 a01_0 = make_uint4(0u, 0u, 0u, 0u),
            a23_0 = make_uint4(0u, 0u, 0u, 0u);
      uint4 a01_1 = make_uint4(0u, 0u, 0u, 0u),
            a23_1 = make_uint4(0u, 0u, 0u, 0u);
      if (ox_row) {
        a01_0 =
            __ldg(reinterpret_cast<const uint4*>(ox_row + (g_base + st0) * 16));
        a23_0 = __ldg(
            reinterpret_cast<const uint4*>(ox_row + (g_base + st0) * 16 + 8));
        a01_1 =
            __ldg(reinterpret_cast<const uint4*>(ox_row + (g_base + st1) * 16));
        a23_1 = __ldg(
            reinterpret_cast<const uint4*>(ox_row + (g_base + st1) * 16 + 8));
      }
  #pragma unroll
      for (int step = 0; step < 4; ++step) {
        const uint4 pcur = (step == 0) ? p0 : p1_c;
        const uint4 a01 = (step == 0) ? a01_0 : a01_1;
        const uint4 a23 = (step == 0) ? a23_0 : a23_1;
        uint4 pnxt = make_uint4(0u, 0u, 0u, 0u);
        uint4 na01 = make_uint4(0u, 0u, 0u, 0u),
              na23 = make_uint4(0u, 0u, 0u, 0u);
        if (step < 2) {
          const int sn = (step == 0) ? st2 : st3;
          pnxt = __ldcs(code_ptr + static_cast<size_t>(g_base + sn) * 32);
          if (ox_row) {
            na01 = __ldg(
                reinterpret_cast<const uint4*>(ox_row + (g_base + sn) * 16));
            na23 = __ldg(reinterpret_cast<const uint4*>(
                ox_row + (g_base + sn) * 16 + 8));
          }
        }
        half2 bw[8];
        if constexpr (QPN8_MODE == 1) {
          int8x8_to_half2x4_hcx(make_uint2(pcur.x, pcur.y), bw + 0);
          int8x8_to_half2x4_hcx(make_uint2(pcur.z, pcur.w), bw + 4);
        } else {
          fp8x8_to_half2x4_hcx(make_uint2(pcur.x, pcur.y), bw + 0);
          fp8x8_to_half2x4_hcx(make_uint2(pcur.z, pcur.w), bw + 4);
        }
        const unsigned* const B = reinterpret_cast<const unsigned*>(bw);
        mma(acc, a01.x, a01.y, B[0], B[1]);
        mma(acc, a01.z, a01.w, B[2], B[3]);
        mma(acc, a23.x, a23.y, B[4], B[5]);
        mma(acc, a23.z, a23.w, B[6], B[7]);
        if (step == 0) {
          p0 = pnxt;
          a01_0 = na01;
          a23_0 = na23;
        } else if (step == 1) {
          p1_c = p0;
          p0 = pnxt;
          a01_1 = a01_0;
          a23_1 = a23_0;
          a01_0 = na01;
          a23_0 = na23;
        } else if (step == 2) {
          p1_c = p0;
          a01_1 = a01_0;
          a23_1 = a23_0;
        }
      }
    }
#endif
    if (kh_o == 0) {
      if constexpr (QPN8_MODE == 1) {
        s_oscale_f[kb][lane] = __half2float(my_oscale);
      } else if (lane == 0) {
        s_oscale_f[kb][0] = __half2float(my_oscale);
      }
    }
    ep = ld_local_u32(a.seq);
    tag = ep + 1u;
#if !OPT_SINGLE_BASE_ONLY
    base = ld_local_u32(a.bar + 3);
#endif
    page4 = tag & 3u;
    clr_page4 = (tag + 2u) & 3u;
#if OPT_FLOAT2_SMEM_ST
    {
      const int rw_ev = ((lane & 16) ? 4 : 0) | (lane & 1);
      const int rw_od = rw_ev | 2;
      const int c_lo = quad * 8 + ((lane >> 1) & 1) * 2;
      *reinterpret_cast<float2*>(&sh.o_part[warp][rw_ev][c_lo]) =
          make_float2(acc[0], acc[1]);
      *reinterpret_cast<float2*>(&sh.o_part[warp][rw_od][c_lo]) =
          make_float2(acc[2], acc[3]);
      *reinterpret_cast<float2*>(&sh.o_part[warp][rw_ev][c_lo + 4]) =
          make_float2(acc[4], acc[5]);
      *reinterpret_cast<float2*>(&sh.o_part[warp][rw_od][c_lo + 4]) =
          make_float2(acc[6], acc[7]);
    }
#else
  #pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int out_row = (e & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int out_col = (e & 1) | (((lane >> 1) & 1) << 1) | ((e >> 2) << 2);
      sh.o_part[warp][out_row][quad * 8 + out_col] = acc[e];
    }
#endif
#if OPT_M1_EARLY_WD_BEFORE_SYNC
    if (warp >= 8) {
      const int dw = warp - 8;
      if constexpr (FP16_W) {
        const uint4* const wp =
            a.wd_q8 + static_cast<size_t>(i * 8 + dw) * 4 * 32 + lane;
  #if OPT_WD_WU_HBM_STAGGER == 2
        load_w4_rot(wreg, wp, i + dw);
  #else
        load_w4_rot(wreg, wp, i);
  #endif
        if (i == 0 || i == NC_T - 1) {
          const char* const up_pf = reinterpret_cast<const char*>(
              a.wu_q8 + static_cast<size_t>(i * 8 + dw) * 4 * 32);
          pf_l2(up_pf + lane * 32);
          pf_l2(up_pf + (32 + lane) * 32);
        }
      }
    }
#endif
    __syncthreads();

    const size_t ar_poff0 = static_cast<size_t>(page4) * AR_PAGE_U4;
    if (warp < 8) {
      uint16_t loc_bits = 0u;
      if (act) {
        float sum = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const float sv =
              (QPN8_MODE == 1) ? s_oscale_f[k][lane] : s_oscale_f[k][0];
          const float pk =
              sh.o_part[k * 2][row][lane] + sh.o_part[k * 2 + 1][row][lane];
          sum = fmaf(pk, sv, sum);
        }
        half loc_h = __float2half_rn(fminf(fmaxf(sum, -65504.f), 65504.f));
        if (a.p1) {
          loc_h = __float2half_rn(fminf(
              fmaxf(__half2float(loc_h) + __half2float(a.p1[row * HD_T + col]),
                    -65504.f),
              65504.f));
        }
        v = __half2float(loc_h);
        loc_bits = escape_sentinel_u16_1hop(__half_as_ushort(loc_h));
      }
      s_ar[row][lane] = loc_bits;
#if OPT_AR_3WARP_COALESCED
      asm volatile("bar.sync 1, 256;" ::: "memory");
      if (warp < 3 && lane < n_ar4) {
        const int dst_p = (warp == 0) ? p1 : ((warp == 1) ? p2 : p3);
        const uint4 av = reinterpret_cast<const uint4*>(&s_ar[0][0])[lane];
        st_vol4(a.ar[dst_p] + ar_poff0 + (rk * NC_T + i) * 32 + lane, av);
      }
#else
      __syncwarp();
      if (act && lane < 4) {
        const uint4 av = reinterpret_cast<const uint4*>(&s_ar[row][0])[lane];
        const size_t off = ar_poff0 + (rk * NC_T + i) * 32 + row * 4 + lane;
        st_vol4(a.ar[p1] + off, av);
        st_vol4(a.ar[p2] + off, av);
        st_vol4(a.ar[p3] + off, av);
      }
#endif
    }
  } else if constexpr (QPN8_MODE == 0) {
    const size_t ar_poff0 = static_cast<size_t>(page4) * AR_PAGE_U4;
    if (warp < 8) {
      uint16_t loc_bits = 0u;
      if (act) {
        half loc_h = __ldg(a.p0 + row * HD_T + col);
        if (a.p1) {
          loc_h = __float2half_rn(
              fminf(fmaxf(__half2float(loc_h) +
                              __half2float(__ldg(a.p1 + row * HD_T + col)),
                          -65504.f),
                    65504.f));
        }
        v = __half2float(loc_h);
        loc_bits = escape_sentinel_u16_1hop(__half_as_ushort(loc_h));
      }
      s_ar[row][lane] = loc_bits;
#if OPT_AR_3WARP_COALESCED
      asm volatile("bar.sync 1, 256;" ::: "memory");
      if (warp < 3 && lane < n_ar4) {
        const int dst_p = (warp == 0) ? p1 : ((warp == 1) ? p2 : p3);
        const uint4 av = reinterpret_cast<const uint4*>(&s_ar[0][0])[lane];
        st_vol4(a.ar[dst_p] + ar_poff0 + (rk * NC_T + i) * 32 + lane, av);
      }
#else
      __syncwarp();
      if (act && lane < 4) {
        const uint4 av = reinterpret_cast<const uint4*>(&s_ar[row][0])[lane];
        const size_t off = ar_poff0 + (rk * NC_T + i) * 32 + row * 4 + lane;
        st_vol4(a.ar[p1] + off, av);
        st_vol4(a.ar[p2] + off, av);
        st_vol4(a.ar[p3] + off, av);
      }
#endif
    }
  }
  if constexpr (PROF) {
    if (i == 0 && t == 0) pt1 = gtime_ns_1hop();
  }

  // Upfront pointer setup (precomputed while Stage 1 loads are in flight!)
  const size_t ar_poff = static_cast<size_t>(page4) * AR_PAGE_U4;
  uint4* const ar_rk_base = a.ar[rk] + ar_poff;
  uint4* const ar_rk_p1 = ar_rk_base + (p1 * NC_T + i) * 32;
  uint4* const ar_rk_p2 = ar_rk_base + (p2 * NC_T + i) * 32;
  uint4* const ar_rk_p3 = ar_rk_base + (p3 * NC_T + i) * 32;

  const size_t lora_poff = static_cast<size_t>(page4) * LORA_PAGE_U4;
  uint4* const lora_rk = a.lora[rk] + lora_poff;
  uint4* const lora_p1 = a.lora[p1] + lora_poff;
  uint4* const lora_p2 = a.lora[p2] + lora_poff;
  uint4* const lora_p3 = a.lora[p3] + lora_poff;

  const size_t hb_poff = static_cast<size_t>(page4) * HB_PAGE_U4;
  uint4* const hb_rk_base = a.hb[rk] + hb_poff;
  uint4* const hb_p1 = a.hb[p1] + hb_poff + (rk * NC_T + i) * 8;
  uint4* const hb_p2 = a.hb[p2] + hb_poff + (rk * NC_T + i) * 8;
  uint4* const hb_p3 = a.hb[p3] + hb_poff + (rk * NC_T + i) * 8;
  uint4* const hb_rk_p1 = hb_rk_base + (p1 * NC_T + i) * 8;
  uint4* const hb_rk_p2 = hb_rk_base + (p2 * NC_T + i) * 8;
  uint4* const hb_rk_p3 = hb_rk_base + (p3 * NC_T + i) * 8;

  // ---- Stage 1b & 1c
  half resv[4], nwv[4];
  half p0_h = __float2half_rn(0.f);
  uint2 inj_raw = make_uint2(0u, 0u);
  half iw_h = __float2half_rn(0.f);
  if (warp < 8) {
    const half* const inj_w_base = FP16_W ? a.wd_sc : (a.wd_sc + 16384);
    iw_h =
        __ldg(inj_w_base + static_cast<size_t>(i * 4 + (warp & 3)) * 32 + lane);
    if (act) {
      if constexpr (QPN8_MODE == 3) {
        p0_h = __ldg(a.p0 + row * HD_T + col);
      }
      inj_raw = __ldg(reinterpret_cast<const uint2*>(a.inj + row * 4));
#if OPT_WD_WU_HBM_STAGGER
      const bool flip_r =
          ((OPT_WD_WU_HBM_STAGGER == 2 ? (i + row) : i) & 1) != 0;
      if (flip_r) {
        resv[1] = ld_res_half(a.res + row * KD_T + 1 * HD_T + col);
        nwv[1] = __ldg(a.nw + (a.nw_full ? 1 * HD_T + col : col));
        resv[3] = ld_res_half(a.res + row * KD_T + 3 * HD_T + col);
        nwv[3] = __ldg(a.nw + (a.nw_full ? 3 * HD_T + col : col));
        resv[0] = ld_res_half(a.res + row * KD_T + 0 * HD_T + col);
        nwv[0] = __ldg(a.nw + (a.nw_full ? 0 * HD_T + col : col));
        resv[2] = ld_res_half(a.res + row * KD_T + 2 * HD_T + col);
        nwv[2] = __ldg(a.nw + (a.nw_full ? 2 * HD_T + col : col));
      } else {
        resv[0] = ld_res_half(a.res + row * KD_T + 0 * HD_T + col);
        nwv[0] = __ldg(a.nw + (a.nw_full ? 0 * HD_T + col : col));
        resv[2] = ld_res_half(a.res + row * KD_T + 2 * HD_T + col);
        nwv[2] = __ldg(a.nw + (a.nw_full ? 2 * HD_T + col : col));
        resv[1] = ld_res_half(a.res + row * KD_T + 1 * HD_T + col);
        nwv[1] = __ldg(a.nw + (a.nw_full ? 1 * HD_T + col : col));
        resv[3] = ld_res_half(a.res + row * KD_T + 3 * HD_T + col);
        nwv[3] = __ldg(a.nw + (a.nw_full ? 3 * HD_T + col : col));
      }
#else
  #pragma unroll
      for (int b = 0; b < 4; ++b) {
        resv[b] = ld_res_half(a.res + row * KD_T + b * HD_T + col);
        nwv[b] = __ldg(a.nw + (a.nw_full ? b * HD_T + col : col));
      }
#endif
    }
  }

  if constexpr (QPN8_MODE == 1 || QPN8_MODE == 2) {
    if (warp >= 8) {
      const int dw = warp - 8;
      if constexpr (FP16_W) {
#if !OPT_M1_EARLY_WD_BEFORE_SYNC
        const uint4* const wp =
            a.wd_q8 + static_cast<size_t>(i * 8 + dw) * 4 * 32 + lane;
  #if OPT_WD_WU_HBM_STAGGER == 2
        load_w4_rot(wreg, wp, i + dw);
  #else
        load_w4_rot(wreg, wp, i);
  #endif
        if (i == 0 || i == NC_T - 1) {
          const char* const up_pf = reinterpret_cast<const char*>(
              a.wu_q8 + static_cast<size_t>(i * 8 + dw) * 4 * 32);
          pf_l2(up_pf + lane * 32);
          pf_l2(up_pf + (32 + lane) * 32);
        }
#endif
      } else {
        const int wd_w = dw >> 1;
        const int shalf = dw & 1;
        const uint4* const wp =
            a.wd_q8 + static_cast<size_t>(i * 4 + wd_w) * 4 * 32 + lane;
        wreg[0] = ldgv(wp + (shalf * 2 + 0) * 32);
        wreg[1] = ldgv(wp + (shalf * 2 + 1) * 32);
        wd_sc_h = __ldg(a.wd_sc + static_cast<size_t>(i * 4 + wd_w) * 2 * 32 +
                        shalf * 32 + lane);
      }
    } else if constexpr (!FP16_W) {
      if (warp >= 3 && warp < 7) {
        const int b = warp - 3;
        const char* const p = reinterpret_cast<const char*>(
            a.wu_q8 + static_cast<size_t>(i * 4 + b) * 4 * 32);
        pf_l2(p + lane * 32);
        pf_l2(p + (32 + lane) * 32);
      }
    }
  }

  if (warp < 3 && lane < n_ar4) {
    uint4* const src =
        (warp == 0) ? ar_rk_p1 : ((warp == 1) ? ar_rk_p2 : ar_rk_p3);
    uint4 pv;
    const long long start = clock64();
    unsigned iter = 0u;
    do {
      asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(pv.x), "=r"(pv.y), "=r"(pv.z), "=r"(pv.w)
                   : "l"(src + lane));
      if (((++iter & 0xffffu) == 0u) && (clock64() - start > 4000000000LL))
        __trap();
    } while (has_sentinel_u4_1hop(pv));
    reinterpret_cast<uint4*>(&s_peer[warp][0][0])[lane] = pv;
  }
  if (warp < 8) {
    asm volatile("bar.sync 1, 256;" ::: "memory");
  }
  if constexpr (PROF) {
    if (i == 0 && t == 0) pt2 = gtime_ns_1hop();
  }

  // ---- Stage 2: Combine + sq4 + xs (warps 0..7, overlapped with wd_fp16!)
  float4* const sq4 = reinterpret_cast<float4*>(a.sq);
#if OPT_OH2_REG
  half2 o_h2[2];
#else
  float o[4];
#endif
  if (warp < 8) {
    float g[4];
    if (act) {
      float g_lane = 0.f;
      if (lane < 4) {
        const unsigned iw = (lane & 2) ? inj_raw.y : inj_raw.x;
        const uint16_t ih =
            static_cast<uint16_t>((lane & 1) ? (iw >> 16) : (iw & 0xffffu));
        g_lane = 2.0f * sigm(__half2float(__ushort_as_half(ih)) * 0.25f);
      }
      g[0] = __shfl_sync(0xffffffffu, g_lane, 0);
      g[1] = __shfl_sync(0xffffffffu, g_lane, 1);
      g[2] = __shfl_sync(0xffffffffu, g_lane, 2);
      g[3] = __shfl_sync(0xffffffffu, g_lane, 3);

      if constexpr (QPN8_MODE == 3) {
        v = __half2float(p0_h);
      }
      const float x1 = __half2float(__ushort_as_half(s_peer[0][row][lane]));
      const float x2 = __half2float(__ushort_as_half(s_peer[1][row][lane]));
      const float x3 = __half2float(__ushort_as_half(s_peer[2][row][lane]));
      const float near = (rk & 1) ? x1 + v : v + x1;
      const float far = (rk & 1) ? x3 + x2 : x2 + x3;
      v = (rk & 2) ? far + near : near + far;
    }

    const float B =
        __half2float(__float2half_rn(fminf(fmaxf(v, -65504.f), 65504.f)));
    float sums[4];
#if OPT_OH2_REG
    float o_tmp[4];
    half oh[4];
  #pragma unroll
    for (int b = 0; b < 4; ++b) {
      const float h_f =
          fminf(fmaxf(__half2float(resv[b]) + B * g[b], -65504.f), 65504.f);
      oh[b] = __float2half_rn(h_f);
      o_tmp[b] = __half2float(oh[b]);
      sums[b] = act ? o_tmp[b] * o_tmp[b] : 0.f;
    }
    o_h2[0] = __halves2half2(oh[0], oh[1]);
    o_h2[1] = __halves2half2(oh[2], oh[3]);
#else
  #pragma unroll
    for (int b = 0; b < 4; ++b) {
      const float h_f =
          fminf(fmaxf(__half2float(resv[b]) + B * g[b], -65504.f), 65504.f);
      const half h = __float2half_rn(h_f);
      o[b] = __half2float(h);
      sums[b] = act ? o[b] * o[b] : 0.f;
    }
#endif
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
#pragma unroll
      for (int b = 0; b < 4; ++b)
        sums[b] += __shfl_xor_sync(0xffffffffu, sums[b], s);
    }
    if (lane == 0 && act) {
      sq4[row * NC_T + i] = make_float4(sums[0], sums[1], sums[2], sums[3]);
    }
    const float my_sum =
        (lane == 0)
            ? sums[0]
            : ((lane == 1) ? sums[1] : ((lane == 2) ? sums[2] : sums[3]));
    float inv_lane = 0.f;
    if (lane < 4) {
      inv_lane = fast_rsqrtf(my_sum * (1.f / 32.f) + a.eps);
      const float lsc_lane = fast_rcpf(inv_lane);
      rr[row][lane] = act ? lsc_lane : 0.f;
    }
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const float inv_lsc = __shfl_sync(0xffffffffu, inv_lane, b);
#if OPT_OH2_REG
      const float o_scaled = o_tmp[b] * inv_lsc;
#else
      const float o_scaled = o[b] * inv_lsc;
#endif
      const float xs_f = fminf(
          fmaxf(o_scaled + o_scaled * __half2float(nwv[b]), -65504.f), 65504.f);
      xs[row][b * 32 + lane] =
          act ? __float2half_rn(xs_f) : __float2half_rn(0.f);
    }
  }
  __syncthreads();
#if OPT_SINGLE_BASE_ONLY
  if (t == 0) base = ld_local_u32(a.bar + 3);
#endif

  // ---- Stage 3: 8-warp bank-free half2 wd MMA + 8-warp inj
  if (warp >= 8) {
    const int dw = warp - 8;
    const int tile_d = dw >> 2;
    const int kh_d = (dw >> 1) & 1;
    const int shalf = dw & 1;
    const int b_out = 2 * kh_d + shalf;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if constexpr (FP16_W) {
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const int k = (kh_d * 4 + shalf * 2 + s) * 16;
        const uint4 x0 = *reinterpret_cast<const uint4*>(&xs[r8][k]);
        const uint4 x1 = *reinterpret_cast<const uint4*>(&xs[r8][k + 8]);
        const uint4 w0 = wreg[s * 2 + 0];
        const uint4 w1 = wreg[s * 2 + 1];
        mma(acc, x0.x, x0.y, w0.x, w0.y);
        mma(acc, x0.z, x0.w, w0.z, w0.w);
        mma(acc, x1.x, x1.y, w1.x, w1.y);
        mma(acc, x1.z, x1.w, w1.z, w1.w);
      }
      const int rw_ev = ((lane & 16) ? 4 : 0) | (lane & 1);
      const int rw_od = rw_ev | 2;
      const int np_lo = tile_d * 16 + quad * 4 + ((lane >> 1) & 1);
      const int np_hi = np_lo + 2;
      if (rw_ev < M) {
        const float r_ev = rr[rw_ev][b_out];
        sh.st3.dp_h2[b_out][rw_ev][dp_swz_np(np_lo, rw_ev, b_out)] =
            __floats2half2_rn(acc[0] * r_ev, acc[1] * r_ev);
        sh.st3.dp_h2[b_out][rw_ev][dp_swz_np(np_hi, rw_ev, b_out)] =
            __floats2half2_rn(acc[4] * r_ev, acc[5] * r_ev);
      }
      if (rw_od < M) {
        const float r_od = rr[rw_od][b_out];
        sh.st3.dp_h2[b_out][rw_od][dp_swz_np(np_lo, rw_od, b_out)] =
            __floats2half2_rn(acc[2] * r_od, acc[3] * r_od);
        sh.st3.dp_h2[b_out][rw_od][dp_swz_np(np_hi, rw_od, b_out)] =
            __floats2half2_rn(acc[6] * r_od, acc[7] * r_od);
      }
    } else {
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const int k = (kh_d * 4 + shalf * 2 + s) * 16;
        const uint4 x0 = *reinterpret_cast<const uint4*>(&xs[r8][k]);
        const uint4 x1 = *reinterpret_cast<const uint4*>(&xs[r8][k + 8]);
        half2 bw[8];
        int8x8_to_half2x4_hcx(make_uint2(wreg[s].x, wreg[s].y), bw + 0);
        int8x8_to_half2x4_hcx(make_uint2(wreg[s].z, wreg[s].w), bw + 4);
        const unsigned* const B = reinterpret_cast<const unsigned*>(bw);
        mma(acc, x0.x, x0.y, B[0], B[1]);
        mma(acc, x0.z, x0.w, B[2], B[3]);
        mma(acc, x1.x, x1.y, B[4], B[5]);
        mma(acc, x1.z, x1.w, B[6], B[7]);
      }
      const float sf = __half2float(wd_sc_h);
      const float s_0 = __shfl_sync(0xffffffffu, sf, c0);
      const float s_1 = __shfl_sync(0xffffffffu, sf, c0 + 1);
      const float s_2 = __shfl_sync(0xffffffffu, sf, c0 + 4);
      const float s_3 = __shfl_sync(0xffffffffu, sf, c0 + 5);
      const int rw_ev = ((lane & 16) ? 4 : 0) | (lane & 1);
      const int rw_od = rw_ev | 2;
      const int np_lo = tile_d * 16 + quad * 4 + ((lane >> 1) & 1);
      const int np_hi = np_lo + 2;
      if (rw_ev < M) {
        const float r_ev = rr[rw_ev][b_out];
        sh.st3.dp_h2[b_out][rw_ev][dp_swz_np(np_lo, rw_ev, b_out)] =
            __floats2half2_rn(acc[0] * s_0 * r_ev, acc[1] * s_1 * r_ev);
        sh.st3.dp_h2[b_out][rw_ev][dp_swz_np(np_hi, rw_ev, b_out)] =
            __floats2half2_rn(acc[4] * s_2 * r_ev, acc[5] * s_3 * r_ev);
      }
      if (rw_od < M) {
        const float r_od = rr[rw_od][b_out];
        sh.st3.dp_h2[b_out][rw_od][dp_swz_np(np_lo, rw_od, b_out)] =
            __floats2half2_rn(acc[2] * s_0 * r_od, acc[3] * s_1 * r_od);
        sh.st3.dp_h2[b_out][rw_od][dp_swz_np(np_hi, rw_od, b_out)] =
            __floats2half2_rn(acc[6] * s_2 * r_od, acc[7] * s_3 * r_od);
      }
    }
  } else {
    const int b = warp & 3;
    const int rh = warp >> 2;
    const float iw = __half2float(iw_h);
    const int rw_beg = rh * 4;
    const int rw_end = (M < rw_beg + 4) ? M : (rw_beg + 4);
    for (int rw = rw_beg; rw < rw_end; ++rw) {
      float acc_i = __half2float(xs[rw][b * 32 + lane]) * iw;
#pragma unroll
      for (int s = 16; s > 0; s >>= 1)
        acc_i += __shfl_xor_sync(0xffffffffu, acc_i, s);
      if (lane == 0) {
        sh.st3.dp_inj[rw][b] = __float2half_rn(acc_i * rr[rw][b]);
      }
    }
  }
  __syncthreads();

  if (warp < 8) {
    const int rw_d = t >> 5;
    if (rw_d < M) {
      const int blk8_d = (t >> 2) & 7;
      const int v_i = t & 3;
      const int blk8_swz = blk8_d ^ (rw_d & 4) ^ ((v_i << 1) & 7);
      uint4 val = reinterpret_cast<const uint4*>(
          &sh.st3.dp_h2[v_i][rw_d][blk8_swz * 4])[0];
      if (rw_d & 1) {
        val = make_uint4(val.z, val.w, val.x, val.y);
      }
      const int slot = rw_d * 8 + blk8_d;
#if OPT_DPART_XOR_SWIZZLE
      const int cta_pos = i ^ slot;
#else
      const int cta_pos = i;
#endif
      reinterpret_cast<uint4*>(a.dpart)[(slot * NC_T + cta_pos) * 4 + v_i] =
          val;
    }
    if (t < M) {
      reinterpret_cast<uint2*>(a.dpart)[32768 + t * NC_T + i] =
          reinterpret_cast<const uint2*>(&sh.st3.dp_inj[t][0])[0];
    }
  }

  grid_bar_epoch(a.bar + 2, base + NC_T);
  if constexpr (PROF) {
    if (i == 0 && t == 0) pt3 = gtime_ns_1hop();
  }

  // ---- Stage 4: Unified fast Stage 4 on ALL 64 CTAs!
  const int rw4 = i >> 3;
  const int blk8 = i & 7;
  const bool has4 = (rw4 < M);
  half wu_sc_h = __float2half_rn(0.f);

  if (warp < 8 && has4) {
    const uint4 dpack = __ldcg(reinterpret_cast<const uint4*>(a.dpart) +
                               (rw4 * 8 + blk8) * NC_T * 4 + t);
    const float2 f0a =
        __half22float2(*reinterpret_cast<const half2*>(&dpack.x));
    const float2 f0b =
        __half22float2(*reinterpret_cast<const half2*>(&dpack.y));
    const float2 f1a =
        __half22float2(*reinterpret_cast<const half2*>(&dpack.z));
    const float2 f1b =
        __half22float2(*reinterpret_cast<const half2*>(&dpack.w));
    float p[8] = {f0a.x, f0a.y, f0b.x, f0b.y, f1a.x, f1a.y, f1b.x, f1b.y};
#pragma unroll
    for (int s = 4; s <= 16; s <<= 1) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        p[k] += __shfl_xor_sync(0xffffffffu, p[k], s);
      }
    }
    if (lane < 4) {
      *reinterpret_cast<float4*>(&sh.st4_red4[warp][lane][0]) =
          make_float4(p[0], p[1], p[2], p[3]);
      *reinterpret_cast<float4*>(&sh.st4_red4[warp][lane][4]) =
          make_float4(p[4], p[5], p[6], p[7]);
    }
  } else if (warp == 8 && has4) {
    const float4 q0 = __ldcg(sq4 + rw4 * NC_T + lane);
    const float4 q1 = __ldcg(sq4 + rw4 * NC_T + 32 + lane);
    float sums[4] = {q0.x + q1.x, q0.y + q1.y, q0.z + q1.z, q0.w + q1.w};
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
#pragma unroll
      for (int b = 0; b < 4; ++b)
        sums[b] += __shfl_xor_sync(0xffffffffu, sums[b], s);
    }
    const float my_sum =
        (lane == 0)
            ? sums[0]
            : ((lane == 1) ? sums[1] : ((lane == 2) ? sums[2] : sums[3]));
    if (lane < 4) {
      rr[rw4][lane] = rsqrtf(my_sum * (1.f / 2048.f) + a.eps);
    }
  }

  if (warp < 9) {
    asm volatile("bar.sync 1, 288;" ::: "memory");
  }
  if (has4 && warp == 0) {
    unsigned h_lane = 0u;
    if (lane < 8) {
      float q = 0.f;
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const float pb = (sh.st4_red4[0][b][lane] + sh.st4_red4[1][b][lane]) +
                         (sh.st4_red4[2][b][lane] + sh.st4_red4[3][b][lane]) +
                         (sh.st4_red4[4][b][lane] + sh.st4_red4[5][b][lane]) +
                         (sh.st4_red4[6][b][lane] + sh.st4_red4[7][b][lane]);
        q = fmaf(rr[rw4][b], pb, q);
      }
      const float xx = q * 0.25f;
#if OPT_FAST_S4_SIGM
      const half hv = __float2half_rn(xx * fast_sigm(xx));
#else
      const half hv = __float2half_rn(xx * sigm(xx));
#endif
      h_lane = escape_sentinel_u16_1hop(__half_as_ushort(hv));
    }
    const unsigned p_lo =
        h_lane | (__shfl_down_sync(0xffffffffu, h_lane, 1) << 16);
    const uint4 pv = make_uint4(
        __shfl_sync(0xffffffffu, p_lo, 0), __shfl_sync(0xffffffffu, p_lo, 2),
        __shfl_sync(0xffffffffu, p_lo, 4), __shfl_sync(0xffffffffu, p_lo, 6));
    if (lane == 0) {
      const int l_u4_off = lora_off_u4(rw4, rk * 8 + blk8);
      st_vol4(lora_p1 + l_u4_off, pv);
      st_vol4(lora_p2 + l_u4_off, pv);
      st_vol4(lora_p3 + l_u4_off, pv);
      st_vol4(lora_rk + l_u4_off, pv);
    }
  }
  if constexpr (PROF) {
    if (i == 0 && t == 0) pt4 = gtime_ns_1hop();
  }

  // ---- Stage 5a: Collect 32-L2-slice lora_rk + streaming wu_fp16 load
  if (i != 0 && warp >= 8) {
    const int wu_idx = warp - 8;
    if constexpr (FP16_W) {
      const uint4* const up =
          a.wu_q8 + static_cast<size_t>(i * 8 + wu_idx) * 4 * 32 + lane;
#if OPT_WD_WU_HBM_STAGGER == 2
      load_w4_rot(wreg, up, i + wu_idx);
#else
      load_w4_rot(wreg, up, i);
#endif
    } else {
      const int uw = wu_idx >> 1;
      const int uh = wu_idx & 1;
      const uint4* const up =
          a.wu_q8 + static_cast<size_t>(i * 4 + uw) * 4 * 32 + lane;
      wreg[0] = ldgv(up + (uh * 2 + 0) * 32);
      wreg[1] = ldgv(up + (uh * 2 + 1) * 32);
      wu_sc_h = __ldg(a.wu_sc + static_cast<size_t>(i * 4 + uw) * 32 + lane);
    }
  }

  float xv_reg[4] = {0.f, 0.f, 0.f, 0.f};
  if (i == 0) {
    if (warp < 8) {
      uint4 lv = make_uint4(0u, 0u, 0u, 0u);
      if (warp < M) {
        const uint4* const lp = lora_rk + lora_off_u4(warp, lane);
        const long long start = clock64();
        unsigned iter = 0u;
        do {
          asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(lv.x), "=r"(lv.y), "=r"(lv.z), "=r"(lv.w)
                       : "l"(lp));
          if (((++iter & 0xffffu) == 0u) && (clock64() - start > 4000000000LL))
            __trap();
        } while (has_sentinel_u4_1hop(lv));
      }
      asm volatile("bar.sync 1, 256;" ::: "memory");
      if (t == 0) {
        asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(a.bar + 4),
                     "r"(tag)
                     : "memory");
      }
      *reinterpret_cast<uint4*>(&sh.st5.ls[warp][lane * 8]) = lv;
    } else {
      const int wu_idx = warp - 8;
      if constexpr (FP16_W) {
        const uint4* const up =
            a.wu_q8 + static_cast<size_t>(wu_idx) * 4 * 32 + lane;
#if OPT_WD_WU_HBM_STAGGER == 2
        load_w4_rot(wreg, up, wu_idx);
#else
        load_w4_rot(wreg, up, 0);
#endif
      } else {
        const int uw = wu_idx >> 1;
        const int uh = wu_idx & 1;
        const uint4* const up =
            a.wu_q8 + static_cast<size_t>(uw) * 4 * 32 + lane;
        wreg[0] = ldgv(up + (uh * 2 + 0) * 32);
        wreg[1] = ldgv(up + (uh * 2 + 1) * 32);
        wu_sc_h = __ldg(a.wu_sc + static_cast<size_t>(uw) * 32 + lane);
      }
      if (warp >= 9) {
        const int r_ex = warp - 8;
        if (r_ex < M) {
          const float4 q0 = __ldcg(sq4 + r_ex * NC_T + lane);
          const float4 q1 = __ldcg(sq4 + r_ex * NC_T + 32 + lane);
          float sums[4] = {q0.x + q1.x, q0.y + q1.y, q0.z + q1.z, q0.w + q1.w};
#pragma unroll
          for (int s = 16; s > 0; s >>= 1) {
#pragma unroll
            for (int b = 0; b < 4; ++b)
              sums[b] += __shfl_xor_sync(0xffffffffu, sums[b], s);
          }
          const float my_sum =
              (lane == 0)
                  ? sums[0]
                  : ((lane == 1) ? sums[1] : ((lane == 2) ? sums[2] : sums[3]));
          if (lane < 4) {
            rr[r_ex][lane] = rsqrtf(my_sum * (1.f / 2048.f) + a.eps);
          }
        }
      }
    }
    __syncthreads();
  } else {
    if (warp < 8) {
      float rrms_reg[4] = {0.f, 0.f, 0.f, 0.f};
      uint2 ih0 = make_uint2(0u, 0u), ih1 = make_uint2(0u, 0u);
      if (i == inj_cta && act) {
        const uint2* const dph_inj =
            reinterpret_cast<const uint2*>(a.dpart) + 32768;
        ih0 = ldcg2(dph_inj + row * NC_T + lane);
        ih1 = ldcg2(dph_inj + row * NC_T + 32 + lane);
      }
      if (act) {
        const float4 q0 = __ldcg(sq4 + row * NC_T + lane);
        const float4 q1 = __ldcg(sq4 + row * NC_T + 32 + lane);
        float sums[4] = {q0.x + q1.x, q0.y + q1.y, q0.z + q1.z, q0.w + q1.w};
#pragma unroll
        for (int s = 16; s > 0; s >>= 1)
#pragma unroll
          for (int b = 0; b < 4; ++b)
            sums[b] += __shfl_xor_sync(0xffffffffu, sums[b], s);
        const float my_sum =
            (lane == 0)
                ? sums[0]
                : ((lane == 1) ? sums[1] : ((lane == 2) ? sums[2] : sums[3]));
        float rrms_lane = 0.f;
        if (lane < 4) rrms_lane = rsqrtf(my_sum * (1.f / 2048.f) + a.eps);
        rrms_reg[0] = __shfl_sync(0xffffffffu, rrms_lane, 0);
        rrms_reg[1] = __shfl_sync(0xffffffffu, rrms_lane, 1);
        rrms_reg[2] = __shfl_sync(0xffffffffu, rrms_lane, 2);
        rrms_reg[3] = __shfl_sync(0xffffffffu, rrms_lane, 3);
#if OPT_OH2_REG
        const float2 of0 = __half22float2(o_h2[0]);
        const float2 of1 = __half22float2(o_h2[1]);
        const float ofv[4] = {of0.x, of0.y, of1.x, of1.y};
        if ((lane >> 3) == rk) {
  #pragma unroll
          for (int b = 0; b < 4; ++b) {
            float y = ofv[b] * rrms_reg[b];
            y += y * __half2float(nwv[b]);
            xv_reg[b] = __half2float(__float2half_rn(y));
          }
        }
        st_res_half(a.res_out + row * KD_T + 0 * HD_T + col,
                    __low2half(o_h2[0]));
        st_res_half(a.res_out + row * KD_T + 1 * HD_T + col,
                    __high2half(o_h2[0]));
        st_res_half(a.res_out + row * KD_T + 2 * HD_T + col,
                    __low2half(o_h2[1]));
        st_res_half(a.res_out + row * KD_T + 3 * HD_T + col,
                    __high2half(o_h2[1]));
#else
        if ((lane >> 3) == rk) {
  #pragma unroll
          for (int b = 0; b < 4; ++b) {
            float y = o[b] * rrms_reg[b];
            y += y * __half2float(nwv[b]);
            xv_reg[b] = __half2float(__float2half_rn(y));
          }
        }
  #pragma unroll
        for (int b = 0; b < 4; ++b) {
          st_res_half(a.res_out + row * KD_T + b * HD_T + col,
                      __float2half_rn(o[b]));
        }
#endif
      }
      if (i == inj_cta) {
        if (act) {
          const float2 g0a =
              __half22float2(*reinterpret_cast<const half2*>(&ih0.x));
          const float2 g0b =
              __half22float2(*reinterpret_cast<const half2*>(&ih0.y));
          const float2 g1a =
              __half22float2(*reinterpret_cast<const half2*>(&ih1.x));
          const float2 g1b =
              __half22float2(*reinterpret_cast<const half2*>(&ih1.y));
          float ipb[4] = {g0a.x + g1a.x, g0a.y + g1a.y, g0b.x + g1b.x,
                          g0b.y + g1b.y};
#pragma unroll
          for (int s = 16; s > 0; s >>= 1)
#pragma unroll
            for (int b = 0; b < 4; ++b)
              ipb[b] += __shfl_xor_sync(0xffffffffu, ipb[b], s);
          float iq = 0.f;
#pragma unroll
          for (int b = 0; b < 4; ++b) iq = fmaf(rrms_reg[b], ipb[b], iq);
          if (lane == 0) {
            s_inj_h[row] =
                escape_sentinel_u16_1hop(__half_as_ushort(__float2half_rn(iq)));
          }
        } else if (lane == 0) {
          s_inj_h[row] = 0u;
        }
        asm volatile("bar.sync 1, 256;" ::: "memory");
        if (warp == 0 && lane == 0) {
          const uint4 iv_out = *reinterpret_cast<const uint4*>(&s_inj_h[0]);
          const int ioff = inj_off_u4(rk);
          st_vol4(lora_p1 + ioff, iv_out);
          st_vol4(lora_p2 + ioff, iv_out);
          st_vol4(lora_p3 + ioff, iv_out);
          st_vol4(lora_rk + ioff, iv_out);
        }
      }
      if (t == 0) {
        unsigned v_bar;
        unsigned* const bp = a.bar + 4;
        const long long start = clock64();
        unsigned iter = 0u;
        do {
          asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                       : "=r"(v_bar)
                       : "l"(bp)
                       : "memory");
          if (((++iter & 0xffffu) == 0u) && (clock64() - start > 4000000000LL))
            __trap();
        } while (v_bar != tag);
      }
      asm volatile("bar.sync 1, 256;" ::: "memory");
      uint4 lv = make_uint4(0u, 0u, 0u, 0u);
      const int r_ld = (warp + i) & 7;
      const int c_ld = (lane + (i << 3)) & 31;  // 128B aligned rank rotation!
      if (r_ld < M) {
        lv = __ldcg(lora_rk + lora_off_u4(r_ld, c_ld));
      }
      *reinterpret_cast<uint4*>(&sh.st5.ls[r_ld][c_ld * 8]) = lv;
    }
    __syncthreads();
  }

  if constexpr (PROF) {
    if (i == 0 && t == 0) pt5 = gtime_ns_1hop();
  }

  // ---- Stage 5b: Pure 8-warp wu MMA (warps 8..15) + 0.01us CTA 0 xv_reg!
  if (warp >= 8) {
    const int wu_idx = warp - 8;
    const int uw = wu_idx >> 1;
    const int uh = wu_idx & 1;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if constexpr (FP16_W) {
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const int k = (uw * 4 + uh * 2 + s) * 16;
        const uint4 x0 = *reinterpret_cast<const uint4*>(&sh.st5.ls[r8][k]);
        const uint4 x1 = *reinterpret_cast<const uint4*>(&sh.st5.ls[r8][k + 8]);
        const uint4 w0 = wreg[s * 2 + 0];
        const uint4 w1 = wreg[s * 2 + 1];
        mma(acc, x0.x, x0.y, w0.x, w0.y);
        mma(acc, x0.z, x0.w, w0.z, w0.w);
        mma(acc, x1.x, x1.y, w1.x, w1.y);
        mma(acc, x1.z, x1.w, w1.z, w1.w);
      }
#if OPT_FLOAT2_SMEM_ST
      {
        const int rw_ev = ((lane & 16) ? 4 : 0) | (lane & 1);
        const int rw_od = rw_ev | 2;
        const int c_lo = quad * 8 + ((lane >> 1) & 1) * 2;
        *reinterpret_cast<float2*>(&sh.st5.red[wu_idx][rw_ev][c_lo]) =
            make_float2(acc[0], acc[1]);
        *reinterpret_cast<float2*>(&sh.st5.red[wu_idx][rw_od][c_lo]) =
            make_float2(acc[2], acc[3]);
        *reinterpret_cast<float2*>(&sh.st5.red[wu_idx][rw_ev][c_lo + 4]) =
            make_float2(acc[4], acc[5]);
        *reinterpret_cast<float2*>(&sh.st5.red[wu_idx][rw_od][c_lo + 4]) =
            make_float2(acc[6], acc[7]);
      }
#else
  #pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int rw = (e & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int hh = (e & 1) | (((lane >> 1) & 1) << 1) | ((e >> 2) << 2);
        sh.st5.red[wu_idx][rw][quad * 8 + hh] = acc[e];
      }
#endif
    } else {
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const int k = (uw * 4 + uh * 2 + s) * 16;
        const uint4 x0 = *reinterpret_cast<const uint4*>(&sh.st5.ls[r8][k]);
        const uint4 x1 = *reinterpret_cast<const uint4*>(&sh.st5.ls[r8][k + 8]);
        half2 bw[8];
        int8x8_to_half2x4_hcx(make_uint2(wreg[s].x, wreg[s].y), bw + 0);
        int8x8_to_half2x4_hcx(make_uint2(wreg[s].z, wreg[s].w), bw + 4);
        const unsigned* const B = reinterpret_cast<const unsigned*>(bw);
        mma(acc, x0.x, x0.y, B[0], B[1]);
        mma(acc, x0.z, x0.w, B[2], B[3]);
        mma(acc, x1.x, x1.y, B[4], B[5]);
        mma(acc, x1.z, x1.w, B[6], B[7]);
      }
      const float sc_f = __half2float(wu_sc_h);
      const float sc0 = __shfl_sync(0xffffffffu, sc_f, c0);
      const float sc1 = __shfl_sync(0xffffffffu, sc_f, c0 + 1);
      const float sc2 = __shfl_sync(0xffffffffu, sc_f, c0 + 4);
      const float sc3 = __shfl_sync(0xffffffffu, sc_f, c0 + 5);
#if OPT_FLOAT2_SMEM_ST
      {
        const int rw_ev = ((lane & 16) ? 4 : 0) | (lane & 1);
        const int rw_od = rw_ev | 2;
        const int c_lo = quad * 8 + ((lane >> 1) & 1) * 2;
        *reinterpret_cast<float2*>(&sh.st5.red[wu_idx][rw_ev][c_lo]) =
            make_float2(acc[0] * sc0, acc[1] * sc1);
        *reinterpret_cast<float2*>(&sh.st5.red[wu_idx][rw_od][c_lo]) =
            make_float2(acc[2] * sc0, acc[3] * sc1);
        *reinterpret_cast<float2*>(&sh.st5.red[wu_idx][rw_ev][c_lo + 4]) =
            make_float2(acc[4] * sc2, acc[5] * sc3);
        *reinterpret_cast<float2*>(&sh.st5.red[wu_idx][rw_od][c_lo + 4]) =
            make_float2(acc[6] * sc2, acc[7] * sc3);
      }
#else
  #pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int rw = (e & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int hh = (e & 1) | (((lane >> 1) & 1) << 1) | ((e >> 2) << 2);
        const float sc_e =
            (e & 4) ? ((e & 1) ? sc3 : sc2) : ((e & 1) ? sc1 : sc0);
        sh.st5.red[wu_idx][rw][quad * 8 + hh] = acc[e] * sc_e;
      }
#endif
    }
  } else if (i == 0 && act) {
    if ((lane >> 3) == rk) {
#if OPT_OH2_REG
      const float2 of0 = __half22float2(o_h2[0]);
      const float2 of1 = __half22float2(o_h2[1]);
      const float ofv[4] = {of0.x, of0.y, of1.x, of1.y};
  #pragma unroll
      for (int b = 0; b < 4; ++b) {
        float y = ofv[b] * rr[row][b];
        y += y * __half2float(nwv[b]);
        xv_reg[b] = __half2float(__float2half_rn(y));
      }
#else
  #pragma unroll
      for (int b = 0; b < 4; ++b) {
        float y = o[b] * rr[row][b];
        y += y * __half2float(nwv[b]);
        xv_reg[b] = __half2float(__float2half_rn(y));
      }
#endif
    }
  }
  __syncthreads();
  if constexpr (PROF) {
    if (i == 0 && t == 0) pt6 = gtime_ns_1hop();
  }

  // ---- Stage 5c: Gate-mix + 128B coalesced 3-warp hb push/poll + overlapped
  // clrs
  if (act) {
    const float u_lane = (sh.st5.red[0][row][lane] + sh.st5.red[1][row][lane]) +
                         (sh.st5.red[2][row][lane] + sh.st5.red[3][row][lane]) +
                         (sh.st5.red[4][row][lane] + sh.st5.red[5][row][lane]) +
                         (sh.st5.red[6][row][lane] + sh.st5.red[7][row][lane]);
#if OPT_FAST_S5C_SIGM
    const float sg_lane = fast_sigm(__half2float(__float2half_rn(u_lane)));
#else
    const float sg_lane = sigm(__half2float(__float2half_rn(u_lane)));
#endif
    const int h8 = lane & 7;
    float mixed = 0.f;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const float sg = __shfl_sync(0xffffffffu, sg_lane, b * 8 + h8);
      if ((lane >> 3) == rk) {
        mixed = fmaf(sg, xv_reg[b], mixed);
      }
    }
    if ((lane >> 3) == rk) {
      const half out_h = __float2half_rn(mixed * 0.25f);
      a.blk_out[row * HD_T + col] = out_h;
      sh.st5.s_hb[row][h8] = escape_sentinel_u16_1hop(__half_as_ushort(out_h));
    }
  }
  if (warp < 8) {
    asm volatile("bar.sync 1, 256;" ::: "memory");
  }
  if (warp < 3 && lane < M) {
    uint4* const dst = (warp == 0) ? hb_p1 : ((warp == 1) ? hb_p2 : hb_p3);
    st_vol4(dst + lane,
            reinterpret_cast<const uint4*>(&sh.st5.s_hb[0][0])[lane]);
  }
  if (i == 0 && act) {
#if OPT_OH2_REG
    st_res_half(a.res_out + row * KD_T + 0 * HD_T + col, __low2half(o_h2[0]));
    st_res_half(a.res_out + row * KD_T + 1 * HD_T + col, __high2half(o_h2[0]));
    st_res_half(a.res_out + row * KD_T + 2 * HD_T + col, __low2half(o_h2[1]));
    st_res_half(a.res_out + row * KD_T + 3 * HD_T + col, __high2half(o_h2[1]));
#else
  #pragma unroll
    for (int b = 0; b < 4; ++b) {
      st_res_half(a.res_out + row * KD_T + b * HD_T + col,
                  __float2half_rn(o[b]));
    }
#endif
  } else if (warp >= 8 && warp < 11 && lane < n_ar4) {
    uint4* const src =
        (warp == 8) ? ar_rk_p1 : ((warp == 9) ? ar_rk_p2 : ar_rk_p3);
    st_vol4(src + lane,
            make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu));
  } else if (warp >= 11 && warp < 14 && lane < 8) {
    // Reclaim the entire peer block page. Its previous and next batches can
    // both be wider than the batch performing this two-epoch-ahead reset.
    const size_t hb_clr_off = static_cast<size_t>(clr_page4) * HB_PAGE_U4;
    const int clr_p = (warp == 11) ? p1 : ((warp == 12) ? p2 : p3);
    uint4* const hb_clr = a.hb[rk] + hb_clr_off + (clr_p * NC_T + i) * 8;
    st_vol4(hb_clr + lane,
            make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu));
  } else if (i == inj_cta && warp == 14) {
    if (lane < 4) {
      const uint4* const ip = lora_rk + inj_off_u4(lane);
      uint4 iv;
      const long long start = clock64();
      unsigned iter = 0u;
      do {
        asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(iv.x), "=r"(iv.y), "=r"(iv.z), "=r"(iv.w)
                     : "l"(ip));
        if (((++iter & 0xffffu) == 0u) && (clock64() - start > 4000000000LL))
          __trap();
      } while (has_sentinel_u4_1hop(iv));
      *reinterpret_cast<uint4*>(&s_inj_all[lane][0]) = iv;
    }
    __syncwarp();
    if (lane < M * 4) {
      const int r_i = lane >> 2;
      const int c_i = lane & 3;
      a.inj_out[r_i * 4 + c_i] = __ushort_as_half(s_inj_all[c_i][r_i]);
    }
  } else if (warp == 15) {
    uint4* const lora_clr =
        a.lora[rk] + static_cast<size_t>(clr_page4) * LORA_PAGE_U4;
    const uint4 sent =
        make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu);
    const int idx4 = i * 4 + lane;
    if (lane < 4) {
      st_vol4(lora_clr + lora_off_u4(idx4 >> 5, idx4 & 31), sent);
    }
    if (i < 4 && lane == 4) {
      st_vol4(lora_clr + inj_off_u4(i), sent);
    }
  }
  if (warp < 3 && lane < M) {
    uint4* const src =
        (warp == 0) ? hb_rk_p1 : ((warp == 1) ? hb_rk_p2 : hb_rk_p3);
    const int src_rk = (warp == 0) ? p1 : ((warp == 1) ? p2 : p3);
    uint4 pv;
    const long long start = clock64();
    unsigned iter = 0u;
    do {
      asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(pv.x), "=r"(pv.y), "=r"(pv.z), "=r"(pv.w)
                   : "l"(src + lane));
      if (((++iter & 0xffffu) == 0u) && (clock64() - start > 4000000000LL))
        __trap();
    } while (has_sentinel_u4_1hop(pv));
    *reinterpret_cast<uint4*>(a.blk_out + lane * HD_T + 32 * i + 8 * src_rk) =
        pv;
  }

  if constexpr (PROF) {
    if (i == 0) {
      __syncthreads();
      if (t == 0 && a.prof != nullptr) {
        const uint64_t pt7 = gtime_ns_1hop();
        uint64_t* const rec = a.prof + static_cast<size_t>(tag & 511u) * 10u;
        rec[0] = static_cast<uint64_t>(QPN8_MODE);
        rec[1] = static_cast<uint64_t>(tag);
        rec[2] = pt0;
        rec[3] = pt1;
        rec[4] = pt2;
        rec[5] = pt3;
        rec[6] = pt4;
        rec[7] = pt5;
        rec[8] = pt6;
        rec[9] = pt7;
      }
    }
  }

  if (i == 0 && t == 0) {
    a.bar[3] = base + NC_T;
    a.seq[0] = tag;
  }
}

// Single-launch bulk 1-hop HCX kernel for H=2048, 9 <= M <= 64, TP4 full-mesh.
//   - Keeps all 4 streams x 32 cols of normalized xn in SMEM s_xn[M_TILE][136]
//     (zero HBM roundtrips of [M, 8192]) with <= 44 KB total static SMEM.
//   - Streams Stage-0 QPN8 out_proj, Stage-2 wd, and Stage-3 wu weights ONCE
//     from HBM across all M rows with zero register spill (STACK == 0).
//   - Executes ONE bulk NVLink exchange per hop (ar, lora, hb) over dedicated
//     m64 4-page 0x7f7f-sentinel rings (seq[1]), keeping M<=8 rings intact.
// U4OPT (enabled for M_TILE > 16): chunked Stage-0 out_proj + batched
// Stage-1b res loads.
template <int M_TILE, int QPN8_MODE = 0, bool FP16_W = true, bool U4OPT = false>
__global__ __launch_bounds__(512, 1) void hcx_kernel_h2048_m_batch_1hop_w16(
    Args1Hop a) {
  constexpr int HD_T = 2048;
  constexpr int KD_T = 8192;
  constexpr int NC_T = 64;
  constexpr int LORA_T = 256;
  constexpr int inj_cta = NC_T - 1;
  constexpr int RED_LD = 34;
  constexpr int RED_LD_S2 = 36;  // 144B row stride: 16B-aligned + bank-free
  constexpr size_t kArM8TotalU4 = 524288u / 16u;     // 32768 uint4s (512 KiB)
  constexpr size_t kArM64PageU4 = 4u * NC_T * 256u;  // 65536 uint4s (1 MiB)
  constexpr size_t kLoraM8TotalU4 = 32768u / 16u;    // 2048 uint4s  (32 KiB)
  constexpr size_t kLoraM64PageU4 = 4096u;           // 4096 uint4s  (64 KiB)
  constexpr size_t kHbM8TotalU4 = 131072u / 16u;     // 8192 uint4s  (128 KiB)
  constexpr size_t kHbM64PageU4 = 4u * NC_T * 64u;   // 16384 uint4s (256 KiB)

  const int i = blockIdx.x, t = threadIdx.x, warp = t >> 5, lane = t & 31;
  const int M = a.M, rk = a.rank, p1 = rk ^ 1, p2 = rk ^ 2, p3 = rk ^ 3;
  const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0), quad = (lane >> 2) & 3;
  const int c0 = quad * 8 + ((lane >> 1) & 1) * 2;
  const int col = 32 * i + lane;
  const int half_id = warp >> 3;
  const int dw = warp & 7;

  __shared__ __align__(16) half s_xn[M_TILE][128 + 8];
  __shared__ union {
    struct {
      __align__(16) float o_part[16][8][RED_LD];
      __align__(16) float oscale_f[8][32];
      __align__(16) uint16_t s_ar_rg[8][32];
    } s0;
    struct {
      __align__(16) uint16_t s_ar[M_TILE][32];
      __align__(16) uint16_t s_peer[3][M_TILE][32];
    } s1;
    struct {
      __align__(16) float wd_red[2][2][4][8][RED_LD_S2];
      __align__(16) uint16_t s_lora_row[64];
      __align__(16) uint16_t s_inj_vec[64];
    } s2;
    struct {
      __align__(16) half ls[16][LORA_T + 8];
      __align__(16) float red[2][8][8][RED_LD];
      __align__(16) uint16_t s_hb[16][8];
      __align__(16) uint16_t s_inj_all[4][64];
    } s3;
  } sh;

  const unsigned ep = ld_local_u32(a.seq + 1);
  const unsigned tag = ep + 1u;
  const unsigned base = ld_local_u32(a.bar + 3);
  const unsigned page4 = tag & 3u;
  const unsigned clr_page4 = (tag + 2u) & 3u;
  const size_t ar_poff =
      kArM8TotalU4 + static_cast<size_t>(page4) * kArM64PageU4;

  // ---- Stage 0 & 1a: Optional fused QPN8 out_proj + bulk NVLink ar push ----
  if constexpr (QPN8_MODE == 1 || QPN8_MODE == 2) {
    const int kb = warp >> 1;
    const int kh_o = warp & 1;
    const int g_base = warp * 4;
    const half* const oscale = reinterpret_cast<const half*>(a.oseg.scale);
    const uint4* const code_ptr =
        a.oseg.codes + static_cast<size_t>(i) * 64 * 32 + lane;
    uint4 o_code[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      o_code[s] = __ldcs(code_ptr + static_cast<size_t>(g_base + s) * 32);
    }
    if (kh_o == 0) {
      if constexpr (QPN8_MODE == 1) {
        sh.s0.oscale_f[kb][lane] =
            __half2float(__ldg(oscale + static_cast<size_t>(kb) * HD_T + col));
      } else if (lane == 0) {
        sh.s0.oscale_f[kb][0] =
            __half2float(__ldg(oscale + static_cast<size_t>(kb) * NC_T + i));
      }
    }
    const int num_rg = (M + 7) >> 3;
    if constexpr (U4OPT) {
      // ---- U4-3 chunked Stage 0: compute-then-reduce ----
      // Upstream walks the row groups one at a time, so o_code[step] is
      // re-unpacked for every row group and each row group's ox loads are
      // serialised behind its own __syncthreads().  Here a chunk of RG_CHUNK
      // row groups is computed first (step is the outer loop, so o_code[step]
      // is unpacked once per step and every row group's ox loads are in
      // flight together); the o_part reduction and the NVLink ar push then
      // run per row group, exactly as upstream.
      constexpr int RG_CHUNK = 4;
      const int rw_ev = ((lane & 16) ? 4 : 0) | (lane & 1);
      const int rw_od = rw_ev | 2;
      const int c_lo = quad * 8 + ((lane >> 1) & 1) * 2;
      for (int cbase = 0; cbase < num_rg; cbase += RG_CHUNK) {
        float acc[RG_CHUNK][8];
#pragma unroll
        for (int j = 0; j < RG_CHUNK; ++j) {
#pragma unroll
          for (int k = 0; k < 8; ++k) acc[j][k] = 0.f;
        }
#pragma unroll
        for (int step = 0; step < 4; ++step) {
          half2 bw[8];
          if constexpr (QPN8_MODE == 1) {
            int8x8_to_half2x4_hcx(make_uint2(o_code[step].x, o_code[step].y),
                                  bw + 0);
            int8x8_to_half2x4_hcx(make_uint2(o_code[step].z, o_code[step].w),
                                  bw + 4);
          } else {
            fp8x8_to_half2x4_hcx(make_uint2(o_code[step].x, o_code[step].y),
                                 bw + 0);
            fp8x8_to_half2x4_hcx(make_uint2(o_code[step].z, o_code[step].w),
                                 bw + 4);
          }
          const unsigned* const B = reinterpret_cast<const unsigned*>(bw);
#pragma unroll
          for (int j = 0; j < RG_CHUNK; ++j) {
            const int rgj = cbase + j;
            if (rgj >= num_rg) continue;
            const int r_glob_j = rgj * 8 + r8;
            const half* const ox_row_j =
                (r_glob_j < M)
                    ? (a.ox + static_cast<size_t>(r_glob_j) * a.oldx)
                    : nullptr;
            uint4 a01 = make_uint4(0u, 0u, 0u, 0u);
            uint4 a23 = make_uint4(0u, 0u, 0u, 0u);
            if (ox_row_j) {
              a01 = __ldg(reinterpret_cast<const uint4*>(
                  ox_row_j + (g_base + step) * 16));
              a23 = __ldg(reinterpret_cast<const uint4*>(
                  ox_row_j + (g_base + step) * 16 + 8));
            }
            mma(acc[j], a01.x, a01.y, B[0], B[1]);
            mma(acc[j], a01.z, a01.w, B[2], B[3]);
            mma(acc[j], a23.x, a23.y, B[4], B[5]);
            mma(acc[j], a23.z, a23.w, B[6], B[7]);
          }
        }
#pragma unroll
        for (int j = 0; j < RG_CHUNK; ++j) {
          const int rgj = cbase + j;
          if (rgj >= num_rg) continue;
          *reinterpret_cast<float2*>(&sh.s0.o_part[warp][rw_ev][c_lo]) =
              make_float2(acc[j][0], acc[j][1]);
          *reinterpret_cast<float2*>(&sh.s0.o_part[warp][rw_od][c_lo]) =
              make_float2(acc[j][2], acc[j][3]);
          *reinterpret_cast<float2*>(&sh.s0.o_part[warp][rw_ev][c_lo + 4]) =
              make_float2(acc[j][4], acc[j][5]);
          *reinterpret_cast<float2*>(&sh.s0.o_part[warp][rw_od][c_lo + 4]) =
              make_float2(acc[j][6], acc[j][7]);
          __syncthreads();
          if (warp < 8) {
            const int m_row = rgj * 8 + warp;
            uint16_t loc_bits = 0u;
            if (m_row < M) {
              float sum = 0.f;
#pragma unroll
              for (int k = 0; k < 8; ++k) {
                const float sv = (QPN8_MODE == 1) ? sh.s0.oscale_f[k][lane]
                                                  : sh.s0.oscale_f[k][0];
                const float pk = sh.s0.o_part[k * 2][warp][lane] +
                                 sh.s0.o_part[k * 2 + 1][warp][lane];
                sum = fmaf(pk, sv, sum);
              }
              half loc_h =
                  __float2half_rn(fminf(fmaxf(sum, -65504.f), 65504.f));
              if (a.p1) {
                loc_h = __float2half_rn(fminf(
                    fmaxf(__half2float(loc_h) +
                              __half2float(__ldg(
                                  a.p1 + static_cast<size_t>(m_row) * HD_T +
                                  col)),
                          -65504.f),
                    65504.f));
              }
              s_xn[m_row][lane] = loc_h;
              loc_bits = escape_sentinel_u16_1hop(__half_as_ushort(loc_h));
            }
            sh.s0.s_ar_rg[warp][lane] = loc_bits;
            __syncwarp();
            if (m_row < M && lane < 4) {
              const uint4 av =
                  reinterpret_cast<const uint4*>(&sh.s0.s_ar_rg[warp][0])[lane];
              const size_t off = ar_poff +
                                 (static_cast<size_t>(rk) * NC_T + i) * 256u +
                                 static_cast<size_t>(m_row) * 4u + lane;
              st_vol4(a.ar[p1] + off, av);
              st_vol4(a.ar[p2] + off, av);
              st_vol4(a.ar[p3] + off, av);
            }
          }
          __syncthreads();
        }
      }
    } else {
  #pragma unroll 1
      for (int rg = 0; rg < num_rg; ++rg) {
        const int r_glob = rg * 8 + r8;
        const half* const ox_row =
            (r_glob < M) ? (a.ox + static_cast<size_t>(r_glob) * a.oldx)
                         : nullptr;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  #pragma unroll
        for (int step = 0; step < 4; ++step) {
          uint4 a01 = make_uint4(0u, 0u, 0u, 0u);
          uint4 a23 = make_uint4(0u, 0u, 0u, 0u);
          if (ox_row) {
            a01 = __ldg(
                reinterpret_cast<const uint4*>(ox_row + (g_base + step) * 16));
            a23 = __ldg(reinterpret_cast<const uint4*>(ox_row +
                                                       (g_base + step) * 16 + 8));
          }
          half2 bw[8];
          if constexpr (QPN8_MODE == 1) {
            int8x8_to_half2x4_hcx(make_uint2(o_code[step].x, o_code[step].y),
                                  bw + 0);
            int8x8_to_half2x4_hcx(make_uint2(o_code[step].z, o_code[step].w),
                                  bw + 4);
          } else {
            fp8x8_to_half2x4_hcx(make_uint2(o_code[step].x, o_code[step].y),
                                 bw + 0);
            fp8x8_to_half2x4_hcx(make_uint2(o_code[step].z, o_code[step].w),
                                 bw + 4);
          }
          const unsigned* const B = reinterpret_cast<const unsigned*>(bw);
          mma(acc, a01.x, a01.y, B[0], B[1]);
          mma(acc, a01.z, a01.w, B[2], B[3]);
          mma(acc, a23.x, a23.y, B[4], B[5]);
          mma(acc, a23.z, a23.w, B[6], B[7]);
        }
        const int rw_ev = ((lane & 16) ? 4 : 0) | (lane & 1);
        const int rw_od = rw_ev | 2;
        const int c_lo = quad * 8 + ((lane >> 1) & 1) * 2;
        *reinterpret_cast<float2*>(&sh.s0.o_part[warp][rw_ev][c_lo]) =
            make_float2(acc[0], acc[1]);
        *reinterpret_cast<float2*>(&sh.s0.o_part[warp][rw_od][c_lo]) =
            make_float2(acc[2], acc[3]);
        *reinterpret_cast<float2*>(&sh.s0.o_part[warp][rw_ev][c_lo + 4]) =
            make_float2(acc[4], acc[5]);
        *reinterpret_cast<float2*>(&sh.s0.o_part[warp][rw_od][c_lo + 4]) =
            make_float2(acc[6], acc[7]);
        __syncthreads();

        if (warp < 8) {
          const int m_row = rg * 8 + warp;
          uint16_t loc_bits = 0u;
          if (m_row < M) {
            float sum = 0.f;
  #pragma unroll
            for (int k = 0; k < 8; ++k) {
              const float sv = (QPN8_MODE == 1) ? sh.s0.oscale_f[k][lane]
                                                : sh.s0.oscale_f[k][0];
              const float pk = sh.s0.o_part[k * 2][warp][lane] +
                               sh.s0.o_part[k * 2 + 1][warp][lane];
              sum = fmaf(pk, sv, sum);
            }
            half loc_h = __float2half_rn(fminf(fmaxf(sum, -65504.f), 65504.f));
            if (a.p1) {
              loc_h = __float2half_rn(fminf(
                  fmaxf(__half2float(loc_h) +
                            __half2float(__ldg(
                                a.p1 + static_cast<size_t>(m_row) * HD_T + col)),
                        -65504.f),
                  65504.f));
            }
            s_xn[m_row][lane] = loc_h;
            loc_bits = escape_sentinel_u16_1hop(__half_as_ushort(loc_h));
          }
          sh.s0.s_ar_rg[warp][lane] = loc_bits;
          __syncwarp();
          if (m_row < M && lane < 4) {
            const uint4 av =
                reinterpret_cast<const uint4*>(&sh.s0.s_ar_rg[warp][0])[lane];
            const size_t off = ar_poff +
                               (static_cast<size_t>(rk) * NC_T + i) * 256u +
                               static_cast<size_t>(m_row) * 4u + lane;
            st_vol4(a.ar[p1] + off, av);
            st_vol4(a.ar[p2] + off, av);
            st_vol4(a.ar[p3] + off, av);
          }
        }
        __syncthreads();
      }
    }
  } else if constexpr (QPN8_MODE == 0) {
    for (int m_row = warp; m_row < M; m_row += 16) {
      half loc_h = __ldg(a.p0 + static_cast<size_t>(m_row) * HD_T + col);
      if (a.p1) {
        loc_h = __float2half_rn(fminf(
            fmaxf(__half2float(loc_h) +
                      __half2float(__ldg(
                          a.p1 + static_cast<size_t>(m_row) * HD_T + col)),
                  -65504.f),
            65504.f));
      }
      s_xn[m_row][lane] = loc_h;
      sh.s1.s_ar[m_row][lane] =
          escape_sentinel_u16_1hop(__half_as_ushort(loc_h));
    }
    __syncthreads();
    const int n_ar4 = M * 4;
    if (warp < 15) {
      const int p_idx = warp / 5;
      const int sub_t = (warp % 5) * 32 + lane;
      uint4* const dst =
          ((p_idx == 0) ? a.ar[p1] : ((p_idx == 1) ? a.ar[p2] : a.ar[p3])) +
          ar_poff + (static_cast<size_t>(rk) * NC_T + i) * 256u;
      for (int u = sub_t; u < n_ar4; u += 160) {
        st_vol4(dst + u, reinterpret_cast<const uint4*>(&sh.s1.s_ar[0][0])[u]);
      }
    }
  } else {
    for (int m_row = warp; m_row < M; m_row += 16) {
      s_xn[m_row][lane] = __ldg(a.p0 + static_cast<size_t>(m_row) * HD_T + col);
    }
  }

  // ---- Stage 1b: Bulk ar poll + Combine + res_out + GemmaRMSNorm -> s_xn ----
  half nwv[4];
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    nwv[b] = __ldg(a.nw + (a.nw_full ? b * HD_T + col : col));
  }
  uint4* const ar_rk_base = a.ar[rk] + ar_poff;
  const int n_ar4 = M * 4;
  if (warp < 15) {
    const int p_idx = warp / 5;
    const int sub_t = (warp % 5) * 32 + lane;
    const int src_rk = (p_idx == 0) ? p1 : ((p_idx == 1) ? p2 : p3);
    uint4* const src =
        ar_rk_base + (static_cast<size_t>(src_rk) * NC_T + i) * 256u;
    for (int u = sub_t; u < n_ar4; u += 160) {
      uint4 pv;
      const long long start = clock64();
      unsigned iter = 0u;
      do {
        asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(pv.x), "=r"(pv.y), "=r"(pv.z), "=r"(pv.w)
                     : "l"(src + u));
        if (((++iter & 0xffffu) == 0u) && (clock64() - start > 4000000000LL))
          __trap();
      } while (has_sentinel_u4_1hop(pv));
      reinterpret_cast<uint4*>(&sh.s1.s_peer[p_idx][0][0])[u] = pv;
    }
  }
  __syncthreads();

  float4* const sq4 = reinterpret_cast<float4*>(a.sq);
  if constexpr (U4OPT) {
    // ---- U4-3 Stage 1b: batched res/res_out traffic ----
    // Upstream issues one dependent 2-byte load per 2 KB block of the
    // residual, so every block pays a full memory latency and the four
    // blocks of a row are serialised.  Here every res load of this warp's
    // rows is issued up front (all in flight together) and the per-row
    // block loads are batched before their first use; the inj scalars are
    // prefetched for the same reason.  The arithmetic is unchanged.
    constexpr int kRowsPerWarp = M_TILE / 16;
    uint2 inj_buf[kRowsPerWarp];
    half rv_pre[kRowsPerWarp][4];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
      const int mr = warp + r * 16;
      inj_buf[r] = (mr < M)
                       ? __ldg(reinterpret_cast<const uint2*>(a.inj + mr * 4))
                       : make_uint2(0u, 0u);
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        rv_pre[r][b] =
            (mr < M) ? ld_res_half(a.res + static_cast<size_t>(mr) * KD_T +
                                   b * HD_T + col)
                     : __float2half(0.f);
      }
    }
#pragma unroll
    for (int r_it = 0; r_it < kRowsPerWarp; ++r_it) {
      const int m_row = warp + r_it * 16;
      if (m_row >= M) break;
      const uint2 inj_raw = inj_buf[r_it];
      float g_lane = 0.f;
      if (lane < 4) {
        const unsigned iw = (lane & 2) ? inj_raw.y : inj_raw.x;
        const uint16_t ih =
            static_cast<uint16_t>((lane & 1) ? (iw >> 16) : (iw & 0xffffu));
        g_lane = 2.0f * sigm(__half2float(__ushort_as_half(ih)) * 0.25f);
      }
      const float g[4] = {__shfl_sync(0xffffffffu, g_lane, 0),
                          __shfl_sync(0xffffffffu, g_lane, 1),
                          __shfl_sync(0xffffffffu, g_lane, 2),
                          __shfl_sync(0xffffffffu, g_lane, 3)};

      const float v_own = __half2float(s_xn[m_row][lane]);
      const float x1 =
          __half2float(__ushort_as_half(sh.s1.s_peer[0][m_row][lane]));
      const float x2 =
          __half2float(__ushort_as_half(sh.s1.s_peer[1][m_row][lane]));
      const float x3 =
          __half2float(__ushort_as_half(sh.s1.s_peer[2][m_row][lane]));
      const float near = (rk & 1) ? x1 + v_own : v_own + x1;
      const float far = (rk & 1) ? x3 + x2 : x2 + x3;
      const float v_sum = (rk & 2) ? far + near : near + far;
      const float B =
          __half2float(__float2half_rn(fminf(fmaxf(v_sum, -65504.f), 65504.f)));

      float sums[4];
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const float h_f =
            fminf(fmaxf(__half2float(rv_pre[r_it][b]) + B * g[b], -65504.f),
                  65504.f);
        const half oh = __float2half_rn(h_f);
        st_res_half(
            a.res_out + static_cast<size_t>(m_row) * KD_T + b * HD_T + col, oh);
        s_xn[m_row][b * 32 + lane] = oh;
        const float of = __half2float(oh);
        sums[b] = of * of;
      }
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) {
#pragma unroll
        for (int b = 0; b < 4; ++b)
          sums[b] += __shfl_xor_sync(0xffffffffu, sums[b], s);
      }
      if (lane == 0) {
        sq4[m_row * NC_T + i] = make_float4(sums[0], sums[1], sums[2], sums[3]);
      }
    }
  } else {
    for (int m_row = warp; m_row < M; m_row += 16) {
      const uint2 inj_raw =
          __ldg(reinterpret_cast<const uint2*>(a.inj + m_row * 4));
      float g_lane = 0.f;
      if (lane < 4) {
        const unsigned iw = (lane & 2) ? inj_raw.y : inj_raw.x;
        const uint16_t ih =
            static_cast<uint16_t>((lane & 1) ? (iw >> 16) : (iw & 0xffffu));
        g_lane = 2.0f * sigm(__half2float(__ushort_as_half(ih)) * 0.25f);
      }
      const float g[4] = {__shfl_sync(0xffffffffu, g_lane, 0),
                          __shfl_sync(0xffffffffu, g_lane, 1),
                          __shfl_sync(0xffffffffu, g_lane, 2),
                          __shfl_sync(0xffffffffu, g_lane, 3)};

      const float v_own = __half2float(s_xn[m_row][lane]);
      const float x1 =
          __half2float(__ushort_as_half(sh.s1.s_peer[0][m_row][lane]));
      const float x2 =
          __half2float(__ushort_as_half(sh.s1.s_peer[1][m_row][lane]));
      const float x3 =
          __half2float(__ushort_as_half(sh.s1.s_peer[2][m_row][lane]));
      const float near = (rk & 1) ? x1 + v_own : v_own + x1;
      const float far = (rk & 1) ? x3 + x2 : x2 + x3;
      const float v_sum = (rk & 2) ? far + near : near + far;
      const float B =
          __half2float(__float2half_rn(fminf(fmaxf(v_sum, -65504.f), 65504.f)));

      float sums[4];
  #pragma unroll
      for (int b = 0; b < 4; ++b) {
        const half rv = ld_res_half(a.res + static_cast<size_t>(m_row) * KD_T +
                                    b * HD_T + col);
        const float h_f =
            fminf(fmaxf(__half2float(rv) + B * g[b], -65504.f), 65504.f);
        const half oh = __float2half_rn(h_f);
        st_res_half(
            a.res_out + static_cast<size_t>(m_row) * KD_T + b * HD_T + col, oh);
        s_xn[m_row][b * 32 + lane] = oh;
        const float of = __half2float(oh);
        sums[b] = of * of;
      }
  #pragma unroll
      for (int s = 16; s > 0; s >>= 1) {
  #pragma unroll
        for (int b = 0; b < 4; ++b)
          sums[b] += __shfl_xor_sync(0xffffffffu, sums[b], s);
      }
      if (lane == 0) {
        sq4[m_row * NC_T + i] = make_float4(sums[0], sums[1], sums[2], sums[3]);
      }
    }
  }

  // Self-reset consumed ar_m64 slots on current page4 before Barrier #1
  if (warp < 15) {
    const int p_idx = warp / 5;
    const int sub_t = (warp % 5) * 32 + lane;
    const int src_rk = (p_idx == 0) ? p1 : ((p_idx == 1) ? p2 : p3);
    uint4* const src =
        ar_rk_base + (static_cast<size_t>(src_rk) * NC_T + i) * 256u;
    const uint4 sent =
        make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu);
    for (int u = sub_t; u < n_ar4; u += 160) {
      st_vol4(src + u, sent);
    }
  }

  grid_bar_epoch(a.bar + 2, base + NC_T);

  for (int m_row = warp; m_row < M_TILE; m_row += 16) {
    if (m_row < M) {
      const float4 q0 = __ldcg(sq4 + m_row * NC_T + lane);
      const float4 q1 = __ldcg(sq4 + m_row * NC_T + 32 + lane);
      float sums[4] = {q0.x + q1.x, q0.y + q1.y, q0.z + q1.z, q0.w + q1.w};
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) {
#pragma unroll
        for (int b = 0; b < 4; ++b)
          sums[b] += __shfl_xor_sync(0xffffffffu, sums[b], s);
      }
      const float my_sum =
          (lane == 0)
              ? sums[0]
              : ((lane == 1) ? sums[1] : ((lane == 2) ? sums[2] : sums[3]));
      float rrms_lane = 0.f;
      if (lane < 4) rrms_lane = rsqrtf(my_sum * (1.f / 2048.f) + a.eps);
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const float rrms = __shfl_sync(0xffffffffu, rrms_lane, b);
        float y = __half2float(s_xn[m_row][b * 32 + lane]) * rrms;
        y = fminf(fmaxf(y + y * __half2float(nwv[b]), -65504.f), 65504.f);
        s_xn[m_row][b * 32 + lane] = __float2half_rn(y);
      }
    } else {
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        s_xn[m_row][b * 32 + lane] = __float2half_rn(0.f);
      }
    }
  }
  __syncthreads();

  // ---- Stage 2: Sharded HC down + inj + ONE bulk LoRA 1-hop exchange ----
  uint4 wreg[FP16_W ? 4 : 2];
  half wd_sc_h = __float2half_rn(0.f);
  if constexpr (FP16_W) {
    const uint4* const wp =
        a.wd_q8 + static_cast<size_t>(i * 8 + dw) * 4 * 32 + lane;
    load_w4_rot(wreg, wp, i);
  } else {
    const int wd_w = dw >> 1;
    const int shalf = dw & 1;
    const uint4* const wp =
        a.wd_q8 + static_cast<size_t>(i * 4 + wd_w) * 4 * 32 + lane;
    wreg[0] = ldgv(wp + (shalf * 2 + 0) * 32);
    wreg[1] = ldgv(wp + (shalf * 2 + 1) * 32);
    wd_sc_h = __ldg(a.wd_sc + static_cast<size_t>(i * 4 + wd_w) * 2 * 32 +
                    shalf * 32 + lane);
  }

  float4* const dpart_f4 = reinterpret_cast<float4*>(a.dpart);
  float* const dpart_inj = a.dpart + 64 * 64 * 64;
  const int num_rg = (M + 7) >> 3;
  const int num_pairs = (num_rg + 1) >> 1;
  const int tile_d = dw >> 2;
  const int b_stream = dw & 3;
#pragma unroll 1
  for (int pair = 0; pair < num_pairs; ++pair) {
    const int rg = pair * 2 + half_id;
    if (rg < num_rg) {
      const int r_glob = rg * 8 + r8;
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      if constexpr (FP16_W) {
#pragma unroll
        for (int s = 0; s < 2; ++s) {
          const int k = (b_stream * 2 + s) * 16;
          const uint4 x0 = *reinterpret_cast<const uint4*>(&s_xn[r_glob][k]);
          const uint4 x1 =
              *reinterpret_cast<const uint4*>(&s_xn[r_glob][k + 8]);
          const uint4 w0 = wreg[s * 2 + 0];
          const uint4 w1 = wreg[s * 2 + 1];
          mma(acc, x0.x, x0.y, w0.x, w0.y);
          mma(acc, x0.z, x0.w, w0.z, w0.w);
          mma(acc, x1.x, x1.y, w1.x, w1.y);
          mma(acc, x1.z, x1.w, w1.z, w1.w);
        }
      } else {
#pragma unroll
        for (int s = 0; s < 2; ++s) {
          const int k = (b_stream * 2 + s) * 16;
          const uint4 x0 = *reinterpret_cast<const uint4*>(&s_xn[r_glob][k]);
          const uint4 x1 =
              *reinterpret_cast<const uint4*>(&s_xn[r_glob][k + 8]);
          half2 bw[8];
          int8x8_to_half2x4_hcx(make_uint2(wreg[s].x, wreg[s].y), bw + 0);
          int8x8_to_half2x4_hcx(make_uint2(wreg[s].z, wreg[s].w), bw + 4);
          const unsigned* const B = reinterpret_cast<const unsigned*>(bw);
          mma(acc, x0.x, x0.y, B[0], B[1]);
          mma(acc, x0.z, x0.w, B[2], B[3]);
          mma(acc, x1.x, x1.y, B[4], B[5]);
          mma(acc, x1.z, x1.w, B[6], B[7]);
        }
        const float sf = __half2float(wd_sc_h);
        const float s_0 = __shfl_sync(0xffffffffu, sf, c0);
        const float s_1 = __shfl_sync(0xffffffffu, sf, c0 + 1);
        const float s_2 = __shfl_sync(0xffffffffu, sf, c0 + 4);
        const float s_3 = __shfl_sync(0xffffffffu, sf, c0 + 5);
        acc[0] *= s_0;
        acc[1] *= s_1;
        acc[2] *= s_0;
        acc[3] *= s_1;
        acc[4] *= s_2;
        acc[5] *= s_3;
        acc[6] *= s_2;
        acc[7] *= s_3;
      }
      const int rw_ev = ((lane & 16) ? 4 : 0) | (lane & 1);
      const int rw_od = rw_ev | 2;
      const int c_lo = quad * 8 + ((lane >> 1) & 1) * 2;
      *reinterpret_cast<float2*>(
          &sh.s2.wd_red[half_id][tile_d][b_stream][rw_ev][c_lo]) =
          make_float2(acc[0], acc[1]);
      *reinterpret_cast<float2*>(
          &sh.s2.wd_red[half_id][tile_d][b_stream][rw_od][c_lo]) =
          make_float2(acc[2], acc[3]);
      *reinterpret_cast<float2*>(
          &sh.s2.wd_red[half_id][tile_d][b_stream][rw_ev][c_lo + 4]) =
          make_float2(acc[4], acc[5]);
      *reinterpret_cast<float2*>(
          &sh.s2.wd_red[half_id][tile_d][b_stream][rw_od][c_lo + 4]) =
          make_float2(acc[6], acc[7]);
    }
    __syncthreads();
    if (rg < num_rg) {
      const int m_out = rg * 8 + dw;
      if (m_out < M && lane < 16) {
        const int td = lane >> 3;
        const int c_base = (lane & 7) * 4;
        const float4 v0 = *reinterpret_cast<const float4*>(
            &sh.s2.wd_red[half_id][td][0][dw][c_base]);
        const float4 v1 = *reinterpret_cast<const float4*>(
            &sh.s2.wd_red[half_id][td][1][dw][c_base]);
        const float4 v2 = *reinterpret_cast<const float4*>(
            &sh.s2.wd_red[half_id][td][2][dw][c_base]);
        const float4 v3 = *reinterpret_cast<const float4*>(
            &sh.s2.wd_red[half_id][td][3][dw][c_base]);
        dpart_f4[(m_out * 16 + lane) * NC_T + i] = make_float4(
            (v0.x + v1.x) + (v2.x + v3.x), (v0.y + v1.y) + (v2.y + v3.y),
            (v0.z + v1.z) + (v2.z + v3.z), (v0.w + v1.w) + (v2.w + v3.w));
      }
    }
    if (pair + 1 < num_pairs) __syncthreads();
  }

  const half* const inj_w_base = FP16_W ? a.wd_sc : (a.wd_sc + 16384);
  float iw_f[4];
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    iw_f[b] = __half2float(
        __ldg(inj_w_base + static_cast<size_t>(i * 4 + b) * 32 + lane));
  }
  for (int m_row = warp; m_row < M; m_row += 16) {
    float acc_i = 0.f;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      acc_i = fmaf(__half2float(s_xn[m_row][b * 32 + lane]), iw_f[b], acc_i);
    }
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
      acc_i += __shfl_xor_sync(0xffffffffu, acc_i, s);
    }
    if (lane == 0) {
      dpart_inj[m_row * NC_T + i] = acc_i;
    }
  }

  grid_bar_epoch(a.bar + 2, base + 2u * NC_T);

  const size_t lora_poff =
      kLoraM8TotalU4 + static_cast<size_t>(page4) * kLoraM64PageU4;
  uint4* const lora_rk = a.lora[rk] + lora_poff;
  uint4* const lora_p1 = a.lora[p1] + lora_poff;
  uint4* const lora_p2 = a.lora[p2] + lora_poff;
  uint4* const lora_p3 = a.lora[p3] + lora_poff;

  if (i < M) {
    const float4 f0 = __ldcg(dpart_f4 + (i * 16 + warp) * NC_T + lane);
    const float4 f1 = __ldcg(dpart_f4 + (i * 16 + warp) * NC_T + 32 + lane);
    float s0 = f0.x + f1.x;
    float s1 = f0.y + f1.y;
    float s2_v = f0.z + f1.z;
    float s3 = f0.w + f1.w;
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
      s0 += __shfl_xor_sync(0xffffffffu, s0, s);
      s1 += __shfl_xor_sync(0xffffffffu, s1, s);
      s2_v += __shfl_xor_sync(0xffffffffu, s2_v, s);
      s3 += __shfl_xor_sync(0xffffffffu, s3, s);
    }
    if (lane == 0) {
      auto act_lora = [](float q) -> uint16_t {
        const float xx = q * 0.25f;
        return escape_sentinel_u16_1hop(
            __half_as_ushort(__float2half_rn(xx * sigm(xx))));
      };
      const uint32_t w01 = static_cast<uint32_t>(act_lora(s0)) |
                           (static_cast<uint32_t>(act_lora(s1)) << 16);
      const uint32_t w23 = static_cast<uint32_t>(act_lora(s2_v)) |
                           (static_cast<uint32_t>(act_lora(s3)) << 16);
      reinterpret_cast<uint2*>(&sh.s2.s_lora_row[0])[warp] =
          make_uint2(w01, w23);
    }
  }
  if (i == inj_cta) {
    for (int m_row = warp; m_row < M_TILE; m_row += 16) {
      uint16_t bits = 0u;
      if (m_row < M) {
        float ip = __ldcg(dpart_inj + m_row * NC_T + lane) +
                   __ldcg(dpart_inj + m_row * NC_T + 32 + lane);
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
          ip += __shfl_xor_sync(0xffffffffu, ip, s);
        }
        bits = escape_sentinel_u16_1hop(__half_as_ushort(__float2half_rn(ip)));
      }
      if (lane == 0) {
        sh.s2.s_inj_vec[m_row] = bits;
      }
    }
  }
  __syncthreads();

  if (i < M && warp == 0 && lane < 8) {
    const uint4 pv = reinterpret_cast<const uint4*>(&sh.s2.s_lora_row[0])[lane];
    const int l_off = lora_off_u4(i, rk * 8 + lane);
    st_vol4(lora_p1 + l_off, pv);
    st_vol4(lora_p2 + l_off, pv);
    st_vol4(lora_p3 + l_off, pv);
    st_vol4(lora_rk + l_off, pv);
  }
  if (i == inj_cta && warp == 1 && lane < num_rg) {
    const uint4 iv = reinterpret_cast<const uint4*>(&sh.s2.s_inj_vec[0])[lane];
    const int ioff = rk * 16 + 8 + lane;
    st_vol4(lora_p1 + ioff, iv);
    st_vol4(lora_p2 + ioff, iv);
    st_vol4(lora_p3 + ioff, iv);
    st_vol4(lora_rk + ioff, iv);
  }

  // ---- Stage 3a: Preload wu ONCE overlapped with distributed LoRA poll ----
  half wu_sc_h = __float2half_rn(0.f);
  if constexpr (FP16_W) {
    const uint4* const up =
        a.wu_q8 + static_cast<size_t>(i * 8 + dw) * 4 * 32 + lane;
    load_w4_rot(wreg, up, i);
  } else {
    const int uw = dw >> 1;
    const int uh = dw & 1;
    const uint4* const up =
        a.wu_q8 + static_cast<size_t>(i * 4 + uw) * 4 * 32 + lane;
    wreg[0] = ldgv(up + (uh * 2 + 0) * 32);
    wreg[1] = ldgv(up + (uh * 2 + 1) * 32);
    wu_sc_h = __ldg(a.wu_sc + static_cast<size_t>(i * 4 + uw) * 32 + lane);
  }

  if (i < M && warp == 0) {
    const uint4* const lp = lora_rk + lora_off_u4(i, lane);
    uint4 lv;
    const long long start = clock64();
    unsigned iter = 0u;
    do {
      asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(lv.x), "=r"(lv.y), "=r"(lv.z), "=r"(lv.w)
                   : "l"(lp));
      if (((++iter & 0xffffu) == 0u) && (clock64() - start > 4000000000LL))
        __trap();
    } while (has_sentinel_u4_1hop(lv));
  }
  if (i == inj_cta && warp < 4 && lane < num_rg) {
    const uint4* const ip = lora_rk + warp * 16 + 8 + lane;
    uint4 iv;
    const long long start = clock64();
    unsigned iter = 0u;
    do {
      asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(iv.x), "=r"(iv.y), "=r"(iv.z), "=r"(iv.w)
                   : "l"(ip));
      if (((++iter & 0xffffu) == 0u) && (clock64() - start > 4000000000LL))
        __trap();
    } while (has_sentinel_u4_1hop(iv));
    reinterpret_cast<uint4*>(&sh.s3.s_inj_all[warp][0])[lane] = iv;
  }

  grid_bar_epoch(a.bar + 2, base + 3u * NC_T);

  if (i == inj_cta && t < M) {
    const uint32_t i01 = static_cast<uint32_t>(sh.s3.s_inj_all[0][t]) |
                         (static_cast<uint32_t>(sh.s3.s_inj_all[1][t]) << 16);
    const uint32_t i23 = static_cast<uint32_t>(sh.s3.s_inj_all[2][t]) |
                         (static_cast<uint32_t>(sh.s3.s_inj_all[3][t]) << 16);
    *reinterpret_cast<uint2*>(a.inj_out + t * 4) = make_uint2(i01, i23);
  }

  // ---- Stage 3b & 3c: Sharded HC up + gate-mix + bulk hb 1-hop exchange ----
  const size_t hb_poff =
      kHbM8TotalU4 + static_cast<size_t>(page4) * kHbM64PageU4;
  uint4* const hb_rk_base = a.hb[rk] + hb_poff;
  uint4* const hb_p1 =
      a.hb[p1] + hb_poff + (static_cast<size_t>(rk) * NC_T + i) * 64u;
  uint4* const hb_p2 =
      a.hb[p2] + hb_poff + (static_cast<size_t>(rk) * NC_T + i) * 64u;
  uint4* const hb_p3 =
      a.hb[p3] + hb_poff + (static_cast<size_t>(rk) * NC_T + i) * 64u;
  uint4* const hb_rk_p1 =
      hb_rk_base + (static_cast<size_t>(p1) * NC_T + i) * 64u;
  uint4* const hb_rk_p2 =
      hb_rk_base + (static_cast<size_t>(p2) * NC_T + i) * 64u;
  uint4* const hb_rk_p3 =
      hb_rk_base + (static_cast<size_t>(p3) * NC_T + i) * 64u;

  const int uw = dw >> 1;
  const int uh = dw & 1;
#pragma unroll 1
  for (int r_base = 0; r_base < M; r_base += 16) {
    const int chunk_rows = (M - r_base < 16) ? (M - r_base) : 16;
    const int r_ld = r_base + warp;
    const int c_ld = (lane + (i << 3)) & 31;
    uint4 lv = make_uint4(0u, 0u, 0u, 0u);
    if (r_ld < M) {
      lv = __ldcg(lora_rk + lora_off_u4(r_ld, c_ld));
    }
    *reinterpret_cast<uint4*>(&sh.s3.ls[warp][c_ld * 8]) = lv;
    __syncthreads();

    if (r_base + half_id * 8 < M) {
      const int r_sub = half_id * 8 + r8;
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      if constexpr (FP16_W) {
#pragma unroll
        for (int s = 0; s < 2; ++s) {
          const int k = (uw * 4 + uh * 2 + s) * 16;
          const uint4 x0 = *reinterpret_cast<const uint4*>(&sh.s3.ls[r_sub][k]);
          const uint4 x1 =
              *reinterpret_cast<const uint4*>(&sh.s3.ls[r_sub][k + 8]);
          const uint4 w0 = wreg[s * 2 + 0];
          const uint4 w1 = wreg[s * 2 + 1];
          mma(acc, x0.x, x0.y, w0.x, w0.y);
          mma(acc, x0.z, x0.w, w0.z, w0.w);
          mma(acc, x1.x, x1.y, w1.x, w1.y);
          mma(acc, x1.z, x1.w, w1.z, w1.w);
        }
      } else {
#pragma unroll
        for (int s = 0; s < 2; ++s) {
          const int k = (uw * 4 + uh * 2 + s) * 16;
          const uint4 x0 = *reinterpret_cast<const uint4*>(&sh.s3.ls[r_sub][k]);
          const uint4 x1 =
              *reinterpret_cast<const uint4*>(&sh.s3.ls[r_sub][k + 8]);
          half2 bw[8];
          int8x8_to_half2x4_hcx(make_uint2(wreg[s].x, wreg[s].y), bw + 0);
          int8x8_to_half2x4_hcx(make_uint2(wreg[s].z, wreg[s].w), bw + 4);
          const unsigned* const B = reinterpret_cast<const unsigned*>(bw);
          mma(acc, x0.x, x0.y, B[0], B[1]);
          mma(acc, x0.z, x0.w, B[2], B[3]);
          mma(acc, x1.x, x1.y, B[4], B[5]);
          mma(acc, x1.z, x1.w, B[6], B[7]);
        }
        const float sc_f = __half2float(wu_sc_h);
        const float sc0 = __shfl_sync(0xffffffffu, sc_f, c0);
        const float sc1 = __shfl_sync(0xffffffffu, sc_f, c0 + 1);
        const float sc2 = __shfl_sync(0xffffffffu, sc_f, c0 + 4);
        const float sc3 = __shfl_sync(0xffffffffu, sc_f, c0 + 5);
        acc[0] *= sc0;
        acc[1] *= sc1;
        acc[2] *= sc0;
        acc[3] *= sc1;
        acc[4] *= sc2;
        acc[5] *= sc3;
        acc[6] *= sc2;
        acc[7] *= sc3;
      }
      const int rw_ev = ((lane & 16) ? 4 : 0) | (lane & 1);
      const int rw_od = rw_ev | 2;
      const int c_lo = quad * 8 + ((lane >> 1) & 1) * 2;
      *reinterpret_cast<float2*>(&sh.s3.red[half_id][dw][rw_ev][c_lo]) =
          make_float2(acc[0], acc[1]);
      *reinterpret_cast<float2*>(&sh.s3.red[half_id][dw][rw_od][c_lo]) =
          make_float2(acc[2], acc[3]);
      *reinterpret_cast<float2*>(&sh.s3.red[half_id][dw][rw_ev][c_lo + 4]) =
          make_float2(acc[4], acc[5]);
      *reinterpret_cast<float2*>(&sh.s3.red[half_id][dw][rw_od][c_lo + 4]) =
          make_float2(acc[6], acc[7]);
    }
    __syncthreads();

    if (warp < chunk_rows) {
      const int m_out = r_base + warp;
      const float u_lane =
          (sh.s3.red[half_id][0][dw][lane] + sh.s3.red[half_id][1][dw][lane]) +
          (sh.s3.red[half_id][2][dw][lane] + sh.s3.red[half_id][3][dw][lane]) +
          (sh.s3.red[half_id][4][dw][lane] + sh.s3.red[half_id][5][dw][lane]) +
          (sh.s3.red[half_id][6][dw][lane] + sh.s3.red[half_id][7][dw][lane]);
      const float sg_lane = sigm(__half2float(__float2half_rn(u_lane)));
      const int h8 = lane & 7;
      float mixed = 0.f;
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const float sg = __shfl_sync(0xffffffffu, sg_lane, b * 8 + h8);
        if ((lane >> 3) == rk) {
          mixed = fmaf(sg, __half2float(s_xn[m_out][b * 32 + lane]), mixed);
        }
      }
      if ((lane >> 3) == rk) {
        const half out_h = __float2half_rn(mixed * 0.25f);
        a.blk_out[static_cast<size_t>(m_out) * HD_T + col] = out_h;
        sh.s3.s_hb[warp][h8] =
            escape_sentinel_u16_1hop(__half_as_ushort(out_h));
      }
      __syncwarp();
      if (lane < 3) {
        uint4* const dst = (lane == 0) ? hb_p1 : ((lane == 1) ? hb_p2 : hb_p3);
        st_vol4(dst + m_out,
                *reinterpret_cast<const uint4*>(&sh.s3.s_hb[warp][0]));
      }
    }
  }

  const uint4 sent =
      make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu);
  if (warp >= 9 && warp < 15) {
    const int sub_w = warp - 9;
    const int clr_p_idx = sub_w >> 1;
    const int m_clr = (sub_w & 1) * 32 + lane;
    const int clr_rk = (clr_p_idx == 0) ? p1 : ((clr_p_idx == 1) ? p2 : p3);
    uint4* const hb_clr = a.hb[rk] + kHbM8TotalU4 +
                          static_cast<size_t>(clr_page4) * kHbM64PageU4 +
                          (static_cast<size_t>(clr_rk) * NC_T + i) * 64u;
    st_vol4(hb_clr + m_clr, sent);
  } else if (warp == 15) {
    uint4* const lora_clr = a.lora[rk] + kLoraM8TotalU4 +
                            static_cast<size_t>(clr_page4) * kLoraM64PageU4;
    st_vol4(lora_clr + lora_off_u4(i, lane), sent);
  }
  if (i < 4 && warp == 8 && lane < 8) {
    uint4* const lora_clr = a.lora[rk] + kLoraM8TotalU4 +
                            static_cast<size_t>(clr_page4) * kLoraM64PageU4;
    st_vol4(lora_clr + i * 16 + 8 + lane, sent);
  }

  if (warp < 6) {
    const int p_idx = warp >> 1;
    const int m_poll = (warp & 1) * 32 + lane;
    if (m_poll < M) {
      uint4* const src =
          (p_idx == 0) ? hb_rk_p1 : ((p_idx == 1) ? hb_rk_p2 : hb_rk_p3);
      const int src_rk = (p_idx == 0) ? p1 : ((p_idx == 1) ? p2 : p3);
      uint4 pv;
      const long long start = clock64();
      unsigned iter = 0u;
      do {
        asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(pv.x), "=r"(pv.y), "=r"(pv.z), "=r"(pv.w)
                     : "l"(src + m_poll));
        if (((++iter & 0xffffu) == 0u) && (clock64() - start > 4000000000LL))
          __trap();
      } while (has_sentinel_u4_1hop(pv));
      *reinterpret_cast<uint4*>(a.blk_out + static_cast<size_t>(m_poll) * HD_T +
                                32 * i + 8 * src_rk) = pv;
    }
  }

  if (i == 0 && t == 0) {
    a.bar[3] = base + 3u * NC_T;
    a.seq[1] = tag;
  }
}

// 2-Hop Replicated-wu INT8 + Optional half4 dpart HCX kernel for H=2048, M<=8,
// TP4 full-mesh.
//   - Keeps wd sharded K=32 INT8 (0.52 MB) + optional half4 dpart (278 KB)
//   - Replicates wu K=64 INT8 (2.00 MiB = 32 KB/CTA) and preloads it across
//     all 8 warps DURING the ~3.4 us lora NVLink flight (CTA 0 warms wu to L2
//     in Stage 3 and polls lora first so bar[4] is released with zero delay!)
//   - Eliminates Hop 3 (hb push/poll/clear/sync) completely across all 78
//   layers!
template <int QPN8_MODE = 0, bool HALF4_DPART = true>
__global__ __launch_bounds__(256, 1) void hcx_kernel_h2048_m8_2hop(Args1Hop a) {
  constexpr int HD_T = 2048;
  constexpr int KD_T = 8192;
  constexpr int NC_T = 64;
  constexpr int LORA_T = 256;
  constexpr int LW_U4 = 33;
  constexpr size_t AR_PAGE_U4 = 4u * NC_T * 32u;
  constexpr size_t LORA_PAGE_U4 = 8u * LW_U4;

  const int i = blockIdx.x, t = threadIdx.x, warp = t >> 5, lane = t & 31;
  const int M = a.M, rk = a.rank, p1 = rk ^ 1, p2 = rk ^ 2, p3 = rk ^ 3;
  const unsigned ep = ldv(a.seq), tag = ep + 1u;
  const unsigned base = ldv(a.bar + 3);
  const unsigned page4 = tag & 3u;
  const unsigned clr_page4 = (tag + 2u) & 3u;
  const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0), quad = (lane >> 2) & 3;
  const int c0 = quad * 8 + ((lane >> 1) & 1) * 2;
  constexpr int wd_warps = 4;
  const int row = warp, col = 32 * i + lane;
  const bool act = row < M;
  const int n_ar4 = M * 4;

  const size_t ar_poff = static_cast<size_t>(page4) * AR_PAGE_U4;
  uint4* const ar_rk_base = a.ar[rk] + ar_poff;
  uint4* const ar_p1 = a.ar[p1] + ar_poff + (rk * NC_T + i) * 32;
  uint4* const ar_p2 = a.ar[p2] + ar_poff + (rk * NC_T + i) * 32;
  uint4* const ar_p3 = a.ar[p3] + ar_poff + (rk * NC_T + i) * 32;
  uint4* const ar_rk_p1 = ar_rk_base + (p1 * NC_T + i) * 32;
  uint4* const ar_rk_p2 = ar_rk_base + (p2 * NC_T + i) * 32;
  uint4* const ar_rk_p3 = ar_rk_base + (p3 * NC_T + i) * 32;

  const size_t lora_poff = static_cast<size_t>(page4) * LORA_PAGE_U4;
  uint4* const lora_rk = a.lora[rk] + lora_poff;
  uint4* const lora_p1 = a.lora[p1] + lora_poff;
  uint4* const lora_p2 = a.lora[p2] + lora_poff;
  uint4* const lora_p3 = a.lora[p3] + lora_poff;

  __shared__ __align__(16) half xs[8][128 + 8];
  __shared__ __align__(16) uint16_t s_ar[8][32];
  __shared__ __align__(16) uint16_t s_peer[3][8][32];
  __shared__ union {
    float o_part[8][256];
    struct {
      __align__(16) half ls[8][LORA_T + 8];
      float red[2][8][132];
    } st5;
  } sh;
  __shared__ float rr[8][4];
  __shared__ __align__(16) half s_oscale[8][32];
  __shared__ __align__(16) uint16_t s_lora_h[8];
  __shared__ __align__(16) uint16_t s_inj_h[8];

  float v = 0.f;

  // ---- Stage 0 & 1a: Optional fused out_proj + 16B coalesced 2B-sentinel push
  if constexpr (QPN8_MODE == 1 || QPN8_MODE == 2) {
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
    uint16_t loc_bits = 0u;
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
      loc_bits = escape_sentinel_u16_1hop(__half_as_ushort(loc_h));
    }
    s_ar[row][lane] = loc_bits;
    __syncthreads();
    if (warp < 3 && lane < n_ar4) {
      uint4* const dst = (warp == 0) ? ar_p1 : ((warp == 1) ? ar_p2 : ar_p3);
      st_vol4(dst + lane, reinterpret_cast<const uint4*>(&s_ar[0][0])[lane]);
    }
  } else if constexpr (QPN8_MODE == 0) {
    uint16_t loc_bits = 0u;
    if (act) {
      half loc_h = a.p0[row * HD_T + col];
      if (a.p1) {
        loc_h = __float2half_rn(fminf(
            fmaxf(__half2float(loc_h) + __half2float(a.p1[row * HD_T + col]),
                  -65504.f),
            65504.f));
      }
      v = __half2float(loc_h);
      loc_bits = escape_sentinel_u16_1hop(__half_as_ushort(loc_h));
    }
    s_ar[row][lane] = loc_bits;
    __syncthreads();
    if (warp < 3 && lane < n_ar4) {
      uint4* const dst = (warp == 0) ? ar_p1 : ((warp == 1) ? ar_p2 : ar_p3);
      st_vol4(dst + lane, reinterpret_cast<const uint4*>(&s_ar[0][0])[lane]);
    }
  } else {
    if (act) {
      v = __half2float(a.p0[row * HD_T + col]);
    }
  }

  // ---- Stage 1b: Overlap combine operands + sharded INT8 wd (0.52 MB) +
  // clear lora_rk[(tag+2)&3] (by CTA 0) while ar flies over NVLink!
  if (i == 0) {
    uint4* const lora_clr =
        a.lora[rk] + static_cast<size_t>(clr_page4) * LORA_PAGE_U4;
    const uint4 sent =
        make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu);
    st_vol4(lora_clr + t, sent);
    if (t < 8) st_vol4(lora_clr + 256 + t, sent);
  }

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

  // Preload sharded INT8 wd (only 4 uint4s + 2 scales per active warp!)
  uint4 ureg[8];
  half wd_sc0 = __float2half_rn(0.f), wd_sc1 = __float2half_rn(0.f);
  if (warp < wd_warps) {
    const uint4* const wp =
        a.wd_q8 + static_cast<size_t>(i * wd_warps + warp) * 4 * 32 + lane;
#pragma unroll
    for (int s = 0; s < 4; ++s) ureg[s] = ldgv(wp + s * 32);
    const half* const sp =
        a.wd_sc + static_cast<size_t>(i * wd_warps + warp) * 2 * 32 + lane;
    wd_sc0 = __ldg(sp);
    wd_sc1 = __ldg(sp + 32);
  }

  // ---- Stage 1c: 3-warp parallel 16B-coalesced ar poll + immediate clear
  if (warp < 3 && lane < n_ar4) {
    uint4* const src =
        (warp == 0) ? ar_rk_p1 : ((warp == 1) ? ar_rk_p2 : ar_rk_p3);
    uint4 pv;
    const long long start = clock64();
    unsigned iter = 0u;
    do {
      asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(pv.x), "=r"(pv.y), "=r"(pv.z), "=r"(pv.w)
                   : "l"(src + lane));
      if (((++iter & 0xffffu) == 0u) && (clock64() - start > 4000000000LL))
        __trap();
    } while (has_sentinel_u4_1hop(pv));
    st_vol4(src + lane,
            make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu));
    reinterpret_cast<uint4*>(&s_peer[warp][0][0])[lane] = pv;
  }
  __syncthreads();

  if (act) {
    const float x1 = __half2float(__ushort_as_half(s_peer[0][row][lane]));
    const float x2 = __half2float(__ushort_as_half(s_peer[1][row][lane]));
    const float x3 = __half2float(__ushort_as_half(s_peer[2][row][lane]));
    const float near = (rk & 1) ? x1 + v : v + x1;
    const float far = (rk & 1) ? x3 + x2 : x2 + x3;
    v = (rk & 2) ? far + near : near + far;
  }

  // ---- Stage 2: Combine + sq4 + xs; keep o[4] & nwv[4] in registers!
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
        sums[b] += __shfl_xor_sync(0xffffffffu, sums[b], s);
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

  // Warm CTA 0's replicated INT8 wu (32 KB) into L2 while wd MMA runs so CTA 0
  // can poll lora first and still load wu in ~0.1 us from L2!
  if (i == 0) {
    const char* const p = reinterpret_cast<const char*>(
        a.wu_q8 + static_cast<size_t>(warp) * 8 * 32);
    pf_l2(p + lane * 128);
  }

  // ---- Stage 3: Sharded INT8 wd MMA -> coalesced dpart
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
      half2 bw[8];
      int8x8_to_half2x4_hcx(make_uint2(ureg[s].x, ureg[s].y), bw + 0);
      int8x8_to_half2x4_hcx(make_uint2(ureg[s].z, ureg[s].w), bw + 4);
      const unsigned* const B = reinterpret_cast<const unsigned*>(bw);
      float (&acc)[8] = (s < 2) ? acc0 : acc1;
      mma(acc, x0.x, x0.y, B[0], B[1]);
      mma(acc, x0.z, x0.w, B[2], B[3]);
      mma(acc, x1.x, x1.y, B[4], B[5]);
      mma(acc, x1.z, x1.w, B[6], B[7]);
    }
    const float s0f = __half2float(wd_sc0);
    const float s1f = __half2float(wd_sc1);
    const float s0_0 = __shfl_sync(0xffffffffu, s0f, c0);
    const float s0_1 = __shfl_sync(0xffffffffu, s0f, c0 + 1);
    const float s0_2 = __shfl_sync(0xffffffffu, s0f, c0 + 4);
    const float s0_3 = __shfl_sync(0xffffffffu, s0f, c0 + 5);
    const float s1_0 = __shfl_sync(0xffffffffu, s1f, c0);
    const float s1_1 = __shfl_sync(0xffffffffu, s1f, c0 + 1);
    const float s1_2 = __shfl_sync(0xffffffffu, s1f, c0 + 4);
    const float s1_3 = __shfl_sync(0xffffffffu, s1f, c0 + 5);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int rw = (e & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int n = tile * 32 + quad * 8 +
                    ((e & 1) | (((lane >> 1) & 1) << 1) | ((e >> 2) << 2));
      if (rw < M && n < max_n) {
        const float sc0e =
            (e & 4) ? ((e & 1) ? s0_3 : s0_2) : ((e & 1) ? s0_1 : s0_0);
        const float sc1e =
            (e & 4) ? ((e & 1) ? s1_3 : s1_2) : ((e & 1) ? s1_1 : s1_0);
        const float v0 = acc0[e] * sc0e * rr[rw][2 * kh];
        const float v1 = acc1[e] * sc1e * rr[rw][2 * kh + 1];
        if constexpr (HALF4_DPART) {
          const half2 h2 =
              __floats2half2_rn(fminf(fmaxf(v0, -65504.f), 65504.f),
                                fminf(fmaxf(v1, -65504.f), 65504.f));
          reinterpret_cast<uint32_t*>(
              a.dpart)[((rw * 68 + n) * NC_T + i) * 2 + kh] =
              *reinterpret_cast<const uint32_t*>(&h2);
        } else {
          *reinterpret_cast<float2*>(a.dpart + ((rw * 68 + n) * NC_T + i) * 4 +
                                     2 * kh) = make_float2(v0, v1);
        }
      }
    }
  }

  // ---- Grid Barrier #1: sq4 & dpart ready in L2
  grid_bar_epoch(a.bar + 2, base + NC_T);

  // ---- Stage 4: Exact 1:1 512-warp reduction + rrms + 16B 2B-sentinel lora
  // push
  const int rw4 = i >> 3;
  const int blk8 = i & 7;
  const int n4 = blk8 * 8 + warp;
  const bool has4 = rw4 < M;

  float4 pre0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 pre1 = make_float4(0.f, 0.f, 0.f, 0.f);
  auto load_dp4 = [&](int row_i, int col_i, int cta_i) -> float4 {
    if constexpr (HALF4_DPART) {
      const uint2 u = ldcg2(reinterpret_cast<const uint2*>(a.dpart) +
                            (row_i * 68 + col_i) * NC_T + cta_i);
      const half2 h0 = *reinterpret_cast<const half2*>(&u.x);
      const half2 h1 = *reinterpret_cast<const half2*>(&u.y);
      return make_float4(__low2float(h0), __high2float(h0), __low2float(h1),
                         __high2float(h1));
    } else {
      return ldcg4(reinterpret_cast<const float4*>(a.dpart) +
                   (row_i * 68 + col_i) * NC_T + cta_i);
    }
  };
  if (has4) {
    pre0 = load_dp4(rw4, n4, lane);
    pre1 = load_dp4(rw4, n4, 32 + lane);
  }

  float rrms_reg[4] = {0.f, 0.f, 0.f, 0.f};
  if (act) {
    const float4 q0 = __ldcg(sq4 + row * NC_T + lane);
    const float4 q1 = __ldcg(sq4 + row * NC_T + 32 + lane);
    float sums[4] = {q0.x + q1.x, q0.y + q1.y, q0.z + q1.z, q0.w + q1.w};
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
#pragma unroll
      for (int b = 0; b < 4; ++b)
        sums[b] += __shfl_xor_sync(0xffffffffu, sums[b], s);
    }
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const float rrms = rsqrtf(sums[b] * (1.f / 2048.f) + a.eps);
      rrms_reg[b] = rrms;
      if (lane == 0) rr[row][b] = rrms;
    }
  }
  __syncthreads();

  if (has4) {
    float pb[4] = {pre0.x + pre1.x, pre0.y + pre1.y, pre0.z + pre1.z,
                   pre0.w + pre1.w};
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
#pragma unroll
      for (int b = 0; b < 4; ++b)
        pb[b] += __shfl_xor_sync(0xffffffffu, pb[b], s);
    }
    float q = 0.f;
#pragma unroll
    for (int b = 0; b < 4; ++b) q = fmaf(rr[rw4][b], pb[b], q);
    const float xx = q * 0.25f;
    const half hv = __float2half_rn(xx * sigm(xx));
    if (lane == 0) {
      s_lora_h[warp] = escape_sentinel_u16_1hop(__half_as_ushort(hv));
    }
    if (rk == 3 && blk8 == 0 && warp < 4) {
      const float4 ip0 = load_dp4(rw4, 64 + warp, lane);
      const float4 ip1 = load_dp4(rw4, 64 + warp, 32 + lane);
      float ipb[4] = {ip0.x + ip1.x, ip0.y + ip1.y, ip0.z + ip1.z,
                      ip0.w + ip1.w};
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) {
#pragma unroll
        for (int b = 0; b < 4; ++b)
          ipb[b] += __shfl_xor_sync(0xffffffffu, ipb[b], s);
      }
      float iq = 0.f;
#pragma unroll
      for (int b = 0; b < 4; ++b) iq = fmaf(rr[rw4][b], ipb[b], iq);
      const half ihv = __float2half_rn(iq);
      if (lane == 0) {
        s_inj_h[warp] = escape_sentinel_u16_1hop(__half_as_ushort(ihv));
        s_inj_h[warp + 4] = 0u;
      }
    }
  }
  __syncthreads();

  // Push 1 single uint4 (16B = 8 halves) to all 3 peers + own lora_rk!
  if (has4) {
    const int l_u4_off = rw4 * LW_U4 + rk * 8 + blk8;
    if (t < 4) {
      const uint4 pv = *reinterpret_cast<const uint4*>(&s_lora_h[0]);
      uint4* const dst =
          (t == 0) ? lora_p1
                   : ((t == 1) ? lora_p2 : ((t == 2) ? lora_p3 : lora_rk));
      st_vol4(dst + l_u4_off, pv);
    } else if (rk == 3 && blk8 == 0 && t < 8) {
      const uint4 iv = *reinterpret_cast<const uint4*>(&s_inj_h[0]);
      uint4* const dst =
          (t == 4) ? lora_p1
                   : ((t == 5) ? lora_p2 : ((t == 6) ? lora_p3 : lora_rk));
      st_vol4(dst + rw4 * LW_U4 + 32, iv);
    }
  }

  // ---- Stage 5a: Hide 2.00 MiB replicated INT8 wu preload behind 3.4 us lora
  // NVLink flight! CTAs 1..63 preload wu BEFORE waiting on bar[4]; CTA 0 polls
  // lora + releases bar[4] FIRST, then reads its L2-warm wu!
  const uint4* const up =
      a.wu_q8 + static_cast<size_t>(i * 8 + warp) * 8 * 32 + lane;
  const half* const usp =
      a.wu_sc + static_cast<size_t>(i * 8 + warp) * 2 * 32 + lane;
  half wu_sc0 = __float2half_rn(0.f), wu_sc1 = __float2half_rn(0.f);

  if (i > 0) {
#pragma unroll
    for (int s = 0; s < 8; ++s) ureg[s] = ldgv(up + s * 32);
    wu_sc0 = __ldg(usp);
    wu_sc1 = __ldg(usp + 32);

    if (t == 0) {
      unsigned v_bar;
      const long long start = clock64();
      unsigned iter = 0u;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                     : "=r"(v_bar)
                     : "l"(a.bar + 4)
                     : "memory");
        if (((++iter & 0xffffu) == 0u) && (clock64() - start > 4000000000LL))
          __trap();
      } while (v_bar != tag);
    }
    __syncthreads();
    const int rw_ls = t >> 5;
    const int c8 = t & 31;
    uint4 lv = make_uint4(0u, 0u, 0u, 0u);
    if (rw_ls < M) {
      lv = __ldcg(lora_rk + rw_ls * LW_U4 + c8);
    }
    *reinterpret_cast<uint4*>(&sh.st5.ls[rw_ls][c8 * 8]) = lv;
    __syncthreads();
  } else {
    const int rw_ls = t >> 5;
    const int c8 = t & 31;
    uint4 lv = make_uint4(0u, 0u, 0u, 0u);
    if (rw_ls < M) {
      const uint4* const lp = lora_rk + rw_ls * LW_U4 + c8;
      const long long start = clock64();
      unsigned iter = 0u;
      do {
        asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(lv.x), "=r"(lv.y), "=r"(lv.z), "=r"(lv.w)
                     : "l"(lp));
        if (((++iter & 0xffffu) == 0u) && (clock64() - start > 4000000000LL))
          __trap();
      } while (has_sentinel_u4_1hop(lv));
    }
    *reinterpret_cast<uint4*>(&sh.st5.ls[rw_ls][c8 * 8]) = lv;
    if (t < M) {
      const uint4* const ip = lora_rk + t * LW_U4 + 32;
      uint4 iv;
      const long long start = clock64();
      unsigned iter = 0u;
      do {
        asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(iv.x), "=r"(iv.y), "=r"(iv.z), "=r"(iv.w)
                     : "l"(ip));
        if (((++iter & 0xffffu) == 0u) && (clock64() - start > 4000000000LL))
          __trap();
      } while (has_sentinel_u4_1hop(iv));
      *reinterpret_cast<uint2*>(a.inj_out + t * 4) = make_uint2(iv.x, iv.y);
    }
    __syncthreads();
    if (t == 0) {
      asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(a.bar + 4),
                   "r"(tag)
                   : "memory");
    }
#pragma unroll
    for (int s = 0; s < 8; ++s) ureg[s] = ldgv(up + s * 32);
    wu_sc0 = __ldg(usp);
    wu_sc1 = __ldg(usp + 32);
  }

  // ---- Stage 5b: Replicated INT8 wu MMA across ALL 8 warps (b = warp>>1,
  // kh = warp&1)! Computes ALL 4 streams x 32 cols locally!
  {
    const int b = warp >> 1;
    const int kh = warp & 1;
    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int k = (kh * 8 + s) * 16;
      const uint4 x0 = *reinterpret_cast<const uint4*>(&sh.st5.ls[r8][k]);
      const uint4 x1 = *reinterpret_cast<const uint4*>(&sh.st5.ls[r8][k + 8]);
      half2 bw[8];
      int8x8_to_half2x4_hcx(make_uint2(ureg[s].x, ureg[s].y), bw + 0);
      int8x8_to_half2x4_hcx(make_uint2(ureg[s].z, ureg[s].w), bw + 4);
      const unsigned* const B = reinterpret_cast<const unsigned*>(bw);
      float (&acc)[8] = (s < 4) ? acc0 : acc1;
      mma(acc, x0.x, x0.y, B[0], B[1]);
      mma(acc, x0.z, x0.w, B[2], B[3]);
      mma(acc, x1.x, x1.y, B[4], B[5]);
      mma(acc, x1.z, x1.w, B[6], B[7]);
    }
    const float s0f = __half2float(wu_sc0);
    const float s1f = __half2float(wu_sc1);
    const float s0_0 = __shfl_sync(0xffffffffu, s0f, c0);
    const float s0_1 = __shfl_sync(0xffffffffu, s0f, c0 + 1);
    const float s0_2 = __shfl_sync(0xffffffffu, s0f, c0 + 4);
    const float s0_3 = __shfl_sync(0xffffffffu, s0f, c0 + 5);
    const float s1_0 = __shfl_sync(0xffffffffu, s1f, c0);
    const float s1_1 = __shfl_sync(0xffffffffu, s1f, c0 + 1);
    const float s1_2 = __shfl_sync(0xffffffffu, s1f, c0 + 4);
    const float s1_3 = __shfl_sync(0xffffffffu, s1f, c0 + 5);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int rw = (e & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int col32 =
          quad * 8 + ((e & 1) | (((lane >> 1) & 1) << 1) | ((e >> 2) << 2));
      if (rw < M) {
        const float sc0e =
            (e & 4) ? ((e & 1) ? s0_3 : s0_2) : ((e & 1) ? s0_1 : s0_0);
        const float sc1e =
            (e & 4) ? ((e & 1) ? s1_3 : s1_2) : ((e & 1) ? s1_1 : s1_0);
        sh.st5.red[kh][rw][b * 32 + col32] =
            fmaf(acc1[e], sc1e, acc0[e] * sc0e);
      }
    }
  }
  __syncthreads();

  // ---- Stage 5c: Direct coalesced gate-mix -> blk_out (ZERO hb Hop 3!)
  if (act) {
    float mixed = 0.f;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const float u_val =
          sh.st5.red[0][row][b * 32 + lane] + sh.st5.red[1][row][b * 32 + lane];
      const float sg = sigm(__half2float(__float2half_rn(u_val)));
      float y = o[b] * rrms_reg[b];
      y += y * __half2float(nwv[b]);
      const float xv = __half2float(__float2half_rn(y));
      mixed = fmaf(sg, xv, mixed);
    }
    a.blk_out[row * HD_T + col] = __float2half_rn(mixed * 0.25f);
  }

  if (i == 0 && t == 0) {
    a.bar[3] = base + NC_T;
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

void sm70_hcx_init_sentinel_ar(int64_t ar_ptr, int64_t num_bytes) {
  TORCH_CHECK(ar_ptr != 0 && num_bytes > 0,
              "Invalid AR buffer for sentinel init");
  C10_CUDA_CHECK(cudaMemset(reinterpret_cast<void*>(ar_ptr), 0x7f,
                            static_cast<size_t>(num_bytes)));
}

void sm70_hcx_h2048_1hop_out(
    torch::Tensor p0, std::optional<torch::Tensor> p1, torch::Tensor res,
    torch::Tensor inj, torch::Tensor nw, double eps, torch::Tensor wd_q8,
    torch::Tensor wd_sc, torch::Tensor wu_q8, torch::Tensor wu_sc,
    torch::Tensor res_out, torch::Tensor blk_out, torch::Tensor inj_out,
    torch::Tensor sq, torch::Tensor dpart, torch::Tensor bar, torch::Tensor seq,
    std::vector<int64_t> ar, std::vector<int64_t> lora, std::vector<int64_t> hb,
    int64_t rank, std::optional<torch::Tensor> ox,
    std::optional<torch::Tensor> ocodes, std::optional<torch::Tensor> oscale,
    int64_t ofmt, bool ar_prepushed) {
  const c10::cuda::CUDAGuard guard(p0.device());
  hcx::Args1Hop a{};
  a.p0 = reinterpret_cast<const half*>(p0.data_ptr());
  a.p1 = p1 ? reinterpret_cast<const half*>(p1->data_ptr()) : nullptr;
  a.res = reinterpret_cast<const half*>(res.data_ptr());
  a.inj = reinterpret_cast<const half*>(inj.data_ptr());
  a.nw = reinterpret_cast<const half*>(nw.data_ptr());
  TORCH_CHECK(p0.size(1) == 2048, "HCX v2 requires H=2048");
  a.nw_full = nw.numel() == 8192;
  a.eps = static_cast<float>(eps);
  a.wd_q8 = reinterpret_cast<const uint4*>(wd_q8.data_ptr());
  a.wd_sc = reinterpret_cast<const half*>(wd_sc.data_ptr());
  a.wu_q8 = reinterpret_cast<const uint4*>(wu_q8.data_ptr());
  a.wu_sc = reinterpret_cast<const half*>(wu_sc.data_ptr());
  a.res_out = reinterpret_cast<half*>(res_out.data_ptr());
  a.blk_out = reinterpret_cast<half*>(blk_out.data_ptr());
  a.inj_out = reinterpret_cast<half*>(inj_out.data_ptr());
  a.sq = sq.data_ptr<float>();
  a.dpart = dpart.data_ptr<float>();
  a.bar = reinterpret_cast<unsigned*>(bar.data_ptr<int>());
  a.seq = reinterpret_cast<unsigned*>(seq.data_ptr<int>());
  TORCH_CHECK(ar.size() == 4 && lora.size() == 4 && hb.size() == 4,
              "HCX v2 requires 4 peer pointers");
  for (int q = 0; q < 4; ++q) {
    a.ar[q] = reinterpret_cast<uint4*>(ar[q]);
    a.lora[q] = reinterpret_cast<uint4*>(lora[q]);
    a.hb[q] = reinterpret_cast<uint4*>(hb[q]);
  }
  a.rank = static_cast<int>(rank);
  a.M = static_cast<int>(p0.size(0));
  TORCH_CHECK(a.M >= 1 && a.M <= 64, "HCX v2 requires M 1..64");
  TORCH_CHECK(bar.numel() >= 4, "HCX v2 requires >=4 bar words");
  const bool fp16_weights = (wd_q8.scalar_type() == at::kHalf);
  const bool replicated_wu = (!fp16_weights && wu_q8.numel() == 2097152);
  if (a.M > 8) {
    TORCH_CHECK(!replicated_wu && sq.numel() >= a.M * 64 * 4 &&
                    dpart.numel() >= 266240 && seq.numel() >= 2,
                "HCX v2 M>8 requires m64 scratch/seq buffers and sharded wu");
    auto st = at::cuda::getCurrentCUDAStream();
#define LAUNCH_HCX_MBATCH_T(MTILE, MODE)                                 \
  do {                                                                   \
    if (fp16_weights) {                                                  \
      hcx::hcx_kernel_h2048_m_batch_1hop_w16<MTILE, MODE, true,          \
                                             ((MTILE) > 16)>             \
          <<<64, 512, 0, st>>>(a);                                       \
    } else {                                                             \
      hcx::hcx_kernel_h2048_m_batch_1hop_w16<MTILE, MODE, false>         \
          <<<64, 512, 0, st>>>(a);                                       \
    }                                                                    \
  } while (0)
#define LAUNCH_HCX_MBATCH(MODE)      \
  do {                               \
    if (a.M <= 16)                   \
      LAUNCH_HCX_MBATCH_T(16, MODE); \
    else if (a.M <= 32)              \
      LAUNCH_HCX_MBATCH_T(32, MODE); \
    else                             \
      LAUNCH_HCX_MBATCH_T(64, MODE); \
  } while (0)
    if (ox) {
      a.ox = reinterpret_cast<const half*>(ox->data_ptr());
      a.oldx = static_cast<int>(ox->stride(0));
      TORCH_CHECK(ox->size(1) == 1024 && ox->size(0) == a.M);
      a.oseg.codes = reinterpret_cast<const uint4*>(ocodes->data_ptr());
      a.oseg.high = nullptr;
      a.oseg.scale = reinterpret_cast<const uint4*>(oscale->data_ptr());
      a.oseg.n = 2048;
      a.oseg.fmt = static_cast<int>(ofmt);
      if (ofmt == 100) {
        LAUNCH_HCX_MBATCH(1);
      } else {
        TORCH_CHECK(ofmt == 101, "HCX v2 fused oproj requires ofmt 100|101");
        LAUNCH_HCX_MBATCH(2);
      }
    } else if (ar_prepushed) {
      LAUNCH_HCX_MBATCH(3);
    } else {
      LAUNCH_HCX_MBATCH(0);
    }
#undef LAUNCH_HCX_MBATCH
#undef LAUNCH_HCX_MBATCH_T
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  constexpr bool half4_dpart_2hop = true;
  constexpr bool half4_dpart_1hop = true;
  constexpr bool hcx_w16_en = true;
  constexpr bool hcx_prof_en = false;
  a.prof = nullptr;
  if (hcx_prof_en) {
    static std::mutex prof_mu;
    static uint64_t* d_prof_arr[8] = {};
    const int ridx = static_cast<int>(rank) & 7;
    if (d_prof_arr[ridx] == nullptr) {
      std::lock_guard<std::mutex> lk(prof_mu);
      if (d_prof_arr[ridx] == nullptr) {
        uint64_t* hp = nullptr;
        uint64_t* dp = nullptr;
        C10_CUDA_CHECK(cudaHostAlloc(&hp, 512u * 10u * sizeof(uint64_t),
                                     cudaHostAllocMapped));
        std::memset(hp, 0, 512u * 10u * sizeof(uint64_t));
        C10_CUDA_CHECK(cudaHostGetDevicePointer(&dp, hp, 0));
        d_prof_arr[ridx] = dp;
        std::thread([hp, ridx]() {
          char path[64];
          std::snprintf(path, sizeof(path), "/tmp/hcx_prof_r%d.txt", ridx);
          uint64_t last_max_tag = 0;
          while (true) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1000));
            uint64_t max_tag = 0;
            for (int s = 0; s < 512; ++s) {
              uint64_t tg = hp[s * 10 + 1];
              if (tg > max_tag) max_tag = tg;
            }
            if (max_tag == 0 || max_tag == last_max_tag) continue;
            last_max_tag = max_tag;
            FILE* f = std::fopen(path, "w");
            if (!f) continue;
            std::fprintf(f, "rank=%d max_tag=%llu\n", ridx,
                         static_cast<unsigned long long>(max_tag));
            for (int m = 0; m <= 3; ++m) {
              std::vector<double> st[8];
              for (int s = 0; s < 512; ++s) {
                const uint64_t* r = hp + s * 10;
                if (r[1] == 0 || static_cast<int>(r[0]) != m) continue;
                if (r[9] <= r[2] || (r[9] - r[2]) > 50000000ULL) continue;
                for (int k = 0; k < 7; ++k)
                  st[k].push_back(static_cast<double>(r[3 + k] - r[2 + k]) *
                                  1e-3);
                st[7].push_back(static_cast<double>(r[9] - r[2]) * 1e-3);
              }
              if (st[7].empty()) continue;
              const char* names[8] = {"s0_oproj",  "s1_ar",    "s23_wd",
                                      "s4_lora_p", "s5a_lpol", "s5b_wu",
                                      "s5c_hb",    "TOTAL"};
              std::fprintf(f, "mode=%d n=%zu\n", m, st[7].size());
              for (int k = 0; k < 8; ++k) {
                auto& v = st[k];
                std::sort(v.begin(), v.end());
                double sum = 0.0;
                for (double x : v) sum += x;
                double avg = sum / v.size();
                double med = v[v.size() / 2];
                double p10 = v[v.size() / 10];
                double p90 = v[(v.size() * 9) / 10];
                std::fprintf(
                    f, "  %-9s avg=%6.2f med=%6.2f p10=%6.2f p90=%6.2f us\n",
                    names[k], avg, med, p10, p90);
              }
            }
            std::fclose(f);
          }
        }).detach();
      }
    }
    a.prof = d_prof_arr[ridx];
  }
  auto st = at::cuda::getCurrentCUDAStream();
#define LAUNCH_HCX_2HOP(MODE)                                            \
  do {                                                                   \
    if (half4_dpart_2hop)                                                \
      hcx::hcx_kernel_h2048_m8_2hop<MODE, true><<<64, 256, 0, st>>>(a);  \
    else                                                                 \
      hcx::hcx_kernel_h2048_m8_2hop<MODE, false><<<64, 256, 0, st>>>(a); \
  } while (0)
#define LAUNCH_HCX_1HOP(MODE)                                 \
  do {                                                        \
    if (fp16_weights) {                                       \
      if (hcx_prof_en)                                        \
        hcx::hcx_kernel_h2048_m8_1hop_w16<MODE, true, true>   \
            <<<64, 512, 0, st>>>(a);                          \
      else                                                    \
        hcx::hcx_kernel_h2048_m8_1hop_w16<MODE, false, true>  \
            <<<64, 512, 0, st>>>(a);                          \
    } else if (hcx_w16_en) {                                  \
      if (hcx_prof_en)                                        \
        hcx::hcx_kernel_h2048_m8_1hop_w16<MODE, true, false>  \
            <<<64, 512, 0, st>>>(a);                          \
      else                                                    \
        hcx::hcx_kernel_h2048_m8_1hop_w16<MODE, false, false> \
            <<<64, 512, 0, st>>>(a);                          \
    } else if (hcx_prof_en) {                                 \
      if (half4_dpart_1hop)                                   \
        hcx::hcx_kernel_h2048_m8_1hop<MODE, true, true>       \
            <<<64, 256, 0, st>>>(a);                          \
      else                                                    \
        hcx::hcx_kernel_h2048_m8_1hop<MODE, false, true>      \
            <<<64, 256, 0, st>>>(a);                          \
    } else {                                                  \
      if (half4_dpart_1hop)                                   \
        hcx::hcx_kernel_h2048_m8_1hop<MODE, true, false>      \
            <<<64, 256, 0, st>>>(a);                          \
      else                                                    \
        hcx::hcx_kernel_h2048_m8_1hop<MODE, false, false>     \
            <<<64, 256, 0, st>>>(a);                          \
    }                                                         \
  } while (0)

  if (ox) {
    a.ox = reinterpret_cast<const half*>(ox->data_ptr());
    a.oldx = static_cast<int>(ox->stride(0));
    TORCH_CHECK(ox->size(1) == 1024 && ox->size(0) == a.M);
    a.oseg.codes = reinterpret_cast<const uint4*>(ocodes->data_ptr());
    a.oseg.high = nullptr;
    a.oseg.scale = reinterpret_cast<const uint4*>(oscale->data_ptr());
    a.oseg.n = 2048;
    a.oseg.fmt = static_cast<int>(ofmt);
    if (ofmt == 100) {
      if (replicated_wu)
        LAUNCH_HCX_2HOP(1);
      else
        LAUNCH_HCX_1HOP(1);
    } else {
      TORCH_CHECK(ofmt == 101, "HCX v2 fused oproj requires ofmt 100|101");
      if (replicated_wu)
        LAUNCH_HCX_2HOP(2);
      else
        LAUNCH_HCX_1HOP(2);
    }
  } else if (ar_prepushed) {
    if (replicated_wu)
      LAUNCH_HCX_2HOP(3);
    else
      LAUNCH_HCX_1HOP(3);
  } else {
    if (replicated_wu)
      LAUNCH_HCX_2HOP(0);
    else
      LAUNCH_HCX_1HOP(0);
  }
#undef LAUNCH_HCX_1HOP
#undef LAUNCH_HCX_2HOP
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace hcx {

// 1-stage NVLink full-mesh TP4 column AllGather for compact FP16 activations
// (e.g. DFlash2 fc [M, 512] -> [M, 2048], 8 KB/rank). Single CTA of 256/512
// threads: zero cross-CTA barrier, double-buffered by seq parity, CUDA-graph
// replayable. Buffer layout per rank: [2 parity][4 src_ranks][32768 halves] +
// [2 parity][4 src_ranks] uint32 flags (total 524320 B <= 524800 B).
struct ColAgArgs {
  const half* src;
  half* out;
  unsigned char* buf[4];
  unsigned* seq;
  int rank, M, C;
};

constexpr size_t kColAgTaggedMaxHalves = 131072;  // up to M=64, C=2048
constexpr size_t kColAgSlotBytes =
    kColAgTaggedMaxHalves * 4 + 4096;  // 528384 B (512 KiB tagged + 4 KiB mr)
constexpr size_t kColAgMaxHalves = kColAgSlotBytes / sizeof(half);  // 264192
constexpr size_t kColAgFlagOff = 2 * 4 * kColAgSlotBytes;           // 4227072 B
// Per-GPU self-resetting grid counter for multi-CTA col_allgather (max 16 CTAs)
__device__ unsigned g_col_ag_bar = 0u;

__device__ __forceinline__ uint4 ldcg_u4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ unsigned char* col_ag_buf(const ColAgArgs& a,
                                                     int idx) {
  return (idx == 0)
             ? a.buf[0]
             : ((idx == 1) ? a.buf[1] : ((idx == 2) ? a.buf[2] : a.buf[3]));
}

// Multi-CTA (up to 16 CTAs x 64 threads = 8-16 SMs pushing NVLink in parallel!)
// Each CTA owns a disjoint slice of rows [r_beg, r_end) and its own 4-byte
// peer arrival flag at kColAgFlagOff + ((par * 4 + src_rank) * 16 + bid) * 4
// (2 * 4 * 16 * 4 = 512 B <= 524800 - 524288 = 512 B!).
__global__ void __launch_bounds__(64) col_allgather_tp4_kernel(ColAgArgs a) {
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const int ncta = gridDim.x;
  const unsigned tag = ldv(a.seq) + 1u;
  const unsigned par = tag & 1u;
  const int c_u4 = a.C >> 3;
  const size_t src_slot_off =
      (static_cast<size_t>(par) * 4 + a.rank) * kColAgSlotBytes;
  const int p0 = a.rank ^ 1, p1 = a.rank ^ 2, p2 = a.rank ^ 3;
  unsigned char* self_buf = col_ag_buf(a, a.rank);
  unsigned char* b_p0 = col_ag_buf(a, p0);
  unsigned char* b_p1 = col_ag_buf(a, p1);
  unsigned char* b_p2 = col_ag_buf(a, p2);
  const uint4* src4 = reinterpret_cast<const uint4*>(a.src);
  uint4* dst_p0 = reinterpret_cast<uint4*>(b_p0 + src_slot_off);
  uint4* dst_p1 = reinterpret_cast<uint4*>(b_p1 + src_slot_off);
  uint4* dst_p2 = reinterpret_cast<uint4*>(b_p2 + src_slot_off);
  uint4* out4 = reinterpret_cast<uint4*>(a.out);
  const int out_stride_u4 = 4 * c_u4;

  // 1. Push own rows to 3 remote peers + copy into local out[:, rank*C:]
  for (int row = bid; row < a.M; row += ncta) {
    const int src_row = row * c_u4;
    const int out_row = row * out_stride_u4 + a.rank * c_u4;
    for (int col = tid; col < c_u4; col += 64) {
      const uint4 v = __ldg(src4 + src_row + col);
      dst_p0[src_row + col] = v;
      dst_p1[src_row + col] = v;
      dst_p2[src_row + col] = v;
      out4[out_row + col] = v;
    }
  }
  __threadfence_system();
  __syncthreads();

  // 2. Signal 3 remote peers and poll 3 local arrival flags for this CTA slice
  if (tid < 3) {
    const int peer = (tid == 0) ? p0 : ((tid == 1) ? p1 : p2);
    unsigned char* pbuf = (tid == 0) ? b_p0 : ((tid == 1) ? b_p1 : b_p2);
    unsigned* rem_flag = reinterpret_cast<unsigned*>(pbuf + kColAgFlagOff) +
                         ((par * 4 + a.rank) * 16 + bid);
    st1(rem_flag, tag);
    const unsigned* loc_flag =
        reinterpret_cast<const unsigned*>(self_buf + kColAgFlagOff) +
        ((par * 4 + peer) * 16 + bid);
    const long long t0 = clock64();
    while (ldv(loc_flag) != tag) {
      if (clock64() - t0 > 4000000000LL) __trap();
    }
  }
  __syncthreads();

  // 3. Copy 3 remote peers' rows into local out (L1-bypass L2 loads)
  const uint4* in_p0 = reinterpret_cast<const uint4*>(
      self_buf + (static_cast<size_t>(par) * 4 + p0) * kColAgSlotBytes);
  const uint4* in_p1 = reinterpret_cast<const uint4*>(
      self_buf + (static_cast<size_t>(par) * 4 + p1) * kColAgSlotBytes);
  const uint4* in_p2 = reinterpret_cast<const uint4*>(
      self_buf + (static_cast<size_t>(par) * 4 + p2) * kColAgSlotBytes);
  for (int row = bid; row < a.M; row += ncta) {
    const int src_row = row * c_u4;
    const int base = row * out_stride_u4;
    for (int col = tid; col < c_u4; col += 64) {
      out4[base + p0 * c_u4 + col] = ldcg_u4(in_p0 + src_row + col);
      out4[base + p1 * c_u4 + col] = ldcg_u4(in_p1 + src_row + col);
      out4[base + p2 * c_u4 + col] = ldcg_u4(in_p2 + src_row + col);
    }
  }
  __syncthreads();
  if (tid == 0) {
    if (ncta == 1) {
      st1(a.seq, tag);
    } else {
      const unsigned prev = atomicAdd(&g_col_ag_bar, 1u);
      if (prev == static_cast<unsigned>(ncta - 1)) {
        g_col_ag_bar = 0u;
        st1(a.seq, tag);
      }
    }
  }
}

// Zero-fence 16B tagged-packet volatile push AllGather for compact FP16
// activations (M * C <= 15360 halves => <= 61440 B/rank, leaving the top
// 4096 B of each 64 KiB slot untouched for dflash2_tp4_merge_and_reject).
// Packs 4 halves + {tag, tag ^ 0x5A5AA5A5u} per 16B uint4 packet:
//   - Zero __threadfence_system(), zero remote flag round-trip, zero L2 re-read
//   - 100% bit-exact (no sentinel escaping!) and immune to stale buffer data
template <int THREADS>
__global__ void __launch_bounds__(THREADS, 4)
    col_allgather_tp4_tagged_kernel(ColAgArgs a) {
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const int ncta = gridDim.x;
  const unsigned tag = ldv(a.seq) + 1u;
  const unsigned par = tag & 1u;
  const unsigned magic = tag ^ 0x5A5AA5A5u;
  const int c_u2 = a.C >> 2;  // 4 halves per uint2
  const int p0 = a.rank ^ 1, p1 = a.rank ^ 2, p2 = a.rank ^ 3;
  const size_t own_off =
      (static_cast<size_t>(par) * 4 + a.rank) * kColAgSlotBytes;
  unsigned char* const self_buf = col_ag_buf(a, a.rank);
  uint4* const dst_p0 = reinterpret_cast<uint4*>(col_ag_buf(a, p0) + own_off);
  uint4* const dst_p1 = reinterpret_cast<uint4*>(col_ag_buf(a, p1) + own_off);
  uint4* const dst_p2 = reinterpret_cast<uint4*>(col_ag_buf(a, p2) + own_off);
  const uint4* const in_p0 = reinterpret_cast<const uint4*>(
      self_buf + (static_cast<size_t>(par) * 4 + p0) * kColAgSlotBytes);
  const uint4* const in_p1 = reinterpret_cast<const uint4*>(
      self_buf + (static_cast<size_t>(par) * 4 + p1) * kColAgSlotBytes);
  const uint4* const in_p2 = reinterpret_cast<const uint4*>(
      self_buf + (static_cast<size_t>(par) * 4 + p2) * kColAgSlotBytes);
  const uint2* const src2 = reinterpret_cast<const uint2*>(a.src);
  uint2* const out2 = reinterpret_cast<uint2*>(a.out);
  const int out_stride_u2 = 4 * c_u2;

  const int chunks_per_row = (c_u2 + THREADS - 1) / THREADS;
  const int total_chunks = a.M * chunks_per_row;
  // Pass 1: push ALL packets owned by this CTA before polling any
  for (int ch = bid; ch < total_chunks; ch += ncta) {
    const int row = ch / chunks_per_row;
    const int col = (ch - row * chunks_per_row) * THREADS + tid;
    if (col < c_u2) {
      const int idx = row * c_u2 + col;
      const uint2 v = __ldg(src2 + idx);
      const uint4 pkt = make_uint4(v.x, v.y, tag, magic);
      asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
                   :
                   : "l"(dst_p0 + idx), "r"(pkt.x), "r"(pkt.y), "r"(pkt.z),
                     "r"(pkt.w)
                   : "memory");
      asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
                   :
                   : "l"(dst_p1 + idx), "r"(pkt.x), "r"(pkt.y), "r"(pkt.z),
                     "r"(pkt.w)
                   : "memory");
      asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
                   :
                   : "l"(dst_p2 + idx), "r"(pkt.x), "r"(pkt.y), "r"(pkt.z),
                     "r"(pkt.w)
                   : "memory");
      out2[row * out_stride_u2 + a.rank * c_u2 + col] = v;
    }
  }
  // Pass 2: poll 3 peers per packet and write out2 immediately from registers
  for (int ch = bid; ch < total_chunks; ch += ncta) {
    const int row = ch / chunks_per_row;
    const int col = (ch - row * chunks_per_row) * THREADS + tid;
    if (col < c_u2) {
      const int idx = row * c_u2 + col;
      const int base = row * out_stride_u2 + col;
      unsigned done = 0u;
      const long long start = clock64();
      unsigned iter = 0u;
      while (done != 7u) {
        if ((done & 1u) == 0u) {
          uint4 pk;
          asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(pk.x), "=r"(pk.y), "=r"(pk.z), "=r"(pk.w)
                       : "l"(in_p0 + idx)
                       : "memory");
          if (pk.z == tag && pk.w == magic) {
            out2[base + p0 * c_u2] = make_uint2(pk.x, pk.y);
            done |= 1u;
          }
        }
        if ((done & 2u) == 0u) {
          uint4 pk;
          asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(pk.x), "=r"(pk.y), "=r"(pk.z), "=r"(pk.w)
                       : "l"(in_p1 + idx)
                       : "memory");
          if (pk.z == tag && pk.w == magic) {
            out2[base + p1 * c_u2] = make_uint2(pk.x, pk.y);
            done |= 2u;
          }
        }
        if ((done & 4u) == 0u) {
          uint4 pk;
          asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(pk.x), "=r"(pk.y), "=r"(pk.z), "=r"(pk.w)
                       : "l"(in_p2 + idx)
                       : "memory");
          if (pk.z == tag && pk.w == magic) {
            out2[base + p2 * c_u2] = make_uint2(pk.x, pk.y);
            done |= 4u;
          }
        }
        if (((++iter & 0xffffu) == 0u) && (clock64() - start > 4000000000LL))
          __trap();
      }
    }
  }
  __syncthreads();
  if (tid == 0) {
    if (ncta == 1) {
      st1(a.seq, tag);
    } else {
      const unsigned prev = atomicAdd(&g_col_ag_bar, 1u);
      if (prev == static_cast<unsigned>(ncta - 1)) {
        g_col_ag_bar = 0u;
        st1(a.seq, tag);
      }
    }
  }
}

void sm70_hcx_col_allgather_out(torch::Tensor out, torch::Tensor src,
                                std::vector<int64_t> buffers, torch::Tensor seq,
                                int64_t rank) {
  const c10::cuda::CUDAGuard guard(src.device());
  TORCH_CHECK(
      src.is_cuda() && out.is_cuda() && src.scalar_type() == torch::kFloat16 &&
          out.scalar_type() == torch::kFloat16 && src.is_contiguous() &&
          out.is_contiguous() && src.dim() == 2 && out.dim() == 2 &&
          out.size(0) == src.size(0) && out.size(1) == src.size(1) * 4 &&
          buffers.size() == 4 && seq.numel() == 1,
      "sm70_hcx_col_allgather_out: invalid tensor/buffer contract");
  const int M = static_cast<int>(src.size(0));
  const int C = static_cast<int>(src.size(1));
  TORCH_CHECK(M >= 1 && C > 0 && (C % 8 == 0) &&
                  static_cast<size_t>(M) * C <= kColAgMaxHalves && rank >= 0 &&
                  rank < 4,
              "sm70_hcx_col_allgather_out: shape out of bounds");
  ColAgArgs a{};
  a.src = reinterpret_cast<const half*>(src.data_ptr<at::Half>());
  a.out = reinterpret_cast<half*>(out.data_ptr<at::Half>());
  for (int q = 0; q < 4; ++q) {
    a.buf[q] = reinterpret_cast<unsigned char*>(buffers[q]);
  }
  a.seq = reinterpret_cast<unsigned*>(seq.data_ptr<int>());
  a.rank = static_cast<int>(rank);
  a.M = M;
  a.C = C;
  auto st = at::cuda::getCurrentCUDAStream();
  static_assert((kColAgSlotBytes - 4096) / 4 == kColAgTaggedMaxHalves,
                "kColAgSlotBytes must reserve 4096 B for merge_and_reject");
  const size_t total_halves = static_cast<size_t>(M) * C;
  if (total_halves <= kColAgTaggedMaxHalves) {
    const int c_u2 = C >> 2;
    if (total_halves <= 16384) {
      const int total_chunks = M * ((c_u2 + 127) / 128);
      const int grid = total_chunks < 16 ? total_chunks : 16;
      col_allgather_tp4_tagged_kernel<128><<<grid, 128, 0, st>>>(a);
    } else {
      const int total_chunks = M * ((c_u2 + 255) / 256);
      const int grid = total_chunks < 24 ? total_chunks : 24;
      col_allgather_tp4_tagged_kernel<256><<<grid, 256, 0, st>>>(a);
    }
  } else {
    const int grid = M < 16 ? M : 16;
    col_allgather_tp4_kernel<<<grid, 64, 0, st>>>(a);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

struct MaskedColAgF32Args {
  const half* src;
  float* out;
  const int* guard;
  unsigned char* buf[4];
  unsigned* seq;
  int rank;
  int M;
  int C;
  int valid_vocab;
};

__device__ __forceinline__ unsigned char* masked_col_ag_buf(
    const MaskedColAgF32Args& a, int idx) {
  return (idx == 0)
             ? a.buf[0]
             : ((idx == 1) ? a.buf[1] : ((idx == 2) ? a.buf[2] : a.buf[3]));
}

__device__ __forceinline__ void store_u4_as_f32(float* __restrict__ out_f32,
                                                int64_t dst_col0,
                                                int64_t g_col0,
                                                int64_t valid_vocab, uint4 v) {
  const half2 h0 = *reinterpret_cast<const half2*>(&v.x);
  const half2 h1 = *reinterpret_cast<const half2*>(&v.y);
  const half2 h2 = *reinterpret_cast<const half2*>(&v.z);
  const half2 h3 = *reinterpret_cast<const half2*>(&v.w);
  float2 f0 = __half22float2(h0);
  float2 f1 = __half22float2(h1);
  float2 f2 = __half22float2(h2);
  float2 f3 = __half22float2(h3);
  if (g_col0 + 8 > valid_vocab) {
    if (g_col0 + 0 >= valid_vocab) f0.x = -INFINITY;
    if (g_col0 + 1 >= valid_vocab) f0.y = -INFINITY;
    if (g_col0 + 2 >= valid_vocab) f1.x = -INFINITY;
    if (g_col0 + 3 >= valid_vocab) f1.y = -INFINITY;
    if (g_col0 + 4 >= valid_vocab) f2.x = -INFINITY;
    if (g_col0 + 5 >= valid_vocab) f2.y = -INFINITY;
    if (g_col0 + 6 >= valid_vocab) f3.x = -INFINITY;
    if (g_col0 + 7 >= valid_vocab) f3.y = -INFINITY;
  }
  *reinterpret_cast<float4*>(out_f32 + dst_col0) =
      make_float4(f0.x, f0.y, f1.x, f1.y);
  *reinterpret_cast<float4*>(out_f32 + dst_col0 + 4) =
      make_float4(f2.x, f2.y, f3.x, f3.y);
}

// Guarded chunked NVLink TP4 column AllGather [M, C] FP16 -> [M, 4*C] FP32.
// When *guard == 0 (all 4 ranks agree on the compact path), returns in ~1.6us
// without touching NVLink or advancing `seq`. When *guard != 0, streams chunks
// of 64 KiB through the existing ping-pong COL_AG IPC buffers with zero extra
// VRAM and zero CUDA conditional-graph nodes.
__global__ void __launch_bounds__(64)
    masked_col_allgather_f16_to_f32_tp4_kernel(MaskedColAgF32Args a) {
  if (__ldg(a.guard) == 0) return;

  constexpr int kChunkU4 = kColAgSlotBytes / 16;  // 4096 uint4 = 32768 halves
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const int ncta = gridDim.x;
  const unsigned base_tag = ldv(a.seq);
  const int c_u4 = a.C >> 3;
  const int total_u4 = a.M * c_u4;
  const int nchunks = (total_u4 + kChunkU4 - 1) / kChunkU4;
  const int p0 = a.rank ^ 1, p1 = a.rank ^ 2, p2 = a.rank ^ 3;
  unsigned char* self_buf = masked_col_ag_buf(a, a.rank);
  unsigned char* b_p0 = masked_col_ag_buf(a, p0);
  unsigned char* b_p1 = masked_col_ag_buf(a, p1);
  unsigned char* b_p2 = masked_col_ag_buf(a, p2);
  const uint4* src4 = reinterpret_cast<const uint4*>(a.src);
  const int64_t full_C = static_cast<int64_t>(a.C) * 4;
  const int64_t C64 = static_cast<int64_t>(a.C);
  const int64_t valid_v = static_cast<int64_t>(a.valid_vocab);

  for (int ch = 0; ch < nchunks; ++ch) {
    const unsigned tag = base_tag + static_cast<unsigned>(ch) + 1u;
    const unsigned par = tag & 1u;
    const int ch_beg = ch * kChunkU4;
    const int ch_len =
        (total_u4 - ch_beg < kChunkU4) ? (total_u4 - ch_beg) : kChunkU4;
    const int slice = (ch_len + ncta - 1) / ncta;
    const int s_beg = bid * slice;
    const int s_end = (s_beg + slice < ch_len) ? (s_beg + slice) : ch_len;

    const size_t src_slot_off =
        (static_cast<size_t>(par) * 4 + a.rank) * kColAgSlotBytes;
    uint4* dst_p0 = reinterpret_cast<uint4*>(b_p0 + src_slot_off);
    uint4* dst_p1 = reinterpret_cast<uint4*>(b_p1 + src_slot_off);
    uint4* dst_p2 = reinterpret_cast<uint4*>(b_p2 + src_slot_off);

    for (int l_u4 = s_beg + tid; l_u4 < s_end; l_u4 += 64) {
      const int g_u4 = ch_beg + l_u4;
      const int row = g_u4 / c_u4;
      const int col_u4 = g_u4 - row * c_u4;
      const uint4 v = __ldg(src4 + g_u4);
      dst_p0[l_u4] = v;
      dst_p1[l_u4] = v;
      dst_p2[l_u4] = v;
      const int64_t g_col0 =
          static_cast<int64_t>(a.rank) * C64 + static_cast<int64_t>(col_u4) * 8;
      store_u4_as_f32(a.out, static_cast<int64_t>(row) * full_C + g_col0,
                      g_col0, valid_v, v);
    }
    __threadfence_system();
    __syncthreads();

    if (tid < 3) {
      const int peer = (tid == 0) ? p0 : ((tid == 1) ? p1 : p2);
      unsigned char* pbuf = (tid == 0) ? b_p0 : ((tid == 1) ? b_p1 : b_p2);
      unsigned* rem_flag = reinterpret_cast<unsigned*>(pbuf + kColAgFlagOff) +
                           ((par * 4 + a.rank) * 16 + bid);
      st1(rem_flag, tag);
      const unsigned* loc_flag =
          reinterpret_cast<const unsigned*>(self_buf + kColAgFlagOff) +
          ((par * 4 + peer) * 16 + bid);
      const long long t0 = clock64();
      while (ldv(loc_flag) != tag) {
        if (clock64() - t0 > 4000000000LL) __trap();
      }
    }
    __syncthreads();

    const uint4* in_p0 = reinterpret_cast<const uint4*>(
        self_buf + (static_cast<size_t>(par) * 4 + p0) * kColAgSlotBytes);
    const uint4* in_p1 = reinterpret_cast<const uint4*>(
        self_buf + (static_cast<size_t>(par) * 4 + p1) * kColAgSlotBytes);
    const uint4* in_p2 = reinterpret_cast<const uint4*>(
        self_buf + (static_cast<size_t>(par) * 4 + p2) * kColAgSlotBytes);
    for (int l_u4 = s_beg + tid; l_u4 < s_end; l_u4 += 64) {
      const int g_u4 = ch_beg + l_u4;
      const int row = g_u4 / c_u4;
      const int col_u4 = g_u4 - row * c_u4;
      const int64_t row_base = static_cast<int64_t>(row) * full_C;
      const int64_t c_off = static_cast<int64_t>(col_u4) * 8;
      const int64_t g0 = static_cast<int64_t>(p0) * C64 + c_off;
      const int64_t g1 = static_cast<int64_t>(p1) * C64 + c_off;
      const int64_t g2 = static_cast<int64_t>(p2) * C64 + c_off;
      store_u4_as_f32(a.out, row_base + g0, g0, valid_v, ldcg_u4(in_p0 + l_u4));
      store_u4_as_f32(a.out, row_base + g1, g1, valid_v, ldcg_u4(in_p1 + l_u4));
      store_u4_as_f32(a.out, row_base + g2, g2, valid_v, ldcg_u4(in_p2 + l_u4));
    }
    __syncthreads();
  }

  if (tid == 0) {
    const unsigned prev = atomicAdd(&g_col_ag_bar, 1u);
    if (prev == static_cast<unsigned>(ncta - 1)) {
      g_col_ag_bar = 0u;
      st1(a.seq, base_tag + static_cast<unsigned>(nchunks));
    }
  }
}

void sm70_hcx_masked_allgather_f16_to_f32_out(torch::Tensor out_f32,
                                              torch::Tensor src_f16,
                                              torch::Tensor guard_i32,
                                              std::vector<int64_t> buffers,
                                              torch::Tensor seq, int64_t rank,
                                              int64_t valid_vocab) {
  const c10::cuda::CUDAGuard guard(src_f16.device());
  TORCH_CHECK(src_f16.is_cuda() && out_f32.is_cuda() && guard_i32.is_cuda() &&
                  src_f16.scalar_type() == torch::kFloat16 &&
                  out_f32.scalar_type() == torch::kFloat32 &&
                  guard_i32.scalar_type() == torch::kInt32 &&
                  src_f16.is_contiguous() && out_f32.is_contiguous() &&
                  guard_i32.is_contiguous() && guard_i32.numel() == 1 &&
                  src_f16.dim() == 2 && out_f32.dim() == 2 &&
                  out_f32.size(0) == src_f16.size(0) &&
                  out_f32.size(1) == src_f16.size(1) * 4 &&
                  buffers.size() == 4 && seq.numel() == 1,
              "sm70_hcx_masked_allgather_f16_to_f32_out: invalid contract");
  const int M = static_cast<int>(src_f16.size(0));
  const int C = static_cast<int>(src_f16.size(1));
  TORCH_CHECK(M >= 1 && C > 0 && (C % 8 == 0) && rank >= 0 && rank < 4,
              "sm70_hcx_masked_allgather_f16_to_f32_out: shape out of bounds");
  MaskedColAgF32Args a{};
  a.src = reinterpret_cast<const half*>(src_f16.data_ptr<at::Half>());
  a.out = out_f32.data_ptr<float>();
  a.guard = guard_i32.data_ptr<int>();
  for (int q = 0; q < 4; ++q) {
    a.buf[q] = reinterpret_cast<unsigned char*>(buffers[q]);
  }
  a.seq = reinterpret_cast<unsigned*>(seq.data_ptr<int>());
  a.rank = static_cast<int>(rank);
  a.M = M;
  a.C = C;
  a.valid_vocab = static_cast<int>(valid_vocab);
  masked_col_allgather_f16_to_f32_tp4_kernel<<<
      16, 64, 0, at::cuda::getCurrentCUDAStream()>>>(a);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

struct DFlashArConvNormArgs {
  const half* partial;         // [M, 2048] FP16 contiguous
  const half* delta;           // [M, 2, 128] FP16 (strided)
  const half* base;            // [2, 2048] FP16 contiguous
  const void* residual;        // [M, 2048] FP32 or FP16 contiguous
  const half* norm_weight;     // [2048] FP16 contiguous
  const float* in_row_scales;  // [M] FP32 or nullptr
  half* out_norm;              // [M, 2048] FP16 contiguous
  float* out_res;              // [M, 2048] FP32 contiguous
  unsigned char* buf[4];       // COL_AG IPC buffers (524800 B each)
  unsigned* seq;               // COL_AG seq counter
  int64_t d_stride0;
  int64_t d_stride1;
  float inv_in_res_scale;
  float residual_scale;
  float eps;
  int rank;
  int M;
  int block_size;
};

__device__ __forceinline__ unsigned char* df_ar_buf(
    const DFlashArConvNormArgs& a, int idx) {
  return (idx == 0)
             ? a.buf[0]
             : ((idx == 1) ? a.buf[1] : ((idx == 2) ? a.buf[2] : a.buf[3]));
}

__device__ __forceinline__ float df_bf16_rne(float v) {
  const unsigned bits = __float_as_uint(v);
  const unsigned rounded = (bits + 0x7FFFu + ((bits >> 16) & 1u)) & 0xFFFF0000u;
  return __uint_as_float(rounded);
}

__device__ __forceinline__ void df_unpack_u4(uint4 u, half h[8]) {
  *reinterpret_cast<uint4*>(h) = u;
}

__device__ __forceinline__ void df_reduce_4x_u4(uint4 u0, uint4 u1, uint4 u2,
                                                uint4 u3, half out[8]) {
  half a0[8], a1[8], a2[8], a3[8];
  df_unpack_u4(u0, a0);
  df_unpack_u4(u1, a1);
  df_unpack_u4(u2, a2);
  df_unpack_u4(u3, a3);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float s = __half2float(a0[i]) + __half2float(a1[i]) +
                    __half2float(a2[i]) + __half2float(a3[i]);
    out[i] = __float2half_rn(s);
  }
}

// Sentinel-escaped 16-byte volatile P2P helpers (zero __threadfence_system!)
// Uses 0x7f7f -> 0x7e00 to match CustomAllreduce sm70_push_escape_u4
// bit-for-bit.
constexpr uint16_t kDfPushSentinel = 0x7f7fu;
constexpr uint16_t kDfPushEscape = 0x7e00u;
constexpr size_t kDfPushSlotBytes =
    4 * 8 * 2048 * 2;                              // 131072 B per epoch slot
constexpr size_t kDfPushRankBytes = 8 * 2048 * 2;  // 32768 B per rank/slot
constexpr size_t kDfPushEpochOff = 4 * kDfPushSlotBytes;  // 524288 B

__device__ __forceinline__ bool df_has_sentinel_u4(uint4 b) {
  constexpr uint32_t s = 0x7f7f7f7fu;
  return (__vcmpeq2(b.x, s) | __vcmpeq2(b.y, s) | __vcmpeq2(b.z, s) |
          __vcmpeq2(b.w, s)) != 0u;
}

__device__ __forceinline__ uint32_t df_escape_u32(uint32_t w) {
  if ((w & 0xffffu) == kDfPushSentinel) w = (w & 0xffff0000u) | kDfPushEscape;
  if ((w >> 16) == kDfPushSentinel)
    w = (w & 0x0000ffffu) | (static_cast<uint32_t>(kDfPushEscape) << 16);
  return w;
}

__device__ __forceinline__ uint4 df_escape_sentinel_u4(uint4 b) {
  if (__builtin_expect(df_has_sentinel_u4(b), 0)) {
    b.x = df_escape_u32(b.x);
    b.y = df_escape_u32(b.y);
    b.z = df_escape_u32(b.z);
    b.w = df_escape_u32(b.w);
  }
  return b;
}

__device__ __forceinline__ uint32_t df_sum4_h2_exact(uint32_t w0, uint32_t w1,
                                                     uint32_t w2, uint32_t w3) {
  const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&w0));
  const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&w1));
  const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&w2));
  const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&w3));
  const half2 h = __floats2half2_rn(((f0.x + f1.x) + f2.x) + f3.x,
                                    ((f0.y + f1.y) + f2.y) + f3.y);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint4 df_reduce4_u4_exact(uint4 u0, uint4 u1,
                                                     uint4 u2, uint4 u3) {
  return make_uint4(df_sum4_h2_exact(u0.x, u1.x, u2.x, u3.x),
                    df_sum4_h2_exact(u0.y, u1.y, u2.y, u3.y),
                    df_sum4_h2_exact(u0.z, u1.z, u2.z, u3.z),
                    df_sum4_h2_exact(u0.w, u1.w, u2.w, u3.w));
}

__device__ __forceinline__ uint4 df_scale_u4(uint4 xv, float sc) {
  const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&xv.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&xv.y));
  const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&xv.z));
  const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&xv.w));
  const half2 s0 = __floats2half2_rn(f0.x * sc, f0.y * sc);
  const half2 s1 = __floats2half2_rn(f1.x * sc, f1.y * sc);
  const half2 s2 = __floats2half2_rn(f2.x * sc, f2.y * sc);
  const half2 s3 = __floats2half2_rn(f3.x * sc, f3.y * sc);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&s0),
                    *reinterpret_cast<const uint32_t*>(&s1),
                    *reinterpret_cast<const uint32_t*>(&s2),
                    *reinterpret_cast<const uint32_t*>(&s3));
}

__device__ __forceinline__ void df_st_vol_u4(uint4* p, uint4 v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ uint4 df_ld_vol_u4(const uint4* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

// 64-SM (<<<64, 32>>>, 1 warp/CTA, __launch_bounds__(32, 1)) Fused TP4 NVLink
// Transposed 16-SM (<<<16, 128>>>, __launch_bounds__(128, 1)) Fused TP4 NVLink
// P2P AllReduce + Grouped Conv Finish (H=2048, taps=2, group_size=16) +
// BF16-RNE Residual Add & RMSNorm for DFlash2 (M=8).
//   - 16 SMs active (1 CTA/SM, matching sm70_cross_device_reduce_1stage_push)
//   - Intra-CTA SMEM tap-1 sharing (87.5% of warps poll ONLY 3 peer packets!)
//   - 16-CTA L2 barrier + exact 0..7 canonical RMSNorm reduction
template <bool ResIsFp32, bool HasInScale>
__global__ void __launch_bounds__(128, 1)
    dflash_ar_conv_rmsnorm_h2048_tp4_kernel(DFlashArConvNormArgs a) {
  const int bid = blockIdx.x;         // 0..15
  const int col_w = bid & 7;          // 0..7 (32 uint4s = 256 cols per warp)
  const int half_m = bid >> 3;        // 0..1 (rows 0..3 vs rows 4..7)
  const int warp = threadIdx.x >> 5;  // 0..3
  const int lane = threadIdx.x & 31;  // 0..31
  const int row = half_m * 4 + warp;  // 0..7
  const int tid = col_w * 32 + lane;  // 0..255 (exact column index in row)
  const int rk = a.rank;
  const int p0 = rk ^ 1, p1 = rk ^ 2, p2 = rk ^ 3;
  unsigned char* const self_buf = df_ar_buf(a, rk);
  unsigned char* const b_p0 = df_ar_buf(a, p0);
  unsigned char* const b_p1 = df_ar_buf(a, p1);
  unsigned char* const b_p2 = df_ar_buf(a, p2);

  const int row_u4_off = row * 256 + tid;
  const uint4* const partial_u4 = reinterpret_cast<const uint4*>(a.partial);
  const uint4 raw_own = __ldg(partial_u4 + row_u4_off);

  unsigned* const ctrl =
      reinterpret_cast<unsigned*>(self_buf + kDfPushEpochOff);
  const unsigned slot = ldv(&ctrl[0]) & 3u;
  const unsigned base_bar = ldv(&ctrl[17]);
  const size_t slot_base = static_cast<size_t>(slot) * kDfPushSlotBytes;
  const size_t own_off = slot_base + static_cast<size_t>(rk) * kDfPushRankBytes;

  // 1. Push sentinel-escaped own 16B packet to 3 remote peers across 16 SMs!
  const uint4 own_v = df_escape_sentinel_u4(raw_own);
  df_st_vol_u4(reinterpret_cast<uint4*>(b_p0 + own_off) + row_u4_off, own_v);
  df_st_vol_u4(reinterpret_cast<uint4*>(b_p1 + own_off) + row_u4_off, own_v);
  df_st_vol_u4(reinterpret_cast<uint4*>(b_p2 + own_off) + row_u4_off, own_v);

  // 2. Overlap ALL local HBM/L2 loads + 3-peer sentinel clear with NVLink
  // flight
  const int pos = (a.block_size == 8) ? (row & 7) : (row % a.block_size);
  const bool need_remote_prev = (pos >= 1) && (warp == 0);
  const int grp = tid >> 1;
  const uint4* const base_u4 = reinterpret_cast<const uint4*>(a.base);
  const uint4 bv0 = __ldg(base_u4 + tid);
  const half2 d0 = __half2half2(__ldg(a.delta + row * a.d_stride0 + grp));
  float s0 = 1.0f, s1 = 1.0f;
  if constexpr (HasInScale) {
    s0 = __ldg(a.in_row_scales + row) * a.inv_in_res_scale;
    if (need_remote_prev) {
      s1 = __ldg(a.in_row_scales + (row - 1)) * a.inv_in_res_scale;
    }
  }
  uint4 own_prev = make_uint4(0u, 0u, 0u, 0u);
  uint4 bv1 = make_uint4(0u, 0u, 0u, 0u);
  half2 d1 = __float2half2_rn(0.0f);
  const int prev_u4_off = (row - 1) * 256 + tid;
  if (pos >= 1) {
    if (need_remote_prev) {
      own_prev = df_escape_sentinel_u4(__ldg(partial_u4 + prev_u4_off));
    }
    bv1 = __ldg(base_u4 + 256 + tid);
    d1 = __half2half2(__ldg(a.delta + row * a.d_stride0 + a.d_stride1 + grp));
  }
  float4 r0_f4 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 r1_f4 = make_float4(0.f, 0.f, 0.f, 0.f);
  uint4 r_u4_v = make_uint4(0u, 0u, 0u, 0u);
  if constexpr (ResIsFp32) {
    const float4* const r_f4 =
        reinterpret_cast<const float4*>(static_cast<const float*>(a.residual) +
                                        static_cast<int64_t>(row) * 2048);
    r0_f4 = __ldg(r_f4 + tid * 2);
    r1_f4 = __ldg(r_f4 + tid * 2 + 1);
  } else {
    const uint4* const r_u4 =
        reinterpret_cast<const uint4*>(static_cast<const half*>(a.residual) +
                                       static_cast<int64_t>(row) * 2048);
    r_u4_v = __ldg(r_u4 + tid);
  }
  const uint4 wh_u4 =
      __ldg(reinterpret_cast<const uint4*>(a.norm_weight) + tid);

  const uint4 empty_v =
      make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu);
  const size_t clr_base =
      static_cast<size_t>((slot + 2u) & 3u) * kDfPushSlotBytes;
  df_st_vol_u4(
      reinterpret_cast<uint4*>(self_buf + clr_base +
                               static_cast<size_t>(p0) * kDfPushRankBytes) +
          row_u4_off,
      empty_v);
  df_st_vol_u4(
      reinterpret_cast<uint4*>(self_buf + clr_base +
                               static_cast<size_t>(p1) * kDfPushRankBytes) +
          row_u4_off,
      empty_v);
  df_st_vol_u4(
      reinterpret_cast<uint4*>(self_buf + clr_base +
                               static_cast<size_t>(p2) * kDfPushRankBytes) +
          row_u4_off,
      empty_v);

  // 3. NVLink poll loop (87.5% of warps poll ONLY 3 peer packets!)
  const uint4* const in_p0 = reinterpret_cast<const uint4*>(
      self_buf + slot_base + static_cast<size_t>(p0) * kDfPushRankBytes);
  const uint4* const in_p1 = reinterpret_cast<const uint4*>(
      self_buf + slot_base + static_cast<size_t>(p1) * kDfPushRankBytes);
  const uint4* const in_p2 = reinterpret_cast<const uint4*>(
      self_buf + slot_base + static_cast<size_t>(p2) * kDfPushRankBytes);

  uint4 q0_0, q0_1, q0_2;
  uint4 q1_0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 q1_1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 q1_2 = make_uint4(0u, 0u, 0u, 0u);
  unsigned done = need_remote_prev ? 0u : 0x38u;
  const long long t0_poll = clock64();
  unsigned iter = 0u;
  while (done != 0x3fu) {
    if ((done & 1u) == 0u) {
      const uint4 v = df_ld_vol_u4(in_p0 + row_u4_off);
      if (!df_has_sentinel_u4(v)) {
        q0_0 = v;
        done |= 1u;
      }
    }
    if ((done & 2u) == 0u) {
      const uint4 v = df_ld_vol_u4(in_p1 + row_u4_off);
      if (!df_has_sentinel_u4(v)) {
        q0_1 = v;
        done |= 2u;
      }
    }
    if ((done & 4u) == 0u) {
      const uint4 v = df_ld_vol_u4(in_p2 + row_u4_off);
      if (!df_has_sentinel_u4(v)) {
        q0_2 = v;
        done |= 4u;
      }
    }
    if ((done & 8u) == 0u) {
      const uint4 v = df_ld_vol_u4(in_p0 + prev_u4_off);
      if (!df_has_sentinel_u4(v)) {
        q1_0 = v;
        done |= 8u;
      }
    }
    if ((done & 16u) == 0u) {
      const uint4 v = df_ld_vol_u4(in_p1 + prev_u4_off);
      if (!df_has_sentinel_u4(v)) {
        q1_1 = v;
        done |= 16u;
      }
    }
    if ((done & 32u) == 0u) {
      const uint4 v = df_ld_vol_u4(in_p2 + prev_u4_off);
      if (!df_has_sentinel_u4(v)) {
        q1_2 = v;
        done |= 32u;
      }
    }
    if (((++iter & 0xffffu) == 0u) && (clock64() - t0_poll > 4000000000LL))
      __trap();
  }

  // 4. Canonical (0, 1, 2, 3) FP16 reduction + SMEM tap-1 share + Grouped Conv
  const bool rb0 = (rk & 1) != 0;
  const bool rb1 = (rk & 2) != 0;
  auto reduce_canon = [&](uint4 own_u4, uint4 v_p0, uint4 v_p1,
                          uint4 v_p2) -> uint4 {
    const uint4 a0 = rb0 ? v_p0 : own_u4;
    const uint4 a1 = rb0 ? own_u4 : v_p0;
    const uint4 a2 = rb0 ? v_p2 : v_p1;
    const uint4 a3 = rb0 ? v_p1 : v_p2;
    const uint4 c0 = rb1 ? a2 : a0;
    const uint4 c1 = rb1 ? a3 : a1;
    const uint4 c2 = rb1 ? a0 : a2;
    const uint4 c3 = rb1 ? a1 : a3;
    return df_reduce4_u4_exact(c0, c1, c2, c3);
  };

  __shared__ __align__(16) uint4 s_xv[3][32];
  uint4 xv0 = reduce_canon(own_v, q0_0, q0_1, q0_2);
  if constexpr (HasInScale) xv0 = df_scale_u4(xv0, s0);
  if (warp < 3) s_xv[warp][lane] = xv0;
  __syncthreads();

  half2 acc0 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv0.x), d0),
                       *reinterpret_cast<const half2*>(&xv0.x));
  half2 acc1 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv0.y), d0),
                       *reinterpret_cast<const half2*>(&xv0.y));
  half2 acc2 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv0.z), d0),
                       *reinterpret_cast<const half2*>(&xv0.z));
  half2 acc3 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv0.w), d0),
                       *reinterpret_cast<const half2*>(&xv0.w));

  if (pos >= 1) {
    uint4 xv1;
    if (warp > 0) {
      xv1 = s_xv[warp - 1][lane];
    } else {
      xv1 = reduce_canon(own_prev, q1_0, q1_1, q1_2);
      if constexpr (HasInScale) xv1 = df_scale_u4(xv1, s1);
    }
    acc0 = __hadd2(acc0,
                   __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv1.x), d1),
                           *reinterpret_cast<const half2*>(&xv1.x)));
    acc1 = __hadd2(acc1,
                   __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv1.y), d1),
                           *reinterpret_cast<const half2*>(&xv1.y)));
    acc2 = __hadd2(acc2,
                   __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv1.z), d1),
                           *reinterpret_cast<const half2*>(&xv1.z)));
    acc3 = __hadd2(acc3,
                   __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv1.w), d1),
                           *reinterpret_cast<const half2*>(&xv1.w)));
  }

  // 5. BF16-RNE Residual add + 16-CTA L2 RMSNorm reduction
  const float2 f0 = __half22float2(acc0);
  const float2 f1 = __half22float2(acc1);
  const float2 f2 = __half22float2(acc2);
  const float2 f3 = __half22float2(acc3);

  float vals[8];
  float4* const ro_f4 =
      reinterpret_cast<float4*>(a.out_res + static_cast<int64_t>(row) * 2048);
  if constexpr (ResIsFp32) {
    vals[0] = df_bf16_rne(f0.x * a.residual_scale + r0_f4.x);
    vals[1] = df_bf16_rne(f0.y * a.residual_scale + r0_f4.y);
    vals[2] = df_bf16_rne(f1.x * a.residual_scale + r0_f4.z);
    vals[3] = df_bf16_rne(f1.y * a.residual_scale + r0_f4.w);
    vals[4] = df_bf16_rne(f2.x * a.residual_scale + r1_f4.x);
    vals[5] = df_bf16_rne(f2.y * a.residual_scale + r1_f4.y);
    vals[6] = df_bf16_rne(f3.x * a.residual_scale + r1_f4.z);
    vals[7] = df_bf16_rne(f3.y * a.residual_scale + r1_f4.w);
  } else {
    half rh[8];
    df_unpack_u4(r_u4_v, rh);
    vals[0] = df_bf16_rne(f0.x * a.residual_scale + __half2float(rh[0]));
    vals[1] = df_bf16_rne(f0.y * a.residual_scale + __half2float(rh[1]));
    vals[2] = df_bf16_rne(f1.x * a.residual_scale + __half2float(rh[2]));
    vals[3] = df_bf16_rne(f1.y * a.residual_scale + __half2float(rh[3]));
    vals[4] = df_bf16_rne(f2.x * a.residual_scale + __half2float(rh[4]));
    vals[5] = df_bf16_rne(f2.y * a.residual_scale + __half2float(rh[5]));
    vals[6] = df_bf16_rne(f3.x * a.residual_scale + __half2float(rh[6]));
    vals[7] = df_bf16_rne(f3.y * a.residual_scale + __half2float(rh[7]));
  }
  ro_f4[tid * 2] = make_float4(vals[0], vals[1], vals[2], vals[3]);
  ro_f4[tid * 2 + 1] = make_float4(vals[4], vals[5], vals[6], vals[7]);

  float sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) sq += vals[i] * vals[i];
#pragma unroll
  for (int s = 16; s > 0; s >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, s);

  float* const sq_part = reinterpret_cast<float*>(self_buf + own_off);
  if (lane == 0) {
    sq_part[row * 8 + col_w] = sq;
  }
  __syncthreads();
  const unsigned target_bar = base_bar + 16u;
  if (threadIdx.x == 0) {
    unsigned bar_val;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(bar_val)
                 : "l"(&ctrl[16])
                 : "memory");
    if (static_cast<int>((bar_val + 1u) - target_bar) < 0) {
      const long long start = clock64();
      unsigned b_it = 0u;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                     : "=r"(bar_val)
                     : "l"(&ctrl[16])
                     : "memory");
        if (((++b_it & 0xffffu) == 0u) && (clock64() - start > 4000000000LL))
          __trap();
      } while (static_cast<int>(bar_val - target_bar) < 0);
    }
    if (bid == 0) {
      st1(&ctrl[0], (slot + 1u) & 3u);
      st1(&ctrl[17], target_bar);
    }
  }
  __syncthreads();

  const float sp = (lane < 8) ? __ldcg(sq_part + row * 8 + lane) : 0.0f;
  const float total_sq =
      __shfl_sync(0xffffffffu, sp, 0) + __shfl_sync(0xffffffffu, sp, 1) +
      __shfl_sync(0xffffffffu, sp, 2) + __shfl_sync(0xffffffffu, sp, 3) +
      __shfl_sync(0xffffffffu, sp, 4) + __shfl_sync(0xffffffffu, sp, 5) +
      __shfl_sync(0xffffffffu, sp, 6) + __shfl_sync(0xffffffffu, sp, 7);
  const float inv_rms = rsqrtf(total_sq * (1.0f / 2048.0f) + a.eps);

  half wh[8];
  df_unpack_u4(wh_u4, wh);
  half out_h[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float w_r = df_bf16_rne(__half2float(wh[i]));
    out_h[i] = __float2half_rn(df_bf16_rne((vals[i] * inv_rms) * w_r));
  }
  reinterpret_cast<uint4*>(a.out_norm + static_cast<int64_t>(row) * 2048)[tid] =
      *reinterpret_cast<const uint4*>(out_h);
}

void sm70_dflash_ar_conv_rmsnorm_out(
    torch::Tensor out_norm, torch::Tensor out_res, torch::Tensor partial,
    torch::Tensor delta, torch::Tensor base, torch::Tensor residual,
    torch::Tensor norm_weight, std::optional<torch::Tensor> in_row_scales,
    double inv_in_res_scale, double residual_scale, double eps,
    int64_t block_size, std::vector<int64_t> buffers, torch::Tensor seq,
    int64_t rank) {
  const c10::cuda::CUDAGuard guard(partial.device());
  const int M = static_cast<int>(partial.size(0));
  TORCH_CHECK(partial.is_cuda() && partial.scalar_type() == torch::kFloat16 &&
                  partial.is_contiguous() && partial.dim() == 2 &&
                  partial.size(1) == 2048 && M == 8 && delta.is_cuda() &&
                  delta.scalar_type() == torch::kFloat16 && delta.dim() == 3 &&
                  delta.size(0) == M && delta.size(1) == 2 &&
                  delta.size(2) == 128 && delta.stride(2) == 1 &&
                  base.is_cuda() && base.scalar_type() == torch::kFloat16 &&
                  base.is_contiguous() && base.numel() == 4096 &&
                  residual.is_cuda() && residual.is_contiguous() &&
                  (residual.scalar_type() == torch::kFloat32 ||
                   residual.scalar_type() == torch::kFloat16) &&
                  norm_weight.is_cuda() && norm_weight.is_contiguous() &&
                  norm_weight.scalar_type() == torch::kFloat16 &&
                  out_norm.is_cuda() && out_norm.is_contiguous() &&
                  out_res.is_cuda() && out_res.is_contiguous() &&
                  buffers.size() == 4 && seq.numel() == 1 && rank >= 0 &&
                  rank < 4,
              "sm70_dflash_ar_conv_rmsnorm_out: invalid contract");
  DFlashArConvNormArgs a{};
  a.partial = reinterpret_cast<const half*>(partial.data_ptr<at::Half>());
  a.delta = reinterpret_cast<const half*>(delta.data_ptr<at::Half>());
  a.base = reinterpret_cast<const half*>(base.data_ptr<at::Half>());
  a.residual = residual.data_ptr();
  a.norm_weight =
      reinterpret_cast<const half*>(norm_weight.data_ptr<at::Half>());
  const bool has_scale = in_row_scales.has_value();
  a.in_row_scales = has_scale ? in_row_scales->data_ptr<float>() : nullptr;
  a.out_norm = reinterpret_cast<half*>(out_norm.data_ptr<at::Half>());
  a.out_res = out_res.data_ptr<float>();
  for (int q = 0; q < 4; ++q) {
    a.buf[q] = reinterpret_cast<unsigned char*>(buffers[q]);
  }
  a.seq = reinterpret_cast<unsigned*>(seq.data_ptr<int>());
  a.d_stride0 = delta.stride(0);
  a.d_stride1 = delta.stride(1);
  a.inv_in_res_scale = static_cast<float>(inv_in_res_scale);
  a.residual_scale = static_cast<float>(residual_scale);
  a.eps = static_cast<float>(eps);
  a.rank = static_cast<int>(rank);
  a.M = M;
  a.block_size = static_cast<int>(block_size);
  const bool res_fp32 = residual.scalar_type() == torch::kFloat32;
  auto st = at::cuda::getCurrentCUDAStream();
  constexpr int grid16 = 16;
  if (res_fp32) {
    if (has_scale) {
      dflash_ar_conv_rmsnorm_h2048_tp4_kernel<true, true>
          <<<grid16, 128, 0, st>>>(a);
    } else {
      dflash_ar_conv_rmsnorm_h2048_tp4_kernel<true, false>
          <<<grid16, 128, 0, st>>>(a);
    }
  } else {
    if (has_scale) {
      dflash_ar_conv_rmsnorm_h2048_tp4_kernel<false, true>
          <<<grid16, 128, 0, st>>>(a);
    } else {
      dflash_ar_conv_rmsnorm_h2048_tp4_kernel<false, false>
          <<<grid16, 128, 0, st>>>(a);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ============================================================================
// Fused 1-CTA TP4 NVLink P2P Top-24 Merge + Guard + DFlash2 Sparse Rejection
// Replaces 7-kernel post-probe pipeline (pack -> NCCL/P2P allgather -> unpack
// -> sort_topk_with_vocab_ties -> compact_target_reference_rows ->
// prepare_predicated_ref_flags -> dflash2_sparse_topk_rejection_kernel) with
// ONE 1-CTA (256-thread, 8-warp) kernel reusing col_ag_buffers (0 extra VRAM).
// ============================================================================
struct DFlash2MergeRejectArgs {
  const float* local_vals;       // [8, 24] fp32
  const int64_t* local_ids;      // [8, 24] int64
  const int64_t* draft_ids;      // [max_reqs, 7, draft_k] int64
  const float* draft_logits;     // [max_reqs, 7, draft_k] fp32
  const int32_t* draft_sampled;  // [8] int32
  const int64_t* positions;      // [8] int64
  const int32_t* idx_mapping;    // [1] int32
  const float* temperatures;     // [max_reqs] fp32
  const float* top_ps;           // [max_reqs] fp32
  const int64_t* seeds;          // [max_reqs] int64
  int64_t* out_sampled;          // [1, 8] int64
  int32_t* out_num_sampled;      // [1] int32
  int32_t* any_ref;              // [1] int32
  int32_t* req_ref_i32;          // [1] int32
  int32_t* row_certified_i32;    // [8] int32
  bool* row_ref_bool;            // [8] bool
  int64_t* counters;             // [2] int64
  unsigned char* buf[4];         // col_ag_buffers
  unsigned* seq;                 // col_ag_seq
  int64_t draft_stride0;
  int64_t draft_stride1;
  int draft_k;
  int rank;
};

__device__ __forceinline__ unsigned char* df2_mr_buf(
    const DFlash2MergeRejectArgs& a, int r) {
  return (r == 0) ? a.buf[0]
                  : ((r == 1) ? a.buf[1] : ((r == 2) ? a.buf[2] : a.buf[3]));
}

__device__ __forceinline__ float df2_triton_expf(float x) {
  float r;
  asm("mul.f32 %0, %1, 0f3FB8AA3B;\n\t"
      "ex2.approx.f32 %0, %0;"
      : "=f"(r)
      : "f"(x));
  return r;
}

__device__ __forceinline__ float df2_warp_max_f32(float v) {
#pragma unroll
  for (int s = 16; s > 0; s >>= 1) {
    const float o = __shfl_xor_sync(0xffffffffu, v, s);
    v = (o > v) ? o : v;
  }
  return v;
}

__device__ __forceinline__ float df2_warp_sum_f32(float v) {
#pragma unroll
  for (int s = 16; s > 0; s >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, s);
  }
  return v;
}

__device__ __forceinline__ float df2_warp_inclusive_scan_f32(float v,
                                                             int lane) {
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const float up = __shfl_up_sync(0xffffffffu, v, off);
    if (lane >= off) v += up;
  }
  return v;
}

__device__ __forceinline__ uint64_t df2_make_vocab_tie_key(float value,
                                                           uint32_t token,
                                                           uint32_t col) {
  uint32_t bits = __float_as_uint(value);
  if (value == 0.0f) bits = 0u;
  const uint32_t numeric =
      (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
  return (static_cast<uint64_t>(numeric) << 32) |
         (static_cast<uint64_t>(token & 0x00FFFFFFu) << 8) |
         static_cast<uint64_t>(col & 0xFFu);
}

__device__ __forceinline__ void df2_triton_philox4x32_10(
    uint64_t seed, uint64_t offset, uint32_t& c0, uint32_t& c1, uint32_t& c2,
    uint32_t& c3) {
  constexpr uint32_t PHILOX_KEY_A = 0x9E3779B9u;
  constexpr uint32_t PHILOX_KEY_B = 0xBB67AE85u;
  constexpr uint32_t PHILOX_ROUND_A = 0xD2511F53u;
  constexpr uint32_t PHILOX_ROUND_B = 0xCD9E8D57u;
  uint32_t k0 = static_cast<uint32_t>(seed & 0xffffffffull);
  uint32_t k1 = static_cast<uint32_t>((seed >> 32) & 0xffffffffull);
  c0 = static_cast<uint32_t>(offset & 0xffffffffull);
  c1 = static_cast<uint32_t>((offset >> 32) & 0xffffffffull);
  c2 = 0u;
  c3 = 0u;
#pragma unroll
  for (int r = 0; r < 10; ++r) {
    const uint32_t _c0 = c0, _c2 = c2;
    c0 = __umulhi(PHILOX_ROUND_B, _c2) ^ c1 ^ k0;
    c2 = __umulhi(PHILOX_ROUND_A, _c0) ^ c3 ^ k1;
    c1 = PHILOX_ROUND_B * _c2;
    c3 = PHILOX_ROUND_A * _c0;
    k0 += PHILOX_KEY_A;
    k1 += PHILOX_KEY_B;
  }
}

__device__ __forceinline__ float df2_triton_rand32_nozero(uint64_t seed,
                                                          uint64_t offset) {
  uint32_t c0, c1, c2, c3;
  df2_triton_philox4x32_10(seed, offset, c0, c1, c2, c3);
  int32_t x = static_cast<int32_t>(c0);
  x = (x < 0) ? (-x - 1) : x;
  const float u = static_cast<float>(x) * 4.6566127342e-10f;
  return (u > 4.6566127342e-10f) ? u : 4.6566127342e-10f;
}

template <bool USE_FP64>
__global__ void __launch_bounds__(256, 1)
    dflash2_tp4_merge_and_reject_kernel(DFlash2MergeRejectArgs a) {
  constexpr size_t kMergeSubOff = kColAgSlotBytes - 4096;  // 61440 B
  const int tid = threadIdx.x;
  const int row = tid >> 5;   // 0..7
  const int lane = tid & 31;  // 0..31
  const int rk = a.rank;
  const int p0 = rk ^ 1, p1 = rk ^ 2, p2 = rk ^ 3;
  const unsigned tag = ldv(a.seq) + 1u;
  const unsigned par = tag & 1u;
  const unsigned magic = tag ^ 0xA55A5AA5u;

  __shared__ uint64_t s_key[8][128];
  __shared__ float s_raw_val[8][96];
  __shared__ int s_row_ref[8];
  __shared__ int s_accept[7];
  __shared__ int64_t s_proposed[7];
  __shared__ int64_t s_draft_id[64];
  __shared__ float s_draft_val[64];

  // ---- Step 1: 16B volatile NVLink P2P AllGather (8 rows x 24 cands) ----
  const size_t own_off =
      (static_cast<size_t>(par) * 4 + rk) * kColAgSlotBytes + kMergeSubOff;
  unsigned char* const self_buf = df2_mr_buf(a, rk);
  if (lane < 24) {
    const int idx = row * 24 + lane;
    const float val = a.local_vals[idx];
    const uint32_t tok = static_cast<uint32_t>(a.local_ids[idx]);
    const uint4 pkt = make_uint4(__float_as_uint(val), tok, tag, magic);
    df_st_vol_u4(reinterpret_cast<uint4*>(df2_mr_buf(a, p0) + own_off) + idx,
                 pkt);
    df_st_vol_u4(reinterpret_cast<uint4*>(df2_mr_buf(a, p1) + own_off) + idx,
                 pkt);
    df_st_vol_u4(reinterpret_cast<uint4*>(df2_mr_buf(a, p2) + own_off) + idx,
                 pkt);

    const int own_col = rk * 24 + lane;
    s_raw_val[row][own_col] = val;
    s_key[row][own_col] =
        df2_make_vocab_tie_key(val, tok, static_cast<uint32_t>(own_col));

    const uint4* in_p0 =
        reinterpret_cast<const uint4*>(
            self_buf + (static_cast<size_t>(par) * 4 + p0) * kColAgSlotBytes +
            kMergeSubOff) +
        idx;
    const uint4* in_p1 =
        reinterpret_cast<const uint4*>(
            self_buf + (static_cast<size_t>(par) * 4 + p1) * kColAgSlotBytes +
            kMergeSubOff) +
        idx;
    const uint4* in_p2 =
        reinterpret_cast<const uint4*>(
            self_buf + (static_cast<size_t>(par) * 4 + p2) * kColAgSlotBytes +
            kMergeSubOff) +
        idx;

    uint4 pk0, pk1, pk2;
    unsigned done = 0u;
    const long long start = clock64();
    unsigned iter = 0u;
    while (done != 7u) {
      if ((done & 1u) == 0u) {
        pk0 = df_ld_vol_u4(in_p0);
        if (pk0.z == tag && pk0.w == magic) done |= 1u;
      }
      if ((done & 2u) == 0u) {
        pk1 = df_ld_vol_u4(in_p1);
        if (pk1.z == tag && pk1.w == magic) done |= 2u;
      }
      if ((done & 4u) == 0u) {
        pk2 = df_ld_vol_u4(in_p2);
        if (pk2.z == tag && pk2.w == magic) done |= 4u;
      }
      if (((++iter & 0xffffu) == 0u) && (clock64() - start > 4000000000LL))
        __trap();
    }
    const int c0 = p0 * 24 + lane;
    const float v0 = __uint_as_float(pk0.x);
    s_raw_val[row][c0] = v0;
    s_key[row][c0] =
        df2_make_vocab_tie_key(v0, pk0.y, static_cast<uint32_t>(c0));

    const int c1 = p1 * 24 + lane;
    const float v1 = __uint_as_float(pk1.x);
    s_raw_val[row][c1] = v1;
    s_key[row][c1] =
        df2_make_vocab_tie_key(v1, pk1.y, static_cast<uint32_t>(c1));

    const int c2 = p2 * 24 + lane;
    const float v2 = __uint_as_float(pk2.x);
    s_raw_val[row][c2] = v2;
    s_key[row][c2] =
        df2_make_vocab_tie_key(v2, pk2.y, static_cast<uint32_t>(c2));
  } else {
    const int base_pad = 96 + (lane - 24) * 4;
    s_key[row][base_pad + 0] = 0ULL;
    s_key[row][base_pad + 1] = 0ULL;
    s_key[row][base_pad + 2] = 0ULL;
    s_key[row][base_pad + 3] = 0ULL;
  }
  __syncwarp();

  // ---- Step 2: 128-element descending warp bitonic sort ----
#pragma unroll
  for (int size = 2; size <= 128; size <<= 1) {
#pragma unroll
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int pair_idx = lane + p * 32;
        const int block_idx = pair_idx / stride;
        const int pos = (block_idx * 2) * stride + (pair_idx & (stride - 1));
        const int partner = pos + stride;
        const bool desc_dir = ((pos & size) == 0);
        const uint64_t ka = s_key[row][pos];
        const uint64_t kb = s_key[row][partner];
        if ((ka < kb) == desc_dir) {
          s_key[row][pos] = kb;
          s_key[row][partner] = ka;
        }
      }
      __syncwarp();
    }
  }

  // ---- Step 3: Exact reference-row guard + target compact softmax/LSE ----
  const int req = a.idx_mapping[0];
  const float temperature = a.temperatures[req];
  const float top_p = a.top_ps[req];
  const int64_t seed = a.seeds[req];

  const bool valid24 = (lane < 24);
  float top_val = -INFINITY;
  int64_t top_id = 0;
  if (valid24) {
    const uint64_t k = s_key[row][lane];
    top_val = s_raw_val[row][k & 255u];
    top_id = static_cast<int64_t>((k >> 8) & 0xFFFFFFu);
  }
  const float val0 = __shfl_sync(0xffffffffu, top_val, 0);
  const float val19 = __shfl_sync(0xffffffffu, top_val, 19);
  const float val23 = __shfl_sync(0xffffffffu, top_val, 23);
  const float first = __fdiv_rn(val0, temperature);
  const float cutoff = __fdiv_rn(val19, temperature);
  const float last = __fdiv_rn(val23, temperature);
  const float logits = valid24 ? __fdiv_rn(top_val, temperature) : -INFINITY;
  const bool keep_k = valid24 && (logits >= cutoff);
  const float k_logits = keep_k ? logits : -INFINITY;
  const float k_max = df2_warp_max_f32(k_logits);
  const float unnorm = keep_k ? df2_triton_expf(k_logits - k_max) : 0.0f;
  const float norm = df2_warp_sum_f32(unnorm);
  const float prob = __fdiv_rn(unnorm, norm);
  const float before = df2_warp_inclusive_scan_f32(prob, lane) - prob;
  constexpr float kMargin = 16.0f * 24.0f * 1.1920928955078125e-7f;
  const bool near_cutoff =
      __any_sync(0xffffffffu, valid24 && (fabsf(before - top_p) <= kMargin));
  const bool in_nucleus = keep_k && ((top_p >= 1.0f) || (before < top_p));
  const bool underflow = __any_sync(0xffffffffu, in_nucleus && (prob == 0.0f));
  const bool has_nan = __any_sync(0xffffffffu, valid24 && isnan(top_val));
  const bool has_sentinel =
      __any_sync(0xffffffffu, valid24 && (top_id == 0xFFFFFFLL));
  const bool bad_first = isnan(first) || isinf(first);
  const bool row_ref = (last >= cutoff) || bad_first || has_nan ||
                       has_sentinel || underflow ||
                       (near_cutoff && (top_p < 1.0f));
  if (lane == 0) s_row_ref[row] = row_ref ? 1 : 0;

  // Compact target row (matching _dflash2_compact_target_row)
  const float t_logits = in_nucleus ? k_logits : -INFINITY;
  const float kept_max = df2_warp_max_f32(t_logits);
  const float kept_sumexp = df2_warp_sum_f32(
      in_nucleus ? df2_triton_expf(t_logits - kept_max) : 0.0f);
  const float target_lse = kept_max + logf(kept_sumexp);

  // ---- Step 4: Parallel 7-step draft acceptance (warps 0..6) ----
  int64_t di0 = 0, di1 = 0;
  float dl0 = -INFINITY, dl1 = -INFINITY;
  float draft_lse = 0.0f;
  if (row < 7) {
    const int64_t proposed = static_cast<int64_t>(a.draft_sampled[row + 1]);
    const float target_prop_logit = df2_warp_max_f32(
        (in_nucleus && (top_id == proposed)) ? t_logits : -INFINITY);
    const int64_t d_base = static_cast<int64_t>(req) * a.draft_stride0 +
                           static_cast<int64_t>(row) * a.draft_stride1;
    const bool dm0 = (lane < a.draft_k);
    const bool dm1 = ((lane + 32) < a.draft_k);
    if (dm0) {
      di0 = a.draft_ids[d_base + lane];
      dl0 = a.draft_logits[d_base + lane];
    }
    if (dm1) {
      di1 = a.draft_ids[d_base + lane + 32];
      dl1 = a.draft_logits[d_base + lane + 32];
    }
    const float dmax_lane = (dl0 > dl1) ? dl0 : dl1;
    const float draft_max = df2_warp_max_f32(dmax_lane);
    const float e0 = (dm0 && draft_max > -INFINITY)
                         ? df2_triton_expf(dl0 - draft_max)
                         : 0.0f;
    const float e1 = (dm1 && draft_max > -INFINITY)
                         ? df2_triton_expf(dl1 - draft_max)
                         : 0.0f;
    const float draft_sumexp = df2_warp_sum_f32(e0 + e1);
    draft_lse = draft_max + logf(draft_sumexp);
    const float mp0 = (dm0 && di0 == proposed) ? dl0 : -INFINITY;
    const float mp1 = (dm1 && di1 == proposed) ? dl1 : -INFINITY;
    const float draft_prop_logit = df2_warp_max_f32((mp0 > mp1) ? mp0 : mp1);
    if (lane == 0) {
      const int64_t pos = a.positions[row];
      const float u = df2_triton_rand32_nozero(static_cast<uint64_t>(seed),
                                               static_cast<uint64_t>(pos));
      const bool acc = (target_prop_logit - target_lse) >
                       (logf(u) + draft_prop_logit - draft_lse);
      s_accept[row] = acc ? 1 : 0;
      s_proposed[row] = proposed;
    }
  }
  __syncthreads();

  // ---- Step 5: Flags update + residual/bonus Gumbel resample ----
  const int any_ref = s_row_ref[0] | s_row_ref[1] | s_row_ref[2] |
                      s_row_ref[3] | s_row_ref[4] | s_row_ref[5] |
                      s_row_ref[6] | s_row_ref[7];
  if (tid == 0) {
    a.any_ref[0] = any_ref;
    a.req_ref_i32[0] = any_ref;
    a.counters[any_ref] += 1;
    st1(a.seq, tag);
  }
  if (tid < 8) {
    a.row_certified_i32[tid] = 1 - any_ref;
    a.row_ref_bool[tid] = (any_ref != 0);
  }
  if (any_ref != 0) return;

  int resample_step = 7;
#pragma unroll
  for (int s = 6; s >= 0; --s) {
    if (s_accept[s] == 0) resample_step = s;
  }
  if (row == 0 && lane < resample_step) {
    a.out_sampled[lane] = s_proposed[lane];
  }
  if (row != resample_step) return;

  float res_logit = t_logits;
  if (resample_step < 7) {
    if (lane < a.draft_k) {
      s_draft_id[lane] = di0;
      s_draft_val[lane] = dl0;
    }
    if ((lane + 32) < a.draft_k) {
      s_draft_id[lane + 32] = di1;
      s_draft_val[lane + 32] = dl1;
    }
    __syncwarp();
    float d_at_t = -INFINITY;
    if (valid24) {
      for (int d = 0; d < a.draft_k; ++d) {
        if (s_draft_id[d] == top_id) {
          const float dv = s_draft_val[d];
          if (dv > d_at_t) d_at_t = dv;
        }
      }
    }
    const float t_lp = t_logits - target_lse;
    const float d_lp = d_at_t - draft_lse;
    const float ratio = df2_triton_expf(d_lp - t_lp);
    res_logit =
        (in_nucleus && (ratio < 1.0f)) ? (t_lp + log1pf(-ratio)) : -INFINITY;
  }

  // Guard against empty/all-non-finite residual
  const float finite_res =
      (in_nucleus && !isnan(res_logit)) ? res_logit : -INFINITY;
  const bool has_valid_res = (df2_warp_max_f32(finite_res) > -INFINITY);
  const float safe_tgt =
      (in_nucleus && !isnan(t_logits)) ? t_logits : -INFINITY;
  res_logit = has_valid_res ? finite_res : safe_tgt;

  // Exact gumbel_noised_argmax
  const int64_t pos = a.positions[resample_step];
  uint32_t gs0, gs1, gs2, gs3;
  df2_triton_philox4x32_10(static_cast<uint64_t>(seed),
                           static_cast<uint64_t>(pos), gs0, gs1, gs2, gs3);
  const uint64_t gumbel_seed = static_cast<uint64_t>(gs0);

  int best_lane = lane;
  if constexpr (USE_FP64) {
    double score = -INFINITY;
    if (in_nucleus) {
      if (temperature != 0.0f) {
        uint32_t lo, hi, u2, u3;
        df2_triton_philox4x32_10(gumbel_seed, static_cast<uint64_t>(top_id), lo,
                                 hi, u2, u3);
        const uint64_t r64 =
            (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
        double u64 = static_cast<double>(r64) * 5.421010862427522170037e-20;
        if (u64 < 2.2250738585072014e-308) u64 = 2.2250738585072014e-308;
        const double noise = -log(-log(u64));
        score = static_cast<double>(res_logit) + noise;
      } else {
        score = static_cast<double>(res_logit);
      }
    }
    double best_val = score;
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
      const double ov = __shfl_xor_sync(0xffffffffu, best_val, s);
      const int ol = __shfl_xor_sync(0xffffffffu, best_lane, s);
      if (ov > best_val || (ov == best_val && ol < best_lane)) {
        best_val = ov;
        best_lane = ol;
      }
    }
  } else {
    float score = -INFINITY;
    if (in_nucleus) {
      if (temperature != 0.0f) {
        const float u32 = df2_triton_rand32_nozero(
            gumbel_seed, static_cast<uint64_t>(top_id));
        const float noise = -logf(-log1pf(-u32));
        score = res_logit + noise;
      } else {
        score = res_logit;
      }
    }
    float best_val = score;
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, best_val, s);
      const int ol = __shfl_xor_sync(0xffffffffu, best_lane, s);
      if (ov > best_val || (ov == best_val && ol < best_lane)) {
        best_val = ov;
        best_lane = ol;
      }
    }
  }
  const int64_t selected_token = __shfl_sync(0xffffffffu, top_id, best_lane);
  if (lane == 0) {
    a.out_sampled[resample_step] = selected_token;
    a.out_num_sampled[0] = resample_step + 1;
  }
}

void sm70_dflash2_tp4_merge_and_reject_out(
    torch::Tensor out_sampled, torch::Tensor out_num_sampled,
    torch::Tensor any_ref, torch::Tensor req_ref_i32,
    torch::Tensor row_certified_i32, torch::Tensor row_ref_bool,
    torch::Tensor counters, torch::Tensor local_vals, torch::Tensor local_ids,
    torch::Tensor draft_ids, torch::Tensor draft_logits,
    torch::Tensor draft_sampled, torch::Tensor positions,
    torch::Tensor idx_mapping, torch::Tensor temperatures, torch::Tensor top_ps,
    torch::Tensor seeds, std::vector<int64_t> buffers, torch::Tensor seq,
    int64_t rank, bool use_fp64) {
  const c10::cuda::CUDAGuard guard(local_vals.device());
  TORCH_CHECK(
      local_vals.is_cuda() && local_ids.is_cuda() && draft_ids.is_cuda() &&
          draft_logits.is_cuda() && draft_sampled.is_cuda() &&
          positions.is_cuda() && idx_mapping.is_cuda() &&
          temperatures.is_cuda() && top_ps.is_cuda() && seeds.is_cuda() &&
          out_sampled.is_cuda() && out_num_sampled.is_cuda() &&
          any_ref.is_cuda() && req_ref_i32.is_cuda() &&
          row_certified_i32.is_cuda() && row_ref_bool.is_cuda() &&
          counters.is_cuda() && seq.is_cuda(),
      "sm70_dflash2_tp4_merge_and_reject_out: all tensors must be CUDA");
  TORCH_CHECK(local_vals.scalar_type() == torch::kFloat32 &&
                  local_ids.scalar_type() == torch::kInt64 &&
                  draft_ids.scalar_type() == torch::kInt64 &&
                  draft_logits.scalar_type() == torch::kFloat32 &&
                  draft_sampled.scalar_type() == torch::kInt32 &&
                  positions.scalar_type() == torch::kInt64 &&
                  idx_mapping.scalar_type() == torch::kInt32 &&
                  temperatures.scalar_type() == torch::kFloat32 &&
                  top_ps.scalar_type() == torch::kFloat32 &&
                  seeds.scalar_type() == torch::kInt64 &&
                  out_sampled.scalar_type() == torch::kInt64 &&
                  out_num_sampled.scalar_type() == torch::kInt32 &&
                  any_ref.scalar_type() == torch::kInt32 &&
                  req_ref_i32.scalar_type() == torch::kInt32 &&
                  row_certified_i32.scalar_type() == torch::kInt32 &&
                  row_ref_bool.scalar_type() == torch::kBool &&
                  counters.scalar_type() == torch::kInt64,
              "sm70_dflash2_tp4_merge_and_reject_out: dtype mismatch");
  TORCH_CHECK(
      local_vals.is_contiguous() && local_ids.is_contiguous() &&
          draft_ids.is_contiguous() && draft_logits.is_contiguous() &&
          draft_sampled.is_contiguous() && positions.is_contiguous() &&
          idx_mapping.is_contiguous() && temperatures.is_contiguous() &&
          top_ps.is_contiguous() && seeds.is_contiguous() &&
          out_sampled.is_contiguous() && out_num_sampled.is_contiguous() &&
          any_ref.is_contiguous() && req_ref_i32.is_contiguous() &&
          row_certified_i32.is_contiguous() && row_ref_bool.is_contiguous() &&
          counters.is_contiguous() && seq.is_contiguous(),
      "sm70_dflash2_tp4_merge_and_reject_out: contiguous required");
  TORCH_CHECK(local_vals.dim() == 2 && local_vals.size(0) == 8 &&
                  local_vals.size(1) == 24 && local_ids.dim() == 2 &&
                  local_ids.size(0) == 8 && local_ids.size(1) == 24 &&
                  draft_ids.dim() == 3 && draft_ids.size(1) == 7 &&
                  draft_logits.sizes() == draft_ids.sizes() &&
                  draft_ids.size(2) >= 1 && draft_ids.size(2) <= 64 &&
                  draft_sampled.numel() >= 8 && positions.numel() >= 8 &&
                  idx_mapping.numel() >= 1 && out_sampled.numel() >= 8 &&
                  out_num_sampled.numel() >= 1 && any_ref.numel() == 1 &&
                  req_ref_i32.numel() >= 1 && row_certified_i32.numel() == 8 &&
                  row_ref_bool.numel() == 8 && counters.numel() == 2 &&
                  buffers.size() == 4 && seq.numel() == 1 && rank >= 0 &&
                  rank < 4,
              "sm70_dflash2_tp4_merge_and_reject_out: invalid shapes/contract");

  DFlash2MergeRejectArgs a{};
  a.local_vals = local_vals.data_ptr<float>();
  a.local_ids = local_ids.data_ptr<int64_t>();
  a.draft_ids = draft_ids.data_ptr<int64_t>();
  a.draft_logits = draft_logits.data_ptr<float>();
  a.draft_sampled = draft_sampled.data_ptr<int32_t>();
  a.positions = positions.data_ptr<int64_t>();
  a.idx_mapping = idx_mapping.data_ptr<int32_t>();
  a.temperatures = temperatures.data_ptr<float>();
  a.top_ps = top_ps.data_ptr<float>();
  a.seeds = seeds.data_ptr<int64_t>();
  a.out_sampled = out_sampled.data_ptr<int64_t>();
  a.out_num_sampled = out_num_sampled.data_ptr<int32_t>();
  a.any_ref = any_ref.data_ptr<int32_t>();
  a.req_ref_i32 = req_ref_i32.data_ptr<int32_t>();
  a.row_certified_i32 = row_certified_i32.data_ptr<int32_t>();
  a.row_ref_bool = row_ref_bool.data_ptr<bool>();
  a.counters = counters.data_ptr<int64_t>();
  for (int q = 0; q < 4; ++q) {
    a.buf[q] = reinterpret_cast<unsigned char*>(buffers[q]);
  }
  a.seq = reinterpret_cast<unsigned*>(seq.data_ptr<int>());
  a.draft_stride0 = draft_ids.stride(0);
  a.draft_stride1 = draft_ids.stride(1);
  a.draft_k = static_cast<int>(draft_ids.size(2));
  a.rank = static_cast<int>(rank);
  auto st = at::cuda::getCurrentCUDAStream();
  if (use_fp64) {
    dflash2_tp4_merge_and_reject_kernel<true><<<1, 256, 0, st>>>(a);
  } else {
    dflash2_tp4_merge_and_reject_kernel<false><<<1, 256, 0, st>>>(a);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace hcx

TORCH_LIBRARY_FRAGMENT(_C, m) {
  m.def(
      "sm70_hcx_col_allgather_out(Tensor(a!) out, Tensor src, int[] buffers, "
      "Tensor(b!) seq, int rank) -> ()");
  m.def(
      "sm70_hcx_masked_allgather_f16_to_f32_out(Tensor(a!) out_f32, "
      "Tensor src_f16, Tensor guard_i32, int[] buffers, Tensor(b!) seq, "
      "int rank, int valid_vocab) -> ()");
  m.def(
      "sm70_dflash_ar_conv_rmsnorm_out(Tensor(a!) out_norm, "
      "Tensor(b!) out_res, Tensor partial, Tensor delta, Tensor base, "
      "Tensor residual, Tensor norm_weight, Tensor? in_row_scales, "
      "float inv_in_res_scale, float residual_scale, float eps, "
      "int block_size, int[] buffers, Tensor(c!) seq, int rank) -> ()");
  m.def(
      "sm70_dflash2_tp4_merge_and_reject_out(Tensor(a!) out_sampled, "
      "Tensor(b!) out_num_sampled, Tensor(c!) any_ref, "
      "Tensor(d!) req_ref_i32, Tensor(e!) row_certified_i32, "
      "Tensor(f!) row_ref_bool, Tensor(g!) counters, Tensor local_vals, "
      "Tensor local_ids, Tensor draft_ids, Tensor draft_logits, "
      "Tensor draft_sampled, Tensor positions, Tensor idx_mapping, "
      "Tensor temperatures, Tensor top_ps, Tensor seeds, int[] buffers, "
      "Tensor(h!) seq, int rank, bool use_fp64) -> ()");
}
TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("sm70_hcx_col_allgather_out", &hcx::sm70_hcx_col_allgather_out);
  m.impl("sm70_hcx_masked_allgather_f16_to_f32_out",
         &hcx::sm70_hcx_masked_allgather_f16_to_f32_out);
  m.impl("sm70_dflash_ar_conv_rmsnorm_out",
         &hcx::sm70_dflash_ar_conv_rmsnorm_out);
  m.impl("sm70_dflash2_tp4_merge_and_reject_out",
         &hcx::sm70_dflash2_tp4_merge_and_reject_out);
}
