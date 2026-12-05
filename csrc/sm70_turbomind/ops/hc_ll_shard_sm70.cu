// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Based on the supplied shard3 TP4 HC LL implementation.
// TP4-sharded HC v3 (LL protocol) for Qwen3.8 Flash-Next MTP verify on SM70.
// Each rank reads 1/4 of the HC weights. Cross-GPU data travels as 32-bit
// words (16-bit tag | FP16 value), so receivers poll the data itself and no
// system fence / global barrier is needed (same idea as NCCL LL and the
// existing 1Cat half+tag HC transport).  Only partners r^1 and r^2 are ever
// written (direct NVLink pairs on the 0-1/0-2/1-3/2-3 boards); the diagonal
// slice is forwarded by r^2.
#include <torch/all.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>

namespace {
constexpr int KD = 10240, HD = 2560,
              LW = 336;  // LL lora row: 320 lora + 4 inj (+pad)
constexpr int kMaxRows = 64, kPageRows = 64;

struct Peer {
  uint32_t* ll[4];  // per-rank LL buffers (down: [8][LW]; up: [8][HD])
  unsigned* seq;    // local per-op call counter
  int rank;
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
__device__ __forceinline__ uint4 ordered_weight_load(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}
__device__ __forceinline__ float sigm(float x) {
  return 1.0f / (1.0f + __expf(-x));
}
__device__ __forceinline__ float div_full(float a, float b) {
  float r;
  asm("div.full.f32 %0,%1,%2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ unsigned ld_vol(const unsigned* p) {
  unsigned v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ void st_vol(unsigned* p, unsigned v) {
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v));
}
__device__ __forceinline__ void st_vol4(uint32_t* p, uint4 v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(p),
               "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}
__device__ __forceinline__ uint32_t pk(half v, uint32_t tag) {
  return (tag << 16) | __half_as_ushort(v);
}
__device__ __forceinline__ uint32_t poll1(const uint32_t* p, uint32_t tag) {
  uint32_t v;
  const long long t0 = clock64();
  do {
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
    if (clock64() - t0 > 45000000000LL) __trap();
  } while ((v >> 16) != tag);
  return v;
}
__device__ __forceinline__ uint4 poll4(const uint32_t* p, uint32_t tag) {
  uint4 v;
  const long long t0 = clock64();
  do {
    asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    if (clock64() - t0 > 45000000000LL) __trap();
  } while ((v.x >> 16) != tag || (v.y >> 16) != tag || (v.z >> 16) != tag ||
           (v.w >> 16) != tag);
  return v;
}
__device__ __forceinline__ uint32_t tag_of(unsigned seq) {
  return seq % 65535u + 1u;
}

// ---------------------------------------------------------------- down
// grid (3 tiles, S splits). Registers hold wd once across all 8-row groups;
// tile-last CTA reduces split-K across all M rows and pushes LL words.
template <int S, int WARPS, bool OPTIMIZED = false>
__global__ void __launch_bounds__(32 * WARPS)
    down3(const half* __restrict__ x, const half* __restrict__ wd,
          float* __restrict__ part, unsigned* __restrict__ cnt,
          unsigned* __restrict__ dirty_m, Peer pr, int total_m) {
  constexpr int KC = KD / S, KW = KC / WARPS, G = KW / 16, NP = 96;
  static_assert(KD % S == 0 && KC % WARPS == 0 && KW % 16 == 0, "");
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int tile = blockIdx.x, s = blockIdx.y;
  const int groups_m = (total_m + 7) / 8;
  const unsigned page = (ld_vol(pr.seq) + 1u) & 1u;
  const unsigned page_off = page * kPageRows * LW;
  for (int i = 0; i < 4; ++i)
    if (pr.ll[i]) pr.ll[i] += page_off;
  // Inactive rows must not retain matching tags from an earlier larger batch.
  // Only clean [total_m, prev_m) when batch size shrinks on this page.
  if (s == 0) {
    const int prev_m =
        dirty_m ? static_cast<int>(ld_vol(dirty_m + page)) : kMaxRows;
    if (total_m < prev_m) {
      const int clean_words = (prev_m - total_m) * LW;
      for (int i = tile * blockDim.x + threadIdx.x; i < clean_words;
           i += 3 * blockDim.x) {
        pr.ll[pr.rank][total_m * LW + i] = 0;
      }
    }
  }
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int col = quad * 8 + r;
  const int kbase = s * KC + warp * KW;
  const half* w = wd + static_cast<size_t>(tile) * KD * 32;
  uint4 wlo[G], whi[G];
  if constexpr (OPTIMIZED) {
#pragma unroll
    for (int g = 0; g < G; ++g) {
      const int kg = (kbase + g * 16) >> 4;
      wlo[g] = ordered_weight_load(
          reinterpret_cast<const uint4*>(w + (kg * 64 + col) * 8));
      whi[g] = ordered_weight_load(
          reinterpret_cast<const uint4*>(w + (kg * 64 + 32 + col) * 8));
    }
    __syncwarp();
  } else {
#pragma unroll
    for (int g = 0; g < G; ++g) {
      const int kg = (kbase + g * 16) >> 4;
      wlo[g] = __ldg(reinterpret_cast<const uint4*>(w + (kg * 64 + col) * 8));
      whi[g] =
          __ldg(reinterpret_cast<const uint4*>(w + (kg * 64 + 32 + col) * 8));
    }
  }
  __shared__ float red[WARPS][8][32];
  __shared__ bool last;
  for (int grp = 0; grp < groups_m; ++grp) {
    const int first_row = grp * 8;
    const int gm = min(8, total_m - first_row);
    const half* xg = x + first_row * KD;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int g = 0; g < G; ++g) {
      const int k = kbase + g * 16;
      uint4 a = make_uint4(0, 0, 0, 0), b = a;
      if (r < gm) {
        a = __ldg(reinterpret_cast<const uint4*>(xg + r * KD + k));
        b = __ldg(reinterpret_cast<const uint4*>(xg + r * KD + k + 8));
      }
      mma(acc, a.x, a.y, wlo[g].x, wlo[g].y);
      mma(acc, a.z, a.w, wlo[g].z, wlo[g].w);
      mma(acc, b.x, b.y, whi[g].x, whi[g].y);
      mma(acc, b.z, b.w, whi[g].z, whi[g].w);
    }
    if constexpr (WARPS > 1) {
      if (grp > 0) __syncthreads();
#pragma unroll
      for (int i = 0; i < 8; ++i) red[warp][i][lane] = acc[i];
      __syncthreads();
      if (warp == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float v = red[0][i][lane];
#pragma unroll
          for (int q = 1; q < WARPS; ++q) v += red[q][i][lane];
          acc[i] = v;
        }
      }
    }
    if (warp == 0) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int n = tile * 32 + quad * 8 +
                      ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
        if (row < gm) part[(s * kPageRows + first_row + row) * NP + n] = acc[i];
      }
    }
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    last = atomicAdd(cnt + tile, 1u) == S - 1;
  }
  __syncthreads();
  if (!last) return;
  __threadfence();
  const int rk = pr.rank, p1 = rk ^ 1, p2 = rk ^ 2, p3 = rk ^ 3;
  const bool full_mesh = (pr.ll[p3] != nullptr);
  const uint32_t tag = tag_of(ld_vol(pr.seq) + 1);
  auto gcol = [](int q, int n) { return n < 80 ? q * 80 + n : 320 + n - 80; };
  auto valid = [](int q, int n) { return n < 80 || (q == 3 && n < 84); };
  for (int idx = threadIdx.x; idx < total_m * 32; idx += blockDim.x) {
    const int row = idx >> 5, n = tile * 32 + (idx & 31);
    if (!valid(rk, n)) continue;
    float tot = 0.f;
#pragma unroll
    for (int sp = 0; sp < S; ++sp)
      tot += __ldcg(part + (sp * kPageRows + row) * NP + n);
    half v;
    if (n < 80) {
      const float xx = div_full(tot, 4.0f);
      v = __float2half_rn(fminf(fmaxf(xx * sigm(xx), -65504.f), 65504.f));
    } else {
      v = __float2half_rn(fminf(fmaxf(tot, -65504.f), 65504.f));
    }
    const uint32_t word = pk(v, tag);
    const int o = row * LW + gcol(rk, n);
    pr.ll[rk][o] = word;
    pr.ll[p1][o] = word;
    pr.ll[p2][o] = word;
    if (full_mesh) pr.ll[p3][o] = word;
  }
  if (!full_mesh) {
    // Forward partner r^1's tile to r^2 (it is r^2's diagonal).
    for (int idx = threadIdx.x; idx < total_m * 32; idx += blockDim.x) {
      const int row = idx >> 5, n = tile * 32 + (idx & 31);
      if (!valid(p1, n)) continue;
      const int o = row * LW + gcol(p1, n);
      pr.ll[p2][o] = poll1(pr.ll[rk] + o, tag);
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    cnt[tile] = 0;
    if (atomicAdd(cnt + 3, 1u) == 2u) {
      cnt[3] = 0;
      if (dirty_m) st_vol(dirty_m + page, static_cast<unsigned>(total_m));
      st_vol(pr.seq, ld_vol(pr.seq) + 1);
    }
  }
}

// ---------------------------------------------------------------- up
// 80 CTAs; CTA t owns hidden cols [640r + 8t, +8) for the 4 branches across all
// 8-row groups, keeping wu in registers.
template <int WARPS, bool OPTIMIZED = false>
__global__ void __launch_bounds__(32 * WARPS)
    up3(const uint32_t* __restrict__ ll_lora, const half* __restrict__ wu,
        const half* __restrict__ x, unsigned* __restrict__ cnt,
        unsigned* __restrict__ dirty_m, Peer pr,
        const unsigned* __restrict__ down_seq, half* __restrict__ out,
        half* __restrict__ lora_out, half* __restrict__ inj_out, int total_m) {
  constexpr int GW = 20 / WARPS, SW = 640;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int tile = blockIdx.x;
  const int groups_m = (total_m + 7) / 8;
  const unsigned dseq = ld_vol(down_seq);
  const unsigned useq_next = ld_vol(pr.seq) + 1;
  const unsigned page = useq_next & 1u;
  ll_lora += (dseq & 1u) * kPageRows * LW;
  for (int i = 0; i < 4; ++i)
    if (pr.ll[i]) pr.ll[i] += page * kPageRows * HD;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int branch = (lane >> 2) & 3;
  const int col = branch * 8 + r;
  const int rk = pr.rank, p1 = rk ^ 1, p2 = rk ^ 2, p3 = rk ^ 3;
  const bool full_mesh = (pr.ll[p3] != nullptr);
  const int prev_m =
      dirty_m ? static_cast<int>(ld_vol(dirty_m + page)) : kMaxRows;
  if (total_m < prev_m) {
    const int clean_rows = prev_m - total_m;
    for (int idx = threadIdx.x; idx < clean_rows * 6; idx += blockDim.x) {
      const int peer_sel = idx % 3;
      const int src = (peer_sel == 0) ? p1 : ((peer_sel == 1) ? p2 : p3);
      const int rh = idx / 3;
      const int row = total_m + (rh >> 1), h4 = (rh & 1) * 4;
      *reinterpret_cast<uint4*>(pr.ll[rk] + row * HD + src * SW + tile * 8 +
                                h4) = make_uint4(0, 0, 0, 0);
    }
  }
  const half* w = wu + static_cast<size_t>(tile) * 320 * 32;
  // Issue this CTA's weight loads once; they stay in registers across groups.
  uint4 wlo[GW], whi[GW];
#pragma unroll
  for (int gg = 0; gg < GW; ++gg) {
    const int g = warp * GW + gg;
    wlo[gg] = __ldg(reinterpret_cast<const uint4*>(w + (g * 64 + col) * 8));
    whi[gg] =
        __ldg(reinterpret_cast<const uint4*>(w + (g * 64 + 32 + col) * 8));
  }
  __shared__ __align__(16) half ls[8][320 + (OPTIMIZED ? 8 : 0)];
  __shared__ __align__(16) half tout[8][8];
  __shared__ float red[WARPS > 1 ? WARPS : 1][8][32];
  const uint32_t dtag = tag_of(dseq);
  const uint32_t tag = tag_of(useq_next);
  if (tile == 0) {
    for (int idx = threadIdx.x; idx < total_m * 4; idx += blockDim.x) {
      const int row = idx >> 2, c = idx & 3;
      inj_out[row * 4 + c] =
          __ushort_as_half(poll1(ll_lora + row * LW + 320 + c, dtag) & 0xffff);
    }
  }
  for (int grp = 0; grp < groups_m; ++grp) {
    const int first_row = grp * 8;
    const int gm = min(8, total_m - first_row);
    half xv[8];
    if (warp == 0) {
      const half* xg = x + first_row * KD + branch * HD + rk * SW + tile * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int hh = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
        xv[i] = row < gm ? __ldg(xg + row * KD + hh) : __float2half_rn(0.f);
      }
    }
    if (grp > 0) __syncthreads();
    for (int idx = threadIdx.x; idx < gm * 80; idx += blockDim.x) {
      const int row = idx / 80, c4 = (idx % 80) * 4;
      const uint4 v = poll4(ll_lora + (first_row + row) * LW + c4, dtag);
      ls[row][c4 + 0] = __ushort_as_half(v.x & 0xffff);
      ls[row][c4 + 1] = __ushort_as_half(v.y & 0xffff);
      ls[row][c4 + 2] = __ushort_as_half(v.z & 0xffff);
      ls[row][c4 + 3] = __ushort_as_half(v.w & 0xffff);
    }
    __syncthreads();
    if (tile == 0 && lora_out != nullptr) {
      for (int idx = threadIdx.x; idx < gm * 320; idx += blockDim.x)
        lora_out[first_row * 320 + idx] = ls[idx / 320][idx % 320];
    }
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int gg = 0; gg < GW; ++gg) {
      const int g = warp * GW + gg;
      uint4 a = make_uint4(0, 0, 0, 0), b = a;
      if (r < gm) {
        a = *reinterpret_cast<const uint4*>(&ls[r][g * 16]);
        b = *reinterpret_cast<const uint4*>(&ls[r][g * 16 + 8]);
      }
      mma(acc, a.x, a.y, wlo[gg].x, wlo[gg].y);
      mma(acc, a.z, a.w, wlo[gg].z, wlo[gg].w);
      mma(acc, b.x, b.y, whi[gg].x, whi[gg].y);
      mma(acc, b.z, b.w, whi[gg].z, whi[gg].w);
    }
    if constexpr (WARPS > 1) {
#pragma unroll
      for (int i = 0; i < 8; ++i) red[warp][i][lane] = acc[i];
      __syncthreads();
      if (warp == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float v = red[0][i][lane];
#pragma unroll
          for (int q = 1; q < WARPS; ++q) v += red[q][i][lane];
          acc[i] = v;
        }
      }
    }
    if (warp == 0) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int hh = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
        const float sg = sigm(__half2float(__float2half_rn(acc[i])));
        const float v = __half2float(xv[i]);
        float mixed = 0.f;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const int src = (lane & ~12) | (b << 2);
          mixed = fmaf(__shfl_sync(0xffffffff, sg, src),
                       __shfl_sync(0xffffffff, v, src), mixed);
        }
        if (branch == 0 && row < gm)
          tout[row][hh] = __float2half_rn(div_full(mixed, 4.0f));
      }
    }
    __syncthreads();
    if (threadIdx.x < 2 * gm) {
      const int row = threadIdx.x >> 1, h4 = (threadIdx.x & 1) * 4;
      uint4 wv;
      wv.x = pk(tout[row][h4 + 0], tag);
      wv.y = pk(tout[row][h4 + 1], tag);
      wv.z = pk(tout[row][h4 + 2], tag);
      wv.w = pk(tout[row][h4 + 3], tag);
      const int o = (first_row + row) * HD + rk * SW + tile * 8 + h4;
      *reinterpret_cast<uint4*>(pr.ll[p1] + o) = wv;
      *reinterpret_cast<uint4*>(pr.ll[p2] + o) = wv;
      if (full_mesh) *reinterpret_cast<uint4*>(pr.ll[p3] + o) = wv;
      *reinterpret_cast<uint2*>(out + o) =
          *reinterpret_cast<const uint2*>(&tout[row][h4]);
    }
  }
  if (full_mesh) {
    for (int idx = threadIdx.x; idx < total_m * 6; idx += blockDim.x) {
      const int peer_sel = idx % 3;
      const int src = (peer_sel == 0) ? p1 : ((peer_sel == 1) ? p2 : p3);
      const int rh = idx / 3;
      const int row = rh >> 1, h4 = (rh & 1) * 4;
      const int o = row * HD + src * SW + tile * 8 + h4;
      const uint4 v = poll4(pr.ll[rk] + o, tag);
      half2 h01 = __halves2half2(__ushort_as_half(v.x & 0xffff),
                                 __ushort_as_half(v.y & 0xffff));
      half2 h23 = __halves2half2(__ushort_as_half(v.z & 0xffff),
                                 __ushort_as_half(v.w & 0xffff));
      *reinterpret_cast<uint2*>(out + o) =
          make_uint2(*reinterpret_cast<uint32_t*>(&h01),
                     *reinterpret_cast<uint32_t*>(&h23));
    }
  } else {
    // Forward r^1's tile to r^2, then collect r^1, r^2, r^3 tiles into `out`.
    for (int t = threadIdx.x; t < 2 * total_m; t += blockDim.x) {
      const int row = t >> 1, h4 = (t & 1) * 4;
      const int o = row * HD + p1 * SW + tile * 8 + h4;
      const uint4 v = poll4(pr.ll[rk] + o, tag);
      *reinterpret_cast<uint4*>(pr.ll[p2] + o) = v;
      half2 h01 = __halves2half2(__ushort_as_half(v.x & 0xffff),
                                 __ushort_as_half(v.y & 0xffff));
      half2 h23 = __halves2half2(__ushort_as_half(v.z & 0xffff),
                                 __ushort_as_half(v.w & 0xffff));
      *reinterpret_cast<uint2*>(out + o) =
          make_uint2(*reinterpret_cast<uint32_t*>(&h01),
                     *reinterpret_cast<uint32_t*>(&h23));
    }
    for (int t = threadIdx.x; t < 4 * total_m; t += blockDim.x) {
      const int src = (t & 2) ? p3 : p2;
      const int row = t >> 2, h4 = (t & 1) * 4;
      const int o = row * HD + src * SW + tile * 8 + h4;
      const uint4 v = poll4(pr.ll[rk] + o, tag);
      half2 h01 = __halves2half2(__ushort_as_half(v.x & 0xffff),
                                 __ushort_as_half(v.y & 0xffff));
      half2 h23 = __halves2half2(__ushort_as_half(v.z & 0xffff),
                                 __ushort_as_half(v.w & 0xffff));
      *reinterpret_cast<uint2*>(out + o) =
          make_uint2(*reinterpret_cast<uint32_t*>(&h01),
                     *reinterpret_cast<uint32_t*>(&h23));
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    if (atomicAdd(cnt, 1u) == gridDim.x - 1) {
      __threadfence();
      *cnt = 0;
      if (dirty_m) st_vol(dirty_m + page, static_cast<unsigned>(total_m));
      st_vol(pr.seq, ld_vol(pr.seq) + 1);
    }
  }
}

struct PeerPtrs {
  uint32_t* self;
  uint32_t* p1;
  uint32_t* p2;
  uint32_t* p3;
  unsigned* seq;
  int rank;
};

// ---------------------------------------------------------------- fused
// down+up Stage 1: pure split-K MMA write into `part` across all 80 SMs (3 x S
// x groups_m CTAs x 8 warps), 0 fences / 0 atomics / 8 KB smem.
template <int HD_T, int S, int WARPS, int Groups = 1>
__global__ void __launch_bounds__(32 * WARPS, Groups >= 4 ? 2 : 4)
    down3_part_only(const half* __restrict__ x, const half* __restrict__ wd,
                    float* __restrict__ part, int total_m) {
  constexpr int KD_T = 4 * HD_T, KC = KD_T / S, KW = KC / WARPS, G = KW / 16,
                NP = 96;
  static_assert(KD_T % S == 0 && KC % WARPS == 0 && KW % 16 == 0, "");
  static_assert(WARPS == 8, "down3_part_only expects 8 warps");
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int tile = blockIdx.x, s = blockIdx.y, grp = blockIdx.z;
  const int base_row = grp * (Groups * 8);
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int col = quad * 8 + r;
  const int kbase = s * KC + warp * KW;
  const half* w = wd + static_cast<size_t>(tile) * KD_T * 32;
  float acc[Groups][8] = {};
#pragma unroll
  for (int g = 0; g < G; ++g) {
    const int kg = (kbase + g * 16) >> 4;
    const uint4 wlo = ordered_weight_load(
        reinterpret_cast<const uint4*>(w + (kg * 64 + col) * 8));
    const uint4 whi = ordered_weight_load(
        reinterpret_cast<const uint4*>(w + (kg * 64 + 32 + col) * 8));
    const int k = kbase + g * 16;
#pragma unroll
    for (int p = 0; p < Groups; ++p) {
      const int row = base_row + p * 8 + r;
      uint4 a = make_uint4(0, 0, 0, 0), b = a;
      if (row < total_m) {
        a = __ldg(reinterpret_cast<const uint4*>(
            x + static_cast<size_t>(row) * KD_T + k));
        b = __ldg(reinterpret_cast<const uint4*>(
            x + static_cast<size_t>(row) * KD_T + k + 8));
      }
      mma(acc[p], a.x, a.y, wlo.x, wlo.y);
      mma(acc[p], a.z, a.w, wlo.z, wlo.w);
      mma(acc[p], b.x, b.y, whi.x, whi.y);
      mma(acc[p], b.z, b.w, whi.z, whi.w);
    }
  }
  __shared__ float red[WARPS][8][32];
  const int n = tile * 32 + quad * 8 +
                ((warp & 1) | (((lane >> 1) & 1) << 1) | ((warp >> 2) << 2));
  const int row_in_g = (warp & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
#pragma unroll
  for (int p = 0; p < Groups; ++p) {
    if (p > 0) __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) red[warp][i][lane] = acc[p][i];
    __syncthreads();
    // Warp `warp` reduces element `i = warp` in exact q = 0..7 order.
    float v = red[0][warp][lane];
#pragma unroll
    for (int q = 1; q < WARPS; ++q) v += red[q][warp][lane];
    const int row = base_row + p * 8 + row_in_g;
    if (row < total_m) part[(s * kPageRows + row) * NP + n] = v;
  }
}

// Fast unchunked multi-group Stage 2 for M <= 40 (Groups = 1..5):
// - Scalar PeerPtrs keep STACK = 0 (no local-memory spills).
// - Static shared memory <= 32,000 B (< 32 KB Volta carveout threshold).
// - Single NVLink poll pass across all `total_m` rows, register-resident
//   `acc[Groups][8]` MMA loop, and parallel NVLink `up` push.
template <int HD_T, int LORA_T, int S, int Groups>
__global__ void __launch_bounds__(32 * ((LORA_T == 320) ? 5 : 4))
    up3_fused_groups(const float* __restrict__ part,
                     const half* __restrict__ wu, const half* __restrict__ x,
                     unsigned* __restrict__ up_cnt,
                     unsigned* __restrict__ down_dirty_m,
                     unsigned* __restrict__ up_dirty_m, PeerPtrs down_pr,
                     PeerPtrs up_pr, half* __restrict__ out,
                     half* __restrict__ lora_out, half* __restrict__ inj_out,
                     int total_m) {
  constexpr int KD_T = 4 * HD_T;
  constexpr int LW_T = LORA_T + 16;
  constexpr int LOCAL_LORA = LORA_T / 4;
  constexpr int LORA_Q4 = LORA_T / 4;
  constexpr int SW = HD_T / 4;
  constexpr int UP_TILES = SW / 8;
  constexpr int WARPS = (LORA_T == 320) ? 5 : 4;
  constexpr int UP_THREADS = 32 * WARPS;
  constexpr int GW = (LORA_T / 16) / WARPS;
  constexpr int NP = 96;
  constexpr int kRows = Groups * 8;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int tile = blockIdx.x;

  const unsigned dseq_next = ld_vol(down_pr.seq) + 1u;
  const unsigned dpage = dseq_next & 1u;
  const uint32_t dtag = tag_of(dseq_next);
  const size_t dpage_off = static_cast<size_t>(dpage) * kPageRows * LW_T;
  uint32_t* d_self = down_pr.self + dpage_off;
  uint32_t* d_p1 = down_pr.p1 + dpage_off;
  uint32_t* d_p2 = down_pr.p2 + dpage_off;
  uint32_t* d_p3 = down_pr.p3 ? (down_pr.p3 + dpage_off) : nullptr;

  const unsigned useq_next = ld_vol(up_pr.seq) + 1u;
  const unsigned upage = useq_next & 1u;
  const uint32_t utag = tag_of(useq_next);
  const size_t upage_off = static_cast<size_t>(upage) * kPageRows * HD_T;
  uint32_t* u_self = up_pr.self + upage_off;
  uint32_t* u_p1 = up_pr.p1 + upage_off;
  uint32_t* u_p2 = up_pr.p2 + upage_off;
  uint32_t* u_p3 = up_pr.p3 ? (up_pr.p3 + upage_off) : nullptr;

  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int branch = (lane >> 2) & 3;
  const int col = branch * 8 + r;
  const int rk = up_pr.rank, p1 = rk ^ 1, p2 = rk ^ 2, p3 = rk ^ 3;
  const bool full_mesh = (u_p3 != nullptr && d_p3 != nullptr);

  const int d_prev_m =
      down_dirty_m ? static_cast<int>(ld_vol(down_dirty_m + dpage)) : kMaxRows;
  if (total_m < d_prev_m) {
    const int clean_words = (d_prev_m - total_m) * LW_T;
    for (int i = tile * UP_THREADS + threadIdx.x; i < clean_words;
         i += UP_TILES * UP_THREADS) {
      d_self[total_m * LW_T + i] = 0u;
    }
  }
  const int u_prev_m =
      up_dirty_m ? static_cast<int>(ld_vol(up_dirty_m + upage)) : kMaxRows;
  if (total_m < u_prev_m) {
    const int clean_rows = u_prev_m - total_m;
    for (int idx = threadIdx.x; idx < clean_rows * 6; idx += UP_THREADS) {
      const int peer_sel = idx % 3;
      const int src = (peer_sel == 0) ? p1 : ((peer_sel == 1) ? p2 : p3);
      const int rh = idx / 3;
      const int row = total_m + (rh >> 1), h4 = (rh & 1) * 4;
      *reinterpret_cast<uint4*>(u_self + row * HD_T + src * SW + tile * 8 +
                                h4) = make_uint4(0u, 0u, 0u, 0u);
    }
  }

  // 1. Coalesced warp-per-(row, down_tile) reduction of `part` from L2 cache.
  const int global_warp = tile * WARPS + warp;
  for (int task = global_warp; task < 3 * total_m; task += UP_TILES * WARPS) {
    const int d_tile = task % 3;
    const int row = task / 3;
    const int n = d_tile * 32 + lane;
    const bool valid_col = (n < LOCAL_LORA) || (rk == 3 && n < LOCAL_LORA + 4);
    if (valid_col) {
      float tot = 0.f;
#pragma unroll
      for (int sp = 0; sp < S; ++sp)
        tot += __ldg(part + (sp * kPageRows + row) * NP + n);
      half v;
      if (n < LOCAL_LORA) {
        const float xx = div_full(tot, 4.0f);
        v = __float2half_rn(fminf(fmaxf(xx * sigm(xx), -65504.f), 65504.f));
      } else {
        v = __float2half_rn(fminf(fmaxf(tot, -65504.f), 65504.f));
      }
      const uint32_t word = pk(v, dtag);
      const int gcol =
          (n < LOCAL_LORA) ? (rk * LOCAL_LORA + n) : (LORA_T + n - LOCAL_LORA);
      const int o = row * LW_T + gcol;
      st_vol(d_self + o, word);
      st_vol(d_p1 + o, word);
      st_vol(d_p2 + o, word);
      if (full_mesh) st_vol(d_p3 + o, word);
    }
  }
  if (!full_mesh) {
    for (int task = global_warp; task < 3 * total_m; task += UP_TILES * WARPS) {
      const int d_tile = task % 3;
      const int row = task / 3;
      const int n = d_tile * 32 + lane;
      const bool valid_col =
          (n < LOCAL_LORA) || (p1 == 3 && n < LOCAL_LORA + 4);
      if (valid_col) {
        const int gcol = (n < LOCAL_LORA) ? (p1 * LOCAL_LORA + n)
                                          : (LORA_T + n - LOCAL_LORA);
        const int o = row * LW_T + gcol;
        st_vol(d_p2 + o, poll1(d_self + o, dtag));
      }
    }
  }

  // 2. Overlap `wu` HBM loads while `down` NVLink words are in flight.
  const half* w = wu + static_cast<size_t>(tile) * LORA_T * 32;
  uint4 wlo[GW], whi[GW];
#pragma unroll
  for (int gg = 0; gg < GW; ++gg) {
    const int g = warp * GW + gg;
    wlo[gg] = __ldg(reinterpret_cast<const uint4*>(w + (g * 64 + col) * 8));
    whi[gg] =
        __ldg(reinterpret_cast<const uint4*>(w + (g * 64 + 32 + col) * 8));
  }

  __shared__ __align__(16) half ls[kRows][LORA_T + 8];
  __shared__ __align__(16) half tout[kRows][8];
  __shared__ float red[WARPS][8][32];

  if (tile == 0) {
    for (int idx = threadIdx.x; idx < total_m * 4; idx += UP_THREADS) {
      const int row = idx >> 2, c = idx & 3;
      inj_out[row * 4 + c] = __ushort_as_half(
          poll1(d_self + row * LW_T + LORA_T + c, dtag) & 0xffffu);
    }
  }

  // 3. Poll all `total_m` rows of `ll_lora` in one pass.
  for (int idx = threadIdx.x; idx < total_m * LORA_Q4; idx += UP_THREADS) {
    const int r_loc = idx / LORA_Q4, c4 = (idx % LORA_Q4) * 4;
    const uint4 v = poll4(d_self + r_loc * LW_T + c4, dtag);
    const half2 h01 = __halves2half2(__ushort_as_half(v.x & 0xffffu),
                                     __ushort_as_half(v.y & 0xffffu));
    const half2 h23 = __halves2half2(__ushort_as_half(v.z & 0xffffu),
                                     __ushort_as_half(v.w & 0xffffu));
    *reinterpret_cast<uint2*>(&ls[r_loc][c4]) =
        make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                   *reinterpret_cast<const uint32_t*>(&h23));
  }
  __syncthreads();
  if (tile == 0 && lora_out != nullptr) {
    for (int idx = threadIdx.x; idx < total_m * LORA_T; idx += UP_THREADS) {
      lora_out[idx] = ls[idx / LORA_T][idx % LORA_T];
    }
  }

  // 4. Compute all `Groups` MMA tiles in registers without inner barriers.
  float acc[Groups][8] = {};
#pragma unroll
  for (int gg = 0; gg < GW; ++gg) {
    const int g = warp * GW + gg;
#pragma unroll
    for (int grp = 0; grp < Groups; ++grp) {
      const int row_idx = grp * 8 + r;
      uint4 a = make_uint4(0, 0, 0, 0), b = a;
      if (row_idx < total_m) {
        a = *reinterpret_cast<const uint4*>(&ls[row_idx][g * 16]);
        b = *reinterpret_cast<const uint4*>(&ls[row_idx][g * 16 + 8]);
      }
      mma(acc[grp], a.x, a.y, wlo[gg].x, wlo[gg].y);
      mma(acc[grp], a.z, a.w, wlo[gg].z, wlo[gg].w);
      mma(acc[grp], b.x, b.y, whi[gg].x, whi[gg].y);
      mma(acc[grp], b.z, b.w, whi[gg].z, whi[gg].w);
    }
  }

#pragma unroll
  for (int grp = 0; grp < Groups; ++grp) {
    if (grp > 0) __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) red[warp][i][lane] = acc[grp][i];
    __syncthreads();
    if (warp < 4) {
      const int first_row = grp * 8;
      const int gm = min(8, total_m - first_row);
      const half* xg =
          x + first_row * KD_T + branch * HD_T + rk * SW + tile * 8;
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int i = warp * 2 + sub;
        const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int hh = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
        const half xv =
            row < gm ? __ldg(xg + row * KD_T + hh) : __float2half_rn(0.f);
        float v_acc = red[0][i][lane];
#pragma unroll
        for (int q = 1; q < WARPS; ++q) v_acc += red[q][i][lane];
        const float sg = sigm(__half2float(__float2half_rn(v_acc)));
        const float vf = __half2float(xv);
        float mixed = 0.f;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const int src = (lane & ~12) | (b << 2);
          mixed = fmaf(__shfl_sync(0xffffffff, sg, src),
                       __shfl_sync(0xffffffff, vf, src), mixed);
        }
        if (branch == 0 && row < gm)
          tout[first_row + row][hh] = __float2half_rn(div_full(mixed, 4.0f));
      }
    }
  }
  __syncthreads();

  // Push all `total_m * 2` uint4 packets over NVLink across all threads!
  for (int idx = threadIdx.x; idx < total_m * 2; idx += UP_THREADS) {
    const int row = idx >> 1, h4 = (idx & 1) * 4;
    uint4 wv;
    wv.x = pk(tout[row][h4 + 0], utag);
    wv.y = pk(tout[row][h4 + 1], utag);
    wv.z = pk(tout[row][h4 + 2], utag);
    wv.w = pk(tout[row][h4 + 3], utag);
    const int o = row * HD_T + rk * SW + tile * 8 + h4;
    st_vol4(u_p1 + o, wv);
    st_vol4(u_p2 + o, wv);
    if (full_mesh) st_vol4(u_p3 + o, wv);
    *reinterpret_cast<uint2*>(out + o) =
        *reinterpret_cast<const uint2*>(&tout[row][h4]);
  }

  // 5. Collect peer `up` shards into `out`.
  if (full_mesh) {
    for (int idx = threadIdx.x; idx < total_m * 6; idx += UP_THREADS) {
      const int peer_sel = idx % 3;
      const int src = (peer_sel == 0) ? p1 : ((peer_sel == 1) ? p2 : p3);
      const int rh = idx / 3;
      const int row = rh >> 1, h4 = (rh & 1) * 4;
      const int o = row * HD_T + src * SW + tile * 8 + h4;
      const uint4 v = poll4(u_self + o, utag);
      half2 h01 = __halves2half2(__ushort_as_half(v.x & 0xffffu),
                                 __ushort_as_half(v.y & 0xffffu));
      half2 h23 = __halves2half2(__ushort_as_half(v.z & 0xffffu),
                                 __ushort_as_half(v.w & 0xffffu));
      *reinterpret_cast<uint2*>(out + o) =
          make_uint2(*reinterpret_cast<uint32_t*>(&h01),
                     *reinterpret_cast<uint32_t*>(&h23));
    }
  } else {
    for (int t = threadIdx.x; t < 2 * total_m; t += UP_THREADS) {
      const int row = t >> 1, h4 = (t & 1) * 4;
      const int o = row * HD_T + p1 * SW + tile * 8 + h4;
      const uint4 v = poll4(u_self + o, utag);
      st_vol4(u_p2 + o, v);
      half2 h01 = __halves2half2(__ushort_as_half(v.x & 0xffffu),
                                 __ushort_as_half(v.y & 0xffffu));
      half2 h23 = __halves2half2(__ushort_as_half(v.z & 0xffffu),
                                 __ushort_as_half(v.w & 0xffffu));
      *reinterpret_cast<uint2*>(out + o) =
          make_uint2(*reinterpret_cast<uint32_t*>(&h01),
                     *reinterpret_cast<uint32_t*>(&h23));
    }
    for (int t = threadIdx.x; t < 4 * total_m; t += UP_THREADS) {
      const int src = (t & 2) ? p3 : p2;
      const int row = t >> 2, h4 = (t & 1) * 4;
      const int o = row * HD_T + src * SW + tile * 8 + h4;
      const uint4 v = poll4(u_self + o, utag);
      half2 h01 = __halves2half2(__ushort_as_half(v.x & 0xffffu),
                                 __ushort_as_half(v.y & 0xffffu));
      half2 h23 = __halves2half2(__ushort_as_half(v.z & 0xffffu),
                                 __ushort_as_half(v.w & 0xffffu));
      *reinterpret_cast<uint2*>(out + o) =
          make_uint2(*reinterpret_cast<uint32_t*>(&h01),
                     *reinterpret_cast<uint32_t*>(&h23));
    }
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    if (atomicAdd(up_cnt, 1u) == gridDim.x - 1) {
      __threadfence();
      *up_cnt = 0u;
      if (down_dirty_m)
        st_vol(down_dirty_m + dpage, static_cast<unsigned>(total_m));
      st_vol(down_pr.seq, dseq_next);
      if (up_dirty_m)
        st_vol(up_dirty_m + upage, static_cast<unsigned>(total_m));
      st_vol(up_pr.seq, useq_next);
    }
  }
}

// Per-group cooperative polling state for up3_fused_tiled (H=2048, LORA=256):
// Only tiles 0..3 poll `d_self` (64x fewer uncached volatile reads), unpack
// into L2-hot `g_up3_tiled_lora_h` (4 KB/group), then all 64 tiles bulk-load
// via L2-cached 16B `uint4` loads.
static __device__ unsigned g_up3_tiled_grp_done[2][8];
static __device__ __align__(16) half g_up3_tiled_lora_h[2][kPageRows][256];

// Row-block tiled Stage 2 for 9 <= M <= 64: grid = dim3(UP_TILES, groups_m).
// Each CTA processes one 8-row group (`blockIdx.y`) and one 8-col up tile
// (`blockIdx.x`), unions `ls` and `red` into 4.4 KB smem (8+ CTAs/SM ->
// 100% co-resident up to M=64 on 80 SMs), eliminates `acc[Groups][8]` register
// spills, and cuts per-CTA volatile polling by `groups_m`x.
template <int HD_T, int LORA_T, int S>
__global__ void __launch_bounds__(32 * ((LORA_T == 320) ? 5 : 4),
                                  (LORA_T == 320) ? 6 : 8)
    up3_fused_tiled(const float* __restrict__ part, const half* __restrict__ wu,
                    const half* __restrict__ x, unsigned* __restrict__ up_cnt,
                    unsigned* __restrict__ down_dirty_m,
                    unsigned* __restrict__ up_dirty_m, PeerPtrs down_pr,
                    PeerPtrs up_pr, half* __restrict__ out,
                    half* __restrict__ lora_out, half* __restrict__ inj_out,
                    int total_m) {
  constexpr int KD_T = 4 * HD_T;
  constexpr int LW_T = LORA_T + 16;
  constexpr int LOCAL_LORA = LORA_T / 4;
  constexpr int LORA_Q4 = LORA_T / 4;
  constexpr int SW = HD_T / 4;
  constexpr int UP_TILES = SW / 8;
  constexpr int WARPS = (LORA_T == 320) ? 5 : 4;
  constexpr int UP_THREADS = 32 * WARPS;
  constexpr int GW = (LORA_T / 16) / WARPS;
  constexpr int NP = 96;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int tile = blockIdx.x;
  const int grp = blockIdx.y;
  const int first_row = grp * 8;
  const int gm = min(8, total_m - first_row);

  const unsigned dseq_next = ld_vol(down_pr.seq) + 1u;
  const unsigned dpage = dseq_next & 1u;
  const uint32_t dtag = tag_of(dseq_next);
  const size_t dpage_off = static_cast<size_t>(dpage) * kPageRows * LW_T;
  uint32_t* d_self = down_pr.self + dpage_off;
  uint32_t* d_p1 = down_pr.p1 + dpage_off;
  uint32_t* d_p2 = down_pr.p2 + dpage_off;
  uint32_t* d_p3 = down_pr.p3 ? (down_pr.p3 + dpage_off) : nullptr;

  const unsigned useq_next = ld_vol(up_pr.seq) + 1u;
  const unsigned upage = useq_next & 1u;
  const uint32_t utag = tag_of(useq_next);
  const size_t upage_off = static_cast<size_t>(upage) * kPageRows * HD_T;
  uint32_t* u_self = up_pr.self + upage_off;
  uint32_t* u_p1 = up_pr.p1 + upage_off;
  uint32_t* u_p2 = up_pr.p2 + upage_off;
  uint32_t* u_p3 = up_pr.p3 ? (up_pr.p3 + upage_off) : nullptr;

  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int branch = (lane >> 2) & 3;
  const int col = branch * 8 + r;
  const int rk = up_pr.rank, p1 = rk ^ 1, p2 = rk ^ 2, p3 = rk ^ 3;
  const bool full_mesh = (u_p3 != nullptr && d_p3 != nullptr);

  if (grp == 0) {
    const int d_prev_m = down_dirty_m
                             ? static_cast<int>(ld_vol(down_dirty_m + dpage))
                             : kMaxRows;
    if (total_m < d_prev_m) {
      const int clean_words = (d_prev_m - total_m) * LW_T;
      for (int i = tile * UP_THREADS + threadIdx.x; i < clean_words;
           i += UP_TILES * UP_THREADS) {
        d_self[total_m * LW_T + i] = 0u;
      }
    }
    const int u_prev_m =
        up_dirty_m ? static_cast<int>(ld_vol(up_dirty_m + upage)) : kMaxRows;
    if (total_m < u_prev_m) {
      const int clean_rows = u_prev_m - total_m;
      for (int idx = threadIdx.x; idx < clean_rows * 6; idx += UP_THREADS) {
        const int peer_sel = idx % 3;
        const int src = (peer_sel == 0) ? p1 : ((peer_sel == 1) ? p2 : p3);
        const int rh = idx / 3;
        const int row = total_m + (rh >> 1), h4 = (rh & 1) * 4;
        *reinterpret_cast<uint4*>(u_self + row * HD_T + src * SW + tile * 8 +
                                  h4) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }

  // 1. Reduce this group's `part` rows and push `down` NVLink words.
  //    Each group has at most 3*8 = 24 tasks across UP_TILES*WARPS >= 256
  //    warps, so every task completes in a single parallel wave.
  const int grp_warp = tile * WARPS + warp;
  if (grp_warp < 3 * gm) {
    const int d_tile = grp_warp % 3;
    const int row = first_row + grp_warp / 3;
    const int n = d_tile * 32 + lane;
    const bool valid_col = (n < LOCAL_LORA) || (rk == 3 && n < LOCAL_LORA + 4);
    if (valid_col) {
      float tot = 0.f;
#pragma unroll
      for (int sp = 0; sp < S; ++sp)
        tot += __ldg(part + (sp * kPageRows + row) * NP + n);
      half v;
      if (n < LOCAL_LORA) {
        const float xx = div_full(tot, 4.0f);
        v = __float2half_rn(fminf(fmaxf(xx * sigm(xx), -65504.f), 65504.f));
      } else {
        v = __float2half_rn(fminf(fmaxf(tot, -65504.f), 65504.f));
      }
      const uint32_t word = pk(v, dtag);
      const int gcol =
          (n < LOCAL_LORA) ? (rk * LOCAL_LORA + n) : (LORA_T + n - LOCAL_LORA);
      const int o = row * LW_T + gcol;
      st_vol(d_self + o, word);
      st_vol(d_p1 + o, word);
      st_vol(d_p2 + o, word);
      if (full_mesh) st_vol(d_p3 + o, word);
    }
    if (!full_mesh) {
      const bool fwd_valid =
          (n < LOCAL_LORA) || (p1 == 3 && n < LOCAL_LORA + 4);
      if (fwd_valid) {
        const int gcol = (n < LOCAL_LORA) ? (p1 * LOCAL_LORA + n)
                                          : (LORA_T + n - LOCAL_LORA);
        const int o = row * LW_T + gcol;
        st_vol(d_p2 + o, poll1(d_self + o, dtag));
      }
    }
  }

  // 2. Overlap `wu` L2/HBM loads while `down` NVLink words are in flight.
  const half* w = wu + static_cast<size_t>(tile) * LORA_T * 32;
  uint4 wlo[GW], whi[GW];
#pragma unroll
  for (int gg = 0; gg < GW; ++gg) {
    const int g = warp * GW + gg;
    wlo[gg] = __ldg(reinterpret_cast<const uint4*>(w + (g * 64 + col) * 8));
    whi[gg] =
        __ldg(reinterpret_cast<const uint4*>(w + (g * 64 + 32 + col) * 8));
  }

  // Union `ls` and `red` (non-overlapping lifetimes) -> ~4.4 KB smem/CTA.
  __shared__ union {
    __align__(16) half ls[8][LORA_T + 8];
    float red[WARPS][8][32];
  } sm;
  __shared__ __align__(16) half tout[8][8];

  if (tile == 0) {
    for (int idx = threadIdx.x; idx < gm * 4; idx += UP_THREADS) {
      const int r_loc = idx >> 2, c = idx & 3;
      inj_out[(first_row + r_loc) * 4 + c] = __ushort_as_half(
          poll1(d_self + (first_row + r_loc) * LW_T + LORA_T + c, dtag) &
          0xffffu);
    }
  }

  // 3. Cooperative 4-CTA poll of `d_self` into L2-hot `g_up3_tiled_lora_h`,
  //    followed by L2-cached 16B bulk load by all 64 CTAs (64x fewer volatile
  //    polls).
  if (tile < 4) {
    const int idx = tile * UP_THREADS + threadIdx.x;
    if (idx < gm * LORA_Q4) {
      const int r_loc = idx / LORA_Q4, c4 = (idx % LORA_Q4) * 4;
      const uint4 v = poll4(d_self + (first_row + r_loc) * LW_T + c4, dtag);
      const half2 h01 = __halves2half2(__ushort_as_half(v.x & 0xffffu),
                                       __ushort_as_half(v.y & 0xffffu));
      const half2 h23 = __halves2half2(__ushort_as_half(v.z & 0xffffu),
                                       __ushort_as_half(v.w & 0xffffu));
      const uint2 packed = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                                      *reinterpret_cast<const uint32_t*>(&h23));
      *reinterpret_cast<uint2*>(
          &g_up3_tiled_lora_h[dpage][first_row + r_loc][c4]) = packed;
      if (lora_out != nullptr) {
        *reinterpret_cast<uint2*>(lora_out + (first_row + r_loc) * LORA_T +
                                  c4) = packed;
      }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
      atomicAdd(&g_up3_tiled_grp_done[dpage][grp], 1u);
    }
  }
  if (threadIdx.x == 0) {
    const long long t0 = clock64();
    while (ld_vol(&g_up3_tiled_grp_done[dpage][grp]) < 4u) {
      if (clock64() - t0 > 45000000000LL) __trap();
    }
    __threadfence();
  }
  __syncthreads();

  constexpr int LORA_Q8 = LORA_T / 8;
  for (int idx = threadIdx.x; idx < gm * LORA_Q8; idx += UP_THREADS) {
    const int r_loc = idx / LORA_Q8, c8 = (idx % LORA_Q8) * 8;
    *reinterpret_cast<uint4*>(&sm.ls[r_loc][c8]) =
        __ldcg(reinterpret_cast<const uint4*>(
            &g_up3_tiled_lora_h[dpage][first_row + r_loc][c8]));
  }
  __syncthreads();

  // 4. Single-group MMA (8 floats, zero register spills).
  float acc[8] = {};
#pragma unroll
  for (int gg = 0; gg < GW; ++gg) {
    const int g = warp * GW + gg;
    uint4 a = make_uint4(0, 0, 0, 0), b = a;
    if (r < gm) {
      a = *reinterpret_cast<const uint4*>(&sm.ls[r][g * 16]);
      b = *reinterpret_cast<const uint4*>(&sm.ls[r][g * 16 + 8]);
    }
    mma(acc, a.x, a.y, wlo[gg].x, wlo[gg].y);
    mma(acc, a.z, a.w, wlo[gg].z, wlo[gg].w);
    mma(acc, b.x, b.y, whi[gg].x, whi[gg].y);
    mma(acc, b.z, b.w, whi[gg].z, whi[gg].w);
  }
  __syncthreads();  // Finish reading `sm.ls` before reusing union as `sm.red`.
#pragma unroll
  for (int i = 0; i < 8; ++i) sm.red[warp][i][lane] = acc[i];
  __syncthreads();
  if (warp < 4) {
    const half* xg = x + first_row * KD_T + branch * HD_T + rk * SW + tile * 8;
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int i = warp * 2 + sub;
      const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int hh = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      const half xv =
          row < gm ? __ldg(xg + row * KD_T + hh) : __float2half_rn(0.f);
      float v_acc = sm.red[0][i][lane];
#pragma unroll
      for (int q = 1; q < WARPS; ++q) v_acc += sm.red[q][i][lane];
      const float sg = sigm(__half2float(__float2half_rn(v_acc)));
      const float vf = __half2float(xv);
      float mixed = 0.f;
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const int src = (lane & ~12) | (b << 2);
        mixed = fmaf(__shfl_sync(0xffffffff, sg, src),
                     __shfl_sync(0xffffffff, vf, src), mixed);
      }
      if (branch == 0 && row < gm)
        tout[row][hh] = __float2half_rn(div_full(mixed, 4.0f));
    }
  }
  __syncthreads();

  // 5. Push this group's `gm * 2` uint4 packets over NVLink.
  if (threadIdx.x < gm * 2) {
    const int r_loc = threadIdx.x >> 1, h4 = (threadIdx.x & 1) * 4;
    uint4 wv;
    wv.x = pk(tout[r_loc][h4 + 0], utag);
    wv.y = pk(tout[r_loc][h4 + 1], utag);
    wv.z = pk(tout[r_loc][h4 + 2], utag);
    wv.w = pk(tout[r_loc][h4 + 3], utag);
    const int o = (first_row + r_loc) * HD_T + rk * SW + tile * 8 + h4;
    st_vol4(u_p1 + o, wv);
    st_vol4(u_p2 + o, wv);
    if (full_mesh) st_vol4(u_p3 + o, wv);
    *reinterpret_cast<uint2*>(out + o) =
        *reinterpret_cast<const uint2*>(&tout[r_loc][h4]);
  }

  // 6. Collect peer `up` shards for this group into `out`.
  if (full_mesh) {
    if (threadIdx.x < gm * 6) {
      const int idx = threadIdx.x;
      const int peer_sel = idx % 3;
      const int src = (peer_sel == 0) ? p1 : ((peer_sel == 1) ? p2 : p3);
      const int rh = idx / 3;
      const int row = first_row + (rh >> 1), h4 = (rh & 1) * 4;
      const int o = row * HD_T + src * SW + tile * 8 + h4;
      const uint4 v = poll4(u_self + o, utag);
      half2 h01 = __halves2half2(__ushort_as_half(v.x & 0xffffu),
                                 __ushort_as_half(v.y & 0xffffu));
      half2 h23 = __halves2half2(__ushort_as_half(v.z & 0xffffu),
                                 __ushort_as_half(v.w & 0xffffu));
      *reinterpret_cast<uint2*>(out + o) =
          make_uint2(*reinterpret_cast<uint32_t*>(&h01),
                     *reinterpret_cast<uint32_t*>(&h23));
    }
  } else {
    if (threadIdx.x < gm * 2) {
      const int r_loc = threadIdx.x >> 1, h4 = (threadIdx.x & 1) * 4;
      const int o = (first_row + r_loc) * HD_T + p1 * SW + tile * 8 + h4;
      const uint4 v = poll4(u_self + o, utag);
      st_vol4(u_p2 + o, v);
      half2 h01 = __halves2half2(__ushort_as_half(v.x & 0xffffu),
                                 __ushort_as_half(v.y & 0xffffu));
      half2 h23 = __halves2half2(__ushort_as_half(v.z & 0xffffu),
                                 __ushort_as_half(v.w & 0xffffu));
      *reinterpret_cast<uint2*>(out + o) =
          make_uint2(*reinterpret_cast<uint32_t*>(&h01),
                     *reinterpret_cast<uint32_t*>(&h23));
    }
    if (threadIdx.x < gm * 4) {
      const int t = threadIdx.x;
      const int src = (t & 2) ? p3 : p2;
      const int row = first_row + (t >> 2), h4 = (t & 1) * 4;
      const int o = row * HD_T + src * SW + tile * 8 + h4;
      const uint4 v = poll4(u_self + o, utag);
      half2 h01 = __halves2half2(__ushort_as_half(v.x & 0xffffu),
                                 __ushort_as_half(v.y & 0xffffu));
      half2 h23 = __halves2half2(__ushort_as_half(v.z & 0xffffu),
                                 __ushort_as_half(v.w & 0xffffu));
      *reinterpret_cast<uint2*>(out + o) =
          make_uint2(*reinterpret_cast<uint32_t*>(&h01),
                     *reinterpret_cast<uint32_t*>(&h23));
    }
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned total_ctas = gridDim.x * gridDim.y;
    if (atomicAdd(up_cnt, 1u) == total_ctas - 1u) {
      for (unsigned g = 0; g < gridDim.y; ++g) {
        g_up3_tiled_grp_done[dpage][g] = 0u;
      }
      __threadfence();
      *up_cnt = 0u;
      if (down_dirty_m)
        st_vol(down_dirty_m + dpage, static_cast<unsigned>(total_m));
      st_vol(down_pr.seq, dseq_next);
      if (up_dirty_m)
        st_vol(up_dirty_m + upage, static_cast<unsigned>(total_m));
      st_vol(up_pr.seq, useq_next);
    }
  }
}

// Fallback chunked Stage 2 for 41 <= M <= 64.
template <int HD_T, int LORA_T, int S>
__global__ void __launch_bounds__(32 * ((LORA_T == 320) ? 5 : 4))
    up3_fused(const float* __restrict__ part, const half* __restrict__ wu,
              const half* __restrict__ x, unsigned* __restrict__ up_cnt,
              unsigned* __restrict__ down_dirty_m,
              unsigned* __restrict__ up_dirty_m, PeerPtrs down_pr,
              PeerPtrs up_pr, half* __restrict__ out,
              half* __restrict__ lora_out, half* __restrict__ inj_out,
              int total_m) {
  constexpr int KD_T = 4 * HD_T;
  constexpr int LW_T = LORA_T + 16;
  constexpr int LOCAL_LORA = LORA_T / 4;
  constexpr int LORA_Q4 = LORA_T / 4;
  constexpr int SW = HD_T / 4;
  constexpr int UP_TILES = SW / 8;
  constexpr int WARPS = (LORA_T == 320) ? 5 : 4;
  constexpr int UP_THREADS = 32 * WARPS;
  constexpr int GW = (LORA_T / 16) / WARPS;
  constexpr int NP = 96;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int tile = blockIdx.x;

  const unsigned dseq_next = ld_vol(down_pr.seq) + 1u;
  const unsigned dpage = dseq_next & 1u;
  const uint32_t dtag = tag_of(dseq_next);
  const size_t dpage_off = static_cast<size_t>(dpage) * kPageRows * LW_T;
  uint32_t* d_self = down_pr.self + dpage_off;
  uint32_t* d_p1 = down_pr.p1 + dpage_off;
  uint32_t* d_p2 = down_pr.p2 + dpage_off;
  uint32_t* d_p3 = down_pr.p3 ? (down_pr.p3 + dpage_off) : nullptr;

  const unsigned useq_next = ld_vol(up_pr.seq) + 1u;
  const unsigned upage = useq_next & 1u;
  const uint32_t utag = tag_of(useq_next);
  const size_t upage_off = static_cast<size_t>(upage) * kPageRows * HD_T;
  uint32_t* u_self = up_pr.self + upage_off;
  uint32_t* u_p1 = up_pr.p1 + upage_off;
  uint32_t* u_p2 = up_pr.p2 + upage_off;
  uint32_t* u_p3 = up_pr.p3 ? (up_pr.p3 + upage_off) : nullptr;

  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int branch = (lane >> 2) & 3;
  const int col = branch * 8 + r;
  const int rk = up_pr.rank, p1 = rk ^ 1, p2 = rk ^ 2, p3 = rk ^ 3;
  const bool full_mesh = (u_p3 != nullptr && d_p3 != nullptr);

  const int d_prev_m =
      down_dirty_m ? static_cast<int>(ld_vol(down_dirty_m + dpage)) : kMaxRows;
  if (total_m < d_prev_m) {
    const int clean_words = (d_prev_m - total_m) * LW_T;
    for (int i = tile * UP_THREADS + threadIdx.x; i < clean_words;
         i += UP_TILES * UP_THREADS) {
      d_self[total_m * LW_T + i] = 0u;
    }
  }
  const int u_prev_m =
      up_dirty_m ? static_cast<int>(ld_vol(up_dirty_m + upage)) : kMaxRows;
  if (total_m < u_prev_m) {
    const int clean_rows = u_prev_m - total_m;
    for (int idx = threadIdx.x; idx < clean_rows * 6; idx += UP_THREADS) {
      const int peer_sel = idx % 3;
      const int src = (peer_sel == 0) ? p1 : ((peer_sel == 1) ? p2 : p3);
      const int rh = idx / 3;
      const int row = total_m + (rh >> 1), h4 = (rh & 1) * 4;
      *reinterpret_cast<uint4*>(u_self + row * HD_T + src * SW + tile * 8 +
                                h4) = make_uint4(0u, 0u, 0u, 0u);
    }
  }

  const int global_warp = tile * WARPS + warp;
  for (int task = global_warp; task < 3 * total_m; task += UP_TILES * WARPS) {
    const int d_tile = task % 3;
    const int row = task / 3;
    const int n = d_tile * 32 + lane;
    const bool valid_col = (n < LOCAL_LORA) || (rk == 3 && n < LOCAL_LORA + 4);
    if (valid_col) {
      float tot = 0.f;
#pragma unroll
      for (int sp = 0; sp < S; ++sp)
        tot += __ldg(part + (sp * kPageRows + row) * NP + n);
      half v;
      if (n < LOCAL_LORA) {
        const float xx = div_full(tot, 4.0f);
        v = __float2half_rn(fminf(fmaxf(xx * sigm(xx), -65504.f), 65504.f));
      } else {
        v = __float2half_rn(fminf(fmaxf(tot, -65504.f), 65504.f));
      }
      const uint32_t word = pk(v, dtag);
      const int gcol =
          (n < LOCAL_LORA) ? (rk * LOCAL_LORA + n) : (LORA_T + n - LOCAL_LORA);
      const int o = row * LW_T + gcol;
      st_vol(d_self + o, word);
      st_vol(d_p1 + o, word);
      st_vol(d_p2 + o, word);
      if (full_mesh) st_vol(d_p3 + o, word);
    }
  }
  if (!full_mesh) {
    for (int task = global_warp; task < 3 * total_m; task += UP_TILES * WARPS) {
      const int d_tile = task % 3;
      const int row = task / 3;
      const int n = d_tile * 32 + lane;
      const bool valid_col =
          (n < LOCAL_LORA) || (p1 == 3 && n < LOCAL_LORA + 4);
      if (valid_col) {
        const int gcol = (n < LOCAL_LORA) ? (p1 * LOCAL_LORA + n)
                                          : (LORA_T + n - LOCAL_LORA);
        const int o = row * LW_T + gcol;
        st_vol(d_p2 + o, poll1(d_self + o, dtag));
      }
    }
  }

  const half* w = wu + static_cast<size_t>(tile) * LORA_T * 32;
  uint4 wlo[GW], whi[GW];
#pragma unroll
  for (int gg = 0; gg < GW; ++gg) {
    const int g = warp * GW + gg;
    wlo[gg] = __ldg(reinterpret_cast<const uint4*>(w + (g * 64 + col) * 8));
    whi[gg] =
        __ldg(reinterpret_cast<const uint4*>(w + (g * 64 + 32 + col) * 8));
  }

  constexpr int kChunkRows = 32;
  constexpr int kChunkGroups = 4;
  __shared__ __align__(16) half ls[kChunkRows][LORA_T + 8];
  __shared__ __align__(16) half tout[kChunkRows][8];
  __shared__ float red[WARPS][8][32];

  const uint32_t* ll_lora = d_self;
  if (tile == 0) {
    for (int idx = threadIdx.x; idx < total_m * 4; idx += UP_THREADS) {
      const int row = idx >> 2, c = idx & 3;
      inj_out[row * 4 + c] = __ushort_as_half(
          poll1(ll_lora + row * LW_T + LORA_T + c, dtag) & 0xffffu);
    }
  }

  for (int chunk_base = 0; chunk_base < total_m; chunk_base += kChunkRows) {
    const int chunk_m = min(kChunkRows, total_m - chunk_base);
    if (chunk_base > 0) __syncthreads();
    for (int idx = threadIdx.x; idx < chunk_m * LORA_Q4; idx += UP_THREADS) {
      const int r_loc = idx / LORA_Q4, c4 = (idx % LORA_Q4) * 4;
      const uint4 v = poll4(ll_lora + (chunk_base + r_loc) * LW_T + c4, dtag);
      const half2 h01 = __halves2half2(__ushort_as_half(v.x & 0xffffu),
                                       __ushort_as_half(v.y & 0xffffu));
      const half2 h23 = __halves2half2(__ushort_as_half(v.z & 0xffffu),
                                       __ushort_as_half(v.w & 0xffffu));
      *reinterpret_cast<uint2*>(&ls[r_loc][c4]) =
          make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                     *reinterpret_cast<const uint32_t*>(&h23));
    }
    __syncthreads();
    if (tile == 0 && lora_out != nullptr) {
      for (int idx = threadIdx.x; idx < chunk_m * LORA_T; idx += UP_THREADS) {
        lora_out[chunk_base * LORA_T + idx] = ls[idx / LORA_T][idx % LORA_T];
      }
    }

    // Compute all 4 groups (32 rows) of this chunk in registers without inner
    // barriers, matching up3_fused_groups, then push all chunk_m*2 uint4
    // NVLink packets in parallel across all UP_THREADS threads.
    float acc[kChunkGroups][8] = {};
#pragma unroll
    for (int gg = 0; gg < GW; ++gg) {
      const int g = warp * GW + gg;
#pragma unroll
      for (int grp = 0; grp < kChunkGroups; ++grp) {
        const int local_row = grp * 8 + r;
        uint4 a = make_uint4(0, 0, 0, 0), b = a;
        if (local_row < chunk_m) {
          a = *reinterpret_cast<const uint4*>(&ls[local_row][g * 16]);
          b = *reinterpret_cast<const uint4*>(&ls[local_row][g * 16 + 8]);
        }
        mma(acc[grp], a.x, a.y, wlo[gg].x, wlo[gg].y);
        mma(acc[grp], a.z, a.w, wlo[gg].z, wlo[gg].w);
        mma(acc[grp], b.x, b.y, whi[gg].x, whi[gg].y);
        mma(acc[grp], b.z, b.w, whi[gg].z, whi[gg].w);
      }
    }

#pragma unroll
    for (int grp = 0; grp < kChunkGroups; ++grp) {
      const int local_first = grp * 8;
      if (local_first >= chunk_m) break;
      if (grp > 0) __syncthreads();
#pragma unroll
      for (int i = 0; i < 8; ++i) red[warp][i][lane] = acc[grp][i];
      __syncthreads();
      if (warp < 4) {
        const int first_row = chunk_base + local_first;
        const int gm = min(8, total_m - first_row);
        const half* xg =
            x + first_row * KD_T + branch * HD_T + rk * SW + tile * 8;
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int i = warp * 2 + sub;
          const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
          const int hh = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
          const half xv =
              row < gm ? __ldg(xg + row * KD_T + hh) : __float2half_rn(0.f);
          float v_acc = red[0][i][lane];
#pragma unroll
          for (int q = 1; q < WARPS; ++q) v_acc += red[q][i][lane];
          const float sg = sigm(__half2float(__float2half_rn(v_acc)));
          const float vf = __half2float(xv);
          float mixed = 0.f;
#pragma unroll
          for (int b = 0; b < 4; ++b) {
            const int src = (lane & ~12) | (b << 2);
            mixed = fmaf(__shfl_sync(0xffffffff, sg, src),
                         __shfl_sync(0xffffffff, vf, src), mixed);
          }
          if (branch == 0 && row < gm)
            tout[local_first + row][hh] =
                __float2half_rn(div_full(mixed, 4.0f));
        }
      }
    }
    __syncthreads();

    for (int idx = threadIdx.x; idx < chunk_m * 2; idx += UP_THREADS) {
      const int r_loc = idx >> 1, h4 = (idx & 1) * 4;
      uint4 wv;
      wv.x = pk(tout[r_loc][h4 + 0], utag);
      wv.y = pk(tout[r_loc][h4 + 1], utag);
      wv.z = pk(tout[r_loc][h4 + 2], utag);
      wv.w = pk(tout[r_loc][h4 + 3], utag);
      const int o = (chunk_base + r_loc) * HD_T + rk * SW + tile * 8 + h4;
      st_vol4(u_p1 + o, wv);
      st_vol4(u_p2 + o, wv);
      if (full_mesh) st_vol4(u_p3 + o, wv);
      *reinterpret_cast<uint2*>(out + o) =
          *reinterpret_cast<const uint2*>(&tout[r_loc][h4]);
    }
  }

  // 5. Collect peer `up` shards into `out`.
  if (full_mesh) {
    for (int idx = threadIdx.x; idx < total_m * 6; idx += UP_THREADS) {
      const int peer_sel = idx % 3;
      const int src = (peer_sel == 0) ? p1 : ((peer_sel == 1) ? p2 : p3);
      const int rh = idx / 3;
      const int row = rh >> 1, h4 = (rh & 1) * 4;
      const int o = row * HD_T + src * SW + tile * 8 + h4;
      const uint4 v = poll4(u_self + o, utag);
      half2 h01 = __halves2half2(__ushort_as_half(v.x & 0xffffu),
                                 __ushort_as_half(v.y & 0xffffu));
      half2 h23 = __halves2half2(__ushort_as_half(v.z & 0xffffu),
                                 __ushort_as_half(v.w & 0xffffu));
      *reinterpret_cast<uint2*>(out + o) =
          make_uint2(*reinterpret_cast<uint32_t*>(&h01),
                     *reinterpret_cast<uint32_t*>(&h23));
    }
  } else {
    for (int t = threadIdx.x; t < 2 * total_m; t += UP_THREADS) {
      const int row = t >> 1, h4 = (t & 1) * 4;
      const int o = row * HD_T + p1 * SW + tile * 8 + h4;
      const uint4 v = poll4(u_self + o, utag);
      st_vol4(u_p2 + o, v);
      half2 h01 = __halves2half2(__ushort_as_half(v.x & 0xffffu),
                                 __ushort_as_half(v.y & 0xffffu));
      half2 h23 = __halves2half2(__ushort_as_half(v.z & 0xffffu),
                                 __ushort_as_half(v.w & 0xffffu));
      *reinterpret_cast<uint2*>(out + o) =
          make_uint2(*reinterpret_cast<uint32_t*>(&h01),
                     *reinterpret_cast<uint32_t*>(&h23));
    }
    for (int t = threadIdx.x; t < 4 * total_m; t += UP_THREADS) {
      const int src = (t & 2) ? p3 : p2;
      const int row = t >> 2, h4 = (t & 1) * 4;
      const int o = row * HD_T + src * SW + tile * 8 + h4;
      const uint4 v = poll4(u_self + o, utag);
      half2 h01 = __halves2half2(__ushort_as_half(v.x & 0xffffu),
                                 __ushort_as_half(v.y & 0xffffu));
      half2 h23 = __halves2half2(__ushort_as_half(v.z & 0xffffu),
                                 __ushort_as_half(v.w & 0xffffu));
      *reinterpret_cast<uint2*>(out + o) =
          make_uint2(*reinterpret_cast<uint32_t*>(&h01),
                     *reinterpret_cast<uint32_t*>(&h23));
    }
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    if (atomicAdd(up_cnt, 1u) == gridDim.x - 1) {
      __threadfence();
      *up_cnt = 0u;
      if (down_dirty_m)
        st_vol(down_dirty_m + dpage, static_cast<unsigned>(total_m));
      st_vol(down_pr.seq, dseq_next);
      if (up_dirty_m)
        st_vol(up_dirty_m + upage, static_cast<unsigned>(total_m));
      st_vol(up_pr.seq, useq_next);
    }
  }
}

Peer make_peer(const std::vector<int64_t>& ll, torch::Tensor seq,
               int64_t rank) {
  Peer p;
  for (int i = 0; i < 4; ++i) p.ll[i] = reinterpret_cast<uint32_t*>(ll[i]);
  p.seq = reinterpret_cast<unsigned*>(seq.data_ptr<int>());
  p.rank = static_cast<int>(rank);
  return p;
}

PeerPtrs make_peer_ptrs(const std::vector<int64_t>& ll, torch::Tensor seq,
                        int64_t rank) {
  const int rk = static_cast<int>(rank);
  PeerPtrs p;
  p.self = reinterpret_cast<uint32_t*>(ll[rk]);
  p.p1 = reinterpret_cast<uint32_t*>(ll[rk ^ 1]);
  p.p2 = reinterpret_cast<uint32_t*>(ll[rk ^ 2]);
  p.p3 = reinterpret_cast<uint32_t*>(ll[rk ^ 3]);
  p.seq = reinterpret_cast<unsigned*>(seq.data_ptr<int>());
  p.rank = rk;
  return p;
}

struct PhysOrder4 {
  int v[4];
};

// TILES CTAs x 128 threads: fuse el [M, SW] + hl [M, 4, SW] + TP4 LL AllGather
// -> out [M, KD_T] with physical-rank column placement b*HD_T + phys[l]*SW + c.
template <int HD_T>
__global__ void __launch_bounds__(128)
    fc_add_all_gather_kernel(half* __restrict__ out,
                             const half* __restrict__ el,
                             const half* __restrict__ hl,
                             unsigned* __restrict__ cnt,
                             unsigned* __restrict__ dirty_m, Peer pr,
                             PhysOrder4 phys, int total_m) {
  constexpr int KD_T = 4 * HD_T;
  constexpr int SW = HD_T / 4;
  constexpr int TILES = SW / 8;
  const int tid = threadIdx.x;
  const int tile = blockIdx.x;  // 0..TILES-1, owns cols [tile*8, tile*8 + 8)
  const unsigned next_seq = ld_vol(pr.seq) + 1u;
  const unsigned page = next_seq & 1u;
  const size_t page_off = static_cast<size_t>(page) * kPageRows * KD_T;
  for (int i = 0; i < 4; ++i) {
    if (pr.ll[i]) pr.ll[i] += page_off;
  }
  const int rk = pr.rank, p1 = rk ^ 1, p2 = rk ^ 2, p3 = rk ^ 3;
  const bool full_mesh = (pr.ll[p3] != nullptr);
  const int prev_m = static_cast<int>(ld_vol(dirty_m + page));
  if (total_m < prev_m) {
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const int clean_rows = prev_m - total_m;
    for (int idx = tid; idx < clean_rows * 24; idx += 128) {
      const int peer_sel = idx % 3;
      const int src = (peer_sel == 0) ? p1 : ((peer_sel == 1) ? p2 : p3);
      const int rem = idx / 3;
      const int row = total_m + (rem >> 3);
      const int b = (rem >> 1) & 3;
      const int h4 = (rem & 1) * 4;
      const size_t o = static_cast<size_t>(row) * KD_T + b * HD_T +
                       phys.v[src] * SW + tile * 8 + h4;
      st_vol4(pr.ll[rk] + o, zero4);
    }
  }

  const uint32_t tag = tag_of(next_seq);
  const int phys_self = phys.v[rk];
  for (int idx = tid; idx < total_m * 8; idx += 128) {
    const int row = idx >> 3;
    const int b = (idx >> 1) & 3;
    const int h4 = (idx & 1) * 4;
    const int c = tile * 8 + h4;
    const uint2 ev =
        *reinterpret_cast<const uint2*>(el + static_cast<size_t>(row) * SW + c);
    const uint2 hv = *reinterpret_cast<const uint2*>(
        hl + static_cast<size_t>(row * 4 + b) * SW + c);
    const half2 s01 = __hadd2(*reinterpret_cast<const half2*>(&ev.x),
                              *reinterpret_cast<const half2*>(&hv.x));
    const half2 s23 = __hadd2(*reinterpret_cast<const half2*>(&ev.y),
                              *reinterpret_cast<const half2*>(&hv.y));
    uint4 wv;
    wv.x = pk(__low2half(s01), tag);
    wv.y = pk(__high2half(s01), tag);
    wv.z = pk(__low2half(s23), tag);
    wv.w = pk(__high2half(s23), tag);
    const size_t o =
        static_cast<size_t>(row) * KD_T + b * HD_T + phys_self * SW + c;
    st_vol4(pr.ll[p1] + o, wv);
    st_vol4(pr.ll[p2] + o, wv);
    if (full_mesh) st_vol4(pr.ll[p3] + o, wv);
    *reinterpret_cast<uint2*>(out + o) =
        make_uint2(*reinterpret_cast<const uint32_t*>(&s01),
                   *reinterpret_cast<const uint32_t*>(&s23));
  }

  if (full_mesh) {
    for (int idx = tid; idx < total_m * 24; idx += 128) {
      const int peer_sel = idx % 3;
      const int src = (peer_sel == 0) ? p1 : ((peer_sel == 1) ? p2 : p3);
      const int rem = idx / 3;
      const int row = rem >> 3;
      const int b = (rem >> 1) & 3;
      const int h4 = (rem & 1) * 4;
      const size_t o = static_cast<size_t>(row) * KD_T + b * HD_T +
                       phys.v[src] * SW + tile * 8 + h4;
      const uint4 v = poll4(pr.ll[rk] + o, tag);
      const half2 h01 = __halves2half2(__ushort_as_half(v.x & 0xffffu),
                                       __ushort_as_half(v.y & 0xffffu));
      const half2 h23 = __halves2half2(__ushort_as_half(v.z & 0xffffu),
                                       __ushort_as_half(v.w & 0xffffu));
      *reinterpret_cast<uint2*>(out + o) =
          make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                     *reinterpret_cast<const uint32_t*>(&h23));
    }
  } else {
    for (int idx = tid; idx < total_m * 8; idx += 128) {
      const int row = idx >> 3;
      const int b = (idx >> 1) & 3;
      const int h4 = (idx & 1) * 4;
      const size_t o = static_cast<size_t>(row) * KD_T + b * HD_T +
                       phys.v[p1] * SW + tile * 8 + h4;
      const uint4 v = poll4(pr.ll[rk] + o, tag);
      st_vol4(pr.ll[p2] + o, v);
      const half2 h01 = __halves2half2(__ushort_as_half(v.x & 0xffffu),
                                       __ushort_as_half(v.y & 0xffffu));
      const half2 h23 = __halves2half2(__ushort_as_half(v.z & 0xffffu),
                                       __ushort_as_half(v.w & 0xffffu));
      *reinterpret_cast<uint2*>(out + o) =
          make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                     *reinterpret_cast<const uint32_t*>(&h23));
    }
    for (int idx = tid; idx < total_m * 16; idx += 128) {
      const int src = (idx & 1) ? p3 : p2;
      const int rem = idx >> 1;
      const int row = rem >> 3;
      const int b = (rem >> 1) & 3;
      const int h4 = (rem & 1) * 4;
      const size_t o = static_cast<size_t>(row) * KD_T + b * HD_T +
                       phys.v[src] * SW + tile * 8 + h4;
      const uint4 v = poll4(pr.ll[rk] + o, tag);
      const half2 h01 = __halves2half2(__ushort_as_half(v.x & 0xffffu),
                                       __ushort_as_half(v.y & 0xffffu));
      const half2 h23 = __halves2half2(__ushort_as_half(v.z & 0xffffu),
                                       __ushort_as_half(v.w & 0xffffu));
      *reinterpret_cast<uint2*>(out + o) =
          make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                     *reinterpret_cast<const uint32_t*>(&h23));
    }
  }

  __syncthreads();
  if (tid == 0) {
    if (atomicAdd(cnt, 1u) == static_cast<unsigned>(TILES - 1)) {
      __threadfence();
      *cnt = 0u;
      st_vol(dirty_m + page, static_cast<unsigned>(total_m));
      st_vol(pr.seq, next_seq);
    }
  }
}

struct ArPeerPtrs {
  uint32_t* self;
  uint32_t* p1;
  uint32_t* p2;
  uint32_t* p3;
};

__device__ __forceinline__ float ar_rank_sum(float v_self, uint32_t u1,
                                             uint32_t u2, uint32_t u3, int rk) {
  const float x1 = __half2float(__ushort_as_half(u1 & 0xffffu));
  const float x2 = __half2float(__ushort_as_half(u2 & 0xffffu));
  const float x3 = __half2float(__ushort_as_half(u3 & 0xffffu));
  const float near_s = (rk & 1) ? (x1 + v_self) : (v_self + x1);
  const float far_s = (rk & 1) ? (x3 + x2) : (x2 + x3);
  const float sum = (rk & 2) ? (far_s + near_s) : (near_s + far_s);
  return __half2float(__float2half_rn(fminf(fmaxf(sum, -65504.f), 65504.f)));
}

// 1 CTA per row, HD_T/4 threads (KPT = 4): full-mesh TP4 LL (16-bit tag | FP16)
// AllReduce + FP32 deterministic rank-order sum + hc_combine + optional
// GroupedGemmaRMSNorm in a single launch. Scalar ArPeerPtrs keep STACK = 0.
template <int HD_T, bool WITH_NORM>
__global__ void __launch_bounds__(HD_T / 4) allreduce_combine_norm_kernel(
    half* __restrict__ res_out, half* __restrict__ norm_out,
    const half* __restrict__ p0, const half* __restrict__ p1_in,
    const half* __restrict__ res, const half* __restrict__ inj,
    const half* __restrict__ nw, int nw_full, float eps,
    unsigned* __restrict__ cnt, unsigned* __restrict__ dirty_m,
    unsigned* __restrict__ seq, ArPeerPtrs peers, int rk, int total_m) {
  constexpr int KD_T = 4 * HD_T;
  constexpr int THREADS = HD_T / 4;
  constexpr int WARPS = THREADS / 32;
  constexpr int KPT = 4;

  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int col0 = tid * KPT;
  const int peer1 = rk ^ 1, peer2 = rk ^ 2, peer3 = rk ^ 3;

  const unsigned next_ep = ld_vol(seq) + 1u;
  const unsigned page = next_ep & 1u;
  const uint32_t tag = tag_of(next_ep);
  const size_t page_words = static_cast<size_t>(page) * 4 * kPageRows * HD_T;
  uint32_t* ar_self = peers.self + page_words;
  uint32_t* ar_p1 = peers.p1 + page_words;
  uint32_t* ar_p2 = peers.p2 + page_words;
  uint32_t* ar_p3 = peers.p3 + page_words;

  const int prev_m = static_cast<int>(ld_vol(dirty_m + page));
  if (total_m < prev_m) {
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    for (int clean_r = total_m + row; clean_r < prev_m; clean_r += total_m) {
      st_vol4(ar_self +
                  static_cast<size_t>(peer1 * kPageRows + clean_r) * HD_T +
                  col0,
              zero4);
      st_vol4(ar_self +
                  static_cast<size_t>(peer2 * kPageRows + clean_r) * HD_T +
                  col0,
              zero4);
      st_vol4(ar_self +
                  static_cast<size_t>(peer3 * kPageRows + clean_r) * HD_T +
                  col0,
              zero4);
    }
  }

  // 1. Load local partials and push 4 tagged FP16 words (1 uint4) per peer.
  const uint2 p0_vec = __ldg(reinterpret_cast<const uint2*>(
      p0 + static_cast<size_t>(row) * HD_T + col0));
  const half* p0_h = reinterpret_cast<const half*>(&p0_vec);
  half loc_h0, loc_h1, loc_h2, loc_h3;
  float v0, v1, v2, v3;
  if (p1_in != nullptr) {
    const uint2 p1_vec = __ldg(reinterpret_cast<const uint2*>(
        p1_in + static_cast<size_t>(row) * HD_T + col0));
    const half* p1_h = reinterpret_cast<const half*>(&p1_vec);
    loc_h0 = __float2half_rn(
        fminf(fmaxf(__half2float(p0_h[0]) + __half2float(p1_h[0]), -65504.f),
              65504.f));
    loc_h1 = __float2half_rn(
        fminf(fmaxf(__half2float(p0_h[1]) + __half2float(p1_h[1]), -65504.f),
              65504.f));
    loc_h2 = __float2half_rn(
        fminf(fmaxf(__half2float(p0_h[2]) + __half2float(p1_h[2]), -65504.f),
              65504.f));
    loc_h3 = __float2half_rn(
        fminf(fmaxf(__half2float(p0_h[3]) + __half2float(p1_h[3]), -65504.f),
              65504.f));
  } else {
    loc_h0 = p0_h[0];
    loc_h1 = p0_h[1];
    loc_h2 = p0_h[2];
    loc_h3 = p0_h[3];
  }
  v0 = __half2float(loc_h0);
  v1 = __half2float(loc_h1);
  v2 = __half2float(loc_h2);
  v3 = __half2float(loc_h3);

  uint4 wv;
  wv.x = pk(loc_h0, tag);
  wv.y = pk(loc_h1, tag);
  wv.z = pk(loc_h2, tag);
  wv.w = pk(loc_h3, tag);
  const size_t self_off =
      static_cast<size_t>(rk * kPageRows + row) * HD_T + col0;
  st_vol4(ar_p1 + self_off, wv);
  st_vol4(ar_p2 + self_off, wv);
  st_vol4(ar_p3 + self_off, wv);

  // 2. Overlap local HBM reads of residual, norm weight, and injection while
  //    NVLink writes are in flight.
  uint2 res_vec[4];
  uint2 nw_vec[4];
  float g[4];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    res_vec[s] = __ldg(reinterpret_cast<const uint2*>(
        res + static_cast<size_t>(row) * KD_T + s * HD_T + col0));
    if constexpr (WITH_NORM) {
      nw_vec[s] = __ldg(
          reinterpret_cast<const uint2*>(nw + (nw_full ? s * HD_T : 0) + col0));
    }
    g[s] = 2.0f * sigm(__half2float(__ldg(inj + row * 4 + s)) * 0.25f);
  }
  asm volatile("" ::: "memory");

  // 3. Poll all 3 NVLink peers concurrently (1 uint4 each) and reduce in
  //    deterministic FP32 rank order (rank0 + rank1) + (rank2 + rank3).
  const uint32_t* p1_poll =
      ar_self + static_cast<size_t>(peer1 * kPageRows + row) * HD_T + col0;
  const uint32_t* p2_poll =
      ar_self + static_cast<size_t>(peer2 * kPageRows + row) * HD_T + col0;
  const uint32_t* p3_poll =
      ar_self + static_cast<size_t>(peer3 * kPageRows + row) * HD_T + col0;
  uint4 r1, r2, r3;
  bool ok1 = false, ok2 = false, ok3 = false;
  const long long t0 = clock64();
  do {
    if (!ok1) {
      asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(r1.x), "=r"(r1.y), "=r"(r1.z), "=r"(r1.w)
                   : "l"(p1_poll));
      ok1 = ((r1.x >> 16) == tag && (r1.y >> 16) == tag &&
             (r1.z >> 16) == tag && (r1.w >> 16) == tag);
    }
    if (!ok2) {
      asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(r2.x), "=r"(r2.y), "=r"(r2.z), "=r"(r2.w)
                   : "l"(p2_poll));
      ok2 = ((r2.x >> 16) == tag && (r2.y >> 16) == tag &&
             (r2.z >> 16) == tag && (r2.w >> 16) == tag);
    }
    if (!ok3) {
      asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(r3.x), "=r"(r3.y), "=r"(r3.z), "=r"(r3.w)
                   : "l"(p3_poll));
      ok3 = ((r3.x >> 16) == tag && (r3.y >> 16) == tag &&
             (r3.z >> 16) == tag && (r3.w >> 16) == tag);
    }
    if (clock64() - t0 > 45000000000LL) __trap();
  } while (!(ok1 && ok2 && ok3));

  const float B0 = ar_rank_sum(v0, r1.x, r2.x, r3.x, rk);
  const float B1 = ar_rank_sum(v1, r1.y, r2.y, r3.y, rk);
  const float B2 = ar_rank_sum(v2, r1.z, r2.z, r3.z, rk);
  const float B3 = ar_rank_sum(v3, r1.w, r2.w, r3.w, rk);

  // 4. Combine + optional GroupedGemmaRMSNorm.
  __shared__ float warp_sq[4][WARPS];
  __shared__ float s_rrms[4];
  float o0[4], o1[4], o2[4], o3[4];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const half* rh = reinterpret_cast<const half*>(&res_vec[s]);
    uint2 out_vec;
    half* oh = reinterpret_cast<half*>(&out_vec);
    const half h0 = __float2half_rn(
        fminf(fmaxf(__half2float(rh[0]) + B0 * g[s], -65504.f), 65504.f));
    const half h1 = __float2half_rn(
        fminf(fmaxf(__half2float(rh[1]) + B1 * g[s], -65504.f), 65504.f));
    const half h2 = __float2half_rn(
        fminf(fmaxf(__half2float(rh[2]) + B2 * g[s], -65504.f), 65504.f));
    const half h3 = __float2half_rn(
        fminf(fmaxf(__half2float(rh[3]) + B3 * g[s], -65504.f), 65504.f));
    oh[0] = h0;
    oh[1] = h1;
    oh[2] = h2;
    oh[3] = h3;
    *reinterpret_cast<uint2*>(res_out + static_cast<size_t>(row) * KD_T +
                              s * HD_T + col0) = out_vec;
    if constexpr (WITH_NORM) {
      const float f0 = __half2float(h0);
      const float f1 = __half2float(h1);
      const float f2 = __half2float(h2);
      const float f3 = __half2float(h3);
      o0[s] = f0;
      o1[s] = f1;
      o2[s] = f2;
      o3[s] = f3;
      float sq =
          __fmaf_rn(f3, f3, __fmaf_rn(f2, f2, __fmaf_rn(f1, f1, f0 * f0)));
#pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        sq += __shfl_down_sync(0xffffffffu, sq, off);
      if (lane == 0) warp_sq[s][warp] = sq;
    }
  }

  if constexpr (WITH_NORM) {
    __syncthreads();
    if (tid < 4) {
      float tot = 0.f;
#pragma unroll
      for (int w = 0; w < WARPS; ++w) tot += warp_sq[tid][w];
      s_rrms[tid] = rsqrtf(tot * (1.0f / static_cast<float>(HD_T)) + eps);
    }
    __syncthreads();
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float rrms = s_rrms[s];
      const half* wh = reinterpret_cast<const half*>(&nw_vec[s]);
      uint2 n_vec;
      half* nh = reinterpret_cast<half*>(&n_vec);
      const float y0 = o0[s] * rrms;
      const float y1 = o1[s] * rrms;
      const float y2 = o2[s] * rrms;
      const float y3 = o3[s] * rrms;
      nh[0] = __float2half_rn(__fmaf_rn(y0, __half2float(wh[0]), y0));
      nh[1] = __float2half_rn(__fmaf_rn(y1, __half2float(wh[1]), y1));
      nh[2] = __float2half_rn(__fmaf_rn(y2, __half2float(wh[2]), y2));
      nh[3] = __float2half_rn(__fmaf_rn(y3, __half2float(wh[3]), y3));
      *reinterpret_cast<uint2*>(norm_out + static_cast<size_t>(row) * KD_T +
                                s * HD_T + col0) = n_vec;
    }
  }

  __syncthreads();
  if (tid == 0) {
    if (atomicAdd(cnt, 1u) == static_cast<unsigned>(total_m - 1)) {
      __threadfence();
      *cnt = 0u;
      st_vol(dirty_m + page, static_cast<unsigned>(total_m));
      st_vol(seq, next_ep);
    }
  }
}
}  // namespace

void sm70_hc_ll_fused_down_up_out(
    torch::Tensor x, torch::Tensor wd, torch::Tensor wu, torch::Tensor part,
    torch::Tensor down_cnt, torch::Tensor up_cnt, std::vector<int64_t> down_ll,
    std::vector<int64_t> up_ll, torch::Tensor down_seq, torch::Tensor up_seq,
    int64_t rank, torch::Tensor out, torch::Tensor lora_out,
    torch::Tensor inj_out) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.dim() == 2 &&
                  x.size(0) >= 1 && x.size(0) <= kMaxRows &&
                  (x.size(1) == 10240 || x.size(1) == 8192) &&
                  x.is_contiguous(),
              "HC LL fused down+up requires CUDA FP16 [1..64,10240|8192]");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto* properties = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(properties->major == 7 && properties->minor == 0,
              "SM70 required");
  TORCH_CHECK(down_ll.size() == 4 && up_ll.size() == 4 && rank >= 0 &&
                  rank < 4 && down_ll[rank] && down_ll[rank ^ 1] &&
                  down_ll[rank ^ 2] && up_ll[rank] && up_ll[rank ^ 1] &&
                  up_ll[rank ^ 2],
              "HC LL fused down+up requires local and two direct NVLink peers");
  auto local = [&](const torch::Tensor& t, at::ScalarType dtype) {
    TORCH_CHECK(t.device() == x.device() && t.scalar_type() == dtype &&
                    t.is_contiguous(),
                "HC LL storage dtype/device mismatch");
  };
  local(wd, at::kHalf);
  local(wu, at::kHalf);
  local(part, at::kFloat);
  local(down_cnt, at::kInt);
  local(up_cnt, at::kInt);
  local(down_seq, at::kInt);
  local(up_seq, at::kInt);
  local(out, at::kHalf);
  local(lora_out, at::kHalf);
  local(inj_out, at::kHalf);
  const int M = x.size(0);
  const bool is_h2048 = (x.size(1) == 8192);
  const int64_t hd = is_h2048 ? 2048 : 2560;
  const int64_t lora_dim = is_h2048 ? 256 : 320;
  const int64_t kd_g = is_h2048 ? 512 : 640;
  const int64_t up_tiles = is_h2048 ? 64 : 80;
  const int64_t lora_g = is_h2048 ? 16 : 20;
  const int64_t splits = is_h2048 ? 16 : 20;
  TORCH_CHECK(
      wd.sizes() == at::IntArrayRef({3, kd_g, 2, 32, 8}) &&
          wu.sizes() == at::IntArrayRef({up_tiles, lora_g, 2, 4, 8, 8}) &&
          part.numel() >= splits * kPageRows * 96 && down_cnt.numel() >= 4 &&
          up_cnt.numel() >= 1 && down_seq.numel() == 1 && up_seq.numel() == 1 &&
          out.sizes() == at::IntArrayRef({M, hd}) &&
          (lora_out.numel() == 0 ||
           lora_out.sizes() == at::IntArrayRef({M, lora_dim})) &&
          inj_out.sizes() == at::IntArrayRef({M, 4}),
      "HC LL fused down+up workspace or shape mismatch");
  auto st = at::cuda::getCurrentCUDAStream().stream();
  PeerPtrs dp = make_peer_ptrs(down_ll, down_seq, rank);
  PeerPtrs up = make_peer_ptrs(up_ll, up_seq, rank);
  auto* dc = reinterpret_cast<unsigned*>(down_cnt.data_ptr<int>());
  auto* uc = reinterpret_cast<unsigned*>(up_cnt.data_ptr<int>());
  unsigned* d_dm = (down_cnt.numel() >= 6) ? (dc + 4) : nullptr;
  unsigned* u_dm = (up_cnt.numel() >= 3) ? (uc + 1) : nullptr;
  half* lora_ptr =
      lora_out.numel() ? reinterpret_cast<half*>(lora_out.data_ptr()) : nullptr;
  const int groups_m = (M + 7) / 8;
  auto launch_geometry = [&](auto hd_tag, auto lora_tag, auto s_tag) {
    constexpr int HD_V = decltype(hd_tag)::value;
    constexpr int LORA_V = decltype(lora_tag)::value;
    constexpr int S_V = decltype(s_tag)::value;
    constexpr int UP_T = (HD_V / 4) / 8;
    constexpr int UP_TH = 32 * ((LORA_V == 320) ? 5 : 4);
    const int d_tiles = (HD_V == 2048 && rank != 3) ? 2 : 3;
    if (M <= 8) {
      down3_part_only<HD_V, S_V, 8, 1><<<dim3(d_tiles, S_V, 1), 256, 0, st>>>(
          reinterpret_cast<const half*>(x.data_ptr()),
          reinterpret_cast<const half*>(wd.data_ptr()), part.data_ptr<float>(),
          M);
    } else {
      // Groups=2 (16 rows/CTA, REG=64, 4 CTAs/SM) halves wd traffic while
      // keeping full SM occupancy across M=9..64 without Groups=4 reg bloat.
      down3_part_only<HD_V, S_V, 8, 2>
          <<<dim3(d_tiles, S_V, (M + 15) / 16), 256, 0, st>>>(
              reinterpret_cast<const half*>(x.data_ptr()),
              reinterpret_cast<const half*>(wd.data_ptr()),
              part.data_ptr<float>(), M);
    }
    auto launch_up_groups = [&](auto g_tag) {
      constexpr int G = decltype(g_tag)::value;
      up3_fused_groups<HD_V, LORA_V, S_V, G><<<UP_T, UP_TH, 0, st>>>(
          part.data_ptr<float>(), reinterpret_cast<const half*>(wu.data_ptr()),
          reinterpret_cast<const half*>(x.data_ptr()), uc, d_dm, u_dm, dp, up,
          reinterpret_cast<half*>(out.data_ptr()), lora_ptr,
          reinterpret_cast<half*>(inj_out.data_ptr()), M);
    };
    if (M <= 8) {
      launch_up_groups(std::integral_constant<int, 1>{});
    } else if constexpr (HD_V == 2048) {
      // Single-CTA-per-group d_self poll + parallel 8-row groups avoids
      // 64-CTA volatile L2 contention and sequential 32-row chunking at M=64.
      up3_fused_tiled<HD_V, LORA_V, S_V>
          <<<dim3(UP_T, groups_m), UP_TH, 0, st>>>(
              part.data_ptr<float>(),
              reinterpret_cast<const half*>(wu.data_ptr()),
              reinterpret_cast<const half*>(x.data_ptr()), uc, d_dm, u_dm, dp,
              up, reinterpret_cast<half*>(out.data_ptr()), lora_ptr,
              reinterpret_cast<half*>(inj_out.data_ptr()), M);
    } else if (M <= 16) {
      launch_up_groups(std::integral_constant<int, 2>{});
    } else if (M <= 24) {
      launch_up_groups(std::integral_constant<int, 3>{});
    } else if (M <= 32) {
      launch_up_groups(std::integral_constant<int, 4>{});
    } else if (M <= 40) {
      launch_up_groups(std::integral_constant<int, 5>{});
    } else {
      up3_fused<HD_V, LORA_V, S_V><<<UP_T, UP_TH, 0, st>>>(
          part.data_ptr<float>(), reinterpret_cast<const half*>(wu.data_ptr()),
          reinterpret_cast<const half*>(x.data_ptr()), uc, d_dm, u_dm, dp, up,
          reinterpret_cast<half*>(out.data_ptr()), lora_ptr,
          reinterpret_cast<half*>(inj_out.data_ptr()), M);
    }
  };
  if (is_h2048) {
    launch_geometry(std::integral_constant<int, 2048>{},
                    std::integral_constant<int, 256>{},
                    std::integral_constant<int, 16>{});
  } else {
    launch_geometry(std::integral_constant<int, 2560>{},
                    std::integral_constant<int, 320>{},
                    std::integral_constant<int, 20>{});
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm70_hc_ll_down_out(torch::Tensor x, torch::Tensor wd, torch::Tensor part,
                         torch::Tensor cnt, std::vector<int64_t> ll,
                         torch::Tensor seq, int64_t rank, int64_t variant,
                         bool optimized_loads) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.dim() == 2 &&
                  x.size(0) >= 1 && x.size(0) <= kMaxRows &&
                  x.size(1) == 10240 && x.is_contiguous(),
              "HC LL requires CUDA FP16 [1..64,10240]");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto* properties = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(properties->major == 7 && properties->minor == 0,
              "SM70 required");
  TORCH_CHECK(ll.size() == 4 && rank >= 0 && rank < 4 && ll[rank] &&
                  ll[rank ^ 1] && ll[rank ^ 2],
              "HC LL requires local and two direct NVLink peer pointers");
  auto local = [&](const torch::Tensor& t, at::ScalarType dtype) {
    TORCH_CHECK(t.device() == x.device() && t.scalar_type() == dtype &&
                    t.is_contiguous(),
                "HC LL storage dtype/device mismatch");
  };
  local(cnt, at::kInt);
  local(seq, at::kInt);
  TORCH_CHECK(seq.numel() == 1, "HC LL sequence must have one element");
  const int M = x.size(0);
  local(wd, at::kHalf);
  local(part, at::kFloat);
  TORCH_CHECK(wd.sizes() == at::IntArrayRef({3, 640, 2, 32, 8}) &&
                  part.numel() >= 40 * kPageRows * 96 && cnt.numel() >= 4,
              "HC LL down workspace or weight shape mismatch");
  auto st = at::cuda::getCurrentCUDAStream().stream();
  Peer p = make_peer(ll, seq, rank);
  auto c = reinterpret_cast<unsigned*>(cnt.data_ptr<int>());
  unsigned* dm = (cnt.numel() >= 6) ? (c + 4) : nullptr;
#define D(S, W, O)                                                             \
  down3<S, W, O><<<dim3(3, S), 32 * W, 0, st>>>(                               \
      reinterpret_cast<const half*>(x.data_ptr()),                             \
      reinterpret_cast<const half*>(wd.data_ptr()), part.data_ptr<float>(), c, \
      dm, p, M)
  switch (variant) {
    case 0:
      D(20, 4, false);
      break;
    case 1:
      if (optimized_loads) {
        D(20, 8, true);
      } else {
        D(20, 8, false);
      }
      break;
    case 2:
      D(40, 4, false);
      break;
    case 3:
      D(40, 8, false);
      break;
    case 4:
      D(10, 8, false);
      break;
    case 5:
      D(20, 16, false);
      break;
    case 6:
      D(10, 16, false);
      break;
    default:
      TORCH_CHECK(false);
  }
#undef D
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm70_hc_ll_up_out(int64_t ll_lora, torch::Tensor wu, torch::Tensor x,
                       torch::Tensor cnt, std::vector<int64_t> ll,
                       torch::Tensor seq, torch::Tensor down_seq, int64_t rank,
                       torch::Tensor out, torch::Tensor lora_out,
                       torch::Tensor inj_out, int64_t warps,
                       bool optimized_loads) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.dim() == 2 &&
                  x.size(0) >= 1 && x.size(0) <= kMaxRows &&
                  x.size(1) == 10240 && x.is_contiguous(),
              "HC LL requires CUDA FP16 [1..64,10240]");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto* properties = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(properties->major == 7 && properties->minor == 0,
              "SM70 required");
  TORCH_CHECK(ll.size() == 4 && rank >= 0 && rank < 4 && ll[rank] &&
                  ll[rank ^ 1] && ll[rank ^ 2],
              "HC LL requires local and two direct NVLink peer pointers");
  auto local = [&](const torch::Tensor& t, at::ScalarType dtype) {
    TORCH_CHECK(t.device() == x.device() && t.scalar_type() == dtype &&
                    t.is_contiguous(),
                "HC LL storage dtype/device mismatch");
  };
  local(cnt, at::kInt);
  local(seq, at::kInt);
  TORCH_CHECK(seq.numel() == 1, "HC LL sequence must have one element");
  const int M = x.size(0);
  local(wu, at::kHalf);
  local(down_seq, at::kInt);
  local(out, at::kHalf);
  local(lora_out, at::kHalf);
  local(inj_out, at::kHalf);
  TORCH_CHECK(ll_lora && wu.sizes() == at::IntArrayRef({80, 20, 2, 4, 8, 8}) &&
                  cnt.numel() >= 1 && down_seq.numel() == 1 &&
                  out.sizes() == at::IntArrayRef({M, 2560}) &&
                  (lora_out.numel() == 0 ||
                   lora_out.sizes() == at::IntArrayRef({M, 320})) &&
                  inj_out.sizes() == at::IntArrayRef({M, 4}),
              "HC LL up workspace or shape mismatch");
  auto st = at::cuda::getCurrentCUDAStream().stream();
  Peer p = make_peer(ll, seq, rank);
  auto c = reinterpret_cast<unsigned*>(cnt.data_ptr<int>());
  unsigned* dm = (cnt.numel() >= 3) ? (c + 1) : nullptr;
  half* lora_ptr =
      lora_out.numel() ? reinterpret_cast<half*>(lora_out.data_ptr()) : nullptr;
#define U(W, O)                                                    \
  up3<W, O><<<80, 32 * W, 0, st>>>(                                \
      reinterpret_cast<const uint32_t*>(ll_lora),                  \
      reinterpret_cast<const half*>(wu.data_ptr()),                \
      reinterpret_cast<const half*>(x.data_ptr()), c, dm, p,       \
      reinterpret_cast<const unsigned*>(down_seq.data_ptr<int>()), \
      reinterpret_cast<half*>(out.data_ptr()), lora_ptr,           \
      reinterpret_cast<half*>(inj_out.data_ptr()), M)
  switch (warps) {
    case 4:
      U(4, false);
      break;
    case 5:
      if (optimized_loads) {
        U(5, true);
      } else {
        U(5, false);
      }
      break;
    default:
      TORCH_CHECK(false);
  }
#undef U
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm70_hc_ll_add_all_gather_fc_out(torch::Tensor out, torch::Tensor el,
                                      torch::Tensor hl, torch::Tensor cnt,
                                      torch::Tensor dirty_m,
                                      std::vector<int64_t> ll,
                                      torch::Tensor seq, int64_t rank,
                                      std::vector<int64_t> phys_order) {
  TORCH_CHECK(el.is_cuda() && el.scalar_type() == at::kHalf && el.dim() == 2 &&
                  el.size(0) >= 1 && el.size(0) <= kMaxRows &&
                  (el.size(1) == 640 || el.size(1) == 512) &&
                  el.is_contiguous(),
              "FC LL gather requires CUDA FP16 el [1..64, 640|512]");
  const c10::cuda::CUDAGuard guard(el.device());
  const auto* properties = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(properties->major == 7 && properties->minor == 0,
              "SM70 required");
  const int64_t M = el.size(0);
  const bool is_h2048 = (el.size(1) == 512);
  const int64_t sw = is_h2048 ? 512 : 640;
  const int64_t kd = is_h2048 ? 8192 : 10240;
  TORCH_CHECK(
      hl.device() == el.device() && hl.scalar_type() == at::kHalf &&
          hl.is_contiguous() && hl.sizes() == at::IntArrayRef({M, 4, sw}) &&
          out.device() == el.device() && out.scalar_type() == at::kHalf &&
          out.is_contiguous() && out.sizes() == at::IntArrayRef({M, kd}),
      "FC LL gather tensor shape/dtype mismatch");
  for (const auto& t : {cnt, dirty_m, seq}) {
    TORCH_CHECK(t.device() == el.device() && t.scalar_type() == at::kInt &&
                    t.is_contiguous(),
                "FC LL gather counters must be contiguous int32");
  }
  TORCH_CHECK(cnt.numel() >= 1 && dirty_m.numel() >= 2 && seq.numel() == 1 &&
                  ll.size() == 4 && phys_order.size() == 4 && rank >= 0 &&
                  rank < 4 && ll[rank] && ll[rank ^ 1] && ll[rank ^ 2],
              "FC LL gather invalid peer pointers or rank");
  PhysOrder4 phys{};
  for (int i = 0; i < 4; ++i) {
    TORCH_CHECK(phys_order[i] >= 0 && phys_order[i] < 4,
                "Invalid phys_order entry");
    phys.v[i] = static_cast<int>(phys_order[i]);
  }
  auto st = at::cuda::getCurrentCUDAStream().stream();
  Peer p = make_peer(ll, seq, rank);
  if (is_h2048) {
    fc_add_all_gather_kernel<2048><<<64, 128, 0, st>>>(
        reinterpret_cast<half*>(out.data_ptr()),
        reinterpret_cast<const half*>(el.data_ptr()),
        reinterpret_cast<const half*>(hl.data_ptr()),
        reinterpret_cast<unsigned*>(cnt.data_ptr<int>()),
        reinterpret_cast<unsigned*>(dirty_m.data_ptr<int>()), p, phys,
        static_cast<int>(M));
  } else {
    fc_add_all_gather_kernel<2560><<<80, 128, 0, st>>>(
        reinterpret_cast<half*>(out.data_ptr()),
        reinterpret_cast<const half*>(el.data_ptr()),
        reinterpret_cast<const half*>(hl.data_ptr()),
        reinterpret_cast<unsigned*>(cnt.data_ptr<int>()),
        reinterpret_cast<unsigned*>(dirty_m.data_ptr<int>()), p, phys,
        static_cast<int>(M));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm70_hc_ll_allreduce_combine_norm_out(
    torch::Tensor res_out, torch::Tensor norm_out, torch::Tensor p0,
    torch::Tensor p1, torch::Tensor res, torch::Tensor inj, torch::Tensor nw,
    double eps, torch::Tensor cnt, torch::Tensor dirty_m, torch::Tensor seq,
    std::vector<int64_t> ar_ptrs, int64_t rank) {
  TORCH_CHECK(
      p0.is_cuda() && p0.scalar_type() == at::kHalf && p0.dim() == 2 &&
          p0.size(0) >= 1 && p0.size(0) <= kMaxRows &&
          (p0.size(1) == 2560 || p0.size(1) == 2048) && p0.is_contiguous(),
      "HC LL allreduce_combine_norm requires CUDA FP16 p0 [1..64, 2560|2048]");
  const c10::cuda::CUDAGuard guard(p0.device());
  const auto* properties = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(properties->major == 7 && properties->minor == 0,
              "SM70 required");
  const int64_t M = p0.size(0);
  const bool is_h2048 = (p0.size(1) == 2048);
  const int64_t hd = is_h2048 ? 2048 : 2560;
  const int64_t kd = 4 * hd;
  const bool has_p1 = p1.defined() && p1.numel() > 0;
  const bool with_norm = norm_out.defined() && norm_out.numel() > 0;
  if (has_p1) {
    TORCH_CHECK(p1.device() == p0.device() && p1.scalar_type() == at::kHalf &&
                    p1.is_contiguous() &&
                    p1.sizes() == at::IntArrayRef({M, hd}) &&
                    reinterpret_cast<uintptr_t>(p1.data_ptr()) % 16 == 0,
                "Invalid secondary partial p1");
  }
  for (const auto& t : {res_out, res, inj}) {
    TORCH_CHECK(t.device() == p0.device() && t.scalar_type() == at::kHalf &&
                    t.is_contiguous(),
                "HC LL combine tensors must be contiguous FP16");
  }
  TORCH_CHECK(res_out.sizes() == at::IntArrayRef({M, kd}) &&
                  res.sizes() == at::IntArrayRef({M, kd}) &&
                  inj.sizes() == at::IntArrayRef({M, 4}) &&
                  reinterpret_cast<uintptr_t>(p0.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(res.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(res_out.data_ptr()) % 16 == 0,
              "HC LL combine shape/alignment mismatch");
  int nw_full = 0;
  const half* nw_ptr = nullptr;
  half* norm_ptr = nullptr;
  if (with_norm) {
    TORCH_CHECK(
        norm_out.device() == p0.device() &&
            norm_out.scalar_type() == at::kHalf && norm_out.is_contiguous() &&
            norm_out.sizes() == at::IntArrayRef({M, kd}) &&
            reinterpret_cast<uintptr_t>(norm_out.data_ptr()) % 16 == 0 &&
            nw.device() == p0.device() && nw.scalar_type() == at::kHalf &&
            nw.is_contiguous() && (nw.numel() == hd || nw.numel() == kd) &&
            reinterpret_cast<uintptr_t>(nw.data_ptr()) % 16 == 0,
        "HC LL norm tensor shape/alignment mismatch");
    nw_full = (nw.numel() == kd) ? 1 : 0;
    nw_ptr = reinterpret_cast<const half*>(nw.data_ptr());
    norm_ptr = reinterpret_cast<half*>(norm_out.data_ptr());
  }
  for (const auto& t : {cnt, seq}) {
    TORCH_CHECK(t.device() == p0.device() && t.scalar_type() == at::kInt &&
                    t.is_contiguous() && t.numel() >= 1,
                "HC LL allreduce counters must be contiguous int32");
  }
  TORCH_CHECK(dirty_m.device() == p0.device() &&
                  dirty_m.scalar_type() == at::kInt &&
                  dirty_m.is_contiguous() && dirty_m.numel() >= 2,
              "HC LL allreduce dirty_m must have >= 2 int32 elements");
  TORCH_CHECK(ar_ptrs.size() == 4 && rank >= 0 && rank < 4 && ar_ptrs[0] &&
                  ar_ptrs[1] && ar_ptrs[2] && ar_ptrs[3],
              "HC LL allreduce requires full-mesh 4-rank peer pointers");
  const int rk = static_cast<int>(rank);
  ArPeerPtrs peers{};
  peers.self = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(ar_ptrs[rk]));
  peers.p1 =
      reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(ar_ptrs[rk ^ 1]));
  peers.p2 =
      reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(ar_ptrs[rk ^ 2]));
  peers.p3 =
      reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(ar_ptrs[rk ^ 3]));
  const half* p1_ptr =
      has_p1 ? reinterpret_cast<const half*>(p1.data_ptr()) : nullptr;
  auto st = at::cuda::getCurrentCUDAStream().stream();
  const int m = static_cast<int>(M);
  auto* ro = reinterpret_cast<half*>(res_out.data_ptr());
  const auto* p0_ptr = reinterpret_cast<const half*>(p0.data_ptr());
  const auto* res_ptr = reinterpret_cast<const half*>(res.data_ptr());
  const auto* inj_ptr = reinterpret_cast<const half*>(inj.data_ptr());
  auto* cnt_ptr = reinterpret_cast<unsigned*>(cnt.data_ptr<int>());
  auto* dm_ptr = reinterpret_cast<unsigned*>(dirty_m.data_ptr<int>());
  auto* seq_ptr = reinterpret_cast<unsigned*>(seq.data_ptr<int>());
  const float eps_f = static_cast<float>(eps);
  if (is_h2048) {
    if (with_norm) {
      allreduce_combine_norm_kernel<2048, true><<<m, 512, 0, st>>>(
          ro, norm_ptr, p0_ptr, p1_ptr, res_ptr, inj_ptr, nw_ptr, nw_full,
          eps_f, cnt_ptr, dm_ptr, seq_ptr, peers, rk, m);
    } else {
      allreduce_combine_norm_kernel<2048, false><<<m, 512, 0, st>>>(
          ro, nullptr, p0_ptr, p1_ptr, res_ptr, inj_ptr, nullptr, 0, eps_f,
          cnt_ptr, dm_ptr, seq_ptr, peers, rk, m);
    }
  } else {
    if (with_norm) {
      allreduce_combine_norm_kernel<2560, true><<<m, 640, 0, st>>>(
          ro, norm_ptr, p0_ptr, p1_ptr, res_ptr, inj_ptr, nw_ptr, nw_full,
          eps_f, cnt_ptr, dm_ptr, seq_ptr, peers, rk, m);
    } else {
      allreduce_combine_norm_kernel<2560, false><<<m, 640, 0, st>>>(
          ro, nullptr, p0_ptr, p1_ptr, res_ptr, inj_ptr, nullptr, 0, eps_f,
          cnt_ptr, dm_ptr, seq_ptr, peers, rk, m);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

TORCH_LIBRARY_FRAGMENT(_C, m) {
  m.def(
      "sm70_hc_ll_fused_down_up_out(Tensor x, Tensor wd, Tensor wu, "
      "Tensor(a!) part, Tensor(b!) down_cnt, Tensor(c!) up_cnt, "
      "int[] down_ll, int[] up_ll, Tensor(d!) down_seq, Tensor(e!) up_seq, "
      "int logical_rank, Tensor(f!) out, Tensor(g!) lora_out, "
      "Tensor(h!) inj_out) -> ()");
  m.def(
      "sm70_hc_ll_add_all_gather_fc_out(Tensor(a!) out, Tensor el, Tensor hl, "
      "Tensor(b!) cnt, Tensor(c!) dirty_m, int[] ll_ptrs, Tensor(d!) seq, "
      "int logical_rank, int[] phys_order) -> ()");
  m.def(
      "sm70_hc_ll_allreduce_combine_norm_out(Tensor(a!) res_out, Tensor(b!) "
      "norm_out, Tensor p0, Tensor p1, Tensor res, Tensor inj, Tensor nw, "
      "float eps, Tensor(c!) cnt, Tensor(d!) dirty_m, Tensor(e!) seq, "
      "int[] ar_ptrs, int logical_rank) -> ()");
}

TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("sm70_hc_ll_fused_down_up_out", &sm70_hc_ll_fused_down_up_out);
  m.impl("sm70_hc_ll_add_all_gather_fc_out", &sm70_hc_ll_add_all_gather_fc_out);
  m.impl("sm70_hc_ll_allreduce_combine_norm_out",
         &sm70_hc_ll_allreduce_combine_norm_out);
}
