// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// EXL3 (trellis-coded, mcg or mul1 codebook, K = 2/3/4 bits, and K = 5 in the
// sm80 tile order) routed-expert MoE for SM70. Weights are decoded on the fly
// from the trellis and multiplied with mma.m8n8k4 (fp32 accumulate); nothing is
// dequantized to memory.
//
// Expert id -1 marks a slot this launch must skip (an expert owned by another
// rank under expert parallelism, or held in another K bucket): gemv, pre and mid
// blocks of such a slot exit, and post leaves it out of the sum.
//
// One slot = one (token, routed expert) assignment, s = t * topk + j.
//   pre  : X'[s] = had128(x[t] * suh[e])                                fp16
//   [S, k] gemv : Y'[s] = X'[s] @ T[e] fp32 [S, n] mid  : H'[s] =
//   had128(silu(had128(Yg') * svh_g[e]) *
//                         (had128(Yu') * svh_u[e]) * suh_d[e])           fp16
//                         [S, n]
//   post : out[t] = sum_j w[s] * had128(O'[s]) * svh_d[e]              fp32 [T,
//   k]
// W = diag(suh) H T H diag(svh), H = blockwise Sylvester-128 / sqrt(128).
//
// Trellis layout (exllamav3): int16 [E, k/16, n/16, 16K]; each 16x16 tile is a
// tail-biting 256K-bit stream (uint16 pairs half-swapped, i.e. MSB-first when
// read as little-endian u32), position p's state = the 16 bits ending at bit
// (p + 1) K. The tile order maps positions to tile elements:
//   colmajor: p -> (k = p % 16, n = p / 16). A lane reads 8 consecutive k of
//             one column per run: two runs per tile.
//   sm80    : exllamav3's default (m16n8k16 B-fragment order). Column c's 16
//             values are four runs of 4 positions, 8K bits apart; one
//             m8n8k4 per run, so a lane decodes 4 short runs from 4-6 words.
// Measured on V100 SXM2 (per-rank GLM-5.3 expert shapes), sm80 vs colmajor:
// +4-13% at K = 2, +12-20% at K = 3 in decode and none in grouped prefill at
// K = 3. Both are exact.
//
// All launches are shape-static per slot count and read expert ids on the
// device, so the decode path is CUDA-graph capturable. The grouped variant
// (prefill) decodes each expert once per <= 8 slots routed to it.

#include <torch/all.h>
#include <torch/library.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace {

constexpr int kWarps = 4;      // gemv: warps per block, each a k-slice
constexpr int kPrefetch = 2;   // gemv: double-buffered k-tiles per warp (halves reg pressure on SM70)
constexpr int kGlueWarps = 4;  // glue kernels: one warp per 128-chunk
constexpr int kMaxGridY = 65535;
// Trellis tensors reach these ops in strip-major order: [.., n/32, k/16, 2 tiles, 16K words]
// (exl3.exl3_strip_major_), so a warp streams its 32-column strip sequentially along k.

__device__ __forceinline__ void mma884(float (&d)[8], const uint32_t (&a)[2],
                                       const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
        "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ half2 mcg2(uint32_t s0, uint32_t s1) {
  uint32_t x0 = s0 * 0xCBAC1FEDu, x1 = s1 * 0xCBAC1FEDu;
  asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x0));
  asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x1));
  half2 h0 = *reinterpret_cast<half2*>(&x0);
  half2 h1 = *reinterpret_cast<half2*>(&x1);
  return __hadd2(__lows2half2(h0, h1), __highs2half2(h0, h1));
}

// exllamav3's mul1 codebook (exllamav3_ext/quant/codebook.cuh,
// decode_mul1_product_2): byte sum of state * 0x83DCD12D on top of 0x6400
// (1024.0), then one fp16 fma with 1/147.7 and -10.39.
__device__ __forceinline__ half2 mul1_2(uint32_t s0, uint32_t s1) {
  uint32_t x0 = s0 * 0x83DCD12Du, x1 = s1 * 0x83DCD12Du;
  uint32_t sum0 = __dp4a(x0, 0x01010101u, 0x6400u);
  uint32_t sum1 = __dp4a(x1, 0x01010101u, 0x6400u);
  half2 h = __halves2half2(__ushort_as_half(static_cast<uint16_t>(sum0)),
                           __ushort_as_half(static_cast<uint16_t>(sum1)));
  return __hfma2(h, __half2half2(__ushort_as_half(0x1eee)),
                 __half2half2(__ushort_as_half(0xc931)));
}

constexpr int kCodebookMcg = 0;
constexpr int kCodebookMul1 = 1;

template <int CB>
__device__ __forceinline__ half2 decode2(uint32_t s0, uint32_t s1) {
  if constexpr (CB == kCodebookMul1) {
    return mul1_2(s0, s1);
  } else {
    return mcg2(s0, s1);
  }
}

// N consecutive positions from the window starting at bit o of (wa, wb).
template <int K, int N, int CB>
__device__ __forceinline__ void decode_run(uint32_t wa, uint32_t wb, int o,
                                           uint32_t (&b)[N / 2]) {
  uint64_t v = (static_cast<uint64_t>(wa) << 32) | wb;
  uint32_t st[N];
#pragma unroll
  for (int i = 0; i < N; ++i) {
    st[i] = static_cast<uint32_t>(v >> (48 - o - i * K)) & 0xffffu;
  }
#pragma unroll
  for (int j = 0; j < N / 2; ++j) {
    half2 r = decode2<CB>(st[2 * j], st[2 * j + 1]);
    b[j] = *reinterpret_cast<uint32_t*>(&r);
  }
}

// Lane-constant window geometry for tile t (0/1 within the strip), column c.
// colmajor: runs h = 0, 1 at positions 16c + 8h. sm80: run 0 only (the base);
// runs 1-3 follow at +8K bits each.
template <int K, bool kColMajor>
struct Window {
  static constexpr int kRuns = kColMajor ? 2 : 1;
  int ja[kRuns], jb[kRuns], o[kRuns];
  __device__ __forceinline__ Window(int t, int c) {
    constexpr int kTW = 8 * K, kLB = 256 * K;
#pragma unroll
    for (int r = 0; r < kRuns; ++r) {
      int pos0 = kColMajor ? 16 * c + 8 * r : 32 * (c & 7) + 4 * (c >> 3);
      int s = (((pos0 + 1) * K - 16) % kLB + kLB) % kLB;
      ja[r] = t * kTW + (s >> 5);
      jb[r] = t * kTW + ((s >> 5) + 1) % kTW;
      o[r] = s & 31;
    }
  }
};

// The words of the two-tile block this lane's windows need, loaded directly
// (every lane's words sit in the same 128 B line, so DRAM traffic equals one
// coalesced block read, but each lane can decode as soon as its own loads
// land instead of waiting for a broadcast and shuffles).
template <int K, bool kColMajor>
struct LaneWords {
  static constexpr int kTW = 8 * K;
  static constexpr int kCount = kColMajor ? 4 : ((24 * K) >> 5) + 3;
  uint32_t w[kCount];
  __device__ __forceinline__ void load(const uint32_t* __restrict__ blk,
                                       const Window<K, kColMajor>& win) {
    if constexpr (kColMajor) {
      w[0] = __ldg(blk + win.ja[0]);
      w[1] = __ldg(blk + win.jb[0]);
      w[2] = __ldg(blk + win.ja[1]);
      w[3] = __ldg(blk + win.jb[1]);
    } else {
      const int base = win.ja[0] % kTW, t0 = win.ja[0] - base;
#pragma unroll
      for (int m = 0; m < kCount; ++m) w[m] = __ldg(blk + t0 + (base + m) % kTW);
    }
  }
  __device__ __forceinline__ void zero() {
#pragma unroll
    for (int m = 0; m < kCount; ++m) w[m] = 0;
  }
};

// Strip-major trellis address of k-tile tk for the strip starting at column
// n0: tile pairs of one strip are contiguous along k.
__device__ __forceinline__ const uint32_t* strip_block(
    const uint32_t* __restrict__ tr, int n0, int tk, int ktiles, int kTW) {
  return tr + (static_cast<int64_t>(n0 >> 5) * ktiles + tk) * (2 * kTW);
}

// One 16-row k-tile of this lane's column. xr points at the tile's 16
// activations (row 0 of the m8n8k4 A operand; other rows pass on = false).
template <int K, bool kColMajor, int CB>
__device__ __forceinline__ void tile_mma(float (&d)[8],
                                         const LaneWords<K, kColMajor>& lw,
                                         const Window<K, kColMajor>& win,
                                         const half* __restrict__ xr, bool on) {
  if constexpr (kColMajor) {
    uint32_t bb[2][4];
    decode_run<K, 8, CB>(lw.w[0], lw.w[1], win.o[0], bb[0]);
    decode_run<K, 8, CB>(lw.w[2], lw.w[3], win.o[1], bb[1]);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t b0[2] = {bb[h][0], bb[h][1]}, b1[2] = {bb[h][2], bb[h][3]};
      uint4 xa = on ? *reinterpret_cast<const uint4*>(xr + 8 * h)
                    : make_uint4(0, 0, 0, 0);
      uint32_t a0[2] = {xa.x, xa.y}, a1[2] = {xa.z, xa.w};
      mma884(d, a0, b0);
      mma884(d, a1, b1);
    }
  } else {
    constexpr int kNW = ((24 * K) >> 5) + 3;
    uint4 lo =
        on ? *reinterpret_cast<const uint4*>(xr) : make_uint4(0, 0, 0, 0);
    uint4 hi =
        on ? *reinterpret_cast<const uint4*>(xr + 8) : make_uint4(0, 0, 0, 0);
    const uint32_t xw[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    const int o0 = win.o[0] & 31;
    static_assert(LaneWords<K, kColMajor>::kCount == kNW);
    const uint32_t* w = lw.w;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      // Run u holds rows (2u, 2u+1, 2u+8, 2u+9): A = activation pairs u, u+4.
      constexpr int kStep = 8 * K;
      const int ml = (kStep * u) >> 5, ol = (kStep * u) & 31;
      const int ou = o0 + ol;
      const bool carry = ou >= 32;
      uint32_t b[2];
      decode_run<K, 4, CB>(carry ? w[ml + 1] : w[ml],
                           carry ? w[ml + 2] : w[ml + 1], ou & 31, b);
      uint32_t a[2] = {xw[u], xw[u + 4]};
      mma884(d, a, b);
    }
  }
}

// grid (n / 32, S or 2S), block kWarps warps. Slot s multiplies expert eid[s].
// M = 1: row 0 of the m8n8k4 tile carries the activation.
// Multi-tile MMA: decode one 16x32 trellis tile ONCE, multiply against up to
// MTiles x 8 activation rows using vectorized 128-bit loads.
template <int K, bool kColMajor, int CB, int MTiles>
__device__ __forceinline__ void tile_mma_mt(
    float (&d)[MTiles][8], const LaneWords<K, kColMajor>& lw,
    const Window<K, kColMajor>& win, const half* __restrict__ const (&xr)[MTiles],
    const bool (&on)[MTiles], int active_tiles) {
  if constexpr (kColMajor) {
    uint32_t bb[2][4];
    decode_run<K, 8, CB>(lw.w[0], lw.w[1], win.o[0], bb[0]);
    decode_run<K, 8, CB>(lw.w[2], lw.w[3], win.o[1], bb[1]);
#pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
      if (mt >= active_tiles) break;
      const half* xrm = xr[mt];
      const bool onm = on[mt];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t b0[2] = {bb[h][0], bb[h][1]}, b1[2] = {bb[h][2], bb[h][3]};
        uint4 xa = onm ? *reinterpret_cast<const uint4*>(xrm + 8 * h)
                       : make_uint4(0, 0, 0, 0);
        uint32_t a0[2] = {xa.x, xa.y}, a1[2] = {xa.z, xa.w};
        mma884(d[mt], a0, b0);
        mma884(d[mt], a1, b1);
      }
    }
  } else {
    constexpr int kNW = ((24 * K) >> 5) + 3;
    const int o0 = win.o[0] & 31;
    static_assert(LaneWords<K, kColMajor>::kCount == kNW);
    const uint32_t* w = lw.w;
    uint32_t b[4][2];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      constexpr int kStep = 8 * K;
      const int ml = (kStep * u) >> 5, ol = (kStep * u) & 31;
      const int ou = o0 + ol;
      const bool carry = ou >= 32;
      decode_run<K, 4, CB>(carry ? w[ml + 1] : w[ml],
                           carry ? w[ml + 2] : w[ml + 1], ou & 31, b[u]);
    }
#pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
      if (mt >= active_tiles) break;
      const half* xrm = xr[mt];
      const bool onm = on[mt];
      uint4 lo = onm ? *reinterpret_cast<const uint4*>(xrm) : make_uint4(0, 0, 0, 0);
      uint4 hi = onm ? *reinterpret_cast<const uint4*>(xrm + 8) : make_uint4(0, 0, 0, 0);
      const uint32_t xw[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        uint32_t a[2] = {xw[u], xw[u + 4]};
        mma884(d[mt], a, b[u]);
      }
    }
  }
}

template <int K, bool kColMajor, int CB>
__global__ void __launch_bounds__(kWarps * 32)
    exl3_gemv_kernel(const uint32_t* __restrict__ trellis,
                     const int* __restrict__ eid, const half* __restrict__ x,
                     float* __restrict__ y, int k, int n, int ktiles_per_warp,
                     int64_t expert_words, int S, int ktiles_total,
                     const uint32_t* __restrict__ trellis2,
                     const half* __restrict__ x2, float* __restrict__ y2) {
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int s = blockIdx.y;
  if (s >= S) {  // second projection of a fused gate + up launch
    s -= S;
    trellis = trellis2;
    x = x2;
    y = y2;
  }
  if (eid[s] < 0) return;  // not this launch's expert (whole block)
  int n0 = blockIdx.x * 32;
  int q = (lane >> 2) & 3;
  int nw = 8 * q + (lane >> 4) * 4 + lane % 4;
  int t = nw >> 4, c = nw & 15;
  int row = (lane >> 4) * 4 + lane % 4;
  int tk0 = (static_cast<int>(blockIdx.z) * kWarps + warp) * ktiles_per_warp;
  const uint32_t* tr = trellis + static_cast<int64_t>(eid[s]) * expert_words;
  const half* xr = x + static_cast<int64_t>(s) * k;
  constexpr int kTW = 8 * K;
  Window<K, kColMajor> win(t, c);

  float d[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int it0 = 0; it0 < ktiles_per_warp; it0 += kPrefetch) {
    LaneWords<K, kColMajor> lw[kPrefetch];
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      if (it0 + p < ktiles_per_warp) {
        lw[p].load(strip_block(tr, n0, tk0 + it0 + p, ktiles_total, kTW), win);
      } else {
        lw[p].zero();
      }
    }
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      if (it0 + p >= ktiles_per_warp) break;
      int tk = tk0 + it0 + p;
      tile_mma<K, kColMajor, CB>(d, lw[p], win, xr + tk * 16, row == 0);
    }
  }

  __shared__ float red[kWarps][32];
  if (lane < 16 && !(lane & 1)) {
    red[warp][8 * q + (lane & 2)] = d[0];
    red[warp][8 * q + (lane & 2) + 1] = d[1];
    red[warp][8 * q + 4 + (lane & 2)] = d[4];
    red[warp][8 * q + 4 + (lane & 2) + 1] = d[5];
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    float acc = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) acc += red[w][threadIdx.x];
    const int64_t out_row = static_cast<int64_t>(blockIdx.z) * S + s;
    y[out_row * n + n0 + threadIdx.x] = acc;
  }
}

// Grouped variant (prefill): a group is up to 8 slots routed to the same
// expert; its tiles are decoded once and multiplied against all 8 rows.
// rows[g * 8 + m] = slot or -1. Launches are sized for the worst case; groups
// with rows[g * 8] < 0 exit immediately.
template <int K, bool kColMajor, int CB>
__global__ void __launch_bounds__(kWarps * 32) exl3_gemv_grouped_kernel(
    const uint32_t* __restrict__ trellis, const int* __restrict__ gexp,
    const int* __restrict__ rows, const half* __restrict__ x,
    float* __restrict__ y, int k, int n, int ktiles_per_warp,
    int64_t expert_words, int G, int S, int ktiles_total,
    const uint32_t* __restrict__ trellis2,
    const half* __restrict__ x2, float* __restrict__ y2) {
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int g = blockIdx.y;
  if (g >= G) {
    g -= G;
    trellis = trellis2;
    x = x2;
    y = y2;
  }
  const int* gr = rows + static_cast<int64_t>(g) * 8;
  if (gexp[g] < 0 || gr[0] < 0) return;
  int n0 = blockIdx.x * 32;
  int q = (lane >> 2) & 3;
  int nw = 8 * q + (lane >> 4) * 4 + lane % 4;
  int t = nw >> 4, c = nw & 15;
  int row = (lane >> 4) * 4 + lane % 4;  // A-operand row held by this lane
  int slot = gr[row];
  int tk0 = (static_cast<int>(blockIdx.z) * kWarps + warp) * ktiles_per_warp;
  const uint32_t* tr = trellis + static_cast<int64_t>(gexp[g]) * expert_words;
  const half* xr = x + static_cast<int64_t>(slot < 0 ? 0 : slot) * k;
  constexpr int kTW = 8 * K;
  Window<K, kColMajor> win(t, c);

  float d[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int it0 = 0; it0 < ktiles_per_warp; it0 += kPrefetch) {
    LaneWords<K, kColMajor> lw[kPrefetch];
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      if (it0 + p < ktiles_per_warp) {
        lw[p].load(strip_block(tr, n0, tk0 + it0 + p, ktiles_total, kTW), win);
      } else {
        lw[p].zero();
      }
    }
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      if (it0 + p >= ktiles_per_warp) break;
      int tk = tk0 + it0 + p;
      tile_mma<K, kColMajor, CB>(d, lw[p], win, xr + tk * 16, slot >= 0);
    }
  }

  __shared__ float red[kWarps][8][32];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    red[warp][(lane & 1) + ((i >> 1) & 1) * 2 + (lane >= 16 ? 4 : 0)]
       [8 * q + ((i >> 2) & 1) * 4 + (lane & 2) + (i & 1)] = d[i];
  }
  __syncthreads();
  const int64_t z_off = static_cast<int64_t>(blockIdx.z) * S;
  for (int e = threadIdx.x; e < 256; e += kWarps * 32) {
    int m = e >> 5, nn = e & 31;
    int so = gr[m];
    if (so < 0) continue;
    float acc = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) acc += red[w][m][nn];
    y[(z_off + so) * n + n0 + nn] = acc;
  }
}

// Multi-tile grouped kernel (prefill / large batch): up to 8 * MTiles slots
// share one trellis weight load and decode per k-tile (MTiles = 2 -> M=16, 4 -> M=32).
template <int K, bool kColMajor, int CB, int MTiles>
__global__ void __launch_bounds__(kWarps * 32) exl3_gemm_grouped_mt_kernel(
    const uint32_t* __restrict__ trellis, const int* __restrict__ gexp,
    const int* __restrict__ rows, const half* __restrict__ x,
    float* __restrict__ y, int k, int n, int ktiles_per_warp,
    int64_t expert_words, int G, int S, int ktiles_total,
    const uint32_t* __restrict__ trellis2,
    const half* __restrict__ x2, float* __restrict__ y2) {
  constexpr int kM = 8 * MTiles;
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int g = blockIdx.y;
  if (g >= G) {
    g -= G;
    trellis = trellis2;
    x = x2;
    y = y2;
  }
  const int* gr = rows + static_cast<int64_t>(g) * kM;
  if (gexp[g] < 0 || gr[0] < 0) return;

  int active_tiles = 1;
#pragma unroll
  for (int mt = 1; mt < MTiles; ++mt) {
    if (gr[mt * 8] >= 0) active_tiles = mt + 1;
  }

  int n0 = blockIdx.x * 32;
  int q = (lane >> 2) & 3;
  int nw = 8 * q + (lane >> 4) * 4 + lane % 4;
  int t = nw >> 4, c = nw & 15;
  int row = (lane >> 4) * 4 + lane % 4;
  int tk0 = (static_cast<int>(blockIdx.z) * kWarps + warp) * ktiles_per_warp;
  const uint32_t* tr = trellis + static_cast<int64_t>(gexp[g]) * expert_words;
  constexpr int kTW = 8 * K;
  Window<K, kColMajor> win(t, c);

  const half* xr_base[MTiles];
  bool on[MTiles];
#pragma unroll
  for (int mt = 0; mt < MTiles; ++mt) {
    int slot = (mt < active_tiles) ? gr[mt * 8 + row] : -1;
    on[mt] = slot >= 0;
    xr_base[mt] = x + static_cast<int64_t>(slot < 0 ? 0 : slot) * k;
  }

  float d[MTiles][8];
#pragma unroll
  for (int mt = 0; mt < MTiles; ++mt) {
#pragma unroll
    for (int i = 0; i < 8; ++i) d[mt][i] = 0.f;
  }

  for (int it0 = 0; it0 < ktiles_per_warp; it0 += kPrefetch) {
    LaneWords<K, kColMajor> lw[kPrefetch];
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      if (it0 + p < ktiles_per_warp) {
        lw[p].load(strip_block(tr, n0, tk0 + it0 + p, ktiles_total, kTW), win);
      } else {
        lw[p].zero();
      }
    }
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      if (it0 + p >= ktiles_per_warp) break;
      int tk = tk0 + it0 + p;
      const half* xr_step[MTiles];
#pragma unroll
      for (int mt = 0; mt < MTiles; ++mt) xr_step[mt] = xr_base[mt] + tk * 16;
      tile_mma_mt<K, kColMajor, CB, MTiles>(d, lw[p], win, xr_step, on, active_tiles);
    }
  }

  // Reduce one 8-row subtile at a time to keep shared memory at 4 KB.
  __shared__ float red[kWarps][8][32];
  const int64_t z_off = static_cast<int64_t>(blockIdx.z) * S;
  for (int mt = 0; mt < active_tiles; ++mt) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      red[warp][(lane & 1) + ((i >> 1) & 1) * 2 + (lane >= 16 ? 4 : 0)]
         [8 * q + ((i >> 2) & 1) * 4 + (lane & 2) + (i & 1)] = d[mt][i];
    }
    __syncthreads();
    for (int e = threadIdx.x; e < 256; e += kWarps * 32) {
      int m = e >> 5, nn = e & 31;
      int so = gr[mt * 8 + m];
      if (so < 0) continue;
      float acc = 0.f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) acc += red[w][m][nn];
      y[(z_off + so) * n + n0 + nn] = acc;
    }
    if (mt + 1 < active_tiles) __syncthreads();
  }
}

// Cooperative M-split SMEM grouped kernel (sm80 tile order, ksplit == 1,
// ktiles_total % 4 == 0): 4 warps cooperatively decode 4 consecutive k-tiles
// into 4 KB bank-conflict-free shared memory (uint2 smem_b[4][4][32]), then
// each warp computes its own disjoint 8 * MTilesPerWarp rows via mma884.
// MTilesPerWarp == 1 -> M = 32 (4 warps x 8 rows), MTilesPerWarp == 2 -> M = 64
// (4 warps x 16 rows). Zero stack frame, zero cross-warp K-reduction.
template <int K, int CB, int MTilesPerWarp>
__global__ void __launch_bounds__(kWarps * 32) exl3_gemm_grouped_coop_kernel(
    const uint32_t* __restrict__ trellis, const int* __restrict__ gexp,
    const int* __restrict__ rows, const half* __restrict__ x,
    float* __restrict__ y, int k, int n, int64_t expert_words, int G, int S,
    int ktiles_total, const uint32_t* __restrict__ trellis2,
    const half* __restrict__ x2, float* __restrict__ y2) {
  static_assert(MTilesPerWarp == 1 || MTilesPerWarp == 2);
  constexpr int kM = kWarps * 8 * MTilesPerWarp;
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int g = blockIdx.y;
  if (g >= G) {
    g -= G;
    trellis = trellis2;
    x = x2;
    y = y2;
  }
  const int exp_id = gexp[g];
  if (exp_id < 0) return;
  const int* gr = rows + static_cast<int64_t>(g) * kM;
  if (gr[0] < 0) return;

  const int n0 = blockIdx.x * 32;
  const int q = (lane >> 2) & 3;
  const int nw = 8 * q + (lane >> 4) * 4 + (lane & 3);
  const int t = nw >> 4, c = nw & 15;
  const int row = (lane >> 4) * 4 + (lane & 3);
  const uint32_t* tr = trellis + static_cast<int64_t>(exp_id) * expert_words;
  constexpr int kTW = 8 * K;
  Window<K, false> win(t, c);

  const int warp_row0 = warp * 8 * MTilesPerWarp;
  const int slot0 = gr[warp_row0 + row];
  const bool on0 = slot0 >= 0;
  const half* xr0 = x + static_cast<int64_t>(on0 ? slot0 : 0) * k;

  int slot1 = -1;
  bool on1 = false;
  const half* xr1 = x;
  if constexpr (MTilesPerWarp == 2) {
    slot1 = gr[warp_row0 + 8 + row];
    on1 = slot1 >= 0;
    xr1 = x + static_cast<int64_t>(on1 ? slot1 : 0) * k;
  }

  float d0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float d1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  __shared__ union {
    uint2 b[4][4][32];       // 4096 B: [k-step 0..3][run u 0..3][lane 0..31]
    float out[4][8][32];     // 4096 B: [warp 0..3][m 0..7][n 0..31]
  } smem;

  const int o0 = win.o[0] & 31;
  const bool warp_has_row0 = (gr[warp_row0] >= 0);
  const bool warp_has_row1 =
      (MTilesPerWarp == 2) ? (gr[warp_row0 + 8] >= 0) : false;

  for (int tk = 0; tk < ktiles_total; tk += 4) {
    // Phase 1: 4 warps cooperatively decode 4 consecutive k-tiles into smem.b
    LaneWords<K, false> lw;
    lw.load(strip_block(tr, n0, tk + warp, ktiles_total, kTW), win);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      constexpr int kStep = 8 * K;
      const int ml = (kStep * u) >> 5, ol = (kStep * u) & 31;
      const int ou = o0 + ol;
      const bool carry = ou >= 32;
      uint32_t bv[2];
      decode_run<K, 4, CB>(carry ? lw.w[ml + 1] : lw.w[ml],
                           carry ? lw.w[ml + 2] : lw.w[ml + 1], ou & 31, bv);
      smem.b[warp][u][lane] = make_uint2(bv[0], bv[1]);
    }
    __syncthreads();

    // Phase 2: each warp multiplies its own 8 (or 16) rows across all 4 k-tiles
    if (warp_has_row0) {
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int off = (tk + s) * 16;
        uint4 lo0 = on0 ? *reinterpret_cast<const uint4*>(xr0 + off)
                        : make_uint4(0, 0, 0, 0);
        uint4 hi0 = on0 ? *reinterpret_cast<const uint4*>(xr0 + off + 8)
                        : make_uint4(0, 0, 0, 0);
        const uint32_t xw0[8] = {lo0.x, lo0.y, lo0.z, lo0.w,
                                 hi0.x, hi0.y, hi0.z, hi0.w};
        uint32_t xw1[8];
        if constexpr (MTilesPerWarp == 2) {
          if (warp_has_row1) {
            uint4 lo1 = on1 ? *reinterpret_cast<const uint4*>(xr1 + off)
                            : make_uint4(0, 0, 0, 0);
            uint4 hi1 = on1 ? *reinterpret_cast<const uint4*>(xr1 + off + 8)
                            : make_uint4(0, 0, 0, 0);
            xw1[0] = lo1.x; xw1[1] = lo1.y; xw1[2] = lo1.z; xw1[3] = lo1.w;
            xw1[4] = hi1.x; xw1[5] = hi1.y; xw1[6] = hi1.z; xw1[7] = hi1.w;
          }
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          uint2 bv = smem.b[s][u][lane];
          uint32_t b[2] = {bv.x, bv.y};
          uint32_t a0[2] = {xw0[u], xw0[u + 4]};
          mma884(d0, a0, b);
          if constexpr (MTilesPerWarp == 2) {
            if (warp_has_row1) {
              uint32_t a1[2] = {xw1[u], xw1[u + 4]};
              mma884(d1, a1, b);
            }
          }
        }
      }
    }
    __syncthreads();
  }

  // Epilogue: each warp writes its own 8 (or 16) rows via per-warp smem.out[warp]
  if (warp_has_row0) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      smem.out[warp][(lane & 1) + ((i >> 1) & 1) * 2 + (lane >= 16 ? 4 : 0)]
              [8 * q + ((i >> 2) & 1) * 4 + (lane & 2) + (i & 1)] = d0[i];
    }
    __syncwarp();
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      int so = gr[warp_row0 + m];
      if (so >= 0) {
        y[static_cast<int64_t>(so) * n + n0 + lane] = smem.out[warp][m][lane];
      }
    }
  }
  if constexpr (MTilesPerWarp == 2) {
    if (warp_has_row1) {
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        smem.out[warp][(lane & 1) + ((i >> 1) & 1) * 2 + (lane >= 16 ? 4 : 0)]
                [8 * q + ((i >> 2) & 1) * 4 + (lane & 2) + (i & 1)] = d1[i];
      }
      __syncwarp();
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        int so = gr[warp_row0 + 8 + m];
        if (so >= 0) {
          y[static_cast<int64_t>(so) * n + n0 + lane] = smem.out[warp][m][lane];
        }
      }
    }
  }
}

// ---- mixed-K launches: per-expert bit widths in one launch ----
// The experts of a launch live in one flat word buffer: expert e's strip-major
// trellis starts at word offs[e] and has kbits[e] bits per weight. Every block
// serves one slot (or group), so its K is block-uniform and the switch below
// costs one branch; gate + up of an expert share offsets and K.

// One block's share of one slot: columns n0 .. n0 + 31 of y = x @ T.
// With split-K the block covers k-tiles [tk_base, tk_base + kWarps * ktiles_per_warp) of the ktiles_total tiles
// and writes its partial sum; the consumer (mid / post) adds the ksplit partials in fixed order.
template <int K, bool kColMajor, int CB>
__device__ __forceinline__ void gemv_slot_body(const uint32_t* __restrict__ tr,
                                               const half* __restrict__ xr,
                                               float* __restrict__ yr, int n0,
                                               int ktiles_per_warp, int tk_base,
                                               int ktiles_total) {
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int q = (lane >> 2) & 3;
  int nw = 8 * q + (lane >> 4) * 4 + lane % 4;
  int t = nw >> 4, c = nw & 15;
  int row = (lane >> 4) * 4 + lane % 4;
  int tk0 = tk_base + warp * ktiles_per_warp;
  constexpr int kTW = 8 * K;
  Window<K, kColMajor> win(t, c);
  float d[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const int ktiles = ktiles_total;
  for (int it0 = 0; it0 < ktiles_per_warp; it0 += kPrefetch) {
    LaneWords<K, kColMajor> lw[kPrefetch];
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      if (it0 + p < ktiles_per_warp) {
        lw[p].load(strip_block(tr, n0, tk0 + it0 + p, ktiles, kTW), win);
      } else {
        lw[p].zero();
      }
    }
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      if (it0 + p >= ktiles_per_warp) break;
      int tk = tk0 + it0 + p;
      tile_mma<K, kColMajor, CB>(d, lw[p], win, xr + tk * 16, row == 0);
    }
  }
  __shared__ float red[kWarps][32];
  if (lane < 16 && !(lane & 1)) {
    red[warp][8 * q + (lane & 2)] = d[0];
    red[warp][8 * q + (lane & 2) + 1] = d[1];
    red[warp][8 * q + 4 + (lane & 2)] = d[4];
    red[warp][8 * q + 4 + (lane & 2) + 1] = d[5];
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    float acc = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) acc += red[w][threadIdx.x];
    yr[n0 + threadIdx.x] = acc;
  }
}

// One block's share of one group (<= 8 slots of one expert, rows gr[0..7]).
template <int K, bool kColMajor, int CB>
__device__ __forceinline__ void gemv_group_body(const uint32_t* __restrict__ tr,
                                                const int* __restrict__ gr,
                                                const half* __restrict__ x,
                                                float* __restrict__ y, int k,
                                                int n, int n0,
                                                int ktiles_per_warp) {
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int q = (lane >> 2) & 3;
  int nw = 8 * q + (lane >> 4) * 4 + lane % 4;
  int t = nw >> 4, c = nw & 15;
  int row = (lane >> 4) * 4 + lane % 4;
  int slot = gr[row];
  int tk0 = warp * ktiles_per_warp;
  const half* xr = x + static_cast<int64_t>(slot < 0 ? 0 : slot) * k;
  constexpr int kTW = 8 * K;
  Window<K, kColMajor> win(t, c);
  float d[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const int ktiles = ktiles_per_warp * kWarps;
  for (int it0 = 0; it0 < ktiles_per_warp; it0 += kPrefetch) {
    LaneWords<K, kColMajor> lw[kPrefetch];
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      if (it0 + p < ktiles_per_warp) {
        lw[p].load(strip_block(tr, n0, tk0 + it0 + p, ktiles, kTW), win);
      } else {
        lw[p].zero();
      }
    }
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      if (it0 + p >= ktiles_per_warp) break;
      int tk = tk0 + it0 + p;
      tile_mma<K, kColMajor, CB>(d, lw[p], win, xr + tk * 16, slot >= 0);
    }
  }
  __shared__ float red[kWarps][8][32];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    red[warp][(lane & 1) + ((i >> 1) & 1) * 2 + (lane >= 16 ? 4 : 0)]
       [8 * q + ((i >> 2) & 1) * 4 + (lane & 2) + (i & 1)] = d[i];
  }
  __syncthreads();
  for (int e = threadIdx.x; e < 256; e += kWarps * 32) {
    int m = e >> 5, nn = e & 31;
    int so = gr[m];
    if (so < 0) continue;
    float acc = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) acc += red[w][m][nn];
    y[static_cast<int64_t>(so) * n + n0 + nn] = acc;
  }
}

#define EXL3_K_SWITCH(KB, CALL)          \
  switch (KB) {                          \
    case 2: CALL(2); break;              \
    case 3: CALL(3); break;              \
    case 4: CALL(4); break;              \
    case 5:                              \
      if constexpr (!kColMajor) CALL(5); \
      break;                             \
    default: break;                      \
  }

// grid (n / 32, S or 2S): slot s multiplies expert eid[s] (-1: skip).
template <bool kColMajor, int CB>
__global__ void __launch_bounds__(kWarps * 32) exl3_gemv_mixed_kernel(
    const uint32_t* __restrict__ trellis, const int64_t* __restrict__ offs,
    const int* __restrict__ kbits, const int* __restrict__ eid,
    const half* __restrict__ x, float* __restrict__ y, int k, int n,
    int ktiles_per_warp, int S, const uint32_t* __restrict__ trellis2,
    const half* __restrict__ x2, float* __restrict__ y2, int64_t split_stride) {
  int s = blockIdx.y;
  if (s >= S) {
    s -= S;
    trellis = trellis2;
    x = x2;
    y = y2;
  }
  const int e = eid[s];
  if (e < 0) return;
  const int z = blockIdx.z;  // k-split: partial z lands at rows [z * split_rows, ...)
  const uint32_t* tr = trellis + offs[e];
  const half* xr = x + static_cast<int64_t>(s) * k;
  float* yr = y + z * split_stride + static_cast<int64_t>(s) * n;
  const int n0 = blockIdx.x * 32;
  const int ktiles_total = k / 16;
  const int tk_base = z * ktiles_per_warp * kWarps;
#define EXL3_SLOT(KK)                                                        \
  gemv_slot_body<KK, kColMajor, CB>(tr, xr, yr, n0, ktiles_per_warp, tk_base, \
                                    ktiles_total)
  EXL3_K_SWITCH(kbits[e], EXL3_SLOT)
#undef EXL3_SLOT
}

// grid (n / 32, G or 2G): group g = slots rows[g * 8 ..] of expert gexp[g].
template <bool kColMajor, int CB>
__global__ void __launch_bounds__(kWarps * 32) exl3_gemv_mixed_grouped_kernel(
    const uint32_t* __restrict__ trellis, const int64_t* __restrict__ offs,
    const int* __restrict__ kbits, const int* __restrict__ gexp,
    const int* __restrict__ rows, const half* __restrict__ x,
    float* __restrict__ y, int k, int n, int ktiles_per_warp, int G,
    const uint32_t* __restrict__ trellis2, const half* __restrict__ x2,
    float* __restrict__ y2) {
  int g = blockIdx.y;
  if (g >= G) {
    g -= G;
    trellis = trellis2;
    x = x2;
    y = y2;
  }
  const int* gr = rows + static_cast<int64_t>(g) * 8;
  const int e = gexp[g];
  if (e < 0 || gr[0] < 0) return;
  const uint32_t* tr = trellis + offs[e];
  const int n0 = blockIdx.x * 32;
#define EXL3_GROUP(KK) \
  gemv_group_body<KK, kColMajor, CB>(tr, gr, x, y, k, n, n0, ktiles_per_warp)
  EXL3_K_SWITCH(kbits[e], EXL3_GROUP)
#undef EXL3_GROUP
}
#undef EXL3_K_SWITCH

// 128-point Walsh-Hadamard (Sylvester order) in registers: one warp per
// 128-chunk, lane l holds elements 4l .. 4l+3.
__device__ __forceinline__ void fwht128(float (&v)[4]) {
  int lane = threadIdx.x & 31;
  float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
  v[0] = a + c;
  v[1] = b + d;
  v[2] = a - c;
  v[3] = b - d;
#pragma unroll
  for (int dl = 1; dl < 32; dl <<= 1) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float o = __shfl_xor_sync(0xffffffffu, v[i], dl);
      v[i] = (lane & dl) ? o - v[i] : v[i] + o;
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] *= 0.08838834764831845f;  // 1 / sqrt(128)
}

__device__ __forceinline__ void load4h(const half* p, float (&v)[4]) {
  uint2 r = *reinterpret_cast<const uint2*>(p);
  float2 f0 = __half22float2(*reinterpret_cast<half2*>(&r.x));
  float2 f1 = __half22float2(*reinterpret_cast<half2*>(&r.y));
  v[0] = f0.x;
  v[1] = f0.y;
  v[2] = f1.x;
  v[3] = f1.y;
}

__device__ __forceinline__ void store4h(half* p, const float (&v)[4]) {
  half2 h0 = __floats2half2_rn(v[0], v[1]), h1 = __floats2half2_rn(v[2], v[3]);
  uint2 r;
  r.x = *reinterpret_cast<uint32_t*>(&h0);
  r.y = *reinterpret_cast<uint32_t*>(&h1);
  *reinterpret_cast<uint2*>(p) = r;
}

// Element offset of this lane's 4 values; each warp owns one 128-chunk. Widths
// are multiples of 128, so `offset >= width` is warp-uniform and a warp past the
// end exits whole (no shuffle with missing lanes).
__device__ __forceinline__ int glue_offset() {
  return (blockIdx.x * kGlueWarps + (threadIdx.x >> 5)) * 128 +
         (threadIdx.x & 31) * 4;
}

__host__ __device__ constexpr int glue_blocks(int width) {
  return (width / 128 + kGlueWarps - 1) / kGlueWarps;
}

__global__ void exl3_pre_kernel(const half* __restrict__ x,
                                const int* __restrict__ eid,
                                const half* __restrict__ suh,
                                half* __restrict__ out, int k, int topk, int S,
                                const half* __restrict__ suh2,
                                half* __restrict__ out2) {
  const int s = blockIdx.y;
  const int e = eid[s];
  if (e < 0) return;
  const int o = glue_offset();
  if (o >= k) return;
  float x4[4], g[4], v[4];
  load4h(x + static_cast<int64_t>(s / topk) * k + o, x4);
  load4h(suh + static_cast<int64_t>(e) * k + o, g);
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = x4[i] * g[i];
  fwht128(v);
  store4h(out + static_cast<int64_t>(s) * k + o, v);
  if (out2 != nullptr) {
    load4h(suh2 + static_cast<int64_t>(e) * k + o, g);
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = x4[i] * g[i];
    fwht128(v);
    store4h(out2 + static_cast<int64_t>(s) * k + o, v);
  }
}

__global__ void exl3_mid_kernel(const float* __restrict__ yg,
                                const float* __restrict__ yu,
                                const int* __restrict__ eid,
                                const half* __restrict__ svh_g,
                                const half* __restrict__ svh_u,
                                const half* __restrict__ suh_d,
                                half* __restrict__ out, int n, float limit,
                                int ksplit, int split_rows) {
  int s = blockIdx.y;
  if (eid[s] < 0) return;
  int o = glue_offset();
  if (o >= n) return;
  int64_t e = static_cast<int64_t>(eid[s]) * n + o;
  float g[4] = {0.f, 0.f, 0.f, 0.f}, u[4] = {0.f, 0.f, 0.f, 0.f}, sg[4], su[4], sd[4];
  for (int z = 0; z < ksplit; ++z) {  // split-K partials, fixed order
    const int64_t r = (static_cast<int64_t>(z) * split_rows + s) * n + o;
    float4 a = *reinterpret_cast<const float4*>(yg + r);
    float4 b = *reinterpret_cast<const float4*>(yu + r);
    g[0] += a.x;
    g[1] += a.y;
    g[2] += a.z;
    g[3] += a.w;
    u[0] += b.x;
    u[1] += b.y;
    u[2] += b.z;
    u[3] += b.w;
  }
  fwht128(g);
  fwht128(u);
  load4h(svh_g + e, sg);
  load4h(svh_u + e, su);
  load4h(suh_d + e, sd);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float gg = g[i] * sg[i], uu = u[i] * su[i];
    if (limit > 0.f) {  // clamped SwiGLU (DeepSeek-V4.1: gate <= limit, |up| <= limit)
      gg = fminf(gg, limit);
      uu = fminf(fmaxf(uu, -limit), limit);
    }
    g[i] = gg / (1.f + __expf(-gg)) * uu * sd[i];
  }
  fwht128(g);
  store4h(out + static_cast<int64_t>(s) * n + o, g);
}

__global__ void exl3_post_kernel(const float* __restrict__ yd,
                                 const int* __restrict__ eid,
                                 const float* __restrict__ w,
                                 const half* __restrict__ svh_d,
                                 float* __restrict__ out, int n, int topk,
                                 int ksplit, int split_rows) {
  int t = blockIdx.y;
  int o = glue_offset();
  if (o >= n) return;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int j = 0; j < topk; ++j) {
    int s = t * topk + j;
    if (eid[s] < 0) continue;  // warp-uniform: every lane reads the same slot
    float v[4] = {0.f, 0.f, 0.f, 0.f}, sv[4];
    for (int z = 0; z < ksplit; ++z) {  // split-K partials, fixed order
      float4 a = *reinterpret_cast<const float4*>(
          yd + (static_cast<int64_t>(z) * split_rows + s) * n + o);
      v[0] += a.x;
      v[1] += a.y;
      v[2] += a.z;
      v[3] += a.w;
    }
    fwht128(v);
    load4h(svh_d + static_cast<int64_t>(eid[s]) * n + o, sv);
    float ww = w[s];
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] += ww * v[i] * sv[i];
  }
  *reinterpret_cast<float4*>(out + static_cast<int64_t>(t) * n + o) =
      make_float4(acc[0], acc[1], acc[2], acc[3]);
}

void check_cuda(const torch::Tensor& t, const char* name, at::ScalarType dtype,
                int dim, const torch::Tensor& ref) {
  TORCH_CHECK(t.is_cuda() && t.device() == ref.device(), name,
              " must be on the same CUDA device as the input");
  TORCH_CHECK(t.scalar_type() == dtype, name, " has the wrong dtype");
  TORCH_CHECK(t.dim() == dim, name, " must have ", dim, " dimensions");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

// trellis [E, k/16, n/16, 16K] -> (k, n, K)
std::tuple<int, int, int> trellis_dims(const torch::Tensor& trellis,
                                       const torch::Tensor& ref) {
  check_cuda(trellis, "trellis", at::kShort, 4, ref);
  TORCH_CHECK(trellis.size(3) % 16 == 0, "trellis: last dim must be 16 * K");
  int K = static_cast<int>(trellis.size(3) / 16);
  TORCH_CHECK(K >= 2 && K <= 5, "EXL3 MoE: K must be 2, 3, 4 or 5");
  int k = static_cast<int>(trellis.size(1) * 16);
  int n = static_cast<int>(trellis.size(2) * 16);
  TORCH_CHECK((k / 16) % kWarps == 0 && n % 32 == 0,
              "EXL3 MoE: k must be a multiple of 64 and n of 32");
  return {k, n, K};
}

template <bool kColMajor, int CB>
void launch_gemv(int group_m, int K, dim3 grid, cudaStream_t stream,
                 const uint32_t* tr, const int* ids, const int* rows,
                 const half* x, float* y, int k, int n, int64_t ew, int count,
                 int S, int ksplit, const uint32_t* tr2, const half* x2,
                 float* y2) {
  const int ktiles_total = k / 16;
  const int kt = ktiles_total / (kWarps * ksplit);
#define EXL3_LAUNCH(KK)                                                       \
  if (group_m == 64) {                                                        \
    if constexpr (!kColMajor) {                                               \
      exl3_gemm_grouped_coop_kernel<KK, CB, 2>                                \
          <<<dim3(grid.x, grid.y, 1), kWarps * 32, 0, stream>>>(              \
              tr, ids, rows, x, y, k, n, ew, count, S, ktiles_total, tr2, x2, \
              y2);                                                            \
    }                                                                         \
  } else if (group_m == 32) {                                                 \
    if constexpr (!kColMajor) {                                               \
      if (ksplit == 1 && (ktiles_total & 3) == 0) {                           \
        exl3_gemm_grouped_coop_kernel<KK, CB, 1>                              \
            <<<dim3(grid.x, grid.y, 1), kWarps * 32, 0, stream>>>(            \
                tr, ids, rows, x, y, k, n, ew, count, S, ktiles_total, tr2,   \
                x2, y2);                                                      \
      } else {                                                                \
        exl3_gemm_grouped_mt_kernel<KK, kColMajor, CB, 4>                     \
            <<<grid, kWarps * 32, 0, stream>>>(tr, ids, rows, x, y, k, n, kt, \
                                               ew, count, S, ktiles_total,    \
                                               tr2, x2, y2);                  \
      }                                                                       \
    } else {                                                                  \
      exl3_gemm_grouped_mt_kernel<KK, kColMajor, CB, 4>                       \
          <<<grid, kWarps * 32, 0, stream>>>(tr, ids, rows, x, y, k, n, kt,   \
                                             ew, count, S, ktiles_total, tr2, \
                                             x2, y2);                         \
    }                                                                         \
  } else if (group_m == 16) {                                                 \
    exl3_gemm_grouped_mt_kernel<KK, kColMajor, CB, 2>                         \
        <<<grid, kWarps * 32, 0, stream>>>(tr, ids, rows, x, y, k, n, kt, ew, \
                                           count, S, ktiles_total, tr2, x2,   \
                                           y2);                               \
  } else if (group_m == 8) {                                                  \
    exl3_gemv_grouped_kernel<KK, kColMajor, CB>                               \
        <<<grid, kWarps * 32, 0, stream>>>(tr, ids, rows, x, y, k, n, kt, ew, \
                                           count, S, ktiles_total, tr2, x2,   \
                                           y2);                               \
  } else {                                                                    \
    exl3_gemv_kernel<KK, kColMajor, CB><<<grid, kWarps * 32, 0, stream>>>(    \
        tr, ids, x, y, k, n, kt, ew, count, ktiles_total, tr2, x2, y2);       \
  }
  if (K == 2) {
    EXL3_LAUNCH(2)
  } else if (K == 3) {
    EXL3_LAUNCH(3)
  } else if (K == 4) {
    EXL3_LAUNCH(4)
  } else {
    if constexpr (!kColMajor) {
      EXL3_LAUNCH(5)
    }
  }
#undef EXL3_LAUNCH
}

template <bool kColMajor>
void launch_gemv_cb(int codebook, bool grouped, int K, dim3 grid,
                    cudaStream_t stream, const uint32_t* tr, const int* ids,
                    const int* rows, const half* x, float* y, int k, int n,
                    int64_t ew, int count, const uint32_t* tr2, const half* x2,
                    float* y2) {
  if (codebook == kCodebookMul1) {
    launch_gemv<kColMajor, kCodebookMul1>(grouped, K, grid, stream, tr, ids,
                                          rows, x, y, k, n, ew, count, tr2, x2,
                                          y2);
  } else {
    launch_gemv<kColMajor, kCodebookMcg>(grouped, K, grid, stream, tr, ids,
                                         rows, x, y, k, n, ew, count, tr2, x2,
                                         y2);
  }
}

}  // namespace

// xg = had128(x[t] * g_suh[e]) per slot; with out2/suh2 also the up input.
void exl3_moe_pre_out(torch::Tensor out, std::optional<torch::Tensor> out2,
                      torch::Tensor x, torch::Tensor topk_ids,
                      torch::Tensor suh, std::optional<torch::Tensor> suh2) {
  check_cuda(x, "x", at::kHalf, 2, x);
  check_cuda(topk_ids, "topk_ids", at::kInt, 2, x);
  check_cuda(out, "out", at::kHalf, 2, x);
  check_cuda(suh, "suh", at::kHalf, 2, x);
  TORCH_CHECK(out2.has_value() == suh2.has_value(),
              "out2 and suh2 go together");
  const int k = static_cast<int>(x.size(1));
  const int topk = static_cast<int>(topk_ids.size(1));
  const int S = static_cast<int>(topk_ids.numel());
  TORCH_CHECK(topk_ids.size(0) == x.size(0), "topk_ids rows != tokens");
  TORCH_CHECK(k % 128 == 0, "EXL3 MoE: k must be a multiple of 128");
  TORCH_CHECK(out.size(0) >= S && out.size(1) == k && suh.size(1) == k,
              "pre: shape mismatch");
  const int fused = out2.has_value() ? 2 : 1;
  if (out2) {
    check_cuda(*out2, "out2", at::kHalf, 2, x);
    check_cuda(*suh2, "suh2", at::kHalf, 2, x);
    TORCH_CHECK(out2->size(0) >= S && out2->size(1) == k && suh2->size(1) == k,
                "pre: shape mismatch");
  }
  if (S == 0) return;
  TORCH_CHECK(S <= kMaxGridY, "EXL3 MoE: too many slots per launch");
  const at::cuda::OptionalCUDAGuard guard(x.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  exl3_pre_kernel<<<dim3(glue_blocks(k), S), kGlueWarps * 32, 0,
                    stream>>>(
      reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
      topk_ids.data_ptr<int>(),
      reinterpret_cast<const half*>(suh.data_ptr<at::Half>()),
      reinterpret_cast<half*>(out.data_ptr<at::Half>()), k, topk, S,
      out2 ? reinterpret_cast<const half*>(suh2->data_ptr<at::Half>())
           : nullptr,
      out2 ? reinterpret_cast<half*>(out2->data_ptr<at::Half>()) : nullptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// y[s] = x[s] @ T[expert(s)] in the trellis basis. Plain: expert_ids [S] holds
// each slot's expert. Grouped: expert_ids [G] holds each group's expert and
// group_rows [G, 8] its slots (-1 = empty). With y2/x2/trellis2, the second
// projection (up) runs in the same launch. codebook: 0 = mcg, 1 = mul1.
void exl3_moe_gemv_out(torch::Tensor y, std::optional<torch::Tensor> y2,
                       torch::Tensor x, std::optional<torch::Tensor> x2,
                       torch::Tensor trellis,
                       std::optional<torch::Tensor> trellis2,
                       torch::Tensor expert_ids,
                       std::optional<torch::Tensor> group_rows, bool colmajor,
                       int64_t codebook) {
  check_cuda(y, "y", at::kFloat, 2, x);
  check_cuda(x, "x", at::kHalf, 2, x);
  check_cuda(expert_ids, "expert_ids", at::kInt, 1, x);
  const auto [k, n, K] = trellis_dims(trellis, x);
  TORCH_CHECK(codebook == kCodebookMcg || codebook == kCodebookMul1,
              "EXL3 MoE: unsupported codebook id ", codebook);
  TORCH_CHECK(!(K == 5 && colmajor), "EXL3 MoE: K=5 requires sm80 tile order");
  const int S = static_cast<int>(x.size(0));
  TORCH_CHECK(x.size(1) == k && y.size(1) == n, "gemv: x/y shape mismatch");
  TORCH_CHECK(S == 0 || (y.size(0) >= S && y.size(0) % S == 0),
              "gemv: y rows must be ksplit * S");
  const int ksplit = S > 0 ? static_cast<int>(y.size(0) / S) : 1;
  TORCH_CHECK((k / 16) % (kWarps * ksplit) == 0,
              "EXL3 MoE: k/16 must be divisible by kWarps * ksplit");

  const bool fused = trellis2.has_value();
  TORCH_CHECK(fused == x2.has_value() && fused == y2.has_value(),
              "gemv: trellis2, x2 and y2 must be provided together");
  if (fused) {
    check_cuda(*y2, "y2", at::kFloat, 2, x);
    check_cuda(*x2, "x2", at::kHalf, 2, x);
    check_cuda(*trellis2, "trellis2", at::kShort, 4, x);
    TORCH_CHECK(trellis2->sizes() == trellis.sizes() &&
                    x2->sizes() == x.sizes() && y2->sizes() == y.sizes(),
                "gemv: fused projection shapes must match");
  }
  const int count = static_cast<int>(expert_ids.size(0));
  int group_m = 0;
  const int* rows_ptr = nullptr;
  if (group_rows.has_value()) {
    check_cuda(*group_rows, "group_rows", at::kInt, 2, x);
    group_m = static_cast<int>(group_rows->size(1));
    TORCH_CHECK(group_m == 8 || group_m == 16 || group_m == 32 || group_m == 64,
                "gemv: group_rows width must be 8, 16, 32, or 64");
    TORCH_CHECK(!(group_m == 64 && (colmajor || ksplit != 1 || ((k / 16) & 3) != 0)),
                "gemv: group_m=64 requires sm80 tile order, ksplit=1, and k%64==0");
    TORCH_CHECK(group_rows->size(0) == count, "gemv: group_rows count mismatch");
    rows_ptr = group_rows->data_ptr<int>();
  } else {
    TORCH_CHECK(count == S, "gemv: ungrouped expert_ids must match S");
  }
  if (count == 0 || S == 0) return;
  const int grid_y = fused ? count * 2 : count;
  TORCH_CHECK(grid_y <= kMaxGridY, "EXL3 MoE: too many slots per launch");

  const int64_t ew = trellis.stride(0) / 2;  // int16 -> uint32 words
  const uint32_t* tr = reinterpret_cast<const uint32_t*>(trellis.data_ptr<int16_t>());
  const uint32_t* tr2 =
      fused ? reinterpret_cast<const uint32_t*>(trellis2->data_ptr<int16_t>()) : nullptr;
  const half* xp = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
  const half* xp2 = fused ? reinterpret_cast<const half*>(x2->data_ptr<at::Half>()) : nullptr;
  float* yp = y.data_ptr<float>();
  float* yp2 = fused ? y2->data_ptr<float>() : nullptr;

  const at::cuda::OptionalCUDAGuard guard(x.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  dim3 grid(n / 32, grid_y, ksplit);
  if (colmajor) {
    if (codebook == kCodebookMul1) {
      launch_gemv<true, kCodebookMul1>(group_m, K, grid, stream, tr,
                                       expert_ids.data_ptr<int>(), rows_ptr, xp,
                                       yp, k, n, ew, count, S, ksplit, tr2, xp2,
                                       yp2);
    } else {
      launch_gemv<true, kCodebookMcg>(group_m, K, grid, stream, tr,
                                      expert_ids.data_ptr<int>(), rows_ptr, xp,
                                      yp, k, n, ew, count, S, ksplit, tr2, xp2,
                                      yp2);
    }
  } else {
    if (codebook == kCodebookMul1) {
      launch_gemv<false, kCodebookMul1>(group_m, K, grid, stream, tr,
                                        expert_ids.data_ptr<int>(), rows_ptr,
                                        xp, yp, k, n, ew, count, S, ksplit, tr2,
                                        xp2, yp2);
    } else {
      launch_gemv<false, kCodebookMcg>(group_m, K, grid, stream, tr,
                                       expert_ids.data_ptr<int>(), rows_ptr, xp,
                                       yp, k, n, ew, count, S, ksplit, tr2, xp2,
                                       yp2);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void exl3_moe_gemv_mixed_out(torch::Tensor y, std::optional<torch::Tensor> y2,
                             torch::Tensor x, std::optional<torch::Tensor> x2,
                             torch::Tensor trellis,
                             std::optional<torch::Tensor> trellis2,
                             torch::Tensor offsets, torch::Tensor kbits,
                             torch::Tensor expert_ids,
                             std::optional<torch::Tensor> group_rows,
                             bool colmajor, int64_t codebook, int64_t n64,
                             int64_t ksplit) {
  TORCH_CHECK(codebook == kCodebookMcg || codebook == kCodebookMul1,
              "EXL3 MoE: codebook must be 0 (mcg) or 1 (mul1)");
  check_cuda(x, "x", at::kHalf, 2, x);
  check_cuda(y, "y", at::kFloat, 2, x);
  check_cuda(trellis, "trellis", at::kShort, 1, x);
  check_cuda(offsets, "offsets", at::kLong, 1, x);
  check_cuda(kbits, "kbits", at::kInt, 1, x);
  check_cuda(expert_ids, "expert_ids", at::kInt, 1, x);
  TORCH_CHECK(offsets.size(0) == kbits.size(0), "offsets and kbits: one per expert");
  const int k = static_cast<int>(x.size(1)), n = static_cast<int>(n64);
  TORCH_CHECK(ksplit >= 1 && k % 16 == 0 && (k / 16) % (kWarps * ksplit) == 0 && n % 32 == 0,
              "EXL3 MoE: k must be a multiple of 64 * ksplit and n of 32");
  TORCH_CHECK(y.size(1) == n && y.size(0) % ksplit == 0 && y.size(0) / ksplit >= x.size(0),
              "gemv: y must hold ksplit x rows partials");
  const int64_t split_stride = (y.size(0) / ksplit) * static_cast<int64_t>(n);
  const bool fused = y2.has_value();
  TORCH_CHECK(fused == x2.has_value() && fused == trellis2.has_value(),
              "y2, x2 and trellis2 go together");
  if (fused) {
    check_cuda(*y2, "y2", at::kFloat, 2, x);
    check_cuda(*x2, "x2", at::kHalf, 2, x);
    check_cuda(*trellis2, "trellis2", at::kShort, 1, x);
    TORCH_CHECK(trellis2->numel() == trellis.numel() && x2->sizes() == x.sizes() &&
                    y2->sizes() == y.sizes(),
                "gemv: the fused projections must have the same shapes");
  }
  const bool grouped = group_rows.has_value();
  const int count = static_cast<int>(expert_ids.size(0));
  if (grouped) {
    check_cuda(*group_rows, "group_rows", at::kInt, 2, x);
    TORCH_CHECK(group_rows->size(0) == count && group_rows->size(1) == 8,
                "group_rows must be [G, 8]");
    TORCH_CHECK(ksplit == 1, "EXL3 MoE: the grouped (prefill) path has no split-K");
  } else {
    TORCH_CHECK(count <= x.size(0), "expert_ids longer than x");
  }
  if (count == 0) return;
  TORCH_CHECK((fused ? 2 : 1) * count <= kMaxGridY,
              "EXL3 MoE: too many slots per launch");
  const at::cuda::OptionalCUDAGuard guard(x.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  dim3 grid(n / 32, (fused ? 2 : 1) * count, static_cast<unsigned>(ksplit));
  const int kt = k / 16 / kWarps / static_cast<int>(ksplit);
  auto tr = reinterpret_cast<const uint32_t*>(trellis.data_ptr<int16_t>());
  auto tr2 = fused
                 ? reinterpret_cast<const uint32_t*>(trellis2->data_ptr<int16_t>())
                 : nullptr;
  auto xp = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
  auto x2p = fused ? reinterpret_cast<const half*>(x2->data_ptr<at::Half>()) : nullptr;
  float* y2p = fused ? y2->data_ptr<float>() : nullptr;
  const int64_t* op = offsets.data_ptr<int64_t>();
  const int* kp = kbits.data_ptr<int>();
  const int* ids = expert_ids.data_ptr<int>();
#define EXL3_MIXED(COL, CBV)                                                  \
  if (grouped) {                                                              \
    exl3_gemv_mixed_grouped_kernel<COL, CBV><<<grid, kWarps * 32, 0, stream>>>( \
        tr, op, kp, ids, group_rows->data_ptr<int>(), xp, y.data_ptr<float>(), \
        k, n, kt, count, tr2, x2p, y2p);                                      \
  } else {                                                                    \
    exl3_gemv_mixed_kernel<COL, CBV><<<grid, kWarps * 32, 0, stream>>>(       \
        tr, op, kp, ids, xp, y.data_ptr<float>(), k, n, kt, count, tr2, x2p,  \
        y2p, split_stride);                                                   \
  }
  if (colmajor) {
    if (codebook == kCodebookMul1) { EXL3_MIXED(true, kCodebookMul1) }
    else { EXL3_MIXED(true, kCodebookMcg) }
  } else {
    if (codebook == kCodebookMul1) { EXL3_MIXED(false, kCodebookMul1) }
    else { EXL3_MIXED(false, kCodebookMcg) }
  }
#undef EXL3_MIXED
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// out[s] = had128(silu(had128(yg) * g_svh) * had128(yu) * u_svh * d_suh); with
// limit > 0 the gate is clamped to <= limit and the up value to [-limit, limit].
void exl3_moe_mid_out(torch::Tensor out, torch::Tensor yg, torch::Tensor yu,
                      torch::Tensor topk_ids, torch::Tensor g_svh,
                      torch::Tensor u_svh, torch::Tensor d_suh, double limit,
                      int64_t ksplit) {
  check_cuda(yg, "yg", at::kFloat, 2, yg);
  check_cuda(yu, "yu", at::kFloat, 2, yg);
  check_cuda(out, "out", at::kHalf, 2, yg);
  check_cuda(topk_ids, "topk_ids", at::kInt, 2, yg);
  check_cuda(g_svh, "g_svh", at::kHalf, 2, yg);
  check_cuda(u_svh, "u_svh", at::kHalf, 2, yg);
  check_cuda(d_suh, "d_suh", at::kHalf, 2, yg);
  const int n = static_cast<int>(yg.size(1));
  const int S = static_cast<int>(topk_ids.numel());
  TORCH_CHECK(n % 128 == 0, "EXL3 MoE: n must be a multiple of 128");
  TORCH_CHECK(ksplit >= 1 && yg.size(0) % ksplit == 0, "mid: yg rows must be ksplit x split_rows");
  const int split_rows = static_cast<int>(yg.size(0) / ksplit);
  TORCH_CHECK(split_rows >= S && yu.sizes() == yg.sizes() && out.size(0) >= S &&
                  out.size(1) == n && g_svh.size(1) == n &&
                  u_svh.size(1) == n && d_suh.size(1) == n,
              "mid: shape mismatch");
  if (S == 0) return;
  TORCH_CHECK(S <= kMaxGridY, "EXL3 MoE: too many slots per launch");
  const at::cuda::OptionalCUDAGuard guard(yg.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  exl3_mid_kernel<<<dim3(glue_blocks(n), S), kGlueWarps * 32, 0, stream>>>(
      yg.data_ptr<float>(), yu.data_ptr<float>(), topk_ids.data_ptr<int>(),
      reinterpret_cast<const half*>(g_svh.data_ptr<at::Half>()),
      reinterpret_cast<const half*>(u_svh.data_ptr<at::Half>()),
      reinterpret_cast<const half*>(d_suh.data_ptr<at::Half>()),
      reinterpret_cast<half*>(out.data_ptr<at::Half>()), n,
      static_cast<float>(limit), static_cast<int>(ksplit), split_rows);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// out[t] = sum_j w[t, j] * had128(yd[t * topk + j]) * d_svh[e]   (fp32 [T, k])
void exl3_moe_post_out(torch::Tensor out, torch::Tensor yd,
                       torch::Tensor topk_ids, torch::Tensor topk_weights,
                       torch::Tensor d_svh, int64_t ksplit) {
  check_cuda(yd, "yd", at::kFloat, 2, yd);
  check_cuda(out, "out", at::kFloat, 2, yd);
  check_cuda(topk_ids, "topk_ids", at::kInt, 2, yd);
  check_cuda(topk_weights, "topk_weights", at::kFloat, 2, yd);
  check_cuda(d_svh, "d_svh", at::kHalf, 2, yd);
  const int k = static_cast<int>(yd.size(1));
  const int T = static_cast<int>(topk_ids.size(0));
  const int topk = static_cast<int>(topk_ids.size(1));
  TORCH_CHECK(k % 128 == 0, "EXL3 MoE: k must be a multiple of 128");
  TORCH_CHECK(ksplit >= 1 && yd.size(0) % ksplit == 0, "post: yd rows must be ksplit x split_rows");
  const int split_rows = static_cast<int>(yd.size(0) / ksplit);
  TORCH_CHECK(topk_weights.sizes() == topk_ids.sizes() &&
                  split_rows >= T * topk && out.size(0) >= T &&
                  out.size(1) == k && d_svh.size(1) == k,
              "post: shape mismatch");
  if (T == 0) return;
  TORCH_CHECK(T <= kMaxGridY, "EXL3 MoE: too many tokens per launch");
  const at::cuda::OptionalCUDAGuard guard(yd.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  exl3_post_kernel<<<dim3(glue_blocks(k), T), kGlueWarps * 32, 0, stream>>>(
      yd.data_ptr<float>(), topk_ids.data_ptr<int>(),
      topk_weights.data_ptr<float>(),
      reinterpret_cast<const half*>(d_svh.data_ptr<at::Half>()),
      out.data_ptr<float>(), k, topk, static_cast<int>(ksplit), split_rows);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}


// Deterministic CUDA-graph-safe slot grouping by local expert id (skips -1).
// Preserves strictly ascending slot order within every expert group (zero
// atomicAdd order nondeterminism) and supports M = 8, 16, or 32 rows/group.
__global__ void exl3_group_slots_det_kernel(const int* __restrict__ eid, int S,
                                            int E, int G, int M,
                                            int* __restrict__ gexp,
                                            int* __restrict__ rows) {
  // Fast coalesced 256-thread expert grouping:
  // Each slot s is an independent row of y[s] = x[s] @ T[e], so slot ordering
  // within a group does not affect any floating-point operation or y[s] bits.
  // Supports E <= 512 in shared memory with warp-parallel prefix sum.
  extern __shared__ int smem[];
  int* counts = smem;          // [E]
  int* gbase = smem + E;       // [E]
  int* wpos = smem + 2 * E;    // [E]
  __shared__ int s_warp_sum[8];
  __shared__ int s_total_g;

  const int tid = threadIdx.x;
  for (int e = tid; e < E; e += blockDim.x) {
    counts[e] = 0;
    wpos[e] = 0;
  }
  __syncthreads();

  // 1. Coalesced count over all S slots with all 256 threads
  for (int s = tid; s < S; s += blockDim.x) {
    int e = eid[s];
    if (e >= 0 && e < E) atomicAdd(&counts[e], 1);
  }
  __syncthreads();

  // 2. Exclusive prefix sum of ng[e] = ceil(counts[e] / M)
  if (E <= 256) {
    int ng = (tid < E) ? ((counts[tid] + M - 1) / M) : 0;
    int lane = tid & 31, warp = tid >> 5;
    int val = ng;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      int n = __shfl_up_sync(0xffffffffu, val, off);
      if (lane >= off) val += n;
    }
    if (lane == 31) s_warp_sum[warp] = val;
    __syncthreads();
    if (warp == 0) {
      int wv = (lane < 8) ? s_warp_sum[lane] : 0;
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        int n = __shfl_up_sync(0xffffffffu, wv, off);
        if (lane >= off) wv += n;
      }
      if (lane < 8) s_warp_sum[lane] = wv;
    }
    __syncthreads();
    int prefix = (warp > 0 ? s_warp_sum[warp - 1] : 0) + val - ng;
    if (tid < E) gbase[tid] = prefix;
    if (tid == E - 1) s_total_g = prefix + ng;
  } else {
    if (tid == 0) {
      int acc = 0;
      for (int e = 0; e < E; ++e) {
        gbase[e] = acc;
        acc += (counts[e] + M - 1) / M;
      }
      s_total_g = acc;
    }
  }
  __syncthreads();

  const int total_g = s_total_g;
  // 3. Mark inactive groups gexp[total_g..G-1] = -1 (kernels check gexp[g]<0 first)
  for (int g = total_g + tid; g < G; g += blockDim.x) {
    gexp[g] = -1;
  }
  // Fill active gexp[b..b+ng-1] and pad ONLY the tail slots of each expert's last group
  for (int e = tid; e < E; e += blockDim.x) {
    int c = counts[e];
    if (c == 0) continue;
    int ng = (c + M - 1) / M;
    int b = gbase[e];
    for (int k = 0; k < ng; ++k) gexp[b + k] = e;
    int rem = c % M;
    if (rem != 0) {
      int last_g = b + ng - 1;
      for (int r = rem; r < M; ++r) rows[last_g * M + r] = -1;
    }
  }
  __syncthreads();

  // 4. Coalesced scatter of all active slots across all 256 threads
  for (int s = tid; s < S; s += blockDim.x) {
    int e = eid[s];
    if (e >= 0 && e < E) {
      int pos = atomicAdd(&wpos[e], 1);
      int g = gbase[e] + pos / M;
      rows[g * M + (pos % M)] = s;
    }
  }
}

void exl3_moe_group_out(torch::Tensor gexp, torch::Tensor rows,
                        torch::Tensor topk_ids, int64_t num_experts) {
  check_cuda(gexp, "gexp", at::kInt, 1, topk_ids);
  check_cuda(rows, "rows", at::kInt, 2, topk_ids);
  check_cuda(topk_ids, "topk_ids", at::kInt, 1, topk_ids);
  const int S = static_cast<int>(topk_ids.size(0));
  const int E = static_cast<int>(num_experts);
  const int G = static_cast<int>(gexp.size(0));
  const int M = static_cast<int>(rows.size(1));
  TORCH_CHECK(E > 0 && E <= 1024, "exl3_moe_group_out: num_experts out of range");
  TORCH_CHECK(M == 8 || M == 16 || M == 32 || M == 64,
              "exl3_moe_group_out: group width must be 8, 16, 32, or 64");
  TORCH_CHECK(rows.size(0) == G, "exl3_moe_group_out: rows shape mismatch");
  TORCH_CHECK(G >= S / M + std::min(E, S),
              "exl3_moe_group_out: gexp buffer too small");
  if (G == 0) return;
  const at::cuda::OptionalCUDAGuard guard(topk_ids.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  size_t smem_bytes = static_cast<size_t>(3 * E) * sizeof(int);
  exl3_group_slots_det_kernel<<<1, 256, smem_bytes, stream>>>(
      topk_ids.data_ptr<int>(), S, E, G, M, gexp.data_ptr<int>(),
      rows.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
