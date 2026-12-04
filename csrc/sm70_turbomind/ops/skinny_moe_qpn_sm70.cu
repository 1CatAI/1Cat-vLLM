// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Skinny NVFP4/MXFP4 GEMM and grouped MoE kernels for SM70/SM75, taken from
// dnv2003/v100-skinny (MIT) with the grouped MoE kernel and the MXFP4 scale
// mode added by its contributors. See LICENSE.v100-skinny in this directory
// for the retained MIT notice.
//
// Weights are prepacked once at load into mma.m8n8k4 fragment order
// ([tile N/32][group K/16][lane 32] x 8B codes, one scale byte per lane and
// scale group); the permutation lives in
// vllm/model_executor/layers/fused_moe/experts/skinny_sm70_moe.py.

#include <torch/all.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>

namespace {

__device__ __forceinline__ half2 fp8e4m3_to_half2(unsigned char b) {
  const unsigned short hb =
      (((unsigned short)b & 0x80u) << 8) | (((unsigned short)b & 0x7Fu) << 7);
  const half hs =
      __hmul(__ushort_as_half(hb), __ushort_as_half(0x5C00));  // *256
  return __halves2half2(hs, hs);
}

// MXFP4 block scale: E8M0 is a bare exponent, value = 2^(b - 127). fp16
// stores exponent + 15, so the field is b - 112 and the mantissa stays 0 --
// one shift, no multiply. Callers keep the checkpoint's global factor in
// gm2, which is what holds b - 112 inside fp16's normal range (1..30).
__device__ __forceinline__ half2 e8m0_to_half2(unsigned char b) {
  const unsigned short hb = (unsigned short)(((int)b - 112) << 10);
  const half hs = __ushort_as_half(hb);
  return __halves2half2(hs, hs);
}

// Group-scale layouts a weight tile can carry. NVFP4 ships one fp8-e4m3
// scale per 16 codes; MXFP4 one E8M0 scale per 32. Everything else -- code
// packing, fragment order, the decoder, the MMA -- is identical, so the
// kernels take this as a template argument instead of duplicating them.
enum ScaleMode { SCALE_NVFP4_FP8_16 = 0, SCALE_MXFP4_E8M0_32 = 1 };

// Raw scale byte of group g and its decode, split so a caller can issue the
// load ahead of its use.
template <int MODE>
__device__ __forceinline__ uint8_t group_scale_byte(const uint8_t* sb, int g) {
  if (MODE == SCALE_MXFP4_E8M0_32) return __ldg(sb + (size_t)(g >> 1) * 32);
  return __ldg(sb + (size_t)g * 32);
}

template <int MODE>
__device__ __forceinline__ half2 decode_scale(uint8_t b) {
  if (MODE == SCALE_MXFP4_E8M0_32) return e8m0_to_half2(b);
  return fp8e4m3_to_half2(b);
}

template <int MODE>
__device__ __forceinline__ half2 group_scale(const uint8_t* sb, int g) {
  return decode_scale<MODE>(group_scale_byte<MODE>(sb, g));
}

// XOR swizzle on the low 3 bits of a k-pair index; conflict-free for the

// Alternative e2m1 decoder derived from TurboMind's cvt_f16x8_e2m1
// (Apache-2.0; 1Cat-vLLM csrc/sm70_turbomind/lmdeploy/src/turbomind/
// kernels/attention/quantization.h). Shifts sign/EM bits into fp16
// positions; the 2^14 exponent re-bias is folded into the caller's
// scale, so no extra multiply. Output half2 pairing is INTERLEAVED:
// out[i] holds codes (i, i+4) of the 8-code word.
__device__ __forceinline__ void dequant8_tm(unsigned q, half2 sc2p,
                                            half2 out[4]) {
  constexpr unsigned S = 0x80008000u, EM = 0x0E000E00u;
  unsigned v0 = ((q << 12) & S) | ((q << 9) & EM);
  unsigned v1 = ((q << 8) & S) | ((q << 5) & EM);
  unsigned v2 = ((q << 4) & S) | ((q << 1) & EM);
  unsigned v3 = (q & S) | ((q >> 3) & EM);
  out[0] = __hmul2(*reinterpret_cast<half2*>(&v0), sc2p);
  out[1] = __hmul2(*reinterpret_cast<half2*>(&v1), sc2p);
  out[2] = __hmul2(*reinterpret_cast<half2*>(&v2), sc2p);
  out[3] = __hmul2(*reinterpret_cast<half2*>(&v3), sc2p);
}

// ---------------------------------------------------------------------------
// QPN kernel: Volta-native four-quadpair mma.m8n8k4, M 1..16.
//
// The quadpairs split the N dimension: one warp instruction = four
// independent 8x8x4 MMAs sharing a single 8x4 activation A tile (the A
// fragment map depends only on lane-position inside the quadpair, so
// QP-sibling lanes hold identical A registers). MT template = number of
// 8-row A tiles (MT=2 decodes B once for M 9..16). Weights arrive
// PREPACKED in fragment order ([tile N/32][group K/16][lane 32] x 8B,
// nibbles pre-interleaved so dequant8_tm's (i, i+4) output IS the
// adjacent-k B register pair), built once at weight load by qpn_prepack in
// vllm/model_executor/layers/fused_moe/experts/skinny_sm70_moe.py.
// No smem in the main loop, no barriers except the cross-warp K-reduce
// at output (CTA = 4 warps splitting K to keep the grid at N/32).
// ---------------------------------------------------------------------------

#define SKINNY_MMA_8N8K4(C, A0, A1, B0, B1)                         \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

template <int MT>
__global__ void skinny_nvfp4_qpn(const uint8_t* __restrict__ qcodes,
                                 const uint8_t* __restrict__ qscales,
                                 const half* __restrict__ x,
                                 half* __restrict__ y, int N, int K, int M,
                                 float gscale) {
  constexpr int WARPS = 4;
  __shared__ float cs[WARPS][MT * 256];

  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int tile = blockIdx.x;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);  // A row & B local col
  const int G = K >> 4, Gq = G / WARPS;
  const int g0 = warp * Gq;
  const uint2* cb =
      reinterpret_cast<const uint2*>(qcodes) + (size_t)tile * G * 32 + lane;
  const uint8_t* sb = qscales + (size_t)tile * G * 32 + lane;

  const half2 gm2 = __float2half2_rn(gscale * 16384.f);
  float c[MT][8];
#pragma unroll
  for (int t = 0; t < MT; t++)
#pragma unroll
    for (int i = 0; i < 8; i++) c[t][i] = 0.f;

#pragma unroll 4
  for (int g = g0; g < g0 + Gq; g++) {
    const uint2 q2 = __ldcs(cb + (size_t)g * 32);
    const half2 sc2 =
        __hmul2(fp8e4m3_to_half2(__ldg(sb + (size_t)g * 32)), gm2);
    half2 b[8];
    dequant8_tm(q2.x, sc2, b + 0);  // slices 0,1 (k0..7 adjacent pairs)
    dequant8_tm(q2.y, sc2, b + 4);  // slices 2,3 (k8..15)
    const unsigned* B = reinterpret_cast<const unsigned*>(b);
#pragma unroll
    for (int t = 0; t < MT; t++) {
      const int ar = t * 8 + r;
      uint4 a01 = make_uint4(0, 0, 0, 0), a23 = make_uint4(0, 0, 0, 0);
      if (ar < M) {
        const half* xrow = x + (size_t)ar * K;
        a01 = *reinterpret_cast<const uint4*>(xrow + g * 16);
        a23 = *reinterpret_cast<const uint4*>(xrow + g * 16 + 8);
      }
      const unsigned* A0 = reinterpret_cast<const unsigned*>(&a01);
      const unsigned* A1 = reinterpret_cast<const unsigned*>(&a23);
      SKINNY_MMA_8N8K4(c[t], A0[0], A0[1], B[0], B[1]);
      SKINNY_MMA_8N8K4(c[t], A0[2], A0[3], B[2], B[3]);
      SKINNY_MMA_8N8K4(c[t], A1[0], A1[1], B[4], B[5]);
      SKINNY_MMA_8N8K4(c[t], A1[2], A1[3], B[6], B[7]);
    }
  }

  // C map (mma8_probe.cu, roles swapped): reg i of lane L ->
  //   A-row (i&2)|((L&16)?4:0)|(L&1); B-col (i&1)|(((L>>1)&1)<<1)|((i>>2)<<2)
#pragma unroll
  for (int t = 0; t < MT; t++)
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      cs[warp][(t * 8 + row) * 32 + qp * 8 + col] = c[t][i];
    }
  __syncthreads();  // the only barrier: cross-warp K reduce
  for (int e = threadIdx.x; e < MT * 256; e += blockDim.x) {
    const float v = cs[0][e] + cs[1][e] + cs[2][e] + cs[3][e];
    const int row = e >> 5, col = e & 31;
    if (row < M) y[(size_t)row * N + (size_t)tile * 32 + col] = __float2half(v);
  }
}

// ---------------------------------------------------------------------------
// Grouped MoE QPN kernel: device-side routing (permutation and group
// offsets on the device, inactive experts exit before touching their
// weights, CUDA-graph safe) around the QPN tensor-core dataflow (mma.m8n8k4
// on fragment-order prepacked weights, SPLITK warps splitting K on one N=32
// tile, NACC independent accumulator fragments). Weights are prepacked per
// expert by qpn_prepack: [E][tile N/32][group K/16][lane 32] x 8B codes plus
// the scale bytes. A rows come through the slot indirection (token-major x
// for w13, slot-major for w2).
// Routing arrives COMPACT: grid.y spans slot-count-many group slots (a
// static bound, so it captures into CUDA graphs), `gids[grp]` names the
// group's expert and `goff[grp]..goff[grp+1]` its slot range; padding
// groups carry an empty range and exit. This keeps the launch independent
// of the expert count -- with a per-expert grid, many-expert models
// (E=512, top-k 10, T=1) schedule thousands of empty blocks that cost
// more than the actual work.
// ---------------------------------------------------------------------------
// RB row blocks share one weight load: each group's codes are fetched and
// dequantized once and feed the MMAs of up to RB x 8 rows, instead of one
// re-read per 8-row pass. Every row keeps its own accumulators and the same
// K order, so the result does not depend on RB.

template <int SPLITK, int NACC, int SCALE_MODE = SCALE_NVFP4_FP8_16, int RB = 1>
__global__ void __launch_bounds__(32 * SPLITK)
    skinny_nvfp4_moe_qpn(const uint8_t* __restrict__ qcodes,
                         const uint8_t* __restrict__ qscales,
                         const float* __restrict__ gscales,
                         const half* __restrict__ x, half* __restrict__ y_slots,
                         const int* __restrict__ perm,
                         const int* __restrict__ gids,
                         const int* __restrict__ goff, int N, int K, int topk,
                         int x_slot_major) {
  constexpr int MMAX = 8;
  constexpr int ROWS = RB * MMAX;
  // Activations are staged per warp, XCH groups at a time: the four
  // quadpairs of a warp read the same A rows, so loading them straight from
  // global memory issued every load four times. Rows are padded to 40 halves
  // (80 B) so the eight rows of a fragment fall into distinct banks.
  constexpr int XCH = 2;
  constexpr int XROW = XCH * 16 + 8;
  __shared__ const half* xrows[ROWS];
  __shared__ int slots[ROWS];
  // The activation stage (used while computing; decode, RB = 1, reads A
  // directly and needs none) and the split-K reduction buffer (used after)
  // share one allocation, which keeps two 512-thread blocks resident on a
  // 64 KiB-shared Turing SM.
  constexpr int XS_BYTES = (RB == 1 ? 1 : SPLITK) * RB * MMAX * XROW * 2;
  constexpr int CS_BYTES = SPLITK * 256 * 4;
  __shared__ __align__(
      16) unsigned char smem[XS_BYTES > CS_BYTES ? XS_BYTES : CS_BYTES];
  auto xs = reinterpret_cast<half(*)[RB][MMAX][XROW]>(smem);
  auto cs = reinterpret_cast<float (*)[256]>(smem);

  const int grp = blockIdx.y;
  const int beg = goff[grp];
  const int cnt = goff[grp + 1] - beg;
  if (cnt <= 0) return;  // block-uniform: padding group, no weight read
  const int e = gids[grp];

  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int tile = blockIdx.x;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int G = K >> 4, Gq = G / SPLITK;
  const int g0 = warp * Gq;
  const uint2* cb = reinterpret_cast<const uint2*>(qcodes) +
                    ((size_t)e * (N >> 5) + tile) * G * 32 + lane;
  // MXFP4 keeps one scale per 32 codes, so its table is half as long.
  const int SG = (SCALE_MODE == SCALE_MXFP4_E8M0_32) ? (G >> 1) : G;
  const uint8_t* sb = qscales + ((size_t)e * (N >> 5) + tile) * SG * 32 + lane;
  const half2 gm2 = __float2half2_rn(gscales[e] * 16384.f);

  // An expert with more than ROWS slots (hash routing at decode, large
  // prefill chunks) takes one pass per ROWS rows, each re-reading this
  // tile's weights; within a pass the weights are read once.
  for (int base = 0; base < cnt; base += ROWS) {
    const int rows = min(ROWS, cnt - base);
    const int blocks = (rows + MMAX - 1) / MMAX;
    __syncthreads();  // previous pass done with slots/xrows/cs
    if (threadIdx.x < ROWS) {
      const int m = threadIdx.x;
      const int slot = m < rows ? perm[beg + base + m] : 0;
      slots[m] = slot;
      xrows[m] = x + (size_t)(x_slot_major ? slot : slot / topk) * K;
    }
    __syncthreads();
    float c[RB][NACC][8];
#pragma unroll
    for (int bl = 0; bl < RB; bl++)
#pragma unroll
      for (int a = 0; a < NACC; a++)
#pragma unroll
        for (int i = 0; i < 8; i++) c[bl][a][i] = 0.f;

    if constexpr (RB == 1) {
      // Decode (at most 8 rows per expert): staging costs more than the
      // repeated loads it saves, so A comes straight from global memory.
      const half* xr = r < rows ? xrows[r] : nullptr;
#pragma unroll 4
      for (int g = g0; g < g0 + Gq; g++) {
        const uint2 q2 = __ldcs(cb + (size_t)g * 32);
        const half2 sc2 = __hmul2(group_scale<SCALE_MODE>(sb, g), gm2);
        half2 bq[8];
        dequant8_tm(q2.x, sc2, bq + 0);
        dequant8_tm(q2.y, sc2, bq + 4);
        const unsigned* B = reinterpret_cast<const unsigned*>(bq);
        uint4 a01 = make_uint4(0, 0, 0, 0), a23 = make_uint4(0, 0, 0, 0);
        if (xr) {
          a01 = *reinterpret_cast<const uint4*>(xr + g * 16);
          a23 = *reinterpret_cast<const uint4*>(xr + g * 16 + 8);
        }
        const unsigned* A0 = reinterpret_cast<const unsigned*>(&a01);
        const unsigned* A1 = reinterpret_cast<const unsigned*>(&a23);
        SKINNY_MMA_8N8K4(c[0][0], A0[0], A0[1], B[0], B[1]);
        SKINNY_MMA_8N8K4(c[0][1 % NACC], A0[2], A0[3], B[2], B[3]);
        SKINNY_MMA_8N8K4(c[0][2 % NACC], A1[0], A1[1], B[4], B[5]);
        SKINNY_MMA_8N8K4(c[0][3 % NACC], A1[2], A1[3], B[6], B[7]);
      }
    } else {
      // Lane l stages 16 B of row (l >> 2) of each row block per chunk. The
      // next chunk's codes and scales -- streamed from DRAM, unlike the
      // activation rows every tile shares through L2 -- are loaded while the
      // current one computes, hiding the latency that dominated the prefill
      // stalls.
      const int srow = lane >> 2, scol = (lane & 3) * 8;
      const int gend = g0 + Gq;
      // A warp's slice may end on an odd group (K/16 = splitk, for instance),
      // so every read of a chunk's second group is bounded by gend. The guards
      // are uniform across the warp and fall away when Gq is even.
      uint2 qv[XCH];
      uint8_t sv[XCH];
      auto load_weights = [&](int gc) {
#pragma unroll
        for (int gi = 0; gi < XCH; gi++) {
          if (gi > 0 && gc + gi >= gend) break;
          qv[gi] = __ldcs(cb + (size_t)(gc + gi) * 32);
          sv[gi] = group_scale_byte<SCALE_MODE>(sb, gc + gi);
        }
      };
      load_weights(g0);
      for (int gc = g0; gc < gend; gc += XCH) {
        const int gcnt = min(XCH, gend - gc);
#pragma unroll
        for (int bl = 0; bl < RB; bl++) {
          if (bl > 0 && bl >= blocks) break;  // block-uniform
          const int row = bl * MMAX + srow;
          uint4 v = make_uint4(0, 0, 0, 0);
          // scol spans 8 halves inside the chunk, so it belongs to group
          // gc + scol / 16; skip it when that group is past the slice.
          if (row < rows && scol / 16 < gcnt)
            v = *reinterpret_cast<const uint4*>(xrows[row] + gc * 16 + scol);
          *reinterpret_cast<uint4*>(&xs[warp][bl][srow][scol]) = v;
        }
        uint2 q[XCH];
        uint8_t s[XCH];
#pragma unroll
        for (int gi = 0; gi < XCH; gi++) {
          if (gi > 0 && gi >= gcnt) break;
          q[gi] = qv[gi];
          s[gi] = sv[gi];
        }
        __syncwarp();
        if (gc + XCH < gend) load_weights(gc + XCH);
#pragma unroll
        for (int gi = 0; gi < XCH; gi++) {
          if (gi > 0 && gi >= gcnt) break;
          const uint2 q2 = q[gi];
          const half2 sc2 = __hmul2(decode_scale<SCALE_MODE>(s[gi]), gm2);
          half2 bq[8];
          dequant8_tm(q2.x, sc2, bq + 0);
          dequant8_tm(q2.y, sc2, bq + 4);
          const unsigned* B = reinterpret_cast<const unsigned*>(bq);
#pragma unroll
          for (int bl = 0; bl < RB; bl++) {
            // Block 0 always has rows; only later blocks can be empty (block-
            // uniform), and keeping block 0 unguarded leaves RB = 1
            // branch-free.
            if (bl > 0 && bl >= blocks) break;
            const uint4 a01 =
                *reinterpret_cast<const uint4*>(&xs[warp][bl][r][gi * 16]);
            const uint4 a23 =
                *reinterpret_cast<const uint4*>(&xs[warp][bl][r][gi * 16 + 8]);
            const unsigned* A0 = reinterpret_cast<const unsigned*>(&a01);
            const unsigned* A1 = reinterpret_cast<const unsigned*>(&a23);
            SKINNY_MMA_8N8K4(c[bl][0], A0[0], A0[1], B[0], B[1]);
            SKINNY_MMA_8N8K4(c[bl][1 % NACC], A0[2], A0[3], B[2], B[3]);
            SKINNY_MMA_8N8K4(c[bl][2 % NACC], A1[0], A1[1], B[4], B[5]);
            SKINNY_MMA_8N8K4(c[bl][3 % NACC], A1[2], A1[3], B[6], B[7]);
          }
        }
        __syncwarp();  // chunk consumed before the next one overwrites xs
      }
    }

    // Other warps may still read their stage, which the reduction buffer
    // overlaps.
    if constexpr (RB > 1) __syncthreads();
#pragma unroll
    for (int bl = 0; bl < RB; bl++) {
      if (bl > 0 && bl >= blocks) break;  // block-uniform: barriers match
#pragma unroll
      for (int a = 1; a < NACC; a++)
#pragma unroll
        for (int i = 0; i < 8; i++) c[bl][0][i] += c[bl][a][i];
      if constexpr (SPLITK == 1) {
#pragma unroll
        for (int i = 0; i < 8; i++) {
          const int row =
              bl * MMAX + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
          const int col =
              qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
          if (row < rows)
            y_slots[(size_t)slots[row] * N + (size_t)tile * 32 + col] =
                __float2half(c[bl][0][i]);
        }
      } else {
        if (bl > 0) __syncthreads();  // previous block done reading cs
#pragma unroll
        for (int i = 0; i < 8; i++) {
          const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
          const int col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
          cs[warp][row * 32 + qp * 8 + col] = c[bl][0][i];
        }
        __syncthreads();
        for (int t = threadIdx.x; t < 256; t += blockDim.x) {
          float v = 0.f;
#pragma unroll
          for (int w = 0; w < SPLITK; w++) v += cs[w][t];
          const int row = bl * MMAX + (t >> 5), col = t & 31;
          if (row < rows)
            y_slots[(size_t)slots[row] * N + (size_t)tile * 32 + col] =
                __float2half(v);
        }
      }
    }
  }
}

// 4-N-tile (128-col) SPLITK=1 grouped MoE QPN kernel for K=128 (e.g. Qwen4 w2).
// Cuts grid by 4x, boosts occupancy to 64 warps/SM, cooperatively stages
// inter[8][128] once into smem, software-pipelines weights, and writes
// coalesced 16B uint4 outputs with zero epilogue __syncthreads().
template <int SCALE_MODE = SCALE_NVFP4_FP8_16>
__global__ void __launch_bounds__(128, 8) skinny_nvfp4_moe_qpn_w2_nt4(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ x,
    half* __restrict__ y_slots, const int* __restrict__ perm,
    const int* __restrict__ gids, const int* __restrict__ goff, int N) {
  __shared__ int slots[8];
  __shared__ __align__(16) half xs[8][136];
  __shared__ __align__(16) half ys[4][8][32];

  const int grp = blockIdx.y;
  const int beg = goff[grp];
  const int cnt = goff[grp + 1] - beg;
  if (cnt <= 0) return;
  const int e = gids[grp];

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int tile = blockIdx.x * 4 + warp;
  const int ntiles = N >> 5;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  constexpr int G = 8;
  const uint2* cb = reinterpret_cast<const uint2*>(qcodes) +
                    ((size_t)e * ntiles + tile) * G * 32 + lane;
  const int SG = (SCALE_MODE == SCALE_MXFP4_E8M0_32) ? 4 : 8;
  const uint8_t* sb = qscales + ((size_t)e * ntiles + tile) * SG * 32 + lane;
  const half2 gm2 = __float2half2_rn(gscales[e] * 16384.f);

  for (int base = 0; base < cnt; base += 8) {
    const int rows = min(8, cnt - base);
    if (base > 0) __syncthreads();
    if (tid < 8) slots[tid] = tid < rows ? perm[beg + base + tid] : 0;
    __syncthreads();

    const int sr = tid >> 4;
    const int sc = (tid & 15) * 8;
    *reinterpret_cast<uint4*>(&xs[sr][sc]) =
        sr < rows ? __ldg(reinterpret_cast<const uint4*>(
                        x + (size_t)slots[sr] * 128 + sc))
                  : make_uint4(0, 0, 0, 0);
    __syncthreads();

    float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint2 q_next = __ldcs(cb);
    uint8_t s_next = group_scale_byte<SCALE_MODE>(sb, 0);
#pragma unroll
    for (int g = 0; g < 8; g++) {
      const uint2 q2 = q_next;
      const uint8_t sb_val = s_next;
      if (g + 1 < 8) {
        q_next = __ldcs(cb + (size_t)(g + 1) * 32);
        s_next = group_scale_byte<SCALE_MODE>(sb, g + 1);
      }
      const half2 sc2 = __hmul2(decode_scale<SCALE_MODE>(sb_val), gm2);
      half2 bq[8];
      dequant8_tm(q2.x, sc2, bq + 0);
      dequant8_tm(q2.y, sc2, bq + 4);
      const unsigned* B = reinterpret_cast<const unsigned*>(bq);
      const uint4 a01 = *reinterpret_cast<const uint4*>(&xs[r][g * 16]);
      const uint4 a23 = *reinterpret_cast<const uint4*>(&xs[r][g * 16 + 8]);
      const unsigned* A0 = reinterpret_cast<const unsigned*>(&a01);
      const unsigned* A1 = reinterpret_cast<const unsigned*>(&a23);
      SKINNY_MMA_8N8K4(c, A0[0], A0[1], B[0], B[1]);
      SKINNY_MMA_8N8K4(c, A0[2], A0[3], B[2], B[3]);
      SKINNY_MMA_8N8K4(c, A1[0], A1[1], B[4], B[5]);
      SKINNY_MMA_8N8K4(c, A1[2], A1[3], B[6], B[7]);
    }

#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int col =
          qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      ys[warp][row][col] = __float2half(c[i]);
    }
    __syncwarp();
    const int wr = lane >> 2;
    const int wc = (lane & 3) * 8;
    if (wr < rows) {
      *reinterpret_cast<uint4*>(y_slots + (size_t)slots[wr] * N +
                                (size_t)tile * 32 + wc) =
          *reinterpret_cast<const uint4*>(&ys[warp][wr][wc]);
    }
  }
}

// Fused W13 (gate+up) + SiLU*mul grouped MoE QPN kernel for decode (RB=1).
// Each CTA computes BOTH gate tile `tile` and up tile `tile + N_half/32`,
// loading activation rows `x` ONCE instead of twice, reusing a single 16 KB
// `cs[SPLITK][256]` smem reduction buffer (first for gate, then for up),
// and writing SiLU(half(gate)) * half(up) directly to `inter_slots[S, N_half]`.
template <int SPLITK, int SCALE_MODE = SCALE_NVFP4_FP8_16>
__global__ void __launch_bounds__(32 * SPLITK) skinny_nvfp4_moe_qpn_w13_silu(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ x,
    half* __restrict__ inter_slots, const int* __restrict__ perm,
    const int* __restrict__ gids, const int* __restrict__ goff, int N_half,
    int K, int topk) {
  constexpr int MMAX = 8;
  __shared__ const half* xrows[MMAX];
  __shared__ int slots[MMAX];
  __shared__ __align__(16) float cs[SPLITK][256];

  const int grp = blockIdx.y;
  const int beg = goff[grp];
  const int cnt = goff[grp + 1] - beg;
  if (cnt <= 0) return;
  const int e = gids[grp];

  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int tile = blockIdx.x;
  const int half_tiles = N_half >> 5;
  const int total_tiles = half_tiles * 2;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int G = K >> 4, Gq = G / SPLITK;
  const int g0 = warp * Gq;
  const uint2* cb_g = reinterpret_cast<const uint2*>(qcodes) +
                      ((size_t)e * total_tiles + tile) * G * 32 + lane;
  const uint2* cb_u = reinterpret_cast<const uint2*>(qcodes) +
                      ((size_t)e * total_tiles + tile + half_tiles) * G * 32 +
                      lane;
  const int SG = (SCALE_MODE == SCALE_MXFP4_E8M0_32) ? (G >> 1) : G;
  const uint8_t* sb_g =
      qscales + ((size_t)e * total_tiles + tile) * SG * 32 + lane;
  const uint8_t* sb_u =
      qscales + ((size_t)e * total_tiles + tile + half_tiles) * SG * 32 + lane;
  const half2 gm2 = __float2half2_rn(gscales[e] * 16384.f);

  for (int base = 0; base < cnt; base += MMAX) {
    const int rows = min(MMAX, cnt - base);
    __syncthreads();
    if (threadIdx.x < MMAX) {
      const int m = threadIdx.x;
      const int slot = m < rows ? perm[beg + base + m] : 0;
      slots[m] = slot;
      xrows[m] = x + (size_t)(slot / topk) * K;
    }
    __syncthreads();

    float cg[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float cu[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const half* xr = r < rows ? xrows[r] : nullptr;
#pragma unroll 4
    for (int g = g0; g < g0 + Gq; g++) {
      uint4 a01 = make_uint4(0, 0, 0, 0), a23 = make_uint4(0, 0, 0, 0);
      if (xr) {
        a01 = __ldg(reinterpret_cast<const uint4*>(xr + g * 16));
        a23 = __ldg(reinterpret_cast<const uint4*>(xr + g * 16 + 8));
      }
      const unsigned* A0 = reinterpret_cast<const unsigned*>(&a01);
      const unsigned* A1 = reinterpret_cast<const unsigned*>(&a23);

      const uint2 qg = __ldcs(cb_g + (size_t)g * 32);
      const half2 scg = __hmul2(group_scale<SCALE_MODE>(sb_g, g), gm2);
      half2 bg[8];
      dequant8_tm(qg.x, scg, bg + 0);
      dequant8_tm(qg.y, scg, bg + 4);
      const unsigned* Bg = reinterpret_cast<const unsigned*>(bg);
      SKINNY_MMA_8N8K4(cg, A0[0], A0[1], Bg[0], Bg[1]);
      SKINNY_MMA_8N8K4(cg, A0[2], A0[3], Bg[2], Bg[3]);
      SKINNY_MMA_8N8K4(cg, A1[0], A1[1], Bg[4], Bg[5]);
      SKINNY_MMA_8N8K4(cg, A1[2], A1[3], Bg[6], Bg[7]);

      const uint2 qu = __ldcs(cb_u + (size_t)g * 32);
      const half2 scu = __hmul2(group_scale<SCALE_MODE>(sb_u, g), gm2);
      half2 bu[8];
      dequant8_tm(qu.x, scu, bu + 0);
      dequant8_tm(qu.y, scu, bu + 4);
      const unsigned* Bu = reinterpret_cast<const unsigned*>(bu);
      SKINNY_MMA_8N8K4(cu, A0[0], A0[1], Bu[0], Bu[1]);
      SKINNY_MMA_8N8K4(cu, A0[2], A0[3], Bu[2], Bu[3]);
      SKINNY_MMA_8N8K4(cu, A1[0], A1[1], Bu[4], Bu[5]);
      SKINNY_MMA_8N8K4(cu, A1[2], A1[3], Bu[6], Bu[7]);
    }

    // Pass 1: reduce gate across SPLITK warps into thread-local register.
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      cs[warp][row * 32 + qp * 8 + col] = cg[i];
    }
    __syncthreads();
    float vg_saved = 0.f;
    if (threadIdx.x < 256) {
      float vg = 0.f;
#pragma unroll
      for (int w = 0; w < SPLITK; w++) vg += cs[w][threadIdx.x];
      vg_saved = vg;
    }
    __syncthreads();

    // Pass 2: reduce up across SPLITK warps and apply exact
    // SiLU(half(g))*half(u).
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      cs[warp][row * 32 + qp * 8 + col] = cu[i];
    }
    __syncthreads();
    if (threadIdx.x < 256) {
      const int row = threadIdx.x >> 5, col = threadIdx.x & 31;
      if (row < rows) {
        float vu = 0.f;
#pragma unroll
        for (int w = 0; w < SPLITK; w++) vu += cs[w][threadIdx.x];
        const float gf = __half2float(__float2half_rn(vg_saved));
        const float uf = __half2float(__float2half_rn(vu));
        const float act = (gf / (1.0f + expf(-gf))) * uf;
        inter_slots[(size_t)slots[row] * N_half + (size_t)tile * 32 + col] =
            __float2half_rn(act);
      }
    }
  }
}

// 3-in-1 fused W2 + shared_down_gated + weighted_reduce for Qwen4-35B TP4
// decode (K=128, N=2048, topk=8, 1 <= M <= 40).
// Grid = <<<64, 1024>>> (32 warps/CTA):
//   - Warps 0..27 (28 warps): grouped NVFP4 W2 directly into smem
//     `values[MaxM*8][32]` (ZERO y2 HBM write/read!).
//   - Warps 28..31 (4 warps, 128 threads): `shared_down_gated` in parallel via
//     `bar.sync 1, 128`, writing `s_shared[MaxM][32]`.
//   - Single `__syncthreads()` joins both halves; epilogue outputs
//     `half(weighted_routed) + shared_h` directly into `out[M, 2048]`.
template <int MaxM, int SCALE_MODE = SCALE_NVFP4_FP8_16>
__global__ void __launch_bounds__(1024, 1)
    skinny_nvfp4_moe_qpn_w2_reduce_shared(
        const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
        const float* __restrict__ gscales, const half* __restrict__ inter,
        const float* __restrict__ topk_weights, const int* __restrict__ perm,
        const int* __restrict__ gids, const int* __restrict__ goff,
        const half* __restrict__ hidden_x, const half* __restrict__ shared_act,
        const half* __restrict__ shared_down_w,
        const half* __restrict__ shared_gate_w, half* __restrict__ out,
        int tokens) {
  constexpr int kHidden = 2048;
  constexpr int kInter = 128;
  constexpr int kTopK = 8;
  constexpr int kNTiles = kHidden / 32;  // 64
  constexpr int kW2Warps = 28;
  constexpr int kSG = (SCALE_MODE == SCALE_MXFP4_E8M0_32) ? 4 : 8;

  __shared__ __align__(16) half values[MaxM * kTopK][32];
  __shared__ half s_gate[MaxM];
  __shared__ __align__(16) half s_act[MaxM][kInter + 8];
  __shared__ float s_sh_red[3][8][32];
  __shared__ __align__(16) half s_shared[MaxM][32];

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int tile = blockIdx.x;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int col = qp * 8 + r;
  const int num_slots = tokens * kTopK;

  if (warp < kW2Warps) {
    for (int grp = warp; grp < num_slots; grp += kW2Warps) {
      const int beg = goff[grp];
      const int cnt = goff[grp + 1] - beg;
      if (cnt <= 0) break;
      const int e = gids[grp];
      const uint2* cb = reinterpret_cast<const uint2*>(qcodes) +
                        ((size_t)e * kNTiles + tile) * 8 * 32 + lane;
      const uint8_t* sb =
          qscales + ((size_t)e * kNTiles + tile) * kSG * 32 + lane;
      const half2 gm2 = __float2half2_rn(gscales[e] * 16384.f);

      for (int base = 0; base < cnt; base += 8) {
        const int rows = min(8, cnt - base);
        const int my_slot = r < rows ? perm[beg + base + r] : 0;
        const half* xr =
            r < rows ? (inter + (size_t)my_slot * kInter) : nullptr;

        float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        uint2 q_next = __ldcs(cb);
        uint8_t s_next = group_scale_byte<SCALE_MODE>(sb, 0);
#pragma unroll
        for (int g = 0; g < 8; g++) {
          const uint2 q2 = q_next;
          const uint8_t sb_val = s_next;
          if (g + 1 < 8) {
            q_next = __ldcs(cb + (size_t)(g + 1) * 32);
            s_next = group_scale_byte<SCALE_MODE>(sb, g + 1);
          }
          const half2 sc2 = __hmul2(decode_scale<SCALE_MODE>(sb_val), gm2);
          half2 bq[8];
          dequant8_tm(q2.x, sc2, bq + 0);
          dequant8_tm(q2.y, sc2, bq + 4);
          const unsigned* B = reinterpret_cast<const unsigned*>(bq);
          uint4 a01 = make_uint4(0, 0, 0, 0), a23 = make_uint4(0, 0, 0, 0);
          if (xr) {
            a01 = __ldg(reinterpret_cast<const uint4*>(xr + g * 16));
            a23 = __ldg(reinterpret_cast<const uint4*>(xr + g * 16 + 8));
          }
          const unsigned* A0 = reinterpret_cast<const unsigned*>(&a01);
          const unsigned* A1 = reinterpret_cast<const unsigned*>(&a23);
          SKINNY_MMA_8N8K4(c, A0[0], A0[1], B[0], B[1]);
          SKINNY_MMA_8N8K4(c, A0[2], A0[3], B[2], B[3]);
          SKINNY_MMA_8N8K4(c, A1[0], A1[1], B[4], B[5]);
          SKINNY_MMA_8N8K4(c, A1[2], A1[3], B[6], B[7]);
        }

#pragma unroll
        for (int i = 0; i < 8; i++) {
          const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
          const int src_lane = (row & 3) | ((row & 4) << 2);
          const int slot = __shfl_sync(0xffffffffu, my_slot, src_lane);
          if (row < rows) {
            const int cc =
                qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
            values[slot][cc] = __float2half_rn(c[i]);
          }
        }
      }
    }
  } else {
    // Warps 28..31 (4 warps = 128 threads): shared_down_gated overlapped with
    // W2.
    const int sw = warp - kW2Warps;
    const int stid = sw * 32 + lane;
    for (int rr = sw; rr < tokens; rr += 4) {
      const half* xrow = hidden_x + (size_t)rr * kHidden;
      float gsum = 0.0f;
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const uint4 gw = __ldg(reinterpret_cast<const uint4*>(
            shared_gate_w + (s * 32 + lane) * 8));
        const uint4 xv =
            __ldg(reinterpret_cast<const uint4*>(xrow + (s * 32 + lane) * 8));
        const half* xh = reinterpret_cast<const half*>(&xv);
        const half* wh = reinterpret_cast<const half*>(&gw);
#pragma unroll
        for (int j = 0; j < 8; ++j)
          gsum = __fmaf_rn(__half2float(xh[j]), __half2float(wh[j]), gsum);
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        gsum = __fadd_rn(gsum, __shfl_down_sync(0xffffffffu, gsum, off));
      if (lane == 0) {
        const float rounded = __half2float(__float2half_rn(gsum));
        s_gate[rr] = __float2half_rn(1.0f / (1.0f + expf(-rounded)));
      }
    }
    for (int idx = stid * 8; idx < tokens * kInter; idx += 128 * 8) {
      const int rr = idx / kInter, kk = idx % kInter;
      *reinterpret_cast<uint4*>(&s_act[rr][kk]) =
          __ldg(reinterpret_cast<const uint4*>(shared_act +
                                               (size_t)rr * kInter + kk));
    }
    // Load shared_down_w once into registers and reuse across all 8-row groups.
    const half* wrow = shared_down_w + (size_t)(tile * 32 + col) * kInter;
    uint4 wlo[2], whi[2];
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      const int g = sw * 2 + s;
      wlo[s] = __ldcs(reinterpret_cast<const uint4*>(wrow + g * 16));
      whi[s] = __ldcs(reinterpret_cast<const uint4*>(wrow + g * 16 + 8));
    }
    asm volatile("bar.sync 1, 128;" ::: "memory");

    for (int first_row = 0; first_row < tokens; first_row += 8) {
      const int gm = min(8, tokens - first_row);
      float sh_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const int g = sw * 2 + s;
        uint4 a = make_uint4(0, 0, 0, 0), b = a;
        if (r < gm) {
          a = *reinterpret_cast<const uint4*>(&s_act[first_row + r][g * 16]);
          b = *reinterpret_cast<const uint4*>(
              &s_act[first_row + r][g * 16 + 8]);
        }
        SKINNY_MMA_8N8K4(sh_acc, a.x, a.y, wlo[s].x, wlo[s].y);
        SKINNY_MMA_8N8K4(sh_acc, a.z, a.w, wlo[s].z, wlo[s].w);
        SKINNY_MMA_8N8K4(sh_acc, b.x, b.y, whi[s].x, whi[s].y);
        SKINNY_MMA_8N8K4(sh_acc, b.z, b.w, whi[s].z, whi[s].w);
      }
      if (first_row > 0) asm volatile("bar.sync 1, 128;" ::: "memory");
      if (sw > 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) s_sh_red[sw - 1][i][lane] = sh_acc[i];
      }
      asm volatile("bar.sync 1, 128;" ::: "memory");
      if (sw == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
          const int cc =
              qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
          if (rr < gm) {
            float sum = sh_acc[i];
#pragma unroll
            for (int w = 0; w < 3; ++w)
              sum = __fadd_rn(sum, s_sh_red[w][i][lane]);
            s_shared[first_row + rr][cc] =
                __hmul(__float2half_rn(sum), s_gate[first_row + rr]);
          }
        }
      }
    }
  }

  __syncthreads();
  for (int idx = tid; idx < tokens * 32; idx += 1024) {
    const int token = idx >> 5, cc = idx & 31;
    float weighted = 0.0f;
#pragma unroll
    for (int slot = 0; slot < kTopK; ++slot) {
      weighted = fmaf(__half2float(values[token * kTopK + slot][cc]),
                      __ldg(topk_weights + token * kTopK + slot), weighted);
    }
    const half routed_h = __float2half_rn(weighted);
    const half shared_h = s_shared[token][cc];
    out[(size_t)token * kHidden + tile * 32 + cc] = __float2half_rn(
        __fadd_rn(__half2float(routed_h), __half2float(shared_h)));
  }
}

// y_slots[S, N] (S = tokens*topk, slot-major) = x[row(slot)] @ W[expert(slot)]
// with W in per-expert QPN fragment order (see qpn_prepack).

#undef SKINNY_MMA_8N8K4

}  // namespace

torch::Tensor skinny_qpn_gemm_sm70(torch::Tensor x, torch::Tensor qcodes,
                                   torch::Tensor qscales, double gscale,
                                   int64_t n) {
  const int64_t m = x.size(0), k = x.size(1);
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kHalf && x.is_contiguous());
  TORCH_CHECK(qcodes.is_cuda() && qcodes.dtype() == torch::kUInt8 &&
              qcodes.is_contiguous());
  TORCH_CHECK(qscales.is_cuda() && qscales.dtype() == torch::kUInt8 &&
              qscales.is_contiguous());
  TORCH_CHECK(m >= 1 && m <= 16, "qpn supports M 1..16, got ", m);
  TORCH_CHECK(k % 64 == 0, "K % 64 (4-warp split of 16-k groups)");
  TORCH_CHECK(n % 32 == 0, "N % 32");
  TORCH_CHECK(qcodes.numel() == n * (k >> 1), "qpn codes size");
  TORCH_CHECK(qscales.numel() == n * (k >> 4), "qpn scales size");
  auto y = torch::empty({m, n}, x.options());
  auto stream = at::cuda::getCurrentCUDAStream();
  if (m <= 8)
    skinny_nvfp4_qpn<1><<<dim3((int)(n / 32)), dim3(128), 0, stream>>>(
        qcodes.data_ptr<uint8_t>(), qscales.data_ptr<uint8_t>(),
        reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<half*>(y.data_ptr<at::Half>()), (int)n, (int)k, (int)m,
        (float)gscale);
  else
    skinny_nvfp4_qpn<2><<<dim3((int)(n / 32)), dim3(128), 0, stream>>>(
        qcodes.data_ptr<uint8_t>(), qscales.data_ptr<uint8_t>(),
        reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<half*>(y.data_ptr<at::Half>()), (int)n, (int)k, (int)m,
        (float)gscale);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

void skinny_moe_qpn_sm70(torch::Tensor x, torch::Tensor qcodes,
                         torch::Tensor qscales, torch::Tensor gscales,
                         torch::Tensor perm, torch::Tensor gids,
                         torch::Tensor goff, int64_t topk,
                         torch::Tensor y_slots, bool x_slot_major,
                         int64_t num_tokens, int64_t splitk, int64_t nacc,
                         int64_t scale_mode) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kHalf && x.is_contiguous());
  const c10::cuda::CUDAGuard device_guard(x.device());
  TORCH_CHECK(x.dim() == 2 && y_slots.dim() == 2,
              "x and output must be matrices");
  for (const auto& tensor :
       {qcodes, qscales, gscales, perm, gids, goff, y_slots}) {
    TORCH_CHECK(tensor.device() == x.device(),
                "all skinny MoE tensors must share a device");
  }
  TORCH_CHECK(num_tokens > 0 && topk > 0 && topk <= 65535,
              "positive token count and supported routing width are required");
  TORCH_CHECK(num_tokens <= 65535 / topk, "routing slots exceed CUDA grid-y");
  TORCH_CHECK(splitk == 1 || splitk == 2 || splitk == 4 || splitk == 8 ||
                  splitk == 10 || splitk == 16,
              "unsupported split-K specialization");
  TORCH_CHECK(nacc == 1 || (nacc == 2 && splitk != 10),
              "unsupported accumulator specialization");
  TORCH_CHECK(gscales.dim() == 1 && gscales.numel() > 0,
              "expert scales must be nonempty");
  TORCH_CHECK(qcodes.is_cuda() && qcodes.dtype() == torch::kUInt8 &&
              qcodes.is_contiguous());
  TORCH_CHECK(qscales.is_cuda() && qscales.dtype() == torch::kUInt8 &&
              qscales.is_contiguous());
  TORCH_CHECK(gscales.is_cuda() && gscales.dtype() == torch::kFloat &&
              gscales.is_contiguous());
  TORCH_CHECK(perm.is_cuda() && perm.dtype() == torch::kInt &&
              perm.is_contiguous());
  TORCH_CHECK(gids.is_cuda() && gids.dtype() == torch::kInt &&
              gids.is_contiguous());
  TORCH_CHECK(goff.is_cuda() && goff.dtype() == torch::kInt &&
              goff.is_contiguous());
  TORCH_CHECK(y_slots.is_cuda() && y_slots.dtype() == torch::kHalf &&
              y_slots.is_contiguous());
  const int64_t T = num_tokens, K = x.size(1);
  const int64_t E = gscales.size(0), N = y_slots.size(1);
  const int64_t S = T * topk;
  TORCH_CHECK(x.size(0) == (x_slot_major ? S : T), "x rows mismatch");
  TORCH_CHECK(qcodes.numel() == E * N * (K >> 1), "qpn codes size");
  TORCH_CHECK(
      scale_mode == SCALE_NVFP4_FP8_16 || scale_mode == SCALE_MXFP4_E8M0_32,
      "scale_mode 0 (NVFP4 fp8/16) or 1 (MXFP4 e8m0/32)");
  // One scale per 16 codes for NVFP4, per 32 for MXFP4.
  const int64_t sh = 4 + scale_mode;
  TORCH_CHECK(qscales.numel() == E * N * (K >> sh), "qpn scales size");
  TORCH_CHECK(gids.size(0) == S && goff.size(0) == S + 1,
              "compact routing size");
  TORCH_CHECK(perm.size(0) == S && y_slots.size(0) == S);
  TORCH_CHECK(S <= 65535, "grouped qpn MoE: tokens * topk = ", S,
              " exceeds the CUDA grid y limit");
  TORCH_CHECK(K % 64 == 0 && (K / 16) % splitk == 0,
              "K/16 must split into splitk equal slices");
  TORCH_CHECK(N % 32 == 0, "N % 32");
  const dim3 grid((unsigned)(N / 32), (unsigned)S);
  auto stream = at::cuda::getCurrentCUDAStream();
  // Row blocks per weight load, from the mean rows per expert: one block
  // while experts see at most 8 rows (decode), two for prefill chunks. Four
  // need ~80 registers (halving the resident blocks per SM) and more shared
  // memory than the static 48 KiB for SPLITK 16.
  const int64_t mean_rows = (S + E - 1) / E;
  const int rb = mean_rows > 8 ? 2 : 1;

#define LAUNCH_MOE_QPN_R(SPv, NAv, SMv, RBv)                                \
  skinny_nvfp4_moe_qpn<SPv, NAv, SMv, RBv>                                  \
      <<<grid, dim3(32 * SPv), 0, stream>>>(                                \
          qcodes.data_ptr<uint8_t>(), qscales.data_ptr<uint8_t>(),          \
          gscales.data_ptr<float>(),                                        \
          reinterpret_cast<const half*>(x.data_ptr<at::Half>()),            \
          reinterpret_cast<half*>(y_slots.data_ptr<at::Half>()),            \
          perm.data_ptr<int>(), gids.data_ptr<int>(), goff.data_ptr<int>(), \
          (int)N, (int)K, (int)topk, x_slot_major ? 1 : 0)

#define LAUNCH_MOE_QPN_S(SPv, NAv, SMv)   \
  do {                                    \
    if (rb == 2)                          \
      LAUNCH_MOE_QPN_R(SPv, NAv, SMv, 2); \
    else                                  \
      LAUNCH_MOE_QPN_R(SPv, NAv, SMv, 1); \
  } while (0)

#define LAUNCH_MOE_QPN(SPv, NAv)                       \
  do {                                                 \
    if (scale_mode == SCALE_MXFP4_E8M0_32)             \
      LAUNCH_MOE_QPN_S(SPv, NAv, SCALE_MXFP4_E8M0_32); \
    else                                               \
      LAUNCH_MOE_QPN_S(SPv, NAv, SCALE_NVFP4_FP8_16);  \
  } while (0)

  const int key = (int)(splitk * 10 + nacc);
  switch (key) {
    case 11:
      if (rb == 1 && K == 128 && N % 128 == 0 && x_slot_major &&
          reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(y_slots.data_ptr()) % 16 == 0) {
        const dim3 grid_nt4((unsigned)(N / 128), (unsigned)S);
        if (scale_mode == SCALE_MXFP4_E8M0_32) {
          skinny_nvfp4_moe_qpn_w2_nt4<SCALE_MXFP4_E8M0_32>
              <<<grid_nt4, dim3(128), 0, stream>>>(
                  qcodes.data_ptr<uint8_t>(), qscales.data_ptr<uint8_t>(),
                  gscales.data_ptr<float>(),
                  reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
                  reinterpret_cast<half*>(y_slots.data_ptr<at::Half>()),
                  perm.data_ptr<int>(), gids.data_ptr<int>(),
                  goff.data_ptr<int>(), (int)N);
        } else {
          skinny_nvfp4_moe_qpn_w2_nt4<SCALE_NVFP4_FP8_16>
              <<<grid_nt4, dim3(128), 0, stream>>>(
                  qcodes.data_ptr<uint8_t>(), qscales.data_ptr<uint8_t>(),
                  gscales.data_ptr<float>(),
                  reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
                  reinterpret_cast<half*>(y_slots.data_ptr<at::Half>()),
                  perm.data_ptr<int>(), gids.data_ptr<int>(),
                  goff.data_ptr<int>(), (int)N);
        }
      } else {
        LAUNCH_MOE_QPN(1, 1);
      }
      break;
    case 21:
      LAUNCH_MOE_QPN(2, 1);
      break;
    case 41:
      LAUNCH_MOE_QPN(4, 1);
      break;
    case 81:
      LAUNCH_MOE_QPN(8, 1);
      break;
    case 82:
      LAUNCH_MOE_QPN(8, 2);
      break;
    // SPLITK 10 serves K = 320 (K/16 = 20 = 10 slices of one 2-group chunk),
    // e.g. a 640-wide expert intermediate split over TP2, which 8 and 16
    // cannot divide.
    case 101:
      LAUNCH_MOE_QPN(10, 1);
      break;
    case 161:
      LAUNCH_MOE_QPN(16, 1);
      break;
    case 162:
      LAUNCH_MOE_QPN(16, 2);
      break;
    // SPLITK 32 would need more than the 48 KiB of static shared memory for
    // the per-warp activation stage plus the split-K reduction.
    default:
      TORCH_CHECK(
          false,
          "moe_qpn (splitk, nacc) in {(4,1), (8,1), (8,2), (10,1), (16,1), "
          "(16,2)}");
  }
#undef LAUNCH_MOE_QPN
#undef LAUNCH_MOE_QPN_S
#undef LAUNCH_MOE_QPN_R
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void skinny_moe_qpn_w13_silu_sm70(torch::Tensor x, torch::Tensor qcodes,
                                  torch::Tensor qscales, torch::Tensor gscales,
                                  torch::Tensor perm, torch::Tensor gids,
                                  torch::Tensor goff, int64_t topk,
                                  torch::Tensor inter_slots, int64_t num_tokens,
                                  int64_t splitk, int64_t scale_mode) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kHalf && x.is_contiguous());
  const c10::cuda::CUDAGuard device_guard(x.device());
  TORCH_CHECK(x.dim() == 2 && inter_slots.dim() == 2);
  TORCH_CHECK(splitk == 8 || splitk == 10 || splitk == 16,
              "w13_silu requires splitk in {8, 10, 16}");
  const int64_t T = num_tokens, K = x.size(1);
  const int64_t E = gscales.size(0), N_half = inter_slots.size(1);
  const int64_t N = N_half * 2;
  const int64_t S = T * topk;
  TORCH_CHECK(x.size(0) == T && inter_slots.size(0) == S &&
              inter_slots.is_cuda() && inter_slots.dtype() == torch::kHalf &&
              inter_slots.is_contiguous());
  TORCH_CHECK(qcodes.numel() == E * N * (K >> 1) && N_half % 32 == 0 &&
              K % 64 == 0 && (K / 16) % splitk == 0);
  TORCH_CHECK(gids.size(0) == S && goff.size(0) == S + 1 && perm.size(0) == S);
  const dim3 grid((unsigned)(N_half / 32), (unsigned)S);
  auto stream = at::cuda::getCurrentCUDAStream();

#define LAUNCH_W13_SILU_S(SPv, SMv)                                         \
  skinny_nvfp4_moe_qpn_w13_silu<SPv, SMv>                                   \
      <<<grid, dim3(32 * SPv), 0, stream>>>(                                \
          qcodes.data_ptr<uint8_t>(), qscales.data_ptr<uint8_t>(),          \
          gscales.data_ptr<float>(),                                        \
          reinterpret_cast<const half*>(x.data_ptr<at::Half>()),            \
          reinterpret_cast<half*>(inter_slots.data_ptr<at::Half>()),        \
          perm.data_ptr<int>(), gids.data_ptr<int>(), goff.data_ptr<int>(), \
          (int)N_half, (int)K, (int)topk)

#define LAUNCH_W13_SILU(SPv)                       \
  do {                                             \
    if (scale_mode == SCALE_MXFP4_E8M0_32)         \
      LAUNCH_W13_SILU_S(SPv, SCALE_MXFP4_E8M0_32); \
    else                                           \
      LAUNCH_W13_SILU_S(SPv, SCALE_NVFP4_FP8_16);  \
  } while (0)

  if (splitk == 8) {
    LAUNCH_W13_SILU(8);
  } else if (splitk == 10) {
    LAUNCH_W13_SILU(10);
  } else {
    LAUNCH_W13_SILU(16);
  }
#undef LAUNCH_W13_SILU
#undef LAUNCH_W13_SILU_S
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void skinny_moe_qpn_w2_reduce_shared_sm70(
    torch::Tensor out, torch::Tensor inter, torch::Tensor qcodes,
    torch::Tensor qscales, torch::Tensor gscales, torch::Tensor topk_weights,
    torch::Tensor perm, torch::Tensor gids, torch::Tensor goff,
    torch::Tensor hidden_x, torch::Tensor shared_act,
    torch::Tensor shared_down_w, torch::Tensor shared_gate_w,
    int64_t scale_mode) {
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kHalf &&
              out.is_contiguous() && out.dim() == 2 && out.size(1) == 2048);
  const c10::cuda::CUDAGuard device_guard(out.device());
  const int64_t T = out.size(0);
  TORCH_CHECK(T >= 1 && T <= 40, "w2_reduce_shared supports M 1..40, got ", T);
  const int64_t S = T * 8;
  TORCH_CHECK(inter.size(0) == S && inter.size(1) == 128 &&
              inter.is_contiguous() && hidden_x.size(0) == T &&
              hidden_x.size(1) == 2048 && hidden_x.is_contiguous() &&
              shared_act.size(0) == T && shared_act.size(1) == 128 &&
              shared_act.is_contiguous() && shared_down_w.size(0) == 2048 &&
              shared_down_w.size(1) == 128 && shared_down_w.is_contiguous() &&
              shared_gate_w.numel() == 2048 && shared_gate_w.is_contiguous() &&
              topk_weights.numel() == S && topk_weights.is_contiguous());
  auto stream = at::cuda::getCurrentCUDAStream();

#define LAUNCH_W2_RS(MAXM, SMv)                                              \
  skinny_nvfp4_moe_qpn_w2_reduce_shared<MAXM, SMv><<<64, 1024, 0, stream>>>( \
      qcodes.data_ptr<uint8_t>(), qscales.data_ptr<uint8_t>(),               \
      gscales.data_ptr<float>(),                                             \
      reinterpret_cast<const half*>(inter.data_ptr<at::Half>()),             \
      topk_weights.data_ptr<float>(), perm.data_ptr<int>(),                  \
      gids.data_ptr<int>(), goff.data_ptr<int>(),                            \
      reinterpret_cast<const half*>(hidden_x.data_ptr<at::Half>()),          \
      reinterpret_cast<const half*>(shared_act.data_ptr<at::Half>()),        \
      reinterpret_cast<const half*>(shared_down_w.data_ptr<at::Half>()),     \
      reinterpret_cast<const half*>(shared_gate_w.data_ptr<at::Half>()),     \
      reinterpret_cast<half*>(out.data_ptr<at::Half>()), (int)T)

#define LAUNCH_W2_RS_M(MAXM)                   \
  do {                                         \
    if (scale_mode == SCALE_MXFP4_E8M0_32)     \
      LAUNCH_W2_RS(MAXM, SCALE_MXFP4_E8M0_32); \
    else                                       \
      LAUNCH_W2_RS(MAXM, SCALE_NVFP4_FP8_16);  \
  } while (0)

  if (T <= 8) {
    LAUNCH_W2_RS_M(8);
  } else if (T <= 24) {
    LAUNCH_W2_RS_M(24);
  } else {
    LAUNCH_W2_RS_M(40);
  }
#undef LAUNCH_W2_RS_M
#undef LAUNCH_W2_RS
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

TORCH_LIBRARY_FRAGMENT(_C, m) {
  m.def(
      "skinny_moe_qpn_w13_silu_sm70(Tensor x, Tensor qcodes, Tensor qscales, "
      "Tensor gscales, Tensor perm, Tensor gids, Tensor goff, int topk, "
      "Tensor(a!) inter_slots, int num_tokens, int splitk, int scale_mode) "
      "-> ()");
  m.def(
      "skinny_moe_qpn_w2_reduce_shared_sm70(Tensor(a!) out, Tensor inter, "
      "Tensor qcodes, Tensor qscales, Tensor gscales, Tensor topk_weights, "
      "Tensor perm, Tensor gids, Tensor goff, Tensor hidden_x, "
      "Tensor shared_act, Tensor shared_down_w, Tensor shared_gate_w, "
      "int scale_mode) -> ()");
}
TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("skinny_moe_qpn_w13_silu_sm70", &skinny_moe_qpn_w13_silu_sm70);
  m.impl("skinny_moe_qpn_w2_reduce_shared_sm70",
         &skinny_moe_qpn_w2_reduce_shared_sm70);
}
