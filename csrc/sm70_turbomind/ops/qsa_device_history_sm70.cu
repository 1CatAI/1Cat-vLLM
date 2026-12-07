// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include <algorithm>
#include <type_traits>
// Direct device E4M3/FP16 history: FP16 QK operands, FP32 QK/PV,
// probability and merge. No protected-hot ownership or staging is required.
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <torch/extension.h>

namespace device_qsa {
constexpr int D = 256, H = 6, C = 64, PAD = 264;
struct Args {
  const half* q;
  const unsigned char* history;
  const float* scales;
  const int* indices;
  const int* table;
  const int* requests;
  const int64_t* positions;
  const int* lengths;
  const half* gate;
  const half* hot;          // [hot_tokens, 2, D] FP16 or encoded E4M3 bytes
  const float* hot_scales;  // [hot_tokens, 2], encoded hot storage only
  const int* resolved;      // [M, width] hot token, -1 host, -2 invalid
  const int32_t* page_slots;
  const int32_t* tags;
  int hot_pages;
  int64_t page_slots_len;
  half* out;
  float* out_f32;
  float* lse;
  float* partial;
  float* state;
  int M, blocks, page, width, table_width, num_requests, splits, tiles;
  // rows_fp8 over one window of a history staged in parts: write the
  // window-normalized FP32 rows to `partial` and (max, sum) to `state`.
  int window;
  // merge over one window (FP16 history): window-normalized FP32 rows
  // and per-head (max, sum) instead of the gated output.
  float* wout;
  float* wstate;
  int64_t qs0, qs1, is0, ts0, os0, os1, gs0, gs1, rs0, ls0;
  // Separate-plane GPU-KV INT8 pointers & element strides (when GPU_INT8=true).
  const int8_t* k_cache;
  const int8_t* v_cache;
  const float* k_scales;
  const float* v_scales;
  int64_t kb_s, kt_s, vb_s, vt_s, ksb_s, kst_s, vsb_s, vst_s;
};

__device__ __forceinline__ float fast_exp2(float x) {
  float result;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(result) : "f"(x));
  return result;
}

__device__ __forceinline__ float e4m3(unsigned c) {
  const unsigned sign = (c & 128u) << 24;
  const unsigned magnitude = c & 127u;
  if (magnitude == 127u) return __uint_as_float(sign | 0x7fc00000u);
  const unsigned normal = (magnitude << 20) + (120u << 23);
  const float subnormal = float(magnitude & 7u) * 0x1p-9f;
  const unsigned bits = magnitude < 8u ? __float_as_uint(subnormal) : normal;
  return __uint_as_float(bits | sign);
}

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

// B row-major: lane holds B[k = lane & 3][n = (lane & 16 ? 4 : 0) + i] of its
// quad pair's 8 columns (i = 0..3, pairs in b0, b1); A and D as in mma().
__device__ __forceinline__ void mma_rr(float (&d)[8], uint32_t a0, uint32_t a1,
                                       uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
        "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// lut: the 256 E4M3 code values (e4m3(code)), in shared memory.
__device__ __forceinline__ uint4 decode8_raw(const uint2 packed, float scale,
                                             const float* lut) {
  uint4 result;
  unsigned* words = reinterpret_cast<unsigned*>(&result);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const unsigned p = j < 2 ? packed.x : packed.y;
    const unsigned code0 = (p >> (16 * (j & 1))) & 255u;
    const unsigned code1 = (p >> (16 * (j & 1) + 8)) & 255u;
    const half lo = __float2half_rn(__fmul_rn(lut[code0], scale));
    const half hi = __float2half_rn(__fmul_rn(lut[code1], scale));
    words[j] =
        unsigned(__half_as_ushort(lo)) | (unsigned(__half_as_ushort(hi)) << 16);
  }
  return result;
}

// E4M3 code -> its exact value without a table: sign and the 7 magnitude bits
// placed as FP16 bits give value * 2^-8 for normals and subnormals alike
// (code 0x7f, NaN in E4M3, decodes as 480). No shared-memory lookups, so
// no bank conflicts on random codes; identical to e4m3() otherwise.
__device__ __forceinline__ float e4m3_bits(unsigned c) {
  const unsigned short h =
      static_cast<unsigned short>(((c & 0x80u) << 8) | ((c & 0x7fu) << 7));
  return __half2float(__ushort_as_half(h)) * 256.f;
}

__device__ __forceinline__ uint4 decode8_bits(const uint2 packed, float scale) {
  uint4 result;
  unsigned* words = reinterpret_cast<unsigned*>(&result);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const unsigned p = j < 2 ? packed.x : packed.y;
    const unsigned code0 = (p >> (16 * (j & 1))) & 255u;
    const unsigned code1 = (p >> (16 * (j & 1) + 8)) & 255u;
    const half lo = __float2half_rn(__fmul_rn(e4m3_bits(code0), scale));
    const half hi = __float2half_rn(__fmul_rn(e4m3_bits(code1), scale));
    words[j] =
        unsigned(__half_as_ushort(lo)) | (unsigned(__half_as_ushort(hi)) << 16);
  }
  return result;
}

__device__ __forceinline__ float e4m3_exact(unsigned c, bool hot_src) {
  if (!hot_src && (c & 0x7fu) == 0x7fu)
    return __uint_as_float(((c & 0x80u) << 24) | 0x7fc00000u);
  return e4m3_bits(c);
}

__device__ __forceinline__ uint4 decode8_exact(const uint2 packed, float scale,
                                               bool hot_src) {
  uint4 result;
  unsigned* words = reinterpret_cast<unsigned*>(&result);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const unsigned p = j < 2 ? packed.x : packed.y;
    const unsigned code0 = (p >> (16 * (j & 1))) & 255u;
    const unsigned code1 = (p >> (16 * (j & 1) + 8)) & 255u;
    const half lo =
        __float2half_rn(__fmul_rn(e4m3_exact(code0, hot_src), scale));
    const half hi =
        __float2half_rn(__fmul_rn(e4m3_exact(code1, hot_src), scale));
    words[j] =
        unsigned(__half_as_ushort(lo)) | (unsigned(__half_as_ushort(hi)) << 16);
  }
  return result;
}

// Two E4M3 codes (bytes `lo`, `hi` of `word`, selected by __byte_perm) as an
// FP16 pair holding value * 2^-8 exactly: sign to bit 15, the 7 magnitude
// bits to bits 7..13. Normals and subnormals alike; no rounding.
__device__ __forceinline__ uint32_t e4m3x2_half(uint32_t word,
                                                uint32_t selector) {
  const uint32_t x = __byte_perm(word, 0u, selector);  // [c0, 0, c1, 0]
  return ((x << 8) & 0x80008000u) | ((x << 7) & 0x3f803f80u);
}

// Eight E4M3 codes as four FP16 pairs of value * 2^-8 (unscaled).
__device__ __forceinline__ uint4 decode8_unscaled(const uint2 packed) {
  return make_uint4(
      e4m3x2_half(packed.x, 0x4140u), e4m3x2_half(packed.x, 0x4342u),
      e4m3x2_half(packed.y, 0x4140u), e4m3x2_half(packed.y, 0x4342u));
}

// Bit-identical fast path for encoded hot storage (no 0x7f NaN codes): decode
// 2 codes at a time via __byte_perm and fold 2^8 into scale256 = scale * 256.f.
__device__ __forceinline__ uint4 decode8_hot_fast(const uint2 packed,
                                                  float scale256) {
  const uint32_t h0 = e4m3x2_half(packed.x, 0x4140u);
  const uint32_t h1 = e4m3x2_half(packed.x, 0x4342u);
  const uint32_t h2 = e4m3x2_half(packed.y, 0x4140u);
  const uint32_t h3 = e4m3x2_half(packed.y, 0x4342u);
  const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&h0));
  const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&h1));
  const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&h2));
  const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&h3));
  const half2 r0 =
      __floats2half2_rn(__fmul_rn(f0.x, scale256), __fmul_rn(f0.y, scale256));
  const half2 r1 =
      __floats2half2_rn(__fmul_rn(f1.x, scale256), __fmul_rn(f1.y, scale256));
  const half2 r2 =
      __floats2half2_rn(__fmul_rn(f2.x, scale256), __fmul_rn(f2.y, scale256));
  const half2 r3 =
      __floats2half2_rn(__fmul_rn(f3.x, scale256), __fmul_rn(f3.y, scale256));
  return make_uint4(*reinterpret_cast<const uint32_t*>(&r0),
                    *reinterpret_cast<const uint32_t*>(&r1),
                    *reinterpret_cast<const uint32_t*>(&r2),
                    *reinterpret_cast<const uint32_t*>(&r3));
}

// Two signed INT8 codes (bytes `lo`, `hi` of `word`, selected by __byte_perm)
// as an exact FP16 pair: (0x6400 | (b ^ 0x80)) - 1152.0 == b for all int8 b.
__device__ __forceinline__ uint32_t int8x2_half(uint32_t word,
                                                uint32_t selector) {
  const uint32_t biased =
      __byte_perm(word, 0x64646464u, selector) ^ 0x00800080u;
  const uint32_t bias_bits = 0x64806480u;  // half2(1152.0f, 1152.0f)
  const half2 h2 = __hsub2(*reinterpret_cast<const half2*>(&biased),
                           *reinterpret_cast<const half2*>(&bias_bits));
  return *reinterpret_cast<const uint32_t*>(&h2);
}

// Eight signed INT8 codes as four exact unscaled FP16 pairs.
__device__ __forceinline__ uint4 decode8_int8_unscaled(const uint2 packed) {
  return make_uint4(
      int8x2_half(packed.x, 0x4140u), int8x2_half(packed.x, 0x4342u),
      int8x2_half(packed.y, 0x4140u), int8x2_half(packed.y, 0x4342u));
}

// Eight signed INT8 codes scaled to FP16 without lookup tables.
__device__ __forceinline__ uint4 decode8_int8_scaled(const uint2 packed,
                                                     float scale) {
  const uint32_t h0 = int8x2_half(packed.x, 0x4140u);
  const uint32_t h1 = int8x2_half(packed.x, 0x4342u);
  const uint32_t h2 = int8x2_half(packed.y, 0x4140u);
  const uint32_t h3 = int8x2_half(packed.y, 0x4342u);
  const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&h0));
  const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&h1));
  const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&h2));
  const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&h3));
  const half2 r0 =
      __floats2half2_rn(__fmul_rn(f0.x, scale), __fmul_rn(f0.y, scale));
  const half2 r1 =
      __floats2half2_rn(__fmul_rn(f1.x, scale), __fmul_rn(f1.y, scale));
  const half2 r2 =
      __floats2half2_rn(__fmul_rn(f2.x, scale), __fmul_rn(f2.y, scale));
  const half2 r3 =
      __floats2half2_rn(__fmul_rn(f3.x, scale), __fmul_rn(f3.y, scale));
  return make_uint4(*reinterpret_cast<const uint32_t*>(&r0),
                    *reinterpret_cast<const uint32_t*>(&r1),
                    *reinterpret_cast<const uint32_t*>(&r2),
                    *reinterpret_cast<const uint32_t*>(&r3));
}

__device__ __forceinline__ uint4 decode8(const unsigned char* source,
                                         float scale, const float* lut) {
  return decode8_raw(__ldg(reinterpret_cast<const uint2*>(source)), scale, lut);
}

// Read one 8-value chunk of token K (kv=0) or V (kv=1): from the protected
// hot cache when resolved there, else from the authoritative history, which
// may be pinned host memory mapped into the device address space (UVA).
template <bool FP8, bool HOT, bool HOT_FP8 = false, bool IS_INT8 = false>
__device__ __forceinline__ uint4 load_kv(const Args& a, int64_t slot, int hot,
                                         int kv, int dim, const float* lut) {
  if (slot < 0) return make_uint4(0, 0, 0, 0);
  if constexpr (HOT) {
    if (hot >= 0) {
      if constexpr (HOT_FP8) {
        const auto* source = reinterpret_cast<const unsigned char*>(a.hot) +
                             (int64_t(hot) * 2 + kv) * D + dim;
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(source));
        const float sc = __ldg(a.hot_scales + int64_t(hot) * 2 + kv);
        if constexpr (IS_INT8) {
          return decode8_int8_scaled(raw, sc);
        } else {
          return decode8_bits(raw, sc);
        }
      } else {
        return __ldg(reinterpret_cast<const uint4*>(
            a.hot + (int64_t(hot) * 2 + kv) * D + dim));
      }
    }
  }
  const int block = slot / a.page, off = slot % a.page;
  const int64_t element = ((int64_t(block) * 2 + kv) * a.page + off) * D + dim;
  if constexpr (FP8) {
    const float sc = __ldg(a.scales + slot * 2 + kv);
    if constexpr (IS_INT8) {
      return decode8_int8_scaled(
          __ldg(reinterpret_cast<const uint2*>(a.history + element)), sc);
    } else {
      return decode8(a.history + element, sc, lut);
    }
  } else {
    return __ldg(reinterpret_cast<const uint4*>(
        reinterpret_cast<const half*>(a.history) + element));
  }
}

template <bool FP8, bool HOT, bool HOT_FP8 = false, bool IS_INT8 = false>
__global__ __launch_bounds__(256) void partial(Args a) {
  const int row = blockIdx.y, split = blockIdx.x;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  __shared__ __align__(16) half query[8][PAD];
  __shared__ __align__(16) half kv[C][PAD];
  __shared__ float scores[4][8][C];
  __shared__ int64_t slots[C];
  __shared__ int hots[C];
  __shared__ float lut[256];
  if constexpr (FP8 && !IS_INT8) lut[threadIdx.x] = e4m3(threadIdx.x);
  __shared__ float alpha[8];
  const int req = a.requests[row];
  const int64_t position = a.positions[row];
  const int length = req >= 0 && req < a.num_requests ? a.lengths[req] : 0;
  const int head = t / 32, d8 = (t % 32) * 8;
  const uint4 qv = head < H ? __ldg(reinterpret_cast<const uint4*>(
                                  a.q + row * a.qs0 + head * a.qs1 + d8))
                            : make_uint4(0, 0, 0, 0);
  *reinterpret_cast<uint4*>(&query[head][d8]) = qv;
  const int nt = warp & 1, kw = warp >> 1;
  const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int nr =
      nt * 32 + ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
  constexpr int kChunks = C * 32 / 256;
  using Raw = std::conditional_t<FP8, uint2, uint4>;
  // Running softmax state of head `warp` (FP32), and this thread's
  // dimension t of every head's unnormalized output. With one tile per CTA
  // this is exactly the single-tile arithmetic.
  float running_max = __int_as_float(0xff800000), running_sum = 0.f;
  float result[H] = {};
  for (int tile = 0; tile < a.tiles; ++tile) {
    const int base = (split * a.tiles + tile) * C;
    if (base >= a.width) break;
    __syncthreads();  // the previous tile is done with slots, kv and scores
    if (t < C) {
      const int col = base + t;
      const int logical = col < a.width ? a.indices[row * a.is0 + col] : -1;
      int64_t slot = -1;
      if (req >= 0 && req < a.num_requests && logical >= 0 &&
          logical <= position && logical < length &&
          logical / a.page < a.table_width) {
        const int physical = a.table[req * a.ts0 + logical / a.page];
        if (physical >= 0 && physical < a.blocks)
          slot = int64_t(physical) * a.page + logical % a.page;
      }
      slots[t] = slot;
      int hot = HOT && slot >= 0 ? a.resolved[row * a.rs0 + col] : -1;
      if (HOT && hot == -1 && slot >= 0 && a.page_slots != nullptr &&
          a.tags != nullptr) {
        const int64_t p4 = slot >> 2;
        if (p4 < a.page_slots_len) {
          const int32_t reg = a.page_slots[p4];
          if (reg >= 0 && reg < a.hot_pages &&
              a.tags[reg] == static_cast<int32_t>(p4)) {
            hot = (reg << 2) | static_cast<int>(slot & 3);
          }
        }
      }
      hots[t] = hot;
    }
    __syncthreads();
    for (int v = t; v < C * 32; v += 256) {
      const int token = v / 32, dim = (v % 32) * 8;
      *reinterpret_cast<uint4*>(&kv[token][dim]) =
          load_kv<FP8, HOT, HOT_FP8, IS_INT8>(a, slots[token], hots[token], 0,
                                              dim, lut);
    }
    __syncthreads();
    // Issue V loads ahead of QK and softmax so global/PCIe latency overlaps
    // tensor-core QK and score reduction (including FP16 hot-cache readers).
    Raw raw[kChunks];
    float raw_scale[kChunks];
    if constexpr (!HOT || !FP8) {
#pragma unroll
      for (int i = 0; i < kChunks; ++i) {
        const int v = t + i * 256, token = v / 32, dim = (v % 32) * 8;
        const int64_t slot = slots[token];
        raw[i] = Raw{};
        raw_scale[i] = 0.f;
        if (slot >= 0) {
          if constexpr (HOT && !FP8) {
            const int hot = hots[token];
            if (hot >= 0) {
              raw[i] = __ldg(reinterpret_cast<const uint4*>(
                  a.hot + (int64_t(hot) * 2 + 1) * D + dim));
            } else {
              const int block = slot / a.page, off = slot % a.page;
              const int64_t element =
                  ((int64_t(block) * 2 + 1) * a.page + off) * D + dim;
              raw[i] = __ldg(reinterpret_cast<const uint4*>(
                  reinterpret_cast<const half*>(a.history) + element));
            }
          } else {
            const int block = slot / a.page, off = slot % a.page;
            const int64_t element =
                ((int64_t(block) * 2 + 1) * a.page + off) * D + dim;
            if constexpr (FP8) {
              raw[i] =
                  __ldg(reinterpret_cast<const uint2*>(a.history + element));
              raw_scale[i] = __ldg(a.scales + slot * 2 + 1);
            } else {
              raw[i] = __ldg(reinterpret_cast<const uint4*>(
                  reinterpret_cast<const half*>(a.history) + element));
            }
          }
        }
      }
    }
    float acc[8] = {};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int k = kw * 64 + s * 16;
      const uint4 q0 = *reinterpret_cast<const uint4*>(&query[r8][k]);
      const uint4 q1 = *reinterpret_cast<const uint4*>(&query[r8][k + 8]);
      const uint4 k0 = *reinterpret_cast<const uint4*>(&kv[nr][k]);
      const uint4 k1 = *reinterpret_cast<const uint4*>(&kv[nr][k + 8]);
      mma(acc, q0.x, q0.y, k0.x, k0.y);
      mma(acc, q0.z, q0.w, k0.z, k0.w);
      mma(acc, q1.x, q1.y, k1.x, k1.y);
      mma(acc, q1.z, q1.w, k1.z, k1.w);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int h = (e & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int col = nt * 32 + ((lane >> 2) & 3) * 8 +
                      ((e & 1) | (((lane >> 1) & 1) << 1) | ((e >> 2) << 2));
      scores[kw][h][col] = acc[e];
    }
    __syncthreads();
    for (int v = t; v < 8 * C; v += 256) {
      const int h = v / C, k = v % C;
      const float sum =
          ((scores[0][h][k] + scores[1][h][k]) + scores[2][h][k]) +
          scores[3][h][k];
      scores[0][h][k] =
          slots[k] >= 0 ? sum * (0.0625f * 1.4426950408889634f) : -1e20f;
    }
    __syncthreads();
    float maximum = fmaxf(scores[0][warp][lane], scores[0][warp][lane + 32]);
#pragma unroll
    for (int s = 16; s; s >>= 1)
      maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, s));
    maximum = fmaxf(running_max, maximum);
    const float p0 =
        slots[lane] >= 0 ? fast_exp2(scores[0][warp][lane] - maximum) : 0.f;
    const float p1 = slots[lane + 32] >= 0
                         ? fast_exp2(scores[0][warp][lane + 32] - maximum)
                         : 0.f;
    scores[0][warp][lane] = p0;
    scores[0][warp][lane + 32] = p1;
    float sum = p0 + p1;
#pragma unroll
    for (int s = 16; s; s >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, s);
    const float scale = fast_exp2(running_max - maximum);
    running_sum = __fmaf_rn(running_sum, scale, sum);
    running_max = maximum;
    if (lane == 0) alpha[warp] = scale;
    __syncthreads();
    // The shared key tile is retired. Reuse its storage for values, keeping
    // FP32 probabilities and PV FMAs instead of rounding probabilities to
    // half.
    if constexpr (HOT && FP8) {
      for (int v = t; v < C * 32; v += 256) {
        const int token = v / 32, dim = (v % 32) * 8;
        *reinterpret_cast<uint4*>(&kv[token][dim]) =
            load_kv<FP8, HOT, HOT_FP8, IS_INT8>(a, slots[token], hots[token], 1,
                                                dim, lut);
      }
    } else {
#pragma unroll
      for (int i = 0; i < kChunks; ++i) {
        const int v = t + i * 256, token = v / 32, dim = (v % 32) * 8;
        uint4 value = make_uint4(0, 0, 0, 0);
        if (slots[token] >= 0) {
          if constexpr (FP8) {
            if constexpr (IS_INT8) {
              value = decode8_int8_scaled(raw[i], raw_scale[i]);
            } else {
              value = decode8_raw(raw[i], raw_scale[i], lut);
            }
          } else {
            value = raw[i];
          }
        }
        *reinterpret_cast<uint4*>(&kv[token][dim]) = value;
      }
    }
    __syncthreads();
    // Thread t owns dimension t of every head: one value load serves all
    // six heads. Each output keeps its sequential FP32 FMA chain over k.
#pragma unroll
    for (int h = 0; h < H; ++h) result[h] *= alpha[h];
#pragma unroll 4
    for (int k = 0; k < C; ++k) {
      const float value = __half2float(kv[k][t]);
#pragma unroll
      for (int h = 0; h < H; ++h)
        result[h] = __fmaf_rn(scores[0][h][k], value, result[h]);
    }
  }
  if (lane == 0 && warp < H) {
    a.state[((row * H + warp) * a.splits + split) * 2] = running_max;
    a.state[((row * H + warp) * a.splits + split) * 2 + 1] = running_sum;
  }
#pragma unroll
  for (int h = 0; h < H; ++h)
    a.partial[((row * H + h) * a.splits + split) * D + t] = result[h];
}

// One (row, head): combine the split states and partial outputs. Shared
// scratch: weights/denom_parts[64], scalars[2].
template <int NH = H>
__device__ __forceinline__ void merge_head(const Args& a, int row, int head,
                                           int t, float* weights,
                                           float* denom_parts, float* scalars) {
  const int64_t state_base = int64_t(row * NH + head) * a.splits * 2;
  if (t < 32) {
    const int s0 = t, s1 = t + 32;
    const float m0 = s0 < a.splits && a.state[state_base + s0 * 2 + 1] > 0
                         ? a.state[state_base + s0 * 2]
                         : -1e20f;
    const float m1 = s1 < a.splits && a.state[state_base + s1 * 2 + 1] > 0
                         ? a.state[state_base + s1 * 2]
                         : -1e20f;
    float maximum = fmaxf(m0, m1);
#pragma unroll
    for (int s = 16; s; s >>= 1)
      maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, s));
    if (!t) scalars[0] = maximum;
  }
  __syncthreads();
  if (t < 64) {
    const bool valid = t < a.splits && a.state[state_base + t * 2 + 1] > 0;
    const float weight =
        valid ? fast_exp2(a.state[state_base + t * 2] - scalars[0]) : 0.f;
    weights[t] = weight;
    denom_parts[t] = valid ? weight * a.state[state_base + t * 2 + 1] : 0.f;
  }
  __syncthreads();
  if (t < 32) {
    float sum = denom_parts[t] + denom_parts[t + 32];
#pragma unroll
    for (int s = 16; s; s >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, s);
    if (!t) scalars[1] = sum;
  }
  __syncthreads();
  float numerator = 0.f;
  for (int s = 0; s < a.splits; ++s) {
    const float w = weights[s];
    if (w != 0.f) {
      numerator = __fmaf_rn(
          w, a.partial[((row * NH + head) * a.splits + s) * D + t], numerator);
    }
  }
  const float denominator = scalars[1];
  float result = denominator > 0 ? __fdiv_rn(numerator, denominator) : 0.f;
  if (a.wout) {
    a.wout[int64_t(row * NH + head) * D + t] = result;
    if (!t) {
      a.wstate[int64_t(row * NH + head) * 2] = scalars[0];
      a.wstate[int64_t(row * NH + head) * 2 + 1] = denominator;
    }
    return;
  }
  if (a.lse && !t) {
    a.lse[row * a.ls0 + head] =
        denominator > 0.f ? (scalars[0] + log2f(denominator)) : -CUDART_INF_F;
  }
  if (a.gate) {
    result = __half2float(__float2half_rn(result));
    const float gate = __half2float(a.gate[row * a.gs0 + head * a.gs1 + t]);
    result *= __fdiv_rn(1.f, 1.f + fast_exp2(-gate * 1.4426950408889634f));
  }
  if (a.out_f32) {
    a.out_f32[row * a.os0 + head * a.os1 + t] = result;
  } else {
    a.out[row * a.os0 + head * a.os1 + t] = __float2half_rn(result);
  }
}

// Prefill over staged E4M3 history (one 64-key tile per CTA, no hot cache):
// the K and V tiles stay E4M3 in shared memory and are decoded where they are
// used, with the same arithmetic as `partial` (half(e4m3 * scale), FP32
// QK/PV). Half the tile footprint fits three CTAs per SM.
constexpr int KP = 272;  // 8-bit tile row stride (bytes)
template <bool IS_INT8 = false, bool GPU_INT8 = false, int NH = H>
__global__ __launch_bounds__(256, 3) void partial_fp8_lite(Args a) {
  const int row = blockIdx.y, split = blockIdx.x;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  __shared__ __align__(16) half query[8][PAD];
  __shared__ __align__(16) unsigned char tile[C][KP];
  __shared__ float scores[4][8][C];
  __shared__ int64_t slots[C];
  __shared__ float kscale[C], vscale[C];
  __shared__ float lut[256];
  if constexpr (!IS_INT8) lut[t] = e4m3(t);
  const int req = a.requests[row];
  const int64_t position = a.positions ? a.positions[row] : INT64_MAX;
  const int length = (a.lengths && req >= 0 && req < a.num_requests)
                         ? a.lengths[req]
                         : INT_MAX;
  if (t < C) {
    const int col = split * C + t;
    const int logical = col < a.width ? a.indices[row * a.is0 + col] : -1;
    int64_t slot = -1;
    if (req >= 0 && req < a.num_requests && logical >= 0 &&
        logical <= position && logical < length &&
        logical / a.page < a.table_width) {
      const int physical = a.table[req * a.ts0 + logical / a.page];
      if (physical >= 0 && physical < a.blocks)
        slot = int64_t(physical) * a.page + logical % a.page;
    }
    slots[t] = slot;
    if constexpr (GPU_INT8) {
      if (slot >= 0) {
        const int block = slot / a.page, off = slot % a.page;
        kscale[t] = __ldg(a.k_scales + int64_t(block) * a.ksb_s +
                          int64_t(off) * a.kst_s);
        vscale[t] = __ldg(a.v_scales + int64_t(block) * a.vsb_s +
                          int64_t(off) * a.vst_s);
      } else {
        kscale[t] = 0.f;
        vscale[t] = 0.f;
      }
    } else {
      kscale[t] = slot >= 0 ? __ldg(a.scales + slot * 2) : 0.f;
      vscale[t] = slot >= 0 ? __ldg(a.scales + slot * 2 + 1) : 0.f;
    }
  }
  const int head = t / 32, d8 = (t % 32) * 8;
  const uint4 qv = head < NH ? __ldg(reinterpret_cast<const uint4*>(
                                   a.q + row * a.qs0 + head * a.qs1 + d8))
                             : make_uint4(0, 0, 0, 0);
  *reinterpret_cast<uint4*>(&query[head][d8]) = qv;
  __syncthreads();
  constexpr int kChunks = C * 32 / 256;
  uint2 vraw[kChunks];
#pragma unroll
  for (int i = 0; i < kChunks; ++i) {
    const int v = t + i * 256, token = v / 32, dim = (v % 32) * 8;
    const int64_t slot = slots[token];
    uint2 kraw = make_uint2(0, 0);
    vraw[i] = make_uint2(0, 0);
    if (slot >= 0) {
      const int block = slot / a.page, off = slot % a.page;
      if constexpr (GPU_INT8) {
        kraw = __ldg(reinterpret_cast<const uint2*>(
            a.k_cache + int64_t(block) * a.kb_s + int64_t(off) * a.kt_s + dim));
        vraw[i] = __ldg(reinterpret_cast<const uint2*>(
            a.v_cache + int64_t(block) * a.vb_s + int64_t(off) * a.vt_s + dim));
      } else {
        const int64_t base = (int64_t(block) * 2 * a.page + off) * D + dim;
        kraw = __ldg(reinterpret_cast<const uint2*>(a.history + base));
        vraw[i] = __ldg(reinterpret_cast<const uint2*>(a.history + base +
                                                       int64_t(a.page) * D));
      }
    }
    *reinterpret_cast<uint2*>(&tile[token][dim]) = kraw;
  }
  __syncthreads();
  const int nt = warp & 1, kw = warp >> 1;
  const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int nr =
      nt * 32 + ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
  const float ks = kscale[nr];
  float acc[8] = {};
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const int k = kw * 64 + s * 16;
    const uint4 q0 = *reinterpret_cast<const uint4*>(&query[r8][k]);
    const uint4 q1 = *reinterpret_cast<const uint4*>(&query[r8][k + 8]);
    const uint4 k0 =
        IS_INT8 ? decode8_int8_scaled(
                      *reinterpret_cast<const uint2*>(&tile[nr][k]), ks)
                : decode8_raw(*reinterpret_cast<const uint2*>(&tile[nr][k]), ks,
                              lut);
    const uint4 k1 =
        IS_INT8 ? decode8_int8_scaled(
                      *reinterpret_cast<const uint2*>(&tile[nr][k + 8]), ks)
                : decode8_raw(*reinterpret_cast<const uint2*>(&tile[nr][k + 8]),
                              ks, lut);
    mma(acc, q0.x, q0.y, k0.x, k0.y);
    mma(acc, q0.z, q0.w, k0.z, k0.w);
    mma(acc, q1.x, q1.y, k1.x, k1.y);
    mma(acc, q1.z, q1.w, k1.z, k1.w);
  }
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int h = (e & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
    const int col = nt * 32 + ((lane >> 2) & 3) * 8 +
                    ((e & 1) | (((lane >> 1) & 1) << 1) | ((e >> 2) << 2));
    scores[kw][h][col] = acc[e];
  }
  __syncthreads();
  for (int v = t; v < 8 * C; v += 256) {
    const int h = v / C, k = v % C;
    const float sum = ((scores[0][h][k] + scores[1][h][k]) + scores[2][h][k]) +
                      scores[3][h][k];
    scores[0][h][k] =
        slots[k] >= 0 ? sum * (0.0625f * 1.4426950408889634f) : -1e20f;
  }
  __syncthreads();
  float maximum = fmaxf(scores[0][warp][lane], scores[0][warp][lane + 32]);
#pragma unroll
  for (int s = 16; s; s >>= 1)
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, s));
  const float p0 =
      slots[lane] >= 0 ? fast_exp2(scores[0][warp][lane] - maximum) : 0.f;
  const float p1 = slots[lane + 32] >= 0
                       ? fast_exp2(scores[0][warp][lane + 32] - maximum)
                       : 0.f;
  scores[0][warp][lane] = p0;
  scores[0][warp][lane + 32] = p1;
  float sum = p0 + p1;
#pragma unroll
  for (int s = 16; s; s >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, s);
  if (lane == 0 && warp < NH) {
    a.state[((row * NH + warp) * a.splits + split) * 2] = maximum;
    a.state[((row * NH + warp) * a.splits + split) * 2 + 1] = sum;
  }
  __syncthreads();  // the K tile is retired
#pragma unroll
  for (int i = 0; i < kChunks; ++i) {
    const int v = t + i * 256, token = v / 32, dim = (v % 32) * 8;
    *reinterpret_cast<uint2*>(&tile[token][dim]) = vraw[i];
  }
  __syncthreads();
  float result[NH] = {};
#pragma unroll 4
  for (int k = 0; k < C; ++k) {
    const float raw_v =
        IS_INT8 ? static_cast<float>(static_cast<int8_t>(tile[k][t]))
                : lut[tile[k][t]];
    const float value =
        __half2float(__float2half_rn(__fmul_rn(raw_v, vscale[k])));
#pragma unroll
    for (int h = 0; h < NH; ++h)
      result[h] = __fmaf_rn(scores[0][h][k], value, result[h]);
  }
#pragma unroll
  for (int h = 0; h < NH; ++h)
    a.partial[((row * NH + h) * a.splits + split) * D + t] = result[h];
}

// Decode/verify over encoded E4M3/INT8 hot cache + mapped host history: keep
// K/V tiles as raw 8-bit bytes in shared memory (half the footprint -> up to 3
// CTAs per SM instead of 1), preload per-token K/V scales once in `t < C`,
// prefetch V bytes in registers before QK MMA + softmax, and decode with
// conflict-free bit arithmetic matching `partial<true, true, true>`
// bit-for-bit.
template <bool IS_INT8 = false>
__global__ __launch_bounds__(256, 3) void partial_hot_fp8_lite(Args a) {
  const int row = blockIdx.y, split = blockIdx.x;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  __shared__ __align__(16) half query[8][PAD];
  __shared__ __align__(16) unsigned char tile[C][KP];
  __shared__ __align__(16) float scores[4][8][C];
  __shared__ int64_t slots[C];
  __shared__ int hots[C];
  __shared__ __align__(16) float kscale[C], vscale[C];
  __shared__ float alpha[8];
  const int req = a.requests[row];
  const int64_t position = a.positions[row];
  const int length = req >= 0 && req < a.num_requests ? a.lengths[req] : 0;
  const int head = t / 32, d8 = (t % 32) * 8;
  const uint4 qv = head < H ? __ldg(reinterpret_cast<const uint4*>(
                                  a.q + row * a.qs0 + head * a.qs1 + d8))
                            : make_uint4(0, 0, 0, 0);
  *reinterpret_cast<uint4*>(&query[head][d8]) = qv;
  const int nt = warp & 1, kw = warp >> 1;
  const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int nr =
      nt * 32 + ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
  constexpr int kChunks = C * 16 / 256;
  const bool kv_aligned16 = ((reinterpret_cast<uintptr_t>(a.hot) |
                              reinterpret_cast<uintptr_t>(a.history)) &
                             15u) == 0u;
  float running_max = __int_as_float(0xff800000), running_sum = 0.f;
  float result[H] = {};
  for (int tl = 0; tl < a.tiles; ++tl) {
    const int base = (split * a.tiles + tl) * C;
    if (base >= a.width) break;
    __syncthreads();
    bool my_hot_or_inv = true;
    if (t < C) {
      const int col = base + t;
      const int logical = col < a.width ? a.indices[row * a.is0 + col] : -1;
      int64_t slot = -1;
      if (req >= 0 && req < a.num_requests && logical >= 0 &&
          logical <= position && logical < length &&
          logical / a.page < a.table_width) {
        const int physical = a.table[req * a.ts0 + logical / a.page];
        if (physical >= 0 && physical < a.blocks)
          slot = int64_t(physical) * a.page + logical % a.page;
      }
      int hot = slot >= 0 ? a.resolved[row * a.rs0 + col] : -1;
      if (hot == -1 && slot >= 0 && a.page_slots != nullptr &&
          a.tags != nullptr) {
        const int64_t p4 = slot >> 2;
        if (p4 < a.page_slots_len) {
          const int32_t reg = a.page_slots[p4];
          if (reg >= 0 && reg < a.hot_pages &&
              a.tags[reg] == static_cast<int32_t>(p4)) {
            hot = (reg << 2) | static_cast<int>(slot & 3);
          }
        }
      }
      slots[t] = slot;
      hots[t] = hot;
      my_hot_or_inv = (slot < 0) || (hot >= 0);
      if (slot < 0) {
        kscale[t] = 0.f;
        vscale[t] = 0.f;
      } else if (hot >= 0) {
        const float2 hs = __ldg(
            reinterpret_cast<const float2*>(a.hot_scales + int64_t(hot) * 2));
        kscale[t] = hs.x;
        vscale[t] = hs.y;
      } else {
        const float2 ms =
            __ldg(reinterpret_cast<const float2*>(a.scales + slot * 2));
        kscale[t] = ms.x;
        vscale[t] = ms.y;
      }
    }
    const bool all_hot = __syncthreads_and(my_hot_or_inv);
    uint4 vraw[kChunks];
#pragma unroll
    for (int i = 0; i < kChunks; ++i) {
      const int v = t + i * 256, token = v >> 4, dim = (v & 15) << 4;
      const int64_t slot = slots[token];
      uint4 kraw = make_uint4(0, 0, 0, 0);
      vraw[i] = make_uint4(0, 0, 0, 0);
      if (slot >= 0) {
        const int hot = hots[token];
        const unsigned char* src_k;
        const unsigned char* src_v;
        if (all_hot || hot >= 0) {
          src_k = reinterpret_cast<const unsigned char*>(a.hot) +
                  int64_t(hot) * 2 * D + dim;
          src_v = src_k + D;
        } else {
          const int block = slot / a.page, off = slot % a.page;
          src_k = a.history + (int64_t(block) * 2 * a.page + off) * D + dim;
          src_v = src_k + int64_t(a.page) * D;
        }
        if (kv_aligned16) {
          kraw = __ldg(reinterpret_cast<const uint4*>(src_k));
          vraw[i] = __ldg(reinterpret_cast<const uint4*>(src_v));
        } else {
          const uint2 kl = __ldg(reinterpret_cast<const uint2*>(src_k));
          const uint2 kh = __ldg(reinterpret_cast<const uint2*>(src_k + 8));
          const uint2 vl = __ldg(reinterpret_cast<const uint2*>(src_v));
          const uint2 vh = __ldg(reinterpret_cast<const uint2*>(src_v + 8));
          kraw = make_uint4(kl.x, kl.y, kh.x, kh.y);
          vraw[i] = make_uint4(vl.x, vl.y, vh.x, vh.y);
        }
      }
      *reinterpret_cast<uint2*>(&tile[token][dim]) = make_uint2(kraw.x, kraw.y);
      *reinterpret_cast<uint2*>(&tile[token][dim + 8]) =
          make_uint2(kraw.z, kraw.w);
    }
    __syncthreads();
    float acc[8] = {};
    if constexpr (IS_INT8) {
      const float ks = kscale[nr];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int k = kw * 64 + s * 16;
        const uint4 q0 = *reinterpret_cast<const uint4*>(&query[r8][k]);
        const uint4 q1 = *reinterpret_cast<const uint4*>(&query[r8][k + 8]);
        const uint4 k0 = decode8_int8_scaled(
            *reinterpret_cast<const uint2*>(&tile[nr][k]), ks);
        const uint4 k1 = decode8_int8_scaled(
            *reinterpret_cast<const uint2*>(&tile[nr][k + 8]), ks);
        mma(acc, q0.x, q0.y, k0.x, k0.y);
        mma(acc, q0.z, q0.w, k0.z, k0.w);
        mma(acc, q1.x, q1.y, k1.x, k1.y);
        mma(acc, q1.z, q1.w, k1.z, k1.w);
      }
    } else if (all_hot) {
      const float ks256 = kscale[nr] * 256.f;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int k = kw * 64 + s * 16;
        const uint4 q0 = *reinterpret_cast<const uint4*>(&query[r8][k]);
        const uint4 q1 = *reinterpret_cast<const uint4*>(&query[r8][k + 8]);
        const uint4 k0 = decode8_hot_fast(
            *reinterpret_cast<const uint2*>(&tile[nr][k]), ks256);
        const uint4 k1 = decode8_hot_fast(
            *reinterpret_cast<const uint2*>(&tile[nr][k + 8]), ks256);
        mma(acc, q0.x, q0.y, k0.x, k0.y);
        mma(acc, q0.z, q0.w, k0.z, k0.w);
        mma(acc, q1.x, q1.y, k1.x, k1.y);
        mma(acc, q1.z, q1.w, k1.z, k1.w);
      }
    } else {
      const float ks = kscale[nr];
      const bool hot_nr = hots[nr] >= 0;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int k = kw * 64 + s * 16;
        const uint4 q0 = *reinterpret_cast<const uint4*>(&query[r8][k]);
        const uint4 q1 = *reinterpret_cast<const uint4*>(&query[r8][k + 8]);
        const uint4 k0 = decode8_exact(
            *reinterpret_cast<const uint2*>(&tile[nr][k]), ks, hot_nr);
        const uint4 k1 = decode8_exact(
            *reinterpret_cast<const uint2*>(&tile[nr][k + 8]), ks, hot_nr);
        mma(acc, q0.x, q0.y, k0.x, k0.y);
        mma(acc, q0.z, q0.w, k0.z, k0.w);
        mma(acc, q1.x, q1.y, k1.x, k1.y);
        mma(acc, q1.z, q1.w, k1.z, k1.w);
      }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int h = (e & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int col = nt * 32 + ((lane >> 2) & 3) * 8 +
                      ((e & 1) | (((lane >> 1) & 1) << 1) | ((e >> 2) << 2));
      scores[kw][h][col] = acc[e];
    }
    __syncthreads();
    for (int v = t; v < 8 * C; v += 256) {
      const int h = v / C, k = v % C;
      const float sum =
          ((scores[0][h][k] + scores[1][h][k]) + scores[2][h][k]) +
          scores[3][h][k];
      scores[0][h][k] =
          slots[k] >= 0 ? sum * (0.0625f * 1.4426950408889634f) : -1e20f;
    }
    __syncthreads();
    float maximum = fmaxf(scores[0][warp][lane], scores[0][warp][lane + 32]);
#pragma unroll
    for (int s = 16; s; s >>= 1)
      maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, s));
    maximum = fmaxf(running_max, maximum);
    const float p0 =
        slots[lane] >= 0 ? fast_exp2(scores[0][warp][lane] - maximum) : 0.f;
    const float p1 = slots[lane + 32] >= 0
                         ? fast_exp2(scores[0][warp][lane + 32] - maximum)
                         : 0.f;
    scores[0][warp][lane] = p0;
    scores[0][warp][lane + 32] = p1;
    float sum = p0 + p1;
#pragma unroll
    for (int s = 16; s; s >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, s);
    const float scale = fast_exp2(running_max - maximum);
    running_sum = __fmaf_rn(running_sum, scale, sum);
    running_max = maximum;
    if (lane == 0) alpha[warp] = scale;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < kChunks; ++i) {
      const int v = t + i * 256, token = v >> 4, dim = (v & 15) << 4;
      *reinterpret_cast<uint2*>(&tile[token][dim]) =
          make_uint2(vraw[i].x, vraw[i].y);
      *reinterpret_cast<uint2*>(&tile[token][dim + 8]) =
          make_uint2(vraw[i].z, vraw[i].w);
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < H; ++h) result[h] *= alpha[h];
    if constexpr (IS_INT8) {
#pragma unroll 4
      for (int k = 0; k < C; k += 2) {
        const float2 vs = *reinterpret_cast<const float2*>(&vscale[k]);
        const uint32_t c01 =
            unsigned(tile[k][t]) | (unsigned(tile[k + 1][t]) << 8);
        const uint32_t h01 = int8x2_half(c01, 0x4140u);
        const float2 d01 =
            __half22float2(*reinterpret_cast<const half2*>(&h01));
        const float v0 = __half2float(__float2half_rn(__fmul_rn(d01.x, vs.x)));
        const float v1 = __half2float(__float2half_rn(__fmul_rn(d01.y, vs.y)));
#pragma unroll
        for (int h = 0; h < H; ++h) {
          const float2 sc = *reinterpret_cast<const float2*>(&scores[0][h][k]);
          result[h] = __fmaf_rn(sc.x, v0, result[h]);
          result[h] = __fmaf_rn(sc.y, v1, result[h]);
        }
      }
    } else if (all_hot) {
#pragma unroll 4
      for (int k = 0; k < C; k += 2) {
        const float2 vs = *reinterpret_cast<const float2*>(&vscale[k]);
        const uint32_t c01 =
            unsigned(tile[k][t]) | (unsigned(tile[k + 1][t]) << 8);
        const uint32_t h01 = e4m3x2_half(c01, 0x4140u);
        const float2 d01 =
            __half22float2(*reinterpret_cast<const half2*>(&h01));
        const float v0 =
            __half2float(__float2half_rn(__fmul_rn(d01.x, vs.x * 256.f)));
        const float v1 =
            __half2float(__float2half_rn(__fmul_rn(d01.y, vs.y * 256.f)));
#pragma unroll
        for (int h = 0; h < H; ++h) {
          const float2 sc = *reinterpret_cast<const float2*>(&scores[0][h][k]);
          result[h] = __fmaf_rn(sc.x, v0, result[h]);
          result[h] = __fmaf_rn(sc.y, v1, result[h]);
        }
      }
    } else {
#pragma unroll 4
      for (int k = 0; k < C; ++k) {
        const float dec = e4m3_exact(tile[k][t], hots[k] >= 0);
        const float value =
            __half2float(__float2half_rn(__fmul_rn(dec, vscale[k])));
#pragma unroll
        for (int h = 0; h < H; ++h)
          result[h] = __fmaf_rn(scores[0][h][k], value, result[h]);
      }
    }
  }
  if (lane == 0 && warp < H) {
    a.state[((row * H + warp) * a.splits + split) * 2] = running_max;
    a.state[((row * H + warp) * a.splits + split) * 2 + 1] = running_sum;
  }
#pragma unroll
  for (int h = 0; h < H; ++h)
    a.partial[((row * H + h) * a.splits + split) * D + t] = result[h];
}

// Single-launch H=12 (DCP=2 gathered queries) hot-cache reader: reads each
// 64-token K/V tile ONCE across both 6-head groups (halving hot-cache HBM2
// traffic and kernel launches vs 2x H=6 serial dispatch).
template <bool IS_INT8 = false>
__global__ __launch_bounds__(256, 2) void partial_hot_fp8_lite_h12(Args a) {
  constexpr int H12 = 12;
  const int row = blockIdx.y, split = blockIdx.x;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  __shared__ __align__(16) half query[2][8][PAD];
  __shared__ __align__(16) unsigned char tile[C][KP];
  __shared__ __align__(16) float scores[4][8][C];
  __shared__ __align__(16) float probs[H12][C];
  __shared__ int64_t slots[C];
  __shared__ int hots[C];
  __shared__ __align__(16) float kscale[C], vscale[C];
  __shared__ float alpha[H12];
  const int req = a.requests[row];
  const int64_t position = a.positions[row];
  const int length = req >= 0 && req < a.num_requests ? a.lengths[req] : 0;
  const int head = t / 32, d8 = (t % 32) * 8;
#pragma unroll
  for (int hg = 0; hg < 2; ++hg) {
    const uint4 qv =
        head < H ? __ldg(reinterpret_cast<const uint4*>(
                       a.q + row * a.qs0 + (hg * H + head) * a.qs1 + d8))
                 : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&query[hg][head][d8]) = qv;
  }
  const int nt = warp & 1, kw = warp >> 1;
  const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int nr =
      nt * 32 + ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
  constexpr int kChunks = C * 16 / 256;
  const bool kv_aligned16 = ((reinterpret_cast<uintptr_t>(a.hot) |
                              reinterpret_cast<uintptr_t>(a.history)) &
                             15u) == 0u;
  float running_max[2] = {__int_as_float(0xff800000),
                          __int_as_float(0xff800000)};
  float running_sum[2] = {0.f, 0.f};
  float result[H12] = {};
  for (int tl = 0; tl < a.tiles; ++tl) {
    const int base = (split * a.tiles + tl) * C;
    if (base >= a.width) break;
    __syncthreads();
    bool my_hot_or_inv = true;
    if (t < C) {
      const int col = base + t;
      const int logical = col < a.width ? a.indices[row * a.is0 + col] : -1;
      int64_t slot = -1;
      if (req >= 0 && req < a.num_requests && logical >= 0 &&
          logical <= position && logical < length &&
          logical / a.page < a.table_width) {
        const int physical = a.table[req * a.ts0 + logical / a.page];
        if (physical >= 0 && physical < a.blocks)
          slot = int64_t(physical) * a.page + logical % a.page;
      }
      int hot = slot >= 0 ? a.resolved[row * a.rs0 + col] : -1;
      if (hot == -1 && slot >= 0 && a.page_slots != nullptr &&
          a.tags != nullptr) {
        const int64_t p4 = slot >> 2;
        if (p4 < a.page_slots_len) {
          const int32_t reg = a.page_slots[p4];
          if (reg >= 0 && reg < a.hot_pages &&
              a.tags[reg] == static_cast<int32_t>(p4)) {
            hot = (reg << 2) | static_cast<int>(slot & 3);
          }
        }
      }
      slots[t] = slot;
      hots[t] = hot;
      my_hot_or_inv = (slot < 0) || (hot >= 0);
      if (slot < 0) {
        kscale[t] = 0.f;
        vscale[t] = 0.f;
      } else if (hot >= 0) {
        const float2 hs = __ldg(
            reinterpret_cast<const float2*>(a.hot_scales + int64_t(hot) * 2));
        kscale[t] = hs.x;
        vscale[t] = hs.y;
      } else {
        const float2 ms =
            __ldg(reinterpret_cast<const float2*>(a.scales + slot * 2));
        kscale[t] = ms.x;
        vscale[t] = ms.y;
      }
    }
    const bool all_hot = __syncthreads_and(my_hot_or_inv);
    uint4 vraw[kChunks];
#pragma unroll
    for (int i = 0; i < kChunks; ++i) {
      const int v = t + i * 256, token = v >> 4, dim = (v & 15) << 4;
      const int64_t slot = slots[token];
      uint4 kraw = make_uint4(0, 0, 0, 0);
      vraw[i] = make_uint4(0, 0, 0, 0);
      if (slot >= 0) {
        const int hot = hots[token];
        const unsigned char* src_k;
        const unsigned char* src_v;
        if (all_hot || hot >= 0) {
          src_k = reinterpret_cast<const unsigned char*>(a.hot) +
                  int64_t(hot) * 2 * D + dim;
          src_v = src_k + D;
        } else {
          const int block = slot / a.page, off = slot % a.page;
          src_k = a.history + (int64_t(block) * 2 * a.page + off) * D + dim;
          src_v = src_k + int64_t(a.page) * D;
        }
        if (kv_aligned16) {
          kraw = __ldg(reinterpret_cast<const uint4*>(src_k));
          vraw[i] = __ldg(reinterpret_cast<const uint4*>(src_v));
        } else {
          const uint2 kl = __ldg(reinterpret_cast<const uint2*>(src_k));
          const uint2 kh = __ldg(reinterpret_cast<const uint2*>(src_k + 8));
          const uint2 vl = __ldg(reinterpret_cast<const uint2*>(src_v));
          const uint2 vh = __ldg(reinterpret_cast<const uint2*>(src_v + 8));
          kraw = make_uint4(kl.x, kl.y, kh.x, kh.y);
          vraw[i] = make_uint4(vl.x, vl.y, vh.x, vh.y);
        }
      }
      *reinterpret_cast<uint2*>(&tile[token][dim]) = make_uint2(kraw.x, kraw.y);
      *reinterpret_cast<uint2*>(&tile[token][dim + 8]) =
          make_uint2(kraw.z, kraw.w);
    }
    __syncthreads();

    // Decode K once per s-step and accumulate BOTH 6-head groups together!
    float acc0[8] = {}, acc1[8] = {};
    if constexpr (IS_INT8) {
      const float ks = kscale[nr];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int k = kw * 64 + s * 16;
        const uint4 k0 = decode8_int8_scaled(
            *reinterpret_cast<const uint2*>(&tile[nr][k]), ks);
        const uint4 k1 = decode8_int8_scaled(
            *reinterpret_cast<const uint2*>(&tile[nr][k + 8]), ks);
        const uint4 qa0 = *reinterpret_cast<const uint4*>(&query[0][r8][k]);
        const uint4 qa1 = *reinterpret_cast<const uint4*>(&query[0][r8][k + 8]);
        mma(acc0, qa0.x, qa0.y, k0.x, k0.y);
        mma(acc0, qa0.z, qa0.w, k0.z, k0.w);
        mma(acc0, qa1.x, qa1.y, k1.x, k1.y);
        mma(acc0, qa1.z, qa1.w, k1.z, k1.w);
        const uint4 qb0 = *reinterpret_cast<const uint4*>(&query[1][r8][k]);
        const uint4 qb1 = *reinterpret_cast<const uint4*>(&query[1][r8][k + 8]);
        mma(acc1, qb0.x, qb0.y, k0.x, k0.y);
        mma(acc1, qb0.z, qb0.w, k0.z, k0.w);
        mma(acc1, qb1.x, qb1.y, k1.x, k1.y);
        mma(acc1, qb1.z, qb1.w, k1.z, k1.w);
      }
    } else if (all_hot) {
      const float ks256 = kscale[nr] * 256.f;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int k = kw * 64 + s * 16;
        const uint4 k0 = decode8_hot_fast(
            *reinterpret_cast<const uint2*>(&tile[nr][k]), ks256);
        const uint4 k1 = decode8_hot_fast(
            *reinterpret_cast<const uint2*>(&tile[nr][k + 8]), ks256);
        const uint4 qa0 = *reinterpret_cast<const uint4*>(&query[0][r8][k]);
        const uint4 qa1 = *reinterpret_cast<const uint4*>(&query[0][r8][k + 8]);
        mma(acc0, qa0.x, qa0.y, k0.x, k0.y);
        mma(acc0, qa0.z, qa0.w, k0.z, k0.w);
        mma(acc0, qa1.x, qa1.y, k1.x, k1.y);
        mma(acc0, qa1.z, qa1.w, k1.z, k1.w);
        const uint4 qb0 = *reinterpret_cast<const uint4*>(&query[1][r8][k]);
        const uint4 qb1 = *reinterpret_cast<const uint4*>(&query[1][r8][k + 8]);
        mma(acc1, qb0.x, qb0.y, k0.x, k0.y);
        mma(acc1, qb0.z, qb0.w, k0.z, k0.w);
        mma(acc1, qb1.x, qb1.y, k1.x, k1.y);
        mma(acc1, qb1.z, qb1.w, k1.z, k1.w);
      }
    } else {
      const float ks = kscale[nr];
      const bool hot_nr = hots[nr] >= 0;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int k = kw * 64 + s * 16;
        const uint4 k0 = decode8_exact(
            *reinterpret_cast<const uint2*>(&tile[nr][k]), ks, hot_nr);
        const uint4 k1 = decode8_exact(
            *reinterpret_cast<const uint2*>(&tile[nr][k + 8]), ks, hot_nr);
        const uint4 qa0 = *reinterpret_cast<const uint4*>(&query[0][r8][k]);
        const uint4 qa1 = *reinterpret_cast<const uint4*>(&query[0][r8][k + 8]);
        mma(acc0, qa0.x, qa0.y, k0.x, k0.y);
        mma(acc0, qa0.z, qa0.w, k0.z, k0.w);
        mma(acc0, qa1.x, qa1.y, k1.x, k1.y);
        mma(acc0, qa1.z, qa1.w, k1.z, k1.w);
        const uint4 qb0 = *reinterpret_cast<const uint4*>(&query[1][r8][k]);
        const uint4 qb1 = *reinterpret_cast<const uint4*>(&query[1][r8][k + 8]);
        mma(acc1, qb0.x, qb0.y, k0.x, k0.y);
        mma(acc1, qb0.z, qb0.w, k0.z, k0.w);
        mma(acc1, qb1.x, qb1.y, k1.x, k1.y);
        mma(acc1, qb1.z, qb1.w, k1.z, k1.w);
      }
    }

    auto finish_softmax = [&](int hg, float (&acc)[8]) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int h = (e & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int col = nt * 32 + ((lane >> 2) & 3) * 8 +
                        ((e & 1) | (((lane >> 1) & 1) << 1) | ((e >> 2) << 2));
        scores[kw][h][col] = acc[e];
      }
      __syncthreads();
      for (int v = t; v < 8 * C; v += 256) {
        const int h = v / C, k = v % C;
        const float sum =
            ((scores[0][h][k] + scores[1][h][k]) + scores[2][h][k]) +
            scores[3][h][k];
        scores[0][h][k] =
            slots[k] >= 0 ? sum * (0.0625f * 1.4426950408889634f) : -1e20f;
      }
      __syncthreads();
      if (warp < H) {
        float maximum =
            fmaxf(scores[0][warp][lane], scores[0][warp][lane + 32]);
#pragma unroll
        for (int s = 16; s; s >>= 1)
          maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, s));
        maximum = fmaxf(running_max[hg], maximum);
        const float p0 =
            slots[lane] >= 0 ? fast_exp2(scores[0][warp][lane] - maximum) : 0.f;
        const float p1 = slots[lane + 32] >= 0
                             ? fast_exp2(scores[0][warp][lane + 32] - maximum)
                             : 0.f;
        probs[hg * H + warp][lane] = p0;
        probs[hg * H + warp][lane + 32] = p1;
        float sum = p0 + p1;
#pragma unroll
        for (int s = 16; s; s >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, s);
        const float scale = fast_exp2(running_max[hg] - maximum);
        running_sum[hg] = __fmaf_rn(running_sum[hg], scale, sum);
        running_max[hg] = maximum;
        if (lane == 0) alpha[hg * H + warp] = scale;
      }
      __syncthreads();
    };
    finish_softmax(0, acc0);
    finish_softmax(1, acc1);

#pragma unroll
    for (int i = 0; i < kChunks; ++i) {
      const int v = t + i * 256, token = v >> 4, dim = (v & 15) << 4;
      *reinterpret_cast<uint2*>(&tile[token][dim]) =
          make_uint2(vraw[i].x, vraw[i].y);
      *reinterpret_cast<uint2*>(&tile[token][dim + 8]) =
          make_uint2(vraw[i].z, vraw[i].w);
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < H12; ++h) result[h] *= alpha[h];
    if constexpr (IS_INT8) {
#pragma unroll 4
      for (int k = 0; k < C; k += 2) {
        const float2 vs = *reinterpret_cast<const float2*>(&vscale[k]);
        const uint32_t c01 =
            unsigned(tile[k][t]) | (unsigned(tile[k + 1][t]) << 8);
        const uint32_t h01 = int8x2_half(c01, 0x4140u);
        const float2 d01 =
            __half22float2(*reinterpret_cast<const half2*>(&h01));
        const float v0 = __half2float(__float2half_rn(__fmul_rn(d01.x, vs.x)));
        const float v1 = __half2float(__float2half_rn(__fmul_rn(d01.y, vs.y)));
#pragma unroll
        for (int h = 0; h < H12; ++h) {
          const float2 sc = *reinterpret_cast<const float2*>(&probs[h][k]);
          result[h] = __fmaf_rn(sc.x, v0, result[h]);
          result[h] = __fmaf_rn(sc.y, v1, result[h]);
        }
      }
    } else if (all_hot) {
#pragma unroll 4
      for (int k = 0; k < C; k += 2) {
        const float2 vs = *reinterpret_cast<const float2*>(&vscale[k]);
        const uint32_t c01 =
            unsigned(tile[k][t]) | (unsigned(tile[k + 1][t]) << 8);
        const uint32_t h01 = e4m3x2_half(c01, 0x4140u);
        const float2 d01 =
            __half22float2(*reinterpret_cast<const half2*>(&h01));
        const float v0 =
            __half2float(__float2half_rn(__fmul_rn(d01.x, vs.x * 256.f)));
        const float v1 =
            __half2float(__float2half_rn(__fmul_rn(d01.y, vs.y * 256.f)));
#pragma unroll
        for (int h = 0; h < H12; ++h) {
          const float2 sc = *reinterpret_cast<const float2*>(&probs[h][k]);
          result[h] = __fmaf_rn(sc.x, v0, result[h]);
          result[h] = __fmaf_rn(sc.y, v1, result[h]);
        }
      }
    } else {
#pragma unroll 4
      for (int k = 0; k < C; ++k) {
        const float dec = e4m3_exact(tile[k][t], hots[k] >= 0);
        const float value =
            __half2float(__float2half_rn(__fmul_rn(dec, vscale[k])));
#pragma unroll
        for (int h = 0; h < H12; ++h)
          result[h] = __fmaf_rn(probs[h][k], value, result[h]);
      }
    }
  }
  if (lane == 0 && warp < H) {
    a.state[((row * H12 + warp) * a.splits + split) * 2] = running_max[0];
    a.state[((row * H12 + warp) * a.splits + split) * 2 + 1] = running_sum[0];
    a.state[((row * H12 + H + warp) * a.splits + split) * 2] = running_max[1];
    a.state[((row * H12 + H + warp) * a.splits + split) * 2 + 1] =
        running_sum[1];
  }
#pragma unroll
  for (int h = 0; h < H12; ++h)
    a.partial[((row * H12 + h) * a.splits + split) * D + t] = result[h];
}

// Prefill over staged E4M3 history, one CTA per query row: every 64-key tile
// of the row with an online softmax and the gated output written directly
// (no partial/state workspace, no merge pass). Software-pipelined because a
// few CTAs per SM cannot hide latency for each other: tile j + 2 is located
// in three stages spread over tile j (index, table, scales), tile j + 1's K
// is loaded once tile j's K is in shared memory and its V once tile j's V
// is, and tiles without a valid key are skipped. K and V tiles decode to
// exact unscaled FP16 (a few bit operations, no table, no rounding); the
// per-key K scale multiplies the FP32 score and the per-key V scale the PV
// weight. QK on tensor cores with FP32 accumulation and softmax; PV in FP32
// FMAs, or with MMA_PV on tensor cores (FP16 weights, FP32 accumulation).
template <int MIN_BLOCKS, bool MMA_PV, bool IS_INT8 = false,
          bool GPU_INT8 = false, int NH = H>
__global__ __launch_bounds__(256, MIN_BLOCKS) void rows_fp8(Args a) {
  const int row = blockIdx.x;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  __shared__ __align__(16) half query[8][PAD];
  // Padded rows: the QK K reads (8-row groups), the PV V reads (4 rows) and
  // the PV probability reads (8 head rows) would otherwise share banks.
  constexpr int RKP = 296, SP = C + 4;
  __shared__ __align__(16) unsigned char tile[C][RKP];
  __shared__ __align__(16) float scores[4][8][SP];
  __shared__ int64_t slots[3][C];
  __shared__ float kscale[3][C], vscale[3][C];
  __shared__ float alpha[8], denom[8];
  const int req = a.requests[row];
  const int64_t position = a.positions ? a.positions[row] : INT64_MAX;
  const bool live = req >= 0 && req < a.num_requests;
  const int length = (live && a.lengths) ? a.lengths[req] : INT_MAX;
  const int ntiles = (a.width + C - 1) / C;
  // Locate stages (threads t < C, key t of the located tile).
  int logical = -1;
  int64_t found = -1;
  float found_k = 0.f, found_v = 0.f;
  auto stage_index = [&](int j) {
    const int col = j * C + t;
    logical = t < C && j < ntiles && col < a.width
                  ? a.indices[row * a.is0 + col]
                  : -1;
  };
  auto stage_table = [&]() {
    found = -1;
    if (live && logical >= 0 && logical <= position && logical < length &&
        logical / a.page < a.table_width) {
      const int physical = a.table[req * a.ts0 + logical / a.page];
      if (physical >= 0 && physical < a.blocks)
        found = int64_t(physical) * a.page + logical % a.page;
    }
  };
  // Scales: for E4M3, times 2^8 because tiles decode to value * 2^-8;
  // for INT8, K uses factor 1 while V pre-boosts by 127.0f so p * vscale
  // stays in FP16 normal range without ever exceeding 65504.0f (rescaled by
  // 1/127.0f at emit, 0 loop cost).
  auto stage_scales = [&]() {
    constexpr float kKDecodeFactor = IS_INT8 ? 1.f : 256.f;
    constexpr float kVDecodeFactor = IS_INT8 ? 127.f : 256.f;
    if constexpr (GPU_INT8) {
      if (found >= 0) {
        const int block = found / a.page, off = found % a.page;
        found_k = __ldg(a.k_scales + int64_t(block) * a.ksb_s +
                        int64_t(off) * a.kst_s) *
                  kKDecodeFactor;
        found_v = __ldg(a.v_scales + int64_t(block) * a.vsb_s +
                        int64_t(off) * a.vst_s) *
                  kVDecodeFactor;
      } else {
        found_k = 0.f;
        found_v = 0.f;
      }
    } else {
      found_k = found >= 0 ? __ldg(a.scales + found * 2) * kKDecodeFactor : 0.f;
      found_v =
          found >= 0 ? __ldg(a.scales + found * 2 + 1) * kVDecodeFactor : 0.f;
    }
  };
  auto stage_store = [&](int b) {
    if (t < C) {
      slots[b][t] = found;
      kscale[b][t] = found_k;
      vscale[b][t] = found_v;
    }
    return t < C && found >= 0;
  };
  constexpr int kChunks = C * 32 / 256;
  uint2 kraw[kChunks], vraw[kChunks];
  auto load = [&](uint2(&raw)[kChunks], int b, int kv) {
#pragma unroll
    for (int i = 0; i < kChunks; ++i) {
      const int v = t + i * 256, token = v / 32, dim = (v % 32) * 8;
      const int64_t slot = slots[b][token];
      raw[i] = make_uint2(0, 0);
      if (slot >= 0) {
        const int block = slot / a.page, off = slot % a.page;
        if constexpr (GPU_INT8) {
          const int8_t* ptr = kv ? (a.v_cache + int64_t(block) * a.vb_s +
                                    int64_t(off) * a.vt_s + dim)
                                 : (a.k_cache + int64_t(block) * a.kb_s +
                                    int64_t(off) * a.kt_s + dim);
          raw[i] = __ldg(reinterpret_cast<const uint2*>(ptr));
        } else {
          raw[i] = __ldg(reinterpret_cast<const uint2*>(
              a.history + (int64_t(block) * 2 * a.page + off) * D + dim +
              (kv ? int64_t(a.page) * D : 0)));
        }
      }
    }
  };
  auto store = [&](const uint2(&raw)[kChunks]) {
#pragma unroll
    for (int i = 0; i < kChunks; ++i) {
      const int v = t + i * 256, token = v / 32, dim = (v % 32) * 8;
      *reinterpret_cast<uint2*>(&tile[token][dim]) = raw[i];
    }
  };
  {
    const int head = t / 32, d8 = (t % 32) * 8;
    const uint4 qv = head < NH ? __ldg(reinterpret_cast<const uint4*>(
                                     a.q + row * a.qs0 + head * a.qs1 + d8))
                               : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&query[head][d8]) = qv;
  }
  // Prologue: tiles 0 and 1 located, tile 0's K/V in flight.
  stage_index(0);
  stage_table();
  stage_scales();
  int count0 = __syncthreads_count(stage_store(0));
  stage_index(1);
  stage_table();
  stage_scales();
  int count1 = __syncthreads_count(stage_store(1));
  if (count0) {
    load(kraw, 0, 0);
    load(vraw, 0, 1);
  }
  const int nt = warp & 1, kw = warp >> 1;
  const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int nr =
      nt * 32 + ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
  float running_max = -1e20f, running_sum = 0.f;  // head `warp`
  float result[NH] = {};
  float pv[8] = {};  // MMA_PV: element e is head pv_head(e), dim pv_dim(e)
  const int c8 = r8;
  const int pv_base = warp * 32 + ((lane >> 2) & 3) * 8;
  auto pv_head = [&](int e) {
    return (e & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
  };
  auto pv_dim = [&](int e) {
    return pv_base + ((e & 1) | (((lane >> 1) & 1) << 1) | ((e >> 2) << 2));
  };
  for (int j = 0; j < ntiles; ++j) {
    const int b = j % 3, b1 = (j + 1) % 3, b2 = (j + 2) % 3;
    const bool current = count0 > 0;
    stage_index(j + 2);
    if (current) store(kraw);
    // Tile j + 1's K overlaps the rest of this tile.
    if (count1) load(kraw, b1, 0);
    __syncthreads();  // K tile published
    if (current) {
      float acc[8] = {};
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int k = kw * 64 + s * 16;
        const uint4 q0 = *reinterpret_cast<const uint4*>(&query[r8][k]);
        const uint4 q1 = *reinterpret_cast<const uint4*>(&query[r8][k + 8]);
        const uint4 k0 =
            IS_INT8 ? decode8_int8_unscaled(
                          *reinterpret_cast<const uint2*>(&tile[nr][k]))
                    : decode8_unscaled(
                          *reinterpret_cast<const uint2*>(&tile[nr][k]));
        const uint4 k1 =
            IS_INT8 ? decode8_int8_unscaled(
                          *reinterpret_cast<const uint2*>(&tile[nr][k + 8]))
                    : decode8_unscaled(
                          *reinterpret_cast<const uint2*>(&tile[nr][k + 8]));
        mma(acc, q0.x, q0.y, k0.x, k0.y);
        mma(acc, q0.z, q0.w, k0.z, k0.w);
        mma(acc, q1.x, q1.y, k1.x, k1.y);
        mma(acc, q1.z, q1.w, k1.z, k1.w);
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int h = (e & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int col = nt * 32 + ((lane >> 2) & 3) * 8 +
                        ((e & 1) | (((lane >> 1) & 1) << 1) | ((e >> 2) << 2));
        scores[kw][h][col] = acc[e];
      }
    }
    stage_table();
    __syncthreads();  // QK partials published, K tile retired
    if (current) {
      store(vraw);
      // Warp `warp` owns head row `warp`: reduce the four K-quarter
      // partials of its keys, then the online-softmax update.
      float s0 = ((scores[0][warp][lane] + scores[1][warp][lane]) +
                  scores[2][warp][lane]) +
                 scores[3][warp][lane];
      float s1 = ((scores[0][warp][lane + 32] + scores[1][warp][lane + 32]) +
                  scores[2][warp][lane + 32]) +
                 scores[3][warp][lane + 32];
      const bool v0 = slots[b][lane] >= 0, v1 = slots[b][lane + 32] >= 0;
      // Per-key K scale after the dot product (unscaled K operands).
      s0 = v0 ? s0 * kscale[b][lane] * (0.0625f * 1.4426950408889634f) : -1e20f;
      s1 = v1 ? s1 * kscale[b][lane + 32] * (0.0625f * 1.4426950408889634f)
              : -1e20f;
      float maximum = fmaxf(s0, s1);
#pragma unroll
      for (int s = 16; s; s >>= 1)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, s));
      maximum = fmaxf(maximum, running_max);
      const float p0 = v0 ? fast_exp2(s0 - maximum) : 0.f;
      const float p1 = v1 ? fast_exp2(s1 - maximum) : 0.f;
      // PV weights carry the per-key V scale (unscaled V operands).
      scores[0][warp][lane] = p0 * vscale[b][lane];
      scores[0][warp][lane + 32] = p1 * vscale[b][lane + 32];
      float sum = p0 + p1;
#pragma unroll
      for (int s = 16; s; s >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, s);
      const float scale = fast_exp2(running_max - maximum);
      running_sum = running_sum * scale + sum;
      running_max = maximum;
      if (lane == 0) alpha[warp] = scale;
    }
    // Tile j + 1's V overlaps this tile's PV and the next QK.
    if (count1) load(vraw, b1, 1);
    stage_scales();
    __syncthreads();  // V tile, probabilities and alpha published
    if (current) {
      if constexpr (MMA_PV) {
#pragma unroll
        for (int e = 0; e < 8; ++e) pv[e] *= alpha[pv_head(e)];
        // Row-major V operand: 4 consecutive dims of key k + (lane & 3).
        const int vk = lane & 3, vn = pv_base + ((lane & 16) ? 4 : 0);
#pragma unroll 4
        for (int k = 0; k < C; k += 4) {
          const float4 p = *reinterpret_cast<const float4*>(&scores[0][c8][k]);
          const half2 p01 = __floats2half2_rn(p.x, p.y);
          const half2 p23 = __floats2half2_rn(p.z, p.w);
          const uint32_t codes =
              *reinterpret_cast<const uint32_t*>(&tile[k + vk][vn]);
          const uint32_t v01 = IS_INT8 ? int8x2_half(codes, 0x4140u)
                                       : e4m3x2_half(codes, 0x4140u);
          const uint32_t v23 = IS_INT8 ? int8x2_half(codes, 0x4342u)
                                       : e4m3x2_half(codes, 0x4342u);
          mma_rr(pv, *reinterpret_cast<const uint32_t*>(&p01),
                 *reinterpret_cast<const uint32_t*>(&p23), v01, v23);
        }
      } else {
#pragma unroll
        for (int h = 0; h < NH; ++h) result[h] *= alpha[h];
#pragma unroll 4
        for (int k = 0; k < C; ++k) {
          const float value =
              IS_INT8 ? static_cast<float>(static_cast<int8_t>(tile[k][t]))
                      : e4m3_bits(tile[k][t]) * (1.f / 256.f);
#pragma unroll
          for (int h = 0; h < NH; ++h)
            result[h] = __fmaf_rn(scores[0][h][k], value, result[h]);
        }
      }
    }
    // Publishes tile j + 2's location; tile/scores free for the next tile.
    const int count2 = __syncthreads_count(stage_store(b2));
    count0 = count1;
    count1 = count2;
  }
  if (lane == 0) denom[warp] = running_sum;
  if (a.window && lane == 0 && warp < NH) {
    a.state[(int64_t(row) * NH + warp) * 2] = running_max;
    a.state[(int64_t(row) * NH + warp) * 2 + 1] = running_sum;
  } else if (a.lse && lane == 0 && warp < NH) {
    a.lse[row * a.ls0 + warp] =
        running_sum > 0.f ? (running_max + log2f(running_sum)) : -CUDART_INF_F;
  }
  __syncthreads();
  auto emit = [&](int h, int dim, float sum) {
    constexpr float kInvVBoost = IS_INT8 ? (1.f / 127.f) : 1.f;
    float value = denom[h] > 0 ? __fdiv_rn(sum * kInvVBoost, denom[h]) : 0.f;
    if (a.window) {
      a.partial[(int64_t(row) * NH + h) * D + dim] = value;
      return;
    }
    if (a.gate) {
      value = __half2float(__float2half_rn(value));
      const float gate = __half2float(a.gate[row * a.gs0 + h * a.gs1 + dim]);
      value *= __fdiv_rn(1.f, 1.f + fast_exp2(-gate * 1.4426950408889634f));
    }
    if (a.out_f32) {
      a.out_f32[row * a.os0 + h * a.os1 + dim] = value;
    } else {
      a.out[row * a.os0 + h * a.os1 + dim] = __float2half_rn(value);
    }
  };
  if constexpr (MMA_PV) {
#pragma unroll
    for (int e = 0; e < 8; ++e)
      if (pv_head(e) < NH) emit(pv_head(e), pv_dim(e), pv[e]);
  } else {
#pragma unroll
    for (int h = 0; h < NH; ++h) emit(h, t, result[h]);
  }
}

template <int NH = H>
__global__ __launch_bounds__(256) void partial_gpu_fp16(Args a) {
  const int row = blockIdx.y, split = blockIdx.x;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  __shared__ __align__(16) half query[8][PAD];
  __shared__ __align__(16) half kv[C][PAD];
  __shared__ float scores[4][8][C];
  __shared__ int block_s[C];
  __shared__ int off_s[C];
  __shared__ float alpha[8];
  const int req = a.requests[row];
  const bool has_pos = (a.positions != nullptr);
  const bool has_len = (a.lengths != nullptr);
  const int64_t position = has_pos ? a.positions[row] : 0;
  const int length =
      (has_len && req >= 0 && req < a.num_requests) ? a.lengths[req] : 0;
  const int head = t / 32, d8 = (t % 32) * 8;
  const uint4 qv = head < NH ? __ldg(reinterpret_cast<const uint4*>(
                                   a.q + row * a.qs0 + head * a.qs1 + d8))
                             : make_uint4(0, 0, 0, 0);
  *reinterpret_cast<uint4*>(&query[head][d8]) = qv;
  const int nt = warp & 1, kw = warp >> 1;
  const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int nr =
      nt * 32 + ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
  constexpr int kChunks = C * 32 / 256;
  const half* kc = reinterpret_cast<const half*>(a.k_cache);
  const half* vc = reinterpret_cast<const half*>(a.v_cache);
  float running_max = __int_as_float(0xff800000), running_sum = 0.f;
  float result[NH] = {};
  for (int tile = 0; tile < a.tiles; ++tile) {
    const int base = (split * a.tiles + tile) * C;
    if (base >= a.width) break;
    __syncthreads();
    int blk = -1, off = 0;
    if (t < C) {
      const int col = base + t;
      const int logical = col < a.width ? a.indices[row * a.is0 + col] : -1;
      if (req >= 0 && req < a.num_requests && logical >= 0 &&
          (!has_pos || logical <= position) && (!has_len || logical < length)) {
        const int lp = logical / a.page;
        if (lp < a.table_width) {
          const int physical = a.table[req * a.ts0 + lp];
          if (physical >= 0 && physical < a.blocks) {
            blk = physical;
            off = logical % a.page;
          }
        }
      }
      block_s[t] = blk;
      off_s[t] = off;
    }
    if (!__syncthreads_or(t < C && blk >= 0)) continue;
    for (int v = t; v < C * 32; v += 256) {
      const int token = v / 32, dim = (v % 32) * 8;
      const int b = block_s[token];
      uint4 kv_val = make_uint4(0, 0, 0, 0);
      if (b >= 0) {
        const int64_t el =
            int64_t(b) * a.kb_s + int64_t(off_s[token]) * a.kt_s + dim;
        kv_val = __ldg(reinterpret_cast<const uint4*>(kc + el));
      }
      *reinterpret_cast<uint4*>(&kv[token][dim]) = kv_val;
    }
    __syncthreads();
    uint4 v_raw[kChunks];
#pragma unroll
    for (int i = 0; i < kChunks; ++i) {
      const int v = t + i * 256, token = v / 32, dim = (v % 32) * 8;
      const int b = block_s[token];
      v_raw[i] = make_uint4(0, 0, 0, 0);
      if (b >= 0) {
        const int64_t el =
            int64_t(b) * a.vb_s + int64_t(off_s[token]) * a.vt_s + dim;
        v_raw[i] = __ldg(reinterpret_cast<const uint4*>(vc + el));
      }
    }
    float acc[8] = {};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int k = kw * 64 + s * 16;
      const uint4 q0 = *reinterpret_cast<const uint4*>(&query[r8][k]);
      const uint4 q1 = *reinterpret_cast<const uint4*>(&query[r8][k + 8]);
      const uint4 k0 = *reinterpret_cast<const uint4*>(&kv[nr][k]);
      const uint4 k1 = *reinterpret_cast<const uint4*>(&kv[nr][k + 8]);
      mma(acc, q0.x, q0.y, k0.x, k0.y);
      mma(acc, q0.z, q0.w, k0.z, k0.w);
      mma(acc, q1.x, q1.y, k1.x, k1.y);
      mma(acc, q1.z, q1.w, k1.z, k1.w);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int h = (e & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int col = nt * 32 + ((lane >> 2) & 3) * 8 +
                      ((e & 1) | (((lane >> 1) & 1) << 1) | ((e >> 2) << 2));
      scores[kw][h][col] = acc[e];
    }
    __syncthreads();
    for (int v = t; v < NH * C; v += 256) {
      const int h = v / C, k = v % C;
      const float sum =
          ((scores[0][h][k] + scores[1][h][k]) + scores[2][h][k]) +
          scores[3][h][k];
      scores[0][h][k] =
          block_s[k] >= 0 ? sum * (0.0625f * 1.4426950408889634f) : -1e20f;
    }
    __syncthreads();
    if (warp < NH) {
      float maximum = fmaxf(scores[0][warp][lane], scores[0][warp][lane + 32]);
#pragma unroll
      for (int s = 16; s; s >>= 1)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, s));
      maximum = fmaxf(running_max, maximum);
      const float p0 =
          block_s[lane] >= 0 ? fast_exp2(scores[0][warp][lane] - maximum) : 0.f;
      const float p1 = block_s[lane + 32] >= 0
                           ? fast_exp2(scores[0][warp][lane + 32] - maximum)
                           : 0.f;
      scores[0][warp][lane] = p0;
      scores[0][warp][lane + 32] = p1;
      float sum = p0 + p1;
#pragma unroll
      for (int s = 16; s; s >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, s);
      const float scale = fast_exp2(running_max - maximum);
      running_sum = __fmaf_rn(running_sum, scale, sum);
      running_max = maximum;
      if (lane == 0) alpha[warp] = scale;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < kChunks; ++i) {
      const int v = t + i * 256, token = v / 32, dim = (v % 32) * 8;
      *reinterpret_cast<uint4*>(&kv[token][dim]) = v_raw[i];
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < NH; ++h) result[h] *= alpha[h];
#pragma unroll 4
    for (int k = 0; k < C; ++k) {
      const float value = __half2float(kv[k][t]);
#pragma unroll
      for (int h = 0; h < NH; ++h)
        result[h] = __fmaf_rn(scores[0][h][k], value, result[h]);
    }
  }
  __shared__ bool s_has_any;
  if (t == 0) s_has_any = false;
  __syncthreads();
  if (lane == 0 && warp < NH) {
    a.state[((row * NH + warp) * a.splits + split) * 2] = running_max;
    a.state[((row * NH + warp) * a.splits + split) * 2 + 1] = running_sum;
    if (running_sum > 0.f) s_has_any = true;
  }
  __syncthreads();
  if (s_has_any) {
#pragma unroll
    for (int h = 0; h < NH; ++h)
      a.partial[((row * NH + h) * a.splits + split) * D + t] = result[h];
  }
}

template <int NH = H>
__global__ void merge_n(Args a) {
  __shared__ float weights[64], denom_parts[64], scalars[2];
  merge_head<NH>(a, blockIdx.x / NH, blockIdx.x % NH, threadIdx.x, weights,
                 denom_parts, scalars);
}
}  // namespace device_qsa

void device_qsa_out(
    torch::Tensor q, torch::Tensor history, torch::Tensor scales,
    torch::Tensor indices, torch::Tensor table, torch::Tensor requests,
    torch::Tensor positions, torch::Tensor lengths, torch::Tensor out,
    std::optional<torch::Tensor> gate, torch::Tensor partial,
    torch::Tensor state, std::optional<torch::Tensor> hot = std::nullopt,
    std::optional<torch::Tensor> resolved = std::nullopt, int64_t tiles = 1,
    bool prefill = false, int64_t whole_rows = 0,
    std::optional<torch::Tensor> hot_scales = std::nullopt, bool window = false,
    std::optional<torch::Tensor> window_out = std::nullopt,
    std::optional<torch::Tensor> window_state = std::nullopt,
    std::optional<torch::Tensor> page_slots = std::nullopt,
    std::optional<torch::Tensor> tags = std::nullopt,
    std::optional<torch::Tensor> lse = std::nullopt, bool skip_merge = false) {
  const bool native_h12 =
      q.dim() == 3 && q.size(1) == 12 && !window && !window_out && !prefill &&
      !whole_rows && hot_scales.has_value() &&
      (history.scalar_type() == at::kByte ||
       history.scalar_type() == at::kChar) &&
      q.size(0) > 0 && q.size(0) <= 64 &&
      partial.numel() >=
          q.size(0) * 12 * ((indices.size(1) + 64 * tiles - 1) / (64 * tiles)) *
              256 &&
      state.numel() >= q.size(0) * 12 *
                           ((indices.size(1) + 64 * tiles - 1) / (64 * tiles)) *
                           2;
  if (!native_h12 && q.dim() == 3 && q.size(1) > 6 && q.size(1) % 6 == 0 &&
      !window && !window_out) {
    const int64_t total_heads = q.size(1);
    for (int64_t h0 = 0; h0 < total_heads; h0 += 6) {
      std::optional<torch::Tensor> g_slice;
      if (gate) g_slice = gate->narrow(1, h0, 6);
      std::optional<torch::Tensor> lse_slice;
      if (lse) lse_slice = lse->narrow(1, h0, 6);
      device_qsa_out(q.narrow(1, h0, 6), history, scales, indices, table,
                     requests, positions, lengths, out.narrow(1, h0, 6),
                     g_slice, partial, state, hot, resolved, tiles, prefill,
                     whole_rows, hot_scales, window, window_out, window_state,
                     page_slots, tags, lse_slice);
    }
    return;
  }
  const c10::cuda::CUDAGuard guard(q.device());
  const int64_t nh = native_h12 ? 12 : 6;
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kHalf && q.dim() == 3 &&
              q.size(0) > 0 && (whole_rows || q.size(0) <= 64) &&
              q.size(1) == nh && q.size(2) == 256 && q.stride(2) == 1);
  const bool is_e4m3 = history.scalar_type() == at::kByte;
  const bool is_int8 = history.scalar_type() == at::kChar;
  const bool byte_quant = is_e4m3 || is_int8;
  TORCH_CHECK((byte_quant || history.scalar_type() == at::kHalf) &&
              history.dim() == 5 && history.size(1) == 2 &&
              history.size(3) == 1 && history.size(4) == 256 &&
              history.is_contiguous());
  TORCH_CHECK(scales.scalar_type() == at::kFloat && scales.is_contiguous() &&
              scales.numel() ==
                  (byte_quant ? history.size(0) * history.size(2) * 2 : 2));
  TORCH_CHECK(indices.scalar_type() == at::kInt && indices.dim() == 2 &&
              indices.size(0) == q.size(0) && indices.stride(1) == 1 &&
              indices.size(1) > 0 && indices.size(1) <= 4096);
  TORCH_CHECK(table.scalar_type() == at::kInt && table.dim() == 2 &&
              table.stride(1) == 1 && requests.scalar_type() == at::kInt &&
              positions.scalar_type() == at::kLong &&
              lengths.scalar_type() == at::kInt);
  TORCH_CHECK(requests.numel() == q.size(0) && positions.numel() == q.size(0) &&
              lengths.numel() == table.size(0) && requests.is_contiguous() &&
              positions.is_contiguous() && lengths.is_contiguous());
  const bool out_is_f32 = out.scalar_type() == at::kFloat;
  TORCH_CHECK(
      out.sizes() == q.sizes() &&
      (out.scalar_type() == at::kHalf || out_is_f32) && out.stride(2) == 1 &&
      (!gate || (gate->sizes() == q.sizes() &&
                 gate->scalar_type() == at::kHalf && gate->stride(2) == 1)));
  if (lse) {
    TORCH_CHECK(lse->device() == q.device() &&
                lse->scalar_type() == at::kFloat && lse->dim() == 2 &&
                lse->size(0) == q.size(0) && lse->size(1) == q.size(1) &&
                lse->stride(1) == 1);
  }
  for (const auto& tensor : {history, scales, indices, table, requests,
                             positions, lengths, out, partial, state})
    TORCH_CHECK(tensor.device() == q.device());
  if (gate) TORCH_CHECK(gate->device() == q.device());
  TORCH_CHECK(hot.has_value() == resolved.has_value());
  TORCH_CHECK(
      !hot_scales || (hot && byte_quant),
      "Encoded hot storage requires E4M3 or INT8 authoritative history");
  if (hot) {
    TORCH_CHECK(hot->is_cuda() && hot->device() == q.device() &&
                hot->scalar_type() ==
                    (hot_scales ? history.scalar_type() : at::kHalf) &&
                hot->dim() == 3 && hot->size(1) == 2 && hot->size(2) == 256 &&
                hot->is_contiguous());
    TORCH_CHECK(
        reinterpret_cast<uintptr_t>(hot->data_ptr()) % (hot_scales ? 8 : 16) ==
            0,
        "QSA hot storage requires aligned vector loads");
    TORCH_CHECK(resolved->device() == q.device() &&
                resolved->scalar_type() == at::kInt && resolved->dim() == 2 &&
                resolved->size(0) >= q.size(0) &&
                resolved->size(1) >= indices.size(1) &&
                resolved->stride(1) == 1);
    if (hot_scales) {
      TORCH_CHECK(hot_scales->device() == q.device() &&
                  hot_scales->scalar_type() == at::kFloat &&
                  hot_scales->dim() == 2 &&
                  hot_scales->size(0) == hot->size(0) &&
                  hot_scales->size(1) == 2 && hot_scales->is_contiguous());
    }
  }
  TORCH_CHECK(reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0 &&
              q.stride(0) % 8 == 0 && q.stride(1) % 8 == 0);
  auto* prop = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(prop->major == 7 && prop->minor == 0);
  device_qsa::Args a{};
  a.q = reinterpret_cast<const half*>(q.data_ptr());
  a.history = reinterpret_cast<const unsigned char*>(history.data_ptr());
  a.scales = scales.data_ptr<float>();
  a.indices = indices.data_ptr<int>();
  a.table = table.data_ptr<int>();
  a.requests = requests.data_ptr<int>();
  a.positions = positions.data_ptr<int64_t>();
  a.lengths = lengths.data_ptr<int>();
  a.gate = gate ? reinterpret_cast<const half*>(gate->data_ptr()) : nullptr;
  a.hot = hot ? reinterpret_cast<const half*>(hot->data_ptr()) : nullptr;
  a.hot_scales = hot_scales ? hot_scales->data_ptr<float>() : nullptr;
  a.resolved = resolved ? resolved->data_ptr<int>() : nullptr;
  a.rs0 = resolved ? resolved->stride(0) : 0;
  if (hot && page_slots && tags && page_slots->is_cuda() &&
      page_slots->device() == q.device() &&
      page_slots->scalar_type() == at::kInt && page_slots->is_contiguous() &&
      tags->is_cuda() && tags->device() == q.device() &&
      tags->scalar_type() == at::kInt && tags->is_contiguous() &&
      tags->numel() == hot->size(0) / 4) {
    a.page_slots = page_slots->data_ptr<int32_t>();
    a.tags = tags->data_ptr<int32_t>();
    a.hot_pages = static_cast<int>(tags->numel());
    a.page_slots_len = page_slots->numel();
  }
  a.out = out_is_f32 ? nullptr : reinterpret_cast<half*>(out.data_ptr());
  a.out_f32 = out_is_f32 ? out.data_ptr<float>() : nullptr;
  a.lse = lse ? lse->data_ptr<float>() : nullptr;
  a.ls0 = lse ? lse->stride(0) : 0;
  a.partial = partial.data_ptr<float>();
  a.state = state.data_ptr<float>();
  a.window = window ? 1 : 0;
  TORCH_CHECK(window_out.has_value() == window_state.has_value());
  if (window_out) {
    TORCH_CHECK(
        !whole_rows && window_out->scalar_type() == at::kFloat &&
            window_state->scalar_type() == at::kFloat &&
            window_out->is_contiguous() && window_state->is_contiguous() &&
            window_out->numel() == q.size(0) * 6 * 256 &&
            window_state->numel() == q.size(0) * 6 * 2,
        "QSA window merge needs FP32 [M, 6, 256] rows and [M, 6, 2] state");
  }
  a.wout = window_out ? window_out->data_ptr<float>() : nullptr;
  a.wstate = window_state ? window_state->data_ptr<float>() : nullptr;
  TORCH_CHECK(
      !window ||
          (whole_rows && partial.scalar_type() == at::kFloat &&
           state.scalar_type() == at::kFloat && partial.is_contiguous() &&
           state.is_contiguous() && partial.numel() >= q.size(0) * 6 * 256 &&
           state.numel() >= q.size(0) * 6 * 2),
      "QSA window rows need FP32 [M, 6, 256] partial and [M, 6, 2] state");
  a.M = q.size(0);
  a.blocks = history.size(0);
  a.page = history.size(2);
  a.width = indices.size(1);
  a.table_width = table.size(1);
  a.num_requests = table.size(0);
  // Keys per CTA: `tiles` 64-key tiles with an online softmax (1: the
  // single-tile arithmetic of the decode readers).
  a.tiles = static_cast<int>(tiles);
  TORCH_CHECK(a.tiles >= 1);
  a.splits = (a.width + 64 * a.tiles - 1) / (64 * a.tiles);
  TORCH_CHECK(whole_rows || (partial.scalar_type() == at::kFloat &&
                             state.scalar_type() == at::kFloat &&
                             partial.is_contiguous() && state.is_contiguous() &&
                             partial.numel() >= a.M * nh * a.splits * 256 &&
                             state.numel() >= a.M * nh * a.splits * 2));
  a.qs0 = q.stride(0);
  a.qs1 = q.stride(1);
  a.is0 = indices.stride(0);
  a.ts0 = table.stride(0);
  a.os0 = out.stride(0);
  a.os1 = out.stride(1);
  a.gs0 = gate ? gate->stride(0) : 0;
  a.gs1 = gate ? gate->stride(1) : 0;
  const auto stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid(a.splits, a.M);
  if (whole_rows) {
    // One CTA per row, no workspace.
    // whole_rows: CTAs per SM (2 or 3), +10 for tensor-core PV.
    TORCH_CHECK(byte_quant && !hot);
    auto launch_rows = [&](auto int8_tag) {
      constexpr bool kInt8 = decltype(int8_tag)::value;
      switch (whole_rows) {
        case 2:
          device_qsa::rows_fp8<2, false, kInt8><<<a.M, 256, 0, stream>>>(a);
          break;
        case 3:
          device_qsa::rows_fp8<3, false, kInt8><<<a.M, 256, 0, stream>>>(a);
          break;
        case 12:
          device_qsa::rows_fp8<2, true, kInt8><<<a.M, 256, 0, stream>>>(a);
          break;
        case 13:
          device_qsa::rows_fp8<3, true, kInt8><<<a.M, 256, 0, stream>>>(a);
          break;
        default:
          TORCH_CHECK(false, "invalid whole_rows ", whole_rows);
      }
    };
    if (is_int8) {
      launch_rows(std::true_type{});
    } else {
      launch_rows(std::false_type{});
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  if (prefill && byte_quant && !hot && a.tiles == 1) {
    if (is_int8) {
      device_qsa::partial_fp8_lite<true><<<grid, 256, 0, stream>>>(a);
    } else {
      device_qsa::partial_fp8_lite<false><<<grid, 256, 0, stream>>>(a);
    }
  } else if (byte_quant && hot_scales) {
    const int cur_dev = q.device().index();
    if (native_h12) {
      if (is_int8) {
        static int configured_int8_h12_dev = -1;
        if (configured_int8_h12_dev != cur_dev) {
          cudaFuncSetAttribute(device_qsa::partial_hot_fp8_lite_h12<true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               100);
          configured_int8_h12_dev = cur_dev;
        }
        device_qsa::partial_hot_fp8_lite_h12<true><<<grid, 256, 0, stream>>>(a);
      } else {
        static int configured_h12_dev = -1;
        if (configured_h12_dev != cur_dev) {
          cudaFuncSetAttribute(device_qsa::partial_hot_fp8_lite_h12<false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               100);
          configured_h12_dev = cur_dev;
        }
        device_qsa::partial_hot_fp8_lite_h12<false>
            <<<grid, 256, 0, stream>>>(a);
      }
      if (!skip_merge) {
        device_qsa::merge_n<12><<<a.M * 12, 256, 0, stream>>>(a);
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
    if (is_int8) {
      static int configured_int8_dev = -1;
      if (configured_int8_dev != cur_dev) {
        cudaFuncSetAttribute(device_qsa::partial_hot_fp8_lite<true>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             100);
        configured_int8_dev = cur_dev;
      }
      device_qsa::partial_hot_fp8_lite<true><<<grid, 256, 0, stream>>>(a);
    } else {
      static int configured_dev = -1;
      if (configured_dev != cur_dev) {
        cudaFuncSetAttribute(device_qsa::partial_hot_fp8_lite<false>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             100);
        configured_dev = cur_dev;
      }
      device_qsa::partial_hot_fp8_lite<false><<<grid, 256, 0, stream>>>(a);
    }
  } else if (byte_quant && hot) {
    if (is_int8) {
      device_qsa::partial<true, true, false, true><<<grid, 256, 0, stream>>>(a);
    } else {
      device_qsa::partial<true, true, false, false>
          <<<grid, 256, 0, stream>>>(a);
    }
  } else if (byte_quant) {
    if (is_int8) {
      device_qsa::partial<true, false, false, true>
          <<<grid, 256, 0, stream>>>(a);
    } else {
      device_qsa::partial<true, false, false, false>
          <<<grid, 256, 0, stream>>>(a);
    }
  } else if (hot) {
    device_qsa::partial<false, true><<<grid, 256, 0, stream>>>(a);
  } else {
    device_qsa::partial<false, false><<<grid, 256, 0, stream>>>(a);
  }
  device_qsa::merge_n<6><<<a.M * 6, 256, 0, stream>>>(a);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
// Copy a contiguous run of authoritative host pages with the copy engine.
// History is a CUDA-addressable view of pinned storage; using its host alias
// avoids treating that view as an ordinary device-to-device tensor copy.
// Return false without writes for actual device history (the gather fallback).
bool stage_host_run(torch::Tensor history, torch::Tensor scales,
                    torch::Tensor out, torch::Tensor out_scales,
                    int64_t source_page, int64_t target_page, int64_t pages) {
  TORCH_CHECK(history.is_cuda() && out.is_cuda() &&
                  history.device() == out.device() && history.is_contiguous() &&
                  out.is_contiguous(),
              "QSA stage history must have contiguous same-device views");
  TORCH_CHECK(
      history.dim() == 5 && out.dim() == 5 && history.size(1) == 2 &&
          history.size(2) > 0 && history.size(2) % 4 == 0 &&
          history.size(3) == 1 && history.size(4) == 256 &&
          history.sizes().slice(1) == out.sizes().slice(1) &&
          history.scalar_type() == out.scalar_type() &&
          (history.scalar_type() == at::kByte ||
           history.scalar_type() == at::kChar ||
           history.scalar_type() == at::kHalf),
      "QSA stage history requires matching page-major 8-bit/FP16 views");
  TORCH_CHECK(source_page >= 0 && source_page <= history.size(0) &&
                  target_page >= 0 && target_page <= out.size(0) &&
                  pages >= 0 && pages <= history.size(0) - source_page &&
                  pages <= out.size(0) - target_page,
              "QSA stage page range is outside its source or destination");
  const bool fp8 =
      history.scalar_type() == at::kByte || history.scalar_type() == at::kChar;
  const int64_t scale_stride = 2 * history.size(2);
  if (fp8) {
    TORCH_CHECK(scales.is_cuda() && out_scales.is_cuda() &&
                    scales.device() == out.device() &&
                    out_scales.device() == out.device() &&
                    scales.scalar_type() == at::kFloat &&
                    out_scales.scalar_type() == at::kFloat &&
                    scales.is_contiguous() && out_scales.is_contiguous() &&
                    scales.numel() >= history.size(0) * scale_stride &&
                    out_scales.numel() >= out.size(0) * scale_stride,
                "QSA stage scales must cover the page-major FP8 views");
  }
  if (!pages) return true;
  const c10::cuda::CUDAGuard guard(out.device());
  cudaPointerAttributes source{}, destination{}, source_scales{}, dest_scales{};
  C10_CUDA_CHECK(cudaPointerGetAttributes(&source, history.data_ptr()));
  if (source.type != cudaMemoryTypeHost || source.hostPointer == nullptr)
    return false;
  C10_CUDA_CHECK(cudaPointerGetAttributes(&destination, out.data_ptr()));
  TORCH_CHECK(destination.type == cudaMemoryTypeDevice,
              "QSA stage destination must be device memory");
  if (fp8) {
    C10_CUDA_CHECK(cudaPointerGetAttributes(&source_scales, scales.data_ptr()));
    C10_CUDA_CHECK(
        cudaPointerGetAttributes(&dest_scales, out_scales.data_ptr()));
    TORCH_CHECK(source_scales.type == cudaMemoryTypeHost &&
                    source_scales.hostPointer != nullptr &&
                    dest_scales.type == cudaMemoryTypeDevice,
                "QSA stage requires host scales and device scale storage");
  }
  // Validate both copies before issuing either. Preserve the caller's stream
  // and existing buffer-free / completion events; no allocation or host wait.
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int64_t page_bytes = history.stride(0) * history.element_size();
  C10_CUDA_CHECK(cudaMemcpyAsync(
      static_cast<char*>(out.data_ptr()) + target_page * page_bytes,
      static_cast<const char*>(source.hostPointer) + source_page * page_bytes,
      pages * page_bytes, cudaMemcpyHostToDevice, stream));
  if (fp8) {
    C10_CUDA_CHECK(cudaMemcpyAsync(
        out_scales.data_ptr<float>() + target_page * scale_stride,
        static_cast<const float*>(source_scales.hostPointer) +
            source_page * scale_stride,
        pages * scale_stride * sizeof(float), cudaMemcpyHostToDevice, stream));
  }
  return true;
}

namespace host_prep {

__device__ __forceinline__ float to_f32(float v) { return v; }
__device__ __forceinline__ float to_f32(half v) { return __half2float(v); }

__device__ __forceinline__ uint8_t fp32_to_e4m3fn_rne(float x) {
  const uint32_t xbits = __float_as_uint(x);
  const uint32_t sign = (xbits >> 24) & 0x80u;
  const float value = fminf(fabsf(x), 448.0f);
  if (value == 0.0f) return static_cast<uint8_t>(sign);
  if (value < 0x1p-6f) {
    int sub;
    asm("cvt.rni.s32.f32 %0, %1;" : "=r"(sub) : "f"(value * 512.0f));
    sub = min(max(sub, 0), 8);
    return static_cast<uint8_t>(sign | static_cast<uint32_t>(sub));
  }
  const uint32_t vbits = __float_as_uint(value);
  const uint32_t rounded = (vbits + 0x7ffffu + ((vbits >> 20) & 1u)) >> 20;
  const int normal = min(max(static_cast<int>(rounded) - 960, 8), 126);
  return static_cast<uint8_t>(sign | static_cast<uint32_t>(normal));
}

template <bool FP8, bool HOT_FP8, bool IS_INT8 = false>
__device__ __forceinline__ void write_host_hot_kv(
    const uint4& val_u4, int64_t slot, int kv, int lane, int blocks,
    int page_size, int hot_pages, int64_t page_slots_len, void* history_raw,
    float* scales, const int32_t* tags, const int32_t* page_slots,
    void* hot_raw, float* hot_scales) {
  if (slot < 0 || slot >= static_cast<int64_t>(blocks) * page_size) return;
  const int64_t block = slot / page_size, tok = slot % page_size;
  const int64_t hist_elem =
      ((block * 2 + kv) * page_size + tok) * 256 + lane * 8;
  const int64_t page = slot >> 2;
  const int32_t resident =
      (page >= 0 && page < page_slots_len) ? page_slots[page] : -1;
  const bool update_hot = (resident >= 0 && resident < hot_pages) &&
                          (tags[resident] == static_cast<int32_t>(page));
  const int64_t hot_elem =
      ((static_cast<int64_t>(resident) * 4 + (slot & 3)) * 2 + kv) * 256 +
      lane * 8;

  if constexpr (FP8) {
    const half* vh = reinterpret_cast<const half*>(&val_u4);
    float vf[8];
    float m = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      vf[j] = __half2float(vh[j]);
      m = fmaxf(m, fabsf(vf[j]));
    }
#pragma unroll
    for (int s = 16; s > 0; s >>= 1)
      m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, s));
    float scale;
    uint2 packed;
    uint8_t* bytes = reinterpret_cast<uint8_t*>(&packed);
    if constexpr (IS_INT8) {
      scale = fmaxf(m * (1.0f / 127.0f), 1.0e-8f);
      const float inv_scale = 1.0f / scale;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int q;
        asm("cvt.rni.s32.f32 %0, %1;" : "=r"(q) : "f"(vf[j] * inv_scale));
        bytes[j] =
            static_cast<uint8_t>(static_cast<int8_t>(min(max(q, -127), 127)));
      }
    } else {
      scale = fmaxf(__fdiv_rn(m, 448.0f), 0x1p-126f);
#pragma unroll
      for (int j = 0; j < 8; ++j)
        bytes[j] = fp32_to_e4m3fn_rne(__fdiv_rn(vf[j], scale));
    }
    if (lane == 0) scales[slot * 2 + kv] = scale;

    *reinterpret_cast<uint2*>(static_cast<uint8_t*>(history_raw) + hist_elem) =
        packed;
    if (update_hot) {
      if constexpr (HOT_FP8) {
        *reinterpret_cast<uint2*>(static_cast<uint8_t*>(hot_raw) + hot_elem) =
            packed;
        if (lane == 0) hot_scales[resident * 8 + (slot & 3) * 2 + kv] = scale;
      } else {
        *reinterpret_cast<uint4*>(static_cast<half*>(hot_raw) + hot_elem) =
            IS_INT8 ? device_qsa::decode8_int8_scaled(packed, scale)
                    : device_qsa::decode8_bits(packed, scale);
      }
    }
  } else {
    *reinterpret_cast<uint4*>(static_cast<half*>(history_raw) + hist_elem) =
        val_u4;
    if (update_hot) {
      *reinterpret_cast<uint4*>(static_cast<half*>(hot_raw) + hot_elem) =
          val_u4;
    }
  }
}

template <typename CS, typename PosT, typename SlotT, bool FP8, bool HOT_FP8,
          bool IS_INT8 = false>
__global__ void prep_write_kernel(
    const half* __restrict__ qkv, int64_t ld_qkv, const PosT* __restrict__ pos,
    const CS* __restrict__ cos_sin, int rot, const half* __restrict__ qw,
    const half* __restrict__ kw, float eps, half* __restrict__ query_out,
    half* __restrict__ key_out, const SlotT* __restrict__ slots,
    void* __restrict__ history_raw, float* __restrict__ scales,
    const int32_t* __restrict__ tags, const int32_t* __restrict__ page_slots,
    void* __restrict__ hot_raw, float* __restrict__ hot_scales,
    int32_t* __restrict__ epoch, int HQ, int blocks, int page_size,
    int hot_pages, int64_t page_slots_len) {
  const int t = blockIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (warp > HQ + 1) return;

  if (warp == HQ + 1) {
    const int64_t sl = static_cast<int64_t>(slots[t]);
    const uint4 v = *reinterpret_cast<const uint4*>(
        qkv + static_cast<int64_t>(t) * ld_qkv + HQ * 512 + 256 + lane * 8);
    write_host_hot_kv<FP8, HOT_FP8, IS_INT8>(
        v, sl, 1, lane, blocks, page_size, hot_pages, page_slots_len,
        history_raw, scales, tags, page_slots, hot_raw, hot_scales);
    return;
  }

  const bool is_k = (warp == HQ);
  const half* src = qkv + static_cast<int64_t>(t) * ld_qkv +
                    (is_k ? HQ * 512 : warp * 512) + lane * 8;
  const uint4 raw = *reinterpret_cast<const uint4*>(src);
  const half* xh = reinterpret_cast<const half*>(&raw);
  const half* w = (is_k ? kw : qw) + lane * 8;
  const uint4 wraw = *reinterpret_cast<const uint4*>(w);
  const half* wh = reinterpret_cast<const half*>(&wraw);
  float x[8], ss = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    x[j] = __half2float(xh[j]);
    ss += x[j] * x[j];
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float inv = rsqrtf(ss * (1.0f / 256.0f) + eps);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    x[j] = __half2float(
        __float2half_rn(x[j] * inv * (1.0f + __half2float(wh[j]))));
  }
  const int half_rot = rot / 2, d0 = lane * 8;
  float px[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int off = half_rot / 8;
    const float up = __shfl_down_sync(0xffffffffu, x[j], off);
    const float dn = __shfl_up_sync(0xffffffffu, x[j], off);
    px[j] = (d0 < half_rot) ? up : dn;
  }
  if (d0 < rot) {
    const int64_t p = static_cast<int64_t>(pos[t]);
    const CS* cs = cos_sin + p * rot;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int d = d0 + j;
      const bool first = d < half_rot;
      const int i = first ? d : d - half_rot;
      const float c = to_f32(cs[i]), s = to_f32(cs[half_rot + i]);
      x[j] = first ? x[j] * c - px[j] * s : x[j] * c + px[j] * s;
    }
  }
  uint4 outv;
  half* oh = reinterpret_cast<half*>(&outv);
#pragma unroll
  for (int j = 0; j < 8; ++j) oh[j] = __float2half_rn(x[j]);
  if (!is_k) {
    *reinterpret_cast<uint4*>(
        query_out + (static_cast<int64_t>(t) * HQ + warp) * 256 + lane * 8) =
        outv;
  } else {
    *reinterpret_cast<uint4*>(key_out + static_cast<int64_t>(t) * 256 +
                              lane * 8) = outv;
    if (t == 0 && lane == 0) atomicAdd(epoch, 1);
    const int64_t sl = static_cast<int64_t>(slots[t]);
    write_host_hot_kv<FP8, HOT_FP8, IS_INT8>(
        outv, sl, 0, lane, blocks, page_size, hot_pages, page_slots_len,
        history_raw, scales, tags, page_slots, hot_raw, hot_scales);
  }
}

}  // namespace host_prep

void prep_write_out(torch::Tensor qkv, torch::Tensor pos, torch::Tensor cos_sin,
                    torch::Tensor qw, torch::Tensor kw, double eps,
                    torch::Tensor query_out, torch::Tensor key_out,
                    torch::Tensor slots, torch::Tensor history,
                    torch::Tensor scales, torch::Tensor tags,
                    torch::Tensor page_slots, torch::Tensor hot,
                    std::optional<torch::Tensor> hot_scales,
                    torch::Tensor epoch) {
  const c10::cuda::CUDAGuard guard(qkv.device());
  const int64_t M = qkv.size(0);
  if (M == 0) return;
  const int HQ = static_cast<int>(query_out.size(1));
  const int rot = static_cast<int>(cos_sin.size(1));
  TORCH_CHECK(qkv.is_cuda() && qkv.scalar_type() == at::kHalf &&
              qkv.dim() == 2 && M <= 64 && qkv.stride(1) == 1 &&
              qkv.size(1) >= HQ * 512 + 512);
  TORCH_CHECK(HQ >= 1 && HQ <= 24 && query_out.is_cuda() &&
              query_out.scalar_type() == at::kHalf &&
              query_out.sizes() == at::IntArrayRef({M, HQ, 256}) &&
              query_out.is_contiguous() && key_out.is_cuda() &&
              key_out.scalar_type() == at::kHalf &&
              key_out.sizes() == at::IntArrayRef({M, 1, 256}) &&
              key_out.is_contiguous());
  TORCH_CHECK(rot > 0 && rot <= 256 && rot % 16 == 0 &&
              cos_sin.is_contiguous() &&
              (cos_sin.scalar_type() == at::kFloat ||
               cos_sin.scalar_type() == at::kHalf));
  TORCH_CHECK(qw.scalar_type() == at::kHalf && qw.numel() == 256 &&
              qw.is_contiguous() && kw.scalar_type() == at::kHalf &&
              kw.numel() == 256 && kw.is_contiguous());
  TORCH_CHECK(
      pos.is_contiguous() && pos.numel() >= M &&
      (pos.scalar_type() == at::kLong || pos.scalar_type() == at::kInt));
  TORCH_CHECK(
      slots.is_contiguous() && slots.numel() >= M &&
      (slots.scalar_type() == at::kLong || slots.scalar_type() == at::kInt));
  const bool is_e4m3 = history.scalar_type() == at::kByte;
  const bool is_int8 = history.scalar_type() == at::kChar;
  const bool fp8 = is_e4m3 || is_int8;
  const bool hot_fp8 = hot_scales.has_value() && hot_scales->defined() &&
                       hot_scales->numel() > 0;
  TORCH_CHECK((fp8 || history.scalar_type() == at::kHalf) &&
              history.dim() == 5 && history.size(1) == 2 &&
              history.size(3) == 1 && history.size(4) == 256 &&
              history.is_contiguous() && scales.scalar_type() == at::kFloat &&
              scales.is_contiguous());
  TORCH_CHECK(!hot_fp8 || fp8);
  TORCH_CHECK(hot.is_cuda() &&
              hot.scalar_type() ==
                  (hot_fp8 ? history.scalar_type() : at::kHalf) &&
              hot.dim() == 3 && hot.size(1) == 2 && hot.size(2) == 256 &&
              hot.is_contiguous());
  TORCH_CHECK(tags.scalar_type() == at::kInt && tags.is_contiguous() &&
              page_slots.scalar_type() == at::kInt &&
              page_slots.is_contiguous() && epoch.scalar_type() == at::kInt &&
              epoch.is_contiguous() && epoch.numel() >= 1);
  auto st = at::cuda::getCurrentCUDAStream();
  const int blocks = static_cast<int>(history.size(0));
  const int page_size = static_cast<int>(history.size(2));
  const int hot_pages = static_cast<int>(tags.numel());
  const int64_t page_slots_len = page_slots.numel();
  float* hs_ptr = hot_fp8 ? hot_scales->data_ptr<float>() : nullptr;

#define LAUNCH_PREP_WRITE(CS_T, CS_P, POS_T, SLOT_T, IS_FP8, IS_HOT_FP8, \
                          K_INT8)                                        \
  host_prep::prep_write_kernel<CS_T, POS_T, SLOT_T, IS_FP8, IS_HOT_FP8,  \
                               K_INT8>                                   \
      <<<static_cast<int>(M), 32 * (HQ + 2), 0, st>>>(                   \
          reinterpret_cast<const half*>(qkv.data_ptr()), qkv.stride(0),  \
          pos.data_ptr<POS_T>(), CS_P, rot,                              \
          reinterpret_cast<const half*>(qw.data_ptr()),                  \
          reinterpret_cast<const half*>(kw.data_ptr()),                  \
          static_cast<float>(eps),                                       \
          reinterpret_cast<half*>(query_out.data_ptr()),                 \
          reinterpret_cast<half*>(key_out.data_ptr()),                   \
          slots.data_ptr<SLOT_T>(), history.data_ptr(),                  \
          scales.data_ptr<float>(), tags.data_ptr<int32_t>(),            \
          page_slots.data_ptr<int32_t>(), hot.data_ptr(), hs_ptr,        \
          epoch.data_ptr<int32_t>(), HQ, blocks, page_size, hot_pages,   \
          page_slots_len)

#define DISPATCH_QUANTS(CS_T, CS_P, POS_T, SLOT_T)                     \
  if (is_int8 && hot_fp8) {                                            \
    LAUNCH_PREP_WRITE(CS_T, CS_P, POS_T, SLOT_T, true, true, true);    \
  } else if (is_int8) {                                                \
    LAUNCH_PREP_WRITE(CS_T, CS_P, POS_T, SLOT_T, true, false, true);   \
  } else if (fp8 && hot_fp8) {                                         \
    LAUNCH_PREP_WRITE(CS_T, CS_P, POS_T, SLOT_T, true, true, false);   \
  } else if (fp8) {                                                    \
    LAUNCH_PREP_WRITE(CS_T, CS_P, POS_T, SLOT_T, true, false, false);  \
  } else {                                                             \
    LAUNCH_PREP_WRITE(CS_T, CS_P, POS_T, SLOT_T, false, false, false); \
  }

#define DISPATCH_SLOTS(CS_T, CS_P, POS_T)       \
  if (slots.scalar_type() == at::kLong) {       \
    DISPATCH_QUANTS(CS_T, CS_P, POS_T, int64_t) \
  } else {                                      \
    DISPATCH_QUANTS(CS_T, CS_P, POS_T, int32_t) \
  }

#define DISPATCH_POS(CS_T, CS_P)        \
  if (pos.scalar_type() == at::kLong) { \
    DISPATCH_SLOTS(CS_T, CS_P, int64_t) \
  } else {                              \
    DISPATCH_SLOTS(CS_T, CS_P, int32_t) \
  }

  if (cos_sin.scalar_type() == at::kFloat) {
    DISPATCH_POS(float, cos_sin.data_ptr<float>())
  } else {
    DISPATCH_POS(half, reinterpret_cast<const half*>(cos_sin.data_ptr()))
  }
#undef DISPATCH_POS
#undef DISPATCH_SLOTS
#undef DISPATCH_QUANTS
#undef LAUNCH_PREP_WRITE
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace hot_resolve {

template <typename PosT>
__global__ __launch_bounds__(256) void protect_hot_kernel(
    const int32_t* __restrict__ indices, const int32_t* __restrict__ table,
    const int32_t* __restrict__ requests, const PosT* __restrict__ positions,
    const int32_t* __restrict__ lengths, const int32_t* __restrict__ tags,
    const int32_t* __restrict__ page_slots, int32_t* __restrict__ stamps,
    const int32_t* __restrict__ epoch, int64_t* __restrict__ virtual_positions,
    int32_t* __restrict__ virtual_lengths, int32_t* __restrict__ resolved,
    int64_t* __restrict__ stats, int32_t* __restrict__ miss_queue, int width,
    int num_tiles, int table_width, int64_t table_stride, int64_t index_stride,
    int64_t resolved_stride, int num_requests, int num_blocks, int page_size,
    int hot_pages) {
  const int row = blockIdx.y;
  const int col = blockIdx.x * 256 + threadIdx.x;
  const int32_t req = requests[row];
  const int64_t pos = static_cast<int64_t>(positions[row]);
  const bool valid_req = (req >= 0 && req < num_requests);
  const int64_t len = valid_req ? static_cast<int64_t>(lengths[req]) : 0;

  if (blockIdx.x == 0 && threadIdx.x == 0) {
    const int64_t visible = max(min(pos + 1, len), static_cast<int64_t>(0));
    const int64_t selected_count = min(visible, static_cast<int64_t>(width));
    virtual_positions[row] = selected_count - 1;
    virtual_lengths[row] = static_cast<int32_t>(selected_count);
  }

  int32_t out_val = -2;
  if (col < width) {
    const int32_t logical =
        indices[static_cast<int64_t>(row) * index_stride + col];
    bool valid = valid_req && logical >= 0 &&
                 static_cast<int64_t>(logical) <= pos &&
                 static_cast<int64_t>(logical) < len &&
                 (logical / page_size) < table_width;
    int32_t blk = -1;
    if (valid) {
      blk = table[static_cast<int64_t>(req) * table_stride +
                  (logical / page_size)];
      valid = (blk >= 0 && blk < num_blocks);
    }
    if (valid) {
      const int32_t token = blk * page_size + (logical % page_size);
      const int32_t page = token >> 2;
      const int32_t reg = page_slots[page];
      if (reg >= 0 && reg < hot_pages && tags[reg] == page) {
        stamps[reg] = *epoch;
        out_val = (reg << 2) | (token & 3);
      } else {
        out_val = -1;
      }
    }
    resolved[static_cast<int64_t>(row) * resolved_stride + col] = out_val;
  }

  const uint32_t miss32 =
      __ballot_sync(0xffffffffu, col < width && out_val == -1);
  const uint32_t hit32 =
      __ballot_sync(0xffffffffu, col < width && out_val >= 0);
  const int half_shift = threadIdx.x & 16;
  const uint32_t miss16 = (miss32 >> half_shift) & 0xffffu;
  const uint32_t hit16 = (hit32 >> half_shift) & 0xffffu;
  const int tile = blockIdx.x * 16 + (threadIdx.x >> 4);
  if (tile < num_tiles && (threadIdx.x & 15) == 0) {
    if (miss16 == 0u) {
      if (hit16 != 0u) {
        const int64_t counter =
            (static_cast<int64_t>(row) * num_tiles + tile) * 3;
        stats[counter] += __popc(hit16);
      }
    } else {
      const int idx = atomicAdd(&miss_queue[0], 1);
      miss_queue[2 + idx] = (row << 16) | tile;
    }
  }
}

template <typename PosT, bool FP8, bool HOT_FP8, bool IS_INT8 = false>
__global__ __launch_bounds__(128) void install_hot_misses_kernel(
    const void* __restrict__ history_raw, const float* __restrict__ scales,
    void* __restrict__ hot_raw, float* __restrict__ hot_scales,
    int32_t* __restrict__ tags, int32_t* __restrict__ stamps,
    const int32_t* __restrict__ epoch, int32_t* __restrict__ hands,
    int32_t* __restrict__ page_slots, int64_t* __restrict__ stats,
    int32_t* __restrict__ miss_queue, const int32_t* __restrict__ indices,
    const int32_t* __restrict__ table, const int32_t* __restrict__ requests,
    const PosT* __restrict__ positions, const int32_t* __restrict__ lengths,
    int32_t* __restrict__ resolved, int width, int num_tiles, int table_width,
    int64_t table_stride, int64_t index_stride, int64_t resolved_stride,
    int num_requests, int num_blocks, int page_size, int hot_pages,
    int num_hands) {
  const int total_misses =
      *reinterpret_cast<const volatile int32_t*>(&miss_queue[0]);
  if (blockIdx.x >= total_misses) return;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int32_t epoch_val = *epoch;

  for (int item = blockIdx.x; item < total_misses; item += gridDim.x) {
    const int32_t packed = miss_queue[2 + item];
    const int row = packed >> 16;
    const int tile = packed & 0xffff;
    const int col_base = tile * 16 + warp * 4;
    const int col = col_base + lane;

    const int32_t req = requests[row];
    const int64_t pos = static_cast<int64_t>(positions[row]);
    const bool valid_req = (req >= 0 && req < num_requests);
    const int64_t len = valid_req ? static_cast<int64_t>(lengths[req]) : 0;

    int32_t init_res = -2;
    bool valid = false;
    int32_t page = 0;
    int32_t off4 = 0;
    if (lane < 4 && col < width) {
      init_res = resolved[static_cast<int64_t>(row) * resolved_stride + col];
      const int32_t logical =
          indices[static_cast<int64_t>(row) * index_stride + col];
      valid = valid_req && logical >= 0 &&
              static_cast<int64_t>(logical) <= pos &&
              static_cast<int64_t>(logical) < len &&
              (logical / page_size) < table_width;
      if (valid) {
        const int32_t blk = table[static_cast<int64_t>(req) * table_stride +
                                  (logical / page_size)];
        if (blk >= 0 && blk < num_blocks) {
          const int32_t tok = blk * page_size + (logical % page_size);
          page = tok >> 2;
          off4 = tok & 3;
        } else {
          valid = false;
        }
      }
    }

    const uint32_t group_miss_mask =
        __ballot_sync(0xffffffffu, lane < 4 && init_res == -1);
    int32_t grp_hits = 0, grp_misses = 0, grp_contended = 0;

    if (group_miss_mask == 0u) {
      grp_hits = __popc(__ballot_sync(0xffffffffu, lane < 4 && init_res >= 0));
    } else {
      const int32_t first = __shfl_sync(0xffffffffu, page, 0);
      const int32_t v0 = __shfl_sync(0xffffffffu, valid ? 1 : 0, 0);
      const bool lane_ok = !valid || (page == first && off4 == lane);
      const bool aligned =
          (v0 != 0) &&
          (__ballot_sync(0xffffffffu, lane >= 4 || lane_ok) == 0xffffffffu);

      if (!aligned) {
        grp_hits =
            __popc(__ballot_sync(0xffffffffu, lane < 4 && init_res >= 0));
        grp_misses =
            __popc(__ballot_sync(0xffffffffu, lane < 4 && init_res == -1));
      } else {
        int32_t slot = -1;
        int hit_flag = 0, claim_flag = 0;
        if (lane == 0) {
          const int32_t reg = atomicAdd(&page_slots[first], 0);
          if (reg >= 0 && reg < hot_pages) {
            const int32_t t =
                *reinterpret_cast<const volatile int32_t*>(&tags[reg]);
            if (t == first && atomicCAS(&page_slots[first], reg, reg) == reg) {
              stamps[reg] = epoch_val;
              if (*reinterpret_cast<const volatile int32_t*>(&tags[reg]) ==
                      first &&
                  *reinterpret_cast<const volatile int32_t*>(
                      &page_slots[first]) == reg) {
                slot = reg;
                hit_flag = 1;
              }
            }
          }
          if (!hit_flag) {
            claim_flag = (atomicCAS(&page_slots[first], -1, -2) == -1) ? 1 : 0;
          }
        }
        const bool hit = __shfl_sync(0xffffffffu, hit_flag, 0) != 0;
        const bool claim = __shfl_sync(0xffffffffu, claim_flag, 0) != 0;
        slot = __shfl_sync(0xffffffffu, slot, 0);

        bool install = false;
        int32_t old_tag = -1;
        if (claim) {
          const uint32_t base_hand = static_cast<uint32_t>(
              ((static_cast<uint32_t>(first) * 2654435761u) >> 16) %
              static_cast<uint32_t>(num_hands));
          const uint32_t span = static_cast<uint32_t>(hot_pages / num_hands);
          const int probes_per_hand =
              max(1, min(8, static_cast<int>((span + 15u) >> 4)));
          const int hand_tries = min(num_hands, 8);
          for (int h = 0; h < hand_tries && !install; ++h) {
            const uint32_t lane_hand = (base_hand + static_cast<uint32_t>(h)) %
                                       static_cast<uint32_t>(num_hands);
            const uint32_t base = lane_hand * span;
            for (int probe_iter = 0; probe_iter < probes_per_hand && !install;
                 ++probe_iter) {
              uint32_t hand = 0;
              if (lane == 0) {
                hand = atomicAdd(reinterpret_cast<uint32_t*>(&hands[lane_hand]),
                                 16u);
              }
              hand = __shfl_sync(0xffffffffu, hand, 0);
              int32_t age = -1;
              if (lane < 16) {
                const uint32_t cand =
                    base + ((hand + static_cast<uint32_t>(lane)) % span);
                const int32_t st =
                    *reinterpret_cast<const volatile int32_t*>(&stamps[cand]);
                age = (st != epoch_val) ? (epoch_val - st) : -1;
              }
              int32_t best_age = age;
#pragma unroll
              for (int off = 8; off >= 1; off >>= 1) {
                const int32_t other =
                    __shfl_xor_sync(0xffffffffu, best_age, off);
                if (other > best_age) best_age = other;
              }
              best_age = __shfl_sync(0xffffffffu, best_age, 0);
              if (best_age >= 0) {
                const uint32_t rot = (static_cast<uint32_t>(first) * 5u) & 15u;
                const uint32_t best_mask =
                    __ballot_sync(0xffffffffu, lane < 16 && age == best_age);
                const uint32_t other_mask =
                    __ballot_sync(0xffffffffu, lane < 16 && age >= 0) &
                    ~best_mask;
                for (int pass = 0; pass < 2 && !install; ++pass) {
                  const uint32_t raw_mask = pass == 0 ? best_mask : other_mask;
                  uint32_t rem =
                      ((raw_mask >> rot) | (raw_mask << (16u - rot))) & 0xffffu;
                  while (rem != 0u && !install) {
                    const uint32_t bit = static_cast<uint32_t>(__ffs(rem) - 1);
                    rem &= (rem - 1u);
                    const uint32_t chosen = (bit + rot) & 15u;
                    const int32_t chosen_slot =
                        static_cast<int32_t>(base + ((hand + chosen) % span));
                    int won = 0;
                    if (lane == 0) {
                      const int32_t obs =
                          *reinterpret_cast<const volatile int32_t*>(
                              &stamps[chosen_slot]);
                      if (obs != epoch_val &&
                          atomicCAS(&stamps[chosen_slot], obs, epoch_val) ==
                              obs) {
                        won = 1;
                        slot = chosen_slot;
                        old_tag = *reinterpret_cast<const volatile int32_t*>(
                            &tags[chosen_slot]);
                        if (old_tag >= 0) {
                          atomicCAS(&page_slots[old_tag], chosen_slot, -1);
                        }
                      }
                    }
                    if (__shfl_sync(0xffffffffu, won, 0)) {
                      slot = __shfl_sync(0xffffffffu, slot, 0);
                      old_tag = __shfl_sync(0xffffffffu, old_tag, 0);
                      install = true;
                    }
                  }
                }
              }
            }
          }
        }

        if (install) {
          const int32_t phys_blk = (first * 4) / page_size;
          const int32_t phys_off = (first * 4) % page_size;
          if constexpr (HOT_FP8) {
            const auto* src_bytes =
                static_cast<const unsigned char*>(history_raw);
            auto* dst_bytes = static_cast<unsigned char*>(hot_raw);
            if (((reinterpret_cast<uintptr_t>(src_bytes) |
                  reinterpret_cast<uintptr_t>(dst_bytes)) &
                 15u) == 0u) {
              const int tok_sub = lane >> 4;
              const int sub16 = lane & 15;
#pragma unroll
              for (int tp = 0; tp < 2; ++tp) {
                const int tok_idx = tp * 2 + tok_sub;
#pragma unroll
                for (int kv = 0; kv < 2; ++kv) {
                  const unsigned char* s_ptr =
                      src_bytes +
                      ((static_cast<int64_t>(phys_blk) * 2 + kv) * page_size +
                       phys_off + tok_idx) *
                          256;
                  unsigned char* d_ptr =
                      dst_bytes +
                      (static_cast<int64_t>(slot * 4 + tok_idx) * 2 + kv) * 256;
                  reinterpret_cast<uint4*>(d_ptr)[sub16] =
                      reinterpret_cast<const uint4*>(s_ptr)[sub16];
                }
              }
            } else {
              const int tok_idx = lane >> 3;
              const int sub8 = lane & 7;
#pragma unroll
              for (int kv = 0; kv < 2; ++kv) {
                const unsigned char* s_ptr =
                    src_bytes +
                    ((static_cast<int64_t>(phys_blk) * 2 + kv) * page_size +
                     phys_off + tok_idx) *
                        256;
                unsigned char* d_ptr =
                    dst_bytes +
                    (static_cast<int64_t>(slot * 4 + tok_idx) * 2 + kv) * 256;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                  reinterpret_cast<uint2*>(d_ptr)[sub8 + j * 8] =
                      reinterpret_cast<const uint2*>(s_ptr)[sub8 + j * 8];
                }
              }
            }
            if (lane < 8) {
              hot_scales[slot * 8 + lane] = scales[first * 8 + lane];
            }
          } else if constexpr (FP8) {
            const auto* src_bytes =
                static_cast<const unsigned char*>(history_raw);
            auto* dst_half = static_cast<half*>(hot_raw);
#pragma unroll
            for (int tok_idx = 0; tok_idx < 4; ++tok_idx) {
#pragma unroll
              for (int kv = 0; kv < 2; ++kv) {
                const unsigned char* s_ptr =
                    src_bytes +
                    ((static_cast<int64_t>(phys_blk) * 2 + kv) * page_size +
                     phys_off + tok_idx) *
                        256;
                half* d_ptr =
                    dst_half +
                    (static_cast<int64_t>(slot * 4 + tok_idx) * 2 + kv) * 256;
                const uint2 packed_codes =
                    reinterpret_cast<const uint2*>(s_ptr)[lane];
                const float sc = scales[(first * 4 + tok_idx) * 2 + kv];
                reinterpret_cast<uint4*>(d_ptr)[lane] =
                    IS_INT8 ? device_qsa::decode8_int8_scaled(packed_codes, sc)
                            : device_qsa::decode8_bits(packed_codes, sc);
              }
            }
          } else {
            const auto* src_half = static_cast<const half*>(history_raw);
            auto* dst_half = static_cast<half*>(hot_raw);
#pragma unroll
            for (int tok_idx = 0; tok_idx < 4; ++tok_idx) {
#pragma unroll
              for (int kv = 0; kv < 2; ++kv) {
                const half* s_ptr =
                    src_half +
                    ((static_cast<int64_t>(phys_blk) * 2 + kv) * page_size +
                     phys_off + tok_idx) *
                        256;
                half* d_ptr =
                    dst_half +
                    (static_cast<int64_t>(slot * 4 + tok_idx) * 2 + kv) * 256;
                reinterpret_cast<uint4*>(d_ptr)[lane] =
                    reinterpret_cast<const uint4*>(s_ptr)[lane];
              }
            }
          }
        }

        __syncwarp();
        if (lane == 0) {
          if (install) {
            __threadfence();
            atomicCAS(&tags[slot], old_tag, first);
            __threadfence();
            atomicCAS(&page_slots[first], -2, slot);
          } else if (claim) {
            atomicCAS(&page_slots[first], -2, -1);
          }
        }
        __syncwarp();

        if (lane < 4 && col < width) {
          resolved[static_cast<int64_t>(row) * resolved_stride + col] =
              valid ? ((hit || install) ? ((slot << 2) | lane) : -1) : -2;
        }
        const int valid_cnt = __popc(
            __ballot_sync(0xffffffffu, lane < 4 && col < width && valid));
        grp_hits = hit ? valid_cnt : 0;
        grp_misses = hit ? 0 : valid_cnt;
        grp_contended = (!hit && !install) ? 1 : 0;
      }
    }

    if (lane == 0) {
      const int64_t base_counter =
          (static_cast<int64_t>(row) * num_tiles + tile) * 3;
      if (grp_hits != 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&stats[base_counter]),
                  static_cast<unsigned long long>(grp_hits));
      }
      if (grp_misses != 0) {
        atomicAdd(
            reinterpret_cast<unsigned long long*>(&stats[base_counter + 1]),
            static_cast<unsigned long long>(grp_misses));
      }
      if (grp_contended != 0) {
        atomicAdd(
            reinterpret_cast<unsigned long long*>(&stats[base_counter + 2]),
            static_cast<unsigned long long>(grp_contended));
      }
    }
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    const int active_blocks = min(total_misses, static_cast<int>(gridDim.x));
    const int done = atomicAdd(&miss_queue[1], 1) + 1;
    if (done == active_blocks) {
      miss_queue[1] = 0;
      __threadfence();
      *reinterpret_cast<volatile int32_t*>(&miss_queue[0]) = 0;
    }
  }
}

template <bool FP8, bool HOT_FP8, bool IS_INT8 = false>
__global__ __launch_bounds__(128) void warm_hot_staged_kernel(
    const void* __restrict__ staged_raw,
    const float* __restrict__ staged_scales, void* __restrict__ hot_raw,
    float* __restrict__ hot_scales, int32_t* __restrict__ tags,
    int32_t* __restrict__ stamps, const int32_t* __restrict__ epoch,
    int32_t* __restrict__ hands, int32_t* __restrict__ page_slots,
    const int32_t* __restrict__ table, const int32_t* __restrict__ staged_table,
    const int32_t* __restrict__ lengths, int num_requests, int table_width,
    int64_t table_stride, int64_t staged_stride, int num_blocks,
    int staged_blocks, int page_size, int hot_pages, int num_hands,
    int per_req_budget) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int global_warp = blockIdx.x * 4 + warp;
  const int total_warps = gridDim.x * 4;
  const int total_items = num_requests * per_req_budget;
  const int32_t epoch_val = *epoch;
  constexpr int kSinkPages = 64;

  for (int item = global_warp; item < total_items; item += total_warps) {
    const int req = item / per_req_budget;
    const int idx_in_budget = item % per_req_budget;
    const int full_p4 = lengths[req] / 4;
    if (idx_in_budget >= full_p4) continue;

    int lp4 = idx_in_budget;
    if (full_p4 > per_req_budget && idx_in_budget >= kSinkPages) {
      lp4 = (full_p4 - (per_req_budget - kSinkPages)) +
            (idx_in_budget - kSinkPages);
    }
    const int logical0 = lp4 * 4;
    const int blk_col = logical0 / page_size;
    const int off_in_page = logical0 % page_size;
    if (blk_col >= table_width) continue;

    const int32_t phys_blk =
        table[static_cast<int64_t>(req) * table_stride + blk_col];
    const int32_t stg_blk =
        staged_table[static_cast<int64_t>(req) * staged_stride + blk_col];
    if (phys_blk < 0 || phys_blk >= num_blocks || stg_blk < 0 ||
        stg_blk >= staged_blocks) {
      continue;
    }

    const int32_t first = (phys_blk * page_size + off_in_page) >> 2;
    int32_t slot = -1;
    int hit_flag = 0, claim_flag = 0;
    if (lane == 0) {
      const int32_t reg = atomicAdd(&page_slots[first], 0);
      if (reg >= 0 && reg < hot_pages &&
          *reinterpret_cast<const volatile int32_t*>(&tags[reg]) == first) {
        stamps[reg] = epoch_val;
        hit_flag = 1;
      } else if (reg == -1) {
        claim_flag = (atomicCAS(&page_slots[first], -1, -2) == -1) ? 1 : 0;
      }
    }
    if (__shfl_sync(0xffffffffu, hit_flag, 0) != 0) continue;
    const bool claim = __shfl_sync(0xffffffffu, claim_flag, 0) != 0;
    if (!claim) continue;

    bool install = false;
    int32_t old_tag = -1;
    const uint32_t base_hand = static_cast<uint32_t>(
        ((static_cast<uint32_t>(first) * 2654435761u) >> 16) %
        static_cast<uint32_t>(num_hands));
    const uint32_t span = static_cast<uint32_t>(hot_pages / num_hands);
    const int probes_per_hand =
        max(1, min(8, static_cast<int>((span + 15u) >> 4)));
    const int hand_tries = min(num_hands, 8);
    for (int h = 0; h < hand_tries && !install; ++h) {
      const uint32_t lane_hand = (base_hand + static_cast<uint32_t>(h)) %
                                 static_cast<uint32_t>(num_hands);
      const uint32_t base = lane_hand * span;
      for (int probe_iter = 0; probe_iter < probes_per_hand && !install;
           ++probe_iter) {
        uint32_t hand = 0;
        if (lane == 0) {
          hand = atomicAdd(reinterpret_cast<uint32_t*>(&hands[lane_hand]), 16u);
        }
        hand = __shfl_sync(0xffffffffu, hand, 0);
        int32_t age = -1;
        if (lane < 16) {
          const uint32_t cand =
              base + ((hand + static_cast<uint32_t>(lane)) % span);
          const int32_t st =
              *reinterpret_cast<const volatile int32_t*>(&stamps[cand]);
          age = (st != epoch_val) ? (epoch_val - st) : -1;
        }
        int32_t best_age = age;
#pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
          const int32_t other = __shfl_xor_sync(0xffffffffu, best_age, off);
          if (other > best_age) best_age = other;
        }
        best_age = __shfl_sync(0xffffffffu, best_age, 0);
        if (best_age >= 0) {
          const uint32_t rot = (static_cast<uint32_t>(first) * 5u) & 15u;
          const uint32_t best_mask =
              __ballot_sync(0xffffffffu, lane < 16 && age == best_age);
          const uint32_t other_mask =
              __ballot_sync(0xffffffffu, lane < 16 && age >= 0) & ~best_mask;
          for (int pass = 0; pass < 2 && !install; ++pass) {
            const uint32_t raw_mask = pass == 0 ? best_mask : other_mask;
            uint32_t rem =
                ((raw_mask >> rot) | (raw_mask << (16u - rot))) & 0xffffu;
            while (rem != 0u && !install) {
              const uint32_t bit = static_cast<uint32_t>(__ffs(rem) - 1);
              rem &= (rem - 1u);
              const uint32_t chosen = (bit + rot) & 15u;
              const int32_t chosen_slot =
                  static_cast<int32_t>(base + ((hand + chosen) % span));
              int won = 0;
              if (lane == 0) {
                const int32_t obs = *reinterpret_cast<const volatile int32_t*>(
                    &stamps[chosen_slot]);
                if (obs != epoch_val &&
                    atomicCAS(&stamps[chosen_slot], obs, epoch_val) == obs) {
                  won = 1;
                  slot = chosen_slot;
                  old_tag = *reinterpret_cast<const volatile int32_t*>(
                      &tags[chosen_slot]);
                  if (old_tag >= 0) {
                    atomicCAS(&page_slots[old_tag], chosen_slot, -1);
                  }
                }
              }
              if (__shfl_sync(0xffffffffu, won, 0)) {
                slot = __shfl_sync(0xffffffffu, slot, 0);
                old_tag = __shfl_sync(0xffffffffu, old_tag, 0);
                install = true;
              }
            }
          }
        }
      }
    }

    if (install) {
      const int32_t stg_first = (stg_blk * page_size + off_in_page) >> 2;
      if constexpr (HOT_FP8) {
        const auto* src_bytes = static_cast<const unsigned char*>(staged_raw);
        auto* dst_bytes = static_cast<unsigned char*>(hot_raw);
        const int tok_idx = lane >> 3;
        const int sub8 = lane & 7;
#pragma unroll
        for (int kv = 0; kv < 2; ++kv) {
          const unsigned char* s_ptr =
              src_bytes +
              ((static_cast<int64_t>(stg_blk) * 2 + kv) * page_size +
               off_in_page + tok_idx) *
                  256;
          unsigned char* d_ptr =
              dst_bytes +
              (static_cast<int64_t>(slot * 4 + tok_idx) * 2 + kv) * 256;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            reinterpret_cast<uint2*>(d_ptr)[sub8 + j * 8] =
                reinterpret_cast<const uint2*>(s_ptr)[sub8 + j * 8];
          }
        }
        if (lane < 8) {
          hot_scales[slot * 8 + lane] = staged_scales[stg_first * 8 + lane];
        }
      } else if constexpr (FP8) {
        const auto* src_bytes = static_cast<const unsigned char*>(staged_raw);
        auto* dst_half = static_cast<half*>(hot_raw);
#pragma unroll
        for (int tok_idx = 0; tok_idx < 4; ++tok_idx) {
#pragma unroll
          for (int kv = 0; kv < 2; ++kv) {
            const unsigned char* s_ptr =
                src_bytes +
                ((static_cast<int64_t>(stg_blk) * 2 + kv) * page_size +
                 off_in_page + tok_idx) *
                    256;
            half* d_ptr =
                dst_half +
                (static_cast<int64_t>(slot * 4 + tok_idx) * 2 + kv) * 256;
            const uint2 packed_codes =
                reinterpret_cast<const uint2*>(s_ptr)[lane];
            const float sc = staged_scales[(stg_first * 4 + tok_idx) * 2 + kv];
            reinterpret_cast<uint4*>(d_ptr)[lane] =
                IS_INT8 ? device_qsa::decode8_int8_scaled(packed_codes, sc)
                        : device_qsa::decode8_bits(packed_codes, sc);
          }
        }
      } else {
        const auto* src_half = static_cast<const half*>(staged_raw);
        auto* dst_half = static_cast<half*>(hot_raw);
#pragma unroll
        for (int tok_idx = 0; tok_idx < 4; ++tok_idx) {
#pragma unroll
          for (int kv = 0; kv < 2; ++kv) {
            const half* s_ptr =
                src_half +
                ((static_cast<int64_t>(stg_blk) * 2 + kv) * page_size +
                 off_in_page + tok_idx) *
                    256;
            half* d_ptr =
                dst_half +
                (static_cast<int64_t>(slot * 4 + tok_idx) * 2 + kv) * 256;
            reinterpret_cast<uint4*>(d_ptr)[lane] =
                reinterpret_cast<const uint4*>(s_ptr)[lane];
          }
        }
      }
    }

    __syncwarp();
    if (lane == 0) {
      if (install) {
        __threadfence();
        atomicCAS(&tags[slot], old_tag, first);
        __threadfence();
        atomicCAS(&page_slots[first], -2, slot);
      } else {
        atomicCAS(&page_slots[first], -2, -1);
      }
    }
    __syncwarp();
  }
}

}  // namespace hot_resolve

void resolve_hot_out(torch::Tensor history, torch::Tensor scales,
                     torch::Tensor hot, std::optional<torch::Tensor> hot_scales,
                     torch::Tensor tags, torch::Tensor stamps,
                     torch::Tensor epoch, torch::Tensor hands,
                     torch::Tensor page_slots, torch::Tensor stats,
                     torch::Tensor miss_queue, torch::Tensor indices,
                     torch::Tensor table, torch::Tensor requests,
                     torch::Tensor positions, torch::Tensor lengths,
                     torch::Tensor virtual_positions,
                     torch::Tensor virtual_lengths, torch::Tensor resolved) {
  const int rows = indices.size(0);
  const int width = indices.size(1);
  if (rows == 0) return;
  const c10::cuda::CUDAGuard guard(indices.device());
  const bool is_e4m3 = history.scalar_type() == at::kByte;
  const bool is_int8 = history.scalar_type() == at::kChar;
  const bool fp8 = is_e4m3 || is_int8;
  const bool hot_fp8 = hot_scales.has_value() && hot_scales->numel() > 0;
  TORCH_CHECK((fp8 || history.scalar_type() == at::kHalf) &&
              history.dim() == 5 && history.size(1) == 2 &&
              history.size(2) % 4 == 0 && history.size(3) == 1 &&
              history.size(4) == 256 && history.is_contiguous());
  TORCH_CHECK(
      !hot_fp8 || fp8,
      "Encoded hot storage requires E4M3 or INT8 authoritative history");
  const int num_blocks = history.size(0);
  const int page_size = history.size(2);
  const int hot_pages = hot.size(0) / 4;
  const int num_hands = hands.numel();
  const int num_tiles = (width + 15) / 16;
  const int table_width = table.size(1);
  const int num_requests = table.size(0);
  TORCH_CHECK(miss_queue.numel() >= rows * num_tiles + 2 &&
              stats.numel() >= rows * num_tiles * 3);
  const auto stream = at::cuda::getCurrentCUDAStream();
  const dim3 protect_grid(std::max(1, (width + 255) / 256), rows);
  const dim3 install_grid(std::min(rows * std::max(1, num_tiles), 160));
  float* hs_ptr = hot_fp8 ? hot_scales->data_ptr<float>() : nullptr;

  auto launch = [&](auto pos_tag) {
    using PosT = decltype(pos_tag);
    hot_resolve::protect_hot_kernel<PosT><<<protect_grid, 256, 0, stream>>>(
        indices.data_ptr<int32_t>(), table.data_ptr<int32_t>(),
        requests.data_ptr<int32_t>(), positions.data_ptr<PosT>(),
        lengths.data_ptr<int32_t>(), tags.data_ptr<int32_t>(),
        page_slots.data_ptr<int32_t>(), stamps.data_ptr<int32_t>(),
        epoch.data_ptr<int32_t>(), virtual_positions.data_ptr<int64_t>(),
        virtual_lengths.data_ptr<int32_t>(), resolved.data_ptr<int32_t>(),
        stats.data_ptr<int64_t>(), miss_queue.data_ptr<int32_t>(), width,
        num_tiles, table_width, table.stride(0), indices.stride(0),
        resolved.stride(0), num_requests, num_blocks, page_size, hot_pages);
    if (hot_fp8) {
      hot_resolve::install_hot_misses_kernel<PosT, true, true>
          <<<install_grid, 128, 0, stream>>>(
              history.data_ptr(), scales.data_ptr<float>(), hot.data_ptr(),
              hs_ptr, tags.data_ptr<int32_t>(), stamps.data_ptr<int32_t>(),
              epoch.data_ptr<int32_t>(), hands.data_ptr<int32_t>(),
              page_slots.data_ptr<int32_t>(), stats.data_ptr<int64_t>(),
              miss_queue.data_ptr<int32_t>(), indices.data_ptr<int32_t>(),
              table.data_ptr<int32_t>(), requests.data_ptr<int32_t>(),
              positions.data_ptr<PosT>(), lengths.data_ptr<int32_t>(),
              resolved.data_ptr<int32_t>(), width, num_tiles, table_width,
              table.stride(0), indices.stride(0), resolved.stride(0),
              num_requests, num_blocks, page_size, hot_pages, num_hands);
    } else if (is_int8) {
      hot_resolve::install_hot_misses_kernel<PosT, true, false, true>
          <<<install_grid, 128, 0, stream>>>(
              history.data_ptr(), scales.data_ptr<float>(), hot.data_ptr(),
              nullptr, tags.data_ptr<int32_t>(), stamps.data_ptr<int32_t>(),
              epoch.data_ptr<int32_t>(), hands.data_ptr<int32_t>(),
              page_slots.data_ptr<int32_t>(), stats.data_ptr<int64_t>(),
              miss_queue.data_ptr<int32_t>(), indices.data_ptr<int32_t>(),
              table.data_ptr<int32_t>(), requests.data_ptr<int32_t>(),
              positions.data_ptr<PosT>(), lengths.data_ptr<int32_t>(),
              resolved.data_ptr<int32_t>(), width, num_tiles, table_width,
              table.stride(0), indices.stride(0), resolved.stride(0),
              num_requests, num_blocks, page_size, hot_pages, num_hands);
    } else if (fp8) {
      hot_resolve::install_hot_misses_kernel<PosT, true, false>
          <<<install_grid, 128, 0, stream>>>(
              history.data_ptr(), scales.data_ptr<float>(), hot.data_ptr(),
              nullptr, tags.data_ptr<int32_t>(), stamps.data_ptr<int32_t>(),
              epoch.data_ptr<int32_t>(), hands.data_ptr<int32_t>(),
              page_slots.data_ptr<int32_t>(), stats.data_ptr<int64_t>(),
              miss_queue.data_ptr<int32_t>(), indices.data_ptr<int32_t>(),
              table.data_ptr<int32_t>(), requests.data_ptr<int32_t>(),
              positions.data_ptr<PosT>(), lengths.data_ptr<int32_t>(),
              resolved.data_ptr<int32_t>(), width, num_tiles, table_width,
              table.stride(0), indices.stride(0), resolved.stride(0),
              num_requests, num_blocks, page_size, hot_pages, num_hands);
    } else {
      hot_resolve::install_hot_misses_kernel<PosT, false, false>
          <<<install_grid, 128, 0, stream>>>(
              history.data_ptr(), scales.data_ptr<float>(), hot.data_ptr(),
              nullptr, tags.data_ptr<int32_t>(), stamps.data_ptr<int32_t>(),
              epoch.data_ptr<int32_t>(), hands.data_ptr<int32_t>(),
              page_slots.data_ptr<int32_t>(), stats.data_ptr<int64_t>(),
              miss_queue.data_ptr<int32_t>(), indices.data_ptr<int32_t>(),
              table.data_ptr<int32_t>(), requests.data_ptr<int32_t>(),
              positions.data_ptr<PosT>(), lengths.data_ptr<int32_t>(),
              resolved.data_ptr<int32_t>(), width, num_tiles, table_width,
              table.stride(0), indices.stride(0), resolved.stride(0),
              num_requests, num_blocks, page_size, hot_pages, num_hands);
    }
  };
  if (positions.scalar_type() == at::kLong) {
    launch(int64_t{});
  } else {
    TORCH_CHECK(positions.scalar_type() == at::kInt);
    launch(int32_t{});
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void warm_hot_staged_out(torch::Tensor staged_history,
                         torch::Tensor staged_scales, torch::Tensor hot,
                         std::optional<torch::Tensor> hot_scales,
                         torch::Tensor tags, torch::Tensor stamps,
                         torch::Tensor epoch, torch::Tensor hands,
                         torch::Tensor page_slots, torch::Tensor table,
                         torch::Tensor staged_table, torch::Tensor lengths,
                         int64_t num_blocks) {
  const int num_requests = table.size(0);
  const int staged_blocks = staged_history.size(0);
  if (num_requests <= 0 || staged_blocks <= 0) return;
  const c10::cuda::CUDAGuard guard(hot.device());
  const bool is_e4m3 = staged_history.scalar_type() == at::kByte;
  const bool is_int8 = staged_history.scalar_type() == at::kChar;
  const bool fp8 = is_e4m3 || is_int8;
  const bool hot_fp8 = hot_scales.has_value() && hot_scales->numel() > 0;
  const int page_size = staged_history.size(2);
  const int hot_pages = hot.size(0) / 4;
  if (hot_pages <= 0) return;
  const int per_req_budget =
      std::min(staged_blocks * (page_size / 4),
               std::max(16, hot_pages / std::max(1, num_requests)));
  const int total_items = num_requests * per_req_budget;
  if (total_items <= 0) return;
  const dim3 grid(std::min((total_items + 3) / 4, 160));
  const auto stream = at::cuda::getCurrentCUDAStream();
  float* hs_ptr = hot_fp8 ? hot_scales->data_ptr<float>() : nullptr;
  if (hot_fp8) {
    hot_resolve::warm_hot_staged_kernel<true, true><<<grid, 128, 0, stream>>>(
        staged_history.data_ptr(), staged_scales.data_ptr<float>(),
        hot.data_ptr(), hs_ptr, tags.data_ptr<int32_t>(),
        stamps.data_ptr<int32_t>(), epoch.data_ptr<int32_t>(),
        hands.data_ptr<int32_t>(), page_slots.data_ptr<int32_t>(),
        table.data_ptr<int32_t>(), staged_table.data_ptr<int32_t>(),
        lengths.data_ptr<int32_t>(), num_requests, table.size(1),
        table.stride(0), staged_table.stride(0), static_cast<int>(num_blocks),
        staged_blocks, page_size, hot_pages, hands.numel(), per_req_budget);
  } else if (is_int8) {
    hot_resolve::warm_hot_staged_kernel<true, false, true>
        <<<grid, 128, 0, stream>>>(
            staged_history.data_ptr(), staged_scales.data_ptr<float>(),
            hot.data_ptr(), nullptr, tags.data_ptr<int32_t>(),
            stamps.data_ptr<int32_t>(), epoch.data_ptr<int32_t>(),
            hands.data_ptr<int32_t>(), page_slots.data_ptr<int32_t>(),
            table.data_ptr<int32_t>(), staged_table.data_ptr<int32_t>(),
            lengths.data_ptr<int32_t>(), num_requests, table.size(1),
            table.stride(0), staged_table.stride(0),
            static_cast<int>(num_blocks), staged_blocks, page_size, hot_pages,
            hands.numel(), per_req_budget);
  } else if (fp8) {
    hot_resolve::warm_hot_staged_kernel<true, false><<<grid, 128, 0, stream>>>(
        staged_history.data_ptr(), staged_scales.data_ptr<float>(),
        hot.data_ptr(), nullptr, tags.data_ptr<int32_t>(),
        stamps.data_ptr<int32_t>(), epoch.data_ptr<int32_t>(),
        hands.data_ptr<int32_t>(), page_slots.data_ptr<int32_t>(),
        table.data_ptr<int32_t>(), staged_table.data_ptr<int32_t>(),
        lengths.data_ptr<int32_t>(), num_requests, table.size(1),
        table.stride(0), staged_table.stride(0), static_cast<int>(num_blocks),
        staged_blocks, page_size, hot_pages, hands.numel(), per_req_budget);
  } else {
    hot_resolve::warm_hot_staged_kernel<false, false><<<grid, 128, 0, stream>>>(
        staged_history.data_ptr(), staged_scales.data_ptr<float>(),
        hot.data_ptr(), nullptr, tags.data_ptr<int32_t>(),
        stamps.data_ptr<int32_t>(), epoch.data_ptr<int32_t>(),
        hands.data_ptr<int32_t>(), page_slots.data_ptr<int32_t>(),
        table.data_ptr<int32_t>(), staged_table.data_ptr<int32_t>(),
        lengths.data_ptr<int32_t>(), num_requests, table.size(1),
        table.stride(0), staged_table.stride(0), static_cast<int>(num_blocks),
        staged_blocks, page_size, hot_pages, hands.numel(), per_req_budget);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace dcp2_p2p {

constexpr int kMaxM = 64;
constexpr int kHLocal = 6;
constexpr int kDim = 256;
constexpr int kQSlotWords = kMaxM * kHLocal * (kDim / 2);  // 49152 uint2
constexpr int kOSlotWords = kMaxM * kHLocal * (kDim + 1);  // 98688 uint2

__device__ __forceinline__ unsigned ldv_u32(const unsigned* p) {
  unsigned v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ void st2_tag(uint2* p, unsigned payload,
                                        unsigned tag) {
  asm volatile("st.volatile.global.v2.u32 [%0], {%1,%2};" ::"l"(p),
               "r"(payload), "r"(tag)
               : "memory");
}

__device__ __forceinline__ unsigned poll2_tag(const uint2* p, unsigned tag) {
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

__device__ __forceinline__ void finish_epoch(unsigned* seq_state) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    if (atomicAdd(seq_state + 1, 1u) == static_cast<unsigned>(gridDim.x - 1)) {
      seq_state[1] = 0u;
      __threadfence();
      atomicAdd(seq_state, 1u);
    }
  }
}

__global__ __launch_bounds__(128) void dcp2_q_prep_kernel(
    const half* __restrict__ query, int64_t qs0, int64_t qs1,
    half* __restrict__ gathered_q, const int64_t* __restrict__ positions,
    const int32_t* __restrict__ lengths, int64_t* __restrict__ local_positions,
    int32_t* __restrict__ local_lengths, uint2* __restrict__ my_buf,
    uint2* __restrict__ peer_buf, unsigned* __restrict__ seq_state, int M,
    int num_reqs, int dcp_rank, int interleave) {
  const int tx = threadIdx.x;
  const unsigned ep = ldv_u32(seq_state);
  const unsigned tag = ep + 1u;
  const int64_t slot_off = static_cast<int64_t>(ep & 1u) * kQSlotWords;
  uint2* my_slot = my_buf + slot_off;
  uint2* peer_slot = peer_buf + slot_off;

  // CTA 0 computes local_positions and local_lengths (replaces 12 PyTorch ops).
  if (blockIdx.x == 0) {
    const int cycle = 2 * interleave;
    const int rank_off = dcp_rank * interleave;
    if (tx < M) {
      int64_t p1 = positions[tx] + 1;
      if (p1 < 0) p1 = 0;
      const int64_t rem = p1 % cycle;
      int64_t extra = rem - rank_off;
      if (extra < 0) extra = 0;
      if (extra > interleave) extra = interleave;
      local_positions[tx] = (p1 / cycle) * interleave + extra - 1;
    }
    if (tx < num_reqs) {
      int32_t len = lengths[tx];
      if (len < 0) len = 0;
      const int32_t rem = len % cycle;
      int32_t extra = rem - rank_off;
      if (extra < 0) extra = 0;
      if (extra > interleave) extra = interleave;
      local_lengths[tx] = (len / cycle) * interleave + extra;
    }
  }

  const int total_pairs = M * kHLocal;
  const int my_h0 = dcp_rank * kHLocal;
  const int peer_h0 = (1 - dcp_rank) * kHLocal;

  // Phase 1: push all local query heads to peer + copy locally before polling.
  for (int idx = blockIdx.x; idx < total_pairs; idx += gridDim.x) {
    const int m = idx / kHLocal;
    const int h = idx % kHLocal;
    const uint32_t h2 = *reinterpret_cast<const uint32_t*>(
        query + static_cast<int64_t>(m) * qs0 + static_cast<int64_t>(h) * qs1 +
        tx * 2);
    *reinterpret_cast<uint32_t*>(
        gathered_q +
        (static_cast<int64_t>(m) * (2 * kHLocal) + my_h0 + h) * kDim + tx * 2) =
        h2;
    st2_tag(peer_slot + static_cast<int64_t>(idx) * (kDim / 2) + tx, h2, tag);
  }

  // Phase 2: poll peer query heads into the complementary head slice.
  for (int idx = blockIdx.x; idx < total_pairs; idx += gridDim.x) {
    const int m = idx / kHLocal;
    const int h = idx % kHLocal;
    const uint32_t peer_h2 =
        poll2_tag(my_slot + static_cast<int64_t>(idx) * (kDim / 2) + tx, tag);
    *reinterpret_cast<uint32_t*>(
        gathered_q +
        (static_cast<int64_t>(m) * (2 * kHLocal) + peer_h0 + h) * kDim +
        tx * 2) = peer_h2;
  }

  finish_epoch(seq_state);
}

__global__ __launch_bounds__(256) void dcp2_combine_gate_kernel(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_lse, const half* __restrict__ gate,
    int64_t gs0, int64_t gs1, half* __restrict__ out, int64_t os0, int64_t os1,
    uint2* __restrict__ my_buf, uint2* __restrict__ peer_buf,
    unsigned* __restrict__ seq_state, int M, int dcp_rank) {
  const int tx = threadIdx.x;
  const unsigned ep = ldv_u32(seq_state);
  const unsigned tag = ep + 1u;
  const int64_t slot_off = static_cast<int64_t>(ep & 1u) * kOSlotWords;
  uint2* my_slot = my_buf + slot_off;
  uint2* peer_slot = peer_buf + slot_off;

  const int total_pairs = M * kHLocal;
  const int my_h0 = dcp_rank * kHLocal;
  const int peer_h0 = (1 - dcp_rank) * kHLocal;

  // Phase 1: push the peer's 6 heads (partial_out + partial_lse) over NVLink.
  for (int idx = blockIdx.x; idx < total_pairs; idx += gridDim.x) {
    const int m = idx / kHLocal;
    const int h = idx % kHLocal;
    const int ph = peer_h0 + h;
    const float v =
        partial_out[(static_cast<int64_t>(m) * (2 * kHLocal) + ph) * kDim + tx];
    const int64_t base = static_cast<int64_t>(idx) * (kDim + 1);
    st2_tag(peer_slot + base + tx, __float_as_uint(v), tag);
    if (tx == 0) {
      const float l = partial_lse[static_cast<int64_t>(m) * (2 * kHLocal) + ph];
      st2_tag(peer_slot + base + kDim, __float_as_uint(l), tag);
    }
  }

  __shared__ float s_lse_peer;

  // Phase 2: poll peer's contribution to our 6 heads, merge base-2 LSE, apply
  // exact sigmoid output gate, and write FP16 output.
  for (int idx = blockIdx.x; idx < total_pairs; idx += gridDim.x) {
    const int m = idx / kHLocal;
    const int h = idx % kHLocal;
    const int mh = my_h0 + h;
    const int64_t base = static_cast<int64_t>(idx) * (kDim + 1);
    const float out_peer = __uint_as_float(poll2_tag(my_slot + base + tx, tag));
    if (tx == 0) {
      s_lse_peer = __uint_as_float(poll2_tag(my_slot + base + kDim, tag));
    }
    __syncthreads();

    const float out_local =
        partial_out[(static_cast<int64_t>(m) * (2 * kHLocal) + mh) * kDim + tx];
    const float lse_local =
        partial_lse[static_cast<int64_t>(m) * (2 * kHLocal) + mh];
    const float lse_peer = s_lse_peer;

    const bool v0 = (lse_local > -1.0e30f);
    const bool v1 = (lse_peer > -1.0e30f);
    float val = 0.0f;
    if (v0 && v1) {
      const float mx = fmaxf(lse_local, lse_peer);
      const float w0 = exp2f(lse_local - mx);
      const float w1 = exp2f(lse_peer - mx);
      val = __fdiv_rn(out_local * w0 + out_peer * w1, w0 + w1);
    } else if (v0) {
      val = out_local;
    } else if (v1) {
      val = out_peer;
    }

    // Match _qsa_output_gate(output, gate) rounding: FP16 attention output
    // multiplied by sigmoid(gate) in FP32, then cast back to FP16.
    val = __half2float(__float2half_rn(val));
    const float g = __half2float(gate[static_cast<int64_t>(m) * gs0 +
                                      static_cast<int64_t>(h) * gs1 + tx]);
    val *=
        __fdiv_rn(1.0f, 1.0f + device_qsa::fast_exp2(-g * 1.4426950408889634f));
    out[static_cast<int64_t>(m) * os0 + static_cast<int64_t>(h) * os1 + tx] =
        __float2half_rn(val);
    __syncthreads();
  }

  finish_epoch(seq_state);
}

void dcp2_q_prep_out(torch::Tensor query, torch::Tensor gathered_q,
                     torch::Tensor positions, torch::Tensor lengths,
                     torch::Tensor local_positions, torch::Tensor local_lengths,
                     int64_t my_buf_ptr, int64_t peer_buf_ptr,
                     torch::Tensor seq_state, int64_t dcp_rank,
                     int64_t interleave) {
  const c10::cuda::CUDAGuard guard(query.device());
  const int M = static_cast<int>(query.size(0));
  const int num_reqs = static_cast<int>(lengths.size(0));
  TORCH_CHECK(query.is_cuda() && query.scalar_type() == at::kHalf &&
              query.dim() == 3 && M > 0 && M <= kMaxM &&
              query.size(1) == kHLocal && query.size(2) == kDim &&
              query.stride(2) == 1);
  TORCH_CHECK(gathered_q.is_cuda() && gathered_q.scalar_type() == at::kHalf &&
              gathered_q.is_contiguous() && gathered_q.size(0) == M &&
              gathered_q.size(1) == 2 * kHLocal && gathered_q.size(2) == kDim);
  TORCH_CHECK(positions.is_cuda() && positions.scalar_type() == at::kLong &&
              positions.is_contiguous() && positions.numel() >= M);
  TORCH_CHECK(lengths.is_cuda() && lengths.scalar_type() == at::kInt &&
              lengths.is_contiguous() && num_reqs > 0 && num_reqs <= 128);
  TORCH_CHECK(local_positions.is_cuda() &&
              local_positions.scalar_type() == at::kLong &&
              local_positions.is_contiguous() && local_positions.numel() >= M);
  TORCH_CHECK(
      local_lengths.is_cuda() && local_lengths.scalar_type() == at::kInt &&
      local_lengths.is_contiguous() && local_lengths.numel() >= num_reqs);
  TORCH_CHECK(seq_state.is_cuda() && seq_state.scalar_type() == at::kInt &&
              seq_state.is_contiguous() && seq_state.numel() >= 2);
  TORCH_CHECK(dcp_rank == 0 || dcp_rank == 1);
  TORCH_CHECK(interleave >= 1 && my_buf_ptr != 0 && peer_buf_ptr != 0);

  const int ctas = std::min(M * kHLocal, 80);
  const auto stream = at::cuda::getCurrentCUDAStream();
  dcp2_q_prep_kernel<<<ctas, 128, 0, stream>>>(
      reinterpret_cast<const half*>(query.data_ptr()), query.stride(0),
      query.stride(1), reinterpret_cast<half*>(gathered_q.data_ptr()),
      positions.data_ptr<int64_t>(), lengths.data_ptr<int32_t>(),
      local_positions.data_ptr<int64_t>(), local_lengths.data_ptr<int32_t>(),
      reinterpret_cast<uint2*>(static_cast<uintptr_t>(my_buf_ptr)),
      reinterpret_cast<uint2*>(static_cast<uintptr_t>(peer_buf_ptr)),
      reinterpret_cast<unsigned*>(seq_state.data_ptr<int32_t>()), M, num_reqs,
      static_cast<int>(dcp_rank), static_cast<int>(interleave));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dcp2_combine_gate_out(torch::Tensor partial_out, torch::Tensor partial_lse,
                           torch::Tensor gate, torch::Tensor out,
                           int64_t my_buf_ptr, int64_t peer_buf_ptr,
                           torch::Tensor seq_state, int64_t dcp_rank) {
  const c10::cuda::CUDAGuard guard(partial_out.device());
  const int M = static_cast<int>(partial_out.size(0));
  TORCH_CHECK(partial_out.is_cuda() &&
              partial_out.scalar_type() == at::kFloat &&
              partial_out.is_contiguous() && partial_out.dim() == 3 && M > 0 &&
              M <= kMaxM && partial_out.size(1) == 2 * kHLocal &&
              partial_out.size(2) == kDim);
  TORCH_CHECK(partial_lse.is_cuda() &&
              partial_lse.scalar_type() == at::kFloat &&
              partial_lse.is_contiguous() && partial_lse.dim() == 2 &&
              partial_lse.size(0) == M && partial_lse.size(1) == 2 * kHLocal);
  TORCH_CHECK(gate.is_cuda() && gate.scalar_type() == at::kHalf &&
              gate.dim() == 3 && gate.size(0) == M && gate.size(1) == kHLocal &&
              gate.size(2) == kDim && gate.stride(2) == 1);
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kHalf &&
              out.dim() == 3 && out.size(0) == M && out.size(1) == kHLocal &&
              out.size(2) == kDim && out.stride(2) == 1);
  TORCH_CHECK(seq_state.is_cuda() && seq_state.scalar_type() == at::kInt &&
              seq_state.is_contiguous() && seq_state.numel() >= 2);
  TORCH_CHECK(dcp_rank == 0 || dcp_rank == 1);
  TORCH_CHECK(my_buf_ptr != 0 && peer_buf_ptr != 0);

  const int ctas = std::min(M * kHLocal, 80);
  const auto stream = at::cuda::getCurrentCUDAStream();
  dcp2_combine_gate_kernel<<<ctas, 256, 0, stream>>>(
      partial_out.data_ptr<float>(), partial_lse.data_ptr<float>(),
      reinterpret_cast<const half*>(gate.data_ptr()), gate.stride(0),
      gate.stride(1), reinterpret_cast<half*>(out.data_ptr()), out.stride(0),
      out.stride(1),
      reinterpret_cast<uint2*>(static_cast<uintptr_t>(my_buf_ptr)),
      reinterpret_cast<uint2*>(static_cast<uintptr_t>(peer_buf_ptr)),
      reinterpret_cast<unsigned*>(seq_state.data_ptr<int32_t>()), M,
      static_cast<int>(dcp_rank));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Fusion A: Merge split-K attention partials (NH=12) directly into registers
// inside dcp2_combine_gate, overlapping local-head merge with NVLink flight!
__device__ __forceinline__ void merge_head12_reg(
    const float* __restrict__ partial, const float* __restrict__ state,
    int splits, int row, int head, int tx, float* weights, float* denom_parts,
    float* scalars, float& out_val, float& out_lse) {
  const int64_t state_base = static_cast<int64_t>(row * 12 + head) * splits * 2;
  if (tx < 32) {
    const int s0 = tx, s1 = tx + 32;
    const float m0 = s0 < splits && state[state_base + s0 * 2 + 1] > 0.f
                         ? state[state_base + s0 * 2]
                         : -1e20f;
    const float m1 = s1 < splits && state[state_base + s1 * 2 + 1] > 0.f
                         ? state[state_base + s1 * 2]
                         : -1e20f;
    float maximum = fmaxf(m0, m1);
#pragma unroll
    for (int s = 16; s; s >>= 1)
      maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, s));
    if (!tx) scalars[0] = maximum;
  }
  __syncthreads();
  if (tx < 64) {
    const bool valid = tx < splits && state[state_base + tx * 2 + 1] > 0.f;
    const float weight =
        valid ? device_qsa::fast_exp2(state[state_base + tx * 2] - scalars[0])
              : 0.f;
    weights[tx] = weight;
    denom_parts[tx] = valid ? weight * state[state_base + tx * 2 + 1] : 0.f;
  }
  __syncthreads();
  if (tx < 32) {
    float sum = denom_parts[tx] + denom_parts[tx + 32];
#pragma unroll
    for (int s = 16; s; s >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, s);
    if (!tx) scalars[1] = sum;
  }
  __syncthreads();
  float numerator = 0.f;
  const int64_t p_base = static_cast<int64_t>(row * 12 + head) * splits;
  for (int s = 0; s < splits; ++s) {
    numerator =
        __fmaf_rn(weights[s], partial[(p_base + s) * kDim + tx], numerator);
  }
  const float denominator = scalars[1];
  out_val = denominator > 0.f ? __fdiv_rn(numerator, denominator) : 0.f;
  out_lse =
      denominator > 0.f ? (scalars[0] + log2f(denominator)) : -CUDART_INF_F;
  __syncthreads();
}

__global__ __launch_bounds__(256) void dcp2_merge_combine_gate_kernel(
    const float* __restrict__ partial, const float* __restrict__ state,
    int splits, const half* __restrict__ gate, int64_t gs0, int64_t gs1,
    half* __restrict__ out, int64_t os0, int64_t os1,
    uint2* __restrict__ my_buf, uint2* __restrict__ peer_buf,
    unsigned* __restrict__ seq_state, int M, int dcp_rank) {
  __shared__ float weights[64];
  __shared__ float denom_parts[64];
  __shared__ float scalars[2];
  __shared__ float s_lse_peer;

  const int tx = threadIdx.x;
  const unsigned ep = ldv_u32(seq_state);
  const unsigned tag = ep + 1u;
  const int64_t slot_off = static_cast<int64_t>(ep & 1u) * kOSlotWords;
  uint2* my_slot = my_buf + slot_off;
  uint2* peer_slot = peer_buf + slot_off;

  const int total_pairs = M * kHLocal;
  const int my_h0 = dcp_rank * kHLocal;
  const int peer_h0 = (1 - dcp_rank) * kHLocal;

  // Phase 1: merge peer's 6 heads in registers and immediately push over
  // NVLink.
  for (int idx = blockIdx.x; idx < total_pairs; idx += gridDim.x) {
    const int m = idx / kHLocal;
    const int h = idx % kHLocal;
    const int ph = peer_h0 + h;
    float val_p, lse_p;
    merge_head12_reg(partial, state, splits, m, ph, tx, weights, denom_parts,
                     scalars, val_p, lse_p);
    const int64_t base = static_cast<int64_t>(idx) * (kDim + 1);
    st2_tag(peer_slot + base + tx, __float_as_uint(val_p), tag);
    if (tx == 0) {
      st2_tag(peer_slot + base + kDim, __float_as_uint(lse_p), tag);
    }
  }

  // Phase 2: overlap local-head merge with NVLink flight, then poll peer,
  // merge base-2 LSE, apply exact sigmoid output gate, and write FP16 output.
  for (int idx = blockIdx.x; idx < total_pairs; idx += gridDim.x) {
    const int m = idx / kHLocal;
    const int h = idx % kHLocal;
    const int mh = my_h0 + h;
    float out_local, lse_local;
    merge_head12_reg(partial, state, splits, m, mh, tx, weights, denom_parts,
                     scalars, out_local, lse_local);
    const int64_t base = static_cast<int64_t>(idx) * (kDim + 1);
    const float out_peer = __uint_as_float(poll2_tag(my_slot + base + tx, tag));
    if (tx == 0) {
      s_lse_peer = __uint_as_float(poll2_tag(my_slot + base + kDim, tag));
    }
    __syncthreads();
    const float lse_peer = s_lse_peer;

    const bool v0 = (lse_local > -1.0e30f);
    const bool v1 = (lse_peer > -1.0e30f);
    float val = 0.0f;
    if (v0 && v1) {
      const float mx = fmaxf(lse_local, lse_peer);
      const float w0 = exp2f(lse_local - mx);
      const float w1 = exp2f(lse_peer - mx);
      val = __fdiv_rn(out_local * w0 + out_peer * w1, w0 + w1);
    } else if (v0) {
      val = out_local;
    } else if (v1) {
      val = out_peer;
    }

    val = __half2float(__float2half_rn(val));
    const float g = __half2float(gate[static_cast<int64_t>(m) * gs0 +
                                      static_cast<int64_t>(h) * gs1 + tx]);
    val *=
        __fdiv_rn(1.0f, 1.0f + device_qsa::fast_exp2(-g * 1.4426950408889634f));
    out[static_cast<int64_t>(m) * os0 + static_cast<int64_t>(h) * os1 + tx] =
        __float2half_rn(val);
    __syncthreads();
  }

  finish_epoch(seq_state);
}

void dcp2_merge_combine_gate_out(torch::Tensor partial, torch::Tensor state,
                                 int64_t splits, torch::Tensor gate,
                                 torch::Tensor out, int64_t my_buf_ptr,
                                 int64_t peer_buf_ptr, torch::Tensor seq_state,
                                 int64_t dcp_rank) {
  const c10::cuda::CUDAGuard guard(out.device());
  const int M = static_cast<int>(out.size(0));
  TORCH_CHECK(partial.is_cuda() && partial.scalar_type() == at::kFloat &&
              partial.is_contiguous() && state.is_cuda() &&
              state.scalar_type() == at::kFloat && state.is_contiguous());
  TORCH_CHECK(splits > 0 && splits <= 64 && M > 0 && M <= kMaxM);
  TORCH_CHECK(partial.numel() >= M * 12 * splits * kDim &&
              state.numel() >= M * 12 * splits * 2);
  TORCH_CHECK(gate.is_cuda() && gate.scalar_type() == at::kHalf &&
              gate.dim() == 3 && gate.size(0) == M && gate.size(1) == kHLocal &&
              gate.size(2) == kDim && gate.stride(2) == 1);
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kHalf &&
              out.dim() == 3 && out.size(0) == M && out.size(1) == kHLocal &&
              out.size(2) == kDim && out.stride(2) == 1);
  TORCH_CHECK(seq_state.is_cuda() && seq_state.scalar_type() == at::kInt &&
              seq_state.is_contiguous() && seq_state.numel() >= 2);
  TORCH_CHECK(dcp_rank == 0 || dcp_rank == 1);
  TORCH_CHECK(my_buf_ptr != 0 && peer_buf_ptr != 0);

  const int ctas = std::min(M * kHLocal, 80);
  const auto stream = at::cuda::getCurrentCUDAStream();
  dcp2_merge_combine_gate_kernel<<<ctas, 256, 0, stream>>>(
      partial.data_ptr<float>(), state.data_ptr<float>(),
      static_cast<int>(splits), reinterpret_cast<const half*>(gate.data_ptr()),
      gate.stride(0), gate.stride(1), reinterpret_cast<half*>(out.data_ptr()),
      out.stride(0), out.stride(1),
      reinterpret_cast<uint2*>(static_cast<uintptr_t>(my_buf_ptr)),
      reinterpret_cast<uint2*>(static_cast<uintptr_t>(peer_buf_ptr)),
      reinterpret_cast<unsigned*>(seq_state.data_ptr<int32_t>()), M,
      static_cast<int>(dcp_rank));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Fusion B: Fused prep_write + dcp2_q_prep for HQ=6, 1 <= M <= 64.
// Warps 0..5 compute Q RMSNorm+RoPE and immediately push/poll over NVLink into
// gathered_q in parallel with warps 6..7 computing K RMSNorm+RoPE and writing
// K/V to Host+Hot KV cache.
template <typename CS, typename PosT, typename SlotT, bool FP8, bool HOT_FP8,
          bool IS_INT8 = false>
__global__ __launch_bounds__(256) void prep_write_dcp2_q_kernel(
    const half* __restrict__ qkv, int64_t ld_qkv, const PosT* __restrict__ pos,
    const CS* __restrict__ cos_sin, int rot, const half* __restrict__ qw,
    const half* __restrict__ kw, float eps, half* __restrict__ key_out,
    const SlotT* __restrict__ slots, void* __restrict__ history_raw,
    float* __restrict__ scales, const int32_t* __restrict__ tags,
    const int32_t* __restrict__ page_slots, void* __restrict__ hot_raw,
    float* __restrict__ hot_scales, int32_t* __restrict__ epoch, int blocks,
    int page_size, int hot_pages, int64_t page_slots_len,
    half* __restrict__ gathered_q, const int64_t* __restrict__ logical_pos,
    const int32_t* __restrict__ lengths, int64_t* __restrict__ local_positions,
    int32_t* __restrict__ local_lengths, uint2* __restrict__ my_buf,
    uint2* __restrict__ peer_buf, unsigned* __restrict__ seq_state, int M,
    int num_reqs, int dcp_rank, int interleave) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const unsigned ep = ldv_u32(seq_state);
  const unsigned tag = ep + 1u;
  const int64_t slot_off = static_cast<int64_t>(ep & 1u) * kQSlotWords;
  uint2* my_slot = my_buf + slot_off;
  uint2* peer_slot = peer_buf + slot_off;

  if (t == 0) {
    const int cycle = 2 * interleave;
    const int rank_off = dcp_rank * interleave;
    if (tid < M) {
      int64_t p1 = logical_pos[tid] + 1;
      if (p1 < 0) p1 = 0;
      const int64_t rem = p1 % cycle;
      int64_t extra = rem - rank_off;
      if (extra < 0) extra = 0;
      if (extra > interleave) extra = interleave;
      local_positions[tid] = (p1 / cycle) * interleave + extra - 1;
    }
    if (tid < num_reqs) {
      int32_t len = lengths[tid];
      if (len < 0) len = 0;
      const int32_t rem = len % cycle;
      int32_t extra = rem - rank_off;
      if (extra < 0) extra = 0;
      if (extra > interleave) extra = interleave;
      local_lengths[tid] = (len / cycle) * interleave + extra;
    }
  }

  if (warp == kHLocal + 1) {
    const int64_t sl = static_cast<int64_t>(slots[t]);
    const uint4 v =
        *reinterpret_cast<const uint4*>(qkv + static_cast<int64_t>(t) * ld_qkv +
                                        kHLocal * 512 + 256 + lane * 8);
    host_prep::write_host_hot_kv<FP8, HOT_FP8, IS_INT8>(
        v, sl, 1, lane, blocks, page_size, hot_pages, page_slots_len,
        history_raw, scales, tags, page_slots, hot_raw, hot_scales);
  } else {
    const bool is_k = (warp == kHLocal);
    const half* src = qkv + static_cast<int64_t>(t) * ld_qkv +
                      (is_k ? kHLocal * 512 : warp * 512) + lane * 8;
    const uint4 raw = *reinterpret_cast<const uint4*>(src);
    const half* xh = reinterpret_cast<const half*>(&raw);
    const half* w = (is_k ? kw : qw) + lane * 8;
    const uint4 wraw = *reinterpret_cast<const uint4*>(w);
    const half* wh = reinterpret_cast<const half*>(&wraw);
    float x[8], ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      x[j] = __half2float(xh[j]);
      ss += x[j] * x[j];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv = rsqrtf(ss * (1.0f / 256.0f) + eps);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      x[j] = __half2float(
          __float2half_rn(x[j] * inv * (1.0f + __half2float(wh[j]))));
    }
    const int half_rot = rot / 2, d0 = lane * 8;
    float px[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int off = half_rot / 8;
      const float up = __shfl_down_sync(0xffffffffu, x[j], off);
      const float dn = __shfl_up_sync(0xffffffffu, x[j], off);
      px[j] = (d0 < half_rot) ? up : dn;
    }
    if (d0 < rot) {
      const int64_t p = static_cast<int64_t>(pos[t]);
      const CS* cs = cos_sin + p * rot;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int d = d0 + j;
        const bool first = d < half_rot;
        const int i = first ? d : d - half_rot;
        const float c = host_prep::to_f32(cs[i]);
        const float s = host_prep::to_f32(cs[half_rot + i]);
        x[j] = first ? x[j] * c - px[j] * s : x[j] * c + px[j] * s;
      }
    }
    uint4 outv;
    half* oh = reinterpret_cast<half*>(&outv);
#pragma unroll
    for (int j = 0; j < 8; ++j) oh[j] = __float2half_rn(x[j]);
    if (!is_k) {
      const int my_h0 = dcp_rank * kHLocal;
      const int peer_h0 = (1 - dcp_rank) * kHLocal;
      *reinterpret_cast<uint4*>(
          gathered_q + (static_cast<int64_t>(t) * 12 + my_h0 + warp) * 256 +
          lane * 8) = outv;
      const int64_t q_base =
          static_cast<int64_t>(t * kHLocal + warp) * (kDim / 2) + lane * 4;
      const uint32_t* w4 = reinterpret_cast<const uint32_t*>(&outv);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        st2_tag(peer_slot + q_base + j, w4[j], tag);
      }
      uint4 peer_v;
      uint32_t* pw4 = reinterpret_cast<uint32_t*>(&peer_v);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        pw4[j] = poll2_tag(my_slot + q_base + j, tag);
      }
      *reinterpret_cast<uint4*>(
          gathered_q + (static_cast<int64_t>(t) * 12 + peer_h0 + warp) * 256 +
          lane * 8) = peer_v;
    } else {
      *reinterpret_cast<uint4*>(key_out + static_cast<int64_t>(t) * 256 +
                                lane * 8) = outv;
      if (t == 0 && lane == 0) atomicAdd(epoch, 1);
      const int64_t sl = static_cast<int64_t>(slots[t]);
      host_prep::write_host_hot_kv<FP8, HOT_FP8, IS_INT8>(
          outv, sl, 0, lane, blocks, page_size, hot_pages, page_slots_len,
          history_raw, scales, tags, page_slots, hot_raw, hot_scales);
    }
  }

  finish_epoch(seq_state);
}

void prep_write_dcp2_q_out(
    torch::Tensor qkv, torch::Tensor pos, torch::Tensor cos_sin,
    torch::Tensor qw, torch::Tensor kw, double eps, torch::Tensor key_out,
    torch::Tensor slots, torch::Tensor history, torch::Tensor scales,
    torch::Tensor tags, torch::Tensor page_slots, torch::Tensor hot,
    std::optional<torch::Tensor> hot_scales, torch::Tensor epoch,
    torch::Tensor gathered_q, torch::Tensor logical_pos, torch::Tensor lengths,
    torch::Tensor local_positions, torch::Tensor local_lengths,
    int64_t my_buf_ptr, int64_t peer_buf_ptr, torch::Tensor seq_state,
    int64_t dcp_rank, int64_t interleave) {
  const c10::cuda::CUDAGuard guard(qkv.device());
  const int64_t M = qkv.size(0);
  if (M == 0) return;
  const int num_reqs = static_cast<int>(lengths.size(0));
  const int rot = static_cast<int>(cos_sin.size(1));
  TORCH_CHECK(qkv.is_cuda() && qkv.scalar_type() == at::kHalf &&
              qkv.dim() == 2 && M > 0 && M <= kMaxM && qkv.stride(1) == 1 &&
              qkv.size(1) >= kHLocal * 512 + 512);
  TORCH_CHECK(key_out.is_cuda() && key_out.scalar_type() == at::kHalf &&
              key_out.sizes() == at::IntArrayRef({M, 1, 256}) &&
              key_out.is_contiguous());
  TORCH_CHECK(gathered_q.is_cuda() && gathered_q.scalar_type() == at::kHalf &&
              gathered_q.is_contiguous() && gathered_q.size(0) == M &&
              gathered_q.size(1) == 2 * kHLocal && gathered_q.size(2) == kDim);
  TORCH_CHECK(rot > 0 && rot <= 256 && rot % 16 == 0 &&
              cos_sin.is_contiguous() &&
              (cos_sin.scalar_type() == at::kFloat ||
               cos_sin.scalar_type() == at::kHalf));
  TORCH_CHECK(qw.scalar_type() == at::kHalf && qw.numel() == 256 &&
              qw.is_contiguous() && kw.scalar_type() == at::kHalf &&
              kw.numel() == 256 && kw.is_contiguous());
  TORCH_CHECK(
      pos.is_contiguous() && pos.numel() >= M &&
      (pos.scalar_type() == at::kLong || pos.scalar_type() == at::kInt));
  TORCH_CHECK(
      slots.is_contiguous() && slots.numel() >= M &&
      (slots.scalar_type() == at::kLong || slots.scalar_type() == at::kInt));
  TORCH_CHECK(logical_pos.is_cuda() && logical_pos.scalar_type() == at::kLong &&
              logical_pos.is_contiguous() && logical_pos.numel() >= M);
  TORCH_CHECK(lengths.is_cuda() && lengths.scalar_type() == at::kInt &&
              lengths.is_contiguous() && num_reqs > 0 && num_reqs <= 128);
  TORCH_CHECK(local_positions.is_cuda() &&
              local_positions.scalar_type() == at::kLong &&
              local_positions.is_contiguous() && local_positions.numel() >= M);
  TORCH_CHECK(
      local_lengths.is_cuda() && local_lengths.scalar_type() == at::kInt &&
      local_lengths.is_contiguous() && local_lengths.numel() >= num_reqs);
  TORCH_CHECK(seq_state.is_cuda() && seq_state.scalar_type() == at::kInt &&
              seq_state.is_contiguous() && seq_state.numel() >= 2);
  TORCH_CHECK((dcp_rank == 0 || dcp_rank == 1) && interleave >= 1 &&
              my_buf_ptr != 0 && peer_buf_ptr != 0);
  const bool is_e4m3 = history.scalar_type() == at::kByte;
  const bool is_int8 = history.scalar_type() == at::kChar;
  const bool fp8 = is_e4m3 || is_int8;
  const bool hot_fp8 = hot_scales.has_value() && hot_scales->defined() &&
                       hot_scales->numel() > 0;
  TORCH_CHECK((fp8 || history.scalar_type() == at::kHalf) &&
              history.dim() == 5 && history.size(1) == 2 &&
              history.size(3) == 1 && history.size(4) == 256 &&
              history.is_contiguous() && scales.scalar_type() == at::kFloat &&
              scales.is_contiguous());
  TORCH_CHECK(!hot_fp8 || fp8);
  TORCH_CHECK(hot.is_cuda() &&
              hot.scalar_type() ==
                  (hot_fp8 ? history.scalar_type() : at::kHalf) &&
              hot.dim() == 3 && hot.size(1) == 2 && hot.size(2) == 256 &&
              hot.is_contiguous());
  TORCH_CHECK(tags.scalar_type() == at::kInt && tags.is_contiguous() &&
              page_slots.scalar_type() == at::kInt &&
              page_slots.is_contiguous() && epoch.scalar_type() == at::kInt &&
              epoch.is_contiguous() && epoch.numel() >= 1);
  auto st = at::cuda::getCurrentCUDAStream();
  const int blocks = static_cast<int>(history.size(0));
  const int page_size = static_cast<int>(history.size(2));
  const int hot_pages = static_cast<int>(tags.numel());
  const int64_t page_slots_len = page_slots.numel();
  float* hs_ptr = hot_fp8 ? hot_scales->data_ptr<float>() : nullptr;

#define LAUNCH_PREP_DCP2(CS_T, CS_P, POS_T, SLOT_T, IS_FP8, IS_HOT_FP8,     \
                         K_INT8)                                            \
  prep_write_dcp2_q_kernel<CS_T, POS_T, SLOT_T, IS_FP8, IS_HOT_FP8, K_INT8> \
      <<<static_cast<int>(M), 256, 0, st>>>(                                \
          reinterpret_cast<const half*>(qkv.data_ptr()), qkv.stride(0),     \
          pos.data_ptr<POS_T>(), CS_P, rot,                                 \
          reinterpret_cast<const half*>(qw.data_ptr()),                     \
          reinterpret_cast<const half*>(kw.data_ptr()),                     \
          static_cast<float>(eps),                                          \
          reinterpret_cast<half*>(key_out.data_ptr()),                      \
          slots.data_ptr<SLOT_T>(), history.data_ptr(),                     \
          scales.data_ptr<float>(), tags.data_ptr<int32_t>(),               \
          page_slots.data_ptr<int32_t>(), hot.data_ptr(), hs_ptr,           \
          epoch.data_ptr<int32_t>(), blocks, page_size, hot_pages,          \
          page_slots_len, reinterpret_cast<half*>(gathered_q.data_ptr()),   \
          logical_pos.data_ptr<int64_t>(), lengths.data_ptr<int32_t>(),     \
          local_positions.data_ptr<int64_t>(),                              \
          local_lengths.data_ptr<int32_t>(),                                \
          reinterpret_cast<uint2*>(static_cast<uintptr_t>(my_buf_ptr)),     \
          reinterpret_cast<uint2*>(static_cast<uintptr_t>(peer_buf_ptr)),   \
          reinterpret_cast<unsigned*>(seq_state.data_ptr<int32_t>()),       \
          static_cast<int>(M), num_reqs, static_cast<int>(dcp_rank),        \
          static_cast<int>(interleave))

#define DISPATCH_QUANTS_DCP2(CS_T, CS_P, POS_T, SLOT_T)               \
  if (is_int8 && hot_fp8) {                                           \
    LAUNCH_PREP_DCP2(CS_T, CS_P, POS_T, SLOT_T, true, true, true);    \
  } else if (is_int8) {                                               \
    LAUNCH_PREP_DCP2(CS_T, CS_P, POS_T, SLOT_T, true, false, true);   \
  } else if (fp8 && hot_fp8) {                                        \
    LAUNCH_PREP_DCP2(CS_T, CS_P, POS_T, SLOT_T, true, true, false);   \
  } else if (fp8) {                                                   \
    LAUNCH_PREP_DCP2(CS_T, CS_P, POS_T, SLOT_T, true, false, false);  \
  } else {                                                            \
    LAUNCH_PREP_DCP2(CS_T, CS_P, POS_T, SLOT_T, false, false, false); \
  }

#define DISPATCH_SLOTS_DCP2(CS_T, CS_P, POS_T)       \
  if (slots.scalar_type() == at::kLong) {            \
    DISPATCH_QUANTS_DCP2(CS_T, CS_P, POS_T, int64_t) \
  } else {                                           \
    DISPATCH_QUANTS_DCP2(CS_T, CS_P, POS_T, int32_t) \
  }

#define DISPATCH_POS_DCP2(CS_T, CS_P)        \
  if (pos.scalar_type() == at::kLong) {      \
    DISPATCH_SLOTS_DCP2(CS_T, CS_P, int64_t) \
  } else {                                   \
    DISPATCH_SLOTS_DCP2(CS_T, CS_P, int32_t) \
  }

  if (cos_sin.scalar_type() == at::kFloat) {
    DISPATCH_POS_DCP2(float, cos_sin.data_ptr<float>())
  } else {
    DISPATCH_POS_DCP2(half, reinterpret_cast<const half*>(cos_sin.data_ptr()))
  }
#undef DISPATCH_POS_DCP2
#undef DISPATCH_SLOTS_DCP2
#undef DISPATCH_QUANTS_DCP2
#undef LAUNCH_PREP_DCP2
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace dcp2_p2p

namespace sparse_m8 {

constexpr int D = 256;
constexpr int KT = 32;  // 8 compressed blocks of 4 tokens
constexpr int QLD = D + 8;
constexpr int SLD = KT + 4;
constexpr int OLD = D + 4;
constexpr int kMaxHeads = 32;
constexpr int kMaxReqs = 8;
constexpr int kMaxSplits = 80;
constexpr int kDefaultUnionStride = 4224;
constexpr int kPreMetaCap =
    256;  // tiles 1..32 per split (covers U <= 1320 @ S=5, all U @ S>=20)

struct Args {
  const half* q;
  const half* kc;
  const half* vc;
  const int32_t* u_blocks;
  const uint8_t* u_mask;
  const int32_t* u_count;
  const int32_t* block_table;
  const int32_t* pos32;
  const int64_t* pos64;
  const int32_t* lengths;
  half* out;
  const half* gate;
  float* ws_o;   // [B * HQ][8][S][D] (FP16 storage)
  float* ws_ml;  // [B * HQ][8][S][2]
  int64_t sq_row, sq_head, sk_block, sk_tok, sv_block, sv_tok, so_row, so_head,
      sg_row, sg_head, sbt_req, u_stride;
  const uint8_t* kd_u8;
  const uint8_t* vd_u8;
  const uint8_t* ks_u8;
  const uint8_t* vs_u8;
  int64_t sks_block, sks_tok, svs_block, svs_tok;
  float k_gs_x256, v_gs_x256, v_out_scale;
  int M, B, M_per_req, HQ, BS, num_blocks, table_width, S;
  float scale_log2;
};

__device__ __forceinline__ uint4 decode_e2m1x8_kv_u4(uint32_t packed,
                                                     uint8_t sc_code,
                                                     float gs_x256) {
  const unsigned mag = sc_code & 0x7fu;
  half sc_h = __ushort_as_half(0x0000U);
  if (mag != 0x7fu) {
    const unsigned short bits =
        static_cast<unsigned short>(((sc_code & 0x80u) << 8u) | (mag << 7u));
    const half prep =
        __float2half_rn(__half2float(__ushort_as_half(bits)) * gs_x256);
    unsigned short pbits = __half_as_ushort(prep);
    unsigned short pmag = pbits & 0x7fffu;
    if (pmag <= 0x7c00u) {
      if (pmag > 0x53ffu) pmag = 0x53ffu;
      sc_h = __hmul(__ushort_as_half(
                        static_cast<unsigned short>((pbits & 0x8000u) | pmag)),
                    __ushort_as_half(0x6400U));
    }
  }
  const half2 scale = __half2half2(sc_h);
  constexpr unsigned sign = 0x80008000u, em = 0x0e000e00u;
  const unsigned v0 = ((packed << 12) & sign) | ((packed << 9) & em);
  const unsigned v1 = ((packed << 8) & sign) | ((packed << 5) & em);
  const unsigned v2 = ((packed << 4) & sign) | ((packed << 1) & em);
  const unsigned v3 = (packed & sign) | ((packed >> 3) & em);
  const half2 h0 = __hmul2(*reinterpret_cast<const half2*>(&v0), scale);
  const half2 h1 = __hmul2(*reinterpret_cast<const half2*>(&v1), scale);
  const half2 h2 = __hmul2(*reinterpret_cast<const half2*>(&v2), scale);
  const half2 h3 = __hmul2(*reinterpret_cast<const half2*>(&v3), scale);
  return make_uint4(*reinterpret_cast<const unsigned*>(&h0),
                    *reinterpret_cast<const unsigned*>(&h1),
                    *reinterpret_cast<const unsigned*>(&h2),
                    *reinterpret_cast<const unsigned*>(&h3));
}

__device__ unsigned g_tc_done[kMaxReqs * kMaxHeads];
__device__ unsigned g_tc_bar_arr[kMaxReqs * kMaxHeads];
__device__ unsigned g_tc_bar_epoch[kMaxReqs * kMaxHeads];

__device__ __forceinline__ int get_pos(const Args& a, int t) {
  if (a.pos64) {
    const int64_t p = __ldg(a.pos64 + t);
    if (p < -1) return -1;
    return p > INT32_MAX ? INT32_MAX : static_cast<int>(p);
  }
  return __ldg(a.pos32 + t);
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

__device__ __forceinline__ void mma_rc(float (&c)[8], uint32_t a0, uint32_t a1,
                                       uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]),
        "+f"(c[6]), "+f"(c[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_rr(float (&c)[8], uint32_t a0, uint32_t a1,
                                       uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]),
        "+f"(c[6]), "+f"(c[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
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

__device__ __forceinline__ void stcg_u4(uint4* p, uint4 v) {
  asm volatile("st.global.cg.v4.u32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ uint4 ldcg_u4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

struct __align__(16) SparseM8H1Smem {
  union {
    half kvs[KT][QLD];       // [32][264] half  = 16,896 B
    float os[8][OLD];        // [8][260]  float =  8,320 B
    float red_buf[16][128];  // [16][128] float =  8,192 B (16B aligned)
  };
  union {
    float ss[8][8][SLD];  // [8][8][36] float = 9,216 B
    struct {
      float cw[kMaxSplits];  // 320 B
      float c_inv_den;
    };
  };
  half ps[8][KT];                 // 512 B
  float al_r[8];                  //  32 B
  int32_t pre_blk[kPreMetaCap];   // 256 B
  int32_t pre_page[kPreMetaCap];  // 256 B
  uint8_t pre_msk[kPreMetaCap];   //  64 B
  int32_t tile_blk[8];            //  32 B
  uint8_t tile_mask[8];           //   8 B
  bool s_go;
};

// Shared-KV ALL-ROWS (M_per_req<=8, B=1..8) 1-head-per-CTA Volta HMMA
// block-sparse attention:
//  - grid = dim3(HQ, S, B) with HQ*S*B <= 160 -> 2 CTAs/SM @ 50% carveout
//    (64 KB L1 + 64 KB SMEM). Co-launches all 4 heads of each request/split so
//    heads 1..3 hit L2 on every K/V block while keeping Q 100% in registers.
template <bool CoopMerge, bool IsNvFp4 = false>
__global__ void __launch_bounds__(256, 2) qsa_sparse_m8_h1_tc_kernel(Args a) {
  __shared__ SparseM8H1Smem sm;

  const int qh = blockIdx.x;
  const int split = blockIdx.y;
  const int req = blockIdx.z;
  const int nt = a.M_per_req;
  const int req_row0 = req * nt;
  const int head_group = req * a.HQ + qh;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int c8 = lane << 3;

  const int32_t* const u_blocks_req =
      a.u_blocks + static_cast<int64_t>(req) * a.u_stride;
  const uint8_t* const u_mask_req =
      a.u_mask + static_cast<int64_t>(req) * a.u_stride;
  const int U = __ldg(a.u_count + req);
  const int seq_len = __ldg(a.lengths + req);

  if (U <= 0 || seq_len <= 0) {
    if (split == 0 && warp < nt) {
      half* out_p = a.out + (req_row0 + warp) * a.so_row + qh * a.so_head + c8;
      if ((reinterpret_cast<uintptr_t>(out_p) & 15u) == 0) {
        *reinterpret_cast<uint4*>(out_p) = make_uint4(0, 0, 0, 0);
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) out_p[j] = __float2half_rn(0.f);
      }
    }
    return;
  }

  const int ntiles = (U + 7) >> 3;
  const int active_splits = min(a.S, ntiles);
  if (split >= active_splits) return;

  const int q_tiles = ntiles / active_splits;
  const int rem_tiles = ntiles % active_splits;
  const int t_beg = split * q_tiles + min(split, rem_tiles);
  const int t_end = t_beg + q_tiles + (split < rem_tiles ? 1 : 0);
  const int u0 = t_beg * 8;
  const int u1 = min(U, t_end * 8);
  const int n_u = u1 - u0;
  const int rem_u = max(0, n_u - 8);
  const bool use_pre = (rem_u > 0 && rem_u <= kPreMetaCap);

  const int quad = (lane >> 2) & 3;
  const int in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int d_off = warp * 32;
  const int* bt = a.block_table + static_cast<int64_t>(req) * a.sbt_req;
  const bool pow2_bs = (a.BS & (a.BS - 1)) == 0;
  const int bs_shift = __ffs(a.BS) - 1;
  const int bs_mask = a.BS - 1;

  auto resolve_page = [&](int32_t blk) -> int {
    if (blk < 0) return -1;
    const int tok0 = blk * 4;
    const int lp = pow2_bs ? (tok0 >> bs_shift) : (tok0 / a.BS);
    if (lp >= a.table_width) return -1;
    const int page = __ldg(bt + lp);
    return (page >= 0 && page < a.num_blocks) ? page : -1;
  };
  auto load_k = [&](int32_t blk, int page, uint4(&rk)[4]) {
    if (page >= 0) {
      const int tok0 = blk * 4;
      const int off0 = pow2_bs ? (tok0 & bs_mask) : (tok0 % a.BS);
      if constexpr (IsNvFp4) {
        const uint8_t* dp0 = a.kd_u8 + static_cast<int64_t>(page) * a.sk_block +
                             static_cast<int64_t>(off0) * a.sk_tok +
                             (lane << 2);
        const uint8_t* sp0 =
            a.ks_u8 + static_cast<int64_t>(page) * a.sks_block +
            static_cast<int64_t>(off0) * a.sks_tok + (lane >> 1);
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
          const uint32_t pk =
              __ldg(reinterpret_cast<const uint32_t*>(dp0 + sub * a.sk_tok));
          const uint8_t sc = __ldg(sp0 + sub * a.sks_tok);
          rk[sub] = decode_e2m1x8_kv_u4(pk, sc, a.k_gs_x256);
        }
      } else {
        const half* kp0 = a.kc + static_cast<int64_t>(page) * a.sk_block +
                          static_cast<int64_t>(off0) * a.sk_tok + c8;
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
          rk[sub] = __ldg(reinterpret_cast<const uint4*>(kp0 + sub * a.sk_tok));
        }
      }
    } else {
#pragma unroll
      for (int sub = 0; sub < 4; ++sub) rk[sub] = make_uint4(0, 0, 0, 0);
    }
  };
  auto load_v = [&](int32_t blk, int page, uint4(&rv)[4]) {
    if (page >= 0) {
      const int tok0 = blk * 4;
      const int off0 = pow2_bs ? (tok0 & bs_mask) : (tok0 % a.BS);
      if constexpr (IsNvFp4) {
        const uint8_t* dp0 = a.vd_u8 + static_cast<int64_t>(page) * a.sv_block +
                             static_cast<int64_t>(off0) * a.sv_tok +
                             (lane << 2);
        const uint8_t* sp0 =
            a.vs_u8 + static_cast<int64_t>(page) * a.svs_block +
            static_cast<int64_t>(off0) * a.svs_tok + (lane >> 1);
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
          const uint32_t pk =
              __ldg(reinterpret_cast<const uint32_t*>(dp0 + sub * a.sv_tok));
          const uint8_t sc = __ldg(sp0 + sub * a.svs_tok);
          rv[sub] = decode_e2m1x8_kv_u4(pk, sc, a.v_gs_x256);
        }
      } else {
        const half* vp0 = a.vc + static_cast<int64_t>(page) * a.sv_block +
                          static_cast<int64_t>(off0) * a.sv_tok + c8;
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
          rv[sub] = __ldg(reinterpret_cast<const uint4*>(vp0 + sub * a.sv_tok));
        }
      }
    } else {
#pragma unroll
      for (int sub = 0; sub < 4; ++sub) rv[sub] = make_uint4(0, 0, 0, 0);
    }
  };

  // Overlapped prologue:
  // 1) Immediately resolve tile 0 (u0 + warp) and issue cold-HBM K + V loads.
  int32_t cur_blk = -1;
  uint8_t cur_msk = 0;
  int cur_page = -1;
  if (u0 + warp < u1) {
    const int32_t blk = __ldg(u_blocks_req + u0 + warp);
    const uint8_t msk = __ldg(u_mask_req + u0 + warp);
    const int page = resolve_page(blk);
    if (page >= 0) {
      cur_blk = blk;
      cur_msk = msk;
      cur_page = page;
    }
  }
  uint4 rk_reg[4], rv_reg[4];
  load_k(cur_blk, cur_page, rk_reg);
  load_v(cur_blk, cur_page, rv_reg);

  // 2) While tile-0 K+V are in flight, load Q into registers, load causal
  //    limits, and pre-resolve tiles 1..32 into SMEM.
  uint4 q0 = make_uint4(0, 0, 0, 0), q1 = make_uint4(0, 0, 0, 0);
  uint4 q2 = make_uint4(0, 0, 0, 0), q3 = make_uint4(0, 0, 0, 0);
  if (in_quad < nt) {
    const half* qp =
        a.q + (req_row0 + in_quad) * a.sq_row + qh * a.sq_head + d_off;
    if ((reinterpret_cast<uintptr_t>(qp) & 15u) == 0) {
      q0 = __ldg(reinterpret_cast<const uint4*>(qp + 0));
      q1 = __ldg(reinterpret_cast<const uint4*>(qp + 8));
      q2 = __ldg(reinterpret_cast<const uint4*>(qp + 16));
      q3 = __ldg(reinterpret_cast<const uint4*>(qp + 24));
    } else {
      uint4* q_arr[4] = {&q0, &q1, &q2, &q3};
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        half* dst = reinterpret_cast<half*>(q_arr[c]);
#pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = __ldg(qp + c * 8 + j);
      }
    }
  }
  const int my_lim = (warp < nt) ? get_pos(a, req_row0 + warp) : -1;
  if (use_pre && tid < kPreMetaCap) {
    if (tid < rem_u) {
      const int32_t blk = __ldg(u_blocks_req + u0 + 8 + tid);
      const uint8_t msk = __ldg(u_mask_req + u0 + 8 + tid);
      const int page = resolve_page(blk);
      if (page >= 0) {
        sm.pre_blk[tid] = blk;
        sm.pre_page[tid] = page;
        sm.pre_msk[tid] = msk;
      } else {
        sm.pre_blk[tid] = -1;
        sm.pre_page[tid] = -1;
        sm.pre_msk[tid] = 0;
      }
    } else {
      sm.pre_blk[tid] = -1;
      sm.pre_page[tid] = -1;
      sm.pre_msk[tid] = 0;
    }
  }

  // 3) Commit tile-0 K to SMEM + single prologue sync.
#pragma unroll
  for (int sub = 0; sub < 4; ++sub) {
    *reinterpret_cast<uint4*>(&sm.kvs[warp * 4 + sub][c8]) = rk_reg[sub];
  }
  if (lane == 0) {
    sm.tile_blk[warp] = cur_blk;
    sm.tile_mask[warp] = cur_msk;
  }
  __syncthreads();

  auto get_next_block_info = [&](int rel_u, int32_t& blk_out, uint8_t& msk_out,
                                 int& page_out) {
    if (use_pre) {
      const int p_idx = rel_u - 8;
      blk_out = sm.pre_blk[p_idx];
      page_out = sm.pre_page[p_idx];
      msk_out = sm.pre_msk[p_idx];
    } else {
      const int u = u0 + rel_u;
      if (u < u1) {
        const int32_t blk = __ldg(u_blocks_req + u);
        const uint8_t msk = __ldg(u_mask_req + u);
        const int page = resolve_page(blk);
        if (page >= 0) {
          blk_out = blk;
          page_out = page;
          msk_out = msk;
          return;
        }
      }
      blk_out = -1;
      page_out = -1;
      msk_out = 0;
    }
  };

  float m_my = -1.0e20f;
  float l_my = 0.0f;
  float o_acc0[8] = {}, o_acc1[8] = {};
  const int k_row = quad * 8 + in_quad;
  const int r_even = ((lane & 16) >> 2) + (lane & 1);
  const int v_col0 = d_off + (quad & 1) * 8 + ((lane & 16) >> 2);
  const int v_col1 = v_col0 + 16;
  const int kt_half = (quad >> 1) * 16;
  const int v_k_sub = lane & 3;

  for (int rel = 0; rel < n_u; rel += 8) {
    const bool has_next = (rel + 8 < n_u);

    // Phase 1: Pure register-Q @ SMEM-K^T via Volta HMMA (8 warps across
    // D=256).
    const uint4 bk0 =
        *reinterpret_cast<const uint4*>(&sm.kvs[k_row][d_off + 0]);
    const uint4 bk1 =
        *reinterpret_cast<const uint4*>(&sm.kvs[k_row][d_off + 8]);
    const uint4 bk2 =
        *reinterpret_cast<const uint4*>(&sm.kvs[k_row][d_off + 16]);
    const uint4 bk3 =
        *reinterpret_cast<const uint4*>(&sm.kvs[k_row][d_off + 24]);
    float s_acc[8] = {};
    mma_rc(s_acc, q0.x, q0.y, bk0.x, bk0.y);
    mma_rc(s_acc, q0.z, q0.w, bk0.z, bk0.w);
    mma_rc(s_acc, q1.x, q1.y, bk1.x, bk1.y);
    mma_rc(s_acc, q1.z, q1.w, bk1.z, bk1.w);
    mma_rc(s_acc, q2.x, q2.y, bk2.x, bk2.y);
    mma_rc(s_acc, q2.z, q2.w, bk2.z, bk2.w);
    mma_rc(s_acc, q3.x, q3.y, bk3.x, bk3.y);
    mma_rc(s_acc, q3.z, q3.w, bk3.z, bk3.w);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = (i & 2) + ((lane & 16) >> 2) + (lane & 1);
      const int c = quad * 8 + ((i & 1) | (lane & 2) | (i & 4));
      sm.ss[warp][r][c] = s_acc[i];
    }
    __syncthreads();

    // Commit current V to SMEM + immediately prefetch next tile's K then V.
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      *reinterpret_cast<uint4*>(&sm.kvs[warp * 4 + sub][c8]) = rv_reg[sub];
    }
    int32_t next_blk = -1;
    uint8_t next_msk = 0;
    int next_page = -1;
    if (has_next) {
      get_next_block_info(rel + 8 + warp, next_blk, next_msk, next_page);
      load_k(next_blk, next_page, rk_reg);
      load_v(next_blk, next_page, rv_reg);
    }

    // Phase 2: 1-row-per-warp online softmax (skip empty rows in this tile).
    const int blk_in_tile = lane >> 2;
    const int blk_id = sm.tile_blk[blk_in_tile];
    const uint8_t bmsk = sm.tile_mask[blk_in_tile];
    const int tok = blk_id * 4 + (lane & 3);
    const bool ok = (warp < nt) && (blk_id >= 0) && (tok < seq_len) &&
                    (tok <= my_lim) && (((bmsk >> warp) & 1u) != 0u);
    if (__any_sync(0xffffffffu, ok)) {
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
      const float m_old = m_my;
      const float m_new = fmaxf(m_old, mx);
      const float p_val =
          (ok && m_new > -1.0e19f) ? device_qsa::fast_exp2(sc - m_new) : 0.f;
      sm.ps[warp][lane] = __float2half_rn(p_val);
      float sum_p = p_val;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        sum_p += __shfl_xor_sync(0xffffffffu, sum_p, o);
      }
      const float alpha = (m_old > -1.0e19f && m_new > -1.0e19f)
                              ? device_qsa::fast_exp2(m_old - m_new)
                              : 0.f;
      l_my = l_my * alpha + sum_p;
      m_my = m_new;
      if (lane == 0) sm.al_r[warp] = alpha;
    } else {
      sm.ps[warp][lane] = __float2half_rn(0.f);
      if (lane == 0) sm.al_r[warp] = 1.f;
    }
    __syncthreads();

    // Phase 3: Rescale + P @ V via Volta HMMA.
    if (rel > 0) {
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
      mma_rr(o_acc0, pa.x, pa.y, vb0.x, vb0.y);
      mma_rr(o_acc1, pa.x, pa.y, vb1.x, vb1.y);
    }

    if (has_next) {
      __syncthreads();
#pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        *reinterpret_cast<uint4*>(&sm.kvs[warp * 4 + sub][c8]) = rk_reg[sub];
      }
      if (lane == 0) {
        sm.tile_blk[warp] = next_blk;
        sm.tile_mask[warp] = next_msk;
      }
      __syncthreads();
    }
  }

  // Epilogue: reduce across the two K-halves (quad 0+2, 1+3) and scatter to
  // sm.os.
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

  if (active_splits == 1) {
    if (warp < nt) {
      const float inv_l = (l_my > 0.f) ? (1.f / fmaxf(l_my, 1.0e-20f)) : 0.f;
      const float4 v0 = *reinterpret_cast<const float4*>(&sm.os[warp][c8]);
      const float4 v1 = *reinterpret_cast<const float4*>(&sm.os[warp][c8 + 4]);
      write_gated_out4(a, req_row0 + warp, qh, c8, v0, inv_l);
      write_gated_out4(a, req_row0 + warp, qh, c8 + 4, v1, inv_l);
    }
    return;
  }

  // Write contiguous [head_group][r][split][D] normalized FP16 split outputs
  // (skip l==0).
  constexpr int max_r = 8;
  half* ws_o_h = reinterpret_cast<half*>(a.ws_o);
  if (warp < nt) {
    if (lane == 0) {
      float2* bml = reinterpret_cast<float2*>(a.ws_ml) +
                    (static_cast<int64_t>(head_group) * max_r + warp) * a.S;
      stcg_f2(bml + split, make_float2(m_my, l_my));
    }
    if (l_my > 0.f) {
      const float inv_l = 1.f / fmaxf(l_my, 1.0e-20f);
      const float4 v0 = *reinterpret_cast<const float4*>(&sm.os[warp][c8]);
      const float4 v1 = *reinterpret_cast<const float4*>(&sm.os[warp][c8 + 4]);
      const half2 h0 = __floats2half2_rn(v0.x * inv_l, v0.y * inv_l);
      const half2 h1 = __floats2half2_rn(v0.z * inv_l, v0.w * inv_l);
      const half2 h2 = __floats2half2_rn(v1.x * inv_l, v1.y * inv_l);
      const half2 h3 = __floats2half2_rn(v1.z * inv_l, v1.w * inv_l);
      const uint4 pack = make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                                    *reinterpret_cast<const uint32_t*>(&h1),
                                    *reinterpret_cast<const uint32_t*>(&h2),
                                    *reinterpret_cast<const uint32_t*>(&h3));
      half* wo_row =
          ws_o_h +
          ((static_cast<int64_t>(head_group) * max_r + warp) * a.S + split) * D;
      stcg_u4(reinterpret_cast<uint4*>(wo_row + c8), pack);
    }
  }
  __syncthreads();

  const int total_jobs = nt * 2;  // 2 half-D (128-dim) jobs per row
  const int merge_ctas = min(total_jobs, active_splits);
  if constexpr (CoopMerge) {
    if (tid == 0) {
      __threadfence();
      unsigned cur_ep, prev;
      asm volatile(
          "ld.acquire.gpu.global.u32 %0, [%2];\n\t"
          "atom.acq_rel.gpu.global.add.u32 %1, [%3], 1;"
          : "=r"(cur_ep), "=r"(prev)
          : "l"(&g_tc_bar_epoch[head_group]), "l"(&g_tc_bar_arr[head_group])
          : "memory");
      if (prev == static_cast<unsigned>(active_splits - 1)) {
        asm volatile(
            "st.global.cg.u32 [%0], 0;\n\t"
            "st.release.gpu.global.u32 [%1], %2;"
            :
            : "l"(&g_tc_bar_arr[head_group]), "l"(&g_tc_bar_epoch[head_group]),
              "r"(cur_ep + 1u)
            : "memory");
        sm.s_go = (split < merge_ctas);
      } else if (split < merge_ctas) {
        const long long t_start = clock64();
        unsigned ep_now;
        do {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                       : "=r"(ep_now)
                       : "l"(&g_tc_bar_epoch[head_group])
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

    const int sg = tid >> 4;
    const int col8 = (tid & 15) << 3;
    for (int job = split; job < total_jobs; job += merge_ctas) {
      const int r = job >> 1;
      const int half_d = (job & 1) * 128;
      if (warp == 0) {
        const float2* bml =
            reinterpret_cast<const float2*>(a.ws_ml) +
            (static_cast<int64_t>(head_group) * max_r + r) * a.S;
        float M = -1.0e30f;
        float2 ml_c[3];
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          const int s = lane + k * 32;
          ml_c[k] = (s < active_splits) ? ldcg_f2(bml + s)
                                        : make_float2(-1.0e30f, 0.f);
          if (ml_c[k].y > 0.f) M = fmaxf(M, ml_c[k].x);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
        }
        float den = 0.f;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          const int s = lane + k * 32;
          if (s < active_splits) {
            const float w =
                (ml_c[k].y > 0.f)
                    ? (device_qsa::fast_exp2(ml_c[k].x - M) * ml_c[k].y)
                    : 0.f;
            sm.cw[s] = w;
            den += w;
          }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          den += __shfl_xor_sync(0xffffffffu, den, o);
        }
        if (lane == 0) {
          const float v_mul = IsNvFp4 ? 16.0f : 1.0f;
          sm.c_inv_den = den > 0.f ? (v_mul / fmaxf(den, 1.0e-20f)) : 0.f;
        }
      }
      __syncthreads();

      const uint4* row_u4 = reinterpret_cast<const uint4*>(
          ws_o_h + (static_cast<int64_t>(head_group) * max_r + r) * a.S * D +
          half_d + col8);
      float acc[8] = {};
      for (int s = sg; s < active_splits; s += 16) {
        const float w = sm.cw[s];
        if (w == 0.f) continue;
        const uint4 pk = ldcg_u4(row_u4 + s * 32);
        const float2 f0 =
            __half22float2(*reinterpret_cast<const half2*>(&pk.x));
        const float2 f1 =
            __half22float2(*reinterpret_cast<const half2*>(&pk.y));
        const float2 f2 =
            __half22float2(*reinterpret_cast<const half2*>(&pk.z));
        const float2 f3 =
            __half22float2(*reinterpret_cast<const half2*>(&pk.w));
        acc[0] = fmaf(w, f0.x, acc[0]);
        acc[1] = fmaf(w, f0.y, acc[1]);
        acc[2] = fmaf(w, f1.x, acc[2]);
        acc[3] = fmaf(w, f1.y, acc[3]);
        acc[4] = fmaf(w, f2.x, acc[4]);
        acc[5] = fmaf(w, f2.y, acc[5]);
        acc[6] = fmaf(w, f3.x, acc[6]);
        acc[7] = fmaf(w, f3.y, acc[7]);
      }
      *reinterpret_cast<float4*>(&sm.red_buf[sg][col8]) =
          make_float4(acc[0], acc[1], acc[2], acc[3]);
      *reinterpret_cast<float4*>(&sm.red_buf[sg][col8 + 4]) =
          make_float4(acc[4], acc[5], acc[6], acc[7]);
      __syncthreads();

      if (warp == 0) {
        const int c4 = lane << 2;
        float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int g = 0; g < 16; ++g) {
          const float4 v = *reinterpret_cast<const float4*>(&sm.red_buf[g][c4]);
          sum.x += v.x;
          sum.y += v.y;
          sum.z += v.z;
          sum.w += v.w;
        }
        write_gated_out4(a, req_row0 + r, qh, half_d + c4, sum, sm.c_inv_den);
      }
      if (job + merge_ctas < total_jobs) __syncthreads();
    }
    return;
  }

  // Lock-free last-CTA merge fallback (!CoopMerge).
  if (tid == 0) {
    __threadfence();
    unsigned prev;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(prev)
                 : "l"(&g_tc_done[head_group])
                 : "memory");
    const bool last = (prev == static_cast<unsigned>(active_splits - 1));
    sm.s_go = last;
    if (last) {
      asm volatile("st.global.cg.u32 [%0], 0;"
                   :
                   : "l"(&g_tc_done[head_group])
                   : "memory");
    }
  }
  __syncthreads();
  if (!sm.s_go) return;

  if (warp < nt) {
    const float2* bml = reinterpret_cast<const float2*>(a.ws_ml) +
                        (static_cast<int64_t>(head_group) * max_r + warp) * a.S;
    float M = -1.0e30f;
    for (int s = lane; s < active_splits; s += 32) {
      const float2 ml = ldcg_f2(bml + s);
      if (ml.y > 0.f) M = fmaxf(M, ml.x);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
    }
    float den = 0.f;
    for (int s = lane; s < active_splits; s += 32) {
      const float2 ml = ldcg_f2(bml + s);
      if (ml.y > 0.f) den += device_qsa::fast_exp2(ml.x - M) * ml.y;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      den += __shfl_xor_sync(0xffffffffu, den, o);
    }
    const float v_mul = IsNvFp4 ? 16.0f : 1.0f;
    const float inv_den = den > 0.f ? (v_mul / fmaxf(den, 1.0e-20f)) : 0.f;

    const uint4* base_u4 = reinterpret_cast<const uint4*>(
        ws_o_h + (static_cast<int64_t>(head_group) * max_r + warp) * a.S * D +
        c8);
    float4 acc0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 acc1 = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int s = 0; s < active_splits; ++s) {
      const float2 ml = ldcg_f2(bml + s);
      const float w0 =
          (ml.y > 0.f) ? (device_qsa::fast_exp2(ml.x - M) * ml.y) : 0.f;
      if (w0 == 0.f) continue;
      const uint4 pk = ldcg_u4(base_u4 + s * 32);
      const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&pk.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&pk.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&pk.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&pk.w));
      acc0.x = fmaf(w0, f0.x, acc0.x);
      acc0.y = fmaf(w0, f0.y, acc0.y);
      acc0.z = fmaf(w0, f1.x, acc0.z);
      acc0.w = fmaf(w0, f1.y, acc0.w);
      acc1.x = fmaf(w0, f2.x, acc1.x);
      acc1.y = fmaf(w0, f2.y, acc1.y);
      acc1.z = fmaf(w0, f3.x, acc1.z);
      acc1.w = fmaf(w0, f3.y, acc1.w);
    }
    write_gated_out4(a, req_row0 + warp, qh, c8, acc0, inv_den);
    write_gated_out4(a, req_row0 + warp, qh, c8 + 4, acc1, inv_den);
  }
}

void run_sparse_m8_w8_nvfp4_out(
    torch::Tensor q, torch::Tensor k_data, torch::Tensor v_data,
    torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor u_blocks,
    torch::Tensor u_mask, torch::Tensor u_count, torch::Tensor block_table,
    torch::Tensor positions, torch::Tensor lengths, torch::Tensor out,
    std::optional<torch::Tensor> gate, torch::Tensor ws_o, torch::Tensor ws_ml,
    double k_global_scale, double v_global_scale, int64_t splits) {
  const c10::cuda::CUDAGuard guard(q.device());
  const int M = static_cast<int>(q.size(0));
  const int HQ = static_cast<int>(q.size(1));
  const int B = static_cast<int>(block_table.size(0));
  TORCH_CHECK(k_data.scalar_type() == at::kByte &&
              v_data.scalar_type() == at::kByte && k_data.size(2) == 1 &&
              k_data.size(3) == 128 && k_scale.scalar_type() == at::kByte &&
              k_scale.size(3) == 16);
  const int64_t u_stride =
      (u_blocks.dim() == 2) ? u_blocks.size(1) : kDefaultUnionStride;
  static int max_nv4_coop_ctas[16] = {};
  const int dev = q.device().index();
  if (dev >= 0 && dev < 16 && max_nv4_coop_ctas[dev] == 0) {
    const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    cudaFuncSetAttribute(qsa_sparse_m8_h1_tc_kernel<true, true>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, 50);
    cudaFuncSetAttribute(qsa_sparse_m8_h1_tc_kernel<false, true>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, 50);
    int ctas_per_sm = 1;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &ctas_per_sm, qsa_sparse_m8_h1_tc_kernel<true, true>, 256, 0);
    max_nv4_coop_ctas[dev] = std::max(1, ctas_per_sm) * sms;
  }
  const int coop_cap = (dev >= 0 && dev < 16) ? max_nv4_coop_ctas[dev] : 80;
  const int total_head_groups = B * HQ;
  const int eff_splits =
      (total_head_groups <= coop_cap)
          ? std::min(static_cast<int>(splits),
                     std::max(1, coop_cap / total_head_groups))
          : static_cast<int>(splits);

  Args a{};
  a.q = reinterpret_cast<const half*>(q.data_ptr());
  a.kd_u8 = k_data.data_ptr<uint8_t>();
  a.vd_u8 = v_data.data_ptr<uint8_t>();
  a.ks_u8 = k_scale.data_ptr<uint8_t>();
  a.vs_u8 = v_scale.data_ptr<uint8_t>();
  a.u_blocks = u_blocks.data_ptr<int32_t>();
  a.u_mask = u_mask.data_ptr<uint8_t>();
  a.u_count = u_count.data_ptr<int32_t>();
  a.block_table = block_table.data_ptr<int32_t>();
  if (positions.scalar_type() == at::kLong) {
    a.pos64 = positions.data_ptr<int64_t>();
  } else {
    a.pos32 = positions.data_ptr<int32_t>();
  }
  a.lengths = lengths.data_ptr<int32_t>();
  a.out = reinterpret_cast<half*>(out.data_ptr());
  a.gate = gate ? reinterpret_cast<const half*>(gate->data_ptr()) : nullptr;
  a.ws_o = reinterpret_cast<float*>(ws_o.data_ptr());
  a.ws_ml = ws_ml.data_ptr<float>();
  a.sq_row = q.stride(0);
  a.sq_head = q.stride(1);
  a.sk_block = k_data.stride(0);
  a.sk_tok = k_data.stride(1);
  a.sv_block = v_data.stride(0);
  a.sv_tok = v_data.stride(1);
  a.sks_block = k_scale.stride(0);
  a.sks_tok = k_scale.stride(1);
  a.svs_block = v_scale.stride(0);
  a.svs_tok = v_scale.stride(1);
  a.so_row = out.stride(0);
  a.so_head = out.stride(1);
  if (gate) {
    a.sg_row = gate->stride(0);
    a.sg_head = gate->stride(1);
  }
  a.sbt_req = block_table.stride(0);
  a.u_stride = u_stride;
  a.M = M;
  a.B = B;
  a.M_per_req = M / B;
  a.HQ = HQ;
  a.BS = static_cast<int>(k_data.size(1));
  a.num_blocks = static_cast<int>(k_data.size(0));
  a.table_width = static_cast<int>(block_table.size(1));
  a.S = eff_splits;
  a.k_gs_x256 = static_cast<float>(k_global_scale * 256.0);
  a.v_gs_x256 = static_cast<float>(v_global_scale * 256.0);
  a.scale_log2 = (16.0f / sqrtf(static_cast<float>(D))) * 1.4426950408889634f;

  const bool coop = (total_head_groups * eff_splits <= coop_cap);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (coop) {
    qsa_sparse_m8_h1_tc_kernel<true, true>
        <<<dim3(HQ, eff_splits, B), 256, 0, stream>>>(a);
  } else {
    qsa_sparse_m8_h1_tc_kernel<false, true>
        <<<dim3(HQ, eff_splits, B), 256, 0, stream>>>(a);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void run_sparse_m8_w8_out(torch::Tensor q, torch::Tensor k_cache,
                          torch::Tensor v_cache, torch::Tensor u_blocks,
                          torch::Tensor u_mask, torch::Tensor u_count,
                          torch::Tensor block_table, torch::Tensor positions,
                          torch::Tensor lengths, torch::Tensor out,
                          std::optional<torch::Tensor> gate, torch::Tensor ws_o,
                          torch::Tensor ws_ml, int64_t splits) {
  const c10::cuda::CUDAGuard guard(q.device());
  const int M = static_cast<int>(q.size(0));
  const int HQ = static_cast<int>(q.size(1));
  const int B =
      static_cast<int>(block_table.dim() == 2 ? block_table.size(0) : 0);
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kHalf && q.dim() == 3 &&
                  B >= 1 && B <= kMaxReqs && M >= B && (M % B) == 0 &&
                  (M / B) <= 8 && HQ >= 1 && HQ <= kMaxHeads &&
                  q.size(2) == D && q.stride(2) == 1,
              "run_sparse_m8_w8 requires FP16 Q [B*M_req, 1..32, 256], B=1..8");
  TORCH_CHECK(
      k_cache.is_cuda() && v_cache.is_cuda() &&
          k_cache.scalar_type() == at::kHalf &&
          v_cache.scalar_type() == at::kHalf && k_cache.dim() == 4 &&
          v_cache.dim() == 4 && k_cache.sizes() == v_cache.sizes() &&
          k_cache.size(2) == 1 && k_cache.size(3) == D &&
          (k_cache.size(1) % 4) == 0 && k_cache.stride(3) == 1 &&
          v_cache.stride(3) == 1,
      "run_sparse_m8_w8 requires FP16 KV cache with page_size % 4 == 0");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(k_cache.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(v_cache.data_ptr()) % 16 == 0 &&
                  k_cache.stride(0) % 8 == 0 && k_cache.stride(1) % 8 == 0 &&
                  v_cache.stride(0) % 8 == 0 && v_cache.stride(1) % 8 == 0,
              "run_sparse_m8_w8 requires 16B aligned KV cache");
  const int64_t u_stride =
      (u_blocks.dim() == 2) ? u_blocks.size(1) : kDefaultUnionStride;
  TORCH_CHECK(
      u_blocks.is_cuda() && u_blocks.scalar_type() == at::kInt &&
          u_blocks.is_contiguous() && u_mask.is_cuda() &&
          u_mask.scalar_type() == at::kByte && u_mask.is_contiguous() &&
          u_count.is_cuda() && u_count.scalar_type() == at::kInt &&
          u_count.is_contiguous() && u_count.numel() >= B &&
          (B == 1 || (u_stride >= 1 && u_blocks.numel() >= B * u_stride &&
                      u_mask.numel() >= B * u_stride)),
      "run_sparse_m8_w8 invalid block union inputs");
  TORCH_CHECK(block_table.is_cuda() && block_table.scalar_type() == at::kInt &&
                  block_table.dim() == 2 && block_table.stride(1) == 1 &&
                  lengths.is_cuda() && lengths.scalar_type() == at::kInt &&
                  lengths.is_contiguous() && lengths.numel() >= B &&
                  positions.is_cuda() && positions.is_contiguous() &&
                  positions.numel() >= M &&
                  (positions.scalar_type() == at::kLong ||
                   positions.scalar_type() == at::kInt),
              "run_sparse_m8_w8 invalid metadata");
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kHalf &&
                  out.sizes() == q.sizes() && out.stride(2) == 1,
              "run_sparse_m8_w8 invalid output");
  if (gate) {
    TORCH_CHECK(gate->is_cuda() && gate->scalar_type() == at::kHalf &&
                    gate->sizes() == q.sizes() && gate->stride(2) == 1,
                "run_sparse_m8_w8 invalid gate");
  }
  TORCH_CHECK(splits >= 1 && splits <= kMaxSplits, "run_sparse_m8_w8 splits");

  static int max_tc_coop_ctas[16] = {};
  const int dev = q.device().index();
  if (dev >= 0 && dev < 16 && max_tc_coop_ctas[dev] == 0) {
    const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    // 28.3 KB SMEM -> at 50% carveout (64 KB SMEM / 64 KB L1), 2 CTAs/SM fit
    // on V100 (160 resident CTAs = HQ * eff_splits * B single-wave!).
    cudaFuncSetAttribute(qsa_sparse_m8_h1_tc_kernel<true>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, 50);
    cudaFuncSetAttribute(qsa_sparse_m8_h1_tc_kernel<false>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, 50);
    int ctas_per_sm = 1;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &ctas_per_sm, qsa_sparse_m8_h1_tc_kernel<true>, 256, 0);
    max_tc_coop_ctas[dev] = std::max(1, ctas_per_sm) * sms;
  }
  const int coop_cap = (dev >= 0 && dev < 16) ? max_tc_coop_ctas[dev] : 80;
  const int total_head_groups = B * HQ;
  const int eff_splits =
      (total_head_groups <= coop_cap)
          ? std::min(static_cast<int>(splits),
                     std::max(1, coop_cap / total_head_groups))
          : static_cast<int>(splits);

  TORCH_CHECK(ws_o.is_cuda() &&
                  (ws_o.scalar_type() == at::kHalf ||
                   ws_o.scalar_type() == at::kFloat) &&
                  ws_o.is_contiguous() &&
                  ws_o.numel() * ws_o.element_size() >=
                      static_cast<int64_t>(total_head_groups) * eff_splits * 8 *
                          D * 2 &&
                  ws_ml.is_cuda() && ws_ml.scalar_type() == at::kFloat &&
                  ws_ml.is_contiguous() &&
                  ws_ml.numel() >= static_cast<int64_t>(total_head_groups) * 8 *
                                       eff_splits * 2,
              "run_sparse_m8_w8 workspace too small");

  Args a{};
  a.q = reinterpret_cast<const half*>(q.data_ptr());
  a.kc = reinterpret_cast<const half*>(k_cache.data_ptr());
  a.vc = reinterpret_cast<const half*>(v_cache.data_ptr());
  a.u_blocks = u_blocks.data_ptr<int32_t>();
  a.u_mask = u_mask.data_ptr<uint8_t>();
  a.u_count = u_count.data_ptr<int32_t>();
  a.block_table = block_table.data_ptr<int32_t>();
  if (positions.scalar_type() == at::kLong) {
    a.pos32 = nullptr;
    a.pos64 = positions.data_ptr<int64_t>();
  } else {
    a.pos32 = positions.data_ptr<int32_t>();
    a.pos64 = nullptr;
  }
  a.lengths = lengths.data_ptr<int32_t>();
  a.out = reinterpret_cast<half*>(out.data_ptr());
  a.gate = gate ? reinterpret_cast<const half*>(gate->data_ptr()) : nullptr;
  a.ws_o = reinterpret_cast<float*>(ws_o.data_ptr());
  a.ws_ml = ws_ml.data_ptr<float>();
  a.sq_row = q.stride(0);
  a.sq_head = q.stride(1);
  a.sk_block = k_cache.stride(0);
  a.sk_tok = k_cache.stride(1);
  a.sv_block = v_cache.stride(0);
  a.sv_tok = v_cache.stride(1);
  a.so_row = out.stride(0);
  a.so_head = out.stride(1);
  if (gate) {
    a.sg_row = gate->stride(0);
    a.sg_head = gate->stride(1);
  }
  a.sbt_req = block_table.stride(0);
  a.u_stride = u_stride;
  a.M = M;
  a.B = B;
  a.M_per_req = M / B;
  a.HQ = HQ;
  a.BS = static_cast<int>(k_cache.size(1));
  a.num_blocks = static_cast<int>(k_cache.size(0));
  a.table_width = static_cast<int>(block_table.size(1));
  a.S = eff_splits;
  a.scale_log2 = (1.0f / sqrtf(static_cast<float>(D))) * 1.4426950408889634f;

  const bool coop = (total_head_groups * eff_splits <= coop_cap);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (coop) {
    qsa_sparse_m8_h1_tc_kernel<true>
        <<<dim3(HQ, eff_splits, B), 256, 0, stream>>>(a);
  } else {
    qsa_sparse_m8_h1_tc_kernel<false>
        <<<dim3(HQ, eff_splits, B), 256, 0, stream>>>(a);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace sparse_m8

TORCH_LIBRARY(vllm_sm70_qsa_device, m) {
  m.def(
      "stage_host_run(Tensor history, Tensor scales, Tensor(a!) out, "
      "Tensor(b!) out_scales, int source_page, int target_page, int pages) "
      "-> bool");
  m.impl("stage_host_run", torch::kCUDA, &stage_host_run);
  m.def(
      "run(Tensor q, Tensor history, Tensor scales, Tensor indices, Tensor "
      "table, Tensor requests, Tensor positions, Tensor lengths, Tensor(a!) "
      "out, Tensor? gate, Tensor(b!) partial, Tensor(c!) state, "
      "Tensor(d!)? lse=None) -> ()");
  m.impl("run", torch::kCUDA,
         [](torch::Tensor q, torch::Tensor history, torch::Tensor scales,
            torch::Tensor indices, torch::Tensor table, torch::Tensor requests,
            torch::Tensor positions, torch::Tensor lengths, torch::Tensor out,
            std::optional<torch::Tensor> gate, torch::Tensor partial,
            torch::Tensor state, std::optional<torch::Tensor> lse) {
           device_qsa_out(q, history, scales, indices, table, requests,
                          positions, lengths, out, gate, partial, state,
                          std::nullopt, std::nullopt, 1, false, 0, std::nullopt,
                          false, std::nullopt, std::nullopt, std::nullopt,
                          std::nullopt, lse);
         });
  // Prefill over device (staged) history: every row in `step`-row tiles that
  // reuse one partial/state workspace, launched from C++ instead of a Python
  // loop. Same kernels and arithmetic as `run` on each tile.
  m.def(
      "run_tiled(Tensor q, Tensor history, Tensor scales, Tensor indices, "
      "Tensor table, Tensor requests, Tensor positions, Tensor lengths, "
      "Tensor(a!) out, Tensor? gate, Tensor(b!) partial, Tensor(c!) state, "
      "int step, int tiles=1, Tensor(d!)? lse=None) -> ()");
  m.impl("run_tiled", torch::kCUDA,
         [](torch::Tensor q, torch::Tensor history, torch::Tensor scales,
            torch::Tensor indices, torch::Tensor table, torch::Tensor requests,
            torch::Tensor positions, torch::Tensor lengths, torch::Tensor out,
            std::optional<torch::Tensor> gate, torch::Tensor partial,
            torch::Tensor state, int64_t step, int64_t tiles,
            std::optional<torch::Tensor> lse) {
           TORCH_CHECK(step > 0 && step <= 64);
           const int64_t rows = q.size(0);
           TORCH_CHECK(indices.size(0) == rows && requests.size(0) == rows &&
                       positions.size(0) == rows && out.size(0) == rows &&
                       (!gate || gate->size(0) == rows) &&
                       (!lse || lse->size(0) == rows));
           for (int64_t start = 0; start < rows; start += step) {
             const int64_t n = std::min(step, rows - start);
             std::optional<torch::Tensor> g;
             if (gate) g = gate->narrow(0, start, n);
             std::optional<torch::Tensor> l;
             if (lse) l = lse->narrow(0, start, n);
             device_qsa_out(q.narrow(0, start, n), history, scales,
                            indices.narrow(0, start, n), table,
                            requests.narrow(0, start, n),
                            positions.narrow(0, start, n), lengths,
                            out.narrow(0, start, n), g, partial, state,
                            std::nullopt, std::nullopt, tiles, true, 0,
                            std::nullopt, false, std::nullopt, std::nullopt,
                            std::nullopt, std::nullopt, l);
           }
         });
  // Prefill over staged E4M3 history: one CTA per row over all of its keys,
  // gated output written directly (no workspace, no merge).
  m.def(
      "run_rows(Tensor q, Tensor history, Tensor scales, Tensor indices, "
      "Tensor table, Tensor requests, Tensor positions, Tensor lengths, "
      "Tensor(a!) out, Tensor? gate, int occupancy=3, "
      "Tensor(b!)? lse=None) -> ()");
  m.impl("run_rows", torch::kCUDA,
         [](torch::Tensor q, torch::Tensor history, torch::Tensor scales,
            torch::Tensor indices, torch::Tensor table, torch::Tensor requests,
            torch::Tensor positions, torch::Tensor lengths, torch::Tensor out,
            std::optional<torch::Tensor> gate, int64_t occupancy,
            std::optional<torch::Tensor> lse) {
           const auto empty = at::empty({0}, q.options().dtype(at::kFloat));
           device_qsa_out(q, history, scales, indices, table, requests,
                          positions, lengths, out, gate, empty, empty,
                          std::nullopt, std::nullopt, 1, true, occupancy,
                          std::nullopt, false, std::nullopt, std::nullopt,
                          std::nullopt, std::nullopt, lse);
         });
  // One window of a staged-in-parts history: window-normalized FP32 rows
  // and per-head (max, sum); qsa_merge_windows combines the windows.
  m.def(
      "run_rows_window(Tensor q, Tensor history, Tensor scales, Tensor "
      "indices, "
      "Tensor table, Tensor requests, Tensor positions, Tensor lengths, "
      "Tensor(a!) partial, Tensor(b!) state, int occupancy=12) -> ()");
  m.impl("run_rows_window", torch::kCUDA,
         [](torch::Tensor q, torch::Tensor history, torch::Tensor scales,
            torch::Tensor indices, torch::Tensor table, torch::Tensor requests,
            torch::Tensor positions, torch::Tensor lengths,
            torch::Tensor partial, torch::Tensor state, int64_t occupancy) {
           // Window rows write only partial/state; `q` stands in for out.
           device_qsa_out(q, history, scales, indices, table, requests,
                          positions, lengths, q, std::nullopt, partial, state,
                          std::nullopt, std::nullopt, 1, true, occupancy,
                          std::nullopt, true);
         });
  // run_tiled over one window of a staged-in-parts history (FP16 draft):
  // window-normalized FP32 rows and per-head (max, sum) for
  // qsa_merge_windows instead of the gated output.
  m.def(
      "run_tiled_window(Tensor q, Tensor history, Tensor scales, "
      "Tensor indices, Tensor table, Tensor requests, Tensor positions, "
      "Tensor lengths, Tensor(a!) partial, Tensor(b!) state, "
      "Tensor(c!) window_out, Tensor(d!) window_state, int step, "
      "int tiles=1) -> ()");
  m.impl(
      "run_tiled_window", torch::kCUDA,
      [](torch::Tensor q, torch::Tensor history, torch::Tensor scales,
         torch::Tensor indices, torch::Tensor table, torch::Tensor requests,
         torch::Tensor positions, torch::Tensor lengths, torch::Tensor partial,
         torch::Tensor state, torch::Tensor window_out,
         torch::Tensor window_state, int64_t step, int64_t tiles) {
        TORCH_CHECK(step > 0 && step <= 64);
        const int64_t rows = q.size(0);
        TORCH_CHECK(indices.size(0) == rows && requests.size(0) == rows &&
                    positions.size(0) == rows && window_out.size(0) == rows &&
                    window_state.size(0) == rows);
        for (int64_t start = 0; start < rows; start += step) {
          const int64_t n = std::min(step, rows - start);
          // Window rows write only window_out/state; `q` stands in for out.
          device_qsa_out(
              q.narrow(0, start, n), history, scales,
              indices.narrow(0, start, n), table, requests.narrow(0, start, n),
              positions.narrow(0, start, n), lengths, q.narrow(0, start, n),
              std::nullopt, partial, state, std::nullopt, std::nullopt, tiles,
              true, 0, std::nullopt, false, window_out.narrow(0, start, n),
              window_state.narrow(0, start, n));
        }
      });
  // Host-authoritative history with a protected device hot cache: resolved
  // tokens read the hot copy, the rest read mapped host history directly.
  m.def(
      "run_hot(Tensor q, Tensor history, Tensor scales, Tensor indices, Tensor "
      "table, Tensor requests, Tensor positions, Tensor lengths, Tensor(a!) "
      "out, Tensor? gate, Tensor(b!) partial, Tensor(c!) state, Tensor hot, "
      "Tensor resolved, int tiles=1, Tensor? page_slots=None, "
      "Tensor? tags=None, Tensor(d!)? lse=None) -> ()");
  m.impl(
      "run_hot", torch::kCUDA,
      [](torch::Tensor q, torch::Tensor history, torch::Tensor scales,
         torch::Tensor indices, torch::Tensor table, torch::Tensor requests,
         torch::Tensor positions, torch::Tensor lengths, torch::Tensor out,
         std::optional<torch::Tensor> gate, torch::Tensor partial,
         torch::Tensor state, torch::Tensor hot, torch::Tensor resolved,
         int64_t tiles, std::optional<torch::Tensor> page_slots,
         std::optional<torch::Tensor> tags, std::optional<torch::Tensor> lse) {
        device_qsa_out(q, history, scales, indices, table, requests, positions,
                       lengths, out, gate, partial, state, hot, resolved, tiles,
                       false, 0, std::nullopt, false, std::nullopt,
                       std::nullopt, page_slots, tags, lse);
      });
  m.def(
      "run_hot_fp8(Tensor q, Tensor history, Tensor scales, Tensor indices, "
      "Tensor table, Tensor requests, Tensor positions, Tensor lengths, "
      "Tensor(a!) out, Tensor? gate, Tensor(b!) partial, Tensor(c!) state, "
      "Tensor hot, Tensor resolved, Tensor hot_scales, int tiles=1, "
      "Tensor? page_slots=None, Tensor? tags=None, "
      "Tensor(d!)? lse=None) -> ()");
  m.impl(
      "run_hot_fp8", torch::kCUDA,
      [](torch::Tensor q, torch::Tensor history, torch::Tensor scales,
         torch::Tensor indices, torch::Tensor table, torch::Tensor requests,
         torch::Tensor positions, torch::Tensor lengths, torch::Tensor out,
         std::optional<torch::Tensor> gate, torch::Tensor partial,
         torch::Tensor state, torch::Tensor hot, torch::Tensor resolved,
         torch::Tensor hot_scales, int64_t tiles,
         std::optional<torch::Tensor> page_slots,
         std::optional<torch::Tensor> tags, std::optional<torch::Tensor> lse) {
        device_qsa_out(q, history, scales, indices, table, requests, positions,
                       lengths, out, gate, partial, state, hot, resolved, tiles,
                       false, 0, hot_scales, false, std::nullopt, std::nullopt,
                       page_slots, tags, lse, false);
      });
  m.def(
      "run_hot_fp8_partial(Tensor q, Tensor history, Tensor scales, Tensor "
      "indices, Tensor table, Tensor requests, Tensor positions, Tensor "
      "lengths, Tensor(a!) out, Tensor(b!) partial, Tensor(c!) state, Tensor "
      "hot, Tensor resolved, Tensor hot_scales, int tiles=1, Tensor? "
      "page_slots=None, Tensor? tags=None) -> ()");
  m.impl("run_hot_fp8_partial", torch::kCUDA,
         [](torch::Tensor q, torch::Tensor history, torch::Tensor scales,
            torch::Tensor indices, torch::Tensor table, torch::Tensor requests,
            torch::Tensor positions, torch::Tensor lengths, torch::Tensor out,
            torch::Tensor partial, torch::Tensor state, torch::Tensor hot,
            torch::Tensor resolved, torch::Tensor hot_scales, int64_t tiles,
            std::optional<torch::Tensor> page_slots,
            std::optional<torch::Tensor> tags) {
           device_qsa_out(q, history, scales, indices, table, requests,
                          positions, lengths, out, std::nullopt, partial, state,
                          hot, resolved, tiles, false, 0, hot_scales, false,
                          std::nullopt, std::nullopt, page_slots, tags,
                          std::nullopt, true);
         });
  m.def(
      "prep_write(Tensor qkv, Tensor pos, Tensor cos_sin, Tensor qw, Tensor "
      "kw, "
      "float eps, Tensor(a!) query_out, Tensor(b!) key_out, Tensor slots, "
      "Tensor(c!) history, Tensor(d!) scales, Tensor tags, Tensor page_slots, "
      "Tensor(e!) hot, Tensor(f!)? hot_scales, Tensor(g!) epoch) -> ()");
  m.impl("prep_write", torch::kCUDA, &prep_write_out);
  m.def(
      "prep_write_dcp2_q(Tensor qkv, Tensor pos, Tensor cos_sin, Tensor qw, "
      "Tensor kw, float eps, Tensor(a!) key_out, Tensor slots, Tensor(b!) "
      "history, Tensor(c!) scales, Tensor tags, Tensor page_slots, Tensor(d!) "
      "hot, Tensor(e!)? hot_scales, Tensor(f!) epoch, Tensor(g!) gathered_q, "
      "Tensor logical_pos, Tensor lengths, Tensor(h!) local_positions, "
      "Tensor(i!) local_lengths, int my_buf_ptr, int peer_buf_ptr, "
      "Tensor(j!) seq_state, int dcp_rank, int interleave) -> ()");
  m.impl("prep_write_dcp2_q", torch::kCUDA, &dcp2_p2p::prep_write_dcp2_q_out);
  m.def(
      "resolve_hot(Tensor history, Tensor scales, Tensor(a!) hot, "
      "Tensor(b!)? hot_scales, Tensor(c!) tags, Tensor(d!) stamps, "
      "Tensor epoch, Tensor(e!) hands, Tensor(f!) page_slots, "
      "Tensor(g!) stats, Tensor(h!) miss_queue, Tensor indices, "
      "Tensor table, Tensor requests, Tensor positions, Tensor lengths, "
      "Tensor(i!) virtual_positions, Tensor(j!) virtual_lengths, "
      "Tensor(k!) resolved) -> ()");
  m.impl("resolve_hot", torch::kCUDA, &resolve_hot_out);
  m.def(
      "warm_hot_staged(Tensor staged_history, Tensor staged_scales, "
      "Tensor(a!) hot, Tensor(b!)? hot_scales, Tensor(c!) tags, "
      "Tensor(d!) stamps, Tensor epoch, Tensor(e!) hands, "
      "Tensor(f!) page_slots, Tensor table, Tensor staged_table, "
      "Tensor lengths, int num_blocks) -> ()");
  m.impl("warm_hot_staged", torch::kCUDA, &warm_hot_staged_out);
  m.def(
      "dcp2_q_prep(Tensor query, Tensor(a!) gathered_q, Tensor positions, "
      "Tensor lengths, Tensor(b!) local_positions, Tensor(c!) local_lengths, "
      "int my_buf_ptr, int peer_buf_ptr, Tensor(d!) seq_state, int dcp_rank, "
      "int interleave) -> ()");
  m.impl("dcp2_q_prep", torch::kCUDA, &dcp2_p2p::dcp2_q_prep_out);
  m.def(
      "dcp2_combine_gate(Tensor partial_out, Tensor partial_lse, Tensor gate, "
      "Tensor(a!) out, int my_buf_ptr, int peer_buf_ptr, "
      "Tensor(b!) seq_state, int dcp_rank) -> ()");
  m.impl("dcp2_combine_gate", torch::kCUDA, &dcp2_p2p::dcp2_combine_gate_out);
  m.def(
      "dcp2_merge_combine_gate(Tensor partial, Tensor state, int splits, "
      "Tensor gate, Tensor(a!) out, int my_buf_ptr, int peer_buf_ptr, "
      "Tensor(b!) seq_state, int dcp_rank) -> ()");
  m.impl("dcp2_merge_combine_gate", torch::kCUDA,
         &dcp2_p2p::dcp2_merge_combine_gate_out);
  m.def(
      "run_gpu_kv_int8(Tensor q, Tensor k_cache, Tensor v_cache, "
      "Tensor k_scales, Tensor v_scales, Tensor indices, Tensor table, "
      "Tensor requests, Tensor? positions, Tensor? lengths, Tensor(a!) out, "
      "Tensor? gate=None, Tensor(b!)? lse=None, Tensor(c!)? partial=None, "
      "Tensor(d!)? state=None) -> ()");
  m.impl(
      "run_gpu_kv_int8", torch::kCUDA,
      [](torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
         torch::Tensor k_scales, torch::Tensor v_scales, torch::Tensor indices,
         torch::Tensor table, torch::Tensor requests,
         std::optional<torch::Tensor> positions,
         std::optional<torch::Tensor> lengths, torch::Tensor out,
         std::optional<torch::Tensor> gate, std::optional<torch::Tensor> lse,
         std::optional<torch::Tensor> partial,
         std::optional<torch::Tensor> state) {
        const c10::cuda::CUDAGuard guard(q.device());
        TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kHalf &&
                    q.dim() == 3 && q.size(0) > 0 &&
                    (q.size(1) % 6 == 0 || q.size(1) % 4 == 0) &&
                    q.size(2) == 256 && q.stride(2) == 1);
        TORCH_CHECK(k_cache.is_cuda() && v_cache.is_cuda() &&
                    k_cache.scalar_type() == at::kChar &&
                    v_cache.scalar_type() == at::kChar && k_cache.dim() == 4 &&
                    v_cache.dim() == 4 && k_cache.sizes() == v_cache.sizes() &&
                    k_cache.size(2) == 1 && k_cache.size(3) == 256 &&
                    k_cache.stride(3) == 1 && v_cache.stride(3) == 1);
        TORCH_CHECK(
            k_scales.is_cuda() && v_scales.is_cuda() &&
            k_scales.scalar_type() == at::kFloat &&
            v_scales.scalar_type() == at::kFloat && k_scales.dim() == 3 &&
            v_scales.dim() == 3 && k_scales.size(0) == k_cache.size(0) &&
            k_scales.size(1) == k_cache.size(1) && k_scales.size(2) == 1 &&
            v_scales.sizes() == k_scales.sizes());
        TORCH_CHECK(indices.is_cuda() && indices.scalar_type() == at::kInt &&
                    indices.dim() == 2 && indices.size(0) == q.size(0) &&
                    indices.size(1) > 0 && indices.stride(1) == 1);
        TORCH_CHECK(table.is_cuda() && table.scalar_type() == at::kInt &&
                    table.dim() == 2 && table.stride(1) == 1 &&
                    requests.is_cuda() && requests.scalar_type() == at::kInt &&
                    requests.numel() == q.size(0) && requests.is_contiguous());
        if (positions) {
          TORCH_CHECK(
              positions->is_cuda() && positions->scalar_type() == at::kLong &&
              positions->numel() == q.size(0) && positions->is_contiguous());
        }
        if (lengths) {
          TORCH_CHECK(
              lengths->is_cuda() && lengths->scalar_type() == at::kInt &&
              lengths->numel() == table.size(0) && lengths->is_contiguous());
        }
        const bool out_is_f32 = out.scalar_type() == at::kFloat;
        TORCH_CHECK(out.is_cuda() && out.sizes() == q.sizes() &&
                    (out.scalar_type() == at::kHalf || out_is_f32) &&
                    out.stride(2) == 1);
        if (gate) {
          TORCH_CHECK(gate->is_cuda() && gate->sizes() == q.sizes() &&
                      gate->scalar_type() == at::kHalf && gate->stride(2) == 1);
        }
        if (lse) {
          TORCH_CHECK(lse->is_cuda() && lse->scalar_type() == at::kFloat &&
                      lse->dim() == 2 && lse->size(0) == q.size(0) &&
                      lse->size(1) == q.size(1) && lse->stride(1) == 1);
        }
        TORCH_CHECK(reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0 &&
                    q.stride(0) % 8 == 0 && q.stride(1) % 8 == 0);
        TORCH_CHECK(reinterpret_cast<uintptr_t>(k_cache.data_ptr()) % 8 == 0 &&
                    reinterpret_cast<uintptr_t>(v_cache.data_ptr()) % 8 == 0 &&
                    k_cache.stride(0) % 8 == 0 && k_cache.stride(1) % 8 == 0 &&
                    v_cache.stride(0) % 8 == 0 && v_cache.stride(1) % 8 == 0);
        const int64_t M = q.size(0);
        const int64_t total_heads = q.size(1);
        const int64_t head_step =
            (total_heads % 8 == 0) ? 8 : ((total_heads % 6 == 0) ? 6 : 4);
        const int64_t width = indices.size(1);
        const int splits = static_cast<int>((width + 63) / 64);
        const bool use_splitk = (M <= 32 && splits <= 64);
        torch::Tensor partial_buf, state_buf;
        if (use_splitk) {
          const int64_t need_p = M * head_step * splits * 256;
          const int64_t need_s = M * head_step * splits * 2;
          if (partial && partial->is_cuda() &&
              partial->scalar_type() == at::kFloat &&
              partial->is_contiguous() && partial->numel() >= need_p) {
            partial_buf = *partial;
          } else {
            partial_buf = at::empty({need_p}, q.options().dtype(at::kFloat));
          }
          if (state && state->is_cuda() && state->scalar_type() == at::kFloat &&
              state->is_contiguous() && state->numel() >= need_s) {
            state_buf = *state;
          } else {
            state_buf = at::empty({need_s}, q.options().dtype(at::kFloat));
          }
        }
        const auto stream = at::cuda::getCurrentCUDAStream();
        for (int64_t h0 = 0; h0 < total_heads; h0 += head_step) {
          auto q_sl = q.narrow(1, h0, head_step);
          auto o_sl = out.narrow(1, h0, head_step);
          device_qsa::Args a{};
          a.q = reinterpret_cast<const half*>(q_sl.data_ptr());
          a.k_cache = k_cache.data_ptr<int8_t>();
          a.v_cache = v_cache.data_ptr<int8_t>();
          a.k_scales = k_scales.data_ptr<float>();
          a.v_scales = v_scales.data_ptr<float>();
          a.kb_s = k_cache.stride(0);
          a.kt_s = k_cache.stride(1);
          a.vb_s = v_cache.stride(0);
          a.vt_s = v_cache.stride(1);
          a.ksb_s = k_scales.stride(0);
          a.kst_s = k_scales.stride(1);
          a.vsb_s = v_scales.stride(0);
          a.vst_s = v_scales.stride(1);
          a.indices = indices.data_ptr<int>();
          a.table = table.data_ptr<int>();
          a.requests = requests.data_ptr<int>();
          a.positions = positions ? positions->data_ptr<int64_t>() : nullptr;
          a.lengths = lengths ? lengths->data_ptr<int>() : nullptr;
          a.out =
              out_is_f32 ? nullptr : reinterpret_cast<half*>(o_sl.data_ptr());
          a.out_f32 = out_is_f32 ? o_sl.data_ptr<float>() : nullptr;
          if (gate) {
            auto g_sl = gate->narrow(1, h0, head_step);
            a.gate = reinterpret_cast<const half*>(g_sl.data_ptr());
            a.gs0 = g_sl.stride(0);
            a.gs1 = g_sl.stride(1);
          }
          if (lse) {
            auto l_sl = lse->narrow(1, h0, head_step);
            a.lse = l_sl.data_ptr<float>();
            a.ls0 = l_sl.stride(0);
          }
          a.M = static_cast<int>(M);
          a.blocks = static_cast<int>(k_cache.size(0));
          a.page = static_cast<int>(k_cache.size(1));
          a.width = static_cast<int>(width);
          a.table_width = static_cast<int>(table.size(1));
          a.num_requests = static_cast<int>(table.size(0));
          a.tiles = 1;
          a.splits = splits;
          a.qs0 = q_sl.stride(0);
          a.qs1 = q_sl.stride(1);
          a.is0 = indices.stride(0);
          a.ts0 = table.stride(0);
          a.os0 = o_sl.stride(0);
          a.os1 = o_sl.stride(1);
          if (use_splitk) {
            a.partial = partial_buf.data_ptr<float>();
            a.state = state_buf.data_ptr<float>();
            const dim3 grid(a.splits, a.M);
            if (head_step == 8) {
              device_qsa::partial_fp8_lite<true, true, 8>
                  <<<grid, 256, 0, stream>>>(a);
              device_qsa::merge_n<8><<<a.M * 8, 256, 0, stream>>>(a);
            } else if (head_step == 6) {
              device_qsa::partial_fp8_lite<true, true, 6>
                  <<<grid, 256, 0, stream>>>(a);
              device_qsa::merge_n<6><<<a.M * 6, 256, 0, stream>>>(a);
            } else {
              device_qsa::partial_fp8_lite<true, true, 4>
                  <<<grid, 256, 0, stream>>>(a);
              device_qsa::merge_n<4><<<a.M * 4, 256, 0, stream>>>(a);
            }
          } else {
            if (head_step == 8) {
              device_qsa::rows_fp8<3, true, true, true, 8>
                  <<<a.M, 256, 0, stream>>>(a);
            } else if (head_step == 6) {
              device_qsa::rows_fp8<3, true, true, true, 6>
                  <<<a.M, 256, 0, stream>>>(a);
            } else {
              device_qsa::rows_fp8<3, true, true, true, 4>
                  <<<a.M, 256, 0, stream>>>(a);
            }
          }
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      });
  m.def(
      "run_gpu_kv_fp16(Tensor q, Tensor k_cache, Tensor v_cache, "
      "Tensor indices, Tensor table, Tensor requests, Tensor? positions, "
      "Tensor? lengths, Tensor(a!) out, Tensor? gate=None, Tensor(b!)? "
      "lse=None, Tensor(c!)? partial=None, Tensor(d!)? state=None) -> ()");
  m.impl(
      "run_gpu_kv_fp16", torch::kCUDA,
      [](torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
         torch::Tensor indices, torch::Tensor table, torch::Tensor requests,
         std::optional<torch::Tensor> positions,
         std::optional<torch::Tensor> lengths, torch::Tensor out,
         std::optional<torch::Tensor> gate, std::optional<torch::Tensor> lse,
         std::optional<torch::Tensor> partial,
         std::optional<torch::Tensor> state) {
        const c10::cuda::CUDAGuard guard(q.device());
        TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kHalf &&
                    q.dim() == 3 && q.size(0) > 0 && q.size(1) % 4 == 0 &&
                    q.size(2) == 256 && q.stride(2) == 1);
        TORCH_CHECK(k_cache.is_cuda() && v_cache.is_cuda() &&
                    k_cache.scalar_type() == at::kHalf &&
                    v_cache.scalar_type() == at::kHalf && k_cache.dim() == 4 &&
                    v_cache.dim() == 4 && k_cache.sizes() == v_cache.sizes() &&
                    k_cache.size(2) == 1 && k_cache.size(3) == 256 &&
                    k_cache.stride(3) == 1 && v_cache.stride(3) == 1);
        TORCH_CHECK(indices.is_cuda() && indices.scalar_type() == at::kInt &&
                    indices.dim() == 2 && indices.size(0) == q.size(0) &&
                    indices.size(1) > 0 && indices.stride(1) == 1);
        TORCH_CHECK(table.is_cuda() && table.scalar_type() == at::kInt &&
                    table.dim() == 2 && table.stride(1) == 1 &&
                    requests.is_cuda() && requests.scalar_type() == at::kInt &&
                    requests.numel() == q.size(0) && requests.is_contiguous());
        if (positions) {
          TORCH_CHECK(
              positions->is_cuda() && positions->scalar_type() == at::kLong &&
              positions->numel() == q.size(0) && positions->is_contiguous());
        }
        if (lengths) {
          TORCH_CHECK(
              lengths->is_cuda() && lengths->scalar_type() == at::kInt &&
              lengths->numel() == table.size(0) && lengths->is_contiguous());
        }
        const bool out_is_f32 = out.scalar_type() == at::kFloat;
        TORCH_CHECK(out.is_cuda() && out.sizes() == q.sizes() &&
                    (out.scalar_type() == at::kHalf || out_is_f32) &&
                    out.stride(2) == 1);
        if (gate) {
          TORCH_CHECK(gate->is_cuda() && gate->sizes() == q.sizes() &&
                      gate->scalar_type() == at::kHalf && gate->stride(2) == 1);
        }
        if (lse) {
          TORCH_CHECK(lse->is_cuda() && lse->scalar_type() == at::kFloat &&
                      lse->dim() == 2 && lse->size(0) == q.size(0) &&
                      lse->size(1) == q.size(1) && lse->stride(1) == 1);
        }
        TORCH_CHECK(reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0 &&
                    q.stride(0) % 8 == 0 && q.stride(1) % 8 == 0);
        TORCH_CHECK(reinterpret_cast<uintptr_t>(k_cache.data_ptr()) % 16 == 0 &&
                    reinterpret_cast<uintptr_t>(v_cache.data_ptr()) % 16 == 0 &&
                    k_cache.stride(0) % 8 == 0 && k_cache.stride(1) % 8 == 0 &&
                    v_cache.stride(0) % 8 == 0 && v_cache.stride(1) % 8 == 0);
        const int64_t M = q.size(0);
        const int64_t total_heads = q.size(1);
        const int64_t head_step = (total_heads % 8 == 0) ? 8 : 4;
        const int64_t width = indices.size(1);
        const int total_tiles = static_cast<int>((width + 63) / 64);
        const int max_splits = (M <= 16) ? 64 : ((M <= 32) ? 32 : 16);
        const int splits = std::min(total_tiles, max_splits);
        const int tiles = (total_tiles + splits - 1) / splits;
        const int64_t need_p = M * head_step * splits * 256;
        const int64_t need_s = M * head_step * splits * 2;
        torch::Tensor partial_buf, state_buf;
        if (partial && partial->is_cuda() &&
            partial->scalar_type() == at::kFloat && partial->is_contiguous() &&
            partial->numel() >= need_p) {
          partial_buf = *partial;
        } else {
          partial_buf = at::empty({need_p}, q.options().dtype(at::kFloat));
        }
        if (state && state->is_cuda() && state->scalar_type() == at::kFloat &&
            state->is_contiguous() && state->numel() >= need_s) {
          state_buf = *state;
        } else {
          state_buf = at::empty({need_s}, q.options().dtype(at::kFloat));
        }
        const auto stream = at::cuda::getCurrentCUDAStream();
        for (int64_t h0 = 0; h0 < total_heads; h0 += head_step) {
          auto q_sl = q.narrow(1, h0, head_step);
          auto o_sl = out.narrow(1, h0, head_step);
          device_qsa::Args a{};
          a.q = reinterpret_cast<const half*>(q_sl.data_ptr());
          a.k_cache = reinterpret_cast<const int8_t*>(k_cache.data_ptr());
          a.v_cache = reinterpret_cast<const int8_t*>(v_cache.data_ptr());
          a.kb_s = k_cache.stride(0);
          a.kt_s = k_cache.stride(1);
          a.vb_s = v_cache.stride(0);
          a.vt_s = v_cache.stride(1);
          a.indices = indices.data_ptr<int>();
          a.table = table.data_ptr<int>();
          a.requests = requests.data_ptr<int>();
          a.positions = positions ? positions->data_ptr<int64_t>() : nullptr;
          a.lengths = lengths ? lengths->data_ptr<int>() : nullptr;
          a.out =
              out_is_f32 ? nullptr : reinterpret_cast<half*>(o_sl.data_ptr());
          a.out_f32 = out_is_f32 ? o_sl.data_ptr<float>() : nullptr;
          if (gate) {
            auto g_sl = gate->narrow(1, h0, head_step);
            a.gate = reinterpret_cast<const half*>(g_sl.data_ptr());
            a.gs0 = g_sl.stride(0);
            a.gs1 = g_sl.stride(1);
          }
          if (lse) {
            auto l_sl = lse->narrow(1, h0, head_step);
            a.lse = l_sl.data_ptr<float>();
            a.ls0 = l_sl.stride(0);
          }
          a.M = static_cast<int>(M);
          a.blocks = static_cast<int>(k_cache.size(0));
          a.page = static_cast<int>(k_cache.size(1));
          a.width = static_cast<int>(width);
          a.table_width = static_cast<int>(table.size(1));
          a.num_requests = static_cast<int>(table.size(0));
          a.tiles = tiles;
          a.splits = splits;
          a.qs0 = q_sl.stride(0);
          a.qs1 = q_sl.stride(1);
          a.is0 = indices.stride(0);
          a.ts0 = table.stride(0);
          a.os0 = o_sl.stride(0);
          a.os1 = o_sl.stride(1);
          a.partial = partial_buf.data_ptr<float>();
          a.state = state_buf.data_ptr<float>();
          const dim3 grid(a.splits, a.M);
          if (head_step == 8) {
            device_qsa::partial_gpu_fp16<8><<<grid, 256, 0, stream>>>(a);
            device_qsa::merge_n<8><<<a.M * 8, 256, 0, stream>>>(a);
          } else {
            device_qsa::partial_gpu_fp16<4><<<grid, 256, 0, stream>>>(a);
            device_qsa::merge_n<4><<<a.M * 4, 256, 0, stream>>>(a);
          }
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      });
  m.def(
      "run_sparse_m8_w8(Tensor q, Tensor k_cache, Tensor v_cache, "
      "Tensor u_blocks, Tensor u_mask, Tensor u_count, Tensor block_table, "
      "Tensor positions, Tensor lengths, Tensor(a!) out, Tensor? gate, "
      "Tensor(b!) ws_o, Tensor(c!) ws_ml, int splits=40) -> ()");
  m.impl("run_sparse_m8_w8", torch::kCUDA, &sparse_m8::run_sparse_m8_w8_out);
  m.def(
      "run_sparse_m8_w8_nvfp4(Tensor q, Tensor k_data, Tensor v_data, "
      "Tensor k_scale, Tensor v_scale, Tensor u_blocks, Tensor u_mask, "
      "Tensor u_count, Tensor block_table, Tensor positions, Tensor lengths, "
      "Tensor(a!) out, Tensor? gate, Tensor(b!) ws_o, Tensor(c!) ws_ml, "
      "float k_global_scale=1.0, float v_global_scale=1.0, int splits=40) -> "
      "()");
  m.impl("run_sparse_m8_w8_nvfp4", torch::kCUDA,
         &sparse_m8::run_sparse_m8_w8_nvfp4_out);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}
