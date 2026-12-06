// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// MTP4 PLE convolution: rollback, four dilated taps, SiLU, state commit.
// One CTA row per speculative request; rows past the last request are zero.
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/Exceptions.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <torch/library.h>
#include <torch/types.h>

namespace {
__device__ half as_half(half x) { return x; }
__device__ half as_half(float x) { return __float2half_rn(x); }
__device__ void store_half(half* ptr, half x) { *ptr = x; }
__device__ void store_half(float* ptr, half x) { *ptr = __half2float(x); }
template <class State, int QLen = 5>
__global__ void ple_conv(const half* x, State* state, const half* weight,
                         const int* ids, const int* starts, const int* accepted,
                         half* out, int rows, int hidden, int64_t s0,
                         int64_t s1, int64_t s2) {
  int c = blockIdx.x * 128 + threadIdx.x;
  if (c >= hidden) return;
  const int j = blockIdx.y, first = starts[j];
  const int count = max(0, min(QLen, min(starts[j + 1] - first, rows - first)));
  const int sid = ids[j],
            rollback = sid ? max(0, min(QLen - 1, accepted[j] - 1)) : 0;
  x += static_cast<int64_t>(first) * hidden;
  half h[9 + QLen];
#pragma unroll
  for (int t = 0; t < 9; ++t)
    h[t] = sid ? as_half(state[sid * s0 + c * s1 + (rollback + t) * s2])
               : __float2half_rn(0.f);
#pragma unroll
  for (int t = 0; t < QLen; ++t)
    h[t + 9] = t < count ? x[t * hidden + c] : __float2half_rn(0.f);
  half w[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) w[k] = weight[c * 4 + k];
#pragma unroll
  for (int r = 0; r < QLen; ++r) {
    float v = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k)
      v = __fmaf_rn(__half2float(h[r + k * 3]), __half2float(w[k]), v);
    v = __half2float(__float2half_rn(v));
    if (r < count)
      out[(first + r) * hidden + c] =
          __float2half_rn(v / __fadd_rn(1.f, expf(-v)));
  }
  if (j == gridDim.y - 1)
    for (int r = max(0, first + count); r < rows; ++r)
      out[r * hidden + c] = __float2half_rn(0.f);
  if (sid) {
#pragma unroll
    for (int t = 0; t < 8 + QLen; ++t)
      if (t < 8 + count)
        store_half(state + sid * s0 + c * s1 + t * s2, h[t + 1]);
  }
}

template <class State, int QLen = 5>
__global__ void ple_conv_add(const half* x, State* state, const half* weight,
                             const int* ids, const int* starts,
                             const int* accepted, half* residual_inout,
                             int rows, int hidden, int64_t s0, int64_t s1,
                             int64_t s2) {
  int c = blockIdx.x * 128 + threadIdx.x;
  if (c >= hidden) return;
  const int j = blockIdx.y, first = starts[j];
  const int next_first = starts[j + 1];
  const int count = max(0, min(QLen, min(next_first - first, rows - first)));
  const int sid = ids[j],
            rollback = sid ? max(0, min(QLen - 1, accepted[j] - 1)) : 0;
  if (j == 0) {
    for (int r = 0; r < min(first, rows); ++r) {
      residual_inout[r * hidden + c] =
          __hadd(residual_inout[r * hidden + c], __float2half_rn(0.f));
    }
  }
  x += static_cast<int64_t>(first) * hidden;
  half h[9 + QLen];
#pragma unroll
  for (int t = 0; t < 9; ++t)
    h[t] = sid ? as_half(state[sid * s0 + c * s1 + (rollback + t) * s2])
               : __float2half_rn(0.f);
#pragma unroll
  for (int t = 0; t < QLen; ++t)
    h[t + 9] = t < count ? x[t * hidden + c] : __float2half_rn(0.f);
  half w[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) w[k] = weight[c * 4 + k];
#pragma unroll
  for (int r = 0; r < QLen; ++r) {
    float v = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k)
      v = __fmaf_rn(__half2float(h[r + k * 3]), __half2float(w[k]), v);
    v = __half2float(__float2half_rn(v));
    if (r < count) {
      const half conv_val = __float2half_rn(v / __fadd_rn(1.f, expf(-v)));
      const int rr = first + r;
      residual_inout[rr * hidden + c] =
          __hadd(residual_inout[rr * hidden + c], conv_val);
    }
  }
  const int seg_end = min(next_first, rows);
  for (int rr = max(0, first + count); rr < seg_end; ++rr) {
    residual_inout[rr * hidden + c] =
        __hadd(residual_inout[rr * hidden + c], __float2half_rn(0.f));
  }
  if (j == gridDim.y - 1) {
    for (int rr = max(0, seg_end); rr < rows; ++rr) {
      residual_inout[rr * hidden + c] =
          __hadd(residual_inout[rr * hidden + c], __float2half_rn(0.f));
    }
  }
  if (sid) {
#pragma unroll
    for (int t = 0; t < 8 + QLen; ++t)
      if (t < 8 + count)
        store_half(state + sid * s0 + c * s1 + t * s2, h[t + 1]);
  }
}

constexpr int kPleLLRowWords = 12800;  // 10240 key + 2560 value
constexpr int kPlePageRows = 64;

struct PlePeer {
  uint32_t* ll[4];
};

__device__ __forceinline__ void ple_mma(float (&d)[8], uint32_t a0, uint32_t a1,
                                        uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
        "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned ple_ld_vol(const unsigned* p) {
  unsigned v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ void ple_st_vol(unsigned* p, unsigned v) {
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v));
}

__device__ __forceinline__ void ple_st_vol4(uint32_t* p, uint4 v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ uint4 ple_poll4(const uint32_t* p, uint32_t tag) {
  uint4 v;
  const long long t0 = clock64();
  do {
    asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    if (clock64() - t0 > 4000000000LL) __trap();
  } while ((v.x >> 16) != tag || (v.y >> 16) != tag || (v.z >> 16) != tag ||
           (v.w >> 16) != tag);
  return v;
}

__device__ __forceinline__ uint32_t ple_pk(half v, uint32_t tag) {
  return (tag << 16) | __half_as_ushort(v);
}

__device__ __forceinline__ uint32_t ple_tag_of(unsigned seq) {
  return seq % 65535u + 1u;
}

__device__ __forceinline__ int ple_gcol_base(int rk, int tile) {
  return tile < 80 ? (rk * 2560 + tile * 32)
                   : (10240 + rk * 640 + (tile - 80) * 32);
}

__device__ __forceinline__ half decode_ple_e4m3_byte(uint8_t raw, float scale) {
  const uint32_t sign = (raw >> 7) & 1u;
  const uint32_t exp = (raw >> 3) & 0x0fu;
  const uint32_t man = raw & 0x07u;
  if (exp == 0x0fu && man == 0x07u) {
    return __ushort_as_half(0x7e00u);
  }
  const float mag = (exp == 0u) ? (static_cast<float>(man) * 0.001953125f)
                                : (static_cast<float>(8u + man) *
                                   __uint_as_float((exp + 117u) << 23));
  const float signed_val = __uint_as_float(__float_as_uint(mag) | (sign << 31));
  return __float2half_rn(signed_val * scale);
}

template <bool IsFp8Bytes, int EmbDim = 1024>
__device__ __forceinline__ void load_ple_emb_group(
    half (&emb_s)[8][EmbDim + 8], const void* __restrict__ emb_ptr, float scale,
    int first_row, int gm) {
  const int tid = threadIdx.x;  // EmbDim/8 threads; 8 cols per thread
  const int col8 = tid * 8;
  for (int rr = 0; rr < gm; ++rr) {
    if constexpr (IsFp8Bytes) {
      const auto* src = static_cast<const uint8_t*>(emb_ptr) +
                        static_cast<size_t>(first_row + rr) * EmbDim + col8;
      const uint2 raw8 = *reinterpret_cast<const uint2*>(src);
      const auto* bytes = reinterpret_cast<const uint8_t*>(&raw8);
      half decoded[8];
#pragma unroll
      for (int j = 0; j < 8; ++j)
        decoded[j] = decode_ple_e4m3_byte(bytes[j], scale);
      *reinterpret_cast<uint4*>(&emb_s[rr][col8]) =
          *reinterpret_cast<const uint4*>(decoded);
    } else {
      const auto* src = static_cast<const half*>(emb_ptr) +
                        static_cast<size_t>(first_row + rr) * EmbDim + col8;
      *reinterpret_cast<uint4*>(&emb_s[rr][col8]) =
          *reinterpret_cast<const uint4*>(src);
    }
  }
}

template <bool IsFp8Bytes, bool ScaleIsHalf>
__global__ __launch_bounds__(128, 4) void ple_kv_proj_tp4_kernel(
    const void* __restrict__ emb_ptr, const void* __restrict__ scale_ptr,
    const half* __restrict__ packed_kv, unsigned* __restrict__ cnt,
    unsigned* __restrict__ dirty_m, PlePeer pr, unsigned* __restrict__ seq,
    int rk, int total_m) {
  const int tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  const int tile = blockIdx.x;  // 0..99
  const unsigned next_seq = ple_ld_vol(seq) + 1u;
  const unsigned page = next_seq & 1u;
  const size_t page_off =
      static_cast<size_t>(page) * kPlePageRows * kPleLLRowWords;
  __shared__ uint32_t* s_ll[4];
  if (tid < 4) {
    uint32_t* p =
        (tid == 0)
            ? pr.ll[0]
            : ((tid == 1) ? pr.ll[1] : ((tid == 2) ? pr.ll[2] : pr.ll[3]));
    s_ll[tid] = p ? (p + page_off) : nullptr;
  }
  __syncthreads();

  const unsigned dirty = ple_ld_vol(dirty_m + page);
  if (static_cast<int>(dirty) > total_m) {
    const int clear_rows = min(kPlePageRows, static_cast<int>(dirty)) - total_m;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    uint32_t* const ll_self = s_ll[rk];
    for (int idx = tid; idx < clear_rows * 32; idx += 128) {
      const int row = total_m + (idx >> 5);
      const int sub = idx & 31;
      const int src_rk = sub >> 3;
      const int c4 = (sub & 7) * 4;
      *reinterpret_cast<uint4*>(ll_self +
                                static_cast<size_t>(row) * kPleLLRowWords +
                                ple_gcol_base(src_rk, tile) + c4) = zero4;
    }
  }

  float scale = 1.0f;
  if constexpr (IsFp8Bytes) {
    scale = ScaleIsHalf ? __half2float(*static_cast<const half*>(scale_ptr))
                        : *static_cast<const float*>(scale_ptr);
  }

  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int col = quad * 8 + r;
  const half* w = packed_kv + static_cast<size_t>(tile) * 1024 * 32;

  __shared__ __align__(16) half emb_s[8][1032];
  __shared__ float red[4][8][32];
  __shared__ __align__(16) uint32_t tout[8][32];

  const int groups_m = (total_m + 7) / 8;
  const uint32_t tag = ple_tag_of(next_seq);
  const int p1 = rk ^ 1, p2 = rk ^ 2, p3 = rk ^ 3;
  uint32_t* const ll_rk = s_ll[rk];
  uint32_t* const ll_p1 = s_ll[p1];
  uint32_t* const ll_p2 = s_ll[p2];
  uint32_t* const ll_p3 = s_ll[p3];
  const bool full_mesh = (ll_p3 != nullptr);
  const int gbase = ple_gcol_base(rk, tile);

  for (int grp = 0; grp < groups_m; ++grp) {
    const int first_row = grp * 8;
    const int gm = min(8, total_m - first_row);
    if (grp > 0) __syncthreads();
    load_ple_emb_group<IsFp8Bytes>(emb_s, emb_ptr, scale, first_row, gm);
    __syncthreads();

    float acc[8] = {};
    const int kg0 = warp * 16;
    uint4 wlo =
        __ldcs(reinterpret_cast<const uint4*>(w + (kg0 * 64 + col) * 8));
    uint4 whi =
        __ldcs(reinterpret_cast<const uint4*>(w + (kg0 * 64 + 32 + col) * 8));
#pragma unroll 2
    for (int g = 0; g < 16; ++g) {
      const int k = (kg0 + g) * 16;
      uint4 wlo_n, whi_n;
      if (g < 15) {
        const int nkg = kg0 + g + 1;
        wlo_n =
            __ldcs(reinterpret_cast<const uint4*>(w + (nkg * 64 + col) * 8));
        whi_n = __ldcs(
            reinterpret_cast<const uint4*>(w + (nkg * 64 + 32 + col) * 8));
      }
      uint4 a = make_uint4(0u, 0u, 0u, 0u), b = a;
      if (r < gm) {
        a = *reinterpret_cast<const uint4*>(&emb_s[r][k]);
        b = *reinterpret_cast<const uint4*>(&emb_s[r][k + 8]);
      }
      ple_mma(acc, a.x, a.y, wlo.x, wlo.y);
      ple_mma(acc, a.z, a.w, wlo.z, wlo.w);
      ple_mma(acc, b.x, b.y, whi.x, whi.y);
      ple_mma(acc, b.z, b.w, whi.z, whi.w);
      if (g < 15) {
        wlo = wlo_n;
        whi = whi_n;
      }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) red[warp][i][lane] = acc[i];
    __syncthreads();
    if (warp == 0) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float sum = red[0][i][lane] + red[1][i][lane] + red[2][i][lane] +
                          red[3][i][lane];
        const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int nn =
            quad * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
        if (rr < gm) tout[rr][nn] = ple_pk(__float2half_rn(sum), tag);
      }
    }
    __syncthreads();
    if (tid < gm * 8) {
      const int rr = tid >> 3;
      const int c4 = (tid & 7) * 4;
      const uint4 pkt = *reinterpret_cast<const uint4*>(&tout[rr][c4]);
      const size_t dst_off =
          static_cast<size_t>(first_row + rr) * kPleLLRowWords + gbase + c4;
      ple_st_vol4(ll_rk + dst_off, pkt);
      ple_st_vol4(ll_p1 + dst_off, pkt);
      ple_st_vol4(ll_p2 + dst_off, pkt);
      if (full_mesh) ple_st_vol4(ll_p3 + dst_off, pkt);
    }
  }

  if (!full_mesh) {
    const int p1_base = ple_gcol_base(p1, tile);
    for (int idx = tid; idx < total_m * 8; idx += 128) {
      const int row = idx >> 3;
      const int c4 = (idx & 7) * 4;
      const size_t off =
          static_cast<size_t>(row) * kPleLLRowWords + p1_base + c4;
      ple_st_vol4(ll_p2 + off, ple_poll4(ll_rk + off, tag));
    }
  }
  __threadfence();
  __syncthreads();
  if (tid == 0 && atomicAdd(cnt, 1u) == 99u) {
    *cnt = 0u;
    ple_st_vol(dirty_m + page, static_cast<unsigned>(total_m));
    ple_st_vol(seq, next_seq);
  }
}

template <bool IsFp8Bytes, bool ScaleIsHalf, int HD = 2560, int EmbDim = 1024>
__global__ __launch_bounds__(
    EmbDim / 8,
    EmbDim == 2048
        ? 2
        : 4) void ple_kv_proj_local_kernel(half* __restrict__ key_out,
                                           half* __restrict__ val_out,
                                           const void* __restrict__ emb_ptr,
                                           const void* __restrict__ scale_ptr,
                                           const half* __restrict__ key_w,
                                           const half* __restrict__ val_w,
                                           int total_m) {
  constexpr int kKeyDim = 4 * HD;
  constexpr int kKeyTiles = kKeyDim / 32;
  constexpr int kWarps = EmbDim / 256;
  const int tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  const int tile = blockIdx.x;  // 0..kKeyTiles-1 key, kKeyTiles.. val
  const bool is_key = tile < kKeyTiles;
  const int local_tile = is_key ? tile : (tile - kKeyTiles);
  const int out_stride = is_key ? kKeyDim : HD;
  half* out_base = is_key ? key_out : val_out;
  const half* w_base = is_key ? key_w : val_w;

  float scale = 1.0f;
  if constexpr (IsFp8Bytes) {
    scale = ScaleIsHalf ? __half2float(*static_cast<const half*>(scale_ptr))
                        : *static_cast<const float*>(scale_ptr);
  }

  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int col = local_tile * 32 + quad * 8 + r;
  const half* wrow = w_base + static_cast<size_t>(col) * EmbDim;

  __shared__ __align__(16) half emb_s[8][EmbDim + 8];
  __shared__ float red[kWarps][8][32];

  // Stream double-buffered 16-elem weight slices per warp (zero register spill,
  // STACK:0 for both EmbDim==1024 and EmbDim==2048).
  const int groups_m = (total_m + 7) / 8;
  for (int grp = 0; grp < groups_m; ++grp) {
    const int first_row = grp * 8;
    const int gm = min(8, total_m - first_row);
    if (grp > 0) __syncthreads();
    load_ple_emb_group<IsFp8Bytes, EmbDim>(emb_s, emb_ptr, scale, first_row,
                                           gm);
    __syncthreads();

    float acc[8] = {};
    const int k0 = warp * 256;
    uint4 wlo = __ldcs(reinterpret_cast<const uint4*>(wrow + k0));
    uint4 whi = __ldcs(reinterpret_cast<const uint4*>(wrow + k0 + 8));
#pragma unroll 2
    for (int g = 0; g < 16; ++g) {
      const int k = k0 + g * 16;
      uint4 wlo_n, whi_n;
      if (g < 15) {
        wlo_n = __ldcs(reinterpret_cast<const uint4*>(wrow + k + 16));
        whi_n = __ldcs(reinterpret_cast<const uint4*>(wrow + k + 24));
      }
      uint4 a = make_uint4(0u, 0u, 0u, 0u), b = a;
      if (r < gm) {
        a = *reinterpret_cast<const uint4*>(&emb_s[r][k]);
        b = *reinterpret_cast<const uint4*>(&emb_s[r][k + 8]);
      }
      ple_mma(acc, a.x, a.y, wlo.x, wlo.y);
      ple_mma(acc, a.z, a.w, wlo.z, wlo.w);
      ple_mma(acc, b.x, b.y, whi.x, whi.y);
      ple_mma(acc, b.z, b.w, whi.z, whi.w);
      if (g < 15) {
        wlo = wlo_n;
        whi = whi_n;
      }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) red[warp][i][lane] = acc[i];
    __syncthreads();
    if (warp == 0) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) sum += red[w][i][lane];
        const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int cc = local_tile * 32 + quad * 8 +
                       ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
        if (rr < gm) {
          out_base[static_cast<size_t>(first_row + rr) * out_stride + cc] =
              __float2half_rn(sum);
        }
      }
    }
  }
}

__device__ __forceinline__ float ple_warp_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  return v;
}

template <bool FromLL, int HD = 2560>
__global__ __launch_bounds__(HD / 8, 3) void ple_gate_norm_kernel(
    half* __restrict__ gated_value_out, half* __restrict__ normalized_out,
    const half* __restrict__ hidden_states, const half* __restrict__ key_in,
    const half* __restrict__ val_in, const uint32_t* __restrict__ ll_ple,
    const unsigned* __restrict__ ple_seq, const half* __restrict__ norm_key_w,
    const half* __restrict__ norm_query_w, const half* __restrict__ norm_conv_w,
    float eps) {
  constexpr int kWarps = HD / 256;
  constexpr float kInvHd = 1.0f / static_cast<float>(HD);
  constexpr float kSqrtHd =
      (HD == 2048) ? 45.254833995939045f : 50.59644256269407f;
  const int b = blockIdx.x;    // 0..3
  const int row = blockIdx.y;  // 0..M-1
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int c0 = tid * 8;
  const size_t hb_off = (static_cast<size_t>(row) * 4 + b) * HD + c0;
  const size_t w_off = static_cast<size_t>(b) * HD + c0;

  const uint4 qv = *reinterpret_cast<const uint4*>(hidden_states + hb_off);
  const uint4 nkw_v = *reinterpret_cast<const uint4*>(norm_key_w + w_off);
  const uint4 nqw_v = *reinterpret_cast<const uint4*>(norm_query_w + w_off);
  const uint4 ncw_v = *reinterpret_cast<const uint4*>(norm_conv_w + w_off);

  half kh[8], vh[8];
  if constexpr (FromLL) {
    const unsigned dseq = ple_ld_vol(ple_seq);
    const uint32_t tag = ple_tag_of(dseq);
    const uint32_t* row_ll =
        ll_ple +
        static_cast<size_t>(dseq & 1u) * kPlePageRows * kPleLLRowWords +
        static_cast<size_t>(row) * kPleLLRowWords;
    const uint4 k0 = ple_poll4(row_ll + b * HD + c0, tag);
    const uint4 k1 = ple_poll4(row_ll + b * HD + c0 + 4, tag);
    const uint4 v0 = ple_poll4(row_ll + 4 * HD + c0, tag);
    const uint4 v1 = ple_poll4(row_ll + 4 * HD + c0 + 4, tag);
    kh[0] = __ushort_as_half(k0.x & 0xffffu);
    kh[1] = __ushort_as_half(k0.y & 0xffffu);
    kh[2] = __ushort_as_half(k0.z & 0xffffu);
    kh[3] = __ushort_as_half(k0.w & 0xffffu);
    kh[4] = __ushort_as_half(k1.x & 0xffffu);
    kh[5] = __ushort_as_half(k1.y & 0xffffu);
    kh[6] = __ushort_as_half(k1.z & 0xffffu);
    kh[7] = __ushort_as_half(k1.w & 0xffffu);
    vh[0] = __ushort_as_half(v0.x & 0xffffu);
    vh[1] = __ushort_as_half(v0.y & 0xffffu);
    vh[2] = __ushort_as_half(v0.z & 0xffffu);
    vh[3] = __ushort_as_half(v0.w & 0xffffu);
    vh[4] = __ushort_as_half(v1.x & 0xffffu);
    vh[5] = __ushort_as_half(v1.y & 0xffffu);
    vh[6] = __ushort_as_half(v1.z & 0xffffu);
    vh[7] = __ushort_as_half(v1.w & 0xffffu);
  } else {
    *reinterpret_cast<uint4*>(kh) =
        *reinterpret_cast<const uint4*>(key_in + hb_off);
    *reinterpret_cast<uint4*>(vh) = *reinterpret_cast<const uint4*>(
        val_in + static_cast<size_t>(row) * HD + c0);
  }

  const auto* qh = reinterpret_cast<const half*>(&qv);
  const auto* nkw = reinterpret_cast<const half*>(&nkw_v);
  const auto* nqw = reinterpret_cast<const half*>(&nqw_v);
  const auto* ncw = reinterpret_cast<const half*>(&ncw_v);

  float kf[8], qf[8];
  float ksq = 0.0f, qsq = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    kf[j] = __half2float(kh[j]);
    qf[j] = __half2float(qh[j]);
    ksq = __fadd_rn(ksq, __fmul_rn(kf[j], kf[j]));
    qsq = __fadd_rn(qsq, __fmul_rn(qf[j], qf[j]));
  }
  ksq = ple_warp_sum(ksq);
  qsq = ple_warp_sum(qsq);

  __shared__ float s_red[2][kWarps];
  __shared__ float s_scalars[3];
  if (lane == 0) {
    s_red[0][warp] = ksq;
    s_red[1][warp] = qsq;
  }
  __syncthreads();
  if (tid == 0) {
    float tk = 0.0f, tq = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      tk = __fadd_rn(tk, s_red[0][w]);
      tq = __fadd_rn(tq, s_red[1][w]);
    }
    s_scalars[0] = rsqrtf(__fadd_rn(__fmul_rn(tk, kInvHd), eps));
    s_scalars[1] = rsqrtf(__fadd_rn(__fmul_rn(tq, kInvHd), eps));
  }
  __syncthreads();

  const float inv_k = s_scalars[0];
  const float inv_q = s_scalars[1];
  float dot = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const half kn = __float2half_rn(__fmul_rn(
        __fmul_rn(kf[j], inv_k), __fadd_rn(1.0f, __half2float(nkw[j]))));
    const half qn = __float2half_rn(__fmul_rn(
        __fmul_rn(qf[j], inv_q), __fadd_rn(1.0f, __half2float(nqw[j]))));
    dot = __fadd_rn(dot, __half2float(__hmul(kn, qn)));
  }
  dot = ple_warp_sum(dot);
  if (lane == 0) s_red[0][warp] = dot;
  __syncthreads();
  if (tid == 0) {
    float tdot = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) tdot = __fadd_rn(tdot, s_red[0][w]);
    const float g0 = __half2float(
        __float2half_rn(__half2float(__float2half_rn(tdot)) / kSqrtHd));
    const float sign_g =
        isnan(g0) ? g0 : (g0 > 0.0f ? 1.0f : (g0 < 0.0f ? -1.0f : 0.0f));
    const half min_clamp = __ushort_as_half(0x0011u);  // float16(1e-6)
    const float abs_clamped = fmaxf(fabsf(g0), __half2float(min_clamp));
    const float sqrt_g = __half2float(__float2half_rn(sqrtf(abs_clamped)));
    const float arg = __half2float(__float2half_rn(sign_g * sqrt_g));
    s_scalars[2] = __half2float(__float2half_rn(1.0f / (1.0f + expf(-arg))));
  }
  __syncthreads();

  const half gate_h = __float2half_rn(s_scalars[2]);
  half gv_h[8];
  float gv_f[8];
  float gvsq = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    gv_h[j] = __hmul(gate_h, vh[j]);
    gv_f[j] = __half2float(gv_h[j]);
    gvsq = __fadd_rn(gvsq, __fmul_rn(gv_f[j], gv_f[j]));
  }
  *reinterpret_cast<uint4*>(gated_value_out + hb_off) =
      *reinterpret_cast<const uint4*>(gv_h);

  gvsq = ple_warp_sum(gvsq);
  if (lane == 0) s_red[0][warp] = gvsq;
  __syncthreads();
  if (tid == 0) {
    float tgv = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) tgv = __fadd_rn(tgv, s_red[0][w]);
    s_scalars[0] = rsqrtf(__fadd_rn(__fmul_rn(tgv, kInvHd), eps));
  }
  __syncthreads();

  const float inv_gv = s_scalars[0];
  half norm_h[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    norm_h[j] = __float2half_rn(__fmul_rn(
        __fmul_rn(gv_f[j], inv_gv), __fadd_rn(1.0f, __half2float(ncw[j]))));
  }
  *reinterpret_cast<uint4*>(normalized_out + hb_off) =
      *reinterpret_cast<const uint4*>(norm_h);
}

void ple_spec_conv(torch::Tensor output, torch::Tensor state, torch::Tensor x,
                   torch::Tensor weight, torch::Tensor ids,
                   torch::Tensor starts, torch::Tensor accepted) {
  const int64_t hidden = x.dim() == 2 ? x.size(1) : 0;
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 &&
                  (hidden == 8192 || hidden == 10240) && x.size(0) >= 1 &&
                  x.size(0) <= 64,
              "SM70 PLE spec requires M1..64 and H8192|H10240");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 7 && props->minor == 0, "SM70 required");
  for (const auto& t : {output, state, x, weight, ids, starts, accepted})
    TORCH_CHECK(t.is_cuda() && t.device() == x.device(),
                "PLE spec tensors must share a CUDA device");
  for (const auto& t : {output, x, weight})
    TORCH_CHECK(t.scalar_type() == at::kHalf && t.is_contiguous(),
                "PLE spec input, weight and output must be contiguous FP16");
  for (const auto& t : {ids, starts, accepted})
    TORCH_CHECK(
        t.scalar_type() == at::kInt && t.dim() == 1 && t.is_contiguous(),
        "PLE spec metadata must be contiguous int32 vectors");
  TORCH_CHECK(ids.numel() >= 1 && ids.numel() <= 8 &&
                  starts.numel() >= ids.numel() + 1 &&
                  accepted.numel() >= ids.numel(),
              "PLE spec fast path requires 1..8 speculative requests");
  const int64_t cap = state.dim() == 3 ? state.size(2) : 0;
  const int64_t qlen = cap - 8;
  TORCH_CHECK(state.dim() == 3 && state.size(0) > 0 &&
                  state.size(1) == hidden && qlen >= 5 && qlen <= 8 &&
                  (state.scalar_type() == at::kHalf ||
                   state.scalar_type() == at::kFloat),
              "PLE spec requires FP16/FP32 [states,H,13..16] cache");
  TORCH_CHECK((state.stride(2) == 1 && state.stride(1) >= cap) ||
                  (state.stride(1) == 1 && state.stride(2) >= hidden),
              "Unsupported PLE cache layout");
  TORCH_CHECK(state.stride(0) >= (hidden - 1) * state.stride(1) +
                                     (cap - 1) * state.stride(2) + 1,
              "PLE cache rows must not overlap");
  TORCH_CHECK(weight.sizes() == at::IntArrayRef({hidden, 4}) &&
                  output.sizes() == x.sizes(),
              "Invalid PLE spec weight/output geometry");
  const auto stream = at::cuda::getCurrentCUDAStream();
  const unsigned grid_x = static_cast<unsigned>(hidden / 128);
#define LAUNCH_Q(T, Q)                                                       \
  ple_conv<T, Q><<<dim3(grid_x, ids.numel()), 128, 0, stream>>>(             \
      reinterpret_cast<const half*>(x.data_ptr()),                           \
      reinterpret_cast<T*>(state.data_ptr()),                                \
      reinterpret_cast<const half*>(weight.data_ptr()), ids.data_ptr<int>(), \
      starts.data_ptr<int>(), accepted.data_ptr<int>(),                      \
      reinterpret_cast<half*>(output.data_ptr()), x.size(0),                 \
      static_cast<int>(hidden), state.stride(0), state.stride(1),            \
      state.stride(2))
#define LAUNCH(T)     \
  switch (qlen) {     \
    case 5:           \
      LAUNCH_Q(T, 5); \
      break;          \
    case 6:           \
      LAUNCH_Q(T, 6); \
      break;          \
    case 7:           \
      LAUNCH_Q(T, 7); \
      break;          \
    case 8:           \
      LAUNCH_Q(T, 8); \
      break;          \
  }
  if (state.scalar_type() == at::kHalf) {
    LAUNCH(half);
  } else {
    LAUNCH(float);
  }
#undef LAUNCH
#undef LAUNCH_Q
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void ple_spec_conv_add(torch::Tensor residual_inout, torch::Tensor state,
                       torch::Tensor x, torch::Tensor weight, torch::Tensor ids,
                       torch::Tensor starts, torch::Tensor accepted) {
  const int64_t hidden = x.dim() == 2 ? x.size(1) : 0;
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 &&
                  (hidden == 8192 || hidden == 10240) && x.size(0) >= 1 &&
                  x.size(0) <= 64,
              "SM70 PLE spec add requires M1..64 and H8192|H10240");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 7 && props->minor == 0, "SM70 required");
  for (const auto& t :
       {residual_inout, state, x, weight, ids, starts, accepted})
    TORCH_CHECK(t.is_cuda() && t.device() == x.device(),
                "PLE spec add tensors must share a CUDA device");
  for (const auto& t : {residual_inout, x, weight})
    TORCH_CHECK(t.scalar_type() == at::kHalf && t.is_contiguous(),
                "PLE spec add input, weight and residual must be FP16");
  for (const auto& t : {ids, starts, accepted})
    TORCH_CHECK(
        t.scalar_type() == at::kInt && t.dim() == 1 && t.is_contiguous(),
        "PLE spec add metadata must be contiguous int32 vectors");
  TORCH_CHECK(ids.numel() >= 1 && ids.numel() <= 8 &&
                  starts.numel() >= ids.numel() + 1 &&
                  accepted.numel() >= ids.numel(),
              "PLE spec add fast path requires 1..8 speculative requests");
  const int64_t cap = state.dim() == 3 ? state.size(2) : 0;
  const int64_t qlen = cap - 8;
  TORCH_CHECK(state.dim() == 3 && state.size(0) > 0 &&
                  state.size(1) == hidden && qlen >= 5 && qlen <= 8 &&
                  (state.scalar_type() == at::kHalf ||
                   state.scalar_type() == at::kFloat),
              "PLE spec add requires FP16/FP32 [states,H,13..16] cache");
  TORCH_CHECK((state.stride(2) == 1 && state.stride(1) >= cap) ||
                  (state.stride(1) == 1 && state.stride(2) >= hidden),
              "Unsupported PLE cache layout");
  TORCH_CHECK(state.stride(0) >= (hidden - 1) * state.stride(1) +
                                     (cap - 1) * state.stride(2) + 1,
              "PLE cache rows must not overlap");
  TORCH_CHECK(weight.sizes() == at::IntArrayRef({hidden, 4}) &&
                  residual_inout.sizes() == x.sizes(),
              "Invalid PLE spec add weight/residual geometry");
  const auto stream = at::cuda::getCurrentCUDAStream();
  const unsigned grid_x = static_cast<unsigned>(hidden / 128);
#define LAUNCH_ADD_Q(T, Q)                                                   \
  ple_conv_add<T, Q><<<dim3(grid_x, ids.numel()), 128, 0, stream>>>(         \
      reinterpret_cast<const half*>(x.data_ptr()),                           \
      reinterpret_cast<T*>(state.data_ptr()),                                \
      reinterpret_cast<const half*>(weight.data_ptr()), ids.data_ptr<int>(), \
      starts.data_ptr<int>(), accepted.data_ptr<int>(),                      \
      reinterpret_cast<half*>(residual_inout.data_ptr()), x.size(0),         \
      static_cast<int>(hidden), state.stride(0), state.stride(1),            \
      state.stride(2))
#define LAUNCH_ADD(T)     \
  switch (qlen) {         \
    case 5:               \
      LAUNCH_ADD_Q(T, 5); \
      break;              \
    case 6:               \
      LAUNCH_ADD_Q(T, 6); \
      break;              \
    case 7:               \
      LAUNCH_ADD_Q(T, 7); \
      break;              \
    case 8:               \
      LAUNCH_ADD_Q(T, 8); \
      break;              \
  }
  if (state.scalar_type() == at::kHalf) {
    LAUNCH_ADD(half);
  } else {
    LAUNCH_ADD(float);
  }
#undef LAUNCH_ADD
#undef LAUNCH_ADD_Q
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void ple_kv_proj_tp4(torch::Tensor embeddings, torch::Tensor scale,
                     torch::Tensor packed_kv, torch::Tensor cnt,
                     torch::Tensor dirty_m, c10::ArrayRef<int64_t> ll_ptrs,
                     torch::Tensor seq, int64_t logical_rank) {
  TORCH_CHECK(embeddings.is_cuda() && embeddings.dim() == 2 &&
                  embeddings.size(0) >= 1 &&
                  embeddings.size(0) <= kPlePageRows &&
                  embeddings.size(1) == 1024 && embeddings.is_contiguous(),
              "PLE TP4 KV proj requires contiguous CUDA [1..64, 1024]");
  const bool is_bytes = embeddings.scalar_type() == at::kByte;
  TORCH_CHECK(is_bytes || embeddings.scalar_type() == at::kHalf,
              "PLE TP4 KV proj requires uint8 or float16 embeddings");
  const c10::cuda::CUDAGuard guard(embeddings.device());
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 7 && props->minor == 0, "SM70 required");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(embeddings.data_ptr()) %
                      (is_bytes ? 8 : 16) ==
                  0,
              "PLE embeddings must be aligned");
  if (is_bytes) {
    TORCH_CHECK(scale.is_cuda() && scale.device() == embeddings.device() &&
                    scale.numel() == 1 &&
                    (scale.scalar_type() == at::kHalf ||
                     scale.scalar_type() == at::kFloat),
                "PLE uint8 embeddings require 1-element FP16/FP32 scale");
  }
  TORCH_CHECK(
      packed_kv.is_cuda() && packed_kv.device() == embeddings.device() &&
          packed_kv.scalar_type() == at::kHalf && packed_kv.is_contiguous() &&
          packed_kv.sizes() == at::IntArrayRef({100, 64, 2, 32, 8}) &&
          reinterpret_cast<uintptr_t>(packed_kv.data_ptr()) % 16 == 0,
      "Invalid packed_kv for PLE TP4 KV proj");
  for (const auto& t : {cnt, dirty_m, seq}) {
    TORCH_CHECK(t.is_cuda() && t.device() == embeddings.device() &&
                    t.scalar_type() == at::kInt && t.is_contiguous(),
                "PLE TP4 KV proj counters must be contiguous int32");
  }
  TORCH_CHECK(cnt.numel() >= 1 && dirty_m.numel() >= 2 && seq.numel() >= 1 &&
                  ll_ptrs.size() == 4 && logical_rank >= 0 && logical_rank < 4,
              "Invalid PLE TP4 LL arguments");
  PlePeer pr{};
  for (int i = 0; i < 4; ++i) {
    pr.ll[i] = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(ll_ptrs[i]));
  }
  const int rk = static_cast<int>(logical_rank);
  TORCH_CHECK(pr.ll[rk] != nullptr && pr.ll[rk ^ 1] != nullptr &&
                  pr.ll[rk ^ 2] != nullptr,
              "PLE TP4 LL requires local and 2 direct peer pointers");
  const auto stream = at::cuda::getCurrentCUDAStream();
  const void* s_ptr = is_bytes ? scale.data_ptr() : nullptr;
  const int m = static_cast<int>(embeddings.size(0));
  const auto* kv_ptr = reinterpret_cast<const half*>(packed_kv.data_ptr());
  auto* cnt_ptr = reinterpret_cast<unsigned*>(cnt.data_ptr<int>());
  auto* dirty_ptr = reinterpret_cast<unsigned*>(dirty_m.data_ptr<int>());
  auto* seq_ptr = reinterpret_cast<unsigned*>(seq.data_ptr<int>());
  if (is_bytes) {
    if (scale.scalar_type() == at::kHalf) {
      ple_kv_proj_tp4_kernel<true, true>
          <<<100, 128, 0, stream>>>(embeddings.data_ptr(), s_ptr, kv_ptr,
                                    cnt_ptr, dirty_ptr, pr, seq_ptr, rk, m);
    } else {
      ple_kv_proj_tp4_kernel<true, false>
          <<<100, 128, 0, stream>>>(embeddings.data_ptr(), s_ptr, kv_ptr,
                                    cnt_ptr, dirty_ptr, pr, seq_ptr, rk, m);
    }
  } else {
    ple_kv_proj_tp4_kernel<false, false>
        <<<100, 128, 0, stream>>>(embeddings.data_ptr(), nullptr, kv_ptr,
                                  cnt_ptr, dirty_ptr, pr, seq_ptr, rk, m);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void ple_kv_proj_local(torch::Tensor key_out, torch::Tensor val_out,
                       torch::Tensor embeddings, torch::Tensor scale,
                       torch::Tensor key_w, torch::Tensor val_w) {
  const int64_t emb_dim = embeddings.dim() == 2 ? embeddings.size(1) : 0;
  TORCH_CHECK(embeddings.is_cuda() && embeddings.dim() == 2 &&
                  embeddings.size(0) >= 1 && embeddings.size(0) <= 64 &&
                  (emb_dim == 1024 || emb_dim == 2048) &&
                  embeddings.is_contiguous(),
              "PLE local KV proj requires contiguous CUDA [1..64, 1024|2048]");
  const bool is_bytes = embeddings.scalar_type() == at::kByte;
  TORCH_CHECK(is_bytes || embeddings.scalar_type() == at::kHalf,
              "PLE local KV proj requires uint8 or float16 embeddings");
  const c10::cuda::CUDAGuard guard(embeddings.device());
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 7 && props->minor == 0, "SM70 required");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(embeddings.data_ptr()) %
                      (is_bytes ? 8 : 16) ==
                  0,
              "PLE embeddings must be aligned");
  if (is_bytes) {
    TORCH_CHECK(scale.is_cuda() && scale.device() == embeddings.device() &&
                    scale.numel() == 1 &&
                    (scale.scalar_type() == at::kHalf ||
                     scale.scalar_type() == at::kFloat),
                "PLE uint8 embeddings require 1-element FP16/FP32 scale");
  }
  const int m = static_cast<int>(embeddings.size(0));
  for (const auto& t : {key_out, val_out, key_w, val_w}) {
    TORCH_CHECK(t.is_cuda() && t.device() == embeddings.device() &&
                    t.scalar_type() == at::kHalf && t.is_contiguous() &&
                    reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                "PLE local KV proj tensors must be aligned FP16");
  }
  const int64_t hd = val_out.dim() == 2 ? val_out.size(1) : 0;
  TORCH_CHECK((hd == 2560 || hd == 2048) &&
                  key_out.sizes() == at::IntArrayRef({m, 4 * hd}) &&
                  val_out.sizes() == at::IntArrayRef({m, hd}) &&
                  key_w.sizes() == at::IntArrayRef({4 * hd, emb_dim}) &&
                  val_w.sizes() == at::IntArrayRef({hd, emb_dim}),
              "Invalid PLE local KV proj shapes");
  const auto stream = at::cuda::getCurrentCUDAStream();
  auto* ko = reinterpret_cast<half*>(key_out.data_ptr());
  auto* vo = reinterpret_cast<half*>(val_out.data_ptr());
  const auto* kw = reinterpret_cast<const half*>(key_w.data_ptr());
  const auto* vw = reinterpret_cast<const half*>(val_w.data_ptr());
#define LAUNCH_PLE_KV_LOCAL(HD_V, EMB_V)                                      \
  do {                                                                        \
    constexpr int kBlocks = (5 * (HD_V)) / 32;                                \
    constexpr int kThreads = (EMB_V) / 8;                                     \
    if (is_bytes) {                                                           \
      if (scale.scalar_type() == at::kHalf) {                                 \
        ple_kv_proj_local_kernel<true, true, HD_V, EMB_V>                     \
            <<<kBlocks, kThreads, 0, stream>>>(ko, vo, embeddings.data_ptr(), \
                                               scale.data_ptr(), kw, vw, m);  \
      } else {                                                                \
        ple_kv_proj_local_kernel<true, false, HD_V, EMB_V>                    \
            <<<kBlocks, kThreads, 0, stream>>>(ko, vo, embeddings.data_ptr(), \
                                               scale.data_ptr(), kw, vw, m);  \
      }                                                                       \
    } else {                                                                  \
      ple_kv_proj_local_kernel<false, false, HD_V, EMB_V>                     \
          <<<kBlocks, kThreads, 0, stream>>>(ko, vo, embeddings.data_ptr(),   \
                                             nullptr, kw, vw, m);             \
    }                                                                         \
  } while (0)
  if (hd == 2560 && emb_dim == 1024) {
    LAUNCH_PLE_KV_LOCAL(2560, 1024);
  } else if (hd == 2048 && emb_dim == 2048) {
    LAUNCH_PLE_KV_LOCAL(2048, 2048);
  } else if (hd == 2048 && emb_dim == 1024) {
    LAUNCH_PLE_KV_LOCAL(2048, 1024);
  } else {
    TORCH_CHECK(false, "Unsupported PLE local KV proj (hd, emb_dim)");
  }
#undef LAUNCH_PLE_KV_LOCAL
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void ple_gate_norm(torch::Tensor gated_value_out, torch::Tensor normalized_out,
                   torch::Tensor hidden_states, torch::Tensor key,
                   torch::Tensor value, int64_t ll_ple_ptr,
                   torch::Tensor ple_seq, torch::Tensor norm_key_w,
                   torch::Tensor norm_query_w, torch::Tensor norm_conv_w,
                   double eps) {
  const int64_t total_hd = hidden_states.dim() == 2 ? hidden_states.size(1) : 0;
  TORCH_CHECK(hidden_states.is_cuda() && hidden_states.dim() == 2 &&
                  hidden_states.size(0) >= 1 &&
                  hidden_states.size(0) <= 32768 &&
                  (total_hd == 10240 || total_hd == 8192),
              "PLE gate+norm requires [1..32768, 8192|10240] hidden_states");
  const int64_t hd = total_hd / 4;
  const c10::cuda::CUDAGuard guard(hidden_states.device());
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 7 && props->minor == 0, "SM70 required");
  for (const auto& t : {gated_value_out, normalized_out, hidden_states,
                        norm_key_w, norm_query_w, norm_conv_w}) {
    TORCH_CHECK(t.is_cuda() && t.device() == hidden_states.device() &&
                    t.scalar_type() == at::kHalf && t.is_contiguous() &&
                    reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                "PLE gate+norm requires aligned contiguous FP16 tensors");
  }
  const int64_t m = hidden_states.size(0);
  TORCH_CHECK(gated_value_out.sizes() == at::IntArrayRef({m, total_hd}) &&
                  normalized_out.sizes() == at::IntArrayRef({m, total_hd}) &&
                  norm_key_w.sizes() == at::IntArrayRef({total_hd}) &&
                  norm_query_w.sizes() == at::IntArrayRef({total_hd}) &&
                  norm_conv_w.sizes() == at::IntArrayRef({total_hd}),
              "Invalid PLE gate+norm shapes");
  const auto stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid(4, static_cast<unsigned>(m));
  if (ll_ple_ptr != 0) {
    TORCH_CHECK(hd == 2560 && m <= kPlePageRows && ple_seq.is_cuda() &&
                    ple_seq.device() == hidden_states.device() &&
                    ple_seq.scalar_type() == at::kInt && ple_seq.numel() >= 1,
                "Invalid PLE gate+norm LL sequence tensor");
    ple_gate_norm_kernel<true, 2560><<<grid, 320, 0, stream>>>(
        reinterpret_cast<half*>(gated_value_out.data_ptr()),
        reinterpret_cast<half*>(normalized_out.data_ptr()),
        reinterpret_cast<const half*>(hidden_states.data_ptr()), nullptr,
        nullptr,
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(ll_ple_ptr)),
        reinterpret_cast<const unsigned*>(ple_seq.data_ptr<int>()),
        reinterpret_cast<const half*>(norm_key_w.data_ptr()),
        reinterpret_cast<const half*>(norm_query_w.data_ptr()),
        reinterpret_cast<const half*>(norm_conv_w.data_ptr()),
        static_cast<float>(eps));
  } else {
    for (const auto& t : {key, value}) {
      TORCH_CHECK(t.is_cuda() && t.device() == hidden_states.device() &&
                      t.scalar_type() == at::kHalf && t.is_contiguous() &&
                      reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                  "PLE gate+norm local key/value must be aligned FP16");
    }
    TORCH_CHECK(key.sizes() == at::IntArrayRef({m, total_hd}) &&
                    value.sizes() == at::IntArrayRef({m, hd}),
                "Invalid PLE gate+norm local key/value shapes");
    if (hd == 2048) {
      ple_gate_norm_kernel<false, 2048><<<grid, 256, 0, stream>>>(
          reinterpret_cast<half*>(gated_value_out.data_ptr()),
          reinterpret_cast<half*>(normalized_out.data_ptr()),
          reinterpret_cast<const half*>(hidden_states.data_ptr()),
          reinterpret_cast<const half*>(key.data_ptr()),
          reinterpret_cast<const half*>(value.data_ptr()), nullptr, nullptr,
          reinterpret_cast<const half*>(norm_key_w.data_ptr()),
          reinterpret_cast<const half*>(norm_query_w.data_ptr()),
          reinterpret_cast<const half*>(norm_conv_w.data_ptr()),
          static_cast<float>(eps));
    } else {
      ple_gate_norm_kernel<false, 2560><<<grid, 320, 0, stream>>>(
          reinterpret_cast<half*>(gated_value_out.data_ptr()),
          reinterpret_cast<half*>(normalized_out.data_ptr()),
          reinterpret_cast<const half*>(hidden_states.data_ptr()),
          reinterpret_cast<const half*>(key.data_ptr()),
          reinterpret_cast<const half*>(value.data_ptr()), nullptr, nullptr,
          reinterpret_cast<const half*>(norm_key_w.data_ptr()),
          reinterpret_cast<const half*>(norm_query_w.data_ptr()),
          reinterpret_cast<const half*>(norm_conv_w.data_ptr()),
          static_cast<float>(eps));
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
__device__ __forceinline__ float ple_e4m3fn_u8_to_f32(uint8_t raw) {
  const uint32_t sign = static_cast<uint32_t>(raw & 0x80u) << 24;
  const uint32_t exp = (raw >> 3) & 0x0Fu;
  const uint32_t mant = raw & 0x07u;
  if (exp == 0x0Fu && mant == 0x07u) {
    return __uint_as_float(0x7fc00000u);
  }
  if (exp == 0u) {
    if (mant == 0u) return __uint_as_float(sign);
    const float sub = static_cast<float>(mant) * 0.001953125f;
    return __uint_as_float(sign | __float_as_uint(sub));
  }
  return __uint_as_float(sign | ((exp + 120u) << 23) | (mant << 20));
}

// Low-CTA (1 CTA per 16 rows = 8 CTAs for M=8) coalesced 16B PCIe pinned-host
// FP8 E4M3FN gather + dequant + optional TP-mask zeroing. Avoids stealing all
// 80 SMs from Layer 0 when overlapping on aux_stream and skips 75% of PCIe
// reads on TP=4 when rows are masked out.
__global__ void ple_gather_pinned_fp8_kernel(
    const uint8_t* __restrict__ host_weight,
    const int64_t* __restrict__ flat_ids,
    const uint8_t* __restrict__ input_mask, const float* __restrict__ scale_f32,
    const half* __restrict__ scale_f16, half* __restrict__ out_flat,
    int num_rows, int emb_dim, int tpr_shift) {
  __shared__ half s_lut[256];
  const float scale =
      scale_f32 ? __ldg(scale_f32) : __half2float(__ldg(scale_f16));
  s_lut[threadIdx.x] = __float2half_rn(
      ple_e4m3fn_u8_to_f32(static_cast<uint8_t>(threadIdx.x)) * scale);
  s_lut[threadIdx.x + 128] = __float2half_rn(
      ple_e4m3fn_u8_to_f32(static_cast<uint8_t>(threadIdx.x + 128)) * scale);
  __syncthreads();

  const int rows_per_cta = 128 >> tpr_shift;
  const int local_row = threadIdx.x >> tpr_shift;
  const int vec_idx = threadIdx.x & ((1 << tpr_shift) - 1);
  const int row = blockIdx.x * rows_per_cta + local_row;
  if (row >= num_rows) return;

  uint4* const out_u4 =
      reinterpret_cast<uint4*>(out_flat + static_cast<size_t>(row) * emb_dim) +
      vec_idx * 2;
  if (input_mask != nullptr && __ldg(input_mask + row) != 0) {
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    out_u4[0] = z;
    out_u4[1] = z;
    return;
  }

  const int64_t local_idx = __ldg(flat_ids + row);
  const uint4 raw16 = *reinterpret_cast<const uint4*>(
      host_weight + static_cast<size_t>(local_idx) * emb_dim + vec_idx * 16);
  const uint32_t words[4] = {raw16.x, raw16.y, raw16.z, raw16.w};
  half out_h[16];
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const uint32_t v = words[w];
    out_h[w * 4 + 0] = s_lut[v & 0xFFu];
    out_h[w * 4 + 1] = s_lut[(v >> 8) & 0xFFu];
    out_h[w * 4 + 2] = s_lut[(v >> 16) & 0xFFu];
    out_h[w * 4 + 3] = s_lut[(v >> 24) & 0xFFu];
  }
  out_u4[0] = *reinterpret_cast<const uint4*>(&out_h[0]);
  out_u4[1] = *reinterpret_cast<const uint4*>(&out_h[8]);
}

void ple_gather_pinned_fp8(int64_t host_ptr, torch::Tensor flat_ids,
                           std::optional<torch::Tensor> input_mask,
                           torch::Tensor weight_scale, torch::Tensor out_flat) {
  const c10::cuda::CUDAGuard device_guard(out_flat.device());
  TORCH_CHECK(host_ptr != 0, "Invalid PLE pinned host pointer");
  TORCH_CHECK(out_flat.is_cuda() && out_flat.scalar_type() == at::kHalf &&
                  out_flat.is_contiguous() && out_flat.dim() == 2,
              "out_flat must be contiguous 2D CUDA FP16");
  TORCH_CHECK(flat_ids.is_cuda() && flat_ids.scalar_type() == at::kLong &&
                  flat_ids.is_contiguous() && flat_ids.dim() == 1,
              "flat_ids must be contiguous 1D CUDA int64");
  const int num_rows = static_cast<int>(flat_ids.size(0));
  const int emb_dim = static_cast<int>(out_flat.size(1));
  TORCH_CHECK(
      out_flat.size(0) == num_rows && emb_dim > 0 && (emb_dim % 16) == 0,
      "Invalid PLE gather shape");
  const int threads_per_row = emb_dim >> 4;
  TORCH_CHECK(threads_per_row <= 128 && (128 % threads_per_row) == 0,
              "Unsupported PLE emb_dim for 128-thread gather");
  const uint8_t* mask_ptr = nullptr;
  if (input_mask.has_value()) {
    TORCH_CHECK(
        input_mask->is_cuda() && input_mask->scalar_type() == at::kBool &&
            input_mask->is_contiguous() && input_mask->numel() == num_rows,
        "Invalid PLE input_mask");
    mask_ptr = reinterpret_cast<const uint8_t*>(input_mask->data_ptr<bool>());
  }
  const float* sc_f32 = weight_scale.scalar_type() == at::kFloat
                            ? weight_scale.data_ptr<float>()
                            : nullptr;
  const half* sc_f16 =
      weight_scale.scalar_type() == at::kHalf
          ? reinterpret_cast<const half*>(weight_scale.data_ptr())
          : nullptr;
  TORCH_CHECK(sc_f32 != nullptr || sc_f16 != nullptr,
              "PLE weight_scale must be float32 or float16");
  const int rows_per_cta = 128 / threads_per_row;
  const int grid = (num_rows + rows_per_cta - 1) / rows_per_cta;
  if (grid <= 0) return;
  const auto stream = at::cuda::getCurrentCUDAStream();
  ple_gather_pinned_fp8_kernel<<<grid, 128, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(host_ptr)),
      flat_ids.data_ptr<int64_t>(), mask_ptr, sc_f32, sc_f16,
      reinterpret_cast<half*>(out_flat.data_ptr()), num_rows, emb_dim,
      __builtin_ctz(threads_per_row));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
TORCH_LIBRARY_FRAGMENT(_C, m) {
  m.def(
      "qwen38_ple_gather_pinned_fp8_sm70_out(int host_ptr, Tensor flat_ids, "
      "Tensor? input_mask, Tensor weight_scale, Tensor(a!) out_flat) -> ()");
  m.def(
      "qwen38_ple_spec_sm70_out(Tensor(a!) output, Tensor(b!) state, Tensor x, "
      "Tensor weight, Tensor ids, Tensor starts, Tensor accepted) -> ()");
  m.def(
      "qwen38_ple_spec_add_sm70_out(Tensor(a!) residual_inout, Tensor(b!) "
      "state, Tensor x, Tensor weight, Tensor ids, Tensor starts, Tensor "
      "accepted) -> ()");
  m.def(
      "qwen38_ple_kv_proj_tp4_sm70_out(Tensor embeddings, Tensor scale, "
      "Tensor packed_kv, Tensor(a!) cnt, Tensor(b!) dirty_m, int[] ll_ptrs, "
      "Tensor(c!) seq, int logical_rank) -> ()");
  m.def(
      "qwen38_ple_kv_proj_local_sm70_out(Tensor(a!) key_out, Tensor(b!) "
      "val_out, Tensor embeddings, Tensor scale, Tensor key_w, Tensor val_w) "
      "-> ()");
  m.def(
      "qwen38_ple_gate_norm_sm70_out(Tensor(a!) gated_value_out, Tensor(b!) "
      "normalized_out, Tensor hidden_states, Tensor key, Tensor value, int "
      "ll_ple_ptr, Tensor ple_seq, Tensor norm_key_w, Tensor norm_query_w, "
      "Tensor norm_conv_w, float eps) -> ()");
}
TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("qwen38_ple_gather_pinned_fp8_sm70_out", &ple_gather_pinned_fp8);
  m.impl("qwen38_ple_spec_sm70_out", &ple_spec_conv);
  m.impl("qwen38_ple_spec_add_sm70_out", &ple_spec_conv_add);
  m.impl("qwen38_ple_kv_proj_tp4_sm70_out", &ple_kv_proj_tp4);
  m.impl("qwen38_ple_kv_proj_local_sm70_out", &ple_kv_proj_local);
  m.impl("qwen38_ple_gate_norm_sm70_out", &ple_gate_norm);
}
