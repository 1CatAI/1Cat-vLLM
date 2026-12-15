// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 FP8-QPN8 SOTA Small-M (M = 1..40) HMMA884 Kernels (SM70).
//
// Closes the FP8 dense decode/spec gap on Volta SM70 using unified QPN8
// dequantization from `sm70_weight_loaders.cuh`:
//   - M = 1..8  : Zero-HMUL2 inner loop (FP32 block scale applied once per
//                 block_k), Multi-Weight (1..4) + Multi-Out (1..4), Fused
//                 Gate+Up+SiLU-Mul, Fused QKV+Z+FP16-BA single-wave kernel,
//                 and DirectPush 1-Hop NVLink (TP2/TP4).
//   - M = 9..40 : K16-packed software-pipelined cooperative batch (RowTiles
//                 2..5, Multi-Weight/Multi-Out/DirectPush) + Quadpair-split
//                 gated SiLU-Mul with optional out_k16 twin.
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0.

#include "dense_tiled_hmma.cuh"

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::MmaAcc8;
using onecat::sm70::qpn8_col_from_lane;
using onecat::sm70::silu_f32;
using onecat::sm70::warp_reduce_sum;
using onecat::sm70::dense_detail::MultiOutPod;
using onecat::sm70::dense_detail::MultiWeightPod;
using onecat::sm70::dense_detail::ResolvedWeightTile;
using onecat::sm70::dense_detail::resolve_out_tile;
using onecat::sm70::dense_detail::resolve_weight_tile;
using onecat::sm70::nvfp4_detail::DirectPushMailbox;
using onecat::sm70::nvfp4_detail::dp_escape_u16;
using onecat::sm70::nvfp4_detail::dp_ld_cv_u32;
using onecat::sm70::nvfp4_detail::dp_st_vol_v4;
using onecat::sm70::nvfp4_detail::k16_half_index;
using onecat::sm70::nvfp4_detail::pack_h2_u32;
namespace wload = onecat::sm70::wload;

__device__ __forceinline__ void apply_scale_half2x4(half2& h0, half2& h1,
                                                    half2& h2, half2& h3,
                                                    float sc, half2 sc2,
                                                    bool fast_sc) {
  if (fast_sc) {
    h0 = __hmul2(h0, sc2);
    h1 = __hmul2(h1, sc2);
    h2 = __hmul2(h2, sc2);
    h3 = __hmul2(h3, sc2);
  } else {
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    const float2 f2 = __half22float2(h2);
    const float2 f3 = __half22float2(h3);
    h0 = __floats2half2_rn(f0.x * sc, f0.y * sc);
    h1 = __floats2half2_rn(f1.x * sc, f1.y * sc);
    h2 = __floats2half2_rn(f2.x * sc, f2.y * sc);
    h3 = __floats2half2_rn(f3.x * sc, f3.y * sc);
  }
}

__device__ __forceinline__ void acc_fma_scale(MmaAcc8& dst, const MmaAcc8& src,
                                              float sc) {
  dst.v0 = fmaf(src.v0, sc, dst.v0);
  dst.v1 = fmaf(src.v1, sc, dst.v1);
  dst.v2 = fmaf(src.v2, sc, dst.v2);
  dst.v3 = fmaf(src.v3, sc, dst.v3);
  dst.v4 = fmaf(src.v4, sc, dst.v4);
  dst.v5 = fmaf(src.v5, sc, dst.v5);
  dst.v6 = fmaf(src.v6, sc, dst.v6);
  dst.v7 = fmaf(src.v7, sc, dst.v7);
}

// Compute FP8-QPN8 M<=8 warp K-slice [g_begin, g_end) with ZERO inner-loop
// HMUL2: accumulates unscaled FP32 over each block_k segment and multiplies
// once per block_k in FP32 (`w_scales[nb * num_kb + kb] * 256.0f`).
__device__ __forceinline__ MmaAcc8 fp8_qpn8_m8_kslice(
    const uint4* __restrict__ code_ptr, const float* __restrict__ scale_row,
    const half* __restrict__ a_ptr, int g_begin, int g_end, int groups_per_kb) {
  MmaAcc8 total;
  total.zero();
  if (g_begin >= g_end) {
    return total;
  }
  MmaAcc8 blk;
  blk.zero();

  const bool kb_pow2 = ((groups_per_kb & (groups_per_kb - 1)) == 0);
  const int kb_shift = kb_pow2 ? (31 - __clz(groups_per_kb)) : 0;
  int cur_kb = kb_pow2 ? (g_begin >> kb_shift) : (g_begin / groups_per_kb);
  int next_kb_g = (cur_kb + 1) * groups_per_kb;

  uint4 cur_q = __ldg(code_ptr);
  code_ptr += 32;

#pragma unroll 1
  for (int g = g_begin; g < g_end; ++g) {
    uint4 next_q;
    if (g + 1 < g_end) {
      next_q = __ldg(code_ptr);
      code_ptr += 32;
    }
    const uint4 a01 = __ldg(reinterpret_cast<const uint4*>(a_ptr));
    const uint4 a23 = __ldg(reinterpret_cast<const uint4*>(a_ptr + 8));
    half2 w0, w1, w2, w3;
    wload::dequant_fp8_qpn8_x8(make_uint2(cur_q.x, cur_q.y), w0, w1, w2, w3);
    blk.mma(a01.x, a01.y, pack_h2_u32(w0), pack_h2_u32(w1));
    blk.mma(a01.z, a01.w, pack_h2_u32(w2), pack_h2_u32(w3));
    wload::dequant_fp8_qpn8_x8(make_uint2(cur_q.z, cur_q.w), w0, w1, w2, w3);
    blk.mma(a23.x, a23.y, pack_h2_u32(w0), pack_h2_u32(w1));
    blk.mma(a23.z, a23.w, pack_h2_u32(w2), pack_h2_u32(w3));
    a_ptr += 16;
    if (g + 1 < g_end) {
      cur_q = next_q;
    }

    if (g + 1 == next_kb_g || g + 1 == g_end) {
      const float sc = __ldg(scale_row + cur_kb) * 256.0f;
      acc_fma_scale(total, blk, sc);
      blk.zero();
      ++cur_kb;
      next_kb_g += groups_per_kb;
    }
  }
  return total;
}

__device__ __forceinline__ float dot8_u4_w_f32(uint4 a4, float2 w0, float2 w1,
                                               float2 w2, float2 w3) {
  const float2 a0 = __half22float2(*reinterpret_cast<const half2*>(&a4.x));
  const float2 a1 = __half22float2(*reinterpret_cast<const half2*>(&a4.y));
  const float2 a2 = __half22float2(*reinterpret_cast<const half2*>(&a4.z));
  const float2 a3 = __half22float2(*reinterpret_cast<const half2*>(&a4.w));
  return fmaf(a0.x, w0.x,
              fmaf(a0.y, w0.y,
                   fmaf(a1.x, w1.x,
                        fmaf(a1.y, w1.y,
                             fmaf(a2.x, w2.x,
                                  fmaf(a2.y, w2.y,
                                       fmaf(a3.x, w3.x, a3.y * w3.y)))))));
}

// ============================================================================
// 1. M = 1..8 FP8-QPN8 Projection (MultiWeight + MultiOut + DirectPush)
// ============================================================================
template <int FixedK, int TileCols, int SplitK, bool DirectPush, int PushWorld,
          bool MultiOut, bool Grouped2 = false>
__global__
__launch_bounds__(TileCols* SplitK,
                  (TileCols == 32 && SplitK >= 12) ? 2 : 3)
    void fp8_qpn8_proj_m8_sm70_kernel(const half* __restrict__ input,
                                      MultiWeightPod mw, MultiOutPod mo,
                                      int32_t n_total, int32_t k_arg,
                                      int32_t m, DirectPushMailbox mb) {
  static_assert(TileCols == 16 || TileCols == 32);
  static_assert(!DirectPush || (TileCols == 32 && SplitK >= 8 && !MultiOut));
  constexpr int kQuadsPerTile = TileCols / 8;
  __shared__ float partials[SplitK][8 * TileCols];
  __shared__ uint32_t s_slot;
  if constexpr (DirectPush) {
    if (threadIdx.x == 0) {
      s_slot = (dp_ld_cv_u32(mb.push_gen) + 1u) & 1u;
    }
  }

  const int k = (FixedK > 0) ? FixedK : k_arg;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int qp = (lane >> 2) & 3;
  const int warp =
      (static_cast<int>(threadIdx.x) >> 5) * (32 / TileCols) +
      (qp / kQuadsPerTile);
  const int out_tile = static_cast<int>(blockIdx.x);
  const int global_col0 = out_tile * TileCols;
  const int global_tile_col = global_col0 & ~31;

  const ResolvedWeightTile wt = resolve_weight_tile(mw, global_tile_col);
  if (!wt.valid) return;

  const int mapped_lane =
      (lane & 19) |
      (((qp % kQuadsPerTile) + (out_tile % (32 / TileCols)) * kQuadsPerTile)
       << 2);
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int safe_row = (local_row < m) ? local_row : 0;

  const int groups_k16 = k >> 4;
  const int per_warp = groups_k16 / SplitK;
  const int g_begin = warp * per_warp;
  const int g_end = (warp + 1 == SplitK) ? groups_k16 : (g_begin + per_warp);

  const int local_tile = wt.local_row0 >> 5;
  const int bn = (mw.block_n > 0) ? mw.block_n : 128;
  const int bk = (mw.block_k > 0) ? mw.block_k : 128;
  const int groups_per_kb = bk >> 4;
  const int num_kb = ceil_div(k, bk);
  const int nb = (bn == 128) ? (wt.local_row0 >> 7) : (wt.local_row0 / bn);

  const uint4* code_ptr =
      reinterpret_cast<const uint4*>(wt.codes) +
      (static_cast<size_t>(local_tile) * groups_k16 + g_begin) * 32u +
      mapped_lane;
  const float* scale_row = reinterpret_cast<const float*>(wt.scales) +
                           static_cast<size_t>(nb) * num_kb;
  const half* a_base = input;
  if constexpr (Grouped2) {
    if (global_col0 >= (n_total >> 1)) {
      a_base += static_cast<size_t>(m) * static_cast<size_t>(k);
    }
  }
  const half* a_ptr =
      a_base + static_cast<size_t>(safe_row) * k + static_cast<size_t>(g_begin) * 16;

  MmaAcc8 total =
      fp8_qpn8_m8_kslice(code_ptr, scale_row, a_ptr, g_begin, g_end,
                         groups_per_kb);
  total.store_smem_tile<TileCols>(partials[warp], 0, lane);
  __syncthreads();

  if constexpr (DirectPush) {
    const int e = static_cast<int>(threadIdx.x);
    if (e < 256) {
      const int row = e >> 5;
      const int lane_col = e & 31;
      if (row < m) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < SplitK; ++w) sum += partials[w][e];
        const half out_h = __float2half_rn(sum);
        mo.outs[0][static_cast<size_t>(row) * n_total + global_col0 +
                   lane_col] = out_h;

        const uint16_t bits = dp_escape_u16(__half_as_ushort(out_h));
        const unsigned hi = __shfl_down_sync(0xffffffffu, bits, 1);
        const unsigned w0 = static_cast<unsigned>(bits) | (hi << 16);
        const unsigned w1 = __shfl_down_sync(0xffffffffu, w0, 2);
        const unsigned w2 = __shfl_down_sync(0xffffffffu, w0, 4);
        const unsigned w3 = __shfl_down_sync(0xffffffffu, w0, 6);
        if ((lane_col & 7) == 0) {
          const uint32_t slot = s_slot;
          const size_t pack = static_cast<size_t>(row) * (n_total >> 3) +
                              static_cast<size_t>(out_tile) * 4u +
                              static_cast<size_t>(lane_col >> 3);
          const uint4 pack_v4 = make_uint4(w0, w1, w2, w3);
          uint4* const tx0 = (slot == 0u) ? mb.slot0[0] : mb.slot1[0];
          dp_st_vol_v4(tx0 + pack, pack_v4);
          if constexpr (PushWorld == 4) {
            uint4* const tx1 = (slot == 0u) ? mb.slot0[1] : mb.slot1[1];
            uint4* const tx2 = (slot == 0u) ? mb.slot0[2] : mb.slot1[2];
            dp_st_vol_v4(tx1 + pack, pack_v4);
            dp_st_vol_v4(tx2 + pack, pack_v4);
          }
        }
      }
    }
  } else {
    half* dst = mo.outs[0];
    int32_t dst_stride = n_total;
    int32_t dst_col0 = global_col0;
    if constexpr (MultiOut) {
      resolve_out_tile(mo, global_col0, dst, dst_stride, dst_col0);
      if (dst == nullptr) return;
    }
    for (int e = static_cast<int>(threadIdx.x); e < 8 * TileCols;
         e += static_cast<int>(blockDim.x)) {
      const int row = e / TileCols;
      if (row < m) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < SplitK; ++w) sum += partials[w][e];
        dst[static_cast<size_t>(row) * dst_stride + dst_col0 + (e % TileCols)] =
            __float2half_rn(sum);
      }
    }
  }
}

// ============================================================================
// 2. M = 1..8 Fused Multi-Weight FP8-QPN8 + FP16 BA Single-Wave Kernel
//    Hides 24 in_proj_ba CTAs in the free tail slots of 128 QKV+Z CTAs!
// ============================================================================
template <int FixedK>
__global__ __launch_bounds__(512, 2) void fp8_qpn8_multi_ba_m8_sm70_kernel(
    const half* __restrict__ input, MultiWeightPod mw, MultiOutPod mo,
    const half* __restrict__ ba_weight, half* __restrict__ out_ba,
    int32_t n_qpn, int32_t n_ba, int32_t k_arg, int32_t m) {
  constexpr int kSplitK = 16;
  __shared__ float partials[kSplitK][8 * 32];

  const int k = (FixedK > 0) ? FixedK : k_arg;
  const int n_tiles = n_qpn >> 5;
  const int out_tile = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (out_tile >= n_tiles) {
    const int ba_col = out_tile - n_tiles;
    if (ba_col >= n_ba) return;
    const int vec_k = k >> 3;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(
        ba_weight + static_cast<size_t>(ba_col) * k);
    const uint4* a_u4 = reinterpret_cast<const uint4*>(input);

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    for (int kv = tid; kv < vec_k; kv += 512) {
      const uint4 wv = __ldcs(w_u4 + kv);
      const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
      const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
      const float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&wv.z));
      const float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&wv.w));
      s0 += dot8_u4_w_f32(__ldg(a_u4 + kv), w0, w1, w2, w3);
      if (1 < m) s1 += dot8_u4_w_f32(__ldg(a_u4 + static_cast<size_t>(1) * vec_k + kv), w0, w1, w2, w3);
      if (2 < m) s2 += dot8_u4_w_f32(__ldg(a_u4 + static_cast<size_t>(2) * vec_k + kv), w0, w1, w2, w3);
      if (3 < m) s3 += dot8_u4_w_f32(__ldg(a_u4 + static_cast<size_t>(3) * vec_k + kv), w0, w1, w2, w3);
      if (4 < m) s4 += dot8_u4_w_f32(__ldg(a_u4 + static_cast<size_t>(4) * vec_k + kv), w0, w1, w2, w3);
      if (5 < m) s5 += dot8_u4_w_f32(__ldg(a_u4 + static_cast<size_t>(5) * vec_k + kv), w0, w1, w2, w3);
      if (6 < m) s6 += dot8_u4_w_f32(__ldg(a_u4 + static_cast<size_t>(6) * vec_k + kv), w0, w1, w2, w3);
      if (7 < m) s7 += dot8_u4_w_f32(__ldg(a_u4 + static_cast<size_t>(7) * vec_k + kv), w0, w1, w2, w3);
    }
    s0 = warp_reduce_sum(s0);
    if (1 < m) s1 = warp_reduce_sum(s1);
    if (2 < m) s2 = warp_reduce_sum(s2);
    if (3 < m) s3 = warp_reduce_sum(s3);
    if (4 < m) s4 = warp_reduce_sum(s4);
    if (5 < m) s5 = warp_reduce_sum(s5);
    if (6 < m) s6 = warp_reduce_sum(s6);
    if (7 < m) s7 = warp_reduce_sum(s7);

    if (lane == 0) {
      partials[warp][0] = s0;
      if (1 < m) partials[warp][1] = s1;
      if (2 < m) partials[warp][2] = s2;
      if (3 < m) partials[warp][3] = s3;
      if (4 < m) partials[warp][4] = s4;
      if (5 < m) partials[warp][5] = s5;
      if (6 < m) partials[warp][6] = s6;
      if (7 < m) partials[warp][7] = s7;
    }
    __syncthreads();
    if (tid < m) {
      float tot = 0.0f;
#pragma unroll
      for (int w = 0; w < kSplitK; ++w) tot += partials[w][tid];
      out_ba[static_cast<size_t>(tid) * n_ba + ba_col] = __float2half_rn(tot);
    }
    return;
  }

  const int global_col0 = out_tile * 32;
  const ResolvedWeightTile wt = resolve_weight_tile(mw, global_col0);
  if (!wt.valid) return;

  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int safe_row = (local_row < m) ? local_row : 0;
  const int groups_k16 = k >> 4;
  const int per_warp = groups_k16 / kSplitK;
  const int g_begin = warp * per_warp;
  const int g_end = (warp + 1 == kSplitK) ? groups_k16 : (g_begin + per_warp);

  const int local_tile = wt.local_row0 >> 5;
  const int bn = (mw.block_n > 0) ? mw.block_n : 128;
  const int bk = (mw.block_k > 0) ? mw.block_k : 128;
  const int groups_per_kb = bk >> 4;
  const int num_kb = ceil_div(k, bk);
  const int nb = (bn == 128) ? (wt.local_row0 >> 7) : (wt.local_row0 / bn);

  const uint4* code_ptr =
      reinterpret_cast<const uint4*>(wt.codes) +
      (static_cast<size_t>(local_tile) * groups_k16 + g_begin) * 32u + lane;
  const float* scale_row = reinterpret_cast<const float*>(wt.scales) +
                           static_cast<size_t>(nb) * num_kb;
  const half* a_ptr =
      input + static_cast<size_t>(safe_row) * k + static_cast<size_t>(g_begin) * 16;

  MmaAcc8 total =
      fp8_qpn8_m8_kslice(code_ptr, scale_row, a_ptr, g_begin, g_end,
                         groups_per_kb);
  total.store_smem_tile<32>(partials[warp], 0, lane);
  __syncthreads();

  half* dst = nullptr;
  int32_t dst_stride = 0;
  int32_t dst_col0 = 0;
  resolve_out_tile(mo, global_col0, dst, dst_stride, dst_col0);
  if (dst == nullptr) return;

  if (tid < 256) {
    const int row = tid >> 5;
    if (row < m) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < kSplitK; ++w) sum += partials[w][tid];
      dst[static_cast<size_t>(row) * dst_stride + dst_col0 + (tid & 31)] =
          __float2half_rn(sum);
    }
  }
}

// ============================================================================
// 3. M = 1..8 Fused Gate + Up + SiLU-Mul FP8-QPN8 Kernel
// ============================================================================
template <int FixedK, int TileCols>
__global__ __launch_bounds__(TileCols * 16, (TileCols == 32) ? 2 : 4)
    void fp8_qpn8_gated_proj_m8_sm70_kernel(const half* __restrict__ input,
                                            MultiWeightPod mw,
                                            half* __restrict__ output,
                                            int32_t hidden, int32_t k_arg,
                                            int32_t m) {
  static_assert(TileCols == 16 || TileCols == 32);
  constexpr int kSplitK = 8;
  constexpr int kQuadsPerTile = TileCols / 8;
  __shared__ float partials[2][kSplitK][8 * TileCols];

  const int k = (FixedK > 0) ? FixedK : k_arg;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int qp = (lane >> 2) & 3;
  const int eff_warp =
      (static_cast<int>(threadIdx.x) >> 5) * (32 / TileCols) +
      (qp / kQuadsPerTile);
  const int proj = (eff_warp >= kSplitK) ? 1 : 0;
  const int warp = eff_warp - proj * kSplitK;

  const int out_tile = static_cast<int>(blockIdx.x);
  const int global_tile_col =
      ((out_tile * TileCols) & ~31) + proj * hidden;
  const ResolvedWeightTile wt = resolve_weight_tile(mw, global_tile_col);
  if (!wt.valid) return;

  const int mapped_lane =
      (lane & 19) |
      (((qp % kQuadsPerTile) + (out_tile % (32 / TileCols)) * kQuadsPerTile)
       << 2);
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int safe_row = (local_row < m) ? local_row : 0;

  const int groups_k16 = k >> 4;
  const int per_warp = groups_k16 / kSplitK;
  const int g_begin = warp * per_warp;
  const int g_end = (warp + 1 == kSplitK) ? groups_k16 : (g_begin + per_warp);

  const int local_tile = wt.local_row0 >> 5;
  const int bn = (mw.block_n > 0) ? mw.block_n : 128;
  const int bk = (mw.block_k > 0) ? mw.block_k : 128;
  const int groups_per_kb = bk >> 4;
  const int num_kb = ceil_div(k, bk);
  const int nb = (bn == 128) ? (wt.local_row0 >> 7) : (wt.local_row0 / bn);

  const uint4* code_ptr =
      reinterpret_cast<const uint4*>(wt.codes) +
      (static_cast<size_t>(local_tile) * groups_k16 + g_begin) * 32u +
      mapped_lane;
  const float* scale_row = reinterpret_cast<const float*>(wt.scales) +
                           static_cast<size_t>(nb) * num_kb;
  const half* a_ptr =
      input + static_cast<size_t>(safe_row) * k + static_cast<size_t>(g_begin) * 16;

  MmaAcc8 total =
      fp8_qpn8_m8_kslice(code_ptr, scale_row, a_ptr, g_begin, g_end,
                         groups_per_kb);
  total.store_smem_tile<TileCols>(partials[proj][warp], 0, lane);
  __syncthreads();

  for (int e = static_cast<int>(threadIdx.x); e < 8 * TileCols;
       e += static_cast<int>(blockDim.x)) {
    const int row = e / TileCols;
    if (row < m) {
      float sg = 0.0f, su = 0.0f;
#pragma unroll
      for (int w = 0; w < kSplitK; ++w) {
        sg += partials[0][w][e];
        su += partials[1][w][e];
      }
      output[static_cast<size_t>(row) * hidden + out_tile * TileCols +
             (e % TileCols)] = __float2half_rn(silu_f32(sg) * su);
    }
  }
}

// ============================================================================
// 4. M = 9..48 Direct Row-Major / K16-Packed Cooperative Batch FP8-QPN8 Kernel
//    Supports Split in {4,8,16}, RowTiles=2..6, MultiWeight, MultiOut,
//    DirectPush, zero pack_k16 launch on row-major FP16 input (lmem == 0).
// ============================================================================
template <int Split, int RowTiles, int TileCols, int MinBlocks,
          bool DirectPush, int PushWorld, bool MultiOut, bool Grouped2 = false>
__global__ __launch_bounds__(Split* TileCols, MinBlocks)
    void fp8_qpn8_coop_batch_sm70_kernel(const half* __restrict__ input_ptr,
                                         MultiWeightPod mw, MultiOutPod mo,
                                         int32_t n_total, int32_t k, int32_t m,
                                         int32_t a_row_stride, int32_t a_g_step,
                                         DirectPushMailbox mb) {
  static_assert(RowTiles >= 2 && RowTiles <= 6);
  static_assert(TileCols == 16 || TileCols == 32);
  static_assert(!DirectPush ||
                (TileCols == 32 && (Split == 8 || Split == 16) && !MultiOut));
  constexpr int kQuadsPerTile = TileCols / 8;
  __shared__ float partial[Split][8 * TileCols];
  __shared__ uint32_t s_slot;
  if constexpr (DirectPush) {
    if (threadIdx.x == 0) {
      s_slot = (dp_ld_cv_u32(mb.push_gen) + 1u) & 1u;
    }
  }

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int qp = (lane >> 2) & 3;
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int warp =
      (static_cast<int>(threadIdx.x) >> 5) * (32 / TileCols) +
      (qp / kQuadsPerTile);
  const int row_base = static_cast<int>(blockIdx.x) * RowTiles * 8;
  const int out_tile = static_cast<int>(blockIdx.y);
  const int global_col0 = out_tile * TileCols;
  const int global_tile_col = global_col0 & ~31;

  const ResolvedWeightTile wt = resolve_weight_tile(mw, global_tile_col);
  if (!wt.valid) return;

  const int mapped_lane =
      (lane & 19) |
      (((qp % kQuadsPerTile) + (out_tile % (32 / TileCols)) * kQuadsPerTile)
       << 2);

  const int groups_k16 = k >> 4;
  const int per_warp = groups_k16 / Split;
  const int g_begin = warp * per_warp;
  const int g_end = (warp + 1 == Split) ? groups_k16 : (g_begin + per_warp);

  const int local_tile = wt.local_row0 >> 5;
  const int bn = (mw.block_n > 0) ? mw.block_n : 128;
  const int bk = (mw.block_k > 0) ? mw.block_k : 128;
  const int groups_per_kb = bk >> 4;
  const bool kb_pow2 = ((groups_per_kb & (groups_per_kb - 1)) == 0);
  const int kb_shift = kb_pow2 ? (31 - __clz(groups_per_kb)) : 0;
  const int num_kb = ceil_div(k, bk);
  const int nb = (bn == 128) ? (wt.local_row0 >> 7)
                             : ((bn == 32) ? (wt.local_row0 >> 5)
                                           : (wt.local_row0 / bn));

  const uint4* code_ptr =
      reinterpret_cast<const uint4*>(wt.codes) +
      (static_cast<size_t>(local_tile) * groups_k16 + g_begin) * 32u +
      mapped_lane;
  const float* scale_row = reinterpret_cast<const float*>(wt.scales) +
                           static_cast<size_t>(nb) * num_kb;

  const int r0 = row_base + local_row;
  const int r1 = row_base + 8 + local_row;
  const int r2 = row_base + 16 + local_row;
  const int r3 = row_base + 24 + local_row;
  const int r4 = row_base + 32 + local_row;
  const int r5 = row_base + 40 + local_row;
  const int32_t off0 = ((r0 < m) ? r0 : 0) * a_row_stride;
  const int32_t off1 = ((r1 < m) ? r1 : 0) * a_row_stride;
  const int32_t off2 = ((r2 < m) ? r2 : 0) * a_row_stride;
  const int32_t off3 = ((r3 < m) ? r3 : 0) * a_row_stride;
  const int32_t off4 = ((r4 < m) ? r4 : 0) * a_row_stride;
  const int32_t off5 = ((r5 < m) ? r5 : 0) * a_row_stride;

  MmaAcc8 acc0, acc1, acc2, acc3, acc4, acc5;
  acc0.zero();
  acc1.zero();
  if constexpr (RowTiles >= 3) acc2.zero();
  if constexpr (RowTiles >= 4) acc3.zero();
  if constexpr (RowTiles >= 5) acc4.zero();
  if constexpr (RowTiles >= 6) acc5.zero();

  auto run_half_k = [&](uint2 q8, float sc, half2 sc2, bool fast_sc,
                        const half* a_half) {
    half2 w0, w1, w2, w3;
    wload::dequant_fp8_qpn8_x8(q8, w0, w1, w2, w3);
    apply_scale_half2x4(w0, w1, w2, w3, sc, sc2, fast_sc);
    const uint32_t b0 = pack_h2_u32(w0), b1 = pack_h2_u32(w1);
    const uint32_t b2 = pack_h2_u32(w2), b3 = pack_h2_u32(w3);

    const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(a_half + off0));
    const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(a_half + off1));
    acc0.mma(a0.x, a0.y, b0, b1);
    acc1.mma(a1.x, a1.y, b0, b1);
    if constexpr (RowTiles >= 3) {
      const uint4 a2 = __ldg(reinterpret_cast<const uint4*>(a_half + off2));
      acc2.mma(a2.x, a2.y, b0, b1);
      acc0.mma(a0.z, a0.w, b2, b3);
      acc1.mma(a1.z, a1.w, b2, b3);
      acc2.mma(a2.z, a2.w, b2, b3);
    } else {
      acc0.mma(a0.z, a0.w, b2, b3);
      acc1.mma(a1.z, a1.w, b2, b3);
    }
    if constexpr (RowTiles >= 4) {
      const uint4 a3 = __ldg(reinterpret_cast<const uint4*>(a_half + off3));
      acc3.mma(a3.x, a3.y, b0, b1);
      if constexpr (RowTiles >= 5) {
        const uint4 a4 = __ldg(reinterpret_cast<const uint4*>(a_half + off4));
        acc4.mma(a4.x, a4.y, b0, b1);
        acc3.mma(a3.z, a3.w, b2, b3);
        acc4.mma(a4.z, a4.w, b2, b3);
      } else {
        acc3.mma(a3.z, a3.w, b2, b3);
      }
    }
    if constexpr (RowTiles >= 6) {
      const uint4 a5 = __ldg(reinterpret_cast<const uint4*>(a_half + off5));
      acc5.mma(a5.x, a5.y, b0, b1);
      acc5.mma(a5.z, a5.w, b2, b3);
    }
  };

  if (g_begin < g_end) {
    const size_t a_step = static_cast<size_t>(a_g_step);
    const half* in_base = input_ptr;
    if constexpr (Grouped2) {
      if (global_col0 >= (n_total >> 1)) {
        in_base += static_cast<size_t>(m) * static_cast<size_t>(k);
      }
    }
    const half* a_group = in_base + static_cast<size_t>(g_begin) * a_step;
    uint4 cur_q = __ldcs(code_ptr);
    code_ptr += 32;
    int prev_kb = -1;
    float cur_sc = 0.0f;
    half2 cur_sc2 = __float2half2_rn(0.0f);
    bool cur_fast = false;
#pragma unroll 1
    for (int g = g_begin; g < g_end; ++g) {
      uint4 next_q;
      if (g + 1 < g_end) {
        next_q = __ldcs(code_ptr);
        code_ptr += 32;
      }
      const int kb = kb_pow2 ? (g >> kb_shift) : (g / groups_per_kb);
      if (kb != prev_kb) {
        cur_sc = __ldg(scale_row + kb) * 256.0f;
        const float asc = fabsf(cur_sc);
        cur_fast = (asc >= 1e-4f && asc <= 32768.0f);
        if (cur_fast) cur_sc2 = __float2half2_rn(cur_sc);
        prev_kb = kb;
      }
      run_half_k(make_uint2(cur_q.x, cur_q.y), cur_sc, cur_sc2, cur_fast,
                 a_group);
      run_half_k(make_uint2(cur_q.z, cur_q.w), cur_sc, cur_sc2, cur_fast,
                 a_group + 8);
      a_group += a_step;
      if (g + 1 < g_end) {
        cur_q = next_q;
      }
    }
  }

  half* dst = mo.outs[0];
  int32_t dst_stride = n_total;
  int32_t dst_col0 = global_col0;
  if constexpr (MultiOut) {
    resolve_out_tile(mo, global_col0, dst, dst_stride, dst_col0);
    if (dst == nullptr) return;
  }

  auto emit_tile = [&](const MmaAcc8& acc, int tr) {
    acc.store_smem_tile<TileCols>(partial[warp], 0, lane);
    __syncthreads();
    if constexpr (DirectPush) {
      const int e = static_cast<int>(threadIdx.x);
      if (e < 256) {
        const int row = row_base + tr * 8 + (e >> 5);
        const int lane_col = e & 31;
        if (row < m) {
          float sum = 0.0f;
#pragma unroll
          for (int w = 0; w < Split; ++w) sum += partial[w][e];
          const half out_h = __float2half_rn(sum);
          mo.outs[0][static_cast<size_t>(row) * n_total + global_col0 +
                     lane_col] = out_h;

          const uint16_t bits = dp_escape_u16(__half_as_ushort(out_h));
          const unsigned hi = __shfl_down_sync(0xffffffffu, bits, 1);
          const unsigned w0 = static_cast<unsigned>(bits) | (hi << 16);
          const unsigned w1 = __shfl_down_sync(0xffffffffu, w0, 2);
          const unsigned w2 = __shfl_down_sync(0xffffffffu, w0, 4);
          const unsigned w3 = __shfl_down_sync(0xffffffffu, w0, 6);
          if ((lane_col & 7) == 0) {
            const uint32_t slot = s_slot;
            const size_t pack = static_cast<size_t>(row) * (n_total >> 3) +
                                static_cast<size_t>(out_tile) * 4u +
                                static_cast<size_t>(lane_col >> 3);
            const uint4 pack_v4 = make_uint4(w0, w1, w2, w3);
            uint4* const tx0 = (slot == 0u) ? mb.slot0[0] : mb.slot1[0];
            dp_st_vol_v4(tx0 + pack, pack_v4);
            if constexpr (PushWorld == 4) {
              uint4* const tx1 = (slot == 0u) ? mb.slot0[1] : mb.slot1[1];
              uint4* const tx2 = (slot == 0u) ? mb.slot0[2] : mb.slot1[2];
              dp_st_vol_v4(tx1 + pack, pack_v4);
              dp_st_vol_v4(tx2 + pack, pack_v4);
            }
          }
        }
      }
    } else {
      for (int e = static_cast<int>(threadIdx.x); e < 8 * TileCols;
           e += static_cast<int>(blockDim.x)) {
        const int row = row_base + tr * 8 + (e / TileCols);
        if (row < m) {
          float sum = 0.0f;
#pragma unroll
          for (int w = 0; w < Split; ++w) sum += partial[w][e];
          dst[static_cast<size_t>(row) * dst_stride + dst_col0 +
              (e % TileCols)] = __float2half_rn(sum);
        }
      }
    }
    if (tr + 1 < RowTiles) __syncthreads();
  };

  emit_tile(acc0, 0);
  emit_tile(acc1, 1);
  if constexpr (RowTiles >= 3) emit_tile(acc2, 2);
  if constexpr (RowTiles >= 4) emit_tile(acc3, 3);
  if constexpr (RowTiles >= 5) emit_tile(acc4, 4);
  if constexpr (RowTiles >= 6) emit_tile(acc5, 5);
}

// ============================================================================
// 5. M = 9..48 Quadpair-Split Gated SiLU-Mul FP8-QPN8 Batch (+ Optional K16)
// ============================================================================
template <int RowTiles, int MinBlocks>
__global__ __launch_bounds__(128, MinBlocks)
    void fp8_qpn8_qp_split_gated_batch_sm70_kernel(
        const half* __restrict__ input_ptr, MultiWeightPod mw,
        half* __restrict__ output, half* __restrict__ k16_output,
        int32_t hidden, int32_t k, int32_t m, int32_t a_row_stride,
        int32_t a_g_step) {
  static_assert(RowTiles >= 2 && RowTiles <= 6);
  constexpr int kSplit = 4;
  __shared__ float partial[2][kSplit][128];

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int qp = (lane >> 2) & 3;
  const int proj = qp >> 1;     // 0 = gate (qp 0,1), 1 = up (qp 2,3)
  const int local_qp = qp & 1;  // 0 or 1
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int row_base = static_cast<int>(blockIdx.x) * RowTiles * 8;
  const int out_tile = static_cast<int>(blockIdx.y);  // 0 .. hidden/16 - 1

  const int global_tile_col = ((out_tile >> 1) * 32) + proj * hidden;
  const ResolvedWeightTile wt = resolve_weight_tile(mw, global_tile_col);
  if (!wt.valid) return;

  const int mapped_lane =
      (lane & 19) | ((local_qp + (out_tile & 1) * 2) << 2);
  const int groups_k16 = k >> 4;
  const int per_warp = groups_k16 / kSplit;
  const int g_begin = warp * per_warp;
  const int g_end = (warp + 1 == kSplit) ? groups_k16 : (g_begin + per_warp);

  const int local_tile = wt.local_row0 >> 5;
  const int bn = (mw.block_n > 0) ? mw.block_n : 128;
  const int bk = (mw.block_k > 0) ? mw.block_k : 128;
  const int groups_per_kb = bk >> 4;
  const bool kb_pow2 = ((groups_per_kb & (groups_per_kb - 1)) == 0);
  const int kb_shift = kb_pow2 ? (31 - __clz(groups_per_kb)) : 0;
  const int num_kb = ceil_div(k, bk);
  const int nb = (bn == 128) ? (wt.local_row0 >> 7)
                             : ((bn == 32) ? (wt.local_row0 >> 5)
                                           : (wt.local_row0 / bn));

  const uint4* code_ptr =
      reinterpret_cast<const uint4*>(wt.codes) +
      (static_cast<size_t>(local_tile) * groups_k16 + g_begin) * 32u +
      mapped_lane;
  const float* scale_row = reinterpret_cast<const float*>(wt.scales) +
                           static_cast<size_t>(nb) * num_kb;

  const int r0 = row_base + local_row;
  const int r1 = row_base + 8 + local_row;
  const int r2 = row_base + 16 + local_row;
  const int r3 = row_base + 24 + local_row;
  const int r4 = row_base + 32 + local_row;
  const int r5 = row_base + 40 + local_row;
  const int32_t off0 = ((r0 < m) ? r0 : 0) * a_row_stride;
  const int32_t off1 = ((r1 < m) ? r1 : 0) * a_row_stride;
  const int32_t off2 = ((r2 < m) ? r2 : 0) * a_row_stride;
  const int32_t off3 = ((r3 < m) ? r3 : 0) * a_row_stride;
  const int32_t off4 = ((r4 < m) ? r4 : 0) * a_row_stride;
  const int32_t off5 = ((r5 < m) ? r5 : 0) * a_row_stride;

  MmaAcc8 acc0, acc1, acc2, acc3, acc4, acc5;
  acc0.zero();
  acc1.zero();
  if constexpr (RowTiles >= 3) acc2.zero();
  if constexpr (RowTiles >= 4) acc3.zero();
  if constexpr (RowTiles >= 5) acc4.zero();
  if constexpr (RowTiles >= 6) acc5.zero();

  auto run_half_k = [&](uint2 q8, float sc, half2 sc2, bool fast_sc,
                        const half* a_half) {
    half2 w0, w1, w2, w3;
    wload::dequant_fp8_qpn8_x8(q8, w0, w1, w2, w3);
    apply_scale_half2x4(w0, w1, w2, w3, sc, sc2, fast_sc);
    const uint32_t b0 = pack_h2_u32(w0), b1 = pack_h2_u32(w1);
    const uint32_t b2 = pack_h2_u32(w2), b3 = pack_h2_u32(w3);

    const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(a_half + off0));
    const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(a_half + off1));
    acc0.mma(a0.x, a0.y, b0, b1);
    acc1.mma(a1.x, a1.y, b0, b1);
    if constexpr (RowTiles >= 3) {
      const uint4 a2 = __ldg(reinterpret_cast<const uint4*>(a_half + off2));
      acc2.mma(a2.x, a2.y, b0, b1);
      acc0.mma(a0.z, a0.w, b2, b3);
      acc1.mma(a1.z, a1.w, b2, b3);
      acc2.mma(a2.z, a2.w, b2, b3);
    } else {
      acc0.mma(a0.z, a0.w, b2, b3);
      acc1.mma(a1.z, a1.w, b2, b3);
    }
    if constexpr (RowTiles >= 4) {
      const uint4 a3 = __ldg(reinterpret_cast<const uint4*>(a_half + off3));
      acc3.mma(a3.x, a3.y, b0, b1);
      if constexpr (RowTiles >= 5) {
        const uint4 a4 = __ldg(reinterpret_cast<const uint4*>(a_half + off4));
        acc4.mma(a4.x, a4.y, b0, b1);
        acc3.mma(a3.z, a3.w, b2, b3);
        acc4.mma(a4.z, a4.w, b2, b3);
      } else {
        acc3.mma(a3.z, a3.w, b2, b3);
      }
    }
    if constexpr (RowTiles >= 6) {
      const uint4 a5 = __ldg(reinterpret_cast<const uint4*>(a_half + off5));
      acc5.mma(a5.x, a5.y, b0, b1);
      acc5.mma(a5.z, a5.w, b2, b3);
    }
  };

  if (g_begin < g_end) {
    const size_t a_step = static_cast<size_t>(a_g_step);
    const half* a_group = input_ptr + static_cast<size_t>(g_begin) * a_step;
    uint4 cur_q = __ldcs(code_ptr);
    code_ptr += 32;
    int prev_kb = -1;
    float cur_sc = 0.0f;
    half2 cur_sc2 = __float2half2_rn(0.0f);
    bool cur_fast = false;
#pragma unroll 1
    for (int g = g_begin; g < g_end; ++g) {
      uint4 next_q;
      if (g + 1 < g_end) {
        next_q = __ldcs(code_ptr);
        code_ptr += 32;
      }
      const int kb = kb_pow2 ? (g >> kb_shift) : (g / groups_per_kb);
      if (kb != prev_kb) {
        cur_sc = __ldg(scale_row + kb) * 256.0f;
        const float asc = fabsf(cur_sc);
        cur_fast = (asc >= 1e-4f && asc <= 32768.0f);
        if (cur_fast) cur_sc2 = __float2half2_rn(cur_sc);
        prev_kb = kb;
      }
      run_half_k(make_uint2(cur_q.x, cur_q.y), cur_sc, cur_sc2, cur_fast,
                 a_group);
      run_half_k(make_uint2(cur_q.z, cur_q.w), cur_sc, cur_sc2, cur_fast,
                 a_group + 8);
      a_group += a_step;
      if (g + 1 < g_end) {
        cur_q = next_q;
      }
    }
  }

  auto emit_tile = [&](const MmaAcc8& acc, int tr) {
    const int base_r = ((lane & 16) ? 4 : 0) + (lane & 1);
    const int c_bit1 = ((lane >> 1) & 1) << 1;
    const int c_off = local_qp * 8;
    partial[proj][warp][(base_r + 0) * 16 + c_off + (0 | c_bit1 | 0)] = acc.v0;
    partial[proj][warp][(base_r + 0) * 16 + c_off + (1 | c_bit1 | 0)] = acc.v1;
    partial[proj][warp][(base_r + 2) * 16 + c_off + (0 | c_bit1 | 0)] = acc.v2;
    partial[proj][warp][(base_r + 2) * 16 + c_off + (1 | c_bit1 | 0)] = acc.v3;
    partial[proj][warp][(base_r + 0) * 16 + c_off + (0 | c_bit1 | 4)] = acc.v4;
    partial[proj][warp][(base_r + 0) * 16 + c_off + (1 | c_bit1 | 4)] = acc.v5;
    partial[proj][warp][(base_r + 2) * 16 + c_off + (0 | c_bit1 | 4)] = acc.v6;
    partial[proj][warp][(base_r + 2) * 16 + c_off + (1 | c_bit1 | 4)] = acc.v7;
    __syncthreads();

    const int e = static_cast<int>(threadIdx.x);
    const int row = row_base + tr * 8 + (e >> 4);
    const int c = e & 15;
    if (row < m) {
      float sg = 0.0f, su = 0.0f;
#pragma unroll
      for (int w = 0; w < kSplit; ++w) {
        sg += partial[0][w][e];
        su += partial[1][w][e];
      }
      const half res = __float2half_rn(silu_f32(sg) * su);
      const int col = out_tile * 16 + c;
      output[static_cast<size_t>(row) * hidden + col] = res;
      if (k16_output != nullptr) {
        k16_output[k16_half_index(row, col, m)] = res;
      }
    }
    if (tr + 1 < RowTiles) __syncthreads();
  };

  emit_tile(acc0, 0);
  emit_tile(acc1, 1);
  if constexpr (RowTiles >= 3) emit_tile(acc2, 2);
  if constexpr (RowTiles >= 4) emit_tile(acc3, 3);
  if constexpr (RowTiles >= 5) emit_tile(acc4, 4);
  if constexpr (RowTiles >= 6) emit_tile(acc5, 5);
}

}  // namespace

namespace onecat::sm70::dense_detail {

OnecatStatus launch_fp8_qpn8_small_m(
    const half* a_fp16, const half* a_k16, const MultiWeightPod& mw,
    const MultiOutPod& mo, half* out_k16, const half* ba_fp16_weight,
    half* out_ba, int32_t n_ba, void* workspace, size_t workspace_bytes,
    DirectPushMailbox mb, int32_t push_world, bool fuse_silu_mul, int32_t m,
    int32_t n_out, int32_t k, bool* ba_handled, cudaStream_t cu_stream) {
  if (ba_handled != nullptr) {
    *ba_handled = false;
  }
  const int n_tiles = n_out >> 5;
  const int groups_k16 = k >> 4;
  constexpr int kSmCount = 80;
  const bool multi_out = (mo.num_outs > 1);

  // --------------------------------------------------------------------------
  // Path 1: M = 1..8 (Zero-HMUL2 inner loop, fused BA, DirectPush, SiLU-Mul)
  // --------------------------------------------------------------------------
  if (m <= 8) {
    if (a_fp16 == nullptr) {
      return ONECAT_ERR_UNSUPPORTED;
    }
    if (fuse_silu_mul) {
      if ((groups_k16 % 8) != 0) {
        return ONECAT_ERR_UNSUPPORTED;
      }
      if (n_tiles < kSmCount) {
        const dim3 grid16(static_cast<unsigned>(n_out >> 4), 1u);
        if (k == 5120) {
          fp8_qpn8_gated_proj_m8_sm70_kernel<5120, 16>
              <<<grid16, 256, 0, cu_stream>>>(a_fp16, mw, mo.outs[0], n_out, k,
                                              m);
        } else {
          fp8_qpn8_gated_proj_m8_sm70_kernel<0, 16>
              <<<grid16, 256, 0, cu_stream>>>(a_fp16, mw, mo.outs[0], n_out, k,
                                              m);
        }
      } else {
        const dim3 grid32(static_cast<unsigned>(n_tiles), 1u);
        if (k == 5120) {
          fp8_qpn8_gated_proj_m8_sm70_kernel<5120, 32>
              <<<grid32, 512, 0, cu_stream>>>(a_fp16, mw, mo.outs[0], n_out, k,
                                              m);
        } else {
          fp8_qpn8_gated_proj_m8_sm70_kernel<0, 32>
              <<<grid32, 512, 0, cu_stream>>>(a_fp16, mw, mo.outs[0], n_out, k,
                                              m);
        }
      }
      return check_kernel_launch("fp8_qpn8_gated_proj_m8_sm70_kernel");
    }

    // Fused Multi-Weight FP8-QPN8 + FP16 BA single-wave kernel.
    if (n_ba > 0 && ba_fp16_weight != nullptr && out_ba != nullptr &&
        (groups_k16 % 16) == 0 && n_tiles >= 80 &&
        ((reinterpret_cast<uintptr_t>(a_fp16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(ba_fp16_weight) & 15u) == 0u)) {
      const dim3 grid(static_cast<unsigned>(n_tiles + n_ba), 1u);
      if (k == 5120) {
        fp8_qpn8_multi_ba_m8_sm70_kernel<5120><<<grid, 512, 0, cu_stream>>>(
            a_fp16, mw, mo, ba_fp16_weight, out_ba, n_out, n_ba, k, m);
      } else {
        fp8_qpn8_multi_ba_m8_sm70_kernel<0><<<grid, 512, 0, cu_stream>>>(
            a_fp16, mw, mo, ba_fp16_weight, out_ba, n_out, n_ba, k, m);
      }
      if (ba_handled != nullptr) {
        *ba_handled = true;
      }
      return check_kernel_launch("fp8_qpn8_multi_ba_m8_sm70_kernel");
    }

    if (push_world == 2 || push_world == 4) {
      const dim3 grid32(static_cast<unsigned>(n_tiles), 1u);
      auto launch_dp = [&]<int FixedKVal, int SplitVal>() {
        const unsigned threads = static_cast<unsigned>(32 * SplitVal);
        if (push_world == 4) {
          fp8_qpn8_proj_m8_sm70_kernel<FixedKVal, 32, SplitVal, true, 4, false>
              <<<grid32, threads, 0, cu_stream>>>(a_fp16, mw, mo, n_out, k, m,
                                                  mb);
        } else {
          fp8_qpn8_proj_m8_sm70_kernel<FixedKVal, 32, SplitVal, true, 2, false>
              <<<grid32, threads, 0, cu_stream>>>(a_fp16, mw, mo, n_out, k, m,
                                                  mb);
        }
      };
      if (k == 4352 && (groups_k16 % 16) == 0) {
        launch_dp.template operator()<4352, 16>();
      } else if (k == 1536 && (groups_k16 % 12) == 0) {
        launch_dp.template operator()<1536, 12>();
      } else if (k == 5120 && (groups_k16 % 16) == 0) {
        launch_dp.template operator()<5120, 16>();
      } else if ((groups_k16 % 16) == 0 && groups_k16 >= 128 && n_tiles <= 160) {
        launch_dp.template operator()<0, 16>();
      } else if ((groups_k16 % 8) == 0) {
        launch_dp.template operator()<0, 8>();
      } else {
        return ONECAT_ERR_UNSUPPORTED;
      }
      return check_kernel_launch("fp8_qpn8_proj_m8_sm70_kernel(dp)");
    }

    // Standard / Multi-Output M <= 8
    auto launch_std = [&]<int FixedKVal, int TileVal, int SplitVal>() {
      const dim3 grid(static_cast<unsigned>(n_out / TileVal), 1u);
      const unsigned threads = static_cast<unsigned>(TileVal * SplitVal);
      if (multi_out) {
        fp8_qpn8_proj_m8_sm70_kernel<FixedKVal, TileVal, SplitVal, false, 4,
                                     true>
            <<<grid, threads, 0, cu_stream>>>(a_fp16, mw, mo, n_out, k, m, mb);
      } else {
        fp8_qpn8_proj_m8_sm70_kernel<FixedKVal, TileVal, SplitVal, false, 4,
                                     false>
            <<<grid, threads, 0, cu_stream>>>(a_fp16, mw, mo, n_out, k, m, mb);
      }
    };
    if (k == 5120) {
      if (n_tiles < kSmCount || n_out == 3072 || n_out == 3584) {
        launch_std.template operator()<5120, 16, 16>();
      } else if (n_tiles > 2 * kSmCount) {
        launch_std.template operator()<5120, 32, 8>();
      } else {
        launch_std.template operator()<5120, 32, 16>();
      }
      return check_kernel_launch("fp8_qpn8_proj_m8_sm70_kernel");
    }
    if (k == 4352 && (groups_k16 % 16) == 0) {
      if (n_tiles < kSmCount) {
        launch_std.template operator()<4352, 16, 16>();
      } else {
        launch_std.template operator()<4352, 32, 16>();
      }
      return check_kernel_launch("fp8_qpn8_proj_m8_sm70_kernel");
    }
    if (k == 1536 && (groups_k16 % 12) == 0) {
      launch_std.template operator()<1536, 32, 12>();
      return check_kernel_launch("fp8_qpn8_proj_m8_sm70_kernel");
    }
    if ((groups_k16 % 16) == 0 && n_tiles < 120 && groups_k16 >= 32) {
      launch_std.template operator()<0, 16, 16>();
      return check_kernel_launch("fp8_qpn8_proj_m8_sm70_kernel");
    }
    if ((groups_k16 % 16) == 0 && n_tiles <= 160 && groups_k16 >= 128) {
      launch_std.template operator()<0, 32, 16>();
      return check_kernel_launch("fp8_qpn8_proj_m8_sm70_kernel");
    }
    if ((groups_k16 % 12) == 0) {
      launch_std.template operator()<0, 32, 12>();
      return check_kernel_launch("fp8_qpn8_proj_m8_sm70_kernel");
    }
    if ((groups_k16 % 8) == 0) {
      launch_std.template operator()<0, 32, 8>();
      return check_kernel_launch("fp8_qpn8_proj_m8_sm70_kernel");
    }
    if ((groups_k16 % 4) == 0) {
      launch_std.template operator()<0, 32, 4>();
      return check_kernel_launch("fp8_qpn8_proj_m8_sm70_kernel");
    }
    return ONECAT_ERR_UNSUPPORTED;
  }

  // --------------------------------------------------------------------------
  // Path 2: M = 9..48 (Direct Row-Major / K16-Packed Cooperative Batch)
  // --------------------------------------------------------------------------
  const bool split8_ok = (groups_k16 % 8) == 0;
  const bool split16_ok = (groups_k16 % 16) == 0;
  const bool split4_ok = !split8_ok && (groups_k16 % 4) == 0 &&
                         !fuse_silu_mul && push_world == 0;
  if (!split8_ok && !split4_ok) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const half* in_ptr = nullptr;
  int32_t a_row_stride = 0;
  int32_t a_g_step = 0;
  if (a_fp16 != nullptr &&
      static_cast<size_t>(m) * static_cast<size_t>(k) <= 0x70000000ull) {
    in_ptr = a_fp16;
    a_row_stride = k;
    a_g_step = 16;
  } else if (a_k16 != nullptr) {
    in_ptr = a_k16;
    a_row_stride = 16;
    a_g_step = m * 16;
  } else {
    return ONECAT_ERR_UNSUPPORTED;
  }

  if (fuse_silu_mul) {
    const dim3 grid(1u, static_cast<unsigned>(n_out >> 4));
    if (m <= 16) {
      fp8_qpn8_qp_split_gated_batch_sm70_kernel<2, 4>
          <<<grid, 128, 0, cu_stream>>>(in_ptr, mw, mo.outs[0], out_k16, n_out,
                                        k, m, a_row_stride, a_g_step);
    } else if (m <= 24) {
      fp8_qpn8_qp_split_gated_batch_sm70_kernel<3, 4>
          <<<grid, 128, 0, cu_stream>>>(in_ptr, mw, mo.outs[0], out_k16, n_out,
                                        k, m, a_row_stride, a_g_step);
    } else if (m <= 32) {
      fp8_qpn8_qp_split_gated_batch_sm70_kernel<4, 4>
          <<<grid, 128, 0, cu_stream>>>(in_ptr, mw, mo.outs[0], out_k16, n_out,
                                        k, m, a_row_stride, a_g_step);
    } else if (m <= 40) {
      fp8_qpn8_qp_split_gated_batch_sm70_kernel<5, 3>
          <<<grid, 128, 0, cu_stream>>>(in_ptr, mw, mo.outs[0], out_k16, n_out,
                                        k, m, a_row_stride, a_g_step);
    } else {
      fp8_qpn8_qp_split_gated_batch_sm70_kernel<6, 2>
          <<<grid, 128, 0, cu_stream>>>(in_ptr, mw, mo.outs[0], out_k16, n_out,
                                        k, m, a_row_stride, a_g_step);
    }
    return check_kernel_launch("fp8_qpn8_qp_split_gated_batch_sm70_kernel");
  }

  if (push_world == 2 || push_world == 4) {
    const dim3 grid32(1u, static_cast<unsigned>(n_tiles));
    auto launch_dp_batch = [&]<int RtVal>() {
      if (push_world == 4) {
        fp8_qpn8_coop_batch_sm70_kernel<8, RtVal, 32, 2, true, 4, false>
            <<<grid32, 256, 0, cu_stream>>>(in_ptr, mw, mo, n_out, k, m,
                                            a_row_stride, a_g_step, mb);
      } else {
        fp8_qpn8_coop_batch_sm70_kernel<8, RtVal, 32, 2, true, 2, false>
            <<<grid32, 256, 0, cu_stream>>>(in_ptr, mw, mo, n_out, k, m,
                                            a_row_stride, a_g_step, mb);
      }
    };
    if (m <= 16) {
      launch_dp_batch.template operator()<2>();
    } else if (m <= 24) {
      launch_dp_batch.template operator()<3>();
    } else if (m <= 32) {
      launch_dp_batch.template operator()<4>();
    } else if (m <= 40) {
      launch_dp_batch.template operator()<5>();
    } else {
      launch_dp_batch.template operator()<6>();
    }
    return check_kernel_launch("fp8_qpn8_coop_batch_sm70_kernel(dp)");
  }

  // Standard / Multi-Out M = 9..48
  if (split4_ok) {
    auto launch_s4 = [&]<int RtVal, int MbVal>() {
      const dim3 grid(1u, static_cast<unsigned>(n_tiles));
      if (multi_out) {
        fp8_qpn8_coop_batch_sm70_kernel<4, RtVal, 32, MbVal, false, 4, true>
            <<<grid, 128, 0, cu_stream>>>(in_ptr, mw, mo, n_out, k, m,
                                          a_row_stride, a_g_step, mb);
      } else {
        fp8_qpn8_coop_batch_sm70_kernel<4, RtVal, 32, MbVal, false, 4, false>
            <<<grid, 128, 0, cu_stream>>>(in_ptr, mw, mo, n_out, k, m,
                                          a_row_stride, a_g_step, mb);
      }
    };
    if (m <= 16) {
      launch_s4.template operator()<2, 4>();
    } else if (m <= 24) {
      launch_s4.template operator()<3, 4>();
    } else if (m <= 32) {
      launch_s4.template operator()<4, 4>();
    } else if (m <= 40) {
      launch_s4.template operator()<5, 3>();
    } else {
      launch_s4.template operator()<6, 2>();
    }
    return check_kernel_launch("fp8_qpn8_coop_batch_sm70_kernel(s4)");
  }

  auto launch_batch = [&]<int SpVal, int RtVal, int TcVal, int MbVal>(
                          unsigned gx) {
    const dim3 grid(gx, static_cast<unsigned>(n_out / TcVal));
    const unsigned threads = static_cast<unsigned>(SpVal * TcVal);
    if (multi_out) {
      fp8_qpn8_coop_batch_sm70_kernel<SpVal, RtVal, TcVal, MbVal, false, 4,
                                      true>
          <<<grid, threads, 0, cu_stream>>>(in_ptr, mw, mo, n_out, k, m,
                                            a_row_stride, a_g_step, mb);
    } else {
      fp8_qpn8_coop_batch_sm70_kernel<SpVal, RtVal, TcVal, MbVal, false, 4,
                                      false>
          <<<grid, threads, 0, cu_stream>>>(in_ptr, mw, mo, n_out, k, m,
                                            a_row_stride, a_g_step, mb);
    }
  };

  // L2-hot small-weight fast path (<= 4 MiB, e.g. wkv 512x5120, woa 512x4096,
  // idx_q 1024x1280): split M into 16-row CTAs so grid saturates all 80 SMs!
  if (!multi_out && n_tiles <= 32 &&
      static_cast<size_t>(n_out) * static_cast<size_t>(k) <= (4u << 20) &&
      m > 16) {
    const unsigned gx = static_cast<unsigned>(ceil_div(m, 16));
    if (split16_ok) {
      launch_batch.template operator()<16, 2, 16, 3>(gx);
    } else {
      launch_batch.template operator()<8, 2, 16, 4>(gx);
    }
    return check_kernel_launch("fp8_qpn8_coop_batch_sm70_kernel(l2small)");
  }

  const bool use_tile16 =
      (n_tiles < kSmCount) || ((n_out == 3072 || n_out == 3584) && k == 5120);
  if (use_tile16) {
    if (split16_ok) {
      if (m <= 16) {
        launch_batch.template operator()<16, 2, 16, 3>(1u);
      } else if (m <= 24) {
        launch_batch.template operator()<16, 3, 16, 3>(1u);
      } else if (m <= 32) {
        launch_batch.template operator()<16, 4, 16, 2>(1u);
      } else if (m <= 40) {
        launch_batch.template operator()<16, 5, 16, 2>(1u);
      } else {
        launch_batch.template operator()<16, 6, 16, 2>(1u);
      }
    } else {
      if (m <= 16) {
        launch_batch.template operator()<8, 2, 16, 4>(1u);
      } else if (m <= 24) {
        launch_batch.template operator()<8, 3, 16, 4>(1u);
      } else if (m <= 32) {
        launch_batch.template operator()<8, 4, 16, 4>(1u);
      } else if (m <= 40) {
        launch_batch.template operator()<8, 5, 16, 3>(1u);
      } else {
        launch_batch.template operator()<8, 6, 16, 2>(1u);
      }
    }
  } else {
    if (split16_ok && m <= 24) {
      if (m <= 16) {
        launch_batch.template operator()<16, 2, 32, 2>(1u);
      } else {
        launch_batch.template operator()<16, 3, 32, 1>(1u);
      }
    } else {
      if (m <= 16) {
        launch_batch.template operator()<8, 2, 32, 2>(1u);
      } else if (m <= 24) {
        launch_batch.template operator()<8, 3, 32, 2>(1u);
      } else if (m <= 32) {
        launch_batch.template operator()<8, 4, 32, 2>(1u);
      } else if (m <= 40) {
        launch_batch.template operator()<8, 5, 32, 2>(1u);
      } else {
        launch_batch.template operator()<8, 6, 32, 2>(1u);
      }
    }
  }
  return check_kernel_launch("fp8_qpn8_coop_batch_sm70_kernel");
}

}  // namespace onecat::sm70::dense_detail

extern "C" OnecatStatus onecat_gemm_fp8_grouped2_sm70(
    OnecatSession sess, const OnecatGemmFp8Desc* desc, OnecatStream stream) {
  if (sess == nullptr || desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp8_grouped2_sm70: null session or desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m < 0 || desc->n < 0 || desc->k < 0) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp8_grouped2_sm70: negative dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0 || desc->n == 0) return ONECAT_OK;
  if (desc->m > 48 || desc->layout != ONECAT_LAYOUT_FP8_QPN8 ||
      desc->bias != nullptr) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp8_grouped2_sm70: requires M<=48, FP8_QPN8, no bias");
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (desc->k == 0 || desc->input == nullptr || desc->weight_codes == nullptr ||
      desc->weight_scales == nullptr || desc->output == nullptr) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp8_grouped2_sm70: invalid k or null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int block_n = (desc->block_n > 0) ? desc->block_n : 128;
  const int block_k = (desc->block_k > 0) ? desc->block_k : 128;
  if ((desc->n % 64) != 0 || (desc->k % 128) != 0 || (block_n % 32) != 0 ||
      ((desc->n >> 1) % block_n) != 0 || (block_k % 16) != 0) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp8_grouped2_sm70: alignment violation");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_gemm_fp8_grouped2_sm70");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t m = desc->m;
  const int32_t n = desc->n;
  const int32_t k = desc->k;
  const int n_tiles = n >> 5;
  const int groups_k16 = k >> 4;
  const half* a_fp16 = static_cast<const half*>(desc->input);

  MultiWeightPod mw{};
  mw.codes[0] = desc->weight_codes;
  mw.scales[0] = desc->weight_scales;
  mw.global_scales[0] = 1.0f;
  mw.w_n[0] = n;
  mw.w_end[0] = n;
  mw.num_weights = 1;
  mw.total_n = n;
  mw.block_n = block_n;
  mw.block_k = block_k;

  MultiOutPod mo{};
  mo.outs[0] = static_cast<half*>(desc->output);
  mo.out_n[0] = n;
  mo.out_end[0] = n;
  mo.num_outs = 1;
  DirectPushMailbox mb{};

  if (m <= 8) {
    if ((groups_k16 % 16) == 0 && n_tiles < 120 && groups_k16 >= 32) {
      fp8_qpn8_proj_m8_sm70_kernel<0, 16, 16, false, 4, false, true>
          <<<dim3(static_cast<unsigned>(n >> 4), 1u), 256, 0, cu_stream>>>(
              a_fp16, mw, mo, n, k, m, mb);
    } else if ((groups_k16 % 16) == 0 && groups_k16 >= 128) {
      fp8_qpn8_proj_m8_sm70_kernel<0, 32, 16, false, 4, false, true>
          <<<dim3(static_cast<unsigned>(n_tiles), 1u), 512, 0, cu_stream>>>(
              a_fp16, mw, mo, n, k, m, mb);
    } else {
      fp8_qpn8_proj_m8_sm70_kernel<0, 32, 8, false, 4, false, true>
          <<<dim3(static_cast<unsigned>(n_tiles), 1u), 256, 0, cu_stream>>>(
              a_fp16, mw, mo, n, k, m, mb);
    }
    return check_kernel_launch("fp8_qpn8_proj_m8_sm70_kernel(grouped2)");
  }

  auto launch_g2 = [&]<int SpVal, int RtVal, int TcVal, int MbVal>(unsigned gx) {
    const dim3 grid(gx, static_cast<unsigned>(n / TcVal));
    fp8_qpn8_coop_batch_sm70_kernel<SpVal, RtVal, TcVal, MbVal, false, 4, false,
                                    true>
        <<<grid, static_cast<unsigned>(SpVal * TcVal), 0, cu_stream>>>(
            a_fp16, mw, mo, n, k, m, k, 16, mb);
  };
  const bool split16_ok = (groups_k16 % 16) == 0;
  if (n_tiles <= 32 &&
      static_cast<size_t>(n) * static_cast<size_t>(k) <= (4u << 20) && m > 16) {
    const unsigned gx = static_cast<unsigned>(ceil_div(m, 16));
    if (split16_ok) {
      launch_g2.template operator()<16, 2, 16, 3>(gx);
    } else {
      launch_g2.template operator()<8, 2, 16, 4>(gx);
    }
    return check_kernel_launch("fp8_qpn8_coop_batch_sm70_kernel(g2_l2)");
  }
  if (n_tiles < 80) {
    if (split16_ok) {
      if (m <= 16) {
        launch_g2.template operator()<16, 2, 16, 3>(1u);
      } else if (m <= 24) {
        launch_g2.template operator()<16, 3, 16, 3>(1u);
      } else if (m <= 32) {
        launch_g2.template operator()<16, 4, 16, 2>(1u);
      } else if (m <= 40) {
        launch_g2.template operator()<16, 5, 16, 2>(1u);
      } else {
        launch_g2.template operator()<16, 6, 16, 2>(1u);
      }
    } else {
      if (m <= 16) {
        launch_g2.template operator()<8, 2, 16, 4>(1u);
      } else if (m <= 24) {
        launch_g2.template operator()<8, 3, 16, 4>(1u);
      } else if (m <= 32) {
        launch_g2.template operator()<8, 4, 16, 4>(1u);
      } else if (m <= 40) {
        launch_g2.template operator()<8, 5, 16, 3>(1u);
      } else {
        launch_g2.template operator()<8, 6, 16, 2>(1u);
      }
    }
  } else {
    if (m <= 16) {
      launch_g2.template operator()<8, 2, 32, 2>(1u);
    } else if (m <= 24) {
      launch_g2.template operator()<8, 3, 32, 2>(1u);
    } else if (m <= 32) {
      launch_g2.template operator()<8, 4, 32, 2>(1u);
    } else if (m <= 40) {
      launch_g2.template operator()<8, 5, 32, 2>(1u);
    } else {
      launch_g2.template operator()<8, 6, 32, 2>(1u);
    }
  }
  return check_kernel_launch("fp8_qpn8_coop_batch_sm70_kernel(grouped2)");
}
