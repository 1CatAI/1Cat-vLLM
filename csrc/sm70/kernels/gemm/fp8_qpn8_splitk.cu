// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Signed-INT8 QPN8 K=512/1024/1536/2560, Split-K & Generic-K GEMM (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "fp8_gemm_common.cuh"

namespace {

using onecat::sm70::check_kernel_launch;
using onecat::sm70::fp8_detail::int8x8_to_u32x4_fast;
using onecat::sm70::fp8_detail::qpn8_store_elem;
using onecat::sm70::fp8_detail::SplitOutPod;

// Exact K=512 M<=8 kernel (Tile=16, Warps=2 -> exact 4 K=128 splits, 0 idle
// warps, 16 CTAs/SM for Draft o_proj!).
template <bool kSplitOut>
__global__ __launch_bounds__(64, 16) void int8_qpn8_tile16_k512_m8_kernel(
    const uint8_t* __restrict__ codes, const half* __restrict__ group_scales,
    const half* __restrict__ input, half* __restrict__ output,
    SplitOutPod split_pod, int n, int m, float alpha) {
  constexpr int kK = 512;
  alignas(16) __shared__ float partials[4][8 * 17];
  __shared__ float s_rg_sc[4][16];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tile32 = static_cast<int>(blockIdx.x) >> 1;
  const int half_out = static_cast<int>(blockIdx.x) & 1;
  const int quad = (lane >> 2) & 3;
  const int split = warp * 2 + (quad >> 1);  // 0..3
  const int local_qp = quad & 1;
  const int qp_code = half_out * 2 + local_qp;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int lane_code = (qp_code << 2) | (lane & 3) | (lane & 16);
  const int group_begin = split * 8;
  const uint4* cp =
      reinterpret_cast<const uint4*>(codes) +
      (static_cast<size_t>(tile32) * 32 + group_begin) * 32 + lane_code;
  const half* xp = input +
                   static_cast<size_t>(row < m ? row : (m - 1)) * kK +
                   group_begin * 16;

  const int col_base = tile32 * 32 + half_out * 16;
  const int sc_col = local_qp * 8 + row;
  const half sc_h =
      __ldg(group_scales + static_cast<size_t>(split) * n + col_base + sc_col);

  float accum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int step = 0; step < 8; ++step) {
    const uint4 cur_p = __ldcs(cp + step * 32);
    const uint4 in01 = __ldg(reinterpret_cast<const uint4*>(xp + step * 16));
    const uint4 in23 =
        __ldg(reinterpret_cast<const uint4*>(xp + step * 16 + 8));
    unsigned b0, b1, b2, b3, b4, b5, b6, b7;
    int8x8_to_u32x4_fast(make_uint2(cur_p.x, cur_p.y), b0, b1, b2, b3);
    int8x8_to_u32x4_fast(make_uint2(cur_p.z, cur_p.w), b4, b5, b6, b7);
    FP16_MMA_8N8K4(accum, in01.x, in01.y, b0, b1);
    FP16_MMA_8N8K4(accum, in01.z, in01.w, b2, b3);
    FP16_MMA_8N8K4(accum, in23.x, in23.y, b4, b5);
    FP16_MMA_8N8K4(accum, in23.z, in23.w, b6, b7);
  }
  s_rg_sc[split][sc_col] = __half2float(sc_h);

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int output_row = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
    const int output_col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
    partials[split][output_row * 17 + local_qp * 8 + output_col] = accum[i];
  }
  __syncthreads();

#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int idx = it * 64 + tid;
    const int r = idx >> 4;
    const int c = idx & 15;
    if (r < m) {
      float val = 0.0f;
      const int p_idx = r * 17 + c;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        val = fmaf(partials[s][p_idx], s_rg_sc[s][c], val);
      }
      qpn8_store_elem<kSplitOut>(output, split_pod, r, col_base + c, n, val,
                                 alpha);
    }
  }
}

// Fast exact K=1024 M=1..64 kernel (4 warps = 8 splits, grid.y handles M=33..64)
template <int RowGroups, bool kSplitOut>
__global__ __launch_bounds__(128, 4)
void int8_qpn8_tile16_k1024_kernel(
    const uint8_t* __restrict__ codes, const half* __restrict__ group_scales,
    const half* __restrict__ input, half* __restrict__ output,
    SplitOutPod split_pod, int n, int m, float alpha) {
  constexpr int kK = 1024;
  alignas(16) __shared__ float partials[8][8][17];
  __shared__ float s_rg_sc[8][16];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int quad = (lane >> 2) & 3;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);

  const int tile32 = static_cast<int>(blockIdx.x) >> 1;
  const int half_out = static_cast<int>(blockIdx.x) & 1;
  const int row_tile_base = static_cast<int>(blockIdx.y) * (RowGroups * 8);
  const int split = warp * 2 + (quad >> 1);  // 0..7
  const int local_qp = quad & 1;
  const int qp_code = half_out * 2 + local_qp;
  const int lane_code = (qp_code << 2) | (lane & 3) | (lane & 16);
  const int group_begin = split * 8;
  const uint4* cp =
      reinterpret_cast<const uint4*>(codes) +
      (static_cast<size_t>(tile32) * 64 + group_begin) * 32 + lane_code;

  const int col_base = tile32 * 32 + half_out * 16;
  const int sc_col = local_qp * 8 + row;
  s_rg_sc[split][sc_col] = __half2float(
      __ldg(group_scales + static_cast<size_t>(split) * n + col_base + sc_col));

  const int safe_row =
      (row_tile_base + row < m) ? (row_tile_base + row) : (m - 1);
  const half* xp_base =
      input + static_cast<size_t>(safe_row) * kK + group_begin * 16;

  float accum[RowGroups][8];
#pragma unroll
  for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
    for (int i = 0; i < 8; ++i) accum[mg][i] = 0.0f;
  }

  if constexpr (RowGroups == 1) {
    const half* xp =
        input + static_cast<size_t>(row < m ? row : (m - 1)) * kK +
        group_begin * 16;
#pragma unroll
    for (int step = 0; step < 8; ++step) {
      const uint4 cur_p = __ldcs(cp + step * 32);
      const uint4 in01 = __ldg(reinterpret_cast<const uint4*>(xp + step * 16));
      const uint4 in23 =
          __ldg(reinterpret_cast<const uint4*>(xp + step * 16 + 8));
      unsigned b0, b1, b2, b3, b4, b5, b6, b7;
      int8x8_to_u32x4_fast(make_uint2(cur_p.x, cur_p.y), b0, b1, b2, b3);
      int8x8_to_u32x4_fast(make_uint2(cur_p.z, cur_p.w), b4, b5, b6, b7);
      FP16_MMA_8N8K4(accum[0], in01.x, in01.y, b0, b1);
      FP16_MMA_8N8K4(accum[0], in01.z, in01.w, b2, b3);
      FP16_MMA_8N8K4(accum[0], in23.x, in23.y, b4, b5);
      FP16_MMA_8N8K4(accum[0], in23.z, in23.w, b6, b7);
    }
  } else {
    uint4 cur_p = __ldcs(cp);
#pragma unroll 1
    for (int step = 0; step < 8; ++step) {
      uint4 nxt_p = make_uint4(0u, 0u, 0u, 0u);
      if (step + 1 < 8) nxt_p = __ldcs(cp + (step + 1) * 32);
      unsigned b0, b1, b2, b3, b4, b5, b6, b7;
      int8x8_to_u32x4_fast(make_uint2(cur_p.x, cur_p.y), b0, b1, b2, b3);
      int8x8_to_u32x4_fast(make_uint2(cur_p.z, cur_p.w), b4, b5, b6, b7);
      const int s_off = step * 16;

#pragma unroll
      for (int mg = 0; mg < RowGroups; ++mg) {
        const int r_glob = row_tile_base + mg * 8 + row;
        const half* xp = (r_glob < m)
                             ? (input + static_cast<size_t>(r_glob) * kK +
                                group_begin * 16 + s_off)
                             : (xp_base + s_off);
        const uint4 in01 = __ldg(reinterpret_cast<const uint4*>(xp));
        const uint4 in23 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
        FP16_MMA_8N8K4(accum[mg], in01.x, in01.y, b0, b1);
        FP16_MMA_8N8K4(accum[mg], in01.z, in01.w, b2, b3);
        FP16_MMA_8N8K4(accum[mg], in23.x, in23.y, b4, b5);
        FP16_MMA_8N8K4(accum[mg], in23.z, in23.w, b6, b7);
      }
      cur_p = nxt_p;
    }
  }

#pragma unroll
  for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int out_r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
      const int out_c =
          local_qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      partials[split][out_r][out_c] = accum[mg][i];
    }
    __syncthreads();
    const int r_loc = tid >> 4;
    const int c_loc = tid & 15;
    const int out_row = row_tile_base + mg * 8 + r_loc;
    if (out_row < m) {
      float val = 0.0f;
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        val = fmaf(partials[s][r_loc][c_loc], s_rg_sc[s][c_loc], val);
      }
      qpn8_store_elem<kSplitOut>(output, split_pod, out_row, col_base + c_loc,
                                 n, val, alpha);
    }
    if (mg + 1 < RowGroups) __syncthreads();
  }
}

// Exact K=1536 M<=8 kernel (Tile=16, Warps=6 -> exact 12 K=128 splits, hoisted
// scales into SMEM, 0 warp load imbalance for Draft o_proj & down_proj!).
template <bool kSplitOut>
__global__ __launch_bounds__(192, 6) void int8_qpn8_tile16_k1536_m8_kernel(
    const uint8_t* __restrict__ codes, const half* __restrict__ group_scales,
    const half* __restrict__ input, half* __restrict__ output,
    SplitOutPod split_pod, int n, int m, float alpha) {
  constexpr int kK = 1536;
  alignas(16) __shared__ float partials[12][8 * 17];
  __shared__ float s_rg_sc[12][16];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tile32 = static_cast<int>(blockIdx.x) >> 1;
  const int half_out = static_cast<int>(blockIdx.x) & 1;
  const int quad = (lane >> 2) & 3;
  const int split = warp * 2 + (quad >> 1);  // 0..11
  const int local_qp = quad & 1;
  const int qp_code = half_out * 2 + local_qp;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int lane_code = (qp_code << 2) | (lane & 3) | (lane & 16);
  const int group_begin = split * 8;
  const uint4* cp =
      reinterpret_cast<const uint4*>(codes) +
      (static_cast<size_t>(tile32) * 96 + group_begin) * 32 + lane_code;
  const half* xp = input +
                   static_cast<size_t>(row < m ? row : (m - 1)) * kK +
                   group_begin * 16;

  const int col_base = tile32 * 32 + half_out * 16;
  const int sc_col = local_qp * 8 + row;
  const half sc_h =
      __ldg(group_scales + static_cast<size_t>(split) * n + col_base + sc_col);

  float accum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int step = 0; step < 8; ++step) {
    const uint4 cur_p = __ldcs(cp + step * 32);
    const uint4 in01 = __ldg(reinterpret_cast<const uint4*>(xp + step * 16));
    const uint4 in23 =
        __ldg(reinterpret_cast<const uint4*>(xp + step * 16 + 8));
    unsigned b0, b1, b2, b3, b4, b5, b6, b7;
    int8x8_to_u32x4_fast(make_uint2(cur_p.x, cur_p.y), b0, b1, b2, b3);
    int8x8_to_u32x4_fast(make_uint2(cur_p.z, cur_p.w), b4, b5, b6, b7);
    FP16_MMA_8N8K4(accum, in01.x, in01.y, b0, b1);
    FP16_MMA_8N8K4(accum, in01.z, in01.w, b2, b3);
    FP16_MMA_8N8K4(accum, in23.x, in23.y, b4, b5);
    FP16_MMA_8N8K4(accum, in23.z, in23.w, b6, b7);
  }
  s_rg_sc[split][sc_col] = __half2float(sc_h);

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int output_row = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
    const int output_col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
    partials[split][output_row * 17 + local_qp * 8 + output_col] = accum[i];
  }
  __syncthreads();

  if (tid < 128) {
    const int r = tid >> 4;
    const int c = tid & 15;
    if (r < m) {
      float val = 0.0f;
      const int p_idx = r * 17 + c;
#pragma unroll
      for (int s = 0; s < 12; ++s) {
        val = fmaf(partials[s][p_idx], s_rg_sc[s][c], val);
      }
      qpn8_store_elem<kSplitOut>(output, split_pod, r, col_base + c, n, val,
                                 alpha);
    }
  }
}

// Multi-CTA Split-K signed-INT8 QPN8 kernel for SM70 (M <= 8, N/32 <= 192,
// N/32 * CtaSplits <= 512). Eliminates SM starvation on small-N projections
// (Draft ctx_kv/conv/qkv) and saturates all 80 SMs on huge-K fc (2048x10240).
constexpr int kMaxCtaSkTiles = 192;
constexpr int kMaxCtaSkSlots = 512;
__device__ float g_qpn8_ctask_part[kMaxCtaSkSlots][256];
__device__ unsigned g_qpn8_ctask_done[kMaxCtaSkTiles];

__device__ __forceinline__ void qpn8_stcg_f32(float* p, float v) {
  asm volatile("st.global.cg.f32 [%0], %1;" ::"l"(p), "f"(v) : "memory");
}

__device__ __forceinline__ float qpn8_ldcg_f32(const float* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ unsigned qpn8_atom_add_acq_rel(unsigned* p,
                                                          unsigned v) {
  unsigned r;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(r)
               : "l"(p), "r"(v)
               : "memory");
  return r;
}

template <int Warps, int CtaSplits, bool kSplitOut, bool MultiKb>
__global__ __launch_bounds__(Warps * 32, Warps <= 4 ? 8 : (MultiKb ? 4 : 3))
void int8_qpn8_splitk_cta_sm70_kernel(
    const uint8_t* __restrict__ codes, const half* __restrict__ group_scales,
    const half* __restrict__ input, half* __restrict__ output,
    SplitOutPod split_pod, int n, int k, int m, float alpha) {
  static_assert(Warps == 2 || Warps == 4 || Warps == 8,
                "Warps must divide 8 for 256-element tile epilogue");
  alignas(16) __shared__ float partials[Warps][8][33];
  __shared__ float s_rg_sc[MultiKb ? 1 : Warps][MultiKb ? 1 : 32];
  __shared__ bool s_is_last;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int tile = static_cast<int>(blockIdx.x) / CtaSplits;
  const int cta_s = static_cast<int>(blockIdx.x) - tile * CtaSplits;
  const int quadpair = (lane >> 2) & 3;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int groups_k16 = k >> 4;
  constexpr int kTotalSplits = Warps * CtaSplits;
  const int global_w = cta_s * Warps + warp;
  const uint4* code_ptr = reinterpret_cast<const uint4*>(codes) +
                          static_cast<size_t>(tile) * groups_k16 * 32 + lane;
  const half* single_input_row =
      input + static_cast<size_t>(row < m ? row : (m - 1)) * k;

  float accum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  if constexpr (MultiKb) {
    const int kb_per_warp = (k >> 7) / kTotalSplits;
    const int kb_begin = global_w * kb_per_warp;
    const int c0 = quadpair * 8 + (((lane >> 1) & 1) << 1);
    for (int kbl = 0; kbl < kb_per_warp; ++kbl) {
      const int kb = kb_begin + kbl;
      const half sc_h =
          __ldg(group_scales + static_cast<size_t>(kb) * n + tile * 32 + lane);
      float blk[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      const int gb = kb * 8;
      const uint4* cp = code_ptr + static_cast<size_t>(gb) * 32;
      const half* xp = single_input_row + gb * 16;
#pragma unroll 4
      for (int step = 0; step < 8; ++step) {
        const uint4 packed = __ldcs(cp + static_cast<size_t>(step) * 32);
        const uint4 in01 = __ldg(reinterpret_cast<const uint4*>(xp + step * 16));
        const uint4 in23 =
            __ldg(reinterpret_cast<const uint4*>(xp + step * 16 + 8));
        unsigned b0, b1, b2, b3, b4, b5, b6, b7;
        int8x8_to_u32x4_fast(make_uint2(packed.x, packed.y), b0, b1, b2, b3);
        int8x8_to_u32x4_fast(make_uint2(packed.z, packed.w), b4, b5, b6, b7);
        FP16_MMA_8N8K4(blk, in01.x, in01.y, b0, b1);
        FP16_MMA_8N8K4(blk, in01.z, in01.w, b2, b3);
        FP16_MMA_8N8K4(blk, in23.x, in23.y, b4, b5);
        FP16_MMA_8N8K4(blk, in23.z, in23.w, b6, b7);
      }
      const float sc_lane = __half2float(sc_h);
      const float s0 = __shfl_sync(0xffffffffu, sc_lane, c0);
      const float s1 = __shfl_sync(0xffffffffu, sc_lane, c0 + 1);
      const float s4 = __shfl_sync(0xffffffffu, sc_lane, c0 + 4);
      const float s5 = __shfl_sync(0xffffffffu, sc_lane, c0 + 5);
      accum[0] = fmaf(blk[0], s0, accum[0]);
      accum[1] = fmaf(blk[1], s1, accum[1]);
      accum[2] = fmaf(blk[2], s0, accum[2]);
      accum[3] = fmaf(blk[3], s1, accum[3]);
      accum[4] = fmaf(blk[4], s4, accum[4]);
      accum[5] = fmaf(blk[5], s5, accum[5]);
      accum[6] = fmaf(blk[6], s4, accum[6]);
      accum[7] = fmaf(blk[7], s5, accum[7]);
    }
  } else {
    const half rg_sc_h = __ldg(group_scales + static_cast<size_t>(global_w) * n +
                               tile * 32 + lane);
    const int group_begin = global_w * 8;
    const uint4* cp = code_ptr + static_cast<size_t>(group_begin) * 32;
    const half* xp = single_input_row + group_begin * 16;
#pragma unroll
    for (int step = 0; step < 8; ++step) {
      const uint4 packed = __ldcs(cp + static_cast<size_t>(step) * 32);
      const uint4 in01 = __ldg(reinterpret_cast<const uint4*>(xp + step * 16));
      const uint4 in23 =
          __ldg(reinterpret_cast<const uint4*>(xp + step * 16 + 8));
      unsigned b0, b1, b2, b3, b4, b5, b6, b7;
      int8x8_to_u32x4_fast(make_uint2(packed.x, packed.y), b0, b1, b2, b3);
      int8x8_to_u32x4_fast(make_uint2(packed.z, packed.w), b4, b5, b6, b7);
      FP16_MMA_8N8K4(accum, in01.x, in01.y, b0, b1);
      FP16_MMA_8N8K4(accum, in01.z, in01.w, b2, b3);
      FP16_MMA_8N8K4(accum, in23.x, in23.y, b4, b5);
      FP16_MMA_8N8K4(accum, in23.z, in23.w, b6, b7);
    }
    s_rg_sc[warp][lane] = __half2float(rg_sc_h);
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int output_row = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
    const int output_col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
    partials[warp][output_row][quadpair * 8 + output_col] = accum[i];
  }
  __syncthreads();

  constexpr int kStride = Warps * 32;
  constexpr int kIters = 256 / kStride;
  float my_vals[kIters];
  const int my_slot = tile * CtaSplits + cta_s;
#pragma unroll
  for (int it = 0; it < kIters; ++it) {
    const int el = it * kStride + tid;
    const int rr = el >> 5;
    const int c_idx = el & 31;
    float v = 0.0f;
    if constexpr (!MultiKb) {
#pragma unroll
      for (int kw = 0; kw < Warps; ++kw) {
        v = fmaf(partials[kw][rr][c_idx], s_rg_sc[kw][c_idx], v);
      }
    } else {
#pragma unroll
      for (int kw = 0; kw < Warps; ++kw) {
        v += partials[kw][rr][c_idx];
      }
    }
    my_vals[it] = v;
    qpn8_stcg_f32(&g_qpn8_ctask_part[my_slot][el], v);
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    const unsigned prev = qpn8_atom_add_acq_rel(&g_qpn8_ctask_done[tile], 1u);
    s_is_last = (prev == static_cast<unsigned>(CtaSplits - 1));
    if (s_is_last) atomicExch(&g_qpn8_ctask_done[tile], 0u);
  }
  __syncthreads();
  if (!s_is_last) return;

#pragma unroll
  for (int it = 0; it < kIters; ++it) {
    const int el = it * kStride + tid;
    const int output_row = el >> 5;
    if (output_row < m) {
      const int output_col = el & 31;
      float total = 0.0f;
#pragma unroll
      for (int cs = 0; cs < CtaSplits; ++cs) {
        total +=
            (cs == cta_s)
                ? my_vals[it]
                : qpn8_ldcg_f32(&g_qpn8_ctask_part[tile * CtaSplits + cs][el]);
      }
      qpn8_store_elem<kSplitOut>(output, split_pod, output_row,
                                 tile * 32 + output_col, n, total, alpha);
    }
  }
}

// General K%128==0 M=1..64 kernel (handles K=1536, K=3072, K=10240, etc.)
// Uses grid.y = ceil(M / (RowGroups * 8)) with RowGroups in {1, 2, 4} so
// registers stay <= 128 and local memory == 0B for any K!
template <int RowGroups, int Warps, bool kSplitOut>
__global__ __launch_bounds__(Warps * 32, RowGroups <= 1 ? 4 : 2)
void int8_qpn8_tile16_gen_k_kernel(
    const uint8_t* __restrict__ codes, const half* __restrict__ group_scales,
    const half* __restrict__ input, half* __restrict__ output,
    SplitOutPod split_pod, int n, int k, int m, float alpha) {
  constexpr int kSplits = Warps * 2;
  alignas(16) __shared__ float partials[kSplits][8][17];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int quad = (lane >> 2) & 3;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);

  const int tile32 = static_cast<int>(blockIdx.x) >> 1;
  const int half_out = static_cast<int>(blockIdx.x) & 1;
  const int row_tile_base = static_cast<int>(blockIdx.y) * (RowGroups * 8);
  const int split = warp * 2 + (quad >> 1);
  const int local_qp = quad & 1;
  const int qp_code = half_out * 2 + local_qp;
  const int lane_code = (qp_code << 2) | (lane & 3) | (lane & 16);
  const int groups_k16 = k >> 4;
  const int k_blocks = k >> 7;
  const int col_base = tile32 * 32 + half_out * 16;
  const int c_base = col_base + local_qp * 8 + (((lane >> 1) & 1) << 1);

  float tot[RowGroups][8];
#pragma unroll
  for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
    for (int i = 0; i < 8; ++i) tot[mg][i] = 0.0f;
  }

  const int safe_row =
      (row_tile_base + row < m) ? (row_tile_base + row) : (m - 1);

  // Iterate over warp-uniform base_kb so all 32 lanes execute every
  // mma.sync.aligned.m8n8k4 in lockstep even when k_blocks is odd (e.g.,
  // K=1920 -> k_blocks=15). Guard inactive half-warp scale loads and FMA.
  for (int base_kb = warp * 2; base_kb < k_blocks; base_kb += kSplits) {
    const int kb = base_kb + (quad >> 1);
    const bool active = (kb < k_blocks);
    const int safe_kb = active ? kb : 0;
    const int group_begin = safe_kb * 8;
    const uint4* cp =
        reinterpret_cast<const uint4*>(codes) +
        (static_cast<size_t>(tile32) * groups_k16 + group_begin) * 32 +
        lane_code;
    float sc0 = 0.0f, sc1 = 0.0f, sc4 = 0.0f, sc5 = 0.0f;
    if (active) {
      const half* sc_row = group_scales + static_cast<size_t>(kb) * n + c_base;
      sc0 = __half2float(__ldg(sc_row + 0));
      sc1 = __half2float(__ldg(sc_row + 1));
      sc4 = __half2float(__ldg(sc_row + 4));
      sc5 = __half2float(__ldg(sc_row + 5));
    }

    float sub[RowGroups][8];
#pragma unroll
    for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
      for (int i = 0; i < 8; ++i) sub[mg][i] = 0.0f;
    }

    if constexpr (RowGroups <= 2) {
      uint4 p0 = __ldcs(cp);
      uint4 p1 = __ldcs(cp + 32);
#pragma unroll 1
      for (int step = 0; step < 8; ++step) {
        const uint4 cur_p = p0;
        p0 = p1;
        if (step + 2 < 8) p1 = __ldcs(cp + (step + 2) * 32);
        unsigned b0, b1, b2, b3, b4, b5, b6, b7;
        int8x8_to_u32x4_fast(make_uint2(cur_p.x, cur_p.y), b0, b1, b2, b3);
        int8x8_to_u32x4_fast(make_uint2(cur_p.z, cur_p.w), b4, b5, b6, b7);
        const int k_off = (group_begin + step) * 16;
#pragma unroll
        for (int mg = 0; mg < RowGroups; ++mg) {
          const int r_glob = row_tile_base + mg * 8 + row;
          const int r_eff = (r_glob < m) ? r_glob : safe_row;
          const half* xp = input + static_cast<size_t>(r_eff) * k + k_off;
          const uint4 in01 = __ldg(reinterpret_cast<const uint4*>(xp));
          const uint4 in23 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
          FP16_MMA_8N8K4(sub[mg], in01.x, in01.y, b0, b1);
          FP16_MMA_8N8K4(sub[mg], in01.z, in01.w, b2, b3);
          FP16_MMA_8N8K4(sub[mg], in23.x, in23.y, b4, b5);
          FP16_MMA_8N8K4(sub[mg], in23.z, in23.w, b6, b7);
        }
      }
    } else {
      uint4 cur_p = __ldcs(cp);
#pragma unroll 1
      for (int step = 0; step < 8; ++step) {
        uint4 nxt_p = make_uint4(0u, 0u, 0u, 0u);
        if (step + 1 < 8) nxt_p = __ldcs(cp + (step + 1) * 32);
        unsigned b0, b1, b2, b3, b4, b5, b6, b7;
        int8x8_to_u32x4_fast(make_uint2(cur_p.x, cur_p.y), b0, b1, b2, b3);
        int8x8_to_u32x4_fast(make_uint2(cur_p.z, cur_p.w), b4, b5, b6, b7);
        const int k_off = (group_begin + step) * 16;
#pragma unroll
        for (int mg = 0; mg < RowGroups; ++mg) {
          const int r_glob = row_tile_base + mg * 8 + row;
          const int r_eff = (r_glob < m) ? r_glob : safe_row;
          const half* xp = input + static_cast<size_t>(r_eff) * k + k_off;
          const uint4 in01 = __ldg(reinterpret_cast<const uint4*>(xp));
          const uint4 in23 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
          FP16_MMA_8N8K4(sub[mg], in01.x, in01.y, b0, b1);
          FP16_MMA_8N8K4(sub[mg], in01.z, in01.w, b2, b3);
          FP16_MMA_8N8K4(sub[mg], in23.x, in23.y, b4, b5);
          FP16_MMA_8N8K4(sub[mg], in23.z, in23.w, b6, b7);
        }
        cur_p = nxt_p;
      }
    }

    if (active) {
#pragma unroll
      for (int mg = 0; mg < RowGroups; ++mg) {
        tot[mg][0] = fmaf(sub[mg][0], sc0, tot[mg][0]);
        tot[mg][1] = fmaf(sub[mg][1], sc1, tot[mg][1]);
        tot[mg][2] = fmaf(sub[mg][2], sc0, tot[mg][2]);
        tot[mg][3] = fmaf(sub[mg][3], sc1, tot[mg][3]);
        tot[mg][4] = fmaf(sub[mg][4], sc4, tot[mg][4]);
        tot[mg][5] = fmaf(sub[mg][5], sc5, tot[mg][5]);
        tot[mg][6] = fmaf(sub[mg][6], sc4, tot[mg][6]);
        tot[mg][7] = fmaf(sub[mg][7], sc5, tot[mg][7]);
      }
    }
  }

#pragma unroll
  for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int out_r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
      const int out_c =
          local_qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      partials[split][out_r][out_c] = tot[mg][i];
    }
    __syncthreads();
    if (tid < 128) {
      const int r_loc = tid >> 4;
      const int c_loc = tid & 15;
      const int out_row = row_tile_base + mg * 8 + r_loc;
      if (out_row < m) {
        float val = 0.0f;
#pragma unroll
        for (int s = 0; s < kSplits; ++s) {
          val += partials[s][r_loc][c_loc];
        }
        qpn8_store_elem<kSplitOut>(output, split_pod, out_row, col_base + c_loc,
                                   n, val, alpha);
      }
    }
    if (mg + 1 < RowGroups) __syncthreads();
  }
}

// ============================================================================
// Exact 20-Split K=2560 QPN8 + Fused FP16 b/a Kernels (10 warps = 320 threads,
// 2 splits/warp = 1 K-block per split, ZERO K-block loop, lmem == 0B!).
// Covers Flash-Next 36 GDN + 12 QSA projections across M=1..64.
// ============================================================================

template <bool ApplyAlpha>
__device__ __forceinline__ void qpn8_k2560_m8_fused_ba_cta(
    uint4* s_w4, const half* __restrict__ input,
    const half* __restrict__ ba_weight, half* __restrict__ b_output,
    half* __restrict__ a_output, int ba_cta, int ba_n, int m, float alpha,
    int tid, int warp, int lane) {
  constexpr int kK = 2560;
  constexpr int n_u4 = kK >> 3;  // 320 == blockDim.x (1 uint4/thread/row!)
  const int r0 = ba_cta * 2;
  const int r1 = r0 + 1;
  if (r0 < ba_n) {
    s_w4[tid] = __ldg(reinterpret_cast<const uint4*>(
                          ba_weight + static_cast<size_t>(r0) * kK) +
                      tid);
  }
  if (r1 < ba_n) {
    s_w4[n_u4 + tid] = __ldg(reinterpret_cast<const uint4*>(
                                 ba_weight + static_cast<size_t>(r1) * kK) +
                             tid);
  }
  __syncthreads();
  if (warp < m && r0 < ba_n) {
    const uint4* x_u4 = reinterpret_cast<const uint4*>(
        input + static_cast<size_t>(warp) * kK);
    float acc0 = 0.0f;
    float acc1 = 0.0f;
#pragma unroll 2
    for (int idx = lane; idx < n_u4; idx += 32) {
      const uint4 x4 = __ldg(x_u4 + idx);
      const float2 xf0 =
          __half22float2(*reinterpret_cast<const half2*>(&x4.x));
      const float2 xf1 =
          __half22float2(*reinterpret_cast<const half2*>(&x4.y));
      const float2 xf2 =
          __half22float2(*reinterpret_cast<const half2*>(&x4.z));
      const float2 xf3 =
          __half22float2(*reinterpret_cast<const half2*>(&x4.w));
      const uint4 w4a = s_w4[idx];
      const float2 w00 =
          __half22float2(*reinterpret_cast<const half2*>(&w4a.x));
      const float2 w01 =
          __half22float2(*reinterpret_cast<const half2*>(&w4a.y));
      const float2 w02 =
          __half22float2(*reinterpret_cast<const half2*>(&w4a.z));
      const float2 w03 =
          __half22float2(*reinterpret_cast<const half2*>(&w4a.w));
      acc0 = fmaf(xf0.x, w00.x, acc0);
      acc0 = fmaf(xf0.y, w00.y, acc0);
      acc0 = fmaf(xf1.x, w01.x, acc0);
      acc0 = fmaf(xf1.y, w01.y, acc0);
      acc0 = fmaf(xf2.x, w02.x, acc0);
      acc0 = fmaf(xf2.y, w02.y, acc0);
      acc0 = fmaf(xf3.x, w03.x, acc0);
      acc0 = fmaf(xf3.y, w03.y, acc0);
      if (r1 < ba_n) {
        const uint4 w4b = s_w4[n_u4 + idx];
        const float2 w10 =
            __half22float2(*reinterpret_cast<const half2*>(&w4b.x));
        const float2 w11 =
            __half22float2(*reinterpret_cast<const half2*>(&w4b.y));
        const float2 w12 =
            __half22float2(*reinterpret_cast<const half2*>(&w4b.z));
        const float2 w13 =
            __half22float2(*reinterpret_cast<const half2*>(&w4b.w));
        acc1 = fmaf(xf0.x, w10.x, acc1);
        acc1 = fmaf(xf0.y, w10.y, acc1);
        acc1 = fmaf(xf1.x, w11.x, acc1);
        acc1 = fmaf(xf1.y, w11.y, acc1);
        acc1 = fmaf(xf2.x, w12.x, acc1);
        acc1 = fmaf(xf2.y, w12.y, acc1);
        acc1 = fmaf(xf3.x, w13.x, acc1);
        acc1 = fmaf(xf3.y, w13.y, acc1);
      }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      acc0 += __shfl_down_sync(0xffffffffu, acc0, offset);
      acc1 += __shfl_down_sync(0xffffffffu, acc1, offset);
    }
    if (lane == 0) {
      const int half_ba = ba_n >> 1;
      auto store_ba = [&](int rr, float acc) {
        if (rr >= ba_n) return;
        const half h = __float2half_rn(ApplyAlpha ? (acc * alpha) : acc);
        if (a_output == nullptr) {
          b_output[static_cast<size_t>(warp) * ba_n + rr] = h;
        } else if (rr < half_ba) {
          b_output[static_cast<size_t>(warp) * half_ba + rr] = h;
        } else {
          a_output[static_cast<size_t>(warp) * half_ba + rr - half_ba] = h;
        }
      };
      store_ba(r0, acc0);
      store_ba(r1, acc1);
    }
  }
}

// Fast exact K=2560 M<=8 kernel specialized for 1 or 2 outputs with alpha=1.0
// (zero SplitOutPod param overhead, exact 20 K=128 splits, 0 idle warps!).
template <bool FusedBA, bool Split2>
__global__ __launch_bounds__(320, 3) void int8_qpn8_tile16_k2560_m8_fast2_kernel(
    const uint8_t* __restrict__ codes, const half* __restrict__ group_scales,
    const half* __restrict__ input, half* __restrict__ output,
    half* __restrict__ out1, const half* __restrict__ ba_weight,
    half* __restrict__ b_output, half* __restrict__ a_output, int ba_n,
    int out0_n, int n, int m) {
  constexpr int kK = 2560;
  alignas(16) __shared__ float partials[20][8 * 17];
  __shared__ float s_rg_sc[20][16];
  static_assert(sizeof(partials) >= 2 * 320 * sizeof(uint4),
                "partials must hold two K=2560 FP16 b/a weight rows");

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int qpn_ctas = n >> 4;

  if constexpr (FusedBA) {
    if (static_cast<int>(blockIdx.x) >= qpn_ctas) {
      qpn8_k2560_m8_fused_ba_cta<false>(
          reinterpret_cast<uint4*>(&partials[0][0]), input, ba_weight, b_output,
          a_output, static_cast<int>(blockIdx.x) - qpn_ctas, ba_n, m, 1.0f, tid,
          warp, lane);
      return;
    }
  }

  const int tile32 = static_cast<int>(blockIdx.x) >> 1;
  const int half_out = static_cast<int>(blockIdx.x) & 1;
  const int quad = (lane >> 2) & 3;
  const int split = warp * 2 + (quad >> 1);  // 0..19
  const int local_qp = quad & 1;
  const int qp_code = half_out * 2 + local_qp;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int lane_code = (qp_code << 2) | (lane & 3) | (lane & 16);
  const int group_begin = split * 8;
  const uint4* cp =
      reinterpret_cast<const uint4*>(codes) +
      (static_cast<size_t>(tile32) * 160 + group_begin) * 32 + lane_code;
  const half* xp = input +
                   static_cast<size_t>(row < m ? row : (m - 1)) * kK +
                   group_begin * 16;

  const int col_base = tile32 * 32 + half_out * 16;
  const int sc_col = local_qp * 8 + row;
  const half sc_h =
      __ldg(group_scales + static_cast<size_t>(split) * n + col_base + sc_col);

  float accum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int step = 0; step < 8; ++step) {
    const uint4 cur_p = __ldcs(cp + step * 32);
    const uint4 in01 = __ldg(reinterpret_cast<const uint4*>(xp + step * 16));
    const uint4 in23 =
        __ldg(reinterpret_cast<const uint4*>(xp + step * 16 + 8));
    unsigned b0, b1, b2, b3, b4, b5, b6, b7;
    int8x8_to_u32x4_fast(make_uint2(cur_p.x, cur_p.y), b0, b1, b2, b3);
    int8x8_to_u32x4_fast(make_uint2(cur_p.z, cur_p.w), b4, b5, b6, b7);
    FP16_MMA_8N8K4(accum, in01.x, in01.y, b0, b1);
    FP16_MMA_8N8K4(accum, in01.z, in01.w, b2, b3);
    FP16_MMA_8N8K4(accum, in23.x, in23.y, b4, b5);
    FP16_MMA_8N8K4(accum, in23.z, in23.w, b6, b7);
  }
  s_rg_sc[split][sc_col] = __half2float(sc_h);

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int output_row = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
    const int output_col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
    partials[split][output_row * 17 + local_qp * 8 + output_col] = accum[i];
  }
  __syncthreads();

  if (tid < 128) {
    const int r = tid >> 4;
    const int c = tid & 15;
    if (r < m) {
      float val = 0.0f;
      const int p_idx = r * 17 + c;
#pragma unroll
      for (int s = 0; s < 20; ++s) {
        val = fmaf(partials[s][p_idx], s_rg_sc[s][c], val);
      }
      const int col = col_base + c;
      const half hval = __float2half_rn(val);
      if constexpr (Split2) {
        if (col < out0_n) {
          output[static_cast<size_t>(r) * out0_n + col] = hval;
        } else {
          out1[static_cast<size_t>(r) * (n - out0_n) + (col - out0_n)] = hval;
        }
      } else {
        output[static_cast<size_t>(r) * n + col] = hval;
      }
    }
  }
}

// General exact K=2560 M<=8 kernel (1..5 split outputs, arbitrary alpha, FusedBA).
template <bool FusedBA, bool kSplitOut>
__global__ __launch_bounds__(320, 3) void int8_qpn8_tile16_k2560_m8_kernel(
    const uint8_t* __restrict__ codes, const half* __restrict__ group_scales,
    const half* __restrict__ input, half* __restrict__ output,
    SplitOutPod split_pod, const half* __restrict__ ba_weight,
    half* __restrict__ b_output, half* __restrict__ a_output, int ba_n, int n,
    int m, float alpha) {
  constexpr int kK = 2560;
  alignas(16) __shared__ float partials[20][8 * 17];
  __shared__ float s_rg_sc[20][16];
  static_assert(sizeof(partials) >= 2 * 320 * sizeof(uint4),
                "partials must hold two K=2560 FP16 b/a weight rows");

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int qpn_ctas = n >> 4;

  if constexpr (FusedBA) {
    if (static_cast<int>(blockIdx.x) >= qpn_ctas) {
      qpn8_k2560_m8_fused_ba_cta<true>(
          reinterpret_cast<uint4*>(&partials[0][0]), input, ba_weight, b_output,
          a_output, static_cast<int>(blockIdx.x) - qpn_ctas, ba_n, m, alpha,
          tid, warp, lane);
      return;
    }
  }

  const int tile32 = static_cast<int>(blockIdx.x) >> 1;
  const int half_out = static_cast<int>(blockIdx.x) & 1;
  const int quad = (lane >> 2) & 3;
  const int split = warp * 2 + (quad >> 1);  // 0..19
  const int local_qp = quad & 1;
  const int qp_code = half_out * 2 + local_qp;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int lane_code = (qp_code << 2) | (lane & 3) | (lane & 16);
  const int group_begin = split * 8;
  const uint4* cp =
      reinterpret_cast<const uint4*>(codes) +
      (static_cast<size_t>(tile32) * 160 + group_begin) * 32 + lane_code;
  const half* xp = input +
                   static_cast<size_t>(row < m ? row : (m - 1)) * kK +
                   group_begin * 16;

  const int col_base = tile32 * 32 + half_out * 16;
  const int sc_col = local_qp * 8 + row;
  const half sc_h =
      __ldg(group_scales + static_cast<size_t>(split) * n + col_base + sc_col);

  float accum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int step = 0; step < 8; ++step) {
    const uint4 cur_p = __ldcs(cp + step * 32);
    const uint4 in01 = __ldg(reinterpret_cast<const uint4*>(xp + step * 16));
    const uint4 in23 =
        __ldg(reinterpret_cast<const uint4*>(xp + step * 16 + 8));
    unsigned b0, b1, b2, b3, b4, b5, b6, b7;
    int8x8_to_u32x4_fast(make_uint2(cur_p.x, cur_p.y), b0, b1, b2, b3);
    int8x8_to_u32x4_fast(make_uint2(cur_p.z, cur_p.w), b4, b5, b6, b7);
    FP16_MMA_8N8K4(accum, in01.x, in01.y, b0, b1);
    FP16_MMA_8N8K4(accum, in01.z, in01.w, b2, b3);
    FP16_MMA_8N8K4(accum, in23.x, in23.y, b4, b5);
    FP16_MMA_8N8K4(accum, in23.z, in23.w, b6, b7);
  }
  s_rg_sc[split][sc_col] = __half2float(sc_h);

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int output_row = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
    const int output_col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
    partials[split][output_row * 17 + local_qp * 8 + output_col] = accum[i];
  }
  __syncthreads();

  if (tid < 128) {
    const int r = tid >> 4;
    const int c = tid & 15;
    if (r < m) {
      float val = 0.0f;
      const int p_idx = r * 17 + c;
#pragma unroll
      for (int s = 0; s < 20; ++s) {
        val = fmaf(partials[s][p_idx], s_rg_sc[s][c], val);
      }
      qpn8_store_elem<kSplitOut>(output, split_pod, r, col_base + c, n, val,
                                 alpha);
    }
  }
}

// Exact 20-split K=2560 M=9..64 kernel (RowGroups in {2, 4}, grid.y handles
// M=33..64, HMMA884 FusedBA for 16 cols/CTA, lmem == 0B!).
template <int RowGroups, bool FusedBA, bool kSplitOut>
__global__ __launch_bounds__(320, 2) void int8_qpn8_tile16_k2560_mbatch_kernel(
    const uint8_t* __restrict__ codes, const half* __restrict__ group_scales,
    const half* __restrict__ input, half* __restrict__ output,
    SplitOutPod split_pod, const half* __restrict__ ba_weight,
    half* __restrict__ b_output, half* __restrict__ a_output, int ba_n, int n,
    int m, float alpha) {
  static_assert(RowGroups == 2 || RowGroups == 4,
                "K=2560 mbatch supports RowGroups in {2, 4}");
  constexpr int kK = 2560;
  alignas(16) __shared__ float partials[20][8][17];
  __shared__ float s_rg_sc[20][16];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int quad = (lane >> 2) & 3;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int qpn_ctas = n >> 4;
  const int row_tile_base = static_cast<int>(blockIdx.y) * (RowGroups * 8);
  const int split = warp * 2 + (quad >> 1);  // 0..19
  const int local_qp = quad & 1;
  const int group_begin = split * 8;

  if constexpr (FusedBA) {
    if (static_cast<int>(blockIdx.x) >= qpn_ctas) {
      const int ba_cta = static_cast<int>(blockIdx.x) - qpn_ctas;
      const int ba_col_base = ba_cta * 16;
      if (ba_col_base >= ba_n) return;
      const int ba_col = ba_col_base + local_qp * 8 + row;
      const half* b_row_ptr =
          (ba_col < ba_n)
              ? (ba_weight + static_cast<size_t>(ba_col) * kK +
                 group_begin * 16)
              : nullptr;

      float ba_acc[RowGroups][8];
#pragma unroll
      for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
        for (int i = 0; i < 8; ++i) ba_acc[mg][i] = 0.0f;
      }

#pragma unroll 1
      for (int step = 0; step < 8; ++step) {
        uint4 bw0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 bw1 = make_uint4(0u, 0u, 0u, 0u);
        if (b_row_ptr != nullptr) {
          const half* bp = b_row_ptr + step * 16;
          bw0 = __ldg(reinterpret_cast<const uint4*>(bp));
          bw1 = __ldg(reinterpret_cast<const uint4*>(bp + 8));
        }
        const int k_off = (group_begin + step) * 16;
#pragma unroll
        for (int mg = 0; mg < RowGroups; ++mg) {
          const int r_glob = row_tile_base + mg * 8 + row;
          uint4 in01 = make_uint4(0u, 0u, 0u, 0u);
          uint4 in23 = make_uint4(0u, 0u, 0u, 0u);
          if (r_glob < m) {
            const half* xp = input + static_cast<size_t>(r_glob) * kK + k_off;
            in01 = __ldg(reinterpret_cast<const uint4*>(xp));
            in23 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
          }
          FP16_MMA_8N8K4(ba_acc[mg], in01.x, in01.y, bw0.x, bw0.y);
          FP16_MMA_8N8K4(ba_acc[mg], in01.z, in01.w, bw0.z, bw0.w);
          FP16_MMA_8N8K4(ba_acc[mg], in23.x, in23.y, bw1.x, bw1.y);
          FP16_MMA_8N8K4(ba_acc[mg], in23.z, in23.w, bw1.z, bw1.w);
        }
      }

      const int half_ba = ba_n >> 1;
#pragma unroll
      for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int out_r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
          const int out_c =
              local_qp * 8 +
              ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
          partials[split][out_r][out_c] = ba_acc[mg][i];
        }
        __syncthreads();
        if (tid < 128) {
          const int r_loc = tid >> 4;
          const int c_loc = tid & 15;
          const int out_row = row_tile_base + mg * 8 + r_loc;
          const int out_col = ba_col_base + c_loc;
          if (out_row < m && out_col < ba_n) {
            float sum = 0.0f;
#pragma unroll
            for (int s = 0; s < 20; ++s) sum += partials[s][r_loc][c_loc];
            const half val = __float2half_rn(sum * alpha);
            if (a_output == nullptr) {
              b_output[static_cast<size_t>(out_row) * ba_n + out_col] = val;
            } else if (out_col < half_ba) {
              b_output[static_cast<size_t>(out_row) * half_ba + out_col] = val;
            } else {
              a_output[static_cast<size_t>(out_row) * half_ba +
                       (out_col - half_ba)] = val;
            }
          }
        }
        if (mg + 1 < RowGroups) __syncthreads();
      }
      return;
    }
  }

  const int tile32 = static_cast<int>(blockIdx.x) >> 1;
  const int half_out = static_cast<int>(blockIdx.x) & 1;
  const int qp_code = half_out * 2 + local_qp;
  const int lane_code = (qp_code << 2) | (lane & 3) | (lane & 16);
  const uint4* cp =
      reinterpret_cast<const uint4*>(codes) +
      (static_cast<size_t>(tile32) * 160 + group_begin) * 32 + lane_code;

  const int col_base = tile32 * 32 + half_out * 16;
  const int sc_col = local_qp * 8 + row;
  s_rg_sc[split][sc_col] = __half2float(
      __ldg(group_scales + static_cast<size_t>(split) * n + col_base + sc_col));

  float accum[RowGroups][8];
#pragma unroll
  for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
    for (int i = 0; i < 8; ++i) accum[mg][i] = 0.0f;
  }

#pragma unroll 1
  for (int step = 0; step < 8; ++step) {
    const uint4 cur_p = __ldcs(cp + step * 32);
    unsigned b0, b1, b2, b3, b4, b5, b6, b7;
    int8x8_to_u32x4_fast(make_uint2(cur_p.x, cur_p.y), b0, b1, b2, b3);
    int8x8_to_u32x4_fast(make_uint2(cur_p.z, cur_p.w), b4, b5, b6, b7);
    const int k_off = (group_begin + step) * 16;
#pragma unroll
    for (int mg = 0; mg < RowGroups; ++mg) {
      const int r_glob = row_tile_base + mg * 8 + row;
      const int r_clamped = (r_glob < m) ? r_glob : (m - 1);
      const half* xp = input + static_cast<size_t>(r_clamped) * kK + k_off;
      const uint4 in01 = __ldg(reinterpret_cast<const uint4*>(xp));
      const uint4 in23 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
      FP16_MMA_8N8K4(accum[mg], in01.x, in01.y, b0, b1);
      FP16_MMA_8N8K4(accum[mg], in01.z, in01.w, b2, b3);
      FP16_MMA_8N8K4(accum[mg], in23.x, in23.y, b4, b5);
      FP16_MMA_8N8K4(accum[mg], in23.z, in23.w, b6, b7);
    }
  }

#pragma unroll
  for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int out_r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
      const int out_c =
          local_qp * 8 +
          ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      partials[split][out_r][out_c] = accum[mg][i];
    }
    __syncthreads();
    if (tid < 128) {
      const int r_loc = tid >> 4;
      const int c_loc = tid & 15;
      const int out_row = row_tile_base + mg * 8 + r_loc;
      if (out_row < m) {
        float val = 0.0f;
#pragma unroll
        for (int s = 0; s < 20; ++s) {
          val = fmaf(partials[s][r_loc][c_loc], s_rg_sc[s][c_loc], val);
        }
        qpn8_store_elem<kSplitOut>(output, split_pod, out_row, col_base + c_loc,
                                   n, val, alpha);
      }
    }
    if (mg + 1 < RowGroups) __syncthreads();
  }
}

template <int RowGroups>
OnecatStatus dispatch_qpn8_k2560_mbatch_rg(
    dim3 grid, const uint8_t* cw, const half* sc, const half* ah, half* out0,
    const SplitOutPod& pod, const half* baw, half* bo, half* ao, int32_t ba_n,
    int32_t total_n, int32_t m, float alpha, bool fused_ba, bool split_out,
    cudaStream_t cu_stream) {
  if (fused_ba && split_out) {
    int8_qpn8_tile16_k2560_mbatch_kernel<RowGroups, true, true>
        <<<grid, 320u, 0, cu_stream>>>(cw, sc, ah, out0, pod, baw, bo, ao, ba_n,
                                       total_n, m, alpha);
  } else if (fused_ba) {
    int8_qpn8_tile16_k2560_mbatch_kernel<RowGroups, true, false>
        <<<grid, 320u, 0, cu_stream>>>(cw, sc, ah, out0, pod, baw, bo, ao, ba_n,
                                       total_n, m, alpha);
  } else if (split_out) {
    int8_qpn8_tile16_k2560_mbatch_kernel<RowGroups, false, true>
        <<<grid, 320u, 0, cu_stream>>>(cw, sc, ah, out0, pod, baw, bo, ao, ba_n,
                                       total_n, m, alpha);
  } else {
    int8_qpn8_tile16_k2560_mbatch_kernel<RowGroups, false, false>
        <<<grid, 320u, 0, cu_stream>>>(cw, sc, ah, out0, pod, baw, bo, ao, ba_n,
                                       total_n, m, alpha);
  }
  return check_kernel_launch("int8_qpn8_tile16_k2560_mbatch_kernel");
}

}  // namespace

namespace onecat::sm70::fp8_detail {

OnecatStatus launch_int8_qpn8_k2560(
    const half* ah, const uint8_t* cw, const half* sc, half* out0,
    const SplitOutPod& pod, const half* baw, half* bo, half* ao, int32_t ba_n,
    int32_t total_n, int32_t num_outs, int32_t m, float alpha, bool split_out,
    bool fused_ba, cudaStream_t cu_stream) {
  const unsigned int qpn_ctas = static_cast<unsigned int>(total_n >> 4);
  if (m <= 8) {
    const unsigned int ba_ctas =
        fused_ba ? static_cast<unsigned int>((ba_n + 1) >> 1) : 0u;
    const unsigned int gx = qpn_ctas + ba_ctas;
    if (alpha == 1.0f && num_outs <= 2) {
      auto* out1 = (num_outs == 2) ? pod.o1 : nullptr;
      const int out0_n = pod.n0;
      if (fused_ba && num_outs == 2) {
        int8_qpn8_tile16_k2560_m8_fast2_kernel<true, true>
            <<<gx, 320u, 0, cu_stream>>>(cw, sc, ah, out0, out1, baw, bo, ao,
                                         ba_n, out0_n, total_n, m);
      } else if (fused_ba) {
        int8_qpn8_tile16_k2560_m8_fast2_kernel<true, false>
            <<<gx, 320u, 0, cu_stream>>>(cw, sc, ah, out0, out1, baw, bo, ao,
                                         ba_n, out0_n, total_n, m);
      } else if (num_outs == 2) {
        int8_qpn8_tile16_k2560_m8_fast2_kernel<false, true>
            <<<gx, 320u, 0, cu_stream>>>(cw, sc, ah, out0, out1, baw, bo, ao,
                                         ba_n, out0_n, total_n, m);
      } else {
        int8_qpn8_tile16_k2560_m8_fast2_kernel<false, false>
            <<<gx, 320u, 0, cu_stream>>>(cw, sc, ah, out0, out1, baw, bo, ao,
                                         ba_n, out0_n, total_n, m);
      }
      return check_kernel_launch("int8_qpn8_tile16_k2560_m8_fast2_kernel");
    }
    if (fused_ba && split_out) {
      int8_qpn8_tile16_k2560_m8_kernel<true, true><<<gx, 320u, 0, cu_stream>>>(
          cw, sc, ah, out0, pod, baw, bo, ao, ba_n, total_n, m, alpha);
    } else if (fused_ba) {
      int8_qpn8_tile16_k2560_m8_kernel<true, false><<<gx, 320u, 0, cu_stream>>>(
          cw, sc, ah, out0, pod, baw, bo, ao, ba_n, total_n, m, alpha);
    } else if (split_out) {
      int8_qpn8_tile16_k2560_m8_kernel<false, true><<<gx, 320u, 0, cu_stream>>>(
          cw, sc, ah, out0, pod, baw, bo, ao, ba_n, total_n, m, alpha);
    } else {
      int8_qpn8_tile16_k2560_m8_kernel<false, false>
          <<<gx, 320u, 0, cu_stream>>>(cw, sc, ah, out0, pod, baw, bo, ao, ba_n,
                                       total_n, m, alpha);
    }
    return check_kernel_launch("int8_qpn8_tile16_k2560_m8_kernel");
  }

  const unsigned int ba_ctas =
      fused_ba ? static_cast<unsigned int>((ba_n + 15) >> 4) : 0u;
  const unsigned int gx = qpn_ctas + ba_ctas;
  if (m <= 16) {
    return dispatch_qpn8_k2560_mbatch_rg<2>(
        dim3(gx, 1u, 1u), cw, sc, ah, out0, pod, baw, bo, ao, ba_n, total_n, m,
        alpha, fused_ba, split_out, cu_stream);
  }
  const unsigned int gy = static_cast<unsigned int>((m + 31) >> 5);
  return dispatch_qpn8_k2560_mbatch_rg<4>(dim3(gx, gy, 1u), cw, sc, ah, out0,
                                          pod, baw, bo, ao, ba_n, total_n, m,
                                          alpha, fused_ba, split_out, cu_stream);
}

OnecatStatus launch_int8_qpn8_non2048(const half* ah, const uint8_t* cw,
                                      const half* sc, half* out0,
                                      const SplitOutPod& pod, int32_t total_n,
                                      int32_t m, int32_t k, float alpha,
                                      bool split_out, cudaStream_t cu_stream) {
  const unsigned int qpn_ctas = static_cast<unsigned int>(total_n >> 4);

  if (k == 1024) {
#define LAUNCH_QPN8_K1024(RG)                                              \
  do {                                                                     \
    const unsigned int gy =                                                \
        static_cast<unsigned int>((m + (RG * 8) - 1) / (RG * 8));          \
    const dim3 grid(qpn_ctas, gy, 1u);                                     \
    if (split_out) {                                                       \
      int8_qpn8_tile16_k1024_kernel<RG, true>                              \
          <<<grid, 128u, 0, cu_stream>>>(cw, sc, ah, out0, pod, total_n,   \
                                         m, alpha);                        \
    } else {                                                               \
      int8_qpn8_tile16_k1024_kernel<RG, false>                             \
          <<<grid, 128u, 0, cu_stream>>>(cw, sc, ah, out0, pod, total_n,   \
                                         m, alpha);                        \
    }                                                                      \
  } while (0)
    if (m <= 8) {
      LAUNCH_QPN8_K1024(1);
    } else if (m <= 16) {
      LAUNCH_QPN8_K1024(2);
    } else {
      LAUNCH_QPN8_K1024(4);
    }
#undef LAUNCH_QPN8_K1024
    return check_kernel_launch("int8_qpn8_tile16_k1024_kernel");
  }

  if (k == 512 && m <= 8) {
    if (split_out) {
      int8_qpn8_tile16_k512_m8_kernel<true><<<qpn_ctas, 64u, 0, cu_stream>>>(
          cw, sc, ah, out0, pod, total_n, m, alpha);
    } else {
      int8_qpn8_tile16_k512_m8_kernel<false><<<qpn_ctas, 64u, 0, cu_stream>>>(
          cw, sc, ah, out0, pod, total_n, m, alpha);
    }
    return check_kernel_launch("int8_qpn8_tile16_k512_m8_kernel");
  }

  if (k == 1536 && m <= 8) {
    if (split_out) {
      int8_qpn8_tile16_k1536_m8_kernel<true><<<qpn_ctas, 192u, 0, cu_stream>>>(
          cw, sc, ah, out0, pod, total_n, m, alpha);
    } else {
      int8_qpn8_tile16_k1536_m8_kernel<false><<<qpn_ctas, 192u, 0, cu_stream>>>(
          cw, sc, ah, out0, pod, total_n, m, alpha);
    }
    return check_kernel_launch("int8_qpn8_tile16_k1536_m8_kernel");
  }

  if (k == 10240 && m <= 8 && (total_n >> 5) <= kMaxCtaSkTiles &&
      (total_n >> 5) * 5 <= kMaxCtaSkSlots) {
    const unsigned int gx_sk = static_cast<unsigned int>((total_n >> 5) * 5);
    if (split_out) {
      int8_qpn8_splitk_cta_sm70_kernel<8, 5, true, true>
          <<<gx_sk, 256u, 0, cu_stream>>>(cw, sc, ah, out0, pod, total_n, k, m,
                                          alpha);
    } else {
      int8_qpn8_splitk_cta_sm70_kernel<8, 5, false, true>
          <<<gx_sk, 256u, 0, cu_stream>>>(cw, sc, ah, out0, pod, total_n, k, m,
                                          alpha);
    }
    return check_kernel_launch("int8_qpn8_splitk_cta_sm70_kernel(fc)");
  }

  const int k_blocks = k >> 7;
  const bool use_w8 = (k_blocks >= 16);
#define LAUNCH_QPN8_GEN(RG, W)                                                \
  do {                                                                        \
    const unsigned int gy =                                                   \
        static_cast<unsigned int>((m + (RG * 8) - 1) / (RG * 8));             \
    const dim3 grid(qpn_ctas, gy, 1u);                                        \
    if (split_out) {                                                          \
      int8_qpn8_tile16_gen_k_kernel<RG, W, true>                              \
          <<<grid, static_cast<unsigned int>(W * 32), 0, cu_stream>>>(        \
              cw, sc, ah, out0, pod, total_n, k, m, alpha);                   \
    } else {                                                                  \
      int8_qpn8_tile16_gen_k_kernel<RG, W, false>                             \
          <<<grid, static_cast<unsigned int>(W * 32), 0, cu_stream>>>(        \
              cw, sc, ah, out0, pod, total_n, k, m, alpha);                   \
    }                                                                         \
  } while (0)
  if (use_w8) {
    if (m <= 8) {
      LAUNCH_QPN8_GEN(1, 8);
    } else if (m <= 16) {
      LAUNCH_QPN8_GEN(2, 8);
    } else {
      LAUNCH_QPN8_GEN(4, 8);
    }
  } else {
    if (m <= 8) {
      LAUNCH_QPN8_GEN(1, 4);
    } else if (m <= 16) {
      LAUNCH_QPN8_GEN(2, 4);
    } else {
      LAUNCH_QPN8_GEN(4, 4);
    }
  }
#undef LAUNCH_QPN8_GEN
  return check_kernel_launch("int8_qpn8_tile16_gen_k_kernel");
}

}  // namespace onecat::sm70::fp8_detail
