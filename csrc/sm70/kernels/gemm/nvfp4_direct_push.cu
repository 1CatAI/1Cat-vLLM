// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 NVFP4 QPN2 DirectPush, Coop Batch, Split4, QKVZ+BA & M1 Argmax (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "dense_tiled_hmma.cuh"
#include "nvfp4_qpn2_sota.cuh"

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::dequant_e2m1x8_qpn2;
using onecat::sm70::fp8_e4m3_to_half2_pow7_dup;
using onecat::sm70::MmaAcc8;
using onecat::sm70::Nvfp4Qpn2CodeReader;
using onecat::sm70::qpn2_col_from_lane;
using onecat::sm70::silu_f32;
using onecat::sm70::warp_reduce_sum;
using onecat::sm70::nvfp4_detail::DirectPushMailbox;
using onecat::sm70::nvfp4_detail::dp_escape_u16;
using onecat::sm70::nvfp4_detail::dp_ld_cv_u32;
using onecat::sm70::nvfp4_detail::dp_st_vol_v4;
using onecat::sm70::nvfp4_detail::k16_half_index;
using onecat::sm70::nvfp4_detail::launch_nvfp4_qpn2_sota;
using onecat::sm70::nvfp4_detail::launch_pack_k16;
using onecat::sm70::nvfp4_detail::load_u2_unaligned;
using onecat::sm70::nvfp4_detail::pack_h2_u32;
using onecat::sm70::nvfp4_detail::qpn2_hmma_kloop_m8;

struct Split4Out {
  half* out0;
  half* out1;
  half* out2;
  half* out3;
  int w0;
  int w1;
  int w2;
  int w3;
};

__device__ __forceinline__ void split4_resolve(const Split4Out& sp,
                                               int base_col, half*& dst,
                                               int& dst_stride,
                                               int& dst_col0) {
  if (base_col < sp.w0) {
    dst = sp.out0;
    dst_stride = sp.w0;
    dst_col0 = base_col;
  } else if (base_col < sp.w0 + sp.w1) {
    dst = sp.out1;
    dst_stride = sp.w1;
    dst_col0 = base_col - sp.w0;
  } else if (base_col < sp.w0 + sp.w1 + sp.w2) {
    dst = sp.out2;
    dst_stride = sp.w2;
    dst_col0 = base_col - (sp.w0 + sp.w1);
  } else {
    dst = sp.out3;
    dst_stride = sp.w3;
    dst_col0 = base_col - (sp.w0 + sp.w1 + sp.w2);
  }
}

// Fused M=1..8 QPN2 Projection + 4-way split epilogue (eliminates all 20
// split_4way_fp16 launches/rd on Full-Attention qkv_gate!). Strictly targets
// <= 64 regs (30-32 warps/SM via MinBlocks = 1024 / threads, lmem == 0).
template <int FixedK, int TileCols, int SplitK>
__global__ __launch_bounds__(TileCols* SplitK, 1024 / (TileCols * SplitK))
    void nvfp4_qpn2_proj_m8_split4_sm70_kernel(
        const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
        const half* __restrict__ input, Split4Out sp, int k_arg, int m,
        float global_scale) {
  static_assert(TileCols == 16 || TileCols == 32);
  constexpr int kQuadsPerTile = TileCols / 8;
  constexpr int kKUnroll = (FixedK == 5120 && TileCols == 16 && SplitK == 20) ? 4 : 2;
  __shared__ float partials[SplitK][8 * TileCols];

  const int k = (FixedK > 0) ? FixedK : k_arg;
  const int lane = threadIdx.x & 31;
  const int qp = (lane >> 2) & 3;
  const int warp = (threadIdx.x >> 5) * (32 / TileCols) + (qp / kQuadsPerTile);
  const int out_tile = static_cast<int>(blockIdx.x);
  const int tile = (out_tile * TileCols) >> 5;
  const int mapped_lane =
      (lane & 19) |
      (((qp % kQuadsPerTile) + (out_tile % (32 / TileCols)) * kQuadsPerTile)
       << 2);
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int safe_row = (local_row < m) ? local_row : 0;

  const int groups_k16 = k >> 4;
  const int per_warp = groups_k16 / SplitK;
  const int g_begin = warp * per_warp;

  const uint2* code_ptr = reinterpret_cast<const uint2*>(codes) +
                          static_cast<size_t>(tile) * groups_k16 * 32 +
                          static_cast<size_t>(g_begin) * 32 + mapped_lane;
  const uint8_t* scale_ptr =
      scales + static_cast<size_t>(tile) * groups_k16 * 32 +
      static_cast<size_t>(g_begin) * 32 + mapped_lane;
  const half* a_ptr =
      input + static_cast<size_t>(safe_row) * k + static_cast<size_t>(g_begin) * 16;

  MmaAcc8 acc0, acc1;
  acc0.zero();
  acc1.zero();
  qpn2_hmma_kloop_m8<TileCols, kKUnroll>(code_ptr, scale_ptr, a_ptr, per_warp,
                                         acc0, acc1);

  acc0.add(acc1);
  acc0.store_smem_tile<TileCols>(partials[warp], 0, lane);
  __syncthreads();

  half* dst = nullptr;
  int dst_stride = 0;
  int dst_col0 = 0;
  split4_resolve(sp, out_tile * TileCols, dst, dst_stride, dst_col0);
  if (dst == nullptr) return;

  const float gs_eff = global_scale * 128.0f;
  const int active_elems = m * TileCols;
  for (int e = static_cast<int>(threadIdx.x); e < active_elems;
       e += static_cast<int>(blockDim.x)) {
    const int row = (TileCols == 32) ? (e >> 5) : (e >> 4);
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < SplitK; ++w) sum += partials[w][e];
    dst[static_cast<size_t>(row) * dst_stride + dst_col0 +
        (e & (TileCols - 1))] = __float2half_rn(sum * gs_eff);
  }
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

// Fused GDN M=1..8 in_proj_qkvz (NVFP4 QPN2) + in_proj_ba (FP16) single-launch
// kernel:
// - Splits in_proj_ba across BaColsPerCta = 1 (16 warps/col), 2 (8 warps/col),
//   or 8 (2 warps/col) so BA CTAs fit inside the 160-CTA 2-wave envelope and
//   drain in ~2-3 us with zero scalar straggler or PTX CALLs (regs <= 64,
//   lmem == 0).
// - Direct 1-CTA/tile QPN2 (1-ahead + __ldg(scale), 0 global atomics) for qkvz.
template <int FixedK, int BaColsPerCta>
__global__ __launch_bounds__(512, 2) void nvfp4_qpn2_qkvz_ba_m8_sm70_kernel(
    const uint8_t* __restrict__ qkvz_codes,
    const uint8_t* __restrict__ qkvz_scales,
    const half* __restrict__ ba_weight, const half* __restrict__ input,
    half* __restrict__ out_qkvz, half* __restrict__ out_ba, int n_qkvz,
    int n_ba, int k_arg, int m, float qkvz_global_scale) {
  static_assert(BaColsPerCta == 1 || BaColsPerCta == 2 || BaColsPerCta == 8);
  constexpr int kSplitK = 16;
  constexpr int kWarpsPerCol = 16 / BaColsPerCta;
  __shared__ float partials[kSplitK][8 * 32];

  const int k = (FixedK > 0) ? FixedK : k_arg;
  const int cta_id = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_tiles = n_qkvz >> 5;

  if (cta_id < n_tiles) {
    // Direct 1-CTA/tile QPN2 M<=8 projection for in_proj_qkvz.
    const int out_tile = cta_id;
    const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int safe_row = (local_row < m) ? local_row : 0;
    const int groups_k16 = k >> 4;
    const int k_chunks = groups_k16 >> 4;
    const int g_begin = warp * k_chunks;
    const uint2* code_ptr = reinterpret_cast<const uint2*>(qkvz_codes) +
                            static_cast<size_t>(out_tile) * groups_k16 * 32 +
                            static_cast<size_t>(g_begin) * 32 + lane;
    const uint8_t* scale_ptr =
        qkvz_scales + static_cast<size_t>(out_tile) * groups_k16 * 32 +
        static_cast<size_t>(g_begin) * 32 + lane;
    const half* a_ptr = input + static_cast<size_t>(safe_row) * k +
                        static_cast<size_t>(g_begin) * 16;

    MmaAcc8 acc0, acc1;
    acc0.zero();
    acc1.zero();
    qpn2_hmma_kloop_m8<32, 2>(code_ptr, scale_ptr, a_ptr, k_chunks, acc0, acc1);

    acc0.add(acc1);
    acc0.store_smem_tile<32>(partials[warp], 0, lane);
    __syncthreads();

    const float gs_eff = qkvz_global_scale * 128.0f;
    const int active_elems = m * 32;
    if (tid < active_elems) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < kSplitK; ++w) sum += partials[w][tid];
      out_qkvz[static_cast<size_t>(tid >> 5) * n_qkvz + out_tile * 32 +
               (tid & 31)] = __float2half_rn(sum * gs_eff);
    }
    return;
  }

  // Fast BA path: BaColsPerCta columns per 512t CTA (kWarpsPerCol warps/col).
  const int ba_cta = cta_id - n_tiles;
  const int col_in_cta = warp / kWarpsPerCol;
  const int sub_warp = warp - col_in_cta * kWarpsPerCol;
  const int ba_col = ba_cta * BaColsPerCta + col_in_cta;
  if (ba_col < n_ba) {
    const int vec_k = k >> 3;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(
        ba_weight + static_cast<size_t>(ba_col) * k);
    const uint4* a_u4 = reinterpret_cast<const uint4*>(input);
    constexpr int kStrideKv = kWarpsPerCol * 32;
    for (int r = 0; r < m; ++r) {
      float acc = 0.0f;
      for (int kv = sub_warp * 32 + lane; kv < vec_k; kv += kStrideKv) {
        const uint4 wv = __ldg(w_u4 + kv);
        const float2 w0 =
            __half22float2(*reinterpret_cast<const half2*>(&wv.x));
        const float2 w1 =
            __half22float2(*reinterpret_cast<const half2*>(&wv.y));
        const float2 w2 =
            __half22float2(*reinterpret_cast<const half2*>(&wv.z));
        const float2 w3 =
            __half22float2(*reinterpret_cast<const half2*>(&wv.w));
        acc += dot8_u4_w_f32(__ldg(a_u4 + static_cast<size_t>(r) * vec_k + kv),
                             w0, w1, w2, w3);
      }
      acc = warp_reduce_sum(acc);
      if (lane == 0) partials[warp][r] = acc;
    }
  }
  __syncthreads();
  if (ba_col < n_ba && sub_warp == 0 && lane < m) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarpsPerCol; ++w) {
      tot += partials[col_in_cta * kWarpsPerCol + w][lane];
    }
    out_ba[static_cast<size_t>(lane) * n_ba + ba_col] = __float2half_rn(tot);
  }
}

// Per-device self-resetting grid completion counter for single-launch M=1 QPN2
// fused GEMV + vocab-remap argmax (100% CUDA-graph safe, lmem == 0).
__device__ uint32_t g_qpn2_m1_argmax_done[1];

// Fused M=1 QPN2 GEMV + Local Argmax + Vocab Remap (for MTP draft lm_head).
// Hits ~771 GB/s on V100 cold-L2 (SplitK=4, 128t, 8 CTAs/SM, 64 regs, lmem==0)
// and eliminates the separate local_argmax_remap_fp16 kernel launch entirely!
template <int FixedK>
__global__ __launch_bounds__(128, 8) void nvfp4_qpn2_m1_argmax_remap_sm70_kernel(
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    const half* __restrict__ input, const int32_t* __restrict__ vocab_map,
    uint2* __restrict__ blk_max, uint2* __restrict__ out_packed, int n_tiles,
    int k_arg, float global_scale) {
  constexpr int kSplitK = 4;
  __shared__ float partials[kSplitK][32];
  __shared__ bool s_is_last;

  const int k = (FixedK > 0) ? FixedK : k_arg;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int out_tile = static_cast<int>(blockIdx.x);
  const int groups = k >> 4;
  const int per_warp = groups / kSplitK;
  const int g_begin = warp * per_warp;

  const uint2* code_ptr = reinterpret_cast<const uint2*>(codes) +
                          static_cast<size_t>(out_tile) * groups * 32 +
                          static_cast<size_t>(g_begin) * 32 + lane;
  const uint8_t* scale_ptr =
      scales + static_cast<size_t>(out_tile) * groups * 32 +
      static_cast<size_t>(g_begin) * 32 + lane;
  const uint4* a_ptr =
      reinterpret_cast<const uint4*>(input + static_cast<size_t>(g_begin) * 16);

  auto step16 = [](uint2 q, uint8_t s, const uint4* ap, float& acc) {
    const half2 sc7 = fp8_e4m3_to_half2_pow7_dup(s);
    half2 w0, w1, w2, w3;
    const uint4 a01 = __ldg(ap);
    dequant_e2m1x8_qpn2<true>(q.x, sc7, w0, w1, w2, w3);
    half2 p = __hmul2(w0, *reinterpret_cast<const half2*>(&a01.x));
    p = __hfma2(w1, *reinterpret_cast<const half2*>(&a01.y), p);
    p = __hfma2(w2, *reinterpret_cast<const half2*>(&a01.z), p);
    p = __hfma2(w3, *reinterpret_cast<const half2*>(&a01.w), p);
    const uint4 a23 = __ldg(ap + 1);
    dequant_e2m1x8_qpn2<true>(q.y, sc7, w0, w1, w2, w3);
    p = __hfma2(w0, *reinterpret_cast<const half2*>(&a23.x), p);
    p = __hfma2(w1, *reinterpret_cast<const half2*>(&a23.y), p);
    p = __hfma2(w2, *reinterpret_cast<const half2*>(&a23.z), p);
    p = __hfma2(w3, *reinterpret_cast<const half2*>(&a23.w), p);
    const float2 pf = __half22float2(p);
    acc += pf.x + pf.y;
  };

  float acc = 0.0f;
  if (per_warp > 0) {
    uint2 cur_q = __ldcs(code_ptr);
    uint8_t cur_s = __ldg(scale_ptr);
    code_ptr += 32;
    scale_ptr += 32;
    const int loop_iters = per_warp - 1;
#pragma unroll 4
    for (int it = 0; it < loop_iters; ++it) {
      const uint2 next_q = __ldcs(code_ptr);
      const uint8_t next_s = __ldg(scale_ptr);
      code_ptr += 32;
      scale_ptr += 32;
      step16(cur_q, cur_s, a_ptr, acc);
      a_ptr += 2;
      cur_q = next_q;
      cur_s = next_s;
    }
    step16(cur_q, cur_s, a_ptr, acc);
  }

  partials[warp][lane] = acc;
  __syncthreads();
  if (warp == 0) {
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < kSplitK; ++w) s += partials[w][lane];
    float v = __half2float(__float2half_rn(s * (global_scale * 128.0f)));
    const int32_t col = out_tile * 32 + qpn2_col_from_lane(lane);
    int32_t gid = (vocab_map != nullptr) ? __ldg(vocab_map + col) : col;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, v, off);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, gid, off);
      if (ov > v || (ov == v && oi < gid)) {
        v = ov;
        gid = oi;
      }
    }
    if (lane == 0) {
      const uint32_t vb = __float_as_uint(v);
      const uint32_t gb = static_cast<uint32_t>(gid);
      asm volatile("st.global.cg.v2.u32 [%0], {%1, %2};"
                   :
                   : "l"(blk_max + out_tile), "r"(vb), "r"(gb)
                   : "memory");
    }
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    uint32_t prev;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(prev)
                 : "l"(&g_qpn2_m1_argmax_done[0])
                 : "memory");
    s_is_last = (prev == static_cast<uint32_t>(n_tiles - 1));
    if (s_is_last) {
      asm volatile("st.global.cg.u32 [%0], 0;"
                   :
                   : "l"(&g_qpn2_m1_argmax_done[0])
                   : "memory");
    }
  }
  __syncthreads();
  if (s_is_last) {
    __threadfence();
    float bv = -1e30f;
    int32_t bi = 0x7fffffff;
    for (int i = static_cast<int>(threadIdx.x); i < n_tiles; i += 128) {
      const uint2 p = __ldcg(blk_max + i);
      const float v = __uint_as_float(p.x);
      const int32_t id = static_cast<int32_t>(p.y);
      if (v > bv || (v == bv && id < bi)) {
        bv = v;
        bi = id;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    __shared__ float sw_v[kSplitK];
    __shared__ int32_t sw_i[kSplitK];
    if (lane == 0) {
      sw_v[warp] = bv;
      sw_i[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
      float fv = (lane < kSplitK) ? sw_v[lane] : -1e30f;
      int32_t fi = (lane < kSplitK) ? sw_i[lane] : 0x7fffffff;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, fv, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, fi, off);
        if (ov > fv || (ov == fv && oi < fi)) {
          fv = ov;
          fi = oi;
        }
      }
      if (lane == 0) {
        *out_packed =
            make_uint2(__float_as_uint(fv), static_cast<uint32_t>(fi));
      }
    }
  }
}

// Single-phase zero-spill K16-packed cooperative batch GEMM for M=9..40.
// Supports RowTiles=2/3/4/5, TileCols=16 (wave-balanced N=3072/3584) or 32,
// and optional DirectPush epilogue (TileCols=32, Split=8).
// K-outer / row-tile-inner HMMA interleaving reuses 4 B regs across K0..7 and
// K8..15 and eliminates Volta 8-cycle HMMA RAW accumulator stalls (lmem == 0).
template <int Split, int RowTiles, int TileCols, int MinBlocks,
          bool DirectPush = false, int PushWorld = 4, bool Split4 = false>
__global__ __launch_bounds__(Split* TileCols, MinBlocks)
    void nvfp4_qpn2_coop_batch_sm70_kernel(const uint8_t* __restrict__ codes,
                                           const uint8_t* __restrict__ scales,
                                           const half* __restrict__ input_k16,
                                           half* __restrict__ output, int n,
                                           int k, int m, float global_scale,
                                           DirectPushMailbox mb,
                                           Split4Out sp = {}) {
  static_assert(RowTiles >= 2 && RowTiles <= 5);
  static_assert(TileCols == 16 || TileCols == 32);
  static_assert(!DirectPush || (TileCols == 32 && Split == 8));
  static_assert(!(DirectPush && Split4));
  constexpr int kQuadsPerTile = TileCols / 8;
  __shared__ float partial[Split][8 * TileCols];

  const int lane = threadIdx.x & 31;
  const int qp = (lane >> 2) & 3;
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int warp = (threadIdx.x >> 5) * (32 / TileCols) + (qp / kQuadsPerTile);
  const int row_base = static_cast<int>(blockIdx.x) * RowTiles * 8;
  const int out_tile = static_cast<int>(blockIdx.y);
  const int tile = (out_tile * TileCols) >> 5;
  const int mapped_lane =
      (lane & 19) |
      (((qp % kQuadsPerTile) + (out_tile % (32 / TileCols)) * kQuadsPerTile)
       << 2);

  const int groups = k >> 4;
  const int per_warp = groups / Split;
  const int g_begin = warp * per_warp;
  const int g_end = g_begin + per_warp;

  const uint2* code_ptr = reinterpret_cast<const uint2*>(codes) +
                          static_cast<size_t>(tile) * groups * 32 +
                          static_cast<size_t>(g_begin) * 32 + mapped_lane;
  const uint8_t* scale_ptr =
      scales + static_cast<size_t>(tile) * groups * 32 +
      static_cast<size_t>(g_begin) * 32 + mapped_lane;

  const int r0 = row_base + local_row;
  const int r1 = row_base + 8 + local_row;
  const int r2 = row_base + 16 + local_row;
  const int r3 = row_base + 24 + local_row;
  const int r4 = row_base + 32 + local_row;
  const int off0 = ((r0 < m) ? r0 : 0) * 16;
  const int off1 = ((r1 < m) ? r1 : 0) * 16;
  const int off2 = ((r2 < m) ? r2 : 0) * 16;
  const int off3 = ((r3 < m) ? r3 : 0) * 16;
  const int off4 = ((r4 < m) ? r4 : 0) * 16;

  MmaAcc8 acc0, acc1, acc2, acc3, acc4;
  acc0.zero();
  acc1.zero();
  if constexpr (RowTiles >= 3) acc2.zero();
  if constexpr (RowTiles >= 4) acc3.zero();
  if constexpr (RowTiles >= 5) acc4.zero();

  auto run_half_k = [&](uint32_t qword, half2 sc7, const half* a_half) {
    half2 w0, w1, w2, w3;
    dequant_e2m1x8_qpn2<true>(qword, sc7, w0, w1, w2, w3);
    const uint32_t b0 = pack_h2_u32(w0), b1 = pack_h2_u32(w1);
    const uint32_t b2 = pack_h2_u32(w2), b3 = pack_h2_u32(w3);

    if constexpr (RowTiles == 2) {
      const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(a_half + off0));
      const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(a_half + off1));
      acc0.mma(a0.x, a0.y, b0, b1);
      acc1.mma(a1.x, a1.y, b0, b1);
      acc0.mma(a0.z, a0.w, b2, b3);
      acc1.mma(a1.z, a1.w, b2, b3);
    } else if constexpr (RowTiles == 3) {
      const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(a_half + off0));
      const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(a_half + off1));
      const uint4 a2 = __ldg(reinterpret_cast<const uint4*>(a_half + off2));
      acc0.mma(a0.x, a0.y, b0, b1);
      acc1.mma(a1.x, a1.y, b0, b1);
      acc2.mma(a2.x, a2.y, b0, b1);
      acc0.mma(a0.z, a0.w, b2, b3);
      acc1.mma(a1.z, a1.w, b2, b3);
      acc2.mma(a2.z, a2.w, b2, b3);
    } else if constexpr (RowTiles == 4) {
      {
        const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(a_half + off0));
        const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(a_half + off1));
        acc0.mma(a0.x, a0.y, b0, b1);
        acc1.mma(a1.x, a1.y, b0, b1);
        acc0.mma(a0.z, a0.w, b2, b3);
        acc1.mma(a1.z, a1.w, b2, b3);
      }
      {
        const uint4 a2 = __ldg(reinterpret_cast<const uint4*>(a_half + off2));
        const uint4 a3 = __ldg(reinterpret_cast<const uint4*>(a_half + off3));
        acc2.mma(a2.x, a2.y, b0, b1);
        acc3.mma(a3.x, a3.y, b0, b1);
        acc2.mma(a2.z, a2.w, b2, b3);
        acc3.mma(a3.z, a3.w, b2, b3);
      }
    } else {
      // RowTiles == 5: interleaved triple (0,1,2) + pair (3,4) -> zero RAW
      // stalls while keeping live A regs <= 12 (regs <= 104, lmem == 0).
      {
        const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(a_half + off0));
        const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(a_half + off1));
        const uint4 a2 = __ldg(reinterpret_cast<const uint4*>(a_half + off2));
        acc0.mma(a0.x, a0.y, b0, b1);
        acc1.mma(a1.x, a1.y, b0, b1);
        acc2.mma(a2.x, a2.y, b0, b1);
        acc0.mma(a0.z, a0.w, b2, b3);
        acc1.mma(a1.z, a1.w, b2, b3);
        acc2.mma(a2.z, a2.w, b2, b3);
      }
      {
        const uint4 a3 = __ldg(reinterpret_cast<const uint4*>(a_half + off3));
        const uint4 a4 = __ldg(reinterpret_cast<const uint4*>(a_half + off4));
        acc3.mma(a3.x, a3.y, b0, b1);
        acc4.mma(a4.x, a4.y, b0, b1);
        acc3.mma(a3.z, a3.w, b2, b3);
        acc4.mma(a4.z, a4.w, b2, b3);
      }
    }
  };

  if (g_begin < g_end) {
    const size_t a_step = static_cast<size_t>(m) * 16u;
    const half* a_group = input_k16 + static_cast<size_t>(g_begin) * a_step;
    uint2 cur_q = __ldcs(code_ptr);
    uint8_t cur_s = __ldg(scale_ptr);
    code_ptr += 32;
    scale_ptr += 32;
    const int loop_iters = (g_end - g_begin) - 1;
#pragma unroll 1
    for (int it = 0; it < loop_iters; ++it) {
      const uint2 next_q = __ldcs(code_ptr);
      const uint8_t next_s = __ldg(scale_ptr);
      code_ptr += 32;
      scale_ptr += 32;
      const half2 sc7 = fp8_e4m3_to_half2_pow7_dup(cur_s);
      run_half_k(cur_q.x, sc7, a_group);
      run_half_k(cur_q.y, sc7, a_group + 8);
      a_group += a_step;
      cur_q = next_q;
      cur_s = next_s;
    }
    const half2 sc7 = fp8_e4m3_to_half2_pow7_dup(cur_s);
    run_half_k(cur_q.x, sc7, a_group);
    run_half_k(cur_q.y, sc7, a_group + 8);
  }

  const float gs_eff = global_scale * 128.0f;
  uint32_t dp_slot = 0u;
  if constexpr (DirectPush) {
    const uint32_t raw_gen = (lane == 0) ? dp_ld_cv_u32(mb.push_gen) : 0u;
    dp_slot = (__shfl_sync(0xffffffffu, raw_gen, 0) + 1u) & 1u;
  }

  half* sp_dst = nullptr;
  int sp_stride = 0;
  int sp_col0 = 0;
  if constexpr (Split4) {
    split4_resolve(sp, out_tile * TileCols, sp_dst, sp_stride, sp_col0);
    if (sp_dst == nullptr) return;
  }

  // Per-row-tile overlapping DirectPush epilogue: pushes tr=0..RowTiles-2 over
  // NVLink while reducing tr+1 through SMEM (hides ~80% of P2P store latency!).
  auto emit_tile = [&](const MmaAcc8& acc, int tr) {
    acc.store_smem_tile<TileCols>(partial[warp], 0, lane);
    __syncthreads();
    if constexpr (DirectPush) {
      const int e = static_cast<int>(threadIdx.x);  // 0..255 (8 rows x 32 cols)
      const int row = row_base + tr * 8 + (e >> 5);
      const int lane_col = e & 31;
      if (row < m) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < Split; ++w) sum += partial[w][e];
        const half out_h = __float2half_rn(sum * gs_eff);
        output[static_cast<size_t>(row) * n + out_tile * 32 + lane_col] = out_h;

        const uint16_t bits = dp_escape_u16(__half_as_ushort(out_h));
        const unsigned hi = __shfl_down_sync(0xffffffffu, bits, 1);
        const unsigned w0 = static_cast<unsigned>(bits) | (hi << 16);
        const unsigned w1 = __shfl_down_sync(0xffffffffu, w0, 2);
        const unsigned w2 = __shfl_down_sync(0xffffffffu, w0, 4);
        const unsigned w3 = __shfl_down_sync(0xffffffffu, w0, 6);
        if ((lane_col & 7) == 0) {
          const uint32_t slot = dp_slot;
          const size_t pack = static_cast<size_t>(row) * (n >> 3) +
                              static_cast<size_t>(out_tile) * 4u +
                              static_cast<size_t>(lane_col >> 3);
          const uint4 pack_v4 = make_uint4(w0, w1, w2, w3);
          uint4* const tx0 = (slot == 0u) ? mb.slot0[0] : mb.slot1[0];
          if constexpr (PushWorld == 4) {
            uint4* const tx1 = (slot == 0u) ? mb.slot0[1] : mb.slot1[1];
            uint4* const tx2 = (slot == 0u) ? mb.slot0[2] : mb.slot1[2];
            const int p0 = (out_tile + row) % 3;
            uint4* const d0 = (p0 == 0) ? tx0 : ((p0 == 1) ? tx1 : tx2);
            uint4* const d1 = (p0 == 0) ? tx1 : ((p0 == 1) ? tx2 : tx0);
            uint4* const d2 = (p0 == 0) ? tx2 : ((p0 == 1) ? tx0 : tx1);
            dp_st_vol_v4(d0 + pack, pack_v4);
            dp_st_vol_v4(d1 + pack, pack_v4);
            dp_st_vol_v4(d2 + pack, pack_v4);
          } else {
            dp_st_vol_v4(tx0 + pack, pack_v4);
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
          const half val = __float2half_rn(sum * gs_eff);
          if constexpr (Split4) {
            sp_dst[static_cast<size_t>(row) * sp_stride + sp_col0 +
                   (e % TileCols)] = val;
          } else {
            output[static_cast<size_t>(row) * n + out_tile * TileCols +
                   (e % TileCols)] = val;
          }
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
}

// Paired two-tile (64-col GEMM or 32+32 gated-SiLU) K16-packed batch kernel
// for RowTiles=2/3/4 (M=9..32). Emits optional k16_output twin when Gated=true.

template <int FixedM, int FixedK>
__global__ __launch_bounds__(128, 4)
    void nvfp4_qpn2_qp_split_gated_batch_sm70_kernel(
        const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
        const half* __restrict__ input_k16, half* __restrict__ output,
        half* __restrict__ k16_output, int hidden, int k_arg, int m_arg,
        float global_scale) {
  constexpr int kSplit = 4;
  constexpr int kRowTiles = 5;
  const int k = (FixedK > 0) ? FixedK : k_arg;
  const int m = (FixedM > 0) ? FixedM : m_arg;
  __shared__ float partial[2][kSplit][128];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int qp = (lane >> 2) & 3;
  const int proj = qp >> 1;     // 0 = gate (qp 0,1), 1 = up (qp 2,3)
  const int local_qp = qp & 1;  // 0 or 1
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int row_base =
      (FixedM > 0) ? 0 : (static_cast<int>(blockIdx.x) * kRowTiles * 8);
  const int out_tile = static_cast<int>(blockIdx.y);  // 0 .. hidden/16 - 1
  const int tile = (out_tile >> 1) + proj * (hidden >> 5);
  const int mapped_lane =
      (lane & 19) | ((local_qp + (out_tile & 1) * 2) << 2);
  const int groups = k >> 4;
  const int per_warp = groups / kSplit;
  const int g_begin = warp * per_warp;
  const int g_end = g_begin + per_warp;

  const uint2* code_ptr = reinterpret_cast<const uint2*>(codes) +
                          static_cast<size_t>(tile) * groups * 32 +
                          static_cast<size_t>(g_begin) * 32 + mapped_lane;
  const uint8_t* scale_ptr =
      scales + static_cast<size_t>(tile) * groups * 32 +
      static_cast<size_t>(g_begin) * 32 + mapped_lane;

  const int r0 = row_base + local_row;
  const int r1 = row_base + 8 + local_row;
  const int r2 = row_base + 16 + local_row;
  const int r3 = row_base + 24 + local_row;
  const int r4 = row_base + 32 + local_row;
  const int off0 = ((FixedM == 40) ? local_row : ((r0 < m) ? r0 : 0)) * 16;
  const int off1 =
      ((FixedM == 40) ? (8 + local_row) : ((r1 < m) ? r1 : 0)) * 16;
  const int off2 =
      ((FixedM == 40) ? (16 + local_row) : ((r2 < m) ? r2 : 0)) * 16;
  const int off3 =
      ((FixedM == 40) ? (24 + local_row) : ((r3 < m) ? r3 : 0)) * 16;
  const int off4 =
      ((FixedM == 40) ? (32 + local_row) : ((r4 < m) ? r4 : 0)) * 16;

  MmaAcc8 acc0, acc1, acc2, acc3, acc4;
  acc0.zero();
  acc1.zero();
  acc2.zero();
  acc3.zero();
  acc4.zero();

  auto run_half_k = [&](uint32_t qword, half2 sc7, const half* a_half) {
    half2 w0, w1, w2, w3;
    dequant_e2m1x8_qpn2<true>(qword, sc7, w0, w1, w2, w3);
    const uint32_t b0 = pack_h2_u32(w0), b1 = pack_h2_u32(w1);
    const uint32_t b2 = pack_h2_u32(w2), b3 = pack_h2_u32(w3);
    {
      const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(a_half + off0));
      const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(a_half + off1));
      const uint4 a2 = __ldg(reinterpret_cast<const uint4*>(a_half + off2));
      acc0.mma(a0.x, a0.y, b0, b1);
      acc1.mma(a1.x, a1.y, b0, b1);
      acc2.mma(a2.x, a2.y, b0, b1);
      acc0.mma(a0.z, a0.w, b2, b3);
      acc1.mma(a1.z, a1.w, b2, b3);
      acc2.mma(a2.z, a2.w, b2, b3);
    }
    {
      const uint4 a3 = __ldg(reinterpret_cast<const uint4*>(a_half + off3));
      const uint4 a4 = __ldg(reinterpret_cast<const uint4*>(a_half + off4));
      acc3.mma(a3.x, a3.y, b0, b1);
      acc4.mma(a4.x, a4.y, b0, b1);
      acc3.mma(a3.z, a3.w, b2, b3);
      acc4.mma(a4.z, a4.w, b2, b3);
    }
  };

  if (g_begin < g_end) {
    const size_t a_step = static_cast<size_t>(m) * 16u;
    const half* a_group = input_k16 + static_cast<size_t>(g_begin) * a_step;
    uint2 cur_q = __ldcs(code_ptr);
    uint8_t cur_s = __ldg(scale_ptr);
    code_ptr += 32;
    scale_ptr += 32;
    const int loop_iters = (g_end - g_begin) - 1;
#pragma unroll 1
    for (int it = 0; it < loop_iters; ++it) {
      const uint2 next_q = __ldcs(code_ptr);
      const uint8_t next_s = __ldg(scale_ptr);
      code_ptr += 32;
      scale_ptr += 32;
      const half2 sc7 = fp8_e4m3_to_half2_pow7_dup(cur_s);
      run_half_k(cur_q.x, sc7, a_group);
      run_half_k(cur_q.y, sc7, a_group + 8);
      a_group += a_step;
      cur_q = next_q;
      cur_s = next_s;
    }
    const half2 sc7 = fp8_e4m3_to_half2_pow7_dup(cur_s);
    run_half_k(cur_q.x, sc7, a_group);
    run_half_k(cur_q.y, sc7, a_group + 8);
  }

  const float gs_eff = global_scale * 128.0f;

  auto emit_tile = [&](const MmaAcc8& acc, int tr) {
    // Store local_qp (0..1) x 8 cols -> 16 cols/row into partial[proj][warp].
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

    const int e = static_cast<int>(threadIdx.x);  // 0..127 = 8 rows x 16 cols
    const int row = row_base + tr * 8 + (e >> 4);
    if (FixedM == 40 || row < m) {
      const float sg = (partial[0][0][e] + partial[0][1][e]) +
                       (partial[0][2][e] + partial[0][3][e]);
      const float su = (partial[1][0][e] + partial[1][1][e]) +
                       (partial[1][2][e] + partial[1][3][e]);
      const half res =
          __float2half_rn(silu_f32(sg * gs_eff) * (su * gs_eff));
      const int col = out_tile * 16 + (e & 15);
      output[static_cast<size_t>(row) * hidden + col] = res;
      if (k16_output != nullptr) {
        k16_output[k16_half_index(row, col, m)] = res;
      }
    }
    if (tr + 1 < kRowTiles) __syncthreads();
  };

  emit_tile(acc0, 0);
  emit_tile(acc1, 1);
  emit_tile(acc2, 2);
  emit_tile(acc3, 3);
  emit_tile(acc4, 4);
}


}  // namespace

namespace onecat::sm70::nvfp4_detail {

OnecatStatus launch_nvfp4_qp_split_gated(const uint8_t* codes,
                                         const uint8_t* scales,
                                         const half* packed_in, half* output,
                                         half* out_k16, int m, int n_out, int k,
                                         float global_scale,
                                         cudaStream_t stream) {
  const dim3 grid16(1, n_out >> 4);
  if (m == 40 && k == 5120) {
    nvfp4_qpn2_qp_split_gated_batch_sm70_kernel<40, 5120>
        <<<grid16, 128, 0, stream>>>(codes, scales, packed_in, output, out_k16,
                                     n_out, k, m, global_scale);
  } else {
    nvfp4_qpn2_qp_split_gated_batch_sm70_kernel<0, 0>
        <<<grid16, 128, 0, stream>>>(codes, scales, packed_in, output, out_k16,
                                     n_out, k, m, global_scale);
  }
  return check_kernel_launch("nvfp4_qpn2_qp_split_gated_batch_sm70_kernel");
}

OnecatStatus launch_nvfp4_coop_batch_dp(const uint8_t* codes,
                                        const uint8_t* scales,
                                        const half* packed_in, half* output,
                                        int m, int n_out, int k,
                                        float global_scale,
                                        DirectPushMailbox mb, int push_world,
                                        cudaStream_t stream) {
  const int n_tiles = n_out >> 5;
  const dim3 grid32(1, n_tiles);
  auto launch_dp_batch = [&]<int RT>() {
    if (push_world == 4) {
      nvfp4_qpn2_coop_batch_sm70_kernel<8, RT, 32, 2, true, 4>
          <<<grid32, 256, 0, stream>>>(codes, scales, packed_in, output, n_out,
                                       k, m, global_scale, mb);
    } else {
      nvfp4_qpn2_coop_batch_sm70_kernel<8, RT, 32, 2, true, 2>
          <<<grid32, 256, 0, stream>>>(codes, scales, packed_in, output, n_out,
                                       k, m, global_scale, mb);
    }
  };
  if (m <= 16) {
    launch_dp_batch.template operator()<2>();
  } else if (m <= 24) {
    launch_dp_batch.template operator()<3>();
  } else if (m <= 32) {
    launch_dp_batch.template operator()<4>();
  } else {
    launch_dp_batch.template operator()<5>();
  }
  return check_kernel_launch("nvfp4_qpn2_coop_batch_sm70_kernel(dp)");
}

OnecatStatus launch_nvfp4_coop_batch_std(const uint8_t* codes,
                                         const uint8_t* scales,
                                         const half* packed_in, half* output,
                                         int m, int n_out, int k,
                                         float global_scale,
                                         cudaStream_t stream) {
  const int n_tiles = n_out >> 5;
  constexpr int kSmCount = 80;
  DirectPushMailbox empty_mb{};
  if (m > 32) {
    if ((n_out == 3072 || n_out == 3584) && k == 5120) {
      const dim3 grid16(1, n_out >> 4);
      nvfp4_qpn2_coop_batch_sm70_kernel<8, 5, 16, 4, false, 4>
          <<<grid16, 128, 0, stream>>>(codes, scales, packed_in, output, n_out,
                                       k, m, global_scale, empty_mb);
    } else if (n_tiles < kSmCount) {
      const dim3 grid16(1, n_out >> 4);
      nvfp4_qpn2_coop_batch_sm70_kernel<8, 5, 16, 3, false, 4>
          <<<grid16, 128, 0, stream>>>(codes, scales, packed_in, output, n_out,
                                       k, m, global_scale, empty_mb);
    } else {
      const dim3 grid32(1, n_tiles);
      nvfp4_qpn2_coop_batch_sm70_kernel<8, 5, 32, 2, false, 4>
          <<<grid32, 256, 0, stream>>>(codes, scales, packed_in, output, n_out,
                                       k, m, global_scale, empty_mb);
    }
    return check_kernel_launch("nvfp4_qpn2_coop_batch_sm70_kernel(rt5)");
  }
  // Narrow N (pairs < 60, e.g., N=3584 -> 56 pairs): coop 32-col or 16-col.
  if (n_tiles >= kSmCount) {
    const dim3 grid32(1, n_tiles);
    if (m <= 16) {
      nvfp4_qpn2_coop_batch_sm70_kernel<8, 2, 32, 2, false, 4>
          <<<grid32, 256, 0, stream>>>(codes, scales, packed_in, output, n_out,
                                       k, m, global_scale, empty_mb);
    } else if (m <= 24) {
      nvfp4_qpn2_coop_batch_sm70_kernel<8, 3, 32, 2, false, 4>
          <<<grid32, 256, 0, stream>>>(codes, scales, packed_in, output, n_out,
                                       k, m, global_scale, empty_mb);
    } else {
      nvfp4_qpn2_coop_batch_sm70_kernel<8, 4, 32, 2, false, 4>
          <<<grid32, 256, 0, stream>>>(codes, scales, packed_in, output, n_out,
                                       k, m, global_scale, empty_mb);
    }
  } else {
    const dim3 grid16(1, n_out >> 4);
    if (m <= 16) {
      nvfp4_qpn2_coop_batch_sm70_kernel<8, 2, 16, 4, false, 4>
          <<<grid16, 128, 0, stream>>>(codes, scales, packed_in, output, n_out,
                                       k, m, global_scale, empty_mb);
    } else if (m <= 24) {
      nvfp4_qpn2_coop_batch_sm70_kernel<8, 3, 16, 4, false, 4>
          <<<grid16, 128, 0, stream>>>(codes, scales, packed_in, output, n_out,
                                       k, m, global_scale, empty_mb);
    } else {
      nvfp4_qpn2_coop_batch_sm70_kernel<8, 4, 16, 4, false, 4>
          <<<grid16, 128, 0, stream>>>(codes, scales, packed_in, output, n_out,
                                       k, m, global_scale, empty_mb);
    }
  }
  return check_kernel_launch("nvfp4_qpn2_coop_batch_sm70_kernel");
}

}  // namespace onecat::sm70::nvfp4_detail

extern "C" OnecatStatus onecat_nvfp4_gemm_direct_push(
    OnecatSession sess, const OnecatNvfp4DirectPushDesc* desc,
    OnecatStream stream) {
  if (sess == nullptr || desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_nvfp4_gemm_direct_push: null sess or desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const void* a_fp16 = desc->a_fp16;
  const void* a_k16 = desc->a_k16;
  const void* w_codes = desc->w_codes;
  const void* w_scales = desc->w_scales;
  const float global_scale = desc->global_scale;
  void* out_fp16 = desc->out_fp16;
  void* workspace = desc->workspace;
  const size_t workspace_bytes = desc->workspace_bytes;
  const int32_t m = desc->m;
  const int32_t n = desc->n;
  const int32_t k = desc->k;
  void* slot0_peer0 = desc->slot0_peer0;
  void* slot0_peer1 = desc->slot0_peer1;
  void* slot0_peer2 = desc->slot0_peer2;
  void* slot1_peer0 = desc->slot1_peer0;
  void* slot1_peer1 = desc->slot1_peer1;
  void* slot1_peer2 = desc->slot1_peer2;
  const uint32_t* push_gen = desc->push_gen;
  const int32_t push_world_size = desc->push_world_size;
  if (w_codes == nullptr || w_scales == nullptr || out_fp16 == nullptr ||
      (a_fp16 == nullptr && a_k16 == nullptr) || push_gen == nullptr ||
      slot0_peer0 == nullptr || slot1_peer0 == nullptr || m < 0 || n < 0 ||
      k <= 0 || (k % 128) != 0 || (n % 32) != 0 ||
      (push_world_size != 2 && push_world_size != 4)) {
    onecat::detail::set_last_error(
        "onecat_nvfp4_gemm_direct_push: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (push_world_size == 4 &&
      (slot0_peer1 == nullptr || slot0_peer2 == nullptr ||
       slot1_peer1 == nullptr || slot1_peer2 == nullptr)) {
    onecat::detail::set_last_error(
        "onecat_nvfp4_gemm_direct_push: missing TP4 peer mailbox pointers");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (m == 0 || n == 0) {
    return ONECAT_OK;
  }
  if (m > 512) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_nvfp4_gemm_direct_push");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  DirectPushMailbox mb{};
  mb.slot0[0] = static_cast<uint4*>(slot0_peer0);
  mb.slot0[1] = static_cast<uint4*>(slot0_peer1);
  mb.slot0[2] = static_cast<uint4*>(slot0_peer2);
  mb.slot1[0] = static_cast<uint4*>(slot1_peer0);
  mb.slot1[1] = static_cast<uint4*>(slot1_peer1);
  mb.slot1[2] = static_cast<uint4*>(slot1_peer2);
  mb.push_gen = push_gen;
  return launch_nvfp4_qpn2_sota(
      static_cast<const uint8_t*>(w_codes),
      static_cast<const uint8_t*>(w_scales), static_cast<const half*>(a_fp16),
      static_cast<const half*>(a_k16), global_scale,
      static_cast<half*>(out_fp16), nullptr, workspace, workspace_bytes, m, n,
      k, false, true, mb, push_world_size, cu_stream);
}

extern "C" OnecatStatus onecat_nvfp4_gemm_qkvz_ba_m8(
    OnecatSession sess, const OnecatNvfp4QkvzBaDesc* desc,
    OnecatStream stream) {
  if (sess == nullptr || desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_nvfp4_gemm_qkvz_ba_m8: null sess or desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const void* a_fp16 = desc->a_fp16;
  const void* qkvz_codes = desc->qkvz_codes;
  const void* qkvz_scales = desc->qkvz_scales;
  const float qkvz_global_scale = desc->qkvz_global_scale;
  const void* ba_fp16_weight = desc->ba_fp16_weight;
  void* out_qkvz = desc->out_qkvz;
  void* out_ba = desc->out_ba;
  const int32_t m = desc->m;
  const int32_t n_qkvz = desc->n_qkvz;
  const int32_t n_ba = desc->n_ba;
  const int32_t k = desc->k;
  if (a_fp16 == nullptr || qkvz_codes == nullptr || qkvz_scales == nullptr ||
      ba_fp16_weight == nullptr || out_qkvz == nullptr || out_ba == nullptr ||
      m < 0 || n_qkvz < 0 || n_ba < 0 || k <= 0) {
    onecat::detail::set_last_error(
        "onecat_nvfp4_gemm_qkvz_ba_m8: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (m == 0 || (n_qkvz == 0 && n_ba == 0)) {
    return ONECAT_OK;
  }
  const int32_t n_tiles = n_qkvz >> 5;
  if (m > 8 || n_qkvz <= 0 || n_ba <= 0 || (n_qkvz % 32) != 0 ||
      (k % 256) != 0 || n_tiles < 80 ||
      ((reinterpret_cast<uintptr_t>(a_fp16) & 15u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(ba_fp16_weight) & 15u) != 0u)) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_nvfp4_gemm_qkvz_ba_m8");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  auto launch_qkvz_ba = [&]<int BaColsPerCta>() {
    const int32_t ba_ctas = (n_ba + BaColsPerCta - 1) / BaColsPerCta;
    const dim3 grid(static_cast<unsigned>(n_tiles + ba_ctas), 1u);
    if (k == 5120) {
      nvfp4_qpn2_qkvz_ba_m8_sm70_kernel<5120, BaColsPerCta>
          <<<grid, 512, 0, cu_stream>>>(
              static_cast<const uint8_t*>(qkvz_codes),
              static_cast<const uint8_t*>(qkvz_scales),
              static_cast<const half*>(ba_fp16_weight),
              static_cast<const half*>(a_fp16), static_cast<half*>(out_qkvz),
              static_cast<half*>(out_ba), n_qkvz, n_ba, k, m,
              qkvz_global_scale);
    } else {
      nvfp4_qpn2_qkvz_ba_m8_sm70_kernel<0, BaColsPerCta>
          <<<grid, 512, 0, cu_stream>>>(
              static_cast<const uint8_t*>(qkvz_codes),
              static_cast<const uint8_t*>(qkvz_scales),
              static_cast<const half*>(ba_fp16_weight),
              static_cast<const half*>(a_fp16), static_cast<half*>(out_qkvz),
              static_cast<half*>(out_ba), n_qkvz, n_ba, k, m,
              qkvz_global_scale);
    }
  };
  if (n_ba <= 32 && (n_tiles + n_ba) <= 160) {
    launch_qkvz_ba.template operator()<1>();
  } else if ((n_tiles + ((n_ba + 1) >> 1)) <= 160) {
    launch_qkvz_ba.template operator()<2>();
  } else {
    launch_qkvz_ba.template operator()<8>();
  }
  return check_kernel_launch("nvfp4_qpn2_qkvz_ba_m8_sm70_kernel");
}

extern "C" OnecatStatus onecat_nvfp4_gemm_qpn2_split4(
    OnecatSession sess, const OnecatNvfp4Qpn2Split4Desc* desc,
    OnecatStream stream) {
  if (sess == nullptr || desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_nvfp4_gemm_qpn2_split4: null sess or desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const void* a_fp16 = desc->a_fp16;
  const void* a_k16 = desc->a_k16;
  const void* w_codes = desc->w_codes;
  const void* w_scales = desc->w_scales;
  const float global_scale = desc->global_scale;
  void* out0 = desc->out0;
  void* out1 = desc->out1;
  void* out2 = desc->out2;
  void* out3 = desc->out3;
  const int32_t w0 = desc->w0;
  const int32_t w1 = desc->w1;
  const int32_t w2 = desc->w2;
  const int32_t w3 = desc->w3;
  void* workspace = desc->workspace;
  const size_t workspace_bytes = desc->workspace_bytes;
  const int32_t m = desc->m;
  const int32_t k = desc->k;
  if (w_codes == nullptr || w_scales == nullptr ||
      (a_fp16 == nullptr && a_k16 == nullptr) || m < 0 || k <= 0 ||
      (k % 128) != 0 || w0 < 0 || w1 < 0 || w2 < 0 || w3 < 0 ||
      (w0 > 0 && out0 == nullptr) || (w1 > 0 && out1 == nullptr) ||
      (w2 > 0 && out2 == nullptr) || (w3 > 0 && out3 == nullptr)) {
    onecat::detail::set_last_error(
        "onecat_nvfp4_gemm_qpn2_split4: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t n = w0 + w1 + w2 + w3;
  if (m == 0 || n == 0) {
    return ONECAT_OK;
  }
  if (m > 512 || (n % 32) != 0 || (w0 % 16) != 0 || (w1 % 16) != 0 ||
      (w2 % 16) != 0 || (w3 % 16) != 0) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const bool all_w_mod32 =
      ((w0 % 32) == 0 && (w1 % 32) == 0 && (w2 % 32) == 0 && (w3 % 32) == 0);
  const int32_t n_tiles = n >> 5;
  const int32_t groups_k16 = k >> 4;
  constexpr int32_t kSmCount = 80;

  onecat::detail::ScopedDevice dev_guard(
      onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_nvfp4_gemm_qpn2_split4");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const auto* codes = static_cast<const uint8_t*>(w_codes);
  const auto* scales = static_cast<const uint8_t*>(w_scales);
  const auto* a_ptr = static_cast<const half*>(a_fp16);
  if (m > 40) {
    if (!all_w_mod32 || a_ptr == nullptr ||
        ((reinterpret_cast<uintptr_t>(a_ptr) & 15u) != 0u)) {
      return ONECAT_ERR_UNSUPPORTED;
    }
    onecat::sm70::dense_detail::MultiWeightPod mw{};
    mw.codes[0] = codes;
    mw.scales[0] = scales;
    mw.global_scales[0] = global_scale;
    mw.w_n[0] = n;
    mw.w_end[0] = n;
    mw.num_weights = 1;
    mw.total_n = n;
    onecat::sm70::dense_detail::MultiOutPod mo{};
    int32_t cnt = 0;
    int32_t acc_n = 0;
    auto push_out = [&](void* op, int32_t wn) {
      if (wn > 0) {
        mo.outs[cnt] = static_cast<half*>(op);
        mo.out_n[cnt] = wn;
        acc_n += wn;
        mo.out_end[cnt] = acc_n;
        ++cnt;
      }
    };
    push_out(out0, w0);
    push_out(out1, w1);
    push_out(out2, w2);
    push_out(out3, w3);
    mo.num_outs = cnt;
    DirectPushMailbox empty_mb{};
    return onecat::sm70::dense_detail::launch_nvfp4_tiled_hmma(
        a_ptr, mw, mo, nullptr, desc->workspace, desc->workspace_bytes,
        empty_mb, 0, false, m, n, k, cu_stream);
  }
  Split4Out sp{static_cast<half*>(out0), static_cast<half*>(out1),
               static_cast<half*>(out2), static_cast<half*>(out3),
               w0, w1, w2, w3};

  if (m <= 8) {
    if (a_ptr == nullptr) {
      return ONECAT_ERR_UNSUPPORTED;
    }
    const dim3 grid32(static_cast<unsigned>(n_tiles), 1u);
    const dim3 grid16(static_cast<unsigned>(n >> 4), 1u);
    if (k == 5120) {
      if ((n == 3072 || n == 3584) || (!all_w_mod32 && n <= 3840)) {
        // 320t x 3 CTAs/SM = 30 warps/SM (224 CTAs <= 240 = 1 wave, r <= 64).
        nvfp4_qpn2_proj_m8_split4_sm70_kernel<5120, 16, 20>
            <<<grid16, 320, 0, cu_stream>>>(codes, scales, a_ptr, sp, k, m,
                                            global_scale);
      } else if (n_tiles < kSmCount || !all_w_mod32) {
        nvfp4_qpn2_proj_m8_split4_sm70_kernel<5120, 16, 16>
            <<<grid16, 256, 0, cu_stream>>>(codes, scales, a_ptr, sp, k, m,
                                            global_scale);
      } else if (n_tiles <= 2 * kSmCount) {
        nvfp4_qpn2_proj_m8_split4_sm70_kernel<5120, 32, 16>
            <<<grid32, 512, 0, cu_stream>>>(codes, scales, a_ptr, sp, k, m,
                                            global_scale);
      } else {
        nvfp4_qpn2_proj_m8_split4_sm70_kernel<5120, 32, 8>
            <<<grid32, 256, 0, cu_stream>>>(codes, scales, a_ptr, sp, k, m,
                                            global_scale);
      }
      return check_kernel_launch("nvfp4_qpn2_proj_m8_split4_sm70_kernel");
    }
    if ((groups_k16 % 16) == 0 && (n_tiles < 120 || !all_w_mod32) &&
        groups_k16 >= 32) {
      nvfp4_qpn2_proj_m8_split4_sm70_kernel<0, 16, 16>
          <<<grid16, 256, 0, cu_stream>>>(codes, scales, a_ptr, sp, k, m,
                                          global_scale);
      return check_kernel_launch("nvfp4_qpn2_proj_m8_split4_sm70_kernel");
    }
    if ((groups_k16 % 16) == 0 && n_tiles <= 160 && groups_k16 >= 128 &&
        all_w_mod32) {
      nvfp4_qpn2_proj_m8_split4_sm70_kernel<0, 32, 16>
          <<<grid32, 512, 0, cu_stream>>>(codes, scales, a_ptr, sp, k, m,
                                          global_scale);
      return check_kernel_launch("nvfp4_qpn2_proj_m8_split4_sm70_kernel");
    }
    if ((groups_k16 % 8) == 0 && all_w_mod32) {
      nvfp4_qpn2_proj_m8_split4_sm70_kernel<0, 32, 8>
          <<<grid32, 256, 0, cu_stream>>>(codes, scales, a_ptr, sp, k, m,
                                          global_scale);
      return check_kernel_launch("nvfp4_qpn2_proj_m8_split4_sm70_kernel");
    }
    return ONECAT_ERR_UNSUPPORTED;
  }

  // M = 9..40: K16-packed cooperative batch with fused Split4 epilogue.
  const half* packed_in = static_cast<const half*>(a_k16);
  if (packed_in == nullptr) {
    const size_t pack_bytes =
        static_cast<size_t>(m) * static_cast<size_t>(k) * sizeof(half);
    if (a_ptr == nullptr || workspace == nullptr ||
        workspace_bytes < pack_bytes) {
      return ONECAT_ERR_UNSUPPORTED;
    }
    auto* ws_k16 = static_cast<half*>(workspace);
    OnecatStatus pst = launch_pack_k16(a_ptr, ws_k16, m, k, cu_stream);
    if (pst != ONECAT_OK) {
      return pst;
    }
    packed_in = ws_k16;
  }

  DirectPushMailbox empty_mb{};
  if (m > 32) {
    if ((n == 3072 || n == 3584) && k == 5120) {
      const dim3 grid16(1u, static_cast<unsigned>(n >> 4));
      nvfp4_qpn2_coop_batch_sm70_kernel<8, 5, 16, 4, false, 4, true>
          <<<grid16, 128, 0, cu_stream>>>(codes, scales, packed_in, nullptr, n,
                                          k, m, global_scale, empty_mb, sp);
    } else if (n_tiles < kSmCount || !all_w_mod32) {
      const dim3 grid16(1u, static_cast<unsigned>(n >> 4));
      nvfp4_qpn2_coop_batch_sm70_kernel<8, 5, 16, 3, false, 4, true>
          <<<grid16, 128, 0, cu_stream>>>(codes, scales, packed_in, nullptr, n,
                                          k, m, global_scale, empty_mb, sp);
    } else {
      const dim3 grid32(1u, static_cast<unsigned>(n_tiles));
      nvfp4_qpn2_coop_batch_sm70_kernel<8, 5, 32, 2, false, 4, true>
          <<<grid32, 256, 0, cu_stream>>>(codes, scales, packed_in, nullptr, n,
                                          k, m, global_scale, empty_mb, sp);
    }
    return check_kernel_launch("nvfp4_qpn2_coop_batch_sm70_kernel(split4)");
  }

  if (n_tiles >= kSmCount && all_w_mod32) {
    const dim3 grid32(1u, static_cast<unsigned>(n_tiles));
    if (m <= 16) {
      nvfp4_qpn2_coop_batch_sm70_kernel<8, 2, 32, 2, false, 4, true>
          <<<grid32, 256, 0, cu_stream>>>(codes, scales, packed_in, nullptr, n,
                                          k, m, global_scale, empty_mb, sp);
    } else if (m <= 24) {
      nvfp4_qpn2_coop_batch_sm70_kernel<8, 3, 32, 2, false, 4, true>
          <<<grid32, 256, 0, cu_stream>>>(codes, scales, packed_in, nullptr, n,
                                          k, m, global_scale, empty_mb, sp);
    } else {
      nvfp4_qpn2_coop_batch_sm70_kernel<8, 4, 32, 2, false, 4, true>
          <<<grid32, 256, 0, cu_stream>>>(codes, scales, packed_in, nullptr, n,
                                          k, m, global_scale, empty_mb, sp);
    }
  } else {
    const dim3 grid16(1u, static_cast<unsigned>(n >> 4));
    if (m <= 16) {
      nvfp4_qpn2_coop_batch_sm70_kernel<8, 2, 16, 4, false, 4, true>
          <<<grid16, 128, 0, cu_stream>>>(codes, scales, packed_in, nullptr, n,
                                          k, m, global_scale, empty_mb, sp);
    } else if (m <= 24) {
      nvfp4_qpn2_coop_batch_sm70_kernel<8, 3, 16, 4, false, 4, true>
          <<<grid16, 128, 0, cu_stream>>>(codes, scales, packed_in, nullptr, n,
                                          k, m, global_scale, empty_mb, sp);
    } else {
      nvfp4_qpn2_coop_batch_sm70_kernel<8, 4, 16, 4, false, 4, true>
          <<<grid16, 128, 0, cu_stream>>>(codes, scales, packed_in, nullptr, n,
                                          k, m, global_scale, empty_mb, sp);
    }
  }
  return check_kernel_launch("nvfp4_qpn2_coop_batch_sm70_kernel(split4)");
}

extern "C" OnecatStatus onecat_nvfp4_gemm_qpn2_m1_argmax_remap(
    OnecatSession sess, const OnecatNvfp4ArgmaxRemapDesc* desc,
    OnecatStream stream) {
  if (sess == nullptr || desc == nullptr || desc->a_fp16 == nullptr ||
      desc->w_codes == nullptr || desc->w_scales == nullptr ||
      desc->out_packed == nullptr || desc->workspace == nullptr ||
      desc->n <= 0 || desc->k <= 0) {
    onecat::detail::set_last_error(
        "onecat_nvfp4_gemm_qpn2_m1_argmax_remap: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t n = desc->n;
  const int32_t k = desc->k;
  const int32_t n_tiles = n >> 5;
  if ((n % 32) != 0 || (k % 64) != 0 ||
      ((reinterpret_cast<uintptr_t>(desc->a_fp16) & 15u) != 0u) ||
      desc->workspace_bytes < static_cast<size_t>(n_tiles) * sizeof(uint2)) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_nvfp4_gemm_qpn2_m1_argmax_remap");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const dim3 grid(static_cast<unsigned>(n_tiles), 1u);
  if (k == 5120) {
    nvfp4_qpn2_m1_argmax_remap_sm70_kernel<5120><<<grid, 128, 0, cu_stream>>>(
        static_cast<const uint8_t*>(desc->w_codes),
        static_cast<const uint8_t*>(desc->w_scales),
        static_cast<const half*>(desc->a_fp16), desc->vocab_map,
        static_cast<uint2*>(desc->workspace),
        static_cast<uint2*>(desc->out_packed), n_tiles, k, desc->global_scale);
  } else {
    nvfp4_qpn2_m1_argmax_remap_sm70_kernel<0><<<grid, 128, 0, cu_stream>>>(
        static_cast<const uint8_t*>(desc->w_codes),
        static_cast<const uint8_t*>(desc->w_scales),
        static_cast<const half*>(desc->a_fp16), desc->vocab_map,
        static_cast<uint2*>(desc->workspace),
        static_cast<uint2*>(desc->out_packed), n_tiles, k, desc->global_scale);
  }
  return check_kernel_launch("nvfp4_qpn2_m1_argmax_remap_sm70_kernel");
}
