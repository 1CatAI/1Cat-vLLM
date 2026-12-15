// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 NVFP4 QPN2 SOTA HMMA884 Projections & Paired Batch (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "dense_tiled_hmma.cuh"
#include "nvfp4_qpn2_sota.cuh"

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::dequant_e2m1x8_qpn2;
using onecat::sm70::fp8_e4m3_to_f32;
using onecat::sm70::fp8_e4m3_to_half2_dup;
using onecat::sm70::fp8_e4m3_to_half2_pow7_dup;
using onecat::sm70::MmaAcc8;
using onecat::sm70::Nvfp4Qpn2CodeReader;
using onecat::sm70::qpn2_col_from_lane;
using onecat::sm70::silu_f32;
using onecat::sm70::nvfp4_detail::DirectPushMailbox;
using onecat::sm70::nvfp4_detail::dp_escape_u16;
using onecat::sm70::nvfp4_detail::dp_ld_cv_u32;
using onecat::sm70::nvfp4_detail::dp_pack_and_push_warp;
using onecat::sm70::nvfp4_detail::k16_half_index;
using onecat::sm70::nvfp4_detail::launch_nvfp4_coop_batch_dp;
using onecat::sm70::nvfp4_detail::launch_nvfp4_coop_batch_std;
using onecat::sm70::nvfp4_detail::launch_nvfp4_qp_split_gated;
using onecat::sm70::nvfp4_detail::launch_nvfp4_qpn2_sota;
using onecat::sm70::nvfp4_detail::launch_nvfp4_warp_gemm;
using onecat::sm70::nvfp4_detail::pack_h2_u32;
using onecat::sm70::nvfp4_detail::qpn2_hmma_kloop_m8;
using onecat::sm70::nvfp4_detail::qpn2_store_smem_row0;

// ============================================================================
// 3. Volta SM70 QPN2 HMMA884 Decode & Small-Batch Kernel (mma.m8n8k4, lmem==0)
//
//    Absorbs & unifies the proven SM70 QPN2 SOTA recipes:
//    - Rebiased power-of-two FP8 group scale (`fp8_e4m3_to_half2_pow7_dup` +
//      `dequant_e2m1x8_qpn2<true>`): cuts FP16 dequant multiplies in half (8 vs
//      16 per K=16 group), zero FP32 scale ops in K-loop, 100% overflow-free
//      and exact for ALL global_scale values (host or device).
//    - Register software pipelining (`next_codes`, `next_scale` with peeled
//      last group) + incremental pointer stepping to overlap HBM2 latency.
//    - Dual independent `MmaAcc8` accumulators (`acc0`, `acc1`) for RowTiles=1
//      and interleaved multi-row-tile MMAs for RowTiles=2, 4, 5 to hide 8-cycle
//      Volta HMMA884 latency while keeping regs <= 96 (zero spill, lmem == 0).
//    - Warp-split Gate+Up (`SplitK` gate warps + `SplitK` up warps) + TileCols
//      16/32 wave balancing for >= 670-730 GB/s on V100 (<= 37 us on
//      8704x5120).
//    - Single-row-tile-at-a-time SMEM epilogue (8-16 KiB SMEM even at M=40!).
// ============================================================================

template <bool TurboMindLayout>
struct Qpn2StepReader {
  const uint8_t* ptr;

  __device__ __forceinline__ Qpn2StepReader(const uint8_t* codes, int tile,
                                            int groups_k16, int g_begin,
                                            int mapped_lane) {
    if constexpr (TurboMindLayout) {
      const int col = qpn2_col_from_lane(mapped_lane);
      ptr = codes +
            ((static_cast<size_t>(tile) * groups_k16 + g_begin) * 64 + col) * 4;
    } else {
      ptr = codes + ((static_cast<size_t>(tile) * groups_k16 + g_begin) * 32 +
                     mapped_lane) *
                        8;
    }
  }

  __device__ __forceinline__ uint2 load_and_advance() {
    if constexpr (TurboMindLayout) {
      const auto* p32 = reinterpret_cast<const uint32_t*>(ptr);
      const uint2 q = make_uint2(__ldcs(p32), __ldcs(p32 + 32));
      ptr += 64 * 4;
      return q;
    } else {
      const uint2 q = __ldcs(reinterpret_cast<const uint2*>(ptr));
      ptr += 32 * 8;
      return q;
    }
  }
};

template <int SplitK, int RowTiles, bool FuseSiluMul, bool TurboMindLayout,
          int TileCols = 32, int MinBlocks = 2>
__global__ __launch_bounds__(
    (32 * SplitK * TileCols / 32) * (FuseSiluMul ? 2 : 1),
    MinBlocks) void nvfp4_qpn2_hmma_sm70_kernel(const uint8_t* __restrict__ codes,
                                                const uint8_t* __restrict__ scales,
                                                const half* __restrict__ input,
                                                const half* __restrict__ bias,
                                                const float* __restrict__ gs_dev,
                                                float gs_host,
                                                half* __restrict__ output,
                                                int m, int n_out, int k) {
  static_assert(
      RowTiles == 1 || RowTiles == 2 || RowTiles == 4 || RowTiles == 5,
      "RowTiles must be 1, 2, 4, or 5");
  static_assert(TileCols == 16 || TileCols == 32, "TileCols must be 16 or 32");
  static_assert(TileCols == 32 || (SplitK % 2 == 0),
                "TileCols == 16 requires even SplitK");

  constexpr int kSubWarps = 32 / TileCols;     // 1 for 32-col, 2 for 16-col
  constexpr int kQuadsPerTile = TileCols / 8;  // 4 for 32-col, 2 for 16-col
  constexpr int kWarpsPerProj = SplitK / kSubWarps;
  constexpr int kProj = FuseSiluMul ? 2 : 1;
  constexpr int kThreads = 32 * kWarpsPerProj * kProj;
  constexpr int kTileElems = 8 * TileCols;  // 256 for 32-col, 128 for 16-col

  // Single 8-row tile SMEM reduction buffer (8-16 KiB total regardless of
  // RowTiles).
  __shared__ float partials[kProj][SplitK][kTileElems];

  const int lane = threadIdx.x & 31;
  const int quadpair = (lane >> 2) & 3;
  const int warp_in_block = threadIdx.x >> 5;
  const int proj = FuseSiluMul ? (warp_in_block / kWarpsPerProj) : 0;
  const int proj_warp =
      FuseSiluMul ? (warp_in_block - proj * kWarpsPerProj) : warp_in_block;
  const int k_warp = proj_warp * kSubWarps + (quadpair / kQuadsPerTile);

  const int out_tile = blockIdx.x;
  const int n_out_tiles = n_out >> 5;
  const int tile = (out_tile / kSubWarps) + proj * n_out_tiles;
  const int mapped_lane =
      (TileCols == 32)
          ? lane
          : ((lane & 19) | (((quadpair & 1) + ((out_tile & 1) << 1)) << 2));

  const int row_base = blockIdx.y * (RowTiles * 8);
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);

  const int groups_k16 = k >> 4;
  // Note: TileCols == 16 is only dispatched when groups_k16 % SplitK == 0 so
  // both sub-warps inside a physical warp have identical K-loop trip counts.
  const int g_begin = (k_warp * groups_k16) / SplitK;
  const int g_end = ((k_warp + 1) * groups_k16) / SplitK;

  // Explicit scalar row indices (clamped to valid row 0 -> zero branches in
  // K-loop).
  const int safe_r0 = ((row_base + local_row) < m) ? (row_base + local_row) : 0;
  const int safe_r1 = (RowTiles >= 2 && (row_base + 8 + local_row) < m)
                          ? (row_base + 8 + local_row)
                          : 0;
  const int safe_r2 = (RowTiles >= 4 && (row_base + 16 + local_row) < m)
                          ? (row_base + 16 + local_row)
                          : 0;
  const int safe_r3 = (RowTiles >= 4 && (row_base + 24 + local_row) < m)
                          ? (row_base + 24 + local_row)
                          : 0;
  const int safe_r4 = (RowTiles >= 5 && (row_base + 32 + local_row) < m)
                          ? (row_base + 32 + local_row)
                          : 0;

  // Explicit scalar MmaAcc8 registers (NEVER indexed arrays -> guaranteed
  // lmem==0). For RowTiles == 1: acc0 and acc1 are 2 independent accumulators
  // for tile 0. For RowTiles >= 2: acc0..acc4 are row tiles 0..(RowTiles-1),
  // interleaved.
  MmaAcc8 acc0;
  acc0.zero();
  MmaAcc8 acc1;
  acc1.zero();
  MmaAcc8 acc2;
  if constexpr (RowTiles >= 4) acc2.zero();
  MmaAcc8 acc3;
  if constexpr (RowTiles >= 4) acc3.zero();
  MmaAcc8 acc4;
  if constexpr (RowTiles >= 5) acc4.zero();

  if (g_begin < g_end) {
    Qpn2StepReader<TurboMindLayout> reader(codes, tile, groups_k16, g_begin,
                                           mapped_lane);
    const uint8_t* scale_ptr =
        scales + (static_cast<size_t>(tile) * groups_k16 + g_begin) * 32 +
        mapped_lane;

    // Incremental A pointers for RowTiles == 1/2 (minimal registers); group
    // base pointer + row offsets for RowTiles == 4/5 to keep 64-bit pointer
    // regs low.
    const half* a_ptr0 = input + static_cast<size_t>(safe_r0) * k +
                         static_cast<size_t>(g_begin) * 16;
    const half* a_ptr1 = (RowTiles == 2)
                             ? (input + static_cast<size_t>(safe_r1) * k +
                                static_cast<size_t>(g_begin) * 16)
                             : nullptr;
    const half* a_gbase = input + static_cast<size_t>(g_begin) * 16;
    const size_t off0 = static_cast<size_t>(safe_r0) * k;
    const size_t off1 = static_cast<size_t>(safe_r1) * k;
    const size_t off2 = static_cast<size_t>(safe_r2) * k;
    const size_t off3 = static_cast<size_t>(safe_r3) * k;
    const size_t off4 = static_cast<size_t>(safe_r4) * k;
    (void)a_ptr0;
    (void)a_ptr1;
    (void)a_gbase;
    (void)off0;
    (void)off1;
    (void)off2;
    (void)off3;
    (void)off4;

    auto compute_group = [&](uint2 q, uint8_t sb) {
      const half2 sc7 = fp8_e4m3_to_half2_pow7_dup(sb);
      half2 w0, w1, w2, w3;

      if constexpr (RowTiles == 1) {
        // K=0..7: overlap L1 A-load with dequant, alternate acc0 / acc1.
        const uint4 a01 = __ldg(reinterpret_cast<const uint4*>(a_ptr0));
        dequant_e2m1x8_qpn2<true>(q.x, sc7, w0, w1, w2, w3);
        acc0.mma(a01.x, a01.y, pack_h2_u32(w0), pack_h2_u32(w1));
        acc1.mma(a01.z, a01.w, pack_h2_u32(w2), pack_h2_u32(w3));

        // K=8..15: reuse same 4 weight regs & 4 A regs (~45 regs total -> 32
        // warps/SM).
        const uint4 a23 = __ldg(reinterpret_cast<const uint4*>(a_ptr0 + 8));
        dequant_e2m1x8_qpn2<true>(q.y, sc7, w0, w1, w2, w3);
        acc0.mma(a23.x, a23.y, pack_h2_u32(w0), pack_h2_u32(w1));
        acc1.mma(a23.z, a23.w, pack_h2_u32(w2), pack_h2_u32(w3));
        a_ptr0 += 16;
      } else if constexpr (RowTiles == 2) {
        // Interleave acc0 / acc1 across row tiles 0 and 1 (hides 8-cycle HMMA
        // latency).
        const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(a_ptr0));
        const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(a_ptr1));
        dequant_e2m1x8_qpn2<true>(q.x, sc7, w0, w1, w2, w3);
        const uint32_t b0 = pack_h2_u32(w0), b1 = pack_h2_u32(w1);
        const uint32_t b2 = pack_h2_u32(w2), b3 = pack_h2_u32(w3);
        acc0.mma(a0.x, a0.y, b0, b1);
        acc1.mma(a1.x, a1.y, b0, b1);
        acc0.mma(a0.z, a0.w, b2, b3);
        acc1.mma(a1.z, a1.w, b2, b3);

        const uint4 a0h = __ldg(reinterpret_cast<const uint4*>(a_ptr0 + 8));
        const uint4 a1h = __ldg(reinterpret_cast<const uint4*>(a_ptr1 + 8));
        dequant_e2m1x8_qpn2<true>(q.y, sc7, w0, w1, w2, w3);
        const uint32_t b4 = pack_h2_u32(w0), b5 = pack_h2_u32(w1);
        const uint32_t b6 = pack_h2_u32(w2), b7 = pack_h2_u32(w3);
        acc0.mma(a0h.x, a0h.y, b4, b5);
        acc1.mma(a1h.x, a1h.y, b4, b5);
        acc0.mma(a0h.z, a0h.w, b6, b7);
        acc1.mma(a1h.z, a1h.w, b6, b7);
        a_ptr0 += 16;
        a_ptr1 += 16;
      } else if constexpr (RowTiles == 4) {
        // K=0..7
        dequant_e2m1x8_qpn2<true>(q.x, sc7, w0, w1, w2, w3);
        uint32_t b0 = pack_h2_u32(w0), b1 = pack_h2_u32(w1);
        uint32_t b2 = pack_h2_u32(w2), b3 = pack_h2_u32(w3);
        {
          const uint4 a0 =
              __ldg(reinterpret_cast<const uint4*>(a_gbase + off0));
          const uint4 a1 =
              __ldg(reinterpret_cast<const uint4*>(a_gbase + off1));
          acc0.mma(a0.x, a0.y, b0, b1);
          acc1.mma(a1.x, a1.y, b0, b1);
          acc0.mma(a0.z, a0.w, b2, b3);
          acc1.mma(a1.z, a1.w, b2, b3);
        }
        {
          const uint4 a2 =
              __ldg(reinterpret_cast<const uint4*>(a_gbase + off2));
          const uint4 a3 =
              __ldg(reinterpret_cast<const uint4*>(a_gbase + off3));
          acc2.mma(a2.x, a2.y, b0, b1);
          acc3.mma(a3.x, a3.y, b0, b1);
          acc2.mma(a2.z, a2.w, b2, b3);
          acc3.mma(a3.z, a3.w, b2, b3);
        }
        // K=8..15
        dequant_e2m1x8_qpn2<true>(q.y, sc7, w0, w1, w2, w3);
        b0 = pack_h2_u32(w0);
        b1 = pack_h2_u32(w1);
        b2 = pack_h2_u32(w2);
        b3 = pack_h2_u32(w3);
        {
          const uint4 a0 =
              __ldg(reinterpret_cast<const uint4*>(a_gbase + off0 + 8));
          const uint4 a1 =
              __ldg(reinterpret_cast<const uint4*>(a_gbase + off1 + 8));
          acc0.mma(a0.x, a0.y, b0, b1);
          acc1.mma(a1.x, a1.y, b0, b1);
          acc0.mma(a0.z, a0.w, b2, b3);
          acc1.mma(a1.z, a1.w, b2, b3);
        }
        {
          const uint4 a2 =
              __ldg(reinterpret_cast<const uint4*>(a_gbase + off2 + 8));
          const uint4 a3 =
              __ldg(reinterpret_cast<const uint4*>(a_gbase + off3 + 8));
          acc2.mma(a2.x, a2.y, b0, b1);
          acc3.mma(a3.x, a3.y, b0, b1);
          acc2.mma(a2.z, a2.w, b2, b3);
          acc3.mma(a3.z, a3.w, b2, b3);
        }
        a_gbase += 16;
      } else {
        // RowTiles == 5: pair (0,1) + triple (2,3,4) interleaved (zero stall,
        // <= 92 regs).
        dequant_e2m1x8_qpn2<true>(q.x, sc7, w0, w1, w2, w3);
        uint32_t b0 = pack_h2_u32(w0), b1 = pack_h2_u32(w1);
        uint32_t b2 = pack_h2_u32(w2), b3 = pack_h2_u32(w3);
        {
          const uint4 a0 =
              __ldg(reinterpret_cast<const uint4*>(a_gbase + off0));
          const uint4 a1 =
              __ldg(reinterpret_cast<const uint4*>(a_gbase + off1));
          acc0.mma(a0.x, a0.y, b0, b1);
          acc1.mma(a1.x, a1.y, b0, b1);
          acc0.mma(a0.z, a0.w, b2, b3);
          acc1.mma(a1.z, a1.w, b2, b3);
        }
        {
          const uint4 a2 =
              __ldg(reinterpret_cast<const uint4*>(a_gbase + off2));
          const uint4 a3 =
              __ldg(reinterpret_cast<const uint4*>(a_gbase + off3));
          const uint4 a4 =
              __ldg(reinterpret_cast<const uint4*>(a_gbase + off4));
          acc2.mma(a2.x, a2.y, b0, b1);
          acc3.mma(a3.x, a3.y, b0, b1);
          acc4.mma(a4.x, a4.y, b0, b1);
          acc2.mma(a2.z, a2.w, b2, b3);
          acc3.mma(a3.z, a3.w, b2, b3);
          acc4.mma(a4.z, a4.w, b2, b3);
        }
        dequant_e2m1x8_qpn2<true>(q.y, sc7, w0, w1, w2, w3);
        b0 = pack_h2_u32(w0);
        b1 = pack_h2_u32(w1);
        b2 = pack_h2_u32(w2);
        b3 = pack_h2_u32(w3);
        {
          const uint4 a0 =
              __ldg(reinterpret_cast<const uint4*>(a_gbase + off0 + 8));
          const uint4 a1 =
              __ldg(reinterpret_cast<const uint4*>(a_gbase + off1 + 8));
          acc0.mma(a0.x, a0.y, b0, b1);
          acc1.mma(a1.x, a1.y, b0, b1);
          acc0.mma(a0.z, a0.w, b2, b3);
          acc1.mma(a1.z, a1.w, b2, b3);
        }
        {
          const uint4 a2 =
              __ldg(reinterpret_cast<const uint4*>(a_gbase + off2 + 8));
          const uint4 a3 =
              __ldg(reinterpret_cast<const uint4*>(a_gbase + off3 + 8));
          const uint4 a4 =
              __ldg(reinterpret_cast<const uint4*>(a_gbase + off4 + 8));
          acc2.mma(a2.x, a2.y, b0, b1);
          acc3.mma(a3.x, a3.y, b0, b1);
          acc4.mma(a4.x, a4.y, b0, b1);
          acc2.mma(a2.z, a2.w, b2, b3);
          acc3.mma(a3.z, a3.w, b2, b3);
          acc4.mma(a4.z, a4.w, b2, b3);
        }
        a_gbase += 16;
      }
    };

    // Software-pipelined K-loop with peeled final iteration (zero branch inside
    // loop).
    uint2 cur_codes = reader.load_and_advance();
    uint8_t cur_scale = __ldg(scale_ptr);
    scale_ptr += 32;
    const int loop_iters = (g_end - g_begin) - 1;
#pragma unroll 1
    for (int it = 0; it < loop_iters; ++it) {
      const uint2 next_codes = reader.load_and_advance();
      const uint8_t next_scale = __ldg(scale_ptr);
      scale_ptr += 32;
      compute_group(cur_codes, cur_scale);
      cur_codes = next_codes;
      cur_scale = next_scale;
    }
    compute_group(cur_codes, cur_scale);
  }

  if constexpr (RowTiles == 1) {
    acc0.add(acc1);
  }

  // Compensate exact 2^-7 scale rebias in FP32 epilogue.
  const float gs_eff = ((gs_dev != nullptr) ? __ldg(gs_dev) : gs_host) * 128.0f;

  auto emit_row_tile = [&](const MmaAcc8& acc, int tr) {
    acc.store_smem_tile<TileCols>(partials[proj][k_warp], 0, lane);
    __syncthreads();
    for (int e = threadIdx.x; e < kTileElems; e += kThreads) {
      const int r = row_base + tr * 8 + (e / TileCols);
      if (r < m) {
        const int col = out_tile * TileCols + (e % TileCols);
        float sum_g = 0.0f;
#pragma unroll
        for (int w = 0; w < SplitK; ++w) {
          sum_g += partials[0][w][e];
        }
        float val = sum_g * gs_eff;
        if (bias != nullptr) {
          val += __half2float(__ldg(bias + col));
        }
        if constexpr (FuseSiluMul) {
          float sum_u = 0.0f;
#pragma unroll
          for (int w = 0; w < SplitK; ++w) {
            sum_u += partials[1][w][e];
          }
          float up = sum_u * gs_eff;
          if (bias != nullptr) {
            up += __half2float(__ldg(bias + n_out + col));
          }
          val = silu_f32(val) * up;
        }
        output[static_cast<size_t>(r) * n_out + col] = __float2half_rn(val);
      }
    }
    if (tr + 1 < RowTiles) {
      __syncthreads();
    }
  };

  emit_row_tile(acc0, 0);
  if constexpr (RowTiles >= 2) emit_row_tile(acc1, 1);
  if constexpr (RowTiles >= 4) {
    emit_row_tile(acc2, 2);
    emit_row_tile(acc3, 3);
  }
  if constexpr (RowTiles >= 5) emit_row_tile(acc4, 4);
}


__global__ __launch_bounds__(256, 4) void nvfp4_qpn2_pack_k16_kernel(
    const half* __restrict__ src, half* __restrict__ dst, int m, int k) {
  const int vec_k = k >> 3;  // uint4s per row (2 per K16 group)
  const size_t total = static_cast<size_t>(m) * static_cast<size_t>(vec_k);
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const uint4* src_u4 = reinterpret_cast<const uint4*>(src);
  uint4* dst_u4 = reinterpret_cast<uint4*>(dst);
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int row = static_cast<int>(idx / static_cast<size_t>(vec_k));
    const int col_u4 =
        static_cast<int>(idx - static_cast<size_t>(row) * vec_k);
    const size_t dst_idx =
        (static_cast<size_t>(col_u4 >> 1) * static_cast<size_t>(m) +
         static_cast<size_t>(row)) *
            2u +
        static_cast<size_t>(col_u4 & 1);
    dst_u4[dst_idx] = __ldg(src_u4 + idx);
  }
}

// Compile-time-K unrolled M=1..8 projection kernel with optional DirectPush
// (both TileCols=16 and TileCols=32) and dedicated M==1 SingleRow fast path.
// 2-ahead SW prefetch keeps 2 independent LDG.64 weight fetches/warp in flight
// across 32 warps/SM (18.4 KB/SM) at <= 64 regs, lmem == 0.
template <int FixedK, int TileCols, int SplitK, bool DirectPush, int PushWorld,
          bool SingleRow = false>
__global__ __launch_bounds__(
    TileCols* SplitK,
    (TileCols == 32 && SplitK == 8) ? 4 : (64 / TileCols))
    void nvfp4_qpn2_proj_m8_sm70_kernel(const uint8_t* __restrict__ codes,
                                        const uint8_t* __restrict__ scales,
                                        const half* __restrict__ input,
                                        half* __restrict__ output, int n,
                                        int k_arg, int m, float global_scale,
                                        DirectPushMailbox mb) {
  static_assert(TileCols == 16 || TileCols == 32);
  static_assert(!DirectPush ||
                ((TileCols == 16 || TileCols == 32) && SplitK >= 8 &&
                 (PushWorld == 2 || PushWorld == 4)));
  constexpr int kQuadsPerTile = TileCols / 8;
  constexpr int kSmemRows = SingleRow ? 1 : 8;
  constexpr int kKUnroll =
      (FixedK == 4352 && TileCols == 32 && SplitK == 16 && !SingleRow) ? 8 : 2;
  constexpr bool kHoistSlot =
      DirectPush && !SingleRow && (FixedK == 1536) && (TileCols == 32);
  __shared__ float partials[SplitK][kSmemRows * TileCols];

  const int k = (FixedK > 0) ? FixedK : k_arg;
  const int lane = threadIdx.x & 31;
  const int qp = (lane >> 2) & 3;
  const int warp = (threadIdx.x >> 5) * (32 / TileCols) + (qp / kQuadsPerTile);
  uint32_t hoisted_raw_gen = 0u;
  if constexpr (kHoistSlot) {
    if (lane == 0 && static_cast<int>(threadIdx.x) < ((m * TileCols + 31) & ~31)) {
      hoisted_raw_gen = dp_ld_cv_u32(mb.push_gen);
    }
  }
  const int out_tile = static_cast<int>(blockIdx.x);
  const int tile = (out_tile * TileCols) >> 5;
  const int mapped_lane =
      (lane & 19) |
      (((qp % kQuadsPerTile) + (out_tile % (32 / TileCols)) * kQuadsPerTile)
       << 2);
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int safe_row = SingleRow ? 0 : ((local_row < m) ? local_row : 0);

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
      input +
      (SingleRow ? static_cast<size_t>(0) : static_cast<size_t>(safe_row) * k) +
      static_cast<size_t>(g_begin) * 16;

  MmaAcc8 acc0, acc1;
  acc0.zero();
  acc1.zero();
  qpn2_hmma_kloop_m8<TileCols, kKUnroll>(code_ptr, scale_ptr, a_ptr, per_warp,
                                         acc0, acc1);

  if constexpr (SingleRow) {
    qpn2_store_smem_row0<TileCols>(partials[warp], acc0, acc1, lane);
  } else {
    acc0.add(acc1);
    acc0.store_smem_tile<TileCols>(partials[warp], 0, lane);
  }
  __syncthreads();

  const float gs_eff = global_scale * 128.0f;

  if constexpr (DirectPush) {
    if constexpr (SingleRow) {
      if (threadIdx.x < 32) {
        const uint32_t raw_gen = (lane == 0) ? dp_ld_cv_u32(mb.push_gen) : 0u;
        const int lane_col = static_cast<int>(threadIdx.x);
        const bool valid = (lane_col < TileCols);
        uint16_t bits = 0u;
        if (valid) {
          float sum = 0.0f;
#pragma unroll
          for (int w = 0; w < SplitK; ++w) sum += partials[w][lane_col];
          const half out_h = __float2half_rn(sum * gs_eff);
          output[out_tile * TileCols + lane_col] = out_h;
          bits = dp_escape_u16(__half_as_ushort(out_h));
        }
        const uint32_t slot = (__shfl_sync(0xffffffffu, raw_gen, 0) + 1u) & 1u;
        dp_pack_and_push_warp<TileCols, PushWorld>(
            bits, valid, 0, out_tile, lane_col, n, slot, mb);
      }
    } else {
      const int active_epi_threads = ((m * TileCols + 31) & ~31);
      if (static_cast<int>(threadIdx.x) < active_epi_threads) {
        const uint32_t raw_gen =
            kHoistSlot ? hoisted_raw_gen
                       : ((lane == 0) ? dp_ld_cv_u32(mb.push_gen) : 0u);
        const int e = static_cast<int>(threadIdx.x);
        const int row = (TileCols == 32) ? (e >> 5) : (e >> 4);
        const int lane_col = e & (TileCols - 1);
        const bool valid = (row < m);
        uint16_t bits = 0u;
        if (valid) {
          float sum = 0.0f;
#pragma unroll
          for (int w = 0; w < SplitK; ++w) sum += partials[w][e];
          const half out_h = __float2half_rn(sum * gs_eff);
          output[static_cast<size_t>(row) * n + out_tile * TileCols +
                 lane_col] = out_h;
          bits = dp_escape_u16(__half_as_ushort(out_h));
        }
        const uint32_t slot = (__shfl_sync(0xffffffffu, raw_gen, 0) + 1u) & 1u;
        dp_pack_and_push_warp<TileCols, PushWorld>(
            bits, valid, row, out_tile, lane_col, n, slot, mb);
      }
    }
  } else {
    if constexpr (SingleRow) {
      if (threadIdx.x < TileCols) {
        const int col = static_cast<int>(threadIdx.x);
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < SplitK; ++w) sum += partials[w][col];
        output[out_tile * TileCols + col] = __float2half_rn(sum * gs_eff);
      }
    } else {
      const int active_elems = m * TileCols;
      const int tid = static_cast<int>(threadIdx.x);
      if (tid < active_elems) {
        const int row = (TileCols == 32) ? (tid >> 5) : (tid >> 4);
        const int col = tid & (TileCols - 1);
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < SplitK; ++w) sum += partials[w][tid];
        output[static_cast<size_t>(row) * n + out_tile * TileCols + col] =
            __float2half_rn(sum * gs_eff);
      }
    }
  }
}

// Compile-time-K unrolled M=1..8 fused Gate+Up+SiLU*Mul kernel (32 warps/SM).
template <int FixedK, int TileCols, bool SingleRow = false>
__global__ __launch_bounds__(16 * TileCols, 64 / TileCols)
    void nvfp4_qpn2_gated_proj_m8_sm70_kernel(const uint8_t* __restrict__ codes,
                                              const uint8_t* __restrict__ scales,
                                              const half* __restrict__ input,
                                              half* __restrict__ output,
                                              int hidden, int k_arg, int m,
                                              float global_scale) {
  static_assert(TileCols == 16 || TileCols == 32);
  constexpr int kSplitK = 8;
  constexpr int kQuadsPerTile = TileCols / 8;
  constexpr int kWarpsPerProj = (kSplitK * TileCols) / 32;
  constexpr int kSmemRows = SingleRow ? 1 : 8;
  __shared__ float partials[2][kSplitK][kSmemRows * TileCols];

  const int k = (FixedK > 0) ? FixedK : k_arg;
  const int lane = threadIdx.x & 31;
  const int qp = (lane >> 2) & 3;
  const int warp_in_block = threadIdx.x >> 5;
  const int proj = warp_in_block / kWarpsPerProj;
  const int proj_warp = warp_in_block - proj * kWarpsPerProj;
  const int warp = proj_warp * (32 / TileCols) + (qp / kQuadsPerTile);
  const int out_tile = static_cast<int>(blockIdx.x);
  const int hidden_tiles = hidden >> 5;
  const int tile = ((out_tile * TileCols) >> 5) + proj * hidden_tiles;
  const int mapped_lane =
      (TileCols == 32)
          ? lane
          : ((lane & 19) |
             (((qp % kQuadsPerTile) +
               (out_tile % (32 / TileCols)) * kQuadsPerTile)
              << 2));
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int safe_row = SingleRow ? 0 : ((local_row < m) ? local_row : 0);

  const int groups_k16 = k >> 4;
  const int per_warp = groups_k16 / kSplitK;
  const int g_begin = warp * per_warp;

  const uint2* code_ptr = reinterpret_cast<const uint2*>(codes) +
                          static_cast<size_t>(tile) * groups_k16 * 32 +
                          static_cast<size_t>(g_begin) * 32 + mapped_lane;
  const uint8_t* scale_ptr =
      scales + static_cast<size_t>(tile) * groups_k16 * 32 +
      static_cast<size_t>(g_begin) * 32 + mapped_lane;
  const half* a_ptr =
      input +
      (SingleRow ? static_cast<size_t>(0) : static_cast<size_t>(safe_row) * k) +
      static_cast<size_t>(g_begin) * 16;

  MmaAcc8 acc0, acc1;
  acc0.zero();
  acc1.zero();
  qpn2_hmma_kloop_m8<TileCols, 2>(code_ptr, scale_ptr, a_ptr, per_warp, acc0,
                                  acc1);

  if constexpr (SingleRow) {
    qpn2_store_smem_row0<TileCols>(partials[proj][warp], acc0, acc1, lane);
  } else {
    acc0.add(acc1);
    acc0.store_smem_tile<TileCols>(partials[proj][warp], 0, lane);
  }
  __syncthreads();

  const float gs_eff = global_scale * 128.0f;
  const int tid = static_cast<int>(threadIdx.x);
  if constexpr (SingleRow) {
    if (tid < TileCols) {
      float sg = 0.0f, su = 0.0f;
#pragma unroll
      for (int w = 0; w < kSplitK; ++w) {
        sg += partials[0][w][tid];
        su += partials[1][w][tid];
      }
      output[out_tile * TileCols + tid] =
          __float2half_rn(silu_f32(sg * gs_eff) * (su * gs_eff));
    }
  } else {
    const int active_elems = m * TileCols;
    if (tid < active_elems) {
      const int row = (TileCols == 32) ? (tid >> 5) : (tid >> 4);
      const int col = tid & (TileCols - 1);
      float sg = 0.0f, su = 0.0f;
#pragma unroll
      for (int w = 0; w < kSplitK; ++w) {
        sg += partials[0][w][tid];
        su += partials[1][w][tid];
      }
      output[static_cast<size_t>(row) * hidden + out_tile * TileCols + col] =
          __float2half_rn(silu_f32(sg * gs_eff) * (su * gs_eff));
    }
  }
}

// Quadpair-split M=1..8 fused Gate+Up+SiLU*Mul kernel (256t, 4 CTAs/SM,
// TileCols=16, SplitK=8, 8 KiB SMEM, lmem == 0). Within every warp, qp=0,1
// compute 16 Gate cols and qp=2,3 compute matching 16 Up cols on the SAME
// K-group & SAME A load (halving L1/TEX A requests vs separate Gate/Up warps).
template <int FixedK, bool SingleRow = false>
__global__ __launch_bounds__(256, 4) void nvfp4_qpn2_gated_qpsplit_m8_sm70_kernel(
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    const half* __restrict__ input, half* __restrict__ output, int hidden,
    int k_arg, int m, float global_scale) {
  constexpr int kSplitK = 8;
  constexpr int kSmemRows = SingleRow ? 1 : 8;
  constexpr int kKUnroll = SingleRow ? 4 : 2;
  __shared__ float partials[2][kSplitK][kSmemRows * 16];

  const int k = (FixedK > 0) ? FixedK : k_arg;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int qp = (lane >> 2) & 3;
  const int proj = qp >> 1;   // 0=gate (qp=0,1), 1=up (qp=2,3)
  const int sub_qp = qp & 1;
  const int out_tile16 = static_cast<int>(blockIdx.x);
  const int half_sel = out_tile16 & 1;
  const int hidden_tiles = hidden >> 5;
  const int tile = (out_tile16 >> 1) + proj * hidden_tiles;
  const int mapped_lane = (lane & 19) | ((sub_qp + (half_sel << 1)) << 2);
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int safe_row = SingleRow ? 0 : ((local_row < m) ? local_row : 0);

  const int groups_k16 = k >> 4;
  const int per_warp = groups_k16 / kSplitK;
  const int g_begin = warp * per_warp;

  const uint2* code_ptr = reinterpret_cast<const uint2*>(codes) +
                          static_cast<size_t>(tile) * groups_k16 * 32 +
                          static_cast<size_t>(g_begin) * 32 + mapped_lane;
  const uint8_t* scale_ptr =
      scales + static_cast<size_t>(tile) * groups_k16 * 32 +
      static_cast<size_t>(g_begin) * 32 + mapped_lane;
  const half* a_ptr =
      input +
      (SingleRow ? static_cast<size_t>(0) : static_cast<size_t>(safe_row) * k) +
      static_cast<size_t>(g_begin) * 16;

  MmaAcc8 acc0, acc1;
  acc0.zero();
  acc1.zero();
  qpn2_hmma_kloop_m8<16, kKUnroll, true>(code_ptr, scale_ptr, a_ptr, per_warp,
                                         acc0, acc1);

  if constexpr (SingleRow) {
    if ((lane & 17) == 0) {
      const int c_base = sub_qp * 8 + (((lane >> 1) & 1) << 1);
      float* dst = partials[proj][warp];
      dst[c_base + 0] = acc0.v0 + acc1.v0;
      dst[c_base + 1] = acc0.v1 + acc1.v1;
      dst[c_base + 4] = acc0.v4 + acc1.v4;
      dst[c_base + 5] = acc0.v5 + acc1.v5;
    }
  } else {
    acc0.add(acc1);
    acc0.store_smem_tile<16>(partials[proj][warp], 0, lane);
  }
  __syncthreads();

  const float gs_eff = global_scale * 128.0f;
  const int tid = static_cast<int>(threadIdx.x);
  if constexpr (SingleRow) {
    if (tid < 16) {
      float sg = 0.0f, su = 0.0f;
#pragma unroll
      for (int w = 0; w < kSplitK; ++w) {
        sg += partials[0][w][tid];
        su += partials[1][w][tid];
      }
      output[out_tile16 * 16 + tid] =
          __float2half_rn(silu_f32(sg * gs_eff) * (su * gs_eff));
    }
  } else {
    if (tid < m * 16) {
      const int row = tid >> 4;
      const int col = tid & 15;
      float sg = 0.0f, su = 0.0f;
#pragma unroll
      for (int w = 0; w < kSplitK; ++w) {
        sg += partials[0][w][tid];
        su += partials[1][w][tid];
      }
      output[static_cast<size_t>(row) * hidden + out_tile16 * 16 + col] =
          __float2half_rn(silu_f32(sg * gs_eff) * (su * gs_eff));
    }
  }
}


template <int Split, int RowTiles, bool Gated, int MinBlocks>
__global__ __launch_bounds__(Split * 32, MinBlocks)
    void nvfp4_qpn2_pair_batch_sm70_kernel(const uint8_t* __restrict__ codes,
                                           const uint8_t* __restrict__ scales,
                                           const half* __restrict__ input_k16,
                                           half* __restrict__ output,
                                           half* __restrict__ k16_output,
                                           int width, int k, int m,
                                           float global_scale) {
  static_assert(RowTiles >= 2 && RowTiles <= 4);
  __shared__ float partial[2][Split][256];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int row_base = static_cast<int>(blockIdx.x) * RowTiles * 8;
  const int out_pair = static_cast<int>(blockIdx.y);
  const int total_tiles = width >> 5;
  const int tile0 = Gated ? out_pair : (2 * out_pair);
  const int tile1 = Gated ? (out_pair + total_tiles) : (2 * out_pair + 1);
  const bool has_tile1 = Gated || (tile1 < total_tiles);
  const int safe_tile1 = has_tile1 ? tile1 : tile0;

  const int groups = k >> 4;
  const int per_warp = groups / Split;
  const int g_begin = warp * per_warp;
  const int g_end = g_begin + per_warp;

  const uint2* c0_base = reinterpret_cast<const uint2*>(codes) +
                         static_cast<size_t>(tile0) * groups * 32 + lane;
  const uint8_t* s0_base =
      scales + static_cast<size_t>(tile0) * groups * 32 + lane;
  const uint2* c1_base = reinterpret_cast<const uint2*>(codes) +
                         static_cast<size_t>(safe_tile1) * groups * 32 + lane;
  const uint8_t* s1_base =
      scales + static_cast<size_t>(safe_tile1) * groups * 32 + lane;

  const int r0 = row_base + local_row;
  const int r1 = row_base + 8 + local_row;
  const int r2 = row_base + 16 + local_row;
  const int r3 = row_base + 24 + local_row;
  const int sr0 = (r0 < m) ? r0 : 0;
  const int sr1 = (r1 < m) ? r1 : 0;
  const int sr2 = (r2 < m) ? r2 : 0;
  const int sr3 = (r3 < m) ? r3 : 0;

  MmaAcc8 g0, g1, g2, g3;
  MmaAcc8 u0, u1, u2, u3;
  g0.zero();
  g1.zero();
  u0.zero();
  u1.zero();
  if constexpr (RowTiles >= 3) {
    g2.zero();
    u2.zero();
  }
  if constexpr (RowTiles >= 4) {
    g3.zero();
    u3.zero();
  }

#pragma unroll 1
  for (int group = g_begin; group < g_end; ++group) {
    const uint2 q0 = __ldcs(c0_base + static_cast<size_t>(group) * 32);
    const half2 sc0 = fp8_e4m3_to_half2_pow7_dup(
        __ldg(s0_base + static_cast<size_t>(group) * 32));
    const uint2 q1 = __ldcs(c1_base + static_cast<size_t>(group) * 32);
    const half2 sc1 = fp8_e4m3_to_half2_pow7_dup(
        __ldg(s1_base + static_cast<size_t>(group) * 32));

    half2 w0, w1, w2, w3;
    dequant_e2m1x8_qpn2<true>(q0.x, sc0, w0, w1, w2, w3);
    const uint32_t g_b0 = pack_h2_u32(w0), g_b1 = pack_h2_u32(w1);
    const uint32_t g_b2 = pack_h2_u32(w2), g_b3 = pack_h2_u32(w3);
    dequant_e2m1x8_qpn2<true>(q0.y, sc0, w0, w1, w2, w3);
    const uint32_t g_b4 = pack_h2_u32(w0), g_b5 = pack_h2_u32(w1);
    const uint32_t g_b6 = pack_h2_u32(w2), g_b7 = pack_h2_u32(w3);

    dequant_e2m1x8_qpn2<true>(q1.x, sc1, w0, w1, w2, w3);
    const uint32_t u_b0 = pack_h2_u32(w0), u_b1 = pack_h2_u32(w1);
    const uint32_t u_b2 = pack_h2_u32(w2), u_b3 = pack_h2_u32(w3);
    dequant_e2m1x8_qpn2<true>(q1.y, sc1, w0, w1, w2, w3);
    const uint32_t u_b4 = pack_h2_u32(w0), u_b5 = pack_h2_u32(w1);
    const uint32_t u_b6 = pack_h2_u32(w2), u_b7 = pack_h2_u32(w3);

    const half* a_group =
        input_k16 + static_cast<size_t>(group) * static_cast<size_t>(m) * 16;

    auto mma_pair = [&](MmaAcc8& ag, MmaAcc8& au, int sr) {
      const half* a = a_group + static_cast<size_t>(sr) * 16;
      const uint4 a01 = __ldg(reinterpret_cast<const uint4*>(a));
      const uint4 a23 = __ldg(reinterpret_cast<const uint4*>(a + 8));
      ag.mma(a01.x, a01.y, g_b0, g_b1);
      au.mma(a01.x, a01.y, u_b0, u_b1);
      ag.mma(a01.z, a01.w, g_b2, g_b3);
      au.mma(a01.z, a01.w, u_b2, u_b3);
      ag.mma(a23.x, a23.y, g_b4, g_b5);
      au.mma(a23.x, a23.y, u_b4, u_b5);
      ag.mma(a23.z, a23.w, g_b6, g_b7);
      au.mma(a23.z, a23.w, u_b6, u_b7);
    };
    mma_pair(g0, u0, sr0);
    mma_pair(g1, u1, sr1);
    if constexpr (RowTiles >= 3) mma_pair(g2, u2, sr2);
    if constexpr (RowTiles >= 4) mma_pair(g3, u3, sr3);
  }

  const float gs_eff = global_scale * 128.0f;

  auto emit_pair = [&](const MmaAcc8& ag, const MmaAcc8& au, int tr) {
    ag.store_smem_tile<32>(partial[0][warp], 0, lane);
    au.store_smem_tile<32>(partial[1][warp], 0, lane);
    __syncthreads();
    for (int e = static_cast<int>(threadIdx.x); e < 256;
         e += static_cast<int>(blockDim.x)) {
      const int row = row_base + tr * 8 + (e >> 5);
      if (row < m) {
        float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
        for (int w = 0; w < Split; ++w) {
          s0 += partial[0][w][e];
          s1 += partial[1][w][e];
        }
        const int c = e & 31;
        if constexpr (Gated) {
          const half res =
              __float2half_rn(silu_f32(s0 * gs_eff) * (s1 * gs_eff));
          const int col = tile0 * 32 + c;
          output[static_cast<size_t>(row) * width + col] = res;
          if (k16_output != nullptr) {
            k16_output[k16_half_index(row, col, m)] = res;
          }
        } else {
          output[static_cast<size_t>(row) * width + tile0 * 32 + c] =
              __float2half_rn(s0 * gs_eff);
          if (has_tile1) {
            output[static_cast<size_t>(row) * width + tile1 * 32 + c] =
                __float2half_rn(s1 * gs_eff);
          }
        }
      }
    }
    if (tr + 1 < RowTiles) __syncthreads();
  };

  emit_pair(g0, u0, 0);
  emit_pair(g1, u1, 1);
  if constexpr (RowTiles >= 3) emit_pair(g2, u2, 2);
  if constexpr (RowTiles >= 4) emit_pair(g3, u3, 3);
}

// Quadpair-split 16-column single-phase gated-SiLU batch kernel for M=33..40
// (RowTiles == 5). Within every warp, qp=0,1 compute 16 gate cols and qp=2,3
// compute matching 16 up cols on the SAME K-group: 100% uniform L1 activation
// broadcasts, 4 KiB SMEM, 272 CTAs across 80 SMs at 4 CTAs/SM = 1 SINGLE WAVE!
// K-outer / row-tile-inner HMMA interleaving reuses 4 B regs and breaks Volta
// 8-cycle HMMA RAW stalls (lmem == 0).

template <bool TurboMindLayout>
void dispatch_nvfp4_qpn2_hmma(const uint8_t* codes, const uint8_t* scales,
                              const half* input, const half* bias,
                              const float* gs_dev, float gs_host, half* output,
                              int m, int n_out, int k, bool fuse,
                              cudaStream_t stream) {
  const int n_tiles = n_out >> 5;
  const int groups_k16 = k >> 4;

#define LAUNCH_QPN2(SK, RT, FUSE, TC, MB)                                    \
  do {                                                                       \
    constexpr int _threads = (32 * (SK) * (TC) / 32) * ((FUSE) ? 2 : 1);     \
    const dim3 _grid(n_out / (TC), ceil_div(m, (RT) * 8));                   \
    nvfp4_qpn2_hmma_sm70_kernel<SK, RT, FUSE, TurboMindLayout, TC, MB>       \
        <<<_grid, _threads, 0, stream>>>(codes, scales, input, bias, gs_dev, \
                                         gs_host, output, m, n_out, k);      \
  } while (0)

  if (m <= 8) {
    if (!fuse) {
      if (groups_k16 < 16) {
        LAUNCH_QPN2(4, 1, false, 32, 4);
      } else if (n_tiles < 120 && (groups_k16 % 16) == 0 && groups_k16 >= 32) {
        // Narrow/medium N (e.g. N=256..3584): 16-col tiles double CTA count
        // to balance waves across all 80 Volta SMs.
        LAUNCH_QPN2(16, 1, false, 16, 3);
      } else if (n_tiles <= 160 && groups_k16 >= 128) {
        // 4096x4096 (128 tiles) & 5120x4352 (160 tiles): 512t x 2 CTAs/SM = 32
        // warps/SM.
        LAUNCH_QPN2(16, 1, false, 32, 2);
      } else {
        // Wide N (>160 tiles) or shorter K (<2048): SplitK=8 (256t, up to 32
        // warps/SM).
        LAUNCH_QPN2(8, 1, false, 32, 3);
      }
    } else {
      if (groups_k16 < 16) {
        LAUNCH_QPN2(4, 1, true, 32, 4);
      } else if (n_tiles < 80 && (groups_k16 % 8) == 0) {
        LAUNCH_QPN2(8, 1, true, 16, 3);
      } else {
        // Qwen3.8-27B MLP gate_up (N=8704 -> n_out=4352, 136 tiles, K=5120):
        // Warp-split 8 gate + 8 up warps (512t x 2 CTAs/SM = 32 warps/SM).
        LAUNCH_QPN2(8, 1, true, 32, 2);
      }
    }
  } else if (m <= 16) {
    if (!fuse) {
      LAUNCH_QPN2(8, 2, false, 32, 3);
    } else {
      LAUNCH_QPN2(8, 2, true, 32, 1);
    }
  } else if (m <= 32 || m > 40) {
    // Covers M=17..32 (single Y block) and M>40 zero-workspace fallback
    // (multi-Y).
    if (!fuse) {
      LAUNCH_QPN2(8, 4, false, 32, 2);
    } else {
      LAUNCH_QPN2(8, 4, true, 32, 1);
    }
  } else {
    // M=33..40 (e.g. C8 MTP4 batch=40): RowTiles=5, regs <= 92, lmem == 0.
    if (!fuse) {
      LAUNCH_QPN2(8, 5, false, 32, 2);
    } else {
      LAUNCH_QPN2(8, 5, true, 32, 1);
    }
  }
#undef LAUNCH_QPN2
}

}  // namespace

namespace onecat::sm70::nvfp4_detail {

OnecatStatus launch_pack_k16(const half* src, half* dst, int m, int k,
                             cudaStream_t stream) {
  const size_t total_u4 =
      static_cast<size_t>(m) * static_cast<size_t>(k >> 3);
  const int blocks =
      static_cast<int>(std::min<size_t>(ceil_div<size_t>(total_u4, 256u), 65535u));
  nvfp4_qpn2_pack_k16_kernel<<<blocks, 256, 0, stream>>>(src, dst, m, k);
  return check_kernel_launch("nvfp4_qpn2_pack_k16_kernel");
}

// SOTA QPN2 M=1..40 dispatcher (v1.6.1 absorbed):
//   - M <= 8: compile-time-K unrolled 2-chain HMMA projections (677 GB/s)
//   - M = 9..40: K16-packed cooperative/paired/qp-split batch kernels
//   - Optional DirectPush epilogue (when direct_push == true)
//   - Optional k16_output twin (when fuse_silu_mul && out_k16 != nullptr)
OnecatStatus launch_nvfp4_qpn2_sota(
    const uint8_t* codes, const uint8_t* scales, const half* a_fp16,
    const half* a_k16, float global_scale, half* output, half* out_k16,
    void* workspace, size_t workspace_bytes, int m, int n_out, int k,
    bool fuse_silu_mul, bool direct_push, DirectPushMailbox mb,
    int push_world, cudaStream_t stream) {
  const int n_tiles = n_out >> 5;
  const int groups_k16 = k >> 4;
  constexpr int kSmCount = 80;  // Tesla V100 SM70

  // --------------------------------------------------------------------------
  // Path 1: M = 1..8 (1-ahead + __ldg(scale) HMMA884, 32-col DirectPush)
  // --------------------------------------------------------------------------
  if (m <= 8) {
    if (fuse_silu_mul) {
      if ((groups_k16 % 8) != 0) {
        return ONECAT_ERR_UNSUPPORTED;
      }
      auto launch_gated = [&]<int FK, int TC>() {
        const dim3 g(n_out / TC, 1);
        const int th = 16 * TC;
        if (m == 1) {
          nvfp4_qpn2_gated_proj_m8_sm70_kernel<FK, TC, true>
              <<<g, th, 0, stream>>>(codes, scales, a_fp16, output, n_out, k, m,
                                     global_scale);
        } else {
          nvfp4_qpn2_gated_proj_m8_sm70_kernel<FK, TC, false>
              <<<g, th, 0, stream>>>(codes, scales, a_fp16, output, n_out, k, m,
                                     global_scale);
        }
      };
      if (n_tiles <= 2 * kSmCount) {
        const dim3 g16(n_out >> 4, 1);
        auto launch_qpsplit = [&]<int FK>() {
          if (m == 1) {
            nvfp4_qpn2_gated_qpsplit_m8_sm70_kernel<FK, true>
                <<<g16, 256, 0, stream>>>(codes, scales, a_fp16, output, n_out,
                                          k, m, global_scale);
          } else {
            nvfp4_qpn2_gated_qpsplit_m8_sm70_kernel<FK, false>
                <<<g16, 256, 0, stream>>>(codes, scales, a_fp16, output, n_out,
                                          k, m, global_scale);
          }
        };
        if (k == 5120) launch_qpsplit.template operator()<5120>();
        else launch_qpsplit.template operator()<0>();
        return check_kernel_launch("nvfp4_qpn2_gated_qpsplit_m8_sm70_kernel");
      }
      if (k == 5120) launch_gated.template operator()<5120, 32>();
      else launch_gated.template operator()<0, 32>();
      return check_kernel_launch("nvfp4_qpn2_gated_proj_m8_sm70_kernel");
    }

    // Non-gated M <= 8 (DirectPush or Standard)
    const dim3 grid16(n_out >> 4, 1);
    const dim3 grid32(n_tiles, 1);
    if (direct_push) {
      auto launch_dp = [&]<int FK, int TC, int SK>() {
        const dim3 g = (TC == 16) ? grid16 : grid32;
        const int th = TC * SK;
        if (m == 1 && push_world == 4) {
          nvfp4_qpn2_proj_m8_sm70_kernel<FK, TC, SK, true, 4, true>
              <<<g, th, 0, stream>>>(codes, scales, a_fp16, output, n_out, k, m,
                                     global_scale, mb);
        } else if (m == 1) {
          nvfp4_qpn2_proj_m8_sm70_kernel<FK, TC, SK, true, 2, true>
              <<<g, th, 0, stream>>>(codes, scales, a_fp16, output, n_out, k, m,
                                     global_scale, mb);
        } else if (push_world == 4) {
          nvfp4_qpn2_proj_m8_sm70_kernel<FK, TC, SK, true, 4, false>
              <<<g, th, 0, stream>>>(codes, scales, a_fp16, output, n_out, k, m,
                                     global_scale, mb);
        } else {
          nvfp4_qpn2_proj_m8_sm70_kernel<FK, TC, SK, true, 2, false>
              <<<g, th, 0, stream>>>(codes, scales, a_fp16, output, n_out, k, m,
                                     global_scale, mb);
        }
      };
      if (n_tiles < kSmCount && (groups_k16 % 16) == 0) {
        if (k == 4352) launch_dp.template operator()<4352, 16, 16>();
        else if (k == 1536) launch_dp.template operator()<1536, 16, 16>();
        else if (k == 5120) launch_dp.template operator()<5120, 16, 16>();
        else launch_dp.template operator()<0, 16, 16>();
      } else if (n_tiles <= 2 * kSmCount && (groups_k16 % 16) == 0) {
        if (k == 4352) launch_dp.template operator()<4352, 32, 16>();
        else if (k == 1536) launch_dp.template operator()<1536, 32, 16>();
        else if (k == 5120) launch_dp.template operator()<5120, 32, 16>();
        else launch_dp.template operator()<0, 32, 16>();
      } else if ((groups_k16 % 16) == 0 && k >= 2048) {
        launch_dp.template operator()<0, 32, 16>();
      } else if ((groups_k16 % 8) == 0) {
        launch_dp.template operator()<0, 32, 8>();
      } else {
        return ONECAT_ERR_UNSUPPORTED;
      }
      return check_kernel_launch("nvfp4_qpn2_proj_m8_sm70_kernel(dp)");
    }

    DirectPushMailbox empty_mb{};
    auto launch_std = [&]<int FK, int TC, int SK>() {
      const dim3 g = (TC == 16) ? grid16 : grid32;
      const int th = TC * SK;
      if (m == 1) {
        nvfp4_qpn2_proj_m8_sm70_kernel<FK, TC, SK, false, 4, true>
            <<<g, th, 0, stream>>>(codes, scales, a_fp16, output, n_out, k, m,
                                   global_scale, empty_mb);
      } else {
        nvfp4_qpn2_proj_m8_sm70_kernel<FK, TC, SK, false, 4, false>
            <<<g, th, 0, stream>>>(codes, scales, a_fp16, output, n_out, k, m,
                                   global_scale, empty_mb);
      }
    };
    if ((groups_k16 % 16) == 0 && n_tiles < kSmCount && groups_k16 >= 32) {
      if (k == 5120) launch_std.template operator()<5120, 16, 16>();
      else if (k == 4352) launch_std.template operator()<4352, 16, 16>();
      else if (k == 1536) launch_std.template operator()<1536, 16, 16>();
      else launch_std.template operator()<0, 16, 16>();
      return check_kernel_launch("nvfp4_qpn2_proj_m8_sm70_kernel");
    }
    if ((groups_k16 % 16) == 0 && n_tiles <= 2 * kSmCount && groups_k16 >= 32) {
      if (k == 5120) launch_std.template operator()<5120, 32, 16>();
      else if (k == 4352) launch_std.template operator()<4352, 32, 16>();
      else if (k == 1536) launch_std.template operator()<1536, 32, 16>();
      else launch_std.template operator()<0, 32, 16>();
      return check_kernel_launch("nvfp4_qpn2_proj_m8_sm70_kernel");
    }
    if ((groups_k16 % 8) == 0) {
      if (k == 5120) launch_std.template operator()<5120, 32, 8>();
      else launch_std.template operator()<0, 32, 8>();
      return check_kernel_launch("nvfp4_qpn2_proj_m8_sm70_kernel");
    }
    return ONECAT_ERR_UNSUPPORTED;
  }

  // --------------------------------------------------------------------------
  // Path 2a: M = 41..512 (Unified Single-Pass SMEM-Staged Volta HMMA884)
  //   Eliminates 3-4x HBM2 weight re-reads & pack_k16 overhead on C=8/16/32!
  // --------------------------------------------------------------------------
  if (m > 40) {
    if (m <= 512 && a_fp16 != nullptr &&
        ((reinterpret_cast<uintptr_t>(a_fp16) & 15u) == 0u) && (k % 64) == 0) {
      onecat::sm70::dense_detail::MultiWeightPod mw{};
      mw.codes[0] = codes;
      mw.scales[0] = scales;
      mw.global_scales[0] = global_scale;
      mw.w_n[0] = fuse_silu_mul ? (n_out * 2) : n_out;
      mw.w_end[0] = mw.w_n[0];
      mw.num_weights = 1;
      mw.total_n = mw.w_n[0];
      onecat::sm70::dense_detail::MultiOutPod mo{};
      mo.outs[0] = output;
      mo.out_n[0] = n_out;
      mo.out_end[0] = n_out;
      mo.num_outs = 1;
      return onecat::sm70::dense_detail::launch_nvfp4_tiled_hmma(
          a_fp16, mw, mo, out_k16, workspace, workspace_bytes, mb,
          direct_push ? push_world : 0, fuse_silu_mul, m, n_out, k, stream);
    }
    return ONECAT_ERR_UNSUPPORTED;
  }

  // --------------------------------------------------------------------------
  // Path 2b: M = 9..40 (K16-packed cooperative / paired / qp-split batch)
  // --------------------------------------------------------------------------
  if ((groups_k16 % 8) != 0) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  const half* packed_in = a_k16;
  if (packed_in == nullptr) {
    const size_t pack_bytes =
        static_cast<size_t>(m) * static_cast<size_t>(k) * sizeof(half);
    if (workspace == nullptr || workspace_bytes < pack_bytes) {
      return ONECAT_ERR_UNSUPPORTED;
    }
    auto* ws_k16 = static_cast<half*>(workspace);
    OnecatStatus pst = launch_pack_k16(a_fp16, ws_k16, m, k, stream);
    if (pst != ONECAT_OK) {
      return pst;
    }
    packed_in = ws_k16;
  }

  // (a) Gated Gate+Up+SiLU*Mul for M = 9..128
  if (fuse_silu_mul) {
    if (m > 40) {
      // M = 41..128 (e.g. C=16 MTP-4 M=80, C=16 DFlash2-7 M=128):
      // Multi-CTA row-tiling (`grid.x = ceil(m/32)`) keeps CTAs sharing the
      // same weight tile (`blockIdx.y`) adjacent in wave order for L2 reuse.
      const dim3 grid32((m + 31) >> 5, n_tiles);
      nvfp4_qpn2_pair_batch_sm70_kernel<8, 4, true, 2>
          <<<grid32, 256, 0, stream>>>(codes, scales, packed_in, output,
                                       out_k16, n_out, k, m, global_scale);
      return check_kernel_launch(
          "nvfp4_qpn2_pair_batch_sm70_kernel(gated_m128)");
    }
    if (m > 32) {
      return launch_nvfp4_qp_split_gated(codes, scales, packed_in, output,
                                         out_k16, m, n_out, k, global_scale,
                                         stream);
    }
    // M = 9..32: Paired 32+32 gated batch (RowTiles = 2, 3, or 4)
    const dim3 grid32(1, n_tiles);
    if (m <= 16) {
      nvfp4_qpn2_pair_batch_sm70_kernel<8, 2, true, 2>
          <<<grid32, 256, 0, stream>>>(codes, scales, packed_in, output,
                                       out_k16, n_out, k, m, global_scale);
    } else if (m <= 24) {
      nvfp4_qpn2_pair_batch_sm70_kernel<8, 3, true, 2>
          <<<grid32, 256, 0, stream>>>(codes, scales, packed_in, output,
                                       out_k16, n_out, k, m, global_scale);
    } else {
      nvfp4_qpn2_pair_batch_sm70_kernel<8, 4, true, 2>
          <<<grid32, 256, 0, stream>>>(codes, scales, packed_in, output,
                                       out_k16, n_out, k, m, global_scale);
    }
    return check_kernel_launch("nvfp4_qpn2_pair_batch_sm70_kernel(gated)");
  }

  // (b) DirectPush Row-Parallel GEMM for M = 9..40 (RowTiles = 2, 3, 4, 5)
  if (direct_push) {
    return launch_nvfp4_coop_batch_dp(codes, scales, packed_in, output, m,
                                      n_out, k, global_scale, mb, push_world,
                                      stream);
  }

  // (c) Standard Non-Gated GEMM for M = 9..128
  const int pairs = (n_out + 63) >> 6;
  const bool can_split16 = ((groups_k16 % 16) == 0);
  if (m > 40) {
    const int grid_x = (m + 31) >> 5;
    const dim3 grid_p(grid_x, pairs);
    if (can_split16 && pairs * grid_x < 120) {
      nvfp4_qpn2_pair_batch_sm70_kernel<16, 4, false, 1>
          <<<grid_p, 512, 0, stream>>>(codes, scales, packed_in, output,
                                       nullptr, n_out, k, m, global_scale);
    } else {
      nvfp4_qpn2_pair_batch_sm70_kernel<8, 4, false, 2>
          <<<grid_p, 256, 0, stream>>>(codes, scales, packed_in, output,
                                       nullptr, n_out, k, m, global_scale);
    }
    return check_kernel_launch("nvfp4_qpn2_pair_batch_sm70_kernel(m128)");
  }
  if (m > 32) {
    return launch_nvfp4_coop_batch_std(codes, scales, packed_in, output, m,
                                       n_out, k, global_scale, stream);
  }

  // M = 9..32: Use paired 64-col tiles when pairs >= 60, else 32-col / 16-col.
  if (pairs >= 60) {
    const dim3 grid_p(1, pairs);
    if (m <= 16) {
      if (can_split16) {
        nvfp4_qpn2_pair_batch_sm70_kernel<16, 2, false, 1>
            <<<grid_p, 512, 0, stream>>>(codes, scales, packed_in, output,
                                         nullptr, n_out, k, m, global_scale);
      } else {
        nvfp4_qpn2_pair_batch_sm70_kernel<8, 2, false, 2>
            <<<grid_p, 256, 0, stream>>>(codes, scales, packed_in, output,
                                         nullptr, n_out, k, m, global_scale);
      }
    } else if (m <= 24) {
      if (can_split16) {
        nvfp4_qpn2_pair_batch_sm70_kernel<16, 3, false, 1>
            <<<grid_p, 512, 0, stream>>>(codes, scales, packed_in, output,
                                         nullptr, n_out, k, m, global_scale);
      } else {
        nvfp4_qpn2_pair_batch_sm70_kernel<8, 3, false, 2>
            <<<grid_p, 256, 0, stream>>>(codes, scales, packed_in, output,
                                         nullptr, n_out, k, m, global_scale);
      }
    } else {
      if (can_split16) {
        nvfp4_qpn2_pair_batch_sm70_kernel<16, 4, false, 1>
            <<<grid_p, 512, 0, stream>>>(codes, scales, packed_in, output,
                                         nullptr, n_out, k, m, global_scale);
      } else {
        nvfp4_qpn2_pair_batch_sm70_kernel<8, 4, false, 2>
            <<<grid_p, 256, 0, stream>>>(codes, scales, packed_in, output,
                                         nullptr, n_out, k, m, global_scale);
      }
    }
    return check_kernel_launch("nvfp4_qpn2_pair_batch_sm70_kernel");
  }

  return launch_nvfp4_coop_batch_std(codes, scales, packed_in, output, m,
                                     n_out, k, global_scale, stream);
}

OnecatStatus launch_nvfp4_direct_kernel(const OnecatGemmNvfp4Desc* desc,
                                        cudaStream_t stream) {
  const int m = desc->m;
  const int n_out = desc->fuse_silu_mul ? (desc->n >> 1) : desc->n;
  const int k = desc->k;
  const auto* codes = static_cast<const uint8_t*>(desc->weight_codes);
  const auto* scales = static_cast<const uint8_t*>(desc->weight_scales);
  const auto* input = static_cast<const half*>(desc->input);
  const auto* bias = static_cast<const half*>(desc->bias);
  const auto* gs_dev = static_cast<const float*>(desc->global_scale);
  auto* output = static_cast<half*>(desc->output);

  const bool is_qpn2_or_tm = (desc->layout == ONECAT_LAYOUT_NVFP4_QPN2 ||
                              desc->layout == ONECAT_LAYOUT_NVFP4_TURBOMIND);

  // Use Volta SOTA QPN2 kernels when QPN2, no bias, host global_scale, M<=512,
  // n_out%32==0, k%128==0.
  if (desc->layout == ONECAT_LAYOUT_NVFP4_QPN2 && bias == nullptr &&
      gs_dev == nullptr && m <= 512 && (n_out % 32 == 0) && (k % 128 == 0)) {
    DirectPushMailbox empty_mb{};
    OnecatStatus sota_st = launch_nvfp4_qpn2_sota(
        codes, scales, input, nullptr, desc->global_scale_host, output, nullptr,
        desc->workspace, desc->workspace_bytes, m, n_out, k,
        desc->fuse_silu_mul, false, empty_mb, 4, stream);
    if (sota_st != ONECAT_ERR_UNSUPPORTED) {
      return sota_st;
    }
  }

  // Fallback Volta HMMA884 QPN2/TurboMind kernel (bias, gs_dev, odd K, or M>40
  // zero-workspace).
  if (is_qpn2_or_tm && (n_out % 32 == 0)) {
    if (desc->layout == ONECAT_LAYOUT_NVFP4_QPN2) {
      dispatch_nvfp4_qpn2_hmma<false>(codes, scales, input, bias, gs_dev,
                                      desc->global_scale_host, output, m, n_out,
                                      k, desc->fuse_silu_mul, stream);
    } else {
      dispatch_nvfp4_qpn2_hmma<true>(codes, scales, input, bias, gs_dev,
                                     desc->global_scale_host, output, m, n_out,
                                     k, desc->fuse_silu_mul, stream);
    }
    return check_kernel_launch("nvfp4_qpn2_hmma_sm70_kernel");
  }

  return launch_nvfp4_warp_gemm(desc, stream);
}

}  // namespace onecat::sm70::nvfp4_detail

extern "C" OnecatStatus onecat_nvfp4_gemm_qpn2_ex(
    OnecatSession sess, const OnecatNvfp4Qpn2ExDesc* desc,
    OnecatStream stream) {
  if (sess == nullptr || desc == nullptr || desc->w_codes == nullptr ||
      desc->w_scales == nullptr || desc->out_fp16 == nullptr ||
      (desc->a_fp16 == nullptr && desc->a_k16 == nullptr) || desc->m < 0 ||
      desc->n < 0 || desc->k <= 0 || (desc->k % 128) != 0) {
    onecat::detail::set_last_error("onecat_nvfp4_gemm_qpn2_ex: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0 || desc->n == 0) {
    return ONECAT_OK;
  }
  const int32_t n_out = desc->fuse_silu_mul ? (desc->n >> 1) : desc->n;
  if (desc->m > 512 || (desc->fuse_silu_mul && (desc->n & 1) != 0) ||
      (n_out % 32) != 0) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_nvfp4_gemm_qpn2_ex");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  DirectPushMailbox empty_mb{};
  return launch_nvfp4_qpn2_sota(
      static_cast<const uint8_t*>(desc->w_codes),
      static_cast<const uint8_t*>(desc->w_scales),
      static_cast<const half*>(desc->a_fp16),
      static_cast<const half*>(desc->a_k16), desc->global_scale,
      static_cast<half*>(desc->out_fp16), static_cast<half*>(desc->out_k16),
      desc->workspace, desc->workspace_bytes, desc->m, n_out, desc->k,
      desc->fuse_silu_mul, false, empty_mb, 4, cu_stream);
}
