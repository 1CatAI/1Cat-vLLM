// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Internal SM70 NVFP4 QPN2 decode & Stream-K building blocks.
// Solely owned by nvfp4_qpn2_sota.cu and nvfp4_direct_push.cu.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.
#pragma once

#include "nvfp4_common.cuh"

namespace onecat::sm70::nvfp4_detail {

// ============================================================================
// 1-Ahead Software-Pipelined SM70 QPN2 HMMA884 K-Loop (M = 1..8, lmem == 0)
//
// Uses 1-ahead __ldcs(uint2) codes + __ldg(uint8_t) scales (caches 32B scale
// sectors in L1/TEX, keeps live regs <= 60 for 32 warps/SM, and eliminates
// 2-group drain stalls on short SplitK=16/20 loops; proven faster 5/5 shapes).
// ============================================================================

// 11-op PRMT-based exact E2M1x8 QPN2 dequant (bit-identical to
// dequant_e2m1x8_qpn2<true>, saves 4 ALU ops/8 weights on QP-Split TC16).
static __device__ __forceinline__ void dequant_e2m1x8_qpn2_prmt(
    uint32_t packed, half2 scale_h2, half2& out0, half2& out1, half2& out2,
    half2& out3) {
  const uint32_t t02 =
      ((packed << 4) & 0x80808080u) | ((packed << 1) & 0x0E0E0E0Eu);
  const uint32_t t13 =
      (packed & 0x80808080u) | ((packed >> 3) & 0x0E0E0E0Eu);
  const uint32_t v0 = __byte_perm(t02, 0u, 0x2404u);
  const uint32_t v1 = __byte_perm(t13, 0u, 0x2404u);
  const uint32_t v2 = __byte_perm(t02, 0u, 0x3414u);
  const uint32_t v3 = __byte_perm(t13, 0u, 0x3414u);
  out0 = __hmul2(*reinterpret_cast<const half2*>(&v0), scale_h2);
  out1 = __hmul2(*reinterpret_cast<const half2*>(&v1), scale_h2);
  out2 = __hmul2(*reinterpret_cast<const half2*>(&v2), scale_h2);
  out3 = __hmul2(*reinterpret_cast<const half2*>(&v3), scale_h2);
}

template <int TileCols, int KUnroll, bool UsePrmt = false>
static __device__ __forceinline__ void qpn2_hmma_kloop_m8(
    const uint2* code_ptr, const uint8_t* scale_ptr, const half* a_ptr,
    int n_groups, MmaAcc8& acc0, MmaAcc8& acc1) {
  (void)TileCols;
  auto compute_group = [&](uint2 q, uint8_t s) {
    const half2 sc7 = fp8_e4m3_to_half2_pow7_dup(s);
    half2 w0, w1, w2, w3;

    const uint4 a01 = __ldg(reinterpret_cast<const uint4*>(a_ptr));
    if constexpr (UsePrmt) {
      dequant_e2m1x8_qpn2_prmt(q.x, sc7, w0, w1, w2, w3);
    } else {
      dequant_e2m1x8_qpn2<true>(q.x, sc7, w0, w1, w2, w3);
    }
    acc0.mma(a01.x, a01.y, pack_h2_u32(w0), pack_h2_u32(w1));
    acc1.mma(a01.z, a01.w, pack_h2_u32(w2), pack_h2_u32(w3));

    const uint4 a23 = __ldg(reinterpret_cast<const uint4*>(a_ptr + 8));
    if constexpr (UsePrmt) {
      dequant_e2m1x8_qpn2_prmt(q.y, sc7, w0, w1, w2, w3);
    } else {
      dequant_e2m1x8_qpn2<true>(q.y, sc7, w0, w1, w2, w3);
    }
    acc0.mma(a23.x, a23.y, pack_h2_u32(w0), pack_h2_u32(w1));
    acc1.mma(a23.z, a23.w, pack_h2_u32(w2), pack_h2_u32(w3));

    a_ptr += 16;
  };

  if (n_groups >= 1) {
    uint2 q0 = __ldcs(code_ptr);
    uint8_t s0 = __ldg(scale_ptr);
    code_ptr += 32;
    scale_ptr += 32;
    const int body = n_groups - 1;
    constexpr int kUnroll = KUnroll;
#pragma unroll kUnroll
    for (int it = 0; it < body; ++it) {
      const uint2 q1 = __ldcs(code_ptr);
      const uint8_t s1 = __ldg(scale_ptr);
      code_ptr += 32;
      scale_ptr += 32;
      compute_group(q0, s0);
      q0 = q1;
      s0 = s1;
    }
    compute_group(q0, s0);
  }
}

// ============================================================================
// Single-Row (M == 1) Zero-Bank-Conflict SMEM Store & DirectPush Epilogue
// ============================================================================

// For M == 1, only row 0 of MmaAcc8 (lanes with (lane & 17) == 0, regs
// v0/v1/v4/v5) is needed -> 8x smaller SMEM, 0 bank conflicts, 100% bit-exact
// with M > 1 row 0 (identical HMMA884 FP32 accumulation).
template <int TileCols>
static __device__ __forceinline__ void qpn2_store_smem_row0(
    float* dst, const MmaAcc8& acc0, const MmaAcc8& acc1, int lane) {
  static_assert(TileCols == 16 || TileCols == 32);
  if ((lane & 17) == 0) {
    constexpr int kQuadsMask = (TileCols / 8) - 1;
    const int qp_col = (((lane >> 2) & 3) & kQuadsMask) * 8;
    const int c_base = qp_col + (((lane >> 1) & 1) << 1);
    dst[c_base + 0] = acc0.v0 + acc1.v0;
    dst[c_base + 1] = acc0.v1 + acc1.v1;
    dst[c_base + 4] = acc0.v4 + acc1.v4;
    dst[c_base + 5] = acc0.v5 + acc1.v5;
  }
}

// Warp-uniform escaped FP16 -> uint4 shuffle-pack & NVLink DirectPush store.
// Supports both TileCols == 32 (4 uint4/row) and TileCols == 16 (2 uint4/row).
// ALL 32 lanes of every participating warp execute __shfl_down_sync so odd M
// (e.g. M=1, 5) with TileCols == 16 (2 rows/warp) is 100% deadlock-free.
template <int TileCols, int PushWorld>
static __device__ __forceinline__ void dp_pack_and_push_warp(
    uint16_t bits, bool valid, int row, int out_tile, int lane_col, int n,
    uint32_t slot, const DirectPushMailbox& mb) {
  static_assert(TileCols == 16 || TileCols == 32);
  static_assert(PushWorld == 2 || PushWorld == 4);
  const unsigned hi = __shfl_down_sync(0xffffffffu, bits, 1);
  const unsigned w0 = static_cast<unsigned>(bits) | (hi << 16);
  const unsigned w1 = __shfl_down_sync(0xffffffffu, w0, 2);
  const unsigned w2 = __shfl_down_sync(0xffffffffu, w0, 4);
  const unsigned w3 = __shfl_down_sync(0xffffffffu, w0, 6);
  if (valid && (lane_col & 7) == 0) {
    const size_t pack = static_cast<size_t>(row) * (n >> 3) +
                        static_cast<size_t>(out_tile) * (TileCols >> 3) +
                        static_cast<size_t>(lane_col >> 3);
    const uint4 pack_v4 = make_uint4(w0, w1, w2, w3);
    uint4* const tx0 = (slot == 0u) ? mb.slot0[0] : mb.slot1[0];
    if constexpr (PushWorld == 4) {
      uint4* const tx1 = (slot == 0u) ? mb.slot0[1] : mb.slot1[1];
      uint4* const tx2 = (slot == 0u) ? mb.slot0[2] : mb.slot1[2];
      // Stagger peer write order across tiles and rows to saturate all 3
      // NVLink peer bridges concurrently (branchless ternary avoids stack
      // spills from runtime-indexing mb.slot0[]).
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

}  // namespace onecat::sm70::nvfp4_detail
