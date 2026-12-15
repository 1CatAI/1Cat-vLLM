// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.1.0 — L2 WNA16 (AWQ / GPTQ / W4A16 / W8A16) Coalesced Dequant,
// Prefill Tile-Dequant + cuBLASLt FP16 TensorCore GEMM & Unified Dispatcher.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "wna16_common.cuh"

namespace {

using onecat::sm70::align_up_size;
using onecat::sm70::ceil_div;
using onecat::sm70::check_cublas;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::MmaAcc8;
using onecat::sm70::silu_f32;
using onecat::sm70::wna16_detail::dequant_u4x8_qpn_to_h2;
using onecat::sm70::wna16_detail::dequant_u4x8_raw_to_h2;
using onecat::sm70::wna16_detail::dequant_u8x8_to_h2;
using onecat::sm70::wna16_detail::kZpFp16;
using onecat::sm70::wna16_detail::kZpPackedInt;
using onecat::sm70::wna16_detail::kZpSymmetric;
using onecat::sm70::wna16_detail::launch_dequant_wna16_slice;
using onecat::sm70::wna16_detail::launch_wna16_decode;
using onecat::sm70::wna16_detail::load_u2_safe;
using onecat::sm70::wna16_detail::load_u32_safe;
using onecat::sm70::wna16_detail::load_zp_qpn_f32;
using onecat::sm70::wna16_detail::load_zp_qpn_half;
using onecat::sm70::wna16_detail::load_zp_row_major_f32;
using onecat::sm70::wna16_detail::pack_dequant8_f32_to_u4;
using onecat::sm70::wna16_detail::pack_h2_u32;
using onecat::sm70::wna16_detail::qpn_word_index;
using onecat::sm70::wna16_detail::store_u4_safe;
using onecat::sm70::wna16_detail::wna16_validate_quant_params;
using onecat::sm70::wna16_detail::wna16_zp_mode;

// ============================================================================
// 1. Bit-Exact ROW_MAJOR / MARLIN -> FP16 Row-Slice Dequantizers
// ============================================================================

template <int Bits, int ZpMode>
__global__ __launch_bounds__(256, 2) void wna16_dequant_rowmajor_vec8_slice_kernel(
    const uint8_t* __restrict__ qweight, const half* __restrict__ scales,
    const void* __restrict__ qzeros, half* __restrict__ out_fp16, int n_offset,
    int n_count, int k, int kc_per_group, int num_groups) {
  constexpr bool kHasZp = (ZpMode != kZpSymmetric);
  const int k_chunks = k >> 3;
  const size_t total = static_cast<size_t>(n_count) * k_chunks;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const bool aligned16 =
      ((reinterpret_cast<uintptr_t>(out_fp16) & 15u) == 0u) && ((k & 7) == 0);
  const size_t row_w_bytes =
      (Bits == 4) ? static_cast<size_t>(k >> 1) : static_cast<size_t>(k);

  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int local_row = static_cast<int>(idx / static_cast<size_t>(k_chunks));
    const int kc =
        static_cast<int>(idx - static_cast<size_t>(local_row) * k_chunks);
    const int row = n_offset + local_row;
    const int g = kc / kc_per_group;

    const float sc = __half2float(
        __ldg(scales + static_cast<size_t>(row) * num_groups + g));
    const float zp =
        load_zp_row_major_f32<Bits, ZpMode>(qzeros, row, g, num_groups);

    half2 h01, h23, h45, h67;
    if constexpr (Bits == 4) {
      const uint32_t raw = load_u32_safe(
          qweight + static_cast<size_t>(row) * row_w_bytes +
          static_cast<size_t>(kc) * 4u);
      dequant_u4x8_raw_to_h2<!kHasZp>(raw, h01, h23, h45, h67);
    } else {
      const uint2 raw = load_u2_safe(
          qweight + static_cast<size_t>(row) * row_w_bytes +
          static_cast<size_t>(kc) * 8u);
      dequant_u8x8_to_h2<!kHasZp>(raw, h01, h23, h45, h67);
    }

    const uint4 out_v =
        pack_dequant8_f32_to_u4<kHasZp>(h01, h23, h45, h67, sc, zp);
    store_u4_safe(out_fp16 + static_cast<size_t>(local_row) * k + (kc << 3),
                  out_v, aligned16);
  }
}

template <int Bits, int ZpMode>
__global__ __launch_bounds__(256, 2) void wna16_dequant_rowmajor_scalar_slice_kernel(
    const uint8_t* __restrict__ qweight, const half* __restrict__ scales,
    const void* __restrict__ qzeros, half* __restrict__ out_fp16, int n_offset,
    int n_count, int k, int eff_group, int num_groups) {
  const size_t total = static_cast<size_t>(n_count) * k;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const size_t row_w_bytes =
      (Bits == 4) ? static_cast<size_t>(k >> 1) : static_cast<size_t>(k);

  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int local_row = static_cast<int>(idx / static_cast<size_t>(k));
    const int col_k =
        static_cast<int>(idx - static_cast<size_t>(local_row) * k);
    const int row = n_offset + local_row;
    const int g = col_k / eff_group;

    const float sc = __half2float(
        __ldg(scales + static_cast<size_t>(row) * num_groups + g));
    const float zp =
        load_zp_row_major_f32<Bits, ZpMode>(qzeros, row, g, num_groups);

    float q_f = 0.0f;
    if constexpr (Bits == 4) {
      const uint8_t b =
          __ldg(qweight + static_cast<size_t>(row) * row_w_bytes + (col_k >> 1));
      const uint32_t nib = (col_k & 1) ? ((b >> 4) & 0x0Fu) : (b & 0x0Fu);
      q_f = static_cast<float>(nib);
    } else {
      q_f = static_cast<float>(
          __ldg(qweight + static_cast<size_t>(row) * row_w_bytes + col_k));
    }
    out_fp16[idx] = __float2half_rn(sc * (q_f - zp));
  }
}

// ============================================================================
// 2. Coalesced SMEM-Staged AWQ_QPN -> FP16 Row-Slice Dequantizers
//    - Bit-exact with ROW_MAJOR (uses identical FP32 scale*(q-z) -> half_rn).
//    - Handles N % 32 != 0 tail strips cleanly with zero OOB accesses.
// ============================================================================

template <int Bits, int ZpMode>
__global__ __launch_bounds__(128, 4) void wna16_dequant_qpn_slice_kernel(
    const void* __restrict__ qweight, const half* __restrict__ scales,
    const void* __restrict__ qzeros, half* __restrict__ out_fp16, int n_total,
    int n_offset, int n_count, int k, int kc_per_group) {
  constexpr bool kHasZp = (ZpMode != kZpSymmetric);
  __shared__ uint4 smem[32][4];

  const int k_chunks = k >> 3;
  const int local_tile = static_cast<int>(blockIdx.y);
  const int tile = (n_offset >> 5) + local_tile;
  const int tile_start = tile << 5;
  const int tile_rows =
      (tile_start + 32 <= n_total) ? 32 : (n_total - tile_start);
  const int kc_base = static_cast<int>(blockIdx.x) * 4;

  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int kc = kc_base + warp;

  // Phase 1: Coalesced AWQ_QPN loads along N -> swizzled SMEM (2 KiB).
  if (kc < k_chunks && lane < tile_rows) {
    const int global_row = tile_start + lane;
    const int g = kc / kc_per_group;
    const float sc = __half2float(
        __ldg(scales + static_cast<size_t>(g) * n_total + global_row));
    const float zp =
        load_zp_qpn_f32<Bits, ZpMode>(qzeros, global_row, g, n_total);
    const size_t q_idx =
        static_cast<size_t>(tile_start) * static_cast<size_t>(k_chunks) +
        static_cast<size_t>(kc) * static_cast<size_t>(tile_rows) +
        static_cast<size_t>(lane);

    half2 h01, h23, h45, h67;
    if constexpr (Bits == 4) {
      const uint32_t qw = __ldcs(static_cast<const uint32_t*>(qweight) + q_idx);
      dequant_u4x8_qpn_to_h2<!kHasZp>(qw, h01, h23, h45, h67);
    } else {
      const uint2 qw = __ldcs(static_cast<const uint2*>(qweight) + q_idx);
      dequant_u8x8_to_h2<!kHasZp>(qw, h01, h23, h45, h67);
    }
    smem[lane][warp ^ (lane & 3)] =
        pack_dequant8_f32_to_u4<kHasZp>(h01, h23, h45, h67, sc, zp);
  }
  __syncthreads();

  // Phase 2: Coalesced 128-bit (`uint4`) row-major stores along K (4 threads/row).
  const int r = static_cast<int>(threadIdx.x) >> 2;
  const int c = static_cast<int>(threadIdx.x) & 3;
  const int local_row = local_tile * 32 + r;
  const int dst_kc = kc_base + c;
  if (local_row < n_count && dst_kc < k_chunks) {
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(out_fp16) & 15u) == 0u);
    const uint4 val = smem[r][c ^ (r & 3)];
    store_u4_safe(out_fp16 + static_cast<size_t>(local_row) * k + (dst_kc << 3),
                  val, aligned16);
  }
}

// General AWQ_QPN dequantizer for unaligned n_offset % 32 != 0 or odd group_size.
template <int Bits, int ZpMode>
__global__ __launch_bounds__(256, 2) void wna16_dequant_qpn_general_slice_kernel(
    const void* __restrict__ qweight, const half* __restrict__ scales,
    const void* __restrict__ qzeros, half* __restrict__ out_fp16, int n_total,
    int n_offset, int n_count, int k, int eff_group) {
  constexpr bool kHasZp = (ZpMode != kZpSymmetric);
  const int k_chunks = k >> 3;
  const size_t total = static_cast<size_t>(n_count) * k_chunks;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const bool aligned16 =
      ((reinterpret_cast<uintptr_t>(out_fp16) & 15u) == 0u);

  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int local_row = static_cast<int>(idx / static_cast<size_t>(k_chunks));
    const int kc =
        static_cast<int>(idx - static_cast<size_t>(local_row) * k_chunks);
    const int global_row = n_offset + local_row;
    const size_t q_idx = qpn_word_index(global_row, kc, n_total, k_chunks);

    half2 h01, h23, h45, h67;
    if constexpr (Bits == 4) {
      const uint32_t qw = __ldcs(static_cast<const uint32_t*>(qweight) + q_idx);
      dequant_u4x8_qpn_to_h2<!kHasZp>(qw, h01, h23, h45, h67);
    } else {
      const uint2 qw = __ldcs(static_cast<const uint2*>(qweight) + q_idx);
      dequant_u8x8_to_h2<!kHasZp>(qw, h01, h23, h45, h67);
    }

    half* dst = out_fp16 + static_cast<size_t>(local_row) * k + (kc << 3);
    if ((eff_group & 7) == 0) {
      const int g = (kc << 3) / eff_group;
      const float sc = __half2float(
          __ldg(scales + static_cast<size_t>(g) * n_total + global_row));
      const float zp =
          load_zp_qpn_f32<Bits, ZpMode>(qzeros, global_row, g, n_total);
      store_u4_safe(dst, pack_dequant8_f32_to_u4<kHasZp>(h01, h23, h45, h67, sc, zp),
                    aligned16);
    } else {
      const float2 w01 = __half22float2(h01);
      const float2 w23 = __half22float2(h23);
      const float2 w45 = __half22float2(h45);
      const float2 w67 = __half22float2(h67);
      const int k_base = kc << 3;
      auto deq1 = [&](float qv, int ki) -> half {
        const int g = ki / eff_group;
        const float sc = __half2float(
            __ldg(scales + static_cast<size_t>(g) * n_total + global_row));
        if constexpr (kHasZp) {
          const float zp =
              load_zp_qpn_f32<Bits, ZpMode>(qzeros, global_row, g, n_total);
          return __float2half_rn(sc * (qv - zp));
        }
        return __float2half_rn(sc * qv);
      };
      dst[0] = deq1(w01.x, k_base + 0);
      dst[1] = deq1(w01.y, k_base + 1);
      dst[2] = deq1(w23.x, k_base + 2);
      dst[3] = deq1(w23.y, k_base + 3);
      dst[4] = deq1(w45.x, k_base + 4);
      dst[5] = deq1(w45.y, k_base + 5);
      dst[6] = deq1(w67.x, k_base + 6);
      dst[7] = deq1(w67.y, k_base + 7);
    }
  }
}

// ============================================================================
// 2b. Small-Batch (2 <= M <= 32) Register-Dequant Volta HMMA.884 Marlin Kernel
//     - TileN = 8 (512 CTAs @ N=4096 -> 6.4 CTAs/SM, 91.4% wave efficiency).
//     - TileK = 32 across 4 quadpairs/warp x 4 warps/CTA (16 K-slices/CTA).
//     - Zero-bank-conflict XOR-swizzled double-buffered SMEM `A` per warp
//       (only __syncwarp() in K-loop; zero __syncthreads() until epilogue).
//     - Fused register bitfield unpack + scale/zp FP16 dequant directly into
//       HMMA.884 B registers (zero intermediate FP16 global/SMEM weight copy).
//     - Optional adaptive Grid Split-K (`grid.z > 1`) for small N <= 2048.
// ============================================================================

template <int Bits>
struct Wna16WordType;

template <>
struct Wna16WordType<4> {
  using Type = uint32_t;
};

template <>
struct Wna16WordType<8> {
  using Type = uint2;
};

template <int Bits, int ZpMode>
struct Wna16RawWord {
  using Type = typename Wna16WordType<Bits>::Type;

  static __device__ __forceinline__ Type load(const void* __restrict__ qw,
                                              size_t idx) {
    return __ldcs(static_cast<const Type*>(qw) + idx);
  }

  static __device__ __forceinline__ void dequant_to_mma_b(
      Type raw, half2 sc_h2, half2 zp_h2, uint32_t& w0, uint32_t& w1,
      uint32_t& w2, uint32_t& w3) {
    constexpr bool kHasZp = (ZpMode != kZpSymmetric);
    half2 h0, h1, h2, h3;
    if constexpr (Bits == 4) {
      dequant_u4x8_qpn_to_h2<!kHasZp>(raw, h0, h1, h2, h3);
    } else {
      dequant_u8x8_to_h2<!kHasZp>(raw, h0, h1, h2, h3);
    }
    if constexpr (kHasZp) {
      h0 = __hmul2(__hsub2(h0, zp_h2), sc_h2);
      h1 = __hmul2(__hsub2(h1, zp_h2), sc_h2);
      h2 = __hmul2(__hsub2(h2, zp_h2), sc_h2);
      h3 = __hmul2(__hsub2(h3, zp_h2), sc_h2);
    } else {
      h0 = __hmul2(h0, sc_h2);
      h1 = __hmul2(h1, sc_h2);
      h2 = __hmul2(h2, sc_h2);
      h3 = __hmul2(h3, sc_h2);
    }
    w0 = pack_h2_u32(h0);
    w1 = pack_h2_u32(h1);
    w2 = pack_h2_u32(h2);
    w3 = pack_h2_u32(h3);
  }
};

template <int Bits, int ZpMode, bool FuseSiluMul, int RowTiles,
          bool UseGridSplitK>
__global__ __launch_bounds__(128, 4)
void wna16_marlin_hmma884_kernel(
    const half* __restrict__ input, const void* __restrict__ qweight,
    const half* __restrict__ scales, const void* __restrict__ qzeros,
    const half* __restrict__ bias, half* __restrict__ output,
    float* __restrict__ partials_f32, int m, int n_total, int n_out, int k,
    int stages_per_group) {
  static_assert(RowTiles == 1 || RowTiles == 2 || RowTiles == 4,
                "RowTiles must be 1, 2, or 4");
  static_assert(!(FuseSiluMul && RowTiles == 4),
                "FuseSiluMul uses RowTiles <= 2 for <= 80 regs");
  constexpr int kWarps = 4;
  constexpr bool kHasZp = (ZpMode != kZpSymmetric);
  using RawW = Wna16RawWord<Bits, ZpMode>;
  using WordT = typename RawW::Type;

  union SmemBuf {
    uint4 a[kWarps][2][RowTiles * 8][4];
    float c[kWarps][256];
  };
  __shared__ SmemBuf smem;

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int qp = (lane >> 2) & 3;
  const int local_id = (lane & 3) + ((lane & 16) ? 4 : 0);  // 0..7
  const int ld_r = lane >> 2;                               // 0..7
  const int ld_q = lane & 3;                                // 0..3
  const int ld_swz = ld_q ^ (ld_r & 3);
  const int rd_swz = qp ^ (local_id & 3);

  const int out_tile = static_cast<int>(blockIdx.x);
  const int col_base_g = out_tile * 8;
  const int qpn_tile_g = col_base_g >> 5;
  const int col_in32_g = (col_base_g & 31) + local_id;
  const int row_n_g = col_base_g + local_id;

  const int col_base_u = FuseSiluMul ? (n_out + col_base_g) : 0;
  const int qpn_tile_u = col_base_u >> 5;
  const int col_in32_u = (col_base_u & 31) + local_id;
  const int row_n_u = col_base_u + local_id;
  (void)qpn_tile_u;
  (void)col_in32_u;
  (void)row_n_u;

  const int row_base = static_cast<int>(blockIdx.y) * (RowTiles * 8);
  const int split_id = UseGridSplitK ? static_cast<int>(blockIdx.z) : 0;
  const int split_k = UseGridSplitK ? static_cast<int>(gridDim.z) : 1;

  const int k_chunks = k >> 3;
  const int total_stages = k >> 5;
  const int total_slices = split_k * kWarps;
  const int global_slice = split_id * kWarps + warp;
  const int st_begin = (global_slice * total_stages) / total_slices;
  const int st_end = ((global_slice + 1) * total_stages) / total_slices;

  const auto* a_u4 = reinterpret_cast<const uint4*>(input);
  const uint32_t a_off0 =
      static_cast<uint32_t>((row_base + ld_r < m) ? (row_base + ld_r) : 0) *
      static_cast<uint32_t>(k_chunks);
  const uint32_t a_off1 =
      (RowTiles >= 2)
          ? static_cast<uint32_t>(
                (row_base + 8 + ld_r < m) ? (row_base + 8 + ld_r) : 0) *
                static_cast<uint32_t>(k_chunks)
          : 0u;
  const uint32_t a_off2 =
      (RowTiles >= 4)
          ? static_cast<uint32_t>(
                (row_base + 16 + ld_r < m) ? (row_base + 16 + ld_r) : 0) *
                static_cast<uint32_t>(k_chunks)
          : 0u;
  const uint32_t a_off3 =
      (RowTiles >= 4)
          ? static_cast<uint32_t>(
                (row_base + 24 + ld_r < m) ? (row_base + 24 + ld_r) : 0) *
                static_cast<uint32_t>(k_chunks)
          : 0u;

  (void)a_off1;
  (void)a_off2;
  (void)a_off3;

  auto load_a_stage = [&](int st, int buf_idx) {
    const uint32_t kc_ld = static_cast<uint32_t>(st * 4 + ld_q);
    smem.a[warp][buf_idx][ld_r][ld_swz] = __ldg(a_u4 + a_off0 + kc_ld);
    if constexpr (RowTiles >= 2) {
      smem.a[warp][buf_idx][8 + ld_r][ld_swz] = __ldg(a_u4 + a_off1 + kc_ld);
    }
    if constexpr (RowTiles >= 4) {
      smem.a[warp][buf_idx][16 + ld_r][ld_swz] = __ldg(a_u4 + a_off2 + kc_ld);
      smem.a[warp][buf_idx][24 + ld_r][ld_swz] = __ldg(a_u4 + a_off3 + kc_ld);
    }
  };

  // Explicit scalar MmaAcc8 registers (zero arrays -> guaranteed lmem == 0).
  // For (!FuseSiluMul && RowTiles == 1), acc_g0 and acc_g1 are dual independent
  // accumulators hiding the 8-cycle Volta HMMA.884 RAW latency.
  MmaAcc8 acc_g0, acc_g1, acc_g2, acc_g3;
  acc_g0.zero();
  if constexpr (!FuseSiluMul || RowTiles >= 2) acc_g1.zero();
  if constexpr (!FuseSiluMul && RowTiles >= 4) {
    acc_g2.zero();
    acc_g3.zero();
  }
  MmaAcc8 acc_u0, acc_u1;
  if constexpr (FuseSiluMul) {
    acc_u0.zero();
    if constexpr (RowTiles >= 2) acc_u1.zero();
  }

  if (st_begin < st_end) {
    size_t qw_idx_g = (static_cast<size_t>(qpn_tile_g) * k_chunks +
                       static_cast<size_t>(st_begin * 4 + qp)) *
                          32u +
                      static_cast<size_t>(col_in32_g);
    size_t qw_idx_u = 0u;
    if constexpr (FuseSiluMul) {
      qw_idx_u = (static_cast<size_t>(qpn_tile_u) * k_chunks +
                  static_cast<size_t>(st_begin * 4 + qp)) *
                     32u +
                 static_cast<size_t>(col_in32_u);
    }

    int g = st_begin / stages_per_group;
    int rem = stages_per_group - (st_begin - g * stages_per_group);
    const uint32_t zero_u32 = 0u;
    auto load_sc_zp = [&](int grp, int row_n, half2& sc_out, half2& zp_out) {
      const half sc_h =
          __ldg(scales + static_cast<size_t>(grp) * n_total + row_n);
      sc_out = __halves2half2(sc_h, sc_h);
      if constexpr (kHasZp) {
        const half zp_h =
            load_zp_qpn_half<Bits, ZpMode>(qzeros, row_n, grp, n_total);
        zp_out = __halves2half2(zp_h, zp_h);
      } else {
        zp_out = *reinterpret_cast<const half2*>(&zero_u32);
      }
    };

    half2 sc_g, zp_g, sc_u, zp_u;
    load_sc_zp(g, row_n_g, sc_g, zp_g);
    sc_u = sc_g;
    zp_u = zp_g;
    if constexpr (FuseSiluMul) load_sc_zp(g, row_n_u, sc_u, zp_u);

    load_a_stage(st_begin, 0);
    WordT qw_g_cur = RawW::load(qweight, qw_idx_g);
    WordT qw_u_cur{};
    if constexpr (FuseSiluMul) qw_u_cur = RawW::load(qweight, qw_idx_u);
    __syncwarp();

    int buf = 0;
    for (int st = st_begin; st < st_end; ++st) {
      if (rem == 0) {
        ++g;
        rem = stages_per_group;
        load_sc_zp(g, row_n_g, sc_g, zp_g);
        if constexpr (FuseSiluMul) load_sc_zp(g, row_n_u, sc_u, zp_u);
      }
      --rem;

      const bool has_next = (st + 1 < st_end);
      WordT qw_g_nxt{};
      WordT qw_u_nxt{};
      if (has_next) {
        load_a_stage(st + 1, buf ^ 1);
        qw_g_nxt = RawW::load(qweight, qw_idx_g + 128u);
        if constexpr (FuseSiluMul) {
          qw_u_nxt = RawW::load(qweight, qw_idx_u + 128u);
        }
      }

      uint32_t w0, w1, w2, w3;
      RawW::dequant_to_mma_b(qw_g_cur, sc_g, zp_g, w0, w1, w2, w3);

      if constexpr (!FuseSiluMul && RowTiles == 1) {
        const uint4 a0 = smem.a[warp][buf][local_id][rd_swz];
        acc_g0.mma(a0.x, a0.y, w0, w1);
        acc_g1.mma(a0.z, a0.w, w2, w3);
      } else if constexpr (!FuseSiluMul && RowTiles == 2) {
        const uint4 a0 = smem.a[warp][buf][local_id][rd_swz];
        const uint4 a1 = smem.a[warp][buf][8 + local_id][rd_swz];
        acc_g0.mma(a0.x, a0.y, w0, w1);
        acc_g1.mma(a1.x, a1.y, w0, w1);
        acc_g0.mma(a0.z, a0.w, w2, w3);
        acc_g1.mma(a1.z, a1.w, w2, w3);
      } else if constexpr (!FuseSiluMul && RowTiles == 4) {
        const uint4 a0 = smem.a[warp][buf][local_id][rd_swz];
        const uint4 a1 = smem.a[warp][buf][8 + local_id][rd_swz];
        acc_g0.mma(a0.x, a0.y, w0, w1);
        acc_g1.mma(a1.x, a1.y, w0, w1);
        acc_g0.mma(a0.z, a0.w, w2, w3);
        acc_g1.mma(a1.z, a1.w, w2, w3);
        const uint4 a2 = smem.a[warp][buf][16 + local_id][rd_swz];
        const uint4 a3 = smem.a[warp][buf][24 + local_id][rd_swz];
        acc_g2.mma(a2.x, a2.y, w0, w1);
        acc_g3.mma(a3.x, a3.y, w0, w1);
        acc_g2.mma(a2.z, a2.w, w2, w3);
        acc_g3.mma(a3.z, a3.w, w2, w3);
      } else if constexpr (FuseSiluMul && RowTiles == 1) {
        uint32_t u0, u1, u2, u3;
        RawW::dequant_to_mma_b(qw_u_cur, sc_u, zp_u, u0, u1, u2, u3);
        const uint4 a0 = smem.a[warp][buf][local_id][rd_swz];
        acc_g0.mma(a0.x, a0.y, w0, w1);
        acc_u0.mma(a0.x, a0.y, u0, u1);
        acc_g0.mma(a0.z, a0.w, w2, w3);
        acc_u0.mma(a0.z, a0.w, u2, u3);
      } else {
        // FuseSiluMul && RowTiles == 2
        const uint4 a0 = smem.a[warp][buf][local_id][rd_swz];
        const uint4 a1 = smem.a[warp][buf][8 + local_id][rd_swz];
        acc_g0.mma(a0.x, a0.y, w0, w1);
        acc_g1.mma(a1.x, a1.y, w0, w1);
        acc_g0.mma(a0.z, a0.w, w2, w3);
        acc_g1.mma(a1.z, a1.w, w2, w3);
        uint32_t u0, u1, u2, u3;
        RawW::dequant_to_mma_b(qw_u_cur, sc_u, zp_u, u0, u1, u2, u3);
        acc_u0.mma(a0.x, a0.y, u0, u1);
        acc_u1.mma(a1.x, a1.y, u0, u1);
        acc_u0.mma(a0.z, a0.w, u2, u3);
        acc_u1.mma(a1.z, a1.w, u2, u3);
      }

      if (has_next) {
        qw_g_cur = qw_g_nxt;
        qw_idx_g += 128u;
        if constexpr (FuseSiluMul) {
          qw_u_cur = qw_u_nxt;
          qw_idx_u += 128u;
        }
        buf ^= 1;
        __syncwarp();
      }
    }
  }

  if constexpr (!FuseSiluMul && RowTiles == 1) {
    acc_g0.add(acc_g1);
  }

  // Ensure all warps have finished reading smem.a before reusing smem.c union.
  __syncthreads();

  const int tid = static_cast<int>(threadIdx.x);
  const int r8 = tid >> 3;
  const int c8 = tid & 7;
  const size_t split_plane = static_cast<size_t>(m) * static_cast<size_t>(n_out);

  auto reduce_one_acc = [&](const MmaAcc8& acc) -> float {
    acc.store_smem(smem.c[warp], 0, 32, lane);
    __syncthreads();
    float sum = 0.0f;
    if (tid < 64) {
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        const float* p = smem.c[w] + r8 * 32 + c8;
        sum += p[0] + p[8] + p[16] + p[24];
      }
    }
    __syncthreads();
    return sum;
  };

  auto emit_row_tile = [&](float vg, float vu, int r_off) {
    if (tid < 64) {
      const int out_r = row_base + r_off + r8;
      if (out_r < m) {
        const int col = col_base_g + c8;
        const size_t elem_idx = static_cast<size_t>(out_r) * n_out + col;
        if constexpr (UseGridSplitK) {
          partials_f32[static_cast<size_t>(split_id) * split_plane + elem_idx] =
              vg;
          if constexpr (FuseSiluMul) {
            partials_f32[static_cast<size_t>(split_k + split_id) * split_plane +
                         elem_idx] = vu;
          }
        } else {
          if (bias != nullptr) {
            vg += __half2float(__ldg(bias + col));
            if constexpr (FuseSiluMul) {
              vu += __half2float(__ldg(bias + n_out + col));
            }
          }
          output[elem_idx] =
              __float2half_rn(FuseSiluMul ? (silu_f32(vg) * vu) : vg);
        }
      }
    }
  };

  {
    const float vg0 = reduce_one_acc(acc_g0);
    float vu0 = 0.0f;
    if constexpr (FuseSiluMul) {
      vu0 = reduce_one_acc(acc_u0);
    }
    emit_row_tile(vg0, vu0, 0);
  }
  if constexpr (RowTiles >= 2) {
    const float vg1 = reduce_one_acc(acc_g1);
    float vu1 = 0.0f;
    if constexpr (FuseSiluMul) {
      vu1 = reduce_one_acc(acc_u1);
    }
    emit_row_tile(vg1, vu1, 8);
  }
  if constexpr (!FuseSiluMul && RowTiles >= 4) {
    emit_row_tile(reduce_one_acc(acc_g2), 0.0f, 16);
    emit_row_tile(reduce_one_acc(acc_g3), 0.0f, 24);
  }
}

template <bool FuseSiluMul>
__global__ __launch_bounds__(256, 4) void wna16_marlin_splitk_reduce_kernel(
    const float* __restrict__ partials_f32, const half* __restrict__ bias,
    half* __restrict__ output, int m, int n_out, int split_k) {
  const size_t total = static_cast<size_t>(m) * static_cast<size_t>(n_out);
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int col = static_cast<int>(idx % static_cast<size_t>(n_out));
    float vg = 0.0f;
    float vu = 0.0f;
    for (int s = 0; s < split_k; ++s) {
      vg += partials_f32[static_cast<size_t>(s) * total + idx];
      if constexpr (FuseSiluMul) {
        vu += partials_f32[static_cast<size_t>(split_k + s) * total + idx];
      }
    }
    if (bias != nullptr) {
      vg += __half2float(__ldg(bias + col));
      if constexpr (FuseSiluMul) {
        vu += __half2float(__ldg(bias + n_out + col));
      }
    }
    output[idx] = __float2half_rn(FuseSiluMul ? (silu_f32(vg) * vu) : vg);
  }
}

template <int Bits, int ZpMode, bool FuseSiluMul, int RowTiles>
OnecatStatus launch_marlin_hmma_tile(const OnecatGemmWna16Desc* desc,
                                     int n_out, int stages_per_group,
                                     int split_k, float* partials_f32,
                                     cudaStream_t cu_stream) {
  const auto* in_h = static_cast<const half*>(desc->input);
  const auto* sc_h = static_cast<const half*>(desc->scales);
  const auto* b_h = static_cast<const half*>(desc->bias);
  auto* out_h = static_cast<half*>(desc->output);
  const dim3 grid(n_out >> 3, ceil_div(desc->m, RowTiles * 8), split_k);
  if (split_k <= 1) {
    wna16_marlin_hmma884_kernel<Bits, ZpMode, FuseSiluMul, RowTiles, false>
        <<<grid, 128, 0, cu_stream>>>(in_h, desc->qweight, sc_h, desc->qzeros,
                                      b_h, out_h, nullptr, desc->m, desc->n,
                                      n_out, desc->k, stages_per_group);
    return check_kernel_launch("wna16_marlin_hmma884_kernel");
  }
  wna16_marlin_hmma884_kernel<Bits, ZpMode, FuseSiluMul, RowTiles, true>
      <<<grid, 128, 0, cu_stream>>>(in_h, desc->qweight, sc_h, desc->qzeros,
                                    b_h, out_h, partials_f32, desc->m, desc->n,
                                    n_out, desc->k, stages_per_group);
  OnecatStatus st = check_kernel_launch("wna16_marlin_hmma884_kernel");
  if (st != ONECAT_OK) return st;
  const size_t total = static_cast<size_t>(desc->m) * static_cast<size_t>(n_out);
  const int blocks =
      static_cast<int>(std::min<size_t>(ceil_div<size_t>(total, 256u), 65535u));
  wna16_marlin_splitk_reduce_kernel<FuseSiluMul>
      <<<blocks, 256, 0, cu_stream>>>(partials_f32, b_h, out_h, desc->m, n_out,
                                      split_k);
  return check_kernel_launch("wna16_marlin_splitk_reduce_kernel");
}

template <int Bits, int ZpMode, bool FuseSiluMul>
OnecatStatus dispatch_marlin_hmma_typed(OnecatSession sess,
                                        const OnecatGemmWna16Desc* desc,
                                        int eff_group, cudaStream_t cu_stream) {
  const int n_out = FuseSiluMul ? (desc->n >> 1) : desc->n;
  const int stages_per_group = eff_group >> 5;
  const int total_stages = desc->k >> 5;
  const int row_tiles =
      (desc->m <= 8) ? 1 : ((desc->m <= 16 || FuseSiluMul) ? 2 : 4);
  const int base_ctas = (n_out >> 3) * ceil_div(desc->m, row_tiles * 8);

  // Adaptive Grid Split-K when N is small (base_ctas < 256) and K has enough
  // stages; single-pass (split_k = 1) at N >= 2048 avoids 2nd launch overhead.
  int split_k = 1;
  void* scratch = desc->workspace;
  size_t scratch_cap = desc->workspace_bytes;
  if (base_ctas < 256 && total_stages >= 16) {
    if (scratch == nullptr) {
      cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
      if (cudaStreamIsCapturing(cu_stream, &cap_status) == cudaSuccess &&
          cap_status == cudaStreamCaptureStatusNone) {
        size_t sess_ws_bytes = 0;
        void* sess_ws = onecat::detail::unwrap_cublas_ws(sess, &sess_ws_bytes);
        if (sess_ws != nullptr && sess_ws_bytes > 0) {
          scratch = sess_ws;
          scratch_cap = sess_ws_bytes;
        }
      }
    }
    const int desired = ceil_div(256, base_ctas);
    const int max_by_k = std::min<int>(4, total_stages / 8);
    split_k = std::max<int>(1, std::min<int>(desired, max_by_k));
    const size_t need = static_cast<size_t>(split_k) *
                        (FuseSiluMul ? 2u : 1u) * static_cast<size_t>(desc->m) *
                        static_cast<size_t>(n_out) * sizeof(float);
    if (scratch == nullptr || scratch_cap < need) split_k = 1;
  }

  auto* partials = static_cast<float*>(scratch);
  if (row_tiles == 1) {
    return launch_marlin_hmma_tile<Bits, ZpMode, FuseSiluMul, 1>(
        desc, n_out, stages_per_group, split_k, partials, cu_stream);
  }
  if constexpr (!FuseSiluMul) {
    if (row_tiles == 4) {
      return launch_marlin_hmma_tile<Bits, ZpMode, false, 4>(
          desc, n_out, stages_per_group, split_k, partials, cu_stream);
    }
  }
  return launch_marlin_hmma_tile<Bits, ZpMode, FuseSiluMul, 2>(
      desc, n_out, stages_per_group, split_k, partials, cu_stream);
}

template <int Bits, int ZpMode>
OnecatStatus dispatch_marlin_hmma_fuse(OnecatSession sess,
                                       const OnecatGemmWna16Desc* desc,
                                       int eff_group, cudaStream_t cu_stream) {
  if (desc->fuse_silu_mul) {
    return dispatch_marlin_hmma_typed<Bits, ZpMode, true>(sess, desc, eff_group,
                                                          cu_stream);
  }
  return dispatch_marlin_hmma_typed<Bits, ZpMode, false>(sess, desc, eff_group,
                                                         cu_stream);
}

OnecatStatus launch_wna16_marlin_hmma(OnecatSession sess,
                                      const OnecatGemmWna16Desc* desc,
                                      int32_t eff_group, cudaStream_t cu_stream,
                                      bool* out_handled) {
  const int n_out = desc->fuse_silu_mul ? (desc->n >> 1) : desc->n;
  const bool eligible =
      (desc->layout == ONECAT_LAYOUT_AWQ_QPN) && (desc->m >= 2) &&
      (desc->m <= 32) && ((n_out & 31) == 0) && ((desc->k & 31) == 0) &&
      ((eff_group & 31) == 0) &&
      ((reinterpret_cast<uintptr_t>(desc->input) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->qweight) & 7u) == 0u);
  if (!eligible) {
    *out_handled = false;
    return ONECAT_OK;
  }
  *out_handled = true;
  const int zp_mode =
      wna16_zp_mode(desc->has_zero_point, desc->zeros_are_fp16, desc->qzeros);
  if (desc->bits == 4) {
    if (zp_mode == kZpSymmetric) {
      return dispatch_marlin_hmma_fuse<4, kZpSymmetric>(sess, desc, eff_group,
                                                        cu_stream);
    }
    if (zp_mode == kZpPackedInt) {
      return dispatch_marlin_hmma_fuse<4, kZpPackedInt>(sess, desc, eff_group,
                                                        cu_stream);
    }
    return dispatch_marlin_hmma_fuse<4, kZpFp16>(sess, desc, eff_group,
                                                 cu_stream);
  }
  if (zp_mode == kZpSymmetric) {
    return dispatch_marlin_hmma_fuse<8, kZpSymmetric>(sess, desc, eff_group,
                                                      cu_stream);
  }
  if (zp_mode == kZpPackedInt) {
    return dispatch_marlin_hmma_fuse<8, kZpPackedInt>(sess, desc, eff_group,
                                                      cu_stream);
  }
  return dispatch_marlin_hmma_fuse<8, kZpFp16>(sess, desc, eff_group,
                                               cu_stream);
}

// ============================================================================
// 3. Prefill Epilogue Kernels (Bias Add & Fused SwiGLU)
// ============================================================================

__global__ __launch_bounds__(256, 2) void wna16_add_bias_slice_kernel(
    half* __restrict__ out, const half* __restrict__ bias, int m, int n_total,
    int n_offset, int n_count) {
  const size_t total = static_cast<size_t>(m) * n_count;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int row = static_cast<int>(idx / static_cast<size_t>(n_count));
    const int col = static_cast<int>(idx - static_cast<size_t>(row) * n_count);
    const size_t out_idx = static_cast<size_t>(row) * n_total + n_offset + col;
    const float v =
        __half2float(out[out_idx]) + __half2float(__ldg(bias + n_offset + col));
    out[out_idx] = __float2half_rn(v);
  }
}

__global__ __launch_bounds__(256, 2) void wna16_silu_mul_slice_kernel(
    const half* __restrict__ gu_buf, const half* __restrict__ bias,
    half* __restrict__ out, int m, int n_out, int n_offset, int cur) {
  const size_t total = static_cast<size_t>(m) * cur;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const int gu_ld = cur * 2;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int row = static_cast<int>(idx / static_cast<size_t>(cur));
    const int col = static_cast<int>(idx - static_cast<size_t>(row) * cur);
    const size_t gu_row = static_cast<size_t>(row) * gu_ld;
    float g = __half2float(gu_buf[gu_row + col]);
    float u = __half2float(gu_buf[gu_row + cur + col]);
    if (bias != nullptr) {
      g += __half2float(__ldg(bias + n_offset + col));
      u += __half2float(__ldg(bias + n_out + n_offset + col));
    }
    out[static_cast<size_t>(row) * n_out + n_offset + col] =
        __float2half_rn(silu_f32(g) * u);
  }
}

// ============================================================================
// 4. Template Dispatch for Dequant Slice
// ============================================================================

template <int Bits, int ZpMode>
OnecatStatus dispatch_dequant_slice_typed(
    const void* qweight, const half* scales, const void* qzeros, half* out_fp16,
    int32_t n_total, int32_t n_offset, int32_t n_count, int32_t k,
    int32_t eff_group, int32_t num_groups, OnecatQuantLayout layout,
    cudaStream_t cu_stream) {
  if (layout == ONECAT_LAYOUT_AWQ_QPN) {
    const int k_chunks = k >> 3;
    if ((n_offset & 31) == 0 && (eff_group & 7) == 0) {
      const dim3 grid(ceil_div(k_chunks, 4), ceil_div(n_count, 32));
      wna16_dequant_qpn_slice_kernel<Bits, ZpMode><<<grid, 128, 0, cu_stream>>>(
          qweight, scales, qzeros, out_fp16, n_total, n_offset, n_count, k,
          eff_group >> 3);
      return check_kernel_launch("wna16_dequant_qpn_slice_kernel");
    }
    const size_t total = static_cast<size_t>(n_count) * k_chunks;
    const int blocks = static_cast<int>(
        std::min<size_t>(ceil_div<size_t>(total, 256u), 65535u));
    wna16_dequant_qpn_general_slice_kernel<Bits, ZpMode>
        <<<blocks, 256, 0, cu_stream>>>(qweight, scales, qzeros, out_fp16,
                                        n_total, n_offset, n_count, k,
                                        eff_group);
    return check_kernel_launch("wna16_dequant_qpn_general_slice_kernel");
  }

  // ONECAT_LAYOUT_ROW_MAJOR or ONECAT_LAYOUT_MARLIN (canonical row-major).
  if ((k & 7) == 0 && (eff_group & 7) == 0) {
    const int k_chunks = k >> 3;
    const size_t total = static_cast<size_t>(n_count) * k_chunks;
    const int blocks = static_cast<int>(
        std::min<size_t>(ceil_div<size_t>(total, 256u), 65535u));
    wna16_dequant_rowmajor_vec8_slice_kernel<Bits, ZpMode>
        <<<blocks, 256, 0, cu_stream>>>(static_cast<const uint8_t*>(qweight),
                                        scales, qzeros, out_fp16, n_offset,
                                        n_count, k, eff_group >> 3, num_groups);
    return check_kernel_launch("wna16_dequant_rowmajor_vec8_slice_kernel");
  }

  const size_t total = static_cast<size_t>(n_count) * k;
  const int blocks = static_cast<int>(
      std::min<size_t>(ceil_div<size_t>(total, 256u), 65535u));
  wna16_dequant_rowmajor_scalar_slice_kernel<Bits, ZpMode>
      <<<blocks, 256, 0, cu_stream>>>(static_cast<const uint8_t*>(qweight),
                                      scales, qzeros, out_fp16, n_offset,
                                      n_count, k, eff_group, num_groups);
  return check_kernel_launch("wna16_dequant_rowmajor_scalar_slice_kernel");
}

}  // namespace

namespace onecat::sm70::wna16_detail {

OnecatStatus launch_dequant_wna16_slice(
    const void* qweight, const void* scales, const void* qzeros, half* out_fp16,
    int32_t n_total, int32_t n_offset, int32_t n_count, int32_t k, int32_t bits,
    int32_t eff_group, int32_t num_groups, bool has_zero_point,
    bool zeros_are_fp16, OnecatQuantLayout layout, cudaStream_t cu_stream) {
  if (n_count <= 0 || k <= 0) {
    return ONECAT_OK;
  }
  const int zp_mode = wna16_zp_mode(has_zero_point, zeros_are_fp16, qzeros);
  const auto* sc_h = static_cast<const half*>(scales);
  if (bits == 4) {
    if (zp_mode == kZpSymmetric) {
      return dispatch_dequant_slice_typed<4, kZpSymmetric>(
          qweight, sc_h, qzeros, out_fp16, n_total, n_offset, n_count, k,
          eff_group, num_groups, layout, cu_stream);
    }
    if (zp_mode == kZpPackedInt) {
      return dispatch_dequant_slice_typed<4, kZpPackedInt>(
          qweight, sc_h, qzeros, out_fp16, n_total, n_offset, n_count, k,
          eff_group, num_groups, layout, cu_stream);
    }
    return dispatch_dequant_slice_typed<4, kZpFp16>(
        qweight, sc_h, qzeros, out_fp16, n_total, n_offset, n_count, k,
        eff_group, num_groups, layout, cu_stream);
  }
  if (zp_mode == kZpSymmetric) {
    return dispatch_dequant_slice_typed<8, kZpSymmetric>(
        qweight, sc_h, qzeros, out_fp16, n_total, n_offset, n_count, k,
        eff_group, num_groups, layout, cu_stream);
  }
  if (zp_mode == kZpPackedInt) {
    return dispatch_dequant_slice_typed<8, kZpPackedInt>(
        qweight, sc_h, qzeros, out_fp16, n_total, n_offset, n_count, k,
        eff_group, num_groups, layout, cu_stream);
  }
  return dispatch_dequant_slice_typed<8, kZpFp16>(
      qweight, sc_h, qzeros, out_fp16, n_total, n_offset, n_count, k, eff_group,
      num_groups, layout, cu_stream);
}

}  // namespace onecat::sm70::wna16_detail

// ============================================================================
// Public C ABI: onecat_dequant_wna16_to_fp16
// ============================================================================

extern "C" OnecatStatus onecat_dequant_wna16_to_fp16(
    OnecatSession sess, const OnecatDequantWna16Desc* desc,
    OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_dequant_wna16_to_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t n = desc->n;
  const int32_t k = desc->k;
  if (n < 0 || k < 0) {
    onecat::detail::set_last_error(
        "onecat_dequant_wna16_to_fp16: negative dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (n == 0 || k == 0) {
    return ONECAT_OK;
  }
  if (desc->qweight == nullptr || desc->scales == nullptr ||
      desc->out_fp16 == nullptr) {
    onecat::detail::set_last_error(
        "onecat_dequant_wna16_to_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }

  int32_t eff_group = 0;
  int32_t num_groups = 0;
  OnecatStatus st = wna16_validate_quant_params(
      k, desc->bits, desc->group_size, desc->layout, &eff_group, &num_groups,
      "onecat_dequant_wna16_to_fp16");
  if (st != ONECAT_OK) {
    return st;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_dequant_wna16_to_fp16");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  return launch_dequant_wna16_slice(
      desc->qweight, desc->scales, desc->qzeros,
      static_cast<half*>(desc->out_fp16), n, 0, n, k, desc->bits, eff_group,
      num_groups, desc->has_zero_point, desc->zeros_are_fp16, desc->layout,
      cu_stream);
}

// ============================================================================
// Public C ABI: onecat_gemm_wna16
// ============================================================================

extern "C" OnecatStatus onecat_gemm_wna16(OnecatSession sess,
                                          const OnecatGemmWna16Desc* desc,
                                          OnecatStream stream) {
  if (sess == nullptr || desc == nullptr) {
    onecat::detail::set_last_error("onecat_gemm_wna16: null session or desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m < 0 || desc->n < 0 || desc->k < 0) {
    onecat::detail::set_last_error("onecat_gemm_wna16: negative dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0 || desc->n == 0) {
    return ONECAT_OK;
  }
  if (desc->input == nullptr || desc->qweight == nullptr ||
      desc->scales == nullptr || desc->output == nullptr) {
    onecat::detail::set_last_error("onecat_gemm_wna16: null tensor pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->fuse_silu_mul && (desc->n % 2) != 0) {
    onecat::detail::set_last_error(
        "onecat_gemm_wna16: fuse_silu_mul requires even n (2 * N_out)");
    return ONECAT_ERR_INVALID_ARG;
  }

  int32_t eff_group = 0;
  int32_t num_groups = 0;
  OnecatStatus st = wna16_validate_quant_params(
      desc->k, desc->bits, desc->group_size, desc->layout, &eff_group,
      &num_groups, "onecat_gemm_wna16");
  if (st != ONECAT_OK) {
    return st;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_gemm_wna16");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  // Small-Batch Register-Dequant Volta HMMA.884 Marlin fast path:
  // - 2 <= M <= 16: Marlin HMMA (267 GB/s, zero FP16 weight staging).
  // - M > 16 with prefill workspace: cut over cleanly to tile-dequant + cuBLAS
  //   FP16 TensorCore to avoid 4-row-tile occupancy drop at M=32.
  // - 17 <= M <= 32 without workspace: still run Marlin HMMA instead of decode.
  const size_t min_prefill_ws =
      desc->fuse_silu_mul
          ? (256u +
             32u * 2u *
                 (static_cast<size_t>(desc->k) + static_cast<size_t>(desc->m)) *
                 sizeof(half))
          : (32u * static_cast<size_t>(desc->k) * sizeof(half));
  const bool can_cublas_prefill =
      (desc->workspace != nullptr) && (desc->workspace_bytes >= min_prefill_ws);
  const int32_t marlin_max_m = can_cublas_prefill ? 16 : 32;
  if (desc->layout == ONECAT_LAYOUT_AWQ_QPN && desc->m >= 2 &&
      desc->m <= marlin_max_m) {
    bool handled = false;
    st = launch_wna16_marlin_hmma(sess, desc, eff_group, cu_stream, &handled);
    if (st != ONECAT_OK || handled) {
      return st;
    }
  }

  // Decode / Small-Batch fallback (M == 1, ROW_MAJOR/MARLIN, tails, or zero ws).
  if (desc->m <= 16 || desc->workspace == nullptr ||
      desc->workspace_bytes == 0) {
    return launch_wna16_decode(desc, eff_group, num_groups, cu_stream);
  }

  // Prefill fast path (M > 16): tile-dequant FP16 into desc->workspace
  // (chunked along N if workspace < N*K*2) + onecat_gemm_fp16 / cuBLASLt
  // FP16 Tensor Cores (FP32 accumulate) + optional bias / SwiGLU epilogue.
  const int32_t m = desc->m;
  const int32_t n = desc->n;
  const int32_t k = desc->k;
  const bool is_qpn = (desc->layout == ONECAT_LAYOUT_AWQ_QPN);

  if (!desc->fuse_silu_mul) {
    const size_t bytes_per_row = static_cast<size_t>(k) * sizeof(half);
    size_t chunk_n = desc->workspace_bytes / bytes_per_row;
    if (chunk_n == 0) {
      return launch_wna16_decode(desc, eff_group, num_groups, cu_stream);
    }

    // Full-weight single-shot path: directly invokes onecat_gemm_fp16 (cuBLASLt).
    if (chunk_n >= static_cast<size_t>(n)) {
      auto* w_buf = static_cast<half*>(desc->workspace);
      st = launch_dequant_wna16_slice(
          desc->qweight, desc->scales, desc->qzeros, w_buf, n, 0, n, k,
          desc->bits, eff_group, num_groups, desc->has_zero_point,
          desc->zeros_are_fp16, desc->layout, cu_stream);
      if (st != ONECAT_OK) {
        return st;
      }
      OnecatGemmFp16Desc fp16_desc{};
      fp16_desc.a = desc->input;
      fp16_desc.b = w_buf;
      fp16_desc.bias = desc->bias;
      fp16_desc.c = desc->output;
      fp16_desc.m = m;
      fp16_desc.n = n;
      fp16_desc.k = k;
      fp16_desc.alpha = 1.0f;
      fp16_desc.beta = 0.0f;
      fp16_desc.out_fp32 = false;
      fp16_desc.accumulate_fp32 = true;
      return onecat_gemm_fp16(sess, &fp16_desc, stream);
    }

    // Chunked N-strip path when workspace < N*K*2.
    const size_t n_align = (is_qpn && chunk_n >= 32u) ? 32u : 1u;
    chunk_n = (chunk_n / n_align) * n_align;
    if (chunk_n == 0) {
      return launch_wna16_decode(desc, eff_group, num_groups, cu_stream);
    }
    const size_t n_chunks = ceil_div<size_t>(static_cast<size_t>(n), chunk_n);
    const size_t bal = align_up_size(
        ceil_div<size_t>(static_cast<size_t>(n), n_chunks), n_align);
    if (bal <= chunk_n) {
      chunk_n = bal;
    }

    cublasHandle_t cublas = onecat::detail::unwrap_cublas(sess);
    st = check_cublas(cublasSetStream(cublas, cu_stream),
                      "onecat_gemm_wna16 cublasSetStream");
    if (st != ONECAT_OK) {
      return st;
    }

    auto* w_buf = static_cast<half*>(desc->workspace);
    auto* out_ptr = static_cast<half*>(desc->output);
    const float alpha = 1.0f;
    const float beta = 0.0f;

    for (int32_t n0 = 0; n0 < n; n0 += static_cast<int32_t>(chunk_n)) {
      const int32_t cur = std::min<int32_t>(static_cast<int32_t>(chunk_n), n - n0);
      st = launch_dequant_wna16_slice(
          desc->qweight, desc->scales, desc->qzeros, w_buf, n, n0, cur, k,
          desc->bits, eff_group, num_groups, desc->has_zero_point,
          desc->zeros_are_fp16, desc->layout, cu_stream);
      if (st != ONECAT_OK) {
        return st;
      }
      st = check_cublas(
          cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, cur, m, k, &alpha,
                       w_buf, CUDA_R_16F, k, desc->input, CUDA_R_16F, k, &beta,
                       out_ptr + n0, CUDA_R_16F, n, CUBLAS_COMPUTE_32F,
                       CUBLAS_GEMM_DEFAULT_TENSOR_OP),
          "onecat_gemm_wna16 prefill cublasGemmEx");
      if (st != ONECAT_OK) {
        return st;
      }
      if (desc->bias != nullptr) {
        const size_t total = static_cast<size_t>(m) * cur;
        const int blocks = static_cast<int>(
            std::min<size_t>(ceil_div<size_t>(total, 256u), 65535u));
        wna16_add_bias_slice_kernel<<<blocks, 256, 0, cu_stream>>>(
            out_ptr, static_cast<const half*>(desc->bias), m, n, n0, cur);
        st = check_kernel_launch("wna16_add_bias_slice_kernel");
        if (st != ONECAT_OK) {
          return st;
        }
      }
    }
    return ONECAT_OK;
  }

  // Prefill with fuse_silu_mul == true: gate=[0..n_out), up=[n_out..2*n_out).
  const int32_t n_out = n >> 1;
  const size_t per_col_bytes =
      2u * (static_cast<size_t>(k) + static_cast<size_t>(m)) * sizeof(half);
  if (desc->workspace_bytes <= 256u) {
    return launch_wna16_decode(desc, eff_group, num_groups, cu_stream);
  }
  size_t chunk_n = (desc->workspace_bytes - 256u) / per_col_bytes;
  if (chunk_n == 0) {
    return launch_wna16_decode(desc, eff_group, num_groups, cu_stream);
  }
  const size_t n_align =
      (is_qpn && (n_out % 32) == 0 && chunk_n >= 32u) ? 32u : 1u;
  chunk_n = (chunk_n / n_align) * n_align;
  if (chunk_n == 0) {
    return launch_wna16_decode(desc, eff_group, num_groups, cu_stream);
  }
  if (chunk_n > static_cast<size_t>(n_out)) {
    chunk_n = static_cast<size_t>(n_out);
  } else if (chunk_n < static_cast<size_t>(n_out)) {
    const size_t n_chunks =
        ceil_div<size_t>(static_cast<size_t>(n_out), chunk_n);
    const size_t bal = align_up_size(
        ceil_div<size_t>(static_cast<size_t>(n_out), n_chunks), n_align);
    if (bal <= chunk_n) {
      chunk_n = bal;
    }
  }

  auto* ws_bytes = static_cast<uint8_t*>(desc->workspace);
  auto* out_ptr = static_cast<half*>(desc->output);

  for (int32_t n0 = 0; n0 < n_out; n0 += static_cast<int32_t>(chunk_n)) {
    const int32_t cur =
        std::min<int32_t>(static_cast<int32_t>(chunk_n), n_out - n0);
    const size_t w_bytes =
        align_up_size(static_cast<size_t>(2 * cur) * k * sizeof(half), 256u);
    auto* w_buf = reinterpret_cast<half*>(ws_bytes);
    auto* gu_buf = reinterpret_cast<half*>(ws_bytes + w_bytes);

    if (n0 == 0 && cur == n_out) {
      st = launch_dequant_wna16_slice(
          desc->qweight, desc->scales, desc->qzeros, w_buf, n, 0, n, k,
          desc->bits, eff_group, num_groups, desc->has_zero_point,
          desc->zeros_are_fp16, desc->layout, cu_stream);
      if (st != ONECAT_OK) {
        return st;
      }
    } else {
      st = launch_dequant_wna16_slice(
          desc->qweight, desc->scales, desc->qzeros, w_buf, n, n0, cur, k,
          desc->bits, eff_group, num_groups, desc->has_zero_point,
          desc->zeros_are_fp16, desc->layout, cu_stream);
      if (st != ONECAT_OK) {
        return st;
      }
      st = launch_dequant_wna16_slice(
          desc->qweight, desc->scales, desc->qzeros,
          w_buf + static_cast<size_t>(cur) * k, n, n_out + n0, cur, k,
          desc->bits, eff_group, num_groups, desc->has_zero_point,
          desc->zeros_are_fp16, desc->layout, cu_stream);
      if (st != ONECAT_OK) {
        return st;
      }
    }

    OnecatGemmFp16Desc fp16_desc{};
    fp16_desc.a = desc->input;
    fp16_desc.b = w_buf;
    fp16_desc.bias = nullptr;
    fp16_desc.c = gu_buf;
    fp16_desc.m = m;
    fp16_desc.n = 2 * cur;
    fp16_desc.k = k;
    fp16_desc.alpha = 1.0f;
    fp16_desc.beta = 0.0f;
    fp16_desc.out_fp32 = false;
    fp16_desc.accumulate_fp32 = true;
    st = onecat_gemm_fp16(sess, &fp16_desc, stream);
    if (st != ONECAT_OK) {
      return st;
    }

    const size_t total = static_cast<size_t>(m) * cur;
    const int blocks = static_cast<int>(
        std::min<size_t>(ceil_div<size_t>(total, 256u), 65535u));
    wna16_silu_mul_slice_kernel<<<blocks, 256, 0, cu_stream>>>(
        gu_buf, static_cast<const half*>(desc->bias), out_ptr, m, n_out, n0,
        cur);
    st = check_kernel_launch("wna16_silu_mul_slice_kernel");
    if (st != ONECAT_OK) {
      return st;
    }
  }

  return ONECAT_OK;
}
