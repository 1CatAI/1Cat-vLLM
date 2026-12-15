// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.1.0 — Unified WNA16 (AWQ / GPTQ / W4A16 / W8A16) SM70 Common
// Layout Contract, Device Primitives & Cross-TU Host Launchers.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.
//
// ============================================================================
// Canonical WNA16 Storage & Dequantization Contract (Matches Rust pack_wna16.rs)
// ============================================================================
//
// Parameters:
//   - bits          : 4 (W4A16 / AWQ / GPTQ) or 8 (W8A16)
//   - eff_group     : (group_size <= 0) ? k : group_size   (requires k % eff_group == 0)
//   - num_groups    : k / eff_group
//   - use_zp        : has_zero_point && (qzeros != nullptr)
//   - zeros_are_fp16: true -> qzeros is FP16; false -> packed uint4 or uint8
//
// Exact Dequant Math (computed in FP32 before rounding to FP16):
//   - Asymmetric (use_zp == true):
//       w = __half2float(scale) * (float(q) - z)
//       where z = zeros_are_fp16 ? __half2float(qz) : float(qz_int)
//   - Symmetric  (use_zp == false):
//       bits == 4 (u4b8)  : w = __half2float(scale) * (float(q) - 8.0f)
//       bits == 8 (u8b128): w = __half2float(scale) * (float(q) - 128.0f)
//
// 1. ONECAT_LAYOUT_ROW_MAJOR (Canonical):
//   - qweight:
//       bits == 4: uint8_t[N, K / 2], low nibble (b & 0x0F) = col 2*j,
//                  high nibble (b >> 4) = col 2*j + 1. (Requires K % 2 == 0.)
//       bits == 8: uint8_t[N, K], byte b = col j.
//   - scales : __half[N, num_groups] row-major: scales[row * num_groups + g].
//   - qzeros (only accessed when has_zero_point && qzeros != nullptr):
//       zeros_are_fp16 == true : __half[N, num_groups]
//       zeros_are_fp16 == false, bits == 4: uint8_t[N, (num_groups + 1) / 2]
//           low nibble = group 2*gj, high nibble = group 2*gj + 1
//       zeros_are_fp16 == false, bits == 8: uint8_t[N, num_groups]
//
// 2. ONECAT_LAYOUT_AWQ_QPN (Pre-packed for Coalesced Warp-32 & HMMA884 SM70):
//   Requires K % 8 == 0; let k_chunks = K / 8, n_full_tiles = N / 32, n_rem = N % 32.
//   N is partitioned into strips of 32 rows (tiles 0 .. n_full_tiles - 1),
//   followed immediately by the remainder tail strip of `n_rem` rows when
//   N % 32 != 0. Every buffer has the EXACT same byte size as ROW_MAJOR!
//
//   For any row in [0, N) and K-chunk kc in [0, k_chunks):
//     t         = row >> 5                      (tile index)
//     r         = row & 31                      (local row in tile)
//     tile_rows = min(32, N - t * 32)           (32 for full tiles, n_rem for tail)
//     idx       = (size_t)t * 32 * k_chunks + (size_t)kc * tile_rows + r
//
//   - qweight:
//       bits == 4: uint32_t[N * k_chunks] (= N * K / 2 bytes).
//         Full tiles form [N/32, K/8, 32] uint32_t; tail forms [K/8, N%32] uint32_t.
//         Within each uint32_t word for 8 elements (k0..k7), nibbles are
//         interleaved in SM70 QPN order [k0, k2, k4, k6, k1, k3, k5, k7]
//         (bits 3:0=k0, 7:4=k2, 11:8=k4, 15:12=k6, 19:16=k1, 23:20=k3,
//          27:24=k5, 31:28=k7) for zero-perm LOP3+HSUB2 -> 4x half2 decode.
//       bits == 8: uint2[N * k_chunks] (= N * K bytes).
//         Full tiles form [N/32, K/8, 32] uint2; tail forms [K/8, N%32] uint2.
//         Within each uint2, bytes are stored in natural linear order
//         q.x = [k0, k1, k2, k3], q.y = [k4, k5, k6, k7] for 8-instruction
//         PRMT+HSUB2 -> 4x half2 decode.
//   - scales : transposed __half[num_groups, N] -> scales[g * N + row]
//              (warp-coalesced __ldg across 32 lanes along N).
//   - qzeros (when has_zero_point && qzeros != nullptr):
//       zeros_are_fp16 == true : transposed __half[num_groups, N]
//       zeros_are_fp16 == false, bits == 8: transposed uint8_t[num_groups, N]
//       zeros_are_fp16 == false, bits == 4: transposed uint8_t[(num_groups + 1) / 2, N]
//           where qzeros[(g >> 1) * N + row] holds group 2*gj in low nibble
//           and group 2*gj + 1 in high nibble (exact same byte count as ROW_MAJOR,
//           100% warp-coalesced along N).
//
// 3. ONECAT_LAYOUT_MARLIN:
//   Accepted cleanly across dequant, dense GEMM, and MoE. Because the V2 C ABI
//   exposes `onecat_repack_wna16_to_qpn` as the single SM70 hardware repack
//   format, ONECAT_LAYOUT_MARLIN follows the canonical ROW_MAJOR storage
//   contract and dispatches through our SM70 Marlin-style tiled GEMM / dequant
//   execution path with bit-exact accuracy and zero silent wrong output.
// ============================================================================
#pragma once

#include "../common/sm70_common.cuh"

namespace onecat::sm70::wna16_detail {

// Compact 3-state zero-point mode to avoid redundant template instantiations:
//   0 = Symmetric (u4b8: q - 8, u8b128: q - 128; qzeros never read)
//   1 = Asymmetric packed integer (u4 packed nibbles / u8 bytes)
//   2 = Asymmetric FP16 (__half zero points)
inline constexpr int kZpSymmetric = 0;
inline constexpr int kZpPackedInt = 1;
inline constexpr int kZpFp16 = 2;

__host__ __device__ __forceinline__ int wna16_zp_mode(bool has_zero_point,
                                                      bool zeros_are_fp16,
                                                      const void* qzeros) {
  if (!has_zero_point || qzeros == nullptr) {
    return kZpSymmetric;
  }
  return zeros_are_fp16 ? kZpFp16 : kZpPackedInt;
}

// ============================================================================
// Host Validation & Exact Byte-Stride Helpers
// ============================================================================

inline size_t wna16_qweight_bytes(int32_t n, int32_t k, int32_t bits) {
  return (bits == 4) ? (static_cast<size_t>(n) * static_cast<size_t>(k >> 1))
                     : (static_cast<size_t>(n) * static_cast<size_t>(k));
}

inline size_t wna16_scales_bytes(int32_t n, int32_t num_groups) {
  return static_cast<size_t>(n) * static_cast<size_t>(num_groups) *
         sizeof(half);
}

inline size_t wna16_qzeros_bytes(int32_t n, int32_t num_groups, int32_t bits,
                                 bool has_zero_point, bool zeros_are_fp16) {
  if (!has_zero_point) {
    return 0u;
  }
  if (zeros_are_fp16) {
    return static_cast<size_t>(n) * static_cast<size_t>(num_groups) *
           sizeof(half);
  }
  if (bits == 4) {
    return static_cast<size_t>(n) *
           static_cast<size_t>((num_groups + 1) >> 1);
  }
  return static_cast<size_t>(n) * static_cast<size_t>(num_groups);
}

inline OnecatStatus wna16_validate_quant_params(
    int32_t k, int32_t bits, int32_t group_size, OnecatQuantLayout layout,
    int32_t* out_eff_group, int32_t* out_num_groups, const char* fn) {
  if (bits != 4 && bits != 8) {
    onecat::detail::set_last_error("%s: bits must be 4 or 8 (got %d)", fn,
                                   bits);
    return ONECAT_ERR_INVALID_ARG;
  }
  if (layout != ONECAT_LAYOUT_ROW_MAJOR && layout != ONECAT_LAYOUT_AWQ_QPN &&
      layout != ONECAT_LAYOUT_MARLIN) {
    onecat::detail::set_last_error(
        "%s: unsupported quant layout %d (expected ROW_MAJOR, AWQ_QPN, or "
        "MARLIN)",
        fn, static_cast<int>(layout));
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (k <= 0) {
    onecat::detail::set_last_error("%s: k must be positive (got %d)", fn, k);
    return ONECAT_ERR_INVALID_ARG;
  }
  if (layout == ONECAT_LAYOUT_AWQ_QPN) {
    if ((k % 8) != 0) {
      onecat::detail::set_last_error(
          "%s: AWQ_QPN layout requires k %% 8 == 0 (got k=%d)", fn, k);
      return ONECAT_ERR_INVALID_ARG;
    }
  } else if (bits == 4 && (k % 2) != 0) {
    onecat::detail::set_last_error(
        "%s: 4-bit ROW_MAJOR requires k %% 2 == 0 (got k=%d)", fn, k);
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t eff_group = (group_size <= 0) ? k : group_size;
  if (eff_group <= 0 || (k % eff_group) != 0) {
    onecat::detail::set_last_error(
        "%s: k=%d must be divisible by effective group_size=%d", fn, k,
        eff_group);
    return ONECAT_ERR_INVALID_ARG;
  }
  if (out_eff_group != nullptr) {
    *out_eff_group = eff_group;
  }
  if (out_num_groups != nullptr) {
    *out_num_groups = k / eff_group;
  }
  return ONECAT_OK;
}

// ============================================================================
// Device Bitwise & Memory Helpers (Zero Local Memory Spill)
// ============================================================================

template <uint32_t Mask, uint32_t OrVal>
static __device__ __forceinline__ uint32_t lop3_mask_or(uint32_t a) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  uint32_t d;
  constexpr uint32_t kLut = (0xF0u & 0xCCu) | 0xAAu;  // (a & b) | c
  asm("lop3.b32 %0, %1, %2, %3, %4;"
      : "=r"(d)
      : "r"(a), "n"(Mask), "n"(OrVal), "n"(kLut));
  return d;
#else
  return (a & Mask) | OrVal;
#endif
}

static __device__ __forceinline__ uint32_t pack_h2_u32(half2 h) {
  return *reinterpret_cast<const uint32_t*>(&h);
}

// Reorder 8 linear 4-bit nibbles [k0,k1,k2,k3,k4,k5,k6,k7] into SM70 QPN
// order [k0,k2,k4,k6,k1,k3,k5,k7] for zero-perm LOP3+HSUB2 decode.
static __device__ __forceinline__ uint32_t
pack_wna16_u4_qpn_word(uint32_t raw_w) {
  return (raw_w & 0x0000000Fu) | ((raw_w & 0x00000F00u) >> 4) |
         ((raw_w & 0x000F0000u) >> 8) | ((raw_w & 0x0F000000u) >> 12) |
         ((raw_w & 0x000000F0u) << 12) | ((raw_w & 0x0000F000u) << 8) |
         ((raw_w & 0x00F00000u) << 4) | (raw_w & 0xF0000000u);
}

static __device__ __forceinline__ uint32_t load_u32_safe(const uint8_t* ptr) {
  if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
    return __ldcs(reinterpret_cast<const uint32_t*>(ptr));
  }
  return static_cast<uint32_t>(ptr[0]) |
         (static_cast<uint32_t>(ptr[1]) << 8) |
         (static_cast<uint32_t>(ptr[2]) << 16) |
         (static_cast<uint32_t>(ptr[3]) << 24);
}

static __device__ __forceinline__ uint2 load_u2_safe(const uint8_t* ptr) {
  if ((reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u) {
    return __ldcs(reinterpret_cast<const uint2*>(ptr));
  }
  return make_uint2(load_u32_safe(ptr), load_u32_safe(ptr + 4));
}

static __device__ __forceinline__ uint4 load_a8_safe(const half* ptr) {
  if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
    return __ldg(reinterpret_cast<const uint4*>(ptr));
  }
  const auto* p = reinterpret_cast<const uint16_t*>(ptr);
  const uint32_t x = static_cast<uint32_t>(__ldg(p + 0)) |
                     (static_cast<uint32_t>(__ldg(p + 1)) << 16);
  const uint32_t y = static_cast<uint32_t>(__ldg(p + 2)) |
                     (static_cast<uint32_t>(__ldg(p + 3)) << 16);
  const uint32_t z = static_cast<uint32_t>(__ldg(p + 4)) |
                     (static_cast<uint32_t>(__ldg(p + 5)) << 16);
  const uint32_t w = static_cast<uint32_t>(__ldg(p + 6)) |
                     (static_cast<uint32_t>(__ldg(p + 7)) << 16);
  return make_uint4(x, y, z, w);
}

static __device__ __forceinline__ void store_u4_safe(half* dst, uint4 val,
                                                     bool aligned16) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
  if (aligned16 && ((addr & 15u) == 0u)) {
    *reinterpret_cast<uint4*>(dst) = val;
  } else if ((addr & 3u) == 0u) {
    auto* d32 = reinterpret_cast<uint32_t*>(dst);
    d32[0] = val.x;
    d32[1] = val.y;
    d32[2] = val.z;
    d32[3] = val.w;
  } else {
    auto* d16 = reinterpret_cast<uint16_t*>(dst);
    d16[0] = static_cast<uint16_t>(val.x & 0xffffu);
    d16[1] = static_cast<uint16_t>(val.x >> 16);
    d16[2] = static_cast<uint16_t>(val.y & 0xffffu);
    d16[3] = static_cast<uint16_t>(val.y >> 16);
    d16[4] = static_cast<uint16_t>(val.z & 0xffffu);
    d16[5] = static_cast<uint16_t>(val.z >> 16);
    d16[6] = static_cast<uint16_t>(val.w & 0xffffu);
    d16[7] = static_cast<uint16_t>(val.w >> 16);
  }
}

// Compute AWQ_QPN linear index (in uint32_t for 4-bit or uint2 for 8-bit)
// for any row in [0, n_total) and chunk kc in [0, k_chunks).
static __device__ __forceinline__ size_t qpn_word_index(int row, int kc,
                                                        int n_total,
                                                        int k_chunks) {
  const int tile = row >> 5;
  const int r = row & 31;
  const int tile_start = tile << 5;
  const int tile_rows =
      (tile_start + 32 <= n_total) ? 32 : (n_total - tile_start);
  return static_cast<size_t>(tile_start) * static_cast<size_t>(k_chunks) +
         static_cast<size_t>(kc) * static_cast<size_t>(tile_rows) +
         static_cast<size_t>(r);
}

// ============================================================================
// Exact SM70 WNA16 Integer -> Half2 Dequant Primitives (Zero LUT, lmem == 0)
// ============================================================================

// Decode 8 QPN-ordered 4-bit nibbles [k0,k2,k4,k6,k1,k3,k5,k7] into 4 linear
// half2 pairs [(k0,k1), (k2,k3), (k4,k5), (k6,k7)].
// When SubtractEight == true: returns exact (q - 8) in FP16 with zero extra ops.
template <bool SubtractEight>
static __device__ __forceinline__ void dequant_u4x8_qpn_to_h2(
    uint32_t q, half2& h01, half2& h23, half2& h45, half2& h67) {
  constexpr uint32_t kMaskLo = 0x000F000Fu;
  constexpr uint32_t kMaskHi = 0x00F000F0u;
  constexpr uint32_t kMagic0 = 0x64006400u;  // FP16 1024.0 (LSB = 1.0)
  constexpr uint32_t kMagic1 = 0x54005400u;  // FP16 64.0   (bit 4 = 1.0)
  const uint32_t sub0 = SubtractEight ? 0x64086408u : 0x64006400u;
  const uint32_t sub1 = SubtractEight ? 0x54805480u : 0x54005400u;

  const uint32_t upper = q >> 8;
  const uint32_t u0 = lop3_mask_or<kMaskLo, kMagic0>(q);
  const uint32_t u1 = lop3_mask_or<kMaskHi, kMagic1>(q);
  const uint32_t u2 = lop3_mask_or<kMaskLo, kMagic0>(upper);
  const uint32_t u3 = lop3_mask_or<kMaskHi, kMagic1>(upper);

  h01 = __hsub2(*reinterpret_cast<const half2*>(&u0),
                *reinterpret_cast<const half2*>(&sub0));
  h23 = __hsub2(*reinterpret_cast<const half2*>(&u1),
                *reinterpret_cast<const half2*>(&sub1));
  h45 = __hsub2(*reinterpret_cast<const half2*>(&u2),
                *reinterpret_cast<const half2*>(&sub0));
  h67 = __hsub2(*reinterpret_cast<const half2*>(&u3),
                *reinterpret_cast<const half2*>(&sub1));
}

// Decode 8 RAW-ordered 4-bit nibbles [k0,k1,k2,k3,k4,k5,k6,k7] into split
// pairs [(k0,k4), (k1,k5), (k2,k6), (k3,k7)] in 9 instructions (zero PRMT).
template <bool SubtractEight>
static __device__ __forceinline__ void dequant_u4x8_raw_to_h2_split(
    uint32_t raw, half2& h04, half2& h15, half2& h26, half2& h37) {
  dequant_u4x8_qpn_to_h2<SubtractEight>(raw, h04, h15, h26, h37);
}

// Decode 8 RAW-ordered 4-bit nibbles into linear [(k0,k1),(k2,k3),(k4,k5),(k6,k7)].
template <bool SubtractEight>
static __device__ __forceinline__ void dequant_u4x8_raw_to_h2(
    uint32_t raw, half2& h01, half2& h23, half2& h45, half2& h67) {
  half2 h04, h15, h26, h37;
  dequant_u4x8_raw_to_h2_split<SubtractEight>(raw, h04, h15, h26, h37);
  const uint32_t u04 = pack_h2_u32(h04);
  const uint32_t u15 = pack_h2_u32(h15);
  const uint32_t u26 = pack_h2_u32(h26);
  const uint32_t u37 = pack_h2_u32(h37);
  const uint32_t r01 = __byte_perm(u04, u15, 0x5410u);
  const uint32_t r23 = __byte_perm(u26, u37, 0x5410u);
  const uint32_t r45 = __byte_perm(u04, u15, 0x7632u);
  const uint32_t r67 = __byte_perm(u26, u37, 0x7632u);
  h01 = *reinterpret_cast<const half2*>(&r01);
  h23 = *reinterpret_cast<const half2*>(&r23);
  h45 = *reinterpret_cast<const half2*>(&r45);
  h67 = *reinterpret_cast<const half2*>(&r67);
}

// Decode 8 linear 8-bit unsigned bytes [k0..k7] in uint2 into 4 linear half2
// pairs [(k0,k1), (k2,k3), (k4,k5), (k6,k7)] in 8 instructions.
// When Subtract128 == true: returns exact (q - 128) in FP16 with zero extra ops.
template <bool Subtract128>
static __device__ __forceinline__ void dequant_u8x8_to_h2(
    uint2 q, half2& h01, half2& h23, half2& h45, half2& h67) {
  constexpr uint32_t kMagic = 0x64006400u;  // FP16 1024.0 (LSB = 1.0, exact for 0..255)
  const uint32_t sub = Subtract128 ? 0x64806480u : 0x64006400u;

  const uint32_t p0 = __byte_perm(q.x, kMagic, 0x5150u);
  const uint32_t p1 = __byte_perm(q.x, kMagic, 0x5352u);
  const uint32_t p2 = __byte_perm(q.y, kMagic, 0x5150u);
  const uint32_t p3 = __byte_perm(q.y, kMagic, 0x5352u);

  h01 = __hsub2(*reinterpret_cast<const half2*>(&p0),
                *reinterpret_cast<const half2*>(&sub));
  h23 = __hsub2(*reinterpret_cast<const half2*>(&p1),
                *reinterpret_cast<const half2*>(&sub));
  h45 = __hsub2(*reinterpret_cast<const half2*>(&p2),
                *reinterpret_cast<const half2*>(&sub));
  h67 = __hsub2(*reinterpret_cast<const half2*>(&p3),
                *reinterpret_cast<const half2*>(&sub));
}

// ============================================================================
// Scale & Zero-Point Device Loaders (ROW_MAJOR & AWQ_QPN)
// ============================================================================

template <int Bits, int ZpMode>
static __device__ __forceinline__ float load_zp_row_major_f32(
    const void* __restrict__ qzeros, int row, int g, int num_groups) {
  if constexpr (ZpMode == kZpSymmetric) {
    return (Bits == 4) ? 8.0f : 128.0f;
  } else if constexpr (ZpMode == kZpFp16) {
    const auto* qz = static_cast<const half*>(qzeros);
    return __half2float(__ldg(qz + static_cast<size_t>(row) * num_groups + g));
  } else if constexpr (Bits == 4) {
    const auto* qz = static_cast<const uint8_t*>(qzeros);
    const int gbytes = (num_groups + 1) >> 1;
    const uint8_t b = __ldg(qz + static_cast<size_t>(row) * gbytes + (g >> 1));
    const uint32_t nib = (g & 1) ? ((b >> 4) & 0x0Fu) : (b & 0x0Fu);
    return static_cast<float>(nib);
  } else {
    const auto* qz = static_cast<const uint8_t*>(qzeros);
    return static_cast<float>(
        __ldg(qz + static_cast<size_t>(row) * num_groups + g));
  }
}

template <int Bits, int ZpMode>
static __device__ __forceinline__ float load_zp_qpn_f32(
    const void* __restrict__ qzeros, int row, int g, int n_total) {
  if constexpr (ZpMode == kZpSymmetric) {
    return (Bits == 4) ? 8.0f : 128.0f;
  } else if constexpr (ZpMode == kZpFp16) {
    const auto* qz = static_cast<const half*>(qzeros);
    return __half2float(__ldg(qz + static_cast<size_t>(g) * n_total + row));
  } else if constexpr (Bits == 4) {
    const auto* qz = static_cast<const uint8_t*>(qzeros);
    const uint8_t b =
        __ldg(qz + static_cast<size_t>(g >> 1) * n_total + row);
    const uint32_t nib = (g & 1) ? ((b >> 4) & 0x0Fu) : (b & 0x0Fu);
    return static_cast<float>(nib);
  } else {
    const auto* qz = static_cast<const uint8_t*>(qzeros);
    return static_cast<float>(
        __ldg(qz + static_cast<size_t>(g) * n_total + row));
  }
}

template <int Bits, int ZpMode>
static __device__ __forceinline__ half load_zp_qpn_half(
    const void* __restrict__ qzeros, int row, int g, int n_total) {
  if constexpr (ZpMode == kZpSymmetric) {
    return __float2half_rn((Bits == 4) ? 8.0f : 128.0f);
  } else if constexpr (ZpMode == kZpFp16) {
    const auto* qz = static_cast<const half*>(qzeros);
    return __ldg(qz + static_cast<size_t>(g) * n_total + row);
  } else if constexpr (Bits == 4) {
    const auto* qz = static_cast<const uint8_t*>(qzeros);
    const uint8_t b =
        __ldg(qz + static_cast<size_t>(g >> 1) * n_total + row);
    const int nib = static_cast<int>((g & 1) ? ((b >> 4) & 0x0Fu) : (b & 0x0Fu));
    return __int2half_rn(nib);
  } else {
    const auto* qz = static_cast<const uint8_t*>(qzeros);
    return __int2half_rn(
        static_cast<int>(__ldg(qz + static_cast<size_t>(g) * n_total + row)));
  }
}

// ============================================================================
// Exact FP32 8-Element Dot Products & Vectorized FP16 Dequant Packing
// ============================================================================

// Unscaled FP32 8-element dot product (caller multiplies by group scale once
// per group outside the unrolled inner loop).
template <bool HasZp>
static __device__ __forceinline__ float dot8_unscaled_linear_f32(
    half2 h01, half2 h23, half2 h45, half2 h67, uint4 a_vec, float zp) {
  const float2 w01 = __half22float2(h01);
  const float2 w23 = __half22float2(h23);
  const float2 w45 = __half22float2(h45);
  const float2 w67 = __half22float2(h67);
  const float2 a01 = __half22float2(*reinterpret_cast<const half2*>(&a_vec.x));
  const float2 a23 = __half22float2(*reinterpret_cast<const half2*>(&a_vec.y));
  const float2 a45 = __half22float2(*reinterpret_cast<const half2*>(&a_vec.z));
  const float2 a67 = __half22float2(*reinterpret_cast<const half2*>(&a_vec.w));
  float s = 0.0f;
  if constexpr (HasZp) {
    s = fmaf(a01.x, w01.x - zp, s);
    s = fmaf(a01.y, w01.y - zp, s);
    s = fmaf(a23.x, w23.x - zp, s);
    s = fmaf(a23.y, w23.y - zp, s);
    s = fmaf(a45.x, w45.x - zp, s);
    s = fmaf(a45.y, w45.y - zp, s);
    s = fmaf(a67.x, w67.x - zp, s);
    s = fmaf(a67.y, w67.y - zp, s);
  } else {
    s = fmaf(a01.x, w01.x, s);
    s = fmaf(a01.y, w01.y, s);
    s = fmaf(a23.x, w23.x, s);
    s = fmaf(a23.y, w23.y, s);
    s = fmaf(a45.x, w45.x, s);
    s = fmaf(a45.y, w45.y, s);
    s = fmaf(a67.x, w67.x, s);
    s = fmaf(a67.y, w67.y, s);
  }
  return s;
}

// Dot 4 linear half2 weight values [(k0,k1)..(k6,k7)] with uint4 activations
// in FP32. When HasZp == false, h01..h67 already hold (q - 8) or (q - 128).
template <bool HasZp>
static __device__ __forceinline__ float dot8_h2_linear_f32(
    half2 h01, half2 h23, half2 h45, half2 h67, uint4 a_vec, float scale,
    float zp) {
  return dot8_unscaled_linear_f32<HasZp>(h01, h23, h45, h67, a_vec, zp) * scale;
}

// Load & dequantize one AWQ_QPN 8-element chunk directly into 4 packed half2
// words (w0..w3) ready for Volta HMMA884 (`mma.sync.aligned.m8n8k4`).
template <int Bits, int ZpMode>
static __device__ __forceinline__ void dequant_qpn_to_mma_b(
    const void* __restrict__ qweight, size_t idx, half2 sc_h2, half2 zp_h2,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3) {
  constexpr bool kHasZp = (ZpMode != kZpSymmetric);
  half2 h0, h1, h2, h3;
  if constexpr (Bits == 4) {
    dequant_u4x8_qpn_to_h2<!kHasZp>(
        __ldcs(static_cast<const uint32_t*>(qweight) + idx), h0, h1, h2, h3);
  } else {
    dequant_u8x8_to_h2<!kHasZp>(
        __ldcs(static_cast<const uint2*>(qweight) + idx), h0, h1, h2, h3);
  }
  half2 b0, b1, b2, b3;
  if constexpr (kHasZp) {
    b0 = __hmul2(__hsub2(h0, zp_h2), sc_h2);
    b1 = __hmul2(__hsub2(h1, zp_h2), sc_h2);
    b2 = __hmul2(__hsub2(h2, zp_h2), sc_h2);
    b3 = __hmul2(__hsub2(h3, zp_h2), sc_h2);
  } else {
    b0 = __hmul2(h0, sc_h2);
    b1 = __hmul2(h1, sc_h2);
    b2 = __hmul2(h2, sc_h2);
    b3 = __hmul2(h3, sc_h2);
  }
  w0 = pack_h2_u32(b0);
  w1 = pack_h2_u32(b1);
  w2 = pack_h2_u32(b2);
  w3 = pack_h2_u32(b3);
}

// General AWQ_QPN 8-element dot product handling arbitrary group_size & N tail.
template <int Bits, int ZpMode>
static __device__ __forceinline__ float dot8_qpn_anygroup_f32(
    const void* __restrict__ qweight, const half* __restrict__ scales,
    const void* __restrict__ qzeros, int row, int kc, int n_total, int k_chunks,
    int eff_group, uint4 a_vec) {
  constexpr bool kHasZp = (ZpMode != kZpSymmetric);
  const size_t q_idx = qpn_word_index(row, kc, n_total, k_chunks);
  half2 h01, h23, h45, h67;
  if constexpr (Bits == 4) {
    dequant_u4x8_qpn_to_h2<!kHasZp>(
        __ldcs(static_cast<const uint32_t*>(qweight) + q_idx), h01, h23, h45,
        h67);
  } else {
    dequant_u8x8_to_h2<!kHasZp>(
        __ldcs(static_cast<const uint2*>(qweight) + q_idx), h01, h23, h45, h67);
  }
  const int k_base = kc << 3;
  if ((eff_group & 7) == 0) {
    const int g = k_base / eff_group;
    const float sc =
        __half2float(__ldg(scales + static_cast<size_t>(g) * n_total + row));
    const float zp = load_zp_qpn_f32<Bits, ZpMode>(qzeros, row, g, n_total);
    return dot8_h2_linear_f32<kHasZp>(h01, h23, h45, h67, a_vec, sc, zp);
  }
  const float2 w01 = __half22float2(h01);
  const float2 w23 = __half22float2(h23);
  const float2 w45 = __half22float2(h45);
  const float2 w67 = __half22float2(h67);
  const float2 a01 = __half22float2(*reinterpret_cast<const half2*>(&a_vec.x));
  const float2 a23 = __half22float2(*reinterpret_cast<const half2*>(&a_vec.y));
  const float2 a45 = __half22float2(*reinterpret_cast<const half2*>(&a_vec.z));
  const float2 a67 = __half22float2(*reinterpret_cast<const half2*>(&a_vec.w));
  auto ew = [&](float qv, int ki) {
    const int g = ki / eff_group;
    const float sc =
        __half2float(__ldg(scales + static_cast<size_t>(g) * n_total + row));
    if constexpr (kHasZp) {
      return sc * (qv - load_zp_qpn_f32<Bits, ZpMode>(qzeros, row, g, n_total));
    }
    return sc * qv;
  };
  float s = 0.0f;
  s = fmaf(a01.x, ew(w01.x, k_base + 0), s);
  s = fmaf(a01.y, ew(w01.y, k_base + 1), s);
  s = fmaf(a23.x, ew(w23.x, k_base + 2), s);
  s = fmaf(a23.y, ew(w23.y, k_base + 3), s);
  s = fmaf(a45.x, ew(w45.x, k_base + 4), s);
  s = fmaf(a45.y, ew(w45.y, k_base + 5), s);
  s = fmaf(a67.x, ew(w67.x, k_base + 6), s);
  s = fmaf(a67.y, ew(w67.y, k_base + 7), s);
  return s;
}

// Dot 4 split half2 weight values [(k0,k4),(k1,k5),(k2,k6),(k3,k7)] with
// linear uint4 activations [(a0,a1),(a2,a3),(a4,a5),(a6,a7)] in FP32.
template <bool HasZp>
static __device__ __forceinline__ float dot8_h2_split04_f32(
    half2 h04, half2 h15, half2 h26, half2 h37, uint4 a_vec, float scale,
    float zp) {
  const float2 w04 = __half22float2(h04);
  const float2 w15 = __half22float2(h15);
  const float2 w26 = __half22float2(h26);
  const float2 w37 = __half22float2(h37);
  const float2 a01 = __half22float2(*reinterpret_cast<const half2*>(&a_vec.x));
  const float2 a23 = __half22float2(*reinterpret_cast<const half2*>(&a_vec.y));
  const float2 a45 = __half22float2(*reinterpret_cast<const half2*>(&a_vec.z));
  const float2 a67 = __half22float2(*reinterpret_cast<const half2*>(&a_vec.w));
  float s = 0.0f;
  if constexpr (HasZp) {
    s = fmaf(a01.x, w04.x - zp, s);
    s = fmaf(a01.y, w15.x - zp, s);
    s = fmaf(a23.x, w26.x - zp, s);
    s = fmaf(a23.y, w37.x - zp, s);
    s = fmaf(a45.x, w04.y - zp, s);
    s = fmaf(a45.y, w15.y - zp, s);
    s = fmaf(a67.x, w26.y - zp, s);
    s = fmaf(a67.y, w37.y - zp, s);
  } else {
    s = fmaf(a01.x, w04.x, s);
    s = fmaf(a01.y, w15.x, s);
    s = fmaf(a23.x, w26.x, s);
    s = fmaf(a23.y, w37.x, s);
    s = fmaf(a45.x, w04.y, s);
    s = fmaf(a45.y, w15.y, s);
    s = fmaf(a67.x, w26.y, s);
    s = fmaf(a67.y, w37.y, s);
  }
  return s * scale;
}

// Convert 4 linear decoded half2s into 8 FP16 values using exact FP32
// `scale * (float(q) - zp)` -> __floats2half2_rn (bit-exact across layouts).
template <bool HasZp>
static __device__ __forceinline__ uint4 pack_dequant8_f32_to_u4(
    half2 h01, half2 h23, half2 h45, half2 h67, float scale, float zp) {
  const float2 w01 = __half22float2(h01);
  const float2 w23 = __half22float2(h23);
  const float2 w45 = __half22float2(h45);
  const float2 w67 = __half22float2(h67);
  if constexpr (HasZp) {
    return make_uint4(
        pack_h2_u32(
            __floats2half2_rn(scale * (w01.x - zp), scale * (w01.y - zp))),
        pack_h2_u32(
            __floats2half2_rn(scale * (w23.x - zp), scale * (w23.y - zp))),
        pack_h2_u32(
            __floats2half2_rn(scale * (w45.x - zp), scale * (w45.y - zp))),
        pack_h2_u32(
            __floats2half2_rn(scale * (w67.x - zp), scale * (w67.y - zp))));
  } else {
    return make_uint4(
        pack_h2_u32(__floats2half2_rn(scale * w01.x, scale * w01.y)),
        pack_h2_u32(__floats2half2_rn(scale * w23.x, scale * w23.y)),
        pack_h2_u32(__floats2half2_rn(scale * w45.x, scale * w45.y)),
        pack_h2_u32(__floats2half2_rn(scale * w67.x, scale * w67.y)));
  }
}

// Warp-cooperative coalesced-along-K ROW_MAJOR/MARLIN dot product across up to
// MaxM (1..4) activation rows simultaneously (explicit scalars -> lmem == 0).
template <int Bits, int ZpMode, int MaxM>
static __device__ __forceinline__ void warp_dot_rowmajor_rows(
    const uint8_t* __restrict__ qweight, const half* __restrict__ scales,
    const void* __restrict__ qzeros, int row, int k, int eff_group,
    int num_groups, const half* a0, const half* a1, const half* a2,
    const half* a3, int lane, float& acc0, float& acc1, float& acc2,
    float& acc3) {
  constexpr bool kHasZp = (ZpMode != kZpSymmetric);
  acc0 = 0.0f;
  acc1 = 0.0f;
  acc2 = 0.0f;
  acc3 = 0.0f;

  const size_t row_w_bytes =
      (Bits == 4) ? static_cast<size_t>(k >> 1) : static_cast<size_t>(k);
  const uint8_t* w_row = qweight + static_cast<size_t>(row) * row_w_bytes;
  const half* sc_row = scales + static_cast<size_t>(row) * num_groups;

  if ((k & 7) == 0 && (eff_group & 7) == 0) {
    const int k_chunks = k >> 3;
    const int kc_per_group = eff_group >> 3;
    for (int kc = lane; kc < k_chunks; kc += 32) {
      const int g = kc / kc_per_group;
      const float sc = __half2float(__ldg(sc_row + g));
      const float zp =
          load_zp_row_major_f32<Bits, ZpMode>(qzeros, row, g, num_groups);
      half2 h0, h1, h2, h3;
      const int k_off = kc << 3;
      if constexpr (Bits == 4) {
        const uint32_t raw = load_u32_safe(w_row + static_cast<size_t>(kc) * 4u);
        dequant_u4x8_raw_to_h2_split<!kHasZp>(raw, h0, h1, h2, h3);
        acc0 += dot8_h2_split04_f32<kHasZp>(h0, h1, h2, h3,
                                            load_a8_safe(a0 + k_off), sc, zp);
        if constexpr (MaxM >= 2) {
          if (a1 != nullptr)
            acc1 += dot8_h2_split04_f32<kHasZp>(
                h0, h1, h2, h3, load_a8_safe(a1 + k_off), sc, zp);
        }
        if constexpr (MaxM >= 3) {
          if (a2 != nullptr)
            acc2 += dot8_h2_split04_f32<kHasZp>(
                h0, h1, h2, h3, load_a8_safe(a2 + k_off), sc, zp);
        }
        if constexpr (MaxM >= 4) {
          if (a3 != nullptr)
            acc3 += dot8_h2_split04_f32<kHasZp>(
                h0, h1, h2, h3, load_a8_safe(a3 + k_off), sc, zp);
        }
      } else {
        const uint2 raw = load_u2_safe(w_row + static_cast<size_t>(kc) * 8u);
        dequant_u8x8_to_h2<!kHasZp>(raw, h0, h1, h2, h3);
        acc0 += dot8_h2_linear_f32<kHasZp>(h0, h1, h2, h3,
                                           load_a8_safe(a0 + k_off), sc, zp);
        if constexpr (MaxM >= 2) {
          if (a1 != nullptr)
            acc1 += dot8_h2_linear_f32<kHasZp>(
                h0, h1, h2, h3, load_a8_safe(a1 + k_off), sc, zp);
        }
        if constexpr (MaxM >= 3) {
          if (a2 != nullptr)
            acc2 += dot8_h2_linear_f32<kHasZp>(
                h0, h1, h2, h3, load_a8_safe(a2 + k_off), sc, zp);
        }
        if constexpr (MaxM >= 4) {
          if (a3 != nullptr)
            acc3 += dot8_h2_linear_f32<kHasZp>(
                h0, h1, h2, h3, load_a8_safe(a3 + k_off), sc, zp);
        }
      }
    }
    return;
  }

  for (int ki = lane; ki < k; ki += 32) {
    const int g = ki / eff_group;
    const float sc = __half2float(__ldg(sc_row + g));
    const float zp =
        load_zp_row_major_f32<Bits, ZpMode>(qzeros, row, g, num_groups);
    float q_f = 0.0f;
    if constexpr (Bits == 4) {
      const uint8_t b = __ldg(w_row + (ki >> 1));
      q_f = static_cast<float>((ki & 1) ? ((b >> 4) & 0x0Fu) : (b & 0x0Fu));
    } else {
      q_f = static_cast<float>(__ldg(w_row + ki));
    }
    const float w = sc * (q_f - zp);
    acc0 = fmaf(__half2float(__ldg(a0 + ki)), w, acc0);
    if constexpr (MaxM >= 2) {
      if (a1 != nullptr) acc1 = fmaf(__half2float(__ldg(a1 + ki)), w, acc1);
    }
    if constexpr (MaxM >= 3) {
      if (a2 != nullptr) acc2 = fmaf(__half2float(__ldg(a2 + ki)), w, acc2);
    }
    if constexpr (MaxM >= 4) {
      if (a3 != nullptr) acc3 = fmaf(__half2float(__ldg(a3 + ki)), w, acc3);
    }
  }
}

// ============================================================================
// Cross-TU Internal Host Launchers (CUDA_SEPARABLE_COMPILATION OFF)
// ============================================================================

OnecatStatus launch_wna16_decode(const OnecatGemmWna16Desc* desc,
                                 int32_t eff_group, int32_t num_groups,
                                 cudaStream_t cu_stream);

OnecatStatus launch_dequant_wna16_slice(
    const void* qweight, const void* scales, const void* qzeros, half* out_fp16,
    int32_t n_total, int32_t n_offset, int32_t n_count, int32_t k, int32_t bits,
    int32_t eff_group, int32_t num_groups, bool has_zero_point,
    bool zeros_are_fp16, OnecatQuantLayout layout, cudaStream_t cu_stream);

}  // namespace onecat::sm70::wna16_detail
