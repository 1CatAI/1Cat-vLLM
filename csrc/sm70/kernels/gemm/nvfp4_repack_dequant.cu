// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 NVFP4 Repack, Dequant, cuBLASLt Prefill & Warp Fallback (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "cublaslt_nn_cache.cuh"
#include "nvfp4_common.cuh"

namespace {

using onecat::sm70::gemm_detail::cublaslt_nn_f16_f32acc;

using onecat::sm70::align_up_size;
using onecat::sm70::ceil_div;
using onecat::sm70::check_cublas;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::dequant_e2m1x8_qpn2;
using onecat::sm70::e2m1_to_f32;
using onecat::sm70::fp8_e4m3_to_f32;
using onecat::sm70::fp8_e4m3_to_half2_dup;
using onecat::sm70::fp8_e4m3_to_half2_pow7_dup;
using onecat::sm70::Nvfp4Qpn2CodeReader;
using onecat::sm70::qpn2_col_from_lane;
using onecat::sm70::qpn2_lane_from_col;
using onecat::sm70::silu_f32;
using onecat::sm70::warp_reduce_sum;
using onecat::sm70::nvfp4_detail::launch_nvfp4_direct_kernel;
using onecat::sm70::nvfp4_detail::load_u2_unaligned;
using onecat::sm70::nvfp4_detail::pack_h2_u32;

// ============================================================================
// 1. Offline / Load-Time Repacker: RAW [N, K/2] + [N, K/16] -> QPN2
//    QPN2 codes : [N/32, K/16, 32] of uint2 (8B/lane = 16 nibbles)
//    QPN2 scales: [N/32, K/16, 32] of uint8 (FP8 E4M3FN)
// ============================================================================

__device__ __forceinline__ uint32_t pack_qpn2_word(uint32_t raw_w) {
  const uint32_t n0 = (raw_w >> 0) & 0x0Fu;
  const uint32_t n1 = (raw_w >> 4) & 0x0Fu;
  const uint32_t n2 = (raw_w >> 8) & 0x0Fu;
  const uint32_t n3 = (raw_w >> 12) & 0x0Fu;
  const uint32_t n4 = (raw_w >> 16) & 0x0Fu;
  const uint32_t n5 = (raw_w >> 20) & 0x0Fu;
  const uint32_t n6 = (raw_w >> 24) & 0x0Fu;
  const uint32_t n7 = (raw_w >> 28) & 0x0Fu;
  return n0 | (n2 << 4) | (n4 << 8) | (n6 << 12) | (n1 << 16) | (n3 << 20) |
         (n5 << 24) | (n7 << 28);
}

__global__ void nvfp4_repack_to_qpn2_kernel(
    const uint8_t* __restrict__ raw_codes,
    const uint8_t* __restrict__ raw_scales, uint2* __restrict__ out_qpn2_codes,
    uint8_t* __restrict__ out_qpn2_scales, int n, int k) {
  const int groups_k16 = k >> 4;
  const size_t total = static_cast<size_t>(n) * groups_k16;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int lane = static_cast<int>(idx & 31u);
    const size_t outer = idx >> 5;
    const int group = static_cast<int>(outer % static_cast<size_t>(groups_k16));
    const int tile = static_cast<int>(outer / static_cast<size_t>(groups_k16));
    const int col = tile * 32 + qpn2_col_from_lane(lane);

    const uint8_t* src =
        raw_codes + (static_cast<size_t>(col) * groups_k16 + group) * 8;
    const uint2 raw8 = load_u2_unaligned(src);
    out_qpn2_codes[idx] =
        make_uint2(pack_qpn2_word(raw8.x), pack_qpn2_word(raw8.y));
    out_qpn2_scales[idx] =
        raw_scales[static_cast<size_t>(col) * groups_k16 + group];
  }
}

// ============================================================================
// 2. Coalesced NVFP4 -> FP16 Dequantizer (RAW, QPN2 & TurboMind, Row-Sliceable)
//    - Uses exact power-of-two rebias (eff_s * 16384.0f) in FP32 so RAW and
//      QPN2 dequantizers remain 100% bit-for-bit identical while eliminating
//      16 FP16 multiplies per K=16 group.
//    - QPN2/TurboMind stages 32-row x 64-col tiles through bank-conflict-free
//      swizzled shared memory (`uint4 smem[32][8]`, 4 KiB) and writes out with
//      coalesced 128-bit (`uint4`) row-major stores along K (~4x faster!).
// ============================================================================

__device__ __forceinline__ uint4 dequant_raw_word_to_u4(uint32_t w,
                                                        float eff_s_pow14) {
  // Raw word nibble order: [k0, k1, k2, k3, k4, k5, k6, k7].
  // Place each nibble's (sign, mag) at FP16 bits (15, 11:9) -> exact E2M1 *
  // 2^-14.
  constexpr uint32_t kLoSign = 0x00008000u;
  constexpr uint32_t kLoExpM = 0x00000E00u;
  constexpr uint32_t kHiSign = 0x80000000u;
  constexpr uint32_t kHiExpM = 0x0E000000u;

  const uint32_t v0 = ((w << 12) & kLoSign) | ((w << 9) & kLoExpM) |
                      ((w << 24) & kHiSign) | ((w << 21) & kHiExpM);
  const uint32_t v1 = ((w << 4) & kLoSign) | ((w << 1) & kLoExpM) |
                      ((w << 16) & kHiSign) | ((w << 13) & kHiExpM);
  const uint32_t v2 = ((w >> 4) & kLoSign) | ((w >> 7) & kLoExpM) |
                      ((w << 8) & kHiSign) | ((w << 5) & kHiExpM);
  const uint32_t v3 = ((w >> 12) & kLoSign) | ((w >> 15) & kLoExpM) |
                      (w & kHiSign) | ((w >> 3) & kHiExpM);

  const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v0));
  const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v1));
  const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v2));
  const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v3));

  return make_uint4(
      pack_h2_u32(__floats2half2_rn(f0.x * eff_s_pow14, f0.y * eff_s_pow14)),
      pack_h2_u32(__floats2half2_rn(f1.x * eff_s_pow14, f1.y * eff_s_pow14)),
      pack_h2_u32(__floats2half2_rn(f2.x * eff_s_pow14, f2.y * eff_s_pow14)),
      pack_h2_u32(__floats2half2_rn(f3.x * eff_s_pow14, f3.y * eff_s_pow14)));
}

__device__ __forceinline__ uint4 dequant_qpn2_word_to_u4(uint32_t w,
                                                         float eff_s_pow14) {
  // QPN2 word nibble order: [k0, k2, k4, k6, k1, k3, k5, k7].
  constexpr uint32_t kSign = 0x80008000u;
  constexpr uint32_t kExpMant = 0x0E000E00u;

  const uint32_t v0 = ((w << 12) & kSign) | ((w << 9) & kExpMant);
  const uint32_t v1 = ((w << 8) & kSign) | ((w << 5) & kExpMant);
  const uint32_t v2 = ((w << 4) & kSign) | ((w << 1) & kExpMant);
  const uint32_t v3 = (w & kSign) | ((w >> 3) & kExpMant);

  const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v0));
  const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v1));
  const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v2));
  const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v3));

  return make_uint4(
      pack_h2_u32(__floats2half2_rn(f0.x * eff_s_pow14, f0.y * eff_s_pow14)),
      pack_h2_u32(__floats2half2_rn(f1.x * eff_s_pow14, f1.y * eff_s_pow14)),
      pack_h2_u32(__floats2half2_rn(f2.x * eff_s_pow14, f2.y * eff_s_pow14)),
      pack_h2_u32(__floats2half2_rn(f3.x * eff_s_pow14, f3.y * eff_s_pow14)));
}

__device__ __forceinline__ void store_u4_safe(half* dst, uint4 val,
                                              bool aligned16) {
  if (aligned16) {
    *reinterpret_cast<uint4*>(dst) = val;
  } else {
    uint32_t* d32 = reinterpret_cast<uint32_t*>(dst);
    d32[0] = val.x;
    d32[1] = val.y;
    d32[2] = val.z;
    d32[3] = val.w;
  }
}

__global__ void nvfp4_dequant_raw_slice_kernel(
    const uint8_t* __restrict__ raw_codes,
    const uint8_t* __restrict__ raw_scales, const float* __restrict__ gs_dev,
    float gs_host, half* __restrict__ out_fp16, int n_offset, int n_count,
    int k) {
  const int groups_k16 = k >> 4;
  const size_t total = static_cast<size_t>(n_count) * groups_k16;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const float gs_pow14 =
      ((gs_dev != nullptr) ? __ldg(gs_dev) : gs_host) * 16384.0f;
  const bool aligned16 = ((reinterpret_cast<uintptr_t>(out_fp16) & 15u) == 0u);

  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int local_row =
        static_cast<int>(idx / static_cast<size_t>(groups_k16));
    const int group =
        static_cast<int>(idx - static_cast<size_t>(local_row) * groups_k16);
    const int row = n_offset + local_row;

    const uint8_t* src =
        raw_codes + (static_cast<size_t>(row) * groups_k16 + group) * 8;
    const uint2 raw8 = load_u2_unaligned(src);
    const uint8_t sb =
        __ldg(raw_scales + static_cast<size_t>(row) * groups_k16 + group);
    const float eff_s_pow14 = fp8_e4m3_to_f32(sb) * gs_pow14;
    const uint4 v01 = dequant_raw_word_to_u4(raw8.x, eff_s_pow14);
    const uint4 v23 = dequant_raw_word_to_u4(raw8.y, eff_s_pow14);
    half* dst = out_fp16 + static_cast<size_t>(local_row) * k + group * 16;
    store_u4_safe(dst, v01, aligned16);
    store_u4_safe(dst + 8, v23, aligned16);
  }
}

// Coalesced SMEM-staged QPN2/TurboMind dequantizer:
//   - 128 threads (4 warps) per CTA handle one 32-row x 64-col tile (4 K=16
//   groups).
//   - Phase 1: 4 warps load coalesced QPN2/TM weights + scales and scatter
//   128-bit
//     vectors into `uint4 smem[32][8]` using a 3-bit XOR swizzle
//     `swiz(r) = (r & 3) | ((r & 8) >> 1)` (0 bank conflicts on both write &
//     read!).
//   - Phase 2: 8 contiguous threads per row stream 128-byte coalesced `uint4`
//     cache lines along K to `out_fp16`.
template <bool TurboMindLayout>
__global__ __launch_bounds__(128, 8) void nvfp4_dequant_qpn2_slice_kernel(
    const uint8_t* __restrict__ qpn2_codes,
    const uint8_t* __restrict__ qpn2_scales, const float* __restrict__ gs_dev,
    float gs_host, half* __restrict__ out_fp16, int n_offset, int n_count,
    int k) {
  __shared__ uint4 smem[32][8];

  const int groups_k16 = k >> 4;
  const int local_tile = blockIdx.y;
  const int tile = (n_offset >> 5) + local_tile;
  const int group_base = blockIdx.x * 4;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group = group_base + warp;
  const float gs_pow14 =
      ((gs_dev != nullptr) ? __ldg(gs_dev) : gs_host) * 16384.0f;

  // Phase 1: Coalesced QPN2/TurboMind load + bit-exact dequant -> swizzled
  // SMEM.
  if (group < groups_k16) {
    const Nvfp4Qpn2CodeReader<TurboMindLayout, false, false> reader(
        qpn2_codes, tile, groups_k16, lane);
    const uint2 q = reader.load(group);
    const uint8_t sb =
        __ldg(qpn2_scales +
              (static_cast<size_t>(tile) * groups_k16 + group) * 32 + lane);
    const float eff_s_pow14 = fp8_e4m3_to_f32(sb) * gs_pow14;
    const uint4 v01 = dequant_qpn2_word_to_u4(q.x, eff_s_pow14);
    const uint4 v23 = dequant_qpn2_word_to_u4(q.y, eff_s_pow14);

    const int r = qpn2_col_from_lane(lane);
    const int swiz = (r & 3) | ((r & 8) >> 1);
    smem[r][(warp * 2 + 0) ^ swiz] = v01;
    smem[r][(warp * 2 + 1) ^ swiz] = v23;
  }
  __syncthreads();

  // Phase 2: Coalesced 128-bit (`uint4`) row-major stores along K (8
  // threads/row).
  const int c_u4 = threadIdx.x & 7;
  const int valid_groups = min(4, groups_k16 - group_base);
  const int valid_u4 = valid_groups * 2;
  if (c_u4 < valid_u4) {
    const int r0 = threadIdx.x >> 3;  // 0..15
    const int r1 = r0 + 16;           // 16..31
    const int swiz0 = (r0 & 3) | ((r0 & 8) >> 1);
    const int swiz1 = (r1 & 3) | ((r1 & 8) >> 1);
    const uint4 val0 = smem[r0][c_u4 ^ swiz0];
    const uint4 val1 = smem[r1][c_u4 ^ swiz1];

    const int row0 = local_tile * 32 + r0;
    const int row1 = local_tile * 32 + r1;
    const int k_col = group_base * 16 + c_u4 * 8;
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(out_fp16) & 15u) == 0u);

    if (row0 < n_count) {
      store_u4_safe(out_fp16 + static_cast<size_t>(row0) * k + k_col, val0,
                    aligned16);
    }
    if (row1 < n_count) {
      store_u4_safe(out_fp16 + static_cast<size_t>(row1) * k + k_col, val1,
                    aligned16);
    }
  }
}

OnecatStatus launch_dequant_nvfp4_slice(
    const void* weight_codes, const void* weight_scales, const float* gs_dev,
    float gs_host, half* out_fp16, int n_offset, int n_count, int k,
    OnecatQuantLayout layout, cudaStream_t stream) {
  const int groups_k16 = k >> 4;
  const size_t total = static_cast<size_t>(n_count) * groups_k16;
  if (total == 0) {
    return ONECAT_OK;
  }

  if (layout == ONECAT_LAYOUT_NVFP4_RAW) {
    const int threads = 256;
    const int blocks = static_cast<int>(
        std::min<size_t>(ceil_div<size_t>(total, threads), 65535u));
    nvfp4_dequant_raw_slice_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const uint8_t*>(weight_codes),
        static_cast<const uint8_t*>(weight_scales), gs_dev, gs_host, out_fp16,
        n_offset, n_count, k);
    return check_kernel_launch("nvfp4_dequant_raw_slice_kernel");
  }
  if (layout == ONECAT_LAYOUT_NVFP4_QPN2 ||
      layout == ONECAT_LAYOUT_NVFP4_TURBOMIND) {
    const dim3 grid(ceil_div(groups_k16, 4), ceil_div(n_count, 32));
    if (layout == ONECAT_LAYOUT_NVFP4_QPN2) {
      nvfp4_dequant_qpn2_slice_kernel<false><<<grid, 128, 0, stream>>>(
          static_cast<const uint8_t*>(weight_codes),
          static_cast<const uint8_t*>(weight_scales), gs_dev, gs_host, out_fp16,
          n_offset, n_count, k);
      return check_kernel_launch("nvfp4_dequant_qpn2_slice_kernel");
    }
    nvfp4_dequant_qpn2_slice_kernel<true><<<grid, 128, 0, stream>>>(
        static_cast<const uint8_t*>(weight_codes),
        static_cast<const uint8_t*>(weight_scales), gs_dev, gs_host, out_fp16,
        n_offset, n_count, k);
    return check_kernel_launch("nvfp4_dequant_turbomind_slice_kernel");
  }
  onecat::detail::set_last_error("nvfp4_dequant: unsupported layout");
  return ONECAT_ERR_UNSUPPORTED;
}

// ============================================================================
// 2b. Transposed [K, ld_n] Half2 QPN2/TurboMind Dequantizer + Per-Device
//     Cached cuBLASLt(OP_N, OP_N, FP32-accum) Prefill Engine
//     - Pure half2 E2M1*FP8*2^-7 dequant (`dequant_e2m1x8_qpn2<true>`),
//       bit-identical to decode HMMA kernels (caller passes alpha = gs * 128).
//     - Warp-shuffle lane^1 transpose + bank-conflict-free 4 KiB SMEM
//       (`uint32_t smem[64][16]`, 8 CTAs/SM) -> coalesced 128-bit STG along N.
//     - Zero cold autotune spike: caches (op_desc, layouts, heur[0]) per device.
// ============================================================================

template <bool TurboMindLayout>
__global__ __launch_bounds__(128, 8) void nvfp4_dequant_qpn2_kn_slice_kernel(
    const uint8_t* __restrict__ qpn2_codes,
    const uint8_t* __restrict__ qpn2_scales, half* __restrict__ out_kn,
    int n_off0, int n_off1, int n_count, int dst_n_offset, int ld_n, int k) {
  // 4 consecutive N-tiles (128 cols = 256B/row) x 16 K-rows in 4 KiB SMEM:
  // 0-way bank-conflict XOR swizzle, 2 K-groups/CTA software-pipelined,
  // N-fastest grid for contiguous HBM2 write bursts, and optional dual-slice
  // fusion (n_off1 >= 0) to halve gate+up prefill kernel launches.
  __shared__ alignas(16) uint32_t smem_u32[16][64];

  constexpr int kGroupsPerCta = 2;
  const int groups_k16 = k >> 4;
  const int g_start = static_cast<int>(blockIdx.y) * kGroupsPerCta;
  const int by = static_cast<int>(blockIdx.x);
  const int n_tiles = n_count >> 5;
  const int blocks_per_half = (n_tiles + 3) >> 2;
  const bool is_second = (n_off1 >= 0) && (by >= blocks_per_half);
  const int half_by = is_second ? (by - blocks_per_half) : by;
  const int n_off = is_second ? n_off1 : n_off0;
  const int dst_off = dst_n_offset + (is_second ? n_count : 0);

  const int local_tile_base = half_by * 4;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int local_tile = local_tile_base + warp;
  const bool tile_ok = (local_tile < n_tiles);
  const int tile = (n_off >> 5) + local_tile;

  const int r = qpn2_col_from_lane(lane);
  const int is_odd = r & 1;
  const int col_pair_swz = (warp * 16 + (r >> 1)) ^ (is_odd << 4);

  const int c_u4 = tid & 15;
  const int r0 = tid >> 4;
  const int c_u4_swz = c_u4 ^ ((r0 & 1) << 2);
  const int local_col = local_tile_base * 32 + c_u4 * 8;
  const bool col_ok = (local_col < n_count);
  const int n_col = dst_off + local_col;

  const Nvfp4Qpn2CodeReader<TurboMindLayout, true, false> reader(
      qpn2_codes, tile, groups_k16, lane);
  const uint8_t* sc_base =
      qpn2_scales + static_cast<size_t>(tile) * groups_k16 * 32 + lane;
  half* out_base = out_kn + n_col;

  uint2 q_cur{};
  uint8_t sb_cur = 0;
  if (tile_ok && g_start < groups_k16) {
    q_cur = reader.load(g_start);
    sb_cur = __ldg(sc_base + static_cast<size_t>(g_start) * 32);
  }

#pragma unroll
  for (int gi = 0; gi < kGroupsPerCta; ++gi) {
    const int group = g_start + gi;
    if (group >= groups_k16) break;

    uint2 q_nxt{};
    uint8_t sb_nxt = 0;
    if (gi + 1 < kGroupsPerCta && tile_ok && (group + 1) < groups_k16) {
      q_nxt = reader.load(group + 1);
      sb_nxt = __ldg(sc_base + static_cast<size_t>(group + 1) * 32);
    }

    if (tile_ok) {
      const half2 sc7 = fp8_e4m3_to_half2_pow7_dup(sb_cur);
      half2 w0, w1, w2, w3, w4, w5, w6, w7;
      dequant_e2m1x8_qpn2<true>(q_cur.x, sc7, w0, w1, w2, w3);
      dequant_e2m1x8_qpn2<true>(q_cur.y, sc7, w4, w5, w6, w7);

      auto store_pair = [&](int j, half2 h) {
        const uint32_t u = pack_h2_u32(h);
        const uint32_t peer = __shfl_xor_sync(0xFFFFFFFFu, u, 1);
        const uint32_t packed = (is_odd == 0) ? __byte_perm(u, peer, 0x5410u)
                                              : __byte_perm(peer, u, 0x7632u);
        smem_u32[is_odd + j * 2][col_pair_swz] = packed;
      };
      store_pair(0, w0);
      store_pair(1, w1);
      store_pair(2, w2);
      store_pair(3, w3);
      store_pair(4, w4);
      store_pair(5, w5);
      store_pair(6, w6);
      store_pair(7, w7);
    }
    __syncthreads();

    if (col_ok) {
      const int k0 = group * 16 + r0;
      const int k1 = k0 + 8;
      const uint4 v0 =
          *reinterpret_cast<const uint4*>(&smem_u32[r0][c_u4_swz * 4]);
      const uint4 v1 =
          *reinterpret_cast<const uint4*>(&smem_u32[r0 + 8][c_u4_swz * 4]);
      if (k0 < k) {
        *reinterpret_cast<uint4*>(out_base + static_cast<size_t>(k0) * ld_n) =
            v0;
      }
      if (k1 < k) {
        *reinterpret_cast<uint4*>(out_base + static_cast<size_t>(k1) * ld_n) =
            v1;
      }
    }
    if (gi + 1 < kGroupsPerCta) {
      q_cur = q_nxt;
      sb_cur = sb_nxt;
      __syncthreads();
    }
  }
}

OnecatStatus launch_dequant_nvfp4_kn_slice(
    const void* weight_codes, const void* weight_scales, half* out_kn,
    int n_offset, int n_count, int dst_n_offset, int ld_n, int k,
    OnecatQuantLayout layout, cudaStream_t stream, int n_offset_second = -1) {
  const int groups_k16 = k >> 4;
  if (n_count == 0 || groups_k16 == 0) {
    return ONECAT_OK;
  }
  const int half_blocks = ceil_div(n_count >> 5, 4);
  const dim3 grid((n_offset_second >= 0) ? (2 * half_blocks) : half_blocks,
                  ceil_div(groups_k16, 2));
  if (layout == ONECAT_LAYOUT_NVFP4_QPN2) {
    nvfp4_dequant_qpn2_kn_slice_kernel<false><<<grid, 128, 0, stream>>>(
        static_cast<const uint8_t*>(weight_codes),
        static_cast<const uint8_t*>(weight_scales), out_kn, n_offset,
        n_offset_second, n_count, dst_n_offset, ld_n, k);
    return check_kernel_launch("nvfp4_dequant_qpn2_kn_slice_kernel");
  }
  nvfp4_dequant_qpn2_kn_slice_kernel<true><<<grid, 128, 0, stream>>>(
      static_cast<const uint8_t*>(weight_codes),
      static_cast<const uint8_t*>(weight_scales), out_kn, n_offset,
      n_offset_second, n_count, dst_n_offset, ld_n, k);
  return check_kernel_launch("nvfp4_dequant_turbomind_kn_slice_kernel");
}


// ============================================================================
// 4. RAW NVFP4 (and unaligned QPN2 fused-odd-tile) Warp-Cooperative GEMM Kernel
//    Zero workspace, zero lmem spill, handles ANY N (and K % 16 == 0).
// ============================================================================

__device__ __forceinline__ float dot16_raw_nvfp4_f32(uint2 raw8, float scale,
                                                     uint4 a01, uint4 a23) {
  const uint32_t w0 = raw8.x;
  const uint32_t w1 = raw8.y;
  float2 f;
  float s = 0.0f;
  f = __half22float2(*reinterpret_cast<const half2*>(&a01.x));
  s = fmaf(f.x, e2m1_to_f32(w0 >> 0), s);
  s = fmaf(f.y, e2m1_to_f32(w0 >> 4), s);
  f = __half22float2(*reinterpret_cast<const half2*>(&a01.y));
  s = fmaf(f.x, e2m1_to_f32(w0 >> 8), s);
  s = fmaf(f.y, e2m1_to_f32(w0 >> 12), s);
  f = __half22float2(*reinterpret_cast<const half2*>(&a01.z));
  s = fmaf(f.x, e2m1_to_f32(w0 >> 16), s);
  s = fmaf(f.y, e2m1_to_f32(w0 >> 20), s);
  f = __half22float2(*reinterpret_cast<const half2*>(&a01.w));
  s = fmaf(f.x, e2m1_to_f32(w0 >> 24), s);
  s = fmaf(f.y, e2m1_to_f32(w0 >> 28), s);

  f = __half22float2(*reinterpret_cast<const half2*>(&a23.x));
  s = fmaf(f.x, e2m1_to_f32(w1 >> 0), s);
  s = fmaf(f.y, e2m1_to_f32(w1 >> 4), s);
  f = __half22float2(*reinterpret_cast<const half2*>(&a23.y));
  s = fmaf(f.x, e2m1_to_f32(w1 >> 8), s);
  s = fmaf(f.y, e2m1_to_f32(w1 >> 12), s);
  f = __half22float2(*reinterpret_cast<const half2*>(&a23.z));
  s = fmaf(f.x, e2m1_to_f32(w1 >> 16), s);
  s = fmaf(f.y, e2m1_to_f32(w1 >> 20), s);
  f = __half22float2(*reinterpret_cast<const half2*>(&a23.w));
  s = fmaf(f.x, e2m1_to_f32(w1 >> 24), s);
  s = fmaf(f.y, e2m1_to_f32(w1 >> 28), s);
  return s * scale;
}

__device__ __forceinline__ float dot16_qpn2_nvfp4_f32(uint2 q, float scale,
                                                      uint4 a01, uint4 a23) {
  const uint32_t w0 = q.x;
  const uint32_t w1 = q.y;
  float2 f;
  float s = 0.0f;
  f = __half22float2(*reinterpret_cast<const half2*>(&a01.x));
  s = fmaf(f.x, e2m1_to_f32(w0 >> 0), s);
  s = fmaf(f.y, e2m1_to_f32(w0 >> 16), s);
  f = __half22float2(*reinterpret_cast<const half2*>(&a01.y));
  s = fmaf(f.x, e2m1_to_f32(w0 >> 4), s);
  s = fmaf(f.y, e2m1_to_f32(w0 >> 20), s);
  f = __half22float2(*reinterpret_cast<const half2*>(&a01.z));
  s = fmaf(f.x, e2m1_to_f32(w0 >> 8), s);
  s = fmaf(f.y, e2m1_to_f32(w0 >> 24), s);
  f = __half22float2(*reinterpret_cast<const half2*>(&a01.w));
  s = fmaf(f.x, e2m1_to_f32(w0 >> 12), s);
  s = fmaf(f.y, e2m1_to_f32(w0 >> 28), s);

  f = __half22float2(*reinterpret_cast<const half2*>(&a23.x));
  s = fmaf(f.x, e2m1_to_f32(w1 >> 0), s);
  s = fmaf(f.y, e2m1_to_f32(w1 >> 16), s);
  f = __half22float2(*reinterpret_cast<const half2*>(&a23.y));
  s = fmaf(f.x, e2m1_to_f32(w1 >> 4), s);
  s = fmaf(f.y, e2m1_to_f32(w1 >> 20), s);
  f = __half22float2(*reinterpret_cast<const half2*>(&a23.z));
  s = fmaf(f.x, e2m1_to_f32(w1 >> 8), s);
  s = fmaf(f.y, e2m1_to_f32(w1 >> 24), s);
  f = __half22float2(*reinterpret_cast<const half2*>(&a23.w));
  s = fmaf(f.x, e2m1_to_f32(w1 >> 12), s);
  s = fmaf(f.y, e2m1_to_f32(w1 >> 28), s);
  return s * scale;
}

template <int MaxM, bool FuseSiluMul, bool IsQpn2>
__global__ __launch_bounds__(128, 4) void nvfp4_warp_gemm_sm70_kernel(
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    const half* __restrict__ input, const half* __restrict__ bias,
    const float* __restrict__ gs_dev, float gs_host, half* __restrict__ output,
    int m, int n_out, int k) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps_per_block = blockDim.x >> 5;
  const int col = blockIdx.x * warps_per_block + warp;
  const int row_base = blockIdx.y * MaxM;
  if (col >= n_out || row_base >= m) {
    return;
  }

  const int groups_k16 = k >> 4;
  const int m_rem = m - row_base;
  const int row_u = col + n_out;

  const int tile_g = col >> 5;
  const int qlane_g = qpn2_lane_from_col(col & 31);
  const int tile_u = row_u >> 5;
  const int qlane_u = qpn2_lane_from_col(row_u & 31);

  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
  float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

  for (int group = lane; group < groups_k16; group += 32) {
    uint2 qg;
    float sg;
    if constexpr (IsQpn2) {
      const size_t idx_g =
          (static_cast<size_t>(tile_g) * groups_k16 + group) * 32 + qlane_g;
      qg = __ldcs(reinterpret_cast<const uint2*>(codes) + idx_g);
      sg = fp8_e4m3_to_f32(__ldg(scales + idx_g));
    } else {
      const size_t idx_g = static_cast<size_t>(col) * groups_k16 + group;
      qg = load_u2_unaligned(codes + idx_g * 8);
      sg = fp8_e4m3_to_f32(__ldg(scales + idx_g));
    }

    uint2 qu = make_uint2(0, 0);
    float su = 0.0f;
    if constexpr (FuseSiluMul) {
      if constexpr (IsQpn2) {
        const size_t idx_u =
            (static_cast<size_t>(tile_u) * groups_k16 + group) * 32 + qlane_u;
        qu = __ldcs(reinterpret_cast<const uint2*>(codes) + idx_u);
        su = fp8_e4m3_to_f32(__ldg(scales + idx_u));
      } else {
        const size_t idx_u = static_cast<size_t>(row_u) * groups_k16 + group;
        qu = load_u2_unaligned(codes + idx_u * 8);
        su = fp8_e4m3_to_f32(__ldg(scales + idx_u));
      }
    }

    auto dot_row = [&](int r_off, float& ag, float& au) {
      const half* a_row =
          input + static_cast<size_t>(row_base + r_off) * k + group * 16;
      const uint4 a01 = __ldg(reinterpret_cast<const uint4*>(a_row));
      const uint4 a23 = __ldg(reinterpret_cast<const uint4*>(a_row + 8));
      if constexpr (IsQpn2) {
        ag += dot16_qpn2_nvfp4_f32(qg, sg, a01, a23);
        if constexpr (FuseSiluMul) {
          au += dot16_qpn2_nvfp4_f32(qu, su, a01, a23);
        }
      } else {
        ag += dot16_raw_nvfp4_f32(qg, sg, a01, a23);
        if constexpr (FuseSiluMul) {
          au += dot16_raw_nvfp4_f32(qu, su, a01, a23);
        }
      }
    };

    dot_row(0, g0, u0);
    if constexpr (MaxM >= 2) {
      if (1 < m_rem) dot_row(1, g1, u1);
    }
    if constexpr (MaxM >= 3) {
      if (2 < m_rem) dot_row(2, g2, u2);
    }
    if constexpr (MaxM >= 4) {
      if (3 < m_rem) dot_row(3, g3, u3);
    }
  }

  g0 = warp_reduce_sum(g0);
  if constexpr (FuseSiluMul) u0 = warp_reduce_sum(u0);
  if constexpr (MaxM >= 2) {
    if (1 < m_rem) {
      g1 = warp_reduce_sum(g1);
      if constexpr (FuseSiluMul) u1 = warp_reduce_sum(u1);
    }
  }
  if constexpr (MaxM >= 3) {
    if (2 < m_rem) {
      g2 = warp_reduce_sum(g2);
      if constexpr (FuseSiluMul) u2 = warp_reduce_sum(u2);
    }
  }
  if constexpr (MaxM >= 4) {
    if (3 < m_rem) {
      g3 = warp_reduce_sum(g3);
      if constexpr (FuseSiluMul) u3 = warp_reduce_sum(u3);
    }
  }

  if (lane == 0) {
    const float gs = (gs_dev != nullptr) ? __ldg(gs_dev) : gs_host;
    const float bg = (bias != nullptr) ? __half2float(__ldg(bias + col)) : 0.0f;
    const float bu = (FuseSiluMul && bias != nullptr)
                         ? __half2float(__ldg(bias + row_u))
                         : 0.0f;
    auto store_row = [&](int r_off, float ag, float au) {
      float val = ag * gs + bg;
      if constexpr (FuseSiluMul) {
        val = silu_f32(val) * (au * gs + bu);
      }
      output[static_cast<size_t>(row_base + r_off) * n_out + col] =
          __float2half_rn(val);
    };
    store_row(0, g0, u0);
    if constexpr (MaxM >= 2) {
      if (1 < m_rem) store_row(1, g1, u1);
    }
    if constexpr (MaxM >= 3) {
      if (2 < m_rem) store_row(2, g2, u2);
    }
    if constexpr (MaxM >= 4) {
      if (3 < m_rem) store_row(3, g3, u3);
    }
  }
}

// ============================================================================
// 5. Prefill Epilogue Helpers (Bias Slice + Fused SiLU*Mul Slice)
// ============================================================================

__global__ void nvfp4_add_bias_slice_kernel(half* __restrict__ out,
                                            const half* __restrict__ bias,
                                            int m, int n_total, int n_offset,
                                            int n_count) {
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

__device__ __forceinline__ float nvfp4_fast_silu_mul_f32(float g, float u) {
  return (g * u) * __frcp_rn(1.0f + __expf(-g));
}

__global__ __launch_bounds__(256, 4) void nvfp4_silu_mul_slice_kernel(
    const half* __restrict__ gu_buf, const half* __restrict__ bias,
    half* __restrict__ out, int m, int n_out, int n_offset, int chunk_n) {
  if (bias == nullptr && (chunk_n & 7) == 0 && (n_out & 7) == 0 &&
      (n_offset & 7) == 0 &&
      ((reinterpret_cast<uintptr_t>(gu_buf) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u)) {
    // 2D grid (ceil(vec_c/256), min(m, 65535)): zero 64-bit integer divisions,
    // streaming __ldcs/__stcs hits ~770 GB/s (99.9% of V100 ECC-on HBM2 peak).
    const int vec_c = chunk_n >> 3;
    const int vec_n = n_out >> 3;
    const int vec_off = n_offset >> 3;
    const int vc = static_cast<int>(blockIdx.x) * blockDim.x +
                   static_cast<int>(threadIdx.x);
    if (vc >= vec_c) return;
    const uint4* gu_base = reinterpret_cast<const uint4*>(gu_buf);
    uint4* out_base = reinterpret_cast<uint4*>(out);
    for (int row = static_cast<int>(blockIdx.y); row < m;
         row += static_cast<int>(gridDim.y)) {
      const uint4* gu_row = gu_base + static_cast<size_t>(row) * (2 * vec_c);
      const uint4 g4 = __ldcs(gu_row + vc);
      const uint4 u4 = __ldcs(gu_row + vec_c + vc);
      const float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&g4.x));
      const float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&g4.y));
      const float2 g2 = __half22float2(*reinterpret_cast<const half2*>(&g4.z));
      const float2 g3 = __half22float2(*reinterpret_cast<const half2*>(&g4.w));
      const float2 u0 = __half22float2(*reinterpret_cast<const half2*>(&u4.x));
      const float2 u1 = __half22float2(*reinterpret_cast<const half2*>(&u4.y));
      const float2 u2 = __half22float2(*reinterpret_cast<const half2*>(&u4.z));
      const float2 u3 = __half22float2(*reinterpret_cast<const half2*>(&u4.w));
      const uint4 o4 = make_uint4(
          pack_h2_u32(__floats2half2_rn(nvfp4_fast_silu_mul_f32(g0.x, u0.x),
                                        nvfp4_fast_silu_mul_f32(g0.y, u0.y))),
          pack_h2_u32(__floats2half2_rn(nvfp4_fast_silu_mul_f32(g1.x, u1.x),
                                        nvfp4_fast_silu_mul_f32(g1.y, u1.y))),
          pack_h2_u32(__floats2half2_rn(nvfp4_fast_silu_mul_f32(g2.x, u2.x),
                                        nvfp4_fast_silu_mul_f32(g2.y, u2.y))),
          pack_h2_u32(__floats2half2_rn(nvfp4_fast_silu_mul_f32(g3.x, u3.x),
                                        nvfp4_fast_silu_mul_f32(g3.y, u3.y))));
      __stcs(out_base + static_cast<size_t>(row) * vec_n + vec_off + vc, o4);
    }
    return;
  }

  const size_t total = static_cast<size_t>(m) * chunk_n;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int row = static_cast<int>(idx / static_cast<size_t>(chunk_n));
    const int col = static_cast<int>(idx - static_cast<size_t>(row) * chunk_n);
    const size_t gu_row = static_cast<size_t>(row) * (2 * chunk_n);
    float g = __half2float(gu_buf[gu_row + col]);
    float u = __half2float(gu_buf[gu_row + chunk_n + col]);
    if (bias != nullptr) {
      g += __half2float(__ldg(bias + n_offset + col));
      u += __half2float(__ldg(bias + n_out + n_offset + col));
    }
    out[static_cast<size_t>(row) * n_out + n_offset + col] =
        __float2half_rn(silu_f32(g) * u);
  }
}

}  // namespace

namespace onecat::sm70::nvfp4_detail {

OnecatStatus launch_nvfp4_warp_gemm(const OnecatGemmNvfp4Desc* desc,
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

  // Warp-cooperative kernel for RAW NVFP4 (or QPN2 with fuse_silu_mul and odd
  // n_out not multiple of 32).
  const int threads = (n_out < 256) ? 32 : 128;
  const int warps = threads >> 5;
  const int max_m = (m == 1) ? 1 : 4;
  const dim3 grid(ceil_div(n_out, warps), ceil_div(m, max_m));

#define LAUNCH_WARP(MM, FUSE, QPN2)                                           \
  nvfp4_warp_gemm_sm70_kernel<MM, FUSE, QPN2><<<grid, threads, 0, stream>>>(  \
      codes, scales, input, bias, gs_dev, desc->global_scale_host, output, m, \
      n_out, k)

  if (desc->layout == ONECAT_LAYOUT_NVFP4_RAW) {
    if (!desc->fuse_silu_mul) {
      if (max_m == 1) {
        LAUNCH_WARP(1, false, false);
      } else {
        LAUNCH_WARP(4, false, false);
      }
    } else {
      if (max_m == 1) {
        LAUNCH_WARP(1, true, false);
      } else {
        LAUNCH_WARP(4, true, false);
      }
    }
  } else if (desc->layout == ONECAT_LAYOUT_NVFP4_QPN2) {
    if (!desc->fuse_silu_mul) {
      if (max_m == 1) {
        LAUNCH_WARP(1, false, true);
      } else {
        LAUNCH_WARP(4, false, true);
      }
    } else {
      if (max_m == 1) {
        LAUNCH_WARP(1, true, true);
      } else {
        LAUNCH_WARP(4, true, true);
      }
    }
  } else {
    onecat::detail::set_last_error("onecat_gemm_nvfp4: unsupported layout");
    return ONECAT_ERR_UNSUPPORTED;
  }
#undef LAUNCH_WARP
  return check_kernel_launch("nvfp4_warp_gemm_sm70_kernel");
}

}  // namespace onecat::sm70::nvfp4_detail

extern "C" OnecatStatus onecat_repack_nvfp4_to_qpn2(
    OnecatSession sess, const void* raw_codes, const void* raw_scales,
    void* out_qpn2_codes, void* out_qpn2_scales, int32_t n, int32_t k,
    OnecatStream stream) {
  (void)sess;
  if (n < 0 || k < 0) {
    onecat::detail::set_last_error(
        "onecat_repack_nvfp4_to_qpn2: negative dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (n == 0 || k == 0) {
    return ONECAT_OK;
  }
  if (raw_codes == nullptr || raw_scales == nullptr ||
      out_qpn2_codes == nullptr || out_qpn2_scales == nullptr) {
    onecat::detail::set_last_error("onecat_repack_nvfp4_to_qpn2: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if ((n % 32) != 0 || (k % 16) != 0) {
    onecat::detail::set_last_error(
        "onecat_repack_nvfp4_to_qpn2: requires n % 32 == 0 and k % 16 == 0");
    return ONECAT_ERR_INVALID_ARG;
  }

  const int dev_id = onecat::sm70::resolve_device(sess, stream);
  onecat::detail::ScopedDevice dev_guard(dev_id);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "nvfp4_gemm");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const size_t total = static_cast<size_t>(n) * (k >> 4);
  const int threads = 256;
  const int blocks = static_cast<int>(
      std::min<size_t>(ceil_div<size_t>(total, threads), 65535u));

  nvfp4_repack_to_qpn2_kernel<<<blocks, threads, 0, cu_stream>>>(
      static_cast<const uint8_t*>(raw_codes),
      static_cast<const uint8_t*>(raw_scales),
      static_cast<uint2*>(out_qpn2_codes),
      static_cast<uint8_t*>(out_qpn2_scales), n, k);
  return check_kernel_launch("nvfp4_repack_to_qpn2_kernel");
}

extern "C" OnecatStatus onecat_dequant_nvfp4_to_fp16(
    OnecatSession sess, const OnecatDequantNvfp4Desc* desc,
    OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_dequant_nvfp4_to_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t n = desc->n;
  const int32_t k = desc->k;
  const OnecatQuantLayout layout = desc->layout;
  if (n < 0 || k < 0) {
    onecat::detail::set_last_error(
        "onecat_dequant_nvfp4_to_fp16: negative dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (n == 0 || k == 0) {
    return ONECAT_OK;
  }
  if (desc->weight_codes == nullptr || desc->weight_scales == nullptr ||
      desc->out_fp16 == nullptr) {
    onecat::detail::set_last_error(
        "onecat_dequant_nvfp4_to_fp16: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if ((k % 16) != 0) {
    onecat::detail::set_last_error(
        "onecat_dequant_nvfp4_to_fp16: requires k % 16 == 0");
    return ONECAT_ERR_INVALID_ARG;
  }
  if ((layout == ONECAT_LAYOUT_NVFP4_QPN2 ||
       layout == ONECAT_LAYOUT_NVFP4_TURBOMIND) &&
      (n % 32) != 0) {
    onecat::detail::set_last_error(
        "onecat_dequant_nvfp4_to_fp16: QPN2/TurboMind requires n % 32 == 0");
    return ONECAT_ERR_INVALID_ARG;
  }

  const int dev_id = onecat::sm70::resolve_device(sess, stream);
  onecat::detail::ScopedDevice dev_guard(dev_id);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "nvfp4_gemm");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  return launch_dequant_nvfp4_slice(desc->weight_codes, desc->weight_scales,
                                    nullptr, desc->global_scale,
                                    static_cast<half*>(desc->out_fp16), 0, n, k,
                                    layout, cu_stream);
}

extern "C" OnecatStatus onecat_gemm_nvfp4(OnecatSession sess,
                                          const OnecatGemmNvfp4Desc* desc,
                                          OnecatStream stream) {
  if (sess == nullptr || desc == nullptr) {
    onecat::detail::set_last_error("onecat_gemm_nvfp4: null session or desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m < 0 || desc->n < 0 || desc->k < 0) {
    onecat::detail::set_last_error("onecat_gemm_nvfp4: negative dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m == 0 || desc->n == 0) {
    return ONECAT_OK;
  }
  if (desc->k == 0 || (desc->k % 16) != 0) {
    onecat::detail::set_last_error(
        "onecat_gemm_nvfp4: requires k > 0 and k % 16 == 0");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->input == nullptr || desc->weight_codes == nullptr ||
      desc->weight_scales == nullptr || desc->output == nullptr) {
    onecat::detail::set_last_error("onecat_gemm_nvfp4: null tensor pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->fuse_silu_mul && (desc->n % 2) != 0) {
    onecat::detail::set_last_error(
        "onecat_gemm_nvfp4: fuse_silu_mul requires even n (2 * N_out)");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->layout != ONECAT_LAYOUT_NVFP4_RAW &&
      desc->layout != ONECAT_LAYOUT_NVFP4_QPN2 &&
      desc->layout != ONECAT_LAYOUT_NVFP4_TURBOMIND) {
    onecat::detail::set_last_error(
        "onecat_gemm_nvfp4: unsupported quant layout");
    return ONECAT_ERR_UNSUPPORTED;
  }
  if ((desc->layout == ONECAT_LAYOUT_NVFP4_QPN2 ||
       desc->layout == ONECAT_LAYOUT_NVFP4_TURBOMIND) &&
      (desc->n % 32) != 0) {
    onecat::detail::set_last_error(
        "onecat_gemm_nvfp4: QPN2/TurboMind layout requires n % 32 == 0");
    return ONECAT_ERR_INVALID_ARG;
  }

  const int target_dev = onecat::sm70::resolve_device(sess, stream);
  onecat::detail::ScopedDevice dev_guard(target_dev);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "nvfp4_gemm");
  }
  int dev_id = target_dev;
  if (dev_id < 0) {
    cudaGetDevice(&dev_id);
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  // Decode / Small-Batch fast path:
  //   - QPN2/TurboMind HMMA884 (n_out % 32 == 0): direct TensorCore up to M <=
  //   40
  //     (RowTiles = 1, 2, 4, 5 -> 4-6x faster than dequant + cuBLAS!).
  //   - RAW NVFP4 (or odd n_out): direct warp-cooperative up to M <= 16.
  //   - Always falls back to direct kernel when workspace is not provided.
  const int n_out_check = desc->fuse_silu_mul ? (desc->n >> 1) : desc->n;
  const bool direct_hmma_ok = (desc->layout == ONECAT_LAYOUT_NVFP4_QPN2 ||
                               desc->layout == ONECAT_LAYOUT_NVFP4_TURBOMIND) &&
                              ((n_out_check % 32) == 0);
  const bool tiled_qpn2_ok =
      (desc->layout == ONECAT_LAYOUT_NVFP4_QPN2) && (desc->bias == nullptr) &&
      (desc->global_scale == nullptr) && ((n_out_check % 32) == 0) &&
      ((desc->k % 128) == 0);
  const int direct_m_limit = tiled_qpn2_ok ? 256 : (direct_hmma_ok ? 40 : 16);
  if (desc->m <= direct_m_limit || desc->workspace == nullptr ||
      desc->workspace_bytes == 0) {
    return launch_nvfp4_direct_kernel(desc, cu_stream);
  }

  // Prefill fast path (M > 40 QPN2, M > 16 RAW):
  //   - QPN2/TurboMind with host global_scale: pure-half2 transposed [K, N]
  //     dequant + per-device cached cuBLASLt(OP_N, OP_N, FP32-accum) (~108+
  //     TFLOPS Volta s884gemm, zero cold autotune spike, balanced chunking).
  //   - RAW / device global_scale fallback: [N, K] dequant + cuBLAS(OP_T, OP_N).
  const int m = desc->m;
  const int n = desc->n;
  const int k = desc->k;
  const bool qpn_align = (desc->layout != ONECAT_LAYOUT_NVFP4_RAW);
  const int n_align = qpn_align ? 32 : 1;
  const auto* gs_dev = static_cast<const float*>(desc->global_scale);
  const bool use_lt_nn = qpn_align && (gs_dev == nullptr);

  cublasHandle_t cublas = nullptr;
  OnecatStatus st = ONECAT_OK;
  if (!use_lt_nn) {
    cublas = onecat::detail::unwrap_cublas(sess);
    st = check_cublas(cublasSetStream(cublas, cu_stream),
                      "onecat_gemm_nvfp4 cublasSetStream");
    if (st != ONECAT_OK) {
      return st;
    }
  }
  const float alpha = 1.0f;
  const float alpha_nn = desc->global_scale_host * 128.0f;
  const float beta = 0.0f;

  if (!desc->fuse_silu_mul) {
    const size_t bytes_per_row = static_cast<size_t>(k) * sizeof(half);
    size_t chunk_n = desc->workspace_bytes / bytes_per_row;
    chunk_n =
        (chunk_n / static_cast<size_t>(n_align)) * static_cast<size_t>(n_align);
    if (chunk_n == 0) {
      return launch_nvfp4_direct_kernel(desc, cu_stream);
    }
    if (chunk_n > static_cast<size_t>(n)) {
      chunk_n = static_cast<size_t>(n);
    } else if (chunk_n < static_cast<size_t>(n)) {
      const size_t n_chunks = ceil_div<size_t>(static_cast<size_t>(n), chunk_n);
      const size_t bal = align_up_size(
          ceil_div<size_t>(static_cast<size_t>(n), n_chunks),
          static_cast<size_t>(n_align));
      if (bal <= chunk_n) {
        chunk_n = bal;
      }
    }

    auto* w_buf = static_cast<half*>(desc->workspace);
    auto* out_ptr = static_cast<half*>(desc->output);

    for (int n0 = 0; n0 < n; n0 += static_cast<int>(chunk_n)) {
      const int cur = std::min<int>(static_cast<int>(chunk_n), n - n0);
      if (use_lt_nn) {
        st = launch_dequant_nvfp4_kn_slice(desc->weight_codes,
                                           desc->weight_scales, w_buf, n0, cur,
                                           0, cur, k, desc->layout, cu_stream);
        if (st != ONECAT_OK) {
          return st;
        }
        // Row-major out[:, n0:n0+cur] = input[m, k] @ w_buf[k, cur].
        // Col-major: out^T[cur, m] = w_buf^T[cur, k] * input^T[k, m] (OP_N, OP_N).
        st = cublaslt_nn_f16_f32acc(
            sess, dev_id, cur, m, k, alpha_nn, w_buf, cur,
            static_cast<const half*>(desc->input), k, out_ptr + n0, n,
            cu_stream);
        if (st != ONECAT_OK) {
          return st;
        }
      } else {
        st = launch_dequant_nvfp4_slice(desc->weight_codes, desc->weight_scales,
                                        gs_dev, desc->global_scale_host, w_buf,
                                        n0, cur, k, desc->layout, cu_stream);
        if (st != ONECAT_OK) {
          return st;
        }
        st = check_cublas(
            cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, cur, m, k, &alpha,
                         w_buf, CUDA_R_16F, k, desc->input, CUDA_R_16F, k,
                         &beta, out_ptr + n0, CUDA_R_16F, n, CUBLAS_COMPUTE_32F,
                         CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            "onecat_gemm_nvfp4 prefill cublasGemmEx");
        if (st != ONECAT_OK) {
          return st;
        }
      }

      if (desc->bias != nullptr) {
        const size_t total = static_cast<size_t>(m) * cur;
        const int threads = 256;
        const int blocks = static_cast<int>(
            std::min<size_t>(ceil_div<size_t>(total, threads), 65535u));
        nvfp4_add_bias_slice_kernel<<<blocks, threads, 0, cu_stream>>>(
            out_ptr, static_cast<const half*>(desc->bias), m, n, n0, cur);
        st = check_kernel_launch("nvfp4_add_bias_slice_kernel");
        if (st != ONECAT_OK) {
          return st;
        }
      }
    }
    return ONECAT_OK;
  }

  // Prefill with fuse_silu_mul == true: gate=[0..n_out), up=[n_out..2*n_out).
  const int n_out = n >> 1;
  if (qpn_align && (n_out % 32) != 0) {
    return launch_nvfp4_direct_kernel(desc, cu_stream);
  }
  const size_t per_col_bytes =
      2u * (static_cast<size_t>(k) + static_cast<size_t>(m)) * sizeof(half);
  if (desc->workspace_bytes <= 256u) {
    return launch_nvfp4_direct_kernel(desc, cu_stream);
  }
  size_t chunk_n = (desc->workspace_bytes - 256u) / per_col_bytes;
  chunk_n =
      (chunk_n / static_cast<size_t>(n_align)) * static_cast<size_t>(n_align);
  if (chunk_n == 0) {
    return launch_nvfp4_direct_kernel(desc, cu_stream);
  }
  if (chunk_n > static_cast<size_t>(n_out)) {
    chunk_n = static_cast<size_t>(n_out);
  } else if (chunk_n < static_cast<size_t>(n_out)) {
    const size_t n_chunks =
        ceil_div<size_t>(static_cast<size_t>(n_out), chunk_n);
    const size_t bal = align_up_size(
        ceil_div<size_t>(static_cast<size_t>(n_out), n_chunks),
        static_cast<size_t>(n_align));
    if (bal <= chunk_n) {
      chunk_n = bal;
    }
  }

  auto* ws_bytes = static_cast<uint8_t*>(desc->workspace);
  auto* out_ptr = static_cast<half*>(desc->output);

  for (int n0 = 0; n0 < n_out; n0 += static_cast<int>(chunk_n)) {
    const int cur = std::min<int>(static_cast<int>(chunk_n), n_out - n0);
    const size_t w_bytes =
        align_up_size(static_cast<size_t>(2 * cur) * k * sizeof(half), 256u);
    auto* w_buf = reinterpret_cast<half*>(ws_bytes);
    auto* gu_buf = reinterpret_cast<half*>(ws_bytes + w_bytes);

    if (use_lt_nn) {
      if (n0 == 0 && cur == n_out) {
        st = launch_dequant_nvfp4_kn_slice(desc->weight_codes,
                                           desc->weight_scales, w_buf, 0,
                                           2 * n_out, 0, 2 * n_out, k,
                                           desc->layout, cu_stream);
        if (st != ONECAT_OK) {
          return st;
        }
      } else {
        st = launch_dequant_nvfp4_kn_slice(desc->weight_codes,
                                           desc->weight_scales, w_buf, n0, cur,
                                           0, 2 * cur, k, desc->layout,
                                           cu_stream, n_out + n0);
        if (st != ONECAT_OK) {
          return st;
        }
      }
      st = cublaslt_nn_f16_f32acc(
          sess, dev_id, 2 * cur, m, k, alpha_nn, w_buf, 2 * cur,
          static_cast<const half*>(desc->input), k, gu_buf, 2 * cur, cu_stream);
      if (st != ONECAT_OK) {
        return st;
      }
    } else {
      if (n0 == 0 && cur == n_out) {
        st = launch_dequant_nvfp4_slice(desc->weight_codes, desc->weight_scales,
                                        gs_dev, desc->global_scale_host, w_buf,
                                        0, 2 * n_out, k, desc->layout,
                                        cu_stream);
        if (st != ONECAT_OK) {
          return st;
        }
      } else {
        st = launch_dequant_nvfp4_slice(desc->weight_codes, desc->weight_scales,
                                        gs_dev, desc->global_scale_host, w_buf,
                                        n0, cur, k, desc->layout, cu_stream);
        if (st != ONECAT_OK) {
          return st;
        }
        st = launch_dequant_nvfp4_slice(
            desc->weight_codes, desc->weight_scales, gs_dev,
            desc->global_scale_host, w_buf + static_cast<size_t>(cur) * k,
            n_out + n0, cur, k, desc->layout, cu_stream);
        if (st != ONECAT_OK) {
          return st;
        }
      }
      st = check_cublas(
          cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, 2 * cur, m, k, &alpha,
                       w_buf, CUDA_R_16F, k, desc->input, CUDA_R_16F, k, &beta,
                       gu_buf, CUDA_R_16F, 2 * cur, CUBLAS_COMPUTE_32F,
                       CUBLAS_GEMM_DEFAULT_TENSOR_OP),
          "onecat_gemm_nvfp4 prefill fused cublasGemmEx");
      if (st != ONECAT_OK) {
        return st;
      }
    }

    const bool vec_ok = (desc->bias == nullptr) && ((cur & 7) == 0) &&
                        ((n_out & 7) == 0) && ((n0 & 7) == 0) &&
                        ((reinterpret_cast<uintptr_t>(gu_buf) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(out_ptr) & 15u) == 0u);
    const int threads = 256;
    const dim3 silu_grid =
        vec_ok ? dim3(static_cast<unsigned int>(ceil_div(cur >> 3, threads)),
                      static_cast<unsigned int>(std::min<int>(m, 65535)))
               : dim3(static_cast<unsigned int>(std::min<size_t>(
                          ceil_div<size_t>(static_cast<size_t>(m) * cur,
                                           threads),
                          65535u)),
                      1u);
    nvfp4_silu_mul_slice_kernel<<<silu_grid, threads, 0, cu_stream>>>(
        gu_buf, static_cast<const half*>(desc->bias), out_ptr, m, n_out, n0,
        cur);
    st = check_kernel_launch("nvfp4_silu_mul_slice_kernel");
    if (st != ONECAT_OK) {
      return st;
    }
  }

  return ONECAT_OK;
}
