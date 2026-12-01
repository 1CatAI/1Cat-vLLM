#include "sm70_policy.h"
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// The QPN2 execution layout is derived from dnv2003/v100-skinny (MIT).
// See LICENSE.v100-skinny in this directory for the retained MIT notice.

#include <torch/all.h>
#include <torch/library.h>

#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/Exceptions.h>
#include <c10/cuda/CUDAGuard.h>
#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <map>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

#include "nvfp4_qpn2_layout.cuh"
#include "activation_pack_sm70.cuh"
#include "qpn_pair_sm70.cuh"
#include "sm70_tp4_mailbox.cuh"

#ifndef VLLM_NVFP4_QPN2_STANDALONE
void silu_and_mul(torch::Tensor& out, torch::Tensor& input);

void nvfp4_gemm_sm70_out(torch::Tensor out, torch::Tensor input,
                         torch::Tensor weight, torch::Tensor scales,
                         int64_t group_size, int64_t k_ld, int64_t q_ld,
                         bool gated_silu);
#endif

namespace {

constexpr int kPrepareThreads = 256;
constexpr int kQpn2RowsPerCta = 8;
constexpr int kQpn2MaxRows = 64;
constexpr int kQpn2DispatchMaxRows = 64;

__device__ __forceinline__ int qpn2_col_from_lane(int lane) {
  return ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
}

__device__ __forceinline__ int qpn2_logical_k(int physical_k) {
  const int local = physical_k & 7;
  return (physical_k & 8) + ((local & 3) << 1) + (local >> 2);
}

__global__ void nvfp4_qpn2_prepack_codes_kernel(
    uint8_t* __restrict__ output, const uint8_t* __restrict__ weight, int n,
    int k) {
  const size_t index =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t numel = static_cast<size_t>(n) * k / 2;
  if (index >= numel) {
    return;
  }

  const int physical_byte = static_cast<int>(index & 7);
  size_t outer = index >> 3;
  const int lane = static_cast<int>(outer & 31);
  outer >>= 5;
  const int groups_k16 = k >> 4;
  const int group = static_cast<int>(outer % groups_k16);
  const int tile = static_cast<int>(outer / groups_k16);
  const int column = tile * 32 + qpn2_col_from_lane(lane);
  const int logical_k0 = group * 16 + qpn2_logical_k(physical_byte * 2);
  const int logical_k1 = group * 16 + qpn2_logical_k(physical_byte * 2 + 1);
  const int k_bytes = k >> 1;
  const uint8_t packed0 =
      weight[static_cast<size_t>(column) * k_bytes + (logical_k0 >> 1)];
  const uint8_t packed1 =
      weight[static_cast<size_t>(column) * k_bytes + (logical_k1 >> 1)];
  const uint8_t code0 =
      static_cast<uint8_t>((packed0 >> ((logical_k0 & 1) * 4)) & 0x0f);
  const uint8_t code1 =
      static_cast<uint8_t>((packed1 >> ((logical_k1 & 1) * 4)) & 0x0f);
  output[index] = static_cast<uint8_t>(code0 | (code1 << 4));
}

__global__ void nvfp4_qpn2_prepack_scales_kernel(
    uint8_t* __restrict__ output, const uint8_t* __restrict__ scales, int n,
    int k, int logical_n) {
  const size_t index =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t numel = static_cast<size_t>(n) * k / 16;
  if (index >= numel) {
    return;
  }

  const int lane = static_cast<int>(index & 31);
  size_t outer = index >> 5;
  const int groups_k16 = k >> 4;
  const int group = static_cast<int>(outer % groups_k16);
  const int tile = static_cast<int>(outer / groups_k16);
  const int column = tile * 32 + qpn2_col_from_lane(lane);
  output[index] = column < logical_n
                      ? scales[static_cast<size_t>(column) * groups_k16 + group]
                      : 0;
}

__device__ __forceinline__ half2 fp8e4m3_to_half2(uint8_t value) {
  const unsigned short bits =
      ((static_cast<unsigned short>(value) & 0x80u) << 8) |
      ((static_cast<unsigned short>(value) & 0x7fu) << 7);
  const half converted =
      __hmul(__ushort_as_half(bits), __ushort_as_half(0x5c00));
  return __halves2half2(converted, converted);
}

__device__ __forceinline__ half2 nvfp4_effective_scale(uint8_t value,
                                                       float global_scale) {
  // Match TurboMind's W4A16 weights: multiply the exact E4M3 group scale
  // by the FP32 global scale before rounding once to FP16. Rounding the
  // global factor first changes the model's weights on every decode step.
  const half raw = __low2half(fp8e4m3_to_half2(value));
  const half scaled =
      __float2half_rn(__fmul_rn(__half2float(raw), global_scale));
  return __halves2half2(scaled, scaled);
}

// QPN2 stores [N/32, K/16, lane], while TurboMind V/Pack1 stores
// [K/16, N] in logical column order. Preserve FP32 multiply then FP16 RNE.
__global__ void nvfp4_qpn2_restore_tm_scales_kernel(half* output,
                                                    const uint8_t* scales,
                                                    float global_scale, int n,
                                                    int groups) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= n * groups) {
    return;
  }
  const int group = index / n;
  const int column = index % n;
  const int col = column % 32;
  const int lane = ((col & 24) >> 1) | (col & 3) | ((col & 4) << 2);
  const int source = ((column / 32) * groups + group) * 32 + lane;
  const half raw = __low2half(fp8e4m3_to_half2(scales[source]));
  output[index] = __float2half_rn(__fmul_rn(__half2float(raw), global_scale));
}

template <bool RebiasedScale = false>
__device__ __forceinline__ void dequant_e2m1x8(unsigned packed, half2 scale,
                                               half2 output[4]) {
  constexpr unsigned kSign = 0x80008000u;
  constexpr unsigned kExponentMantissa = 0x0e000e00u;
  const half2 eff_scale =
      RebiasedScale ? __hmul2(scale, __float2half2_rn(16384.0f)) : scale;
  unsigned values[4];
  values[0] = ((packed << 12) & kSign) | ((packed << 9) & kExponentMantissa);
  values[1] = ((packed << 8) & kSign) | ((packed << 5) & kExponentMantissa);
  values[2] = ((packed << 4) & kSign) | ((packed << 1) & kExponentMantissa);
  values[3] = (packed & kSign) | ((packed >> 3) & kExponentMantissa);
#pragma unroll
  for (int index = 0; index < 4; ++index) {
    const half2 raw = *reinterpret_cast<half2*>(&values[index]);
    if constexpr (RebiasedScale) {
      // The admitted scale range makes this power-of-two rescaling exact,
      // including FP16 subnormals. Both paths round the final product once.
      output[index] = __hmul2(raw, eff_scale);
    } else {
      const half2 code = __hmul2(raw, __float2half2_rn(16384.0f));
      output[index] = __hmul2(code, eff_scale);
    }
  }
}

// Batch kernels share the native/TurboMind reader without a second layout.
template <bool TurboMindLayout, bool BundledScales = false,
          bool RebiasedScale = false>
struct Nvfp4PairReader {
  [[maybe_unused]] static constexpr bool kFp4 = true;
  Nvfp4Qpn2CodeReader<TurboMindLayout, false, BundledScales> codes;
  const uint8_t* scales;
  float global_scale;

  __device__ Nvfp4PairReader(const uint8_t* w, const void* s, int tile,
                             int groups, int lane, float scale)
      : codes(w, tile, groups, lane),
        scales((BundledScales ? w + 256 : static_cast<const uint8_t*>(s)) +
               static_cast<size_t>(tile) * groups * (BundledScales ? 288 : 32) +
               lane),
        global_scale(scale) {}

  __device__ __forceinline__ void load(int group, half2* weights) const {
    const uint2 q = codes.load(group);
    const half2 scale = nvfp4_effective_scale(
        __ldg(scales + static_cast<size_t>(group) * (BundledScales ? 288 : 32)),
        global_scale);
    dequant_e2m1x8<RebiasedScale>(q.x, scale, weights);
    dequant_e2m1x8<RebiasedScale>(q.y, scale, weights + 4);
  }
};

#define VLLM_SM70_QPN2_MMA(C, A0, A1, B0, B1)                       \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

// Four or five row tiles reuse each decoded weight. Two physical phases retain
// the established split order while keeping shared scratch within 40 KiB.
template <int Split, bool Gated, bool FullRows = false,
          bool TurboMindLayout = true, bool BundledScales = false,
          int RowTiles = 4>
__global__ __launch_bounds__(
    32 * (Split / 2) * (Gated ? 2 : 1),
    (32 * (Split / 2) * (Gated ? 2 : 1) == 128)
        ? 3
        : 2) void nvfp4_qpn2_m32_twophase_sm70_kernel(const uint8_t* __restrict__ codes,
                                                      const uint8_t* __restrict__ scales,
                                                      const half* __restrict__ input,
                                                      half* __restrict__ output,
                                                      half* __restrict__ k16_output,
                                                      int width, int k, int m,
                                                      float global_scale) {
  static_assert(RowTiles == 4 || RowTiles == 5,
                "NVFP4 QPN2 two-phase supports four or five 8-row tiles");
  // A full row tile needs no input/output masking. Bound register usage so
  // prefetching does not remove the second resident CTA on SM70.
  if constexpr (FullRows) m = RowTiles * 8;
  constexpr int Phases = 2;
  constexpr int Warps = Split / Phases;
  constexpr int Projections = Gated ? 2 : 1;
  constexpr int kThreads = 32 * Warps * Projections;
  constexpr int Elements = RowTiles * 256;
  constexpr int kPartialSlots = (Elements + kThreads - 1) / kThreads;
  constexpr int kUpSmemSlots = (RowTiles == 5 && Gated) ? 2 : 0;
  constexpr int kUpRegSlots =
      (RowTiles == 5 && Gated) ? (kPartialSlots - kUpSmemSlots) : 1;
  __shared__ float partial[Projections][Warps + (RowTiles == 4 ? 1 : 0)]
                          [Elements];
  __shared__ float first_sum_smem[RowTiles == 5 ? Elements : 1];
  __shared__ float
      first_sum_up_smem[kUpSmemSlots > 0 ? kUpSmemSlots * kThreads : 1];
  float first_sum_up[kUpRegSlots] = {};
  const int lane = threadIdx.x & 31;
  const int physical_warp = threadIdx.x >> 5;
  const int projection = physical_warp / Warps;
  const int warp = physical_warp % Warps;
  const int qp = (lane >> 2) & 3;
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int row_base = blockIdx.x * RowTiles * 8;
  const int tile = blockIdx.y + projection * (width / 32);
  const int groups = k / 16;
  const int groups_per_warp = groups / Split;
  const Nvfp4Qpn2CodeReader<TurboMindLayout, false, BundledScales> reader(
      codes, tile, groups, lane);
  const uint8_t* scale_ptr =
      (BundledScales ? codes + 256 : scales) +
      static_cast<size_t>(tile) * groups * (BundledScales ? 288 : 32) + lane;

#pragma unroll
  for (int phase = 0; phase < Phases; ++phase) {
    float accum[RowTiles][2][8] = {};
    const int begin = (warp + phase * Warps) * groups_per_warp;
    constexpr bool kPrefetch = true;
    uint2 next_codes = make_uint2(0, 0);
    uint8_t next_scale = 0;
    if constexpr (kPrefetch) {
      next_codes = reader.load(begin);
      next_scale = __ldg(scale_ptr + static_cast<size_t>(begin) *
                                         (BundledScales ? 288 : 32));
    }
#pragma unroll 1
    for (int group = begin; group < begin + groups_per_warp; ++group) {
      const uint2 code = kPrefetch ? next_codes : reader.load(group);
      const half2 scale = nvfp4_effective_scale(
          kPrefetch ? next_scale
                    : __ldg(scale_ptr + static_cast<size_t>(group) *
                                            (BundledScales ? 288 : 32)),
          global_scale);
      if constexpr (kPrefetch) {
        if (group + 1 < begin + groups_per_warp) {
          next_codes = reader.load(group + 1);
          next_scale = __ldg(scale_ptr + static_cast<size_t>(group + 1) *
                                             (BundledScales ? 288 : 32));
        }
      }
      half2 weights[8];
      dequant_e2m1x8(code.x, scale, weights);
      dequant_e2m1x8(code.y, scale, weights + 4);
      const unsigned* b = reinterpret_cast<const unsigned*>(weights);
#pragma unroll
      for (int tile_row = 0; tile_row < RowTiles; ++tile_row) {
        uint4 a01 = make_uint4(0, 0, 0, 0);
        uint4 a23 = make_uint4(0, 0, 0, 0);
        const int row = row_base + tile_row * 8 + local_row;
        if (row < m) {
          const half* a = input + (static_cast<size_t>(group) * m + row) * 16;
          a01 = *reinterpret_cast<const uint4*>(a);
          a23 = *reinterpret_cast<const uint4*>(a + 8);
        }
        const unsigned* a0 = reinterpret_cast<const unsigned*>(&a01);
        const unsigned* a1 = reinterpret_cast<const unsigned*>(&a23);
        VLLM_SM70_QPN2_MMA(accum[tile_row][0], a0[0], a0[1], b[0], b[1]);
        VLLM_SM70_QPN2_MMA(accum[tile_row][1], a0[2], a0[3], b[2], b[3]);
        VLLM_SM70_QPN2_MMA(accum[tile_row][0], a1[0], a1[1], b[4], b[5]);
        VLLM_SM70_QPN2_MMA(accum[tile_row][1], a1[2], a1[3], b[6], b[7]);
      }
    }
#pragma unroll
    for (int tile_row = 0; tile_row < RowTiles; ++tile_row) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r =
            tile_row * 8 + (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
        const int c = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
        partial[projection][warp][r * 32 + qp * 8 + c] =
            accum[tile_row][0][i] + accum[tile_row][1][i];
      }
    }
    __syncthreads();
    auto reduce_slot = [&](int e, int slot) {
      float sum = 0.0f;
      float up = 0.0f;
      if (phase > 0) {
        if constexpr (RowTiles == 5) {
          sum = first_sum_smem[e];
          if constexpr (Gated) {
            up = slot < kUpSmemSlots ? first_sum_up_smem[e]
                                     : first_sum_up[slot - kUpSmemSlots];
          }
        } else {
          sum = partial[0][Warps][e];
          if constexpr (Gated) up = partial[1][Warps][e];
        }
      }
#pragma unroll
      for (int w = 0; w < Warps; ++w) {
        sum += partial[0][w][e];
        if constexpr (Gated) up += partial[1][w][e];
      }
      if (phase + 1 < Phases) {
        if constexpr (RowTiles == 5) {
          first_sum_smem[e] = sum;
          if constexpr (Gated) {
            if (slot < kUpSmemSlots) {
              first_sum_up_smem[e] = up;
            } else {
              first_sum_up[slot - kUpSmemSlots] = up;
            }
          }
        } else {
          partial[0][Warps][e] = sum;
          if constexpr (Gated) partial[1][Warps][e] = up;
        }
      } else {
        const int row = row_base + e / 32;
        if (row < m) {
          half result = __float2half(sum);
          if constexpr (Gated) {
            const float gate = __half2float(result);
            result = __hmul(__float2half(gate / (1.0f + expf(-gate))),
                            __float2half(up));
          }
          output[static_cast<size_t>(row) * width + blockIdx.y * 32 + e % 32] =
              result;
          if constexpr (Gated) {
            if (k16_output != nullptr) {
              k16_output[vllm::sm70::k16_half_index(
                  row, blockIdx.y * 32 + e % 32, m)] = result;
            }
          }
        }
      }
    };
    if constexpr (RowTiles == 5) {
#pragma unroll
      for (int slot = 0; slot < kPartialSlots; ++slot) {
        const int e = threadIdx.x + slot * kThreads;
        if (e < Elements) reduce_slot(e, slot);
      }
    } else {
      for (int e = threadIdx.x; e < Elements; e += kThreads) {
        reduce_slot(e, 0);
      }
    }
    __syncthreads();
  }
}

template <int SplitK, int NAcc, int RowTiles = 1, bool TurboMindLayout = false,
          bool CacheCodes = false, bool BundledScales = false, int KUnroll = 4,
          bool RebiasedScale = false, int TileColumns = 32,
          bool DirectPush = false, int PushWorld = 4, int PushRank = 0>
__device__ __forceinline__ void nvfp4_qpn2_accumulate_sm70(
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ group_scales,
    const half* __restrict__ input, half* __restrict__ output, int n, int k,
    int m, float global_scale, vllm::sm70::Sm70Tp4MailboxPtrs mb = {}) {
  static_assert(RowTiles == 1 || RowTiles == 2,
                "NVFP4 QPN2 supports one or two 8-row tiles");
  static_assert(TileColumns == 16 || TileColumns == 32);
  constexpr int QuadsPerTile = TileColumns / 8;
  __shared__ float partials[SplitK][RowTiles * 8 * TileColumns];
  __shared__ int s_epoch[DirectPush ? 8 : 1];
  if constexpr (DirectPush) {
    if (threadIdx.x < m) {
      const auto* meta =
          reinterpret_cast<const volatile uint32_t*>(mb.ptrs[PushRank]);
      s_epoch[threadIdx.x] = ((meta[threadIdx.x] + 1) & 1u) *
                             (PushWorld == 4 ? 4 : 1) *
                             vllm::sm70::kSm70PublishedStride;
    }
  }

  const int lane = threadIdx.x & 31;
  const int quadpair = (lane >> 2) & 3;
  // A 16-column tile assigns two logical K partitions to each warp.
  // Preserve every partition's MMA chain and ascending reduction order.
  const int warp =
      (threadIdx.x >> 5) * (32 / TileColumns) + quadpair / QuadsPerTile;
  const int output_tile = TurboMindLayout ? blockIdx.y : blockIdx.x;
  const int tile = output_tile * TileColumns / 32;
  const int mapped_lane =
      (lane & 19) | ((quadpair % QuadsPerTile +
                      (output_tile % (32 / TileColumns)) * QuadsPerTile)
                     << 2);
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int row_base =
      (TurboMindLayout ? blockIdx.x : blockIdx.y) * kQpn2RowsPerCta * RowTiles;
  const int groups_k16 = k >> 4;
  const int groups_per_warp = groups_k16 / SplitK;
  const int group_begin = warp * groups_per_warp;
  const Nvfp4Qpn2CodeReader<TurboMindLayout, CacheCodes, BundledScales> reader(
      codes, tile, groups_k16, mapped_lane);
  const uint8_t* scale_ptr =
      (BundledScales ? codes + 256 : group_scales) +
      static_cast<size_t>(tile) * groups_k16 * (BundledScales ? 288 : 32) +
      mapped_lane;

  float accum[RowTiles][NAcc][8];
#pragma unroll
  for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
#pragma unroll
    for (int chain = 0; chain < NAcc; ++chain) {
#pragma unroll
      for (int index = 0; index < 8; ++index) {
        accum[row_tile][chain][index] = 0.0f;
      }
    }
  }

#pragma unroll KUnroll
  for (int group = group_begin; group < group_begin + groups_per_warp;
       ++group) {
    const uint2 packed = reader.load(group);
    const half2 scale =
        nvfp4_effective_scale(__ldg(scale_ptr + static_cast<size_t>(group) *
                                                    (BundledScales ? 288 : 32)),
                              global_scale);
    half2 weights[8];
    dequant_e2m1x8<RebiasedScale>(packed.x, scale, weights);
    dequant_e2m1x8<RebiasedScale>(packed.y, scale, weights + 4);

    const unsigned* b = reinterpret_cast<const unsigned*>(weights);
#pragma unroll
    for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
      const int row = row_base + row_tile * kQpn2RowsPerCta + local_row;
      const int safe_row = row < m ? row : 0;
      const half* input_row = input + static_cast<size_t>(safe_row) * k;
      const uint4 input01 =
          __ldg(reinterpret_cast<const uint4*>(input_row + group * 16));
      const uint4 input23 =
          __ldg(reinterpret_cast<const uint4*>(input_row + group * 16 + 8));
      const unsigned* a0 = reinterpret_cast<const unsigned*>(&input01);
      const unsigned* a1 = reinterpret_cast<const unsigned*>(&input23);
      VLLM_SM70_QPN2_MMA(accum[row_tile][0], a0[0], a0[1], b[0], b[1]);
      VLLM_SM70_QPN2_MMA(accum[row_tile][1 % NAcc], a0[2], a0[3], b[2], b[3]);
      VLLM_SM70_QPN2_MMA(accum[row_tile][2 % NAcc], a1[0], a1[1], b[4], b[5]);
      VLLM_SM70_QPN2_MMA(accum[row_tile][3 % NAcc], a1[2], a1[3], b[6], b[7]);
    }
  }

#pragma unroll
  for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
#pragma unroll
    for (int chain = 1; chain < NAcc; ++chain) {
#pragma unroll
      for (int index = 0; index < 8; ++index) {
        accum[row_tile][0][index] += accum[row_tile][chain][index];
      }
    }
  }

#pragma unroll
  for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
#pragma unroll
    for (int index = 0; index < 8; ++index) {
      const int output_row = row_tile * kQpn2RowsPerCta + (index & 2) +
                             ((lane & 16) ? 4 : 0) + (lane & 1);
      const int output_col =
          (index & 1) | (((lane >> 1) & 1) << 1) | ((index >> 2) << 2);
      partials[warp][output_row * TileColumns + (quadpair % QuadsPerTile) * 8 +
                     output_col] = accum[row_tile][0][index];
    }
  }
  __syncthreads();

  if constexpr (DirectPush) {
    static_assert(RowTiles == 1 && TileColumns == 32);
    if (threadIdx.x < 256) {
      const int element = threadIdx.x;
      const int output_row = element >> 5;
      const int lane_col = element & 31;
      if (output_row < m) {
        float value = 0.0f;
#pragma unroll
        for (int k_warp = 0; k_warp < SplitK; ++k_warp) {
          value += partials[k_warp][element];
        }
        const half out_h = __float2half(value);
        output[static_cast<size_t>(output_row) * n + output_tile * 32 +
               lane_col] = out_h;
        const uint16_t bits =
            vllm::sm70::sm70_mb_escape_u16(__half_as_ushort(out_h));
        const unsigned hi = __shfl_down_sync(0xffffffffu, bits, 1);
        const unsigned w0 = static_cast<unsigned>(bits) | (hi << 16);
        const unsigned w1 = __shfl_down_sync(0xffffffffu, w0, 2);
        const unsigned w2 = __shfl_down_sync(0xffffffffu, w0, 4);
        const unsigned w3 = __shfl_down_sync(0xffffffffu, w0, 6);
        if ((lane_col & 7) == 0) {
          const int epoch = s_epoch[output_row];
          const int pack = output_row * vllm::sm70::kSm70PublishedPacksPerRow +
                           output_tile * 4 + (lane_col >> 3);
          const uint4 pack_v4 = make_uint4(w0, w1, w2, w3);
          if constexpr (PushWorld == 4) {
#pragma unroll
            for (int peer = 0; peer < 4; ++peer) {
              if (peer != PushRank) {
                char* dst = static_cast<char*>(mb.ptrs[peer]) +
                            vllm::sm70::kSm70PublishedMetaBytes;
                vllm::sm70::sm70_mb_store_v4(
                    pack_v4,
                    dst + (epoch + PushRank * vllm::sm70::kSm70PublishedStride +
                           pack) *
                              16);
              }
            }
          } else {
            static_assert(PushWorld == 2);
            constexpr int Peer = 1 - PushRank;
            char* dst = static_cast<char*>(mb.ptrs[Peer]) +
                        vllm::sm70::kSm70PublishedMetaBytes;
            vllm::sm70::sm70_mb_store_v4(pack_v4, dst + (epoch + pack) * 16);
          }
        }
      }
    }
    return;
  } else {
    for (int element = threadIdx.x; element < RowTiles * 8 * TileColumns;
         element += blockDim.x) {
      float value = 0.0f;
#pragma unroll
      for (int k_warp = 0; k_warp < SplitK; ++k_warp) {
        value += partials[k_warp][element];
      }
      const int output_row = row_base + (element / TileColumns);
      const int output_col = element % TileColumns;
      if (output_row < m) {
        output[static_cast<size_t>(output_row) * n + output_tile * TileColumns +
               output_col] = __float2half(value);
      }
    }
  }
}

template <int K, int SplitK, int PushWorld, int PushRank>
__global__
__launch_bounds__(32 * SplitK, SplitK == 8 ? 4 : 2) void nvfp4_qpn2_projection_direct_push_sm70_kernel(
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    const half* __restrict__ input, half* __restrict__ output, int n, int k,
    int m, float global_scale, vllm::sm70::Sm70Tp4MailboxPtrs mb) {
  constexpr int KUnroll = K == 1536 ? 6 : 4;
  nvfp4_qpn2_accumulate_sm70<SplitK, 2, 1, false, false, false, KUnroll, true,
                             32, true, PushWorld, PushRank>(
      codes, scales, input, output, n, K, m, global_scale, mb);
}

// Fused GDN in_proj_qkvzba + 4-tap causal conv1d + SiLU on QKV prefix tiles.
// Exact bit-for-bit match with separate nvfp4_qpn2_gemm + conv1d.
__device__ __forceinline__ void gdn_in_conv1d_epilogue_seq_w4(
    const half (*s_qkv)[32], half* __restrict__ output,
    const half* __restrict__ conv_weight, half* __restrict__ conv_state,
    const int* __restrict__ state_indices, const int* __restrict__ accepted,
    const int* __restrict__ cu, int seq, int output_tile, int n, int m,
    int num_cache_lines, int state_len, long long idx_stride, int w_row_stride,
    int w_col_stride, long long st_seq_stride, long long st_dim_stride,
    long long st_tok_stride) {
  const int lane = threadIdx.x & 31;
  const int ch = output_tile * 32 + lane;
  const int slot = state_indices[static_cast<long long>(seq) * idx_stride];
  if (slot < 0 || slot >= num_cache_lines) {
    return;
  }
  const int bos = cu[seq];
  const int eos = cu[seq + 1];
  const int seqlen = eos - bos;
  if (bos < 0 || eos > m || seqlen <= 0 || seqlen > 8 ||
      (2 + seqlen) > state_len) {
    return;
  }
  const int acc_off = accepted[seq] - 1;
  if (acc_off < 0 || (acc_off + 2) >= state_len) {
    return;
  }
  half* st_base = conv_state + static_cast<long long>(slot) * st_seq_stride +
                  static_cast<long long>(ch) * st_dim_stride;
  half col0 = st_base[(acc_off + 0) * st_tok_stride];
  half col1 = st_base[(acc_off + 1) * st_tok_stride];
  half col2 = st_base[(acc_off + 2) * st_tok_stride];
  st_base[0 * st_tok_stride] = col1;
  st_base[1 * st_tok_stride] = col2;
  const half* w_base = conv_weight + static_cast<long long>(ch) * w_row_stride;
  const half w0 = __ldg(w_base + 0 * w_col_stride);
  const half w1 = __ldg(w_base + 1 * w_col_stride);
  const half w2 = __ldg(w_base + 2 * w_col_stride);
  const half w3 = __ldg(w_base + 3 * w_col_stride);
  for (int t = 0; t < seqlen; ++t) {
    const half xt = s_qkv[bos + t][lane];
    st_base[(2 + t) * st_tok_stride] = xt;
    float acc = 0.0f;
    acc = __fadd_rn(acc, __half2float(__hmul(col0, w0)));
    acc = __fadd_rn(acc, __half2float(__hmul(col1, w1)));
    acc = __fadd_rn(acc, __half2float(__hmul(col2, w2)));
    acc = __fadd_rn(acc, __half2float(__hmul(xt, w3)));
    col0 = col1;
    col1 = col2;
    col2 = xt;
    acc = __fdividef(acc, __fadd_rn(1.0f, __expf(-acc)));
    output[static_cast<size_t>(bos + t) * n + ch] = __float2half_rn(acc);
  }
}

template <int SplitK>
__global__
__launch_bounds__(32 * SplitK, SplitK == 8 ? 4 : 2) void nvfp4_qpn2_gdn_in_conv1d_sm70_kernel(
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ group_scales,
    const half* __restrict__ input, half* __restrict__ output,
    const half* __restrict__ conv_weight, half* __restrict__ conv_state,
    const int* __restrict__ state_indices, const int* __restrict__ accepted,
    const int* __restrict__ cu, int n, int m, float global_scale, int qkv_tiles,
    int num_cache_lines, int state_len, long long idx_stride, int w_row_stride,
    int w_col_stride, long long st_seq_stride, long long st_dim_stride,
    long long st_tok_stride) {
  constexpr int K = 5120;
  constexpr int GroupsK16 = K >> 4;
  constexpr int GroupsPerWarp = GroupsK16 / SplitK;
  __shared__ float partials[SplitK][256];
  __shared__ half s_qkv[8][32];

  const int lane = threadIdx.x & 31;
  const int quadpair = (lane >> 2) & 3;
  const int warp = threadIdx.x >> 5;
  const int output_tile = blockIdx.x;
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int safe_row = local_row < m ? local_row : 0;
  const int group_begin = warp * GroupsPerWarp;
  const Nvfp4Qpn2CodeReader<false, false, false> reader(codes, output_tile,
                                                        GroupsK16, lane);
  const uint8_t* scale_ptr =
      group_scales + static_cast<size_t>(output_tile) * GroupsK16 * 32 + lane;
  const half* input_row = input + static_cast<size_t>(safe_row) * K;

  float acc0[8] = {};
  float acc1[8] = {};
#pragma unroll 4
  for (int group = group_begin; group < group_begin + GroupsPerWarp; ++group) {
    const uint2 packed = reader.load(group);
    const half2 scale = nvfp4_effective_scale(
        __ldg(scale_ptr + static_cast<size_t>(group) * 32), global_scale);
    half2 weights[8];
    dequant_e2m1x8<true>(packed.x, scale, weights);
    dequant_e2m1x8<true>(packed.y, scale, weights + 4);
    const unsigned* b = reinterpret_cast<const unsigned*>(weights);
    const uint4 input01 =
        __ldg(reinterpret_cast<const uint4*>(input_row + group * 16));
    const uint4 input23 =
        __ldg(reinterpret_cast<const uint4*>(input_row + group * 16 + 8));
    const unsigned* a0 = reinterpret_cast<const unsigned*>(&input01);
    const unsigned* a1 = reinterpret_cast<const unsigned*>(&input23);
    VLLM_SM70_QPN2_MMA(acc0, a0[0], a0[1], b[0], b[1]);
    VLLM_SM70_QPN2_MMA(acc1, a0[2], a0[3], b[2], b[3]);
    VLLM_SM70_QPN2_MMA(acc0, a1[0], a1[1], b[4], b[5]);
    VLLM_SM70_QPN2_MMA(acc1, a1[2], a1[3], b[6], b[7]);
  }
#pragma unroll
  for (int index = 0; index < 8; ++index) {
    const int output_row = (index & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
    const int output_col =
        (index & 1) | (((lane >> 1) & 1) << 1) | ((index >> 2) << 2);
    partials[warp][output_row * 32 + quadpair * 8 + output_col] =
        acc0[index] + acc1[index];
  }
  __syncthreads();

  if (output_tile < qkv_tiles) {
    if (threadIdx.x < 256) {
      const int element = threadIdx.x;
      const int output_row = element >> 5;
      const int output_col = element & 31;
      if (output_row < m) {
        float value = 0.0f;
#pragma unroll
        for (int k_warp = 0; k_warp < SplitK; ++k_warp) {
          value += partials[k_warp][element];
        }
        const half out_h = __float2half(value);
        s_qkv[output_row][output_col] = out_h;
        output[static_cast<size_t>(output_row) * n + output_tile * 32 +
               output_col] = out_h;
      }
    }
    __syncthreads();
    if (threadIdx.x < 32) {
      gdn_in_conv1d_epilogue_seq_w4(
          s_qkv, output, conv_weight, conv_state, state_indices, accepted, cu,
          0, output_tile, n, m, num_cache_lines, state_len, idx_stride,
          w_row_stride, w_col_stride, st_seq_stride, st_dim_stride,
          st_tok_stride);
    }
  } else if (threadIdx.x < 256) {
    const int element = threadIdx.x;
    const int output_row = element >> 5;
    const int output_col = element & 31;
    if (output_row < m) {
      float value = 0.0f;
#pragma unroll
      for (int k_warp = 0; k_warp < SplitK; ++k_warp) {
        value += partials[k_warp][element];
      }
      output[static_cast<size_t>(output_row) * n + output_tile * 32 +
             output_col] = __float2half(value);
    }
  }
}

// Batch (C8, M=33..40, batch<=8) fused GDN in_proj_qkvzba +
// 4-tap causal conv1d + SiLU (1 warp per sequence in parallel).
__global__
__launch_bounds__(256, 2) void nvfp4_qpn2_coop_batch_gdn_in_conv1d_sm70_kernel(
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    const half* __restrict__ input, half* __restrict__ output,
    const half* __restrict__ conv_weight, half* __restrict__ conv_state,
    const int* __restrict__ state_indices, const int* __restrict__ accepted,
    const int* __restrict__ cu, int n, int m, int batch, float global_scale,
    int qkv_tiles, int num_cache_lines, int state_len, long long idx_stride,
    int w_row_stride, int w_col_stride, long long st_seq_stride,
    long long st_dim_stride, long long st_tok_stride) {
  constexpr int K = 5120;
  constexpr int Split = 8;
  constexpr int RowTiles = 5;
  constexpr int Groups = K >> 4;
  constexpr int PerWarp = Groups / Split;
  __shared__ float partial[Split][256];
  __shared__ half s_qkv[40][32];

  const int lane = threadIdx.x & 31;
  const int qp = (lane >> 2) & 3;
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int warp = threadIdx.x >> 5;
  const int output_tile = blockIdx.x;
  const int begin = warp * PerWarp;
  const int end = begin + PerWarp;

  const Nvfp4PairReader<false, false, true> reader(codes, scales, output_tile,
                                                   Groups, lane, global_scale);

  float accum[RowTiles][8] = {};
  uint2 next_codes = reader.codes.load(begin);
  uint8_t next_scale = __ldg(reader.scales + static_cast<size_t>(begin) * 32);
#pragma unroll 1
  for (int group = begin; group < end; ++group) {
    const uint2 cur_codes = next_codes;
    const uint8_t cur_scale = next_scale;
    if (group + 1 < end) {
      next_codes = reader.codes.load(group + 1);
      next_scale = __ldg(reader.scales + static_cast<size_t>(group + 1) * 32);
    }
    const half2 scale = nvfp4_effective_scale(cur_scale, global_scale);
    half2 weights[8];
    dequant_e2m1x8<true>(cur_codes.x, scale, weights);
    dequant_e2m1x8<true>(cur_codes.y, scale, weights + 4);
    const unsigned* b = reinterpret_cast<const unsigned*>(weights);
    const half* a_group = input + static_cast<size_t>(group) * m * 16;
#pragma unroll
    for (int tr = 0; tr < RowTiles; ++tr) {
      const int row = tr * 8 + local_row;
      const int safe_row = row < m ? row : 0;
      const half* a = a_group + safe_row * 16;
      const uint4 a01 = __ldg(reinterpret_cast<const uint4*>(a));
      const uint4 a23 = __ldg(reinterpret_cast<const uint4*>(a + 8));
      const unsigned* a0 = reinterpret_cast<const unsigned*>(&a01);
      const unsigned* a1 = reinterpret_cast<const unsigned*>(&a23);
      VLLM_SM70_QPN2_MMA(accum[tr], a0[0], a0[1], b[0], b[1]);
      VLLM_SM70_QPN2_MMA(accum[tr], a0[2], a0[3], b[2], b[3]);
      VLLM_SM70_QPN2_MMA(accum[tr], a1[0], a1[1], b[4], b[5]);
      VLLM_SM70_QPN2_MMA(accum[tr], a1[2], a1[3], b[6], b[7]);
    }
  }

  const bool is_qkv = (output_tile < qkv_tiles);
#pragma unroll
  for (int tr = 0; tr < RowTiles; ++tr) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
      const int c = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      partial[warp][r * 32 + qp * 8 + c] = accum[tr][i];
    }
    __syncthreads();
    const int e = threadIdx.x;
    const int row = tr * 8 + (e >> 5);
    if (row < m) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < Split; ++w) sum += partial[w][e];
      const half out_h = __float2half(sum);
      output[static_cast<size_t>(row) * n + output_tile * 32 + (e & 31)] =
          out_h;
      if (is_qkv) {
        s_qkv[row][e & 31] = out_h;
      }
    }
    if (tr + 1 < RowTiles || is_qkv) __syncthreads();
  }

  if (is_qkv && warp < batch) {
    gdn_in_conv1d_epilogue_seq_w4(s_qkv, output, conv_weight, conv_state,
                                  state_indices, accepted, cu, warp,
                                  output_tile, n, m, num_cache_lines, state_len,
                                  idx_stride, w_row_stride, w_col_stride,
                                  st_seq_stride, st_dim_stride, st_tok_stride);
  }
}

template <int SplitK, int NAcc, int RowTiles = 1, bool TurboMindLayout = false,
          bool CacheCodes = false, bool BundledScales = false, int KUnroll = 4>
__global__ void nvfp4_qpn2_sm70_kernel(const uint8_t* __restrict__ codes,
                                       const uint8_t* __restrict__ group_scales,
                                       const half* __restrict__ input,
                                       half* __restrict__ output, int n, int k,
                                       int m, float global_scale) {
  nvfp4_qpn2_accumulate_sm70<SplitK, NAcc, RowTiles, TurboMindLayout,
                             CacheCodes, BundledScales, KUnroll>(
      codes, group_scales, input, output, n, k, m, global_scale);
}

// Small-row projections use the shared TurboMind codes and compact scales.
// Narrow output tiles expose more CTAs for the short GDN/attention projections.
template <int K, int TileColumns, int SplitK, bool TurboMindLayout = true,
          bool BundledScales = false>
__global__
__launch_bounds__(TileColumns* SplitK, (TileColumns == 32 && SplitK == 8) ? 4 : 64 / TileColumns) void nvfp4_qpn2_projection_sm70_kernel(
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    const half* __restrict__ input, half* __restrict__ output, int n, int k,
    int m, float global_scale) {
  constexpr int KUnroll = K == 1536 ? 6 : 4;
  nvfp4_qpn2_accumulate_sm70<SplitK, 2, 1, TurboMindLayout, false,
                             BundledScales, KUnroll, true, TileColumns>(
      codes, scales, input, output, n, K > 0 ? K : k, m, global_scale);
}

// Static native layouts keep two CTAs resident and retain the original K
// partitions. Scale rebias removes a decode multiply without changing weights.
template <int K, bool BundledScales>
__global__
__launch_bounds__(512, 2) void nvfp4_qpn2_native_projection_sm70_kernel(
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    const half* __restrict__ input, half* __restrict__ output, int n, int k,
    int m, float global_scale) {
  nvfp4_qpn2_accumulate_sm70<16, 2, 1, false, false, BundledScales, 4, true>(
      codes, scales, input, output, n, K > 0 ? K : k, m, global_scale);
}

template <int SplitK, int NAcc, int RowTiles = 1, bool TurboMindLayout = false,
          bool BundledScales = false, int KUnroll = 4,
          bool RebiasedScale = false, int TileColumns = 32>
__device__ __forceinline__ void nvfp4_qpn2_gated_accumulate_sm70(
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ group_scales,
    const half* __restrict__ input, half* __restrict__ output, int hidden,
    int k, int m, float global_scale) {
  static_assert(RowTiles == 1 || RowTiles == 2,
                "NVFP4 gated QPN2 supports one or two 8-row tiles");
  static_assert(TileColumns == 16 || TileColumns == 32);
  constexpr int QuadsPerTile = TileColumns / 8;
  constexpr int WarpsPerProj = SplitK * TileColumns / 32;
  __shared__ float partials[2][SplitK][RowTiles * 8 * TileColumns];

  const int lane = threadIdx.x & 31;
  const int quadpair = (lane >> 2) & 3;
  const int warp_in_block = threadIdx.x >> 5;
  const int projection = warp_in_block / WarpsPerProj;
  const int proj_warp = warp_in_block - projection * WarpsPerProj;
  const int warp = proj_warp * (32 / TileColumns) + quadpair / QuadsPerTile;
  const int hidden_tiles = hidden >> 5;
  const int output_tile = TurboMindLayout ? blockIdx.y : blockIdx.x;
  const int tile = output_tile * TileColumns / 32 + projection * hidden_tiles;
  const int mapped_lane =
      (lane & 19) | ((quadpair % QuadsPerTile +
                      (output_tile % (32 / TileColumns)) * QuadsPerTile)
                     << 2);
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int row_base =
      (TurboMindLayout ? blockIdx.x : blockIdx.y) * kQpn2RowsPerCta * RowTiles;
  const int groups_k16 = k >> 4;
  const int groups_per_warp = groups_k16 / SplitK;
  const int group_begin = warp * groups_per_warp;
  const Nvfp4Qpn2CodeReader<TurboMindLayout, false, BundledScales> reader(
      codes, tile, groups_k16, mapped_lane);
  const uint8_t* scale_ptr =
      (BundledScales ? codes + 256 : group_scales) +
      static_cast<size_t>(tile) * groups_k16 * (BundledScales ? 288 : 32) +
      mapped_lane;

  float accum[RowTiles][NAcc][8];
#pragma unroll
  for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
#pragma unroll
    for (int chain = 0; chain < NAcc; ++chain) {
#pragma unroll
      for (int index = 0; index < 8; ++index) {
        accum[row_tile][chain][index] = 0.0f;
      }
    }
  }

#pragma unroll KUnroll
  for (int group = group_begin; group < group_begin + groups_per_warp;
       ++group) {
    const uint2 packed = reader.load(group);
    const half2 scale =
        nvfp4_effective_scale(__ldg(scale_ptr + static_cast<size_t>(group) *
                                                    (BundledScales ? 288 : 32)),
                              global_scale);
    half2 weights[8];
    dequant_e2m1x8<RebiasedScale>(packed.x, scale, weights);
    dequant_e2m1x8<RebiasedScale>(packed.y, scale, weights + 4);

    const unsigned* b = reinterpret_cast<const unsigned*>(weights);
#pragma unroll
    for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
      const int row = row_base + row_tile * kQpn2RowsPerCta + local_row;
      const int safe_row = row < m ? row : 0;
      const half* input_row = input + static_cast<size_t>(safe_row) * k;
      const uint4 input01 =
          __ldg(reinterpret_cast<const uint4*>(input_row + group * 16));
      const uint4 input23 =
          __ldg(reinterpret_cast<const uint4*>(input_row + group * 16 + 8));
      const unsigned* a0 = reinterpret_cast<const unsigned*>(&input01);
      const unsigned* a1 = reinterpret_cast<const unsigned*>(&input23);
      VLLM_SM70_QPN2_MMA(accum[row_tile][0], a0[0], a0[1], b[0], b[1]);
      VLLM_SM70_QPN2_MMA(accum[row_tile][1 % NAcc], a0[2], a0[3], b[2], b[3]);
      VLLM_SM70_QPN2_MMA(accum[row_tile][2 % NAcc], a1[0], a1[1], b[4], b[5]);
      VLLM_SM70_QPN2_MMA(accum[row_tile][3 % NAcc], a1[2], a1[3], b[6], b[7]);
    }
  }

#pragma unroll
  for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
#pragma unroll
    for (int chain = 1; chain < NAcc; ++chain) {
#pragma unroll
      for (int index = 0; index < 8; ++index) {
        accum[row_tile][0][index] += accum[row_tile][chain][index];
      }
    }
  }

#pragma unroll
  for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
#pragma unroll
    for (int index = 0; index < 8; ++index) {
      const int output_row = row_tile * kQpn2RowsPerCta + (index & 2) +
                             ((lane & 16) ? 4 : 0) + (lane & 1);
      const int output_col =
          (index & 1) | (((lane >> 1) & 1) << 1) | ((index >> 2) << 2);
      partials[projection][warp][output_row * TileColumns +
                                 (quadpair % QuadsPerTile) * 8 + output_col] =
          accum[row_tile][0][index];
    }
  }
  __syncthreads();

  for (int element = threadIdx.x; element < RowTiles * 8 * TileColumns;
       element += blockDim.x) {
    float gate = 0.0f;
    float up = 0.0f;
#pragma unroll
    for (int k_warp = 0; k_warp < SplitK; ++k_warp) {
      gate += partials[0][k_warp][element];
      up += partials[1][k_warp][element];
    }
    const int output_row = row_base + (element / TileColumns);
    const int output_col = element % TileColumns;
    if (output_row < m) {
      // Match the existing SM70 silu_and_mul contract: round both GEMM
      // outputs to FP16 before the activation, round SiLU to FP16, then use
      // FP16 multiplication.  This makes fusion numerically equivalent to
      // QPN2 GEMM followed by the current activation kernel.
      const half gate_half = __float2half(gate);
      const half up_half = __float2half(up);
      const float gate_float = __half2float(gate_half);
      const half silu = __float2half(gate_float / (1.0f + expf(-gate_float)));
      output[static_cast<size_t>(output_row) * hidden +
             output_tile * TileColumns + output_col] = __hmul(silu, up_half);
    }
  }
}

template <int SplitK, int NAcc, int RowTiles = 1, bool TurboMindLayout = false,
          bool BundledScales = false, int KUnroll = 4,
          bool RebiasedScale = false>
__global__ void nvfp4_qpn2_gated_sm70_kernel(
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ group_scales,
    const half* __restrict__ input, half* __restrict__ output, int hidden,
    int k, int m, float global_scale) {
  nvfp4_qpn2_gated_accumulate_sm70<SplitK, NAcc, RowTiles, TurboMindLayout,
                                   BundledScales, KUnroll, RebiasedScale>(
      codes, group_scales, input, output, hidden, k, m, global_scale);
}

// Resident CTAs (32 warps/SM) hide HBM latency across both gate and up
// projections; narrow output tiles expose finer SM wave balance when needed.
template <int K, int NAcc = 2, bool TurboMindLayout = true,
          bool BundledScales = false, int TileColumns = 32>
__global__
__launch_bounds__(16 * TileColumns, 64 / TileColumns) void nvfp4_qpn2_gated_projection_sm70_kernel(
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ group_scales,
    const half* __restrict__ input, half* __restrict__ output, int hidden,
    int k, int m, float global_scale) {
  constexpr int KUnroll = (K == 5120 && !BundledScales) ? 8 : 4;
  nvfp4_qpn2_gated_accumulate_sm70<8, NAcc, 1, TurboMindLayout, BundledScales,
                                   KUnroll, true, TileColumns>(
      codes, group_scales, input, output, hidden, K > 0 ? K : k, m,
      global_scale);
}

// Qualified M<=8 gate/up shares A registers across both projections.
template <bool TurboMindLayout, bool BundledScales, bool Interleave,
          int NAcc = 1, int TileColumns = 32, bool RebiasedScale = false>
__global__ __launch_bounds__(
    8 * TileColumns,
    TileColumns == 16
        ? 4
        : 3) void nvfp4_qpn2_m8_paired_gated_sm70_kernel(const uint8_t* codes,
                                                         const uint8_t* scales,
                                                         const half* input,
                                                         half* output,
                                                         int hidden, int k,
                                                         int m, float global) {
  static_assert(TileColumns == 16 || TileColumns == 32);
  constexpr int Split = 8;
  constexpr int QuadsPerTile = TileColumns / 8;
  __shared__ float partials[2][Split][8 * TileColumns];
  const int lane = threadIdx.x & 31;
  const int qp = (lane >> 2) & 3;
  const int warp = (threadIdx.x >> 5) * (32 / TileColumns) + qp / QuadsPerTile;
  const int output_tile = blockIdx.x;
  const int tile0 = output_tile * TileColumns / 32;
  const int tile1 = tile0 + hidden / 32;
  const int mapped_lane =
      (lane & 19) |
      ((qp % QuadsPerTile + (output_tile % (32 / TileColumns)) * QuadsPerTile)
       << 2);
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int safe_row = row < m ? row : 0;
  const int groups = k / 16;
  const int per_warp = groups / Split;
  using Reader = Nvfp4PairReader<TurboMindLayout, BundledScales, RebiasedScale>;
  Reader readers[2] = {
      Reader(codes, scales, tile0, groups, mapped_lane, global),
      Reader(codes, scales, tile1, groups, mapped_lane, global)};
  float accum[2][NAcc][8] = {};
#pragma unroll 4
  for (int group = warp * per_warp; group < (warp + 1) * per_warp; ++group) {
    const half* a = input + static_cast<size_t>(safe_row) * k + group * 16;
    const uint4 a01 = __ldg(reinterpret_cast<const uint4*>(a));
    const uint4 a23 = __ldg(reinterpret_cast<const uint4*>(a + 8));
    const unsigned* a0 = reinterpret_cast<const unsigned*>(&a01);
    const unsigned* a1 = reinterpret_cast<const unsigned*>(&a23);
    if constexpr (Interleave) {
      half2 weights[2][8];
#pragma unroll
      for (int p = 0; p < 2; ++p) readers[p].load(group, weights[p]);
      const unsigned* b0 = reinterpret_cast<const unsigned*>(weights[0]);
      const unsigned* b1 = reinterpret_cast<const unsigned*>(weights[1]);
      VLLM_SM70_QPN2_MMA(accum[0][0], a0[0], a0[1], b0[0], b0[1]);
      VLLM_SM70_QPN2_MMA(accum[1][0], a0[0], a0[1], b1[0], b1[1]);
      VLLM_SM70_QPN2_MMA(accum[0][1 % NAcc], a0[2], a0[3], b0[2], b0[3]);
      VLLM_SM70_QPN2_MMA(accum[1][1 % NAcc], a0[2], a0[3], b1[2], b1[3]);
      VLLM_SM70_QPN2_MMA(accum[0][0], a1[0], a1[1], b0[4], b0[5]);
      VLLM_SM70_QPN2_MMA(accum[1][0], a1[0], a1[1], b1[4], b1[5]);
      VLLM_SM70_QPN2_MMA(accum[0][1 % NAcc], a1[2], a1[3], b0[6], b0[7]);
      VLLM_SM70_QPN2_MMA(accum[1][1 % NAcc], a1[2], a1[3], b1[6], b1[7]);
    } else {
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        half2 weights[8];
        readers[p].load(group, weights);
        const unsigned* b = reinterpret_cast<const unsigned*>(weights);
        VLLM_SM70_QPN2_MMA(accum[p][0], a0[0], a0[1], b[0], b[1]);
        VLLM_SM70_QPN2_MMA(accum[p][1 % NAcc], a0[2], a0[3], b[2], b[3]);
        VLLM_SM70_QPN2_MMA(accum[p][0], a1[0], a1[1], b[4], b[5]);
        VLLM_SM70_QPN2_MMA(accum[p][1 % NAcc], a1[2], a1[3], b[6], b[7]);
      }
    }
  }
#pragma unroll
  for (int p = 0; p < 2; ++p) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if constexpr (NAcc == 2) accum[p][0][i] += accum[p][1][i];
      const int r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
      const int c = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      partials[p][warp][r * TileColumns + (qp % QuadsPerTile) * 8 + c] =
          accum[p][0][i];
    }
  }
  __syncthreads();
  for (int e = threadIdx.x; e < 8 * TileColumns; e += blockDim.x) {
    const int out_row = e / TileColumns;
    if (out_row < m) {
      float gate = 0.0f, up = 0.0f;
#pragma unroll
      for (int w = 0; w < Split; ++w) {
        gate += partials[0][w][e];
        up += partials[1][w][e];
      }
      const half gh = __float2half(gate);
      const half uh = __float2half(up);
      const float gf = __half2float(gh);
      const half silu = __float2half(gf / (1.0f + expf(-gf)));
      output[static_cast<size_t>(out_row) * hidden + output_tile * TileColumns +
             e % TileColumns] = __hmul(silu, uh);
    }
  }
}

// Single-phase zero-spill cooperative batch GEMM for M=9..64 (16- or 32-col).
template <int Split, int NAcc, int RowTiles, bool TurboMindLayout,
          bool BundledScales, int TileColumns, int MinBlocks,
          bool RebiasedScale, bool DirectPush = false, int PushWorld = 4,
          int PushRank = 0>
__global__
__launch_bounds__(Split* TileColumns, MinBlocks) void nvfp4_qpn2_coop_batch_sm70_kernel(
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    const half* __restrict__ input, half* __restrict__ output, int n, int k,
    int m, float global_scale, vllm::sm70::Sm70Tp4MailboxPtrs mb = {}) {
  static_assert(RowTiles >= 2 && RowTiles <= 5);
  static_assert(TileColumns == 16 || TileColumns == 32);
  constexpr int QuadsPerTile = TileColumns / 8;
  __shared__ float partial[Split][8 * TileColumns];
  __shared__ int s_epoch[DirectPush ? 64 : 1];
  if constexpr (DirectPush) {
    static_assert(TileColumns == 32 && Split == 8);
    if (threadIdx.x < m) {
      const auto* meta =
          reinterpret_cast<const volatile uint32_t*>(mb.ptrs[PushRank]);
      s_epoch[threadIdx.x] = ((meta[threadIdx.x] + 1) & 1u) *
                             (PushWorld == 4 ? 4 : 1) *
                             vllm::sm70::kSm70PublishedStride;
    }
  }

  const int lane = threadIdx.x & 31;
  const int qp = (lane >> 2) & 3;
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int warp = (threadIdx.x >> 5) * (32 / TileColumns) + qp / QuadsPerTile;
  const int row_base = blockIdx.x * RowTiles * 8;
  const int output_tile = blockIdx.y;
  const int tile = output_tile * TileColumns / 32;
  const int mapped_lane =
      (lane & 19) |
      ((qp % QuadsPerTile + (output_tile % (32 / TileColumns)) * QuadsPerTile)
       << 2);
  const int groups = k >> 4;
  const int per_warp = groups / Split;
  const int begin = warp * per_warp;
  const int end = begin + per_warp;

  const Nvfp4PairReader<TurboMindLayout, BundledScales, RebiasedScale> reader(
      codes, scales, tile, groups, mapped_lane, global_scale);

  float accum[RowTiles][NAcc][8] = {};
  uint2 next_codes = reader.codes.load(begin);
  uint8_t next_scale = __ldg(reader.scales + static_cast<size_t>(begin) *
                                                 (BundledScales ? 288 : 32));
#pragma unroll 1
  for (int group = begin; group < end; ++group) {
    const uint2 cur_codes = next_codes;
    const uint8_t cur_scale = next_scale;
    if (group + 1 < end) {
      next_codes = reader.codes.load(group + 1);
      next_scale = __ldg(reader.scales + static_cast<size_t>(group + 1) *
                                             (BundledScales ? 288 : 32));
    }
    const half2 scale = nvfp4_effective_scale(cur_scale, global_scale);
    half2 weights[8];
    dequant_e2m1x8<RebiasedScale>(cur_codes.x, scale, weights);
    dequant_e2m1x8<RebiasedScale>(cur_codes.y, scale, weights + 4);
    const unsigned* b = reinterpret_cast<const unsigned*>(weights);
    const half* a_group = input + static_cast<size_t>(group) * m * 16;
#pragma unroll
    for (int tr = 0; tr < RowTiles; ++tr) {
      const int row = row_base + tr * 8 + local_row;
      const int safe_row = row < m ? row : 0;
      const half* a = a_group + safe_row * 16;
      const uint4 a01 = __ldg(reinterpret_cast<const uint4*>(a));
      const uint4 a23 = __ldg(reinterpret_cast<const uint4*>(a + 8));
      const unsigned* a0 = reinterpret_cast<const unsigned*>(&a01);
      const unsigned* a1 = reinterpret_cast<const unsigned*>(&a23);
      VLLM_SM70_QPN2_MMA(accum[tr][0], a0[0], a0[1], b[0], b[1]);
      VLLM_SM70_QPN2_MMA(accum[tr][1 % NAcc], a0[2], a0[3], b[2], b[3]);
      VLLM_SM70_QPN2_MMA(accum[tr][0], a1[0], a1[1], b[4], b[5]);
      VLLM_SM70_QPN2_MMA(accum[tr][1 % NAcc], a1[2], a1[3], b[6], b[7]);
    }
  }

#pragma unroll
  for (int tr = 0; tr < RowTiles; ++tr) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if constexpr (NAcc == 2) accum[tr][0][i] += accum[tr][1][i];
      const int r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
      const int c = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      partial[warp][r * TileColumns + (qp % QuadsPerTile) * 8 + c] =
          accum[tr][0][i];
    }
    __syncthreads();
    if constexpr (DirectPush) {
      const int e = threadIdx.x;
      const int row = row_base + tr * 8 + (e >> 5);
      const int lane_col = e & 31;
      if (row < m) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < Split; ++w) sum += partial[w][e];
        const half out_h = __float2half(sum);
        output[static_cast<size_t>(row) * n + output_tile * 32 + lane_col] =
            out_h;
        const uint16_t bits =
            vllm::sm70::sm70_mb_escape_u16(__half_as_ushort(out_h));
        const unsigned hi = __shfl_down_sync(0xffffffffu, bits, 1);
        const unsigned w0 = static_cast<unsigned>(bits) | (hi << 16);
        const unsigned w1 = __shfl_down_sync(0xffffffffu, w0, 2);
        const unsigned w2 = __shfl_down_sync(0xffffffffu, w0, 4);
        const unsigned w3 = __shfl_down_sync(0xffffffffu, w0, 6);
        if ((lane_col & 7) == 0) {
          const int epoch = s_epoch[row];
          const int pack = row * vllm::sm70::kSm70PublishedPacksPerRow +
                           output_tile * 4 + (lane_col >> 3);
          const uint4 pack_v4 = make_uint4(w0, w1, w2, w3);
          if constexpr (PushWorld == 4) {
#pragma unroll
            for (int peer = 0; peer < 4; ++peer) {
              if (peer != PushRank) {
                char* dst = static_cast<char*>(mb.ptrs[peer]) +
                            vllm::sm70::kSm70PublishedMetaBytes;
                vllm::sm70::sm70_mb_store_v4(
                    pack_v4,
                    dst + (epoch + PushRank * vllm::sm70::kSm70PublishedStride +
                           pack) *
                              16);
              }
            }
          } else {
            static_assert(PushWorld == 2);
            constexpr int Peer = 1 - PushRank;
            char* dst = static_cast<char*>(mb.ptrs[Peer]) +
                        vllm::sm70::kSm70PublishedMetaBytes;
            vllm::sm70::sm70_mb_store_v4(pack_v4, dst + (epoch + pack) * 16);
          }
        }
      }
    } else {
      for (int e = threadIdx.x; e < 8 * TileColumns; e += blockDim.x) {
        const int row = row_base + tr * 8 + e / TileColumns;
        if (row < m) {
          float sum = 0.0f;
#pragma unroll
          for (int w = 0; w < Split; ++w) sum += partial[w][e];
          output[static_cast<size_t>(row) * n + output_tile * TileColumns +
                 e % TileColumns] = __float2half(sum);
        }
      }
    }
    if (tr + 1 < RowTiles) __syncthreads();
  }
}

// Paired two-tile (64-column GEMM or 32+32 gated-SiLU) zero-spill batch kernel.
// Issues two independent 256-byte weight loads per warp to saturate HBM2 MLP
// while sharing K16 activation broadcasts from L1 across both tiles.
template <int Split, int RowTiles, bool Gated, bool TurboMindLayout,
          bool BundledScales, int MinBlocks, bool RebiasedScale>
__global__
__launch_bounds__(Split * 32, MinBlocks) void nvfp4_qpn2_pair_batch_sm70_kernel(
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    const half* __restrict__ input, half* __restrict__ output,
    half* __restrict__ k16_output, int width, int k, int m,
    float global_scale) {
  static_assert(RowTiles >= 2 && RowTiles <= 5);
  __shared__ float partial[2][Split][256];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int qp = (lane >> 2) & 3;
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int row_base = blockIdx.x * RowTiles * 8;
  const int out_pair = blockIdx.y;
  const int total_tiles = width / 32;
  const int tile0 = Gated ? out_pair : 2 * out_pair;
  const int tile1 = Gated ? out_pair + total_tiles : 2 * out_pair + 1;
  const bool has_tile1 = Gated || (tile1 < total_tiles);
  const int safe_tile1 = has_tile1 ? tile1 : tile0;
  const int groups = k >> 4;
  const int per_warp = groups / Split;
  const int begin = warp * per_warp;
  const int end = begin + per_warp;

  const Nvfp4PairReader<TurboMindLayout, BundledScales, RebiasedScale> r0(
      codes, scales, tile0, groups, lane, global_scale);
  const Nvfp4PairReader<TurboMindLayout, BundledScales, RebiasedScale> r1(
      codes, scales, safe_tile1, groups, lane, global_scale);

  float accum[2][RowTiles][8] = {};
#pragma unroll 1
  for (int group = begin; group < end; ++group) {
    half2 w0[8], w1[8];
    r0.load(group, w0);
    r1.load(group, w1);
    const unsigned* b0 = reinterpret_cast<const unsigned*>(w0);
    const unsigned* b1 = reinterpret_cast<const unsigned*>(w1);
    const half* a_group = input + static_cast<size_t>(group) * m * 16;
#pragma unroll
    for (int tr = 0; tr < RowTiles; ++tr) {
      const int row = row_base + tr * 8 + local_row;
      const int safe_row = row < m ? row : 0;
      const half* a = a_group + safe_row * 16;
      const uint4 a01 = __ldg(reinterpret_cast<const uint4*>(a));
      const uint4 a23 = __ldg(reinterpret_cast<const uint4*>(a + 8));
      const unsigned* a0 = reinterpret_cast<const unsigned*>(&a01);
      const unsigned* a1 = reinterpret_cast<const unsigned*>(&a23);
      VLLM_SM70_QPN2_MMA(accum[0][tr], a0[0], a0[1], b0[0], b0[1]);
      VLLM_SM70_QPN2_MMA(accum[1][tr], a0[0], a0[1], b1[0], b1[1]);
      VLLM_SM70_QPN2_MMA(accum[0][tr], a0[2], a0[3], b0[2], b0[3]);
      VLLM_SM70_QPN2_MMA(accum[1][tr], a0[2], a0[3], b1[2], b1[3]);
      VLLM_SM70_QPN2_MMA(accum[0][tr], a1[0], a1[1], b0[4], b0[5]);
      VLLM_SM70_QPN2_MMA(accum[1][tr], a1[0], a1[1], b1[4], b1[5]);
      VLLM_SM70_QPN2_MMA(accum[0][tr], a1[2], a1[3], b0[6], b0[7]);
      VLLM_SM70_QPN2_MMA(accum[1][tr], a1[2], a1[3], b1[6], b1[7]);
    }
  }

#pragma unroll
  for (int tr = 0; tr < RowTiles; ++tr) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
        const int c = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
        partial[p][warp][r * 32 + qp * 8 + c] = accum[p][tr][i];
      }
    }
    __syncthreads();
    for (int e = threadIdx.x; e < 256; e += blockDim.x) {
      const int row = row_base + tr * 8 + e / 32;
      if (row < m) {
        float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
        for (int w = 0; w < Split; ++w) {
          s0 += partial[0][w][e];
          s1 += partial[1][w][e];
        }
        if constexpr (Gated) {
          const half gh = __float2half(s0);
          const half uh = __float2half(s1);
          const float gf = __half2float(gh);
          const half result = __hmul(__float2half(gf / (1.0f + expf(-gf))), uh);
          const int col = tile0 * 32 + e % 32;
          output[static_cast<size_t>(row) * width + col] = result;
          if (k16_output != nullptr) {
            k16_output[vllm::sm70::k16_half_index(row, col, m)] = result;
          }
        } else {
          output[static_cast<size_t>(row) * width + tile0 * 32 + e % 32] =
              __float2half(s0);
          if (has_tile1) {
            output[static_cast<size_t>(row) * width + tile1 * 32 + e % 32] =
                __float2half(s1);
          }
        }
      }
    }
    if (tr + 1 < RowTiles) __syncthreads();
  }
}

// Phased two-phase register-carry paired gated batch kernel for RowTiles == 5
// (M=33..40). Splits 8 physical warps across the 2 projections (4 warps each)
// and runs 2 K-phases, halving accumulators (80 -> 40) to eliminate register
// spills and reach 2 CTAs/SM while preserving exact ascending w=0..7 FP32 sum.
template <int RowTiles, bool TurboMindLayout, bool BundledScales,
          bool RebiasedScale, int FixedM = 0, int FixedK = 0>
__global__
__launch_bounds__(256, 2) void nvfp4_qpn2_phased_gated_batch_sm70_kernel(
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    const half* __restrict__ input, half* __restrict__ output,
    half* __restrict__ k16_output, int hidden, int k_arg, int m_arg,
    float global_scale) {
  static_assert(RowTiles == 5);
  constexpr int kSplits = 8;
  constexpr int kPhysicalWarps = 4;
  constexpr int kElements = RowTiles * 8 * 32;  // 1280
  constexpr int kThreads = 256;
  constexpr int kSlots = (kElements + kThreads - 1) / kThreads;  // 5
  const int k = FixedK > 0 ? FixedK : k_arg;
  const int m = FixedM > 0 ? FixedM : m_arg;
  __shared__ float partial[2][kPhysicalWarps][kElements];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int projection = warp / kPhysicalWarps;  // 0 = gate, 1 = up
  const int physical = warp % kPhysicalWarps;    // 0..3
  const int qp = (lane >> 2) & 3;
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int row_base = FixedM > 0 ? 0 : (blockIdx.x * RowTiles * 8);
  const int out_tile = blockIdx.y;
  const int total_tiles = hidden / 32;
  const int tile = out_tile + projection * total_tiles;
  const int groups = k >> 4;
  const int per_warp = groups / kSplits;

  const Nvfp4PairReader<TurboMindLayout, BundledScales, RebiasedScale> reader(
      codes, scales, tile, groups, lane, global_scale);

  float carry[kSlots] = {};
  float carry_up[kSlots] = {};

#pragma unroll
  for (int phase = 0; phase < kSplits / kPhysicalWarps; ++phase) {
    float accum[RowTiles][8] = {};
    const int logical = physical + phase * kPhysicalWarps;
    const int begin = logical * per_warp;
    const int end = begin + per_warp;
    uint2 next_codes = reader.codes.load(begin);
    uint8_t next_scale = __ldg(reader.scales + static_cast<size_t>(begin) *
                                                   (BundledScales ? 288 : 32));
#pragma unroll 1
    for (int group = begin; group < end; ++group) {
      const uint2 cur_codes = next_codes;
      const uint8_t cur_scale = next_scale;
      if (group + 1 < end) {
        next_codes = reader.codes.load(group + 1);
        next_scale = __ldg(reader.scales + static_cast<size_t>(group + 1) *
                                               (BundledScales ? 288 : 32));
      }
      const half2 scale = nvfp4_effective_scale(cur_scale, global_scale);
      half2 weights[8];
      dequant_e2m1x8<RebiasedScale>(cur_codes.x, scale, weights);
      dequant_e2m1x8<RebiasedScale>(cur_codes.y, scale, weights + 4);
      const unsigned* b = reinterpret_cast<const unsigned*>(weights);
      const half* a_group = input + static_cast<size_t>(group) * m * 16;
#pragma unroll
      for (int tr = 0; tr < RowTiles; ++tr) {
        const half* a;
        if constexpr (FixedM == 40) {
          a = a_group + (tr * 8 + local_row) * 16;
        } else {
          const int row = row_base + tr * 8 + local_row;
          const int safe_row = row < m ? row : 0;
          a = a_group + safe_row * 16;
        }
        const uint4 a01 = __ldg(reinterpret_cast<const uint4*>(a));
        const uint4 a23 = __ldg(reinterpret_cast<const uint4*>(a + 8));
        const unsigned* a0 = reinterpret_cast<const unsigned*>(&a01);
        const unsigned* a1 = reinterpret_cast<const unsigned*>(&a23);
        VLLM_SM70_QPN2_MMA(accum[tr], a0[0], a0[1], b[0], b[1]);
        VLLM_SM70_QPN2_MMA(accum[tr], a0[2], a0[3], b[2], b[3]);
        VLLM_SM70_QPN2_MMA(accum[tr], a1[0], a1[1], b[4], b[5]);
        VLLM_SM70_QPN2_MMA(accum[tr], a1[2], a1[3], b[6], b[7]);
      }
    }
#pragma unroll
    for (int tr = 0; tr < RowTiles; ++tr) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r = tr * 8 + (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
        const int c = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
        partial[projection][physical][r * 32 + qp * 8 + c] = accum[tr][i];
      }
    }
    __syncthreads();
#pragma unroll
    for (int slot = 0; slot < kSlots; ++slot) {
      const int e = threadIdx.x + slot * kThreads;
      if (e >= kElements) continue;
      float s0 = carry[slot];
      float s1 = carry_up[slot];
#pragma unroll
      for (int w = 0; w < kPhysicalWarps; ++w) {
        s0 += partial[0][w][e];
        s1 += partial[1][w][e];
      }
      if (phase + 1 < kSplits / kPhysicalWarps) {
        carry[slot] = s0;
        carry_up[slot] = s1;
      } else {
        const int row = row_base + e / 32;
        if (row < m) {
          const half gh = __float2half(s0);
          const half uh = __float2half(s1);
          const float gf = __half2float(gh);
          const half result = __hmul(__float2half(gf / (1.0f + expf(-gf))), uh);
          const int col = out_tile * 32 + e % 32;
          output[static_cast<size_t>(row) * hidden + col] = result;
          if (k16_output != nullptr) {
            k16_output[vllm::sm70::k16_half_index(row, col, m)] = result;
          }
        }
      }
    }
    if (phase + 1 < kSplits / kPhysicalWarps) __syncthreads();
  }
}

// Quadpair-split 16-column single-phase gated-SiLU batch kernel for RowTiles==5
// (M=33..40). Within every warp, qp=0,1 compute 16 gate columns and qp=2,3
// compute the matching 16 up columns on the SAME K-group: 100% uniform L1
// activation broadcasts, only 40 accum regs (REG:121 STACK:0), 4 KiB SMEM
// (preserving 112 KiB L1), and 272 CTAs on 80 SMs (4:3 balance vs 2:1).
template <int RowTiles, bool RebiasedScale, int FixedM = 0, int FixedK = 0>
__global__
__launch_bounds__(128, 3) void nvfp4_qpn2_qp_split_gated_batch_sm70_kernel(
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    const half* __restrict__ input, half* __restrict__ output,
    half* __restrict__ k16_output, int hidden, int k_arg, int m_arg,
    float global_scale) {
  static_assert(RowTiles == 5);
  constexpr int kSplit = 4;
  const int k = FixedK > 0 ? FixedK : k_arg;
  const int m = FixedM > 0 ? FixedM : m_arg;
  __shared__ float partial[2][kSplit][128];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int qp = (lane >> 2) & 3;
  const int proj = qp >> 1;     // 0 = gate (qp 0,1), 1 = up (qp 2,3)
  const int local_qp = qp & 1;  // 0 or 1
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int row_base = FixedM > 0 ? 0 : (blockIdx.x * RowTiles * 8);
  const int out_tile = blockIdx.y;  // 0 .. hidden/16 - 1
  const int tile = (out_tile >> 1) + proj * (hidden >> 5);
  const int mapped_lane = (lane & 19) | ((local_qp + (out_tile & 1) * 2) << 2);
  const int groups = k >> 4;
  const int per_warp = groups / kSplit;
  const int begin = warp * per_warp;
  const int end = begin + per_warp;

  const Nvfp4PairReader<false, false, RebiasedScale> reader(
      codes, scales, tile, groups, mapped_lane, global_scale);

  float accum[RowTiles][8] = {};
  uint2 next_codes = reader.codes.load(begin);
  uint8_t next_scale = __ldg(reader.scales + static_cast<size_t>(begin) * 32);
#pragma unroll 1
  for (int group = begin; group < end; ++group) {
    const uint2 cur_codes = next_codes;
    const uint8_t cur_scale = next_scale;
    if (group + 1 < end) {
      next_codes = reader.codes.load(group + 1);
      next_scale = __ldg(reader.scales + static_cast<size_t>(group + 1) * 32);
    }
    const half2 scale = nvfp4_effective_scale(cur_scale, global_scale);
    half2 weights[8];
    dequant_e2m1x8<RebiasedScale>(cur_codes.x, scale, weights);
    dequant_e2m1x8<RebiasedScale>(cur_codes.y, scale, weights + 4);
    const unsigned* b = reinterpret_cast<const unsigned*>(weights);
    const half* a_group = input + static_cast<size_t>(group) * m * 16;
#pragma unroll
    for (int tr = 0; tr < RowTiles; ++tr) {
      const half* a;
      if constexpr (FixedM == 40) {
        a = a_group + (tr * 8 + local_row) * 16;
      } else {
        const int row = row_base + tr * 8 + local_row;
        const int safe_row = row < m ? row : 0;
        a = a_group + safe_row * 16;
      }
      const uint4 a01 = __ldg(reinterpret_cast<const uint4*>(a));
      const uint4 a23 = __ldg(reinterpret_cast<const uint4*>(a + 8));
      const unsigned* a0 = reinterpret_cast<const unsigned*>(&a01);
      const unsigned* a1 = reinterpret_cast<const unsigned*>(&a23);
      VLLM_SM70_QPN2_MMA(accum[tr], a0[0], a0[1], b[0], b[1]);
      VLLM_SM70_QPN2_MMA(accum[tr], a0[2], a0[3], b[2], b[3]);
      VLLM_SM70_QPN2_MMA(accum[tr], a1[0], a1[1], b[4], b[5]);
      VLLM_SM70_QPN2_MMA(accum[tr], a1[2], a1[3], b[6], b[7]);
    }
  }

#pragma unroll
  for (int tr = 0; tr < RowTiles; ++tr) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
      const int c = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      partial[proj][warp][r * 16 + local_qp * 8 + c] = accum[tr][i];
    }
    __syncthreads();
    const int e = threadIdx.x;
    const int row = row_base + tr * 8 + (e >> 4);
    if (FixedM == 40 || row < m) {
      const float sg = partial[0][0][e] + partial[0][1][e] + partial[0][2][e] +
                       partial[0][3][e];
      const float su = partial[1][0][e] + partial[1][1][e] + partial[1][2][e] +
                       partial[1][3][e];
      const half gh = __float2half(sg);
      const half uh = __float2half(su);
      const float gf = __half2float(gh);
      const half result = __hmul(__float2half(gf / (1.0f + expf(-gf))), uh);
      const int col = out_tile * 16 + (e & 15);
      output[static_cast<size_t>(row) * hidden + col] = result;
      if (k16_output != nullptr) {
        k16_output[vllm::sm70::k16_half_index(row, col, m)] = result;
      }
    }
    if (tr + 1 < RowTiles) __syncthreads();
  }
}

// Narrow 16-column paired gated fallback when hidden / 32 < SM count.
template <int Split, int RowTiles, bool TurboMindLayout, bool BundledScales,
          int MinBlocks, bool RebiasedScale>
__global__
__launch_bounds__(Split * 16, MinBlocks) void nvfp4_qpn2_paired_gated_narrow_sm70_kernel(
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    const half* __restrict__ input, half* __restrict__ output,
    half* __restrict__ k16_output, int hidden, int k, int m,
    float global_scale) {
  static_assert(RowTiles >= 3 && RowTiles <= 5);
  __shared__ float partial[2][Split][128];

  const int lane = threadIdx.x & 31;
  const int qp = (lane >> 2) & 3;
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int warp = (threadIdx.x >> 5) * 2 + qp / 2;
  const int row_base = blockIdx.x * RowTiles * 8;
  const int output_tile = blockIdx.y;
  const int tile0 = output_tile / 2;
  const int tile1 = tile0 + hidden / 32;
  const int mapped_lane =
      (lane & 19) | (((qp % 2) + (output_tile % 2) * 2) << 2);
  const int groups = k >> 4;
  const int per_warp = groups / Split;
  const int begin = warp * per_warp;
  const int end = begin + per_warp;

  const Nvfp4PairReader<TurboMindLayout, BundledScales, RebiasedScale> r0(
      codes, scales, tile0, groups, mapped_lane, global_scale);
  const Nvfp4PairReader<TurboMindLayout, BundledScales, RebiasedScale> r1(
      codes, scales, tile1, groups, mapped_lane, global_scale);

  float accum[2][RowTiles][8] = {};
#pragma unroll 1
  for (int group = begin; group < end; ++group) {
    half2 w0[8], w1[8];
    r0.load(group, w0);
    r1.load(group, w1);
    const unsigned* b0 = reinterpret_cast<const unsigned*>(w0);
    const unsigned* b1 = reinterpret_cast<const unsigned*>(w1);
    const half* a_group = input + static_cast<size_t>(group) * m * 16;
#pragma unroll
    for (int tr = 0; tr < RowTiles; ++tr) {
      const int row = row_base + tr * 8 + local_row;
      const int safe_row = row < m ? row : 0;
      const half* a = a_group + safe_row * 16;
      const uint4 a01 = __ldg(reinterpret_cast<const uint4*>(a));
      const uint4 a23 = __ldg(reinterpret_cast<const uint4*>(a + 8));
      const unsigned* a0 = reinterpret_cast<const unsigned*>(&a01);
      const unsigned* a1 = reinterpret_cast<const unsigned*>(&a23);
      VLLM_SM70_QPN2_MMA(accum[0][tr], a0[0], a0[1], b0[0], b0[1]);
      VLLM_SM70_QPN2_MMA(accum[1][tr], a0[0], a0[1], b1[0], b1[1]);
      VLLM_SM70_QPN2_MMA(accum[0][tr], a0[2], a0[3], b0[2], b0[3]);
      VLLM_SM70_QPN2_MMA(accum[1][tr], a0[2], a0[3], b1[2], b1[3]);
      VLLM_SM70_QPN2_MMA(accum[0][tr], a1[0], a1[1], b0[4], b0[5]);
      VLLM_SM70_QPN2_MMA(accum[1][tr], a1[0], a1[1], b1[4], b1[5]);
      VLLM_SM70_QPN2_MMA(accum[0][tr], a1[2], a1[3], b0[6], b0[7]);
      VLLM_SM70_QPN2_MMA(accum[1][tr], a1[2], a1[3], b1[6], b1[7]);
    }
  }

#pragma unroll
  for (int tr = 0; tr < RowTiles; ++tr) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
        const int c = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
        partial[p][warp][r * 16 + (qp % 2) * 8 + c] = accum[p][tr][i];
      }
    }
    __syncthreads();
    for (int e = threadIdx.x; e < 128; e += blockDim.x) {
      const int row = row_base + tr * 8 + e / 16;
      if (row < m) {
        float gate = 0.0f, up = 0.0f;
#pragma unroll
        for (int w = 0; w < Split; ++w) {
          gate += partial[0][w][e];
          up += partial[1][w][e];
        }
        const half gh = __float2half(gate);
        const half uh = __float2half(up);
        const float gf = __half2float(gh);
        const half result = __hmul(__float2half(gf / (1.0f + expf(-gf))), uh);
        const int col = output_tile * 16 + e % 16;
        output[static_cast<size_t>(row) * hidden + col] = result;
        if (k16_output != nullptr) {
          k16_output[vllm::sm70::k16_half_index(row, col, m)] = result;
        }
      }
    }
    if (tr + 1 < RowTiles) __syncthreads();
  }
}

template <int RowTiles, bool TurboMindLayout, bool BundledScales>
void launch_qpn2_coop_batch(const uint8_t* codes, const uint8_t* scales,
                            const half* packed_input, half* output, int n,
                            int k, int m, float global_scale,
                            cudaStream_t stream) {
  const int row_blocks = (m + RowTiles * 8 - 1) / (RowTiles * 8);
  const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const bool rebias =
      global_scale > 0.0f && global_scale <= 65504.0f / (16384.0f * 480.0f);
  const int pairs = (n + 63) / 64;
  const bool can_split16 = ((k >> 4) % 16 == 0);
  if (pairs * row_blocks >= (sms * 3) / 4 &&
      !(RowTiles == 5 && (n / 32) * row_blocks >= sms)) {
    const dim3 grid(row_blocks, pairs);
    if constexpr (RowTiles == 5) {
      // RowTiles == 5 holds 80 FP32 accumulators (~140 regs); 256 threads with
      // MinBlocks = 1 avoids all register spills while keeping 2x weight MLP.
      if (rebias) {
        nvfp4_qpn2_pair_batch_sm70_kernel<8, RowTiles, false, TurboMindLayout,
                                          BundledScales, 1, true>
            <<<grid, 256, 0, stream>>>(codes, scales, packed_input, output,
                                       nullptr, n, k, m, global_scale);
      } else {
        nvfp4_qpn2_pair_batch_sm70_kernel<8, RowTiles, false, TurboMindLayout,
                                          BundledScales, 1, false>
            <<<grid, 256, 0, stream>>>(codes, scales, packed_input, output,
                                       nullptr, n, k, m, global_scale);
      }
    } else if (can_split16) {
      if (rebias) {
        nvfp4_qpn2_pair_batch_sm70_kernel<16, RowTiles, false, TurboMindLayout,
                                          BundledScales, 1, true>
            <<<grid, 512, 0, stream>>>(codes, scales, packed_input, output,
                                       nullptr, n, k, m, global_scale);
      } else {
        nvfp4_qpn2_pair_batch_sm70_kernel<16, RowTiles, false, TurboMindLayout,
                                          BundledScales, 1, false>
            <<<grid, 512, 0, stream>>>(codes, scales, packed_input, output,
                                       nullptr, n, k, m, global_scale);
      }
    } else {
      if (rebias) {
        nvfp4_qpn2_pair_batch_sm70_kernel<8, RowTiles, false, TurboMindLayout,
                                          BundledScales, 2, true>
            <<<grid, 256, 0, stream>>>(codes, scales, packed_input, output,
                                       nullptr, n, k, m, global_scale);
      } else {
        nvfp4_qpn2_pair_batch_sm70_kernel<8, RowTiles, false, TurboMindLayout,
                                          BundledScales, 2, false>
            <<<grid, 256, 0, stream>>>(codes, scales, packed_input, output,
                                       nullptr, n, k, m, global_scale);
      }
    }
  } else if ((n / 32) * row_blocks >= sms) {
    if constexpr (RowTiles == 5 && !TurboMindLayout && !BundledScales) {
      // N=3072/3584 (96/112 32-col CTAs on 80 SMs) suffer 2:1 wave-2 imbalance;
      // 16-col (192/224 CTAs, 128t, 4 CTAs/SM) is bit-exact and faster on V100.
      if (rebias && (n == 3072 || n == 3584) && k == 5120 && row_blocks == 1) {
        const dim3 grid16(1, n / 16);
        nvfp4_qpn2_coop_batch_sm70_kernel<8, 1, 5, false, false, 16, 4, true>
            <<<grid16, 128, 0, stream>>>(codes, scales, packed_input, output, n,
                                         k, m, global_scale);
        return;
      }
    }
    const dim3 grid(row_blocks, n / 32);
    if (RowTiles == 5 || !can_split16) {
      // For RowTiles == 5 (M=33..40), Split=8 with 256 threads hits 2 CTAs/SM
      // (40 accumulators, zero spills) and exact ascending w=0..7 FP32 sum.
      if (rebias) {
        nvfp4_qpn2_coop_batch_sm70_kernel<8, 1, RowTiles, TurboMindLayout,
                                          BundledScales, 32, 2, true>
            <<<grid, 256, 0, stream>>>(codes, scales, packed_input, output, n,
                                       k, m, global_scale);
      } else {
        nvfp4_qpn2_coop_batch_sm70_kernel<8, 1, RowTiles, TurboMindLayout,
                                          BundledScales, 32, 2, false>
            <<<grid, 256, 0, stream>>>(codes, scales, packed_input, output, n,
                                       k, m, global_scale);
      }
    } else {
      if (rebias) {
        nvfp4_qpn2_coop_batch_sm70_kernel<16, 1, RowTiles, TurboMindLayout,
                                          BundledScales, 32, 1, true>
            <<<grid, 512, 0, stream>>>(codes, scales, packed_input, output, n,
                                       k, m, global_scale);
      } else {
        nvfp4_qpn2_coop_batch_sm70_kernel<16, 1, RowTiles, TurboMindLayout,
                                          BundledScales, 32, 1, false>
            <<<grid, 512, 0, stream>>>(codes, scales, packed_input, output, n,
                                       k, m, global_scale);
      }
    }
  } else {
    constexpr int MinBlocks = (RowTiles == 5) ? 3 : 4;
    const dim3 grid(row_blocks, n / 16);
    if (rebias) {
      nvfp4_qpn2_coop_batch_sm70_kernel<8, 2, RowTiles, TurboMindLayout,
                                        BundledScales, 16, MinBlocks, true>
          <<<grid, 128, 0, stream>>>(codes, scales, packed_input, output, n, k,
                                     m, global_scale);
    } else {
      nvfp4_qpn2_coop_batch_sm70_kernel<8, 2, RowTiles, TurboMindLayout,
                                        BundledScales, 16, MinBlocks, false>
          <<<grid, 128, 0, stream>>>(codes, scales, packed_input, output, n, k,
                                     m, global_scale);
    }
  }
}

template <int RowTiles, bool TurboMindLayout, bool BundledScales>
void launch_qpn2_paired_gated_batch(const uint8_t* codes, const uint8_t* scales,
                                    const half* packed_input, half* output,
                                    half* k16_output, int hidden, int k, int m,
                                    float global_scale, cudaStream_t stream) {
  const int row_blocks = (m + RowTiles * 8 - 1) / (RowTiles * 8);
  const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const bool rebias =
      global_scale > 0.0f && global_scale <= 65504.0f / (16384.0f * 480.0f);
  if ((hidden / 32) * row_blocks < sms) {
    constexpr int MinBlocks = (RowTiles <= 4) ? 4 : 3;
    const dim3 grid(row_blocks, hidden / 16);
    if (rebias) {
      nvfp4_qpn2_paired_gated_narrow_sm70_kernel<8, RowTiles, TurboMindLayout,
                                                 BundledScales, MinBlocks, true>
          <<<grid, 128, 0, stream>>>(codes, scales, packed_input, output,
                                     k16_output, hidden, k, m, global_scale);
    } else {
      nvfp4_qpn2_paired_gated_narrow_sm70_kernel<
          8, RowTiles, TurboMindLayout, BundledScales, MinBlocks, false>
          <<<grid, 128, 0, stream>>>(codes, scales, packed_input, output,
                                     k16_output, hidden, k, m, global_scale);
    }
  } else if constexpr (RowTiles == 5) {
    const dim3 grid(row_blocks, hidden / 32);
    auto launch_phased = [&](auto kernel) {
      // 40 KiB static SMEM per CTA fits 2 CTAs/SM under Volta's 96 KiB SMEM
      // carveout.
      static thread_local std::unordered_set<uint64_t> configured;
      int dev = 0;
      cudaGetDevice(&dev);
      const uint64_t key =
          (static_cast<uint64_t>(dev) << 48) ^
          reinterpret_cast<uintptr_t>(reinterpret_cast<const void*>(kernel));
      if (configured.find(key) == configured.end()) {
        cudaFuncSetAttribute(kernel,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        configured.insert(key);
      }
      kernel<<<grid, 256, 0, stream>>>(codes, scales, packed_input, output,
                                       k16_output, hidden, k, m, global_scale);
    };
    if constexpr (!TurboMindLayout && !BundledScales) {
      if (rebias && k == 5120 && row_blocks == 1 && (hidden / 16) >= sms) {
        const dim3 grid16(1, hidden / 16);
        if (m == 40) {
          nvfp4_qpn2_qp_split_gated_batch_sm70_kernel<5, true, 40, 5120>
              <<<grid16, 128, 0, stream>>>(codes, scales, packed_input, output,
                                           k16_output, hidden, k, m,
                                           global_scale);
        } else {
          nvfp4_qpn2_qp_split_gated_batch_sm70_kernel<5, true, 0, 5120>
              <<<grid16, 128, 0, stream>>>(codes, scales, packed_input, output,
                                           k16_output, hidden, k, m,
                                           global_scale);
        }
        return;
      }
    }
    if (rebias) {
      if (m == 40 && k == 5120) {
        launch_phased(nvfp4_qpn2_phased_gated_batch_sm70_kernel<
                      5, TurboMindLayout, BundledScales, true, 40, 5120>);
      } else {
        launch_phased(
            nvfp4_qpn2_phased_gated_batch_sm70_kernel<5, TurboMindLayout,
                                                      BundledScales, true>);
      }
    } else {
      launch_phased(
          nvfp4_qpn2_phased_gated_batch_sm70_kernel<5, TurboMindLayout,
                                                    BundledScales, false>);
    }
  } else {
    constexpr int MinBlocks = 2;
    const dim3 grid(row_blocks, hidden / 32);
    if (rebias) {
      nvfp4_qpn2_pair_batch_sm70_kernel<8, RowTiles, true, TurboMindLayout,
                                        BundledScales, MinBlocks, true>
          <<<grid, 256, 0, stream>>>(codes, scales, packed_input, output,
                                     k16_output, hidden, k, m, global_scale);
    } else {
      nvfp4_qpn2_pair_batch_sm70_kernel<8, RowTiles, true, TurboMindLayout,
                                        BundledScales, MinBlocks, false>
          <<<grid, 256, 0, stream>>>(codes, scales, packed_input, output,
                                     k16_output, hidden, k, m, global_scale);
    }
  }
}

template <int SplitK, int NAcc, int RowTiles = 1, bool TurboMindLayout = false,
          bool BundledScales = false>
void launch_qpn2(const uint8_t* codes, const uint8_t* scales, const half* input,
                 half* output, int n, int k, int m, float global_scale,
                 cudaStream_t stream) {
  constexpr int kRowsPerCta = kQpn2RowsPerCta * RowTiles;
  const int row_blocks = (m + kRowsPerCta - 1) / kRowsPerCta;
  // Schedule adjacent row blocks against the same TurboMind weight tile.
  // Reusing it before traversing N improves cache locality without repacking.
  const dim3 grid =
      TurboMindLayout ? dim3(row_blocks, n / 32) : dim3(n / 32, row_blocks);
  if constexpr (NAcc == 2 && RowTiles == 1) {
    // The exact power-of-two scale rebias cannot overflow in this range,
    // including the reserved E4M3 code interpreted as 480 by this decoder.
    if (m <= 2 * kQpn2RowsPerCta && global_scale > 0 &&
        global_scale <= 65504.0f / (16384.0f * 480.0f)) {
      const int sms =
          at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
      if constexpr (SplitK == 8) {
        if (k == 5120 && row_blocks == 1 && n / 32 >= sms) {
          nvfp4_qpn2_projection_sm70_kernel<5120, 32, 8, TurboMindLayout,
                                            BundledScales>
              <<<grid, 256, 0, stream>>>(codes, scales, input, output, n, k, m,
                                         global_scale);
          return;
        }
        if (k % 128 == 0) {
          auto kernel =
              k == 1536
                  ? nvfp4_qpn2_projection_sm70_kernel<
                        1536, 32, 8, TurboMindLayout, BundledScales>
                  : (k == 3072
                         ? nvfp4_qpn2_projection_sm70_kernel<
                               3072, 32, 8, TurboMindLayout, BundledScales>
                         : (k == 5120
                                ? nvfp4_qpn2_projection_sm70_kernel<
                                      5120, 32, 8, TurboMindLayout,
                                      BundledScales>
                                : (k == 6144
                                       ? nvfp4_qpn2_projection_sm70_kernel<
                                             6144, 32, 8, TurboMindLayout,
                                             BundledScales>
                                       : nvfp4_qpn2_projection_sm70_kernel<
                                             0, 32, 8, TurboMindLayout,
                                             BundledScales>)));
          kernel<<<grid, 256, 0, stream>>>(codes, scales, input, output, n, k,
                                           m, global_scale);
          return;
        }
      }
      if constexpr (SplitK == 16) {
        const dim3 narrow_grid = TurboMindLayout ? dim3(row_blocks, n / 16)
                                                 : dim3(n / 16, row_blocks);
        if (k == 5120) {
          const int ctas_32 = (n / 32) * row_blocks;
          if (n / 32 < sms || ((n == 3072 || n == 3584) && row_blocks == 1)) {
            nvfp4_qpn2_projection_sm70_kernel<5120, 16, 16, TurboMindLayout,
                                              BundledScales>
                <<<narrow_grid, 256, 0, stream>>>(codes, scales, input, output,
                                                  n, k, m, global_scale);
          } else if (row_blocks == 1 && ctas_32 > 2 * sms) {
            nvfp4_qpn2_projection_sm70_kernel<5120, 32, 8, TurboMindLayout,
                                              BundledScales>
                <<<grid, 256, 0, stream>>>(codes, scales, input, output, n, k,
                                           m, global_scale);
          } else {
            nvfp4_qpn2_projection_sm70_kernel<5120, 32, 16, TurboMindLayout,
                                              BundledScales>
                <<<grid, 512, 0, stream>>>(codes, scales, input, output, n, k,
                                           m, global_scale);
          }
          return;
        }
        if (k % 256 == 0 && (n % 64 != 0 || n / 32 >= 2 * sms)) {
          auto kernel =
              k == 4352
                  ? nvfp4_qpn2_projection_sm70_kernel<
                        4352, 32, 16, TurboMindLayout, BundledScales>
                  : (k == 8704
                         ? nvfp4_qpn2_projection_sm70_kernel<
                               8704, 32, 16, TurboMindLayout, BundledScales>
                         : (k == 17408
                                ? nvfp4_qpn2_projection_sm70_kernel<
                                      17408, 32, 16, TurboMindLayout,
                                      BundledScales>
                                : (k == 3072
                                       ? nvfp4_qpn2_projection_sm70_kernel<
                                             3072, 32, 16, TurboMindLayout,
                                             BundledScales>
                                       : (k == 6144
                                              ? nvfp4_qpn2_projection_sm70_kernel<
                                                    6144, 32, 16,
                                                    TurboMindLayout,
                                                    BundledScales>
                                              : nvfp4_qpn2_projection_sm70_kernel<
                                                    0, 32, 16, TurboMindLayout,
                                                    BundledScales>))));
          kernel<<<grid, 512, 0, stream>>>(codes, scales, input, output, n, k,
                                           m, global_scale);
          return;
        }
        if (k % 256 == 0 && (k < 4096 || n / 16 >= 4 * sms)) {
          nvfp4_qpn2_projection_sm70_kernel<0, 16, 16, TurboMindLayout,
                                            BundledScales>
              <<<narrow_grid, 256, 0, stream>>>(codes, scales, input, output, n,
                                                k, m, global_scale);
          return;
        }
      }
    }
  }
  if constexpr (TurboMindLayout && SplitK == 16 && NAcc == 2 && RowTiles == 1) {
    if (m <= kQpn2RowsPerCta && k == 4352 && n == 5120) {
      nvfp4_qpn2_sm70_kernel<16, 2, 1, true, false, BundledScales, 8>
          <<<grid, 512, 0, stream>>>(codes, scales, input, output, n, k, m,
                                     global_scale);
      return;
    }
  }
  if constexpr (TurboMindLayout) {
    // Cache the TP4 GDN/attention output weights (3.75 MiB). The larger
    // QKV and MLP projections retain streaming loads; caching regresses them.
    if (k == 1536 && n == 5120) {
      nvfp4_qpn2_sm70_kernel<SplitK, NAcc, RowTiles, true, true, BundledScales>
          <<<grid, (32 * SplitK), 0, stream>>>(codes, scales, input, output, n,
                                               k, m, global_scale);
      return;
    }
  }
  nvfp4_qpn2_sm70_kernel<SplitK, NAcc, RowTiles, TurboMindLayout, false,
                         BundledScales><<<grid, (32 * SplitK), 0, stream>>>(
      codes, scales, input, output, n, k, m, global_scale);
}

template <int SplitK, int NAcc, int RowTiles = 1, bool TurboMindLayout = false,
          bool BundledScales = false>
void launch_qpn2_gated(const uint8_t* codes, const uint8_t* scales,
                       const half* input, half* output, int hidden, int k,
                       int m, float global_scale, cudaStream_t stream) {
  constexpr int kRowsPerCta = kQpn2RowsPerCta * RowTiles;
  const int row_blocks = (m + kRowsPerCta - 1) / kRowsPerCta;
  const dim3 grid = TurboMindLayout ? dim3(row_blocks, hidden / 32)
                                    : dim3(hidden / 32, row_blocks);
  if constexpr (SplitK == 8 && (NAcc == 1 || NAcc == 2) && RowTiles == 1 &&
                !BundledScales) {
    if (m <= kQpn2RowsPerCta && k % 128 == 0) {
      // 480 bounds the decoder even for the reserved E4M3 code. Larger
      // global scales retain the general path to avoid intermediate overflow.
      if (global_scale > 0 && global_scale <= 65504.0f / (16384.0f * 480.0f)) {
        const int sms =
            at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
        if (hidden / 32 < sms) {
          const dim3 grid16 = TurboMindLayout ? dim3(row_blocks, hidden / 16)
                                              : dim3(hidden / 16, row_blocks);
          auto kernel =
              k == 5120 ? nvfp4_qpn2_gated_projection_sm70_kernel<
                              5120, NAcc, TurboMindLayout, BundledScales, 16>
                        : nvfp4_qpn2_gated_projection_sm70_kernel<
                              0, NAcc, TurboMindLayout, BundledScales, 16>;
          kernel<<<grid16, 256, 0, stream>>>(codes, scales, input, output,
                                             hidden, k, m, global_scale);
          return;
        }
        auto kernel = k == 5120
                          ? nvfp4_qpn2_gated_projection_sm70_kernel<
                                5120, NAcc, TurboMindLayout, BundledScales, 32>
                          : nvfp4_qpn2_gated_projection_sm70_kernel<
                                0, NAcc, TurboMindLayout, BundledScales, 32>;
        kernel<<<grid, 512, 0, stream>>>(codes, scales, input, output, hidden,
                                         k, m, global_scale);
        return;
      }
      if constexpr (TurboMindLayout && NAcc == 2) {
        if (k == 5120) {
          nvfp4_qpn2_gated_sm70_kernel<8, 2, 1, true, BundledScales, 8>
              <<<grid, 512, 0, stream>>>(codes, scales, input, output, hidden,
                                         k, m, global_scale);
          return;
        }
      }
    }
  }
  nvfp4_qpn2_gated_sm70_kernel<SplitK, NAcc, RowTiles, TurboMindLayout,
                               BundledScales>
      <<<grid, (64 * SplitK), 0, stream>>>(codes, scales, input, output, hidden,
                                           k, m, global_scale);
}

bool qpn2_m16_native_enabled(int m) {
  const bool enabled =
      m > kQpn2RowsPerCta && m <= 16 &&
      vllm::sm70::policy_exact_one(
          vllm::sm70::PolicyField::nvfp4_qpn2_m16_native, true);
  if (enabled) {
    static std::once_flag m16_log_once;
    std::call_once(m16_log_once, []() {
      std::fprintf(stderr,
                   "INFO SM70 NVFP4 QPN2 native M=9..16 two-row-tile "
                   "candidate enabled.\n");
    });
  }
  return enabled;
}

bool qpn2_bundled_views(const torch::Tensor& codes,
                        const torch::Tensor& scales) {
  return codes.dim() == 3 && scales.dim() == 3 && codes.size(2) == 256 &&
         scales.size(2) == 32 && codes.size(0) == scales.size(0) &&
         codes.size(1) == scales.size(1) && codes.stride(2) == 1 &&
         scales.stride(2) == 1 && codes.stride(1) == 288 &&
         scales.stride(1) == 288 && codes.stride(0) == codes.size(1) * 288 &&
         scales.stride(0) == scales.size(1) * 288 &&
         scales.data_ptr<uint8_t>() == codes.data_ptr<uint8_t>() + 256;
}

void check_qpn2_tensors(const torch::Tensor& out, const torch::Tensor& input,
                        const torch::Tensor& codes, const torch::Tensor& scales,
                        bool gated_silu) {
  TORCH_CHECK(
      out.is_cuda() && input.is_cuda() && codes.is_cuda() && scales.is_cuda(),
      "NVFP4 QPN2 tensors must be CUDA tensors");
  TORCH_CHECK(out.scalar_type() == torch::kFloat16 &&
                  input.scalar_type() == torch::kFloat16 &&
                  codes.scalar_type() == torch::kUInt8 &&
                  scales.scalar_type() == torch::kUInt8,
              "NVFP4 QPN2 dtype mismatch");
  TORCH_CHECK(out.is_contiguous() && input.is_contiguous() &&
                  ((codes.is_contiguous() && scales.is_contiguous()) ||
                   qpn2_bundled_views(codes, scales)),
              "NVFP4 QPN2 weights must be contiguous or bundled views");
  TORCH_CHECK(out.dim() == 2 && input.dim() == 2,
              "NVFP4 QPN2 input and output must be matrices");
  TORCH_CHECK(out.get_device() == input.get_device() &&
                  out.get_device() == codes.get_device() &&
                  out.get_device() == scales.get_device(),
              "NVFP4 QPN2 tensors must share one device");
  const int64_t m = input.size(0);
  const int64_t k = input.size(1);
  const int64_t n = gated_silu ? out.size(1) * 2 : out.size(1);
  TORCH_CHECK(m >= 1 && m <= kQpn2MaxRows && out.size(0) == m,
              "NVFP4 QPN2 requires M in [1, ", kQpn2MaxRows, "]");
  TORCH_CHECK(k > 0 && k % 64 == 0 && n > 0 && n % 32 == 0,
              "NVFP4 QPN2 shape alignment mismatch");
  TORCH_CHECK(codes.numel() == n * k / 2 && scales.numel() == n * k / 16,
              "NVFP4 QPN2 packed tensor size mismatch");
  if (qpn2_bundled_views(codes, scales)) {
    TORCH_CHECK(codes.size(0) == n / 32 && codes.size(1) == k / 16,
                "NVFP4 QPN2 bundled tile/group dimensions disagree with N/K");
  }
}

}  // namespace

int64_t nvfp4_qpn2_max_rows_sm70() { return kQpn2MaxRows; }

std::vector<torch::Tensor> nvfp4_qpn2_prepare_sm70(torch::Tensor weight_packed,
                                                   torch::Tensor weight_scale) {
  TORCH_CHECK(weight_packed.is_cuda() && weight_scale.is_cuda(),
              "nvfp4_qpn2_prepare_sm70 expects CUDA tensors");
  TORCH_CHECK(weight_packed.scalar_type() == torch::kUInt8 &&
                  weight_scale.scalar_type() == at::ScalarType::Float8_e4m3fn,
              "nvfp4_qpn2_prepare_sm70 expects uint8 weights and E4M3 scales");
  TORCH_CHECK(weight_packed.dim() == 2 && weight_scale.dim() == 2 &&
                  weight_packed.is_contiguous() && weight_scale.is_contiguous(),
              "nvfp4_qpn2_prepare_sm70 expects contiguous matrices");
  TORCH_CHECK(weight_packed.get_device() == weight_scale.get_device(),
              "nvfp4_qpn2_prepare_sm70 tensors must share one device");

  const int64_t n = weight_packed.size(0);
  const int64_t k = weight_packed.size(1) * 2;
  TORCH_CHECK(n > 0 && n % 32 == 0 && k > 0 && k % 64 == 0,
              "nvfp4_qpn2_prepare_sm70 shape alignment mismatch");
  TORCH_CHECK(weight_scale.size(0) == n && weight_scale.size(1) == k / 16,
              "nvfp4_qpn2_prepare_sm70 scale shape mismatch");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(weight_packed));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  auto codes = torch::empty_like(weight_packed);
  auto scales = torch::empty({n, k / 16}, torch::TensorOptions()
                                              .device(weight_packed.device())
                                              .dtype(torch::kUInt8));

  const int code_blocks =
      static_cast<int>((codes.numel() + kPrepareThreads - 1) / kPrepareThreads);
  nvfp4_qpn2_prepack_codes_kernel<<<code_blocks, kPrepareThreads, 0, stream>>>(
      codes.data_ptr<uint8_t>(), weight_packed.data_ptr<uint8_t>(),
      static_cast<int>(n), static_cast<int>(k));
  const int scale_blocks = static_cast<int>(
      (scales.numel() + kPrepareThreads - 1) / kPrepareThreads);
  nvfp4_qpn2_prepack_scales_kernel<<<scale_blocks, kPrepareThreads, 0,
                                     stream>>>(
      scales.data_ptr<uint8_t>(),
      reinterpret_cast<const uint8_t*>(weight_scale.data_ptr()),
      static_cast<int>(n), static_cast<int>(k), static_cast<int>(n));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {codes, scales};
}

std::vector<torch::Tensor> nvfp4_qpn2_bundle_sm70(torch::Tensor codes,
                                                  torch::Tensor scales) {
  TORCH_CHECK(codes.is_cuda() && scales.is_cuda() &&
                  codes.device() == scales.device() && codes.is_contiguous() &&
                  scales.is_contiguous() && codes.dim() == 2 &&
                  scales.dim() == 2 && codes.scalar_type() == torch::kUInt8 &&
                  scales.scalar_type() == torch::kUInt8,
              "QPN2 bundling requires contiguous CUDA uint8 matrices");
  const int64_t n = codes.size(0), k = codes.size(1) * 2;
  TORCH_CHECK(n > 0 && n % 32 == 0 && k > 0 && k % 64 == 0 &&
                  scales.size(0) == n && scales.size(1) == k / 16,
              "QPN2 bundle shape mismatch");
  const at::cuda::OptionalCUDAGuard device_guard(device_of(codes));
  auto packed = torch::cat(
      {codes.view({n / 32, k / 16, 256}), scales.view({n / 32, k / 16, 32})},
      2);
  return {packed.narrow(2, 0, 256), packed.narrow(2, 256, 32)};
}

torch::Tensor nvfp4_qpn2_prepare_scales_sm70(torch::Tensor weight_scale) {
  TORCH_CHECK(weight_scale.is_cuda() && weight_scale.dim() == 2 &&
                  weight_scale.is_contiguous() &&
                  weight_scale.scalar_type() == at::ScalarType::Float8_e4m3fn,
              "QPN2 scale preparation expects a contiguous CUDA E4M3 matrix");
  const int64_t logical_n = weight_scale.size(0);
  const int64_t n = (logical_n + 31) / 32 * 32;
  const int64_t k = weight_scale.size(1) * 16;
  TORCH_CHECK(logical_n > 0 && k > 0 && k % 64 == 0,
              "QPN2 scale preparation shape alignment mismatch");
  const at::cuda::OptionalCUDAGuard device_guard(device_of(weight_scale));
  auto scales =
      torch::empty({n, k / 16}, weight_scale.options().dtype(torch::kUInt8));
  const int blocks = (scales.numel() + kPrepareThreads - 1) / kPrepareThreads;
  nvfp4_qpn2_prepack_scales_kernel<<<blocks, kPrepareThreads, 0,
                                     at::cuda::getCurrentCUDAStream()>>>(
      scales.data_ptr<uint8_t>(),
      reinterpret_cast<const uint8_t*>(weight_scale.data_ptr()),
      static_cast<int>(n), static_cast<int>(k), static_cast<int>(logical_n));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return scales;
}

template <bool TurboMindLayout, bool BundledScales = false>
void nvfp4_qpn2_gemm_sm70_impl(torch::Tensor out, torch::Tensor input,
                               torch::Tensor codes, torch::Tensor scales,
                               double global_scale, int64_t split_k,
                               int64_t accumulator_chains) {
  check_qpn2_tensors(out, input, codes, scales, false);
  TORCH_CHECK(BundledScales == qpn2_bundled_views(codes, scales),
              "NVFP4 QPN2 weight layout disagrees with the selected kernel");
  TORCH_CHECK(split_k == 8 || split_k == 16 || split_k == 32,
              "NVFP4 QPN2 split_k must be 8, 16, or 32");
  TORCH_CHECK((input.size(1) / 16) % split_k == 0,
              "NVFP4 QPN2 K/16 must be divisible by split_k");
  TORCH_CHECK(accumulator_chains == 1 || accumulator_chains == 2,
              "NVFP4 QPN2 accumulator_chains must be 1 or 2");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const auto* code_ptr = codes.data_ptr<uint8_t>();
  const auto* scale_ptr = scales.data_ptr<uint8_t>();
  const auto* input_ptr =
      reinterpret_cast<const half*>(input.data_ptr<at::Half>());
  auto* output_ptr = reinterpret_cast<half*>(out.data_ptr<at::Half>());
  const int n = static_cast<int>(out.size(1));
  const int k = static_cast<int>(input.size(1));
  const int m = static_cast<int>(input.size(0));

  // Preserve the single-request route; M9-M16 shares A across two
  // projections without creating another persistent weight layout, and
  // M17-M64 reuses each decoded weight across cooperative single-phase tiles.
  {
    if (((m > 16 && m <= 64) || (m > 8 && m <= 16 && n % 64 != 0)) &&
        k >= 512 && (k / 16) % 8 == 0 && n >= 1024 && n % 32 == 0 &&
        (split_k == 8 || split_k == 16) && accumulator_chains == 2) {
      torch::Tensor packed_input;
      auto* packed_ptr =
          vllm::sm70::k16_packed_input(input, packed_input, stream);
      const auto gscale = static_cast<float>(global_scale);
      if (m <= 16) {
        launch_qpn2_coop_batch<2, TurboMindLayout, BundledScales>(
            code_ptr, scale_ptr, packed_ptr, output_ptr, n, k, m, gscale,
            stream);
      } else if (m <= 24) {
        launch_qpn2_coop_batch<3, TurboMindLayout, BundledScales>(
            code_ptr, scale_ptr, packed_ptr, output_ptr, n, k, m, gscale,
            stream);
      } else if (m <= 32) {
        launch_qpn2_coop_batch<4, TurboMindLayout, BundledScales>(
            code_ptr, scale_ptr, packed_ptr, output_ptr, n, k, m, gscale,
            stream);
      } else if (m <= 40) {
        launch_qpn2_coop_batch<5, TurboMindLayout, BundledScales>(
            code_ptr, scale_ptr, packed_ptr, output_ptr, n, k, m, gscale,
            stream);
      } else if (m <= 48) {
        launch_qpn2_coop_batch<3, TurboMindLayout, BundledScales>(
            code_ptr, scale_ptr, packed_ptr, output_ptr, n, k, m, gscale,
            stream);
      } else {
        launch_qpn2_coop_batch<4, TurboMindLayout, BundledScales>(
            code_ptr, scale_ptr, packed_ptr, output_ptr, n, k, m, gscale,
            stream);
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
    vllm::sm70::k16_clear();
    if (m > 8 && m <= 16 && k >= 512 && n >= 1024 && n % 64 == 0 &&
        (split_k == 8 || split_k == 16) && accumulator_chains == 2) {
      if (split_k == 8) {
        vllm::sm70::launch_qpn_pair_m16<
            Nvfp4PairReader<TurboMindLayout, BundledScales>, 8, false>(
            out, input, codes, scales, static_cast<float>(global_scale),
            stream);
      } else {
        vllm::sm70::launch_qpn_pair_m16<
            Nvfp4PairReader<TurboMindLayout, BundledScales>, 16, false>(
            out, input, codes, scales, static_cast<float>(global_scale),
            stream);
      }
      return;
    }
  }

#define VLLM_LAUNCH_QPN2(ROWS, SPLIT, NACC)                       \
  launch_qpn2<SPLIT, NACC, ROWS, TurboMindLayout, BundledScales>( \
      code_ptr, scale_ptr, input_ptr, output_ptr, n, k, m,        \
      static_cast<float>(global_scale), stream)
  // Separate 8-row CTAs pair better with the shared layout's tile ordering.
  const bool native_two_tile = !TurboMindLayout && qpn2_m16_native_enabled(m);
  if (native_two_tile && split_k == 8 && accumulator_chains == 1) {
    VLLM_LAUNCH_QPN2(2, 8, 1);
  } else if (native_two_tile && split_k == 8) {
    VLLM_LAUNCH_QPN2(2, 8, 2);
  } else if (native_two_tile && split_k == 16 && accumulator_chains == 1) {
    VLLM_LAUNCH_QPN2(2, 16, 1);
  } else if (native_two_tile && split_k == 16) {
    VLLM_LAUNCH_QPN2(2, 16, 2);
  } else if (split_k == 8 && accumulator_chains == 1) {
    VLLM_LAUNCH_QPN2(1, 8, 1);
  } else if (split_k == 8) {
    VLLM_LAUNCH_QPN2(1, 8, 2);
  } else if (split_k == 16 && accumulator_chains == 1) {
    VLLM_LAUNCH_QPN2(1, 16, 1);
  } else if (split_k == 16) {
    VLLM_LAUNCH_QPN2(1, 16, 2);
  } else if (accumulator_chains == 1) {
    VLLM_LAUNCH_QPN2(1, 32, 1);
  } else {
    VLLM_LAUNCH_QPN2(1, 32, 2);
  }
#undef VLLM_LAUNCH_QPN2
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool TurboMindLayout, bool BundledScales = false>
void nvfp4_qpn2_gated_sm70_impl(torch::Tensor out, torch::Tensor input,
                                torch::Tensor codes, torch::Tensor scales,
                                double global_scale, int64_t split_k,
                                int64_t accumulator_chains) {
  check_qpn2_tensors(out, input, codes, scales, true);
  TORCH_CHECK(BundledScales == qpn2_bundled_views(codes, scales),
              "NVFP4 QPN2 weight layout disagrees with the selected kernel");
  TORCH_CHECK(split_k == 8 || split_k == 16,
              "NVFP4 QPN2 gated split_k must be 8 or 16");
  TORCH_CHECK((input.size(1) / 16) % split_k == 0,
              "NVFP4 QPN2 gated K/16 must be divisible by split_k");
  TORCH_CHECK(accumulator_chains == 1 || accumulator_chains == 2,
              "NVFP4 QPN2 gated accumulator_chains must be 1 or 2");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const auto* code_ptr = codes.data_ptr<uint8_t>();
  const auto* scale_ptr = scales.data_ptr<uint8_t>();
  const auto* input_ptr =
      reinterpret_cast<const half*>(input.data_ptr<at::Half>());
  auto* output_ptr = reinterpret_cast<half*>(out.data_ptr<at::Half>());
  const int hidden = static_cast<int>(out.size(1));
  const int k = static_cast<int>(input.size(1));
  const int m = static_cast<int>(input.size(0));

  // Unbundled M<=8 uses the 32-warp/SM launch_qpn2_gated projection kernel
  // (677 GB/s cold-L2 on V100); bundled scales use the paired M<=8 kernel.
  if constexpr (BundledScales) {
    if (m <= 8 && k % 128 == 0 && hidden >= 1024 && hidden % 32 == 0 &&
        split_k == 8) {
      vllm::sm70::k16_clear();
      const auto gscale = static_cast<float>(global_scale);
      const bool rebias =
          gscale > 0.0f && gscale <= 65504.0f / (16384.0f * 480.0f);
      const int sms =
          at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
      if (hidden / 32 < sms) {
        if (accumulator_chains == 1) {
          auto kernel =
              rebias ? nvfp4_qpn2_m8_paired_gated_sm70_kernel<
                           TurboMindLayout, BundledScales, false, 1, 16, true>
                     : nvfp4_qpn2_m8_paired_gated_sm70_kernel<
                           TurboMindLayout, BundledScales, false, 1, 16, false>;
          kernel<<<hidden / 16, 128, 0, stream>>>(
              code_ptr, scale_ptr, input_ptr, output_ptr, hidden, k, m, gscale);
        } else {
          auto kernel =
              rebias ? nvfp4_qpn2_m8_paired_gated_sm70_kernel<
                           TurboMindLayout, BundledScales, false, 2, 16, true>
                     : nvfp4_qpn2_m8_paired_gated_sm70_kernel<
                           TurboMindLayout, BundledScales, false, 2, 16, false>;
          kernel<<<hidden / 16, 128, 0, stream>>>(
              code_ptr, scale_ptr, input_ptr, output_ptr, hidden, k, m, gscale);
        }
      } else if (accumulator_chains == 1) {
        auto kernel =
            rebias ? nvfp4_qpn2_m8_paired_gated_sm70_kernel<
                         TurboMindLayout, BundledScales, false, 1, 32, true>
                   : nvfp4_qpn2_m8_paired_gated_sm70_kernel<
                         TurboMindLayout, BundledScales, false, 1, 32, false>;
        kernel<<<hidden / 32, 256, 0, stream>>>(
            code_ptr, scale_ptr, input_ptr, output_ptr, hidden, k, m, gscale);
      } else {
        auto kernel =
            rebias ? nvfp4_qpn2_m8_paired_gated_sm70_kernel<
                         TurboMindLayout, BundledScales, false, 2, 32, true>
                   : nvfp4_qpn2_m8_paired_gated_sm70_kernel<
                         TurboMindLayout, BundledScales, false, 2, 32, false>;
        kernel<<<hidden / 32, 256, 0, stream>>>(
            code_ptr, scale_ptr, input_ptr, output_ptr, hidden, k, m, gscale);
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
  }

  // Preserve the single-request route; M9-M16 shares A across two
  // projections without creating another persistent weight layout, and
  // M17-M64 reuses each decoded weight across paired single-phase tiles.
  {
    if (m > 8 && m <= 16 && k >= 512 && hidden >= 1024 && hidden % 32 == 0 &&
        split_k == 8 && accumulator_chains == 2) {
      vllm::sm70::k16_clear();
      vllm::sm70::launch_qpn_pair_m16<
          Nvfp4PairReader<TurboMindLayout, BundledScales>, 8, true>(
          out, input, codes, scales, static_cast<float>(global_scale), stream);
      return;
    }
    if (m > 16 && m <= 64 && k >= 512 && (k / 16) % 8 == 0 && hidden >= 1024 &&
        hidden % 32 == 0 && split_k == 8 && accumulator_chains == 2) {
      torch::Tensor packed_input, twin;
      auto* packed_ptr =
          vllm::sm70::k16_packed_input(input, packed_input, stream);
      half* k16_output = vllm::sm70::k16_twin_for(out, twin);
      const auto gscale = static_cast<float>(global_scale);
      if (m <= 24) {
        launch_qpn2_paired_gated_batch<3, TurboMindLayout, BundledScales>(
            code_ptr, scale_ptr, packed_ptr, output_ptr, k16_output, hidden, k,
            m, gscale, stream);
      } else if (m <= 32) {
        launch_qpn2_paired_gated_batch<4, TurboMindLayout, BundledScales>(
            code_ptr, scale_ptr, packed_ptr, output_ptr, k16_output, hidden, k,
            m, gscale, stream);
      } else if (m <= 40) {
        launch_qpn2_paired_gated_batch<5, TurboMindLayout, BundledScales>(
            code_ptr, scale_ptr, packed_ptr, output_ptr, k16_output, hidden, k,
            m, gscale, stream);
      } else if (m <= 48) {
        launch_qpn2_paired_gated_batch<3, TurboMindLayout, BundledScales>(
            code_ptr, scale_ptr, packed_ptr, output_ptr, k16_output, hidden, k,
            m, gscale, stream);
      } else {
        launch_qpn2_paired_gated_batch<4, TurboMindLayout, BundledScales>(
            code_ptr, scale_ptr, packed_ptr, output_ptr, k16_output, hidden, k,
            m, gscale, stream);
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      if (k16_output != nullptr) {
        vllm::sm70::k16_publish(out, twin, stream);
      } else {
        vllm::sm70::k16_clear();
      }
      return;
    }
    vllm::sm70::k16_clear();
  }

#define VLLM_LAUNCH_QPN2_GATED(ROWS, SPLIT, NACC)                       \
  launch_qpn2_gated<SPLIT, NACC, ROWS, TurboMindLayout, BundledScales>( \
      code_ptr, scale_ptr, input_ptr, output_ptr, hidden, k, m,         \
      static_cast<float>(global_scale), stream)
  const bool native_two_tile = !TurboMindLayout && qpn2_m16_native_enabled(m);
  if (native_two_tile && split_k == 8 && accumulator_chains == 1) {
    VLLM_LAUNCH_QPN2_GATED(2, 8, 1);
  } else if (native_two_tile && split_k == 8) {
    VLLM_LAUNCH_QPN2_GATED(2, 8, 2);
  } else if (split_k == 8 && accumulator_chains == 1) {
    VLLM_LAUNCH_QPN2_GATED(1, 8, 1);
  } else if (split_k == 8) {
    VLLM_LAUNCH_QPN2_GATED(1, 8, 2);
  } else if (accumulator_chains == 1) {
    VLLM_LAUNCH_QPN2_GATED(1, 16, 1);
  } else {
    VLLM_LAUNCH_QPN2_GATED(1, 16, 2);
  }
#undef VLLM_LAUNCH_QPN2_GATED
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::unordered_set<const void*>& direct_push_weight_ptrs() {
  static std::unordered_set<const void*> ptrs;
  return ptrs;
}

void nvfp4_qpn2_register_direct_push_weight(torch::Tensor codes) {
  direct_push_weight_ptrs().insert(codes.data_ptr());
}

bool try_nvfp4_qpn2_gemm_direct_push_sm70_out(
    torch::Tensor out, torch::Tensor input, torch::Tensor codes,
    torch::Tensor scales, double global_scale, int64_t split_k,
    int64_t accumulator_chains);

void nvfp4_qpn2_gemm_sm70_out(torch::Tensor out, torch::Tensor input,
                              torch::Tensor codes, torch::Tensor scales,
                              double global_scale, int64_t split_k,
                              int64_t accumulator_chains) {
  const auto m = input.size(0);
  const auto k = input.size(1);
  if (((m >= 1 && m <= 8) || (m >= 33 && m <= 40)) && out.size(1) == 5120 &&
      (k == 4352 || k == 1536 || k == 8704 || k == 3072) &&
      !direct_push_weight_ptrs().empty() &&
      direct_push_weight_ptrs().count(codes.data_ptr()) &&
      try_nvfp4_qpn2_gemm_direct_push_sm70_out(out, input, codes, scales,
                                               global_scale, split_k,
                                               accumulator_chains)) {
    return;
  }
  if (qpn2_bundled_views(codes, scales)) {
    nvfp4_qpn2_gemm_sm70_impl<false, true>(
        out, input, codes, scales, global_scale, split_k, accumulator_chains);
  } else {
    nvfp4_qpn2_gemm_sm70_impl<false>(out, input, codes, scales, global_scale,
                                     split_k, accumulator_chains);
  }
}

void nvfp4_qpn2_gated_sm70_out(torch::Tensor out, torch::Tensor input,
                               torch::Tensor codes, torch::Tensor scales,
                               double global_scale, int64_t split_k,
                               int64_t accumulator_chains) {
  if (qpn2_bundled_views(codes, scales)) {
    nvfp4_qpn2_gated_sm70_impl<false, true>(
        out, input, codes, scales, global_scale, split_k, accumulator_chains);
  } else {
    nvfp4_qpn2_gated_sm70_impl<false>(out, input, codes, scales, global_scale,
                                      split_k, accumulator_chains);
  }
}

#ifndef VLLM_NVFP4_QPN2_STANDALONE
void nvfp4_qpn2_restore_tm_scales_sm70_out(torch::Tensor out,
                                           torch::Tensor scales,
                                           double global_scale) {
  TORCH_CHECK(out.is_cuda() && scales.is_cuda() &&
                  out.device() == scales.device() && out.is_contiguous() &&
                  scales.is_contiguous(),
              "QPN2 scale restore requires contiguous tensors on one GPU");
  TORCH_CHECK(
      out.dim() == 2 && out.scalar_type() == torch::kFloat16 &&
          scales.scalar_type() == torch::kUInt8 &&
          out.numel() == scales.numel() && out.size(1) % 32 == 0,
      "QPN2 scale restore expects FP16 [K/16,N] and packed uint8 scales");
  const at::cuda::OptionalCUDAGuard guard(device_of(out));
  const auto stream = at::cuda::getCurrentCUDAStream();
  nvfp4_qpn2_restore_tm_scales_kernel<<<(out.numel() + 255) / 256, 256, 0,
                                        stream>>>(
      reinterpret_cast<half*>(out.data_ptr()), scales.data_ptr<uint8_t>(),
      static_cast<float>(global_scale), out.size(1), out.size(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void nvfp4_qpn2_compact_tm_gemm_sm70_out(torch::Tensor out, torch::Tensor input,
                                         torch::Tensor weight,
                                         torch::Tensor scales,
                                         double global_scale, int64_t k_ld,
                                         int64_t q_ld, bool gated_silu) {
  // Bounded single high-water-mark scratch buffer per device (replaces
  // unbounded (device, stream, numel) map that retained stale buffers across
  // streams).
  const at::cuda::OptionalCUDAGuard guard(device_of(input));
  static std::mutex mutex;
  static std::unordered_map<int, torch::Tensor> scratch;
  std::lock_guard<std::mutex> lock(mutex);
  const int64_t rows = input.size(1) / 16;
  const int64_t cols = weight.size(1) * 8;
  const int64_t need = rows * cols;
  auto& storage = scratch[input.get_device()];
  if (!storage.defined() || storage.numel() < need) {
    storage = torch::empty({need}, input.options().dtype(torch::kFloat16));
  }
  auto expanded = storage.narrow(0, 0, need).view({rows, cols});
  nvfp4_qpn2_restore_tm_scales_sm70_out(expanded, scales, global_scale);
  nvfp4_gemm_sm70_out(out, input, weight, expanded, 16, k_ld, q_ld, gated_silu);
}

template <bool TurboMindLayout>
void nvfp4_qpn2_dispatch_sm70_impl(torch::Tensor out, torch::Tensor input,
                                   torch::Tensor codes, torch::Tensor scales,
                                   double global_scale, int64_t split_k,
                                   int64_t accumulator_chains,
                                   torch::Tensor tm_weight,
                                   torch::Tensor tm_scales,
                                   int64_t tm_group_size, int64_t tm_k_ld,
                                   int64_t tm_q_ld, bool gated_silu) {
  if (input.size(0) <= kQpn2DispatchMaxRows) {
    if (gated_silu) {
      nvfp4_qpn2_gated_sm70_impl<TurboMindLayout>(
          out, input, codes, scales, global_scale, split_k, accumulator_chains);
    } else {
      nvfp4_qpn2_gemm_sm70_impl<TurboMindLayout>(
          out, input, codes, scales, global_scale, split_k, accumulator_chains);
    }
    return;
  }

  if constexpr (TurboMindLayout) {
    if (tm_scales.scalar_type() == torch::kUInt8) {
      if (!gated_silu) {
        nvfp4_qpn2_compact_tm_gemm_sm70_out(out, input, tm_weight, tm_scales,
                                            global_scale, tm_k_ld, tm_q_ld,
                                            false);
      } else {
        auto gate_up =
            torch::empty({input.size(0), out.size(1) * 2}, input.options());
        nvfp4_qpn2_compact_tm_gemm_sm70_out(gate_up, input, tm_weight,
                                            tm_scales, global_scale, tm_k_ld,
                                            tm_q_ld, false);
        silu_and_mul(out, gate_up);
      }
      return;
    }
  }
  if (!gated_silu) {
    nvfp4_gemm_sm70_out(out, input, tm_weight, tm_scales, tm_group_size,
                        tm_k_ld, tm_q_ld, false);
    return;
  }
  auto gate_up =
      torch::empty({input.size(0), out.size(1) * 2}, input.options());
  nvfp4_gemm_sm70_out(gate_up, input, tm_weight, tm_scales, tm_group_size,
                      tm_k_ld, tm_q_ld, false);
  silu_and_mul(out, gate_up);
}

void nvfp4_qpn2_dispatch_sm70_out(torch::Tensor out, torch::Tensor input,
                                  torch::Tensor codes, torch::Tensor scales,
                                  double global_scale, int64_t split_k,
                                  int64_t accumulator_chains,
                                  torch::Tensor tm_weight,
                                  torch::Tensor tm_scales,
                                  int64_t tm_group_size, int64_t tm_k_ld,
                                  int64_t tm_q_ld, bool gated_silu) {
  nvfp4_qpn2_dispatch_sm70_impl<false>(
      out, input, codes, scales, global_scale, split_k, accumulator_chains,
      tm_weight, tm_scales, tm_group_size, tm_k_ld, tm_q_ld, gated_silu);
}

// Internal entry for the shared-layout dispatcher, also used with prefill off.
void nvfp4_qpn2_shared_decode_sm70_out(
    torch::Tensor out, torch::Tensor input, torch::Tensor codes,
    torch::Tensor scales, double global_scale, int64_t split_k,
    int64_t accumulator_chains, torch::Tensor tm_weight,
    torch::Tensor tm_scales, int64_t tm_group_size, int64_t tm_k_ld,
    int64_t tm_q_ld, bool gated_silu) {
  nvfp4_qpn2_dispatch_sm70_impl<true>(
      out, input, codes, scales, global_scale, split_k, accumulator_chains,
      tm_weight, tm_scales, tm_group_size, tm_k_ld, tm_q_ld, gated_silu);
}
#endif

bool try_nvfp4_qpn2_gemm_direct_push_sm70_out(
    torch::Tensor out, torch::Tensor input, torch::Tensor codes,
    torch::Tensor scales, double global_scale, int64_t split_k,
    int64_t accumulator_chains) {
  auto& mb = vllm::sm70::tp4_published_mailbox();
  const int m = static_cast<int>(input.size(0));
  const int k = static_cast<int>(input.size(1));
  const int n = static_cast<int>(out.size(1));
  const float gscale = static_cast<float>(global_scale);
  const bool rebias = gscale > 0.0f && gscale <= 65504.0f / (16384.0f * 480.0f);
  const bool tp4_ok =
      mb.world_size == 4 && mb.rank >= 0 && mb.rank < 4 &&
      ((k == 4352 && split_k == 16) || (k == 1536 && split_k == 8));
  const bool tp2_ok =
      mb.world_size == 2 && mb.rank >= 0 && mb.rank < 2 &&
      ((k == 8704 && split_k == 16) || (k == 3072 && split_k == 16));
  const bool m_small = (m >= 1 && m <= 8);
  const bool m_batch5 = (m >= 33 && m <= 40);
  if (mb.ready && mb.allow_direct_push && (tp4_ok || tp2_ok) &&
      (m_small || m_batch5) && n == 5120 && accumulator_chains == 2 && rebias &&
      !qpn2_bundled_views(codes, scales)) {
    const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    AT_CUDA_CHECK(cudaStreamIsCapturing(stream, &cap_status));
    // DirectPush pairs producer -> fused AR+Norm inside the same captured
    // graph. In eager or across piecewise attention graph-breaks, skip push so
    // non-captured or unfused callers never leave a dangling mailbox.
    if (cap_status != cudaStreamCaptureStatusActive) {
      mb.pushed_active = false;
      return false;
    }
    TORCH_CHECK(!mb.pushed_active,
                "Dangling SM70 TP direct-push mailbox before next producer "
                "(k=",
                k, ", m=", m, ")");
    check_qpn2_tensors(out, input, codes, scales, false);
    vllm::sm70::Sm70Tp4MailboxPtrs ptrs{};
    for (int i = 0; i < 4; ++i) ptrs.ptrs[i] = mb.ptrs[i];
    const auto* code_ptr = codes.data_ptr<uint8_t>();
    const auto* scale_ptr = scales.data_ptr<uint8_t>();
    auto* output_ptr = reinterpret_cast<half*>(out.data_ptr<at::Half>());
    if (m_small) {
      vllm::sm70::k16_clear();
      const auto* input_ptr =
          reinterpret_cast<const half*>(input.data_ptr<at::Half>());
      const dim3 grid(n / 32, 1);
      auto launch_tp4 = [&]<int KVal, int SplitVal>() {
        const int threads = 32 * SplitVal;
        switch (mb.rank) {
          case 0:
            nvfp4_qpn2_projection_direct_push_sm70_kernel<KVal, SplitVal, 4, 0>
                <<<grid, threads, 0, stream>>>(code_ptr, scale_ptr, input_ptr,
                                               output_ptr, n, k, m, gscale,
                                               ptrs);
            break;
          case 1:
            nvfp4_qpn2_projection_direct_push_sm70_kernel<KVal, SplitVal, 4, 1>
                <<<grid, threads, 0, stream>>>(code_ptr, scale_ptr, input_ptr,
                                               output_ptr, n, k, m, gscale,
                                               ptrs);
            break;
          case 2:
            nvfp4_qpn2_projection_direct_push_sm70_kernel<KVal, SplitVal, 4, 2>
                <<<grid, threads, 0, stream>>>(code_ptr, scale_ptr, input_ptr,
                                               output_ptr, n, k, m, gscale,
                                               ptrs);
            break;
          case 3:
            nvfp4_qpn2_projection_direct_push_sm70_kernel<KVal, SplitVal, 4, 3>
                <<<grid, threads, 0, stream>>>(code_ptr, scale_ptr, input_ptr,
                                               output_ptr, n, k, m, gscale,
                                               ptrs);
            break;
        }
      };
      auto launch_tp2 = [&]<int KVal, int SplitVal>() {
        const int threads = 32 * SplitVal;
        if (mb.rank == 0) {
          nvfp4_qpn2_projection_direct_push_sm70_kernel<KVal, SplitVal, 2, 0>
              <<<grid, threads, 0, stream>>>(code_ptr, scale_ptr, input_ptr,
                                             output_ptr, n, k, m, gscale, ptrs);
        } else {
          nvfp4_qpn2_projection_direct_push_sm70_kernel<KVal, SplitVal, 2, 1>
              <<<grid, threads, 0, stream>>>(code_ptr, scale_ptr, input_ptr,
                                             output_ptr, n, k, m, gscale, ptrs);
        }
      };
      if (mb.world_size == 4) {
        if (k == 4352) {
          launch_tp4.template operator()<4352, 16>();
        } else {
          launch_tp4.template operator()<1536, 8>();
        }
      } else {
        if (k == 8704) {
          launch_tp2.template operator()<8704, 16>();
        } else {
          launch_tp2.template operator()<3072, 16>();
        }
      }
    } else {
      // M=33..40 (C8) cooperative batch DirectPush (RowTiles=5, Split=8, 256t).
      torch::Tensor packed_input;
      auto* packed_ptr =
          vllm::sm70::k16_packed_input(input, packed_input, stream);
      const dim3 grid(1, n / 32);
      if (mb.world_size == 4) {
        switch (mb.rank) {
          case 0:
            nvfp4_qpn2_coop_batch_sm70_kernel<8, 1, 5, false, false, 32, 2,
                                              true, true, 4, 0>
                <<<grid, 256, 0, stream>>>(code_ptr, scale_ptr, packed_ptr,
                                           output_ptr, n, k, m, gscale, ptrs);
            break;
          case 1:
            nvfp4_qpn2_coop_batch_sm70_kernel<8, 1, 5, false, false, 32, 2,
                                              true, true, 4, 1>
                <<<grid, 256, 0, stream>>>(code_ptr, scale_ptr, packed_ptr,
                                           output_ptr, n, k, m, gscale, ptrs);
            break;
          case 2:
            nvfp4_qpn2_coop_batch_sm70_kernel<8, 1, 5, false, false, 32, 2,
                                              true, true, 4, 2>
                <<<grid, 256, 0, stream>>>(code_ptr, scale_ptr, packed_ptr,
                                           output_ptr, n, k, m, gscale, ptrs);
            break;
          case 3:
            nvfp4_qpn2_coop_batch_sm70_kernel<8, 1, 5, false, false, 32, 2,
                                              true, true, 4, 3>
                <<<grid, 256, 0, stream>>>(code_ptr, scale_ptr, packed_ptr,
                                           output_ptr, n, k, m, gscale, ptrs);
            break;
        }
      } else {
        if (mb.rank == 0) {
          nvfp4_qpn2_coop_batch_sm70_kernel<8, 1, 5, false, false, 32, 2, true,
                                            true, 2, 0>
              <<<grid, 256, 0, stream>>>(code_ptr, scale_ptr, packed_ptr,
                                         output_ptr, n, k, m, gscale, ptrs);
        } else {
          nvfp4_qpn2_coop_batch_sm70_kernel<8, 1, 5, false, false, 32, 2, true,
                                            true, 2, 1>
              <<<grid, 256, 0, stream>>>(code_ptr, scale_ptr, packed_ptr,
                                         output_ptr, n, k, m, gscale, ptrs);
        }
      }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    mb.pushed_active = true;
    mb.pushed_ptr = out.data_ptr();
    mb.pushed_m = m;
    return true;
  }
  mb.pushed_active = false;
  return false;
}

void nvfp4_qpn2_gemm_direct_push_sm70_out(torch::Tensor out,
                                          torch::Tensor input,
                                          torch::Tensor codes,
                                          torch::Tensor scales,
                                          double global_scale, int64_t split_k,
                                          int64_t accumulator_chains) {
  if (try_nvfp4_qpn2_gemm_direct_push_sm70_out(out, input, codes, scales,
                                               global_scale, split_k,
                                               accumulator_chains)) {
    return;
  }
  if (qpn2_bundled_views(codes, scales)) {
    nvfp4_qpn2_gemm_sm70_impl<false, true>(
        out, input, codes, scales, global_scale, split_k, accumulator_chains);
  } else {
    nvfp4_qpn2_gemm_sm70_impl<false>(out, input, codes, scales, global_scale,
                                     split_k, accumulator_chains);
  }
}

void nvfp4_qpn2_gdn_in_conv1d_sm70_out(
    torch::Tensor out, torch::Tensor input, torch::Tensor codes,
    torch::Tensor scales, double global_scale, torch::Tensor conv_weight,
    torch::Tensor conv_state, torch::Tensor state_indices,
    torch::Tensor accepted, torch::Tensor cu, int64_t qkv_channels) {
  check_qpn2_tensors(out, input, codes, scales, false);
  const int m = static_cast<int>(input.size(0));
  const int k = static_cast<int>(input.size(1));
  const int n = static_cast<int>(out.size(1));
  const int batch = static_cast<int>(state_indices.numel());
  const float gscale = static_cast<float>(global_scale);
  TORCH_CHECK(batch >= 1 && batch <= 8 && m % batch == 0);
  const int max_tokens = m / batch;
  TORCH_CHECK(max_tokens >= 1 && max_tokens <= 8 &&
              ((batch == 1 && m <= 8) || (m >= 33 && m <= 40)) && k == 5120 &&
              n % 32 == 0 && qkv_channels > 0 && qkv_channels <= n &&
              qkv_channels % 32 == 0);
  TORCH_CHECK(gscale > 0.0f && gscale <= 65504.0f / (16384.0f * 480.0f));
  TORCH_CHECK(!qpn2_bundled_views(codes, scales));
  TORCH_CHECK(conv_weight.is_cuda() && conv_state.is_cuda() &&
              state_indices.is_cuda() && accepted.is_cuda() && cu.is_cuda());
  TORCH_CHECK(conv_weight.get_device() == input.get_device() &&
              conv_state.get_device() == input.get_device() &&
              state_indices.get_device() == input.get_device() &&
              accepted.get_device() == input.get_device() &&
              cu.get_device() == input.get_device());
  TORCH_CHECK(conv_weight.dim() == 2 && conv_weight.dtype() == torch::kHalf &&
              conv_state.dtype() == torch::kHalf &&
              conv_weight.size(0) == qkv_channels && conv_weight.size(1) == 4 &&
              conv_state.dim() == 3 && conv_state.size(1) == qkv_channels &&
              conv_state.size(2) >= max_tokens + 2);
  TORCH_CHECK(accepted.numel() == batch && cu.numel() == batch + 1 &&
              accepted.is_contiguous() && cu.is_contiguous() &&
              state_indices.dtype() == torch::kInt32 &&
              accepted.dtype() == torch::kInt32 && cu.dtype() == torch::kInt32);
  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const auto* input_ptr =
      reinterpret_cast<const half*>(input.data_ptr<at::Half>());
  const int qkv_tiles = static_cast<int>(qkv_channels >> 5);
  const int num_cache_lines = static_cast<int>(conv_state.size(0));
  const int state_len = static_cast<int>(conv_state.size(2));
  const long long idx_stride = state_indices.stride(0);
  if (batch == 1 && m <= 8) {
    vllm::sm70::k16_clear();
    const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    const bool use_split8 = (n / 32) > 2 * sms;
    if (use_split8) {
      nvfp4_qpn2_gdn_in_conv1d_sm70_kernel<8><<<n / 32, 256, 0, stream>>>(
          codes.data_ptr<uint8_t>(), scales.data_ptr<uint8_t>(), input_ptr,
          reinterpret_cast<half*>(out.data_ptr<at::Half>()),
          reinterpret_cast<const half*>(conv_weight.data_ptr<at::Half>()),
          reinterpret_cast<half*>(conv_state.data_ptr<at::Half>()),
          state_indices.data_ptr<int>(), accepted.data_ptr<int>(),
          cu.data_ptr<int>(), n, m, gscale, qkv_tiles, num_cache_lines,
          state_len, idx_stride, static_cast<int>(conv_weight.stride(0)),
          static_cast<int>(conv_weight.stride(1)), conv_state.stride(0),
          conv_state.stride(1), conv_state.stride(2));
    } else {
      nvfp4_qpn2_gdn_in_conv1d_sm70_kernel<16><<<n / 32, 512, 0, stream>>>(
          codes.data_ptr<uint8_t>(), scales.data_ptr<uint8_t>(), input_ptr,
          reinterpret_cast<half*>(out.data_ptr<at::Half>()),
          reinterpret_cast<const half*>(conv_weight.data_ptr<at::Half>()),
          reinterpret_cast<half*>(conv_state.data_ptr<at::Half>()),
          state_indices.data_ptr<int>(), accepted.data_ptr<int>(),
          cu.data_ptr<int>(), n, m, gscale, qkv_tiles, num_cache_lines,
          state_len, idx_stride, static_cast<int>(conv_weight.stride(0)),
          static_cast<int>(conv_weight.stride(1)), conv_state.stride(0),
          conv_state.stride(1), conv_state.stride(2));
    }
  } else {
    // Batch (C8, M=33..40) fused GDN in_proj + Conv1d.
    torch::Tensor packed_input;
    auto* packed_ptr =
        vllm::sm70::k16_packed_input(input, packed_input, stream);
    nvfp4_qpn2_coop_batch_gdn_in_conv1d_sm70_kernel<<<n / 32, 256, 0, stream>>>(
        codes.data_ptr<uint8_t>(), scales.data_ptr<uint8_t>(), packed_ptr,
        reinterpret_cast<half*>(out.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(conv_weight.data_ptr<at::Half>()),
        reinterpret_cast<half*>(conv_state.data_ptr<at::Half>()),
        state_indices.data_ptr<int>(), accepted.data_ptr<int>(),
        cu.data_ptr<int>(), n, m, batch, gscale, qkv_tiles, num_cache_lines,
        state_len, idx_stride, static_cast<int>(conv_weight.stride(0)),
        static_cast<int>(conv_weight.stride(1)), conv_state.stride(0),
        conv_state.stride(1), conv_state.stride(2));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

#ifndef VLLM_NVFP4_QPN2_STANDALONE
TORCH_LIBRARY_FRAGMENT(_C, ops) {
  ops.def("nvfp4_qpn2_register_direct_push_weight(Tensor codes) -> ()");
  ops.impl("nvfp4_qpn2_register_direct_push_weight", torch::kCUDA,
           &nvfp4_qpn2_register_direct_push_weight);
  ops.def(
      "nvfp4_qpn2_gemm_direct_push_sm70_out(Tensor(a!) out, Tensor input, "
      "Tensor codes, Tensor scales, float global_scale, int split_k, "
      "int accumulator_chains) -> ()");
  ops.impl("nvfp4_qpn2_gemm_direct_push_sm70_out", torch::kCUDA,
           &nvfp4_qpn2_gemm_direct_push_sm70_out);
  ops.def(
      "nvfp4_qpn2_gdn_in_conv1d_sm70_out(Tensor(a!) out, Tensor input, "
      "Tensor codes, Tensor scales, float global_scale, Tensor conv_weight, "
      "Tensor(b!) conv_state, Tensor state_indices, Tensor accepted, "
      "Tensor cu, int qkv_channels) -> ()");
  ops.impl("nvfp4_qpn2_gdn_in_conv1d_sm70_out", torch::kCUDA,
           &nvfp4_qpn2_gdn_in_conv1d_sm70_out);
}
#endif

#if defined(VLLM_NVFP4_QPN2_STANDALONE) && \
    !defined(VLLM_NVFP4_QPN2_BENCHMARK_CANDIDATE)
// Compile the exact production kernels as a task-local operator-race library
// before paying for a complete vLLM rebuild. Production registers these
// operators centrally in torch_bindings.cpp.
TORCH_LIBRARY_FRAGMENT(_C, ops) {
  ops.def("nvfp4_qpn2_max_rows_sm70() -> int", &nvfp4_qpn2_max_rows_sm70);
  ops.def(
      "nvfp4_qpn2_prepare_sm70(Tensor weight_packed, Tensor weight_scale) -> "
      "Tensor[]");
  ops.impl("nvfp4_qpn2_prepare_sm70", torch::kCUDA, &nvfp4_qpn2_prepare_sm70);
  ops.def(
      "nvfp4_qpn2_gemm_sm70_out(Tensor(a!) out, Tensor input, Tensor codes, "
      "Tensor scales, float global_scale, int split_k, "
      "int accumulator_chains) -> ()");
  ops.impl("nvfp4_qpn2_gemm_sm70_out", torch::kCUDA, &nvfp4_qpn2_gemm_sm70_out);
  ops.def(
      "nvfp4_qpn2_gated_sm70_out(Tensor(a!) out, Tensor input, Tensor codes, "
      "Tensor scales, float global_scale, int split_k, "
      "int accumulator_chains) -> ()");
  ops.impl("nvfp4_qpn2_gated_sm70_out", torch::kCUDA,
           &nvfp4_qpn2_gated_sm70_out);
}
#endif

#ifdef VLLM_NVFP4_QPN2_BENCHMARK_CANDIDATE
// Register a private namespace so the extended-M candidate can race the
// installed production operators without replacing vllm._C.
TORCH_LIBRARY_FRAGMENT(_qpn2_candidate, ops) {
  ops.def("max_rows() -> int", &nvfp4_qpn2_max_rows_sm70);
  ops.def("prepare(Tensor weight_packed, Tensor weight_scale) -> Tensor[]");
  ops.def("bundle(Tensor codes, Tensor scales) -> Tensor[]");
  ops.impl("bundle", torch::kCUDA, &nvfp4_qpn2_bundle_sm70);
  ops.impl("prepare", torch::kCUDA, &nvfp4_qpn2_prepare_sm70);
  ops.def(
      "gemm(Tensor(a!) out, Tensor input, Tensor codes, Tensor scales, "
      "float global_scale, int split_k, int accumulator_chains) -> ()");
  ops.impl("gemm", torch::kCUDA, &nvfp4_qpn2_gemm_sm70_out);
  ops.def(
      "gated(Tensor(a!) out, Tensor input, Tensor codes, Tensor scales, "
      "float global_scale, int split_k, int accumulator_chains) -> ()");
  ops.impl("gated", torch::kCUDA, &nvfp4_qpn2_gated_sm70_out);
}
#endif
