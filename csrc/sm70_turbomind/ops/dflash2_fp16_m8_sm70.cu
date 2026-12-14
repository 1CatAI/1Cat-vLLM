// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// The M8 execution layout follows the in-tree QPN8 kernels, derived from
// dnv2003/v100-skinny (MIT). See LICENSE.v100-skinny for the retained notice.
// Weights stay FP16; the independent K partitions accumulate in FP32.
#include <torch/all.h>
#include <torch/library.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/Exceptions.h>
#include <ATen/ops/mm.h>
#include <ATen/ops/where.h>
#include <limits>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cub/block/block_radix_sort.cuh>

#define MMA(C, A0, A1, B0, B1)                                      \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

namespace {

template <int Warps, int Tile>
__global__ void dflash2_fp16_m8_kernel(half* __restrict__ output,
                                       const half* __restrict__ input,
                                       const half* __restrict__ weight, int m,
                                       int n, int k) {
  constexpr int SplitPerWarp = (Tile == 8) ? 4 : ((Tile == 16) ? 2 : 1);
  constexpr int Split = Warps * SplitPerWarp;
  __shared__ float partials[Split][8 * Tile];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int quad = (lane >> 2) & 3;
  const int split = warp * SplitPerWarp +
                    ((Tile == 8) ? quad : ((Tile == 16) ? (quad >> 1) : 0));
  const int slot =
      (Tile == 8) ? ((lane & 3) | ((lane & 16) >> 2))
                  : ((Tile == 16) ? ((lane & 7) | ((lane & 16) >> 1)) : lane);
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int groups = k / 16;
  const int count = groups / Split;
  const int begin = split * count;
  float accum[2][8] = {};
  uint4 w0, w1;
  auto load_weight = [&](int group, uint4& first, uint4& second) {
    const half* ptr =
        weight +
        ((static_cast<size_t>(blockIdx.x) * groups + group) * Tile + slot) * 16;
    first = __ldcs(reinterpret_cast<const uint4*>(ptr));
    second = __ldcs(reinterpret_cast<const uint4*>(ptr + 8));
  };
  const half* x_row =
      (row < m) ? (input + static_cast<size_t>(row) * k) : nullptr;
  if constexpr (Warps == 16) {
    // 1-deep software prefetch hides DRAM latency on longer K (e.g. FC K=10240)
    // while keeping STACK:0. Warps == 8 keeps the lower-register path for short
    // K.
    auto load_a = [&](int group, uint4& first, uint4& second) {
      if (x_row) {
        const half* x = x_row + group * 16;
        first = __ldg(reinterpret_cast<const uint4*>(x));
        second = __ldg(reinterpret_cast<const uint4*>(x + 8));
      } else {
        first = make_uint4(0, 0, 0, 0);
        second = make_uint4(0, 0, 0, 0);
      }
    };
    uint4 a0, a1;
    if (count > 0) {
      load_weight(begin, w0, w1);
      load_a(begin, a0, a1);
    }
    for (int i = 0; i < count; ++i) {
      uint4 nw0, nw1, na0, na1;
      if (i + 1 < count) {
        load_weight(begin + i + 1, nw0, nw1);
        load_a(begin + i + 1, na0, na1);
      }
      MMA(accum[0], a0.x, a0.y, w0.x, w0.y);
      MMA(accum[1], a0.z, a0.w, w0.z, w0.w);
      MMA(accum[0], a1.x, a1.y, w1.x, w1.y);
      MMA(accum[1], a1.z, a1.w, w1.z, w1.w);
      if (i + 1 < count) {
        w0 = nw0;
        w1 = nw1;
        a0 = na0;
        a1 = na1;
      }
    }
  } else {
#pragma unroll 2
    for (int group = begin; group < begin + count; ++group) {
      load_weight(group, w0, w1);
      uint4 a0 = make_uint4(0, 0, 0, 0), a1 = make_uint4(0, 0, 0, 0);
      if (x_row) {
        const half* x = x_row + group * 16;
        a0 = *reinterpret_cast<const uint4*>(x);
        a1 = *reinterpret_cast<const uint4*>(x + 8);
      }
      MMA(accum[0], a0.x, a0.y, w0.x, w0.y);
      MMA(accum[1], a0.z, a0.w, w0.z, w0.w);
      MMA(accum[0], a1.x, a1.y, w1.x, w1.y);
      MMA(accum[1], a1.z, a1.w, w1.z, w1.w);
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int out_row = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
    const int out_col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
    const int tile_quad = (Tile == 8) ? 0 : ((Tile == 16) ? (quad & 1) : quad);
    partials[split][out_row * Tile + tile_quad * 8 + out_col] =
        accum[0][i] + accum[1][i];
  }
  __syncthreads();
  for (int element = threadIdx.x; element < m * Tile; element += blockDim.x) {
    float value = 0;
#pragma unroll
    for (int part = 0; part < Split; ++part) value += partials[part][element];
    const int out_row = element / Tile;
    const int out_col = element % Tile;
    output[static_cast<size_t>(out_row) * n + blockIdx.x * Tile + out_col] =
        __float2half_rn(value);
  }
}

}  // namespace

namespace {

// Retain the dense head's FP32 partitions, including its final FP32 sum.
// Each CTA scores Warps (8) candidates of one row: all threads cooperatively
// load activation[Width] once (8x less activation traffic), and each warp
// streams its own candidate weight row in coalesced 512-byte chunks through a
// tiny 4 KiB per-CTA staging buffer (14 KiB total SMEM -> high occupancy).
template <int Width, int Partitions, int Warps>
__global__ __launch_bounds__(
    Warps * 32,
    4) void fp16_candidate_scores_sm70_kernel(half* __restrict__ scores,
                                              const half* __restrict__ input,
                                              const half* __restrict__ weight,
                                              const int* __restrict__ ids,
                                              int vocabulary, int candidates) {
  constexpr int ChunkGroups =
      16;  // 16 groups * 16 halves = 256 halves = 32 uint4
  constexpr int PrefetchGroups = 4;
  static_assert((Width / 16) % (Partitions * ChunkGroups) == 0);
  static_assert(ChunkGroups % PrefetchGroups == 0);
  const int row = blockIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int candidate = blockIdx.y * Warps + warp;

  __shared__ __align__(16) half activation[Width];
  __shared__ __align__(16) half cand_chunk[Warps][ChunkGroups * 16];
  const uint4* input_v4 =
      reinterpret_cast<const uint4*>(input + static_cast<int64_t>(row) * Width);
  for (int vector = threadIdx.x; vector < Width / 8; vector += Warps * 32) {
    reinterpret_cast<uint4*>(activation)[vector] = __ldg(input_v4 + vector);
  }
  __syncthreads();

  if (candidate >= candidates) return;
  const int token = ids[row * candidates + candidate];
  if (token < 0 || token >= vocabulary) {
    if (lane == 0) {
      scores[row * candidates + candidate] = __ushort_as_half(0x7e00);
    }
    return;
  }

  const half* weight_row = weight + static_cast<int64_t>(token) * Width;
  float accumulator[Partitions][8] = {};
#pragma unroll
  for (int part = 0; part < Partitions; ++part) {
    const int part_begin = part * (Width / 16 / Partitions);
    const int part_end = (part + 1) * (Width / 16 / Partitions);
    uint4 pref = __ldcs(
        reinterpret_cast<const uint4*>(weight_row + part_begin * 16) + lane);
    for (int chunk = part_begin; chunk < part_end; chunk += ChunkGroups) {
      reinterpret_cast<uint4*>(cand_chunk[warp])[lane] = pref;
      __syncwarp();
      if (chunk + ChunkGroups < part_end) {
        pref = __ldcs(reinterpret_cast<const uint4*>(
                          weight_row + (chunk + ChunkGroups) * 16) +
                      lane);
      }
#pragma unroll
      for (int off = 0; off < ChunkGroups; off += PrefetchGroups) {
        uint4 weight_first[PrefetchGroups];
        uint4 weight_second[PrefetchGroups];
#pragma unroll
        for (int group = 0; group < PrefetchGroups; ++group) {
          weight_first[group] = make_uint4(0, 0, 0, 0);
          weight_second[group] = make_uint4(0, 0, 0, 0);
          if (lane == 0) {
            const half* address = cand_chunk[warp] + (off + group) * 16;
            weight_first[group] = *reinterpret_cast<const uint4*>(address);
            weight_second[group] = *reinterpret_cast<const uint4*>(address + 8);
          }
        }
#pragma unroll
        for (int group = 0; group < PrefetchGroups; ++group) {
          uint4 input_first = make_uint4(0, 0, 0, 0);
          uint4 input_second = make_uint4(0, 0, 0, 0);
          if ((lane & 19) == 0) {
            const half* address = activation + (chunk + off + group) * 16;
            input_first = *reinterpret_cast<const uint4*>(address);
            input_second = *reinterpret_cast<const uint4*>(address + 8);
          }
          MMA(accumulator[part], input_first.x, input_first.y,
              weight_first[group].x, weight_first[group].y);
          MMA(accumulator[part], input_first.z, input_first.w,
              weight_first[group].z, weight_first[group].w);
          MMA(accumulator[part], input_second.x, input_second.y,
              weight_second[group].x, weight_second[group].y);
          MMA(accumulator[part], input_second.z, input_second.w,
              weight_second[group].z, weight_second[group].w);
        }
      }
      __syncwarp();
    }
  }
  if (lane == 0) {
    float value = accumulator[0][0];
#pragma unroll
    for (int part = 1; part < Partitions; ++part) value += accumulator[part][0];
    scores[row * candidates + candidate] = __float2half_rn(value);
  }
}

}  // namespace

void sm70_fp16_candidate_scores_out(torch::Tensor scores, torch::Tensor input,
                                    torch::Tensor weight, torch::Tensor ids,
                                    bool tiled_multirow) {
  TORCH_CHECK(scores.is_cuda() && input.is_cuda() && weight.is_cuda() &&
              ids.is_cuda());
  TORCH_CHECK(
      scores.scalar_type() == at::kHalf && input.scalar_type() == at::kHalf &&
      weight.scalar_type() == at::kHalf && ids.scalar_type() == at::kInt);
  TORCH_CHECK(scores.is_contiguous() && input.is_contiguous() &&
              weight.is_contiguous() && ids.is_contiguous());
  TORCH_CHECK(input.dim() == 2 && weight.dim() == 2 && ids.dim() == 2 &&
              scores.dim() == 2);
  const int64_t width = input.size(1);
  TORCH_CHECK((width == 2048 || width == 2560 || width == 5120) &&
              weight.size(1) == width && weight.size(0) > 0 &&
              weight.size(0) <= INT_MAX);
  TORCH_CHECK(input.size(0) >= 1 && ids.size(0) == input.size(0) &&
              scores.sizes() == ids.sizes() && ids.size(1) >= 1 &&
              ids.size(1) <= 256);
  TORCH_CHECK(input.device() == weight.device() &&
              input.device() == scores.device() &&
              input.device() == ids.device());
  const at::cuda::OptionalCUDAGuard guard(device_of(input));
  const auto* properties = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(properties->major == 7 && properties->minor == 0);
  TORCH_CHECK(input.size(0) <= properties->maxGridSize[0]);
  if (!tiled_multirow && input.size(0) > 8) {
    // cuBLAS can select a different accumulator schedule for larger batches.
    // Keep the candidate scores identical to the caller's dense projection.
    auto dense = at::mm(input, weight.t());
    auto bounded_ids = ids.clamp(0, weight.size(0) - 1).to(torch::kInt64);
    scores.copy_(dense.gather(1, bounded_ids));
    scores.masked_fill_(ids.lt(0).logical_or(ids.ge(weight.size(0))),
                        std::numeric_limits<float>::quiet_NaN());
    return;
  }
  // The qualified wider shard's multirow cuBLAS projection uses two K
  // partitions; a single row and the narrower shard retain one chain.
  const bool two_part = input.size(0) > 1 && weight.size(0) > 65536;
  constexpr int kWarps = 8;
  const dim3 grid(input.size(0), (ids.size(1) + kWarps - 1) / kWarps);
  auto stream = at::cuda::getCurrentCUDAStream();
  auto kernel =
      width == 2048
          ? (two_part ? fp16_candidate_scores_sm70_kernel<2048, 2, kWarps>
                      : fp16_candidate_scores_sm70_kernel<2048, 1, kWarps>)
          : (width == 2560
                 ? (two_part
                        ? fp16_candidate_scores_sm70_kernel<2560, 2, kWarps>
                        : fp16_candidate_scores_sm70_kernel<2560, 1, kWarps>)
                 : (two_part
                        ? fp16_candidate_scores_sm70_kernel<5120, 2, kWarps>
                        : fp16_candidate_scores_sm70_kernel<5120, 1, kWarps>));
  kernel<<<grid, kWarps * 32, 0, stream>>>(
      reinterpret_cast<half*>(scores.data_ptr()),
      reinterpret_cast<const half*>(input.data_ptr()),
      reinterpret_cast<const half*>(weight.data_ptr()), ids.data_ptr<int>(),
      weight.size(0), ids.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm70_dflash2_fp16_m8_out(torch::Tensor output, torch::Tensor input,
                              torch::Tensor packed, int64_t tile,
                              int64_t warps) {
  TORCH_CHECK(input.is_cuda() && output.is_cuda() && packed.is_cuda());
  TORCH_CHECK(input.scalar_type() == at::kHalf &&
              output.scalar_type() == at::kHalf &&
              packed.scalar_type() == at::kHalf);
  TORCH_CHECK(input.is_contiguous() && output.is_contiguous() &&
              packed.is_contiguous());
  TORCH_CHECK(input.dim() == 2 && output.dim() == 2 && input.size(0) >= 1 &&
              input.size(0) <= 8 && output.size(0) == input.size(0));
  TORCH_CHECK(input.device() == output.device() &&
              input.device() == packed.device());
  const int m = input.size(0), n = output.size(1), k = input.size(1);
  const int split_per_warp = (tile == 8) ? 4 : ((tile == 16) ? 2 : 1);
  TORCH_CHECK((tile == 8 || tile == 16 || tile == 32) &&
              (warps == 8 || warps == 16));
  TORCH_CHECK(n % tile == 0 && k % (16 * warps * split_per_warp) == 0);
  TORCH_CHECK(packed.numel() == static_cast<int64_t>(n) * k);
  const at::cuda::OptionalCUDAGuard guard(device_of(input));
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 7 && props->minor == 0);
  const auto stream = at::cuda::getCurrentCUDAStream().stream();
#define LAUNCH(W, T)                                          \
  dflash2_fp16_m8_kernel<W, T><<<n / T, W * 32, 0, stream>>>( \
      reinterpret_cast<half*>(output.data_ptr()),             \
      reinterpret_cast<const half*>(input.data_ptr()),        \
      reinterpret_cast<const half*>(packed.data_ptr()), m, n, k)
  if (tile == 8 && warps == 8) {
    LAUNCH(8, 8);
  } else if (tile == 8 && warps == 16) {
    LAUNCH(16, 8);
  } else if (tile == 16 && warps == 8) {
    LAUNCH(8, 16);
  } else if (tile == 16 && warps == 16) {
    LAUNCH(16, 16);
  } else if (tile == 32 && warps == 8) {
    LAUNCH(8, 32);
  } else if (tile == 32 && warps == 16) {
    LAUNCH(16, 32);
  } else {
    TORCH_CHECK(false, "Unsupported DFlash2 FP16 M8 geometry");
  }
#undef LAUNCH
  AT_CUDA_CHECK(cudaGetLastError());
}

namespace {

__device__ __forceinline__ uint4 wmma_scale_u4(uint4 u, float sc) {
  const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
  const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&u.z));
  const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&u.w));
  const half2 h0 = __floats2half2_rn(f0.x * sc, f0.y * sc);
  const half2 h1 = __floats2half2_rn(f1.x * sc, f1.y * sc);
  const half2 h2 = __floats2half2_rn(f2.x * sc, f2.y * sc);
  const half2 h3 = __floats2half2_rn(f3.x * sc, f3.y * sc);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2),
                    *reinterpret_cast<const uint32_t*>(&h3));
}

__device__ __forceinline__ uint4 wmma_pack_f8_to_u4(const float f[8]) {
  const half2 h0 = __floats2half2_rn(f[0], f[1]);
  const half2 h1 = __floats2half2_rn(f[2], f[3]);
  const half2 h2 = __floats2half2_rn(f[4], f[5]);
  const half2 h3 = __floats2half2_rn(f[6], f[7]);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2),
                    *reinterpret_cast<const uint32_t*>(&h3));
}

// SM70 nvcuda::wmma m16n16k16 (FP32 accumulator) multi-batch GEMM for 9 <= M <=
// 64. Reads row-major weight [N, K] directly as wmma::col_major with 128-bit
// vectorized SMEM staging (+8 half skew = zero bank conflicts, STACK: 0).
// TileN == 64: 4 warps cover 4x16 N cols (2 K-steps per 32-wide chunk).
// TileN == 32: 2x2 warps cover 2x16 N cols x 2-way intra-CTA K-split.
template <int TileN, bool HasInputScale, bool WriteFloatPartials>
__global__ void __launch_bounds__(128, 4)
    dflash2_wmma_gemm_sm70_kernel(half* __restrict__ output,
                                  float* __restrict__ partials,
                                  const half* __restrict__ input,
                                  const half* __restrict__ weight, int m, int n,
                                  int k, float inv_input_scale) {
  static_assert(TileN == 32 || TileN == 64);
  constexpr int kChunkK = 32;
  constexpr int kLd = kChunkK + 8;  // 40 halves = 80B (16B aligned, bank-free)
  constexpr size_t kLoopBytes = (16 + TileN) * kLd * sizeof(half);
  constexpr size_t kEpiBytes = 16 * 64 * sizeof(float);
  constexpr size_t kSmemBytes =
      (kLoopBytes > kEpiBytes) ? kLoopBytes : kEpiBytes;
  alignas(16) __shared__ unsigned char raw_smem[kSmemBytes];
  half* const s_a = reinterpret_cast<half*>(raw_smem);
  half* const s_b = s_a + 16 * kLd;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int m_base = static_cast<int>(blockIdx.x) * 16;
  const int n_base = static_cast<int>(blockIdx.y) * TileN;
  const int split_idx = static_cast<int>(blockIdx.z);
  const int k_per_split = k / static_cast<int>(gridDim.z);
  const int k_start = split_idx * k_per_split;
  const int k_end = k_start + k_per_split;

  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc;
  nvcuda::wmma::fill_fragment(acc, 0.0f);

  const int a_r = tid >> 2;
  const int a_c4 = tid & 3;
  const int gm_a = m_base + a_r;

  for (int kb = k_start; kb < k_end; kb += kChunkK) {
    if (tid < 64) {
      uint4 av = make_uint4(0, 0, 0, 0);
      if (gm_a < m) {
        av = __ldg(reinterpret_cast<const uint4*>(
            input + static_cast<size_t>(gm_a) * k + kb + a_c4 * 8));
        if constexpr (HasInputScale) {
          av = wmma_scale_u4(av, inv_input_scale);
        }
      }
      *reinterpret_cast<uint4*>(s_a + a_r * kLd + a_c4 * 8) = av;
    }
    if constexpr (TileN == 32) {
      const int b_r = tid >> 2;
      const int b_c4 = tid & 3;
      const uint4 bv = __ldcs(reinterpret_cast<const uint4*>(
          weight + static_cast<size_t>(n_base + b_r) * k + kb + b_c4 * 8));
      *reinterpret_cast<uint4*>(s_b + b_r * kLd + b_c4 * 8) = bv;
    } else {
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 128;
        const int b_r = idx >> 2;
        const int b_c4 = idx & 3;
        const uint4 bv = __ldcs(reinterpret_cast<const uint4*>(
            weight + static_cast<size_t>(n_base + b_r) * k + kb + b_c4 * 8));
        *reinterpret_cast<uint4*>(s_b + b_r * kLd + b_c4 * 8) = bv;
      }
    }
    __syncthreads();

    if constexpr (TileN == 32) {
      const int w_n = warp & 1;
      const int w_k = warp >> 1;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half,
                             nvcuda::wmma::row_major>
          fa;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, half,
                             nvcuda::wmma::col_major>
          fb;
      nvcuda::wmma::load_matrix_sync(fa, s_a + w_k * 16, kLd);
      nvcuda::wmma::load_matrix_sync(fb, s_b + (w_n * 16) * kLd + w_k * 16,
                                     kLd);
      nvcuda::wmma::mma_sync(acc, fa, fb, acc);
    } else {
#pragma unroll
      for (int ks = 0; ks < kChunkK; ks += 16) {
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half,
                               nvcuda::wmma::row_major>
            fa;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, half,
                               nvcuda::wmma::col_major>
            fb;
        nvcuda::wmma::load_matrix_sync(fa, s_a + ks, kLd);
        nvcuda::wmma::load_matrix_sync(fb, s_b + (warp * 16) * kLd + ks, kLd);
        nvcuda::wmma::mma_sync(acc, fa, fb, acc);
      }
    }
    __syncthreads();
  }

  float* const s_c = reinterpret_cast<float*>(raw_smem);
  if constexpr (TileN == 32) {
    const int w_n = warp & 1;
    const int w_k = warp >> 1;
    nvcuda::wmma::store_matrix_sync(s_c + w_k * (16 * 32) + w_n * 16, acc, 32,
                                    nvcuda::wmma::mem_row_major);
    __syncthreads();
    if (tid < 64) {
      const int r = tid >> 2;
      const int gm = m_base + r;
      if (gm < m) {
        const int c8 = (tid & 3) * 8;
        float f[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          f[i] = s_c[r * 32 + c8 + i] + s_c[512 + r * 32 + c8 + i];
        }
        if constexpr (WriteFloatPartials) {
          float* dst = partials +
                       (static_cast<size_t>(split_idx) * m + gm) * n + n_base +
                       c8;
          *reinterpret_cast<float4*>(dst) = make_float4(f[0], f[1], f[2], f[3]);
          *reinterpret_cast<float4*>(dst + 4) =
              make_float4(f[4], f[5], f[6], f[7]);
        } else {
          *reinterpret_cast<uint4*>(output + static_cast<size_t>(gm) * n +
                                    n_base + c8) = wmma_pack_f8_to_u4(f);
        }
      }
    }
  } else {
    nvcuda::wmma::store_matrix_sync(s_c + warp * 16, acc, 64,
                                    nvcuda::wmma::mem_row_major);
    __syncthreads();
    const int r = tid >> 3;
    const int gm = m_base + r;
    if (gm < m) {
      const int c8 = (tid & 7) * 8;
      float f[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        f[i] = s_c[r * 64 + c8 + i];
      }
      if constexpr (WriteFloatPartials) {
        float* dst = partials + (static_cast<size_t>(split_idx) * m + gm) * n +
                     n_base + c8;
        *reinterpret_cast<float4*>(dst) = make_float4(f[0], f[1], f[2], f[3]);
        *reinterpret_cast<float4*>(dst + 4) =
            make_float4(f[4], f[5], f[6], f[7]);
      } else {
        *reinterpret_cast<uint4*>(output + static_cast<size_t>(gm) * n +
                                  n_base + c8) = wmma_pack_f8_to_u4(f);
      }
    }
  }
}

template <int SplitK>
__global__ void __launch_bounds__(256, 4)
    dflash2_wmma_splitk_reduce_kernel(half* __restrict__ output,
                                      const float* __restrict__ partials,
                                      int total_vecs, size_t plane_elems) {
  const int vec_idx = blockIdx.x * 256 + threadIdx.x;
  if (vec_idx >= total_vecs) return;
  const size_t base = static_cast<size_t>(vec_idx) * 8;
  float f[8] = {};
#pragma unroll
  for (int s = 0; s < SplitK; ++s) {
    const float* p = partials + static_cast<size_t>(s) * plane_elems + base;
    const float4 v0 = __ldg(reinterpret_cast<const float4*>(p));
    const float4 v1 = __ldg(reinterpret_cast<const float4*>(p + 4));
    f[0] += v0.x;
    f[1] += v0.y;
    f[2] += v0.z;
    f[3] += v0.w;
    f[4] += v1.x;
    f[5] += v1.y;
    f[6] += v1.z;
    f[7] += v1.w;
  }
  reinterpret_cast<uint4*>(output)[vec_idx] = wmma_pack_f8_to_u4(f);
}

void launch_dflash2_fp16_wmma(torch::Tensor& output, const torch::Tensor& input,
                              const torch::Tensor& weight,
                              float inv_input_scale) {
  const int m = static_cast<int>(input.size(0));
  const int k = static_cast<int>(input.size(1));
  const int n = static_cast<int>(weight.size(0));
  const int m_tiles = (m + 15) / 16;
  const bool has_scale = (inv_input_scale != 1.0f);
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  half* out_p = reinterpret_cast<half*>(output.data_ptr());
  const half* in_p = reinterpret_cast<const half*>(input.data_ptr());
  const half* w_p = reinterpret_cast<const half*>(weight.data_ptr());

  if ((n % 64 == 0) && (m_tiles * (n / 64) >= 64)) {
    const dim3 grid(m_tiles, n / 64, 1);
    if (has_scale) {
      dflash2_wmma_gemm_sm70_kernel<64, true, false><<<grid, 128, 0, stream>>>(
          out_p, nullptr, in_p, w_p, m, n, k, inv_input_scale);
    } else {
      dflash2_wmma_gemm_sm70_kernel<64, false, false>
          <<<grid, 128, 0, stream>>>(out_p, nullptr, in_p, w_p, m, n, k, 1.0f);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  const int n_tiles = n / 32;
  const int base_ctas = m_tiles * n_tiles;
  int split_k = 1;
  if (base_ctas < 32 && (k % (32 * 4) == 0) && (k / 4 >= 256)) {
    split_k = 4;
  } else if (base_ctas < 64 && (k % (32 * 2) == 0) && (k / 2 >= 256)) {
    split_k = 2;
  }

  if (split_k == 1) {
    const dim3 grid(m_tiles, n_tiles, 1);
    if (has_scale) {
      dflash2_wmma_gemm_sm70_kernel<32, true, false><<<grid, 128, 0, stream>>>(
          out_p, nullptr, in_p, w_p, m, n, k, inv_input_scale);
    } else {
      dflash2_wmma_gemm_sm70_kernel<32, false, false>
          <<<grid, 128, 0, stream>>>(out_p, nullptr, in_p, w_p, m, n, k, 1.0f);
    }
  } else {
    auto part = at::empty({split_k, m, n}, input.options().dtype(at::kFloat));
    float* part_p = part.data_ptr<float>();
    const dim3 grid(m_tiles, n_tiles, split_k);
    if (has_scale) {
      dflash2_wmma_gemm_sm70_kernel<32, true, true><<<grid, 128, 0, stream>>>(
          nullptr, part_p, in_p, w_p, m, n, k, inv_input_scale);
    } else {
      dflash2_wmma_gemm_sm70_kernel<32, false, true>
          <<<grid, 128, 0, stream>>>(nullptr, part_p, in_p, w_p, m, n, k, 1.0f);
    }
    const int total_vecs = (m * n) >> 3;
    const int red_blocks = (total_vecs + 255) / 256;
    const size_t plane = static_cast<size_t>(m) * n;
    if (split_k == 4) {
      dflash2_wmma_splitk_reduce_kernel<4>
          <<<red_blocks, 256, 0, stream>>>(out_p, part_p, total_vecs, plane);
    } else {
      dflash2_wmma_splitk_reduce_kernel<2>
          <<<red_blocks, 256, 0, stream>>>(out_p, part_p, total_vecs, plane);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

void sm70_dflash2_fp16_wmma_scaled_out(torch::Tensor output,
                                       torch::Tensor input,
                                       torch::Tensor weight,
                                       double inv_input_scale) {
  TORCH_CHECK(input.dim() == 2 && weight.dim() == 2 && output.dim() == 2);
  TORCH_CHECK(input.is_cuda() && weight.is_cuda() && output.is_cuda());
  TORCH_CHECK(input.scalar_type() == at::kHalf &&
              weight.scalar_type() == at::kHalf &&
              output.scalar_type() == at::kHalf);
  TORCH_CHECK(input.is_contiguous() && weight.is_contiguous() &&
              output.is_contiguous());
  TORCH_CHECK(input.device() == weight.device() &&
              input.device() == output.device());
  TORCH_CHECK(input.size(1) == weight.size(1) &&
              output.size(0) == input.size(0) &&
              output.size(1) == weight.size(0));
  const at::cuda::OptionalCUDAGuard guard(device_of(input));
  const int64_t m = input.size(0);
  const int64_t k = input.size(1);
  const int64_t n = weight.size(0);
  const auto* props = at::cuda::getCurrentDeviceProperties();
  if (m >= 1 && m <= 64 && props->major == 7 && props->minor == 0 && n > 0 &&
      (n % 32 == 0) && k > 0 && (k % 32 == 0) &&
      (reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(output.data_ptr()) % 16 == 0)) {
    launch_dflash2_fp16_wmma(output, input, weight,
                             static_cast<float>(inv_input_scale));
    return;
  }
  if (inv_input_scale != 1.0) {
    auto scaled = input * static_cast<float>(inv_input_scale);
    at::mm_out(output, scaled, weight.t());
  } else {
    at::mm_out(output, input, weight.t());
  }
}

void sm70_dflash2_fp16_dispatch_out(torch::Tensor output, torch::Tensor input,
                                    torch::Tensor packed, torch::Tensor weight,
                                    int64_t tile, int64_t warps) {
  TORCH_CHECK(input.dim() == 2 && weight.dim() == 2 && output.dim() == 2);
  TORCH_CHECK(input.is_cuda() && weight.is_cuda() && output.is_cuda());
  TORCH_CHECK(input.scalar_type() == at::kHalf &&
              weight.scalar_type() == at::kHalf &&
              output.scalar_type() == at::kHalf);
  TORCH_CHECK(input.is_contiguous() && weight.is_contiguous() &&
              output.is_contiguous());
  TORCH_CHECK(input.device() == weight.device() &&
              input.device() == output.device());
  TORCH_CHECK(input.size(1) == weight.size(1) &&
              output.size(0) == input.size(0) &&
              output.size(1) == weight.size(0));
  if (input.size(0) >= 1 && input.size(0) <= 8) {
    sm70_dflash2_fp16_m8_out(output, input, packed, tile, warps);
    return;
  }
  const at::cuda::OptionalCUDAGuard guard(device_of(input));
  const int64_t m = input.size(0);
  const int64_t k = input.size(1);
  const int64_t n = weight.size(0);
  if (m >= 9 && m <= 64 && n > 0 && (n % 32 == 0) && k > 0 && (k % 32 == 0) &&
      (reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(output.data_ptr()) % 16 == 0)) {
    const auto* props = at::cuda::getCurrentDeviceProperties();
    if (props->major == 7 && props->minor == 0) {
      launch_dflash2_fp16_wmma(output, input, weight, 1.0f);
      return;
    }
  }
  // F.linear with a 2D input and no bias uses this same matrix product.
  // Keep runtime M dispatch inside the op so a dynamic AOT prefill trace
  // does not erase the M8 decode route.
  at::mm_out(output, input, weight.t());
}

namespace {
// Certified rows preserve their output storage. Other rows execute the
// complete original-weight projection with the qualified FP32 partitions.

// Coalesced 128-thread SMEM-staged masked FP16 head: 8 threads/row load
// 128B-aligned bursts into double-buffered SMEM (9 KiB), achieving ~704 GB/s
// on V100 (2.13x faster than 32-thread strided loads) with zero register
// spills.
template <int Width>
__global__ __launch_bounds__(
    128, 4) void fp16_masked_head_coalesced_sm70_kernel(half* scores,
                                                        const half* input,
                                                        const half* weight,
                                                        const int* certified,
                                                        int rows, int vocab) {
  constexpr int kRowsPerTile = 8;
  constexpr int kTileN = 32;
  constexpr int kChunkK = 64;
  constexpr int kChunks = Width / kChunkK;
  static_assert(Width % kChunkK == 0);

  const int row_base = blockIdx.x * kRowsPerTile;
  input += static_cast<int64_t>(row_base) * Width;
  scores += static_cast<int64_t>(row_base) * vocab;
  certified += row_base;
  rows = min(rows - row_base, kRowsPerTile);

  bool needed = false;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    if (r < rows && certified[r] == 0) needed = true;
  }
  if (!needed) return;

  __shared__ __align__(16) half s_w[2][kTileN][kChunkK + 8];
  __shared__ float s_part[4][256];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int col_local = qp * 8 + local_row;
  const bool active = local_row < rows && certified[local_row] == 0;
  const int ld_r0 = tid >> 3;  // 0..15
  const int ld_vec = tid & 7;  // 0..7 (8 halves = 16B; 8 threads = 128B)
  const half* a_row =
      input + static_cast<int64_t>(active ? local_row : 0) * Width;
  const int num_tiles_n = vocab / kTileN;

  for (int tile_n = blockIdx.y; tile_n < num_tiles_n; tile_n += gridDim.y) {
    const int base_col = tile_n * kTileN;
    const half* w_ptr0 =
        weight + static_cast<int64_t>(base_col + ld_r0) * Width + ld_vec * 8;
    const half* w_ptr1 = weight +
                         static_cast<int64_t>(base_col + ld_r0 + 16) * Width +
                         ld_vec * 8;

    float accum[8] = {};
    const uint4 init0 = __ldcs(reinterpret_cast<const uint4*>(w_ptr0));
    const uint4 init1 = __ldcs(reinterpret_cast<const uint4*>(w_ptr1));
    *reinterpret_cast<uint4*>(&s_w[0][ld_r0][ld_vec * 8]) = init0;
    *reinterpret_cast<uint4*>(&s_w[0][ld_r0 + 16][ld_vec * 8]) = init1;
    __syncthreads();

    int cur = 0;
#pragma unroll 1
    for (int c = 0; c < kChunks; ++c) {
      const int next = cur ^ 1;
      uint4 np0, np1;
      if (c + 1 < kChunks) {
        const int nk = (c + 1) * kChunkK;
        np0 = __ldcs(reinterpret_cast<const uint4*>(w_ptr0 + nk));
        np1 = __ldcs(reinterpret_cast<const uint4*>(w_ptr1 + nk));
      }
      const int gk = c * kChunkK + warp * 16;
      uint4 a0 = make_uint4(0, 0, 0, 0);
      uint4 a1 = make_uint4(0, 0, 0, 0);
      if (active) {
        a0 = __ldg(reinterpret_cast<const uint4*>(a_row + gk));
        a1 = __ldg(reinterpret_cast<const uint4*>(a_row + gk + 8));
      }
      const uint4 b0 =
          *reinterpret_cast<const uint4*>(&s_w[cur][col_local][warp * 16]);
      const uint4 b1 =
          *reinterpret_cast<const uint4*>(&s_w[cur][col_local][warp * 16 + 8]);
      MMA(accum, a0.x, a0.y, b0.x, b0.y);
      MMA(accum, a0.z, a0.w, b0.z, b0.w);
      MMA(accum, a1.x, a1.y, b1.x, b1.y);
      MMA(accum, a1.z, a1.w, b1.z, b1.w);
      if (c + 1 < kChunks) {
        *reinterpret_cast<uint4*>(&s_w[next][ld_r0][ld_vec * 8]) = np0;
        *reinterpret_cast<uint4*>(&s_w[next][ld_r0 + 16][ld_vec * 8]) = np1;
        __syncthreads();
      }
      cur = next;
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
      const int c =
          qp * 8 + (i & 1) + (((lane >> 1) & 1) << 1) + ((i >> 2) << 2);
      s_part[warp][r * 32 + c] = accum[i];
    }
    __syncthreads();
    for (int e = tid; e < 256; e += 128) {
      const int r = e >> 5;
      if (r < rows && certified[r] == 0) {
        const float sum =
            s_part[0][e] + s_part[1][e] + s_part[2][e] + s_part[3][e];
        scores[static_cast<int64_t>(r) * vocab + base_col + (e & 31)] =
            __float2half_rn(sum);
      }
    }
    __syncthreads();
  }
}

}  // namespace

void sm70_fp16_masked_head_out(torch::Tensor scores, torch::Tensor input,
                               torch::Tensor weight, torch::Tensor certified,
                               bool tiled_multirow) {
  TORCH_CHECK(scores.is_cuda() && input.is_cuda() && weight.is_cuda() &&
              certified.is_cuda());
  const int64_t width = input.size(1);
  TORCH_CHECK(input.dim() == 2 && input.size(0) >= 1 &&
              (width == 2048 || width == 2560 || width == 5120));
  TORCH_CHECK(weight.dim() == 2 && weight.size(1) == width &&
              weight.size(0) > 0 && weight.size(0) % 32 == 0);
  const int64_t vocab = weight.size(0);
  TORCH_CHECK(scores.dim() == 2 && scores.size(0) == input.size(0) &&
              scores.size(1) == vocab);
  TORCH_CHECK(certified.dim() == 1 && certified.numel() == input.size(0));
  TORCH_CHECK(
      input.scalar_type() == at::kHalf && weight.scalar_type() == at::kHalf &&
      scores.scalar_type() == at::kHalf && certified.scalar_type() == at::kInt);
  TORCH_CHECK(input.is_contiguous() && weight.is_contiguous() &&
              scores.is_contiguous() && certified.is_contiguous());
  TORCH_CHECK(input.device() == weight.device() &&
              input.device() == scores.device() &&
              input.device() == certified.device());
  const at::cuda::OptionalCUDAGuard guard(device_of(input));
  const auto* properties = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(properties->major == 7 && properties->minor == 0);
  if (!tiled_multirow && input.size(0) > 8) {
    auto dense = at::mm(input, weight.t());
    at::where_out(scores, certified.eq(0).unsqueeze(1), dense, scores);
    return;
  }
  const int64_t row_tiles = (input.size(0) + 7) / 8;
  TORCH_CHECK(row_tiles <= properties->maxGridSize[0]);
  TORCH_CHECK(vocab / 32 <= properties->maxGridSize[1]);
  auto kernel =
      width == 2048
          ? fp16_masked_head_coalesced_sm70_kernel<2048>
          : (width == 2560 ? fp16_masked_head_coalesced_sm70_kernel<2560>
                           : fp16_masked_head_coalesced_sm70_kernel<5120>);
  const int64_t grid_y = std::min<int64_t>(vocab / 32, 160);
  kernel<<<dim3(row_tiles, grid_y), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<half*>(scores.data_ptr()),
      reinterpret_cast<const half*>(input.data_ptr()),
      reinterpret_cast<const half*>(weight.data_ptr()),
      certified.data_ptr<int>(), input.size(0), vocab);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace dflash_ew {

namespace {
}  // namespace

__device__ __forceinline__ float bf16_rne(float v) {
  const uint32_t bits = __float_as_uint(v);
  const uint32_t rounded = (bits + 0x7FFFu + ((bits >> 16) & 1u)) & 0xFFFF0000u;
  return __uint_as_float(rounded);
}

__device__ __forceinline__ void unpack_u4_to_f8(uint4 u, float f[8]) {
  const half2 h0 = *reinterpret_cast<const half2*>(&u.x);
  const half2 h1 = *reinterpret_cast<const half2*>(&u.y);
  const half2 h2 = *reinterpret_cast<const half2*>(&u.z);
  const half2 h3 = *reinterpret_cast<const half2*>(&u.w);
  const float2 f0 = __half22float2(h0);
  const float2 f1 = __half22float2(h1);
  const float2 f2 = __half22float2(h2);
  const float2 f3 = __half22float2(h3);
  f[0] = f0.x;
  f[1] = f0.y;
  f[2] = f1.x;
  f[3] = f1.y;
  f[4] = f2.x;
  f[5] = f2.y;
  f[6] = f3.x;
  f[7] = f3.y;
}

__device__ __forceinline__ uint4 pack_f8_to_u4(const float f[8]) {
  uint4 u;
  const half2 h0 = __floats2half2_rn(f[0], f[1]);
  const half2 h1 = __floats2half2_rn(f[2], f[3]);
  const half2 h2 = __floats2half2_rn(f[4], f[5]);
  const half2 h3 = __floats2half2_rn(f[6], f[7]);
  u.x = *reinterpret_cast<const uint32_t*>(&h0);
  u.y = *reinterpret_cast<const uint32_t*>(&h1);
  u.z = *reinterpret_cast<const uint32_t*>(&h2);
  u.w = *reinterpret_cast<const uint32_t*>(&h3);
  return u;
}

template <bool HasResidual, bool ResIsFp32, int MaxVecs>
__global__ void __launch_bounds__(256, 4)
    dflash_rmsnorm_sm70_kernel(half* __restrict__ output,
                               float* __restrict__ residual_output,
                               const half* __restrict__ x,
                               const void* __restrict__ residual,
                               const half* __restrict__ weight, int n_cols,
                               float eps, float residual_scale) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_vec = n_cols >> 3;

  const uint4* x_row =
      reinterpret_cast<const uint4*>(x + static_cast<int64_t>(row) * n_cols);
  uint4* out_row =
      reinterpret_cast<uint4*>(output + static_cast<int64_t>(row) * n_cols);
  const uint4* w_vec = reinterpret_cast<const uint4*>(weight);

  float vals[MaxVecs][8];
  float sq = 0.0f;

#pragma unroll
  for (int v = 0; v < MaxVecs; ++v) {
    const int idx = tid + v * 256;
    if (idx < n_vec) {
      unpack_u4_to_f8(__ldg(x_row + idx), vals[v]);
      if constexpr (HasResidual) {
        float4* ro_f4 = reinterpret_cast<float4*>(
            residual_output + static_cast<int64_t>(row) * n_cols);
        if constexpr (ResIsFp32) {
          const float4* r_f4 = reinterpret_cast<const float4*>(
              static_cast<const float*>(residual) +
              static_cast<int64_t>(row) * n_cols);
          const float4 r0 = __ldg(r_f4 + idx * 2);
          const float4 r1 = __ldg(r_f4 + idx * 2 + 1);
          vals[v][0] = bf16_rne(vals[v][0] * residual_scale + r0.x);
          vals[v][1] = bf16_rne(vals[v][1] * residual_scale + r0.y);
          vals[v][2] = bf16_rne(vals[v][2] * residual_scale + r0.z);
          vals[v][3] = bf16_rne(vals[v][3] * residual_scale + r0.w);
          vals[v][4] = bf16_rne(vals[v][4] * residual_scale + r1.x);
          vals[v][5] = bf16_rne(vals[v][5] * residual_scale + r1.y);
          vals[v][6] = bf16_rne(vals[v][6] * residual_scale + r1.z);
          vals[v][7] = bf16_rne(vals[v][7] * residual_scale + r1.w);
        } else {
          const uint4* r_u4 = reinterpret_cast<const uint4*>(
              static_cast<const half*>(residual) +
              static_cast<int64_t>(row) * n_cols);
          float rf[8];
          unpack_u4_to_f8(__ldg(r_u4 + idx), rf);
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            vals[v][i] = bf16_rne(vals[v][i] * residual_scale + rf[i]);
          }
        }
        ro_f4[idx * 2] =
            make_float4(vals[v][0], vals[v][1], vals[v][2], vals[v][3]);
        ro_f4[idx * 2 + 1] =
            make_float4(vals[v][4], vals[v][5], vals[v][6], vals[v][7]);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        sq += vals[v][i] * vals[v][i];
      }
    }
  }

#pragma unroll
  for (int s = 16; s > 0; s >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, s);
  }
  __shared__ float s_sq[8];
  if (lane == 0) s_sq[warp] = sq;
  __syncthreads();

  float total_sq = s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3] + s_sq[4] + s_sq[5] +
                   s_sq[6] + s_sq[7];
  const float inv_rms = rsqrtf(total_sq / static_cast<float>(n_cols) + eps);

#pragma unroll
  for (int v = 0; v < MaxVecs; ++v) {
    const int idx = tid + v * 256;
    if (idx < n_vec) {
      float wf[8], of[8];
      unpack_u4_to_f8(__ldg(w_vec + idx), wf);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float w_r = bf16_rne(wf[i]);
        of[i] = bf16_rne((vals[v][i] * inv_rms) * w_r);
      }
      out_row[idx] = pack_f8_to_u4(of);
    }
  }
}

void sm70_dflash_rmsnorm_out(torch::Tensor output,
                             torch::Tensor residual_output, torch::Tensor x,
                             torch::Tensor residual, torch::Tensor weight,
                             double eps, double residual_scale,
                             bool has_residual) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int n_cols = static_cast<int>(weight.size(0));
  const int n_rows = static_cast<int>(x.numel() / n_cols);
  if (n_rows == 0) return;
  TORCH_CHECK(n_cols % 8 == 0 && n_cols <= 6144 &&
                  x.scalar_type() == at::kHalf &&
                  output.scalar_type() == at::kHalf &&
                  weight.scalar_type() == at::kHalf,
              "sm70_dflash_rmsnorm_out shape/dtype check failed");
  auto st = at::cuda::getCurrentCUDAStream();
  const float eps_f = static_cast<float>(eps);
  const float rs_f = static_cast<float>(residual_scale);
  half* out_p = reinterpret_cast<half*>(output.data_ptr());
  float* ro_p = has_residual ? residual_output.data_ptr<float>() : nullptr;
  const half* x_p = reinterpret_cast<const half*>(x.data_ptr());
  const void* r_p = has_residual ? residual.data_ptr() : nullptr;
  const half* w_p = reinterpret_cast<const half*>(weight.data_ptr());
  const bool res_fp32 = has_residual && (residual.scalar_type() == at::kFloat);

#define LAUNCH_RMS(HR, RF, MV)                                    \
  dflash_rmsnorm_sm70_kernel<HR, RF, MV><<<n_rows, 256, 0, st>>>( \
      out_p, ro_p, x_p, r_p, w_p, n_cols, eps_f, rs_f)

  if (n_cols <= 2048) {
    if (!has_residual) {
      LAUNCH_RMS(false, false, 1);
    } else if (res_fp32) {
      LAUNCH_RMS(true, true, 1);
    } else {
      LAUNCH_RMS(true, false, 1);
    }
  } else {
    if (!has_residual) {
      LAUNCH_RMS(false, false, 3);
    } else if (res_fp32) {
      LAUNCH_RMS(true, true, 3);
    } else {
      LAUNCH_RMS(true, false, 3);
    }
  }
#undef LAUNCH_RMS
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int MaxVecs>
__global__ void __launch_bounds__(512, 2)
    dflash_silu_and_mul_sm70_kernel(half* __restrict__ output,
                                    float* __restrict__ output_scales,
                                    const half* __restrict__ gate_up,
                                    int n_cols, float gate_up_scale) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_vec = n_cols >> 3;

  const uint4* g_row = reinterpret_cast<const uint4*>(
      gate_up + static_cast<int64_t>(row) * (2 * n_cols));
  const uint4* u_row = reinterpret_cast<const uint4*>(
      gate_up + static_cast<int64_t>(row) * (2 * n_cols) + n_cols);
  uint4* out_row =
      reinterpret_cast<uint4*>(output + static_cast<int64_t>(row) * n_cols);

  float buf[MaxVecs][8];
  float max_abs = 0.0f;

#pragma unroll
  for (int v = 0; v < MaxVecs; ++v) {
    const int idx = tid + v * 512;
    if (idx < n_vec) {
      float gf[8], uf[8];
      unpack_u4_to_f8(__ldg(g_row + idx), gf);
      unpack_u4_to_f8(__ldg(u_row + idx), uf);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float g = bf16_rne(gf[i] * gate_up_scale);
        const float u = bf16_rne(uf[i] * gate_up_scale);
        const float act = bf16_rne(g * __frcp_rn(1.0f + __expf(-g)));
        const float o = bf16_rne(act * u);
        buf[v][i] = o;
        max_abs = fmaxf(max_abs, fabsf(o));
      }
    }
  }

#pragma unroll
  for (int s = 16; s > 0; s >>= 1) {
    max_abs = fmaxf(max_abs, __shfl_xor_sync(0xffffffffu, max_abs, s));
  }
  __shared__ float s_max[16];
  if (lane == 0) s_max[warp] = max_abs;
  __syncthreads();

  float row_max = s_max[0];
#pragma unroll
  for (int w = 1; w < 16; ++w) row_max = fmaxf(row_max, s_max[w]);
  const float raw_scale = fmaxf(row_max * (1.0f / 32752.0f), 1.0f);
  const float out_scale = exp2f(ceilf(log2f(raw_scale)));
  const float inv_scale = 1.0f / out_scale;
  if (tid == 0) output_scales[row] = out_scale;

#pragma unroll
  for (int v = 0; v < MaxVecs; ++v) {
    const int idx = tid + v * 512;
    if (idx < n_vec) {
      float of[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        of[i] = buf[v][i] * inv_scale;
      }
      out_row[idx] = pack_f8_to_u4(of);
    }
  }
}

// Narrow-width uint2 (4 halves/thread) SiLU-and-mul kernel for n_cols <= 2048:
// halves serial expf+frcp+bf16_rne latency per thread, eliminates idle warps
// (e.g. 384 threads for n_cols=1536 vs 512 with 320 idle threads), and uses
// exact IEEE-754 integer next-pow2 for out_scale / inv_scale (bit-exact).
template <int Threads>
__global__ void dflash_silu_and_mul_u2_sm70_kernel(
    half* __restrict__ output, float* __restrict__ output_scales,
    const half* __restrict__ gate_up, int n_cols, float gate_up_scale) {
  constexpr int Warps = Threads / 32;
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_vec = n_cols >> 2;

  const uint2* g_row = reinterpret_cast<const uint2*>(
      gate_up + static_cast<int64_t>(row) * (2 * n_cols));
  const uint2* u_row = reinterpret_cast<const uint2*>(
      gate_up + static_cast<int64_t>(row) * (2 * n_cols) + n_cols);
  uint2* out_row =
      reinterpret_cast<uint2*>(output + static_cast<int64_t>(row) * n_cols);

  float buf[4];
  float max_abs = 0.0f;
  if (tid < n_vec) {
    const uint2 gv = __ldg(g_row + tid);
    const uint2 uv = __ldg(u_row + tid);
    const float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&gv.x));
    const float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&gv.y));
    const float2 u0 = __half22float2(*reinterpret_cast<const half2*>(&uv.x));
    const float2 u1 = __half22float2(*reinterpret_cast<const half2*>(&uv.y));
    const float gf[4] = {g0.x, g0.y, g1.x, g1.y};
    const float uf[4] = {u0.x, u0.y, u1.x, u1.y};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float g = bf16_rne(gf[i] * gate_up_scale);
      const float u = bf16_rne(uf[i] * gate_up_scale);
      const float act = bf16_rne(g * __frcp_rn(1.0f + __expf(-g)));
      const float o = bf16_rne(act * u);
      buf[i] = o;
      max_abs = fmaxf(max_abs, fabsf(o));
    }
  }

#pragma unroll
  for (int s = 16; s > 0; s >>= 1) {
    max_abs = fmaxf(max_abs, __shfl_xor_sync(0xffffffffu, max_abs, s));
  }
  __shared__ float s_max[Warps];
  if (lane == 0) s_max[warp] = max_abs;
  __syncthreads();

  float row_max = s_max[0];
#pragma unroll
  for (int w = 1; w < Warps; ++w) row_max = fmaxf(row_max, s_max[w]);
  const float raw_scale = fmaxf(row_max * (1.0f / 32752.0f), 1.0f);
  const uint32_t bits = __float_as_uint(raw_scale);
  float out_scale, inv_scale;
  if (__builtin_expect(bits < 0x7e800000u, 1)) {
    const uint32_t pow2_bits = (bits + 0x007fffffu) & 0xff800000u;
    out_scale = __uint_as_float(pow2_bits);
    inv_scale = __uint_as_float(0x7f000000u - pow2_bits);
  } else {
    out_scale = exp2f(ceilf(log2f(raw_scale)));
    inv_scale = 1.0f / out_scale;
  }
  if (tid == 0) output_scales[row] = out_scale;

  if (tid < n_vec) {
    uint2 u;
    const half2 h0 = __floats2half2_rn(buf[0] * inv_scale, buf[1] * inv_scale);
    const half2 h1 = __floats2half2_rn(buf[2] * inv_scale, buf[3] * inv_scale);
    u.x = *reinterpret_cast<const uint32_t*>(&h0);
    u.y = *reinterpret_cast<const uint32_t*>(&h1);
    out_row[tid] = u;
  }
}

void sm70_dflash_silu_and_mul_out(torch::Tensor output,
                                  torch::Tensor output_scales,
                                  torch::Tensor gate_up, double gate_up_scale) {
  const c10::cuda::CUDAGuard guard(gate_up.device());
  const int n_cols = static_cast<int>(gate_up.size(-1) / 2);
  const int n_rows = static_cast<int>(gate_up.numel() / (2 * n_cols));
  if (n_rows == 0) return;
  TORCH_CHECK(n_cols % 8 == 0 && n_cols <= 8192 &&
                  gate_up.scalar_type() == at::kHalf &&
                  output.scalar_type() == at::kHalf &&
                  output_scales.scalar_type() == at::kFloat,
              "sm70_dflash_silu_and_mul_out check failed");
  auto st = at::cuda::getCurrentCUDAStream();
  const float sc = static_cast<float>(gate_up_scale);
  half* out_p = reinterpret_cast<half*>(output.data_ptr());
  float* os_p = output_scales.data_ptr<float>();
  const half* gu_p = reinterpret_cast<const half*>(gate_up.data_ptr());
  if (n_cols <= 1536) {
    dflash_silu_and_mul_u2_sm70_kernel<384>
        <<<n_rows, 384, 0, st>>>(out_p, os_p, gu_p, n_cols, sc);
  } else if (n_cols <= 2048) {
    dflash_silu_and_mul_u2_sm70_kernel<512>
        <<<n_rows, 512, 0, st>>>(out_p, os_p, gu_p, n_cols, sc);
  } else if (n_cols <= 4096) {
    dflash_silu_and_mul_sm70_kernel<1>
        <<<n_rows, 512, 0, st>>>(out_p, os_p, gu_p, n_cols, sc);
  } else {
    dflash_silu_and_mul_sm70_kernel<2>
        <<<n_rows, 512, 0, st>>>(out_p, os_p, gu_p, n_cols, sc);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Fused paired gate+up WMMA m16n16k16 + BF16-RNE SwiGLU into L2-resident
// unscaled_fp32 [m, inter] for 9 <= m <= 64 (STACK: 0, reuses s_a across gate &
// up, eliminates intermediate [m, 2*inter] FP16 HBM round-trip).
template <int TileI, bool HasInputScale>
__global__ void __launch_bounds__(128, 4)
    dflash2_wmma_gate_up_unscaled_sm70_kernel(float* __restrict__ unscaled_out,
                                              const half* __restrict__ x,
                                              const half* __restrict__ w_gu,
                                              int m, int inter, int k,
                                              float inv_input_scale,
                                              float gate_up_scale) {
  static_assert(TileI == 16 || TileI == 32);
  constexpr int kChunkK = (TileI == 16) ? 64 : 32;
  constexpr int kLd = kChunkK + 8;
  constexpr size_t kLoopBytes = (16 + 2 * TileI) * kLd * sizeof(half);
  constexpr size_t kEpiBytes = 2 * 4 * 256 * sizeof(float);  // 8192 B
  constexpr size_t kSmemBytes =
      (kLoopBytes > kEpiBytes) ? kLoopBytes : kEpiBytes;
  alignas(16) __shared__ unsigned char raw_smem[kSmemBytes];
  half* const s_a = reinterpret_cast<half*>(raw_smem);
  half* const s_bg = s_a + 16 * kLd;
  half* const s_bu = s_bg + TileI * kLd;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int m_base = static_cast<int>(blockIdx.x) * 16;
  const int n_base = static_cast<int>(blockIdx.y) * TileI;
  const half* const w_gate = w_gu;
  const half* const w_up = w_gu + static_cast<size_t>(inter) * k;

  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc_g;
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc_u;
  nvcuda::wmma::fill_fragment(acc_g, 0.0f);
  nvcuda::wmma::fill_fragment(acc_u, 0.0f);

  for (int kb = 0; kb < k; kb += kChunkK) {
    if constexpr (TileI == 16) {
      const int r = tid >> 3;  // 0..15
      const int c8 = tid & 7;  // 0..7 (8x8 = 64 halves)
      const int gm = m_base + r;
      uint4 av = make_uint4(0, 0, 0, 0);
      if (gm < m) {
        av = __ldg(reinterpret_cast<const uint4*>(
            x + static_cast<size_t>(gm) * k + kb + c8 * 8));
        if constexpr (HasInputScale) av = wmma_scale_u4(av, inv_input_scale);
      }
      *reinterpret_cast<uint4*>(s_a + r * kLd + c8 * 8) = av;
      const size_t w_off = static_cast<size_t>(n_base + r) * k + kb + c8 * 8;
      *reinterpret_cast<uint4*>(s_bg + r * kLd + c8 * 8) =
          __ldcs(reinterpret_cast<const uint4*>(w_gate + w_off));
      *reinterpret_cast<uint4*>(s_bu + r * kLd + c8 * 8) =
          __ldcs(reinterpret_cast<const uint4*>(w_up + w_off));
    } else {
      if (tid < 64) {
        const int r = tid >> 2;
        const int c4 = tid & 3;
        const int gm = m_base + r;
        uint4 av = make_uint4(0, 0, 0, 0);
        if (gm < m) {
          av = __ldg(reinterpret_cast<const uint4*>(
              x + static_cast<size_t>(gm) * k + kb + c4 * 8));
          if constexpr (HasInputScale) av = wmma_scale_u4(av, inv_input_scale);
        }
        *reinterpret_cast<uint4*>(s_a + r * kLd + c4 * 8) = av;
      }
      const int br = tid >> 2;  // 0..31
      const int bc4 = tid & 3;  // 0..3
      const size_t w_off = static_cast<size_t>(n_base + br) * k + kb + bc4 * 8;
      *reinterpret_cast<uint4*>(s_bg + br * kLd + bc4 * 8) =
          __ldcs(reinterpret_cast<const uint4*>(w_gate + w_off));
      *reinterpret_cast<uint4*>(s_bu + br * kLd + bc4 * 8) =
          __ldcs(reinterpret_cast<const uint4*>(w_up + w_off));
    }
    __syncthreads();

    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half,
                           nvcuda::wmma::row_major>
        fa;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, half,
                           nvcuda::wmma::col_major>
        fbg, fbu;
    if constexpr (TileI == 16) {
      nvcuda::wmma::load_matrix_sync(fa, s_a + warp * 16, kLd);
      nvcuda::wmma::load_matrix_sync(fbg, s_bg + warp * 16, kLd);
      nvcuda::wmma::load_matrix_sync(fbu, s_bu + warp * 16, kLd);
    } else {
      const int w_n = warp & 1;
      const int w_k = warp >> 1;
      nvcuda::wmma::load_matrix_sync(fa, s_a + w_k * 16, kLd);
      nvcuda::wmma::load_matrix_sync(fbg, s_bg + (w_n * 16) * kLd + w_k * 16,
                                     kLd);
      nvcuda::wmma::load_matrix_sync(fbu, s_bu + (w_n * 16) * kLd + w_k * 16,
                                     kLd);
    }
    nvcuda::wmma::mma_sync(acc_g, fa, fbg, acc_g);
    nvcuda::wmma::mma_sync(acc_u, fa, fbu, acc_u);
    __syncthreads();
  }

  float* const s_cg = reinterpret_cast<float*>(raw_smem);
  float* const s_cu = s_cg + 1024;
  auto swiglu_bf16 = [&](float g_sum, float u_sum) -> float {
    const float gf = __half2float(__float2half_rn(g_sum));
    const float uf = __half2float(__float2half_rn(u_sum));
    const float g = bf16_rne(gf * gate_up_scale);
    const float u = bf16_rne(uf * gate_up_scale);
    const float act = bf16_rne(g * __frcp_rn(1.0f + __expf(-g)));
    return bf16_rne(act * u);
  };

  if constexpr (TileI == 16) {
    nvcuda::wmma::store_matrix_sync(s_cg + warp * 256, acc_g, 16,
                                    nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(s_cu + warp * 256, acc_u, 16,
                                    nvcuda::wmma::mem_row_major);
    __syncthreads();
    if (tid < 64) {
      const int r = tid >> 2;
      const int gm = m_base + r;
      if (gm < m) {
        const int c4 = (tid & 3) * 4;
        const int idx = r * 16 + c4;
        float out4[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float gs = s_cg[idx + i] + s_cg[256 + idx + i] +
                           s_cg[512 + idx + i] + s_cg[768 + idx + i];
          const float us = s_cu[idx + i] + s_cu[256 + idx + i] +
                           s_cu[512 + idx + i] + s_cu[768 + idx + i];
          out4[i] = swiglu_bf16(gs, us);
        }
        *reinterpret_cast<float4*>(
            unscaled_out + static_cast<size_t>(gm) * inter + n_base + c4) =
            make_float4(out4[0], out4[1], out4[2], out4[3]);
      }
    }
  } else {
    const int w_n = warp & 1;
    const int w_k = warp >> 1;
    nvcuda::wmma::store_matrix_sync(s_cg + w_k * 512 + w_n * 16, acc_g, 32,
                                    nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(s_cu + w_k * 512 + w_n * 16, acc_u, 32,
                                    nvcuda::wmma::mem_row_major);
    __syncthreads();
    const int r = tid >> 3;
    const int gm = m_base + r;
    if (gm < m) {
      const int c4 = (tid & 7) * 4;
      const int idx = r * 32 + c4;
      float out4[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float gs = s_cg[idx + i] + s_cg[512 + idx + i];
        const float us = s_cu[idx + i] + s_cu[512 + idx + i];
        out4[i] = swiglu_bf16(gs, us);
      }
      *reinterpret_cast<float4*>(
          unscaled_out + static_cast<size_t>(gm) * inter + n_base + c4) =
          make_float4(out4[0], out4[1], out4[2], out4[3]);
    }
  }
}

template <int MaxVecs>
__global__ void __launch_bounds__(256, 4)
    dflash2_row_max_scale_sm70_kernel(half* __restrict__ output,
                                      float* __restrict__ output_scales,
                                      const float* __restrict__ unscaled,
                                      int n_cols) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_vec = n_cols >> 3;  // 8 floats per vec
  const float4* in_f4 = reinterpret_cast<const float4*>(
      unscaled + static_cast<size_t>(row) * n_cols);
  uint4* out_u4 =
      reinterpret_cast<uint4*>(output + static_cast<size_t>(row) * n_cols);

  float buf[MaxVecs][8];
  float max_abs = 0.0f;
#pragma unroll
  for (int v = 0; v < MaxVecs; ++v) {
    const int idx = tid + v * 256;
    if (idx < n_vec) {
      const float4 f0 = __ldg(in_f4 + idx * 2);
      const float4 f1 = __ldg(in_f4 + idx * 2 + 1);
      buf[v][0] = f0.x;
      buf[v][1] = f0.y;
      buf[v][2] = f0.z;
      buf[v][3] = f0.w;
      buf[v][4] = f1.x;
      buf[v][5] = f1.y;
      buf[v][6] = f1.z;
      buf[v][7] = f1.w;
#pragma unroll
      for (int i = 0; i < 8; ++i) max_abs = fmaxf(max_abs, fabsf(buf[v][i]));
    }
  }
#pragma unroll
  for (int s = 16; s > 0; s >>= 1) {
    max_abs = fmaxf(max_abs, __shfl_xor_sync(0xffffffffu, max_abs, s));
  }
  __shared__ float s_max[8];
  if (lane == 0) s_max[warp] = max_abs;
  __syncthreads();

  float row_max = s_max[0];
#pragma unroll
  for (int w = 1; w < 8; ++w) row_max = fmaxf(row_max, s_max[w]);
  const float raw_scale = fmaxf(row_max * (1.0f / 32752.0f), 1.0f);
  const uint32_t bits = __float_as_uint(raw_scale);
  float out_scale, inv_scale;
  if (__builtin_expect(bits < 0x7e800000u, 1)) {
    const uint32_t pow2_bits = (bits + 0x007fffffu) & 0xff800000u;
    out_scale = __uint_as_float(pow2_bits);
    inv_scale = __uint_as_float(0x7f000000u - pow2_bits);
  } else {
    out_scale = exp2f(ceilf(log2f(raw_scale)));
    inv_scale = 1.0f / out_scale;
  }
  if (tid == 0) output_scales[row] = out_scale;

#pragma unroll
  for (int v = 0; v < MaxVecs; ++v) {
    const int idx = tid + v * 256;
    if (idx < n_vec) {
      float sf[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) sf[i] = buf[v][i] * inv_scale;
      out_u4[idx] = pack_f8_to_u4(sf);
    }
  }
}

// ---------------------------------------------------------------------------
// U4-1: raw PTX mma.sync.aligned.m8n8k4 gate_up + SwiGLU kernel for sm_70
// (V100), 17 <= m <= 64.
//
//   * One pass over gate_up_weight for every m <= 64.  The upstream wmma
//     kernel re-reads the whole 12.6 MB weight matrix once per 16-row tile
//     (4 tiles at m = 64 -> 50.3 MB of HBM traffic per launch).
//   * Native Volta HMMA.884 tiles (8 rows x 32 cols per warp instruction)
//     instead of the wmma 16x16x16 path (4x fewer MMA instructions).
//   * Tile: 64 rows x 32 output columns per CTA, 16 warps
//     (4 row groups x 2 n groups x 2 k splits), K chunked by 64.
//   * The SwiGLU rounding is bit-identical to the upstream kernel
//     (FP16 round of both sums, then BF16-RNE gate/up/act/product).
// ---------------------------------------------------------------------------
__device__ __forceinline__ int u41_rowA(int lane) {
  return (lane & 3) + ((lane & 16) ? 4 : 0);
}
__device__ __forceinline__ int u41_quad(int lane) { return (lane >> 2) & 3; }
// Lane that owns the B column with the given label (SMEM row = lane, so the
// global->SMEM copy needs the inverse permutation).
__device__ __forceinline__ int u41_lane_of_label(int lbl) {
  // labels 0..3 -> lanes 0..3 ; 4..7 -> 16..19 ; 8..11 -> 4..7 ;
  // 12..15 -> 20..23 ; 16..19 -> 8..11 ; 20..23 -> 24..27 ;
  // 24..27 -> 12..15 ; 28..31 -> 28..31
  static const int kMap[32] = {0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7,
                               20, 21, 22, 23, 8, 9, 10, 11, 24, 25, 26, 27,
                               12, 13, 14, 15, 28, 29, 30, 31};
  return kMap[lbl];
}

__device__ __forceinline__ float u41_swiglu_bf16(float g_sum, float u_sum,
                                                 float gate_up_scale) {
  const float gf = __half2float(__float2half_rn(g_sum));
  const float uf = __half2float(__float2half_rn(u_sum));
  const float g = bf16_rne(gf * gate_up_scale);
  const float u = bf16_rne(uf * gate_up_scale);
  const float act = bf16_rne(g * __frcp_rn(1.0f + __expf(-g)));
  return bf16_rne(act * u);
}

// M_TILE rows x TILE_N output columns per CTA, single weight pass.
// Warp grid: (M_TILE/R) row groups x (TILE_N/16) n groups x KS k splits.
// Each warp: R rows x 1 n group (32 B columns) x K/KS.
template <int M_TILE, int TILE_N, int R, int KS, int KC, bool HIS>
__global__ void __launch_bounds__(((M_TILE / R) * (TILE_N / 16) * KS) * 32, 2)
    dflash2_mma_gate_up_unscaled_sm70_kernel(float* __restrict__ unscaled_out,
                                             const half* __restrict__ x,
                                             const half* __restrict__ w_gu,
                                             int m, int inter, int k,
                                             float inv_input_scale,
                                             float gate_up_scale) {
  constexpr int MGRP = M_TILE / R;
  constexpr int NGRP = TILE_N / 16;
  constexpr int WARPS = MGRP * NGRP * KS;
  constexpr int NTHREADS = WARPS * 32;
  constexpr int MT = R / 8;
  constexpr int kLd = KC + 24;
  constexpr int KGW = KC / (16 * KS);
  constexpr int KVEC = KC / KS;
  constexpr int BK = NGRP * 32;
  constexpr size_t kLoopBytes =
      (size_t)2 * (M_TILE + BK) * kLd * sizeof(half);
  constexpr size_t kEpiBytes =
      (size_t)2 * KS * M_TILE * TILE_N * sizeof(float);
  constexpr size_t kSmemBytes =
      (kLoopBytes > kEpiBytes) ? kLoopBytes : kEpiBytes;
  __shared__ __align__(16) unsigned char raw_smem[kSmemBytes];
  half* const s_a = reinterpret_cast<half*>(raw_smem);
  half* const s_b = s_a + 2 * M_TILE * kLd;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int mg = warp % MGRP;
  const int nw = (warp / MGRP) % NGRP;
  const int ks = warp / (MGRP * NGRP);
  const int n_base = static_cast<int>(blockIdx.x) * TILE_N;
  const int rowA = u41_rowA(lane);
  const int quad = u41_quad(lane);

  float acc[MT][8];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[mt][i] = 0.0f;

  constexpr int AVECS = KC / 8;
  constexpr int aIters = (M_TILE * AVECS + NTHREADS - 1) / NTHREADS;
  constexpr int bIters = (BK * AVECS + NTHREADS - 1) / NTHREADS;
  uint4 a_reg[aIters];
  uint4 b_reg[bIters];

  const half* const w_gate = w_gu;
  const half* const w_up = w_gu + static_cast<size_t>(inter) * k;

  auto load_regs = [&](int chunk) {
    const int kb = chunk * KC;
#pragma unroll
    for (int it = 0; it < aIters; ++it) {
      const int idx = tid + it * NTHREADS;
      uint4 av = make_uint4(0, 0, 0, 0);
      if (idx < M_TILE * AVECS) {
        const int arow = idx / AVECS;
        const int aoff = (idx % AVECS) * 8;
        if (arow < m) {
          av = __ldg(reinterpret_cast<const uint4*>(
              x + static_cast<size_t>(arow) * k + kb + aoff));
          if constexpr (HIS) av = wmma_scale_u4(av, inv_input_scale);
        }
      }
      a_reg[it] = av;
    }
#pragma unroll
    for (int it = 0; it < bIters; ++it) {
      const int idx = tid + it * NTHREADS;
      uint4 bv = make_uint4(0, 0, 0, 0);
      if (idx < BK * AVECS) {
        const int brow = idx / AVECS;
        const int boff = (idx % AVECS) * 8;
        const int ng = brow >> 5;
        const int c = brow & 31;
        if (c < 16) {
          bv = __ldcs(reinterpret_cast<const uint4*>(
              w_gate + static_cast<size_t>(n_base + ng * 16 + c) * k + kb +
              boff));
        } else {
          bv = __ldcs(reinterpret_cast<const uint4*>(
              w_up + static_cast<size_t>(n_base + ng * 16 + c - 16) * k + kb +
              boff));
        }
      }
      b_reg[it] = bv;
    }
  };

  auto store_regs = [&](int buf) {
    half* const sa = s_a + buf * M_TILE * kLd;
    half* const sb = s_b + buf * BK * kLd;
#pragma unroll
    for (int it = 0; it < aIters; ++it) {
      const int idx = tid + it * NTHREADS;
      if (idx < M_TILE * AVECS) {
        const int arow = idx / AVECS;
        const int aoff = (idx % AVECS) * 8;
        *reinterpret_cast<uint4*>(sa + arow * kLd + aoff) = a_reg[it];
      }
    }
#pragma unroll
    for (int it = 0; it < bIters; ++it) {
      const int idx = tid + it * NTHREADS;
      if (idx < BK * AVECS) {
        const int brow = idx / AVECS;
        const int boff = (idx % AVECS) * 8;
        const int ng = brow >> 5;
        const int c = brow & 31;
        const int drow = ng * 32 + u41_lane_of_label(c);
        *reinterpret_cast<uint4*>(sb + drow * kLd + boff) = b_reg[it];
      }
    }
  };

  const int nchunks = (k + KC - 1) / KC;
  load_regs(0);
  for (int chunk = 0; chunk < nchunks; ++chunk) {
    const int buf = chunk & 1;
    store_regs(buf);
    __syncthreads();
    if (chunk + 1 < nchunks) load_regs(chunk + 1);

    const half* const aptr =
        s_a + buf * M_TILE * kLd + (mg * R + rowA) * kLd;
    const half* const bptr = s_b + buf * BK * kLd + (nw * 32 + lane) * kLd;
#pragma unroll
    for (int kg = 0; kg < KGW; ++kg) {
      const int k0 = ks * KVEC + kg * 16;
      const uint4 b01 = *reinterpret_cast<const uint4*>(bptr + k0);
      const uint4 b23 = *reinterpret_cast<const uint4*>(bptr + k0 + 8);
      const unsigned* b0 = reinterpret_cast<const unsigned*>(&b01);
      const unsigned* b1 = reinterpret_cast<const unsigned*>(&b23);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const uint4 a01 =
            *reinterpret_cast<const uint4*>(aptr + mt * 8 * kLd + k0);
        const uint4 a23 =
            *reinterpret_cast<const uint4*>(aptr + mt * 8 * kLd + k0 + 8);
        const unsigned* a0 = reinterpret_cast<const unsigned*>(&a01);
        const unsigned* a1 = reinterpret_cast<const unsigned*>(&a23);
        float* const ac = acc[mt];
        MMA(ac, a0[0], a0[1], b0[0], b0[1]);
        MMA(ac, a0[2], a0[3], b0[2], b0[3]);
        MMA(ac, a1[0], a1[1], b1[0], b1[1]);
        MMA(ac, a1[2], a1[3], b1[2], b1[3]);
      }
    }
  }

  // ---- epilogue: gate/up planes -> SwiGLU ----
  __syncthreads();
  float* const s_g = reinterpret_cast<float*>(raw_smem);
  float* const s_u = s_g + KS * M_TILE * TILE_N;
  constexpr int kPlane = M_TILE * TILE_N;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
      const int cl =
          8 * quad + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      const int c = (quad < 2) ? cl : cl - 16;
      const int gr = mg * R + mt * 8 + r;
      const int gc = nw * 16 + c;
      const float v = acc[mt][i];
      if (quad < 2) {
        s_g[ks * kPlane + gr * TILE_N + gc] = v;
      } else {
        s_u[ks * kPlane + gr * TILE_N + gc] = v;
      }
    }
  }
  __syncthreads();
  for (int idx = tid; idx < kPlane; idx += NTHREADS) {
    const int r = idx / TILE_N;
    const int c = idx % TILE_N;
    if (r >= m) continue;
    float g = 0.0f, u = 0.0f;
#pragma unroll
    for (int s = 0; s < KS; ++s) {
      g += s_g[s * kPlane + idx];
      u += s_u[s * kPlane + idx];
    }
    unscaled_out[static_cast<size_t>(r) * inter + n_base + c] =
        u41_swiglu_bf16(g, u, gate_up_scale);
  }
}

void sm70_dflash2_gate_up_silu_out(torch::Tensor output,
                                   torch::Tensor output_scales, torch::Tensor x,
                                   torch::Tensor gate_up_weight,
                                   double inv_input_scale,
                                   double gate_up_scale) {
  TORCH_CHECK(output.is_cuda() && output_scales.is_cuda() && x.is_cuda() &&
              gate_up_weight.is_cuda());
  TORCH_CHECK(output.scalar_type() == at::kHalf &&
              output_scales.scalar_type() == at::kFloat &&
              x.scalar_type() == at::kHalf &&
              gate_up_weight.scalar_type() == at::kHalf);
  TORCH_CHECK(output.is_contiguous() && output_scales.is_contiguous() &&
              x.is_contiguous() && gate_up_weight.is_contiguous());
  TORCH_CHECK(x.dim() == 2 && gate_up_weight.dim() == 2 && output.dim() == 2);
  const int m = static_cast<int>(x.size(0));
  const int k = static_cast<int>(x.size(1));
  const int two_inter = static_cast<int>(gate_up_weight.size(0));
  const int inter = two_inter / 2;
  if (m == 0) return;
  TORCH_CHECK((two_inter % 2 == 0) && gate_up_weight.size(1) == k &&
              output.size(0) == m && output.size(1) == inter &&
              output_scales.numel() == m && inter > 0 && (inter % 32 == 0) &&
              inter <= 8192);
  const c10::cuda::CUDAGuard guard(x.device());
  const auto* props = at::cuda::getCurrentDeviceProperties();
  if (m >= 1 && m <= 64 && props->major == 7 && props->minor == 0 &&
      (k % 64 == 0) && (reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(gate_up_weight.data_ptr()) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(output.data_ptr()) % 16 == 0)) {
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    auto unscaled = at::empty({m, inter}, x.options().dtype(at::kFloat));
    float* un_p = unscaled.data_ptr<float>();
    const half* x_p = reinterpret_cast<const half*>(x.data_ptr());
    const half* w_p = reinterpret_cast<const half*>(gate_up_weight.data_ptr());
    const float inv_sc = static_cast<float>(inv_input_scale);
    const float gu_sc = static_cast<float>(gate_up_scale);
    const bool has_in_sc = (inv_input_scale != 1.0);
    const int m_tiles = (m + 15) / 16;
    // One weight pass for 17 <= m <= 64 (avoids re-reading gate_up weights
    // once per 16-row tile).
    if (m > 16 && m <= 64 && (inter % 32 == 0) && (k % 64 == 0)) {
      if (has_in_sc) {
        dflash2_mma_gate_up_unscaled_sm70_kernel<64, 32, 16, 2, 64, true>
            <<<inter / 32, 512, 0, stream>>>(un_p, x_p, w_p, m, inter, k,
                                              inv_sc, gu_sc);
      } else {
        dflash2_mma_gate_up_unscaled_sm70_kernel<64, 32, 16, 2, 64, false>
            <<<inter / 32, 512, 0, stream>>>(un_p, x_p, w_p, m, inter, k,
                                              1.0f, gu_sc);
      }
    } else if (m <= 16) {
      const dim3 grid(m_tiles, inter / 16);
      if (has_in_sc) {
        dflash2_wmma_gate_up_unscaled_sm70_kernel<16, true>
            <<<grid, 128, 0, stream>>>(un_p, x_p, w_p, m, inter, k, inv_sc,
                                       gu_sc);
      } else {
        dflash2_wmma_gate_up_unscaled_sm70_kernel<16, false>
            <<<grid, 128, 0, stream>>>(un_p, x_p, w_p, m, inter, k, 1.0f,
                                       gu_sc);
      }
    } else {
      const dim3 grid(m_tiles, inter / 32);
      if (has_in_sc) {
        dflash2_wmma_gate_up_unscaled_sm70_kernel<32, true>
            <<<grid, 128, 0, stream>>>(un_p, x_p, w_p, m, inter, k, inv_sc,
                                       gu_sc);
      } else {
        dflash2_wmma_gate_up_unscaled_sm70_kernel<32, false>
            <<<grid, 128, 0, stream>>>(un_p, x_p, w_p, m, inter, k, 1.0f,
                                       gu_sc);
      }
    }
    half* out_p = reinterpret_cast<half*>(output.data_ptr());
    float* os_p = output_scales.data_ptr<float>();
    if (inter <= 2048) {
      dflash2_row_max_scale_sm70_kernel<1>
          <<<m, 256, 0, stream>>>(out_p, os_p, un_p, inter);
    } else if (inter <= 4096) {
      dflash2_row_max_scale_sm70_kernel<2>
          <<<m, 256, 0, stream>>>(out_p, os_p, un_p, inter);
    } else {
      dflash2_row_max_scale_sm70_kernel<4>
          <<<m, 256, 0, stream>>>(out_p, os_p, un_p, inter);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  auto inp =
      (inv_input_scale != 1.0) ? (x * static_cast<float>(inv_input_scale)) : x;
  auto gu = at::mm(inp, gate_up_weight.t());
  sm70_dflash_silu_and_mul_out(output, output_scales, gu, gate_up_scale);
}

__global__ void __launch_bounds__(256, 4)
    dflash_layered_rmsnorm_d128_kernel(half* __restrict__ output,
                                       const half* __restrict__ input,
                                       const half* __restrict__ weight,
                                       int n_rows, int rows_per_layer,
                                       float eps) {
  const int row = blockIdx.x * 16 + (threadIdx.x >> 4);
  if (row >= n_rows) return;
  const int hlane = threadIdx.x & 15;
  const int layer = row / rows_per_layer;

  const uint4 xv = __ldg(
      reinterpret_cast<const uint4*>(input + static_cast<int64_t>(row) * 128) +
      hlane);
  float xf[8];
  unpack_u4_to_f8(xv, xf);
  float sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) sq += xf[i] * xf[i];
#pragma unroll
  for (int s = 8; s > 0; s >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, s);
  }
  const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);
  const uint4 wv = __ldg(reinterpret_cast<const uint4*>(
                             weight + static_cast<int64_t>(layer) * 128) +
                         hlane);
  float wf[8], of[8];
  unpack_u4_to_f8(wv, wf);
#pragma unroll
  for (int i = 0; i < 8; ++i) of[i] = xf[i] * inv_rms * wf[i];
  reinterpret_cast<uint4*>(output + static_cast<int64_t>(row) * 128)[hlane] =
      pack_f8_to_u4(of);
}

void sm70_dflash_layered_rmsnorm_out(torch::Tensor output, torch::Tensor input,
                                     torch::Tensor weight, double eps) {
  const c10::cuda::CUDAGuard guard(input.device());
  const int n_cols = static_cast<int>(input.size(-1));
  const int num_layers = static_cast<int>(input.size(0));
  const int n_rows = static_cast<int>(input.numel() / n_cols);
  if (n_rows == 0) return;
  TORCH_CHECK(n_cols == 128 && input.scalar_type() == at::kHalf &&
                  output.scalar_type() == at::kHalf &&
                  weight.scalar_type() == at::kHalf,
              "sm70_dflash_layered_rmsnorm_out expects D=128 fp16");
  const int rows_per_layer = n_rows / num_layers;
  auto st = at::cuda::getCurrentCUDAStream();
  dflash_layered_rmsnorm_d128_kernel<<<(n_rows + 15) / 16, 256, 0, st>>>(
      reinterpret_cast<half*>(output.data_ptr()),
      reinterpret_cast<const half*>(input.data_ptr()),
      reinterpret_cast<const half*>(weight.data_ptr()), n_rows, rows_per_layer,
      static_cast<float>(eps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int Taps, bool HasInScale, bool HasOutScale>
__global__ void __launch_bounds__(128, 4) dflash_grouped_conv_sm70_kernel(
    half* __restrict__ out, const half* __restrict__ x,
    const half* __restrict__ delta, const half* __restrict__ base,
    const float* __restrict__ in_row_scales, int64_t x_st0, int64_t d_st0,
    int64_t d_st1, int64_t d_st2, int h, int block_size, int group_size,
    float inv_res_scale, half out_scale_h) {
  const int row = blockIdx.x;
  const int col2 = blockIdx.y * 128 + threadIdx.x;
  const int col = col2 * 2;
  if (col >= h) return;
  const int pos = row % block_size;
  const int grp = col / group_size;

  const int64_t d_base =
      static_cast<int64_t>(row) * d_st0 + static_cast<int64_t>(grp) * d_st2;

  auto load_x = [&](int r) -> half2 {
    half2 xv = __ldg(
        reinterpret_cast<const half2*>(x + static_cast<int64_t>(r) * x_st0) +
        col2);
    if constexpr (HasInScale) {
      const float sc = __ldg(in_row_scales + r) * inv_res_scale;
      const float2 xf = __half22float2(xv);
      xv = __floats2half2_rn(xf.x * sc, xf.y * sc);
    }
    return xv;
  };

  const half2 b0 = __ldg(reinterpret_cast<const half2*>(base) + col2);
  const half d0 = __ldg(delta + d_base);
  half2 acc = __hmul2(__hadd2(b0, __half2half2(d0)), load_x(row));

#pragma unroll
  for (int t = 1; t < Taps; ++t) {
    if (pos >= t) {
      const half2 bt = __ldg(
          reinterpret_cast<const half2*>(base + static_cast<int64_t>(t) * h) +
          col2);
      const half dt = __ldg(delta + d_base + static_cast<int64_t>(t) * d_st1);
      acc =
          __hadd2(acc, __hmul2(__hadd2(bt, __half2half2(dt)), load_x(row - t)));
    }
  }
  if constexpr (HasOutScale) {
    acc = __hmul2(acc, __half2half2(out_scale_h));
  }
  reinterpret_cast<half2*>(out + static_cast<int64_t>(row) * h)[col2] = acc;
}

void sm70_dflash_grouped_conv_out(
    torch::Tensor out, torch::Tensor hidden_states, torch::Tensor delta,
    torch::Tensor base, int64_t block_size, int64_t num_groups,
    int64_t group_size, int64_t taps, double output_scale,
    c10::optional<torch::Tensor> in_row_scales, double in_residual_scale) {
  const c10::cuda::CUDAGuard guard(hidden_states.device());
  const int m = static_cast<int>(hidden_states.size(0));
  const int h = static_cast<int>(hidden_states.size(1));
  if (m == 0) return;
  TORCH_CHECK(
      (taps == 2 || taps == 4) && block_size >= 1 && (h % 256 == 0) &&
          (group_size % 2 == 0) && hidden_states.scalar_type() == at::kHalf &&
          delta.scalar_type() == at::kHalf && base.scalar_type() == at::kHalf &&
          out.scalar_type() == at::kHalf,
      "sm70_dflash_grouped_conv_out check failed");
  const bool has_in = in_row_scales.has_value();
  const bool has_out = (output_scale != 1.0);
  const float* sc_p = has_in ? in_row_scales->data_ptr<float>() : nullptr;
  const float inv_res = static_cast<float>(1.0 / in_residual_scale);
  const half out_sc_h = __float2half_rn(static_cast<float>(output_scale));
  const dim3 grid(m, h / 256);
  auto st = at::cuda::getCurrentCUDAStream();

#define LAUNCH_CONV(T, HI, HO)                                      \
  dflash_grouped_conv_sm70_kernel<T, HI, HO><<<grid, 128, 0, st>>>( \
      reinterpret_cast<half*>(out.data_ptr()),                      \
      reinterpret_cast<const half*>(hidden_states.data_ptr()),      \
      reinterpret_cast<const half*>(delta.data_ptr()),              \
      reinterpret_cast<const half*>(base.data_ptr()), sc_p,         \
      hidden_states.stride(0), delta.stride(0), delta.stride(1),    \
      delta.stride(2), h, static_cast<int>(block_size),             \
      static_cast<int>(group_size), inv_res, out_sc_h)

  if (taps == 4) {
    if (has_in && has_out) {
      LAUNCH_CONV(4, true, true);
    } else if (has_in) {
      LAUNCH_CONV(4, true, false);
    } else if (has_out) {
      LAUNCH_CONV(4, false, true);
    } else {
      LAUNCH_CONV(4, false, false);
    }
  } else {
    if (has_in && has_out) {
      LAUNCH_CONV(2, true, true);
    } else if (has_in) {
      LAUNCH_CONV(2, true, false);
    } else if (has_out) {
      LAUNCH_CONV(2, false, true);
    } else {
      LAUNCH_CONV(2, false, false);
    }
  }
#undef LAUNCH_CONV
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Pure local, zero-P2P, race-free fused GroupedConv.finish + BF16-RNE RMSNorm.
template <int Taps, bool HasInScale, bool ResIsFp32, int MaxVecs>
__global__ void __launch_bounds__(256, 4) dflash_conv_rmsnorm_sm70_kernel(
    half* __restrict__ out_norm, float* __restrict__ out_res,
    const half* __restrict__ x, const half* __restrict__ delta,
    const half* __restrict__ base, const void* __restrict__ residual,
    const half* __restrict__ weight, const float* __restrict__ in_row_scales,
    int64_t x_st0, int64_t d_st0, int64_t d_st1, int64_t d_st2, int n_cols,
    int block_size, int block_mask, int group_size, int group_shift,
    float inv_res_scale, float residual_scale, float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_vec = n_cols >> 3;
  const int pos = (block_mask >= 0) ? (row & block_mask) : (row % block_size);

  float tap_sc[Taps];
  if constexpr (HasInScale) {
#pragma unroll
    for (int t = 0; t < Taps; ++t) {
      tap_sc[t] = (t == 0 || pos >= t)
                      ? (__ldg(in_row_scales + (row - t)) * inv_res_scale)
                      : 0.0f;
    }
  }

  uint4* out_row =
      reinterpret_cast<uint4*>(out_norm + static_cast<int64_t>(row) * n_cols);
  float4* ro_f4 =
      reinterpret_cast<float4*>(out_res + static_cast<int64_t>(row) * n_cols);
  const uint4* w_vec = reinterpret_cast<const uint4*>(weight);

  uint4 wv0 = make_uint4(0, 0, 0, 0);
  if constexpr (MaxVecs == 1) {
    if (tid < n_vec) wv0 = __ldg(w_vec + tid);
  }

  float vals[MaxVecs][8];
  float sq = 0.0f;

  auto scale_u4 = [](uint4 xv, float sc) -> uint4 {
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&xv.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&xv.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&xv.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&xv.w));
    const half2 s0 = __floats2half2_rn(f0.x * sc, f0.y * sc);
    const half2 s1 = __floats2half2_rn(f1.x * sc, f1.y * sc);
    const half2 s2 = __floats2half2_rn(f2.x * sc, f2.y * sc);
    const half2 s3 = __floats2half2_rn(f3.x * sc, f3.y * sc);
    uint4 out;
    out.x = *reinterpret_cast<const uint32_t*>(&s0);
    out.y = *reinterpret_cast<const uint32_t*>(&s1);
    out.z = *reinterpret_cast<const uint32_t*>(&s2);
    out.w = *reinterpret_cast<const uint32_t*>(&s3);
    return out;
  };

#pragma unroll
  for (int v = 0; v < MaxVecs; ++v) {
    const int idx = tid + v * 256;
    if (idx < n_vec) {
      const int col = idx << 3;
      const int grp =
          (group_shift >= 0) ? (col >> group_shift) : (col / group_size);
      const int64_t d_base =
          static_cast<int64_t>(row) * d_st0 + static_cast<int64_t>(grp) * d_st2;

      uint4 xv0 = __ldg(reinterpret_cast<const uint4*>(
                            x + static_cast<int64_t>(row) * x_st0) +
                        idx);
      if constexpr (HasInScale) {
        xv0 = scale_u4(xv0, tap_sc[0]);
      }
      const uint4 bv0 = __ldg(reinterpret_cast<const uint4*>(base) + idx);
      const half2 d0 = __half2half2(__ldg(delta + d_base));

      half2 acc0 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv0.x), d0),
                           *reinterpret_cast<const half2*>(&xv0.x));
      half2 acc1 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv0.y), d0),
                           *reinterpret_cast<const half2*>(&xv0.y));
      half2 acc2 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv0.z), d0),
                           *reinterpret_cast<const half2*>(&xv0.z));
      half2 acc3 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv0.w), d0),
                           *reinterpret_cast<const half2*>(&xv0.w));

#pragma unroll
      for (int t = 1; t < Taps; ++t) {
        if (pos >= t) {
          uint4 xvt = __ldg(reinterpret_cast<const uint4*>(
                                x + static_cast<int64_t>(row - t) * x_st0) +
                            idx);
          if constexpr (HasInScale) {
            xvt = scale_u4(xvt, tap_sc[t]);
          }
          const uint4 bvt = __ldg(reinterpret_cast<const uint4*>(
                                      base + static_cast<int64_t>(t) * n_cols) +
                                  idx);
          const half2 dt = __half2half2(
              __ldg(delta + d_base + static_cast<int64_t>(t) * d_st1));
          acc0 = __hadd2(
              acc0,
              __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bvt.x), dt),
                      *reinterpret_cast<const half2*>(&xvt.x)));
          acc1 = __hadd2(
              acc1,
              __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bvt.y), dt),
                      *reinterpret_cast<const half2*>(&xvt.y)));
          acc2 = __hadd2(
              acc2,
              __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bvt.z), dt),
                      *reinterpret_cast<const half2*>(&xvt.z)));
          acc3 = __hadd2(
              acc3,
              __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bvt.w), dt),
                      *reinterpret_cast<const half2*>(&xvt.w)));
        }
      }

      const float2 f0 = __half22float2(acc0);
      const float2 f1 = __half22float2(acc1);
      const float2 f2 = __half22float2(acc2);
      const float2 f3 = __half22float2(acc3);

      if constexpr (ResIsFp32) {
        const float4* r_f4 = reinterpret_cast<const float4*>(
            static_cast<const float*>(residual) +
            static_cast<int64_t>(row) * n_cols);
        const float4 r0 = __ldg(r_f4 + idx * 2);
        const float4 r1 = __ldg(r_f4 + idx * 2 + 1);
        vals[v][0] = bf16_rne(f0.x * residual_scale + r0.x);
        vals[v][1] = bf16_rne(f0.y * residual_scale + r0.y);
        vals[v][2] = bf16_rne(f1.x * residual_scale + r0.z);
        vals[v][3] = bf16_rne(f1.y * residual_scale + r0.w);
        vals[v][4] = bf16_rne(f2.x * residual_scale + r1.x);
        vals[v][5] = bf16_rne(f2.y * residual_scale + r1.y);
        vals[v][6] = bf16_rne(f3.x * residual_scale + r1.z);
        vals[v][7] = bf16_rne(f3.y * residual_scale + r1.w);
      } else {
        const uint4* r_u4 =
            reinterpret_cast<const uint4*>(static_cast<const half*>(residual) +
                                           static_cast<int64_t>(row) * n_cols);
        float rf[8];
        unpack_u4_to_f8(__ldg(r_u4 + idx), rf);
        vals[v][0] = bf16_rne(f0.x * residual_scale + rf[0]);
        vals[v][1] = bf16_rne(f0.y * residual_scale + rf[1]);
        vals[v][2] = bf16_rne(f1.x * residual_scale + rf[2]);
        vals[v][3] = bf16_rne(f1.y * residual_scale + rf[3]);
        vals[v][4] = bf16_rne(f2.x * residual_scale + rf[4]);
        vals[v][5] = bf16_rne(f2.y * residual_scale + rf[5]);
        vals[v][6] = bf16_rne(f3.x * residual_scale + rf[6]);
        vals[v][7] = bf16_rne(f3.y * residual_scale + rf[7]);
      }
      ro_f4[idx * 2] =
          make_float4(vals[v][0], vals[v][1], vals[v][2], vals[v][3]);
      ro_f4[idx * 2 + 1] =
          make_float4(vals[v][4], vals[v][5], vals[v][6], vals[v][7]);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        sq += vals[v][i] * vals[v][i];
      }
    }
  }

#pragma unroll
  for (int s = 16; s > 0; s >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, s);
  }
  __shared__ float s_sq[8];
  if (lane == 0) s_sq[warp] = sq;
  __syncthreads();

  const float total_sq = s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3] + s_sq[4] +
                         s_sq[5] + s_sq[6] + s_sq[7];
  const float inv_rms = rsqrtf(total_sq / static_cast<float>(n_cols) + eps);

#pragma unroll
  for (int v = 0; v < MaxVecs; ++v) {
    const int idx = tid + v * 256;
    if (idx < n_vec) {
      float wf[8], of[8];
      if constexpr (MaxVecs == 1) {
        unpack_u4_to_f8(wv0, wf);
      } else {
        unpack_u4_to_f8(__ldg(w_vec + idx), wf);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float w_r = bf16_rne(wf[i]);
        of[i] = bf16_rne((vals[v][i] * inv_rms) * w_r);
      }
      out_row[idx] = pack_f8_to_u4(of);
    }
  }
}

void sm70_dflash_conv_rmsnorm_out(
    torch::Tensor out_norm, torch::Tensor out_res, torch::Tensor hidden_states,
    torch::Tensor delta, torch::Tensor base, torch::Tensor residual,
    torch::Tensor norm_weight, int64_t block_size, int64_t num_groups,
    int64_t group_size, int64_t taps, double residual_scale, double eps,
    c10::optional<torch::Tensor> in_row_scales, double in_residual_scale) {
  const c10::cuda::CUDAGuard guard(hidden_states.device());
  const int m = static_cast<int>(hidden_states.size(0));
  const int h = static_cast<int>(hidden_states.size(1));
  if (m == 0) return;
  TORCH_CHECK((taps == 2 || taps == 4) && block_size >= 1 && (h % 8 == 0) &&
                  (h <= 6144) && (group_size % 8 == 0) &&
                  (h == num_groups * group_size) &&
                  hidden_states.scalar_type() == at::kHalf &&
                  delta.scalar_type() == at::kHalf &&
                  base.scalar_type() == at::kHalf &&
                  norm_weight.scalar_type() == at::kHalf &&
                  out_norm.scalar_type() == at::kHalf &&
                  out_res.scalar_type() == at::kFloat &&
                  (residual.scalar_type() == at::kHalf ||
                   residual.scalar_type() == at::kFloat) &&
                  hidden_states.stride(1) == 1 && base.is_contiguous() &&
                  residual.is_contiguous() && norm_weight.is_contiguous() &&
                  out_norm.is_contiguous() && out_res.is_contiguous(),
              "sm70_dflash_conv_rmsnorm_out check failed");
  const bool has_in = in_row_scales.has_value();
  if (has_in) {
    TORCH_CHECK(in_row_scales->scalar_type() == at::kFloat &&
                    in_row_scales->is_contiguous() &&
                    in_row_scales->numel() >= m,
                "sm70_dflash_conv_rmsnorm_out in_row_scales check failed");
  }
  const bool res_fp32 = (residual.scalar_type() == at::kFloat);
  const float* sc_p = has_in ? in_row_scales->data_ptr<float>() : nullptr;
  const float inv_res = static_cast<float>(1.0 / in_residual_scale);
  const float rs_f = static_cast<float>(residual_scale);
  const float eps_f = static_cast<float>(eps);
  const int bs = static_cast<int>(block_size);
  const int gs = static_cast<int>(group_size);
  const int bmask = ((bs & (bs - 1)) == 0) ? (bs - 1) : -1;
  const int gshift = ((gs & (gs - 1)) == 0) ? __builtin_ctz(gs) : -1;
  auto st = at::cuda::getCurrentCUDAStream();

#define LAUNCH_CR(T, HI, RF, MV)                                               \
  dflash_conv_rmsnorm_sm70_kernel<T, HI, RF, MV><<<m, 256, 0, st>>>(           \
      reinterpret_cast<half*>(out_norm.data_ptr()), out_res.data_ptr<float>(), \
      reinterpret_cast<const half*>(hidden_states.data_ptr()),                 \
      reinterpret_cast<const half*>(delta.data_ptr()),                         \
      reinterpret_cast<const half*>(base.data_ptr()), residual.data_ptr(),     \
      reinterpret_cast<const half*>(norm_weight.data_ptr()), sc_p,             \
      hidden_states.stride(0), delta.stride(0), delta.stride(1),               \
      delta.stride(2), h, bs, bmask, gs, gshift, inv_res, rs_f, eps_f)

  if (h <= 2048) {
    if (taps == 2) {
      if (!has_in && !res_fp32) {
        LAUNCH_CR(2, false, false, 1);
      } else if (!has_in && res_fp32) {
        LAUNCH_CR(2, false, true, 1);
      } else if (has_in && !res_fp32) {
        LAUNCH_CR(2, true, false, 1);
      } else {
        LAUNCH_CR(2, true, true, 1);
      }
    } else {
      if (!has_in && !res_fp32) {
        LAUNCH_CR(4, false, false, 1);
      } else if (!has_in && res_fp32) {
        LAUNCH_CR(4, false, true, 1);
      } else if (has_in && !res_fp32) {
        LAUNCH_CR(4, true, false, 1);
      } else {
        LAUNCH_CR(4, true, true, 1);
      }
    }
  } else {
    if (taps == 2) {
      if (!has_in && !res_fp32) {
        LAUNCH_CR(2, false, false, 3);
      } else if (!has_in && res_fp32) {
        LAUNCH_CR(2, false, true, 3);
      } else if (has_in && !res_fp32) {
        LAUNCH_CR(2, true, false, 3);
      } else {
        LAUNCH_CR(2, true, true, 3);
      }
    } else {
      if (!has_in && !res_fp32) {
        LAUNCH_CR(4, false, false, 3);
      } else if (!has_in && res_fp32) {
        LAUNCH_CR(4, false, true, 3);
      } else if (has_in && !res_fp32) {
        LAUNCH_CR(4, true, false, 3);
      } else {
        LAUNCH_CR(4, true, true, 3);
      }
    }
  }
#undef LAUNCH_CR
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ============================================================================
// Exact SM70 Bounded LM-Head Upper-Bound TopK, Local Certification & Masked
// Fallback TopK (replaces Triton _input_norms + _upper_topk_tiles +
// _topk_stage + _topk_merge + _certify_local_topk + _masked_topk_*).
// ============================================================================

__device__ __forceinline__ half bounded_compute_upper(float coarse,
                                                      float coefficient,
                                                      float norm_sum,
                                                      float xnorm,
                                                      float subnorm) {
  float error = xnorm * coefficient + subnorm * norm_sum +
                fabsf(coarse) * 0.0009765625f + 5.9604644775390625e-8f;
  error *= 1.0000038146972656f;
  const bool valid = isfinite(coarse) && isfinite(error);
  if (!valid) return __ushort_as_half(0x7c00u);
  const half upper = __float2half_rn(coarse + error);
  const uint16_t bits = __half_as_ushort(upper);
  uint16_t next_bits;
  if ((bits & 0x7fffu) == 0u) {
    next_bits = 1u;
  } else if (bits == 0x7c00u) {
    next_bits = 0x7c00u;
  } else if ((bits & 0x8000u) != 0u) {
    next_bits = static_cast<uint16_t>(bits - 1u);
  } else {
    next_bits = static_cast<uint16_t>(bits + 1u);
  }
  return __ushort_as_half(next_bits);
}

__device__ __forceinline__ uint16_t bounded_half_to_order(half v) {
  uint16_t bits = __half_as_ushort(v);
  if ((bits & 0x7fffu) == 0u) bits = 0u;
  if ((bits & 0x7fffu) > 0x7c00u) return 0xffffu;
  return (bits & 0x8000u) ? static_cast<uint16_t>(~bits)
                          : static_cast<uint16_t>(bits ^ 0x8000u);
}

__device__ __forceinline__ float bounded_order_to_float(uint16_t ord) {
  const uint16_t bits =
      (ord == 0xffffu)
          ? 0x7e00u
          : ((ord >= 0x8000u) ? static_cast<uint16_t>(ord ^ 0x8000u)
                              : static_cast<uint16_t>(~ord));
  return __half2float(__ushort_as_half(bits));
}

template <typename KeyT>
__device__ __forceinline__ KeyT bounded_pack_key(uint16_t ord, uint32_t col);

template <>
__device__ __forceinline__ uint32_t bounded_pack_key<uint32_t>(uint16_t ord,
                                                               uint32_t col) {
  return (static_cast<uint32_t>(ord) << 16) | (0xffffu - col);
}

template <>
__device__ __forceinline__ uint64_t bounded_pack_key<uint64_t>(uint16_t ord,
                                                               uint32_t col) {
  return (static_cast<uint64_t>(ord) << 32) | (0xffffffffu - col);
}

template <typename KeyT>
__device__ __forceinline__ uint16_t bounded_key_order(KeyT k);

template <>
__device__ __forceinline__ uint16_t bounded_key_order<uint32_t>(uint32_t k) {
  return static_cast<uint16_t>(k >> 16);
}

template <>
__device__ __forceinline__ uint16_t bounded_key_order<uint64_t>(uint64_t k) {
  return static_cast<uint16_t>(k >> 32);
}

template <typename KeyT>
__device__ __forceinline__ uint32_t bounded_key_col(KeyT k);

template <>
__device__ __forceinline__ uint32_t bounded_key_col<uint32_t>(uint32_t k) {
  return 0xffffu - (k & 0xffffu);
}

template <>
__device__ __forceinline__ uint32_t bounded_key_col<uint64_t>(uint64_t k) {
  return 0xffffffffu - static_cast<uint32_t>(k & 0xffffffffu);
}

__device__ __forceinline__ uint32_t bounded_shfl_xor(uint32_t v, int mask) {
  return __shfl_xor_sync(0xffffffffu, v, mask);
}

__device__ __forceinline__ uint64_t bounded_shfl_xor(uint64_t v, int mask) {
  const uint32_t lo =
      __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(v), mask);
  const uint32_t hi =
      __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(v >> 32), mask);
  return (static_cast<uint64_t>(hi) << 32) | lo;
}

__global__ void __launch_bounds__(256, 4)
    bounded_input_norms_sm70_kernel(const half* __restrict__ x,
                                    float* __restrict__ norms, int width) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const half* x_row = x + static_cast<int64_t>(row) * width;
  float sq = 0.0f;
  float tiny_sq = 0.0f;
  int bad = 0;
  if ((width & 7) == 0 && (reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u) {
    const int n_vec = width >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(x_row);
    for (int idx = tid; idx < n_vec; idx += 256) {
      const uint4 u = __ldg(xv + idx);
      const float2 f[4] = {
          __half22float2(*reinterpret_cast<const half2*>(&u.x)),
          __half22float2(*reinterpret_cast<const half2*>(&u.y)),
          __half22float2(*reinterpret_cast<const half2*>(&u.z)),
          __half22float2(*reinterpret_cast<const half2*>(&u.w)),
      };
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float a = f[i].x;
        const float b = f[i].y;
        sq += a * a + b * b;
        if (fabsf(a) < 6.103515625e-5f) tiny_sq += a * a;
        if (fabsf(b) < 6.103515625e-5f) tiny_sq += b * b;
        if (!isfinite(a) || !isfinite(b)) bad = 1;
      }
    }
  } else {
    for (int col = tid; col < width; col += 256) {
      const float a = __half2float(__ldg(x_row + col));
      sq += a * a;
      if (fabsf(a) < 6.103515625e-5f) tiny_sq += a * a;
      if (!isfinite(a)) bad = 1;
    }
  }
#pragma unroll
  for (int s = 16; s > 0; s >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, s);
    tiny_sq += __shfl_xor_sync(0xffffffffu, tiny_sq, s);
    bad |= __shfl_xor_sync(0xffffffffu, bad, s);
  }
  __shared__ float s_sq[8];
  __shared__ float s_tsq[8];
  __shared__ int s_bad[8];
  if (lane == 0) {
    s_sq[warp] = sq;
    s_tsq[warp] = tiny_sq;
    s_bad[warp] = bad;
  }
  __syncthreads();
  if (tid == 0) {
    float t_sq = 0.0f;
    float t_tsq = 0.0f;
    int t_bad = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      t_sq += s_sq[w];
      t_tsq += s_tsq[w];
      t_bad |= s_bad[w];
    }
    const float inf = __uint_as_float(0x7f800000u);
    norms[row * 2] = t_bad ? inf : (sqrtf(t_sq) * 1.0009765625f);
    norms[row * 2 + 1] = t_bad ? inf : (sqrtf(t_tsq) * 1.0009765625f);
  }
}

// Stage 1: Vectorized uint4 coarse load + 16-bit STABLE CUB BlockRadixSort.
// Inputs are loaded in strictly increasing vocab index order so sorting only
// the upper 16 bits (order) preserves exact smallest-index tie-breaking.
template <typename KeyT, int Threads, bool StoreUpper>
__global__ void bounded_upper_cub_stage1_kernel(
    const half* __restrict__ coarse, const float2* __restrict__ coeff,
    const float* __restrict__ norms, half* __restrict__ upper_out,
    KeyT* __restrict__ partial, int vocab, int valid_vocab, int keep,
    int width) {
  constexpr int Items = 8;
  constexpr int Tile = Threads * Items;
  constexpr int BeginBit = (sizeof(KeyT) == 4) ? 16 : 32;
  constexpr int EndBit = BeginBit + 16;
  using Sort = cub::BlockRadixSort<KeyT, Threads, Items>;
  __shared__ typename Sort::TempStorage storage;

  const int64_t row = blockIdx.x;
  const float xnorm = __ldg(norms + row * 2);
  const float subnorm = __ldg(norms + row * 2 + 1);
  const half* coarse_row = coarse + row * vocab;
  half* upper_row = StoreUpper ? (upper_out + row * vocab) : nullptr;
  const int base_idx = blockIdx.y * Tile + threadIdx.x * Items;

  KeyT keys[Items];
  if (base_idx + 8 <= vocab &&
      (reinterpret_cast<uintptr_t>(coarse_row + base_idx) & 15u) == 0u) {
    const uint4 cv =
        __ldg(reinterpret_cast<const uint4*>(coarse_row + base_idx));
    const float2 c2[4] = {
        __half22float2(*reinterpret_cast<const half2*>(&cv.x)),
        __half22float2(*reinterpret_cast<const half2*>(&cv.y)),
        __half22float2(*reinterpret_cast<const half2*>(&cv.z)),
        __half22float2(*reinterpret_cast<const half2*>(&cv.w)),
    };
    const float4* cf4 = reinterpret_cast<const float4*>(coeff + base_idx);
    half u_arr[8];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float4 k4 = __ldg(cf4 + p);
      const half u0 =
          bounded_compute_upper(c2[p].x, k4.x, k4.y, xnorm, subnorm);
      const half u1 =
          bounded_compute_upper(c2[p].y, k4.z, k4.w, xnorm, subnorm);
      u_arr[p * 2] = u0;
      u_arr[p * 2 + 1] = u1;
      const int idx0 = base_idx + p * 2;
      const int idx1 = idx0 + 1;
      keys[p * 2] = (idx0 < valid_vocab)
                        ? bounded_pack_key<KeyT>(bounded_half_to_order(u0),
                                                 static_cast<uint32_t>(idx0))
                        : KeyT(0);
      keys[p * 2 + 1] = (idx1 < valid_vocab) ? bounded_pack_key<KeyT>(
                                                   bounded_half_to_order(u1),
                                                   static_cast<uint32_t>(idx1))
                                             : KeyT(0);
    }
    if constexpr (StoreUpper) {
      *reinterpret_cast<uint4*>(upper_row + base_idx) =
          *reinterpret_cast<const uint4*>(u_arr);
    }
  } else {
#pragma unroll
    for (int i = 0; i < Items; ++i) {
      const int idx = base_idx + i;
      if (idx < vocab) {
        const float c = __half2float(__ldg(coarse_row + idx));
        const float2 cf = __ldg(coeff + idx);
        const half u = bounded_compute_upper(c, cf.x, cf.y, xnorm, subnorm);
        if constexpr (StoreUpper) upper_row[idx] = u;
        keys[i] = (idx < valid_vocab)
                      ? bounded_pack_key<KeyT>(bounded_half_to_order(u),
                                               static_cast<uint32_t>(idx))
                      : KeyT(0);
      } else {
        keys[i] = KeyT(0);
      }
    }
  }

  Sort(storage).SortDescending(keys, BeginBit, EndBit);

  const int out_base = threadIdx.x * Items;
  if (out_base < keep) {
#pragma unroll
    for (int i = 0; i < Items; ++i) {
      const int col = out_base + i;
      if (col < keep) {
        partial[row * width + blockIdx.y * keep + col] = keys[i];
      }
    }
  }
}

// Intermediate / Final merge using 16-bit STABLE CUB BlockRadixSort.
template <typename KeyT, int Threads, int Items, bool FinalMerge,
          bool OutputVals, bool CheckFlags>
__global__ void bounded_cub_merge_kernel(
    const KeyT* __restrict__ src, const int32_t* __restrict__ flags,
    KeyT* __restrict__ dst_keys, int32_t* __restrict__ ids_i32_out,
    float* __restrict__ vals_f32_out, int64_t* __restrict__ ids_i64_out,
    int in_width, int out_width, int keep, int k_req, int64_t start_offset) {
  const int64_t row = blockIdx.x;
  if constexpr (CheckFlags) {
    if (__ldg(flags + row) != 0) return;
  }
  constexpr int Tile = Threads * Items;
  constexpr int BeginBit = (sizeof(KeyT) == 4) ? 16 : 32;
  constexpr int EndBit = BeginBit + 16;
  using Sort = cub::BlockRadixSort<KeyT, Threads, Items>;
  __shared__ typename Sort::TempStorage storage;

  const int base_idx =
      (FinalMerge ? 0 : blockIdx.y * Tile) + threadIdx.x * Items;
  KeyT keys[Items];
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    const int idx = base_idx + i;
    keys[i] = (idx < in_width) ? __ldg(src + row * in_width + idx) : KeyT(0);
  }

  Sort(storage).SortDescending(keys, BeginBit, EndBit);

  const int out_base = threadIdx.x * Items;
  if constexpr (!FinalMerge) {
    if (out_base < keep) {
#pragma unroll
      for (int i = 0; i < Items; ++i) {
        const int col = out_base + i;
        if (col < keep) {
          dst_keys[row * out_width + blockIdx.y * keep + col] = keys[i];
        }
      }
    }
  } else if constexpr (OutputVals) {
    if (out_base < k_req) {
#pragma unroll
      for (int i = 0; i < Items; ++i) {
        const int col = out_base + i;
        if (col < k_req) {
          vals_f32_out[row * k_req + col] =
              bounded_order_to_float(bounded_key_order(keys[i]));
          ids_i64_out[row * k_req + col] =
              static_cast<int64_t>(bounded_key_col(keys[i])) + start_offset;
        }
      }
    }
  } else {
    if (out_base < keep) {
#pragma unroll
      for (int i = 0; i < Items; ++i) {
        const int col = out_base + i;
        if (col < keep) {
          ids_i32_out[row * keep + col] =
              static_cast<int32_t>(bounded_key_col(keys[i]));
        }
      }
    }
  }
}

// Masked dense Stage-1 with immediate early exit on certified rows.
template <typename KeyT, int Threads>
__global__ void bounded_masked_cub_stage1_kernel(
    const half* __restrict__ dense, const int32_t* __restrict__ flags,
    KeyT* __restrict__ partial, int vocab, int valid_vocab, int keep,
    int width) {
  const int64_t row = blockIdx.x;
  if (__ldg(flags + row) != 0) return;

  constexpr int Items = 8;
  constexpr int Tile = Threads * Items;
  constexpr int BeginBit = (sizeof(KeyT) == 4) ? 16 : 32;
  constexpr int EndBit = BeginBit + 16;
  using Sort = cub::BlockRadixSort<KeyT, Threads, Items>;
  __shared__ typename Sort::TempStorage storage;

  const half* dense_row = dense + row * vocab;
  const int base_idx = blockIdx.y * Tile + threadIdx.x * Items;
  KeyT keys[Items];

  if (base_idx + 8 <= valid_vocab &&
      (reinterpret_cast<uintptr_t>(dense_row + base_idx) & 15u) == 0u) {
    const uint4 dv =
        __ldg(reinterpret_cast<const uint4*>(dense_row + base_idx));
    const half* hp = reinterpret_cast<const half*>(&dv);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      keys[i] = bounded_pack_key<KeyT>(bounded_half_to_order(hp[i]),
                                       static_cast<uint32_t>(base_idx + i));
    }
  } else {
#pragma unroll
    for (int i = 0; i < Items; ++i) {
      const int idx = base_idx + i;
      keys[i] = (idx < valid_vocab)
                    ? bounded_pack_key<KeyT>(
                          bounded_half_to_order(__ldg(dense_row + idx)),
                          static_cast<uint32_t>(idx))
                    : KeyT(0);
    }
  }

  Sort(storage).SortDescending(keys, BeginBit, EndBit);

  const int out_base = threadIdx.x * Items;
  if (out_base < keep) {
#pragma unroll
    for (int i = 0; i < Items; ++i) {
      const int col = out_base + i;
      if (col < keep) {
        partial[row * width + blockIdx.y * keep + col] = keys[i];
      }
    }
  }
}

// 1-warp (32 threads x 4 keys = 128 elems, 0 SMEM, 0 __syncthreads) local
// certification kernel replacing Triton _certify_local_topk.
template <typename KeyT, bool TightFp32>
__global__ void __launch_bounds__(32, 8) certify_bitonic_sm70_kernel(
    const int32_t* __restrict__ ids, const half* __restrict__ scores,
    const half* __restrict__ coarse, const float2* __restrict__ coeff,
    const float* __restrict__ norms, float* __restrict__ cert_vals,
    int64_t* __restrict__ cert_ids, int32_t* __restrict__ flags, int vocab,
    int cand_keep, int k_req, int64_t start_offset) {
  const int row = blockIdx.x;
  const int lane = threadIdx.x;
  const half* s_row = scores + static_cast<int64_t>(row) * cand_keep;
  const int32_t* i_row = ids + static_cast<int64_t>(row) * cand_keep;

  KeyT v[4];
  int bad = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = lane * 4 + i;
    if (idx < cand_keep) {
      const half sc = __ldg(s_row + idx);
      const int32_t id = __ldg(i_row + idx);
      if (!isfinite(__half2float(sc))) bad = 1;
      v[i] = bounded_pack_key<KeyT>(bounded_half_to_order(sc),
                                    static_cast<uint32_t>(id));
    } else {
      v[i] = KeyT(0);
    }
  }
  const bool valid = (__any_sync(0xffffffffu, bad) == 0);

  auto cswap = [](KeyT& a, KeyT& b, bool desc) {
    if (desc ? (a < b) : (a > b)) {
      KeyT t = a;
      a = b;
      b = t;
    }
  };
  cswap(v[0], v[1], true);
  cswap(v[2], v[3], false);
  const bool d4 = ((lane & 1) == 0);
  cswap(v[0], v[2], d4);
  cswap(v[1], v[3], d4);
  cswap(v[0], v[1], d4);
  cswap(v[2], v[3], d4);
#pragma unroll
  for (int k = 8; k <= 128; k <<= 1) {
    const bool dir = (((lane * 4) & k) == 0);
    for (int j = k >> 1; j >= 4; j >>= 1) {
      const int lmask = j >> 2;
      const bool want_max = (dir == ((lane & lmask) == 0));
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const KeyT other = bounded_shfl_xor(v[i], lmask);
        if (want_max ? (other > v[i]) : (other < v[i])) v[i] = other;
      }
    }
    cswap(v[0], v[2], dir);
    cswap(v[1], v[3], dir);
    cswap(v[0], v[1], dir);
    cswap(v[2], v[3], dir);
  }

  const bool defer_sentinel = (k_req < 0);
  const int actual_k = defer_sentinel ? (-k_req) : k_req;
  const int kth_idx = actual_k - 1;
  const int kth_lane = kth_idx >> 2;
  const int kth_sub = kth_idx & 3;
  const KeyT kth_key =
      (kth_sub == 0) ? v[0]
                     : ((kth_sub == 1) ? v[1] : ((kth_sub == 2) ? v[2] : v[3]));
  const uint32_t kth_ord = __shfl_sync(
      0xffffffffu, static_cast<uint32_t>(bounded_key_order(kth_key)), kth_lane);
  const float kth_val = bounded_order_to_float(static_cast<uint16_t>(kth_ord));

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int pos = lane * 4 + i;
    if (pos < actual_k) {
      cert_vals[static_cast<int64_t>(row) * actual_k + pos] =
          bounded_order_to_float(bounded_key_order(v[i]));
      cert_ids[static_cast<int64_t>(row) * actual_k + pos] =
          static_cast<int64_t>(bounded_key_col(v[i])) + start_offset;
    }
  }
  __syncwarp();
  if (lane == 0) {
    const int32_t last = __ldg(i_row + (cand_keep - 1));
    const float c =
        __half2float(__ldg(coarse + static_cast<int64_t>(row) * vocab + last));
    const float2 cf = __ldg(coeff + last);
    const float xnorm = __ldg(norms + row * 2);
    const float subnorm = __ldg(norms + row * 2 + 1);
    float cutoff =
        __half2float(bounded_compute_upper(c, cf.x, cf.y, xnorm, subnorm));
    float kth_bound = kth_val;
    if constexpr (TightFp32) {
      cutoff = cutoff + fabsf(cutoff) * 0.0009765625f + 6.103515625e-5f;
      kth_bound =
          kth_bound + fabsf(kth_bound) * 0.0009765625f + 6.103515625e-5f;
    }
    const bool ok = (valid && isfinite(cutoff) && (kth_val > cutoff));
    flags[row] = ok ? 1 : 0;
    if (defer_sentinel && !ok) {
      const int64_t last_out =
          static_cast<int64_t>(row) * actual_k + (actual_k - 1);
      cert_vals[last_out] =
          (!valid || !isfinite(cutoff)) ? INFINITY : fmaxf(kth_bound, cutoff);
      cert_ids[last_out] = 0xFFFFFFLL;
    }
  }
}

void sm70_bounded_upper_topk_out(torch::Tensor x, torch::Tensor coarse,
                                 torch::Tensor coefficients,
                                 torch::Tensor norms_out, torch::Tensor ids_out,
                                 c10::optional<torch::Tensor> upper_out,
                                 int64_t valid_vocab, int64_t keep) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int rows = static_cast<int>(x.size(0));
  if (rows == 0) return;
  const int width = static_cast<int>(x.size(1));
  const int vocab = static_cast<int>(coarse.size(1));
  const int k = static_cast<int>(keep);
  const int vv = static_cast<int>(valid_vocab);
  TORCH_CHECK(x.is_cuda() && coarse.is_cuda() && coefficients.is_cuda() &&
                  norms_out.is_cuda() && ids_out.is_cuda() &&
                  x.scalar_type() == at::kHalf &&
                  coarse.scalar_type() == at::kHalf &&
                  coefficients.scalar_type() == at::kFloat &&
                  norms_out.scalar_type() == at::kFloat &&
                  ids_out.scalar_type() == at::kInt && x.is_contiguous() &&
                  coarse.is_contiguous() && coefficients.is_contiguous() &&
                  norms_out.is_contiguous() && ids_out.is_contiguous() &&
                  (k == 32 || k == 64 || k == 128) && vv >= k && vv <= vocab &&
                  vocab <= 524288 && coarse.size(0) == rows &&
                  coefficients.size(0) == vocab && coefficients.size(1) == 2 &&
                  norms_out.size(0) == rows && norms_out.size(1) == 2 &&
                  ids_out.size(0) == rows && ids_out.size(1) == k,
              "sm70_bounded_upper_topk_out check failed");
  const bool store_upper = upper_out.has_value();
  half* up = nullptr;
  if (store_upper) {
    TORCH_CHECK(upper_out->is_cuda() && upper_out->scalar_type() == at::kHalf &&
                    upper_out->is_contiguous() &&
                    upper_out->sizes() == coarse.sizes(),
                "sm70_bounded_upper_topk_out upper_out check failed");
    up = reinterpret_cast<half*>(upper_out->data_ptr());
  }
  auto st = at::cuda::getCurrentCUDAStream();
  bounded_input_norms_sm70_kernel<<<rows, 256, 0, st>>>(
      reinterpret_cast<const half*>(x.data_ptr()), norms_out.data_ptr<float>(),
      width);

  const bool wide = vocab > 65536;
  if (!wide) {
    const int s1_threads = (vocab > 49152 && k == 128) ? 128 : 256;
    const int tile = s1_threads * 8;
    const int tiles = (vocab + tile - 1) / tile;
    const int count = tiles * k;
    auto scratch =
        torch::empty({rows, count}, x.options().dtype(torch::kUInt32));
    if (s1_threads == 128) {
      if (store_upper) {
        bounded_upper_cub_stage1_kernel<uint32_t, 128, true>
            <<<dim3(rows, tiles), 128, 0, st>>>(
                reinterpret_cast<const half*>(coarse.data_ptr()),
                reinterpret_cast<const float2*>(coefficients.data_ptr()),
                norms_out.data_ptr<float>(), up, scratch.data_ptr<uint32_t>(),
                vocab, vv, k, count);
      } else {
        bounded_upper_cub_stage1_kernel<uint32_t, 128, false>
            <<<dim3(rows, tiles), 128, 0, st>>>(
                reinterpret_cast<const half*>(coarse.data_ptr()),
                reinterpret_cast<const float2*>(coefficients.data_ptr()),
                norms_out.data_ptr<float>(), nullptr,
                scratch.data_ptr<uint32_t>(), vocab, vv, k, count);
      }
    } else {
      if (store_upper) {
        bounded_upper_cub_stage1_kernel<uint32_t, 256, true>
            <<<dim3(rows, tiles), 256, 0, st>>>(
                reinterpret_cast<const half*>(coarse.data_ptr()),
                reinterpret_cast<const float2*>(coefficients.data_ptr()),
                norms_out.data_ptr<float>(), up, scratch.data_ptr<uint32_t>(),
                vocab, vv, k, count);
      } else {
        bounded_upper_cub_stage1_kernel<uint32_t, 256, false>
            <<<dim3(rows, tiles), 256, 0, st>>>(
                reinterpret_cast<const half*>(coarse.data_ptr()),
                reinterpret_cast<const float2*>(coefficients.data_ptr()),
                norms_out.data_ptr<float>(), nullptr,
                scratch.data_ptr<uint32_t>(), vocab, vv, k, count);
      }
    }
    int cur_count = count;
    torch::Tensor cur_buf = scratch;
    while (cur_count > 4096) {
      const int st_tiles = (cur_count + 2047) / 2048;
      const int next_count = st_tiles * k;
      auto next_buf =
          torch::empty({rows, next_count}, x.options().dtype(torch::kUInt32));
      bounded_cub_merge_kernel<uint32_t, 256, 8, false, false, false>
          <<<dim3(rows, st_tiles), 256, 0, st>>>(
              cur_buf.data_ptr<uint32_t>(), nullptr,
              next_buf.data_ptr<uint32_t>(), nullptr, nullptr, nullptr,
              cur_count, next_count, k, k, 0);
      cur_buf = next_buf;
      cur_count = next_count;
    }
    if (cur_count <= 2048) {
      bounded_cub_merge_kernel<uint32_t, 256, 8, true, false, false>
          <<<rows, 256, 0, st>>>(cur_buf.data_ptr<uint32_t>(), nullptr, nullptr,
                                 ids_out.data_ptr<int32_t>(), nullptr, nullptr,
                                 cur_count, k, k, k, 0);
    } else {
      bounded_cub_merge_kernel<uint32_t, 256, 16, true, false, false>
          <<<rows, 256, 0, st>>>(cur_buf.data_ptr<uint32_t>(), nullptr, nullptr,
                                 ids_out.data_ptr<int32_t>(), nullptr, nullptr,
                                 cur_count, k, k, k, 0);
    }
  } else {
    const int tiles = (vocab + 2047) / 2048;
    const int count = tiles * k;
    auto scratch =
        torch::empty({rows, count}, x.options().dtype(torch::kInt64));
    auto* s1 = reinterpret_cast<uint64_t*>(scratch.data_ptr<int64_t>());
    if (store_upper) {
      bounded_upper_cub_stage1_kernel<uint64_t, 256, true>
          <<<dim3(rows, tiles), 256, 0, st>>>(
              reinterpret_cast<const half*>(coarse.data_ptr()),
              reinterpret_cast<const float2*>(coefficients.data_ptr()),
              norms_out.data_ptr<float>(), up, s1, vocab, vv, k, count);
    } else {
      bounded_upper_cub_stage1_kernel<uint64_t, 256, false>
          <<<dim3(rows, tiles), 256, 0, st>>>(
              reinterpret_cast<const half*>(coarse.data_ptr()),
              reinterpret_cast<const float2*>(coefficients.data_ptr()),
              norms_out.data_ptr<float>(), nullptr, s1, vocab, vv, k, count);
    }
    int cur_count = count;
    torch::Tensor cur_buf = scratch;
    while (cur_count > 2048) {
      const int st_tiles = (cur_count + 2047) / 2048;
      const int next_count = st_tiles * k;
      auto next_buf =
          torch::empty({rows, next_count}, x.options().dtype(torch::kInt64));
      bounded_cub_merge_kernel<uint64_t, 256, 8, false, false, false>
          <<<dim3(rows, st_tiles), 256, 0, st>>>(
              reinterpret_cast<const uint64_t*>(cur_buf.data_ptr<int64_t>()),
              nullptr,
              reinterpret_cast<uint64_t*>(next_buf.data_ptr<int64_t>()),
              nullptr, nullptr, nullptr, cur_count, next_count, k, k, 0);
      cur_buf = next_buf;
      cur_count = next_count;
    }
    bounded_cub_merge_kernel<uint64_t, 256, 8, true, false, false>
        <<<rows, 256, 0, st>>>(
            reinterpret_cast<const uint64_t*>(cur_buf.data_ptr<int64_t>()),
            nullptr, nullptr, ids_out.data_ptr<int32_t>(), nullptr, nullptr,
            cur_count, k, k, k, 0);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm70_certify_local_topk_out(torch::Tensor ids, torch::Tensor scores,
                                 torch::Tensor coarse,
                                 torch::Tensor coefficients,
                                 torch::Tensor norms, torch::Tensor cert_vals,
                                 torch::Tensor cert_ids, torch::Tensor flags,
                                 int64_t k_req, int64_t start,
                                 bool tight_fp32) {
  const c10::cuda::CUDAGuard guard(scores.device());
  const int rows = static_cast<int>(ids.size(0));
  if (rows == 0) return;
  const int cand_keep = static_cast<int>(ids.size(1));
  const int vocab = static_cast<int>(coarse.size(1));
  const int kr = static_cast<int>(k_req);
  const int actual_kr = (kr < 0) ? (-kr) : kr;
  TORCH_CHECK(ids.is_cuda() && scores.is_cuda() && coarse.is_cuda() &&
                  coefficients.is_cuda() && norms.is_cuda() &&
                  cert_vals.is_cuda() && cert_ids.is_cuda() &&
                  flags.is_cuda() && ids.scalar_type() == at::kInt &&
                  scores.scalar_type() == at::kHalf &&
                  coarse.scalar_type() == at::kHalf &&
                  coefficients.scalar_type() == at::kFloat &&
                  norms.scalar_type() == at::kFloat &&
                  cert_vals.scalar_type() == at::kFloat &&
                  cert_ids.scalar_type() == at::kLong &&
                  flags.scalar_type() == at::kInt && ids.is_contiguous() &&
                  scores.is_contiguous() && coarse.is_contiguous() &&
                  coefficients.is_contiguous() && norms.is_contiguous() &&
                  cert_vals.is_contiguous() && cert_ids.is_contiguous() &&
                  flags.is_contiguous() && cand_keep >= 1 && cand_keep <= 128 &&
                  actual_kr >= 1 && actual_kr <= cand_keep && vocab <= 524288,
              "sm70_certify_local_topk_out check failed");
  auto st = at::cuda::getCurrentCUDAStream();
  if (vocab <= 65536) {
    if (tight_fp32) {
      certify_bitonic_sm70_kernel<uint32_t, true><<<rows, 32, 0, st>>>(
          ids.data_ptr<int32_t>(),
          reinterpret_cast<const half*>(scores.data_ptr()),
          reinterpret_cast<const half*>(coarse.data_ptr()),
          reinterpret_cast<const float2*>(coefficients.data_ptr()),
          norms.data_ptr<float>(), cert_vals.data_ptr<float>(),
          cert_ids.data_ptr<int64_t>(), flags.data_ptr<int32_t>(), vocab,
          cand_keep, kr, start);
    } else {
      certify_bitonic_sm70_kernel<uint32_t, false><<<rows, 32, 0, st>>>(
          ids.data_ptr<int32_t>(),
          reinterpret_cast<const half*>(scores.data_ptr()),
          reinterpret_cast<const half*>(coarse.data_ptr()),
          reinterpret_cast<const float2*>(coefficients.data_ptr()),
          norms.data_ptr<float>(), cert_vals.data_ptr<float>(),
          cert_ids.data_ptr<int64_t>(), flags.data_ptr<int32_t>(), vocab,
          cand_keep, kr, start);
    }
  } else {
    if (tight_fp32) {
      certify_bitonic_sm70_kernel<uint64_t, true><<<rows, 32, 0, st>>>(
          ids.data_ptr<int32_t>(),
          reinterpret_cast<const half*>(scores.data_ptr()),
          reinterpret_cast<const half*>(coarse.data_ptr()),
          reinterpret_cast<const float2*>(coefficients.data_ptr()),
          norms.data_ptr<float>(), cert_vals.data_ptr<float>(),
          cert_ids.data_ptr<int64_t>(), flags.data_ptr<int32_t>(), vocab,
          cand_keep, kr, start);
    } else {
      certify_bitonic_sm70_kernel<uint64_t, false><<<rows, 32, 0, st>>>(
          ids.data_ptr<int32_t>(),
          reinterpret_cast<const half*>(scores.data_ptr()),
          reinterpret_cast<const half*>(coarse.data_ptr()),
          reinterpret_cast<const float2*>(coefficients.data_ptr()),
          norms.data_ptr<float>(), cert_vals.data_ptr<float>(),
          cert_ids.data_ptr<int64_t>(), flags.data_ptr<int32_t>(), vocab,
          cand_keep, kr, start);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm70_masked_topk_out(torch::Tensor dense, torch::Tensor flags,
                          torch::Tensor out_vals, torch::Tensor out_ids,
                          int64_t valid_vocab, int64_t k_req, int64_t start) {
  const c10::cuda::CUDAGuard guard(dense.device());
  const int rows = static_cast<int>(dense.size(0));
  if (rows == 0) return;
  const int vocab = static_cast<int>(dense.size(1));
  const int kr = static_cast<int>(k_req);
  const int vv = static_cast<int>(valid_vocab);
  TORCH_CHECK(dense.is_cuda() && flags.is_cuda() && out_vals.is_cuda() &&
                  out_ids.is_cuda() && dense.scalar_type() == at::kHalf &&
                  flags.scalar_type() == at::kInt &&
                  out_vals.scalar_type() == at::kFloat &&
                  out_ids.scalar_type() == at::kLong && dense.is_contiguous() &&
                  flags.is_contiguous() && out_vals.is_contiguous() &&
                  out_ids.is_contiguous() && kr >= 1 && kr <= 64 && vv >= kr &&
                  vv <= vocab && vocab <= 524288 && flags.numel() == rows &&
                  out_vals.size(0) == rows && out_vals.size(1) == kr &&
                  out_ids.size(0) == rows && out_ids.size(1) == kr,
              "sm70_masked_topk_out check failed");
  int keep = 32;
  while (keep < kr && keep < 128) keep <<= 1;
  const int tiles = (vocab + 2047) / 2048;
  const int count = tiles * keep;
  auto st = at::cuda::getCurrentCUDAStream();

  if (vocab <= 65536) {
    auto scratch =
        torch::empty({rows, count}, dense.options().dtype(torch::kUInt32));
    bounded_masked_cub_stage1_kernel<uint32_t, 256>
        <<<dim3(rows, tiles), 256, 0, st>>>(
            reinterpret_cast<const half*>(dense.data_ptr()),
            flags.data_ptr<int32_t>(), scratch.data_ptr<uint32_t>(), vocab, vv,
            keep, count);
    if (count <= 2048) {
      bounded_cub_merge_kernel<uint32_t, 256, 8, true, true, true>
          <<<rows, 256, 0, st>>>(
              scratch.data_ptr<uint32_t>(), flags.data_ptr<int32_t>(), nullptr,
              nullptr, out_vals.data_ptr<float>(), out_ids.data_ptr<int64_t>(),
              count, kr, keep, kr, start);
    } else {
      bounded_cub_merge_kernel<uint32_t, 256, 16, true, true, true>
          <<<rows, 256, 0, st>>>(
              scratch.data_ptr<uint32_t>(), flags.data_ptr<int32_t>(), nullptr,
              nullptr, out_vals.data_ptr<float>(), out_ids.data_ptr<int64_t>(),
              count, kr, keep, kr, start);
    }
  } else {
    auto scratch =
        torch::empty({rows, count}, dense.options().dtype(torch::kInt64));
    bounded_masked_cub_stage1_kernel<uint64_t, 256>
        <<<dim3(rows, tiles), 256, 0, st>>>(
            reinterpret_cast<const half*>(dense.data_ptr()),
            flags.data_ptr<int32_t>(),
            reinterpret_cast<uint64_t*>(scratch.data_ptr<int64_t>()), vocab, vv,
            keep, count);
    int cur_count = count;
    torch::Tensor cur_buf = scratch;
    while (cur_count > 2048) {
      const int st_tiles = (cur_count + 2047) / 2048;
      const int next_count = st_tiles * keep;
      auto next_buf = torch::empty({rows, next_count},
                                   dense.options().dtype(torch::kInt64));
      bounded_cub_merge_kernel<uint64_t, 256, 8, false, false, true>
          <<<dim3(rows, st_tiles), 256, 0, st>>>(
              reinterpret_cast<const uint64_t*>(cur_buf.data_ptr<int64_t>()),
              flags.data_ptr<int32_t>(),
              reinterpret_cast<uint64_t*>(next_buf.data_ptr<int64_t>()),
              nullptr, nullptr, nullptr, cur_count, next_count, keep, kr,
              start);
      cur_buf = next_buf;
      cur_count = next_count;
    }
    bounded_cub_merge_kernel<uint64_t, 256, 8, true, true, true>
        <<<rows, 256, 0, st>>>(
            reinterpret_cast<const uint64_t*>(cur_buf.data_ptr<int64_t>()),
            flags.data_ptr<int32_t>(), nullptr, nullptr,
            out_vals.data_ptr<float>(), out_ids.data_ptr<int64_t>(), cur_count,
            kr, keep, kr, start);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ============================================================================
// Wave-3 Track 4A: Fused DFlashGroupedConv.prepare
// (kernel_projection FP16 M8 + side-0 _convolve in epilogue, 0 inter-CTA sync)
// ============================================================================
template <int Warps, int Tile, bool HasOutScale>
__global__
__launch_bounds__(Warps * 32, (Warps == 8) ? 4 : 1) void dflash2_conv_prepare_m8_sm70_kernel(
    half* __restrict__ conv_out, half* __restrict__ coeff_side1,
    const half* __restrict__ input, const half* __restrict__ packed_weight_perm,
    const half* __restrict__ base_s0, int m, int h, int num_groups,
    int block_size, int block_mask, half out_scale_h) {
  static_assert(Tile == 8 || Tile == 16);
  constexpr int GroupsPerCta = Tile / 4;
  constexpr int VecsPerRow = GroupsPerCta * 2;
  constexpr int SplitPerWarp = (Tile == 8) ? 4 : 2;
  constexpr int Split = Warps * SplitPerWarp;

  __shared__ float partials[Split][8 * Tile];
  __shared__ __align__(16) half s_coeff[8][2][2][GroupsPerCta];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int quad = (lane >> 2) & 3;
  const int split = warp * SplitPerWarp + ((Tile == 8) ? quad : (quad >> 1));
  const int slot = (Tile == 8) ? ((lane & 3) | ((lane & 16) >> 2))
                               : ((lane & 7) | ((lane & 16) >> 1));
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int groups_k = h / 16;
  const int count = groups_k / Split;
  const int begin = split * count;

  float accum[2][8] = {};
  uint4 w0, w1;
  auto load_weight = [&](int group, uint4& first, uint4& second) {
    const half* ptr =
        packed_weight_perm +
        ((static_cast<size_t>(blockIdx.x) * groups_k + group) * Tile + slot) *
            16;
    first = __ldcs(reinterpret_cast<const uint4*>(ptr));
    second = __ldcs(reinterpret_cast<const uint4*>(ptr + 8));
  };
  const half* x_row =
      (row < m) ? (input + static_cast<size_t>(row) * h) : nullptr;

  if constexpr (Warps == 16) {
    auto load_a = [&](int group, uint4& first, uint4& second) {
      if (x_row) {
        const half* x = x_row + group * 16;
        first = __ldg(reinterpret_cast<const uint4*>(x));
        second = __ldg(reinterpret_cast<const uint4*>(x + 8));
      } else {
        first = make_uint4(0, 0, 0, 0);
        second = make_uint4(0, 0, 0, 0);
      }
    };
    uint4 a0, a1;
    if (count > 0) {
      load_weight(begin, w0, w1);
      load_a(begin, a0, a1);
    }
    for (int i = 0; i < count; ++i) {
      uint4 nw0, nw1, na0, na1;
      if (i + 1 < count) {
        load_weight(begin + i + 1, nw0, nw1);
        load_a(begin + i + 1, na0, na1);
      }
      MMA(accum[0], a0.x, a0.y, w0.x, w0.y);
      MMA(accum[1], a0.z, a0.w, w0.z, w0.w);
      MMA(accum[0], a1.x, a1.y, w1.x, w1.y);
      MMA(accum[1], a1.z, a1.w, w1.z, w1.w);
      if (i + 1 < count) {
        w0 = nw0;
        w1 = nw1;
        a0 = na0;
        a1 = na1;
      }
    }
  } else {
#pragma unroll 4
    for (int group = begin; group < begin + count; ++group) {
      load_weight(group, w0, w1);
      uint4 a0 = make_uint4(0, 0, 0, 0), a1 = make_uint4(0, 0, 0, 0);
      if (x_row) {
        const half* x = x_row + group * 16;
        a0 = __ldg(reinterpret_cast<const uint4*>(x));
        a1 = __ldg(reinterpret_cast<const uint4*>(x + 8));
      }
      MMA(accum[0], a0.x, a0.y, w0.x, w0.y);
      MMA(accum[1], a0.z, a0.w, w0.z, w0.w);
      MMA(accum[0], a1.x, a1.y, w1.x, w1.y);
      MMA(accum[1], a1.z, a1.w, w1.z, w1.w);
    }
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int out_row = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
    const int out_col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
    const int tile_quad = (Tile == 8) ? 0 : (quad & 1);
    partials[split][out_row * Tile + tile_quad * 8 + out_col] =
        accum[0][i] + accum[1][i];
  }
  __syncthreads();

  if (tid < m * Tile) {
    float value = 0.0f;
#pragma unroll
    for (int part = 0; part < Split; ++part) value += partials[part][tid];
    const int out_row = tid / Tile;
    const int out_col = tid % Tile;
    s_coeff[out_row][(out_col >> 1) & 1][out_col & 1][out_col >> 2] =
        __float2half_rn(value);
  }
  __syncthreads();

  const int total_vecs = m * VecsPerRow;
  if (tid < total_vecs) {
    const int r = tid / VecsPerRow;
    const int v = tid % VecsPerRow;
    const int g_local = v >> 1;
    const int col = blockIdx.x * (GroupsPerCta * 16) + v * 8;
    const int pos = (block_mask >= 0) ? (r & block_mask) : (r % block_size);

    const uint4 xv0 = __ldg(reinterpret_cast<const uint4*>(
        input + static_cast<int64_t>(r) * h + col));
    const uint4 bv0 = __ldg(reinterpret_cast<const uint4*>(base_s0 + col));
    const half2 d0 = __half2half2(s_coeff[r][0][0][g_local]);

    half2 acc0 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv0.x), d0),
                         *reinterpret_cast<const half2*>(&xv0.x));
    half2 acc1 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv0.y), d0),
                         *reinterpret_cast<const half2*>(&xv0.y));
    half2 acc2 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv0.z), d0),
                         *reinterpret_cast<const half2*>(&xv0.z));
    half2 acc3 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv0.w), d0),
                         *reinterpret_cast<const half2*>(&xv0.w));

    if (pos >= 1) {
      const uint4 xv1 = __ldg(reinterpret_cast<const uint4*>(
          input + static_cast<int64_t>(r - 1) * h + col));
      const uint4 bv1 = __ldg(reinterpret_cast<const uint4*>(
          base_s0 + static_cast<int64_t>(h) + col));
      const half2 d1 = __half2half2(s_coeff[r][0][1][g_local]);
      acc0 = __hadd2(
          acc0, __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv1.x), d1),
                        *reinterpret_cast<const half2*>(&xv1.x)));
      acc1 = __hadd2(
          acc1, __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv1.y), d1),
                        *reinterpret_cast<const half2*>(&xv1.y)));
      acc2 = __hadd2(
          acc2, __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv1.z), d1),
                        *reinterpret_cast<const half2*>(&xv1.z)));
      acc3 = __hadd2(
          acc3, __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv1.w), d1),
                        *reinterpret_cast<const half2*>(&xv1.w)));
    }
    if constexpr (HasOutScale) {
      const half2 os = __half2half2(out_scale_h);
      acc0 = __hmul2(acc0, os);
      acc1 = __hmul2(acc1, os);
      acc2 = __hmul2(acc2, os);
      acc3 = __hmul2(acc3, os);
    }
    uint4 out_u4;
    out_u4.x = *reinterpret_cast<const uint32_t*>(&acc0);
    out_u4.y = *reinterpret_cast<const uint32_t*>(&acc1);
    out_u4.z = *reinterpret_cast<const uint32_t*>(&acc2);
    out_u4.w = *reinterpret_cast<const uint32_t*>(&acc3);
    *reinterpret_cast<uint4*>(conv_out + static_cast<int64_t>(r) * h + col) =
        out_u4;
  }

  const int s1_tid = tid - 64;
  if (s1_tid >= 0 && s1_tid < m * 2) {
    const int r = s1_tid >> 1;
    const int tap = s1_tid & 1;
    half* dst = coeff_side1 + static_cast<int64_t>(r * 2 + tap) * num_groups +
                blockIdx.x * GroupsPerCta;
    if constexpr (GroupsPerCta == 2) {
      *reinterpret_cast<half2*>(dst) =
          *reinterpret_cast<const half2*>(&s_coeff[r][1][tap][0]);
    } else {
      *reinterpret_cast<uint2*>(dst) =
          *reinterpret_cast<const uint2*>(&s_coeff[r][1][tap][0]);
    }
  }
}

// Multi-batch (9 <= M <= 64) SM70 WMMA m16n16k16 fused conv_prepare kernel:
// 256 threads = 8-way intra-CTA K-split (ChunkK=128) reading row-major weight
// [2*2*num_groups, h] directly, writing coeff_side1 directly (zero strided
// cudaMemcpy2DAsync), and fusing side-0 grouped conv into conv_out (STACK: 0).
template <bool HasOutScale>
__global__ void __launch_bounds__(256, 3) dflash2_conv_prepare_wmma_sm70_kernel(
    half* __restrict__ conv_out, half* __restrict__ coeff_side1,
    const half* __restrict__ input, const half* __restrict__ weight,
    const half* __restrict__ base_s0, int m, int h, int num_groups,
    int block_size, int block_mask, half out_scale_h) {
  constexpr int kChunkK = 128;
  constexpr int kLd = kChunkK + 8;  // 136 halves (16B aligned, bank-free)
  constexpr size_t kLoopBytes = 32 * kLd * sizeof(half);  // 8704 B
  constexpr size_t kEpiBytes = 8 * 256 * sizeof(float);   // 8192 B
  alignas(16) __shared__ unsigned char
      raw_smem[kLoopBytes > kEpiBytes ? kLoopBytes : kEpiBytes];
  __shared__ __align__(16) half s_coeff[16][2][2][4];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int m_base = static_cast<int>(blockIdx.x) * 16;
  const int block_g = static_cast<int>(blockIdx.y);  // 4 groups per CTA

  half* const s_a = reinterpret_cast<half*>(raw_smem);
  half* const s_b = s_a + 16 * kLd;

  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc;
  nvcuda::wmma::fill_fragment(acc, 0.0f);

  const int ld_r = tid >> 4;   // 0..15
  const int ld_c8 = tid & 15;  // 0..15 (16 * 8 = 128 halves)
  const int gm_ld = m_base + ld_r;
  const int w_row = (ld_r >> 2) * num_groups + block_g * 4 + (ld_r & 3);

  for (int kb = 0; kb < h; kb += kChunkK) {
    uint4 av = make_uint4(0, 0, 0, 0);
    if (gm_ld < m) {
      av = __ldg(reinterpret_cast<const uint4*>(
          input + static_cast<size_t>(gm_ld) * h + kb + ld_c8 * 8));
    }
    *reinterpret_cast<uint4*>(s_a + ld_r * kLd + ld_c8 * 8) = av;
    const uint4 bv = __ldcs(reinterpret_cast<const uint4*>(
        weight + static_cast<size_t>(w_row) * h + kb + ld_c8 * 8));
    *reinterpret_cast<uint4*>(s_b + ld_r * kLd + ld_c8 * 8) = bv;
    __syncthreads();

    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half,
                           nvcuda::wmma::row_major>
        fa;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, half,
                           nvcuda::wmma::col_major>
        fb;
    nvcuda::wmma::load_matrix_sync(fa, s_a + warp * 16, kLd);
    nvcuda::wmma::load_matrix_sync(fb, s_b + warp * 16, kLd);
    nvcuda::wmma::mma_sync(acc, fa, fb, acc);
    __syncthreads();
  }

  float* const s_part = reinterpret_cast<float*>(raw_smem);
  nvcuda::wmma::store_matrix_sync(s_part + warp * 256, acc, 16,
                                  nvcuda::wmma::mem_row_major);
  __syncthreads();

  {
    const int r = tid >> 4;
    const int c = tid & 15;
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum += s_part[w * 256 + tid];
    s_coeff[r][c >> 3][(c >> 2) & 1][c & 3] = __float2half_rn(sum);
  }
  __syncthreads();

  if (tid < 128) {
    const int r = tid >> 3;  // 0..15
    const int gm = m_base + r;
    if (gm < m) {
      const int vec = tid & 7;       // 0..7 (8 uint4s = 64 halves)
      const int g_local = vec >> 1;  // 0..3
      const int col = block_g * 64 + vec * 8;
      const int pos = (block_mask >= 0) ? (gm & block_mask) : (gm % block_size);
      const uint4 xv0 = __ldg(reinterpret_cast<const uint4*>(
          input + static_cast<int64_t>(gm) * h + col));
      const uint4 bv0 = __ldg(reinterpret_cast<const uint4*>(base_s0 + col));
      const half2 d0 = __half2half2(s_coeff[r][0][0][g_local]);

      half2 acc0 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv0.x), d0),
                           *reinterpret_cast<const half2*>(&xv0.x));
      half2 acc1 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv0.y), d0),
                           *reinterpret_cast<const half2*>(&xv0.y));
      half2 acc2 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv0.z), d0),
                           *reinterpret_cast<const half2*>(&xv0.z));
      half2 acc3 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv0.w), d0),
                           *reinterpret_cast<const half2*>(&xv0.w));

      if (pos >= 1) {
        const uint4 xv1 = __ldg(reinterpret_cast<const uint4*>(
            input + static_cast<int64_t>(gm - 1) * h + col));
        const uint4 bv1 = __ldg(reinterpret_cast<const uint4*>(
            base_s0 + static_cast<int64_t>(h) + col));
        const half2 d1 = __half2half2(s_coeff[r][0][1][g_local]);
        acc0 = __hadd2(
            acc0, __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv1.x), d1),
                          *reinterpret_cast<const half2*>(&xv1.x)));
        acc1 = __hadd2(
            acc1, __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv1.y), d1),
                          *reinterpret_cast<const half2*>(&xv1.y)));
        acc2 = __hadd2(
            acc2, __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv1.z), d1),
                          *reinterpret_cast<const half2*>(&xv1.z)));
        acc3 = __hadd2(
            acc3, __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv1.w), d1),
                          *reinterpret_cast<const half2*>(&xv1.w)));
      }
      if constexpr (HasOutScale) {
        const half2 os = __half2half2(out_scale_h);
        acc0 = __hmul2(acc0, os);
        acc1 = __hmul2(acc1, os);
        acc2 = __hmul2(acc2, os);
        acc3 = __hmul2(acc3, os);
      }
      uint4 out_u4;
      out_u4.x = *reinterpret_cast<const uint32_t*>(&acc0);
      out_u4.y = *reinterpret_cast<const uint32_t*>(&acc1);
      out_u4.z = *reinterpret_cast<const uint32_t*>(&acc2);
      out_u4.w = *reinterpret_cast<const uint32_t*>(&acc3);
      *reinterpret_cast<uint4*>(conv_out + static_cast<int64_t>(gm) * h + col) =
          out_u4;
    }
  } else if (tid < 160) {
    const int s1_tid = tid - 128;  // 0..31
    const int r = s1_tid >> 1;
    const int gm = m_base + r;
    if (gm < m) {
      const int tap = s1_tid & 1;
      half* dst = coeff_side1 +
                  static_cast<int64_t>(gm * 2 + tap) * num_groups + block_g * 4;
      *reinterpret_cast<uint2*>(dst) =
          *reinterpret_cast<const uint2*>(&s_coeff[r][1][tap][0]);
    }
  }
}

void sm70_dflash2_conv_prepare_dispatch_out(
    torch::Tensor conv_out, torch::Tensor coeff_side1, torch::Tensor input,
    torch::Tensor packed_perm, torch::Tensor weight, torch::Tensor base_s0,
    int64_t block_size, int64_t num_groups, int64_t group_size, int64_t taps,
    int64_t tile, int64_t warps, double output_scale) {
  TORCH_CHECK(conv_out.is_cuda() && coeff_side1.is_cuda() && input.is_cuda() &&
              packed_perm.is_cuda() && weight.is_cuda() && base_s0.is_cuda());
  TORCH_CHECK(conv_out.scalar_type() == at::kHalf &&
              coeff_side1.scalar_type() == at::kHalf &&
              input.scalar_type() == at::kHalf &&
              packed_perm.scalar_type() == at::kHalf &&
              weight.scalar_type() == at::kHalf &&
              base_s0.scalar_type() == at::kHalf);
  TORCH_CHECK(conv_out.is_contiguous() && coeff_side1.is_contiguous() &&
              input.is_contiguous() && packed_perm.is_contiguous() &&
              weight.is_contiguous() && base_s0.is_contiguous());
  TORCH_CHECK(input.dim() == 2 && conv_out.sizes() == input.sizes() &&
              weight.dim() == 2 && base_s0.dim() == 2 &&
              coeff_side1.dim() == 3);
  const int m = static_cast<int>(input.size(0));
  const int h = static_cast<int>(input.size(1));
  const int n = static_cast<int>(weight.size(0));
  if (m == 0) return;
  TORCH_CHECK(taps == 2 && group_size == 16 && block_size >= 1 &&
              h == num_groups * group_size && weight.size(1) == h &&
              n == 2 * taps * num_groups && base_s0.size(0) == taps &&
              base_s0.size(1) == h && coeff_side1.size(0) == m &&
              coeff_side1.size(1) == taps && coeff_side1.size(2) == num_groups);
  const c10::cuda::CUDAGuard guard(input.device());
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 7 && props->minor == 0);
  auto stream = at::cuda::getCurrentCUDAStream().stream();

  const int split_per_warp = (tile == 8) ? 4 : 2;
  if (m >= 1 && m <= 8 &&
      ((tile == 8 && warps == 8) || (tile == 16 && warps == 16)) &&
      n % tile == 0 && h % (16 * warps * split_per_warp) == 0 &&
      packed_perm.numel() == static_cast<int64_t>(n) * h) {
    const half out_sc_h = __float2half_rn(static_cast<float>(output_scale));
    const bool has_out = (output_scale != 1.0);
    const int bs = static_cast<int>(block_size);
    const int bmask = ((bs & (bs - 1)) == 0) ? (bs - 1) : -1;
    if (tile == 8 && warps == 8) {
      if (has_out) {
        dflash2_conv_prepare_m8_sm70_kernel<8, 8, true>
            <<<n / 8, 256, 0, stream>>>(
                reinterpret_cast<half*>(conv_out.data_ptr()),
                reinterpret_cast<half*>(coeff_side1.data_ptr()),
                reinterpret_cast<const half*>(input.data_ptr()),
                reinterpret_cast<const half*>(packed_perm.data_ptr()),
                reinterpret_cast<const half*>(base_s0.data_ptr()), m, h,
                static_cast<int>(num_groups), bs, bmask, out_sc_h);
      } else {
        dflash2_conv_prepare_m8_sm70_kernel<8, 8, false>
            <<<n / 8, 256, 0, stream>>>(
                reinterpret_cast<half*>(conv_out.data_ptr()),
                reinterpret_cast<half*>(coeff_side1.data_ptr()),
                reinterpret_cast<const half*>(input.data_ptr()),
                reinterpret_cast<const half*>(packed_perm.data_ptr()),
                reinterpret_cast<const half*>(base_s0.data_ptr()), m, h,
                static_cast<int>(num_groups), bs, bmask, out_sc_h);
      }
    } else {
      if (has_out) {
        dflash2_conv_prepare_m8_sm70_kernel<16, 16, true>
            <<<n / 16, 512, 0, stream>>>(
                reinterpret_cast<half*>(conv_out.data_ptr()),
                reinterpret_cast<half*>(coeff_side1.data_ptr()),
                reinterpret_cast<const half*>(input.data_ptr()),
                reinterpret_cast<const half*>(packed_perm.data_ptr()),
                reinterpret_cast<const half*>(base_s0.data_ptr()), m, h,
                static_cast<int>(num_groups), bs, bmask, out_sc_h);
      } else {
        dflash2_conv_prepare_m8_sm70_kernel<16, 16, false>
            <<<n / 16, 512, 0, stream>>>(
                reinterpret_cast<half*>(conv_out.data_ptr()),
                reinterpret_cast<half*>(coeff_side1.data_ptr()),
                reinterpret_cast<const half*>(input.data_ptr()),
                reinterpret_cast<const half*>(packed_perm.data_ptr()),
                reinterpret_cast<const half*>(base_s0.data_ptr()), m, h,
                static_cast<int>(num_groups), bs, bmask, out_sc_h);
      }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  if (m >= 9 && m <= 64 && (num_groups % 4 == 0) && (h % 128 == 0) &&
      (reinterpret_cast<uintptr_t>(conv_out.data_ptr()) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(coeff_side1.data_ptr()) % 8 == 0) &&
      (reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(base_s0.data_ptr()) % 16 == 0)) {
    const half out_sc_h = __float2half_rn(static_cast<float>(output_scale));
    const bool has_out = (output_scale != 1.0);
    const int bs = static_cast<int>(block_size);
    const int bmask = ((bs & (bs - 1)) == 0) ? (bs - 1) : -1;
    const dim3 grid((m + 15) / 16, static_cast<int>(num_groups / 4));
    if (has_out) {
      dflash2_conv_prepare_wmma_sm70_kernel<true><<<grid, 256, 0, stream>>>(
          reinterpret_cast<half*>(conv_out.data_ptr()),
          reinterpret_cast<half*>(coeff_side1.data_ptr()),
          reinterpret_cast<const half*>(input.data_ptr()),
          reinterpret_cast<const half*>(weight.data_ptr()),
          reinterpret_cast<const half*>(base_s0.data_ptr()), m, h,
          static_cast<int>(num_groups), bs, bmask, out_sc_h);
    } else {
      dflash2_conv_prepare_wmma_sm70_kernel<false><<<grid, 256, 0, stream>>>(
          reinterpret_cast<half*>(conv_out.data_ptr()),
          reinterpret_cast<half*>(coeff_side1.data_ptr()),
          reinterpret_cast<const half*>(input.data_ptr()),
          reinterpret_cast<const half*>(weight.data_ptr()),
          reinterpret_cast<const half*>(base_s0.data_ptr()), m, h,
          static_cast<int>(num_groups), bs, bmask, out_sc_h);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  auto coeff_all = at::empty({m, n}, input.options());
  at::mm_out(coeff_all, input, weight.t());
  auto coeff_4d = coeff_all.view({m, 2, taps, num_groups});
  coeff_side1.copy_(coeff_4d.select(1, 1));
  sm70_dflash_grouped_conv_out(conv_out, input, coeff_4d.select(1, 0), base_s0,
                               block_size, num_groups, group_size, taps,
                               output_scale, c10::nullopt, 1.0);
}

// ============================================================================
// Wave-3 Track 4B.1: Fused CandidateSelector Sharded Prep + Tensor Core Scorer
// ============================================================================
__device__ __forceinline__ uint4 dflash2_hmul_u4(uint4 a, uint4 b) {
  uint4 out;
  const half2 h0 = __hmul2(*reinterpret_cast<const half2*>(&a.x),
                           *reinterpret_cast<const half2*>(&b.x));
  const half2 h1 = __hmul2(*reinterpret_cast<const half2*>(&a.y),
                           *reinterpret_cast<const half2*>(&b.y));
  const half2 h2 = __hmul2(*reinterpret_cast<const half2*>(&a.z),
                           *reinterpret_cast<const half2*>(&b.z));
  const half2 h3 = __hmul2(*reinterpret_cast<const half2*>(&a.w),
                           *reinterpret_cast<const half2*>(&b.w));
  out.x = *reinterpret_cast<const uint32_t*>(&h0);
  out.y = *reinterpret_cast<const uint32_t*>(&h1);
  out.z = *reinterpret_cast<const uint32_t*>(&h2);
  out.w = *reinterpret_cast<const uint32_t*>(&h3);
  return out;
}

template <int Warps, int Tile>
__global__
__launch_bounds__(Warps * 32, (Warps == 8) ? 4 : 1) void dflash2_selector_prep_sharded_kernel(
    half* __restrict__ hidden_out, half* __restrict__ lookup_out,
    const half* __restrict__ hidden_in, const half* __restrict__ packed_weight,
    const half* __restrict__ pred_table, const half* __restrict__ succ_table,
    const int64_t* __restrict__ candidate_ids,
    const int64_t* __restrict__ anchor_ids, int m_sel, int n_rank, int k_hidden,
    int steps, int top_k, int64_t vocab_size, int64_t sharded_start,
    int64_t rows_per_rank, int gemm_ctas, int total_lookup_rows) {
  if (blockIdx.x >= gemm_ctas) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int lookup_idx = (blockIdx.x - gemm_ctas) * Warps + warp;
    if (lookup_idx >= total_lookup_rows) return;

    const int rows_succ_per_b = steps * top_k;
    const int rows_pred_per_b = 1 + (steps - 1) * top_k;
    const int rows_per_b = rows_succ_per_b + rows_pred_per_b;
    const int b = lookup_idx / rows_per_b;
    const int rem = lookup_idx % rows_per_b;

    int64_t raw_id;
    const half* table;
    if (rem < rows_succ_per_b) {
      raw_id = __ldg(candidate_ids + static_cast<int64_t>(b) * rows_succ_per_b +
                     rem);
      table = succ_table;
    } else {
      const int prem = rem - rows_succ_per_b;
      if (prem == 0) {
        raw_id = __ldg(anchor_ids + b);
      } else {
        raw_id = __ldg(candidate_ids +
                       static_cast<int64_t>(b) * rows_succ_per_b + (prem - 1));
      }
      table = pred_table;
    }
    const int64_t clamped =
        raw_id < 0 ? 0 : (raw_id >= vocab_size ? (vocab_size - 1) : raw_id);
    const int64_t local_id = clamped - sharded_start;
    uint4 val = make_uint4(0, 0, 0, 0);
    if (local_id >= 0 && local_id < rows_per_rank) {
      val =
          __ldg(reinterpret_cast<const uint4*>(table + local_id * 256) + lane);
    }
    reinterpret_cast<uint4*>(lookup_out + static_cast<int64_t>(lookup_idx) *
                                              256)[lane] = val;
    return;
  }

  constexpr int SplitPerWarp = (Tile == 8) ? 4 : 2;
  constexpr int Split = Warps * SplitPerWarp;
  __shared__ float partials[Split][8 * Tile];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int quad = (lane >> 2) & 3;
  const int split = warp * SplitPerWarp + ((Tile == 8) ? quad : (quad >> 1));
  const int slot = (Tile == 8) ? ((lane & 3) | ((lane & 16) >> 2))
                               : ((lane & 7) | ((lane & 16) >> 1));
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int groups = k_hidden / 16;
  const int count = groups / Split;
  const int begin = split * count;
  float accum[2][8] = {};
  uint4 w0, w1;
  auto load_weight = [&](int group, uint4& first, uint4& second) {
    const half* ptr =
        packed_weight +
        ((static_cast<size_t>(blockIdx.x) * groups + group) * Tile + slot) * 16;
    first = __ldcs(reinterpret_cast<const uint4*>(ptr));
    second = __ldcs(reinterpret_cast<const uint4*>(ptr + 8));
  };
  const half* x_row = (row < m_sel)
                          ? (hidden_in + static_cast<size_t>(row) * k_hidden)
                          : nullptr;
  if constexpr (Warps == 16) {
    auto load_a = [&](int group, uint4& first, uint4& second) {
      if (x_row) {
        const half* x = x_row + group * 16;
        first = __ldg(reinterpret_cast<const uint4*>(x));
        second = __ldg(reinterpret_cast<const uint4*>(x + 8));
      } else {
        first = make_uint4(0, 0, 0, 0);
        second = make_uint4(0, 0, 0, 0);
      }
    };
    uint4 a0, a1;
    if (count > 0) {
      load_weight(begin, w0, w1);
      load_a(begin, a0, a1);
    }
    for (int i = 0; i < count; ++i) {
      uint4 nw0, nw1, na0, na1;
      if (i + 1 < count) {
        load_weight(begin + i + 1, nw0, nw1);
        load_a(begin + i + 1, na0, na1);
      }
      MMA(accum[0], a0.x, a0.y, w0.x, w0.y);
      MMA(accum[1], a0.z, a0.w, w0.z, w0.w);
      MMA(accum[0], a1.x, a1.y, w1.x, w1.y);
      MMA(accum[1], a1.z, a1.w, w1.z, w1.w);
      if (i + 1 < count) {
        w0 = nw0;
        w1 = nw1;
        a0 = na0;
        a1 = na1;
      }
    }
  } else {
#pragma unroll 4
    for (int group = begin; group < begin + count; ++group) {
      load_weight(group, w0, w1);
      uint4 a0 = make_uint4(0, 0, 0, 0), a1 = make_uint4(0, 0, 0, 0);
      if (x_row) {
        const half* x = x_row + group * 16;
        a0 = __ldg(reinterpret_cast<const uint4*>(x));
        a1 = __ldg(reinterpret_cast<const uint4*>(x + 8));
      }
      MMA(accum[0], a0.x, a0.y, w0.x, w0.y);
      MMA(accum[1], a0.z, a0.w, w0.z, w0.w);
      MMA(accum[0], a1.x, a1.y, w1.x, w1.y);
      MMA(accum[1], a1.z, a1.w, w1.z, w1.w);
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int out_row = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
    const int out_col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
    const int tile_quad = (Tile == 8) ? 0 : (quad & 1);
    partials[split][out_row * Tile + tile_quad * 8 + out_col] =
        accum[0][i] + accum[1][i];
  }
  __syncthreads();
  for (int element = threadIdx.x; element < m_sel * Tile;
       element += blockDim.x) {
    float value = 0.0f;
#pragma unroll
    for (int part = 0; part < Split; ++part) value += partials[part][element];
    const int out_row = element / Tile;
    const int out_col = element % Tile;
    hidden_out[static_cast<size_t>(out_row) * n_rank + blockIdx.x * Tile +
               out_col] = __float2half_rn(value);
  }
}

template <bool Sharded>
__global__ __launch_bounds__(128, 4) void dflash2_score_edges_k16_r256_kernel(
    float* __restrict__ scores_out, const half* __restrict__ hidden,
    const float* __restrict__ unary_logits,
    const half* __restrict__ lookup_reduced,
    const half* __restrict__ pred_table, const half* __restrict__ succ_table,
    const int64_t* __restrict__ candidate_ids,
    const int64_t* __restrict__ anchor_ids, int steps, int64_t vocab_size) {
  __shared__ __align__(16) half s_pred[16][264];
  __shared__ __align__(16) half s_succ[16][264];

  const int bl = blockIdx.x;
  const int b = bl / steps;
  const int l = bl % steps;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const uint4 h_vec = __ldg(
      reinterpret_cast<const uint4*>(hidden + static_cast<int64_t>(bl) * 256) +
      lane);

  const int rows_succ_per_b = steps * 16;
  const int rows_pred_per_b = 1 + (steps - 1) * 16;
  const int rows_per_b = rows_succ_per_b + rows_pred_per_b;

#pragma unroll
  for (int iter = 0; iter < 4; ++iter) {
    const int c = iter * 4 + warp;
    const half* src;
    if constexpr (Sharded) {
      src = lookup_reduced +
            static_cast<int64_t>(b * rows_per_b + l * 16 + c) * 256;
    } else {
      int64_t cid = __ldg(candidate_ids + static_cast<int64_t>(bl) * 16 + c);
      cid = cid < 0 ? 0 : (cid >= vocab_size ? (vocab_size - 1) : cid);
      src = succ_table + cid * 256;
    }
    *reinterpret_cast<uint4*>(&s_succ[c][lane * 8]) =
        __ldg(reinterpret_cast<const uint4*>(src) + lane);
  }

  if (l == 0) {
    const half* src;
    if constexpr (Sharded) {
      src = lookup_reduced +
            static_cast<int64_t>(b * rows_per_b + rows_succ_per_b) * 256;
    } else {
      int64_t aid = __ldg(anchor_ids + b);
      aid = aid < 0 ? 0 : (aid >= vocab_size ? (vocab_size - 1) : aid);
      src = pred_table + aid * 256;
    }
    const uint4 pv_scaled = dflash2_hmul_u4(
        __ldg(reinterpret_cast<const uint4*>(src) + lane), h_vec);
#pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
      *reinterpret_cast<uint4*>(&s_pred[iter * 4 + warp][lane * 8]) = pv_scaled;
    }
  } else {
#pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
      const int p = iter * 4 + warp;
      const half* src;
      if constexpr (Sharded) {
        src = lookup_reduced +
              static_cast<int64_t>(b * rows_per_b + rows_succ_per_b + 1 +
                                   (l - 1) * 16 + p) *
                  256;
      } else {
        int64_t pid =
            __ldg(candidate_ids + static_cast<int64_t>(bl - 1) * 16 + p);
        pid = pid < 0 ? 0 : (pid >= vocab_size ? (vocab_size - 1) : pid);
        src = pred_table + pid * 256;
      }
      const uint4 pv = __ldg(reinterpret_cast<const uint4*>(src) + lane);
      *reinterpret_cast<uint4*>(&s_pred[p][lane * 8]) =
          dflash2_hmul_u4(pv, h_vec);
    }
  }
  __syncthreads();

  if (warp == 0) {
    const int qp = (lane >> 2) & 3;
    const int idx8 = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int p_row = ((qp >> 1) * 8) + idx8;
    const int c_row = ((qp & 1) * 8) + idx8;
    float accum[8] = {};
#pragma unroll
    for (int g = 0; g < 16; ++g) {
      const uint4 a0 = *reinterpret_cast<const uint4*>(&s_pred[p_row][g * 16]);
      const uint4 a1 =
          *reinterpret_cast<const uint4*>(&s_pred[p_row][g * 16 + 8]);
      const uint4 b0 = *reinterpret_cast<const uint4*>(&s_succ[c_row][g * 16]);
      const uint4 b1 =
          *reinterpret_cast<const uint4*>(&s_succ[c_row][g * 16 + 8]);
      MMA(accum, a0.x, a0.y, b0.x, b0.y);
      MMA(accum, a0.z, a0.w, b0.z, b0.w);
      MMA(accum, a1.x, a1.y, b1.x, b1.y);
      MMA(accum, a1.z, a1.w, b1.z, b1.w);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r_out =
          ((qp >> 1) * 8) + (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
      const int c_out =
          ((qp & 1) * 8) + (i & 1) + (((lane >> 1) & 1) << 1) + ((i >> 2) << 2);
      const float u =
          __ldg(unary_logits + static_cast<int64_t>(bl) * 16 + c_out);
      scores_out[(static_cast<int64_t>(bl) * 16 + r_out) * 16 + c_out] =
          u + __half2float(__float2half_rn(accum[i]));
    }
  }
}

// Multi-batch (9 <= M_sel <= 64) SM70 WMMA m16n16k16 fused selector prep +
// sharded codebook lookup in 1 launch (8-way intra-CTA K-split, STACK: 0).
__global__ void __launch_bounds__(256, 3)
    dflash2_selector_prep_sharded_wmma_kernel(
        half* __restrict__ hidden_out, half* __restrict__ lookup_out,
        const half* __restrict__ hidden_in, const half* __restrict__ weight,
        const half* __restrict__ pred_table,
        const half* __restrict__ succ_table,
        const int64_t* __restrict__ candidate_ids,
        const int64_t* __restrict__ anchor_ids, int m_sel, int k_hidden,
        int steps, int top_k, int64_t vocab_size, int64_t sharded_start,
        int64_t rows_per_rank, int gemm_ctas, int total_lookup_rows) {
  if (blockIdx.x >= gemm_ctas) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int lookup_idx = (blockIdx.x - gemm_ctas) * 8 + warp;
    if (lookup_idx >= total_lookup_rows) return;

    const int rows_succ_per_b = steps * top_k;
    const int rows_pred_per_b = 1 + (steps - 1) * top_k;
    const int rows_per_b = rows_succ_per_b + rows_pred_per_b;
    const int b = lookup_idx / rows_per_b;
    const int rem = lookup_idx % rows_per_b;

    int64_t raw_id;
    const half* table;
    if (rem < rows_succ_per_b) {
      raw_id = __ldg(candidate_ids + static_cast<int64_t>(b) * rows_succ_per_b +
                     rem);
      table = succ_table;
    } else {
      const int prem = rem - rows_succ_per_b;
      if (prem == 0) {
        raw_id = __ldg(anchor_ids + b);
      } else {
        raw_id = __ldg(candidate_ids +
                       static_cast<int64_t>(b) * rows_succ_per_b + (prem - 1));
      }
      table = pred_table;
    }
    const int64_t clamped =
        raw_id < 0 ? 0 : (raw_id >= vocab_size ? (vocab_size - 1) : raw_id);
    const int64_t local_id = clamped - sharded_start;
    uint4 val = make_uint4(0, 0, 0, 0);
    if (local_id >= 0 && local_id < rows_per_rank) {
      val =
          __ldg(reinterpret_cast<const uint4*>(table + local_id * 256) + lane);
    }
    reinterpret_cast<uint4*>(lookup_out + static_cast<int64_t>(lookup_idx) *
                                              256)[lane] = val;
    return;
  }

  constexpr int kChunkK = 128;
  constexpr int kLd = kChunkK + 8;                        // 136 halves
  constexpr size_t kLoopBytes = 32 * kLd * sizeof(half);  // 8704 B
  constexpr size_t kEpiBytes = 8 * 256 * sizeof(float);   // 8192 B
  alignas(16) __shared__ unsigned char
      raw_smem[kLoopBytes > kEpiBytes ? kLoopBytes : kEpiBytes];
  half* const s_a = reinterpret_cast<half*>(raw_smem);
  half* const s_b = s_a + 16 * kLd;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int m_base = static_cast<int>(blockIdx.x >> 4) * 16;
  const int n_base = static_cast<int>(blockIdx.x & 15) * 16;

  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc;
  nvcuda::wmma::fill_fragment(acc, 0.0f);

  const int ld_r = tid >> 4;
  const int ld_c8 = tid & 15;
  const int gm = m_base + ld_r;
  const int gn = n_base + ld_r;

  for (int kb = 0; kb < k_hidden; kb += kChunkK) {
    uint4 av = make_uint4(0, 0, 0, 0);
    if (gm < m_sel) {
      av = __ldg(reinterpret_cast<const uint4*>(
          hidden_in + static_cast<size_t>(gm) * k_hidden + kb + ld_c8 * 8));
    }
    *reinterpret_cast<uint4*>(s_a + ld_r * kLd + ld_c8 * 8) = av;
    const uint4 bv = __ldcs(reinterpret_cast<const uint4*>(
        weight + static_cast<size_t>(gn) * k_hidden + kb + ld_c8 * 8));
    *reinterpret_cast<uint4*>(s_b + ld_r * kLd + ld_c8 * 8) = bv;
    __syncthreads();

    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half,
                           nvcuda::wmma::row_major>
        fa;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, half,
                           nvcuda::wmma::col_major>
        fb;
    nvcuda::wmma::load_matrix_sync(fa, s_a + warp * 16, kLd);
    nvcuda::wmma::load_matrix_sync(fb, s_b + warp * 16, kLd);
    nvcuda::wmma::mma_sync(acc, fa, fb, acc);
    __syncthreads();
  }

  float* const s_part = reinterpret_cast<float*>(raw_smem);
  nvcuda::wmma::store_matrix_sync(s_part + warp * 256, acc, 16,
                                  nvcuda::wmma::mem_row_major);
  __syncthreads();

  if (tid < 32) {
    const int r = tid >> 1;
    const int out_gm = m_base + r;
    if (out_gm < m_sel) {
      const int c8 = (tid & 1) * 8;
      float f[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int idx = r * 16 + c8 + i;
        f[i] = s_part[idx] + s_part[256 + idx] + s_part[512 + idx] +
               s_part[768 + idx] + s_part[1024 + idx] + s_part[1280 + idx] +
               s_part[1536 + idx] + s_part[1792 + idx];
      }
      *reinterpret_cast<uint4*>(hidden_out + static_cast<size_t>(out_gm) * 256 +
                                n_base + c8) = pack_f8_to_u4(f);
    }
  }
}

void sm70_dflash2_selector_prep_sharded_out(
    torch::Tensor hidden_out, torch::Tensor lookup_out, torch::Tensor hidden_in,
    torch::Tensor packed_weight, torch::Tensor weight, torch::Tensor pred_table,
    torch::Tensor succ_table, torch::Tensor candidate_ids,
    torch::Tensor anchor_ids, int64_t vocab_size, int64_t sharded_start) {
  TORCH_CHECK(
      hidden_out.is_cuda() && lookup_out.is_cuda() && hidden_in.is_cuda() &&
      packed_weight.is_cuda() && weight.is_cuda() && pred_table.is_cuda() &&
      succ_table.is_cuda() && candidate_ids.is_cuda() && anchor_ids.is_cuda());
  TORCH_CHECK(hidden_out.scalar_type() == at::kHalf &&
              lookup_out.scalar_type() == at::kHalf &&
              hidden_in.scalar_type() == at::kHalf &&
              packed_weight.scalar_type() == at::kHalf &&
              weight.scalar_type() == at::kHalf &&
              pred_table.scalar_type() == at::kHalf &&
              succ_table.scalar_type() == at::kHalf &&
              candidate_ids.scalar_type() == at::kLong &&
              anchor_ids.scalar_type() == at::kLong);
  TORCH_CHECK(hidden_out.is_contiguous() && lookup_out.is_contiguous() &&
              hidden_in.is_contiguous() && packed_weight.is_contiguous() &&
              weight.is_contiguous() && pred_table.is_contiguous() &&
              succ_table.is_contiguous() && candidate_ids.is_contiguous() &&
              anchor_ids.is_contiguous());
  TORCH_CHECK(candidate_ids.dim() == 3 && anchor_ids.dim() == 1 &&
              hidden_in.dim() == 2 && hidden_out.dim() == 2 &&
              lookup_out.dim() == 2 && weight.dim() == 2 &&
              pred_table.dim() == 2 && succ_table.dim() == 2);
  const int batch = static_cast<int>(candidate_ids.size(0));
  const int steps = static_cast<int>(candidate_ids.size(1));
  const int top_k = static_cast<int>(candidate_ids.size(2));
  const int m_sel = batch * steps;
  if (m_sel == 0) return;
  const int k_hidden = static_cast<int>(hidden_in.size(1));
  const int n_rank = static_cast<int>(weight.size(0));
  const int total_lookup_rows =
      batch * (steps * top_k + 1 + (steps - 1) * top_k);
  TORCH_CHECK(steps >= 1 && top_k >= 1 && vocab_size >= 1 && n_rank == 256 &&
              anchor_ids.size(0) == batch && hidden_in.size(0) == m_sel &&
              hidden_out.size(0) == m_sel && hidden_out.size(1) == 256 &&
              weight.size(1) == k_hidden && pred_table.size(1) == 256 &&
              succ_table.sizes() == pred_table.sizes() &&
              lookup_out.size(0) == total_lookup_rows &&
              lookup_out.size(1) == 256);

  const c10::cuda::CUDAGuard guard(hidden_in.device());
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 7 && props->minor == 0);
  auto stream = at::cuda::getCurrentCUDAStream().stream();

  if (m_sel >= 1 && m_sel <= 8 && (k_hidden == 2048 || k_hidden == 5120) &&
      packed_weight.numel() == static_cast<int64_t>(n_rank) * k_hidden) {
    const int gemm_ctas = n_rank / 8;
    if (k_hidden == 2048) {
      const int lookup_ctas = (total_lookup_rows + 7) / 8;
      dflash2_selector_prep_sharded_kernel<8, 8>
          <<<gemm_ctas + lookup_ctas, 256, 0, stream>>>(
              reinterpret_cast<half*>(hidden_out.data_ptr()),
              reinterpret_cast<half*>(lookup_out.data_ptr()),
              reinterpret_cast<const half*>(hidden_in.data_ptr()),
              reinterpret_cast<const half*>(packed_weight.data_ptr()),
              reinterpret_cast<const half*>(pred_table.data_ptr()),
              reinterpret_cast<const half*>(succ_table.data_ptr()),
              candidate_ids.data_ptr<int64_t>(), anchor_ids.data_ptr<int64_t>(),
              m_sel, n_rank, k_hidden, steps, top_k, vocab_size, sharded_start,
              pred_table.size(0), gemm_ctas, total_lookup_rows);
    } else {
      const int lookup_ctas = (total_lookup_rows + 15) / 16;
      dflash2_selector_prep_sharded_kernel<16, 8>
          <<<gemm_ctas + lookup_ctas, 512, 0, stream>>>(
              reinterpret_cast<half*>(hidden_out.data_ptr()),
              reinterpret_cast<half*>(lookup_out.data_ptr()),
              reinterpret_cast<const half*>(hidden_in.data_ptr()),
              reinterpret_cast<const half*>(packed_weight.data_ptr()),
              reinterpret_cast<const half*>(pred_table.data_ptr()),
              reinterpret_cast<const half*>(succ_table.data_ptr()),
              candidate_ids.data_ptr<int64_t>(), anchor_ids.data_ptr<int64_t>(),
              m_sel, n_rank, k_hidden, steps, top_k, vocab_size, sharded_start,
              pred_table.size(0), gemm_ctas, total_lookup_rows);
    }
  } else if (m_sel >= 9 && m_sel <= 64 && (k_hidden % 128 == 0) &&
             (reinterpret_cast<uintptr_t>(hidden_out.data_ptr()) % 16 == 0) &&
             (reinterpret_cast<uintptr_t>(lookup_out.data_ptr()) % 16 == 0) &&
             (reinterpret_cast<uintptr_t>(hidden_in.data_ptr()) % 16 == 0) &&
             (reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16 == 0) &&
             (reinterpret_cast<uintptr_t>(pred_table.data_ptr()) % 16 == 0) &&
             (reinterpret_cast<uintptr_t>(succ_table.data_ptr()) % 16 == 0)) {
    const int gemm_ctas = ((m_sel + 15) / 16) * 16;
    const int lookup_ctas = (total_lookup_rows + 7) / 8;
    dflash2_selector_prep_sharded_wmma_kernel<<<gemm_ctas + lookup_ctas, 256, 0,
                                                stream>>>(
        reinterpret_cast<half*>(hidden_out.data_ptr()),
        reinterpret_cast<half*>(lookup_out.data_ptr()),
        reinterpret_cast<const half*>(hidden_in.data_ptr()),
        reinterpret_cast<const half*>(weight.data_ptr()),
        reinterpret_cast<const half*>(pred_table.data_ptr()),
        reinterpret_cast<const half*>(succ_table.data_ptr()),
        candidate_ids.data_ptr<int64_t>(), anchor_ids.data_ptr<int64_t>(),
        m_sel, k_hidden, steps, top_k, vocab_size, sharded_start,
        pred_table.size(0), gemm_ctas, total_lookup_rows);
  } else {
    at::mm_out(hidden_out, hidden_in, weight.t());
    const int lookup_ctas = (total_lookup_rows + 7) / 8;
    dflash2_selector_prep_sharded_kernel<8, 8><<<lookup_ctas, 256, 0, stream>>>(
        nullptr, reinterpret_cast<half*>(lookup_out.data_ptr()), nullptr,
        nullptr, reinterpret_cast<const half*>(pred_table.data_ptr()),
        reinterpret_cast<const half*>(succ_table.data_ptr()),
        candidate_ids.data_ptr<int64_t>(), anchor_ids.data_ptr<int64_t>(),
        m_sel, n_rank, k_hidden, steps, top_k, vocab_size, sharded_start,
        pred_table.size(0), 0, total_lookup_rows);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm70_dflash2_score_edges_out(
    torch::Tensor scores_out, torch::Tensor hidden, torch::Tensor unary_logits,
    c10::optional<torch::Tensor> lookup_reduced, torch::Tensor pred_table,
    torch::Tensor succ_table, torch::Tensor candidate_ids,
    torch::Tensor anchor_ids, int64_t vocab_size) {
  TORCH_CHECK(scores_out.is_cuda() && hidden.is_cuda() &&
              unary_logits.is_cuda() && candidate_ids.is_cuda() &&
              anchor_ids.is_cuda());
  TORCH_CHECK(scores_out.scalar_type() == at::kFloat &&
              hidden.scalar_type() == at::kHalf &&
              unary_logits.scalar_type() == at::kFloat &&
              candidate_ids.scalar_type() == at::kLong &&
              anchor_ids.scalar_type() == at::kLong);
  TORCH_CHECK(scores_out.is_contiguous() && hidden.is_contiguous() &&
              unary_logits.is_contiguous() && candidate_ids.is_contiguous() &&
              anchor_ids.is_contiguous());
  TORCH_CHECK(candidate_ids.dim() == 3 &&
              unary_logits.sizes() == candidate_ids.sizes() &&
              anchor_ids.dim() == 1 && hidden.dim() == 2 &&
              scores_out.dim() == 4);
  const int batch = static_cast<int>(candidate_ids.size(0));
  const int steps = static_cast<int>(candidate_ids.size(1));
  const int top_k = static_cast<int>(candidate_ids.size(2));
  const int bl = batch * steps;
  if (bl == 0) return;
  TORCH_CHECK(steps >= 1 && top_k == 16 && vocab_size >= 1 &&
              anchor_ids.size(0) == batch && hidden.size(0) == bl &&
              hidden.size(1) == 256 && scores_out.size(0) == batch &&
              scores_out.size(1) == steps && scores_out.size(2) == 16 &&
              scores_out.size(3) == 16);

  const c10::cuda::CUDAGuard guard(hidden.device());
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 7 && props->minor == 0);
  auto stream = at::cuda::getCurrentCUDAStream().stream();

  if (lookup_reduced.has_value()) {
    const int total_lookup_rows = batch * (steps * 16 + 1 + (steps - 1) * 16);
    TORCH_CHECK(lookup_reduced->is_cuda() &&
                lookup_reduced->scalar_type() == at::kHalf &&
                lookup_reduced->is_contiguous() && lookup_reduced->dim() == 2 &&
                lookup_reduced->size(0) == total_lookup_rows &&
                lookup_reduced->size(1) == 256);
    dflash2_score_edges_k16_r256_kernel<true><<<bl, 128, 0, stream>>>(
        scores_out.data_ptr<float>(),
        reinterpret_cast<const half*>(hidden.data_ptr()),
        unary_logits.data_ptr<float>(),
        reinterpret_cast<const half*>(lookup_reduced->data_ptr()), nullptr,
        nullptr, nullptr, nullptr, steps, vocab_size);
  } else {
    TORCH_CHECK(pred_table.is_cuda() && succ_table.is_cuda() &&
                pred_table.scalar_type() == at::kHalf &&
                succ_table.scalar_type() == at::kHalf &&
                pred_table.is_contiguous() && succ_table.is_contiguous() &&
                pred_table.dim() == 2 && succ_table.dim() == 2 &&
                pred_table.size(0) >= vocab_size && pred_table.size(1) == 256 &&
                succ_table.size(0) >= vocab_size && succ_table.size(1) == 256);
    dflash2_score_edges_k16_r256_kernel<false><<<bl, 128, 0, stream>>>(
        scores_out.data_ptr<float>(),
        reinterpret_cast<const half*>(hidden.data_ptr()),
        unary_logits.data_ptr<float>(), nullptr,
        reinterpret_cast<const half*>(pred_table.data_ptr()),
        reinterpret_cast<const half*>(succ_table.data_ptr()),
        candidate_ids.data_ptr<int64_t>(), anchor_ids.data_ptr<int64_t>(),
        steps, vocab_size);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ============================================================================
// Wave-3 Track 4B.2: Fused Context KV Permute + Layered K-RMSNorm + NeoX RoPE
// and Batched Multi-Layer Paged KV Store (zero-alloc cmem[0] pointer table)
// ============================================================================
template <typename PosT, typename CacheT>
__global__ __launch_bounds__(128, 8) void dflash2_context_kv_post_d128_kernel(
    half* __restrict__ all_k_out, half* __restrict__ all_v_out,
    const half* __restrict__ all_kv_flat,
    const half* __restrict__ k_norm_weight, const PosT* __restrict__ positions,
    const CacheT* __restrict__ cos_sin, int num_ctx, int num_layers, int nkv,
    int64_t cache_rows, float eps) {
  const int item = blockIdx.x * 8 + (threadIdx.x >> 4);
  const int total_items = num_layers * num_ctx * nkv;
  if (item >= total_items) return;

  const int hlane = threadIdx.x & 15;
  const int h = item % nkv;
  const int lt = item / nkv;
  const int tok = lt % num_ctx;
  const int layer = lt / num_ctx;

  const int64_t kv_stride_kv = static_cast<int64_t>(nkv) * 128;
  const int64_t kv_stride_layer = 2 * kv_stride_kv;
  const int64_t kv_stride_tok =
      static_cast<int64_t>(num_layers) * kv_stride_layer;
  const int64_t base_k_in = tok * kv_stride_tok + layer * kv_stride_layer +
                            static_cast<int64_t>(h) * 128;
  const int64_t base_v_in = base_k_in + kv_stride_kv;
  const int64_t dst_off = static_cast<int64_t>(item) * 128;

  const uint4 vv =
      __ldg(reinterpret_cast<const uint4*>(all_kv_flat + base_v_in) + hlane);
  reinterpret_cast<uint4*>(all_v_out + dst_off)[hlane] = vv;

  const uint4 kv =
      __ldg(reinterpret_cast<const uint4*>(all_kv_flat + base_k_in) + hlane);
  float xf[8];
  unpack_u4_to_f8(kv, xf);
  float sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) sq += xf[i] * xf[i];
#pragma unroll
  for (int s = 8; s > 0; s >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, s);
  const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

  const uint4 wv =
      __ldg(reinterpret_cast<const uint4*>(k_norm_weight +
                                           static_cast<int64_t>(layer) * 128) +
            hlane);
  float wf[8], nf[8];
  unpack_u4_to_f8(wv, wf);
#pragma unroll
  for (int i = 0; i < 8; ++i) nf[i] = xf[i] * inv_rms * wf[i];

  const uint4 normed_u4 = pack_f8_to_u4(nf);
  uint4 mate_u4;
  mate_u4.x = __shfl_xor_sync(0xffffffffu, normed_u4.x, 8);
  mate_u4.y = __shfl_xor_sync(0xffffffffu, normed_u4.y, 8);
  mate_u4.z = __shfl_xor_sync(0xffffffffu, normed_u4.z, 8);
  mate_u4.w = __shfl_xor_sync(0xffffffffu, normed_u4.w, 8);

  float self_f[8], mate_f[8];
  unpack_u4_to_f8(normed_u4, self_f);
  unpack_u4_to_f8(mate_u4, mate_f);

  int64_t pos = static_cast<int64_t>(__ldg(positions + tok));
  if (pos < 0) pos += cache_rows;
  float cf[8] = {}, sf[8] = {};
  if (pos >= 0 && pos < cache_rows) {
    const int rot_base = (hlane & 7) * 8;
    const CacheT* cs_row = cos_sin + pos * 128;
    if constexpr (sizeof(CacheT) == 2) {
      unpack_u4_to_f8(__ldg(reinterpret_cast<const uint4*>(cs_row + rot_base)),
                      cf);
      unpack_u4_to_f8(
          __ldg(reinterpret_cast<const uint4*>(cs_row + 64 + rot_base)), sf);
    } else {
      const float4 c0 =
          __ldg(reinterpret_cast<const float4*>(cs_row + rot_base));
      const float4 c1 =
          __ldg(reinterpret_cast<const float4*>(cs_row + rot_base + 4));
      const float4 s0 =
          __ldg(reinterpret_cast<const float4*>(cs_row + 64 + rot_base));
      const float4 s1 =
          __ldg(reinterpret_cast<const float4*>(cs_row + 64 + rot_base + 4));
      cf[0] = c0.x;
      cf[1] = c0.y;
      cf[2] = c0.z;
      cf[3] = c0.w;
      cf[4] = c1.x;
      cf[5] = c1.y;
      cf[6] = c1.z;
      cf[7] = c1.w;
      sf[0] = s0.x;
      sf[1] = s0.y;
      sf[2] = s0.z;
      sf[3] = s0.w;
      sf[4] = s1.x;
      sf[5] = s1.y;
      sf[6] = s1.z;
      sf[7] = s1.w;
    }
  }
  float out_f[8];
  if (hlane < 8) {
#pragma unroll
    for (int i = 0; i < 8; ++i)
      out_f[i] = self_f[i] * cf[i] - mate_f[i] * sf[i];
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i)
      out_f[i] = self_f[i] * cf[i] + mate_f[i] * sf[i];
  }
  reinterpret_cast<uint4*>(all_k_out + dst_off)[hlane] = pack_f8_to_u4(out_f);
}

void sm70_dflash2_context_kv_post_out(torch::Tensor all_k_out,
                                      torch::Tensor all_v_out,
                                      torch::Tensor all_kv_flat,
                                      torch::Tensor k_norm_weight,
                                      torch::Tensor positions,
                                      torch::Tensor cos_sin, double eps) {
  TORCH_CHECK(all_k_out.is_cuda() && all_v_out.is_cuda() &&
              all_kv_flat.is_cuda() && k_norm_weight.is_cuda() &&
              positions.is_cuda() && cos_sin.is_cuda());
  TORCH_CHECK(all_k_out.scalar_type() == at::kHalf &&
              all_v_out.scalar_type() == at::kHalf &&
              all_kv_flat.scalar_type() == at::kHalf &&
              k_norm_weight.scalar_type() == at::kHalf);
  TORCH_CHECK(all_k_out.is_contiguous() && all_v_out.is_contiguous() &&
              all_kv_flat.is_contiguous() && k_norm_weight.is_contiguous() &&
              positions.is_contiguous() && cos_sin.is_contiguous());
  TORCH_CHECK(all_k_out.dim() == 4 && all_v_out.sizes() == all_k_out.sizes() &&
              all_kv_flat.dim() == 2 && k_norm_weight.dim() == 2 &&
              positions.dim() == 1 && cos_sin.dim() == 2);
  const int num_layers = static_cast<int>(all_k_out.size(0));
  const int num_ctx = static_cast<int>(all_k_out.size(1));
  const int nkv = static_cast<int>(all_k_out.size(2));
  const int hd = static_cast<int>(all_k_out.size(3));
  const int total_items = num_layers * num_ctx * nkv;
  if (total_items == 0) return;
  TORCH_CHECK(hd == 128 && cos_sin.size(1) == 128 &&
              k_norm_weight.size(0) == num_layers &&
              k_norm_weight.size(1) == 128 && positions.size(0) == num_ctx &&
              all_kv_flat.size(0) == num_ctx &&
              all_kv_flat.size(1) == num_layers * 2 * nkv * 128);

  const c10::cuda::CUDAGuard guard(all_kv_flat.device());
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  const int grid = (total_items + 7) / 8;
  const float eps_f = static_cast<float>(eps);
  const int64_t cache_rows = cos_sin.size(0);

  if (positions.scalar_type() == at::kLong) {
    if (cos_sin.scalar_type() == at::kHalf) {
      dflash2_context_kv_post_d128_kernel<int64_t, half>
          <<<grid, 128, 0, stream>>>(
              reinterpret_cast<half*>(all_k_out.data_ptr()),
              reinterpret_cast<half*>(all_v_out.data_ptr()),
              reinterpret_cast<const half*>(all_kv_flat.data_ptr()),
              reinterpret_cast<const half*>(k_norm_weight.data_ptr()),
              positions.data_ptr<int64_t>(),
              reinterpret_cast<const half*>(cos_sin.data_ptr()), num_ctx,
              num_layers, nkv, cache_rows, eps_f);
    } else if (cos_sin.scalar_type() == at::kFloat) {
      dflash2_context_kv_post_d128_kernel<int64_t, float>
          <<<grid, 128, 0, stream>>>(
              reinterpret_cast<half*>(all_k_out.data_ptr()),
              reinterpret_cast<half*>(all_v_out.data_ptr()),
              reinterpret_cast<const half*>(all_kv_flat.data_ptr()),
              reinterpret_cast<const half*>(k_norm_weight.data_ptr()),
              positions.data_ptr<int64_t>(), cos_sin.data_ptr<float>(), num_ctx,
              num_layers, nkv, cache_rows, eps_f);
    } else {
      TORCH_CHECK(false, "cos_sin must be fp16 or fp32");
    }
  } else if (positions.scalar_type() == at::kInt) {
    if (cos_sin.scalar_type() == at::kHalf) {
      dflash2_context_kv_post_d128_kernel<int32_t, half>
          <<<grid, 128, 0, stream>>>(
              reinterpret_cast<half*>(all_k_out.data_ptr()),
              reinterpret_cast<half*>(all_v_out.data_ptr()),
              reinterpret_cast<const half*>(all_kv_flat.data_ptr()),
              reinterpret_cast<const half*>(k_norm_weight.data_ptr()),
              positions.data_ptr<int32_t>(),
              reinterpret_cast<const half*>(cos_sin.data_ptr()), num_ctx,
              num_layers, nkv, cache_rows, eps_f);
    } else if (cos_sin.scalar_type() == at::kFloat) {
      dflash2_context_kv_post_d128_kernel<int32_t, float>
          <<<grid, 128, 0, stream>>>(
              reinterpret_cast<half*>(all_k_out.data_ptr()),
              reinterpret_cast<half*>(all_v_out.data_ptr()),
              reinterpret_cast<const half*>(all_kv_flat.data_ptr()),
              reinterpret_cast<const half*>(k_norm_weight.data_ptr()),
              positions.data_ptr<int32_t>(), cos_sin.data_ptr<float>(), num_ctx,
              num_layers, nkv, cache_rows, eps_f);
    } else {
      TORCH_CHECK(false, "cos_sin must be fp16 or fp32");
    }
  } else {
    TORCH_CHECK(false, "positions must be int64 or int32");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

constexpr int kMaxDFlashContextKvLayers = 16;

struct DFlashContextKvLayerPtrs {
  half* kc[kMaxDFlashContextKvLayers];
  half* vc[kMaxDFlashContextKvLayers];
  const int64_t* slots[kMaxDFlashContextKvLayers];
};

__global__ __launch_bounds__(32, 16) void dflash2_store_context_kv_d128_kernel(
    const half* __restrict__ all_k, const half* __restrict__ all_v,
    DFlashContextKvLayerPtrs ptrs, int k_ctx_stride, int nkv, int page_size,
    int page_shift, int page_mask, int64_t kc_s0, int64_t kc_s1, int64_t kc_s2,
    int64_t vc_s0, int64_t vc_s1, int64_t vc_s2, int64_t cache_tokens) {
  const int tok = blockIdx.x;
  const int lh = blockIdx.y;
  const int layer = lh / nkv;
  const int h = lh % nkv;

  const int64_t slot = __ldg(ptrs.slots[layer] + tok);
  if (slot < 0 || slot >= cache_tokens) return;

  const int64_t blk =
      (page_shift >= 0) ? (slot >> page_shift) : (slot / page_size);
  const int64_t off =
      (page_shift >= 0) ? (slot & page_mask) : (slot - blk * page_size);
  const int64_t src_base =
      ((static_cast<int64_t>(layer) * k_ctx_stride + tok) * nkv + h) * 128;

  const int lane16 = threadIdx.x & 15;
  if (threadIdx.x < 16) {
    const uint4 kv =
        __ldg(reinterpret_cast<const uint4*>(all_k + src_base) + lane16);
    reinterpret_cast<uint4*>(ptrs.kc[layer] + blk * kc_s0 + off * kc_s1 +
                             h * kc_s2)[lane16] = kv;
  } else {
    const uint4 vv =
        __ldg(reinterpret_cast<const uint4*>(all_v + src_base) + lane16);
    reinterpret_cast<uint4*>(ptrs.vc[layer] + blk * vc_s0 + off * vc_s1 +
                             h * vc_s2)[lane16] = vv;
  }
}

void sm70_dflash2_store_context_kv_out(
    torch::Tensor all_k, torch::Tensor all_v,
    std::vector<torch::Tensor> kv_caches,
    std::vector<torch::Tensor> slot_mappings) {
  TORCH_CHECK(all_k.is_cuda() && all_v.is_cuda() &&
              all_k.scalar_type() == at::kHalf &&
              all_v.scalar_type() == at::kHalf && all_k.is_contiguous() &&
              all_v.is_contiguous() && all_k.dim() == 4 &&
              all_v.sizes() == all_k.sizes() && all_k.size(3) == 128);
  const int num_layers = static_cast<int>(all_k.size(0));
  const int k_ctx_stride = static_cast<int>(all_k.size(1));
  const int nkv = static_cast<int>(all_k.size(2));
  TORCH_CHECK(num_layers >= 1 && num_layers <= kMaxDFlashContextKvLayers &&
              static_cast<int>(kv_caches.size()) == num_layers &&
              static_cast<int>(slot_mappings.size()) == num_layers);
  const int num_slots = static_cast<int>(slot_mappings[0].numel());
  if (num_slots == 0 || k_ctx_stride == 0 || nkv == 0) return;
  TORCH_CHECK(num_slots <= k_ctx_stride);

  DFlashContextKvLayerPtrs ptrs{};
  int page_size = 0;
  int64_t kc_s0 = 0, kc_s1 = 0, kc_s2 = 0;
  int64_t vc_s0 = 0, vc_s1 = 0, vc_s2 = 0;
  int64_t cache_tokens = 0;

  for (int i = 0; i < num_layers; ++i) {
    const auto& kv = kv_caches[i];
    const auto& sl = slot_mappings[i];
    TORCH_CHECK(kv.is_cuda() && kv.scalar_type() == at::kHalf &&
                kv.dim() == 5 && (kv.size(1) == 2 || kv.size(0) == 2));
    TORCH_CHECK(sl.is_cuda() && sl.scalar_type() == at::kLong &&
                sl.dim() == 1 && sl.is_contiguous() && sl.numel() == num_slots);
    const auto kc = (kv.size(1) == 2) ? kv.select(1, 0) : kv.select(0, 0);
    const auto vc = (kv.size(1) == 2) ? kv.select(1, 1) : kv.select(0, 1);
    TORCH_CHECK(kc.size(2) == nkv && kc.size(3) == 128 &&
                vc.sizes() == kc.sizes() && kc.stride(3) == 1 &&
                vc.stride(3) == 1 && (kc.stride(0) % 8 == 0) &&
                (kc.stride(1) % 8 == 0) && (kc.stride(2) % 8 == 0) &&
                (vc.stride(0) % 8 == 0) && (vc.stride(1) % 8 == 0) &&
                (vc.stride(2) % 8 == 0) &&
                (reinterpret_cast<uintptr_t>(kc.data_ptr()) % 16 == 0) &&
                (reinterpret_cast<uintptr_t>(vc.data_ptr()) % 16 == 0));
    if (i == 0) {
      page_size = static_cast<int>(kc.size(1));
      kc_s0 = kc.stride(0);
      kc_s1 = kc.stride(1);
      kc_s2 = kc.stride(2);
      vc_s0 = vc.stride(0);
      vc_s1 = vc.stride(1);
      vc_s2 = vc.stride(2);
      cache_tokens = kc.size(0) * kc.size(1);
      TORCH_CHECK(page_size > 0 && cache_tokens > 0);
    } else {
      TORCH_CHECK(kc.size(1) == page_size &&
                  kc.size(0) * kc.size(1) == cache_tokens &&
                  kc.stride(0) == kc_s0 && kc.stride(1) == kc_s1 &&
                  kc.stride(2) == kc_s2 && vc.stride(0) == vc_s0 &&
                  vc.stride(1) == vc_s1 && vc.stride(2) == vc_s2);
    }
    ptrs.kc[i] = reinterpret_cast<half*>(kc.data_ptr());
    ptrs.vc[i] = reinterpret_cast<half*>(vc.data_ptr());
    ptrs.slots[i] = sl.data_ptr<int64_t>();
  }

  const int pshift =
      ((page_size & (page_size - 1)) == 0) ? __builtin_ctz(page_size) : -1;
  const int pmask = (pshift >= 0) ? (page_size - 1) : 0;
  const c10::cuda::CUDAGuard guard(all_k.device());
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  dflash2_store_context_kv_d128_kernel<<<dim3(num_slots, num_layers * nkv), 32,
                                         0, stream>>>(
      reinterpret_cast<const half*>(all_k.data_ptr()),
      reinterpret_cast<const half*>(all_v.data_ptr()), ptrs, k_ctx_stride, nkv,
      page_size, pshift, pmask, kc_s0, kc_s1, kc_s2, vc_s0, vc_s1, vc_s2,
      cache_tokens);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ============================================================================
// Multi-Batch (M <= 64, B in {1, 2, 4, 8}) Fused TP4 NVLink AllReduce +
// GroupedConv + BF16-RNE RMSNorm, 1-Pass QPN8 M<=64 LM Head GEMM, and
// Multi-Request Fused TP4 Merge-and-Reject
// ============================================================================

void sm70_dflash2_init_ipc_buffer(int64_t ptr, int64_t sentinel_bytes,
                                  int64_t zero_bytes) {
  TORCH_CHECK(ptr != 0 && sentinel_bytes >= 0 && zero_bytes >= 0);
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  char* base = reinterpret_cast<char*>(static_cast<uintptr_t>(ptr));
  if (sentinel_bytes > 0) {
    AT_CUDA_CHECK(cudaMemsetAsync(base, 0x7f,
                                  static_cast<size_t>(sentinel_bytes), stream));
  }
  if (zero_bytes > 0) {
    AT_CUDA_CHECK(cudaMemsetAsync(base + sentinel_bytes, 0,
                                  static_cast<size_t>(zero_bytes), stream));
  }
}

__device__ __forceinline__ unsigned df2_ldv_u32(const unsigned* p) {
  unsigned v;
  asm volatile("ld.volatile.global.u32 %0, [%1];"
               : "=r"(v)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ void df2_st1_u32(unsigned* p, unsigned v) {
  asm volatile("st.volatile.global.u32 [%0], %1;"
               :
               : "l"(p), "r"(v)
               : "memory");
}

__device__ __forceinline__ unsigned df2_atom_add_acq_rel(unsigned* p,
                                                         unsigned val) {
  unsigned old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(old)
               : "l"(p), "r"(val)
               : "memory");
  return old;
}

__device__ __forceinline__ void df2_st_vol_u4(uint4* p, uint4 v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ uint4 df2_ld_vol_u4(const uint4* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

constexpr uint16_t kDf2PushSentinel = 0x7f7fu;
constexpr uint16_t kDf2PushEscape = 0x7e00u;
constexpr size_t kDf2ArMaxM = 64;
constexpr size_t kDf2ArRankBytes = kDf2ArMaxM * 2048 * sizeof(half);  // 262144
constexpr size_t kDf2ArSlotBytes = 4 * kDf2ArRankBytes;               // 1048576
constexpr size_t kDf2ArCtrlOff = 4 * kDf2ArSlotBytes;                 // 4194304

__device__ unsigned g_df2_ar_done = 0u;

__device__ __forceinline__ bool df2_has_sentinel_u4(uint4 b) {
  constexpr uint32_t s = 0x7f7f7f7fu;
  return (__vcmpeq2(b.x, s) | __vcmpeq2(b.y, s) | __vcmpeq2(b.z, s) |
          __vcmpeq2(b.w, s)) != 0u;
}

__device__ __forceinline__ uint32_t df2_escape_u32(uint32_t w) {
  if ((w & 0xffffu) == kDf2PushSentinel) w = (w & 0xffff0000u) | kDf2PushEscape;
  if ((w >> 16) == kDf2PushSentinel) {
    w = (w & 0x0000ffffu) | (static_cast<uint32_t>(kDf2PushEscape) << 16);
  }
  return w;
}

__device__ __forceinline__ uint4 df2_escape_sentinel_u4(uint4 b) {
  if (__builtin_expect(df2_has_sentinel_u4(b), 0)) {
    b.x = df2_escape_u32(b.x);
    b.y = df2_escape_u32(b.y);
    b.z = df2_escape_u32(b.z);
    b.w = df2_escape_u32(b.w);
  }
  return b;
}

__device__ __forceinline__ uint32_t df2_sum4_h2_exact(uint32_t w0, uint32_t w1,
                                                      uint32_t w2,
                                                      uint32_t w3) {
  const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&w0));
  const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&w1));
  const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&w2));
  const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&w3));
  const half2 h = __floats2half2_rn(((f0.x + f1.x) + f2.x) + f3.x,
                                    ((f0.y + f1.y) + f2.y) + f3.y);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint4 df2_reduce4_u4_exact(uint4 u0, uint4 u1,
                                                      uint4 u2, uint4 u3) {
  return make_uint4(df2_sum4_h2_exact(u0.x, u1.x, u2.x, u3.x),
                    df2_sum4_h2_exact(u0.y, u1.y, u2.y, u3.y),
                    df2_sum4_h2_exact(u0.z, u1.z, u2.z, u3.z),
                    df2_sum4_h2_exact(u0.w, u1.w, u2.w, u3.w));
}

struct DFlash2MultiArConvNormArgs {
  const half* partial;         // [M, 2048] FP16 contiguous
  const half* delta;           // [M, 2, 128] FP16
  const half* base;            // [2, 2048] FP16 contiguous
  const void* residual;        // [M, 2048] FP32 or FP16 contiguous
  const half* norm_weight;     // [2048] FP16 contiguous
  const float* in_row_scales;  // [M] FP32 or nullptr
  half* out_norm;              // [M, 2048] FP16 contiguous
  float* out_res;              // [M, 2048] FP32 contiguous
  unsigned char* buf[4];       // Dedicated 4.21 MiB IPC buffers
  int64_t d_stride0;
  int64_t d_stride1;
  float inv_in_res_scale;
  float residual_scale;
  float eps;
  int rank;
  int M;
  int block_size;
};

__device__ __forceinline__ unsigned char* df2_ar_pick_buf(
    const DFlash2MultiArConvNormArgs& a, int idx) {
  return (idx == 0)
             ? a.buf[0]
             : ((idx == 1) ? a.buf[1] : ((idx == 2) ? a.buf[2] : a.buf[3]));
}

// Row-partitioned <<<M, 256>>> (__launch_bounds__(256, 1)) Fused TP4 NVLink
// AllReduce + GroupedConv (H=2048, taps=2, group_size=16) + BF16-RNE RMSNorm
// for M in {8, 16, 32, 64}. Each CTA owns one complete 2048-col row -> ZERO
// cross-CTA RMSNorm spin-barrier, dynamic-M dirty_m sentinel clearing, STACK:0.
template <bool ResIsFp32, bool HasInScale>
__global__ void __launch_bounds__(256, 1)
    dflash2_tp4_ar_conv_rmsnorm_h2048_kernel(DFlash2MultiArConvNormArgs a) {
  const int row = static_cast<int>(blockIdx.x);   // 0 .. M-1
  const int tid = static_cast<int>(threadIdx.x);  // 0 .. 255
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int rk = a.rank;
  const int p0 = rk ^ 1, p1 = rk ^ 2, p2 = rk ^ 3;

  unsigned char* const self_buf = df2_ar_pick_buf(a, rk);
  unsigned char* const b_p0 = df2_ar_pick_buf(a, p0);
  unsigned char* const b_p1 = df2_ar_pick_buf(a, p1);
  unsigned char* const b_p2 = df2_ar_pick_buf(a, p2);

  unsigned* const ctrl = reinterpret_cast<unsigned*>(self_buf + kDf2ArCtrlOff);
  const unsigned slot = df2_ldv_u32(&ctrl[0]) & 3u;
  const unsigned clr_slot = (slot + 2u) & 3u;
  const int dirty_m = static_cast<int>(df2_ldv_u32(&ctrl[4 + clr_slot]));

  const size_t slot_base = static_cast<size_t>(slot) * kDf2ArSlotBytes;
  const size_t own_off = slot_base + static_cast<size_t>(rk) * kDf2ArRankBytes;
  const int row_u4_off = row * 256 + tid;
  const uint4* const partial_u4 = reinterpret_cast<const uint4*>(a.partial);

  // 1. Push sentinel-escaped own 16B packet to 3 remote peers
  const uint4 own_v = df2_escape_sentinel_u4(__ldg(partial_u4 + row_u4_off));
  df2_st_vol_u4(reinterpret_cast<uint4*>(b_p0 + own_off) + row_u4_off, own_v);
  df2_st_vol_u4(reinterpret_cast<uint4*>(b_p1 + own_off) + row_u4_off, own_v);
  df2_st_vol_u4(reinterpret_cast<uint4*>(b_p2 + own_off) + row_u4_off, own_v);

  // 2. Overlap local HBM/L2 loads + dynamic-M sentinel clear with NVLink flight
  const int pos = (a.block_size == 8) ? (row & 7) : (row % a.block_size);
  const int grp = tid >> 1;
  const uint4* const base_u4 = reinterpret_cast<const uint4*>(a.base);
  const uint4 bv0 = __ldg(base_u4 + tid);
  const half2 d0 = __half2half2(__ldg(a.delta + row * a.d_stride0 + grp));
  float s0 = 1.0f, s1 = 1.0f;
  if constexpr (HasInScale) {
    s0 = __ldg(a.in_row_scales + row) * a.inv_in_res_scale;
    if (pos >= 1) s1 = __ldg(a.in_row_scales + (row - 1)) * a.inv_in_res_scale;
  }
  uint4 own_prev = make_uint4(0u, 0u, 0u, 0u);
  uint4 bv1 = make_uint4(0u, 0u, 0u, 0u);
  half2 d1 = __float2half2_rn(0.0f);
  const int prev_u4_off = (row - 1) * 256 + tid;
  if (pos >= 1) {
    own_prev = df2_escape_sentinel_u4(__ldg(partial_u4 + prev_u4_off));
    bv1 = __ldg(base_u4 + 256 + tid);
    d1 = __half2half2(__ldg(a.delta + row * a.d_stride0 + a.d_stride1 + grp));
  }
  float4 r0_f4 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 r1_f4 = make_float4(0.f, 0.f, 0.f, 0.f);
  uint4 r_u4_v = make_uint4(0u, 0u, 0u, 0u);
  if constexpr (ResIsFp32) {
    const float4* const r_f4 =
        reinterpret_cast<const float4*>(static_cast<const float*>(a.residual) +
                                        static_cast<int64_t>(row) * 2048);
    r0_f4 = __ldg(r_f4 + tid * 2);
    r1_f4 = __ldg(r_f4 + tid * 2 + 1);
  } else {
    const uint4* const r_u4 =
        reinterpret_cast<const uint4*>(static_cast<const half*>(a.residual) +
                                       static_cast<int64_t>(row) * 2048);
    r_u4_v = __ldg(r_u4 + tid);
  }
  const uint4 wh_u4 =
      __ldg(reinterpret_cast<const uint4*>(a.norm_weight) + tid);

  const uint4 empty_v =
      make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu);
  const size_t clr_base = static_cast<size_t>(clr_slot) * kDf2ArSlotBytes;
  uint4* const clr_p0 = reinterpret_cast<uint4*>(
      self_buf + clr_base + static_cast<size_t>(p0) * kDf2ArRankBytes);
  uint4* const clr_p1 = reinterpret_cast<uint4*>(
      self_buf + clr_base + static_cast<size_t>(p1) * kDf2ArRankBytes);
  uint4* const clr_p2 = reinterpret_cast<uint4*>(
      self_buf + clr_base + static_cast<size_t>(p2) * kDf2ArRankBytes);
  for (int r_c = row; r_c < dirty_m; r_c += a.M) {
    const int c_off = r_c * 256 + tid;
    df2_st_vol_u4(clr_p0 + c_off, empty_v);
    df2_st_vol_u4(clr_p1 + c_off, empty_v);
    df2_st_vol_u4(clr_p2 + c_off, empty_v);
  }

  // 3. Poll 3 remote peers (row, plus row-1 from local L2 when pos >= 1)
  const uint4* const in_p0 = reinterpret_cast<const uint4*>(
      self_buf + slot_base + static_cast<size_t>(p0) * kDf2ArRankBytes);
  const uint4* const in_p1 = reinterpret_cast<const uint4*>(
      self_buf + slot_base + static_cast<size_t>(p1) * kDf2ArRankBytes);
  const uint4* const in_p2 = reinterpret_cast<const uint4*>(
      self_buf + slot_base + static_cast<size_t>(p2) * kDf2ArRankBytes);

  uint4 q0_0, q0_1, q0_2;
  uint4 q1_0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 q1_1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 q1_2 = make_uint4(0u, 0u, 0u, 0u);
  unsigned done = (pos >= 1) ? 0u : 0x38u;
  const long long t0_poll = clock64();
  unsigned iter = 0u;
  while (done != 0x3fu) {
    if ((done & 1u) == 0u) {
      const uint4 v = df2_ld_vol_u4(in_p0 + row_u4_off);
      if (!df2_has_sentinel_u4(v)) {
        q0_0 = v;
        done |= 1u;
      }
    }
    if ((done & 2u) == 0u) {
      const uint4 v = df2_ld_vol_u4(in_p1 + row_u4_off);
      if (!df2_has_sentinel_u4(v)) {
        q0_1 = v;
        done |= 2u;
      }
    }
    if ((done & 4u) == 0u) {
      const uint4 v = df2_ld_vol_u4(in_p2 + row_u4_off);
      if (!df2_has_sentinel_u4(v)) {
        q0_2 = v;
        done |= 4u;
      }
    }
    if ((done & 8u) == 0u) {
      const uint4 v = df2_ld_vol_u4(in_p0 + prev_u4_off);
      if (!df2_has_sentinel_u4(v)) {
        q1_0 = v;
        done |= 8u;
      }
    }
    if ((done & 16u) == 0u) {
      const uint4 v = df2_ld_vol_u4(in_p1 + prev_u4_off);
      if (!df2_has_sentinel_u4(v)) {
        q1_1 = v;
        done |= 16u;
      }
    }
    if ((done & 32u) == 0u) {
      const uint4 v = df2_ld_vol_u4(in_p2 + prev_u4_off);
      if (!df2_has_sentinel_u4(v)) {
        q1_2 = v;
        done |= 32u;
      }
    }
    if (((++iter & 0xffffu) == 0u) && (clock64() - t0_poll > 4000000000LL)) {
      __trap();
    }
  }

  // 4. Canonical (0, 1, 2, 3) FP16 reduction + Grouped Conv
  const bool rb0 = (rk & 1) != 0;
  const bool rb1 = (rk & 2) != 0;
  auto reduce_canon = [&](uint4 own_u4, uint4 v_p0, uint4 v_p1,
                          uint4 v_p2) -> uint4 {
    const uint4 a0 = rb0 ? v_p0 : own_u4;
    const uint4 a1 = rb0 ? own_u4 : v_p0;
    const uint4 a2 = rb0 ? v_p2 : v_p1;
    const uint4 a3 = rb0 ? v_p1 : v_p2;
    const uint4 c0 = rb1 ? a2 : a0;
    const uint4 c1 = rb1 ? a3 : a1;
    const uint4 c2 = rb1 ? a0 : a2;
    const uint4 c3 = rb1 ? a1 : a3;
    return df2_reduce4_u4_exact(c0, c1, c2, c3);
  };

  uint4 xv0 = reduce_canon(own_v, q0_0, q0_1, q0_2);
  if constexpr (HasInScale) xv0 = wmma_scale_u4(xv0, s0);

  half2 acc0 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv0.x), d0),
                       *reinterpret_cast<const half2*>(&xv0.x));
  half2 acc1 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv0.y), d0),
                       *reinterpret_cast<const half2*>(&xv0.y));
  half2 acc2 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv0.z), d0),
                       *reinterpret_cast<const half2*>(&xv0.z));
  half2 acc3 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv0.w), d0),
                       *reinterpret_cast<const half2*>(&xv0.w));

  if (pos >= 1) {
    uint4 xv1 = reduce_canon(own_prev, q1_0, q1_1, q1_2);
    if constexpr (HasInScale) xv1 = wmma_scale_u4(xv1, s1);
    acc0 = __hadd2(acc0,
                   __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv1.x), d1),
                           *reinterpret_cast<const half2*>(&xv1.x)));
    acc1 = __hadd2(acc1,
                   __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv1.y), d1),
                           *reinterpret_cast<const half2*>(&xv1.y)));
    acc2 = __hadd2(acc2,
                   __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv1.z), d1),
                           *reinterpret_cast<const half2*>(&xv1.z)));
    acc3 = __hadd2(acc3,
                   __hmul2(__hadd2(*reinterpret_cast<const half2*>(&bv1.w), d1),
                           *reinterpret_cast<const half2*>(&xv1.w)));
  }

  // 5. BF16-RNE Residual Add + Intra-CTA 8-warp RMSNorm (zero global barrier)
  const float2 f0 = __half22float2(acc0);
  const float2 f1 = __half22float2(acc1);
  const float2 f2 = __half22float2(acc2);
  const float2 f3 = __half22float2(acc3);

  float vals[8];
  float4* const ro_f4 =
      reinterpret_cast<float4*>(a.out_res + static_cast<int64_t>(row) * 2048);
  if constexpr (ResIsFp32) {
    vals[0] = bf16_rne(f0.x * a.residual_scale + r0_f4.x);
    vals[1] = bf16_rne(f0.y * a.residual_scale + r0_f4.y);
    vals[2] = bf16_rne(f1.x * a.residual_scale + r0_f4.z);
    vals[3] = bf16_rne(f1.y * a.residual_scale + r0_f4.w);
    vals[4] = bf16_rne(f2.x * a.residual_scale + r1_f4.x);
    vals[5] = bf16_rne(f2.y * a.residual_scale + r1_f4.y);
    vals[6] = bf16_rne(f3.x * a.residual_scale + r1_f4.z);
    vals[7] = bf16_rne(f3.y * a.residual_scale + r1_f4.w);
  } else {
    float rf[8];
    unpack_u4_to_f8(r_u4_v, rf);
    vals[0] = bf16_rne(f0.x * a.residual_scale + rf[0]);
    vals[1] = bf16_rne(f0.y * a.residual_scale + rf[1]);
    vals[2] = bf16_rne(f1.x * a.residual_scale + rf[2]);
    vals[3] = bf16_rne(f1.y * a.residual_scale + rf[3]);
    vals[4] = bf16_rne(f2.x * a.residual_scale + rf[4]);
    vals[5] = bf16_rne(f2.y * a.residual_scale + rf[5]);
    vals[6] = bf16_rne(f3.x * a.residual_scale + rf[6]);
    vals[7] = bf16_rne(f3.y * a.residual_scale + rf[7]);
  }
  ro_f4[tid * 2] = make_float4(vals[0], vals[1], vals[2], vals[3]);
  ro_f4[tid * 2 + 1] = make_float4(vals[4], vals[5], vals[6], vals[7]);

  float sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) sq += vals[i] * vals[i];
#pragma unroll
  for (int s = 16; s > 0; s >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, s);

  __shared__ float s_sq[8];
  if (lane == 0) s_sq[warp] = sq;
  __syncthreads();

  const float total_sq = s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3] + s_sq[4] +
                         s_sq[5] + s_sq[6] + s_sq[7];
  const float inv_rms = rsqrtf(total_sq * (1.0f / 2048.0f) + a.eps);

  float wf[8], of[8];
  unpack_u4_to_f8(wh_u4, wf);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float w_r = bf16_rne(wf[i]);
    of[i] = bf16_rne((vals[i] * inv_rms) * w_r);
  }
  reinterpret_cast<uint4*>(a.out_norm + static_cast<int64_t>(row) * 2048)[tid] =
      pack_f8_to_u4(of);

  __syncthreads();
  if (tid == 0) {
    if (a.M == 1) {
      df2_st1_u32(&ctrl[4 + slot], 1u);
      df2_st1_u32(&ctrl[0], (slot + 1u) & 3u);
    } else {
      const unsigned prev = df2_atom_add_acq_rel(&g_df2_ar_done, 1u);
      if (prev == static_cast<unsigned>(a.M - 1)) {
        atomicExch(&g_df2_ar_done, 0u);
        df2_st1_u32(&ctrl[4 + slot], static_cast<unsigned>(a.M));
        df2_st1_u32(&ctrl[0], (slot + 1u) & 3u);
      }
    }
  }
}

void sm70_dflash2_tp4_ar_conv_rmsnorm_out(
    torch::Tensor out_norm, torch::Tensor out_res, torch::Tensor partial,
    torch::Tensor delta, torch::Tensor base, torch::Tensor residual,
    torch::Tensor norm_weight, c10::optional<torch::Tensor> in_row_scales,
    double inv_in_res_scale, double residual_scale, double eps,
    int64_t block_size, std::vector<int64_t> buffers, int64_t rank) {
  const c10::cuda::CUDAGuard guard(partial.device());
  const int M = static_cast<int>(partial.size(0));
  TORCH_CHECK(partial.is_cuda() && partial.scalar_type() == at::kHalf &&
                  partial.is_contiguous() && partial.dim() == 2 &&
                  partial.size(1) == 2048 && M >= 8 && M <= 64 &&
                  (M % 8 == 0) && delta.is_cuda() &&
                  delta.scalar_type() == at::kHalf && delta.dim() == 3 &&
                  delta.size(0) == M && delta.size(1) == 2 &&
                  delta.size(2) == 128 && delta.stride(2) == 1 &&
                  base.is_cuda() && base.scalar_type() == at::kHalf &&
                  base.is_contiguous() && base.numel() == 4096 &&
                  residual.is_cuda() && residual.is_contiguous() &&
                  (residual.scalar_type() == at::kFloat ||
                   residual.scalar_type() == at::kHalf) &&
                  norm_weight.is_cuda() && norm_weight.is_contiguous() &&
                  norm_weight.scalar_type() == at::kHalf &&
                  out_norm.is_cuda() && out_norm.is_contiguous() &&
                  out_res.is_cuda() && out_res.is_contiguous() &&
                  buffers.size() == 4 && rank >= 0 && rank < 4,
              "sm70_dflash2_tp4_ar_conv_rmsnorm_out: invalid contract");

  DFlash2MultiArConvNormArgs a{};
  a.partial = reinterpret_cast<const half*>(partial.data_ptr());
  a.delta = reinterpret_cast<const half*>(delta.data_ptr());
  a.base = reinterpret_cast<const half*>(base.data_ptr());
  a.residual = residual.data_ptr();
  a.norm_weight = reinterpret_cast<const half*>(norm_weight.data_ptr());
  const bool has_scale = in_row_scales.has_value();
  a.in_row_scales = has_scale ? in_row_scales->data_ptr<float>() : nullptr;
  a.out_norm = reinterpret_cast<half*>(out_norm.data_ptr());
  a.out_res = out_res.data_ptr<float>();
  for (int q = 0; q < 4; ++q) {
    a.buf[q] = reinterpret_cast<unsigned char*>(buffers[q]);
  }
  a.d_stride0 = delta.stride(0);
  a.d_stride1 = delta.stride(1);
  a.inv_in_res_scale = static_cast<float>(inv_in_res_scale);
  a.residual_scale = static_cast<float>(residual_scale);
  a.eps = static_cast<float>(eps);
  a.rank = static_cast<int>(rank);
  a.M = M;
  a.block_size = static_cast<int>(block_size);

  const bool res_fp32 = (residual.scalar_type() == at::kFloat);
  auto st = at::cuda::getCurrentCUDAStream().stream();
  if (res_fp32) {
    if (has_scale) {
      dflash2_tp4_ar_conv_rmsnorm_h2048_kernel<true, true>
          <<<M, 256, 0, st>>>(a);
    } else {
      dflash2_tp4_ar_conv_rmsnorm_h2048_kernel<true, false>
          <<<M, 256, 0, st>>>(a);
    }
  } else {
    if (has_scale) {
      dflash2_tp4_ar_conv_rmsnorm_h2048_kernel<false, true>
          <<<M, 256, 0, st>>>(a);
    } else {
      dflash2_tp4_ar_conv_rmsnorm_h2048_kernel<false, false>
          <<<M, 256, 0, st>>>(a);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// 1-pass QPN8 M<=64 GEMM reading 129 MB INT8/FP8 codes ONCE from HBM2 via
// cooperative 8 KiB SMEM bursts shared across 4 M-quarter warps (STACK: 0,
// pre-MMA __hmul2 matching MTPBoundedTargetHead calibration bit-for-bit).
__device__ __forceinline__ int df2_qpn8_col_from_lane(int lane) {
  return ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
}

__device__ __forceinline__ void df2_int8x8_to_half2x4(uint2 q, half2 out[4]) {
  constexpr unsigned kMask = 0x00ff00ffu;
  constexpr unsigned kExp8 = 0x48004800u;
  const half2 kNine = __float2half2_rn(9.0f);
  unsigned p[4];
  p[0] = (__byte_perm(q.x, q.y, 0x0400) & kMask) | kExp8;
  p[1] = (__byte_perm(q.x, q.y, 0x0501) & kMask) | kExp8;
  p[2] = (__byte_perm(q.x, q.y, 0x0602) & kMask) | kExp8;
  p[3] = (__byte_perm(q.x, q.y, 0x0703) & kMask) | kExp8;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    out[i] = __hsub2(*reinterpret_cast<const half2*>(&p[i]), kNine);
  }
}

__device__ __forceinline__ void df2_fp8x8_to_half2x4(uint2 q, half2 out[4]) {
  constexpr unsigned kSign = 0x80008000u;
  constexpr unsigned kExpMan = 0x3f803f80u;
  unsigned p[4];
  p[0] = __byte_perm(q.x, q.y, 0x0400);
  p[1] = __byte_perm(q.x, q.y, 0x0501);
  p[2] = __byte_perm(q.x, q.y, 0x0602);
  p[3] = __byte_perm(q.x, q.y, 0x0703);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const unsigned v = ((p[i] << 8) & kSign) | ((p[i] << 7) & kExpMan);
    out[i] = *reinterpret_cast<const half2*>(&v);
  }
}

template <bool RowGroupInt8, bool ChannelScales>
__global__ void __launch_bounds__(256, 2)
    dflash2_qpn8_m64_sm70_kernel(half* __restrict__ output,
                                 const half* __restrict__ input,
                                 const uint8_t* __restrict__ codes,
                                 const half* __restrict__ group_scales, int m,
                                 int n, int k) {
  alignas(16) __shared__ unsigned char raw_smem[2 * 64 * 33 * sizeof(float)];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int k_warp = warp & 1;      // 0..1 (2-way K-split)
  const int m_quarter = warp >> 1;  // 0..3 (16 rows = 2 8-row tiles per warp)
  const int row_base = m_quarter * 16;
  const int tile = blockIdx.x;
  const int quadpair = (lane >> 2) & 3;
  const int row_in_tile = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int col = tile * 32 + df2_qpn8_col_from_lane(lane);

  const int groups_k16 = k >> 4;
  const int k_blocks = k >> 7;
  const int kb_per_kwarp = k_blocks >> 1;
  const uint4* const code_tile_base =
      reinterpret_cast<const uint4*>(codes) +
      static_cast<size_t>(tile) * groups_k16 * 32;

  half ch_scale = __float2half(0.0f);
  if constexpr (!RowGroupInt8 && ChannelScales) {
    ch_scale = __ldg(group_scales + col);
  }

  float accum[2][8];
#pragma unroll
  for (int rt = 0; rt < 2; ++rt) {
#pragma unroll
    for (int i = 0; i < 8; ++i) accum[rt][i] = 0.0f;
  }

  uint4* const s_codes = reinterpret_cast<uint4*>(raw_smem);
  for (int step_kb = 0; step_kb < kb_per_kwarp; ++step_kb) {
    // 256 threads load 2 K=128 blocks (512 uint4 = 8 KiB) sequentially
    const int g0 = step_kb * 8;
    const int g1 = (kb_per_kwarp + step_kb) * 8;
    s_codes[tid] = __ldcs(code_tile_base + g0 * 32 + tid);
    s_codes[256 + tid] = __ldcs(code_tile_base + g1 * 32 + tid);
    __syncthreads();

    const int kb = k_warp * kb_per_kwarp + step_kb;
    half cur_scale = ch_scale;
    if constexpr (RowGroupInt8) {
      cur_scale = __ldg(group_scales + static_cast<size_t>(kb) * n + col);
    } else if constexpr (!ChannelScales) {
      cur_scale =
          __ldg(group_scales + static_cast<size_t>(kb) * (n >> 5) + tile);
    }
    const half2 scale2 = __halves2half2(cur_scale, cur_scale);
    const int kb_col_base = kb * 128;

#pragma unroll
    for (int grp = 0; grp < 8; ++grp) {
      const uint4 packed = s_codes[(k_warp * 8 + grp) * 32 + lane];
      half2 weights[8];
      if constexpr (RowGroupInt8) {
        df2_int8x8_to_half2x4(make_uint2(packed.x, packed.y), weights);
        df2_int8x8_to_half2x4(make_uint2(packed.z, packed.w), weights + 4);
      } else {
        df2_fp8x8_to_half2x4(make_uint2(packed.x, packed.y), weights);
        df2_fp8x8_to_half2x4(make_uint2(packed.z, packed.w), weights + 4);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        weights[i] = __hmul2(weights[i], scale2);
      }
      const unsigned* b = reinterpret_cast<const unsigned*>(weights);
      const int k_off = kb_col_base + grp * 16;

#pragma unroll
      for (int rt = 0; rt < 2; ++rt) {
        const int r = row_base + rt * 8 + row_in_tile;
        uint4 in01 = make_uint4(0, 0, 0, 0);
        uint4 in23 = make_uint4(0, 0, 0, 0);
        if (r < m) {
          const half* x_ptr = input + static_cast<size_t>(r) * k + k_off;
          in01 = __ldg(reinterpret_cast<const uint4*>(x_ptr));
          in23 = __ldg(reinterpret_cast<const uint4*>(x_ptr + 8));
        }
        const unsigned* a0 = reinterpret_cast<const unsigned*>(&in01);
        const unsigned* a1 = reinterpret_cast<const unsigned*>(&in23);
        MMA(accum[rt], a0[0], a0[1], b[0], b[1]);
        MMA(accum[rt], a0[2], a0[3], b[2], b[3]);
        MMA(accum[rt], a1[0], a1[1], b[4], b[5]);
        MMA(accum[rt], a1[2], a1[3], b[6], b[7]);
      }
    }
    __syncthreads();
  }

  float* const s_part = reinterpret_cast<float*>(raw_smem);
#pragma unroll
  for (int rt = 0; rt < 2; ++rt) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int out_r =
          row_base + rt * 8 + (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
      const int out_c =
          quadpair * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      s_part[k_warp * (64 * 33) + out_r * 33 + out_c] = accum[rt][i];
    }
  }
  __syncthreads();

  const int total_elems = m * 32;
  for (int el = tid; el < total_elems; el += 256) {
    const int out_r = el >> 5;
    const int out_c = el & 31;
    const int p_idx = out_r * 33 + out_c;
    const float sum = s_part[p_idx] + s_part[64 * 33 + p_idx];
    output[static_cast<size_t>(out_r) * n + tile * 32 + out_c] =
        __float2half_rn(sum);
  }
}

// ---------------------------------------------------------------------------
// U4-2: cooperative-dequant + SMEM-staged FP8/INT8 QPN8 GEMM for sm_70
// (V100), 1 <= m <= 64.
//
//   * The upstream kernel dequantizes the same 32 FP8 columns once per warp
//     (8x redundant FP8 unpacks + 8x redundant scale multiplies) and reads
//     the activations straight from L2 for every warp and every K group.
//     Here the CTA dequantizes each 128-K block exactly once and stages both
//     the dequantized weights and the activations in SMEM.
//   * Optional K split across CTAs (grid.y) so that the 24-tile QKV
//     projection fills all 80 SMs; the partials are reduced by the last CTA
//     of a tile through a static FP32 workspace and a per-tile counter that
//     the last CTA resets (CUDA-graph safe, no extra launch).
//   * The dequant math, the scale multiply and the MMA operand order are
//     identical to the upstream kernel, so a 2-way K split reproduces the
//     upstream result bit for bit.
// ---------------------------------------------------------------------------
constexpr int kU42SkMaxSlots = 512;   // (tile, k-split) partial slots
constexpr int kU42SkMaxTiles = 256;   // 32-column tiles
__device__ float g_u42_qpn8_part[kU42SkMaxSlots][64 * 32];
__device__ unsigned int g_u42_qpn8_done[kU42SkMaxTiles];

template <bool RowGroupInt8, bool ChannelScales, int SPLIT_K>
__global__ void __launch_bounds__(256, 3)
    dflash2_qpn8_m64_opt_sm70_kernel(half* __restrict__ output,
                                     const half* __restrict__ input,
                                     const uint8_t* __restrict__ codes,
                                     const half* __restrict__ group_scales,
                                     int m, int n, int k) {
  constexpr int KLD = 136;  // 128 + 8 pad -> conflict-free LDS.128
  constexpr int ROWS = 64;
  constexpr int ACH = 4;    // uint4 per thread per 128-k block
  __shared__ __align__(16) half s_a[ROWS * KLD];
  __shared__ __align__(16) half s_lo[256 * 8];
  __shared__ __align__(16) half s_hi[256 * 8];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tile = blockIdx.x;
  const int ks = blockIdx.y;

  const int rowA = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quadpair = (lane >> 2) & 3;
  const int slot_c = tid & 31;
  const int row_base = warp * 8;

  const int groups_k16 = k >> 4;
  const int k_blocks = k >> 7;
  const int bps = k_blocks / SPLIT_K;
  const int blk0 = ks * bps;
  const uint4* const cbase =
      reinterpret_cast<const uint4*>(codes) +
      static_cast<size_t>(tile) * groups_k16 * 32;

  half ch_sc = __float2half(0.0f);
  if constexpr (!RowGroupInt8 && ChannelScales) {
    ch_sc = __ldg(group_scales + tile * 32 + df2_qpn8_col_from_lane(slot_c));
  }

  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.0f;

  uint4 a_reg[ACH];
  uint4 raw = make_uint4(0, 0, 0, 0);
  half2 deq[8];

  // ---- cooperative staging helpers ----
  auto load_a = [&](int kb) {
#pragma unroll
    for (int it = 0; it < ACH; ++it) {
      const int idx = tid + it * 256;
      const int row = idx >> 4;
      const int koff = (idx & 15) * 8;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (row < m) {
        v = __ldg(reinterpret_cast<const uint4*>(
            input + static_cast<size_t>(row) * k + kb * 128 + koff));
      }
      a_reg[it] = v;
    }
  };
  auto store_a = [&]() {
#pragma unroll
    for (int it = 0; it < ACH; ++it) {
      const int idx = tid + it * 256;
      const int row = idx >> 4;
      const int koff = (idx & 15) * 8;
      *reinterpret_cast<uint4*>(s_a + row * KLD + koff) = a_reg[it];
    }
  };
  auto store_b = [&](int kb) {
    if constexpr (RowGroupInt8) {
      df2_int8x8_to_half2x4(make_uint2(raw.x, raw.y), deq);
      df2_int8x8_to_half2x4(make_uint2(raw.z, raw.w), deq + 4);
    } else {
      df2_fp8x8_to_half2x4(make_uint2(raw.x, raw.y), deq);
      df2_fp8x8_to_half2x4(make_uint2(raw.z, raw.w), deq + 4);
    }
    half sc = ch_sc;
    if constexpr (RowGroupInt8) {
      sc = __ldg(group_scales + static_cast<size_t>(kb) * n + tile * 32 +
                 df2_qpn8_col_from_lane(slot_c));
    } else if constexpr (!ChannelScales) {
      sc = __ldg(group_scales + static_cast<size_t>(kb) * (n >> 5) + tile);
    }
    const half2 sc2 = __halves2half2(sc, sc);
#pragma unroll
    for (int i = 0; i < 8; ++i) deq[i] = __hmul2(deq[i], sc2);
    half* const dst_lo = reinterpret_cast<half*>(&s_lo[0]) + tid * 8;
    half* const dst_hi = reinterpret_cast<half*>(&s_hi[0]) + tid * 8;
    *reinterpret_cast<uint4*>(dst_lo) = *reinterpret_cast<const uint4*>(deq);
    *reinterpret_cast<uint4*>(dst_hi) = *reinterpret_cast<const uint4*>(deq + 4);
  };

  if (bps > 0) {
    load_a(blk0);
    raw = __ldcs(cbase + static_cast<size_t>(blk0) * 256 + tid);
  }
  for (int blk = 0; blk < bps; ++blk) {
    const int kb = blk0 + blk;
    store_a();
    store_b(kb);
    // issue the next block's global loads before consuming this one
    if (blk + 1 < bps) {
      load_a(kb + 1);
      raw = __ldcs(cbase + static_cast<size_t>(kb + 1) * 256 + tid);
    }
    __syncthreads();

    if (row_base < m) {
      const unsigned* const arow =
          reinterpret_cast<const unsigned*>(s_a + (row_base + rowA) * KLD);
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        const int slot = g * 32 + lane;
        const unsigned* b0 = reinterpret_cast<const unsigned*>(&s_lo[0]) + slot * 4;
        const unsigned* b1 = reinterpret_cast<const unsigned*>(&s_hi[0]) + slot * 4;
        const unsigned* a0 = arow + g * 8;
        const unsigned* a1 = a0 + 4;
        MMA(acc, a0[0], a0[1], b0[0], b0[1]);
        MMA(acc, a0[2], a0[3], b0[2], b0[3]);
        MMA(acc, a1[0], a1[1], b1[0], b1[1]);
        MMA(acc, a1[2], a1[3], b1[2], b1[3]);
      }
    }
    __syncthreads();
  }

  // ---- epilogue: stage the accumulators in SMEM, then write coalesced ----
  const int slot_id = tile * SPLIT_K + ks;
  float* const s_acc = reinterpret_cast<float*>(&s_a[0]);
  if (row_base < m) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int out_r = row_base + (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
      const int out_c =
          quadpair * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      if (out_r < m) s_acc[out_r * 36 + out_c] = acc[i];
    }
  }
  __syncthreads();

  if constexpr (SPLIT_K == 1) {
    for (int el = tid; el < m * 32; el += 256) {
      const int out_r = el >> 5;
      const int out_c = el & 31;
      output[static_cast<size_t>(out_r) * n + tile * 32 + out_c] =
          __float2half_rn(s_acc[out_r * 36 + out_c]);
    }
    return;
  }

  float* const my_part = &g_u42_qpn8_part[slot_id][0];
  for (int el = tid; el < m * 32; el += 256) {
    const int out_r = el >> 5;
    const int out_c = el & 31;
    __stcg(my_part + out_r * 32 + out_c, s_acc[out_r * 36 + out_c]);
  }
  __threadfence();
  __syncthreads();
  __shared__ int s_last;
  if (tid == 0) {
    const unsigned int prev = atomicAdd(&g_u42_qpn8_done[tile], 1u);
    s_last = (prev == static_cast<unsigned int>(SPLIT_K - 1));
    if (s_last) atomicExch(&g_u42_qpn8_done[tile], 0u);
  }
  __syncthreads();
  if (!s_last) return;

  for (int el = tid; el < m * 32; el += 256) {
    const int out_r = el >> 5;
    const int out_c = el & 31;
    float total = 0.0f;
#pragma unroll
    for (int cs = 0; cs < SPLIT_K; ++cs) {
      total += __ldcg(&g_u42_qpn8_part[tile * SPLIT_K + cs][out_r * 32 + out_c]);
    }
    output[static_cast<size_t>(out_r) * n + tile * 32 + out_c] =
        __float2half_rn(total);
  }
}

void sm70_qpn8_m64_gemm_out(torch::Tensor out, torch::Tensor input,
                            torch::Tensor codes, torch::Tensor group_scales) {
  TORCH_CHECK(out.is_cuda() && input.is_cuda() && codes.is_cuda() &&
              group_scales.is_cuda());
  TORCH_CHECK(out.scalar_type() == at::kHalf &&
              input.scalar_type() == at::kHalf &&
              codes.scalar_type() == at::kByte &&
              group_scales.scalar_type() == at::kHalf);
  TORCH_CHECK(out.is_contiguous() && input.is_contiguous() &&
              codes.is_contiguous() && group_scales.is_contiguous());
  TORCH_CHECK(input.dim() == 2 && out.dim() == 2 && codes.dim() == 2 &&
              group_scales.dim() == 2);
  const int m = static_cast<int>(input.size(0));
  const int k = static_cast<int>(input.size(1));
  const int n = static_cast<int>(out.size(1));
  if (m == 0) return;
  TORCH_CHECK(m >= 1 && m <= 64 && out.size(0) == m && n > 0 && (n % 32 == 0) &&
              k >= 256 && (k % 256 == 0) &&
              codes.numel() == static_cast<int64_t>(n) * k);
  const bool channel_scales =
      (group_scales.size(0) == 1 && group_scales.size(1) == n);
  const bool row_group_int8 =
      (group_scales.size(0) == k / 128 && group_scales.size(1) == n);
  const bool block_scales =
      (group_scales.size(0) == k / 128 && group_scales.size(1) == n / 32);
  TORCH_CHECK(channel_scales || row_group_int8 || block_scales,
              "sm70_qpn8_m64_gemm_out: unsupported group_scales shape");

  const c10::cuda::CUDAGuard guard(input.device());
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 7 && props->minor == 0);
  auto stream = at::cuda::getCurrentCUDAStream().stream();

  half* out_p = reinterpret_cast<half*>(out.data_ptr());
  const half* in_p = reinterpret_cast<const half*>(input.data_ptr());
  const uint8_t* c_p = codes.data_ptr<uint8_t>();
  const half* s_p = reinterpret_cast<const half*>(group_scales.data_ptr());

  // Cooperative dequant + SMEM staging.  A K split across CTAs lets the
  // 24-tile QKV projection fill all 80 SMs; the partials are reduced by the
  // last CTA of a tile (static workspace + per-tile counter, graph safe).
  if ((n / 32) <= kU42SkMaxTiles) {
    const int tiles = n / 32;
    const int k_blocks = k >> 7;
    int split_k = 1;
    if (channel_scales && tiles < 64) {
      if (k_blocks % 8 == 0 && (k_blocks >> 3) >= 2) {
        split_k = 8;
      } else if (k_blocks % 4 == 0 && (k_blocks >> 2) >= 2) {
        split_k = 4;
      } else if (k_blocks % 2 == 0 && (k_blocks >> 1) >= 2) {
        split_k = 2;
      }
    }
    if (tiles * split_k <= kU42SkMaxSlots) {
      const dim3 grid(tiles, split_k);
#define VLLM_SM70_U4_QPN8_LAUNCH(SK, RGI, CS)                             \
  dflash2_qpn8_m64_opt_sm70_kernel<RGI, CS, SK>                          \
      <<<grid, 256, 0, stream>>>(out_p, in_p, c_p, s_p, m, n, k)
      if (row_group_int8) {
        VLLM_SM70_U4_QPN8_LAUNCH(1, true, false);
      } else if (channel_scales) {
        if (split_k == 8) {
          VLLM_SM70_U4_QPN8_LAUNCH(8, false, true);
        } else if (split_k == 4) {
          VLLM_SM70_U4_QPN8_LAUNCH(4, false, true);
        } else if (split_k == 2) {
          VLLM_SM70_U4_QPN8_LAUNCH(2, false, true);
        } else {
          VLLM_SM70_U4_QPN8_LAUNCH(1, false, true);
        }
      } else {
        VLLM_SM70_U4_QPN8_LAUNCH(1, false, false);
      }
#undef VLLM_SM70_U4_QPN8_LAUNCH
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
  }

  if (row_group_int8) {
    dflash2_qpn8_m64_sm70_kernel<true, false>
        <<<n / 32, 256, 0, stream>>>(out_p, in_p, c_p, s_p, m, n, k);
  } else if (channel_scales) {
    dflash2_qpn8_m64_sm70_kernel<false, true>
        <<<n / 32, 256, 0, stream>>>(out_p, in_p, c_p, s_p, m, n, k);
  } else {
    dflash2_qpn8_m64_sm70_kernel<false, false>
        <<<n / 32, 256, 0, stream>>>(out_p, in_p, c_p, s_p, m, n, k);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ============================================================================
// Multi-Request (1 <= B <= 8, <<<B, 256>>>) Fused TP4 NVLink P2P Top-24 Merge
// + Reference-Row Guard + DFlash2 Sparse Rejection
// ============================================================================
constexpr size_t kDf2MrSlotBytes = 64 * 24 * sizeof(uint4);  // 24576 B

__device__ int g_df2_mr_any_ref = 0;
__device__ unsigned g_df2_mr_done = 0u;

struct DFlash2MultiMergeRejectArgs {
  const float* local_vals;       // [B * 8, 24] fp32
  const int64_t* local_ids;      // [B * 8, 24] int64
  const int64_t* draft_ids;      // [max_reqs, 7, draft_k] int64
  const float* draft_logits;     // [max_reqs, 7, draft_k] fp32
  const int32_t* draft_sampled;  // [B * 8] int32
  const int64_t* positions;      // [B * 8] int64
  const int32_t* idx_mapping;    // [B] int32
  const float* temperatures;     // [max_reqs] fp32
  const float* top_ps;           // [max_reqs] fp32
  const int64_t* seeds;          // [max_reqs] int64
  int64_t* out_sampled;          // [B, 8] int64
  int32_t* out_num_sampled;      // [B] int32
  int32_t* any_ref;              // [1] int32
  int32_t* req_ref_i32;          // [B] int32
  int32_t* row_certified_i32;    // [B * 8] int32
  bool* row_ref_bool;            // [B * 8] bool
  int64_t* counters;             // [2] int64
  unsigned char* buf[4];         // Dedicated 192 KiB IPC buffers
  unsigned* seq;                 // [8] per-CTA sequence counters
  int64_t draft_stride0;
  int64_t draft_stride1;
  int draft_k;
  int rank;
  int num_reqs;
};

__device__ __forceinline__ unsigned char* df2_mr_pick_buf(
    const DFlash2MultiMergeRejectArgs& a, int r) {
  return (r == 0) ? a.buf[0]
                  : ((r == 1) ? a.buf[1] : ((r == 2) ? a.buf[2] : a.buf[3]));
}

__device__ __forceinline__ float df2_mr_triton_expf(float x) {
  float r;
  asm("mul.f32 %0, %1, 0f3FB8AA3B;\n\t"
      "ex2.approx.f32 %0, %0;"
      : "=f"(r)
      : "f"(x));
  return r;
}

__device__ __forceinline__ float df2_mr_warp_max_f32(float v) {
#pragma unroll
  for (int s = 16; s > 0; s >>= 1) {
    const float o = __shfl_xor_sync(0xffffffffu, v, s);
    v = (o > v) ? o : v;
  }
  return v;
}

__device__ __forceinline__ float df2_mr_warp_sum_f32(float v) {
#pragma unroll
  for (int s = 16; s > 0; s >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, s);
  }
  return v;
}

__device__ __forceinline__ float df2_mr_warp_inclusive_scan_f32(float v,
                                                                int lane) {
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const float up = __shfl_up_sync(0xffffffffu, v, off);
    if (lane >= off) v += up;
  }
  return v;
}

__device__ __forceinline__ uint64_t df2_mr_make_vocab_tie_key(float value,
                                                              uint32_t token,
                                                              uint32_t col) {
  uint32_t bits = __float_as_uint(value);
  if (value == 0.0f) bits = 0u;
  const uint32_t numeric =
      (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
  return (static_cast<uint64_t>(numeric) << 32) |
         (static_cast<uint64_t>(token & 0x00FFFFFFu) << 8) |
         static_cast<uint64_t>(col & 0xFFu);
}

__device__ __forceinline__ void df2_mr_philox4x32_10(uint64_t seed,
                                                     uint64_t offset,
                                                     uint32_t& c0, uint32_t& c1,
                                                     uint32_t& c2,
                                                     uint32_t& c3) {
  constexpr uint32_t PHILOX_KEY_A = 0x9E3779B9u;
  constexpr uint32_t PHILOX_KEY_B = 0xBB67AE85u;
  constexpr uint32_t PHILOX_ROUND_A = 0xD2511F53u;
  constexpr uint32_t PHILOX_ROUND_B = 0xCD9E8D57u;
  uint32_t k0 = static_cast<uint32_t>(seed & 0xffffffffull);
  uint32_t k1 = static_cast<uint32_t>((seed >> 32) & 0xffffffffull);
  c0 = static_cast<uint32_t>(offset & 0xffffffffull);
  c1 = static_cast<uint32_t>((offset >> 32) & 0xffffffffull);
  c2 = 0u;
  c3 = 0u;
#pragma unroll
  for (int r = 0; r < 10; ++r) {
    const uint32_t _c0 = c0, _c2 = c2;
    c0 = __umulhi(PHILOX_ROUND_B, _c2) ^ c1 ^ k0;
    c2 = __umulhi(PHILOX_ROUND_A, _c0) ^ c3 ^ k1;
    c1 = PHILOX_ROUND_B * _c2;
    c3 = PHILOX_ROUND_A * _c0;
    k0 += PHILOX_KEY_A;
    k1 += PHILOX_KEY_B;
  }
}

__device__ __forceinline__ float df2_mr_rand32_nozero(uint64_t seed,
                                                      uint64_t offset) {
  uint32_t c0, c1, c2, c3;
  df2_mr_philox4x32_10(seed, offset, c0, c1, c2, c3);
  int32_t x = static_cast<int32_t>(c0);
  x = (x < 0) ? (-x - 1) : x;
  const float u = static_cast<float>(x) * 4.6566127342e-10f;
  return (u > 4.6566127342e-10f) ? u : 4.6566127342e-10f;
}

template <bool USE_FP64>
__global__ void __launch_bounds__(256, 1)
    dflash2_tp4_merge_and_reject_multi_kernel(DFlash2MultiMergeRejectArgs a) {
  const int b = static_cast<int>(blockIdx.x);  // 0 .. num_reqs-1
  const int tid = static_cast<int>(threadIdx.x);
  const int row = tid >> 5;   // 0..7
  const int lane = tid & 31;  // 0..31
  const int rk = a.rank;
  const int p0 = rk ^ 1, p1 = rk ^ 2, p2 = rk ^ 3;
  const unsigned tag = df2_ldv_u32(&a.seq[b]) + 1u;
  const unsigned par = tag & 1u;
  const unsigned magic = tag ^ 0xA55A5AA5u;

  __shared__ uint64_t s_key[8][128];
  __shared__ float s_raw_val[8][96];
  __shared__ int s_row_ref[8];
  __shared__ int s_accept[7];
  __shared__ int64_t s_proposed[7];
  __shared__ int64_t s_draft_id[64];
  __shared__ float s_draft_val[64];

  // ---- Step 1: 16B volatile NVLink P2P AllGather (per-CTA slice b) ----
  const size_t own_off = (static_cast<size_t>(par) * 4 + rk) * kDf2MrSlotBytes;
  unsigned char* const self_buf = df2_mr_pick_buf(a, rk);
  if (lane < 24) {
    const int idx = (b * 8 + row) * 24 + lane;
    const float val = a.local_vals[idx];
    const uint32_t tok = static_cast<uint32_t>(a.local_ids[idx]);
    const uint4 pkt = make_uint4(__float_as_uint(val), tok, tag, magic);
    df2_st_vol_u4(
        reinterpret_cast<uint4*>(df2_mr_pick_buf(a, p0) + own_off) + idx, pkt);
    df2_st_vol_u4(
        reinterpret_cast<uint4*>(df2_mr_pick_buf(a, p1) + own_off) + idx, pkt);
    df2_st_vol_u4(
        reinterpret_cast<uint4*>(df2_mr_pick_buf(a, p2) + own_off) + idx, pkt);

    const int own_col = rk * 24 + lane;
    s_raw_val[row][own_col] = val;
    s_key[row][own_col] =
        df2_mr_make_vocab_tie_key(val, tok, static_cast<uint32_t>(own_col));

    const uint4* in_p0 =
        reinterpret_cast<const uint4*>(
            self_buf + (static_cast<size_t>(par) * 4 + p0) * kDf2MrSlotBytes) +
        idx;
    const uint4* in_p1 =
        reinterpret_cast<const uint4*>(
            self_buf + (static_cast<size_t>(par) * 4 + p1) * kDf2MrSlotBytes) +
        idx;
    const uint4* in_p2 =
        reinterpret_cast<const uint4*>(
            self_buf + (static_cast<size_t>(par) * 4 + p2) * kDf2MrSlotBytes) +
        idx;

    uint4 pk0, pk1, pk2;
    unsigned done = 0u;
    const long long start = clock64();
    unsigned iter = 0u;
    while (done != 7u) {
      if ((done & 1u) == 0u) {
        pk0 = df2_ld_vol_u4(in_p0);
        if (pk0.z == tag && pk0.w == magic) done |= 1u;
      }
      if ((done & 2u) == 0u) {
        pk1 = df2_ld_vol_u4(in_p1);
        if (pk1.z == tag && pk1.w == magic) done |= 2u;
      }
      if ((done & 4u) == 0u) {
        pk2 = df2_ld_vol_u4(in_p2);
        if (pk2.z == tag && pk2.w == magic) done |= 4u;
      }
      if (((++iter & 0xffffu) == 0u) && (clock64() - start > 4000000000LL)) {
        __trap();
      }
    }
    const int c0 = p0 * 24 + lane;
    const float v0 = __uint_as_float(pk0.x);
    s_raw_val[row][c0] = v0;
    s_key[row][c0] =
        df2_mr_make_vocab_tie_key(v0, pk0.y, static_cast<uint32_t>(c0));

    const int c1 = p1 * 24 + lane;
    const float v1 = __uint_as_float(pk1.x);
    s_raw_val[row][c1] = v1;
    s_key[row][c1] =
        df2_mr_make_vocab_tie_key(v1, pk1.y, static_cast<uint32_t>(c1));

    const int c2 = p2 * 24 + lane;
    const float v2 = __uint_as_float(pk2.x);
    s_raw_val[row][c2] = v2;
    s_key[row][c2] =
        df2_mr_make_vocab_tie_key(v2, pk2.y, static_cast<uint32_t>(c2));
  } else {
    const int base_pad = 96 + (lane - 24) * 4;
    s_key[row][base_pad + 0] = 0ULL;
    s_key[row][base_pad + 1] = 0ULL;
    s_key[row][base_pad + 2] = 0ULL;
    s_key[row][base_pad + 3] = 0ULL;
  }
  __syncwarp();

  // ---- Step 2: 128-element descending warp bitonic sort ----
#pragma unroll
  for (int size = 2; size <= 128; size <<= 1) {
#pragma unroll
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int pair_idx = lane + p * 32;
        const int block_idx = pair_idx / stride;
        const int pos = (block_idx * 2) * stride + (pair_idx & (stride - 1));
        const int partner = pos + stride;
        const bool desc_dir = ((pos & size) == 0);
        const uint64_t ka = s_key[row][pos];
        const uint64_t kb = s_key[row][partner];
        if ((ka < kb) == desc_dir) {
          s_key[row][pos] = kb;
          s_key[row][partner] = ka;
        }
      }
      __syncwarp();
    }
  }

  // ---- Step 3: Exact reference-row guard + target compact softmax/LSE ----
  const int req = a.idx_mapping[b];
  const float temperature = a.temperatures[req];
  const float top_p = a.top_ps[req];
  const int64_t seed = a.seeds[req];

  const bool valid24 = (lane < 24);
  float top_val = -INFINITY;
  int64_t top_id = 0;
  if (valid24) {
    const uint64_t k = s_key[row][lane];
    top_val = s_raw_val[row][k & 255u];
    top_id = static_cast<int64_t>((k >> 8) & 0xFFFFFFu);
  }
  const float val0 = __shfl_sync(0xffffffffu, top_val, 0);
  const float val19 = __shfl_sync(0xffffffffu, top_val, 19);
  const float val23 = __shfl_sync(0xffffffffu, top_val, 23);
  const float first = __fdiv_rn(val0, temperature);
  const float cutoff = __fdiv_rn(val19, temperature);
  const float last = __fdiv_rn(val23, temperature);
  const float logits = valid24 ? __fdiv_rn(top_val, temperature) : -INFINITY;
  const bool keep_k = valid24 && (logits >= cutoff);
  const float k_logits = keep_k ? logits : -INFINITY;
  const float k_max = df2_mr_warp_max_f32(k_logits);
  const float unnorm = keep_k ? df2_mr_triton_expf(k_logits - k_max) : 0.0f;
  const float norm = df2_mr_warp_sum_f32(unnorm);
  const float prob = __fdiv_rn(unnorm, norm);
  const float before = df2_mr_warp_inclusive_scan_f32(prob, lane) - prob;
  constexpr float kMargin = 16.0f * 24.0f * 1.1920928955078125e-7f;
  const bool near_cutoff =
      __any_sync(0xffffffffu, valid24 && (fabsf(before - top_p) <= kMargin));
  const bool in_nucleus = keep_k && ((top_p >= 1.0f) || (before < top_p));
  const bool underflow = __any_sync(0xffffffffu, in_nucleus && (prob == 0.0f));
  const bool has_nan = __any_sync(0xffffffffu, valid24 && isnan(top_val));
  const bool has_sentinel =
      __any_sync(0xffffffffu, valid24 && (top_id == 0xFFFFFFLL));
  const bool bad_first = isnan(first) || isinf(first);
  const bool row_ref = (last >= cutoff) || bad_first || has_nan ||
                       has_sentinel || underflow ||
                       (near_cutoff && (top_p < 1.0f));
  if (lane == 0) s_row_ref[row] = row_ref ? 1 : 0;

  const float t_logits = in_nucleus ? k_logits : -INFINITY;
  const float kept_max = df2_mr_warp_max_f32(t_logits);
  const float kept_sumexp = df2_mr_warp_sum_f32(
      in_nucleus ? df2_mr_triton_expf(t_logits - kept_max) : 0.0f);
  const float target_lse = kept_max + logf(kept_sumexp);

  // ---- Step 4: Parallel 7-step draft acceptance (warps 0..6) ----
  int64_t di0 = 0, di1 = 0;
  float dl0 = -INFINITY, dl1 = -INFINITY;
  float draft_lse = 0.0f;
  if (row < 7) {
    const int64_t proposed =
        static_cast<int64_t>(a.draft_sampled[b * 8 + row + 1]);
    const float target_prop_logit = df2_mr_warp_max_f32(
        (in_nucleus && (top_id == proposed)) ? t_logits : -INFINITY);
    const int64_t d_base = static_cast<int64_t>(req) * a.draft_stride0 +
                           static_cast<int64_t>(row) * a.draft_stride1;
    const bool dm0 = (lane < a.draft_k);
    const bool dm1 = ((lane + 32) < a.draft_k);
    if (dm0) {
      di0 = a.draft_ids[d_base + lane];
      dl0 = a.draft_logits[d_base + lane];
    }
    if (dm1) {
      di1 = a.draft_ids[d_base + lane + 32];
      dl1 = a.draft_logits[d_base + lane + 32];
    }
    const float dmax_lane = (dl0 > dl1) ? dl0 : dl1;
    const float draft_max = df2_mr_warp_max_f32(dmax_lane);
    const float e0 = (dm0 && draft_max > -INFINITY)
                         ? df2_mr_triton_expf(dl0 - draft_max)
                         : 0.0f;
    const float e1 = (dm1 && draft_max > -INFINITY)
                         ? df2_mr_triton_expf(dl1 - draft_max)
                         : 0.0f;
    const float draft_sumexp = df2_mr_warp_sum_f32(e0 + e1);
    draft_lse = draft_max + logf(draft_sumexp);
    const float mp0 = (dm0 && di0 == proposed) ? dl0 : -INFINITY;
    const float mp1 = (dm1 && di1 == proposed) ? dl1 : -INFINITY;
    const float draft_prop_logit = df2_mr_warp_max_f32((mp0 > mp1) ? mp0 : mp1);
    if (lane == 0) {
      const int64_t pos = a.positions[b * 8 + row];
      const float u = df2_mr_rand32_nozero(static_cast<uint64_t>(seed),
                                           static_cast<uint64_t>(pos));
      const bool acc = (target_prop_logit - target_lse) >
                       (logf(u) + draft_prop_logit - draft_lse);
      s_accept[row] = acc ? 1 : 0;
      s_proposed[row] = proposed;
    }
  }
  __syncthreads();

  // ---- Step 5: Per-request flags + cross-CTA any_ref + Gumbel resample ----
  const int req_ref = s_row_ref[0] | s_row_ref[1] | s_row_ref[2] |
                      s_row_ref[3] | s_row_ref[4] | s_row_ref[5] |
                      s_row_ref[6] | s_row_ref[7];
  if (tid < 8) {
    a.row_certified_i32[b * 8 + tid] = 1 - req_ref;
    a.row_ref_bool[b * 8 + tid] = (req_ref != 0);
  }
  if (tid == 0) {
    a.req_ref_i32[b] = req_ref;
    df2_st1_u32(&a.seq[b], tag);
    if (a.num_reqs == 1) {
      a.any_ref[0] = req_ref;
      a.counters[req_ref] += 1;
    } else {
      if (req_ref != 0) atomicOr(&g_df2_mr_any_ref, 1);
      const unsigned prev = df2_atom_add_acq_rel(&g_df2_mr_done, 1u);
      if (prev == static_cast<unsigned>(a.num_reqs - 1)) {
        const int global_ref = atomicExch(&g_df2_mr_any_ref, 0);
        atomicExch(&g_df2_mr_done, 0u);
        a.any_ref[0] = global_ref;
        a.counters[global_ref] += 1;
      }
    }
  }
  // Certified requests still write their sampled tokens even if another request
  // in the batch triggers _dense_predicated() (which guards on req_ref_i32[b]).
  if (req_ref != 0) return;

  int resample_step = 7;
#pragma unroll
  for (int s = 6; s >= 0; --s) {
    if (s_accept[s] == 0) resample_step = s;
  }
  int64_t* const out_row_sampled = a.out_sampled + static_cast<int64_t>(b) * 8;
  if (row == 0 && lane < resample_step) {
    out_row_sampled[lane] = s_proposed[lane];
  }
  if (row != resample_step) return;

  float res_logit = t_logits;
  if (resample_step < 7) {
    if (lane < a.draft_k) {
      s_draft_id[lane] = di0;
      s_draft_val[lane] = dl0;
    }
    if ((lane + 32) < a.draft_k) {
      s_draft_id[lane + 32] = di1;
      s_draft_val[lane + 32] = dl1;
    }
    __syncwarp();
    float d_at_t = -INFINITY;
    if (valid24) {
      for (int d = 0; d < a.draft_k; ++d) {
        if (s_draft_id[d] == top_id) {
          const float dv = s_draft_val[d];
          if (dv > d_at_t) d_at_t = dv;
        }
      }
    }
    const float t_lp = t_logits - target_lse;
    const float d_lp = d_at_t - draft_lse;
    const float ratio = df2_mr_triton_expf(d_lp - t_lp);
    res_logit =
        (in_nucleus && (ratio < 1.0f)) ? (t_lp + log1pf(-ratio)) : -INFINITY;
  }

  const float finite_res =
      (in_nucleus && !isnan(res_logit)) ? res_logit : -INFINITY;
  const bool has_valid_res = (df2_mr_warp_max_f32(finite_res) > -INFINITY);
  const float safe_tgt =
      (in_nucleus && !isnan(t_logits)) ? t_logits : -INFINITY;
  res_logit = has_valid_res ? finite_res : safe_tgt;

  const int64_t pos = a.positions[b * 8 + resample_step];
  uint32_t gs0, gs1, gs2, gs3;
  df2_mr_philox4x32_10(static_cast<uint64_t>(seed), static_cast<uint64_t>(pos),
                       gs0, gs1, gs2, gs3);
  const uint64_t gumbel_seed = static_cast<uint64_t>(gs0);

  int best_lane = lane;
  if constexpr (USE_FP64) {
    double score = -INFINITY;
    if (in_nucleus) {
      if (temperature != 0.0f) {
        uint32_t lo, hi, u2, u3;
        df2_mr_philox4x32_10(gumbel_seed, static_cast<uint64_t>(top_id), lo, hi,
                             u2, u3);
        const uint64_t r64 =
            (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
        double u64 = static_cast<double>(r64) * 5.421010862427522170037e-20;
        if (u64 < 2.2250738585072014e-308) u64 = 2.2250738585072014e-308;
        const double noise = -log(-log(u64));
        score = static_cast<double>(res_logit) + noise;
      } else {
        score = static_cast<double>(res_logit);
      }
    }
    double best_val = score;
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
      const double ov = __shfl_xor_sync(0xffffffffu, best_val, s);
      const int ol = __shfl_xor_sync(0xffffffffu, best_lane, s);
      if (ov > best_val || (ov == best_val && ol < best_lane)) {
        best_val = ov;
        best_lane = ol;
      }
    }
  } else {
    float score = -INFINITY;
    if (in_nucleus) {
      if (temperature != 0.0f) {
        const float u32 =
            df2_mr_rand32_nozero(gumbel_seed, static_cast<uint64_t>(top_id));
        const float noise = -logf(-log1pf(-u32));
        score = res_logit + noise;
      } else {
        score = res_logit;
      }
    }
    float best_val = score;
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, best_val, s);
      const int ol = __shfl_xor_sync(0xffffffffu, best_lane, s);
      if (ov > best_val || (ov == best_val && ol < best_lane)) {
        best_val = ov;
        best_lane = ol;
      }
    }
  }
  const int64_t selected_token = __shfl_sync(0xffffffffu, top_id, best_lane);
  if (lane == 0) {
    out_row_sampled[resample_step] = selected_token;
    a.out_num_sampled[b] = resample_step + 1;
  }
}

void sm70_dflash2_tp4_merge_and_reject_multi_out(
    torch::Tensor out_sampled, torch::Tensor out_num_sampled,
    torch::Tensor any_ref, torch::Tensor req_ref_i32,
    torch::Tensor row_certified_i32, torch::Tensor row_ref_bool,
    torch::Tensor counters, torch::Tensor local_vals, torch::Tensor local_ids,
    torch::Tensor draft_ids, torch::Tensor draft_logits,
    torch::Tensor draft_sampled, torch::Tensor positions,
    torch::Tensor idx_mapping, torch::Tensor temperatures, torch::Tensor top_ps,
    torch::Tensor seeds, std::vector<int64_t> buffers, torch::Tensor seq,
    int64_t rank, bool use_fp64) {
  const c10::cuda::CUDAGuard guard(local_vals.device());
  TORCH_CHECK(
      local_vals.is_cuda() && local_ids.is_cuda() && draft_ids.is_cuda() &&
          draft_logits.is_cuda() && draft_sampled.is_cuda() &&
          positions.is_cuda() && idx_mapping.is_cuda() &&
          temperatures.is_cuda() && top_ps.is_cuda() && seeds.is_cuda() &&
          out_sampled.is_cuda() && out_num_sampled.is_cuda() &&
          any_ref.is_cuda() && req_ref_i32.is_cuda() &&
          row_certified_i32.is_cuda() && row_ref_bool.is_cuda() &&
          counters.is_cuda() && seq.is_cuda(),
      "sm70_dflash2_tp4_merge_and_reject_multi_out: all tensors must be CUDA");
  TORCH_CHECK(local_vals.scalar_type() == at::kFloat &&
                  local_ids.scalar_type() == at::kLong &&
                  draft_ids.scalar_type() == at::kLong &&
                  draft_logits.scalar_type() == at::kFloat &&
                  draft_sampled.scalar_type() == at::kInt &&
                  positions.scalar_type() == at::kLong &&
                  idx_mapping.scalar_type() == at::kInt &&
                  temperatures.scalar_type() == at::kFloat &&
                  top_ps.scalar_type() == at::kFloat &&
                  seeds.scalar_type() == at::kLong &&
                  out_sampled.scalar_type() == at::kLong &&
                  out_num_sampled.scalar_type() == at::kInt &&
                  any_ref.scalar_type() == at::kInt &&
                  req_ref_i32.scalar_type() == at::kInt &&
                  row_certified_i32.scalar_type() == at::kInt &&
                  row_ref_bool.scalar_type() == at::kBool &&
                  counters.scalar_type() == at::kLong &&
                  seq.scalar_type() == at::kInt,
              "sm70_dflash2_tp4_merge_and_reject_multi_out: dtype mismatch");
  TORCH_CHECK(
      local_vals.is_contiguous() && local_ids.is_contiguous() &&
          draft_ids.is_contiguous() && draft_logits.is_contiguous() &&
          draft_sampled.is_contiguous() && positions.is_contiguous() &&
          idx_mapping.is_contiguous() && temperatures.is_contiguous() &&
          top_ps.is_contiguous() && seeds.is_contiguous() &&
          out_sampled.is_contiguous() && out_num_sampled.is_contiguous() &&
          any_ref.is_contiguous() && req_ref_i32.is_contiguous() &&
          row_certified_i32.is_contiguous() && row_ref_bool.is_contiguous() &&
          counters.is_contiguous() && seq.is_contiguous(),
      "sm70_dflash2_tp4_merge_and_reject_multi_out: contiguous required");
  TORCH_CHECK(local_vals.dim() == 2 && (local_vals.size(0) % 8 == 0) &&
                  local_vals.size(1) == 24 &&
                  local_ids.sizes() == local_vals.sizes(),
              "sm70_dflash2_tp4_merge_and_reject_multi_out: invalid probe");
  const int B = static_cast<int>(local_vals.size(0) / 8);
  const int rows = B * 8;
  TORCH_CHECK(
      B >= 1 && B <= 8 && draft_ids.dim() == 3 && draft_ids.size(1) == 7 &&
          draft_logits.sizes() == draft_ids.sizes() && draft_ids.size(2) >= 1 &&
          draft_ids.size(2) <= 64 && draft_sampled.numel() >= rows &&
          positions.numel() >= rows && idx_mapping.numel() >= B &&
          out_sampled.dim() == 2 && out_sampled.size(0) == B &&
          out_sampled.size(1) == 8 && out_num_sampled.numel() >= B &&
          any_ref.numel() == 1 && req_ref_i32.numel() >= B &&
          row_certified_i32.numel() == rows && row_ref_bool.numel() == rows &&
          counters.numel() == 2 && buffers.size() == 4 && seq.numel() >= B &&
          rank >= 0 && rank < 4,
      "sm70_dflash2_tp4_merge_and_reject_multi_out: invalid shapes");

  DFlash2MultiMergeRejectArgs a{};
  a.local_vals = local_vals.data_ptr<float>();
  a.local_ids = local_ids.data_ptr<int64_t>();
  a.draft_ids = draft_ids.data_ptr<int64_t>();
  a.draft_logits = draft_logits.data_ptr<float>();
  a.draft_sampled = draft_sampled.data_ptr<int32_t>();
  a.positions = positions.data_ptr<int64_t>();
  a.idx_mapping = idx_mapping.data_ptr<int32_t>();
  a.temperatures = temperatures.data_ptr<float>();
  a.top_ps = top_ps.data_ptr<float>();
  a.seeds = seeds.data_ptr<int64_t>();
  a.out_sampled = out_sampled.data_ptr<int64_t>();
  a.out_num_sampled = out_num_sampled.data_ptr<int32_t>();
  a.any_ref = any_ref.data_ptr<int32_t>();
  a.req_ref_i32 = req_ref_i32.data_ptr<int32_t>();
  a.row_certified_i32 = row_certified_i32.data_ptr<int32_t>();
  a.row_ref_bool = row_ref_bool.data_ptr<bool>();
  a.counters = counters.data_ptr<int64_t>();
  for (int q = 0; q < 4; ++q) {
    a.buf[q] = reinterpret_cast<unsigned char*>(buffers[q]);
  }
  a.seq = reinterpret_cast<unsigned*>(seq.data_ptr<int32_t>());
  a.draft_stride0 = draft_ids.stride(0);
  a.draft_stride1 = draft_ids.stride(1);
  a.draft_k = static_cast<int>(draft_ids.size(2));
  a.rank = static_cast<int>(rank);
  a.num_reqs = B;

  auto st = at::cuda::getCurrentCUDAStream().stream();
  if (use_fp64) {
    dflash2_tp4_merge_and_reject_multi_kernel<true><<<B, 256, 0, st>>>(a);
  } else {
    dflash2_tp4_merge_and_reject_multi_kernel<false><<<B, 256, 0, st>>>(a);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

constexpr int kDFlashPagedGqaDim = 128;
constexpr int kDFlashPagedGqaTileK = 16;
constexpr int kDFlashPagedGqaSmemLd = 136;
constexpr int kMaxDFlashPagedGqaGroups = 1024;
constexpr int kMaxDFlashPagedGqaSplits = 80;

__device__ unsigned g_dflash2_paged_gqa_done[kMaxDFlashPagedGqaGroups];

__device__ __forceinline__ void dflash_bar_sync_wp64(int wp) {
  switch (wp) {
    case 0:
      asm volatile("bar.sync 1, 64;" ::: "memory");
      break;
    case 1:
      asm volatile("bar.sync 2, 64;" ::: "memory");
      break;
    case 2:
      asm volatile("bar.sync 3, 64;" ::: "memory");
      break;
    default:
      asm volatile("bar.sync 4, 64;" ::: "memory");
      break;
  }
}

__device__ __forceinline__ void dflash_mma_m8n8k4_rc(float (&c)[8], uint32_t a0,
                                                     uint32_t a1, uint32_t b0,
                                                     uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]),
        "+f"(c[6]), "+f"(c[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void dflash_mma_m8n8k4_rr(float (&c)[8], uint32_t a0,
                                                     uint32_t a1, uint32_t b0,
                                                     uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]),
        "+f"(c[6]), "+f"(c[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void dflash_stcg_u2(uint2* p, uint2 v) {
  asm volatile("st.global.cg.v2.u32 [%0], {%1,%2};"
               :
               : "l"(p), "r"(v.x), "r"(v.y)
               : "memory");
}

__device__ __forceinline__ uint2 dflash_ldcg_u2(const uint2* p) {
  uint2 v;
  asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];"
               : "=r"(v.x), "=r"(v.y)
               : "l"(p));
  return v;
}

__device__ __forceinline__ void dflash_stcg_f2(float2* p, float2 v) {
  asm volatile("st.global.cg.v2.f32 [%0], {%1,%2};"
               :
               : "l"(p), "f"(v.x), "f"(v.y)
               : "memory");
}

__device__ __forceinline__ float2 dflash_ldcg_f2(const float2* p) {
  float2 v;
  asm volatile("ld.global.cg.v2.f32 {%0,%1}, [%2];"
               : "=f"(v.x), "=f"(v.y)
               : "l"(p));
  return v;
}

__device__ __forceinline__ unsigned dflash_atomic_add_acq_rel_gpu(
    unsigned* addr, unsigned val) {
  unsigned prev;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(prev)
               : "l"(addr), "r"(val)
               : "memory");
  return prev;
}

struct DFlashPagedGqaM8Args {
  const half* q;
  const half* kc;
  const half* vc;
  const int* block_table;
  const int* seq_lens;
  half* out;
  float*
      ws_o;  // [max_groups, max_splits, 8, 128] (used as FP16 [G, 8, S, 128])
  float2* ws_ml;  // [max_groups, 8, max_splits]
  long long sq_tok, sq_head;
  long long so_tok, so_head;
  long long sk_block, sk_tok, sk_head;
  long long sv_block, sv_tok, sv_head;
  int bt_stride, bt_cols;
  int num_pages, page_size, page_shift, page_mask;
  int Hq, G, S;
  int window_left, window_right;
  int min_seq_excl, max_seq_incl;
  bool is_causal;
  float scale;
};

__device__ __forceinline__ void dflash_merge_splits_row(
    const DFlashPagedGqaM8Args& a, int req, int qh, int group_idx, int row,
    int active_splits, int lane) {
  constexpr int D = kDFlashPagedGqaDim;
  const int c4 = lane << 2;
  const float2* bml =
      a.ws_ml + (static_cast<long long>(group_idx) * 8 + row) * a.S;
  const half* base_ho =
      reinterpret_cast<const half*>(a.ws_o) +
      (static_cast<long long>(group_idx) * 8 + row) * a.S * D + c4;

  const float2 ml0 = (lane < active_splits) ? dflash_ldcg_f2(bml + lane)
                                            : make_float2(-1.0e30f, 0.0f);
  float2 ml1 = make_float2(-1.0e30f, 0.0f);
  float2 ml2 = make_float2(-1.0e30f, 0.0f);
  if (active_splits > 32) {
    if (32 + lane < active_splits) ml1 = dflash_ldcg_f2(bml + 32 + lane);
    if (64 + lane < active_splits) ml2 = dflash_ldcg_f2(bml + 64 + lane);
  }

  float M = (ml0.y > 0.0f) ? ml0.x : -1.0e30f;
  if (active_splits > 32) {
    if (ml1.y > 0.0f) M = fmaxf(M, ml1.x);
    if (ml2.y > 0.0f) M = fmaxf(M, ml2.x);
  }
#pragma unroll
  for (int mo = 16; mo > 0; mo >>= 1) {
    M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, mo));
  }

  float w0 = (ml0.y > 0.0f) ? (exp2f(ml0.x - M) * ml0.y) : 0.0f;
  float w1 = 0.0f, w2 = 0.0f;
  if (active_splits > 32) {
    if (ml1.y > 0.0f) w1 = exp2f(ml1.x - M) * ml1.y;
    if (ml2.y > 0.0f) w2 = exp2f(ml2.x - M) * ml2.y;
  }
  float den = w0 + w1 + w2;
#pragma unroll
  for (int mo = 16; mo > 0; mo >>= 1) {
    den += __shfl_xor_sync(0xffffffffu, den, mo);
  }
  const float inv_den = (den > 0.0f) ? (1.0f / fmaxf(den, 1.0e-24f)) : 0.0f;
  w0 *= inv_den;
  w1 *= inv_den;
  w2 *= inv_den;

  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  auto accum_u2 = [&](uint2 u, float w) {
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
    acc.x = fmaf(w, f0.x, acc.x);
    acc.y = fmaf(w, f0.y, acc.y);
    acc.z = fmaf(w, f1.x, acc.z);
    acc.w = fmaf(w, f1.y, acc.w);
  };
  auto accum_chunk32 = [&](int s_base, int chunk_len, float my_w) {
    int s = 0;
    for (; s + 7 < chunk_len; s += 8) {
      const int sb = s_base + s;
      const uint2 u0 = dflash_ldcg_u2(
          reinterpret_cast<const uint2*>(base_ho + (sb + 0) * D));
      const uint2 u1 = dflash_ldcg_u2(
          reinterpret_cast<const uint2*>(base_ho + (sb + 1) * D));
      const uint2 u2 = dflash_ldcg_u2(
          reinterpret_cast<const uint2*>(base_ho + (sb + 2) * D));
      const uint2 u3 = dflash_ldcg_u2(
          reinterpret_cast<const uint2*>(base_ho + (sb + 3) * D));
      const uint2 u4 = dflash_ldcg_u2(
          reinterpret_cast<const uint2*>(base_ho + (sb + 4) * D));
      const uint2 u5 = dflash_ldcg_u2(
          reinterpret_cast<const uint2*>(base_ho + (sb + 5) * D));
      const uint2 u6 = dflash_ldcg_u2(
          reinterpret_cast<const uint2*>(base_ho + (sb + 6) * D));
      const uint2 u7 = dflash_ldcg_u2(
          reinterpret_cast<const uint2*>(base_ho + (sb + 7) * D));
      accum_u2(u0, __shfl_sync(0xffffffffu, my_w, s + 0));
      accum_u2(u1, __shfl_sync(0xffffffffu, my_w, s + 1));
      accum_u2(u2, __shfl_sync(0xffffffffu, my_w, s + 2));
      accum_u2(u3, __shfl_sync(0xffffffffu, my_w, s + 3));
      accum_u2(u4, __shfl_sync(0xffffffffu, my_w, s + 4));
      accum_u2(u5, __shfl_sync(0xffffffffu, my_w, s + 5));
      accum_u2(u6, __shfl_sync(0xffffffffu, my_w, s + 6));
      accum_u2(u7, __shfl_sync(0xffffffffu, my_w, s + 7));
    }
    for (; s < chunk_len; ++s) {
      const uint2 u0 = dflash_ldcg_u2(
          reinterpret_cast<const uint2*>(base_ho + (s_base + s) * D));
      accum_u2(u0, __shfl_sync(0xffffffffu, my_w, s));
    }
  };

  accum_chunk32(0, min(active_splits, 32), w0);
  if (active_splits > 32) {
    accum_chunk32(32, min(active_splits - 32, 32), w1);
    if (active_splits > 64) {
      accum_chunk32(64, active_splits - 64, w2);
    }
  }

  uint2 u;
  half2* h = reinterpret_cast<half2*>(&u);
  h[0] = __floats2half2_rn(acc.x, acc.y);
  h[1] = __floats2half2_rn(acc.z, acc.w);
  *reinterpret_cast<uint2*>(a.out + (req * 8 + row) * a.so_tok +
                            qh * a.so_head + c4) = u;
}

// Single-launch SM70 Warp-Split KT=16 Flash-Decoding Paged GQA kernel (1
// CTA/SM, full-register latency path for B=1 / total_groups * S <= 80):
// - Each of the 8 warps independently runs Q[8,128]@K[16,128]^T -> warp-shuffle
//   softmax -> P[8,16]@V[16,128] with ZERO __syncthreads() in the attention
//   loop.
// - Coalesced 256B K loads via warp-private SMEM (aliased with FP32 merge
// SMEM),
//   single-page lookup for all power-of-2 page_size >= 16 (including 1024),
//   compile-time 1-tile fast path (zero loop / alpha rescaling on
//   window<=2047), and 8x-unrolled branchless FP16 ws_o global merge. 146 regs,
//   0 spills.
__global__ void __launch_bounds__(256, 1)
    dflash2_paged_gqa_m8_kt16_w8_fullreg_kernel(DFlashPagedGqaM8Args a) {
  constexpr int D = kDFlashPagedGqaDim;
  constexpr int KT = kDFlashPagedGqaTileK;
  constexpr int SLD = kDFlashPagedGqaSmemLd;
  constexpr int Warps = 8;

  const int qh = blockIdx.x;
  const int split = blockIdx.y;
  const int req = blockIdx.z;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int actual_N = __ldg(a.seq_lens + req);
  if ((a.min_seq_excl > 0 && actual_N <= a.min_seq_excl) ||
      (a.max_seq_incl > 0 && actual_N > a.max_seq_incl))
    return;
  const int causal_q_offset = max(actual_N - 8, 0);
  const int win_lo =
      (a.window_left >= 0) ? max(0, causal_q_offset - a.window_left) : 0;
  int hi7 = actual_N - 1;
  if (a.is_causal) hi7 = min(hi7, causal_q_offset + 7);
  if (a.window_right >= 0) hi7 = min(hi7, causal_q_offset + 7 + a.window_right);
  const int win_hi_excl = (actual_N > 0) ? (hi7 + 1) : 0;

  if (win_hi_excl <= win_lo) {
    if (split == 0 && tid < 128) {
      const int r = tid >> 4;
      const int c8 = (tid & 15) << 3;
      *reinterpret_cast<uint4*>(a.out + (req * 8 + r) * a.so_tok +
                                qh * a.so_head + c8) = make_uint4(0, 0, 0, 0);
    }
    return;
  }

  // Align start to 16-key boundary for all power-of-2 page sizes >= 16
  // (16..1024+) so every 16-key tile lives inside a single KV page.
  const bool fast_p16plus = (a.page_shift >= 4);
  const int k_start = fast_p16plus ? (win_lo & ~15) : win_lo;
  const int n_tiles = ((win_hi_excl - k_start) + KT - 1) >> 4;
  const int active_splits = min(a.S, (n_tiles + Warps - 1) / Warps);
  if (split >= active_splits) return;

  const int cta_t0 = (split * n_tiles) / active_splits;
  const int cta_t1 = ((split + 1) * n_tiles) / active_splits;
  const int cta_nt = cta_t1 - cta_t0;

  // Alias warp-private ks[8][16][136] (half, 34816 B) and s_of[8][8][136]
  // (float, 34816 B): each warp owns its own slice, so only __syncwarp() is
  // needed between reading ks[warp] and writing s_of[warp].
  __shared__ __align__(16) union {
    half ks[Warps][KT][SLD];
    float s_of[Warps][8][SLD];
  } smem;
  __shared__ __align__(16) half ps[Warps][8][KT];
  __shared__ __align__(16) float2 s_ml[Warps][8];
  __shared__ bool s_is_last;

  const int kvh = qh / a.G;
  const int group_idx = req * a.Hq + qh;
  const int* bt = a.block_table + req * a.bt_stride;
  const half* kc_h = a.kc + static_cast<long long>(kvh) * a.sk_head;
  const half* vc_h = a.vc + static_cast<long long>(kvh) * a.sv_head;

  const int quad = (lane >> 2) & 3;
  const int in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int r_even = ((lane & 16) >> 2) + (lane & 1);
  const int r_odd = r_even + 2;
  const int d_half = (quad >> 1) * 64;
  const int k_sub = (quad & 1) * 8 + in_quad;
  const int v_k_sub = lane & 3;
  const int v_col_sub = quad * 8 + ((lane & 16) >> 2);
  const float scale_log2e = a.scale * 1.4426950408889634074f;

  // Issue Q loads into registers immediately (overlaps with page-table lookup).
  const half* qp =
      a.q + (req * 8 + in_quad) * a.sq_tok + qh * a.sq_head + d_half;
  const uint4 qr0_0 = __ldg(reinterpret_cast<const uint4*>(qp + 0));
  const uint4 qr1_0 = __ldg(reinterpret_cast<const uint4*>(qp + 8));
  const uint4 qr0_1 = __ldg(reinterpret_cast<const uint4*>(qp + 16));
  const uint4 qr1_1 = __ldg(reinterpret_cast<const uint4*>(qp + 24));
  const uint4 qr0_2 = __ldg(reinterpret_cast<const uint4*>(qp + 32));
  const uint4 qr1_2 = __ldg(reinterpret_cast<const uint4*>(qp + 40));
  const uint4 qr0_3 = __ldg(reinterpret_cast<const uint4*>(qp + 48));
  const uint4 qr1_3 = __ldg(reinterpret_cast<const uint4*>(qp + 56));

  auto get_bounds = [&](int r, int& lo, int& hi) {
    const int qpos = causal_q_offset + r;
    lo = (a.window_left >= 0) ? max(0, qpos - a.window_left) : 0;
    hi = actual_N - 1;
    if (a.is_causal) hi = min(hi, qpos);
    if (a.window_right >= 0) hi = min(hi, qpos + a.window_right);
  };
  int lo_e, hi_e, lo_o, hi_o;
  get_bounds(r_even, lo_e, hi_e);
  get_bounds(r_odd, lo_o, hi_o);

  const int c_base = (quad & 1) * 8 + (lane & 2);
  const int col0 = c_base + 0;
  const int col1 = c_base + 1;
  const int col2 = c_base + 4;
  const int col3 = c_base + 5;

  // Coalesced K load geometry: 32 lanes = 2 rows x 16 lanes x 16B = 2x256B.
  const int ck_row0 = lane >> 4;
  const int ck_col8 = (lane & 15) << 3;

  float m_e = -1.0e30f, l_e = 0.0f;
  float m_o = -1.0e30f, l_o = 0.0f;
  float o_acc[4][8] = {};

  if (cta_nt <= Warps && fast_p16plus) {
    // Fast path: <= 1 tile per warp (covers window<=2047 at S>=17 and all short
    // seqs).
    if (warp < cta_nt) {
      const int kb = k_start + ((cta_t0 + warp) << 4);
      const int k_tile_end = min(win_hi_excl, kb + KT);
      int page_fast = -1, off_fast = 0;
      const int blk = kb >> a.page_shift;
      if (blk >= 0 && blk < a.bt_cols) {
        const int p = __ldg(bt + blk);
        if (p >= 0 && p < a.num_pages) {
          page_fast = p;
          off_fast = kb & a.page_mask;
        }
      }

      uint4 kc_r[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) kc_r[i] = make_uint4(0, 0, 0, 0);
      uint2 v0_a = make_uint2(0, 0), v1_a = make_uint2(0, 0),
            v2_a = make_uint2(0, 0), v3_a = make_uint2(0, 0);
      uint2 v0_b = make_uint2(0, 0), v1_b = make_uint2(0, 0),
            v2_b = make_uint2(0, 0), v3_b = make_uint2(0, 0);
      uint2 v0_c = make_uint2(0, 0), v1_c = make_uint2(0, 0),
            v2_c = make_uint2(0, 0), v3_c = make_uint2(0, 0);
      uint2 v0_d = make_uint2(0, 0), v1_d = make_uint2(0, 0),
            v2_d = make_uint2(0, 0), v3_d = make_uint2(0, 0);

      if (page_fast >= 0) {
        const half* kbase = kc_h +
                            static_cast<long long>(page_fast) * a.sk_block +
                            (off_fast + ck_row0) * a.sk_tok + ck_col8;
        const half* vp = vc_h + static_cast<long long>(page_fast) * a.sv_block +
                         (off_fast + v_k_sub) * a.sv_tok + v_col_sub;
        if (kb + KT <= k_tile_end) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            kc_r[i] = __ldg(
                reinterpret_cast<const uint4*>(kbase + (i * 2) * a.sk_tok));
          }
          v0_a = __ldg(reinterpret_cast<const uint2*>(vp + 0));
          v1_a = __ldg(reinterpret_cast<const uint2*>(vp + 32));
          v2_a = __ldg(reinterpret_cast<const uint2*>(vp + 64));
          v3_a = __ldg(reinterpret_cast<const uint2*>(vp + 96));
          const half* vb_p = vp + 4 * a.sv_tok;
          v0_b = __ldg(reinterpret_cast<const uint2*>(vb_p + 0));
          v1_b = __ldg(reinterpret_cast<const uint2*>(vb_p + 32));
          v2_b = __ldg(reinterpret_cast<const uint2*>(vb_p + 64));
          v3_b = __ldg(reinterpret_cast<const uint2*>(vb_p + 96));
          const half* vc_p = vp + 8 * a.sv_tok;
          v0_c = __ldg(reinterpret_cast<const uint2*>(vc_p + 0));
          v1_c = __ldg(reinterpret_cast<const uint2*>(vc_p + 32));
          v2_c = __ldg(reinterpret_cast<const uint2*>(vc_p + 64));
          v3_c = __ldg(reinterpret_cast<const uint2*>(vc_p + 96));
          const half* vd_p = vp + 12 * a.sv_tok;
          v0_d = __ldg(reinterpret_cast<const uint2*>(vd_p + 0));
          v1_d = __ldg(reinterpret_cast<const uint2*>(vd_p + 32));
          v2_d = __ldg(reinterpret_cast<const uint2*>(vd_p + 64));
          v3_d = __ldg(reinterpret_cast<const uint2*>(vd_p + 96));
        } else {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            if (kb + i * 2 + ck_row0 < k_tile_end) {
              kc_r[i] = __ldg(
                  reinterpret_cast<const uint4*>(kbase + (i * 2) * a.sk_tok));
            }
          }
          if (kb + 0 + v_k_sub < k_tile_end) {
            v0_a = __ldg(reinterpret_cast<const uint2*>(vp + 0));
            v1_a = __ldg(reinterpret_cast<const uint2*>(vp + 32));
            v2_a = __ldg(reinterpret_cast<const uint2*>(vp + 64));
            v3_a = __ldg(reinterpret_cast<const uint2*>(vp + 96));
          }
          if (kb + 4 + v_k_sub < k_tile_end) {
            const half* vr = vp + 4 * a.sv_tok;
            v0_b = __ldg(reinterpret_cast<const uint2*>(vr + 0));
            v1_b = __ldg(reinterpret_cast<const uint2*>(vr + 32));
            v2_b = __ldg(reinterpret_cast<const uint2*>(vr + 64));
            v3_b = __ldg(reinterpret_cast<const uint2*>(vr + 96));
          }
          if (kb + 8 + v_k_sub < k_tile_end) {
            const half* vr = vp + 8 * a.sv_tok;
            v0_c = __ldg(reinterpret_cast<const uint2*>(vr + 0));
            v1_c = __ldg(reinterpret_cast<const uint2*>(vr + 32));
            v2_c = __ldg(reinterpret_cast<const uint2*>(vr + 64));
            v3_c = __ldg(reinterpret_cast<const uint2*>(vr + 96));
          }
          if (kb + 12 + v_k_sub < k_tile_end) {
            const half* vr = vp + 12 * a.sv_tok;
            v0_d = __ldg(reinterpret_cast<const uint2*>(vr + 0));
            v1_d = __ldg(reinterpret_cast<const uint2*>(vr + 32));
            v2_d = __ldg(reinterpret_cast<const uint2*>(vr + 64));
            v3_d = __ldg(reinterpret_cast<const uint2*>(vr + 96));
          }
        }
      }

#pragma unroll
      for (int i = 0; i < 8; ++i) {
        *reinterpret_cast<uint4*>(&smem.ks[warp][i * 2 + ck_row0][ck_col8]) =
            kc_r[i];
      }
      __syncwarp();

      const uint4 k0_0 =
          *reinterpret_cast<const uint4*>(&smem.ks[warp][k_sub][d_half + 0]);
      const uint4 k1_0 =
          *reinterpret_cast<const uint4*>(&smem.ks[warp][k_sub][d_half + 8]);
      const uint4 k0_1 =
          *reinterpret_cast<const uint4*>(&smem.ks[warp][k_sub][d_half + 16]);
      const uint4 k1_1 =
          *reinterpret_cast<const uint4*>(&smem.ks[warp][k_sub][d_half + 24]);
      const uint4 k0_2 =
          *reinterpret_cast<const uint4*>(&smem.ks[warp][k_sub][d_half + 32]);
      const uint4 k1_2 =
          *reinterpret_cast<const uint4*>(&smem.ks[warp][k_sub][d_half + 40]);
      const uint4 k0_3 =
          *reinterpret_cast<const uint4*>(&smem.ks[warp][k_sub][d_half + 48]);
      const uint4 k1_3 =
          *reinterpret_cast<const uint4*>(&smem.ks[warp][k_sub][d_half + 56]);

      float s_acc[8] = {};
      dflash_mma_m8n8k4_rc(s_acc, qr0_0.x, qr0_0.y, k0_0.x, k0_0.y);
      dflash_mma_m8n8k4_rc(s_acc, qr0_0.z, qr0_0.w, k0_0.z, k0_0.w);
      dflash_mma_m8n8k4_rc(s_acc, qr1_0.x, qr1_0.y, k1_0.x, k1_0.y);
      dflash_mma_m8n8k4_rc(s_acc, qr1_0.z, qr1_0.w, k1_0.z, k1_0.w);
      dflash_mma_m8n8k4_rc(s_acc, qr0_1.x, qr0_1.y, k0_1.x, k0_1.y);
      dflash_mma_m8n8k4_rc(s_acc, qr0_1.z, qr0_1.w, k0_1.z, k0_1.w);
      dflash_mma_m8n8k4_rc(s_acc, qr1_1.x, qr1_1.y, k1_1.x, k1_1.y);
      dflash_mma_m8n8k4_rc(s_acc, qr1_1.z, qr1_1.w, k1_1.z, k1_1.w);
      dflash_mma_m8n8k4_rc(s_acc, qr0_2.x, qr0_2.y, k0_2.x, k0_2.y);
      dflash_mma_m8n8k4_rc(s_acc, qr0_2.z, qr0_2.w, k0_2.z, k0_2.w);
      dflash_mma_m8n8k4_rc(s_acc, qr1_2.x, qr1_2.y, k1_2.x, k1_2.y);
      dflash_mma_m8n8k4_rc(s_acc, qr1_2.z, qr1_2.w, k1_2.z, k1_2.w);
      dflash_mma_m8n8k4_rc(s_acc, qr0_3.x, qr0_3.y, k0_3.x, k0_3.y);
      dflash_mma_m8n8k4_rc(s_acc, qr0_3.z, qr0_3.w, k0_3.z, k0_3.w);
      dflash_mma_m8n8k4_rc(s_acc, qr1_3.x, qr1_3.y, k1_3.x, k1_3.y);
      dflash_mma_m8n8k4_rc(s_acc, qr1_3.z, qr1_3.w, k1_3.z, k1_3.w);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        s_acc[i] += __shfl_xor_sync(0xffffffffu, s_acc[i], 8);
      }

      const bool full_ok_e = (kb >= lo_e && kb + KT - 1 <= hi_e);
      const bool full_ok_o = (kb >= lo_o && kb + KT - 1 <= hi_o);
      const bool ok_e0 = full_ok_e || (kb + col0 >= lo_e && kb + col0 <= hi_e);
      const bool ok_e1 = full_ok_e || (kb + col1 >= lo_e && kb + col1 <= hi_e);
      const bool ok_e2 = full_ok_e || (kb + col2 >= lo_e && kb + col2 <= hi_e);
      const bool ok_e3 = full_ok_e || (kb + col3 >= lo_e && kb + col3 <= hi_e);
      const bool ok_o0 = full_ok_o || (kb + col0 >= lo_o && kb + col0 <= hi_o);
      const bool ok_o1 = full_ok_o || (kb + col1 >= lo_o && kb + col1 <= hi_o);
      const bool ok_o2 = full_ok_o || (kb + col2 >= lo_o && kb + col2 <= hi_o);
      const bool ok_o3 = full_ok_o || (kb + col3 >= lo_o && kb + col3 <= hi_o);

      const float se0 = ok_e0 ? (s_acc[0] * scale_log2e) : -1.0e30f;
      const float se1 = ok_e1 ? (s_acc[1] * scale_log2e) : -1.0e30f;
      const float se2 = ok_e2 ? (s_acc[4] * scale_log2e) : -1.0e30f;
      const float se3 = ok_e3 ? (s_acc[5] * scale_log2e) : -1.0e30f;
      float mx_e = fmaxf(fmaxf(se0, se1), fmaxf(se2, se3));
      mx_e = fmaxf(mx_e, __shfl_xor_sync(0xffffffffu, mx_e, 2));
      mx_e = fmaxf(mx_e, __shfl_xor_sync(0xffffffffu, mx_e, 4));
      const float pe0 = ok_e0 ? exp2f(se0 - mx_e) : 0.0f;
      const float pe1 = ok_e1 ? exp2f(se1 - mx_e) : 0.0f;
      const float pe2 = ok_e2 ? exp2f(se2 - mx_e) : 0.0f;
      const float pe3 = ok_e3 ? exp2f(se3 - mx_e) : 0.0f;
      float sp_e = (pe0 + pe1) + (pe2 + pe3);
      sp_e += __shfl_xor_sync(0xffffffffu, sp_e, 2);
      sp_e += __shfl_xor_sync(0xffffffffu, sp_e, 4);
      m_e = mx_e;
      l_e = sp_e;

      const float so0 = ok_o0 ? (s_acc[2] * scale_log2e) : -1.0e30f;
      const float so1 = ok_o1 ? (s_acc[3] * scale_log2e) : -1.0e30f;
      const float so2 = ok_o2 ? (s_acc[6] * scale_log2e) : -1.0e30f;
      const float so3 = ok_o3 ? (s_acc[7] * scale_log2e) : -1.0e30f;
      float mx_o = fmaxf(fmaxf(so0, so1), fmaxf(so2, so3));
      mx_o = fmaxf(mx_o, __shfl_xor_sync(0xffffffffu, mx_o, 2));
      mx_o = fmaxf(mx_o, __shfl_xor_sync(0xffffffffu, mx_o, 4));
      const float po0 = ok_o0 ? exp2f(so0 - mx_o) : 0.0f;
      const float po1 = ok_o1 ? exp2f(so1 - mx_o) : 0.0f;
      const float po2 = ok_o2 ? exp2f(so2 - mx_o) : 0.0f;
      const float po3 = ok_o3 ? exp2f(so3 - mx_o) : 0.0f;
      float sp_o = (po0 + po1) + (po2 + po3);
      sp_o += __shfl_xor_sync(0xffffffffu, sp_o, 2);
      sp_o += __shfl_xor_sync(0xffffffffu, sp_o, 4);
      m_o = mx_o;
      l_o = sp_o;

      if (quad < 2) {
        *reinterpret_cast<half2*>(&ps[warp][r_even][col0]) =
            __floats2half2_rn(pe0, pe1);
        *reinterpret_cast<half2*>(&ps[warp][r_even][col2]) =
            __floats2half2_rn(pe2, pe3);
        *reinterpret_cast<half2*>(&ps[warp][r_odd][col0]) =
            __floats2half2_rn(po0, po1);
        *reinterpret_cast<half2*>(&ps[warp][r_odd][col2]) =
            __floats2half2_rn(po2, po3);
      }
      __syncwarp();

      const uint2 pa0 = *reinterpret_cast<const uint2*>(&ps[warp][in_quad][0]);
      const uint2 pa1 = *reinterpret_cast<const uint2*>(&ps[warp][in_quad][4]);
      const uint2 pa2 = *reinterpret_cast<const uint2*>(&ps[warp][in_quad][8]);
      const uint2 pa3 = *reinterpret_cast<const uint2*>(&ps[warp][in_quad][12]);
      dflash_mma_m8n8k4_rr(o_acc[0], pa0.x, pa0.y, v0_a.x, v0_a.y);
      dflash_mma_m8n8k4_rr(o_acc[1], pa0.x, pa0.y, v1_a.x, v1_a.y);
      dflash_mma_m8n8k4_rr(o_acc[2], pa0.x, pa0.y, v2_a.x, v2_a.y);
      dflash_mma_m8n8k4_rr(o_acc[3], pa0.x, pa0.y, v3_a.x, v3_a.y);
      dflash_mma_m8n8k4_rr(o_acc[0], pa1.x, pa1.y, v0_b.x, v0_b.y);
      dflash_mma_m8n8k4_rr(o_acc[1], pa1.x, pa1.y, v1_b.x, v1_b.y);
      dflash_mma_m8n8k4_rr(o_acc[2], pa1.x, pa1.y, v2_b.x, v2_b.y);
      dflash_mma_m8n8k4_rr(o_acc[3], pa1.x, pa1.y, v3_b.x, v3_b.y);
      dflash_mma_m8n8k4_rr(o_acc[0], pa2.x, pa2.y, v0_c.x, v0_c.y);
      dflash_mma_m8n8k4_rr(o_acc[1], pa2.x, pa2.y, v1_c.x, v1_c.y);
      dflash_mma_m8n8k4_rr(o_acc[2], pa2.x, pa2.y, v2_c.x, v2_c.y);
      dflash_mma_m8n8k4_rr(o_acc[3], pa2.x, pa2.y, v3_c.x, v3_c.y);
      dflash_mma_m8n8k4_rr(o_acc[0], pa3.x, pa3.y, v0_d.x, v0_d.y);
      dflash_mma_m8n8k4_rr(o_acc[1], pa3.x, pa3.y, v1_d.x, v1_d.y);
      dflash_mma_m8n8k4_rr(o_acc[2], pa3.x, pa3.y, v2_d.x, v2_d.y);
      dflash_mma_m8n8k4_rr(o_acc[3], pa3.x, pa3.y, v3_d.x, v3_d.y);
    }
  } else {
    bool first_tile = true;
    for (int wt = warp; wt < cta_nt; wt += Warps) {
      const int kb = k_start + ((cta_t0 + wt) << 4);
      const int k_tile_end = min(win_hi_excl, kb + KT);
      int page_fast = -1, off_fast = 0;
      uint4 kc_r[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) kc_r[i] = make_uint4(0, 0, 0, 0);

      if (fast_p16plus) {
        const int blk = kb >> a.page_shift;
        if (blk >= 0 && blk < a.bt_cols) {
          const int p = __ldg(bt + blk);
          if (p >= 0 && p < a.num_pages) {
            page_fast = p;
            off_fast = kb & a.page_mask;
          }
        }
        if (page_fast >= 0) {
          const half* kbase = kc_h +
                              static_cast<long long>(page_fast) * a.sk_block +
                              (off_fast + ck_row0) * a.sk_tok + ck_col8;
          if (kb + KT <= k_tile_end) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              kc_r[i] = __ldg(
                  reinterpret_cast<const uint4*>(kbase + (i * 2) * a.sk_tok));
            }
          } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              if (kb + i * 2 + ck_row0 < k_tile_end) {
                kc_r[i] = __ldg(
                    reinterpret_cast<const uint4*>(kbase + (i * 2) * a.sk_tok));
              }
            }
          }
        }
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int key = kb + i * 2 + ck_row0;
          if (key < k_tile_end) {
            const int blk = (a.page_shift >= 0) ? (key >> a.page_shift)
                                                : (key / a.page_size);
            const int off = (a.page_shift >= 0) ? (key & a.page_mask)
                                                : (key - blk * a.page_size);
            if (blk >= 0 && blk < a.bt_cols) {
              const int p = __ldg(bt + blk);
              if (p >= 0 && p < a.num_pages) {
                kc_r[i] = __ldg(reinterpret_cast<const uint4*>(
                    kc_h + static_cast<long long>(p) * a.sk_block +
                    off * a.sk_tok + ck_col8));
              }
            }
          }
        }
      }

#pragma unroll
      for (int i = 0; i < 8; ++i) {
        *reinterpret_cast<uint4*>(&smem.ks[warp][i * 2 + ck_row0][ck_col8]) =
            kc_r[i];
      }
      __syncwarp();

      const uint4 k0_0 =
          *reinterpret_cast<const uint4*>(&smem.ks[warp][k_sub][d_half + 0]);
      const uint4 k1_0 =
          *reinterpret_cast<const uint4*>(&smem.ks[warp][k_sub][d_half + 8]);
      const uint4 k0_1 =
          *reinterpret_cast<const uint4*>(&smem.ks[warp][k_sub][d_half + 16]);
      const uint4 k1_1 =
          *reinterpret_cast<const uint4*>(&smem.ks[warp][k_sub][d_half + 24]);
      const uint4 k0_2 =
          *reinterpret_cast<const uint4*>(&smem.ks[warp][k_sub][d_half + 32]);
      const uint4 k1_2 =
          *reinterpret_cast<const uint4*>(&smem.ks[warp][k_sub][d_half + 40]);
      const uint4 k0_3 =
          *reinterpret_cast<const uint4*>(&smem.ks[warp][k_sub][d_half + 48]);
      const uint4 k1_3 =
          *reinterpret_cast<const uint4*>(&smem.ks[warp][k_sub][d_half + 56]);

      float s_acc[8] = {};
      dflash_mma_m8n8k4_rc(s_acc, qr0_0.x, qr0_0.y, k0_0.x, k0_0.y);
      dflash_mma_m8n8k4_rc(s_acc, qr0_0.z, qr0_0.w, k0_0.z, k0_0.w);
      dflash_mma_m8n8k4_rc(s_acc, qr1_0.x, qr1_0.y, k1_0.x, k1_0.y);
      dflash_mma_m8n8k4_rc(s_acc, qr1_0.z, qr1_0.w, k1_0.z, k1_0.w);
      dflash_mma_m8n8k4_rc(s_acc, qr0_1.x, qr0_1.y, k0_1.x, k0_1.y);
      dflash_mma_m8n8k4_rc(s_acc, qr0_1.z, qr0_1.w, k0_1.z, k0_1.w);
      dflash_mma_m8n8k4_rc(s_acc, qr1_1.x, qr1_1.y, k1_1.x, k1_1.y);
      dflash_mma_m8n8k4_rc(s_acc, qr1_1.z, qr1_1.w, k1_1.z, k1_1.w);
      dflash_mma_m8n8k4_rc(s_acc, qr0_2.x, qr0_2.y, k0_2.x, k0_2.y);
      dflash_mma_m8n8k4_rc(s_acc, qr0_2.z, qr0_2.w, k0_2.z, k0_2.w);
      dflash_mma_m8n8k4_rc(s_acc, qr1_2.x, qr1_2.y, k1_2.x, k1_2.y);
      dflash_mma_m8n8k4_rc(s_acc, qr1_2.z, qr1_2.w, k1_2.z, k1_2.w);
      dflash_mma_m8n8k4_rc(s_acc, qr0_3.x, qr0_3.y, k0_3.x, k0_3.y);
      dflash_mma_m8n8k4_rc(s_acc, qr0_3.z, qr0_3.w, k0_3.z, k0_3.w);
      dflash_mma_m8n8k4_rc(s_acc, qr1_3.x, qr1_3.y, k1_3.x, k1_3.y);
      dflash_mma_m8n8k4_rc(s_acc, qr1_3.z, qr1_3.w, k1_3.z, k1_3.w);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        s_acc[i] += __shfl_xor_sync(0xffffffffu, s_acc[i], 8);
      }

      const bool full_ok_e = (kb >= lo_e && kb + KT - 1 <= hi_e);
      const bool full_ok_o = (kb >= lo_o && kb + KT - 1 <= hi_o);
      const bool ok_e0 = full_ok_e || (kb + col0 >= lo_e && kb + col0 <= hi_e);
      const bool ok_e1 = full_ok_e || (kb + col1 >= lo_e && kb + col1 <= hi_e);
      const bool ok_e2 = full_ok_e || (kb + col2 >= lo_e && kb + col2 <= hi_e);
      const bool ok_e3 = full_ok_e || (kb + col3 >= lo_e && kb + col3 <= hi_e);
      const bool ok_o0 = full_ok_o || (kb + col0 >= lo_o && kb + col0 <= hi_o);
      const bool ok_o1 = full_ok_o || (kb + col1 >= lo_o && kb + col1 <= hi_o);
      const bool ok_o2 = full_ok_o || (kb + col2 >= lo_o && kb + col2 <= hi_o);
      const bool ok_o3 = full_ok_o || (kb + col3 >= lo_o && kb + col3 <= hi_o);

      const float se0 = ok_e0 ? (s_acc[0] * scale_log2e) : -1.0e30f;
      const float se1 = ok_e1 ? (s_acc[1] * scale_log2e) : -1.0e30f;
      const float se2 = ok_e2 ? (s_acc[4] * scale_log2e) : -1.0e30f;
      const float se3 = ok_e3 ? (s_acc[5] * scale_log2e) : -1.0e30f;
      float mx_e = fmaxf(fmaxf(se0, se1), fmaxf(se2, se3));
      mx_e = fmaxf(mx_e, __shfl_xor_sync(0xffffffffu, mx_e, 2));
      mx_e = fmaxf(mx_e, __shfl_xor_sync(0xffffffffu, mx_e, 4));
      const float m_e_old = m_e;
      mx_e = fmaxf(m_e_old, mx_e);
      const float pe0 = ok_e0 ? exp2f(se0 - mx_e) : 0.0f;
      const float pe1 = ok_e1 ? exp2f(se1 - mx_e) : 0.0f;
      const float pe2 = ok_e2 ? exp2f(se2 - mx_e) : 0.0f;
      const float pe3 = ok_e3 ? exp2f(se3 - mx_e) : 0.0f;
      float sp_e = (pe0 + pe1) + (pe2 + pe3);
      sp_e += __shfl_xor_sync(0xffffffffu, sp_e, 2);
      sp_e += __shfl_xor_sync(0xffffffffu, sp_e, 4);
      const float alpha_e =
          (m_e_old <= -1.0e29f) ? 0.0f : exp2f(m_e_old - mx_e);
      l_e = l_e * alpha_e + sp_e;
      m_e = mx_e;

      const float so0 = ok_o0 ? (s_acc[2] * scale_log2e) : -1.0e30f;
      const float so1 = ok_o1 ? (s_acc[3] * scale_log2e) : -1.0e30f;
      const float so2 = ok_o2 ? (s_acc[6] * scale_log2e) : -1.0e30f;
      const float so3 = ok_o3 ? (s_acc[7] * scale_log2e) : -1.0e30f;
      float mx_o = fmaxf(fmaxf(so0, so1), fmaxf(so2, so3));
      mx_o = fmaxf(mx_o, __shfl_xor_sync(0xffffffffu, mx_o, 2));
      mx_o = fmaxf(mx_o, __shfl_xor_sync(0xffffffffu, mx_o, 4));
      const float m_o_old = m_o;
      mx_o = fmaxf(m_o_old, mx_o);
      const float po0 = ok_o0 ? exp2f(so0 - mx_o) : 0.0f;
      const float po1 = ok_o1 ? exp2f(so1 - mx_o) : 0.0f;
      const float po2 = ok_o2 ? exp2f(so2 - mx_o) : 0.0f;
      const float po3 = ok_o3 ? exp2f(so3 - mx_o) : 0.0f;
      float sp_o = (po0 + po1) + (po2 + po3);
      sp_o += __shfl_xor_sync(0xffffffffu, sp_o, 2);
      sp_o += __shfl_xor_sync(0xffffffffu, sp_o, 4);
      const float alpha_o =
          (m_o_old <= -1.0e29f) ? 0.0f : exp2f(m_o_old - mx_o);
      l_o = l_o * alpha_o + sp_o;
      m_o = mx_o;

      if (quad < 2) {
        *reinterpret_cast<half2*>(&ps[warp][r_even][col0]) =
            __floats2half2_rn(pe0, pe1);
        *reinterpret_cast<half2*>(&ps[warp][r_even][col2]) =
            __floats2half2_rn(pe2, pe3);
        *reinterpret_cast<half2*>(&ps[warp][r_odd][col0]) =
            __floats2half2_rn(po0, po1);
        *reinterpret_cast<half2*>(&ps[warp][r_odd][col2]) =
            __floats2half2_rn(po2, po3);
      }
      __syncwarp();

      if (!first_tile) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          o_acc[t][0] *= alpha_e;
          o_acc[t][1] *= alpha_e;
          o_acc[t][4] *= alpha_e;
          o_acc[t][5] *= alpha_e;
          o_acc[t][2] *= alpha_o;
          o_acc[t][3] *= alpha_o;
          o_acc[t][6] *= alpha_o;
          o_acc[t][7] *= alpha_o;
        }
      }
      first_tile = false;

      const half* vp =
          (fast_p16plus && page_fast >= 0)
              ? (vc_h + static_cast<long long>(page_fast) * a.sv_block +
                 (off_fast + v_k_sub) * a.sv_tok + v_col_sub)
              : nullptr;
#pragma unroll
      for (int ks_sub = 0; ks_sub < KT; ks_sub += 4) {
        const uint2 pa =
            *reinterpret_cast<const uint2*>(&ps[warp][in_quad][ks_sub]);
        uint2 v0 = make_uint2(0, 0), v1 = make_uint2(0, 0),
              v2 = make_uint2(0, 0), v3 = make_uint2(0, 0);
        if (fast_p16plus) {
          if (vp != nullptr && (kb + ks_sub + v_k_sub < k_tile_end)) {
            const half* vr = vp + ks_sub * a.sv_tok;
            v0 = __ldg(reinterpret_cast<const uint2*>(vr + 0));
            v1 = __ldg(reinterpret_cast<const uint2*>(vr + 32));
            v2 = __ldg(reinterpret_cast<const uint2*>(vr + 64));
            v3 = __ldg(reinterpret_cast<const uint2*>(vr + 96));
          }
        } else {
          const int key = kb + ks_sub + v_k_sub;
          if (key < k_tile_end) {
            const int blk = (a.page_shift >= 0) ? (key >> a.page_shift)
                                                : (key / a.page_size);
            const int off = (a.page_shift >= 0) ? (key & a.page_mask)
                                                : (key - blk * a.page_size);
            if (blk >= 0 && blk < a.bt_cols) {
              const int p = __ldg(bt + blk);
              if (p >= 0 && p < a.num_pages) {
                const half* vr = vc_h + static_cast<long long>(p) * a.sv_block +
                                 off * a.sv_tok + v_col_sub;
                v0 = __ldg(reinterpret_cast<const uint2*>(vr + 0));
                v1 = __ldg(reinterpret_cast<const uint2*>(vr + 32));
                v2 = __ldg(reinterpret_cast<const uint2*>(vr + 64));
                v3 = __ldg(reinterpret_cast<const uint2*>(vr + 96));
              }
            }
          }
        }
        dflash_mma_m8n8k4_rr(o_acc[0], pa.x, pa.y, v0.x, v0.y);
        dflash_mma_m8n8k4_rr(o_acc[1], pa.x, pa.y, v1.x, v1.y);
        dflash_mma_m8n8k4_rr(o_acc[2], pa.x, pa.y, v2.x, v2.y);
        dflash_mma_m8n8k4_rr(o_acc[3], pa.x, pa.y, v3.x, v3.y);
      }
    }
  }

  // Same warp owns smem.ks[warp] and smem.s_of[warp], so __syncwarp() suffices.
  __syncwarp();
  if (quad == 0 && (lane & 2) == 0) {
    s_ml[warp][r_even] = make_float2(m_e, l_e);
    s_ml[warp][r_odd] = make_float2(m_o, l_o);
  }
  {
    const int c_col = quad * 8 + (lane & 2);
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int cc = t * 32 + c_col;
      *reinterpret_cast<float2*>(&smem.s_of[warp][r_even][cc + 0]) =
          make_float2(o_acc[t][0], o_acc[t][1]);
      *reinterpret_cast<float2*>(&smem.s_of[warp][r_even][cc + 4]) =
          make_float2(o_acc[t][4], o_acc[t][5]);
      *reinterpret_cast<float2*>(&smem.s_of[warp][r_odd][cc + 0]) =
          make_float2(o_acc[t][2], o_acc[t][3]);
      *reinterpret_cast<float2*>(&smem.s_of[warp][r_odd][cc + 4]) =
          make_float2(o_acc[t][6], o_acc[t][7]);
    }
  }
  __syncthreads();

  const int row = warp;
  const int active_warps = min(Warps, cta_nt);
  const float2 wml =
      (lane < active_warps) ? s_ml[lane][row] : make_float2(-1.0e30f, 0.0f);
  float M_cta = (wml.y > 0.0f) ? wml.x : -1.0e30f;
#pragma unroll
  for (int mo = 4; mo > 0; mo >>= 1) {
    M_cta = fmaxf(M_cta, __shfl_xor_sync(0xffffffffu, M_cta, mo));
  }
  const float w_raw = (wml.y > 0.0f) ? exp2f(wml.x - M_cta) : 0.0f;
  float L_cta = w_raw * wml.y;
#pragma unroll
  for (int mo = 4; mo > 0; mo >>= 1) {
    L_cta += __shfl_xor_sync(0xffffffffu, L_cta, mo);
  }
  M_cta = __shfl_sync(0xffffffffu, M_cta, 0);
  L_cta = __shfl_sync(0xffffffffu, L_cta, 0);
  const float inv_L_cta =
      (L_cta > 0.0f) ? (1.0f / fmaxf(L_cta, 1.0e-24f)) : 0.0f;
  const float w_sc_lane = w_raw * inv_L_cta;

  const int c4 = lane << 2;
  float4 cta_v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (active_warps == Warps) {
#pragma unroll
    for (int w = 0; w < Warps; ++w) {
      const float sc = __shfl_sync(0xffffffffu, w_sc_lane, w);
      const float4 v = *reinterpret_cast<const float4*>(&smem.s_of[w][row][c4]);
      cta_v.x = fmaf(sc, v.x, cta_v.x);
      cta_v.y = fmaf(sc, v.y, cta_v.y);
      cta_v.z = fmaf(sc, v.z, cta_v.z);
      cta_v.w = fmaf(sc, v.w, cta_v.w);
    }
  } else {
    for (int w = 0; w < active_warps; ++w) {
      const float sc = __shfl_sync(0xffffffffu, w_sc_lane, w);
      const float4 v = *reinterpret_cast<const float4*>(&smem.s_of[w][row][c4]);
      cta_v.x = fmaf(sc, v.x, cta_v.x);
      cta_v.y = fmaf(sc, v.y, cta_v.y);
      cta_v.z = fmaf(sc, v.z, cta_v.z);
      cta_v.w = fmaf(sc, v.w, cta_v.w);
    }
  }

  uint2 my_u2;
  {
    half2* mh = reinterpret_cast<half2*>(&my_u2);
    mh[0] = __floats2half2_rn(cta_v.x, cta_v.y);
    mh[1] = __floats2half2_rn(cta_v.z, cta_v.w);
  }
  if (active_splits == 1) {
    *reinterpret_cast<uint2*>(a.out + (req * 8 + row) * a.so_tok +
                              qh * a.so_head + c4) = my_u2;
    return;
  }

  half* wo_h =
      reinterpret_cast<half*>(a.ws_o) +
      ((static_cast<long long>(group_idx) * 8 + row) * a.S + split) * D;
  dflash_stcg_u2(reinterpret_cast<uint2*>(wo_h + c4), my_u2);
  if (lane == 0) {
    dflash_stcg_f2(
        a.ws_ml + (static_cast<long long>(group_idx) * 8 + row) * a.S + split,
        make_float2(M_cta, L_cta));
  }
  __syncthreads();

  if (tid == 0) {
    __threadfence();
    const unsigned prev =
        dflash_atomic_add_acq_rel_gpu(&g_dflash2_paged_gqa_done[group_idx], 1u);
    s_is_last = (prev == static_cast<unsigned>(active_splits - 1));
    if (s_is_last) {
      asm volatile("st.global.cg.u32 [%0], 0;"
                   :
                   : "l"(&g_dflash2_paged_gqa_done[group_idx])
                   : "memory");
    }
  }
  __syncthreads();
  if (!s_is_last) return;

  dflash_merge_splits_row(a, req, qh, group_idx, row, active_splits, lane);
}

// 2-CTA/SM (128 regs, 0 spills, 22.1 KiB SMEM) Warp-Split KT=16 kernel for
// multi-batch (B > 1, Hq > 4) and unwindowed long-context (total_groups * S >
// 80).
__global__ void __launch_bounds__(256, 2)
    dflash2_paged_gqa_m8_kt16_w8_2cta_kernel(DFlashPagedGqaM8Args a) {
  constexpr int D = kDFlashPagedGqaDim;
  constexpr int KT = kDFlashPagedGqaTileK;
  constexpr int SLD = kDFlashPagedGqaSmemLd;
  constexpr int Warps = 8;

  const int qh = blockIdx.x;
  const int split = blockIdx.y;
  const int req = blockIdx.z;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int actual_N = __ldg(a.seq_lens + req);
  if ((a.min_seq_excl > 0 && actual_N <= a.min_seq_excl) ||
      (a.max_seq_incl > 0 && actual_N > a.max_seq_incl))
    return;
  const int causal_q_offset = max(actual_N - 8, 0);
  const int win_lo =
      (a.window_left >= 0) ? max(0, causal_q_offset - a.window_left) : 0;
  int hi7 = actual_N - 1;
  if (a.is_causal) hi7 = min(hi7, causal_q_offset + 7);
  if (a.window_right >= 0) hi7 = min(hi7, causal_q_offset + 7 + a.window_right);
  const int win_hi_excl = (actual_N > 0) ? (hi7 + 1) : 0;

  if (win_hi_excl <= win_lo) {
    if (split == 0 && tid < 128) {
      const int r = tid >> 4;
      const int c8 = (tid & 15) << 3;
      *reinterpret_cast<uint4*>(a.out + (req * 8 + r) * a.so_tok +
                                qh * a.so_head + c8) = make_uint4(0, 0, 0, 0);
    }
    return;
  }

  const bool fast_p16plus = (a.page_shift >= 4);
  const int k_start = fast_p16plus ? (win_lo & ~15) : win_lo;
  const int n_tiles = ((win_hi_excl - k_start) + KT - 1) >> 4;
  const int active_splits = min(a.S, (n_tiles + Warps - 1) / Warps);
  if (split >= active_splits) return;

  const int cta_t0 = (split * n_tiles) / active_splits;
  const int cta_t1 = ((split + 1) * n_tiles) / active_splits;
  const int cta_nt = cta_t1 - cta_t0;

  __shared__ __align__(16) half qs[8][SLD];
  __shared__ __align__(16) half ps[Warps][8][KT];
  __shared__ __align__(16) float2 s_ml[Warps][8];
  __shared__ __align__(16) half s_oh[Warps][8][SLD];
  __shared__ bool s_is_last;

  if (tid < 128) {
    const int qr = tid >> 4;
    const int qc = (tid & 15) << 3;
    *reinterpret_cast<uint4*>(&qs[qr][qc]) =
        __ldg(reinterpret_cast<const uint4*>(a.q + (req * 8 + qr) * a.sq_tok +
                                             qh * a.sq_head + qc));
  }
  __syncthreads();

  const int kvh = qh / a.G;
  const int group_idx = req * a.Hq + qh;
  const int* bt = a.block_table + req * a.bt_stride;
  const half* kc_h = a.kc + static_cast<long long>(kvh) * a.sk_head;
  const half* vc_h = a.vc + static_cast<long long>(kvh) * a.sv_head;

  const int quad = (lane >> 2) & 3;
  const int in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int r_even = ((lane & 16) >> 2) + (lane & 1);
  const int r_odd = r_even + 2;
  const int d_half = (quad >> 1) * 64;
  const int k_sub = (quad & 1) * 8 + in_quad;
  const int v_k_sub = lane & 3;
  const int v_col_sub = quad * 8 + ((lane & 16) >> 2);
  const float scale_log2e = a.scale * 1.4426950408889634074f;

  auto get_bounds = [&](int r, int& lo, int& hi) {
    const int qpos = causal_q_offset + r;
    lo = (a.window_left >= 0) ? max(0, qpos - a.window_left) : 0;
    hi = actual_N - 1;
    if (a.is_causal) hi = min(hi, qpos);
    if (a.window_right >= 0) hi = min(hi, qpos + a.window_right);
  };
  int lo_e, hi_e, lo_o, hi_o;
  get_bounds(r_even, lo_e, hi_e);
  get_bounds(r_odd, lo_o, hi_o);

  const int c_base = (quad & 1) * 8 + (lane & 2);
  const int col0 = c_base + 0;
  const int col1 = c_base + 1;
  const int col2 = c_base + 4;
  const int col3 = c_base + 5;

  float m_e = -1.0e30f, l_e = 0.0f;
  float m_o = -1.0e30f, l_o = 0.0f;
  float o_acc[4][8] = {};
  bool first_tile = true;

  for (int wt = warp; wt < cta_nt; wt += Warps) {
    const int kb = k_start + ((cta_t0 + wt) << 4);
    const int k_tile_end = min(win_hi_excl, kb + KT);
    int page_fast = -1, off_fast = 0;
    if (fast_p16plus) {
      const int blk = kb >> a.page_shift;
      if (blk >= 0 && blk < a.bt_cols) {
        const int p = __ldg(bt + blk);
        if (p >= 0 && p < a.num_pages) {
          page_fast = p;
          off_fast = kb & a.page_mask;
        }
      }
    }
    const half* k_row_ptr = nullptr;
    if (kb + k_sub < k_tile_end) {
      if (fast_p16plus) {
        if (page_fast >= 0) {
          k_row_ptr = kc_h + static_cast<long long>(page_fast) * a.sk_block +
                      (off_fast + k_sub) * a.sk_tok + d_half;
        }
      } else {
        const int key = kb + k_sub;
        const int blk =
            (a.page_shift >= 0) ? (key >> a.page_shift) : (key / a.page_size);
        const int off = (a.page_shift >= 0) ? (key & a.page_mask)
                                            : (key - blk * a.page_size);
        if (blk >= 0 && blk < a.bt_cols) {
          const int p = __ldg(bt + blk);
          if (p >= 0 && p < a.num_pages) {
            k_row_ptr = kc_h + static_cast<long long>(p) * a.sk_block +
                        off * a.sk_tok + d_half;
          }
        }
      }
    }
    float s_acc[8] = {};
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      uint4 k0 = make_uint4(0, 0, 0, 0), k1 = make_uint4(0, 0, 0, 0);
      if (k_row_ptr != nullptr) {
        k0 = __ldg(reinterpret_cast<const uint4*>(k_row_ptr + g * 16));
        k1 = __ldg(reinterpret_cast<const uint4*>(k_row_ptr + g * 16 + 8));
      }
      const uint4 q0 =
          *reinterpret_cast<const uint4*>(&qs[in_quad][d_half + g * 16]);
      const uint4 q1 =
          *reinterpret_cast<const uint4*>(&qs[in_quad][d_half + g * 16 + 8]);
      dflash_mma_m8n8k4_rc(s_acc, q0.x, q0.y, k0.x, k0.y);
      dflash_mma_m8n8k4_rc(s_acc, q0.z, q0.w, k0.z, k0.w);
      dflash_mma_m8n8k4_rc(s_acc, q1.x, q1.y, k1.x, k1.y);
      dflash_mma_m8n8k4_rc(s_acc, q1.z, q1.w, k1.z, k1.w);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      s_acc[i] += __shfl_xor_sync(0xffffffffu, s_acc[i], 8);
    }

    const bool full_ok_e = (kb >= lo_e && kb + KT - 1 <= hi_e);
    const bool full_ok_o = (kb >= lo_o && kb + KT - 1 <= hi_o);
    const bool ok_e0 = full_ok_e || (kb + col0 >= lo_e && kb + col0 <= hi_e);
    const bool ok_e1 = full_ok_e || (kb + col1 >= lo_e && kb + col1 <= hi_e);
    const bool ok_e2 = full_ok_e || (kb + col2 >= lo_e && kb + col2 <= hi_e);
    const bool ok_e3 = full_ok_e || (kb + col3 >= lo_e && kb + col3 <= hi_e);
    const bool ok_o0 = full_ok_o || (kb + col0 >= lo_o && kb + col0 <= hi_o);
    const bool ok_o1 = full_ok_o || (kb + col1 >= lo_o && kb + col1 <= hi_o);
    const bool ok_o2 = full_ok_o || (kb + col2 >= lo_o && kb + col2 <= hi_o);
    const bool ok_o3 = full_ok_o || (kb + col3 >= lo_o && kb + col3 <= hi_o);

    const float se0 = ok_e0 ? (s_acc[0] * scale_log2e) : -1.0e30f;
    const float se1 = ok_e1 ? (s_acc[1] * scale_log2e) : -1.0e30f;
    const float se2 = ok_e2 ? (s_acc[4] * scale_log2e) : -1.0e30f;
    const float se3 = ok_e3 ? (s_acc[5] * scale_log2e) : -1.0e30f;
    float mx_e = fmaxf(fmaxf(se0, se1), fmaxf(se2, se3));
    mx_e = fmaxf(mx_e, __shfl_xor_sync(0xffffffffu, mx_e, 2));
    mx_e = fmaxf(mx_e, __shfl_xor_sync(0xffffffffu, mx_e, 4));
    const float m_e_old = m_e;
    mx_e = fmaxf(m_e_old, mx_e);
    const float pe0 = ok_e0 ? exp2f(se0 - mx_e) : 0.0f;
    const float pe1 = ok_e1 ? exp2f(se1 - mx_e) : 0.0f;
    const float pe2 = ok_e2 ? exp2f(se2 - mx_e) : 0.0f;
    const float pe3 = ok_e3 ? exp2f(se3 - mx_e) : 0.0f;
    float sp_e = (pe0 + pe1) + (pe2 + pe3);
    sp_e += __shfl_xor_sync(0xffffffffu, sp_e, 2);
    sp_e += __shfl_xor_sync(0xffffffffu, sp_e, 4);
    const float alpha_e = (m_e_old <= -1.0e29f) ? 0.0f : exp2f(m_e_old - mx_e);
    l_e = l_e * alpha_e + sp_e;
    m_e = mx_e;

    const float so0 = ok_o0 ? (s_acc[2] * scale_log2e) : -1.0e30f;
    const float so1 = ok_o1 ? (s_acc[3] * scale_log2e) : -1.0e30f;
    const float so2 = ok_o2 ? (s_acc[6] * scale_log2e) : -1.0e30f;
    const float so3 = ok_o3 ? (s_acc[7] * scale_log2e) : -1.0e30f;
    float mx_o = fmaxf(fmaxf(so0, so1), fmaxf(so2, so3));
    mx_o = fmaxf(mx_o, __shfl_xor_sync(0xffffffffu, mx_o, 2));
    mx_o = fmaxf(mx_o, __shfl_xor_sync(0xffffffffu, mx_o, 4));
    const float m_o_old = m_o;
    mx_o = fmaxf(m_o_old, mx_o);
    const float po0 = ok_o0 ? exp2f(so0 - mx_o) : 0.0f;
    const float po1 = ok_o1 ? exp2f(so1 - mx_o) : 0.0f;
    const float po2 = ok_o2 ? exp2f(so2 - mx_o) : 0.0f;
    const float po3 = ok_o3 ? exp2f(so3 - mx_o) : 0.0f;
    float sp_o = (po0 + po1) + (po2 + po3);
    sp_o += __shfl_xor_sync(0xffffffffu, sp_o, 2);
    sp_o += __shfl_xor_sync(0xffffffffu, sp_o, 4);
    const float alpha_o = (m_o_old <= -1.0e29f) ? 0.0f : exp2f(m_o_old - mx_o);
    l_o = l_o * alpha_o + sp_o;
    m_o = mx_o;

    if (quad < 2) {
      *reinterpret_cast<half2*>(&ps[warp][r_even][col0]) =
          __floats2half2_rn(pe0, pe1);
      *reinterpret_cast<half2*>(&ps[warp][r_even][col2]) =
          __floats2half2_rn(pe2, pe3);
      *reinterpret_cast<half2*>(&ps[warp][r_odd][col0]) =
          __floats2half2_rn(po0, po1);
      *reinterpret_cast<half2*>(&ps[warp][r_odd][col2]) =
          __floats2half2_rn(po2, po3);
    }
    __syncwarp();

    if (!first_tile) {
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        o_acc[t][0] *= alpha_e;
        o_acc[t][1] *= alpha_e;
        o_acc[t][4] *= alpha_e;
        o_acc[t][5] *= alpha_e;
        o_acc[t][2] *= alpha_o;
        o_acc[t][3] *= alpha_o;
        o_acc[t][6] *= alpha_o;
        o_acc[t][7] *= alpha_o;
      }
    }
    first_tile = false;

    const half* vp =
        (fast_p16plus && page_fast >= 0)
            ? (vc_h + static_cast<long long>(page_fast) * a.sv_block +
               (off_fast + v_k_sub) * a.sv_tok + v_col_sub)
            : nullptr;
#pragma unroll
    for (int ks_sub = 0; ks_sub < KT; ks_sub += 4) {
      const uint2 pa =
          *reinterpret_cast<const uint2*>(&ps[warp][in_quad][ks_sub]);
      uint2 v0 = make_uint2(0, 0), v1 = make_uint2(0, 0), v2 = make_uint2(0, 0),
            v3 = make_uint2(0, 0);
      if (fast_p16plus) {
        if (vp != nullptr && (kb + ks_sub + v_k_sub < k_tile_end)) {
          const half* vr = vp + ks_sub * a.sv_tok;
          v0 = __ldg(reinterpret_cast<const uint2*>(vr + 0));
          v1 = __ldg(reinterpret_cast<const uint2*>(vr + 32));
          v2 = __ldg(reinterpret_cast<const uint2*>(vr + 64));
          v3 = __ldg(reinterpret_cast<const uint2*>(vr + 96));
        }
      } else {
        const int key = kb + ks_sub + v_k_sub;
        if (key < k_tile_end) {
          const int blk =
              (a.page_shift >= 0) ? (key >> a.page_shift) : (key / a.page_size);
          const int off = (a.page_shift >= 0) ? (key & a.page_mask)
                                              : (key - blk * a.page_size);
          if (blk >= 0 && blk < a.bt_cols) {
            const int p = __ldg(bt + blk);
            if (p >= 0 && p < a.num_pages) {
              const half* vr = vc_h + static_cast<long long>(p) * a.sv_block +
                               off * a.sv_tok + v_col_sub;
              v0 = __ldg(reinterpret_cast<const uint2*>(vr + 0));
              v1 = __ldg(reinterpret_cast<const uint2*>(vr + 32));
              v2 = __ldg(reinterpret_cast<const uint2*>(vr + 64));
              v3 = __ldg(reinterpret_cast<const uint2*>(vr + 96));
            }
          }
        }
      }
      dflash_mma_m8n8k4_rr(o_acc[0], pa.x, pa.y, v0.x, v0.y);
      dflash_mma_m8n8k4_rr(o_acc[1], pa.x, pa.y, v1.x, v1.y);
      dflash_mma_m8n8k4_rr(o_acc[2], pa.x, pa.y, v2.x, v2.y);
      dflash_mma_m8n8k4_rr(o_acc[3], pa.x, pa.y, v3.x, v3.y);
    }
  }

  if (quad == 0 && (lane & 2) == 0) {
    s_ml[warp][r_even] = make_float2(m_e, l_e);
    s_ml[warp][r_odd] = make_float2(m_o, l_o);
  }
  {
    const float inv_e = (l_e > 0.0f) ? (1.0f / fmaxf(l_e, 1.0e-24f)) : 0.0f;
    const float inv_o = (l_o > 0.0f) ? (1.0f / fmaxf(l_o, 1.0e-24f)) : 0.0f;
    const int c_col = quad * 8 + (lane & 2);
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int cc = t * 32 + c_col;
      *reinterpret_cast<half2*>(&s_oh[warp][r_even][cc + 0]) =
          __floats2half2_rn(o_acc[t][0] * inv_e, o_acc[t][1] * inv_e);
      *reinterpret_cast<half2*>(&s_oh[warp][r_even][cc + 4]) =
          __floats2half2_rn(o_acc[t][4] * inv_e, o_acc[t][5] * inv_e);
      *reinterpret_cast<half2*>(&s_oh[warp][r_odd][cc + 0]) =
          __floats2half2_rn(o_acc[t][2] * inv_o, o_acc[t][3] * inv_o);
      *reinterpret_cast<half2*>(&s_oh[warp][r_odd][cc + 4]) =
          __floats2half2_rn(o_acc[t][6] * inv_o, o_acc[t][7] * inv_o);
    }
  }
  __syncthreads();

  const int row = warp;
  const int active_warps = min(Warps, cta_nt);
  const float2 wml =
      (lane < active_warps) ? s_ml[lane][row] : make_float2(-1.0e30f, 0.0f);
  float M_cta = (wml.y > 0.0f) ? wml.x : -1.0e30f;
#pragma unroll
  for (int mo = 4; mo > 0; mo >>= 1) {
    M_cta = fmaxf(M_cta, __shfl_xor_sync(0xffffffffu, M_cta, mo));
  }
  const float wl = (wml.y > 0.0f) ? (exp2f(wml.x - M_cta) * wml.y) : 0.0f;
  float L_cta = wl;
#pragma unroll
  for (int mo = 4; mo > 0; mo >>= 1) {
    L_cta += __shfl_xor_sync(0xffffffffu, L_cta, mo);
  }
  M_cta = __shfl_sync(0xffffffffu, M_cta, 0);
  L_cta = __shfl_sync(0xffffffffu, L_cta, 0);
  const float w_sc_lane =
      wl * ((L_cta > 0.0f) ? (1.0f / fmaxf(L_cta, 1.0e-24f)) : 0.0f);

  const int c4 = lane << 2;
  float4 cta_v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (active_warps == Warps) {
#pragma unroll
    for (int w = 0; w < Warps; ++w) {
      const float sc = __shfl_sync(0xffffffffu, w_sc_lane, w);
      const uint2 u2 = *reinterpret_cast<const uint2*>(&s_oh[w][row][c4]);
      const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u2.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u2.y));
      cta_v.x = fmaf(sc, f0.x, cta_v.x);
      cta_v.y = fmaf(sc, f0.y, cta_v.y);
      cta_v.z = fmaf(sc, f1.x, cta_v.z);
      cta_v.w = fmaf(sc, f1.y, cta_v.w);
    }
  } else {
    for (int w = 0; w < active_warps; ++w) {
      const float sc = __shfl_sync(0xffffffffu, w_sc_lane, w);
      const uint2 u2 = *reinterpret_cast<const uint2*>(&s_oh[w][row][c4]);
      const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u2.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u2.y));
      cta_v.x = fmaf(sc, f0.x, cta_v.x);
      cta_v.y = fmaf(sc, f0.y, cta_v.y);
      cta_v.z = fmaf(sc, f1.x, cta_v.z);
      cta_v.w = fmaf(sc, f1.y, cta_v.w);
    }
  }

  uint2 my_u2;
  {
    half2* mh = reinterpret_cast<half2*>(&my_u2);
    mh[0] = __floats2half2_rn(cta_v.x, cta_v.y);
    mh[1] = __floats2half2_rn(cta_v.z, cta_v.w);
  }
  if (active_splits == 1) {
    *reinterpret_cast<uint2*>(a.out + (req * 8 + row) * a.so_tok +
                              qh * a.so_head + c4) = my_u2;
    return;
  }

  half* wo_h =
      reinterpret_cast<half*>(a.ws_o) +
      ((static_cast<long long>(group_idx) * 8 + row) * a.S + split) * D;
  dflash_stcg_u2(reinterpret_cast<uint2*>(wo_h + c4), my_u2);
  if (lane == 0) {
    dflash_stcg_f2(
        a.ws_ml + (static_cast<long long>(group_idx) * 8 + row) * a.S + split,
        make_float2(M_cta, L_cta));
  }
  __syncthreads();

  if (tid == 0) {
    __threadfence();
    const unsigned prev =
        dflash_atomic_add_acq_rel_gpu(&g_dflash2_paged_gqa_done[group_idx], 1u);
    s_is_last = (prev == static_cast<unsigned>(active_splits - 1));
    if (s_is_last) {
      asm volatile("st.global.cg.u32 [%0], 0;"
                   :
                   : "l"(&g_dflash2_paged_gqa_done[group_idx])
                   : "memory");
    }
  }
  __syncthreads();
  if (!s_is_last) return;

  dflash_merge_splits_row(a, req, qh, group_idx, row, active_splits, lane);
}

// G=4 Head-Grouped (M=32 = 4 Q-heads x 8 tokens per CTA, 2 CTAs/SM = 160 CTAs)
// Warp-Pair KT=16 Volta HMMA kernel:
// - Grid = dim3(Hq / 4, S, B). All 4 Q-heads sharing a KV head reside in the
//   SAME CTA; each 64-thread warp-pair loads K[16,128] and V[16,128] STRICTLY
//   1.00x from HBM2 (256B coalesced) and multiplies against all 32 queries!
// - Eliminates the 1.35x-4.0x L2 KV eviction HBM2 amplification at 16K-256K+
//   AND removes wave quantization across B=1..8.
__global__ void __launch_bounds__(256, 2)
    dflash2_paged_gqa_m8_g4_kt16_w8_kernel(DFlashPagedGqaM8Args a) {
  constexpr int D = kDFlashPagedGqaDim;
  constexpr int KT = kDFlashPagedGqaTileK;
  constexpr int SLD = kDFlashPagedGqaSmemLd;
  constexpr int WarpPairs = 4;

  const int qgrp = blockIdx.x;
  const int qh_base = qgrp << 2;
  const int split = blockIdx.y;
  const int req = blockIdx.z;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int actual_N = __ldg(a.seq_lens + req);
  if ((a.min_seq_excl > 0 && actual_N <= a.min_seq_excl) ||
      (a.max_seq_incl > 0 && actual_N > a.max_seq_incl))
    return;
  const int causal_q_offset = max(actual_N - 8, 0);
  const int win_lo =
      (a.window_left >= 0) ? max(0, causal_q_offset - a.window_left) : 0;
  int hi7 = actual_N - 1;
  if (a.is_causal) hi7 = min(hi7, causal_q_offset + 7);
  if (a.window_right >= 0) hi7 = min(hi7, causal_q_offset + 7 + a.window_right);
  const int win_hi_excl = (actual_N > 0) ? (hi7 + 1) : 0;

  if (win_hi_excl <= win_lo) {
    if (split == 0) {
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int idx = tid + u * 256;
        const int qr32 = idx >> 4;
        const int qh_loc = qr32 >> 3;
        const int r = qr32 & 7;
        const int c8 = (idx & 15) << 3;
        *reinterpret_cast<uint4*>(a.out + (req * 8 + r) * a.so_tok +
                                  (qh_base + qh_loc) * a.so_head + c8) =
            make_uint4(0, 0, 0, 0);
      }
    }
    return;
  }

  const bool fast_p16plus = (a.page_shift >= 4);
  const int k_start = fast_p16plus ? (win_lo & ~15) : win_lo;
  const int n_tiles = ((win_hi_excl - k_start) + KT - 1) >> 4;
  const int active_splits = min(a.S, (n_tiles + WarpPairs - 1) >> 2);
  if (split >= active_splits) return;

  const int cta_t0 = (split * n_tiles) / active_splits;
  const int cta_t1 = ((split + 1) * n_tiles) / active_splits;
  const int cta_nt = cta_t1 - cta_t0;

  // 31.2 KiB total SMEM/CTA -> 62.5 KiB for 2 CTAs/SM (<= 64 KiB 50% carveout).
  __shared__ __align__(16) union {
    struct {
      half qs[4][8][SLD];
      half kvs[WarpPairs][KT][SLD];
      half ps[8][2][8][KT];
    } loop;
    half s_oh[WarpPairs][16][SLD];
  } smem;
  __shared__ __align__(16) float2 s_ml[WarpPairs][32];
  __shared__ bool s_is_last;

#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int idx = tid + u * 256;
    const int qr32 = idx >> 4;
    const int qh_loc = qr32 >> 3;
    const int qr = qr32 & 7;
    const int qc = (idx & 15) << 3;
    *reinterpret_cast<uint4*>(&smem.loop.qs[qh_loc][qr][qc]) = __ldg(
        reinterpret_cast<const uint4*>(a.q + (req * 8 + qr) * a.sq_tok +
                                       (qh_base + qh_loc) * a.sq_head + qc));
  }
  __syncthreads();

  const int kvh = qh_base / a.G;
  const int* bt = a.block_table + req * a.bt_stride;
  const half* kc_h = a.kc + static_cast<long long>(kvh) * a.sk_head;
  const half* vc_h = a.vc + static_cast<long long>(kvh) * a.sv_head;

  const int wp = warp >> 1;
  const int h_pair = warp & 1;
  const int qh_lo = h_pair << 1;
  const int pair_tid = tid & 63;
  const int ld_r0 = pair_tid >> 4;
  const int ld_c8 = (pair_tid & 15) << 3;

  const int quad = (lane >> 2) & 3;
  const int in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int r_even = ((lane & 16) >> 2) + (lane & 1);
  const int r_odd = r_even + 2;
  const int d_half = (quad >> 1) * 64;
  const int k_sub = (quad & 1) * 8 + in_quad;
  const int v_k_sub = lane & 3;
  const int v_col_sub = quad * 8 + ((lane & 16) >> 2);
  const float scale_log2e = a.scale * 1.4426950408889634074f;

  const int c_base = (quad & 1) * 8 + (lane & 2);
  const int col0 = c_base + 0;
  const int col1 = c_base + 1;
  const int col2 = c_base + 4;
  const int col3 = c_base + 5;

  auto load_kv_tile_to_smem = [&](const half* cache_h, long long s_blk,
                                  long long s_tok, int kb, int k_tile_end,
                                  int page_fast, int off_fast) {
    uint4 r_kv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) r_kv[i] = make_uint4(0, 0, 0, 0);
    if (fast_p16plus) {
      if (page_fast >= 0) {
        const half* base = cache_h + static_cast<long long>(page_fast) * s_blk +
                           (off_fast + ld_r0) * s_tok + ld_c8;
        if (kb + KT <= k_tile_end) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            r_kv[i] =
                __ldg(reinterpret_cast<const uint4*>(base + (i * 4) * s_tok));
          }
        } else {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            if (kb + i * 4 + ld_r0 < k_tile_end) {
              r_kv[i] =
                  __ldg(reinterpret_cast<const uint4*>(base + (i * 4) * s_tok));
            }
          }
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int key = kb + i * 4 + ld_r0;
        if (key < k_tile_end) {
          const int blk =
              (a.page_shift >= 0) ? (key >> a.page_shift) : (key / a.page_size);
          const int off = (a.page_shift >= 0) ? (key & a.page_mask)
                                              : (key - blk * a.page_size);
          if (blk >= 0 && blk < a.bt_cols) {
            const int p = __ldg(bt + blk);
            if (p >= 0 && p < a.num_pages) {
              r_kv[i] = __ldg(reinterpret_cast<const uint4*>(
                  cache_h + static_cast<long long>(p) * s_blk + off * s_tok +
                  ld_c8));
            }
          }
        }
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      *reinterpret_cast<uint4*>(&smem.loop.kvs[wp][i * 4 + ld_r0][ld_c8]) =
          r_kv[i];
    }
  };

  float m_e0 = -1.0e30f, l_e0 = 0.0f, m_o0 = -1.0e30f, l_o0 = 0.0f;
  float m_e1 = -1.0e30f, l_e1 = 0.0f, m_o1 = -1.0e30f, l_o1 = 0.0f;
  float o_acc[2][4][8] = {};
  bool first_tile = true;

  for (int wt = wp; wt < cta_nt; wt += WarpPairs) {
    const int kb = k_start + ((cta_t0 + wt) << 4);
    const int k_tile_end = min(win_hi_excl, kb + KT);
    int page_fast = -1, off_fast = 0;
    if (fast_p16plus) {
      const int blk = kb >> a.page_shift;
      if (blk >= 0 && blk < a.bt_cols) {
        const int p = __ldg(bt + blk);
        if (p >= 0 && p < a.num_pages) {
          page_fast = p;
          off_fast = kb & a.page_mask;
        }
      }
    }

    load_kv_tile_to_smem(kc_h, a.sk_block, a.sk_tok, kb, k_tile_end, page_fast,
                         off_fast);
    dflash_bar_sync_wp64(wp);

    int lo_e, hi_e, lo_o, hi_o;
    {
      const int qp_e = causal_q_offset + r_even;
      lo_e = (a.window_left >= 0) ? max(0, qp_e - a.window_left) : 0;
      hi_e = actual_N - 1;
      if (a.is_causal) hi_e = min(hi_e, qp_e);
      if (a.window_right >= 0) hi_e = min(hi_e, qp_e + a.window_right);

      const int qp_o = causal_q_offset + r_odd;
      lo_o = (a.window_left >= 0) ? max(0, qp_o - a.window_left) : 0;
      hi_o = actual_N - 1;
      if (a.is_causal) hi_o = min(hi_o, qp_o);
      if (a.window_right >= 0) hi_o = min(hi_o, qp_o + a.window_right);
    }
    const bool full_ok_e = (kb >= lo_e && kb + KT - 1 <= hi_e);
    const bool full_ok_o = (kb >= lo_o && kb + KT - 1 <= hi_o);
    const bool ok_e0 = full_ok_e || (kb + col0 >= lo_e && kb + col0 <= hi_e);
    const bool ok_e1 = full_ok_e || (kb + col1 >= lo_e && kb + col1 <= hi_e);
    const bool ok_e2 = full_ok_e || (kb + col2 >= lo_e && kb + col2 <= hi_e);
    const bool ok_e3 = full_ok_e || (kb + col3 >= lo_e && kb + col3 <= hi_e);
    const bool ok_o0 = full_ok_o || (kb + col0 >= lo_o && kb + col0 <= hi_o);
    const bool ok_o1 = full_ok_o || (kb + col1 >= lo_o && kb + col1 <= hi_o);
    const bool ok_o2 = full_ok_o || (kb + col2 >= lo_o && kb + col2 <= hi_o);
    const bool ok_o3 = full_ok_o || (kb + col3 >= lo_o && kb + col3 <= hi_o);

    auto qk_softmax_head = [&](int qh_idx, int ps_idx, float& me, float& le,
                               float& mo, float& lo, float (&oa)[4][8]) {
      float s_acc[8] = {};
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const uint4 k0 = *reinterpret_cast<const uint4*>(
            &smem.loop.kvs[wp][k_sub][d_half + g * 16]);
        const uint4 k1 = *reinterpret_cast<const uint4*>(
            &smem.loop.kvs[wp][k_sub][d_half + g * 16 + 8]);
        const uint4 q0 = *reinterpret_cast<const uint4*>(
            &smem.loop.qs[qh_idx][in_quad][d_half + g * 16]);
        const uint4 q1 = *reinterpret_cast<const uint4*>(
            &smem.loop.qs[qh_idx][in_quad][d_half + g * 16 + 8]);
        dflash_mma_m8n8k4_rc(s_acc, q0.x, q0.y, k0.x, k0.y);
        dflash_mma_m8n8k4_rc(s_acc, q0.z, q0.w, k0.z, k0.w);
        dflash_mma_m8n8k4_rc(s_acc, q1.x, q1.y, k1.x, k1.y);
        dflash_mma_m8n8k4_rc(s_acc, q1.z, q1.w, k1.z, k1.w);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        s_acc[i] += __shfl_xor_sync(0xffffffffu, s_acc[i], 8);
      }

      const float se0 = ok_e0 ? (s_acc[0] * scale_log2e) : -1.0e30f;
      const float se1 = ok_e1 ? (s_acc[1] * scale_log2e) : -1.0e30f;
      const float se2 = ok_e2 ? (s_acc[4] * scale_log2e) : -1.0e30f;
      const float se3 = ok_e3 ? (s_acc[5] * scale_log2e) : -1.0e30f;
      float mx_e = fmaxf(fmaxf(se0, se1), fmaxf(se2, se3));
      mx_e = fmaxf(mx_e, __shfl_xor_sync(0xffffffffu, mx_e, 2));
      mx_e = fmaxf(mx_e, __shfl_xor_sync(0xffffffffu, mx_e, 4));
      const float me_old = me;
      mx_e = fmaxf(me_old, mx_e);
      const float pe0 = ok_e0 ? exp2f(se0 - mx_e) : 0.0f;
      const float pe1 = ok_e1 ? exp2f(se1 - mx_e) : 0.0f;
      const float pe2 = ok_e2 ? exp2f(se2 - mx_e) : 0.0f;
      const float pe3 = ok_e3 ? exp2f(se3 - mx_e) : 0.0f;
      float sp_e = (pe0 + pe1) + (pe2 + pe3);
      sp_e += __shfl_xor_sync(0xffffffffu, sp_e, 2);
      sp_e += __shfl_xor_sync(0xffffffffu, sp_e, 4);
      const float alpha_e = (me_old <= -1.0e29f) ? 0.0f : exp2f(me_old - mx_e);
      le = le * alpha_e + sp_e;
      me = mx_e;

      const float so0 = ok_o0 ? (s_acc[2] * scale_log2e) : -1.0e30f;
      const float so1 = ok_o1 ? (s_acc[3] * scale_log2e) : -1.0e30f;
      const float so2 = ok_o2 ? (s_acc[6] * scale_log2e) : -1.0e30f;
      const float so3 = ok_o3 ? (s_acc[7] * scale_log2e) : -1.0e30f;
      float mx_o = fmaxf(fmaxf(so0, so1), fmaxf(so2, so3));
      mx_o = fmaxf(mx_o, __shfl_xor_sync(0xffffffffu, mx_o, 2));
      mx_o = fmaxf(mx_o, __shfl_xor_sync(0xffffffffu, mx_o, 4));
      const float mo_old = mo;
      mx_o = fmaxf(mo_old, mx_o);
      const float po0 = ok_o0 ? exp2f(so0 - mx_o) : 0.0f;
      const float po1 = ok_o1 ? exp2f(so1 - mx_o) : 0.0f;
      const float po2 = ok_o2 ? exp2f(so2 - mx_o) : 0.0f;
      const float po3 = ok_o3 ? exp2f(so3 - mx_o) : 0.0f;
      float sp_o = (po0 + po1) + (po2 + po3);
      sp_o += __shfl_xor_sync(0xffffffffu, sp_o, 2);
      sp_o += __shfl_xor_sync(0xffffffffu, sp_o, 4);
      const float alpha_o = (mo_old <= -1.0e29f) ? 0.0f : exp2f(mo_old - mx_o);
      lo = lo * alpha_o + sp_o;
      mo = mx_o;

      if (quad < 2) {
        *reinterpret_cast<half2*>(&smem.loop.ps[warp][ps_idx][r_even][col0]) =
            __floats2half2_rn(pe0, pe1);
        *reinterpret_cast<half2*>(&smem.loop.ps[warp][ps_idx][r_even][col2]) =
            __floats2half2_rn(pe2, pe3);
        *reinterpret_cast<half2*>(&smem.loop.ps[warp][ps_idx][r_odd][col0]) =
            __floats2half2_rn(po0, po1);
        *reinterpret_cast<half2*>(&smem.loop.ps[warp][ps_idx][r_odd][col2]) =
            __floats2half2_rn(po2, po3);
      }
      if (!first_tile) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          oa[t][0] *= alpha_e;
          oa[t][1] *= alpha_e;
          oa[t][4] *= alpha_e;
          oa[t][5] *= alpha_e;
          oa[t][2] *= alpha_o;
          oa[t][3] *= alpha_o;
          oa[t][6] *= alpha_o;
          oa[t][7] *= alpha_o;
        }
      }
    };

    qk_softmax_head(qh_lo + 0, 0, m_e0, l_e0, m_o0, l_o0, o_acc[0]);
    qk_softmax_head(qh_lo + 1, 1, m_e1, l_e1, m_o1, l_o1, o_acc[1]);
    first_tile = false;

    dflash_bar_sync_wp64(wp);
    load_kv_tile_to_smem(vc_h, a.sv_block, a.sv_tok, kb, k_tile_end, page_fast,
                         off_fast);
    dflash_bar_sync_wp64(wp);

#pragma unroll
    for (int ks_sub = 0; ks_sub < KT; ks_sub += 4) {
      const int vr = ks_sub + v_k_sub;
      const uint2 v0 = *reinterpret_cast<const uint2*>(
          &smem.loop.kvs[wp][vr][v_col_sub + 0]);
      const uint2 v1 = *reinterpret_cast<const uint2*>(
          &smem.loop.kvs[wp][vr][v_col_sub + 32]);
      const uint2 v2 = *reinterpret_cast<const uint2*>(
          &smem.loop.kvs[wp][vr][v_col_sub + 64]);
      const uint2 v3 = *reinterpret_cast<const uint2*>(
          &smem.loop.kvs[wp][vr][v_col_sub + 96]);
      const uint2 pa0 = *reinterpret_cast<const uint2*>(
          &smem.loop.ps[warp][0][in_quad][ks_sub]);
      dflash_mma_m8n8k4_rr(o_acc[0][0], pa0.x, pa0.y, v0.x, v0.y);
      dflash_mma_m8n8k4_rr(o_acc[0][1], pa0.x, pa0.y, v1.x, v1.y);
      dflash_mma_m8n8k4_rr(o_acc[0][2], pa0.x, pa0.y, v2.x, v2.y);
      dflash_mma_m8n8k4_rr(o_acc[0][3], pa0.x, pa0.y, v3.x, v3.y);
      const uint2 pa1 = *reinterpret_cast<const uint2*>(
          &smem.loop.ps[warp][1][in_quad][ks_sub]);
      dflash_mma_m8n8k4_rr(o_acc[1][0], pa1.x, pa1.y, v0.x, v0.y);
      dflash_mma_m8n8k4_rr(o_acc[1][1], pa1.x, pa1.y, v1.x, v1.y);
      dflash_mma_m8n8k4_rr(o_acc[1][2], pa1.x, pa1.y, v2.x, v2.y);
      dflash_mma_m8n8k4_rr(o_acc[1][3], pa1.x, pa1.y, v3.x, v3.y);
    }

    if (wt + WarpPairs < cta_nt) {
      dflash_bar_sync_wp64(wp);
    }
  }
  __syncthreads();

  if (quad == 0 && (lane & 2) == 0) {
    s_ml[wp][(qh_lo + 0) * 8 + r_even] = make_float2(m_e0, l_e0);
    s_ml[wp][(qh_lo + 0) * 8 + r_odd] = make_float2(m_o0, l_o0);
    s_ml[wp][(qh_lo + 1) * 8 + r_even] = make_float2(m_e1, l_e1);
    s_ml[wp][(qh_lo + 1) * 8 + r_odd] = make_float2(m_o1, l_o1);
  }

  const int active_wps = min(WarpPairs, cta_nt);
  const int row = warp;
  const int c4 = lane << 2;
  const int c_col = quad * 8 + (lane & 2);
  auto store_norm_oh = [&](int r_base, float le_h, float lo_h,
                           const float (&oa)[4][8]) {
    const float inv_e = (le_h > 0.0f) ? (1.0f / fmaxf(le_h, 1.0e-24f)) : 0.0f;
    const float inv_o = (lo_h > 0.0f) ? (1.0f / fmaxf(lo_h, 1.0e-24f)) : 0.0f;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int cc = t * 32 + c_col;
      *reinterpret_cast<half2*>(&smem.s_oh[wp][r_base + r_even][cc + 0]) =
          __floats2half2_rn(oa[t][0] * inv_e, oa[t][1] * inv_e);
      *reinterpret_cast<half2*>(&smem.s_oh[wp][r_base + r_even][cc + 4]) =
          __floats2half2_rn(oa[t][4] * inv_e, oa[t][5] * inv_e);
      *reinterpret_cast<half2*>(&smem.s_oh[wp][r_base + r_odd][cc + 0]) =
          __floats2half2_rn(oa[t][2] * inv_o, oa[t][3] * inv_o);
      *reinterpret_cast<half2*>(&smem.s_oh[wp][r_base + r_odd][cc + 4]) =
          __floats2half2_rn(oa[t][6] * inv_o, oa[t][7] * inv_o);
    }
  };

#pragma unroll
  for (int hp = 0; hp < 2; ++hp) {
    if (h_pair == hp) {
      store_norm_oh(0, l_e0, l_o0, o_acc[0]);
      store_norm_oh(8, l_e1, l_o1, o_acc[1]);
    }
    __syncthreads();

#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int qh_loc = hp * 2 + sub;
      const int qh = qh_base + qh_loc;
      const int group_idx = req * a.Hq + qh;
      const int r16 = sub * 8 + row;
      const float2 wml = (lane < active_wps) ? s_ml[lane][qh_loc * 8 + row]
                                             : make_float2(-1.0e30f, 0.0f);
      float M_cta = (wml.y > 0.0f) ? wml.x : -1.0e30f;
#pragma unroll
      for (int mo = 2; mo > 0; mo >>= 1) {
        M_cta = fmaxf(M_cta, __shfl_xor_sync(0xffffffffu, M_cta, mo));
      }
      const float wl = (wml.y > 0.0f) ? (exp2f(wml.x - M_cta) * wml.y) : 0.0f;
      float L_cta = wl;
#pragma unroll
      for (int mo = 2; mo > 0; mo >>= 1) {
        L_cta += __shfl_xor_sync(0xffffffffu, L_cta, mo);
      }
      M_cta = __shfl_sync(0xffffffffu, M_cta, 0);
      L_cta = __shfl_sync(0xffffffffu, L_cta, 0);
      const float w_sc_lane =
          wl * ((L_cta > 0.0f) ? (1.0f / fmaxf(L_cta, 1.0e-24f)) : 0.0f);

      float4 cta_v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (active_wps == WarpPairs) {
#pragma unroll
        for (int w = 0; w < WarpPairs; ++w) {
          const float sc = __shfl_sync(0xffffffffu, w_sc_lane, w);
          const uint2 u2 =
              *reinterpret_cast<const uint2*>(&smem.s_oh[w][r16][c4]);
          const float2 f0 =
              __half22float2(*reinterpret_cast<const half2*>(&u2.x));
          const float2 f1 =
              __half22float2(*reinterpret_cast<const half2*>(&u2.y));
          cta_v.x = fmaf(sc, f0.x, cta_v.x);
          cta_v.y = fmaf(sc, f0.y, cta_v.y);
          cta_v.z = fmaf(sc, f1.x, cta_v.z);
          cta_v.w = fmaf(sc, f1.y, cta_v.w);
        }
      } else {
        for (int w = 0; w < active_wps; ++w) {
          const float sc = __shfl_sync(0xffffffffu, w_sc_lane, w);
          const uint2 u2 =
              *reinterpret_cast<const uint2*>(&smem.s_oh[w][r16][c4]);
          const float2 f0 =
              __half22float2(*reinterpret_cast<const half2*>(&u2.x));
          const float2 f1 =
              __half22float2(*reinterpret_cast<const half2*>(&u2.y));
          cta_v.x = fmaf(sc, f0.x, cta_v.x);
          cta_v.y = fmaf(sc, f0.y, cta_v.y);
          cta_v.z = fmaf(sc, f1.x, cta_v.z);
          cta_v.w = fmaf(sc, f1.y, cta_v.w);
        }
      }

      uint2 my_u2;
      {
        half2* mh = reinterpret_cast<half2*>(&my_u2);
        mh[0] = __floats2half2_rn(cta_v.x, cta_v.y);
        mh[1] = __floats2half2_rn(cta_v.z, cta_v.w);
      }
      if (active_splits == 1) {
        *reinterpret_cast<uint2*>(a.out + (req * 8 + row) * a.so_tok +
                                  qh * a.so_head + c4) = my_u2;
      } else {
        half* wo_h =
            reinterpret_cast<half*>(a.ws_o) +
            ((static_cast<long long>(group_idx) * 8 + row) * a.S + split) * D;
        dflash_stcg_u2(reinterpret_cast<uint2*>(wo_h + c4), my_u2);
        if (lane == 0) {
          dflash_stcg_f2(
              a.ws_ml + (static_cast<long long>(group_idx) * 8 + row) * a.S +
                  split,
              make_float2(M_cta, L_cta));
        }
      }
    }
    if (hp == 0) __syncthreads();
  }
  if (active_splits == 1) return;

  __syncthreads();
  const int kv_group_idx = req * (a.Hq >> 2) + qgrp;
  if (tid == 0) {
    __threadfence();
    const unsigned prev = dflash_atomic_add_acq_rel_gpu(
        &g_dflash2_paged_gqa_done[kv_group_idx], 1u);
    s_is_last = (prev == static_cast<unsigned>(active_splits - 1));
    if (s_is_last) {
      asm volatile("st.global.cg.u32 [%0], 0;"
                   :
                   : "l"(&g_dflash2_paged_gqa_done[kv_group_idx])
                   : "memory");
    }
  }
  __syncthreads();
  if (!s_is_last) return;

#pragma unroll
  for (int qh_loc = 0; qh_loc < 4; ++qh_loc) {
    const int qh = qh_base + qh_loc;
    dflash_merge_splits_row(a, req, qh, req * a.Hq + qh, row, active_splits,
                            lane);
  }
}

void sm70_dflash2_paged_gqa_m8_out(torch::Tensor out, torch::Tensor q,
                                   torch::Tensor kc, torch::Tensor vc,
                                   torch::Tensor block_table,
                                   torch::Tensor seq_lens, torch::Tensor ws_o,
                                   torch::Tensor ws_ml, double scale,
                                   bool is_causal, int64_t window_left,
                                   int64_t window_right, int64_t splits) {
  TORCH_CHECK(out.is_cuda() && q.is_cuda() && kc.is_cuda() && vc.is_cuda() &&
              block_table.is_cuda() && seq_lens.is_cuda() && ws_o.is_cuda() &&
              ws_ml.is_cuda());
  TORCH_CHECK(out.scalar_type() == at::kHalf && q.scalar_type() == at::kHalf &&
              kc.scalar_type() == at::kHalf && vc.scalar_type() == at::kHalf &&
              block_table.scalar_type() == at::kInt &&
              seq_lens.scalar_type() == at::kInt &&
              ws_o.scalar_type() == at::kFloat &&
              ws_ml.scalar_type() == at::kFloat);
  TORCH_CHECK(out.device() == q.device() && kc.device() == q.device() &&
              vc.device() == q.device() && block_table.device() == q.device() &&
              seq_lens.device() == q.device() && ws_o.device() == q.device() &&
              ws_ml.device() == q.device());
  TORCH_CHECK(kc.dim() == 4 && vc.dim() == 4 && kc.sizes() == vc.sizes() &&
              kc.size(3) == kDFlashPagedGqaDim && kc.stride(3) == 1 &&
              vc.stride(3) == 1);
  TORCH_CHECK(seq_lens.dim() == 1 && seq_lens.stride(0) == 1 &&
              block_table.dim() == 2 && block_table.stride(1) == 1);
  const int B = static_cast<int>(seq_lens.size(0));
  if (B == 0) return;
  TORCH_CHECK(B >= 1 && block_table.size(0) >= B && block_table.size(1) >= 1);

  int Hq = 0;
  long long sq_tok = 0, sq_head = 0, so_tok = 0, so_head = 0;
  if (q.dim() == 2) {
    TORCH_CHECK(q.size(0) == 8 * B && q.size(1) % kDFlashPagedGqaDim == 0 &&
                q.stride(1) == 1);
    Hq = static_cast<int>(q.size(1) / kDFlashPagedGqaDim);
    sq_tok = q.stride(0);
    sq_head = kDFlashPagedGqaDim;
  } else if (q.dim() == 3) {
    TORCH_CHECK(q.size(0) == 8 * B && q.size(2) == kDFlashPagedGqaDim &&
                q.stride(2) == 1);
    Hq = static_cast<int>(q.size(1));
    sq_tok = q.stride(0);
    sq_head = q.stride(1);
  } else {
    TORCH_CHECK(false, "q must be 2D [8*B, Hq*128] or 3D [8*B, Hq, 128]");
  }

  if (out.dim() == 2) {
    TORCH_CHECK(out.size(0) == 8 * B &&
                out.size(1) == Hq * kDFlashPagedGqaDim && out.stride(1) == 1);
    so_tok = out.stride(0);
    so_head = kDFlashPagedGqaDim;
  } else if (out.dim() == 3) {
    TORCH_CHECK(out.size(0) == 8 * B && out.size(1) == Hq &&
                out.size(2) == kDFlashPagedGqaDim && out.stride(2) == 1);
    so_tok = out.stride(0);
    so_head = out.stride(1);
  } else {
    TORCH_CHECK(false, "out must be 2D [8*B, Hq*128] or 3D [8*B, Hq, 128]");
  }

  const int Hkv = static_cast<int>(kc.size(2));
  TORCH_CHECK(Hq >= 1 && Hkv >= 1 && Hq % Hkv == 0);
  const int G = Hq / Hkv;
  const int total_groups = B * Hq;
  TORCH_CHECK(total_groups <= kMaxDFlashPagedGqaGroups);

  const int page_size = static_cast<int>(kc.size(1));
  const int num_pages = static_cast<int>(kc.size(0));
  const int bt_cols = static_cast<int>(block_table.size(1));
  TORCH_CHECK(page_size > 0 && num_pages > 0);
  const int page_shift =
      ((page_size & (page_size - 1)) == 0) ? __builtin_ctz(page_size) : -1;
  const int page_mask = (page_shift >= 0) ? (page_size - 1) : 0;

  const int64_t ws_o_splits =
      ws_o.numel() /
      (static_cast<int64_t>(total_groups) * 8 * kDFlashPagedGqaDim);
  const int64_t ws_ml_splits =
      ws_ml.numel() / (static_cast<int64_t>(total_groups) * 8 * 2);
  const int ws_max_splits = static_cast<int>(
      std::min<int64_t>({ws_o_splits, ws_ml_splits, kMaxDFlashPagedGqaSplits}));

  const bool small_window = (window_left >= 0 && window_left <= 2560);
  const bool use_g4 = (G >= 4 && (G % 4) == 0) && !(B == 1 && small_window);
  const int num_qgrps = Hq / 4;
  const int total_qgrps = B * num_qgrps;

  int S = static_cast<int>(splits);
  if (S <= 0) {
    if (use_g4) {
      // Uniform wave sizing across B=1..8 (80 splits @ B=1,2; 40 @ B=4; 20 @
      // B=8 for Hkv=1 -> <=160 CTAs = 1 single wave at 2 CTAs/SM, 1.00x KV!).
      const int target_cap = small_window ? 40 : kMaxDFlashPagedGqaSplits;
      S = std::min({target_cap, ws_max_splits, std::max(4, 160 / total_qgrps)});
      int64_t max_kv_toks = static_cast<int64_t>(bt_cols) * page_size;
      if (window_left >= 0 && is_causal) {
        max_kv_toks = std::min<int64_t>(max_kv_toks, window_left + 24);
      }
      const int64_t max_tiles = (max_kv_toks + 15) / 16;
      const int max_useful =
          static_cast<int>(std::max<int64_t>(1, (max_tiles + 3) / 4));
      S = std::min(S, max_useful);
    } else if (total_groups <= 4) {
      S = std::min(small_window ? 20 : 32, ws_max_splits);
    } else if (total_groups <= 8) {
      S = std::min(17, ws_max_splits);
    } else {
      S = std::min(ws_max_splits,
                   std::max(4, std::min(20, 160 / total_groups)));
    }
    S = std::max(1, S);
  }
  TORCH_CHECK(S >= 1 && S <= kMaxDFlashPagedGqaSplits);
  TORCH_CHECK(ws_o.is_contiguous() && ws_ml.is_contiguous());
  TORCH_CHECK(ws_o.numel() >=
              static_cast<int64_t>(total_groups) * S * 8 * kDFlashPagedGqaDim);
  TORCH_CHECK(ws_ml.numel() >= static_cast<int64_t>(total_groups) * 8 * S * 2);

  TORCH_CHECK((sq_tok % 8 == 0) && (sq_head % 8 == 0) && (so_tok % 8 == 0) &&
              (so_head % 8 == 0) && (kc.stride(0) % 8 == 0) &&
              (kc.stride(1) % 8 == 0) && (kc.stride(2) % 8 == 0) &&
              (vc.stride(0) % 8 == 0) && (vc.stride(1) % 8 == 0) &&
              (vc.stride(2) % 8 == 0) &&
              (reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0) &&
              (reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0) &&
              (reinterpret_cast<uintptr_t>(kc.data_ptr()) % 16 == 0) &&
              (reinterpret_cast<uintptr_t>(vc.data_ptr()) % 16 == 0));

  const c10::cuda::CUDAGuard guard(q.device());
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 7 && props->minor == 0);

  DFlashPagedGqaM8Args a{};
  a.q = reinterpret_cast<const half*>(q.data_ptr());
  a.kc = reinterpret_cast<const half*>(kc.data_ptr());
  a.vc = reinterpret_cast<const half*>(vc.data_ptr());
  a.block_table = block_table.data_ptr<int>();
  a.seq_lens = seq_lens.data_ptr<int>();
  a.out = reinterpret_cast<half*>(out.data_ptr());
  a.ws_o = ws_o.data_ptr<float>();
  a.ws_ml = reinterpret_cast<float2*>(ws_ml.data_ptr<float>());
  a.sq_tok = sq_tok;
  a.sq_head = sq_head;
  a.so_tok = so_tok;
  a.so_head = so_head;
  a.sk_block = kc.stride(0);
  a.sk_tok = kc.stride(1);
  a.sk_head = kc.stride(2);
  a.sv_block = vc.stride(0);
  a.sv_tok = vc.stride(1);
  a.sv_head = vc.stride(2);
  a.bt_stride = static_cast<int>(block_table.stride(0));
  a.bt_cols = bt_cols;
  a.num_pages = num_pages;
  a.page_size = page_size;
  a.page_shift = page_shift;
  a.page_mask = page_mask;
  a.Hq = Hq;
  a.G = G;
  a.S = S;
  a.window_left = static_cast<int>(window_left);
  a.window_right = static_cast<int>(window_right);
  a.is_causal = is_causal;
  a.scale = static_cast<float>(scale);

  auto stream = at::cuda::getCurrentCUDAStream().stream();
  if (use_g4) {
    static uint32_t g4_smem_cfg_mask = 0u;
    const int dev = q.device().index();
    const uint32_t bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
    if ((g4_smem_cfg_mask & bit) == 0u) {
      cudaFuncSetAttribute(dflash2_paged_gqa_m8_g4_kt16_w8_kernel,
                           cudaFuncAttributePreferredSharedMemoryCarveout, 50);
      g4_smem_cfg_mask |= bit;
    }
    const int64_t cap_toks = static_cast<int64_t>(bt_cols) * page_size;
    if (B == 1 && splits <= 0 && !small_window && cap_toks > 16384) {
      // Preserve exact 4-CTA/head parallelism for C=1 <=16K (zero 5ms baseline
      // regression) while switching seamlessly inside CUDA Graphs to G=4 1.0x
      // KV streaming above 16K to eliminate 6 MiB L2 eviction skew!
      DFlashPagedGqaM8Args a_short = a;
      a_short.S = std::max(1, std::min(32, ws_max_splits));
      a_short.max_seq_incl = 16384;
      dflash2_paged_gqa_m8_kt16_w8_2cta_kernel<<<dim3(Hq, a_short.S, 1), 256, 0,
                                                 stream>>>(a_short);
      DFlashPagedGqaM8Args a_long = a;
      a_long.min_seq_excl = 16384;
      dflash2_paged_gqa_m8_g4_kt16_w8_kernel<<<dim3(num_qgrps, S, 1), 256, 0,
                                               stream>>>(a_long);
    } else if (B == 1 && splits <= 0 && !small_window && cap_toks <= 16384) {
      DFlashPagedGqaM8Args a_short = a;
      a_short.S = std::max(1, std::min(32, ws_max_splits));
      dflash2_paged_gqa_m8_kt16_w8_2cta_kernel<<<dim3(Hq, a_short.S, 1), 256, 0,
                                                 stream>>>(a_short);
    } else {
      dflash2_paged_gqa_m8_g4_kt16_w8_kernel<<<dim3(num_qgrps, S, B), 256, 0,
                                               stream>>>(a);
    }
  } else if (total_groups <= 4 && total_groups * S <= 80) {
    dflash2_paged_gqa_m8_kt16_w8_fullreg_kernel<<<dim3(Hq, S, B), 256, 0,
                                                  stream>>>(a);
  } else {
    dflash2_paged_gqa_m8_kt16_w8_2cta_kernel<<<dim3(Hq, S, B), 256, 0,
                                               stream>>>(a);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace dflash_ew

TORCH_LIBRARY_FRAGMENT(_C, m) {
  m.def(
      "sm70_dflash_rmsnorm_out(Tensor(a!) output, Tensor(b!) residual_output, "
      "Tensor x, Tensor residual, Tensor weight, float eps, "
      "float residual_scale, bool has_residual) -> ()");
  m.def(
      "sm70_dflash_silu_and_mul_out(Tensor(a!) output, Tensor(b!) "
      "output_scales, Tensor gate_up, float gate_up_scale) -> ()");
  m.def(
      "sm70_dflash_layered_rmsnorm_out(Tensor(a!) output, Tensor input, "
      "Tensor weight, float eps) -> ()");
  m.def(
      "sm70_dflash_grouped_conv_out(Tensor(a!) out, Tensor hidden_states, "
      "Tensor delta, Tensor base, int block_size, int num_groups, "
      "int group_size, int taps, float output_scale, Tensor? in_row_scales, "
      "float in_residual_scale) -> ()");
  m.def(
      "sm70_dflash_conv_rmsnorm_out(Tensor(a!) out_norm, Tensor(b!) out_res, "
      "Tensor hidden_states, Tensor delta, Tensor base, Tensor residual, "
      "Tensor norm_weight, int block_size, int num_groups, int group_size, "
      "int taps, float residual_scale, float eps, Tensor? in_row_scales, "
      "float in_residual_scale) -> ()");
  m.def(
      "sm70_bounded_upper_topk_out(Tensor x, Tensor coarse, "
      "Tensor coefficients, Tensor(a!) norms_out, Tensor(b!) ids_out, "
      "Tensor(c!)? upper_out, int valid_vocab, int keep) -> ()");
  m.def(
      "sm70_certify_local_topk_out(Tensor ids, Tensor scores, Tensor coarse, "
      "Tensor coefficients, Tensor norms, Tensor(a!) cert_vals, "
      "Tensor(b!) cert_ids, Tensor(c!) flags, int k_req, int start, "
      "bool tight_fp32) -> ()");
  m.def(
      "sm70_masked_topk_out(Tensor dense, Tensor flags, Tensor(a!) out_vals, "
      "Tensor(b!) out_ids, int valid_vocab, int k_req, int start) -> ()");
  m.def(
      "sm70_dflash2_conv_prepare_dispatch_out(Tensor(a!) conv_out, "
      "Tensor(b!) coeff_side1, Tensor input, Tensor packed_perm, "
      "Tensor weight, Tensor base_s0, int block_size, int num_groups, "
      "int group_size, int taps, int tile, int warps, "
      "float output_scale) -> ()");
  m.def(
      "sm70_dflash2_selector_prep_sharded_out(Tensor(a!) hidden_out, "
      "Tensor(b!) lookup_out, Tensor hidden_in, Tensor packed_weight, "
      "Tensor weight, Tensor pred_table, Tensor succ_table, "
      "Tensor candidate_ids, Tensor anchor_ids, int vocab_size, "
      "int sharded_start) -> ()");
  m.def(
      "sm70_dflash2_score_edges_out(Tensor(a!) scores_out, Tensor hidden, "
      "Tensor unary_logits, Tensor? lookup_reduced, Tensor pred_table, "
      "Tensor succ_table, Tensor candidate_ids, Tensor anchor_ids, "
      "int vocab_size) -> ()");
  m.def(
      "sm70_dflash2_context_kv_post_out(Tensor(a!) all_k_out, "
      "Tensor(b!) all_v_out, Tensor all_kv_flat, Tensor k_norm_weight, "
      "Tensor positions, Tensor cos_sin, float eps) -> ()");
  m.def(
      "sm70_dflash2_store_context_kv_out(Tensor all_k, Tensor all_v, "
      "Tensor(a!)[] kv_caches, Tensor[] slot_mappings) -> ()");
  m.def(
      "sm70_dflash2_paged_gqa_m8_out(Tensor(a!) out, Tensor q, Tensor kc, "
      "Tensor vc, Tensor block_table, Tensor seq_lens, Tensor(b!) ws_o, "
      "Tensor(c!) ws_ml, float scale, bool is_causal, int window_left, "
      "int window_right, int splits) -> ()");
  m.def(
      "sm70_dflash2_fp16_wmma_scaled_out(Tensor(a!) output, Tensor input, "
      "Tensor weight, float inv_input_scale) -> ()");
  m.def(
      "sm70_dflash2_gate_up_silu_out(Tensor(a!) output, "
      "Tensor(b!) output_scales, Tensor x, Tensor gate_up_weight, "
      "float inv_input_scale, float gate_up_scale) -> ()");
  m.def(
      "sm70_dflash2_init_ipc_buffer(int ptr, int sentinel_bytes, "
      "int zero_bytes) -> ()");
  m.def(
      "sm70_dflash2_tp4_ar_conv_rmsnorm_out(Tensor(a!) out_norm, "
      "Tensor(b!) out_res, Tensor partial, Tensor delta, Tensor base, "
      "Tensor residual, Tensor norm_weight, Tensor? in_row_scales, "
      "float inv_in_res_scale, float residual_scale, float eps, "
      "int block_size, int[] buffers, int rank) -> ()");
  m.def(
      "sm70_qpn8_m64_gemm_out(Tensor(a!) out, Tensor input, Tensor codes, "
      "Tensor group_scales) -> ()");
  m.def(
      "sm70_dflash2_tp4_merge_and_reject_multi_out(Tensor(a!) out_sampled, "
      "Tensor(b!) out_num_sampled, Tensor(c!) any_ref, "
      "Tensor(d!) req_ref_i32, Tensor(e!) row_certified_i32, "
      "Tensor(f!) row_ref_bool, Tensor(g!) counters, Tensor local_vals, "
      "Tensor local_ids, Tensor draft_ids, Tensor draft_logits, "
      "Tensor draft_sampled, Tensor positions, Tensor idx_mapping, "
      "Tensor temperatures, Tensor top_ps, Tensor seeds, int[] buffers, "
      "Tensor(h!) seq, int rank, bool use_fp64) -> ()");
}
TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("sm70_dflash_rmsnorm_out", &dflash_ew::sm70_dflash_rmsnorm_out);
  m.impl("sm70_dflash_silu_and_mul_out",
         &dflash_ew::sm70_dflash_silu_and_mul_out);
  m.impl("sm70_dflash_layered_rmsnorm_out",
         &dflash_ew::sm70_dflash_layered_rmsnorm_out);
  m.impl("sm70_dflash_grouped_conv_out",
         &dflash_ew::sm70_dflash_grouped_conv_out);
  m.impl("sm70_dflash_conv_rmsnorm_out",
         &dflash_ew::sm70_dflash_conv_rmsnorm_out);
  m.impl("sm70_bounded_upper_topk_out",
         &dflash_ew::sm70_bounded_upper_topk_out);
  m.impl("sm70_certify_local_topk_out",
         &dflash_ew::sm70_certify_local_topk_out);
  m.impl("sm70_masked_topk_out", &dflash_ew::sm70_masked_topk_out);
  m.impl("sm70_dflash2_conv_prepare_dispatch_out",
         &dflash_ew::sm70_dflash2_conv_prepare_dispatch_out);
  m.impl("sm70_dflash2_selector_prep_sharded_out",
         &dflash_ew::sm70_dflash2_selector_prep_sharded_out);
  m.impl("sm70_dflash2_score_edges_out",
         &dflash_ew::sm70_dflash2_score_edges_out);
  m.impl("sm70_dflash2_context_kv_post_out",
         &dflash_ew::sm70_dflash2_context_kv_post_out);
  m.impl("sm70_dflash2_store_context_kv_out",
         &dflash_ew::sm70_dflash2_store_context_kv_out);
  m.impl("sm70_dflash2_paged_gqa_m8_out",
         &dflash_ew::sm70_dflash2_paged_gqa_m8_out);
  m.impl("sm70_dflash2_fp16_wmma_scaled_out",
         &sm70_dflash2_fp16_wmma_scaled_out);
  m.impl("sm70_dflash2_gate_up_silu_out",
         &dflash_ew::sm70_dflash2_gate_up_silu_out);
  m.impl("sm70_dflash2_tp4_ar_conv_rmsnorm_out",
         &dflash_ew::sm70_dflash2_tp4_ar_conv_rmsnorm_out);
  m.impl("sm70_qpn8_m64_gemm_out", &dflash_ew::sm70_qpn8_m64_gemm_out);
  m.impl("sm70_dflash2_tp4_merge_and_reject_multi_out",
         &dflash_ew::sm70_dflash2_tp4_merge_and_reject_multi_out);
}
TORCH_LIBRARY_IMPL(_C, CompositeExplicitAutograd, m) {
  m.impl("sm70_dflash2_init_ipc_buffer",
         &dflash_ew::sm70_dflash2_init_ipc_buffer);
}
