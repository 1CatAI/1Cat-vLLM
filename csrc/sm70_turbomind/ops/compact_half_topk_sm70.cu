// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Lossless FP16-source compact target selection; no precision conversion.
#include <torch/all.h>
#include <torch/library.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <climits>
#include <cub/block/block_radix_sort.cuh>

template <int Items, bool Merge, typename IdT = int64_t,
          bool SurfaceNaN = false>
__global__ void select_compact_half_keys(const half* x, uint32_t* partial,
                                         float* values, IdT* ids, int n,
                                         int stride, int k, int width) {
  constexpr int Threads = 256, Tile = Threads * Items;
  using Sort = cub::BlockRadixSort<uint32_t, Threads, Items>;
  __shared__ typename Sort::TempStorage storage;
  const int64_t row = blockIdx.x;
  uint32_t keys[Items];
  if constexpr (Merge) {
#pragma unroll
    for (int i = 0; i < Items; ++i) {
      const int col = threadIdx.x * Items + i;
      keys[i] = col < width ? __ldg(partial + row * width + col) : 0u;
    }
  } else {
    const half* x_row = x + row * stride;
    const int base_idx = blockIdx.y * Tile + threadIdx.x * Items;
    if constexpr (Items == 4) {
      if (base_idx + 4 <= n &&
          (reinterpret_cast<uintptr_t>(x_row + base_idx) & 7u) == 0u) {
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(x_row + base_idx));
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          uint16_t bits = bp[i];
          if ((bits & 0x7fffu) == 0u) bits = 0u;
          const bool is_nan = (bits & 0x7fffu) > 0x7c00u;
          const uint16_t nan_order = SurfaceNaN ? 0xffffu : 0u;
          const uint16_t order =
              is_nan
                  ? nan_order
                  : ((bits & 0x8000u) ? static_cast<uint16_t>(~bits)
                                      : static_cast<uint16_t>(bits ^ 0x8000u));
          keys[i] = (static_cast<uint32_t>(order) << 16) |
                    (0xffffu - static_cast<uint32_t>(base_idx + i));
        }
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int index = base_idx + i;
          uint16_t bits =
              index < n ? __half_as_ushort(__ldg(x_row + index)) : 0u;
          if ((bits & 0x7fffu) == 0u) bits = 0u;
          const bool is_nan = (bits & 0x7fffu) > 0x7c00u;
          const uint16_t nan_order = SurfaceNaN ? 0xffffu : 0u;
          const uint16_t order =
              is_nan
                  ? nan_order
                  : ((bits & 0x8000u) ? static_cast<uint16_t>(~bits)
                                      : static_cast<uint16_t>(bits ^ 0x8000u));
          keys[i] = index < n ? ((static_cast<uint32_t>(order) << 16) |
                                 (0xffffu - static_cast<uint32_t>(index)))
                              : 0u;
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < Items; ++i) {
        const int index = base_idx + i;
        uint16_t bits = index < n ? __half_as_ushort(__ldg(x_row + index)) : 0u;
        if ((bits & 0x7fffu) == 0u) bits = 0u;
        const bool is_nan = (bits & 0x7fffu) > 0x7c00u;
        const uint16_t nan_order = SurfaceNaN ? 0xffffu : 0u;
        const uint16_t order =
            is_nan ? nan_order
                   : ((bits & 0x8000u) ? static_cast<uint16_t>(~bits)
                                       : static_cast<uint16_t>(bits ^ 0x8000u));
        keys[i] = index < n ? ((static_cast<uint32_t>(order) << 16) |
                               (0xffffu - static_cast<uint32_t>(index)))
                            : 0u;
      }
    }
  }
  // Inputs are ordered by increasing vocab index (and Merge inputs by
  // increasing tile order with ties already ordered by increasing index).
  // Stable descending sort on the upper 16 score bits preserves exact
  // smallest-index tie-breaking in half the radix passes.
  Sort(storage).SortDescending(keys, 16, 32);
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    const int col = threadIdx.x * Items + i;
    if (col < k) {
      if constexpr (Merge) {
        const int index = 0xffff - (keys[i] & 0xffff);
        ids[row * k + col] = static_cast<IdT>(index);
        if (values != nullptr) {
          values[row * k + col] = __half2float(x[row * stride + index]);
        }
      } else {
        partial[row * width + blockIdx.y * k + col] = keys[i];
      }
    }
  }
}

template <int Items, int Stage, typename IdT = int64_t, bool SurfaceNaN = false>
__global__ void select_compact_half_wide_keys(
    const half* x, const uint64_t* src_keys, uint64_t* dst_keys, float* values,
    IdT* ids, int n, int stride, int k, int in_width, int out_width) {
  constexpr int Threads = 256, Tile = Threads * Items;
  using Sort = cub::BlockRadixSort<uint64_t, Threads, Items>;
  __shared__ typename Sort::TempStorage storage;
  const int64_t row = blockIdx.x;
  uint64_t keys[Items];
  if constexpr (Stage == 0) {
    const half* x_row = x + row * stride;
    const int base_idx = blockIdx.y * Tile + threadIdx.x * Items;
    if constexpr (Items == 8) {
      if (base_idx + 8 <= n &&
          (reinterpret_cast<uintptr_t>(x_row + base_idx) & 15u) == 0u) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(x_row + base_idx));
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          uint16_t bits = bp[i];
          if ((bits & 0x7fffu) == 0u) bits = 0u;
          const bool is_nan = (bits & 0x7fffu) > 0x7c00u;
          const uint16_t nan_order = SurfaceNaN ? 0xffffu : 0u;
          const uint16_t order =
              is_nan
                  ? nan_order
                  : ((bits & 0x8000u) ? static_cast<uint16_t>(~bits)
                                      : static_cast<uint16_t>(bits ^ 0x8000u));
          keys[i] = (static_cast<uint64_t>(order) << 32) |
                    static_cast<uint64_t>(0xffffffffu -
                                          static_cast<uint32_t>(base_idx + i));
        }
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int index = base_idx + i;
          if (index < n) {
            uint16_t bits = __half_as_ushort(__ldg(x_row + index));
            if ((bits & 0x7fffu) == 0u) bits = 0u;
            const bool is_nan = (bits & 0x7fffu) > 0x7c00u;
            const uint16_t nan_order = SurfaceNaN ? 0xffffu : 0u;
            const uint16_t order =
                is_nan ? nan_order
                       : ((bits & 0x8000u)
                              ? static_cast<uint16_t>(~bits)
                              : static_cast<uint16_t>(bits ^ 0x8000u));
            keys[i] = (static_cast<uint64_t>(order) << 32) |
                      static_cast<uint64_t>(0xffffffffu -
                                            static_cast<uint32_t>(index));
          } else {
            keys[i] = 0ULL;
          }
        }
      }
    } else if constexpr (Items == 4) {
      if (base_idx + 4 <= n &&
          (reinterpret_cast<uintptr_t>(x_row + base_idx) & 7u) == 0u) {
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(x_row + base_idx));
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          uint16_t bits = bp[i];
          if ((bits & 0x7fffu) == 0u) bits = 0u;
          const bool is_nan = (bits & 0x7fffu) > 0x7c00u;
          const uint16_t nan_order = SurfaceNaN ? 0xffffu : 0u;
          const uint16_t order =
              is_nan
                  ? nan_order
                  : ((bits & 0x8000u) ? static_cast<uint16_t>(~bits)
                                      : static_cast<uint16_t>(bits ^ 0x8000u));
          keys[i] = (static_cast<uint64_t>(order) << 32) |
                    static_cast<uint64_t>(0xffffffffu -
                                          static_cast<uint32_t>(base_idx + i));
        }
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int index = base_idx + i;
          if (index < n) {
            uint16_t bits = __half_as_ushort(__ldg(x_row + index));
            if ((bits & 0x7fffu) == 0u) bits = 0u;
            const bool is_nan = (bits & 0x7fffu) > 0x7c00u;
            const uint16_t nan_order = SurfaceNaN ? 0xffffu : 0u;
            const uint16_t order =
                is_nan ? nan_order
                       : ((bits & 0x8000u)
                              ? static_cast<uint16_t>(~bits)
                              : static_cast<uint16_t>(bits ^ 0x8000u));
            keys[i] = (static_cast<uint64_t>(order) << 32) |
                      static_cast<uint64_t>(0xffffffffu -
                                            static_cast<uint32_t>(index));
          } else {
            keys[i] = 0ULL;
          }
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < Items; ++i) {
        const int index = base_idx + i;
        if (index < n) {
          uint16_t bits = __half_as_ushort(__ldg(x_row + index));
          if ((bits & 0x7fffu) == 0u) bits = 0u;
          const bool is_nan = (bits & 0x7fffu) > 0x7c00u;
          const uint16_t nan_order = SurfaceNaN ? 0xffffu : 0u;
          const uint16_t order =
              is_nan
                  ? nan_order
                  : ((bits & 0x8000u) ? static_cast<uint16_t>(~bits)
                                      : static_cast<uint16_t>(bits ^ 0x8000u));
          keys[i] =
              (static_cast<uint64_t>(order) << 32) |
              static_cast<uint64_t>(0xffffffffu - static_cast<uint32_t>(index));
        } else {
          keys[i] = 0ULL;
        }
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < Items; ++i) {
      const int col = threadIdx.x * Items + i;
      const int index = (Stage == 1 ? blockIdx.y * Tile : 0) + col;
      keys[i] =
          index < in_width ? __ldg(src_keys + row * in_width + index) : 0ULL;
    }
  }
  // Stable descending sort on bits [32..48) (16 score bits) preserves exact
  // smallest-index tie-breaking in 3 radix passes instead of 9.
  Sort(storage).SortDescending(keys, 32, 48);
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    const int col = threadIdx.x * Items + i;
    if (col < k) {
      if constexpr (Stage == 2) {
        const uint32_t index =
            0xffffffffu - static_cast<uint32_t>(keys[i] & 0xffffffffULL);
        ids[row * k + col] = static_cast<IdT>(index);
        if (values != nullptr) {
          values[row * k + col] = __half2float(x[row * stride + index]);
        }
      } else {
        dst_keys[row * out_width + blockIdx.y * k + col] = keys[i];
      }
    }
  }
}

int64_t sm70_compact_half_topk_wide_revision() { return 1; }

void sm70_compact_half_topk_out(const at::Tensor& x, at::Tensor partial,
                                at::Tensor values, at::Tensor ids, int64_t k) {
  c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.dim() == 2 &&
              x.stride(1) == 1);
  TORCH_CHECK(x.size(1) <= 524288 && x.size(1) >= k && k == 64);
  TORCH_CHECK(x.size(0) >= 1 && x.size(0) <= 64);
  TORCH_CHECK(partial.is_cuda() && values.is_cuda() && ids.is_cuda());
  TORCH_CHECK(partial.device() == x.device() && values.device() == x.device() &&
              ids.device() == x.device());
  TORCH_CHECK(values.scalar_type() == at::kFloat &&
              ids.scalar_type() == at::kLong);
  TORCH_CHECK(partial.is_contiguous() && values.is_contiguous() &&
              ids.is_contiguous());
  TORCH_CHECK(values.sizes() == at::IntArrayRef({x.size(0), k}) &&
              ids.sizes() == values.sizes());
  TORCH_CHECK(x.stride(0) <= INT_MAX / x.size(0));
  auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 7 && props->minor == 0);
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  auto* data = reinterpret_cast<const half*>(x.data_ptr());
  if (x.size(1) <= 65535) {
    int tiles = (x.size(1) + 1023) / 1024, width = tiles * k;
    TORCH_CHECK(width <= 4096 && partial.scalar_type() == at::kUInt32 &&
                partial.numel() == x.size(0) * width);
    select_compact_half_keys<4, false, int64_t, true>
        <<<dim3(x.size(0), tiles), 256, 0, stream>>>(
            data, partial.data_ptr<uint32_t>(), nullptr, nullptr, x.size(1),
            x.stride(0), k, width);
    if (width <= 1024)
      select_compact_half_keys<4, true><<<x.size(0), 256, 0, stream>>>(
          data, partial.data_ptr<uint32_t>(), values.data_ptr<float>(),
          ids.data_ptr<int64_t>(), x.size(1), x.stride(0), k, width);
    else
      select_compact_half_keys<16, true><<<x.size(0), 256, 0, stream>>>(
          data, partial.data_ptr<uint32_t>(), values.data_ptr<float>(),
          ids.data_ptr<int64_t>(), x.size(1), x.stride(0), k, width);
  } else {
    int tiles1 = (x.size(1) + 1023) / 1024, w1 = tiles1 * k;
    int tiles2 = (w1 + 1023) / 1024, w2 = tiles2 * k;
    TORCH_CHECK(w2 <= 2048 && partial.scalar_type() == at::kLong &&
                partial.numel() == x.size(0) * (w1 + w2));
    auto* stage1 = reinterpret_cast<uint64_t*>(partial.data_ptr<int64_t>());
    auto* stage2 = stage1 + x.size(0) * w1;
    select_compact_half_wide_keys<4, 0, int64_t, true>
        <<<dim3(x.size(0), tiles1), 256, 0, stream>>>(
            data, nullptr, stage1, nullptr, nullptr, x.size(1), x.stride(0), k,
            0, w1);
    select_compact_half_wide_keys<4, 1, int64_t>
        <<<dim3(x.size(0), tiles2), 256, 0, stream>>>(
            nullptr, stage1, stage2, nullptr, nullptr, x.size(1), x.stride(0),
            k, w1, w2);
    if (w2 <= 1024) {
      select_compact_half_wide_keys<4, 2><<<x.size(0), 256, 0, stream>>>(
          data, stage2, nullptr, values.data_ptr<float>(),
          ids.data_ptr<int64_t>(), x.size(1), x.stride(0), k, w2, 0);
    } else {
      select_compact_half_wide_keys<8, 2><<<x.size(0), 256, 0, stream>>>(
          data, stage2, nullptr, values.data_ptr<float>(),
          ids.data_ptr<int64_t>(), x.size(1), x.stride(0), k, w2, 0);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm70_compact_half_topk_ids_out(const at::Tensor& x, at::Tensor partial,
                                    at::Tensor ids, int64_t k) {
  c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.dim() == 2 &&
              x.stride(1) == 1);
  TORCH_CHECK(x.size(1) <= 524288 && x.size(1) >= k && (k == 32 || k == 64));
  TORCH_CHECK(x.size(0) >= 1 && x.size(0) <= 64);
  TORCH_CHECK(partial.is_cuda() && ids.is_cuda());
  TORCH_CHECK(partial.device() == x.device() && ids.device() == x.device());
  TORCH_CHECK(ids.scalar_type() == at::kInt);
  TORCH_CHECK(partial.is_contiguous() && ids.is_contiguous());
  TORCH_CHECK(ids.sizes() == at::IntArrayRef({x.size(0), k}));
  TORCH_CHECK(x.stride(0) <= INT_MAX / x.size(0));
  auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 7 && props->minor == 0);
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  auto* data = reinterpret_cast<const half*>(x.data_ptr());
  if (x.size(1) <= 65535) {
    int tiles = (x.size(1) + 1023) / 1024, width = tiles * k;
    TORCH_CHECK(width <= 4096 && partial.scalar_type() == at::kUInt32 &&
                partial.numel() == x.size(0) * width);
    select_compact_half_keys<4, false, int32_t>
        <<<dim3(x.size(0), tiles), 256, 0, stream>>>(
            data, partial.data_ptr<uint32_t>(), nullptr, nullptr, x.size(1),
            x.stride(0), k, width);
    if (width <= 1024) {
      select_compact_half_keys<4, true, int32_t><<<x.size(0), 256, 0, stream>>>(
          nullptr, partial.data_ptr<uint32_t>(), nullptr,
          ids.data_ptr<int32_t>(), x.size(1), x.stride(0), k, width);
    } else if (width <= 2048) {
      select_compact_half_keys<8, true, int32_t><<<x.size(0), 256, 0, stream>>>(
          nullptr, partial.data_ptr<uint32_t>(), nullptr,
          ids.data_ptr<int32_t>(), x.size(1), x.stride(0), k, width);
    } else {
      select_compact_half_keys<16, true, int32_t>
          <<<x.size(0), 256, 0, stream>>>(nullptr, partial.data_ptr<uint32_t>(),
                                          nullptr, ids.data_ptr<int32_t>(),
                                          x.size(1), x.stride(0), k, width);
    }
  } else if (x.size(1) <= 131072 && k == 32) {
    int tiles1 = (x.size(1) + 2047) / 2048, w1 = tiles1 * k;
    TORCH_CHECK(w1 <= 2048 && partial.scalar_type() == at::kLong &&
                partial.numel() == x.size(0) * w1);
    auto* stage1 = reinterpret_cast<uint64_t*>(partial.data_ptr<int64_t>());
    select_compact_half_wide_keys<8, 0, int32_t>
        <<<dim3(x.size(0), tiles1), 256, 0, stream>>>(
            data, nullptr, stage1, nullptr, nullptr, x.size(1), x.stride(0), k,
            0, w1);
    if (w1 <= 1024) {
      select_compact_half_wide_keys<4, 2, int32_t>
          <<<x.size(0), 256, 0, stream>>>(nullptr, stage1, nullptr, nullptr,
                                          ids.data_ptr<int32_t>(), x.size(1),
                                          x.stride(0), k, w1, 0);
    } else {
      select_compact_half_wide_keys<8, 2, int32_t>
          <<<x.size(0), 256, 0, stream>>>(nullptr, stage1, nullptr, nullptr,
                                          ids.data_ptr<int32_t>(), x.size(1),
                                          x.stride(0), k, w1, 0);
    }
  } else if (x.size(1) <= 262144) {
    int tiles1 = (x.size(1) + 2047) / 2048, w1 = tiles1 * k;
    int tiles2 = (w1 + 2047) / 2048, w2 = tiles2 * k;
    TORCH_CHECK(w2 <= 2048 && partial.scalar_type() == at::kLong &&
                partial.numel() == x.size(0) * (w1 + w2));
    auto* stage1 = reinterpret_cast<uint64_t*>(partial.data_ptr<int64_t>());
    auto* stage2 = stage1 + x.size(0) * w1;
    select_compact_half_wide_keys<8, 0, int32_t>
        <<<dim3(x.size(0), tiles1), 256, 0, stream>>>(
            data, nullptr, stage1, nullptr, nullptr, x.size(1), x.stride(0), k,
            0, w1);
    select_compact_half_wide_keys<8, 1, int32_t>
        <<<dim3(x.size(0), tiles2), 256, 0, stream>>>(
            nullptr, stage1, stage2, nullptr, nullptr, x.size(1), x.stride(0),
            k, w1, w2);
    if (w2 <= 1024) {
      select_compact_half_wide_keys<4, 2, int32_t>
          <<<x.size(0), 256, 0, stream>>>(nullptr, stage2, nullptr, nullptr,
                                          ids.data_ptr<int32_t>(), x.size(1),
                                          x.stride(0), k, w2, 0);
    } else {
      select_compact_half_wide_keys<8, 2, int32_t>
          <<<x.size(0), 256, 0, stream>>>(nullptr, stage2, nullptr, nullptr,
                                          ids.data_ptr<int32_t>(), x.size(1),
                                          x.stride(0), k, w2, 0);
    }
  } else {
    int tiles1 = (x.size(1) + 1023) / 1024, w1 = tiles1 * k;
    int tiles2 = (w1 + 1023) / 1024, w2 = tiles2 * k;
    TORCH_CHECK(w2 <= 2048 && partial.scalar_type() == at::kLong &&
                partial.numel() == x.size(0) * (w1 + w2));
    auto* stage1 = reinterpret_cast<uint64_t*>(partial.data_ptr<int64_t>());
    auto* stage2 = stage1 + x.size(0) * w1;
    select_compact_half_wide_keys<4, 0, int32_t>
        <<<dim3(x.size(0), tiles1), 256, 0, stream>>>(
            data, nullptr, stage1, nullptr, nullptr, x.size(1), x.stride(0), k,
            0, w1);
    select_compact_half_wide_keys<4, 1, int32_t>
        <<<dim3(x.size(0), tiles2), 256, 0, stream>>>(
            nullptr, stage1, stage2, nullptr, nullptr, x.size(1), x.stride(0),
            k, w1, w2);
    if (w2 <= 1024) {
      select_compact_half_wide_keys<4, 2, int32_t>
          <<<x.size(0), 256, 0, stream>>>(nullptr, stage2, nullptr, nullptr,
                                          ids.data_ptr<int32_t>(), x.size(1),
                                          x.stride(0), k, w2, 0);
    } else {
      select_compact_half_wide_keys<8, 2, int32_t>
          <<<x.size(0), 256, 0, stream>>>(nullptr, stage2, nullptr, nullptr,
                                          ids.data_ptr<int32_t>(), x.size(1),
                                          x.stride(0), k, w2, 0);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__device__ __forceinline__ uint32_t f32_to_ordered_u32(float v) {
  uint32_t bits = __float_as_uint(v);
  // Map NaN to smallest key; otherwise standard IEEE total order.
  if ((bits & 0x7fffffffu) > 0x7f800000u) return 0u;
  return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ float ordered_u32_to_f32(uint32_t k) {
  uint32_t bits = (k & 0x80000000u) ? (k ^ 0x80000000u) : ~k;
  return __uint_as_float(bits);
}

// 1-warp-per-row exact top-K for small N <= 128, K <= 32, M <= 64 (replaces
// PyTorch gatherTopK + bitonicSort = 35.8 us with ~1.5 us).
template <typename IdInT>
__global__ void sm70_small_topk_f32_kernel(const float* __restrict__ vals_in,
                                           const IdInT* __restrict__ ids_in,
                                           float* __restrict__ vals_out,
                                           int64_t* __restrict__ ids_out, int n,
                                           int k, int64_t id_offset) {
  const int row = blockIdx.x;
  const int lane = threadIdx.x;
  const float* vrow = vals_in + static_cast<size_t>(row) * n;
  const IdInT* irow =
      ids_in ? (ids_in + static_cast<size_t>(row) * n) : nullptr;
  uint64_t keys[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int idx = lane + j * 32;
    if (idx < n) {
      const uint32_t ord = f32_to_ordered_u32(vrow[idx]);
      keys[j] = (static_cast<uint64_t>(ord) << 32) |
                static_cast<uint64_t>(0xffffffffu - static_cast<uint32_t>(idx));
    } else {
      keys[j] = 0ull;
    }
  }
  auto cswap = [](uint64_t& a, uint64_t& b) {
    if (a < b) {
      uint64_t t = a;
      a = b;
      b = t;
    }
  };
  cswap(keys[0], keys[1]);
  cswap(keys[2], keys[3]);
  cswap(keys[0], keys[2]);
  cswap(keys[1], keys[3]);
  cswap(keys[1], keys[2]);

  for (int r = 0; r < k; ++r) {
    uint64_t best = keys[0];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const uint32_t lo =
          __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(best), off);
      const uint32_t hi =
          __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(best >> 32), off);
      const uint64_t other = (static_cast<uint64_t>(hi) << 32) | lo;
      if (other > best) best = other;
    }
    if (keys[0] == best) {
      keys[0] = keys[1];
      keys[1] = keys[2];
      keys[2] = keys[3];
      keys[3] = 0ull;
    }
    if (lane == 0) {
      const uint32_t ord = static_cast<uint32_t>(best >> 32);
      const int idx =
          static_cast<int>(0xffffffffu - static_cast<uint32_t>(best));
      vals_out[static_cast<size_t>(row) * k + r] = ordered_u32_to_f32(ord);
      ids_out[static_cast<size_t>(row) * k + r] =
          (irow ? static_cast<int64_t>(irow[idx]) : static_cast<int64_t>(idx)) +
          id_offset;
    }
  }
}

template <typename IdInT>
__global__ void sm70_small_topk_f32_n32_kernel(
    const float* __restrict__ vals_in, const IdInT* __restrict__ ids_in,
    float* __restrict__ vals_out, int64_t* __restrict__ ids_out, int n, int k,
    int64_t id_offset) {
  const int row = blockIdx.x;
  const int lane = threadIdx.x;
  const float* vrow = vals_in + static_cast<size_t>(row) * n;
  const IdInT* irow =
      ids_in ? (ids_in + static_cast<size_t>(row) * n) : nullptr;
  uint64_t key = 0ull;
  if (lane < n) {
    const uint32_t ord = f32_to_ordered_u32(__ldg(vrow + lane));
    key = (static_cast<uint64_t>(ord) << 32) |
          static_cast<uint64_t>(0xffffffffu - static_cast<uint32_t>(lane));
  }
#pragma unroll
  for (int ks = 2; ks <= 32; ks <<= 1) {
    const bool dir = ((lane & ks) == 0);
#pragma unroll
    for (int j = ks >> 1; j > 0; j >>= 1) {
      const uint32_t lo =
          __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(key), j);
      const uint32_t hi =
          __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(key >> 32), j);
      const uint64_t other = (static_cast<uint64_t>(hi) << 32) | lo;
      const bool want_max = (dir == ((lane & j) == 0));
      if (want_max ? (other > key) : (other < key)) key = other;
    }
  }
  if (lane < k) {
    const uint32_t ord = static_cast<uint32_t>(key >> 32);
    const int idx = static_cast<int>(0xffffffffu - static_cast<uint32_t>(key));
    vals_out[static_cast<size_t>(row) * k + lane] = ordered_u32_to_f32(ord);
    ids_out[static_cast<size_t>(row) * k + lane] =
        (irow ? static_cast<int64_t>(__ldg(irow + idx))
              : static_cast<int64_t>(idx)) +
        id_offset;
  }
}

void sm70_small_topk_f32_out(const at::Tensor& vals_in,
                             std::optional<at::Tensor> ids_in,
                             at::Tensor vals_out, at::Tensor ids_out, int64_t k,
                             int64_t id_offset) {
  c10::cuda::CUDAGuard guard(vals_in.device());
  TORCH_CHECK(vals_in.is_cuda() && vals_in.scalar_type() == at::kFloat &&
              vals_in.is_contiguous() && vals_in.dim() == 2);
  const int rows = static_cast<int>(vals_in.size(0));
  const int n = static_cast<int>(vals_in.size(1));
  TORCH_CHECK(rows >= 1 && rows <= 64 && n >= k && n <= 128 && k >= 1 &&
              k <= 32);
  TORCH_CHECK(vals_out.is_cuda() && vals_out.scalar_type() == at::kFloat &&
              vals_out.is_contiguous() && vals_out.size(0) == rows &&
              vals_out.size(1) == k);
  TORCH_CHECK(ids_out.is_cuda() && ids_out.scalar_type() == at::kLong &&
              ids_out.is_contiguous() && ids_out.size(0) == rows &&
              ids_out.size(1) == k);
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  if (ids_in.has_value() && ids_in->scalar_type() == at::kInt) {
    TORCH_CHECK(ids_in->is_cuda() && ids_in->is_contiguous() &&
                ids_in->sizes() == vals_in.sizes());
    const int32_t* ids_ptr = ids_in->data_ptr<int32_t>();
    if (n <= 32) {
      sm70_small_topk_f32_n32_kernel<int32_t><<<rows, 32, 0, stream>>>(
          vals_in.data_ptr<float>(), ids_ptr, vals_out.data_ptr<float>(),
          ids_out.data_ptr<int64_t>(), n, static_cast<int>(k), id_offset);
    } else {
      sm70_small_topk_f32_kernel<int32_t><<<rows, 32, 0, stream>>>(
          vals_in.data_ptr<float>(), ids_ptr, vals_out.data_ptr<float>(),
          ids_out.data_ptr<int64_t>(), n, static_cast<int>(k), id_offset);
    }
  } else {
    const int64_t* ids_ptr = nullptr;
    if (ids_in.has_value()) {
      TORCH_CHECK(ids_in->is_cuda() && ids_in->scalar_type() == at::kLong &&
                  ids_in->is_contiguous() &&
                  ids_in->sizes() == vals_in.sizes());
      ids_ptr = ids_in->data_ptr<int64_t>();
    }
    if (n <= 32) {
      sm70_small_topk_f32_n32_kernel<int64_t><<<rows, 32, 0, stream>>>(
          vals_in.data_ptr<float>(), ids_ptr, vals_out.data_ptr<float>(),
          ids_out.data_ptr<int64_t>(), n, static_cast<int>(k), id_offset);
    } else {
      sm70_small_topk_f32_kernel<int64_t><<<rows, 32, 0, stream>>>(
          vals_in.data_ptr<float>(), ids_ptr, vals_out.data_ptr<float>(),
          ids_out.data_ptr<int64_t>(), n, static_cast<int>(k), id_offset);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

TORCH_LIBRARY_FRAGMENT(_C, m) {
  m.def(
      "sm70_compact_half_topk_out(Tensor x, Tensor(a!) partial, Tensor(b!) "
      "values, Tensor(c!) ids, int k) -> ()");
  m.def(
      "sm70_compact_half_topk_ids_out(Tensor x, Tensor(a!) partial, "
      "Tensor(b!) ids, int k) -> ()");
  m.def("sm70_compact_half_topk_wide_revision() -> int");
  m.def(
      "sm70_small_topk_f32_out(Tensor vals_in, Tensor? ids_in, "
      "Tensor(a!) vals_out, Tensor(b!) ids_out, int k, int id_offset) -> ()");
}
TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("sm70_compact_half_topk_out", &sm70_compact_half_topk_out);
  m.impl("sm70_compact_half_topk_ids_out", &sm70_compact_half_topk_ids_out);
  m.impl("sm70_small_topk_f32_out", &sm70_small_topk_f32_out);
}
TORCH_LIBRARY_IMPL(_C, CompositeExplicitAutograd, m) {
  m.impl("sm70_compact_half_topk_wide_revision",
         &sm70_compact_half_topk_wide_revision);
}
