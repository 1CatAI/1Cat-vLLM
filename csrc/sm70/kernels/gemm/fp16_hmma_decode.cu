// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 FP16 Skinny GEMV & Tiny-N HMMA884 Decode Kernels (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "fp16_gemm_common.cuh"

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::warp_reduce_sum;
using onecat::sm70::fp16_detail::dot8_u4_f32;
using onecat::sm70::fp16_detail::ensure_max_shared_carveout;
using onecat::sm70::fp16_detail::fp16_mma_m8n8k4_rc;
using onecat::sm70::fp16_detail::hmma_k16_smem_step;
using onecat::sm70::fp16_detail::launch_fp16_bk64_n32_m8_splitk;
using onecat::sm70::fp16_detail::write_gemv_elem;

__device__ __forceinline__ float dot8_u4_u4_f32(uint4 wv, uint4 av) {
  const float2 w01 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
  const float2 w23 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
  const float2 w45 = __half22float2(*reinterpret_cast<const half2*>(&wv.z));
  const float2 w67 = __half22float2(*reinterpret_cast<const half2*>(&wv.w));
  return dot8_u4_f32(av, w01.x, w01.y, w23.x, w23.y, w45.x, w45.y, w67.x,
                     w67.y);
}

__device__ __forceinline__ float gemv_m1_prefetch_dot(
    const uint4* __restrict__ b_vec, const uint4* __restrict__ a_vec,
    int start, int stride, int k_vec) {
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  int kv = start;
  for (; kv + 3 * stride < k_vec; kv += 4 * stride) {
    const uint4 wv0 = __ldcs(b_vec + kv);
    const uint4 wv1 = __ldcs(b_vec + kv + stride);
    const uint4 wv2 = __ldcs(b_vec + kv + 2 * stride);
    const uint4 wv3 = __ldcs(b_vec + kv + 3 * stride);
    const uint4 av0 = __ldg(a_vec + kv);
    const uint4 av1 = __ldg(a_vec + kv + stride);
    acc0 += dot8_u4_u4_f32(wv0, av0);
    acc1 += dot8_u4_u4_f32(wv1, av1);
    const uint4 av2 = __ldg(a_vec + kv + 2 * stride);
    const uint4 av3 = __ldg(a_vec + kv + 3 * stride);
    acc0 += dot8_u4_u4_f32(wv2, av2);
    acc1 += dot8_u4_u4_f32(wv3, av3);
  }
  if (kv + stride < k_vec) {
    const uint4 wv0 = __ldcs(b_vec + kv);
    const uint4 wv1 = __ldcs(b_vec + kv + stride);
    const uint4 av0 = __ldg(a_vec + kv);
    const uint4 av1 = __ldg(a_vec + kv + stride);
    acc0 += dot8_u4_u4_f32(wv0, av0);
    acc1 += dot8_u4_u4_f32(wv1, av1);
    kv += 2 * stride;
  }
  if (kv < k_vec) {
    acc0 += dot8_u4_u4_f32(__ldcs(b_vec + kv), __ldg(a_vec + kv));
  }
  return acc0 + acc1;
}

// Warp-cooperative vectorized float4 (8xFP16) skinny GEMV for M <= 8.
// Reads each weight row ONCE across all M tokens with 512B coalesced warp
// loads. Explicit scalar accumulators guarantee zero local memory spill (lmem
// == 0).
template <int MaxM, bool OutFp32>
__global__ __launch_bounds__(128, (MaxM == 1 ? 8 : 4)) void fp16_gemv_skinny_sm70_kernel(
    const half* __restrict__ a, const half* __restrict__ b,
    const half* __restrict__ bias, void* __restrict__ c, int m, int n, int k,
    float alpha, float beta) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps_per_block = blockDim.x >> 5;
  const int n_idx = blockIdx.x * warps_per_block + warp;
  if (n_idx >= n) {
    return;
  }

  const int k_vec = k >> 3;
  const uint4* b_vec =
      reinterpret_cast<const uint4*>(b + static_cast<size_t>(n_idx) * k);
  const uint4* a_vec = reinterpret_cast<const uint4*>(a);

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  float acc3 = 0.0f;
  float acc4 = 0.0f;
  float acc5 = 0.0f;
  float acc6 = 0.0f;
  float acc7 = 0.0f;

  if constexpr (MaxM == 1) {
    acc0 = gemv_m1_prefetch_dot(b_vec, a_vec, lane, 32, k_vec);
  } else {
    for (int kv = lane; kv < k_vec; kv += 32) {
      const uint4 wv = __ldcs(b_vec + kv);
      const float2 w01 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
      const float2 w23 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
      const float2 w45 = __half22float2(*reinterpret_cast<const half2*>(&wv.z));
      const float2 w67 = __half22float2(*reinterpret_cast<const half2*>(&wv.w));

      acc0 += dot8_u4_f32(__ldg(a_vec + kv), w01.x, w01.y, w23.x, w23.y, w45.x,
                          w45.y, w67.x, w67.y);
      if constexpr (MaxM >= 2) {
        if (1 < m) {
          acc1 +=
              dot8_u4_f32(__ldg(a_vec + static_cast<size_t>(1) * k_vec + kv),
                          w01.x, w01.y, w23.x, w23.y, w45.x, w45.y, w67.x,
                          w67.y);
        }
      }
      if constexpr (MaxM >= 3) {
        if (2 < m) {
          acc2 +=
              dot8_u4_f32(__ldg(a_vec + static_cast<size_t>(2) * k_vec + kv),
                          w01.x, w01.y, w23.x, w23.y, w45.x, w45.y, w67.x,
                          w67.y);
        }
      }
      if constexpr (MaxM >= 4) {
        if (3 < m) {
          acc3 +=
              dot8_u4_f32(__ldg(a_vec + static_cast<size_t>(3) * k_vec + kv),
                          w01.x, w01.y, w23.x, w23.y, w45.x, w45.y, w67.x,
                          w67.y);
        }
      }
      if constexpr (MaxM >= 5) {
        if (4 < m) {
          acc4 +=
              dot8_u4_f32(__ldg(a_vec + static_cast<size_t>(4) * k_vec + kv),
                          w01.x, w01.y, w23.x, w23.y, w45.x, w45.y, w67.x,
                          w67.y);
        }
      }
      if constexpr (MaxM >= 6) {
        if (5 < m) {
          acc5 +=
              dot8_u4_f32(__ldg(a_vec + static_cast<size_t>(5) * k_vec + kv),
                          w01.x, w01.y, w23.x, w23.y, w45.x, w45.y, w67.x,
                          w67.y);
        }
      }
      if constexpr (MaxM >= 7) {
        if (6 < m) {
          acc6 +=
              dot8_u4_f32(__ldg(a_vec + static_cast<size_t>(6) * k_vec + kv),
                          w01.x, w01.y, w23.x, w23.y, w45.x, w45.y, w67.x,
                          w67.y);
        }
      }
      if constexpr (MaxM >= 8) {
        if (7 < m) {
          acc7 +=
              dot8_u4_f32(__ldg(a_vec + static_cast<size_t>(7) * k_vec + kv),
                          w01.x, w01.y, w23.x, w23.y, w45.x, w45.y, w67.x,
                          w67.y);
        }
      }
    }
  }

  acc0 = warp_reduce_sum(acc0);
  if constexpr (MaxM >= 2) {
    if (1 < m) acc1 = warp_reduce_sum(acc1);
  }
  if constexpr (MaxM >= 3) {
    if (2 < m) acc2 = warp_reduce_sum(acc2);
  }
  if constexpr (MaxM >= 4) {
    if (3 < m) acc3 = warp_reduce_sum(acc3);
  }
  if constexpr (MaxM >= 5) {
    if (4 < m) acc4 = warp_reduce_sum(acc4);
  }
  if constexpr (MaxM >= 6) {
    if (5 < m) acc5 = warp_reduce_sum(acc5);
  }
  if constexpr (MaxM >= 7) {
    if (6 < m) acc6 = warp_reduce_sum(acc6);
  }
  if constexpr (MaxM >= 8) {
    if (7 < m) acc7 = warp_reduce_sum(acc7);
  }

  if (lane == 0) {
    const float bval =
        (bias != nullptr) ? __half2float(__ldg(bias + n_idx)) : 0.0f;
    write_gemv_elem<OutFp32>(c, static_cast<size_t>(n_idx), acc0, alpha, beta,
                             bval);
    if constexpr (MaxM >= 2) {
      if (1 < m)
        write_gemv_elem<OutFp32>(c, static_cast<size_t>(1) * n + n_idx, acc1,
                                 alpha, beta, bval);
    }
    if constexpr (MaxM >= 3) {
      if (2 < m)
        write_gemv_elem<OutFp32>(c, static_cast<size_t>(2) * n + n_idx, acc2,
                                 alpha, beta, bval);
    }
    if constexpr (MaxM >= 4) {
      if (3 < m)
        write_gemv_elem<OutFp32>(c, static_cast<size_t>(3) * n + n_idx, acc3,
                                 alpha, beta, bval);
    }
    if constexpr (MaxM >= 5) {
      if (4 < m)
        write_gemv_elem<OutFp32>(c, static_cast<size_t>(4) * n + n_idx, acc4,
                                 alpha, beta, bval);
    }
    if constexpr (MaxM >= 6) {
      if (5 < m)
        write_gemv_elem<OutFp32>(c, static_cast<size_t>(5) * n + n_idx, acc5,
                                 alpha, beta, bval);
    }
    if constexpr (MaxM >= 7) {
      if (6 < m)
        write_gemv_elem<OutFp32>(c, static_cast<size_t>(6) * n + n_idx, acc6,
                                 alpha, beta, bval);
    }
    if constexpr (MaxM >= 8) {
      if (7 < m)
        write_gemv_elem<OutFp32>(c, static_cast<size_t>(7) * n + n_idx, acc7,
                                 alpha, beta, bval);
    }
  }
}

// Block-cooperative Split-K vectorized float4 (8xFP16) GEMV for tiny-N skinny
// projections (M <= 8, N <= 128, K >= 1024 — e.g. GDN in_proj_ba N=24, K=5120).
// Launches 1 CTA of 256 or 512 threads per output row so all warps
// cooperatively stream K with 1-3 uint4 loads/thread, eliminating SM
// under-utilization. Explicit scalar accumulators guarantee zero local memory
// spill (lmem == 0).
template <int MaxM, int kWarps, bool OutFp32>
__global__ __launch_bounds__(
    kWarps * 32,
    (kWarps == 4 && MaxM == 1) ? 8 : ((kWarps <= 8) ? 4 : 2)) void
fp16_gemv_tiny_n_sm70_kernel(const half* __restrict__ a,
                                                 const half* __restrict__ b,
                                                 const half* __restrict__ bias,
                                                 void* __restrict__ c, int m,
                                                 int n, int k, float alpha,
                                                 float beta) {
  __shared__ float s_partials[MaxM][kWarps];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int n_idx = blockIdx.x;
  if (n_idx >= n) {
    return;
  }

  const int k_vec = k >> 3;
  const uint4* b_vec =
      reinterpret_cast<const uint4*>(b + static_cast<size_t>(n_idx) * k);
  const uint4* a_vec = reinterpret_cast<const uint4*>(a);

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  float acc3 = 0.0f;
  float acc4 = 0.0f;
  float acc5 = 0.0f;
  float acc6 = 0.0f;
  float acc7 = 0.0f;

  constexpr int kStride = kWarps * 32;
  if constexpr (MaxM == 1) {
    acc0 = gemv_m1_prefetch_dot(b_vec, a_vec, tid, kStride, k_vec);
  } else {
    for (int kv = tid; kv < k_vec; kv += kStride) {
      const uint4 wv = __ldcs(b_vec + kv);
      const float2 w01 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
      const float2 w23 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
      const float2 w45 = __half22float2(*reinterpret_cast<const half2*>(&wv.z));
      const float2 w67 = __half22float2(*reinterpret_cast<const half2*>(&wv.w));

      acc0 += dot8_u4_f32(__ldg(a_vec + kv), w01.x, w01.y, w23.x, w23.y, w45.x,
                          w45.y, w67.x, w67.y);
      if constexpr (MaxM >= 2) {
        if (1 < m) {
          acc1 +=
              dot8_u4_f32(__ldg(a_vec + static_cast<size_t>(1) * k_vec + kv),
                          w01.x, w01.y, w23.x, w23.y, w45.x, w45.y, w67.x,
                          w67.y);
        }
      }
      if constexpr (MaxM >= 3) {
        if (2 < m) {
          acc2 +=
              dot8_u4_f32(__ldg(a_vec + static_cast<size_t>(2) * k_vec + kv),
                          w01.x, w01.y, w23.x, w23.y, w45.x, w45.y, w67.x,
                          w67.y);
        }
      }
      if constexpr (MaxM >= 4) {
        if (3 < m) {
          acc3 +=
              dot8_u4_f32(__ldg(a_vec + static_cast<size_t>(3) * k_vec + kv),
                          w01.x, w01.y, w23.x, w23.y, w45.x, w45.y, w67.x,
                          w67.y);
        }
      }
      if constexpr (MaxM >= 5) {
        if (4 < m) {
          acc4 +=
              dot8_u4_f32(__ldg(a_vec + static_cast<size_t>(4) * k_vec + kv),
                          w01.x, w01.y, w23.x, w23.y, w45.x, w45.y, w67.x,
                          w67.y);
        }
      }
      if constexpr (MaxM >= 6) {
        if (5 < m) {
          acc5 +=
              dot8_u4_f32(__ldg(a_vec + static_cast<size_t>(5) * k_vec + kv),
                          w01.x, w01.y, w23.x, w23.y, w45.x, w45.y, w67.x,
                          w67.y);
        }
      }
      if constexpr (MaxM >= 7) {
        if (6 < m) {
          acc6 +=
              dot8_u4_f32(__ldg(a_vec + static_cast<size_t>(6) * k_vec + kv),
                          w01.x, w01.y, w23.x, w23.y, w45.x, w45.y, w67.x,
                          w67.y);
        }
      }
      if constexpr (MaxM >= 8) {
        if (7 < m) {
          acc7 +=
              dot8_u4_f32(__ldg(a_vec + static_cast<size_t>(7) * k_vec + kv),
                          w01.x, w01.y, w23.x, w23.y, w45.x, w45.y, w67.x,
                          w67.y);
        }
      }
    }
  }

  acc0 = warp_reduce_sum(acc0);
  if (lane == 0) s_partials[0][warp] = acc0;
  if constexpr (MaxM >= 2) {
    if (1 < m) {
      acc1 = warp_reduce_sum(acc1);
      if (lane == 0) s_partials[1][warp] = acc1;
    }
  }
  if constexpr (MaxM >= 3) {
    if (2 < m) {
      acc2 = warp_reduce_sum(acc2);
      if (lane == 0) s_partials[2][warp] = acc2;
    }
  }
  if constexpr (MaxM >= 4) {
    if (3 < m) {
      acc3 = warp_reduce_sum(acc3);
      if (lane == 0) s_partials[3][warp] = acc3;
    }
  }
  if constexpr (MaxM >= 5) {
    if (4 < m) {
      acc4 = warp_reduce_sum(acc4);
      if (lane == 0) s_partials[4][warp] = acc4;
    }
  }
  if constexpr (MaxM >= 6) {
    if (5 < m) {
      acc5 = warp_reduce_sum(acc5);
      if (lane == 0) s_partials[5][warp] = acc5;
    }
  }
  if constexpr (MaxM >= 7) {
    if (6 < m) {
      acc6 = warp_reduce_sum(acc6);
      if (lane == 0) s_partials[6][warp] = acc6;
    }
  }
  if constexpr (MaxM >= 8) {
    if (7 < m) {
      acc7 = warp_reduce_sum(acc7);
      if (lane == 0) s_partials[7][warp] = acc7;
    }
  }
  __syncthreads();

  if (warp == 0) {
    const float bval = (lane == 0 && bias != nullptr)
                           ? __half2float(__ldg(bias + n_idx))
                           : 0.0f;
    {
      float v = (lane < kWarps) ? s_partials[0][lane] : 0.0f;
      v = warp_reduce_sum(v);
      if (lane == 0) {
        write_gemv_elem<OutFp32>(c, static_cast<size_t>(n_idx), v, alpha, beta,
                                 bval);
      }
    }
    if constexpr (MaxM >= 2) {
      if (1 < m) {
        float v = (lane < kWarps) ? s_partials[1][lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) {
          write_gemv_elem<OutFp32>(c, static_cast<size_t>(1) * n + n_idx, v,
                                   alpha, beta, bval);
        }
      }
    }
    if constexpr (MaxM >= 3) {
      if (2 < m) {
        float v = (lane < kWarps) ? s_partials[2][lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) {
          write_gemv_elem<OutFp32>(c, static_cast<size_t>(2) * n + n_idx, v,
                                   alpha, beta, bval);
        }
      }
    }
    if constexpr (MaxM >= 4) {
      if (3 < m) {
        float v = (lane < kWarps) ? s_partials[3][lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) {
          write_gemv_elem<OutFp32>(c, static_cast<size_t>(3) * n + n_idx, v,
                                   alpha, beta, bval);
        }
      }
    }
    if constexpr (MaxM >= 5) {
      if (4 < m) {
        float v = (lane < kWarps) ? s_partials[4][lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) {
          write_gemv_elem<OutFp32>(c, static_cast<size_t>(4) * n + n_idx, v,
                                   alpha, beta, bval);
        }
      }
    }
    if constexpr (MaxM >= 6) {
      if (5 < m) {
        float v = (lane < kWarps) ? s_partials[5][lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) {
          write_gemv_elem<OutFp32>(c, static_cast<size_t>(5) * n + n_idx, v,
                                   alpha, beta, bval);
        }
      }
    }
    if constexpr (MaxM >= 7) {
      if (6 < m) {
        float v = (lane < kWarps) ? s_partials[6][lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) {
          write_gemv_elem<OutFp32>(c, static_cast<size_t>(6) * n + n_idx, v,
                                   alpha, beta, bval);
        }
      }
    }
    if constexpr (MaxM >= 8) {
      if (7 < m) {
        float v = (lane < kWarps) ? s_partials[7][lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) {
          write_gemv_elem<OutFp32>(c, static_cast<size_t>(7) * n + n_idx, v,
                                   alpha, beta, bval);
        }
      }
    }
  }
}


template <bool OutFp32>
__global__ __launch_bounds__(128, 8) void fp16_gemv_tiny_nm_sm70_kernel(
    const half* __restrict__ a, const half* __restrict__ b,
    const half* __restrict__ bias, void* __restrict__ c, int m, int n, int k,
    float alpha, float beta) {
  __shared__ float s_warp[4];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int n_idx = blockIdx.x;
  const int m_idx = blockIdx.y;
  if (n_idx >= n || m_idx >= m) {
    return;
  }

  const int k_vec = k >> 3;
  const uint4* b_vec =
      reinterpret_cast<const uint4*>(b + static_cast<size_t>(n_idx) * k);
  const uint4* a_vec =
      reinterpret_cast<const uint4*>(a + static_cast<size_t>(m_idx) * k);

  float acc = 0.0f;
  for (int kv = tid; kv < k_vec; kv += 128) {
    const uint4 wv = __ldg(b_vec + kv);
    const uint4 av = __ldg(a_vec + kv);
    const float2 w01 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
    const float2 w23 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
    const float2 w45 = __half22float2(*reinterpret_cast<const half2*>(&wv.z));
    const float2 w67 = __half22float2(*reinterpret_cast<const half2*>(&wv.w));
    acc +=
        dot8_u4_f32(av, w01.x, w01.y, w23.x, w23.y, w45.x, w45.y, w67.x, w67.y);
  }

  acc = warp_reduce_sum(acc);
  if (lane == 0) {
    s_warp[warp] = acc;
  }
  __syncthreads();

  if (tid == 0) {
    const float tot = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
    const float bval =
        (bias != nullptr) ? __half2float(__ldg(bias + n_idx)) : 0.0f;
    write_gemv_elem<OutFp32>(c, static_cast<size_t>(m_idx) * n + n_idx, tot,
                             alpha, beta, bval);
  }
}

// 2D (N, ceil(M/8)) tiled FP16 GEMV for batched tiny-N decode (e.g. C8 M=40,
// N=24).
template <bool OutFp32>
__global__ __launch_bounds__(256, 4) void fp16_gemv_tiny_nm8_sm70_kernel(
    const half* __restrict__ a, const half* __restrict__ b,
    const half* __restrict__ bias, void* __restrict__ c, int m, int n, int k,
    float alpha, float beta) {
  __shared__ float s_partials[8][8];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int n_idx = blockIdx.x;
  const int m_base = blockIdx.y * 8;
  if (n_idx >= n || m_base >= m) {
    return;
  }

  const int m_rem = min(8, m - m_base);
  const int k_vec = k >> 3;
  const uint4* b_vec =
      reinterpret_cast<const uint4*>(b + static_cast<size_t>(n_idx) * k);
  const uint4* a_vec =
      reinterpret_cast<const uint4*>(a + static_cast<size_t>(m_base) * k);

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

  for (int kv = tid; kv < k_vec; kv += 256) {
    const uint4 wv = __ldg(b_vec + kv);
    const float2 w01 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
    const float2 w23 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
    const float2 w45 = __half22float2(*reinterpret_cast<const half2*>(&wv.z));
    const float2 w67 = __half22float2(*reinterpret_cast<const half2*>(&wv.w));

    acc0 += dot8_u4_f32(__ldg(a_vec + kv), w01.x, w01.y, w23.x, w23.y, w45.x,
                        w45.y, w67.x, w67.y);
    if (1 < m_rem)
      acc1 +=
          dot8_u4_f32(__ldg(a_vec + static_cast<size_t>(1) * k_vec + kv), w01.x,
                      w01.y, w23.x, w23.y, w45.x, w45.y, w67.x, w67.y);
    if (2 < m_rem)
      acc2 +=
          dot8_u4_f32(__ldg(a_vec + static_cast<size_t>(2) * k_vec + kv), w01.x,
                      w01.y, w23.x, w23.y, w45.x, w45.y, w67.x, w67.y);
    if (3 < m_rem)
      acc3 +=
          dot8_u4_f32(__ldg(a_vec + static_cast<size_t>(3) * k_vec + kv), w01.x,
                      w01.y, w23.x, w23.y, w45.x, w45.y, w67.x, w67.y);
    if (4 < m_rem)
      acc4 +=
          dot8_u4_f32(__ldg(a_vec + static_cast<size_t>(4) * k_vec + kv), w01.x,
                      w01.y, w23.x, w23.y, w45.x, w45.y, w67.x, w67.y);
    if (5 < m_rem)
      acc5 +=
          dot8_u4_f32(__ldg(a_vec + static_cast<size_t>(5) * k_vec + kv), w01.x,
                      w01.y, w23.x, w23.y, w45.x, w45.y, w67.x, w67.y);
    if (6 < m_rem)
      acc6 +=
          dot8_u4_f32(__ldg(a_vec + static_cast<size_t>(6) * k_vec + kv), w01.x,
                      w01.y, w23.x, w23.y, w45.x, w45.y, w67.x, w67.y);
    if (7 < m_rem)
      acc7 +=
          dot8_u4_f32(__ldg(a_vec + static_cast<size_t>(7) * k_vec + kv), w01.x,
                      w01.y, w23.x, w23.y, w45.x, w45.y, w67.x, w67.y);
  }

  acc0 = warp_reduce_sum(acc0);
  if (1 < m_rem) acc1 = warp_reduce_sum(acc1);
  if (2 < m_rem) acc2 = warp_reduce_sum(acc2);
  if (3 < m_rem) acc3 = warp_reduce_sum(acc3);
  if (4 < m_rem) acc4 = warp_reduce_sum(acc4);
  if (5 < m_rem) acc5 = warp_reduce_sum(acc5);
  if (6 < m_rem) acc6 = warp_reduce_sum(acc6);
  if (7 < m_rem) acc7 = warp_reduce_sum(acc7);

  if (lane == 0) {
    s_partials[0][warp] = acc0;
    if (1 < m_rem) s_partials[1][warp] = acc1;
    if (2 < m_rem) s_partials[2][warp] = acc2;
    if (3 < m_rem) s_partials[3][warp] = acc3;
    if (4 < m_rem) s_partials[4][warp] = acc4;
    if (5 < m_rem) s_partials[5][warp] = acc5;
    if (6 < m_rem) s_partials[6][warp] = acc6;
    if (7 < m_rem) s_partials[7][warp] = acc7;
  }
  __syncthreads();

  if (tid < m_rem) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      tot += s_partials[tid][w];
    }
    const float bval =
        (bias != nullptr) ? __half2float(__ldg(bias + n_idx)) : 0.0f;
    write_gemv_elem<OutFp32>(c, static_cast<size_t>(m_base + tid) * n + n_idx,
                             tot, alpha, beta, bval);
  }
}

// Volta HMMA884 TensorCore tiny-N batched decode kernel (M=9..256, N<=64, N%8==0,
// K%512==0, e.g. GDN in_proj_ba N=24, K=5120, M=20/40). Splits K across both
// 32 intra-CTA warp-quads and `gridDim.z` CTAs (75 CTAs on 80 SMs at C=8!),
// using dual HMMA accumulators and per-session scratch for deterministic last-CTA
// reduction (zero process-global BSS contention across concurrent Mini-PD sessions,
// lmem == 0!).
template <bool OutFp32>
__global__ __launch_bounds__(256, 4) void fp16_hmma_tiny_n_sm70_kernel(
    const half* __restrict__ a, const half* __restrict__ b,
    const half* __restrict__ bias, void* __restrict__ c,
    float* __restrict__ splitk_partial, unsigned int* __restrict__ splitk_done,
    int m, int n, int k, float alpha, float beta) {
  __shared__ float s_out[8][64];
  __shared__ bool s_is_last;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int kz = static_cast<int>(blockIdx.z);
  const int split_k = static_cast<int>(gridDim.z);
  const int split = (kz << 5) | (warp << 2) | quad;  // 0 .. 32*split_k - 1

  const int n_tile = static_cast<int>(blockIdx.x) * 8;
  const int m_tile = static_cast<int>(blockIdx.y) * 8;
  const int col = n_tile + r;
  const int row = m_tile + r;
  const int groups = k >> 4;
  const int total_splits = split_k << 5;
  const int per_split = groups / total_splits;
  const int g_begin = split * per_split;
  const int g_end = g_begin + per_split;

  const half* b_row = b + static_cast<size_t>(col) * k;
  const half* a_row = (row < m) ? (a + static_cast<size_t>(row) * k) : nullptr;

  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
  float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;

#pragma unroll 2
  for (int g = g_begin; g < g_end; ++g) {
    const uint4 blo = __ldg(reinterpret_cast<const uint4*>(b_row + g * 16));
    const uint4 bhi = __ldg(reinterpret_cast<const uint4*>(b_row + g * 16 + 8));
    uint4 alo = make_uint4(0u, 0u, 0u, 0u);
    uint4 ahi = make_uint4(0u, 0u, 0u, 0u);
    if (a_row != nullptr) {
      alo = __ldg(reinterpret_cast<const uint4*>(a_row + g * 16));
      ahi = __ldg(reinterpret_cast<const uint4*>(a_row + g * 16 + 8));
    }
    fp16_mma_m8n8k4_rc(c0, c1, c2, c3, c4, c5, c6, c7, alo.x, alo.y, blo.x,
                       blo.y);
    fp16_mma_m8n8k4_rc(d0, d1, d2, d3, d4, d5, d6, d7, alo.z, alo.w, blo.z,
                       blo.w);
    fp16_mma_m8n8k4_rc(c0, c1, c2, c3, c4, c5, c6, c7, ahi.x, ahi.y, bhi.x,
                       bhi.y);
    fp16_mma_m8n8k4_rc(d0, d1, d2, d3, d4, d5, d6, d7, ahi.z, ahi.w, bhi.z,
                       bhi.w);
  }
  c0 += d0;
  c1 += d1;
  c2 += d2;
  c3 += d3;
  c4 += d4;
  c5 += d5;
  c6 += d6;
  c7 += d7;

  // Reduce 4 quad splits inside each warp into quad == 0.
  auto reduce4 = [&](float v) -> float {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    return v;
  };
  c0 = reduce4(c0);
  c1 = reduce4(c1);
  c2 = reduce4(c2);
  c3 = reduce4(c3);
  c4 = reduce4(c4);
  c5 = reduce4(c5);
  c6 = reduce4(c6);
  c7 = reduce4(c7);

  if (quad == 0) {
    const int r_e = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int r_o = r_e | 2;
    const int col0 = lane & 2;
    s_out[warp][r_e * 8 + col0 + 0] = c0;
    s_out[warp][r_e * 8 + col0 + 1] = c1;
    s_out[warp][r_o * 8 + col0 + 0] = c2;
    s_out[warp][r_o * 8 + col0 + 1] = c3;
    s_out[warp][r_e * 8 + col0 + 4] = c4;
    s_out[warp][r_e * 8 + col0 + 5] = c5;
    s_out[warp][r_o * 8 + col0 + 4] = c6;
    s_out[warp][r_o * 8 + col0 + 5] = c7;
  }
  __syncthreads();

  if (split_k == 1) {
    if (tid < 64) {
      const int rr = m_tile + (tid >> 3);
      const int cc = n_tile + (tid & 7);
      if (rr < m && cc < n) {
        const float tot =
            ((s_out[0][tid] + s_out[1][tid]) +
             (s_out[2][tid] + s_out[3][tid])) +
            ((s_out[4][tid] + s_out[5][tid]) +
             (s_out[6][tid] + s_out[7][tid]));
        const float bval =
            (bias != nullptr) ? __half2float(__ldg(bias + cc)) : 0.0f;
        write_gemv_elem<OutFp32>(c, static_cast<size_t>(rr) * n + cc, tot,
                                 alpha, beta, bval);
      }
    }
    return;
  }

  const int tile_id =
      static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) +
      static_cast<int>(blockIdx.x);
  if (tid < 64) {
    const float tot =
        ((s_out[0][tid] + s_out[1][tid]) + (s_out[2][tid] + s_out[3][tid])) +
        ((s_out[4][tid] + s_out[5][tid]) + (s_out[6][tid] + s_out[7][tid]));
    splitk_partial[(tile_id * 8 + kz) * 64 + tid] = tot;
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    const unsigned int prev = atomicAdd(&splitk_done[tile_id], 1u);
    s_is_last = (prev == static_cast<unsigned int>(split_k - 1));
    if (s_is_last) {
      splitk_done[tile_id] = 0u;
    }
  }
  __syncthreads();
  if (s_is_last && tid < 64) {
    const int rr = m_tile + (tid >> 3);
    const int cc = n_tile + (tid & 7);
    if (rr < m && cc < n) {
      float acc = 0.0f;
      for (int s = 0; s < split_k; ++s) {
        acc += __ldcg(&splitk_partial[(tile_id * 8 + s) * 64 + tid]);
      }
      const float bval =
          (bias != nullptr) ? __half2float(__ldg(bias + cc)) : 0.0f;
      write_gemv_elem<OutFp32>(c, static_cast<size_t>(rr) * n + cc, acc, alpha,
                               beta, bval);
    }
  }
}

// Coalesced 256B-burst BK=128 (with exact K%128==64 tail), TileN=16, M<=8
// Volta HMMA884 FP32-accum decode/verify kernel (128 threads = 4 warps/CTA)
// with optional deterministic per-session Split-K (`kSplitK`). XOR-swizzled
// SMEM (zero bank conflicts on STS.128 & LDS.128), unioned epilogue (exact
// 12,288 B -> 6-8 CTAs/SM = 24-32 warps/SM w/ MaxShared), stack=0B, lmem=0B.
template <bool kSplitK>
__global__ __launch_bounds__(128, 4) void fp16_bk128_n16_m8_splitk_kernel(
    const half* __restrict__ a, const half* __restrict__ b,
    half* __restrict__ c, float* __restrict__ splitk_partial,
    unsigned int* __restrict__ splitk_done, int m, int n, int k, float alpha,
    float beta) {
  // 12,288 B (768 uint4): [0..255] sb0, [256..511] sb1, [512..639] sa0,
  // [640..767] sa1. Epilogue aliases sred[4][8][16] at [0..127] and
  // s_last_flag at [128] after __syncthreads().
  __shared__ __align__(16) uint4 smem_u4[768];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int tile = static_cast<int>(blockIdx.x);
  const int kz = kSplitK ? static_cast<int>(blockIdx.z) : 0;
  const int split_k = kSplitK ? static_cast<int>(gridDim.z) : 1;

  const int total_128 = k >> 7;
  const int st_begin = kSplitK ? ((total_128 * kz) / split_k) : 0;
  const int st_end = kSplitK ? ((total_128 * (kz + 1)) / split_k) : total_128;
  const int n_steps = st_end - st_begin;
  const bool do_tail64 = ((k & 64) != 0) && (!kSplitK || (kz == split_k - 1));

  const int b_r0 = tid >> 4;
  const int b_u4 = tid & 15;
  const int b_c8 = b_u4 << 3;
  const int wr_b0 = (b_r0 << 4) | (b_u4 ^ b_r0);
  const int wr_b1 = 128 + (wr_b0 ^ 4);

  const int quad = (lane >> 2) & 3;
  const int n_half = quad & 1;
  const int q_split = quad >> 1;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int col = (n_half << 3) | r;
  const int col_swz = r ^ (n_half << 2);
  const int kw_u4 = ((warp << 1) | q_split) << 1;
  const int rd_b0 = (col << 4) | (kw_u4 ^ col_swz);
  const int rd_a0 = (r << 4) | (kw_u4 ^ r);

  const size_t k_start = static_cast<size_t>(st_begin) * 128 + b_c8;
  const half* b_ptr0 = b + static_cast<size_t>(tile * 16 + b_r0) * k + k_start;
  const half* b_ptr1 = b_ptr0 + static_cast<size_t>(8) * k;
  const half* a_ptr =
      (b_r0 < m) ? (a + static_cast<size_t>(b_r0) * k + k_start) : nullptr;

  if (a_ptr == nullptr) {
    smem_u4[512 + wr_b0] = make_uint4(0u, 0u, 0u, 0u);
    smem_u4[640 + wr_b0] = make_uint4(0u, 0u, 0u, 0u);
  }
  if (n_steps > 0) {
    smem_u4[wr_b0] = __ldcs(reinterpret_cast<const uint4*>(b_ptr0));
    smem_u4[wr_b1] = __ldcs(reinterpret_cast<const uint4*>(b_ptr1));
    if (a_ptr != nullptr) {
      smem_u4[512 + wr_b0] = __ldg(reinterpret_cast<const uint4*>(a_ptr));
    }
  }
  __syncthreads();

  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
  float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
  int sb_cur = 0;
  int sa_cur = 512;

  for (int st = 1; st < n_steps; ++st) {
    b_ptr0 += 128;
    b_ptr1 += 128;
    const uint4 nb0 = __ldcs(reinterpret_cast<const uint4*>(b_ptr0));
    const uint4 nb1 = __ldcs(reinterpret_cast<const uint4*>(b_ptr1));
    uint4 na = make_uint4(0u, 0u, 0u, 0u);
    if (a_ptr != nullptr) {
      a_ptr += 128;
      na = __ldg(reinterpret_cast<const uint4*>(a_ptr));
    }
    hmma_k16_smem_step(smem_u4, sb_cur, sa_cur, rd_b0, rd_a0, c0, c1, c2, c3,
                       c4, c5, c6, c7);
    const int sb_nxt = sb_cur ^ 256;
    const int sa_nxt = sa_cur ^ 128;
    smem_u4[sb_nxt + wr_b0] = nb0;
    smem_u4[sb_nxt + wr_b1] = nb1;
    if (a_ptr != nullptr) {
      smem_u4[sa_nxt + wr_b0] = na;
    }
    __syncthreads();
    sb_cur = sb_nxt;
    sa_cur = sa_nxt;
  }

  if (n_steps > 0) {
    hmma_k16_smem_step(smem_u4, sb_cur, sa_cur, rd_b0, rd_a0, c0, c1, c2, c3,
                       c4, c5, c6, c7);
  }

  if (do_tail64) {
    const int sb_t = sb_cur ^ 256;
    const int sa_t = sa_cur ^ 128;
    const size_t tail_step = (n_steps > 0) ? 128u : 0u;
    if (b_u4 < 8) {
      smem_u4[sb_t + wr_b0] =
          __ldcs(reinterpret_cast<const uint4*>(b_ptr0 + tail_step));
      smem_u4[sb_t + wr_b1] =
          __ldcs(reinterpret_cast<const uint4*>(b_ptr1 + tail_step));
      if (a_ptr != nullptr) {
        smem_u4[sa_t + wr_b0] =
            __ldg(reinterpret_cast<const uint4*>(a_ptr + tail_step));
      }
    }
    __syncthreads();
    if (warp < 2) {
      hmma_k16_smem_step(smem_u4, sb_t, sa_t, rd_b0, rd_a0, c0, c1, c2, c3, c4,
                         c5, c6, c7);
    }
  }

  c0 += __shfl_xor_sync(0xFFFFFFFFu, c0, 8);
  c1 += __shfl_xor_sync(0xFFFFFFFFu, c1, 8);
  c2 += __shfl_xor_sync(0xFFFFFFFFu, c2, 8);
  c3 += __shfl_xor_sync(0xFFFFFFFFu, c3, 8);
  c4 += __shfl_xor_sync(0xFFFFFFFFu, c4, 8);
  c5 += __shfl_xor_sync(0xFFFFFFFFu, c5, 8);
  c6 += __shfl_xor_sync(0xFFFFFFFFu, c6, 8);
  c7 += __shfl_xor_sync(0xFFFFFFFFu, c7, 8);

  __syncthreads();
  auto sred = reinterpret_cast<float (*)[8][16]>(smem_u4);
  if (q_split == 0) {
    const int r_e = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int r_o = r_e | 2;
    const int col0 = (n_half << 3) | (lane & 2);
    sred[warp][r_e][col0 + 0] = c0;
    sred[warp][r_e][col0 + 1] = c1;
    sred[warp][r_o][col0 + 0] = c2;
    sred[warp][r_o][col0 + 1] = c3;
    sred[warp][r_e][col0 + 4] = c4;
    sred[warp][r_e][col0 + 5] = c5;
    sred[warp][r_o][col0 + 4] = c6;
    sred[warp][r_o][col0 + 5] = c7;
  }
  __syncthreads();

  const int elems = m * 16;
  if constexpr (!kSplitK) {
    if (tid < elems) {
      const int rr = tid >> 4;
      const int cc = tid & 15;
      const float sum = (sred[0][rr][cc] + sred[1][rr][cc]) +
                        (sred[2][rr][cc] + sred[3][rr][cc]);
      const size_t out_idx =
          static_cast<size_t>(rr) * n + static_cast<size_t>(tile) * 16 + cc;
      float val = sum * alpha;
      if (beta != 0.0f) {
        val = fmaf(beta, __half2float(c[out_idx]), val);
      }
      c[out_idx] = __float2half_rn(val);
    }
  } else {
    unsigned int* s_last_flag = reinterpret_cast<unsigned int*>(smem_u4 + 128);
    const size_t tile_base = static_cast<size_t>(tile) *
                             static_cast<size_t>(split_k) *
                             static_cast<size_t>(elems);
    if (tid < elems) {
      const int rr = tid >> 4;
      const int cc = tid & 15;
      const float sum = (sred[0][rr][cc] + sred[1][rr][cc]) +
                        (sred[2][rr][cc] + sred[3][rr][cc]);
      splitk_partial[tile_base + static_cast<size_t>(kz) * elems + tid] = sum;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      const unsigned int prev = atomicAdd(&splitk_done[tile], 1u);
      const bool is_last = (prev == static_cast<unsigned int>(split_k - 1));
      *s_last_flag = is_last ? 1u : 0u;
      if (is_last) {
        splitk_done[tile] = 0u;
      }
    }
    __syncthreads();
    if (*s_last_flag != 0u && tid < elems) {
      float tot = 0.0f;
      for (int s = 0; s < split_k; ++s) {
        tot += __ldcg(
            &splitk_partial[tile_base + static_cast<size_t>(s) * elems + tid]);
      }
      const int rr = tid >> 4;
      const int cc = tid & 15;
      const size_t out_idx =
          static_cast<size_t>(rr) * n + static_cast<size_t>(tile) * 16 + cc;
      float val = tot * alpha;
      if (beta != 0.0f) {
        val = fmaf(beta, __half2float(c[out_idx]), val);
      }
      c[out_idx] = __float2half_rn(val);
    }
  }
}

int choose_hmma_split_k(int tiles, int num_k_steps, int m, int tile_n,
                        int target_ctas, int min_steps, const float* partial,
                        const unsigned int* done) {
  if (partial == nullptr || done == nullptr || tiles <= 0 ||
      static_cast<size_t>(tiles) > onecat::detail::kFp16TinyNDoneElems ||
      num_k_steps < min_steps * 2) {
    return 1;
  }
  const size_t elems_per_tile = static_cast<size_t>(m) * tile_n;
  const int max_sk_scratch = static_cast<int>(
      onecat::detail::kFp16TinyNPartialElems /
      (static_cast<size_t>(tiles) * elems_per_tile));
  const int max_sk_k = num_k_steps / min_steps;
  const int max_sk_cta = std::max(1, target_ctas / tiles);
  const int cap = std::min(max_sk_scratch, std::min(max_sk_k, max_sk_cta));
  if (cap < 2) {
    return 1;
  }
  auto score = [&](int sk) -> int {
    const int ctas = tiles * sk;
    const int waves = ceil_div(ctas, 80);
    const int steps = ceil_div(num_k_steps, sk);
    const int base = waves * steps * 16;
    const int split_pen = (sk > 1) ? (8 + sk * 2) : 0;
    const int under_pen = (ctas < 80) ? ((80 - ctas) * 4) : 0;
    const int occ_bonus = (ctas >= 160) ? -4 : 0;
    return base + split_pen + under_pen + occ_bonus;
  };
  int best_sk = 1;
  int best_score = score(1);
  for (int cand = 2; cand <= cap; ++cand) {
    const int sc = score(cand);
    if (sc < best_score) {
      best_score = sc;
      best_sk = cand;
    }
  }
  return best_sk;
}

OnecatStatus launch_fp16_hmma_m8_decode(OnecatSession sess,
                                        const OnecatGemmFp16Desc* desc,
                                        cudaStream_t stream) {
  const auto* a = static_cast<const half*>(desc->a);
  const auto* b = static_cast<const half*>(desc->b);
  auto* c = static_cast<half*>(desc->c);
  float* partial = nullptr;
  unsigned int* done = nullptr;
  onecat::detail::unwrap_fp16_tiny_n_scratch(sess, &partial, &done);

  // Very wide N >= 16384 (e.g. lm_head): BK=128 TileN=32 halves A L2 traffic.
  if (desc->n >= 16384) {
    return launch_fp16_bk64_n32_m8_splitk(a, b, c, partial, done, desc->m,
                                          desc->n, desc->k, 1, desc->alpha,
                                          desc->beta, stream);
  }

  // Medium-wide N in (1024, 2048] (e.g. DSA wqkv_idx N=1696 -> 53 tiles <= 64):
  // BK=128 TileN=32 + wave-balanced Split-K>=3 fills 2-3x80 SM waves.
  if (desc->n > 1024 && desc->n <= 2048) {
    const int tiles32 = desc->n >> 5;
    const int sk32 = choose_hmma_split_k(tiles32, desc->k >> 7, desc->m, 32,
                                         240, 3, partial, done);
    if (sk32 >= 3) {
      return launch_fp16_bk64_n32_m8_splitk(a, b, c, partial, done, desc->m,
                                            desc->n, desc->k, sk32, desc->alpha,
                                            desc->beta, stream);
    }
  }

  // Primary HMMA884 path: TileN=16, BK=128 (128 threads / 4 warps, 256B
  // coalesced bursts, exact K%128==64 tail, stack=0B) + wave-balanced Split-K
  // for N<=1024.
  const int tiles16 = desc->n >> 4;
  int sk16 = 1;
  if (desc->n <= 1024) {
    const int total_128 = desc->k >> 7;
    const int min_steps = (total_128 >= 12) ? 3 : 2;
    sk16 = choose_hmma_split_k(tiles16, total_128, desc->m, 16, 320, min_steps,
                               partial, done);
  }
  if (sk16 <= 1) {
    static std::atomic<uint32_t> n16_carve_f{0u};
    ensure_max_shared_carveout(n16_carve_f,
                               fp16_bk128_n16_m8_splitk_kernel<false>);
    fp16_bk128_n16_m8_splitk_kernel<false>
        <<<static_cast<unsigned int>(tiles16), 128, 0, stream>>>(
            a, b, c, nullptr, nullptr, desc->m, desc->n, desc->k, desc->alpha,
            desc->beta);
    return check_kernel_launch("fp16_bk128_n16_m8_splitk_kernel<false>");
  }
  static std::atomic<uint32_t> n16_carve_t{0u};
  ensure_max_shared_carveout(n16_carve_t,
                             fp16_bk128_n16_m8_splitk_kernel<true>);
  const dim3 grid(static_cast<unsigned int>(tiles16), 1u,
                  static_cast<unsigned int>(sk16));
  fp16_bk128_n16_m8_splitk_kernel<true><<<grid, 128, 0, stream>>>(
      a, b, c, partial, done, desc->m, desc->n, desc->k, desc->alpha,
      desc->beta);
  return check_kernel_launch("fp16_bk128_n16_m8_splitk_kernel<true>");
}

template <bool OutFp32>
void launch_skinny_gemv(const OnecatGemmFp16Desc* desc, cudaStream_t stream) {
  const auto* a = static_cast<const half*>(desc->a);
  const auto* b = static_cast<const half*>(desc->b);
  const auto* bias = static_cast<const half*>(desc->bias);

  if (desc->n <= 128 && desc->k >= 1024) {
    if (desc->m >= 2 && desc->n <= 64 && (desc->m * desc->n) >= 48) {
      const dim3 grid(static_cast<unsigned int>(desc->n),
                      static_cast<unsigned int>(desc->m));
      fp16_gemv_tiny_nm_sm70_kernel<OutFp32>
          <<<grid, 128, 0, stream>>>(a, b, bias, desc->c, desc->m, desc->n,
                                     desc->k, desc->alpha, desc->beta);
      return;
    }
    const bool use_16w = (desc->n <= 64 && desc->k >= 2048);
    const int blocks = desc->n;
    if (use_16w) {
      if (desc->m == 1) {
        fp16_gemv_tiny_n_sm70_kernel<1, 16, OutFp32>
            <<<blocks, 512, 0, stream>>>(a, b, bias, desc->c, desc->m, desc->n,
                                         desc->k, desc->alpha, desc->beta);
      } else if (desc->m <= 4) {
        fp16_gemv_tiny_n_sm70_kernel<4, 16, OutFp32>
            <<<blocks, 512, 0, stream>>>(a, b, bias, desc->c, desc->m, desc->n,
                                         desc->k, desc->alpha, desc->beta);
      } else {
        fp16_gemv_tiny_n_sm70_kernel<8, 16, OutFp32>
            <<<blocks, 512, 0, stream>>>(a, b, bias, desc->c, desc->m, desc->n,
                                         desc->k, desc->alpha, desc->beta);
      }
    } else {
      if (desc->m == 1) {
        fp16_gemv_tiny_n_sm70_kernel<1, 8, OutFp32>
            <<<blocks, 256, 0, stream>>>(a, b, bias, desc->c, desc->m, desc->n,
                                         desc->k, desc->alpha, desc->beta);
      } else if (desc->m <= 4) {
        fp16_gemv_tiny_n_sm70_kernel<4, 8, OutFp32>
            <<<blocks, 256, 0, stream>>>(a, b, bias, desc->c, desc->m, desc->n,
                                         desc->k, desc->alpha, desc->beta);
      } else {
        fp16_gemv_tiny_n_sm70_kernel<8, 8, OutFp32>
            <<<blocks, 256, 0, stream>>>(a, b, bias, desc->c, desc->m, desc->n,
                                         desc->k, desc->alpha, desc->beta);
      }
    }
    return;
  }

  // Medium-small N (129..1024, e.g. down_proj N=192, wq_b N=512, q/k/v
  // N=768/1024) at M==1: 4 warps/row gives 4x higher warp occupancy
  // (9.6-51.2 warps/SM on V100) with 4-way weight prefetch.
  if (desc->m == 1 && desc->n <= 1024 && desc->k >= 1024) {
    fp16_gemv_tiny_n_sm70_kernel<1, 4, OutFp32>
        <<<desc->n, 128, 0, stream>>>(a, b, bias, desc->c, desc->m, desc->n,
                                      desc->k, desc->alpha, desc->beta);
    return;
  }

  const int threads = (desc->n < 512) ? 32 : ((desc->n <= 1024) ? 64 : 128);
  const int warps = threads >> 5;
  const int blocks = ceil_div(desc->n, warps);
  if (desc->m == 1) {
    fp16_gemv_skinny_sm70_kernel<1, OutFp32>
        <<<blocks, threads, 0, stream>>>(a, b, bias, desc->c, desc->m, desc->n,
                                         desc->k, desc->alpha, desc->beta);
  } else if (desc->m <= 4) {
    fp16_gemv_skinny_sm70_kernel<4, OutFp32>
        <<<blocks, threads, 0, stream>>>(a, b, bias, desc->c, desc->m, desc->n,
                                         desc->k, desc->alpha, desc->beta);
  } else {
    fp16_gemv_skinny_sm70_kernel<8, OutFp32>
        <<<blocks, threads, 0, stream>>>(a, b, bias, desc->c, desc->m, desc->n,
                                         desc->k, desc->alpha, desc->beta);
  }
}


}  // namespace

namespace onecat::sm70::fp16_detail {

OnecatStatus try_launch_fp16_decode(OnecatSession sess,
                                    const OnecatGemmFp16Desc* desc,
                                    cudaStream_t cu_stream, bool* handled) {
  *handled = false;
  // Fast warp-cooperative vectorized SM70 GEMV for skinny decode (M <= 4,
  // tiny-N, short-K, or very wide vocab N > 4096). For M in 5..8 with
  // 256 <= N <= 4096 && K >= 1024 (e.g. DeepSeek-V4.1 C2 compressor 512x5120
  // at M=6), Volta TensorCore cublasGemmEx is 3-4x faster (10 us vs 31-40 us).
  const bool aligned16 = ((reinterpret_cast<uintptr_t>(desc->a) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(desc->b) & 15u) == 0u);

  // Volta HMMA884 TensorCore decode/verify fast path for 2 <= M <= 8
  // (exact FP32 accumulation, bank-free swizzled SMEM + deterministic Split-K).
  // Replaces compute-bound SIMT dot8_u4_f32 (313-570 GB/s -> 770-850 GB/s).
  if (desc->m >= 2 && desc->m <= 8 && !desc->out_fp32 &&
      desc->bias == nullptr && (desc->beta == 0.0f || desc->beta == 1.0f) &&
      (desc->n & 31) == 0 && (desc->k & 63) == 0 && desc->n >= 512 &&
      (desc->k >= 512 || (desc->k >= 192 && desc->n >= 2048)) && aligned16) {
    *handled = true;
    return launch_fp16_hmma_m8_decode(sess, desc, cu_stream);
  }

  const bool use_skinny =
      desc->m <= 8 &&
      (desc->m <= 4 || desc->n < 256 || desc->n > 4096 || desc->k < 1024);
  if (use_skinny && (desc->k & 7) == 0 && aligned16) {
    if (desc->out_fp32) {
      launch_skinny_gemv<true>(desc, cu_stream);
    } else {
      launch_skinny_gemv<false>(desc, cu_stream);
    }
    *handled = true;
    return check_kernel_launch("fp16_gemv_skinny_sm70_kernel");
  }

  // Batched tiny-N decode & prefill (e.g. GDN in_proj_ba N=16/24 K=2048/5120,
  // HC inject N=4 K=8192, shared gate N=1 K=2048): Volta HMMA884 when
  // N%8==0 && K%512==0 (split_k=1 for M>256 so zero scratch & 0-bit row
  // invariance across all prefill chunk sizes), else scalar FP32 GEMV for
  // decode (M<=256) and ultra-tiny N<=16 prefill (avoids cublasGemmEx INPLACE
  // FP16 split-K drift on N<64).
  if (desc->m > 8 && desc->m <= 65536 && desc->n <= 64 && desc->k >= 1024 &&
      (desc->k & 7) == 0 && aligned16) {
    if ((desc->n & 7) == 0 && (desc->k & 511) == 0) {
      float* tiny_partial = nullptr;
      unsigned int* tiny_done = nullptr;
      if (desc->m <= 256) {
        onecat::detail::unwrap_fp16_tiny_n_scratch(sess, &tiny_partial,
                                                   &tiny_done);
      }
      const int nx = desc->n >> 3;
      const int ny = ceil_div(desc->m, 8);
      const int base_tiles = nx * ny;
      const int groups = desc->k >> 4;
      int split_k = 1;
      if (desc->m <= 256 && tiny_partial != nullptr && tiny_done != nullptr &&
          base_tiles > 0 && base_tiles <= 64) {
        const int want = std::min<int>(8, std::max<int>(1, 80 / base_tiles));
        for (int cand = want; cand >= 2; --cand) {
          if ((groups % (cand * 32)) == 0) {
            split_k = cand;
            break;
          }
        }
      }
      const dim3 grid(static_cast<unsigned int>(nx),
                      static_cast<unsigned int>(ny),
                      static_cast<unsigned int>(split_k));
      if (desc->out_fp32) {
        fp16_hmma_tiny_n_sm70_kernel<true><<<grid, 256, 0, cu_stream>>>(
            static_cast<const half*>(desc->a),
            static_cast<const half*>(desc->b),
            static_cast<const half*>(desc->bias), desc->c, tiny_partial,
            tiny_done, desc->m, desc->n, desc->k, desc->alpha, desc->beta);
      } else {
        fp16_hmma_tiny_n_sm70_kernel<false><<<grid, 256, 0, cu_stream>>>(
            static_cast<const half*>(desc->a),
            static_cast<const half*>(desc->b),
            static_cast<const half*>(desc->bias), desc->c, tiny_partial,
            tiny_done, desc->m, desc->n, desc->k, desc->alpha, desc->beta);
      }
      *handled = true;
      return check_kernel_launch("fp16_hmma_tiny_n_sm70_kernel");
    }
    if (desc->m <= 256 || desc->n <= 16) {
      const dim3 grid(static_cast<unsigned int>(desc->n),
                      static_cast<unsigned int>(ceil_div(desc->m, 8)));
      if (desc->out_fp32) {
        fp16_gemv_tiny_nm8_sm70_kernel<true><<<grid, 256, 0, cu_stream>>>(
            static_cast<const half*>(desc->a),
            static_cast<const half*>(desc->b),
            static_cast<const half*>(desc->bias), desc->c, desc->m, desc->n,
            desc->k, desc->alpha, desc->beta);
      } else {
        fp16_gemv_tiny_nm8_sm70_kernel<false><<<grid, 256, 0, cu_stream>>>(
            static_cast<const half*>(desc->a),
            static_cast<const half*>(desc->b),
            static_cast<const half*>(desc->bias), desc->c, desc->m, desc->n,
            desc->k, desc->alpha, desc->beta);
      }
      *handled = true;
      return check_kernel_launch("fp16_gemv_tiny_nm8_sm70_kernel");
    }
  }
  return ONECAT_OK;
}

}  // namespace onecat::sm70::fp16_detail
