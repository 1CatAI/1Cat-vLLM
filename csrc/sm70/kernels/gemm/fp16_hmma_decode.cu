// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 FP16 Skinny GEMV & Tiny-N HMMA884 Decode Kernels (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "fp16_gemm_common.cuh"

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::warp_reduce_sum;
using onecat::sm70::fp16_detail::dot8_u4_f32;
using onecat::sm70::fp16_detail::write_gemv_elem;

// Warp-cooperative vectorized float4 (8xFP16) skinny GEMV for M <= 8.
// Reads each weight row ONCE across all M tokens with 512B coalesced warp
// loads. Explicit scalar accumulators guarantee zero local memory spill (lmem
// == 0).
template <int MaxM, bool OutFp32>
__global__ __launch_bounds__(128, 4) void fp16_gemv_skinny_sm70_kernel(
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
                        w01.x, w01.y, w23.x, w23.y, w45.x, w45.y, w67.x, w67.y);
      }
    }
    if constexpr (MaxM >= 3) {
      if (2 < m) {
        acc2 +=
            dot8_u4_f32(__ldg(a_vec + static_cast<size_t>(2) * k_vec + kv),
                        w01.x, w01.y, w23.x, w23.y, w45.x, w45.y, w67.x, w67.y);
      }
    }
    if constexpr (MaxM >= 4) {
      if (3 < m) {
        acc3 +=
            dot8_u4_f32(__ldg(a_vec + static_cast<size_t>(3) * k_vec + kv),
                        w01.x, w01.y, w23.x, w23.y, w45.x, w45.y, w67.x, w67.y);
      }
    }
    if constexpr (MaxM >= 5) {
      if (4 < m) {
        acc4 +=
            dot8_u4_f32(__ldg(a_vec + static_cast<size_t>(4) * k_vec + kv),
                        w01.x, w01.y, w23.x, w23.y, w45.x, w45.y, w67.x, w67.y);
      }
    }
    if constexpr (MaxM >= 6) {
      if (5 < m) {
        acc5 +=
            dot8_u4_f32(__ldg(a_vec + static_cast<size_t>(5) * k_vec + kv),
                        w01.x, w01.y, w23.x, w23.y, w45.x, w45.y, w67.x, w67.y);
      }
    }
    if constexpr (MaxM >= 7) {
      if (6 < m) {
        acc6 +=
            dot8_u4_f32(__ldg(a_vec + static_cast<size_t>(6) * k_vec + kv),
                        w01.x, w01.y, w23.x, w23.y, w45.x, w45.y, w67.x, w67.y);
      }
    }
    if constexpr (MaxM >= 8) {
      if (7 < m) {
        acc7 +=
            dot8_u4_f32(__ldg(a_vec + static_cast<size_t>(7) * k_vec + kv),
                        w01.x, w01.y, w23.x, w23.y, w45.x, w45.y, w67.x, w67.y);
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
    (kWarps <= 8
         ? 4
         : 2)) void fp16_gemv_tiny_n_sm70_kernel(const half* __restrict__ a,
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
                        w01.x, w01.y, w23.x, w23.y, w45.x, w45.y, w67.x, w67.y);
      }
    }
    if constexpr (MaxM >= 3) {
      if (2 < m) {
        acc2 +=
            dot8_u4_f32(__ldg(a_vec + static_cast<size_t>(2) * k_vec + kv),
                        w01.x, w01.y, w23.x, w23.y, w45.x, w45.y, w67.x, w67.y);
      }
    }
    if constexpr (MaxM >= 4) {
      if (3 < m) {
        acc3 +=
            dot8_u4_f32(__ldg(a_vec + static_cast<size_t>(3) * k_vec + kv),
                        w01.x, w01.y, w23.x, w23.y, w45.x, w45.y, w67.x, w67.y);
      }
    }
    if constexpr (MaxM >= 5) {
      if (4 < m) {
        acc4 +=
            dot8_u4_f32(__ldg(a_vec + static_cast<size_t>(4) * k_vec + kv),
                        w01.x, w01.y, w23.x, w23.y, w45.x, w45.y, w67.x, w67.y);
      }
    }
    if constexpr (MaxM >= 6) {
      if (5 < m) {
        acc5 +=
            dot8_u4_f32(__ldg(a_vec + static_cast<size_t>(5) * k_vec + kv),
                        w01.x, w01.y, w23.x, w23.y, w45.x, w45.y, w67.x, w67.y);
      }
    }
    if constexpr (MaxM >= 7) {
      if (6 < m) {
        acc6 +=
            dot8_u4_f32(__ldg(a_vec + static_cast<size_t>(6) * k_vec + kv),
                        w01.x, w01.y, w23.x, w23.y, w45.x, w45.y, w67.x, w67.y);
      }
    }
    if constexpr (MaxM >= 8) {
      if (7 < m) {
        acc7 +=
            dot8_u4_f32(__ldg(a_vec + static_cast<size_t>(7) * k_vec + kv),
                        w01.x, w01.y, w23.x, w23.y, w45.x, w45.y, w67.x, w67.y);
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

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
__device__ __forceinline__ void fp16_mma_m8n8k4_rc(
    float& c0, float& c1, float& c2, float& c3, float& c4, float& c5, float& c6,
    float& c7, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3), "+f"(c4), "+f"(c5), "+f"(c6),
        "+f"(c7)
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
#else
__device__ __forceinline__ void fp16_mma_m8n8k4_rc(float&, float&, float&,
                                                   float&, float&, float&,
                                                   float&, float&, uint32_t,
                                                   uint32_t, uint32_t,
                                                   uint32_t) {}
#endif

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

  const int threads = (desc->n < 512) ? 32 : 128;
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
