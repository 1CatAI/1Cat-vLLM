// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Signed-INT8 QPN8 Quant-Pack & K=2048 HMMA884 GEMM (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "dense_tiled_hmma.cuh"
#include "fp8_gemm_common.cuh"

namespace {

using onecat::sm70::check_kernel_launch;
using onecat::sm70::fp8_detail::int8x8_to_u32x4_fast;
using onecat::sm70::fp8_detail::launch_int8_qpn8_k2560;
using onecat::sm70::fp8_detail::launch_int8_qpn8_non2048;
using onecat::sm70::fp8_detail::PackConcatPod;
using onecat::sm70::fp8_detail::qpn8_store_elem;
using onecat::sm70::fp8_detail::SplitOutPod;

// ============================================================================
// 5. K=128 Per-Row Signed-INT8 QPN8 Quant-Pack & 1<=M<=64 HMMA884 GEMM
//    Absorbed from v1.6.1 csrc/sm70_turbomind/ops/fp8_qpn8_sm70.cu.
//    - 47 dB SQNR (cos > 0.99998 vs FP16), 1 byte/param (2x less HBM2!)
//    - Covers M=1..64, N%32==0, K%128==0, 1..5 split outputs, fused FP16 b/a
//    - Zero atomics, zero extra workspace, LOCAL == 0, STACK == 0, regs <= 128
// ============================================================================

__global__ __launch_bounds__(128, 8) void int8_qpn8_quant_pack_concat_kernel(
    PackConcatPod pod, uint8_t* __restrict__ dst_codes,
    half* __restrict__ dst_scales_f16, int total_n, int k) {
  __shared__ float s_wmax[4];
  __shared__ __align__(16) uint8_t s_q[128];

  const int g_row = static_cast<int>(blockIdx.x);
  const int kb = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);  // 0..127
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (g_row >= total_n) return;

  const half* src_ptr = nullptr;
  int local_row = 0;
  if (g_row < pod.e0) {
    src_ptr = pod.s0;
    local_row = g_row;
  } else if (pod.num_srcs > 1 && g_row < pod.e1) {
    src_ptr = pod.s1;
    local_row = g_row - pod.e0;
  } else if (pod.num_srcs > 2 && g_row < pod.e2) {
    src_ptr = pod.s2;
    local_row = g_row - pod.e1;
  } else if (pod.num_srcs > 3 && g_row < pod.e3) {
    src_ptr = pod.s3;
    local_row = g_row - pod.e2;
  } else if (pod.num_srcs > 4) {
    src_ptr = pod.s4;
    local_row = g_row - pod.e3;
  }

  const float v = (src_ptr != nullptr)
                      ? __half2float(__ldg(
                            src_ptr + static_cast<size_t>(local_row) * k +
                            kb * 128 + tid))
                      : 0.0f;
  float amax = fabsf(v);
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
  }
  if (lane == 0) s_wmax[warp] = amax;
  __syncthreads();

  float gmax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
  const float scale = gmax / 127.0f;
  const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
  if (tid == 0) {
    const float sc128 =
        isfinite(scale) ? fminf(fmaxf(scale * 128.0f, -65504.0f), 65504.0f)
                        : 0.0f;
    dst_scales_f16[static_cast<size_t>(kb) * total_n + g_row] =
        __float2half_rn(sc128);
  }

  int qi = __float2int_rn(v * inv_scale);
  if (qi < -127) qi = -127;
  if (qi > 127) qi = 127;
  const int grp_in_kb = tid >> 4;
  const int lk = tid & 15;
  const int pk = (lk & 8) + ((lk & 7) >> 1) + ((lk & 1) << 2);
  s_q[grp_in_kb * 16 + pk] = static_cast<uint8_t>(qi + 128);
  __syncthreads();

  if (tid < 8) {
    const int tile = g_row >> 5;
    const int c = g_row & 31;
    const int q_lane = (c & 3) | (((c >> 3) & 3) << 2) | (((c >> 2) & 1) << 4);
    const int groups_k16 = k >> 4;
    const int g16 = kb * 8 + tid;
    reinterpret_cast<uint4*>(dst_codes)
        [(static_cast<size_t>(tile) * groups_k16 + g16) * 32 + q_lane] =
            reinterpret_cast<const uint4*>(s_q)[tid];
  }
}

// Fast exact K=2048 M<=8 kernel specialized for 1 or 2 outputs with alpha=1.0
// (zero SplitOutPod 80B param overhead -> exact v1.6.1 10.96 us speed!).
template <bool FusedBA, bool Split2>
__global__ __launch_bounds__(256, 5) void int8_qpn8_tile16_k2048_m8_fast2_kernel(
    const uint8_t* __restrict__ codes, const half* __restrict__ group_scales,
    const half* __restrict__ input, half* __restrict__ output,
    half* __restrict__ out1, const half* __restrict__ ba_weight,
    half* __restrict__ b_output, half* __restrict__ a_output, int ba_n,
    int out0_n, int n, int m) {
  constexpr int kK = 2048;
  alignas(16) __shared__ float partials[16][8 * 17];
  __shared__ float s_rg_sc[16][16];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int qpn_ctas = n >> 4;

  if constexpr (FusedBA) {
    if (static_cast<int>(blockIdx.x) >= qpn_ctas) {
      const int ba_cta = static_cast<int>(blockIdx.x) - qpn_ctas;
      const int r0 = ba_cta * 2;
      const int r1 = r0 + 1;
      constexpr int n_u4 = kK >> 3;
      uint4* s_w4 = reinterpret_cast<uint4*>(&partials[0][0]);
      if (r0 < ba_n) {
        s_w4[threadIdx.x] =
            __ldg(reinterpret_cast<const uint4*>(
                      ba_weight + static_cast<size_t>(r0) * kK) +
                  threadIdx.x);
      }
      if (r1 < ba_n) {
        s_w4[256 + threadIdx.x] =
            __ldg(reinterpret_cast<const uint4*>(
                      ba_weight + static_cast<size_t>(r1) * kK) +
                  threadIdx.x);
      }
      __syncthreads();
      if (warp < m && r0 < ba_n) {
        const uint4* x_u4 = reinterpret_cast<const uint4*>(
            input + static_cast<size_t>(warp) * kK);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
#pragma unroll 4
        for (int idx = lane; idx < n_u4; idx += 32) {
          const uint4 x4 = __ldg(x_u4 + idx);
          const float2 xf0 =
              __half22float2(*reinterpret_cast<const half2*>(&x4.x));
          const float2 xf1 =
              __half22float2(*reinterpret_cast<const half2*>(&x4.y));
          const float2 xf2 =
              __half22float2(*reinterpret_cast<const half2*>(&x4.z));
          const float2 xf3 =
              __half22float2(*reinterpret_cast<const half2*>(&x4.w));
          const uint4 w4a = s_w4[idx];
          const float2 w00 =
              __half22float2(*reinterpret_cast<const half2*>(&w4a.x));
          const float2 w01 =
              __half22float2(*reinterpret_cast<const half2*>(&w4a.y));
          const float2 w02 =
              __half22float2(*reinterpret_cast<const half2*>(&w4a.z));
          const float2 w03 =
              __half22float2(*reinterpret_cast<const half2*>(&w4a.w));
          acc0 = fmaf(xf0.x, w00.x, acc0);
          acc0 = fmaf(xf0.y, w00.y, acc0);
          acc0 = fmaf(xf1.x, w01.x, acc0);
          acc0 = fmaf(xf1.y, w01.y, acc0);
          acc0 = fmaf(xf2.x, w02.x, acc0);
          acc0 = fmaf(xf2.y, w02.y, acc0);
          acc0 = fmaf(xf3.x, w03.x, acc0);
          acc0 = fmaf(xf3.y, w03.y, acc0);
          if (r1 < ba_n) {
            const uint4 w4b = s_w4[256 + idx];
            const float2 w10 =
                __half22float2(*reinterpret_cast<const half2*>(&w4b.x));
            const float2 w11 =
                __half22float2(*reinterpret_cast<const half2*>(&w4b.y));
            const float2 w12 =
                __half22float2(*reinterpret_cast<const half2*>(&w4b.z));
            const float2 w13 =
                __half22float2(*reinterpret_cast<const half2*>(&w4b.w));
            acc1 = fmaf(xf0.x, w10.x, acc1);
            acc1 = fmaf(xf0.y, w10.y, acc1);
            acc1 = fmaf(xf1.x, w11.x, acc1);
            acc1 = fmaf(xf1.y, w11.y, acc1);
            acc1 = fmaf(xf2.x, w12.x, acc1);
            acc1 = fmaf(xf2.y, w12.y, acc1);
            acc1 = fmaf(xf3.x, w13.x, acc1);
            acc1 = fmaf(xf3.y, w13.y, acc1);
          }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
          acc0 += __shfl_down_sync(0xffffffffu, acc0, offset);
          acc1 += __shfl_down_sync(0xffffffffu, acc1, offset);
        }
        if (lane == 0) {
          const int half_ba = ba_n >> 1;
          auto store_ba = [&](int rr, float acc) {
            if (rr >= ba_n) return;
            const half h = __float2half_rn(acc);
            if (a_output == nullptr) {
              b_output[static_cast<size_t>(warp) * ba_n + rr] = h;
            } else if (rr < half_ba) {
              b_output[static_cast<size_t>(warp) * half_ba + rr] = h;
            } else {
              a_output[static_cast<size_t>(warp) * half_ba + rr - half_ba] = h;
            }
          };
          store_ba(r0, acc0);
          store_ba(r1, acc1);
        }
      }
      return;
    }
  }

  const int tile32 = static_cast<int>(blockIdx.x) >> 1;
  const int half_out = static_cast<int>(blockIdx.x) & 1;
  const int quad = (lane >> 2) & 3;
  const int split = warp * 2 + (quad >> 1);
  const int local_qp = quad & 1;
  const int qp_code = half_out * 2 + local_qp;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int lane_code = (qp_code << 2) | (lane & 3) | (lane & 16);
  const int group_begin = split * 8;
  const uint4* cp =
      reinterpret_cast<const uint4*>(codes) +
      (static_cast<size_t>(tile32) * 128 + group_begin) * 32 + lane_code;
  const half* xp = input +
                   static_cast<size_t>(row < m ? row : (m - 1)) * kK +
                   group_begin * 16;

  const int col_base = tile32 * 32 + half_out * 16;
  const int sc_col = local_qp * 8 + row;
  const half sc_h =
      __ldg(group_scales + static_cast<size_t>(split) * n + col_base + sc_col);

  float accum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int step = 0; step < 8; ++step) {
    const uint4 cur_p = __ldcs(cp + step * 32);
    const uint4 in01 = __ldg(reinterpret_cast<const uint4*>(xp + step * 16));
    const uint4 in23 =
        __ldg(reinterpret_cast<const uint4*>(xp + step * 16 + 8));
    unsigned b0, b1, b2, b3, b4, b5, b6, b7;
    int8x8_to_u32x4_fast(make_uint2(cur_p.x, cur_p.y), b0, b1, b2, b3);
    int8x8_to_u32x4_fast(make_uint2(cur_p.z, cur_p.w), b4, b5, b6, b7);
    FP16_MMA_8N8K4(accum, in01.x, in01.y, b0, b1);
    FP16_MMA_8N8K4(accum, in01.z, in01.w, b2, b3);
    FP16_MMA_8N8K4(accum, in23.x, in23.y, b4, b5);
    FP16_MMA_8N8K4(accum, in23.z, in23.w, b6, b7);
  }
  s_rg_sc[split][sc_col] = __half2float(sc_h);

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int output_row = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
    const int output_col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
    partials[split][output_row * 17 + local_qp * 8 + output_col] = accum[i];
  }
  __syncthreads();

  if (threadIdx.x < 128) {
    const int r = static_cast<int>(threadIdx.x) >> 4;
    const int c = static_cast<int>(threadIdx.x) & 15;
    if (r < m) {
      float val = 0.0f;
      const int p_idx = r * 17 + c;
#pragma unroll
      for (int s = 0; s < 16; ++s) {
        val = fmaf(partials[s][p_idx], s_rg_sc[s][c], val);
      }
      const int col = col_base + c;
      const half hval = __float2half_rn(val);
      if constexpr (Split2) {
        if (col < out0_n) {
          output[static_cast<size_t>(r) * out0_n + col] = hval;
        } else {
          out1[static_cast<size_t>(r) * (n - out0_n) + (col - out0_n)] = hval;
        }
      } else {
        output[static_cast<size_t>(r) * n + col] = hval;
      }
    }
  }
}

// Fast exact K=2048 M<=8 kernel (Tile=16, Warps=8, SplitK=16, 5 CTAs/SM, ~10.5 us)
template <bool FusedBA, bool kSplitOut>
__global__ __launch_bounds__(256, 5) void int8_qpn8_tile16_k2048_m8_kernel(
    const uint8_t* __restrict__ codes, const half* __restrict__ group_scales,
    const half* __restrict__ input, half* __restrict__ output,
    SplitOutPod split_pod, const half* __restrict__ ba_weight,
    half* __restrict__ b_output, half* __restrict__ a_output, int ba_n, int n,
    int m, float alpha) {
  constexpr int kK = 2048;
  alignas(16) __shared__ float partials[16][8 * 17];
  __shared__ float s_rg_sc[16][16];
  static_assert(sizeof(partials) >= 2 * 256 * sizeof(uint4),
                "partials must hold two K=2048 FP16 b/a weight rows");

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int qpn_ctas = n >> 4;

  if constexpr (FusedBA) {
    if (static_cast<int>(blockIdx.x) >= qpn_ctas) {
      const int ba_cta = static_cast<int>(blockIdx.x) - qpn_ctas;
      const int r0 = ba_cta * 2;
      const int r1 = r0 + 1;
      constexpr int n_u4 = kK >> 3;  // 256
      uint4* s_w4 = reinterpret_cast<uint4*>(&partials[0][0]);
      if (r0 < ba_n) {
        s_w4[threadIdx.x] =
            __ldg(reinterpret_cast<const uint4*>(
                      ba_weight + static_cast<size_t>(r0) * kK) +
                  threadIdx.x);
      }
      if (r1 < ba_n) {
        s_w4[256 + threadIdx.x] =
            __ldg(reinterpret_cast<const uint4*>(
                      ba_weight + static_cast<size_t>(r1) * kK) +
                  threadIdx.x);
      }
      __syncthreads();
      if (warp < m && r0 < ba_n) {
        const uint4* x_u4 = reinterpret_cast<const uint4*>(
            input + static_cast<size_t>(warp) * kK);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
#pragma unroll 4
        for (int idx = lane; idx < n_u4; idx += 32) {
          const uint4 x4 = __ldg(x_u4 + idx);
          const float2 xf0 =
              __half22float2(*reinterpret_cast<const half2*>(&x4.x));
          const float2 xf1 =
              __half22float2(*reinterpret_cast<const half2*>(&x4.y));
          const float2 xf2 =
              __half22float2(*reinterpret_cast<const half2*>(&x4.z));
          const float2 xf3 =
              __half22float2(*reinterpret_cast<const half2*>(&x4.w));
          const uint4 w4a = s_w4[idx];
          const float2 w00 =
              __half22float2(*reinterpret_cast<const half2*>(&w4a.x));
          const float2 w01 =
              __half22float2(*reinterpret_cast<const half2*>(&w4a.y));
          const float2 w02 =
              __half22float2(*reinterpret_cast<const half2*>(&w4a.z));
          const float2 w03 =
              __half22float2(*reinterpret_cast<const half2*>(&w4a.w));
          acc0 = fmaf(xf0.x, w00.x, acc0);
          acc0 = fmaf(xf0.y, w00.y, acc0);
          acc0 = fmaf(xf1.x, w01.x, acc0);
          acc0 = fmaf(xf1.y, w01.y, acc0);
          acc0 = fmaf(xf2.x, w02.x, acc0);
          acc0 = fmaf(xf2.y, w02.y, acc0);
          acc0 = fmaf(xf3.x, w03.x, acc0);
          acc0 = fmaf(xf3.y, w03.y, acc0);
          if (r1 < ba_n) {
            const uint4 w4b = s_w4[256 + idx];
            const float2 w10 =
                __half22float2(*reinterpret_cast<const half2*>(&w4b.x));
            const float2 w11 =
                __half22float2(*reinterpret_cast<const half2*>(&w4b.y));
            const float2 w12 =
                __half22float2(*reinterpret_cast<const half2*>(&w4b.z));
            const float2 w13 =
                __half22float2(*reinterpret_cast<const half2*>(&w4b.w));
            acc1 = fmaf(xf0.x, w10.x, acc1);
            acc1 = fmaf(xf0.y, w10.y, acc1);
            acc1 = fmaf(xf1.x, w11.x, acc1);
            acc1 = fmaf(xf1.y, w11.y, acc1);
            acc1 = fmaf(xf2.x, w12.x, acc1);
            acc1 = fmaf(xf2.y, w12.y, acc1);
            acc1 = fmaf(xf3.x, w13.x, acc1);
            acc1 = fmaf(xf3.y, w13.y, acc1);
          }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
          acc0 += __shfl_down_sync(0xffffffffu, acc0, offset);
          acc1 += __shfl_down_sync(0xffffffffu, acc1, offset);
        }
        if (lane == 0) {
          const int half_ba = ba_n >> 1;
          auto store_ba = [&](int rr, float acc) {
            if (rr >= ba_n) return;
            const half h = __float2half_rn(acc * alpha);
            if (a_output == nullptr) {
              b_output[static_cast<size_t>(warp) * ba_n + rr] = h;
            } else if (rr < half_ba) {
              b_output[static_cast<size_t>(warp) * half_ba + rr] = h;
            } else {
              a_output[static_cast<size_t>(warp) * half_ba + rr - half_ba] = h;
            }
          };
          store_ba(r0, acc0);
          store_ba(r1, acc1);
        }
      }
      return;
    }
  }

  const int tile32 = static_cast<int>(blockIdx.x) >> 1;
  const int half_out = static_cast<int>(blockIdx.x) & 1;
  const int quad = (lane >> 2) & 3;
  const int split = warp * 2 + (quad >> 1);
  const int local_qp = quad & 1;
  const int qp_code = half_out * 2 + local_qp;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int lane_code = (qp_code << 2) | (lane & 3) | (lane & 16);
  const int group_begin = split * 8;
  const uint4* cp =
      reinterpret_cast<const uint4*>(codes) +
      (static_cast<size_t>(tile32) * 128 + group_begin) * 32 + lane_code;
  const half* xp = input +
                   static_cast<size_t>(row < m ? row : (m - 1)) * kK +
                   group_begin * 16;

  const int col_base = tile32 * 32 + half_out * 16;
  const int sc_col = local_qp * 8 + row;
  const half sc_h =
      __ldg(group_scales + static_cast<size_t>(split) * n + col_base + sc_col);

  float accum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int step = 0; step < 8; ++step) {
    const uint4 cur_p = __ldcs(cp + step * 32);
    const uint4 in01 = __ldg(reinterpret_cast<const uint4*>(xp + step * 16));
    const uint4 in23 =
        __ldg(reinterpret_cast<const uint4*>(xp + step * 16 + 8));
    unsigned b0, b1, b2, b3, b4, b5, b6, b7;
    int8x8_to_u32x4_fast(make_uint2(cur_p.x, cur_p.y), b0, b1, b2, b3);
    int8x8_to_u32x4_fast(make_uint2(cur_p.z, cur_p.w), b4, b5, b6, b7);
    FP16_MMA_8N8K4(accum, in01.x, in01.y, b0, b1);
    FP16_MMA_8N8K4(accum, in01.z, in01.w, b2, b3);
    FP16_MMA_8N8K4(accum, in23.x, in23.y, b4, b5);
    FP16_MMA_8N8K4(accum, in23.z, in23.w, b6, b7);
  }
  s_rg_sc[split][sc_col] = __half2float(sc_h);

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int output_row = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
    const int output_col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
    partials[split][output_row * 17 + local_qp * 8 + output_col] = accum[i];
  }
  __syncthreads();

  if (threadIdx.x < 128) {
    const int r = static_cast<int>(threadIdx.x) >> 4;
    const int c = static_cast<int>(threadIdx.x) & 15;
    if (r < m) {
      float val = 0.0f;
      const int p_idx = r * 17 + c;
#pragma unroll
      for (int s = 0; s < 16; ++s) {
        val = fmaf(partials[s][p_idx], s_rg_sc[s][c], val);
      }
      qpn8_store_elem<kSplitOut>(output, split_pod, r, col_base + c, n, val,
                                 alpha);
    }
  }
}

__global__ __launch_bounds__(256, 4) void ba_gemv_generic_kernel(
    const half* __restrict__ input, const half* __restrict__ ba_weight,
    half* __restrict__ b_output, half* __restrict__ a_output, int ba_n, int m,
    int k, float alpha) {
  __shared__ float s_red[8];
  const int row_ba = static_cast<int>(blockIdx.x);
  const int tok = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  if (row_ba >= ba_n || tok >= m) return;

  const half* x_row = input + static_cast<size_t>(tok) * k;
  const half* w_row = ba_weight + static_cast<size_t>(row_ba) * k;
  float acc = 0.0f;
  for (int c = tid; c < k; c += 256) {
    acc = fmaf(__half2float(__ldg(x_row + c)), __half2float(__ldg(w_row + c)),
               acc);
  }
  const float tot = onecat::sm70::block_reduce_sum<8>(acc, s_red);
  if (tid == 0) {
    const int half_ba = ba_n >> 1;
    const half h = __float2half_rn(tot * alpha);
    if (a_output == nullptr) {
      b_output[static_cast<size_t>(tok) * ba_n + row_ba] = h;
    } else if (row_ba < half_ba) {
      b_output[static_cast<size_t>(tok) * half_ba + row_ba] = h;
    } else {
      a_output[static_cast<size_t>(tok) * half_ba + row_ba - half_ba] = h;
    }
  }
}

// ============================================================================
// 6. High-Throughput WMMA m16n16k16 Signed-INT8 QPN8 Kernel (M = 9..64)
//    Ported from v1.6.1 csrc/sm70_turbomind/ops/fp8_qpn8_sm70.cu.
//    - 1.6x-3.1x speedup on general K % 128 == 0 and small-N K=2048 shapes.
//    - Supports 1..5 split outputs (SplitOutPod), alpha, and optional FusedBA.
//    - Zero stack arrays (lmem == 0B), regs <= 128 on all instantiations.
// ============================================================================

constexpr int kMaxWmmaSkTiles = 80;
constexpr int kMaxWmmaSkSlots = 128;
__device__ float g_qpn8_wmma_part[kMaxWmmaSkSlots][64 * 16];
__device__ unsigned g_qpn8_wmma_done[kMaxWmmaSkTiles];

__device__ __forceinline__ void qpn8_wmma_stcg_f32(float* p, float v) {
  asm volatile("st.global.cg.f32 [%0], %1;" ::"l"(p), "f"(v) : "memory");
}

__device__ __forceinline__ float qpn8_wmma_ldcg_f32(const float* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ unsigned qpn8_wmma_atom_add_acq_rel(unsigned* p,
                                                               unsigned v) {
  unsigned r;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(r)
               : "l"(p), "r"(v)
               : "memory");
  return r;
}

__device__ __forceinline__ int qpn8_wmma_col_from_lane(int lane) {
  return ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
}

__device__ __forceinline__ uint4 int8x8_scaled_to_u4_fast(uint2 q,
                                                          half2 scale2) {
  constexpr unsigned kMask = 0x00ff00ffu;
  constexpr unsigned kExp8 = 0x48004800u;
  const half2 kNine = __float2half2_rn(9.0f);
  const unsigned p0 = (__byte_perm(q.x, q.y, 0x0400) & kMask) | kExp8;
  const unsigned p1 = (__byte_perm(q.x, q.y, 0x0501) & kMask) | kExp8;
  const unsigned p2 = (__byte_perm(q.x, q.y, 0x0602) & kMask) | kExp8;
  const unsigned p3 = (__byte_perm(q.x, q.y, 0x0703) & kMask) | kExp8;
  const half2 h0 =
      __hmul2(__hsub2(*reinterpret_cast<const half2*>(&p0), kNine), scale2);
  const half2 h1 =
      __hmul2(__hsub2(*reinterpret_cast<const half2*>(&p1), kNine), scale2);
  const half2 h2 =
      __hmul2(__hsub2(*reinterpret_cast<const half2*>(&p2), kNine), scale2);
  const half2 h3 =
      __hmul2(__hsub2(*reinterpret_cast<const half2*>(&p3), kNine), scale2);
  return make_uint4(*reinterpret_cast<const unsigned*>(&h0),
                    *reinterpret_cast<const unsigned*>(&h1),
                    *reinterpret_cast<const unsigned*>(&h2),
                    *reinterpret_cast<const unsigned*>(&h3));
}

#include "fp8_qpn8_mbatch.cuh"

template <int TileCols>
struct __align__(16) WmmaQpn8Smem {
  static constexpr int kWStride = 24;
  static constexpr int kRStride = (TileCols == 32) ? 36 : 20;
  union {
    struct {
      half w[8][TileCols][kWStride];
      half a[8][16][16];
    };
    float red[8][16][kRStride];
  };
  bool is_last;
};

template <int RowTiles16, int TileCols, int CtaSplits, bool kSplitOut,
          bool FusedBA>
__global__ __launch_bounds__(256, 2) void int8_qpn8_wmma_sm70_kernel(
    const uint8_t* __restrict__ codes, const half* __restrict__ group_scales,
    const half* __restrict__ input, half* __restrict__ output,
    SplitOutPod split_pod, const half* __restrict__ ba_weight,
    half* __restrict__ b_output, half* __restrict__ a_output, int ba_n, int n,
    int k, int m, float alpha) {
  static_assert(RowTiles16 >= 1 && RowTiles16 <= 4,
                "WMMA QPN8 supports 1..4 16-row tiles per CTA");
  static_assert(TileCols == 16 || TileCols == 32,
                "WMMA QPN8 supports 16 or 32 columns per CTA");
  static_assert(CtaSplits == 1 || TileCols == 16,
                "Multi-CTA split-K uses TileCols == 16");
  static_assert(TileCols == 16 || RowTiles16 <= 2,
                "TileCols == 32 caps RowTiles16 <= 2 to keep regs <= 128");

  using Smem = WmmaQpn8Smem<TileCols>;
  __shared__ Smem smem;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qpn_tiles = n / TileCols;
  const int total_qpn_ctas = qpn_tiles * CtaSplits;
  const int row_tile_base =
      (CtaSplits == 1) ? (static_cast<int>(blockIdx.y) * RowTiles16 * 16) : 0;
  const bool in_aligned = ((reinterpret_cast<uintptr_t>(input) & 15u) == 0u);
  const int r_half = lane >> 1;
  const int c_half = (lane & 1) << 3;

  auto load_a_frag =
      [&](nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half,
                                 nvcuda::wmma::row_major>& a_frag,
          int rt, int group) {
        const int r0 = row_tile_base + rt * 16;
        if (in_aligned && r0 + 16 <= m) {
          nvcuda::wmma::load_matrix_sync(
              a_frag, input + static_cast<size_t>(r0) * k + group * 16, k);
        } else {
          if (r0 + r_half < m) {
            const half* ap =
                input + static_cast<size_t>(r0 + r_half) * k + group * 16 +
                c_half;
            if (in_aligned) {
              *reinterpret_cast<uint4*>(&smem.a[warp][r_half][c_half]) =
                  __ldg(reinterpret_cast<const uint4*>(ap));
            } else {
#pragma unroll
              for (int j = 0; j < 8; ++j) {
                smem.a[warp][r_half][c_half + j] = __ldg(ap + j);
              }
            }
          } else {
            *reinterpret_cast<uint4*>(&smem.a[warp][r_half][c_half]) =
                make_uint4(0u, 0u, 0u, 0u);
          }
          __syncwarp();
          nvcuda::wmma::load_matrix_sync(a_frag, &smem.a[warp][0][0], 16);
          __syncwarp();
        }
      };

  if constexpr (FusedBA) {
    if (static_cast<int>(blockIdx.x) >= total_qpn_ctas) {
      const int ba_cta = static_cast<int>(blockIdx.x) - total_qpn_ctas;
      const int ba_col_base = ba_cta * 16;
      if (ba_col_base >= ba_n) return;
      const int groups_k16 = k >> 4;
      const int groups_per_warp = groups_k16 >> 3;
      const int group_begin = warp * groups_per_warp;
      const bool ba_aligned =
          ((reinterpret_cast<uintptr_t>(ba_weight) & 15u) == 0u);

      nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float>
          ba_acc[RowTiles16];
#pragma unroll
      for (int rt = 0; rt < RowTiles16; ++rt) {
        nvcuda::wmma::fill_fragment(ba_acc[rt], 0.0f);
      }

      for (int group = group_begin; group < group_begin + groups_per_warp;
           ++group) {
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, half,
                               nvcuda::wmma::col_major>
            b_frag;
        if (ba_aligned && ba_col_base + 16 <= ba_n) {
          nvcuda::wmma::load_matrix_sync(
              b_frag,
              ba_weight + static_cast<size_t>(ba_col_base) * k + group * 16, k);
        } else {
          if (ba_col_base + r_half < ba_n) {
            const half* bp =
                ba_weight + static_cast<size_t>(ba_col_base + r_half) * k +
                group * 16 + c_half;
            if (ba_aligned) {
              *reinterpret_cast<uint4*>(&smem.w[warp][r_half][c_half]) =
                  __ldg(reinterpret_cast<const uint4*>(bp));
            } else {
#pragma unroll
              for (int j = 0; j < 8; ++j) {
                smem.w[warp][r_half][c_half + j] = __ldg(bp + j);
              }
            }
          } else {
            *reinterpret_cast<uint4*>(&smem.w[warp][r_half][c_half]) =
                make_uint4(0u, 0u, 0u, 0u);
          }
          __syncwarp();
          nvcuda::wmma::load_matrix_sync(b_frag, &smem.w[warp][0][0],
                                         Smem::kWStride);
        }
#pragma unroll
        for (int rt = 0; rt < RowTiles16; ++rt) {
          nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half,
                                 nvcuda::wmma::row_major>
              a_frag;
          load_a_frag(a_frag, rt, group);
          nvcuda::wmma::mma_sync(ba_acc[rt], a_frag, b_frag, ba_acc[rt]);
        }
        __syncwarp();
      }

      __syncthreads();
      const int r_l = tid >> 4;
      const int c_l = tid & 15;
      const int half_ba = ba_n >> 1;
      const int out_col = ba_col_base + c_l;
#pragma unroll
      for (int rt = 0; rt < RowTiles16; ++rt) {
        nvcuda::wmma::store_matrix_sync(&smem.red[warp][0][0], ba_acc[rt],
                                        Smem::kRStride,
                                        nvcuda::wmma::mem_row_major);
        __syncthreads();
        const int out_row = row_tile_base + rt * 16 + r_l;
        if (out_row < m && out_col < ba_n) {
          float sum = 0.0f;
#pragma unroll
          for (int w = 0; w < 8; ++w) sum += smem.red[w][r_l][c_l];
          const half val = __float2half_rn(sum * alpha);
          if (a_output == nullptr) {
            b_output[static_cast<size_t>(out_row) * ba_n + out_col] = val;
          } else if (out_col < half_ba) {
            b_output[static_cast<size_t>(out_row) * half_ba + out_col] = val;
          } else {
            a_output[static_cast<size_t>(out_row) * half_ba +
                     (out_col - half_ba)] = val;
          }
        }
        if (rt + 1 < RowTiles16) __syncthreads();
      }
      return;
    }
  }

  const int tile_idx = (CtaSplits == 1)
                           ? static_cast<int>(blockIdx.x)
                           : (static_cast<int>(blockIdx.x) / CtaSplits);
  const int cta_s = (CtaSplits == 1)
                        ? 0
                        : (static_cast<int>(blockIdx.x) - tile_idx * CtaSplits);
  const int col_base = tile_idx * TileCols;
  const int tile32 = col_base >> 5;
  const int groups_k16 = k >> 4;
  constexpr int kTotalSplits = 8 * CtaSplits;
  const int groups_per_warp = groups_k16 / kTotalSplits;
  const int global_w = cta_s * 8 + warp;
  const int group_begin = global_w * groups_per_warp;

  int code_lane = 0;
  int local_col = 0;
  if constexpr (TileCols == 32) {
    code_lane = lane;
    local_col = qpn8_wmma_col_from_lane(lane);
  } else {
    const int half_n = (col_base >> 4) & 1;
    code_lane = ((lane & 8) << 1) | (half_n << 3) | (lane & 7);
    local_col =
        (lane < 16) ? (qpn8_wmma_col_from_lane(code_lane) - half_n * 16) : 0;
  }

  const uint4* code_ptr = reinterpret_cast<const uint4*>(codes) +
                          static_cast<size_t>(tile32) * groups_k16 * 32 +
                          code_lane;
  const half* scale_col_ptr = group_scales + col_base + local_col;

  constexpr int kNTiles16 = TileCols / 16;
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float>
      acc[RowTiles16][kNTiles16];
#pragma unroll
  for (int rt = 0; rt < RowTiles16; ++rt) {
#pragma unroll
    for (int nt = 0; nt < kNTiles16; ++nt) {
      nvcuda::wmma::fill_fragment(acc[rt][nt], 0.0f);
    }
  }

  int loaded_sg = -1;
  half2 scale2 = __float2half2_rn(0.0f);

#pragma unroll 1
  for (int group = group_begin; group < group_begin + groups_per_warp;
       ++group) {
    const int sg = group >> 3;
    if (sg != loaded_sg) {
      if (TileCols == 32 || lane < 16) {
        const half sh = __ldg(scale_col_ptr + static_cast<size_t>(sg) * n);
        scale2 = __halves2half2(sh, sh);
      }
      loaded_sg = sg;
    }

    if (TileCols == 32 || lane < 16) {
      const uint4 q = __ldcs(code_ptr + static_cast<size_t>(group) * 32);
      half* dst = &smem.w[warp][local_col][0];
      *reinterpret_cast<uint4*>(dst) =
          int8x8_scaled_to_u4_fast(make_uint2(q.x, q.y), scale2);
      *reinterpret_cast<uint4*>(dst + 8) =
          int8x8_scaled_to_u4_fast(make_uint2(q.z, q.w), scale2);
    }
    __syncwarp();

    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, half,
                           nvcuda::wmma::col_major>
        b_frag[kNTiles16];
#pragma unroll
    for (int nt = 0; nt < kNTiles16; ++nt) {
      nvcuda::wmma::load_matrix_sync(b_frag[nt], &smem.w[warp][nt * 16][0],
                                     Smem::kWStride);
    }

#pragma unroll
    for (int rt = 0; rt < RowTiles16; ++rt) {
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half,
                             nvcuda::wmma::row_major>
          a_frag;
      load_a_frag(a_frag, rt, group);
#pragma unroll
      for (int nt = 0; nt < kNTiles16; ++nt) {
        nvcuda::wmma::mma_sync(acc[rt][nt], a_frag, b_frag[nt], acc[rt][nt]);
      }
    }
    __syncwarp();
  }

  __syncthreads();

  if constexpr (CtaSplits == 1) {
#pragma unroll
    for (int rt = 0; rt < RowTiles16; ++rt) {
#pragma unroll
      for (int nt = 0; nt < kNTiles16; ++nt) {
        nvcuda::wmma::store_matrix_sync(&smem.red[warp][0][nt * 16],
                                        acc[rt][nt], Smem::kRStride,
                                        nvcuda::wmma::mem_row_major);
      }
      __syncthreads();
      constexpr int kBandElems = 16 * TileCols;
      constexpr int kIters = kBandElems / 256;
#pragma unroll
      for (int it = 0; it < kIters; ++it) {
        const int el = tid + it * 256;
        const int r_l = (TileCols == 32) ? (el >> 5) : (el >> 4);
        const int c_l = (TileCols == 32) ? (el & 31) : (el & 15);
        const int out_row = row_tile_base + rt * 16 + r_l;
        if (out_row < m) {
          float sum = 0.0f;
#pragma unroll
          for (int w = 0; w < 8; ++w) sum += smem.red[w][r_l][c_l];
          qpn8_store_elem<kSplitOut>(output, split_pod, out_row, col_base + c_l,
                                     n, sum, alpha);
        }
      }
      if (rt + 1 < RowTiles16) __syncthreads();
    }
  } else {
    const int my_slot = tile_idx * CtaSplits + cta_s;
    const int r_l = tid >> 4;
    const int c_l = tid & 15;
    float my_vals[RowTiles16];
#pragma unroll
    for (int rt = 0; rt < RowTiles16; ++rt) {
      nvcuda::wmma::store_matrix_sync(&smem.red[warp][0][0], acc[rt][0],
                                      Smem::kRStride,
                                      nvcuda::wmma::mem_row_major);
      __syncthreads();
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) sum += smem.red[w][r_l][c_l];
      my_vals[rt] = sum;
      if (rt * 16 + r_l < m) {
        qpn8_wmma_stcg_f32(&g_qpn8_wmma_part[my_slot][rt * 256 + tid], sum);
      }
      if (rt + 1 < RowTiles16) __syncthreads();
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      const unsigned prev =
          qpn8_wmma_atom_add_acq_rel(&g_qpn8_wmma_done[tile_idx], 1u);
      smem.is_last = (prev == static_cast<unsigned>(CtaSplits - 1));
      if (smem.is_last) atomicExch(&g_qpn8_wmma_done[tile_idx], 0u);
    }
    __syncthreads();
    if (!smem.is_last) return;

    const int col = col_base + c_l;
#pragma unroll
    for (int rt = 0; rt < RowTiles16; ++rt) {
      const int out_row = rt * 16 + r_l;
      if (out_row < m) {
        float total = 0.0f;
#pragma unroll
        for (int cs = 0; cs < CtaSplits; ++cs) {
          total +=
              (cs == cta_s)
                  ? my_vals[rt]
                  : qpn8_wmma_ldcg_f32(
                        &g_qpn8_wmma_part[tile_idx * CtaSplits + cs]
                                         [rt * 256 + tid]);
        }
        qpn8_store_elem<kSplitOut>(output, split_pod, out_row, col, n, total,
                                   alpha);
      }
    }
  }
}

template <bool kSplitOut, bool FusedBA>
OnecatStatus dispatch_int8_qpn8_wmma_impl(
    const uint8_t* cw, const half* sc, const half* ah, half* out0,
    const SplitOutPod& pod, const half* baw, half* bo, half* ao, int32_t ba_n,
    int32_t total_n, int32_t k, int32_t m, float alpha, cudaStream_t stream) {
  const int ba_ctas = FusedBA ? ((ba_n + 15) >> 4) : 0;
  const int groups_k16 = k >> 4;
  auto launch_tc16 = [&](auto cs_tag) -> OnecatStatus {
    constexpr int CS = decltype(cs_tag)::value;
    const unsigned int gx =
        static_cast<unsigned int>((total_n >> 4) * CS + ba_ctas);
    if (m <= 16) {
      int8_qpn8_wmma_sm70_kernel<1, 16, CS, kSplitOut, FusedBA>
          <<<gx, 256u, 0, stream>>>(cw, sc, ah, out0, pod, baw, bo, ao, ba_n,
                                    total_n, k, m, alpha);
    } else if (m <= 32) {
      int8_qpn8_wmma_sm70_kernel<2, 16, CS, kSplitOut, FusedBA>
          <<<gx, 256u, 0, stream>>>(cw, sc, ah, out0, pod, baw, bo, ao, ba_n,
                                    total_n, k, m, alpha);
    } else if (m <= 48) {
      int8_qpn8_wmma_sm70_kernel<3, 16, CS, kSplitOut, FusedBA>
          <<<gx, 256u, 0, stream>>>(cw, sc, ah, out0, pod, baw, bo, ao, ba_n,
                                    total_n, k, m, alpha);
    } else {
      int8_qpn8_wmma_sm70_kernel<4, 16, CS, kSplitOut, FusedBA>
          <<<gx, 256u, 0, stream>>>(cw, sc, ah, out0, pod, baw, bo, ao, ba_n,
                                    total_n, k, m, alpha);
    }
    return check_kernel_launch("int8_qpn8_wmma_sm70_kernel");
  };

  if (total_n >= 2560) {
    const unsigned int gx =
        static_cast<unsigned int>((total_n >> 5) + ba_ctas);
    if (m <= 16) {
      int8_qpn8_wmma_sm70_kernel<1, 32, 1, kSplitOut, FusedBA>
          <<<gx, 256u, 0, stream>>>(cw, sc, ah, out0, pod, baw, bo, ao, ba_n,
                                    total_n, k, m, alpha);
    } else {
      const dim3 grid(gx, static_cast<unsigned int>((m + 31) >> 5), 1u);
      int8_qpn8_wmma_sm70_kernel<2, 32, 1, kSplitOut, FusedBA>
          <<<grid, 256u, 0, stream>>>(cw, sc, ah, out0, pod, baw, bo, ao, ba_n,
                                      total_n, k, m, alpha);
    }
    return check_kernel_launch("int8_qpn8_wmma_sm70_kernel(tc32)");
  }
  if (total_n >= 1280) {
    return launch_tc16(std::integral_constant<int, 1>{});
  }
  const int tiles16 = total_n >> 4;
  if (tiles16 <= kMaxWmmaSkTiles && tiles16 * 4 <= kMaxWmmaSkSlots &&
      (groups_k16 % 32 == 0)) {
    return launch_tc16(std::integral_constant<int, 4>{});
  }
  if (tiles16 <= kMaxWmmaSkTiles && tiles16 * 2 <= kMaxWmmaSkSlots &&
      (groups_k16 % 16 == 0)) {
    return launch_tc16(std::integral_constant<int, 2>{});
  }
  return launch_tc16(std::integral_constant<int, 1>{});
}

OnecatStatus launch_int8_qpn8_wmma_sm70(
    const uint8_t* cw, const half* sc, const half* ah, half* out0,
    const SplitOutPod& pod, const half* baw, half* bo, half* ao, int32_t ba_n,
    int32_t total_n, int32_t k, int32_t m, float alpha, bool split_out,
    bool fused_ba, cudaStream_t stream) {
  if (fused_ba && split_out) {
    return dispatch_int8_qpn8_wmma_impl<true, true>(
        cw, sc, ah, out0, pod, baw, bo, ao, ba_n, total_n, k, m, alpha, stream);
  }
  if (fused_ba) {
    return dispatch_int8_qpn8_wmma_impl<false, true>(
        cw, sc, ah, out0, pod, baw, bo, ao, ba_n, total_n, k, m, alpha, stream);
  }
  if (split_out) {
    return dispatch_int8_qpn8_wmma_impl<true, false>(
        cw, sc, ah, out0, pod, baw, bo, ao, ba_n, total_n, k, m, alpha, stream);
  }
  return dispatch_int8_qpn8_wmma_impl<false, false>(
      cw, sc, ah, out0, pod, baw, bo, ao, ba_n, total_n, k, m, alpha, stream);
}

}  // namespace

extern "C" OnecatStatus onecat_int8_qpn8_quant_pack_fp16(
    const void* const* srcs, const int32_t* n_list, int32_t num_srcs,
    void* dst_codes, void* dst_scales_f16, int32_t k, OnecatStream stream) {
  if (srcs == nullptr || n_list == nullptr || dst_codes == nullptr ||
      dst_scales_f16 == nullptr || num_srcs <= 0 || num_srcs > 5 || k <= 0 ||
      (k % 128) != 0) {
    onecat::detail::set_last_error(
        "onecat_int8_qpn8_quant_pack_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  PackConcatPod pod{};
  pod.num_srcs = num_srcs;
  int32_t total_n = 0;
  for (int i = 0; i < num_srcs; ++i) {
    if (srcs[i] == nullptr || n_list[i] <= 0) {
      onecat::detail::set_last_error(
          "onecat_int8_qpn8_quant_pack_fp16: invalid source slice");
      return ONECAT_ERR_INVALID_ARG;
    }
    total_n += n_list[i];
    if (i == 0) {
      pod.s0 = static_cast<const half*>(srcs[i]);
      pod.e0 = total_n;
    } else if (i == 1) {
      pod.s1 = static_cast<const half*>(srcs[i]);
      pod.e1 = total_n;
    } else if (i == 2) {
      pod.s2 = static_cast<const half*>(srcs[i]);
      pod.e2 = total_n;
    } else if (i == 3) {
      pod.s3 = static_cast<const half*>(srcs[i]);
      pod.e3 = total_n;
    } else {
      pod.s4 = static_cast<const half*>(srcs[i]);
      pod.e4 = total_n;
    }
  }
  if ((total_n % 32) != 0) {
    onecat::detail::set_last_error(
        "onecat_int8_qpn8_quant_pack_fp16: total_n must be multiple of 32");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_int8_qpn8_quant_pack_fp16");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const dim3 grid(static_cast<unsigned int>(total_n),
                  static_cast<unsigned int>(k >> 7), 1u);
  int8_qpn8_quant_pack_concat_kernel<<<grid, 128u, 0, cu_stream>>>(
      pod, static_cast<uint8_t*>(dst_codes), static_cast<half*>(dst_scales_f16),
      total_n, k);
  return check_kernel_launch("int8_qpn8_quant_pack_concat_kernel");
}

extern "C" OnecatStatus onecat_gemm_int8_qpn8_sm70(
    const OnecatGemmInt8Qpn8Desc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_gemm_int8_qpn8_sm70: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const void* a = desc->a;
  const void* codes = desc->codes;
  const void* scales_f16 = desc->scales_f16;
  void* const* outputs = desc->outputs;
  const int32_t* n_list = desc->n_list;
  const int32_t num_outs = desc->num_outs;
  const void* ba_weight = desc->ba_weight;
  void* b_out = desc->b_out;
  void* a_out = desc->a_out;
  const int32_t ba_n = desc->ba_n;
  const int32_t total_m = desc->m;
  const int32_t k = desc->k;
  const float alpha = desc->alpha;
  if (total_m == 0) return ONECAT_OK;
  if (a == nullptr || codes == nullptr || scales_f16 == nullptr ||
      outputs == nullptr || n_list == nullptr || num_outs <= 0 ||
      num_outs > 5 || total_m < 0 || k <= 0 || (k % 128) != 0) {
    onecat::detail::set_last_error("onecat_gemm_int8_qpn8_sm70: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  const bool fused_ba = (ba_weight != nullptr && b_out != nullptr && ba_n > 0);
  if (fused_ba && a_out != nullptr && (ba_n & 1) != 0) {
    onecat::detail::set_last_error(
        "onecat_gemm_int8_qpn8_sm70: fused_ba with split a_out requires even "
        "ba_n");
    return ONECAT_ERR_INVALID_ARG;
  }

  int32_t total_n = 0;
  for (int i = 0; i < num_outs; ++i) {
    if (outputs[i] == nullptr || n_list[i] <= 0) {
      onecat::detail::set_last_error(
          "onecat_gemm_int8_qpn8_sm70: invalid output slice");
      return ONECAT_ERR_INVALID_ARG;
    }
    total_n += n_list[i];
  }
  if ((total_n % 32) != 0) {
    onecat::detail::set_last_error(
        "onecat_gemm_int8_qpn8_sm70: total_n must be multiple of 32");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_gemm_int8_qpn8_sm70");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const auto* cw = static_cast<const uint8_t*>(codes);
  const auto* sc = static_cast<const half*>(scales_f16);
  const auto* baw = static_cast<const half*>(ba_weight);
  const bool split_out = (num_outs > 1);
  const unsigned int qpn_ctas = static_cast<unsigned int>(total_n >> 4);
  const int32_t ba_row_stride = (a_out == nullptr) ? ba_n : (ba_n >> 1);

  // Unified single-pass SMEM-staged Volta HMMA884 fast path for M = 17..512
  // (eliminates 4x weight re-reads on 27B DFlash2-7 C=8/16 and Qwen4-35B!).
  if (total_m >= 17 && total_m <= 512 && !fused_ba && num_outs <= 5 &&
      (total_m > 64 ||
       onecat::sm70::ceil_div(total_n, 128) *
               onecat::sm70::ceil_div(total_m, 64) >=
           32) &&
      !((k == 2048 || k == 2560) && total_m <= 32 && total_n >= 1280) &&
      ((reinterpret_cast<uintptr_t>(a) & 15u) == 0u)) {
    bool all_out_mod32 = true;
    for (int i = 0; i < num_outs; ++i) {
      if ((n_list[i] % 32) != 0) all_out_mod32 = false;
    }
    if (all_out_mod32) {
      onecat::sm70::dense_detail::MultiOutPod mo{};
      mo.num_outs = num_outs;
      int32_t acc = 0;
      for (int i = 0; i < num_outs; ++i) {
        mo.outs[i] = static_cast<half*>(outputs[i]);
        mo.out_n[i] = n_list[i];
        acc += n_list[i];
        mo.out_end[i] = acc;
      }
      return onecat::sm70::dense_detail::launch_int8_qpn8_tiled_hmma(
          static_cast<const half*>(a), cw, sc, mo, total_m, total_n, k, alpha,
          cu_stream);
    }
  }

  for (int32_t m_off = 0; m_off < total_m; m_off += 64) {
    const int32_t m = (total_m - m_off > 64) ? 64 : (total_m - m_off);
    const auto* ah =
        static_cast<const half*>(a) + static_cast<size_t>(m_off) * k;
    auto* bo = (b_out != nullptr)
                   ? (static_cast<half*>(b_out) +
                      static_cast<size_t>(m_off) * ba_row_stride)
                   : nullptr;
    auto* ao = (a_out != nullptr)
                   ? (static_cast<half*>(a_out) +
                      static_cast<size_t>(m_off) * ba_row_stride)
                   : nullptr;

    SplitOutPod pod{};
    int32_t acc_n = 0;
    for (int i = 0; i < num_outs; ++i) {
      acc_n += n_list[i];
      auto* op = static_cast<half*>(outputs[i]) +
                 static_cast<size_t>(m_off) * n_list[i];
      if (i == 0) {
        pod.o0 = op;
        pod.n0 = n_list[i];
        pod.e0 = acc_n;
      } else if (i == 1) {
        pod.o1 = op;
        pod.n1 = n_list[i];
        pod.e1 = acc_n;
      } else if (i == 2) {
        pod.o2 = op;
        pod.n2 = n_list[i];
        pod.e2 = acc_n;
      } else if (i == 3) {
        pod.o3 = op;
        pod.n3 = n_list[i];
        pod.e3 = acc_n;
      } else {
        pod.o4 = op;
        pod.n4 = n_list[i];
        pod.e4 = acc_n;
      }
    }
    auto* out0 = pod.o0;

    if (k == 2048) {
      if (m <= 8) {
        const unsigned int ba_ctas =
            fused_ba ? static_cast<unsigned int>((ba_n + 1) >> 1) : 0u;
        const unsigned int gx = qpn_ctas + ba_ctas;
        if (alpha == 1.0f && num_outs <= 2) {
          auto* out1 = (num_outs == 2) ? pod.o1 : nullptr;
          const int out0_n = n_list[0];
          if (fused_ba && num_outs == 2) {
            int8_qpn8_tile16_k2048_m8_fast2_kernel<true, true>
                <<<gx, 256u, 0, cu_stream>>>(cw, sc, ah, out0, out1, baw, bo,
                                             ao, ba_n, out0_n, total_n, m);
          } else if (fused_ba) {
            int8_qpn8_tile16_k2048_m8_fast2_kernel<true, false>
                <<<gx, 256u, 0, cu_stream>>>(cw, sc, ah, out0, out1, baw, bo,
                                             ao, ba_n, out0_n, total_n, m);
          } else if (num_outs == 2) {
            int8_qpn8_tile16_k2048_m8_fast2_kernel<false, true>
                <<<gx, 256u, 0, cu_stream>>>(cw, sc, ah, out0, out1, baw, bo,
                                             ao, ba_n, out0_n, total_n, m);
          } else {
            int8_qpn8_tile16_k2048_m8_fast2_kernel<false, false>
                <<<gx, 256u, 0, cu_stream>>>(cw, sc, ah, out0, out1, baw, bo,
                                             ao, ba_n, out0_n, total_n, m);
          }
          OnecatStatus st =
              check_kernel_launch("int8_qpn8_tile16_k2048_m8_fast2_kernel");
          if (st != ONECAT_OK) return st;
          continue;
        }
        if (fused_ba && split_out) {
          int8_qpn8_tile16_k2048_m8_kernel<true, true>
              <<<gx, 256u, 0, cu_stream>>>(cw, sc, ah, out0, pod, baw, bo, ao,
                                           ba_n, total_n, m, alpha);
        } else if (fused_ba) {
          int8_qpn8_tile16_k2048_m8_kernel<true, false>
              <<<gx, 256u, 0, cu_stream>>>(cw, sc, ah, out0, pod, baw, bo, ao,
                                           ba_n, total_n, m, alpha);
        } else if (split_out) {
          int8_qpn8_tile16_k2048_m8_kernel<false, true>
              <<<gx, 256u, 0, cu_stream>>>(cw, sc, ah, out0, pod, baw, bo, ao,
                                           ba_n, total_n, m, alpha);
        } else {
          int8_qpn8_tile16_k2048_m8_kernel<false, false>
              <<<gx, 256u, 0, cu_stream>>>(cw, sc, ah, out0, pod, baw, bo, ao,
                                           ba_n, total_n, m, alpha);
        }
        OnecatStatus st =
            check_kernel_launch("int8_qpn8_tile16_k2048_m8_kernel");
        if (st != ONECAT_OK) return st;
        continue;
      }
      if (total_n < 1280) {
        OnecatStatus st = launch_int8_qpn8_wmma_sm70(
            cw, sc, ah, out0, pod, baw, bo, ao, ba_n, total_n, k, m, alpha,
            split_out, fused_ba, cu_stream);
        if (st != ONECAT_OK) return st;
        continue;
      }
      OnecatStatus st = launch_int8_qpn8_k2048_mbatch(
          cw, sc, ah, out0, pod, baw, bo, ao, ba_n, total_n, m, alpha, fused_ba,
          split_out, cu_stream);
      if (st != ONECAT_OK) return st;
      continue;
    }

    if (k == 2560 && ((reinterpret_cast<uintptr_t>(ah) & 15u) == 0u)) {
      const bool ba_2560 =
          fused_ba && ((reinterpret_cast<uintptr_t>(baw) & 15u) == 0u);
      OnecatStatus st = launch_int8_qpn8_k2560(
          ah, cw, sc, out0, pod, baw, bo, ao, ba_n, total_n, num_outs, m, alpha,
          split_out, ba_2560, cu_stream);
      if (st != ONECAT_OK) return st;
      if (fused_ba && !ba_2560) {
        const dim3 ba_grid(static_cast<unsigned int>(ba_n),
                           static_cast<unsigned int>(m), 1u);
        ba_gemv_generic_kernel<<<ba_grid, 256u, 0, cu_stream>>>(
            ah, baw, bo, ao, ba_n, m, k, alpha);
        st = check_kernel_launch("ba_gemv_generic_kernel");
        if (st != ONECAT_OK) return st;
      }
      continue;
    }

    if (m >= 9) {
      OnecatStatus st = launch_int8_qpn8_wmma_sm70(
          cw, sc, ah, out0, pod, baw, bo, ao, ba_n, total_n, k, m, alpha,
          split_out, fused_ba, cu_stream);
      if (st != ONECAT_OK) return st;
      continue;
    }

    OnecatStatus st = launch_int8_qpn8_non2048(ah, cw, sc, out0, pod, total_n,
                                               m, k, alpha, split_out,
                                               cu_stream);
    if (st != ONECAT_OK) return st;
    if (fused_ba) {
      const dim3 ba_grid(static_cast<unsigned int>(ba_n),
                         static_cast<unsigned int>(m), 1u);
      ba_gemv_generic_kernel<<<ba_grid, 256u, 0, cu_stream>>>(
          ah, baw, bo, ao, ba_n, m, k, alpha);
      st = check_kernel_launch("ba_gemv_generic_kernel");
      if (st != ONECAT_OK) return st;
    }
  }
  return ONECAT_OK;
}
