// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 SM70 Exact-FP16 M16 Packed HMMA884 GEMM (9 <= M <= 32).
// Reads the EXACT SAME M8-packed weights [N/Tile, K/16, Tile, 16] with 2x8-row
// A-group weight reuse (half weight HBM bandwidth at M=9..16; 2 waves for
// M=17..32). Zero extra VRAM, regs <= 128, lmem == 0B, 0-ULP Clamped-ReLU^2.
#pragma once

#include "fp16_gemm_common.cuh"
#include "fp8_gemm_common.cuh"

namespace onecat::sm70::fp16_detail {

static __device__ __forceinline__ float m8_clamped_relu2(float x, float lim) {
  const float xf = __half2float(__float2half_rn(x));
  if (isnan(xf)) return xf;
  if (xf <= 0.0f) return 0.0f;
  const float c = (lim > 0.0f) ? (lim * tanhf(xf / lim)) : xf;
  if (isnan(c)) return c;
  const float r = fmaxf(0.0f, __half2float(__float2half_rn(c)));
  return r * r;
}

template <int Warps, int Tile, bool kSplitOut, bool kExtraEpi>
__global__ __launch_bounds__(Warps * 32,
                             (Warps == 16) ? 1 : ((Warps == 4) ? 4 : 2))
void fp16_m16_packed_kernel(void* __restrict__ output_raw,
                            onecat::sm70::fp8_detail::SplitOutPod split_pod,
                            const half* __restrict__ input,
                            const half* __restrict__ input1,
                            const half* __restrict__ weight, int m, int n,
                            int k, int k0, int k1, int a_row_stride,
                            int a1_row_stride, float alpha, float beta,
                            float clamp_limit, int out_fp32) {
  constexpr int SplitPerWarp = (Tile == 8) ? 4 : ((Tile == 16) ? 2 : 1);
  constexpr int Split = Warps * SplitPerWarp;
  __shared__ float partials[Split][16 * Tile];

  const int m_base = static_cast<int>(blockIdx.y) * 16;
  const int m_local = min(16, m - m_base);
  if (m_local <= 0) return;
  const bool has_g1 = (m_local > 8);

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int quad = (lane >> 2) & 3;
  const int split = warp * SplitPerWarp +
                    ((Tile == 8) ? quad : ((Tile == 16) ? (quad >> 1) : 0));
  const int slot =
      (Tile == 8) ? ((lane & 3) | ((lane & 16) >> 2))
                  : ((Tile == 16) ? ((lane & 7) | ((lane & 16) >> 1)) : lane);
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int row0 = m_base + row;
  const int row1 = m_base + 8 + row;
  const int groups = k >> 4;
  const int count = groups / Split;
  const int begin = split * count;

  const bool k_concat_a = (!kSplitOut) && kExtraEpi && (input1 != nullptr);
  const bool n_split_a = kSplitOut && kExtraEpi && (input1 != nullptr) &&
                         (static_cast<int>(blockIdx.x) * Tile >= k0);
  const half* my_x_base = n_split_a ? input1 : input;
  const int lda0 = n_split_a
                       ? ((a1_row_stride > 0) ? a1_row_stride : k)
                       : ((a_row_stride > 0) ? a_row_stride
                                             : (k_concat_a ? k0 : k));
  const int lda1 = (a1_row_stride > 0) ? a1_row_stride : k1;
  const int g0 = k0 >> 4;
  const int g01 = (k0 + k1) >> 4;

  const size_t w_step = static_cast<size_t>(Tile) * 16u;
  const half* w_ptr =
      weight +
      ((static_cast<size_t>(blockIdx.x) * groups + begin) * Tile + slot) * 16;
  const half* x0_r0 =
      (row0 < m) ? (my_x_base + static_cast<size_t>(row0) * lda0) : nullptr;
  const half* x0_r1 =
      (row1 < m) ? (my_x_base + static_cast<size_t>(row1) * lda0) : nullptr;
  const half* x1_r0 =
      (k_concat_a && row0 < m) ? (input1 + static_cast<size_t>(row0) * lda1)
                               : nullptr;
  const half* x1_r1 =
      (k_concat_a && row1 < m) ? (input1 + static_cast<size_t>(row1) * lda1)
                               : nullptr;
  const half* xp0 = (x0_r0 != nullptr) ? (x0_r0 + begin * 16) : nullptr;
  const half* xp1 = (x0_r1 != nullptr) ? (x0_r1 + begin * 16) : nullptr;

  auto resolve_xp = [&](int g, const half* r0_p, const half* r1_p,
                        const half* cur_p) -> const half* {
    if constexpr (!kSplitOut && kExtraEpi) {
      if (input1 != nullptr) {
        if (r0_p == nullptr) return nullptr;
        if (g < g0) return r0_p + g * 16;
        if (g < g01) return r1_p + (g - g0) * 16;
        return nullptr;
      }
    }
    return cur_p;
  };

  float acc0[8] = {};
  float acc1[8] = {};

  if (count > 0) {
    uint4 w0 = __ldcs(reinterpret_cast<const uint4*>(w_ptr));
    uint4 w1 = __ldcs(reinterpret_cast<const uint4*>(w_ptr + 8));
    if (has_g1) {
#pragma unroll 1
      for (int i = 0; i < count; ++i) {
        const half* p0 = resolve_xp(begin + i, x0_r0, x1_r0, xp0);
        const half* p1 = resolve_xp(begin + i, x0_r1, x1_r1, xp1);
        uint4 nw0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 nw1 = make_uint4(0u, 0u, 0u, 0u);
        if (i + 1 < count) {
          w_ptr += w_step;
          nw0 = __ldcs(reinterpret_cast<const uint4*>(w_ptr));
          nw1 = __ldcs(reinterpret_cast<const uint4*>(w_ptr + 8));
        }
        const uint4 a0_lo = (p0 != nullptr)
                                ? __ldg(reinterpret_cast<const uint4*>(p0))
                                : make_uint4(0u, 0u, 0u, 0u);
        const uint4 a1_lo = (p1 != nullptr)
                                ? __ldg(reinterpret_cast<const uint4*>(p1))
                                : make_uint4(0u, 0u, 0u, 0u);
        FP16_MMA_8N8K4(acc0, a0_lo.x, a0_lo.y, w0.x, w0.y);
        FP16_MMA_8N8K4(acc1, a1_lo.x, a1_lo.y, w0.x, w0.y);
        FP16_MMA_8N8K4(acc0, a0_lo.z, a0_lo.w, w0.z, w0.w);
        FP16_MMA_8N8K4(acc1, a1_lo.z, a1_lo.w, w0.z, w0.w);

        const uint4 a0_hi = (p0 != nullptr)
                                ? __ldg(reinterpret_cast<const uint4*>(p0 + 8))
                                : make_uint4(0u, 0u, 0u, 0u);
        const uint4 a1_hi = (p1 != nullptr)
                                ? __ldg(reinterpret_cast<const uint4*>(p1 + 8))
                                : make_uint4(0u, 0u, 0u, 0u);
        FP16_MMA_8N8K4(acc0, a0_hi.x, a0_hi.y, w1.x, w1.y);
        FP16_MMA_8N8K4(acc1, a1_hi.x, a1_hi.y, w1.x, w1.y);
        FP16_MMA_8N8K4(acc0, a0_hi.z, a0_hi.w, w1.z, w1.w);
        FP16_MMA_8N8K4(acc1, a1_hi.z, a1_hi.w, w1.z, w1.w);
        if (xp0 != nullptr) xp0 += 16;
        if (xp1 != nullptr) xp1 += 16;
        w0 = nw0;
        w1 = nw1;
      }
    } else {
#pragma unroll 1
      for (int i = 0; i < count; ++i) {
        const half* p0 = resolve_xp(begin + i, x0_r0, x1_r0, xp0);
        uint4 nw0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 nw1 = make_uint4(0u, 0u, 0u, 0u);
        if (i + 1 < count) {
          w_ptr += w_step;
          nw0 = __ldcs(reinterpret_cast<const uint4*>(w_ptr));
          nw1 = __ldcs(reinterpret_cast<const uint4*>(w_ptr + 8));
        }
        const uint4 a0_lo = (p0 != nullptr)
                                ? __ldg(reinterpret_cast<const uint4*>(p0))
                                : make_uint4(0u, 0u, 0u, 0u);
        FP16_MMA_8N8K4(acc0, a0_lo.x, a0_lo.y, w0.x, w0.y);
        FP16_MMA_8N8K4(acc0, a0_lo.z, a0_lo.w, w0.z, w0.w);
        const uint4 a0_hi = (p0 != nullptr)
                                ? __ldg(reinterpret_cast<const uint4*>(p0 + 8))
                                : make_uint4(0u, 0u, 0u, 0u);
        FP16_MMA_8N8K4(acc0, a0_hi.x, a0_hi.y, w1.x, w1.y);
        FP16_MMA_8N8K4(acc0, a0_hi.z, a0_hi.w, w1.z, w1.w);
        if (xp0 != nullptr) xp0 += 16;
        w0 = nw0;
        w1 = nw1;
      }
    }
  }

  const int tile_quad = (Tile == 8) ? 0 : ((Tile == 16) ? (quad & 1) : quad);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int out_row = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
    const int out_col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
    partials[split][out_row * Tile + tile_quad * 8 + out_col] = acc0[i];
    if (has_g1) {
      partials[split][(out_row + 8) * Tile + tile_quad * 8 + out_col] = acc1[i];
    }
  }
  __syncthreads();

  for (int element = static_cast<int>(threadIdx.x); element < m_local * Tile;
       element += static_cast<int>(blockDim.x)) {
    float value = 0.0f;
#pragma unroll
    for (int part = 0; part < Split; ++part) {
      value += partials[part][element];
    }
    value *= alpha;
    const int out_row = element / Tile;
    const int global_row = m_base + out_row;
    const int out_col = element - out_row * Tile;
    const int gcol = static_cast<int>(blockIdx.x) * Tile + out_col;
    if constexpr (kSplitOut) {
      void* dst = nullptr;
      int ld = 0;
      int lcol = 0;
      int s_idx = 0;
      if (gcol < split_pod.e0) {
        dst = split_pod.o0; ld = split_pod.n0; lcol = gcol; s_idx = 0;
      } else if (gcol < split_pod.e1) {
        dst = split_pod.o1; ld = split_pod.n1; lcol = gcol - split_pod.e0; s_idx = 1;
      } else if (gcol < split_pod.e2) {
        dst = split_pod.o2; ld = split_pod.n2; lcol = gcol - split_pod.e1; s_idx = 2;
      } else if (gcol < split_pod.e3) {
        dst = split_pod.o3; ld = split_pod.n3; lcol = gcol - split_pod.e2; s_idx = 3;
      } else if (gcol < split_pod.e4) {
        dst = split_pod.o4; ld = split_pod.n4; lcol = gcol - split_pod.e3; s_idx = 4;
      }
      if (dst != nullptr) {
        const size_t off = static_cast<size_t>(global_row) * ld + lcol;
        if ((out_fp32 & (1 << s_idx)) != 0) {
          static_cast<float*>(dst)[off] = value;
        } else {
          if constexpr (kExtraEpi) {
            if (clamp_limit != 0.0f && (k0 == 0 || gcol >= k0)) {
              value = m8_clamped_relu2(value, clamp_limit);
            }
          }
          static_cast<half*>(dst)[off] = __float2half_rn(value);
        }
      }
    } else {
      const size_t off = static_cast<size_t>(global_row) * n + gcol;
      if constexpr (kExtraEpi) {
        if (out_fp32 != 0) {
          static_cast<float*>(output_raw)[off] = value;
        } else {
          if (clamp_limit != 0.0f) {
            value = m8_clamped_relu2(value, clamp_limit);
          }
          auto* out_h = static_cast<half*>(output_raw);
          if (beta != 0.0f) {
            value += beta * __half2float(out_h[off]);
          }
          out_h[off] = __float2half_rn(value);
        }
      } else {
        static_cast<half*>(output_raw)[off] = __float2half_rn(value);
      }
    }
  }
}

inline OnecatStatus launch_fp16_m16_packed(
    void* c, const half* ah, const half* a1h, const half* wh, int m, int n,
    int k, int k0, int k1, int tile, int warps, int a_row_stride,
    int a1_row_stride, float alpha, float beta, float clamp_limit, int out_fp32,
    bool extra, cudaStream_t cu_stream) {
  onecat::sm70::fp8_detail::SplitOutPod dummy{};
  const unsigned int gy = static_cast<unsigned int>((m + 15) / 16);
#define LAUNCH_M16(W, T, E)                                                    \
  fp16_m16_packed_kernel<W, T, false, E>                                       \
      <<<dim3(static_cast<unsigned int>(n / T), gy), W * 32, 0, cu_stream>>>(  \
          c, dummy, ah, a1h, wh, m, n, k, k0, k1, a_row_stride, a1_row_stride, \
          alpha, beta, clamp_limit, out_fp32)
#define DISPATCH_M16(E)                                                        \
  do {                                                                         \
    if (warps == 4) { LAUNCH_M16(4, 32, E); }                                  \
    else if (tile == 8 && warps == 8) { LAUNCH_M16(8, 8, E); }                 \
    else if (tile == 8 && warps == 16) { LAUNCH_M16(16, 8, E); }               \
    else if (tile == 16 && warps == 8) { LAUNCH_M16(8, 16, E); }               \
    else if (tile == 16 && warps == 16) { LAUNCH_M16(16, 16, E); }             \
    else if (tile == 32 && warps == 8) { LAUNCH_M16(8, 32, E); }               \
    else { LAUNCH_M16(16, 32, E); }                                            \
  } while (0)
  if (!extra) { DISPATCH_M16(false); } else { DISPATCH_M16(true); }
#undef DISPATCH_M16
#undef LAUNCH_M16
  return onecat::sm70::check_kernel_launch("fp16_m16_packed_kernel");
}

inline OnecatStatus launch_fp16_m16_packed_split(
    onecat::sm70::fp8_detail::SplitOutPod pod, const half* ah, const half* a1h,
    const half* wh, int m, int total_n, int k, int k0, int tile, int warps,
    int a_row_stride, int a1_row_stride, float alpha, float clamp_limit,
    int out_fp32, bool extra, cudaStream_t cu_stream) {
  const unsigned int gy = static_cast<unsigned int>((m + 15) / 16);
#define LAUNCH_M16_S(W, T, E)                                                  \
  fp16_m16_packed_kernel<W, T, true, E>                                        \
      <<<dim3(static_cast<unsigned int>(total_n / T), gy), W * 32, 0,          \
         cu_stream>>>(nullptr, pod, ah, a1h, wh, m, total_n, k, k0, 0,         \
                      a_row_stride, a1_row_stride, alpha, 0.0f, clamp_limit,   \
                      out_fp32)
#define DISPATCH_M16_S(E)                                                      \
  do {                                                                         \
    if (tile == 8 && warps == 8) { LAUNCH_M16_S(8, 8, E); }                    \
    else if (tile == 8 && warps == 16) { LAUNCH_M16_S(16, 8, E); }             \
    else if (tile == 16 && warps == 8) { LAUNCH_M16_S(8, 16, E); }             \
    else if (tile == 16 && warps == 16) { LAUNCH_M16_S(16, 16, E); }           \
    else if (tile == 32 && warps == 8) { LAUNCH_M16_S(8, 32, E); }             \
    else { LAUNCH_M16_S(16, 32, E); }                                          \
  } while (0)
  if (!extra) { DISPATCH_M16_S(false); } else { DISPATCH_M16_S(true); }
#undef DISPATCH_M16_S
#undef LAUNCH_M16_S
  return onecat::sm70::check_kernel_launch("fp16_m16_packed_split_kernel");
}

}  // namespace onecat::sm70::fp16_detail
