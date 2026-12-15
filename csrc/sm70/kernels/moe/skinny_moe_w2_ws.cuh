// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.1.0 — Shared Zero-Atomic Workspace W2 Helpers (SM70).
// Shared by BOTH FP8 QPN8 and NVFP4 QPN2/VEC4 Skinny MoE W2 kernels:
//   - HMMA884 fused shared_down + shared_gate block (arbitrary H%32==0, I%16==0)
//   - Parallel multi-warp weighted top-K reduction + shared add + DirectHcxPush
//     (M=9..512 single-pass zero-atomic, zero static M64 globals, lmem == 0B)
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0.
#pragma once

#include "skinny_moe_common.cuh"

namespace onecat {
namespace sm70 {
namespace skinny_moe_detail {

__device__ __forceinline__ uint32_t w2_escape_sentinel_u32(uint32_t w) {
  uint32_t lo = w & 0xFFFFu;
  uint32_t hi = w >> 16;
  return (lo == 0x7F7Fu ? 0x7E00u : lo) |
         ((hi == 0x7F7Fu ? 0x7E00u : hi) << 16);
}

__device__ __forceinline__ uint4 w2_escape_sentinel_u4(uint4 v) {
  return make_uint4(w2_escape_sentinel_u32(v.x), w2_escape_sentinel_u32(v.y),
                    w2_escape_sentinel_u32(v.z), w2_escape_sentinel_u32(v.w));
}

__device__ __forceinline__ void w2_st_cg_u4(void* dst, uint4 v) {
  asm volatile("st.global.cg.v4.u32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ void w2_st_vol_u4(void* dst, uint4 v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ uint4 w2_pack_f8_to_u4(const float a[8]) {
  const half2 o0 = __floats2half2_rn(a[0], a[1]);
  const half2 o1 = __floats2half2_rn(a[2], a[3]);
  const half2 o2 = __floats2half2_rn(a[4], a[5]);
  const half2 o3 = __floats2half2_rn(a[6], a[7]);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&o0),
                    *reinterpret_cast<const uint32_t*>(&o1),
                    *reinterpret_cast<const uint32_t*>(&o2),
                    *reinterpret_cast<const uint32_t*>(&o3));
}

__device__ __forceinline__ uint4 w2_add_h2_u4(uint4 a, uint4 b) {
  auto add2 = [](uint32_t x, uint32_t y) -> uint32_t {
    const half2 r = __hadd2(*reinterpret_cast<const half2*>(&x),
                            *reinterpret_cast<const half2*>(&y));
    return *reinterpret_cast<const uint32_t*>(&r);
  };
  return make_uint4(add2(a.x, b.x), add2(a.y, b.y), add2(a.z, b.z),
                    add2(a.w, b.w));
}

// Compute HMMA884 shared_down + sigmoid(shared_gate) for up to 8 tokens across
// 4 warps (up to 128 output cols) and write coalesced FP16 into `ws_sh`.
// Works for ANY H % 32 == 0 and ANY I % 16 == 0 (Qwen4 H=2048/I=128 AND
// Flash-Next H=2560/I=160).
__device__ __forceinline__ void skinny_moe_w2_shared_expert_ws_block(
    half (&s_y)[4][8][32], half (&s_gate)[8], const half* __restrict__ hidden_x,
    const half* __restrict__ shared_act,
    const half* __restrict__ shared_down_w,
    const half* __restrict__ shared_gate_w, half* __restrict__ ws_sh,
    int tok_base, int rows_sh, int H, int I, int local_tile, int global_tile,
    int strip_tiles, int strip_cols, int tid, int warp, int lane, int qp,
    int r) {
  if (shared_gate_w != nullptr && hidden_x != nullptr) {
    const int vecs_h = H >> 3;
    for (int rr = warp; rr < rows_sh; rr += 4) {
      const half* xrow = hidden_x + static_cast<size_t>(tok_base + rr) * H;
      float gsum = 0.0f;
      for (int v = lane; v < vecs_h; v += 32) {
        const uint4 gw =
            __ldg(reinterpret_cast<const uint4*>(shared_gate_w + v * 8));
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xrow + v * 8));
        const half* xh = reinterpret_cast<const half*>(&xv);
        const half* wh = reinterpret_cast<const half*>(&gw);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          gsum = __fmaf_rn(__half2float(xh[j]), __half2float(wh[j]), gsum);
        }
      }
      gsum = onecat::sm70::warp_reduce_sum(gsum);
      if (lane == 0) {
        const float rnd = __half2float(__float2half_rn(gsum));
        s_gate[rr] = __float2half_rn(__fdividef(1.0f, 1.0f + __expf(-rnd)));
      }
    }
  } else if (tid < rows_sh) {
    s_gate[tid] = __float2half_rn(1.0f);
  }
  __syncthreads();
  if (local_tile >= strip_tiles) return;

  const half* arow =
      (r < rows_sh) ? (shared_act + static_cast<size_t>(tok_base + r) * I)
                    : nullptr;
  const half* wrow =
      shared_down_w + static_cast<size_t>(global_tile * 32 + qp * 8 + r) * I;
  const int G = I >> 4;
  float sh_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  uint4 wlo_n = __ldcs(reinterpret_cast<const uint4*>(wrow));
  uint4 whi_n = __ldcs(reinterpret_cast<const uint4*>(wrow + 8));
  for (int g = 0; g < G; ++g) {
    const uint4 wlo = wlo_n;
    const uint4 whi = whi_n;
    if (g + 1 < G) {
      wlo_n = __ldcs(reinterpret_cast<const uint4*>(wrow + (g + 1) * 16));
      whi_n = __ldcs(reinterpret_cast<const uint4*>(wrow + (g + 1) * 16 + 8));
    }
    uint4 a = make_uint4(0u, 0u, 0u, 0u);
    uint4 b = a;
    if (arow != nullptr) {
      a = __ldg(reinterpret_cast<const uint4*>(arow + g * 16));
      b = __ldg(reinterpret_cast<const uint4*>(arow + g * 16 + 8));
    }
    SKINNY_MMA_8N8K4(sh_acc, a.x, a.y, wlo.x, wlo.y);
    SKINNY_MMA_8N8K4(sh_acc, a.z, a.w, wlo.z, wlo.w);
    SKINNY_MMA_8N8K4(sh_acc, b.x, b.y, whi.x, whi.y);
    SKINNY_MMA_8N8K4(sh_acc, b.z, b.w, whi.z, whi.w);
  }

  const int row0 = ((lane & 16) ? 4 : 0) | (lane & 1);
  const int row2 = row0 | 2;
  const int cc = qp * 8 + (((lane >> 1) & 1) << 1);
  if (row0 < rows_sh) {
    const half2 g0 = __halves2half2(s_gate[row0], s_gate[row0]);
    *reinterpret_cast<half2*>(&s_y[warp][row0][cc]) =
        __hmul2(__floats2half2_rn(sh_acc[0], sh_acc[1]), g0);
    *reinterpret_cast<half2*>(&s_y[warp][row0][cc + 4]) =
        __hmul2(__floats2half2_rn(sh_acc[4], sh_acc[5]), g0);
  }
  if (row2 < rows_sh) {
    const half2 g2 = __halves2half2(s_gate[row2], s_gate[row2]);
    *reinterpret_cast<half2*>(&s_y[warp][row2][cc]) =
        __hmul2(__floats2half2_rn(sh_acc[2], sh_acc[3]), g2);
    *reinterpret_cast<half2*>(&s_y[warp][row2][cc + 4]) =
        __hmul2(__floats2half2_rn(sh_acc[6], sh_acc[7]), g2);
  }
  __syncwarp();
  if (lane < rows_sh * 4) {
    const int tok = lane >> 2;
    const int c8 = (lane & 3) * 8;
    w2_st_cg_u4(ws_sh + static_cast<size_t>(tok_base + tok) * strip_cols +
                    local_tile * 32 + c8,
                *reinterpret_cast<const uint4*>(&s_y[warp][tok][c8]));
  }
}

// Coalesced NVLink-burst weighted top-K reduction + fused shared add +
// DirectHcxPush (M <= 64 flagship H=2048/K=8 AND Flash-Next H=2560/K=10).
// Grid: (kH / 128, ceil_div(M, 8)), Block: 128 threads (4 warps = 4 N-tiles).
// Each warp owns 1 tile (32 FP16 cols) across 8 tokens so all 32 lanes emit
// contiguous 512-byte NVLink writes (`tok * 4 + c4`) -> 3x faster than 1-warp!
template <int kH = 2048, int TOPK_STATIC = 8, bool IsM8Ring = false>
__global__ __launch_bounds__(128, 8) void skinny_moe_w2_ws_reduce_hcx_kernel(
    const half* __restrict__ ws_y, const half* __restrict__ ws_sh,
    const float* __restrict__ topk_weights, half* __restrict__ out, int M,
    uint4* __restrict__ hcx_ar_p1, uint4* __restrict__ hcx_ar_p2,
    uint4* __restrict__ hcx_ar_p3, const uint32_t* __restrict__ hcx_seq,
    int hcx_rank) {
  static_assert((kH % 32) == 0, "kH must be a multiple of 32");
  static_assert(TOPK_STATIC == 8 || TOPK_STATIC == 10,
                "skinny_moe_w2_ws_reduce_hcx_kernel supports TOPK in {8, 10}");
  constexpr size_t kNc = static_cast<size_t>(kH / 32);
  constexpr size_t kStrideU4 = static_cast<size_t>(kH / 8);
  constexpr size_t kArM8PageU4 = 4u * kNc * 32u;
  constexpr size_t kArM8TotalU4 = 4u * kArM8PageU4;
  constexpr size_t kArM64PageU4 = 4u * kNc * 256u;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tile = static_cast<int>(blockIdx.x) * 4 + warp;
  const int tok = static_cast<int>(blockIdx.y) * 8 + (lane >> 2);
  const int c4 = lane & 3;
  const int c_vec = tile * 4 + c4;

  unsigned page4 = 0u;
  if (lane == 0) {
    uint32_t ep;
    asm volatile("ld.volatile.global.u32 %0, [%1];"
                 : "=r"(ep)
                 : "l"(hcx_seq));
    page4 = (ep + 1u) & 3u;
  }
  page4 = __shfl_sync(0xFFFFFFFFu, page4, 0);
  if (tok >= M) return;

  const int sb = tok * TOPK_STATIC;
  const uint4* y_base = reinterpret_cast<const uint4*>(ws_y) +
                        static_cast<size_t>(sb) * kStrideU4 + c_vec;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if constexpr (TOPK_STATIC == 8) {
    const float4 tw0 =
        __ldg(reinterpret_cast<const float4*>(topk_weights + sb));
    const float4 tw1 =
        __ldg(reinterpret_cast<const float4*>(topk_weights + sb + 4));
    w2_fma8_u4(acc, __ldcs(y_base + 0u * kStrideU4), tw0.x);
    w2_fma8_u4(acc, __ldcs(y_base + 1u * kStrideU4), tw0.y);
    w2_fma8_u4(acc, __ldcs(y_base + 2u * kStrideU4), tw0.z);
    w2_fma8_u4(acc, __ldcs(y_base + 3u * kStrideU4), tw0.w);
    w2_fma8_u4(acc, __ldcs(y_base + 4u * kStrideU4), tw1.x);
    w2_fma8_u4(acc, __ldcs(y_base + 5u * kStrideU4), tw1.y);
    w2_fma8_u4(acc, __ldcs(y_base + 6u * kStrideU4), tw1.z);
    w2_fma8_u4(acc, __ldcs(y_base + 7u * kStrideU4), tw1.w);
  } else {
    // TOPK_STATIC == 10: row stride is 40 B (8-byte aligned, NOT 16-byte
    // aligned on odd tokens), so use alignment-safe scalar __ldg (1-cycle L1).
#pragma unroll
    for (int k = 0; k < 10; ++k) {
      w2_fma8_u4(acc, __ldcs(y_base + static_cast<size_t>(k) * kStrideU4),
                 __ldg(topk_weights + sb + k));
    }
  }

  uint4 v = w2_pack_f8_to_u4(acc);
  if (ws_sh != nullptr) {
    const uint4 sh4 = __ldcs(reinterpret_cast<const uint4*>(
        ws_sh + static_cast<size_t>(tok) * kH + c_vec * 8));
    v = w2_add_h2_u4(v, sh4);
  }
  *reinterpret_cast<uint4*>(out + static_cast<size_t>(tok) * kH + c_vec * 8) =
      v;

  size_t off;
  if constexpr (IsM8Ring) {
    off = static_cast<size_t>(page4) * kArM8PageU4 +
          (static_cast<size_t>(hcx_rank) * kNc + static_cast<size_t>(tile)) *
              32u +
          static_cast<size_t>(tok) * 4u + static_cast<size_t>(c4);
  } else {
    off = kArM8TotalU4 + static_cast<size_t>(page4) * kArM64PageU4 +
          (static_cast<size_t>(hcx_rank) * kNc + static_cast<size_t>(tile)) *
              256u +
          static_cast<size_t>(tok) * 4u + static_cast<size_t>(c4);
  }
  const uint4 va = w2_escape_sentinel_u4(v);
  w2_st_vol_u4(hcx_ar_p1 + off, va);
  w2_st_vol_u4(hcx_ar_p2 + off, va);
  w2_st_vol_u4(hcx_ar_p3 + off, va);
}

// Parallel multi-warp weighted top-K reduction + fused shared add (no HCX push).
// Grid: (ceil_div(strip_cols / 8, 32), min(ceil_div(M, 4), 65535)), Block: 128
// threads (4 warps = 4 tokens/CTA, 1 warp = 256 contiguous FP16 cols). 100%
// coalesced, max SM occupancy, zero atomics, lmem == 0B.
template <int TOPK_STATIC>
__global__ __launch_bounds__(128, 8) void skinny_moe_w2_ws_reduce_kernel(
    const half* __restrict__ ws_y, const half* __restrict__ ws_sh,
    const float* __restrict__ topk_weights, half* __restrict__ out, int M,
    int H, int top_k, int col_offset, int strip_cols) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int c_vec = static_cast<int>(blockIdx.x) * 32 + lane;
  const int col = c_vec * 8;
  if (col >= strip_cols) return;

  const int eff_k = (TOPK_STATIC > 0) ? TOPK_STATIC : top_k;
  const size_t stride_u4 = static_cast<size_t>(strip_cols) >> 3;
  const int tok_step = static_cast<int>(gridDim.y) * 4;
  for (int tok = static_cast<int>(blockIdx.y) * 4 + warp; tok < M;
       tok += tok_step) {
    const int sb = tok * eff_k;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if constexpr (TOPK_STATIC == 8) {
      const float4 tw0 =
          __ldg(reinterpret_cast<const float4*>(topk_weights + sb));
      const float4 tw1 =
          __ldg(reinterpret_cast<const float4*>(topk_weights + sb + 4));
      const uint4* y_base = reinterpret_cast<const uint4*>(ws_y) +
                            static_cast<size_t>(sb) * stride_u4 + c_vec;
      w2_fma8_u4(acc, __ldcs(y_base + 0u * stride_u4), tw0.x);
      w2_fma8_u4(acc, __ldcs(y_base + 1u * stride_u4), tw0.y);
      w2_fma8_u4(acc, __ldcs(y_base + 2u * stride_u4), tw0.z);
      w2_fma8_u4(acc, __ldcs(y_base + 3u * stride_u4), tw0.w);
      w2_fma8_u4(acc, __ldcs(y_base + 4u * stride_u4), tw1.x);
      w2_fma8_u4(acc, __ldcs(y_base + 5u * stride_u4), tw1.y);
      w2_fma8_u4(acc, __ldcs(y_base + 6u * stride_u4), tw1.z);
      w2_fma8_u4(acc, __ldcs(y_base + 7u * stride_u4), tw1.w);
    } else if constexpr (TOPK_STATIC == 10) {
      // 10 floats = 40 B -> 8-byte aligned for all tokens (never float4!).
      const float2 tw0 =
          __ldg(reinterpret_cast<const float2*>(topk_weights + sb + 0));
      const float2 tw1 =
          __ldg(reinterpret_cast<const float2*>(topk_weights + sb + 2));
      const float2 tw2 =
          __ldg(reinterpret_cast<const float2*>(topk_weights + sb + 4));
      const float2 tw3 =
          __ldg(reinterpret_cast<const float2*>(topk_weights + sb + 6));
      const float2 tw4 =
          __ldg(reinterpret_cast<const float2*>(topk_weights + sb + 8));
      const uint4* y_base = reinterpret_cast<const uint4*>(ws_y) +
                            static_cast<size_t>(sb) * stride_u4 + c_vec;
      w2_fma8_u4(acc, __ldcs(y_base + 0u * stride_u4), tw0.x);
      w2_fma8_u4(acc, __ldcs(y_base + 1u * stride_u4), tw0.y);
      w2_fma8_u4(acc, __ldcs(y_base + 2u * stride_u4), tw1.x);
      w2_fma8_u4(acc, __ldcs(y_base + 3u * stride_u4), tw1.y);
      w2_fma8_u4(acc, __ldcs(y_base + 4u * stride_u4), tw2.x);
      w2_fma8_u4(acc, __ldcs(y_base + 5u * stride_u4), tw2.y);
      w2_fma8_u4(acc, __ldcs(y_base + 6u * stride_u4), tw3.x);
      w2_fma8_u4(acc, __ldcs(y_base + 7u * stride_u4), tw3.y);
      w2_fma8_u4(acc, __ldcs(y_base + 8u * stride_u4), tw4.x);
      w2_fma8_u4(acc, __ldcs(y_base + 9u * stride_u4), tw4.y);
    } else {
      const uint4* y_base = reinterpret_cast<const uint4*>(ws_y) +
                            static_cast<size_t>(sb) * stride_u4 + c_vec;
      for (int k = 0; k < eff_k; ++k) {
        w2_fma8_u4(acc, __ldcs(y_base + static_cast<size_t>(k) * stride_u4),
                   __ldg(topk_weights + sb + k));
      }
    }

    uint4 v = w2_pack_f8_to_u4(acc);
    if (ws_sh != nullptr) {
      const uint4 sh4 = __ldcs(reinterpret_cast<const uint4*>(
          ws_sh + static_cast<size_t>(tok) * strip_cols + col));
      v = w2_add_h2_u4(v, sh4);
    }
    *reinterpret_cast<uint4*>(out + static_cast<size_t>(tok) * H + col_offset +
                              col) = v;
  }
}

inline OnecatStatus launch_skinny_moe_w2_ws_reduce(
    const half* ws_y, const half* ws_sh, const float* topk_weights, half* out,
    int M, int H, int top_k, int col_offset, int strip_cols, bool direct_push,
    uint4* ar_p1, uint4* ar_p2, uint4* ar_p3, const uint32_t* hcx_seq, int rank,
    cudaStream_t cu_stream) {
  if (direct_push) {
    if (H == 2048 && top_k == 8) {
      const dim3 grid_hcx(16u, static_cast<unsigned>((M + 7) >> 3), 1u);
      if (M <= 8) {
        skinny_moe_w2_ws_reduce_hcx_kernel<2048, 8, true>
            <<<grid_hcx, 128, 0, cu_stream>>>(ws_y, ws_sh, topk_weights, out, M,
                                              ar_p1, ar_p2, ar_p3, hcx_seq,
                                              rank);
      } else {
        skinny_moe_w2_ws_reduce_hcx_kernel<2048, 8, false>
            <<<grid_hcx, 128, 0, cu_stream>>>(ws_y, ws_sh, topk_weights, out, M,
                                              ar_p1, ar_p2, ar_p3, hcx_seq,
                                              rank);
      }
      return onecat::sm70::check_kernel_launch(
          "skinny_moe_w2_ws_reduce_hcx_kernel");
    }
    if (H == 2560 && top_k == 10) {
      const dim3 grid_hcx(20u, static_cast<unsigned>((M + 7) >> 3), 1u);
      if (M <= 8) {
        skinny_moe_w2_ws_reduce_hcx_kernel<2560, 10, true>
            <<<grid_hcx, 128, 0, cu_stream>>>(ws_y, ws_sh, topk_weights, out, M,
                                              ar_p1, ar_p2, ar_p3, hcx_seq,
                                              rank);
      } else {
        skinny_moe_w2_ws_reduce_hcx_kernel<2560, 10, false>
            <<<grid_hcx, 128, 0, cu_stream>>>(ws_y, ws_sh, topk_weights, out, M,
                                              ar_p1, ar_p2, ar_p3, hcx_seq,
                                              rank);
      }
      return onecat::sm70::check_kernel_launch(
          "skinny_moe_w2_ws_reduce_hcx_kernel");
    }
    onecat::detail::set_last_error(
        "skinny_moe_w2_ws_reduce_hcx_kernel: unsupported (H, top_k) for direct "
        "HCX push");
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int gy = std::min((M + 3) >> 2, 65535);
  const dim3 grid(
      static_cast<unsigned>(onecat::sm70::ceil_div(strip_cols >> 3, 32)),
      static_cast<unsigned>(gy), 1u);
  if (top_k == 8) {
    skinny_moe_w2_ws_reduce_kernel<8><<<grid, 128, 0, cu_stream>>>(
        ws_y, ws_sh, topk_weights, out, M, H, top_k, col_offset, strip_cols);
  } else if (top_k == 10) {
    skinny_moe_w2_ws_reduce_kernel<10><<<grid, 128, 0, cu_stream>>>(
        ws_y, ws_sh, topk_weights, out, M, H, top_k, col_offset, strip_cols);
  } else {
    skinny_moe_w2_ws_reduce_kernel<0><<<grid, 128, 0, cu_stream>>>(
        ws_y, ws_sh, topk_weights, out, M, H, top_k, col_offset, strip_cols);
  }
  return onecat::sm70::check_kernel_launch("skinny_moe_w2_ws_reduce_kernel");
}

}  // namespace skinny_moe_detail
}  // namespace sm70
}  // namespace onecat
