// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 mHC M8 Packed & 1-Hop TP4 FP16 Weight Packers (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "hc_common.cuh"

namespace {

using onecat::sm70::hc_detail::fast_sigmoid_f32;
using onecat::sm70::hc_detail::silu_f32;

// ============================================================================
// 10c. Packed M8 mHC Decode Kernels (absorbed from v1.6.1 dflash2_fp16_m8):
//      ZERO SMEM weight staging, ZERO __syncthreads() in K-loop!
//      - w_down_packed: [33, 512, 8, 16] FP16 (Tile=8, col=slot; tile 32=inj)
//      - w_up_packed:   [128, 4, 16, 16, 16] FP16 (Tile=16, exact m8n8k4 perm)
//      ~800 GB/s HBM2 (~5.4 us each -> -1.17 ms/rd across 81 mHC ops on C=1!)
// ============================================================================

__device__ __forceinline__ int hc_m8_slot_to_col16(int slot) {
  return (slot & 3) | ((slot & 4) << 1) | ((slot & 8) >> 1);
}

__global__ __launch_bounds__(256, 4) void hc_pack_m8_down_inj_kernel(
    const __half* __restrict__ w_down, const __half* __restrict__ w_inj,
    __half* __restrict__ dst_packed, int num_tiles) {
  constexpr int kK = 8192;
  constexpr int kGroups = kK >> 4;  // 512
  const int total_slots = num_tiles * 8 * kGroups;
  const int idx = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= total_slots) return;

  const int slot = idx & 7;
  const int tg = idx >> 3;
  const int group = tg & (kGroups - 1);
  const int tile_idx = tg >> 9;
  const size_t dst_off = static_cast<size_t>(idx) * 16;

  if (tile_idx < 32) {
    const __half* s =
        w_down + static_cast<size_t>(tile_idx * 8 + slot) * kK + group * 16;
    *reinterpret_cast<uint4*>(dst_packed + dst_off) =
        __ldg(reinterpret_cast<const uint4*>(s));
    *reinterpret_cast<uint4*>(dst_packed + dst_off + 8) =
        __ldg(reinterpret_cast<const uint4*>(s + 8));
  } else if (w_inj != nullptr && slot < 4) {
    const __half* s = w_inj + static_cast<size_t>(slot) * kK + group * 16;
    *reinterpret_cast<uint4*>(dst_packed + dst_off) =
        __ldg(reinterpret_cast<const uint4*>(s));
    *reinterpret_cast<uint4*>(dst_packed + dst_off + 8) =
        __ldg(reinterpret_cast<const uint4*>(s + 8));
  } else {
    *reinterpret_cast<uint4*>(dst_packed + dst_off) = make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(dst_packed + dst_off + 8) =
        make_uint4(0u, 0u, 0u, 0u);
  }
}

__global__ __launch_bounds__(256, 4) void hc_pack_m8_up_kernel(
    const __half* __restrict__ w_up, __half* __restrict__ dst_packed) {
  constexpr int kHidden = 2048;
  constexpr int kLora = 256;
  constexpr int kTotalSlots = 128 * 4 * 16 * 16;  // 131,072
  const int idx = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= kTotalSlots) return;

  const int slot = idx & 15;
  const int group = (idx >> 4) & 15;
  const int b = (idx >> 8) & 3;
  const int tile_idx = idx >> 10;
  const int col = hc_m8_slot_to_col16(slot);
  const __half* s =
      w_up +
      static_cast<size_t>(b * kHidden + tile_idx * 16 + col) * kLora +
      group * 16;
  const size_t dst_off = static_cast<size_t>(idx) * 16;
  *reinterpret_cast<uint4*>(dst_packed + dst_off) =
      __ldg(reinterpret_cast<const uint4*>(s));
  *reinterpret_cast<uint4*>(dst_packed + dst_off + 8) =
      __ldg(reinterpret_cast<const uint4*>(s + 8));
}

__device__ float g_hc_down_part[4][33][8][8];
__device__ unsigned g_hc_down_cnt[33];

__global__ __launch_bounds__(256, 4) void hc_down_silu_inj_m8_packed_kernel(
    const __half* __restrict__ x_normed,
    const __half* __restrict__ w_down_packed, __half* __restrict__ out_lora,
    __half* __restrict__ out_inj, int m) {
  constexpr int kK = 8192;
  constexpr int kGroups = 512;
  constexpr int kLora = 256;
  constexpr int kSplitZ = 4;
  constexpr int kSplit = 32;  // 8 warps * 4 splits/warp (Tile=8)

  __shared__ float partials[kSplit][8 * 8];
  __shared__ int s_is_last;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int quad = (lane >> 2) & 3;
  const int split = warp * 4 + quad;
  const int slot = (lane & 3) | ((lane & 16) >> 2);
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int tile = static_cast<int>(blockIdx.x);
  const int sz = static_cast<int>(blockIdx.y);
  const bool is_inj = (tile == 32);

  const int begin = sz * 128 + split * 4;
  const __half* x_row =
      (row < m) ? (x_normed + static_cast<size_t>(row) * kK) : nullptr;

  float accum[2][8] = {};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int group = begin + i;
    const __half* wp =
        w_down_packed +
        ((static_cast<size_t>(tile) * kGroups + group) * 8 + slot) * 16;
    const uint4 w0 = __ldcs(reinterpret_cast<const uint4*>(wp));
    const uint4 w1 = __ldcs(reinterpret_cast<const uint4*>(wp + 8));
    uint4 a0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 a1 = make_uint4(0u, 0u, 0u, 0u);
    if (x_row != nullptr) {
      const __half* x = x_row + group * 16;
      a0 = __ldg(reinterpret_cast<const uint4*>(x));
      a1 = __ldg(reinterpret_cast<const uint4*>(x + 8));
    }
    HC_MMA_8N8K4(accum[0], a0.x, a0.y, w0.x, w0.y);
    HC_MMA_8N8K4(accum[1], a0.z, a0.w, w0.z, w0.w);
    HC_MMA_8N8K4(accum[0], a1.x, a1.y, w1.x, w1.y);
    HC_MMA_8N8K4(accum[1], a1.z, a1.w, w1.z, w1.w);
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int out_row = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
    const int out_col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
    partials[split][out_row * 8 + out_col] = accum[0][i] + accum[1][i];
  }
  __syncthreads();

  if (tid < m * 8) {
    const int rr = tid >> 3;
    const int cc = tid & 7;
    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < kSplit; ++s) {
      sum += partials[s][tid];
    }
    asm volatile("st.global.cg.f32 [%0], %1;"
                 :
                 : "l"(&g_hc_down_part[sz][tile][rr][cc]), "f"(sum)
                 : "memory");
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    const unsigned prev = atomicAdd(&g_hc_down_cnt[tile], 1u);
    const bool last = (prev == static_cast<unsigned>(kSplitZ - 1));
    if (last) {
      asm volatile("st.global.cg.u32 [%0], %1;"
                   :
                   : "l"(&g_hc_down_cnt[tile]), "r"(0u)
                   : "memory");
    }
    s_is_last = last ? 1 : 0;
  }
  __syncthreads();
  if (!s_is_last) return;

  if (tid < m * 8) {
    const int rr = tid >> 3;
    const int cc = tid & 7;
    float tot = 0.0f;
#pragma unroll
    for (int s = 0; s < kSplitZ; ++s) {
      float pv;
      asm volatile("ld.global.cg.f32 %0, [%1];"
                   : "=f"(pv)
                   : "l"(&g_hc_down_part[s][tile][rr][cc]));
      tot += pv;
    }
    if (is_inj) {
      if (cc < 4) {
        out_inj[static_cast<size_t>(rr) * 4 + cc] = __float2half_rn(tot);
      }
    } else {
      const float scaled = __half2float(__float2half_rn(tot)) * 0.25f;
      out_lora[static_cast<size_t>(rr) * kLora + tile * 8 + cc] =
          __float2half_rn(silu_f32(scaled));
    }
  }
}

__global__ __launch_bounds__(256, 4) void hc_up_mix_m8_packed_kernel(
    const __half* __restrict__ lora, const __half* __restrict__ w_up_packed,
    const __half* __restrict__ x_normed, __half* __restrict__ out_hidden,
    int m) {
  constexpr int kHidden = 2048;
  constexpr int kLora = 256;

  __shared__ float s_part[4][4][8 * 16];  // 8,192 B

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int b = warp >> 1;      // branch 0..3
  const int w_b = warp & 1;     // 0..1 within branch
  const int quad = (lane >> 2) & 3;
  const int split = w_b * 2 + (quad >> 1);  // 0..3
  const int slot = (lane & 7) | ((lane & 16) >> 1);
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int tile_idx = static_cast<int>(blockIdx.x);  // 0..127
  const int begin = split * 4;

  const __half* x_row =
      (row < m) ? (lora + static_cast<size_t>(row) * kLora) : nullptr;
  const size_t wb_base =
      (static_cast<size_t>(tile_idx) * 4 + b) * 16;

  float accum[2][8] = {};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int group = begin + i;
    const __half* wp =
        w_up_packed + ((wb_base + group) * 16 + slot) * 16;
    const uint4 w0 = __ldcs(reinterpret_cast<const uint4*>(wp));
    const uint4 w1 = __ldcs(reinterpret_cast<const uint4*>(wp + 8));
    uint4 a0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 a1 = make_uint4(0u, 0u, 0u, 0u);
    if (x_row != nullptr) {
      const __half* x = x_row + group * 16;
      a0 = __ldg(reinterpret_cast<const uint4*>(x));
      a1 = __ldg(reinterpret_cast<const uint4*>(x + 8));
    }
    HC_MMA_8N8K4(accum[0], a0.x, a0.y, w0.x, w0.y);
    HC_MMA_8N8K4(accum[1], a0.z, a0.w, w0.z, w0.w);
    HC_MMA_8N8K4(accum[0], a1.x, a1.y, w1.x, w1.y);
    HC_MMA_8N8K4(accum[1], a1.z, a1.w, w1.z, w1.w);
  }

  const int tile_quad = quad & 1;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int out_row = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
    const int out_col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
    s_part[b][split][out_row * 16 + tile_quad * 8 + out_col] =
        accum[0][i] + accum[1][i];
  }
  __syncthreads();

  if (tid < m * 16) {
    const int rr = tid >> 4;
    const int cc = tid & 15;
    const int gcol = tile_idx * 16 + cc;
    float sum = 0.0f;
#pragma unroll
    for (int br = 0; br < 4; ++br) {
      const float gb = s_part[br][0][tid] + s_part[br][1][tid] +
                       s_part[br][2][tid] + s_part[br][3][tid];
      const float xb = __half2float(__ldg(
          x_normed + (static_cast<size_t>(rr) * 4 + br) * kHidden + gcol));
      sum = fmaf(fast_sigmoid_f32(__half2float(__float2half_rn(gb))), xb, sum);
    }
    out_hidden[static_cast<size_t>(rr) * kHidden + gcol] =
        __float2half_rn(sum * 0.25f);
  }
}

// Packed mHC step for 9..16 rows: each packed weight is read once and multiplied by both 8-row
// halves, instead of one full weight pass per 8 rows. Same arithmetic per row as the M8 kernels
// (bit-identical). Fewer CTAs per SM than M8 leave enough registers for lmem == 0; down + up on a
// V100-PCIE inside a CUDA Graph: 2 x M8 33.4 us -> 23.3 us.
__device__ float g_hc_down16_part[4][33][16][8];
__device__ unsigned g_hc_down16_cnt[33];

__global__ __launch_bounds__(256, 3) void hc_down_silu_inj_m16_packed_kernel(
    const __half* __restrict__ x_normed,
    const __half* __restrict__ w_down_packed, __half* __restrict__ out_lora,
    __half* __restrict__ out_inj, int m) {
  constexpr int kK = 8192;
  constexpr int kGroups = 512;
  constexpr int kLora = 256;
  constexpr int kSplitZ = 4;
  constexpr int kSplit = 32;  // 8 warps * 4 splits/warp (Tile=8)

  __shared__ float partials[kSplit][16 * 8];
  __shared__ int s_is_last;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int quad = (lane >> 2) & 3;
  const int split = warp * 4 + quad;
  const int slot = (lane & 3) | ((lane & 16) >> 2);
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int tile = static_cast<int>(blockIdx.x);
  const int sz = static_cast<int>(blockIdx.y);
  const bool is_inj = (tile == 32);

  const int begin = sz * 128 + split * 4;
  const __half* x_base = x_normed;
  constexpr int kXK = kK;

  float accum[2][2][8] = {};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int group = begin + i;
    const __half* wp =
        w_down_packed +
        ((static_cast<size_t>(tile) * kGroups + group) * 8 + slot) * 16;
    const uint4 w0 = __ldcs(reinterpret_cast<const uint4*>(wp));
    const uint4 w1 = __ldcs(reinterpret_cast<const uint4*>(wp + 8));
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint4 a0 = make_uint4(0u, 0u, 0u, 0u);
      uint4 a1 = make_uint4(0u, 0u, 0u, 0u);
      if (row + h * 8 < m) {
        const __half* x = x_base + static_cast<size_t>(row + h * 8) * kXK + group * 16;
        a0 = __ldg(reinterpret_cast<const uint4*>(x));
        a1 = __ldg(reinterpret_cast<const uint4*>(x + 8));
      }
      HC_MMA_8N8K4(accum[h][0], a0.x, a0.y, w0.x, w0.y);
      HC_MMA_8N8K4(accum[h][1], a0.z, a0.w, w0.z, w0.w);
      HC_MMA_8N8K4(accum[h][0], a1.x, a1.y, w1.x, w1.y);
      HC_MMA_8N8K4(accum[h][1], a1.z, a1.w, w1.z, w1.w);
    }
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int out_row = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
    const int out_col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
    partials[split][out_row * 8 + out_col] = accum[0][0][i] + accum[0][1][i];
    partials[split][(out_row + 8) * 8 + out_col] = accum[1][0][i] + accum[1][1][i];
  }
  __syncthreads();

  if (tid < m * 8) {
    const int rr = tid >> 3;
    const int cc = tid & 7;
    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < kSplit; ++s) {
      sum += partials[s][tid];
    }
    asm volatile("st.global.cg.f32 [%0], %1;"
                 :
                 : "l"(&g_hc_down16_part[sz][tile][rr][cc]), "f"(sum)
                 : "memory");
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    const unsigned prev = atomicAdd(&g_hc_down16_cnt[tile], 1u);
    const bool last = (prev == static_cast<unsigned>(kSplitZ - 1));
    if (last) {
      asm volatile("st.global.cg.u32 [%0], %1;"
                   :
                   : "l"(&g_hc_down16_cnt[tile]), "r"(0u)
                   : "memory");
    }
    s_is_last = last ? 1 : 0;
  }
  __syncthreads();
  if (!s_is_last) return;

  if (tid < m * 8) {
    const int rr = tid >> 3;
    const int cc = tid & 7;
    float tot = 0.0f;
#pragma unroll
    for (int s = 0; s < kSplitZ; ++s) {
      float pv;
      asm volatile("ld.global.cg.f32 %0, [%1];"
                   : "=f"(pv)
                   : "l"(&g_hc_down16_part[s][tile][rr][cc]));
      tot += pv;
    }
    if (is_inj) {
      if (cc < 4) {
        out_inj[static_cast<size_t>(rr) * 4 + cc] = __float2half_rn(tot);
      }
    } else {
      const float scaled = __half2float(__float2half_rn(tot)) * 0.25f;
      out_lora[static_cast<size_t>(rr) * kLora + tile * 8 + cc] =
          __float2half_rn(silu_f32(scaled));
    }
  }
}

__global__ __launch_bounds__(256, 2) void hc_up_mix_m16_packed_kernel(
    const __half* __restrict__ lora, const __half* __restrict__ w_up_packed,
    const __half* __restrict__ x_normed, __half* __restrict__ out_hidden,
    int m) {
  constexpr int kHidden = 2048;
  constexpr int kLora = 256;

  __shared__ float s_part[4][4][16 * 16];  // 16,384 B

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int b = warp >> 1;      // branch 0..3
  const int w_b = warp & 1;     // 0..1 within branch
  const int quad = (lane >> 2) & 3;
  const int split = w_b * 2 + (quad >> 1);  // 0..3
  const int slot = (lane & 7) | ((lane & 16) >> 1);
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int tile_idx = static_cast<int>(blockIdx.x);  // 0..127
  const int begin = split * 4;

  const __half* x_base = lora;
  constexpr int kXK = kLora;
  const size_t wb_base =
      (static_cast<size_t>(tile_idx) * 4 + b) * 16;

  float accum[2][2][8] = {};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int group = begin + i;
    const __half* wp =
        w_up_packed + ((wb_base + group) * 16 + slot) * 16;
    const uint4 w0 = __ldcs(reinterpret_cast<const uint4*>(wp));
    const uint4 w1 = __ldcs(reinterpret_cast<const uint4*>(wp + 8));
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint4 a0 = make_uint4(0u, 0u, 0u, 0u);
      uint4 a1 = make_uint4(0u, 0u, 0u, 0u);
      if (row + h * 8 < m) {
        const __half* x = x_base + static_cast<size_t>(row + h * 8) * kXK + group * 16;
        a0 = __ldg(reinterpret_cast<const uint4*>(x));
        a1 = __ldg(reinterpret_cast<const uint4*>(x + 8));
      }
      HC_MMA_8N8K4(accum[h][0], a0.x, a0.y, w0.x, w0.y);
      HC_MMA_8N8K4(accum[h][1], a0.z, a0.w, w0.z, w0.w);
      HC_MMA_8N8K4(accum[h][0], a1.x, a1.y, w1.x, w1.y);
      HC_MMA_8N8K4(accum[h][1], a1.z, a1.w, w1.z, w1.w);
    }
  }

  const int tile_quad = quad & 1;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int out_row = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
    const int out_col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
    s_part[b][split][out_row * 16 + tile_quad * 8 + out_col] =
        accum[0][0][i] + accum[0][1][i];
    s_part[b][split][(out_row + 8) * 16 + tile_quad * 8 + out_col] =
        accum[1][0][i] + accum[1][1][i];
  }
  __syncthreads();

  if (tid < m * 16) {
    const int rr = tid >> 4;
    const int cc = tid & 15;
    const int gcol = tile_idx * 16 + cc;
    float sum = 0.0f;
#pragma unroll
    for (int br = 0; br < 4; ++br) {
      const float gb = s_part[br][0][tid] + s_part[br][1][tid] +
                       s_part[br][2][tid] + s_part[br][3][tid];
      const float xb = __half2float(__ldg(
          x_normed + (static_cast<size_t>(rr) * 4 + br) * kHidden + gcol));
      sum = fmaf(fast_sigmoid_f32(__half2float(__float2half_rn(gb))), xb, sum);
    }
    out_hidden[static_cast<size_t>(rr) * kHidden + gcol] =
        __float2half_rn(sum * 0.25f);
  }
}

__global__ __launch_bounds__(256, 4) void hc_pack_1hop_down_fp16_kernel(
    const __half* __restrict__ w_down, uint4* __restrict__ dst_wd_fp16,
    int32_t rank) {
  constexpr int32_t kTotalU4 = 64 * 8 * 4 * 32;  // 65,536 uint4s = 1.00 MiB
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= kTotalU4) return;
  const int32_t lane = idx & 31;
  const int32_t step8 = (idx >> 5) & 3;
  const int32_t dw = (idx >> 7) & 7;
  const int32_t cta = idx >> 10;
  const int32_t tile_d = dw >> 2;
  const int32_t stream_b = dw & 3;
  const int32_t r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int32_t q = (lane >> 2) & 3;
  const int32_t c = q * 8 + r;
  const int32_t src_row = rank * 64 + tile_d * 32 + c;
  const int32_t src_col = stream_b * 2048 + cta * 32 + step8 * 8;
  dst_wd_fp16[idx] = __ldg(reinterpret_cast<const uint4*>(
      w_down + static_cast<size_t>(src_row) * 8192 + src_col));
}

__global__ __launch_bounds__(256, 4) void hc_pack_1hop_inj_fp16_kernel(
    const __half* __restrict__ w_inj, __half* __restrict__ dst_inj_w,
    int32_t rank) {
  constexpr int32_t kTotal = 64 * 4 * 32;  // 8,192 halves = 16 KiB
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= kTotal) return;
  if (w_inj == nullptr) {
    dst_inj_w[idx] = __float2half_rn(0.0f);
    return;
  }
  const int32_t c32 = idx & 31;
  const int32_t stream_b = (idx >> 5) & 3;
  const int32_t cta = idx >> 7;
  dst_inj_w[idx] = __ldg(w_inj + static_cast<size_t>(rank) * 8192 +
                         stream_b * 2048 + cta * 32 + c32);
}

__global__ __launch_bounds__(256, 4) void hc_pack_1hop_up_fp16_kernel(
    const __half* __restrict__ w_up, uint4* __restrict__ dst_wu_fp16,
    int32_t rank) {
  constexpr int32_t kTotalU4 = 64 * 8 * 4 * 32;  // 65,536 uint4s = 1.00 MiB
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= kTotalU4) return;
  const int32_t lane = idx & 31;
  const int32_t step8 = (idx >> 5) & 3;
  const int32_t wu_idx = (idx >> 7) & 7;
  const int32_t cta = idx >> 10;
  const int32_t stream_b = (lane >> 2) & 3;
  const int32_t h8 = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int32_t src_row = stream_b * 2048 + cta * 32 + rank * 8 + h8;
  const int32_t src_col = wu_idx * 32 + step8 * 8;
  dst_wu_fp16[idx] = __ldg(reinterpret_cast<const uint4*>(
      w_up + static_cast<size_t>(src_row) * 256 + src_col));
}

__global__ __launch_bounds__(256, 4) void hc_pack_1hop_down_h2560_fp16_kernel(
    const __half* __restrict__ w_down, uint4* __restrict__ dst_wd_fp16,
    int32_t rank) {
  // Exact zero-padding layout: [80 CTAs, 10 dw-chunks, 4 step8, 32 lanes] u4
  // = 102,400 uint4s = 1,638,400 B (exact 80 rows * 10240 cols * 2 B).
  // dw=0..3: c=0..31 (stream_b=dw), dw=4..7: c=32..63 (stream_b=dw-4),
  // dw=8: c=64..79 (q<2 -> stream_b=0, q>=2 -> stream_b=1),
  // dw=9: c=64..79 (q<2 -> stream_b=2, q>=2 -> stream_b=3).
  constexpr int32_t kTotalU4 = 80 * 10 * 4 * 32;  // 102,400 u4 = 1,638,400 B
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= kTotalU4) return;
  const int32_t lane = idx & 31;
  const int32_t step8 = (idx >> 5) & 3;
  const int32_t tmp = idx >> 7;
  const int32_t cta = tmp / 10;
  const int32_t dw = tmp - cta * 10;
  const int32_t r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int32_t q = (lane >> 2) & 3;
  int32_t stream_b;
  int32_t c;
  if (dw < 8) {
    const int32_t tile_d = dw >> 2;
    stream_b = dw & 3;
    c = tile_d * 32 + q * 8 + r;
  } else {
    stream_b = (dw - 8) * 2 + (q >> 1);
    c = 64 + (q & 1) * 8 + r;
  }
  const int32_t src_row = rank * 80 + c;
  const int32_t src_col = stream_b * 2560 + cta * 32 + step8 * 8;
  dst_wd_fp16[idx] = __ldg(reinterpret_cast<const uint4*>(
      w_down + static_cast<size_t>(src_row) * 10240 + src_col));
}

__global__ __launch_bounds__(256, 4) void hc_pack_1hop_inj_h2560_fp16_kernel(
    const __half* __restrict__ w_inj, __half* __restrict__ dst_inj_w,
    int32_t rank) {
  constexpr int32_t kTotal = 80 * 4 * 32;  // 10,240 halves = 20,480 B
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= kTotal) return;
  if (w_inj == nullptr) {
    dst_inj_w[idx] = __float2half_rn(0.0f);
    return;
  }
  const int32_t c32 = idx & 31;
  const int32_t stream_b = (idx >> 5) & 3;
  const int32_t cta = idx >> 7;
  dst_inj_w[idx] = __ldg(w_inj + static_cast<size_t>(rank) * 10240 +
                         stream_b * 2560 + cta * 32 + c32);
}

__global__ __launch_bounds__(256, 4) void hc_pack_1hop_up_h2560_fp16_kernel(
    const __half* __restrict__ w_up, uint4* __restrict__ dst_wu_fp16,
    int32_t rank) {
  // Exact zero-padding layout: [80 CTAs, 8 warps, 5 step8 (40 K/warp), 32 lanes]
  // = 102,400 uint4s = 1,638,400 B (exact 4 * 640 * 320 * 2 B).
  constexpr int32_t kTotalU4 = 80 * 8 * 5 * 32;  // 102,400 u4 = 1,638,400 B
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= kTotalU4) return;
  const int32_t lane = idx & 31;
  const int32_t tmp = idx >> 5;
  const int32_t wu_blk = tmp / 5;
  const int32_t step8 = tmp - wu_blk * 5;
  const int32_t cta = wu_blk >> 3;
  const int32_t wu_w = wu_blk & 7;
  const int32_t stream_b = (lane >> 2) & 3;
  const int32_t h8 = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int32_t src_row = stream_b * 2560 + cta * 32 + rank * 8 + h8;
  const int32_t src_col = wu_w * 40 + step8 * 8;
  dst_wu_fp16[idx] = __ldg(reinterpret_cast<const uint4*>(
      w_up + static_cast<size_t>(src_row) * 320 + src_col));
}

__global__ __launch_bounds__(256, 4) void hc_pack_1hop_down_generic_kernel(
    const __half* __restrict__ w_down, __half* __restrict__ dst_wd_fp16,
    int32_t rank, int32_t lora_local, int32_t total_cols) {
  const int64_t total = static_cast<int64_t>(lora_local) * total_cols;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t row_off = static_cast<int64_t>(rank) * lora_local * total_cols;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    dst_wd_fp16[idx] = __ldg(w_down + row_off + idx);
  }
}

__global__ __launch_bounds__(256, 4) void hc_pack_1hop_inj_generic_kernel(
    const __half* __restrict__ w_inj, __half* __restrict__ dst_inj_w,
    int32_t rank, int32_t world_size, int32_t hc_count, int32_t total_cols) {
  const int32_t own_rows =
      (rank < hc_count) ? ((hc_count - 1 - rank) / world_size + 1) : 0;
  const int64_t total = static_cast<int64_t>(own_rows) * total_cols;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    if (w_inj == nullptr) {
      dst_inj_w[idx] = __float2half_rn(0.0f);
    } else {
      const int32_t local_r = static_cast<int32_t>(idx / total_cols);
      const int32_t col = static_cast<int32_t>(idx % total_cols);
      const int32_t src_r = rank + local_r * world_size;
      dst_inj_w[idx] =
          __ldg(w_inj + static_cast<int64_t>(src_r) * total_cols + col);
    }
  }
}

__global__ __launch_bounds__(256, 4) void hc_pack_1hop_up_generic_kernel(
    const __half* __restrict__ w_up, __half* __restrict__ dst_wu_fp16,
    int32_t rank, int32_t hidden_size, int32_t hidden_local, int32_t lora_dim,
    int32_t hc_count) {
  const int64_t total =
      static_cast<int64_t>(hc_count) * hidden_local * lora_dim;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int32_t col = static_cast<int32_t>(idx % lora_dim);
    const int64_t row_all = idx / lora_dim;
    const int32_t br = static_cast<int32_t>(row_all / hidden_local);
    const int32_t hl = static_cast<int32_t>(row_all % hidden_local);
    const int64_t src_row =
        static_cast<int64_t>(br) * hidden_size +
        static_cast<int64_t>(rank) * hidden_local + hl;
    dst_wu_fp16[idx] = __ldg(w_up + src_row * lora_dim + col);
  }
}

// 16-warp/CTA (<<<64, 512>>>) 1-hop FP16 HCX kernel for H=2048, 1 <= M <= 8.
// QPN8_MODE:
//   0 = plain partial [M, 2048]
//   1 = Stage-0 fused K=1024 -> N=2048 K=128 signed-INT8 QPN8 out_proj (p0 = ox [M, 1024])
//   3 = ar_prepushed (W2 already pushed directly into peer ar ring; skip Stage-1a push!)
//   4 = mix_only (skip AR & combine; read res_in directly for Layer 0/1 Attn entry!)

}  // namespace

extern "C" {

OnecatStatus onecat_hc_pack_m8_weights(const void* w_down, const void* w_inj,
                                       void* dst_down_packed, const void* w_up,
                                       void* dst_up_packed,
                                       OnecatStream stream) {
  if (w_down == nullptr || dst_down_packed == nullptr || w_up == nullptr ||
      dst_up_packed == nullptr) {
    onecat::detail::set_last_error("onecat_hc_pack_m8_weights: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_hc_pack_m8_weights");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int num_tiles = (w_inj != nullptr) ? 33 : 32;
  const int down_slots = num_tiles * 8 * 512;
  hc_pack_m8_down_inj_kernel<<<static_cast<unsigned>((down_slots + 255) / 256),
                               256, 0, cu_stream>>>(
      static_cast<const __half*>(w_down), static_cast<const __half*>(w_inj),
      static_cast<__half*>(dst_down_packed), num_tiles);
  OnecatStatus st = onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_hc_pack_m8_weights(down)");
  if (st != ONECAT_OK) return st;
  const int up_slots = 128 * 4 * 16 * 16;
  hc_pack_m8_up_kernel<<<static_cast<unsigned>((up_slots + 255) / 256), 256, 0,
                         cu_stream>>>(static_cast<const __half*>(w_up),
                                      static_cast<__half*>(dst_up_packed));
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_hc_pack_m8_weights(up)");
}

OnecatStatus onecat_hc_down_silu_inj_m8_packed(
    const void* x_normed, const void* w_down_packed, void* out_lora,
    void* out_inj, int32_t num_tokens, bool has_inj, OnecatStream stream) {
  if (num_tokens < 0) {
    onecat::detail::set_last_error(
        "onecat_hc_down_silu_inj_m8_packed: negative num_tokens");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0) return ONECAT_OK;
  if (x_normed == nullptr || w_down_packed == nullptr || out_lora == nullptr ||
      (has_inj && out_inj == nullptr)) {
    onecat::detail::set_last_error(
        "onecat_hc_down_silu_inj_m8_packed: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_hc_down_silu_inj_m8_packed");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const unsigned gx = has_inj ? 33u : 32u;
  const auto* x_base = static_cast<const __half*>(x_normed);
  const auto* w_base = static_cast<const __half*>(w_down_packed);
  auto* lora_base = static_cast<__half*>(out_lora);
  auto* inj_base = static_cast<__half*>(out_inj);
  for (int32_t off = 0; off < num_tokens; off += 16) {
    const int32_t chunk = std::min<int32_t>(num_tokens - off, 16);
    const __half* x = x_base + static_cast<size_t>(off) * 8192;
    __half* lora = lora_base + static_cast<size_t>(off) * 256;
    __half* inj =
        has_inj ? (inj_base + static_cast<size_t>(off) * 4) : nullptr;
    if (chunk > 8) {
      hc_down_silu_inj_m16_packed_kernel<<<dim3(gx, 4u), 256, 0, cu_stream>>>(
          x, w_base, lora, inj, chunk);
    } else {
      hc_down_silu_inj_m8_packed_kernel<<<dim3(gx, 4u), 256, 0, cu_stream>>>(
          x, w_base, lora, inj, chunk);
    }
    OnecatStatus st = onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_hc_down_silu_inj_m8_packed");
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

OnecatStatus onecat_hc_up_mix_m8_packed(const void* lora,
                                        const void* w_up_packed,
                                        const void* x_normed, void* out_hidden,
                                        int32_t num_tokens,
                                        OnecatStream stream) {
  if (num_tokens < 0) {
    onecat::detail::set_last_error(
        "onecat_hc_up_mix_m8_packed: negative num_tokens");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0) return ONECAT_OK;
  if (lora == nullptr || w_up_packed == nullptr || x_normed == nullptr ||
      out_hidden == nullptr) {
    onecat::detail::set_last_error("onecat_hc_up_mix_m8_packed: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_hc_up_mix_m8_packed");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const auto* lora_base = static_cast<const __half*>(lora);
  const auto* w_base = static_cast<const __half*>(w_up_packed);
  const auto* x_base = static_cast<const __half*>(x_normed);
  auto* out_base = static_cast<__half*>(out_hidden);
  for (int32_t off = 0; off < num_tokens; off += 16) {
    const int32_t chunk = std::min<int32_t>(num_tokens - off, 16);
    const __half* lora_in = lora_base + static_cast<size_t>(off) * 256;
    const __half* x = x_base + static_cast<size_t>(off) * 8192;
    __half* out = out_base + static_cast<size_t>(off) * 2048;
    if (chunk > 8) {
      hc_up_mix_m16_packed_kernel<<<128u, 256, 0, cu_stream>>>(
          lora_in, w_base, x, out, chunk);
    } else {
      hc_up_mix_m8_packed_kernel<<<128u, 256, 0, cu_stream>>>(
          lora_in, w_base, x, out, chunk);
    }
    OnecatStatus st = onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_hc_up_mix_m8_packed");
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}


OnecatStatus onecat_hc_pack_1hop_fp16_weights(const OnecatHcPack1HopDesc* desc,
                                              OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_hc_pack_1hop_fp16_weights: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t world_size = (desc->world_size > 0) ? desc->world_size : 4;
  const int32_t hidden_size = (desc->hidden_size > 0) ? desc->hidden_size : 2048;
  const int32_t lora_dim = (desc->lora_dim > 0) ? desc->lora_dim : 256;
  const int32_t hc_count = (desc->hc_count > 0) ? desc->hc_count : 4;
  const int32_t rank = desc->rank;

  if (desc->w_down == nullptr || desc->w_up == nullptr ||
      desc->dst_wd_fp16 == nullptr || desc->dst_inj_w == nullptr ||
      desc->dst_wu_fp16 == nullptr || rank < 0 || rank >= world_size ||
      (lora_dim % world_size) != 0 || (hidden_size % world_size) != 0) {
    onecat::detail::set_last_error(
        "onecat_hc_pack_1hop_fp16_weights: invalid argument");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_hc_pack_1hop_fp16_weights");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  // Flagship specialized fast path (H=2048, lora=256, hc=4, TP=4).
  if (hidden_size == 2048 && lora_dim == 256 && hc_count == 4 &&
      world_size == 4) {
    hc_pack_1hop_down_fp16_kernel<<<256u, 256u, 0, cu_stream>>>(
        static_cast<const __half*>(desc->w_down),
        static_cast<uint4*>(desc->dst_wd_fp16), rank);
    OnecatStatus st = onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_hc_pack_1hop_fp16_weights(down)");
    if (st != ONECAT_OK) return st;

    hc_pack_1hop_inj_fp16_kernel<<<32u, 256u, 0, cu_stream>>>(
        static_cast<const __half*>(desc->w_inj),
        static_cast<__half*>(desc->dst_inj_w), rank);
    st = onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_hc_pack_1hop_fp16_weights(inj)");
    if (st != ONECAT_OK) return st;

    hc_pack_1hop_up_fp16_kernel<<<256u, 256u, 0, cu_stream>>>(
        static_cast<const __half*>(desc->w_up),
        static_cast<uint4*>(desc->dst_wu_fp16), rank);
    return onecat::detail::check_cuda(cudaGetLastError(),
                                      "onecat_hc_pack_1hop_fp16_weights(up)");
  }

  // Flagship specialized fast path (H=2560, lora=320, hc=4, TP=4).
  if (hidden_size == 2560 && lora_dim == 320 && hc_count == 4 &&
      world_size == 4) {
    hc_pack_1hop_down_h2560_fp16_kernel<<<400u, 256u, 0, cu_stream>>>(
        static_cast<const __half*>(desc->w_down),
        static_cast<uint4*>(desc->dst_wd_fp16), rank);
    OnecatStatus st = onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_hc_pack_1hop_fp16_weights(h2560_down)");
    if (st != ONECAT_OK) return st;

    hc_pack_1hop_inj_h2560_fp16_kernel<<<40u, 256u, 0, cu_stream>>>(
        static_cast<const __half*>(desc->w_inj),
        static_cast<__half*>(desc->dst_inj_w), rank);
    st = onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_hc_pack_1hop_fp16_weights(h2560_inj)");
    if (st != ONECAT_OK) return st;

    hc_pack_1hop_up_h2560_fp16_kernel<<<400u, 256u, 0, cu_stream>>>(
        static_cast<const __half*>(desc->w_up),
        static_cast<uint4*>(desc->dst_wu_fp16), rank);
    return onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_hc_pack_1hop_fp16_weights(h2560_up)");
  }

  // Generic runtime-dimension fallback packer (lmem == 0).
  const int32_t total_cols = hc_count * hidden_size;
  const int32_t lora_local = lora_dim / world_size;
  const int32_t hidden_local = hidden_size / world_size;
  const unsigned down_blocks = static_cast<unsigned>(
      std::min<int64_t>((static_cast<int64_t>(lora_local) * total_cols + 255) / 256,
                        4096));
  hc_pack_1hop_down_generic_kernel<<<down_blocks, 256u, 0, cu_stream>>>(
      static_cast<const __half*>(desc->w_down),
      static_cast<__half*>(desc->dst_wd_fp16), rank, lora_local, total_cols);
  OnecatStatus st = onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_hc_pack_1hop_fp16_weights(generic_down)");
  if (st != ONECAT_OK) return st;

  const int32_t own_inj =
      (rank < hc_count) ? ((hc_count - 1 - rank) / world_size + 1) : 0;
  if (own_inj > 0) {
    const unsigned inj_blocks = static_cast<unsigned>(
        std::min<int64_t>((static_cast<int64_t>(own_inj) * total_cols + 255) / 256,
                          4096));
    hc_pack_1hop_inj_generic_kernel<<<inj_blocks, 256u, 0, cu_stream>>>(
        static_cast<const __half*>(desc->w_inj),
        static_cast<__half*>(desc->dst_inj_w), rank, world_size, hc_count,
        total_cols);
    st = onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_hc_pack_1hop_fp16_weights(generic_inj)");
    if (st != ONECAT_OK) return st;
  }

  const unsigned up_blocks = static_cast<unsigned>(std::min<int64_t>(
      (static_cast<int64_t>(hc_count) * hidden_local * lora_dim + 255) / 256,
      4096));
  hc_pack_1hop_up_generic_kernel<<<up_blocks, 256u, 0, cu_stream>>>(
      static_cast<const __half*>(desc->w_up),
      static_cast<__half*>(desc->dst_wu_fp16), rank, hidden_size, hidden_local,
      lora_dim, hc_count);
  return onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_hc_pack_1hop_fp16_weights(generic_up)");
}

}  // extern "C"
