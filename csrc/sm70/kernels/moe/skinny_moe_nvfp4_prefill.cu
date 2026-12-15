// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 Native NVFP4 High-Throughput BM96xBN128 SMEM Prefill (SM70).
// Covers QPN2 AND VEC4-interleaved NVFP4 MoE prefill (Qwen4 H=2048/I=128/K=8,
// Flash-Next H=2560/I=160/K=10/E=512, and all H%32==0, I%32==0, top_k<=32).
// Architecture:
//   - Parallel SMEM histogram + 256-thread warp-scan tile scheduler (BM=96)
//   - Double-buffered SMEM HMMA884 W13+SwiGLU/GeGLU (BM=96, BN=64x2, BK=32,
//     band-striped wm with dynamic mb skipping, dequant-HMMA overlap,
//     31,744 B SMEM -> 2 CTAs/SM, 128 regs/thread -> lmem == 0B,
//     full-8-warp odd-tail 64+32 for odd half_tiles such as I=160)
//   - Double-buffered SMEM HMMA884 Zero-Atomic Strip W2 (BM=96, BN=128, BK=32,
//     band-striped wm + dynamic mb skipping + 32-row banded s_out flush):
//     * Resident-As 4-slice/CTA fast path (K<=160, cur_slices>=4, 48,640 B SMEM
//       -> 2 CTAs/SM @ 96 KiB, sl->sl+1 prefetch, 128 regs/thread -> lmem == 0B)
//     * Streaming-As fallback (K>160 or cur_slices<4, 31,744 B SMEM -> 2 CTAs/SM)
//   - 4-deep rolling-load TopK reduction (specialized K=8 & K=10 + generic K<=32)
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0.

#include "skinny_moe_nvfp4_common.cuh"

#include <array>
#include <atomic>
#include <mutex>

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::nvfp4_moe_detail::apply_swiglu_limit;
using onecat::sm70::nvfp4_moe_detail::fp8_e4m3_to_half2_pow7_dup;
using onecat::sm70::nvfp4_moe_detail::nvfp4_load_expert_scale;
using onecat::sm70::nvfp4_moe_detail::nvfp4_load_gscale;
using onecat::sm70::nvfp4_moe_detail::nvfp4_shared_gate;
using onecat::sm70::skinny_moe_detail::align256;
using onecat::sm70::wload::dequant_nvfp4_qpn2_x8;
using onecat::sm70::wload::h2_bits;
using onecat::sm70::wload::mma_m8n8k4_f32;

constexpr int kNvfp4PfTileM = 96;

__device__ __forceinline__ uint4 nvfp4_pf_ldg_cs_u4(const void* ptr) {
  uint4 v;
  asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
  return v;
}

__device__ __forceinline__ void nvfp4_pf_stg_cs_u4(void* ptr, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ void nvfp4_dequant16_to_smem(
    uint2 q_reg, uint8_t sc_reg, uint4& dst_lo, uint4& dst_hi) {
  const half2 sc7 = fp8_e4m3_to_half2_pow7_dup(sc_reg);
  half2 a0, a1, a2, a3, b0, b1, b2, b3;
  dequant_nvfp4_qpn2_x8(q_reg.x, sc7, a0, a1, a2, a3);
  dequant_nvfp4_qpn2_x8(q_reg.y, sc7, b0, b1, b2, b3);
  dst_lo = make_uint4(h2_bits(a0), h2_bits(a1), h2_bits(a2), h2_bits(a3));
  dst_hi = make_uint4(h2_bits(b0), h2_bits(b1), h2_bits(b2), h2_bits(b3));
}

__device__ __forceinline__ void nvfp4_pf_load_a_tile(
    const half* a_row_ptr0, const half* a_row_ptr1, int k_off, bool has_band2,
    int tid, uint4& a_reg0, uint4& a_reg1) {
  a_reg0 = a_row_ptr0
               ? __ldg(reinterpret_cast<const uint4*>(a_row_ptr0 + k_off))
               : make_uint4(0u, 0u, 0u, 0u);
  if (has_band2 && tid < 128) {
    a_reg1 = a_row_ptr1
                 ? __ldg(reinterpret_cast<const uint4*>(a_row_ptr1 + k_off))
                 : make_uint4(0u, 0u, 0u, 0u);
  }
}

template <int kBM, int kAsStride>
__device__ __forceinline__ void nvfp4_pf_store_a_tile(
    half (&As)[kBM][kAsStride], int a_r0, int a_r1, int a_c, bool has_band2,
    int tid, const uint4& a_reg0, const uint4& a_reg1) {
  *reinterpret_cast<uint4*>(&As[a_r0][a_c]) = a_reg0;
  if (has_band2 && tid < 128) {
    *reinterpret_cast<uint4*>(&As[a_r1][a_c]) = a_reg1;
  }
}

// Band-striped HMMA884 k=16 step (1..3 bands, row stride kRowStep = 32 or 64).
// Interleaves .x/.y across all active bands before .z/.w to hide HMMA latency;
// all accumulator indices are compile-time constants -> guaranteed lmem == 0B.
template <int kBands, int kRowStep, int kMaxBands, int kBM, int kAsStride>
__device__ __forceinline__ void nvfp4_pf_mma_k16_bands(
    float (&c0)[kMaxBands][8], float (&c1)[kMaxBands][8],
    const half (&As)[kBM][kAsStride], const uint4 (&Bs_lo)[4][2][32],
    const uint4 (&Bs_hi)[4][2][32], int b0_idx, int b1_idx, int g, int lane,
    int rr0, int k_col) {
  static_assert(kBands >= 1 && kBands <= kMaxBands, "kBands out of range");
  static_assert(kBM == kNvfp4PfTileM, "As row count must match kNvfp4PfTileM");
  constexpr int kB1 = (kMaxBands >= 2) ? 1 : 0;
  constexpr int kB2 = (kMaxBands >= 3) ? 2 : 0;
  auto k8 = [&](const uint4& ba, const uint4& bb, int col) {
    const uint4 a0 = *reinterpret_cast<const uint4*>(&As[rr0][col]);
    [[maybe_unused]] uint4 a1{}, a2{};
    if constexpr (kBands >= 2)
      a1 = *reinterpret_cast<const uint4*>(&As[rr0 + kRowStep][col]);
    if constexpr (kBands >= 3)
      a2 = *reinterpret_cast<const uint4*>(&As[rr0 + 2 * kRowStep][col]);
    mma_m8n8k4_f32(c0[0], a0.x, a0.y, ba.x, ba.y);
    mma_m8n8k4_f32(c1[0], a0.x, a0.y, bb.x, bb.y);
    if constexpr (kBands >= 2) {
      mma_m8n8k4_f32(c0[kB1], a1.x, a1.y, ba.x, ba.y);
      mma_m8n8k4_f32(c1[kB1], a1.x, a1.y, bb.x, bb.y);
    }
    if constexpr (kBands >= 3) {
      mma_m8n8k4_f32(c0[kB2], a2.x, a2.y, ba.x, ba.y);
      mma_m8n8k4_f32(c1[kB2], a2.x, a2.y, bb.x, bb.y);
    }
    mma_m8n8k4_f32(c0[0], a0.z, a0.w, ba.z, ba.w);
    mma_m8n8k4_f32(c1[0], a0.z, a0.w, bb.z, bb.w);
    if constexpr (kBands >= 2) {
      mma_m8n8k4_f32(c0[kB1], a1.z, a1.w, ba.z, ba.w);
      mma_m8n8k4_f32(c1[kB1], a1.z, a1.w, bb.z, bb.w);
    }
    if constexpr (kBands >= 3) {
      mma_m8n8k4_f32(c0[kB2], a2.z, a2.w, ba.z, ba.w);
      mma_m8n8k4_f32(c1[kB2], a2.z, a2.w, bb.z, bb.w);
    }
  };
  {
    const uint4 ba = Bs_lo[b0_idx][g][lane], bb = Bs_lo[b1_idx][g][lane];
    k8(ba, bb, k_col);
  }
  {
    const uint4 ba = Bs_hi[b0_idx][g][lane], bb = Bs_hi[b1_idx][g][lane];
    k8(ba, bb, k_col + 8);
  }
}

template <int kBands, int kRowStep, int kMaxBands, int kBM, int kAsStride>
__device__ __forceinline__ void nvfp4_pf_mma_k32_bands(
    float (&c0)[kMaxBands][8], float (&c1)[kMaxBands][8],
    const half (&As)[kBM][kAsStride], const uint4 (&Bs_lo)[4][2][32],
    const uint4 (&Bs_hi)[4][2][32], int b0_idx, int b1_idx, int lane, int rr0,
    int k_col) {
  nvfp4_pf_mma_k16_bands<kBands, kRowStep>(c0, c1, As, Bs_lo, Bs_hi, b0_idx,
                                           b1_idx, 0, lane, rr0, k_col);
  nvfp4_pf_mma_k16_bands<kBands, kRowStep>(c0, c1, As, Bs_lo, Bs_hi, b0_idx,
                                           b1_idx, 1, lane, rr0, k_col + 16);
}

// ============================================================================
// 1. Parallel Histogram, 256-Thread Warp-Scan Schedule & Scatter (BM=96)
// ============================================================================

__global__ __launch_bounds__(256) void nvfp4_pf_hist_kernel(
    const int32_t* __restrict__ topk_ids, int32_t* __restrict__ counts, int S,
    int E) {
  extern __shared__ int s_hist[];
  const bool use_smem = (E <= 1024);
  if (use_smem) {
    for (int i = threadIdx.x; i < E; i += blockDim.x) s_hist[i] = 0;
    __syncthreads();
  }
  const int stride = static_cast<int>(gridDim.x) * blockDim.x;
  for (int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x; i < S;
       i += stride) {
    const int e = __ldg(topk_ids + i);
    if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) {
      if (use_smem) {
        atomicAdd(&s_hist[e], 1);
      } else {
        atomicAdd(&counts[e], 1);
      }
    }
  }
  if (use_smem) {
    __syncthreads();
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
      const int v = s_hist[i];
      if (v > 0) atomicAdd(&counts[i], v);
    }
  }
}

__global__ __launch_bounds__(256) void nvfp4_pf_scan_schedule_kernel(
    const int32_t* __restrict__ counts, int32_t* __restrict__ offsets,
    int32_t* __restrict__ cursors, int32_t* __restrict__ tile_exp,
    int32_t* __restrict__ tile_start, int32_t* __restrict__ tile_count,
    int32_t* __restrict__ num_tiles, int E) {
  __shared__ int s_wc[8];
  __shared__ int s_wt[8];
  const int tx = static_cast<int>(threadIdx.x);
  const int lane = tx & 31;
  const int warp = tx >> 5;

  int run_off = 0;
  int run_tile = 0;
  for (int base = 0; base < E; base += 256) {
    const int e = base + tx;
    const int c = (e < E) ? counts[e] : 0;
    const int nt = (c + kNvfp4PfTileM - 1) / kNvfp4PfTileM;

    int vc = c;
    int vt = nt;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int pc = __shfl_up_sync(0xffffffffu, vc, d);
      const int pt = __shfl_up_sync(0xffffffffu, vt, d);
      if (lane >= d) {
        vc += pc;
        vt += pt;
      }
    }
    if (lane == 31) {
      s_wc[warp] = vc;
      s_wt[warp] = vt;
    }
    __syncthreads();

    if (warp == 0) {
      int wc = (lane < 8) ? s_wc[lane] : 0;
      int wt = (lane < 8) ? s_wt[lane] : 0;
#pragma unroll
      for (int d = 1; d < 8; d <<= 1) {
        const int pwc = __shfl_up_sync(0xffffffffu, wc, d);
        const int pwt = __shfl_up_sync(0xffffffffu, wt, d);
        if (lane >= d) {
          wc += pwc;
          wt += pwt;
        }
      }
      if (lane < 8) {
        s_wc[lane] = wc;
        s_wt[lane] = wt;
      }
    }
    __syncthreads();

    const int warp_off_c = (warp > 0) ? s_wc[warp - 1] : 0;
    const int warp_off_t = (warp > 0) ? s_wt[warp - 1] : 0;
    const int off_e = run_off + warp_off_c + (vc - c);
    const int toff_e = run_tile + warp_off_t + (vt - nt);

    if (e < E) {
      offsets[e] = off_e;
      cursors[e] = off_e;
      for (int i = 0; i < nt; ++i) {
        tile_exp[toff_e + i] = e;
        tile_start[toff_e + i] = off_e + i * kNvfp4PfTileM;
        const int rem = c - i * kNvfp4PfTileM;
        tile_count[toff_e + i] = (rem < kNvfp4PfTileM) ? rem : kNvfp4PfTileM;
      }
    }
    run_off += s_wc[7];
    run_tile += s_wt[7];
    __syncthreads();
  }
  if (tx == 0) {
    offsets[E] = run_off;
    num_tiles[0] = run_tile;
  }
}

__global__ __launch_bounds__(256) void nvfp4_pf_scatter_kernel(
    const int32_t* __restrict__ topk_ids, int32_t* __restrict__ cursors,
    int32_t* __restrict__ sorted_tok, int32_t* __restrict__ inv_perm, int S,
    int E, int top_k) {
  const int stride = static_cast<int>(gridDim.x) * blockDim.x;
  for (int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x; i < S;
       i += stride) {
    const int e = __ldg(topk_ids + i);
    if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) {
      const int pos = atomicAdd(&cursors[e], 1);
      sorted_tok[pos] = i / top_k;
      inv_perm[i] = pos;
    } else {
      inv_perm[i] = -1;
    }
  }
}

// ============================================================================
// 2. Double-Buffered SMEM HMMA884 W13 + SwiGLU/GeGLU (BM=96, BN=64x2, BK=32)
// ============================================================================

template <bool IsGeglu>
__device__ __forceinline__ half2 nvfp4_pf_act_pair(float g0, float g1, float u0,
                                                   float u1, float ep_sc,
                                                   float swiglu_limit,
                                                   float gate_cap = 0.0f,
                                                   float up_cap = 0.0f) {
  g0 *= ep_sc; g1 *= ep_sc; u0 *= ep_sc; u1 *= ep_sc;
  if (!IsGeglu && (gate_cap > 0.0f || up_cap > 0.0f)) {
    return __floats2half2_rn(
        onecat::sm70::nvfp4_moe_detail::nvfp4_softcap_swiglu_f32(g0, u0, gate_cap, up_cap),
        onecat::sm70::nvfp4_moe_detail::nvfp4_softcap_swiglu_f32(g1, u1, gate_cap, up_cap));
  }
  apply_swiglu_limit(g0, u0, swiglu_limit);
  apply_swiglu_limit(g1, u1, swiglu_limit);
  if constexpr (IsGeglu) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f, kCoeff = 0.044715f;
    const float y0 = 0.5f * g0 * (1.0f + tanhf(kSqrt2OverPi * (g0 + kCoeff * g0 * g0 * g0))) * u0;
    const float y1 = 0.5f * g1 * (1.0f + tanhf(kSqrt2OverPi * (g1 + kCoeff * g1 * g1 * g1))) * u1;
    return __floats2half2_rn(y0, y1);
  } else {
    return __floats2half2_rn(__fdividef(g0, 1.0f + __expf(-g0)) * u0,
                             __fdividef(g1, 1.0f + __expf(-g1)) * u1);
  }
}

#include "skinny_moe_nvfp4_prefill_w13.cuh"

template <bool IsGeglu>
__device__ __forceinline__ void nvfp4_pf_w13_store_band(
    half (&s_out)[kNvfp4PfTileM][72], const float (&cg)[8],
    const float (&cu)[8], int base_row, int row_a, int nbase, int col_a,
    int rows_ep, float ep_sc, float swiglu_limit, float gate_cap,
    float up_cap) {
  const int r0 = base_row + row_a, r2 = r0 + 2;
  if (r0 < rows_ep) {
    *reinterpret_cast<half2*>(&s_out[r0][nbase + col_a]) =
        nvfp4_pf_act_pair<IsGeglu>(cg[0], cg[1], cu[0], cu[1], ep_sc, swiglu_limit, gate_cap, up_cap);
    *reinterpret_cast<half2*>(&s_out[r0][nbase + col_a + 4]) =
        nvfp4_pf_act_pair<IsGeglu>(cg[4], cg[5], cu[4], cu[5], ep_sc, swiglu_limit, gate_cap, up_cap);
  }
  if (r2 < rows_ep) {
    *reinterpret_cast<half2*>(&s_out[r2][nbase + col_a]) =
        nvfp4_pf_act_pair<IsGeglu>(cg[2], cg[3], cu[2], cu[3], ep_sc, swiglu_limit, gate_cap, up_cap);
    *reinterpret_cast<half2*>(&s_out[r2][nbase + col_a + 4]) =
        nvfp4_pf_act_pair<IsGeglu>(cg[6], cg[7], cu[6], cu[7], ep_sc, swiglu_limit, gate_cap, up_cap);
  }
}

template <bool Vec4, bool IsGeglu>
__global__ __launch_bounds__(256, 2) void nvfp4_pf_w13_smem_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, float gscale_host,
    const half* __restrict__ x, half* __restrict__ act_sorted,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ tile_exp,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ num_tiles, int inter, int K,
    float swiglu_limit, float gate_softcap, float up_softcap) {
  constexpr int BM = kNvfp4PfTileM;  // 96 (3 x 32-row bands)
  constexpr int BK = 32;
  constexpr int MB = 3;
  constexpr int AS_STRIDE = BK + 8;  // 40 halfs = 80 B (bank-conflict-free)

  const int half_tiles = inter >> 5;
  const int n_tiles = half_tiles << 1;
  const int n_y = (half_tiles + 1) >> 1;

  // 1D tile-outer, n_y-inner: all N-blocks of an M-tile co-execute and hit x in L2.
  const int bid = static_cast<int>(blockIdx.x);
  const int t_idx = bid / n_y;
  if (t_idx >= __ldg(num_tiles)) return;
  const int ny_idx = bid - t_idx * n_y;
  const int e = __ldg(tile_exp + t_idx);
  const int m_start = __ldg(tile_start + t_idx);
  const int rows = __ldg(tile_count + t_idx);
  if (rows <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const bool is_odd_tail = (ny_idx * 2 + 1 == half_tiles);
  const bool has_band2 = (rows > 64);

  union SharedW13Nvfp4 {
    struct {
      half As[2][BM][AS_STRIDE];  // 15,360 B (2 * 96 * 40 * 2)
      uint4 Bs_lo[2][4][2][32];   //  8,192 B (b_tile 0,2=gate, 1,3=up)
      uint4 Bs_hi[2][4][2][32];   //  8,192 B
    } ml;                         // 31,744 B <= 32 KiB -> 2 CTAs/SM @ 96 KiB
    half s_out[BM][72];           // 13,824 B (96 * 72 * 2)
  };
  static_assert(sizeof(SharedW13Nvfp4) == 31744,
                "SharedW13Nvfp4 expected 31,744 B");
  static_assert(sizeof(SharedW13Nvfp4) <= 32768,
                "SharedW13Nvfp4 exceeds 32 KiB SMEM budget");
  __shared__ __align__(16) SharedW13Nvfp4 smem;
  __shared__ int s_meta[4];  // [e, m_start, rows, ny_idx] frees 4 regs across K-loop
  if (tid == 0) {
    s_meta[0] = e;
    s_meta[1] = m_start;
    s_meta[2] = rows;
    s_meta[3] = ny_idx;
  }

  // Pass 0 (all 256 threads) covers rows 0..63; pass 1 (tid < 128) covers 64..95
  // and is completely skipped when rows <= 64.
  const int a_r0 = tid >> 2;
  const int a_r1 = 64 + a_r0;
  const int a_c = (tid & 3) * 8;
  const half* a_row_ptr0 =
      (a_r0 < rows)
          ? (x + static_cast<size_t>(__ldg(sorted_tok + m_start + a_r0)) * K +
             a_c)
          : nullptr;
  const half* a_row_ptr1 =
      (tid < 128 && a_r1 < rows)
          ? (x + static_cast<size_t>(__ldg(sorted_tok + m_start + a_r1)) * K +
             a_c)
          : nullptr;

  // Cooperative NVFP4 weight load+dequant across all 8 warps:
  // 4 logical tiles (g0, u0, g1, u1) x 2 K-groups (k+0..15, k+16..31).
  const int b_tile = wid >> 1;
  const int b_g = wid & 1;
  const int b_wn = b_tile >> 1;
  const int b_is_up = b_tile & 1;
  const int sc_shift = (b_g * 2 + b_is_up) * 8;
  const int b_tg = ny_idx * 2 + b_wn;
  const bool b_valid = (b_tg < half_tiles);
  const int b_tg_safe = b_valid ? b_tg : 0;

  const int G = K >> 4;
  const int n_ksteps = K >> 5;

  const uint4* cb_v4 = nullptr;
  const uint32_t* sb_v4 = nullptr;
  const uint2* cb_q2 = nullptr;
  const uint8_t* sb_q2 = nullptr;
  if constexpr (Vec4) {
    const size_t tb = static_cast<size_t>(e) * half_tiles + b_tg_safe;
    cb_v4 = reinterpret_cast<const uint4*>(qcodes) + tb * G * 32u + lane;
    sb_v4 =
        reinterpret_cast<const uint32_t*>(qscales) + tb * n_ksteps * 32u + lane;
  } else {
    const int b_phys_tile = b_tg_safe + b_is_up * half_tiles;
    const size_t tb = static_cast<size_t>(e) * n_tiles + b_phys_tile;
    cb_q2 = reinterpret_cast<const uint2*>(qcodes) + tb * G * 32u + lane;
    sb_q2 = qscales + tb * G * 32u + lane;
  }

  auto load_b_raw = [&](int ks, uint2& q_out, uint8_t& sc_out) {
    if constexpr (Vec4) {
      const uint4 q4 =
          __ldg(cb_v4 + static_cast<size_t>(ks * 2 + b_g) * 32u);
      q_out = b_is_up ? make_uint2(q4.z, q4.w) : make_uint2(q4.x, q4.y);
      const uint32_t s4 = __ldg(sb_v4 + static_cast<size_t>(ks) * 32u);
      sc_out = static_cast<uint8_t>((s4 >> sc_shift) & 0xFFu);
    } else {
      const size_t g_off = static_cast<size_t>(ks * 2 + b_g) * 32u;
      q_out = __ldg(cb_q2 + g_off);
      sc_out = __ldg(sb_q2 + g_off);
    }
  };

  {
    uint4 a_reg0{}, a_reg1{};
    nvfp4_pf_load_a_tile(a_row_ptr0, a_row_ptr1, 0, has_band2, tid, a_reg0,
                         a_reg1);
    uint2 q_reg0{};
    uint8_t sc_reg0 = 0u;
    if (b_valid) load_b_raw(0, q_reg0, sc_reg0);

    nvfp4_pf_store_a_tile(smem.ml.As[0], a_r0, a_r1, a_c, has_band2, tid,
                          a_reg0, a_reg1);
    if (b_valid) {
      nvfp4_dequant16_to_smem(q_reg0, sc_reg0,
                              smem.ml.Bs_lo[0][b_tile][b_g][lane],
                              smem.ml.Bs_hi[0][b_tile][b_g][lane]);
    }
  }
  __syncthreads();

  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);

  if (is_odd_tail) {
    // Full-8-warp odd-tail path (e.g. inter=160 -> half_tiles=5, ny_idx=2):
    // band 0 (wid*8) covers rows 0..63 across all 8 warps;
    // band 1 (64+wid*8, wid<4) covers rows 64..95 and is skipped if rows <= 64.
    const int m_off0 = wid * 8;
    const int m_off1 = 64 + m_off0;
    const bool valid0 = (m_off0 < rows);
    const bool valid1 = (wid < 4) && (m_off1 < rows);
    const int rr0 = m_off0 + r;

    float cg[2][8] = {};
    float cu[2][8] = {};

    auto run_odd_kloop = [&]<bool kHasBand2>() {
      uint4 a_reg0{}, a_reg1{};
      uint2 q_reg{};
      uint8_t sc_reg = 0u;
      int cur = 0;
      for (int ks = 0; ks < n_ksteps; ++ks) {
        const int nxt = cur ^ 1;
        const bool has_next = (ks + 1 < n_ksteps);
        if (has_next) {
          nvfp4_pf_load_a_tile(a_row_ptr0, a_row_ptr1, (ks + 1) * BK, kHasBand2,
                               tid, a_reg0, a_reg1);
          if (b_valid) load_b_raw(ks + 1, q_reg, sc_reg);
        }

        if constexpr (kHasBand2) {
          if (wid < 4) {
            nvfp4_pf_mma_k32_bands<2, 64>(cg, cu, smem.ml.As[cur],
                                          smem.ml.Bs_lo[cur],
                                          smem.ml.Bs_hi[cur], 0, 1, lane, rr0,
                                          0);
          } else {
            nvfp4_pf_mma_k32_bands<1, 64>(cg, cu, smem.ml.As[cur],
                                          smem.ml.Bs_lo[cur],
                                          smem.ml.Bs_hi[cur], 0, 1, lane, rr0,
                                          0);
          }
        } else {
          nvfp4_pf_mma_k32_bands<1, 64>(cg, cu, smem.ml.As[cur],
                                        smem.ml.Bs_lo[cur], smem.ml.Bs_hi[cur],
                                        0, 1, lane, rr0, 0);
        }

        if (has_next) {
          nvfp4_pf_store_a_tile(smem.ml.As[nxt], a_r0, a_r1, a_c, kHasBand2,
                                tid, a_reg0, a_reg1);
          if (b_valid) {
            nvfp4_dequant16_to_smem(q_reg, sc_reg,
                                    smem.ml.Bs_lo[nxt][b_tile][b_g][lane],
                                    smem.ml.Bs_hi[nxt][b_tile][b_g][lane]);
          }
          __syncthreads();
          cur = nxt;
        }
      }
    };
    if (has_band2) {
      run_odd_kloop.template operator()<true>();
    } else {
      run_odd_kloop.template operator()<false>();
    }

    __syncthreads();
    if (valid0) {
      const int e_ep = s_meta[0];
      const int rows_ep = s_meta[2];
      const float ep_sc =
          nvfp4_load_gscale(gscales, e_ep, gscale_host) * 128.0f;
      const int qp = (lane >> 2) & 3;
      const int row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
      const int col_a = (lane & 2);
      const int nbase = qp * 8;
      nvfp4_pf_w13_store_band<IsGeglu>(smem.s_out, cg[0], cu[0], m_off0, row_a,
                                       nbase, col_a, rows_ep, ep_sc,
                                       swiglu_limit, gate_softcap, up_softcap);
      if (valid1) {
        nvfp4_pf_w13_store_band<IsGeglu>(smem.s_out, cg[1], cu[1], m_off1,
                                         row_a, nbase, col_a, rows_ep, ep_sc,
                                         swiglu_limit, gate_softcap, up_softcap);
      }
    }
  } else {
    // Band-striped 4x2 warp layout: band mb in {0, 1, 2} maps wm to rows
    // mb * 32 + wm * 8 .. +7 so small tiles keep all 4 wm warps active and
    // skip unused bands cleanly (rows <= 32 -> 1 band, <= 64 -> 2 bands).
    const int wm = wid >> 1;
    const int wn = wid & 1;
    const int m_off0 = wm * 8;
    const bool valid0 = (m_off0 < rows);
    const bool valid1 = (m_off0 + 32 < rows);
    const bool valid2 = (m_off0 + 64 < rows);
    const int b0_idx = wn * 2;
    const int b1_idx = wn * 2 + 1;
    const int rr0 = m_off0 + r;

    float cg[MB][8] = {};
    float cu[MB][8] = {};

    auto run_main_kloop = [&]<int kBands>() {
      constexpr bool kB2 = (kBands == 3);
      uint4 a_reg0{}, a_reg1{};
      uint2 q_reg{};
      uint8_t sc_reg = 0u;
      int cur = 0;
      for (int ks = 0; ks < n_ksteps; ++ks) {
        const int nxt = cur ^ 1;
        const bool has_next = (ks + 1 < n_ksteps);
        if (has_next) {
          nvfp4_pf_load_a_tile(a_row_ptr0, a_row_ptr1, (ks + 1) * BK, kB2, tid,
                               a_reg0, a_reg1);
          load_b_raw(ks + 1, q_reg, sc_reg);
        }

        nvfp4_pf_mma_k32_bands<kBands, 32>(cg, cu, smem.ml.As[cur],
                                           smem.ml.Bs_lo[cur],
                                           smem.ml.Bs_hi[cur], b0_idx, b1_idx,
                                           lane, rr0, 0);

        if (has_next) {
          nvfp4_pf_store_a_tile(smem.ml.As[nxt], a_r0, a_r1, a_c, kB2, tid,
                                a_reg0, a_reg1);
          nvfp4_dequant16_to_smem(q_reg, sc_reg,
                                  smem.ml.Bs_lo[nxt][b_tile][b_g][lane],
                                  smem.ml.Bs_hi[nxt][b_tile][b_g][lane]);
          __syncthreads();
          cur = nxt;
        }
      }
    };
    if (rows > 64) {
      run_main_kloop.template operator()<3>();
    } else if (rows > 32) {
      run_main_kloop.template operator()<2>();
    } else {
      run_main_kloop.template operator()<1>();
    }

    __syncthreads();
    if (valid0) {
      const int e_ep = s_meta[0];
      const int rows_ep = s_meta[2];
      const float ep_sc =
          nvfp4_load_gscale(gscales, e_ep, gscale_host) * 128.0f;
      const int qp = (lane >> 2) & 3;
      const int row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
      const int col_a = (lane & 2);
      const int nbase = wn * 32 + qp * 8;
      nvfp4_pf_w13_store_band<IsGeglu>(smem.s_out, cg[0], cu[0], m_off0, row_a,
                                       nbase, col_a, rows_ep, ep_sc,
                                       swiglu_limit, gate_softcap, up_softcap);
      if (valid1) {
        nvfp4_pf_w13_store_band<IsGeglu>(smem.s_out, cg[1], cu[1], m_off0 + 32,
                                         row_a, nbase, col_a, rows_ep, ep_sc,
                                         swiglu_limit, gate_softcap, up_softcap);
      }
      if (valid2) {
        nvfp4_pf_w13_store_band<IsGeglu>(smem.s_out, cg[2], cu[2], m_off0 + 64,
                                         row_a, nbase, col_a, rows_ep, ep_sc,
                                         swiglu_limit, gate_softcap, up_softcap);
      }
    }
  }
  __syncthreads();

  const int m_start_ep = s_meta[1];
  const int rows_ep = s_meta[2];
  const int base_col = s_meta[3] * 64;
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    if (i * 32 < rows_ep) {
      const int vid = tid + i * 256;
      const int orow = vid >> 3;
      const int ocol8 = (vid & 7) * 8;
      if (orow < rows_ep && base_col + ocol8 < inter) {
        *reinterpret_cast<uint4*>(
            act_sorted + static_cast<size_t>(m_start_ep + orow) * inter +
            base_col + ocol8) =
            *reinterpret_cast<const uint4*>(&smem.s_out[orow][ocol8]);
      }
    }
  }
}

// ============================================================================
// 3. Double-Buffered SMEM HMMA884 Zero-Atomic Strip W2 (BM=96, BN=128, BK=32)
// ============================================================================

// Flushes one 32-row band of W2 FP32 accumulators through smem s_out[32][136]
// into coalesced 16B streaming stores on y_slots.
__device__ __forceinline__ void nvfp4_pf_w2_flush_band(
    half (&s_out)[32][136], const float (&b0)[8], const float (&b1)[8],
    bool v0_col, bool v1_col, int wm, int row_a, int col_a, int nb0, int nb1,
    float ep_sc, int band, int rows, int tid, int m_start, int base_col,
    int y_base_col, int N, int y_stride, half* __restrict__ y_slots) {
  const int band_row0 = band * 32;
  const int lrow0 = wm * 8 + row_a;
  const int lrow2 = lrow0 + 2;
  const int grow0 = band_row0 + lrow0;
  const int grow2 = band_row0 + lrow2;
  auto st_tile = [&](const float (&b)[8], int nb) {
    if (grow0 < rows) {
      *reinterpret_cast<half2*>(&s_out[lrow0][nb + col_a]) =
          __floats2half2_rn(b[0] * ep_sc, b[1] * ep_sc);
      *reinterpret_cast<half2*>(&s_out[lrow0][nb + col_a + 4]) =
          __floats2half2_rn(b[4] * ep_sc, b[5] * ep_sc);
    }
    if (grow2 < rows) {
      *reinterpret_cast<half2*>(&s_out[lrow2][nb + col_a]) =
          __floats2half2_rn(b[2] * ep_sc, b[3] * ep_sc);
      *reinterpret_cast<half2*>(&s_out[lrow2][nb + col_a + 4]) =
          __floats2half2_rn(b[6] * ep_sc, b[7] * ep_sc);
    }
  };
  if (v0_col) st_tile(b0, nb0);
  if (v1_col) st_tile(b1, nb1);
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int vid = tid + i * 256;
    const int lrow = vid >> 4;
    const int ocol8 = (vid & 15) * 8;
    const int grow = band_row0 + lrow;
    if (grow < rows && base_col + ocol8 < N) {
      nvfp4_pf_stg_cs_u4(
          y_slots + static_cast<size_t>(m_start + grow) * y_stride +
              y_base_col + ocol8,
          *reinterpret_cast<const uint4*>(&s_out[lrow][ocol8]));
    }
  }
}

__device__ __forceinline__ void nvfp4_pf_w2_flush_all(
    half (&s_out)[32][136], const float (&c0)[3][8], const float (&c1)[3][8],
    bool v0_col, bool v1_col, int wm, int row_a, int col_a, int nb0, int nb1,
    float ep_sc, int rows, int tid, int m_start, int base_col, int y_base_col,
    int N, int y_stride, half* __restrict__ y_slots) {
  nvfp4_pf_w2_flush_band(s_out, c0[0], c1[0], v0_col, v1_col, wm, row_a, col_a,
                         nb0, nb1, ep_sc, 0, rows, tid, m_start, base_col,
                         y_base_col, N, y_stride, y_slots);
  if (rows > 32) {
    __syncthreads();
    nvfp4_pf_w2_flush_band(s_out, c0[1], c1[1], v0_col, v1_col, wm, row_a,
                           col_a, nb0, nb1, ep_sc, 1, rows, tid, m_start,
                           base_col, y_base_col, N, y_stride, y_slots);
  }
  if (rows > 64) {
    __syncthreads();
    nvfp4_pf_w2_flush_band(s_out, c0[2], c1[2], v0_col, v1_col, wm, row_a,
                           col_a, nb0, nb1, ep_sc, 2, rows, tid, m_start,
                           base_col, y_base_col, N, y_stride, y_slots);
  }
}

template <bool Vec4>
__global__ __launch_bounds__(256, 2) void nvfp4_pf_w2_smem_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, float gscale_host,
    const float* __restrict__ per_expert_scale,
    const half* __restrict__ act_sorted, half* __restrict__ y_slots,
    const int32_t* __restrict__ tile_exp,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ num_tiles, int N, int K, int n_blk_base,
    int cur_slices, int y_stride) {
  constexpr int BM = kNvfp4PfTileM;  // 96 (3 x 32-row bands)
  constexpr int BK = 32;
  constexpr int MB = 3;
  constexpr int kBandM = 32;
  constexpr int AS_STRIDE = BK + 8;  // 40 halfs = 80 B (bank-conflict-free)

  // 1D tile-outer, slice-inner: act_sorted stays L2-resident across slices.
  const int bid = static_cast<int>(blockIdx.x);
  const int t_idx = bid / cur_slices;
  if (t_idx >= __ldg(num_tiles)) return;
  const int local_n_blk = bid - t_idx * cur_slices;
  const int n_blk = n_blk_base + local_n_blk;
  const int e = __ldg(tile_exp + t_idx);
  const int m_start = __ldg(tile_start + t_idx);
  const int rows = __ldg(tile_count + t_idx);
  if (rows <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int wm = wid >> 1;
  const int wn = wid & 1;
  const bool has_band2 = (rows > 64);

  const int n_tiles = N >> 5;
  const int tn0 = (n_blk * 2 + wn) * 2;
  const int tn1 = tn0 + 1;
  const bool v0_col = (tn0 < n_tiles);
  const bool v1_col = (tn1 < n_tiles);
  const int m_off0 = wm * 8;

  union SharedW2Nvfp4 {
    struct {
      half As[2][BM][AS_STRIDE];  // 15,360 B (2 * 96 * 40 * 2)
      uint4 Bs_lo[2][4][2][32];   //  8,192 B
      uint4 Bs_hi[2][4][2][32];   //  8,192 B
    } ml;                         // 31,744 B <= 32 KiB -> 2 CTAs/SM @ 96 KiB
    half s_out[kBandM][136];      //  8,704 B (32 * 136 * 2)
  };
  static_assert(sizeof(SharedW2Nvfp4) == 31744,
                "SharedW2Nvfp4 expected 31,744 B");
  static_assert(sizeof(SharedW2Nvfp4) <= 32768,
                "SharedW2Nvfp4 exceeds 32 KiB SMEM budget");
  __shared__ __align__(16) SharedW2Nvfp4 smem;
  __shared__ int s_meta[4];  // [e, m_start, rows, local_n_blk]
  if (tid == 0) {
    s_meta[0] = e;
    s_meta[1] = m_start;
    s_meta[2] = rows;
    s_meta[3] = local_n_blk;
  }

  const int a_r0 = tid >> 2;
  const int a_r1 = 64 + a_r0;
  const int a_c = (tid & 3) * 8;
  const half* a_row_ptr0 =
      (a_r0 < rows)
          ? (act_sorted + static_cast<size_t>(m_start + a_r0) * K + a_c)
          : nullptr;
  const half* a_row_ptr1 =
      (tid < 128 && a_r1 < rows)
          ? (act_sorted + static_cast<size_t>(m_start + a_r1) * K + a_c)
          : nullptr;

  const int b_tile = wid >> 1;
  const int b_g = wid & 1;
  const int sc_shift = b_g * 8;
  const int b_tn = n_blk * 4 + b_tile;
  const bool b_valid = (b_tn < n_tiles);
  const int b_tn_safe = b_valid ? b_tn : 0;

  const int G = K >> 4;
  const int n_ksteps = K >> 5;

  const uint4* cb_v4 = nullptr;
  const uint16_t* sb_v4 = nullptr;
  const uint2* cb_q2 = nullptr;
  const uint8_t* sb_q2 = nullptr;
  const size_t tb = static_cast<size_t>(e) * n_tiles + b_tn_safe;
  if constexpr (Vec4) {
    cb_v4 = reinterpret_cast<const uint4*>(qcodes) + tb * n_ksteps * 32u + lane;
    sb_v4 =
        reinterpret_cast<const uint16_t*>(qscales) + tb * n_ksteps * 32u + lane;
  } else {
    cb_q2 = reinterpret_cast<const uint2*>(qcodes) + tb * G * 32u + lane;
    sb_q2 = qscales + tb * G * 32u + lane;
  }

  auto load_b = [&](int ks, uint2& q_out, uint8_t& sc_out) {
    if (!b_valid) {
      q_out = make_uint2(0u, 0u);
      sc_out = 0u;
      return;
    }
    if constexpr (Vec4) {
      const uint4 q4 = __ldg(cb_v4 + static_cast<size_t>(ks) * 32u);
      q_out = (b_g == 0) ? make_uint2(q4.x, q4.y) : make_uint2(q4.z, q4.w);
      const uint16_t s2 = __ldg(sb_v4 + static_cast<size_t>(ks) * 32u);
      sc_out = static_cast<uint8_t>((s2 >> sc_shift) & 0xFFu);
    } else {
      const size_t g_off = static_cast<size_t>(ks * 2 + b_g) * 32u;
      q_out = __ldg(cb_q2 + g_off);
      sc_out = __ldg(sb_q2 + g_off);
    }
  };

  uint4 a_reg0{}, a_reg1{};
  nvfp4_pf_load_a_tile(a_row_ptr0, a_row_ptr1, 0, has_band2, tid, a_reg0,
                       a_reg1);
  uint2 q_reg{};
  uint8_t sc_reg = 0u;
  load_b(0, q_reg, sc_reg);

  nvfp4_pf_store_a_tile(smem.ml.As[0], a_r0, a_r1, a_c, has_band2, tid, a_reg0,
                        a_reg1);
  nvfp4_dequant16_to_smem(q_reg, sc_reg, smem.ml.Bs_lo[0][b_tile][b_g][lane],
                          smem.ml.Bs_hi[0][b_tile][b_g][lane]);
  __syncthreads();

  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int b0_idx = wn * 2;
  const int b1_idx = wn * 2 + 1;
  const int rr0 = m_off0 + r;

  float c0[MB][8] = {};
  float c1[MB][8] = {};

  auto run_w2_kloop = [&]<int kBands>() {
    constexpr bool kB2 = (kBands == 3);
    int cur = 0;
    for (int ks = 0; ks < n_ksteps; ++ks) {
      const int nxt = cur ^ 1;
      const bool has_next = (ks + 1 < n_ksteps);
      if (has_next) {
        nvfp4_pf_load_a_tile(a_row_ptr0, a_row_ptr1, (ks + 1) * BK, kB2, tid,
                             a_reg0, a_reg1);
        load_b(ks + 1, q_reg, sc_reg);
      }

      nvfp4_pf_mma_k32_bands<kBands, 32>(c0, c1, smem.ml.As[cur],
                                         smem.ml.Bs_lo[cur], smem.ml.Bs_hi[cur],
                                         b0_idx, b1_idx, lane, rr0, 0);

      if (has_next) {
        nvfp4_pf_store_a_tile(smem.ml.As[nxt], a_r0, a_r1, a_c, kB2, tid,
                              a_reg0, a_reg1);
        nvfp4_dequant16_to_smem(q_reg, sc_reg,
                                smem.ml.Bs_lo[nxt][b_tile][b_g][lane],
                                smem.ml.Bs_hi[nxt][b_tile][b_g][lane]);
        __syncthreads();
        cur = nxt;
      }
    }
  };
  if (rows > 64) {
    run_w2_kloop.template operator()<3>();
  } else if (rows > 32) {
    run_w2_kloop.template operator()<2>();
  } else {
    run_w2_kloop.template operator()<1>();
  }

  __syncthreads();
  const int e_ep = s_meta[0];
  const int m_start_ep = s_meta[1];
  const int rows_ep = s_meta[2];
  const int local_n_blk_ep = s_meta[3];
  const float ep_sc = nvfp4_load_gscale(gscales, e_ep, gscale_host) * 128.0f *
                      nvfp4_load_expert_scale(per_expert_scale, e_ep);
  const int row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int col_a = (lane & 2);
  const int nb0 = (wn * 2) * 32 + qp * 8;
  const int nb1 = (wn * 2 + 1) * 32 + qp * 8;
  const int base_col = (n_blk_base + local_n_blk_ep) * 128;
  const int y_base_col = local_n_blk_ep * 128;

  nvfp4_pf_w2_flush_all(smem.s_out, c0, c1, v0_col, v1_col, wm, row_a, col_a,
                        nb0, nb1, ep_sc, rows_ep, tid, m_start_ep, base_col,
                        y_base_col, N, y_stride, y_slots);
}

// Resident-As multi-slice W2 fast path (K <= kMaxK, K % 32 == 0, cur_slices >= 4):
// Loads act_sorted[BM, K] ONCE per CTA into persistent SMEM As[BM][kMaxK + 8]
// (32,256 B for BM=96, kMaxK=160) and amortizes it across up to 4 consecutive
// BN=128 slices (5 CTAs/tile for H=2560, 4 CTAs/tile for H=2048; banded
// s_out[32][136] = 8,704 B aliases Bs[2] = 16,384 B -> 48,640 B <= 48 KiB ->
// 2 CTAs/SM @ 96 KiB, 128 regs/thread budget -> guaranteed lmem == 0B).
template <bool Vec4, int kMaxK>
__global__ __launch_bounds__(256, 2) void nvfp4_pf_w2_resident_as_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, float gscale_host,
    const float* __restrict__ per_expert_scale,
    const half* __restrict__ act_sorted, half* __restrict__ y_slots,
    const int32_t* __restrict__ tile_exp,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ num_tiles, int N, int K, int n_blk_base,
    int cur_slices, int y_stride) {
  constexpr int BM = kNvfp4PfTileM;  // 96 (3 x 32-row bands)
  constexpr int BK = 32;
  constexpr int MB = 3;
  constexpr int kBandM = 32;
  constexpr int kSlicesPerCta = 4;
  constexpr int kMaxKSteps = kMaxK / BK;
  constexpr int AS_STRIDE = kMaxK + 8;  // 168 = 160 + 8 (bank-conflict-free)
  static_assert(kMaxK % BK == 0, "kMaxK must be a multiple of BK=32");
  static_assert(AS_STRIDE % 8 == 0, "AS_STRIDE must preserve 16B alignment");

  const int n_slice_groups = (cur_slices + kSlicesPerCta - 1) / kSlicesPerCta;
  const int bid = static_cast<int>(blockIdx.x);
  const int t_idx = bid / n_slice_groups;
  if (t_idx >= __ldg(num_tiles)) return;
  const int sg = bid - t_idx * n_slice_groups;
  const int local_n_blk0 = sg * kSlicesPerCta;
  if (local_n_blk0 >= cur_slices) return;
  const int e = __ldg(tile_exp + t_idx);
  const int m_start = __ldg(tile_start + t_idx);
  const int rows = __ldg(tile_count + t_idx);
  if (rows <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int wm = wid >> 1;
  const int wn = wid & 1;

  struct SharedW2ResidentAs {
    half As[BM][AS_STRIDE];        // 32,256 B (96 * 168 * 2)
    union {
      struct {
        uint4 Bs_lo[2][4][2][32];  //  8,192 B
        uint4 Bs_hi[2][4][2][32];  //  8,192 B
      } ml;                        // 16,384 B
      half s_out[kBandM][136];     //  8,704 B (32 * 136 * 2)
    } u;
  };  // Total = 48,640 B <= 49,152 B (48 KiB) -> 2 CTAs/SM @ 96 KiB
  static_assert(sizeof(SharedW2ResidentAs) ==
                    BM * AS_STRIDE * sizeof(half) + 16384,
                "SharedW2ResidentAs unexpected layout padding");
  static_assert(sizeof(SharedW2ResidentAs) <= 49152,
                "SharedW2ResidentAs exceeds 48 KiB static SMEM limit");
  __shared__ __align__(16) SharedW2ResidentAs smem;

  const int G = K >> 4;
  const int n_ksteps = K >> 5;
  const int n_tiles = N >> 5;
  const int b_tile = wid >> 1;
  const int b_g = wid & 1;
  const int sc_shift = b_g * 8;
  const int b_tn0 = (n_blk_base + local_n_blk0) * 4 + b_tile;
  const int b_tn0_safe = (b_tn0 < n_tiles) ? b_tn0 : 0;

  const uint4* cb_v4 = nullptr;
  const uint16_t* sb_v4 = nullptr;
  const uint2* cb_q2 = nullptr;
  const uint8_t* sb_q2 = nullptr;
  const size_t tb0 = static_cast<size_t>(e) * n_tiles + b_tn0_safe;
  if constexpr (Vec4) {
    cb_v4 =
        reinterpret_cast<const uint4*>(qcodes) + tb0 * n_ksteps * 32u + lane;
    sb_v4 = reinterpret_cast<const uint16_t*>(qscales) + tb0 * n_ksteps * 32u +
            lane;
  } else {
    cb_q2 = reinterpret_cast<const uint2*>(qcodes) + tb0 * G * 32u + lane;
    sb_q2 = qscales + tb0 * G * 32u + lane;
  }

  auto load_b_sl = [&](int sl_idx, int ks, uint2& q_out, uint8_t& sc_out) {
    if (b_tn0 + sl_idx * 4 >= n_tiles) {
      q_out = make_uint2(0u, 0u);
      sc_out = 0u;
      return;
    }
    if constexpr (Vec4) {
      const size_t off =
          static_cast<size_t>(sl_idx * 4 * n_ksteps + ks) * 32u;
      const uint4 q4 = __ldg(cb_v4 + off);
      q_out = (b_g == 0) ? make_uint2(q4.x, q4.y) : make_uint2(q4.z, q4.w);
      const uint16_t s2 = __ldg(sb_v4 + off);
      sc_out = static_cast<uint8_t>((s2 >> sc_shift) & 0xFFu);
    } else {
      const size_t g_off =
          static_cast<size_t>(sl_idx * 4 * G + ks * 2 + b_g) * 32u;
      q_out = __ldg(cb_q2 + g_off);
      sc_out = __ldg(sb_q2 + g_off);
    }
  };

  // Load act_sorted[BM, K] ONCE per CTA into resident smem.As with full MLP,
  // overlapped with sl=0, ks=0 weight prefetch.
  uint2 q_reg{};
  uint8_t sc_reg = 0u;
  {
    const int a_r0 = tid >> 2;
    const int a_c = (tid & 3) * 8;
    auto load_ksteps = [&](int row, uint4 (&buf)[kMaxKSteps]) {
      const half* ptr =
          (row < rows)
              ? (act_sorted + static_cast<size_t>(m_start + row) * K + a_c)
              : nullptr;
#pragma unroll
      for (int ks = 0; ks < kMaxKSteps; ++ks) {
        buf[ks] = (ks < n_ksteps && ptr != nullptr)
                      ? __ldg(reinterpret_cast<const uint4*>(ptr + ks * BK))
                      : make_uint4(0u, 0u, 0u, 0u);
      }
    };
    uint4 a_buf0[kMaxKSteps];
    load_ksteps(a_r0, a_buf0);
    if (rows > 64 && tid < 128) {
      const int a_r1 = 64 + a_r0;
      uint4 a_buf1[kMaxKSteps];
      load_ksteps(a_r1, a_buf1);
      load_b_sl(0, 0, q_reg, sc_reg);
#pragma unroll
      for (int ks = 0; ks < kMaxKSteps; ++ks) {
        if (ks < n_ksteps) {
          *reinterpret_cast<uint4*>(&smem.As[a_r0][ks * BK + a_c]) = a_buf0[ks];
          *reinterpret_cast<uint4*>(&smem.As[a_r1][ks * BK + a_c]) = a_buf1[ks];
        }
      }
    } else {
      load_b_sl(0, 0, q_reg, sc_reg);
#pragma unroll
      for (int ks = 0; ks < kMaxKSteps; ++ks) {
        if (ks < n_ksteps) {
          *reinterpret_cast<uint4*>(&smem.As[a_r0][ks * BK + a_c]) = a_buf0[ks];
        }
      }
    }
  }

  const int m_off0 = wm * 8;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int b0_idx = wn * 2;
  const int b1_idx = wn * 2 + 1;
  const int rr0 = m_off0 + r;
  const int row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int col_a = (lane & 2);
  const int nb0 = (wn * 2) * 32 + qp * 8;
  const int nb1 = (wn * 2 + 1) * 32 + qp * 8;
  const float ep_sc = nvfp4_load_gscale(gscales, e, gscale_host) * 128.0f *
                      nvfp4_load_expert_scale(per_expert_scale, e);

#pragma unroll 1
  for (int sl = 0; sl < kSlicesPerCta; ++sl) {
    const int local_n_blk = local_n_blk0 + sl;
    if (local_n_blk >= cur_slices) break;
    const int n_blk = n_blk_base + local_n_blk;
    const bool has_next_sl =
        (sl + 1 < kSlicesPerCta) && (local_n_blk + 1 < cur_slices);

    const int tn0 = (n_blk * 2 + wn) * 2;
    const int tn1 = tn0 + 1;
    const bool v0_col = (tn0 < n_tiles);
    const bool v1_col = (tn1 < n_tiles);

    nvfp4_dequant16_to_smem(q_reg, sc_reg,
                            smem.u.ml.Bs_lo[0][b_tile][b_g][lane],
                            smem.u.ml.Bs_hi[0][b_tile][b_g][lane]);
    __syncthreads();

    float c0[MB][8] = {};
    float c1[MB][8] = {};

    auto run_res_kloop = [&]<int kBands>() {
      int cur = 0;
      for (int ks = 0; ks < n_ksteps; ++ks) {
        const int nxt = cur ^ 1;
        const bool has_next_k = (ks + 1 < n_ksteps);
        if (has_next_k) {
          load_b_sl(sl, ks + 1, q_reg, sc_reg);
        }

        const int k_base = ks * BK;
        nvfp4_pf_mma_k32_bands<kBands, 32>(c0, c1, smem.As,
                                           smem.u.ml.Bs_lo[cur],
                                           smem.u.ml.Bs_hi[cur], b0_idx, b1_idx,
                                           lane, rr0, k_base);

        if (has_next_k) {
          nvfp4_dequant16_to_smem(q_reg, sc_reg,
                                  smem.u.ml.Bs_lo[nxt][b_tile][b_g][lane],
                                  smem.u.ml.Bs_hi[nxt][b_tile][b_g][lane]);
          __syncthreads();
          cur = nxt;
        }
      }
    };
    if (rows > 64) {
      run_res_kloop.template operator()<3>();
    } else if (rows > 32) {
      run_res_kloop.template operator()<2>();
    } else {
      run_res_kloop.template operator()<1>();
    }

    // Pipeline sl -> sl + 1: prefetch next slice's ks=0 weights before
    // epilogue flush so HBM2 latency overlaps y_slots streaming stores.
    if (has_next_sl) {
      load_b_sl(sl + 1, 0, q_reg, sc_reg);
    }

    __syncthreads();
    const int base_col = n_blk * 128;
    const int y_base_col = local_n_blk * 128;
    nvfp4_pf_w2_flush_all(smem.u.s_out, c0, c1, v0_col, v1_col, wm, row_a,
                          col_a, nb0, nb1, ep_sc, rows, tid, m_start, base_col,
                          y_base_col, N, y_stride, y_slots);
    if (has_next_sl) {
      __syncthreads();
    }
  }
}

// ============================================================================
// 4. Rolling-Load TopK Reduction (4-Deep Pipeline for K=8 & K=10 + Generic)
// ============================================================================

__global__ __launch_bounds__(256, 4) void nvfp4_pf_reduce_topk_kernel(
    const half* __restrict__ y_slots, const int32_t* __restrict__ inv_perm,
    const float* __restrict__ topk_weights, half* __restrict__ output,
    const half* __restrict__ shared_out,
    const half* __restrict__ shared_gate_logits, int M, int N, int topk,
    int col_offset, int strip_cols, int y_stride) {
  __shared__ int s_pos[32];
  __shared__ float s_wt[32];
  __shared__ float s_sg;
  const int tid = static_cast<int>(threadIdx.x);
  const int col_step = static_cast<int>(blockDim.x) * 8;

  auto fma_u4 = [](float acc[8], const uint4& v, float wt) {
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
    acc[0] = __fmaf_rn(wt, f0.x, acc[0]);
    acc[1] = __fmaf_rn(wt, f0.y, acc[1]);
    acc[2] = __fmaf_rn(wt, f1.x, acc[2]);
    acc[3] = __fmaf_rn(wt, f1.y, acc[3]);
    acc[4] = __fmaf_rn(wt, f2.x, acc[4]);
    acc[5] = __fmaf_rn(wt, f2.y, acc[5]);
    acc[6] = __fmaf_rn(wt, f3.x, acc[6]);
    acc[7] = __fmaf_rn(wt, f3.y, acc[7]);
  };
  auto load_y = [&](int pos, int c8) -> uint4 {
    return (pos >= 0) ? nvfp4_pf_ldg_cs_u4(
                            y_slots + static_cast<size_t>(pos) * y_stride + c8)
                      : make_uint4(0u, 0u, 0u, 0u);
  };

  for (int m = static_cast<int>(blockIdx.x); m < M; m += gridDim.x) {
    if (tid < topk && tid < 32) {
      const int idx = m * topk + tid;
      s_pos[tid] = __ldg(inv_perm + idx);
      s_wt[tid] = __ldg(topk_weights + idx);
    }
    if (tid == 0) {
      s_sg = (shared_out != nullptr) ? nvfp4_shared_gate(shared_gate_logits, m)
                                     : 0.0f;
    }
    __syncthreads();
    const float sg = s_sg;
    for (int c8 = tid * 8; c8 < strip_cols; c8 += col_step) {
      const int g_col = col_offset + c8;
      float acc[8] = {};
      if (topk == 8 || topk == 10) {
        const int p0 = s_pos[0], p1 = s_pos[1], p2 = s_pos[2], p3 = s_pos[3];
        const uint4 y0 = load_y(p0, c8);
        const uint4 y1 = load_y(p1, c8);
        const uint4 y2 = load_y(p2, c8);
        const uint4 y3 = load_y(p3, c8);
        if (p0 >= 0) fma_u4(acc, y0, s_wt[0]);
        const int p4 = s_pos[4];
        const uint4 y4 = load_y(p4, c8);
        if (p1 >= 0) fma_u4(acc, y1, s_wt[1]);
        const int p5 = s_pos[5];
        const uint4 y5 = load_y(p5, c8);
        if (p2 >= 0) fma_u4(acc, y2, s_wt[2]);
        const int p6 = s_pos[6];
        const uint4 y6 = load_y(p6, c8);
        if (p3 >= 0) fma_u4(acc, y3, s_wt[3]);
        const int p7 = s_pos[7];
        const uint4 y7 = load_y(p7, c8);
        if (p4 >= 0) fma_u4(acc, y4, s_wt[4]);
        if (topk == 10) {
          const int p8 = s_pos[8];
          const uint4 y8 = load_y(p8, c8);
          if (p5 >= 0) fma_u4(acc, y5, s_wt[5]);
          const int p9 = s_pos[9];
          const uint4 y9 = load_y(p9, c8);
          if (p6 >= 0) fma_u4(acc, y6, s_wt[6]);
          const uint4 sv =
              (shared_out != nullptr)
                  ? nvfp4_pf_ldg_cs_u4(shared_out + static_cast<size_t>(m) * N +
                                       g_col)
                  : make_uint4(0u, 0u, 0u, 0u);
          if (p7 >= 0) fma_u4(acc, y7, s_wt[7]);
          if (p8 >= 0) fma_u4(acc, y8, s_wt[8]);
          if (p9 >= 0) fma_u4(acc, y9, s_wt[9]);
          if (shared_out != nullptr) fma_u4(acc, sv, sg);
        } else {
          const uint4 sv =
              (shared_out != nullptr)
                  ? nvfp4_pf_ldg_cs_u4(shared_out + static_cast<size_t>(m) * N +
                                       g_col)
                  : make_uint4(0u, 0u, 0u, 0u);
          if (p5 >= 0) fma_u4(acc, y5, s_wt[5]);
          if (p6 >= 0) fma_u4(acc, y6, s_wt[6]);
          if (p7 >= 0) fma_u4(acc, y7, s_wt[7]);
          if (shared_out != nullptr) fma_u4(acc, sv, sg);
        }
      } else {
        for (int k = 0; k < topk; ++k) {
          const int pos = s_pos[k];
          if (pos >= 0) fma_u4(acc, load_y(pos, c8), s_wt[k]);
        }
        if (shared_out != nullptr) {
          fma_u4(acc,
                 nvfp4_pf_ldg_cs_u4(shared_out + static_cast<size_t>(m) * N +
                                    g_col),
                 sg);
        }
      }
      uint4 out4;
      auto* oh = reinterpret_cast<half2*>(&out4);
      oh[0] = __floats2half2_rn(acc[0], acc[1]);
      oh[1] = __floats2half2_rn(acc[2], acc[3]);
      oh[2] = __floats2half2_rn(acc[4], acc[5]);
      oh[3] = __floats2half2_rn(acc[6], acc[7]);
      nvfp4_pf_stg_cs_u4(output + static_cast<size_t>(m) * N + g_col, out4);
    }
    if (m + static_cast<int>(gridDim.x) < M) __syncthreads();
  }
}

template <typename Fn>
static void set_max_smem_carveout(Fn* fn) {
  cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                       cudaSharedmemCarveoutMaxShared);
}

static void configure_nvfp4_prefill_smem_once(int dev_idx) {
  static std::mutex mu;
  static std::array<std::atomic<bool>, 16> configured{};
  if (dev_idx >= 0 && dev_idx < 16 &&
      !configured[dev_idx].load(std::memory_order_acquire)) {
    std::lock_guard<std::mutex> lock(mu);
    if (!configured[dev_idx].load(std::memory_order_relaxed)) {
      set_max_smem_carveout(nvfp4_pf_w13_smem_kernel<true, false>);
      set_max_smem_carveout(nvfp4_pf_w13_smem_kernel<false, false>);
      set_max_smem_carveout(nvfp4_pf_w13_smem_kernel<true, true>);
      set_max_smem_carveout(nvfp4_pf_w13_smem_kernel<false, true>);
      set_max_smem_carveout(nvfp4_pf_w2_smem_kernel<true>);
      set_max_smem_carveout(nvfp4_pf_w2_smem_kernel<false>);
      set_max_smem_carveout(nvfp4_pf_w2_resident_as_kernel<true, 160>);
      set_max_smem_carveout(nvfp4_pf_w2_resident_as_kernel<false, 160>);
      configure_w13_all_n_smem();
      configured[dev_idx].store(true, std::memory_order_release);
    }
  }
}

template <bool Vec4, bool IsGeglu>
static void launch_w13_k(int32_t max_tiles, dim3 gw13, cudaStream_t cs,
                         const OnecatMoeNvfp4GroupedDesc* d, half* inter_sorted,
                         const int32_t* sorted_tok, const int32_t* tile_exp,
                         const int32_t* tile_start, const int32_t* tile_count,
                         const int32_t* num_tiles_p, float gate_softcap,
                         float up_softcap) {
  if (gate_softcap <= 0.0f && up_softcap <= 0.0f &&
      try_launch_w13_all_n<Vec4, IsGeglu>(max_tiles, cs, d, inter_sorted,
                                          sorted_tok, tile_exp, tile_start,
                                          tile_count, num_tiles_p)) {
    return;
  }
  nvfp4_pf_w13_smem_kernel<Vec4, IsGeglu><<<gw13, 256, 0, cs>>>(
      static_cast<const uint8_t*>(d->w13_codes),
      static_cast<const uint8_t*>(d->w13_scales), d->w13_gscales,
      d->w13_global_scale_host, static_cast<const half*>(d->hidden_states),
      inter_sorted, sorted_tok, tile_exp, tile_start, tile_count, num_tiles_p,
      d->intermediate_size, d->hidden_size, d->swiglu_limit, gate_softcap,
      up_softcap);
}

template <bool Vec4>
static OnecatStatus launch_w2_slice(
    const OnecatMoeNvfp4GroupedDesc* d, int32_t max_tiles, int32_t s0,
    int32_t cur_slices, int32_t strip_cols, const half* inter_sorted,
    half* y_slots, const int32_t* tile_exp, const int32_t* tile_start,
    const int32_t* tile_count, const int32_t* num_tiles_p, cudaStream_t cs) {
  const auto* w2_c = static_cast<const uint8_t*>(d->w2_codes);
  const auto* w2_s = static_cast<const uint8_t*>(d->w2_scales);
  const int32_t H = d->hidden_size;
  const int32_t I = d->intermediate_size;
  if (I > 0 && I <= 160 && (I % 32) == 0 && cur_slices >= 4) {
    const dim3 gw2(static_cast<unsigned>(max_tiles) *
                   static_cast<unsigned>(ceil_div(cur_slices, 4)));
    nvfp4_pf_w2_resident_as_kernel<Vec4, 160><<<gw2, 256, 0, cs>>>(
        w2_c, w2_s, d->w2_gscales, d->w2_global_scale_host, d->per_expert_scale,
        inter_sorted, y_slots, tile_exp, tile_start, tile_count, num_tiles_p, H,
        I, s0, cur_slices, strip_cols);
    return check_kernel_launch("nvfp4_pf_w2_resident_as_kernel");
  }
  const dim3 gw2(static_cast<unsigned>(max_tiles) *
                 static_cast<unsigned>(cur_slices));
  nvfp4_pf_w2_smem_kernel<Vec4><<<gw2, 256, 0, cs>>>(
      w2_c, w2_s, d->w2_gscales, d->w2_global_scale_host, d->per_expert_scale,
      inter_sorted, y_slots, tile_exp, tile_start, tile_count, num_tiles_p, H,
      I, s0, cur_slices, strip_cols);
  return check_kernel_launch("nvfp4_pf_w2_smem_kernel");
}

}  // namespace

namespace onecat {
namespace sm70 {
namespace nvfp4_moe_detail {

OnecatStatus launch_moe_nvfp4_prefill(const OnecatMoeNvfp4GroupedDesc* d,
                                      int dev_id, cudaStream_t cs,
                                      float gate_softcap, float up_softcap) {
  configure_nvfp4_prefill_smem_once(dev_id);

  const int32_t M = d->num_tokens;
  const int32_t E = d->num_experts;
  const int32_t tk = d->top_k;
  const int32_t H = d->hidden_size;
  const int32_t I = d->intermediate_size;
  const int32_t S = M * tk;
  const int32_t max_tiles = ceil_div(S, kNvfp4PfTileM) + E;
  const int32_t n_slices = ceil_div(H, 128);

  const size_t cnt_b = align256(static_cast<size_t>(E) * sizeof(int32_t));
  const size_t offs_b = align256(static_cast<size_t>(E + 1) * sizeof(int32_t));
  const size_t perm_b = align256(static_cast<size_t>(S) * sizeof(int32_t));
  const size_t tile_b =
      align256(static_cast<size_t>(max_tiles) * sizeof(int32_t));
  const size_t nt_b = align256(sizeof(int32_t));
  const size_t inter_b = align256(static_cast<size_t>(S) * I * sizeof(half));
  const size_t fixed_b =
      cnt_b + offs_b + cnt_b + 2u * perm_b + 3u * tile_b + nt_b + inter_b;
  const size_t min_slice_cols = static_cast<size_t>(std::min<int32_t>(H, 128));
  const size_t one_slice_b =
      static_cast<size_t>(S) * min_slice_cols * sizeof(half);
  if (d->workspace_bytes < fixed_b + one_slice_b) {
    onecat::detail::set_last_error("nvfp4_grouped(PF): workspace too small");
    return ONECAT_ERR_OOM;
  }

  const size_t avail_y = d->workspace_bytes - fixed_b;
  const size_t slice_128_b = static_cast<size_t>(S) * 128u * sizeof(half);
  const int32_t strip_slices =
      (n_slices == 1)
          ? 1
          : std::max<int32_t>(
                1, std::min<int32_t>(
                       n_slices, static_cast<int32_t>(avail_y / slice_128_b)));

  auto* ws = static_cast<uint8_t*>(d->workspace);
  size_t off = 0;
  auto* counts = reinterpret_cast<int32_t*>(ws + off);
  off += cnt_b;
  auto* offsets = reinterpret_cast<int32_t*>(ws + off);
  off += offs_b;
  auto* cursors = reinterpret_cast<int32_t*>(ws + off);
  off += cnt_b;
  auto* sorted_tok = reinterpret_cast<int32_t*>(ws + off);
  off += perm_b;
  auto* inv_perm = reinterpret_cast<int32_t*>(ws + off);
  off += perm_b;
  auto* tile_exp = reinterpret_cast<int32_t*>(ws + off);
  off += tile_b;
  auto* tile_start = reinterpret_cast<int32_t*>(ws + off);
  off += tile_b;
  auto* tile_count = reinterpret_cast<int32_t*>(ws + off);
  off += tile_b;
  auto* num_tiles_p = reinterpret_cast<int32_t*>(ws + off);
  off += nt_b;
  auto* inter_sorted = reinterpret_cast<half*>(ws + off);
  off += inter_b;
  auto* y_slots = reinterpret_cast<half*>(ws + off);

  OnecatStatus st = onecat::detail::check_cuda(
      cudaMemsetAsync(counts, 0, static_cast<size_t>(E) * sizeof(int32_t), cs),
      "nvfp4_pf memset counts");
  if (st != ONECAT_OK) return st;

  const int hblk = std::min(ceil_div(S, 256), 256);
  const size_t hist_smem =
      (E <= 1024) ? static_cast<size_t>(E) * sizeof(int32_t) : 0u;
  nvfp4_pf_hist_kernel<<<hblk, 256, hist_smem, cs>>>(d->expert_ids, counts, S,
                                                     E);
  nvfp4_pf_scan_schedule_kernel<<<1, 256, 0, cs>>>(
      counts, offsets, cursors, tile_exp, tile_start, tile_count, num_tiles_p,
      E);
  nvfp4_pf_scatter_kernel<<<hblk, 256, 0, cs>>>(
      d->expert_ids, cursors, sorted_tok, inv_perm, S, E, tk);

  const int32_t w13_ny = ((I >> 5) + 1) >> 1;
  const dim3 gw13(static_cast<unsigned>(max_tiles) *
                  static_cast<unsigned>(w13_ny));
  const bool is_geglu = (d->activation == ONECAT_MOE_ACT_GEGLU);
  if (d->vec4_interleaved) {
    if (is_geglu) {
      launch_w13_k<true, true>(max_tiles, gw13, cs, d, inter_sorted, sorted_tok, tile_exp, tile_start, tile_count, num_tiles_p, gate_softcap, up_softcap);
    } else {
      launch_w13_k<true, false>(max_tiles, gw13, cs, d, inter_sorted, sorted_tok, tile_exp, tile_start, tile_count, num_tiles_p, gate_softcap, up_softcap);
    }
  } else {
    if (is_geglu) {
      launch_w13_k<false, true>(max_tiles, gw13, cs, d, inter_sorted, sorted_tok, tile_exp, tile_start, tile_count, num_tiles_p, gate_softcap, up_softcap);
    } else {
      launch_w13_k<false, false>(max_tiles, gw13, cs, d, inter_sorted, sorted_tok, tile_exp, tile_start, tile_count, num_tiles_p, gate_softcap, up_softcap);
    }
  }
  st = check_kernel_launch("nvfp4_pf_w13_smem_kernel");
  if (st != ONECAT_OK) return st;

  const int rctas = std::min(M, 32768);
  for (int32_t s0 = 0; s0 < n_slices; s0 += strip_slices) {
    const int32_t cur_slices = std::min(strip_slices, n_slices - s0);
    const int32_t col_offset = s0 * 128;
    const int32_t strip_cols = std::min(cur_slices * 128, H - col_offset);
    st = d->vec4_interleaved
             ? launch_w2_slice<true>(d, max_tiles, s0, cur_slices, strip_cols,
                                     inter_sorted, y_slots, tile_exp,
                                     tile_start, tile_count, num_tiles_p, cs)
             : launch_w2_slice<false>(d, max_tiles, s0, cur_slices, strip_cols,
                                      inter_sorted, y_slots, tile_exp,
                                      tile_start, tile_count, num_tiles_p, cs);
    if (st != ONECAT_OK) return st;

    const int rth = std::min(256, std::max(32, strip_cols / 8));
    nvfp4_pf_reduce_topk_kernel<<<rctas, rth, 0, cs>>>(
        y_slots, inv_perm, d->expert_weights, static_cast<half*>(d->output),
        static_cast<const half*>(d->shared_out),
        static_cast<const half*>(d->shared_gate_logits), M, H, tk, col_offset,
        strip_cols, strip_cols);
    st = check_kernel_launch("nvfp4_pf_reduce_topk_kernel");
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

}  // namespace nvfp4_moe_detail
}  // namespace sm70
}  // namespace onecat
