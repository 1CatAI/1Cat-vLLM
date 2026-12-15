// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Sequence-Parallel NVLink P2P HyperConnection Prefill Kernels (SM70).
// Ported directly from v1.6.1 flashnext_prefill_sm70.cu Part 7:
//   - onecat_hc_prefill_peer_create / destroy / rs_slot_ptr
//   - onecat_hc_prefill_peer_reduce_combine_norm: 3-link NVLink P2P ReduceScatter
//     fused with HC residual combine, Gemma RMSNorm, and optional next-inject dot.
//   - onecat_hc_prefill_peer_up_mix_allgather: All-4-stream HMMA884 HC up+gate+mix
//     with fused 3-peer NVLink direct-push + 1-CTA signal/wait (zero-copy AG slot)
//     or local-write + 1-CTA signal + 3-peer parallel NVLink RX gather (out_hidden).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "comm/comm_internal.hpp"
#include "hc_common.cuh"
#include "onecat/comm.h"

#include <unistd.h>

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>

struct OnecatHcPeerPoolImpl {
  int32_t device_id;
  int32_t rank;
  int32_t max_rows;
  int32_t hidden_size;
  int64_t bank_elems;
  void* local_alloc;
  uintptr_t rs_ptrs[4];
  uintptr_t ag_ptrs[4];
  uintptr_t rs_sync_ptrs[4];
  uintptr_t ag_sync_ptrs[4];
  uint32_t* rs_ep_ptr;
  uint32_t* ag_ep_ptr;
  uint64_t rs_epoch;
  uint64_t ag_epoch;
};

namespace {

using onecat::sm70::hc_detail::pack_f32x8_to_u4;
using onecat::sm70::hc_detail::unpack_u4_to_f32x8;
using onecat::sm70::hc_detail::warp_reduce_sum;

struct HcPeerPtrs4 {
  uintptr_t p0;
  uintptr_t p1;
  uintptr_t p2;
  uintptr_t p3;
};

__device__ __forceinline__ uintptr_t hc_peer_sel(const HcPeerPtrs4& s,
                                                 int idx) {
  return (idx == 0) ? s.p0 : ((idx == 1) ? s.p1 : ((idx == 2) ? s.p2 : s.p3));
}

__device__ __forceinline__ void hc_p2p_st_u32(unsigned* addr, unsigned val) {
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(addr), "r"(val)
               : "memory");
}

__device__ __forceinline__ unsigned hc_p2p_ld_u32(const unsigned* addr) {
  unsigned v;
  asm volatile("ld.volatile.global.u32 %0, [%1];"
               : "=r"(v)
               : "l"(addr)
               : "memory");
  return v;
}

__device__ __forceinline__ uint4 hc_p2p_ld_cv_u4(const uint4* addr) {
  uint4 v;
  asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(addr));
  return v;
}

__device__ __forceinline__ void hc_p2p_st_cg_u4(uint4* addr, uint4 v) {
  asm volatile("st.global.cg.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ void hc_peer_signal_last_cta(
    HcPeerPtrs4 sync_ptrs, unsigned* __restrict__ local_ep_ptr, int my_rank) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    unsigned* done_cnt =
        reinterpret_cast<unsigned*>(hc_peer_sel(sync_ptrs, my_rank)) + 4;
    const unsigned total_ctas = gridDim.x * gridDim.y * gridDim.z;
    if (atomicAdd(done_cnt, 1u) + 1u == total_ctas) {
      *done_cnt = 0u;
      const unsigned ep = *local_ep_ptr + 1u;
      *local_ep_ptr = ep;
      __threadfence_system();
      hc_p2p_st_u32(reinterpret_cast<unsigned*>(sync_ptrs.p0) + my_rank, ep);
      hc_p2p_st_u32(reinterpret_cast<unsigned*>(sync_ptrs.p1) + my_rank, ep);
      hc_p2p_st_u32(reinterpret_cast<unsigned*>(sync_ptrs.p2) + my_rank, ep);
      hc_p2p_st_u32(reinterpret_cast<unsigned*>(sync_ptrs.p3) + my_rank, ep);
    }
  }
}

__device__ __forceinline__ void hc_peer_wait_all(uintptr_t my_sync_ptr,
                                                 unsigned ep) {
  if (threadIdx.x < 4) {
    const unsigned* my_flag =
        reinterpret_cast<const unsigned*>(my_sync_ptr) + threadIdx.x;
    const long long t0 = clock64();
    while (hc_p2p_ld_u32(my_flag) < ep) {
      const long long w0 = clock64();
      while (clock64() - w0 < 64) {
      }
      if (w0 - t0 > 8000000000LL) __trap();
    }
  }
  __syncthreads();
}

__global__ __launch_bounds__(32) void hc_peer_signal_only_kernel(
    HcPeerPtrs4 sync_ptrs, unsigned* __restrict__ local_ep_ptr, int my_rank) {
  const int tx = static_cast<int>(threadIdx.x);
  if (tx >= 4) return;
  const unsigned ep = *local_ep_ptr + 1u;
  __syncwarp(0xFu);
  __threadfence_system();
  if (tx == 0) {
    *local_ep_ptr = ep;
  }
  unsigned* peer_flag =
      reinterpret_cast<unsigned*>(hc_peer_sel(sync_ptrs, tx)) + my_rank;
  hc_p2p_st_u32(peer_flag, ep);
}

__global__ __launch_bounds__(32) void hc_peer_signal_and_wait_kernel(
    HcPeerPtrs4 sync_ptrs, unsigned* __restrict__ local_ep_ptr, int my_rank) {
  const int tx = static_cast<int>(threadIdx.x);
  unsigned ep = 0u;
  if (tx < 4) {
    ep = *local_ep_ptr + 1u;
    __syncwarp(0xFu);
    __threadfence_system();
    if (tx == 0) {
      *local_ep_ptr = ep;
    }
    unsigned* peer_flag =
        reinterpret_cast<unsigned*>(hc_peer_sel(sync_ptrs, tx)) + my_rank;
    hc_p2p_st_u32(peer_flag, ep);
  }
  hc_peer_wait_all(hc_peer_sel(sync_ptrs, my_rank), ep);
}

template <int HD, bool SUM2>
__global__ __launch_bounds__(256) void hc_peer_stage_partials_kernel(
    __half* __restrict__ dst_base, HcPeerPtrs4 sync_ptrs,
    unsigned* __restrict__ ep_ptr, int my_rank, int64_t bank_elems,
    const __half* __restrict__ first, const __half* __restrict__ second,
    int valid_rows, int padded_rows) {
  constexpr int kVecsPerRow = HD / 8;
  const int slot = static_cast<int>(*ep_ptr & 1u);
  __half* dst = dst_base + static_cast<int64_t>(slot) * bank_elems;
  const int64_t total_vec = static_cast<int64_t>(padded_rows) * kVecsPerRow;
  const int64_t valid_vec = static_cast<int64_t>(valid_rows) * kVecsPerRow;
  for (int64_t v = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
       v < total_vec; v += static_cast<int64_t>(gridDim.x) * 256) {
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (v < valid_vec) {
      if constexpr (!SUM2) {
        val = __ldg(reinterpret_cast<const uint4*>(first + v * 8));
      } else {
        const uint4 a = __ldg(reinterpret_cast<const uint4*>(first + v * 8));
        const uint4 b = __ldg(reinterpret_cast<const uint4*>(second + v * 8));
        float a0, a1, a2, a3, a4, a5, a6, a7;
        float b0, b1, b2, b3, b4, b5, b6, b7;
        unpack_u4_to_f32x8(a, a0, a1, a2, a3, a4, a5, a6, a7);
        unpack_u4_to_f32x8(b, b0, b1, b2, b3, b4, b5, b6, b7);
        val = pack_f32x8_to_u4((a0 + b0) * 0.125f, (a1 + b1) * 0.125f,
                               (a2 + b2) * 0.125f, (a3 + b3) * 0.125f,
                               (a4 + b4) * 0.125f, (a5 + b5) * 0.125f,
                               (a6 + b6) * 0.125f, (a7 + b7) * 0.125f);
      }
    }
    *reinterpret_cast<uint4*>(dst + v * 8) = val;
  }
  hc_peer_signal_last_cta(sync_ptrs, ep_ptr, my_rank);
}

template <int HD, bool SCALED8, bool NORMALIZE, bool HAS_NEXT_INJ>
__global__ __launch_bounds__(HD / 8, (HD == 2048) ? 3 : 2) void
hc_peer_reduce_combine_norm_kernel(
    const __half* __restrict__ ptr0, const __half* __restrict__ ptr1,
    const __half* __restrict__ ptr2, const __half* __restrict__ ptr3,
    uintptr_t my_sync_ptr, const unsigned* __restrict__ ep_ptr,
    int64_t bank_elems, const __half* __restrict__ hidden,
    const __half* __restrict__ inj, const __half* __restrict__ weight,
    const __half* __restrict__ next_w_inj, __half* __restrict__ updated,
    __half* __restrict__ normalized, __half* __restrict__ out_next_inj,
    int my_rank, int stride_rows, int local_rows, bool w_shared, float eps) {
  constexpr int kThreads = HD / 8;
  constexpr int kWarps = kThreads / 32;
  constexpr float kInvHd = 1.0f / static_cast<float>(HD);
  // Keep SMEM <= 17 KiB (drop 16 KiB s_w -> L1-cached __ldg) so 3 CTAs/SM
  // (240 CTAs = 1 full wave on V100!) fit with zero occupancy cliff, and
  // double-buffer s_warp_sq / s_inj to cut per-row barriers from 4 -> 2 (or 1).
  __shared__ uint4 s_upd[4][kThreads];
  __shared__ float s_warp_sq[2][4][kWarps];
  __shared__ float s_inj[2][4][kWarps];

  const int tx = static_cast<int>(threadIdx.x);
  const int c8 = tx * 8;
  const int lane = tx & 31;
  const int warp = tx >> 5;

  const unsigned ep = *ep_ptr;
  hc_peer_wait_all(my_sync_ptr, ep);

  const int slot = static_cast<int>((ep - 1u) & 1u);
  int row = static_cast<int>(blockIdx.x);
  if (row >= local_rows) return;

  uint4 u0, u1, u2, u3;
  {
    const int global_row = my_rank * stride_rows + row;
    const int64_t off = static_cast<int64_t>(slot) * bank_elems +
                        static_cast<int64_t>(global_row) * HD + c8;
    u0 = __ldg(reinterpret_cast<const uint4*>(ptr0 + off));
    u1 = hc_p2p_ld_cv_u4(reinterpret_cast<const uint4*>(ptr1 + off));
    u2 = hc_p2p_ld_cv_u4(reinterpret_cast<const uint4*>(ptr2 + off));
    u3 = hc_p2p_ld_cv_u4(reinterpret_cast<const uint4*>(ptr3 + off));
  }

  int iter = 0;
  for (; row < local_rows; row += static_cast<int>(gridDim.x), ++iter) {
    const int sb = iter & 1;
    const uint2 inj_u2 = __ldg(reinterpret_cast<const uint2*>(inj + row * 4));
    const __half2 ih01 = *reinterpret_cast<const __half2*>(&inj_u2.x);
    const __half2 ih23 = *reinterpret_cast<const __half2*>(&inj_u2.y);
    const float f_inj0 =
        2.0f * __fdividef(1.0f, 1.0f + __expf(-__low2float(ih01) * 0.25f));
    const float f_inj1 =
        2.0f * __fdividef(1.0f, 1.0f + __expf(-__high2float(ih01) * 0.25f));
    const float f_inj2 =
        2.0f * __fdividef(1.0f, 1.0f + __expf(-__low2float(ih23) * 0.25f));
    const float f_inj3 =
        2.0f * __fdividef(1.0f, 1.0f + __expf(-__high2float(ih23) * 0.25f));

    // Canonical rank-independent 4-way FP32 tree `(r0 + r1) + (r2 + r3)` across
    // ring-rotated P2P loads (`p_i = (my_rank + i) & 3`) so token ownership
    // changes across prefill chunk sizes never introduce 1-ULP sum drift.
    const bool odd_rank = (my_rank & 1) != 0;
    auto reduce_h2 = [odd_rank](uint32_t x0, uint32_t x1, uint32_t x2,
                                uint32_t x3, float& out_lo, float& out_hi) {
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&x0));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&x1));
      const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&x2));
      const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&x3));
      float sl = odd_rank ? ((f3.x + f0.x) + (f1.x + f2.x))
                          : ((f0.x + f1.x) + (f2.x + f3.x));
      float sh = odd_rank ? ((f3.y + f0.y) + (f1.y + f2.y))
                          : ((f0.y + f1.y) + (f2.y + f3.y));
      if constexpr (SCALED8) {
        sl *= 8.0f;
        sh *= 8.0f;
      }
      out_lo = __half2float(__float2half_rn(fminf(fmaxf(sl, -65504.f), 65504.f)));
      out_hi = __half2float(__float2half_rn(fminf(fmaxf(sh, -65504.f), 65504.f)));
    };
    float blk0, blk1, blk2, blk3, blk4, blk5, blk6, blk7;
    reduce_h2(u0.x, u1.x, u2.x, u3.x, blk0, blk1);
    reduce_h2(u0.y, u1.y, u2.y, u3.y, blk2, blk3);
    reduce_h2(u0.z, u1.z, u2.z, u3.z, blk4, blk5);
    reduce_h2(u0.w, u1.w, u2.w, u3.w, blk6, blk7);

    float sq0 = 0.f, sq1 = 0.f, sq2 = 0.f, sq3 = 0.f;

    auto combine_branch = [&](int stream, float factor, float& out_sq) {
      const int64_t h_off = (static_cast<int64_t>(row) * 4 + stream) * HD + c8;
      const uint4 res_v = __ldg(reinterpret_cast<const uint4*>(hidden + h_off));
      float r0, r1, r2, r3, r4, r5, r6, r7;
      unpack_u4_to_f32x8(res_v, r0, r1, r2, r3, r4, r5, r6, r7);
      const uint4 out_u4 = pack_f32x8_to_u4(
          fminf(fmaxf(fmaf(factor, blk0, r0), -65504.f), 65504.f),
          fminf(fmaxf(fmaf(factor, blk1, r1), -65504.f), 65504.f),
          fminf(fmaxf(fmaf(factor, blk2, r2), -65504.f), 65504.f),
          fminf(fmaxf(fmaf(factor, blk3, r3), -65504.f), 65504.f),
          fminf(fmaxf(fmaf(factor, blk4, r4), -65504.f), 65504.f),
          fminf(fmaxf(fmaf(factor, blk5, r5), -65504.f), 65504.f),
          fminf(fmaxf(fmaf(factor, blk6, r6), -65504.f), 65504.f),
          fminf(fmaxf(fmaf(factor, blk7, r7), -65504.f), 65504.f));
      *reinterpret_cast<uint4*>(updated + h_off) = out_u4;
      if constexpr (NORMALIZE) {
        s_upd[stream][tx] = out_u4;
        float h0, h1, h2, h3, h4, h5, h6, h7;
        unpack_u4_to_f32x8(out_u4, h0, h1, h2, h3, h4, h5, h6, h7);
        float s = fmaf(h0, h0, fmaf(h1, h1, fmaf(h2, h2, h3 * h3)));
        out_sq = fmaf(h4, h4, fmaf(h5, h5, fmaf(h6, h6, fmaf(h7, h7, s))));
      }
    };
    combine_branch(0, f_inj0, sq0);
    combine_branch(1, f_inj1, sq1);
    combine_branch(2, f_inj2, sq2);
    combine_branch(3, f_inj3, sq3);

    // Issue next row's 3-link NVLink peer loads BEFORE __syncthreads() so
    // NVLink stays 100% saturated across row barriers and normalized stores!
    const int next_row = row + static_cast<int>(gridDim.x);
    if (next_row < local_rows) {
      const int next_glb = my_rank * stride_rows + next_row;
      const int64_t n_off = static_cast<int64_t>(slot) * bank_elems +
                            static_cast<int64_t>(next_glb) * HD + c8;
      u0 = __ldg(reinterpret_cast<const uint4*>(ptr0 + n_off));
      u1 = hc_p2p_ld_cv_u4(reinterpret_cast<const uint4*>(ptr1 + n_off));
      u2 = hc_p2p_ld_cv_u4(reinterpret_cast<const uint4*>(ptr2 + n_off));
      u3 = hc_p2p_ld_cv_u4(reinterpret_cast<const uint4*>(ptr3 + n_off));
    }

    if constexpr (NORMALIZE) {
      sq0 = warp_reduce_sum(sq0);
      sq1 = warp_reduce_sum(sq1);
      sq2 = warp_reduce_sum(sq2);
      sq3 = warp_reduce_sum(sq3);
      if (lane == 0) {
        s_warp_sq[sb][0][warp] = sq0;
        s_warp_sq[sb][1][warp] = sq1;
        s_warp_sq[sb][2][warp] = sq2;
        s_warp_sq[sb][3][warp] = sq3;
      }
      __syncthreads();

      float inj0 = 0.f, inj1 = 0.f, inj2 = 0.f, inj3 = 0.f;
      const uint4 w_shared_v =
          w_shared ? __ldg(reinterpret_cast<const uint4*>(weight + c8))
                   : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
      for (int stream = 0; stream < 4; ++stream) {
        float tot_sq = 0.f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) tot_sq += s_warp_sq[sb][stream][w];
        const float rrms = rsqrtf(tot_sq * kInvHd + eps);
        const uint4 upd_v = s_upd[stream][tx];
        const uint4 w_v =
            w_shared
                ? w_shared_v
                : __ldg(reinterpret_cast<const uint4*>(weight + stream * HD + c8));
        float h0, h1, h2, h3, h4, h5, h6, h7;
        float w0, w1, w2, w3, w4, w5, w6, w7;
        unpack_u4_to_f32x8(upd_v, h0, h1, h2, h3, h4, h5, h6, h7);
        unpack_u4_to_f32x8(w_v, w0, w1, w2, w3, w4, w5, w6, w7);
        const uint4 norm_u4 = pack_f32x8_to_u4(
            h0 * rrms * (1.0f + w0), h1 * rrms * (1.0f + w1),
            h2 * rrms * (1.0f + w2), h3 * rrms * (1.0f + w3),
            h4 * rrms * (1.0f + w4), h5 * rrms * (1.0f + w5),
            h6 * rrms * (1.0f + w6), h7 * rrms * (1.0f + w7));
        const int64_t h_off =
            (static_cast<int64_t>(row) * 4 + stream) * HD + c8;
        *reinterpret_cast<uint4*>(normalized + h_off) = norm_u4;
        if constexpr (HAS_NEXT_INJ) {
          const int64_t br_col = static_cast<int64_t>(stream) * HD;
          const uint4* w_inj_b =
              reinterpret_cast<const uint4*>(next_w_inj + br_col) + tx;
          constexpr int64_t kInjStepU4 = (4 * HD) / 8;
          float n0, n1, n2, n3, n4, n5, n6, n7;
          unpack_u4_to_f32x8(norm_u4, n0, n1, n2, n3, n4, n5, n6, n7);
          auto dot_iv = [&](const uint4& iv, float& acc) {
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&iv.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&iv.y));
            acc = fmaf(n0, f0.x, fmaf(n1, f0.y, fmaf(n2, f1.x, fmaf(n3, f1.y, acc))));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&iv.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&iv.w));
            acc = fmaf(n4, f2.x, fmaf(n5, f2.y, fmaf(n6, f3.x, fmaf(n7, f3.y, acc))));
          };
          const uint4 iv0 = __ldg(w_inj_b + 0 * kInjStepU4);
          const uint4 iv1 = __ldg(w_inj_b + 1 * kInjStepU4);
          dot_iv(iv0, inj0);
          dot_iv(iv1, inj1);
          const uint4 iv2 = __ldg(w_inj_b + 2 * kInjStepU4);
          const uint4 iv3 = __ldg(w_inj_b + 3 * kInjStepU4);
          dot_iv(iv2, inj2);
          dot_iv(iv3, inj3);
        }
      }

      if constexpr (HAS_NEXT_INJ) {
        inj0 = warp_reduce_sum(inj0);
        inj1 = warp_reduce_sum(inj1);
        inj2 = warp_reduce_sum(inj2);
        inj3 = warp_reduce_sum(inj3);
        if (lane == 0) {
          s_inj[sb][0][warp] = inj0;
          s_inj[sb][1][warp] = inj1;
          s_inj[sb][2][warp] = inj2;
          s_inj[sb][3][warp] = inj3;
        }
        __syncthreads();
        if (tx < 4) {
          float tot = 0.f;
#pragma unroll
          for (int w = 0; w < kWarps; ++w) tot += s_inj[sb][tx][w];
          out_next_inj[static_cast<int64_t>(row) * 4 + tx] =
              __float2half_rn(tot);
        }
      }
    }
  }
}

__device__ __forceinline__ int hc_peer_swz8(int row, int c8) {
  return c8 ^ (row & 7);
}

__device__ __forceinline__ uint4 hc_peer_ldg_cs_u4(const void* ptr) {
  uint4 v;
  asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
  return v;
}

__device__ __forceinline__ float hc_peer_fast_sigm(float x) {
  float e, r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(x * -1.4426950408889634f));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + e));
  return r;
}

// BK=64 HMMA884 (48.0 KiB swz8 SMEM -> 2 CTAs/SM), peeled final stage overlaps
// 4-stream x HBM2 reads behind the last 32 HMMAs.
//   - DIRECT_PUSH=true  (out_hidden == nullptr fast path): writes local slice
//     to ag_ptrs[my_rank] AND pushes 16B vectors via st.global.cg.v4 over
//     NVLink directly to all 3 peers' ag_ptrs in CTA-rotated order; host
//     launches 1-CTA hc_peer_signal_and_wait_kernel afterwards on the same
//     stream (grid-exit drain + single __threadfence_system(), no 1280-CTA
//     fence storm).
//   - DIRECT_PUSH=false (out_hidden != nullptr path): writes local slice only;
//     host launches 1-CTA signal + hc_peer_gather_to_out_kernel afterwards.
// Supports (kHd=2048, kLora=256 -> 64 col tiles, 4 K-stages) and
// (kHd=2560, kLora=320 -> 80 col tiles, 5 K-stages).
template <int kHd, int kLora, bool OFFSET_BY_RANK, bool DIRECT_PUSH = false>
__global__ __launch_bounds__(256, 2) void hc_peer_up_all4_gate_mix_kernel(
    HcPeerPtrs4 ag_ptrs, const unsigned* __restrict__ ep_ptr,
    int64_t bank_elems, const __half* __restrict__ x,
    const __half* __restrict__ lora, const __half* __restrict__ full_up,
    int my_rank, int stride_rows, int local_rows) {
  static_assert(kHd % 32 == 0, "kHd must be a multiple of 32");
  static_assert(kLora % 64 == 0, "kLora must be a multiple of 64");
  static_assert(!DIRECT_PUSH || OFFSET_BY_RANK,
                "DIRECT_PUSH requires OFFSET_BY_RANK");
  const int c_blk = static_cast<int>(blockIdx.x);  // 0..(kHd/32-1) -> 32 cols each
  const int m_start = static_cast<int>(blockIdx.y) * 64;
  const int m_count = max(0, min(64, local_rows - m_start));
  if (m_count <= 0) return;

  constexpr int kStepK = 64;
  constexpr int kNumStages = kLora / kStepK;

  union SharedPeerUpAll4 {
    struct {
      uint4 s_A[2][64][8];   // 16,384 B (swz8 0-conflict LDS.128)
      uint4 s_B[2][128][8];  // 32,768 B (swz8 0-conflict LDS.128)
    } mainloop;              // 49,152 B == 48.0 KiB -> 2 CTAs/SM @ 96 KiB
    alignas(16) __half s_gate[64][4][40];
  };
  __shared__ __align__(16) SharedPeerUpAll4 smem;

  const int tx = static_cast<int>(threadIdx.x);
  const int lane = tx & 31;
  const int warp = tx >> 5;
  const int warp_m = warp >> 2;
  const int warp_s = warp & 3;

  const int r0_ld = tx >> 3;   // 0..31
  const int c8_ld = tx & 7;    // 0..7 (8 halves = 16 B)
  const int swz0 = hc_peer_swz8(r0_ld, c8_ld);
  const __half* a_p0 =
      (r0_ld < m_count)
          ? (lora + static_cast<size_t>(m_start + r0_ld) * kLora + c8_ld * 8)
          : nullptr;
  const __half* a_p1 =
      (r0_ld + 32 < m_count)
          ? (lora + static_cast<size_t>(m_start + r0_ld + 32) * kLora +
             c8_ld * 8)
          : nullptr;
  const __half* b_p0 =
      full_up + static_cast<size_t>(0 * kHd + c_blk * 32 + r0_ld) * kLora +
      c8_ld * 8;
  const __half* b_p1 =
      full_up + static_cast<size_t>(1 * kHd + c_blk * 32 + r0_ld) * kLora +
      c8_ld * 8;
  const __half* b_p2 =
      full_up + static_cast<size_t>(2 * kHd + c_blk * 32 + r0_ld) * kLora +
      c8_ld * 8;
  const __half* b_p3 =
      full_up + static_cast<size_t>(3 * kHd + c_blk * 32 + r0_ld) * kLora +
      c8_ld * 8;

  smem.mainloop.s_A[0][r0_ld][swz0] =
      a_p0 ? __ldg(reinterpret_cast<const uint4*>(a_p0))
           : make_uint4(0u, 0u, 0u, 0u);
  smem.mainloop.s_A[0][r0_ld + 32][swz0] =
      a_p1 ? __ldg(reinterpret_cast<const uint4*>(a_p1))
           : make_uint4(0u, 0u, 0u, 0u);
  smem.mainloop.s_B[0][r0_ld + 0][swz0] =
      __ldg(reinterpret_cast<const uint4*>(b_p0));
  smem.mainloop.s_B[0][r0_ld + 32][swz0] =
      __ldg(reinterpret_cast<const uint4*>(b_p1));
  smem.mainloop.s_B[0][r0_ld + 64][swz0] =
      __ldg(reinterpret_cast<const uint4*>(b_p2));
  smem.mainloop.s_B[0][r0_ld + 96][swz0] =
      __ldg(reinterpret_cast<const uint4*>(b_p3));
  __syncthreads();

  const int mma_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int b_col = warp_s * 32 + quad * 8 + mma_row;
  const int m_base = warp_m * 32;
  const int r0 = m_base + mma_row;

  float acc0[8] = {}, acc1[8] = {}, acc2[8] = {}, acc3[8] = {};

  auto mma_stage = [&](int cur) {
    if (m_base < m_count) {
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        const int s_b = hc_peer_swz8(b_col, sl);
        const int s_a = hc_peer_swz8(r0, sl);
        const uint4 b = smem.mainloop.s_B[cur][b_col][s_b];
        const uint4 a0 = smem.mainloop.s_A[cur][r0][s_a];
        const uint4 a1 = smem.mainloop.s_A[cur][r0 + 8][s_a];
        HC_MMA_8N8K4(acc0, a0.x, a0.y, b.x, b.y);
        HC_MMA_8N8K4(acc1, a1.x, a1.y, b.x, b.y);
        const uint4 a2 = smem.mainloop.s_A[cur][r0 + 16][s_a];
        const uint4 a3 = smem.mainloop.s_A[cur][r0 + 24][s_a];
        HC_MMA_8N8K4(acc0, a0.z, a0.w, b.z, b.w);
        HC_MMA_8N8K4(acc1, a1.z, a1.w, b.z, b.w);
        HC_MMA_8N8K4(acc2, a2.x, a2.y, b.x, b.y);
        HC_MMA_8N8K4(acc3, a3.x, a3.y, b.x, b.y);
        HC_MMA_8N8K4(acc2, a2.z, a2.w, b.z, b.w);
        HC_MMA_8N8K4(acc3, a3.z, a3.w, b.z, b.w);
      }
    }
  };

  for (int st = 0; st < kNumStages - 1; ++st) {
    const int cur = st & 1;
    const int nxt = cur ^ 1;
    const int k_next = (st + 1) * kStepK;
    const uint4 av0 =
        a_p0 ? __ldg(reinterpret_cast<const uint4*>(a_p0 + k_next))
             : make_uint4(0u, 0u, 0u, 0u);
    const uint4 av1 =
        a_p1 ? __ldg(reinterpret_cast<const uint4*>(a_p1 + k_next))
             : make_uint4(0u, 0u, 0u, 0u);
    const uint4 bv0 = __ldg(reinterpret_cast<const uint4*>(b_p0 + k_next));
    const uint4 bv1 = __ldg(reinterpret_cast<const uint4*>(b_p1 + k_next));
    const uint4 bv2 = __ldg(reinterpret_cast<const uint4*>(b_p2 + k_next));
    const uint4 bv3 = __ldg(reinterpret_cast<const uint4*>(b_p3 + k_next));
    mma_stage(cur);
    smem.mainloop.s_A[nxt][r0_ld][swz0] = av0;
    smem.mainloop.s_A[nxt][r0_ld + 32][swz0] = av1;
    smem.mainloop.s_B[nxt][r0_ld + 0][swz0] = bv0;
    smem.mainloop.s_B[nxt][r0_ld + 32][swz0] = bv1;
    smem.mainloop.s_B[nxt][r0_ld + 64][swz0] = bv2;
    smem.mainloop.s_B[nxt][r0_ld + 96][swz0] = bv3;
    __syncthreads();
  }

  // Peeled final stage (st == kNumStages - 1): overlap 4-stream x HBM2 loads
  // with the last 32 HMMAs using the now-dead av/bv register slots.
  const int orow = tx >> 2;
  const int ocol8 = (tx & 3) * 8;
  const int col_glb = c_blk * 32 + ocol8;
  uint4 xu0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 xu1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 xu2 = make_uint4(0u, 0u, 0u, 0u);
  uint4 xu3 = make_uint4(0u, 0u, 0u, 0u);
  if (orow < m_count) {
    const int64_t x_row_base =
        static_cast<int64_t>(m_start + orow) * (4 * kHd) + col_glb;
    xu0 = hc_peer_ldg_cs_u4(x + x_row_base);
    xu1 = hc_peer_ldg_cs_u4(x + x_row_base + kHd);
    xu2 = hc_peer_ldg_cs_u4(x + x_row_base + 2 * kHd);
    xu3 = hc_peer_ldg_cs_u4(x + x_row_base + 3 * kHd);
  }
  mma_stage((kNumStages - 1) & 1);
  __syncthreads();

  const int r_sub = ((lane & 16) ? 4 : 0) | (lane & 1);
  const int c_sub = quad * 8 + (((lane >> 1) & 1) << 1);
  auto stage_gate8 = [&](const float (&acc)[8], int row_base) {
    if (row_base >= m_count) return;
    const int rb0 = row_base + r_sub;
    const int rb2 = rb0 + 2;
    *reinterpret_cast<__half2*>(&smem.s_gate[rb0][warp_s][c_sub]) =
        __floats2half2_rn(acc[0], acc[1]);
    *reinterpret_cast<__half2*>(&smem.s_gate[rb2][warp_s][c_sub]) =
        __floats2half2_rn(acc[2], acc[3]);
    *reinterpret_cast<__half2*>(&smem.s_gate[rb0][warp_s][c_sub + 4]) =
        __floats2half2_rn(acc[4], acc[5]);
    *reinterpret_cast<__half2*>(&smem.s_gate[rb2][warp_s][c_sub + 4]) =
        __floats2half2_rn(acc[6], acc[7]);
  };
  stage_gate8(acc0, m_base + 0);
  stage_gate8(acc1, m_base + 8);
  stage_gate8(acc2, m_base + 16);
  stage_gate8(acc3, m_base + 24);
  __syncthreads();

  if (orow < m_count) {
    float m0 = 0.f, m1 = 0.f, m2 = 0.f, m3 = 0.f;
    float m4 = 0.f, m5 = 0.f, m6 = 0.f, m7 = 0.f;
    auto mix_stream = [&](int s, const uint4& xu) {
      const uint4 gu =
          *reinterpret_cast<const uint4*>(&smem.s_gate[orow][s][ocol8]);
      float x0, x1, x2, x3, x4, x5, x6, x7;
      float g0, g1, g2, g3, g4, g5, g6, g7;
      unpack_u4_to_f32x8(xu, x0, x1, x2, x3, x4, x5, x6, x7);
      unpack_u4_to_f32x8(gu, g0, g1, g2, g3, g4, g5, g6, g7);
      m0 = fmaf(hc_peer_fast_sigm(g0), x0, m0);
      m1 = fmaf(hc_peer_fast_sigm(g1), x1, m1);
      m2 = fmaf(hc_peer_fast_sigm(g2), x2, m2);
      m3 = fmaf(hc_peer_fast_sigm(g3), x3, m3);
      m4 = fmaf(hc_peer_fast_sigm(g4), x4, m4);
      m5 = fmaf(hc_peer_fast_sigm(g5), x5, m5);
      m6 = fmaf(hc_peer_fast_sigm(g6), x6, m6);
      m7 = fmaf(hc_peer_fast_sigm(g7), x7, m7);
    };
    mix_stream(0, xu0);
    mix_stream(1, xu1);
    mix_stream(2, xu2);
    mix_stream(3, xu3);

    const uint4 out_val =
        pack_f32x8_to_u4(m0 * 0.25f, m1 * 0.25f, m2 * 0.25f, m3 * 0.25f,
                         m4 * 0.25f, m5 * 0.25f, m6 * 0.25f, m7 * 0.25f);
    const int slot = static_cast<int>(*ep_ptr & 1u);
    int64_t elem_off = static_cast<int64_t>(slot) * bank_elems +
                       static_cast<int64_t>(m_start + orow) * kHd + col_glb;
    if constexpr (OFFSET_BY_RANK) {
      elem_off += static_cast<int64_t>(my_rank) * stride_rows * kHd;
    }
    __half* local_base =
        reinterpret_cast<__half*>(hc_peer_sel(ag_ptrs, my_rank));
    *reinterpret_cast<uint4*>(local_base + elem_off) = out_val;
    if constexpr (DIRECT_PUSH) {
      // Rotate peer store order per CTA tile to spread NVLink TX across all
      // 3 peer links and avoid hot-spotting a single peer channel.
      const int p_rot = static_cast<int>((blockIdx.x + blockIdx.y) % 3u);
      const int r1 = (my_rank + 1 + p_rot) & 3;
      const int r2 = (my_rank + 1 + ((p_rot == 2) ? 0 : (p_rot + 1))) & 3;
      const int r3 = (my_rank + 1 + ((p_rot == 0) ? 2 : (p_rot - 1))) & 3;
      hc_p2p_st_cg_u4(
          reinterpret_cast<uint4*>(
              reinterpret_cast<__half*>(hc_peer_sel(ag_ptrs, r1)) + elem_off),
          out_val);
      hc_p2p_st_cg_u4(
          reinterpret_cast<uint4*>(
              reinterpret_cast<__half*>(hc_peer_sel(ag_ptrs, r2)) + elem_off),
          out_val);
      hc_p2p_st_cg_u4(
          reinterpret_cast<uint4*>(
              reinterpret_cast<__half*>(hc_peer_sel(ag_ptrs, r3)) + elem_off),
          out_val);
    }
  }
}

// Contiguous per-CTA 4-way (2+2) pipelined NVLink RX copy: eliminates 320 KiB
// DRAM row-miss jumps and overlaps peer loads with local HBM stores (<= 68r).
__device__ __forceinline__ void hc_peer_copy_u4_pipelined(
    const uint4* __restrict__ src, uint4* __restrict__ dst, int64_t v_beg,
    int64_t v_end, bool is_peer) {
  int64_t v = v_beg + threadIdx.x;
  auto ld_u4 = [&](int64_t idx) -> uint4 {
    return is_peer ? hc_p2p_ld_cv_u4(src + idx) : __ldg(src + idx);
  };
  if (v + 256 < v_end) {
    uint4 u0 = ld_u4(v);
    uint4 u1 = ld_u4(v + 256);
    int64_t v_next = v + 512;
#pragma unroll 1
    for (; v_next + 256 < v_end; v_next += 512) {
      const uint4 n0 = ld_u4(v_next);
      const uint4 n1 = ld_u4(v_next + 256);
      dst[v] = u0;
      dst[v + 256] = u1;
      u0 = n0;
      u1 = n1;
      v = v_next;
    }
    dst[v] = u0;
    dst[v + 256] = u1;
    v = v_next;
  }
  for (; v < v_end; v += 256) {
    dst[v] = ld_u4(v);
  }
}

template <int HD>
__global__ __launch_bounds__(256, 3) void hc_peer_gather_to_out_kernel(
    HcPeerPtrs4 ag_ptrs, uintptr_t my_sync_ptr,
    const unsigned* __restrict__ ep_ptr, int64_t bank_elems,
    __half* __restrict__ out, int my_rank, int stride_rows, int out_rows,
    int local_ctas) {
  constexpr int kVecsPerRow = HD / 8;
  const unsigned ep = *ep_ptr;
  hc_peer_wait_all(my_sync_ptr, ep);

  const int slot = static_cast<int>((ep - 1u) & 1u);
  int owner = my_rank;
  int cta_idx = static_cast<int>(blockIdx.x);
  int num_ctas = local_ctas;
  const bool is_peer = (static_cast<int>(blockIdx.x) >= local_ctas);
  if (is_peer) {
    const int rel = static_cast<int>(blockIdx.x) - local_ctas;
    const int p = rel % 3;
    owner = (my_rank + 1 + p) & 3;
    cta_idx = rel / 3;
    num_ctas = (static_cast<int>(gridDim.x) - local_ctas) / 3;
  }

  const int g_base = owner * stride_rows;
  const int valid_rows = max(0, min(stride_rows, out_rows - g_base));
  const int64_t peer_vecs = static_cast<int64_t>(valid_rows) * kVecsPerRow;
  const int64_t chunks256 = (peer_vecs + 255) >> 8;
  const int64_t c_per = (chunks256 + num_ctas - 1) / num_ctas;
  const int64_t v_beg = static_cast<int64_t>(cta_idx) * c_per * 256;
  const int64_t v_end = min(peer_vecs, v_beg + c_per * 256);
  if (v_beg >= v_end) return;

  const uintptr_t owner_ptr = hc_peer_sel(ag_ptrs, owner);
  const uint4* src = reinterpret_cast<const uint4*>(
      reinterpret_cast<const __half*>(owner_ptr) +
      static_cast<int64_t>(slot) * bank_elems);
  uint4* dst =
      reinterpret_cast<uint4*>(out + static_cast<int64_t>(g_base) * HD);
  hc_peer_copy_u4_pipelined(src, dst, v_beg, v_end, is_peer);
}

template <int HD>
OnecatStatus dispatch_reduce_combine_norm(
    OnecatHcPeerPoolImpl* pool, const OnecatHcPeerReduceDesc* desc,
    cudaStream_t cu_stream) {
  constexpr int kThreads = HD / 8;
  const int32_t rk = pool->rank;
  const int32_t local_rows = desc->local_rows;
  const int32_t stride_rows =
      (desc->stride_rows > 0) ? desc->stride_rows : local_rows;
  const int32_t valid_rows = desc->valid_rows;
  const int32_t padded_rows = 4 * stride_rows;
  if (padded_rows > pool->max_rows || local_rows > stride_rows) {
    onecat::detail::set_last_error(
        "onecat_hc_prefill_peer_reduce_combine_norm: rows exceed pool max");
    return ONECAT_ERR_INVALID_ARG;
  }

  HcPeerPtrs4 sync_ptrs{pool->rs_sync_ptrs[0], pool->rs_sync_ptrs[1],
                        pool->rs_sync_ptrs[2], pool->rs_sync_ptrs[3]};
  const bool has_second = (desc->second != nullptr);
  const bool scaled8 = desc->skip_stage ? desc->pre_scaled8 : has_second;
  const bool normalize = (desc->out_normed != nullptr && desc->norm_w != nullptr);
  const bool has_next_inj =
      (normalize && desc->next_w_inj != nullptr && desc->out_next_inj != nullptr);
  const bool w_shared = !desc->per_branch_weight;

  if (!desc->skip_stage) {
    if (desc->first == nullptr) {
      onecat::detail::set_last_error(
          "onecat_hc_prefill_peer_reduce_combine_norm: null first");
      return ONECAT_ERR_INVALID_ARG;
    }
    const int stage_ctas = std::min((padded_rows * kThreads + 255) / 256, 160);
    if (has_second) {
      hc_peer_stage_partials_kernel<HD, true>
          <<<static_cast<unsigned int>(stage_ctas), 256, 0, cu_stream>>>(
              reinterpret_cast<__half*>(pool->rs_ptrs[rk]), sync_ptrs,
              pool->rs_ep_ptr, rk, pool->bank_elems,
              static_cast<const __half*>(desc->first),
              static_cast<const __half*>(desc->second), valid_rows,
              padded_rows);
    } else {
      hc_peer_stage_partials_kernel<HD, false>
          <<<static_cast<unsigned int>(stage_ctas), 256, 0, cu_stream>>>(
              reinterpret_cast<__half*>(pool->rs_ptrs[rk]), sync_ptrs,
              pool->rs_ep_ptr, rk, pool->bank_elems,
              static_cast<const __half*>(desc->first), nullptr, valid_rows,
              padded_rows);
    }
  } else {
    hc_peer_signal_only_kernel<<<1, 32, 0, cu_stream>>>(
        sync_ptrs, pool->rs_ep_ptr, rk);
  }
  OnecatStatus st = onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_hc_prefill_peer_reduce(stage/signal)");
  if (st != ONECAT_OK) return st;

  if (local_rows == 0) {
    pool->rs_epoch += 1u;
    return ONECAT_OK;
  }

  const __half* p0 = reinterpret_cast<const __half*>(pool->rs_ptrs[rk]);
  const __half* p1 =
      reinterpret_cast<const __half*>(pool->rs_ptrs[(rk + 1) & 3]);
  const __half* p2 =
      reinterpret_cast<const __half*>(pool->rs_ptrs[(rk + 2) & 3]);
  const __half* p3 =
      reinterpret_cast<const __half*>(pool->rs_ptrs[(rk + 3) & 3]);
  const unsigned int norm_ctas =
      static_cast<unsigned int>(std::min(local_rows, 240));
  const auto* hid = static_cast<const __half*>(desc->x_residual);
  const auto* inj = static_cast<const __half*>(desc->inj_logits);
  const auto* nw = static_cast<const __half*>(desc->norm_w);
  const auto* nwi = static_cast<const __half*>(desc->next_w_inj);
  auto* upd = static_cast<__half*>(desc->out_hyper);
  auto* nrm = static_cast<__half*>(desc->out_normed);
  auto* onj = static_cast<__half*>(desc->out_next_inj);

  auto launch = [&](auto tag_s8, auto tag_n, auto tag_inj) {
    constexpr bool kS8 = decltype(tag_s8)::value;
    constexpr bool kN = decltype(tag_n)::value;
    constexpr bool kI = decltype(tag_inj)::value;
    hc_peer_reduce_combine_norm_kernel<HD, kS8, kN, kI>
        <<<norm_ctas, kThreads, 0, cu_stream>>>(
            p0, p1, p2, p3, pool->rs_sync_ptrs[rk], pool->rs_ep_ptr,
            pool->bank_elems, hid, inj, nw, nwi, upd, nrm, onj, rk, stride_rows,
            local_rows, w_shared, desc->eps);
  };

  if (scaled8) {
    if (normalize) {
      if (has_next_inj) {
        launch(std::true_type{}, std::true_type{}, std::true_type{});
      } else {
        launch(std::true_type{}, std::true_type{}, std::false_type{});
      }
    } else {
      launch(std::true_type{}, std::false_type{}, std::false_type{});
    }
  } else {
    if (normalize) {
      if (has_next_inj) {
        launch(std::false_type{}, std::true_type{}, std::true_type{});
      } else {
        launch(std::false_type{}, std::true_type{}, std::false_type{});
      }
    } else {
      launch(std::false_type{}, std::false_type{}, std::false_type{});
    }
  }
  pool->rs_epoch += 1u;
  return onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_hc_prefill_peer_reduce_combine_norm");
}

template <int HD, int LORA>
OnecatStatus dispatch_up_mix_allgather(
    OnecatHcPeerPoolImpl* pool, const OnecatHcPeerUpMixDesc* desc,
    void** out_ag_ptr, int32_t stride_rows, cudaStream_t cu_stream) {
  constexpr unsigned int kColBlks = static_cast<unsigned int>(HD / 32);
  const int32_t rk = pool->rank;
  const int slot = static_cast<int>(pool->ag_epoch & 1u);
  HcPeerPtrs4 ag_ptrs{pool->ag_ptrs[0], pool->ag_ptrs[1], pool->ag_ptrs[2],
                      pool->ag_ptrs[3]};
  HcPeerPtrs4 sync_ptrs{pool->ag_sync_ptrs[0], pool->ag_sync_ptrs[1],
                        pool->ag_sync_ptrs[2], pool->ag_sync_ptrs[3]};

  const auto* x_p = static_cast<const __half*>(desc->x_normed);
  const auto* l_p = static_cast<const __half*>(desc->lora);
  const auto* w_p = static_cast<const __half*>(desc->w_up);

  if (desc->out_hidden == nullptr) {
    // Fused direct-push zero-copy path: write local slice at rk*stride_rows in
    // ag_ptrs[rk] AND directly push 16B vectors via st.global.cg.v4 over NVLink
    // into all 3 peers' ag_ptrs[(rk+1..3)&3], then 1-CTA signal+wait completes
    // the 4-rank barrier (eliminating the separate 240-CTA peer RX gather).
    //
    // Double-buffer (slot = ag_epoch & 1) safety invariant:
    //   1) Call E writes slot = E & 1 and synchronizes all 4 ranks on ag_sync
    //      epoch E+1 before any rank's consumer reads slot = E & 1.
    //   2) Call E+1 writes the opposite bank slot = (E+1) & 1 and synchronizes
    //      all 4 ranks on ag_sync epoch E+2 (via signal+wait or gather_to_out)
    //      strictly AFTER every rank's stream has finished consuming slot = E & 1.
    //   3) Therefore, when any rank enters Call E+2 (reusing slot = E & 1), all
    //      4 ranks are guaranteed past Call E's consumer; in SP-HC production
    //      every consecutive pair of up_mix_allgather calls is additionally
    //      separated by a 4-rank rs_sync barrier in reduce_combine_norm
    //      (including before final_hc, which uses out_hidden != nullptr).
    if (desc->local_rows > 0) {
      const dim3 grid(kColBlks,
                      static_cast<unsigned int>((desc->local_rows + 63) / 64));
      hc_peer_up_all4_gate_mix_kernel<HD, LORA, true, true>
          <<<grid, 256, 0, cu_stream>>>(
              ag_ptrs, pool->ag_ep_ptr, pool->bank_elems, x_p, l_p, w_p, rk,
              stride_rows, desc->local_rows);
    }
    // Runs on all 4 ranks even when local_rows == 0 (e.g. num_tokens < 4).
    hc_peer_signal_and_wait_kernel<<<1, 32, 0, cu_stream>>>(
        sync_ptrs, pool->ag_ep_ptr, rk);
    if (out_ag_ptr != nullptr) {
      __half* base = reinterpret_cast<__half*>(pool->ag_ptrs[rk]);
      *out_ag_ptr = static_cast<void*>(base + static_cast<int64_t>(slot) *
                                                  pool->bank_elems);
    }
  } else {
    // Direct-to-out_hidden path (e.g. final HC mixer writing into d_hidden).
    if (desc->local_rows > 0) {
      const dim3 grid(kColBlks,
                      static_cast<unsigned int>((desc->local_rows + 63) / 64));
      hc_peer_up_all4_gate_mix_kernel<HD, LORA, false>
          <<<grid, 256, 0, cu_stream>>>(
              ag_ptrs, pool->ag_ep_ptr, pool->bank_elems, x_p, l_p, w_p, rk,
              stride_rows, desc->local_rows);
    }
    hc_peer_signal_only_kernel<<<1, 32, 0, cu_stream>>>(
        sync_ptrs, pool->ag_ep_ptr, rk);
    hc_peer_gather_to_out_kernel<HD><<<256, 256, 0, cu_stream>>>(
        ag_ptrs, pool->ag_sync_ptrs[rk], pool->ag_ep_ptr, pool->bank_elems,
        static_cast<__half*>(desc->out_hidden), rk, stride_rows,
        desc->out_rows, 16);
    if (out_ag_ptr != nullptr) {
      *out_ag_ptr = desc->out_hidden;
    }
  }
  pool->ag_epoch += 1u;
  return onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_hc_prefill_peer_up_mix_allgather");
}

// Host-side 4-rank rendezvous keyed by OnecatComm's shared P2PGroup*.
// Eliminates interleaving cudaMalloc/cudaFree with GPU-spinning NVLink
// collectives + pageable D2H cudaMemcpyAsync (which deadlocks libcuda.so's
// process-global UVA rwlock on R575+ drivers).
struct HcPeerExchange {
  std::mutex mu;
  std::condition_variable cv;
  int arrived = 0;
  bool any_failed = false;
  uint64_t meta[4][8] = {};
};

struct HcPeerExchangeSlot {
  std::shared_ptr<HcPeerExchange> ex;
  int claimed = 0;
};

bool hc_peer_host_rendezvous(const void* group_key, int rank,
                             const uint64_t send_meta[8], bool local_ok,
                             uint64_t recv_meta[4][8]) {
  static std::mutex g_map_mu;
  static std::unordered_map<const void*, HcPeerExchangeSlot> g_map;

  std::shared_ptr<HcPeerExchange> ex;
  {
    std::lock_guard<std::mutex> lk(g_map_mu);
    auto& slot = g_map[group_key];
    if (!slot.ex) {
      slot.ex = std::make_shared<HcPeerExchange>();
      slot.claimed = 0;
    }
    ex = slot.ex;
    slot.claimed += 1;
    if (slot.claimed == 4) {
      g_map.erase(group_key);
    }
  }

  std::unique_lock<std::mutex> lk(ex->mu);
  if (send_meta != nullptr && rank >= 0 && rank < 4) {
    std::memcpy(ex->meta[rank], send_meta, sizeof(uint64_t) * 8);
  }
  if (!local_ok) {
    ex->any_failed = true;
  }
  ex->arrived += 1;
  if (ex->arrived == 4) {
    ex->cv.notify_all();
  } else {
    ex->cv.wait(lk, [&]() { return ex->arrived == 4; });
  }
  if (recv_meta != nullptr) {
    std::memcpy(recv_meta, ex->meta, sizeof(uint64_t) * 4 * 8);
  }
  return !ex->any_failed;
}

}  // namespace

extern "C" {

OnecatStatus onecat_hc_prefill_peer_create(OnecatSession sess, OnecatComm comm,
                                           int32_t max_rows,
                                           int32_t hidden_size,
                                           OnecatStream stream,
                                           OnecatHcPeerPool* out_pool) {
  if (sess == nullptr || comm == nullptr || out_pool == nullptr ||
      max_rows <= 0 || (hidden_size != 2048 && hidden_size != 2560)) {
    onecat::detail::set_last_error("onecat_hc_prefill_peer_create: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_pool = nullptr;
  if (onecat_comm_world_size(comm) != 4 || !onecat_comm_has_nvlink_p2p(comm) ||
      comm->p2p_group == nullptr) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  const void* group_key = static_cast<const void*>(comm->p2p_group.get());
  const int32_t my_rank = onecat_comm_rank(comm);
  if (my_rank < 0 || my_rank >= 4) {
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t my_dev = onecat::sm70::resolve_device(sess, stream);
  onecat::detail::ScopedDevice dev_guard(my_dev);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  const int32_t padded_max_rows = ((max_rows + 3) / 4) * 4;
  const int64_t bank_elems =
      static_cast<int64_t>(padded_max_rows) * static_cast<int64_t>(hidden_size);
  const size_t bank_bytes = static_cast<size_t>(bank_elems) * sizeof(__half);
  const size_t total_bytes = 4u * bank_bytes + 256u;

  void* local_alloc = nullptr;
  OnecatStatus local_status = ONECAT_OK;
  if (dev_guard.err != cudaSuccess) {
    local_status = onecat::detail::check_cuda(dev_guard.err,
                                              "onecat_hc_prefill_peer_create");
  } else {
    cudaError_t err = cudaMalloc(&local_alloc, total_bytes);
    if (err != cudaSuccess) {
      local_status =
          onecat::detail::check_cuda(err, "hc_prefill_peer cudaMalloc");
    } else {
      err = cudaMemsetAsync(local_alloc, 0, total_bytes, cu_stream);
      if (err == cudaSuccess) {
        err = cudaStreamSynchronize(cu_stream);
      }
      if (err != cudaSuccess) {
        cudaFree(local_alloc);
        local_alloc = nullptr;
        local_status =
            onecat::detail::check_cuda(err, "hc_prefill_peer cudaMemsetAsync");
      }
    }
  }

  const uintptr_t base_addr = reinterpret_cast<uintptr_t>(local_alloc);
  const uintptr_t my_rs = base_addr;
  const uintptr_t my_ag = base_addr + 2u * bank_bytes;
  const uintptr_t my_rs_sync = base_addr + 4u * bank_bytes;
  const uintptr_t my_ag_sync = base_addr + 4u * bank_bytes + 64u;
  auto* rs_ep = reinterpret_cast<uint32_t*>(base_addr + 4u * bank_bytes + 128u);
  auto* ag_ep = reinterpret_cast<uint32_t*>(base_addr + 4u * bank_bytes + 132u);

  uint64_t send_meta[8] = {
      static_cast<uint64_t>(my_rs),
      static_cast<uint64_t>(my_ag),
      static_cast<uint64_t>(my_rs_sync),
      static_cast<uint64_t>(my_ag_sync),
      static_cast<uint64_t>(my_dev),
      static_cast<uint64_t>(getpid()),
      static_cast<uint64_t>(padded_max_rows),
      static_cast<uint64_t>(hidden_size),
  };
  uint64_t recv_meta[4][8];
  std::memset(recv_meta, 0, sizeof(recv_meta));

  // Rendezvous #1: wait for all 4 ranks to finish cudaMalloc + zeroing on CPU,
  // then exchange peer device pointers without touching GPU spin collectives.
  const bool alloc_all_ok = hc_peer_host_rendezvous(
      group_key, my_rank, send_meta, local_status == ONECAT_OK, recv_meta);
  if (!alloc_all_ok) {
    if (local_alloc != nullptr) {
      cudaFree(local_alloc);
    }
    return local_status != ONECAT_OK ? local_status : ONECAT_ERR_CUDA;
  }

  bool ok = true;
  const uint64_t my_pid = static_cast<uint64_t>(getpid());
  for (int p = 0; p < 4; ++p) {
    if (recv_meta[p][5] != my_pid ||
        recv_meta[p][6] != static_cast<uint64_t>(padded_max_rows) ||
        recv_meta[p][7] != static_cast<uint64_t>(hidden_size)) {
      ok = false;
      break;
    }
    const int peer_dev = static_cast<int>(recv_meta[p][4]);
    if (p != my_rank) {
      if (peer_dev == my_dev) {
        ok = false;
        break;
      }
      int can_access = 0;
      int native_atomic = 0;
      if (cudaDeviceCanAccessPeer(&can_access, my_dev, peer_dev) !=
              cudaSuccess ||
          !can_access ||
          cudaDeviceGetP2PAttribute(&native_atomic,
                                    cudaDevP2PAttrNativeAtomicSupported, my_dev,
                                    peer_dev) != cudaSuccess ||
          !native_atomic) {
        ok = false;
        break;
      }
      cudaError_t pe = cudaDeviceEnablePeerAccess(peer_dev, 0);
      if (pe == cudaErrorPeerAccessAlreadyEnabled) {
        cudaGetLastError();
      } else if (pe != cudaSuccess) {
        ok = false;
        break;
      }
    }
  }

  // Configure max SMEM carveout once per device (mutex-protected for concurrent init).
  if (ok) {
    static std::mutex g_attr_mu;
    static uint32_t g_attr_mask = 0u;
    const uint32_t dev_bit = 1u << (my_dev & 31);
    std::lock_guard<std::mutex> lk(g_attr_mu);
    if ((g_attr_mask & dev_bit) == 0u) {
      cudaFuncSetAttribute(hc_peer_reduce_combine_norm_kernel<2048, false, true, true>,
                           cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      cudaFuncSetAttribute(hc_peer_reduce_combine_norm_kernel<2048, true, true, true>,
                           cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      cudaFuncSetAttribute(hc_peer_reduce_combine_norm_kernel<2048, false, true, false>,
                           cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      cudaFuncSetAttribute(hc_peer_reduce_combine_norm_kernel<2048, true, true, false>,
                           cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      cudaFuncSetAttribute(hc_peer_reduce_combine_norm_kernel<2560, false, true, true>,
                           cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      cudaFuncSetAttribute(hc_peer_reduce_combine_norm_kernel<2560, true, true, true>,
                           cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      cudaFuncSetAttribute(hc_peer_reduce_combine_norm_kernel<2560, false, true, false>,
                           cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      cudaFuncSetAttribute(hc_peer_reduce_combine_norm_kernel<2560, true, true, false>,
                           cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      cudaFuncSetAttribute(hc_peer_up_all4_gate_mix_kernel<2048, 256, true, true>,
                           cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      cudaFuncSetAttribute(hc_peer_up_all4_gate_mix_kernel<2048, 256, false>,
                           cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      cudaFuncSetAttribute(hc_peer_up_all4_gate_mix_kernel<2560, 320, true, true>,
                           cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      cudaFuncSetAttribute(hc_peer_up_all4_gate_mix_kernel<2560, 320, false>,
                           cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaGetLastError();
      g_attr_mask |= dev_bit;
    }
  }

  // Rendezvous #2: guarantee all 4 ranks finished P2P enablement and kernel
  // attribute setup before any rank launches a peer HC kernel.
  const bool setup_all_ok =
      hc_peer_host_rendezvous(group_key, my_rank, nullptr, ok, nullptr);
  if (!setup_all_ok) {
    cudaFree(local_alloc);
    return ONECAT_ERR_UNSUPPORTED;
  }

  auto* pool = new OnecatHcPeerPoolImpl{};
  pool->device_id = my_dev;
  pool->rank = my_rank;
  pool->max_rows = padded_max_rows;
  pool->hidden_size = hidden_size;
  pool->bank_elems = bank_elems;
  pool->local_alloc = local_alloc;
  for (int p = 0; p < 4; ++p) {
    pool->rs_ptrs[p] = static_cast<uintptr_t>(recv_meta[p][0]);
    pool->ag_ptrs[p] = static_cast<uintptr_t>(recv_meta[p][1]);
    pool->rs_sync_ptrs[p] = static_cast<uintptr_t>(recv_meta[p][2]);
    pool->ag_sync_ptrs[p] = static_cast<uintptr_t>(recv_meta[p][3]);
  }
  pool->rs_ep_ptr = rs_ep;
  pool->ag_ep_ptr = ag_ep;
  pool->rs_epoch = 0u;
  pool->ag_epoch = 0u;

  *out_pool = pool;
  return ONECAT_OK;
}

void onecat_hc_prefill_peer_destroy(OnecatHcPeerPool pool) {
  if (pool == nullptr) return;
  onecat::detail::ScopedDevice dev_guard(pool->device_id);
  if (pool->local_alloc != nullptr) {
    cudaFree(pool->local_alloc);
  }
  delete pool;
}

OnecatStatus onecat_hc_prefill_peer_rs_slot_ptr(OnecatHcPeerPool pool,
                                                void** out_ptr) {
  if (pool == nullptr || out_ptr == nullptr) {
    onecat::detail::set_last_error(
        "onecat_hc_prefill_peer_rs_slot_ptr: null arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int slot = static_cast<int>(pool->rs_epoch & 1u);
  __half* base = reinterpret_cast<__half*>(pool->rs_ptrs[pool->rank]);
  *out_ptr = static_cast<void*>(base + static_cast<int64_t>(slot) *
                                           pool->bank_elems);
  return ONECAT_OK;
}

OnecatStatus onecat_hc_prefill_peer_reduce_combine_norm(
    OnecatHcPeerPool pool, const OnecatHcPeerReduceDesc* desc,
    OnecatStream stream) {
  if (pool == nullptr || desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_hc_prefill_peer_reduce_combine_norm: null arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->local_rows < 0) return ONECAT_ERR_INVALID_ARG;
  if (desc->local_rows > 0 &&
      (desc->x_residual == nullptr || desc->inj_logits == nullptr ||
       desc->out_hyper == nullptr)) {
    onecat::detail::set_last_error(
        "onecat_hc_prefill_peer_reduce_combine_norm: null tensor");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(pool->device_id);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_hc_prefill_peer_reduce_combine_norm");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (pool->hidden_size == 2048) {
    return dispatch_reduce_combine_norm<2048>(pool, desc, cu_stream);
  }
  return dispatch_reduce_combine_norm<2560>(pool, desc, cu_stream);
}

OnecatStatus onecat_hc_prefill_peer_up_mix_allgather(
    OnecatHcPeerPool pool, const OnecatHcPeerUpMixDesc* desc,
    void** out_ag_ptr, OnecatStream stream) {
  if (pool == nullptr || desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_hc_prefill_peer_up_mix_allgather: null arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (pool->hidden_size != 2048 && pool->hidden_size != 2560) {
    onecat::detail::set_last_error(
        "onecat_hc_prefill_peer_up_mix_allgather: supports H=2048 or H=2560");
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (desc->local_rows < 0 || desc->out_rows <= 0) return ONECAT_OK;
  if (desc->local_rows > 0 &&
      (desc->x_normed == nullptr || desc->lora == nullptr ||
       desc->w_up == nullptr)) {
    onecat::detail::set_last_error(
        "onecat_hc_prefill_peer_up_mix_allgather: null tensor");
    return ONECAT_ERR_INVALID_ARG;
  }
  const bool aligned16 =
      (desc->local_rows == 0 ||
       (((reinterpret_cast<uintptr_t>(desc->x_normed) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(desc->lora) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(desc->w_up) & 15u) == 0u))) &&
      (desc->out_hidden == nullptr ||
       ((reinterpret_cast<uintptr_t>(desc->out_hidden) & 15u) == 0u));
  if (!aligned16) {
    onecat::detail::set_last_error(
        "onecat_hc_prefill_peer_up_mix_allgather: 16B alignment required");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t stride_rows =
      (desc->stride_rows > 0) ? desc->stride_rows : desc->local_rows;
  if (stride_rows <= 0 || 4 * stride_rows > pool->max_rows ||
      desc->local_rows > stride_rows) {
    onecat::detail::set_last_error(
        "onecat_hc_prefill_peer_up_mix_allgather: rows exceed pool max");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(pool->device_id);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_hc_prefill_peer_up_mix_allgather");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (pool->hidden_size == 2048) {
    return dispatch_up_mix_allgather<2048, 256>(pool, desc, out_ag_ptr,
                                                stride_rows, cu_stream);
  }
  return dispatch_up_mix_allgather<2560, 320>(pool, desc, out_ag_ptr,
                                              stride_rows, cu_stream);
}

}  // extern "C"
