// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Speculative Decoding: Single-Launch 80-CTA Persistent
// 5-Step Markov Rank-256 Transition + Inline 1-Hop NVLink P2P-LL TP4 Argmax.
// SILICON HYGIENE: Zero libtorch, zero getenv(), lmem == 0, <= 128 regs, AOT sm_70.

#include "comm/comm_internal.hpp"
#include "onecat/comm.h"
#include "onecat/ops_spec_decode.h"
#include "runtime/internal.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

constexpr int32_t kMkMaxCtas = 120;
constexpr int32_t kMkMaxR = 16;
constexpr int32_t kTop1MaxRows = 512;
constexpr size_t kTop1SlotStrideU4 = 4u * static_cast<size_t>(kTop1MaxRows);
constexpr size_t kMkStateMinBytes =
    (32u + 2u * static_cast<size_t>(kMkMaxR) * static_cast<size_t>(kMkMaxCtas)) *
    sizeof(uint32_t);

struct Tp4Top1BufsPod {
  int32_t rank;
  int32_t device_id;
  uint4* top1[4];
  uint32_t* top1_seq;
};

struct MkTop1Peers {
  uint4* buf_self;
  uint4* buf_p0;
  uint4* buf_p1;
  uint4* buf_p2;
  uint32_t* seq_ptr;
  int32_t rank;
  int32_t has_p2p;
};

__device__ __forceinline__ int32_t mk_ld_vol_i32(const int32_t* p) {
  int32_t v;
  asm volatile("ld.volatile.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void mk_st_vol_i32(int32_t* p, int32_t v) {
  asm volatile("st.volatile.global.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t mk_ld_vol_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void mk_st_vol_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void mk_st_vol_u4(uint4* p, uint4 v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ uint4 mk_ld_vol_u4(const uint4* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ uint2 mk_poll_top1_peer(const uint4* ptr,
                                                   uint32_t tag) {
  uint4 pv;
  const long long t0 = clock64();
  unsigned iter = 0u;
  do {
    pv = mk_ld_vol_u4(ptr);
    if (((++iter & 0xffffu) == 0u) && (clock64() - t0 > 4000000000LL)) {
      __trap();
    }
  } while (pv.y != tag || pv.w != tag);
  return make_uint2(pv.x, pv.z);
}

__device__ __forceinline__ float mk_warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

__device__ __forceinline__ float mk_dot8_f32(float w0, float w1, float w2,
                                             float w3, float w4, float w5,
                                             float w6, float w7,
                                             const float* emb_row) {
  float dot = 0.0f;
  dot = fmaf(w0, emb_row[0], dot);
  dot = fmaf(w1, emb_row[1], dot);
  dot = fmaf(w2, emb_row[2], dot);
  dot = fmaf(w3, emb_row[3], dot);
  dot = fmaf(w4, emb_row[4], dot);
  dot = fmaf(w5, emb_row[5], dot);
  dot = fmaf(w6, emb_row[6], dot);
  dot = fmaf(w7, emb_row[7], dot);
  return mk_warp_sum(dot);
}

__device__ __forceinline__ float mk_dot8_h16(float w0, float w1, float w2,
                                             float w3, float w4, float w5,
                                             float w6, float w7,
                                             const uint16_t* emb_h) {
  const uint4 eraw = *reinterpret_cast<const uint4*>(emb_h);
  const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&eraw.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&eraw.y));
  const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&eraw.z));
  const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&eraw.w));
  float dot = 0.0f;
  dot = fmaf(w0, f0.x, dot);
  dot = fmaf(w1, f0.y, dot);
  dot = fmaf(w2, f1.x, dot);
  dot = fmaf(w3, f1.y, dot);
  dot = fmaf(w4, f2.x, dot);
  dot = fmaf(w5, f2.y, dot);
  dot = fmaf(w6, f3.x, dot);
  dot = fmaf(w7, f3.y, dot);
  return mk_warp_sum(dot);
}

// Persistent 80-CTA cooperative kernel executing all `block_size` (5) Markov
// transition steps + inline 1-hop NVLink P2P-LL TP4 argmax in ONE launch!
// R_FIXED in {1, 2, 4, 8} uses bank-free stride-9 FP32 SMEM & pure scalar
// registers (zero lmem); R_FIXED == 0 handles 9..16 via compact FP16 SMEM.
template <int R_FIXED>
__global__ __launch_bounds__(256, 2) void v41_markov_5step_persistent_kernel(
    const __half* __restrict__ base_logits_fp16,
    const __half* __restrict__ markov_embed_fp16,
    const uint16_t* __restrict__ markov_head_bf16,
    const int32_t* __restrict__ anchor_tokens, int32_t* __restrict__ draft_out,
    int32_t* __restrict__ ctrl, int32_t* __restrict__ prev_tok,
    float* __restrict__ ws_val, int32_t* __restrict__ ws_idx, MkTop1Peers peers,
    int32_t num_seqs, int32_t block_size, int32_t local_vocab,
    int32_t full_vocab, int32_t vocab_start, int32_t num_ctas) {
  __shared__ union {
    float f[(R_FIXED > 0) ? R_FIXED : 1][32 * 9];
    uint16_t h[(R_FIXED == 0) ? kMkMaxR : 1][256];
  } s_emb;
  __shared__ float s_wval[8][(R_FIXED > 0) ? R_FIXED : kMkMaxR];
  __shared__ int32_t s_wid[8][(R_FIXED > 0) ? R_FIXED : kMkMaxR];
  __shared__ float s_own_v[kMkMaxR];
  __shared__ int32_t s_own_i[kMkMaxR];
  __shared__ bool s_is_last;

  const int cta = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int emb_store_idx = tid + (tid >> 3);  // stride-9 bank-free layout
  const int emb_base = lane * 9;

  // Snapshot monotonic step_done BEFORE step 0 (100% CUDA Graph safe!).
  const int32_t base_done = mk_ld_vol_i32(ctrl + 1);
  const int32_t v0 = static_cast<int32_t>(
      (static_cast<int64_t>(cta) * local_vocab) / num_ctas);
  const int32_t v1 = static_cast<int32_t>(
      (static_cast<int64_t>(cta + 1) * local_vocab) / num_ctas);
  const int64_t seq_logit_stride =
      static_cast<int64_t>(block_size) * local_vocab;

  for (int32_t step = 0; step < block_size; ++step) {
    // 1. Load R embedding rows [R, 256] into SMEM.
    if constexpr (R_FIXED > 0) {
#pragma unroll
      for (int r = 0; r < R_FIXED; ++r) {
        if (r < num_seqs) {
          int32_t tok = (step == 0) ? __ldg(anchor_tokens + r)
                                    : mk_ld_vol_i32(prev_tok + r);
          if (tok < 0 || tok >= full_vocab) tok = 0;
          s_emb.f[r][emb_store_idx] = __half2float(
              __ldg(markov_embed_fp16 + static_cast<int64_t>(tok) * 256 + tid));
        }
      }
    } else {
      for (int r = 0; r < num_seqs; ++r) {
        int32_t tok = (step == 0) ? __ldg(anchor_tokens + r)
                                  : mk_ld_vol_i32(prev_tok + r);
        if (tok < 0 || tok >= full_vocab) tok = 0;
        const uint16_t* src_h =
            reinterpret_cast<const uint16_t*>(markov_embed_fp16) +
            static_cast<int64_t>(tok) * 256;
        s_emb.h[r][tid] = __ldg(src_h + tid);
      }
      if (lane == 0) {
        for (int r = 0; r < num_seqs; ++r) {
          s_wval[warp][r] = -INFINITY;
          s_wid[warp][r] = INT_MAX;
        }
      }
    }
    __syncthreads();

    // 2. Scan vocab slice [v0, v1), loading BF16 weights ONCE across all R seqs.
    float bv0 = -INFINITY, bv1 = -INFINITY, bv2 = -INFINITY, bv3 = -INFINITY;
    float bv4 = -INFINITY, bv5 = -INFINITY, bv6 = -INFINITY, bv7 = -INFINITY;
    int32_t bi0 = INT_MAX, bi1 = INT_MAX, bi2 = INT_MAX, bi3 = INT_MAX;
    int32_t bi4 = INT_MAX, bi5 = INT_MAX, bi6 = INT_MAX, bi7 = INT_MAX;
    const __half* step_logits =
        base_logits_fp16 + static_cast<int64_t>(step) * local_vocab;

    auto upd_lane0 = [&](int r_idx, float dot, float& bv, int32_t& bi,
                         int32_t v, int32_t gid) {
      if (lane == 0) {
        const float sc =
            __half2float(__ldg(step_logits +
                               static_cast<int64_t>(r_idx) * seq_logit_stride +
                               v)) +
            dot;
        if (sc > bv || (sc == bv && gid < bi)) {
          bv = sc;
          bi = gid;
        }
      }
    };

    for (int32_t v = v0 + warp; v < v1; v += 8) {
      const uint4 wraw = __ldcs(
          reinterpret_cast<const uint4*>(
              markov_head_bf16 + static_cast<int64_t>(v) * 256) +
          lane);
      const float w0 = __uint_as_float((wraw.x & 0xFFFFu) << 16);
      const float w1 = __uint_as_float(wraw.x & 0xFFFF0000u);
      const float w2 = __uint_as_float((wraw.y & 0xFFFFu) << 16);
      const float w3 = __uint_as_float(wraw.y & 0xFFFF0000u);
      const float w4 = __uint_as_float((wraw.z & 0xFFFFu) << 16);
      const float w5 = __uint_as_float(wraw.z & 0xFFFF0000u);
      const float w6 = __uint_as_float((wraw.w & 0xFFFFu) << 16);
      const float w7 = __uint_as_float(wraw.w & 0xFFFF0000u);
      const int32_t gid = vocab_start + v;

      if constexpr (R_FIXED == 1) {
        upd_lane0(0, mk_dot8_f32(w0, w1, w2, w3, w4, w5, w6, w7, &s_emb.f[0][emb_base]), bv0, bi0, v, gid);
      } else if constexpr (R_FIXED == 2) {
        upd_lane0(0, mk_dot8_f32(w0, w1, w2, w3, w4, w5, w6, w7, &s_emb.f[0][emb_base]), bv0, bi0, v, gid);
        upd_lane0(1, mk_dot8_f32(w0, w1, w2, w3, w4, w5, w6, w7, &s_emb.f[1][emb_base]), bv1, bi1, v, gid);
      } else if constexpr (R_FIXED == 4) {
        upd_lane0(0, mk_dot8_f32(w0, w1, w2, w3, w4, w5, w6, w7, &s_emb.f[0][emb_base]), bv0, bi0, v, gid);
        if (num_seqs > 1) upd_lane0(1, mk_dot8_f32(w0, w1, w2, w3, w4, w5, w6, w7, &s_emb.f[1][emb_base]), bv1, bi1, v, gid);
        if (num_seqs > 2) upd_lane0(2, mk_dot8_f32(w0, w1, w2, w3, w4, w5, w6, w7, &s_emb.f[2][emb_base]), bv2, bi2, v, gid);
        if (num_seqs > 3) upd_lane0(3, mk_dot8_f32(w0, w1, w2, w3, w4, w5, w6, w7, &s_emb.f[3][emb_base]), bv3, bi3, v, gid);
      } else if constexpr (R_FIXED == 8) {
        upd_lane0(0, mk_dot8_f32(w0, w1, w2, w3, w4, w5, w6, w7, &s_emb.f[0][emb_base]), bv0, bi0, v, gid);
        upd_lane0(1, mk_dot8_f32(w0, w1, w2, w3, w4, w5, w6, w7, &s_emb.f[1][emb_base]), bv1, bi1, v, gid);
        upd_lane0(2, mk_dot8_f32(w0, w1, w2, w3, w4, w5, w6, w7, &s_emb.f[2][emb_base]), bv2, bi2, v, gid);
        upd_lane0(3, mk_dot8_f32(w0, w1, w2, w3, w4, w5, w6, w7, &s_emb.f[3][emb_base]), bv3, bi3, v, gid);
        upd_lane0(4, mk_dot8_f32(w0, w1, w2, w3, w4, w5, w6, w7, &s_emb.f[4][emb_base]), bv4, bi4, v, gid);
        if (num_seqs > 5) upd_lane0(5, mk_dot8_f32(w0, w1, w2, w3, w4, w5, w6, w7, &s_emb.f[5][emb_base]), bv5, bi5, v, gid);
        if (num_seqs > 6) upd_lane0(6, mk_dot8_f32(w0, w1, w2, w3, w4, w5, w6, w7, &s_emb.f[6][emb_base]), bv6, bi6, v, gid);
        if (num_seqs > 7) upd_lane0(7, mk_dot8_f32(w0, w1, w2, w3, w4, w5, w6, w7, &s_emb.f[7][emb_base]), bv7, bi7, v, gid);
      } else {
        for (int r = 0; r < num_seqs; ++r) {
          const float dr = mk_dot8_h16(w0, w1, w2, w3, w4, w5, w6, w7,
                                       &s_emb.h[r][lane * 8]);
          if (lane == 0) {
            const float sc =
                __half2float(
                    __ldg(step_logits + static_cast<int64_t>(r) * seq_logit_stride +
                          v)) +
                dr;
            if (sc > s_wval[warp][r] ||
                (sc == s_wval[warp][r] && gid < s_wid[warp][r])) {
              s_wval[warp][r] = sc;
              s_wid[warp][r] = gid;
            }
          }
        }
      }
    }

    if constexpr (R_FIXED > 0) {
      if (lane == 0) {
        s_wval[warp][0] = bv0;
        s_wid[warp][0] = bi0;
        if constexpr (R_FIXED >= 2) {
          s_wval[warp][1] = bv1;
          s_wid[warp][1] = bi1;
        }
        if constexpr (R_FIXED >= 4) {
          s_wval[warp][2] = bv2;
          s_wid[warp][2] = bi2;
          s_wval[warp][3] = bv3;
          s_wid[warp][3] = bi3;
        }
        if constexpr (R_FIXED >= 8) {
          s_wval[warp][4] = bv4;
          s_wid[warp][4] = bi4;
          s_wval[warp][5] = bv5;
          s_wid[warp][5] = bi5;
          s_wval[warp][6] = bv6;
          s_wid[warp][6] = bi6;
          s_wval[warp][7] = bv7;
          s_wid[warp][7] = bi7;
        }
      }
    }
    __syncthreads();

    // 3. Reduce 8 warps -> per-CTA workspace.
    if (tid < num_seqs) {
      const int r = tid;
      float mv = -INFINITY;
      int32_t mid = INT_MAX;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        const float v = s_wval[w][r];
        const int32_t id = s_wid[w][r];
        if (v > mv || (v == mv && id < mid)) {
          mv = v;
          mid = id;
        }
      }
      ws_val[r * kMkMaxCtas + cta] = mv;
      ws_idx[r * kMkMaxCtas + cta] = mid;
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
      s_is_last = (atomicAdd(ctrl + 0, 1) == num_ctas - 1);
    }
    __syncthreads();

    // 4. Last CTA reduces `num_ctas` CTAs + 1-hop NVLink LL TP4 exchange -> draft_out & prev_tok.
    if (s_is_last) {
      if (tid == 0) {
        mk_st_vol_i32(ctrl + 0, 0);
      }
      const uint32_t tag =
          (peers.has_p2p != 0) ? (mk_ld_vol_u32(peers.seq_ptr) + 1u) : 0u;
      const size_t slot_off =
          static_cast<size_t>(tag & 1u) * kTop1SlotStrideU4;

      for (int r = warp; r < num_seqs; r += 8) {
        float bv = -INFINITY;
        int32_t bi = INT_MAX;
        for (int c = lane; c < num_ctas; c += 32) {
          const float v = __ldcg(ws_val + r * kMkMaxCtas + c);
          const int32_t id = __ldcg(ws_idx + r * kMkMaxCtas + c);
          if (v > bv || (v == bv && id < bi)) {
            bv = v;
            bi = id;
          }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
          const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
          if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
          }
        }
        if (lane == 0) {
          if (peers.has_p2p != 0) {
            const uint4 pkt = make_uint4(__float_as_uint(bv), tag,
                                         static_cast<uint32_t>(bi), tag);
            const size_t own_idx =
                slot_off + static_cast<size_t>(peers.rank) * kTop1MaxRows +
                static_cast<size_t>(r);
            mk_st_vol_u4(peers.buf_p0 + own_idx, pkt);
            mk_st_vol_u4(peers.buf_p1 + own_idx, pkt);
            mk_st_vol_u4(peers.buf_p2 + own_idx, pkt);
            s_own_v[r] = bv;
            s_own_i[r] = bi;
          } else {
            const int32_t winner = (bi == INT_MAX) ? 0 : bi;
            draft_out[r * block_size + step] = winner;
            const int32_t clamped =
                (winner < 0 || winner >= full_vocab) ? 0 : winner;
            mk_st_vol_i32(prev_tok + r, clamped);
          }
        }
      }
      __syncthreads();

      if (peers.has_p2p != 0) {
        if (tid < num_seqs) {
          const int r = tid;
          const int rk = peers.rank;
          const uint2 own_pk = make_uint2(__float_as_uint(s_own_v[r]),
                                          static_cast<uint32_t>(s_own_i[r]));
          const uint4* const base_self = peers.buf_self + slot_off + r;
          const uint2 r0 =
              (rk == 0) ? own_pk
                        : mk_poll_top1_peer(base_self + 0 * kTop1MaxRows, tag);
          const uint2 r1 =
              (rk == 1) ? own_pk
                        : mk_poll_top1_peer(base_self + 1 * kTop1MaxRows, tag);
          const uint2 r2 =
              (rk == 2) ? own_pk
                        : mk_poll_top1_peer(base_self + 2 * kTop1MaxRows, tag);
          const uint2 r3 =
              (rk == 3) ? own_pk
                        : mk_poll_top1_peer(base_self + 3 * kTop1MaxRows, tag);

          float gv = __uint_as_float(r0.x);
          int32_t gi = static_cast<int32_t>(r0.y);
          const float v1r = __uint_as_float(r1.x);
          const int32_t i1r = static_cast<int32_t>(r1.y);
          if (v1r > gv || (v1r == gv && i1r < gi)) {
            gv = v1r;
            gi = i1r;
          }
          const float v2r = __uint_as_float(r2.x);
          const int32_t i2r = static_cast<int32_t>(r2.y);
          if (v2r > gv || (v2r == gv && i2r < gi)) {
            gv = v2r;
            gi = i2r;
          }
          const float v3r = __uint_as_float(r3.x);
          const int32_t i3r = static_cast<int32_t>(r3.y);
          if (v3r > gv || (v3r == gv && i3r < gi)) {
            gv = v3r;
            gi = i3r;
          }
          const int32_t winner = (gi == INT_MAX) ? 0 : gi;
          draft_out[r * block_size + step] = winner;
          const int32_t clamped =
              (winner < 0 || winner >= full_vocab) ? 0 : winner;
          mk_st_vol_i32(prev_tok + r, clamped);
        }
        __syncthreads();
        if (tid == 0) {
          mk_st_vol_u32(peers.seq_ptr, tag);
        }
      }
      __threadfence();
      __syncthreads();
      if (tid == 0) {
        mk_st_vol_i32(ctrl + 1, base_done + step + 1);
      }
    }

    // 5. All CTAs wait for step completion before starting step + 1.
    if (step + 1 < block_size) {
      const int32_t target_done = base_done + step + 1;
      if (tid == 0) {
        const long long t0 = clock64();
        unsigned iter = 0u;
        while (mk_ld_vol_i32(ctrl + 1) < target_done) {
          if (((++iter & 0xffffu) == 0u) && (clock64() - t0 > 4000000000LL)) {
            __trap();
          }
        }
      }
      __syncthreads();
    }
  }
}

}  // namespace

extern "C" OnecatStatus onecat_spec_markov_multi_step_bf16(
    const OnecatSpecMarkovDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_spec_markov_multi_step_bf16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_spec_markov_multi_step_bf16");
  }
  const int32_t num_seqs = desc->num_seqs;
  // num_seqs == 0 acts as an explicit per-device module preload hook so CUDA 12
  // lazy loading never races across TP4 peers during concurrent P2P polling.
  if (num_seqs == 0) {
    cudaFuncAttributes attr{};
    (void)cudaFuncGetAttributes(&attr, v41_markov_5step_persistent_kernel<1>);
    (void)cudaFuncGetAttributes(&attr, v41_markov_5step_persistent_kernel<2>);
    (void)cudaFuncGetAttributes(&attr, v41_markov_5step_persistent_kernel<4>);
    (void)cudaFuncGetAttributes(&attr, v41_markov_5step_persistent_kernel<8>);
    (void)cudaFuncGetAttributes(&attr, v41_markov_5step_persistent_kernel<0>);
    (void)cudaGetLastError();
    return ONECAT_OK;
  }
  if (!desc->base_logits_fp16 || !desc->markov_embed_fp16 ||
      !desc->markov_head_bf16 || !desc->prev_or_anchor_tokens ||
      !desc->draft_out || !desc->workspace ||
      desc->workspace_bytes < kMkStateMinBytes || num_seqs < 0 ||
      num_seqs > kMkMaxR || desc->block_size <= 0 || desc->local_vocab <= 0 ||
      desc->full_vocab <= 0) {
    onecat::detail::set_last_error(
        "onecat_spec_markov_multi_step_bf16: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }

  MkTop1Peers peers{};
  if (desc->p2p_ll_handle != nullptr) {
    Tp4Top1BufsPod pod{};
    OnecatStatus st =
        onecat::comm::p2p_ll_get_top1_bufs(desc->p2p_ll_handle, &pod);
    if (st != ONECAT_OK) return st;
    const int32_t rk = pod.rank;
    peers.buf_self = pod.top1[rk];
    peers.buf_p0 = pod.top1[rk ^ 1];
    peers.buf_p1 = pod.top1[rk ^ 2];
    peers.buf_p2 = pod.top1[rk ^ 3];
    peers.seq_ptr = pod.top1_seq;
    peers.rank = rk;
    peers.has_p2p = 1;
  }

  int sm_count = 80;
  int dev_id = onecat::detail::unwrap_stream_device(stream);
  if (dev_id < 0) (void)cudaGetDevice(&dev_id);
  if (dev_id >= 0) {
    (void)cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount,
                                 dev_id);
  }
  const int32_t target_ctas =
      (sm_count >= 16) ? ((sm_count * 3) / 2) : (sm_count > 0 ? sm_count : 1);
  const int32_t num_ctas =
      (target_ctas < kMkMaxCtas) ? target_ctas : kMkMaxCtas;

  int32_t* base_i32 = static_cast<int32_t*>(desc->workspace);
  int32_t* ctrl = base_i32;
  int32_t* prev_tok = base_i32 + 2;
  float* ws_val = reinterpret_cast<float*>(base_i32 + 32);
  int32_t* ws_idx = base_i32 + 32 + kMkMaxR * kMkMaxCtas;

  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const auto* logits_h = static_cast<const __half*>(desc->base_logits_fp16);
  const auto* emb_h = static_cast<const __half*>(desc->markov_embed_fp16);
  const auto* head_bf16 = static_cast<const uint16_t*>(desc->markov_head_bf16);

  if (num_seqs == 1) {
    v41_markov_5step_persistent_kernel<1><<<num_ctas, 256, 0, cu_stream>>>(
        logits_h, emb_h, head_bf16, desc->prev_or_anchor_tokens,
        desc->draft_out, ctrl, prev_tok, ws_val, ws_idx, peers, num_seqs,
        desc->block_size, desc->local_vocab, desc->full_vocab,
        desc->vocab_start, num_ctas);
  } else if (num_seqs == 2) {
    v41_markov_5step_persistent_kernel<2><<<num_ctas, 256, 0, cu_stream>>>(
        logits_h, emb_h, head_bf16, desc->prev_or_anchor_tokens,
        desc->draft_out, ctrl, prev_tok, ws_val, ws_idx, peers, num_seqs,
        desc->block_size, desc->local_vocab, desc->full_vocab,
        desc->vocab_start, num_ctas);
  } else if (num_seqs <= 4) {
    v41_markov_5step_persistent_kernel<4><<<num_ctas, 256, 0, cu_stream>>>(
        logits_h, emb_h, head_bf16, desc->prev_or_anchor_tokens,
        desc->draft_out, ctrl, prev_tok, ws_val, ws_idx, peers, num_seqs,
        desc->block_size, desc->local_vocab, desc->full_vocab,
        desc->vocab_start, num_ctas);
  } else if (num_seqs <= 8) {
    v41_markov_5step_persistent_kernel<8><<<num_ctas, 256, 0, cu_stream>>>(
        logits_h, emb_h, head_bf16, desc->prev_or_anchor_tokens,
        desc->draft_out, ctrl, prev_tok, ws_val, ws_idx, peers, num_seqs,
        desc->block_size, desc->local_vocab, desc->full_vocab,
        desc->vocab_start, num_ctas);
  } else {
    v41_markov_5step_persistent_kernel<0><<<num_ctas, 256, 0, cu_stream>>>(
        logits_h, emb_h, head_bf16, desc->prev_or_anchor_tokens,
        desc->draft_out, ctrl, prev_tok, ws_val, ws_idx, peers, num_seqs,
        desc->block_size, desc->local_vocab, desc->full_vocab,
        desc->vocab_start, num_ctas);
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_spec_markov_multi_step_bf16");
}
