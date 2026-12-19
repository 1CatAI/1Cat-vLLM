// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 SM70 Fused Sigmoid+Bias Top-K Router & Route Planners
// for LatentMoE (M <= 6 ultra-low-latency 4-warp/tok + M <= 32 1-warp/tok
// mid-batch single-CTA planner). Zero Torch/Python/getenv, lmem == 0B.
#pragma once

#include "moe_fused_common.cuh"

namespace onecat::sm70::moe_detail {

// Shared 1-warp zero-barrier first-occurrence route planner for S <= 64:
// uses SM70 hardware `__match_any_sync` and warp ballots/shuffles.
template <bool SrcSmem>
static __device__ __forceinline__ void route_plan_small_warp(
    const int32_t* ids_src, int32_t* __restrict__ perm,
    int32_t* __restrict__ gids, int32_t* __restrict__ goff, int S, int E,
    int ngroups_max, int lane) {
  const uint32_t lt_mask = (1u << lane) - 1u;

  int32_t e0 = -1;
  if (lane < S) {
    const int32_t e = SrcSmem ? ids_src[lane] : __ldg(ids_src + lane);
    e0 = (e >= 0 && e < E) ? e : -1;
  }
  int32_t e1 = -1;
  const int S2 = (S > 32) ? (S - 32) : 0;
  if (lane < S2) {
    const int32_t e = SrcSmem ? ids_src[32 + lane] : __ldg(ids_src + 32 + lane);
    e1 = (e >= 0 && e < E) ? e : -1;
  }

  const uint32_t valid0 = __ballot_sync(0xFFFFFFFFu, e0 >= 0);
  const uint32_t valid1 = __ballot_sync(0xFFFFFFFFu, e1 >= 0);
  const uint32_t m00 = __match_any_sync(0xFFFFFFFFu, e0) & valid0;
  const uint32_t m11 = __match_any_sync(0xFFFFFFFFu, e1) & valid1;

  uint32_t m01 = 0u;
  uint32_t m10 = 0u;
#pragma unroll 1
  for (int j = 0; j < S2; ++j) {
    const int32_t ej = __shfl_sync(0xFFFFFFFFu, e1, j);
    const bool hit = (ej >= 0) && (e0 == ej);
    const uint32_t hit0 = __ballot_sync(0xFFFFFFFFu, hit);
    if (hit) m01 |= (1u << j);
    if (lane == j) m10 = hit0;
  }

  const int first0 = (e0 >= 0) ? (__ffs(m00) - 1) : 0;
  const bool is_head0 = (e0 >= 0) && (first0 == lane);
  const int cnt0 = is_head0 ? (__popc(m00) + __popc(m01)) : 0;
  const int rank0 = __popc(m00 & lt_mask);

  const int first1_in_0 = (m10 != 0u) ? (__ffs(m10) - 1) : 0;
  const int first1_in_1 = (e1 >= 0) ? (__ffs(m11) - 1) : 0;
  const bool is_head1 = (e1 >= 0) && (m10 == 0u) && (first1_in_1 == lane);
  const int cnt1 = is_head1 ? __popc(m11) : 0;
  const int rank1 = __popc(m10) + __popc(m11 & lt_mask);

  int c0_inc = cnt0;
  int c1_inc = cnt1;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int n0 = __shfl_up_sync(0xFFFFFFFFu, c0_inc, off);
    const int n1 = __shfl_up_sync(0xFFFFFFFFu, c1_inc, off);
    if (lane >= off) {
      c0_inc += n0;
      c1_inc += n1;
    }
  }
  const int c0_exc = c0_inc - cnt0;
  const int c1_exc = c1_inc - cnt1;
  const int tot0 = __shfl_sync(0xFFFFFFFFu, c0_inc, 31);
  const int tot1 = __shfl_sync(0xFFFFFFFFu, c1_inc, 31);
  const int tot_pos = tot0 + tot1;

  const uint32_t heads0 = __ballot_sync(0xFFFFFFFFu, is_head0);
  const uint32_t heads1 = __ballot_sync(0xFFFFFFFFu, is_head1);
  const int ng0 = __popc(heads0);
  const int tot_ng = ng0 + __popc(heads1);

  const int base0 = __shfl_sync(0xFFFFFFFFu, c0_exc, first0);
  const int b1_from_0 = __shfl_sync(0xFFFFFFFFu, c0_exc, first1_in_0);
  const int b1_from_1 = __shfl_sync(0xFFFFFFFFu, c1_exc, first1_in_1);
  const int base1 = (m10 != 0u) ? b1_from_0 : (tot0 + b1_from_1);

  if (e0 >= 0) {
    perm[base0 + rank0] = lane;
    if (is_head0) {
      const int g = __popc(heads0 & lt_mask);
      gids[g] = e0;
      goff[g] = base0;
    }
  }
  if (e1 >= 0) {
    perm[base1 + rank1] = 32 + lane;
    if (is_head1) {
      const int g = ng0 + __popc(heads1 & lt_mask);
      gids[g] = e1;
      goff[g] = base1;
    }
  }
  for (int g = tot_ng + lane; g <= ngroups_max; g += 32) {
    goff[g] = tot_pos;
    if (g < ngroups_max) gids[g] = 0;
  }
}

static __device__ __forceinline__ uint64_t router_shfl_u64(uint64_t v,
                                                           int mask) {
  const uint32_t lo =
      __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(v), mask);
  const uint32_t hi =
      __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(v >> 32), mask);
  return (static_cast<uint64_t>(hi) << 32) | lo;
}

static __device__ __forceinline__ uint64_t router_pack_key(
    const float* __restrict__ lrow, const float* __restrict__ router_biases,
    bool has_b, int e, int E) {
  if (e >= E) return 0ull;
  const float lg = __ldg(lrow + e);
  const float b = has_b ? __ldg(router_biases + e) : 0.0f;
  float key = (1.0f / (1.0f + expf(-lg))) + b;
  if (isnan(key)) {
    key = INFINITY;
  } else if (key == 0.0f) {
    key = 0.0f;
  }
  const uint32_t u = __float_as_uint(key);
  const uint32_t ord = (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
  return (static_cast<uint64_t>(ord) << 32) |
         (0xFFFFFFFFu - static_cast<uint32_t>(e));
}

__global__ __launch_bounds__(32, 1) void moe_latent_route_plan_small_kernel(
    const int32_t* __restrict__ expert_ids, int32_t* __restrict__ perm,
    int32_t* __restrict__ gids, int32_t* __restrict__ goff, int S, int E,
    int ngroups_max) {
  route_plan_small_warp<false>(expert_ids, perm, gids, goff, S, E, ngroups_max,
                               static_cast<int>(threadIdx.x));
}

// Fused 1-CTA 4-warp/token (128t/tok) 1-stage ping-pong Sigmoid+Bias Top-K +
// Route Planner (M <= 6, S = M*top_k <= 64, E <= 512, top_k <= 16): bit-exact.
__global__ __launch_bounds__(768, 1) void moe_latent_sigmoid_topk_plan_kernel(
    const float* __restrict__ logits_fp32,
    const float* __restrict__ router_biases, int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights, int32_t* __restrict__ perm,
    int32_t* __restrict__ gids, int32_t* __restrict__ goff, int M, int E,
    int top_k, int ngroups_max, float routed_scale) {
  __shared__ uint64_t s_wmax[2][6][4];
  __shared__ int32_t s_ids[64];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tok = warp >> 2;
  const int tw = warp & 3;
  const int local_tid = (tw << 5) | lane;

  uint64_t p0 = 0ull, p1 = 0ull, p2 = 0ull, p3 = 0ull;
  if (tok < M) {
    const float* lrow = logits_fp32 + static_cast<size_t>(tok) * E;
    const bool has_b = (router_biases != nullptr);
    p0 = router_pack_key(lrow, router_biases, has_b, local_tid, E);
    p1 = router_pack_key(lrow, router_biases, has_b, local_tid + 128, E);
    p2 = router_pack_key(lrow, router_biases, has_b, local_tid + 256, E);
    p3 = router_pack_key(lrow, router_biases, has_b, local_tid + 384, E);
  }

#pragma unroll 1
  for (int step = 0; step < top_k; ++step) {
    const int buf = step & 1;
    uint64_t v = (p0 > p1) ? p0 : p1;
    const uint64_t v23 = (p2 > p3) ? p2 : p3;
    if (v23 > v) v = v23;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const uint64_t o = router_shfl_u64(v, mask);
      if (o > v) v = o;
    }
    if (tok < M && lane == 0) s_wmax[buf][tok][tw] = v;
    __syncthreads();
    if (tok < M) {
      uint64_t best = s_wmax[buf][tok][lane & 3];
      const uint64_t b2 = router_shfl_u64(best, 2);
      if (b2 > best) best = b2;
      const uint64_t b1 = router_shfl_u64(best, 1);
      if (b1 > best) best = b1;
      if (p0 == best) p0 = 0ull;
      else if (p1 == best) p1 = 0ull;
      else if (p2 == best) p2 = 0ull;
      else if (p3 == best) p3 = 0ull;
      if (local_tid == 0) {
        s_ids[tok * top_k + step] = static_cast<int32_t>(
            0xFFFFFFFFu - static_cast<uint32_t>(best & 0xFFFFFFFFull));
      }
    }
  }
  __syncthreads();

  if (tok < M && tw == 0) {
    const float* lrow = logits_fp32 + static_cast<size_t>(tok) * E;
    const int32_t eid = (lane < top_k) ? s_ids[tok * top_k + lane] : 0;
    const float sc =
        (lane < top_k) ? (1.0f / (1.0f + expf(-__ldg(lrow + eid)))) : 0.0f;
    float w_sum = sc;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      w_sum += __shfl_xor_sync(0xFFFFFFFFu, w_sum, mask);
    }
    if (lane < top_k) {
      const size_t ooff = static_cast<size_t>(tok) * top_k + lane;
      out_ids[ooff] = eid;
      out_weights[ooff] = (w_sum > 0.0f) ? ((sc / w_sum) * routed_scale) : 0.0f;
    }
  }
  if (warp == 0) {
    route_plan_small_warp<true>(s_ids, perm, gids, goff, M * top_k, E,
                                ngroups_max, lane);
  }
}

// Fused 1-CTA 1-warp/token (512t = 16 warps) Sigmoid+Bias Top-K + 512-thread
// SMEM Route Planner for concurrent decode/verify (M <= 64, S <= 640, E <= 512,
// top_k <= 16). Zero __syncthreads() in top-K loop, explicit scalar keys ->
// regs <= 80, lmem == 0B, SMEM = 6.6 KiB.
__global__ __launch_bounds__(512, 1) void moe_latent_sigmoid_topk_plan_mid_kernel(
    const float* __restrict__ logits_fp32,
    const float* __restrict__ router_biases, int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights, int32_t* __restrict__ perm,
    int32_t* __restrict__ gids, int32_t* __restrict__ goff, int M, int E,
    int top_k, int ngroups_max, float routed_scale) {
  __shared__ int32_t s_ids[640];
  __shared__ int32_t s_cnt[512];
  __shared__ int32_t s_cur[512];
  __shared__ int32_t s_w_act[16];
  __shared__ int32_t s_w_cnt[16];
  __shared__ int32_t s_tot_ng;
  __shared__ int32_t s_tot_pos;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const bool has_b = (router_biases != nullptr);

  auto max2 = [](uint64_t a, uint64_t b) -> uint64_t {
    return (a > b) ? a : b;
  };

  for (int tok = warp; tok < M; tok += 16) {
    const float* lrow = logits_fp32 + static_cast<size_t>(tok) * E;
    uint64_t p0 = router_pack_key(lrow, router_biases, has_b, lane + 0, E);
    uint64_t p1 = router_pack_key(lrow, router_biases, has_b, lane + 32, E);
    uint64_t p2 = router_pack_key(lrow, router_biases, has_b, lane + 64, E);
    uint64_t p3 = router_pack_key(lrow, router_biases, has_b, lane + 96, E);
    uint64_t p4 = router_pack_key(lrow, router_biases, has_b, lane + 128, E);
    uint64_t p5 = router_pack_key(lrow, router_biases, has_b, lane + 160, E);
    uint64_t p6 = router_pack_key(lrow, router_biases, has_b, lane + 192, E);
    uint64_t p7 = router_pack_key(lrow, router_biases, has_b, lane + 224, E);
    uint64_t p8 = router_pack_key(lrow, router_biases, has_b, lane + 256, E);
    uint64_t p9 = router_pack_key(lrow, router_biases, has_b, lane + 288, E);
    uint64_t p10 = router_pack_key(lrow, router_biases, has_b, lane + 320, E);
    uint64_t p11 = router_pack_key(lrow, router_biases, has_b, lane + 352, E);
    uint64_t p12 = router_pack_key(lrow, router_biases, has_b, lane + 384, E);
    uint64_t p13 = router_pack_key(lrow, router_biases, has_b, lane + 416, E);
    uint64_t p14 = router_pack_key(lrow, router_biases, has_b, lane + 448, E);
    uint64_t p15 = router_pack_key(lrow, router_biases, has_b, lane + 480, E);

#pragma unroll 1
    for (int step = 0; step < top_k; ++step) {
      uint64_t v = max2(max2(max2(p0, p1), max2(p2, p3)),
                        max2(max2(p4, p5), max2(p6, p7)));
      const uint64_t vh = max2(max2(max2(p8, p9), max2(p10, p11)),
                               max2(max2(p12, p13), max2(p14, p15)));
      v = max2(v, vh);
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        const uint64_t o = router_shfl_u64(v, mask);
        if (o > v) v = o;
      }
      if (p0 == v) p0 = 0ull;
      else if (p1 == v) p1 = 0ull;
      else if (p2 == v) p2 = 0ull;
      else if (p3 == v) p3 = 0ull;
      else if (p4 == v) p4 = 0ull;
      else if (p5 == v) p5 = 0ull;
      else if (p6 == v) p6 = 0ull;
      else if (p7 == v) p7 = 0ull;
      else if (p8 == v) p8 = 0ull;
      else if (p9 == v) p9 = 0ull;
      else if (p10 == v) p10 = 0ull;
      else if (p11 == v) p11 = 0ull;
      else if (p12 == v) p12 = 0ull;
      else if (p13 == v) p13 = 0ull;
      else if (p14 == v) p14 = 0ull;
      else if (p15 == v) p15 = 0ull;
      if (lane == 0) {
        s_ids[tok * top_k + step] = static_cast<int32_t>(
            0xFFFFFFFFu - static_cast<uint32_t>(v & 0xFFFFFFFFull));
      }
    }
    __syncwarp(0xFFFFFFFFu);

    const int32_t eid = (lane < top_k) ? s_ids[tok * top_k + lane] : 0;
    const float sc =
        (lane < top_k) ? (1.0f / (1.0f + expf(-__ldg(lrow + eid)))) : 0.0f;
    float w_sum = sc;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      w_sum += __shfl_xor_sync(0xFFFFFFFFu, w_sum, mask);
    }
    if (lane < top_k) {
      const size_t ooff = static_cast<size_t>(tok) * top_k + lane;
      out_ids[ooff] = eid;
      out_weights[ooff] = (w_sum > 0.0f) ? ((sc / w_sum) * routed_scale) : 0.0f;
    }
  }

  s_cnt[tid] = 0;
  __syncthreads();

  const int S = M * top_k;
  for (int idx = tid; idx < S; idx += 512) {
    const int32_t e = s_ids[idx];
    if (e >= 0 && e < E) {
      atomicAdd(&s_cnt[e], 1);
    }
  }
  __syncthreads();

  const int c = (tid < E) ? s_cnt[tid] : 0;
  const int act = (c > 0) ? 1 : 0;
  int a_inc = act;
  int c_inc = c;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int na = __shfl_up_sync(0xFFFFFFFFu, a_inc, off);
    const int nc = __shfl_up_sync(0xFFFFFFFFu, c_inc, off);
    if (lane >= off) {
      a_inc += na;
      c_inc += nc;
    }
  }
  if (lane == 31) {
    s_w_act[warp] = a_inc;
    s_w_cnt[warp] = c_inc;
  }
  __syncthreads();

  if (warp == 0) {
    const int wa = (lane < 16) ? s_w_act[lane] : 0;
    const int wc = (lane < 16) ? s_w_cnt[lane] : 0;
    int wa_inc = wa;
    int wc_inc = wc;
#pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
      const int na = __shfl_up_sync(0xFFFFFFFFu, wa_inc, off);
      const int nc = __shfl_up_sync(0xFFFFFFFFu, wc_inc, off);
      if (lane >= off) {
        wa_inc += na;
        wc_inc += nc;
      }
    }
    if (lane < 16) {
      s_w_act[lane] = wa_inc - wa;
      s_w_cnt[lane] = wc_inc - wc;
    }
    if (lane == 15) {
      s_tot_ng = wa_inc;
      s_tot_pos = wc_inc;
    }
  }
  __syncthreads();

  if (tid < E) {
    const int p_exc = s_w_cnt[warp] + c_inc - c;
    s_cur[tid] = p_exc;
    if (act) {
      const int g_exc = s_w_act[warp] + a_inc - act;
      gids[g_exc] = tid;
      goff[g_exc] = p_exc;
    }
  }
  for (int g = s_tot_ng + tid; g <= ngroups_max; g += 512) {
    goff[g] = s_tot_pos;
    if (g < ngroups_max) gids[g] = 0;
  }
  __syncthreads();

  for (int idx = tid; idx < S; idx += 512) {
    const int32_t e = s_ids[idx];
    if (e >= 0 && e < E) {
      const int pos = atomicAdd(&s_cur[e], 1);
      perm[pos] = idx;
    }
  }
}

}  // namespace onecat::sm70::moe_detail
