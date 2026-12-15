// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 MoE Top-K Router & Single-Launch Fused
// Router + SharedUp + RoutePlan (E=256, H=2048, topk=8, I_sh in {128,256,512},
// M=1..512) SM70 Kernels.
// Absorbed from proven v1.6.1 csrc/sm70_turbomind/ops/sm70_router.cuh &
// qwen38_gdn_input_batch_sm70.cu.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "../common/sm70_common.cuh"

#include <algorithm>
#include <cstdint>

namespace {

using onecat::sm70::block_reduce_max;
using onecat::sm70::block_reduce_sum;
using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::sigmoid_f32;

#define ROUTER_MMA_8N8K4(C, A0, A1, B0, B1)                         \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

// ============================================================================
// 1. Generic Top-K Router + Fast E=256 K=8 Warp-Knockout Softmax Path
// ============================================================================

__device__ __forceinline__ unsigned rsp_key(half h, int id) {
  unsigned b = __half_as_ushort(h);
  if ((b & 0x7fffu) == 0u) b = 0u;
  unsigned ordered = (b & 0x8000u) ? (~b & 0xffffu) : (b ^ 0x8000u);
  return (ordered << 9) | static_cast<unsigned>(511 - id);
}

__device__ __forceinline__ float rsp_unpack(unsigned packed) {
  const unsigned ordered = packed >> 9;
  return __half2float(__ushort_as_half(
      (ordered & 0x8000u) ? (ordered ^ 0x8000u) : (~ordered & 0xffffu)));
}

__device__ __forceinline__ unsigned rsp_warp_max(unsigned value) {
#pragma unroll
  for (int d = 16; d; d >>= 1)
    value = max(value, __shfl_xor_sync(0xffffffffu, value, d));
  return value;
}

__device__ __forceinline__ float rsp_warp_sum(float value) {
#pragma unroll
  for (int d = 16; d; d >>= 1) value += __shfl_xor_sync(0xffffffffu, value, d);
  return value;
}

__device__ __forceinline__ void rsp_cswap_desc(unsigned& a, unsigned& b) {
  const unsigned hi = max(a, b);
  const unsigned lo = min(a, b);
  a = hi;
  b = lo;
}

__device__ __forceinline__ uint4 rsp_ldcg_u4(const void* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ int rsp_atom_add_acq_rel(int* p, int v) {
  int r;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;"
               : "=r"(r)
               : "l"(p), "r"(v)
               : "memory");
  return r;
}

__device__ __forceinline__ void rsp_mma_k16(float acc[8], uint4 a, uint4 b,
                                            uint4 lo, uint4 hi) {
  ROUTER_MMA_8N8K4(acc, a.x, a.y, lo.x, lo.y);
  ROUTER_MMA_8N8K4(acc, a.z, a.w, lo.z, lo.w);
  ROUTER_MMA_8N8K4(acc, b.x, b.y, hi.x, hi.y);
  ROUTER_MMA_8N8K4(acc, b.z, b.w, hi.z, hi.w);
}

// Exact warp-level E=256 K=8 FP16 ballot-insert Top-8 + softmax. Returns false
// if row contains NaN/+Inf or all -Inf; otherwise populates out_eid & out_w for
// lane < 8.
__device__ __forceinline__ bool rsp_warp_top8_softmax(const half* h8, int lane,
                                                      int& out_eid,
                                                      float& out_w) {
  const int base_id = lane * 8;
  unsigned bad = 0u;
  auto mk = [&](half h, int id) -> unsigned {
    const unsigned bb = __half_as_ushort(h);
    if (((bb & 0x7fffu) > 0x7c00u) || (bb == 0x7c00u)) bad = 0x80000000u;
    return rsp_key(h, id);
  };
  const unsigned k0 = mk(h8[0], base_id + 0), k1 = mk(h8[1], base_id + 1);
  const unsigned k2 = mk(h8[2], base_id + 2), k3 = mk(h8[3], base_id + 3);
  const unsigned k4 = mk(h8[4], base_id + 4), k5 = mk(h8[5], base_id + 5);
  const unsigned k6 = mk(h8[6], base_id + 6), k7 = mk(h8[7], base_id + 7);
  const unsigned a0 = max(k0, k1), b0 = min(k0, k1);
  const unsigned a1 = max(k2, k3), b1 = min(k2, k3);
  const unsigned a2 = max(k4, k5), b2 = min(k4, k5);
  const unsigned a3 = max(k6, k7), b3 = min(k6, k7);
  const unsigned c0 = max(a0, a1), d0 = min(a0, a1);
  const unsigned c1 = max(a2, a3), d1 = min(a2, a3);
  unsigned v = max(c0, c1) | bad;
  unsigned rem_max =
      max(max(min(c0, c1), max(d0, d1)), max(max(b0, b1), max(b2, b3)));

  // Fast 14-shuffle Top-8 of 32 lanes (4x8 bitonic -> 2x8 max-merge -> top-8).
  { unsigned o = __shfl_xor_sync(0xffffffffu, v, 1); bool hi = (((lane & 1) == 0) != ((lane & 2) != 0)); v = hi ? max(v, o) : min(v, o); }
  { unsigned o = __shfl_xor_sync(0xffffffffu, v, 2); bool hi = (((lane & 2) == 0) != ((lane & 4) != 0)); v = hi ? max(v, o) : min(v, o); }
  { unsigned o = __shfl_xor_sync(0xffffffffu, v, 1); bool hi = (((lane & 1) == 0) != ((lane & 4) != 0)); v = hi ? max(v, o) : min(v, o); }
  { unsigned o = __shfl_xor_sync(0xffffffffu, v, 4); bool hi = (((lane & 4) == 0) != ((lane & 8) != 0)); v = hi ? max(v, o) : min(v, o); }
  { unsigned o = __shfl_xor_sync(0xffffffffu, v, 2); bool hi = (((lane & 2) == 0) != ((lane & 8) != 0)); v = hi ? max(v, o) : min(v, o); }
  { unsigned o = __shfl_xor_sync(0xffffffffu, v, 1); bool hi = (((lane & 1) == 0) != ((lane & 8) != 0)); v = hi ? max(v, o) : min(v, o); }
  { unsigned o = __shfl_xor_sync(0xffffffffu, v, 8); v = max(v, o); }
  { unsigned o = __shfl_xor_sync(0xffffffffu, v, 4); bool hi = (((lane & 4) == 0) != ((lane & 16) != 0)); v = hi ? max(v, o) : min(v, o); }
  { unsigned o = __shfl_xor_sync(0xffffffffu, v, 2); bool hi = (((lane & 2) == 0) != ((lane & 16) != 0)); v = hi ? max(v, o) : min(v, o); }
  { unsigned o = __shfl_xor_sync(0xffffffffu, v, 1); bool hi = (((lane & 1) == 0) != ((lane & 16) != 0)); v = hi ? max(v, o) : min(v, o); }
  { unsigned o = __shfl_xor_sync(0xffffffffu, v, 16); v = max(v, o); }
  { unsigned o = __shfl_xor_sync(0xffffffffu, v, 4); v = ((lane & 4) == 0) ? max(v, o) : min(v, o); }
  { unsigned o = __shfl_xor_sync(0xffffffffu, v, 2); v = ((lane & 2) == 0) ? max(v, o) : min(v, o); }
  { unsigned o = __shfl_xor_sync(0xffffffffu, v, 1); v = ((lane & 1) == 0) ? max(v, o) : min(v, o); }
  unsigned my_top = v;

  const unsigned top0 = __shfl_sync(0xffffffffu, my_top, 0);
  const bool row_invalid =
      ((top0 & 0x80000000u) != 0u) || ((top0 >> 9) == 0x03ffu);
  if (__builtin_expect(row_invalid, 0)) return false;

  // Direct ballot insertion: inserting any candidate > thresh keeps lanes 0..7
  // sorted descending without a 5-shuffle warp-max per iteration.
  unsigned thresh = __shfl_sync(0xffffffffu, my_top, 7);
  uint32_t bm = __ballot_sync(0xffffffffu, rem_max > thresh);
  while (bm != 0u) {
    const int src = __ffs(bm) - 1;
    const unsigned cand = __shfl_sync(0xffffffffu, rem_max, src);
    const unsigned prev = __shfl_up_sync(0xffffffffu, my_top, 1);
    if (lane < 8 && cand > my_top) {
      my_top = (lane == 0 || cand <= prev) ? cand : prev;
    }
    thresh = __shfl_sync(0xffffffffu, my_top, 7);
    if (lane == src) {
      unsigned best = 0u;
      if (k0 < cand && k0 > best) best = k0;
      if (k1 < cand && k1 > best) best = k1;
      if (k2 < cand && k2 > best) best = k2;
      if (k3 < cand && k3 > best) best = k3;
      if (k4 < cand && k4 > best) best = k4;
      if (k5 < cand && k5 > best) best = k5;
      if (k6 < cand && k6 > best) best = k6;
      if (k7 < cand && k7 > best) best = k7;
      rem_max = best;
    }
    bm = __ballot_sync(0xffffffffu, rem_max > thresh);
  }
  const float largest = rsp_unpack(top0);
  float exponential = 0.0f;
  if (lane < 8) {
    const float scaled = (rsp_unpack(my_top) - largest) * 1.4426950408889634f;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(exponential) : "f"(scaled));
  }
  float den = exponential;
  den += __shfl_xor_sync(0xffffffffu, den, 1);
  den += __shfl_xor_sync(0xffffffffu, den, 2);
  den += __shfl_xor_sync(0xffffffffu, den, 4);
  if (lane < 8) {
    asm("div.full.f32 %0, %1, %2;" : "=f"(out_w) : "f"(exponential), "f"(den));
    out_eid = 511 - static_cast<int>(my_top & 511u);
  }
  return true;
}

// Fast 1-warp-per-token E=256 K=8 FP16 softmax top-k router (zero SMEM,
// 8 tokens/CTA -> 8x-12x faster than generic iterative 4-warp router!).
__global__ __launch_bounds__(256, 4) void moe_router_e256_k8_fp16_fast_kernel(
    const half* __restrict__ logits, int32_t* __restrict__ out_expert_ids,
    float* __restrict__ out_expert_weights, int num_tokens,
    float routed_scaling_factor) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  if (row >= num_tokens) return;

  const uint4 raw8 = __ldg(reinterpret_cast<const uint4*>(
      logits + static_cast<size_t>(row) * 256 + lane * 8));
  int eid = lane;
  float norm_w = 0.0f;
  const bool ok =
      rsp_warp_top8_softmax(reinterpret_cast<const half*>(&raw8), lane, eid, norm_w);
  if (lane < 8) {
    out_expert_ids[static_cast<size_t>(row) * 8 + lane] = ok ? eid : lane;
    out_expert_weights[static_cast<size_t>(row) * 8 + lane] =
        ok ? (norm_w * routed_scaling_factor) : 0.0f;
  }
}

template <bool LogitsFp32>
__device__ __forceinline__ float load_logit(const void* logits, size_t idx) {
  if constexpr (LogitsFp32) {
    return static_cast<const float*>(logits)[idx];
  } else {
    return __half2float(static_cast<const half*>(logits)[idx]);
  }
}

template <int ScoringFunc, bool LogitsFp32>
__global__ __launch_bounds__(128, 4) void moe_router_topk_sm70_kernel(
    const void* __restrict__ logits, const float* __restrict__ e_score_bias,
    int32_t* __restrict__ out_expert_ids,
    float* __restrict__ out_expert_weights, int num_tokens, int num_experts,
    int top_k, bool norm_topk_prob, float routed_scaling_factor) {
  const int tok = blockIdx.x;
  if (tok >= num_tokens) {
    return;
  }

  extern __shared__ float dyn_smem[];
  float* s_scores = dyn_smem;
  float* s_choice = dyn_smem + num_experts;
  float* s_topk_w = dyn_smem + 2 * num_experts;

  __shared__ float s_red[4];
  __shared__ int32_t s_red_idx[4];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const size_t row_off = static_cast<size_t>(tok) * num_experts;

  if constexpr (ScoringFunc == 0) {
    float local_max = -INFINITY;
    for (int e = tid; e < num_experts; e += 128) {
      local_max = fmaxf(local_max, load_logit<LogitsFp32>(logits, row_off + e));
    }
    const float max_val = block_reduce_max<4>(local_max, s_red);

    float local_sum = 0.0f;
    for (int e = tid; e < num_experts; e += 128) {
      const float x = load_logit<LogitsFp32>(logits, row_off + e);
      const float ex =
          isfinite(max_val)
              ? (isnan(x) ? 0.0f : expf(x - max_val))
              : ((max_val > 0.0f && isinf(x) && x > 0.0f) ? 1.0f : 0.0f);
      s_scores[e] = ex;
      local_sum += ex;
    }
    const float sum_exp = block_reduce_sum<4>(local_sum, s_red);
    const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;

    for (int e = tid; e < num_experts; e += 128) {
      const float sc = s_scores[e] * inv_sum;
      const float bias =
          (e_score_bias != nullptr) ? __ldg(e_score_bias + e) : 0.0f;
      s_scores[e] = sc;
      s_choice[e] = sc + bias;
    }
  } else if constexpr (ScoringFunc == 1) {
    for (int e = tid; e < num_experts; e += 128) {
      const float x = load_logit<LogitsFp32>(logits, row_off + e);
      const float sc = sigmoid_f32(x);
      const float bias =
          (e_score_bias != nullptr) ? __ldg(e_score_bias + e) : 0.0f;
      s_scores[e] = sc;
      s_choice[e] = sc + bias;
    }
  } else {
    for (int e = tid; e < num_experts; e += 128) {
      const float x = load_logit<LogitsFp32>(logits, row_off + e);
      const float sp = (x > 20.0f) ? x : log1pf(expf(x));
      const float sc = sqrtf(fmaxf(sp, 0.0f));
      const float bias =
          (e_score_bias != nullptr) ? __ldg(e_score_bias + e) : 0.0f;
      s_scores[e] = sc;
      s_choice[e] = sc + bias;
    }
  }
  __syncthreads();

  const size_t out_off = static_cast<size_t>(tok) * top_k;
  for (int k_idx = 0; k_idx < top_k; ++k_idx) {
    float best_v = -INFINITY;
    int32_t best_e = num_experts;

    for (int e = tid; e < num_experts; e += 128) {
      const float v = s_choice[e];
      if (v > best_v || (v == best_v && e < best_e)) {
        best_v = v;
        best_e = e;
      }
    }

#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, mask);
      const int32_t oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, mask);
      if (ov > best_v || (ov == best_v && oe < best_e)) {
        best_v = ov;
        best_e = oe;
      }
    }

    if (lane == 0) {
      s_red[warp] = best_v;
      s_red_idx[warp] = best_e;
    }
    __syncthreads();

    if (tid == 0) {
      float win_v = s_red[0];
      int32_t win_e = s_red_idx[0];
#pragma unroll
      for (int w = 1; w < 4; ++w) {
        const float cv = s_red[w];
        const int32_t ce = s_red_idx[w];
        if (cv > win_v || (cv == win_v && ce < win_e)) {
          win_v = cv;
          win_e = ce;
        }
      }
      if (win_e < 0 || win_e >= num_experts) {
        win_e = 0;
      }
      out_expert_ids[out_off + k_idx] = win_e;
      s_topk_w[k_idx] = s_scores[win_e];
      s_choice[win_e] = -INFINITY;
    }
    __syncthreads();
  }

  if (tid == 0) {
    float scale = routed_scaling_factor;
    if (norm_topk_prob) {
      float sum_w = 0.0f;
      for (int i = 0; i < top_k; ++i) {
        sum_w += s_topk_w[i];
      }
      const float denom = fmaxf(sum_w, 1e-20f);
      scale /= denom;
    }
    s_red[0] = scale;
  }
  __syncthreads();

  const float final_scale = s_red[0];
  for (int i = tid; i < top_k; i += 128) {
    out_expert_weights[out_off + i] = s_topk_w[i] * final_scale;
  }
}

template <int ScoringFunc, bool LogitsFp32>
OnecatStatus launch_router_kernel(const OnecatMoeRouterDesc* desc,
                                  size_t smem_bytes, cudaStream_t stream) {
  if (smem_bytes > 48u * 1024u) {
    const cudaError_t attr_err = cudaFuncSetAttribute(
        moe_router_topk_sm70_kernel<ScoringFunc, LogitsFp32>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem_bytes));
    if (attr_err != cudaSuccess) {
      return onecat::detail::check_cuda(attr_err,
                                        "moe_router_topk cudaFuncSetAttribute");
    }
  }
  moe_router_topk_sm70_kernel<ScoringFunc, LogitsFp32>
      <<<desc->num_tokens, 128, smem_bytes, stream>>>(
          desc->logits, static_cast<const float*>(desc->e_score_bias),
          desc->out_expert_ids, desc->out_expert_weights, desc->num_tokens,
          desc->num_experts, desc->top_k, desc->norm_topk_prob,
          desc->routed_scaling_factor);
  return check_kernel_launch("moe_router_topk_sm70_kernel");
}

// ============================================================================
// 2. Weight Prepackers for Single-Launch Fused Router + SharedUp (E=256, H=2048)
// ============================================================================

// Packs row-major router weight [256, 2048] FP16 into coalesced HMMA order:
//   dst_u4[(col_tile * 32 + g) * 64 + hi * 32 + q_split * 8 + r]
// where row = col_tile * 8 + r, k = q_split * 512 + g * 16 + hi * 8 + (0..7).
// Packs row-major shared_gate_up [256, 2048] FP16 into coalesced HMMA order:
//   dst_u4[(tile * 128 + g) * 64 + hi * 32 + col]
// where row = tile * 32 + col, k = g * 16 + hi * 8 + (0..7).
// Because the 32-row tile layout is chunk-independent across 256-row slices,
// larger shared_inter in {256, 512} packs via 2 or 4 sequential 256-row calls.
__global__ __launch_bounds__(256, 4) void skinny_moe_router_pack_fp16_kernel(
    const uint4* __restrict__ src_rw, uint4* __restrict__ dst_rw,
    const uint4* __restrict__ src_sw, uint4* __restrict__ dst_sw) {
  constexpr int kTotalU4 = 256 * (2048 / 8);  // 65,536 uint4s each
  const int tid = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int stride = static_cast<int>(gridDim.x) * blockDim.x;
  for (int idx = tid; idx < kTotalU4; idx += stride) {
    // 1. Router weight pack
    {
      const int r = idx & 7;
      const int q_split = (idx >> 3) & 3;
      const int hi = (idx >> 5) & 1;
      const int g = (idx >> 6) & 31;
      const int col_tile = idx >> 11;  // 0..31
      const int row = (col_tile << 3) + r;
      const int k_u4 = (q_split << 6) + (g << 1) + hi;  // 0..255
      dst_rw[idx] = __ldg(src_rw + row * 256 + k_u4);
    }
    // 2. Shared gate_up weight pack
    {
      const int col = idx & 31;
      const int hi = (idx >> 5) & 1;
      const int g = (idx >> 6) & 127;
      const int tile = idx >> 13;  // 0..7
      const int row = (tile << 5) + col;
      const int k_u4 = (g << 1) + hi;  // 0..255
      dst_sw[idx] = __ldg(src_sw + row * 256 + k_u4);
    }
  }
}

// ============================================================================
// 3. Single-Launch Fused Router + SharedUp + Top8 Softmax + RoutePlan (E=256)
// ============================================================================

__device__ __align__(128) float4 g_rsp_r4_part[2][2][8][32];
__device__ __align__(128) int g_rsp_done_counter = 0;
__device__ __align__(128) int g_rsp_m16_done_counter = 0;

// (64 + kInter/8)-CTA 1-counter split-K=2 router + fused Gate/Up shared_up +
// exact ballot-insert Top-8 + CSR plan kernel (1 <= M <= 8, H=2048, E=256,
// topk=8, kInter in {128, 256, 512}). 64 router CTAs (16 KiB/CTA) + 16 fused
// shared_up CTAs (kInter=128) = 80 CTAs (exact 1 CTA/SM on V100, zero SU fence).
template <int kInter>
__global__ __launch_bounds__(256, 4) void skinny_moe_router_80cta_m8_kernel(
    const half* __restrict__ x, const half* __restrict__ rw,
    const half* __restrict__ sw, half* __restrict__ router_out,
    half* __restrict__ shared_out, float* __restrict__ weights,
    int* __restrict__ perm, int* __restrict__ gids, int* __restrict__ goff,
    int m) {
  constexpr int K = 2048;
  constexpr int HALF_TILES = kInter / 32;
  constexpr int ROUTER_N = 256;
  constexpr int kGroups = 128;
  constexpr int kSplitGroups = 16;
  constexpr int kQuadGroups = 4;
  constexpr int kQuadK = 512;
  constexpr int kRQuadGroups = 32;

  __shared__ __align__(16) union {
    struct {
      float g[8][8][8];  // 2048 B
      float u[8][8][8];  // 2048 B
    } gemm;
    struct {
      int offsets[256];  // 0..1023 B
      int ids[64];       // 1024..1279 B
      int warp_cnt[8];   // 1280..1311 B
      int warp_grp[8];   // 1312..1343 B
      int pad[176];      // 1344..2047 B
      int counts[256];   // 2048..3071 B (disjoint from g[8][8][8])
    } plan;
  } sm;
  __shared__ int s_is_last;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q_split = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int safe_r = (r < m) ? r : 0;

  if (blockIdx.x < 64) {
    const int col_tile = static_cast<int>(blockIdx.x) & 31;
    const int kh = static_cast<int>(blockIdx.x) >> 5;
    const int g_begin = kh * 16 + warp * 2;
    const half* x_row = x + static_cast<size_t>(safe_r) * K + q_split * kQuadK;
    const half* p0 =
        rw + (col_tile * kRQuadGroups * 64 + g_begin * 64 + q_split * 8 + r) * 8;
    const half* p1 = p0 + 512;

    float acc[8] = {};
    const uint4 lo0 = __ldcs(reinterpret_cast<const uint4*>(p0));
    const uint4 hi0 = __ldcs(reinterpret_cast<const uint4*>(p0 + 256));
    const uint4 lo1 = __ldcs(reinterpret_cast<const uint4*>(p1));
    const uint4 hi1 = __ldcs(reinterpret_cast<const uint4*>(p1 + 256));
    const uint4 a0 =
        __ldg(reinterpret_cast<const uint4*>(x_row + g_begin * 16));
    const uint4 b0 =
        __ldg(reinterpret_cast<const uint4*>(x_row + g_begin * 16 + 8));
    const uint4 a1 =
        __ldg(reinterpret_cast<const uint4*>(x_row + (g_begin + 1) * 16));
    const uint4 b1 =
        __ldg(reinterpret_cast<const uint4*>(x_row + (g_begin + 1) * 16 + 8));
    rsp_mma_k16(acc, a0, b0, lo0, hi0);
    rsp_mma_k16(acc, a1, b1, lo1, hi1);

#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      float v = __fadd_rn(acc[i], __shfl_xor_sync(0xffffffffu, acc[i], 4));
      v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
      if (q_split == 0) sm.gemm.g[warp][rr][cc] = v;
    }
    sm.plan.counts[tid] = 0;
    __syncthreads();

    if (tid < 32) {
      if (tid < 16) {
        const int rr = tid >> 1;
        const int lh = tid & 1;
        const int c4 = lh * 4;
        if (rr < m) {
          float s0 = sm.gemm.g[0][rr][c4 + 0];
          float s1 = sm.gemm.g[0][rr][c4 + 1];
          float s2 = sm.gemm.g[0][rr][c4 + 2];
          float s3 = sm.gemm.g[0][rr][c4 + 3];
#pragma unroll
          for (int k = 1; k < 8; ++k) {
            s0 = __fadd_rn(s0, sm.gemm.g[k][rr][c4 + 0]);
            s1 = __fadd_rn(s1, sm.gemm.g[k][rr][c4 + 1]);
            s2 = __fadd_rn(s2, sm.gemm.g[k][rr][c4 + 2]);
            s3 = __fadd_rn(s3, sm.gemm.g[k][rr][c4 + 3]);
          }
          asm volatile("st.global.cg.v4.f32 [%0], {%1,%2,%3,%4};"
                       :
                       : "l"(&g_rsp_r4_part[kh][lh][rr][col_tile]), "f"(s0),
                         "f"(s1), "f"(s2), "f"(s3)
                       : "memory");
        }
      }
      __threadfence();
      __syncwarp();
      if (tid == 0) {
        int last = 0;
        if (rsp_atom_add_acq_rel(&g_rsp_done_counter, 1) == 63) {
          atomicExch(&g_rsp_done_counter, 0);
          last = 1;
        }
        s_is_last = last;
      }
    }
    __syncthreads();
    if (!s_is_last) return;

    if (warp < m) {
      const int row = warp;
      const int base_id = lane * 8;
      const float4 a0 = __ldcg(&g_rsp_r4_part[0][0][row][lane]);
      const float4 a1 = __ldcg(&g_rsp_r4_part[0][1][row][lane]);
      const float4 b0 = __ldcg(&g_rsp_r4_part[1][0][row][lane]);
      const float4 b1 = __ldcg(&g_rsp_r4_part[1][1][row][lane]);
      half h8[8] = {
          __float2half_rn(__fadd_rn(a0.x, b0.x)),
          __float2half_rn(__fadd_rn(a0.y, b0.y)),
          __float2half_rn(__fadd_rn(a0.z, b0.z)),
          __float2half_rn(__fadd_rn(a0.w, b0.w)),
          __float2half_rn(__fadd_rn(a1.x, b1.x)),
          __float2half_rn(__fadd_rn(a1.y, b1.y)),
          __float2half_rn(__fadd_rn(a1.z, b1.z)),
          __float2half_rn(__fadd_rn(a1.w, b1.w)),
      };
      if (router_out != nullptr) {
        *reinterpret_cast<uint4*>(router_out +
                                  static_cast<size_t>(row) * ROUTER_N +
                                  base_id) =
            *reinterpret_cast<const uint4*>(h8);
      }

      int expert_id = lane;
      float norm_w = 0.0f;
      const bool ok = rsp_warp_top8_softmax(h8, lane, expert_id, norm_w);
      if (lane < 8) {
        if (__builtin_expect(!ok, 0)) {
          weights[row * 8 + lane] = 0.0f;
          const int ir = atomicAdd(&sm.plan.counts[lane], 1);
          sm.plan.ids[row * 8 + lane] = (ir << 8) | lane;
        } else {
          weights[row * 8 + lane] = norm_w;
          int ir = 0;
          if (expert_id >= 0 && expert_id < 256) {
            ir = atomicAdd(&sm.plan.counts[expert_id], 1);
          }
          sm.plan.ids[row * 8 + lane] = (ir << 8) | expert_id;
        }
      }
    }
    __syncthreads();

    const int num_slots = m * 8;
    const int cnt = sm.plan.counts[tid];
    const int act = cnt > 0 ? 1 : 0;
    int w_cnt = cnt, w_grp = act;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int nc = __shfl_up_sync(0xffffffffu, w_cnt, off);
      const int ng = __shfl_up_sync(0xffffffffu, w_grp, off);
      if (lane >= off) {
        w_cnt += nc;
        w_grp += ng;
      }
    }
    if (lane == 31) {
      sm.plan.warp_cnt[warp] = w_cnt;
      sm.plan.warp_grp[warp] = w_grp;
    }
    if (tid < num_slots) {
      gids[tid] = 0;
      goff[tid] = num_slots;
    }
    if (tid == 0) goff[num_slots] = num_slots;
    __syncthreads();

    int p_cnt = 0, p_grp = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (w < warp) {
        p_cnt += sm.plan.warp_cnt[w];
        p_grp += sm.plan.warp_grp[w];
      }
    }
    const int base_cnt = p_cnt + w_cnt - cnt;
    const int base_grp = p_grp + w_grp - act;
    sm.plan.offsets[tid] = base_cnt;
    if (cnt > 0) {
      gids[base_grp] = tid;
      goff[base_grp] = base_cnt;
    }
    __syncthreads();

    if (tid < num_slots) {
      const int packed_id = sm.plan.ids[tid];
      const int e = packed_id & 255;
      const int ir = packed_id >> 8;
      perm[sm.plan.offsets[e] + ir] = tid;
    }
  } else {
    const int su_idx = static_cast<int>(blockIdx.x) - 64;
    const int tile = su_idx >> 2;
    const int target_quad = su_idx & 3;
    const int col = target_quad * 8 + r;
    const half* x_row = x + static_cast<size_t>(safe_r) * K;
    float acc_g[8] = {}, acc_u[8] = {};
    const int g_begin = warp * kSplitGroups + q_split * kQuadGroups;
    const half* sw_g0 =
        sw + (static_cast<size_t>(tile) * kGroups + g_begin) * 512 + col * 8;
    const half* sw_u0 =
        sw + (static_cast<size_t>(tile + HALF_TILES) * kGroups + g_begin) * 512 +
        col * 8;

    uint4 lo_g0 = __ldcs(reinterpret_cast<const uint4*>(sw_g0));
    uint4 hi_g0 = __ldcs(reinterpret_cast<const uint4*>(sw_g0 + 256));
    uint4 lo_u0 = __ldcs(reinterpret_cast<const uint4*>(sw_u0));
    uint4 hi_u0 = __ldcs(reinterpret_cast<const uint4*>(sw_u0 + 256));
    uint4 lo_g1 = __ldcs(reinterpret_cast<const uint4*>(sw_g0 + 512));
    uint4 hi_g1 = __ldcs(reinterpret_cast<const uint4*>(sw_g0 + 512 + 256));
    uint4 lo_u1 = __ldcs(reinterpret_cast<const uint4*>(sw_u0 + 512));
    uint4 hi_u1 = __ldcs(reinterpret_cast<const uint4*>(sw_u0 + 512 + 256));

#pragma unroll
    for (int kg = 0; kg < 4; ++kg) {
      uint4 lo_g2, hi_g2, lo_u2, hi_u2;
      if (kg + 2 < 4) {
        lo_g2 = __ldcs(reinterpret_cast<const uint4*>(sw_g0 + (kg + 2) * 512));
        hi_g2 = __ldcs(
            reinterpret_cast<const uint4*>(sw_g0 + (kg + 2) * 512 + 256));
        lo_u2 = __ldcs(reinterpret_cast<const uint4*>(sw_u0 + (kg + 2) * 512));
        hi_u2 = __ldcs(
            reinterpret_cast<const uint4*>(sw_u0 + (kg + 2) * 512 + 256));
      }
      const uint4 a =
          __ldg(reinterpret_cast<const uint4*>(x_row + (g_begin + kg) * 16));
      const uint4 b = __ldg(
          reinterpret_cast<const uint4*>(x_row + (g_begin + kg) * 16 + 8));
      rsp_mma_k16(acc_g, a, b, lo_g0, hi_g0);
      rsp_mma_k16(acc_u, a, b, lo_u0, hi_u0);
      if (kg + 1 < 4) {
        lo_g0 = lo_g1;
        hi_g0 = hi_g1;
        lo_u0 = lo_u1;
        hi_u0 = hi_u1;
        if (kg + 2 < 4) {
          lo_g1 = lo_g2;
          hi_g1 = hi_g2;
          lo_u1 = lo_u2;
          hi_u1 = hi_u2;
        }
      }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      float vg = __fadd_rn(acc_g[i], __shfl_xor_sync(0xffffffffu, acc_g[i], 4));
      vg = __fadd_rn(vg, __shfl_xor_sync(0xffffffffu, vg, 8));
      float vu = __fadd_rn(acc_u[i], __shfl_xor_sync(0xffffffffu, acc_u[i], 4));
      vu = __fadd_rn(vu, __shfl_xor_sync(0xffffffffu, vu, 8));
      if (q_split == 0) {
        sm.gemm.g[warp][rr][cc] = vg;
        sm.gemm.u[warp][rr][cc] = vu;
      }
    }
    __syncthreads();
    if (tid < 64) {
      const int rr_t = tid >> 3, cc_t = tid & 7;
      if (rr_t < m) {
        float gate = sm.gemm.g[0][rr_t][cc_t], up = sm.gemm.u[0][rr_t][cc_t];
#pragma unroll
        for (int s = 1; s < 8; ++s) {
          gate = __fadd_rn(gate, sm.gemm.g[s][rr_t][cc_t]);
          up = __fadd_rn(up, sm.gemm.u[s][rr_t][cc_t]);
        }
        const half gate_h = __float2half_rn(gate);
        const half up_h = __float2half_rn(up);
        const float value = __half2float(gate_h);
        const half activated =
            __float2half_rn(__fdividef(value, __fadd_rn(1.f, __expf(-value))));
        shared_out[static_cast<size_t>(rr_t) * kInter + tile * 32 +
                   target_quad * 8 + cc_t] = __hmul(activated, up_h);
      }
    }
  }
}

// Single-launch fused router + shared_up (+ optional select+plan) for flagship
// packed shapes (H=2048, E=256, topk=8, kInter in {128, 256, 512}):
//   - DoPlan=true  (9 <= M <= 16, MinBlocks=4): single-launch fused GEMM+plan.
//   - DoPlan=false (17 <= M <= 512, MinBlocks=2): persistent L1/L2-cached GEMM
//     paired with multi-CTA topk + CSR planner.
template <int Groups, int kInter, bool DoPlan = true, int MinBlocks = 4>
__global__ __launch_bounds__(256, MinBlocks)
void skinny_moe_router_shared_up_plan_m64_kernel(
    const half* __restrict__ x, const half* __restrict__ rw,
    const half* __restrict__ sw, half* __restrict__ router_out,
    half* __restrict__ shared_out, float* __restrict__ weights,
    int* __restrict__ perm, int* __restrict__ gids, int* __restrict__ goff,
    int m) {
  constexpr int K = 2048;
  constexpr int HALF_TILES = kInter / 32;
  constexpr int ROUTER_N = 256;
  constexpr int kGroups = K / 16;                 // 128
  constexpr int kSplitGroups = kGroups / 8;       // 16
  constexpr int kQuadGroups = kSplitGroups / 4;   // 4
  constexpr int kQuadK = K / 4;                   // 512
  constexpr int kRQuadGroups = kQuadK / 16;       // 32
  constexpr int kRWarpGroups = kRQuadGroups / 8;  // 4
  constexpr int kRowTile = Groups * 8;

  __shared__ union {
    struct {
      float g[8][8][8];
      float u[8][8][8];
    } gemm;
    struct {
      int ids[512];
      int counts[256];
      int offsets[256];
      int warp_cnt[8];
      int warp_grp[8];
      int is_last;
    } plan;
  } sm;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q_split = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int base = lane & ~12;
  const int row_stride = static_cast<int>(gridDim.y) * kRowTile;

  if (blockIdx.x < 32) {
    const int col_tile = static_cast<int>(blockIdx.x);
    const int g_begin = warp * kRWarpGroups;
    for (int row_base = static_cast<int>(blockIdx.y) * kRowTile; row_base < m;
         row_base += row_stride) {
      float acc[Groups][8] = {};
#pragma unroll
      for (int kg = 0; kg < kRWarpGroups; ++kg) {
        const int g = g_begin + kg;
        const half* rweights =
            rw + (col_tile * kRQuadGroups * 64 + g * 64 + q_split * 8 + r) * 8;
        const uint4 lo = DoPlan ? __ldcs(reinterpret_cast<const uint4*>(rweights))
                                : __ldg(reinterpret_cast<const uint4*>(rweights));
        const uint4 hi =
            DoPlan ? __ldcs(reinterpret_cast<const uint4*>(rweights + 256))
                   : __ldg(reinterpret_cast<const uint4*>(rweights + 256));
#pragma unroll
        for (int p = 0; p < Groups; ++p) {
          const int row = row_base + p * 8 + r;
          uint4 a = {}, b = {};
          if (row < m) {
            const half* input =
                x + static_cast<size_t>(row) * K + q_split * kQuadK + g * 16;
            a = __ldg(reinterpret_cast<const uint4*>(input));
            b = __ldg(reinterpret_cast<const uint4*>(input + 8));
          }
          rsp_mma_k16(acc[p], a, b, lo, hi);
        }
      }
#pragma unroll
      for (int p = 0; p < Groups; ++p) {
        const int gm = min(8, m - (row_base + p * 8));
        if (gm <= 0) break;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
          const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
          float value = __shfl_sync(0xffffffffu, acc[p][i], base);
#pragma unroll
          for (int s = 1; s < 4; ++s) {
            value = __fadd_rn(
                value, __shfl_sync(0xffffffffu, acc[p][i], base | (s << 2)));
          }
          if (q_split == 0) sm.gemm.g[warp][rr][cc] = value;
        }
        __syncthreads();
        if (tid < 64) {
          const int rr = tid >> 3, cc = tid & 7;
          if (rr < gm) {
            float sum = sm.gemm.g[0][rr][cc];
#pragma unroll
            for (int k = 1; k < 8; ++k)
              sum = __fadd_rn(sum, sm.gemm.g[k][rr][cc]);
            router_out[static_cast<size_t>(row_base + p * 8 + rr) * ROUTER_N +
                       col_tile * 8 + cc] = __float2half_rn(sum);
          }
        }
        if (!DoPlan || p + 1 < Groups) __syncthreads();
      }
      if constexpr (DoPlan) break;
    }

    if constexpr (DoPlan) {
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      const int total_router_ctas = 32 * static_cast<int>(gridDim.y);
      const int done = rsp_atom_add_acq_rel(&g_rsp_m16_done_counter, 1);
      const int last = (done == total_router_ctas - 1) ? 1 : 0;
      if (last) atomicExch(&g_rsp_m16_done_counter, 0);
      sm.plan.is_last = last;
    }
    __syncthreads();
    if (!sm.plan.is_last) return;

    sm.plan.counts[tid] = 0;
    __syncthreads();

    for (int row = warp; row < m; row += 8) {
      const uint4 raw8 = rsp_ldcg_u4(
          router_out + static_cast<size_t>(row) * ROUTER_N + lane * 8);
      int expert_id = lane;
      float norm_w = 0.0f;
      const bool ok = rsp_warp_top8_softmax(
          reinterpret_cast<const half*>(&raw8), lane, expert_id, norm_w);
      if (lane < 8) {
        if (__builtin_expect(!ok, 0)) {
          weights[row * 8 + lane] = 0.0f;
          sm.plan.ids[row * 8 + lane] = lane;
          atomicAdd(&sm.plan.counts[lane], 1);
        } else {
          weights[row * 8 + lane] = norm_w;
          sm.plan.ids[row * 8 + lane] = expert_id;
          if (expert_id >= 0 && expert_id < 256)
            atomicAdd(&sm.plan.counts[expert_id], 1);
        }
      }
    }

    __syncthreads();
    const int num_slots = m * 8;
    const int cnt = sm.plan.counts[tid];
    const int act = cnt > 0 ? 1 : 0;
    int w_cnt = cnt;
    int w_grp = act;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int n_cnt = __shfl_up_sync(0xffffffffu, w_cnt, off);
      const int n_grp = __shfl_up_sync(0xffffffffu, w_grp, off);
      if (lane >= off) {
        w_cnt += n_cnt;
        w_grp += n_grp;
      }
    }
    if (lane == 31) {
      sm.plan.warp_cnt[warp] = w_cnt;
      sm.plan.warp_grp[warp] = w_grp;
    }
    const int max_groups = (num_slots < 256) ? num_slots : 256;
    for (int s = tid; s < max_groups; s += 256) {
      gids[s] = 0;
      goff[s] = num_slots;
    }
    if (tid == 0) goff[max_groups] = num_slots;
    __syncthreads();

    if (warp == 0) {
      int bc = lane < 8 ? sm.plan.warp_cnt[lane] : 0;
      int bg = lane < 8 ? sm.plan.warp_grp[lane] : 0;
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        const int nc = __shfl_up_sync(0xffffffffu, bc, off);
        const int ng = __shfl_up_sync(0xffffffffu, bg, off);
        if (lane >= off) {
          bc += nc;
          bg += ng;
        }
      }
      if (lane < 8) {
        sm.plan.warp_cnt[lane] = bc;
        sm.plan.warp_grp[lane] = bg;
      }
    }
    __syncthreads();

    const int base_cnt =
        (warp > 0 ? sm.plan.warp_cnt[warp - 1] : 0) + w_cnt - cnt;
    const int base_grp =
        (warp > 0 ? sm.plan.warp_grp[warp - 1] : 0) + w_grp - act;
    sm.plan.offsets[tid] = base_cnt;
    if (cnt > 0) {
      gids[base_grp] = tid;
      goff[base_grp] = base_cnt;
    }
    __syncthreads();

    for (int s = tid; s < num_slots; s += 256) {
      const int e = sm.plan.ids[s];
      const int pos = atomicAdd(&sm.plan.offsets[e], 1);
      perm[pos] = s;
    }
    }
  } else {
    const int su_idx = static_cast<int>(blockIdx.x) - 32;
    const int tile = su_idx >> 2;
    const int target_quad = su_idx & 3;
    const int col = target_quad * 8 + r;
    const int g_begin = warp * kSplitGroups + q_split * kQuadGroups;
    for (int row_base = static_cast<int>(blockIdx.y) * kRowTile; row_base < m;
         row_base += row_stride) {
      float acc_g[Groups][8] = {};
      float acc_u[Groups][8] = {};
#pragma unroll
      for (int kg = 0; kg < kQuadGroups; ++kg) {
        const int g = g_begin + kg;
        const size_t off_g =
            (static_cast<size_t>(tile) * kGroups + g) * 512 + col * 8;
        const size_t off_u =
            (static_cast<size_t>(tile + HALF_TILES) * kGroups + g) * 512 +
            col * 8;
        const uint4 lo_g =
            DoPlan ? __ldcs(reinterpret_cast<const uint4*>(sw + off_g))
                   : __ldg(reinterpret_cast<const uint4*>(sw + off_g));
        const uint4 hi_g =
            DoPlan ? __ldcs(reinterpret_cast<const uint4*>(sw + off_g + 256))
                   : __ldg(reinterpret_cast<const uint4*>(sw + off_g + 256));
        const uint4 lo_u =
            DoPlan ? __ldcs(reinterpret_cast<const uint4*>(sw + off_u))
                   : __ldg(reinterpret_cast<const uint4*>(sw + off_u));
        const uint4 hi_u =
            DoPlan ? __ldcs(reinterpret_cast<const uint4*>(sw + off_u + 256))
                   : __ldg(reinterpret_cast<const uint4*>(sw + off_u + 256));
#pragma unroll
        for (int p = 0; p < Groups; ++p) {
          const int row = row_base + p * 8 + r;
          uint4 a = {}, b = {};
          if (row < m) {
            const half* input = x + static_cast<size_t>(row) * K + g * 16;
            a = __ldg(reinterpret_cast<const uint4*>(input));
            b = __ldg(reinterpret_cast<const uint4*>(input + 8));
          }
          rsp_mma_k16(acc_g[p], a, b, lo_g, hi_g);
          rsp_mma_k16(acc_u[p], a, b, lo_u, hi_u);
        }
      }
#pragma unroll
      for (int p = 0; p < Groups; ++p) {
        const int gm = min(8, m - (row_base + p * 8));
        if (gm <= 0) break;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
          const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
          float vg = __shfl_sync(0xffffffffu, acc_g[p][i], base);
          float vu = __shfl_sync(0xffffffffu, acc_u[p][i], base);
#pragma unroll
          for (int s = 1; s < 4; ++s) {
            vg = __fadd_rn(
                vg, __shfl_sync(0xffffffffu, acc_g[p][i], base | (s << 2)));
            vu = __fadd_rn(
                vu, __shfl_sync(0xffffffffu, acc_u[p][i], base | (s << 2)));
          }
          if (q_split == 0) {
            sm.gemm.g[warp][rr][cc] = vg;
            sm.gemm.u[warp][rr][cc] = vu;
          }
        }
        __syncthreads();
        if (tid < 64) {
          const int rr_t = tid >> 3, cc_t = tid & 7;
          if (rr_t < gm) {
            float gate = sm.gemm.g[0][rr_t][cc_t];
            float up = sm.gemm.u[0][rr_t][cc_t];
#pragma unroll
            for (int s = 1; s < 8; ++s) {
              gate = __fadd_rn(gate, sm.gemm.g[s][rr_t][cc_t]);
              up = __fadd_rn(up, sm.gemm.u[s][rr_t][cc_t]);
            }
            const half gate_h = __float2half_rn(gate);
            const half up_h = __float2half_rn(up);
            const float value = __half2float(gate_h);
            const half activated =
                __float2half_rn(value / __fadd_rn(1.f, expf(-value)));
            shared_out[static_cast<size_t>(row_base + p * 8 + rr_t) * kInter +
                       tile * 32 + target_quad * 8 + cc_t] =
                __hmul(activated, up_h);
          }
        }
        if (!DoPlan || p + 1 < Groups) __syncthreads();
      }
      if constexpr (DoPlan) break;
    }
  }
}

#include "moe_router_m512.cuh"
#undef ROUTER_MMA_8N8K4

#include "moe_router_generic.cuh"

template <int kInter>
OnecatStatus launch_flagship_router_shared_up(
    const OnecatMoeRouterPlanDesc* desc, cudaStream_t cu_stream) {
  const int32_t m = desc->num_tokens;
  const unsigned su_ctas = static_cast<unsigned>(kInter / 8);
  const auto* x = static_cast<const half*>(desc->x);
  const auto* rw = static_cast<const half*>(desc->rw_packed);
  const auto* sw = static_cast<const half*>(desc->sw_packed);
  auto* rout = static_cast<half*>(desc->router_out);
  auto* sout = static_cast<half*>(desc->shared_out);
  if (m <= 8) {
    skinny_moe_router_80cta_m8_kernel<kInter><<<64u + su_ctas, 256, 0, cu_stream>>>(
        x, rw, sw, rout, sout, desc->weights, desc->perm, desc->gids,
        desc->goff, m);
    return check_kernel_launch("skinny_moe_router_80cta_m8_kernel");
  }
  if (m <= 16) {
    const unsigned grid_y = static_cast<unsigned>((m + 15) / 16);
    skinny_moe_router_shared_up_plan_m64_kernel<2, kInter, true, 3>
        <<<dim3(32u + su_ctas, grid_y), 256, 0, cu_stream>>>(
            x, rw, sw, rout, sout, desc->weights, desc->perm, desc->gids,
            desc->goff, m);
    return check_kernel_launch("skinny_moe_router_shared_up_plan_m64_kernel");
  }
  const unsigned grid_y = static_cast<unsigned>(std::min((m + 15) / 16, 4));
  OnecatStatus st = ONECAT_OK;
  if constexpr (kInter == 128) {
    skinny_moe_router_shared_up_gemm_m512_kernel<2>
        <<<dim3(48u, grid_y), 256, 0, cu_stream>>>(x, rw, sw, rout, sout, m);
    st = check_kernel_launch("skinny_moe_router_shared_up_gemm_m512_kernel");
  } else {
    skinny_moe_router_shared_up_plan_m64_kernel<2, kInter, false, 2>
        <<<dim3(32u + su_ctas, grid_y), 256, 0, cu_stream>>>(
            x, rw, sw, rout, sout, desc->weights, desc->perm, desc->gids,
            desc->goff, m);
    st = check_kernel_launch("skinny_moe_router_shared_up_plan_m64_kernel");
  }
  if (st != ONECAT_OK) return st;
  const unsigned topk_ctas = static_cast<unsigned>((m + 7) / 8);
  skinny_moe_router_topk_multi_cta_kernel<256, 8>
      <<<topk_ctas, 256, 0, cu_stream>>>(rout, desc->weights, desc->perm, m,
                                         256, 8);
  st = check_kernel_launch("skinny_moe_router_topk_multi_cta_kernel");
  if (st != ONECAT_OK) return st;
  skinny_moe_router_csr_from_ids_kernel<256><<<1, 512, 0, cu_stream>>>(
      desc->perm, desc->gids, desc->goff, m * 8, 256);
  return check_kernel_launch("skinny_moe_router_csr_from_ids_kernel");
}

}  // namespace

extern "C" {

OnecatStatus onecat_moe_router_topk(const OnecatMoeRouterDesc* desc,
                                    OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_moe_router_topk: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens < 0 || desc->num_experts <= 0 || desc->top_k <= 0 ||
      desc->top_k > desc->num_experts) {
    onecat::detail::set_last_error(
        "onecat_moe_router_topk: invalid num_tokens / num_experts / top_k");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->scoring_func < 0 || desc->scoring_func > 2) {
    onecat::detail::set_last_error(
        "onecat_moe_router_topk: scoring_func must be 0 (softmax), 1 "
        "(sigmoid), or 2 (sqrtsoftplus)");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  if (desc->logits == nullptr || desc->out_expert_ids == nullptr ||
      desc->out_expert_weights == nullptr) {
    onecat::detail::set_last_error("onecat_moe_router_topk: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_moe_router_topk");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  // Fast 1-warp-per-token E=256 K=8 FP16 softmax path (prefill & decode)
  if (desc->scoring_func == 0 && !desc->logits_fp32 &&
      desc->e_score_bias == nullptr && desc->num_experts == 256 &&
      desc->top_k == 8 && desc->norm_topk_prob) {
    const int blocks = ceil_div(desc->num_tokens, 8);
    moe_router_e256_k8_fp16_fast_kernel<<<blocks, 256, 0, cu_stream>>>(
        static_cast<const half*>(desc->logits), desc->out_expert_ids,
        desc->out_expert_weights, desc->num_tokens,
        desc->routed_scaling_factor);
    return check_kernel_launch("moe_router_e256_k8_fp16_fast_kernel");
  }

  const size_t smem_bytes =
      static_cast<size_t>(2 * desc->num_experts + desc->top_k) * sizeof(float);
  if (smem_bytes > 96u * 1024u) {
    const unsigned grid = static_cast<unsigned>(desc->num_tokens);
    const auto* bias = static_cast<const float*>(desc->e_score_bias);
    if (desc->scoring_func == 0) {
      if (desc->logits_fp32) {
        moe_router_topk_large_e_kernel<0, true><<<grid, 256, 0, cu_stream>>>(
            desc->logits, bias, desc->out_expert_ids, desc->out_expert_weights,
            desc->num_tokens, desc->num_experts, desc->top_k,
            desc->norm_topk_prob, desc->routed_scaling_factor);
      } else {
        moe_router_topk_large_e_kernel<0, false><<<grid, 256, 0, cu_stream>>>(
            desc->logits, bias, desc->out_expert_ids, desc->out_expert_weights,
            desc->num_tokens, desc->num_experts, desc->top_k,
            desc->norm_topk_prob, desc->routed_scaling_factor);
      }
    } else if (desc->scoring_func == 1) {
      if (desc->logits_fp32) {
        moe_router_topk_large_e_kernel<1, true><<<grid, 256, 0, cu_stream>>>(
            desc->logits, bias, desc->out_expert_ids, desc->out_expert_weights,
            desc->num_tokens, desc->num_experts, desc->top_k,
            desc->norm_topk_prob, desc->routed_scaling_factor);
      } else {
        moe_router_topk_large_e_kernel<1, false><<<grid, 256, 0, cu_stream>>>(
            desc->logits, bias, desc->out_expert_ids, desc->out_expert_weights,
            desc->num_tokens, desc->num_experts, desc->top_k,
            desc->norm_topk_prob, desc->routed_scaling_factor);
      }
    } else {
      if (desc->logits_fp32) {
        moe_router_topk_large_e_kernel<2, true><<<grid, 256, 0, cu_stream>>>(
            desc->logits, bias, desc->out_expert_ids, desc->out_expert_weights,
            desc->num_tokens, desc->num_experts, desc->top_k,
            desc->norm_topk_prob, desc->routed_scaling_factor);
      } else {
        moe_router_topk_large_e_kernel<2, false><<<grid, 256, 0, cu_stream>>>(
            desc->logits, bias, desc->out_expert_ids, desc->out_expert_weights,
            desc->num_tokens, desc->num_experts, desc->top_k,
            desc->norm_topk_prob, desc->routed_scaling_factor);
      }
    }
    return check_kernel_launch("moe_router_topk_large_e_kernel");
  }

  if (desc->scoring_func == 0) {
    return desc->logits_fp32
               ? launch_router_kernel<0, true>(desc, smem_bytes, cu_stream)
               : launch_router_kernel<0, false>(desc, smem_bytes, cu_stream);
  }
  if (desc->scoring_func == 1) {
    return desc->logits_fp32
               ? launch_router_kernel<1, true>(desc, smem_bytes, cu_stream)
               : launch_router_kernel<1, false>(desc, smem_bytes, cu_stream);
  }
  return desc->logits_fp32
             ? launch_router_kernel<2, true>(desc, smem_bytes, cu_stream)
             : launch_router_kernel<2, false>(desc, smem_bytes, cu_stream);
}

OnecatStatus onecat_router_pack_fp16_weights(const void* src_rw, void* dst_rw,
                                             const void* src_sw, void* dst_sw,
                                             OnecatStream stream) {
  if (src_rw == nullptr || dst_rw == nullptr || src_sw == nullptr ||
      dst_sw == nullptr) {
    onecat::detail::set_last_error(
        "onecat_router_pack_fp16_weights: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_router_pack_fp16_weights");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  skinny_moe_router_pack_fp16_kernel<<<256, 256, 0, cu_stream>>>(
      static_cast<const uint4*>(src_rw), static_cast<uint4*>(dst_rw),
      static_cast<const uint4*>(src_sw), static_cast<uint4*>(dst_sw));
  return check_kernel_launch("skinny_moe_router_pack_fp16_kernel");
}

OnecatStatus onecat_moe_router_plan_shared_up(
    const OnecatMoeRouterPlanDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_moe_router_plan_shared_up: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_tokens = desc->num_tokens;
  const int32_t num_experts = (desc->num_experts > 0) ? desc->num_experts : 256;
  const int32_t hidden_size = (desc->hidden_size > 0) ? desc->hidden_size : 2048;
  const int32_t shared_inter =
      (desc->shared_inter > 0) ? desc->shared_inter : 128;
  const int32_t top_k = (desc->top_k > 0) ? desc->top_k : 8;
  const bool is_flagship_shape =
      (num_experts == 256 && hidden_size == 2048 &&
       (shared_inter == 128 || shared_inter == 256 || shared_inter == 512) &&
       top_k == 8);
  if (desc->x == nullptr || desc->rw_packed == nullptr ||
      desc->sw_packed == nullptr ||
      ((!is_flagship_shape || num_tokens > 8) && desc->router_out == nullptr) ||
      desc->shared_out == nullptr || desc->weights == nullptr ||
      desc->perm == nullptr || desc->gids == nullptr || desc->goff == nullptr ||
      num_tokens <= 0 || top_k > num_experts) {
    onecat::detail::set_last_error(
        "onecat_moe_router_plan_shared_up: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int64_t total_slots =
      static_cast<int64_t>(num_tokens) * static_cast<int64_t>(top_k);
  if ((!is_flagship_shape || num_tokens > 64) &&
      (total_slots > 65535 || num_experts > 65535 || num_tokens > 65535)) {
    onecat::detail::set_last_error(
        "onecat_moe_router_plan_shared_up: generic fallback requires "
        "num_tokens <= 65535, num_experts <= 65535, and num_tokens * top_k <= "
        "65535");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_moe_router_plan_shared_up");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (is_flagship_shape && num_tokens <= 512) {
    if (shared_inter == 128) {
      return launch_flagship_router_shared_up<128>(desc, cu_stream);
    }
    if (shared_inter == 256) {
      return launch_flagship_router_shared_up<256>(desc, cu_stream);
    }
    return launch_flagship_router_shared_up<512>(desc, cu_stream);
  }

  // Fast single-launch HMMA884 path for non-flagship aligned MoE shapes
  // (e.g. Flash-Next H=2560, E=512, shared_inter=160, K=10): reads raw FP16
  // RW/SW once per 8 tokens instead of scalar per-(col, token) re-reads.
  OnecatStatus st = ONECAT_OK;
  const bool aligned_hmma =
      !is_flagship_shape && (hidden_size % 16) == 0 && (num_experts % 8) == 0 &&
      (shared_inter % 8) == 0 &&
      ((reinterpret_cast<uintptr_t>(desc->x) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->rw_packed) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->sw_packed) & 15u) == 0u);
  if (aligned_hmma) {
    const int32_t sh_blocks = shared_inter >> 3;
    const int32_t rt_tiles = num_experts >> 3;
    const int32_t raw_ctas = sh_blocks + rt_tiles;
    const int32_t pair_ctas =
        (raw_ctas > 80) ? std::min(rt_tiles >> 1, raw_ctas - 80) : 0;
    const dim3 fused_grid(static_cast<unsigned>(raw_ctas - pair_ctas),
                          static_cast<unsigned>(ceil_div(num_tokens, 8)));
    if (hidden_size == 2560) {
      moe_router_shared_up_hmma_generic_kernel<2560>
          <<<fused_grid, 256, 0, cu_stream>>>(
              static_cast<const half*>(desc->x),
              static_cast<const half*>(desc->rw_packed),
              static_cast<const half*>(desc->sw_packed),
              static_cast<half*>(desc->router_out),
              static_cast<half*>(desc->shared_out), num_tokens, num_experts,
              hidden_size, shared_inter, pair_ctas);
    } else {
      moe_router_shared_up_hmma_generic_kernel<0>
          <<<fused_grid, 256, 0, cu_stream>>>(
              static_cast<const half*>(desc->x),
              static_cast<const half*>(desc->rw_packed),
              static_cast<const half*>(desc->sw_packed),
              static_cast<half*>(desc->router_out),
              static_cast<half*>(desc->shared_out), num_tokens, num_experts,
              hidden_size, shared_inter, pair_ctas);
    }
    st = check_kernel_launch("moe_router_shared_up_hmma_generic_kernel");
    if (st != ONECAT_OK) return st;
  } else {
    // Generic runtime-dimension fallback (lmem == 0).
    const dim3 sh_grid(static_cast<unsigned>(shared_inter),
                       static_cast<unsigned>(num_tokens));
    moe_shared_up_silu_generic_kernel<<<sh_grid, 256, 0, cu_stream>>>(
        static_cast<const half*>(desc->x),
        static_cast<const half*>(desc->sw_packed),
        static_cast<half*>(desc->shared_out), num_tokens, hidden_size,
        shared_inter, is_flagship_shape);
    st = check_kernel_launch("moe_shared_up_silu_generic_kernel");
    if (st != ONECAT_OK) return st;

    const dim3 rt_grid(static_cast<unsigned>(num_experts),
                       static_cast<unsigned>(num_tokens));
    moe_router_logits_generic_kernel<<<rt_grid, 256, 0, cu_stream>>>(
        static_cast<const half*>(desc->x),
        static_cast<const half*>(desc->rw_packed),
        static_cast<half*>(desc->router_out), num_tokens, num_experts,
        hidden_size, is_flagship_shape);
    st = check_kernel_launch("moe_router_logits_generic_kernel");
    if (st != ONECAT_OK) return st;
  }

  if (num_tokens >= 1 && num_tokens <= 8 && num_experts == 512 && top_k == 10 &&
      ((reinterpret_cast<uintptr_t>(desc->router_out) & 15u) == 0u)) {
    skinny_moe_router_topk_csr_m8_e512_k10_kernel<<<1, 256, 0, cu_stream>>>(
        static_cast<const half*>(desc->router_out), desc->weights, desc->perm,
        desc->gids, desc->goff, num_tokens);
    return check_kernel_launch("skinny_moe_router_topk_csr_m8_e512_k10_kernel");
  }

  if (num_experts <= 512 && top_k <= 10 && total_slots <= 5120) {
    const unsigned topk_ctas = static_cast<unsigned>((num_tokens + 7) / 8);
    if (num_experts == 512 && top_k == 10) {
      skinny_moe_router_topk_multi_cta_kernel<512, 10>
          <<<topk_ctas, 256, 0, cu_stream>>>(
              static_cast<const half*>(desc->router_out), desc->weights,
              desc->perm, num_tokens, num_experts, top_k);
      st = check_kernel_launch("skinny_moe_router_topk_multi_cta_kernel");
      if (st != ONECAT_OK) return st;
      skinny_moe_router_csr_from_ids_kernel<512><<<1, 512, 0, cu_stream>>>(
          desc->perm, desc->gids, desc->goff, static_cast<int>(total_slots),
          512);
    } else {
      skinny_moe_router_topk_multi_cta_kernel<0, 0>
          <<<topk_ctas, 256, 0, cu_stream>>>(
              static_cast<const half*>(desc->router_out), desc->weights,
              desc->perm, num_tokens, num_experts, top_k);
      st = check_kernel_launch("skinny_moe_router_topk_multi_cta_kernel");
      if (st != ONECAT_OK) return st;
      skinny_moe_router_csr_from_ids_kernel<0><<<1, 512, 0, cu_stream>>>(
          desc->perm, desc->gids, desc->goff, static_cast<int>(total_slots),
          num_experts);
    }
    return check_kernel_launch("skinny_moe_router_csr_from_ids_kernel");
  }

  moe_router_plan_from_logits_generic_kernel<<<1, 256, 0, cu_stream>>>(
      static_cast<const half*>(desc->router_out), desc->weights, desc->perm,
      desc->gids, desc->goff, num_tokens, num_experts, top_k);
  return check_kernel_launch("moe_router_plan_from_logits_generic_kernel");
}

}  // extern "C"
