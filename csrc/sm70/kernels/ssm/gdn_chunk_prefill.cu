// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 SSM/GDN: Chunked WY-Representation SM70 Prefill.
// 100% Pure AOT SM70 CUDA — ZERO Triton JIT, ZERO getenv, LOCAL == 0.

#include "gdn_common.cuh"

#include <atomic>
#include <mutex>

namespace {

// ============================================================================
// Chunked WY-Representation Volta SM70 TensorCore GDN Prefill (C=64, K=V=128)
// Exact algebraic equivalence to sequential recurrence:
//   (I + A) V_new = diag(beta) V - diag(beta * exp(g_cum)) K S_0
//   M = (I + A)^{-1},  W = M diag(beta * exp(g_cum)) K,  U = M diag(beta) V
//   V_new = U - W S_0
//   O     = diag(exp(g_cum)) Q S_0 + L V_new
//   S_end = exp(g_end) S_0 + (diag(exp(g_end - g_cum)) K)^T V_new
// Reduces 2048 sequential steps to 32 chunk steps across 48+ CTAs with HMMA884.
// ============================================================================

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
__device__ __forceinline__ void gdn_mma_m8n8k4_rc(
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

__device__ __forceinline__ void gdn_mma_m8n8k4_rr(
    float& c0, float& c1, float& c2, float& c3, float& c4, float& c5, float& c6,
    float& c7, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3), "+f"(c4), "+f"(c5), "+f"(c6),
        "+f"(c7)
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void gdn_mma_m8n8k4_cr(
    float& c0, float& c1, float& c2, float& c3, float& c4, float& c5, float& c6,
    float& c7, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.col.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3), "+f"(c4), "+f"(c5), "+f"(c6),
        "+f"(c7)
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
#else
__device__ __forceinline__ void gdn_mma_m8n8k4_rc(float&, float&, float&,
                                                  float&, float&, float&,
                                                  float&, float&, uint32_t,
                                                  uint32_t, uint32_t,
                                                  uint32_t) {}
__device__ __forceinline__ void gdn_mma_m8n8k4_rr(float&, float&, float&,
                                                  float&, float&, float&,
                                                  float&, float&, uint32_t,
                                                  uint32_t, uint32_t,
                                                  uint32_t) {}
__device__ __forceinline__ void gdn_mma_m8n8k4_cr(float&, float&, float&,
                                                  float&, float&, float&,
                                                  float&, float&, uint32_t,
                                                  uint32_t, uint32_t,
                                                  uint32_t) {}
#endif

__device__ __forceinline__ float quad_reduce_max_abs(float val) {
  val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, 1));
  val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, 2));
  val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, 16));
  return val;
}

__device__ __forceinline__ int32_t
gdn_find_seq_for_token(int32_t tok, const int32_t* __restrict__ query_start_loc,
                       int32_t num_seqs) {
  if (num_seqs == 1) {
    return 0;
  }
  int32_t lo = 0;
  int32_t hi = num_seqs - 1;
  while (lo < hi) {
    const int32_t mid = lo + ((hi - lo + 1) >> 1);
    if (__ldg(query_start_loc + mid) <= tok) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return lo;
}

// Explicit 8-register MMA accumulator (ZERO arrays -> guaranteed lmem == 0).
struct GdnMma8x32 {
  float v0, v1, v2, v3, v4, v5, v6, v7;

  __device__ __forceinline__ void zero() {
    v0 = 0.0f;
    v1 = 0.0f;
    v2 = 0.0f;
    v3 = 0.0f;
    v4 = 0.0f;
    v5 = 0.0f;
    v6 = 0.0f;
    v7 = 0.0f;
  }

  __device__ __forceinline__ void scale(float s) {
    v0 *= s;
    v1 *= s;
    v2 *= s;
    v3 *= s;
    v4 *= s;
    v5 *= s;
    v6 *= s;
    v7 *= s;
  }

  __device__ __forceinline__ float max_abs() const {
    const float a01 = fmaxf(fabsf(v0), fabsf(v1));
    const float a23 = fmaxf(fabsf(v2), fabsf(v3));
    const float a45 = fmaxf(fabsf(v4), fabsf(v5));
    const float a67 = fmaxf(fabsf(v6), fabsf(v7));
    return fmaxf(fmaxf(a01, a23), fmaxf(a45, a67));
  }

  __device__ __forceinline__ void mma_rc(uint32_t a0, uint32_t a1, uint32_t b0,
                                         uint32_t b1) {
    gdn_mma_m8n8k4_rc(v0, v1, v2, v3, v4, v5, v6, v7, a0, a1, b0, b1);
  }

  __device__ __forceinline__ void mma_rr(uint32_t a0, uint32_t a1, uint32_t b0,
                                         uint32_t b1) {
    gdn_mma_m8n8k4_rr(v0, v1, v2, v3, v4, v5, v6, v7, a0, a1, b0, b1);
  }

  __device__ __forceinline__ void mma_cr(uint32_t a0, uint32_t a1, uint32_t b0,
                                         uint32_t b1) {
    gdn_mma_m8n8k4_cr(v0, v1, v2, v3, v4, v5, v6, v7, a0, a1, b0, b1);
  }

  __device__ __forceinline__ void store_scaled_half_smem(
      __half* __restrict__ dst, int32_t stride, int32_t k0, int32_t r_e,
      int32_t r_o, int32_t c0, float inv_sc) const {
    *reinterpret_cast<half2*>(dst + (k0 + r_e) * stride + c0 + 0) =
        __floats2half2_rn(v0 * inv_sc, v1 * inv_sc);
    *reinterpret_cast<half2*>(dst + (k0 + r_e) * stride + c0 + 4) =
        __floats2half2_rn(v4 * inv_sc, v5 * inv_sc);
    *reinterpret_cast<half2*>(dst + (k0 + r_o) * stride + c0 + 0) =
        __floats2half2_rn(v2 * inv_sc, v3 * inv_sc);
    *reinterpret_cast<half2*>(dst + (k0 + r_o) * stride + c0 + 4) =
        __floats2half2_rn(v6 * inv_sc, v7 * inv_sc);
  }
};

static __device__ __forceinline__ float gdn_fast_exp2(float x) {
  float out;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
  return out;
}

static __device__ __forceinline__ float gdn_fast_silu(float x) {
  return x * __frcp_rn(1.0f + __expf(-x));
}

static __device__ __forceinline__ float gdn_fast_sigmoid(float x) {
  return __frcp_rn(1.0f + __expf(-x));
}

static __device__ __forceinline__ float gdn_fast_softplus(float x) {
  if (x > 20.0f) return x;
  if (x < -20.0f) return __expf(x);
  return __logf(1.0f + __expf(x));
}

// Compact FP16-packed 4-channel CausalConv1D weights + 3-token sliding window
// (vectorized uint2 half4 loads, 16 regs total -> REG <= 64, 8 CTAs/SM).
struct GdnConv4H4 {
  uint2 w0, w1, w2, w3, bias, x0, x1, x2;

  __device__ __forceinline__ void load_weights(const __half* cw,
                                               const __half* cb, int32_t ch0) {
    w0 = __ldg(reinterpret_cast<const uint2*>(
        cw + static_cast<int64_t>(ch0 + 0) * 4));
    w1 = __ldg(reinterpret_cast<const uint2*>(
        cw + static_cast<int64_t>(ch0 + 1) * 4));
    w2 = __ldg(reinterpret_cast<const uint2*>(
        cw + static_cast<int64_t>(ch0 + 2) * 4));
    w3 = __ldg(reinterpret_cast<const uint2*>(
        cw + static_cast<int64_t>(ch0 + 3) * 4));
    bias = (cb != nullptr) ? __ldg(reinterpret_cast<const uint2*>(cb + ch0))
                           : make_uint2(0u, 0u);
  }

  __device__ __forceinline__ void seed(const __half* qkv, const __half* cs_ro,
                                       int64_t cs_off, int32_t bos, int32_t t,
                                       int32_t ch0, int32_t qkv_dim) {
    auto ld_tap = [&](int32_t rel) -> uint2 {
      const int32_t pos = t + rel;
      if (pos >= 0) {
        return __ldg(reinterpret_cast<const uint2*>(
            qkv + static_cast<int64_t>(bos + pos) * qkv_dim + ch0));
      }
      const int32_t ci = pos + 3;
      const half2 h01 = __halves2half2(
          __ldg(cs_ro + cs_off + static_cast<int64_t>(ch0 + 0) * 3 + ci),
          __ldg(cs_ro + cs_off + static_cast<int64_t>(ch0 + 1) * 3 + ci));
      const half2 h23 = __halves2half2(
          __ldg(cs_ro + cs_off + static_cast<int64_t>(ch0 + 2) * 3 + ci),
          __ldg(cs_ro + cs_off + static_cast<int64_t>(ch0 + 3) * 3 + ci));
      return make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                        *reinterpret_cast<const uint32_t*>(&h23));
    };
    x0 = ld_tap(-3);
    x1 = ld_tap(-2);
    x2 = ld_tap(-1);
  }

  __device__ __forceinline__ void step(uint2 x3, float& o0, float& o1,
                                       float& o2, float& o3) {
    const float2 b01 = __half22float2(*reinterpret_cast<const half2*>(&bias.x));
    const float2 b23 = __half22float2(*reinterpret_cast<const half2*>(&bias.y));
    const float2 t0a = __half22float2(*reinterpret_cast<const half2*>(&x0.x));
    const float2 t0b = __half22float2(*reinterpret_cast<const half2*>(&x0.y));
    const float2 t1a = __half22float2(*reinterpret_cast<const half2*>(&x1.x));
    const float2 t1b = __half22float2(*reinterpret_cast<const half2*>(&x1.y));
    const float2 t2a = __half22float2(*reinterpret_cast<const half2*>(&x2.x));
    const float2 t2b = __half22float2(*reinterpret_cast<const half2*>(&x2.y));
    const float2 t3a = __half22float2(*reinterpret_cast<const half2*>(&x3.x));
    const float2 t3b = __half22float2(*reinterpret_cast<const half2*>(&x3.y));
    auto eval1 = [](uint2 w, float a0, float a1, float a2, float a3,
                    float bi) -> float {
      const float2 w01 = __half22float2(*reinterpret_cast<const half2*>(&w.x));
      const float2 w23 = __half22float2(*reinterpret_cast<const half2*>(&w.y));
      return gdn_fast_silu(
          fmaf(a3, w23.y,
               fmaf(a2, w23.x, fmaf(a1, w01.y, fmaf(a0, w01.x, bi)))));
    };
    o0 = eval1(w0, t0a.x, t1a.x, t2a.x, t3a.x, b01.x);
    o1 = eval1(w1, t0a.y, t1a.y, t2a.y, t3a.y, b01.y);
    o2 = eval1(w2, t0b.x, t1b.x, t2b.x, t3b.x, b23.x);
    o3 = eval1(w3, t0b.y, t1b.y, t2b.y, t3b.y, b23.y);
    x0 = x1;
    x1 = x2;
    x2 = x3;
  }
};

// WY Kernel 1: Fused Vectorized Sliding-Window CausalConv1D+SiLU+L2Norm for
// Q, K, V + scalar gates (g, beta). 1 warp processes 4 contiguous tokens of 1
// head via single uint2 (half4) loads, cutting qkv HBM traffic & launches 2x.
__global__ __launch_bounds__(128, 8) void gdn_chunk_prep_qkv_gate_kernel(
    const __half* __restrict__ qkv, const __half* __restrict__ b,
    const __half* __restrict__ a, const __half* __restrict__ conv_weight,
    const __half* __restrict__ conv_bias, const float* __restrict__ a_log,
    const void* __restrict__ dt_bias, const __half* __restrict__ conv_state_ro,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc, __half* __restrict__ q_norm,
    __half* __restrict__ k_norm, __half* __restrict__ v_act,
    float* __restrict__ g_buf, float* __restrict__ beta_buf, int32_t num_seqs,
    int32_t num_tokens, int32_t num_k_heads, int32_t num_v_heads,
    bool dt_bias_fp32) {
  constexpr int32_t kTile = 4;
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t hy = static_cast<int32_t>(blockIdx.y);
  const int32_t tok0 = (static_cast<int32_t>(blockIdx.x) * 4 + warp) * kTile;
  if (tok0 >= num_tokens) return;
  const int32_t tok_end = min(num_tokens, tok0 + kTile);

  const int32_t q_dim = num_k_heads * 128;
  const int32_t qkv_dim = 2 * q_dim + num_v_heads * 128;
  const bool is_q = (hy < num_k_heads);
  const bool is_k = (!is_q && hy < 2 * num_k_heads);
  const int32_t head_idx =
      is_q ? hy : (is_k ? (hy - num_k_heads) : (hy - 2 * num_k_heads));
  const int32_t ch0 = hy * 128 + lane * 4;
  __half* dst_base = is_q ? q_norm : (is_k ? k_norm : v_act);

  GdnConv4H4 conv;
  conv.load_weights(conv_weight, conv_bias, ch0);

  float neg_exp_a = 0.0f;
  float dt_b = 0.0f;
  if (!is_q && !is_k && lane == 0) {
    neg_exp_a = -expf(__ldg(a_log + head_idx));
    dt_b = dt_bias_fp32
               ? __ldg(static_cast<const float*>(dt_bias) + head_idx)
               : __half2float(
                     __ldg(static_cast<const __half*>(dt_bias) + head_idx));
  }

  int32_t seq =
      (num_seqs == 1) ? 0 : gdn_find_seq_for_token(tok0, query_start_loc, num_seqs);
  int32_t bos = __ldg(query_start_loc + seq);
  int32_t eos = __ldg(query_start_loc + seq + 1);
  int32_t slot = __ldg(state_slots + seq);
  if (slot >= 0) {
    conv.seed(qkv, conv_state_ro, static_cast<int64_t>(slot) * qkv_dim * 3, bos,
              tok0 - bos, ch0, qkv_dim);
  }

  for (int32_t tok = tok0; tok < tok_end; ++tok) {
    if (tok >= eos) {
      seq = gdn_find_seq_for_token(tok, query_start_loc, num_seqs);
      bos = __ldg(query_start_loc + seq);
      eos = __ldg(query_start_loc + seq + 1);
      slot = __ldg(state_slots + seq);
      if (slot >= 0) {
        conv.seed(qkv, conv_state_ro, static_cast<int64_t>(slot) * qkv_dim * 3,
                  bos, 0, ch0, qkv_dim);
      }
    }
    const int64_t head_tok = static_cast<int64_t>(head_idx) * num_tokens + tok;
    const int64_t out_off = head_tok * 128 + lane * 4;
    if (slot < 0) {
      __stcs(reinterpret_cast<uint2*>(dst_base + out_off), make_uint2(0u, 0u));
      if (!is_q && !is_k && lane == 0) {
        g_buf[head_tok] = 0.0f;
        beta_buf[head_tok] = 0.0f;
      }
      continue;
    }
    const uint2 x3 = __ldcs(reinterpret_cast<const uint2*>(
        qkv + static_cast<int64_t>(tok) * qkv_dim + ch0));
    float v0, v1, v2, v3;
    conv.step(x3, v0, v1, v2, v3);
    if (is_q || is_k) {
      const float sq =
          warp_reduce_sum(fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3))));
      const float sc =
          is_q ? (rsqrtf(sq + 1e-6f) * 0.08838834764831844f) : rsqrtf(sq + 1e-6f);
      v0 *= sc;
      v1 *= sc;
      v2 *= sc;
      v3 *= sc;
    } else if (lane == 0) {
      const int64_t ab_off = static_cast<int64_t>(tok) * num_v_heads + head_idx;
      g_buf[head_tok] =
          neg_exp_a * gdn_fast_softplus(__half2float(__ldg(a + ab_off)) + dt_b);
      beta_buf[head_tok] = gdn_fast_sigmoid(__half2float(__ldg(b + ab_off)));
    }
    const half2 h01 = __floats2half2_rn(v0, v1);
    const half2 h23 = __floats2half2_rn(v2, v3);
    __stcs(reinterpret_cast<uint2*>(dst_base + out_off),
           make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                      *reinterpret_cast<const uint32_t*>(&h23)));
  }
}

struct __align__(16) GdnPrepApSmem {
  union {
    struct {
      __half s_q[64][136];  // 17,408 B
      __half s_k[64][136];  // 17,408 B -> 34,816 B
    } qk;
    struct {
      float s_A[64][65];  // 16,640 B (odd stride 65 = 0 bank conflicts)
      union {
        __half s_p[64][72];   // 9,216 B
        float s_tmp[32][65];  // 8,320 B (reuses dead s_p -> cuts 6 barriers/vh)
      } scratch;
    } inv;
  };
  float s_g[64];  // 256 B
  float s_b[64];  // 256 B -> Total = 35,328 B <= 48 KiB (2 CTAs/SM on V100!)
};

// Kernel 2: Single-launch GQA-Shared Fused (HMMA Q@K^T & K@K^T + chunk cumsum +
// ex2.approx + 8-warp 8x8->16x16->32x32->64x64 triangular inverse + A_bar & P).
__global__ __launch_bounds__(256, 2) void gdn_chunk_prep_ap_sm70_kernel(
    const __half* __restrict__ q_norm, const __half* __restrict__ k_norm,
    float* __restrict__ g_buf, const float* __restrict__ beta_buf,
    __half* __restrict__ a_bar_out, __half* __restrict__ p_out,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc, int32_t num_tokens,
    int32_t num_k_heads, int32_t num_v_heads) {
  __shared__ alignas(16) uint32_t sm_raw[(sizeof(GdnPrepApSmem) + 3u) / 4u];
  auto& sm = *reinterpret_cast<GdnPrepApSmem*>(sm_raw);

  const int32_t chunk_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t kh = static_cast<int32_t>(blockIdx.y);
  const int32_t seq = static_cast<int32_t>(blockIdx.z);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t bos = __ldg(query_start_loc + seq);
  const int32_t eos = __ldg(query_start_loc + seq + 1);
  const int32_t seq_len = eos - bos;
  const int32_t chunk_off = chunk_idx * 64;
  if (chunk_off >= seq_len || __ldg(state_slots + seq) < 0) {
    return;
  }

  const int32_t chunk_len = min(64, seq_len - chunk_off);
  const int32_t chunk_tok = bos + chunk_off;
  const int32_t gqa = num_v_heads / num_k_heads;
  const int32_t vh_start = kh * gqa;
  const int64_t kh_tok_base = static_cast<int64_t>(kh) * num_tokens + chunk_tok;

  // 1. Stage Q_norm & K_norm ONCE for all GQA-grouped V heads sharing `kh`.
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    const int32_t idx = tid + i * 256;
    const int32_t r = idx >> 4;
    const int32_t c8 = (idx & 15) * 8;
    uint4 qv = make_uint4(0u, 0u, 0u, 0u);
    uint4 kv = make_uint4(0u, 0u, 0u, 0u);
    if (r < chunk_len) {
      const int64_t off = (kh_tok_base + r) * 128 + c8;
      qv = __ldg(reinterpret_cast<const uint4*>(q_norm + off));
      kv = __ldg(reinterpret_cast<const uint4*>(k_norm + off));
    }
    *reinterpret_cast<uint4*>(&sm.qk.s_q[r][c8]) = qv;
    *reinterpret_cast<uint4*>(&sm.qk.s_k[r][c8]) = kv;
  }
  __syncthreads();

  // 2. Simultaneously compute Q@K^T (p0, p1) & K@K^T (k0, k1) with 4-accum HMMA.
  const int32_t mma_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int32_t quad = (lane >> 2) & 3;
  const int32_t rq = warp * 8 + mma_row;
  const int32_t ck0 = quad * 8 + mma_row;
  const int32_t ck1 = 32 + ck0;
  GdnMma8x32 p0, p1, k0, k1;
  p0.zero();
  p1.zero();
  k0.zero();
  k1.zero();
#pragma unroll
  for (int32_t k_off = 0; k_off < 128; k_off += 8) {
    const uint4 qa = *reinterpret_cast<const uint4*>(&sm.qk.s_q[rq][k_off]);
    const uint4 ka = *reinterpret_cast<const uint4*>(&sm.qk.s_k[rq][k_off]);
    const uint4 kb0 = *reinterpret_cast<const uint4*>(&sm.qk.s_k[ck0][k_off]);
    const uint4 kb1 = *reinterpret_cast<const uint4*>(&sm.qk.s_k[ck1][k_off]);
    p0.mma_rc(qa.x, qa.y, kb0.x, kb0.y);
    p1.mma_rc(qa.x, qa.y, kb1.x, kb1.y);
    k0.mma_rc(ka.x, ka.y, kb0.x, kb0.y);
    k1.mma_rc(ka.x, ka.y, kb1.x, kb1.y);
    p0.mma_rc(qa.z, qa.w, kb0.z, kb0.w);
    p1.mma_rc(qa.z, qa.w, kb1.z, kb1.w);
    k0.mma_rc(ka.z, ka.w, kb0.z, kb0.w);
    k1.mma_rc(ka.z, ka.w, kb1.z, kb1.w);
  }
  __syncthreads();

  constexpr float kLog2E = 1.44269504088896340736f;
  const int32_t r_off = ((lane & 16) ? 4 : 0) | (lane & 1);
  const int32_t r0 = warp * 8 + r_off;
  const int32_t r2 = r0 + 2;
  const int32_t c_sub = quad * 8 + (lane & 2);

  for (int32_t vi = 0; vi < gqa; ++vi) {
    const int32_t vh = vh_start + vi;
    const int64_t vh_tok_base =
        static_cast<int64_t>(vh) * num_tokens + chunk_tok;

    if (warp == 0) {
      const int32_t tr0 = lane;
      const int32_t tr1 = lane + 32;
      float gv0 = (tr0 < chunk_len) ? __ldg(g_buf + vh_tok_base + tr0) : 0.0f;
      float gv1 = (tr1 < chunk_len) ? __ldg(g_buf + vh_tok_base + tr1) : 0.0f;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const float n0 = __shfl_up_sync(0xFFFFFFFFu, gv0, d);
        const float n1 = __shfl_up_sync(0xFFFFFFFFu, gv1, d);
        if (lane >= d) {
          gv0 += n0;
          gv1 += n1;
        }
      }
      gv1 += __shfl_sync(0xFFFFFFFFu, gv0, 31);
      sm.s_g[tr0] = gv0 * kLog2E;
      sm.s_g[tr1] = gv1 * kLog2E;
      if (tr0 < chunk_len) g_buf[vh_tok_base + tr0] = gv0;
      if (tr1 < chunk_len) g_buf[vh_tok_base + tr1] = gv1;
    } else if (warp == 1) {
      sm.s_b[lane] =
          (lane < chunk_len) ? __ldg(beta_buf + vh_tok_base + lane) : 0.0f;
      sm.s_b[lane + 32] = (lane + 32 < chunk_len)
                              ? __ldg(beta_buf + vh_tok_base + lane + 32)
                              : 0.0f;
    }
    __syncthreads();

    const float gr0 = sm.s_g[r0];
    const float gr2 = sm.s_g[r2];
    const float br0 = sm.s_b[r0];
    const float br2 = sm.s_b[r2];

    auto stage_pk = [&](const GdnMma8x32& pa, const GdnMma8x32& ka,
                        int32_t c_half) {
      const int32_t cb = c_half + c_sub;
      const float gc0 = sm.s_g[cb + 0];
      const float gc1 = sm.s_g[cb + 1];
      const float gc4 = sm.s_g[cb + 4];
      const float gc5 = sm.s_g[cb + 5];
      const float gf00 = (r0 >= cb + 0) ? gdn_fast_exp2(gr0 - gc0) : 0.0f;
      const float gf01 = (r0 >= cb + 1) ? gdn_fast_exp2(gr0 - gc1) : 0.0f;
      const float gf20 = (r2 >= cb + 0) ? gdn_fast_exp2(gr2 - gc0) : 0.0f;
      const float gf21 = (r2 >= cb + 1) ? gdn_fast_exp2(gr2 - gc1) : 0.0f;
      const float gf04 = (r0 >= cb + 4) ? gdn_fast_exp2(gr0 - gc4) : 0.0f;
      const float gf05 = (r0 >= cb + 5) ? gdn_fast_exp2(gr0 - gc5) : 0.0f;
      const float gf24 = (r2 >= cb + 4) ? gdn_fast_exp2(gr2 - gc4) : 0.0f;
      const float gf25 = (r2 >= cb + 5) ? gdn_fast_exp2(gr2 - gc5) : 0.0f;

      *reinterpret_cast<half2*>(&sm.inv.scratch.s_p[r0][cb + 0]) =
          __floats2half2_rn((r0 >= cb + 0) ? (pa.v0 * gf00) : 0.0f,
                            (r0 >= cb + 1) ? (pa.v1 * gf01) : 0.0f);
      *reinterpret_cast<half2*>(&sm.inv.scratch.s_p[r2][cb + 0]) =
          __floats2half2_rn((r2 >= cb + 0) ? (pa.v2 * gf20) : 0.0f,
                            (r2 >= cb + 1) ? (pa.v3 * gf21) : 0.0f);
      *reinterpret_cast<half2*>(&sm.inv.scratch.s_p[r0][cb + 4]) =
          __floats2half2_rn((r0 >= cb + 4) ? (pa.v4 * gf04) : 0.0f,
                            (r0 >= cb + 5) ? (pa.v5 * gf05) : 0.0f);
      *reinterpret_cast<half2*>(&sm.inv.scratch.s_p[r2][cb + 4]) =
          __floats2half2_rn((r2 >= cb + 4) ? (pa.v6 * gf24) : 0.0f,
                            (r2 >= cb + 5) ? (pa.v7 * gf25) : 0.0f);

      auto init_a = [&](int32_t r, int32_t c, float br, float kv,
                        float gf) -> float {
        if (r == c) return 1.0f;
        if (r > c && r < chunk_len && c < chunk_len) return -br * kv * gf;
        return 0.0f;
      };
      sm.inv.s_A[r0][cb + 0] = init_a(r0, cb + 0, br0, ka.v0, gf00);
      sm.inv.s_A[r0][cb + 1] = init_a(r0, cb + 1, br0, ka.v1, gf01);
      sm.inv.s_A[r2][cb + 0] = init_a(r2, cb + 0, br2, ka.v2, gf20);
      sm.inv.s_A[r2][cb + 1] = init_a(r2, cb + 1, br2, ka.v3, gf21);
      sm.inv.s_A[r0][cb + 4] = init_a(r0, cb + 4, br0, ka.v4, gf04);
      sm.inv.s_A[r0][cb + 5] = init_a(r0, cb + 5, br0, ka.v5, gf05);
      sm.inv.s_A[r2][cb + 4] = init_a(r2, cb + 4, br2, ka.v6, gf24);
      sm.inv.s_A[r2][cb + 5] = init_a(r2, cb + 5, br2, ka.v7, gf25);
    };
    stage_pk(p0, k0, 0);
    stage_pk(p1, k1, 32);
    __syncthreads();

#pragma unroll
    for (int32_t i = 0; i < 2; ++i) {
      const int32_t idx = tid + i * 256;
      const int32_t r = idx >> 3;
      const int32_t c0 = (idx & 7) * 8;
      if (r < chunk_len) {
        *reinterpret_cast<uint4*>(p_out + (vh_tok_base + r) * 64 + c0) =
            *reinterpret_cast<const uint4*>(&sm.inv.scratch.s_p[r][c0]);
      }
    }

    // 4a-1: All 8 warps invert eight 8x8 diagonal blocks in parallel.
    {
      const int32_t base = warp * 8;
#pragma unroll
      for (int32_t i = 1; i < 8; ++i) {
        const int32_t r = base + i;
        const float a_rc = (lane < i) ? sm.inv.s_A[r][base + lane] : 0.0f;
        float sum = 0.0f;
#pragma unroll
        for (int32_t m = 1; m < i; ++m) {
          const float nl = __shfl_sync(0xFFFFFFFFu, a_rc, m);
          if (lane < m) {
            sum = __fmaf_rn(nl, sm.inv.s_A[base + m][base + lane], sum);
          }
        }
        if (lane < i) sm.inv.s_A[r][base + lane] = a_rc + sum;
        __syncwarp(0xFFFFFFFFu);
      }
    }
    __syncthreads();  // Also completes scratch.s_p flush before s_tmp reuse.

    // 4a-2: Merge 8x8 -> four 16x16 blocks via s_tmp (triangular bounds).
    {
      const int32_t blk = tid >> 6;
      const int32_t lr = (tid >> 3) & 7;
      const int32_t lc = tid & 7;
      const int32_t b0 = blk * 16;
      float t = sm.inv.s_A[b0 + 8 + lr][b0 + lc];
      for (int32_t m = lc + 1; m < 8; ++m) {
        t = __fmaf_rn(sm.inv.s_A[b0 + 8 + lr][b0 + m],
                      sm.inv.s_A[b0 + m][b0 + lc], t);
      }
      sm.inv.scratch.s_tmp[blk * 8 + lr][lc] = t;
      __syncthreads();
      float a = t;
      for (int32_t m = 0; m < lr; ++m) {
        a = __fmaf_rn(sm.inv.s_A[b0 + 8 + lr][b0 + 8 + m],
                      sm.inv.scratch.s_tmp[blk * 8 + m][lc], a);
      }
      sm.inv.s_A[b0 + 8 + lr][b0 + lc] = a;
      __syncthreads();
    }

    // 4b: Merge 16x16 -> two 32x32 blocks via s_tmp (triangular bounds).
    {
      const int32_t lr = tid >> 4;
      const int32_t lc = tid & 15;
      float t10 = sm.inv.s_A[16 + lr][lc];
      float t32 = sm.inv.s_A[48 + lr][32 + lc];
      for (int32_t m = lc + 1; m < 16; ++m) {
        t10 = __fmaf_rn(sm.inv.s_A[16 + lr][m], sm.inv.s_A[m][lc], t10);
        t32 = __fmaf_rn(sm.inv.s_A[48 + lr][32 + m],
                        sm.inv.s_A[32 + m][32 + lc], t32);
      }
      sm.inv.scratch.s_tmp[lr][lc] = t10;
      sm.inv.scratch.s_tmp[16 + lr][lc] = t32;
      __syncthreads();
      float a10 = t10;
      float a32 = t32;
      for (int32_t m = 0; m < lr; ++m) {
        a10 = __fmaf_rn(sm.inv.s_A[16 + lr][16 + m],
                        sm.inv.scratch.s_tmp[m][lc], a10);
        a32 = __fmaf_rn(sm.inv.s_A[48 + lr][48 + m],
                        sm.inv.scratch.s_tmp[16 + m][lc], a32);
      }
      sm.inv.s_A[16 + lr][lc] = a10;
      sm.inv.s_A[48 + lr][32 + lc] = a32;
      __syncthreads();
    }

    // 4c: Merge 32x32 -> 64x64 via s_tmp (triangular bounds).
    {
      const int32_t lr = tid >> 3;
      const int32_t c_base = (tid & 7) * 4;
      float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
      for (int32_t m = c_base; m < 32; ++m) {
        const float lhs = sm.inv.s_A[32 + lr][m];
        t0 = __fmaf_rn(lhs, sm.inv.s_A[m][c_base + 0], t0);
        t1 = __fmaf_rn(lhs, sm.inv.s_A[m][c_base + 1], t1);
        t2 = __fmaf_rn(lhs, sm.inv.s_A[m][c_base + 2], t2);
        t3 = __fmaf_rn(lhs, sm.inv.s_A[m][c_base + 3], t3);
      }
      sm.inv.scratch.s_tmp[lr][c_base + 0] = t0;
      sm.inv.scratch.s_tmp[lr][c_base + 1] = t1;
      sm.inv.scratch.s_tmp[lr][c_base + 2] = t2;
      sm.inv.scratch.s_tmp[lr][c_base + 3] = t3;
      __syncthreads();
      float m0 = t0, m1 = t1, m2 = t2, m3 = t3;
      for (int32_t m = 0; m < lr; ++m) {
        const float lhs = sm.inv.s_A[32 + lr][32 + m];
        m0 = __fmaf_rn(lhs, sm.inv.scratch.s_tmp[m][c_base + 0], m0);
        m1 = __fmaf_rn(lhs, sm.inv.scratch.s_tmp[m][c_base + 1], m1);
        m2 = __fmaf_rn(lhs, sm.inv.scratch.s_tmp[m][c_base + 2], m2);
        m3 = __fmaf_rn(lhs, sm.inv.scratch.s_tmp[m][c_base + 3], m3);
      }
      sm.inv.s_A[32 + lr][c_base + 0] = m0;
      sm.inv.s_A[32 + lr][c_base + 1] = m1;
      sm.inv.s_A[32 + lr][c_base + 2] = m2;
      sm.inv.s_A[32 + lr][c_base + 3] = m3;
      __syncthreads();
    }

    // 5. Scale damped inverse A -> A_bar = A[r, c] * beta[c] & write uint4.
#pragma unroll
    for (int32_t i = 0; i < 2; ++i) {
      const int32_t idx = tid + i * 256;
      const int32_t r = idx >> 3;
      const int32_t c0 = (idx & 7) * 8;
      if (r < chunk_len) {
        auto eval_ab = [&](int32_t c) -> float {
          const float v =
              (r >= c && c < chunk_len) ? (sm.inv.s_A[r][c] * sm.s_b[c]) : 0.0f;
          return fminf(fmaxf(v, -65504.0f), 65504.0f);
        };
        const half2 h01 = __floats2half2_rn(eval_ab(c0 + 0), eval_ab(c0 + 1));
        const half2 h23 = __floats2half2_rn(eval_ab(c0 + 2), eval_ab(c0 + 3));
        const half2 h45 = __floats2half2_rn(eval_ab(c0 + 4), eval_ab(c0 + 5));
        const half2 h67 = __floats2half2_rn(eval_ab(c0 + 6), eval_ab(c0 + 7));
        *reinterpret_cast<uint4*>(a_bar_out + (vh_tok_base + r) * 64 + c0) =
            make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                       *reinterpret_cast<const uint32_t*>(&h23),
                       *reinterpret_cast<const uint32_t*>(&h45),
                       *reinterpret_cast<const uint32_t*>(&h67));
      }
    }
    if (vi + 1 < gqa) __syncthreads();
  }
}

template <int kSlices>
struct __align__(16) GdnRecurrentSmem {
  __half s_k[64][136];           // 17,408 B
  __half s_q[64][136];           // 17,408 B
  __half s_ap[64][72];           //  9,216 B (holds A_bar, then P)
  __half s_h[kSlices][128][32];  //  8,192 B * kSlices (0 3-way conflicts!)
  __half s_v[kSlices][64][32];   //  4,096 B * kSlices (uint4 stage_v!)
  __half s_vd[kSlices][64][32];  //  4,096 B * kSlices
  float s_gexp[64];              //    256 B
  float s_grev[64];              //    256 B
  float warp_max[kSlices][8][4]; //    128 B * kSlices
};
static_assert(sizeof(GdnRecurrentSmem<1>) <= 65536u, "1-slice SMEM <= 64 KiB");
static_assert(sizeof(GdnRecurrentSmem<2>) <= 98304u, "2-slice SMEM <= 96 KiB");

// Kernel 3: 80-CTA Software-Pipelined Volta HMMA884 Inter-Chunk Recurrence
//   ScheduleMode 0: Exact 80-CTA schedule for H_v == 12 (mixed bv=24/16, 1 wave)
//   ScheduleMode 1: bv=16 (8 CTAs/head, H_v <= 10 & H_v != 8, B=1)
//   ScheduleMode 2: bv=32 (4 CTAs/head, H_v >= 16 or B >= 2)
//   ScheduleMode 3: Exact 80-CTA schedule for H_v == 8  (8x10, bv=16/8, 1 wave)
//   ScheduleMode 4: Exact 80-CTA schedule for H_v == 24 (dual-slice bv=48/40/32)
// Uses MMA_884_CR (zero K transpose), chunk-ahead register prefetch, dynamic
// zero-extra-barrier H_old scaling, exact FP32 pre-RMSNorm O staging, lmem==0!
template <bool StateVK, int ScheduleMode>
__global__ __launch_bounds__(256, 1) void gdn_chunk_recurrent_sm70_kernel(
    const __half* __restrict__ q_norm, const __half* __restrict__ k_norm,
    const __half* __restrict__ v_act, const __half* __restrict__ a_bar,
    const __half* __restrict__ p_mat, const float* __restrict__ g_cum_buf,
    float* __restrict__ ssm_state, float* __restrict__ o_f32,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc, int32_t num_tokens,
    int32_t num_k_heads, int32_t num_v_heads) {
  constexpr bool kDual = (ScheduleMode == 4);
  constexpr int kSlices = kDual ? 2 : 1;
  constexpr int kS1 = kDual ? 1 : 0;
  extern __shared__ __align__(16) char raw_smem[];
  auto& sm = *reinterpret_cast<GdnRecurrentSmem<kSlices>*>(raw_smem);

  const int32_t cta_id = static_cast<int32_t>(blockIdx.x);
  const int32_t seq = static_cast<int32_t>(blockIdx.y);
  int32_t vh = 0, col_start = 0, bv = 16;
  if constexpr (ScheduleMode == 2) {
    vh = cta_id >> 2;
    col_start = (cta_id & 3) * 32;
    bv = 32;
  } else if constexpr (ScheduleMode == 1) {
    vh = cta_id >> 3;
    col_start = (cta_id & 7) * 16;
    bv = 16;
  } else if constexpr (ScheduleMode == 3) {
    // Exact 80-CTA schedule for H_v == 8 (8 heads x 10 CTAs: 6x16 + 4x8 = 128).
    vh = cta_id / 10;
    const int32_t s = cta_id - vh * 10;
    col_start = (s < 6) ? (s * 16) : (96 + (s - 6) * 8);
    bv = (s < 6) ? 16 : 8;
  } else if constexpr (ScheduleMode == 4) {
    // Exact 80-CTA dual-slice schedule for H_v == 24 (27B TP2, 1.0 wave!):
    // Heads 0..15: 3 CTAs/head (48, 40, 40 = 128) = 48 CTAs (dual-slice)
    // Heads 16..23: 4 CTAs/head (32, 32, 32, 32)  = 32 CTAs (single-slice)
    if (cta_id < 48) {
      vh = cta_id / 3;
      const int32_t s = cta_id - vh * 3;
      col_start = (s == 0) ? 0 : (48 + (s - 1) * 40);
      bv = (s == 0) ? 48 : 40;
    } else {
      const int32_t rem = cta_id - 48;
      vh = 16 + (rem >> 2);
      col_start = (rem & 3) * 32;
      bv = 32;
    }
  } else {
    // Exact 80-CTA decomposition across all 80 V100 SMs for H_v == 12:
    if (cta_id < 56) {
      vh = cta_id / 7;
      const int32_t s = cta_id - vh * 7;
      col_start = (s < 2) ? (s * 24) : (48 + (s - 2) * 16);
      bv = (s < 2) ? 24 : 16;
    } else {
      const int32_t rem = cta_id - 56;
      vh = 8 + rem / 6;
      const int32_t s = rem % 6;
      col_start = (s < 4) ? (s * 24) : (96 + (s - 4) * 16);
      bv = (s < 4) ? 24 : 16;
    }
  }
  const int32_t bv0 = min(bv, 32);
  const int32_t bv1 = kDual ? max(0, bv - 32) : 0;
  const bool has_b = kDual && (bv1 > 0);

  const int32_t bos = __ldg(query_start_loc + seq);
  const int32_t eos = __ldg(query_start_loc + seq + 1);
  const int32_t seq_len = eos - bos;
  if (seq_len <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t slot = __ldg(state_slots + seq);
  if (slot < 0) {
    for (int32_t t = 0; t < seq_len; ++t) {
      if (tid < bv) {
        o_f32[(static_cast<int64_t>(vh) * num_tokens + bos + t) * 128 +
              col_start + tid] = 0.0f;
      }
    }
    return;
  }

  const int32_t kh = vh / (num_v_heads / num_k_heads);
  const int32_t quad = (lane >> 2) & 3;
  const int32_t mma_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int32_t r_off = ((lane & 16) ? 4 : 0) | (lane & 1);
  const int32_t c_b = quad * 8 + (lane & 2);
  const int32_t vn_col = quad * 8 + ((lane & 16) ? 4 : 0);
  const int32_t vk = lane & 3;
  const int32_t am = (lane & 16) ? 4 : 0;
  const int32_t kb0 = warp * 16 + am;
  const int32_t kb1 = warp * 16 + 8 + am;

  float* st_head = ssm_state + (static_cast<int64_t>(slot) * num_v_heads + vh) *
                                   (128LL * 128LL);

  GdnMma8x32 h0, h1, h2, h3;
  {
    auto load_h_tile = [&](GdnMma8x32& acc, int32_t kb, int32_t c_off,
                           int32_t s_bv) {
      const int32_t kr0 = kb + r_off, kr2 = kr0 + 2;
      auto rd = [&](int32_t kr, int32_t vc) -> float {
        if (vc >= s_bv) return 0.0f;
        const int32_t gc = c_off + vc;
        return StateVK ? __ldg(st_head + static_cast<int64_t>(gc) * 128 + kr)
                       : __ldg(st_head + static_cast<int64_t>(kr) * 128 + gc);
      };
      acc.v0 = rd(kr0, c_b + 0); acc.v1 = rd(kr0, c_b + 1);
      acc.v2 = rd(kr2, c_b + 0); acc.v3 = rd(kr2, c_b + 1);
      acc.v4 = rd(kr0, c_b + 4); acc.v5 = rd(kr0, c_b + 5);
      acc.v6 = rd(kr2, c_b + 4); acc.v7 = rd(kr2, c_b + 5);
    };
    load_h_tile(h0, warp * 16, col_start, bv0);
    load_h_tile(h1, warp * 16 + 8, col_start, bv0);
    const float qm0 = quad_reduce_max_abs(fmaxf(h0.max_abs(), h1.max_abs()));
    if ((lane & 19) == 0) {
      sm.warp_max[0][warp][quad] = qm0;
    }
    if constexpr (kDual) {
      if (has_b) {
        load_h_tile(h2, warp * 16, col_start + 32, bv1);
        load_h_tile(h3, warp * 16 + 8, col_start + 32, bv1);
        const float qm1 = quad_reduce_max_abs(fmaxf(h2.max_abs(), h3.max_abs()));
        if ((lane & 19) == 0) {
          sm.warp_max[kS1][warp][quad] = qm1;
        }
      }
    }
  }

  // Explicit scalar prefetch registers (ZERO arrays -> guaranteed lmem == 0!).
  uint4 kv_pre0, kv_pre1, kv_pre2, kv_pre3;
  uint4 qv_pre0, qv_pre1, qv_pre2, qv_pre3;
  uint4 av_pre0, av_pre1;
  uint4 vv_pre = make_uint4(0u, 0u, 0u, 0u);
  uint4 vv1_pre = make_uint4(0u, 0u, 0u, 0u);
  float g0_pre = 0.0f, g1_pre = 0.0f;

  auto prefetch_chunk = [&](int32_t chunk_tok, int32_t chunk_valid) {
    const int64_t vh_base = static_cast<int64_t>(vh) * num_tokens + chunk_tok;
    const int64_t kh_base = static_cast<int64_t>(kh) * num_tokens + chunk_tok;
    if (warp == 0) {
      g0_pre = __ldg(g_cum_buf + vh_base + min(lane, chunk_valid - 1));
      g1_pre = __ldg(g_cum_buf + vh_base + min(lane + 32, chunk_valid - 1));
    }
    auto load_qk_slot = [&](int32_t slot_i, uint4& k_dst, uint4& q_dst) {
      const int32_t idx = tid + slot_i * 256;
      const int32_t r = idx >> 4, c8 = (idx & 15) * 8;
      if (r < chunk_valid) {
        const int64_t off = (kh_base + r) * 128 + c8;
        k_dst = __ldg(reinterpret_cast<const uint4*>(k_norm + off));
        q_dst = __ldg(reinterpret_cast<const uint4*>(q_norm + off));
      } else {
        k_dst = make_uint4(0u, 0u, 0u, 0u);
        q_dst = make_uint4(0u, 0u, 0u, 0u);
      }
    };
    load_qk_slot(0, kv_pre0, qv_pre0);
    load_qk_slot(1, kv_pre1, qv_pre1);
    load_qk_slot(2, kv_pre2, qv_pre2);
    load_qk_slot(3, kv_pre3, qv_pre3);
    const int32_t r0 = tid >> 3, c0 = (tid & 7) * 8;
    const int32_t r1 = (tid + 256) >> 3, c1 = ((tid + 256) & 7) * 8;
    av_pre0 = (r0 < chunk_valid)
                  ? __ldg(reinterpret_cast<const uint4*>(a_bar + (vh_base + r0) * 64 + c0))
                  : make_uint4(0u, 0u, 0u, 0u);
    av_pre1 = (r1 < chunk_valid)
                  ? __ldg(reinterpret_cast<const uint4*>(a_bar + (vh_base + r1) * 64 + c1))
                  : make_uint4(0u, 0u, 0u, 0u);
    const int32_t vr = tid >> 2, vc8 = (tid & 3) * 8;
    vv_pre = (vr < chunk_valid && vc8 < bv0)
                 ? __ldg(reinterpret_cast<const uint4*>(
                       v_act + (vh_base + vr) * 128 + col_start + vc8))
                 : make_uint4(0u, 0u, 0u, 0u);
    if constexpr (kDual) {
      if (has_b) {
        vv1_pre = (vr < chunk_valid && vc8 < bv1)
                      ? __ldg(reinterpret_cast<const uint4*>(
                            v_act + (vh_base + vr) * 128 + col_start + 32 + vc8))
                      : make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  prefetch_chunk(bos, min(64, seq_len));
  __syncthreads();  // Ensures sm.warp_max is visible for chunk 0!

  constexpr float kLog2E = 1.44269504088896340736f;
  const int32_t num_iters = (seq_len + 63) >> 6;
  const int32_t sb = warp * 8;
  const int32_t sr0 = sb + r_off;
  const int32_t sr2 = sr0 + 2;

  auto clamp_f2h2 = [](float a, float b) -> half2 {
    return __floats2half2_rn(fminf(fmaxf(a, -65504.0f), 65504.0f),
                             fminf(fmaxf(b, -65504.0f), 65504.0f));
  };
  auto slice_q_scale = [&](int32_t sl, float& sc, float& inv_sc, bool& has_h) {
    const float qm = fmaxf(
        fmaxf(fmaxf(sm.warp_max[sl][0][quad], sm.warp_max[sl][1][quad]),
              fmaxf(sm.warp_max[sl][2][quad], sm.warp_max[sl][3][quad])),
        fmaxf(fmaxf(sm.warp_max[sl][4][quad], sm.warp_max[sl][5][quad]),
              fmaxf(sm.warp_max[sl][6][quad], sm.warp_max[sl][7][quad])));
    sc = (qm > 1e-30f) ? (qm * (1.0f / 64.0f)) : 0.0f;
    inv_sc = (qm > 1e-30f) ? (64.0f / qm) : 0.0f;
    has_h = (__any_sync(0xFFFFFFFFu, qm > 1e-30f) != 0);
  };

  for (int32_t i_s = 0; i_s < num_iters; ++i_s) {
    const int32_t left = bos + i_s * 64;
    const int32_t valid_len = min(64, eos - left);
    const int64_t vh_tok_base = static_cast<int64_t>(vh) * num_tokens + left;

    // Zero-extra-barrier per-8-col quad dynamic H_old scale (bit-invariant
    // across ScheduleModes 0..4 because all slices tile V in multiples of 8).
    float s_scale0 = 0.0f, inv_s_scale0 = 0.0f;
    bool cta_has_h0 = false;
    slice_q_scale(0, s_scale0, inv_s_scale0, cta_has_h0);
    float s_scale1 = 0.0f, inv_s_scale1 = 0.0f;
    bool cta_has_h1 = false;
    if constexpr (kDual) {
      if (has_b) slice_q_scale(1, s_scale1, inv_s_scale1, cta_has_h1);
    }

    // 1. Stage prefetched K, Q, A_bar, V, g + scaled H_old in ONE barrier!
    if (warp == 0) {
      const int32_t r0 = lane, r1 = lane + 32;
      const float g_last = __shfl_sync(0xFFFFFFFFu, g1_pre, 31);
      sm.s_gexp[r0] = gdn_fast_exp2(g0_pre * kLog2E);
      sm.s_gexp[r1] = gdn_fast_exp2(g1_pre * kLog2E);
      sm.s_grev[r0] =
          (r0 < valid_len) ? gdn_fast_exp2((g_last - g0_pre) * kLog2E) : 0.0f;
      sm.s_grev[r1] =
          (r1 < valid_len) ? gdn_fast_exp2((g_last - g1_pre) * kLog2E) : 0.0f;
    }
    auto stage_qk_slot = [&](int32_t slot_i, uint4 kv, uint4 qv) {
      const int32_t idx = tid + slot_i * 256;
      const int32_t r = idx >> 4, c8 = (idx & 15) * 8;
      *reinterpret_cast<uint4*>(&sm.s_k[r][c8]) = kv;
      *reinterpret_cast<uint4*>(&sm.s_q[r][c8]) = qv;
    };
    stage_qk_slot(0, kv_pre0, qv_pre0);
    stage_qk_slot(1, kv_pre1, qv_pre1);
    stage_qk_slot(2, kv_pre2, qv_pre2);
    stage_qk_slot(3, kv_pre3, qv_pre3);
    *reinterpret_cast<uint4*>(&sm.s_ap[tid >> 3][(tid & 7) * 8]) = av_pre0;
    *reinterpret_cast<uint4*>(&sm.s_ap[(tid + 256) >> 3][((tid + 256) & 7) * 8]) = av_pre1;
    auto stage_v = [&](int32_t sl, uint4 vv) {
      *reinterpret_cast<uint4*>(&sm.s_v[sl][tid >> 2][(tid & 3) * 8]) = vv;
    };
    stage_v(0, vv_pre);
    if (cta_has_h0) {
      h0.store_scaled_half_smem(&sm.s_h[0][0][0], 32, warp * 16 + 0, r_off, r_off + 2, c_b, inv_s_scale0);
      h1.store_scaled_half_smem(&sm.s_h[0][0][0], 32, warp * 16 + 8, r_off, r_off + 2, c_b, inv_s_scale0);
    }
    if constexpr (kDual) {
      if (has_b) {
        stage_v(1, vv1_pre);
        if (cta_has_h1) {
          h2.store_scaled_half_smem(&sm.s_h[kS1][0][0], 32, warp * 16 + 0, r_off, r_off + 2, c_b, inv_s_scale1);
          h3.store_scaled_half_smem(&sm.s_h[kS1][0][0], 32, warp * 16 + 8, r_off, r_off + 2, c_b, inv_s_scale1);
        }
      }
    }
    __syncthreads();  // Barrier #1

    // 2. u = V - (g_exp * s_scale) * (K @ s_H_old), while prefetching P!
    uint4 p_pre0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 p_pre1 = make_uint4(0u, 0u, 0u, 0u);
    {
      const int32_t pr0 = tid >> 3, pc0 = (tid & 7) * 8;
      const int32_t pr1 = (tid + 256) >> 3, pc1 = ((tid + 256) & 7) * 8;
      if (pr0 < valid_len) p_pre0 = __ldg(reinterpret_cast<const uint4*>(p_mat + (vh_tok_base + pr0) * 64 + pc0));
      if (pr1 < valid_len) p_pre1 = __ldg(reinterpret_cast<const uint4*>(p_mat + (vh_tok_base + pr1) * 64 + pc1));
    }
    auto run_step2 = [&](int32_t sl, float s_sc) {
      GdnMma8x32 u_acc;
      u_acc.zero();
      if constexpr (!kDual) {
        GdnMma8x32 u_acc1;
        u_acc1.zero();
#pragma unroll
        for (int32_t k_off = 0; k_off < 128; k_off += 8) {
          const uint4 ka = *reinterpret_cast<const uint4*>(&sm.s_k[sb + mma_row][k_off]);
          const uint2 hb0 = *reinterpret_cast<const uint2*>(&sm.s_h[sl][k_off + vk][vn_col]);
          const uint2 hb1 = *reinterpret_cast<const uint2*>(&sm.s_h[sl][k_off + 4 + vk][vn_col]);
          u_acc.mma_rr(ka.x, ka.y, hb0.x, hb0.y);
          u_acc1.mma_rr(ka.z, ka.w, hb1.x, hb1.y);
        }
        u_acc.v0 += u_acc1.v0; u_acc.v1 += u_acc1.v1;
        u_acc.v2 += u_acc1.v2; u_acc.v3 += u_acc1.v3;
        u_acc.v4 += u_acc1.v4; u_acc.v5 += u_acc1.v5;
        u_acc.v6 += u_acc1.v6; u_acc.v7 += u_acc1.v7;
      } else {
#pragma unroll
        for (int32_t k_off = 0; k_off < 128; k_off += 4) {
          const uint2 ka = *reinterpret_cast<const uint2*>(&sm.s_k[sb + mma_row][k_off]);
          const uint2 hb = *reinterpret_cast<const uint2*>(&sm.s_h[sl][k_off + vk][vn_col]);
          u_acc.mma_rr(ka.x, ka.y, hb.x, hb.y);
        }
      }
      if (s_sc > 0.0f) {
        const float ge0 = sm.s_gexp[sr0] * s_sc, ge2 = sm.s_gexp[sr2] * s_sc;
        const float2 v01 = __half22float2(*reinterpret_cast<const half2*>(&sm.s_v[sl][sr0][c_b + 0]));
        const float2 v23 = __half22float2(*reinterpret_cast<const half2*>(&sm.s_v[sl][sr2][c_b + 0]));
        const float2 v45 = __half22float2(*reinterpret_cast<const half2*>(&sm.s_v[sl][sr0][c_b + 4]));
        const float2 v67 = __half22float2(*reinterpret_cast<const half2*>(&sm.s_v[sl][sr2][c_b + 4]));
        *reinterpret_cast<half2*>(&sm.s_v[sl][sr0][c_b + 0]) = clamp_f2h2(v01.x - ge0 * u_acc.v0, v01.y - ge0 * u_acc.v1);
        *reinterpret_cast<half2*>(&sm.s_v[sl][sr2][c_b + 0]) = clamp_f2h2(v23.x - ge2 * u_acc.v2, v23.y - ge2 * u_acc.v3);
        *reinterpret_cast<half2*>(&sm.s_v[sl][sr0][c_b + 4]) = clamp_f2h2(v45.x - ge0 * u_acc.v4, v45.y - ge0 * u_acc.v5);
        *reinterpret_cast<half2*>(&sm.s_v[sl][sr2][c_b + 4]) = clamp_f2h2(v67.x - ge2 * u_acc.v6, v67.y - ge2 * u_acc.v7);
      }
    };
    if (cta_has_h0) run_step2(0, s_scale0);
    if constexpr (kDual) {
      if (cta_has_h1) run_step2(1, s_scale1);
    }
    if (cta_has_h0 || cta_has_h1) __syncthreads();  // Barrier #2 (CTA-uniform!)

    // 3. vd = A_bar @ u, then store vd -> s_vd, vn = vd * grev -> s_v, P -> s_ap!
    auto run_vd = [&](int32_t sl, GdnMma8x32& acc) {
      acc.zero();
      if constexpr (!kDual) {
        GdnMma8x32 acc1;
        acc1.zero();
#pragma unroll
        for (int32_t k_off = 0; k_off < 64; k_off += 8) {
          const uint4 aa = *reinterpret_cast<const uint4*>(&sm.s_ap[sb + mma_row][k_off]);
          const uint2 ub0 = *reinterpret_cast<const uint2*>(&sm.s_v[sl][k_off + vk][vn_col]);
          const uint2 ub1 = *reinterpret_cast<const uint2*>(&sm.s_v[sl][k_off + 4 + vk][vn_col]);
          acc.mma_rr(aa.x, aa.y, ub0.x, ub0.y);
          acc1.mma_rr(aa.z, aa.w, ub1.x, ub1.y);
        }
        acc.v0 += acc1.v0; acc.v1 += acc1.v1; acc.v2 += acc1.v2; acc.v3 += acc1.v3;
        acc.v4 += acc1.v4; acc.v5 += acc1.v5; acc.v6 += acc1.v6; acc.v7 += acc1.v7;
      } else {
#pragma unroll
        for (int32_t k_off = 0; k_off < 64; k_off += 4) {
          const uint2 aa = *reinterpret_cast<const uint2*>(&sm.s_ap[sb + mma_row][k_off]);
          const uint2 ub = *reinterpret_cast<const uint2*>(&sm.s_v[sl][k_off + vk][vn_col]);
          acc.mma_rr(aa.x, aa.y, ub.x, ub.y);
        }
      }
    };
    GdnMma8x32 vd_acc0, vd_acc1;
    run_vd(0, vd_acc0);
    if constexpr (kDual) {
      if (has_b) run_vd(1, vd_acc1);
    }
    __syncthreads();
    {
      const float grv0 = sm.s_grev[sr0], grv2 = sm.s_grev[sr2];
      auto store_vd_vn = [&](int32_t sl, const GdnMma8x32& a) {
        *reinterpret_cast<half2*>(&sm.s_vd[sl][sr0][c_b + 0]) = clamp_f2h2(a.v0, a.v1);
        *reinterpret_cast<half2*>(&sm.s_vd[sl][sr2][c_b + 0]) = clamp_f2h2(a.v2, a.v3);
        *reinterpret_cast<half2*>(&sm.s_vd[sl][sr0][c_b + 4]) = clamp_f2h2(a.v4, a.v5);
        *reinterpret_cast<half2*>(&sm.s_vd[sl][sr2][c_b + 4]) = clamp_f2h2(a.v6, a.v7);
        *reinterpret_cast<half2*>(&sm.s_v[sl][sr0][c_b + 0]) = clamp_f2h2(a.v0 * grv0, a.v1 * grv0);
        *reinterpret_cast<half2*>(&sm.s_v[sl][sr2][c_b + 0]) = clamp_f2h2(a.v2 * grv2, a.v3 * grv2);
        *reinterpret_cast<half2*>(&sm.s_v[sl][sr0][c_b + 4]) = clamp_f2h2(a.v4 * grv0, a.v5 * grv0);
        *reinterpret_cast<half2*>(&sm.s_v[sl][sr2][c_b + 4]) = clamp_f2h2(a.v6 * grv2, a.v7 * grv2);
      };
      store_vd_vn(0, vd_acc0);
      if constexpr (kDual) {
        if (has_b) store_vd_vn(1, vd_acc1);
      }
      *reinterpret_cast<uint4*>(&sm.s_ap[tid >> 3][(tid & 7) * 8]) = p_pre0;
      *reinterpret_cast<uint4*>(&sm.s_ap[(tid + 256) >> 3][((tid + 256) & 7) * 8]) = p_pre1;
    }
    __syncthreads();  // Barrier #3

    // Overlap chunk (i_s + 1)'s global loads with Step 4 Tensor Core HMMAs!
    if constexpr (!kDual) {
      if (i_s + 1 < num_iters) {
        const int32_t next_left = left + 64;
        prefetch_chunk(next_left, min(64, eos - next_left));
      }
    }

    // 4. O = (g_exp * s_scale) * (Q @ s_H_old) + P @ vd -> FP32 o_f32,
    //    AND H_new = g_exp[63] * H_old + K^T @ vn via MMA_884_CR (0 transpose!)
    const float g_last = sm.s_gexp[63];
    auto run_step4 = [&](int32_t sl, int32_t c_off, int32_t s_bv, float s_sc,
                         bool has_h, GdnMma8x32& ha, GdnMma8x32& hb) {
      GdnMma8x32 o_acc;
      o_acc.zero();
      if (has_h) {
        if constexpr (!kDual) {
          GdnMma8x32 o_acc1;
          o_acc1.zero();
#pragma unroll
          for (int32_t k_off = 0; k_off < 128; k_off += 8) {
            const uint4 qa = *reinterpret_cast<const uint4*>(&sm.s_q[sb + mma_row][k_off]);
            const uint2 hb0 = *reinterpret_cast<const uint2*>(&sm.s_h[sl][k_off + vk][vn_col]);
            const uint2 hb1 = *reinterpret_cast<const uint2*>(&sm.s_h[sl][k_off + 4 + vk][vn_col]);
            o_acc.mma_rr(qa.x, qa.y, hb0.x, hb0.y);
            o_acc1.mma_rr(qa.z, qa.w, hb1.x, hb1.y);
          }
          o_acc.v0 += o_acc1.v0; o_acc.v1 += o_acc1.v1;
          o_acc.v2 += o_acc1.v2; o_acc.v3 += o_acc1.v3;
          o_acc.v4 += o_acc1.v4; o_acc.v5 += o_acc1.v5;
          o_acc.v6 += o_acc1.v6; o_acc.v7 += o_acc1.v7;
        } else {
#pragma unroll
          for (int32_t k_off = 0; k_off < 128; k_off += 4) {
            const uint2 qa = *reinterpret_cast<const uint2*>(&sm.s_q[sb + mma_row][k_off]);
            const uint2 hb = *reinterpret_cast<const uint2*>(&sm.s_h[sl][k_off + vk][vn_col]);
            o_acc.mma_rr(qa.x, qa.y, hb.x, hb.y);
          }
        }
        const float sge0 = sm.s_gexp[sr0] * s_sc, sge2 = sm.s_gexp[sr2] * s_sc;
        o_acc.v0 *= sge0; o_acc.v1 *= sge0; o_acc.v4 *= sge0; o_acc.v5 *= sge0;
        o_acc.v2 *= sge2; o_acc.v3 *= sge2; o_acc.v6 *= sge2; o_acc.v7 *= sge2;
      }
      if constexpr (!kDual) {
        GdnMma8x32 o_p1;
        o_p1.zero();
#pragma unroll
        for (int32_t k_off = 0; k_off < 64; k_off += 8) {
          const uint4 pa = *reinterpret_cast<const uint4*>(&sm.s_ap[sb + mma_row][k_off]);
          const uint2 vdb0 = *reinterpret_cast<const uint2*>(&sm.s_vd[sl][k_off + vk][vn_col]);
          const uint2 vdb1 = *reinterpret_cast<const uint2*>(&sm.s_vd[sl][k_off + 4 + vk][vn_col]);
          o_acc.mma_rr(pa.x, pa.y, vdb0.x, vdb0.y);
          o_p1.mma_rr(pa.z, pa.w, vdb1.x, vdb1.y);
        }
        o_acc.v0 += o_p1.v0; o_acc.v1 += o_p1.v1; o_acc.v2 += o_p1.v2; o_acc.v3 += o_p1.v3;
        o_acc.v4 += o_p1.v4; o_acc.v5 += o_p1.v5; o_acc.v6 += o_p1.v6; o_acc.v7 += o_p1.v7;
      } else {
#pragma unroll
        for (int32_t k_off = 0; k_off < 64; k_off += 4) {
          const uint2 pa = *reinterpret_cast<const uint2*>(&sm.s_ap[sb + mma_row][k_off]);
          const uint2 vdb = *reinterpret_cast<const uint2*>(&sm.s_vd[sl][k_off + vk][vn_col]);
          o_acc.mma_rr(pa.x, pa.y, vdb.x, vdb.y);
        }
      }
      auto emit_o2 = [&](int32_t sr, int32_t cb_off, float v0, float v1) {
        if (sr < valid_len && cb_off < s_bv) {
          __stcs(reinterpret_cast<float2*>(o_f32 + (vh_tok_base + sr) * 128 +
                                           c_off + cb_off),
                 make_float2(v0, v1));
        }
      };
      emit_o2(sr0, c_b + 0, o_acc.v0, o_acc.v1);
      emit_o2(sr2, c_b + 0, o_acc.v2, o_acc.v3);
      emit_o2(sr0, c_b + 4, o_acc.v4, o_acc.v5);
      emit_o2(sr2, c_b + 4, o_acc.v6, o_acc.v7);

      ha.scale(g_last);
      hb.scale(g_last);
#pragma unroll
      for (int32_t k_off = 0; k_off < 64; k_off += 4) {
        const uint2 vnb = *reinterpret_cast<const uint2*>(&sm.s_v[sl][k_off + vk][vn_col]);
        const uint2 ka0 = *reinterpret_cast<const uint2*>(&sm.s_k[k_off + vk][kb0]);
        const uint2 ka1 = *reinterpret_cast<const uint2*>(&sm.s_k[k_off + vk][kb1]);
        ha.mma_cr(ka0.x, ka0.y, vnb.x, vnb.y);
        hb.mma_cr(ka1.x, ka1.y, vnb.x, vnb.y);
      }
    };
    run_step4(0, col_start, bv0, s_scale0, cta_has_h0, h0, h1);
    if constexpr (kDual) {
      if (has_b) run_step4(1, col_start + 32, bv1, s_scale1, cta_has_h1, h2, h3);
      if (i_s + 1 < num_iters) {
        const int32_t next_left = left + 64;
        prefetch_chunk(next_left, min(64, eos - next_left));
      }
    }
    if (i_s + 1 < num_iters) {
      const float qm0 = quad_reduce_max_abs(fmaxf(h0.max_abs(), h1.max_abs()));
      if ((lane & 19) == 0) {
        sm.warp_max[0][warp][quad] = qm0;
      }
      if constexpr (kDual) {
        if (has_b) {
          const float qm1 =
              quad_reduce_max_abs(fmaxf(h2.max_abs(), h3.max_abs()));
          if ((lane & 19) == 0) {
            sm.warp_max[kS1][warp][quad] = qm1;
          }
        }
      }
      __syncthreads();  // Barrier #4 before next chunk overwrites smem!
    }
  }

  // Persist final updated FP32 state S[128, bv] back to HBM once!
  {
    auto store_h_tile = [&](const GdnMma8x32& acc, int32_t kb, int32_t c_off,
                            int32_t s_bv) {
      const int32_t kr0 = kb + r_off, kr2 = kr0 + 2;
      auto wr = [&](int32_t kr, int32_t vc, float val) {
        if (vc < s_bv) {
          const int32_t gc = c_off + vc;
          if constexpr (StateVK) st_head[static_cast<int64_t>(gc) * 128 + kr] = val;
          else st_head[static_cast<int64_t>(kr) * 128 + gc] = val;
        }
      };
      wr(kr0, c_b + 0, acc.v0); wr(kr0, c_b + 1, acc.v1);
      wr(kr2, c_b + 0, acc.v2); wr(kr2, c_b + 1, acc.v3);
      wr(kr0, c_b + 4, acc.v4); wr(kr0, c_b + 5, acc.v5);
      wr(kr2, c_b + 4, acc.v6); wr(kr2, c_b + 5, acc.v7);
    };
    store_h_tile(h0, warp * 16, col_start, bv0);
    store_h_tile(h1, warp * 16 + 8, col_start, bv0);
    if constexpr (kDual) {
      if (has_b) {
        store_h_tile(h2, warp * 16, col_start + 32, bv1);
        store_h_tile(h3, warp * 16 + 8, col_start + 32, bv1);
      }
    }
  }
}

// Kernel 4: 2D-Grid Streaming 1-warp/(tok, vh) Gated RMSNorm (zero divs,
// __ldcs/__stcs, fast SiLU/sigmoid, zero SMEM, zero __syncthreads()!).
__global__ __launch_bounds__(128, 8) void gdn_chunk_gated_rmsnorm_kernel(
    const float* __restrict__ o_f32, const __half* __restrict__ z,
    const __half* __restrict__ norm_weight, __half* __restrict__ output,
    int32_t num_tokens, int32_t num_v_heads, float rms_eps, bool gemma_norm) {
  const int32_t tok = (static_cast<int32_t>(blockIdx.x) << 2) +
                      (static_cast<int32_t>(threadIdx.x) >> 5);
  const int32_t vh = static_cast<int32_t>(blockIdx.y);
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  if (tok >= num_tokens) {
    return;
  }

  const int64_t o_off =
      (static_cast<int64_t>(vh) * num_tokens + tok) * 128 + lane * 4;
  const int64_t z_off =
      (static_cast<int64_t>(tok) * num_v_heads + vh) * 128 + lane * 4;

  const float4 ov_f = __ldcs(reinterpret_cast<const float4*>(o_f32 + o_off));
  const uint2 zv = __ldcs(reinterpret_cast<const uint2*>(z + z_off));
  const uint2 wv =
      __ldg(reinterpret_cast<const uint2*>(norm_weight + lane * 4));

  const float sq = warp_reduce_sum(fmaf(
      ov_f.x, ov_f.x,
      fmaf(ov_f.y, ov_f.y, fmaf(ov_f.z, ov_f.z, ov_f.w * ov_f.w))));
  const bool is_sigmoid = (rms_eps < 0.0f);
  const float eps_abs = is_sigmoid ? -rms_eps : rms_eps;
  const float rstd = rsqrtf(fmaf(sq, 1.0f / 128.0f, eps_abs));

  const float2 z01 = __half22float2(*reinterpret_cast<const half2*>(&zv.x));
  const float2 z23 = __half22float2(*reinterpret_cast<const half2*>(&zv.y));
  const float2 w01 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
  const float2 w23 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
  const float bias = gemma_norm ? 1.0f : 0.0f;

  const float g0 =
      is_sigmoid ? gdn_fast_sigmoid(z01.x) : gdn_fast_silu(z01.x);
  const float g1 =
      is_sigmoid ? gdn_fast_sigmoid(z01.y) : gdn_fast_silu(z01.y);
  const float g2 =
      is_sigmoid ? gdn_fast_sigmoid(z23.x) : gdn_fast_silu(z23.x);
  const float g3 =
      is_sigmoid ? gdn_fast_sigmoid(z23.y) : gdn_fast_silu(z23.y);
  const float y0 = (ov_f.x * rstd) * (w01.x + bias) * g0;
  const float y1 = (ov_f.y * rstd) * (w01.y + bias) * g1;
  const float y2 = (ov_f.z * rstd) * (w23.x + bias) * g2;
  const float y3 = (ov_f.w * rstd) * (w23.y + bias) * g3;

  const half2 o01 = __floats2half2_rn(y0, y1);
  const half2 o23 = __floats2half2_rn(y2, y3);
  __stcs(reinterpret_cast<uint2*>(output + z_off),
         make_uint2(*reinterpret_cast<const uint32_t*>(&o01),
                    *reinterpret_cast<const uint32_t*>(&o23)));
}

inline size_t gdn_align256(size_t n) {
  return (n + 255u) & ~static_cast<size_t>(255u);
}

struct GdnChunkWorkspace {
  __half* q_norm;
  __half* k_norm;
  __half* v_act;
  float* o_f32;
  __half* a_bar_buf;
  __half* p_buf;
  float* g_buf;
  float* beta_buf;
  size_t total_bytes;
};

inline GdnChunkWorkspace layout_gdn_chunk_workspace(void* base,
                                                    int32_t num_tokens,
                                                    int32_t num_k_heads,
                                                    int32_t num_v_heads) {
  GdnChunkWorkspace ws{};
  auto* p = static_cast<uint8_t*>(base);
  size_t off = 0;

  const size_t qk_bytes =
      gdn_align256(static_cast<size_t>(num_k_heads) * num_tokens * 128u * 2u);
  const size_t v_bytes =
      gdn_align256(static_cast<size_t>(num_v_heads) * num_tokens * 128u * 2u);
  const size_t o_bytes =
      gdn_align256(static_cast<size_t>(num_v_heads) * num_tokens * 128u * 4u);
  const size_t ap_bytes =
      gdn_align256(static_cast<size_t>(num_v_heads) * num_tokens * 64u * 2u);
  const size_t gb_bytes =
      gdn_align256(static_cast<size_t>(num_v_heads) * num_tokens * 4u);

  ws.q_norm = reinterpret_cast<__half*>(p + off);
  off += qk_bytes;
  ws.k_norm = reinterpret_cast<__half*>(p + off);
  off += qk_bytes;
  ws.v_act = reinterpret_cast<__half*>(p + off);
  off += v_bytes;
  ws.o_f32 = reinterpret_cast<float*>(p + off);
  off += o_bytes;
  ws.a_bar_buf = reinterpret_cast<__half*>(p + off);
  off += ap_bytes;
  ws.p_buf = reinterpret_cast<__half*>(p + off);
  off += ap_bytes;
  ws.g_buf = reinterpret_cast<float*>(p + off);
  off += gb_bytes;
  ws.beta_buf = reinterpret_cast<float*>(p + off);
  off += gb_bytes;
  ws.total_bytes = off;
  return ws;
}


template <bool StateVK>
OnecatStatus try_launch_gdn_chunk_prefill_impl(const OnecatGdnStepDesc* desc,
                                               int target_dev,
                                               cudaStream_t cu_stream,
                                               bool* ran_chunked_wy) {
  const auto* qkv_ptr = static_cast<const __half*>(desc->qkv);
  const auto* z_ptr = static_cast<const __half*>(desc->z);
  const auto* b_ptr = static_cast<const __half*>(desc->b);
  const auto* a_ptr = static_cast<const __half*>(desc->a);
  const auto* cw_ptr = static_cast<const __half*>(desc->conv_weight);
  const auto* cb_ptr = static_cast<const __half*>(desc->conv_bias);
  const auto* alog_ptr = static_cast<const float*>(desc->a_log);
  const auto* nw_ptr = static_cast<const __half*>(desc->norm_weight);
  const auto* cst_ro = static_cast<const __half*>(desc->conv_state);
  auto* ssm_ptr = static_cast<float*>(desc->ssm_state);
  auto* out_ptr = static_cast<__half*>(desc->output);

  *ran_chunked_wy = false;
  const GdnChunkWorkspace ws =
      layout_gdn_chunk_workspace(desc->workspace, desc->num_tokens,
                                 desc->num_k_heads, desc->num_v_heads);
  if (desc->workspace_bytes < ws.total_bytes) {
    return ONECAT_OK;
  }
  *ran_chunked_wy = true;
  const int32_t max_chunks = (desc->num_tokens + 63) / 64;

  const dim3 prep_qkv_grid(
      static_cast<unsigned int>((desc->num_tokens + 15) / 16),
      static_cast<unsigned int>(2 * desc->num_k_heads + desc->num_v_heads));
  gdn_chunk_prep_qkv_gate_kernel<<<prep_qkv_grid, 128, 0, cu_stream>>>(
      qkv_ptr, b_ptr, a_ptr, cw_ptr, cb_ptr, alog_ptr, desc->dt_bias, cst_ro,
      desc->state_slots, desc->query_start_loc, ws.q_norm, ws.k_norm, ws.v_act,
      ws.g_buf, ws.beta_buf, desc->num_seqs, desc->num_tokens,
      desc->num_k_heads, desc->num_v_heads, desc->dt_bias_fp32);
  OnecatStatus st1 = onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_gdn_forward(chunk_prep_qkv_gate)");
  if (st1 != ONECAT_OK) {
    return st1;
  }

  const dim3 prep_ap_grid(static_cast<unsigned int>(max_chunks),
                          static_cast<unsigned int>(desc->num_k_heads),
                          static_cast<unsigned int>(desc->num_seqs));
  gdn_chunk_prep_ap_sm70_kernel<<<prep_ap_grid, 256, 0, cu_stream>>>(
      ws.q_norm, ws.k_norm, ws.g_buf, ws.beta_buf, ws.a_bar_buf, ws.p_buf,
      desc->state_slots, desc->query_start_loc, desc->num_tokens,
      desc->num_k_heads, desc->num_v_heads);
  OnecatStatus st2 = onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_gdn_forward(chunk_prep_ap)");
  if (st2 != ONECAT_OK) {
    return st2;
  }

  constexpr size_t kRecSmem1 = sizeof(GdnRecurrentSmem<1>);
  constexpr size_t kRecSmem2 = sizeof(GdnRecurrentSmem<2>);
  static std::mutex rec_smem_mu;
  static std::atomic<uint32_t> rec_smem_mask{0u};
  int cur_dev = target_dev;
  if (cur_dev < 0) cudaGetDevice(&cur_dev);
  const uint32_t dev_bit = 1u << (cur_dev & 31);
  if ((rec_smem_mask.load(std::memory_order_acquire) & dev_bit) == 0u) {
    std::lock_guard<std::mutex> lock(rec_smem_mu);
    if ((rec_smem_mask.load(std::memory_order_relaxed) & dev_bit) == 0u) {
      auto set_smem = [](const void* fn, size_t bytes) {
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(bytes));
      };
      set_smem(reinterpret_cast<const void*>(gdn_chunk_recurrent_sm70_kernel<StateVK, 0>), kRecSmem1);
      set_smem(reinterpret_cast<const void*>(gdn_chunk_recurrent_sm70_kernel<StateVK, 1>), kRecSmem1);
      set_smem(reinterpret_cast<const void*>(gdn_chunk_recurrent_sm70_kernel<StateVK, 2>), kRecSmem1);
      set_smem(reinterpret_cast<const void*>(gdn_chunk_recurrent_sm70_kernel<StateVK, 3>), kRecSmem1);
      set_smem(reinterpret_cast<const void*>(gdn_chunk_recurrent_sm70_kernel<StateVK, 4>), kRecSmem2);
      rec_smem_mask.fetch_or(dev_bit, std::memory_order_release);
    }
  }

  auto launch_rec = [&]<int kMode>(dim3 grid) {
    constexpr size_t kSmem = (kMode == 4) ? kRecSmem2 : kRecSmem1;
    gdn_chunk_recurrent_sm70_kernel<StateVK, kMode><<<grid, 256, kSmem, cu_stream>>>(
        ws.q_norm, ws.k_norm, ws.v_act, ws.a_bar_buf, ws.p_buf, ws.g_buf,
        ssm_ptr, ws.o_f32, desc->state_slots, desc->query_start_loc,
        desc->num_tokens, desc->num_k_heads, desc->num_v_heads);
  };
  if (desc->num_v_heads == 12 && desc->num_seqs == 1) {
    launch_rec.template operator()<0>(dim3(80u, 1u));
  } else if (desc->num_v_heads == 8 && desc->num_seqs == 1) {
    launch_rec.template operator()<3>(dim3(80u, 1u));
  } else if (desc->num_v_heads == 24 && desc->num_seqs == 1) {
    launch_rec.template operator()<4>(dim3(80u, 1u));
  } else if (desc->num_seqs == 1 && desc->num_v_heads <= 10) {
    launch_rec.template operator()<1>(
        dim3(static_cast<unsigned int>(desc->num_v_heads * 8), 1u));
  } else {
    launch_rec.template operator()<2>(
        dim3(static_cast<unsigned int>(desc->num_v_heads * 4),
             static_cast<unsigned int>(desc->num_seqs)));
  }
  OnecatStatus st3 = onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_gdn_forward(chunk_recurrent)");
  if (st3 != ONECAT_OK) {
    return st3;
  }

  const dim3 rms_grid(static_cast<unsigned int>((desc->num_tokens + 3) / 4),
                      static_cast<unsigned int>(desc->num_v_heads));
  gdn_chunk_gated_rmsnorm_kernel<<<rms_grid, 128, 0, cu_stream>>>(
      ws.o_f32, z_ptr, nw_ptr, out_ptr, desc->num_tokens,
      desc->num_v_heads, desc->rms_eps, desc->gemma_norm);
  OnecatStatus st4 = onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_gdn_forward(chunk_rmsnorm)");
  if (st4 != ONECAT_OK) {
    return st4;
  }
  return ONECAT_OK;
}

}  // namespace

namespace onecat::gdn_detail {

OnecatStatus try_launch_gdn_chunk_prefill(const OnecatGdnStepDesc* desc,
                                          int target_dev,
                                          cudaStream_t cu_stream,
                                          bool state_vk,
                                          bool* ran_chunked_wy) {
  if (state_vk) {
    return try_launch_gdn_chunk_prefill_impl<true>(desc, target_dev, cu_stream,
                                                   ran_chunked_wy);
  }
  return try_launch_gdn_chunk_prefill_impl<false>(desc, target_dev, cu_stream,
                                                  ran_chunked_wy);
}

}  // namespace onecat::gdn_detail
