// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Multi-Stream Wide Residual, Clamped-ReLU2 &
// Sigmoid-Bias Top-K Router SM70 Kernels.
//   - onecat_wide_res_init_fp16
//   - onecat_wide_res_write_read_rmsnorm_fp16
//   - onecat_clamped_relu2_fp16
//   - onecat_moe_sigmoid_bias_topk_fp32
//   - onecat_moe_gate_sigmoid_bias_topk_fp16
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups.
// Zero local-memory stack spills (lmem == 0B) on SM70.

#include "../common/sm70_common.cuh"

namespace {

using onecat::sm70::block_reduce_sum;
using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::sigmoid_f32;
using onecat::sm70::warp_reduce_sum;

inline bool is_aligned16(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

inline OnecatStatus invalid_arg(const char* msg) {
  onecat::detail::set_last_error("%s", msg);
  return ONECAT_ERR_INVALID_ARG;
}

// ============================================================================
// Common SM70 Vectorized, Reduction & Top-K Helpers (Zero Local Memory)
// ============================================================================

__device__ __forceinline__ float2 u32_to_f2(uint32_t bits) {
  return __half22float2(*reinterpret_cast<const half2*>(&bits));
}

__device__ __forceinline__ uint32_t f2_to_u32(float a, float b) {
  const half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ float sum_sq_u4(uint4 v) {
  const float2 f0 = u32_to_f2(v.x), f1 = u32_to_f2(v.y);
  const float2 f2 = u32_to_f2(v.z), f3 = u32_to_f2(v.w);
  float s = fmaf(f0.x, f0.x, f0.y * f0.y);
  s = fmaf(f1.x, f1.x, s);
  s = fmaf(f1.y, f1.y, s);
  s = fmaf(f2.x, f2.x, s);
  s = fmaf(f2.y, f2.y, s);
  s = fmaf(f3.x, f3.x, s);
  return fmaf(f3.y, f3.y, s);
}

__device__ __forceinline__ uint32_t scale_rms_pair_u32(uint32_t xb, uint32_t wb,
                                                       float inv_rms) {
  const float2 xf = u32_to_f2(xb), wf = u32_to_f2(wb);
  return f2_to_u32(xf.x * inv_rms * wf.x, xf.y * inv_rms * wf.y);
}

__device__ __forceinline__ uint4 scale_rms_u4(uint4 xv, uint4 wv,
                                              float inv_rms) {
  return make_uint4(scale_rms_pair_u32(xv.x, wv.x, inv_rms),
                    scale_rms_pair_u32(xv.y, wv.y, inv_rms),
                    scale_rms_pair_u32(xv.z, wv.z, inv_rms),
                    scale_rms_pair_u32(xv.w, wv.w, inv_rms));
}

template <bool Add>
__device__ __forceinline__ void unpack_u4_f32x8(uint4 v, float& u0, float& u1,
                                                float& u2, float& u3, float& u4,
                                                float& u5, float& u6,
                                                float& u7) {
  const float2 p0 = u32_to_f2(v.x), p1 = u32_to_f2(v.y);
  const float2 p2 = u32_to_f2(v.z), p3 = u32_to_f2(v.w);
  if constexpr (Add) {
    u0 += p0.x; u1 += p0.y; u2 += p1.x; u3 += p1.y;
    u4 += p2.x; u5 += p2.y; u6 += p3.x; u7 += p3.y;
  } else {
    u0 = p0.x; u1 = p0.y; u2 = p1.x; u3 = p1.y;
    u4 = p2.x; u5 = p2.y; u6 = p3.x; u7 = p3.y;
  }
}

template <int kWarps>
__device__ __forceinline__ void block_reduce_sum_pair(float v1, float v2,
                                                      float* smem, float& out1,
                                                      float& out2) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  v1 = warp_reduce_sum(v1);
  v2 = warp_reduce_sum(v2);
  if (lane == 0) {
    smem[warp] = v1;
    smem[16 + warp] = v2;
  }
  __syncthreads();
  if (warp == 0) {
    float t1 = warp_reduce_sum((lane < kWarps) ? smem[lane] : 0.0f);
    float t2 = warp_reduce_sum((lane < kWarps) ? smem[16 + lane] : 0.0f);
    if (lane == 0) {
      smem[0] = t1;
      smem[16] = t2;
    }
  }
  __syncthreads();
  out1 = smem[0];
  out2 = smem[16];
  __syncthreads();
}

__device__ __forceinline__ float dot8_u4_f32(uint4 xv, float2 w0, float2 w1,
                                             float2 w2, float2 w3) {
  const float2 x0 = u32_to_f2(xv.x), x1 = u32_to_f2(xv.y);
  const float2 x2 = u32_to_f2(xv.z), x3 = u32_to_f2(xv.w);
  float s = fmaf(x0.x, w0.x, x0.y * w0.y);
  s = fmaf(x1.x, w1.x, s);
  s = fmaf(x1.y, w1.y, s);
  s = fmaf(x2.x, w2.x, s);
  s = fmaf(x2.y, w2.y, s);
  s = fmaf(x3.x, w3.x, s);
  return fmaf(x3.y, w3.y, s);
}

template <bool Vec8>
__device__ __forceinline__ float dot_row_fp16_f32(const half* x_src,
                                                  const half* w_row,
                                                  int hidden_size, int lane) {
  float acc = 0.0f;
  if constexpr (Vec8) {
    const int vec_h = hidden_size >> 3;
    const uint4* w_v = reinterpret_cast<const uint4*>(w_row);
    const uint4* x_v = reinterpret_cast<const uint4*>(x_src);
    for (int i = lane; i < vec_h; i += 32) {
      const uint4 wv = __ldg(w_v + i);
      acc += dot8_u4_f32(x_v[i], u32_to_f2(wv.x), u32_to_f2(wv.y),
                         u32_to_f2(wv.z), u32_to_f2(wv.w));
    }
  } else {
    for (int k = lane; k < hidden_size; k += 32) {
      acc = fmaf(__half2float(x_src[k]), __half2float(__ldg(w_row + k)), acc);
    }
  }
  return warp_reduce_sum(acc);
}

__device__ __forceinline__ uint32_t pack_router_key_u32(float logit, float bias,
                                                        bool bias_on_logits) {
  float key = bias_on_logits ? (logit + bias) : (sigmoid_f32(logit) + bias);
  if (isnan(key)) {
    key = INFINITY;
  } else if (key == 0.0f) {
    key = 0.0f;
  }
  const uint32_t u = __float_as_uint(key);
  return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
}

// Order-preserving (key, id) -> uint64_t for deterministic Top-K:
//   - NaN maps to +Inf; ties break strictly in favor of lower expert index id.
//   - All valid entries satisfy 0 < packed < UINT64_MAX.
__device__ __forceinline__ uint64_t pack_router_key_id(float logit, float bias,
                                                       bool bias_on_logits,
                                                       int32_t id) {
  const uint32_t ordered = pack_router_key_u32(logit, bias, bias_on_logits);
  const uint32_t inv_id = 0xFFFFFFFFu - static_cast<uint32_t>(id);
  return (static_cast<uint64_t>(ordered) << 32) | static_cast<uint64_t>(inv_id);
}

__device__ __forceinline__ int32_t unpack_router_id(uint64_t packed) {
  return static_cast<int32_t>(0xFFFFFFFFu -
                              static_cast<uint32_t>(packed & 0xFFFFFFFFull));
}

__device__ __forceinline__ uint64_t shfl_xor_u64(uint64_t val, int mask) {
  const uint32_t o_lo =
      __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(val), mask);
  const uint32_t o_hi =
      __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(val >> 32), mask);
  return (static_cast<uint64_t>(o_hi) << 32) | static_cast<uint64_t>(o_lo);
}

__device__ __forceinline__ uint64_t warp_reduce_max_u64(uint64_t val) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    const uint64_t other = shfl_xor_u64(val, mask);
    if (other > val) val = other;
  }
  return val;
}

// Race-free 8-warp block max selection (1 barrier/iter via ping-pong
// `s_warp_max[2][8]`): every warp independently reduces the 8 warp maxima via
// broadcast SMEM read (`lane & 7`) + 3 XOR shuffles.
__device__ __forceinline__ uint64_t select_block_max_u64_8w(
    uint64_t val, uint64_t (*s_warp_max)[8], int32_t* s_topk_ids, int k) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31, warp = tid >> 5;
  const int buf = k & 1;
  val = warp_reduce_max_u64(val);
  if (lane == 0) s_warp_max[buf][warp] = val;
  __syncthreads();
  uint64_t best = s_warp_max[buf][lane & 7];
#pragma unroll
  for (int mask = 4; mask > 0; mask >>= 1) {
    const uint64_t other = shfl_xor_u64(best, mask);
    if (other > best) best = other;
  }
  if (tid == 0) s_topk_ids[k] = unpack_router_id(best);
  return best;
}

__device__ __forceinline__ void write_topk_scores_epilogue(
    int32_t eid, float logit, int32_t* ids_row, float* weights_row, int top_k,
    float routed_scale, int lane) {
  const float sc = (lane < top_k) ? sigmoid_f32(logit) : 0.0f;
  const float w_sum = warp_reduce_sum(sc);
  if (lane < top_k) {
    ids_row[lane] = eid;
    weights_row[lane] = (w_sum > 0.0f) ? ((sc / w_sum) * routed_scale) : 0.0f;
  }
}

template <int kPerThread>
__device__ __forceinline__ void run_topk_from_row(
    const float* logits_row, const float* router_biases, int32_t* ids_row,
    float* weights_row, int num_experts, int top_k, float routed_scale,
    bool bias_on_logits, uint64_t (*s_warp_max)[8], int32_t* s_topk_ids,
    int tid) {
  const bool has_bias = (router_biases != nullptr);
  auto load_packed = [&](int e) -> uint64_t {
    if (e >= num_experts) return 0ull;
    const float b = has_bias ? __ldg(router_biases + e) : 0.0f;
    return pack_router_key_id(logits_row[e], b, bias_on_logits, e);
  };
  uint64_t p0 = load_packed(tid);
  uint64_t p1 = (kPerThread >= 2) ? load_packed(tid + 256) : 0ull;
  uint64_t p2 = (kPerThread >= 4) ? load_packed(tid + 512) : 0ull;
  uint64_t p3 = (kPerThread >= 4) ? load_packed(tid + 768) : 0ull;

  for (int k = 0; k < top_k; ++k) {
    uint64_t local_best = p0;
    if constexpr (kPerThread >= 2) {
      if (p1 > local_best) local_best = p1;
    }
    if constexpr (kPerThread >= 4) {
      if (p2 > local_best) local_best = p2;
      if (p3 > local_best) local_best = p3;
    }
    const uint64_t gbest =
        select_block_max_u64_8w(local_best, s_warp_max, s_topk_ids, k);
    if (p0 == gbest) p0 = 0ull;
    if constexpr (kPerThread >= 2) {
      if (p1 == gbest) p1 = 0ull;
    }
    if constexpr (kPerThread >= 4) {
      if (p2 == gbest) p2 = 0ull;
      if (p3 == gbest) p3 = 0ull;
    }
  }
  if (tid < 32) {
    __syncwarp();
    const int32_t eid = (tid < top_k) ? s_topk_ids[tid] : 0;
    const float lg = (tid < top_k) ? logits_row[eid] : 0.0f;
    write_topk_scores_epilogue(eid, lg, ids_row, weights_row, top_k,
                               routed_scale, tid);
  }
}

// ============================================================================
// 1. Multi-Stream Wide Residual Init (Repeat hidden_in across num_streams)
// ============================================================================

template <bool Vec8>
__global__ __launch_bounds__(256, 4) void wide_res_init_fp16_kernel(
    const half* hidden_in, half* streams_out, int num_tokens, int num_streams,
    int hidden_size) {
  for (int tok = blockIdx.x; tok < num_tokens; tok += gridDim.x) {
    const half* src_row = hidden_in + static_cast<size_t>(tok) * hidden_size;
    half* dst_row =
        streams_out + static_cast<size_t>(tok) * num_streams * hidden_size;
    if constexpr (Vec8) {
      const int vec_h = hidden_size >> 3;
      const uint4* src_v = reinterpret_cast<const uint4*>(src_row);
      uint4* dst_v = reinterpret_cast<uint4*>(dst_row);
      for (int i = threadIdx.x; i < vec_h; i += 256) {
        const uint4 v = __ldg(src_v + i);
        for (int s = 0; s < num_streams; ++s) {
          dst_v[static_cast<size_t>(s) * vec_h + i] = v;
        }
      }
    } else {
      for (int c = threadIdx.x; c < hidden_size; c += 256) {
        const half v = __ldg(src_row + c);
        for (int s = 0; s < num_streams; ++s) {
          dst_row[static_cast<size_t>(s) * hidden_size + c] = v;
        }
      }
    }
  }
}

// ============================================================================
// 2. Fused Multi-Stream Wide Residual Write + Dual-Read RMSNorm (FP16)
// ============================================================================

// Internal POD argument pack passed by value into constant parameter memory.
// streams_in/streams_out omit __restrict__ to support safe in-place aliasing.
struct WideResArgs {
  const half* streams_in;
  half* streams_out;
  const half* update;
  const half* extra_update;
  const float* write_logit;
  const float* retention_logit;
  const float* read_logit1;
  const half* norm_weight1;
  half* out1;
  const float* read_logit2;
  const half* norm_weight2;
  half* out2;
  int num_tokens;
  int num_streams;
  int hidden_size;
  float max_forget;
  float eps1;
  float eps2;
};

template <bool HasWrite, bool HasRead1, bool HasRead2>
__device__ __forceinline__ uint32_t wide_res_update_mix_pair(
    uint32_t xb, float ua, float ub, float ws, float rs, float f1s, float f2s,
    float& m1a, float& m1b, float& m2a, float& m2b) {
  float2 xf = u32_to_f2(xb);
  uint32_t out_word = xb;
  if constexpr (HasWrite) {
    const half2 xh =
        __floats2half2_rn(fmaf(ua, ws, xf.x * rs), fmaf(ub, ws, xf.y * rs));
    out_word = *reinterpret_cast<const uint32_t*>(&xh);
    if constexpr (HasRead1) xf = __half22float2(xh);
  }
  if constexpr (HasRead1) {
    m1a = fmaf(f1s, xf.x, m1a);
    m1b = fmaf(f1s, xf.y, m1b);
  }
  if constexpr (HasRead2) {
    m2a = fmaf(f2s, xf.x, m2a);
    m2b = fmaf(f2s, xf.y, m2b);
  }
  return out_word;
}

__device__ __forceinline__ void init_wide_res_smem(
    const WideResArgs& args, bool has_write, bool has_read1, bool has_read2,
    float* s_w, float* s_r, float* s_f1, float* s_f2) {
  if (static_cast<int>(threadIdx.x) < args.num_streams) {
    const int s = static_cast<int>(threadIdx.x);
    if (has_write) {
      s_w[s] = 2.0f * sigmoid_f32(__ldg(args.write_logit + s));
      const float neg_ret = 1.0f / (1.0f + expf(__ldg(args.retention_logit + s)));
      s_r[s] = fmaf(neg_ret, -args.max_forget, 1.0f);
    }
    if (has_read1) {
      s_f1[s] =
          __half2float(__float2half_rn(sigmoid_f32(__ldg(args.read_logit1 + s))));
    }
    if (has_read2) {
      s_f2[s] =
          __half2float(__float2half_rn(sigmoid_f32(__ldg(args.read_logit2 + s))));
    }
  }
  __syncthreads();
}

// Single-pass vectorized fast path for hidden_size <= 4096 (hidden_size % 8 == 0).
template <int kThreads, int kMinBlocks, bool HasWrite, bool HasRead1,
          bool HasRead2>
__global__ __launch_bounds__(kThreads, kMinBlocks) void wide_res_fast_kernel(
    WideResArgs args) {
  constexpr int kWarps = kThreads / 32;
  __shared__ float s_w[8], s_r[8], s_f1[8], s_f2[8], s_red[32];
  init_wide_res_smem(args, HasWrite, HasRead1, HasRead2, s_w, s_r, s_f1, s_f2);

  const int vec_h = args.hidden_size >> 3;
  const int idx = static_cast<int>(threadIdx.x);
  const bool active = (idx < vec_h);
  const size_t stream_stride =
      static_cast<size_t>(args.num_streams) * static_cast<size_t>(args.hidden_size);

  for (int tok = blockIdx.x; tok < args.num_tokens; tok += gridDim.x) {
    const size_t tok_off = static_cast<size_t>(tok) * args.hidden_size;
    const half* s_in_row = args.streams_in + static_cast<size_t>(tok) * stream_stride;
    half* s_out_row =
        HasWrite ? (args.streams_out + static_cast<size_t>(tok) * stream_stride)
                 : nullptr;

    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    float u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;
    if constexpr (HasWrite) {
      if (active) {
        unpack_u4_f32x8<false>(
            reinterpret_cast<const uint4*>(args.update + tok_off)[idx], u0, u1,
            u2, u3, u4, u5, u6, u7);
        if (args.extra_update != nullptr) {
          unpack_u4_f32x8<true>(
              reinterpret_cast<const uint4*>(args.extra_update + tok_off)[idx],
              u0, u1, u2, u3, u4, u5, u6, u7);
        }
      }
    }

    float m1_0 = 0.0f, m1_1 = 0.0f, m1_2 = 0.0f, m1_3 = 0.0f;
    float m1_4 = 0.0f, m1_5 = 0.0f, m1_6 = 0.0f, m1_7 = 0.0f;
    float m2_0 = 0.0f, m2_1 = 0.0f, m2_2 = 0.0f, m2_3 = 0.0f;
    float m2_4 = 0.0f, m2_5 = 0.0f, m2_6 = 0.0f, m2_7 = 0.0f;
    if (active) {
      for (int s = 0; s < args.num_streams; ++s) {
        const float ws = HasWrite ? s_w[s] : 0.0f;
        const float rs = HasWrite ? s_r[s] : 0.0f;
        const float f1s = HasRead1 ? s_f1[s] : 0.0f;
        const float f2s = HasRead2 ? s_f2[s] : 0.0f;
        const size_t s_off = static_cast<size_t>(s) * args.hidden_size;
        uint4 xv = reinterpret_cast<const uint4*>(s_in_row + s_off)[idx];
        xv.x = wide_res_update_mix_pair<HasWrite, HasRead1, HasRead2>(
            xv.x, u0, u1, ws, rs, f1s, f2s, m1_0, m1_1, m2_0, m2_1);
        xv.y = wide_res_update_mix_pair<HasWrite, HasRead1, HasRead2>(
            xv.y, u2, u3, ws, rs, f1s, f2s, m1_2, m1_3, m2_2, m2_3);
        xv.z = wide_res_update_mix_pair<HasWrite, HasRead1, HasRead2>(
            xv.z, u4, u5, ws, rs, f1s, f2s, m1_4, m1_5, m2_4, m2_5);
        xv.w = wide_res_update_mix_pair<HasWrite, HasRead1, HasRead2>(
            xv.w, u6, u7, ws, rs, f1s, f2s, m1_6, m1_7, m2_6, m2_7);
        if constexpr (HasWrite) {
          reinterpret_cast<uint4*>(s_out_row + s_off)[idx] = xv;
        }
      }
    }

    if constexpr (HasRead1) {
      uint4 m1_q = make_uint4(0u, 0u, 0u, 0u), m2_q = make_uint4(0u, 0u, 0u, 0u);
      float sum_sq1 = 0.0f, sum_sq2 = 0.0f;
      if (active) {
        m1_q = make_uint4(f2_to_u32(m1_0, m1_1), f2_to_u32(m1_2, m1_3),
                          f2_to_u32(m1_4, m1_5), f2_to_u32(m1_6, m1_7));
        sum_sq1 = sum_sq_u4(m1_q);
        if constexpr (HasRead2) {
          m2_q = make_uint4(f2_to_u32(m2_0, m2_1), f2_to_u32(m2_2, m2_3),
                            f2_to_u32(m2_4, m2_5), f2_to_u32(m2_6, m2_7));
          sum_sq2 = sum_sq_u4(m2_q);
        }
      }
      if constexpr (HasRead2) {
        float tot1 = 0.0f, tot2 = 0.0f;
        block_reduce_sum_pair<kWarps>(sum_sq1, sum_sq2, s_red, tot1, tot2);
        if (active) {
          const float inv1 = rsqrtf(tot1 / static_cast<float>(args.hidden_size) + args.eps1);
          const float inv2 = rsqrtf(tot2 / static_cast<float>(args.hidden_size) + args.eps2);
          reinterpret_cast<uint4*>(args.out1 + tok_off)[idx] = scale_rms_u4(
              m1_q, __ldg(reinterpret_cast<const uint4*>(args.norm_weight1) + idx), inv1);
          reinterpret_cast<uint4*>(args.out2 + tok_off)[idx] = scale_rms_u4(
              m2_q, __ldg(reinterpret_cast<const uint4*>(args.norm_weight2) + idx), inv2);
        }
      } else {
        const float tot1 = block_reduce_sum<kWarps>(sum_sq1, s_red);
        if (active) {
          const float inv1 = rsqrtf(tot1 / static_cast<float>(args.hidden_size) + args.eps1);
          reinterpret_cast<uint4*>(args.out1 + tok_off)[idx] = scale_rms_u4(
              m1_q, __ldg(reinterpret_cast<const uint4*>(args.norm_weight1) + idx), inv1);
        }
      }
    }
  }
}

// Generic fallback for any hidden_size (> 4096, non-multiple of 8, or unaligned).
__global__ __launch_bounds__(256, 2) void wide_res_generic_kernel(
    WideResArgs args) {
  __shared__ float s_w[8], s_r[8], s_f1[8], s_f2[8], s_red[32];
  const bool has_write = (args.update != nullptr);
  const bool has_extra = (args.extra_update != nullptr);
  const bool has_read1 = (args.read_logit1 != nullptr);
  const bool has_read2 = (args.read_logit2 != nullptr);
  init_wide_res_smem(args, has_write, has_read1, has_read2, s_w, s_r, s_f1, s_f2);

  const size_t stream_stride =
      static_cast<size_t>(args.num_streams) * static_cast<size_t>(args.hidden_size);

  for (int tok = blockIdx.x; tok < args.num_tokens; tok += gridDim.x) {
    const size_t tok_off = static_cast<size_t>(tok) * args.hidden_size;
    const half* s_in_row = args.streams_in + static_cast<size_t>(tok) * stream_stride;
    half* s_out_row =
        has_write ? (args.streams_out + static_cast<size_t>(tok) * stream_stride)
                  : nullptr;
    const half* u_row = has_write ? (args.update + tok_off) : nullptr;
    const half* eu_row = has_extra ? (args.extra_update + tok_off) : nullptr;

    float sum_sq1 = 0.0f, sum_sq2 = 0.0f;
    for (int c = static_cast<int>(threadIdx.x); c < args.hidden_size; c += 256) {
      float u = 0.0f;
      if (has_write) {
        u = __half2float(u_row[c]);
        if (has_extra) u += __half2float(eu_row[c]);
      }
      float m1 = 0.0f, m2 = 0.0f;
      for (int s = 0; s < args.num_streams; ++s) {
        const size_t off = static_cast<size_t>(s) * args.hidden_size + c;
        half xh = s_in_row[off];
        if (has_write) {
          xh = __float2half_rn(fmaf(u, s_w[s], __half2float(xh) * s_r[s]));
          s_out_row[off] = xh;
        }
        const float xf = __half2float(xh);
        if (has_read1) m1 = fmaf(s_f1[s], xf, m1);
        if (has_read2) m2 = fmaf(s_f2[s], xf, m2);
      }
      if (has_read1) {
        const float q = __half2float(__float2half_rn(m1));
        sum_sq1 = fmaf(q, q, sum_sq1);
      }
      if (has_read2) {
        const float q = __half2float(__float2half_rn(m2));
        sum_sq2 = fmaf(q, q, sum_sq2);
      }
    }

    if (has_read1) {
      float inv1 = 0.0f, inv2 = 0.0f;
      if (has_read2) {
        float tot1 = 0.0f, tot2 = 0.0f;
        block_reduce_sum_pair<8>(sum_sq1, sum_sq2, s_red, tot1, tot2);
        inv1 = rsqrtf(tot1 / static_cast<float>(args.hidden_size) + args.eps1);
        inv2 = rsqrtf(tot2 / static_cast<float>(args.hidden_size) + args.eps2);
      } else {
        const float tot1 = block_reduce_sum<8>(sum_sq1, s_red);
        inv1 = rsqrtf(tot1 / static_cast<float>(args.hidden_size) + args.eps1);
      }
      const half* s_post = has_write ? s_out_row : s_in_row;
      half* o1_row = args.out1 + tok_off;
      half* o2_row = has_read2 ? (args.out2 + tok_off) : nullptr;
      for (int c = static_cast<int>(threadIdx.x); c < args.hidden_size; c += 256) {
        float m1 = 0.0f, m2 = 0.0f;
        for (int s = 0; s < args.num_streams; ++s) {
          const float xf =
              __half2float(s_post[static_cast<size_t>(s) * args.hidden_size + c]);
          m1 = fmaf(s_f1[s], xf, m1);
          if (has_read2) m2 = fmaf(s_f2[s], xf, m2);
        }
        const float q1 = __half2float(__float2half_rn(m1));
        o1_row[c] =
            __float2half_rn(q1 * inv1 * __half2float(__ldg(args.norm_weight1 + c)));
        if (has_read2) {
          const float q2 = __half2float(__float2half_rn(m2));
          o2_row[c] = __float2half_rn(
              q2 * inv2 * __half2float(__ldg(args.norm_weight2 + c)));
        }
      }
    }
  }
}

template <int kThreads, int kMinBlocks>
void dispatch_wide_res_fast(const WideResArgs& args, bool has_write,
                            bool has_read1, bool has_read2, int blocks,
                            cudaStream_t s) {
  if (has_write && has_read1 && has_read2) {
    wide_res_fast_kernel<kThreads, kMinBlocks, true, true, true>
        <<<blocks, kThreads, 0, s>>>(args);
  } else if (has_write && has_read1) {
    wide_res_fast_kernel<kThreads, kMinBlocks, true, true, false>
        <<<blocks, kThreads, 0, s>>>(args);
  } else if (has_write) {
    wide_res_fast_kernel<kThreads, kMinBlocks, true, false, false>
        <<<blocks, kThreads, 0, s>>>(args);
  } else if (has_read2) {
    wide_res_fast_kernel<kThreads, kMinBlocks, false, true, true>
        <<<blocks, kThreads, 0, s>>>(args);
  } else {
    wide_res_fast_kernel<kThreads, kMinBlocks, false, true, false>
        <<<blocks, kThreads, 0, s>>>(args);
  }
}

// ============================================================================
// 3. Non-Gated Clamped Squared-ReLU Activation (FP16, In-Place Safe)
// ============================================================================

__device__ __forceinline__ half clamped_relu2_scalar(half xh,
                                                     float clamp_scale) {
  const float xf = __half2float(xh);
  if (isnan(xf)) return xh;
  if (xf <= 0.0f) return __ushort_as_half(0u);
  const float clamped =
      (clamp_scale > 0.0f) ? (clamp_scale * tanhf(xf / clamp_scale)) : xf;
  if (isnan(clamped)) return __float2half_rn(clamped);
  const float r = fmaxf(0.0f, __half2float(__float2half_rn(clamped)));
  return __float2half_rn(r * r);
}

__device__ __forceinline__ uint32_t clamped_relu2_pair_u32(uint32_t xb,
                                                           float clamp_scale) {
  const half2 xh = *reinterpret_cast<const half2*>(&xb);
  const half2 oh = __halves2half2(
      clamped_relu2_scalar(__low2half(xh), clamp_scale),
      clamped_relu2_scalar(__high2half(xh), clamp_scale));
  return *reinterpret_cast<const uint32_t*>(&oh);
}

// Omits __restrict__ on input/output to allow safe in-place aliasing.
template <bool Vec8>
__global__ __launch_bounds__(256, 4) void clamped_relu2_fp16_kernel(
    const half* input, half* output, int64_t numel, float clamp_scale) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t tid =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if constexpr (Vec8) {
    const int64_t vec_n = numel >> 3;
    const uint4* iv = reinterpret_cast<const uint4*>(input);
    uint4* ov = reinterpret_cast<uint4*>(output);
    for (int64_t i = tid; i < vec_n; i += stride) {
      const uint4 x4 = iv[i];
      ov[i] = make_uint4(clamped_relu2_pair_u32(x4.x, clamp_scale),
                         clamped_relu2_pair_u32(x4.y, clamp_scale),
                         clamped_relu2_pair_u32(x4.z, clamp_scale),
                         clamped_relu2_pair_u32(x4.w, clamp_scale));
    }
    for (int64_t i = (vec_n << 3) + tid; i < numel; i += stride) {
      output[i] = clamped_relu2_scalar(input[i], clamp_scale);
    }
  } else {
    for (int64_t i = tid; i < numel; i += stride) {
      output[i] = clamped_relu2_scalar(input[i], clamp_scale);
    }
  }
}

// ============================================================================
// 4 & 5. Sigmoid-Bias Top-K Router & Fused FP16->FP32 Gate Router
// ============================================================================

struct MoeRouterArgs {
  const half* hidden;
  const half* gate_weight;
  const float* logits_fp32;
  const float* router_biases;
  float* logits_scratch;
  int32_t* out_topk_ids;
  float* out_topk_weights;
  int num_tokens;
  int hidden_size;
  int num_experts;
  int top_k;
  float routed_scale;
  bool bias_on_logits;
};

template <int kPerThread>
__global__ __launch_bounds__(256, 2) void moe_sigmoid_bias_topk_fast_kernel(
    MoeRouterArgs args) {
  __shared__ uint64_t s_warp_max[2][8];
  __shared__ int32_t s_topk_ids[32];
  const int tid = static_cast<int>(threadIdx.x);

  for (int tok = blockIdx.x; tok < args.num_tokens; tok += gridDim.x) {
    run_topk_from_row<kPerThread>(
        args.logits_fp32 + static_cast<size_t>(tok) * args.num_experts,
        args.router_biases,
        args.out_topk_ids + static_cast<size_t>(tok) * args.top_k,
        args.out_topk_weights + static_cast<size_t>(tok) * args.top_k,
        args.num_experts, args.top_k, args.routed_scale, args.bias_on_logits,
        s_warp_max, s_topk_ids, tid);
    __syncthreads();
  }
}

__global__ __launch_bounds__(256, 2) void moe_sigmoid_bias_topk_generic_kernel(
    MoeRouterArgs args) {
  __shared__ uint64_t s_warp_max[2][8];
  __shared__ int32_t s_topk_ids[32];
  const int tid = static_cast<int>(threadIdx.x);
  const bool has_bias = (args.router_biases != nullptr);

  for (int tok = blockIdx.x; tok < args.num_tokens; tok += gridDim.x) {
    const float* logits_row =
        args.logits_fp32 + static_cast<size_t>(tok) * args.num_experts;
    uint64_t upper_bound = 0xFFFFFFFFFFFFFFFFull;
    for (int k = 0; k < args.top_k; ++k) {
      uint64_t local_best = 0ull;
      for (int e = tid; e < args.num_experts; e += 256) {
        const float b = has_bias ? __ldg(args.router_biases + e) : 0.0f;
        const uint64_t p =
            pack_router_key_id(logits_row[e], b, args.bias_on_logits, e);
        if (p < upper_bound && p > local_best) local_best = p;
      }
      upper_bound =
          select_block_max_u64_8w(local_best, s_warp_max, s_topk_ids, k);
    }
    if (tid < 32) {
      __syncwarp();
      const int32_t eid = (tid < args.top_k) ? s_topk_ids[tid] : 0;
      const float lg = (tid < args.top_k) ? logits_row[eid] : 0.0f;
      write_topk_scores_epilogue(
          eid, lg, args.out_topk_ids + static_cast<size_t>(tok) * args.top_k,
          args.out_topk_weights + static_cast<size_t>(tok) * args.top_k,
          args.top_k, args.routed_scale, tid);
    }
    __syncthreads();
  }
}

OnecatStatus launch_sigmoid_bias_topk_fp32(const MoeRouterArgs& args,
                                           cudaStream_t cu_stream) {
  const int blocks = std::min<int>(args.num_tokens, 65535);
  if (args.num_experts <= 256) {
    moe_sigmoid_bias_topk_fast_kernel<1><<<blocks, 256, 0, cu_stream>>>(args);
  } else if (args.num_experts <= 512) {
    moe_sigmoid_bias_topk_fast_kernel<2><<<blocks, 256, 0, cu_stream>>>(args);
  } else if (args.num_experts <= 1024) {
    moe_sigmoid_bias_topk_fast_kernel<4><<<blocks, 256, 0, cu_stream>>>(args);
  } else {
    moe_sigmoid_bias_topk_generic_kernel<<<blocks, 256, 0, cu_stream>>>(args);
  }
  return check_kernel_launch("moe_sigmoid_bias_topk_fp32_kernel");
}

// Volta SM70 zero-SMEM-loop 4-way pipelined HMMA884 FP32-output Gate GEMM
// (BM=8, BN=8, 8 warps = 256 threads/CTA, 32 K-splits x 4x uint4 in-flight,
// dual accumulators, 2 KiB epilogue SMEM, 1 barrier total, deterministic,
// zero atomicAdd, lmem == 0B).
__global__ __launch_bounds__(256, 3) void moe_gate_hmma_n8_fp32_kernel(
    MoeRouterArgs args) {
  __shared__ float sred[8][8][8];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int quad = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int split = (warp << 2) | quad;  // 0..31

  const int n_base = static_cast<int>(blockIdx.x) * 8;
  const int h = args.hidden_size;
  const int k_u4 = h >> 3;
  const uint4* b_v = reinterpret_cast<const uint4*>(
      args.gate_weight + static_cast<size_t>(n_base + r) * h);
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  const int m_tiles = ceil_div(args.num_tokens, 8);

  auto red4 = [](float v) -> float {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    return v;
  };

  for (int m_tile = static_cast<int>(blockIdx.y); m_tile < m_tiles;
       m_tile += static_cast<int>(gridDim.y)) {
    const int m_base = m_tile * 8;
    const int a_row = m_base + r;
    const uint4* a_v =
        (a_row < args.num_tokens)
            ? reinterpret_cast<const uint4*>(
                  args.hidden + static_cast<size_t>(a_row) * h)
            : nullptr;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;

    int g = split;
    for (; g + 96 < k_u4; g += 128) {
      const uint4 b0 = __ldcs(b_v + g);
      const uint4 b1 = __ldcs(b_v + g + 32);
      const uint4 b2 = __ldcs(b_v + g + 64);
      const uint4 b3 = __ldcs(b_v + g + 96);
      const uint4 a0 = (a_v != nullptr) ? __ldg(a_v + g) : z4;
      const uint4 a1 = (a_v != nullptr) ? __ldg(a_v + g + 32) : z4;
      ONECAT_SM70_MMA_M8N8K4_F32(c0, c1, c2, c3, c4, c5, c6, c7, a0.x, a0.y,
                                 b0.x, b0.y);
      ONECAT_SM70_MMA_M8N8K4_F32(d0, d1, d2, d3, d4, d5, d6, d7, a0.z, a0.w,
                                 b0.z, b0.w);
      ONECAT_SM70_MMA_M8N8K4_F32(c0, c1, c2, c3, c4, c5, c6, c7, a1.x, a1.y,
                                 b1.x, b1.y);
      ONECAT_SM70_MMA_M8N8K4_F32(d0, d1, d2, d3, d4, d5, d6, d7, a1.z, a1.w,
                                 b1.z, b1.w);
      const uint4 a2 = (a_v != nullptr) ? __ldg(a_v + g + 64) : z4;
      const uint4 a3 = (a_v != nullptr) ? __ldg(a_v + g + 96) : z4;
      ONECAT_SM70_MMA_M8N8K4_F32(c0, c1, c2, c3, c4, c5, c6, c7, a2.x, a2.y,
                                 b2.x, b2.y);
      ONECAT_SM70_MMA_M8N8K4_F32(d0, d1, d2, d3, d4, d5, d6, d7, a2.z, a2.w,
                                 b2.z, b2.w);
      ONECAT_SM70_MMA_M8N8K4_F32(c0, c1, c2, c3, c4, c5, c6, c7, a3.x, a3.y,
                                 b3.x, b3.y);
      ONECAT_SM70_MMA_M8N8K4_F32(d0, d1, d2, d3, d4, d5, d6, d7, a3.z, a3.w,
                                 b3.z, b3.w);
    }
    for (; g < k_u4; g += 32) {
      const uint4 b0 = __ldcs(b_v + g);
      const uint4 a0 = (a_v != nullptr) ? __ldg(a_v + g) : z4;
      ONECAT_SM70_MMA_M8N8K4_F32(c0, c1, c2, c3, c4, c5, c6, c7, a0.x, a0.y,
                                 b0.x, b0.y);
      ONECAT_SM70_MMA_M8N8K4_F32(d0, d1, d2, d3, d4, d5, d6, d7, a0.z, a0.w,
                                 b0.z, b0.w);
    }
    c0 += d0; c1 += d1; c2 += d2; c3 += d3;
    c4 += d4; c5 += d5; c6 += d6; c7 += d7;

    c0 = red4(c0); c1 = red4(c1); c2 = red4(c2); c3 = red4(c3);
    c4 = red4(c4); c5 = red4(c5); c6 = red4(c6); c7 = red4(c7);

    if (quad == 0) {
      const int r_e = ((lane & 16) ? 4 : 0) | (lane & 1);
      const int r_o = r_e | 2;
      const int col0 = lane & 2;
      sred[warp][r_e][col0 + 0] = c0;
      sred[warp][r_e][col0 + 1] = c1;
      sred[warp][r_o][col0 + 0] = c2;
      sred[warp][r_o][col0 + 1] = c3;
      sred[warp][r_e][col0 + 4] = c4;
      sred[warp][r_e][col0 + 5] = c5;
      sred[warp][r_o][col0 + 4] = c6;
      sred[warp][r_o][col0 + 5] = c7;
    }
    __syncthreads();

    if (tid < 64) {
      const int lr = tid >> 3;
      const int lc = tid & 7;
      const int rr = m_base + lr;
      if (rr < args.num_tokens) {
        const float tot =
            ((sred[0][lr][lc] + sred[1][lr][lc]) +
             (sred[2][lr][lc] + sred[3][lr][lc])) +
            ((sred[4][lr][lc] + sred[5][lr][lc]) +
             (sred[6][lr][lc] + sred[7][lr][lc]));
        args.logits_scratch[static_cast<size_t>(rr) * args.num_experts + n_base +
                            lc] = tot;
      }
    }
    if (m_tile + static_cast<int>(gridDim.y) < m_tiles) {
      __syncthreads();
    }
  }
}

// High-occupancy 2D Split-E FP32-accumulate Gate GEMV (4 warps, 4 experts/CTA).
template <int kTileM, bool Vec8>
__global__ __launch_bounds__(128, 4) void moe_gate_gemv_fp16_to_fp32_kernel(
    MoeRouterArgs args) {
  const int warp = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int e = static_cast<int>(blockIdx.x) * 4 + warp;
  if (e >= args.num_experts) return;

  const half* w_row =
      args.gate_weight + static_cast<size_t>(e) * args.hidden_size;
  const int num_t_tiles = ceil_div(args.num_tokens, kTileM);

  for (int t_tile = static_cast<int>(blockIdx.y); t_tile < num_t_tiles;
       t_tile += static_cast<int>(gridDim.y)) {
    const int t0 = t_tile * kTileM;
    const half* x0 = args.hidden + static_cast<size_t>(t0) * args.hidden_size;
    const bool v1 = (kTileM >= 2) && (t0 + 1 < args.num_tokens);
    const bool v2 = (kTileM >= 3) && (t0 + 2 < args.num_tokens);
    const bool v3 = (kTileM >= 4) && (t0 + 3 < args.num_tokens);
    const half* x1 = v1 ? (x0 + args.hidden_size) : x0;
    const half* x2 =
        v2 ? (x0 + static_cast<size_t>(2) * args.hidden_size) : x0;
    const half* x3 =
        v3 ? (x0 + static_cast<size_t>(3) * args.hidden_size) : x0;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if constexpr (Vec8) {
      const int vec_h = args.hidden_size >> 3;
      const uint4* w_v = reinterpret_cast<const uint4*>(w_row);
      const uint4* x0_v = reinterpret_cast<const uint4*>(x0);
      const uint4* x1_v = reinterpret_cast<const uint4*>(x1);
      const uint4* x2_v = reinterpret_cast<const uint4*>(x2);
      const uint4* x3_v = reinterpret_cast<const uint4*>(x3);
      if constexpr (kTileM == 1) {
        int i = lane;
        float acc_b = 0.0f;
        for (; i + 32 < vec_h; i += 64) {
          const uint4 wv0 = __ldcs(w_v + i);
          const uint4 wv1 = __ldcs(w_v + i + 32);
          const uint4 xv0 = __ldg(x0_v + i);
          const uint4 xv1 = __ldg(x0_v + i + 32);
          acc0 += dot8_u4_f32(xv0, u32_to_f2(wv0.x), u32_to_f2(wv0.y),
                              u32_to_f2(wv0.z), u32_to_f2(wv0.w));
          acc_b += dot8_u4_f32(xv1, u32_to_f2(wv1.x), u32_to_f2(wv1.y),
                               u32_to_f2(wv1.z), u32_to_f2(wv1.w));
        }
        if (i < vec_h) {
          const uint4 wv = __ldcs(w_v + i);
          acc0 += dot8_u4_f32(__ldg(x0_v + i), u32_to_f2(wv.x), u32_to_f2(wv.y),
                              u32_to_f2(wv.z), u32_to_f2(wv.w));
        }
        acc0 += acc_b;
      } else {
        for (int i = lane; i < vec_h; i += 32) {
          const uint4 wv = __ldcs(w_v + i);
          const float2 w0 = u32_to_f2(wv.x), w1 = u32_to_f2(wv.y);
          const float2 w2 = u32_to_f2(wv.z), w3 = u32_to_f2(wv.w);
          acc0 += dot8_u4_f32(__ldg(x0_v + i), w0, w1, w2, w3);
          if constexpr (kTileM >= 2) if (v1) acc1 += dot8_u4_f32(__ldg(x1_v + i), w0, w1, w2, w3);
          if constexpr (kTileM >= 3) if (v2) acc2 += dot8_u4_f32(__ldg(x2_v + i), w0, w1, w2, w3);
          if constexpr (kTileM >= 4) if (v3) acc3 += dot8_u4_f32(__ldg(x3_v + i), w0, w1, w2, w3);
        }
      }
    } else {
      for (int k = lane; k < args.hidden_size; k += 32) {
        const float wf = __half2float(__ldg(w_row + k));
        acc0 = fmaf(__half2float(__ldg(x0 + k)), wf, acc0);
        if constexpr (kTileM >= 2) if (v1) acc1 = fmaf(__half2float(__ldg(x1 + k)), wf, acc1);
        if constexpr (kTileM >= 3) if (v2) acc2 = fmaf(__half2float(__ldg(x2 + k)), wf, acc2);
        if constexpr (kTileM >= 4) if (v3) acc3 = fmaf(__half2float(__ldg(x3 + k)), wf, acc3);
      }
    }

    auto store_tok = [&](int t, float acc) {
      acc = warp_reduce_sum(acc);
      if (lane == 0) {
        args.logits_scratch[static_cast<size_t>(t) * args.num_experts + e] = acc;
      }
    };
    store_tok(t0, acc0);
    if constexpr (kTileM >= 2) if (v1) store_tok(t0 + 1, acc1);
    if constexpr (kTileM >= 3) if (v2) store_tok(t0 + 2, acc2);
    if constexpr (kTileM >= 4) if (v3) store_tok(t0 + 3, acc3);
  }
}

// Zero-workspace single-CTA-per-token fused Gate + Sigmoid-Bias Top-K kernel.
template <int kPerThread, bool Vec8>
__global__ __launch_bounds__(256, 2) void moe_gate_fused_single_cta_kernel(
    MoeRouterArgs args) {
  __shared__ uint4 s_hidden_u4[512];
  __shared__ float s_logits[1024];
  __shared__ uint64_t s_warp_max[2][8];
  __shared__ int32_t s_topk_ids[32];

  half* s_hidden = reinterpret_cast<half*>(s_hidden_u4);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const bool cache_hidden = (args.hidden_size <= 4096);

  for (int tok = blockIdx.x; tok < args.num_tokens; tok += gridDim.x) {
    const half* x_row = args.hidden + static_cast<size_t>(tok) * args.hidden_size;
    if (cache_hidden) {
      if constexpr (Vec8) {
        const int vec_h = args.hidden_size >> 3;
        const uint4* xv = reinterpret_cast<const uint4*>(x_row);
        for (int i = tid; i < vec_h; i += 256) s_hidden_u4[i] = __ldg(xv + i);
      } else {
        for (int k = tid; k < args.hidden_size; k += 256) {
          s_hidden[k] = __ldg(x_row + k);
        }
      }
      __syncthreads();
    }
    const half* x_src = cache_hidden ? s_hidden : x_row;

    for (int e = warp; e < args.num_experts; e += 8) {
      const float acc = dot_row_fp16_f32<Vec8>(
          x_src, args.gate_weight + static_cast<size_t>(e) * args.hidden_size,
          args.hidden_size, lane);
      if (lane == 0) s_logits[e] = acc;
    }
    __syncthreads();

    run_topk_from_row<kPerThread>(
        s_logits, args.router_biases,
        args.out_topk_ids + static_cast<size_t>(tok) * args.top_k,
        args.out_topk_weights + static_cast<size_t>(tok) * args.top_k,
        args.num_experts, args.top_k, args.routed_scale, args.bias_on_logits,
        s_warp_max, s_topk_ids, tid);
    __syncthreads();
  }
}

// Zero-workspace fallback for num_experts > 1024.
__global__ __launch_bounds__(256, 2) void moe_gate_fused_generic_kernel(
    MoeRouterArgs args) {
  __shared__ uint4 s_hidden_u4[512];
  __shared__ uint64_t s_warp_max[8];
  __shared__ float s_warp_logit[8];
  __shared__ uint64_t s_best;
  __shared__ int32_t s_topk_ids[32];
  __shared__ float s_topk_logits[32];

  half* s_hidden = reinterpret_cast<half*>(s_hidden_u4);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const bool has_bias = (args.router_biases != nullptr);
  const bool cache_hidden = (args.hidden_size <= 4096);

  for (int tok = blockIdx.x; tok < args.num_tokens; tok += gridDim.x) {
    const half* x_row = args.hidden + static_cast<size_t>(tok) * args.hidden_size;
    if (cache_hidden) {
      for (int k = tid; k < args.hidden_size; k += 256) {
        s_hidden[k] = __ldg(x_row + k);
      }
      __syncthreads();
    }
    const half* x_src = cache_hidden ? s_hidden : x_row;

    uint64_t upper_bound = 0xFFFFFFFFFFFFFFFFull;
    for (int k = 0; k < args.top_k; ++k) {
      uint64_t warp_best = 0ull;
      float warp_best_logit = 0.0f;
      for (int e = warp; e < args.num_experts; e += 8) {
        const float acc = dot_row_fp16_f32<false>(
            x_src, args.gate_weight + static_cast<size_t>(e) * args.hidden_size,
            args.hidden_size, lane);
        if (lane == 0) {
          const float b = has_bias ? __ldg(args.router_biases + e) : 0.0f;
          const uint64_t p =
              pack_router_key_id(acc, b, args.bias_on_logits, e);
          if (p < upper_bound && p > warp_best) {
            warp_best = p;
            warp_best_logit = acc;
          }
        }
      }
      if (lane == 0) {
        s_warp_max[warp] = warp_best;
        s_warp_logit[warp] = warp_best_logit;
      }
      __syncthreads();
      if (warp == 0) {
        uint64_t bp = (lane < 8) ? s_warp_max[lane] : 0ull;
        float bl = (lane < 8) ? s_warp_logit[lane] : 0.0f;
#pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) {
          const uint64_t other = shfl_xor_u64(bp, mask);
          const float o_bl = __shfl_xor_sync(0xFFFFFFFFu, bl, mask);
          if (other > bp) {
            bp = other;
            bl = o_bl;
          }
        }
        if (lane == 0) {
          s_best = bp;
          s_topk_ids[k] = unpack_router_id(bp);
          s_topk_logits[k] = bl;
        }
      }
      __syncthreads();
      upper_bound = s_best;
    }

    if (tid < 32) {
      const int32_t eid = (tid < args.top_k) ? s_topk_ids[tid] : 0;
      const float lg = (tid < args.top_k) ? s_topk_logits[tid] : 0.0f;
      write_topk_scores_epilogue(
          eid, lg, args.out_topk_ids + static_cast<size_t>(tok) * args.top_k,
          args.out_topk_weights + static_cast<size_t>(tok) * args.top_k,
          args.top_k, args.routed_scale, tid);
    }
    __syncthreads();
  }
}

template <bool Vec8>
void dispatch_gate_gemv(const MoeRouterArgs& args, cudaStream_t s) {
  const int grid_x = ceil_div(args.num_experts, 4);
  if (args.num_tokens == 1) {
    moe_gate_gemv_fp16_to_fp32_kernel<1, Vec8>
        <<<dim3(grid_x, 1, 1), 128, 0, s>>>(args);
  } else {
    const int grid_y = std::min<int>(ceil_div(args.num_tokens, 4), 65535);
    moe_gate_gemv_fp16_to_fp32_kernel<4, Vec8>
        <<<dim3(grid_x, grid_y, 1), 128, 0, s>>>(args);
  }
}

template <bool Vec8>
void dispatch_gate_fused_single_cta(const MoeRouterArgs& args, int blocks,
                                    cudaStream_t s) {
  if (args.num_experts <= 256) {
    moe_gate_fused_single_cta_kernel<1, Vec8><<<blocks, 256, 0, s>>>(args);
  } else if (args.num_experts <= 512) {
    moe_gate_fused_single_cta_kernel<2, Vec8><<<blocks, 256, 0, s>>>(args);
  } else {
    moe_gate_fused_single_cta_kernel<4, Vec8><<<blocks, 256, 0, s>>>(args);
  }
}

}  // namespace

// ============================================================================
// Pure-C ABI Entry Points
// ============================================================================

extern "C" OnecatStatus onecat_wide_res_init_fp16(
    const void* hidden_in, void* streams_out, int32_t num_tokens,
    int32_t num_streams, int32_t hidden_size, OnecatStream stream) {
  if (num_tokens < 0 || num_streams < 0 || hidden_size < 0) {
    return invalid_arg("onecat_wide_res_init_fp16: negative dimensions");
  }
  if (num_tokens == 0 || num_streams == 0 || hidden_size == 0) return ONECAT_OK;
  if (hidden_in == nullptr || streams_out == nullptr) {
    return invalid_arg("onecat_wide_res_init_fp16: null pointer");
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "wide_res");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const bool vec8 = ((hidden_size & 7) == 0) && is_aligned16(hidden_in) &&
                    is_aligned16(streams_out);
  const int blocks = std::min<int>(num_tokens, 65535);
  if (vec8) {
    wide_res_init_fp16_kernel<true><<<blocks, 256, 0, cu_stream>>>(
        static_cast<const half*>(hidden_in), static_cast<half*>(streams_out),
        num_tokens, num_streams, hidden_size);
  } else {
    wide_res_init_fp16_kernel<false><<<blocks, 256, 0, cu_stream>>>(
        static_cast<const half*>(hidden_in), static_cast<half*>(streams_out),
        num_tokens, num_streams, hidden_size);
  }
  return check_kernel_launch("wide_res_init_fp16_kernel");
}

extern "C" OnecatStatus onecat_wide_res_write_read_rmsnorm_fp16(
    const OnecatWideResDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    return invalid_arg("onecat_wide_res_write_read_rmsnorm_fp16: null desc");
  }
  if (desc->num_tokens < 0 || desc->hidden_size < 0 || desc->num_streams < 1 ||
      desc->num_streams > 8) {
    return invalid_arg(
        "onecat_wide_res_write_read_rmsnorm_fp16: invalid dimensions");
  }
  if (desc->num_tokens == 0 || desc->hidden_size == 0) return ONECAT_OK;
  if (desc->streams_in == nullptr) {
    return invalid_arg(
        "onecat_wide_res_write_read_rmsnorm_fp16: null streams_in");
  }

  const bool has_write = (desc->update != nullptr);
  const bool has_extra = (desc->extra_update != nullptr);
  if (has_extra && !has_write) {
    return invalid_arg(
        "onecat_wide_res_write_read_rmsnorm_fp16: extra_update without update");
  }
  if (has_write && (desc->streams_out == nullptr ||
                    desc->write_logit == nullptr ||
                    desc->retention_logit == nullptr)) {
    return invalid_arg(
        "onecat_wide_res_write_read_rmsnorm_fp16: incomplete write args");
  }
  if ((desc->read_logit1 != nullptr &&
       (desc->norm_weight1 == nullptr || desc->out1 == nullptr)) ||
      (desc->read_logit2 != nullptr &&
       (desc->norm_weight2 == nullptr || desc->out2 == nullptr))) {
    return invalid_arg(
        "onecat_wide_res_write_read_rmsnorm_fp16: incomplete read args");
  }

  WideResArgs args{
      static_cast<const half*>(desc->streams_in),
      static_cast<half*>(desc->streams_out),
      static_cast<const half*>(desc->update),
      static_cast<const half*>(desc->extra_update),
      desc->write_logit, desc->retention_logit,
      desc->read_logit1, static_cast<const half*>(desc->norm_weight1),
      static_cast<half*>(desc->out1),
      desc->read_logit2, static_cast<const half*>(desc->norm_weight2),
      static_cast<half*>(desc->out2),
      desc->num_tokens, desc->num_streams, desc->hidden_size,
      desc->max_forget, desc->eps1, desc->eps2};
  if (args.read_logit1 == nullptr && args.read_logit2 != nullptr) {
    args.read_logit1 = args.read_logit2;
    args.norm_weight1 = args.norm_weight2;
    args.out1 = args.out2;
    args.eps1 = args.eps2;
    args.read_logit2 = nullptr; args.norm_weight2 = nullptr;
    args.out2 = nullptr; args.eps2 = 0.0f;
  }

  const bool has_read1 = (args.read_logit1 != nullptr);
  const bool has_read2 = (args.read_logit2 != nullptr);
  if (!has_write && !has_read1) return ONECAT_OK;

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "wide_res");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const bool aligned =
      ((args.hidden_size & 7) == 0) && (args.hidden_size <= 4096) &&
      is_aligned16(args.streams_in) &&
      (!has_write || (is_aligned16(args.streams_out) && is_aligned16(args.update))) &&
      (!has_extra || is_aligned16(args.extra_update)) &&
      (!has_read1 || (is_aligned16(args.norm_weight1) && is_aligned16(args.out1))) &&
      (!has_read2 || (is_aligned16(args.norm_weight2) && is_aligned16(args.out2)));

  const int blocks = std::min<int>(args.num_tokens, 65535);
  if (aligned) {
    const int vec_h = args.hidden_size >> 3;
    if (vec_h <= 256) dispatch_wide_res_fast<256, 2>(args, has_write, has_read1, has_read2, blocks, cu_stream);
    else if (vec_h <= 384) dispatch_wide_res_fast<384, 1>(args, has_write, has_read1, has_read2, blocks, cu_stream);
    else dispatch_wide_res_fast<512, 1>(args, has_write, has_read1, has_read2, blocks, cu_stream);
    return check_kernel_launch("wide_res_fast_kernel");
  }
  wide_res_generic_kernel<<<blocks, 256, 0, cu_stream>>>(args);
  return check_kernel_launch("wide_res_generic_kernel");
}

extern "C" OnecatStatus onecat_clamped_relu2_fp16(
    const void* input, void* output, int64_t numel, float clamp_scale,
    OnecatStream stream) {
  if (numel < 0 || std::isnan(clamp_scale) || std::isinf(clamp_scale)) {
    return invalid_arg(
        "onecat_clamped_relu2_fp16: invalid numel or non-finite clamp_scale");
  }
  if (numel == 0) return ONECAT_OK;
  if (input == nullptr || output == nullptr) {
    return invalid_arg("onecat_clamped_relu2_fp16: null pointer");
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "wide_res");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const bool vec8 = (numel >= 8) && is_aligned16(input) && is_aligned16(output);
  const int64_t work = vec8 ? std::max<int64_t>(numel >> 3, 1) : numel;
  const int blocks =
      static_cast<int>(std::min<int64_t>(ceil_div<int64_t>(work, 256), 65535));
  if (vec8) {
    clamped_relu2_fp16_kernel<true><<<blocks, 256, 0, cu_stream>>>(
        static_cast<const half*>(input), static_cast<half*>(output), numel,
        clamp_scale);
  } else {
    clamped_relu2_fp16_kernel<false><<<blocks, 256, 0, cu_stream>>>(
        static_cast<const half*>(input), static_cast<half*>(output), numel,
        clamp_scale);
  }
  return check_kernel_launch("clamped_relu2_fp16_kernel");
}

extern "C" OnecatStatus onecat_moe_sigmoid_bias_topk_fp32(
    const OnecatMoeSigmoidTopkDesc* desc, OnecatStream stream) {
  if (desc == nullptr) return invalid_arg("onecat_moe_sigmoid_bias_topk_fp32: null desc");
  if (desc->num_tokens < 0 || desc->num_experts < 0 || desc->top_k < 0) {
    return invalid_arg("onecat_moe_sigmoid_bias_topk_fp32: negative dimensions");
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  if (desc->num_experts <= 0 || desc->top_k <= 0 || desc->top_k > 32 ||
      desc->top_k > desc->num_experts) {
    return invalid_arg("onecat_moe_sigmoid_bias_topk_fp32: invalid num_experts or top_k");
  }
  if (desc->logits_fp32 == nullptr || desc->out_topk_ids == nullptr ||
      desc->out_topk_weights == nullptr) {
    return invalid_arg("onecat_moe_sigmoid_bias_topk_fp32: null pointer");
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "wide_res");
  }
  const MoeRouterArgs args{
      nullptr, nullptr, desc->logits_fp32, desc->router_biases, nullptr,
      desc->out_topk_ids, desc->out_topk_weights, desc->num_tokens, 0,
      desc->num_experts, desc->top_k, desc->routed_scale, desc->bias_on_logits};
  return launch_sigmoid_bias_topk_fp32(args,
                                       onecat::detail::unwrap_stream(stream));
}

extern "C" OnecatStatus onecat_moe_gate_sigmoid_bias_topk_fp16(
    const OnecatMoeSigmoidTopkDesc* desc, OnecatStream stream) {
  if (desc == nullptr) return invalid_arg("onecat_moe_gate_sigmoid_bias_topk_fp16: null desc");
  if (desc->num_tokens < 0 || desc->hidden_size < 0 || desc->num_experts < 0 ||
      desc->top_k < 0) {
    return invalid_arg("onecat_moe_gate_sigmoid_bias_topk_fp16: negative dimensions");
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  if (desc->hidden_size <= 0 || desc->num_experts <= 0 || desc->top_k <= 0 ||
      desc->top_k > 32 || desc->top_k > desc->num_experts) {
    return invalid_arg("onecat_moe_gate_sigmoid_bias_topk_fp16: invalid dimensions");
  }
  if (desc->hidden_fp16 == nullptr || desc->gate_weight_fp16 == nullptr ||
      desc->out_topk_ids == nullptr || desc->out_topk_weights == nullptr) {
    return invalid_arg("onecat_moe_gate_sigmoid_bias_topk_fp16: null pointer");
  }

  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "wide_res");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const MoeRouterArgs args{
      static_cast<const half*>(desc->hidden_fp16),
      static_cast<const half*>(desc->gate_weight_fp16),
      desc->logits_scratch, desc->router_biases, desc->logits_scratch,
      desc->out_topk_ids, desc->out_topk_weights, desc->num_tokens,
      desc->hidden_size, desc->num_experts, desc->top_k, desc->routed_scale,
      desc->bias_on_logits};
  const bool vec8 = ((args.hidden_size & 7) == 0) &&
                    is_aligned16(args.hidden) && is_aligned16(args.gate_weight);

  if (args.logits_scratch != nullptr) {
    if (vec8 && args.num_tokens >= 2 && (args.num_experts & 7) == 0 &&
        (args.hidden_size & 127) == 0 && args.hidden_size >= 256) {
      const dim3 grid(
          static_cast<unsigned int>(args.num_experts >> 3),
          static_cast<unsigned int>(
              std::min<int32_t>(ceil_div(args.num_tokens, 8), 65535)),
          1u);
      moe_gate_hmma_n8_fp32_kernel<<<grid, 256, 0, cu_stream>>>(args);
      const OnecatStatus st =
          check_kernel_launch("moe_gate_hmma_n8_fp32_kernel");
      if (st != ONECAT_OK) return st;
      return launch_sigmoid_bias_topk_fp32(args, cu_stream);
    }
    if (vec8) dispatch_gate_gemv<true>(args, cu_stream);
    else dispatch_gate_gemv<false>(args, cu_stream);
    const OnecatStatus st =
        check_kernel_launch("moe_gate_gemv_fp16_to_fp32_kernel");
    if (st != ONECAT_OK) return st;
    return launch_sigmoid_bias_topk_fp32(args, cu_stream);
  }

  const int blocks = std::min<int>(args.num_tokens, 65535);
  if (args.num_experts <= 1024) {
    if (vec8) dispatch_gate_fused_single_cta<true>(args, blocks, cu_stream);
    else dispatch_gate_fused_single_cta<false>(args, blocks, cu_stream);
    return check_kernel_launch("moe_gate_fused_single_cta_kernel");
  }
  moe_gate_fused_generic_kernel<<<blocks, 256, 0, cu_stream>>>(args);
  return check_kernel_launch("moe_gate_fused_generic_kernel");
}
