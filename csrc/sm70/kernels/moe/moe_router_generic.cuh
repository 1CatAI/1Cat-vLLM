// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Generic runtime-dimension fallback kernels for MoE Router
// (large-E Top-K + generic Router/SharedUp/RoutePlan, SM70, lmem == 0).
// Included inside moe_router.cu anonymous namespace.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.
#pragma once

template <int ScoringFunc, bool LogitsFp32>
__global__ __launch_bounds__(256, 4) void moe_router_topk_large_e_kernel(
    const void* __restrict__ logits, const float* __restrict__ e_score_bias,
    int32_t* __restrict__ out_expert_ids, float* __restrict__ out_expert_weights,
    int32_t num_tokens, int32_t num_experts, int32_t top_k, bool norm_topk_prob,
    float routed_scaling_factor) {
  __shared__ float s_red[8];
  __shared__ float s_wv[8];
  __shared__ int32_t s_wi[8];
  __shared__ float s_ws[8];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const size_t row_off = static_cast<size_t>(tok) * num_experts;
  const size_t out_off = static_cast<size_t>(tok) * top_k;

  auto read_logit = [&](int32_t e) -> float {
    if constexpr (LogitsFp32) {
      return __ldg(static_cast<const float*>(logits) + row_off + e);
    } else {
      return __half2float(__ldg(static_cast<const half*>(logits) + row_off + e));
    }
  };

  float max_v = -INFINITY;
  float inv_sum_exp = 1.0f;
  if constexpr (ScoringFunc == 0) {
    for (int32_t e = tid; e < num_experts; e += 256) {
      max_v = fmaxf(max_v, read_logit(e));
    }
    max_v = block_reduce_max<8>(max_v, s_red);
    float sum_exp = 0.0f;
    for (int32_t e = tid; e < num_experts; e += 256) {
      const float v = read_logit(e);
      const float ex =
          isfinite(max_v)
              ? (isnan(v) ? 0.0f : __expf(v - max_v))
              : ((max_v > 0.0f && isinf(v) && v > 0.0f) ? 1.0f : 0.0f);
      sum_exp += ex;
    }
    sum_exp = block_reduce_sum<8>(sum_exp, s_red);
    inv_sum_exp = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
  }

  auto eval_score = [&](int32_t e) -> float {
    const float v = read_logit(e);
    if constexpr (ScoringFunc == 0) {
      const float ex =
          isfinite(max_v)
              ? (isnan(v) ? 0.0f : __expf(v - max_v))
              : ((max_v > 0.0f && isinf(v) && v > 0.0f) ? 1.0f : 0.0f);
      return ex * inv_sum_exp;
    } else if constexpr (ScoringFunc == 1) {
      return 1.0f / (1.0f + __expf(-v));
    } else {
      const float sp =
          (v > 20.0f) ? v : ((v < -20.0f) ? __expf(v) : __logf(1.0f + __expf(v)));
      return sqrtf(fmaxf(sp, 0.0f));
    }
  };

  float prev_val = INFINITY;
  int32_t prev_id = -1;
  float sum_w = 0.0f;

  for (int32_t k = 0; k < top_k; ++k) {
    float bv = -INFINITY;
    int32_t bi = num_experts;
    float bs = 0.0f;
    for (int32_t e = tid; e < num_experts; e += 256) {
      const float sc = eval_score(e);
      const float ch =
          (e_score_bias != nullptr) ? (sc + __ldg(e_score_bias + e)) : sc;
      if (ch < prev_val || (ch == prev_val && e > prev_id)) {
        if (ch > bv || (ch == bv && e < bi)) {
          bv = ch;
          bi = e;
          bs = sc;
        }
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
      const float os = __shfl_xor_sync(0xffffffffu, bs, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
        bs = os;
      }
    }
    if (lane == 0) {
      s_wv[warp] = bv;
      s_wi[warp] = bi;
      s_ws[warp] = bs;
    }
    __syncthreads();
    if (warp == 0) {
      float v = (lane < 8) ? s_wv[lane] : -INFINITY;
      int32_t id = (lane < 8) ? s_wi[lane] : num_experts;
      float sc = (lane < 8) ? s_ws[lane] : 0.0f;
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, id, off);
        const float os = __shfl_xor_sync(0xffffffffu, sc, off);
        if (ov > v || (ov == v && oi < id)) {
          v = ov;
          id = oi;
          sc = os;
        }
      }
      if (lane == 0) {
        s_wv[0] = v;
        s_wi[0] = id;
        s_ws[0] = sc;
      }
    }
    __syncthreads();
    prev_val = s_wv[0];
    prev_id = s_wi[0];
    const float chosen_w = s_ws[0];
    sum_w += chosen_w;
    if (tid == 0) {
      const int32_t safe_id =
          (prev_id >= 0 && prev_id < num_experts) ? prev_id : 0;
      out_expert_ids[out_off + k] = safe_id;
      out_expert_weights[out_off + k] = chosen_w;
    }
    __syncthreads();
  }

  const float scale =
      (norm_topk_prob && sum_w > 0.0f)
          ? (routed_scaling_factor / (sum_w + 1e-20f))
          : routed_scaling_factor;
  for (int32_t k = tid; k < top_k; k += 256) {
    out_expert_weights[out_off + k] *= scale;
  }
}

__device__ __forceinline__ void router_gen_mma_8n8k4(float c[8], uint32_t a0,
                                                     uint32_t a1, uint32_t b0,
                                                     uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]),
        "+f"(c[6]), "+f"(c[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// Single-CTA fused Warp-Per-Token Top-10 Softmax + Deterministic Ascending CSR
// Route Planner for Flash-Next decode/verify (1 <= M <= 8, E == 512, K == 10).
// Eliminates separate topk_multi_cta + csr_from_ids launches, perm global
// roundtrip, and heavy 512-thread CSR scratch. Bit-exact parity with
// skinny_moe_router_topk_multi_cta_kernel<512, 10>, zero global BSS, lmem == 0B.
__global__ __launch_bounds__(256, 4) void skinny_moe_router_topk_csr_m8_e512_k10_kernel(
    const half* __restrict__ router_out, float* __restrict__ weights,
    int32_t* __restrict__ perm, int32_t* __restrict__ gids,
    int32_t* __restrict__ goff, int32_t m) {
  __shared__ uint16_t s_ids[80];
  __shared__ int s_counts[512];
  __shared__ int s_offsets[512];
  __shared__ int s_warp_cnt[8];
  __shared__ int s_warp_grp[8];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int num_slots = m * 10;

  // Issue coalesced FP16 logit loads before SMEM zeroing to overlap L2 latency.
  uint4 raw0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 raw1 = make_uint4(0u, 0u, 0u, 0u);
  if (warp < m) {
    const half* rptr = router_out + static_cast<size_t>(warp) * 512;
    raw0 = __ldg(reinterpret_cast<const uint4*>(rptr + lane * 8));
    raw1 = __ldg(reinterpret_cast<const uint4*>(rptr + 256 + lane * 8));
  }

  s_counts[tid] = 0;
  s_counts[tid + 256] = 0;
  if (tid < num_slots) {
    gids[tid] = 0;
    goff[tid] = num_slots;
  }
  if (tid == 0) goff[num_slots] = num_slots;
  __syncthreads();

  if (warp < m) {
    const int base0 = lane * 8;
    const int base1 = 256 + lane * 8;
    bool invalid = false, finite_max = false;
    auto unpack_pair = [&](uint32_t w, int id0, unsigned& k0, unsigned& k1) {
      const unsigned b0 = w & 0xffffu;
      const unsigned b1 = w >> 16;
      invalid |= ((b0 & 0x7fffu) > 0x7c00u) || (b0 == 0x7c00u);
      finite_max |= (b0 != 0xfc00u);
      invalid |= ((b1 & 0x7fffu) > 0x7c00u) || (b1 == 0x7c00u);
      finite_max |= (b1 != 0xfc00u);
      k0 = rsp_key(__ushort_as_half(static_cast<unsigned short>(b0)), id0);
      k1 = rsp_key(__ushort_as_half(static_cast<unsigned short>(b1)), id0 + 1);
    };

    unsigned ka0, ka1, ka2, ka3;
    unsigned kb0, kb1, kb2, kb3;
    unsigned kc0, kc1, kc2, kc3;
    unsigned kd0, kd1, kd2, kd3;
    unpack_pair(raw0.x, base0 + 0, ka0, ka1);
    unpack_pair(raw0.y, base0 + 2, ka2, ka3);
    unpack_pair(raw0.z, base0 + 4, kb0, kb1);
    unpack_pair(raw0.w, base0 + 6, kb2, kb3);
    unpack_pair(raw1.x, base1 + 0, kc0, kc1);
    unpack_pair(raw1.y, base1 + 2, kc2, kc3);
    unpack_pair(raw1.z, base1 + 4, kd0, kd1);
    unpack_pair(raw1.w, base1 + 6, kd2, kd3);

    const bool row_invalid = __any_sync(0xffffffffu, invalid) ||
                             !__any_sync(0xffffffffu, finite_max);
    if (__builtin_expect(row_invalid, 0)) {
      if (lane < 10) {
        weights[static_cast<size_t>(warp) * 10 + lane] = 0.0f;
        const int ir = atomicAdd(&s_counts[lane], 1);
        s_ids[warp * 10 + lane] = static_cast<uint16_t>((ir << 9) | lane);
      }
    } else {
      auto sort4_desc = [](unsigned& x0, unsigned& x1, unsigned& x2,
                           unsigned& x3) {
        rsp_cswap_desc(x0, x1);
        rsp_cswap_desc(x2, x3);
        rsp_cswap_desc(x0, x2);
        rsp_cswap_desc(x1, x3);
        rsp_cswap_desc(x1, x2);
      };
      sort4_desc(ka0, ka1, ka2, ka3);
      sort4_desc(kb0, kb1, kb2, kb3);
      sort4_desc(kc0, kc1, kc2, kc3);
      sort4_desc(kd0, kd1, kd2, kd3);

      unsigned own_winner = 0u;
      float largest = 0.0f;
#pragma unroll
      for (int rank = 0; rank < 10; ++rank) {
        const unsigned head = max(max(ka0, kb0), max(kc0, kd0));
        const unsigned winner = rsp_warp_max(head);
        if (rank == 0) largest = rsp_unpack(winner);
        if (lane == rank) own_winner = winner;
        if (ka0 == winner) {
          ka0 = ka1;
          ka1 = ka2;
          ka2 = ka3;
          ka3 = 0u;
        } else if (kb0 == winner) {
          kb0 = kb1;
          kb1 = kb2;
          kb2 = kb3;
          kb3 = 0u;
        } else if (kc0 == winner) {
          kc0 = kc1;
          kc1 = kc2;
          kc2 = kc3;
          kc3 = 0u;
        } else if (kd0 == winner) {
          kd0 = kd1;
          kd1 = kd2;
          kd2 = kd3;
          kd3 = 0u;
        }
      }

      float exponential = 0.0f;
      if (lane < 10) {
        const float scaled =
            (rsp_unpack(own_winner) - largest) * 1.4426950408889634f;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(exponential) : "f"(scaled));
      }
      float den = exponential;
      den += __shfl_xor_sync(0xffffffffu, den, 1);
      den += __shfl_xor_sync(0xffffffffu, den, 2);
      den += __shfl_xor_sync(0xffffffffu, den, 4);
      den += __shfl_xor_sync(0xffffffffu, den, 8);
      if (lane < 10) {
        float norm_w;
        asm("div.full.f32 %0, %1, %2;"
            : "=f"(norm_w)
            : "f"(exponential), "f"(den));
        weights[static_cast<size_t>(warp) * 10 + lane] = norm_w;
        const int eid = 511 - static_cast<int>(own_winner & 511u);
        const int ir = atomicAdd(&s_counts[eid], 1);
        s_ids[warp * 10 + lane] = static_cast<uint16_t>((ir << 9) | eid);
      }
    }
  }
  __syncthreads();

  // Phase 2: 2-experts-per-thread parallel prefix sum in strict ascending e
  // order (warp w owns contiguous experts [64*w .. 64*w + 63]).
  const int e0 = tid << 1;
  const int e1 = e0 + 1;
  const int c0 = s_counts[e0];
  const int c1 = s_counts[e1];
  const int a0 = (c0 > 0) ? 1 : 0;
  const int a1 = (c1 > 0) ? 1 : 0;
  const int c_pair = c0 + c1;
  const int a_pair = a0 + a1;

  int w_cnt = c_pair;
  int w_grp = a_pair;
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
    s_warp_cnt[warp] = w_cnt;
    s_warp_grp[warp] = w_grp;
  }
  __syncthreads();

  int p_cnt = 0;
  int p_grp = 0;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    if (w < warp) {
      p_cnt += s_warp_cnt[w];
      p_grp += s_warp_grp[w];
    }
  }
  const int base_cnt0 = p_cnt + w_cnt - c_pair;
  const int base_grp0 = p_grp + w_grp - a_pair;
  s_offsets[e0] = base_cnt0;
  s_offsets[e1] = base_cnt0 + c0;
  if (c0 > 0 && base_grp0 < num_slots) {
    gids[base_grp0] = e0;
    goff[base_grp0] = base_cnt0;
  }
  if (c1 > 0 && (base_grp0 + a0) < num_slots) {
    gids[base_grp0 + a0] = e1;
    goff[base_grp0 + a0] = base_cnt0 + c0;
  }
  __syncthreads();

  // Phase 3: Zero-atomic CSR scatter using pre-assigned in-expert rank `ir`.
  if (tid < num_slots) {
    const uint16_t packed = s_ids[tid];
    const int e = static_cast<int>(packed & 511u);
    const int ir = static_cast<int>(packed >> 9);
    perm[s_offsets[e] + ir] = tid;
  }
}

__device__ __forceinline__ float router_gen_qp_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  return v;
}

__device__ __forceinline__ void router_gen_store_warp_tile(float* s_warp_row,
                                                           const float acc[8],
                                                           int32_t lane,
                                                           int32_t qp) {
  const float v0 = router_gen_qp_sum(acc[0]);
  const float v1 = router_gen_qp_sum(acc[1]);
  const float v2 = router_gen_qp_sum(acc[2]);
  const float v3 = router_gen_qp_sum(acc[3]);
  const float v4 = router_gen_qp_sum(acc[4]);
  const float v5 = router_gen_qp_sum(acc[5]);
  const float v6 = router_gen_qp_sum(acc[6]);
  const float v7 = router_gen_qp_sum(acc[7]);
  if (qp == 0) {
    const int32_t out_r0 = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int32_t out_r2 = out_r0 | 2;
    const int32_t out_c0 = ((lane >> 1) & 1) << 1;
    *reinterpret_cast<float2*>(s_warp_row + out_r0 * 8 + out_c0) =
        make_float2(v0, v1);
    *reinterpret_cast<float2*>(s_warp_row + out_r2 * 8 + out_c0) =
        make_float2(v2, v3);
    *reinterpret_cast<float2*>(s_warp_row + out_r0 * 8 + out_c0 + 4) =
        make_float2(v4, v5);
    *reinterpret_cast<float2*>(s_warp_row + out_r2 * 8 + out_c0 + 4) =
        make_float2(v6, v7);
  }
}

// Single-launch HMMA884 fused Router Logits + SharedUp+SiLU for arbitrary
// non-flagship shapes with (H % 16 == 0, E % 8 == 0, shared_inter % 8 == 0),
// e.g. Flash-Next (H=2560, E=512, shared_inter=160).
// - Balances Flash-Next onto exact 80 CTAs (20 shared + 4 dual-router + 56
//   single-router = 1.00 wave on V100, cutting peak SM load from 120->80 KiB).
// - Double-buffered software prefetch hides __ldcs latency behind HMMA884.
// - In-warp qp shuffle (32 -> 8 partials) + padded 4.25 KiB SMEM + 256-thread
//   bank-conflict-free 4-way epilogue (1 barrier total, lmem == 0B).
template <int32_t kHiddenStatic = 0>
__global__ __launch_bounds__(256, 4) void moe_router_shared_up_hmma_generic_kernel(
    const half* __restrict__ x, const half* __restrict__ rw,
    const half* __restrict__ sw, half* __restrict__ router_out,
    half* __restrict__ shared_out, int32_t num_tokens, int32_t num_experts,
    int32_t hidden_size, int32_t shared_inter, int32_t pair_ctas) {
  static_assert(kHiddenStatic == 0 || (kHiddenStatic % 512) == 0,
                "kHiddenStatic must be 0 or a multiple of 512");
  constexpr int32_t kLd = 68;  // 68 % 32 == 4 -> zero bank conflicts in 4-way epilogue
  __shared__ __align__(16) float s_p0[8][kLd];  // 2,176 B
  __shared__ __align__(16) float s_p1[8][kLd];  // 2,176 B (4,352 B total -> 4+ CTAs/SM)

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t qp = (lane >> 2) & 3;
  const int32_t qp_id = warp * 4 + qp;
  const int32_t r = (lane & 3) + ((lane & 16) ? 4 : 0);

  const int32_t tok_base = static_cast<int32_t>(blockIdx.y) * 8;
  const int32_t rows = min(8, num_tokens - tok_base);
  if (rows <= 0) return;

  const int32_t H = (kHiddenStatic > 0) ? kHiddenStatic : hidden_size;
  const int32_t sh_blocks = shared_inter >> 3;
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const bool is_shared = (bx < sh_blocks);
  const bool is_dual_router = (!is_shared && bx < sh_blocks + pair_ctas);
  const int32_t n_groups = H >> 4;
  const int32_t max_iters = (n_groups + 31) >> 5;
  const int32_t safe_r = (r < rows) ? r : 0;
  const half* x_row = x + static_cast<size_t>(tok_base + safe_r) * H;

  if (is_shared || is_dual_router) {
    const int32_t col_base = bx * 8;
    const int32_t e0_base = (bx - sh_blocks) * 16;
    const half* w0_row =
        is_shared ? (sw + static_cast<size_t>(col_base + r) * H)
                  : (rw + static_cast<size_t>(e0_base + r) * H);
    const half* w1_row =
        is_shared ? (sw + static_cast<size_t>(shared_inter + col_base + r) * H)
                  : (rw + static_cast<size_t>(e0_base + 8 + r) * H);
    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    uint4 a0, w00, w10;
    if (kHiddenStatic > 0 || qp_id < n_groups) {
      const int32_t k0 = qp_id * 16;
      a0 = __ldg(reinterpret_cast<const uint4*>(x_row + k0));
      w00 = __ldcs(reinterpret_cast<const uint4*>(w0_row + k0));
      w10 = __ldcs(reinterpret_cast<const uint4*>(w1_row + k0));
    } else {
      a0 = make_uint4(0u, 0u, 0u, 0u);
      w00 = a0;
      w10 = a0;
    }
#pragma unroll 1
    for (int32_t it = 0; it < max_iters; ++it) {
      const int32_t kg = it * 32 + qp_id;
      const int32_t k_off = kg * 16;
      uint4 a1, w01, w11;
      if (kHiddenStatic > 0 || kg < n_groups) {
        a1 = __ldg(reinterpret_cast<const uint4*>(x_row + k_off + 8));
        w01 = __ldcs(reinterpret_cast<const uint4*>(w0_row + k_off + 8));
        w11 = __ldcs(reinterpret_cast<const uint4*>(w1_row + k_off + 8));
      } else {
        a1 = make_uint4(0u, 0u, 0u, 0u);
        w01 = a1;
        w11 = a1;
      }
      router_gen_mma_8n8k4(acc0, a0.x, a0.y, w00.x, w00.y);
      router_gen_mma_8n8k4(acc1, a0.x, a0.y, w10.x, w10.y);
      router_gen_mma_8n8k4(acc0, a0.z, a0.w, w00.z, w00.w);
      router_gen_mma_8n8k4(acc1, a0.z, a0.w, w10.z, w10.w);

      if (it + 1 < max_iters) {
        const int32_t kg_n = kg + 32;
        if (kHiddenStatic > 0 || kg_n < n_groups) {
          const int32_t k_off_n = kg_n * 16;
          a0 = __ldg(reinterpret_cast<const uint4*>(x_row + k_off_n));
          w00 = __ldcs(reinterpret_cast<const uint4*>(w0_row + k_off_n));
          w10 = __ldcs(reinterpret_cast<const uint4*>(w1_row + k_off_n));
        } else {
          a0 = make_uint4(0u, 0u, 0u, 0u);
          w00 = a0;
          w10 = a0;
        }
      }
      router_gen_mma_8n8k4(acc0, a1.x, a1.y, w01.x, w01.y);
      router_gen_mma_8n8k4(acc1, a1.x, a1.y, w11.x, w11.y);
      router_gen_mma_8n8k4(acc0, a1.z, a1.w, w01.z, w01.w);
      router_gen_mma_8n8k4(acc1, a1.z, a1.w, w11.z, w11.w);
    }

    router_gen_store_warp_tile(s_p0[warp], acc0, lane, qp);
    router_gen_store_warp_tile(s_p1[warp], acc1, lane, qp);
    __syncthreads();

    const int32_t elem = tid >> 2;
    const int32_t sub = tid & 3;
    const int32_t rl = elem >> 3;
    const int32_t cl = elem & 7;
    float sum0 = s_p0[sub * 2][elem] + s_p0[sub * 2 + 1][elem];
    float sum1 = s_p1[sub * 2][elem] + s_p1[sub * 2 + 1][elem];
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
    if (sub == 0 && rl < rows) {
      if (is_shared) {
        const float g_h = __half2float(__float2half_rn(sum0));
        const float u_h = __half2float(__float2half_rn(sum1));
        shared_out[static_cast<size_t>(tok_base + rl) * shared_inter +
                   col_base + cl] =
            __float2half_rn(__fdividef(g_h, 1.0f + __expf(-g_h)) * u_h);
      } else {
        const size_t rbase =
            static_cast<size_t>(tok_base + rl) * num_experts + e0_base + cl;
        router_out[rbase] = __float2half_rn(sum0);
        router_out[rbase + 8] = __float2half_rn(sum1);
      }
    }
    return;
  }

  const int32_t sidx = bx - sh_blocks - pair_ctas;
  const int32_t e_base = (pair_ctas * 2 + sidx) * 8;
  if (e_base >= num_experts) return;
  const half* w_row = rw + static_cast<size_t>(e_base + r) * H;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  uint4 a0, a1, b0, b1;
  if (kHiddenStatic > 0 || qp_id < n_groups) {
    const int32_t k0 = qp_id * 16;
    a0 = __ldg(reinterpret_cast<const uint4*>(x_row + k0));
    a1 = __ldg(reinterpret_cast<const uint4*>(x_row + k0 + 8));
    b0 = __ldcs(reinterpret_cast<const uint4*>(w_row + k0));
    b1 = __ldcs(reinterpret_cast<const uint4*>(w_row + k0 + 8));
  } else {
    a0 = make_uint4(0u, 0u, 0u, 0u);
    a1 = a0;
    b0 = a0;
    b1 = a0;
  }
#pragma unroll 1
  for (int32_t it = 0; it < max_iters; ++it) {
    uint4 a0_n = make_uint4(0u, 0u, 0u, 0u), a1_n = a0_n, b0_n = a0_n,
          b1_n = a0_n;
    if (it + 1 < max_iters) {
      const int32_t kg_n = (it + 1) * 32 + qp_id;
      if (kHiddenStatic > 0 || kg_n < n_groups) {
        const int32_t k_off_n = kg_n * 16;
        a0_n = __ldg(reinterpret_cast<const uint4*>(x_row + k_off_n));
        a1_n = __ldg(reinterpret_cast<const uint4*>(x_row + k_off_n + 8));
        b0_n = __ldcs(reinterpret_cast<const uint4*>(w_row + k_off_n));
        b1_n = __ldcs(reinterpret_cast<const uint4*>(w_row + k_off_n + 8));
      }
    }
    router_gen_mma_8n8k4(acc, a0.x, a0.y, b0.x, b0.y);
    router_gen_mma_8n8k4(acc, a0.z, a0.w, b0.z, b0.w);
    router_gen_mma_8n8k4(acc, a1.x, a1.y, b1.x, b1.y);
    router_gen_mma_8n8k4(acc, a1.z, a1.w, b1.z, b1.w);
    a0 = a0_n;
    a1 = a1_n;
    b0 = b0_n;
    b1 = b1_n;
  }
  router_gen_store_warp_tile(s_p0[warp], acc, lane, qp);
  __syncthreads();

  const int32_t elem = tid >> 2;
  const int32_t sub = tid & 3;
  const int32_t rl = elem >> 3;
  const int32_t cl = elem & 7;
  float tot = s_p0[sub * 2][elem] + s_p0[sub * 2 + 1][elem];
  tot += __shfl_xor_sync(0xffffffffu, tot, 1);
  tot += __shfl_xor_sync(0xffffffffu, tot, 2);
  if (sub == 0 && rl < rows) {
    router_out[static_cast<size_t>(tok_base + rl) * num_experts + e_base + cl] =
        __float2half_rn(tot);
  }
}

__global__ __launch_bounds__(256, 4) void moe_shared_up_silu_generic_kernel(
    const half* __restrict__ x, const half* __restrict__ sw,
    half* __restrict__ shared_out, int32_t num_tokens, int32_t hidden_size,
    int32_t shared_inter, bool sw_is_packed_256_2048) {
  __shared__ float s_red[8];
  const int32_t col = static_cast<int32_t>(blockIdx.x);
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (col >= shared_inter || tok >= num_tokens) return;

  const half* x_row = x + static_cast<size_t>(tok) * hidden_size;
  float g_acc = 0.0f;
  float u_acc = 0.0f;
  if (sw_is_packed_256_2048) {
    const uint4* sw_u4 = reinterpret_cast<const uint4*>(sw);
    const int32_t row_g = col;
    const int32_t row_u = col + shared_inter;
    const int32_t tile_g = row_g >> 5, c_g = row_g & 31;
    const int32_t tile_u = row_u >> 5, c_u = row_u & 31;
    for (int32_t ku4 = tid; ku4 < 256; ku4 += 256) {
      const int32_t g = ku4 >> 1;
      const int32_t hi = ku4 & 1;
      const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_row) + ku4);
      const uint4 wg =
          __ldg(sw_u4 + (static_cast<size_t>(tile_g) * 128 + g) * 64 + hi * 32 +
                c_g);
      const uint4 wu =
          __ldg(sw_u4 + (static_cast<size_t>(tile_u) * 128 + g) * 64 + hi * 32 +
                c_u);
      const half* xh = reinterpret_cast<const half*>(&xv);
      const half* gh = reinterpret_cast<const half*>(&wg);
      const half* uh = reinterpret_cast<const half*>(&wu);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float xf = __half2float(xh[j]);
        g_acc = fmaf(xf, __half2float(gh[j]), g_acc);
        u_acc = fmaf(xf, __half2float(uh[j]), u_acc);
      }
    }
  } else {
    const half* wg_row = sw + static_cast<size_t>(col) * hidden_size;
    const half* wu_row =
        sw + static_cast<size_t>(col + shared_inter) * hidden_size;
    for (int32_t d = tid; d < hidden_size; d += 256) {
      const float xf = __half2float(__ldg(x_row + d));
      g_acc = fmaf(xf, __half2float(__ldg(wg_row + d)), g_acc);
      u_acc = fmaf(xf, __half2float(__ldg(wu_row + d)), u_acc);
    }
  }
  const float g = block_reduce_sum<8>(g_acc, s_red);
  const float u = block_reduce_sum<8>(u_acc, s_red);
  if (tid == 0) {
    const float g_h = __half2float(__float2half_rn(g));
    const float u_h = __half2float(__float2half_rn(u));
    const float act = (g_h / (1.0f + __expf(-g_h))) * u_h;
    shared_out[static_cast<size_t>(tok) * shared_inter + col] =
        __float2half_rn(act);
  }
}

__global__ __launch_bounds__(256, 4) void moe_router_logits_generic_kernel(
    const half* __restrict__ x, const half* __restrict__ rw,
    half* __restrict__ router_out, int32_t num_tokens, int32_t num_experts,
    int32_t hidden_size, bool rw_is_packed_256_2048) {
  __shared__ float s_red[8];
  const int32_t e = static_cast<int32_t>(blockIdx.x);
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (e >= num_experts || tok >= num_tokens) return;

  const half* x_row = x + static_cast<size_t>(tok) * hidden_size;
  float acc = 0.0f;
  if (rw_is_packed_256_2048) {
    const uint4* rw_u4 = reinterpret_cast<const uint4*>(rw);
    const int32_t col_tile = e >> 3;
    const int32_t r = e & 7;
    for (int32_t ku4 = tid; ku4 < 256; ku4 += 256) {
      const int32_t q_split = ku4 >> 6;
      const int32_t g = (ku4 >> 1) & 31;
      const int32_t hi = ku4 & 1;
      const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_row) + ku4);
      const uint4 wv = __ldg(
          rw_u4 + (static_cast<size_t>(col_tile) * 32 + g) * 64 + hi * 32 +
          q_split * 8 + r);
      const half* xh = reinterpret_cast<const half*>(&xv);
      const half* wh = reinterpret_cast<const half*>(&wv);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        acc = fmaf(__half2float(xh[j]), __half2float(wh[j]), acc);
      }
    }
  } else {
    const half* w_row = rw + static_cast<size_t>(e) * hidden_size;
    for (int32_t d = tid; d < hidden_size; d += 256) {
      acc = fmaf(__half2float(__ldg(x_row + d)), __half2float(__ldg(w_row + d)),
                 acc);
    }
  }
  const float tot = block_reduce_sum<8>(acc, s_red);
  if (tid == 0) {
    router_out[static_cast<size_t>(tok) * num_experts + e] =
        __float2half_rn(tot);
  }
}

__global__ __launch_bounds__(256, 1) void moe_router_plan_from_logits_generic_kernel(
    const half* __restrict__ router_logits, float* __restrict__ weights,
    int32_t* __restrict__ perm, int32_t* __restrict__ gids,
    int32_t* __restrict__ goff, int32_t num_tokens, int32_t num_experts,
    int32_t top_k) {
  // Single-CTA deterministic top-k softmax + expert grouping (lmem == 0).
  __shared__ float s_red[8];
  __shared__ float s_wv[8];
  __shared__ int32_t s_wi[8];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t total_slots = num_tokens * top_k;
  const int32_t max_groups = (total_slots < num_experts) ? total_slots : num_experts;

  // Phase 1: Select top_k per token, temporarily store expert IDs in perm[slot].
  for (int32_t tok = 0; tok < num_tokens; ++tok) {
    const half* row = router_logits + static_cast<size_t>(tok) * num_experts;
    float max_v = -INFINITY;
    for (int32_t e = tid; e < num_experts; e += 256) {
      max_v = fmaxf(max_v, __half2float(__ldg(row + e)));
    }
    max_v = block_reduce_max<8>(max_v, s_red);
    float sum_exp = 0.0f;
    for (int32_t e = tid; e < num_experts; e += 256) {
      const float v = __half2float(__ldg(row + e));
      const float ex =
          isfinite(max_v)
              ? (isnan(v) ? 0.0f : __expf(v - max_v))
              : ((max_v > 0.0f && isinf(v) && v > 0.0f) ? 1.0f : 0.0f);
      sum_exp += ex;
    }
    sum_exp = block_reduce_sum<8>(sum_exp, s_red);
    const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;

    float prev_v = INFINITY;
    int32_t prev_id = -1;
    float sum_w = 0.0f;
    for (int32_t k = 0; k < top_k; ++k) {
      float bv = -INFINITY;
      int32_t bi = num_experts;
      for (int32_t e = tid; e < num_experts; e += 256) {
        const float v = __half2float(__ldg(row + e));
        const float ex =
            isfinite(max_v)
                ? (isnan(v) ? 0.0f : __expf(v - max_v))
                : ((max_v > 0.0f && isinf(v) && v > 0.0f) ? 1.0f : 0.0f);
        const float p = ex * inv_sum;
        if (p < prev_v || (p == prev_v && e > prev_id)) {
          if (p > bv || (p == bv && e < bi)) {
            bv = p;
            bi = e;
          }
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
          bv = ov;
          bi = oi;
        }
      }
      if (lane == 0) {
        s_wv[warp] = bv;
        s_wi[warp] = bi;
      }
      __syncthreads();
      if (warp == 0) {
        float v = (lane < 8) ? s_wv[lane] : -INFINITY;
        int32_t id = (lane < 8) ? s_wi[lane] : num_experts;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, v, off);
          const int32_t oi = __shfl_xor_sync(0xffffffffu, id, off);
          if (ov > v || (ov == v && oi < id)) {
            v = ov;
            id = oi;
          }
        }
        if (lane == 0) {
          s_wv[0] = v;
          s_wi[0] = id;
        }
      }
      __syncthreads();
      prev_v = s_wv[0];
      prev_id = s_wi[0];
      sum_w += prev_v;
      if (tid == 0) {
        const int32_t sl = tok * top_k + k;
        const int32_t safe_id =
            (prev_id >= 0 && prev_id < num_experts) ? prev_id : 0;
        perm[sl] = safe_id;
        weights[sl] = prev_v;
      }
      __syncthreads();
    }
    const float inv_w = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
    for (int32_t k = tid; k < top_k; k += 256) {
      weights[tok * top_k + k] *= inv_w;
    }
    __syncthreads();
  }

  // Phase 2: Group slots by expert ID on thread 0 (zero extra workspace, lmem == 0).
  // Use router_out? No, read expert IDs back by scanning experts 0..num_experts-1.
  // First snapshot slot expert IDs? Wait: perm[sl] currently holds expert_id[sl].
  // We can encode (slot, expert_id) cleanly by doing in-place radix/counting?
  // Even cleaner: we have gids[max_groups], goff[max_groups + 1], perm[total_slots].
  // Store slot expert_id in upper 16 bits of perm[sl] and slot in lower 16 bits!
  // (Supports up to 65535 experts & 65535 slots without extra memory.)
  if (tid == 0 && total_slots <= 65535 && num_experts <= 65535) {
    // Encode (expert_id << 16) | slot into perm[sl] so sorting perm sorts by expert_id!
    for (int32_t sl = 0; sl < total_slots; ++sl) {
      const uint32_t eid = static_cast<uint32_t>(perm[sl]) & 0xffffu;
      perm[sl] = static_cast<int32_t>((eid << 16) | (static_cast<uint32_t>(sl) & 0xffffu));
    }
    // Insertion sort on encoded perm (tiny S <= few hundred in decode/verify).
    for (int32_t i = 1; i < total_slots; ++i) {
      const uint32_t key = static_cast<uint32_t>(perm[i]);
      int32_t j = i - 1;
      while (j >= 0 && static_cast<uint32_t>(perm[j]) > key) {
        perm[j + 1] = perm[j];
        --j;
      }
      perm[j + 1] = static_cast<int32_t>(key);
    }
    int32_t grp = 0;
    int32_t cur_e = -1;
    for (int32_t i = 0; i < total_slots; ++i) {
      const uint32_t enc = static_cast<uint32_t>(perm[i]);
      const int32_t eid = static_cast<int32_t>(enc >> 16);
      const int32_t sl = static_cast<int32_t>(enc & 0xffffu);
      if (eid != cur_e) {
        gids[grp] = eid;
        goff[grp] = i;
        cur_e = eid;
        ++grp;
      }
      perm[i] = sl;
    }
    for (int32_t g = grp; g < max_groups; ++g) {
      gids[g] = 0;
      goff[g] = total_slots;
    }
    goff[max_groups] = total_slots;
  }
}
