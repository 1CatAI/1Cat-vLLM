// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.0 — Single-Pass M=1..512 L1/L2-Cached Router + SharedUp GEMM
// & Multi-CTA Parallel Top-K + Fast CSR Route Planner (Qwen4 E=256/K=8 AND
// Flash-Next E=512/K=10).
// Included inside moe_router.cu anonymous namespace.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.
#pragma once

// Zero-atomic L1/L2-cached HMMA884 Router + SharedUp GEMM for flagship packed
// weights (H=2048, E=256, shared_inter=128) across M = 17..512.
// Each CTA loops persistently over assigned 16-row chunks with __ldg so the
// tiny 2 MB (rw + sw) weight footprint stays hot in V100 L1/L2 cache!
template <int Groups>
__global__ __launch_bounds__(256, 2)
void skinny_moe_router_shared_up_gemm_m512_kernel(
    const half* __restrict__ x, const half* __restrict__ rw,
    const half* __restrict__ sw, half* __restrict__ router_out,
    half* __restrict__ shared_out, int m) {
  constexpr int K = 2048;
  constexpr int ROUTER_N = 256;
  constexpr int kInter = 128;
  constexpr int HALF_TILES = kInter / 32;
  constexpr int kGroups = K / 16;
  constexpr int kSplitGroups = kGroups / 8;
  constexpr int kQuadGroups = kSplitGroups / 4;
  constexpr int kRQuadGroups = kGroups / 4;
  constexpr int kRWarpGroups = kRQuadGroups / 8;
  constexpr int kQuadK = K / 4;
  constexpr int kRowTile = Groups * 8;

  __shared__ struct {
    float g[8][8][8];
    float u[8][8][8];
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
        const uint4 lo = __ldg(reinterpret_cast<const uint4*>(rweights));
        const uint4 hi = __ldg(reinterpret_cast<const uint4*>(rweights + 256));
#pragma unroll
        for (int p = 0; p < Groups; ++p) {
          const int row = row_base + p * 8 + r;
          uint4 a = make_uint4(0u, 0u, 0u, 0u), b = a;
          if (row < m) {
            const half* input =
                x + static_cast<size_t>(row) * K + q_split * kQuadK + g * 16;
            a = __ldg(reinterpret_cast<const uint4*>(input));
            b = __ldg(reinterpret_cast<const uint4*>(input + 8));
          }
          ROUTER_MMA_8N8K4(acc[p], a.x, a.y, lo.x, lo.y);
          ROUTER_MMA_8N8K4(acc[p], a.z, a.w, lo.z, lo.w);
          ROUTER_MMA_8N8K4(acc[p], b.x, b.y, hi.x, hi.y);
          ROUTER_MMA_8N8K4(acc[p], b.z, b.w, hi.z, hi.w);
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
          if (q_split == 0) sm.g[warp][rr][cc] = value;
        }
        __syncthreads();
        if (tid < 64) {
          const int rr = tid >> 3, cc = tid & 7;
          if (rr < gm) {
            float sum = sm.g[0][rr][cc];
#pragma unroll
            for (int k = 1; k < 8; ++k) sum = __fadd_rn(sum, sm.g[k][rr][cc]);
            router_out[static_cast<size_t>(row_base + p * 8 + rr) * ROUTER_N +
                       col_tile * 8 + cc] = __float2half_rn(sum);
          }
        }
        __syncthreads();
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
        const int off_g = (tile * kGroups + g) * 512 + col * 8;
        const int off_u = ((tile + HALF_TILES) * kGroups + g) * 512 + col * 8;
        const uint4 lo_g = __ldg(reinterpret_cast<const uint4*>(sw + off_g));
        const uint4 hi_g =
            __ldg(reinterpret_cast<const uint4*>(sw + off_g + 256));
        const uint4 lo_u = __ldg(reinterpret_cast<const uint4*>(sw + off_u));
        const uint4 hi_u =
            __ldg(reinterpret_cast<const uint4*>(sw + off_u + 256));
#pragma unroll
        for (int p = 0; p < Groups; ++p) {
          const int row = row_base + p * 8 + r;
          uint4 a = make_uint4(0u, 0u, 0u, 0u), b = a;
          if (row < m) {
            const half* input = x + static_cast<size_t>(row) * K + g * 16;
            a = __ldg(reinterpret_cast<const uint4*>(input));
            b = __ldg(reinterpret_cast<const uint4*>(input + 8));
          }
          ROUTER_MMA_8N8K4(acc_g[p], a.x, a.y, lo_g.x, lo_g.y);
          ROUTER_MMA_8N8K4(acc_g[p], a.z, a.w, lo_g.z, lo_g.w);
          ROUTER_MMA_8N8K4(acc_g[p], b.x, b.y, hi_g.x, hi_g.y);
          ROUTER_MMA_8N8K4(acc_g[p], b.z, b.w, hi_g.z, hi_g.w);
          ROUTER_MMA_8N8K4(acc_u[p], a.x, a.y, lo_u.x, lo_u.y);
          ROUTER_MMA_8N8K4(acc_u[p], a.z, a.w, lo_u.z, lo_u.w);
          ROUTER_MMA_8N8K4(acc_u[p], b.x, b.y, hi_u.x, hi_u.y);
          ROUTER_MMA_8N8K4(acc_u[p], b.z, b.w, hi_u.z, hi_u.w);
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
            sm.g[warp][rr][cc] = vg;
            sm.u[warp][rr][cc] = vu;
          }
        }
        __syncthreads();
        if (tid < 64) {
          const int rr_t = tid >> 3, cc_t = tid & 7;
          if (rr_t < gm) {
            float gate = sm.g[0][rr_t][cc_t];
            float up = sm.u[0][rr_t][cc_t];
#pragma unroll
            for (int s = 1; s < 8; ++s) {
              gate = __fadd_rn(gate, sm.g[s][rr_t][cc_t]);
              up = __fadd_rn(up, sm.u[s][rr_t][cc_t]);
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
        __syncthreads();
      }
    }
  }
}

// Stage 1: Multi-CTA parallel Top-K Softmax (1 warp per token across all SMs).
// Writes normalized routing weights to `weights[row*K + k]` and raw expert IDs
// temporarily into `perm[row*K + k]` (zero extra workspace, lmem == 0B!).
template <int E_STATIC, int K_STATIC>
__global__ __launch_bounds__(256, 4)
void skinny_moe_router_topk_multi_cta_kernel(
    const half* __restrict__ router_out, float* __restrict__ weights,
    int32_t* __restrict__ perm_ids, int m, int num_experts, int top_k) {
  const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp_in_blk;
  if (row >= m) return;

  if constexpr (E_STATIC == 256 && K_STATIC == 8) {
    const int base_id = lane * 8;
    const uint4 raw8 = __ldg(reinterpret_cast<const uint4*>(
        router_out + static_cast<size_t>(row) * 256 + base_id));
    const half* h8 = reinterpret_cast<const half*>(&raw8);
    unsigned ka0 = rsp_key(h8[0], base_id + 0);
    unsigned ka1 = rsp_key(h8[1], base_id + 1);
    unsigned ka2 = rsp_key(h8[2], base_id + 2);
    unsigned ka3 = rsp_key(h8[3], base_id + 3);
    unsigned kb0 = rsp_key(h8[4], base_id + 4);
    unsigned kb1 = rsp_key(h8[5], base_id + 5);
    unsigned kb2 = rsp_key(h8[6], base_id + 6);
    unsigned kb3 = rsp_key(h8[7], base_id + 7);
    bool invalid = false, finite_max = false;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const unsigned bb = __half_as_ushort(h8[i]);
      invalid |= ((bb & 0x7fffu) > 0x7c00u) || (bb == 0x7c00u);
      finite_max |= (bb != 0xfc00u);
    }
    const bool row_invalid = __any_sync(0xffffffffu, invalid) ||
                             !__any_sync(0xffffffffu, finite_max);
    if (__builtin_expect(row_invalid, 0)) {
      if (lane < 8) {
        weights[row * 8 + lane] = 0.0f;
        perm_ids[row * 8 + lane] = lane;
      }
      return;
    }
    rsp_cswap_desc(ka0, ka1);
    rsp_cswap_desc(ka2, ka3);
    rsp_cswap_desc(ka0, ka2);
    rsp_cswap_desc(ka1, ka3);
    rsp_cswap_desc(ka1, ka2);
    rsp_cswap_desc(kb0, kb1);
    rsp_cswap_desc(kb2, kb3);
    rsp_cswap_desc(kb0, kb2);
    rsp_cswap_desc(kb1, kb3);
    rsp_cswap_desc(kb1, kb2);

    unsigned own_winner = 0u;
    float largest = 0.0f;
#pragma unroll
    for (int rank = 0; rank < 8; ++rank) {
      const unsigned head = (ka0 >= kb0) ? ka0 : kb0;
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
      }
    }
    float exponential = 0.0f;
    if (lane < 8) {
      const float scaled =
          (rsp_unpack(own_winner) - largest) * 1.4426950408889634f;
      asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(exponential) : "f"(scaled));
    }
    float den = exponential;
    den += __shfl_xor_sync(0xffffffffu, den, 1);
    den += __shfl_xor_sync(0xffffffffu, den, 2);
    den += __shfl_xor_sync(0xffffffffu, den, 4);
    if (lane < 8) {
      float norm_w;
      asm("div.full.f32 %0, %1, %2;"
          : "=f"(norm_w)
          : "f"(exponential), "f"(den));
      weights[row * 8 + lane] = norm_w;
      perm_ids[row * 8 + lane] = 511 - static_cast<int>(own_winner & 511u);
    }
    return;
  } else if constexpr (E_STATIC == 512 && K_STATIC == 10) {
    // Fast single-pass register-sorted E=512, K=10 TopK (2 coalesced uint4
    // loads/lane = 16 halves -> 4 sorted quadruples in 16 scalar regs, ZERO
    // spills, ZERO SMEM, bit-exact tie-breaking & NaN/+Inf/-Inf handling!).
    const int base0 = lane * 8;
    const int base1 = 256 + lane * 8;
    const half* rptr = router_out + static_cast<size_t>(row) * 512;
    const uint4 raw0 = __ldg(reinterpret_cast<const uint4*>(rptr + base0));
    const uint4 raw1 = __ldg(reinterpret_cast<const uint4*>(rptr + base1));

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
        weights[static_cast<size_t>(row) * 10 + lane] = 0.0f;
        perm_ids[static_cast<size_t>(row) * 10 + lane] = lane;
      }
      return;
    }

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
      weights[static_cast<size_t>(row) * 10 + lane] = norm_w;
      perm_ids[static_cast<size_t>(row) * 10 + lane] =
          511 - static_cast<int>(own_winner & 511u);
    }
    return;
  } else {
    // Generalized parallel Top-K for arbitrary E <= 512, K <= 10.
    // Zero register arrays -> lmem == 0B.
    const int E = (E_STATIC > 0) ? E_STATIC : num_experts;
    const int K = (K_STATIC > 0) ? K_STATIC : top_k;
    const half* rptr = router_out + static_cast<size_t>(row) * E;
    bool invalid = false, finite_max = false;
    for (int idx = lane; idx < E; idx += 32) {
      const unsigned bb = __half_as_ushort(__ldg(rptr + idx));
      invalid |= ((bb & 0x7fffu) > 0x7c00u) || (bb == 0x7c00u);
      finite_max |= (bb != 0xfc00u);
    }
    const bool row_invalid = __any_sync(0xffffffffu, invalid) ||
                             !__any_sync(0xffffffffu, finite_max);
    if (__builtin_expect(row_invalid, 0)) {
      if (lane < K) {
        weights[row * K + lane] = 0.0f;
        perm_ids[row * K + lane] = lane;
      }
      return;
    }
    uint32_t used_mask = 0u;
    unsigned own_winner = 0u;
    float largest = 0.0f;
    for (int rank = 0; rank < K; ++rank) {
      unsigned best = 0u;
      int best_step = -1;
      for (int step = 0; step * 32 + lane < E; ++step) {
        if ((used_mask & (1u << step)) != 0u) continue;
        const int idx = step * 32 + lane;
        const unsigned k = rsp_key(__ldg(rptr + idx), idx);
        if (best_step < 0 || k > best) {
          best = k;
          best_step = step;
        }
      }
      const unsigned winner = rsp_warp_max(best);
      if (rank == 0) largest = rsp_unpack(winner);
      if (lane == rank) own_winner = winner;
      if (best_step >= 0 && best == winner) {
        used_mask |= (1u << best_step);
      }
    }
    float exponential = 0.0f;
    if (lane < K) {
      const float scaled =
          (rsp_unpack(own_winner) - largest) * 1.4426950408889634f;
      asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(exponential) : "f"(scaled));
    }
    const float den = rsp_warp_sum(exponential);
    if (lane < K) {
      float norm_w;
      asm("div.full.f32 %0, %1, %2;"
          : "=f"(norm_w)
          : "f"(exponential), "f"(den));
      weights[row * K + lane] = norm_w;
      perm_ids[row * K + lane] = 511 - static_cast<int>(own_winner & 511u);
    }
  }
}

// Stage 2: Single-CTA 512-thread CSR Route Planner from precomputed expert IDs
// stored in `perm[0..S)`. Reads `perm[0..S)` into SMEM `s_ids[5120]`, builds
// histogram + prefix sum, emits `gids`/`goff`, and scatters CSR `perm[pos]=s`.
// ~2.5-7 us for S=128..5120, zero extra workspace, lmem == 0B!
template <int E_STATIC>
__global__ __launch_bounds__(512, 1)
void skinny_moe_router_csr_from_ids_kernel(int32_t* __restrict__ perm,
                                           int32_t* __restrict__ gids,
                                           int32_t* __restrict__ goff,
                                           int num_slots, int num_experts) {
  __shared__ uint16_t s_ids[5120];
  __shared__ int s_counts[512];
  __shared__ int s_offsets[512];
  __shared__ int s_warp_cnt[16];
  __shared__ int s_warp_grp[16];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int E = (E_STATIC > 0) ? E_STATIC : num_experts;

  s_counts[tid] = 0;
  __syncthreads();

  for (int s = tid; s < num_slots; s += 512) {
    const int e = perm[s];
    const int ec = (e >= 0 && e < E) ? e : 0;
    s_ids[s] = static_cast<uint16_t>(ec);
    atomicAdd(&s_counts[ec], 1);
  }
  __syncthreads();

  const int cnt = (tid < E) ? s_counts[tid] : 0;
  const int act = (cnt > 0) ? 1 : 0;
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
    s_warp_cnt[warp] = w_cnt;
    s_warp_grp[warp] = w_grp;
  }
  const int max_groups = (E < num_slots) ? E : num_slots;
  for (int s = tid; s < max_groups; s += 512) {
    gids[s] = 0;
    goff[s] = num_slots;
  }
  if (tid == 0) goff[max_groups] = num_slots;
  __syncthreads();

  if (warp == 0) {
    int bc = (lane < 16) ? s_warp_cnt[lane] : 0;
    int bg = (lane < 16) ? s_warp_grp[lane] : 0;
#pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
      const int nc = __shfl_up_sync(0xffffffffu, bc, off);
      const int ng = __shfl_up_sync(0xffffffffu, bg, off);
      if (lane >= off) {
        bc += nc;
        bg += ng;
      }
    }
    if (lane < 16) {
      s_warp_cnt[lane] = bc;
      s_warp_grp[lane] = bg;
    }
  }
  __syncthreads();

  const int base_cnt = (warp > 0 ? s_warp_cnt[warp - 1] : 0) + w_cnt - cnt;
  const int base_grp = (warp > 0 ? s_warp_grp[warp - 1] : 0) + w_grp - act;
  if (tid < E) {
    s_offsets[tid] = base_cnt;
    if (cnt > 0 && base_grp < max_groups) {
      gids[base_grp] = tid;
      goff[base_grp] = base_cnt;
    }
  }
  __syncthreads();

  for (int s = tid; s < num_slots; s += 512) {
    const int e = static_cast<int>(s_ids[s]);
    const int pos = atomicAdd(&s_offsets[e], 1);
    perm[pos] = s;
  }
}
