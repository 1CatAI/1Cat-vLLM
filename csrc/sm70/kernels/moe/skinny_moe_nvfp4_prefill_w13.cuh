// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 Single-CTA All-N NVFP4 MoE Prefill W13+SwiGLU/GeGLU (SM70).
// Included inside the anonymous namespace of skinny_moe_nvfp4_prefill.cu.
// Computes ALL gate+up columns of an expert M-tile (BM=96) in ONE CTA:
//   - I=160 (Flash-Next, kHalfTiles=5): 640 threads (4 M-warps x 5 N-tiles =
//     20 warps = 10 B-tiles x 2 K-groups), 56,320 B dynamic SMEM -> 1 CTA/SM
//     (20 warps/SM, <= 96 regs/thread, lmem == 0B). Cuts scattered x HBM2 reads
//     3.0x (629 -> 210 MB/layer) and eliminates the odd-tail CTA completely.
//   - I=128 (Qwen4-35B, kHalfTiles=4): 512 threads (4 M-warps x 4 N-tiles =
//     16 warps = 8 B-tiles x 2 K-groups), 48,128 B dynamic SMEM -> 1 CTA/SM
//     (16 warps/SM, <= 128 regs/thread, lmem == 0B). Cuts x HBM2 reads 2.0x.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0.
#pragma once

template <int kHalfTiles>
union SharedW13AllN {
  static constexpr int kNTiles = kHalfTiles * 2;
  static constexpr int kInter = kHalfTiles * 32;
  static constexpr int kAsStride = 40;  // BK=32 + 8 (bank-conflict-free)
  struct {
    half As[2][kNvfp4PfTileM][kAsStride];  // 15,360 B (2 * 96 * 40 * 2)
    uint4 Bs_lo[2][kNTiles][2][32];        // 20,480 B (I=160) / 16,384 B (I=128)
    uint4 Bs_hi[2][kNTiles][2][32];        // 20,480 B (I=160) / 16,384 B (I=128)
  } ml;
  half s_out[32][kInter + 8];              // 10,752 B (I=160) /  8,704 B (I=128)
};

// Low-register HMMA884 k=32 step (holds 1 B-tile uint4 + 1 A uint4 at a time
// -> saves 8 regs vs holding ba+bb+a0..a2 simultaneously; guarantees lmem == 0B
// within SM70's 96-reg/thread ceiling for 640-thread CTAs).
template <int kBands, int kBsTiles, int kBM, int kAsStride>
__device__ __forceinline__ void nvfp4_pf_mma_k32_all_n(
    float (&cg)[3][8], float (&cu)[3][8], const half (&As)[kBM][kAsStride],
    const uint4 (&Bs_lo)[kBsTiles][2][32],
    const uint4 (&Bs_hi)[kBsTiles][2][32], int b0_idx, int lane, int rr0) {
  auto k8_half = [&](float (&acc)[3][8], const uint4& bv, int col) {
    {
      const uint4 a0 = *reinterpret_cast<const uint4*>(&As[rr0][col]);
      mma_m8n8k4_f32(acc[0], a0.x, a0.y, bv.x, bv.y);
      mma_m8n8k4_f32(acc[0], a0.z, a0.w, bv.z, bv.w);
    }
    if constexpr (kBands >= 2) {
      const uint4 a1 = *reinterpret_cast<const uint4*>(&As[rr0 + 32][col]);
      mma_m8n8k4_f32(acc[1], a1.x, a1.y, bv.x, bv.y);
      mma_m8n8k4_f32(acc[1], a1.z, a1.w, bv.z, bv.w);
    }
    if constexpr (kBands >= 3) {
      const uint4 a2 = *reinterpret_cast<const uint4*>(&As[rr0 + 64][col]);
      mma_m8n8k4_f32(acc[2], a2.x, a2.y, bv.x, bv.y);
      mma_m8n8k4_f32(acc[2], a2.z, a2.w, bv.z, bv.w);
    }
  };
  const int b1_idx = b0_idx + 1;
  k8_half(cg, Bs_lo[b0_idx][0][lane], 0);
  k8_half(cu, Bs_lo[b1_idx][0][lane], 0);
  k8_half(cg, Bs_hi[b0_idx][0][lane], 8);
  k8_half(cu, Bs_hi[b1_idx][0][lane], 8);
  k8_half(cg, Bs_lo[b0_idx][1][lane], 16);
  k8_half(cu, Bs_lo[b1_idx][1][lane], 16);
  k8_half(cg, Bs_hi[b0_idx][1][lane], 24);
  k8_half(cu, Bs_hi[b1_idx][1][lane], 24);
}

template <bool Vec4, bool IsGeglu, int kHalfTiles>
__global__ __launch_bounds__(kHalfTiles * 128, 1) void nvfp4_pf_w13_all_n_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, float gscale_host,
    const half* __restrict__ x, half* __restrict__ act_sorted,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ tile_exp,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ num_tiles, int K, float swiglu_limit) {
  constexpr int BK = 32;
  constexpr int kNTiles = kHalfTiles * 2;
  constexpr int kInter = kHalfTiles * 32;
  constexpr int kVecsPerRow = kInter / 8;  // 20 (I=160) / 16 (I=128)
  static_assert(kHalfTiles == 4 || kHalfTiles == 5, "kHalfTiles must be 4 or 5");
  static_assert(32 * kVecsPerRow == kHalfTiles * 128, "exact 1:1 epilogue");

  const int t_idx = static_cast<int>(blockIdx.x);
  if (t_idx >= __ldg(num_tiles)) return;
  const int e = __ldg(tile_exp + t_idx);
  const int m_start = __ldg(tile_start + t_idx);
  const int rows = __ldg(tile_count + t_idx);
  if (rows <= 0) return;

  extern __shared__ __align__(16) uint8_t smem_raw[];
  auto* smem = reinterpret_cast<SharedW13AllN<kHalfTiles>*>(smem_raw);
  __shared__ int s_meta[4];  // [e, m_start, rows, n_ksteps]
  const int tid = static_cast<int>(threadIdx.x);
  const int n_ksteps = K >> 5;
  if (tid == 0) {
    s_meta[0] = e;
    s_meta[1] = m_start;
    s_meta[2] = rows;
    s_meta[3] = n_ksteps;
  }

  // Single-pass cooperative A load: tid < 384 covers all 96 rows x 32 halfs.
  const half* a_row_ptr = nullptr;
  if (tid < 384) {
    const int a_r = tid >> 2;
    if (a_r < rows) {
      a_row_ptr = x + static_cast<size_t>(__ldg(sorted_tok + m_start + a_r)) * K +
                  (tid & 3) * 8;
    }
  }

  // Exact 1:1 cooperative B load across all kHalfTiles*4 warps:
  // kNTiles (gate+up) x 2 K-groups (k+0..15, k+16..31).
  const int G = K >> 4;
  const uint4* cb_v4 = nullptr;
  const uint32_t* sb_v4 = nullptr;
  const uint2* cb_q2 = nullptr;
  const uint8_t* sb_q2 = nullptr;
  {
    const int lane0 = tid & 31;
    const int wid0 = tid >> 5;
    const int b_tile0 = wid0 >> 1;
    const int b_tg = b_tile0 >> 1;
    const int b_is_up = b_tile0 & 1;
    if constexpr (Vec4) {
      const size_t tb = static_cast<size_t>(e) * kHalfTiles + b_tg;
      cb_v4 = reinterpret_cast<const uint4*>(qcodes) + tb * G * 32u + lane0;
      sb_v4 = reinterpret_cast<const uint32_t*>(qscales) +
              tb * n_ksteps * 32u + lane0;
    } else {
      const int b_phys_tile = b_tg + b_is_up * kHalfTiles;
      const size_t tb = static_cast<size_t>(e) * kNTiles + b_phys_tile;
      cb_q2 = reinterpret_cast<const uint2*>(qcodes) + tb * G * 32u + lane0;
      sb_q2 = qscales + tb * G * 32u + lane0;
    }
  }

  // Re-derive warp/lane bitfields from hardware threadIdx.x to keep live
  // scalar register count <= 88 (zero local/stack spill on 640-thread CTAs).
  auto load_b_raw = [&](int ks, uint2& q_out, uint8_t& sc_out) {
    const int wid_b = static_cast<int>(threadIdx.x) >> 5;
    const int b_g = wid_b & 1;
    if constexpr (Vec4) {
      const int b_is_up = (wid_b >> 1) & 1;
      const uint4 q4 = __ldg(cb_v4 + (ks * 2 + b_g) * 32);
      q_out = b_is_up ? make_uint2(q4.z, q4.w) : make_uint2(q4.x, q4.y);
      const uint32_t s4 = __ldg(sb_v4 + ks * 32);
      sc_out = static_cast<uint8_t>((s4 >> ((b_g * 2 + b_is_up) * 8)) & 0xFFu);
    } else {
      const int g_off = (ks * 2 + b_g) * 32;
      q_out = __ldg(cb_q2 + g_off);
      sc_out = __ldg(sb_q2 + g_off);
    }
  };

  auto store_b_dequant = [&](int buf, uint2 q_reg, uint8_t sc_reg) {
    const int tx = static_cast<int>(threadIdx.x);
    const int wid_b = tx >> 5;
    nvfp4_dequant16_to_smem(q_reg, sc_reg,
                            smem->ml.Bs_lo[buf][wid_b >> 1][wid_b & 1][tx & 31],
                            smem->ml.Bs_hi[buf][wid_b >> 1][wid_b & 1][tx & 31]);
  };

  {
    const int a_thr_lim = (rows > 64) ? 384 : ((rows > 32) ? 256 : 128);
    uint4 a_reg = make_uint4(0u, 0u, 0u, 0u);
    if (tid < a_thr_lim && a_row_ptr != nullptr) {
      a_reg = __ldg(reinterpret_cast<const uint4*>(a_row_ptr));
    }
    uint2 q_reg{};
    uint8_t sc_reg = 0u;
    load_b_raw(0, q_reg, sc_reg);
    if (tid < a_thr_lim) {
      *reinterpret_cast<uint4*>(&smem->ml.As[0][tid >> 2][(tid & 3) * 8]) =
          a_reg;
    }
    store_b_dequant(0, q_reg, sc_reg);
  }
  __syncthreads();

  float cg[3][8] = {};
  float cu[3][8] = {};

  // 4 M-warps x kHalfTiles N-warps (computed once, kept as 2 compact ints).
  const int wid_m = static_cast<int>(threadIdx.x) >> 5;
  const int lane_m = static_cast<int>(threadIdx.x) & 31;
  const int wm_init = wid_m / kHalfTiles;
  const int b0_idx = (wid_m - wm_init * kHalfTiles) * 2;
  const int rr0 = wm_init * 8 + (lane_m & 3) + ((lane_m & 16) ? 4 : 0);

  auto run_kloop = [&]<int kBands>() {
    constexpr int kLoadThr = kBands * 128;
    const int k_end = s_meta[3];
    int cur = 0;
    for (int ks = 0; ks < k_end; ++ks) {
      const int nxt = cur ^ 1;
      const bool has_next = (ks + 1 < k_end);
      uint4 a_reg = make_uint4(0u, 0u, 0u, 0u);
      uint2 q_reg{};
      uint8_t sc_reg = 0u;
      if (has_next) {
        if (static_cast<int>(threadIdx.x) < kLoadThr && a_row_ptr != nullptr) {
          a_reg = __ldg(
              reinterpret_cast<const uint4*>(a_row_ptr + (ks + 1) * BK));
        }
        load_b_raw(ks + 1, q_reg, sc_reg);
      }

      nvfp4_pf_mma_k32_all_n<kBands>(cg, cu, smem->ml.As[cur],
                                     smem->ml.Bs_lo[cur], smem->ml.Bs_hi[cur],
                                     b0_idx, static_cast<int>(threadIdx.x) & 31,
                                     rr0);

      if (has_next) {
        const int tx = static_cast<int>(threadIdx.x);
        if (tx < kLoadThr) {
          *reinterpret_cast<uint4*>(&smem->ml.As[nxt][tx >> 2][(tx & 3) * 8]) =
              a_reg;
        }
        store_b_dequant(nxt, q_reg, sc_reg);
        __syncthreads();
        cur = nxt;
      }
    }
  };
  if (rows > 64) {
    run_kloop.template operator()<3>();
  } else if (rows > 32) {
    run_kloop.template operator()<2>();
  } else {
    run_kloop.template operator()<1>();
  }

  // Banded 32-row epilogue: 32 * kVecsPerRow == kThreads (exact 1:1 store).
  __syncthreads();
  const int tx_ep = static_cast<int>(threadIdx.x);
  const int wid_ep = tx_ep >> 5;
  const int lane_ep = tx_ep & 31;
  const int wm_ep = wid_ep / kHalfTiles;
  const int wn_ep = wid_ep - wm_ep * kHalfTiles;
  const int e_ep = s_meta[0];
  const int m_start_ep = s_meta[1];
  const int rows_ep = s_meta[2];
  const float ep_sc = nvfp4_load_gscale(gscales, e_ep, gscale_host) * 128.0f;
  const int qp = (lane_ep >> 2) & 3;
  const int row_a = (lane_ep & 1) + ((lane_ep & 16) ? 4 : 0);
  const int col_a = (lane_ep & 2);
  const int nbase = wn_ep * 32 + qp * 8;
  const int er = tx_ep / kVecsPerRow;
  const int ec8 = (tx_ep - er * kVecsPerRow) * 8;

  auto flush_band = [&](const float (&bg)[8], const float (&bu)[8], int mb,
                        bool has_next_band) {
    const int base_row = mb * 32;
    const int r0 = wm_ep * 8 + row_a;
    const int r2 = r0 + 2;
    if (base_row + r0 < rows_ep) {
      *reinterpret_cast<half2*>(&smem->s_out[r0][nbase + col_a]) =
          nvfp4_pf_act_pair<IsGeglu>(bg[0], bg[1], bu[0], bu[1], ep_sc,
                                     swiglu_limit);
      *reinterpret_cast<half2*>(&smem->s_out[r0][nbase + col_a + 4]) =
          nvfp4_pf_act_pair<IsGeglu>(bg[4], bg[5], bu[4], bu[5], ep_sc,
                                     swiglu_limit);
    }
    if (base_row + r2 < rows_ep) {
      *reinterpret_cast<half2*>(&smem->s_out[r2][nbase + col_a]) =
          nvfp4_pf_act_pair<IsGeglu>(bg[2], bg[3], bu[2], bu[3], ep_sc,
                                     swiglu_limit);
      *reinterpret_cast<half2*>(&smem->s_out[r2][nbase + col_a + 4]) =
          nvfp4_pf_act_pair<IsGeglu>(bg[6], bg[7], bu[6], bu[7], ep_sc,
                                     swiglu_limit);
    }
    __syncthreads();
    if (base_row + er < rows_ep) {
      const uint4 v = *reinterpret_cast<const uint4*>(&smem->s_out[er][ec8]);
      nvfp4_pf_stg_cs_u4(
          act_sorted + static_cast<size_t>(m_start_ep + base_row + er) * kInter +
              ec8,
          v);
    }
    if (has_next_band) __syncthreads();
  };

  flush_band(cg[0], cu[0], 0, rows_ep > 32);
  if (rows_ep > 32) {
    flush_band(cg[1], cu[1], 1, rows_ep > 64);
  }
  if (rows_ep > 64) {
    flush_band(cg[2], cu[2], 2, false);
  }
}

template <typename Fn>
static void set_w13_all_n_smem(Fn* fn, int smem_bytes) {
  cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                       cudaSharedmemCarveoutMaxShared);
  cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                       smem_bytes);
}

static void configure_w13_all_n_smem() {
  constexpr int kSmem5 = static_cast<int>(sizeof(SharedW13AllN<5>));
  constexpr int kSmem4 = static_cast<int>(sizeof(SharedW13AllN<4>));
  static_assert(kSmem5 == 56320, "SharedW13AllN<5> expected 56,320 B");
  static_assert(kSmem4 == 48128, "SharedW13AllN<4> expected 48,128 B");
  set_w13_all_n_smem(nvfp4_pf_w13_all_n_kernel<true, false, 5>, kSmem5);
  set_w13_all_n_smem(nvfp4_pf_w13_all_n_kernel<false, false, 5>, kSmem5);
  set_w13_all_n_smem(nvfp4_pf_w13_all_n_kernel<true, true, 5>, kSmem5);
  set_w13_all_n_smem(nvfp4_pf_w13_all_n_kernel<false, true, 5>, kSmem5);
  set_w13_all_n_smem(nvfp4_pf_w13_all_n_kernel<true, false, 4>, kSmem4);
  set_w13_all_n_smem(nvfp4_pf_w13_all_n_kernel<false, false, 4>, kSmem4);
  set_w13_all_n_smem(nvfp4_pf_w13_all_n_kernel<true, true, 4>, kSmem4);
  set_w13_all_n_smem(nvfp4_pf_w13_all_n_kernel<false, true, 4>, kSmem4);
}

template <bool Vec4, bool IsGeglu>
static bool try_launch_w13_all_n(int32_t max_tiles, cudaStream_t cs,
                                 const OnecatMoeNvfp4GroupedDesc* d,
                                 half* inter_sorted, const int32_t* sorted_tok,
                                 const int32_t* tile_exp,
                                 const int32_t* tile_start,
                                 const int32_t* tile_count,
                                 const int32_t* num_tiles_p) {
  if (d->num_tokens < 512) return false;
  const dim3 g1(static_cast<unsigned>(max_tiles));
  if (d->intermediate_size == 160) {
    constexpr size_t kSmem = sizeof(SharedW13AllN<5>);
    nvfp4_pf_w13_all_n_kernel<Vec4, IsGeglu, 5><<<g1, 640, kSmem, cs>>>(
        static_cast<const uint8_t*>(d->w13_codes),
        static_cast<const uint8_t*>(d->w13_scales), d->w13_gscales,
        d->w13_global_scale_host, static_cast<const half*>(d->hidden_states),
        inter_sorted, sorted_tok, tile_exp, tile_start, tile_count, num_tiles_p,
        d->hidden_size, d->swiglu_limit);
    return true;
  }
  if (d->intermediate_size == 128) {
    constexpr size_t kSmem = sizeof(SharedW13AllN<4>);
    nvfp4_pf_w13_all_n_kernel<Vec4, IsGeglu, 4><<<g1, 512, kSmem, cs>>>(
        static_cast<const uint8_t*>(d->w13_codes),
        static_cast<const uint8_t*>(d->w13_scales), d->w13_gscales,
        d->w13_global_scale_host, static_cast<const half*>(d->hidden_states),
        inter_sorted, sorted_tok, tile_exp, tile_start, tile_count, num_tiles_p,
        d->hidden_size, d->swiglu_limit);
    return true;
  }
  return false;
}
