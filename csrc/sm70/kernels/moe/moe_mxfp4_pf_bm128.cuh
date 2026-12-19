// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 SM70 Prefill BM=128 BN=128 BK=64 MXFP4/NVFP4 LatentMoE
// Volta HMMA884 QPN Kernel (2 M-warps x 4 N-warps = 256 threads, 2 CTAs/SM,
// 36 KiB SMEM, regs <= 128, lmem == 0B).
//   - At prefill_chunk=4096 on 512E top-10 (avg 80 tokens/expert), 99.9998% of
//     active experts have cnt <= 128 -> streams each expert's 835.6 KB MXFP4
//     weights ONCE instead of TWICE (vs BM=64 splitting 80 into 64 + 16).
//   - Exact 0-ULP parity with `moe_latent_pf_bm64_kernel` (identical K-order,
//     FP32 accumulation, and fused Clamped-ReLU^2 W1 epilogue).
#pragma once

#include "moe_mxfp4_decode_bm16.cuh"

namespace onecat::sm70::moe_detail {

template <bool IsW1, bool IsNvfp4>
__global__ __launch_bounds__(256, 2) void moe_latent_pf_bm128_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ src_act,
    half* __restrict__ dst_out, const int32_t* __restrict__ perm,
    const int32_t* __restrict__ gids, const int32_t* __restrict__ goff,
    const int32_t* __restrict__ tile_grp, const int32_t* __restrict__ tile_base,
    const int32_t* __restrict__ tile_cnt, int N, int K, int topk,
    float clamp_limit) {
  constexpr int BM = 128;
  constexpr int WN = 4;
  constexpr int THREADS = 256;
  constexpr int AS_STRIDE = 72;

  const int t_idx = static_cast<int>(blockIdx.y);
  if (t_idx >= *tile_cnt) return;
  const int grp = tile_grp[t_idx];
  const int base = tile_base[t_idx];
  const int beg = goff[grp];
  const int rows = min(BM, goff[grp + 1] - beg - base);
  if (rows <= 0) return;
  const int e = gids[grp];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int wm = wid >> 2;   // 0 or 1 (64 rows per M-warp)
  const int wn = wid & 3;    // 0..3   (32 cols per N-warp)
  const int n_tiles = N >> 5;
  const int bx_n = static_cast<int>(blockIdx.x);
  const int tn = bx_n * WN + wn;
  const bool valid = (tn < n_tiles);
  const int safe_tn = valid ? tn : 0;

  __shared__ __align__(16) half As[2][BM][AS_STRIDE];
  __shared__ const half* xrows[BM];
  __shared__ int32_t s_meta[3];
  static_assert(64 * 132 * sizeof(float) <= sizeof(As),
                "FP32 64-row epilogue scratch must fit in As");
  static_assert(128 * 136 * sizeof(half) <= sizeof(As),
                "FP16 128-row epilogue scratch must fit in As");

  if (tid == 0) {
    s_meta[0] = beg + base;
    s_meta[1] = rows;
    s_meta[2] = e;
  }
  if (tid < BM) {
    if (tid < rows) {
      const int pos = beg + base + tid;
      xrows[tid] =
          IsW1 ? (src_act +
                  static_cast<size_t>(bm16_fast_div_topk(perm[pos], topk)) * K)
               : (src_act + static_cast<size_t>(pos) * K);
    } else {
      xrows[tid] = nullptr;
    }
  }
  __syncthreads();

  {
    const int ac = (tid & 7) << 3;
    const int ar0 = tid >> 3;  // 0..31
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      const int ar = ar0 + v * 32;
      const half* p = xrows[ar];
      *reinterpret_cast<uint4*>(&As[0][ar][ac]) =
          (p != nullptr) ? __ldg(reinterpret_cast<const uint4*>(p + ac))
                         : make_uint4(0u, 0u, 0u, 0u);
    }
  }

  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int wm_row_base = wm * 64;
  const int my_rows = max(0, min(64, rows - wm_row_base));
  const bool warp_active = valid && (my_rows > 0);
  const size_t w_row =
      static_cast<size_t>(e) * static_cast<size_t>(n_tiles) + safe_tn;
  const uint2* cb = reinterpret_cast<const uint2*>(qcodes) +
                    w_row * static_cast<size_t>(K >> 4) * 32u + lane;
  const uint8_t* sb =
      qscales +
      w_row * static_cast<size_t>(IsNvfp4 ? (K >> 4) : (K >> 5)) * 32u + lane;
  __syncthreads();

  float c0[8][8];
#pragma unroll
  for (int m = 0; m < 8; ++m) {
#pragma unroll
    for (int i = 0; i < 8; ++i) c0[m][i] = 0.0f;
  }

  const int n_ksteps = K >> 6;
  const int ac_ld = (tid & 7) << 3;
  const int ar0_ld = tid >> 3;

  auto run_sub = [&](const half* as_p, uint32_t qword, half2 sca, auto mb_tag) {
    constexpr int AMB = decltype(mb_tag)::value;
    half2 b0, b1, b2, b3;
    qpn_dequant8_tm(qword, sca, b0, b1, b2, b3);
    const uint32_t u0 = *reinterpret_cast<const uint32_t*>(&b0);
    const uint32_t u1 = *reinterpret_cast<const uint32_t*>(&b1);
    const uint32_t u2 = *reinterpret_cast<const uint32_t*>(&b2);
    const uint32_t u3 = *reinterpret_cast<const uint32_t*>(&b3);
#pragma unroll
    for (int mb = 0; mb < AMB; ++mb) {
      const uint4 av =
          *reinterpret_cast<const uint4*>(as_p + mb * 8 * AS_STRIDE);
      ONECAT_QPN_MMA_8N8K4(c0[mb], av.x, av.y, u0, u1);
      ONECAT_QPN_MMA_8N8K4(c0[mb], av.z, av.w, u2, u3);
    }
  };

  auto load_as_half0 = [&](int nxt_b, int nk) {
    const half* p0 = xrows[ar0_ld];
    *reinterpret_cast<uint4*>(&As[nxt_b][ar0_ld][ac_ld]) =
        (p0 != nullptr) ? __ldg(reinterpret_cast<const uint4*>(p0 + nk + ac_ld))
                        : make_uint4(0u, 0u, 0u, 0u);
    if (rows > 32) {
      const half* p1 = xrows[ar0_ld + 32];
      *reinterpret_cast<uint4*>(&As[nxt_b][ar0_ld + 32][ac_ld]) =
          (p1 != nullptr)
              ? __ldg(reinterpret_cast<const uint4*>(p1 + nk + ac_ld))
              : make_uint4(0u, 0u, 0u, 0u);
    }
  };

  auto load_as_half1 = [&](int nxt_b, int nk) {
    if (rows > 64) {
      const half* p2 = xrows[ar0_ld + 64];
      *reinterpret_cast<uint4*>(&As[nxt_b][ar0_ld + 64][ac_ld]) =
          (p2 != nullptr)
              ? __ldg(reinterpret_cast<const uint4*>(p2 + nk + ac_ld))
              : make_uint4(0u, 0u, 0u, 0u);
    }
    if (rows > 96) {
      const half* p3 = xrows[ar0_ld + 96];
      *reinterpret_cast<uint4*>(&As[nxt_b][ar0_ld + 96][ac_ld]) =
          (p3 != nullptr)
              ? __ldg(reinterpret_cast<const uint4*>(p3 + nk + ac_ld))
              : make_uint4(0u, 0u, 0u, 0u);
    }
  };

  auto run_kloop = [&](auto mb_tag) {
    int cur = 0;
    uint2 qa0 = warp_active ? __ldcs(cb) : make_uint2(0u, 0u);
    uint8_t sa0 = warp_active ? __ldg(sb) : 0u;
    for (int ks = 0; ks < n_ksteps; ++ks) {
      const bool has_nxt = (ks + 1 < n_ksteps);
      const int nxt_b = cur ^ 1;
      if (has_nxt) {
        load_as_half0(nxt_b, (ks + 1) << 6);
      }

      if (warp_active) {
        const half2 sca0 = IsNvfp4 ? fp8_e4m3_to_half2_pow7_dup(sa0)
                                   : qpn_e8m0_to_half2(sa0);
        const uint2 qa1 = __ldcs(cb + 32);
        const uint8_t sa1 = IsNvfp4 ? __ldg(sb + 32) : 0u;
        const half* as0 = &As[cur][wm_row_base + r][0];
        run_sub(as0, qa0.x, sca0, mb_tag);
        run_sub(as0 + 8, qa0.y, sca0, mb_tag);
        qa0 = __ldcs(cb + 64);
        sa0 = __ldg(sb + (IsNvfp4 ? 64 : 32));
        const half2 sca1 =
            IsNvfp4 ? fp8_e4m3_to_half2_pow7_dup(sa1) : sca0;
        run_sub(as0 + 16, qa1.x, sca1, mb_tag);
        run_sub(as0 + 24, qa1.y, sca1, mb_tag);
      }

      if (has_nxt) {
        load_as_half1(nxt_b, (ks + 1) << 6);
      }

      if (warp_active) {
        const half2 sca0 = IsNvfp4 ? fp8_e4m3_to_half2_pow7_dup(sa0)
                                   : qpn_e8m0_to_half2(sa0);
        const uint2 qa1 = __ldcs(cb + 96);
        const uint8_t sa1 = IsNvfp4 ? __ldg(sb + 96) : 0u;
        const half* as1 = &As[cur][wm_row_base + r][32];
        run_sub(as1, qa0.x, sca0, mb_tag);
        run_sub(as1 + 8, qa0.y, sca0, mb_tag);
        if (has_nxt) {
          qa0 = __ldcs(cb + 128);
          sa0 = __ldg(sb + (IsNvfp4 ? 128 : 64));
        }
        const half2 sca1 =
            IsNvfp4 ? fp8_e4m3_to_half2_pow7_dup(sa1) : sca0;
        run_sub(as1 + 16, qa1.x, sca1, mb_tag);
        run_sub(as1 + 24, qa1.y, sca1, mb_tag);
      }
      cb += 128;
      sb += (IsNvfp4 ? 128 : 64);
      if (has_nxt) {
        __syncthreads();
        cur = nxt_b;
      }
    }
  };

  // Both M-warps must agree on barrier participation (guaranteed since every
  // run_kloop executes exact same `n_ksteps` iterations with `__syncthreads()`).
  if (my_rows > 48) {
    run_kloop(std::integral_constant<int, 8>{});
  } else if (my_rows > 32) {
    run_kloop(std::integral_constant<int, 6>{});
  } else if (my_rows > 16) {
    run_kloop(std::integral_constant<int, 4>{});
  } else if (my_rows > 8) {
    run_kloop(std::integral_constant<int, 2>{});
  } else {
    run_kloop(std::integral_constant<int, 1>{});
  }

  const int beg_base_ep = s_meta[0];
  const int rows_ep = s_meta[1];
  const int e_ep = s_meta[2];
  const int qp_ep = (lane >> 2) & 3;
  const float ep_sc = bm16_ep_scale<IsNvfp4>(gscales, e_ep);
  const int row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int col_a = (lane & 2);
  const int bn_base = bx_n * 128;
  const int c_loc = wn * 32 + qp_ep * 8;

  if constexpr (IsW1) {
    constexpr int CS_F32_STRIDE = 132;
    float* cs_f32 = reinterpret_cast<float*>(&As[0][0][0]);
    const int ac = lane * 4;

    auto flush_w1_pass = [&](auto mb_base_tag, int half_off) {
      constexpr int MB_BASE = decltype(mb_base_tag)::value;
      const int my_pass_rows =
          max(0, min(32, rows_ep - (wm_row_base + half_off)));
      __syncthreads();
      if (valid && my_pass_rows > 0) {
#pragma unroll
        for (int mbl = 0; mbl < 4; ++mbl) {
          const int mb = MB_BASE + mbl;
          const int r0 = mbl * 8 + row_a;
          const int r2 = r0 + 2;
          if (r0 < my_pass_rows) {
            float* dst = cs_f32 + (wm * 32 + r0) * CS_F32_STRIDE + c_loc;
            *reinterpret_cast<float2*>(dst + col_a) =
                make_float2(c0[mb][0] * ep_sc, c0[mb][1] * ep_sc);
            *reinterpret_cast<float2*>(dst + col_a + 4) =
                make_float2(c0[mb][4] * ep_sc, c0[mb][5] * ep_sc);
          }
          if (r2 < my_pass_rows) {
            float* dst = cs_f32 + (wm * 32 + r2) * CS_F32_STRIDE + c_loc;
            *reinterpret_cast<float2*>(dst + col_a) =
                make_float2(c0[mb][2] * ep_sc, c0[mb][3] * ep_sc);
            *reinterpret_cast<float2*>(dst + col_a + 4) =
                make_float2(c0[mb][6] * ep_sc, c0[mb][7] * ep_sc);
          }
        }
      }
      __syncthreads();
      if (bn_base + ac < N && my_pass_rows > 0) {
        for (int ar = wn; ar < my_pass_rows; ar += WN) {
          const float4 v = *reinterpret_cast<const float4*>(
              cs_f32 + (wm * 32 + ar) * CS_F32_STRIDE + ac);
          const half2 h01 =
              __floats2half2_rn(bm16_apply_clamped_relu2(v.x, clamp_limit),
                                bm16_apply_clamped_relu2(v.y, clamp_limit));
          const half2 h23 =
              __floats2half2_rn(bm16_apply_clamped_relu2(v.z, clamp_limit),
                                bm16_apply_clamped_relu2(v.w, clamp_limit));
          const uint2 packed =
              make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                         *reinterpret_cast<const uint32_t*>(&h23));
          *reinterpret_cast<uint2*>(
              dst_out +
              static_cast<size_t>(beg_base_ep + wm_row_base + half_off + ar) *
                  N +
              bn_base + ac) = packed;
        }
      }
    };

    flush_w1_pass(std::integral_constant<int, 0>{}, 0);
    if (rows_ep > 32) {
      flush_w1_pass(std::integral_constant<int, 4>{}, 32);
    }
  } else {
    constexpr int CS_STRIDE = 136;
    __syncthreads();
    half* cs = &As[0][0][0];
    if (warp_active) {
#pragma unroll
      for (int mb = 0; mb < 8; ++mb) {
        const int r0 = mb * 8 + row_a;
        const int r2 = r0 + 2;
        if (r0 < my_rows) {
          half* dst = cs + (wm_row_base + r0) * CS_STRIDE + c_loc;
          *reinterpret_cast<half2*>(dst + col_a) =
              __floats2half2_rn(c0[mb][0] * ep_sc, c0[mb][1] * ep_sc);
          *reinterpret_cast<half2*>(dst + col_a + 4) =
              __floats2half2_rn(c0[mb][4] * ep_sc, c0[mb][5] * ep_sc);
        }
        if (r2 < my_rows) {
          half* dst = cs + (wm_row_base + r2) * CS_STRIDE + c_loc;
          *reinterpret_cast<half2*>(dst + col_a) =
              __floats2half2_rn(c0[mb][2] * ep_sc, c0[mb][3] * ep_sc);
          *reinterpret_cast<half2*>(dst + col_a + 4) =
              __floats2half2_rn(c0[mb][6] * ep_sc, c0[mb][7] * ep_sc);
        }
      }
    }
    __syncthreads();
    const int n_vecs = rows_ep * 16;
    for (int idx = tid; idx < n_vecs; idx += THREADS) {
      const int ar = idx >> 4;
      const int ac = (idx & 15) * 8;
      if (bn_base + ac < N) {
        *reinterpret_cast<uint4*>(
            dst_out + static_cast<size_t>(beg_base_ep + ar) * N + bn_base +
            ac) = *reinterpret_cast<const uint4*>(cs + ar * CS_STRIDE + ac);
      }
    }
  }
}

}  // namespace onecat::sm70::moe_detail
