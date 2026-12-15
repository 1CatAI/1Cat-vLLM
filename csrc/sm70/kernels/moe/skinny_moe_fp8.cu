// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Skinny FP8 Zero-Atomic Prefill Kernels (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "skinny_moe_common.cuh"

#include <mutex>

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::skinny_moe_detail::align256;
using onecat::sm70::skinny_moe_detail::apply_swiglu_limit;
using onecat::sm70::skinny_moe_detail::decode_scale;
using onecat::sm70::skinny_moe_detail::dequant8_tm;
using onecat::sm70::skinny_moe_detail::fp8x8_to_half2x4;
using onecat::sm70::skinny_moe_detail::fp8x8_to_half2x4_scaled;
using onecat::sm70::skinny_moe_detail::SCALE_FP8_BLOCK_128;
using onecat::sm70::skinny_moe_detail::SCALE_MXFP4_E8M0_32;
using onecat::sm70::skinny_moe_detail::SCALE_NVFP4_FP8_16;

// ============================================================================
// 4. High-Throughput QPN8 Prefill (BM=64, BK=64 W13 + Zero-Atomic Strip W2)
// ============================================================================

constexpr int kQpnPfTileM = 64;

__global__ __launch_bounds__(256) void skinny_moe_pf_hist_kernel(
    const int32_t* __restrict__ topk_ids, int32_t* __restrict__ counts, int S,
    int E) {
  extern __shared__ int s_hist[];
  const bool use_smem = (E <= 1024);
  if (use_smem) {
    for (int i = threadIdx.x; i < E; i += blockDim.x) s_hist[i] = 0;
    __syncthreads();
  }
  const int stride = gridDim.x * blockDim.x;
  for (int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x; i < S;
       i += stride) {
    const int e = topk_ids[i];
    if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) {
      if (use_smem) {
        atomicAdd(&s_hist[e], 1);
      } else {
        atomicAdd(&counts[e], 1);
      }
    }
  }
  if (use_smem) {
    __syncthreads();
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
      const int v = s_hist[i];
      if (v > 0) atomicAdd(&counts[i], v);
    }
  }
}

__global__ __launch_bounds__(256) void skinny_moe_pf_scan_schedule_kernel(
    const int32_t* __restrict__ counts, int32_t* __restrict__ offsets,
    int32_t* __restrict__ cursors, int32_t* __restrict__ tile_exp,
    int32_t* __restrict__ tile_start, int32_t* __restrict__ tile_count,
    int32_t* __restrict__ num_tiles, int E) {
  __shared__ int s_wc[8];
  __shared__ int s_wt[8];
  const int tx = threadIdx.x;
  const int lane = tx & 31;
  const int warp = tx >> 5;

  int run_off = 0;
  int run_tile = 0;
  for (int base = 0; base < E; base += 256) {
    const int e = base + tx;
    const int c = (e < E) ? counts[e] : 0;
    const int nt = (c + kQpnPfTileM - 1) >> 6;

    int vc = c;
    int vt = nt;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int pc = __shfl_up_sync(0xffffffffu, vc, d);
      const int pt = __shfl_up_sync(0xffffffffu, vt, d);
      if (lane >= d) {
        vc += pc;
        vt += pt;
      }
    }
    if (lane == 31) {
      s_wc[warp] = vc;
      s_wt[warp] = vt;
    }
    __syncthreads();

    if (warp == 0) {
      int wc = (lane < 8) ? s_wc[lane] : 0;
      int wt = (lane < 8) ? s_wt[lane] : 0;
#pragma unroll
      for (int d = 1; d < 8; d <<= 1) {
        const int pwc = __shfl_up_sync(0xffffffffu, wc, d);
        const int pwt = __shfl_up_sync(0xffffffffu, wt, d);
        if (lane >= d) {
          wc += pwc;
          wt += pwt;
        }
      }
      if (lane < 8) {
        s_wc[lane] = wc;
        s_wt[lane] = wt;
      }
    }
    __syncthreads();

    const int warp_off_c = (warp > 0) ? s_wc[warp - 1] : 0;
    const int warp_off_t = (warp > 0) ? s_wt[warp - 1] : 0;
    const int off_e = run_off + warp_off_c + (vc - c);
    const int toff_e = run_tile + warp_off_t + (vt - nt);

    if (e < E) {
      offsets[e] = off_e;
      cursors[e] = off_e;
      for (int i = 0; i < nt; ++i) {
        tile_exp[toff_e + i] = e;
        tile_start[toff_e + i] = off_e + i * kQpnPfTileM;
        const int rem = c - i * kQpnPfTileM;
        tile_count[toff_e + i] = (rem < kQpnPfTileM) ? rem : kQpnPfTileM;
      }
    }
    run_off += s_wc[7];
    run_tile += s_wt[7];
    __syncthreads();
  }
  if (tx == 0) {
    offsets[E] = run_off;
    num_tiles[0] = run_tile;
  }
}

__global__ __launch_bounds__(256) void skinny_moe_pf_scatter_kernel(
    const int32_t* __restrict__ topk_ids, int32_t* __restrict__ cursors,
    int32_t* __restrict__ sorted_tok, int32_t* __restrict__ inv_perm, int S,
    int E, int topk) {
  const int stride = gridDim.x * blockDim.x;
  for (int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x; i < S;
       i += stride) {
    const int e = topk_ids[i];
    if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) {
      const int pos = atomicAdd(&cursors[e], 1);
      sorted_tok[pos] = i / topk;
      inv_perm[i] = pos;
    } else {
      inv_perm[i] = -1;
    }
  }
}

__device__ __forceinline__ uint4 ldg_cs_u4(const void* ptr) {
  uint4 v;
  asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
  return v;
}

__device__ __forceinline__ void stg_cs_u4(void* ptr, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

template <int MODE>
__global__ __launch_bounds__(256, 3) void skinny_moe_pf_w13_swiglu_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ x,
    half* __restrict__ act_sorted, const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ tile_exp,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ num_tiles, int N, int K, float swiglu_limit) {
  constexpr int BM = 64;
  constexpr int BK = 32;
  constexpr int MB = 2;
  constexpr int AS_STRIDE = BK + 8;

  const int n_tiles = N >> 5;
  const int half_tiles = n_tiles >> 1;
  const int inter = N >> 1;
  const int n_y = (half_tiles + 1) >> 1;

  // 1D tile-outer, n_y-inner mapping so both 64-col N-blocks of each tile
  // co-execute in the same wave and hit x in L2 while sibling expert tiles
  // share w13_qcodes in L2.
  const int bid = static_cast<int>(blockIdx.x);
  const int t_idx = bid / n_y;
  if (t_idx >= *num_tiles) return;
  const int ny_idx = bid - t_idx * n_y;
  const int e = tile_exp[t_idx];
  const int m_start = tile_start[t_idx];
  const int rows = tile_count[t_idx];
  if (rows <= 0) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int wm = wid >> 1;
  const int wn = wid & 1;

  const int tile_g = ny_idx * 2 + wn;
  const int m_off = wm * 16;
  const bool valid = (tile_g < half_tiles) && (m_off < rows);

  union SharedW13Fast {
    struct {
      half As[2][BM][AS_STRIDE];  // 10,240 B
      uint4 Bs_lo[2][4][2][32];   //  8,192 B (b_tile 0,2=gate, 1,3=up)
      uint4 Bs_hi[2][4][2][32];   //  8,192 B
    } ml;                         // 26,624 B -> 3 CTAs/SM @ 96 KiB
    half s_out[BM][72];           //  9,216 B
  };
  __shared__ __align__(16) SharedW13Fast smem;

  const int a_r = tid >> 2;
  const int a_c = (tid & 3) * 8;
  const half* a_row_ptr =
      (a_r < rows)
          ? (x + static_cast<size_t>(sorted_tok[m_start + a_r]) * K + a_c)
          : nullptr;

  // Cooperative weight dequant across all 8 warps: 4 tiles (g0,u0,g1,u1) x 2 k-groups.
  const int b_tile = wid >> 1;
  const int b_g = wid & 1;
  const int b_wn = b_tile >> 1;
  const int b_is_up = b_tile & 1;
  const int b_tg = ny_idx * 2 + b_wn;
  const bool b_valid = (b_tg < half_tiles);
  const int b_phys_tile = b_valid ? (b_tg + b_is_up * half_tiles) : 0;

  const int G = K >> 4;
  const int SG = K >> 5;
  const int S_GROUPS = (MODE == SCALE_MXFP4_E8M0_32) ? SG : G;

  using QWord = typename std::conditional<MODE == SCALE_FP8_BLOCK_128, uint4,
                                          uint2>::type;
  const QWord* cb_b =
      reinterpret_cast<const QWord*>(qcodes) +
      (static_cast<size_t>(e) * n_tiles + b_phys_tile) * G * 32 + lane;
  const uint8_t* sb_b =
      qscales +
      (static_cast<size_t>(e) * n_tiles + b_phys_tile) * S_GROUPS * 32 + lane;
  const half* scales_fp8 = reinterpret_cast<const half*>(qscales);
  const int n_blocks = (N + 127) >> 7;
  const int k_blocks = (K + 127) >> 7;
  const int nb_b = b_phys_tile >> 2;
  const half* scale_row_ptr =
      scales_fp8 + (static_cast<size_t>(e) * n_blocks + nb_b) * k_blocks;
  const half2 gm2 = (MODE == SCALE_FP8_BLOCK_128)
                        ? __float2half2_rn(1.f)
                        : __float2half2_rn(gscales[e] * 16384.f);

  uint4 a_reg = a_row_ptr ? __ldg(reinterpret_cast<const uint4*>(a_row_ptr))
                          : make_uint4(0, 0, 0, 0);
  QWord q_reg{};
  uint8_t sc_reg = 0;
  half fp8_sc_reg = __float2half(0.f);
  if (b_valid) {
    q_reg = __ldg(cb_b + static_cast<size_t>(b_g) * 32);
    if constexpr (MODE == SCALE_FP8_BLOCK_128) {
      fp8_sc_reg = __ldg(scale_row_ptr);
    } else if constexpr (MODE == SCALE_MXFP4_E8M0_32) {
      sc_reg = __ldg(sb_b);
    } else {
      sc_reg = __ldg(sb_b + static_cast<size_t>(b_g) * 32);
    }
  }
  *reinterpret_cast<uint4*>(&smem.ml.As[0][a_r][a_c]) = a_reg;
  {
    half2 d0[4], d1[4];
    if constexpr (MODE == SCALE_FP8_BLOCK_128) {
      const half2 sc2 = __halves2half2(fp8_sc_reg, fp8_sc_reg);
      fp8x8_to_half2x4_scaled(make_uint2(q_reg.x, q_reg.y), sc2, d0);
      fp8x8_to_half2x4_scaled(make_uint2(q_reg.z, q_reg.w), sc2, d1);
    } else {
      const half2 sc2 = __hmul2(decode_scale<MODE>(sc_reg), gm2);
      dequant8_tm(q_reg.x, sc2, d0);
      dequant8_tm(q_reg.y, sc2, d1);
    }
    smem.ml.Bs_lo[0][b_tile][b_g][lane] = *reinterpret_cast<const uint4*>(d0);
    smem.ml.Bs_hi[0][b_tile][b_g][lane] = *reinterpret_cast<const uint4*>(d1);
  }
  __syncthreads();

  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int b0_idx = wn * 2;
  const int b1_idx = wn * 2 + 1;
  const int rr0 = m_off + r;
  const int rr1 = m_off + r + 8;

  float cg[MB][8] = {};
  float cu[MB][8] = {};

  int cur = 0;
  const int n_ksteps = SG;
  for (int ks = 0; ks < n_ksteps; ++ks) {
    const int nxt = cur ^ 1;
    if (ks + 1 < n_ksteps) {
      const int k_next = (ks + 1) * BK;
      a_reg = a_row_ptr
                  ? __ldg(reinterpret_cast<const uint4*>(a_row_ptr + k_next))
                  : make_uint4(0, 0, 0, 0);
      if (b_valid) {
        const size_t g_next = static_cast<size_t>((ks + 1) * 2 + b_g) * 32;
        q_reg = __ldg(cb_b + g_next);
        if constexpr (MODE == SCALE_FP8_BLOCK_128) {
          if (((ks + 1) & 3) == 0) {
            fp8_sc_reg = __ldg(scale_row_ptr + ((ks + 1) >> 2));
          }
        } else if constexpr (MODE == SCALE_MXFP4_E8M0_32) {
          sc_reg = __ldg(sb_b + static_cast<size_t>(ks + 1) * 32);
        } else {
          sc_reg = __ldg(sb_b + g_next);
        }
      }
    }

    // Skip padded tail warps (m_off >= rows) so idle warps free SM Tensor Cores
    // for sibling resident CTAs while still cooperating on SMEM staging & sync.
    if (valid) {
#pragma unroll
      for (int g = 0; g < 2; ++g) {
        // Split lo/hi with 4-accumulator interleaving (cg[0], cu[0], cg[1], cu[1]):
        // breaks Volta 8-cycle HMMA RAW stalls while lowering peak operand regs.
        {
          const uint4 ba_lo = smem.ml.Bs_lo[cur][b0_idx][g][lane];
          const uint4 bb_lo = smem.ml.Bs_lo[cur][b1_idx][g][lane];
          const uint4 a0_0 =
              *reinterpret_cast<const uint4*>(&smem.ml.As[cur][rr0][g * 16 + 0]);
          const uint4 a0_1 =
              *reinterpret_cast<const uint4*>(&smem.ml.As[cur][rr1][g * 16 + 0]);
          const unsigned* BA0 = reinterpret_cast<const unsigned*>(&ba_lo);
          const unsigned* BB0 = reinterpret_cast<const unsigned*>(&bb_lo);
          const unsigned* A00 = reinterpret_cast<const unsigned*>(&a0_0);
          const unsigned* A01 = reinterpret_cast<const unsigned*>(&a0_1);
          SKINNY_MMA_8N8K4(cg[0], A00[0], A00[1], BA0[0], BA0[1]);
          SKINNY_MMA_8N8K4(cu[0], A00[0], A00[1], BB0[0], BB0[1]);
          SKINNY_MMA_8N8K4(cg[1], A01[0], A01[1], BA0[0], BA0[1]);
          SKINNY_MMA_8N8K4(cu[1], A01[0], A01[1], BB0[0], BB0[1]);
          SKINNY_MMA_8N8K4(cg[0], A00[2], A00[3], BA0[2], BA0[3]);
          SKINNY_MMA_8N8K4(cu[0], A00[2], A00[3], BB0[2], BB0[3]);
          SKINNY_MMA_8N8K4(cg[1], A01[2], A01[3], BA0[2], BA0[3]);
          SKINNY_MMA_8N8K4(cu[1], A01[2], A01[3], BB0[2], BB0[3]);
        }
        {
          const uint4 ba_hi = smem.ml.Bs_hi[cur][b0_idx][g][lane];
          const uint4 bb_hi = smem.ml.Bs_hi[cur][b1_idx][g][lane];
          const uint4 a1_0 =
              *reinterpret_cast<const uint4*>(&smem.ml.As[cur][rr0][g * 16 + 8]);
          const uint4 a1_1 =
              *reinterpret_cast<const uint4*>(&smem.ml.As[cur][rr1][g * 16 + 8]);
          const unsigned* BA1 = reinterpret_cast<const unsigned*>(&ba_hi);
          const unsigned* BB1 = reinterpret_cast<const unsigned*>(&bb_hi);
          const unsigned* A10 = reinterpret_cast<const unsigned*>(&a1_0);
          const unsigned* A11 = reinterpret_cast<const unsigned*>(&a1_1);
          SKINNY_MMA_8N8K4(cg[0], A10[0], A10[1], BA1[0], BA1[1]);
          SKINNY_MMA_8N8K4(cu[0], A10[0], A10[1], BB1[0], BB1[1]);
          SKINNY_MMA_8N8K4(cg[1], A11[0], A11[1], BA1[0], BA1[1]);
          SKINNY_MMA_8N8K4(cu[1], A11[0], A11[1], BB1[0], BB1[1]);
          SKINNY_MMA_8N8K4(cg[0], A10[2], A10[3], BA1[2], BA1[3]);
          SKINNY_MMA_8N8K4(cu[0], A10[2], A10[3], BB1[2], BB1[3]);
          SKINNY_MMA_8N8K4(cg[1], A11[2], A11[3], BA1[2], BA1[3]);
          SKINNY_MMA_8N8K4(cu[1], A11[2], A11[3], BB1[2], BB1[3]);
        }
      }
    }

    if (ks + 1 < n_ksteps) {
      *reinterpret_cast<uint4*>(&smem.ml.As[nxt][a_r][a_c]) = a_reg;
      half2 d0[4], d1[4];
      if constexpr (MODE == SCALE_FP8_BLOCK_128) {
        const half2 sc2 = __halves2half2(fp8_sc_reg, fp8_sc_reg);
        fp8x8_to_half2x4_scaled(make_uint2(q_reg.x, q_reg.y), sc2, d0);
        fp8x8_to_half2x4_scaled(make_uint2(q_reg.z, q_reg.w), sc2, d1);
      } else {
        const half2 sc2 = __hmul2(decode_scale<MODE>(sc_reg), gm2);
        dequant8_tm(q_reg.x, sc2, d0);
        dequant8_tm(q_reg.y, sc2, d1);
      }
      smem.ml.Bs_lo[nxt][b_tile][b_g][lane] =
          *reinterpret_cast<const uint4*>(d0);
      smem.ml.Bs_hi[nxt][b_tile][b_g][lane] =
          *reinterpret_cast<const uint4*>(d1);
      __syncthreads();
      cur = nxt;
    }
  }

  __syncthreads();
  if (valid) {
    const int row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
    const int col_a = (lane & 2);
    const int nbase = wn * 32 + qp * 8;
    auto sw = [swiglu_limit](float g0, float g1, float u0, float u1) -> half2 {
      apply_swiglu_limit(g0, u0, swiglu_limit);
      apply_swiglu_limit(g1, u1, swiglu_limit);
      return __floats2half2_rn((g0 / (1.f + __expf(-g0))) * u0,
                               (g1 / (1.f + __expf(-g1))) * u1);
    };
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
      const int r0 = m_off + mb * 8 + row_a;
      const int r2 = r0 + 2;
      if (r0 < rows) {
        *reinterpret_cast<half2*>(&smem.s_out[r0][nbase + col_a]) =
            sw(cg[mb][0], cg[mb][1], cu[mb][0], cu[mb][1]);
        *reinterpret_cast<half2*>(&smem.s_out[r0][nbase + col_a + 4]) =
            sw(cg[mb][4], cg[mb][5], cu[mb][4], cu[mb][5]);
      }
      if (r2 < rows) {
        *reinterpret_cast<half2*>(&smem.s_out[r2][nbase + col_a]) =
            sw(cg[mb][2], cg[mb][3], cu[mb][2], cu[mb][3]);
        *reinterpret_cast<half2*>(&smem.s_out[r2][nbase + col_a + 4]) =
            sw(cg[mb][6], cg[mb][7], cu[mb][6], cu[mb][7]);
      }
    }
  }
  __syncthreads();

  const int base_col = ny_idx * 64;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int vid = tid + i * 256;
    const int orow = vid >> 3;
    const int ocol8 = (vid & 7) * 8;
    if (orow < rows && base_col + ocol8 < inter) {
      *reinterpret_cast<uint4*>(
          act_sorted + static_cast<size_t>(m_start + orow) * inter + base_col +
          ocol8) = *reinterpret_cast<const uint4*>(&smem.s_out[orow][ocol8]);
    }
  }
}

template <int MODE>
__global__ __launch_bounds__(256, 3) void skinny_moe_pf_w2_noatomic_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ act_sorted,
    half* __restrict__ y_slots, const int32_t* __restrict__ tile_exp,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ num_tiles, int N, int K, int n_blk_base,
    int y_stride) {
  constexpr int BM = 64;
  constexpr int BK = 32;
  constexpr int MB = 2;
  constexpr int AS_STRIDE = BK + 8;

  // 1D tile-outer, slice-inner mapping so all 16 N-slices of each M-tile
  // co-execute in the same wave: act_sorted stays 100% L2-resident (240 KB
  // vs 134 MB) while sibling expert tiles still share w2_qcodes in L2.
  const int num_slices = (y_stride + 127) >> 7;
  const int bid = static_cast<int>(blockIdx.x);
  const int t_idx = bid / num_slices;
  if (t_idx >= *num_tiles) return;
  const int local_n_blk = bid - t_idx * num_slices;
  const int n_blk = n_blk_base + local_n_blk;
  const int e = tile_exp[t_idx];
  const int m_start = tile_start[t_idx];
  const int rows = tile_count[t_idx];
  if (rows <= 0) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int wm = wid >> 1;
  const int wn = wid & 1;

  const int n_tiles = N >> 5;
  const int tn0 = (n_blk * 2 + wn) * 2;
  const int tn1 = tn0 + 1;
  const int m_off = wm * 16;
  const bool v0 = (tn0 < n_tiles) && (m_off < rows);
  const bool v1 = (tn1 < n_tiles) && (m_off < rows);

  union SharedW2NoAtomic {
    struct {
      half As[2][BM][AS_STRIDE];  // 10,240 B
      uint4 Bs_lo[2][4][2][32];   //  8,192 B
      uint4 Bs_hi[2][4][2][32];   //  8,192 B
    } ml;                         // 26,624 B -> 3 CTAs/SM @ 96 KiB
    half s_out[BM][136];          // 17,408 B
  };
  __shared__ __align__(16) SharedW2NoAtomic smem;

  const int a_r = tid >> 2;
  const int a_c = (tid & 3) * 8;
  const half* a_row_ptr =
      (a_r < rows) ? (act_sorted + static_cast<size_t>(m_start + a_r) * K + a_c)
                   : nullptr;

  const int b_tile = wid >> 1;
  const int b_g = wid & 1;
  const int b_tn = n_blk * 4 + b_tile;
  const bool b_valid = (b_tn < n_tiles);
  const int b_phys_tile = b_valid ? b_tn : 0;

  const int G = K >> 4;
  const int SG = K >> 5;
  const int S_GROUPS = (MODE == SCALE_MXFP4_E8M0_32) ? SG : G;

  using QWord = typename std::conditional<MODE == SCALE_FP8_BLOCK_128, uint4,
                                          uint2>::type;
  const QWord* cb_b =
      reinterpret_cast<const QWord*>(qcodes) +
      (static_cast<size_t>(e) * n_tiles + b_phys_tile) * G * 32 + lane;
  const uint8_t* sb_b =
      qscales +
      (static_cast<size_t>(e) * n_tiles + b_phys_tile) * S_GROUPS * 32 + lane;
  const half* scales_fp8 = reinterpret_cast<const half*>(qscales);
  const int n_blocks = (N + 127) >> 7;
  const int k_blocks = (K + 127) >> 7;
  const int nb_b = b_phys_tile >> 2;
  const half* scale_row_ptr =
      scales_fp8 + (static_cast<size_t>(e) * n_blocks + nb_b) * k_blocks;
  const half2 gm2 = (MODE == SCALE_FP8_BLOCK_128)
                        ? __float2half2_rn(1.f)
                        : __float2half2_rn(gscales[e] * 16384.f);

  uint4 a_reg = a_row_ptr ? __ldg(reinterpret_cast<const uint4*>(a_row_ptr))
                          : make_uint4(0, 0, 0, 0);
  QWord q_reg{};
  uint8_t sc_reg = 0;
  half fp8_sc_reg = __float2half(0.f);
  if (b_valid) {
    q_reg = __ldg(cb_b + static_cast<size_t>(b_g) * 32);
    if constexpr (MODE == SCALE_FP8_BLOCK_128) {
      fp8_sc_reg = __ldg(scale_row_ptr);
    } else if constexpr (MODE == SCALE_MXFP4_E8M0_32) {
      sc_reg = __ldg(sb_b);
    } else {
      sc_reg = __ldg(sb_b + static_cast<size_t>(b_g) * 32);
    }
  }
  *reinterpret_cast<uint4*>(&smem.ml.As[0][a_r][a_c]) = a_reg;
  {
    half2 d0[4], d1[4];
    if constexpr (MODE == SCALE_FP8_BLOCK_128) {
      const half2 sc2 = __halves2half2(fp8_sc_reg, fp8_sc_reg);
      fp8x8_to_half2x4_scaled(make_uint2(q_reg.x, q_reg.y), sc2, d0);
      fp8x8_to_half2x4_scaled(make_uint2(q_reg.z, q_reg.w), sc2, d1);
    } else {
      const half2 sc2 = __hmul2(decode_scale<MODE>(sc_reg), gm2);
      dequant8_tm(q_reg.x, sc2, d0);
      dequant8_tm(q_reg.y, sc2, d1);
    }
    smem.ml.Bs_lo[0][b_tile][b_g][lane] = *reinterpret_cast<const uint4*>(d0);
    smem.ml.Bs_hi[0][b_tile][b_g][lane] = *reinterpret_cast<const uint4*>(d1);
  }
  __syncthreads();

  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int b0_idx = wn * 2;
  const int b1_idx = wn * 2 + 1;
  const int rr0 = m_off + r;
  const int rr1 = m_off + r + 8;

  float c0[MB][8] = {};
  float c1[MB][8] = {};

  int cur = 0;
  const int n_ksteps = SG;
  for (int ks = 0; ks < n_ksteps; ++ks) {
    const int nxt = cur ^ 1;
    if (ks + 1 < n_ksteps) {
      const int k_next = (ks + 1) * BK;
      a_reg = a_row_ptr
                  ? __ldg(reinterpret_cast<const uint4*>(a_row_ptr + k_next))
                  : make_uint4(0, 0, 0, 0);
      if (b_valid) {
        const size_t g_next = static_cast<size_t>((ks + 1) * 2 + b_g) * 32;
        q_reg = __ldg(cb_b + g_next);
        if constexpr (MODE == SCALE_FP8_BLOCK_128) {
          if (((ks + 1) & 3) == 0) {
            fp8_sc_reg = __ldg(scale_row_ptr + ((ks + 1) >> 2));
          }
        } else if constexpr (MODE == SCALE_MXFP4_E8M0_32) {
          sc_reg = __ldg(sb_b + static_cast<size_t>(ks + 1) * 32);
        } else {
          sc_reg = __ldg(sb_b + g_next);
        }
      }
    }

    // Skip padded tail warps (m_off >= rows) so idle warps free SM Tensor Cores
    // for sibling resident CTAs while still cooperating on SMEM staging & sync.
    if (v0 || v1) {
#pragma unroll
      for (int g = 0; g < 2; ++g) {
        {
          const uint4 ba_lo = smem.ml.Bs_lo[cur][b0_idx][g][lane];
          const uint4 bb_lo = smem.ml.Bs_lo[cur][b1_idx][g][lane];
          const uint4 a0_0 =
              *reinterpret_cast<const uint4*>(&smem.ml.As[cur][rr0][g * 16 + 0]);
          const uint4 a0_1 =
              *reinterpret_cast<const uint4*>(&smem.ml.As[cur][rr1][g * 16 + 0]);
          const unsigned* BA0 = reinterpret_cast<const unsigned*>(&ba_lo);
          const unsigned* BB0 = reinterpret_cast<const unsigned*>(&bb_lo);
          const unsigned* A00 = reinterpret_cast<const unsigned*>(&a0_0);
          const unsigned* A01 = reinterpret_cast<const unsigned*>(&a0_1);
          SKINNY_MMA_8N8K4(c0[0], A00[0], A00[1], BA0[0], BA0[1]);
          SKINNY_MMA_8N8K4(c1[0], A00[0], A00[1], BB0[0], BB0[1]);
          SKINNY_MMA_8N8K4(c0[1], A01[0], A01[1], BA0[0], BA0[1]);
          SKINNY_MMA_8N8K4(c1[1], A01[0], A01[1], BB0[0], BB0[1]);
          SKINNY_MMA_8N8K4(c0[0], A00[2], A00[3], BA0[2], BA0[3]);
          SKINNY_MMA_8N8K4(c1[0], A00[2], A00[3], BB0[2], BB0[3]);
          SKINNY_MMA_8N8K4(c0[1], A01[2], A01[3], BA0[2], BA0[3]);
          SKINNY_MMA_8N8K4(c1[1], A01[2], A01[3], BB0[2], BB0[3]);
        }
        {
          const uint4 ba_hi = smem.ml.Bs_hi[cur][b0_idx][g][lane];
          const uint4 bb_hi = smem.ml.Bs_hi[cur][b1_idx][g][lane];
          const uint4 a1_0 =
              *reinterpret_cast<const uint4*>(&smem.ml.As[cur][rr0][g * 16 + 8]);
          const uint4 a1_1 =
              *reinterpret_cast<const uint4*>(&smem.ml.As[cur][rr1][g * 16 + 8]);
          const unsigned* BA1 = reinterpret_cast<const unsigned*>(&ba_hi);
          const unsigned* BB1 = reinterpret_cast<const unsigned*>(&bb_hi);
          const unsigned* A10 = reinterpret_cast<const unsigned*>(&a1_0);
          const unsigned* A11 = reinterpret_cast<const unsigned*>(&a1_1);
          SKINNY_MMA_8N8K4(c0[0], A10[0], A10[1], BA1[0], BA1[1]);
          SKINNY_MMA_8N8K4(c1[0], A10[0], A10[1], BB1[0], BB1[1]);
          SKINNY_MMA_8N8K4(c0[1], A11[0], A11[1], BA1[0], BA1[1]);
          SKINNY_MMA_8N8K4(c1[1], A11[0], A11[1], BB1[0], BB1[1]);
          SKINNY_MMA_8N8K4(c0[0], A10[2], A10[3], BA1[2], BA1[3]);
          SKINNY_MMA_8N8K4(c1[0], A10[2], A10[3], BB1[2], BB1[3]);
          SKINNY_MMA_8N8K4(c0[1], A11[2], A11[3], BA1[2], BA1[3]);
          SKINNY_MMA_8N8K4(c1[1], A11[2], A11[3], BB1[2], BB1[3]);
        }
      }
    }

    if (ks + 1 < n_ksteps) {
      *reinterpret_cast<uint4*>(&smem.ml.As[nxt][a_r][a_c]) = a_reg;
      half2 d0[4], d1[4];
      if constexpr (MODE == SCALE_FP8_BLOCK_128) {
        const half2 sc2 = __halves2half2(fp8_sc_reg, fp8_sc_reg);
        fp8x8_to_half2x4_scaled(make_uint2(q_reg.x, q_reg.y), sc2, d0);
        fp8x8_to_half2x4_scaled(make_uint2(q_reg.z, q_reg.w), sc2, d1);
      } else {
        const half2 sc2 = __hmul2(decode_scale<MODE>(sc_reg), gm2);
        dequant8_tm(q_reg.x, sc2, d0);
        dequant8_tm(q_reg.y, sc2, d1);
      }
      smem.ml.Bs_lo[nxt][b_tile][b_g][lane] =
          *reinterpret_cast<const uint4*>(d0);
      smem.ml.Bs_hi[nxt][b_tile][b_g][lane] =
          *reinterpret_cast<const uint4*>(d1);
      __syncthreads();
      cur = nxt;
    }
  }

  __syncthreads();
  const int row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int col_a = (lane & 2);
  const int nb0 = (wn * 2) * 32 + qp * 8;
  const int nb1 = (wn * 2 + 1) * 32 + qp * 8;
  if (v0) {
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
      const int r0 = m_off + mb * 8 + row_a;
      const int r2 = r0 + 2;
      if (r0 < rows) {
        *reinterpret_cast<half2*>(&smem.s_out[r0][nb0 + col_a]) =
            __floats2half2_rn(c0[mb][0], c0[mb][1]);
        *reinterpret_cast<half2*>(&smem.s_out[r0][nb0 + col_a + 4]) =
            __floats2half2_rn(c0[mb][4], c0[mb][5]);
      }
      if (r2 < rows) {
        *reinterpret_cast<half2*>(&smem.s_out[r2][nb0 + col_a]) =
            __floats2half2_rn(c0[mb][2], c0[mb][3]);
        *reinterpret_cast<half2*>(&smem.s_out[r2][nb0 + col_a + 4]) =
            __floats2half2_rn(c0[mb][6], c0[mb][7]);
      }
    }
  }
  if (v1) {
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
      const int r0 = m_off + mb * 8 + row_a;
      const int r2 = r0 + 2;
      if (r0 < rows) {
        *reinterpret_cast<half2*>(&smem.s_out[r0][nb1 + col_a]) =
            __floats2half2_rn(c1[mb][0], c1[mb][1]);
        *reinterpret_cast<half2*>(&smem.s_out[r0][nb1 + col_a + 4]) =
            __floats2half2_rn(c1[mb][4], c1[mb][5]);
      }
      if (r2 < rows) {
        *reinterpret_cast<half2*>(&smem.s_out[r2][nb1 + col_a]) =
            __floats2half2_rn(c1[mb][2], c1[mb][3]);
        *reinterpret_cast<half2*>(&smem.s_out[r2][nb1 + col_a + 4]) =
            __floats2half2_rn(c1[mb][6], c1[mb][7]);
      }
    }
  }
  __syncthreads();

  const int base_col = n_blk * 128;
  const int y_base_col = local_n_blk * 128;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int vid = tid + i * 256;
    const int orow = vid >> 4;
    const int ocol8 = (vid & 15) * 8;
    if (orow < rows && base_col + ocol8 < N) {
      stg_cs_u4(y_slots + static_cast<size_t>(m_start + orow) * y_stride +
                    y_base_col + ocol8,
                *reinterpret_cast<const uint4*>(&smem.s_out[orow][ocol8]));
    }
  }
}

__global__ __launch_bounds__(256, 4) void skinny_moe_pf_reduce_topk_f16_kernel(
    const half* __restrict__ y_slots, const int32_t* __restrict__ inv_perm,
    const float* __restrict__ topk_weights, half* __restrict__ output,
    const half* __restrict__ shared_out,
    const half* __restrict__ shared_gate_logits, int M, int N, int topk,
    int col_offset, int strip_cols, int y_stride) {
  __shared__ int s_pos[16];
  __shared__ float s_wt[16];
  __shared__ float s_sg;
  const int tid = threadIdx.x;
  const int col_step = blockDim.x * 8;
  auto fma_u4 = [](float acc[8], const uint4& v, float wt) {
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
    acc[0] = __fmaf_rn(wt, f0.x, acc[0]);
    acc[1] = __fmaf_rn(wt, f0.y, acc[1]);
    acc[2] = __fmaf_rn(wt, f1.x, acc[2]);
    acc[3] = __fmaf_rn(wt, f1.y, acc[3]);
    acc[4] = __fmaf_rn(wt, f2.x, acc[4]);
    acc[5] = __fmaf_rn(wt, f2.y, acc[5]);
    acc[6] = __fmaf_rn(wt, f3.x, acc[6]);
    acc[7] = __fmaf_rn(wt, f3.y, acc[7]);
  };
  for (int m = static_cast<int>(blockIdx.x); m < M; m += gridDim.x) {
    if (tid < topk) {
      const int idx = m * topk + tid;
      s_pos[tid] = inv_perm[idx];
      s_wt[tid] = topk_weights[idx];
    }
    if (tid == 0) {
      if (shared_out != nullptr) {
        if (shared_gate_logits != nullptr) {
          const float g = __half2float(__ldg(shared_gate_logits + m));
          s_sg = 1.0f / (1.0f + __expf(-g));
        } else {
          s_sg = 1.0f;
        }
      } else {
        s_sg = 0.0f;
      }
    }
    __syncthreads();
    const float sg = s_sg;
    for (int c8 = tid * 8; c8 < strip_cols; c8 += col_step) {
      const int g_col = col_offset + c8;
      float acc[8] = {};
      if (topk == 8) {
        // Rolling 4-deep load pipeline: keeps 4x 128-bit HBM loads in flight
        // while bounding live vector registers to 16 (<= 64r @ 4 CTAs/SM, 0B spill).
        const int p0 = s_pos[0], p1 = s_pos[1], p2 = s_pos[2], p3 = s_pos[3];
        const uint4 y0 =
            (p0 >= 0) ? ldg_cs_u4(y_slots + static_cast<size_t>(p0) * y_stride + c8)
                      : make_uint4(0, 0, 0, 0);
        const uint4 y1 =
            (p1 >= 0) ? ldg_cs_u4(y_slots + static_cast<size_t>(p1) * y_stride + c8)
                      : make_uint4(0, 0, 0, 0);
        const uint4 y2 =
            (p2 >= 0) ? ldg_cs_u4(y_slots + static_cast<size_t>(p2) * y_stride + c8)
                      : make_uint4(0, 0, 0, 0);
        const uint4 y3 =
            (p3 >= 0) ? ldg_cs_u4(y_slots + static_cast<size_t>(p3) * y_stride + c8)
                      : make_uint4(0, 0, 0, 0);
        if (p0 >= 0) fma_u4(acc, y0, s_wt[0]);
        const int p4 = s_pos[4];
        const uint4 y4 =
            (p4 >= 0) ? ldg_cs_u4(y_slots + static_cast<size_t>(p4) * y_stride + c8)
                      : make_uint4(0, 0, 0, 0);
        if (p1 >= 0) fma_u4(acc, y1, s_wt[1]);
        const int p5 = s_pos[5];
        const uint4 y5 =
            (p5 >= 0) ? ldg_cs_u4(y_slots + static_cast<size_t>(p5) * y_stride + c8)
                      : make_uint4(0, 0, 0, 0);
        if (p2 >= 0) fma_u4(acc, y2, s_wt[2]);
        const int p6 = s_pos[6];
        const uint4 y6 =
            (p6 >= 0) ? ldg_cs_u4(y_slots + static_cast<size_t>(p6) * y_stride + c8)
                      : make_uint4(0, 0, 0, 0);
        if (p3 >= 0) fma_u4(acc, y3, s_wt[3]);
        const int p7 = s_pos[7];
        const uint4 y7 =
            (p7 >= 0) ? ldg_cs_u4(y_slots + static_cast<size_t>(p7) * y_stride + c8)
                      : make_uint4(0, 0, 0, 0);
        if (p4 >= 0) fma_u4(acc, y4, s_wt[4]);
        const uint4 sv =
            (shared_out != nullptr)
                ? ldg_cs_u4(shared_out + static_cast<size_t>(m) * N + g_col)
                : make_uint4(0, 0, 0, 0);
        if (p5 >= 0) fma_u4(acc, y5, s_wt[5]);
        if (p6 >= 0) fma_u4(acc, y6, s_wt[6]);
        if (p7 >= 0) fma_u4(acc, y7, s_wt[7]);
        if (shared_out != nullptr) fma_u4(acc, sv, sg);
      } else {
        for (int k = 0; k < topk; ++k) {
          const int pos = s_pos[k];
          if (pos >= 0) {
            const uint4 yv = ldg_cs_u4(
                y_slots + static_cast<size_t>(pos) * y_stride + c8);
            fma_u4(acc, yv, s_wt[k]);
          }
        }
        if (shared_out != nullptr) {
          const uint4 sv =
              ldg_cs_u4(shared_out + static_cast<size_t>(m) * N + g_col);
          fma_u4(acc, sv, sg);
        }
      }
      uint4 out4;
      half2* oh = reinterpret_cast<half2*>(&out4);
      oh[0] = __floats2half2_rn(acc[0], acc[1]);
      oh[1] = __floats2half2_rn(acc[2], acc[3]);
      oh[2] = __floats2half2_rn(acc[4], acc[5]);
      oh[3] = __floats2half2_rn(acc[6], acc[7]);
      stg_cs_u4(output + static_cast<size_t>(m) * N + g_col, out4);
    }
    if (m + static_cast<int>(gridDim.x) < M) __syncthreads();
  }
}

#undef SKINNY_MMA_8N8K4


static void configure_prefill_smem_once(int dev_idx) {
  static std::mutex mu;
  static std::array<std::atomic<bool>, 16> configured{};
  if (dev_idx >= 0 && dev_idx < 16 &&
      !configured[dev_idx].load(std::memory_order_acquire)) {
    std::lock_guard<std::mutex> lock(mu);
    if (!configured[dev_idx].load(std::memory_order_relaxed)) {
      cudaFuncSetAttribute(skinny_moe_pf_w13_swiglu_kernel<SCALE_FP8_BLOCK_128>,
                           cudaFuncAttributePreferredSharedMemoryCarveout,
                           cudaSharedmemCarveoutMaxShared);
      cudaFuncSetAttribute(
          skinny_moe_pf_w2_noatomic_kernel<SCALE_FP8_BLOCK_128>,
          cudaFuncAttributePreferredSharedMemoryCarveout,
          cudaSharedmemCarveoutMaxShared);
      configured[dev_idx].store(true, std::memory_order_release);
    }
  }
}

}  // namespace

extern "C" {

OnecatStatus onecat_moe_skinny_fp8_prefill(
    const OnecatMoeSkinnyPrefillDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_moe_skinny_fp8_prefill: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const void* x = desc->x;
  const void* w13_qcodes = desc->w13_qcodes;
  const void* w13_scales_f16 = desc->w13_scales_f16;
  const void* w2_qcodes = desc->w2_qcodes;
  const void* w2_scales_f16 = desc->w2_scales_f16;
  const int32_t* topk_ids = desc->topk_ids;
  const float* topk_weights = desc->topk_weights;
  const void* shared_out = desc->shared_out;
  const void* shared_gate_logits = desc->shared_gate_logits;
  void* output = desc->output;
  void* workspace = desc->workspace;
  const size_t workspace_bytes = desc->workspace_bytes;
  const int32_t num_tokens = desc->num_tokens;
  const int32_t num_experts = desc->num_experts;
  const int32_t top_k = desc->top_k;
  const int32_t hidden_size = desc->hidden_size;
  const int32_t inter_size = desc->inter_size;
  const float swiglu_limit = desc->swiglu_limit;
  if (x == nullptr || w13_qcodes == nullptr || w13_scales_f16 == nullptr ||
      w2_qcodes == nullptr || w2_scales_f16 == nullptr || topk_ids == nullptr ||
      topk_weights == nullptr || output == nullptr || workspace == nullptr ||
      num_tokens <= 0 || num_experts <= 0 || top_k <= 0 || top_k > 16 ||
      (hidden_size % 128) != 0 || (inter_size % 32) != 0) {
    onecat::detail::set_last_error(
        "onecat_moe_skinny_fp8_prefill: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int dev_id = onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(dev_id);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_moe_skinny_fp8_prefill");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  configure_prefill_smem_once(dev_id);

  const int M = num_tokens;
  const int E = num_experts;
  const int K = hidden_size;
  const int inter = inter_size;
  const int N13 = inter * 2;
  const int S = M * top_k;
  const int max_tiles = (S + kQpnPfTileM - 1) / kQpnPfTileM + E;
  const int n_slices = (K + 127) / 128;

  const size_t counts_b = align256(static_cast<size_t>(E) * sizeof(int32_t));
  const size_t offsets_b =
      align256(static_cast<size_t>(E + 1) * sizeof(int32_t));
  const size_t cursors_b = align256(static_cast<size_t>(E) * sizeof(int32_t));
  const size_t sorted_tok_b =
      align256(static_cast<size_t>(S) * sizeof(int32_t));
  const size_t inv_perm_b = align256(static_cast<size_t>(S) * sizeof(int32_t));
  const size_t tile_b =
      align256(static_cast<size_t>(max_tiles) * sizeof(int32_t));
  const size_t num_tiles_b = align256(sizeof(int32_t));
  const size_t act_b =
      align256(static_cast<size_t>(S) * static_cast<size_t>(inter) * 2u);
  const size_t fixed_bytes = counts_b + offsets_b + cursors_b + sorted_tok_b +
                             inv_perm_b + 3u * tile_b + num_tiles_b + act_b;
  const size_t one_slice_bytes = static_cast<size_t>(S) * 128u * 2u;
  if (workspace_bytes < fixed_bytes + one_slice_bytes) {
    onecat::detail::set_last_error(
        "onecat_moe_skinny_fp8_prefill: workspace too small");
    return ONECAT_ERR_OOM;
  }

  const size_t avail_y = workspace_bytes - fixed_bytes;
  const int strip_slices = std::max(
      1, std::min(n_slices, static_cast<int>(avail_y / one_slice_bytes)));

  auto* ws = static_cast<uint8_t*>(workspace);
  size_t off = 0;
  auto* ws_counts = reinterpret_cast<int32_t*>(ws + off);
  off += counts_b;
  auto* ws_offsets = reinterpret_cast<int32_t*>(ws + off);
  off += offsets_b;
  auto* ws_cursors = reinterpret_cast<int32_t*>(ws + off);
  off += cursors_b;
  auto* ws_sorted_tok = reinterpret_cast<int32_t*>(ws + off);
  off += sorted_tok_b;
  auto* ws_inv_perm = reinterpret_cast<int32_t*>(ws + off);
  off += inv_perm_b;
  auto* ws_tile_exp = reinterpret_cast<int32_t*>(ws + off);
  off += tile_b;
  auto* ws_tile_start = reinterpret_cast<int32_t*>(ws + off);
  off += tile_b;
  auto* ws_tile_count = reinterpret_cast<int32_t*>(ws + off);
  off += tile_b;
  auto* ws_num_tiles = reinterpret_cast<int32_t*>(ws + off);
  off += num_tiles_b;
  auto* ws_act = reinterpret_cast<half*>(ws + off);
  off += act_b;
  auto* ws_y_slots = reinterpret_cast<half*>(ws + off);

  OnecatStatus st = onecat::detail::check_cuda(
      cudaMemsetAsync(ws_counts, 0, static_cast<size_t>(E) * sizeof(int32_t),
                      cu_stream),
      "skinny_moe_pf memset counts");
  if (st != ONECAT_OK) return st;

  const int hist_ctas = std::min((S + 255) / 256, 256);
  const size_t hist_smem =
      (E <= 1024) ? static_cast<size_t>(E) * sizeof(int32_t) : 0u;
  skinny_moe_pf_hist_kernel<<<hist_ctas, 256, hist_smem, cu_stream>>>(
      topk_ids, ws_counts, S, E);
  skinny_moe_pf_scan_schedule_kernel<<<1, 256, 0, cu_stream>>>(
      ws_counts, ws_offsets, ws_cursors, ws_tile_exp, ws_tile_start,
      ws_tile_count, ws_num_tiles, E);
  skinny_moe_pf_scatter_kernel<<<hist_ctas, 256, 0, cu_stream>>>(
      topk_ids, ws_cursors, ws_sorted_tok, ws_inv_perm, S, E, top_k);

  const int w13_ny = ((inter >> 5) + 1) / 2;
  const dim3 grid_w13(static_cast<unsigned>(max_tiles) *
                      static_cast<unsigned>(w13_ny));
  skinny_moe_pf_w13_swiglu_kernel<SCALE_FP8_BLOCK_128>
      <<<grid_w13, 256, 0, cu_stream>>>(
          static_cast<const uint8_t*>(w13_qcodes),
          static_cast<const uint8_t*>(w13_scales_f16), nullptr,
          static_cast<const half*>(x), ws_act, ws_sorted_tok, ws_tile_exp,
          ws_tile_start, ws_tile_count, ws_num_tiles, N13, K, swiglu_limit);
  st = check_kernel_launch("skinny_moe_pf_w13_swiglu_kernel");
  if (st != ONECAT_OK) return st;

  const int red_ctas = std::min(M, 32768);
  for (int s0 = 0; s0 < n_slices; s0 += strip_slices) {
    const int cur_slices = std::min(strip_slices, n_slices - s0);
    const int col_offset = s0 * 128;
    const int strip_cols = std::min(cur_slices * 128, K - col_offset);
    const dim3 grid_strip(static_cast<unsigned>(max_tiles) *
                          static_cast<unsigned>(cur_slices));
    skinny_moe_pf_w2_noatomic_kernel<SCALE_FP8_BLOCK_128>
        <<<grid_strip, 256, 0, cu_stream>>>(
            static_cast<const uint8_t*>(w2_qcodes),
            static_cast<const uint8_t*>(w2_scales_f16), nullptr, ws_act,
            ws_y_slots, ws_tile_exp, ws_tile_start, ws_tile_count, ws_num_tiles,
            K, inter, s0, strip_cols);
    st = check_kernel_launch("skinny_moe_pf_w2_noatomic_kernel");
    if (st != ONECAT_OK) return st;

    const int red_threads = std::min(256, std::max(32, strip_cols / 8));
    skinny_moe_pf_reduce_topk_f16_kernel<<<red_ctas, red_threads, 0,
                                           cu_stream>>>(
        ws_y_slots, ws_inv_perm, topk_weights, static_cast<half*>(output),
        static_cast<const half*>(shared_out),
        static_cast<const half*>(shared_gate_logits), M, K, top_k, col_offset,
        strip_cols, strip_cols);
    st = check_kernel_launch("skinny_moe_pf_reduce_topk_f16_kernel");
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

}  // extern "C"
