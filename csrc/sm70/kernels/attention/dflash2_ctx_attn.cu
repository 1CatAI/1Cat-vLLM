// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Attention: DFlash2-7 Paged GQA M=8 G=4 KT=16 &
// Fused 5-Layer Context K-Norm + NeoX RoPE + KV Cache Write.
// Zero getenv, regs <= 128, LOCAL == 0 on SM70.

#include "qsa_common.cuh"

namespace {

// ============================================================================
// 1A-4. SOTA Volta SM70 DFlash2-7 Paged GQA M=8 G=4 KT=16 (absorbed from
//       v1.6.1 dflash2_fp16_m8_sm70.cu: dflash2_paged_gqa_m8_g4_kt16_w8_kernel)
//       - 4 warp-pairs per CTA, 2 CTAs/SM = 160 CTAs/wave, 1.0x KV reads!
//       - Exact sliding window `lo = max(0, qp - (sliding_window - 1))`
//       - Single-launch in-CTA L2 merge, regs <= 128, LOCAL == 0!
// ============================================================================

constexpr int kDfGqaDim = 128;
constexpr int kDfGqaTileK = 16;
constexpr int kDfGqaSmemLd = 136;
constexpr int kDfGqaMaxGroups = 1024;
constexpr int kDfGqaMaxSplits = 80;

__device__ unsigned g_dflash2_gqa_done[kDfGqaMaxGroups];
__device__ unsigned g_dflash2_gqa_h1_done[kDfGqaMaxGroups];

__device__ __forceinline__ void df_bar_sync_wp64(int wp) {
  switch (wp) {
    case 0:
      asm volatile("bar.sync 1, 64;" ::: "memory");
      break;
    case 1:
      asm volatile("bar.sync 2, 64;" ::: "memory");
      break;
    case 2:
      asm volatile("bar.sync 3, 64;" ::: "memory");
      break;
    default:
      asm volatile("bar.sync 4, 64;" ::: "memory");
      break;
  }
}

__device__ __forceinline__ void df_stcg_u2(uint2* p, uint2 v) {
  asm volatile("st.global.cg.v2.u32 [%0], {%1,%2};"
               :
               : "l"(p), "r"(v.x), "r"(v.y)
               : "memory");
}

__device__ __forceinline__ uint2 df_ldcg_u2(const uint2* p) {
  uint2 v;
  asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];"
               : "=r"(v.x), "=r"(v.y)
               : "l"(p));
  return v;
}

__device__ __forceinline__ unsigned df_atomic_add_acq_rel_gpu(unsigned* addr,
                                                              unsigned val) {
  unsigned prev;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(prev)
               : "l"(addr), "r"(val)
               : "memory");
  return prev;
}

struct DfPagedGqaM8Args {
  const __half* q;
  const __half* kc;
  const __half* vc;
  const int32_t* block_table;
  const int32_t* seq_lens;
  __half* out;
  __half* ws_o;
  float2* ws_ml;
  int64_t sq_tok, sq_head, so_tok, so_head;
  int64_t sk_block, sk_tok, sk_head, sv_block, sv_tok, sv_head;
  int32_t bt_stride, bt_cols;
  int32_t page_size, page_shift, page_mask;
  int32_t Hq, G, S;
  int32_t window_left;
  bool is_causal;
  float scale;
};

__device__ __forceinline__ void df_merge_splits_row(const DfPagedGqaM8Args& a,
                                                    int32_t req, int32_t qh,
                                                    int32_t group_idx,
                                                    int32_t row,
                                                    int32_t active_splits,
                                                    int32_t lane) {
  constexpr int32_t D = kDfGqaDim;
  const int32_t c4 = lane << 2;
  const float2* bml =
      a.ws_ml + (static_cast<int64_t>(group_idx) * 8 + row) * a.S;
  const __half* base_ho =
      a.ws_o + (static_cast<int64_t>(group_idx) * 8 + row) * a.S * D + c4;

  const float2 ml0 = (lane < active_splits) ? qd_ldcg_f2(bml + lane)
                                            : make_float2(-1.0e30f, 0.0f);
  float2 ml1 = make_float2(-1.0e30f, 0.0f);
  float2 ml2 = make_float2(-1.0e30f, 0.0f);
  if (active_splits > 32) {
    if (32 + lane < active_splits) ml1 = qd_ldcg_f2(bml + 32 + lane);
    if (64 + lane < active_splits) ml2 = qd_ldcg_f2(bml + 64 + lane);
  }

  float M = (ml0.y > 0.0f) ? ml0.x : -1.0e30f;
  if (active_splits > 32) {
    if (ml1.y > 0.0f) M = fmaxf(M, ml1.x);
    if (ml2.y > 0.0f) M = fmaxf(M, ml2.x);
  }
#pragma unroll
  for (int32_t mo = 16; mo > 0; mo >>= 1) {
    M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, mo));
  }

  float w0 = (ml0.y > 0.0f) ? (qsa_fast_exp2(ml0.x - M) * ml0.y) : 0.0f;
  float w1 = 0.0f, w2 = 0.0f;
  if (active_splits > 32) {
    if (ml1.y > 0.0f) w1 = qsa_fast_exp2(ml1.x - M) * ml1.y;
    if (ml2.y > 0.0f) w2 = qsa_fast_exp2(ml2.x - M) * ml2.y;
  }
  float den = w0 + w1 + w2;
#pragma unroll
  for (int32_t mo = 16; mo > 0; mo >>= 1) {
    den += __shfl_xor_sync(0xffffffffu, den, mo);
  }
  const float inv_den = (den > 0.0f) ? (1.0f / fmaxf(den, 1.0e-24f)) : 0.0f;
  w0 *= inv_den;
  w1 *= inv_den;
  w2 *= inv_den;

  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  auto accum_u2 = [&](uint2 u, float w) {
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
    acc.x = fmaf(w, f0.x, acc.x);
    acc.y = fmaf(w, f0.y, acc.y);
    acc.z = fmaf(w, f1.x, acc.z);
    acc.w = fmaf(w, f1.y, acc.w);
  };
  auto accum_chunk32 = [&](int32_t s_base, int32_t chunk_len, float my_w) {
    int32_t s = 0;
    for (; s + 3 < chunk_len; s += 4) {
      const int32_t sb = s_base + s;
      const uint2 u0 =
          df_ldcg_u2(reinterpret_cast<const uint2*>(base_ho + (sb + 0) * D));
      const uint2 u1 =
          df_ldcg_u2(reinterpret_cast<const uint2*>(base_ho + (sb + 1) * D));
      const uint2 u2 =
          df_ldcg_u2(reinterpret_cast<const uint2*>(base_ho + (sb + 2) * D));
      const uint2 u3 =
          df_ldcg_u2(reinterpret_cast<const uint2*>(base_ho + (sb + 3) * D));
      accum_u2(u0, __shfl_sync(0xffffffffu, my_w, s + 0));
      accum_u2(u1, __shfl_sync(0xffffffffu, my_w, s + 1));
      accum_u2(u2, __shfl_sync(0xffffffffu, my_w, s + 2));
      accum_u2(u3, __shfl_sync(0xffffffffu, my_w, s + 3));
    }
    for (; s < chunk_len; ++s) {
      const uint2 u0 =
          df_ldcg_u2(reinterpret_cast<const uint2*>(base_ho + (s_base + s) * D));
      accum_u2(u0, __shfl_sync(0xffffffffu, my_w, s));
    }
  };

  accum_chunk32(0, min(active_splits, 32), w0);
  if (active_splits > 32) {
    accum_chunk32(32, min(active_splits - 32, 32), w1);
    if (active_splits > 64) {
      accum_chunk32(64, active_splits - 64, w2);
    }
  }

  const half2 h01 = __floats2half2_rn(acc.x, acc.y);
  const half2 h23 = __floats2half2_rn(acc.z, acc.w);
  uint2 u;
  u.x = *reinterpret_cast<const uint32_t*>(&h01);
  u.y = *reinterpret_cast<const uint32_t*>(&h23);
  *reinterpret_cast<uint2*>(a.out + static_cast<int64_t>(req * 8 + row) * a.so_tok +
                            static_cast<int64_t>(qh) * a.so_head + c4) = u;
}

// 1-Q-head-per-CTA 4-warp (128-thread, 20.6 KiB SMEM -> 4 CTAs/SM!) kernel for
// C=1..2 DFlash2 paged GQA: each warp independently processes its own 16-key
// tile with ZERO cross-warp barriers inside the K/V loop (~9-11 us vs 38.5 us).
__global__ __launch_bounds__(128, 4) void dflash2_paged_gqa_m8_h1_kt16_w4_kernel(
    DfPagedGqaM8Args a) {
  constexpr int32_t D = kDfGqaDim;
  constexpr int32_t KT = kDfGqaTileK;
  constexpr int32_t SLD = kDfGqaSmemLd;
  constexpr int32_t kWarps = 4;

  const int32_t qh = static_cast<int32_t>(blockIdx.x);
  const int32_t split = static_cast<int32_t>(blockIdx.y);
  const int32_t req = static_cast<int32_t>(blockIdx.z);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t actual_N = __ldg(a.seq_lens + req);
  const int32_t causal_q_offset = max(actual_N - 8, 0);
  const int32_t win_lo =
      (a.window_left >= 0) ? max(0, causal_q_offset - a.window_left) : 0;
  int32_t hi7 = actual_N - 1;
  if (a.is_causal) hi7 = min(hi7, causal_q_offset + 7);
  const int32_t win_hi_excl = (actual_N > 0) ? (hi7 + 1) : 0;

  if (win_hi_excl <= win_lo) {
    if (split == 0) {
      const int32_t qr = tid >> 4;
      const int32_t qc = (tid & 15) << 3;
      *reinterpret_cast<uint4*>(a.out +
                                static_cast<int64_t>(req * 8 + qr) * a.so_tok +
                                static_cast<int64_t>(qh) * a.so_head + qc) =
          make_uint4(0u, 0u, 0u, 0u);
    }
    return;
  }

  const bool fast_p16plus = (a.page_shift >= 4);
  const int32_t k_start = fast_p16plus ? (win_lo & ~15) : win_lo;
  const int32_t n_tiles = ((win_hi_excl - k_start) + KT - 1) >> 4;
  const int32_t active_splits =
      min(a.S, max(1, (n_tiles + kWarps - 1) / kWarps));
  if (split >= active_splits) return;

  const int32_t cta_t0 = (split * n_tiles) / active_splits;
  const int32_t cta_t1 = ((split + 1) * n_tiles) / active_splits;
  const int32_t cta_nt = cta_t1 - cta_t0;

  // 20.6 KiB static SMEM -> 4 CTAs/SM on V100!
  __shared__ __align__(16) union {
    struct {
      __half qs[8][SLD];          // 2,176 B
      __half kvs[kWarps][KT][SLD];  // 17,408 B
      __half ps[kWarps][8][KT];   // 1,024 B
    } loop;
    __half s_oh[kWarps][8][SLD];  // 8,704 B
  } smem;
  __shared__ __align__(16) float2 s_ml[kWarps][8];
  __shared__ bool s_is_last;

  {
    const int32_t qr = tid >> 4;
    const int32_t qc = (tid & 15) << 3;
    *reinterpret_cast<uint4*>(&smem.loop.qs[qr][qc]) = __ldg(
        reinterpret_cast<const uint4*>(
            a.q + static_cast<int64_t>(req * 8 + qr) * a.sq_tok +
            static_cast<int64_t>(qh) * a.sq_head + qc));
  }
  __syncthreads();

  const int32_t kvh = qh / a.G;
  const int32_t* bt = a.block_table + static_cast<int64_t>(req) * a.bt_stride;
  const __half* kc_h = a.kc + static_cast<int64_t>(kvh) * a.sk_head;
  const __half* vc_h = a.vc + static_cast<int64_t>(kvh) * a.sv_head;

  const int32_t ld_r0 = lane >> 4;        // 0..1
  const int32_t ld_c8 = (lane & 15) << 3;  // 0..120

  const int32_t quad = (lane >> 2) & 3;
  const int32_t in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int32_t r_even = ((lane & 16) >> 2) + (lane & 1);
  const int32_t r_odd = r_even + 2;
  const int32_t d_half = (quad >> 1) * 64;
  const int32_t k_sub = (quad & 1) * 8 + in_quad;
  const int32_t v_k_sub = lane & 3;
  const int32_t v_col_sub = quad * 8 + ((lane & 16) >> 2);
  const float scale_log2e = a.scale * 1.4426950408889634074f;
  const int32_t c_base = (quad & 1) * 8 + (lane & 2);

  auto load_kv_tile_warp = [&](const __half* cache_h, int64_t s_blk,
                               int64_t s_tok, int32_t kb, int32_t k_tile_end,
                               int32_t page_fast, int32_t off_fast) {
    if (fast_p16plus) {
      const __half* base =
          (page_fast >= 0)
              ? (cache_h + static_cast<int64_t>(page_fast) * s_blk +
                 static_cast<int64_t>(off_fast + ld_r0) * s_tok + ld_c8)
              : nullptr;
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (base != nullptr && kb + i * 2 + ld_r0 < k_tile_end) {
          v = __ldcs(reinterpret_cast<const uint4*>(base + (i * 2) * s_tok));
        }
        *reinterpret_cast<uint4*>(&smem.loop.kvs[warp][i * 2 + ld_r0][ld_c8]) =
            v;
      }
    } else {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        const int32_t key = kb + i * 2 + ld_r0;
        if (key < k_tile_end) {
          const int32_t blk =
              (a.page_shift >= 0) ? (key >> a.page_shift) : (key / a.page_size);
          const int32_t off = (a.page_shift >= 0) ? (key & a.page_mask)
                                                  : (key - blk * a.page_size);
          if (blk >= 0 && blk < a.bt_cols) {
            const int32_t p = __ldg(bt + blk);
            if (p >= 0) {
              v = __ldcs(reinterpret_cast<const uint4*>(
                  cache_h + static_cast<int64_t>(p) * s_blk + off * s_tok +
                  ld_c8));
            }
          }
        }
        *reinterpret_cast<uint4*>(&smem.loop.kvs[warp][i * 2 + ld_r0][ld_c8]) =
            v;
      }
    }
  };

  float m_e = -1.0e30f, l_e = 0.0f, m_o = -1.0e30f, l_o = 0.0f;
  float o_acc[4][8] = {};
  bool first_tile = true;

  for (int32_t wt = warp; wt < cta_nt; wt += kWarps) {
    const int32_t kb = k_start + ((cta_t0 + wt) << 4);
    const int32_t k_tile_end = min(win_hi_excl, kb + KT);
    int32_t page_fast = -1, off_fast = 0;
    if (fast_p16plus) {
      const int32_t blk = kb >> a.page_shift;
      if (blk >= 0 && blk < a.bt_cols) {
        const int32_t p = __ldg(bt + blk);
        if (p >= 0) {
          page_fast = p;
          off_fast = kb & a.page_mask;
        }
      }
    }

    load_kv_tile_warp(kc_h, a.sk_block, a.sk_tok, kb, k_tile_end, page_fast,
                      off_fast);
    __syncwarp();

    uint32_t ok_mask = 0u;
    {
      const int32_t qp_e = causal_q_offset + r_even;
      const int32_t lo_e =
          (a.window_left >= 0) ? max(0, qp_e - a.window_left) : 0;
      const int32_t hi_e =
          a.is_causal ? min(actual_N - 1, qp_e) : (actual_N - 1);
      const int32_t qp_o = causal_q_offset + r_odd;
      const int32_t lo_o =
          (a.window_left >= 0) ? max(0, qp_o - a.window_left) : 0;
      const int32_t hi_o =
          a.is_causal ? min(actual_N - 1, qp_o) : (actual_N - 1);
      const int32_t c0 = kb + c_base;
      if (c0 + 0 >= lo_e && c0 + 0 <= hi_e) ok_mask |= 1u;
      if (c0 + 1 >= lo_e && c0 + 1 <= hi_e) ok_mask |= 2u;
      if (c0 + 4 >= lo_e && c0 + 4 <= hi_e) ok_mask |= 4u;
      if (c0 + 5 >= lo_e && c0 + 5 <= hi_e) ok_mask |= 8u;
      if (c0 + 0 >= lo_o && c0 + 0 <= hi_o) ok_mask |= 16u;
      if (c0 + 1 >= lo_o && c0 + 1 <= hi_o) ok_mask |= 32u;
      if (c0 + 4 >= lo_o && c0 + 4 <= hi_o) ok_mask |= 64u;
      if (c0 + 5 >= lo_o && c0 + 5 <= hi_o) ok_mask |= 128u;
    }

    float s_acc[8] = {};
#pragma unroll 1
    for (int32_t g = 0; g < 8; ++g) {
      const uint4 kv = *reinterpret_cast<const uint4*>(
          &smem.loop.kvs[warp][k_sub][d_half + g * 8]);
      const uint4 qv = *reinterpret_cast<const uint4*>(
          &smem.loop.qs[in_quad][d_half + g * 8]);
      qsa_mma_m8n8k4_rc(s_acc, qv.x, qv.y, kv.x, kv.y);
      qsa_mma_m8n8k4_rc(s_acc, qv.z, qv.w, kv.z, kv.w);
    }
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      s_acc[i] += __shfl_xor_sync(0xffffffffu, s_acc[i], 8);
    }

    const float se0 = (ok_mask & 1u) ? (s_acc[0] * scale_log2e) : -1.0e30f;
    const float se1 = (ok_mask & 2u) ? (s_acc[1] * scale_log2e) : -1.0e30f;
    const float se2 = (ok_mask & 4u) ? (s_acc[4] * scale_log2e) : -1.0e30f;
    const float se3 = (ok_mask & 8u) ? (s_acc[5] * scale_log2e) : -1.0e30f;
    float mx_e = fmaxf(fmaxf(se0, se1), fmaxf(se2, se3));
    mx_e = fmaxf(mx_e, __shfl_xor_sync(0xffffffffu, mx_e, 2));
    mx_e = fmaxf(mx_e, __shfl_xor_sync(0xffffffffu, mx_e, 4));
    const float me_old = m_e;
    mx_e = fmaxf(me_old, mx_e);
    const float pe0 = (ok_mask & 1u) ? qsa_fast_exp2(se0 - mx_e) : 0.0f;
    const float pe1 = (ok_mask & 2u) ? qsa_fast_exp2(se1 - mx_e) : 0.0f;
    const float pe2 = (ok_mask & 4u) ? qsa_fast_exp2(se2 - mx_e) : 0.0f;
    const float pe3 = (ok_mask & 8u) ? qsa_fast_exp2(se3 - mx_e) : 0.0f;
    float sp_e = (pe0 + pe1) + (pe2 + pe3);
    sp_e += __shfl_xor_sync(0xffffffffu, sp_e, 2);
    sp_e += __shfl_xor_sync(0xffffffffu, sp_e, 4);
    const float alpha_e =
        (me_old <= -1.0e29f) ? 0.0f : qsa_fast_exp2(me_old - mx_e);
    l_e = l_e * alpha_e + sp_e;
    m_e = mx_e;

    const float so0 = (ok_mask & 16u) ? (s_acc[2] * scale_log2e) : -1.0e30f;
    const float so1 = (ok_mask & 32u) ? (s_acc[3] * scale_log2e) : -1.0e30f;
    const float so2 = (ok_mask & 64u) ? (s_acc[6] * scale_log2e) : -1.0e30f;
    const float so3 = (ok_mask & 128u) ? (s_acc[7] * scale_log2e) : -1.0e30f;
    float mx_o = fmaxf(fmaxf(so0, so1), fmaxf(so2, so3));
    mx_o = fmaxf(mx_o, __shfl_xor_sync(0xffffffffu, mx_o, 2));
    mx_o = fmaxf(mx_o, __shfl_xor_sync(0xffffffffu, mx_o, 4));
    const float mo_old = m_o;
    mx_o = fmaxf(mo_old, mx_o);
    const float po0 = (ok_mask & 16u) ? qsa_fast_exp2(so0 - mx_o) : 0.0f;
    const float po1 = (ok_mask & 32u) ? qsa_fast_exp2(so1 - mx_o) : 0.0f;
    const float po2 = (ok_mask & 64u) ? qsa_fast_exp2(so2 - mx_o) : 0.0f;
    const float po3 = (ok_mask & 128u) ? qsa_fast_exp2(so3 - mx_o) : 0.0f;
    float sp_o = (po0 + po1) + (po2 + po3);
    sp_o += __shfl_xor_sync(0xffffffffu, sp_o, 2);
    sp_o += __shfl_xor_sync(0xffffffffu, sp_o, 4);
    const float alpha_o =
        (mo_old <= -1.0e29f) ? 0.0f : qsa_fast_exp2(mo_old - mx_o);
    l_o = l_o * alpha_o + sp_o;
    m_o = mx_o;

    if (quad < 2) {
      *reinterpret_cast<half2*>(&smem.loop.ps[warp][r_even][c_base]) =
          __floats2half2_rn(pe0, pe1);
      *reinterpret_cast<half2*>(&smem.loop.ps[warp][r_even][c_base + 4]) =
          __floats2half2_rn(pe2, pe3);
      *reinterpret_cast<half2*>(&smem.loop.ps[warp][r_odd][c_base]) =
          __floats2half2_rn(po0, po1);
      *reinterpret_cast<half2*>(&smem.loop.ps[warp][r_odd][c_base + 4]) =
          __floats2half2_rn(po2, po3);
    }
    if (!first_tile) {
#pragma unroll
      for (int32_t t = 0; t < 4; ++t) {
        o_acc[t][0] *= alpha_e;
        o_acc[t][1] *= alpha_e;
        o_acc[t][4] *= alpha_e;
        o_acc[t][5] *= alpha_e;
        o_acc[t][2] *= alpha_o;
        o_acc[t][3] *= alpha_o;
        o_acc[t][6] *= alpha_o;
        o_acc[t][7] *= alpha_o;
      }
    }
    first_tile = false;

    __syncwarp();
    load_kv_tile_warp(vc_h, a.sv_block, a.sv_tok, kb, k_tile_end, page_fast,
                      off_fast);
    __syncwarp();

#pragma unroll 1
    for (int32_t ks_sub = 0; ks_sub < KT; ks_sub += 4) {
      const int32_t vr = ks_sub + v_k_sub;
      const uint2 pa =
          *reinterpret_cast<const uint2*>(&smem.loop.ps[warp][in_quad][ks_sub]);
#pragma unroll
      for (int32_t db = 0; db < 4; ++db) {
        const uint2 vv = *reinterpret_cast<const uint2*>(
            &smem.loop.kvs[warp][vr][v_col_sub + db * 32]);
        qsa_mma_m8n8k4_rr(o_acc[db], pa.x, pa.y, vv.x, vv.y);
      }
    }
  }
  __syncthreads();

  if (quad == 0 && (lane & 2) == 0) {
    s_ml[warp][r_even] = make_float2(m_e, l_e);
    s_ml[warp][r_odd] = make_float2(m_o, l_o);
  }
  {
    const float inv_e = (l_e > 0.0f) ? (1.0f / fmaxf(l_e, 1.0e-24f)) : 0.0f;
    const float inv_o = (l_o > 0.0f) ? (1.0f / fmaxf(l_o, 1.0e-24f)) : 0.0f;
    const int32_t c_col = quad * 8 + (lane & 2);
#pragma unroll
    for (int32_t t = 0; t < 4; ++t) {
      const int32_t cc = t * 32 + c_col;
      *reinterpret_cast<half2*>(&smem.s_oh[warp][r_even][cc + 0]) =
          __floats2half2_rn(o_acc[t][0] * inv_e, o_acc[t][1] * inv_e);
      *reinterpret_cast<half2*>(&smem.s_oh[warp][r_even][cc + 4]) =
          __floats2half2_rn(o_acc[t][4] * inv_e, o_acc[t][5] * inv_e);
      *reinterpret_cast<half2*>(&smem.s_oh[warp][r_odd][cc + 0]) =
          __floats2half2_rn(o_acc[t][2] * inv_o, o_acc[t][3] * inv_o);
      *reinterpret_cast<half2*>(&smem.s_oh[warp][r_odd][cc + 4]) =
          __floats2half2_rn(o_acc[t][6] * inv_o, o_acc[t][7] * inv_o);
    }
  }
  __syncthreads();

  const int32_t active_wps = min(kWarps, cta_nt);
  const int32_t group_idx = req * a.Hq + qh;
  const int32_t c4 = lane << 2;

#pragma unroll
  for (int32_t sub = 0; sub < 2; ++sub) {
    const int32_t row = warp * 2 + sub;
    const float2 wml =
        (lane < active_wps) ? s_ml[lane][row] : make_float2(-1.0e30f, 0.0f);
    float M_cta = (wml.y > 0.0f) ? wml.x : -1.0e30f;
#pragma unroll
    for (int32_t mo = 2; mo > 0; mo >>= 1) {
      M_cta = fmaxf(M_cta, __shfl_xor_sync(0xffffffffu, M_cta, mo));
    }
    const float wl =
        (wml.y > 0.0f) ? (qsa_fast_exp2(wml.x - M_cta) * wml.y) : 0.0f;
    float L_cta = wl;
#pragma unroll
    for (int32_t mo = 2; mo > 0; mo >>= 1) {
      L_cta += __shfl_xor_sync(0xffffffffu, L_cta, mo);
    }
    M_cta = __shfl_sync(0xffffffffu, M_cta, 0);
    L_cta = __shfl_sync(0xffffffffu, L_cta, 0);
    const float w_sc_lane =
        wl * ((L_cta > 0.0f) ? (1.0f / fmaxf(L_cta, 1.0e-24f)) : 0.0f);

    float4 cta_v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int32_t w = 0; w < active_wps; ++w) {
      const float sc = __shfl_sync(0xffffffffu, w_sc_lane, w);
      const uint2 u2 = *reinterpret_cast<const uint2*>(&smem.s_oh[w][row][c4]);
      const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u2.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u2.y));
      cta_v.x = fmaf(sc, f0.x, cta_v.x);
      cta_v.y = fmaf(sc, f0.y, cta_v.y);
      cta_v.z = fmaf(sc, f1.x, cta_v.z);
      cta_v.w = fmaf(sc, f1.y, cta_v.w);
    }

    const half2 mh0 = __floats2half2_rn(cta_v.x, cta_v.y);
    const half2 mh1 = __floats2half2_rn(cta_v.z, cta_v.w);
    uint2 my_u2;
    my_u2.x = *reinterpret_cast<const uint32_t*>(&mh0);
    my_u2.y = *reinterpret_cast<const uint32_t*>(&mh1);
    if (active_splits == 1) {
      *reinterpret_cast<uint2*>(a.out +
                                static_cast<int64_t>(req * 8 + row) * a.so_tok +
                                static_cast<int64_t>(qh) * a.so_head + c4) =
          my_u2;
    } else {
      __half* wo_h =
          a.ws_o +
          ((static_cast<int64_t>(group_idx) * 8 + row) * a.S + split) * D;
      df_stcg_u2(reinterpret_cast<uint2*>(wo_h + c4), my_u2);
      if (lane == 0) {
        qd_stcg_f2(
            a.ws_ml + (static_cast<int64_t>(group_idx) * 8 + row) * a.S +
                split,
            make_float2(M_cta, L_cta));
      }
    }
  }

  if (active_splits == 1) return;
  __threadfence();
  __syncthreads();

  if (tid == 0) {
    const unsigned prev =
        df_atomic_add_acq_rel_gpu(&g_dflash2_gqa_h1_done[group_idx], 1u);
    const bool last = (prev == static_cast<unsigned>(active_splits - 1));
    s_is_last = last;
    if (last) {
      asm volatile("st.global.cg.u32 [%0], 0;"
                   :
                   : "l"(&g_dflash2_gqa_h1_done[group_idx])
                   : "memory");
    }
  }
  __syncthreads();
  if (!s_is_last) return;
  __threadfence();

  df_merge_splits_row(a, req, qh, group_idx, warp * 2 + 0, active_splits, lane);
  df_merge_splits_row(a, req, qh, group_idx, warp * 2 + 1, active_splits, lane);
}

__global__ __launch_bounds__(256, 2) void dflash2_paged_gqa_m8_g4_kt16_w8_kernel(
    DfPagedGqaM8Args a) {
  constexpr int32_t D = kDfGqaDim;
  constexpr int32_t KT = kDfGqaTileK;
  constexpr int32_t SLD = kDfGqaSmemLd;
  constexpr int32_t WarpPairs = 4;

  const int32_t qgrp = static_cast<int32_t>(blockIdx.x);
  const int32_t qh_base = qgrp << 2;
  const int32_t split = static_cast<int32_t>(blockIdx.y);
  const int32_t req = static_cast<int32_t>(blockIdx.z);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t actual_N = __ldg(a.seq_lens + req);
  const int32_t causal_q_offset = max(actual_N - 8, 0);
  const int32_t win_lo =
      (a.window_left >= 0) ? max(0, causal_q_offset - a.window_left) : 0;
  int32_t hi7 = actual_N - 1;
  if (a.is_causal) hi7 = min(hi7, causal_q_offset + 7);
  const int32_t win_hi_excl = (actual_N > 0) ? (hi7 + 1) : 0;

  if (win_hi_excl <= win_lo) {
    if (split == 0) {
#pragma unroll
      for (int32_t u = 0; u < 2; ++u) {
        const int32_t idx = tid + u * 256;
        const int32_t qr32 = idx >> 4;
        const int32_t qh_loc = qr32 >> 3;
        const int32_t r = qr32 & 7;
        const int32_t c8 = (idx & 15) << 3;
        *reinterpret_cast<uint4*>(a.out +
                                  static_cast<int64_t>(req * 8 + r) * a.so_tok +
                                  static_cast<int64_t>(qh_base + qh_loc) *
                                      a.so_head +
                                  c8) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    return;
  }

  const bool fast_p16plus = (a.page_shift >= 4);
  const int32_t k_start = fast_p16plus ? (win_lo & ~15) : win_lo;
  const int32_t n_tiles = ((win_hi_excl - k_start) + KT - 1) >> 4;
  const int32_t active_splits =
      min(a.S, max(1, (n_tiles + WarpPairs - 1) / WarpPairs));
  if (split >= active_splits) return;

  const int32_t cta_t0 = (split * n_tiles) / active_splits;
  const int32_t cta_t1 = ((split + 1) * n_tiles) / active_splits;
  const int32_t cta_nt = cta_t1 - cta_t0;

  // 31.2 KiB total SMEM/CTA -> 62.5 KiB for 2 CTAs/SM.
  __shared__ __align__(16) union {
    struct {
      __half qs[4][8][SLD];
      __half kvs[WarpPairs][KT][SLD];
      __half ps[8][2][8][KT];
    } loop;
    __half s_oh[WarpPairs][16][SLD];
  } smem;
  __shared__ __align__(16) float2 s_ml[WarpPairs][32];
  __shared__ bool s_is_last;

#pragma unroll
  for (int32_t u = 0; u < 2; ++u) {
    const int32_t idx = tid + u * 256;
    const int32_t qr32 = idx >> 4;
    const int32_t qh_loc = qr32 >> 3;
    const int32_t qr = qr32 & 7;
    const int32_t qc = (idx & 15) << 3;
    *reinterpret_cast<uint4*>(&smem.loop.qs[qh_loc][qr][qc]) = __ldg(
        reinterpret_cast<const uint4*>(
            a.q + static_cast<int64_t>(req * 8 + qr) * a.sq_tok +
            static_cast<int64_t>(qh_base + qh_loc) * a.sq_head + qc));
  }
  __syncthreads();

  const int32_t kvh = qh_base / a.G;
  const int32_t* bt = a.block_table + static_cast<int64_t>(req) * a.bt_stride;
  const __half* kc_h = a.kc + static_cast<int64_t>(kvh) * a.sk_head;
  const __half* vc_h = a.vc + static_cast<int64_t>(kvh) * a.sv_head;

  const int32_t wp = warp >> 1;
  const int32_t h_pair = warp & 1;
  const int32_t qh_lo = h_pair << 1;
  const int32_t pair_tid = tid & 63;
  const int32_t ld_r0 = pair_tid >> 4;
  const int32_t ld_c8 = (pair_tid & 15) << 3;

  const int32_t quad = (lane >> 2) & 3;
  const int32_t in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int32_t r_even = ((lane & 16) >> 2) + (lane & 1);
  const int32_t r_odd = r_even + 2;
  const int32_t d_half = (quad >> 1) * 64;
  const int32_t k_sub = (quad & 1) * 8 + in_quad;
  const int32_t v_k_sub = lane & 3;
  const int32_t v_col_sub = quad * 8 + ((lane & 16) >> 2);
  const float scale_log2e = a.scale * 1.4426950408889634074f;

  const int32_t c_base = (quad & 1) * 8 + (lane & 2);

  auto load_kv_tile_to_smem = [&](const __half* cache_h, int64_t s_blk,
                                  int64_t s_tok, int32_t kb, int32_t k_tile_end,
                                  int32_t page_fast, int32_t off_fast) {
    if (fast_p16plus) {
      const __half* base =
          (page_fast >= 0)
              ? (cache_h + static_cast<int64_t>(page_fast) * s_blk +
                 static_cast<int64_t>(off_fast + ld_r0) * s_tok + ld_c8)
              : nullptr;
#pragma unroll
      for (int32_t i = 0; i < 4; ++i) {
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (base != nullptr && kb + i * 4 + ld_r0 < k_tile_end) {
          v = __ldg(reinterpret_cast<const uint4*>(base + (i * 4) * s_tok));
        }
        *reinterpret_cast<uint4*>(&smem.loop.kvs[wp][i * 4 + ld_r0][ld_c8]) = v;
      }
    } else {
#pragma unroll
      for (int32_t i = 0; i < 4; ++i) {
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        const int32_t key = kb + i * 4 + ld_r0;
        if (key < k_tile_end) {
          const int32_t blk =
              (a.page_shift >= 0) ? (key >> a.page_shift) : (key / a.page_size);
          const int32_t off = (a.page_shift >= 0) ? (key & a.page_mask)
                                                  : (key - blk * a.page_size);
          if (blk >= 0 && blk < a.bt_cols) {
            const int32_t p = __ldg(bt + blk);
            if (p >= 0) {
              v = __ldg(reinterpret_cast<const uint4*>(
                  cache_h + static_cast<int64_t>(p) * s_blk + off * s_tok +
                  ld_c8));
            }
          }
        }
        *reinterpret_cast<uint4*>(&smem.loop.kvs[wp][i * 4 + ld_r0][ld_c8]) = v;
      }
    }
  };

  float m_e0 = -1.0e30f, l_e0 = 0.0f, m_o0 = -1.0e30f, l_o0 = 0.0f;
  float m_e1 = -1.0e30f, l_e1 = 0.0f, m_o1 = -1.0e30f, l_o1 = 0.0f;
  float o_acc[2][4][8] = {};
  bool first_tile = true;

  for (int32_t wt = wp; wt < cta_nt; wt += WarpPairs) {
    const int32_t kb = k_start + ((cta_t0 + wt) << 4);
    const int32_t k_tile_end = min(win_hi_excl, kb + KT);
    int32_t page_fast = -1, off_fast = 0;
    if (fast_p16plus) {
      const int32_t blk = kb >> a.page_shift;
      if (blk >= 0 && blk < a.bt_cols) {
        const int32_t p = __ldg(bt + blk);
        if (p >= 0) {
          page_fast = p;
          off_fast = kb & a.page_mask;
        }
      }
    }

    load_kv_tile_to_smem(kc_h, a.sk_block, a.sk_tok, kb, k_tile_end, page_fast,
                         off_fast);
    df_bar_sync_wp64(wp);

    uint32_t ok_mask = 0u;
    {
      const int32_t qp_e = causal_q_offset + r_even;
      const int32_t lo_e =
          (a.window_left >= 0) ? max(0, qp_e - a.window_left) : 0;
      const int32_t hi_e = a.is_causal ? min(actual_N - 1, qp_e) : (actual_N - 1);
      const int32_t qp_o = causal_q_offset + r_odd;
      const int32_t lo_o =
          (a.window_left >= 0) ? max(0, qp_o - a.window_left) : 0;
      const int32_t hi_o = a.is_causal ? min(actual_N - 1, qp_o) : (actual_N - 1);
      const int32_t c0 = kb + c_base;
      if (c0 + 0 >= lo_e && c0 + 0 <= hi_e) ok_mask |= 1u;
      if (c0 + 1 >= lo_e && c0 + 1 <= hi_e) ok_mask |= 2u;
      if (c0 + 4 >= lo_e && c0 + 4 <= hi_e) ok_mask |= 4u;
      if (c0 + 5 >= lo_e && c0 + 5 <= hi_e) ok_mask |= 8u;
      if (c0 + 0 >= lo_o && c0 + 0 <= hi_o) ok_mask |= 16u;
      if (c0 + 1 >= lo_o && c0 + 1 <= hi_o) ok_mask |= 32u;
      if (c0 + 4 >= lo_o && c0 + 4 <= hi_o) ok_mask |= 64u;
      if (c0 + 5 >= lo_o && c0 + 5 <= hi_o) ok_mask |= 128u;
    }

    auto qk_softmax_head = [&](int32_t qh_idx, int32_t ps_idx, float& me,
                               float& le, float& mo, float& lo,
                               float (&oa)[4][8]) {
      float s_acc[8] = {};
#pragma unroll 1
      for (int32_t g = 0; g < 8; ++g) {
        const uint4 kv = *reinterpret_cast<const uint4*>(
            &smem.loop.kvs[wp][k_sub][d_half + g * 8]);
        const uint4 qv = *reinterpret_cast<const uint4*>(
            &smem.loop.qs[qh_idx][in_quad][d_half + g * 8]);
        qsa_mma_m8n8k4_rc(s_acc, qv.x, qv.y, kv.x, kv.y);
        qsa_mma_m8n8k4_rc(s_acc, qv.z, qv.w, kv.z, kv.w);
      }
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        s_acc[i] += __shfl_xor_sync(0xffffffffu, s_acc[i], 8);
      }

      const float se0 = (ok_mask & 1u) ? (s_acc[0] * scale_log2e) : -1.0e30f;
      const float se1 = (ok_mask & 2u) ? (s_acc[1] * scale_log2e) : -1.0e30f;
      const float se2 = (ok_mask & 4u) ? (s_acc[4] * scale_log2e) : -1.0e30f;
      const float se3 = (ok_mask & 8u) ? (s_acc[5] * scale_log2e) : -1.0e30f;
      float mx_e = fmaxf(fmaxf(se0, se1), fmaxf(se2, se3));
      mx_e = fmaxf(mx_e, __shfl_xor_sync(0xffffffffu, mx_e, 2));
      mx_e = fmaxf(mx_e, __shfl_xor_sync(0xffffffffu, mx_e, 4));
      const float me_old = me;
      mx_e = fmaxf(me_old, mx_e);
      const float pe0 = (ok_mask & 1u) ? qsa_fast_exp2(se0 - mx_e) : 0.0f;
      const float pe1 = (ok_mask & 2u) ? qsa_fast_exp2(se1 - mx_e) : 0.0f;
      const float pe2 = (ok_mask & 4u) ? qsa_fast_exp2(se2 - mx_e) : 0.0f;
      const float pe3 = (ok_mask & 8u) ? qsa_fast_exp2(se3 - mx_e) : 0.0f;
      float sp_e = (pe0 + pe1) + (pe2 + pe3);
      sp_e += __shfl_xor_sync(0xffffffffu, sp_e, 2);
      sp_e += __shfl_xor_sync(0xffffffffu, sp_e, 4);
      const float alpha_e =
          (me_old <= -1.0e29f) ? 0.0f : qsa_fast_exp2(me_old - mx_e);
      le = le * alpha_e + sp_e;
      me = mx_e;

      const float so0 = (ok_mask & 16u) ? (s_acc[2] * scale_log2e) : -1.0e30f;
      const float so1 = (ok_mask & 32u) ? (s_acc[3] * scale_log2e) : -1.0e30f;
      const float so2 = (ok_mask & 64u) ? (s_acc[6] * scale_log2e) : -1.0e30f;
      const float so3 = (ok_mask & 128u) ? (s_acc[7] * scale_log2e) : -1.0e30f;
      float mx_o = fmaxf(fmaxf(so0, so1), fmaxf(so2, so3));
      mx_o = fmaxf(mx_o, __shfl_xor_sync(0xffffffffu, mx_o, 2));
      mx_o = fmaxf(mx_o, __shfl_xor_sync(0xffffffffu, mx_o, 4));
      const float mo_old = mo;
      mx_o = fmaxf(mo_old, mx_o);
      const float po0 = (ok_mask & 16u) ? qsa_fast_exp2(so0 - mx_o) : 0.0f;
      const float po1 = (ok_mask & 32u) ? qsa_fast_exp2(so1 - mx_o) : 0.0f;
      const float po2 = (ok_mask & 64u) ? qsa_fast_exp2(so2 - mx_o) : 0.0f;
      const float po3 = (ok_mask & 128u) ? qsa_fast_exp2(so3 - mx_o) : 0.0f;
      float sp_o = (po0 + po1) + (po2 + po3);
      sp_o += __shfl_xor_sync(0xffffffffu, sp_o, 2);
      sp_o += __shfl_xor_sync(0xffffffffu, sp_o, 4);
      const float alpha_o =
          (mo_old <= -1.0e29f) ? 0.0f : qsa_fast_exp2(mo_old - mx_o);
      lo = lo * alpha_o + sp_o;
      mo = mx_o;

      if (quad < 2) {
        *reinterpret_cast<half2*>(&smem.loop.ps[warp][ps_idx][r_even][c_base]) =
            __floats2half2_rn(pe0, pe1);
        *reinterpret_cast<half2*>(
            &smem.loop.ps[warp][ps_idx][r_even][c_base + 4]) =
            __floats2half2_rn(pe2, pe3);
        *reinterpret_cast<half2*>(&smem.loop.ps[warp][ps_idx][r_odd][c_base]) =
            __floats2half2_rn(po0, po1);
        *reinterpret_cast<half2*>(
            &smem.loop.ps[warp][ps_idx][r_odd][c_base + 4]) =
            __floats2half2_rn(po2, po3);
      }
      if (!first_tile) {
#pragma unroll
        for (int32_t t = 0; t < 4; ++t) {
          oa[t][0] *= alpha_e;
          oa[t][1] *= alpha_e;
          oa[t][4] *= alpha_e;
          oa[t][5] *= alpha_e;
          oa[t][2] *= alpha_o;
          oa[t][3] *= alpha_o;
          oa[t][6] *= alpha_o;
          oa[t][7] *= alpha_o;
        }
      }
    };

    qk_softmax_head(qh_lo + 0, 0, m_e0, l_e0, m_o0, l_o0, o_acc[0]);
    qk_softmax_head(qh_lo + 1, 1, m_e1, l_e1, m_o1, l_o1, o_acc[1]);
    first_tile = false;

    df_bar_sync_wp64(wp);
    load_kv_tile_to_smem(vc_h, a.sv_block, a.sv_tok, kb, k_tile_end, page_fast,
                         off_fast);
    df_bar_sync_wp64(wp);

#pragma unroll 1
    for (int32_t ks_sub = 0; ks_sub < KT; ks_sub += 4) {
      const int32_t vr = ks_sub + v_k_sub;
      const uint2 pa0 = *reinterpret_cast<const uint2*>(
          &smem.loop.ps[warp][0][in_quad][ks_sub]);
      const uint2 pa1 = *reinterpret_cast<const uint2*>(
          &smem.loop.ps[warp][1][in_quad][ks_sub]);
#pragma unroll
      for (int32_t db = 0; db < 4; ++db) {
        const uint2 vv = *reinterpret_cast<const uint2*>(
            &smem.loop.kvs[wp][vr][v_col_sub + db * 32]);
        qsa_mma_m8n8k4_rr(o_acc[0][db], pa0.x, pa0.y, vv.x, vv.y);
        qsa_mma_m8n8k4_rr(o_acc[1][db], pa1.x, pa1.y, vv.x, vv.y);
      }
    }

    if (wt + WarpPairs < cta_nt) {
      df_bar_sync_wp64(wp);
    }
  }
  __syncthreads();

  if (quad == 0 && (lane & 2) == 0) {
    s_ml[wp][(qh_lo + 0) * 8 + r_even] = make_float2(m_e0, l_e0);
    s_ml[wp][(qh_lo + 0) * 8 + r_odd] = make_float2(m_o0, l_o0);
    s_ml[wp][(qh_lo + 1) * 8 + r_even] = make_float2(m_e1, l_e1);
    s_ml[wp][(qh_lo + 1) * 8 + r_odd] = make_float2(m_o1, l_o1);
  }

  const int32_t active_wps = min(WarpPairs, cta_nt);
  const int32_t row = warp;
  const int32_t c4 = lane << 2;
  const int32_t c_col = quad * 8 + (lane & 2);
  auto store_norm_oh = [&](int32_t r_base, float le_h, float lo_h,
                           const float (&oa)[4][8]) {
    const float inv_e = (le_h > 0.0f) ? (1.0f / fmaxf(le_h, 1.0e-24f)) : 0.0f;
    const float inv_o = (lo_h > 0.0f) ? (1.0f / fmaxf(lo_h, 1.0e-24f)) : 0.0f;
#pragma unroll
    for (int32_t t = 0; t < 4; ++t) {
      const int32_t cc = t * 32 + c_col;
      *reinterpret_cast<half2*>(&smem.s_oh[wp][r_base + r_even][cc + 0]) =
          __floats2half2_rn(oa[t][0] * inv_e, oa[t][1] * inv_e);
      *reinterpret_cast<half2*>(&smem.s_oh[wp][r_base + r_even][cc + 4]) =
          __floats2half2_rn(oa[t][4] * inv_e, oa[t][5] * inv_e);
      *reinterpret_cast<half2*>(&smem.s_oh[wp][r_base + r_odd][cc + 0]) =
          __floats2half2_rn(oa[t][2] * inv_o, oa[t][3] * inv_o);
      *reinterpret_cast<half2*>(&smem.s_oh[wp][r_base + r_odd][cc + 4]) =
          __floats2half2_rn(oa[t][6] * inv_o, oa[t][7] * inv_o);
    }
  };

#pragma unroll
  for (int32_t hp = 0; hp < 2; ++hp) {
    if (h_pair == hp) {
      store_norm_oh(0, l_e0, l_o0, o_acc[0]);
      store_norm_oh(8, l_e1, l_o1, o_acc[1]);
    }
    __syncthreads();

#pragma unroll
    for (int32_t sub = 0; sub < 2; ++sub) {
      const int32_t qh_loc = hp * 2 + sub;
      const int32_t qh = qh_base + qh_loc;
      const int32_t group_idx = req * a.Hq + qh;
      const int32_t r16 = sub * 8 + row;
      const float2 wml = (lane < active_wps) ? s_ml[lane][qh_loc * 8 + row]
                                             : make_float2(-1.0e30f, 0.0f);
      float M_cta = (wml.y > 0.0f) ? wml.x : -1.0e30f;
#pragma unroll
      for (int32_t mo = 2; mo > 0; mo >>= 1) {
        M_cta = fmaxf(M_cta, __shfl_xor_sync(0xffffffffu, M_cta, mo));
      }
      const float wl =
        (wml.y > 0.0f) ? (qsa_fast_exp2(wml.x - M_cta) * wml.y) : 0.0f;
      float L_cta = wl;
#pragma unroll
      for (int32_t mo = 2; mo > 0; mo >>= 1) {
        L_cta += __shfl_xor_sync(0xffffffffu, L_cta, mo);
      }
      M_cta = __shfl_sync(0xffffffffu, M_cta, 0);
      L_cta = __shfl_sync(0xffffffffu, L_cta, 0);
      const float w_sc_lane =
          wl * ((L_cta > 0.0f) ? (1.0f / fmaxf(L_cta, 1.0e-24f)) : 0.0f);

      float4 cta_v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (int32_t w = 0; w < active_wps; ++w) {
        const float sc = __shfl_sync(0xffffffffu, w_sc_lane, w);
        const uint2 u2 =
            *reinterpret_cast<const uint2*>(&smem.s_oh[w][r16][c4]);
        const float2 f0 =
            __half22float2(*reinterpret_cast<const half2*>(&u2.x));
        const float2 f1 =
            __half22float2(*reinterpret_cast<const half2*>(&u2.y));
        cta_v.x = fmaf(sc, f0.x, cta_v.x);
        cta_v.y = fmaf(sc, f0.y, cta_v.y);
        cta_v.z = fmaf(sc, f1.x, cta_v.z);
        cta_v.w = fmaf(sc, f1.y, cta_v.w);
      }

      const half2 mh0 = __floats2half2_rn(cta_v.x, cta_v.y);
      const half2 mh1 = __floats2half2_rn(cta_v.z, cta_v.w);
      uint2 my_u2;
      my_u2.x = *reinterpret_cast<const uint32_t*>(&mh0);
      my_u2.y = *reinterpret_cast<const uint32_t*>(&mh1);
      if (active_splits == 1) {
        *reinterpret_cast<uint2*>(a.out +
                                  static_cast<int64_t>(req * 8 + row) * a.so_tok +
                                  static_cast<int64_t>(qh) * a.so_head + c4) =
            my_u2;
      } else {
        __half* wo_h =
            a.ws_o +
            ((static_cast<int64_t>(group_idx) * 8 + row) * a.S + split) * D;
        df_stcg_u2(reinterpret_cast<uint2*>(wo_h + c4), my_u2);
        if (lane == 0) {
          qd_stcg_f2(
              a.ws_ml + (static_cast<int64_t>(group_idx) * 8 + row) * a.S +
                  split,
              make_float2(M_cta, L_cta));
        }
      }
    }
    if (hp == 0) __syncthreads();
  }
  if (active_splits == 1) return;

  __threadfence();
  __syncthreads();
  const int32_t kv_group_idx = req * (a.Hq >> 2) + qgrp;
  if (tid == 0) {
    const unsigned prev =
        df_atomic_add_acq_rel_gpu(&g_dflash2_gqa_done[kv_group_idx], 1u);
    s_is_last = (prev == static_cast<unsigned>(active_splits - 1));
    if (s_is_last) {
      asm volatile("st.global.cg.u32 [%0], 0;"
                   :
                   : "l"(&g_dflash2_gqa_done[kv_group_idx])
                   : "memory");
    }
  }
  __syncthreads();
  if (!s_is_last) return;
  __threadfence();

#pragma unroll
  for (int32_t qh_loc = 0; qh_loc < 4; ++qh_loc) {
    const int32_t qh = qh_base + qh_loc;
    df_merge_splits_row(a, req, qh, req * a.Hq + qh, row, active_splits, lane);
  }
}


// ============================================================================
// 5. Fused 5-Layer DFlash2 Context K-Norm + NeoX RoPE + KV Cache Write
//    Replaces 5 separate `onecat_qk_norm_rope_kv_write` launches in MTP_SYNC
//    with 1 single launch (head_dim == 128, rotary_dim == 128, FP16 KV).
// ============================================================================

struct DFlash2CtxKv5LPod {
  const __half *kn0, *kn1, *kn2, *kn3, *kn4;
  __half *kc0, *kc1, *kc2, *kc3, *kc4;
  __half *vc0, *vc1, *vc2, *vc3, *vc4;
};

__global__ __launch_bounds__(128, 8) void dflash2_ctx_kv_norm_rope_write_5l_d128_kernel(
    const __half* __restrict__ ctx_kv_all, DFlash2CtxKv5LPod pod,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ slot_mapping, int32_t num_tokens,
    int32_t num_kv_heads, float rms_eps) {
  __shared__ float s_k[128];
  __shared__ float s_warp[4];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t lh = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);  // 0..127
  if (tok >= num_tokens) return;

  const int32_t layer = lh / num_kv_heads;
  const int32_t head = lh - layer * num_kv_heads;
  const int32_t slot = __ldg(slot_mapping + tok);
  if (slot < 0) return;

  const int32_t kv_dim = num_kv_heads * 128;
  const int64_t row_base =
      static_cast<int64_t>(tok) * (5 * 2 * kv_dim) +
      static_cast<int64_t>(layer) * (2 * kv_dim);
  const __half* k_src = ctx_kv_all + row_base + static_cast<int64_t>(head) * 128;
  const __half* v_src =
      ctx_kv_all + row_base + kv_dim + static_cast<int64_t>(head) * 128;

  const float val = __half2float(__ldg(k_src + tid));
  const __half v_val = __ldg(v_src + tid);
  s_k[tid] = val;

  const __half* knw = (layer == 0)
                          ? pod.kn0
                          : ((layer == 1)
                                 ? pod.kn1
                                 : ((layer == 2)
                                        ? pod.kn2
                                        : ((layer == 3) ? pod.kn3 : pod.kn4)));
  if (knw != nullptr) {
    float sq = val * val;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sq += __shfl_down_sync(0xffffffffu, sq, off);
    }
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (warp == 0) {
      float tot = (lane < 4) ? s_warp[lane] : 0.0f;
      tot += __shfl_down_sync(0xffffffffu, tot, 2);
      tot += __shfl_down_sync(0xffffffffu, tot, 1);
      if (lane == 0) s_warp[0] = rsqrtf(tot * (1.0f / 128.0f) + rms_eps);
    }
    __syncthreads();
    const float rstd = s_warp[0];
    s_k[tid] = val * rstd * __half2float(__ldg(knw + tid));
  }
  __syncthreads();

  if (tid < 64) {
    const int32_t pos = __ldg(positions + tok);
    const float* cs = cos_sin_cache + static_cast<int64_t>(pos) * 128;
    const float c = __ldg(cs + tid);
    const float s = __ldg(cs + 64 + tid);
    const float x1 = s_k[tid];
    const float x2 = s_k[tid + 64];
    s_k[tid] = fmaf(x1, c, -x2 * s);
    s_k[tid + 64] = fmaf(x2, c, x1 * s);
  }
  __syncthreads();

  __half* kc = (layer == 0)
                   ? pod.kc0
                   : ((layer == 1)
                          ? pod.kc1
                          : ((layer == 2) ? pod.kc2
                                          : ((layer == 3) ? pod.kc3 : pod.kc4)));
  __half* vc = (layer == 0)
                   ? pod.vc0
                   : ((layer == 1)
                          ? pod.vc1
                          : ((layer == 2) ? pod.vc2
                                          : ((layer == 3) ? pod.vc3 : pod.vc4)));
  const int64_t dst_off =
      (static_cast<int64_t>(slot) * num_kv_heads + head) * 128 + tid;
  kc[dst_off] = __float2half_rn(s_k[tid]);
  vc[dst_off] = v_val;
}

__global__ __launch_bounds__(128, 8) void
dflash2_ctx_kv_norm_rope_write_layer_d128_kernel(
    const __half* __restrict__ ctx_kv_all, const __half* __restrict__ knw,
    __half* __restrict__ kc, __half* __restrict__ vc,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ slot_mapping, int32_t layer, int32_t num_layers,
    int32_t num_tokens, int32_t num_kv_heads, float rms_eps) {
  __shared__ float s_k[128];
  __shared__ float s_warp[4];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t head = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);  // 0..127
  if (tok >= num_tokens || head >= num_kv_heads) return;

  const int32_t slot = __ldg(slot_mapping + tok);
  if (slot < 0) return;

  const int32_t kv_dim = num_kv_heads * 128;
  const int64_t row_base =
      static_cast<int64_t>(tok) * (static_cast<int64_t>(num_layers) * 2 * kv_dim) +
      static_cast<int64_t>(layer) * (2 * kv_dim);
  const __half* k_src = ctx_kv_all + row_base + static_cast<int64_t>(head) * 128;
  const __half* v_src =
      ctx_kv_all + row_base + kv_dim + static_cast<int64_t>(head) * 128;

  const float val = __half2float(__ldg(k_src + tid));
  const __half v_val = __ldg(v_src + tid);
  s_k[tid] = val;

  if (knw != nullptr) {
    float sq = val * val;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sq += __shfl_down_sync(0xffffffffu, sq, off);
    }
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (warp == 0) {
      float tot = (lane < 4) ? s_warp[lane] : 0.0f;
      tot += __shfl_down_sync(0xffffffffu, tot, 2);
      tot += __shfl_down_sync(0xffffffffu, tot, 1);
      if (lane == 0) s_warp[0] = rsqrtf(tot * (1.0f / 128.0f) + rms_eps);
    }
    __syncthreads();
    const float rstd = s_warp[0];
    s_k[tid] = val * rstd * __half2float(__ldg(knw + tid));
  }
  __syncthreads();

  if (tid < 64) {
    const int32_t pos = __ldg(positions + tok);
    const float* cs = cos_sin_cache + static_cast<int64_t>(pos) * 128;
    const float c = __ldg(cs + tid);
    const float s = __ldg(cs + 64 + tid);
    const float x1 = s_k[tid];
    const float x2 = s_k[tid + 64];
    s_k[tid] = fmaf(x1, c, -x2 * s);
    s_k[tid + 64] = fmaf(x2, c, x1 * s);
  }
  __syncthreads();

  const int64_t dst_off =
      (static_cast<int64_t>(slot) * num_kv_heads + head) * 128 + tid;
  kc[dst_off] = __float2half_rn(s_k[tid]);
  vc[dst_off] = v_val;
}

}  // namespace

// ============================================================================
// Public C ABI Exports
// ============================================================================

extern "C" {

OnecatStatus onecat_spec_paged_gqa_fp16(const OnecatSpecPagedGqaDesc* desc,
                                        OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_spec_paged_gqa_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_seqs = desc->num_seqs;
  const int32_t max_blocks_per_seq = desc->max_blocks_per_seq;
  const int32_t num_q_heads = desc->num_q_heads;
  const int32_t num_kv_heads = desc->num_kv_heads;
  const int32_t block_size = desc->block_size;
  if (num_seqs == 0) {
    return ONECAT_OK;
  }
  if (desc->q == nullptr || desc->k_cache == nullptr ||
      desc->v_cache == nullptr || desc->block_table == nullptr ||
      desc->seq_lens == nullptr || desc->output == nullptr ||
      desc->workspace == nullptr || num_seqs < 0 || num_q_heads <= 0 ||
      num_kv_heads <= 0 || (num_q_heads % num_kv_heads) != 0 ||
      (num_q_heads & 3) != 0 || ((num_q_heads / num_kv_heads) & 3) != 0 ||
      block_size <= 0 || num_seqs * (num_q_heads >> 2) > kDfGqaMaxGroups) {
    onecat::detail::set_last_error(
        "onecat_spec_paged_gqa_fp16: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }

  const int target_dev = onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(target_dev);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_spec_paged_gqa_fp16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  const int32_t max_kv_cap = max_blocks_per_seq * block_size;
  const int32_t eff_kv_span =
      (desc->sliding_window > 0 && desc->sliding_window < max_kv_cap)
          ? desc->sliding_window
          : max_kv_cap;
  // Switch to G=4 when effective KV span > 16384 (4x less KV traffic at long
  // context) or when num_seqs > 2.
  const bool use_h1 =
      (num_seqs <= 2 && num_seqs * num_q_heads <= kDfGqaMaxGroups &&
       eff_kv_span <= 16384);
  {
    static bool s_df_h1_carveout_init[16] = {};
    static bool s_df_carveout_init[16] = {};
    if (target_dev >= 0 && target_dev < 16) {
      if (use_h1 && !s_df_h1_carveout_init[target_dev]) {
        cudaFuncSetAttribute(dflash2_paged_gqa_m8_h1_kt16_w4_kernel,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             100);
        s_df_h1_carveout_init[target_dev] = true;
      } else if (!use_h1 && !s_df_carveout_init[target_dev]) {
        cudaFuncSetAttribute(dflash2_paged_gqa_m8_g4_kt16_w8_kernel,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 66);
        s_df_carveout_init[target_dev] = true;
      }
    }
  }

  const int32_t cta_groups =
      use_h1 ? (num_seqs * num_q_heads) : (num_seqs * (num_q_heads >> 2));
  int32_t eff_splits = (use_h1 ? 240 : 160) / cta_groups;
  if (eff_splits > kDfGqaMaxSplits) eff_splits = kDfGqaMaxSplits;
  if (eff_splits < 1) eff_splits = 1;

  const size_t total_head_groups = static_cast<size_t>(num_seqs) * num_q_heads;
  const size_t per_split_bytes =
      total_head_groups * 8u * (kDfGqaDim * sizeof(__half) + sizeof(float2));
  while (eff_splits > 1 &&
         static_cast<size_t>(eff_splits) * per_split_bytes + 512u >
             desc->workspace_bytes) {
    eff_splits >>= 1;
  }
  if (static_cast<size_t>(eff_splits) * per_split_bytes + 512u >
      desc->workspace_bytes) {
    onecat::detail::set_last_error(
        "onecat_spec_paged_gqa_fp16: workspace too small");
    return ONECAT_ERR_INVALID_ARG;
  }

  auto* ws_base = static_cast<uint8_t*>(desc->workspace);
  const size_t ws_o_bytes =
      ((total_head_groups * 8u * eff_splits * kDfGqaDim * sizeof(__half) +
        255u) &
       ~size_t(255));

  int32_t page_shift = -1;
  if ((block_size & (block_size - 1)) == 0) {
    page_shift = 0;
    int32_t tmp = block_size;
    while (tmp > 1) {
      tmp >>= 1;
      ++page_shift;
    }
  }

  DfPagedGqaM8Args a{};
  a.q = static_cast<const __half*>(desc->q);
  a.kc = static_cast<const __half*>(desc->k_cache);
  a.vc = static_cast<const __half*>(desc->v_cache);
  a.block_table = desc->block_table;
  a.seq_lens = desc->seq_lens;
  a.out = static_cast<__half*>(desc->output);
  a.ws_o = reinterpret_cast<__half*>(ws_base);
  a.ws_ml = reinterpret_cast<float2*>(ws_base + ws_o_bytes);
  a.sq_head = kDfGqaDim;
  a.sq_tok = static_cast<int64_t>(num_q_heads) * kDfGqaDim;
  a.so_head = kDfGqaDim;
  a.so_tok = a.sq_tok;
  a.sk_head = kDfGqaDim;
  a.sk_tok = static_cast<int64_t>(num_kv_heads) * kDfGqaDim;
  a.sk_block = static_cast<int64_t>(block_size) * a.sk_tok;
  a.sv_head = kDfGqaDim;
  a.sv_tok = a.sk_tok;
  a.sv_block = a.sk_block;
  a.bt_stride = max_blocks_per_seq;
  a.bt_cols = max_blocks_per_seq;
  a.page_size = block_size;
  a.page_shift = page_shift;
  a.page_mask = block_size - 1;
  a.Hq = num_q_heads;
  a.G = num_q_heads / num_kv_heads;
  a.S = eff_splits;
  // Exact match to paged_attention.cu: kv_lo = max(0, q_pos - sliding_window + 1)
  a.window_left =
      (desc->sliding_window > 0) ? (desc->sliding_window - 1) : -1;
  a.is_causal = desc->is_causal;
  a.scale = desc->softmax_scale;

  if (use_h1) {
    const dim3 grid(static_cast<unsigned int>(num_q_heads),
                    static_cast<unsigned int>(eff_splits),
                    static_cast<unsigned int>(num_seqs));
    dflash2_paged_gqa_m8_h1_kt16_w4_kernel<<<grid, 128, 0, cu_stream>>>(a);
    return onecat::detail::check_cuda(cudaGetLastError(),
                                      "onecat_spec_paged_gqa_fp16(h1)");
  }
  const dim3 grid(static_cast<unsigned int>(num_q_heads >> 2),
                  static_cast<unsigned int>(eff_splits),
                  static_cast<unsigned int>(num_seqs));
  dflash2_paged_gqa_m8_g4_kt16_w8_kernel<<<grid, 256, 0, cu_stream>>>(a);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_spec_paged_gqa_fp16");
}

OnecatStatus onecat_spec_ctx_kv_norm_rope_write(
    const OnecatSpecCtxKvWriteDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_spec_ctx_kv_norm_rope_write: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_tokens = desc->num_tokens;
  const int32_t num_kv_heads = desc->num_kv_heads;
  const int32_t num_layers = (desc->num_layers > 0) ? desc->num_layers : 5;
  if (num_tokens == 0) return ONECAT_OK;
  if (desc->ctx_kv_all == nullptr || desc->k_norm_ptrs == nullptr ||
      desc->k_cache_ptrs == nullptr || desc->v_cache_ptrs == nullptr ||
      desc->cos_sin_cache == nullptr || desc->positions == nullptr ||
      desc->slot_mapping == nullptr || num_tokens < 0 || num_kv_heads <= 0) {
    onecat::detail::set_last_error(
        "onecat_spec_ctx_kv_norm_rope_write: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  for (int32_t l = 0; l < num_layers; ++l) {
    if (desc->k_cache_ptrs[l] == nullptr || desc->v_cache_ptrs[l] == nullptr) {
      onecat::detail::set_last_error(
          "onecat_spec_ctx_kv_norm_rope_write: null cache pointer");
      return ONECAT_ERR_INVALID_ARG;
    }
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_spec_ctx_kv_norm_rope_write");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (num_layers == 5) {
    DFlash2CtxKv5LPod pod{};
    pod.kn0 = static_cast<const __half*>(desc->k_norm_ptrs[0]);
    pod.kn1 = static_cast<const __half*>(desc->k_norm_ptrs[1]);
    pod.kn2 = static_cast<const __half*>(desc->k_norm_ptrs[2]);
    pod.kn3 = static_cast<const __half*>(desc->k_norm_ptrs[3]);
    pod.kn4 = static_cast<const __half*>(desc->k_norm_ptrs[4]);
    pod.kc0 = static_cast<__half*>(desc->k_cache_ptrs[0]);
    pod.kc1 = static_cast<__half*>(desc->k_cache_ptrs[1]);
    pod.kc2 = static_cast<__half*>(desc->k_cache_ptrs[2]);
    pod.kc3 = static_cast<__half*>(desc->k_cache_ptrs[3]);
    pod.kc4 = static_cast<__half*>(desc->k_cache_ptrs[4]);
    pod.vc0 = static_cast<__half*>(desc->v_cache_ptrs[0]);
    pod.vc1 = static_cast<__half*>(desc->v_cache_ptrs[1]);
    pod.vc2 = static_cast<__half*>(desc->v_cache_ptrs[2]);
    pod.vc3 = static_cast<__half*>(desc->v_cache_ptrs[3]);
    pod.vc4 = static_cast<__half*>(desc->v_cache_ptrs[4]);
    const dim3 grid(static_cast<unsigned int>(num_tokens),
                    static_cast<unsigned int>(5 * num_kv_heads), 1u);
    dflash2_ctx_kv_norm_rope_write_5l_d128_kernel<<<grid, 128u, 0, cu_stream>>>(
        static_cast<const __half*>(desc->ctx_kv_all), pod,
        static_cast<const float*>(desc->cos_sin_cache), desc->positions,
        desc->slot_mapping, num_tokens, num_kv_heads, desc->rms_eps);
    return onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_spec_ctx_kv_norm_rope_write");
  }
  // Generic runtime-layer fallback for arbitrary num_layers != 5.
  const dim3 grid(static_cast<unsigned int>(num_tokens),
                  static_cast<unsigned int>(num_kv_heads), 1u);
  for (int32_t l = 0; l < num_layers; ++l) {
    dflash2_ctx_kv_norm_rope_write_layer_d128_kernel<<<grid, 128u, 0,
                                                       cu_stream>>>(
        static_cast<const __half*>(desc->ctx_kv_all),
        static_cast<const __half*>(desc->k_norm_ptrs[l]),
        static_cast<__half*>(desc->k_cache_ptrs[l]),
        static_cast<__half*>(desc->v_cache_ptrs[l]),
        static_cast<const float*>(desc->cos_sin_cache), desc->positions,
        desc->slot_mapping, l, num_layers, num_tokens, num_kv_heads,
        desc->rms_eps);
  }
  return onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_spec_ctx_kv_norm_rope_write(generic)");
}

}  // extern "C"
