// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 Attention: Graph-Capturable Direct-P2P & Adaptive
// Split-K 64-Head SM70 HMMA884 Flash-MLA Attention (TP4/DCP4 NVLink).
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0 on SM70.

#include "mla_dcp_int8_common.cuh"

namespace {

using namespace onecat::mla_detail;

constexpr int kDynSmem64 = static_cast<int>(
    sizeof(half) * ((64 + 16) * 512) + sizeof(float) * (64 * 20) +
    sizeof(half) * (64 * 24));

// High-throughput 64-head/CTA SM70 HMMA884 Flash-MLA Kernel:
// processes ALL 4 DCP head-groups (64 heads) in 1 CTA (512 threads, 16 warps):
//   - Q[64,512] resident ONCE in XOR-swizzled 64 KiB SMEM (ZERO Q reloads!)
//   - DirectP2p=true reads Q directly over NVLink (zero AG Q!) and pushes
//     coalesced 128B O+LSE straight to peer buffers (zero A2A O+LSE!)
//   - SplitK=true partitions total_keys across up to 8 splits so M=1..40 fills
//     1 full Volta wave (<=80 CTAs) while reading each KV row ONCE across 64H!
//   - 93.4 KiB total SMEM <= 96 KiB, 16 warps/SM, <=128 regs, lmem == 0B!
template <bool DirectP2p, bool SplitK>
__global__ __launch_bounds__(512, 1) void mla_dcp_int8_fused64_hmma_kernel(
    const __half* __restrict__ q_fp16, MlaP2pPeers4 peers,
    const __half* __restrict__ win_ring_fp16,
    const __half* __restrict__ kv_normed_fp16,
    const int8_t* __restrict__ comp_cache_i8,
    const float* __restrict__ comp_scales_fp32,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ topk_indices, void* __restrict__ out_local_fp16,
    float* __restrict__ lse_local_fp32, int64_t peer_stride_bytes,
    int32_t num_tokens, int32_t token_offset, int32_t max_blocks_per_seq,
    int32_t block_size, int32_t ratio, int32_t window_size,
    int32_t win_ring_len, int32_t topk, int32_t dcp_size, int32_t dcp_mask,
    int32_t dcp_shift, int32_t dcp_rank, int32_t virtual_dummy_block,
    int32_t phys_dummy_block, float softmax_scale, int32_t num_splits) {
  constexpr int H = 16, H4 = 64, D = 512, KC = 16, NT = 512;
  constexpr int QKLD = 20, PLD = 24;
  extern __shared__ unsigned char dsm[];
  __half* qs = reinterpret_cast<__half*>(dsm);                            // 65,536 B
  __half* ks = reinterpret_cast<__half*>(dsm + sizeof(__half) * H4 * D);  // 16,384 B
  float* s_qk = reinterpret_cast<float*>(
      dsm + sizeof(__half) * (H4 + KC) * D);                              //  5,120 B
  __half* ps = reinterpret_cast<__half*>(
      dsm + sizeof(__half) * (H4 + KC) * D + sizeof(float) * H4 * QKLD);  //  3,072 B
  __shared__ int32_t s_win_pos[128], s_comp_rows[512];
  __shared__ int32_t s_local_win_n, s_local_comp_n, s_kb_start, s_kb_end;
  __shared__ int32_t s_q_start, s_first_pos;
  __shared__ const __half* s_slot_ring;
  __shared__ float run_m[H4], run_l[H4], alpha_sh[H4];
  __shared__ unsigned any_rescale;

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens || dcp_size != 4) return;
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;

  if (warp == 0) {
    const int32_t global_tok = token_offset + tok;
    const int32_t seq = __ldg(token_to_seq + tok);
    const int32_t pos = __ldg(positions + global_tok);
    const int32_t slot = (seq >= 0) ? __ldg(state_slots + seq) : -1;
    mla_dcp_compact_keys(lane, seq, pos, slot, tok, window_size, ratio,
                         block_size, max_blocks_per_seq, topk, dcp_mask,
                         dcp_shift, dcp_rank, virtual_dummy_block,
                         phys_dummy_block, comp_cache_i8, comp_scales_fp32,
                         block_table, topk_indices, s_win_pos, s_comp_rows,
                         s_local_win_n, s_local_comp_n);
    if (lane == 0) {
      const int32_t q_start = (seq >= 0) ? __ldg(query_start_loc + seq) : 0;
      s_q_start = q_start;
      s_first_pos = (seq >= 0 && kv_normed_fp16 != nullptr)
                        ? __ldg(positions + q_start)
                        : INT_MAX;
      s_slot_ring = (slot >= 0)
                        ? (win_ring_fp16 +
                           static_cast<int64_t>(slot) * win_ring_len * D)
                        : nullptr;
      const int32_t tot_k = s_local_win_n + s_local_comp_n;
      if constexpr (SplitK) {
        const int32_t sid = static_cast<int32_t>(blockIdx.y);
        const int32_t total_tiles = (tot_k + KC - 1) / KC;
        const int32_t tps = (total_tiles + num_splits - 1) / num_splits;
        s_kb_start = min(tot_k, sid * tps * KC);
        s_kb_end = min(tot_k, (sid + 1) * tps * KC);
      } else {
        s_kb_start = 0;
        s_kb_end = tot_k;
      }
    }
  }
  // Load ALL 64 Q heads ONCE into XOR-swizzled SMEM (warp-striped across all 3 NVLink peers + local HBM!).
  if constexpr (DirectP2p) {
    const int pair = tid >> 6, c = (tid & 63) << 3;
    const int g = ((pair & 3) + dcp_rank) & 3;
    const __half* qp =
        mla_pick4(g, peers.q) + static_cast<size_t>(tok) * H * D + c;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int hl = (u << 1) | (pair >> 2), h = (g << 4) | hl;
      const auto* sp = reinterpret_cast<const uint4*>(qp + hl * D);
      *reinterpret_cast<uint4*>(qs + h * D + (c ^ ((h & 7) << 3))) =
          (g == dcp_rank) ? __ldg(sp) : mla_ld_cg_v4(sp);
    }
  } else {
    for (int i = tid; i < H4 * (D / 8); i += NT) {
      const int h = i >> 6, c = (i & 63) << 3;
      *reinterpret_cast<uint4*>(qs + h * D + (c ^ ((h & 7) << 3))) =
          __ldg(reinterpret_cast<const uint4*>(
              q_fp16 + ((static_cast<size_t>(h >> 4) * num_tokens + tok) * H +
                        (h & 15)) * D + c));
    }
  }
  if (tid < H4) {
    run_m[tid] = -1e30f;
    run_l[tid] = 0.0f;
  }
  __syncthreads();

  const int32_t kb_start = s_kb_start;
  if (kb_start >= s_kb_end) {
    if constexpr (SplitK) {
      if (tid < H4) {
        const size_t s_slot =
            static_cast<size_t>(tok) * num_splits + static_cast<size_t>(blockIdx.y);
        lse_local_fp32[s_slot * H4 + tid] = -1e30f;
      }
      return;
    } else {
      if (tid < H4) {
        const int g = tid >> 4, hl = tid & 15;
        float* ls = reinterpret_cast<float*>(
            reinterpret_cast<uint8_t*>(DirectP2p ? mla_pick4(g, peers.lse)
                                                 : lse_local_fp32) +
            static_cast<int64_t>(DirectP2p ? dcp_rank : g) * peer_stride_bytes) +
            static_cast<size_t>(tok) * H + hl;
        if (DirectP2p && g != dcp_rank) mla_st_cg_f32(ls, -1e30f);
        else *ls = -1e30f;
      }
      for (int i = tid; i < H4 * (D / 8); i += NT) {
        const int g = DirectP2p ? (((i >> 10) + dcp_rank) & 3) : (i >> 10),
                  o_idx = i & 1023;
        auto* os = reinterpret_cast<uint4*>(
            reinterpret_cast<__half*>(
                static_cast<uint8_t*>(DirectP2p ? mla_pick4(g, peers.out)
                                                : out_local_fp16) +
                static_cast<int64_t>(DirectP2p ? dcp_rank : g) *
                    peer_stride_bytes) +
            static_cast<size_t>(tok) * H * D) + o_idx;
        if (DirectP2p && g != dcp_rank)
          mla_st_cg_v4(os, make_uint4(0u, 0u, 0u, 0u));
        else
          *os = make_uint4(0u, 0u, 0u, 0u);
      }
      return;
    }
  }

  const int quad = (lane >> 2) & 3;
  const int in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int r_even = ((lane & 16) >> 2) + (lane & 1), r_odd = r_even + 2;

  float o[4][2][8];
#pragma unroll
  for (int hm = 0; hm < 4; ++hm)
#pragma unroll
    for (int dn = 0; dn < 2; ++dn)
#pragma unroll
      for (int i = 0; i < 8; ++i) o[hm][dn][i] = 0.0f;

  auto load_kv_tile = [&](int32_t kb_cur, int32_t cnt_cur, uint4 (&dst)[2]) {
    const int32_t lwin = s_local_win_n;
    const int32_t fpos = s_first_pos;
    const int32_t qst = s_q_start;
    const __half* const sring = s_slot_ring;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int i = tid + u * NT, j = i >> 6, c = (i & 63) << 3;
      if (j < cnt_cur) {
        const int32_t ki = kb_cur + j;
        if (ki < lwin) {
          const int32_t wp = s_win_pos[ki];
          const __half* src =
              (kv_normed_fp16 != nullptr && wp >= fpos)
                  ? (kv_normed_fp16 +
                     static_cast<int64_t>(qst + (wp - fpos)) * D + c)
                  : (sring + static_cast<int64_t>(wp % win_ring_len) * D + c);
          dst[u] = __ldg(reinterpret_cast<const uint4*>(src));
        } else {
          const int32_t row = s_comp_rows[ki - lwin];
          const uint2 raw8 = __ldg(reinterpret_cast<const uint2*>(
              comp_cache_i8 + static_cast<int64_t>(row) * D + c));
          const float sc =
              __ldg(comp_scales_fp32 + static_cast<int64_t>(row) * 8 + (c >> 6));
          dst[u] = dequant_i8x8_to_h2x4(raw8, sc);
        }
      } else {
        dst[u] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  uint4 kv[2];
  load_kv_tile(kb_start, min(KC, s_kb_end - kb_start), kv);

  for (int32_t kb = kb_start; kb < s_kb_end; kb += KC) {
    const int32_t count = min(KC, s_kb_end - kb);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int i = tid + u * NT, j = i >> 6, c = (i & 63) << 3;
      *reinterpret_cast<uint4*>(ks + j * D + (c ^ ((j & 7) << 3))) = kv[u];
    }
    if (tid == 0) any_rescale = 0u;
    __syncthreads();
    if (kb + KC < s_kb_end) {
      load_kv_tile(kb + KC, min(KC, s_kb_end - (kb + KC)), kv);
    }

    // Q[64,512] @ K[16,512]^T
    {
      const int wm = warp >> 1, wk = warp & 1;
      const int q_h = wm * 8 + in_quad, q_swz = (q_h & 7) << 3;
      const int k_r = (quad & 1) * 8 + in_quad, k_swz = (k_r & 7) << 3;
      const int d_base = wk * 256 + (quad >> 1) * 128;
      const int c_col16 = (quad & 1) * 8 + (lane & 2);
      float s[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      const __half* q_row = qs + q_h * D;
      const __half* k_row = ks + k_r * D;
#pragma unroll 2
      for (int d = 0; d < 128; d += 8) {
        const int c0 = d_base + d;
        const uint4 q01 = *reinterpret_cast<const uint4*>(q_row + (c0 ^ q_swz));
        const uint4 k01 = *reinterpret_cast<const uint4*>(k_row + (c0 ^ k_swz));
        mla_mma_m8n8k4_rc(s, q01.x, q01.y, k01.x, k01.y);
        mla_mma_m8n8k4_rc(s, q01.z, q01.w, k01.z, k01.w);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i)
        s[i] += __shfl_xor_sync(0xFFFFFFFFu, s[i], 8);
      const int he = wm * 8 + r_even, ho = wm * 8 + r_odd;
      if (wk == 1 && quad < 2) {
        s_qk[he * QKLD + c_col16 + 0] = s[0];
        s_qk[he * QKLD + c_col16 + 1] = s[1];
        s_qk[he * QKLD + c_col16 + 4] = s[4];
        s_qk[he * QKLD + c_col16 + 5] = s[5];
        s_qk[ho * QKLD + c_col16 + 0] = s[2];
        s_qk[ho * QKLD + c_col16 + 1] = s[3];
        s_qk[ho * QKLD + c_col16 + 4] = s[6];
        s_qk[ho * QKLD + c_col16 + 5] = s[7];
      }
      __syncthreads();

      if (wk == 0) {
        auto finish_row = [&](int h, float v0, float v1, float v2, float v3) {
          const float sv0 =
              (c_col16 + 0 < count)
                  ? ((v0 + s_qk[h * QKLD + c_col16 + 0]) * softmax_scale)
                  : -INFINITY;
          const float sv1 =
              (c_col16 + 1 < count)
                  ? ((v1 + s_qk[h * QKLD + c_col16 + 1]) * softmax_scale)
                  : -INFINITY;
          const float sv2 =
              (c_col16 + 4 < count)
                  ? ((v2 + s_qk[h * QKLD + c_col16 + 4]) * softmax_scale)
                  : -INFINITY;
          const float sv3 =
              (c_col16 + 5 < count)
                  ? ((v3 + s_qk[h * QKLD + c_col16 + 5]) * softmax_scale)
                  : -INFINITY;
          float mx = fmaxf(fmaxf(sv0, sv1), fmaxf(sv2, sv3));
          mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
          mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
          const float m_old = run_m[h], l_old = run_l[h];
          const float m_new = (l_old > 0.0f) ? fmaxf(m_old, mx) : mx;
          const float e0 = (c_col16 + 0 < count) ? __expf(sv0 - m_new) : 0.0f;
          const float e1 = (c_col16 + 1 < count) ? __expf(sv1 - m_new) : 0.0f;
          const float e2 = (c_col16 + 4 < count) ? __expf(sv2 - m_new) : 0.0f;
          const float e3 = (c_col16 + 5 < count) ? __expf(sv3 - m_new) : 0.0f;
          float ls = (e0 + e1) + (e2 + e3);
          ls += __shfl_xor_sync(0xFFFFFFFFu, ls, 2);
          ls += __shfl_xor_sync(0xFFFFFFFFu, ls, 4);
          if (quad < 2) {
            *reinterpret_cast<half2*>(ps + h * PLD + c_col16 + 0) =
                __floats2half2_rn(e0, e1);
            *reinterpret_cast<half2*>(ps + h * PLD + c_col16 + 4) =
                __floats2half2_rn(e2, e3);
          }
          if (quad == 0 && (lane & 2) == 0) {
            const bool chg = (l_old > 0.0f) && (m_new > m_old);
            const float a = chg ? __expf(m_old - m_new) : 1.0f;
            if (chg) any_rescale = 1u;
            alpha_sh[h] = a;
            run_l[h] = l_old * a + ls;
            run_m[h] = m_new;
          }
        };
        finish_row(he, s[0], s[1], s[4], s[5]);
        finish_row(ho, s[2], s[3], s[6], s[7]);
      }
      __syncthreads();
    }

    // Conditional rescale + P[64,16] @ V[16,512]
    {
      const int wh = warp >> 3, d_warp = (warp & 7) * 64;
      const int v_k_sub = lane & 3, v_col_sub = quad * 8 + ((lane & 16) >> 2);
      if (any_rescale) {
#pragma unroll
        for (int hm = 0; hm < 4; ++hm) {
          const float ae = alpha_sh[wh * 32 + hm * 8 + r_even];
          const float ao = alpha_sh[wh * 32 + hm * 8 + r_odd];
#pragma unroll
          for (int dn = 0; dn < 2; ++dn) {
            o[hm][dn][0] *= ae;
            o[hm][dn][1] *= ae;
            o[hm][dn][4] *= ae;
            o[hm][dn][5] *= ae;
            o[hm][dn][2] *= ao;
            o[hm][dn][3] *= ao;
            o[hm][dn][6] *= ao;
            o[hm][dn][7] *= ao;
          }
        }
      }
      const int k_lim = (count + 3) & ~3;
      for (int ks_sub = 0; ks_sub < k_lim; ks_sub += 4) {
        const int vr = ks_sub + v_k_sub, v_swz = (vr & 7) << 3;
        const uint2 vv0 = *reinterpret_cast<const uint2*>(
            ks + vr * D + ((d_warp + v_col_sub) ^ v_swz));
        const uint2 vv1 = *reinterpret_cast<const uint2*>(
            ks + vr * D + ((d_warp + 32 + v_col_sub) ^ v_swz));
#pragma unroll
        for (int hm = 0; hm < 4; ++hm) {
          const uint2 pa = *reinterpret_cast<const uint2*>(
              ps + (wh * 32 + hm * 8 + in_quad) * PLD + ks_sub);
          mla_mma_m8n8k4_rr(o[hm][0], pa.x, pa.y, vv0.x, vv0.y);
          mla_mma_m8n8k4_rr(o[hm][1], pa.x, pa.y, vv1.x, vv1.y);
        }
      }
      __syncthreads();
    }
  }

  // Epilogue
  const int wh = warp >> 3, d_warp = (warp & 7) * 64,
            c_col32 = quad * 8 + (lane & 2);
  if constexpr (SplitK) {
    const size_t s_slot =
        static_cast<size_t>(tok) * num_splits + static_cast<size_t>(blockIdx.y);
    if (tid < H4) {
      const float lv = run_l[tid];
      lse_local_fp32[s_slot * H4 + tid] =
          (lv > 0.0f) ? (run_m[tid] + logf(lv)) : -1e30f;
    }
    __half* const s_o_base =
        static_cast<__half*>(out_local_fp16) + s_slot * H4 * D;
#pragma unroll
    for (int hm = 0; hm < 4; ++hm) {
      const int h0 = wh * 32 + hm * 8 + r_even, h2 = wh * 32 + hm * 8 + r_odd;
      const float inv0 = (run_l[h0] > 0.0f) ? (1.0f / run_l[h0]) : 0.0f;
      const float inv2 = (run_l[h2] > 0.0f) ? (1.0f / run_l[h2]) : 0.0f;
      __half* dst0 = s_o_base + h0 * D + d_warp + c_col32;
      __half* dst2 = s_o_base + h2 * D + d_warp + c_col32;
#pragma unroll
      for (int dn = 0; dn < 2; ++dn) {
        const int doff = dn * 32;
        *reinterpret_cast<half2*>(dst0 + doff + 0) =
            __floats2half2_rn(o[hm][dn][0] * inv0, o[hm][dn][1] * inv0);
        *reinterpret_cast<half2*>(dst0 + doff + 4) =
            __floats2half2_rn(o[hm][dn][4] * inv0, o[hm][dn][5] * inv0);
        *reinterpret_cast<half2*>(dst2 + doff + 0) =
            __floats2half2_rn(o[hm][dn][2] * inv2, o[hm][dn][3] * inv2);
        *reinterpret_cast<half2*>(dst2 + doff + 4) =
            __floats2half2_rn(o[hm][dn][6] * inv2, o[hm][dn][7] * inv2);
      }
    }
    return;
  }

  if (tid < H4) {
    const int g = tid >> 4, hl = tid & 15;
    const float lv = run_l[tid],
                lse_v = (lv > 0.0f) ? (run_m[tid] + logf(lv)) : -1e30f;
    float* lb = DirectP2p ? mla_pick4(g, peers.lse) : lse_local_fp32;
    float* ls = reinterpret_cast<float*>(
        reinterpret_cast<uint8_t*>(lb) +
        static_cast<int64_t>(DirectP2p ? dcp_rank : g) * peer_stride_bytes) +
        static_cast<size_t>(tok) * H + hl;
    if (DirectP2p && g != dcp_rank) mla_st_cg_f32(ls, lse_v);
    else *ls = lse_v;
  }
  if constexpr (DirectP2p) {
#pragma unroll
    for (int hm = 0; hm < 4; ++hm) {
      const int h0 = wh * 32 + hm * 8 + r_even, h2 = wh * 32 + hm * 8 + r_odd;
      const float inv0 = (run_l[h0] > 0.0f) ? (1.0f / run_l[h0]) : 0.0f;
      const float inv2 = (run_l[h2] > 0.0f) ? (1.0f / run_l[h2]) : 0.0f;
      __half* s0 = qs + h0 * D + d_warp + c_col32;
      __half* s2 = qs + h2 * D + d_warp + c_col32;
#pragma unroll
      for (int dn = 0; dn < 2; ++dn) {
        const int doff = dn * 32;
        *reinterpret_cast<half2*>(s0 + doff + 0) =
            __floats2half2_rn(o[hm][dn][0] * inv0, o[hm][dn][1] * inv0);
        *reinterpret_cast<half2*>(s0 + doff + 4) =
            __floats2half2_rn(o[hm][dn][4] * inv0, o[hm][dn][5] * inv0);
        *reinterpret_cast<half2*>(s2 + doff + 0) =
            __floats2half2_rn(o[hm][dn][2] * inv2, o[hm][dn][3] * inv2);
        *reinterpret_cast<half2*>(s2 + doff + 4) =
            __floats2half2_rn(o[hm][dn][6] * inv2, o[hm][dn][7] * inv2);
      }
    }
    __syncthreads();
    const int pair = tid >> 6, c = (tid & 63) << 3;
    const int g = ((pair & 3) + dcp_rank) & 3;
    __half* dst_b = reinterpret_cast<__half*>(
        static_cast<uint8_t*>(mla_pick4(g, peers.out)) +
        static_cast<int64_t>(dcp_rank) * peer_stride_bytes) +
        static_cast<size_t>(tok) * H * D + c;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int hl = (u << 1) | (pair >> 2), h = (g << 4) | hl;
      const uint4 v = *reinterpret_cast<const uint4*>(qs + h * D + c);
      auto* dp = reinterpret_cast<uint4*>(dst_b + hl * D);
      if (g == dcp_rank) *dp = v;
      else mla_st_cg_v4(dp, v);
    }
  } else {
    const int g_base = wh * 2;
    __half* o_dst0 = reinterpret_cast<__half*>(
        static_cast<uint8_t*>(out_local_fp16) +
        static_cast<int64_t>(g_base) * peer_stride_bytes) +
        static_cast<size_t>(tok) * H * D;
    __half* o_dst1 = reinterpret_cast<__half*>(
        static_cast<uint8_t*>(out_local_fp16) +
        static_cast<int64_t>(g_base + 1) * peer_stride_bytes) +
        static_cast<size_t>(tok) * H * D;
#pragma unroll
    for (int hm = 0; hm < 4; ++hm) {
      const int h0 = wh * 32 + hm * 8 + r_even, h2 = wh * 32 + hm * 8 + r_odd;
      const float inv0 = (run_l[h0] > 0.0f) ? (1.0f / run_l[h0]) : 0.0f;
      const float inv2 = (run_l[h2] > 0.0f) ? (1.0f / run_l[h2]) : 0.0f;
      __half* dst0 = (hm < 2 ? o_dst0 : o_dst1) + (h0 & 15) * D + d_warp + c_col32;
      __half* dst2 = (hm < 2 ? o_dst0 : o_dst1) + (h2 & 15) * D + d_warp + c_col32;
#pragma unroll
      for (int dn = 0; dn < 2; ++dn) {
        const int doff = dn * 32;
        *reinterpret_cast<half2*>(dst0 + doff + 0) =
            __floats2half2_rn(o[hm][dn][0] * inv0, o[hm][dn][1] * inv0);
        *reinterpret_cast<half2*>(dst0 + doff + 4) =
            __floats2half2_rn(o[hm][dn][4] * inv0, o[hm][dn][5] * inv0);
        *reinterpret_cast<half2*>(dst2 + doff + 0) =
            __floats2half2_rn(o[hm][dn][2] * inv2, o[hm][dn][3] * inv2);
        *reinterpret_cast<half2*>(dst2 + doff + 4) =
            __floats2half2_rn(o[hm][dn][6] * inv2, o[hm][dn][7] * inv2);
      }
    }
  }
}

// Ring-rotated Split-K LSE Reduce + Coalesced 128-bit Direct NVLink O+LSE Push.
__global__ __launch_bounds__(64, 8) void mla_dcp_splitk_reduce_p2p_kernel(
    const __half* __restrict__ split_o_fp16,
    const float* __restrict__ split_lse_fp32, MlaP2pPeers4 peers,
    int64_t peer_stride_bytes, int32_t num_tokens, int32_t dcp_rank,
    int32_t num_splits) {
  constexpr int H = 16, H4 = 64, D = 512;
  __shared__ float s_w[16];
  __shared__ float s_inv_z;

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t by = static_cast<int32_t>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  if (tok >= num_tokens || by >= H4) return;

  const int g = ((by >> 4) + dcp_rank) & 3;
  const int hl = by & 15;
  const int h = (g << 4) | hl;
  const size_t base_s = static_cast<size_t>(tok) * num_splits;

  if (tid == 0) {
    float g_max = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
      const float lv = split_lse_fp32[(base_s + s) * H4 + h];
      if (lv > -1e20f) g_max = fmaxf(g_max, lv);
    }
    float z = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
      const float lv = split_lse_fp32[(base_s + s) * H4 + h];
      const float w = (lv > -1e20f) ? expf(lv - g_max) : 0.0f;
      s_w[s] = w;
      z += w;
    }
    const float lse_v = (z > 0.0f) ? (g_max + logf(z)) : -1e30f;
    float* ls = reinterpret_cast<float*>(
        reinterpret_cast<uint8_t*>(mla_pick4(g, peers.lse)) +
        static_cast<int64_t>(dcp_rank) * peer_stride_bytes) +
        static_cast<size_t>(tok) * H + hl;
    if (g != dcp_rank) mla_st_cg_f32(ls, lse_v);
    else *ls = lse_v;
    s_inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
  }
  __syncthreads();

  const int d = tid * 8;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  for (int s = 0; s < num_splits; ++s) {
    const float w = s_w[s];
    if (w == 0.0f) continue;
    const uint4 v = *reinterpret_cast<const uint4*>(
        split_o_fp16 + ((base_s + s) * H4 + h) * D + d);
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
    a0 = fmaf(w, f0.x, a0);
    a1 = fmaf(w, f0.y, a1);
    a2 = fmaf(w, f1.x, a2);
    a3 = fmaf(w, f1.y, a3);
    a4 = fmaf(w, f2.x, a4);
    a5 = fmaf(w, f2.y, a5);
    a6 = fmaf(w, f3.x, a6);
    a7 = fmaf(w, f3.y, a7);
  }
  const float inv = s_inv_z;
  const half2 h0 = __floats2half2_rn(a0 * inv, a1 * inv);
  const half2 h1 = __floats2half2_rn(a2 * inv, a3 * inv);
  const half2 h2 = __floats2half2_rn(a4 * inv, a5 * inv);
  const half2 h3 = __floats2half2_rn(a6 * inv, a7 * inv);
  const uint4 out_v = make_uint4(
      *reinterpret_cast<const uint32_t*>(&h0),
      *reinterpret_cast<const uint32_t*>(&h1),
      *reinterpret_cast<const uint32_t*>(&h2),
      *reinterpret_cast<const uint32_t*>(&h3));
  auto* dst = reinterpret_cast<uint4*>(
      reinterpret_cast<__half*>(
          static_cast<uint8_t*>(mla_pick4(g, peers.out)) +
          static_cast<int64_t>(dcp_rank) * peer_stride_bytes) +
      (static_cast<size_t>(tok) * H + hl) * D + d);
  if (g == dcp_rank) *dst = out_v;
  else mla_st_cg_v4(dst, out_v);
}

}  // namespace

namespace onecat::mla_detail {

OnecatStatus launch_mla_dcp_fused64_local(
    const OnecatMlaDcpInt8AttnDesc* desc, int target_dev, int32_t dcp_size,
    int32_t dcp_mask, int32_t dcp_shift, cudaStream_t cu_stream) {
  static std::atomic<uint32_t> smem_mask_f64{0u};
  const uint32_t dev_bit =
      (target_dev >= 0 && target_dev < 32) ? (1u << target_dev) : 0u;
  mla_ensure_max_smem(mla_dcp_int8_fused64_hmma_kernel<false, false>,
                      smem_mask_f64, dev_bit, kDynSmem64);
  const MlaP2pPeers4 empty_peers{};
  mla_dcp_int8_fused64_hmma_kernel<false, false>
      <<<static_cast<unsigned int>(desc->num_tokens), 512, kDynSmem64,
         cu_stream>>>(
          static_cast<const __half*>(desc->q_fp16), empty_peers,
          static_cast<const __half*>(desc->win_ring_fp16),
          static_cast<const __half*>(desc->kv_normed_fp16),
          static_cast<const int8_t*>(desc->comp_cache_i8),
          desc->comp_scales_fp32, desc->block_table, desc->token_to_seq,
          desc->query_start_loc, desc->state_slots, desc->positions,
          desc->topk_indices, desc->out_local_fp16, desc->lse_local_fp32,
          desc->peer_stride_bytes, desc->num_tokens,
          desc->token_offset, desc->max_blocks_per_seq, desc->block_size,
          desc->ratio, desc->window_size, desc->win_ring_len, desc->topk,
          dcp_size, dcp_mask, dcp_shift, desc->dcp_rank,
          desc->virtual_dummy_block, desc->phys_dummy_block,
          desc->softmax_scale, 1);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_attn_mla_dcp_int8(fused64)");
}

}  // namespace onecat::mla_detail

extern "C" {

OnecatStatus onecat_attn_mla_dcp_int8_p2p(
    OnecatSession sess, OnecatComm comm,
    const OnecatMlaDcpInt8AttnDesc* desc, OnecatStream stream) {
  if (!desc) {
    onecat::detail::set_last_error("onecat_attn_mla_dcp_int8_p2p: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int target_dev = (sess != nullptr)
                             ? onecat::detail::unwrap_device(sess)
                             : onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(target_dev);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_attn_mla_dcp_int8_p2p");
  }
  static std::atomic<uint32_t> smem_mask_p2p{0u};
  static std::atomic<uint32_t> smem_mask_p2p_sk{0u};
  const uint32_t dev_bit =
      (target_dev >= 0 && target_dev < 32) ? (1u << target_dev) : 0u;

  // num_tokens == 0 with (comm, q_fp16, out_local_fp16): pre-register & pin
  // peer pointers + preload SMEM attrs so CUDA Graph capture has ZERO CPU sync!
  if (desc->num_tokens <= 0) {
    if (comm != nullptr && desc->q_fp16 != nullptr &&
        desc->out_local_fp16 != nullptr) {
      mla_ensure_max_smem(mla_dcp_int8_fused64_hmma_kernel<true, false>,
                          smem_mask_p2p, dev_bit, kDynSmem64);
      mla_ensure_max_smem(mla_dcp_int8_fused64_hmma_kernel<true, true>,
                          smem_mask_p2p_sk, dev_bit, kDynSmem64);
      onecat::mla_detail::preload_mla_dcp_hmma_p2p_smem(target_dev);
      const void* q_arr[onecat::comm::kMaxP2PRanks] = {};
      void* o_arr[onecat::comm::kMaxP2PRanks] = {};
      void* l_arr[onecat::comm::kMaxP2PRanks] = {};
      if (!onecat::comm::p2p_exchange_3ptrs_cached(
              comm, desc->q_fp16, desc->out_local_fp16, nullptr,
              /*allow_barrier=*/true, q_arr, o_arr, l_arr)) {
        onecat::detail::set_last_error(
            "onecat_attn_mla_dcp_int8_p2p: pre-register requires 4-GPU local "
            "full-mesh NVLink P2P");
        return ONECAT_ERR_UNSUPPORTED;
      }
    }
    return ONECAT_OK;
  }

  if (!comm || !desc->q_fp16 || !desc->win_ring_fp16 || !desc->token_to_seq ||
      !desc->query_start_loc || !desc->state_slots || !desc->positions ||
      !desc->out_local_fp16 || !desc->lse_local_fp32 ||
      desc->local_q_heads != 16 || desc->head_dim != 512 ||
      desc->dcp_size != 4 || desc->dcp_rank < 0 || desc->dcp_rank >= 4 ||
      desc->block_size <= 0 || desc->window_size <= 0 ||
      desc->win_ring_len <= 0 ||
      (desc->ratio != 0 && desc->ratio != 1 && desc->ratio != 2) ||
      (desc->ratio > 0 &&
       (!desc->block_table || desc->max_blocks_per_seq <= 0))) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_dcp_int8_p2p: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }

  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  const bool is_capturing =
      (cudaStreamIsCapturing(cu_stream, &cap_st) == cudaSuccess &&
       cap_st != cudaStreamCaptureStatusNone);

  // Set SMEM attributes BEFORE any cross-GPU barrier (no-op if pre-registered).
  mla_ensure_max_smem(mla_dcp_int8_fused64_hmma_kernel<true, false>,
                      smem_mask_p2p, dev_bit, kDynSmem64);
  mla_ensure_max_smem(mla_dcp_int8_fused64_hmma_kernel<true, true>,
                      smem_mask_p2p_sk, dev_bit, kDynSmem64);

  const void* q_arr[onecat::comm::kMaxP2PRanks] = {};
  void* o_arr[onecat::comm::kMaxP2PRanks] = {};
  void* l_arr[onecat::comm::kMaxP2PRanks] = {};
  if (!onecat::comm::p2p_exchange_3ptrs_cached(
          comm, desc->q_fp16, desc->out_local_fp16, desc->lse_local_fp32,
          /*allow_barrier=*/!is_capturing, q_arr, o_arr, l_arr)) {
    onecat::detail::set_last_error(
        is_capturing
            ? "onecat_attn_mla_dcp_int8_p2p: peer pointers not pre-registered "
              "before CUDA graph capture"
            : "onecat_attn_mla_dcp_int8_p2p: requires 4-GPU local full-mesh "
              "NVLink P2P");
    return ONECAT_ERR_UNSUPPORTED;
  }
  MlaP2pPeers4 peers{};
  for (int r = 0; r < 4; ++r) {
    peers.q[r] = static_cast<const __half*>(q_arr[r]);
    peers.out[r] = o_arr[r];
    peers.lse[r] = static_cast<float*>(l_arr[r]);
  }

  // Hybrid zero-A2A fast path for small/mid decode & verify batches (M <= 32):
  //   1. 80-CTA 1-RTT Sentinel-Push FP16 AllGather(Q) into workspace (doubles
  //      as entry sync barrier — zero extra p2p_barrier & zero Split-K Q re-pull!).
  //   2. 16-head 2-CTA/SM HMMA884 (Split-K for M<=15, 96-CTA direct for M=16..32)
  //      pushing coalesced 16B O+LSE straight to peers (zero all_to_all!).
  //   3. Single exit p2p_barrier before combine_invrope.
  if (desc->ratio > 0 && desc->num_tokens <= 32 && desc->workspace != nullptr) {
    const size_t q_elems =
        static_cast<size_t>(desc->num_tokens) * 16u * 512u;
    const size_t q_ag_bytes =
        (4u * q_elems * sizeof(__half) + 255u) & ~size_t(255u);
    if (q_ag_bytes < desc->workspace_bytes) {
      OnecatStatus st = onecat::comm::p2p_all_gather(
          comm, desc->q_fp16, desc->workspace, q_elems, ONECAT_DTYPE_FP16,
          stream);
      if (st != ONECAT_OK) return st;
      st = onecat::mla_detail::launch_mla_dcp_hmma_p2p_out(
          desc, static_cast<const __half*>(desc->workspace), peers,
          static_cast<uint8_t*>(desc->workspace) + q_ag_bytes,
          desc->workspace_bytes - q_ag_bytes, target_dev, cu_stream);
      if (st != ONECAT_OK) return st;
      return onecat::comm::p2p_barrier(comm, stream);
    }
  }

  // Adaptive Volta-wave-filling Split-K for small/mid batches (M <= 28 -> 48
  // CTAs on 80 V100 SMs); M >= 29 runs num_splits = 1 (single NVLink Q pull,
  // zero reduce kernel).
  int32_t num_splits = 1;
  if (desc->ratio > 0 && desc->num_tokens <= 28 && desc->workspace != nullptr) {
    const int32_t desired =
        (desc->num_tokens <= 8) ? 8 : ((desc->num_tokens <= 16) ? 4 : 2);
    const size_t total_slots =
        static_cast<size_t>(desc->num_tokens) * static_cast<size_t>(desired);
    const size_t lse_bytes =
        (total_slots * 64u * sizeof(float) + 255u) & ~size_t(255u);
    if (lse_bytes + total_slots * 64u * 512u * sizeof(__half) <=
        desc->workspace_bytes) {
      num_splits = desired;
    }
  }

  OnecatStatus st = onecat::comm::p2p_barrier(comm, stream);
  if (st != ONECAT_OK) return st;

  if (num_splits > 1) {
    const size_t total_slots =
        static_cast<size_t>(desc->num_tokens) * static_cast<size_t>(num_splits);
    const size_t lse_bytes =
        (total_slots * 64u * sizeof(float) + 255u) & ~size_t(255u);
    auto* ws = static_cast<uint8_t*>(desc->workspace);
    auto* split_lse = reinterpret_cast<float*>(ws);
    auto* split_o = reinterpret_cast<__half*>(ws + lse_bytes);
    const dim3 grid(static_cast<unsigned int>(desc->num_tokens),
                    static_cast<unsigned int>(num_splits));
    mla_dcp_int8_fused64_hmma_kernel<true, true>
        <<<grid, 512, kDynSmem64, cu_stream>>>(
            nullptr, peers, static_cast<const __half*>(desc->win_ring_fp16),
            static_cast<const __half*>(desc->kv_normed_fp16),
            static_cast<const int8_t*>(desc->comp_cache_i8),
            desc->comp_scales_fp32, desc->block_table, desc->token_to_seq,
            desc->query_start_loc, desc->state_slots, desc->positions,
            desc->topk_indices, split_o, split_lse,
            desc->peer_stride_bytes, desc->num_tokens, desc->token_offset,
            desc->max_blocks_per_seq, desc->block_size, desc->ratio,
            desc->window_size, desc->win_ring_len, desc->topk, 4, 3, 2,
            desc->dcp_rank, desc->virtual_dummy_block, desc->phys_dummy_block,
            desc->softmax_scale, num_splits);
    st = onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_attn_mla_dcp_int8_p2p(splitk)");
    if (st != ONECAT_OK) return st;
    mla_dcp_splitk_reduce_p2p_kernel
        <<<dim3(static_cast<unsigned int>(desc->num_tokens), 64u), 64, 0,
           cu_stream>>>(split_o, split_lse, peers, desc->peer_stride_bytes,
                        desc->num_tokens, desc->dcp_rank, num_splits);
    st = onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_attn_mla_dcp_int8_p2p(reduce)");
    if (st != ONECAT_OK) return st;
  } else {
    mla_dcp_int8_fused64_hmma_kernel<true, false>
        <<<static_cast<unsigned int>(desc->num_tokens), 512, kDynSmem64,
           cu_stream>>>(
            nullptr, peers, static_cast<const __half*>(desc->win_ring_fp16),
            static_cast<const __half*>(desc->kv_normed_fp16),
            static_cast<const int8_t*>(desc->comp_cache_i8),
            desc->comp_scales_fp32, desc->block_table, desc->token_to_seq,
            desc->query_start_loc, desc->state_slots, desc->positions,
            desc->topk_indices, nullptr, nullptr,
            desc->peer_stride_bytes, desc->num_tokens, desc->token_offset,
            desc->max_blocks_per_seq, desc->block_size, desc->ratio,
            desc->window_size, desc->win_ring_len, desc->topk, 4, 3, 2,
            desc->dcp_rank, desc->virtual_dummy_block, desc->phys_dummy_block,
            desc->softmax_scale, 1);
    st = onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_attn_mla_dcp_int8_p2p");
    if (st != ONECAT_OK) return st;
  }
  return onecat::comm::p2p_barrier(comm, stream);
}

}  // extern "C"
