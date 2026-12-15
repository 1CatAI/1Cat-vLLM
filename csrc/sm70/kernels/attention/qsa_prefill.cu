// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Attention: QSA Sparse Prefill (Page-16 Union Plan +
// BN=64 16-Warp Split-D HMMA884 Forward). Zero getenv, regs <= 128, lmem == 0.

#include "qsa_common.cuh"

#include <atomic>

namespace {

// ============================================================================
// 1A-2. SOTA Volta SM70 HMMA884 QSA Sparse Prefill: Page-16 Union Plan +
//       BN=64 16-Warp Split-D Forward (absorbed from v1.6.1 flashnext_prefill)
//       - Groups 16 query tokens x 4 heads = 64 Q rows per CTA (16x less KV!)
//       - BN=64 = 4 page16s per tile, 8-way XOR bank-conflict-free KV SMEM
//       - Optional fused q_gate sigmoid epilogue, regs <= 128, LOCAL == 0!
// ============================================================================

__global__ __launch_bounds__(256, 2) void qsa_sparse_page16_union_plan_kernel(
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ topk_pages,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_positions,
    int32_t* __restrict__ group_phys, int32_t* __restrict__ group_lp,
    uint16_t* __restrict__ group_qmask, int32_t* __restrict__ group_num_pages,
    int32_t num_seqs, int32_t num_tokens, int32_t topk_num_pages,
    int32_t max_blocks_per_seq, int32_t max_union_pages) {
  constexpr unsigned long long kEmptyKey = 0xFFFFFFFFFFFFFFFFULL;
  __shared__ unsigned long long s_keys[kQsaUnionHashCap];    // 32,768 B
  __shared__ uint32_t s_masks[kQsaUnionHashCap / 2];         //  8,192 B
  __shared__ uint32_t s_count;                               //      4 B
  // Total static SMEM = 40,964 B <= 48 KiB.

  const int32_t group_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t q_tok_base = group_idx * 16;
  const int32_t q_cnt =
      (q_tok_base + 16 <= num_tokens) ? 16 : (num_tokens - q_tok_base);
  if (q_cnt <= 0) {
    if (tid == 0) {
      group_num_pages[group_idx] = 0;
    }
    return;
  }

#pragma unroll 4
  for (int32_t i = tid; i < kQsaUnionHashCap; i += 256) {
    s_keys[i] = kEmptyKey;
  }
#pragma unroll 4
  for (int32_t i = tid; i < kQsaUnionHashCap / 2; i += 256) {
    s_masks[i] = 0u;
  }
  if (tid == 0) {
    s_count = 0u;
  }
  __syncthreads();

  const int32_t total_pairs = q_cnt * topk_num_pages;
  for (int32_t idx = tid; idx < total_pairs; idx += 256) {
    const int32_t ql = idx / topk_num_pages;
    const int32_t p = idx - ql * topk_num_pages;
    const int32_t tok = q_tok_base + ql;
    const int32_t seq = __ldg(token_to_seq + tok);
    if (seq < 0 || seq >= num_seqs) {
      continue;
    }
    const int32_t seq_len = __ldg(seq_lens + seq);
    const int32_t q_pos = __ldg(query_positions + tok);
    const int32_t max_valid_pos = (q_pos + 1 < seq_len) ? (q_pos + 1) : seq_len;
    if (max_valid_pos <= 0) {
      continue;
    }
    const int32_t logical_page =
        __ldg(topk_pages + static_cast<int64_t>(tok) * topk_num_pages + p);
    if (logical_page < 0 || logical_page >= max_blocks_per_seq ||
        (logical_page << 4) >= max_valid_pos) {
      continue;
    }
    const int32_t phys_block = __ldg(
        block_table + static_cast<int64_t>(seq) * max_blocks_per_seq +
        logical_page);
    if (phys_block < 0) {
      continue;
    }

    const unsigned long long key =
        (static_cast<unsigned long long>(static_cast<uint32_t>(phys_block))
         << 32) |
        static_cast<unsigned long long>(static_cast<uint32_t>(logical_page));
    uint32_t slot =
        (static_cast<uint32_t>(phys_block) * 2654435761u ^
         static_cast<uint32_t>(logical_page) * 2246822519u) &
        static_cast<uint32_t>(kQsaUnionHashMask);
    for (int32_t probe = 0; probe < kQsaUnionHashCap; ++probe) {
      unsigned long long cur = s_keys[slot];
      if (cur == key) {
        atomicOr(&s_masks[slot >> 1],
                 (1u << static_cast<uint32_t>(ql)) << ((slot & 1u) << 4));
        break;
      }
      if (cur == kEmptyKey) {
        const unsigned long long prev = atomicCAS(&s_keys[slot], kEmptyKey, key);
        if (prev == kEmptyKey || prev == key) {
          atomicOr(&s_masks[slot >> 1],
                   (1u << static_cast<uint32_t>(ql)) << ((slot & 1u) << 4));
          break;
        }
      }
      slot = (slot + 1u) & static_cast<uint32_t>(kQsaUnionHashMask);
    }
  }
  __syncthreads();

  int32_t* out_phys =
      group_phys + static_cast<int64_t>(group_idx) * max_union_pages;
  int32_t* out_lp =
      group_lp + static_cast<int64_t>(group_idx) * max_union_pages;
  uint16_t* out_qmask =
      group_qmask + static_cast<int64_t>(group_idx) * max_union_pages;

  for (int32_t i = tid; i < kQsaUnionHashCap; i += 256) {
    const unsigned long long k = s_keys[i];
    const bool active = (k != kEmptyKey);
    const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, active);
    if (ballot != 0u) {
      uint32_t base = 0u;
      if (lane == 0) {
        base = atomicAdd(&s_count, static_cast<uint32_t>(__popc(ballot)));
      }
      base = __shfl_sync(0xFFFFFFFFu, base, 0);
      if (active) {
        const uint32_t dst =
            base + static_cast<uint32_t>(
                       __popc(ballot & ((1u << static_cast<uint32_t>(lane)) - 1u)));
        if (static_cast<int32_t>(dst) < max_union_pages) {
          out_phys[dst] = static_cast<int32_t>(k >> 32);
          out_lp[dst] = static_cast<int32_t>(k & 0xFFFFFFFFULL);
          out_qmask[dst] = static_cast<uint16_t>(
              (s_masks[i >> 1] >> ((i & 1) << 4)) & 0xFFFFu);
        }
      }
    }
  }
  __syncthreads();

  if (tid == 0) {
    const int32_t cnt = static_cast<int32_t>(s_count);
    group_num_pages[group_idx] =
        (cnt < max_union_pages) ? cnt : max_union_pages;
  }
}

struct SmemQsaPage16Bn64 {
  alignas(16) __half Q[64][264];    // 33,792 B
  alignas(16) uint4 KV[64][32];     // 32,768 B (XOR-swizzled: 0-conflict QK/PV)
  alignas(16) float S_lo[64][64];   // 16,384 B
  alignas(16) __half P[64][72];     //  9,216 B
  alignas(16) float alpha[64];      //    256 B
  alignas(16) int32_t q_lim[16];    //     64 B
  alignas(16) int32_t pb[2][4];     //     32 B
  alignas(16) int32_t lp_base[2][4];//     32 B
  alignas(16) int32_t max_off[2][4];//     32 B
  alignas(16) uint16_t qmask[2][4]; //     16 B
};  // 92,592 B <= 98,304 B (96 KiB Volta max dynamic SMEM)

__device__ __forceinline__ half2 gate_half2_val(float o0, float o1,
                                                const __half* gate_ptr) {
  if (gate_ptr != nullptr) {
    const half2 g = __ldg(reinterpret_cast<const half2*>(gate_ptr));
    o0 = __half2float(__float2half_rn(o0)) / (1.0f + __expf(-__low2float(g)));
    o1 = __half2float(__float2half_rn(o1)) / (1.0f + __expf(-__high2float(g)));
  }
  return __floats2half2_rn(o0, o1);
}

__global__ __launch_bounds__(512, 1) void qsa_sparse_page16_union_bn64_d256_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, const __half* __restrict__ q_gate,
    __half* __restrict__ output, const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_positions,
    const int32_t* __restrict__ group_phys,
    const int32_t* __restrict__ group_lp,
    const uint16_t* __restrict__ group_qmask,
    const int32_t* __restrict__ group_num_pages, int32_t num_seqs,
    int32_t num_tokens, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t max_union_pages, float log2_scale) {
  constexpr int kThreads = 512;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto& smem = *reinterpret_cast<SmemQsaPage16Bn64*>(smem_raw);

  const int32_t group_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t group_linear = static_cast<int32_t>(blockIdx.y);
  const int32_t gqa_ratio = num_q_heads / num_kv_heads;
  const int32_t groups_per_kv = gqa_ratio >> 2;
  const int32_t kv_h = group_linear / groups_per_kv;
  const int32_t sub_group = group_linear - kv_h * groups_per_kv;
  const int32_t q_head_base = kv_h * gqa_ratio + sub_group * 4;
  const int32_t q_tok_base = group_idx * 16;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t wid = tid >> 5;   // 0..15
  const int32_t d_half = wid >> 3;  // 0 or 1
  const int32_t d_base = d_half * 128;
  const int32_t q_w = wid & 7;    // 0..7 (each warp covers 2 query tokens x 4 heads)

  // Stage per-query causal token limits into SMEM.
  if (tid < 16) {
    const int32_t tok = q_tok_base + tid;
    int32_t lim = 0;
    if (tok < num_tokens) {
      const int32_t seq = __ldg(token_to_seq + tok);
      const int32_t slen =
          (seq >= 0 && seq < num_seqs) ? __ldg(seq_lens + seq) : 0;
      const int32_t qpos = __ldg(query_positions + tok);
      lim = (qpos + 1 < slen) ? (qpos + 1) : slen;
      if (lim < 0) lim = 0;
    }
    smem.q_lim[tid] = lim;
  }

  // Load Q[64][256] (2048 uint4s / 512 threads = 4 uint4s/thread, coalesced).
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    const int32_t vid = tid + i * kThreads;
    const int32_t qr = vid >> 5;
    const int32_t dc8 = (vid & 31) * 8;
    const int32_t q_loc = qr >> 2;
    const int32_t h_loc = qr & 3;
    const int32_t tok = q_tok_base + q_loc;
    uint4 qv = make_uint4(0u, 0u, 0u, 0u);
    if (tok < num_tokens) {
      const int64_t q_off =
          (static_cast<int64_t>(tok) * num_q_heads + (q_head_base + h_loc)) *
              256 +
          dc8;
      qv = __ldg(reinterpret_cast<const uint4*>(q + q_off));
    }
    *reinterpret_cast<uint4*>(&smem.Q[qr][dc8]) = qv;
  }

  const int32_t num_pages = __ldg(group_num_pages + group_idx);
  const int32_t* g_phys_row =
      group_phys + static_cast<int64_t>(group_idx) * max_union_pages;
  const int32_t* g_lp_row =
      group_lp + static_cast<int64_t>(group_idx) * max_union_pages;
  const uint16_t* g_qmask_row =
      group_qmask + static_cast<int64_t>(group_idx) * max_union_pages;

  __syncthreads();  // Ensure smem.q_lim[0..15] is visible to decode_pages!

  auto decode_pages = [&](int32_t buf_idx, int32_t page_base) {
    if (tid < 4) {
      const int32_t pi = page_base + tid;
      if (pi < num_pages) {
        const uint16_t mk = __ldg(g_qmask_row + pi);
        smem.qmask[buf_idx][tid] = mk;
        if (mk != 0u) {
          const int32_t pb = __ldg(g_phys_row + pi);
          const int32_t lpb = __ldg(g_lp_row + pi) << 4;
          smem.pb[buf_idx][tid] = pb;
          smem.lp_base[buf_idx][tid] = lpb;
          int32_t m_off = 0;
          uint32_t bits = static_cast<uint32_t>(mk);
          while (bits != 0u) {
            const int32_t ql = __ffs(bits) - 1;
            bits &= bits - 1u;
            const int32_t rem = smem.q_lim[ql] - lpb;
            if (rem > m_off) m_off = rem;
          }
          if (m_off > 16) m_off = 16;
          smem.max_off[buf_idx][tid] = m_off;
        } else {
          smem.pb[buf_idx][tid] = -1;
          smem.lp_base[buf_idx][tid] = 0x3FFFFFFF;
          smem.max_off[buf_idx][tid] = 0;
        }
      } else {
        smem.qmask[buf_idx][tid] = 0u;
        smem.pb[buf_idx][tid] = -1;
        smem.lp_base[buf_idx][tid] = 0x3FFFFFFF;
        smem.max_off[buf_idx][tid] = 0;
      }
    }
  };

  auto prefetch_full_kv = [&](const __half* cache, int32_t buf_idx,
                              uint4 (&r4)[4]) {
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
      const int32_t vid = tid + i * kThreads;
      const int32_t tok64 = vid >> 5;
      const int32_t dc8 = (vid & 31) * 8;
      const int32_t p_loc = tok64 >> 4;
      const int32_t off16 = tok64 & 15;
      const int32_t pb = smem.pb[buf_idx][p_loc];
      uint4 val = make_uint4(0u, 0u, 0u, 0u);
      if (pb >= 0 && off16 < smem.max_off[buf_idx][p_loc]) {
        const int64_t kv_elem =
            ((static_cast<int64_t>(pb) * 16 + off16) * num_kv_heads + kv_h) *
                256 +
            dc8;
        val = __ldg(reinterpret_cast<const uint4*>(cache + kv_elem));
      }
      r4[i] = val;
    }
  };

  auto store_full_kv = [&](const uint4 (&r4)[4]) {
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
      const int32_t vid = tid + i * kThreads;
      const int32_t tok64 = vid >> 5;
      const int32_t col_u4 = vid & 31;
      smem.KV[tok64][qsa_kv_swz_u4(tok64, col_u4)] = r4[i];
    }
  };

  uint4 kv_r[4];
  if (num_pages > 0) {
    decode_pages(0, 0);
  }
  __syncthreads();
  if (num_pages > 0) {
    prefetch_full_kv(k_cache, 0, kv_r);
    store_full_kv(kv_r);
  }
  __syncthreads();

  const int32_t mma_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int32_t quad = (lane >> 2) & 3;
  const int32_t r0 = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int32_t c_lo = quad * 8 + (lane & 2);
  const int32_t q_loc_w = q_w * 2 + (lane >> 4);
  const int32_t qr_w = q_w * 8 + mma_row;
  const int32_t kn_w0 = quad * 8 + mma_row;
  const int32_t kn_w1 = 32 + kn_w0;
  const int32_t vk = lane & 3;
  const int32_t vn_u2 = (lane & 16) ? 1 : 0;
  const int32_t d_u4_base = d_half * 16;
  const int32_t row0_g = q_w * 8 + r0;
  const int32_t row2_g = row0_g + 2;

  float rmax0 = -1e30f, rmax2 = -1e30f;
  float rsum0 = 0.0f, rsum2 = 0.0f;
  float O[4][8] = {};

  for (int32_t page_base = 0; page_base < num_pages; page_base += 4) {
    const int32_t cur = (page_base >> 2) & 1;
    const int32_t nxt = cur ^ 1;
    const int32_t next_pb = page_base + 4;

    const uint32_t wmask =
        (static_cast<uint32_t>(smem.qmask[cur][0]) |
         static_cast<uint32_t>(smem.qmask[cur][1]) |
         static_cast<uint32_t>(smem.qmask[cur][2]) |
         static_cast<uint32_t>(smem.qmask[cur][3])) >>
        (q_w * 2);
    const bool warp_active = ((wmask & 3u) != 0u);

    // Stage 1: Prefetch V[64][256] overlapped with 16-warp Split-D QK MMA.
    prefetch_full_kv(v_cache, cur, kv_r);
    float s0[8] = {};
    float s1[8] = {};
    if (warp_active) {
#pragma unroll 1
      for (int32_t k_u4 = 0; k_u4 < 16; ++k_u4) {
        const int32_t c_u4 = d_u4_base + k_u4;
        const uint4 qa =
            *reinterpret_cast<const uint4*>(&smem.Q[qr_w][c_u4 * 8]);
        const uint4 kb0 = smem.KV[kn_w0][qsa_kv_swz_u4(kn_w0, c_u4)];
        const uint4 kb1 = smem.KV[kn_w1][qsa_kv_swz_u4(kn_w1, c_u4)];
        qsa_mma_m8n8k4_rc(s0, qa.x, qa.y, kb0.x, kb0.y);
        qsa_mma_m8n8k4_rc(s1, qa.x, qa.y, kb1.x, kb1.y);
        qsa_mma_m8n8k4_rc(s0, qa.z, qa.w, kb0.z, kb0.w);
        qsa_mma_m8n8k4_rc(s1, qa.z, qa.w, kb1.z, kb1.w);
      }
      if (d_half == 0) {
        const int32_t c_hi = c_lo + 4;
        *reinterpret_cast<float2*>(&smem.S_lo[row0_g][c_lo]) =
            make_float2(s0[0], s0[1]);
        *reinterpret_cast<float2*>(&smem.S_lo[row0_g][c_hi]) =
            make_float2(s0[4], s0[5]);
        *reinterpret_cast<float2*>(&smem.S_lo[row2_g][c_lo]) =
            make_float2(s0[2], s0[3]);
        *reinterpret_cast<float2*>(&smem.S_lo[row2_g][c_hi]) =
            make_float2(s0[6], s0[7]);
        *reinterpret_cast<float2*>(&smem.S_lo[row0_g][32 + c_lo]) =
            make_float2(s1[0], s1[1]);
        *reinterpret_cast<float2*>(&smem.S_lo[row0_g][32 + c_hi]) =
            make_float2(s1[4], s1[5]);
        *reinterpret_cast<float2*>(&smem.S_lo[row2_g][32 + c_lo]) =
            make_float2(s1[2], s1[3]);
        *reinterpret_cast<float2*>(&smem.S_lo[row2_g][32 + c_hi]) =
            make_float2(s1[6], s1[7]);
      }
    }
    if (next_pb < num_pages) {
      decode_pages(nxt, next_pb);
    }
    __syncthreads();

    // Stage 2: Commit V[64][256] into KV + d_half=1 computes 64-key softmax.
    store_full_kv(kv_r);
    if (d_half == 1 && warp_active) {
      const int32_t c_hi = c_lo + 4;
      const int32_t pg0 = quad >> 1;
      const int32_t pg1 = 2 + pg0;
      const int32_t off_lo = c_lo & 15;
      const int32_t my_q_lim = smem.q_lim[q_loc_w];
      const bool sel0 =
          ((static_cast<uint32_t>(smem.qmask[cur][pg0]) >> q_loc_w) & 1u) != 0u;
      const bool sel1 =
          ((static_cast<uint32_t>(smem.qmask[cur][pg1]) >> q_loc_w) & 1u) != 0u;
      const int32_t rem0 = sel0 ? (my_q_lim - smem.lp_base[cur][pg0]) : 0;
      const int32_t rem1 = sel1 ? (my_q_lim - smem.lp_base[cur][pg1]) : 0;

      const uint32_t vmask =
          ((off_lo + 0 < rem0) ? 1u : 0u) | ((off_lo + 1 < rem0) ? 2u : 0u) |
          ((off_lo + 4 < rem0) ? 4u : 0u) | ((off_lo + 5 < rem0) ? 8u : 0u) |
          ((off_lo + 0 < rem1) ? 16u : 0u) | ((off_lo + 1 < rem1) ? 32u : 0u) |
          ((off_lo + 4 < rem1) ? 64u : 0u) | ((off_lo + 5 < rem1) ? 128u : 0u);

      float2 lo = *reinterpret_cast<const float2*>(&smem.S_lo[row0_g][c_lo]);
      s0[0] = (vmask & 1u) ? ((s0[0] + lo.x) * log2_scale) : -1e30f;
      s0[1] = (vmask & 2u) ? ((s0[1] + lo.y) * log2_scale) : -1e30f;
      lo = *reinterpret_cast<const float2*>(&smem.S_lo[row0_g][c_hi]);
      s0[4] = (vmask & 4u) ? ((s0[4] + lo.x) * log2_scale) : -1e30f;
      s0[5] = (vmask & 8u) ? ((s0[5] + lo.y) * log2_scale) : -1e30f;
      lo = *reinterpret_cast<const float2*>(&smem.S_lo[row2_g][c_lo]);
      s0[2] = (vmask & 1u) ? ((s0[2] + lo.x) * log2_scale) : -1e30f;
      s0[3] = (vmask & 2u) ? ((s0[3] + lo.y) * log2_scale) : -1e30f;
      lo = *reinterpret_cast<const float2*>(&smem.S_lo[row2_g][c_hi]);
      s0[6] = (vmask & 4u) ? ((s0[6] + lo.x) * log2_scale) : -1e30f;
      s0[7] = (vmask & 8u) ? ((s0[7] + lo.y) * log2_scale) : -1e30f;

      lo = *reinterpret_cast<const float2*>(&smem.S_lo[row0_g][32 + c_lo]);
      s1[0] = (vmask & 16u) ? ((s1[0] + lo.x) * log2_scale) : -1e30f;
      s1[1] = (vmask & 32u) ? ((s1[1] + lo.y) * log2_scale) : -1e30f;
      lo = *reinterpret_cast<const float2*>(&smem.S_lo[row0_g][32 + c_hi]);
      s1[4] = (vmask & 64u) ? ((s1[4] + lo.x) * log2_scale) : -1e30f;
      s1[5] = (vmask & 128u) ? ((s1[5] + lo.y) * log2_scale) : -1e30f;
      lo = *reinterpret_cast<const float2*>(&smem.S_lo[row2_g][32 + c_lo]);
      s1[2] = (vmask & 16u) ? ((s1[2] + lo.x) * log2_scale) : -1e30f;
      s1[3] = (vmask & 32u) ? ((s1[3] + lo.y) * log2_scale) : -1e30f;
      lo = *reinterpret_cast<const float2*>(&smem.S_lo[row2_g][32 + c_hi]);
      s1[6] = (vmask & 64u) ? ((s1[6] + lo.x) * log2_scale) : -1e30f;
      s1[7] = (vmask & 128u) ? ((s1[7] + lo.y) * log2_scale) : -1e30f;

      float cur_m0 = fmaxf(fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s0[4], s0[5])),
                           fmaxf(fmaxf(s1[0], s1[1]), fmaxf(s1[4], s1[5])));
      float cur_m2 = fmaxf(fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s0[6], s0[7])),
                           fmaxf(fmaxf(s1[2], s1[3]), fmaxf(s1[6], s1[7])));
      cur_m0 = fmaxf(cur_m0, __shfl_xor_sync(0xffffffffu, cur_m0, 2));
      cur_m0 = fmaxf(cur_m0, __shfl_xor_sync(0xffffffffu, cur_m0, 4));
      cur_m0 = fmaxf(cur_m0, __shfl_xor_sync(0xffffffffu, cur_m0, 8));
      cur_m2 = fmaxf(cur_m2, __shfl_xor_sync(0xffffffffu, cur_m2, 2));
      cur_m2 = fmaxf(cur_m2, __shfl_xor_sync(0xffffffffu, cur_m2, 4));
      cur_m2 = fmaxf(cur_m2, __shfl_xor_sync(0xffffffffu, cur_m2, 8));

      const bool has0 = (cur_m0 > -1e29f);
      const bool has2 = (cur_m2 > -1e29f);
      const float new_m0 = has0 ? fmaxf(rmax0, cur_m0) : rmax0;
      const float new_m2 = has2 ? fmaxf(rmax2, cur_m2) : rmax2;
      const float alpha0 =
          (has0 && rmax0 > -1e29f) ? qsa_fast_exp2(rmax0 - new_m0) : 1.0f;
      const float alpha2 =
          (has2 && rmax2 > -1e29f) ? qsa_fast_exp2(rmax2 - new_m2) : 1.0f;

      if (quad == 0 && (lane & 2) == 0) {
        smem.alpha[row0_g] = alpha0;
        smem.alpha[row2_g] = alpha2;
      }

      float sum0 = 0.0f;
      float sum2 = 0.0f;
      {
        const float p0 =
            ((vmask & 1u) && has0) ? qsa_fast_exp2(s0[0] - new_m0) : 0.0f;
        const float p1 =
            ((vmask & 2u) && has0) ? qsa_fast_exp2(s0[1] - new_m0) : 0.0f;
        const float p4 =
            ((vmask & 4u) && has0) ? qsa_fast_exp2(s0[4] - new_m0) : 0.0f;
        const float p5 =
            ((vmask & 8u) && has0) ? qsa_fast_exp2(s0[5] - new_m0) : 0.0f;
        *reinterpret_cast<half2*>(&smem.P[row0_g][c_lo]) =
            __floats2half2_rn(p0, p1);
        *reinterpret_cast<half2*>(&smem.P[row0_g][c_hi]) =
            __floats2half2_rn(p4, p5);
        sum0 += (p0 + p1) + (p4 + p5);
      }
      {
        const float p2 =
            ((vmask & 1u) && has2) ? qsa_fast_exp2(s0[2] - new_m2) : 0.0f;
        const float p3 =
            ((vmask & 2u) && has2) ? qsa_fast_exp2(s0[3] - new_m2) : 0.0f;
        const float p6 =
            ((vmask & 4u) && has2) ? qsa_fast_exp2(s0[6] - new_m2) : 0.0f;
        const float p7 =
            ((vmask & 8u) && has2) ? qsa_fast_exp2(s0[7] - new_m2) : 0.0f;
        *reinterpret_cast<half2*>(&smem.P[row2_g][c_lo]) =
            __floats2half2_rn(p2, p3);
        *reinterpret_cast<half2*>(&smem.P[row2_g][c_hi]) =
            __floats2half2_rn(p6, p7);
        sum2 += (p2 + p3) + (p6 + p7);
      }
      {
        const float p0 =
            ((vmask & 16u) && has0) ? qsa_fast_exp2(s1[0] - new_m0) : 0.0f;
        const float p1 =
            ((vmask & 32u) && has0) ? qsa_fast_exp2(s1[1] - new_m0) : 0.0f;
        const float p4 =
            ((vmask & 64u) && has0) ? qsa_fast_exp2(s1[4] - new_m0) : 0.0f;
        const float p5 =
            ((vmask & 128u) && has0) ? qsa_fast_exp2(s1[5] - new_m0) : 0.0f;
        *reinterpret_cast<half2*>(&smem.P[row0_g][32 + c_lo]) =
            __floats2half2_rn(p0, p1);
        *reinterpret_cast<half2*>(&smem.P[row0_g][32 + c_hi]) =
            __floats2half2_rn(p4, p5);
        sum0 += (p0 + p1) + (p4 + p5);
      }
      {
        const float p2 =
            ((vmask & 16u) && has2) ? qsa_fast_exp2(s1[2] - new_m2) : 0.0f;
        const float p3 =
            ((vmask & 32u) && has2) ? qsa_fast_exp2(s1[3] - new_m2) : 0.0f;
        const float p6 =
            ((vmask & 64u) && has2) ? qsa_fast_exp2(s1[6] - new_m2) : 0.0f;
        const float p7 =
            ((vmask & 128u) && has2) ? qsa_fast_exp2(s1[7] - new_m2) : 0.0f;
        *reinterpret_cast<half2*>(&smem.P[row2_g][32 + c_lo]) =
            __floats2half2_rn(p2, p3);
        *reinterpret_cast<half2*>(&smem.P[row2_g][32 + c_hi]) =
            __floats2half2_rn(p6, p7);
        sum2 += (p2 + p3) + (p6 + p7);
      }

      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 4);
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 8);
      sum2 += __shfl_xor_sync(0xffffffffu, sum2, 2);
      sum2 += __shfl_xor_sync(0xffffffffu, sum2, 4);
      sum2 += __shfl_xor_sync(0xffffffffu, sum2, 8);

      rsum0 = rsum0 * alpha0 + sum0;
      rsum2 = rsum2 * alpha2 + sum2;
      rmax0 = new_m0;
      rmax2 = new_m2;

      if (alpha0 != 1.0f || alpha2 != 1.0f) {
#pragma unroll
        for (int32_t db = 0; db < 4; ++db) {
          O[db][0] *= alpha0;
          O[db][1] *= alpha0;
          O[db][4] *= alpha0;
          O[db][5] *= alpha0;
          O[db][2] *= alpha2;
          O[db][3] *= alpha2;
          O[db][6] *= alpha2;
          O[db][7] *= alpha2;
        }
      }
    }
    __syncthreads();

    // Stage 3: Prefetch NEXT K[64][256] overlapped with 16-warp Split-D PV MMA.
    if (next_pb < num_pages) {
      prefetch_full_kv(k_cache, nxt, kv_r);
    }
    if (warp_active) {
      if (d_half == 0) {
        const float alpha0 = smem.alpha[row0_g];
        const float alpha2 = smem.alpha[row2_g];
        if (alpha0 != 1.0f || alpha2 != 1.0f) {
#pragma unroll
          for (int32_t db = 0; db < 4; ++db) {
            O[db][0] *= alpha0;
            O[db][1] *= alpha0;
            O[db][4] *= alpha0;
            O[db][5] *= alpha0;
            O[db][2] *= alpha2;
            O[db][3] *= alpha2;
            O[db][6] *= alpha2;
            O[db][7] *= alpha2;
          }
        }
      }
#pragma unroll 1
      for (int32_t k = 0; k < 64; k += 4) {
        const uint2 pa =
            *reinterpret_cast<const uint2*>(&smem.P[q_w * 8 + mma_row][k]);
        const int32_t tv = k + vk;
#pragma unroll
        for (int32_t db = 0; db < 4; ++db) {
          const int32_t col_u4 = qsa_kv_swz_u4(tv, d_u4_base + db * 4 + quad);
          const uint2 vb =
              reinterpret_cast<const uint2*>(&smem.KV[tv][col_u4])[vn_u2];
          qsa_mma_m8n8k4_rr(O[db], pa.x, pa.y, vb.x, vb.y);
        }
      }
    }
    if (next_pb < num_pages) {
      __syncthreads();
      store_full_kv(kv_r);
      __syncthreads();
    }
  }

  if (d_half == 1 && quad == 0 && (lane & 2) == 0) {
    smem.alpha[row0_g] = (rsum0 > 0.0f) ? (1.0f / rsum0) : 0.0f;
    smem.alpha[row2_g] = (rsum2 > 0.0f) ? (1.0f / rsum2) : 0.0f;
  }
  __syncthreads();

  const int32_t out_tok = q_tok_base + q_loc_w;
  if (out_tok >= num_tokens) {
    return;
  }
  const float inv0 = smem.alpha[row0_g];
  const float inv2 = smem.alpha[row2_g];
  const int32_t h0 = r0 & 3;
  const int32_t h2 = (r0 + 2) & 3;
  const int64_t off0 =
      (static_cast<int64_t>(out_tok) * num_q_heads + (q_head_base + h0)) * 256 +
      d_base;
  const int64_t off2 =
      (static_cast<int64_t>(out_tok) * num_q_heads + (q_head_base + h2)) * 256 +
      d_base;
  __half* out0 = output + off0;
  __half* out2 = output + off2;
  const __half* g0 = (q_gate != nullptr) ? (q_gate + off0) : nullptr;
  const __half* g2 = (q_gate != nullptr) ? (q_gate + off2) : nullptr;

#pragma unroll
  for (int32_t db = 0; db < 4; ++db) {
    const int32_t d_lo = db * 32 + c_lo;
    const int32_t d_hi = d_lo + 4;
    *reinterpret_cast<half2*>(out0 + d_lo) = gate_half2_val(
        O[db][0] * inv0, O[db][1] * inv0, g0 ? (g0 + d_lo) : nullptr);
    *reinterpret_cast<half2*>(out0 + d_hi) = gate_half2_val(
        O[db][4] * inv0, O[db][5] * inv0, g0 ? (g0 + d_hi) : nullptr);
    *reinterpret_cast<half2*>(out2 + d_lo) = gate_half2_val(
        O[db][2] * inv2, O[db][3] * inv2, g2 ? (g2 + d_lo) : nullptr);
    *reinterpret_cast<half2*>(out2 + d_hi) = gate_half2_val(
        O[db][6] * inv2, O[db][7] * inv2, g2 ? (g2 + d_hi) : nullptr);
  }
}


}  // namespace

namespace onecat::qsa_detail {

OnecatStatus launch_qsa_sparse_prefill_union_d256(
    const OnecatQsaSparseAttnDesc* d, const __half* q_gate,
    cudaStream_t stream) {
  const int32_t gqa_ratio = d->num_q_heads / d->num_kv_heads;
  const int32_t groups_per_kv = gqa_ratio >> 2;
  const int32_t num_groups = (d->num_tokens + 15) >> 4;
  int32_t max_union_pages = 16 * d->topk_num_pages;
  if (max_union_pages > kQsaUnionHashCap) {
    max_union_pages = kQsaUnionHashCap;
  }

  const size_t phys_bytes =
      ((static_cast<size_t>(num_groups) * max_union_pages * sizeof(int32_t) +
        255u) &
       ~size_t(255));
  const size_t lp_bytes = phys_bytes;
  const size_t mask_bytes =
      ((static_cast<size_t>(num_groups) * max_union_pages * sizeof(uint16_t) +
        255u) &
       ~size_t(255));
  const size_t cnt_bytes =
      ((static_cast<size_t>(num_groups) * sizeof(int32_t) + 255u) &
       ~size_t(255));
  const size_t need_bytes = phys_bytes + lp_bytes + mask_bytes + cnt_bytes;
  if (d->workspace == nullptr || d->workspace_bytes < need_bytes) {
    onecat::detail::set_last_error(
        "qsa_sparse_prefill_union_d256: workspace too small");
    return ONECAT_ERR_INVALID_ARG;
  }

  auto* base = static_cast<uint8_t*>(d->workspace);
  int32_t* group_phys = reinterpret_cast<int32_t*>(base);
  int32_t* group_lp = reinterpret_cast<int32_t*>(base + phys_bytes);
  uint16_t* group_qmask =
      reinterpret_cast<uint16_t*>(base + phys_bytes + lp_bytes);
  int32_t* group_num_pages =
      reinterpret_cast<int32_t*>(base + phys_bytes + lp_bytes + mask_bytes);

  qsa_sparse_page16_union_plan_kernel<<<static_cast<unsigned int>(num_groups),
                                        256, 0, stream>>>(
      d->block_table, d->topk_pages, d->token_to_seq, d->seq_lens,
      d->query_positions, group_phys, group_lp, group_qmask, group_num_pages,
      d->num_seqs, d->num_tokens, d->topk_num_pages, d->max_blocks_per_seq,
      max_union_pages);
  OnecatStatus st = onecat::detail::check_cuda(
      cudaGetLastError(), "qsa_sparse_prefill_union(plan)");
  if (st != ONECAT_OK) {
    return st;
  }

  static std::atomic<uint32_t> s_attr_mask{0u};
  int dev = 0;
  cudaGetDevice(&dev);
  if (dev >= 0 && dev < 16) {
    const uint32_t bit = 1u << static_cast<unsigned int>(dev);
    if ((s_attr_mask.load(std::memory_order_acquire) & bit) == 0u) {
      cudaFuncSetAttribute(qsa_sparse_page16_union_bn64_d256_kernel,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           static_cast<int>(sizeof(SmemQsaPage16Bn64)));
      cudaFuncSetAttribute(qsa_sparse_page16_union_bn64_d256_kernel,
                           cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      s_attr_mask.fetch_or(bit, std::memory_order_release);
    }
  }

  const dim3 fwd_grid(static_cast<unsigned int>(num_groups),
                      static_cast<unsigned int>(d->num_kv_heads * groups_per_kv),
                      1u);
  const float log2_scale = d->softmax_scale * 1.4426950408889634074f;
  qsa_sparse_page16_union_bn64_d256_kernel<<<
      fwd_grid, 512, sizeof(SmemQsaPage16Bn64), stream>>>(
      static_cast<const __half*>(d->q), static_cast<const __half*>(d->k_cache),
      static_cast<const __half*>(d->v_cache), q_gate,
      static_cast<__half*>(d->output), d->token_to_seq, d->seq_lens,
      d->query_positions, group_phys, group_lp, group_qmask, group_num_pages,
      d->num_seqs, d->num_tokens, d->num_q_heads, d->num_kv_heads,
      max_union_pages, log2_scale);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "qsa_sparse_prefill_union(fwd_bn64)");
}


}  // namespace onecat::qsa_detail

// ============================================================================
// Public C ABI Export
// ============================================================================

extern "C" {

OnecatStatus onecat_qsa_sparse_prefill_union_d256_fp16(
    OnecatSession sess, const OnecatQsaSparseAttnDesc* desc, const void* q_gate,
    OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_qsa_sparse_prefill_union_d256_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_seqs == 0 || desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  if (desc->head_dim != 256 || desc->block_size != 16 ||
      desc->kv_codec != ONECAT_KV_FP16 || desc->num_kv_heads <= 0 ||
      (desc->num_q_heads % (desc->num_kv_heads * 4)) != 0 ||
      desc->topk_num_pages <= 0 || desc->topk_num_pages > 192) {
    onecat::detail::set_last_error(
        "onecat_qsa_sparse_prefill_union_d256_fp16: unsupported config");
    return ONECAT_ERR_UNSUPPORTED;
  }

  const int target_dev = (sess != nullptr)
                             ? onecat::detail::unwrap_device(sess)
                             : onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(target_dev);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_qsa_sparse_prefill_union_d256_fp16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  return onecat::qsa_detail::launch_qsa_sparse_prefill_union_d256(
      desc, static_cast<const __half*>(q_gate), cu_stream);
}


}  // extern "C"
