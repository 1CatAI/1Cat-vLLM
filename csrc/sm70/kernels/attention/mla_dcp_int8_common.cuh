// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 Attention: Shared SM70 HMMA884 & INT8 Key-Compaction
// Helpers for MLA DCP Attention (local & Direct-P2P Split-K).
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0 on SM70.
#pragma once

#include "comm/comm_internal.hpp"
#include "mla_common.cuh"

namespace onecat::mla_detail {

static __host__ __device__ __forceinline__ int32_t mla_dcp_pow2_shift(int32_t x) {
  int32_t s = 0;
  while ((1 << s) < x && s < 16) ++s;
  return s;
}

static __device__ __forceinline__ int32_t mla_dcp_filter_block(
    int32_t vb, int32_t dcp_mask, int32_t dcp_shift, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block) {
  if (vb < 0) return -1;
  if (vb == virtual_dummy_block) return phys_dummy_block;
  if (dcp_mask == 0) return vb;
  return ((vb & dcp_mask) == dcp_rank) ? (vb >> dcp_shift) : -1;
}

static __device__ __forceinline__ uint4 dequant_i8x8_to_h2x4(uint2 raw8,
                                                             float sc) {
  const int32_t w0 = static_cast<int32_t>(raw8.x),
                w1 = static_cast<int32_t>(raw8.y);
  const half2 h0 = __floats2half2_rn(float(int8_t(w0 & 0xFF)) * sc,
                                     float(int8_t((w0 >> 8) & 0xFF)) * sc);
  const half2 h1 = __floats2half2_rn(float(int8_t((w0 >> 16) & 0xFF)) * sc,
                                     float(int8_t((w0 >> 24) & 0xFF)) * sc);
  const half2 h2 = __floats2half2_rn(float(int8_t(w1 & 0xFF)) * sc,
                                     float(int8_t((w1 >> 8) & 0xFF)) * sc);
  const half2 h3 = __floats2half2_rn(float(int8_t((w1 >> 16) & 0xFF)) * sc,
                                     float(int8_t((w1 >> 24) & 0xFF)) * sc);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2),
                    *reinterpret_cast<const uint32_t*>(&h3));
}

static __device__ __forceinline__ void mla_dcp_compact_keys(
    int lane, int32_t seq, int32_t pos, int32_t slot, int32_t tok,
    int32_t window_size, int32_t ratio, int32_t block_size,
    int32_t max_blocks_per_seq, int32_t topk, int32_t dcp_mask,
    int32_t dcp_shift, int32_t dcp_rank, int32_t virtual_dummy_block,
    int32_t phys_dummy_block, const int8_t* comp_cache_i8,
    const float* comp_scales_fp32, const int32_t* block_table,
    const int32_t* topk_indices, int32_t* s_win_pos, int32_t* s_comp_rows,
    int32_t& s_local_win_n, int32_t& s_local_comp_n) {
  const int32_t win_start = (pos >= window_size) ? (pos - window_size + 1) : 0;
  const int32_t win_cap =
      min((seq >= 0 && pos >= 0 && slot >= 0) ? (pos - win_start + 1) : 0, 128);
  int32_t wn = 0;
  for (int32_t base = 0; base < win_cap; base += 32) {
    const int32_t ki = base + lane;
    const bool take = (ki < win_cap) &&
                      (dcp_mask == 0 || (((ki >> 4) & dcp_mask) == dcp_rank));
    const unsigned mask = __ballot_sync(0xFFFFFFFFu, take);
    if (take) s_win_pos[wn + __popc(mask & ((1u << lane) - 1u))] = win_start + ki;
    wn += __popc(mask);
  }
  if (lane == 0) s_local_win_n = wn;

  int32_t cn = 0;
  const int32_t comp_limit =
      (seq >= 0 && pos >= 0 && ratio > 0) ? ((pos + 1) / ratio) : 0;
  const int32_t comp_bs =
      (ratio > 0) ? max(1, block_size / ratio) : max(1, block_size);
  const int32_t tk_cap =
      (ratio > 0 && comp_cache_i8 != nullptr && comp_scales_fp32 != nullptr &&
       topk_indices != nullptr && comp_limit > 0)
          ? min(topk, 512)
          : 0;
  const int32_t* seq_bt =
      (seq >= 0) ? (block_table + static_cast<int64_t>(seq) * max_blocks_per_seq)
                 : nullptr;
  const int32_t* tok_topk =
      (tk_cap > 0) ? (topk_indices + static_cast<int64_t>(tok) * topk) : nullptr;
  for (int32_t base = 0; base < tk_cap; base += 32) {
    const int32_t i = base + lane;
    int32_t row_idx = -1;
    if (i < tk_cap && seq_bt != nullptr) {
      const int32_t tk = __ldg(tok_topk + i);
      if (tk >= 0 && tk < comp_limit) {
        const int32_t lb = (comp_bs == 8) ? (tk >> 3)
                                          : ((comp_bs == 16) ? (tk >> 4) : (tk / comp_bs));
        const int32_t off = (comp_bs == 8) ? (tk & 7)
                                           : ((comp_bs == 16) ? (tk & 15) : (tk - lb * comp_bs));
        if (lb >= 0 && lb < max_blocks_per_seq) {
          const int32_t pb = mla_dcp_filter_block(
              __ldg(seq_bt + lb), dcp_mask, dcp_shift, dcp_rank,
              virtual_dummy_block, phys_dummy_block);
          if (pb >= 0) row_idx = pb * comp_bs + off;
        }
      }
    }
    const bool take = (row_idx >= 0);
    const unsigned mask = __ballot_sync(0xFFFFFFFFu, take);
    if (take) s_comp_rows[cn + __popc(mask & ((1u << lane) - 1u))] = row_idx;
    cn += __popc(mask);
  }
  if (lane == 0) s_local_comp_n = cn;
}

static __device__ __forceinline__ void mla_mma_m8n8k4_rc(float c[8],
                                                         uint32_t a0,
                                                         uint32_t a1,
                                                         uint32_t b0,
                                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]),
        "+f"(c[6]), "+f"(c[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void mla_mma_m8n8k4_rr(float c[8],
                                                         uint32_t a0,
                                                         uint32_t a1,
                                                         uint32_t b0,
                                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]),
        "+f"(c[6]), "+f"(c[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

struct MlaP2pPeers4 {
  const __half* q[4];
  void* out[4];
  float* lse[4];
};

template <typename T>
static __device__ __forceinline__ T mla_pick4(int g, const T a[4]) {
  return (g == 0) ? a[0] : ((g == 1) ? a[1] : ((g == 2) ? a[2] : a[3]));
}

static __device__ __forceinline__ uint4 mla_ld_cg_v4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

static __device__ __forceinline__ void mla_st_cg_v4(uint4* p, uint4 v) {
  asm volatile("st.global.cg.v4.u32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

static __device__ __forceinline__ void mla_st_cg_f32(float* p, float v) {
  asm volatile("st.global.cg.f32 [%0], %1;" : : "l"(p), "f"(v) : "memory");
}

template <typename KernelFn>
static inline void mla_ensure_max_smem(KernelFn fn, std::atomic<uint32_t>& mask,
                                       uint32_t bit, int bytes) {
  if (bit == 0u || (mask.load(std::memory_order_relaxed) & bit) == 0u) {
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    if (bit != 0u) mask.fetch_or(bit, std::memory_order_relaxed);
  }
}

OnecatStatus launch_mla_dcp_fused64_local(
    const OnecatMlaDcpInt8AttnDesc* desc, int target_dev, int32_t dcp_size,
    int32_t dcp_mask, int32_t dcp_shift, cudaStream_t cu_stream);

void preload_mla_dcp_hmma_p2p_smem(int target_dev);

OnecatStatus launch_mla_dcp_hmma_p2p_out(
    const OnecatMlaDcpInt8AttnDesc* desc, const __half* q_ag_fp16,
    const MlaP2pPeers4& peers, uint8_t* split_ws, size_t split_ws_bytes,
    int target_dev, cudaStream_t cu_stream);

}  // namespace onecat::mla_detail
