// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Attention: Shared Swizzle, KV Staging & SMEM Layouts
// for High-Throughput Volta SM70 HMMA884 RT=4 (BM=32) & RT=6 (BM=48) D=256
// GQA Decode/Verify Kernels (Unified 1-CTA/SM Q-in-Regs 2-Stage FP16/INT8/FP8).
// Zero Torch / Python / getenv. Strictly lmem == 0, stack == 0.
#pragma once

#include <type_traits>

#include "paged_attn_common.cuh"

namespace onecat::paged_attn_hm_detail {

// 0-way bank-conflict GF(2) swizzles for FP16 SMEM KV staging & score/scale
// packing (32 tokens x 256 halves: 0-way on STS.128, QK^T LDS.64, PV LDS.64).
__device__ __forceinline__ int32_t hm_kv16_f16_sw_c4(int32_t tok) {
  return ((tok & 2) << 2) | ((tok & 8) >> 1) | (tok & 1);
}

__device__ __forceinline__ int32_t hm_kv32_f16_sw_c4(int32_t tok) {
  return hm_kv16_f16_sw_c4(tok & 15) ^ ((tok >> 4) << 2);
}

__device__ __forceinline__ int32_t hm_sc_sw_t8(int32_t n_grp) {
  return (n_grp & 1) | ((n_grp & 2) << 1);
}

__device__ __forceinline__ int32_t hm_scale_pack_idx(int32_t tok) {
  return (tok & 24) | ((tok & 2) << 1) | ((tok & 4) >> 1) | (tok & 1);
}

// Exact 2-instruction SM70 biased-u8 -> FP16x2 conversion (0 ULP error for all
// 256 int8 values in [-128, 127]):
//   u = uint8_t(int8_t(v)) ^ 0x80 == v + 128 in [0, 255]
//   0x6400 | u == IEEE-754 binary16(1024 + u) == 1152.0 + v (exact, ULP = 1.0)
//   __hsub2(biased, 0x64806480u) == (1152.0 + v) - 1152.0 == v (bit-exact).
__device__ __forceinline__ uint32_t
hm_i8_biased_u8x2_to_half2(uint32_t w_biased, uint32_t sel) {
  const uint32_t biased = __byte_perm(w_biased, 0x64646464u, sel);
  const uint32_t bias_bits = 0x64806480u;
  const half2 h2 = __hsub2(*reinterpret_cast<const half2*>(&biased),
                           *reinterpret_cast<const half2*>(&bias_bits));
  return *reinterpret_cast<const uint32_t*>(&h2);
}

// Unpacks 4 pre-biased (for INT8, already XORed with 0x80808080) or raw FP8
// bytes into 4 FP16 values (uint2).
template <OnecatKvCodec kCodec>
__device__ __forceinline__ uint2 hm_biased_byte4_to_half4(uint32_t w) {
  if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
    return make_uint2(hm_i8_biased_u8x2_to_half2(w, 0x4140u),
                      hm_i8_biased_u8x2_to_half2(w, 0x4342u));
  } else {
    return make_uint2(e4m3x2_to_half2_div256(w, 0x4140u),
                      e4m3x2_to_half2_div256(w, 0x4342u));
  }
}

// Unpacks 4 raw (unbiased) INT8 or FP8 bytes into 4 FP16 values (uint2).
template <OnecatKvCodec kCodec>
__device__ __forceinline__ uint2 hm_byte4_to_half4(uint32_t w) {
  if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
    return hm_biased_byte4_to_half4<kCodec>(w ^ 0x80808080u);
  } else {
    return hm_biased_byte4_to_half4<kCodec>(w);
  }
}

template <OnecatKvCodec kCodec>
__device__ __forceinline__ uint4 hm_byte8_to_half8_sw(uint32_t w_lo,
                                                      uint32_t w_hi, bool odd) {
  const uint2 h_lo = hm_byte4_to_half4<kCodec>(odd ? w_hi : w_lo);
  const uint2 h_hi = hm_byte4_to_half4<kCodec>(odd ? w_lo : w_hi);
  return make_uint4(h_lo.x, h_lo.y, h_hi.x, h_hi.y);
}

__device__ __forceinline__ uint4 hm_swap_u4_odd(uint4 v, bool odd) {
  return odd ? make_uint4(v.z, v.w, v.x, v.y) : v;
}

__device__ __forceinline__ uint4 hm_load_u4_safe(const __half* p) {
  if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
    return __ldg(reinterpret_cast<const uint4*>(p));
  }
  const half2 h01 = __halves2half2(__ldg(p + 0), __ldg(p + 1));
  const half2 h23 = __halves2half2(__ldg(p + 2), __ldg(p + 3));
  const half2 h45 = __halves2half2(__ldg(p + 4), __ldg(p + 5));
  const half2 h67 = __halves2half2(__ldg(p + 6), __ldg(p + 7));
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                    *reinterpret_cast<const uint32_t*>(&h23),
                    *reinterpret_cast<const uint32_t*>(&h45),
                    *reinterpret_cast<const uint32_t*>(&h67));
}

__device__ __forceinline__ void hm_store_u4_safe(__half* dst, uint4 val) {
  if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
    *reinterpret_cast<uint4*>(dst) = val;
  } else {
    const __half* src_h = reinterpret_cast<const __half*>(&val);
    for (int32_t j = 0; j < 8; ++j) {
      dst[j] = src_h[j];
    }
  }
}

__device__ __forceinline__ uint4 hm_apply_gate_u4(uint4 val,
                                                  const __half* gp) {
  const uint4 g4 = hm_load_u4_safe(gp);
  return make_uint4(paged_attn_gate_pair_u32(val.x, g4.x),
                    paged_attn_gate_pair_u32(val.y, g4.y),
                    paged_attn_gate_pair_u32(val.z, g4.z),
                    paged_attn_gate_pair_u32(val.w, g4.w));
}

// ============================================================================
// 256-Thread KV Load + Staging Buffers (FP16 unpack, INT8/FP8 unpack-once, raw)
// ============================================================================

struct HmFp16KvBuf {
  uint4 r0, r1, r2, r3;

  __device__ __forceinline__ void load(const void* base, int64_t row_off,
                                       int32_t ld_sub, bool valid) {
    if (!valid) {
      r0 = make_uint4(0u, 0u, 0u, 0u);
      r1 = make_uint4(0u, 0u, 0u, 0u);
      r2 = make_uint4(0u, 0u, 0u, 0u);
      r3 = make_uint4(0u, 0u, 0u, 0u);
      return;
    }
    const __half* p =
        static_cast<const __half*>(base) + row_off + (ld_sub << 3);
    r0 = __ldcs(reinterpret_cast<const uint4*>(p));
    r1 = __ldcs(reinterpret_cast<const uint4*>(p + 64));
    r2 = __ldcs(reinterpret_cast<const uint4*>(p + 128));
    r3 = __ldcs(reinterpret_cast<const uint4*>(p + 192));
  }

  // 0-way STS.128 into FP16 SMEM (swizzled with odd-token uint2 swap).
  __device__ __forceinline__ void unpack_f16(__half* smem_kv, int32_t stage,
                                             int32_t tok,
                                             int32_t ld_sub) const {
    uint4* row_u4 =
        reinterpret_cast<uint4*>(smem_kv) + (stage << 10) + (tok << 5);
    const int32_t sw8 = hm_kv32_f16_sw_c4(tok) >> 1;
    const bool odd = (tok & 1) != 0;
    row_u4[(0 + ld_sub) ^ sw8] = hm_swap_u4_odd(r0, odd);
    row_u4[(8 + ld_sub) ^ (sw8 ^ 1)] = hm_swap_u4_odd(r1, odd);
    row_u4[(16 + ld_sub) ^ sw8] = hm_swap_u4_odd(r2, odd);
    row_u4[(24 + ld_sub) ^ (sw8 ^ 1)] = hm_swap_u4_odd(r3, odd);
  }
};

template <OnecatKvCodec kCodec>
struct HmByteKvBuf {
  static_assert(kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD ||
                kCodec == ONECAT_KV_FP8_E4M3);
  uint4 r0, r1;

  __device__ __forceinline__ void load(const void* base, int64_t row_off,
                                       int32_t ld_sub, bool valid) {
    if (!valid) {
      r0 = make_uint4(0u, 0u, 0u, 0u);
      r1 = make_uint4(0u, 0u, 0u, 0u);
      return;
    }
    const uint8_t* p =
        static_cast<const uint8_t*>(base) + row_off + (ld_sub << 4);
    r0 = __ldcs(reinterpret_cast<const uint4*>(p));
    r1 = __ldcs(reinterpret_cast<const uint4*>(p + 128));
  }

  // Unpack-once 0-way STS.128 into 2-stage FP16 SMEM (Stage 0 = K, Stage 1 = V).
  __device__ __forceinline__ void unpack_f16(__half* smem_kv, int32_t stage,
                                             int32_t tok,
                                             int32_t ld_sub) const {
    uint4* row_u4 =
        reinterpret_cast<uint4*>(smem_kv) + (stage << 10) + (tok << 5);
    const int32_t c8_0 = ld_sub << 1;
    const int32_t sw_eff =
        (hm_kv32_f16_sw_c4(tok) >> 1) ^ ((ld_sub >> 2) & 1);
    const bool odd = (tok & 1) != 0;
    row_u4[(c8_0 + 0) ^ sw_eff] = hm_byte8_to_half8_sw<kCodec>(r0.x, r0.y, odd);
    row_u4[(c8_0 + 1) ^ sw_eff] = hm_byte8_to_half8_sw<kCodec>(r0.z, r0.w, odd);
    row_u4[(16 + c8_0 + 0) ^ sw_eff] =
        hm_byte8_to_half8_sw<kCodec>(r1.x, r1.y, odd);
    row_u4[(16 + c8_0 + 1) ^ sw_eff] =
        hm_byte8_to_half8_sw<kCodec>(r1.z, r1.w, odd);
  }
};

// ============================================================================
// Unified 1-CTA/SM Q-in-Regs 2-Stage KV Shared Memory Layouts (FP16/INT8/FP8)
//   1. HmRt4QRegSmem: 44.7 KiB static (<= 48 KiB default, 80+ KiB L1 cache).
//   2. HmRt6QRegSmem: 50.2 KiB dyn    (<= 64 KiB carveout, 64 KiB L1 cache).
// ============================================================================

struct HmScaleSmem {
  alignas(16) float k_scales[2][32];
  alignas(16) float v_scales[2][32];
};

struct HmRt4QRegSmem {
  union {
    struct {
      alignas(16) __half kv[2 * 8192];  // 32,768 B (Stage 0 = K, Stage 1 = V)
      alignas(16) float scores[2048];   //  8,192 B
      alignas(16) __half p[32 * 32];    //  2,048 B
    } loop;
    alignas(16) __half out_buf[32 * 256];  // 16,384 B (epilogue only)
  } u;
  alignas(16) float row_max[32];
  alignas(16) float row_sum[32];
  alignas(16) float row_scale[32];
  alignas(16) int64_t q_row[32];
  alignas(16) int32_t q_lo[32];
  alignas(16) int32_t q_hi[32];
  alignas(16) int64_t next_sh[32];
  HmScaleSmem sc;
  alignas(16) uint8_t valid[2][32];
  alignas(8) uint8_t p_nz_w[8];
  uint8_t tile_ok[2];
};

struct HmRt6QRegSmem {
  union {
    struct {
      alignas(16) __half kv[2 * 8192];     // 32,768 B (Stage 0 = K, Stage 1 = V)
      alignas(16) float scores[2 * 1536];  // 12,288 B (2 dw x 6 rt x 256)
      alignas(16) __half p[48 * 32];       //  3,072 B
    } loop;
    alignas(16) __half out_buf[48 * 256];  // 24,576 B (epilogue only)
  } u;
  alignas(16) float row_max[48];
  alignas(16) float row_sum[48];
  alignas(16) float row_scale[48];
  alignas(16) int64_t q_row[48];
  alignas(16) int32_t q_lo[48];
  alignas(16) int32_t q_hi[48];
  alignas(16) int64_t next_sh[32];
  HmScaleSmem sc;
  alignas(16) uint8_t valid[2][32];
  alignas(8) uint8_t p_nz_w[8];
  uint8_t tile_ok[2];
};

static_assert(sizeof(HmRt4QRegSmem) <= 48u * 1024u,
              "HmRt4QRegSmem must fit in 48 KiB static SMEM");
static_assert(sizeof(HmRt6QRegSmem) <= 64u * 1024u,
              "HmRt6QRegSmem must fit in 64 KiB dynamic SMEM");

// ============================================================================
// Shared 256-Thread Block-Table Resolver + Deferred Scale Commit
// ============================================================================

template <OnecatKvCodec kCodec, bool kBlk16Aligned, typename SmemT>
__device__ __forceinline__ void hm_resolve_tile_issue(
    SmemT& smem, const int32_t* __restrict__ seq_blocks,
    const float* __restrict__ k_scales, const float* __restrict__ v_scales,
    int32_t max_blocks_per_seq, int32_t num_kv_heads, int32_t kv_head,
    int32_t block_size, int32_t block_size_shift, float softmax_scale,
    int32_t sp_kv_end, int32_t tid, int32_t lane, int32_t tile_base,
    int32_t meta_slot, bool store_next_sh, bool& out_valid, int64_t& out_sh,
    float& pend_ks, float& pend_vs, bool& deferred) {
  constexpr bool kHasScales = (kCodec != ONECAT_KV_FP16);
  constexpr float kLog2E = 1.44269504088896340736f;
  constexpr float kKScaleMul =
      (kCodec == ONECAT_KV_FP8_E4M3) ? 256.0f : 1.0f;
  constexpr float kVScaleMul =
      (kCodec == ONECAT_KV_FP8_E4M3) ? 256.0f : 128.0f;
  using NextShT = std::remove_reference_t<decltype(smem.next_sh[0])>;

  const int32_t ld_tok = tid >> 3;
  const int32_t ld_sub = tid & 7;

  if (kBlk16Aligned || (block_size_shift == 4 && (tile_base & 15) == 0)) {
    const int32_t lblk0 = tile_base >> 4;
    const int32_t pblk0 =
        ((kBlk16Aligned || lblk0 >= 0) && lblk0 < max_blocks_per_seq)
            ? __ldg(seq_blocks + lblk0)
            : -1;
    const int32_t pblk1 =
        ((kBlk16Aligned || lblk0 + 1 >= 0) && lblk0 + 1 < max_blocks_per_seq)
            ? __ldg(seq_blocks + lblk0 + 1)
            : -1;
    const int32_t pblk_ld = (ld_tok < 16) ? pblk0 : pblk1;
    out_valid = (pblk_ld >= 0) && (tile_base + ld_tok < sp_kv_end);
    out_sh = out_valid
                 ? ((static_cast<int64_t>(pblk_ld) * 16 + (ld_tok & 15)) *
                        num_kv_heads +
                    kv_head)
                 : 0;
    if (tid < 32) {
      const int32_t pblk_t = (tid < 16) ? pblk0 : pblk1;
      const bool v_t = (pblk_t >= 0) && (tile_base + tid < sp_kv_end);
      const int64_t sh_t =
          v_t ? ((static_cast<int64_t>(pblk_t) * 16 + (tid & 15)) *
                     num_kv_heads +
                 kv_head)
              : 0;
      smem.valid[meta_slot][tid] = v_t ? 1u : 0u;
      if (store_next_sh) smem.next_sh[tid] = static_cast<NextShT>(sh_t);
      if constexpr (kHasScales) {
        pend_ks = v_t ? __ldg(k_scales + sh_t) : 0.0f;
        pend_vs = v_t ? __ldg(v_scales + sh_t) : 0.0f;
      }
      if (tid == 0) {
        smem.tile_ok[meta_slot] =
            (pblk0 >= 0 && pblk1 >= 0 && tile_base + 32 <= sp_kv_end) ? 1u : 0u;
      }
    }
    deferred = true;
    return;
  }

  if constexpr (!kBlk16Aligned) {
    if (block_size_shift >= 5 &&
        (tile_base & (block_size - 1)) <= (block_size - 32)) {
      const int32_t lblk = tile_base >> block_size_shift;
      const int32_t pblk = (lblk >= 0 && lblk < max_blocks_per_seq)
                               ? __ldg(seq_blocks + lblk)
                               : -1;
      const int32_t boff0 = tile_base & (block_size - 1);
      const int64_t base_sh =
          (pblk >= 0)
              ? ((static_cast<int64_t>(pblk) * block_size + boff0) *
                     num_kv_heads +
                 kv_head)
              : 0;
      out_valid = (pblk >= 0) && (tile_base + ld_tok < sp_kv_end);
      out_sh =
          out_valid ? (base_sh + static_cast<int64_t>(ld_tok) * num_kv_heads)
                    : 0;
      if (tid < 32) {
        const bool v_t = (pblk >= 0) && (tile_base + tid < sp_kv_end);
        const int64_t sh_t =
            v_t ? (base_sh + static_cast<int64_t>(tid) * num_kv_heads) : 0;
        smem.valid[meta_slot][tid] = v_t ? 1u : 0u;
        if (store_next_sh) smem.next_sh[tid] = static_cast<NextShT>(sh_t);
        if constexpr (kHasScales) {
          pend_ks = v_t ? __ldg(k_scales + sh_t) : 0.0f;
          pend_vs = v_t ? __ldg(v_scales + sh_t) : 0.0f;
        }
        if (tid == 0) {
          smem.tile_ok[meta_slot] =
              (pblk >= 0 && tile_base + 32 <= sp_kv_end) ? 1u : 0u;
        }
      }
      deferred = true;
      return;
    }

    bool v_l = false;
    int64_t sh_l = 0;
    if (ld_sub == 0) {
      const int32_t kv_pos = tile_base + ld_tok;
      if (kv_pos < sp_kv_end) {
        int32_t lblk = 0, boff = 0;
        kv_pos_to_block_off(kv_pos, block_size, block_size_shift, lblk, boff);
        const int32_t pblk = (lblk >= 0 && lblk < max_blocks_per_seq)
                                 ? __ldg(seq_blocks + lblk)
                                 : -1;
        if (pblk >= 0) {
          v_l = true;
          sh_l = (static_cast<int64_t>(pblk) * block_size + boff) *
                     num_kv_heads +
                 kv_head;
        }
      }
      smem.valid[meta_slot][ld_tok] = v_l ? 1u : 0u;
      if (store_next_sh) smem.next_sh[ld_tok] = static_cast<NextShT>(sh_l);
      if constexpr (kHasScales) {
        const int32_t dst_i = hm_scale_pack_idx(ld_tok);
        const float k_sc_factor = softmax_scale * kLog2E * kKScaleMul;
        smem.sc.k_scales[meta_slot][dst_i] =
            v_l ? (__ldg(k_scales + sh_l) * k_sc_factor) : 0.0f;
        smem.sc.v_scales[meta_slot][dst_i] =
            v_l ? (__ldg(v_scales + sh_l) * kVScaleMul) : 0.0f;
      }
      if (tid == 0) smem.tile_ok[meta_slot] = 0u;
    }
    const int32_t src_l = lane & 24;
    out_valid = (__shfl_sync(0xFFFFFFFFu, v_l ? 1 : 0, src_l) != 0);
    const uint32_t lo =
        __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(sh_l), src_l);
    const uint32_t hi = __shfl_sync(
        0xFFFFFFFFu, static_cast<uint32_t>(static_cast<uint64_t>(sh_l) >> 32),
        src_l);
    out_sh = static_cast<int64_t>((static_cast<uint64_t>(hi) << 32) | lo);
    deferred = false;
  }
}

template <OnecatKvCodec kCodec, bool kBlk16Aligned, typename SmemT>
__device__ __forceinline__ void hm_commit_scales(
    SmemT& smem, float softmax_scale, int32_t tid, int32_t meta_slot,
    float pend_ks, float pend_vs, bool deferred) {
  if constexpr (kCodec != ONECAT_KV_FP16) {
    if ((kBlk16Aligned || deferred) && tid < 32) {
      constexpr float kLog2E = 1.44269504088896340736f;
      constexpr float kKScaleMul =
          (kCodec == ONECAT_KV_FP8_E4M3) ? 256.0f : 1.0f;
      constexpr float kVScaleMul =
          (kCodec == ONECAT_KV_FP8_E4M3) ? 256.0f : 128.0f;
      const int32_t dst_i = hm_scale_pack_idx(tid);
      const float k_sc_factor = softmax_scale * kLog2E * kKScaleMul;
      smem.sc.k_scales[meta_slot][dst_i] = pend_ks * k_sc_factor;
      smem.sc.v_scales[meta_slot][dst_i] = pend_vs * kVScaleMul;
    }
  } else {
    (void)smem;
    (void)softmax_scale;
    (void)tid;
    (void)meta_slot;
    (void)pend_ks;
    (void)pend_vs;
    (void)deferred;
  }
}

__device__ __forceinline__ void hm_compute_split_range(
    int32_t kv_len, int32_t q_len, int32_t q_tile_base, int32_t bm,
    int32_t num_group_queries, int32_t gqa_ratio, int32_t sliding_window,
    bool is_causal, int32_t num_splits, int32_t split_idx, int32_t& total_kv,
    int32_t& active_splits, int32_t& sp_kv_begin, int32_t& sp_kv_end,
    int32_t& q_hi_min) {
  const int32_t gq_tile_end = min(q_tile_base + bm, num_group_queries);
  const int32_t prefix_len = kv_len - q_len;
  const int32_t qi_min = q_tile_base / gqa_ratio;
  const int32_t qi_max = (gq_tile_end - 1) / gqa_ratio;
  const int32_t q_pos_min = prefix_len + qi_min;
  const int32_t q_pos_max = prefix_len + qi_max;
  const int32_t tile_kv_lo =
      (sliding_window > 0) ? max(0, q_pos_min - sliding_window + 1) : 0;
  int32_t tile_kv_hi = kv_len;
  if (is_causal) {
    tile_kv_hi = min(kv_len, q_pos_max + 1);
  } else if (sliding_window > 0) {
    tile_kv_hi = min(kv_len, q_pos_max + sliding_window);
  }
  total_kv = max(0, tile_kv_hi - tile_kv_lo);
  active_splits = flash_v100_2cta_active_splits(total_kv, num_splits);
  const int32_t total_tiles = (total_kv + 31) >> 5;
  const int32_t base_tiles =
      (active_splits > 0) ? (total_tiles / active_splits) : 0;
  const int32_t rem_tiles = total_tiles - base_tiles * active_splits;
  const int32_t sp_tile_begin =
      split_idx * base_tiles + min(split_idx, rem_tiles);
  const int32_t sp_tile_end =
      sp_tile_begin + base_tiles + (split_idx < rem_tiles ? 1 : 0);
  sp_kv_begin = tile_kv_lo + (sp_tile_begin << 5);
  sp_kv_end = min(tile_kv_hi, tile_kv_lo + (sp_tile_end << 5));
  q_hi_min = is_causal ? min(kv_len, q_pos_min + 1) : tile_kv_hi;
}

template <bool kBlk16Aligned, bool kHasScales>
__device__ __forceinline__ bool hm_softmax_4rows(
    float4 d4, float4 ks, float4 vs, bool tile_interior, bool q_act,
    int32_t kv_tile, int32_t sm_c0, int32_t qlo, int32_t qhi,
    const uint8_t* valid_cur, int32_t sm_sub, float& r_max, float& r_sum,
    __half* p_dst_row, float* row_scale_dst) {
  float s0, s1, s4, s5;
  if (tile_interior) {
    s0 = q_act ? (d4.x * ks.x) : -FLT_MAX;
    s1 = q_act ? (d4.y * ks.y) : -FLT_MAX;
    s4 = q_act ? (d4.z * ks.z) : -FLT_MAX;
    s5 = q_act ? (d4.w * ks.w) : -FLT_MAX;
  } else {
    const int32_t p0 = kv_tile + sm_c0;
    if constexpr (kBlk16Aligned) {
      s0 = (q_act && valid_cur[sm_c0 + 0] != 0u && (p0 + 0 < qhi))
               ? (d4.x * ks.x)
               : -FLT_MAX;
      s1 = (q_act && valid_cur[sm_c0 + 1] != 0u && (p0 + 1 < qhi))
               ? (d4.y * ks.y)
               : -FLT_MAX;
      s4 = (q_act && valid_cur[sm_c0 + 4] != 0u && (p0 + 4 < qhi))
               ? (d4.z * ks.z)
               : -FLT_MAX;
      s5 = (q_act && valid_cur[sm_c0 + 5] != 0u && (p0 + 5 < qhi))
               ? (d4.w * ks.w)
               : -FLT_MAX;
    } else {
      s0 = (q_act && valid_cur[sm_c0 + 0] != 0u && (p0 + 0 >= qlo) &&
            (p0 + 0 < qhi))
               ? (d4.x * ks.x)
               : -FLT_MAX;
      s1 = (q_act && valid_cur[sm_c0 + 1] != 0u && (p0 + 1 >= qlo) &&
            (p0 + 1 < qhi))
               ? (d4.y * ks.y)
               : -FLT_MAX;
      s4 = (q_act && valid_cur[sm_c0 + 4] != 0u && (p0 + 4 >= qlo) &&
            (p0 + 4 < qhi))
               ? (d4.z * ks.z)
               : -FLT_MAX;
      s5 = (q_act && valid_cur[sm_c0 + 5] != 0u && (p0 + 5 >= qlo) &&
            (p0 + 5 < qhi))
               ? (d4.w * ks.w)
               : -FLT_MAX;
    }
  }

  float tmax = fmaxf(fmaxf(s0, s1), fmaxf(s4, s5));
  tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));
  tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
  tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));

  const bool hv = (tmax > -1e30f);
  const float old_max = r_max;
  const float old_sum = r_sum;
  const float new_max = hv ? fmaxf(old_max, tmax) : old_max;
  const float alpha =
      (hv && new_max > old_max) ? fast_exp2(old_max - new_max) : 1.0f;

  const float p0 = hv ? fast_exp2(s0 - new_max) : 0.0f;
  const float p1 = hv ? fast_exp2(s1 - new_max) : 0.0f;
  const float p4 = hv ? fast_exp2(s4 - new_max) : 0.0f;
  const float p5 = hv ? fast_exp2(s5 - new_max) : 0.0f;

  float tsum = (p0 + p1) + (p4 + p5);
  tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 4);
  tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 2);
  tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 1);

  half2 h01, h45;
  if constexpr (kHasScales) {
    h01 = __floats2half2_rn(p0 * vs.x, p1 * vs.y);
    h45 = __floats2half2_rn(p4 * vs.z, p5 * vs.w);
  } else {
    h01 = __floats2half2_rn(p0, p1);
    h45 = __floats2half2_rn(p4, p5);
  }
  const uint32_t u01 = *reinterpret_cast<const uint32_t*>(&h01);
  const uint32_t u45 = *reinterpret_cast<const uint32_t*>(&h45);
  const uint32_t recv =
      __shfl_xor_sync(0xFFFFFFFFu, (sm_sub & 1) ? u01 : u45, 1);
  const uint2 p_u2 =
      (sm_sub & 1) ? make_uint2(recv, u45) : make_uint2(u01, recv);
  *reinterpret_cast<uint2*>(p_dst_row) = p_u2;

  if (hv) {
    r_sum = fmaf(old_sum, alpha, tsum);
    r_max = new_max;
  }
  if (sm_sub == 0) *row_scale_dst = alpha;
  return __any_sync(0xFFFFFFFFu, ((p_u2.x | p_u2.y) & 0x7FFF7FFFu) != 0u);
}

}  // namespace onecat::paged_attn_hm_detail
