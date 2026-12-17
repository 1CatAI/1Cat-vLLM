// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Attention: Unified High-TFLOPS D=256 Paged Prefill
// (No-Split-D Double-Buffered 12-Warp HMMA884 FlashAttention-2 BM=96/BN=32 +
// GQA-Grouped cuBLASLt Fallback for FP16 / INT8 / FP8 KV).
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero local-memory spill (lmem == 0).

#include "paged_attn_common.cuh"

#include <cublasLt.h>

#include <mutex>
#include <unordered_map>

namespace onecat::paged_attn_detail {
OnecatStatus try_launch_v37_prefill_d256(const OnecatPagedAttnDesc* desc,
                                         cudaStream_t cu_stream,
                                         bool& ran_v37);
}  // namespace onecat::paged_attn_detail

namespace {

static __device__ __forceinline__ uint4 load_half8_u4(const __half* p) {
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

static __device__ __forceinline__ void store_half8_u4(__half* p, uint4 val) {
  if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
    *reinterpret_cast<uint4*>(p) = val;
  } else {
    const __half* s = reinterpret_cast<const __half*>(&val);
#pragma unroll
    for (int32_t j = 0; j < 8; ++j) p[j] = s[j];
  }
}

// Unified No-Split-D D=256 Paged Prefill (BM=96, BN=32, 384t = 12 warps =
// 3 warps/SMSP, separate s_k/s_v, 2 barriers/tile, 96 KiB SMEM, lmem == 0).
struct __align__(16) FlashPrefillD256Bm96Smem {
  __half s_q[96][264];          // 50,688 B (16B aligned, 0-conflict LDS.128)
  __half s_k[32][256];          // 16,384 B (swizzle_c4, separate K buffer)
  __half s_v[32][256];          // 16,384 B (swizzle_c4, separate V buffer)
  __half s_p[96][40];           //  7,680 B (16B aligned, warp-private 8 rows/warp)
  int64_t s_slot_head[2][32];   //    512 B (double-buffered KV slot addresses)
  float s_ks[2][32];            //    256 B
  float s_vs[2][32];            //    256 B
  int32_t s_q_lo[96];           //    384 B
  int32_t s_q_hi[96];           //    384 B
  uint8_t s_valid[2][32];       //     64 B
  uint32_t s_valid_all[2];      //      8 B (1 if all 32 lanes valid)
  int32_t s_max_q_lo;           //      4 B (CTA-uniform fast-interior lower bound)
  int32_t s_min_q_hi;           //      4 B (CTA-uniform fast-interior upper bound)
};  // Total = 93,008 B <= 98,304 B (96 KiB opt-in SM70 SMEM)

static_assert(sizeof(FlashPrefillD256Bm96Smem) <= 98304u,
              "FlashPrefillD256Bm96Smem exceeds 96 KiB SM70 SMEM");

static __device__ __forceinline__ uint32_t
prefill_biased_u8x2_to_half2(uint32_t w_biased, uint32_t sel) {
  const uint32_t biased = __byte_perm(w_biased, 0x64646464u, sel);
  const uint32_t bias_bits = 0x64806480u;
  const half2 h2 = __hsub2(*reinterpret_cast<const half2*>(&biased),
                           *reinterpret_cast<const half2*>(&bias_bits));
  return *reinterpret_cast<const uint32_t*>(&h2);
}

static __device__ __forceinline__ uint32_t pick_u4_word(uint4 raw,
                                                        int32_t idx) {
  const uint32_t lo = (idx & 1) ? raw.y : raw.x;
  const uint32_t hi = (idx & 1) ? raw.w : raw.z;
  return (idx & 2) ? hi : lo;
}

template <OnecatKvCodec kCodec>
struct KvBuf32 {
  uint4 r0, r1;

  __device__ __forceinline__ void load(const void* __restrict__ cache,
                                       const int64_t* __restrict__ s_slot_head,
                                       const uint8_t* __restrict__ s_valid,
                                       int32_t wid, int32_t lane) {
    const uint8_t* base = static_cast<const uint8_t*>(cache);
    const int32_t row0 = (wid << 1) | (lane >> 4), col = (lane & 15) << 4;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    r0 = s_valid[row0] ? __ldg(reinterpret_cast<const uint4*>(base + (s_slot_head[row0] << 8) + col)) : z4;
    if (wid < 4) {
      const int32_t row1 = 24 + row0;
      r1 = s_valid[row1] ? __ldg(reinterpret_cast<const uint4*>(base + (s_slot_head[row1] << 8) + col)) : z4;
    }
  }

  static __device__ __forceinline__ uint2 unpack_word(uint32_t w) {
    if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
      return make_uint2(prefill_biased_u8x2_to_half2(w, 0x4140u),
                        prefill_biased_u8x2_to_half2(w, 0x4342u));
    } else {
      return make_uint2(e4m3x2_to_half2_div256(w, 0x4140u),
                        e4m3x2_to_half2_div256(w, 0x4342u));
    }
  }

  static __device__ __forceinline__ void unpack_store_row(
      __half* __restrict__ s_kv, int32_t row, uint4 raw, int32_t c4_base, int32_t j0) {
    if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
      raw.x ^= 0x80808080u; raw.y ^= 0x80808080u;
      raw.z ^= 0x80808080u; raw.w ^= 0x80808080u;
    }
    __half* dst = s_kv + (row << 8);
    const int32_t m = swizzle_c4(row, 0);
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
      const int32_t kj = j0 ^ j;
      *reinterpret_cast<uint2*>(dst + (((c4_base | kj) ^ m) << 2)) =
          unpack_word(pick_u4_word(raw, kj));
    }
  }

  __device__ __forceinline__ void store_swizzled(__half* __restrict__ s_kv,
                                                 int32_t wid, int32_t lane) const {
    const int32_t row0 = (wid << 1) | (lane >> 4), c16 = lane & 15;
    const int32_t c4_base = c16 << 2, j0 = (c16 >> 2) & 3;
    unpack_store_row(s_kv, row0, r0, c4_base, j0);
    if (wid < 4) unpack_store_row(s_kv, 24 + row0, r1, c4_base, j0);
  }
};

template <>
struct KvBuf32<ONECAT_KV_FP16> {
  uint4 r0, r1, r2;

  __device__ __forceinline__ void load(const void* __restrict__ cache,
                                       const int64_t* __restrict__ s_slot_head,
                                       const uint8_t* __restrict__ s_valid,
                                       int32_t wid, int32_t lane) {
    const __half* base = static_cast<const __half*>(cache);
    const int32_t col = lane << 3;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    auto ld = [&](int32_t r) -> uint4 {
      return s_valid[r] ? __ldg(reinterpret_cast<const uint4*>(base + (s_slot_head[r] << 8) + col)) : z4;
    };
    r0 = ld(wid + 0); r1 = ld(wid + 12);
    if (wid < 8) r2 = ld(wid + 24);
  }

  static __device__ __forceinline__ void store_row(__half* __restrict__ s_kv,
                                                   int32_t row, uint4 raw,
                                                   int32_t flip, int32_t c4_a, int32_t c4_b) {
    __half* dst = s_kv + (row << 8);
    const int32_t m = swizzle_c4(row, 0);
    *reinterpret_cast<uint2*>(dst + ((c4_a ^ m) << 2)) =
        flip ? make_uint2(raw.z, raw.w) : make_uint2(raw.x, raw.y);
    *reinterpret_cast<uint2*>(dst + ((c4_b ^ m) << 2)) =
        flip ? make_uint2(raw.x, raw.y) : make_uint2(raw.z, raw.w);
  }

  __device__ __forceinline__ void store_swizzled(__half* __restrict__ s_kv,
                                                 int32_t wid, int32_t lane) const {
    const int32_t flip = (lane >> 3) & 1, c4_a = (lane << 1) | flip, c4_b = c4_a ^ 1;
    store_row(s_kv, wid + 0, r0, flip, c4_a, c4_b);
    store_row(s_kv, wid + 12, r1, flip, c4_a, c4_b);
    if (wid < 8) store_row(s_kv, wid + 24, r2, flip, c4_a, c4_b);
  }
};

// Software-pipelined QK^T (8 x 32 x 256): overlaps next LDS.128/LDS.64 with
// current 24-cycle (3 warps/SMSP) HMMA884 using only 10 operand registers.
static __device__ __forceinline__ void qk_accumulate_d256_bm96(
    MmaTile8x32& s_tile, const __half* __restrict__ q_ptr,
    const __half* __restrict__ k_ptr, int32_t km) {
  uint4 qa = *reinterpret_cast<const uint4*>(q_ptr + 0);
  uint2 kba = *reinterpret_cast<const uint2*>(k_ptr + ((0 ^ km) << 2));
#pragma unroll 1
  for (int32_t k_u4 = 0; k_u4 < 31; ++k_u4) {
    const int32_t dc4 = k_u4 << 1;
    const uint2 kbb = *reinterpret_cast<const uint2*>(k_ptr + (((dc4 + 1) ^ km) << 2));
    s_tile.mma_rc(qa.x, qa.y, kba.x, kba.y);
    const uint32_t qz = qa.z, qw = qa.w;
    qa = *reinterpret_cast<const uint4*>(q_ptr + ((k_u4 + 1) << 3));
    kba = *reinterpret_cast<const uint2*>(k_ptr + (((dc4 + 2) ^ km) << 2));
    s_tile.mma_rc(qz, qw, kbb.x, kbb.y);
  }
  const uint2 kbb = *reinterpret_cast<const uint2*>(k_ptr + ((63 ^ km) << 2));
  s_tile.mma_rc(qa.x, qa.y, kba.x, kba.y);
  s_tile.mma_rc(qa.z, qa.w, kbb.x, kbb.y);
}

// Software-pipelined PV (8 x 256 x 32): 2-MMA-ahead (48-cycle) rolling LDS.64
// window hides full SM70 SMEM latency while holding only 3 uint2 (6 regs) live.
static __device__ __forceinline__ void pv_accumulate_d256_bm96(
    FlashOAccum<256>& o_acc, const __half* __restrict__ p_row,
    const __half* __restrict__ s_v, int32_t lane) {
  const int32_t v_k_sub = lane & 3;
  const int32_t pv_base_c4 = ((lane >> 2) & 3) * 2 + ((lane & 16) >> 4);
  auto ld_v = [&](const __half* vp, int32_t vm, int32_t base_c4) -> uint2 {
    return *reinterpret_cast<const uint2*>(vp + (((base_c4 + pv_base_c4) ^ vm) << 2));
  };
  auto pv_step05 = [&](uint32_t p0, uint32_t p1, const __half* vp, int32_t vm,
                       uint2 vb0, uint2 vb1, uint2& vb6, uint2& vb7) {
    const uint2 vb2 = ld_v(vp, vm, 16); o_acc.t0.mma_rr(p0, p1, vb0.x, vb0.y);
    const uint2 vb3 = ld_v(vp, vm, 24); o_acc.t1.mma_rr(p0, p1, vb1.x, vb1.y);
    const uint2 vb4 = ld_v(vp, vm, 32); o_acc.t2.mma_rr(p0, p1, vb2.x, vb2.y);
    const uint2 vb5 = ld_v(vp, vm, 40); o_acc.t3.mma_rr(p0, p1, vb3.x, vb3.y);
    vb6 = ld_v(vp, vm, 48);             o_acc.t4.mma_rr(p0, p1, vb4.x, vb4.y);
    vb7 = ld_v(vp, vm, 56);             o_acc.t5.mma_rr(p0, p1, vb5.x, vb5.y);
  };

  uint4 pa = *reinterpret_cast<const uint4*>(p_row + 0);
  const __half* vp = s_v + (v_k_sub << 8);
  int32_t vm = swizzle_c4(v_k_sub, 0);
  uint2 vb0 = ld_v(vp, vm, 0), vb1 = ld_v(vp, vm, 8);

#pragma unroll 1
  for (int32_t kt = 0; kt < 32; kt += 8) {
    uint2 vb6, vb7;
    pv_step05(pa.x, pa.y, vp, vm, vb0, vb1, vb6, vb7);
    const int32_t v_row_b = kt + 4 + v_k_sub;
    vp = s_v + (v_row_b << 8);
    vm = swizzle_c4(v_row_b, 0);
    vb0 = ld_v(vp, vm, 0); o_acc.t6.mma_rr(pa.x, pa.y, vb6.x, vb6.y);
    vb1 = ld_v(vp, vm, 8); o_acc.t7.mma_rr(pa.x, pa.y, vb7.x, vb7.y);

    const uint32_t pz = pa.z, pw = pa.w;
    pv_step05(pz, pw, vp, vm, vb0, vb1, vb6, vb7);
    if (kt < 24) {
      pa = *reinterpret_cast<const uint4*>(p_row + kt + 8);
      const int32_t v_row_n = kt + 8 + v_k_sub;
      vp = s_v + (v_row_n << 8);
      vm = swizzle_c4(v_row_n, 0);
      vb0 = ld_v(vp, vm, 0); o_acc.t6.mma_rr(pz, pw, vb6.x, vb6.y);
      vb1 = ld_v(vp, vm, 8); o_acc.t7.mma_rr(pz, pw, vb7.x, vb7.y);
    } else {
      o_acc.t6.mma_rr(pz, pw, vb6.x, vb6.y);
      o_acc.t7.mma_rr(pz, pw, vb7.x, vb7.y);
    }
  }
}

template <OnecatKvCodec kCodec, bool kFastInterior>
static __device__ __forceinline__ float run_online_softmax_row_bn32(
    FlashPrefillD256Bm96Smem& sm, int32_t row, int32_t c0, int32_t kv_tile,
    int32_t cur_slot, float scale_log2, float a0, float a1, float a4, float a5,
    float& m_cur, float& l_cur) {
  (void)kv_tile;
  (void)scale_log2;
  const uint8_t* cur_valid = sm.s_valid[cur_slot];
  const int32_t lo = kFastInterior ? 0 : sm.s_q_lo[row];
  const int32_t hi = kFastInterior ? 0 : sm.s_q_hi[row];
  auto col_ok = [&](int32_t c) -> bool {
    if constexpr (kFastInterior) { (void)c; return true; }
    else { const int32_t kp = kv_tile + c; return (cur_valid[c] != 0u) && (kp >= lo) && (kp < hi); }
  };
  const bool ok0 = col_ok(c0 + 0), ok1 = col_ok(c0 + 1);
  const bool ok4 = col_ok(c0 + 4), ok5 = col_ok(c0 + 5);
  auto sc_col = [&](float v, int32_t c, bool ok) -> float {
    if (!kFastInterior && !ok) return -FLT_MAX;
    if constexpr (kCodec == ONECAT_KV_FP16) { (void)c; return v * scale_log2; }
    else { return v * sm.s_ks[cur_slot][c]; }
  };
  const float s0 = sc_col(a0, c0 + 0, ok0), s1 = sc_col(a1, c0 + 1, ok1);
  const float s4 = sc_col(a4, c0 + 4, ok4), s5 = sc_col(a5, c0 + 5, ok5);

  const float tile_max = row_reduce_max_8(fmaxf(fmaxf(s0, s1), fmaxf(s4, s5)));
  const bool has = (tile_max > -1e30f);
  const float m_new = has ? fmaxf(m_cur, tile_max) : m_cur;
  const float alpha =
      has ? ((l_cur > 0.0f) ? ((m_new > m_cur) ? fast_exp2(m_cur - m_new) : 1.0f) : 0.0f)
          : 1.0f;
  auto mk_p = [&](float s, bool ok) -> float {
    return (has && (kFastInterior || ok)) ? fast_exp2(s - m_new) : 0.0f;
  };
  const float p0 = mk_p(s0, ok0), p1 = mk_p(s1, ok1);
  const float p4 = mk_p(s4, ok4), p5 = mk_p(s5, ok5);

  const float tile_l = row_reduce_sum_8((p0 + p1) + (p4 + p5));
  if (has) { l_cur = fmaf(l_cur, alpha, tile_l); m_cur = m_new; }

  auto store_p2 = [&](int32_t col, float pa, float pb, bool oka, bool okb) {
    if constexpr (kCodec == ONECAT_KV_FP16) {
      (void)oka; (void)okb;
      *reinterpret_cast<half2*>(&sm.s_p[row][col]) = __floats2half2_rn(pa, pb);
    } else {
      const float* cur_vs = sm.s_vs[cur_slot];
      const float va = (has && (kFastInterior || oka)) ? (pa * cur_vs[col + 0]) : 0.0f;
      const float vb = (has && (kFastInterior || okb)) ? (pb * cur_vs[col + 1]) : 0.0f;
      *reinterpret_cast<half2*>(&sm.s_p[row][col]) = __floats2half2_rn(va, vb);
    }
  };
  store_p2(c0 + 0, p0, p1, ok0, ok1);
  store_p2(c0 + 4, p4, p5, ok4, ok5);
  return alpha;
}

template <OnecatKvCodec kCodec>
__global__ __launch_bounds__(384, 1) void
flash_v100_paged_prefill_d256_bm96_bn32_kernel(
    const __half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc, __half* __restrict__ output,
    int32_t max_blocks_per_seq, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t block_size, int32_t block_size_shift, int32_t sliding_window,
    float softmax_scale, bool is_causal) {
  extern __shared__ __align__(16) char raw_smem[];
  auto& sm = *reinterpret_cast<FlashPrefillD256Bm96Smem*>(raw_smem);

  constexpr int32_t kBM = 96;
  constexpr int32_t kBN = 32;
  constexpr float kLog2E = 1.44269504088896340736f;

  // LPT tile order along blockIdx.x so heaviest late causal tiles launch first
  // and all 80 SMs share the same kv_head in L2 cache lockstep.
  const int32_t q_tile_base =
      ((static_cast<int32_t>(gridDim.x) - 1) - static_cast<int32_t>(blockIdx.x)) * kBM;
  const int32_t kv_head = static_cast<int32_t>(blockIdx.y);
  const int32_t seq = static_cast<int32_t>(blockIdx.z);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wid = tid >> 5, lane = tid & 31;

  const int32_t gqa_ratio = num_q_heads / num_kv_heads;
  const int32_t q_start = __ldg(query_start_loc + seq);
  const int32_t q_len = __ldg(query_start_loc + seq + 1) - q_start;
  const int32_t num_group_queries = q_len * gqa_ratio;
  if (q_tile_base >= num_group_queries) return;

  const int32_t kv_len = __ldg(seq_lens + seq);
  const int32_t prefix_len = kv_len - q_len;
  const int32_t gq_tile_end = min(num_group_queries, q_tile_base + kBM);
  const int32_t q_pos_min = prefix_len + (q_tile_base / gqa_ratio);
  const int32_t q_pos_max = prefix_len + ((gq_tile_end - 1) / gqa_ratio);

  const int32_t tile_kv_lo =
      (sliding_window > 0) ? max(0, q_pos_min - sliding_window + 1) : 0;
  int32_t tile_kv_hi = kv_len;
  if (is_causal) tile_kv_hi = min(kv_len, q_pos_max + 1);
  else if (sliding_window > 0) tile_kv_hi = min(kv_len, q_pos_max + sliding_window);

  // Stage per-row q_lo/q_hi and temporary flat q_row into dead sm.s_v[0]
  // (768 B, disjoint from s_q & s_k) so prologue needs only 2 barriers.
  int64_t* s_q_row_tmp = reinterpret_cast<int64_t*>(&sm.s_v[0][0]);
  if (tid < kBM) {
    const int32_t gq = q_tile_base + tid;
    if (gq < num_group_queries) {
      const int32_t qi = gq / gqa_ratio;
      const int32_t qh = kv_head * gqa_ratio + (gq - qi * gqa_ratio);
      const int32_t q_pos = prefix_len + qi;
      s_q_row_tmp[tid] = static_cast<int64_t>(q_start + qi) * num_q_heads + qh;
      sm.s_q_lo[tid] = (sliding_window > 0) ? max(0, q_pos - sliding_window + 1) : 0;
      sm.s_q_hi[tid] = is_causal ? min(kv_len, q_pos + 1)
                                 : ((sliding_window > 0) ? min(kv_len, q_pos + sliding_window) : kv_len);
    } else {
      s_q_row_tmp[tid] = -1; sm.s_q_lo[tid] = 0; sm.s_q_hi[tid] = 0;
    }
  }
  if (tid == 0) {
    sm.s_max_q_lo = (sliding_window > 0) ? max(0, q_pos_max - sliding_window + 1) : 0;
    sm.s_min_q_hi = is_causal ? min(kv_len, q_pos_min + 1)
                              : ((sliding_window > 0) ? min(kv_len, q_pos_min + sliding_window) : kv_len);
  }

  auto resolve_kv_meta = [&](int32_t kv_t, int32_t slot) {
    if (wid == 0) {
      const int32_t kv_pos = kv_t + lane;
      const int32_t kvh = static_cast<int32_t>(blockIdx.y);
      const int32_t* seq_blk =
          block_table + static_cast<int64_t>(blockIdx.z) * max_blocks_per_seq;
      uint8_t valid = 0u;
      int64_t sh = 0;
      float ks = softmax_scale * kLog2E, vs = 1.0f;
      if (kv_pos < tile_kv_hi) {
        int32_t lblk = 0, boff = 0;
        kv_pos_to_block_off(kv_pos, block_size, block_size_shift, lblk, boff);
        const int32_t pblk = (lblk >= 0 && lblk < max_blocks_per_seq) ? __ldg(seq_blk + lblk) : -1;
        if (pblk >= 0) {
          valid = 1u;
          sh = (static_cast<int64_t>(pblk) * block_size + boff) * num_kv_heads + kvh;
          if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
            ks = __ldg(k_scales + sh) * (softmax_scale * kLog2E);
            vs = __ldg(v_scales + sh) * 128.0f;
          } else if constexpr (kCodec == ONECAT_KV_FP8_E4M3) {
            ks = __ldg(k_scales + sh) * (256.0f * softmax_scale * kLog2E);
            vs = __ldg(v_scales + sh) * 256.0f;
          }
        }
      }
      sm.s_valid[slot][lane] = valid;
      sm.s_slot_head[slot][lane] = sh;
      if constexpr (kCodec != ONECAT_KV_FP16) {
        sm.s_ks[slot][lane] = ks;
        sm.s_vs[slot][lane] = vs;
      }
      const uint32_t all_ok = __all_sync(0xFFFFFFFFu, valid != 0u) ? 1u : 0u;
      if (lane == 0) sm.s_valid_all[slot] = all_ok;
    }
  };

  if (tile_kv_lo < tile_kv_hi) resolve_kv_meta(tile_kv_lo, 0);
  __syncthreads();  // Prologue barrier #1: s_q_row_tmp (in s_v) & meta[0] ready

  // Cooperatively stage Q[96, 256] into 16B-aligned sm.s_q[96][264]
  // (8 rows/warp = 100% coalesced 128B loads, 0-conflict STS.128, zero divides).
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    const int32_t r = wid + k * 12;
    const int64_t qr = s_q_row_tmp[r];
    *reinterpret_cast<uint4*>(&sm.s_q[r][lane << 3]) =
        (qr >= 0) ? load_half8_u4(q + (qr << 8) + (lane << 3))
                  : make_uint4(0u, 0u, 0u, 0u);
  }

  FlashOAccum<256> o_acc;
  o_acc.zero();
  float m_e = -FLT_MAX, l_e = 0.0f, m_o = -FLT_MAX, l_o = 0.0f;

  KvBuf32<kCodec> kv_buf{};
  if (tile_kv_lo < tile_kv_hi) {
    kv_buf.load(k_cache, sm.s_slot_head[0], sm.s_valid[0], wid, lane);
    kv_buf.store_swizzled(&sm.s_k[0][0], wid, lane);
  }
  __syncthreads();  // Prologue barrier #2: s_q & s_k (K_0) ready; s_v dead!

  if (tile_kv_lo < tile_kv_hi) {
    int32_t cur_slot = 0;
    for (int32_t kv_tile = tile_kv_lo; kv_tile < tile_kv_hi; kv_tile += kBN) {
      const int32_t next_slot = cur_slot ^ 1;
      const int32_t next_kv_tile = kv_tile + kBN;

      // 1. Issue V_cur global load into registers before QK^T HMMA.
      kv_buf.load(v_cache, sm.s_slot_head[cur_slot], sm.s_valid[cur_slot], wid, lane);

      // 2. Compute QK^T (8 x 32 x 256) from s_q & s_k into s_tile.
      const int32_t in_quad = (lane & 3) | ((lane & 16) >> 2);
      const int32_t q_row_smem = wid * 8 + in_quad;
      const int32_t k_row = ((lane >> 2) & 3) * 8 + in_quad;
      MmaTile8x32 s_tile;
      s_tile.zero();
      qk_accumulate_d256_bm96(s_tile, &sm.s_q[q_row_smem][0], &sm.s_k[k_row][0],
                              swizzle_c4(k_row, 0));

      // 3. Commit V_cur to swizzled s_v (dead since prev Barrier #2) & free kv_buf.
      kv_buf.store_swizzled(&sm.s_v[0][0], wid, lane);

      // 4. Resolve next tile's KV metadata into dead meta[next_slot].
      if (next_kv_tile < tile_kv_hi) resolve_kv_meta(next_kv_tile, next_slot);

      // 5. In-warp Online Softmax for both r_e & r_o (warp-private s_p) + O rescale.
      {
        const int32_t r_e = wid * 8 + ((lane & 16) >> 2) + (lane & 1);
        const int32_t c0 = ((lane >> 2) & 3) * 8 + (lane & 2);
        const float scale_log2 = softmax_scale * kLog2E;
        const bool is_fast = (sm.s_valid_all[cur_slot] != 0u) &&
                             (kv_tile >= sm.s_max_q_lo) &&
                             (kv_tile + kBN <= sm.s_min_q_hi);
        float alpha_e, alpha_o;
        if (is_fast) {
          alpha_e = run_online_softmax_row_bn32<kCodec, true>(
              sm, r_e, c0, kv_tile, cur_slot, scale_log2,
              s_tile.v0, s_tile.v1, s_tile.v4, s_tile.v5, m_e, l_e);
          alpha_o = run_online_softmax_row_bn32<kCodec, true>(
              sm, r_e + 2, c0, kv_tile, cur_slot, scale_log2,
              s_tile.v2, s_tile.v3, s_tile.v6, s_tile.v7, m_o, l_o);
        } else {
          alpha_e = run_online_softmax_row_bn32<kCodec, false>(
              sm, r_e, c0, kv_tile, cur_slot, scale_log2,
              s_tile.v0, s_tile.v1, s_tile.v4, s_tile.v5, m_e, l_e);
          alpha_o = run_online_softmax_row_bn32<kCodec, false>(
              sm, r_e + 2, c0, kv_tile, cur_slot, scale_log2,
              s_tile.v2, s_tile.v3, s_tile.v6, s_tile.v7, m_o, l_o);
        }
        if (alpha_e != 1.0f || alpha_o != 1.0f) o_acc.scale_rows(alpha_e, alpha_o);
      }

      // 6. BARRIER #1 of 2: s_v (V_cur), s_p, and meta[next] ready; s_k dead!
      __syncthreads();

      // 7. Issue K_next global load into registers overlapped with PV HMMA.
      if (next_kv_tile < tile_kv_hi) {
        kv_buf.load(k_cache, sm.s_slot_head[next_slot], sm.s_valid[next_slot], wid, lane);
      }

      // 8. Compute PV (8 x 256 x 32) from warp-private s_p & s_v into o_acc.
      pv_accumulate_d256_bm96(o_acc, &sm.s_p[q_row_smem][0], &sm.s_v[0][0], lane);

      // 9. Commit K_next to dead s_k + BARRIER #2 of 2: s_k ready, s_v dead!
      if (next_kv_tile < tile_kv_hi) {
        kv_buf.store_swizzled(&sm.s_k[0][0], wid, lane);
        __syncthreads();
      }
      cur_slot = next_slot;
    }
  }

  // Epilogue: s_q & s_k are dead after Barrier #1 (or Prologue Barrier #2 when
  // 0 tiles ran). Normalize O into s_q[96][264], stage output row indices into
  // dead s_k[0], sync once, and emit 8 coalesced uint4 stores/warp.
  constexpr float kVDiv = (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) ? 128.0f : 1.0f;
  const float inv_l_e = (l_e > 0.0f) ? (1.0f / (l_e * kVDiv)) : 0.0f;
  const float inv_l_o = (l_o > 0.0f) ? (1.0f / (l_o * kVDiv)) : 0.0f;
  const int32_t r_e = wid * 8 + ((lane & 16) >> 2) + (lane & 1), r_o = r_e + 2;
  const int32_t c0 = ((lane >> 2) & 3) * 8 + (lane & 2);
  o_acc.t0.store_half_smem(&sm.s_q[0][0], 264, r_e, r_o, 0 + c0, inv_l_e, inv_l_o);
  o_acc.t1.store_half_smem(&sm.s_q[0][0], 264, r_e, r_o, 32 + c0, inv_l_e, inv_l_o);
  o_acc.t2.store_half_smem(&sm.s_q[0][0], 264, r_e, r_o, 64 + c0, inv_l_e, inv_l_o);
  o_acc.t3.store_half_smem(&sm.s_q[0][0], 264, r_e, r_o, 96 + c0, inv_l_e, inv_l_o);
  o_acc.t4.store_half_smem(&sm.s_q[0][0], 264, r_e, r_o, 128 + c0, inv_l_e, inv_l_o);
  o_acc.t5.store_half_smem(&sm.s_q[0][0], 264, r_e, r_o, 160 + c0, inv_l_e, inv_l_o);
  o_acc.t6.store_half_smem(&sm.s_q[0][0], 264, r_e, r_o, 192 + c0, inv_l_e, inv_l_o);
  o_acc.t7.store_half_smem(&sm.s_q[0][0], 264, r_e, r_o, 224 + c0, inv_l_e, inv_l_o);

  int64_t* s_q_row_ep = reinterpret_cast<int64_t*>(&sm.s_k[0][0]);
  const int32_t tid_ep = (wid << 5) | lane;
  if (tid_ep < kBM) {
    const int32_t seq_ep = static_cast<int32_t>(blockIdx.z);
    const int32_t kv_head_ep = static_cast<int32_t>(blockIdx.y);
    const int32_t gqa_ep = num_q_heads / num_kv_heads;
    const int32_t q_start_ep = __ldg(query_start_loc + seq_ep);
    const int32_t q_len_ep = __ldg(query_start_loc + seq_ep + 1) - q_start_ep;
    const int32_t gq =
        ((static_cast<int32_t>(gridDim.x) - 1) - static_cast<int32_t>(blockIdx.x)) * kBM + tid_ep;
    if (gq < q_len_ep * gqa_ep) {
      const int32_t qi = gq / gqa_ep;
      const int32_t qh = kv_head_ep * gqa_ep + (gq - qi * gqa_ep);
      s_q_row_ep[tid_ep] = static_cast<int64_t>(q_start_ep + qi) * num_q_heads + qh;
    } else {
      s_q_row_ep[tid_ep] = -1;
    }
  }
  __syncthreads();

#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    const int32_t r = wid + k * 12;
    const int64_t qr = s_q_row_ep[r];
    if (qr >= 0) {
      store_half8_u4(output + (qr << 8) + (lane << 3),
                     *reinterpret_cast<const uint4*>(&sm.s_q[r][lane << 3]));
    }
  }
}

template <OnecatKvCodec kCodec>
static void ensure_bm96_prefill_smem(int dev) {
  constexpr size_t kSmem = sizeof(FlashPrefillD256Bm96Smem);
  static std::mutex mu;
  static std::atomic<uint32_t> mask{0u};
  const uint32_t bit = 1u << (dev & 31);
  if ((mask.load(std::memory_order_acquire) & bit) != 0u) return;
  std::lock_guard<std::mutex> lk(mu);
  if ((mask.load(std::memory_order_relaxed) & bit) == 0u) {
    cudaFuncSetAttribute(
        flash_v100_paged_prefill_d256_bm96_bn32_kernel<kCodec>,
        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(
        flash_v100_paged_prefill_d256_bm96_bn32_kernel<kCodec>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem));
    mask.fetch_or(bit, std::memory_order_release);
  }
}

// GQA-Grouped cuBLASLt D=256 Paged Prefill (FP16 / INT8 / FP8): transposed
// K_block + one-time micro-timed OP_N/OP_N cuBLASLt + streaming online softmax.
struct AttnLtKey {
  int32_t op_a, op_b, m, n, k, lda, ldb, ldc;
  bool operator==(const AttnLtKey& o) const {
    return op_a == o.op_a && op_b == o.op_b && m == o.m && n == o.n &&
           k == o.k && lda == o.lda && ldb == o.ldb && ldc == o.ldc;
  }
};

struct AttnLtKeyHash {
  size_t operator()(const AttnLtKey& s) const noexcept {
    size_t h = static_cast<size_t>(s.op_a);
    const int32_t f[7] = {s.op_b, s.m, s.n, s.k, s.lda, s.ldb, s.ldc};
    for (int i = 0; i < 7; ++i) h = (h * 1315423911ULL) ^ static_cast<size_t>(f[i]);
    return h;
  }
};

struct AttnLtPlan {
  cublasLtMatmulDesc_t op_desc = nullptr;
  cublasLtMatrixLayout_t lay_a = nullptr, lay_b = nullptr, lay_c = nullptr;
  cublasLtMatmulAlgo_t algo{};
  size_t req_ws = 0;
  bool has_algo = false;
};

struct AttnLtDevState {
  std::mutex mu;
  int32_t sm_count = 0;
  std::unordered_map<AttnLtKey, AttnLtPlan, AttnLtKeyHash> plans;
};

static AttnLtDevState g_attn_lt_devs[16];

static bool decode_lt_tile(int tile_id, int32_t& tm, int32_t& tn, float& perf) {
  switch (tile_id) {
    case 24: tm = 256; tn = 128; perf = 1.00f; return true;
    case 23: tm = 128; tn = 256; perf = 1.00f; return true;
    case 20: tm = 128; tn = 128; perf = 0.94f; return true;
    case 21: tm = 256; tn = 64;  perf = 0.90f; return true;
    case 19: tm = 64;  tn = 256; perf = 0.90f; return true;
    case 18: tm = 128; tn = 64;  perf = 0.85f; return true;
    case 17: tm = 64;  tn = 128; perf = 0.85f; return true;
    case 15: tm = 64;  tn = 64;  perf = 0.76f; return true;
    default: return false;
  }
}

static AttnLtPlan create_attn_lt_descs(cublasOperation_t op_a,
                                       cublasOperation_t op_b, int32_t m_lt,
                                       int32_t n_lt, int32_t k_lt, int32_t lda,
                                       int32_t ldb, int32_t ldc) {
  AttnLtPlan plan{};
  cublasLtMatmulDescCreate(&plan.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a));
  cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b));
  const uint64_t a_r = static_cast<uint64_t>((op_a == CUBLAS_OP_N) ? m_lt : k_lt);
  const uint64_t a_c = static_cast<uint64_t>((op_a == CUBLAS_OP_N) ? k_lt : m_lt);
  const uint64_t b_r = static_cast<uint64_t>((op_b == CUBLAS_OP_N) ? k_lt : n_lt);
  const uint64_t b_c = static_cast<uint64_t>((op_b == CUBLAS_OP_N) ? n_lt : k_lt);
  cublasLtMatrixLayoutCreate(&plan.lay_a, CUDA_R_16F, a_r, a_c, lda);
  cublasLtMatrixLayoutCreate(&plan.lay_b, CUDA_R_16F, b_r, b_c, ldb);
  cublasLtMatrixLayoutCreate(&plan.lay_c, CUDA_R_16F, static_cast<uint64_t>(m_lt),
                             static_cast<uint64_t>(n_lt), ldc);
  return plan;
}

static void select_attn_lt_algo(cublasLtHandle_t lt, size_t ws_bytes,
                                int32_t sm_count, int32_t m_lt, int32_t n_lt,
                                int32_t k_lt, const __half* a_ptr,
                                const __half* b_ptr, __half* c_ptr, void* ws,
                                cudaStream_t cu_stream, AttnLtPlan& plan) {
  cublasLtMatmulPreference_t pref = nullptr;
  cublasLtMatmulPreferenceCreate(&pref);
  cublasLtMatmulPreferenceSetAttribute(
      pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
  constexpr int kMaxHeur = 24;
  cublasLtMatmulHeuristicResult_t res[kMaxHeur];
  int n_found = 0;
  const cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
      lt, plan.op_desc, plan.lay_a, plan.lay_b, plan.lay_c, plan.lay_c, pref,
      kMaxHeur, res, &n_found);
  cublasLtMatmulPreferenceDestroy(pref);
  if (hst != CUBLAS_STATUS_SUCCESS || n_found <= 0) return;

  const int64_t sms = (sm_count > 0) ? static_cast<int64_t>(sm_count) : 80LL;
  struct Cand { cublasLtMatmulAlgo_t algo; size_t req_ws; float score; };
  Cand cands[32];
  int n_cands = 0;
  auto push_cand = [&](const cublasLtMatmulAlgo_t& a, size_t rws, float sc) {
    if (n_cands < 32) { cands[n_cands++] = Cand{a, rws, sc}; }
  };
  for (int i = 0; i < n_found; ++i) {
    if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize > ws_bytes) continue;
    int aid = 0, tid = 0, sk = 1;
    size_t sz = 0;
    cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_ID, &aid, sizeof(aid), &sz);
    cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tid, sizeof(tid), &sz);
    cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk), &sz);
    if (sk < 1) sk = 1;
    int32_t tm = 128, tn = 128;
    float perf = 0.85f;
    decode_lt_tile(tid, tm, tn, perf);
    const int64_t gm = (static_cast<int64_t>(m_lt) + tm - 1) / tm;
    const int64_t gn = (static_cast<int64_t>(n_lt) + tn - 1) / tn;
    const int64_t ctas = gm * gn * sk;
    const int64_t waves = (ctas + sms - 1) / sms;
    const float wave_eff = static_cast<float>(ctas) / static_cast<float>(waves * sms);
    push_cand(res[i].algo, res[i].workspaceSize,
              perf * wave_eff * (1.0f - 0.004f * static_cast<float>(i)));
    // Narrow-M PV shapes (m_lt == 256): also probe Split-K {2, 4} for BOTH
    // s884gemm (aid=21) and Kernel2 up to 2 CTAs/SM.
    if (m_lt == 256 && sk == 1 && ctas <= 2 * sms && k_lt >= 1024 &&
        ws_bytes >= (1024ULL * 1024ULL)) {
      for (int32_t try_sk : {2, 4}) {
        if ((k_lt / try_sk) < 256 || (k_lt % (try_sk * 32)) != 0 ||
            (ctas * try_sk) > 4 * sms) continue;
        cublasLtMatmulAlgo_t trial = res[i].algo;
        uint32_t red_scheme = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
        if (cublasLtMatmulAlgoConfigSetAttribute(&trial, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &try_sk, sizeof(try_sk)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulAlgoConfigSetAttribute(&trial, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red_scheme, sizeof(red_scheme)) != CUBLAS_STATUS_SUCCESS) {
          continue;
        }
        cublasLtMatmulHeuristicResult_t chk{};
        if (cublasLtMatmulAlgoCheck(lt, plan.op_desc, plan.lay_a, plan.lay_b,
                                    plan.lay_c, plan.lay_c, &trial, &chk) == CUBLAS_STATUS_SUCCESS &&
            chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= ws_bytes) {
          const int64_t s_ctas = ctas * try_sk;
          const int64_t s_waves = (s_ctas + sms - 1) / sms;
          const float s_weff = static_cast<float>(s_ctas) / static_cast<float>(s_waves * sms);
          push_cand(trial, chk.workspaceSize, perf * s_weff * 0.99f);
        }
      }
    }
  }
  if (n_cands == 0) return;

  // Sort candidates by score descending so Split-K & wave-aligned algos are
  // always inside the micro-timed top-16 window!
  std::sort(cands, cands + n_cands,
            [](const Cand& a, const Cand& b) { return a.score > b.score; });

  // Deterministic one-time micro-timing per (op, M, N, K) outside CUDA Graph
  // capture (c_ptr is dead scratch overwritten with beta=0 right after).
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusActive;
  const bool can_time = (a_ptr != nullptr && b_ptr != nullptr && c_ptr != nullptr &&
                         cudaStreamIsCapturing(cu_stream, &cap_st) == cudaSuccess &&
                         cap_st == cudaStreamCaptureStatusNone &&
                         static_cast<int64_t>(m_lt) * n_lt * k_lt >= (256LL * 1024LL * 256LL));
  if (can_time && n_cands > 1) {
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    if (cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess) {
      const float alpha_t = 1.0f, beta_t = 0.0f;
      int best_i = -1;
      float best_ms = 1e30f;
      const int limit = std::min<int>(n_cands, 16);
      for (int i = 0; i < limit; ++i) {
        if (cublasLtMatmul(lt, plan.op_desc, &alpha_t, a_ptr, plan.lay_a, b_ptr,
                           plan.lay_b, &beta_t, c_ptr, plan.lay_c, c_ptr,
                           plan.lay_c, &cands[i].algo, ws, ws_bytes, cu_stream) != CUBLAS_STATUS_SUCCESS) {
          continue;
        }
        cudaEventRecord(ev0, cu_stream);
        cublasLtMatmul(lt, plan.op_desc, &alpha_t, a_ptr, plan.lay_a, b_ptr,
                       plan.lay_b, &beta_t, c_ptr, plan.lay_c, c_ptr,
                       plan.lay_c, &cands[i].algo, ws, ws_bytes, cu_stream);
        cublasLtMatmul(lt, plan.op_desc, &alpha_t, a_ptr, plan.lay_a, b_ptr,
                       plan.lay_b, &beta_t, c_ptr, plan.lay_c, c_ptr,
                       plan.lay_c, &cands[i].algo, ws, ws_bytes, cu_stream);
        cudaEventRecord(ev1, cu_stream);
        if (cudaEventSynchronize(ev1) == cudaSuccess) {
          float ms = 1e30f;
          if (cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess && ms < best_ms) {
            best_ms = ms; best_i = i;
          }
        }
      }
      cudaEventDestroy(ev0);
      cudaEventDestroy(ev1);
      if (best_i >= 0) {
        plan.algo = cands[best_i].algo;
        plan.req_ws = cands[best_i].req_ws;
        plan.has_algo = true;
        return;
      }
    } else {
      if (ev0) cudaEventDestroy(ev0);
      if (ev1) cudaEventDestroy(ev1);
    }
  }
  int best_i = 0;
  for (int i = 1; i < n_cands; ++i) {
    if (cands[i].score > cands[best_i].score) best_i = i;
  }
  plan.algo = cands[best_i].algo;
  plan.req_ws = cands[best_i].req_ws;
  plan.has_algo = true;
}

static void destroy_attn_lt_plan(const AttnLtPlan& plan) {
  if (plan.lay_c) cublasLtMatrixLayoutDestroy(plan.lay_c);
  if (plan.lay_b) cublasLtMatrixLayoutDestroy(plan.lay_b);
  if (plan.lay_a) cublasLtMatrixLayoutDestroy(plan.lay_a);
  if (plan.op_desc) cublasLtMatmulDescDestroy(plan.op_desc);
}

static OnecatStatus attn_cublaslt_gemm_f16_f32acc(
    OnecatSession sess, int dev, cublasOperation_t op_a, cublasOperation_t op_b,
    int32_t m_lt, int32_t n_lt, int32_t k_lt, float alpha, const __half* a_ptr,
    int32_t lda, const __half* b_ptr, int32_t ldb, __half* c_ptr, int32_t ldc,
    cudaStream_t cu_stream) {
  cublasLtHandle_t lt = onecat::detail::unwrap_cublaslt(sess);
  size_t raw_ws_bytes = 0;
  void* ws = onecat::detail::unwrap_cublas_ws(sess, &raw_ws_bytes);
  if (lt == nullptr) {
    onecat::detail::set_last_error("paged_attention: null session cublasLt");
    return ONECAT_ERR_CUDA;
  }
  const size_t ws_bytes =
      (ws != nullptr) ? std::min<size_t>(raw_ws_bytes, 16ULL * 1024ULL * 1024ULL) : 0u;

  auto& st = g_attn_lt_devs[dev & 15];
  AttnLtPlan plan{};
  bool found = false, transient = false;
  int32_t sm_count = 80;
  const AttnLtKey key{static_cast<int32_t>(op_a), static_cast<int32_t>(op_b),
                      m_lt, n_lt, k_lt, lda, ldb, ldc};
  {
    std::lock_guard<std::mutex> lk(st.mu);
    if (st.sm_count <= 0) {
      int attr = 0;
      st.sm_count = (cudaDeviceGetAttribute(&attr, cudaDevAttrMultiProcessorCount, dev) ==
                         cudaSuccess && attr > 0) ? attr : 80;
    }
    sm_count = st.sm_count;
    auto it = st.plans.find(key);
    if (it != st.plans.end()) { plan = it->second; found = true; }
  }
  if (!found) {
    plan = create_attn_lt_descs(op_a, op_b, m_lt, n_lt, k_lt, lda, ldb, ldc);
    select_attn_lt_algo(lt, ws_bytes, sm_count, m_lt, n_lt, k_lt, a_ptr, b_ptr,
                        c_ptr, ws, cu_stream, plan);
    std::lock_guard<std::mutex> lk(st.mu);
    auto it = st.plans.find(key);
    if (it != st.plans.end()) {
      destroy_attn_lt_plan(plan);
      plan = it->second;
    } else if (st.plans.size() < 512u) {
      st.plans.emplace(key, plan);
    } else {
      transient = true;
    }
  }

  const float beta = 0.0f;
  const bool use_algo = plan.has_algo && (plan.req_ws <= ws_bytes);
  cublasStatus_t status = cublasLtMatmul(
      lt, plan.op_desc, &alpha, a_ptr, plan.lay_a, b_ptr, plan.lay_b, &beta,
      c_ptr, plan.lay_c, c_ptr, plan.lay_c, use_algo ? &plan.algo : nullptr,
      ws, ws_bytes, cu_stream);
  if (status != CUBLAS_STATUS_SUCCESS && use_algo) {
    status = cublasLtMatmul(lt, plan.op_desc, &alpha, a_ptr, plan.lay_a, b_ptr,
                            plan.lay_b, &beta, c_ptr, plan.lay_c, c_ptr,
                            plan.lay_c, nullptr, ws, ws_bytes, cu_stream);
  }
  if (transient) destroy_attn_lt_plan(plan);
  if (status != CUBLAS_STATUS_SUCCESS) {
    onecat::detail::set_last_error("paged_attention: cublasLtMatmul failed");
    return ONECAT_ERR_CUDA;
  }
  return ONECAT_OK;
}

// Gather K (transposed [256, cur_b_pad] for OP_N/OP_N s884gemm/Kernel2 QK^T)
// and V ([cur_b_pad, 256] for OP_N/OP_N PV) in 32-token CTAs (16.5 KiB SMEM).
template <OnecatKvCodec kCodec>
__global__ __launch_bounds__(256, 4) void flash_v100_gather_kv_block_d256_kernel(
    const void* __restrict__ k_cache, const void* __restrict__ v_cache,
    const float* __restrict__ k_scales, const float* __restrict__ v_scales,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens, __half* __restrict__ k_block,
    __half* __restrict__ v_block, int32_t kv_start, int32_t cur_b,
    int32_t cur_b_pad, int32_t kv_head, int32_t num_kv_heads,
    int32_t max_blocks_per_seq, int32_t block_size, int32_t block_size_shift) {
  __shared__ __align__(16) __half s_k[32][264];
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t t_base = static_cast<int32_t>(blockIdx.x) * 32;
  const int32_t actual_kv_len = __ldg(seq_lens + 0);

#pragma unroll
  for (int32_t pass = 0; pass < 4; ++pass) {
    const int32_t r = pass * 8 + warp;
    const int32_t local_t = t_base + r;
    const int32_t kv_pos = kv_start + local_t;
    uint4 k_out = make_uint4(0u, 0u, 0u, 0u);
    uint4 v_out = make_uint4(0u, 0u, 0u, 0u);
    if (local_t < cur_b && kv_pos < actual_kv_len) {
      int32_t lblk = 0, boff = 0;
      kv_pos_to_block_off(kv_pos, block_size, block_size_shift, lblk, boff);
      const int32_t pblk = (lblk >= 0 && lblk < max_blocks_per_seq)
                               ? __ldg(block_table + lblk) : -1;
      if (pblk >= 0) {
        const int64_t sh =
            (static_cast<int64_t>(pblk) * block_size + boff) * num_kv_heads + kv_head;
        const int64_t elem_off = (sh << 8) + (lane << 3);
        if constexpr (kCodec == ONECAT_KV_FP16) {
          k_out = __ldcs(reinterpret_cast<const uint4*>(
              static_cast<const __half*>(k_cache) + elem_off));
          v_out = __ldcs(reinterpret_cast<const uint4*>(
              static_cast<const __half*>(v_cache) + elem_off));
        } else {
          constexpr float kScMul =
              (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) ? 128.0f : 256.0f;
          const half2 k_sc2 = __half2half2(__float2half_rn(__ldg(k_scales + sh) * kScMul));
          const half2 v_sc2 = __half2half2(__float2half_rn(__ldg(v_scales + sh) * kScMul));
          const uint2 kr = __ldcs(reinterpret_cast<const uint2*>(
              static_cast<const uint8_t*>(k_cache) + elem_off));
          const uint2 vr = __ldcs(reinterpret_cast<const uint2*>(
              static_cast<const uint8_t*>(v_cache) + elem_off));
          auto cvt_q8 = [](uint32_t w, half2 sc_h2) -> uint2 {
            const uint32_t lo = (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD)
                                    ? int8x2_to_half2_div128(w, 0x4140u)
                                    : e4m3x2_to_half2_div256(w, 0x4140u);
            const uint32_t hi = (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD)
                                    ? int8x2_to_half2_div128(w, 0x4342u)
                                    : e4m3x2_to_half2_div256(w, 0x4342u);
            const half2 h01 = __hmul2(*reinterpret_cast<const half2*>(&lo), sc_h2);
            const half2 h23 = __hmul2(*reinterpret_cast<const half2*>(&hi), sc_h2);
            return make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                              *reinterpret_cast<const uint32_t*>(&h23));
          };
          const uint2 k01 = cvt_q8(kr.x, k_sc2), k23 = cvt_q8(kr.y, k_sc2);
          const uint2 v01 = cvt_q8(vr.x, v_sc2), v23 = cvt_q8(vr.y, v_sc2);
          k_out = make_uint4(k01.x, k01.y, k23.x, k23.y);
          v_out = make_uint4(v01.x, v01.y, v23.x, v23.y);
        }
      }
    }
    *reinterpret_cast<uint4*>(&s_k[r][lane << 3]) = k_out;
    if (local_t < cur_b_pad) {
      *reinterpret_cast<uint4*>(v_block + (static_cast<int64_t>(local_t) << 8) +
                                (lane << 3)) = v_out;
    }
  }
  __syncthreads();
  if (t_base + lane < cur_b_pad) {
#pragma unroll 4
    for (int32_t d = warp; d < 256; d += 8) {
      k_block[static_cast<int64_t>(d) * cur_b_pad + t_base + lane] = s_k[lane][d];
    }
  }
}

__global__ __launch_bounds__(256, 4) void flash_v100_extract_q_head_d256_kernel(
    const __half* __restrict__ q, __half* __restrict__ q_h, int32_t q_len,
    int32_t gqa_ratio, int32_t kv_head, int32_t num_q_heads) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 8 + warp;
  if (row >= q_len * gqa_ratio) return;
  const int32_t tok = row / gqa_ratio;
  const int32_t qh = kv_head * gqa_ratio + (row - tok * gqa_ratio);
  *reinterpret_cast<uint4*>(q_h + (static_cast<int64_t>(row) << 8) + (lane << 3)) =
      load_half8_u4(q + ((static_cast<int64_t>(tok) * num_q_heads + qh) << 8) + (lane << 3));
}

template <bool kMasked>
static __device__ __forceinline__ float u4_half8_max(
    uint4 raw, int32_t col_base, int32_t valid_cols) {
  if constexpr (kMasked) {
    if (col_base >= valid_cols) return -FLT_MAX;
  }
  const float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
  const float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
  const float2 f45 = __half22float2(*reinterpret_cast<const half2*>(&raw.z));
  const float2 f67 = __half22float2(*reinterpret_cast<const half2*>(&raw.w));
  if (!kMasked || col_base + 8 <= valid_cols) {
    return fmaxf(fmaxf(fmaxf(f01.x, f01.y), fmaxf(f23.x, f23.y)),
                 fmaxf(fmaxf(f45.x, f45.y), fmaxf(f67.x, f67.y)));
  }
  const int32_t rem = valid_cols - col_base;
  float mx = f01.x;
  if (rem > 1) mx = fmaxf(mx, f01.y);
  if (rem > 2) mx = fmaxf(mx, f23.x);
  if (rem > 3) mx = fmaxf(mx, f23.y);
  if (rem > 4) mx = fmaxf(mx, f45.x);
  if (rem > 5) mx = fmaxf(mx, f45.y);
  if (rem > 6) mx = fmaxf(mx, f67.x);
  return mx;
}

template <bool kMasked>
static __device__ __forceinline__ float u4_half8_exp2_pack(
    uint4 raw, float m_new, int32_t col_base, int32_t valid_cols,
    bool has_valid, uint4& out_u4) {
  if (!has_valid || (kMasked && col_base >= valid_cols)) {
    out_u4 = make_uint4(0u, 0u, 0u, 0u);
    return 0.0f;
  }
  const float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
  const float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
  const float2 f45 = __half22float2(*reinterpret_cast<const half2*>(&raw.z));
  const float2 f67 = __half22float2(*reinterpret_cast<const half2*>(&raw.w));
  float p0, p1, p2, p3, p4, p5, p6, p7;
  if (!kMasked || col_base + 8 <= valid_cols) {
    p0 = fast_exp2(f01.x - m_new); p1 = fast_exp2(f01.y - m_new);
    p2 = fast_exp2(f23.x - m_new); p3 = fast_exp2(f23.y - m_new);
    p4 = fast_exp2(f45.x - m_new); p5 = fast_exp2(f45.y - m_new);
    p6 = fast_exp2(f67.x - m_new); p7 = fast_exp2(f67.y - m_new);
  } else {
    const int32_t rem = valid_cols - col_base;
    p0 = fast_exp2(f01.x - m_new);
    p1 = (rem > 1) ? fast_exp2(f01.y - m_new) : 0.0f;
    p2 = (rem > 2) ? fast_exp2(f23.x - m_new) : 0.0f;
    p3 = (rem > 3) ? fast_exp2(f23.y - m_new) : 0.0f;
    p4 = (rem > 4) ? fast_exp2(f45.x - m_new) : 0.0f;
    p5 = (rem > 5) ? fast_exp2(f45.y - m_new) : 0.0f;
    p6 = (rem > 6) ? fast_exp2(f67.x - m_new) : 0.0f;
    p7 = 0.0f;
  }
  const half2 h01 = __floats2half2_rn(p0, p1), h23 = __floats2half2_rn(p2, p3);
  const half2 h45 = __floats2half2_rn(p4, p5), h67 = __floats2half2_rn(p6, p7);
  out_u4 = make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                      *reinterpret_cast<const uint32_t*>(&h23),
                      *reinterpret_cast<const uint32_t*>(&h45),
                      *reinterpret_cast<const uint32_t*>(&h67));
  return ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
}

template <bool kFirstBlock, bool kFullInterior, int32_t kThreads, int32_t kChunks>
__global__ __launch_bounds__(kThreads, 1024 / kThreads)
void flash_v100_online_softmax_d256_kernel(
    __half* __restrict__ s_block, float* __restrict__ m_acc,
    float* __restrict__ l_acc, float* __restrict__ alpha_out,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc, int32_t m_start,
    int32_t gqa_ratio, int32_t kv_start, int32_t cur_b, int32_t cur_b_pad,
    bool is_causal) {
  constexpr int32_t kWarps = kThreads >> 5;
  __shared__ alignas(16) float s_w[kWarps];

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t c0 = tid << 3;
  const int32_t c1 = c0 + (kThreads << 3);
  __half* row_ptr = s_block + static_cast<int64_t>(row) * cur_b_pad;

  int32_t valid_cols = cur_b_pad;
  if constexpr (!kFullInterior) {
    const int32_t q_len = __ldg(query_start_loc + 1) - __ldg(query_start_loc + 0);
    const int32_t actual_kv_len = __ldg(seq_lens + 0);
    int32_t row_kv_hi = actual_kv_len;
    if (is_causal) {
      const int32_t qi = (m_start + row) / gqa_ratio;
      row_kv_hi = min(actual_kv_len, (actual_kv_len - q_len) + qi + 1);
    }
    valid_cols = min(cur_b, max(0, row_kv_hi - kv_start));
  }

  uint4 r0 = make_uint4(0u, 0u, 0u, 0u), r1 = make_uint4(0u, 0u, 0u, 0u);
  float tmax = -FLT_MAX;
  if constexpr (kFullInterior) {
    r0 = __ldcs(reinterpret_cast<const uint4*>(row_ptr + c0));
    if constexpr (kChunks == 2) {
      r1 = __ldcs(reinterpret_cast<const uint4*>(row_ptr + c1));
      tmax = fmaxf(u4_half8_max<false>(r0, 0, 0), u4_half8_max<false>(r1, 0, 0));
    } else {
      tmax = u4_half8_max<false>(r0, 0, 0);
    }
  } else {
    if (c0 < valid_cols) {
      r0 = __ldcs(reinterpret_cast<const uint4*>(row_ptr + c0));
      tmax = u4_half8_max<true>(r0, c0, valid_cols);
    }
    if constexpr (kChunks == 2) {
      if (c1 < valid_cols) {
        r1 = __ldcs(reinterpret_cast<const uint4*>(row_ptr + c1));
        tmax = fmaxf(tmax, u4_half8_max<true>(r1, c1, valid_cols));
      }
    }
  }

  tmax = warp_reduce_max(tmax);
  if (lane == 0) s_w[warp] = tmax;
  __syncthreads();  // Barrier #1 of 2

  float tile_max;
  if constexpr (kWarps == 2) {
    tile_max = fmaxf(s_w[0], s_w[1]);
  } else if constexpr (kWarps == 4) {
    const float4 w0 = *reinterpret_cast<const float4*>(&s_w[0]);
    tile_max = fmaxf(fmaxf(w0.x, w0.y), fmaxf(w0.z, w0.w));
  } else {
    const float4 w0 = *reinterpret_cast<const float4*>(&s_w[0]);
    const float4 w1 = *reinterpret_cast<const float4*>(&s_w[4]);
    tile_max = fmaxf(fmaxf(fmaxf(w0.x, w0.y), fmaxf(w0.z, w0.w)),
                     fmaxf(fmaxf(w1.x, w1.y), fmaxf(w1.z, w1.w)));
  }

  const bool has_valid = (tile_max > -1e30f);
  float old_max = -FLT_MAX, old_l = 0.0f;
  if constexpr (!kFirstBlock) {
    old_max = __ldg(m_acc + row);
    old_l = __ldg(l_acc + row);
  }
  const float m_new = has_valid ? fmaxf(old_max, tile_max) : old_max;
  const float alpha =
      has_valid
          ? ((old_l > 0.0f)
                 ? ((m_new > old_max) ? fast_exp2(old_max - m_new) : 1.0f)
                 : 0.0f)
          : 1.0f;

  float tsum = 0.0f;
  uint4 p_out;
  if constexpr (kFullInterior) {
    tsum = u4_half8_exp2_pack<false>(r0, m_new, 0, 0, has_valid, p_out);
    __stcs(reinterpret_cast<uint4*>(row_ptr + c0), p_out);
    if constexpr (kChunks == 2) {
      tsum += u4_half8_exp2_pack<false>(r1, m_new, 0, 0, has_valid, p_out);
      __stcs(reinterpret_cast<uint4*>(row_ptr + c1), p_out);
    }
  } else {
    if (c0 < cur_b_pad) {
      tsum = u4_half8_exp2_pack<true>(r0, m_new, c0, valid_cols, has_valid, p_out);
      __stcs(reinterpret_cast<uint4*>(row_ptr + c0), p_out);
    }
    if constexpr (kChunks == 2) {
      if (c1 < cur_b_pad) {
        tsum += u4_half8_exp2_pack<true>(r1, m_new, c1, valid_cols, has_valid, p_out);
        __stcs(reinterpret_cast<uint4*>(row_ptr + c1), p_out);
      }
    }
  }

  tsum = warp_reduce_sum(tsum);
  if (lane == 0) s_w[warp] = tsum;
  __syncthreads();  // Barrier #2 of 2

  if (tid == 0) {
    float tile_l;
    if constexpr (kWarps == 2) {
      tile_l = s_w[0] + s_w[1];
    } else if constexpr (kWarps == 4) {
      tile_l = (s_w[0] + s_w[1]) + (s_w[2] + s_w[3]);
    } else {
      tile_l = ((s_w[0] + s_w[1]) + (s_w[2] + s_w[3])) +
               ((s_w[4] + s_w[5]) + (s_w[6] + s_w[7]));
    }
    m_acc[row] = m_new;
    l_acc[row] = has_valid ? fmaf(old_l, alpha, tile_l) : old_l;
    alpha_out[row] = alpha;
  }
}

template <int32_t kT, int32_t kC>
static void launch_online_softmax_tc(
    __half* s_blk, float* m_acc, float* l_acc, float* alpha,
    const int32_t* sl, const int32_t* qsl, unsigned int grid, int32_t m_start,
    int32_t gqa, int32_t kv_s, int32_t cur_b, int32_t pad, bool causal,
    bool fb, bool fi, cudaStream_t st) {
#define ONECAT_LAUNCH_SM(FB, FI)                                               \
  flash_v100_online_softmax_d256_kernel<FB, FI, kT, kC><<<grid, kT, 0, st>>>(  \
      s_blk, m_acc, l_acc, alpha, sl, qsl, m_start, gqa, kv_s, cur_b, pad, causal)
  if (fi) {
    if (fb) ONECAT_LAUNCH_SM(true, true); else ONECAT_LAUNCH_SM(false, true);
  } else {
    if (fb) ONECAT_LAUNCH_SM(true, false); else ONECAT_LAUNCH_SM(false, false);
  }
#undef ONECAT_LAUNCH_SM
}

static void launch_online_softmax_d256(
    __half* s_blk, float* m_acc, float* l_acc, float* alpha,
    const int32_t* sl, const int32_t* qsl, int32_t num_rows, int32_t m_start,
    int32_t gqa, int32_t kv_s, int32_t cur_b, int32_t pad, bool causal,
    bool fb, bool fi, cudaStream_t st) {
  const unsigned int g = static_cast<unsigned int>(num_rows);
  if (pad <= 512) {
    launch_online_softmax_tc<64, 1>(s_blk, m_acc, l_acc, alpha, sl, qsl, g, m_start, gqa, kv_s, cur_b, pad, causal, fb, fi && (pad == 512), st);
  } else if (pad <= 1024) {
    launch_online_softmax_tc<128, 1>(s_blk, m_acc, l_acc, alpha, sl, qsl, g, m_start, gqa, kv_s, cur_b, pad, causal, fb, fi && (pad == 1024), st);
  } else if (pad <= 2048) {
    launch_online_softmax_tc<256, 1>(s_blk, m_acc, l_acc, alpha, sl, qsl, g, m_start, gqa, kv_s, cur_b, pad, causal, fb, fi && (pad == 2048), st);
  } else {
    launch_online_softmax_tc<256, 2>(s_blk, m_acc, l_acc, alpha, sl, qsl, g, m_start, gqa, kv_s, cur_b, pad, causal, fb, fi && (pad == 4096), st);
  }
}

template <bool kFirstBlock>
__global__ __launch_bounds__(256, 6) void flash_v100_o_accum_d256_kernel(
    float* __restrict__ o_acc, const __half* __restrict__ o_part,
    const float* __restrict__ alpha, int32_t num_rows) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 8 + warp;
  if (row >= num_rows) return;
  const int64_t off = (static_cast<int64_t>(row) << 8) + (lane << 3);
  const uint4 pv = __ldcs(reinterpret_cast<const uint4*>(o_part + off));
  const float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&pv.x));
  const float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&pv.y));
  const float2 f45 = __half22float2(*reinterpret_cast<const half2*>(&pv.z));
  const float2 f67 = __half22float2(*reinterpret_cast<const half2*>(&pv.w));
  float4* dst = reinterpret_cast<float4*>(o_acc + off);
  if constexpr (kFirstBlock) {
    __stcs(dst + 0, make_float4(f01.x, f01.y, f23.x, f23.y));
    __stcs(dst + 1, make_float4(f45.x, f45.y, f67.x, f67.y));
  } else {
    const float a = __ldg(alpha + row);
    if (a == 0.0f) {
      __stcs(dst + 0, make_float4(f01.x, f01.y, f23.x, f23.y));
      __stcs(dst + 1, make_float4(f45.x, f45.y, f67.x, f67.y));
    } else {
      const float4 c0 = __ldcs(dst + 0), c1 = __ldcs(dst + 1);
      __stcs(dst + 0, make_float4(fmaf(c0.x, a, f01.x), fmaf(c0.y, a, f01.y),
                                  fmaf(c0.z, a, f23.x), fmaf(c0.w, a, f23.y)));
      __stcs(dst + 1, make_float4(fmaf(c1.x, a, f45.x), fmaf(c1.y, a, f45.y),
                                  fmaf(c1.z, a, f67.x), fmaf(c1.w, a, f67.y)));
    }
  }
}

__global__ __launch_bounds__(256, 4) void flash_v100_o_epilogue_d256_kernel(
    const float* __restrict__ o_acc, const float* __restrict__ l_acc,
    __half* __restrict__ output, int32_t m_rows, int32_t gqa_ratio,
    int32_t kv_head, int32_t num_q_heads, int32_t num_kv_heads) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 8 + warp;
  if (row >= m_rows) return;
  const float l_val = __ldg(l_acc + row);
  const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
  int64_t dst_row = static_cast<int64_t>(row);
  if (num_kv_heads > 1) {
    const int32_t tok = row / gqa_ratio;
    const int32_t qh = kv_head * gqa_ratio + (row - tok * gqa_ratio);
    dst_row = static_cast<int64_t>(tok) * num_q_heads + qh;
  }
  const int64_t src_off = (static_cast<int64_t>(row) << 8) + (lane << 3);
  const float4 o0 = __ldg(reinterpret_cast<const float4*>(o_acc + src_off + 0));
  const float4 o1 = __ldg(reinterpret_cast<const float4*>(o_acc + src_off + 4));
  const half2 h01 = __floats2half2_rn(o0.x * inv_l, o0.y * inv_l);
  const half2 h23 = __floats2half2_rn(o0.z * inv_l, o0.w * inv_l);
  const half2 h45 = __floats2half2_rn(o1.x * inv_l, o1.y * inv_l);
  const half2 h67 = __floats2half2_rn(o1.z * inv_l, o1.w * inv_l);
  store_half8_u4(output + (dst_row << 8) + (lane << 3),
                 make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                            *reinterpret_cast<const uint32_t*>(&h23),
                            *reinterpret_cast<const uint32_t*>(&h45),
                            *reinterpret_cast<const uint32_t*>(&h67)));
}

template <OnecatKvCodec kCodec>
OnecatStatus try_cublaslt_prefill_d256(OnecatSession sess,
                                       const OnecatPagedAttnDesc* desc,
                                       int target_dev, cudaStream_t cu_stream,
                                       bool& ran_fast) {
  ran_fast = false;
  if (sess == nullptr || desc->num_seqs != 1 || desc->sliding_window > 0 ||
      desc->workspace == nullptr || desc->workspace_bytes == 0u ||
      desc->max_q_len < 64 || desc->num_tokens < 64 ||
      desc->num_tokens != desc->max_q_len || desc->max_kv_len < 1024 ||
      desc->max_kv_len < desc->num_tokens) {
    return ONECAT_OK;
  }
  const int32_t q_len = desc->num_tokens, kv_len = desc->max_kv_len;
  const int32_t gqa_ratio = desc->num_q_heads / desc->num_kv_heads;
  const int32_t m_rows = q_len * gqa_ratio;
  if (m_rows < 256) return ONECAT_OK;
  const int32_t dense_len = desc->is_causal ? (kv_len - q_len) : kv_len;

  const auto align256 = [](size_t n) -> size_t {
    return (n + 255u) & ~static_cast<size_t>(255u);
  };
  const bool need_extract_q =
      (desc->num_kv_heads > 1) || ((reinterpret_cast<uintptr_t>(desc->q) & 15u) != 0u);
  const size_t o_acc_bytes = align256(static_cast<size_t>(m_rows) * 256u * 4u);
  const size_t vec_m_bytes = align256(static_cast<size_t>(m_rows) * 4u);
  const size_t q_h_bytes =
      need_extract_q ? align256(static_cast<size_t>(m_rows) * 256u * 2u) : 0u;
  const size_t fixed_bytes = o_acc_bytes + 3u * vec_m_bytes + q_h_bytes;

  // Dynamic workspace planner: prefer b_kv=4096 (L2-resident K/V, 256t 8-warp
  // softmax) and 80-SM wave-aligned m_tile multiples of 10240 (1 full 256x128
  // PV wave at split_k=1) or 5120 (1 full 128x128 PV wave at sk=1).
  int32_t b_kv = 0, m_tile = 0;
  const int32_t eff_kv_span =
      std::max<int32_t>(dense_len, std::min<int32_t>(q_len, 1024));
  for (int32_t cand : {4096, 2048, 1024, 512}) {
    if (cand > 1024 && eff_kv_span <= (cand >> 1)) continue;
    const size_t kv_b = align256(static_cast<size_t>(cand) * 256u * 2u);
    if (fixed_bytes + 2u * kv_b + 1024u > desc->workspace_bytes) continue;
    const size_t rem = desc->workspace_bytes - fixed_bytes - 2u * kv_b - 512u;
    const size_t row_b = static_cast<size_t>(cand + 256) * 2u;
    const int32_t cap = static_cast<int32_t>(
        std::min<size_t>(static_cast<size_t>(m_rows), rem / row_b));
    int32_t chosen_m = 0;
    if (cap >= m_rows) {
      chosen_m = m_rows;
    } else if (cap >= 10240) {
      chosen_m = (cap / 10240) * 10240;  // Exact 80-SM PV waves (10240/128 = 80 CTAs!)
    } else if (cap >= 5120) {
      chosen_m = 5120;                   // Exact 40-CTA half-wave (Split-K=2 -> 80 CTAs!)
    } else if (cand <= 2048 && cap >= 2048) {
      chosen_m = cap & ~255;
    } else if (cand == 512 && cap >= 256) {
      chosen_m = cap & ~255;
    } else {
      continue;
    }
    const size_t op_b = align256(static_cast<size_t>(chosen_m) * 256u * 2u);
    const size_t sb_b = align256(static_cast<size_t>(chosen_m) * static_cast<size_t>(cand) * 2u);
    if (fixed_bytes + 2u * kv_b + op_b + sb_b <= desc->workspace_bytes) {
      b_kv = cand; m_tile = chosen_m; break;
    }
  }
  if (b_kv == 0 || m_tile == 0) return ONECAT_OK;

  auto* ws = static_cast<uint8_t*>(desc->workspace);
  size_t off = 0u;
  auto alloc_ws = [&](size_t bytes) -> uint8_t* {
    uint8_t* p = ws + off; off += bytes; return p;
  };
  float* o_acc = reinterpret_cast<float*>(alloc_ws(o_acc_bytes));
  __half* o_part = reinterpret_cast<__half*>(alloc_ws(align256(static_cast<size_t>(m_tile) * 256u * 2u)));
  float* m_acc = reinterpret_cast<float*>(alloc_ws(vec_m_bytes));
  float* l_acc = reinterpret_cast<float*>(alloc_ws(vec_m_bytes));
  float* alpha_buf = reinterpret_cast<float*>(alloc_ws(vec_m_bytes));
  __half* q_h_buf = (q_h_bytes > 0u) ? reinterpret_cast<__half*>(alloc_ws(q_h_bytes)) : nullptr;
  const size_t kv_bytes = align256(static_cast<size_t>(b_kv) * 256u * 2u);
  __half* k_block = reinterpret_cast<__half*>(alloc_ws(kv_bytes));
  __half* v_block = reinterpret_cast<__half*>(alloc_ws(kv_bytes));
  __half* s_block = reinterpret_cast<__half*>(ws + off);

  constexpr float kLog2E = 1.44269504088896340736f;
  const float qk_alpha = desc->softmax_scale * kLog2E;
  const int32_t block_size_shift = compute_pow2_shift(desc->block_size);
  const int32_t b_kv_diag = std::min<int32_t>(b_kv, (q_len >= 1024) ? 1024 : 512);

  auto run_kv_tile = [&](const __half* q_ptr, int32_t kv_head, int32_t kv_start,
                         int32_t cur_b, int32_t m_begin) -> OnecatStatus {
    const bool first_blk = (kv_start == 0);
    const int32_t cur_b_pad = (cur_b + 31) & ~31;
    flash_v100_gather_kv_block_d256_kernel<kCodec><<<
        static_cast<unsigned int>(cur_b_pad >> 5), 256, 0, cu_stream>>>(
        desc->k_cache, desc->v_cache, static_cast<const float*>(desc->k_scales),
        static_cast<const float*>(desc->v_scales), desc->block_table,
        desc->seq_lens, k_block, v_block, kv_start, cur_b, cur_b_pad, kv_head,
        desc->num_kv_heads, desc->max_blocks_per_seq, desc->block_size,
        block_size_shift);

    for (int32_t m_start = m_begin; m_start < m_rows; m_start += m_tile) {
      const int32_t cur_m = std::min<int32_t>(m_tile, m_rows - m_start);
      const __half* q_tile_ptr = q_ptr + static_cast<size_t>(m_start) * 256u;
      OnecatStatus st = attn_cublaslt_gemm_f16_f32acc(
          sess, target_dev, CUBLAS_OP_N, CUBLAS_OP_N, cur_b_pad, cur_m, 256,
          qk_alpha, k_block, cur_b_pad, q_tile_ptr, 256, s_block, cur_b_pad, cu_stream);
      if (st != ONECAT_OK) return st;

      const int32_t qi_min = m_start / gqa_ratio;
      const bool full_interior =
          (cur_b == cur_b_pad) &&
          (!desc->is_causal || (kv_start + cur_b <= dense_len + qi_min + 1));
      launch_online_softmax_d256(
          s_block, m_acc + m_start, l_acc + m_start, alpha_buf + m_start,
          desc->seq_lens, desc->query_start_loc, cur_m, m_start, gqa_ratio,
          kv_start, cur_b, cur_b_pad, desc->is_causal, first_blk, full_interior,
          cu_stream);

      st = attn_cublaslt_gemm_f16_f32acc(
          sess, target_dev, CUBLAS_OP_N, CUBLAS_OP_N, 256, cur_m, cur_b_pad,
          1.0f, v_block, 256, s_block, cur_b_pad, o_part, 256, cu_stream);
      if (st != ONECAT_OK) return st;

      float* o_acc_tile = o_acc + static_cast<size_t>(m_start) * 256u;
      const unsigned int o_grid = static_cast<unsigned int>((cur_m + 7) / 8);
      if (first_blk) {
        flash_v100_o_accum_d256_kernel<true><<<o_grid, 256, 0, cu_stream>>>(
            o_acc_tile, o_part, alpha_buf + m_start, cur_m);
      } else {
        flash_v100_o_accum_d256_kernel<false><<<o_grid, 256, 0, cu_stream>>>(
            o_acc_tile, o_part, alpha_buf + m_start, cur_m);
      }
    }
    return ONECAT_OK;
  };

  for (int32_t kv_head = 0; kv_head < desc->num_kv_heads; ++kv_head) {
    const __half* q_ptr = static_cast<const __half*>(desc->q);
    if (need_extract_q) {
      flash_v100_extract_q_head_d256_kernel<<<
          static_cast<unsigned int>((m_rows + 7) / 8), 256, 0, cu_stream>>>(
          static_cast<const __half*>(desc->q), q_h_buf, q_len, gqa_ratio,
          kv_head, desc->num_q_heads);
      q_ptr = q_h_buf;
    }
    for (int32_t kv_start = 0; kv_start < dense_len; kv_start += b_kv) {
      const int32_t cur_b = std::min<int32_t>(b_kv, dense_len - kv_start);
      OnecatStatus st = run_kv_tile(q_ptr, kv_head, kv_start, cur_b, 0);
      if (st != ONECAT_OK) return st;
    }
    if (desc->is_causal && dense_len < kv_len) {
      const int32_t diag_len = kv_len - dense_len;
      for (int32_t diag_off = 0; diag_off < diag_len; diag_off += b_kv_diag) {
        const int32_t cur_b = std::min<int32_t>(b_kv_diag, diag_len - diag_off);
        const int32_t m_begin = std::min<int32_t>(m_rows, diag_off * gqa_ratio);
        if (m_begin >= m_rows) break;
        OnecatStatus st =
            run_kv_tile(q_ptr, kv_head, dense_len + diag_off, cur_b, m_begin);
        if (st != ONECAT_OK) return st;
      }
    }
    flash_v100_o_epilogue_d256_kernel<<<
        static_cast<unsigned int>((m_rows + 7) / 8), 256, 0, cu_stream>>>(
        o_acc, l_acc, static_cast<__half*>(desc->output), m_rows, gqa_ratio,
        kv_head, desc->num_q_heads, desc->num_kv_heads);
  }

  OnecatStatus st = onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_paged_attention(prefill_d256_cublaslt)");
  if (st != ONECAT_OK) return st;
  ran_fast = true;
  return ONECAT_OK;
}

template <OnecatKvCodec kCodec>
OnecatStatus try_launch_paged_prefill_d256_impl(OnecatSession sess,
                                                const OnecatPagedAttnDesc* desc,
                                                int cur_dev,
                                                cudaStream_t cu_stream,
                                                bool& handled) {
  handled = false;
  bool ran_v37 = false;
  OnecatStatus vst = onecat::paged_attn_detail::try_launch_v37_prefill_d256(
      desc, cu_stream, ran_v37);
  if (vst != ONECAT_OK) {
    return vst;
  }
  if (ran_v37) {
    handled = true;
    return ONECAT_OK;
  }
  bool ran_fast = false;
  OnecatStatus fst = try_cublaslt_prefill_d256<kCodec>(
      sess, desc, cur_dev, cu_stream, ran_fast);
  if (fst != ONECAT_OK) {
    return fst;
  }
  if (ran_fast) {
    handled = true;
    return ONECAT_OK;
  }

  const int32_t gqa_ratio = desc->num_q_heads / desc->num_kv_heads;
  const int64_t num_q_tiles =
      (static_cast<int64_t>(desc->max_q_len) * gqa_ratio + 95) / 96;
  if (num_q_tiles > 0 && num_q_tiles <= 2147483647LL &&
      desc->num_kv_heads <= 65535 && desc->num_seqs <= 65535) {
    ensure_bm96_prefill_smem<kCodec>(cur_dev);
    constexpr size_t kPrefillSmem = sizeof(FlashPrefillD256Bm96Smem);
    const dim3 grid(static_cast<unsigned int>(num_q_tiles),
                    static_cast<unsigned int>(desc->num_kv_heads),
                    static_cast<unsigned int>(desc->num_seqs));
    flash_v100_paged_prefill_d256_bm96_bn32_kernel<kCodec>
        <<<grid, 384, kPrefillSmem, cu_stream>>>(
            static_cast<const __half*>(desc->q), desc->k_cache, desc->v_cache,
            static_cast<const float*>(desc->k_scales),
            static_cast<const float*>(desc->v_scales), desc->block_table,
            desc->seq_lens, desc->query_start_loc,
            static_cast<__half*>(desc->output), desc->max_blocks_per_seq,
            desc->num_q_heads, desc->num_kv_heads, desc->block_size,
            compute_pow2_shift(desc->block_size), desc->sliding_window,
            desc->softmax_scale, desc->is_causal);
    handled = true;
    return onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_paged_attention(prefill_d256_bm96_bn32)");
  }
  return ONECAT_OK;
}

}  // namespace

namespace onecat::paged_attn_detail {
OnecatStatus try_launch_paged_prefill_d256(OnecatSession sess, const OnecatPagedAttnDesc* desc,
                                           int cur_dev, cudaStream_t cu_stream, bool& handled) {
  switch (desc->kv_codec) {
    case ONECAT_KV_FP16: return try_launch_paged_prefill_d256_impl<ONECAT_KV_FP16>(sess, desc, cur_dev, cu_stream, handled);
    case ONECAT_KV_INT8_PER_TOKEN_HEAD: return try_launch_paged_prefill_d256_impl<ONECAT_KV_INT8_PER_TOKEN_HEAD>(sess, desc, cur_dev, cu_stream, handled);
    case ONECAT_KV_FP8_E4M3: return try_launch_paged_prefill_d256_impl<ONECAT_KV_FP8_E4M3>(sess, desc, cur_dev, cu_stream, handled);
    case ONECAT_KV_TQ4_NC: return onecat::paged_attn_detail::try_launch_v37_prefill_d256(desc, cu_stream, handled);
    default:
      onecat::detail::set_last_error("onecat_paged_attention: unsupported kv_codec");
      return ONECAT_ERR_UNSUPPORTED;
  }
}
}  // namespace onecat::paged_attn_detail
