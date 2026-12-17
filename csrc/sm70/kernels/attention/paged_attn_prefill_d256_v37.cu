// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Attention: Pure-SM70 v37 Fused FlashAttention-2
// 128x128 D=256 (4x2 Warps, 1 CTA/SM, <= 64 KiB Dynamic SMEM + 64 KiB Private
// L1 for Q[128][256], Direct Paged KV + Split-KV) Long-Prefill Pipeline.
//   1. sm70_v37_extract_q_head_kernel             : Multi-KV-head / padded Q
//   2. flash_v100_v37_fa2_d256_128x128_kernel     : Fused QK^T + Softmax + PV
//   3. sm70_v37_splitk_combine_kernel             : Split-KV (O,m,l) -> FP16
// STRICT HYGIENE: Pure C++20/CUDA SM70. Zero CUTLASS/Torch/Python/getenv.
// Zero local/stack spill (STACK == 0B, LOCAL == 0B) across all codecs.

#include <atomic>
#include <cfloat>
#include "paged_attn_common.cuh"

namespace {

// ============================================================================
// Alignment-Safe Vector Helpers & 0-Conflict SM70 SMEM Swizzles
// ============================================================================

static __device__ __forceinline__ uint4 v37_load_half8_u4(const __half* p) {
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

static __device__ __forceinline__ void v37_store_half8_u4(__half* p, uint4 v) {
  if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
    *reinterpret_cast<uint4*>(p) = v;
  } else {
    const __half* s = reinterpret_cast<const __half*>(&v);
#pragma unroll
    for (int32_t j = 0; j < 8; ++j) p[j] = s[j];
  }
}

// 16B (8-half) XOR swizzle for [128][32] half SMEM tiles (c8 in 0..3):
// 0-way bank conflicts for STS.128 and Q/K LDS.128 on Volta SM70.
static __device__ __forceinline__ int32_t v37_swizzle_p8_32(int32_t row,
                                                            int32_t c8) {
  return c8 ^ (((row >> 1) & 3) ^ ((row >> 2) & 2));
}

// Bijective 3-bit XOR mask for [128][128] half P tile (c8 in 0..15):
// 0-way bank conflicts on PV LDS.128 across all 8 rows r_a0 + {0..7};
// invariant under +8 row strides so one mask serves all 4 M-tiles.
static __device__ __forceinline__ int32_t v37_swizzle_p128_mask(int32_t row) {
  return ((row & 1) << 2) | ((row >> 1) & 3);
}

// Exact 10-instruction SM70 branchless INT8x8 -> FP16x8 / 64.0 in [-2, 127/64].
// FP16 exponent 0x4C00 = 16.0 has ULP = 2^-6 = 1/64, so (0x4C00 | (i8^0x80))
// equals 18.0 + i8/64 bit-exact; subtracting 18.0 (0x4C80) yields i8/64 with
// zero HMUL2 and zero F2F conversions. v_scale*64 <= 33,010 never overflows
// FP16 when folded into P before PV.
static __device__ __forceinline__ uint4 v37_unpack_int8x8_div64(uint2 r) {
  const uint32_t wx = r.x ^ 0x80808080u;
  const uint32_t wy = r.y ^ 0x80808080u;
  const uint32_t c = 0x4C804C80u;
  const half2 hc = *reinterpret_cast<const half2*>(&c);
  const uint32_t b0 = __byte_perm(wx, 0x4C4C4C4Cu, 0x4140u);
  const uint32_t b1 = __byte_perm(wx, 0x4C4C4C4Cu, 0x4342u);
  const uint32_t b2 = __byte_perm(wy, 0x4C4C4C4Cu, 0x4140u);
  const uint32_t b3 = __byte_perm(wy, 0x4C4C4C4Cu, 0x4342u);
  const half2 h0 = __hsub2(*reinterpret_cast<const half2*>(&b0), hc);
  const half2 h1 = __hsub2(*reinterpret_cast<const half2*>(&b1), hc);
  const half2 h2 = __hsub2(*reinterpret_cast<const half2*>(&b2), hc);
  const half2 h3 = __hsub2(*reinterpret_cast<const half2*>(&b3), hc);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2),
                    *reinterpret_cast<const uint32_t*>(&h3));
}

template <OnecatKvCodec kCodec>
static __device__ __forceinline__ uint4 v37_unpack_kv_div(uint2 raw) {
  if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
    return v37_unpack_int8x8_div64(raw);
  } else {
    return make_uint4(e4m3x2_to_half2_div256(raw.x, 0x4140u),
                      e4m3x2_to_half2_div256(raw.x, 0x4342u),
                      e4m3x2_to_half2_div256(raw.y, 0x4140u),
                      e4m3x2_to_half2_div256(raw.y, 0x4342u));
  }
}

static __device__ __forceinline__ void v37_mma_rc_2x2(
    MmaTile8x32& c00, MmaTile8x32& c01, MmaTile8x32& c10, MmaTile8x32& c11,
    uint4 a0, uint4 a1, uint4 b0, uint4 b1) {
  c00.mma_rc(a0.x, a0.y, b0.x, b0.y);
  c01.mma_rc(a0.x, a0.y, b1.x, b1.y);
  c11.mma_rc(a1.x, a1.y, b1.x, b1.y);
  c10.mma_rc(a1.x, a1.y, b0.x, b0.y);
  c00.mma_rc(a0.z, a0.w, b0.z, b0.w);
  c01.mma_rc(a0.z, a0.w, b1.z, b1.w);
  c11.mma_rc(a1.z, a1.w, b1.z, b1.w);
  c10.mma_rc(a1.z, a1.w, b0.z, b0.w);
}

static __device__ __forceinline__ void v37_mma_rr_4x1(
    MmaTile8x32& o0, MmaTile8x32& o1, MmaTile8x32& o2, MmaTile8x32& o3,
    uint32_t a0, uint32_t a1, uint2 vb0, uint2 vb1, uint2 vb2, uint2 vb3) {
  o0.mma_rr(a0, a1, vb0.x, vb0.y);
  o1.mma_rr(a0, a1, vb1.x, vb1.y);
  o2.mma_rr(a0, a1, vb2.x, vb2.y);
  o3.mma_rr(a0, a1, vb3.x, vb3.y);
}

static __device__ __forceinline__ void v37_stash_tile(float dst[8][256],
                                                      const MmaTile8x32& t,
                                                      int32_t tid) {
  dst[0][tid] = t.v0;
  dst[1][tid] = t.v1;
  dst[2][tid] = t.v2;
  dst[3][tid] = t.v3;
  dst[4][tid] = t.v4;
  dst[5][tid] = t.v5;
  dst[6][tid] = t.v6;
  dst[7][tid] = t.v7;
}

static __device__ __forceinline__ MmaTile8x32 v37_load_tile(
    const float src[8][256], int32_t tid) {
  MmaTile8x32 t;
  t.v0 = src[0][tid];
  t.v1 = src[1][tid];
  t.v2 = src[2][tid];
  t.v3 = src[3][tid];
  t.v4 = src[4][tid];
  t.v5 = src[5][tid];
  t.v6 = src[6][tid];
  t.v7 = src[7][tid];
  return t;
}

// ============================================================================
// Stage 0 (Optional): Multi-KV-Head / Unaligned / 128-Row-Padded Q Extraction
// ============================================================================

template <bool kRotateH8 = false>
__global__ __launch_bounds__(256, 4) void sm70_v37_extract_q_head_kernel(
    const __half* __restrict__ q_all, __half* __restrict__ q_out, int32_t q_len,
    int32_t gqa_ratio, int32_t kv_head, int32_t num_q_heads,
    int32_t m_rows_padded) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 8 + warp;
  if (row >= m_rows_padded) return;

  const int32_t m_rows = q_len * gqa_ratio;
  const int64_t dst_off = (static_cast<int64_t>(row) << 8) + (lane << 3);
  if (row >= m_rows) {
    *reinterpret_cast<uint4*>(q_out + dst_off) = make_uint4(0u, 0u, 0u, 0u);
    return;
  }
  const int32_t tok = row / gqa_ratio;
  const int32_t qh = kv_head * gqa_ratio + (row - tok * gqa_ratio);
  const int64_t src_off =
      (static_cast<int64_t>(tok) * num_q_heads + qh) * 256 + (lane << 3);
  uint4 raw = v37_load_half8_u4(q_all + src_off);
  if constexpr (kRotateH8) {
    const half2 h01 = *reinterpret_cast<const half2*>(&raw.x);
    const half2 h23 = *reinterpret_cast<const half2*>(&raw.y);
    const half2 h45 = *reinterpret_cast<const half2*>(&raw.z);
    const half2 h67 = *reinterpret_cast<const half2*>(&raw.w);
    float v0 = __low2float(h01), v1 = __high2float(h01);
    float v2 = __low2float(h23), v3 = __high2float(h23);
    float v4 = __low2float(h45), v5 = __high2float(h45);
    float v6 = __low2float(h67), v7 = __high2float(h67);
    onecat::tq4::h8_reg_norm(v0, v1, v2, v3, v4, v5, v6, v7);
    const half2 r01 = __floats2half2_rn(v0, v1);
    const half2 r23 = __floats2half2_rn(v2, v3);
    const half2 r45 = __floats2half2_rn(v4, v5);
    const half2 r67 = __floats2half2_rn(v6, v7);
    raw = make_uint4(*reinterpret_cast<const uint32_t*>(&r01),
                     *reinterpret_cast<const uint32_t*>(&r23),
                     *reinterpret_cast<const uint32_t*>(&r45),
                     *reinterpret_cast<const uint32_t*>(&r67));
  }
  *reinterpret_cast<uint4*>(q_out + dst_off) = raw;
}

// ============================================================================
// Stage 1: Fused SM70 FlashAttention-2 128x128 D=256 (Direct Paged KV)
// ============================================================================
// 65,072 B <= 64 KiB dynamic SMEM -> Volta runs with 64 KiB SMEM + 64 KiB L1!
// Q[128][256] (64 KiB) stays resident in each SM's private 64 KiB L1 while
// K/V stream through L2 via __ldcg (bypassing L1 so Q is never evicted).
// In FP16, staggering L1 Q prefetch to c8 == 3 (after K STS frees 2 uint4
// quads) + stashing o30.v4..v7/o31/o32/o33 achieves STACK == 0B, LOCAL == 0B
// across all 3 codecs (FP16, INT8, FP8) with kb == 6 overlapped KV resolution.

struct __align__(16) V37Fa2D256Smem {
  union {
    struct {
      __half q[2][128][32];  // 16,384 B
      __half k[2][128][32];  // 16,384 B
    } qk;
    __half p[128][128];      // 32,768 B
    float o[32][256];        // 32,768 B (4-pass FP32 epilogue)
  } u;
  union {
    __half v[2][16][256];    // 16,384 B (BK=16 double-buffered V)
    struct {
      float o31[8][256];     //  8,192 B (stashes o31 for FP16 during QK)
      float o33[8][256];     //  8,192 B (stashes o33 during QK + Softmax)
    } s;
  } v_u;
  float o32[8][256];         //  8,192 B (stashes o32 during QK + Softmax)
  float m_cur[128];          //    512 B
  float l_cur[128];          //    512 B
  float alpha[128];          //    512 B
  union {
    float m_tile[128][2];    //  1,024 B (Phase 2 max reduction)
    float l_tile[128][2];    //  1,024 B (Phase 2 exp-sum reduction)
  } ml;
  int32_t kv_sh[128];        //    512 B (branchless paged KV slot-head indices)
  union {
    struct {
      float k_sc[128];       //    512 B (INT8/FP8 K scale * kDiv * scale_log2)
      float v_sc[128];       //    512 B (INT8/FP8 V scale * kDiv, folded in P)
    } sc;
    float o30_tail[4][256];  //  4,096 B (FP16 o30.v4..v7 stash during QK)
  } extra;
  int32_t row_kv_hi[128];    //    512 B (per-row causal/seq KV upper bound)
  int32_t meta[12];          //     48 B (CTA-wide scalar metadata)
};
static_assert(sizeof(V37Fa2D256Smem) <= 65536u,
              "V37Fa2D256Smem must fit in 64 KiB SMEM to keep 64 KiB L1");

template <OnecatKvCodec kCodec>
__global__ __launch_bounds__(256, 1) void flash_v100_v37_fa2_d256_128x128_kernel(
    const __half* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc,
    float* __restrict__ o_partial, float* __restrict__ m_partial,
    float* __restrict__ l_partial, int32_t m_rows, int32_t gqa_ratio,
    int32_t kv_head, int32_t num_kv_heads, int32_t max_blocks_per_seq,
    int32_t block_size_shift, int32_t split_k, float scale_log2,
    bool is_causal) {
  extern __shared__ __align__(16) char raw_smem[];
  auto& sm = *reinterpret_cast<V37Fa2D256Smem*>(raw_smem);

  // LPT scheduling: launch highest m_tile first so longest causal CTAs start
  // in wave 1 and shorter early-token CTAs fill tail waves cleanly.
  const int32_t m_tile =
      static_cast<int32_t>(gridDim.x) - 1 - static_cast<int32_t>(blockIdx.x);
  const int32_t m_base_init = m_tile << 7;
  if (m_base_init >= m_rows) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wid = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t mw = wid >> 1;
  const int32_t nw = wid & 1;

  const int32_t akv_init = __ldg(seq_lens + 0);
  const int32_t q_len_dev =
      __ldg(query_start_loc + 1) - __ldg(query_start_loc + 0);
  const int32_t prefix_len = max(0, akv_init - q_len_dev);

  if (tid < 128) {
    sm.m_cur[tid] = -1e20f;
    sm.l_cur[tid] = 0.0f;
    const int32_t g_row = m_base_init + tid;
    int32_t hi = 0;
    if (g_row < m_rows) {
      hi = is_causal ? min(akv_init, prefix_len + (g_row / gqa_ratio) + 1)
                     : akv_init;
    }
    sm.row_kv_hi[tid] = hi;
  }
  if (tid == 0) {
    const int32_t pblk0 =
        (max_blocks_per_seq > 0) ? max(0, __ldg(block_table + 0)) : 0;
    sm.meta[0] = akv_init;
    sm.meta[2] = (pblk0 << block_size_shift) * num_kv_heads + kv_head;
    sm.meta[3] = m_base_init;
    sm.meta[4] = block_size_shift;
    sm.meta[5] = (1 << block_size_shift) - 1;
    sm.meta[6] = num_kv_heads;
    sm.meta[7] = kv_head;
    sm.meta[8] = max_blocks_per_seq;
  }
  __syncthreads();

  const int32_t last_valid_r = min(127, m_rows - 1 - m_base_init);
  if (tid == 0) {
    sm.meta[1] = sm.row_kv_hi[0];
  }
  const int32_t active_kv_tiles = (sm.row_kv_hi[last_valid_r] + 127) >> 7;
  // Uniform split boundaries across all m_tiles so all 80 SMs in a wave read
  // the exact same KV tile simultaneously (maximizing L2 KV hit rate).
  const int32_t total_kv_tiles = (akv_init + 127) >> 7;
  const int32_t tiles_per_split = (total_kv_tiles + split_k - 1) / split_k;
  const int32_t t_beg = static_cast<int32_t>(blockIdx.y) * tiles_per_split;
  const int32_t t_end = min(active_kv_tiles, t_beg + tiles_per_split);

  // Early exit for splits with zero active causal KV tiles.
  if (t_beg >= t_end || akv_init <= 0) {
    const int64_t split_row_base =
        static_cast<int64_t>(blockIdx.y) * m_rows + m_base_init;
    if (tid < 128 && m_base_init + tid < m_rows) {
      m_partial[split_row_base + tid] = -FLT_MAX;
      l_partial[split_row_base + tid] = 0.0f;
    }
    return;
  }

  auto resolve_kv_tile = [&](int32_t kv_t_idx) {
    if (tid < 128) {
      const int32_t kv_pos = (kv_t_idx << 7) + tid;
      const int32_t akv = sm.meta[0];
      const int32_t bsh = sm.meta[4];
      const int32_t bmk = sm.meta[5];
      const int32_t nhkv = sm.meta[6];
      const int32_t kvh = sm.meta[7];
      const int32_t maxb = sm.meta[8];
      int32_t sh = sm.meta[2];
      bool valid = false;
      if (kv_pos < akv) {
        const int32_t lblk = kv_pos >> bsh;
        const int32_t boff = kv_pos & bmk;
        const int32_t pblk = (lblk < maxb) ? __ldcg(block_table + lblk) : -1;
        if (pblk >= 0) {
          sh = ((pblk << bsh) + boff) * nhkv + kvh;
          valid = true;
        }
      }
      sm.kv_sh[tid] = sh;
      if constexpr (kCodec != ONECAT_KV_FP16) {
        constexpr float kScMul =
            (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD)
                ? 64.0f
                : ((kCodec == ONECAT_KV_TQ4_NC) ? 1.0f : 256.0f);
        sm.extra.sc.k_sc[tid] =
            valid ? (__ldcg(k_scales + sh) * kScMul * scale_log2) : 0.0f;
        sm.extra.sc.v_sc[tid] = valid ? (__ldcg(v_scales + sh) * kScMul) : 0.0f;
      }
    }
  };

  // Pre-resolve first KV tile before entering the loop (zero extra barrier).
  resolve_kv_tile(t_beg);

  constexpr bool kFp16 = (kCodec == ONECAT_KV_FP16);
  MmaTile8x32 o00, o01, o02, o03;
  MmaTile8x32 o10, o11, o12, o13;
  MmaTile8x32 o20, o21, o22, o23;
  float o30_0 = 0.0f, o30_1 = 0.0f, o30_2 = 0.0f, o30_3 = 0.0f;
  [[maybe_unused]] float o30_4 = 0.0f, o30_5 = 0.0f, o30_6 = 0.0f, o30_7 = 0.0f;
  [[maybe_unused]] MmaTile8x32 o31_live;
  o00.zero(); o01.zero(); o02.zero(); o03.zero();
  o10.zero(); o11.zero(); o12.zero(); o13.zero();
  o20.zero(); o21.zero(); o22.zero(); o23.zero();
  o31_live.zero();
  {
    MmaTile8x32 z;
    z.zero();
    if constexpr (kFp16) {
      v37_stash_tile(sm.v_u.s.o31, z, tid);
      sm.extra.o30_tail[0][tid] = 0.0f;
      sm.extra.o30_tail[1][tid] = 0.0f;
      sm.extra.o30_tail[2][tid] = 0.0f;
      sm.extra.o30_tail[3][tid] = 0.0f;
    }
    v37_stash_tile(sm.o32, z, tid);
    v37_stash_tile(sm.v_u.s.o33, z, tid);
  }

  // Precompute QK thread geometry (padded Q guarantees m_base_init + 128 is
  // always in-bounds so Q upper/lower halves use constant +16384 offset).
  const int32_t r_ld0 = tid >> 2;
  const int32_t c8_ld = tid & 3;
  const int32_t s_wr_off = (r_ld0 << 5) | (v37_swizzle_p8_32(r_ld0, c8_ld) << 3);
  const int32_t in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int32_t quad = (lane >> 2) & 3;
  const int32_t r_a0 = (mw << 5) + in_quad;
  const int32_t r_b0 = (nw << 6) + (quad << 3) + in_quad;
  const int32_t m_a0 = v37_swizzle_p8_32(r_a0, 0);
  const int32_t m_b = v37_swizzle_p8_32(r_b0, 0);
  const __half* gq_base =
      q + (static_cast<int64_t>(m_base_init + r_ld0) << 8) + (c8_ld << 3);

  constexpr bool kTq4 = (kCodec == ONECAT_KV_TQ4_NC);
  constexpr int kRowShift = kTq4 ? 7 : 8;
  constexpr int kColShift = kTq4 ? 2 : 3;
  constexpr int kStepInc = kTq4 ? 16 : 32;

  using KVStorageT =
      typename std::conditional<kFp16, __half, uint8_t>::type;
  using KVLoadT = typename std::conditional<
      kFp16, uint4,
      typename std::conditional<kTq4, uint32_t, uint2>::type>::type;

  auto ld_kv_raw = [](const KVStorageT* p) -> KVLoadT {
    if constexpr (kFp16) {
      return __ldcg(reinterpret_cast<const uint4*>(p));
    } else if constexpr (kTq4) {
      return __ldcg(reinterpret_cast<const uint32_t*>(p));
    } else {
      return __ldcg(reinterpret_cast<const uint2*>(p));
    }
  };
  const uint32_t tq4_lut =
      kTq4 ? static_cast<uint32_t>(onecat::tq4::kCentroidsH16[lane & 15]) : 0u;
  auto to_kv_u4 = [tq4_lut](KVLoadT raw) -> uint4 {
    if constexpr (kFp16) {
      return raw;
    } else if constexpr (kTq4) {
      auto pair_u32 = [tq4_lut](uint32_t lo_nib, uint32_t hi_nib) -> uint32_t {
        uint32_t lo = __shfl_sync(0xffffffffu, tq4_lut, lo_nib & 15u);
        uint32_t hi = __shfl_sync(0xffffffffu, tq4_lut, hi_nib & 15u);
        return lo | (hi << 16);
      };
      return make_uint4(pair_u32(raw >> 0, raw >> 4),
                        pair_u32(raw >> 8, raw >> 12),
                        pair_u32(raw >> 16, raw >> 20),
                        pair_u32(raw >> 24, raw >> 28));
    } else {
      return v37_unpack_kv_div<kCodec>(raw);
    }
  };

  __syncthreads();

#pragma unroll 1
  for (int32_t kv_t = t_beg; kv_t < t_end; ++kv_t) {
    // ---- PHASE 1: QK^T (128x128x256, Branchless Direct Paged K via __ldcg) ----
    const __half* gq = gq_base;
    const KVStorageT* gk0 =
        static_cast<const KVStorageT*>(k_cache) +
        (static_cast<int64_t>(sm.kv_sh[r_ld0]) << kRowShift) +
        (c8_ld << kColShift);
    const KVStorageT* gk1 =
        static_cast<const KVStorageT*>(k_cache) +
        (static_cast<int64_t>(sm.kv_sh[r_ld0 + 64]) << kRowShift) +
        (c8_ld << kColShift);

    *reinterpret_cast<uint4*>(&sm.u.qk.q[0][0][0] + s_wr_off) =
        __ldg(reinterpret_cast<const uint4*>(gq));
    *reinterpret_cast<uint4*>(&sm.u.qk.q[0][0][0] + s_wr_off + 2048) =
        __ldg(reinterpret_cast<const uint4*>(gq + 16384));
    *reinterpret_cast<uint4*>(&sm.u.qk.k[0][0][0] + s_wr_off) =
        to_kv_u4(ld_kv_raw(gk0));
    *reinterpret_cast<uint4*>(&sm.u.qk.k[0][0][0] + s_wr_off + 2048) =
        to_kv_u4(ld_kv_raw(gk1));
    __syncthreads();

    MmaTile8x32 s00, s01, s10, s11, s20, s21, s30, s31;
    s00.zero(); s01.zero(); s10.zero(); s11.zero();
    s20.zero(); s21.zero(); s30.zero(); s31.zero();

    uint4 a0 = *reinterpret_cast<const uint4*>(&sm.u.qk.q[0][r_a0 + 0][m_a0 << 3]);
    uint4 a1 = *reinterpret_cast<const uint4*>(&sm.u.qk.q[0][r_a0 + 8][(m_a0 ^ 2) << 3]);
    uint4 b0 = *reinterpret_cast<const uint4*>(&sm.u.qk.k[0][r_b0 + 0][m_b << 3]);
    uint4 b1 = *reinterpret_cast<const uint4*>(&sm.u.qk.k[0][r_b0 + 32][m_b << 3]);

#pragma unroll 1
    for (int32_t k_step = 0; k_step < 8; ++k_step) {
      const int32_t cur = k_step & 1;
      const int32_t nxt = cur ^ 1;
      uint4 pq0, pq1;
      KVLoadT pk0, pk1;
      if (k_step < 7) {
        gk0 += kStepInc;
        gk1 += kStepInc;
        pk0 = ld_kv_raw(gk0);
        pk1 = ld_kv_raw(gk1);
        if constexpr (!kFp16) {
          gq += 32;
          pq0 = __ldg(reinterpret_cast<const uint4*>(gq));
          pq1 = __ldg(reinterpret_cast<const uint4*>(gq + 16384));
        }
      }
#pragma unroll
      for (int32_t c8 = 0; c8 < 4; ++c8) {
        if constexpr (kFp16) {
          // Stagger L1-resident Q prefetch to c8 == 3 after K STS frees its
          // two uint4 quads: keeps peak register pressure <= 255 (STACK == 0).
          if (c8 == 3 && k_step < 7) {
            *reinterpret_cast<uint4*>(&sm.u.qk.k[nxt][0][0] + s_wr_off) = pk0;
            *reinterpret_cast<uint4*>(&sm.u.qk.k[nxt][0][0] + s_wr_off + 2048) =
                pk1;
            gq += 32;
            pq0 = __ldg(reinterpret_cast<const uint4*>(gq));
            pq1 = __ldg(reinterpret_cast<const uint4*>(gq + 16384));
          }
        }
        const int32_t qa0 = (c8 ^ m_a0) << 3;
        const int32_t qa1 = (c8 ^ m_a0 ^ 2) << 3;
        const uint4 a2 =
            *reinterpret_cast<const uint4*>(&sm.u.qk.q[cur][r_a0 + 16][qa0]);
        const uint4 a3 =
            *reinterpret_cast<const uint4*>(&sm.u.qk.q[cur][r_a0 + 24][qa1]);
        v37_mma_rc_2x2(s00, s01, s10, s11, a0, a1, b0, b1);
        if (c8 < 3) {
          const int32_t nqa0 = ((c8 + 1) ^ m_a0) << 3;
          const int32_t nqa1 = ((c8 + 1) ^ m_a0 ^ 2) << 3;
          a0 = *reinterpret_cast<const uint4*>(&sm.u.qk.q[cur][r_a0 + 0][nqa0]);
          a1 = *reinterpret_cast<const uint4*>(&sm.u.qk.q[cur][r_a0 + 8][nqa1]);
        }
        v37_mma_rc_2x2(s20, s21, s30, s31, a2, a3, b0, b1);
        if (c8 < 3) {
          const int32_t nkb = ((c8 + 1) ^ m_b) << 3;
          b0 = *reinterpret_cast<const uint4*>(&sm.u.qk.k[cur][r_b0 + 0][nkb]);
          b1 = *reinterpret_cast<const uint4*>(&sm.u.qk.k[cur][r_b0 + 32][nkb]);
        }
      }
      if (k_step < 7) {
        *reinterpret_cast<uint4*>(&sm.u.qk.q[nxt][0][0] + s_wr_off) = pq0;
        *reinterpret_cast<uint4*>(&sm.u.qk.q[nxt][0][0] + s_wr_off + 2048) = pq1;
        if constexpr (!kFp16) {
          *reinterpret_cast<uint4*>(&sm.u.qk.k[nxt][0][0] + s_wr_off) =
              to_kv_u4(pk0);
          *reinterpret_cast<uint4*>(&sm.u.qk.k[nxt][0][0] + s_wr_off + 2048) =
              to_kv_u4(pk1);
        }
        __syncthreads();
        a0 = *reinterpret_cast<const uint4*>(&sm.u.qk.q[nxt][r_a0 + 0][m_a0 << 3]);
        a1 = *reinterpret_cast<const uint4*>(&sm.u.qk.q[nxt][r_a0 + 8][(m_a0 ^ 2) << 3]);
        b0 = *reinterpret_cast<const uint4*>(&sm.u.qk.k[nxt][r_b0 + 0][m_b << 3]);
        b1 = *reinterpret_cast<const uint4*>(&sm.u.qk.k[nxt][r_b0 + 32][m_b << 3]);
      }
    }

    // ---- PHASE 2: Online Softmax + Causal Mask + V[0] Preload ----
    const int32_t r_e0 = (mw << 5) + ((lane & 16) >> 2) + (lane & 1);
    const int32_t c_n0 = (nw << 6) + (quad << 3) + (lane & 2);
    const bool is_rep = ((lane & 14) == 0);
    const int32_t sv_wr_off = (wid << 8) | ((lane ^ ((wid & 2) << 1)) << 3);
    const bool swap_v = (wid & 1) != 0;
    const KVStorageT* v_base =
        static_cast<const KVStorageT*>(v_cache) + (lane << kColShift);

    auto to_v_u4 = [&](KVLoadT raw) -> uint4 {
      uint4 u = to_kv_u4(raw);
      if (swap_v) u = make_uint4(u.z, u.w, u.x, u.y);
      return u;
    };

    // Issue V[0] global load now so it overlaps with k_sc/mask/do_max.
    KVLoadT pv0_r =
        ld_kv_raw(v_base + (static_cast<int64_t>(sm.kv_sh[wid]) << kRowShift));
    KVLoadT pv1_r = ld_kv_raw(
        v_base + (static_cast<int64_t>(sm.kv_sh[wid + 8]) << kRowShift));

    // For INT8/FP8, apply per-KV-column (k_scale * kScMul * scale_log2) in FP32.
    if constexpr (!kFp16) {
      const float sc0 = sm.extra.sc.k_sc[c_n0 + 0];
      const float sc1 = sm.extra.sc.k_sc[c_n0 + 1];
      const float sc4 = sm.extra.sc.k_sc[c_n0 + 4];
      const float sc5 = sm.extra.sc.k_sc[c_n0 + 5];
      const float sc2 = sm.extra.sc.k_sc[c_n0 + 32];
      const float sc3 = sm.extra.sc.k_sc[c_n0 + 33];
      const float sc6 = sm.extra.sc.k_sc[c_n0 + 36];
      const float sc7 = sm.extra.sc.k_sc[c_n0 + 37];
      auto scale_pair = [&](MmaTile8x32& t0, MmaTile8x32& t1) {
        t0.v0 *= sc0; t0.v2 *= sc0; t0.v1 *= sc1; t0.v3 *= sc1;
        t0.v4 *= sc4; t0.v6 *= sc4; t0.v5 *= sc5; t0.v7 *= sc5;
        t1.v0 *= sc2; t1.v2 *= sc2; t1.v1 *= sc3; t1.v3 *= sc3;
        t1.v4 *= sc6; t1.v6 *= sc6; t1.v5 *= sc7; t1.v7 *= sc7;
      };
      scale_pair(s00, s01);
      scale_pair(s10, s11);
      scale_pair(s20, s21);
      scale_pair(s30, s31);
    }

    // Apply causal & actual_kv_len mask ONLY on boundary/diagonal tiles.
    const int32_t kv_base = kv_t << 7;
    if (kv_base + 128 > sm.meta[1]) {
      const int32_t k0 = kv_base + c_n0;
      const int32_t k1 = k0 + 32;
      auto mask_pair = [&](MmaTile8x32& t0, MmaTile8x32& t1, int32_t re,
                           int32_t ro) {
        const int32_t hie = sm.row_kv_hi[re];
        const int32_t hio = sm.row_kv_hi[ro];
        if (k0 + 0 >= hie) t0.v0 = -1e30f;
        if (k0 + 1 >= hie) t0.v1 = -1e30f;
        if (k0 + 4 >= hie) t0.v4 = -1e30f;
        if (k0 + 5 >= hie) t0.v5 = -1e30f;
        if (k1 + 0 >= hie) t1.v0 = -1e30f;
        if (k1 + 1 >= hie) t1.v1 = -1e30f;
        if (k1 + 4 >= hie) t1.v4 = -1e30f;
        if (k1 + 5 >= hie) t1.v5 = -1e30f;
        if (k0 + 0 >= hio) t0.v2 = -1e30f;
        if (k0 + 1 >= hio) t0.v3 = -1e30f;
        if (k0 + 4 >= hio) t0.v6 = -1e30f;
        if (k0 + 5 >= hio) t0.v7 = -1e30f;
        if (k1 + 0 >= hio) t1.v2 = -1e30f;
        if (k1 + 1 >= hio) t1.v3 = -1e30f;
        if (k1 + 4 >= hio) t1.v6 = -1e30f;
        if (k1 + 5 >= hio) t1.v7 = -1e30f;
      };
      mask_pair(s00, s01, r_e0 + 0, r_e0 + 2);
      mask_pair(s10, s11, r_e0 + 8, r_e0 + 10);
      mask_pair(s20, s21, r_e0 + 16, r_e0 + 18);
      mask_pair(s30, s31, r_e0 + 24, r_e0 + 26);
    }

    auto do_max = [&](const MmaTile8x32& t0, const MmaTile8x32& t1, int32_t re,
                      int32_t ro) {
      float me = fmaxf(fmaxf(fmaxf(t0.v0, t0.v1), fmaxf(t0.v4, t0.v5)),
                       fmaxf(fmaxf(t1.v0, t1.v1), fmaxf(t1.v4, t1.v5)));
      float mo = fmaxf(fmaxf(fmaxf(t0.v2, t0.v3), fmaxf(t0.v6, t0.v7)),
                       fmaxf(fmaxf(t1.v2, t1.v3), fmaxf(t1.v6, t1.v7)));
      me = fmaxf(me, __shfl_xor_sync(0xFFFFFFFFu, me, 2));
      mo = fmaxf(mo, __shfl_xor_sync(0xFFFFFFFFu, mo, 2));
      me = fmaxf(me, __shfl_xor_sync(0xFFFFFFFFu, me, 4));
      mo = fmaxf(mo, __shfl_xor_sync(0xFFFFFFFFu, mo, 4));
      me = fmaxf(me, __shfl_xor_sync(0xFFFFFFFFu, me, 8));
      mo = fmaxf(mo, __shfl_xor_sync(0xFFFFFFFFu, mo, 8));
      if (is_rep) {
        if constexpr (kFp16) {
          sm.ml.m_tile[re][nw] = me * scale_log2;
          sm.ml.m_tile[ro][nw] = mo * scale_log2;
        } else {
          sm.ml.m_tile[re][nw] = me;
          sm.ml.m_tile[ro][nw] = mo;
        }
      }
    };
    do_max(s00, s01, r_e0 + 0, r_e0 + 2);
    do_max(s10, s11, r_e0 + 8, r_e0 + 10);
    do_max(s20, s21, r_e0 + 16, r_e0 + 18);
    do_max(s30, s31, r_e0 + 24, r_e0 + 26);

    MmaTile8x32 o31_cur;
    if constexpr (kFp16) {
      o31_cur = v37_load_tile(sm.v_u.s.o31, tid);
      __syncthreads();
      *reinterpret_cast<uint4*>(&sm.v_u.v[0][0][0] + sv_wr_off) = to_v_u4(pv0_r);
      *reinterpret_cast<uint4*>(&sm.v_u.v[0][0][0] + sv_wr_off + 2048) =
          to_v_u4(pv1_r);
    } else {
      o31_cur = o31_live;
      __syncthreads();
    }

    if (tid < 128) {
      const float2 mv = *reinterpret_cast<const float2*>(&sm.ml.m_tile[tid][0]);
      const float mt = fmaxf(mv.x, mv.y);
      const float mo = sm.m_cur[tid];
      const bool has_prev = sm.l_cur[tid] > 0.0f;
      if (mt > -1e25f) {
        const float mn = has_prev ? fmaxf(mo, mt) : mt;
        sm.m_cur[tid] = mn;
        sm.alpha[tid] = (has_prev && mn > mo) ? fast_exp2(mo - mn) : 1.0f;
      } else {
        sm.alpha[tid] = 1.0f;
      }
    }
    __syncthreads();

    // Hoist per-KV-column V scales once (eliminates 24 redundant LDS.32/tile).
    [[maybe_unused]] float vs0 = 0.0f, vs1 = 0.0f, vs4 = 0.0f, vs5 = 0.0f;
    [[maybe_unused]] float vs2 = 0.0f, vs3 = 0.0f, vs6 = 0.0f, vs7 = 0.0f;
    if constexpr (!kFp16) {
      vs0 = sm.extra.sc.v_sc[c_n0 + 0];
      vs1 = sm.extra.sc.v_sc[c_n0 + 1];
      vs4 = sm.extra.sc.v_sc[c_n0 + 4];
      vs5 = sm.extra.sc.v_sc[c_n0 + 5];
      vs2 = sm.extra.sc.v_sc[c_n0 + 32];
      vs3 = sm.extra.sc.v_sc[c_n0 + 33];
      vs6 = sm.extra.sc.v_sc[c_n0 + 36];
      vs7 = sm.extra.sc.v_sc[c_n0 + 37];
    }
    auto exp_logit = [&](float s, float nm) -> float {
      if constexpr (kFp16) {
        return fast_exp2(fmaf(s, scale_log2, nm));
      } else {
        return fast_exp2(s + nm);
      }
    };
    auto do_exp_scale = [&](const MmaTile8x32& t0, const MmaTile8x32& t1,
                            MmaTile8x32& oa, MmaTile8x32& ob, MmaTile8x32& oc,
                            MmaTile8x32& od, int32_t re, int32_t ro) {
      const float ae = sm.alpha[re], ao = sm.alpha[ro];
      if (ae != 1.0f || ao != 1.0f) {
        oa.scale_rows(ae, ao);
        ob.scale_rows(ae, ao);
        oc.scale_rows(ae, ao);
        od.scale_rows(ae, ao);
      }
      const float nme = -sm.m_cur[re], nmo = -sm.m_cur[ro];
      const float e0 = exp_logit(t0.v0, nme), e1 = exp_logit(t0.v1, nme);
      const float e4 = exp_logit(t0.v4, nme), e5 = exp_logit(t0.v5, nme);
      const float f0 = exp_logit(t1.v0, nme), f1 = exp_logit(t1.v1, nme);
      const float f4 = exp_logit(t1.v4, nme), f5 = exp_logit(t1.v5, nme);
      const float g0 = exp_logit(t0.v2, nmo), g1 = exp_logit(t0.v3, nmo);
      const float g4 = exp_logit(t0.v6, nmo), g5 = exp_logit(t0.v7, nmo);
      const float h0 = exp_logit(t1.v2, nmo), h1 = exp_logit(t1.v3, nmo);
      const float h4 = exp_logit(t1.v6, nmo), h5 = exp_logit(t1.v7, nmo);

      float se = ((e0 + e1) + (e4 + e5)) + ((f0 + f1) + (f4 + f5));
      float so = ((g0 + g1) + (g4 + g5)) + ((h0 + h1) + (h4 + h5));
      se += __shfl_xor_sync(0xFFFFFFFFu, se, 2);
      so += __shfl_xor_sync(0xFFFFFFFFu, so, 2);
      se += __shfl_xor_sync(0xFFFFFFFFu, se, 4);
      so += __shfl_xor_sync(0xFFFFFFFFu, so, 4);
      se += __shfl_xor_sync(0xFFFFFFFFu, se, 8);
      so += __shfl_xor_sync(0xFFFFFFFFu, so, 8);
      if (is_rep) {
        sm.ml.l_tile[re][nw] = se;
        sm.ml.l_tile[ro][nw] = so;
      }

      const int32_t swe = v37_swizzle_p128_mask(re) << 3;
      const int32_t swo = v37_swizzle_p128_mask(ro) << 3;
      const int32_t c_n1 = c_n0 + 32;
      if constexpr (kFp16) {
        *reinterpret_cast<half2*>(&sm.u.p[re][(c_n0 ^ swe) + 0]) =
            __floats2half2_rn(e0, e1);
        *reinterpret_cast<half2*>(&sm.u.p[re][(c_n0 ^ swe) + 4]) =
            __floats2half2_rn(e4, e5);
        *reinterpret_cast<half2*>(&sm.u.p[re][(c_n1 ^ swe) + 0]) =
            __floats2half2_rn(f0, f1);
        *reinterpret_cast<half2*>(&sm.u.p[re][(c_n1 ^ swe) + 4]) =
            __floats2half2_rn(f4, f5);
        *reinterpret_cast<half2*>(&sm.u.p[ro][(c_n0 ^ swo) + 0]) =
            __floats2half2_rn(g0, g1);
        *reinterpret_cast<half2*>(&sm.u.p[ro][(c_n0 ^ swo) + 4]) =
            __floats2half2_rn(g4, g5);
        *reinterpret_cast<half2*>(&sm.u.p[ro][(c_n1 ^ swo) + 0]) =
            __floats2half2_rn(h0, h1);
        *reinterpret_cast<half2*>(&sm.u.p[ro][(c_n1 ^ swo) + 4]) =
            __floats2half2_rn(h4, h5);
      } else {
        // Fold per-KV-token V scale (v_scale * kDiv) directly into P so PV
        // unpacks INT8/FP8 V with zero F2F conversions and zero scale multiplies.
        *reinterpret_cast<half2*>(&sm.u.p[re][(c_n0 ^ swe) + 0]) =
            __floats2half2_rn(e0 * vs0, e1 * vs1);
        *reinterpret_cast<half2*>(&sm.u.p[re][(c_n0 ^ swe) + 4]) =
            __floats2half2_rn(e4 * vs4, e5 * vs5);
        *reinterpret_cast<half2*>(&sm.u.p[re][(c_n1 ^ swe) + 0]) =
            __floats2half2_rn(f0 * vs2, f1 * vs3);
        *reinterpret_cast<half2*>(&sm.u.p[re][(c_n1 ^ swe) + 4]) =
            __floats2half2_rn(f4 * vs6, f5 * vs7);
        *reinterpret_cast<half2*>(&sm.u.p[ro][(c_n0 ^ swo) + 0]) =
            __floats2half2_rn(g0 * vs0, g1 * vs1);
        *reinterpret_cast<half2*>(&sm.u.p[ro][(c_n0 ^ swo) + 4]) =
            __floats2half2_rn(g4 * vs4, g5 * vs5);
        *reinterpret_cast<half2*>(&sm.u.p[ro][(c_n1 ^ swo) + 0]) =
            __floats2half2_rn(h0 * vs2, h1 * vs3);
        *reinterpret_cast<half2*>(&sm.u.p[ro][(c_n1 ^ swo) + 4]) =
            __floats2half2_rn(h4 * vs6, h5 * vs7);
      }
    };
    do_exp_scale(s00, s01, o00, o01, o02, o03, r_e0 + 0, r_e0 + 2);
    do_exp_scale(s10, s11, o10, o11, o12, o13, r_e0 + 8, r_e0 + 10);
    do_exp_scale(s20, s21, o20, o21, o22, o23, r_e0 + 16, r_e0 + 18);
    MmaTile8x32 o30_cur;
    o30_cur.v0 = o30_0;
    o30_cur.v1 = o30_1;
    o30_cur.v2 = o30_2;
    o30_cur.v3 = o30_3;
    if constexpr (kFp16) {
      o30_cur.v4 = sm.extra.o30_tail[0][tid];
      o30_cur.v5 = sm.extra.o30_tail[1][tid];
      o30_cur.v6 = sm.extra.o30_tail[2][tid];
      o30_cur.v7 = sm.extra.o30_tail[3][tid];
    } else {
      o30_cur.v4 = o30_4;
      o30_cur.v5 = o30_5;
      o30_cur.v6 = o30_6;
      o30_cur.v7 = o30_7;
    }
    MmaTile8x32 o32 = v37_load_tile(sm.o32, tid);
    MmaTile8x32 o33 = v37_load_tile(sm.v_u.s.o33, tid);
    do_exp_scale(s30, s31, o30_cur, o31_cur, o32, o33, r_e0 + 24, r_e0 + 26);
    if constexpr (!kFp16) {
      // Delay V[0] unpack+STS after do_exp_scale to overlap full softmax latency.
      *reinterpret_cast<uint4*>(&sm.v_u.v[0][0][0] + sv_wr_off) = to_v_u4(pv0_r);
      *reinterpret_cast<uint4*>(&sm.v_u.v[0][0][0] + sv_wr_off + 2048) =
          to_v_u4(pv1_r);
    }
    __syncthreads();

    if (tid < 128) {
      const float2 lv = *reinterpret_cast<const float2*>(&sm.ml.l_tile[tid][0]);
      sm.l_cur[tid] = fmaf(sm.l_cur[tid], sm.alpha[tid], lv.x + lv.y);
    }

    // ---- PHASE 3: PV (128x256x128, BK=16, prefP + early STS V + sh pref) ----
    const int32_t m_p = v37_swizzle_p128_mask(r_a0);
    const int32_t v_k_sub = lane & 3;
    const int32_t m_v = (lane & 1) | ((lane & 2) << 2);
    const int32_t p4_0 = ((nw << 5) + (quad << 1) + ((lane & 16) >> 4)) ^ m_v;
    const int32_t p4_1 = p4_0 ^ 8;
    const int32_t p4_2 = p4_0 ^ 16;
    const int32_t p4_3 = p4_0 ^ 24;

    uint4 pa0 = *reinterpret_cast<const uint4*>(&sm.u.p[r_a0 + 0][m_p << 3]);
    uint4 pa1 = *reinterpret_cast<const uint4*>(&sm.u.p[r_a0 + 8][m_p << 3]);
    uint4 pa2 = *reinterpret_cast<const uint4*>(&sm.u.p[r_a0 + 16][m_p << 3]);
    uint4 pa3 = *reinterpret_cast<const uint4*>(&sm.u.p[r_a0 + 24][m_p << 3]);
    uint2 vb0 = *reinterpret_cast<const uint2*>(&sm.v_u.v[0][v_k_sub][p4_0 << 2]);
    uint2 vb1 = *reinterpret_cast<const uint2*>(&sm.v_u.v[0][v_k_sub][p4_1 << 2]);
    uint2 vb2 = *reinterpret_cast<const uint2*>(&sm.v_u.v[0][v_k_sub][p4_2 << 2]);
    uint2 vb3 = *reinterpret_cast<const uint2*>(&sm.v_u.v[0][v_k_sub][p4_3 << 2]);

    // Pre-read kv_sh one kb ahead so V __ldcg fires immediately at loop top.
    int32_t nsh0 = sm.kv_sh[16 + wid];
    int32_t nsh1 = sm.kv_sh[24 + wid];

#pragma unroll 1
    for (int32_t kb = 0; kb < 8; ++kb) {
      const int32_t cur = kb & 1;
      const int32_t nxt = cur ^ 1;
      if (kb < 7) {
        pv0_r = ld_kv_raw(v_base + (static_cast<int64_t>(nsh0) << kRowShift));
        pv1_r = ld_kv_raw(v_base + (static_cast<int64_t>(nsh1) << kRowShift));
        if (kb < 6) {
          nsh0 = sm.kv_sh[((kb + 2) << 4) + wid];
          nsh1 = sm.kv_sh[((kb + 2) << 4) + wid + 8];
        } else {
          // kb == 6: all warps passed kb == 5's barrier after reading the last
          // sm.kv_sh entries, so pre-resolving kv_t + 1 here is 100% race-free
          // and hides block_table/scale loads behind kb == 6 & kb == 7 HMMAs.
          if (kv_t + 1 < t_end) resolve_kv_tile(kv_t + 1);
        }
      }
#pragma unroll
      for (int32_t sc = 0; sc < 2; ++sc) {
        const int32_t vk_hi = (sc << 3) + 4 + v_k_sub;
        const uint2 vh0 =
            *reinterpret_cast<const uint2*>(&sm.v_u.v[cur][vk_hi][p4_0 << 2]);
        const uint2 vh1 =
            *reinterpret_cast<const uint2*>(&sm.v_u.v[cur][vk_hi][p4_1 << 2]);
        const uint2 vh2 =
            *reinterpret_cast<const uint2*>(&sm.v_u.v[cur][vk_hi][p4_2 << 2]);
        const uint2 vh3 =
            *reinterpret_cast<const uint2*>(&sm.v_u.v[cur][vk_hi][p4_3 << 2]);
        v37_mma_rr_4x1(o00, o01, o02, o03, pa0.x, pa0.y, vb0, vb1, vb2, vb3);
        v37_mma_rr_4x1(o10, o11, o12, o13, pa1.x, pa1.y, vb0, vb1, vb2, vb3);
        v37_mma_rr_4x1(o20, o21, o22, o23, pa2.x, pa2.y, vb0, vb1, vb2, vb3);
        v37_mma_rr_4x1(o30_cur, o31_cur, o32, o33, pa3.x, pa3.y, vb0, vb1, vb2,
                       vb3);
        if (sc == 0) {
          const int32_t col = (((kb << 1) + 1) ^ m_p) << 3;
          const uint4 na0 =
              *reinterpret_cast<const uint4*>(&sm.u.p[r_a0 + 0][col]);
          const uint4 na1 =
              *reinterpret_cast<const uint4*>(&sm.u.p[r_a0 + 8][col]);
          const uint4 na2 =
              *reinterpret_cast<const uint4*>(&sm.u.p[r_a0 + 16][col]);
          const uint4 na3 =
              *reinterpret_cast<const uint4*>(&sm.u.p[r_a0 + 24][col]);
          const uint2 nb0 = *reinterpret_cast<const uint2*>(
              &sm.v_u.v[cur][8 + v_k_sub][p4_0 << 2]);
          const uint2 nb1 = *reinterpret_cast<const uint2*>(
              &sm.v_u.v[cur][8 + v_k_sub][p4_1 << 2]);
          const uint2 nb2 = *reinterpret_cast<const uint2*>(
              &sm.v_u.v[cur][8 + v_k_sub][p4_2 << 2]);
          const uint2 nb3 = *reinterpret_cast<const uint2*>(
              &sm.v_u.v[cur][8 + v_k_sub][p4_3 << 2]);
          v37_mma_rr_4x1(o00, o01, o02, o03, pa0.z, pa0.w, vh0, vh1, vh2, vh3);
          v37_mma_rr_4x1(o10, o11, o12, o13, pa1.z, pa1.w, vh0, vh1, vh2, vh3);
          v37_mma_rr_4x1(o20, o21, o22, o23, pa2.z, pa2.w, vh0, vh1, vh2, vh3);
          v37_mma_rr_4x1(o30_cur, o31_cur, o32, o33, pa3.z, pa3.w, vh0, vh1,
                         vh2, vh3);
          pa0 = na0; pa1 = na1; pa2 = na2; pa3 = na3;
          vb0 = nb0; vb1 = nb1; vb2 = nb2; vb3 = nb3;
        } else if (kb < 7) {
          const int32_t col = (((kb + 1) << 1) ^ m_p) << 3;
          const uint4 na0 =
              *reinterpret_cast<const uint4*>(&sm.u.p[r_a0 + 0][col]);
          const uint4 na1 =
              *reinterpret_cast<const uint4*>(&sm.u.p[r_a0 + 8][col]);
          const uint4 na2 =
              *reinterpret_cast<const uint4*>(&sm.u.p[r_a0 + 16][col]);
          const uint4 na3 =
              *reinterpret_cast<const uint4*>(&sm.u.p[r_a0 + 24][col]);
          v37_mma_rr_4x1(o00, o01, o02, o03, pa0.z, pa0.w, vh0, vh1, vh2, vh3);
          v37_mma_rr_4x1(o10, o11, o12, o13, pa1.z, pa1.w, vh0, vh1, vh2, vh3);
          v37_mma_rr_4x1(o20, o21, o22, o23, pa2.z, pa2.w, vh0, vh1, vh2, vh3);
          v37_mma_rr_4x1(o30_cur, o31_cur, o32, o33, pa3.z, pa3.w, vh0, vh1,
                         vh2, vh3);
          *reinterpret_cast<uint4*>(&sm.v_u.v[nxt][0][0] + sv_wr_off) =
              to_v_u4(pv0_r);
          *reinterpret_cast<uint4*>(&sm.v_u.v[nxt][0][0] + sv_wr_off + 2048) =
              to_v_u4(pv1_r);
          pa0 = na0; pa1 = na1; pa2 = na2; pa3 = na3;
          __syncthreads();
          vb0 = *reinterpret_cast<const uint2*>(
              &sm.v_u.v[nxt][v_k_sub][p4_0 << 2]);
          vb1 = *reinterpret_cast<const uint2*>(
              &sm.v_u.v[nxt][v_k_sub][p4_1 << 2]);
          vb2 = *reinterpret_cast<const uint2*>(
              &sm.v_u.v[nxt][v_k_sub][p4_2 << 2]);
          vb3 = *reinterpret_cast<const uint2*>(
              &sm.v_u.v[nxt][v_k_sub][p4_3 << 2]);
        } else {
          v37_mma_rr_4x1(o00, o01, o02, o03, pa0.z, pa0.w, vh0, vh1, vh2, vh3);
          v37_mma_rr_4x1(o10, o11, o12, o13, pa1.z, pa1.w, vh0, vh1, vh2, vh3);
          v37_mma_rr_4x1(o20, o21, o22, o23, pa2.z, pa2.w, vh0, vh1, vh2, vh3);
          v37_mma_rr_4x1(o30_cur, o31_cur, o32, o33, pa3.z, pa3.w, vh0, vh1,
                         vh2, vh3);
        }
      }
    }
    __syncthreads();
    o30_0 = o30_cur.v0;
    o30_1 = o30_cur.v1;
    o30_2 = o30_cur.v2;
    o30_3 = o30_cur.v3;
    if constexpr (kFp16) {
      sm.extra.o30_tail[0][tid] = o30_cur.v4;
      sm.extra.o30_tail[1][tid] = o30_cur.v5;
      sm.extra.o30_tail[2][tid] = o30_cur.v6;
      sm.extra.o30_tail[3][tid] = o30_cur.v7;
      v37_stash_tile(sm.v_u.s.o31, o31_cur, tid);
    } else {
      o30_4 = o30_cur.v4;
      o30_5 = o30_cur.v5;
      o30_6 = o30_cur.v6;
      o30_7 = o30_cur.v7;
      o31_live = o31_cur;
    }
    v37_stash_tile(sm.o32, o32, tid);
    v37_stash_tile(sm.v_u.s.o33, o33, tid);
  }

  // ---- Epilogue: Write partial FP32 (O, m, l) ONCE per CTA ----
  const int32_t m_base = sm.meta[3];
  const int32_t split_id = static_cast<int32_t>(blockIdx.y);
  const int64_t split_row_base = static_cast<int64_t>(split_id) * m_rows + m_base;
  if (tid < 128 && m_base + tid < m_rows) {
    m_partial[split_row_base + tid] = sm.m_cur[tid];
    l_partial[split_row_base + tid] = sm.l_cur[tid];
  }
  const int32_t r_e_ep = (mw << 3) + ((lane & 16) >> 2) + (lane & 1);
  const int32_t c_n_ep = (nw << 7) + (quad << 3) + (lane & 2);
  auto st_o = [&](int32_t re, int32_t ro, int32_t cb, const MmaTile8x32& t) {
    *reinterpret_cast<float2*>(&sm.u.o[re][cb + 0]) = make_float2(t.v0, t.v1);
    *reinterpret_cast<float2*>(&sm.u.o[re][cb + 4]) = make_float2(t.v4, t.v5);
    *reinterpret_cast<float2*>(&sm.u.o[ro][cb + 0]) = make_float2(t.v2, t.v3);
    *reinterpret_cast<float2*>(&sm.u.o[ro][cb + 4]) = make_float2(t.v6, t.v7);
  };
  auto fl_o = [&](int32_t mi_off) {
    const int32_t r_sub = tid >> 6;
    const int32_t col4 = tid & 63;
#pragma unroll
    for (int32_t p = 0; p < 8; ++p) {
      const int32_t sr = (p << 2) + r_sub;
      const int32_t cta_r = ((sr >> 3) << 5) + mi_off + (sr & 7);
      const int32_t g_row = m_base + cta_r;
      if (g_row < m_rows) {
        __stcs(reinterpret_cast<float4*>(
                   o_partial +
                   (static_cast<int64_t>(split_id) * m_rows + g_row) * 256 +
                   (col4 << 2)),
               *reinterpret_cast<const float4*>(&sm.u.o[sr][col4 << 2]));
      }
    }
  };
  st_o(r_e_ep, r_e_ep + 2, c_n_ep + 0, o00);
  st_o(r_e_ep, r_e_ep + 2, c_n_ep + 32, o01);
  st_o(r_e_ep, r_e_ep + 2, c_n_ep + 64, o02);
  st_o(r_e_ep, r_e_ep + 2, c_n_ep + 96, o03);
  __syncthreads();
  fl_o(0);
  __syncthreads();
  st_o(r_e_ep, r_e_ep + 2, c_n_ep + 0, o10);
  st_o(r_e_ep, r_e_ep + 2, c_n_ep + 32, o11);
  st_o(r_e_ep, r_e_ep + 2, c_n_ep + 64, o12);
  st_o(r_e_ep, r_e_ep + 2, c_n_ep + 96, o13);
  __syncthreads();
  fl_o(8);
  __syncthreads();
  st_o(r_e_ep, r_e_ep + 2, c_n_ep + 0, o20);
  st_o(r_e_ep, r_e_ep + 2, c_n_ep + 32, o21);
  st_o(r_e_ep, r_e_ep + 2, c_n_ep + 64, o22);
  st_o(r_e_ep, r_e_ep + 2, c_n_ep + 96, o23);
  __syncthreads();
  fl_o(16);
  __syncthreads();
  MmaTile8x32 o30_ep;
  o30_ep.v0 = o30_0;
  o30_ep.v1 = o30_1;
  o30_ep.v2 = o30_2;
  o30_ep.v3 = o30_3;
  if constexpr (kFp16) {
    o30_ep.v4 = sm.extra.o30_tail[0][tid];
    o30_ep.v5 = sm.extra.o30_tail[1][tid];
    o30_ep.v6 = sm.extra.o30_tail[2][tid];
    o30_ep.v7 = sm.extra.o30_tail[3][tid];
  } else {
    o30_ep.v4 = o30_4;
    o30_ep.v5 = o30_5;
    o30_ep.v6 = o30_6;
    o30_ep.v7 = o30_7;
  }
  const MmaTile8x32 o31_ep =
      kFp16 ? v37_load_tile(sm.v_u.s.o31, tid) : o31_live;
  const MmaTile8x32 o32_ep = v37_load_tile(sm.o32, tid);
  const MmaTile8x32 o33_ep = v37_load_tile(sm.v_u.s.o33, tid);
  st_o(r_e_ep, r_e_ep + 2, c_n_ep + 0, o30_ep);
  st_o(r_e_ep, r_e_ep + 2, c_n_ep + 32, o31_ep);
  st_o(r_e_ep, r_e_ep + 2, c_n_ep + 64, o32_ep);
  st_o(r_e_ep, r_e_ep + 2, c_n_ep + 96, o33_ep);
  __syncthreads();
  fl_o(24);
}

// ============================================================================
// Stage 2: Split-KV Online Combine & FP16 Output Epilogue (0B SMEM)
// ============================================================================

template <bool kUnrotateH8 = false>
__global__ __launch_bounds__(256, 4) void sm70_v37_splitk_combine_kernel(
    const float* __restrict__ o_partial, const float* __restrict__ m_partial,
    const float* __restrict__ l_partial, __half* __restrict__ output,
    int32_t m_rows, int32_t split_k, int32_t gqa_ratio, int32_t kv_head,
    int32_t num_q_heads, int32_t num_kv_heads) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 8 + warp;
  if (row >= m_rows) return;

  float m_max = -FLT_MAX;
  for (int32_t s = 0; s < split_k; ++s) {
    const int64_t idx = static_cast<int64_t>(s) * m_rows + row;
    if (__ldg(l_partial + idx) > 0.0f) {
      m_max = fmaxf(m_max, __ldg(m_partial + idx));
    }
  }

  float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float l_sum = 0.0f;

  for (int32_t s = 0; s < split_k; ++s) {
    const int64_t idx = static_cast<int64_t>(s) * m_rows + row;
    const float l_s = __ldg(l_partial + idx);
    if (l_s > 0.0f) {
      const float m_s = __ldg(m_partial + idx);
      const float w = (m_s == m_max) ? 1.0f : fast_exp2(m_s - m_max);
      l_sum = fmaf(l_s, w, l_sum);
      const int64_t off = (idx << 8) + (lane << 3);
      const float4 o0 =
          __ldcs(reinterpret_cast<const float4*>(o_partial + off + 0));
      const float4 o1 =
          __ldcs(reinterpret_cast<const float4*>(o_partial + off + 4));
      acc0.x = fmaf(o0.x, w, acc0.x);
      acc0.y = fmaf(o0.y, w, acc0.y);
      acc0.z = fmaf(o0.z, w, acc0.z);
      acc0.w = fmaf(o0.w, w, acc0.w);
      acc1.x = fmaf(o1.x, w, acc1.x);
      acc1.y = fmaf(o1.y, w, acc1.y);
      acc1.z = fmaf(o1.z, w, acc1.z);
      acc1.w = fmaf(o1.w, w, acc1.w);
    }
  }

  const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
  if constexpr (kUnrotateH8) {
    onecat::tq4::h8_reg_norm(acc0.x, acc0.y, acc0.z, acc0.w, acc1.x, acc1.y,
                             acc1.z, acc1.w);
  }
  int64_t dst_row = static_cast<int64_t>(row);
  if (num_kv_heads > 1) {
    const int32_t tok = row / gqa_ratio;
    const int32_t qh = kv_head * gqa_ratio + (row - tok * gqa_ratio);
    dst_row = static_cast<int64_t>(tok) * num_q_heads + qh;
  }

  const half2 h01 = __floats2half2_rn(acc0.x * inv_l, acc0.y * inv_l);
  const half2 h23 = __floats2half2_rn(acc0.z * inv_l, acc0.w * inv_l);
  const half2 h45 = __floats2half2_rn(acc1.x * inv_l, acc1.y * inv_l);
  const half2 h67 = __floats2half2_rn(acc1.z * inv_l, acc1.w * inv_l);
  v37_store_half8_u4(output + (dst_row << 8) + (lane << 3),
                     make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                                *reinterpret_cast<const uint32_t*>(&h23),
                                *reinterpret_cast<const uint32_t*>(&h45),
                                *reinterpret_cast<const uint32_t*>(&h67)));
}

// ============================================================================
// Host Workspace Planner & Dispatcher
// ============================================================================

template <OnecatKvCodec kCodec>
OnecatStatus ensure_v37_fa2_smem_attr() {
  static std::atomic<uint32_t> configured_devs{0u};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
  const uint32_t bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
  if (bit != 0u &&
      (configured_devs.load(std::memory_order_acquire) & bit) != 0u) {
    return ONECAT_OK;
  }
  constexpr int kSmemBytes = static_cast<int>(sizeof(V37Fa2D256Smem));
  OnecatStatus st = onecat::detail::check_cuda(
      cudaFuncSetAttribute(flash_v100_v37_fa2_d256_128x128_kernel<kCodec>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           kSmemBytes),
      "v37_fa2_d256 MaxDynamicSharedMemorySize");
  if (st != ONECAT_OK) return st;
  st = onecat::detail::check_cuda(
      cudaFuncSetAttribute(flash_v100_v37_fa2_d256_128x128_kernel<kCodec>,
                           cudaFuncAttributePreferredSharedMemoryCarveout, 50),
      "v37_fa2_d256 PreferredSharedMemoryCarveout");
  if (st != ONECAT_OK) return st;
  if (bit != 0u) configured_devs.fetch_or(bit, std::memory_order_release);
  return ONECAT_OK;
}

template <OnecatKvCodec kCodec>
OnecatStatus try_launch_v37_prefill_d256_impl(const OnecatPagedAttnDesc* desc,
                                              cudaStream_t cu_stream,
                                              bool& ran_v37) {
  ran_v37 = false;
  if (desc == nullptr || desc->num_seqs != 1 || desc->sliding_window > 0 ||
      desc->workspace == nullptr || desc->workspace_bytes == 0u ||
      desc->max_q_len < 64 || desc->num_tokens < 64 ||
      desc->num_tokens != desc->max_q_len || desc->max_kv_len < 512 ||
      desc->max_kv_len < desc->num_tokens) {
    return ONECAT_OK;
  }

  const int32_t block_size_shift = compute_pow2_shift(desc->block_size);
  if (block_size_shift < 0) return ONECAT_OK;

  const int32_t q_len = desc->num_tokens;
  const int32_t kv_len = desc->max_kv_len;
  const int32_t gqa_ratio = desc->num_q_heads / desc->num_kv_heads;
  const int32_t m_rows = q_len * gqa_ratio;
  if (m_rows < 256) return ONECAT_OK;

  const auto align256 = [](size_t n) -> size_t {
    return (n + 255u) & ~static_cast<size_t>(255u);
  };
  const int32_t m_rows_padded = (m_rows + 127) & ~127;
  const bool need_extract_q =
      (desc->num_kv_heads > 1) || ((m_rows & 127) != 0) ||
      (kCodec == ONECAT_KV_TQ4_NC) ||
      ((reinterpret_cast<uintptr_t>(desc->q) & 15u) != 0u);
  const size_t q_h_bytes =
      need_extract_q
          ? align256(static_cast<size_t>(m_rows_padded) * 256u * 2u)
          : 0u;
  if (q_h_bytes >= desc->workspace_bytes) return ONECAT_OK;

  const size_t rem_ws = desc->workspace_bytes - q_h_bytes;
  const size_t per_split_o =
      align256(static_cast<size_t>(m_rows) * 256u * sizeof(float));
  const size_t per_split_vec =
      align256(static_cast<size_t>(m_rows) * sizeof(float));
  const size_t per_split_bytes = per_split_o + 2u * per_split_vec;
  const int32_t max_ws_splits = static_cast<int32_t>(rem_ws / per_split_bytes);
  if (max_ws_splits < 1) return ONECAT_OK;

  // Choose split_k to minimize total wave + prologue/epilogue + combine cost
  // across the 80-SM V100 while keeping >= 8 KV tiles per split.
  const int32_t m_tiles = m_rows_padded >> 7;
  const int32_t kv_tiles = (kv_len + 127) >> 7;
  const int32_t q_tiles = (q_len + 127) >> 7;
  const int32_t eff_tiles =
      desc->is_causal ? std::max<int32_t>(1, kv_tiles - (q_tiles >> 1))
                      : kv_tiles;
  const int32_t max_kv_splits = std::max<int32_t>(1, kv_tiles / 8);
  const int32_t max_sk = std::min<int32_t>({max_ws_splits, max_kv_splits, 8});

  int32_t split_k = 1;
  double best_cost = 1e30;
  for (int32_t sk = 1; sk <= max_sk; ++sk) {
    const int32_t ctas = m_tiles * sk;
    const int32_t waves = (ctas + 79) / 80;
    const double cost =
        static_cast<double>(waves) *
            (static_cast<double>(eff_tiles) / static_cast<double>(sk) + 2.5) +
        1.5 * static_cast<double>(sk);
    if (cost < best_cost) {
      best_cost = cost;
      split_k = sk;
    }
  }

  OnecatStatus st = ensure_v37_fa2_smem_attr<kCodec>();
  if (st != ONECAT_OK) return st;

  auto* ws = static_cast<uint8_t*>(desc->workspace);
  size_t off = 0u;
  auto alloc_ws = [&](size_t bytes) -> uint8_t* {
    uint8_t* p = ws + off;
    off += bytes;
    return p;
  };

  __half* q_h_buf = (q_h_bytes > 0u)
                        ? reinterpret_cast<__half*>(alloc_ws(q_h_bytes))
                        : nullptr;
  const size_t total_o_bytes = align256(static_cast<size_t>(split_k) *
                                        static_cast<size_t>(m_rows) * 256u *
                                        sizeof(float));
  const size_t total_vec_bytes = align256(static_cast<size_t>(split_k) *
                                          static_cast<size_t>(m_rows) *
                                          sizeof(float));
  float* o_partial = reinterpret_cast<float*>(alloc_ws(total_o_bytes));
  float* m_partial = reinterpret_cast<float*>(alloc_ws(total_vec_bytes));
  float* l_partial = reinterpret_cast<float*>(alloc_ws(total_vec_bytes));

  constexpr float kLog2E = 1.44269504088896340736f;
  const float scale_log2 = desc->softmax_scale * kLog2E;
  const dim3 fa2_grid(static_cast<unsigned int>(m_tiles),
                      static_cast<unsigned int>(split_k));
  const unsigned int extract_grid =
      static_cast<unsigned int>((m_rows_padded + 7) / 8);
  const unsigned int comb_grid = static_cast<unsigned int>((m_rows + 7) / 8);
  constexpr size_t kSmemBytes = sizeof(V37Fa2D256Smem);

  for (int32_t kv_head = 0; kv_head < desc->num_kv_heads; ++kv_head) {
    const __half* q_ptr = static_cast<const __half*>(desc->q);
    if (need_extract_q) {
      sm70_v37_extract_q_head_kernel<kCodec == ONECAT_KV_TQ4_NC>
          <<<extract_grid, 256, 0, cu_stream>>>(
              static_cast<const __half*>(desc->q), q_h_buf, q_len, gqa_ratio,
              kv_head, desc->num_q_heads, m_rows_padded);
      q_ptr = q_h_buf;
    }

    flash_v100_v37_fa2_d256_128x128_kernel<kCodec>
        <<<fa2_grid, 256, kSmemBytes, cu_stream>>>(
            q_ptr, desc->k_cache, desc->v_cache,
            static_cast<const float*>(desc->k_scales),
            static_cast<const float*>(desc->v_scales), desc->block_table,
            desc->seq_lens, desc->query_start_loc, o_partial, m_partial,
            l_partial, m_rows, gqa_ratio, kv_head, desc->num_kv_heads,
            desc->max_blocks_per_seq, block_size_shift, split_k, scale_log2,
            desc->is_causal);

    sm70_v37_splitk_combine_kernel<kCodec == ONECAT_KV_TQ4_NC>
        <<<comb_grid, 256, 0, cu_stream>>>(
            o_partial, m_partial, l_partial, static_cast<__half*>(desc->output),
            m_rows, split_k, gqa_ratio, kv_head, desc->num_q_heads,
            desc->num_kv_heads);
  }

  st = onecat::detail::check_cuda(cudaGetLastError(),
                                  "onecat_paged_attention(prefill_d256_v37)");
  if (st != ONECAT_OK) return st;
  ran_v37 = true;
  return ONECAT_OK;
}

}  // namespace

namespace onecat::paged_attn_detail {

OnecatStatus try_launch_v37_prefill_d256(const OnecatPagedAttnDesc* desc,
                                         cudaStream_t cu_stream,
                                         bool& ran_v37) {
  switch (desc->kv_codec) {
    case ONECAT_KV_FP16:
      return try_launch_v37_prefill_d256_impl<ONECAT_KV_FP16>(desc, cu_stream,
                                                              ran_v37);
    case ONECAT_KV_INT8_PER_TOKEN_HEAD:
      return try_launch_v37_prefill_d256_impl<ONECAT_KV_INT8_PER_TOKEN_HEAD>(
          desc, cu_stream, ran_v37);
    case ONECAT_KV_FP8_E4M3:
      return try_launch_v37_prefill_d256_impl<ONECAT_KV_FP8_E4M3>(
          desc, cu_stream, ran_v37);
    case ONECAT_KV_TQ4_NC:
      return try_launch_v37_prefill_d256_impl<ONECAT_KV_TQ4_NC>(
          desc, cu_stream, ran_v37);
    default:
      ran_v37 = false;
      return ONECAT_OK;
  }
}

}  // namespace onecat::paged_attn_detail
