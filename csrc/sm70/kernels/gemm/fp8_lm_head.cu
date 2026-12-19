// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 QPN8 INT8 & QPN4 INT4 Persistent HMMA884 LM Head (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "fp8_gemm_common.cuh"
#include <atomic>

namespace {

using onecat::sm70::check_kernel_launch;
using onecat::sm70::fp8_detail::int8x8_to_u32x4_fast;

// ============================================================================
// 1-Pass Persistent HMMA884 QPN8 INT8 LM Head + Fused Local Argmax (K=2048,
// 1 <= M <= 64, N % 32 == 0). Reads 127 MB once at ~800 GB/s (~165 us @ M=7).
// ============================================================================

constexpr int kQpn8LmGridX = 320;
__device__ float g_qpn8_lm_part_val[kQpn8LmGridX][64];
__device__ int32_t g_qpn8_lm_part_id[kQpn8LmGridX][64];
__device__ float g_qpn8_lm_part_val2[kQpn8LmGridX][64];
__device__ int32_t g_qpn8_lm_part_id2[kQpn8LmGridX][64];
__device__ float g_qpn4_lm_part_val3[kQpn8LmGridX][64];
__device__ int32_t g_qpn4_lm_part_id3[kQpn8LmGridX][64];
__device__ float g_qpn4_lm_part_val4[kQpn8LmGridX][64];
__device__ int32_t g_qpn4_lm_part_id4[kQpn8LmGridX][64];

__device__ __forceinline__ void lm_insert_top4(
    float val, int32_t id, float& b1, int32_t& i1, float& b2, int32_t& i2,
    float& b3, int32_t& i3, float& b4, int32_t& i4) {
  if (val > b1 || (val == b1 && id < i1)) {
    b4 = b3;
    i4 = i3;
    b3 = b2;
    i3 = i2;
    b2 = b1;
    i2 = i1;
    b1 = val;
    i1 = id;
  } else if (val > b2 || (val == b2 && id < i2)) {
    b4 = b3;
    i4 = i3;
    b3 = b2;
    i3 = i2;
    b2 = val;
    i2 = id;
  } else if (val > b3 || (val == b3 && id < i3)) {
    b4 = b3;
    i4 = i3;
    b3 = val;
    i3 = id;
  } else if (val > b4 || (val == b4 && id < i4)) {
    b4 = val;
    i4 = id;
  }
}

template <int RowGroups, bool kTop2>
__global__ __launch_bounds__(256, RowGroups <= 1 ? 4 : (RowGroups <= 2 ? 3 : 2))
void lm_head_int8_qpn8_argmax_stage1_kernel(
    const uint8_t* __restrict__ codes, const half* __restrict__ group_scales,
    const half* __restrict__ input, int n, int m, int vocab_offset) {
  constexpr int kK = 2048;
  alignas(16) __shared__ float s_part[8][8][33];
  __shared__ float s_best_v[RowGroups * 8];
  __shared__ int32_t s_best_i[RowGroups * 8];
  __shared__ float s_best_v2[RowGroups * 8];
  __shared__ int32_t s_best_i2[RowGroups * 8];

  const int bid = static_cast<int>(blockIdx.x);
  const int row_tile_base = static_cast<int>(blockIdx.y) * (RowGroups * 8);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int quad = (lane >> 2) & 3;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);

  // Register-resident top-1/top-2 for RowGroups == 1 (M <= 8 decode/verify):
  // eliminates all SMEM s_best_* traffic and init barrier!
  float reg_b1 = -3.402823466e+38f;
  int32_t reg_i1 = vocab_offset;
  float reg_b2 = -3.402823466e+38f;
  int32_t reg_i2 = vocab_offset;

  if constexpr (RowGroups > 1) {
    if (tid < RowGroups * 8) {
      s_best_v[tid] = -3.402823466e+38f;
      s_best_i[tid] = vocab_offset;
      if constexpr (kTop2) {
        s_best_v2[tid] = -3.402823466e+38f;
        s_best_i2[tid] = vocab_offset;
      }
    }
    __syncthreads();
  }

  const int n_tiles32 = n >> 5;
  const int safe_row =
      (row_tile_base + row < m) ? (row_tile_base + row) : (m - 1);

  for (int tile32 = bid; tile32 < n_tiles32; tile32 += kQpn8LmGridX) {
    const int col_base = tile32 * 32;
    const int c0_loc = quad * 8 + (((lane >> 1) & 1) << 1);

    float tot[RowGroups][8];
#pragma unroll
    for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
      for (int i = 0; i < 8; ++i) tot[mg][i] = 0.0f;
    }

#pragma unroll
    for (int kb_i = 0; kb_i < 2; ++kb_i) {
      const int kb = warp * 2 + kb_i;
      const int group_begin = kb * 8;
      const uint4* cp =
          reinterpret_cast<const uint4*>(codes) +
          (static_cast<size_t>(tile32) * 128 + group_begin) * 32 + lane;
      const float sc_lane = __half2float(
          __ldg(group_scales + static_cast<size_t>(kb) * n + col_base + lane));
      const float sc0 = __shfl_sync(0xffffffffu, sc_lane, c0_loc + 0);
      const float sc1 = __shfl_sync(0xffffffffu, sc_lane, c0_loc + 1);
      const float sc4 = __shfl_sync(0xffffffffu, sc_lane, c0_loc + 4);
      const float sc5 = __shfl_sync(0xffffffffu, sc_lane, c0_loc + 5);

      float sub[RowGroups][8];
#pragma unroll
      for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sub[mg][i] = 0.0f;
      }

      uint4 p0 = __ldcs(cp);
      uint4 p1 = __ldcs(cp + 32);
#pragma unroll 1
      for (int step = 0; step < 8; ++step) {
        const uint4 cur_p = p0;
        p0 = p1;
        if (step + 2 < 8) p1 = __ldcs(cp + (step + 2) * 32);
        unsigned b0, b1, b2, b3, b4, b5, b6, b7;
        int8x8_to_u32x4_fast(make_uint2(cur_p.x, cur_p.y), b0, b1, b2, b3);
        int8x8_to_u32x4_fast(make_uint2(cur_p.z, cur_p.w), b4, b5, b6, b7);
        const int k_off = (group_begin + step) * 16;
#pragma unroll
        for (int mg = 0; mg < RowGroups; ++mg) {
          const int r_glob = row_tile_base + mg * 8 + row;
          const int r_eff = (r_glob < m) ? r_glob : safe_row;
          const half* xp = input + static_cast<size_t>(r_eff) * kK + k_off;
          const uint4 in01 = __ldg(reinterpret_cast<const uint4*>(xp));
          const uint4 in23 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
          FP16_MMA_8N8K4(sub[mg], in01.x, in01.y, b0, b1);
          FP16_MMA_8N8K4(sub[mg], in01.z, in01.w, b2, b3);
          FP16_MMA_8N8K4(sub[mg], in23.x, in23.y, b4, b5);
          FP16_MMA_8N8K4(sub[mg], in23.z, in23.w, b6, b7);
        }
      }

#pragma unroll
      for (int mg = 0; mg < RowGroups; ++mg) {
        tot[mg][0] = fmaf(sub[mg][0], sc0, tot[mg][0]);
        tot[mg][1] = fmaf(sub[mg][1], sc1, tot[mg][1]);
        tot[mg][2] = fmaf(sub[mg][2], sc0, tot[mg][2]);
        tot[mg][3] = fmaf(sub[mg][3], sc1, tot[mg][3]);
        tot[mg][4] = fmaf(sub[mg][4], sc4, tot[mg][4]);
        tot[mg][5] = fmaf(sub[mg][5], sc5, tot[mg][5]);
        tot[mg][6] = fmaf(sub[mg][6], sc4, tot[mg][6]);
        tot[mg][7] = fmaf(sub[mg][7], sc5, tot[mg][7]);
      }
    }

#pragma unroll
    for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int out_r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
        const int out_c =
            quad * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
        s_part[warp][out_r][out_c] = tot[mg][i];
      }
      __syncthreads();
      const int out_row = row_tile_base + mg * 8 + warp;
      if (out_row < m) {
        const float orig_val =
            (s_part[0][warp][lane] + s_part[1][warp][lane]) +
            (s_part[2][warp][lane] + s_part[3][warp][lane]) +
            (s_part[4][warp][lane] + s_part[5][warp][lane]) +
            (s_part[6][warp][lane] + s_part[7][warp][lane]);
        const int32_t orig_id = vocab_offset + col_base + lane;
        float val = orig_val;
        int32_t id = orig_id;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, val, mask);
          const int32_t oi = __shfl_xor_sync(0xffffffffu, id, mask);
          if (ov > val || (ov == val && oi < id)) {
            val = ov;
            id = oi;
          }
        }
        if constexpr (RowGroups == 1) {
          if constexpr (kTop2) {
            if (val > reg_b2 || (val == reg_b2 && id < reg_i2)) {
              float val2 = (orig_id == id) ? -3.402823466e+38f : orig_val;
              int32_t id2 = (orig_id == id) ? 0x7fffffff : orig_id;
#pragma unroll
              for (int mask = 16; mask > 0; mask >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, val2, mask);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, id2, mask);
                if (ov > val2 || (ov == val2 && oi < id2)) {
                  val2 = ov;
                  id2 = oi;
                }
              }
              if (val > reg_b1 || (val == reg_b1 && id < reg_i1)) {
                reg_b2 = reg_b1;
                reg_i2 = reg_i1;
                reg_b1 = val;
                reg_i1 = id;
              } else {
                reg_b2 = val;
                reg_i2 = id;
              }
              if (val2 > reg_b2 || (val2 == reg_b2 && id2 < reg_i2)) {
                reg_b2 = val2;
                reg_i2 = id2;
              }
            }
          } else {
            if (val > reg_b1 || (val == reg_b1 && id < reg_i1)) {
              reg_b1 = val;
              reg_i1 = id;
            }
          }
        } else if constexpr (kTop2) {
          const int s_r = mg * 8 + warp;
          if (val > s_best_v2[s_r]) {
            float val2 = (orig_id == id) ? -3.402823466e+38f : orig_val;
            int32_t id2 = (orig_id == id) ? 0x7fffffff : orig_id;
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
              const float ov = __shfl_xor_sync(0xffffffffu, val2, mask);
              const int32_t oi = __shfl_xor_sync(0xffffffffu, id2, mask);
              if (ov > val2 || (ov == val2 && oi < id2)) {
                val2 = ov;
                id2 = oi;
              }
            }
            if (lane == 0) {
              float b1 = s_best_v[s_r], b2 = s_best_v2[s_r];
              int32_t i1 = s_best_i[s_r], i2 = s_best_i2[s_r];
              if (val > b1 || (val == b1 && id < i1)) {
                b2 = b1;
                i2 = i1;
                b1 = val;
                i1 = id;
              } else if (val > b2 || (val == b2 && id < i2)) {
                b2 = val;
                i2 = id;
              }
              if (val2 > b2 || (val2 == b2 && id2 < i2)) {
                b2 = val2;
                i2 = id2;
              }
              s_best_v[s_r] = b1;
              s_best_i[s_r] = i1;
              s_best_v2[s_r] = b2;
              s_best_i2[s_r] = i2;
            }
          }
        } else if (lane == 0) {
          const int s_r = mg * 8 + warp;
          const float bv = s_best_v[s_r];
          const int32_t bi = s_best_i[s_r];
          if (val > bv || (val == bv && id < bi)) {
            s_best_v[s_r] = val;
            s_best_i[s_r] = id;
          }
        }
      }
      if (mg + 1 < RowGroups || tile32 + kQpn8LmGridX < n_tiles32) {
        __syncthreads();
      }
    }
  }

  if constexpr (RowGroups == 1) {
    if (lane == 0) {
      const int out_row = row_tile_base + warp;
      if (out_row < m) {
        g_qpn8_lm_part_val[bid][out_row] = reg_b1;
        g_qpn8_lm_part_id[bid][out_row] = reg_i1;
        if constexpr (kTop2) {
          g_qpn8_lm_part_val2[bid][out_row] = reg_b2;
          g_qpn8_lm_part_id2[bid][out_row] = reg_i2;
        }
      }
    }
  } else {
    __syncthreads();
    if (tid < RowGroups * 8) {
      const int out_row = row_tile_base + tid;
      if (out_row < m) {
        g_qpn8_lm_part_val[bid][out_row] = s_best_v[tid];
        g_qpn8_lm_part_id[bid][out_row] = s_best_i[tid];
        if constexpr (kTop2) {
          g_qpn8_lm_part_val2[bid][out_row] = s_best_v2[tid];
          g_qpn8_lm_part_id2[bid][out_row] = s_best_i2[tid];
        }
      }
    }
  }
}

__global__ __launch_bounds__(256, 4) void lm_head_int8_qpn8_certify_stage2_kernel(
    const half* __restrict__ input, const half* __restrict__ fp16_weight,
    float* __restrict__ out_vals, int32_t* __restrict__ out_ids, int m, int n,
    int vocab_offset) {
  constexpr int kK = 2048;
  __shared__ __align__(16) uint4 s_x4[kK >> 3];  // 256 uint4 = 4 KiB
  __shared__ float s_wv[8];
  __shared__ int32_t s_wi[8];

  const int row = static_cast<int>(blockIdx.x);
  if (row >= m) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Stage row's activation vector ONCE into SMEM (256 threads x 1 uint4 = 4 KiB)
  s_x4[tid] = __ldg(
      reinterpret_cast<const uint4*>(input + static_cast<size_t>(row) * kK) +
      tid);
  __syncthreads();

  // Each of 8 warps scans 40 CTAs x 2 entries (top1 + top2) = 80 candidates,
  // extracts its top-4 distinct candidates (32 candidates/row globally across
  // all 8 warps), and certifies ALL 32 via exact FP16-weight FP32 dot product
  // with 4-way interleaved HBM loads (4x MLP + 1x SMEM activation load!).
  const int b_base = warp * 40;
  float v0 = -3.402823466e+38f, v1 = -3.402823466e+38f, v2 = -3.402823466e+38f;
  int32_t id0 = 0x7fffffff, id1 = 0x7fffffff, id2 = 0x7fffffff;
  if (lane < 32) {
    v0 = g_qpn8_lm_part_val[b_base + lane][row];
    id0 = g_qpn8_lm_part_id[b_base + lane][row];
    v1 = g_qpn8_lm_part_val2[b_base + lane][row];
    id1 = g_qpn8_lm_part_id2[b_base + lane][row];
  }
  if (lane < 16) {
    const int b_ex = b_base + 32 + (lane >> 1);
    if ((lane & 1) == 0) {
      v2 = g_qpn8_lm_part_val[b_ex][row];
      id2 = g_qpn8_lm_part_id[b_ex][row];
    } else {
      v2 = g_qpn8_lm_part_val2[b_ex][row];
      id2 = g_qpn8_lm_part_id2[b_ex][row];
    }
  }

  auto pick_next_cand = [&]() -> int32_t {
    float mv = v0;
    int32_t mi = id0;
    if (v1 > mv || (v1 == mv && id1 < mi)) {
      mv = v1;
      mi = id1;
    }
    if (v2 > mv || (v2 == mv && id2 < mi)) {
      mv = v2;
      mi = id2;
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, mv, mask);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, mi, mask);
      if (ov > mv || (ov == mv && oi < mi)) {
        mv = ov;
        mi = oi;
      }
    }
    if (id0 == mi) v0 = -3.402823466e+38f;
    if (id1 == mi) v1 = -3.402823466e+38f;
    if (id2 == mi) v2 = -3.402823466e+38f;
    return mi;
  };

  const int32_t mi0 = pick_next_cand();
  const int32_t mi1 = pick_next_cand();
  const int32_t mi2 = pick_next_cand();
  const int32_t mi3 = pick_next_cand();

  const int c0 = mi0 - vocab_offset;
  const int c1 = mi1 - vocab_offset;
  const int c2 = mi2 - vocab_offset;
  const int c3 = mi3 - vocab_offset;
  const bool ok0 = (c0 >= 0 && c0 < n);
  const bool ok1 = (c1 >= 0 && c1 < n);
  const bool ok2 = (c2 >= 0 && c2 < n);
  const bool ok3 = (c3 >= 0 && c3 < n);
  const uint4* w_u4_0 =
      ok0 ? reinterpret_cast<const uint4*>(
                fp16_weight + static_cast<size_t>(c0) * kK)
          : nullptr;
  const uint4* w_u4_1 =
      ok1 ? reinterpret_cast<const uint4*>(
                fp16_weight + static_cast<size_t>(c1) * kK)
          : nullptr;
  const uint4* w_u4_2 =
      ok2 ? reinterpret_cast<const uint4*>(
                fp16_weight + static_cast<size_t>(c2) * kK)
          : nullptr;
  const uint4* w_u4_3 =
      ok3 ? reinterpret_cast<const uint4*>(
                fp16_weight + static_cast<size_t>(c3) * kK)
          : nullptr;

  float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
  auto acc_dot = [](float dot, const float2& x0, const float2& x1,
                    const float2& x2, const float2& x3, const uint4& w4) -> float {
    const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&w4.x));
    const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&w4.y));
    const float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&w4.z));
    const float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&w4.w));
    dot = fmaf(x0.x, w0.x, dot);
    dot = fmaf(x0.y, w0.y, dot);
    dot = fmaf(x1.x, w1.x, dot);
    dot = fmaf(x1.y, w1.y, dot);
    dot = fmaf(x2.x, w2.x, dot);
    dot = fmaf(x2.y, w2.y, dot);
    dot = fmaf(x3.x, w3.x, dot);
    dot = fmaf(x3.y, w3.y, dot);
    return dot;
  };

#pragma unroll 4
  for (int idx = lane; idx < (kK >> 3); idx += 32) {
    const uint4 w4_0 = ok0 ? __ldcs(w_u4_0 + idx) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 w4_1 = ok1 ? __ldcs(w_u4_1 + idx) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 w4_2 = ok2 ? __ldcs(w_u4_2 + idx) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 w4_3 = ok3 ? __ldcs(w_u4_3 + idx) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 x4 = s_x4[idx];
    const float2 x0 = __half22float2(*reinterpret_cast<const half2*>(&x4.x));
    const float2 x1 = __half22float2(*reinterpret_cast<const half2*>(&x4.y));
    const float2 x2 = __half22float2(*reinterpret_cast<const half2*>(&x4.z));
    const float2 x3 = __half22float2(*reinterpret_cast<const half2*>(&x4.w));
    if (ok0) dot0 = acc_dot(dot0, x0, x1, x2, x3, w4_0);
    if (ok1) dot1 = acc_dot(dot1, x0, x1, x2, x3, w4_1);
    if (ok2) dot2 = acc_dot(dot2, x0, x1, x2, x3, w4_2);
    if (ok3) dot3 = acc_dot(dot3, x0, x1, x2, x3, w4_3);
  }

  float exact_best_v = -3.402823466e+38f;
  int32_t exact_best_i = 0x7fffffff;
  auto finalize_cand = [&](bool ok, float d, int32_t mi) {
    if (!ok) return;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      d += __shfl_xor_sync(0xffffffffu, d, mask);
    }
    const float exact_v = __half2float(__float2half_rn(d));
    if (exact_v > exact_best_v ||
        (exact_v == exact_best_v && mi < exact_best_i)) {
      exact_best_v = exact_v;
      exact_best_i = mi;
    }
  };
  finalize_cand(ok0, dot0, mi0);
  finalize_cand(ok1, dot1, mi1);
  finalize_cand(ok2, dot2, mi2);
  finalize_cand(ok3, dot3, mi3);
  if (lane == 0) {
    s_wv[warp] = exact_best_v;
    s_wi[warp] = exact_best_i;
  }
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? s_wv[lane] : -3.402823466e+38f;
    int32_t id = (lane < 8) ? s_wi[lane] : 0x7fffffff;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, v, mask);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, id, mask);
      if (ov > v || (ov == v && oi < id)) {
        v = ov;
        id = oi;
      }
    }
    if (lane == 0) {
      out_vals[row] = v;
      out_ids[row] = id;
    }
  }
}

__global__ __launch_bounds__(256, 4) void lm_head_int8_qpn8_argmax_stage2_kernel(
    float* __restrict__ out_vals, int32_t* __restrict__ out_ids,
    const int32_t* __restrict__ hot_ids, int m) {
  __shared__ float s_wv[8];
  __shared__ int32_t s_wi[8];
  const int row = static_cast<int>(blockIdx.x);
  if (row >= m) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float best_v = -3.402823466e+38f;
  int32_t best_i = 0x7fffffff;
  for (int b = tid; b < kQpn8LmGridX; b += 256) {
    const float v = g_qpn8_lm_part_val[b][row];
    const int32_t id = g_qpn8_lm_part_id[b][row];
    if (v > best_v || (v == best_v && id < best_i)) {
      best_v = v;
      best_i = id;
    }
  }
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, best_v, mask);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, mask);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    s_wv[warp] = best_v;
    s_wi[warp] = best_i;
  }
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? s_wv[lane] : -3.402823466e+38f;
    int32_t id = (lane < 8) ? s_wi[lane] : 0x7fffffff;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, v, mask);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, id, mask);
      if (ov > v || (ov == v && oi < id)) {
        v = ov;
        id = oi;
      }
    }
    if (lane == 0) {
      out_vals[row] = v;
      out_ids[row] = (hot_ids != nullptr) ? __ldg(hot_ids + id) : id;
    }
  }
}

__global__ __launch_bounds__(256, 4) void gather_rows_fp16_kernel(
    const uint4* __restrict__ src, const int32_t* __restrict__ row_ids,
    uint4* __restrict__ dst, int num_rows, int k_u4) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= num_rows) return;
  const int src_r = __ldg(row_ids + r);
  const uint4* sp = src + static_cast<size_t>(src_r) * k_u4;
  uint4* dp = dst + static_cast<size_t>(r) * k_u4;
  for (int i = static_cast<int>(threadIdx.x); i < k_u4; i += 256) {
    dp[i] = __ldg(sp + i);
  }
}

// ============================================================================
// 6. 4-Bit Per-64 Symmetric QPN4 Quant-Pack & Persistent HMMA884 LM Head
//    (K=2048, 1 <= M <= 64, N % 32 == 0). Reads 64.4 MiB/shard -> ~82 us @ M=7
//    (2x faster than QPN8 INT8 for Draft LM head + optional FP16-certified Target).
// ============================================================================

// Offset-binary signed INT4 (u4 = int4 + 8 in [0, 15]) -> exact FP16 int4 in
// [-8, +7]. 0x6400 | u4 is exact FP16 (1024.0 + u4); subtracting 1032.0 yields
// exact integer u4 - 8 with 3 instructions per half2 (zero __byte_perm!).
// Nibble packing in `q`: (k0,k2,k4,k6) in bits [0,4,8,12], (k1,k3,k5,k7) in
// bits [16,20,24,28].
__device__ __forceinline__ void int4x8_to_half2x4_fast(unsigned q,
                                                       half2 out[4]) {
  constexpr unsigned kMask = 0x000f000fu;
  constexpr unsigned kBias = 0x64006400u;
  const half2 kOff = __float2half2_rn(1032.0f);
  const unsigned v0 = (q & kMask) | kBias;
  const unsigned v1 = ((q >> 4) & kMask) | kBias;
  const unsigned v2 = ((q >> 8) & kMask) | kBias;
  const unsigned v3 = ((q >> 12) & kMask) | kBias;
  out[0] = __hsub2(*reinterpret_cast<const half2*>(&v0), kOff);
  out[1] = __hsub2(*reinterpret_cast<const half2*>(&v1), kOff);
  out[2] = __hsub2(*reinterpret_cast<const half2*>(&v2), kOff);
  out[3] = __hsub2(*reinterpret_cast<const half2*>(&v3), kOff);
}

__global__ __launch_bounds__(64, 8) void int4_qpn4_quant_pack_fp16_kernel(
    const half* __restrict__ src, uint8_t* __restrict__ dst_codes,
    half* __restrict__ dst_scales_f16, int n, int k) {
  __shared__ float s_wmax[2];
  __shared__ __align__(16) uint8_t s_u4[64];

  const int g_row = static_cast<int>(blockIdx.x);
  const int kb64 = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);  // 0..63
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (g_row >= n) return;

  const float v = __half2float(
      __ldg(src + static_cast<size_t>(g_row) * k + kb64 * 64 + tid));
  float amax = fabsf(v);
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
  }
  if (lane == 0) s_wmax[warp] = amax;
  __syncthreads();

  const float gmax = fmaxf(s_wmax[0], s_wmax[1]);
  const float scale = gmax / 7.0f;
  const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
  if (tid == 0) {
    const float clamped =
        isfinite(scale) ? fminf(fmaxf(scale, -65504.0f), 65504.0f) : 0.0f;
    dst_scales_f16[static_cast<size_t>(kb64) * n + g_row] =
        __float2half_rn(clamped);
  }

  int qi = __float2int_rn(v * inv_scale);
  if (qi < -7) qi = -7;
  if (qi > 7) qi = 7;
  s_u4[tid] = static_cast<uint8_t>(qi + 8);
  __syncthreads();

  if (tid < 2) {
    const uint8_t* u_src = s_u4 + tid * 32;
    unsigned q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
#pragma unroll
    for (int lk = 0; lk < 8; ++lk) {
      const int sh = ((lk & 1) << 4) + ((lk >> 1) << 2);
      q0 |= (static_cast<unsigned>(u_src[lk + 0]) & 0xfu) << sh;
      q1 |= (static_cast<unsigned>(u_src[lk + 8]) & 0xfu) << sh;
      q2 |= (static_cast<unsigned>(u_src[lk + 16]) & 0xfu) << sh;
      q3 |= (static_cast<unsigned>(u_src[lk + 24]) & 0xfu) << sh;
    }
    const int tile = g_row >> 5;
    const int c = g_row & 31;
    const int q_lane = (c & 3) | (((c >> 3) & 3) << 2) | (((c >> 2) & 1) << 4);
    const int groups_k32 = k >> 5;
    const int g32 = kb64 * 2 + tid;
    reinterpret_cast<uint4*>(dst_codes)
        [(static_cast<size_t>(tile) * groups_k32 + g32) * 32 + q_lane] =
            make_uint4(q0, q1, q2, q3);
  }
}

template <int RowGroups, bool kTop2, int kK = 2048>
__global__ __launch_bounds__(256, RowGroups <= 1 ? 4 : (RowGroups <= 2 ? 3 : 2))
void lm_head_int4_qpn4_argmax_stage1_kernel(
    const uint8_t* __restrict__ codes, const half* __restrict__ group_scales,
    const half* __restrict__ input, int n, int m, int vocab_offset) {
  static_assert((kK % 512) == 0, "kK must be a multiple of 512 (8 warps x 64)");
  constexpr int kGroups32 = kK >> 5;
  constexpr int kKbPerWarp = (kK >> 6) / 8;
  constexpr int kSmRows = (RowGroups > 1) ? (RowGroups * 8) : 1;
  alignas(16) __shared__ float s_part[8][8][33];
  __shared__ float s_best_v[kSmRows];
  __shared__ int32_t s_best_i[kSmRows];
  __shared__ float s_best_v2[kSmRows];
  __shared__ int32_t s_best_i2[kSmRows];
  __shared__ float s_best_v3[kSmRows];
  __shared__ int32_t s_best_i3[kSmRows];
  __shared__ float s_best_v4[kSmRows];
  __shared__ int32_t s_best_i4[kSmRows];

  const int bid = static_cast<int>(blockIdx.x);
  const int row_tile_base = static_cast<int>(blockIdx.y) * (RowGroups * 8);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int quad = (lane >> 2) & 3;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);

  // Register-resident top-1 (or top-4 when kTop2/certify) for RowGroups == 1.
  float reg_b1 = -3.402823466e+38f;
  int32_t reg_i1 = 0x7fffffff;
  float reg_b2 = -3.402823466e+38f;
  int32_t reg_i2 = 0x7fffffff;
  float reg_b3 = -3.402823466e+38f;
  int32_t reg_i3 = 0x7fffffff;
  float reg_b4 = -3.402823466e+38f;
  int32_t reg_i4 = 0x7fffffff;
  if constexpr (RowGroups > 1) {
    if (tid < RowGroups * 8) {
      s_best_v[tid] = -3.402823466e+38f;
      s_best_i[tid] = 0x7fffffff;
      if constexpr (kTop2) {
        s_best_v2[tid] = -3.402823466e+38f;
        s_best_i2[tid] = 0x7fffffff;
        s_best_v3[tid] = -3.402823466e+38f;
        s_best_i3[tid] = 0x7fffffff;
        s_best_v4[tid] = -3.402823466e+38f;
        s_best_i4[tid] = 0x7fffffff;
      }
    }
    __syncthreads();
  }

  const int n_tiles32 = n >> 5;
  const int safe_row =
      (row_tile_base + row < m) ? (row_tile_base + row) : (m - 1);

  for (int tile32 = bid; tile32 < n_tiles32; tile32 += kQpn8LmGridX) {
    const int col_base = tile32 * 32;
    const int c0_loc = quad * 8 + (((lane >> 1) & 1) << 1);

    float tot[RowGroups][8];
#pragma unroll
    for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
      for (int i = 0; i < 8; ++i) tot[mg][i] = 0.0f;
    }

    const uint4* cp_tile =
        reinterpret_cast<const uint4*>(codes) +
        (static_cast<size_t>(tile32) * kGroups32 + warp * (kKbPerWarp * 2)) * 32 +
        lane;

#pragma unroll 1
    for (int kb_i = 0; kb_i < kKbPerWarp; ++kb_i) {
      const int kb64 = warp * kKbPerWarp + kb_i;
      const float sc_lane = __half2float(
          __ldg(group_scales + static_cast<size_t>(kb64) * n + col_base + lane));

      float sub[RowGroups][8];
#pragma unroll
      for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sub[mg][i] = 0.0f;
      }

      uint4 q_cur = __ldcs(cp_tile + kb_i * 64);
#pragma unroll
      for (int h32 = 0; h32 < 2; ++h32) {
        uint4 q_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (h32 == 0) {
          q_nxt = __ldcs(cp_tile + kb_i * 64 + 32);
        }
        const unsigned qw[4] = {q_cur.x, q_cur.y, q_cur.z, q_cur.w};
        q_cur = q_nxt;
#pragma unroll
        for (int h16 = 0; h16 < 2; ++h16) {
          const int k_base = kb64 * 64 + h32 * 32 + h16 * 16;
          half2 bw[8];
          int4x8_to_half2x4_fast(qw[h16 * 2 + 0], bw + 0);
          int4x8_to_half2x4_fast(qw[h16 * 2 + 1], bw + 4);
          const unsigned* b = reinterpret_cast<const unsigned*>(bw);
#pragma unroll
          for (int mg = 0; mg < RowGroups; ++mg) {
            const int r_glob = row_tile_base + mg * 8 + row;
            const int r_eff = (r_glob < m) ? r_glob : safe_row;
            const half* xp = input + static_cast<size_t>(r_eff) * kK + k_base;
            const uint4 in01 = __ldg(reinterpret_cast<const uint4*>(xp));
            const uint4 in23 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
            FP16_MMA_8N8K4(sub[mg], in01.x, in01.y, b[0], b[1]);
            FP16_MMA_8N8K4(sub[mg], in01.z, in01.w, b[2], b[3]);
            FP16_MMA_8N8K4(sub[mg], in23.x, in23.y, b[4], b[5]);
            FP16_MMA_8N8K4(sub[mg], in23.z, in23.w, b[6], b[7]);
          }
        }
      }

      const float sc0 = __shfl_sync(0xffffffffu, sc_lane, c0_loc + 0);
      const float sc1 = __shfl_sync(0xffffffffu, sc_lane, c0_loc + 1);
      const float sc4 = __shfl_sync(0xffffffffu, sc_lane, c0_loc + 4);
      const float sc5 = __shfl_sync(0xffffffffu, sc_lane, c0_loc + 5);
#pragma unroll
      for (int mg = 0; mg < RowGroups; ++mg) {
        tot[mg][0] = fmaf(sub[mg][0], sc0, tot[mg][0]);
        tot[mg][1] = fmaf(sub[mg][1], sc1, tot[mg][1]);
        tot[mg][2] = fmaf(sub[mg][2], sc0, tot[mg][2]);
        tot[mg][3] = fmaf(sub[mg][3], sc1, tot[mg][3]);
        tot[mg][4] = fmaf(sub[mg][4], sc4, tot[mg][4]);
        tot[mg][5] = fmaf(sub[mg][5], sc5, tot[mg][5]);
        tot[mg][6] = fmaf(sub[mg][6], sc4, tot[mg][6]);
        tot[mg][7] = fmaf(sub[mg][7], sc5, tot[mg][7]);
      }
    }

#pragma unroll
    for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int out_r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
        const int out_c =
            quad * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
        s_part[warp][out_r][out_c] = tot[mg][i];
      }
      __syncthreads();
      const int out_row = row_tile_base + mg * 8 + warp;
      if (out_row < m) {
        const float orig_val =
            (s_part[0][warp][lane] + s_part[1][warp][lane]) +
            (s_part[2][warp][lane] + s_part[3][warp][lane]) +
            (s_part[4][warp][lane] + s_part[5][warp][lane]) +
            (s_part[6][warp][lane] + s_part[7][warp][lane]);
        const int32_t orig_id = vocab_offset + col_base + lane;
        float val = orig_val;
        int32_t id = orig_id;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, val, mask);
          const int32_t oi = __shfl_xor_sync(0xffffffffu, id, mask);
          if (ov > val || (ov == val && oi < id)) {
            val = ov;
            id = oi;
          }
        }
        if constexpr (RowGroups == 1) {
          if constexpr (kTop2) {
            if (val > reg_b4 || (val == reg_b4 && id < reg_i4)) {
              lm_insert_top4(val, id, reg_b1, reg_i1, reg_b2, reg_i2, reg_b3,
                             reg_i3, reg_b4, reg_i4);
              float cv = (orig_id == id) ? -3.402823466e+38f : orig_val;
              int32_t ci = (orig_id == id) ? 0x7fffffff : orig_id;
#pragma unroll
              for (int ext = 0; ext < 3; ++ext) {
                float mv = cv;
                int32_t mi = ci;
#pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) {
                  const float ov = __shfl_xor_sync(0xffffffffu, mv, mask);
                  const int32_t oi = __shfl_xor_sync(0xffffffffu, mi, mask);
                  if (ov > mv || (ov == mv && oi < mi)) {
                    mv = ov;
                    mi = oi;
                  }
                }
                if (!(mv > reg_b4 || (mv == reg_b4 && mi < reg_i4))) break;
                lm_insert_top4(mv, mi, reg_b1, reg_i1, reg_b2, reg_i2, reg_b3,
                               reg_i3, reg_b4, reg_i4);
                if (ci == mi) {
                  cv = -3.402823466e+38f;
                  ci = 0x7fffffff;
                }
              }
            }
          } else {
            if (val > reg_b1 || (val == reg_b1 && id < reg_i1)) {
              reg_b1 = val;
              reg_i1 = id;
            }
          }
        } else if constexpr (kTop2) {
          const int s_r = mg * 8 + warp;
          float b4 = s_best_v4[s_r];
          int32_t i4 = s_best_i4[s_r];
          if (val > b4 || (val == b4 && id < i4)) {
            float b1 = s_best_v[s_r], b2 = s_best_v2[s_r], b3 = s_best_v3[s_r];
            int32_t i1 = s_best_i[s_r], i2 = s_best_i2[s_r],
                    i3 = s_best_i3[s_r];
            lm_insert_top4(val, id, b1, i1, b2, i2, b3, i3, b4, i4);
            float cv = (orig_id == id) ? -3.402823466e+38f : orig_val;
            int32_t ci = (orig_id == id) ? 0x7fffffff : orig_id;
#pragma unroll
            for (int ext = 0; ext < 3; ++ext) {
              float mv = cv;
              int32_t mi = ci;
#pragma unroll
              for (int mask = 16; mask > 0; mask >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, mv, mask);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, mi, mask);
                if (ov > mv || (ov == mv && oi < mi)) {
                  mv = ov;
                  mi = oi;
                }
              }
              if (!(mv > b4 || (mv == b4 && mi < i4))) break;
              lm_insert_top4(mv, mi, b1, i1, b2, i2, b3, i3, b4, i4);
              if (ci == mi) {
                cv = -3.402823466e+38f;
                ci = 0x7fffffff;
              }
            }
            if (lane == 0) {
              s_best_v[s_r] = b1;
              s_best_i[s_r] = i1;
              s_best_v2[s_r] = b2;
              s_best_i2[s_r] = i2;
              s_best_v3[s_r] = b3;
              s_best_i3[s_r] = i3;
              s_best_v4[s_r] = b4;
              s_best_i4[s_r] = i4;
            }
          }
        } else if (lane == 0) {
          const int s_r = mg * 8 + warp;
          const float bv = s_best_v[s_r];
          const int32_t bi = s_best_i[s_r];
          if (val > bv || (val == bv && id < bi)) {
            s_best_v[s_r] = val;
            s_best_i[s_r] = id;
          }
        }
      }
      if (mg + 1 < RowGroups || tile32 + kQpn8LmGridX < n_tiles32) {
        __syncthreads();
      }
    }
  }

  if constexpr (RowGroups == 1) {
    if (lane == 0) {
      const int out_row = row_tile_base + warp;
      if (out_row < m) {
        g_qpn8_lm_part_val[bid][out_row] = reg_b1;
        g_qpn8_lm_part_id[bid][out_row] = reg_i1;
        if constexpr (kTop2) {
          g_qpn8_lm_part_val2[bid][out_row] = reg_b2;
          g_qpn8_lm_part_id2[bid][out_row] = reg_i2;
          g_qpn4_lm_part_val3[bid][out_row] = reg_b3;
          g_qpn4_lm_part_id3[bid][out_row] = reg_i3;
          g_qpn4_lm_part_val4[bid][out_row] = reg_b4;
          g_qpn4_lm_part_id4[bid][out_row] = reg_i4;
        }
      }
    }
  } else {
    __syncthreads();
    if (tid < RowGroups * 8) {
      const int out_row = row_tile_base + tid;
      if (out_row < m) {
        g_qpn8_lm_part_val[bid][out_row] = s_best_v[tid];
        g_qpn8_lm_part_id[bid][out_row] = s_best_i[tid];
        if constexpr (kTop2) {
          g_qpn8_lm_part_val2[bid][out_row] = s_best_v2[tid];
          g_qpn8_lm_part_id2[bid][out_row] = s_best_i2[tid];
          g_qpn4_lm_part_val3[bid][out_row] = s_best_v3[tid];
          g_qpn4_lm_part_id3[bid][out_row] = s_best_i3[tid];
          g_qpn4_lm_part_val4[bid][out_row] = s_best_v4[tid];
          g_qpn4_lm_part_id4[bid][out_row] = s_best_i4[tid];
        }
      }
    }
  }
}

// Stage-2 exact FP16 certification for QPN4: each of 8 warps scans 40 CTAs x 4
// entries = 160 candidates (5/lane, zero lmem), picks its top-8 distinct
// candidates (64/rank = 256 globally across TP4!), and certifies all 64 via 2
// passes of 4-way interleaved exact FP16-weight FP32 dot products.
template <int kK = 2048, bool kTopK = false>
__global__ __launch_bounds__(256, 4) void lm_head_int4_qpn4_certify_stage2_kernel(
    const half* __restrict__ input, const half* __restrict__ fp16_weight,
    float* __restrict__ out_vals, int32_t* __restrict__ out_ids, int m, int n,
    int vocab_offset, int top_k) {
  __shared__ __align__(16) uint4 s_x4[kK >> 3];
  __shared__ float s_wv[kTopK ? 64 : 8];
  __shared__ int32_t s_wi[kTopK ? 64 : 8];

  const int row = static_cast<int>(blockIdx.x);
  if (row >= m) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const uint4* const in_u4 =
      reinterpret_cast<const uint4*>(input + static_cast<size_t>(row) * kK);
#pragma unroll
  for (int idx = tid; idx < (kK >> 3); idx += 256) {
    s_x4[idx] = __ldg(in_u4 + idx);
  }
  __syncthreads();

  const int b_base = warp * 40;
  float v0 = g_qpn8_lm_part_val[b_base + lane][row];
  int32_t id0 = g_qpn8_lm_part_id[b_base + lane][row];
  float v1 = g_qpn8_lm_part_val2[b_base + lane][row];
  int32_t id1 = g_qpn8_lm_part_id2[b_base + lane][row];
  float v2 = g_qpn4_lm_part_val3[b_base + lane][row];
  int32_t id2 = g_qpn4_lm_part_id3[b_base + lane][row];
  float v3 = g_qpn4_lm_part_val4[b_base + lane][row];
  int32_t id3 = g_qpn4_lm_part_id4[b_base + lane][row];
  const int b_ex = b_base + 32 + (lane >> 2);
  const int slot = lane & 3;
  float v4;
  int32_t id4;
  if (slot == 0) {
    v4 = g_qpn8_lm_part_val[b_ex][row];
    id4 = g_qpn8_lm_part_id[b_ex][row];
  } else if (slot == 1) {
    v4 = g_qpn8_lm_part_val2[b_ex][row];
    id4 = g_qpn8_lm_part_id2[b_ex][row];
  } else if (slot == 2) {
    v4 = g_qpn4_lm_part_val3[b_ex][row];
    id4 = g_qpn4_lm_part_id3[b_ex][row];
  } else {
    v4 = g_qpn4_lm_part_val4[b_ex][row];
    id4 = g_qpn4_lm_part_id4[b_ex][row];
  }

  auto pick_next_cand = [&]() -> int32_t {
    float mv = v0;
    int32_t mi = id0;
    if (v1 > mv || (v1 == mv && id1 < mi)) {
      mv = v1;
      mi = id1;
    }
    if (v2 > mv || (v2 == mv && id2 < mi)) {
      mv = v2;
      mi = id2;
    }
    if (v3 > mv || (v3 == mv && id3 < mi)) {
      mv = v3;
      mi = id3;
    }
    if (v4 > mv || (v4 == mv && id4 < mi)) {
      mv = v4;
      mi = id4;
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, mv, mask);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, mi, mask);
      if (ov > mv || (ov == mv && oi < mi)) {
        mv = ov;
        mi = oi;
      }
    }
    if (id0 == mi) v0 = -3.402823466e+38f;
    if (id1 == mi) v1 = -3.402823466e+38f;
    if (id2 == mi) v2 = -3.402823466e+38f;
    if (id3 == mi) v3 = -3.402823466e+38f;
    if (id4 == mi) v4 = -3.402823466e+38f;
    return mi;
  };

  auto acc_dot = [](float dot, const float2& x0, const float2& x1,
                    const float2& x2, const float2& x3, const uint4& w4) -> float {
    const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&w4.x));
    const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&w4.y));
    const float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&w4.z));
    const float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&w4.w));
    dot = fmaf(x0.x, w0.x, dot);
    dot = fmaf(x0.y, w0.y, dot);
    dot = fmaf(x1.x, w1.x, dot);
    dot = fmaf(x1.y, w1.y, dot);
    dot = fmaf(x2.x, w2.x, dot);
    dot = fmaf(x2.y, w2.y, dot);
    dot = fmaf(x3.x, w3.x, dot);
    dot = fmaf(x3.y, w3.y, dot);
    return dot;
  };

  float exact_best_v = -3.402823466e+38f;
  int32_t exact_best_i = 0x7fffffff;
  auto finalize_cand = [&](bool ok, float d, int32_t mi, int slot_idx) {
    if (ok) {
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        d += __shfl_xor_sync(0xffffffffu, d, mask);
      }
    }
    if constexpr (kTopK) {
      if (lane == 0) {
        s_wv[slot_idx] = ok ? d : -3.402823466e+38f;
        s_wi[slot_idx] = ok ? mi : 0x7fffffff;
      }
    } else if (ok) {
      const float exact_v = __half2float(__float2half_rn(d));
      if (exact_v > exact_best_v ||
          (exact_v == exact_best_v && mi < exact_best_i)) {
        exact_best_v = exact_v;
        exact_best_i = mi;
      }
    }
  };

#pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {
    const int32_t mi0 = pick_next_cand();
    const int32_t mi1 = pick_next_cand();
    const int32_t mi2 = pick_next_cand();
    const int32_t mi3 = pick_next_cand();

    const int c0 = mi0 - vocab_offset;
    const int c1 = mi1 - vocab_offset;
    const int c2 = mi2 - vocab_offset;
    const int c3 = mi3 - vocab_offset;
    const bool ok0 = (mi0 != 0x7fffffff && c0 >= 0 && c0 < n);
    const bool ok1 = (mi1 != 0x7fffffff && c1 >= 0 && c1 < n);
    const bool ok2 = (mi2 != 0x7fffffff && c2 >= 0 && c2 < n);
    const bool ok3 = (mi3 != 0x7fffffff && c3 >= 0 && c3 < n);
    const uint4* w_u4_0 =
        ok0 ? reinterpret_cast<const uint4*>(
                  fp16_weight + static_cast<size_t>(c0) * kK)
            : nullptr;
    const uint4* w_u4_1 =
        ok1 ? reinterpret_cast<const uint4*>(
                  fp16_weight + static_cast<size_t>(c1) * kK)
            : nullptr;
    const uint4* w_u4_2 =
        ok2 ? reinterpret_cast<const uint4*>(
                  fp16_weight + static_cast<size_t>(c2) * kK)
            : nullptr;
    const uint4* w_u4_3 =
        ok3 ? reinterpret_cast<const uint4*>(
                  fp16_weight + static_cast<size_t>(c3) * kK)
            : nullptr;

    float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
#pragma unroll 4
    for (int idx = lane; idx < (kK >> 3); idx += 32) {
      const uint4 w4_0 =
          ok0 ? __ldcs(w_u4_0 + idx) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 w4_1 =
          ok1 ? __ldcs(w_u4_1 + idx) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 w4_2 =
          ok2 ? __ldcs(w_u4_2 + idx) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 w4_3 =
          ok3 ? __ldcs(w_u4_3 + idx) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 x4 = s_x4[idx];
      const float2 x0 = __half22float2(*reinterpret_cast<const half2*>(&x4.x));
      const float2 x1 = __half22float2(*reinterpret_cast<const half2*>(&x4.y));
      const float2 x2 = __half22float2(*reinterpret_cast<const half2*>(&x4.z));
      const float2 x3 = __half22float2(*reinterpret_cast<const half2*>(&x4.w));
      if (ok0) dot0 = acc_dot(dot0, x0, x1, x2, x3, w4_0);
      if (ok1) dot1 = acc_dot(dot1, x0, x1, x2, x3, w4_1);
      if (ok2) dot2 = acc_dot(dot2, x0, x1, x2, x3, w4_2);
      if (ok3) dot3 = acc_dot(dot3, x0, x1, x2, x3, w4_3);
    }
    const int base_slot = warp * 8 + pass * 4;
    finalize_cand(ok0, dot0, mi0, base_slot + 0);
    finalize_cand(ok1, dot1, mi1, base_slot + 1);
    finalize_cand(ok2, dot2, mi2, base_slot + 2);
    finalize_cand(ok3, dot3, mi3, base_slot + 3);
  }

  if constexpr (kTopK) {
    __syncthreads();
    if (warp == 0) {
      float va = s_wv[lane];
      int32_t ia = s_wi[lane];
      float vb = s_wv[lane + 32];
      int32_t ib = s_wi[lane + 32];
      const int tk = (top_k > 32) ? 32 : top_k;
      for (int s = 0; s < tk; ++s) {
        const bool a_win = (va > vb) || (va == vb && ia < ib);
        float mv = a_win ? va : vb;
        int32_t mi = a_win ? ia : ib;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, mv, mask);
          const int32_t oi = __shfl_xor_sync(0xffffffffu, mi, mask);
          if (ov > mv || (ov == mv && oi < mi)) {
            mv = ov;
            mi = oi;
          }
        }
        if (lane == 0) {
          out_vals[static_cast<size_t>(row) * tk + s] = mv;
          out_ids[static_cast<size_t>(row) * tk + s] = mi;
        }
        if (ia == mi && va == mv) {
          va = -3.402823466e+38f;
          ia = 0x7fffffff;
        } else if (ib == mi && vb == mv) {
          vb = -3.402823466e+38f;
          ib = 0x7fffffff;
        }
      }
    }
    return;
  }

  if (lane == 0) {
    s_wv[warp] = exact_best_v;
    s_wi[warp] = exact_best_i;
  }
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? s_wv[lane] : -3.402823466e+38f;
    int32_t id = (lane < 8) ? s_wi[lane] : 0x7fffffff;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, v, mask);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, id, mask);
      if (ov > v || (ov == v && oi < id)) {
        v = ov;
        id = oi;
      }
    }
    if (lane == 0) {
      out_vals[row] = v;
      out_ids[row] = id;
    }
  }
}

#include "fp8_lm_head_generic.cuh"

#undef FP16_MMA_8N8K4

template <bool kInt4, bool kTop2>
OnecatStatus dispatch_qpn_lm_head(const OnecatLmHeadQpnDesc* desc,
                                  bool hot_mode, bool certify_mode,
                                  int32_t top_k, const char* fn_name,
                                  OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(fn_name);
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t total_m = desc->m;
  const int32_t n = desc->n;
  const int32_t k = desc->k;
  const int32_t k_align = kInt4 ? 64 : 128;
  const bool topk_mode = (top_k > 1);
  if (total_m < 0 || n <= 0 || (n & 31) != 0 || k <= 0 || (k % k_align) != 0 ||
      top_k < 1 || top_k > 32 ||
      (topk_mode && (!kInt4 || !kTop2 || !certify_mode || k < 1024 ||
                     (k % 128) != 0 || n < 32 * kQpn8LmGridX))) {
    onecat::detail::set_last_error(fn_name);
    return ONECAT_ERR_INVALID_ARG;
  }
  if (total_m == 0) return ONECAT_OK;
  if (desc->input == nullptr || desc->codes == nullptr ||
      desc->scales_f16 == nullptr || desc->out_vals == nullptr ||
      desc->out_ids == nullptr || (hot_mode && desc->hot_ids == nullptr) ||
      (certify_mode && desc->fp16_weight == nullptr)) {
    onecat::detail::set_last_error(fn_name);
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, fn_name);
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const auto* cw = static_cast<const uint8_t*>(desc->codes);
  const auto* sc = static_cast<const half*>(desc->scales_f16);
  const auto* wh = static_cast<const half*>(desc->fp16_weight);
  const int32_t voff = hot_mode ? 0 : desc->vocab_offset;

  for (int32_t m_off = 0; m_off < total_m; m_off += 64) {
    const int32_t m = (total_m - m_off > 64) ? 64 : (total_m - m_off);
    const auto* ah =
        static_cast<const half*>(desc->input) + static_cast<size_t>(m_off) * k;
    float* ov = desc->out_vals + static_cast<size_t>(m_off) * top_k;
    int32_t* oi = desc->out_ids + static_cast<size_t>(m_off) * top_k;

    if (k == 2048) {
      if constexpr (kInt4) {
        if (m <= 8) {
          lm_head_int4_qpn4_argmax_stage1_kernel<1, kTop2, 2048>
              <<<dim3(kQpn8LmGridX, 1u, 1u), 256u, 0, cu_stream>>>(cw, sc, ah,
                                                                   n, m, voff);
        } else if (m <= 16) {
          lm_head_int4_qpn4_argmax_stage1_kernel<2, kTop2, 2048>
              <<<dim3(kQpn8LmGridX, 1u, 1u), 256u, 0, cu_stream>>>(cw, sc, ah,
                                                                   n, m, voff);
        } else {
          const unsigned int gy = static_cast<unsigned int>((m + 31) / 32);
          lm_head_int4_qpn4_argmax_stage1_kernel<4, kTop2, 2048>
              <<<dim3(kQpn8LmGridX, gy, 1u), 256u, 0, cu_stream>>>(cw, sc, ah,
                                                                   n, m, voff);
        }
      } else {
        if (m <= 8) {
          lm_head_int8_qpn8_argmax_stage1_kernel<1, kTop2>
              <<<dim3(kQpn8LmGridX, 1u, 1u), 256u, 0, cu_stream>>>(cw, sc, ah,
                                                                   n, m, voff);
        } else if (m <= 16) {
          lm_head_int8_qpn8_argmax_stage1_kernel<2, kTop2>
              <<<dim3(kQpn8LmGridX, 1u, 1u), 256u, 0, cu_stream>>>(cw, sc, ah,
                                                                   n, m, voff);
        } else {
          const unsigned int gy = static_cast<unsigned int>((m + 31) / 32);
          lm_head_int8_qpn8_argmax_stage1_kernel<4, kTop2>
              <<<dim3(kQpn8LmGridX, gy, 1u), 256u, 0, cu_stream>>>(cw, sc, ah,
                                                                   n, m, voff);
        }
      }
    } else if (k == 2560) {
      if constexpr (kInt4) {
        if (m <= 8) {
          lm_head_int4_qpn4_argmax_stage1_kernel<1, kTop2, 2560>
              <<<dim3(kQpn8LmGridX, 1u, 1u), 256u, 0, cu_stream>>>(cw, sc, ah,
                                                                   n, m, voff);
        } else if (m <= 16) {
          lm_head_int4_qpn4_argmax_stage1_kernel<2, kTop2, 2560>
              <<<dim3(kQpn8LmGridX, 1u, 1u), 256u, 0, cu_stream>>>(cw, sc, ah,
                                                                   n, m, voff);
        } else {
          const unsigned int gy = static_cast<unsigned int>((m + 31) / 32);
          lm_head_int4_qpn4_argmax_stage1_kernel<4, kTop2, 2560>
              <<<dim3(kQpn8LmGridX, gy, 1u), 256u, 0, cu_stream>>>(cw, sc, ah,
                                                                   n, m, voff);
        }
      } else {
        const unsigned int gy = static_cast<unsigned int>((m + 7) / 8);
        lm_head_int8_qpn8_generic_stage1_kernel<kTop2>
            <<<dim3(kQpn8LmGridX, gy, 1u), 256u, 0, cu_stream>>>(
                cw, sc, ah, n, m, k, voff);
      }
    } else {
      if constexpr (kInt4) {
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(ah) & 15u) == 0u);
        if (m <= 8 || !aligned16) {
          const unsigned int gy = static_cast<unsigned int>((m + 7) / 8);
          lm_head_int4_qpn4_generic_stage1_kernel<1, kTop2>
              <<<dim3(kQpn8LmGridX, gy, 1u), 256u, 0, cu_stream>>>(
                  cw, sc, ah, n, m, k, voff);
        } else if (m <= 16) {
          lm_head_int4_qpn4_generic_stage1_kernel<2, kTop2>
              <<<dim3(kQpn8LmGridX, 1u, 1u), 256u, 0, cu_stream>>>(
                  cw, sc, ah, n, m, k, voff);
        } else if (m <= 32) {
          lm_head_int4_qpn4_tiled_stage1_kernel<32, kTop2>
              <<<dim3(kQpn8LmGridX, 1u, 1u), 256u, 0, cu_stream>>>(
                  cw, sc, ah, n, m, k, voff);
        } else {
          static std::atomic<uint32_t> qpn4_carve_mask{0u};
          const int dev_id = onecat::detail::unwrap_stream_device(stream);
          const uint32_t dbit =
              (dev_id >= 0 && dev_id < 32) ? (1u << dev_id) : 0u;
          if (dbit == 0u ||
              (qpn4_carve_mask.load(std::memory_order_relaxed) & dbit) == 0u) {
            (void)cudaFuncSetAttribute(
                lm_head_int4_qpn4_tiled_stage1_kernel<64, kTop2>,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                cudaSharedmemCarveoutMaxShared);
            if (dbit != 0u) {
              qpn4_carve_mask.fetch_or(dbit, std::memory_order_relaxed);
            }
          }
          lm_head_int4_qpn4_tiled_stage1_kernel<64, kTop2>
              <<<dim3(kQpn8LmGridX, 1u, 1u), 256u, 0, cu_stream>>>(
                  cw, sc, ah, n, m, k, voff);
        }
      } else {
        const unsigned int gy = static_cast<unsigned int>((m + 7) / 8);
        lm_head_int8_qpn8_generic_stage1_kernel<kTop2>
            <<<dim3(kQpn8LmGridX, gy, 1u), 256u, 0, cu_stream>>>(
                cw, sc, ah, n, m, k, voff);
      }
    }
    OnecatStatus st = check_kernel_launch(fn_name);
    if (st != ONECAT_OK) return st;

    if (certify_mode) {
      if (k == 2048) {
        if constexpr (kInt4) {
          if (topk_mode) {
            lm_head_int4_qpn4_certify_stage2_kernel<2048, true>
                <<<static_cast<unsigned int>(m), 256u, 0, cu_stream>>>(
                    ah, wh, ov, oi, m, n, voff, top_k);
          } else {
            lm_head_int4_qpn4_certify_stage2_kernel<2048, false>
                <<<static_cast<unsigned int>(m), 256u, 0, cu_stream>>>(
                    ah, wh, ov, oi, m, n, voff, 1);
          }
        } else {
          lm_head_int8_qpn8_certify_stage2_kernel<<<static_cast<unsigned int>(m),
                                                    256u, 0, cu_stream>>>(
              ah, wh, ov, oi, m, n, voff);
        }
      } else if (k == 2560) {
        if constexpr (kInt4) {
          if (topk_mode) {
            lm_head_int4_qpn4_certify_stage2_kernel<2560, true>
                <<<static_cast<unsigned int>(m), 256u, 0, cu_stream>>>(
                    ah, wh, ov, oi, m, n, voff, top_k);
          } else {
            lm_head_int4_qpn4_certify_stage2_kernel<2560, false>
                <<<static_cast<unsigned int>(m), 256u, 0, cu_stream>>>(
                    ah, wh, ov, oi, m, n, voff, 1);
          }
        } else {
          lm_head_certify_generic_stage2_kernel<false>
              <<<static_cast<unsigned int>(m), 256u, 0, cu_stream>>>(
                  ah, wh, ov, oi, m, n, k, voff);
        }
      } else if constexpr (kInt4) {
        if (topk_mode) {
          lm_head_certify_generic_stage2_kernel<true, true>
              <<<static_cast<unsigned int>(m), 256u, 0, cu_stream>>>(
                  ah, wh, ov, oi, m, n, k, voff, top_k);
        } else {
          lm_head_certify_generic_stage2_kernel<true, false>
              <<<static_cast<unsigned int>(m), 256u, 0, cu_stream>>>(
                  ah, wh, ov, oi, m, n, k, voff, 1);
        }
      } else {
        lm_head_certify_generic_stage2_kernel<false, false>
            <<<static_cast<unsigned int>(m), 256u, 0, cu_stream>>>(
                ah, wh, ov, oi, m, n, k, voff, 1);
      }
    } else {
      lm_head_int8_qpn8_argmax_stage2_kernel<<<static_cast<unsigned int>(m),
                                               256u, 0, cu_stream>>>(
          ov, oi, hot_mode ? desc->hot_ids : nullptr, m);
    }
    st = check_kernel_launch(fn_name);
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

}  // namespace

extern "C" OnecatStatus onecat_lm_head_int8_qpn8_argmax_sm70(
    const OnecatLmHeadQpnDesc* desc, OnecatStream stream) {
  return dispatch_qpn_lm_head<false, false>(
      desc, false, false, 1, "onecat_lm_head_int8_qpn8_argmax_sm70", stream);
}

extern "C" OnecatStatus onecat_lm_head_int8_qpn8_certify_fp16_sm70(
    const OnecatLmHeadQpnDesc* desc, OnecatStream stream) {
  return dispatch_qpn_lm_head<false, true>(
      desc, false, true, 1, "onecat_lm_head_int8_qpn8_certify_fp16_sm70",
      stream);
}

extern "C" OnecatStatus onecat_int4_qpn4_quant_pack_fp16(
    const void* src_fp16, void* dst_codes, void* dst_scales_f16, int32_t n,
    int32_t k, OnecatStream stream) {
  if (src_fp16 == nullptr || dst_codes == nullptr || dst_scales_f16 == nullptr ||
      n <= 0 || (n % 32) != 0 || k <= 0 || (k % 64) != 0) {
    onecat::detail::set_last_error(
        "onecat_int4_qpn4_quant_pack_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_int4_qpn4_quant_pack_fp16");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const dim3 grid(static_cast<unsigned int>(n),
                  static_cast<unsigned int>(k >> 6), 1u);
  int4_qpn4_quant_pack_fp16_kernel<<<grid, 64u, 0, cu_stream>>>(
      static_cast<const half*>(src_fp16), static_cast<uint8_t*>(dst_codes),
      static_cast<half*>(dst_scales_f16), n, k);
  return check_kernel_launch("int4_qpn4_quant_pack_fp16_kernel");
}

extern "C" OnecatStatus onecat_lm_head_int4_qpn4_argmax_sm70(
    const OnecatLmHeadQpnDesc* desc, OnecatStream stream) {
  return dispatch_qpn_lm_head<true, false>(
      desc, false, false, 1, "onecat_lm_head_int4_qpn4_argmax_sm70", stream);
}

extern "C" OnecatStatus onecat_lm_head_int4_qpn4_hot_argmax_sm70(
    const OnecatLmHeadQpnDesc* desc, OnecatStream stream) {
  return dispatch_qpn_lm_head<true, false>(
      desc, true, false, 1, "onecat_lm_head_int4_qpn4_hot_argmax_sm70", stream);
}

extern "C" OnecatStatus onecat_lm_head_int8_qpn8_hot_argmax_sm70(
    const OnecatLmHeadQpnDesc* desc, OnecatStream stream) {
  return dispatch_qpn_lm_head<false, false>(
      desc, true, false, 1, "onecat_lm_head_int8_qpn8_hot_argmax_sm70", stream);
}

extern "C" OnecatStatus onecat_qpn_gather_rows_fp16(const void* src,
                                                    const int32_t* row_ids,
                                                    void* dst, int32_t num_rows,
                                                    int32_t k,
                                                    OnecatStream stream) {
  if (num_rows <= 0) return ONECAT_OK;
  if (src == nullptr || row_ids == nullptr || dst == nullptr || k <= 0 ||
      (k & 7) != 0) {
    onecat::detail::set_last_error("onecat_qpn_gather_rows_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_qpn_gather_rows_fp16");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  gather_rows_fp16_kernel<<<static_cast<unsigned int>(num_rows), 256u, 0,
                            cu_stream>>>(
      static_cast<const uint4*>(src), row_ids, static_cast<uint4*>(dst),
      num_rows, k >> 3);
  return check_kernel_launch("gather_rows_fp16_kernel");
}

extern "C" OnecatStatus onecat_lm_head_int4_qpn4_certify_fp16_sm70(
    const OnecatLmHeadQpnDesc* desc, OnecatStream stream) {
  return dispatch_qpn_lm_head<true, true>(
      desc, false, true, 1, "onecat_lm_head_int4_qpn4_certify_fp16_sm70",
      stream);
}

extern "C" OnecatStatus onecat_lm_head_int4_qpn4_topk_sm70(
    const OnecatLmHeadQpnDesc* desc, int32_t top_k, OnecatStream stream) {
  return dispatch_qpn_lm_head<true, true>(
      desc, false, true, top_k, "onecat_lm_head_int4_qpn4_topk_sm70", stream);
}

extern "C" OnecatStatus onecat_gemm_int4_qpn4_sm70(
    const OnecatGemmInt8Qpn8Desc* desc, OnecatStream stream) {
  return dispatch_gemm_int4_qpn4_sm70(desc, stream);
}
