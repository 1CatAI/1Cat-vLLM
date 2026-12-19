// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Generic runtime-K fallback kernels for QPN8 INT8 & QPN4 INT4
// LM Head (SM70, lmem == 0). Included inside fp8_lm_head.cu anonymous namespace.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.
#pragma once

template <bool kTop2>
__global__ __launch_bounds__(256, 4) void lm_head_int8_qpn8_generic_stage1_kernel(
    const uint8_t* __restrict__ codes, const half* __restrict__ group_scales,
    const half* __restrict__ input, int n, int m, int k, int vocab_offset) {
  alignas(16) __shared__ float s_part[8][8][33];

  const int bid = static_cast<int>(blockIdx.x);
  const int gx = static_cast<int>(gridDim.x);
  const int row_tile_base = static_cast<int>(blockIdx.y) * 8;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int quad = (lane >> 2) & 3;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);

  float reg_b1 = -3.402823466e+38f;
  int32_t reg_i1 = vocab_offset;
  float reg_b2 = -3.402823466e+38f;
  int32_t reg_i2 = vocab_offset;

  const int n_tiles32 = n >> 5;
  const int groups_k16 = k >> 4;
  const int num_kb = k >> 7;
  const int safe_row =
      (row_tile_base + row < m) ? (row_tile_base + row) : (m - 1);

  for (int tile32 = bid; tile32 < n_tiles32; tile32 += gx) {
    const int col_base = tile32 * 32;
    const int c0_loc = quad * 8 + (((lane >> 1) & 1) << 1);

    float tot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int kb = warp; kb < num_kb; kb += 8) {
      const int group_begin = kb * 8;
      const uint4* cp =
          reinterpret_cast<const uint4*>(codes) +
          (static_cast<size_t>(tile32) * groups_k16 + group_begin) * 32 + lane;
      const float sc_lane = __half2float(
          __ldg(group_scales + static_cast<size_t>(kb) * n + col_base + lane));
      const float sc0 = __shfl_sync(0xffffffffu, sc_lane, c0_loc + 0);
      const float sc1 = __shfl_sync(0xffffffffu, sc_lane, c0_loc + 1);
      const float sc4 = __shfl_sync(0xffffffffu, sc_lane, c0_loc + 4);
      const float sc5 = __shfl_sync(0xffffffffu, sc_lane, c0_loc + 5);

      float sub[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      const half* xp_row = input + static_cast<size_t>(safe_row) * k;
#pragma unroll 1
      for (int step = 0; step < 8; ++step) {
        const uint4 cur_p = __ldcs(cp + step * 32);
        unsigned b0, b1, b2, b3, b4, b5, b6, b7;
        int8x8_to_u32x4_fast(make_uint2(cur_p.x, cur_p.y), b0, b1, b2, b3);
        int8x8_to_u32x4_fast(make_uint2(cur_p.z, cur_p.w), b4, b5, b6, b7);
        const half* xp = xp_row + (group_begin + step) * 16;
        const uint4 in01 = __ldg(reinterpret_cast<const uint4*>(xp));
        const uint4 in23 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
        FP16_MMA_8N8K4(sub, in01.x, in01.y, b0, b1);
        FP16_MMA_8N8K4(sub, in01.z, in01.w, b2, b3);
        FP16_MMA_8N8K4(sub, in23.x, in23.y, b4, b5);
        FP16_MMA_8N8K4(sub, in23.z, in23.w, b6, b7);
      }
      tot[0] = fmaf(sub[0], sc0, tot[0]);
      tot[1] = fmaf(sub[1], sc1, tot[1]);
      tot[2] = fmaf(sub[2], sc0, tot[2]);
      tot[3] = fmaf(sub[3], sc1, tot[3]);
      tot[4] = fmaf(sub[4], sc4, tot[4]);
      tot[5] = fmaf(sub[5], sc5, tot[5]);
      tot[6] = fmaf(sub[6], sc4, tot[6]);
      tot[7] = fmaf(sub[7], sc5, tot[7]);
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int out_r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
      const int out_c =
          quad * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      s_part[warp][out_r][out_c] = tot[i];
    }
    __syncthreads();

    const int out_row = row_tile_base + warp;
    if (out_row < m) {
      const float val = (s_part[0][warp][lane] + s_part[1][warp][lane]) +
                        (s_part[2][warp][lane] + s_part[3][warp][lane]) +
                        (s_part[4][warp][lane] + s_part[5][warp][lane]) +
                        (s_part[6][warp][lane] + s_part[7][warp][lane]);
      int32_t id = vocab_offset + col_base + lane;
      if constexpr (kTop2) {
        float v1 = val, v2 = -3.402823466e+38f;
        int32_t i1 = id, i2 = 0x7fffffff;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
          const float ov1 = __shfl_xor_sync(0xffffffffu, v1, mask);
          const int32_t oi1 = __shfl_xor_sync(0xffffffffu, i1, mask);
          const float ov2 = __shfl_xor_sync(0xffffffffu, v2, mask);
          const int32_t oi2 = __shfl_xor_sync(0xffffffffu, i2, mask);
          if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) {
            if (v1 > ov2 || (v1 == ov2 && i1 < oi2)) {
              v2 = v1;
              i2 = i1;
            } else {
              v2 = ov2;
              i2 = oi2;
            }
            v1 = ov1;
            i1 = oi1;
          } else if (ov1 > v2 || (ov1 == v2 && oi1 < i2)) {
            v2 = ov1;
            i2 = oi1;
          }
        }
        if (lane == 0) {
          if (v1 > reg_b1 || (v1 == reg_b1 && i1 < reg_i1)) {
            if (reg_b1 > v2 || (reg_b1 == v2 && reg_i1 < i2)) {
              reg_b2 = reg_b1;
              reg_i2 = reg_i1;
            } else {
              reg_b2 = v2;
              reg_i2 = i2;
            }
            reg_b1 = v1;
            reg_i1 = i1;
          } else if (v1 > reg_b2 || (v1 == reg_b2 && i1 < reg_i2)) {
            reg_b2 = v1;
            reg_i2 = i1;
          }
        }
      } else {
        float v1 = val;
        int32_t i1 = id;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, v1, mask);
          const int32_t oi = __shfl_xor_sync(0xffffffffu, i1, mask);
          if (ov > v1 || (ov == v1 && oi < i1)) {
            v1 = ov;
            i1 = oi;
          }
        }
        if (lane == 0 && (v1 > reg_b1 || (v1 == reg_b1 && i1 < reg_i1))) {
          reg_b1 = v1;
          reg_i1 = i1;
        }
      }
    }
    if (tile32 + gx < n_tiles32) {
      __syncthreads();
    }
  }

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
}

template <int RowGroups, bool kTop2>
__global__ __launch_bounds__(256, RowGroups <= 1 ? 4 : (RowGroups <= 2 ? 3 : 2))
void lm_head_int4_qpn4_generic_stage1_kernel(
    const uint8_t* __restrict__ codes, const half* __restrict__ group_scales,
    const half* __restrict__ input, int n, int m, int k, int vocab_offset) {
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
  const int gx = static_cast<int>(gridDim.x);
  const int row_tile_base = static_cast<int>(blockIdx.y) * (RowGroups * 8);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int quad = (lane >> 2) & 3;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);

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
  const int groups_k32 = k >> 5;
  const int num_kb64 = k >> 6;
  const int safe_row =
      (row_tile_base + row < m) ? (row_tile_base + row) : (m - 1);

  const int col_lane = quad * 8 + row;
  for (int tile32 = bid; tile32 < n_tiles32; tile32 += gx) {
    const int col_base = tile32 * 32;

    float tot[RowGroups][8];
#pragma unroll
    for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
      for (int i = 0; i < 8; ++i) tot[mg][i] = 0.0f;
    }

#pragma unroll 1
    for (int kb64 = warp; kb64 < num_kb64; kb64 += 8) {
      const half2 sc2 = __half2half2(
          __ldg(group_scales + static_cast<size_t>(kb64) * n + col_base +
                col_lane));
      const uint4* cp_kb =
          reinterpret_cast<const uint4*>(codes) +
          (static_cast<size_t>(tile32) * groups_k32 + kb64 * 2) * 32 + lane;

#pragma unroll
      for (int h32 = 0; h32 < 2; ++h32) {
        const uint4 q_cur = __ldcs(cp_kb + h32 * 32);
        const unsigned qw[4] = {q_cur.x, q_cur.y, q_cur.z, q_cur.w};
#pragma unroll
        for (int h16 = 0; h16 < 2; ++h16) {
          const int k_base = kb64 * 64 + h32 * 32 + h16 * 16;
          half2 bw[8];
          int4x8_to_half2x4_fast(qw[h16 * 2 + 0], bw + 0);
          int4x8_to_half2x4_fast(qw[h16 * 2 + 1], bw + 4);
#pragma unroll
          for (int i = 0; i < 8; ++i) bw[i] = __hmul2(bw[i], sc2);
          const unsigned* b = reinterpret_cast<const unsigned*>(bw);
#pragma unroll
          for (int mg = 0; mg < RowGroups; ++mg) {
            const int r_glob = row_tile_base + mg * 8 + row;
            const int r_eff = (r_glob < m) ? r_glob : safe_row;
            const half* xp = input + static_cast<size_t>(r_eff) * k + k_base;
            const uint4 in01 = __ldg(reinterpret_cast<const uint4*>(xp));
            const uint4 in23 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
            FP16_MMA_8N8K4(tot[mg], in01.x, in01.y, b[0], b[1]);
            FP16_MMA_8N8K4(tot[mg], in01.z, in01.w, b[2], b[3]);
            FP16_MMA_8N8K4(tot[mg], in23.x, in23.y, b[4], b[5]);
            FP16_MMA_8N8K4(tot[mg], in23.z, in23.w, b[6], b[7]);
          }
        }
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
          } else if (val > reg_b1 || (val == reg_b1 && id < reg_i1)) {
            reg_b1 = val;
            reg_i1 = id;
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
          if (val > s_best_v[s_r] || (val == s_best_v[s_r] && id < s_best_i[s_r])) {
            s_best_v[s_r] = val;
            s_best_i[s_r] = id;
          }
        }
      }
      if (mg + 1 < RowGroups || tile32 + gx < n_tiles32) {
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
        if (bid + gx < kQpn8LmGridX) {
          const int pad = bid + gx;
          g_qpn8_lm_part_val[pad][out_row] = -3.402823466e+38f;
          g_qpn8_lm_part_id[pad][out_row] = 0x7fffffff;
          if constexpr (kTop2) {
            g_qpn8_lm_part_val2[pad][out_row] = -3.402823466e+38f;
            g_qpn8_lm_part_id2[pad][out_row] = 0x7fffffff;
            g_qpn4_lm_part_val3[pad][out_row] = -3.402823466e+38f;
            g_qpn4_lm_part_id3[pad][out_row] = 0x7fffffff;
            g_qpn4_lm_part_val4[pad][out_row] = -3.402823466e+38f;
            g_qpn4_lm_part_id4[pad][out_row] = 0x7fffffff;
          }
        }
      }
    }
  }
}

template <bool kTop4, bool kTopK = false>
__global__ __launch_bounds__(256, 4) void lm_head_certify_generic_stage2_kernel(
    const half* __restrict__ input, const half* __restrict__ fp16_weight,
    float* __restrict__ out_vals, int32_t* __restrict__ out_ids, int m, int n,
    int k, int vocab_offset, int top_k = 1) {
  constexpr int kSm = kTopK ? 64 : 8;
  __shared__ float s_wv[kSm];
  __shared__ int32_t s_wi[kSm];

  const int row = static_cast<int>(blockIdx.x);
  if (row >= m) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int b_base = warp * 40;
  float v0 = -3.402823466e+38f, v1 = -3.402823466e+38f, v2 = -3.402823466e+38f;
  float v3 = -3.402823466e+38f, v4 = -3.402823466e+38f;
  int32_t id0 = 0x7fffffff, id1 = 0x7fffffff, id2 = 0x7fffffff;
  int32_t id3 = 0x7fffffff, id4 = 0x7fffffff;
  if constexpr (kTop4) {
    v0 = g_qpn8_lm_part_val[b_base + lane][row];
    id0 = g_qpn8_lm_part_id[b_base + lane][row];
    v1 = g_qpn8_lm_part_val2[b_base + lane][row];
    id1 = g_qpn8_lm_part_id2[b_base + lane][row];
    v2 = g_qpn4_lm_part_val3[b_base + lane][row];
    id2 = g_qpn4_lm_part_id3[b_base + lane][row];
    v3 = g_qpn4_lm_part_val4[b_base + lane][row];
    id3 = g_qpn4_lm_part_id4[b_base + lane][row];
    const int b_ex = b_base + 32 + (lane >> 2);
    const int slot = lane & 3;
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
  } else {
    v0 = g_qpn8_lm_part_val[b_base + lane][row];
    id0 = g_qpn8_lm_part_id[b_base + lane][row];
    v1 = g_qpn8_lm_part_val2[b_base + lane][row];
    id1 = g_qpn8_lm_part_id2[b_base + lane][row];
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
    if constexpr (kTop4) {
      if (v3 > mv || (v3 == mv && id3 < mi)) {
        mv = v3;
        mi = id3;
      }
      if (v4 > mv || (v4 == mv && id4 < mi)) {
        mv = v4;
        mi = id4;
      }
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
    if constexpr (kTop4) {
      if (id3 == mi) v3 = -3.402823466e+38f;
      if (id4 == mi) v4 = -3.402823466e+38f;
    }
    return mi;
  };

  auto acc_dot = [](float dot, const float2& x0, const float2& x1,
                    const float2& x2, const float2& x3,
                    const uint4& w4) -> float {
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

  // Certify top-4 (argmax) or top-8 (top-K: 64/rank = 256 globally on TP4)
  // distinct candidates per warp in 4-way interleaved passes over x_u4.
  const uint4* x_u4 =
      reinterpret_cast<const uint4*>(input + static_cast<size_t>(row) * k);
  const int k_u4 = k >> 3;
  constexpr int kPasses = kTopK ? 2 : 1;
#pragma unroll 1
  for (int pass = 0; pass < kPasses; ++pass) {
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
                  fp16_weight + static_cast<size_t>(c0) * k)
            : nullptr;
    const uint4* w_u4_1 =
        ok1 ? reinterpret_cast<const uint4*>(
                  fp16_weight + static_cast<size_t>(c1) * k)
            : nullptr;
    const uint4* w_u4_2 =
        ok2 ? reinterpret_cast<const uint4*>(
                  fp16_weight + static_cast<size_t>(c2) * k)
            : nullptr;
    const uint4* w_u4_3 =
        ok3 ? reinterpret_cast<const uint4*>(
                  fp16_weight + static_cast<size_t>(c3) * k)
            : nullptr;
    float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
    for (int idx = lane; idx < k_u4; idx += 32) {
      const uint4 x4 = __ldg(x_u4 + idx);
      const float2 x0 = __half22float2(*reinterpret_cast<const half2*>(&x4.x));
      const float2 x1 = __half22float2(*reinterpret_cast<const half2*>(&x4.y));
      const float2 x2 = __half22float2(*reinterpret_cast<const half2*>(&x4.z));
      const float2 x3 = __half22float2(*reinterpret_cast<const half2*>(&x4.w));
      if (ok0) dot0 = acc_dot(dot0, x0, x1, x2, x3, __ldcs(w_u4_0 + idx));
      if (ok1) dot1 = acc_dot(dot1, x0, x1, x2, x3, __ldcs(w_u4_1 + idx));
      if (ok2) dot2 = acc_dot(dot2, x0, x1, x2, x3, __ldcs(w_u4_2 + idx));
      if (ok3) dot3 = acc_dot(dot3, x0, x1, x2, x3, __ldcs(w_u4_3 + idx));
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

// Zero-bank-conflict XOR swizzle for 32-half (4 uint4) SMEM rows on Volta.
__device__ __forceinline__ int qpn4_swiz32(int row) {
  return ((row >> 1) & 1) ^ (((row >> 3) & 1) << 1);
}

// Helper: dequantize 1 uint4 (32 INT4 weights = 4x k8) for one column and
// store into swizzled sB[kh][row_smem][0..31].
__device__ __forceinline__ void qpn4_store_sb_tile(
    half (&sB)[2][128][32], int kh, int row_smem, int sw_b_st, bool valid_b,
    uint4 pf_q, half pf_sc) {
  half* dst = &sB[kh][row_smem][0];
  if (valid_b) {
    const half2 sc2 = __half2half2(pf_sc);
    const unsigned qw[4] = {pf_q.x, pf_q.y, pf_q.z, pf_q.w};
#pragma unroll
    for (int k8 = 0; k8 < 4; ++k8) {
      half2 h[4];
      int4x8_to_half2x4_fast(qw[k8], h);
      h[0] = __hmul2(h[0], sc2);
      h[1] = __hmul2(h[1], sc2);
      h[2] = __hmul2(h[2], sc2);
      h[3] = __hmul2(h[3], sc2);
      *reinterpret_cast<uint4*>(dst + (k8 ^ sw_b_st) * 8) = make_uint4(
          *reinterpret_cast<const uint32_t*>(&h[0]),
          *reinterpret_cast<const uint32_t*>(&h[1]),
          *reinterpret_cast<const uint32_t*>(&h[2]),
          *reinterpret_cast<const uint32_t*>(&h[3]));
    }
  } else {
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int k8 = 0; k8 < 4; ++k8) {
      *reinterpret_cast<uint4*>(dst + (k8 ^ sw_b_st) * 8) = z4;
    }
  }
}

// SMEM-Staged BM in {32, 64}, BN=128, BK=64 Volta HMMA884 QPN4 INT4 LM Head
// Stage 1 (generic K % 64 == 0, N % 32 == 0, M <= 64, grid = (320, 1)):
//   - Stages both A (sA[2][BM][32]) and dequantized B (sB[2][128][32]) with
//     zero-bank-conflict XOR swizzle (20-24 KiB -> 2 CTAs/SM, lmem == 0B!).
//   - 4x less input L2 traffic vs BN=32; single pass over 87.9 MB weights.
template <int BM, bool kTop2>
__global__ __launch_bounds__(256, 2) void lm_head_int4_qpn4_tiled_stage1_kernel(
    const uint8_t* __restrict__ codes, const half* __restrict__ group_scales,
    const half* __restrict__ input, int n, int m, int k, int vocab_offset) {
  static_assert(BM == 32 || BM == 64);
  constexpr int kPartCols = (BM == 32) ? 130 : 66;
  union SmemBuf {
    struct {
      alignas(16) half sA[2][BM][32];
      alignas(16) half sB[2][128][32];
    } tile;
    alignas(16) float sPart[BM][kPartCols];
  };
  __shared__ SmemBuf smem;
  __shared__ float s_best_v[BM];
  __shared__ int32_t s_best_i[BM];
  __shared__ float s_best_v2[kTop2 ? BM : 1];
  __shared__ int32_t s_best_i2[kTop2 ? BM : 1];
  __shared__ float s_best_v3[kTop2 ? BM : 1];
  __shared__ int32_t s_best_i3[kTop2 ? BM : 1];
  __shared__ float s_best_v4[kTop2 ? BM : 1];
  __shared__ int32_t s_best_i4[kTop2 ? BM : 1];

  const int bid = static_cast<int>(blockIdx.x);
  const int gx = static_cast<int>(gridDim.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int w = tid >> 5;
  const int lane = tid & 31;

  if (tid < BM) {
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

  const int n_tiles32 = n >> 5;
  const int n_tiles128 = (n_tiles32 + 3) >> 2;
  const int groups_k32 = k >> 5;
  const int num_k64 = k >> 6;
  const int k_u4 = k >> 3;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  const int ar0 = tid >> 3;
  const int xc = tid & 7;
  const int kh_a = xc >> 2;
  const int k8_a = xc & 3;
  const int sw_a_st = qpn4_swiz32(ar0);
  const uint4* const ap0 =
      reinterpret_cast<const uint4*>(input) + static_cast<size_t>(ar0) * k_u4 + xc;

  const int wt = w >> 1;
  const int kh = w & 1;
  const int col_b = ((lane >> 2) & 3) * 8 + ((lane & 16) ? 4 : 0) + (lane & 3);
  const int row_smem = wt * 32 + col_b;
  const int sw_b_st = qpn4_swiz32(row_smem);

  const int wn = (BM == 32) ? (w >> 1) : ((w >= 4) ? 1 : 0);
  const int wm = (BM == 32) ? (w & 1) : (w - wn * 4);
  const int in_q = (lane & 3) | ((lane & 16) >> 2);
  const int a_r0 = wm * 16 + in_q;
  const int br0 = wn * ((BM == 32) ? 32 : 64) + ((lane >> 2) & 3) * 8 + in_q;
  const int sw_a0 = qpn4_swiz32(a_r0);
  const int sw_b = qpn4_swiz32(br0);

  for (int tile128 = bid; tile128 < n_tiles128; tile128 += gx) {
    const int tile32 = tile128 * 4 + wt;
    const bool valid_b = (tile32 < n_tiles32);
    const int g_col = tile32 * 32 + col_b;
    const uint4* const c_base =
        valid_b ? (reinterpret_cast<const uint4*>(codes) +
                   (static_cast<size_t>(tile32) * groups_k32 + kh) * 32u + lane)
                : nullptr;
    const half* const s_col = valid_b ? (group_scales + g_col) : nullptr;

    // Prologue: load K-tile 0 into sA & sB.
    {
      const uint4 a0 = (ar0 < m) ? __ldg(ap0) : z4;
      *reinterpret_cast<uint4*>(
          &smem.tile.sA[kh_a][ar0][(k8_a ^ sw_a_st) * 8]) = a0;
      if constexpr (BM == 64) {
        const uint4 a1 =
            ((ar0 + 32) < m) ? __ldg(ap0 + static_cast<size_t>(32) * k_u4) : z4;
        *reinterpret_cast<uint4*>(
            &smem.tile.sA[kh_a][ar0 + 32][(k8_a ^ sw_a_st) * 8]) = a1;
      }
      const uint4 pf_q = valid_b ? __ldcs(c_base) : z4;
      const half pf_sc = valid_b ? __ldg(s_col) : __float2half_rn(0.0f);
      qpn4_store_sb_tile(smem.tile.sB, kh, row_smem, sw_b_st, valid_b, pf_q,
                         pf_sc);
    }
    __syncthreads();

    float c00[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float c10[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float c01[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float c11[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    uint4 a_pf0 = z4, a_pf1 = z4, q_pf = z4;
    half sc_pf = __float2half_rn(0.0f);

#pragma unroll 1
    for (int ks = 0; ks < num_k64; ++ks) {
      const int nks = ks + 1;
      const bool has_next = (nks < num_k64);
      if (has_next) {
        const size_t a_off = static_cast<size_t>(nks) * 8u;
        a_pf0 = (ar0 < m) ? __ldg(ap0 + a_off) : z4;
        if constexpr (BM == 64) {
          a_pf1 = ((ar0 + 32) < m)
                      ? __ldg(ap0 + static_cast<size_t>(32) * k_u4 + a_off)
                      : z4;
        }
        if (valid_b) {
          q_pf = __ldcs(c_base + static_cast<size_t>(nks) * 64u);
          sc_pf = __ldg(s_col + static_cast<size_t>(nks) * n);
        }
      }

#pragma unroll
      for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int k8 = 0; k8 < 4; ++k8) {
          const uint4 bv0 = *reinterpret_cast<const uint4*>(
              &smem.tile.sB[h][br0][(k8 ^ sw_b) * 8]);
          const uint4 av0 = *reinterpret_cast<const uint4*>(
              &smem.tile.sA[h][a_r0][(k8 ^ sw_a0) * 8]);
          const uint4 av1 = *reinterpret_cast<const uint4*>(
              &smem.tile.sA[h][a_r0 + 8][(k8 ^ (sw_a0 ^ 2)) * 8]);
          if constexpr (BM == 64) {
            const uint4 bv1 = *reinterpret_cast<const uint4*>(
                &smem.tile.sB[h][br0 + 32][(k8 ^ sw_b) * 8]);
            FP16_MMA_8N8K4(c00, av0.x, av0.y, bv0.x, bv0.y);
            FP16_MMA_8N8K4(c01, av0.x, av0.y, bv1.x, bv1.y);
            FP16_MMA_8N8K4(c10, av1.x, av1.y, bv0.x, bv0.y);
            FP16_MMA_8N8K4(c11, av1.x, av1.y, bv1.x, bv1.y);
            FP16_MMA_8N8K4(c00, av0.z, av0.w, bv0.z, bv0.w);
            FP16_MMA_8N8K4(c01, av0.z, av0.w, bv1.z, bv1.w);
            FP16_MMA_8N8K4(c10, av1.z, av1.w, bv0.z, bv0.w);
            FP16_MMA_8N8K4(c11, av1.z, av1.w, bv1.z, bv1.w);
          } else {
            FP16_MMA_8N8K4(c00, av0.x, av0.y, bv0.x, bv0.y);
            FP16_MMA_8N8K4(c10, av1.x, av1.y, bv0.x, bv0.y);
            FP16_MMA_8N8K4(c00, av0.z, av0.w, bv0.z, bv0.w);
            FP16_MMA_8N8K4(c10, av1.z, av1.w, bv0.z, bv0.w);
          }
        }
      }

      if (has_next) {
        __syncthreads();
        *reinterpret_cast<uint4*>(
            &smem.tile.sA[kh_a][ar0][(k8_a ^ sw_a_st) * 8]) = a_pf0;
        if constexpr (BM == 64) {
          *reinterpret_cast<uint4*>(
              &smem.tile.sA[kh_a][ar0 + 32][(k8_a ^ sw_a_st) * 8]) = a_pf1;
        }
        qpn4_store_sb_tile(smem.tile.sB, kh, row_smem, sw_b_st, valid_b, q_pf,
                           sc_pf);
        __syncthreads();
      }
    }

    // Epilogue: reduce 128 cols per row -> top-1 or top-4 into s_best_*.
    const int quad = (lane >> 2) & 3;
    const int r_e_off = ((lane & 16) >> 2) + (lane & 1);
    const int col_in_32 = quad * 8 + (lane & 2);
    auto stage_acc = [&](const float acc[8], int f_idx, int sm_c) {
      const int re = wm * 16 + f_idx * 8 + r_e_off;
      const int ro = re + 2;
      *reinterpret_cast<float2*>(&smem.sPart[re][sm_c + 0]) =
          make_float2(acc[0], acc[1]);
      *reinterpret_cast<float2*>(&smem.sPart[re][sm_c + 4]) =
          make_float2(acc[4], acc[5]);
      *reinterpret_cast<float2*>(&smem.sPart[ro][sm_c + 0]) =
          make_float2(acc[2], acc[3]);
      *reinterpret_cast<float2*>(&smem.sPart[ro][sm_c + 4]) =
          make_float2(acc[6], acc[7]);
    };

    auto reduce_chunk32 = [&](int s_r, int sm_c0, int glob_c0) {
      const int gc = glob_c0 + lane;
      const float orig_val =
          (gc < n) ? smem.sPart[s_r][sm_c0 + lane] : -3.402823466e+38f;
      const int32_t orig_id = (gc < n) ? (vocab_offset + gc) : 0x7fffffff;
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
      if constexpr (kTop2) {
        float b4 = s_best_v4[s_r];
        int32_t i4 = s_best_i4[s_r];
        if (val > b4 || (val == b4 && id < i4)) {
          float b1 = s_best_v[s_r], b2 = s_best_v2[s_r], b3 = s_best_v3[s_r];
          int32_t i1 = s_best_i[s_r], i2 = s_best_i2[s_r], i3 = s_best_i3[s_r];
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
        if (val > s_best_v[s_r] || (val == s_best_v[s_r] && id < s_best_i[s_r])) {
          s_best_v[s_r] = val;
          s_best_i[s_r] = id;
        }
      }
    };

    const int tile_col0 = tile128 * 128;
    constexpr int kRowsPerWarp = BM / 8;
    if constexpr (BM == 32) {
      __syncthreads();
      stage_acc(c00, 0, wn * 32 + col_in_32);
      stage_acc(c10, 1, wn * 32 + col_in_32);
      __syncthreads();
#pragma unroll
      for (int u = 0; u < kRowsPerWarp; ++u) {
        const int s_r = w * kRowsPerWarp + u;
        if (s_r >= m) break;
#pragma unroll
        for (int c32 = 0; c32 < 4; ++c32) {
          reduce_chunk32(s_r, c32 * 32, tile_col0 + c32 * 32);
        }
      }
    } else {
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        __syncthreads();
        if (wn == pass) {
          stage_acc(c00, 0, col_in_32);
          stage_acc(c01, 0, 32 + col_in_32);
          stage_acc(c10, 1, col_in_32);
          stage_acc(c11, 1, 32 + col_in_32);
        }
        __syncthreads();
#pragma unroll
        for (int u = 0; u < kRowsPerWarp; ++u) {
          const int s_r = w * kRowsPerWarp + u;
          if (s_r >= m) break;
          reduce_chunk32(s_r, 0, tile_col0 + pass * 64);
          reduce_chunk32(s_r, 32, tile_col0 + pass * 64 + 32);
        }
      }
    }
    if (tile128 + gx < n_tiles128) {
      __syncthreads();
    }
  }

  __syncthreads();
  if (tid < m && tid < BM) {
    g_qpn8_lm_part_val[bid][tid] = s_best_v[tid];
    g_qpn8_lm_part_id[bid][tid] = s_best_i[tid];
    if constexpr (kTop2) {
      g_qpn8_lm_part_val2[bid][tid] = s_best_v2[tid];
      g_qpn8_lm_part_id2[bid][tid] = s_best_i2[tid];
      g_qpn4_lm_part_val3[bid][tid] = s_best_v3[tid];
      g_qpn4_lm_part_id3[bid][tid] = s_best_i3[tid];
      g_qpn4_lm_part_val4[bid][tid] = s_best_v4[tid];
      g_qpn4_lm_part_id4[bid][tid] = s_best_i4[tid];
    }
  }
}

// Direct-register zero-K-barrier QPN4 INT4 GEMM -> FP16 [M, N] for M <= 16
// (RG=1, Ntiles=1 -> BN32 SK8 ~119us @ M=5; RG=2, Ntiles=2 -> BN64 SK4 ~160us @ M=10).
template <int RG, int Ntiles>
__global__ __launch_bounds__(256, 4) void gemm_int4_qpn4_direct_kernel(
    const uint8_t* __restrict__ codes, const half* __restrict__ group_scales,
    const half* __restrict__ input, half* __restrict__ out_fp16, int n, int m,
    int k, float alpha) {
  constexpr int SplitK = 8 / Ntiles;
  alignas(16) __shared__ float s_part[Ntiles][SplitK][8][33];

  const int n_tiles32 = n >> 5;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nt = warp / SplitK;
  const int sk = warp % SplitK;
  const int tile32 = static_cast<int>(blockIdx.x) * Ntiles + nt;
  const bool valid_t = (tile32 < n_tiles32);
  const int col_base = tile32 * 32;
  const int quad = (lane >> 2) & 3;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int col_lane = quad * 8 + row;
  const int groups_k32 = k >> 5;
  const int num_kb64 = k >> 6;

  float tot[RG][8];
#pragma unroll
  for (int mg = 0; mg < RG; ++mg) {
#pragma unroll
    for (int i = 0; i < 8; ++i) tot[mg][i] = 0.0f;
  }

  if (valid_t) {
    const uint4* const tile_cp =
        reinterpret_cast<const uint4*>(codes) +
        static_cast<size_t>(tile32) * groups_k32 * 32 + lane;
    const half* const sc_col = group_scales + col_base + col_lane;
    const half* xp_rows[RG];
#pragma unroll
    for (int mg = 0; mg < RG; ++mg) {
      const int r_eff = (mg * 8 + row < m) ? (mg * 8 + row) : (m - 1);
      xp_rows[mg] = input + static_cast<size_t>(r_eff) * k;
    }

#pragma unroll 1
    for (int kb64 = sk; kb64 < num_kb64; kb64 += SplitK) {
      const half2 sc2 =
          __half2half2(__ldg(sc_col + static_cast<size_t>(kb64) * n));
      const uint4* cp = tile_cp + static_cast<size_t>(kb64) * 64;
      const uint4 q0 = __ldcs(cp);
      const uint4 q1 = __ldcs(cp + 32);
      const unsigned qw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        half2 bw[8];
        int4x8_to_half2x4_fast(qw[st * 2 + 0], bw + 0);
        int4x8_to_half2x4_fast(qw[st * 2 + 1], bw + 4);
#pragma unroll
        for (int i = 0; i < 8; ++i) bw[i] = __hmul2(bw[i], sc2);
        const unsigned* b = reinterpret_cast<const unsigned*>(bw);
        const int k_base = kb64 * 64 + st * 16;
#pragma unroll
        for (int mg = 0; mg < RG; ++mg) {
          const half* xp = xp_rows[mg] + k_base;
          const uint4 in01 = __ldg(reinterpret_cast<const uint4*>(xp));
          const uint4 in23 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
          FP16_MMA_8N8K4(tot[mg], in01.x, in01.y, b[0], b[1]);
          FP16_MMA_8N8K4(tot[mg], in01.z, in01.w, b[2], b[3]);
          FP16_MMA_8N8K4(tot[mg], in23.x, in23.y, b[4], b[5]);
          FP16_MMA_8N8K4(tot[mg], in23.z, in23.w, b[6], b[7]);
        }
      }
    }
  }

#pragma unroll
  for (int mg = 0; mg < RG; ++mg) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int out_r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
      const int out_c =
          quad * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      s_part[nt][sk][out_r][out_c] = tot[mg][i];
    }
    __syncthreads();
    const int out_row = mg * 8 + warp;
    if (out_row < m) {
#pragma unroll
      for (int t = 0; t < Ntiles; ++t) {
        const int t32 = static_cast<int>(blockIdx.x) * Ntiles + t;
        if (t32 < n_tiles32) {
          float v = 0.0f;
#pragma unroll
          for (int s = 0; s < SplitK; ++s) v += s_part[t][s][warp][lane];
          out_fp16[static_cast<size_t>(out_row) * n + t32 * 32 + lane] =
              __float2half_rn(v * alpha);
        }
      }
    }
    if (mg + 1 < RG) __syncthreads();
  }
}

// SMEM-Staged BM in {32, 64}, BN=128, BK=64 Volta HMMA884 QPN4 INT4 GEMM ->
// FP16 [M, N] (for DSpark5 draft logits at M >= 9).
template <int BM>
__global__ __launch_bounds__(256, 2) void gemm_int4_qpn4_tiled_kernel(
    const uint8_t* __restrict__ codes, const half* __restrict__ group_scales,
    const half* __restrict__ input, half* __restrict__ out_fp16, int n, int m,
    int k, float alpha) {
  static_assert(BM == 32 || BM == 64);
  union SmemBuf {
    struct {
      alignas(16) half sA[2][BM][32];
      alignas(16) half sB[2][128][32];
    } tile;
    alignas(16) half sOut[BM][128];
  };
  __shared__ SmemBuf smem;

  const int tile128 = static_cast<int>(blockIdx.x);
  const int m_base = static_cast<int>(blockIdx.y) * BM;
  const int n_tiles32 = n >> 5;
  if (tile128 * 4 >= n_tiles32 || m_base >= m) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int w = tid >> 5;
  const int lane = tid & 31;
  const int groups_k32 = k >> 5;
  const int num_k64 = k >> 6;
  const int k_u4 = k >> 3;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  const int ar0 = tid >> 3;
  const int xc = tid & 7;
  const int kh_a = xc >> 2;
  const int k8_a = xc & 3;
  const int sw_a_st = qpn4_swiz32(ar0);
  const int gr0 = m_base + ar0;
  const uint4* const ap0 =
      reinterpret_cast<const uint4*>(input) + static_cast<size_t>(gr0) * k_u4 + xc;

  const int wt = w >> 1;
  const int kh = w & 1;
  const int tile32 = tile128 * 4 + wt;
  const bool valid_b = (tile32 < n_tiles32);
  const int col_b = ((lane >> 2) & 3) * 8 + ((lane & 16) ? 4 : 0) + (lane & 3);
  const int row_smem = wt * 32 + col_b;
  const int sw_b_st = qpn4_swiz32(row_smem);
  const int g_col = tile32 * 32 + col_b;
  const uint4* const c_base =
      valid_b ? (reinterpret_cast<const uint4*>(codes) +
                 (static_cast<size_t>(tile32) * groups_k32 + kh) * 32u + lane)
              : nullptr;
  const half* const s_col = valid_b ? (group_scales + g_col) : nullptr;

  {
    const uint4 a0 = (gr0 < m) ? __ldg(ap0) : z4;
    *reinterpret_cast<uint4*>(
        &smem.tile.sA[kh_a][ar0][(k8_a ^ sw_a_st) * 8]) = a0;
    if constexpr (BM == 64) {
      const uint4 a1 =
          ((gr0 + 32) < m) ? __ldg(ap0 + static_cast<size_t>(32) * k_u4) : z4;
      *reinterpret_cast<uint4*>(
          &smem.tile.sA[kh_a][ar0 + 32][(k8_a ^ sw_a_st) * 8]) = a1;
    }
    const uint4 pf_q = valid_b ? __ldcs(c_base) : z4;
    const half pf_sc = valid_b ? __ldg(s_col) : __float2half_rn(0.0f);
    qpn4_store_sb_tile(smem.tile.sB, kh, row_smem, sw_b_st, valid_b, pf_q,
                       pf_sc);
  }
  __syncthreads();

  const int wn = (BM == 32) ? (w >> 1) : ((w >= 4) ? 1 : 0);
  const int wm = (BM == 32) ? (w & 1) : (w - wn * 4);
  const int in_q = (lane & 3) | ((lane & 16) >> 2);
  const int a_r0 = wm * 16 + in_q;
  const int br0 = wn * ((BM == 32) ? 32 : 64) + ((lane >> 2) & 3) * 8 + in_q;
  const int sw_a0 = qpn4_swiz32(a_r0);
  const int sw_b = qpn4_swiz32(br0);

  float c00[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float c10[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float c01[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float c11[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  uint4 a_pf0 = z4, a_pf1 = z4, q_pf = z4;
  half sc_pf = __float2half_rn(0.0f);

#pragma unroll 1
  for (int ks = 0; ks < num_k64; ++ks) {
    const int nks = ks + 1;
    const bool has_next = (nks < num_k64);
    if (has_next) {
      const size_t a_off = static_cast<size_t>(nks) * 8u;
      a_pf0 = (gr0 < m) ? __ldg(ap0 + a_off) : z4;
      if constexpr (BM == 64) {
        a_pf1 = ((gr0 + 32) < m)
                    ? __ldg(ap0 + static_cast<size_t>(32) * k_u4 + a_off)
                    : z4;
      }
      if (valid_b) {
        q_pf = __ldcs(c_base + static_cast<size_t>(nks) * 64u);
        sc_pf = __ldg(s_col + static_cast<size_t>(nks) * n);
      }
    }

#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int k8 = 0; k8 < 4; ++k8) {
        const uint4 bv0 = *reinterpret_cast<const uint4*>(
            &smem.tile.sB[h][br0][(k8 ^ sw_b) * 8]);
        const uint4 av0 = *reinterpret_cast<const uint4*>(
            &smem.tile.sA[h][a_r0][(k8 ^ sw_a0) * 8]);
        const uint4 av1 = *reinterpret_cast<const uint4*>(
            &smem.tile.sA[h][a_r0 + 8][(k8 ^ (sw_a0 ^ 2)) * 8]);
        if constexpr (BM == 64) {
          const uint4 bv1 = *reinterpret_cast<const uint4*>(
              &smem.tile.sB[h][br0 + 32][(k8 ^ sw_b) * 8]);
          FP16_MMA_8N8K4(c00, av0.x, av0.y, bv0.x, bv0.y);
          FP16_MMA_8N8K4(c01, av0.x, av0.y, bv1.x, bv1.y);
          FP16_MMA_8N8K4(c10, av1.x, av1.y, bv0.x, bv0.y);
          FP16_MMA_8N8K4(c11, av1.x, av1.y, bv1.x, bv1.y);
          FP16_MMA_8N8K4(c00, av0.z, av0.w, bv0.z, bv0.w);
          FP16_MMA_8N8K4(c01, av0.z, av0.w, bv1.z, bv1.w);
          FP16_MMA_8N8K4(c10, av1.z, av1.w, bv0.z, bv0.w);
          FP16_MMA_8N8K4(c11, av1.z, av1.w, bv1.z, bv1.w);
        } else {
          FP16_MMA_8N8K4(c00, av0.x, av0.y, bv0.x, bv0.y);
          FP16_MMA_8N8K4(c10, av1.x, av1.y, bv0.x, bv0.y);
          FP16_MMA_8N8K4(c00, av0.z, av0.w, bv0.z, bv0.w);
          FP16_MMA_8N8K4(c10, av1.z, av1.w, bv0.z, bv0.w);
        }
      }
    }

    if (has_next) {
      __syncthreads();
      *reinterpret_cast<uint4*>(
          &smem.tile.sA[kh_a][ar0][(k8_a ^ sw_a_st) * 8]) = a_pf0;
      if constexpr (BM == 64) {
        *reinterpret_cast<uint4*>(
            &smem.tile.sA[kh_a][ar0 + 32][(k8_a ^ sw_a_st) * 8]) = a_pf1;
      }
      qpn4_store_sb_tile(smem.tile.sB, kh, row_smem, sw_b_st, valid_b, q_pf,
                         sc_pf);
      __syncthreads();
    }
  }

  __syncthreads();
  const int quad = (lane >> 2) & 3;
  const int r_e_off = ((lane & 16) >> 2) + (lane & 1);
  const int col_in_32 = quad * 8 + (lane & 2);
  auto stage_h2 = [&](const float acc[8], int f_idx, int sm_c) {
    const int re = wm * 16 + f_idx * 8 + r_e_off;
    const int ro = re + 2;
    *reinterpret_cast<half2*>(&smem.sOut[re][sm_c + 0]) =
        __floats2half2_rn(acc[0] * alpha, acc[1] * alpha);
    *reinterpret_cast<half2*>(&smem.sOut[re][sm_c + 4]) =
        __floats2half2_rn(acc[4] * alpha, acc[5] * alpha);
    *reinterpret_cast<half2*>(&smem.sOut[ro][sm_c + 0]) =
        __floats2half2_rn(acc[2] * alpha, acc[3] * alpha);
    *reinterpret_cast<half2*>(&smem.sOut[ro][sm_c + 4]) =
        __floats2half2_rn(acc[6] * alpha, acc[7] * alpha);
  };
  if constexpr (BM == 32) {
    stage_h2(c00, 0, wn * 32 + col_in_32);
    stage_h2(c10, 1, wn * 32 + col_in_32);
  } else {
    stage_h2(c00, 0, wn * 64 + col_in_32);
    stage_h2(c01, 0, wn * 64 + 32 + col_in_32);
    stage_h2(c10, 1, wn * 64 + col_in_32);
    stage_h2(c11, 1, wn * 64 + 32 + col_in_32);
  }
  __syncthreads();

  uint4* const out_u4 = reinterpret_cast<uint4*>(out_fp16);
  const int n_u4 = n >> 3;
  const int base_col_u4 = tile128 * 16;
  const int valid_u4 =
      ((tile128 * 128 + 128) <= n) ? 16 : ((n - tile128 * 128) >> 3);
  for (int idx = tid; idx < BM * 16; idx += 256) {
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const int gr = m_base + r;
    if (gr < m && c8 < valid_u4) {
      out_u4[static_cast<size_t>(gr) * n_u4 + base_col_u4 + c8] =
          reinterpret_cast<const uint4*>(&smem.sOut[r][0])[c8];
    }
  }
}

OnecatStatus dispatch_gemm_int4_qpn4_sm70(const OnecatGemmInt8Qpn8Desc* desc,
                                          OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_gemm_int4_qpn4_sm70: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t m = desc->m;
  const int32_t k = desc->k;
  if (m < 0 || k <= 0 || (k % 64) != 0 || desc->num_outs != 1 ||
      desc->outputs == nullptr || desc->n_list == nullptr) {
    onecat::detail::set_last_error("onecat_gemm_int4_qpn4_sm70: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (m == 0) return ONECAT_OK;
  const int32_t n = desc->n_list[0];
  if (desc->a == nullptr || desc->codes == nullptr ||
      desc->scales_f16 == nullptr || desc->outputs[0] == nullptr || n <= 0 ||
      (n % 32) != 0) {
    onecat::detail::set_last_error("onecat_gemm_int4_qpn4_sm70: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_gemm_int4_qpn4_sm70");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const auto* cw = static_cast<const uint8_t*>(desc->codes);
  const auto* sc = static_cast<const half*>(desc->scales_f16);
  const auto* ah = static_cast<const half*>(desc->a);
  auto* out = static_cast<half*>(desc->outputs[0]);
  const bool aligned16 = (((reinterpret_cast<uintptr_t>(ah) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u));
  if (m <= 8 || !aligned16) {
    const unsigned int gx32 = static_cast<unsigned int>(n >> 5);
    for (int32_t m_off = 0; m_off < m; m_off += 8) {
      const int32_t bm = (m - m_off > 8) ? 8 : (m - m_off);
      gemm_int4_qpn4_direct_kernel<1, 1>
          <<<dim3(gx32, 1u, 1u), 256u, 0, cu_stream>>>(
              cw, sc, ah + static_cast<size_t>(m_off) * k,
              out + static_cast<size_t>(m_off) * n, n, bm, k, desc->alpha);
    }
  } else if (m <= 16) {
    const unsigned int gx64 = static_cast<unsigned int>(((n >> 5) + 1) >> 1);
    gemm_int4_qpn4_direct_kernel<2, 2>
        <<<dim3(gx64, 1u, 1u), 256u, 0, cu_stream>>>(cw, sc, ah, out, n, m, k,
                                                     desc->alpha);
  } else if (m <= 32) {
    const unsigned int gx128 = static_cast<unsigned int>((n + 127) >> 7);
    gemm_int4_qpn4_tiled_kernel<32>
        <<<dim3(gx128, 1u, 1u), 256u, 0, cu_stream>>>(cw, sc, ah, out, n, m, k,
                                                      desc->alpha);
  } else {
    const unsigned int gx128 = static_cast<unsigned int>((n + 127) >> 7);
    const unsigned int gy = static_cast<unsigned int>((m + 63) / 64);
    gemm_int4_qpn4_tiled_kernel<64>
        <<<dim3(gx128, gy, 1u), 256u, 0, cu_stream>>>(cw, sc, ah, out, n, m, k,
                                                      desc->alpha);
  }
  return check_kernel_launch("onecat_gemm_int4_qpn4_sm70");
}
