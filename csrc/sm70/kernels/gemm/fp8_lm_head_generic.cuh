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
    if (tile32 + kQpn8LmGridX < n_tiles32) {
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

  for (int tile32 = bid; tile32 < n_tiles32; tile32 += gx) {
    const int col_base = tile32 * 32;
    const int c0_loc = quad * 8 + (((lane >> 1) & 1) << 1);

    float tot[RowGroups][8];
#pragma unroll
    for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
      for (int i = 0; i < 8; ++i) tot[mg][i] = 0.0f;
    }

#pragma unroll 1
    for (int kb64 = warp; kb64 < num_kb64; kb64 += 8) {
      const float sc_lane = __half2float(
          __ldg(group_scales + static_cast<size_t>(kb64) * n + col_base + lane));
      const uint4* cp_kb =
          reinterpret_cast<const uint4*>(codes) +
          (static_cast<size_t>(tile32) * groups_k32 + kb64 * 2) * 32 + lane;

      float sub[RowGroups][8];
#pragma unroll
      for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sub[mg][i] = 0.0f;
      }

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
          const unsigned* b = reinterpret_cast<const unsigned*>(bw);
#pragma unroll
          for (int mg = 0; mg < RowGroups; ++mg) {
            const int r_glob = row_tile_base + mg * 8 + row;
            const int r_eff = (r_glob < m) ? r_glob : safe_row;
            const half* xp = input + static_cast<size_t>(r_eff) * k + k_base;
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
  } else if (tid < RowGroups * 8) {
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

template <bool kTop4>
__global__ __launch_bounds__(256, 4) void lm_head_certify_generic_stage2_kernel(
    const half* __restrict__ input, const half* __restrict__ fp16_weight,
    float* __restrict__ out_vals, int32_t* __restrict__ out_ids, int m, int n,
    int k, int vocab_offset) {
  __shared__ float s_wv[8];
  __shared__ int32_t s_wi[8];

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

  const uint4* x_u4 =
      reinterpret_cast<const uint4*>(input + static_cast<size_t>(row) * k);
  const int k_u4 = k >> 3;
  const int num_passes = kTop4 ? 2 : 1;
#pragma unroll 1
  for (int pass = 0; pass < num_passes; ++pass) {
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
    finalize_cand(ok0, dot0, mi0);
    finalize_cand(ok1, dot1, mi1);
    finalize_cand(ok2, dot2, mi2);
    finalize_cand(ok3, dot3, mi3);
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
