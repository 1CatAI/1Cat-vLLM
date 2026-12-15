// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Single-Pass M=9..64 K=2048 Signed-INT8 QPN8 Batch GEMM Kernels (SM70).
// Harvested from v1.6.1 csrc/sm70_turbomind/ops/fp8_qpn8_sm70.cu (#1751).
// Included inside fp8_qpn8_gemm.cu anonymous namespace.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.
#pragma once

// TileCols=16 (16 K-splits x 8 steps/warp, exact scale-at-epilogue precision)
// single-pass M=9..64 kernel (RowGroups = 2, 4, 6, 8 -> grid.y == 1 ALWAYS!).
template <int RowGroups, bool FusedBA, bool kSplitOut>
__global__ __launch_bounds__(256, RowGroups <= 2 ? 4 : (RowGroups <= 4 ? 3 : 2))
void int8_qpn8_tile16_k2048_mbatch_kernel(
    const uint8_t* __restrict__ codes, const half* __restrict__ group_scales,
    const half* __restrict__ input, half* __restrict__ output,
    SplitOutPod split_pod, const half* __restrict__ ba_weight,
    half* __restrict__ b_output, half* __restrict__ a_output, int ba_n, int n,
    int m, float alpha) {
  static_assert(RowGroups >= 2 && RowGroups <= 8,
                "RowGroups must be in [2, 8] (M <= 64)");
  constexpr int kK = 2048;
  alignas(16) __shared__ float partials[16][8][17];
  __shared__ float s_rg_sc[16][16];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int quad = (lane >> 2) & 3;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int qpn_ctas = n >> 4;

  if constexpr (FusedBA) {
    if (static_cast<int>(blockIdx.x) >= qpn_ctas) {
      const int ba_cta = static_cast<int>(blockIdx.x) - qpn_ctas;
      const int ba_col_base = ba_cta * 16;
      if (ba_col_base >= ba_n) return;
      const int split16 = warp * 2 + (quad >> 1);
      const int local_qp = quad & 1;
      const int group_begin = split16 * 8;
      const int ba_col = ba_col_base + local_qp * 8 + row;
      const bool ba_aligned =
          ((reinterpret_cast<uintptr_t>(ba_weight) & 15u) == 0u);
      const half* b_row_ptr =
          (ba_col < ba_n)
              ? (ba_weight + static_cast<size_t>(ba_col) * kK +
                 group_begin * 16)
              : nullptr;

      float ba_acc[RowGroups][8];
#pragma unroll
      for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
        for (int i = 0; i < 8; ++i) ba_acc[mg][i] = 0.0f;
      }

#pragma unroll 1
      for (int step = 0; step < 8; ++step) {
        uint4 bw0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 bw1 = make_uint4(0u, 0u, 0u, 0u);
        if (b_row_ptr != nullptr) {
          const half* bp = b_row_ptr + step * 16;
          if (ba_aligned) {
            bw0 = __ldg(reinterpret_cast<const uint4*>(bp));
            bw1 = __ldg(reinterpret_cast<const uint4*>(bp + 8));
          } else {
            half* b0h = reinterpret_cast<half*>(&bw0);
            half* b1h = reinterpret_cast<half*>(&bw1);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              b0h[j] = __ldg(bp + j);
              b1h[j] = __ldg(bp + 8 + j);
            }
          }
        }
#pragma unroll
        for (int mg = 0; mg < RowGroups; ++mg) {
          const int r_glob = mg * 8 + row;
          uint4 in01 = make_uint4(0u, 0u, 0u, 0u);
          uint4 in23 = make_uint4(0u, 0u, 0u, 0u);
          if (r_glob < m) {
            const half* xp = input + static_cast<size_t>(r_glob) * kK +
                             (group_begin + step) * 16;
            in01 = __ldg(reinterpret_cast<const uint4*>(xp));
            in23 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
          }
          FP16_MMA_8N8K4(ba_acc[mg], in01.x, in01.y, bw0.x, bw0.y);
          FP16_MMA_8N8K4(ba_acc[mg], in01.z, in01.w, bw0.z, bw0.w);
          FP16_MMA_8N8K4(ba_acc[mg], in23.x, in23.y, bw1.x, bw1.y);
          FP16_MMA_8N8K4(ba_acc[mg], in23.z, in23.w, bw1.z, bw1.w);
        }
      }

      const int half_ba = ba_n >> 1;
#pragma unroll
      for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int out_r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
          const int out_c =
              local_qp * 8 +
              ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
          partials[split16][out_r][out_c] = ba_acc[mg][i];
        }
        __syncthreads();
        if (tid < 128) {
          const int r_loc = tid >> 4;
          const int c_loc = tid & 15;
          const int out_row = mg * 8 + r_loc;
          const int out_col = ba_col_base + c_loc;
          if (out_row < m && out_col < ba_n) {
            float sum = 0.0f;
#pragma unroll
            for (int s = 0; s < 16; ++s) sum += partials[s][r_loc][c_loc];
            const half val = __float2half_rn(sum * alpha);
            if (a_output == nullptr) {
              b_output[static_cast<size_t>(out_row) * ba_n + out_col] = val;
            } else if (out_col < half_ba) {
              b_output[static_cast<size_t>(out_row) * half_ba + out_col] = val;
            } else {
              a_output[static_cast<size_t>(out_row) * half_ba +
                       (out_col - half_ba)] = val;
            }
          }
        }
        if (mg + 1 < RowGroups) __syncthreads();
      }
      return;
    }
  }

  const int tile32 = static_cast<int>(blockIdx.x) >> 1;
  const int half_out = static_cast<int>(blockIdx.x) & 1;
  const int split = warp * 2 + (quad >> 1);
  const int local_qp = quad & 1;
  const int qp_code = half_out * 2 + local_qp;
  const int lane_code = (qp_code << 2) | (lane & 3) | (lane & 16);
  const int group_begin = split * 8;
  const uint4* cp =
      reinterpret_cast<const uint4*>(codes) +
      (static_cast<size_t>(tile32) * 128 + group_begin) * 32 + lane_code;

  const int col_base = tile32 * 32 + half_out * 16;
  const int sc_col = local_qp * 8 + row;
  s_rg_sc[split][sc_col] = __half2float(
      __ldg(group_scales + static_cast<size_t>(split) * n + col_base + sc_col));

  float accum[RowGroups][8];
#pragma unroll
  for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
    for (int i = 0; i < 8; ++i) accum[mg][i] = 0.0f;
  }

#pragma unroll 1
  for (int step = 0; step < 8; ++step) {
    const uint4 cur_p = __ldcs(cp + step * 32);
    unsigned b0, b1, b2, b3, b4, b5, b6, b7;
    int8x8_to_u32x4_fast(make_uint2(cur_p.x, cur_p.y), b0, b1, b2, b3);
    int8x8_to_u32x4_fast(make_uint2(cur_p.z, cur_p.w), b4, b5, b6, b7);
    const int k_off = (group_begin + step) * 16;

#pragma unroll
    for (int mg = 0; mg < RowGroups; ++mg) {
      const int r_glob = mg * 8 + row;
      const int r_clamped = (r_glob < m) ? r_glob : (m - 1);
      const half* xp = input + static_cast<size_t>(r_clamped) * kK + k_off;
      const uint4 in01 = __ldg(reinterpret_cast<const uint4*>(xp));
      const uint4 in23 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
      FP16_MMA_8N8K4(accum[mg], in01.x, in01.y, b0, b1);
      FP16_MMA_8N8K4(accum[mg], in01.z, in01.w, b2, b3);
      FP16_MMA_8N8K4(accum[mg], in23.x, in23.y, b4, b5);
      FP16_MMA_8N8K4(accum[mg], in23.z, in23.w, b6, b7);
    }
  }

#pragma unroll
  for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int out_r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
      const int out_c =
          local_qp * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      partials[split][out_r][out_c] = accum[mg][i];
    }
    __syncthreads();
    if (tid < 128) {
      const int r_loc = tid >> 4;
      const int c_loc = tid & 15;
      const int out_row = mg * 8 + r_loc;
      if (out_row < m) {
        float val = 0.0f;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
          val = fmaf(partials[s][r_loc][c_loc], s_rg_sc[s][c_loc], val);
        }
        qpn8_store_elem<kSplitOut>(output, split_pod, out_row, col_base + c_loc,
                                   n, val, alpha);
      }
    }
    if (mg + 1 < RowGroups) __syncthreads();
  }
}

// TileCols=32 (8 K-splits x 16 steps/warp) single-pass M=9..64 kernel.
// Eliminates 2nd wave tail on GDN FusedBA N=3072 at M > 32 (97 CTAs vs 193)
// and handles unaligned activations / wide N > 8192 cleanly with lmem == 0.
template <int RowGroups, bool FusedBA, bool kSplitOut>
__global__ __launch_bounds__(256, RowGroups <= 2 ? 4 : (RowGroups <= 4 ? 3 : 2))
void int8_qpn8_tile32_k2048_mbatch_kernel(
    const uint8_t* __restrict__ codes, const half* __restrict__ group_scales,
    const half* __restrict__ input, half* __restrict__ output,
    SplitOutPod split_pod, const half* __restrict__ ba_weight,
    half* __restrict__ b_output, half* __restrict__ a_output, int ba_n, int n,
    int m, float alpha) {
  static_assert(RowGroups >= 2 && RowGroups <= 8,
                "RowGroups must be in [2, 8] (M <= 64)");
  constexpr int kK = 2048;
  alignas(16) __shared__ float partials[8][8][33];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int quad = (lane >> 2) & 3;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int qpn_ctas = n >> 5;
  const bool in_aligned = ((reinterpret_cast<uintptr_t>(input) & 15u) == 0u);

  if constexpr (FusedBA) {
    if (static_cast<int>(blockIdx.x) >= qpn_ctas) {
      const int ba_cta = static_cast<int>(blockIdx.x) - qpn_ctas;
      const int ba_col_base = ba_cta * 16;
      if (ba_col_base >= ba_n) return;
      const int half_split = quad >> 1;
      const int local_qp = quad & 1;
      const int split16 = warp * 2 + half_split;
      const int group_begin = split16 * 8;
      const int ba_col = ba_col_base + local_qp * 8 + row;
      const bool ba_aligned =
          ((reinterpret_cast<uintptr_t>(ba_weight) & 15u) == 0u);
      const half* b_row_ptr =
          (ba_col < ba_n)
              ? (ba_weight + static_cast<size_t>(ba_col) * kK +
                 group_begin * 16)
              : nullptr;

      float ba_acc[RowGroups][8];
#pragma unroll
      for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
        for (int i = 0; i < 8; ++i) ba_acc[mg][i] = 0.0f;
      }

#pragma unroll 1
      for (int step = 0; step < 8; ++step) {
        uint4 bw0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 bw1 = make_uint4(0u, 0u, 0u, 0u);
        if (b_row_ptr != nullptr) {
          const half* bp = b_row_ptr + step * 16;
          if (ba_aligned) {
            bw0 = __ldg(reinterpret_cast<const uint4*>(bp));
            bw1 = __ldg(reinterpret_cast<const uint4*>(bp + 8));
          } else {
            half* b0h = reinterpret_cast<half*>(&bw0);
            half* b1h = reinterpret_cast<half*>(&bw1);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              b0h[j] = __ldg(bp + j);
              b1h[j] = __ldg(bp + 8 + j);
            }
          }
        }
#pragma unroll
        for (int mg = 0; mg < RowGroups; ++mg) {
          const int r_glob = mg * 8 + row;
          uint4 in01 = make_uint4(0u, 0u, 0u, 0u);
          uint4 in23 = make_uint4(0u, 0u, 0u, 0u);
          if (r_glob < m) {
            const half* xp = input + static_cast<size_t>(r_glob) * kK +
                             (group_begin + step) * 16;
            if (in_aligned) {
              in01 = __ldg(reinterpret_cast<const uint4*>(xp));
              in23 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
            } else {
              half* a0h = reinterpret_cast<half*>(&in01);
              half* a1h = reinterpret_cast<half*>(&in23);
#pragma unroll
              for (int j = 0; j < 8; ++j) {
                a0h[j] = __ldg(xp + j);
                a1h[j] = __ldg(xp + 8 + j);
              }
            }
          }
          FP16_MMA_8N8K4(ba_acc[mg], in01.x, in01.y, bw0.x, bw0.y);
          FP16_MMA_8N8K4(ba_acc[mg], in01.z, in01.w, bw0.z, bw0.w);
          FP16_MMA_8N8K4(ba_acc[mg], in23.x, in23.y, bw1.x, bw1.y);
          FP16_MMA_8N8K4(ba_acc[mg], in23.z, in23.w, bw1.z, bw1.w);
        }
      }

      const int half_ba = ba_n >> 1;
#pragma unroll
      for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int out_r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
          const int out_c =
              local_qp * 8 +
              ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
          partials[warp][out_r][half_split * 16 + out_c] = ba_acc[mg][i];
        }
        __syncthreads();
        if (tid < 128) {
          const int r_loc = tid >> 4;
          const int c_loc = tid & 15;
          const int out_row = mg * 8 + r_loc;
          const int out_col = ba_col_base + c_loc;
          if (out_row < m && out_col < ba_n) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
              sum += partials[w][r_loc][c_loc] + partials[w][r_loc][16 + c_loc];
            }
            const half val = __float2half_rn(sum * alpha);
            if (a_output == nullptr) {
              b_output[static_cast<size_t>(out_row) * ba_n + out_col] = val;
            } else if (out_col < half_ba) {
              b_output[static_cast<size_t>(out_row) * half_ba + out_col] = val;
            } else {
              a_output[static_cast<size_t>(out_row) * half_ba +
                       (out_col - half_ba)] = val;
            }
          }
        }
        if (mg + 1 < RowGroups) __syncthreads();
      }
      return;
    }
  }

  const int tile32 = static_cast<int>(blockIdx.x);
  const int col_base = tile32 * 32;
  const int col_in_tile = quad * 8 + row;
  const uint4* code_base =
      reinterpret_cast<const uint4*>(codes) +
      static_cast<size_t>(tile32) * 128 * 32 + lane;
  const half* scale_col_ptr = group_scales + col_base + col_in_tile;

  float accum[RowGroups][8];
#pragma unroll
  for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
    for (int i = 0; i < 8; ++i) accum[mg][i] = 0.0f;
  }

#pragma unroll 1
  for (int sub_sg = 0; sub_sg < 2; ++sub_sg) {
    const int sg = warp * 2 + sub_sg;
    const int group_begin = sg * 8;
    const half sh = __ldg(scale_col_ptr + static_cast<size_t>(sg) * n);
    const half2 scale2 = __halves2half2(sh, sh);
    const uint4* cp = code_base + static_cast<size_t>(group_begin) * 32;
    uint4 cur_p = __ldcs(cp);

#pragma unroll 1
    for (int step = 0; step < 8; ++step) {
      uint4 nxt_p = make_uint4(0u, 0u, 0u, 0u);
      if (step + 1 < 8) nxt_p = __ldcs(cp + (step + 1) * 32);
      const uint4 w01 =
          int8x8_scaled_to_u4_fast(make_uint2(cur_p.x, cur_p.y), scale2);
      const uint4 w23 =
          int8x8_scaled_to_u4_fast(make_uint2(cur_p.z, cur_p.w), scale2);
      const int k_off = (group_begin + step) * 16;

#pragma unroll
      for (int mg = 0; mg < RowGroups; ++mg) {
        const int r_glob = mg * 8 + row;
        uint4 in01 = make_uint4(0u, 0u, 0u, 0u);
        uint4 in23 = make_uint4(0u, 0u, 0u, 0u);
        if (r_glob < m) {
          const half* xp = input + static_cast<size_t>(r_glob) * kK + k_off;
          if (in_aligned) {
            in01 = __ldg(reinterpret_cast<const uint4*>(xp));
            in23 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
          } else {
            half* a0h = reinterpret_cast<half*>(&in01);
            half* a1h = reinterpret_cast<half*>(&in23);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              a0h[j] = __ldg(xp + j);
              a1h[j] = __ldg(xp + 8 + j);
            }
          }
        }
        FP16_MMA_8N8K4(accum[mg], in01.x, in01.y, w01.x, w01.y);
        FP16_MMA_8N8K4(accum[mg], in01.z, in01.w, w01.z, w01.w);
        FP16_MMA_8N8K4(accum[mg], in23.x, in23.y, w23.x, w23.y);
        FP16_MMA_8N8K4(accum[mg], in23.z, in23.w, w23.z, w23.w);
      }
      cur_p = nxt_p;
    }
  }

  const int r_loc = tid >> 5;
  const int c_loc = tid & 31;
#pragma unroll
  for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int out_r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
      const int out_c =
          quad * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      partials[warp][out_r][out_c] = accum[mg][i];
    }
    __syncthreads();
    const int out_row = mg * 8 + r_loc;
    if (out_row < m) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) sum += partials[w][r_loc][c_loc];
      qpn8_store_elem<kSplitOut>(output, split_pod, out_row, col_base + c_loc,
                                 n, sum, alpha);
    }
    if (mg + 1 < RowGroups) __syncthreads();
  }
}

template <int RowGroups>
OnecatStatus dispatch_qpn8_k2048_mbatch_rg(
    bool use_tile16, unsigned int gx, const uint8_t* cw, const half* sc,
    const half* ah, half* out0, const SplitOutPod& pod, const half* baw,
    half* bo, half* ao, int32_t ba_n, int32_t total_n, int32_t m, float alpha,
    bool fused_ba, bool split_out, cudaStream_t stream) {
  if (use_tile16) {
    if (fused_ba && split_out) {
      int8_qpn8_tile16_k2048_mbatch_kernel<RowGroups, true, true>
          <<<gx, 256u, 0, stream>>>(cw, sc, ah, out0, pod, baw, bo, ao, ba_n,
                                    total_n, m, alpha);
    } else if (fused_ba) {
      int8_qpn8_tile16_k2048_mbatch_kernel<RowGroups, true, false>
          <<<gx, 256u, 0, stream>>>(cw, sc, ah, out0, pod, baw, bo, ao, ba_n,
                                    total_n, m, alpha);
    } else if (split_out) {
      int8_qpn8_tile16_k2048_mbatch_kernel<RowGroups, false, true>
          <<<gx, 256u, 0, stream>>>(cw, sc, ah, out0, pod, baw, bo, ao, ba_n,
                                    total_n, m, alpha);
    } else {
      int8_qpn8_tile16_k2048_mbatch_kernel<RowGroups, false, false>
          <<<gx, 256u, 0, stream>>>(cw, sc, ah, out0, pod, baw, bo, ao, ba_n,
                                    total_n, m, alpha);
    }
    return check_kernel_launch("int8_qpn8_tile16_k2048_mbatch_kernel");
  }
  if (fused_ba && split_out) {
    int8_qpn8_tile32_k2048_mbatch_kernel<RowGroups, true, true>
        <<<gx, 256u, 0, stream>>>(cw, sc, ah, out0, pod, baw, bo, ao, ba_n,
                                  total_n, m, alpha);
  } else if (fused_ba) {
    int8_qpn8_tile32_k2048_mbatch_kernel<RowGroups, true, false>
        <<<gx, 256u, 0, stream>>>(cw, sc, ah, out0, pod, baw, bo, ao, ba_n,
                                  total_n, m, alpha);
  } else if (split_out) {
    int8_qpn8_tile32_k2048_mbatch_kernel<RowGroups, false, true>
        <<<gx, 256u, 0, stream>>>(cw, sc, ah, out0, pod, baw, bo, ao, ba_n,
                                  total_n, m, alpha);
  } else {
    int8_qpn8_tile32_k2048_mbatch_kernel<RowGroups, false, false>
        <<<gx, 256u, 0, stream>>>(cw, sc, ah, out0, pod, baw, bo, ao, ba_n,
                                  total_n, m, alpha);
  }
  return check_kernel_launch("int8_qpn8_tile32_k2048_mbatch_kernel");
}

OnecatStatus launch_int8_qpn8_k2048_mbatch(
    const uint8_t* cw, const half* sc, const half* ah, half* out0,
    const SplitOutPod& pod, const half* baw, half* bo, half* ao, int32_t ba_n,
    int32_t total_n, int32_t m, float alpha, bool fused_ba, bool split_out,
    cudaStream_t stream) {
  const unsigned int ba_ctas =
      fused_ba ? static_cast<unsigned int>((ba_n + 15) >> 4) : 0u;
  const unsigned int qpn16_ctas = static_cast<unsigned int>(total_n >> 4);
  const bool in_aligned = ((reinterpret_cast<uintptr_t>(ah) & 15u) == 0u);
  const bool avoid_ba_wave2 =
      fused_ba && (m > 32) && ((qpn16_ctas + ba_ctas) > 160u);
  const bool use_tile16 =
      in_aligned && !avoid_ba_wave2 && (total_n <= 8192 || m <= 48);
  const unsigned int gx =
      (use_tile16 ? qpn16_ctas : static_cast<unsigned int>(total_n >> 5)) +
      ba_ctas;
  if (m <= 16) {
    return dispatch_qpn8_k2048_mbatch_rg<2>(use_tile16, gx, cw, sc, ah, out0,
                                            pod, baw, bo, ao, ba_n, total_n, m,
                                            alpha, fused_ba, split_out, stream);
  }
  if (m <= 32) {
    return dispatch_qpn8_k2048_mbatch_rg<4>(use_tile16, gx, cw, sc, ah, out0,
                                            pod, baw, bo, ao, ba_n, total_n, m,
                                            alpha, fused_ba, split_out, stream);
  }
  if (m <= 48) {
    return dispatch_qpn8_k2048_mbatch_rg<6>(use_tile16, gx, cw, sc, ah, out0,
                                            pod, baw, bo, ao, ba_n, total_n, m,
                                            alpha, fused_ba, split_out, stream);
  }
  return dispatch_qpn8_k2048_mbatch_rg<8>(use_tile16, gx, cw, sc, ah, out0, pod,
                                          baw, bo, ao, ba_n, total_n, m, alpha,
                                          fused_ba, split_out, stream);
}
