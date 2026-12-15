// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.1.0 — Zero-workspace generic runtime-dimension fallback kernel
// for Skinny FP8 QPN8 MoE W2+Shared Fused (SM70, lmem == 0).
// Included inside skinny_moe_qpn8_w2.cu anonymous namespace.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.
#pragma once

__global__ __launch_bounds__(256, 4) void skinny_moe_fp8_w2_fused_generic_kernel(
    const uint8_t* __restrict__ w2_qcodes,
    const half* __restrict__ w2_scales_f16,
    const half* __restrict__ inter_slots, const float* __restrict__ topk_weights,
    const int* __restrict__ perm, const int* __restrict__ gids,
    const int* __restrict__ goff, const half* __restrict__ hidden_x,
    const half* __restrict__ shared_act, const half* __restrict__ shared_down_w,
    const half* __restrict__ shared_gate_w, half* __restrict__ output,
    int num_tokens, int hidden_size, int inter_size, int top_k,
    int max_groups) {
  __shared__ float s_red[8];
  __shared__ float s_gate_val;
  __shared__ int s_slot_e[32];

  const int tok = static_cast<int>(blockIdx.x);
  const int tile = static_cast<int>(blockIdx.y);
  if (tok >= num_tokens) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int total_slots = num_tokens * top_k;

  // 1. Compute shared expert gate scalar for this token.
  {
    const half* x_row = hidden_x + static_cast<size_t>(tok) * hidden_size;
    float gsum = 0.0f;
    for (int d = tid; d < hidden_size; d += 256) {
      gsum = fmaf(__half2float(__ldg(x_row + d)),
                  __half2float(__ldg(shared_gate_w + d)), gsum);
    }
    const float tot = onecat::sm70::block_reduce_sum<8>(gsum, s_red);
    if (tid == 0) {
      const float rounded = __half2float(__float2half_rn(tot));
      s_gate_val = __half2float(
          __float2half_rn(__fdividef(1.0f, 1.0f + __expf(-rounded))));
    }
  }

  // 2. Recover expert ID for each of this token's top_k slots from (perm, gids, goff).
  if (tid < top_k && tid < 32) {
    s_slot_e[tid] = -1;
  }
  __syncthreads();

  const int tok_slot_beg = tok * top_k;
  const int tok_slot_end = tok_slot_beg + top_k;
  if (max_groups > 0) {
    for (int p = tid; p < total_slots; p += 256) {
      const int sl = __ldg(perm + p);
      if (sl >= tok_slot_beg && sl < tok_slot_end) {
        // Binary search grp in [0, max_groups) such that goff[grp] <= p < goff[grp+1].
        int lo = 0;
        int hi = max_groups - 1;
        while (lo < hi) {
          const int mid = lo + ((hi - lo + 1) >> 1);
          if (__ldg(goff + mid) <= p) {
            lo = mid;
          } else {
            hi = mid - 1;
          }
        }
        const int k_idx = sl - tok_slot_beg;
        if (k_idx >= 0 && k_idx < 32 && lo < max_groups &&
            p >= __ldg(goff + lo) && p < __ldg(goff + lo + 1)) {
          s_slot_e[k_idx] = __ldg(gids + lo);
        }
      }
    }
  }
  __syncthreads();

  // 3. Each of 8 warps computes 4 output columns in this 32-column tile.
  const int n_tiles = hidden_size >> 5;
  const int groups_k16 = inter_size >> 4;
  const int kb_total = (inter_size + 127) >> 7;
  const int nb_total = (hidden_size + 127) >> 7;
  const int nb_idx = (tile * 32) >> 7;
  const uint4* q4 = reinterpret_cast<const uint4*>(w2_qcodes);
  const float gate = s_gate_val;
  const half* sh_act_row = shared_act + static_cast<size_t>(tok) * inter_size;

  for (int sub = 0; sub < 4; ++sub) {
    const int col_in_tile = warp * 4 + sub;
    const int gcol = tile * 32 + col_in_tile;
    const int q_lane =
        (col_in_tile & 3) | (((col_in_tile >> 3) & 3) << 2) |
        (((col_in_tile >> 2) & 1) << 4);

    // Shared expert dot product (32 lanes stride across inter_size).
    const half* sh_w_row =
        shared_down_w + static_cast<size_t>(gcol) * inter_size;
    float sh_dot = 0.0f;
    for (int k = lane; k < inter_size; k += 32) {
      sh_dot = fmaf(__half2float(__ldg(sh_act_row + k)),
                    __half2float(__ldg(sh_w_row + k)), sh_dot);
    }
    sh_dot = onecat::sm70::warp_reduce_sum(sh_dot);
    float acc = __half2float(__float2half_rn(sh_dot)) * gate;

    // Routed experts contribution.
    for (int k_idx = 0; k_idx < top_k; ++k_idx) {
      const int e = (k_idx < 32) ? s_slot_e[k_idx] : -1;
      if (e < 0) continue;
      const float tw = __ldg(topk_weights + tok_slot_beg + k_idx);
      const half* act_row =
          inter_slots + static_cast<size_t>(tok_slot_beg + k_idx) * inter_size;
      const size_t sc_row_off =
          (static_cast<size_t>(e) * nb_total + nb_idx) * kb_total;
      const uint4* tile_q =
          q4 + (static_cast<size_t>(e) * n_tiles + tile) * groups_k16 * 32u +
          q_lane;

      float edot = 0.0f;
      for (int g = lane; g < groups_k16; g += 32) {
        const float sc = __half2float(__ldg(w2_scales_f16 + sc_row_off + (g >> 3)));
        const uint4 qp = __ldcs(tile_q + static_cast<size_t>(g) * 32u);
        half2 bw0[4], bw1[4];
        fp8x8_to_half2x4(make_uint2(qp.x, qp.y), bw0);
        fp8x8_to_half2x4(make_uint2(qp.z, qp.w), bw1);
        const half* a_ptr = act_row + g * 16;
        float gdot = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 wf0 = __half22float2(bw0[j]);
          const float2 wf1 = __half22float2(bw1[j]);
          gdot = fmaf(__half2float(__ldg(a_ptr + j * 2 + 0)), wf0.x, gdot);
          gdot = fmaf(__half2float(__ldg(a_ptr + j * 2 + 1)), wf0.y, gdot);
          gdot = fmaf(__half2float(__ldg(a_ptr + 8 + j * 2 + 0)), wf1.x, gdot);
          gdot = fmaf(__half2float(__ldg(a_ptr + 8 + j * 2 + 1)), wf1.y, gdot);
        }
        edot = fmaf(gdot, sc, edot);
      }
      edot = onecat::sm70::warp_reduce_sum(edot);
      acc = fmaf(__half2float(__float2half_rn(edot)), tw, acc);
    }

    if (lane == 0) {
      output[static_cast<size_t>(tok) * hidden_size + gcol] =
          __float2half_rn(acc);
    }
  }
}
