// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Parallel 3-Stage Exact-FP16 Certification for QPN4 LM Head
// (K in {2048, 2560}, top_k == 1 -> keep=64 exact parity; top_k > 1 -> global
// top-128/rank = 512 globally FP16-certified candidates across TP4).
// STRICT HYGIENE: Zero Torch/ATen/Python/env. lmem == 0B.
#pragma once

__device__ int32_t g_qpn4_cert_id[kQpnLmMaxM][128];
__device__ float g_qpn4_cert_val[kQpnLmMaxM][128];

__device__ __forceinline__ bool qpn4_cand_better(float va, int32_t ia,
                                                 float vb, int32_t ib) {
  return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ void qpn4_warp_bitonic32(
    float& v, int32_t& id, bool want_desc, int lane, int start_j) {
#pragma unroll
  for (int j = start_j; j > 0; j >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, j);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, id, j);
    const bool pick_better = (((lane & j) != 0) != want_desc);
    if (pick_better ? qpn4_cand_better(ov, oi, v, id)
                    : qpn4_cand_better(v, id, ov, oi)) {
      v = ov;
      id = oi;
    }
  }
}

__device__ __forceinline__ void qpn4_load_stage1_flat(int row, int idx,
                                                      float& vo, int32_t& io) {
  const int cta = idx >> 2;
  const int slot = idx & 3;
  if (slot == 0) {
    vo = g_qpn8_lm_part_val[cta][row];
    io = g_qpn8_lm_part_id[cta][row];
  } else if (slot == 1) {
    vo = g_qpn8_lm_part_val2[cta][row];
    io = g_qpn8_lm_part_id2[cta][row];
  } else if (slot == 2) {
    vo = g_qpn4_lm_part_val3[cta][row];
    io = g_qpn4_lm_part_id3[cta][row];
  } else {
    vo = g_qpn4_lm_part_val4[cta][row];
    io = g_qpn4_lm_part_id4[cta][row];
  }
}

// Stage 2a (top_k == 1): 8 warps pick exact top-8/warp = 64 candidates/row
// (bit-identical candidate set to legacy serial certify, zero barriers).
__global__ __launch_bounds__(256, 4) void qpn4_pick_cands_top64_kernel(int m) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= m) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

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
  float v4;
  int32_t id4;
  qpn4_load_stage1_flat(row, (b_ex << 2) | (lane & 3), v4, id4);

  for (int c = 0; c < 8; ++c) {
    float mv = v0;
    int32_t mi = id0;
    if (qpn4_cand_better(v1, id1, mv, mi)) { mv = v1; mi = id1; }
    if (qpn4_cand_better(v2, id2, mv, mi)) { mv = v2; mi = id2; }
    if (qpn4_cand_better(v3, id3, mv, mi)) { mv = v3; mi = id3; }
    if (qpn4_cand_better(v4, id4, mv, mi)) { mv = v4; mi = id4; }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, mv, mask);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, mi, mask);
      if (qpn4_cand_better(ov, oi, mv, mi)) { mv = ov; mi = oi; }
    }
    if (lane == 0) g_qpn4_cert_id[row][warp * 8 + c] = mi;
    if (id0 == mi) v0 = -3.402823466e+38f;
    if (id1 == mi) v1 = -3.402823466e+38f;
    if (id2 == mi) v2 = -3.402823466e+38f;
    if (id3 == mi) v3 = -3.402823466e+38f;
    if (id4 == mi) v4 = -3.402823466e+38f;
  }
}

// Stage 2a (top_k > 1): Global top-128 selection over all 1,280 QPN4 candidates
// via range-mapped 256-bin histogram (0.125 logit resolution, safe warp fallback).
__global__ __launch_bounds__(256, 4) void qpn4_select_global_top128_kernel(
    int m) {
  constexpr uint32_t kKeep = 128u;
  constexpr float kNegInf = -3.402823466e+38f;
  __shared__ uint32_t s_hist[256];
  __shared__ uint32_t s_wsum[8];
  __shared__ float s_wmax[8];
  __shared__ float s_vmax;
  __shared__ uint32_t s_b_thr, s_gt_cnt, s_tie_tot, s_gt_wr, s_tie_wr;
  __shared__ float s_tv[256];
  __shared__ int32_t s_ti[256];

  const int row = static_cast<int>(blockIdx.x);
  if (row >= m) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  s_hist[tid] = 0u;
  if (tid == 0) {
    s_b_thr = 0u; s_gt_cnt = 0u; s_tie_tot = 0u; s_gt_wr = 0u; s_tie_wr = 0u;
  }

  float v0, v1, v2, v3, v4;
  int32_t i0, i1, i2, i3, i4;
  qpn4_load_stage1_flat(row, tid + 0, v0, i0);
  qpn4_load_stage1_flat(row, tid + 256, v1, i1);
  qpn4_load_stage1_flat(row, tid + 512, v2, i2);
  qpn4_load_stage1_flat(row, tid + 768, v3, i3);
  qpn4_load_stage1_flat(row, tid + 1024, v4, i4);

  float mx = fmaxf(fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)), v4);
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, mask));
  }
  if (lane == 0) s_wmax[warp] = mx;
  __syncthreads();
  if (warp == 0) {
    float bm = (lane < 8) ? s_wmax[lane] : kNegInf;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
      bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, mask));
    }
    if (lane == 0) s_vmax = bm;
  }
  __syncthreads();

  const float lo = s_vmax - 31.875f;
  auto hist_item = [&](float vo, uint32_t& bo) {
    uint32_t b = 0u;
    if (isfinite(vo) && vo > lo) {
      const int bi = 1 + __float2int_rd((vo - lo) * 8.0f);
      b = (bi >= 255) ? 255u : ((bi <= 1) ? 1u : static_cast<uint32_t>(bi));
    }
    bo = b;
    const uint32_t m_eq = __match_any_sync(0xffffffffu, bo);
    if (lane == (__ffs(m_eq) - 1)) atomicAdd(&s_hist[bo], __popc(m_eq));
  };
  uint32_t b0, b1, b2, b3, b4;
  hist_item(v0, b0);
  hist_item(v1, b1);
  hist_item(v2, b2);
  hist_item(v3, b3);
  hist_item(v4, b4);
  __syncthreads();

  const uint32_t bin_id = static_cast<uint32_t>(255 - tid);
  const uint32_t my_c = s_hist[bin_id];
  uint32_t ws = my_c;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t pv = __shfl_up_sync(0xffffffffu, ws, off);
    if (lane >= off) ws += pv;
  }
  if (lane == 31) s_wsum[warp] = ws;
  __syncthreads();
  uint32_t wbase = 0u;
#pragma unroll
  for (int w = 0; w < 8; ++w) if (w < warp) wbase += s_wsum[w];
  const uint32_t inc = wbase + ws, exc = inc - my_c;
  if (my_c > 0u && exc < kKeep && inc >= kKeep) {
    s_b_thr = bin_id;
    s_gt_cnt = exc;
    s_tie_tot = my_c;
  }
  __syncthreads();

  const uint32_t b_thr = s_b_thr;
  const uint32_t gt_cnt = s_gt_cnt;
  const uint32_t tie_tot = s_tie_tot;
  const uint32_t rem = kKeep - gt_cnt;
  if (tie_tot <= 256u && gt_cnt + tie_tot >= kKeep) {
    const bool accept_eq = (rem == tie_tot);
    auto emit_item = [&](float vv, int32_t ii, uint32_t bb) {
      const bool is_gt = accept_eq ? (bb >= b_thr) : (bb > b_thr);
      const bool is_eq = !accept_eq && (bb == b_thr);
      const uint32_t gm = __ballot_sync(0xffffffffu, is_gt);
      if (is_gt) {
        const int ldr = __ffs(gm) - 1;
        uint32_t base = 0u;
        if (lane == ldr) base = atomicAdd(&s_gt_wr, static_cast<uint32_t>(__popc(gm)));
        base = __shfl_sync(gm, base, ldr);
        const uint32_t pos = base + static_cast<uint32_t>(__popc(gm & ((1u << lane) - 1u)));
        if (pos < kKeep) g_qpn4_cert_id[row][pos] = ii;
      }
      if (!accept_eq) {
        const uint32_t tm = __ballot_sync(0xffffffffu, is_eq);
        if (is_eq) {
          const int ldr = __ffs(tm) - 1;
          uint32_t base = 0u;
          if (lane == ldr) base = atomicAdd(&s_tie_wr, static_cast<uint32_t>(__popc(tm)));
          base = __shfl_sync(tm, base, ldr);
          const uint32_t tp = base + static_cast<uint32_t>(__popc(tm & ((1u << lane) - 1u)));
          if (tp < 256u) { s_tv[tp] = vv; s_ti[tp] = ii; }
        }
      }
    };
    emit_item(v0, i0, b0);
    emit_item(v1, i1, b1);
    emit_item(v2, i2, b2);
    emit_item(v3, i3, b3);
    emit_item(v4, i4, b4);
    __syncthreads();
    if (!accept_eq && rem > 0u) {
      const uint32_t nt = (s_tie_wr < 256u) ? s_tie_wr : 256u;
      if (nt <= 32u) {
        if (warp == 0) {
          float tv = (static_cast<uint32_t>(lane) < nt) ? s_tv[lane] : kNegInf;
          int32_t ti = (static_cast<uint32_t>(lane) < nt) ? s_ti[lane] : 0x7fffffff;
#pragma unroll
          for (int sz = 2; sz <= 32; sz <<= 1) {
            qpn4_warp_bitonic32(tv, ti, (sz == 32) ? true : ((lane & sz) == 0), lane, sz >> 1);
          }
          if (static_cast<uint32_t>(lane) < rem) {
            g_qpn4_cert_id[row][gt_cnt + lane] = ti;
          }
        }
        return;
      }
      float tv = (static_cast<uint32_t>(tid) < nt) ? s_tv[tid] : kNegInf;
      int32_t ti = (static_cast<uint32_t>(tid) < nt) ? s_ti[tid] : 0x7fffffff;
      const bool w_desc = ((warp & 1) == 0);
#pragma unroll
      for (int sz = 2; sz <= 32; sz <<= 1) {
        qpn4_warp_bitonic32(tv, ti, ((lane & sz) == 0) ? w_desc : !w_desc, lane, sz >> 1);
      }
      s_tv[tid] = tv; s_ti[tid] = ti;
      __syncthreads();
      if (nt <= 64u) {
        if (tid < 64) {
          const int ixj = tid ^ 32;
          const float ov = s_tv[ixj];
          const int32_t oi = s_ti[ixj];
          const bool pick_better = ((tid & 32) == 0);
          if (pick_better ? qpn4_cand_better(ov, oi, tv, ti)
                          : qpn4_cand_better(tv, ti, ov, oi)) {
            tv = ov; ti = oi;
          }
          qpn4_warp_bitonic32(tv, ti, true, lane, 16);
          if (static_cast<uint32_t>(tid) < rem) {
            g_qpn4_cert_id[row][gt_cnt + tid] = ti;
          }
        }
        return;
      }
      for (int kb = 64; kb <= 256; kb <<= 1) {
        const bool want_desc = (kb == 256) || ((tid & kb) == 0);
        for (int j = kb >> 1; j >= 32; j >>= 1) {
          const int ixj = tid ^ j;
          const float ov = s_tv[ixj];
          const int32_t oi = s_ti[ixj];
          const bool pick_better = (((tid & j) != 0) != want_desc);
          if (pick_better ? qpn4_cand_better(ov, oi, tv, ti)
                          : qpn4_cand_better(tv, ti, ov, oi)) {
            tv = ov; ti = oi;
          }
          if (j > 32) { __syncthreads(); s_tv[tid] = tv; s_ti[tid] = ti; __syncthreads(); }
        }
        qpn4_warp_bitonic32(tv, ti, want_desc, lane, 16);
        __syncthreads(); s_tv[tid] = tv; s_ti[tid] = ti; __syncthreads();
      }
      if (static_cast<uint32_t>(tid) < rem) {
        g_qpn4_cert_id[row][gt_cnt + tid] = s_ti[tid];
      }
    }
    return;
  }

  // Wide-tie fallback: each warp picks its top-16 distinct candidates (= 128 total).
  for (int c = 0; c < 16; ++c) {
    float mv = v0;
    int32_t mi = i0;
    if (qpn4_cand_better(v1, i1, mv, mi)) { mv = v1; mi = i1; }
    if (qpn4_cand_better(v2, i2, mv, mi)) { mv = v2; mi = i2; }
    if (qpn4_cand_better(v3, i3, mv, mi)) { mv = v3; mi = i3; }
    if (qpn4_cand_better(v4, i4, mv, mi)) { mv = v4; mi = i4; }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, mv, mask);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, mi, mask);
      if (qpn4_cand_better(ov, oi, mv, mi)) { mv = ov; mi = oi; }
    }
    if (lane == 0) g_qpn4_cert_id[row][warp * 16 + c] = mi;
    if (i0 == mi) v0 = kNegInf;
    if (i1 == mi) v1 = kNegInf;
    if (i2 == mi) v2 = kNegInf;
    if (i3 == mi) v3 = kNegInf;
    if (i4 == mi) v4 = kNegInf;
  }
}

// Stage 2b: Parallel exact FP16-weight FP32 dot product (1 CTA per (cand, row)).
template <int kK, bool kRoundFp16>
__global__ __launch_bounds__(128, 4) void qpn4_fp16_rescore_kernel(
    const half* __restrict__ input, const half* __restrict__ fp16_weight,
    int n, int vocab_offset) {
  __shared__ float s_warp[4];
  const int cand = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int32_t raw_id = g_qpn4_cert_id[row][cand];
  const int32_t local_id = raw_id - vocab_offset;
  if (raw_id == 0x7fffffff || local_id < 0 || local_id >= n) {
    if (tid == 0) g_qpn4_cert_val[row][cand] = -3.402823466e+38f;
    return;
  }

  const uint4* const x_u4 =
      reinterpret_cast<const uint4*>(input + static_cast<size_t>(row) * kK);
  const uint4* const w_u4 =
      reinterpret_cast<const uint4*>(fp16_weight + static_cast<size_t>(local_id) * kK);
  float acc = 0.0f;
#pragma unroll
  for (int idx = tid; idx < (kK >> 3); idx += 128) {
    const uint4 xv = __ldg(x_u4 + idx);
    const uint4 wv = __ldcs(w_u4 + idx);
    const float2 x0 = __half22float2(*reinterpret_cast<const half2*>(&xv.x));
    const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
    const float2 x1 = __half22float2(*reinterpret_cast<const half2*>(&xv.y));
    const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
    const float2 x2 = __half22float2(*reinterpret_cast<const half2*>(&xv.z));
    const float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&wv.z));
    const float2 x3 = __half22float2(*reinterpret_cast<const half2*>(&xv.w));
    const float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&wv.w));
    acc = fmaf(x0.x, w0.x, acc); acc = fmaf(x0.y, w0.y, acc);
    acc = fmaf(x1.x, w1.x, acc); acc = fmaf(x1.y, w1.y, acc);
    acc = fmaf(x2.x, w2.x, acc); acc = fmaf(x2.y, w2.y, acc);
    acc = fmaf(x3.x, w3.x, acc); acc = fmaf(x3.y, w3.y, acc);
  }
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    acc += __shfl_xor_sync(0xffffffffu, acc, mask);
  }
  if (lane == 0) s_warp[warp] = acc;
  __syncthreads();
  if (tid == 0) {
    const float tot = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
    g_qpn4_cert_val[row][cand] =
        kRoundFp16 ? __half2float(__float2half_rn(tot)) : tot;
  }
}

// Stage 2c (top_k == 1): 64-thread exact argmax over 64 certified candidates.
__global__ __launch_bounds__(64, 8) void qpn4_finalize_top1_kernel(
    float* __restrict__ out_vals, int32_t* __restrict__ out_ids) {
  __shared__ float s_v[2];
  __shared__ int32_t s_i[2];
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  float v = g_qpn4_cert_val[row][tid];
  int32_t id = g_qpn4_cert_id[row][tid];
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, mask);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, id, mask);
    if (qpn4_cand_better(ov, oi, v, id)) { v = ov; id = oi; }
  }
  if (lane == 0) { s_v[warp] = v; s_i[warp] = id; }
  __syncthreads();
  if (tid == 0) {
    const bool w1 = qpn4_cand_better(s_v[1], s_i[1], s_v[0], s_i[0]);
    out_vals[row] = w1 ? s_v[1] : s_v[0];
    out_ids[row] = w1 ? s_i[1] : s_i[0];
  }
}

// Stage 2c (top_k > 1): 4-barrier 128-thread bitonic sort -> exact top-K.
__global__ __launch_bounds__(128, 4) void qpn4_sort_top128_write_kernel(
    float* __restrict__ out_vals, int32_t* __restrict__ out_ids, int top_k) {
  __shared__ float s_v[128];
  __shared__ int32_t s_i[128];
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float v = g_qpn4_cert_val[row][tid];
  int32_t id = g_qpn4_cert_id[row][tid];
  const bool w_desc = ((warp & 1) == 0);
#pragma unroll
  for (int sz = 2; sz <= 32; sz <<= 1) {
    qpn4_warp_bitonic32(v, id, ((lane & sz) == 0) ? w_desc : !w_desc, lane, sz >> 1);
  }
  s_v[tid] = v; s_i[tid] = id;
  __syncthreads();

  // Merge 64 (0..63 desc, 64..127 asc)
  {
    const int ixj = tid ^ 32;
    const float ov = s_v[ixj];
    const int32_t oi = s_i[ixj];
    const bool want_desc = (tid < 64);
    const bool pick_better = (((tid & 32) != 0) != want_desc);
    if (pick_better ? qpn4_cand_better(ov, oi, v, id)
                    : qpn4_cand_better(v, id, ov, oi)) {
      v = ov; id = oi;
    }
    qpn4_warp_bitonic32(v, id, want_desc, lane, 16);
    __syncthreads();
    s_v[tid] = v; s_i[tid] = id;
    __syncthreads();
  }
  // Merge 128 descending (j=64, j=32, then warp merge)
  {
    const int ixj = tid ^ 64;
    const float ov = s_v[ixj];
    const int32_t oi = s_i[ixj];
    const bool pick_better = ((tid & 64) == 0);
    if (pick_better ? qpn4_cand_better(ov, oi, v, id)
                    : qpn4_cand_better(v, id, ov, oi)) {
      v = ov; id = oi;
    }
    __syncthreads();
    s_v[tid] = v; s_i[tid] = id;
    __syncthreads();
  }
  {
    const int ixj = tid ^ 32;
    const float ov = s_v[ixj];
    const int32_t oi = s_i[ixj];
    const bool pick_better = ((tid & 32) == 0);
    if (pick_better ? qpn4_cand_better(ov, oi, v, id)
                    : qpn4_cand_better(v, id, ov, oi)) {
      v = ov; id = oi;
    }
    qpn4_warp_bitonic32(v, id, true, lane, 16);
  }
  if (tid < top_k) {
    out_vals[static_cast<size_t>(row) * top_k + tid] = v;
    out_ids[static_cast<size_t>(row) * top_k + tid] = id;
  }
}

// Stage 2c (2 <= top_k <= 16): 1-barrier 64-thread bitonic sort -> exact top-K.
__global__ __launch_bounds__(64, 8) void qpn4_sort_top64_write_kernel(
    float* __restrict__ out_vals, int32_t* __restrict__ out_ids, int top_k) {
  __shared__ float s_v[64];
  __shared__ int32_t s_i[64];
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float v = g_qpn4_cert_val[row][tid];
  int32_t id = g_qpn4_cert_id[row][tid];
  const bool w_desc = (warp == 0);
#pragma unroll
  for (int sz = 2; sz <= 32; sz <<= 1) {
    qpn4_warp_bitonic32(v, id, ((lane & sz) == 0) ? w_desc : !w_desc, lane, sz >> 1);
  }
  s_v[tid] = v; s_i[tid] = id;
  __syncthreads();
  const int ixj = tid ^ 32;
  const float ov = s_v[ixj];
  const int32_t oi = s_i[ixj];
  if (((tid & 32) == 0) ? qpn4_cand_better(ov, oi, v, id)
                        : qpn4_cand_better(v, id, ov, oi)) {
    v = ov; id = oi;
  }
  qpn4_warp_bitonic32(v, id, true, lane, 16);
  if (tid < top_k) {
    out_vals[static_cast<size_t>(row) * top_k + tid] = v;
    out_ids[static_cast<size_t>(row) * top_k + tid] = id;
  }
}

template <int kK>
inline void launch_qpn4_fast_certify_stage2(const half* ah, const half* wh,
                                            float* ov, int32_t* oi, int m,
                                            int n, int voff, bool topk_mode,
                                            int top_k, cudaStream_t cu_stream) {
  if (topk_mode && top_k > 16) {
    qpn4_select_global_top128_kernel<<<static_cast<unsigned int>(m), 256u, 0, cu_stream>>>(m);
    qpn4_fp16_rescore_kernel<kK, false>
        <<<dim3(128u, static_cast<unsigned int>(m), 1u), 128u, 0, cu_stream>>>(ah, wh, n, voff);
    qpn4_sort_top128_write_kernel<<<static_cast<unsigned int>(m), 128u, 0, cu_stream>>>(ov, oi, top_k);
  } else if (topk_mode) {
    qpn4_pick_cands_top64_kernel<<<static_cast<unsigned int>(m), 256u, 0, cu_stream>>>(m);
    qpn4_fp16_rescore_kernel<kK, false>
        <<<dim3(64u, static_cast<unsigned int>(m), 1u), 128u, 0, cu_stream>>>(ah, wh, n, voff);
    qpn4_sort_top64_write_kernel<<<static_cast<unsigned int>(m), 64u, 0, cu_stream>>>(ov, oi, top_k);
  } else {
    qpn4_pick_cands_top64_kernel<<<static_cast<unsigned int>(m), 256u, 0, cu_stream>>>(m);
    qpn4_fp16_rescore_kernel<kK, true>
        <<<dim3(64u, static_cast<unsigned int>(m), 1u), 128u, 0, cu_stream>>>(ah, wh, n, voff);
    qpn4_finalize_top1_kernel<<<static_cast<unsigned int>(m), 64u, 0, cu_stream>>>(ov, oi);
  }
}
