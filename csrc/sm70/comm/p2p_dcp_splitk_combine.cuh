// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Fused 1-Hop LL NVLink DCP=2 Split-K Reduce + Pair Exchange
// + Exact FP32 LSE Combine + Optional q_gate Sigmoid Epilogue (head_dim == 256).
// Eliminates standalone `dcp_sparse_splitk_reduce` + `send_o`/`self_o` HBM2
// round-trips while overlapping self Split-K reduction behind peer NVLink flight!
// STRICT HYGIENE: Zero Torch/ATen/Python/env. lmem == 0B.
#pragma once

namespace onecat::comm {

__device__ __forceinline__ void dcp_splitk_acc_u4(float a[8], float w,
                                                  uint4 v) {
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
  const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
  const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
  a[0] = fmaf(w, f0.x, a[0]); a[1] = fmaf(w, f0.y, a[1]);
  a[2] = fmaf(w, f1.x, a[2]); a[3] = fmaf(w, f1.y, a[3]);
  a[4] = fmaf(w, f2.x, a[4]); a[5] = fmaf(w, f2.y, a[5]);
  a[6] = fmaf(w, f3.x, a[6]); a[7] = fmaf(w, f3.y, a[7]);
}

__device__ __forceinline__ uint4 dcp_splitk_pack_f16(const float a[8],
                                                     float inv_se) {
  const half2 h0 = __floats2half2_rn(a[0] * inv_se, a[1] * inv_se);
  const half2 h1 = __floats2half2_rn(a[2] * inv_se, a[3] * inv_se);
  const half2 h2 = __floats2half2_rn(a[4] * inv_se, a[5] * inv_se);
  const half2 h3 = __floats2half2_rn(a[6] * inv_se, a[7] * inv_se);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2),
                    *reinterpret_cast<const uint32_t*>(&h3));
}

__device__ __forceinline__ float dcp_splitk_prepare_weights(
    const float* __restrict__ lse_row, int32_t num_splits, int32_t lane,
    float* s_w_row, uint16_t* s_idx_row, int32_t& out_nz, float& out_inv_se) {
  float ls0 = (lane < num_splits) ? __ldg(lse_row + lane) : INFINITY;
  int32_t eff = num_splits;
  const uint32_t inf0 = __ballot_sync(0xffffffffu, lane < num_splits && ls0 == INFINITY);
  if (num_splits <= 32) {
    if (inf0 != 0u) eff = __ffs(static_cast<int>(inf0)) - 1;
    float mm = (lane < eff) ? ls0 : -INFINITY;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      mm = fmaxf(mm, __shfl_xor_sync(0xffffffffu, mm, off));
    }
    float se = 0.0f;
    int32_t nz = 0;
    if (mm > -INFINITY) {
      const bool ok = (lane < eff && ls0 > -INFINITY);
      const float w = ok ? expf(ls0 - mm) : 0.0f;
      se = w;
      const uint32_t m = __ballot_sync(0xffffffffu, ok && w > 0.0f);
      if (ok && w > 0.0f) {
        const int32_t p = __popc(m & ((1u << lane) - 1u));
        s_w_row[p] = w;
        s_idx_row[p] = static_cast<uint16_t>(lane);
      }
      nz = __popc(m);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        se += __shfl_xor_sync(0xffffffffu, se, off);
      }
    }
    out_nz = nz;
    out_inv_se = (se > 0.0f) ? (1.0f / se) : 0.0f;
    return (se > 0.0f) ? (mm + logf(se)) : -INFINITY;
  }
  float ls1 = (32 + lane < num_splits) ? __ldg(lse_row + 32 + lane) : INFINITY;
  float ls2 = (64 + lane < num_splits) ? __ldg(lse_row + 64 + lane) : INFINITY;
  if (inf0 != 0u) eff = __ffs(static_cast<int>(inf0)) - 1;
  else {
    const uint32_t inf1 = __ballot_sync(0xffffffffu, 32 + lane < num_splits && ls1 == INFINITY);
    if (inf1 != 0u) eff = 32 + __ffs(static_cast<int>(inf1)) - 1;
    else {
      const uint32_t inf2 = __ballot_sync(0xffffffffu, 64 + lane < num_splits && ls2 == INFINITY);
      if (inf2 != 0u) eff = 64 + __ffs(static_cast<int>(inf2)) - 1;
    }
  }
  float mm = -INFINITY;
  if (lane < eff) mm = fmaxf(mm, ls0);
  if (32 + lane < eff) mm = fmaxf(mm, ls1);
  if (64 + lane < eff) mm = fmaxf(mm, ls2);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    mm = fmaxf(mm, __shfl_xor_sync(0xffffffffu, mm, off));
  }
  float se = 0.0f;
  int32_t nz = 0;
  if (mm > -INFINITY) {
    auto proc = [&](int32_t s, float lv) {
      const bool ok = (s < eff && lv > -INFINITY);
      const float w = ok ? expf(lv - mm) : 0.0f;
      se += w;
      const uint32_t m = __ballot_sync(0xffffffffu, ok && w > 0.0f);
      if (ok && w > 0.0f) {
        const int32_t p = nz + __popc(m & ((1u << lane) - 1u));
        s_w_row[p] = w;
        s_idx_row[p] = static_cast<uint16_t>(s);
      }
      nz += __popc(m);
    };
    proc(lane, ls0);
    if (eff > 32) proc(32 + lane, ls1);
    if (eff > 64) proc(64 + lane, ls2);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      se += __shfl_xor_sync(0xffffffffu, se, off);
    }
  }
  out_nz = nz;
  out_inv_se = (se > 0.0f) ? (1.0f / se) : 0.0f;
  return (se > 0.0f) ? (mm + logf(se)) : -INFINITY;
}

template <bool kHasGate>
__global__ __launch_bounds__(512, 2) void p2p_pair_dcp_splitk_reduce_combine_fp16_kernel(
    const P2PDevTable* __restrict__ tbl, const __half* __restrict__ split_o,
    const float* __restrict__ split_lse, const __half* __restrict__ send_o,
    const float* __restrict__ send_lse, const __half* __restrict__ self_o,
    const float* __restrict__ self_lse, const __half* __restrict__ q_gate,
    __half* __restrict__ output, int32_t num_tokens, int32_t local_q_heads,
    int32_t num_splits, int self, int self_sub, int peer) {
  constexpr size_t kBlkStrideU4 = 3328u;
  constexpr size_t kRowU4 = 65u;  // head_dim == 256 -> 64 data + 1 LSE
  const int blk = static_cast<int>(blockIdx.x);
  const int tid_blk = static_cast<int>(threadIdx.x);
  const int warp = tid_blk >> 5;
  const int lane = tid_blk & 31;
  uint32_t* const gen_ptr = &tbl->pair_flags[0][self][64 + blk];
  uint32_t cur_gen = ld_global_cv_u32(gen_ptr);
  cur_gen = (cur_gen == 0xFFFFFFFFu) ? 2u : (cur_gen + 1u);

  if (cur_gen == 1u) {
    const size_t gtid = static_cast<size_t>(blk) * 512u + tid_blk;
    p2p_zero_ll(tbl->pair_buf[0][self], tbl->pair_buf[1][self], kPairLlOff,
                kPairLlBytes, gtid, static_cast<size_t>(kPairLlBlocks) * 512u);
    const uint32_t bgen = ld_global_cv_u32(tbl->pair_gen) + 1u;
    const uint32_t bslot = bgen & 1u;
    __threadfence_system();
    __syncthreads();
    if (tid_blk == 0) {
      st_release_sys_u32(&tbl->pair_flags[bslot][peer][blk], bgen);
      const uint32_t* my_flag = &tbl->pair_flags[bslot][self][blk];
      while (static_cast<int32_t>(ld_acquire_sys_u32(my_flag) - bgen) < 0) {}
    }
    __syncthreads();
    p2p_commit_counter(tbl->pair_gen, tbl->pair_done_counter, bgen);
    cur_gen = 2u;
  }

  const uint32_t slot = cur_gen & 1u;
  uint4* const peer_ll = reinterpret_cast<uint4*>(
      static_cast<uint8_t*>(tbl->pair_buf[slot][peer]) + kPairLlOff);
  const uint4* const my_ll = reinterpret_cast<const uint4*>(
      static_cast<const uint8_t*>(tbl->pair_buf[slot][self]) + kPairLlOff);

  const int32_t total_rows = num_tokens * local_q_heads;
  if (blk >= 8 || blk * 4 >= total_rows) {
    if (tid_blk == 0) {
      const size_t sidx = 13u * 2304u + static_cast<size_t>(blk) * 256u;
      st_volatile_v4_u32(peer_ll + sidx, make_uint4(0u, cur_gen, 0u, cur_gen));
      (void)p2p_ll_poll(my_ll + sidx, cur_gen);
    }
    __syncthreads();
    if (tid_blk == 0) *gen_ptr = cur_gen;
    return;
  }

  __shared__ float s_w[4][80];
  __shared__ uint16_t s_idx[4][80];
  __shared__ float s_ws[4][80];
  __shared__ uint16_t s_idxs[4][80];
  __shared__ float s_part_p[4][3][256];
  __shared__ float s_part_s[4][3][256];
  __shared__ float s_inv_se[4];
  __shared__ float s_inv_se_s[4];
  __shared__ float s_l0[4];
  __shared__ int32_t s_nz[4];
  __shared__ int32_t s_nz_s[4];

  const int32_t rib = warp >> 2;
  const int32_t sub_w = warp & 3;
  const int32_t peer_sub = 1 - self_sub;
  const size_t blk_base = static_cast<size_t>(blk) * kBlkStrideU4;
  const int32_t max_iters = (total_rows - blk * 4 + 31) >> 5;

  for (int32_t it = 0; it < max_iters; ++it) {
    const int32_t r = blk * 4 + it * 32 + rib;
    const bool active = (r < total_rows);
    const size_t base_u4 =
        blk_base + static_cast<size_t>(it * 4 + rib) * kRowU4;
    const int32_t tok = active ? (r / local_q_heads) : 0;
    const int32_t lqh = active ? (r - tok * local_q_heads) : 0;
    const int32_t peer_srow = (tok * 2 + peer_sub) * local_q_heads + lqh;
    const int32_t self_srow = (tok * 2 + self_sub) * local_q_heads + lqh;

    // 1. Parallel peer (sub_w=0) + self (sub_w=1) weight prep.
    if (active) {
      if (sub_w == 0) {
        const float* lse_row =
            split_lse + static_cast<int64_t>(peer_srow) * num_splits;
        if (__ldg(lse_row) == INFINITY) {
          if (lane == 0) {
            s_nz[rib] = -1;
            const uint32_t lb = __float_as_uint(__ldg(send_lse + r));
            st_volatile_v4_u32(peer_ll + base_u4 + 64u,
                               make_uint4(lb, cur_gen, 0u, cur_gen));
          }
          const uint4 sv =
              __ldg(reinterpret_cast<const uint4*>(send_o) +
                    static_cast<int64_t>(r) * 32 + lane);
          st_volatile_v4_u32(peer_ll + base_u4 + lane * 2 + 0,
                             make_uint4(sv.x, cur_gen, sv.y, cur_gen));
          st_volatile_v4_u32(peer_ll + base_u4 + lane * 2 + 1,
                             make_uint4(sv.z, cur_gen, sv.w, cur_gen));
        } else {
          int32_t nz = 0;
          float inv_se = 0.0f;
          const float p_lse = dcp_splitk_prepare_weights(
              lse_row, num_splits, lane, s_w[rib], s_idx[rib], nz, inv_se);
          if (lane == 0) {
            s_nz[rib] = nz;
            s_inv_se[rib] = inv_se;
            const uint32_t lb = __float_as_uint(p_lse);
            st_volatile_v4_u32(peer_ll + base_u4 + 64u,
                               make_uint4(lb, cur_gen, 0u, cur_gen));
          }
        }
      } else if (sub_w == 1) {
        const float* lse_row =
            split_lse + static_cast<int64_t>(self_srow) * num_splits;
        if (__ldg(lse_row) == INFINITY) {
          if (lane == 0) {
            s_nz_s[rib] = -1;
            s_l0[rib] = __ldg(self_lse + r);
          }
        } else {
          int32_t nz = 0;
          float inv_se = 0.0f;
          const float sl = dcp_splitk_prepare_weights(
              lse_row, num_splits, lane, s_ws[rib], s_idxs[rib], nz, inv_se);
          if (lane == 0) {
            s_nz_s[rib] = nz;
            s_inv_se_s[rib] = inv_se;
            s_l0[rib] = sl;
          }
        }
      }
    }
    __syncthreads();

    // 2. Peer row Split-K reduce (4 warps/row) & NVLink push.
    float pa[8] = {};
    const int32_t p_nz = active ? s_nz[rib] : -1;
    if (p_nz > 0) {
      const uint4* o_base = reinterpret_cast<const uint4*>(split_o) +
                            static_cast<int64_t>(peer_srow) * num_splits * 32 +
                            lane;
      int32_t k = sub_w;
      for (; k + 4 < p_nz; k += 8) {
        const float w0 = s_w[rib][k];
        const float w1 = s_w[rib][k + 4];
        const uint4 v0 = __ldcs(o_base + static_cast<int64_t>(s_idx[rib][k]) * 32);
        const uint4 v1 = __ldcs(o_base + static_cast<int64_t>(s_idx[rib][k + 4]) * 32);
        dcp_splitk_acc_u4(pa, w0, v0);
        dcp_splitk_acc_u4(pa, w1, v1);
      }
      if (k < p_nz) {
        dcp_splitk_acc_u4(
            pa, s_w[rib][k],
            __ldcs(o_base + static_cast<int64_t>(s_idx[rib][k]) * 32));
      }
      if (sub_w > 0) {
        *reinterpret_cast<float4*>(&s_part_p[rib][sub_w - 1][lane * 8 + 0]) =
            make_float4(pa[0], pa[1], pa[2], pa[3]);
        *reinterpret_cast<float4*>(&s_part_p[rib][sub_w - 1][lane * 8 + 4]) =
            make_float4(pa[4], pa[5], pa[6], pa[7]);
      }
    }
    __syncthreads();

    if (active && sub_w == 0 && p_nz >= 0) {
      if (p_nz > 1) {
#pragma unroll
        for (int sw = 0; sw < 3; ++sw) {
          if (sw + 1 < p_nz) {
            const float4 q0 =
                *reinterpret_cast<const float4*>(&s_part_p[rib][sw][lane * 8 + 0]);
            const float4 q1 =
                *reinterpret_cast<const float4*>(&s_part_p[rib][sw][lane * 8 + 4]);
            pa[0] += q0.x; pa[1] += q0.y; pa[2] += q0.z; pa[3] += q0.w;
            pa[4] += q1.x; pa[5] += q1.y; pa[6] += q1.z; pa[7] += q1.w;
          }
        }
      }
      const uint4 sv = (p_nz > 0) ? dcp_splitk_pack_f16(pa, s_inv_se[rib])
                                  : make_uint4(0u, 0u, 0u, 0u);
      st_volatile_v4_u32(peer_ll + base_u4 + lane * 2 + 0,
                         make_uint4(sv.x, cur_gen, sv.y, cur_gen));
      st_volatile_v4_u32(peer_ll + base_u4 + lane * 2 + 1,
                         make_uint4(sv.z, cur_gen, sv.w, cur_gen));
    }

    // 3. Self row Split-K reduce (4 warps/row, separate s_part_s -> race-free overlap!).
    float sa[8] = {};
    const int32_t s_nz_v = active ? s_nz_s[rib] : -1;
    if (s_nz_v > 0) {
      const uint4* o_base = reinterpret_cast<const uint4*>(split_o) +
                            static_cast<int64_t>(self_srow) * num_splits * 32 +
                            lane;
      int32_t k = sub_w;
      for (; k + 4 < s_nz_v; k += 8) {
        const float w0 = s_ws[rib][k];
        const float w1 = s_ws[rib][k + 4];
        const uint4 x0 = __ldcs(o_base + static_cast<int64_t>(s_idxs[rib][k]) * 32);
        const uint4 x1 = __ldcs(o_base + static_cast<int64_t>(s_idxs[rib][k + 4]) * 32);
        dcp_splitk_acc_u4(sa, w0, x0);
        dcp_splitk_acc_u4(sa, w1, x1);
      }
      if (k < s_nz_v) {
        dcp_splitk_acc_u4(
            sa, s_ws[rib][k],
            __ldcs(o_base + static_cast<int64_t>(s_idxs[rib][k]) * 32));
      }
      if (sub_w > 0) {
        *reinterpret_cast<float4*>(&s_part_s[rib][sub_w - 1][lane * 8 + 0]) =
            make_float4(sa[0], sa[1], sa[2], sa[3]);
        *reinterpret_cast<float4*>(&s_part_s[rib][sub_w - 1][lane * 8 + 4]) =
            make_float4(sa[4], sa[5], sa[6], sa[7]);
      }
    }
    __syncthreads();

    if (active && sub_w == 0) {
      const float l0 = s_l0[rib];
      uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
      if (s_nz_v < 0) {
        v0 = __ldg(reinterpret_cast<const uint4*>(self_o) +
                   static_cast<int64_t>(r) * 32 + lane);
      } else {
        if (s_nz_v > 1) {
#pragma unroll
          for (int sw = 0; sw < 3; ++sw) {
            if (sw + 1 < s_nz_v) {
              const float4 q0 =
                  *reinterpret_cast<const float4*>(&s_part_s[rib][sw][lane * 8 + 0]);
              const float4 q1 =
                  *reinterpret_cast<const float4*>(&s_part_s[rib][sw][lane * 8 + 4]);
              sa[0] += q0.x; sa[1] += q0.y; sa[2] += q0.z; sa[3] += q0.w;
              sa[4] += q1.x; sa[5] += q1.y; sa[6] += q1.z; sa[7] += q1.w;
            }
          }
        }
        v0 = (s_nz_v > 0) ? dcp_splitk_pack_f16(sa, s_inv_se_s[rib])
                          : make_uint4(0u, 0u, 0u, 0u);
      }
      float sg[8];
      if constexpr (kHasGate) {
        const uint4 vg =
            __ldg(reinterpret_cast<const uint4*>(q_gate) +
                  static_cast<int64_t>(r) * 32 + lane);
        const float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&vg.x));
        const float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&vg.y));
        const float2 g2 = __half22float2(*reinterpret_cast<const half2*>(&vg.z));
        const float2 g3 = __half22float2(*reinterpret_cast<const half2*>(&vg.w));
        sg[0] = 1.0f / (1.0f + expf(-g0.x)); sg[1] = 1.0f / (1.0f + expf(-g0.y));
        sg[2] = 1.0f / (1.0f + expf(-g1.x)); sg[3] = 1.0f / (1.0f + expf(-g1.y));
        sg[4] = 1.0f / (1.0f + expf(-g2.x)); sg[5] = 1.0f / (1.0f + expf(-g2.y));
        sg[6] = 1.0f / (1.0f + expf(-g3.x)); sg[7] = 1.0f / (1.0f + expf(-g3.y));
      }
      float l1 = 0.0f;
      if (lane == 0) {
        l1 = __uint_as_float(p2p_ll_poll(my_ll + base_u4 + 64u, cur_gen).x);
      }
      l1 = __shfl_sync(0xffffffffu, l1, 0);
      const float m = fmaxf(l0, l1);
      float w0 = 0.0f, w1 = 0.0f;
      if (isfinite(m)) {
        const float e0 = isfinite(l0) ? expf(l0 - m) : 0.0f;
        const float e1 = isfinite(l1) ? expf(l1 - m) : 0.0f;
        const float inv = 1.0f / (e0 + e1);
        w0 = e0 * inv;
        w1 = e1 * inv;
      }
      const uint2 d0 = p2p_ll_poll(my_ll + base_u4 + lane * 2 + 0, cur_gen);
      const uint2 d1 = p2p_ll_poll(my_ll + base_u4 + lane * 2 + 1, cur_gen);
      auto comb_u32 = [&](uint32_t a, uint32_t b, int gi) -> uint32_t {
        const float2 fa = __half22float2(*reinterpret_cast<const half2*>(&a));
        const float2 fb = __half22float2(*reinterpret_cast<const half2*>(&b));
        float x0 = fmaf(w0, fa.x, w1 * fb.x);
        float x1 = fmaf(w0, fa.y, w1 * fb.y);
        if constexpr (kHasGate) {
          x0 = __half2float(__float2half_rn(x0)) * sg[gi + 0];
          x1 = __half2float(__float2half_rn(x1)) * sg[gi + 1];
        }
        const half2 out = __floats2half2_rn(x0, x1);
        return *reinterpret_cast<const uint32_t*>(&out);
      };
      reinterpret_cast<uint4*>(output)[static_cast<int64_t>(r) * 32 + lane] =
          make_uint4(comb_u32(v0.x, d0.x, 0), comb_u32(v0.y, d0.y, 2),
                     comb_u32(v0.z, d1.x, 4), comb_u32(v0.w, d1.y, 6));
    }
    if (it + 1 < max_iters) __syncthreads();
  }

  __syncthreads();
  if (tid_blk == 0) *gen_ptr = cur_gen;
}

}  // namespace onecat::comm
