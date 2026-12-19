// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L1 DirectPush 1-Stage Sentinel-Push AR+RMSNorm & Top-1x Argmax (SM70).
// SILICON HYGIENE: Zero local-memory spill (lmem == 0), <= 64 regs, 100% AOT sm_70.
#include "comm/nvlink_comm_common.cuh"

namespace onecat::comm {

namespace {

// ---- Kernel 6a: Zero-Barrier 1-Stage Sentinel-Push AR + Residual + RMSNorm
// ---- Ported from SM70 production sentinel-push recipe (custom_all_reduce.cuh
// & hcx_sm70.cu):
//   - Zero __threadfence_system(), zero flag barrier, single 1-way NVLink push!
//   - Overlaps local residual + norm_weight HBM loads with NVLink flight.
//   - Caches reduced vectors & weights in registers for Pass 2 (zero Pass-2 HBM
//     reads for all H <= 8192!).
//   - Pairwise symmetric FP32 reduction -> 100% bit-identical across all ranks.

static __device__ __forceinline__ void st_cg_u32(uint32_t* ptr, uint32_t val) {
  asm volatile("st.global.cg.u32 [%0], %1;" : : "l"(ptr), "r"(val) : "memory");
}

static __device__ __forceinline__ uint4 ld_vol_v4_noclob(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

static __device__ __forceinline__ void st_cg_v4_noclob(uint4* ptr, uint4 v) {
  asm volatile("st.global.cg.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

// 1-barrier bit-exact block sum reduction (replaces 3-barrier block_reduce_sum):
// every warp reduces warp_sums[0..num_warps-1] in parallel after 1 barrier.
static __device__ __forceinline__ float fast_block_reduce_sum(
    float val, float* warp_sums) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int num_warps = (static_cast<int>(blockDim.x) + 31) >> 5;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, offset);
  }
  if (lane == 0) {
    warp_sums[warp_id] = val;
  }
  __syncthreads();
  float total = (lane < num_warps) ? warp_sums[lane] : 0.0f;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    total += __shfl_xor_sync(0xffffffffu, total, offset);
  }
  return total;
}

template <int WORLD_SIZE>
static __device__ __forceinline__ void p2p_recv_peers_and_reset_u4(
    uint4* self_rx, int p1, int p2, int p3, size_t row_u4, int col_i, uint4& v1,
    uint4& v2, uint4& v3) {
  constexpr size_t kChanStrideU4 = kPushMaxElems >> 3;
  const uint4 kEmpty =
      make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
  if constexpr (WORLD_SIZE == 2) {
    uint4* rx1 =
        self_rx + static_cast<size_t>(p1) * kChanStrideU4 + row_u4 + col_i;
    do {
      v1 = ld_volatile_v4_u32(rx1);
    } while (push_has_sentinel_u4(v1));
    st_cg_v4_u32(rx1, kEmpty);
  } else {
    uint4* rx1 =
        self_rx + static_cast<size_t>(p1) * kChanStrideU4 + row_u4 + col_i;
    uint4* rx2 =
        self_rx + static_cast<size_t>(p2) * kChanStrideU4 + row_u4 + col_i;
    uint4* rx3 =
        self_rx + static_cast<size_t>(p3) * kChanStrideU4 + row_u4 + col_i;
    v1 = ld_vol_v4_noclob(rx1);
    v2 = ld_vol_v4_noclob(rx2);
    v3 = ld_vol_v4_noclob(rx3);
    if (__builtin_expect(push_has_sentinel_u4(v1) | push_has_sentinel_u4(v2) |
                             push_has_sentinel_u4(v3),
                         0)) {
      uint32_t arrived = 0u;
      if (!push_has_sentinel_u4(v1)) {
        arrived |= 1u;
        st_cg_v4_noclob(rx1, kEmpty);
      }
      if (!push_has_sentinel_u4(v2)) {
        arrived |= 2u;
        st_cg_v4_noclob(rx2, kEmpty);
      }
      if (!push_has_sentinel_u4(v3)) {
        arrived |= 4u;
        st_cg_v4_noclob(rx3, kEmpty);
      }
      while (arrived != 7u) {
        if ((arrived & 1u) == 0u) {
          v1 = ld_volatile_v4_u32(rx1);
          if (!push_has_sentinel_u4(v1)) {
            arrived |= 1u;
            st_cg_v4_u32(rx1, kEmpty);
          }
        }
        if ((arrived & 2u) == 0u) {
          v2 = ld_volatile_v4_u32(rx2);
          if (!push_has_sentinel_u4(v2)) {
            arrived |= 2u;
            st_cg_v4_u32(rx2, kEmpty);
          }
        }
        if ((arrived & 4u) == 0u) {
          v3 = ld_volatile_v4_u32(rx3);
          if (!push_has_sentinel_u4(v3)) {
            arrived |= 4u;
            st_cg_v4_u32(rx3, kEmpty);
          }
        }
      }
    } else {
      st_cg_v4_noclob(rx1, kEmpty);
      st_cg_v4_noclob(rx2, kEmpty);
      st_cg_v4_noclob(rx3, kEmpty);
    }
  }
}

template <int WORLD_SIZE>
static __device__ __forceinline__ void p2p_recv_reduce_and_reset_u4(
    uint4* self_rx, int p1, int p2, int p3, size_t row_u4, int col_i,
    uint4 own_esc, float& a0, float& a1, float& a2, float& a3, float& a4,
    float& a5, float& a6, float& a7) {
  uint4 v1, v2, v3;
  p2p_recv_peers_and_reset_u4<WORLD_SIZE>(self_rx, p1, p2, p3, row_u4, col_i,
                                          v1, v2, v3);
  if constexpr (WORLD_SIZE == 2) {
    unpack_u4_to_f8(own_esc, a0, a1, a2, a3, a4, a5, a6, a7);
    add_u4_to_f8(v1, a0, a1, a2, a3, a4, a5, a6, a7);
  } else {
    reduce4_sym_fp16_u4(own_esc, v1, v2, v3, a0, a1, a2, a3, a4, a5, a6, a7);
  }
}

static __device__ __forceinline__ void p2p_commit_push_gen_post_barrier(
    const P2PDevTable* tbl, uint32_t gen) {
  if (threadIdx.x == 0u) {
    if (gridDim.x == 1u) {
      st_cg_u32(tbl->push_gen, gen);
    } else if (atomicAdd(tbl->push_done_counter, 1u) == gridDim.x - 1u) {
      st_cg_u32(tbl->push_done_counter, 0u);
      st_cg_u32(tbl->push_gen, gen);
    }
  }
}

// Unified Zero-Barrier 1-Stage Sentinel-Push / DirectPush-Recv AR + Residual +
// RMSNorm (+ Optional K16-Packed Twin Output).
//   - RecvOnly=true: paired with DirectPush producer GEMM (skips remote push!).
//   - WriteK16=true: emits [H/16, M, 16] K16-packed activation twin for next
//     QPN2 GEMM at zero extra launch cost.
//   - OverwriteRes=true: writes AR sum directly into residual_inout WITHOUT
//     reading old residual_inout (eliminates memset_async(d_residual, 0) on
//     MTP fc!).
//   - Single-iter fast path for H <= 6144 (vec_h <= blockDim.x): 1 barrier total
//     (down from 4!), zero __threadfence() stalls, and immediate per-peer
//     sentinel resets overlapped behind NVLink arrival + RMSNorm reduction!
template <int WORLD_SIZE, bool RECV_ONLY = false, bool WRITE_K16 = false,
          bool OVERWRITE_RES = false>
__global__
__launch_bounds__(768, 1) void p2p_allreduce_push_rms_norm_fp16_kernel(
    const P2PDevTable* __restrict__ tbl, __half* __restrict__ hidden_inout,
    __half* __restrict__ residual_inout, const __half* __restrict__ norm_weight,
    __half* __restrict__ k16_output, float eps, bool gemma_style,
    int32_t num_tokens, int32_t hidden_size, int self) {
  static_assert(WORLD_SIZE == 2 || WORLD_SIZE == 4,
                "1-stage sentinel push supports WORLD_SIZE 2 or 4");
  constexpr size_t kChanStrideU4 = kPushMaxElems >> 3;
  __shared__ float warp_sums[32];

  const uint32_t gen = ld_global_cv_u32(tbl->push_gen) + 1u;
  const uint32_t slot = gen & 1u;

  const int tid = static_cast<int>(threadIdx.x);
  const int vec_h = hidden_size >> 3;
  const size_t num_rows = static_cast<size_t>(num_tokens);
  const uint4* weight_v = reinterpret_cast<const uint4*>(norm_weight);
  uint4* k16_v =
      WRITE_K16 ? reinterpret_cast<uint4*>(k16_output) : nullptr;
  const float weight_bias = gemma_style ? 1.0f : 0.0f;

  uint4* self_rx = static_cast<uint4*>(tbl->push_buf[slot][self]);
  const int p1 = (WORLD_SIZE == 2) ? (self ^ 1) : ((self + 1) & 3);
  const int p2 = (WORLD_SIZE == 4) ? ((self + 2) & 3) : 0;
  const int p3 = (WORLD_SIZE == 4) ? ((self + 3) & 3) : 0;
  (void)p2;
  (void)p3;

  auto recv_reduce_and_reset = [&](size_t row_u4, int col_i, uint4 own_esc,
                                   float& a0, float& a1, float& a2, float& a3,
                                   float& a4, float& a5, float& a6,
                                   float& a7) {
    p2p_recv_reduce_and_reset_u4<WORLD_SIZE>(self_rx, p1, p2, p3, row_u4, col_i,
                                             own_esc, a0, a1, a2, a3, a4, a5,
                                             a6, a7);
  };

  auto commit_push_gen_post_barrier = [&]() {
    p2p_commit_push_gen_post_barrier(tbl, gen);
  };

  // Grid-stride loop over tokens (single iteration for ALL recv_only & M<=16).
  const bool single_iter = (vec_h <= static_cast<int>(blockDim.x));
  for (size_t tok = static_cast<size_t>(blockIdx.x); tok < num_rows;
       tok += static_cast<size_t>(gridDim.x)) {
    const size_t row_u4 = tok * static_cast<size_t>(vec_h);
    const bool is_last_tok = (tok + static_cast<size_t>(gridDim.x) >= num_rows);

    uint4* hidden_v = reinterpret_cast<uint4*>(hidden_inout) + row_u4;
    uint4* res_v = (residual_inout != nullptr)
                       ? (reinterpret_cast<uint4*>(residual_inout) + row_u4)
                       : nullptr;

    uint4* peer1_tx = (!RECV_ONLY)
                          ? (static_cast<uint4*>(tbl->push_buf[slot][p1]) +
                             static_cast<size_t>(self) * kChanStrideU4 + row_u4)
                          : nullptr;
    uint4* peer2_tx =
        (!RECV_ONLY && WORLD_SIZE == 4)
            ? (static_cast<uint4*>(tbl->push_buf[slot][p2]) +
               static_cast<size_t>(self) * kChanStrideU4 + row_u4)
            : nullptr;
    uint4* peer3_tx =
        (!RECV_ONLY && WORLD_SIZE == 4)
            ? (static_cast<uint4*>(tbl->push_buf[slot][p3]) +
               static_cast<size_t>(self) * kChanStrideU4 + row_u4)
            : nullptr;
    (void)peer1_tx;
    (void)peer2_tx;
    (void)peer3_tx;

    if (single_iter) {
      // Fast single-uint4/thread path (covers H <= 6144, incl. H=5120 @ 640t):
      // ZERO reg_x1/reg_w1, ZERO loop overhead, ONLY 1 __syncthreads() total!
      uint4 out_h = make_uint4(0u, 0u, 0u, 0u);
      uint4 vw = make_uint4(0u, 0u, 0u, 0u);
      float sum_sq = 0.0f;
      if (tid < vec_h) {
        const uint4 own_esc = push_escape_sentinel_u4(hidden_v[tid]);
        if constexpr (!RECV_ONLY) {
          st_volatile_v4_u32(peer1_tx + tid, own_esc);
          if constexpr (WORLD_SIZE == 4) {
            st_volatile_v4_u32(peer2_tx + tid, own_esc);
            st_volatile_v4_u32(peer3_tx + tid, own_esc);
          }
        }
        const uint4 vr = (!OVERWRITE_RES && res_v != nullptr)
                             ? res_v[tid]
                             : make_uint4(0u, 0u, 0u, 0u);
        vw = __ldg(weight_v + tid);

        float a0, a1, a2, a3, a4, a5, a6, a7;
        recv_reduce_and_reset(row_u4, tid, own_esc, a0, a1, a2, a3, a4, a5, a6,
                              a7);
        if constexpr (!OVERWRITE_RES) {
          if (res_v != nullptr) {
            add_u4_to_f8(vr, a0, a1, a2, a3, a4, a5, a6, a7);
          }
        }
        out_h = pack_f8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);
        if (res_v != nullptr) {
          res_v[tid] = out_h;
        }
        sum_sq = sum_sq_u4(out_h);
      }

      const float total_sum_sq = fast_block_reduce_sum(sum_sq, warp_sums);
      if (is_last_tok) {
        commit_push_gen_post_barrier();
      }
      if (tid < vec_h) {
        const float inv_rms =
            rsqrtf(total_sum_sq / static_cast<float>(hidden_size) + eps);
        const uint4 norm_u4 = norm_scale_u4(out_h, vw, inv_rms, weight_bias);
        hidden_v[tid] = norm_u4;
        if constexpr (WRITE_K16) {
          const size_t k16_idx =
              (static_cast<size_t>(tid >> 1) * num_rows + tok) * 2u +
              static_cast<size_t>(tid & 1);
          k16_v[k16_idx] = norm_u4;
        }
      }
      if (!is_last_tok) {
        __syncthreads();
      }
    } else {
      uint4* mid_v = (res_v != nullptr) ? res_v : hidden_v;
      uint4 reg_x0 = make_uint4(0u, 0u, 0u, 0u);
      uint4 reg_x1 = make_uint4(0u, 0u, 0u, 0u);
      uint4 reg_w0 = make_uint4(0u, 0u, 0u, 0u);
      uint4 reg_w1 = make_uint4(0u, 0u, 0u, 0u);
      float sum_sq = 0.0f;

      for (int i = tid, iter = 0; i < vec_h;
           i += static_cast<int>(blockDim.x), ++iter) {
        const uint4 own_esc = push_escape_sentinel_u4(hidden_v[i]);
        if constexpr (!RECV_ONLY) {
          st_volatile_v4_u32(peer1_tx + i, own_esc);
          if constexpr (WORLD_SIZE == 4) {
            st_volatile_v4_u32(peer2_tx + i, own_esc);
            st_volatile_v4_u32(peer3_tx + i, own_esc);
          }
        }
        const uint4 vr = (!OVERWRITE_RES && res_v != nullptr)
                             ? res_v[i]
                             : make_uint4(0u, 0u, 0u, 0u);
        const uint4 vw = __ldg(weight_v + i);
        if (iter == 0) reg_w0 = vw;
        if (iter == 1) reg_w1 = vw;

        float a0, a1, a2, a3, a4, a5, a6, a7;
        recv_reduce_and_reset(row_u4, i, own_esc, a0, a1, a2, a3, a4, a5, a6,
                              a7);
        if constexpr (!OVERWRITE_RES) {
          if (res_v != nullptr) {
            add_u4_to_f8(vr, a0, a1, a2, a3, a4, a5, a6, a7);
          }
        }
        const uint4 out_h = pack_f8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);
        if (res_v != nullptr) {
          res_v[i] = out_h;
        } else if (iter >= 2) {
          hidden_v[i] = out_h;
        }
        if (iter == 0) reg_x0 = out_h;
        if (iter == 1) reg_x1 = out_h;
        sum_sq += sum_sq_u4(out_h);
      }

      const float total_sum_sq = fast_block_reduce_sum(sum_sq, warp_sums);
      if (is_last_tok) {
        commit_push_gen_post_barrier();
      }
      const float inv_rms =
          rsqrtf(total_sum_sq / static_cast<float>(hidden_size) + eps);

      for (int i = tid, iter = 0; i < vec_h;
           i += static_cast<int>(blockDim.x), ++iter) {
        const uint4 x_u4 =
            (iter == 0) ? reg_x0 : ((iter == 1) ? reg_x1 : mid_v[i]);
        const uint4 w_u4 =
            (iter == 0) ? reg_w0 : ((iter == 1) ? reg_w1 : __ldg(weight_v + i));
        const uint4 norm_u4 = norm_scale_u4(x_u4, w_u4, inv_rms, weight_bias);
        hidden_v[i] = norm_u4;
        if constexpr (WRITE_K16) {
          const size_t k16_idx =
              (static_cast<size_t>(i >> 1) * num_rows + tok) * 2u +
              static_cast<size_t>(i & 1);
          k16_v[k16_idx] = norm_u4;
        }
      }
      if (!is_last_tok) {
        __syncthreads();
      }
    }
  }
}


// ---- Kernel 6b: Zero-Barrier 1-Stage Sentinel-Push AR + Wide Residual Write
// + Optional Dual-Read RMSNorm (SM70, kStreams == 3 fast path, lmem == 0B) ----

struct CommWideResArgs {
  const __half* streams_in;
  __half* streams_out;
  const __half* update_partial;
  const float* write_logit;
  const float* retention_logit;
  const float* read_logit1;
  const __half* norm_weight1;
  __half* out1;
  const float* read_logit2;
  const __half* norm_weight2;
  __half* out2;
  int32_t num_tokens;
  int32_t hidden_size;
  float max_forget;
  float eps1;
  float eps2;
};

static __device__ __forceinline__ uint32_t reduce2_h2_u32(uint32_t w0,
                                                          uint32_t w1) {
  const float2 f0 = __half22float2(u32_to_half2(w0));
  const float2 f1 = __half22float2(u32_to_half2(w1));
  return half2_to_u32(__floats2half2_rn(f0.x + f1.x, f0.y + f1.y));
}

// Pairwise symmetric FP32 reduction matching reduce4_sym_fp16_u4:
//   (w0 + w2) + (w1 + w3) where w_k is rank (self + k) & 3.
// Guarantees 100% bit-identical FP16 reduced update across all 4 TP ranks.
static __device__ __forceinline__ uint32_t reduce4_sym_h2_u32(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
  const float2 f0 = __half22float2(u32_to_half2(w0));
  const float2 f1 = __half22float2(u32_to_half2(w1));
  const float2 f2 = __half22float2(u32_to_half2(w2));
  const float2 f3 = __half22float2(u32_to_half2(w3));
  const float x = __fadd_rn(__fadd_rn(f0.x, f2.x), __fadd_rn(f1.x, f3.x));
  const float y = __fadd_rn(__fadd_rn(f0.y, f2.y), __fadd_rn(f1.y, f3.y));
  return half2_to_u32(__floats2half2_rn(x, y));
}

// Bit-exact match to wide_res.cu `sum_sq_u4` and `scale_rms_u4`.
static __device__ __forceinline__ float wide_res_sum_sq_u4(uint4 v) {
  const float2 f0 = __half22float2(u32_to_half2(v.x));
  const float2 f1 = __half22float2(u32_to_half2(v.y));
  const float2 f2 = __half22float2(u32_to_half2(v.z));
  const float2 f3 = __half22float2(u32_to_half2(v.w));
  float s = fmaf(f0.x, f0.x, f0.y * f0.y);
  s = fmaf(f1.x, f1.x, s);
  s = fmaf(f1.y, f1.y, s);
  s = fmaf(f2.x, f2.x, s);
  s = fmaf(f2.y, f2.y, s);
  s = fmaf(f3.x, f3.x, s);
  return fmaf(f3.y, f3.y, s);
}

static __device__ __forceinline__ uint32_t wide_res_scale_rms_pair_u32(
    uint32_t xb, uint32_t wb, float inv_rms) {
  const float2 xf = __half22float2(u32_to_half2(xb));
  const float2 wf = __half22float2(u32_to_half2(wb));
  return half2_to_u32(
      __floats2half2_rn(xf.x * inv_rms * wf.x, xf.y * inv_rms * wf.y));
}

static __device__ __forceinline__ uint4 wide_res_scale_rms_u4(uint4 xv,
                                                              uint4 wv,
                                                              float inv_rms) {
  return make_uint4(wide_res_scale_rms_pair_u32(xv.x, wv.x, inv_rms),
                    wide_res_scale_rms_pair_u32(xv.y, wv.y, inv_rms),
                    wide_res_scale_rms_pair_u32(xv.z, wv.z, inv_rms),
                    wide_res_scale_rms_pair_u32(xv.w, wv.w, inv_rms));
}

// 1-barrier XOR-butterfly block sum reduction (bit-exact with wide_res.cu
// `warp_reduce_sum` + `block_reduce_sum`, using 1 __syncthreads() instead of 3).
static __device__ __forceinline__ float fast_block_reduce_sum_xor(
    float val, float* warp_sums) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int num_warps = (static_cast<int>(blockDim.x) + 31) >> 5;
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    val += __shfl_xor_sync(0xffffffffu, val, mask);
  }
  if (lane == 0) {
    warp_sums[warp_id] = val;
  }
  __syncthreads();
  float total = (lane < num_warps) ? warp_sums[lane] : 0.0f;
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    total += __shfl_xor_sync(0xffffffffu, total, mask);
  }
  return total;
}

static __device__ __forceinline__ void fast_block_reduce_sum_pair_xor(
    float v1, float v2, float* warp_sums, float& out1, float& out2) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int num_warps = (static_cast<int>(blockDim.x) + 31) >> 5;
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    v1 += __shfl_xor_sync(0xffffffffu, v1, mask);
    v2 += __shfl_xor_sync(0xffffffffu, v2, mask);
  }
  if (lane == 0) {
    warp_sums[warp_id] = v1;
    warp_sums[32 + warp_id] = v2;
  }
  __syncthreads();
  float t1 = (lane < num_warps) ? warp_sums[lane] : 0.0f;
  float t2 = (lane < num_warps) ? warp_sums[32 + lane] : 0.0f;
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    t1 += __shfl_xor_sync(0xffffffffu, t1, mask);
    t2 += __shfl_xor_sync(0xffffffffu, t2, mask);
  }
  out1 = t1;
  out2 = t2;
}

template <bool HAS_READ1, bool HAS_READ2>
static __device__ __forceinline__ void wide_res_stream_step(
    uint32_t& xb, float ux, float uy, float ws, float rs, float f1s, float f2s,
    float& m1a, float& m1b, float& m2a, float& m2b) {
  float2 xf = __half22float2(u32_to_half2(xb));
  const __half2 xh = __floats2half2_rn(fmaf(ux, ws, xf.x * rs),
                                       fmaf(uy, ws, xf.y * rs));
  xb = half2_to_u32(xh);
  if constexpr (HAS_READ1) {
    xf = __half22float2(xh);
    m1a = fmaf(f1s, xf.x, m1a);
    m1b = fmaf(f1s, xf.y, m1b);
  }
  if constexpr (HAS_READ2) {
    m2a = fmaf(f2s, xf.x, m2a);
    m2b = fmaf(f2s, xf.y, m2b);
  }
}

template <bool HAS_READ1, bool HAS_READ2>
static __device__ __forceinline__ void wide_res_s3_pair(
    uint32_t& x0, uint32_t& x1, uint32_t& x2, uint32_t upd_word,
    const float* s_w, const float* s_r, const float* s_f1, const float* s_f2,
    uint32_t& m1_out, uint32_t& m2_out) {
  const float2 u = __half22float2(u32_to_half2(upd_word));
  float m1a = 0.0f, m1b = 0.0f;
  float m2a = 0.0f, m2b = 0.0f;
  wide_res_stream_step<HAS_READ1, HAS_READ2>(
      x0, u.x, u.y, s_w[0], s_r[0], HAS_READ1 ? s_f1[0] : 0.0f,
      HAS_READ2 ? s_f2[0] : 0.0f, m1a, m1b, m2a, m2b);
  wide_res_stream_step<HAS_READ1, HAS_READ2>(
      x1, u.x, u.y, s_w[1], s_r[1], HAS_READ1 ? s_f1[1] : 0.0f,
      HAS_READ2 ? s_f2[1] : 0.0f, m1a, m1b, m2a, m2b);
  wide_res_stream_step<HAS_READ1, HAS_READ2>(
      x2, u.x, u.y, s_w[2], s_r[2], HAS_READ1 ? s_f1[2] : 0.0f,
      HAS_READ2 ? s_f2[2] : 0.0f, m1a, m1b, m2a, m2b);
  if constexpr (HAS_READ1) {
    m1_out = half2_to_u32(__floats2half2_rn(m1a, m1b));
  }
  if constexpr (HAS_READ2) {
    m2_out = half2_to_u32(__floats2half2_rn(m2a, m2b));
  }
}

template <int WORLD_SIZE, bool HAS_READ1, bool HAS_READ2>
__global__
__launch_bounds__(768, 1) void p2p_allreduce_push_wide_res_rmsnorm_fp16_kernel(
    const P2PDevTable* __restrict__ tbl, CommWideResArgs args, int self) {
  static_assert(WORLD_SIZE == 2 || WORLD_SIZE == 4,
                "1-stage wide_res sentinel push supports WORLD_SIZE 2 or 4");
  static_assert(!HAS_READ2 || HAS_READ1, "HAS_READ2 requires HAS_READ1");
  constexpr size_t kChanStrideU4 = kPushMaxElems >> 3;
  const uint4 kEmpty =
      make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);

  __shared__ float s_w[3];
  __shared__ float s_r[3];
  __shared__ float s_f1[3];
  __shared__ float s_f2[3];
  __shared__ float s_warp_sums[64];

  const uint32_t gen = ld_global_cv_u32(tbl->push_gen) + 1u;
  const uint32_t slot = gen & 1u;

  const int tid = static_cast<int>(threadIdx.x);
  const int vec_h = args.hidden_size >> 3;
  const bool active = (tid < vec_h);
  const size_t num_rows = static_cast<size_t>(args.num_tokens);
  const size_t stream_stride_u4 =
      static_cast<size_t>(3) * static_cast<size_t>(vec_h);

  uint4* const self_rx = static_cast<uint4*>(tbl->push_buf[slot][self]);
  const int p1 = (WORLD_SIZE == 2) ? (self ^ 1) : ((self + 1) & 3);
  const int p2 = (WORLD_SIZE == 4) ? ((self + 2) & 3) : 0;
  const int p3 = (WORLD_SIZE == 4) ? ((self + 3) & 3) : 0;
  (void)p2;
  (void)p3;

  auto recv_reduce_to_u4_and_reset = [&](size_t row_u4, int col_i,
                                         uint4 own_esc) -> uint4 {
    uint4 v1, v2, v3;
    p2p_recv_peers_and_reset_u4<WORLD_SIZE>(self_rx, p1, p2, p3, row_u4, col_i,
                                            v1, v2, v3);
    if constexpr (WORLD_SIZE == 2) {
      return make_uint4(reduce2_h2_u32(own_esc.x, v1.x),
                        reduce2_h2_u32(own_esc.y, v1.y),
                        reduce2_h2_u32(own_esc.z, v1.z),
                        reduce2_h2_u32(own_esc.w, v1.w));
    } else {
      return make_uint4(reduce4_sym_h2_u32(own_esc.x, v1.x, v2.x, v3.x),
                        reduce4_sym_h2_u32(own_esc.y, v1.y, v2.y, v3.y),
                        reduce4_sym_h2_u32(own_esc.z, v1.z, v2.z, v3.z),
                        reduce4_sym_h2_u32(own_esc.w, v1.w, v2.w, v3.w));
    }
  };

  auto commit_push_gen_post_barrier = [&]() {
    p2p_commit_push_gen_post_barrier(tbl, gen);
  };

  bool coeffs_ready = false;

  for (size_t tok = static_cast<size_t>(blockIdx.x); tok < num_rows;
       tok += static_cast<size_t>(gridDim.x)) {
    const size_t row_u4 = tok * static_cast<size_t>(vec_h);
    const size_t st_row_u4 = tok * stream_stride_u4;
    const bool is_last_tok = (tok + static_cast<size_t>(gridDim.x) >= num_rows);

    uint4 own_esc = make_uint4(0u, 0u, 0u, 0u);
    uint4 s0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 s1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 s2 = make_uint4(0u, 0u, 0u, 0u);

    // 1. Load local partial, escape sentinel, immediately push over NVLink;
    //    overlap local 3-stream HBM loads behind NVLink flight.
    if (active) {
      const uint4* upd_v =
          reinterpret_cast<const uint4*>(args.update_partial) + row_u4;
      own_esc = push_escape_sentinel_u4(upd_v[tid]);
      uint4* peer1_tx = static_cast<uint4*>(tbl->push_buf[slot][p1]) +
                        static_cast<size_t>(self) * kChanStrideU4 + row_u4;
      st_volatile_v4_u32(peer1_tx + tid, own_esc);
      if constexpr (WORLD_SIZE == 4) {
        uint4* peer2_tx = static_cast<uint4*>(tbl->push_buf[slot][p2]) +
                          static_cast<size_t>(self) * kChanStrideU4 + row_u4;
        uint4* peer3_tx = static_cast<uint4*>(tbl->push_buf[slot][p3]) +
                          static_cast<size_t>(self) * kChanStrideU4 + row_u4;
        st_volatile_v4_u32(peer2_tx + tid, own_esc);
        st_volatile_v4_u32(peer3_tx + tid, own_esc);
      }
      const uint4* s_in_v =
          reinterpret_cast<const uint4*>(args.streams_in) + st_row_u4;
      s0 = s_in_v[tid];
      s1 = s_in_v[static_cast<size_t>(vec_h) + tid];
      s2 = s_in_v[static_cast<size_t>(2 * vec_h) + tid];
    }

    // 2. Overlap stream logit sigmoid/retention math into SMEM behind NVLink
    //    flight (executed once per CTA).
    if (!coeffs_ready) {
      if (tid < 3) {
        s_w[tid] =
            2.0f * (1.0f / (1.0f + expf(-__ldg(args.write_logit + tid))));
        const float neg_ret =
            1.0f / (1.0f + expf(__ldg(args.retention_logit + tid)));
        s_r[tid] = fmaf(neg_ret, -args.max_forget, 1.0f);
        if constexpr (HAS_READ1) {
          s_f1[tid] = __half2float(__float2half_rn(
              1.0f / (1.0f + expf(-__ldg(args.read_logit1 + tid)))));
        }
        if constexpr (HAS_READ2) {
          s_f2[tid] = __half2float(__float2half_rn(
              1.0f / (1.0f + expf(-__ldg(args.read_logit2 + tid)))));
        }
      }
      __syncthreads();
      coeffs_ready = true;
    }

    // 3 & 4. Poll peers, reset kEmpty, pairwise-symmetric reduce -> upd_h,
    //        update 3 streams + store streams_out, compute mix1[/mix2] & sum_sq.
    uint4 m1_q = make_uint4(0u, 0u, 0u, 0u);
    uint4 m2_q = make_uint4(0u, 0u, 0u, 0u);
    float sum_sq1 = 0.0f;
    float sum_sq2 = 0.0f;
    if (active) {
      const uint4 upd_h = recv_reduce_to_u4_and_reset(row_u4, tid, own_esc);
      wide_res_s3_pair<HAS_READ1, HAS_READ2>(s0.x, s1.x, s2.x, upd_h.x, s_w,
                                             s_r, s_f1, s_f2, m1_q.x, m2_q.x);
      wide_res_s3_pair<HAS_READ1, HAS_READ2>(s0.y, s1.y, s2.y, upd_h.y, s_w,
                                             s_r, s_f1, s_f2, m1_q.y, m2_q.y);
      wide_res_s3_pair<HAS_READ1, HAS_READ2>(s0.z, s1.z, s2.z, upd_h.z, s_w,
                                             s_r, s_f1, s_f2, m1_q.z, m2_q.z);
      wide_res_s3_pair<HAS_READ1, HAS_READ2>(s0.w, s1.w, s2.w, upd_h.w, s_w,
                                             s_r, s_f1, s_f2, m1_q.w, m2_q.w);
      uint4* s_out_v = reinterpret_cast<uint4*>(args.streams_out) + st_row_u4;
      s_out_v[tid] = s0;
      s_out_v[static_cast<size_t>(vec_h) + tid] = s1;
      s_out_v[static_cast<size_t>(2 * vec_h) + tid] = s2;

      if constexpr (HAS_READ1) {
        sum_sq1 = wide_res_sum_sq_u4(m1_q);
      }
      if constexpr (HAS_READ2) {
        sum_sq2 = wide_res_sum_sq_u4(m2_q);
      }
    }

    // 5. 1-barrier block sum reduction (+ post-barrier push_gen commit on last
    //    token) and vectorized RMSNorm scale epilogue.
    if constexpr (HAS_READ1 && HAS_READ2) {
      float tot1 = 0.0f;
      float tot2 = 0.0f;
      fast_block_reduce_sum_pair_xor(sum_sq1, sum_sq2, s_warp_sums, tot1, tot2);
      if (is_last_tok) {
        commit_push_gen_post_barrier();
      }
      if (active) {
        const float inv1 =
            rsqrtf(tot1 / static_cast<float>(args.hidden_size) + args.eps1);
        const float inv2 =
            rsqrtf(tot2 / static_cast<float>(args.hidden_size) + args.eps2);
        const uint4* w1_v = reinterpret_cast<const uint4*>(args.norm_weight1);
        const uint4* w2_v = reinterpret_cast<const uint4*>(args.norm_weight2);
        uint4* o1_v = reinterpret_cast<uint4*>(args.out1) + row_u4;
        uint4* o2_v = reinterpret_cast<uint4*>(args.out2) + row_u4;
        o1_v[tid] = wide_res_scale_rms_u4(m1_q, __ldg(w1_v + tid), inv1);
        o2_v[tid] = wide_res_scale_rms_u4(m2_q, __ldg(w2_v + tid), inv2);
      }
    } else if constexpr (HAS_READ1) {
      const float tot1 = fast_block_reduce_sum_xor(sum_sq1, s_warp_sums);
      if (is_last_tok) {
        commit_push_gen_post_barrier();
      }
      if (active) {
        const float inv1 =
            rsqrtf(tot1 / static_cast<float>(args.hidden_size) + args.eps1);
        const uint4* w1_v = reinterpret_cast<const uint4*>(args.norm_weight1);
        uint4* o1_v = reinterpret_cast<uint4*>(args.out1) + row_u4;
        o1_v[tid] = wide_res_scale_rms_u4(m1_q, __ldg(w1_v + tid), inv1);
      }
    } else {
      __syncthreads();
      if (is_last_tok) {
        commit_push_gen_post_barrier();
      }
    }

    if constexpr (HAS_READ1) {
      if (!is_last_tok) {
        __syncthreads();
      }
    }
  }
}

// ---- Kernel 6c: Zero-Barrier 1-Stage Sentinel-Push AR + Deterministic FP32
// MoE Route-Sum + RMSNorm (SM70, H <= 6144, top_k <= 32, lmem == 0B) ----
template <int WORLD_SIZE>
__global__ __launch_bounds__(768, 1)
void p2p_allreduce_push_moe_route_sum_rms_norm_fp16_kernel(
    const P2PDevTable* __restrict__ tbl, const float* __restrict__ down_f32,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const __half* __restrict__ norm_weight, __half* __restrict__ output,
    int32_t num_tokens, int32_t num_experts, int32_t top_k, int32_t hidden_size,
    float eps, int self) {
  static_assert(WORLD_SIZE == 2 || WORLD_SIZE == 4);
  constexpr size_t kChanStrideU4 = kPushMaxElems >> 3;
  __shared__ float warp_sums[32];

  const uint32_t gen = ld_global_cv_u32(tbl->push_gen) + 1u;
  const uint32_t slot = gen & 1u;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int vec_h = hidden_size >> 3;
  const size_t stride_f4 = static_cast<size_t>(hidden_size >> 2);
  const size_t num_rows = static_cast<size_t>(num_tokens);
  const uint4* weight_v = reinterpret_cast<const uint4*>(norm_weight);
  uint4* self_rx = static_cast<uint4*>(tbl->push_buf[slot][self]);
  const int p1 = (WORLD_SIZE == 2) ? (self ^ 1) : ((self + 1) & 3);
  const int p2 = (WORLD_SIZE == 4) ? ((self + 2) & 3) : 0;
  const int p3 = (WORLD_SIZE == 4) ? ((self + 3) & 3) : 0;

  for (size_t tok = static_cast<size_t>(blockIdx.x); tok < num_rows;
       tok += static_cast<size_t>(gridDim.x)) {
    const size_t row_u4 = tok * static_cast<size_t>(vec_h);
    const bool is_last_tok = (tok + static_cast<size_t>(gridDim.x) >= num_rows);
    const size_t base_slot = tok * static_cast<size_t>(top_k);

    int32_t ke = -1;
    float kw = 0.0f;
    if (lane < top_k) {
      const int32_t e = __ldg(expert_ids + base_slot + lane);
      if (e >= 0 && e < num_experts) {
        ke = e;
        kw = __ldg(expert_weights + base_slot + lane);
      }
    }
    const uint32_t valid_mask = __ballot_sync(0xFFFFFFFFu, ke >= 0);

    const float4* down_f4 = reinterpret_cast<const float4*>(down_f32) +
                            base_slot * stride_f4 +
                            static_cast<size_t>(tid) * 2u;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    if (top_k == 10 && valid_mask == 0x3FFu) {
      const float ws[10] = {
          __shfl_sync(0xFFFFFFFFu, kw, 0), __shfl_sync(0xFFFFFFFFu, kw, 1),
          __shfl_sync(0xFFFFFFFFu, kw, 2), __shfl_sync(0xFFFFFFFFu, kw, 3),
          __shfl_sync(0xFFFFFFFFu, kw, 4), __shfl_sync(0xFFFFFFFFu, kw, 5),
          __shfl_sync(0xFFFFFFFFu, kw, 6), __shfl_sync(0xFFFFFFFFu, kw, 7),
          __shfl_sync(0xFFFFFFFFu, kw, 8), __shfl_sync(0xFFFFFFFFu, kw, 9)};
      if (tid < vec_h) {
        auto fma8 = [&](float w, float4 lo, float4 hi) {
          s0 = fmaf(w, lo.x, s0); s1 = fmaf(w, lo.y, s1);
          s2 = fmaf(w, lo.z, s2); s3 = fmaf(w, lo.w, s3);
          s4 = fmaf(w, hi.x, s4); s5 = fmaf(w, hi.y, s5);
          s6 = fmaf(w, hi.z, s6); s7 = fmaf(w, hi.w, s7);
        };
        float4 c_lo = __ldg(down_f4);
        float4 c_hi = __ldg(down_f4 + 1u);
#pragma unroll
        for (int k = 0; k < 9; ++k) {
          const float4 n_lo = __ldg(down_f4 + static_cast<size_t>(k + 1) * stride_f4);
          const float4 n_hi = __ldg(down_f4 + static_cast<size_t>(k + 1) * stride_f4 + 1u);
          fma8(ws[k], c_lo, c_hi);
          c_lo = n_lo;
          c_hi = n_hi;
        }
        fma8(ws[9], c_lo, c_hi);
      }
    } else {
      for (int k = 0; k < top_k; ++k) {
        const float wk = __shfl_sync(0xFFFFFFFFu, kw, k);
        if (tid < vec_h && ((valid_mask >> k) & 1u)) {
          const float4 lo = __ldg(down_f4 + static_cast<size_t>(k) * stride_f4);
          const float4 hi = __ldg(down_f4 + static_cast<size_t>(k) * stride_f4 + 1u);
          s0 = fmaf(wk, lo.x, s0); s1 = fmaf(wk, lo.y, s1);
          s2 = fmaf(wk, lo.z, s2); s3 = fmaf(wk, lo.w, s3);
          s4 = fmaf(wk, hi.x, s4); s5 = fmaf(wk, hi.y, s5);
          s6 = fmaf(wk, hi.z, s6); s7 = fmaf(wk, hi.w, s7);
        }
      }
    }

    uint4 out_h = make_uint4(0u, 0u, 0u, 0u);
    uint4 vw = make_uint4(0u, 0u, 0u, 0u);
    float sum_sq = 0.0f;
    if (tid < vec_h) {
      const uint4 own_esc = push_escape_sentinel_u4(
          pack_f8_to_u4(s0, s1, s2, s3, s4, s5, s6, s7));
      uint4* peer1_tx = static_cast<uint4*>(tbl->push_buf[slot][p1]) +
                        static_cast<size_t>(self) * kChanStrideU4 + row_u4;
      st_volatile_v4_u32(peer1_tx + tid, own_esc);
      if constexpr (WORLD_SIZE == 4) {
        uint4* peer2_tx = static_cast<uint4*>(tbl->push_buf[slot][p2]) +
                          static_cast<size_t>(self) * kChanStrideU4 + row_u4;
        uint4* peer3_tx = static_cast<uint4*>(tbl->push_buf[slot][p3]) +
                          static_cast<size_t>(self) * kChanStrideU4 + row_u4;
        st_volatile_v4_u32(peer2_tx + tid, own_esc);
        st_volatile_v4_u32(peer3_tx + tid, own_esc);
      }
      vw = __ldg(weight_v + tid);
      float a0, a1, a2, a3, a4, a5, a6, a7;
      p2p_recv_reduce_and_reset_u4<WORLD_SIZE>(self_rx, p1, p2, p3, row_u4, tid,
                                               own_esc, a0, a1, a2, a3, a4, a5,
                                               a6, a7);
      out_h = pack_f8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);
      sum_sq = sum_sq_u4(out_h);
    }

    const float total_sum_sq = fast_block_reduce_sum(sum_sq, warp_sums);
    if (is_last_tok) {
      p2p_commit_push_gen_post_barrier(tbl, gen);
    }
    if (tid < vec_h) {
      const float inv_rms =
          rsqrtf(total_sum_sq / static_cast<float>(hidden_size) + eps);
      reinterpret_cast<uint4*>(output)[row_u4 + tid] =
          norm_scale_u4(out_h, vw, inv_rms, 0.0f);
    }
    if (!is_last_tok) {
      __syncthreads();
    }
  }
}

// ---- Kernel 9: 2-Hop NVLink LL Top-1 Argmax (TP2/TP4, CUDA-Graph Safe) ----
// Exchanges packed {float_bits, int32_id} pairs directly across NVLink in
// log2(WORLD_SIZE) recursive-doubling hops using torn-write-safe 16B LL words
// {v_bits, tag, id, tag} (zero AllGather + zero separate reduce kernel!).
__device__ __forceinline__ bool top1x_better(float v, uint32_t id, float bv,
                                             uint32_t bid) {
  const bool v_nan = (v != v);
  const bool bv_nan = (bv != bv);
  if (v_nan != bv_nan) return !v_nan;
  if (v_nan) return static_cast<int32_t>(id) < static_cast<int32_t>(bid);
  return v > bv ||
         (v == bv && static_cast<int32_t>(id) < static_cast<int32_t>(bid));
}

template <int WORLD_SIZE, bool HOST_MAPPED = false>
__global__ __launch_bounds__(512, 1) void p2p_top1x_argmax_kernel(
    const P2PDevTable* __restrict__ tbl, const uint2* __restrict__ local_packed,
    int32_t* __restrict__ out_ids, int32_t num_rows, int self) {
  static_assert(WORLD_SIZE == 2 || WORLD_SIZE == 4);
  constexpr int kHops = (WORLD_SIZE == 4) ? 2 : 1;
  const int row = static_cast<int>(threadIdx.x);
  // Skip tag == 0u on 32-bit wrap-around (0u is initial zeroed buffer state);
  // advance to 2u so double-buffer parity (tag & 1u) strictly alternates from
  // 0xFFFFFFFFu (par=1) -> 2u (par=0).
  uint32_t tag = ld_global_cv_u32(tbl->top1x_seq) + 1u;
  if (tag == 0u) tag = 2u;
  const uint32_t par = tag & 1u;

  float v = __int_as_float(0x7fc00000);
  uint32_t id = 0x7fffffffu;
  if (row < num_rows) {
    const uint2 p = __ldg(local_packed + row);
    v = __uint_as_float(p.x);
    id = p.y;
  }

  uint4* const self_buf = tbl->top1x_buf[self];
#pragma unroll
  for (int hop = 0; hop < kHops; ++hop) {
    const int partner = self ^ (1 << hop);
    const int slot = static_cast<int>(par * 2u + static_cast<uint32_t>(hop)) *
                         kTop1xMaxRows +
                     row;
    if (row < num_rows) {
      float ov;
      uint32_t oid;
      if constexpr (HOST_MAPPED) {
        uint32_t* const p_tx =
            reinterpret_cast<uint32_t*>(tbl->top1x_buf[partner] + slot);
        st_cg_u32(&p_tx[0], __float_as_uint(v));
        st_cg_u32(&p_tx[2], id);
        __threadfence_system();
        st_release_sys_u32(&p_tx[1], tag);
        st_release_sys_u32(&p_tx[3], tag);
        __threadfence_system();
        const uint32_t* const p_rx =
            reinterpret_cast<const uint32_t*>(self_buf + slot);
        while (ld_acquire_sys_u32(&p_rx[1]) != tag ||
               ld_acquire_sys_u32(&p_rx[3]) != tag) {
        }
        __threadfence_system();
        ov = __uint_as_float(ld_global_cv_u32(&p_rx[0]));
        oid = ld_global_cv_u32(&p_rx[2]);
      } else {
        st_volatile_v4_u32(tbl->top1x_buf[partner] + slot,
                           make_uint4(__float_as_uint(v), tag, id, tag));
        uint4 w;
        do {
          w = ld_volatile_v4_u32(self_buf + slot);
        } while (w.y != tag || w.w != tag);
        ov = __uint_as_float(w.x);
        oid = w.z;
      }
      if (top1x_better(ov, oid, v, id)) {
        v = ov;
        id = oid;
      }
    }
  }
  if (row < num_rows) {
    out_ids[row] = static_cast<int32_t>(id);
  }
  __syncthreads();
  if (row == 0) {
    st_release_sys_u32(tbl->top1x_seq, tag);
  }
}

}  // namespace

OnecatStatus launch_p2p_1stage_push_rms_norm_basic(
    int world_size, int32_t num_tokens, int32_t threads, cudaStream_t cu_stream,
    const P2PDevTable* tbl, __half* hidden_inout, __half* residual_inout,
    const __half* norm_weight, float eps, bool gemma_style, int32_t hidden_size,
    int self) {
  const int32_t grid = std::min<int32_t>(num_tokens, 16);
  if (world_size == 2) {
    p2p_allreduce_push_rms_norm_fp16_kernel<2, false, false>
        <<<grid, threads, 0, cu_stream>>>(tbl, hidden_inout, residual_inout,
                                          norm_weight, nullptr, eps,
                                          gemma_style, num_tokens, hidden_size,
                                          self);
  } else {
    p2p_allreduce_push_rms_norm_fp16_kernel<4, false, false>
        <<<grid, threads, 0, cu_stream>>>(tbl, hidden_inout, residual_inout,
                                          norm_weight, nullptr, eps,
                                          gemma_style, num_tokens, hidden_size,
                                          self);
  }
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

void preload_comm_direct_push_module(int world_size) {
  cudaFuncAttributes attr{};
  if (world_size == 2) {
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_rms_norm_fp16_kernel<2, false, false, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_rms_norm_fp16_kernel<2, false, true, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_rms_norm_fp16_kernel<2, true, false, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_rms_norm_fp16_kernel<2, true, true, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_rms_norm_fp16_kernel<2, false, false, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_rms_norm_fp16_kernel<2, false, true, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_rms_norm_fp16_kernel<2, true, false, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_rms_norm_fp16_kernel<2, true, true, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_wide_res_rmsnorm_fp16_kernel<2, true, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_wide_res_rmsnorm_fp16_kernel<2, true, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_wide_res_rmsnorm_fp16_kernel<2, false, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_moe_route_sum_rms_norm_fp16_kernel<2>);
    (void)cudaFuncGetAttributes(&attr, p2p_top1x_argmax_kernel<2, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_top1x_argmax_kernel<2, true>);
  } else if (world_size == 4) {
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_rms_norm_fp16_kernel<4, false, false, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_rms_norm_fp16_kernel<4, false, true, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_rms_norm_fp16_kernel<4, true, false, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_rms_norm_fp16_kernel<4, true, true, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_rms_norm_fp16_kernel<4, false, false, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_rms_norm_fp16_kernel<4, false, true, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_rms_norm_fp16_kernel<4, true, false, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_rms_norm_fp16_kernel<4, true, true, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_wide_res_rmsnorm_fp16_kernel<4, true, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_wide_res_rmsnorm_fp16_kernel<4, true, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_wide_res_rmsnorm_fp16_kernel<4, false, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_moe_route_sum_rms_norm_fp16_kernel<4>);
    (void)cudaFuncGetAttributes(&attr, p2p_top1x_argmax_kernel<4, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_top1x_argmax_kernel<4, true>);
  }
}

}  // namespace onecat::comm

extern "C" {

// ============================================================================
// Capability-Family Extensions: DirectPush NVLink Mailbox, 1-Stage Recv+K16
// AR+RMSNorm, and Prefill Fused PUSH RS+SP-Residual+RMSNorm+AG
// ============================================================================

OnecatStatus onecat_comm_get_direct_push_mailbox(
    OnecatComm comm, void** out_slot0_peers, void** out_slot1_peers,
    uint32_t** out_push_gen, int32_t* out_world_size, int32_t* out_rank,
    int64_t* out_max_elems) {
  if (!comm || !out_slot0_peers || !out_slot1_peers || !out_push_gen ||
      !out_world_size || !out_rank || !out_max_elems) {
    onecat::detail::set_last_error(
        "onecat_comm_get_direct_push_mailbox: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  for (int i = 0; i < 3; ++i) {
    out_slot0_peers[i] = nullptr;
    out_slot1_peers[i] = nullptr;
  }
  *out_push_gen = nullptr;
  *out_world_size = comm->world_size;
  *out_rank = comm->rank;
  *out_max_elems = 0;

  if (comm->backend != onecat::comm::CommBackend::LOCAL_P2P ||
      !comm->p2p_group || !comm->p2p_group->all_p2p ||
      (comm->world_size != 2 && comm->world_size != 4)) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  auto& g = *comm->p2p_group;
  const int self = comm->rank;
  const int W = g.world_size;
  constexpr size_t kChanStrideU4 = onecat::comm::kPushMaxElems >> 3;

  const int peers[3] = {(W == 2) ? (self ^ 1) : ((self + 1) & 3),
                        (W == 4) ? ((self + 2) & 3) : -1,
                        (W == 4) ? ((self + 3) & 3) : -1};
  const int num_peers = W - 1;
  for (int p = 0; p < num_peers; ++p) {
    const int peer = peers[p];
    out_slot0_peers[p] = static_cast<uint4*>(g.push_buf[0][peer]) +
                         static_cast<size_t>(self) * kChanStrideU4;
    out_slot1_peers[p] = static_cast<uint4*>(g.push_buf[1][peer]) +
                         static_cast<size_t>(self) * kChanStrideU4;
  }
  *out_push_gen = g.push_gen[self];
  *out_max_elems = static_cast<int64_t>(onecat::comm::kPushMaxElems);
  return ONECAT_OK;
}

OnecatStatus onecat_comm_1stage_push_rms_norm_fp16(
    OnecatComm comm, const OnecatCommRmsNormDesc* desc, OnecatStream stream) {
  if (!comm || !desc || !desc->hidden_inout || !desc->norm_weight ||
      desc->num_tokens < 0 || desc->hidden_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_comm_1stage_push_rms_norm_fp16: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  void* hidden_inout = desc->hidden_inout;
  void* residual_inout = desc->residual_inout;
  const void* norm_weight = desc->norm_weight;
  void* k16_output = desc->k16_output;
  const int32_t num_tokens = desc->num_tokens;
  const int32_t hidden_size = desc->hidden_size;
  const float eps = desc->eps;
  const bool gemma_style = desc->gemma_style;
  const bool recv_only = desc->recv_only;
  if (num_tokens == 0) {
    return ONECAT_OK;
  }
  if (comm->backend != onecat::comm::CommBackend::LOCAL_P2P ||
      !comm->p2p_group || !comm->p2p_group->all_p2p) {
    onecat::detail::set_last_error(
        "onecat_comm_1stage_push_rms_norm_fp16: requires full-mesh P2P");
    return ONECAT_ERR_UNSUPPORTED;
  }
  auto& g = *comm->p2p_group;
  const int W = g.world_size;
  const size_t total_elems =
      static_cast<size_t>(num_tokens) * static_cast<size_t>(hidden_size);
  const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(hidden_inout) |
                             reinterpret_cast<uintptr_t>(residual_inout) |
                             reinterpret_cast<uintptr_t>(norm_weight) |
                             reinterpret_cast<uintptr_t>(k16_output);
  if ((W != 2 && W != 4) || ((!recv_only && num_tokens > 64) || num_tokens > 512) ||
      total_elems > onecat::comm::kPushMaxElems || (hidden_size & 15) != 0 ||
      (ptr_bits & 15u) != 0u) {
    onecat::detail::set_last_error(
        "onecat_comm_1stage_push_rms_norm_fp16: unsupported shape/alignment");
    return ONECAT_ERR_UNSUPPORTED;
  }

  onecat::detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const onecat::comm::P2PDevTable* tbl = g.dev_tables[comm->rank];
  const int32_t threads = onecat::comm::choose_push_norm_threads(hidden_size);
  const int self = comm->rank;
  const bool write_k16 = (k16_output != nullptr);

  const int32_t grid = recv_only ? num_tokens : std::min<int32_t>(num_tokens, 64);

#define LAUNCH_1STAGE(WS, RO, WK)                                             \
  onecat::comm::p2p_allreduce_push_rms_norm_fp16_kernel<WS, RO, WK>           \
      <<<grid, threads, 0, cu_stream>>>(                                      \
          tbl, static_cast<__half*>(hidden_inout),                            \
          static_cast<__half*>(residual_inout),                               \
          static_cast<const __half*>(norm_weight),                            \
          static_cast<__half*>(k16_output), eps, gemma_style, num_tokens,     \
          hidden_size, self)

  if (W == 4) {
    if (recv_only) {
      if (write_k16) {
        LAUNCH_1STAGE(4, true, true);
      } else {
        LAUNCH_1STAGE(4, true, false);
      }
    } else {
      if (write_k16) {
        LAUNCH_1STAGE(4, false, true);
      } else {
        LAUNCH_1STAGE(4, false, false);
      }
    }
  } else {
    if (recv_only) {
      if (write_k16) {
        LAUNCH_1STAGE(2, true, true);
      } else {
        LAUNCH_1STAGE(2, true, false);
      }
    } else {
      if (write_k16) {
        LAUNCH_1STAGE(2, false, true);
      } else {
        LAUNCH_1STAGE(2, false, false);
      }
    }
  }
#undef LAUNCH_1STAGE
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

OnecatStatus onecat_comm_1stage_push_rms_norm_fp16_overwrite_res(
    OnecatComm comm, const OnecatCommRmsNormDesc* desc, OnecatStream stream) {
  if (!comm || !desc || !desc->hidden_inout || !desc->norm_weight ||
      desc->num_tokens < 0 || desc->hidden_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_comm_1stage_push_rms_norm_fp16_overwrite_res: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  void* hidden_inout = desc->hidden_inout;
  void* residual_out = desc->residual_inout;
  const void* norm_weight = desc->norm_weight;
  void* k16_output = desc->k16_output;
  const int32_t num_tokens = desc->num_tokens;
  const int32_t hidden_size = desc->hidden_size;
  const float eps = desc->eps;
  const bool gemma_style = desc->gemma_style;
  const bool recv_only = desc->recv_only;
  if (num_tokens == 0) {
    return ONECAT_OK;
  }
  if (comm->backend != onecat::comm::CommBackend::LOCAL_P2P ||
      !comm->p2p_group || !comm->p2p_group->all_p2p) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  auto& g = *comm->p2p_group;
  const int W = g.world_size;
  const size_t total_elems =
      static_cast<size_t>(num_tokens) * static_cast<size_t>(hidden_size);
  const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(hidden_inout) |
                             reinterpret_cast<uintptr_t>(residual_out) |
                             reinterpret_cast<uintptr_t>(norm_weight) |
                             reinterpret_cast<uintptr_t>(k16_output);
  if ((W != 2 && W != 4) || ((!recv_only && num_tokens > 64) || num_tokens > 512) ||
      total_elems > onecat::comm::kPushMaxElems || (hidden_size & 15) != 0 ||
      (ptr_bits & 15u) != 0u) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  onecat::detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const onecat::comm::P2PDevTable* tbl = g.dev_tables[comm->rank];
  const int32_t threads = onecat::comm::choose_push_norm_threads(hidden_size);
  const int self = comm->rank;
  const bool write_k16 = (k16_output != nullptr);

  const int32_t grid = recv_only ? num_tokens : std::min<int32_t>(num_tokens, 64);

#define LAUNCH_1STAGE_OW(WS, RO, WK)                                           \
  onecat::comm::p2p_allreduce_push_rms_norm_fp16_kernel<WS, RO, WK, true>      \
      <<<grid, threads, 0, cu_stream>>>(                                       \
          tbl, static_cast<__half*>(hidden_inout),                             \
          static_cast<__half*>(residual_out),                                  \
          static_cast<const __half*>(norm_weight),                             \
          static_cast<__half*>(k16_output), eps, gemma_style, num_tokens,      \
          hidden_size, self)

  if (W == 4) {
    if (recv_only) {
      if (write_k16) {
        LAUNCH_1STAGE_OW(4, true, true);
      } else {
        LAUNCH_1STAGE_OW(4, true, false);
      }
    } else {
      if (write_k16) {
        LAUNCH_1STAGE_OW(4, false, true);
      } else {
        LAUNCH_1STAGE_OW(4, false, false);
      }
    }
  } else {
    if (recv_only) {
      if (write_k16) {
        LAUNCH_1STAGE_OW(2, true, true);
      } else {
        LAUNCH_1STAGE_OW(2, true, false);
      }
    } else {
      if (write_k16) {
        LAUNCH_1STAGE_OW(2, false, true);
      } else {
        LAUNCH_1STAGE_OW(2, false, false);
      }
    }
  }
#undef LAUNCH_1STAGE_OW
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

OnecatStatus onecat_comm_1stage_push_wide_res_rmsnorm_fp16(
    OnecatComm comm, const OnecatCommWideResDesc* desc, OnecatStream stream) {
  if (!comm || !desc || desc->num_tokens < 0 || desc->hidden_size <= 0 ||
      desc->num_streams < 1) {
    onecat::detail::set_last_error(
        "onecat_comm_1stage_push_wide_res_rmsnorm_fp16: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  if (!desc->streams_in || !desc->streams_out || !desc->update_partial ||
      !desc->write_logit || !desc->retention_logit) {
    onecat::detail::set_last_error(
        "onecat_comm_1stage_push_wide_res_rmsnorm_fp16: null required ptr");
    return ONECAT_ERR_INVALID_ARG;
  }
  if ((desc->read_logit1 != nullptr &&
       (desc->norm_weight1 == nullptr || desc->out1 == nullptr)) ||
      (desc->read_logit2 != nullptr &&
       (desc->norm_weight2 == nullptr || desc->out2 == nullptr))) {
    onecat::detail::set_last_error(
        "onecat_comm_1stage_push_wide_res_rmsnorm_fp16: incomplete read args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (comm->backend != onecat::comm::CommBackend::LOCAL_P2P ||
      !comm->p2p_group || !comm->p2p_group->all_p2p) {
    onecat::detail::set_last_error(
        "onecat_comm_1stage_push_wide_res_rmsnorm_fp16: requires full-mesh P2P");
    return ONECAT_ERR_UNSUPPORTED;
  }

  auto& g = *comm->p2p_group;
  const int W = g.world_size;
  const int32_t num_tokens = desc->num_tokens;
  const int32_t hidden_size = desc->hidden_size;
  const size_t total_elems =
      static_cast<size_t>(num_tokens) * static_cast<size_t>(hidden_size);

  const float* read_logit1 = desc->read_logit1;
  const __half* norm_weight1 = static_cast<const __half*>(desc->norm_weight1);
  __half* out1 = static_cast<__half*>(desc->out1);
  float eps1 = desc->eps1;
  const float* read_logit2 = desc->read_logit2;
  const __half* norm_weight2 = static_cast<const __half*>(desc->norm_weight2);
  __half* out2 = static_cast<__half*>(desc->out2);
  float eps2 = desc->eps2;
  if (read_logit1 == nullptr && read_logit2 != nullptr) {
    read_logit1 = read_logit2;
    norm_weight1 = norm_weight2;
    out1 = out2;
    eps1 = eps2;
    read_logit2 = nullptr;
    norm_weight2 = nullptr;
    out2 = nullptr;
    eps2 = 0.0f;
  }
  const bool has_read1 = (read_logit1 != nullptr);
  const bool has_read2 = (read_logit2 != nullptr);

  const uintptr_t ptr_bits =
      reinterpret_cast<uintptr_t>(desc->streams_in) |
      reinterpret_cast<uintptr_t>(desc->streams_out) |
      reinterpret_cast<uintptr_t>(desc->update_partial) |
      (has_read1 ? (reinterpret_cast<uintptr_t>(norm_weight1) |
                    reinterpret_cast<uintptr_t>(out1))
                 : 0u) |
      (has_read2 ? (reinterpret_cast<uintptr_t>(norm_weight2) |
                    reinterpret_cast<uintptr_t>(out2))
                 : 0u);
  if ((W != 2 && W != 4) || desc->num_streams != 3 || num_tokens > 64 ||
      hidden_size > 6144 || (hidden_size & 7) != 0 ||
      total_elems > onecat::comm::kPushMaxElems || (ptr_bits & 15u) != 0u) {
    onecat::detail::set_last_error(
        "onecat_comm_1stage_push_wide_res_rmsnorm_fp16: unsupported shape/alignment");
    return ONECAT_ERR_UNSUPPORTED;
  }

  onecat::detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const onecat::comm::P2PDevTable* tbl = g.dev_tables[comm->rank];
  const int self = comm->rank;

  const int32_t vec_h = hidden_size >> 3;
  const int32_t threads = std::min<int32_t>(768, ((vec_h + 31) / 32) * 32);
  const int32_t max_grid = (threads <= 384) ? 64 : 32;
  const int32_t grid = std::min<int32_t>(num_tokens, max_grid);

  const onecat::comm::CommWideResArgs args{
      static_cast<const __half*>(desc->streams_in),
      static_cast<__half*>(desc->streams_out),
      static_cast<const __half*>(desc->update_partial),
      desc->write_logit,
      desc->retention_logit,
      has_read1 ? read_logit1 : nullptr,
      has_read1 ? norm_weight1 : nullptr,
      has_read1 ? out1 : nullptr,
      has_read2 ? read_logit2 : nullptr,
      has_read2 ? norm_weight2 : nullptr,
      has_read2 ? out2 : nullptr,
      num_tokens,
      hidden_size,
      desc->max_forget,
      eps1,
      eps2};

#define LAUNCH_1STAGE_WIDERES(WS, R1, R2)                                     \
  onecat::comm::p2p_allreduce_push_wide_res_rmsnorm_fp16_kernel<WS, R1, R2>   \
      <<<grid, threads, 0, cu_stream>>>(tbl, args, self)

  if (W == 4) {
    if (has_read1 && has_read2) {
      LAUNCH_1STAGE_WIDERES(4, true, true);
    } else if (has_read1) {
      LAUNCH_1STAGE_WIDERES(4, true, false);
    } else {
      LAUNCH_1STAGE_WIDERES(4, false, false);
    }
  } else {
    if (has_read1 && has_read2) {
      LAUNCH_1STAGE_WIDERES(2, true, true);
    } else if (has_read1) {
      LAUNCH_1STAGE_WIDERES(2, true, false);
    } else {
      LAUNCH_1STAGE_WIDERES(2, false, false);
    }
  }
#undef LAUNCH_1STAGE_WIDERES
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

OnecatStatus onecat_comm_1stage_push_moe_route_sum_rms_norm_fp16(
    OnecatComm comm, const OnecatCommMoeRouteSumRmsNormDesc* desc,
    OnecatStream stream) {
  if (!comm || !desc || !desc->down_f32 || !desc->expert_ids ||
      !desc->expert_weights || !desc->norm_weight || !desc->output ||
      desc->num_tokens < 0 || desc->num_experts <= 0 || desc->top_k <= 0 ||
      desc->hidden_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_comm_1stage_push_moe_route_sum_rms_norm_fp16: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  if (comm->backend != onecat::comm::CommBackend::LOCAL_P2P ||
      !comm->p2p_group || !comm->p2p_group->all_p2p) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  auto& g = *comm->p2p_group;
  const int W = g.world_size;
  const size_t total_elems = static_cast<size_t>(desc->num_tokens) *
                             static_cast<size_t>(desc->hidden_size);
  const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(desc->down_f32) |
                             reinterpret_cast<uintptr_t>(desc->norm_weight) |
                             reinterpret_cast<uintptr_t>(desc->output);
  if ((W != 2 && W != 4) || desc->num_tokens > 64 || desc->top_k > 32 ||
      desc->hidden_size > 6144 || (desc->hidden_size & 7) != 0 ||
      total_elems > onecat::comm::kPushMaxElems || (ptr_bits & 15u) != 0u) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  onecat::detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const onecat::comm::P2PDevTable* tbl = g.dev_tables[comm->rank];
  const int32_t vec_h = desc->hidden_size >> 3;
  const int32_t threads = std::min<int32_t>(768, ((vec_h + 31) / 32) * 32);
  const int32_t max_grid = (threads <= 384) ? 64 : 32;
  const int32_t grid = std::min<int32_t>(desc->num_tokens, max_grid);
  if (W == 4) {
    onecat::comm::p2p_allreduce_push_moe_route_sum_rms_norm_fp16_kernel<4>
        <<<grid, threads, 0, cu_stream>>>(
            tbl, desc->down_f32, desc->expert_ids, desc->expert_weights,
            static_cast<const __half*>(desc->norm_weight),
            static_cast<__half*>(desc->output), desc->num_tokens,
            desc->num_experts, desc->top_k, desc->hidden_size, desc->eps,
            comm->rank);
  } else {
    onecat::comm::p2p_allreduce_push_moe_route_sum_rms_norm_fp16_kernel<2>
        <<<grid, threads, 0, cu_stream>>>(
            tbl, desc->down_f32, desc->expert_ids, desc->expert_weights,
            static_cast<const __half*>(desc->norm_weight),
            static_cast<__half*>(desc->output), desc->num_tokens,
            desc->num_experts, desc->top_k, desc->hidden_size, desc->eps,
            comm->rank);
  }
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

OnecatStatus onecat_comm_top1x_argmax(OnecatComm comm, const void* local_packed,
                                      int32_t* out_ids, int32_t num_rows,
                                      OnecatStream stream) {
  if (!comm || !local_packed || !out_ids || num_rows < 0) {
    onecat::detail::set_last_error("onecat_comm_top1x_argmax: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_rows == 0) {
    return ONECAT_OK;
  }
  if (comm->backend != onecat::comm::CommBackend::LOCAL_P2P ||
      !comm->p2p_group || !comm->p2p_group->has_device_comm()) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  auto& g = *comm->p2p_group;
  const int W = g.world_size;
  if ((W != 2 && W != 4) || num_rows > onecat::comm::kTop1xMaxRows) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  onecat::detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const onecat::comm::P2PDevTable* tbl = g.dev_tables[comm->rank];
  const int self = comm->rank;

  const int threads =
      (num_rows <= 64) ? 64 : ((num_rows <= 256) ? 256 : 512);
  const auto* lp = static_cast<const uint2*>(local_packed);
  if (W == 4) {
    if (g.host_mapped) {
      onecat::comm::p2p_top1x_argmax_kernel<4, true>
          <<<1, threads, 0, cu_stream>>>(tbl, lp, out_ids, num_rows, self);
    } else {
      onecat::comm::p2p_top1x_argmax_kernel<4, false>
          <<<1, threads, 0, cu_stream>>>(tbl, lp, out_ids, num_rows, self);
    }
  } else {
    if (g.host_mapped) {
      onecat::comm::p2p_top1x_argmax_kernel<2, true>
          <<<1, threads, 0, cu_stream>>>(tbl, lp, out_ids, num_rows, self);
    } else {
      onecat::comm::p2p_top1x_argmax_kernel<2, false>
          <<<1, threads, 0, cu_stream>>>(tbl, lp, out_ids, num_rows, self);
    }
  }
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

}  // extern "C"
