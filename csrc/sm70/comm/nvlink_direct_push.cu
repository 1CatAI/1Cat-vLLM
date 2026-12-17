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
  const uint4 kEmpty =
      make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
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
    if constexpr (WORLD_SIZE == 2) {
      uint4* rx1 =
          self_rx + static_cast<size_t>(p1) * kChanStrideU4 + row_u4 + col_i;
      uint4 v1;
      do {
        v1 = ld_volatile_v4_u32(rx1);
      } while (push_has_sentinel_u4(v1));
      st_cg_v4_u32(rx1, kEmpty);
      unpack_u4_to_f8(own_esc, a0, a1, a2, a3, a4, a5, a6, a7);
      add_u4_to_f8(v1, a0, a1, a2, a3, a4, a5, a6, a7);
    } else {
      uint4* rx1 =
          self_rx + static_cast<size_t>(p1) * kChanStrideU4 + row_u4 + col_i;
      uint4* rx2 =
          self_rx + static_cast<size_t>(p2) * kChanStrideU4 + row_u4 + col_i;
      uint4* rx3 =
          self_rx + static_cast<size_t>(p3) * kChanStrideU4 + row_u4 + col_i;
      // Fast path: issue all 3 peer volatile loads concurrently without
      // compiler memory-clobber serialization, then immediately emit early
      // st.cg sentinel resets overlapped behind reduce4_sym + RMSNorm.
      uint4 v1 = ld_vol_v4_noclob(rx1);
      uint4 v2 = ld_vol_v4_noclob(rx2);
      uint4 v3 = ld_vol_v4_noclob(rx3);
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
      reduce4_sym_fp16_u4(own_esc, v1, v2, v3, a0, a1, a2, a3, a4, a5, a6, a7);
    }
  };

  auto commit_push_gen_post_barrier = [&]() {
    if (tid == 0) {
      if (gridDim.x == 1u) {
        st_cg_u32(tbl->push_gen, gen);
      } else if (atomicAdd(tbl->push_done_counter, 1u) == gridDim.x - 1u) {
        st_cg_u32(tbl->push_done_counter, 0u);
        st_cg_u32(tbl->push_gen, gen);
      }
    }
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

template <int WORLD_SIZE>
__global__ __launch_bounds__(512, 1) void p2p_top1x_argmax_kernel(
    const P2PDevTable* __restrict__ tbl, const uint2* __restrict__ local_packed,
    int32_t* __restrict__ out_ids, int32_t num_rows, int self) {
  static_assert(WORLD_SIZE == 2 || WORLD_SIZE == 4);
  constexpr int kHops = (WORLD_SIZE == 4) ? 2 : 1;
  const int row = static_cast<int>(threadIdx.x);
  const uint32_t tag = ld_global_cv_u32(tbl->top1x_seq) + 1u;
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
      st_volatile_v4_u32(tbl->top1x_buf[partner] + slot,
                         make_uint4(__float_as_uint(v), tag, id, tag));
      uint4 w;
      do {
        w = ld_volatile_v4_u32(self_buf + slot);
      } while (w.y != tag || w.w != tag);
      const float ov = __uint_as_float(w.x);
      if (top1x_better(ov, w.z, v, id)) {
        v = ov;
        id = w.z;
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
    (void)cudaFuncGetAttributes(&attr, p2p_top1x_argmax_kernel<2>);
  } else if (world_size == 4) {
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_rms_norm_fp16_kernel<4, false, false, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_rms_norm_fp16_kernel<4, false, true, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_rms_norm_fp16_kernel<4, true, false, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_rms_norm_fp16_kernel<4, true, true, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_rms_norm_fp16_kernel<4, false, false, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_rms_norm_fp16_kernel<4, false, true, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_rms_norm_fp16_kernel<4, true, false, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_rms_norm_fp16_kernel<4, true, true, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_top1x_argmax_kernel<4>);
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
      !comm->p2p_group ||
      !(recv_only ? comm->p2p_group->all_p2p
                  : comm->p2p_group->has_device_comm())) {
    onecat::detail::set_last_error(
        "onecat_comm_1stage_push_rms_norm_fp16: requires local device comm");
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

  const int32_t grid = recv_only ? num_tokens : std::min<int32_t>(num_tokens, 16);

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
  if (!comm || !desc || !desc->hidden_inout || !desc->residual_inout ||
      !desc->norm_weight || desc->num_tokens < 0 || desc->hidden_size <= 0) {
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
      !comm->p2p_group ||
      !(recv_only ? comm->p2p_group->all_p2p
                  : comm->p2p_group->has_device_comm())) {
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

  const int32_t grid = recv_only ? num_tokens : std::min<int32_t>(num_tokens, 16);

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
  if (W == 4) {
    onecat::comm::p2p_top1x_argmax_kernel<4><<<1, threads, 0, cu_stream>>>(
        tbl, static_cast<const uint2*>(local_packed), out_ids, num_rows, self);
  } else {
    onecat::comm::p2p_top1x_argmax_kernel<2><<<1, threads, 0, cu_stream>>>(
        tbl, static_cast<const uint2*>(local_packed), out_ids, num_rows, self);
  }
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

}  // extern "C"
