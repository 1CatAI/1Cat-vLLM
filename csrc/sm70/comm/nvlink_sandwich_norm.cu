// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — L1 DirectPush 1-Stage Sentinel-Push AR + Fused Sandwich-RMSNorm (SM70).
//
// Fuses:
//   1. 1-stage zero-barrier sentinel-push AllReduce (or DirectPush receive-only)
//   2. Post-sublayer RMSNorm (`post_norm_weight`, `post_eps`, optional `1+w` centered offset)
//   3. Residual add in FP32 (`residual_inout = fp16(residual_inout + post_normed)`)
//   4. Next pre-sublayer RMSNorm (`next_norm_weight`, `next_eps`, optional `1+w` centered offset)
//   5. Optional K16-packed activation twin output (`k16_output`) for M = 9..40 QPN2/QPN8 GEMMs
//
// For all H <= 8192 (vec_h <= 1024), executes in a single uint4/thread pass with zero
// intermediate HBM traffic for the post-normed tensor and only 2 block barriers (dual
// warp_sums buffers avoid cross-barrier SMEM hazards).
// SILICON HYGIENE: Zero local-memory spill (lmem == 0), <= 64 regs, 100% AOT sm_70.

#include "comm/nvlink_comm_common.cuh"

namespace onecat::comm {

namespace {

inline int32_t choose_sandwich_norm_threads(int32_t hidden_size) {
  const int32_t vec_h = hidden_size >> 3;
  if (vec_h <= 128) return 128;
  if (vec_h <= 256) return 256;
  if (vec_h <= 512) return 512;
  if (vec_h <= 1024) return (vec_h + 31) & ~31;
  return 512;
}

template <int WORLD_SIZE, bool RECV_ONLY, bool WRITE_K16>
__global__ __launch_bounds__(1024, 1) void p2p_allreduce_push_sandwich_norm_fp16_kernel(
    const P2PDevTable* __restrict__ tbl, __half* __restrict__ hidden_inout,
    __half* __restrict__ residual_inout,
    const __half* __restrict__ post_norm_weight,
    const __half* __restrict__ next_norm_weight, __half* __restrict__ k16_output,
    float post_eps, float next_eps, float post_bias, float next_bias,
    int32_t num_tokens, int32_t hidden_size, int self) {
  static_assert(WORLD_SIZE == 2 || WORLD_SIZE == 4,
                "1-stage sentinel push supports WORLD_SIZE 2 or 4");
  constexpr size_t kChanStrideU4 = kPushMaxElems >> 3;
  __shared__ float warp_sums1[32];
  __shared__ float warp_sums2[32];

  const uint32_t gen = ld_global_cv_u32(tbl->push_gen) + 1u;
  const uint32_t slot = gen & 1u;

  const int tid = static_cast<int>(threadIdx.x);
  const int vec_h = hidden_size >> 3;
  const size_t num_rows = static_cast<size_t>(num_tokens);
  const float inv_h = 1.0f / static_cast<float>(hidden_size);
  const uint4* post_w_v = reinterpret_cast<const uint4*>(post_norm_weight);
  const uint4* next_w_v = reinterpret_cast<const uint4*>(next_norm_weight);
  uint4* k16_v = WRITE_K16 ? reinterpret_cast<uint4*>(k16_output) : nullptr;

  uint4* self_rx = static_cast<uint4*>(tbl->push_buf[slot][self]);
  const int p1 = (WORLD_SIZE == 2) ? (self ^ 1) : ((self + 1) & 3);
  const int p2 = (WORLD_SIZE == 4) ? ((self + 2) & 3) : 0;
  const int p3 = (WORLD_SIZE == 4) ? ((self + 3) & 3) : 0;

  const bool single_iter = (vec_h <= static_cast<int>(blockDim.x));
  for (size_t tok = static_cast<size_t>(blockIdx.x); tok < num_rows;
       tok += static_cast<size_t>(gridDim.x)) {
    const size_t row_u4 = tok * static_cast<size_t>(vec_h);
    const bool is_last_tok = (tok + static_cast<size_t>(gridDim.x) >= num_rows);
    uint4* hidden_v = reinterpret_cast<uint4*>(hidden_inout) + row_u4;
    uint4* res_v = reinterpret_cast<uint4*>(residual_inout) + row_u4;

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

    if (single_iter) {
      uint4 x_u4 = make_uint4(0u, 0u, 0u, 0u);
      uint4 vr = make_uint4(0u, 0u, 0u, 0u);
      uint4 vw = make_uint4(0u, 0u, 0u, 0u);
      float sum_sq1 = 0.0f;
      if (tid < vec_h) {
        const uint4 own_esc = push_escape_sentinel_u4(hidden_v[tid]);
        if constexpr (!RECV_ONLY) {
          st_volatile_v4_u32(peer1_tx + tid, own_esc);
          if constexpr (WORLD_SIZE == 4) {
            st_volatile_v4_u32(peer2_tx + tid, own_esc);
            st_volatile_v4_u32(peer3_tx + tid, own_esc);
          }
        }
        vr = res_v[tid];
        vw = __ldg(post_w_v + tid);
        float a0, a1, a2, a3, a4, a5, a6, a7;
        p2p_recv_reduce_and_reset_u4<WORLD_SIZE>(
            self_rx, p1, p2, p3, row_u4, tid, own_esc, a0, a1, a2, a3, a4, a5,
            a6, a7);
        x_u4 = pack_f8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);
        sum_sq1 = sum_sq_u4(x_u4);
      }

      const float tot1 = fast_block_reduce_sum(sum_sq1, warp_sums1);
      if (is_last_tok) {
        p2p_commit_push_gen_post_barrier(tbl, gen);
      }
      const float inv_rms1 = rsqrtf(tot1 * inv_h + post_eps);

      float sum_sq2 = 0.0f;
      if (tid < vec_h) {
        const uint4 post_u4 = norm_scale_u4(x_u4, vw, inv_rms1, post_bias);
        vw = __ldg(next_w_v + tid);
        x_u4 = ll_ar_sum2<true>(vr, post_u4);
        res_v[tid] = x_u4;
        sum_sq2 = sum_sq_u4(x_u4);
      }

      const float tot2 = fast_block_reduce_sum(sum_sq2, warp_sums2);
      const float inv_rms2 = rsqrtf(tot2 * inv_h + next_eps);

      if (tid < vec_h) {
        const uint4 out_u4 = norm_scale_u4(x_u4, vw, inv_rms2, next_bias);
        hidden_v[tid] = out_u4;
        if constexpr (WRITE_K16) {
          const size_t k16_idx =
              (static_cast<size_t>(tid >> 1) * num_rows + tok) * 2u +
              static_cast<size_t>(tid & 1);
          k16_v[k16_idx] = out_u4;
        }
      }
    } else {
      float sum_sq1 = 0.0f;
      for (int i = tid; i < vec_h; i += static_cast<int>(blockDim.x)) {
        const uint4 own_esc = push_escape_sentinel_u4(hidden_v[i]);
        if constexpr (!RECV_ONLY) {
          st_volatile_v4_u32(peer1_tx + i, own_esc);
          if constexpr (WORLD_SIZE == 4) {
            st_volatile_v4_u32(peer2_tx + i, own_esc);
            st_volatile_v4_u32(peer3_tx + i, own_esc);
          }
        }
        float a0, a1, a2, a3, a4, a5, a6, a7;
        p2p_recv_reduce_and_reset_u4<WORLD_SIZE>(
            self_rx, p1, p2, p3, row_u4, i, own_esc, a0, a1, a2, a3, a4, a5, a6,
            a7);
        const uint4 x_u4 = pack_f8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);
        hidden_v[i] = x_u4;
        sum_sq1 += sum_sq_u4(x_u4);
      }

      const float tot1 = fast_block_reduce_sum(sum_sq1, warp_sums1);
      if (is_last_tok) {
        p2p_commit_push_gen_post_barrier(tbl, gen);
      }
      const float inv_rms1 = rsqrtf(tot1 * inv_h + post_eps);

      float sum_sq2 = 0.0f;
      for (int i = tid; i < vec_h; i += static_cast<int>(blockDim.x)) {
        const uint4 post_u4 =
            norm_scale_u4(hidden_v[i], __ldg(post_w_v + i), inv_rms1, post_bias);
        const uint4 r_new = ll_ar_sum2<true>(res_v[i], post_u4);
        res_v[i] = r_new;
        sum_sq2 += sum_sq_u4(r_new);
      }

      const float tot2 = fast_block_reduce_sum(sum_sq2, warp_sums2);
      const float inv_rms2 = rsqrtf(tot2 * inv_h + next_eps);

      for (int i = tid; i < vec_h; i += static_cast<int>(blockDim.x)) {
        const uint4 out_u4 =
            norm_scale_u4(res_v[i], __ldg(next_w_v + i), inv_rms2, next_bias);
        hidden_v[i] = out_u4;
        if constexpr (WRITE_K16) {
          const size_t k16_idx =
              (static_cast<size_t>(i >> 1) * num_rows + tok) * 2u +
              static_cast<size_t>(i & 1);
          k16_v[k16_idx] = out_u4;
        }
      }
    }

    if (!is_last_tok) {
      __syncthreads();
    }
  }
}

}  // namespace

void preload_comm_sandwich_norm_module(int world_size) {
  cudaFuncAttributes attr{};
  if (world_size == 2) {
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_sandwich_norm_fp16_kernel<2, false, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_sandwich_norm_fp16_kernel<2, false, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_sandwich_norm_fp16_kernel<2, true, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_sandwich_norm_fp16_kernel<2, true, true>);
  } else if (world_size == 4) {
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_sandwich_norm_fp16_kernel<4, false, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_sandwich_norm_fp16_kernel<4, false, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_sandwich_norm_fp16_kernel<4, true, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_sandwich_norm_fp16_kernel<4, true, true>);
  }
}

}  // namespace onecat::comm

extern "C" OnecatStatus onecat_comm_1stage_push_sandwich_norm_fp16(
    OnecatComm comm, const OnecatCommSandwichNormDesc* desc,
    OnecatStream stream) {
  if (!comm || !desc || !desc->hidden_inout || !desc->residual_inout ||
      !desc->post_norm_weight || !desc->next_norm_weight ||
      desc->num_tokens < 0 || desc->hidden_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_comm_1stage_push_sandwich_norm_fp16: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  if (comm->backend != onecat::comm::CommBackend::LOCAL_P2P ||
      !comm->p2p_group || !comm->p2p_group->all_p2p) {
    onecat::detail::set_last_error(
        "onecat_comm_1stage_push_sandwich_norm_fp16: requires full-mesh P2P");
    return ONECAT_ERR_UNSUPPORTED;
  }
  auto& g = *comm->p2p_group;
  const int W = g.world_size;
  const size_t total_elems =
      static_cast<size_t>(desc->num_tokens) * static_cast<size_t>(desc->hidden_size);
  const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(desc->hidden_inout) |
                             reinterpret_cast<uintptr_t>(desc->residual_inout) |
                             reinterpret_cast<uintptr_t>(desc->post_norm_weight) |
                             reinterpret_cast<uintptr_t>(desc->next_norm_weight) |
                             reinterpret_cast<uintptr_t>(desc->k16_output);
  if ((W != 2 && W != 4) ||
      ((!desc->recv_only && desc->num_tokens > 64) || desc->num_tokens > 512) ||
      total_elems > onecat::comm::kPushMaxElems || (desc->hidden_size & 15) != 0 ||
      (ptr_bits & 15u) != 0u) {
    onecat::detail::set_last_error(
        "onecat_comm_1stage_push_sandwich_norm_fp16: unsupported shape/alignment");
    return ONECAT_ERR_UNSUPPORTED;
  }

  onecat::detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const onecat::comm::P2PDevTable* tbl = g.dev_tables[comm->rank];
  const int32_t threads = onecat::comm::choose_sandwich_norm_threads(desc->hidden_size);
  const int32_t grid =
      desc->recv_only ? desc->num_tokens : std::min<int32_t>(desc->num_tokens, 16);
  const float post_bias = desc->post_gemma_style ? 1.0f : 0.0f;
  const float next_bias = desc->next_gemma_style ? 1.0f : 0.0f;
  const bool wk = (desc->k16_output != nullptr);

#define LAUNCH_SANDWICH(WS, RO, WK)                                            \
  onecat::comm::p2p_allreduce_push_sandwich_norm_fp16_kernel<WS, RO, WK>       \
      <<<grid, threads, 0, cu_stream>>>(                                       \
          tbl, static_cast<__half*>(desc->hidden_inout),                       \
          static_cast<__half*>(desc->residual_inout),                          \
          static_cast<const __half*>(desc->post_norm_weight),                  \
          static_cast<const __half*>(desc->next_norm_weight),                  \
          static_cast<__half*>(desc->k16_output), desc->post_eps,              \
          desc->next_eps, post_bias, next_bias, desc->num_tokens,              \
          desc->hidden_size, comm->rank)

  if (W == 4) {
    if (desc->recv_only) {
      if (wk) LAUNCH_SANDWICH(4, true, true);
      else LAUNCH_SANDWICH(4, true, false);
    } else {
      if (wk) LAUNCH_SANDWICH(4, false, true);
      else LAUNCH_SANDWICH(4, false, false);
    }
  } else {
    if (desc->recv_only) {
      if (wk) LAUNCH_SANDWICH(2, true, true);
      else LAUNCH_SANDWICH(2, true, false);
    } else {
      if (wk) LAUNCH_SANDWICH(2, false, true);
      else LAUNCH_SANDWICH(2, false, false);
    }
  }
#undef LAUNCH_SANDWICH
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}
