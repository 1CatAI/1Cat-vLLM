// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L1 Fused NVLink P2P AllReduce + Residual + RMSNorm Kernels (SM70).
// SILICON HYGIENE: Zero local-memory spill (lmem == 0), <= 64 regs, 100% AOT sm_70.
#include "comm/nvlink_comm_common.cuh"

#include <cuda.h>
#include <dlfcn.h>

#include <atomic>

namespace onecat::comm {

namespace {

// Query the exact hardware SM count visible to `cu_stream` (supports CUDA 12.5+
// Green Context SM partitions via dlopen("libcuda.so.1"), zero link-time
// dependency on libcuda.so, fail-closed to 16 SMs on unexpected errors).
int32_t query_stream_sm_count(int32_t device_id, cudaStream_t cu_stream) {
  static std::atomic<int32_t> dev_sm_cache[16];
  int32_t dev_sms = 0;
  if (device_id >= 0 && device_id < 16) {
    dev_sms = dev_sm_cache[device_id].load(std::memory_order_relaxed);
  }
  if (dev_sms <= 0) {
    int attr_sms = 0;
    if (cudaDeviceGetAttribute(&attr_sms, cudaDevAttrMultiProcessorCount,
                               device_id) == cudaSuccess &&
        attr_sms > 0) {
      dev_sms = static_cast<int32_t>(attr_sms);
    } else {
      (void)cudaGetLastError();
      dev_sms = 16;
    }
    if (device_id >= 0 && device_id < 16) {
      dev_sm_cache[device_id].store(dev_sms, std::memory_order_relaxed);
    }
  }
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12050
  using StreamGetGreenCtxFn = CUresult (*)(CUstream, CUgreenCtx*);
  using GreenCtxGetDevResourceFn =
      CUresult (*)(CUgreenCtx, CUdevResource*, CUdevResourceType);
  struct GreenQueryApi {
    StreamGetGreenCtxFn stream_get_green_ctx = nullptr;
    GreenCtxGetDevResourceFn green_ctx_get_dev_resource = nullptr;
  };
  static std::once_flag once;
  static GreenQueryApi api;
  std::call_once(once, []() {
    void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (h == nullptr) {
      h = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
    }
    if (h != nullptr) {
      api.stream_get_green_ctx = reinterpret_cast<StreamGetGreenCtxFn>(
          dlsym(h, "cuStreamGetGreenCtx"));
      api.green_ctx_get_dev_resource =
          reinterpret_cast<GreenCtxGetDevResourceFn>(
              dlsym(h, "cuGreenCtxGetDevResource"));
    }
  });
  if (cu_stream != nullptr && api.stream_get_green_ctx != nullptr &&
      api.green_ctx_get_dev_resource != nullptr) {
    CUgreenCtx gctx = nullptr;
    if (api.stream_get_green_ctx(reinterpret_cast<CUstream>(cu_stream),
                                 &gctx) == CUDA_SUCCESS) {
      if (gctx != nullptr) {
        CUdevResource res{};
        if (api.green_ctx_get_dev_resource(gctx, &res,
                                           CU_DEV_RESOURCE_TYPE_SM) ==
                CUDA_SUCCESS &&
            res.sm.smCount > 0u) {
          return static_cast<int32_t>(res.sm.smCount);
        }
        return std::min<int32_t>(dev_sms, 16);
      }
      return dev_sms;
    }
    return std::min<int32_t>(dev_sms, 16);
  }
#else
  (void)cu_stream;
#endif
  return dev_sms;
}

template <typename KernelFn>
int32_t query_kernel_active_per_sm(KernelFn kernel, int32_t threads) {
  int active = 1;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, threads,
                                                    0) != cudaSuccess ||
      active < 1) {
    (void)cudaGetLastError();
    active = 1;
  }
  return static_cast<int32_t>(active);
}

// ---- Kernel 6c: Prefill Fused PUSH ReduceScatter + SP Residual + RMSNorm +
// PUSH AllGather (1-kernel prefill collective replacing RS+AG + separate
// rms_norm_residual_fp16_kernel). Uses Sequence-Parallel residual: each rank
// owns and updates residual_inout rows [rank*tpr .. (rank+1)*tpr) and gathers
// all normalized rows into hidden_inout. ----
template <int WORLD_SIZE>
__global__
__launch_bounds__(512, 1) void p2p_prefill_push_rs_rms_norm_ag_fp16_kernel(
    const P2PDevTable* __restrict__ tbl, __half* __restrict__ hidden_inout,
    __half* __restrict__ residual_inout, const __half* __restrict__ norm_weight,
    float eps, bool gemma_style, int32_t num_tokens, int32_t hidden_size,
    int self) {
  static_assert(WORLD_SIZE == 2 || WORLD_SIZE == 4,
                "prefill push RS+Norm+AG supports WORLD_SIZE 2 or 4");
  const int vec_h = hidden_size >> 3;
  const int total_tpr = num_tokens / WORLD_SIZE;
  const int max_tpr_chunk = static_cast<int>(
      (kStageSlotBytes / sizeof(uint4)) /
      (static_cast<size_t>(WORLD_SIZE - 1) * static_cast<size_t>(vec_h)));
  const float weight_bias = gemma_style ? 1.0f : 0.0f;

  uint4* hidden_v = reinterpret_cast<uint4*>(hidden_inout);
  uint4* res_v = (residual_inout != nullptr)
                     ? reinterpret_cast<uint4*>(residual_inout)
                     : nullptr;
  const uint4* weight_v = reinterpret_cast<const uint4*>(norm_weight);

  // Cache norm weights in registers (up to 2 uint4/thread covers H <= 8192).
  uint4 reg_w0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 reg_w1 = make_uint4(0u, 0u, 0u, 0u);
  if (static_cast<int>(threadIdx.x) < vec_h) {
    reg_w0 = __ldg(weight_v + threadIdx.x);
  }
  if (static_cast<int>(threadIdx.x + blockDim.x) < vec_h) {
    reg_w1 = __ldg(weight_v + threadIdx.x + blockDim.x);
  }

  uint32_t gen = ld_global_cv_u32(tbl->local_gen);

  for (int base_lrow = 0; base_lrow < total_tpr; base_lrow += max_tpr_chunk) {
    ++gen;
    const uint32_t slot = gen & 1u;
    const int cur_tpr = ((total_tpr - base_lrow) < max_tpr_chunk)
                            ? (total_tpr - base_lrow)
                            : max_tpr_chunk;
    const size_t shard_u4 =
        static_cast<size_t>(cur_tpr) * static_cast<size_t>(vec_h);

    // Phase 1: PUSH each peer's owned rows directly into peer's stage_in[slot].
    for (int lrow = static_cast<int>(blockIdx.x); lrow < cur_tpr;
         lrow += static_cast<int>(gridDim.x)) {
#pragma unroll
      for (int s = 1; s < WORLD_SIZE; ++s) {
        const int peer = (self + s) & (WORLD_SIZE - 1);
        const int p_slot = (self < peer) ? self : (self - 1);
        const size_t src_row =
            static_cast<size_t>(peer * total_tpr + base_lrow + lrow) *
            static_cast<size_t>(vec_h);
        const size_t dst_row =
            static_cast<size_t>(p_slot) * shard_u4 +
            static_cast<size_t>(lrow) * static_cast<size_t>(vec_h);
        uint4* peer_in = reinterpret_cast<uint4*>(tbl->stage_in[slot][peer]);
        for (int c = static_cast<int>(threadIdx.x); c < vec_h;
             c += static_cast<int>(blockDim.x)) {
          st_cs_v4_u32(peer_in + dst_row + c, hidden_v[src_row + c]);
        }
      }
    }

    p2p_block_barrier<WORLD_SIZE>(tbl->ready_flags[slot], self, WORLD_SIZE,
                                  gen);

    // Phase 2: Reduce own shard in FP32 + Residual Add + RMSNorm + PUSH AG.
    const uint4* local_in = reinterpret_cast<const uint4*>(tbl->stage_in[slot][self]);
    for (int lrow = static_cast<int>(blockIdx.x); lrow < cur_tpr;
         lrow += static_cast<int>(gridDim.x)) {
      const size_t row_idx =
          static_cast<size_t>(self * total_tpr + base_lrow + lrow);
      const size_t row_u4 = row_idx * static_cast<size_t>(vec_h);
      const size_t lrow_u4 =
          static_cast<size_t>(lrow) * static_cast<size_t>(vec_h);

      uint4 reg_x0 = make_uint4(0u, 0u, 0u, 0u);
      uint4 reg_x1 = make_uint4(0u, 0u, 0u, 0u);
      float sum_sq = 0.0f;

      for (int c = static_cast<int>(threadIdx.x), iter = 0; c < vec_h;
           c += static_cast<int>(blockDim.x), ++iter) {
        const uint4 v0 = hidden_v[row_u4 + c];
        float a0, a1, a2, a3, a4, a5, a6, a7;
        if constexpr (WORLD_SIZE == 2) {
          const uint4 v1 = ld_global_cv_v4_u32(local_in + lrow_u4 + c);
          unpack_u4_to_f8(v0, a0, a1, a2, a3, a4, a5, a6, a7);
          add_u4_to_f8(v1, a0, a1, a2, a3, a4, a5, a6, a7);
        } else {
          const int p1 = (self + 1) & 3;
          const int p2 = (self + 2) & 3;
          const int p3 = (self + 3) & 3;
          const int s1 = (p1 < self) ? p1 : (p1 - 1);
          const int s2 = (p2 < self) ? p2 : (p2 - 1);
          const int s3 = (p3 < self) ? p3 : (p3 - 1);
          const uint4 v1 = ld_global_cv_v4_u32(
              local_in + static_cast<size_t>(s1) * shard_u4 + lrow_u4 + c);
          const uint4 v2 = ld_global_cv_v4_u32(
              local_in + static_cast<size_t>(s2) * shard_u4 + lrow_u4 + c);
          const uint4 v3 = ld_global_cv_v4_u32(
              local_in + static_cast<size_t>(s3) * shard_u4 + lrow_u4 + c);
          reduce4_sym_fp16_u4(v0, v1, v2, v3, a0, a1, a2, a3, a4, a5, a6, a7);
        }

        if (res_v != nullptr) {
          add_u4_to_f8(res_v[row_u4 + c], a0, a1, a2, a3, a4, a5, a6, a7);
        }
        const uint4 out_h = pack_f8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);
        if (res_v != nullptr) {
          res_v[row_u4 + c] = out_h;
        } else if (iter >= 2) {
          hidden_v[row_u4 + c] = out_h;
        }
        if (iter == 0) reg_x0 = out_h;
        if (iter == 1) reg_x1 = out_h;
        sum_sq += sum_sq_u4(out_h);
      }

      const float total_sum_sq = block_reduce_sum(sum_sq);
      const float inv_rms =
          rsqrtf(total_sum_sq / static_cast<float>(hidden_size) + eps);

      for (int c = static_cast<int>(threadIdx.x), iter = 0; c < vec_h;
           c += static_cast<int>(blockDim.x), ++iter) {
        const uint4 x_u4 =
            (iter == 0)
                ? reg_x0
                : ((iter == 1)
                       ? reg_x1
                       : ((res_v != nullptr) ? res_v[row_u4 + c]
                                             : hidden_v[row_u4 + c]));
        const uint4 w_u4 =
            (iter == 0) ? reg_w0 : ((iter == 1) ? reg_w1 : __ldg(weight_v + c));
        const uint4 norm_u4 = norm_scale_u4(x_u4, w_u4, inv_rms, weight_bias);
        hidden_v[row_u4 + c] = norm_u4;
#pragma unroll
        for (int s = 1; s < WORLD_SIZE; ++s) {
          const int peer = (self + s) & (WORLD_SIZE - 1);
          const int p_slot = (self < peer) ? self : (self - 1);
          uint4* peer_out =
              reinterpret_cast<uint4*>(tbl->stage_out[slot][peer]);
          st_cs_v4_u32(
              peer_out + static_cast<size_t>(p_slot) * shard_u4 + lrow_u4 + c,
              norm_u4);
        }
      }
    }

    p2p_block_barrier<WORLD_SIZE>(tbl->gather_flags[slot], self, WORLD_SIZE,
                                  gen);

    // Phase 3: Copy remote peers' normalized shards from local stage_out[slot]
    // into hidden_inout (100% local HBM2 copy @ ~800 GB/s).
    const uint4* local_out =
        reinterpret_cast<const uint4*>(tbl->stage_out[slot][self]);
    for (int lrow = static_cast<int>(blockIdx.x); lrow < cur_tpr;
         lrow += static_cast<int>(gridDim.x)) {
      const size_t lrow_u4 =
          static_cast<size_t>(lrow) * static_cast<size_t>(vec_h);
#pragma unroll
      for (int s = 1; s < WORLD_SIZE; ++s) {
        const int peer = (self + s) & (WORLD_SIZE - 1);
        const int p_slot = (peer < self) ? peer : (peer - 1);
        const size_t dst_row =
            static_cast<size_t>(peer * total_tpr + base_lrow + lrow) *
            static_cast<size_t>(vec_h);
        const size_t src_row = static_cast<size_t>(p_slot) * shard_u4 + lrow_u4;
        for (int c = static_cast<int>(threadIdx.x); c < vec_h;
             c += static_cast<int>(blockDim.x)) {
          hidden_v[dst_row + c] = ld_global_cv_v4_u32(local_out + src_row + c);
        }
      }
    }
  }

  p2p_commit_generation(tbl, gen);
}

// Specialized H=5120 (640 uint4/row) 320-thread 2-CTA/SM prefill PUSH RS+Norm+AG
// (Absorbed from v1.6.1 sm70_27b_prefill.cu: exact 2 unrolled uint4/thread,
//  0 thread waste, st.global.cs remote pushes, __ldcs local staging reads).
template <int WORLD_SIZE>
__global__ __launch_bounds__(320, 2) void p2p_prefill_push_rs_rms_norm_ag_h5120_fp16_kernel(
    const P2PDevTable* __restrict__ tbl, __half* __restrict__ hidden_inout,
    __half* __restrict__ residual_inout, const __half* __restrict__ norm_weight,
    float eps, bool gemma_style, int32_t num_tokens, int self) {
  static_assert(WORLD_SIZE == 2 || WORLD_SIZE == 4);
  constexpr int kVecH = 640;
  constexpr int kT = 320;
  const int tid = static_cast<int>(threadIdx.x);
  const int total_tpr = num_tokens / WORLD_SIZE;
  constexpr int kMaxTprChunk = static_cast<int>(
      (kStageSlotBytes / sizeof(uint4)) /
      (static_cast<size_t>(WORLD_SIZE - 1) * static_cast<size_t>(kVecH)));
  const float weight_bias = gemma_style ? 1.0f : 0.0f;

  uint4* hidden_v = reinterpret_cast<uint4*>(hidden_inout);
  uint4* res_v = (residual_inout != nullptr)
                     ? reinterpret_cast<uint4*>(residual_inout)
                     : nullptr;
  const uint4* weight_v = reinterpret_cast<const uint4*>(norm_weight);
  const uint4 reg_w0 = __ldg(weight_v + tid);
  const uint4 reg_w1 = __ldg(weight_v + tid + kT);

  const int p1 = (self + 1) & (WORLD_SIZE - 1);
  const int p2 = (WORLD_SIZE == 4) ? ((self + 2) & 3) : 0;
  const int p3 = (WORLD_SIZE == 4) ? ((self + 3) & 3) : 0;
  const int s1 = (p1 < self) ? p1 : (p1 - 1);
  const int s2 = (WORLD_SIZE == 4) ? ((p2 < self) ? p2 : (p2 - 1)) : 0;
  const int s3 = (WORLD_SIZE == 4) ? ((p3 < self) ? p3 : (p3 - 1)) : 0;
  const int d1 = (self < p1) ? self : (self - 1);
  const int d2 = (WORLD_SIZE == 4) ? ((self < p2) ? self : (self - 1)) : 0;
  const int d3 = (WORLD_SIZE == 4) ? ((self < p3) ? self : (self - 1)) : 0;
  (void)p2;
  (void)p3;
  (void)s1;
  (void)s2;
  (void)s3;
  (void)d1;
  (void)d2;
  (void)d3;

  uint32_t gen = ld_global_cv_u32(tbl->local_gen);
  const int num_chunks =
      (total_tpr + kMaxTprChunk - 1) / kMaxTprChunk;
  const int tpr_step =
      (num_chunks > 0) ? ((total_tpr + num_chunks - 1) / num_chunks)
                       : kMaxTprChunk;
  const int push_rot = (WORLD_SIZE == 4) ? (static_cast<int>(blockIdx.x) % 3) : 0;
  (void)push_rot;

  for (int base_lrow = 0; base_lrow < total_tpr; base_lrow += tpr_step) {
    ++gen;
    const uint32_t slot = gen & 1u;
    const int cur_tpr = ((total_tpr - base_lrow) < tpr_step)
                            ? (total_tpr - base_lrow)
                            : tpr_step;
    const size_t shard_u4 =
        static_cast<size_t>(cur_tpr) * static_cast<size_t>(kVecH);

    // Phase 1: Peer-staggered cross-peer burst-load (__ldcs) + interleaved
    // streaming PUSH to peers' stage_in[slot] to prevent 3-to-1 NVLink incast.
    if constexpr (WORLD_SIZE == 4) {
      const int qp1 = (push_rot == 0) ? p1 : ((push_rot == 1) ? p2 : p3);
      const int qp2 = (push_rot == 0) ? p2 : ((push_rot == 1) ? p3 : p1);
      const int qp3 = (push_rot == 0) ? p3 : ((push_rot == 1) ? p1 : p2);
      const int qd1 = (push_rot == 0) ? d1 : ((push_rot == 1) ? d2 : d3);
      const int qd2 = (push_rot == 0) ? d2 : ((push_rot == 1) ? d3 : d1);
      const int qd3 = (push_rot == 0) ? d3 : ((push_rot == 1) ? d1 : d2);
      uint4* const p1_in = reinterpret_cast<uint4*>(tbl->stage_in[slot][qp1]) +
                           static_cast<size_t>(qd1) * shard_u4;
      uint4* const p2_in = reinterpret_cast<uint4*>(tbl->stage_in[slot][qp2]) +
                           static_cast<size_t>(qd2) * shard_u4;
      uint4* const p3_in = reinterpret_cast<uint4*>(tbl->stage_in[slot][qp3]) +
                           static_cast<size_t>(qd3) * shard_u4;
      const size_t base1 = static_cast<size_t>(qp1 * total_tpr + base_lrow);
      const size_t base2 = static_cast<size_t>(qp2 * total_tpr + base_lrow);
      const size_t base3 = static_cast<size_t>(qp3 * total_tpr + base_lrow);
      for (int lrow = static_cast<int>(blockIdx.x); lrow < cur_tpr;
           lrow += static_cast<int>(gridDim.x)) {
        const size_t lrow_u4 =
            static_cast<size_t>(lrow) * static_cast<size_t>(kVecH);
        const size_t src1 =
            (base1 + static_cast<size_t>(lrow)) * static_cast<size_t>(kVecH);
        const size_t src2 =
            (base2 + static_cast<size_t>(lrow)) * static_cast<size_t>(kVecH);
        const size_t src3 =
            (base3 + static_cast<size_t>(lrow)) * static_cast<size_t>(kVecH);
        const uint4 a1 = __ldcs(hidden_v + src1 + tid);
        const uint4 a2 = __ldcs(hidden_v + src2 + tid);
        const uint4 a3 = __ldcs(hidden_v + src3 + tid);
        const uint4 b1 = __ldcs(hidden_v + src1 + tid + kT);
        const uint4 b2 = __ldcs(hidden_v + src2 + tid + kT);
        const uint4 b3 = __ldcs(hidden_v + src3 + tid + kT);
        st_cs_v4_u32(p1_in + lrow_u4 + tid, a1);
        st_cs_v4_u32(p2_in + lrow_u4 + tid, a2);
        st_cs_v4_u32(p3_in + lrow_u4 + tid, a3);
        st_cs_v4_u32(p1_in + lrow_u4 + tid + kT, b1);
        st_cs_v4_u32(p2_in + lrow_u4 + tid + kT, b2);
        st_cs_v4_u32(p3_in + lrow_u4 + tid + kT, b3);
      }
    } else {
      uint4* const p1_in = reinterpret_cast<uint4*>(tbl->stage_in[slot][p1]);
      const size_t base1 = static_cast<size_t>(p1 * total_tpr + base_lrow);
      for (int lrow = static_cast<int>(blockIdx.x); lrow < cur_tpr;
           lrow += static_cast<int>(gridDim.x)) {
        const size_t lrow_u4 =
            static_cast<size_t>(lrow) * static_cast<size_t>(kVecH);
        const size_t src1 =
            (base1 + static_cast<size_t>(lrow)) * static_cast<size_t>(kVecH);
        const uint4 a1 = __ldcs(hidden_v + src1 + tid);
        const uint4 b1 = __ldcs(hidden_v + src1 + tid + kT);
        st_cs_v4_u32(p1_in + lrow_u4 + tid, a1);
        st_cs_v4_u32(p1_in + lrow_u4 + tid + kT, b1);
      }
    }

    p2p_block_barrier<WORLD_SIZE>(tbl->ready_flags[slot], self, WORLD_SIZE,
                                  gen);

    // Phase 2: Reduce own shard (bit-exact order) + Residual Add + RMSNorm +
    // Peer-staggered interleaved PUSH AG.
    const uint4* local_in =
        reinterpret_cast<const uint4*>(tbl->stage_in[slot][self]);
    const uint4* const in1 =
        (WORLD_SIZE == 4) ? (local_in + static_cast<size_t>(s1) * shard_u4)
                          : local_in;
    const uint4* const in2 =
        (WORLD_SIZE == 4) ? (local_in + static_cast<size_t>(s2) * shard_u4)
                          : local_in;
    const uint4* const in3 =
        (WORLD_SIZE == 4) ? (local_in + static_cast<size_t>(s3) * shard_u4)
                          : local_in;
    const int op1 = (WORLD_SIZE == 4)
                        ? ((push_rot == 0) ? p1 : ((push_rot == 1) ? p2 : p3))
                        : p1;
    const int op2 = (WORLD_SIZE == 4)
                        ? ((push_rot == 0) ? p2 : ((push_rot == 1) ? p3 : p1))
                        : 0;
    const int op3 = (WORLD_SIZE == 4)
                        ? ((push_rot == 0) ? p3 : ((push_rot == 1) ? p1 : p2))
                        : 0;
    const int od1 = (WORLD_SIZE == 4)
                        ? ((push_rot == 0) ? d1 : ((push_rot == 1) ? d2 : d3))
                        : d1;
    const int od2 = (WORLD_SIZE == 4)
                        ? ((push_rot == 0) ? d2 : ((push_rot == 1) ? d3 : d1))
                        : 0;
    const int od3 = (WORLD_SIZE == 4)
                        ? ((push_rot == 0) ? d3 : ((push_rot == 1) ? d1 : d2))
                        : 0;
    uint4* const p1_out = reinterpret_cast<uint4*>(tbl->stage_out[slot][op1]) +
                          static_cast<size_t>(od1) * shard_u4;
    uint4* const p2_out =
        (WORLD_SIZE == 4)
            ? (reinterpret_cast<uint4*>(tbl->stage_out[slot][op2]) +
               static_cast<size_t>(od2) * shard_u4)
            : nullptr;
    uint4* const p3_out =
        (WORLD_SIZE == 4)
            ? (reinterpret_cast<uint4*>(tbl->stage_out[slot][op3]) +
               static_cast<size_t>(od3) * shard_u4)
            : nullptr;
    (void)in2;
    (void)in3;
    (void)p2_out;
    (void)p3_out;

    for (int lrow = static_cast<int>(blockIdx.x); lrow < cur_tpr;
         lrow += static_cast<int>(gridDim.x)) {
      const size_t row_u4 =
          static_cast<size_t>(self * total_tpr + base_lrow + lrow) *
          static_cast<size_t>(kVecH);
      const size_t lrow_u4 =
          static_cast<size_t>(lrow) * static_cast<size_t>(kVecH);

      auto reduce_vec = [&](int c) -> uint4 {
        const uint4 v0 = __ldcs(hidden_v + row_u4 + c);
        const uint4 vr = (res_v != nullptr) ? res_v[row_u4 + c]
                                            : make_uint4(0u, 0u, 0u, 0u);
        float a0, a1, a2, a3, a4, a5, a6, a7;
        if constexpr (WORLD_SIZE == 2) {
          const uint4 v1 = ld_global_cv_v4_u32(in1 + lrow_u4 + c);
          unpack_u4_to_f8(v0, a0, a1, a2, a3, a4, a5, a6, a7);
          add_u4_to_f8(v1, a0, a1, a2, a3, a4, a5, a6, a7);
        } else {
          const uint4 v1 = ld_global_cv_v4_u32(in1 + lrow_u4 + c);
          const uint4 v2 = ld_global_cv_v4_u32(in2 + lrow_u4 + c);
          const uint4 v3 = ld_global_cv_v4_u32(in3 + lrow_u4 + c);
          reduce4_sym_fp16_u4(v0, v1, v2, v3, a0, a1, a2, a3, a4, a5, a6, a7);
        }
        if (res_v != nullptr) {
          add_u4_to_f8(vr, a0, a1, a2, a3, a4, a5, a6, a7);
        }
        const uint4 out_h = pack_f8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);
        if (res_v != nullptr) {
          res_v[row_u4 + c] = out_h;
        }
        return out_h;
      };

      const uint4 reg_x0 = reduce_vec(tid);
      const uint4 reg_x1 = reduce_vec(tid + kT);
      const float sum_sq = sum_sq_u4(reg_x0) + sum_sq_u4(reg_x1);

      const float total_sum_sq = block_reduce_sum(sum_sq);
      const float inv_rms = rsqrtf(total_sum_sq / 5120.0f + eps);

      const uint4 norm0 = norm_scale_u4(reg_x0, reg_w0, inv_rms, weight_bias);
      const uint4 norm1 = norm_scale_u4(reg_x1, reg_w1, inv_rms, weight_bias);
      hidden_v[row_u4 + tid] = norm0;
      hidden_v[row_u4 + tid + kT] = norm1;
      if constexpr (WORLD_SIZE == 4) {
        st_cs_v4_u32(p1_out + lrow_u4 + tid, norm0);
        st_cs_v4_u32(p2_out + lrow_u4 + tid, norm0);
        st_cs_v4_u32(p3_out + lrow_u4 + tid, norm0);
        st_cs_v4_u32(p1_out + lrow_u4 + tid + kT, norm1);
        st_cs_v4_u32(p2_out + lrow_u4 + tid + kT, norm1);
        st_cs_v4_u32(p3_out + lrow_u4 + tid + kT, norm1);
      } else {
        st_cs_v4_u32(p1_out + lrow_u4 + tid, norm0);
        st_cs_v4_u32(p1_out + lrow_u4 + tid + kT, norm1);
      }
    }

    p2p_block_barrier<WORLD_SIZE>(tbl->gather_flags[slot], self, WORLD_SIZE,
                                  gen);

    // Phase 3: Pipelined burst copy of remote peers' normalized shards into
    // hidden_inout (bypass L1 via ld.global.cv so reused double-buffered slots
    // never observe stale peer data on Volta SM70).
    const uint4* local_out =
        reinterpret_cast<const uint4*>(tbl->stage_out[slot][self]);
    if constexpr (WORLD_SIZE == 4) {
      const uint4* const out1 = local_out + static_cast<size_t>(s1) * shard_u4;
      const uint4* const out2 = local_out + static_cast<size_t>(s2) * shard_u4;
      const uint4* const out3 = local_out + static_cast<size_t>(s3) * shard_u4;
      const size_t base1 = static_cast<size_t>(p1 * total_tpr + base_lrow);
      const size_t base2 = static_cast<size_t>(p2 * total_tpr + base_lrow);
      const size_t base3 = static_cast<size_t>(p3 * total_tpr + base_lrow);
      for (int lrow = static_cast<int>(blockIdx.x); lrow < cur_tpr;
           lrow += static_cast<int>(gridDim.x)) {
        const size_t lrow_u4 =
            static_cast<size_t>(lrow) * static_cast<size_t>(kVecH);
        const size_t dst1 =
            (base1 + static_cast<size_t>(lrow)) * static_cast<size_t>(kVecH);
        const size_t dst2 =
            (base2 + static_cast<size_t>(lrow)) * static_cast<size_t>(kVecH);
        const size_t dst3 =
            (base3 + static_cast<size_t>(lrow)) * static_cast<size_t>(kVecH);
        const uint4 u1a = ld_global_cv_v4_u32(out1 + lrow_u4 + tid);
        const uint4 u2a = ld_global_cv_v4_u32(out2 + lrow_u4 + tid);
        const uint4 u3a = ld_global_cv_v4_u32(out3 + lrow_u4 + tid);
        const uint4 u1b = ld_global_cv_v4_u32(out1 + lrow_u4 + tid + kT);
        const uint4 u2b = ld_global_cv_v4_u32(out2 + lrow_u4 + tid + kT);
        const uint4 u3b = ld_global_cv_v4_u32(out3 + lrow_u4 + tid + kT);
        st_cs_v4_u32(hidden_v + dst1 + tid, u1a);
        st_cs_v4_u32(hidden_v + dst2 + tid, u2a);
        st_cs_v4_u32(hidden_v + dst3 + tid, u3a);
        st_cs_v4_u32(hidden_v + dst1 + tid + kT, u1b);
        st_cs_v4_u32(hidden_v + dst2 + tid + kT, u2b);
        st_cs_v4_u32(hidden_v + dst3 + tid + kT, u3b);
      }
    } else {
      const size_t base1 = static_cast<size_t>(p1 * total_tpr + base_lrow);
      for (int lrow = static_cast<int>(blockIdx.x); lrow < cur_tpr;
           lrow += static_cast<int>(gridDim.x)) {
        const size_t lrow_u4 =
            static_cast<size_t>(lrow) * static_cast<size_t>(kVecH);
        const size_t dst1 =
            (base1 + static_cast<size_t>(lrow)) * static_cast<size_t>(kVecH);
        const uint4 u1a = ld_global_cv_v4_u32(local_out + lrow_u4 + tid);
        const uint4 u1b = ld_global_cv_v4_u32(local_out + lrow_u4 + tid + kT);
        st_cs_v4_u32(hidden_v + dst1 + tid, u1a);
        st_cs_v4_u32(hidden_v + dst1 + tid + kT, u1b);
      }
    }
  }

  p2p_commit_generation(tbl, gen);
}

// ---- Kernel 6b: Barrier-Based Fused P2P AR + Residual + RMSNorm FP16 ----
// Handles W == 8, generic W, large M (65..128), and unaligned/odd hidden_size.

template <int WORLD_SIZE, bool VEC16>
__global__ void p2p_allreduce_rms_norm_fp16_kernel(
    const P2PDevTable* __restrict__ tbl, __half* __restrict__ hidden_inout,
    __half* __restrict__ residual_inout, const __half* __restrict__ norm_weight,
    float eps, bool gemma_style, int32_t hidden_size, int self,
    int world_size) {
  const uint32_t gen = ld_global_cv_u32(tbl->local_gen) + 1u;
  const uint32_t slot = gen & 1u;

  const size_t tok = static_cast<size_t>(blockIdx.x);
  const size_t row_off = tok * static_cast<size_t>(hidden_size);
  const float weight_bias = gemma_style ? 1.0f : 0.0f;

  if constexpr (VEC16) {
    const int vec_h = hidden_size >> 3;
    const size_t row_u4 = row_off >> 3;
    uint4* self_stage_v =
        reinterpret_cast<uint4*>(tbl->stage_in[slot][self]) + row_u4;
    uint4* hidden_v = reinterpret_cast<uint4*>(hidden_inout) + row_u4;
    uint4* res_v = (residual_inout != nullptr)
                       ? (reinterpret_cast<uint4*>(residual_inout) + row_u4)
                       : nullptr;
    uint4* mid_v = (res_v != nullptr) ? res_v : hidden_v;
    const uint4* weight_v = reinterpret_cast<const uint4*>(norm_weight);

    for (int i = threadIdx.x; i < vec_h; i += blockDim.x) {
      self_stage_v[i] = hidden_v[i];
    }

    p2p_block_barrier<WORLD_SIZE>(tbl->ready_flags[slot], self, world_size,
                                  gen);

    uint4 reg_x0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 reg_x1 = make_uint4(0u, 0u, 0u, 0u);
    float sum_sq = 0.0f;

    for (int i = threadIdx.x, iter = 0; i < vec_h; i += blockDim.x, ++iter) {
      float a0, a1, a2, a3, a4, a5, a6, a7;
      p2p_load_reduce_fp16_v4<WORLD_SIZE>(tbl->stage_in[slot], row_u4 + i, self,
                                          world_size, a0, a1, a2, a3, a4, a5,
                                          a6, a7);
      if (res_v != nullptr) {
        add_u4_to_f8(res_v[i], a0, a1, a2, a3, a4, a5, a6, a7);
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

    const float total_sum_sq = block_reduce_sum(sum_sq);
    const float inv_rms =
        rsqrtf(total_sum_sq / static_cast<float>(hidden_size) + eps);

    for (int i = threadIdx.x, iter = 0; i < vec_h; i += blockDim.x, ++iter) {
      const uint4 x_u4 =
          (iter == 0) ? reg_x0 : ((iter == 1) ? reg_x1 : mid_v[i]);
      hidden_v[i] =
          norm_scale_u4(x_u4, __ldg(weight_v + i), inv_rms, weight_bias);
    }
  } else {
    uint16_t* self_stage_row =
        reinterpret_cast<uint16_t*>(tbl->stage_in[slot][self]) + row_off;
    const uint16_t* hidden_row_u16 =
        reinterpret_cast<const uint16_t*>(hidden_inout + row_off);
    for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
      self_stage_row[d] = hidden_row_u16[d];
    }

    p2p_block_barrier<WORLD_SIZE>(tbl->ready_flags[slot], self, world_size,
                                  gen);

    __half* target_mid = (residual_inout != nullptr)
                             ? (residual_inout + row_off)
                             : (hidden_inout + row_off);
    float sum_sq = 0.0f;
    const int W = (WORLD_SIZE > 0) ? WORLD_SIZE : world_size;

    for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
      float acc = 0.0f;
      for (int p = 0; p < W; ++p) {
        const uint16_t* peer_row =
            reinterpret_cast<const uint16_t*>(tbl->stage_in[slot][p]) + row_off;
        const uint16_t raw =
            (p == self) ? peer_row[d] : ld_global_cv_u16(&peer_row[d]);
        acc += __half2float(u16_to_half(raw));
      }
      if (residual_inout != nullptr) {
        acc += __half2float(residual_inout[row_off + d]);
      }
      const __half h_val = __float2half_rn(acc);
      target_mid[d] = h_val;
      const float f_val = __half2float(h_val);
      sum_sq += f_val * f_val;
    }

    const float total_sum_sq = block_reduce_sum(sum_sq);
    const float inv_rms =
        rsqrtf(total_sum_sq / static_cast<float>(hidden_size) + eps);

    __half* hidden_row = hidden_inout + row_off;
    for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
      const float x = __half2float(target_mid[d]);
      const float w = __half2float(norm_weight[d]) + weight_bias;
      hidden_row[d] = __float2half_rn(x * inv_rms * w);
    }
  }

  p2p_commit_generation(tbl, gen);
}

// ---- Kernel 7: Standalone Residual Add + RMSNorm FP16 (vectorized, lmem==0)
// ----

template <bool VEC16>
__global__ void rms_norm_residual_fp16_kernel(
    __half* __restrict__ hidden_inout, __half* __restrict__ residual_inout,
    const __half* __restrict__ norm_weight, float eps, bool gemma_style,
    int32_t hidden_size) {
  const size_t row_off =
      static_cast<size_t>(blockIdx.x) * static_cast<size_t>(hidden_size);
  const float weight_bias = gemma_style ? 1.0f : 0.0f;

  if constexpr (VEC16) {
    const int vec_h = hidden_size >> 3;
    const size_t row_u4 = row_off >> 3;
    uint4* hidden_v = reinterpret_cast<uint4*>(hidden_inout) + row_u4;
    uint4* res_v = (residual_inout != nullptr)
                       ? (reinterpret_cast<uint4*>(residual_inout) + row_u4)
                       : nullptr;
    uint4* mid_v = (res_v != nullptr) ? res_v : hidden_v;
    const uint4* weight_v = reinterpret_cast<const uint4*>(norm_weight);

    uint4 reg_x0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 reg_x1 = make_uint4(0u, 0u, 0u, 0u);
    float sum_sq = 0.0f;

    for (int i = threadIdx.x, iter = 0; i < vec_h; i += blockDim.x, ++iter) {
      uint4 h_u4 = hidden_v[i];
      if (res_v != nullptr) {
        float a0, a1, a2, a3, a4, a5, a6, a7;
        unpack_u4_to_f8(h_u4, a0, a1, a2, a3, a4, a5, a6, a7);
        add_u4_to_f8(res_v[i], a0, a1, a2, a3, a4, a5, a6, a7);
        h_u4 = pack_f8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);
        res_v[i] = h_u4;
      }
      if (iter == 0) reg_x0 = h_u4;
      if (iter == 1) reg_x1 = h_u4;
      sum_sq += sum_sq_u4(h_u4);
    }

    const float total_sum_sq = block_reduce_sum(sum_sq);
    const float inv_rms =
        rsqrtf(total_sum_sq / static_cast<float>(hidden_size) + eps);

    for (int i = threadIdx.x, iter = 0; i < vec_h; i += blockDim.x, ++iter) {
      const uint4 x_u4 =
          (iter == 0) ? reg_x0 : ((iter == 1) ? reg_x1 : mid_v[i]);
      hidden_v[i] =
          norm_scale_u4(x_u4, __ldg(weight_v + i), inv_rms, weight_bias);
    }
  } else {
    __half* hidden_row = hidden_inout + row_off;
    __half* res_row =
        (residual_inout != nullptr) ? (residual_inout + row_off) : nullptr;
    __half* mid_row = (res_row != nullptr) ? res_row : hidden_row;

    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
      float val = __half2float(hidden_row[d]);
      if (res_row != nullptr) {
        val += __half2float(res_row[d]);
        const __half h_val = __float2half_rn(val);
        res_row[d] = h_val;
        val = __half2float(h_val);
      }
      sum_sq += val * val;
    }

    const float total_sum_sq = block_reduce_sum(sum_sq);
    const float inv_rms =
        rsqrtf(total_sum_sq / static_cast<float>(hidden_size) + eps);

    for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
      const float x = __half2float(mid_row[d]);
      const float w = __half2float(norm_weight[d]) + weight_bias;
      hidden_row[d] = __float2half_rn(x * inv_rms * w);
    }
  }
}


template <bool VEC16>
void dispatch_ar_rms_norm_fp16(int world_size, int num_tokens, int threads,
                               cudaStream_t stream, const P2PDevTable* tbl,
                               __half* hidden_inout, __half* residual_inout,
                               const __half* norm_weight, float eps,
                               bool gemma_style, int32_t hidden_size,
                               int self) {
  switch (world_size) {
    case 2:
      p2p_allreduce_rms_norm_fp16_kernel<2, VEC16>
          <<<num_tokens, threads, 0, stream>>>(
              tbl, hidden_inout, residual_inout, norm_weight, eps, gemma_style,
              hidden_size, self, 2);
      break;
    case 4:
      p2p_allreduce_rms_norm_fp16_kernel<4, VEC16>
          <<<num_tokens, threads, 0, stream>>>(
              tbl, hidden_inout, residual_inout, norm_weight, eps, gemma_style,
              hidden_size, self, 4);
      break;
    case 8:
      p2p_allreduce_rms_norm_fp16_kernel<8, VEC16>
          <<<num_tokens, threads, 0, stream>>>(
              tbl, hidden_inout, residual_inout, norm_weight, eps, gemma_style,
              hidden_size, self, 8);
      break;
    default:
      p2p_allreduce_rms_norm_fp16_kernel<0, VEC16>
          <<<num_tokens, threads, 0, stream>>>(
              tbl, hidden_inout, residual_inout, norm_weight, eps, gemma_style,
              hidden_size, self, world_size);
      break;
  }
}


}  // namespace

OnecatStatus launch_rms_norm_residual_fp16(
    int32_t device_id, void* hidden_inout, void* residual_inout,
    const void* norm_weight, float eps, bool gemma_style, int32_t num_tokens,
    int32_t hidden_size, OnecatStream stream) {
  if (num_tokens == 0) {
    return ONECAT_OK;
  }
  detail::ScopedDevice sd(device_id);
  ONECAT_CUDA_CHECK(sd.err);

  const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(hidden_inout) |
                             reinterpret_cast<uintptr_t>(residual_inout) |
                             reinterpret_cast<uintptr_t>(norm_weight);
  const bool can_vec16 = ((hidden_size & 7) == 0) && ((ptr_bits & 15u) == 0u);
  const int32_t threads = choose_norm_threads(hidden_size, can_vec16);
  cudaStream_t cu_stream = detail::unwrap_stream(stream);
  if (can_vec16) {
    rms_norm_residual_fp16_kernel<true><<<num_tokens, threads, 0, cu_stream>>>(
        static_cast<__half*>(hidden_inout),
        static_cast<__half*>(residual_inout),
        static_cast<const __half*>(norm_weight), eps, gemma_style, hidden_size);
  } else {
    rms_norm_residual_fp16_kernel<false><<<num_tokens, threads, 0, cu_stream>>>(
        static_cast<__half*>(hidden_inout),
        static_cast<__half*>(residual_inout),
        static_cast<const __half*>(norm_weight), eps, gemma_style, hidden_size);
  }
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

OnecatStatus p2p_all_reduce_rms_norm_fp16(OnecatComm comm, void* hidden_inout,
                                          void* residual_inout,
                                          const void* norm_weight, float eps,
                                          bool gemma_style, int32_t num_tokens,
                                          int32_t hidden_size,
                                          OnecatStream stream) {
  if (num_tokens == 0) {
    return ONECAT_OK;
  }
  auto& g = *comm->p2p_group;
  const size_t total_elems =
      static_cast<size_t>(num_tokens) * static_cast<size_t>(hidden_size);
  const int W = g.world_size;
  const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(hidden_inout) |
                             reinterpret_cast<uintptr_t>(residual_inout) |
                             reinterpret_cast<uintptr_t>(norm_weight);
  const bool can_vec16 = ((hidden_size & 7) == 0) && ((ptr_bits & 15u) == 0u);

  // Fast path 1: Zero-barrier 1-stage sentinel-push fused AR+Residual+RMSNorm
  // for TP2/TP4 decode/MTP (M <= 64, total_elems <= 327,680, 16B aligned).
  if (g.has_device_comm() && (W == 2 || W == 4) && can_vec16 &&
      num_tokens <= 64 && total_elems <= kPushMaxElems) {
    detail::ScopedDevice sd(comm->device_id);
    ONECAT_CUDA_CHECK(sd.err);

    cudaStream_t cu_stream = detail::unwrap_stream(stream);
    const P2PDevTable* tbl = g.dev_tables[comm->rank];
    const int32_t threads = choose_push_norm_threads(hidden_size);
    const int self = comm->rank;

    return launch_p2p_1stage_push_rms_norm_basic(
        W, num_tokens, threads, cu_stream, tbl,
        static_cast<__half*>(hidden_inout),
        static_cast<__half*>(residual_inout),
        static_cast<const __half*>(norm_weight), eps, gemma_style, hidden_size,
        self);
  }

  // Fast path 2: Barrier-based fused P2P AR+Residual+RMSNorm (<= 16 CTAs so all
  // CTAs stay simultaneously resident even inside 16-SM Restricted Green Contexts).
  if (g.has_device_comm() && num_tokens <= 16 &&
      total_elems * sizeof(__half) <= kStageSlotBytes) {
    detail::ScopedDevice sd(comm->device_id);
    ONECAT_CUDA_CHECK(sd.err);

    cudaStream_t cu_stream = detail::unwrap_stream(stream);
    const P2PDevTable* tbl = g.dev_tables[comm->rank];
    const int32_t threads = choose_norm_threads(hidden_size, can_vec16);
    const int self = comm->rank;

    if (can_vec16) {
      dispatch_ar_rms_norm_fp16<true>(W, num_tokens, threads, cu_stream, tbl,
                                      static_cast<__half*>(hidden_inout),
                                      static_cast<__half*>(residual_inout),
                                      static_cast<const __half*>(norm_weight),
                                      eps, gemma_style, hidden_size, self);
    } else {
      dispatch_ar_rms_norm_fp16<false>(W, num_tokens, threads, cu_stream, tbl,
                                       static_cast<__half*>(hidden_inout),
                                       static_cast<__half*>(residual_inout),
                                       static_cast<const __half*>(norm_weight),
                                       eps, gemma_style, hidden_size, self);
    }
    ONECAT_CUDA_CHECK(cudaGetLastError());
    return ONECAT_OK;
  }

  // Large batch or non-P2P topology: single-launch RS+AG + vectorized RMSNorm.
  OnecatStatus st = p2p_all_reduce(comm, hidden_inout, hidden_inout,
                                   total_elems, ONECAT_DTYPE_FP16, stream);
  if (st != ONECAT_OK) {
    return st;
  }
  return launch_rms_norm_residual_fp16(
      comm->device_id, hidden_inout, residual_inout, norm_weight, eps,
      gemma_style, num_tokens, hidden_size, stream);
}

void preload_comm_fused_norm_module(int world_size) {
  cudaFuncAttributes attr{};
  (void)cudaFuncGetAttributes(&attr, rms_norm_residual_fp16_kernel<true>);
  (void)cudaFuncGetAttributes(&attr, rms_norm_residual_fp16_kernel<false>);
  if (world_size == 2) {
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_rms_norm_fp16_kernel<2, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_rms_norm_fp16_kernel<2, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_prefill_push_rs_rms_norm_ag_fp16_kernel<2>);
    (void)cudaFuncGetAttributes(&attr, p2p_prefill_push_rs_rms_norm_ag_h5120_fp16_kernel<2>);
  } else if (world_size == 4) {
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_rms_norm_fp16_kernel<4, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_rms_norm_fp16_kernel<4, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_prefill_push_rs_rms_norm_ag_fp16_kernel<4>);
    (void)cudaFuncGetAttributes(&attr, p2p_prefill_push_rs_rms_norm_ag_h5120_fp16_kernel<4>);
  } else if (world_size == 8) {
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_rms_norm_fp16_kernel<8, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_rms_norm_fp16_kernel<8, false>);
  } else {
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_rms_norm_fp16_kernel<0, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_rms_norm_fp16_kernel<0, false>);
  }
}

}  // namespace onecat::comm

extern "C" {

OnecatStatus onecat_comm_prefill_push_rs_rms_norm_ag_fp16(
    OnecatComm comm, const OnecatCommRmsNormDesc* desc, OnecatStream stream) {
  if (!comm || !desc || !desc->hidden_inout || !desc->norm_weight ||
      desc->num_tokens < 0 || desc->hidden_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_comm_prefill_push_rs_rms_norm_ag_fp16: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  void* hidden_inout = desc->hidden_inout;
  void* residual_inout = desc->residual_inout;
  const void* norm_weight = desc->norm_weight;
  const int32_t num_tokens = desc->num_tokens;
  const int32_t hidden_size = desc->hidden_size;
  const float eps = desc->eps;
  const bool gemma_style = desc->gemma_style;
  if (num_tokens == 0) {
    return ONECAT_OK;
  }
  if (comm->backend != onecat::comm::CommBackend::LOCAL_P2P ||
      !comm->p2p_group || !comm->p2p_group->has_device_comm()) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  auto& g = *comm->p2p_group;
  const int W = g.world_size;
  const size_t total_bytes =
      static_cast<size_t>(num_tokens) * static_cast<size_t>(hidden_size) *
      sizeof(__half);
  if (g.pcie_p2p && W == 4 &&
      total_bytes > onecat::comm::kPciePairwiseThresholdBytes) {
    // Route large prefill (>256 KiB) on PCIe Switch through congestion-free
    // Pairwise Butterfly AllReduce + standalone RMSNorm instead of 3-to-1 push.
    return ONECAT_ERR_UNSUPPORTED;
  }
  const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(hidden_inout) |
                             reinterpret_cast<uintptr_t>(residual_inout) |
                             reinterpret_cast<uintptr_t>(norm_weight);
  if ((W != 2 && W != 4) || (num_tokens % W) != 0 || (hidden_size & 7) != 0 ||
      hidden_size > 8192 || (ptr_bits & 15u) != 0u) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  onecat::detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const onecat::comm::P2PDevTable* tbl = g.dev_tables[comm->rank];
  const int self = comm->rank;
  const int total_tpr = num_tokens / W;
  const int32_t stream_sms =
      onecat::comm::query_stream_sm_count(comm->device_id, cu_stream);
  if (hidden_size == 5120) {
    // Size grid to the exact co-resident CTA capacity of `cu_stream` (supports
    // 80-SM full GPU, 48/32-SM Dense Green Contexts, and 16-SM partitions) so
    // inter-rank barriers stay 100% deadlock-free while saturating all SMs.
    if (W == 4) {
      static std::atomic<int32_t> occ4{0};
      int32_t active = occ4.load(std::memory_order_relaxed);
      if (active <= 0) {
        active = onecat::comm::query_kernel_active_per_sm(
            onecat::comm::p2p_prefill_push_rs_rms_norm_ag_h5120_fp16_kernel<4>,
            320);
        occ4.store(active, std::memory_order_relaxed);
      }
      const int32_t max_blocks = std::min<int32_t>(
          onecat::comm::kMaxBarrierBlocks, stream_sms * active);
      const int32_t blocks =
          std::max<int32_t>(1, std::min<int32_t>(total_tpr, max_blocks));
      onecat::comm::p2p_prefill_push_rs_rms_norm_ag_h5120_fp16_kernel<4>
          <<<blocks, 320, 0, cu_stream>>>(
              tbl, static_cast<__half*>(hidden_inout),
              static_cast<__half*>(residual_inout),
              static_cast<const __half*>(norm_weight), eps, gemma_style,
              num_tokens, self);
    } else {
      static std::atomic<int32_t> occ2{0};
      int32_t active = occ2.load(std::memory_order_relaxed);
      if (active <= 0) {
        active = onecat::comm::query_kernel_active_per_sm(
            onecat::comm::p2p_prefill_push_rs_rms_norm_ag_h5120_fp16_kernel<2>,
            320);
        occ2.store(active, std::memory_order_relaxed);
      }
      const int32_t max_blocks = std::min<int32_t>(
          onecat::comm::kMaxBarrierBlocks, stream_sms * active);
      const int32_t blocks =
          std::max<int32_t>(1, std::min<int32_t>(total_tpr, max_blocks));
      onecat::comm::p2p_prefill_push_rs_rms_norm_ag_h5120_fp16_kernel<2>
          <<<blocks, 320, 0, cu_stream>>>(
              tbl, static_cast<__half*>(hidden_inout),
              static_cast<__half*>(residual_inout),
              static_cast<const __half*>(norm_weight), eps, gemma_style,
              num_tokens, self);
    }
    ONECAT_CUDA_CHECK(cudaGetLastError());
    return ONECAT_OK;
  }

  const int32_t max_blocks = std::min<int32_t>(
      std::min<int32_t>(onecat::comm::kMaxBarrierBlocks, 64), stream_sms);
  const int32_t blocks =
      std::max<int32_t>(1, std::min<int32_t>(total_tpr, max_blocks));
  const int32_t threads = onecat::comm::choose_norm_threads(hidden_size, true);

  if (W == 4) {
    onecat::comm::p2p_prefill_push_rs_rms_norm_ag_fp16_kernel<4>
        <<<blocks, threads, 0, cu_stream>>>(
            tbl, static_cast<__half*>(hidden_inout),
            static_cast<__half*>(residual_inout),
            static_cast<const __half*>(norm_weight), eps, gemma_style,
            num_tokens, hidden_size, self);
  } else {
    onecat::comm::p2p_prefill_push_rs_rms_norm_ag_fp16_kernel<2>
        <<<blocks, threads, 0, cu_stream>>>(
            tbl, static_cast<__half*>(hidden_inout),
            static_cast<__half*>(residual_inout),
            static_cast<const __half*>(norm_weight), eps, gemma_style,
            num_tokens, hidden_size, self);
  }
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

}  // extern "C"
