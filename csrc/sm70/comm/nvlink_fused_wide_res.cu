// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L1 Sequence-Parallel Prefill NVLink P2P ReduceScatter +
// 3-Stream Wide-Residual + Optional Dual-Read RMSNorm + AllGather (SM70).
//
// Each TP rank owns and updates ONLY `[rank*tpr .. (rank+1)*tpr)` rows of the
// 3-stream wide-residual buffer (4x lower HBM traffic on TP4 across all 80
// Mistral 5 trunk sublayers!) and gathers normalized `out1` (and optional
// shortcut `out2`) across peers in a single fused kernel launch.
// SILICON HYGIENE: Zero local-memory spill (lmem == 0), <= 64 regs, 100% AOT sm_70.
#include "comm/nvlink_comm_common.cuh"

#include <cuda.h>
#include <dlfcn.h>

#include <atomic>

namespace onecat::comm {

namespace {

int32_t query_wide_res_stream_sms(int32_t device_id, cudaStream_t cu_stream) {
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

struct PrefillWideResArgs {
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

static __device__ __forceinline__ float wr_sum_sq_u4(uint4 v) {
  const float2 f0 = __half22float2(u32_to_half2(v.x));
  const float2 f1 = __half22float2(u32_to_half2(v.y));
  const float2 f2 = __half22float2(u32_to_half2(v.z));
  const float2 f3 = __half22float2(u32_to_half2(v.w));
  return fmaf(f0.x, f0.x,
              fmaf(f0.y, f0.y,
                   fmaf(f1.x, f1.x,
                        fmaf(f1.y, f1.y,
                             fmaf(f2.x, f2.x,
                                  fmaf(f2.y, f2.y,
                                       fmaf(f3.x, f3.x, f3.y * f3.y)))))));
}

static __device__ __forceinline__ uint32_t wr_scale_rms_pair_u32(
    uint32_t xb, uint32_t wb, float inv_rms) {
  const float2 xf = __half22float2(u32_to_half2(xb));
  const float2 wf = __half22float2(u32_to_half2(wb));
  return half2_to_u32(
      __floats2half2_rn(xf.x * inv_rms * wf.x, xf.y * inv_rms * wf.y));
}

static __device__ __forceinline__ uint4 wr_scale_rms_u4(uint4 xv, uint4 wv,
                                                        float inv_rms) {
  return make_uint4(wr_scale_rms_pair_u32(xv.x, wv.x, inv_rms),
                    wr_scale_rms_pair_u32(xv.y, wv.y, inv_rms),
                    wr_scale_rms_pair_u32(xv.z, wv.z, inv_rms),
                    wr_scale_rms_pair_u32(xv.w, wv.w, inv_rms));
}

template <bool HAS_READ1, bool HAS_READ2>
static __device__ __forceinline__ void wr_stream_step(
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
static __device__ __forceinline__ void wr_s3_pair(
    uint32_t& x0, uint32_t& x1, uint32_t& x2, uint32_t upd_word,
    const float* s_w, const float* s_r, const float* s_f1, const float* s_f2,
    uint32_t& m1_out, uint32_t& m2_out) {
  const float2 u = __half22float2(u32_to_half2(upd_word));
  float m1a = 0.0f, m1b = 0.0f;
  float m2a = 0.0f, m2b = 0.0f;
  wr_stream_step<HAS_READ1, HAS_READ2>(x0, u.x, u.y, s_w[0], s_r[0],
                                       HAS_READ1 ? s_f1[0] : 0.0f,
                                       HAS_READ2 ? s_f2[0] : 0.0f, m1a, m1b,
                                       m2a, m2b);
  wr_stream_step<HAS_READ1, HAS_READ2>(x1, u.x, u.y, s_w[1], s_r[1],
                                       HAS_READ1 ? s_f1[1] : 0.0f,
                                       HAS_READ2 ? s_f2[1] : 0.0f, m1a, m1b,
                                       m2a, m2b);
  wr_stream_step<HAS_READ1, HAS_READ2>(x2, u.x, u.y, s_w[2], s_r[2],
                                       HAS_READ1 ? s_f1[2] : 0.0f,
                                       HAS_READ2 ? s_f2[2] : 0.0f, m1a, m1b,
                                       m2a, m2b);
  if constexpr (HAS_READ1) {
    m1_out = half2_to_u32(__floats2half2_rn(m1a, m1b));
  }
  if constexpr (HAS_READ2) {
    m2_out = half2_to_u32(__floats2half2_rn(m2a, m2b));
  }
}

static __device__ __forceinline__ void wr_block_reduce_pair(
    float s1, float s2, float* s_warp, float& out1, float& out2) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int nwarps = static_cast<int>(blockDim.x) >> 5;
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, mask);
    s2 += __shfl_xor_sync(0xFFFFFFFFu, s2, mask);
  }
  if (lane == 0) {
    s_warp[warp] = s1;
    s_warp[32 + warp] = s2;
  }
  __syncthreads();
  if (warp == 0) {
    float v1 = (lane < nwarps) ? s_warp[lane] : 0.0f;
    float v2 = (lane < nwarps) ? s_warp[32 + lane] : 0.0f;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
      v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
    }
    if (lane == 0) {
      s_warp[0] = v1;
      s_warp[32] = v2;
    }
  }
  __syncthreads();
  out1 = s_warp[0];
  out2 = s_warp[32];
}

// Sequence-parallel prefill PUSH RS + 3-stream Wide-Res + RMSNorm + PUSH AG.
// Uses 384 threads (2 CTAs/SM on V100) -> 1 uint4/thread at H=3072 (exact
// Mistral 5 hidden_size) and 2 uint4/thread up to H=6144. Zero lmem spill.
template <int WORLD_SIZE, bool HAS_READ1, bool HAS_READ2>
__global__
__launch_bounds__(384, 1) void p2p_prefill_push_rs_wide_res_rmsnorm_ag_kernel(
    const P2PDevTable* __restrict__ tbl, PrefillWideResArgs args, int self) {
  static_assert(WORLD_SIZE == 2 || WORLD_SIZE == 4);
  static_assert(!HAS_READ2 || HAS_READ1);

  __shared__ float s_w[3];
  __shared__ float s_r[3];
  __shared__ float s_f1[3];
  __shared__ float s_f2[3];
  __shared__ float s_warp[64];
  __shared__ uint4 s_m1[HAS_READ1 ? 768 : 1];
  __shared__ uint4 s_m2[HAS_READ2 ? 768 : 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int vec_h = args.hidden_size >> 3;
  const int total_tpr = args.num_tokens / WORLD_SIZE;
  constexpr size_t kOutMult = HAS_READ2 ? 2u : 1u;
  const int max_tpr_chunk = static_cast<int>(
      (kStageSlotBytes / sizeof(uint4)) /
      (kOutMult * static_cast<size_t>(WORLD_SIZE - 1) *
       static_cast<size_t>(vec_h)));
  const size_t stream_stride_u4 = 3u * static_cast<size_t>(vec_h);

  const uint4* upd_v = reinterpret_cast<const uint4*>(args.update_partial);
  const uint4* s_in_v = reinterpret_cast<const uint4*>(args.streams_in);
  uint4* s_out_v = reinterpret_cast<uint4*>(args.streams_out);
  const uint4* w1_v =
      HAS_READ1 ? reinterpret_cast<const uint4*>(args.norm_weight1) : nullptr;
  const uint4* w2_v =
      HAS_READ2 ? reinterpret_cast<const uint4*>(args.norm_weight2) : nullptr;
  uint4* o1_v = HAS_READ1 ? reinterpret_cast<uint4*>(args.out1) : nullptr;
  uint4* o2_v = HAS_READ2 ? reinterpret_cast<uint4*>(args.out2) : nullptr;

  if (tid < 3) {
    s_w[tid] = 2.0f * (1.0f / (1.0f + expf(-__ldg(args.write_logit + tid))));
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

  uint32_t gen = ld_global_cv_u32(tbl->local_gen);
  const int p1 = (WORLD_SIZE == 2) ? (self ^ 1) : ((self + 1) & 3);
  const int p2 = (WORLD_SIZE == 4) ? ((self + 2) & 3) : 0;
  const int p3 = (WORLD_SIZE == 4) ? ((self + 3) & 3) : 0;
  const int s1 = (p1 < self) ? p1 : (p1 - 1);
  const int s2 = (WORLD_SIZE == 4) ? ((p2 < self) ? p2 : (p2 - 1)) : 0;
  const int s3 = (WORLD_SIZE == 4) ? ((p3 < self) ? p3 : (p3 - 1)) : 0;
  (void)s2;
  (void)s3;

  for (int base_lrow = 0; base_lrow < total_tpr; base_lrow += max_tpr_chunk) {
    ++gen;
    const uint32_t slot = gen & 1u;
    const int cur_tpr = ((total_tpr - base_lrow) < max_tpr_chunk)
                            ? (total_tpr - base_lrow)
                            : max_tpr_chunk;
    const size_t shard_u4 =
        static_cast<size_t>(cur_tpr) * static_cast<size_t>(vec_h);
    const size_t out_half_u4 =
        static_cast<size_t>(WORLD_SIZE - 1) * shard_u4;

    // Phase 1: PUSH each peer's owned partial rows directly into peer stage_in.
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
        for (int c = tid; c < vec_h; c += 384) {
          st_cs_v4_u32(peer_in + dst_row + c, upd_v[src_row + c]);
        }
      }
    }

    p2p_block_barrier<WORLD_SIZE>(tbl->ready_flags[slot], self, WORLD_SIZE,
                                  gen);

    // Phase 2: Reduce own shard + 3-stream Wide-Res update (ONLY own 1/W rows!)
    //          + RMSNorm + PUSH AG out1[/out2] into peer stage_out.
    const uint4* local_in =
        reinterpret_cast<const uint4*>(tbl->stage_in[slot][self]);
    for (int lrow = static_cast<int>(blockIdx.x); lrow < cur_tpr;
         lrow += static_cast<int>(gridDim.x)) {
      const size_t row_idx =
          static_cast<size_t>(self * total_tpr + base_lrow + lrow);
      const size_t row_u4 = row_idx * static_cast<size_t>(vec_h);
      const size_t st_row_u4 = row_idx * stream_stride_u4;
      const size_t lrow_u4 =
          static_cast<size_t>(lrow) * static_cast<size_t>(vec_h);

      float sum_sq1 = 0.0f;
      float sum_sq2 = 0.0f;

      for (int c = tid; c < vec_h; c += 384) {
        const uint4 v0 = upd_v[row_u4 + c];
        float a0, a1, a2, a3, a4, a5, a6, a7;
        if constexpr (WORLD_SIZE == 2) {
          const uint4 v1 = ld_global_cv_v4_u32(local_in + lrow_u4 + c);
          unpack_u4_to_f8(v0, a0, a1, a2, a3, a4, a5, a6, a7);
          add_u4_to_f8(v1, a0, a1, a2, a3, a4, a5, a6, a7);
        } else {
          const uint4 v1 = ld_global_cv_v4_u32(
              local_in + static_cast<size_t>(s1) * shard_u4 + lrow_u4 + c);
          const uint4 v2 = ld_global_cv_v4_u32(
              local_in + static_cast<size_t>(s2) * shard_u4 + lrow_u4 + c);
          const uint4 v3 = ld_global_cv_v4_u32(
              local_in + static_cast<size_t>(s3) * shard_u4 + lrow_u4 + c);
          reduce4_sym_fp16_u4(v0, v1, v2, v3, a0, a1, a2, a3, a4, a5, a6, a7);
        }
        const uint4 upd_h = pack_f8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);

        uint4 st0 = s_in_v[st_row_u4 + c];
        uint4 st1 = s_in_v[st_row_u4 + static_cast<size_t>(vec_h) + c];
        uint4 st2 = s_in_v[st_row_u4 + static_cast<size_t>(2 * vec_h) + c];
        uint4 m1_q = make_uint4(0u, 0u, 0u, 0u);
        uint4 m2_q = make_uint4(0u, 0u, 0u, 0u);
        wr_s3_pair<HAS_READ1, HAS_READ2>(st0.x, st1.x, st2.x, upd_h.x, s_w, s_r,
                                         s_f1, s_f2, m1_q.x, m2_q.x);
        wr_s3_pair<HAS_READ1, HAS_READ2>(st0.y, st1.y, st2.y, upd_h.y, s_w, s_r,
                                         s_f1, s_f2, m1_q.y, m2_q.y);
        wr_s3_pair<HAS_READ1, HAS_READ2>(st0.z, st1.z, st2.z, upd_h.z, s_w, s_r,
                                         s_f1, s_f2, m1_q.z, m2_q.z);
        wr_s3_pair<HAS_READ1, HAS_READ2>(st0.w, st1.w, st2.w, upd_h.w, s_w, s_r,
                                         s_f1, s_f2, m1_q.w, m2_q.w);
        s_out_v[st_row_u4 + c] = st0;
        s_out_v[st_row_u4 + static_cast<size_t>(vec_h) + c] = st1;
        s_out_v[st_row_u4 + static_cast<size_t>(2 * vec_h) + c] = st2;

        if constexpr (HAS_READ1) {
          sum_sq1 += wr_sum_sq_u4(m1_q);
          s_m1[c] = m1_q;
        }
        if constexpr (HAS_READ2) {
          sum_sq2 += wr_sum_sq_u4(m2_q);
          s_m2[c] = m2_q;
        }
      }

      if constexpr (HAS_READ1) {
        float tot1 = 0.0f;
        float tot2 = 0.0f;
        if constexpr (HAS_READ2) {
          wr_block_reduce_pair(sum_sq1, sum_sq2, s_warp, tot1, tot2);
        } else {
          tot1 = block_reduce_sum(sum_sq1);
        }
        const float inv1 =
            rsqrtf(tot1 / static_cast<float>(args.hidden_size) + args.eps1);
        const float inv2 =
            HAS_READ2
                ? rsqrtf(tot2 / static_cast<float>(args.hidden_size) +
                         args.eps2)
                : 0.0f;

        for (int c = tid; c < vec_h; c += 384) {
          const uint4 n1 = wr_scale_rms_u4(s_m1[c], __ldg(w1_v + c), inv1);
          o1_v[row_u4 + c] = n1;
#pragma unroll
          for (int s = 1; s < WORLD_SIZE; ++s) {
            const int peer = (self + s) & (WORLD_SIZE - 1);
            const int p_slot = (self < peer) ? self : (self - 1);
            uint4* peer_out =
                reinterpret_cast<uint4*>(tbl->stage_out[slot][peer]);
            st_cs_v4_u32(
                peer_out + static_cast<size_t>(p_slot) * shard_u4 + lrow_u4 + c,
                n1);
          }
          if constexpr (HAS_READ2) {
            const uint4 n2 = wr_scale_rms_u4(s_m2[c], __ldg(w2_v + c), inv2);
            o2_v[row_u4 + c] = n2;
#pragma unroll
            for (int s = 1; s < WORLD_SIZE; ++s) {
              const int peer = (self + s) & (WORLD_SIZE - 1);
              const int p_slot = (self < peer) ? self : (self - 1);
              uint4* peer_out =
                  reinterpret_cast<uint4*>(tbl->stage_out[slot][peer]);
              st_cs_v4_u32(peer_out + out_half_u4 +
                               static_cast<size_t>(p_slot) * shard_u4 +
                               lrow_u4 + c,
                           n2);
            }
          }
        }
      }
    }

    if constexpr (HAS_READ1) {
      p2p_block_barrier<WORLD_SIZE>(tbl->gather_flags[slot], self, WORLD_SIZE,
                                    gen);

      // Phase 3: Copy peers' normalized shards from local stage_out into out1[/out2].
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
          const size_t src_row =
              static_cast<size_t>(p_slot) * shard_u4 + lrow_u4;
          for (int c = tid; c < vec_h; c += 384) {
            o1_v[dst_row + c] = ld_global_cv_v4_u32(local_out + src_row + c);
            if constexpr (HAS_READ2) {
              o2_v[dst_row + c] =
                  ld_global_cv_v4_u32(local_out + out_half_u4 + src_row + c);
            }
          }
        }
      }
    }
  }

  p2p_commit_generation(tbl, gen);
}

template <int WS, bool R1, bool R2>
OnecatStatus launch_prefill_wide_res(OnecatComm comm,
                                     const PrefillWideResArgs& args,
                                     cudaStream_t cu_stream) {
  auto& g = *comm->p2p_group;
  const P2PDevTable* tbl = g.dev_tables[comm->rank];
  const int32_t total_tpr = args.num_tokens / WS;
  const int32_t stream_sms = query_wide_res_stream_sms(comm->device_id, cu_stream);
  // Strictly cap to <= 1 CTA/SM (<= 64 CTAs) matching nvlink_fused_norm.cu so
  // inter-rank p2p_block_barrier is 100% co-resident and deadlock-free even
  // with 25 KiB SMEM (HAS_READ2=true) or concurrent Green Context partitions.
  const int32_t max_blocks = std::min<int32_t>(
      std::min<int32_t>(kMaxBarrierBlocks, 64), stream_sms);
  const int32_t blocks =
      std::max<int32_t>(1, std::min<int32_t>(total_tpr, max_blocks));
  p2p_prefill_push_rs_wide_res_rmsnorm_ag_kernel<WS, R1, R2>
      <<<blocks, 384, 0, cu_stream>>>(tbl, args, comm->rank);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

}  // namespace

}  // namespace onecat::comm

extern "C" {

OnecatStatus onecat_comm_prefill_push_rs_wide_res_rmsnorm_ag_fp16(
    OnecatComm comm, const OnecatCommWideResDesc* desc, OnecatStream stream) {
  if (!comm || !desc || desc->num_tokens < 0 || desc->hidden_size <= 0 ||
      desc->num_streams != 3) {
    onecat::detail::set_last_error(
        "onecat_comm_prefill_push_rs_wide_res_rmsnorm_ag_fp16: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  if (!desc->streams_in || !desc->streams_out || !desc->update_partial ||
      !desc->write_logit || !desc->retention_logit) {
    onecat::detail::set_last_error(
        "onecat_comm_prefill_push_rs_wide_res_rmsnorm_ag_fp16: null ptr");
    return ONECAT_ERR_INVALID_ARG;
  }
  const bool has_r1 = (desc->read_logit1 != nullptr);
  const bool has_r2 = (desc->read_logit2 != nullptr);
  if ((has_r1 && (!desc->norm_weight1 || !desc->out1)) ||
      (has_r2 && (!has_r1 || !desc->norm_weight2 || !desc->out2))) {
    onecat::detail::set_last_error(
        "onecat_comm_prefill_push_rs_wide_res_rmsnorm_ag_fp16: bad read args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (comm->backend != onecat::comm::CommBackend::LOCAL_P2P ||
      !comm->p2p_group || !comm->p2p_group->has_device_comm()) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int W = comm->p2p_group->world_size;
  const uintptr_t align_bits =
      reinterpret_cast<uintptr_t>(desc->streams_in) |
      reinterpret_cast<uintptr_t>(desc->streams_out) |
      reinterpret_cast<uintptr_t>(desc->update_partial) |
      (has_r1 ? (reinterpret_cast<uintptr_t>(desc->norm_weight1) |
                 reinterpret_cast<uintptr_t>(desc->out1))
              : 0u) |
      (has_r2 ? (reinterpret_cast<uintptr_t>(desc->norm_weight2) |
                 reinterpret_cast<uintptr_t>(desc->out2))
              : 0u);
  if ((W != 2 && W != 4) || (desc->num_tokens % W) != 0 ||
      (desc->hidden_size & 7) != 0 || desc->hidden_size > 6144 ||
      (align_bits & 15u) != 0u) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  onecat::detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  onecat::comm::PrefillWideResArgs args{};
  args.streams_in = static_cast<const __half*>(desc->streams_in);
  args.streams_out = static_cast<__half*>(desc->streams_out);
  args.update_partial = static_cast<const __half*>(desc->update_partial);
  args.write_logit = desc->write_logit;
  args.retention_logit = desc->retention_logit;
  args.read_logit1 = desc->read_logit1;
  args.norm_weight1 = static_cast<const __half*>(desc->norm_weight1);
  args.out1 = static_cast<__half*>(desc->out1);
  args.read_logit2 = desc->read_logit2;
  args.norm_weight2 = static_cast<const __half*>(desc->norm_weight2);
  args.out2 = static_cast<__half*>(desc->out2);
  args.num_tokens = desc->num_tokens;
  args.hidden_size = desc->hidden_size;
  args.max_forget = desc->max_forget;
  args.eps1 = desc->eps1;
  args.eps2 = desc->eps2;

  if (W == 4) {
    if (has_r1 && has_r2) {
      return onecat::comm::launch_prefill_wide_res<4, true, true>(comm, args,
                                                                  cu_stream);
    }
    if (has_r1) {
      return onecat::comm::launch_prefill_wide_res<4, true, false>(comm, args,
                                                                   cu_stream);
    }
    return onecat::comm::launch_prefill_wide_res<4, false, false>(comm, args,
                                                                  cu_stream);
  }
  if (has_r1 && has_r2) {
    return onecat::comm::launch_prefill_wide_res<2, true, true>(comm, args,
                                                                cu_stream);
  }
  if (has_r1) {
    return onecat::comm::launch_prefill_wide_res<2, true, false>(comm, args,
                                                                 cu_stream);
  }
  return onecat::comm::launch_prefill_wide_res<2, false, false>(comm, args,
                                                                cu_stream);
}

}  // extern "C"
