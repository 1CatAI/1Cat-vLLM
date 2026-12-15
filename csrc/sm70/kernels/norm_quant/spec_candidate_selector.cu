// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Speculative Top-K TP Pack/Merge & Low-Rank Bilinear
// Candidate Path Selector (SM70, HMMA m8n8k4, lmem == 0).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "hc_common.cuh"

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::warp_reduce_sum;

constexpr float kSelNegInf = -3.402823466e+38f;
constexpr int kSelMergeMaxCands = 256;  // Up to TP8 x top-32

__device__ __forceinline__ bool sel_better(float va, int32_t ia, float vb,
                                           int32_t ib) {
  return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ uint4 sel_hmul_u4(uint4 a, uint4 b) {
  const half2 h0 = __hmul2(*reinterpret_cast<const half2*>(&a.x),
                           *reinterpret_cast<const half2*>(&b.x));
  const half2 h1 = __hmul2(*reinterpret_cast<const half2*>(&a.y),
                           *reinterpret_cast<const half2*>(&b.y));
  const half2 h2 = __hmul2(*reinterpret_cast<const half2*>(&a.z),
                           *reinterpret_cast<const half2*>(&b.z));
  const half2 h3 = __hmul2(*reinterpret_cast<const half2*>(&a.w),
                           *reinterpret_cast<const half2*>(&b.w));
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2),
                    *reinterpret_cast<const uint32_t*>(&h3));
}

// ============================================================================
// 1. Pack & TP-Merge (float val, int32 id) Top-K pairs in one u64 AllGather
// ============================================================================

__global__ __launch_bounds__(256, 4) void spec_topk_pack_pairs_u64_kernel(
    const float* __restrict__ vals, const int32_t* __restrict__ ids,
    uint64_t* __restrict__ out_packed, int32_t count) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= count) return;
  const uint32_t vbits = __float_as_uint(vals[idx]);
  const uint32_t ibits = static_cast<uint32_t>(ids[idx]);
  out_packed[idx] =
      static_cast<uint64_t>(vbits) | (static_cast<uint64_t>(ibits) << 32);
}

__global__ __launch_bounds__(32, 8) void spec_topk_merge_packed_u64_kernel(
    const uint64_t* __restrict__ gathered_packed, float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids, int32_t tp_size, int32_t num_rows,
    int32_t top_k) {
  __shared__ float s_val[kSelMergeMaxCands];
  __shared__ int32_t s_id[kSelMergeMaxCands];

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const int32_t total = tp_size * top_k;
  const size_t rank_stride = static_cast<size_t>(num_rows) * top_k;

  for (int32_t i = lane; i < total; i += 32) {
    const int32_t r = i / top_k;
    const int32_t j = i - r * top_k;
    const uint64_t packed =
        __ldg(gathered_packed + static_cast<size_t>(r) * rank_stride +
              static_cast<size_t>(row) * top_k + j);
    float v = __uint_as_float(static_cast<uint32_t>(packed & 0xffffffffull));
    if (isnan(v)) v = kSelNegInf;
    s_val[i] = v;
    s_id[i] = static_cast<int32_t>(packed >> 32);
  }
  __syncwarp();

  for (int32_t p = 0; p < top_k; ++p) {
    float bv = kSelNegInf;
    int32_t bi = 0x7fffffff;
    int32_t bp = -1;
    for (int32_t i = lane; i < total; i += 32) {
      const float v = s_val[i];
      const int32_t id = s_id[i];
      if (sel_better(v, id, bv, bi)) {
        bv = v;
        bi = id;
        bp = i;
      }
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, mask);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, mask);
      const int32_t op = __shfl_xor_sync(0xffffffffu, bp, mask);
      if (sel_better(ov, oi, bv, bi)) {
        bv = ov;
        bi = oi;
        bp = op;
      }
    }
    if (lane == 0) {
      out_vals[static_cast<size_t>(row) * top_k + p] = bv;
      out_ids[static_cast<size_t>(row) * top_k + p] = bi;
      if (bp >= 0) s_val[bp] = kSelNegInf;
    }
    __syncwarp();
  }
}

// ============================================================================
// 2. Sharded Codebook Row Lookup (succ + anchor + prev candidates, 1 AllReduce)
//    Per batch item `b`, outputs `rows_per_b = steps*top_k + 1 + (steps-1)*top_k`
//    rows of width `rank_dim` FP16 (zeros for non-owned shards).
// ============================================================================

__global__ __launch_bounds__(256, 4) void spec_selector_lookup_sharded_kernel(
    const half* __restrict__ pred_table, const half* __restrict__ succ_table,
    const int32_t* __restrict__ candidate_ids,
    const int32_t* __restrict__ anchor_ids, half* __restrict__ out_lookup,
    int32_t batch_size, int32_t steps, int32_t top_k, int32_t rank_dim,
    int32_t vocab_size, int32_t vocab_start, int32_t rows_per_rank,
    int32_t anchor_stride) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t lookup_idx = static_cast<int32_t>(blockIdx.x) * 8 + warp;

  const int32_t rows_succ_per_b = steps * top_k;
  const int32_t rows_pred_per_b = 1 + (steps - 1) * top_k;
  const int32_t rows_per_b = rows_succ_per_b + rows_pred_per_b;
  const int32_t total_rows = batch_size * rows_per_b;
  if (lookup_idx >= total_rows) return;

  const int32_t b = lookup_idx / rows_per_b;
  const int32_t rem = lookup_idx - b * rows_per_b;

  int32_t raw_id = 0;
  const half* table = nullptr;
  if (rem < rows_succ_per_b) {
    raw_id =
        __ldg(candidate_ids + static_cast<int64_t>(b) * rows_succ_per_b + rem);
    table = succ_table;
  } else {
    const int32_t prem = rem - rows_succ_per_b;
    if (prem == 0) {
      raw_id = __ldg(anchor_ids + static_cast<int64_t>(b) * anchor_stride);
    } else {
      raw_id = __ldg(candidate_ids + static_cast<int64_t>(b) * rows_succ_per_b +
                     (prem - 1));
    }
    table = pred_table;
  }

  const int32_t clamped =
      (raw_id < 0) ? 0 : ((raw_id >= vocab_size) ? (vocab_size - 1) : raw_id);
  const int32_t local_id = clamped - vocab_start;
  const bool owned = (local_id >= 0 && local_id < rows_per_rank);

  half* dst_row = out_lookup + static_cast<int64_t>(lookup_idx) * rank_dim;
  const half* src_row =
      owned ? (table + static_cast<int64_t>(local_id) * rank_dim) : nullptr;
  for (int32_t c8 = lane * 8; c8 < rank_dim; c8 += 256) {
    const uint4 val = owned
                          ? __ldg(reinterpret_cast<const uint4*>(src_row + c8))
                          : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(dst_row + c8) = val;
  }
}

// ============================================================================
// 3. Low-Rank Bilinear Transition Edge Scoring
//    score[b, l, p, c] = unary[b, l, c] + fp16(dot(pred[b,l,p]*h[b,l], succ[b,l,c]))
// ============================================================================

// Volta SM70 HMMA m8n8k4 fast path for canonical top_k == 16, rank_dim == 256.
// 16 KiB static SMEM -> 4 CTAs/SM, 128 threads, ZERO local memory spills.
template <bool kSharded>
__global__ __launch_bounds__(128, 4) void spec_selector_score_edges_k16_r256_kernel(
    float* __restrict__ scores_out, const half* __restrict__ hidden_proj,
    const float* __restrict__ unary_logits,
    const half* __restrict__ lookup_reduced,
    const half* __restrict__ pred_table, const half* __restrict__ succ_table,
    const int32_t* __restrict__ candidate_ids,
    const int32_t* __restrict__ anchor_ids, int32_t steps, int32_t vocab_size,
    int32_t anchor_stride) {
  __shared__ alignas(16) half s_pred[16][256];
  __shared__ alignas(16) half s_succ[16][256];

  const int32_t bl = static_cast<int32_t>(blockIdx.x);
  const int32_t b = bl / steps;
  const int32_t l = bl - b * steps;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const uint4 h_vec = __ldg(
      reinterpret_cast<const uint4*>(hidden_proj + static_cast<int64_t>(bl) * 256) +
      lane);

  const int32_t rows_succ_per_b = steps * 16;
  const int32_t rows_pred_per_b = 1 + (steps - 1) * 16;
  const int32_t rows_per_b = rows_succ_per_b + rows_pred_per_b;

#pragma unroll
  for (int iter = 0; iter < 4; ++iter) {
    const int32_t c = iter * 4 + warp;
    const half* src = nullptr;
    if constexpr (kSharded) {
      src = lookup_reduced +
            static_cast<int64_t>(b * rows_per_b + l * 16 + c) * 256;
    } else {
      int32_t cid = __ldg(candidate_ids + static_cast<int64_t>(bl) * 16 + c);
      cid = (cid < 0) ? 0 : ((cid >= vocab_size) ? (vocab_size - 1) : cid);
      src = succ_table + static_cast<int64_t>(cid) * 256;
    }
    *reinterpret_cast<uint4*>(&s_succ[c][lane * 8]) =
        __ldg(reinterpret_cast<const uint4*>(src) + lane);
  }

  if (l == 0) {
    const half* src = nullptr;
    if constexpr (kSharded) {
      src = lookup_reduced +
            static_cast<int64_t>(b * rows_per_b + rows_succ_per_b) * 256;
    } else {
      int32_t aid = __ldg(anchor_ids + static_cast<int64_t>(b) * anchor_stride);
      aid = (aid < 0) ? 0 : ((aid >= vocab_size) ? (vocab_size - 1) : aid);
      src = pred_table + static_cast<int64_t>(aid) * 256;
    }
    const uint4 pv_scaled = sel_hmul_u4(
        __ldg(reinterpret_cast<const uint4*>(src) + lane), h_vec);
#pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
      *reinterpret_cast<uint4*>(&s_pred[iter * 4 + warp][lane * 8]) = pv_scaled;
    }
  } else {
#pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
      const int32_t p = iter * 4 + warp;
      const half* src = nullptr;
      if constexpr (kSharded) {
        src = lookup_reduced +
              static_cast<int64_t>(b * rows_per_b + rows_succ_per_b + 1 +
                                   (l - 1) * 16 + p) *
                  256;
      } else {
        int32_t pid =
            __ldg(candidate_ids + static_cast<int64_t>(bl - 1) * 16 + p);
        pid = (pid < 0) ? 0 : ((pid >= vocab_size) ? (vocab_size - 1) : pid);
        src = pred_table + static_cast<int64_t>(pid) * 256;
      }
      const uint4 pv = __ldg(reinterpret_cast<const uint4*>(src) + lane);
      *reinterpret_cast<uint4*>(&s_pred[p][lane * 8]) = sel_hmul_u4(pv, h_vec);
    }
  }
  __syncthreads();

  if (warp == 0) {
    const int32_t qp = (lane >> 2) & 3;
    const int32_t idx8 = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int32_t p_row = ((qp >> 1) * 8) + idx8;
    const int32_t c_row = ((qp & 1) * 8) + idx8;
    float accum[8] = {};
#pragma unroll
    for (int g = 0; g < 16; ++g) {
      const uint4 a0 = *reinterpret_cast<const uint4*>(&s_pred[p_row][g * 16]);
      const uint4 a1 =
          *reinterpret_cast<const uint4*>(&s_pred[p_row][g * 16 + 8]);
      const uint4 b0 = *reinterpret_cast<const uint4*>(&s_succ[c_row][g * 16]);
      const uint4 b1 =
          *reinterpret_cast<const uint4*>(&s_succ[c_row][g * 16 + 8]);
      HC_MMA_8N8K4(accum, a0.x, a0.y, b0.x, b0.y);
      HC_MMA_8N8K4(accum, a0.z, a0.w, b0.z, b0.w);
      HC_MMA_8N8K4(accum, a1.x, a1.y, b1.x, b1.y);
      HC_MMA_8N8K4(accum, a1.z, a1.w, b1.z, b1.w);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int32_t r_out =
          ((qp >> 1) * 8) + (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
      const int32_t c_out =
          ((qp & 1) * 8) + (i & 1) + (((lane >> 1) & 1) << 1) + ((i >> 2) << 2);
      const float u =
          __ldg(unary_logits + static_cast<int64_t>(bl) * 16 + c_out);
      scores_out[(static_cast<int64_t>(bl) * 16 + r_out) * 16 + c_out] =
          u + __half2float(__float2half_rn(accum[i]));
    }
  }
}

// Generic fallback for any `top_k in 1..=32` and `rank_dim % 8 == 0`.
template <bool kSharded>
__global__ __launch_bounds__(32, 8) void spec_selector_score_edges_generic_kernel(
    float* __restrict__ scores_out, const half* __restrict__ hidden_proj,
    const float* __restrict__ unary_logits,
    const half* __restrict__ lookup_reduced,
    const half* __restrict__ pred_table, const half* __restrict__ succ_table,
    const int32_t* __restrict__ candidate_ids,
    const int32_t* __restrict__ anchor_ids, int32_t steps, int32_t top_k,
    int32_t rank_dim, int32_t vocab_size, int32_t anchor_stride) {
  const int32_t p = static_cast<int32_t>(blockIdx.x);
  const int32_t bl = static_cast<int32_t>(blockIdx.y);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const int32_t b = bl / steps;
  const int32_t l = bl - b * steps;

  const int32_t rows_succ_per_b = steps * top_k;
  const int32_t rows_pred_per_b = 1 + (steps - 1) * top_k;
  const int32_t rows_per_b = rows_succ_per_b + rows_pred_per_b;

  const half* h_row = hidden_proj + static_cast<int64_t>(bl) * rank_dim;
  const half* pred_row = nullptr;
  if constexpr (kSharded) {
    const int32_t pred_off =
        (l == 0) ? rows_succ_per_b : (rows_succ_per_b + 1 + (l - 1) * top_k + p);
    pred_row =
        lookup_reduced + static_cast<int64_t>(b * rows_per_b + pred_off) * rank_dim;
  } else {
    int32_t pid =
        (l == 0) ? __ldg(anchor_ids + static_cast<int64_t>(b) * anchor_stride)
                 : __ldg(candidate_ids + static_cast<int64_t>(bl - 1) * top_k + p);
    pid = (pid < 0) ? 0 : ((pid >= vocab_size) ? (vocab_size - 1) : pid);
    pred_row = pred_table + static_cast<int64_t>(pid) * rank_dim;
  }

  for (int32_t c = 0; c < top_k; ++c) {
    const half* succ_row = nullptr;
    if constexpr (kSharded) {
      succ_row = lookup_reduced +
                 static_cast<int64_t>(b * rows_per_b + l * top_k + c) * rank_dim;
    } else {
      int32_t cid = __ldg(candidate_ids + static_cast<int64_t>(bl) * top_k + c);
      cid = (cid < 0) ? 0 : ((cid >= vocab_size) ? (vocab_size - 1) : cid);
      succ_row = succ_table + static_cast<int64_t>(cid) * rank_dim;
    }
    float acc = 0.0f;
    for (int32_t r8 = lane * 8; r8 < rank_dim; r8 += 256) {
      const uint4 hv = __ldg(reinterpret_cast<const uint4*>(h_row + r8));
      const uint4 pv = __ldg(reinterpret_cast<const uint4*>(pred_row + r8));
      const uint4 ph = sel_hmul_u4(pv, hv);
      const uint4 sv = __ldg(reinterpret_cast<const uint4*>(succ_row + r8));
      const float2 a0 = __half22float2(*reinterpret_cast<const half2*>(&ph.x));
      const float2 b0 = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
      const float2 a1 = __half22float2(*reinterpret_cast<const half2*>(&ph.y));
      const float2 b1 = __half22float2(*reinterpret_cast<const half2*>(&sv.y));
      const float2 a2 = __half22float2(*reinterpret_cast<const half2*>(&ph.z));
      const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(&sv.z));
      const float2 a3 = __half22float2(*reinterpret_cast<const half2*>(&ph.w));
      const float2 b3 = __half22float2(*reinterpret_cast<const half2*>(&sv.w));
      acc = fmaf(a0.x, b0.x, acc);
      acc = fmaf(a0.y, b0.y, acc);
      acc = fmaf(a1.x, b1.x, acc);
      acc = fmaf(a1.y, b1.y, acc);
      acc = fmaf(a2.x, b2.x, acc);
      acc = fmaf(a2.y, b2.y, acc);
      acc = fmaf(a3.x, b3.x, acc);
      acc = fmaf(a3.y, b3.y, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
      const float u =
          __ldg(unary_logits + static_cast<int64_t>(bl) * top_k + c);
      scores_out[(static_cast<int64_t>(bl) * top_k + p) * top_k + c] =
          u + __half2float(__float2half_rn(acc));
    }
  }
}

// ============================================================================
// 4. Sequential Greedy Path Walk Over `[batch, steps, top_k, top_k]` Scores
// ============================================================================

__global__ __launch_bounds__(32, 8) void spec_selector_walk_greedy_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ candidate_ids,
    int32_t* __restrict__ out_draft_ids, int32_t steps, int32_t top_k) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  int32_t prev = 0;

  for (int32_t l = 0; l < steps; ++l) {
    const int64_t flat = static_cast<int64_t>(b) * steps + l;
    float s = kSelNegInf;
    if (lane < top_k) {
      s = __ldg(scores + (flat * top_k + prev) * top_k + lane);
      if (isnan(s)) s = kSelNegInf;
    }
    int32_t idx = lane;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float os = __shfl_xor_sync(0xffffffffu, s, mask);
      const int32_t oidx = __shfl_xor_sync(0xffffffffu, idx, mask);
      if (os > s || (os == s && oidx < idx)) {
        s = os;
        idx = oidx;
      }
    }
    const int32_t best_idx = __shfl_sync(0xffffffffu, idx, 0);
    if (lane == 0) {
      out_draft_ids[flat] = __ldg(candidate_ids + flat * top_k + best_idx);
    }
    prev = best_idx;
  }
}

}  // namespace

extern "C" {

OnecatStatus onecat_spec_topk_pack_pairs_u64(const float* vals,
                                             const int32_t* ids,
                                             uint64_t* out_packed,
                                             int32_t count,
                                             OnecatStream stream) {
  if (count < 0 ||
      (count > 0 && (vals == nullptr || ids == nullptr ||
                     out_packed == nullptr))) {
    onecat::detail::set_last_error("onecat_spec_topk_pack_pairs_u64: invalid");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (count == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_spec_topk_pack_pairs_u64");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const unsigned int grid = static_cast<unsigned int>(ceil_div(count, 256));
  spec_topk_pack_pairs_u64_kernel<<<grid, 256, 0, cu_stream>>>(
      vals, ids, out_packed, count);
  return check_kernel_launch("spec_topk_pack_pairs_u64");
}

OnecatStatus onecat_spec_topk_merge_packed_u64(const uint64_t* gathered_packed,
                                               float* out_vals,
                                               int32_t* out_ids,
                                               int32_t tp_size,
                                               int32_t num_rows, int32_t top_k,
                                               OnecatStream stream) {
  if (num_rows < 0 || tp_size < 1 || top_k < 1 || top_k > 32 ||
      tp_size * top_k > kSelMergeMaxCands ||
      (num_rows > 0 && (gathered_packed == nullptr || out_vals == nullptr ||
                        out_ids == nullptr))) {
    onecat::detail::set_last_error(
        "onecat_spec_topk_merge_packed_u64: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_rows == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_spec_topk_merge_packed_u64");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  spec_topk_merge_packed_u64_kernel<<<num_rows, 32, 0, cu_stream>>>(
      gathered_packed, out_vals, out_ids, tp_size, num_rows, top_k);
  return check_kernel_launch("spec_topk_merge_packed_u64");
}

OnecatStatus onecat_spec_selector_lookup_sharded(
    const OnecatSpecSelectorDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_spec_selector_lookup_sharded: null");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->batch_size == 0 || desc->steps == 0) return ONECAT_OK;
  if (desc->batch_size < 0 || desc->steps < 0 || desc->top_k < 1 ||
      desc->top_k > 32 || desc->rank_dim <= 0 || (desc->rank_dim & 7) != 0 ||
      desc->vocab_size <= 0 || desc->rows_per_rank <= 0 ||
      desc->anchor_stride <= 0 || desc->pred_table == nullptr ||
      desc->succ_table == nullptr || desc->candidate_ids == nullptr ||
      desc->anchor_ids == nullptr || desc->out_lookup == nullptr) {
    onecat::detail::set_last_error(
        "onecat_spec_selector_lookup_sharded: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_spec_selector_lookup_sharded");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t rows_per_b =
      desc->steps * desc->top_k + 1 + (desc->steps - 1) * desc->top_k;
  const int32_t total_rows = desc->batch_size * rows_per_b;
  const unsigned int grid = static_cast<unsigned int>(ceil_div(total_rows, 8));
  spec_selector_lookup_sharded_kernel<<<grid, 256, 0, cu_stream>>>(
      static_cast<const half*>(desc->pred_table),
      static_cast<const half*>(desc->succ_table), desc->candidate_ids,
      desc->anchor_ids, static_cast<half*>(desc->out_lookup), desc->batch_size,
      desc->steps, desc->top_k, desc->rank_dim, desc->vocab_size,
      desc->vocab_start, desc->rows_per_rank, desc->anchor_stride);
  return check_kernel_launch("spec_selector_lookup_sharded");
}

OnecatStatus onecat_spec_selector_score_and_walk_greedy(
    const OnecatSpecSelectorDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_spec_selector_score_and_walk_greedy: null");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->batch_size == 0 || desc->steps == 0) return ONECAT_OK;
  const bool sharded = (desc->lookup_reduced != nullptr);
  if (desc->batch_size < 0 || desc->steps < 0 || desc->top_k < 1 ||
      desc->top_k > 32 || desc->rank_dim <= 0 || (desc->rank_dim & 7) != 0 ||
      desc->vocab_size <= 0 || desc->anchor_stride <= 0 ||
      desc->hidden_proj == nullptr || desc->unary_logits == nullptr ||
      desc->candidate_ids == nullptr || desc->out_scores == nullptr ||
      (!sharded && (desc->pred_table == nullptr || desc->succ_table == nullptr ||
                    desc->anchor_ids == nullptr))) {
    onecat::detail::set_last_error(
        "onecat_spec_selector_score_and_walk_greedy: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_spec_selector_score_and_walk_greedy");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t total_bl = desc->batch_size * desc->steps;

  if (desc->top_k == 16 && desc->rank_dim == 256) {
    if (sharded) {
      spec_selector_score_edges_k16_r256_kernel<true>
          <<<total_bl, 128, 0, cu_stream>>>(
              desc->out_scores, static_cast<const half*>(desc->hidden_proj),
              desc->unary_logits,
              static_cast<const half*>(desc->lookup_reduced), nullptr, nullptr,
              desc->candidate_ids, desc->anchor_ids, desc->steps,
              desc->vocab_size, desc->anchor_stride);
    } else {
      spec_selector_score_edges_k16_r256_kernel<false>
          <<<total_bl, 128, 0, cu_stream>>>(
              desc->out_scores, static_cast<const half*>(desc->hidden_proj),
              desc->unary_logits, nullptr,
              static_cast<const half*>(desc->pred_table),
              static_cast<const half*>(desc->succ_table), desc->candidate_ids,
              desc->anchor_ids, desc->steps, desc->vocab_size,
              desc->anchor_stride);
    }
  } else {
    const dim3 grid(static_cast<unsigned int>(desc->top_k),
                    static_cast<unsigned int>(total_bl));
    if (sharded) {
      spec_selector_score_edges_generic_kernel<true>
          <<<grid, 32, 0, cu_stream>>>(
              desc->out_scores, static_cast<const half*>(desc->hidden_proj),
              desc->unary_logits,
              static_cast<const half*>(desc->lookup_reduced), nullptr, nullptr,
              desc->candidate_ids, desc->anchor_ids, desc->steps, desc->top_k,
              desc->rank_dim, desc->vocab_size, desc->anchor_stride);
    } else {
      spec_selector_score_edges_generic_kernel<false>
          <<<grid, 32, 0, cu_stream>>>(
              desc->out_scores, static_cast<const half*>(desc->hidden_proj),
              desc->unary_logits, nullptr,
              static_cast<const half*>(desc->pred_table),
              static_cast<const half*>(desc->succ_table), desc->candidate_ids,
              desc->anchor_ids, desc->steps, desc->top_k, desc->rank_dim,
              desc->vocab_size, desc->anchor_stride);
    }
  }
  OnecatStatus st = check_kernel_launch("spec_selector_score_edges");
  if (st != ONECAT_OK) return st;

  if (desc->out_draft_ids != nullptr) {
    spec_selector_walk_greedy_kernel<<<desc->batch_size, 32, 0, cu_stream>>>(
        desc->out_scores, desc->candidate_ids, desc->out_draft_ids, desc->steps,
        desc->top_k);
    return check_kernel_launch("spec_selector_walk_greedy");
  }
  return ONECAT_OK;
}

}  // extern "C"
