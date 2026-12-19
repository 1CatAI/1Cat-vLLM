// SPDX-License-Identifier: Apache-2.0
// L2 SpecDecode: multi-CTA local Top-K and INT4-shortlisted, FP16-exact Top-K for sampling.
//   - split_local_topk_fp16: runs the one-CTA-per-row Top-K on vocabulary slices, so a round of few
//     rows uses the whole GPU, and merges the sorted slices. Values and ids are identical.
//   - onecat_lm_head_int4_qpn4_sampled_topk_sm70: a histogram of the INT4 logits finds the threshold
//     that the best <= 256 tokens of a row pass, exact FP16-weight dot products rank them, and every
//     row reports a ceiling for the tokens left out. The caller keeps the result only if the last
//     token it can sample beats every ceiling.
// Zero local memory; fixed-size device scratch for decode rounds of at most 32 rows.

#include "topk_candidates.hpp"

#include "../common/sm70_common.cuh"
#include "onecat/ops_gemm.h"

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace {

using onecat::sm70::warp_reduce_max;
using onecat::sm70::warp_reduce_sum;

constexpr int32_t kPartK = 64;
constexpr int32_t kMaxRows = 32;
constexpr int32_t kMaxParts = 10;
constexpr int32_t kMaxSlices = 160;  // 8 rows x 10 parts, 32 rows x 5 parts
constexpr int32_t kCands = 256;
constexpr int32_t kBins = 4096;  // top 12 bits of the ordered FP16 key
constexpr int32_t kMinSplitVocab = 65536;
constexpr int32_t kNoId = 0x7fffffff;
// Largest INT4 error over a whole shard relative to the largest one seen among its candidates.
constexpr float kErrorMargin = 1.6f;

__device__ float g_part_val[kMaxSlices * kPartK];
__device__ int32_t g_part_id[kMaxSlices * kPartK];
__device__ float g_part_lse[kMaxSlices];
__device__ float g_cand_coarse[kMaxRows * kCands];
__device__ int32_t g_cand_id[kMaxRows * kCands];
__device__ float g_cand_exact[kMaxRows * kCands];
__device__ uint32_t g_hist[kMaxRows * kBins];  // Zero between calls.
__device__ uint32_t g_floor[kMaxRows];         // Zero between calls.
__device__ uint32_t g_threshold[kMaxRows];
__device__ uint32_t g_cand_count[kMaxRows];

int32_t parts_for_rows(int32_t rows) { return (rows <= 8) ? 10 : 5; }

bool split_eligible(int32_t rows, int32_t vocab, int32_t k) {
  return rows >= 1 && rows <= kMaxRows && k >= 1 && k <= kPartK &&
         vocab >= kMinSplitVocab && (vocab % (parts_for_rows(rows) * 8)) == 0;
}

// Monotonic 16-bit key of a finite FP16 value.
__device__ __forceinline__ uint32_t ordered_key(uint32_t bits) {
  bits &= 0xFFFFu;
  if ((bits & 0x7FFFu) == 0u) bits = 0u;
  return (bits & 0x8000u) ? (~bits & 0xFFFFu) : (bits ^ 0x8000u);
}

__device__ __forceinline__ float key_to_float(uint32_t key) {
  const uint32_t bits =
      (key & 0x8000u) ? (key ^ 0x8000u) : (~key & 0xFFFFu);
  return __half2float(__ushort_as_half(static_cast<uint16_t>(bits)));
}

__device__ __forceinline__ bool better(float va, int32_t ia, float vb,
                                       int32_t ib) {
  return va > vb || (va == vb && ia < ib);
}

// Position of (v, id) among `parts` lists of `k` entries sorted by (value desc, id asc).
__device__ __forceinline__ int32_t rank_in_parts(const float* s_v,
                                                 const int32_t* s_i,
                                                 int32_t parts, int32_t k,
                                                 float v, int32_t id) {
  int32_t rank = 0;
  for (int32_t p = 0; p < parts; ++p) {
    int32_t lo = p * k, hi = lo + k;
    while (lo < hi) {
      const int32_t mid = (lo + hi) >> 1;
      if (better(s_v[mid], s_i[mid], v, id)) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    rank += lo - p * k;
  }
  return rank;
}

__device__ __forceinline__ void load_parts(int32_t row, int32_t parts,
                                           int32_t k, int32_t slice,
                                           int32_t tid, int32_t nthreads,
                                           float* s_v, int32_t* s_i) {
  for (int32_t e = tid; e < parts * k; e += nthreads) {
    const int32_t p = e / k;
    const int32_t src = row * parts * k + e;
    const int32_t id = g_part_id[src];
    s_v[e] = (id >= 0) ? g_part_val[src] : -INFINITY;
    s_i[e] = (id >= 0) ? (id + p * slice) : kNoId;
  }
}

__device__ __forceinline__ float combine_lse(int32_t row, int32_t parts) {
  float top = -INFINITY;
  for (int32_t p = 0; p < parts; ++p) {
    top = fmaxf(top, g_part_lse[row * parts + p]);
  }
  if (!isfinite(top)) return top;
  float sum = 0.0f;
  for (int32_t p = 0; p < parts; ++p) {
    sum += expf(g_part_lse[row * parts + p] - top);
  }
  return top + logf(sum);
}

__global__ __launch_bounds__(256, 2) void topk_merge_parts_kernel(
    OnecatLocalTopkDesc a, int32_t parts) {
  __shared__ float s_v[kMaxParts * kPartK];
  __shared__ int32_t s_i[kMaxParts * kPartK];
  __shared__ float s_out_v[kPartK];
  __shared__ int32_t s_out_i[kPartK];
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t k = a.k;

  load_parts(row, parts, k, a.local_vocab_size / parts, tid, 256, s_v, s_i);
  if (tid < k) {
    s_out_v[tid] = -INFINITY;
    s_out_i[tid] = -1;
  }
  __syncthreads();
  for (int32_t e = tid; e < parts * k; e += 256) {
    if (s_i[e] == kNoId) continue;
    const int32_t rank = rank_in_parts(s_v, s_i, parts, k, s_v[e], s_i[e]);
    if (rank < k) {
      s_out_v[rank] = s_v[e];
      s_out_i[rank] = a.vocab_offset + s_i[e];
    }
  }
  __syncthreads();

  uint32_t* const packed =
      (a.out_packed != nullptr)
          ? (a.out_packed + static_cast<int64_t>(row) * (2 * k + 2))
          : nullptr;
  if (tid < k) {
    const int64_t at = static_cast<int64_t>(row) * k + tid;
    if (a.out_topk_vals != nullptr) a.out_topk_vals[at] = s_out_v[tid];
    if (a.out_topk_ids != nullptr) a.out_topk_ids[at] = s_out_i[tid];
    if (packed != nullptr) {
      packed[tid] = __float_as_uint(s_out_v[tid]);
      packed[k + tid] = static_cast<uint32_t>(s_out_i[tid]);
    }
  }
  if (tid == 0) {
    float probe = -INFINITY;
    if (a.probe_token_ids != nullptr) {
      const int32_t loc = a.probe_token_ids[row] - a.vocab_offset;
      if (loc >= 0 && loc < a.local_vocab_size) {
        const float v = __half2float(
            static_cast<const __half*>(a.logits)
                [static_cast<int64_t>(row) * a.local_vocab_size + loc]);
        if (!isnan(v)) probe = v;
      }
    }
    if (a.out_probe_vals != nullptr) a.out_probe_vals[row] = probe;
    if (a.out_local_lse != nullptr || packed != nullptr) {
      const float lse = combine_lse(row, parts);
      if (a.out_local_lse != nullptr) a.out_local_lse[row] = lse;
      if (packed != nullptr) packed[2 * k] = __float_as_uint(lse);
    }
    if (packed != nullptr) packed[2 * k + 1] = __float_as_uint(probe);
  }
}

// One vocabulary slice: counts its logits above mean + 1.5 sigma (about 7%) by key. The slice fits
// in L1, so the second scan is cheap and few elements need an atomic.
__global__ __launch_bounds__(256, 2) void topk_histogram_kernel(
    const uint4* __restrict__ logits, int32_t vocab, int32_t parts) {
  __shared__ uint32_t s_hist[kBins];
  __shared__ float s_sum[8], s_sq[8];
  __shared__ uint32_t s_floor;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t n = vocab / parts / 8;
  const uint4* const x =
      logits + static_cast<int64_t>(row) * (vocab / 8) + blockIdx.x * n;

  for (int32_t b = tid; b < kBins; b += 256) s_hist[b] = 0u;
  float sum = 0.0f, sq = 0.0f;
  for (int32_t i = tid; i < n; i += 256) {
    const uint4 v = __ldg(x + i);
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float2 f = __half22float2(*reinterpret_cast<const half2*>(&w[q]));
      sum += f.x + f.y;
      sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
    }
  }
  sum = warp_reduce_sum(sum);
  sq = warp_reduce_sum(sq);
  if ((tid & 31) == 0) {
    s_sum[tid >> 5] = sum;
    s_sq[tid >> 5] = sq;
  }
  __syncthreads();
  if (tid == 0) {
    float a = 0.0f, b = 0.0f;
    for (int w = 0; w < 8; ++w) {
      a += s_sum[w];
      b += s_sq[w];
    }
    const float inv = 1.0f / (static_cast<float>(n) * 8.0f);
    const float mean = a * inv;
    const float sigma = sqrtf(fmaxf(b * inv - mean * mean, 0.0f));
    s_floor = ordered_key(__half_as_ushort(__float2half_rn(mean + 1.5f * sigma)));
    atomicMax(&g_floor[row], s_floor);
  }
  __syncthreads();
  const uint32_t floor_key = s_floor;
  for (int32_t i = tid; i < n; i += 256) {
    const uint4 v = __ldg(x + i);
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint32_t lo = ordered_key(w[q]), hi = ordered_key(w[q] >> 16);
      if (lo >= floor_key) atomicAdd(&s_hist[lo >> 4], 1u);
      if (hi >= floor_key) atomicAdd(&s_hist[hi >> 4], 1u);
    }
  }
  __syncthreads();
  for (int32_t b = tid; b < kBins; b += 256) {
    if (s_hist[b] != 0u) atomicAdd(&g_hist[row * kBins + b], s_hist[b]);
  }
}

// Lowest key whose tokens all fit in the candidate list. Clears the scratch for the next call.
__global__ __launch_bounds__(256, 2) void topk_threshold_kernel() {
  __shared__ uint32_t s_hist[kBins];
  __shared__ uint32_t s_chunk[256];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  // Slices counted from their own floor up: bins above the highest floor are complete.
  const int32_t first = static_cast<int32_t>(g_floor[row] >> 4) + 1;
  uint32_t total = 0u;
  for (int32_t i = 0; i < kBins / 256; ++i) {
    const int32_t b = tid * (kBins / 256) + i;
    const uint32_t c = (b >= first) ? g_hist[row * kBins + b] : 0u;
    g_hist[row * kBins + b] = 0u;
    s_hist[b] = c;
    total += c;
  }
  s_chunk[tid] = total;
  __syncthreads();
  if (tid == 0) {
    uint32_t taken = 0u;
    int32_t c = 255;
    while (c >= 0 && taken + s_chunk[c] <= static_cast<uint32_t>(kCands)) {
      taken += s_chunk[c--];
    }
    int32_t bin = (c + 1) * (kBins / 256);
    while (bin > 0 &&
           taken + s_hist[bin - 1] <= static_cast<uint32_t>(kCands)) {
      taken += s_hist[--bin];
    }
    if (bin < first) bin = first;
    g_threshold[row] = static_cast<uint32_t>(bin) << 4;
    g_cand_count[row] = 0u;
    g_floor[row] = 0u;
  }
}

__global__ __launch_bounds__(256, 4) void topk_collect_kernel(
    const uint4* __restrict__ logits, int32_t vocab, int32_t parts) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t n = vocab / parts / 8;
  const int32_t base = static_cast<int32_t>(blockIdx.x) * n;
  const uint4* const x = logits + static_cast<int64_t>(row) * (vocab / 8) + base;
  const uint32_t threshold = g_threshold[row];
  for (int32_t i = tid; i < n; i += 256) {
    const uint4 v = __ldg(x + i);
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const uint32_t key = ordered_key((q & 1) ? (w[q >> 1] >> 16) : w[q >> 1]);
      if (key < threshold) continue;
      const uint32_t at = atomicAdd(&g_cand_count[row], 1u);
      if (at < static_cast<uint32_t>(kCands)) {
        g_cand_coarse[row * kCands + at] = key_to_float(key);
        g_cand_id[row * kCands + at] = (base + i) * 8 + q;
      }
    }
  }
}

// Exact dot products: 8 CTAs per row, 8 warps x 4 candidates each, FP32 sum, FP16 result.
__global__ __launch_bounds__(256, 2) void topk_exact_dot_kernel(
    const __half* __restrict__ input, const __half* __restrict__ weight,
    int32_t hidden) {
  __shared__ float s_x[4096];
  const int32_t row = static_cast<int32_t>(blockIdx.x) >> 3;
  const int32_t group = static_cast<int32_t>(blockIdx.x) & 7;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5, lane = tid & 31;
  const __half* const x = input + static_cast<int64_t>(row) * hidden;
  for (int32_t i = tid; i < hidden; i += 256) s_x[i] = __half2float(__ldg(x + i));
  __syncthreads();

  for (int32_t c = 0; c < 4; ++c) {
    const int32_t at = group * 32 + warp * 4 + c;
    const int32_t slot = row * kCands + at;
    const int32_t id =
        (at < static_cast<int32_t>(g_cand_count[row])) ? g_cand_id[slot] : -1;
    float dot = 0.0f;
    if (id >= 0) {
      const uint4* const w = reinterpret_cast<const uint4*>(
          weight + static_cast<int64_t>(id) * hidden);
      for (int32_t q = lane; q < (hidden >> 3); q += 32) {
        const uint4 v = __ldg(w + q);
        const float* const xs = s_x + q * 8;
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(&v.x));
        const float2 b = __half22float2(*reinterpret_cast<const half2*>(&v.y));
        const float2 d = __half22float2(*reinterpret_cast<const half2*>(&v.z));
        const float2 f = __half22float2(*reinterpret_cast<const half2*>(&v.w));
        dot = fmaf(xs[0], a.x, dot);
        dot = fmaf(xs[1], a.y, dot);
        dot = fmaf(xs[2], b.x, dot);
        dot = fmaf(xs[3], b.y, dot);
        dot = fmaf(xs[4], d.x, dot);
        dot = fmaf(xs[5], d.y, dot);
        dot = fmaf(xs[6], f.x, dot);
        dot = fmaf(xs[7], f.y, dot);
      }
    }
    dot = warp_reduce_sum(dot);
    if (lane == 0) {
      const float v = __half2float(__float2half_rn(dot));
      g_cand_exact[slot] = (id >= 0 && !isnan(v)) ? v : -INFINITY;
    }
  }
}

// Sorts the exact values and packs the best 64 as onecat_local_topk_fp16 does, with the row's
// ceiling in the probe slot.
__global__ __launch_bounds__(256, 4) void topk_emit_candidates_kernel(
    uint32_t* __restrict__ out_packed, int32_t vocab_offset) {
  __shared__ float s_v[kCands];
  __shared__ int32_t s_i[kCands];
  __shared__ float s_err[8];
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t src = row * kCands + tid;
  const float v = g_cand_exact[src];
  const bool ok = isfinite(v);
  const int32_t id = ok ? g_cand_id[src] : kNoId;
  s_v[tid] = ok ? v : -INFINITY;
  s_i[tid] = id;
  const float err =
      warp_reduce_max(ok ? fabsf(v - g_cand_coarse[src]) : 0.0f);
  if ((tid & 31) == 0) s_err[tid >> 5] = err;
  uint32_t* const packed =
      out_packed + static_cast<int64_t>(row) * (2 * kPartK + 2);
  if (tid < kPartK) {
    packed[tid] = __float_as_uint(-INFINITY);
    packed[kPartK + tid] = 0xFFFFFFFFu;
  }
  __syncthreads();
  if (ok) {
    int32_t rank = 0;
    for (int32_t j = 0; j < kCands; ++j) {
      rank += better(s_v[j], s_i[j], v, id) ? 1 : 0;
    }
    if (rank < kPartK) {
      packed[rank] = __float_as_uint(v);
      packed[kPartK + rank] = static_cast<uint32_t>(vocab_offset + id);
    }
  }
  if (tid == 0) {
    float e = 0.0f;
    for (int w = 0; w < 8; ++w) e = fmaxf(e, s_err[w]);
    // No logsumexp: only samplers that stay inside the list use this result.
    packed[2 * kPartK] = __float_as_uint(-INFINITY);
    packed[2 * kPartK + 1] = __float_as_uint(
        key_to_float(g_threshold[row] - 1u) + kErrorMargin * e);
  }
}

// Top-K of every vocabulary slice of `d` into the g_part_* scratch.
OnecatStatus run_slices(const OnecatLocalTopkDesc& d, int32_t parts,
                        OnecatStream stream) {
  OnecatLocalTopkDesc s{};
  void *val = nullptr, *id = nullptr, *lse = nullptr;
  cudaError_t err = cudaGetSymbolAddress(&val, g_part_val);
  if (err == cudaSuccess) err = cudaGetSymbolAddress(&id, g_part_id);
  if (err == cudaSuccess) err = cudaGetSymbolAddress(&lse, g_part_lse);
  if (err != cudaSuccess) {
    return onecat::detail::check_cuda(err, "topk slices: scratch address");
  }
  s.logits = d.logits;
  s.temperatures = d.temperatures;
  s.out_topk_vals = static_cast<float*>(val);
  s.out_topk_ids = static_cast<int32_t*>(id);
  s.out_local_lse = static_cast<float*>(lse);
  s.num_rows = d.num_rows * parts;
  s.local_vocab_size = d.local_vocab_size / parts;
  s.k = d.k;
  s.rows_per_seq = ((d.rows_per_seq > 1) ? d.rows_per_seq : 1) * parts;
  return onecat_local_topk_fp16(&s, stream);
}

}  // namespace

namespace onecat::sm70 {

bool split_local_topk_fp16(const OnecatLocalTopkDesc& desc, OnecatStream stream,
                           OnecatStatus* out_status) {
  if (desc.logits_fp32 ||
      !split_eligible(desc.num_rows, desc.local_vocab_size, desc.k) ||
      (reinterpret_cast<uintptr_t>(desc.logits) & 15u) != 0u) {
    return false;
  }
  const int32_t parts = parts_for_rows(desc.num_rows);
  *out_status = run_slices(desc, parts, stream);
  if (*out_status != ONECAT_OK) return true;
  topk_merge_parts_kernel<<<static_cast<unsigned>(desc.num_rows), 256, 0,
                            onecat::detail::unwrap_stream(stream)>>>(desc,
                                                                     parts);
  *out_status = onecat::detail::check_cuda(cudaGetLastError(),
                                           "onecat_local_topk_fp16(merge)");
  return true;
}

}  // namespace onecat::sm70

extern "C" OnecatStatus onecat_lm_head_int4_qpn4_sampled_topk_sm70(
    const OnecatLmHeadQpnDesc* desc, void* coarse_logits, void* out_packed,
    OnecatStream stream) {
  if (desc == nullptr || desc->input == nullptr || desc->codes == nullptr ||
      desc->scales_f16 == nullptr || desc->fp16_weight == nullptr ||
      coarse_logits == nullptr || out_packed == nullptr || desc->k <= 0 ||
      (reinterpret_cast<uintptr_t>(coarse_logits) & 15u) != 0u ||
      desc->k > 4096 || (desc->k % 256) != 0 ||
      !split_eligible(desc->m, desc->n, kPartK)) {
    onecat::detail::set_last_error(
        "onecat_lm_head_int4_qpn4_sampled_topk_sm70: invalid desc/dims");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "sampled_topk(dev)");
  }
  void* outputs[1] = {coarse_logits};
  const int32_t n_list[1] = {desc->n};
  OnecatGemmInt8Qpn8Desc coarse{};
  coarse.a = desc->input;
  coarse.codes = desc->codes;
  coarse.scales_f16 = desc->scales_f16;
  coarse.outputs = outputs;
  coarse.n_list = n_list;
  coarse.num_outs = 1;
  coarse.m = desc->m;
  coarse.k = desc->k;
  coarse.alpha = 1.0f;
  OnecatStatus st = onecat_gemm_int4_qpn4_sm70(&coarse, stream);
  if (st != ONECAT_OK) return st;

  const int32_t parts = parts_for_rows(desc->m);
  const cudaStream_t cs = onecat::detail::unwrap_stream(stream);
  const unsigned rows = static_cast<unsigned>(desc->m);
  const dim3 slices(static_cast<unsigned>(parts), rows);
  const auto* logits = static_cast<const uint4*>(coarse_logits);
  topk_histogram_kernel<<<slices, 256, 0, cs>>>(logits, desc->n, parts);
  topk_threshold_kernel<<<rows, 256, 0, cs>>>();
  topk_collect_kernel<<<slices, 256, 0, cs>>>(logits, desc->n, parts);
  topk_exact_dot_kernel<<<rows * 8u, 256, 0, cs>>>(
      static_cast<const __half*>(desc->input),
      static_cast<const __half*>(desc->fp16_weight), desc->k);
  topk_emit_candidates_kernel<<<rows, 256, 0, cs>>>(
      static_cast<uint32_t*>(out_packed), desc->vocab_offset);
  return onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_lm_head_int4_qpn4_sampled_topk_sm70");
}
