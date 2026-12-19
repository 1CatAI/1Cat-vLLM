// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — GGUF MoE expert slot cache for routed experts offloaded to
// device-mapped pinned host memory (see OnecatMoeGgufExpertCacheDesc).
//   - Resolve (one warp): the pass's routed experts are marked; each one at a
//     host position takes the least recently used device slot no routed expert
//     of the pass uses (empty slots first) and the expert tables are updated.
//   - Swap (fixed grid): each job's incoming expert is read from its host
//     position into the slot while the slot's previous expert is written back
//     to that position (one PCIe read and one write per byte, 16-byte words).
// Everything is in device memory and every launch is fixed-size, so a CUDA
// graph replays it as is. A routed expert left at a host position (max_swaps
// reached, or no free slot) is read in place over PCIe by the GGUF MoE stages.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero getenv().

#include "../common/sm70_common.cuh"

namespace {

using onecat::sm70::check_kernel_launch;

constexpr int kMaxExperts = 1024;
constexpr int kMaxSlots = 2048;
constexpr int kMaxSwaps = 256;
constexpr int kSwapThreads = 256;
constexpr int kSwapCtas = 160;
constexpr unsigned long long kChunkBytes = 32ull * 1024ull;
constexpr unsigned kFull = 0xffffffffu;

struct CacheView {
  int32_t* where;
  int32_t* owner;
  uint32_t* stamp;
  uint32_t* clock;
  const uint64_t* slot13;
  const uint64_t* slot2;
  const uint64_t* host13;
  const uint64_t* host2;
  uint64_t* stats;
};

__device__ __forceinline__ CacheView cache_view(const OnecatMoeGgufExpertCacheDesc& d) {
  CacheView v;
  const int E = d.num_experts, N = d.num_slots, C = d.num_host;
  v.where = d.state;
  v.owner = d.state + E;
  v.stamp = reinterpret_cast<uint32_t*>(d.state + E + N);
  v.clock = reinterpret_cast<uint32_t*>(d.state + E + 2 * N);
  v.slot13 = d.addrs;
  v.slot2 = d.addrs + N;
  v.host13 = d.addrs + 2 * N;
  v.host2 = d.addrs + 2 * N + C;
  v.stats = d.addrs + 2 * N + 2 * C;
  return v;
}

// One warp. Lane 0 alone writes the slot / position bookkeeping of a swap.
__global__ __launch_bounds__(32, 1) void moe_gguf_expert_cache_resolve_kernel(
    OnecatMoeGgufExpertCacheDesc d) {
  __shared__ uint32_t need[kMaxExperts / 32];
  __shared__ int32_t miss[kMaxExperts];
  __shared__ uint32_t age[kMaxSlots];
  const int lane = threadIdx.x;
  const int E = d.num_experts, N = d.num_slots;
  const CacheView v = cache_view(d);
  const int words = (E + 31) / 32;
  for (int w = lane; w < words; w += 32) need[w] = 0u;
  __syncwarp();
  const uint32_t clock = *v.clock + 1u;
  for (int i = lane; i < d.num_routes; i += 32) {
    const int e = d.expert_ids[i];
    if (e >= 0 && e < E) atomicOr(&need[e >> 5], 1u << (e & 31));
  }
  __syncwarp();

  // Hits take this pass's stamp; misses are listed in expert order.
  int hits = 0, misses = 0;
  for (int base = 0; base < E; base += 32) {
    const int e = base + lane;
    const bool routed = e < E && ((need[e >> 5] >> (e & 31)) & 1u) != 0u;
    const int w = routed ? v.where[e] : 0;
    const bool hit = routed && w >= 0;
    const bool missed = routed && w < 0;
    if (hit) v.stamp[w] = clock;
    const unsigned mb = __ballot_sync(kFull, missed);
    if (missed) miss[misses + __popc(mb & ((1u << lane) - 1u))] = e;
    misses += __popc(mb);
    hits += __popc(__ballot_sync(kFull, hit));
  }
  __syncwarp();

  // Victim order: the oldest stamp first, empty slots before any; a slot used
  // by this pass (age 0) is never a victim.
  const int want = min(misses, d.max_swaps);
  if (want > 0) {
    for (int s = lane; s < N; s += 32) {
      age[s] = v.owner[s] < 0 ? 0xffffffffu : clock - v.stamp[s];
    }
  }
  __syncwarp();
  int swaps = 0;
  for (; swaps < want; ++swaps) {
    unsigned long long best = 0ull;
    for (int s = lane; s < N; s += 32) {
      const unsigned long long key =
          (static_cast<unsigned long long>(age[s]) << 32) |
          static_cast<unsigned long long>(0xffffffffu - static_cast<uint32_t>(s));
      if (age[s] != 0u && key > best) best = key;
    }
    for (int off = 16; off > 0; off >>= 1) {
      const unsigned long long o = __shfl_xor_sync(kFull, best, off);
      best = o > best ? o : best;
    }
    if (best == 0ull) break;  // every slot is routed by this pass
    const int s = static_cast<int>(0xffffffffu - static_cast<uint32_t>(best));
    if (lane == 0) {
      const int e = miss[swaps];
      const int p = -(v.where[e] + 1);
      const int prev = v.owner[s];
      v.where[e] = s;
      v.owner[s] = e;
      v.stamp[s] = clock;
      d.w13_table[e] = v.slot13[s];
      d.w2_table[e] = v.slot2[s];
      if (prev >= 0) {
        v.where[prev] = -(p + 1);
        d.w13_table[prev] = v.host13[p];
        d.w2_table[prev] = v.host2[p];
      }
      d.jobs[1 + 2 * swaps] = s;
      d.jobs[2 + 2 * swaps] = prev >= 0 ? p : -(p + 1);
      age[s] = 0u;
    }
    __syncwarp();
  }
  if (lane == 0) {
    d.jobs[0] = swaps;
    *v.clock = clock;
    v.stats[0] += static_cast<uint64_t>(hits);
    v.stats[1] += static_cast<uint64_t>(misses);
    v.stats[2] += static_cast<uint64_t>(swaps);
    v.stats[3] += static_cast<uint64_t>(misses - swaps);
    if (d.host_stats != nullptr) {
      volatile uint64_t* hs = d.host_stats;
      for (int i = 0; i < 4; ++i) hs[i] = v.stats[i];
    }
  }
}

// Swaps `len` bytes between a device slot and a host position (or copies when
// there is nothing to save). Each word is read on both sides before either is
// written, by the same thread.
__device__ __forceinline__ void swap_span(uint8_t* dev, uint8_t* host,
                                          unsigned long long len, bool save) {
  const unsigned long long a =
      reinterpret_cast<unsigned long long>(dev) | reinterpret_cast<unsigned long long>(host) | len;
  if ((a & 15ull) == 0ull) {
    uint4* dv = reinterpret_cast<uint4*>(dev);
    uint4* hv = reinterpret_cast<uint4*>(host);
    const long long n = static_cast<long long>(len / 16ull);
    for (long long i = threadIdx.x; i < n; i += 2 * kSwapThreads) {
      const long long j = i + kSwapThreads;
      const uint4 in0 = __ldcv(hv + i);
      const uint4 in1 = j < n ? __ldcv(hv + j) : in0;
      if (save) {
        const uint4 out0 = dv[i];
        const uint4 out1 = j < n ? dv[j] : out0;
        __stcg(hv + i, out0);
        if (j < n) __stcg(hv + j, out1);
      }
      dv[i] = in0;
      if (j < n) dv[j] = in1;
    }
    return;
  }
  for (unsigned long long i = threadIdx.x; i < len; i += kSwapThreads) {
    const uint8_t in = *reinterpret_cast<volatile uint8_t*>(host + i);
    if (save) *reinterpret_cast<volatile uint8_t*>(host + i) = dev[i];
    dev[i] = in;
  }
}

__global__ __launch_bounds__(kSwapThreads) void moe_gguf_expert_cache_swap_kernel(
    OnecatMoeGgufExpertCacheDesc d) {
  const int jobs = d.jobs[0];
  if (jobs <= 0) return;
  const CacheView v = cache_view(d);
  const unsigned long long b13 = d.w13_expert_bytes, b2 = d.w2_expert_bytes;
  const long long c13 = static_cast<long long>((b13 + kChunkBytes - 1) / kChunkBytes);
  const long long c2 = static_cast<long long>((b2 + kChunkBytes - 1) / kChunkBytes);
  const long long per = c13 + c2;
  const long long items = static_cast<long long>(jobs) * per;
  for (long long it = blockIdx.x; it < items; it += gridDim.x) {
    const int j = static_cast<int>(it / per);
    const long long r = it % per;
    const bool w2 = r >= c13;
    const unsigned long long off =
        static_cast<unsigned long long>(w2 ? r - c13 : r) * kChunkBytes;
    const int s = d.jobs[1 + 2 * j];
    const int code = d.jobs[2 + 2 * j];
    const bool save = code >= 0;
    const int p = save ? code : -(code + 1);
    const unsigned long long bytes = w2 ? b2 : b13;
    uint8_t* dev = reinterpret_cast<uint8_t*>(w2 ? v.slot2[s] : v.slot13[s]) + off;
    uint8_t* host = reinterpret_cast<uint8_t*>(w2 ? v.host2[p] : v.host13[p]) + off;
    const unsigned long long len = bytes - off < kChunkBytes ? bytes - off : kChunkBytes;
    swap_span(dev, host, len, save);
  }
}

__global__ void moe_gguf_expert_table_rebase_kernel(const uint64_t* src, uint64_t* dst,
                                                    int n, uint64_t lo, uint64_t len,
                                                    uint64_t to) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const uint64_t a = src[i];
  dst[i] = (a - lo < len) ? to + (a - lo) : a;
}

}  // namespace

extern "C" OnecatStatus onecat_moe_gguf_expert_cache_step(
    OnecatSession sess, const OnecatMoeGgufExpertCacheDesc* desc, OnecatStream stream) {
  if (sess == nullptr || desc == nullptr) {
    onecat::detail::set_last_error("onecat_moe_gguf_expert_cache_step: null session or desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const OnecatMoeGgufExpertCacheDesc& d = *desc;
  if (d.num_experts <= 0 || d.num_experts > kMaxExperts || d.num_slots < 0 ||
      d.num_slots > kMaxSlots || d.num_host < 0 || d.max_swaps < 0 ||
      d.max_swaps > kMaxSwaps || d.num_routes < 0) {
    onecat::detail::set_last_error(
        "onecat_moe_gguf_expert_cache_step: invalid sizes (E=%d N=%d C=%d swaps=%d routes=%d)",
        d.num_experts, d.num_slots, d.num_host, d.max_swaps, d.num_routes);
    return ONECAT_ERR_INVALID_ARG;
  }
  if (d.num_routes == 0) return ONECAT_OK;
  if (d.expert_ids == nullptr || d.w13_table == nullptr || d.w2_table == nullptr ||
      d.state == nullptr || d.addrs == nullptr || d.jobs == nullptr) {
    onecat::detail::set_last_error("onecat_moe_gguf_expert_cache_step: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_moe_gguf_expert_cache_step");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  moe_gguf_expert_cache_resolve_kernel<<<1, 32, 0, cu_stream>>>(d);
  OnecatStatus st = check_kernel_launch("moe_gguf_expert_cache_resolve_kernel");
  if (st != ONECAT_OK || d.max_swaps == 0) return st;
  moe_gguf_expert_cache_swap_kernel<<<kSwapCtas, kSwapThreads, 0, cu_stream>>>(d);
  return check_kernel_launch("moe_gguf_expert_cache_swap_kernel");
}

extern "C" OnecatStatus onecat_moe_gguf_expert_table_rebase(const uint64_t* src, uint64_t* dst,
                                                            int32_t n, uint64_t lo,
                                                            uint64_t len, uint64_t to,
                                                            OnecatStream stream) {
  if (n < 0 || n > 65536 || (n > 0 && (src == nullptr || dst == nullptr))) {
    onecat::detail::set_last_error("onecat_moe_gguf_expert_table_rebase: invalid table");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (n == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_moe_gguf_expert_table_rebase");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  moe_gguf_expert_table_rebase_kernel<<<(n + 255) / 256, 256, 0, cu_stream>>>(src, dst, n, lo,
                                                                              len, to);
  return check_kernel_launch("moe_gguf_expert_table_rebase_kernel");
}
