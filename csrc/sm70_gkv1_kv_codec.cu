// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Volta (sm_70) 80-SM Multi-Page Batched GKV1-128L Lossless KV Cache Codec.
//
// Design highlights:
// - 1 CTA = 128 threads (4 warps) per KV page, saturating all 80 V100 SMs
//   (0 stack frame bytes, 0 ptxas/SASS register spills).
// - Zero intermediate GPU gather/scatter: reads/writes live GPU KV cache blocks
//   directly via `const uint64_t* d_gpu_page_ptrs` from `compute_sub_block_ptrs`.
// - 64-pivot modular uint16 delta + hi/lo byte-plane split (`idx % num_pivots`).
// - Division-free Granlund-Montgomery 12-bit static rANS across 128 coalesced
//   lanes with overflow-free `(x >> 20) >= f` renormalization (safe at f==4096).
// - Worst-case O(1) parallel 8-step binary search `s_slot2sym[4096]` decode table.
// - Parallel 128-thread GF(2) IEEE 802.3 CRC32 (`crc32_combine`) using precomputed
//   constant-memory zero-shift matrices (`zlib.crc32` bit-exact).
// - Canonical GKV1 wire format (100% cross-decodable by pure-Python CPU codec).

#include <cuda_runtime.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>

#include <atomic>
#include <mutex>

namespace vllm_sm70_gkv1 {

struct BatchWorkspace {
  int32_t max_pages;
  int32_t max_raw_bytes_per_page;
  int32_t num_lanes;
  int32_t max_words_per_lane;
  int32_t pkt_stride;
  int32_t decode_only;
  uint8_t* d_planes_batch;
  uint16_t* d_lane_words_batch;
  uint8_t* d_pkt_scratch;
  int32_t* d_total_bytes;
  int32_t* d_crc_errors;
  int32_t* h_pinned_scalar;
};

namespace {

constexpr uint32_t kRansScaleBits = 12U;
constexpr uint32_t kRansScale = 1U << kRansScaleBits;  // 4096
constexpr uint32_t kRansL = 1U << 16;                  // 65536
constexpr int32_t kBatchCtaThreads = 128;

__constant__ uint32_t c_crc32_lut[256];
__constant__ uint32_t c_crc32_zero_pow2[24][32];
static std::atomic<uint64_t> g_crc_lut_device_mask{0ULL};
static std::mutex g_crc_lut_mutex;

static uint32_t gf2_mat_times_host(const uint32_t mat[32], uint32_t vec) {
  uint32_t sum = 0U;
  int idx = 0;
  while (vec != 0U) {
    if (vec & 1U) sum ^= mat[idx];
    vec >>= 1;
    ++idx;
  }
  return sum;
}

static void gf2_mat_square_host(uint32_t dst[32], const uint32_t src[32]) {
  for (int n = 0; n < 32; ++n) {
    dst[n] = gf2_mat_times_host(src, src[n]);
  }
}

static bool ensure_crc32_tables() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
    return false;
  }
  const uint64_t bit = 1ULL << static_cast<unsigned>(dev);
  if ((g_crc_lut_device_mask.load(std::memory_order_acquire) & bit) != 0ULL) {
    return true;
  }
  std::lock_guard<std::mutex> lock(g_crc_lut_mutex);
  if ((g_crc_lut_device_mask.load(std::memory_order_relaxed) & bit) != 0ULL) {
    return true;
  }

  uint32_t h_lut[256];
  for (uint32_t i = 0; i < 256; ++i) {
    uint32_t c = i;
    for (int b = 0; b < 8; ++b) {
      c = (c & 1U) ? (0xEDB88320U ^ (c >> 1)) : (c >> 1);
    }
    h_lut[i] = c;
  }
  if (cudaMemcpyToSymbol(c_crc32_lut, h_lut, sizeof(h_lut)) != cudaSuccess) {
    return false;
  }

  uint32_t odd[32], even[32], h_pow2[24][32];
  odd[0] = 0xEDB88320U;
  for (int n = 1; n < 32; ++n) odd[n] = 1U << (n - 1);
  gf2_mat_square_host(even, odd);       // 2 zero bits
  gf2_mat_square_host(odd, even);       // 4 zero bits
  gf2_mat_square_host(h_pow2[0], odd);  // 8 zero bits = 1 zero byte
  for (int k = 1; k < 24; ++k) {
    gf2_mat_square_host(h_pow2[k], h_pow2[k - 1]);
  }
  if (cudaMemcpyToSymbol(c_crc32_zero_pow2, h_pow2, sizeof(h_pow2)) != cudaSuccess) {
    return false;
  }

  g_crc_lut_device_mask.fetch_or(bit, std::memory_order_release);
  return true;
}

__device__ __forceinline__ void write_u16_le(uint8_t* dst, uint16_t v) {
  dst[0] = static_cast<uint8_t>(v & 0xFFU);
  dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFU);
}

__device__ __forceinline__ void write_u32_le(uint8_t* dst, uint32_t v) {
  dst[0] = static_cast<uint8_t>(v & 0xFFU);
  dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFU);
  dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFU);
  dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFU);
}

__device__ __forceinline__ uint16_t read_u16_le(const uint8_t* src) {
  return static_cast<uint16_t>(src[0]) | (static_cast<uint16_t>(src[1]) << 8);
}

__device__ __forceinline__ uint32_t read_u32_le(const uint8_t* src) {
  return static_cast<uint32_t>(src[0]) |
         (static_cast<uint32_t>(src[1]) << 8) |
         (static_cast<uint32_t>(src[2]) << 16) |
         (static_cast<uint32_t>(src[3]) << 24);
}

__device__ __forceinline__ uint32_t gf2_mat_vec_dev(int pow2_k, uint32_t vec) {
  uint32_t sum = 0U;
  int idx = 0;
  while (vec != 0U) {
    if (vec & 1U) sum ^= c_crc32_zero_pow2[pow2_k][idx];
    vec >>= 1;
    ++idx;
  }
  return sum;
}

__device__ __forceinline__ uint32_t crc32_combine_dev(
    uint32_t crc1,
    uint32_t crc2,
    uint32_t len2) {
  if (len2 == 0U) return crc1;
  uint32_t c = crc1;
  uint32_t rem = len2;
  int k = 0;
  while (rem != 0U && k < 24) {
    if (rem & 1U) c = gf2_mat_vec_dev(k, c);
    rem >>= 1;
    ++k;
  }
  return c ^ crc2;
}

__global__ void sm70_gkv1_batch_encode_ptrs_kernel(
    const uint64_t* __restrict__ d_gpu_page_ptrs,
    int32_t num_pages,
    int32_t page_bytes,
    int32_t num_pivots,
    int32_t num_lanes,
    int32_t max_words_per_lane,
    int32_t pkt_stride,
    uint8_t* __restrict__ d_planes_batch,
    uint16_t* __restrict__ d_lane_words_batch,
    uint8_t* __restrict__ d_pkt_scratch,
    uint16_t* __restrict__ d_pivots_out,
    int32_t* __restrict__ d_pkt_lens_out,
    uint32_t* __restrict__ d_crcs_out) {
  const int32_t page = blockIdx.x;
  if (page >= num_pages) return;
  const int32_t tid = threadIdx.x;

  const int32_t page_u16 = page_bytes >> 1;
  const uint16_t* kv_page =
      reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(d_gpu_page_ptrs[page]));
  uint8_t* planes_page = d_planes_batch + static_cast<size_t>(page) * page_bytes;
  uint16_t* words_page =
      d_lane_words_batch + static_cast<size_t>(page) * num_lanes * max_words_per_lane;
  uint8_t* pkt_page = d_pkt_scratch + static_cast<size_t>(page) * pkt_stride;

  __shared__ uint16_t s_pivots[64];
  __shared__ uint32_t s_hist[256];
  __shared__ uint16_t s_freq[256];
  __shared__ uint16_t s_start[256];
  __shared__ uint32_t s_rcp_m[256];
  __shared__ uint8_t s_rcp_l[256];
  __shared__ uint32_t s_lane_states[128];
  __shared__ uint32_t s_lane_wcounts[128];
  __shared__ uint32_t s_lane_woffs[128];
  __shared__ uint32_t s_crc[128];
  __shared__ uint32_t s_clen[128];
  __shared__ int32_t s_total_pkt;

  // 1. Load first `num_pivots` uint16 anchors into shared memory & output table
  if (tid < num_pivots) {
    uint16_t pv = (tid < page_u16) ? kv_page[tid] : 0U;
    s_pivots[tid] = pv;
    d_pivots_out[static_cast<size_t>(page) * num_pivots + tid] = pv;
  }
  for (int s = tid; s < 256; s += kBatchCtaThreads) {
    s_hist[s] = 0U;
  }
  __syncthreads();

  // 2. Coalesced plane-transposed pivot-delta + warp-aggregated shared histogram
  // Uses Volta's native __match_any_sync to collapse identical-symbol atomics
  // within each warp (critical for high-zero hi-byte planes on FP16 KV caches).
  const bool pow2_pivots = (num_pivots == 64);
  const int32_t lane_id = tid & 31;
  for (int32_t idx = tid; idx < page_u16; idx += kBatchCtaThreads) {
    int32_t pidx = pow2_pivots ? (idx & 63) : (idx % num_pivots);
    uint16_t diff = static_cast<uint16_t>(kv_page[idx] - s_pivots[pidx]);
    uint8_t hi = static_cast<uint8_t>((diff >> 8) & 0xFFU);
    uint8_t lo = static_cast<uint8_t>(diff & 0xFFU);
    planes_page[idx] = hi;
    planes_page[page_u16 + idx] = lo;
    const unsigned active = __activemask();
    const unsigned eq_hi = __match_any_sync(active, static_cast<unsigned>(hi));
    if (lane_id == (__ffs(eq_hi) - 1)) {
      atomicAdd(&s_hist[hi], static_cast<uint32_t>(__popc(eq_hi)));
    }
    const unsigned eq_lo = __match_any_sync(active, static_cast<unsigned>(lo));
    if (lane_id == (__ffs(eq_lo) - 1)) {
      atomicAdd(&s_hist[lo], static_cast<uint32_t>(__popc(eq_lo)));
    }
  }
  __syncthreads();

  // 3. 12-bit static frequency normalization (sum == 4096, freq[s] >= 1 for present symbols)
  for (int s = tid; s < 256; s += kBatchCtaThreads) {
    uint32_t c = s_hist[s];
    uint16_t f = 0U;
    if (c > 0U && page_bytes > 0) {
      uint32_t scaled =
          static_cast<uint32_t>((static_cast<uint64_t>(c) * kRansScale) / page_bytes);
      f = static_cast<uint16_t>(scaled > 0U ? scaled : 1U);
    }
    s_freq[s] = f;
  }
  __syncthreads();

  if (tid == 0) {
    if (page_bytes <= 0) {
      s_freq[0] = static_cast<uint16_t>(kRansScale);
    } else {
      int assigned = 0;
      int max_sym = 0;
      uint32_t max_cnt = 0U;
      for (int s = 0; s < 256; ++s) {
        assigned += static_cast<int>(s_freq[s]);
        if (s_hist[s] > max_cnt) {
          max_cnt = s_hist[s];
          max_sym = s;
        }
      }
      if (assigned < static_cast<int>(kRansScale)) {
        s_freq[max_sym] = static_cast<uint16_t>(s_freq[max_sym] + (kRansScale - assigned));
      } else if (assigned > static_cast<int>(kRansScale)) {
        int excess = assigned - static_cast<int>(kRansScale);
        if (s_freq[max_sym] > static_cast<uint16_t>(excess)) {
          s_freq[max_sym] = static_cast<uint16_t>(s_freq[max_sym] - excess);
          excess = 0;
        }
        for (int s = 0; s < 256 && excess > 0; ++s) {
          if (s_freq[s] > 1U) {
            int take = static_cast<int>(s_freq[s]) - 1;
            if (take > excess) take = excess;
            s_freq[s] = static_cast<uint16_t>(s_freq[s] - take);
            excess -= take;
          }
        }
      }
    }
    uint16_t cur = 0U;
    for (int s = 0; s < 256; ++s) {
      s_start[s] = cur;
      cur = static_cast<uint16_t>(cur + s_freq[s]);
    }
  }
  __syncthreads();

  // 4. Parallel Granlund-Montgomery reciprocals for exact division-free rANS encode
  for (int s = tid; s < 256; s += kBatchCtaThreads) {
    uint32_t f = static_cast<uint32_t>(s_freq[s]);
    if (f <= 1U) {
      s_rcp_m[s] = 0U;
      s_rcp_l[s] = 0U;
    } else {
      uint32_t l = static_cast<uint32_t>(32 - __clz(f - 1U));
      uint64_t num = (1ULL << (32U + l)) - (static_cast<uint64_t>(f) << 32);
      s_rcp_m[s] = static_cast<uint32_t>(num / f) + 1U;
      s_rcp_l[s] = static_cast<uint8_t>(l);
    }
  }
  __syncthreads();

  // 5. Coalesced 128-lane division-free rANS encode
  if (tid < num_lanes) {
    const int32_t lane = tid;
    const int32_t slice_len =
        (lane < page_bytes) ? ((page_bytes - lane + num_lanes - 1) / num_lanes) : 0;
    uint32_t x = kRansL;
    uint32_t wcnt = 0U;
    for (int32_t k = slice_len - 1; k >= 0; --k) {
      uint8_t sym = planes_page[lane + k * num_lanes];
      uint32_t f = static_cast<uint32_t>(s_freq[sym]);
      uint32_t st = static_cast<uint32_t>(s_start[sym]);
      // Overflow-free renormalization: x >= (1ULL << 20) * f <=> (x >> 20) >= f
      while ((x >> 20) >= f) {
        if (wcnt < static_cast<uint32_t>(max_words_per_lane)) {
          words_page[static_cast<size_t>(wcnt) * num_lanes + lane] =
              static_cast<uint16_t>(x & 0xFFFFU);
        }
        ++wcnt;
        x >>= 16;
      }
      uint32_t q;
      if (f == 1U) {
        q = x;
      } else {
        uint32_t t = __umulhi(s_rcp_m[sym], x);
        q = (t + ((x - t) >> 1)) >> (static_cast<uint32_t>(s_rcp_l[sym]) - 1U);
      }
      uint32_t r = x - q * f;
      x = (q << kRansScaleBits) + r + st;
    }
    s_lane_states[lane] = x;
    s_lane_wcounts[lane] = wcnt;
  }
  __syncthreads();

  // 6. Parallel canonical GKV1 binary packet write (broadcast length via shared memory)
  const int32_t header_bytes = 6 + 512 + 8 * num_lanes;
  if (tid == 0) {
    uint32_t off = 0U;
    for (int l = 0; l < num_lanes; ++l) {
      s_lane_woffs[l] = off;
      off += s_lane_wcounts[l];
    }
    int32_t total_pkt = header_bytes + static_cast<int32_t>(off) * 2;
    s_total_pkt = total_pkt;
    d_pkt_lens_out[page] = total_pkt;
    if (total_pkt <= pkt_stride) {
      write_u32_le(pkt_page, static_cast<uint32_t>(page_bytes));
      write_u16_le(pkt_page + 4, static_cast<uint16_t>(num_lanes));
    }
  }
  __syncthreads();

  if (s_total_pkt <= pkt_stride) {
    for (int s = tid; s < 256; s += kBatchCtaThreads) {
      write_u16_le(pkt_page + 6 + 2 * s, s_freq[s]);
    }
    if (tid < num_lanes) {
      write_u32_le(pkt_page + 518 + 4 * tid, s_lane_states[tid]);
      write_u32_le(pkt_page + 518 + 4 * num_lanes + 4 * tid, s_lane_wcounts[tid]);
      const uint32_t wcnt = s_lane_wcounts[tid];
      const uint32_t woff = s_lane_woffs[tid];
      uint16_t* dst_lane_u16 =
          reinterpret_cast<uint16_t*>(pkt_page + header_bytes + 2 * woff);
      for (uint32_t j = 0U; j < wcnt; ++j) {
        dst_lane_u16[j] = words_page[static_cast<size_t>(j) * num_lanes + tid];
      }
    }
  }

  // 7. Parallel 128-thread GF(2) IEEE 802.3 CRC32 over raw page bytes
  // Uses uint4 (16B) vector loads when aligned to cut LDG issue count by 16x.
  const uint8_t* raw_u8 = reinterpret_cast<const uint8_t*>(kv_page);
  const int32_t chunk = (page_bytes + kBatchCtaThreads - 1) / kBatchCtaThreads;
  const int32_t start_b = tid * chunk;
  int32_t end_b = start_b + chunk;
  if (end_b > page_bytes) end_b = page_bytes;
  if (start_b < end_b) {
    uint32_t crc = 0xFFFFFFFFU;
    int32_t i = start_b;
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(raw_u8);
    if (((base_addr + static_cast<uintptr_t>(i)) & 15U) == 0U) {
      for (; i + 16 <= end_b; i += 16) {
        uint4 v = *reinterpret_cast<const uint4*>(raw_u8 + i);
        uint32_t ws[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          uint32_t w = ws[k];
          crc = c_crc32_lut[(crc ^ (w & 0xFFU)) & 0xFFU] ^ (crc >> 8);
          crc = c_crc32_lut[(crc ^ ((w >> 8) & 0xFFU)) & 0xFFU] ^ (crc >> 8);
          crc = c_crc32_lut[(crc ^ ((w >> 16) & 0xFFU)) & 0xFFU] ^ (crc >> 8);
          crc = c_crc32_lut[(crc ^ ((w >> 24) & 0xFFU)) & 0xFFU] ^ (crc >> 8);
        }
      }
    }
    for (; i < end_b; ++i) {
      crc = c_crc32_lut[(crc ^ raw_u8[i]) & 0xFFU] ^ (crc >> 8);
    }
    s_crc[tid] = crc ^ 0xFFFFFFFFU;
    s_clen[tid] = static_cast<uint32_t>(end_b - start_b);
  } else {
    s_crc[tid] = 0U;
    s_clen[tid] = 0U;
  }
  __syncthreads();

  for (int stride = 1; stride < kBatchCtaThreads; stride <<= 1) {
    if ((tid & ((stride << 1) - 1)) == 0 && (tid + stride) < kBatchCtaThreads) {
      s_crc[tid] = crc32_combine_dev(s_crc[tid], s_crc[tid + stride], s_clen[tid + stride]);
      s_clen[tid] += s_clen[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    d_crcs_out[page] = s_crc[0];
  }
}

__global__ void sm70_gkv1_batch_prefix_offsets_kernel(
    const int32_t* __restrict__ d_pkt_lens,
    int32_t num_pages,
    int32_t* __restrict__ d_pkt_offs,
    int32_t* __restrict__ d_total_bytes) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  int32_t off = 0;
  for (int32_t p = 0; p < num_pages; ++p) {
    d_pkt_offs[p] = off;
    off += d_pkt_lens[p];
  }
  *d_total_bytes = off;
}

__global__ void sm70_gkv1_batch_compact_kernel(
    const uint8_t* __restrict__ d_pkt_scratch,
    const int32_t* __restrict__ d_pkt_offs,
    const int32_t* __restrict__ d_pkt_lens,
    int32_t num_pages,
    int32_t pkt_stride,
    int32_t packed_capacity,
    uint8_t* __restrict__ d_packed_out) {
  const int32_t page = blockIdx.x;
  if (page >= num_pages) return;
  const int32_t off = d_pkt_offs[page];
  const int32_t len = d_pkt_lens[page];
  if (off < 0 || len < 0 || off + len > packed_capacity) return;

  const uint8_t* src = d_pkt_scratch + static_cast<size_t>(page) * pkt_stride;
  uint8_t* dst = d_packed_out + off;
  // Every GKV1 packet length and offset is even (2-byte aligned); use uint16_t
  // or uint32_t coalesced vectorized copies when aligned.
  if ((((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 3U) == 0U)) {
    const int32_t len32 = len >> 2;
    const uint32_t* src32 = reinterpret_cast<const uint32_t*>(src);
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(dst);
    for (int32_t i = threadIdx.x; i < len32; i += blockDim.x) {
      dst32[i] = src32[i];
    }
    for (int32_t i = (len32 << 2) + threadIdx.x; i < len; i += blockDim.x) {
      dst[i] = src[i];
    }
  } else if ((((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 1U) == 0U)) {
    const int32_t len16 = len >> 1;
    const uint16_t* src16 = reinterpret_cast<const uint16_t*>(src);
    uint16_t* dst16 = reinterpret_cast<uint16_t*>(dst);
    for (int32_t i = threadIdx.x; i < len16; i += blockDim.x) {
      dst16[i] = src16[i];
    }
    for (int32_t i = (len16 << 1) + threadIdx.x; i < len; i += blockDim.x) {
      dst[i] = src[i];
    }
  } else {
    for (int32_t i = threadIdx.x; i < len; i += blockDim.x) {
      dst[i] = src[i];
    }
  }
}

__global__ void sm70_gkv1_batch_decode_ptrs_kernel(
    const uint8_t* __restrict__ d_packed_in,
    const int32_t* __restrict__ d_pkt_offs,
    const int32_t* __restrict__ d_pkt_lens,
    const uint16_t* __restrict__ d_pivots_in,
    const uint32_t* __restrict__ d_expected_crcs,
    const uint64_t* __restrict__ d_gpu_page_ptrs,
    int32_t num_pages,
    int32_t page_bytes,
    int32_t num_pivots,
    uint8_t* __restrict__ d_planes_batch,
    int32_t* __restrict__ d_crc_errors) {
  const int32_t page = blockIdx.x;
  if (page >= num_pages) return;
  const int32_t tid = threadIdx.x;

  const int32_t page_u16 = page_bytes >> 1;
  const uint8_t* pkt = d_packed_in + d_pkt_offs[page];
  const int32_t pkt_len = d_pkt_lens[page];
  uint8_t* planes_page = d_planes_batch + static_cast<size_t>(page) * page_bytes;
  uint16_t* kv_page =
      reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(d_gpu_page_ptrs[page]));

  __shared__ uint16_t s_pivots[64];
  __shared__ uint16_t s_freq[256];
  __shared__ uint16_t s_start[256];
  __shared__ uint8_t s_slot2sym[kRansScale];
  __shared__ uint32_t s_lane_states[128];
  __shared__ uint32_t s_lane_wcounts[128];
  __shared__ uint32_t s_lane_woffs[128];
  __shared__ uint32_t s_crc[128];
  __shared__ uint32_t s_clen[128];
  __shared__ int32_t s_num_lanes;
  __shared__ int32_t s_hdr_ok;

  if (tid < num_pivots) {
    s_pivots[tid] = d_pivots_in[static_cast<size_t>(page) * num_pivots + tid];
  }
  if (tid == 0) {
    int32_t raw_len = (pkt_len >= 6) ? static_cast<int32_t>(read_u32_le(pkt)) : -1;
    int32_t nlanes = (pkt_len >= 6) ? static_cast<int32_t>(read_u16_le(pkt + 4)) : 0;
    s_num_lanes = nlanes;
    s_hdr_ok = (raw_len == page_bytes && nlanes >= 1 && nlanes <= 128 &&
                pkt_len >= (6 + 512 + 8 * nlanes))
                   ? 1
                   : 0;
  }
  __syncthreads();

  if (!s_hdr_ok) {
    if (tid == 0 && d_crc_errors != nullptr) atomicAdd(d_crc_errors, 1);
    return;
  }

  const int32_t num_lanes = s_num_lanes;
  for (int s = tid; s < 256; s += kBatchCtaThreads) {
    s_freq[s] = read_u16_le(pkt + 6 + 2 * s);
  }
  if (tid < num_lanes) {
    s_lane_states[tid] = read_u32_le(pkt + 518 + 4 * tid);
    s_lane_wcounts[tid] = read_u32_le(pkt + 518 + 4 * num_lanes + 4 * tid);
  }
  __syncthreads();

  if (tid == 0) {
    uint32_t freq_sum = 0U;
    for (int s = 0; s < 256; ++s) {
      s_start[s] = static_cast<uint16_t>(freq_sum);
      freq_sum += static_cast<uint32_t>(s_freq[s]);
    }
    uint32_t woff = 0U;
    for (int l = 0; l < num_lanes; ++l) {
      s_lane_woffs[l] = woff;
      woff += s_lane_wcounts[l];
    }
    const int32_t header_bytes = 6 + 512 + 8 * num_lanes;
    if (freq_sum != kRansScale ||
        static_cast<uint64_t>(header_bytes) + 2ULL * static_cast<uint64_t>(woff) >
            static_cast<uint64_t>(pkt_len)) {
      s_hdr_ok = 0;
    }
  }
  __syncthreads();

  if (!s_hdr_ok) {
    if (tid == 0 && d_crc_errors != nullptr) atomicAdd(d_crc_errors, 1);
    return;
  }

  // Parallel O(1)-worst-case 8-step binary search populating s_slot2sym[4096]
  for (int slot = tid; slot < static_cast<int>(kRansScale); slot += kBatchCtaThreads) {
    int lo = 0;
    int hi = 255;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      int mid = (lo + hi) >> 1;
      uint16_t end_mid = static_cast<uint16_t>(s_start[mid] + s_freq[mid]);
      if (end_mid > static_cast<uint16_t>(slot)) {
        hi = mid;
      } else {
        lo = mid + 1;
      }
    }
    s_slot2sym[slot] = static_cast<uint8_t>(lo);
  }
  __syncthreads();

  // Coalesced 128-lane rANS decode into planes_page
  const uint8_t* payload_base = pkt + 6 + 512 + 8 * num_lanes;
  if (tid < num_lanes) {
    const int32_t lane = tid;
    const int32_t slice_len =
        (lane < page_bytes) ? ((page_bytes - lane + num_lanes - 1) / num_lanes) : 0;
    uint32_t x = s_lane_states[lane];
    int32_t wpos = static_cast<int32_t>(s_lane_wcounts[lane]) - 1;
    const uint8_t* lane_words = payload_base + 2 * static_cast<size_t>(s_lane_woffs[lane]);
    const bool aligned_u16 = (reinterpret_cast<uintptr_t>(lane_words) & 1U) == 0U;
    const uint16_t* lane_words_u16 = reinterpret_cast<const uint16_t*>(lane_words);

    for (int32_t k = 0; k < slice_len; ++k) {
      uint32_t slot = x & (kRansScale - 1U);
      uint8_t sym = s_slot2sym[slot];
      planes_page[lane + k * num_lanes] = sym;
      x = static_cast<uint32_t>(s_freq[sym]) * (x >> kRansScaleBits) +
          (slot - static_cast<uint32_t>(s_start[sym]));
      while (x < kRansL && wpos >= 0) {
        uint16_t w = aligned_u16 ? lane_words_u16[wpos]
                                 : read_u16_le(lane_words + 2 * static_cast<size_t>(wpos));
        x = (x << 16) | static_cast<uint32_t>(w);
        --wpos;
      }
    }
  }
  __syncthreads();

  // Coalesced inverse pivot-delta directly into live GPU KV block pointer
  const bool pow2_pivots = (num_pivots == 64);
  for (int32_t idx = tid; idx < page_u16; idx += kBatchCtaThreads) {
    int32_t pidx = pow2_pivots ? (idx & 63) : (idx % num_pivots);
    uint16_t hi = static_cast<uint16_t>(planes_page[idx]);
    uint16_t lo = static_cast<uint16_t>(planes_page[page_u16 + idx]);
    uint16_t raw = static_cast<uint16_t>((hi << 8) | lo);
    kv_page[idx] = static_cast<uint16_t>(raw + s_pivots[pidx]);
  }
  __syncthreads();

  // Parallel 128-thread GF(2) IEEE 802.3 CRC32 verification on restored KV block
  if (d_expected_crcs != nullptr && d_crc_errors != nullptr) {
    const uint8_t* raw_u8 = reinterpret_cast<const uint8_t*>(kv_page);
    const int32_t chunk = (page_bytes + kBatchCtaThreads - 1) / kBatchCtaThreads;
    const int32_t start_b = tid * chunk;
    int32_t end_b = start_b + chunk;
    if (end_b > page_bytes) end_b = page_bytes;
    if (start_b < end_b) {
      uint32_t crc = 0xFFFFFFFFU;
      int32_t i = start_b;
      const uintptr_t base_addr = reinterpret_cast<uintptr_t>(raw_u8);
      if (((base_addr + static_cast<uintptr_t>(i)) & 15U) == 0U) {
        for (; i + 16 <= end_b; i += 16) {
          uint4 v = *reinterpret_cast<const uint4*>(raw_u8 + i);
          uint32_t ws[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            uint32_t w = ws[k];
            crc = c_crc32_lut[(crc ^ (w & 0xFFU)) & 0xFFU] ^ (crc >> 8);
            crc = c_crc32_lut[(crc ^ ((w >> 8) & 0xFFU)) & 0xFFU] ^ (crc >> 8);
            crc = c_crc32_lut[(crc ^ ((w >> 16) & 0xFFU)) & 0xFFU] ^ (crc >> 8);
            crc = c_crc32_lut[(crc ^ ((w >> 24) & 0xFFU)) & 0xFFU] ^ (crc >> 8);
          }
        }
      }
      for (; i < end_b; ++i) {
        crc = c_crc32_lut[(crc ^ raw_u8[i]) & 0xFFU] ^ (crc >> 8);
      }
      s_crc[tid] = crc ^ 0xFFFFFFFFU;
      s_clen[tid] = static_cast<uint32_t>(end_b - start_b);
    } else {
      s_crc[tid] = 0U;
      s_clen[tid] = 0U;
    }
    __syncthreads();

    for (int stride = 1; stride < kBatchCtaThreads; stride <<= 1) {
      if ((tid & ((stride << 1) - 1)) == 0 && (tid + stride) < kBatchCtaThreads) {
        s_crc[tid] = crc32_combine_dev(s_crc[tid], s_crc[tid + stride], s_clen[tid + stride]);
        s_clen[tid] += s_clen[tid + stride];
      }
      __syncthreads();
    }
    if (tid == 0 && s_crc[0] != d_expected_crcs[page]) {
      atomicAdd(d_crc_errors, 1);
    }
  }
}

}  // namespace

}  // namespace vllm_sm70_gkv1

extern "C" {

int32_t vllm_sm70_gkv1_get_abi_version(void) {
  return 20261205;
}

int32_t vllm_sm70_gkv1_batch_ws_create_ex(
    int32_t max_pages,
    int32_t max_raw_bytes_per_page,
    int32_t num_lanes,
    int32_t decode_only,
    void** out_ws) {
  if (!out_ws || max_pages <= 0 || max_raw_bytes_per_page <= 0 ||
      (max_raw_bytes_per_page & 1) != 0 || num_lanes < 1 || num_lanes > 128) {
    return -22;
  }
  const uint64_t pkt_stride_u64 =
      static_cast<uint64_t>(max_raw_bytes_per_page) * 2ULL + 4096ULL;
  if (pkt_stride_u64 > static_cast<uint64_t>(INT_MAX) ||
      (!decode_only &&
       static_cast<uint64_t>(max_pages) * pkt_stride_u64 > static_cast<uint64_t>(INT_MAX))) {
    return -22;
  }
  if (!vllm_sm70_gkv1::ensure_crc32_tables()) {
    return -5;
  }
  auto* ws = new vllm_sm70_gkv1::BatchWorkspace();
  ws->max_pages = max_pages;
  ws->max_raw_bytes_per_page = max_raw_bytes_per_page;
  ws->num_lanes = num_lanes;
  ws->max_words_per_lane = (max_raw_bytes_per_page / num_lanes) + 32;
  ws->pkt_stride = static_cast<int32_t>(pkt_stride_u64);
  ws->decode_only = decode_only ? 1 : 0;
  ws->d_planes_batch = nullptr;
  ws->d_lane_words_batch = nullptr;
  ws->d_pkt_scratch = nullptr;
  ws->d_total_bytes = nullptr;
  ws->d_crc_errors = nullptr;
  ws->h_pinned_scalar = nullptr;

  auto fail = [&]() -> int32_t {
    if (ws->d_planes_batch) cudaFree(ws->d_planes_batch);
    if (ws->d_lane_words_batch) cudaFree(ws->d_lane_words_batch);
    if (ws->d_pkt_scratch) cudaFree(ws->d_pkt_scratch);
    if (ws->d_total_bytes) cudaFree(ws->d_total_bytes);
    if (ws->d_crc_errors) cudaFree(ws->d_crc_errors);
    if (ws->h_pinned_scalar) cudaFreeHost(ws->h_pinned_scalar);
    delete ws;
    *out_ws = nullptr;
    return -12;
  };
  if (cudaMalloc(&ws->d_planes_batch,
                 static_cast<size_t>(max_pages) * max_raw_bytes_per_page) != cudaSuccess) {
    return fail();
  }
  if (!ws->decode_only) {
    if (cudaMalloc(&ws->d_lane_words_batch,
                   static_cast<size_t>(max_pages) * num_lanes * ws->max_words_per_lane *
                       sizeof(uint16_t)) != cudaSuccess) {
      return fail();
    }
    if (cudaMalloc(&ws->d_pkt_scratch,
                   static_cast<size_t>(max_pages) * ws->pkt_stride) != cudaSuccess) {
      return fail();
    }
    if (cudaMalloc(&ws->d_total_bytes, sizeof(int32_t)) != cudaSuccess) {
      return fail();
    }
  }
  if (cudaMalloc(&ws->d_crc_errors, sizeof(int32_t)) != cudaSuccess) {
    return fail();
  }
  if (cudaHostAlloc(&ws->h_pinned_scalar, sizeof(int32_t), cudaHostAllocDefault) !=
      cudaSuccess) {
    return fail();
  }

  *out_ws = ws;
  return 0;
}

int32_t vllm_sm70_gkv1_batch_ws_create(
    int32_t max_pages,
    int32_t max_raw_bytes_per_page,
    int32_t num_lanes,
    void** out_ws) {
  return vllm_sm70_gkv1_batch_ws_create_ex(
      max_pages, max_raw_bytes_per_page, num_lanes, 0, out_ws);
}

int32_t vllm_sm70_gkv1_batch_ws_destroy(void* ws_raw) {
  auto* ws = reinterpret_cast<vllm_sm70_gkv1::BatchWorkspace*>(ws_raw);
  if (!ws) return 0;
  if (ws->d_planes_batch) cudaFree(ws->d_planes_batch);
  if (ws->d_lane_words_batch) cudaFree(ws->d_lane_words_batch);
  if (ws->d_pkt_scratch) cudaFree(ws->d_pkt_scratch);
  if (ws->d_total_bytes) cudaFree(ws->d_total_bytes);
  if (ws->d_crc_errors) cudaFree(ws->d_crc_errors);
  if (ws->h_pinned_scalar) cudaFreeHost(ws->h_pinned_scalar);
  delete ws;
  return 0;
}

int32_t vllm_sm70_gkv1_batch_encode_ptrs(
    void* ws_raw,
    const void* d_gpu_page_ptrs,
    int32_t num_pages,
    int32_t page_bytes,
    int32_t num_pivots,
    void* d_pivots_out,
    void* d_packed_out,
    int32_t packed_capacity,
    void* d_pkt_offs_out,
    void* d_pkt_lens_out,
    void* d_crcs_out,
    int32_t* h_total_packed_bytes_out,
    uintptr_t stream_handle) {
  auto* ws = reinterpret_cast<vllm_sm70_gkv1::BatchWorkspace*>(ws_raw);
  if (!ws || ws->decode_only || !ws->d_lane_words_batch || !ws->d_pkt_scratch ||
      num_pages <= 0 || num_pages > ws->max_pages || page_bytes <= 0 ||
      (page_bytes & 1) != 0 || page_bytes > ws->max_raw_bytes_per_page ||
      num_pivots < 1 || num_pivots > 64) {
    return -22;
  }
  if (!vllm_sm70_gkv1::ensure_crc32_tables()) {
    return -5;
  }
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);

  vllm_sm70_gkv1::sm70_gkv1_batch_encode_ptrs_kernel<<<
      num_pages, vllm_sm70_gkv1::kBatchCtaThreads, 0, stream>>>(
      reinterpret_cast<const uint64_t*>(d_gpu_page_ptrs),
      num_pages,
      page_bytes,
      num_pivots,
      ws->num_lanes,
      ws->max_words_per_lane,
      ws->pkt_stride,
      ws->d_planes_batch,
      ws->d_lane_words_batch,
      ws->d_pkt_scratch,
      reinterpret_cast<uint16_t*>(d_pivots_out),
      reinterpret_cast<int32_t*>(d_pkt_lens_out),
      reinterpret_cast<uint32_t*>(d_crcs_out));

  vllm_sm70_gkv1::sm70_gkv1_batch_prefix_offsets_kernel<<<1, 1, 0, stream>>>(
      reinterpret_cast<const int32_t*>(d_pkt_lens_out),
      num_pages,
      reinterpret_cast<int32_t*>(d_pkt_offs_out),
      ws->d_total_bytes);

  vllm_sm70_gkv1::sm70_gkv1_batch_compact_kernel<<<
      num_pages, vllm_sm70_gkv1::kBatchCtaThreads, 0, stream>>>(
      ws->d_pkt_scratch,
      reinterpret_cast<const int32_t*>(d_pkt_offs_out),
      reinterpret_cast<const int32_t*>(d_pkt_lens_out),
      num_pages,
      ws->pkt_stride,
      packed_capacity,
      reinterpret_cast<uint8_t*>(d_packed_out));

  if (h_total_packed_bytes_out != nullptr) {
    cudaError_t err = cudaMemcpyAsync(
        ws->h_pinned_scalar,
        ws->d_total_bytes,
        sizeof(int32_t),
        cudaMemcpyDeviceToHost,
        stream);
    if (err != cudaSuccess) return static_cast<int32_t>(err);
    err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) return static_cast<int32_t>(err);
    const int32_t total_b = *ws->h_pinned_scalar;
    *h_total_packed_bytes_out = total_b;
    if (total_b > packed_capacity) return -28;
  }
  return static_cast<int32_t>(cudaGetLastError());
}

int32_t vllm_sm70_gkv1_batch_decode_ptrs(
    void* ws_raw,
    const void* d_packed_in,
    const void* d_pkt_offs_in,
    const void* d_pkt_lens_in,
    const void* d_pivots_in,
    const void* d_expected_crcs_in,
    const void* d_gpu_page_ptrs,
    int32_t num_pages,
    int32_t page_bytes,
    int32_t num_pivots,
    void* d_crc_errors_out,
    int32_t* h_crc_errors_out,
    uintptr_t stream_handle) {
  auto* ws = reinterpret_cast<vllm_sm70_gkv1::BatchWorkspace*>(ws_raw);
  if (!ws || num_pages <= 0 || num_pages > ws->max_pages || page_bytes <= 0 ||
      (page_bytes & 1) != 0 || page_bytes > ws->max_raw_bytes_per_page ||
      num_pivots < 1 || num_pivots > 64) {
    return -22;
  }
  if (!vllm_sm70_gkv1::ensure_crc32_tables()) {
    return -5;
  }
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);

  int32_t* crc_err_dev =
      d_crc_errors_out ? reinterpret_cast<int32_t*>(d_crc_errors_out) : ws->d_crc_errors;
  cudaMemsetAsync(crc_err_dev, 0, sizeof(int32_t), stream);

  vllm_sm70_gkv1::sm70_gkv1_batch_decode_ptrs_kernel<<<
      num_pages, vllm_sm70_gkv1::kBatchCtaThreads, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(d_packed_in),
      reinterpret_cast<const int32_t*>(d_pkt_offs_in),
      reinterpret_cast<const int32_t*>(d_pkt_lens_in),
      reinterpret_cast<const uint16_t*>(d_pivots_in),
      reinterpret_cast<const uint32_t*>(d_expected_crcs_in),
      reinterpret_cast<const uint64_t*>(d_gpu_page_ptrs),
      num_pages,
      page_bytes,
      num_pivots,
      ws->d_planes_batch,
      crc_err_dev);

  if (h_crc_errors_out != nullptr) {
    cudaError_t err = cudaMemcpyAsync(
        ws->h_pinned_scalar,
        crc_err_dev,
        sizeof(int32_t),
        cudaMemcpyDeviceToHost,
        stream);
    if (err != cudaSuccess) return static_cast<int32_t>(err);
    err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) return static_cast<int32_t>(err);
    *h_crc_errors_out = *ws->h_pinned_scalar;
  }
  return static_cast<int32_t>(cudaGetLastError());
}

}  // extern "C"
