// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Two-rank and four-rank FP16 all-reduce through pinned host memory, for GPU
// groups without peer access (PCIe boxes with P2P disabled, KVM guests,
// mismatched boards).
// NCCL's LL protocol costs tens of microseconds for the small decode
// all-reduces there, and the custom all-reduce needs P2P/IPC. One kernel does
// the whole exchange: each block writes its chunk to a host slot, fences,
// raises a per-block flag, spins on peer flags, then reads peer chunks
// straight from host memory and reduces them. No CPU work and no stream
// synchronization, so it can be captured in CUDA graphs (the call counter
// lives in device memory and the last block advances it).
//
// Supported modes:
//   - world_size == 2: direct 1-shot FP16 exchange (unchanged bit-exact path):
//     out = mine + peer in FP16, one rounding and commutative, so both ranks
//     produce identical bits, the same as NCCL's two-rank FP16 sum.
//   - world_size == 4:
//       * Direct 1-shot (small payloads <= striped_min_bytes): each block
//         publishes its slice to pinned host memory, waits on 3 peers, and
//         computes deterministic FP32-accumulated ((r0+r1)+(r2+r3)) -> FP16.
//       * 2-phase striped Reduce-Scatter + All-Gather (medium/large payloads):
//         cuts peer H2D reads from 3x to 1.5x while remaining per-block
//         independent and 100% CUDA-graph capturable.
//   - Fused sum2 (host_reduce_sum2_out): folds (input_a + input_b) directly
//     into the host-reduce write phase without an intermediate buffer or kernel.
//
// Slot reuse: double buffering by call parity. Before call n+2 overwrites
// slot (n & 1), this rank has observed peer flags for call n+1, which peers
// raise only after finishing call n on their own streams.
//
// The exchange kernel is adapted from kernels/skinny_ar.cu of
// mzen17/v100-skinny-unify (https://github.com/mzen17/v100-skinny-unify),
// which carries this notice:
//
//   MIT License. Copyright (c) 2026 v100-skinny contributors
//
//   Permission is hereby granted, free of charge, to any person obtaining a
//   copy of this software and associated documentation files (the
//   "Software"), to deal in the Software without restriction, including
//   without limitation the rights to use, copy, modify, merge, publish,
//   distribute, sublicense, and/or sell copies of the Software, and to permit
//   persons to whom the Software is furnished to do so, subject to the
//   following conditions:
//
//   The above copyright notice and this permission notice shall be included
//   in all copies or substantial portions of the Software.
//
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
//   OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
//   MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN
//   NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
//   DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
//   OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE
//   USE OR OTHER DEALINGS IN THE SOFTWARE.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <torch/all.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace {

constexpr int kMaxRanks = 4;
constexpr int kMaxBlocks2 = 16;
constexpr int kMaxBlocks4 = 64;
constexpr int kMaxChunks = 64;
constexpr int kThreads = 256;
constexpr int kFlagStride = 32;  // one 128-byte cache line per flag

// Flags layout:
//   f1: [parity 2][rank 4][kMaxChunks] * kFlagStride uints (64 KiB)
//   f2: [parity 2][rank 4][kMaxChunks] * kFlagStride uints (64 KiB)
constexpr size_t kHalfFlagsUints =
    2ull * kMaxRanks * kMaxChunks * kFlagStride;
constexpr size_t kFlagsBytes = 2ull * kHalfFlagsUints * sizeof(unsigned);

struct Channel {
  void* host = nullptr;
  void* dev = nullptr;
  size_t map_bytes = 0;
  size_t slot_bytes = 0;
  unsigned* counters = nullptr;  // [0] call sequence, [1] finished blocks
  int rank = -1;
  int world_size = 2;
  int device = -1;
  size_t striped_min_bytes = 98304;  // 96 KiB default
};

std::mutex channels_mutex;
std::vector<std::unique_ptr<Channel>> channels;

Channel& channel(int64_t handle) {
  std::lock_guard<std::mutex> lock(channels_mutex);
  TORCH_CHECK(handle >= 0 && handle < static_cast<int64_t>(channels.size()) &&
                  channels[handle],
              "host_reduce: unknown handle ", handle);
  return *channels[handle];
}

__device__ __forceinline__ int4 load_volatile(const int4* p) {
  int4 v;
  asm volatile("ld.volatile.global.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ unsigned load_flag_volatile(const unsigned* p) {
  unsigned v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ void store_flag_volatile(unsigned* p, unsigned v) {
  asm volatile("st.volatile.global.u32 [%0], %1;" :: "l"(p), "r"(v));
}

__device__ __forceinline__ int4 add_half8(int4 a, int4 b) {
  const half2* pa = reinterpret_cast<const half2*>(&a);
  const half2* pb = reinterpret_cast<const half2*>(&b);
  int4 o;
  half2* po = reinterpret_cast<half2*>(&o);
#pragma unroll
  for (int i = 0; i < 4; i++) po[i] = __hadd2(pa[i], pb[i]);
  return o;
}

// Deterministic FP32-accumulated 4-way FP16 sum: ((r0 + r1) + (r2 + r3)).
// Identical bit output on all 4 ranks regardless of local rank id.
__device__ __forceinline__ int4 add4_fp32_to_half8(int4 r0, int4 r1, int4 r2,
                                                   int4 r3) {
  const half2* p0 = reinterpret_cast<const half2*>(&r0);
  const half2* p1 = reinterpret_cast<const half2*>(&r1);
  const half2* p2 = reinterpret_cast<const half2*>(&r2);
  const half2* p3 = reinterpret_cast<const half2*>(&r3);
  int4 o;
  half2* po = reinterpret_cast<half2*>(&o);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 f0 = __half22float2(p0[i]);
    float2 f1 = __half22float2(p1[i]);
    float2 f2 = __half22float2(p2[i]);
    float2 f3 = __half22float2(p3[i]);
    float s0 = (f0.x + f1.x) + (f2.x + f3.x);
    float s1 = (f0.y + f1.y) + (f2.y + f3.y);
    po[i] = __floats2half2_rn(s0, s1);
  }
  return o;
}

__host__ __device__ __forceinline__ unsigned* flag_ptr(unsigned* base, int parity,
                                              int r, int chunk) {
  return base +
         (static_cast<size_t>(parity * kMaxRanks + r) * kMaxChunks + chunk) *
             kFlagStride;
}

__device__ __forceinline__ void advance_counters(unsigned* counters,
                                                 unsigned seq) {
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned finished = atomicAdd(counters + 1, 1u);
    if (finished == gridDim.x - 1) {
      counters[1] = 0;
      __threadfence();
      *reinterpret_cast<volatile unsigned*>(counters) = seq;
    }
  }
}

// ---------------- 2-rank kernel (original bit-exact path) ----------------
template <bool kSum2>
__global__ void __launch_bounds__(kThreads)
    host_reduce_kernel_2(const int4* __restrict__ x,
                         const int4* __restrict__ x2, int4* __restrict__ out,
                         int n8, unsigned* flags, int4* data, int rank,
                         int slot_int4, unsigned* counters) {
  __shared__ unsigned s_seq;
  if (threadIdx.x == 0) {
    s_seq = *reinterpret_cast<volatile unsigned*>(counters) + 1u;
  }
  __syncthreads();
  const unsigned seq = s_seq;
  const int parity = seq & 1u;
  const int peer = rank ^ 1;
  int4* my_slot = data + static_cast<size_t>(parity * 2 + rank) * slot_int4;
  const int4* peer_slot =
      data + static_cast<size_t>(parity * 2 + peer) * slot_int4;
  unsigned* my_flag = flag_ptr(flags, parity, rank, blockIdx.x);
  const unsigned* peer_flag = flag_ptr(flags, parity, peer, blockIdx.x);

  const int per_block = (n8 + gridDim.x - 1) / gridDim.x;
  const int begin = blockIdx.x * per_block;
  const int end = min(n8, begin + per_block);

  for (int i = begin + threadIdx.x; i < end; i += kThreads) {
    int4 v = kSum2 ? add_half8(x[i], x2[i]) : x[i];
    my_slot[i] = v;
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    store_flag_volatile(my_flag, seq);
    while (load_flag_volatile(peer_flag) != seq) {
    }
  }
  __syncthreads();
  for (int i = begin + threadIdx.x; i < end; i += kThreads) {
    int4 v = kSum2 ? add_half8(x[i], x2[i]) : x[i];
    out[i] = add_half8(v, load_volatile(peer_slot + i));
  }
  advance_counters(counters, seq);
}

// ---------------- 4-rank Direct 1-Shot kernel (small payloads) ----------------
template <bool kSum2>
__global__ void __launch_bounds__(kThreads)
    host_reduce_kernel_4_direct(const int4* __restrict__ x,
                                const int4* __restrict__ x2,
                                int4* __restrict__ out, int n8,
                                unsigned* flags1, int4* in_data, int rank,
                                int slot_int4, unsigned* counters) {
  __shared__ unsigned s_seq;
  if (threadIdx.x == 0) {
    s_seq = *reinterpret_cast<volatile unsigned*>(counters) + 1u;
  }
  __syncthreads();
  const unsigned seq = s_seq;
  const int parity = seq & 1u;

  const int4* s0 = in_data + static_cast<size_t>(parity * 4 + 0) * slot_int4;
  const int4* s1 = in_data + static_cast<size_t>(parity * 4 + 1) * slot_int4;
  const int4* s2 = in_data + static_cast<size_t>(parity * 4 + 2) * slot_int4;
  const int4* s3 = in_data + static_cast<size_t>(parity * 4 + 3) * slot_int4;
  int4* my_slot = in_data + static_cast<size_t>(parity * 4 + rank) * slot_int4;

  const int per_block = (n8 + gridDim.x - 1) / gridDim.x;
  const int begin = blockIdx.x * per_block;
  const int end = min(n8, begin + per_block);

  // Fast register-cached path when each thread handles <= 1 int4 (e.g. C1 decode).
  const bool single_iter = (end - begin) <= kThreads;
  int4 cached_mine = make_int4(0, 0, 0, 0);
  if (single_iter) {
    const int i = begin + threadIdx.x;
    if (i < end) {
      cached_mine = kSum2 ? add_half8(x[i], x2[i]) : x[i];
      my_slot[i] = cached_mine;
    }
  } else {
    for (int i = begin + threadIdx.x; i < end; i += kThreads) {
      my_slot[i] = kSum2 ? add_half8(x[i], x2[i]) : x[i];
    }
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    store_flag_volatile(flag_ptr(flags1, parity, rank, blockIdx.x), seq);
    const unsigned* pf0 = flag_ptr(flags1, parity, (rank + 1) & 3, blockIdx.x);
    const unsigned* pf1 = flag_ptr(flags1, parity, (rank + 2) & 3, blockIdx.x);
    const unsigned* pf2 = flag_ptr(flags1, parity, (rank + 3) & 3, blockIdx.x);
    while (load_flag_volatile(pf0) != seq || load_flag_volatile(pf1) != seq ||
           load_flag_volatile(pf2) != seq) {
    }
  }
  __syncthreads();

  if (single_iter) {
    const int i = begin + threadIdx.x;
    if (i < end) {
      int4 r0 = (rank == 0) ? cached_mine : load_volatile(s0 + i);
      int4 r1 = (rank == 1) ? cached_mine : load_volatile(s1 + i);
      int4 r2 = (rank == 2) ? cached_mine : load_volatile(s2 + i);
      int4 r3 = (rank == 3) ? cached_mine : load_volatile(s3 + i);
      out[i] = add4_fp32_to_half8(r0, r1, r2, r3);
    }
  } else {
    for (int i = begin + threadIdx.x; i < end; i += kThreads) {
      int4 mine = kSum2 ? add_half8(x[i], x2[i]) : x[i];
      int4 r0 = (rank == 0) ? mine : load_volatile(s0 + i);
      int4 r1 = (rank == 1) ? mine : load_volatile(s1 + i);
      int4 r2 = (rank == 2) ? mine : load_volatile(s2 + i);
      int4 r3 = (rank == 3) ? mine : load_volatile(s3 + i);
      out[i] = add4_fp32_to_half8(r0, r1, r2, r3);
    }
  }
  advance_counters(counters, seq);
}

// ---------------- 4-rank 2-Phase Striped kernel (medium/large payloads) ----------------
template <bool kSum2>
__global__ void __launch_bounds__(kThreads)
    host_reduce_kernel_4_striped(const int4* __restrict__ x,
                                 const int4* __restrict__ x2,
                                 int4* __restrict__ out, int n8,
                                 unsigned* flags1, unsigned* flags2,
                                 int4* in_data, int4* out_data, int rank,
                                 int slot_int4, unsigned* counters) {
  __shared__ unsigned s_seq;
  if (threadIdx.x == 0) {
    s_seq = *reinterpret_cast<volatile unsigned*>(counters) + 1u;
  }
  __syncthreads();
  const unsigned seq = s_seq;
  const int parity = seq & 1u;

  const int4* s0 = in_data + static_cast<size_t>(parity * 4 + 0) * slot_int4;
  const int4* s1 = in_data + static_cast<size_t>(parity * 4 + 1) * slot_int4;
  const int4* s2 = in_data + static_cast<size_t>(parity * 4 + 2) * slot_int4;
  const int4* s3 = in_data + static_cast<size_t>(parity * 4 + 3) * slot_int4;
  int4* my_slot = in_data + static_cast<size_t>(parity * 4 + rank) * slot_int4;
  int4* red_slot = out_data + static_cast<size_t>(parity) * slot_int4;

  const int per_block = (n8 + gridDim.x - 1) / gridDim.x;
  const int begin = blockIdx.x * per_block;
  const int end = min(n8, begin + per_block);
  const int len = max(0, end - begin);
  const int sub = (len + 3) >> 2;

  // Phase 1: publish full block slice to host memory
  for (int i = begin + threadIdx.x; i < end; i += kThreads) {
    my_slot[i] = kSum2 ? add_half8(x[i], x2[i]) : x[i];
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    store_flag_volatile(flag_ptr(flags1, parity, rank, blockIdx.x), seq);
    const unsigned* pf0 = flag_ptr(flags1, parity, (rank + 1) & 3, blockIdx.x);
    const unsigned* pf1 = flag_ptr(flags1, parity, (rank + 2) & 3, blockIdx.x);
    const unsigned* pf2 = flag_ptr(flags1, parity, (rank + 3) & 3, blockIdx.x);
    while (load_flag_volatile(pf0) != seq || load_flag_volatile(pf1) != seq ||
           load_flag_volatile(pf2) != seq) {
    }
  }
  __syncthreads();

  // Phase 2: reduce THIS rank's 1/4 sub-slice and publish to shared red_slot
  const int my_beg = min(end, begin + rank * sub);
  const int my_end = min(end, my_beg + sub);
  for (int i = my_beg + threadIdx.x; i < my_end; i += kThreads) {
    int4 mine = kSum2 ? add_half8(x[i], x2[i]) : x[i];
    int4 r0 = (rank == 0) ? mine : load_volatile(s0 + i);
    int4 r1 = (rank == 1) ? mine : load_volatile(s1 + i);
    int4 r2 = (rank == 2) ? mine : load_volatile(s2 + i);
    int4 r3 = (rank == 3) ? mine : load_volatile(s3 + i);
    int4 sum = add4_fp32_to_half8(r0, r1, r2, r3);
    out[i] = sum;
    red_slot[i] = sum;
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    store_flag_volatile(flag_ptr(flags2, parity, rank, blockIdx.x), seq);
    const unsigned* pf0 = flag_ptr(flags2, parity, (rank + 1) & 3, blockIdx.x);
    const unsigned* pf1 = flag_ptr(flags2, parity, (rank + 2) & 3, blockIdx.x);
    const unsigned* pf2 = flag_ptr(flags2, parity, (rank + 3) & 3, blockIdx.x);
    while (load_flag_volatile(pf0) != seq || load_flag_volatile(pf1) != seq ||
           load_flag_volatile(pf2) != seq) {
    }
  }
  __syncthreads();

  // Phase 3: gather the 3 peers' reduced sub-slices from red_slot
#pragma unroll
  for (int step = 1; step < 4; ++step) {
    const int p = (rank + step) & 3;
    const int p_beg = min(end, begin + p * sub);
    const int p_end = min(end, p_beg + sub);
    for (int i = p_beg + threadIdx.x; i < p_end; i += kThreads) {
      out[i] = load_volatile(red_slot + i);
    }
  }
  advance_counters(counters, seq);
}

int64_t open_channel_n(const std::string& path, int64_t rank,
                       int64_t world_size, int64_t max_bytes,
                       int64_t striped_min_bytes) {
  TORCH_CHECK(world_size == 2 || world_size == 4,
              "host_reduce supports world_size 2 or 4, got ", world_size);
  TORCH_CHECK(rank >= 0 && rank < world_size, "host_reduce: invalid rank ",
              rank);
  TORCH_CHECK(max_bytes > 0 && max_bytes % 16 == 0 && max_bytes <= (1LL << 25),
              "host_reduce: invalid max_bytes ", max_bytes);

  auto ch = std::make_unique<Channel>();
  ch->rank = static_cast<int>(rank);
  ch->world_size = static_cast<int>(world_size);
  ch->slot_bytes = static_cast<size_t>(max_bytes);
  TORCH_CHECK(striped_min_bytes >= 0, "host_reduce: invalid stripe threshold");
  ch->striped_min_bytes = static_cast<size_t>(striped_min_bytes);
  const size_t data_slots = (world_size == 2) ? 4ull : 10ull;  // 2*(4 in + 1 out)
  const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  ch->map_bytes =
      (kFlagsBytes + data_slots * ch->slot_bytes + page - 1) / page * page;

  const int fd = open(path.c_str(), O_RDWR | O_CREAT, 0600);
  TORCH_CHECK(fd >= 0, "host_reduce: cannot open ", path, ": ",
              std::strerror(errno));
  const bool sized = ftruncate(fd, static_cast<off_t>(ch->map_bytes)) == 0;
  void* host = sized ? mmap(nullptr, ch->map_bytes, PROT_READ | PROT_WRITE,
                            MAP_SHARED, fd, 0)
                     : MAP_FAILED;
  const int error = errno;
  close(fd);
  TORCH_CHECK(sized, "host_reduce: ftruncate failed: ", std::strerror(error));
  TORCH_CHECK(host != MAP_FAILED,
              "host_reduce: mmap failed: ", std::strerror(error));
  ch->host = host;

  // First-touch own flags and slots on this worker's NUMA node before pinning.
  unsigned* flags1 = static_cast<unsigned*>(host);
  unsigned* flags2 = flags1 + kHalfFlagsUints;
  char* data_base = static_cast<char*>(host) + kFlagsBytes;
  for (int parity = 0; parity < 2; parity++) {
    std::memset(flag_ptr(flags1, parity, ch->rank, 0), 0,
                static_cast<size_t>(kMaxChunks) * kFlagStride * sizeof(unsigned));
    std::memset(flag_ptr(flags2, parity, ch->rank, 0), 0,
                static_cast<size_t>(kMaxChunks) * kFlagStride * sizeof(unsigned));
    std::memset(
        data_base + static_cast<size_t>(parity * ch->world_size + ch->rank) *
                        ch->slot_bytes,
        0, ch->slot_bytes);
    if (ch->world_size == 4 && ch->rank == 0) {
      std::memset(
          data_base + static_cast<size_t>(8 + parity) * ch->slot_bytes, 0,
          ch->slot_bytes);
    }
  }

  C10_CUDA_CHECK(cudaGetDevice(&ch->device));
  cudaError_t err =
      cudaHostRegister(host, ch->map_bytes, cudaHostRegisterMapped);
  if (err == cudaSuccess) err = cudaHostGetDevicePointer(&ch->dev, host, 0);
  if (err == cudaSuccess) err = cudaMalloc(&ch->counters, 2 * sizeof(unsigned));
  if (err == cudaSuccess) {
    err = cudaMemset(ch->counters, 0, 2 * sizeof(unsigned));
  }
  if (err != cudaSuccess) {
    if (ch->counters) cudaFree(ch->counters);
    if (ch->dev) cudaHostUnregister(host);
    munmap(host, ch->map_bytes);
    C10_CUDA_CHECK(err);
  }

  std::lock_guard<std::mutex> lock(channels_mutex);
  for (size_t i = 0; i < channels.size(); i++) {
    if (!channels[i]) {
      channels[i] = std::move(ch);
      return static_cast<int64_t>(i);
    }
  }
  channels.push_back(std::move(ch));
  return static_cast<int64_t>(channels.size() - 1);
}

#ifndef VLLM_HOST_REDUCE_SHIM_ONLY
int64_t open_channel(const std::string& path, int64_t rank, int64_t max_bytes) {
  return open_channel_n(path, rank, 2, max_bytes, 0);
}
#endif

void close_channel(int64_t handle) {
  std::unique_ptr<Channel> ch;
  {
    std::lock_guard<std::mutex> lock(channels_mutex);
    TORCH_CHECK(handle >= 0 && handle < static_cast<int64_t>(channels.size()) &&
                    channels[handle],
                "host_reduce: unknown handle ", handle);
    ch = std::move(channels[handle]);
  }
  const c10::cuda::CUDAGuard guard(ch->device);
  cudaDeviceSynchronize();
  cudaFree(ch->counters);
  cudaHostUnregister(ch->host);
  munmap(ch->host, ch->map_bytes);
}

template <bool kSum2>
void launch_host_reduce(torch::Tensor output, torch::Tensor input,
                        const torch::Tensor* input_b, int64_t handle) {
  Channel& ch = channel(handle);
  TORCH_CHECK(input.is_cuda() && input.is_contiguous() &&
                  input.scalar_type() == at::kHalf,
              "host_reduce: input must be contiguous CUDA float16");
  TORCH_CHECK(output.is_cuda() && output.is_contiguous() &&
                  output.sizes() == input.sizes() &&
                  output.scalar_type() == at::kHalf &&
                  output.device() == input.device(),
              "host_reduce: output must match input");
  if constexpr (kSum2) {
    TORCH_CHECK(input_b != nullptr && input_b->is_cuda() &&
                    input_b->is_contiguous() &&
                    input_b->sizes() == input.sizes() &&
                    input_b->scalar_type() == at::kHalf &&
                    input_b->device() == input.device(),
                "host_reduce_sum2: input_b must match input");
  }
  const int64_t bytes = input.numel() * 2;
  TORCH_CHECK(bytes > 0 && bytes % 16 == 0 &&
                  bytes <= static_cast<int64_t>(ch.slot_bytes),
              "host_reduce: payload of ", bytes, " bytes outside the channel");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(input.data_ptr()) & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(output.data_ptr()) & 15) == 0,
              "host_reduce: 16-byte alignment required");
  if constexpr (kSum2) {
    TORCH_CHECK((reinterpret_cast<uintptr_t>(input_b->data_ptr()) & 15) == 0,
                "host_reduce_sum2: 16-byte alignment required");
  }

  const c10::cuda::CUDAGuard guard(input.device());
  const int n8 = static_cast<int>(bytes / 16);
  unsigned* flags1 = static_cast<unsigned*>(ch.dev);
  unsigned* flags2 = flags1 + kHalfFlagsUints;
  int4* in_data =
      reinterpret_cast<int4*>(static_cast<char*>(ch.dev) + kFlagsBytes);
  const int slot_int4 = static_cast<int>(ch.slot_bytes / 16);
  const int4* x_ptr = reinterpret_cast<const int4*>(input.data_ptr());
  const int4* x2_ptr =
      kSum2 ? reinterpret_cast<const int4*>(input_b->data_ptr()) : nullptr;
  int4* out_ptr = reinterpret_cast<int4*>(output.data_ptr());
  auto stream = at::cuda::getCurrentCUDAStream();

  if (ch.world_size == 2) {
    const int blocks =
        std::max(1, std::min(kMaxBlocks2, (n8 + kThreads - 1) / kThreads));
    host_reduce_kernel_2<kSum2><<<blocks, kThreads, 0, stream>>>(
        x_ptr, x2_ptr, out_ptr, n8, flags1, in_data, ch.rank, slot_int4,
        ch.counters);
  } else {
    const bool use_striped = static_cast<size_t>(bytes) >= ch.striped_min_bytes;
    if (!use_striped) {
      const int blocks =
          std::max(1, std::min(kMaxBlocks4, (n8 + kThreads - 1) / kThreads));
      host_reduce_kernel_4_direct<kSum2><<<blocks, kThreads, 0, stream>>>(
          x_ptr, x2_ptr, out_ptr, n8, flags1, in_data, ch.rank, slot_int4,
          ch.counters);
    } else {
      const int blocks = std::max(
          1, std::min(kMaxBlocks4, (n8 + (kThreads * 4) - 1) / (kThreads * 4)));
      int4* out_data = in_data + static_cast<size_t>(8) * slot_int4;
      host_reduce_kernel_4_striped<kSum2><<<blocks, kThreads, 0, stream>>>(
          x_ptr, x2_ptr, out_ptr, n8, flags1, flags2, in_data, out_data,
          ch.rank, slot_int4, ch.counters);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void host_reduce_out(torch::Tensor output, torch::Tensor input,
                     int64_t handle) {
  launch_host_reduce<false>(output, input, nullptr, handle);
}

void host_reduce_sum2_out(torch::Tensor output, torch::Tensor input_a,
                          torch::Tensor input_b, int64_t handle) {
  launch_host_reduce<true>(output, input_a, &input_b, handle);
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(_C, m) {
#ifndef VLLM_HOST_REDUCE_SHIM_ONLY
  m.def("host_reduce_open(str path, int rank, int max_bytes) -> int",
        &open_channel);
  m.def("host_reduce_close(int handle) -> ()", &close_channel);
  m.def(
      "host_reduce_out(Tensor(a!) output, Tensor input, int handle) -> "
      "()");
#endif
  m.def(
      "host_reduce4_open(str path, int rank, int world_size, int max_bytes, int striped_min_bytes=98304) "
      "-> int",
      &open_channel_n);
  m.def("host_reduce4_close(int handle) -> ()", &close_channel);
  m.def(
      "host_reduce4_out(Tensor(a!) output, Tensor input, int handle) -> "
      "()");
  m.def(
      "host_reduce4_sum2_out(Tensor(a!) output, Tensor input_a, Tensor input_b, "
      "int handle) -> ()");
}
TORCH_LIBRARY_IMPL(_C, CUDA, m) {
#ifndef VLLM_HOST_REDUCE_SHIM_ONLY
  m.impl("host_reduce_out", &host_reduce_out);
#endif
  m.impl("host_reduce4_out", &host_reduce_out);
  m.impl("host_reduce4_sum2_out", &host_reduce_sum2_out);
}
