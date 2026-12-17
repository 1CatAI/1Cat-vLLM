// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L1 Full-Mesh NVLink P2P Group Init, Barrier, Broadcast & Send/Recv.
// SILICON HYGIENE: Zero local-memory spill (lmem == 0), <= 64 regs, 100% AOT sm_70.
#include "comm/nvlink_comm_common.cuh"

#include <cstdio>

namespace onecat::comm {

namespace {

__global__ void p2p_silicon_probe_write_kernel(uint4* dst, uint4 val) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    st_volatile_v4_u32(dst, val);
    __threadfence_system();
  }
}

bool verify_full_mesh_p2p_silicon(const int32_t* dev_ids, int32_t world_size) {
  uint4* probe_bufs[kMaxP2PRanks] = {};
  const size_t nbytes = static_cast<size_t>(world_size) * sizeof(uint4);
  auto cleanup = [&]() {
    for (int32_t r = 0; r < world_size; ++r) {
      if (probe_bufs[r]) {
        detail::ScopedDevice sd(dev_ids[r]);
        (void)cudaFree(probe_bufs[r]);
        probe_bufs[r] = nullptr;
      }
    }
  };
  for (int32_t r = 0; r < world_size; ++r) {
    detail::ScopedDevice sd(dev_ids[r]);
    if (sd.err != cudaSuccess || cudaMalloc(&probe_bufs[r], nbytes) != cudaSuccess ||
        cudaMemset(probe_bufs[r], 0, nbytes) != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess) {
      (void)cudaGetLastError();
      cleanup();
      return false;
    }
  }
  for (int32_t i = 0; i < world_size; ++i) {
    detail::ScopedDevice sd(dev_ids[i]);
    if (sd.err != cudaSuccess) {
      (void)cudaGetLastError();
      cleanup();
      return false;
    }
    for (int32_t j = 0; j < world_size; ++j) {
      if (i == j) continue;
      const uint4 magic = make_uint4(
          0x1CA70000u | (static_cast<uint32_t>(i) << 8) |
              static_cast<uint32_t>(j),
          0xA5A55A5Au, ~static_cast<uint32_t>(i), ~static_cast<uint32_t>(j));
      p2p_silicon_probe_write_kernel<<<1, 1>>>(probe_bufs[j] + i, magic);
      if (cudaGetLastError() != cudaSuccess) {
        (void)cudaGetLastError();
        cleanup();
        return false;
      }
    }
  }
  for (int32_t r = 0; r < world_size; ++r) {
    detail::ScopedDevice sd(dev_ids[r]);
    if (sd.err != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
      (void)cudaGetLastError();
      cleanup();
      return false;
    }
  }
  bool ok = true;
  uint4 host_slots[kMaxP2PRanks] = {};
  for (int32_t j = 0; j < world_size && ok; ++j) {
    detail::ScopedDevice sd(dev_ids[j]);
    if (sd.err != cudaSuccess ||
        cudaMemcpy(host_slots, probe_bufs[j], nbytes,
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
      (void)cudaGetLastError();
      ok = false;
      break;
    }
    for (int32_t i = 0; i < world_size; ++i) {
      if (i == j) continue;
      const uint32_t exp_x = 0x1CA70000u | (static_cast<uint32_t>(i) << 8) |
                             static_cast<uint32_t>(j);
      if (host_slots[i].x != exp_x || host_slots[i].y != 0xA5A55A5Au ||
          host_slots[i].z != ~static_cast<uint32_t>(i) ||
          host_slots[i].w != ~static_cast<uint32_t>(j)) {
        std::fprintf(
            stderr,
            "[1cat-comm] NVLink P2P silicon probe failed on GPU%d->GPU%d; "
            "falling back to host-mapped zero-copy PCIe LL comm\n",
            dev_ids[i], dev_ids[j]);
        ok = false;
        break;
      }
    }
  }
  cleanup();
  return ok;
}

// ---- Kernel 1: Host-Free On-Device NVLink P2P Barrier ----

template <int WORLD_SIZE>
__global__ void p2p_device_barrier_kernel(const P2PDevTable* __restrict__ tbl,
                                          int self, int world_size) {
  const uint32_t gen = ld_global_cv_u32(tbl->local_gen) + 1u;
  const uint32_t slot = gen & 1u;
  p2p_block_barrier<WORLD_SIZE>(tbl->ready_flags[slot], self, world_size, gen);
  if (threadIdx.x == 0) {
    *tbl->local_gen = gen;
    __threadfence();
  }
}

// ---- Kernel 2: Host-Free On-Device NVLink P2P Push-Write Broadcast ----
// Replaces 3 CPU barriers + remote-read cudaMemcpyPeerAsync with 16 MiB chunked
// push-writes (`st_cg_v4_u32`) + local reads (`ld_global_cv_v4_u32`).
template <int WORLD_SIZE>
__global__ __launch_bounds__(256, 4) void p2p_broadcast_push_kernel(const P2PDevTable* __restrict__ tbl,
                                          uint8_t* __restrict__ buf,
                                          size_t nbytes, int self,
                                          int root_rank, int world_size) {
  uint32_t cur_gen = ld_global_cv_u32(tbl->local_gen) + 1u;
  const int W = (WORLD_SIZE > 0) ? WORLD_SIZE : world_size;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

  const bool a16 = (nbytes >= 16u) && ((nbytes & 15u) == 0u) &&
                   ((reinterpret_cast<uintptr_t>(buf) & 15u) == 0u);

  for (size_t off = 0; off < nbytes; off += kStageSlotBytes) {
    const size_t chunk = (nbytes - off > kStageSlotBytes) ? kStageSlotBytes
                                                          : (nbytes - off);
    const uint32_t slot = cur_gen & 1u;
    if (a16) {
      const size_t n16 = chunk >> 4;
      if (self == root_rank) {
        const uint4* src_v = reinterpret_cast<const uint4*>(buf + off);
        for (size_t i = tid; i < n16; i += stride) {
          const uint4 v = src_v[i];
          for (int step = 1; step < W; ++step) {
            const int p = (self + step < W) ? (self + step) : (self + step - W);
            st_cg_v4_u32(reinterpret_cast<uint4*>(tbl->stage_in[slot][p]) + i, v);
          }
        }
      }
      p2p_block_barrier<WORLD_SIZE>(tbl->ready_flags[slot], self, world_size,
                                    cur_gen);
      if (self != root_rank) {
        const uint4* my_box =
            reinterpret_cast<const uint4*>(tbl->stage_in[slot][self]);
        uint4* dst_v = reinterpret_cast<uint4*>(buf + off);
        for (size_t i = tid; i < n16; i += stride) {
          dst_v[i] = ld_global_cv_v4_u32(&my_box[i]);
        }
      }
    } else {
      if (self == root_rank) {
        const uint8_t* src_b = buf + off;
        for (size_t i = tid; i < chunk; i += stride) {
          const uint8_t v = src_b[i];
          for (int step = 1; step < W; ++step) {
            const int p = (self + step < W) ? (self + step) : (self + step - W);
            static_cast<uint8_t*>(tbl->stage_in[slot][p])[i] = v;
          }
        }
      }
      p2p_block_barrier<WORLD_SIZE>(tbl->ready_flags[slot], self, world_size,
                                    cur_gen);
      if (self != root_rank) {
        const uint8_t* my_box =
            static_cast<const uint8_t*>(tbl->stage_in[slot][self]);
        uint8_t* dst_b = buf + off;
        for (size_t i = tid; i < chunk; i += stride) {
          dst_b[i] = ld_global_cv_u8(&my_box[i]);
        }
      }
    }
    ++cur_gen;
  }
  p2p_commit_generation(tbl, cur_gen - 1u);
}

// ---- Kernel 3: 1-RTT Zero-Barrier NVLink P2P LL All-to-All (<= 256 KiB/peer) ----
// Shares monotonic `pair_flags[1][self][64 + blockIdx.x]` and double-buffered
// `pair_buf[0/1] + kAgLlOff` with `p2p_allgather_ll_kernel`.
template <int W>
__global__ __launch_bounds__(kAgLlThreads, 4) void p2p_alltoall_ll_kernel(
    const P2PDevTable* __restrict__ tbl, const uint8_t* __restrict__ send_buf,
    uint8_t* __restrict__ recv_buf, size_t slice_bytes, int self) {
  static_assert(W == 2 || W == 4);
  uint32_t* ag_ptr = &tbl->pair_flags[1][self][64 + blockIdx.x];
  uint32_t gen = ld_global_cv_u32(ag_ptr);
  gen = (gen == 0xFFFFFFFFu) ? 1u : (gen + 1u);
  const size_t tid =
      static_cast<size_t>(blockIdx.x) * kAgLlThreads + threadIdx.x;
  constexpr size_t stride = static_cast<size_t>(kAgLlBlocks) * kAgLlThreads;
  const size_t n8 = slice_bytes >> 3;
  const bool src_a8 = ((reinterpret_cast<uintptr_t>(send_buf) & 7u) == 0u);
  const bool recv_a8 = ((reinterpret_cast<uintptr_t>(recv_buf) & 7u) == 0u);
  const uint32_t slot = gen & 1u;
  const uint4* my_ag = reinterpret_cast<const uint4*>(
      static_cast<const uint8_t*>(tbl->pair_buf[slot][self]) + kAgLlOff);
  const uint8_t* self_src = send_buf + static_cast<size_t>(self) * slice_bytes;
  uint8_t* self_dst = recv_buf + static_cast<size_t>(self) * slice_bytes;

  for (size_t i = tid; i < n8; i += stride) {
    if (self_dst != self_src) {
      p2p_st_u2(self_dst, i, p2p_ld_u2(self_src, i, src_a8), recv_a8);
    }
#pragma unroll
    for (int step = 1; step < W; ++step) {
      const int p = (self + step < W) ? (self + step) : (self + step - W);
      const uint2 d = p2p_ld_u2(
          send_buf + static_cast<size_t>(p) * slice_bytes, i, src_a8);
      const uint4 pkt = make_uint4(d.x, gen, d.y, gen);
      uint4* pb = reinterpret_cast<uint4*>(
          static_cast<uint8_t*>(tbl->pair_buf[slot][p]) + kAgLlOff);
      st_volatile_v4_u32(pb + static_cast<size_t>(self) * kAgLlChanU4 + i, pkt);
    }
  }
  if (static_cast<size_t>(blockIdx.x) * kAgLlThreads >= n8 &&
      threadIdx.x == 0) {
    const uint4 spkt = make_uint4(0u, gen, 0u, gen);
    const size_t sb =
        4u * kAgLlChanU4 + static_cast<size_t>(blockIdx.x) * kAgLlThreads;
#pragma unroll
    for (int step = 1; step < W; ++step) {
      const int p = (self + step < W) ? (self + step) : (self + step - W);
      uint4* pa = reinterpret_cast<uint4*>(
          static_cast<uint8_t*>(tbl->pair_buf[slot][p]) + kAgLlOff);
      st_volatile_v4_u32(pa + sb + static_cast<size_t>(self) * stride, spkt);
    }
#pragma unroll
    for (int step = 1; step < W; ++step) {
      const int p = (self + step < W) ? (self + step) : (self + step - W);
      (void)p2p_ll_poll(my_ag + sb + static_cast<size_t>(p) * stride, gen);
    }
  }
  for (size_t i = tid; i < n8; i += stride) {
#pragma unroll
    for (int step = 1; step < W; ++step) {
      const int p = (self + step < W) ? (self + step) : (self + step - W);
      p2p_st_u2(
          recv_buf + static_cast<size_t>(p) * slice_bytes, i,
          p2p_ll_poll(my_ag + static_cast<size_t>(p) * kAgLlChanU4 + i, gen),
          recv_a8);
    }
  }
  if (threadIdx.x == 0) *ag_ptr = gen;
}

// ---- Kernel 4: Chunked Push-Write NVLink P2P All-to-All (arbitrary size) ----
template <int WORLD_SIZE>
__global__ __launch_bounds__(256, 4) void p2p_alltoall_chunked_kernel(
    const P2PDevTable* __restrict__ tbl, const uint8_t* __restrict__ send_buf,
    uint8_t* __restrict__ recv_buf, size_t slice_bytes, int self,
    int world_size) {
  uint32_t cur_gen = ld_global_cv_u32(tbl->local_gen) + 1u;
  const int W = (WORLD_SIZE > 0) ? WORLD_SIZE : world_size;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const size_t max_chunk =
      (kStageSlotBytes / static_cast<size_t>(W)) & ~size_t(15u);
  const bool a16 = ((slice_bytes & 15u) == 0u) &&
                   ((reinterpret_cast<uintptr_t>(send_buf) & 15u) == 0u) &&
                   ((reinterpret_cast<uintptr_t>(recv_buf) & 15u) == 0u);

  for (size_t off = 0; off < slice_bytes; off += max_chunk) {
    const size_t chunk = (slice_bytes - off > max_chunk) ? max_chunk
                                                         : (slice_bytes - off);
    const uint32_t slot = cur_gen & 1u;
    if (a16) {
      const size_t n16 = chunk >> 4;
      const uint4* self_src = reinterpret_cast<const uint4*>(
          send_buf + static_cast<size_t>(self) * slice_bytes + off);
      uint4* self_dst = reinterpret_cast<uint4*>(
          recv_buf + static_cast<size_t>(self) * slice_bytes + off);
      if constexpr (WORLD_SIZE == 4) {
        const int p1 = (self + 1) & 3, p2 = (self + 2) & 3, p3 = (self + 3) & 3;
        const uint4* s1 = reinterpret_cast<const uint4*>(
            send_buf + static_cast<size_t>(p1) * slice_bytes + off);
        const uint4* s2 = reinterpret_cast<const uint4*>(
            send_buf + static_cast<size_t>(p2) * slice_bytes + off);
        const uint4* s3 = reinterpret_cast<const uint4*>(
            send_buf + static_cast<size_t>(p3) * slice_bytes + off);
        uint4* b1 = reinterpret_cast<uint4*>(tbl->stage_in[slot][p1]) +
                    static_cast<size_t>(self) * n16;
        uint4* b2 = reinterpret_cast<uint4*>(tbl->stage_in[slot][p2]) +
                    static_cast<size_t>(self) * n16;
        uint4* b3 = reinterpret_cast<uint4*>(tbl->stage_in[slot][p3]) +
                    static_cast<size_t>(self) * n16;
        // Simultaneous 3-link NVLink 2.0 push (all 3 NV2 peers active at once!).
        for (size_t i = tid; i < n16; i += stride) {
          const uint4 v1 = s1[i], v2 = s2[i], v3 = s3[i];
          st_cg_v4_u32(b1 + i, v1);
          st_cg_v4_u32(b2 + i, v2);
          st_cg_v4_u32(b3 + i, v3);
          if (self_dst != self_src) self_dst[i] = self_src[i];
        }
        p2p_block_barrier<WORLD_SIZE>(tbl->ready_flags[slot], self, world_size,
                                      cur_gen);
        const uint4* my_box =
            reinterpret_cast<const uint4*>(tbl->stage_in[slot][self]);
        const uint4* r1 = my_box + static_cast<size_t>(p1) * n16;
        const uint4* r2 = my_box + static_cast<size_t>(p2) * n16;
        const uint4* r3 = my_box + static_cast<size_t>(p3) * n16;
        uint4* d1 = reinterpret_cast<uint4*>(
            recv_buf + static_cast<size_t>(p1) * slice_bytes + off);
        uint4* d2 = reinterpret_cast<uint4*>(
            recv_buf + static_cast<size_t>(p2) * slice_bytes + off);
        uint4* d3 = reinterpret_cast<uint4*>(
            recv_buf + static_cast<size_t>(p3) * slice_bytes + off);
        for (size_t i = tid; i < n16; i += stride) {
          d1[i] = ld_global_cv_v4_u32(r1 + i);
          d2[i] = ld_global_cv_v4_u32(r2 + i);
          d3[i] = ld_global_cv_v4_u32(r3 + i);
        }
      } else {
        if (self_dst != self_src) {
          for (size_t i = tid; i < n16; i += stride) self_dst[i] = self_src[i];
        }
        for (int step = 1; step < W; ++step) {
          const int p = (self + step < W) ? (self + step) : (self + step - W);
          const uint4* src_p = reinterpret_cast<const uint4*>(
              send_buf + static_cast<size_t>(p) * slice_bytes + off);
          uint4* peer_box = reinterpret_cast<uint4*>(tbl->stage_in[slot][p]) +
                            static_cast<size_t>(self) * n16;
          for (size_t i = tid; i < n16; i += stride) {
            st_cg_v4_u32(peer_box + i, src_p[i]);
          }
        }
        p2p_block_barrier<WORLD_SIZE>(tbl->ready_flags[slot], self, world_size,
                                      cur_gen);
        const uint4* my_box =
            reinterpret_cast<const uint4*>(tbl->stage_in[slot][self]);
        for (int step = 1; step < W; ++step) {
          const int p = (self + step < W) ? (self + step) : (self + step - W);
          const size_t base_v = static_cast<size_t>(p) * n16;
          uint4* dst_p = reinterpret_cast<uint4*>(
              recv_buf + static_cast<size_t>(p) * slice_bytes + off);
          for (size_t i = tid; i < n16; i += stride) {
            dst_p[i] = ld_global_cv_v4_u32(&my_box[base_v + i]);
          }
        }
      }
    } else {
      const uint8_t* self_src =
          send_buf + static_cast<size_t>(self) * slice_bytes + off;
      uint8_t* self_dst =
          recv_buf + static_cast<size_t>(self) * slice_bytes + off;
      if (self_dst != self_src) {
        for (size_t i = tid; i < chunk; i += stride) self_dst[i] = self_src[i];
      }
      for (int step = 1; step < W; ++step) {
        const int p = (self + step < W) ? (self + step) : (self + step - W);
        const uint8_t* src_p =
            send_buf + static_cast<size_t>(p) * slice_bytes + off;
        uint8_t* peer_box = static_cast<uint8_t*>(tbl->stage_in[slot][p]) +
                            static_cast<size_t>(self) * max_chunk;
        for (size_t i = tid; i < chunk; i += stride) peer_box[i] = src_p[i];
      }
      p2p_block_barrier<WORLD_SIZE>(tbl->ready_flags[slot], self, world_size,
                                    cur_gen);
      const uint8_t* my_box =
          static_cast<const uint8_t*>(tbl->stage_in[slot][self]);
      for (int step = 1; step < W; ++step) {
        const int p = (self + step < W) ? (self + step) : (self + step - W);
        const uint8_t* peer_src = my_box + static_cast<size_t>(p) * max_chunk;
        uint8_t* dst_p =
            recv_buf + static_cast<size_t>(p) * slice_bytes + off;
        for (size_t i = tid; i < chunk; i += stride) {
          dst_p[i] = ld_global_cv_u8(&peer_src[i]);
        }
      }
    }
    ++cur_gen;
  }
  p2p_commit_generation(tbl, cur_gen - 1u);
}

void dispatch_broadcast_push(int world_size, int blocks, int threads,
                             cudaStream_t stream, const P2PDevTable* tbl,
                             uint8_t* buf, size_t nbytes, int self,
                             int root_rank) {
  switch (world_size) {
    case 2:
      p2p_broadcast_push_kernel<2>
          <<<blocks, threads, 0, stream>>>(tbl, buf, nbytes, self, root_rank, 2);
      break;
    case 4:
      p2p_broadcast_push_kernel<4>
          <<<blocks, threads, 0, stream>>>(tbl, buf, nbytes, self, root_rank, 4);
      break;
    case 8:
      p2p_broadcast_push_kernel<8>
          <<<blocks, threads, 0, stream>>>(tbl, buf, nbytes, self, root_rank, 8);
      break;
    default:
      p2p_broadcast_push_kernel<0><<<blocks, threads, 0, stream>>>(
          tbl, buf, nbytes, self, root_rank, world_size);
      break;
  }
}

void dispatch_alltoall_chunked(int world_size, int blocks, int threads,
                               cudaStream_t stream, const P2PDevTable* tbl,
                               const uint8_t* send_buf, uint8_t* recv_buf,
                               size_t slice_bytes, int self) {
  switch (world_size) {
    case 2:
      p2p_alltoall_chunked_kernel<2><<<blocks, threads, 0, stream>>>(
          tbl, send_buf, recv_buf, slice_bytes, self, 2);
      break;
    case 4:
      p2p_alltoall_chunked_kernel<4><<<blocks, threads, 0, stream>>>(
          tbl, send_buf, recv_buf, slice_bytes, self, 4);
      break;
    case 8:
      p2p_alltoall_chunked_kernel<8><<<blocks, threads, 0, stream>>>(
          tbl, send_buf, recv_buf, slice_bytes, self, 8);
      break;
    default:
      p2p_alltoall_chunked_kernel<0><<<blocks, threads, 0, stream>>>(
          tbl, send_buf, recv_buf, slice_bytes, self, world_size);
      break;
  }
}

// ---- Kernel 5c: 1-RTT Zero-Fence LL + 32-CTA Pipelined 1-Hop NVLink P2P Pair Exchange ----
__device__ __forceinline__ void p2p_pair_barrier(
    const P2PDevTable* __restrict__ tbl, uint32_t slot, int self, int peer, uint32_t gen) {
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    st_release_sys_u32(&tbl->pair_flags[slot][peer][blockIdx.x], gen);
    const uint32_t* my_flag = &tbl->pair_flags[slot][self][blockIdx.x];
    while (static_cast<int32_t>(ld_acquire_sys_u32(my_flag) - gen) < 0) {}
  }
  __syncthreads();
}
__device__ __forceinline__ void p2p_pair_push(
    uint8_t* peer_box, const uint8_t* src, uint8_t* dst_s, bool copy_self,
    size_t chunk, size_t tid, size_t stride) {
  const size_t n16 = chunk >> 4, tail_base = n16 << 4;
  if (n16 > 0 && ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u)) {
    uint4* pv = reinterpret_cast<uint4*>(peer_box);
    const uint4* sv = reinterpret_cast<const uint4*>(src);
    uint4* dv = (copy_self && ((reinterpret_cast<uintptr_t>(dst_s) & 15u) == 0u)) ? reinterpret_cast<uint4*>(dst_s) : nullptr;
    const size_t s2 = stride * 2u, s3 = stride * 3u, s4 = stride * 4u;
    size_t i = tid;
    for (; i + s3 < n16; i += s4) {
      const uint4 v0 = sv[i], v1 = sv[i + stride], v2 = sv[i + s2], v3 = sv[i + s3];
      st_cg_v4_u32(&pv[i], v0); st_cg_v4_u32(&pv[i + stride], v1); st_cg_v4_u32(&pv[i + s2], v2); st_cg_v4_u32(&pv[i + s3], v3);
      if (dv) { dv[i] = v0; dv[i + stride] = v1; dv[i + s2] = v2; dv[i + s3] = v3; }
    }
    for (; i < n16; i += stride) { const uint4 v = sv[i]; st_cg_v4_u32(&pv[i], v); if (dv) dv[i] = v; }
    if (copy_self && !dv) for (size_t k = tid; k < tail_base; k += stride) dst_s[k] = src[k];
    if (blockIdx.x == 0) for (size_t k = tail_base + threadIdx.x; k < chunk; k += blockDim.x) { const uint8_t v = src[k]; peer_box[k] = v; if (copy_self) dst_s[k] = v; }
  } else {
    for (size_t i = tid; i < chunk; i += stride) { const uint8_t v = src[i]; peer_box[i] = v; if (copy_self) dst_s[i] = v; }
  }
}
__device__ __forceinline__ void p2p_pair_drain(
    uint8_t* dst_r, const uint8_t* my_box, size_t chunk, size_t tid, size_t stride) {
  const size_t n16 = chunk >> 4, tail_base = n16 << 4;
  if (n16 > 0 && ((reinterpret_cast<uintptr_t>(dst_r) & 15u) == 0u)) {
    const uint4* mv = reinterpret_cast<const uint4*>(my_box);
    uint4* rv = reinterpret_cast<uint4*>(dst_r);
    const size_t s2 = stride * 2u, s3 = stride * 3u, s4 = stride * 4u;
    size_t i = tid;
    for (; i + s3 < n16; i += s4) {
      const uint4 v0 = ld_global_cv_v4_u32(&mv[i]), v1 = ld_global_cv_v4_u32(&mv[i + stride]);
      const uint4 v2 = ld_global_cv_v4_u32(&mv[i + s2]), v3 = ld_global_cv_v4_u32(&mv[i + s3]);
      rv[i] = v0; rv[i + stride] = v1; rv[i + s2] = v2; rv[i + s3] = v3;
    }
    for (; i < n16; i += stride) rv[i] = ld_global_cv_v4_u32(&mv[i]);
    if (blockIdx.x == 0) for (size_t k = tail_base + threadIdx.x; k < chunk; k += blockDim.x) dst_r[k] = ld_global_cv_u8(&my_box[k]);
  } else {
    for (size_t i = tid; i < chunk; i += stride) dst_r[i] = ld_global_cv_u8(&my_box[i]);
  }
}
__device__ __forceinline__ void p2p_pair_push_drain(
    uint8_t* peer_box, const uint8_t* src, uint8_t* dst_s, bool copy_self, size_t chunk,
    uint8_t* prev_dst_r, const uint8_t* prev_my_box, size_t prev_chunk, size_t tid, size_t stride) {
  const size_t n16 = chunk >> 4, tail_base = n16 << 4, prev_n16 = prev_chunk >> 4;
  const bool fast = ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(prev_dst_r) & 15u) == 0u) &&
                    (!copy_self || ((reinterpret_cast<uintptr_t>(dst_s) & 15u) == 0u));
  if (fast) {
    uint4* pv = reinterpret_cast<uint4*>(peer_box);
    const uint4* sv = reinterpret_cast<const uint4*>(src);
    uint4* dv = copy_self ? reinterpret_cast<uint4*>(dst_s) : nullptr;
    const uint4* mv = reinterpret_cast<const uint4*>(prev_my_box);
    uint4* rv = reinterpret_cast<uint4*>(prev_dst_r);
    const size_t s2 = stride * 2u, s3 = stride * 3u, s4 = stride * 4u;
    size_t i = tid;
    for (; i + stride < n16; i += s2) {
      const uint4 a0 = sv[i], a1 = sv[i + stride], m0 = ld_global_cv_v4_u32(&mv[i]), m1 = ld_global_cv_v4_u32(&mv[i + stride]);
      st_cg_v4_u32(&pv[i], a0); st_cg_v4_u32(&pv[i + stride], a1); rv[i] = m0; rv[i + stride] = m1;
      if (dv) { dv[i] = a0; dv[i + stride] = a1; }
    }
    for (; i < n16; i += stride) { const uint4 a0 = sv[i], m0 = ld_global_cv_v4_u32(&mv[i]); st_cg_v4_u32(&pv[i], a0); rv[i] = m0; if (dv) dv[i] = a0; }
    for (; i + s3 < prev_n16; i += s4) {
      const uint4 m0 = ld_global_cv_v4_u32(&mv[i]), m1 = ld_global_cv_v4_u32(&mv[i + stride]), m2 = ld_global_cv_v4_u32(&mv[i + s2]), m3 = ld_global_cv_v4_u32(&mv[i + s3]);
      rv[i] = m0; rv[i + stride] = m1; rv[i + s2] = m2; rv[i + s3] = m3;
    }
    for (; i < prev_n16; i += stride) rv[i] = ld_global_cv_v4_u32(&mv[i]);
    if (blockIdx.x == 0) for (size_t k = tail_base + threadIdx.x; k < chunk; k += blockDim.x) { const uint8_t v = src[k]; peer_box[k] = v; if (copy_self) dst_s[k] = v; }
  } else {
    p2p_pair_push(peer_box, src, dst_s, copy_self, chunk, tid, stride);
    p2p_pair_drain(prev_dst_r, prev_my_box, prev_chunk, tid, stride);
  }
}

__global__ __launch_bounds__(256, 2) void p2p_pair_exchange_kernel(
    const P2PDevTable* __restrict__ tbl, const uint8_t* __restrict__ send_buf,
    uint8_t* __restrict__ recv_buf, uint8_t* __restrict__ self_dst,
    size_t nbytes, int self, int peer) {
  uint32_t* gen_ptr = &tbl->pair_flags[0][self][64 + blockIdx.x];
  uint32_t cur_gen = ld_global_cv_u32(gen_ptr);
  cur_gen = (cur_gen == 0xFFFFFFFFu) ? 2u : (cur_gen + 1u);
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const bool copy_self = (self_dst != nullptr && self_dst != send_buf);
  const bool src_a8 = ((reinterpret_cast<uintptr_t>(send_buf) & 7u) == 0u);
  const bool recv_a8 = ((reinterpret_cast<uintptr_t>(recv_buf) & 7u) == 0u);
  const bool self_a8 = copy_self && ((reinterpret_cast<uintptr_t>(self_dst) & 7u) == 0u);
  if (cur_gen > 1u) {
    const uint32_t slot = cur_gen & 1u;
    const size_t n8 = nbytes >> 3;
    uint4* peer_ll = reinterpret_cast<uint4*>(static_cast<uint8_t*>(tbl->pair_buf[slot][peer]) + kPairLlOff);
    const uint4* my_ll = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(tbl->pair_buf[slot][self]) + kPairLlOff);
    if (n8 <= stride) {
      if (tid < n8) {
        const uint2 d = p2p_ld_u2(send_buf, tid, src_a8);
        st_volatile_v4_u32(peer_ll + tid, make_uint4(d.x, cur_gen, d.y, cur_gen));
        if (copy_self) p2p_st_u2(self_dst, tid, d, self_a8);
        p2p_st_u2(recv_buf, tid, p2p_ll_poll(my_ll + tid, cur_gen), recv_a8);
      } else if (static_cast<size_t>(blockIdx.x) * blockDim.x >= n8 && threadIdx.x == 0) {
        const size_t sidx = 13u * 2304u + static_cast<size_t>(blockIdx.x) * 256u;
        st_volatile_v4_u32(peer_ll + sidx, make_uint4(0u, cur_gen, 0u, cur_gen));
        (void)p2p_ll_poll(my_ll + sidx, cur_gen);
      }
    } else {
      for (size_t i = tid; i < n8; i += stride) {
        const uint2 d = p2p_ld_u2(send_buf, i, src_a8);
        st_volatile_v4_u32(peer_ll + i, make_uint4(d.x, cur_gen, d.y, cur_gen));
        if (copy_self) p2p_st_u2(self_dst, i, d, self_a8);
      }
      for (size_t i = tid; i < n8; i += stride)
        p2p_st_u2(recv_buf, i, p2p_ll_poll(my_ll + i, cur_gen), recv_a8);
    }
    if (threadIdx.x == 0) *gen_ptr = cur_gen;
    return;
  }
  p2p_zero_ll(tbl->pair_buf[0][self], tbl->pair_buf[1][self], kPairLlOff, kPairLlBytes, tid, stride);
  const uint32_t bgen = ld_global_cv_u32(tbl->pair_gen) + 1u, bslot = bgen & 1u;
  p2p_pair_push(static_cast<uint8_t*>(tbl->pair_buf[bslot][peer]), send_buf, copy_self ? self_dst : nullptr, copy_self, nbytes, tid, stride);
  p2p_pair_barrier(tbl, bslot, self, peer, bgen);
  p2p_pair_drain(recv_buf, static_cast<const uint8_t*>(tbl->pair_buf[bslot][self]), nbytes, tid, stride);
  p2p_commit_counter(tbl->pair_gen, tbl->pair_done_counter, bgen);
  if (threadIdx.x == 0) *gen_ptr = 1u;
}

__global__ __launch_bounds__(256, 2) void p2p_pair_exchange_bulk_kernel(
    const P2PDevTable* __restrict__ tbl, const uint8_t* __restrict__ send_buf,
    uint8_t* __restrict__ recv_buf, uint8_t* __restrict__ self_dst,
    size_t nbytes, int self, int peer) {
  uint32_t cur_gen = ld_global_cv_u32(tbl->pair_gen) + 1u;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const bool copy_self = (self_dst != nullptr && self_dst != send_buf);
  size_t prev_off = 0, prev_chunk = (nbytes > kPairChunkBytes) ? kPairChunkBytes : nbytes;
  uint32_t prev_slot = cur_gen & 1u;
  p2p_pair_push(static_cast<uint8_t*>(tbl->pair_buf[prev_slot][peer]), send_buf, copy_self ? self_dst : nullptr, copy_self, prev_chunk, tid, stride);
  p2p_pair_barrier(tbl, prev_slot, self, peer, cur_gen);
  for (size_t off = kPairChunkBytes; off < nbytes; off += kPairChunkBytes) {
    ++cur_gen;
    const uint32_t slot = cur_gen & 1u;
    const size_t chunk = (nbytes - off > kPairChunkBytes) ? kPairChunkBytes : (nbytes - off);
    p2p_pair_push_drain(static_cast<uint8_t*>(tbl->pair_buf[slot][peer]), send_buf + off, copy_self ? (self_dst + off) : nullptr, copy_self, chunk,
                        recv_buf + prev_off, static_cast<const uint8_t*>(tbl->pair_buf[prev_slot][self]), prev_chunk, tid, stride);
    p2p_pair_barrier(tbl, slot, self, peer, cur_gen);
    prev_off = off; prev_chunk = chunk; prev_slot = slot;
  }
  p2p_pair_drain(recv_buf + prev_off, static_cast<const uint8_t*>(tbl->pair_buf[prev_slot][self]), prev_chunk, tid, stride);
  p2p_commit_counter(tbl->pair_gen, tbl->pair_done_counter, cur_gen);
}

}  // namespace

static void preload_comm_init_module(int world_size) {
  cudaFuncAttributes attr{};
  (void)cudaFuncGetAttributes(&attr, p2p_pair_exchange_kernel);
  (void)cudaFuncGetAttributes(&attr, p2p_pair_exchange_bulk_kernel);
  auto touch = [&]<int W>() {
    (void)cudaFuncGetAttributes(&attr, p2p_device_barrier_kernel<W>);
    (void)cudaFuncGetAttributes(&attr, p2p_broadcast_push_kernel<W>);
    (void)cudaFuncGetAttributes(&attr, p2p_alltoall_chunked_kernel<W>);
  };
  if (world_size == 2) {
    touch.template operator()<2>();
    (void)cudaFuncGetAttributes(&attr, p2p_alltoall_ll_kernel<2>);
  } else if (world_size == 4) {
    touch.template operator()<4>();
    (void)cudaFuncGetAttributes(&attr, p2p_alltoall_ll_kernel<4>);
  } else if (world_size == 8) {
    touch.template operator()<8>();
  } else {
    touch.template operator()<0>();
  }
}

OnecatStatus p2p_pair_exchange(OnecatComm comm, const void* send_buf,
                               void* recv_buf, void* self_dst, size_t nbytes,
                               int32_t peer_rank, OnecatStream stream) {
  if (nbytes == 0) return ONECAT_OK;
  auto& g = *comm->p2p_group;
  const int32_t self = comm->rank;
  if (peer_rank < 0 || peer_rank >= g.world_size || peer_rank == self) {
    detail::set_last_error("onecat_comm_pair_exchange: invalid peer_rank %d", peer_rank);
    return ONECAT_ERR_INVALID_ARG;
  }
  detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu_stream = detail::unwrap_stream(stream);
  if (g.has_device_comm()) {
    const auto* sb = static_cast<const uint8_t*>(send_buf);
    auto* rb = static_cast<uint8_t*>(recv_buf), *sdst = static_cast<uint8_t*>(self_dst);
    if (nbytes <= kPairLlMaxPayload && (nbytes & 7u) == 0u) {
      p2p_pair_exchange_kernel<<<kPairLlBlocks, 256, 0, cu_stream>>>(g.dev_tables[self], sb, rb, sdst, nbytes, self, peer_rank);
    } else {
      p2p_pair_exchange_bulk_kernel<<<kPairBulkBlocks, 256, 0, cu_stream>>>(g.dev_tables[self], sb, rb, sdst, nbytes, self, peer_rank);
    }
    ONECAT_CUDA_CHECK(cudaGetLastError());
    return ONECAT_OK;
  }
  if (self_dst != nullptr && self_dst != send_buf)
    ONECAT_CUDA_CHECK(cudaMemcpyAsync(self_dst, send_buf, nbytes, cudaMemcpyDeviceToDevice, cu_stream));
  if (self < peer_rank) {
    OnecatStatus st = p2p_send(comm, send_buf, nbytes, peer_rank, stream);
    return (st != ONECAT_OK) ? st : p2p_recv(comm, recv_buf, nbytes, peer_rank, stream);
  }
  OnecatStatus st = p2p_recv(comm, recv_buf, nbytes, peer_rank, stream);
  return (st != ONECAT_OK) ? st : p2p_send(comm, send_buf, nbytes, peer_rank, stream);
}

OnecatStatus p2p_broadcast(OnecatComm comm, void* buf, size_t nbytes,
                           int32_t root_rank, OnecatStream stream) {
  auto& g = *comm->p2p_group;
  const int32_t W = g.world_size;
  if (root_rank < 0 || root_rank >= W) {
    detail::set_last_error(
        "onecat_comm_broadcast: root_rank %d out of range [0, %d)", root_rank,
        W);
    return ONECAT_ERR_INVALID_ARG;
  }
  if (nbytes == 0) {
    return ONECAT_OK;
  }

  const int32_t self = comm->rank;
  cudaStream_t cu_stream = detail::unwrap_stream(stream);
  detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);

  // On-device push-write broadcast (NVLink P2P, PCIe Pairwise Binary-Tree, or
  // host-mapped zero-copy PCIe; zero CPU barriers, safe for CUDA Graphs).
  if (g.has_device_comm()) {
    if (g.pcie_p2p && W == 4 && nbytes > 262144u && (nbytes & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(buf) & 15u) == 0u) {
      return pcie_pairwise_broadcast(comm, buf, nbytes, root_rank, stream);
    }
    const int blocks = (nbytes <= 4096u) ? 1 : choose_ar_blocks(nbytes, 16);
    const int threads =
        (nbytes <= 128u) ? 32 : ((nbytes <= 4096u) ? 128 : kThreadsPerBlock);
    dispatch_broadcast_push(W, blocks, threads, cu_stream, g.dev_tables[self],
                            static_cast<uint8_t*>(buf), nbytes, self,
                            root_rank);
    ONECAT_CUDA_CHECK(cudaGetLastError());
    return ONECAT_OK;
  }

  // Barrier 0 ensures all previous round's shared root pointers are retired.
  const uint64_t gen0 = g.bcast_barrier.arrive_and_wait(W);
  const int ev_slot = static_cast<int>(gen0 & 1u);

  if (self == root_rank) {
    g.bcast_root_buf = buf;
    g.bcast_root_dev = comm->device_id;
    g.bcast_nbytes = nbytes;
    ONECAT_CUDA_CHECK(
        cudaEventRecord(g.bcast_ready_ev[ev_slot][root_rank], cu_stream));
  }

  // Barrier 1 makes root buffer pointer and root_ready_ev visible to all peers.
  (void)g.bcast_barrier.arrive_and_wait(W);

  if (self != root_rank) {
    ONECAT_CUDA_CHECK(cudaStreamWaitEvent(
        cu_stream, g.bcast_ready_ev[ev_slot][root_rank], 0));
    ONECAT_CUDA_CHECK(cudaMemcpyPeerAsync(buf, comm->device_id,
                                          g.bcast_root_buf, g.bcast_root_dev,
                                          nbytes, cu_stream));
    ONECAT_CUDA_CHECK(
        cudaEventRecord(g.bcast_done_ev[ev_slot][self], cu_stream));
  }

  // Barrier 2 ensures peer done events are recorded before root waits on them.
  (void)g.bcast_barrier.arrive_and_wait(W);

  if (self == root_rank) {
    for (int32_t p = 0; p < W; ++p) {
      if (p != root_rank) {
        ONECAT_CUDA_CHECK(
            cudaStreamWaitEvent(cu_stream, g.bcast_done_ev[ev_slot][p], 0));
      }
    }
  }
  return ONECAT_OK;
}

OnecatStatus p2p_send(OnecatComm comm, const void* buf, size_t nbytes,
                      int32_t peer_rank, OnecatStream stream) {
  auto& g = *comm->p2p_group;
  if (peer_rank < 0 || peer_rank >= g.world_size || peer_rank == comm->rank) {
    detail::set_last_error("onecat_comm_send: invalid peer_rank %d", peer_rank);
    return ONECAT_ERR_INVALID_ARG;
  }
  if (nbytes == 0) {
    return ONECAT_OK;
  }

  detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu_stream = detail::unwrap_stream(stream);

  PairMailbox& m = g.mailboxes[comm->rank][peer_rank];
  std::unique_lock<std::mutex> lk(m.mu);
  m.cv.wait(lk, [&]() { return !m.pending; });

  ONECAT_CUDA_CHECK(cudaEventRecord(m.ready_ev, cu_stream));
  m.src_buf = buf;
  m.nbytes = nbytes;
  m.done_recorded = false;
  m.size_mismatch = false;
  m.pending = true;
  m.cv.notify_all();

  m.cv.wait(lk, [&]() { return m.done_recorded; });
  const bool mismatch = m.size_mismatch;
  if (!mismatch) {
    ONECAT_CUDA_CHECK(cudaStreamWaitEvent(cu_stream, m.done_ev, 0));
  }
  m.pending = false;
  m.cv.notify_all();

  if (mismatch) {
    detail::set_last_error(
        "onecat_comm_send: byte size mismatch with peer_rank %d", peer_rank);
    return ONECAT_ERR_COMM;
  }
  return ONECAT_OK;
}

OnecatStatus p2p_recv(OnecatComm comm, void* buf, size_t nbytes,
                      int32_t peer_rank, OnecatStream stream) {
  auto& g = *comm->p2p_group;
  if (peer_rank < 0 || peer_rank >= g.world_size || peer_rank == comm->rank) {
    detail::set_last_error("onecat_comm_recv: invalid peer_rank %d", peer_rank);
    return ONECAT_ERR_INVALID_ARG;
  }
  if (nbytes == 0) {
    return ONECAT_OK;
  }

  detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu_stream = detail::unwrap_stream(stream);

  PairMailbox& m = g.mailboxes[peer_rank][comm->rank];
  std::unique_lock<std::mutex> lk(m.mu);
  m.cv.wait(lk, [&]() { return m.pending && !m.done_recorded; });

  if (m.nbytes != nbytes) {
    m.size_mismatch = true;
    m.done_recorded = true;
    m.cv.notify_all();
    detail::set_last_error(
        "onecat_comm_recv: size mismatch (expected %zu, sender sent %zu)",
        nbytes, m.nbytes);
    return ONECAT_ERR_COMM;
  }

  ONECAT_CUDA_CHECK(cudaStreamWaitEvent(cu_stream, m.ready_ev, 0));
  ONECAT_CUDA_CHECK(cudaMemcpyPeerAsync(buf, comm->device_id, m.src_buf,
                                        g.device_ids[peer_rank], nbytes,
                                        cu_stream));
  ONECAT_CUDA_CHECK(cudaEventRecord(m.done_ev, cu_stream));
  m.done_recorded = true;
  m.cv.notify_all();
  return ONECAT_OK;
}

OnecatStatus p2p_barrier(OnecatComm comm, OnecatStream stream) {
  auto& g = *comm->p2p_group;
  if (!g.has_device_comm()) {
    (void)g.fallback_barrier.arrive_and_wait(g.world_size);
    return ONECAT_OK;
  }

  detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu_stream = detail::unwrap_stream(stream);
  const P2PDevTable* tbl = g.dev_tables[comm->rank];
  const int self = comm->rank;
  const int W = g.world_size;

  // Parallel push-flag barrier requires blockDim.x >= world_size (1 warp = 32).
  switch (W) {
    case 2:
      p2p_device_barrier_kernel<2><<<1, 32, 0, cu_stream>>>(tbl, self, 2);
      break;
    case 4:
      p2p_device_barrier_kernel<4><<<1, 32, 0, cu_stream>>>(tbl, self, 4);
      break;
    case 8:
      p2p_device_barrier_kernel<8><<<1, 32, 0, cu_stream>>>(tbl, self, 8);
      break;
    default:
      p2p_device_barrier_kernel<0><<<1, 32, 0, cu_stream>>>(tbl, self, W);
      break;
  }
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

OnecatStatus p2p_all_to_all(OnecatComm comm, const void* send_buf,
                            void* recv_buf, size_t slice_count,
                            OnecatDtype dtype, OnecatStream stream) {
  if (slice_count == 0) {
    return ONECAT_OK;
  }
  const size_t elem_bytes = dtype_element_bytes(dtype);
  if (elem_bytes == 0) {
    detail::set_last_error("onecat_comm_all_to_all: unsupported dtype %d",
                           static_cast<int>(dtype));
    return ONECAT_ERR_UNSUPPORTED;
  }

  auto& g = *comm->p2p_group;
  const int32_t W = g.world_size;
  const int32_t self = comm->rank;
  const size_t slice_bytes = slice_count * elem_bytes;
  cudaStream_t cu_stream = detail::unwrap_stream(stream);

  detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);

  if (g.has_device_comm()) {
    const P2PDevTable* tbl = g.dev_tables[self];
    const auto* sb = static_cast<const uint8_t*>(send_buf);
    auto* rb = static_cast<uint8_t*>(recv_buf);
    if ((W == 2 || W == 4) && slice_bytes >= 8u && (slice_bytes & 7u) == 0u &&
        (slice_bytes >> 3) <= kAgLlChanU4) {
      if (W == 4) {
        p2p_alltoall_ll_kernel<4><<<kAgLlBlocks, kAgLlThreads, 0, cu_stream>>>(
            tbl, sb, rb, slice_bytes, self);
      } else {
        p2p_alltoall_ll_kernel<2><<<kAgLlBlocks, kAgLlThreads, 0, cu_stream>>>(
            tbl, sb, rb, slice_bytes, self);
      }
      ONECAT_CUDA_CHECK(cudaGetLastError());
      return ONECAT_OK;
    }
    const int blocks =
        (slice_bytes <= 4096u) ? 1 : choose_ar_blocks(slice_bytes, 16);
    const int threads = (slice_bytes <= 128u)
                            ? 32
                            : ((slice_bytes <= 4096u) ? 128 : kThreadsPerBlock);
    dispatch_alltoall_chunked(W, blocks, threads, cu_stream, tbl, sb, rb,
                              slice_bytes, self);
    ONECAT_CUDA_CHECK(cudaGetLastError());
    return ONECAT_OK;
  }

  // Non-P2P host-coordinated fallback.
  const int ev_slot = static_cast<int>(g.gather_barrier.arrive_and_wait(W) & 1u);
  g.gather_send_ptrs[self] = send_buf;
  ONECAT_CUDA_CHECK(
      cudaEventRecord(g.gather_ready_ev[ev_slot][self], cu_stream));
  (void)g.gather_barrier.arrive_and_wait(W);
  uint8_t* dst_base = static_cast<uint8_t*>(recv_buf);
  for (int32_t p = 0; p < W; ++p) {
    uint8_t* dst_slice = dst_base + static_cast<size_t>(p) * slice_bytes;
    if (p == self) {
      const uint8_t* src_slice =
          static_cast<const uint8_t*>(send_buf) +
          static_cast<size_t>(self) * slice_bytes;
      if (dst_slice != src_slice) {
        ONECAT_CUDA_CHECK(cudaMemcpyAsync(dst_slice, src_slice, slice_bytes,
                                          cudaMemcpyDeviceToDevice, cu_stream));
      }
    } else {
      const uint8_t* peer_src =
          static_cast<const uint8_t*>(g.gather_send_ptrs[p]) +
          static_cast<size_t>(self) * slice_bytes;
      ONECAT_CUDA_CHECK(
          cudaStreamWaitEvent(cu_stream, g.gather_ready_ev[ev_slot][p], 0));
      ONECAT_CUDA_CHECK(cudaMemcpyPeerAsync(dst_slice, comm->device_id,
                                            peer_src, g.device_ids[p],
                                            slice_bytes, cu_stream));
    }
  }
  ONECAT_CUDA_CHECK(
      cudaEventRecord(g.gather_done_ev[ev_slot][self], cu_stream));
  (void)g.gather_barrier.arrive_and_wait(W);
  for (int32_t p = 0; p < W; ++p) {
    if (p != self) {
      ONECAT_CUDA_CHECK(
          cudaStreamWaitEvent(cu_stream, g.gather_done_ev[ev_slot][p], 0));
    }
  }
  return ONECAT_OK;
}

bool p2p_exchange_3ptrs(OnecatComm comm, const void* p0, void* p1, void* p2,
                        const void* out_p0[kMaxP2PRanks],
                        void* out_p1[kMaxP2PRanks],
                        void* out_p2[kMaxP2PRanks]) {
  if (!comm || comm->backend != CommBackend::LOCAL_P2P || !comm->p2p_group) {
    return false;
  }
  auto& g = *comm->p2p_group;
  const int32_t W = g.world_size;
  if (!g.all_p2p || W <= 1 || W > kMaxP2PRanks || comm->rank < 0 ||
      comm->rank >= W) {
    return false;
  }
  g.xchg_p0[comm->rank] = p0;
  g.xchg_p1[comm->rank] = p1;
  g.xchg_p2[comm->rank] = p2;
  (void)g.gather_barrier.arrive_and_wait(W);
  for (int32_t r = 0; r < W; ++r) {
    out_p0[r] = g.xchg_p0[r];
    out_p1[r] = g.xchg_p1[r];
    out_p2[r] = g.xchg_p2[r];
  }
  (void)g.gather_barrier.arrive_and_wait(W);
  return true;
}

bool p2p_exchange_3ptrs_cached(OnecatComm comm, const void* p0, void* p1,
                               void* p2, bool allow_barrier,
                               const void* out_p0[kMaxP2PRanks],
                               void* out_p1[kMaxP2PRanks],
                               void* out_p2[kMaxP2PRanks]) {
  if (!comm || comm->backend != CommBackend::LOCAL_P2P || !comm->p2p_group) {
    return false;
  }
  auto& g = *comm->p2p_group;
  const int32_t W = g.world_size;
  const int32_t self = comm->rank;
  if (!g.all_p2p || W <= 1 || W > kMaxP2PRanks || self < 0 || self >= W) {
    return false;
  }
  const ptrdiff_t off2 =
      (p2 != nullptr && p1 != nullptr)
          ? (reinterpret_cast<const uint8_t*>(p2) -
             reinterpret_cast<const uint8_t*>(p1))
          : 0;
  {
    std::lock_guard<std::mutex> lk(g.ptr_cache_mu);
    for (int i = 0; i < P2PGroup::kMaxPtrPairCache; ++i) {
      const auto& e = g.ptr_cache[self][i];
      if (e.valid && e.self_p0 == p0 && e.self_p1 == p1) {
        for (int32_t r = 0; r < W; ++r) {
          out_p0[r] = e.p0[r];
          out_p1[r] = e.p1[r];
          out_p2[r] = (p2 != nullptr && e.p1[r] != nullptr)
                          ? (static_cast<uint8_t*>(e.p1[r]) + off2)
                          : nullptr;
        }
        return true;
      }
    }
  }
  if (!allow_barrier) {
    return false;
  }
  if (!p2p_exchange_3ptrs(comm, p0, p1, p2, out_p0, out_p1, out_p2)) {
    return false;
  }
  {
    std::lock_guard<std::mutex> lk(g.ptr_cache_mu);
    const bool pin_entry = (p2 == nullptr);
    int slot = -1;
    for (int i = 0; i < P2PGroup::kMaxPtrPairCache; ++i) {
      if (!g.ptr_cache[self][i].valid) {
        slot = i;
        break;
      }
    }
    if (slot < 0) {
      for (int tries = 0; tries < P2PGroup::kMaxPtrPairCache; ++tries) {
        const int cand =
            (g.ptr_cache_next[self] + tries) % P2PGroup::kMaxPtrPairCache;
        if (!g.ptr_cache[self][cand].pinned) {
          slot = cand;
          g.ptr_cache_next[self] = cand + 1;
          break;
        }
      }
    }
    if (slot >= 0) {
      auto& e = g.ptr_cache[self][slot];
      e.self_p0 = p0;
      e.self_p1 = p1;
      for (int32_t r = 0; r < W; ++r) {
        e.p0[r] = out_p0[r];
        e.p1[r] = out_p1[r];
      }
      e.valid = true;
      e.pinned = pin_entry;
    }
  }
  return true;
}

}  // namespace onecat::comm

extern "C" {

OnecatStatus onecat_comm_create_local_p2p(const OnecatSession* sessions,
                                          int32_t world_size,
                                          OnecatComm* out_comms) {
  return onecat_comm_create_local(sessions, world_size, ONECAT_COMM_MODE_AUTO,
                                  out_comms);
}

OnecatStatus onecat_comm_create_local(const OnecatSession* sessions,
                                      int32_t world_size,
                                      OnecatCommMode requested_mode,
                                      OnecatComm* out_comms) {
  if (!sessions || !out_comms || world_size <= 0 ||
      world_size > onecat::comm::kMaxP2PRanks) {
    onecat::detail::set_last_error(
        "onecat_comm_create_local: invalid arg (world_size=%d, max=%d)",
        world_size, onecat::comm::kMaxP2PRanks);
    return ONECAT_ERR_INVALID_ARG;
  }

  for (int32_t r = 0; r < world_size; ++r) {
    out_comms[r] = nullptr;
    if (!sessions[r]) {
      onecat::detail::set_last_error(
          "onecat_comm_create_local: sessions[%d] is NULL", r);
      return ONECAT_ERR_INVALID_ARG;
    }
  }

  if (world_size == 1) {
    std::unique_ptr<OnecatCommImpl> impl(new (std::nothrow) OnecatCommImpl());
    if (!impl) {
      onecat::detail::set_last_error("onecat_comm_create_local: host OOM");
      return ONECAT_ERR_OOM;
    }
    impl->backend = onecat::comm::CommBackend::SINGLE_GPU;
    impl->rank = 0;
    impl->world_size = 1;
    impl->device_id = onecat::detail::unwrap_device(sessions[0]);
    impl->has_nvlink_p2p = false;
    impl->interconnect_tier = ONECAT_INTERCONNECT_SINGLE_GPU;
    impl->active_mode = ONECAT_COMM_MODE_AUTO;
    impl->cap_flags = ONECAT_COMM_CAP_GRAPH_SAFE;
    out_comms[0] = impl.release();
    return ONECAT_OK;
  }

  // Validate distinct GPU IDs across all ranks.
  int32_t dev_ids[onecat::comm::kMaxP2PRanks] = {};
  for (int32_t r = 0; r < world_size; ++r) {
    dev_ids[r] = onecat::detail::unwrap_device(sessions[r]);
    if (dev_ids[r] < 0) {
      onecat::detail::set_last_error(
          "onecat_comm_create_local: invalid device_id on rank %d", r);
      return ONECAT_ERR_INVALID_ARG;
    }
    for (int32_t prev = 0; prev < r; ++prev) {
      if (dev_ids[prev] == dev_ids[r]) {
        onecat::detail::set_last_error(
            "onecat_comm_create_local: duplicate device_id %d for ranks %d and %d",
            dev_ids[r], prev, r);
        return ONECAT_ERR_INVALID_ARG;
      }
    }
  }

  // Unified L0/L1 interconnect probe: distinguish NVLink Full-Mesh, PCIe Switch
  // P2P (direct P2P without native peer atomics), Host-Mapped Zero-Copy PCIe,
  // and NCCL-only topologies.
  bool all_can_access = true;
  bool all_native_atomic = true;
  bool all_can_map = true;
  for (int32_t i = 0; i < world_size; ++i) {
    int can_map = 0;
    if (cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory,
                               dev_ids[i]) != cudaSuccess ||
        can_map == 0) {
      (void)cudaGetLastError();
      all_can_map = false;
    }
    for (int32_t j = 0; j < world_size; ++j) {
      if (i == j) continue;
      int can_access = 0, native_atomic = 0;
      cudaError_t perr =
          cudaDeviceCanAccessPeer(&can_access, dev_ids[i], dev_ids[j]);
      cudaError_t aerr = cudaDeviceGetP2PAttribute(
          &native_atomic, cudaDevP2PAttrNativeAtomicSupported, dev_ids[i],
          dev_ids[j]);
      if (perr != cudaSuccess || can_access == 0) {
        if (perr != cudaSuccess) (void)cudaGetLastError();
        all_can_access = false;
      }
      if (aerr != cudaSuccess || native_atomic == 0) {
        if (aerr != cudaSuccess) (void)cudaGetLastError();
        all_native_atomic = false;
      }
    }
  }
  const bool nvlink_env_disabled = onecat::detail::is_nvlink_disabled_by_env();
  const OnecatInterconnectTier detected_tier =
      (!nvlink_env_disabled && all_can_access && all_native_atomic)
          ? ONECAT_INTERCONNECT_NVLINK_FULL_MESH
          : ((!nvlink_env_disabled && all_can_access)
                 ? ONECAT_INTERCONNECT_PCIE_SWITCH_P2P
                 : (all_can_map ? ONECAT_INTERCONNECT_PCIE_HOST_MAPPED
                                : ONECAT_INTERCONNECT_NCCL_ONLY));

  if (requested_mode == ONECAT_COMM_MODE_NCCL) {
    return onecat::comm::nccl_create_local_group(sessions, world_size,
                                                 detected_tier, out_comms);
  }

  auto try_enable_and_verify_p2p = [&]() -> bool {
    if (!all_can_access) return false;
    for (int32_t i = 0; i < world_size; ++i) {
      onecat::detail::ScopedDevice sd(dev_ids[i]);
      if (sd.err != cudaSuccess) return false;
      for (int32_t j = 0; j < world_size; ++j) {
        if (i == j) continue;
        cudaError_t perr = cudaDeviceEnablePeerAccess(dev_ids[j], 0);
        if (perr == cudaErrorPeerAccessAlreadyEnabled) {
          (void)cudaGetLastError();
        } else if (perr != cudaSuccess) {
          (void)cudaGetLastError();
          return false;
        }
      }
    }
    return onecat::comm::verify_full_mesh_p2p_silicon(dev_ids, world_size);
  };

  bool all_p2p = false;
  bool pcie_p2p = false;
  bool host_mapped = false;
  OnecatCommMode active_mode = ONECAT_COMM_MODE_HOST_MAPPED;
  OnecatInterconnectTier active_tier = detected_tier;

  if (requested_mode == ONECAT_COMM_MODE_NVLINK_P2P) {
    if (nvlink_env_disabled || !all_can_access || !all_native_atomic ||
        !try_enable_and_verify_p2p()) {
      onecat::detail::set_last_error(
          "onecat_comm_create_local: NVLINK_P2P requested but full-mesh NVLink "
          "P2P silicon verification failed across TP=%d",
          world_size);
      return ONECAT_ERR_UNSUPPORTED;
    }
    all_p2p = true;
    active_mode = ONECAT_COMM_MODE_NVLINK_P2P;
    active_tier = ONECAT_INTERCONNECT_NVLINK_FULL_MESH;
  } else if (requested_mode == ONECAT_COMM_MODE_PCIE_P2P) {
    if (!try_enable_and_verify_p2p()) {
      onecat::detail::set_last_error(
          "onecat_comm_create_local: PCIE_P2P requested but full-mesh P2P "
          "access/silicon verification failed across TP=%d",
          world_size);
      return ONECAT_ERR_UNSUPPORTED;
    }
    all_p2p = true;
    pcie_p2p = true;
    active_mode = ONECAT_COMM_MODE_PCIE_P2P;
    active_tier = ONECAT_INTERCONNECT_PCIE_SWITCH_P2P;
  } else if (requested_mode == ONECAT_COMM_MODE_HOST_MAPPED) {
    if (!all_can_map) {
      onecat::detail::set_last_error(
          "onecat_comm_create_local: HOST_MAPPED requested but GPU lacks "
          "cudaDevAttrCanMapHostMemory");
      return ONECAT_ERR_UNSUPPORTED;
    }
    host_mapped = true;
    active_mode = ONECAT_COMM_MODE_HOST_MAPPED;
    active_tier = ONECAT_INTERCONNECT_PCIE_HOST_MAPPED;
  } else {
    // ONECAT_COMM_MODE_AUTO: select highest-performing verified tier.
    if (!nvlink_env_disabled && all_can_access && all_native_atomic &&
        try_enable_and_verify_p2p()) {
      all_p2p = true;
      active_mode = ONECAT_COMM_MODE_NVLINK_P2P;
      active_tier = ONECAT_INTERCONNECT_NVLINK_FULL_MESH;
    } else if (!nvlink_env_disabled && all_can_access &&
               try_enable_and_verify_p2p()) {
      all_p2p = true;
      pcie_p2p = true;
      active_mode = ONECAT_COMM_MODE_PCIE_P2P;
      active_tier = ONECAT_INTERCONNECT_PCIE_SWITCH_P2P;
    } else if (all_can_map) {
      host_mapped = true;
      active_mode = ONECAT_COMM_MODE_HOST_MAPPED;
      active_tier = ONECAT_INTERCONNECT_PCIE_HOST_MAPPED;
    } else {
      if (onecat::comm::nccl_create_local_group(sessions, world_size,
                                                ONECAT_INTERCONNECT_NCCL_ONLY,
                                                out_comms) == ONECAT_OK) {
        return ONECAT_OK;
      }
      active_mode = ONECAT_COMM_MODE_HOST_MAPPED;
      active_tier = ONECAT_INTERCONNECT_NCCL_ONLY;
    }
  }

  auto group = std::make_shared<onecat::comm::P2PGroup>();
  group->world_size = world_size;
  for (int32_t r = 0; r < world_size; ++r) {
    group->device_ids[r] = dev_ids[r];
  }
  group->all_p2p = all_p2p;
  group->pcie_p2p = pcie_p2p;
  group->host_mapped = host_mapped;
  if (pcie_p2p) {
    std::fprintf(
        stderr,
        "[1cat-comm] TP=%d using SM70 PCIe Switch Pairwise P2P comm "
        "(LL <=256KiB + Butterfly >256KiB; CUDA Graphs supported)\n",
        world_size);
  } else if (host_mapped) {
    std::fprintf(
        stderr,
        "[1cat-comm] TP=%d using SM70 host-mapped zero-copy PCIe LL comm "
        "(CUDA Graphs supported; %s)\n",
        world_size,
        requested_mode == ONECAT_COMM_MODE_HOST_MAPPED
            ? "explicit HOST_MAPPED mode"
            : (nvlink_env_disabled ? "NVLink disabled via ONECAT_DISABLE_NVLINK"
                                   : "direct P2P not available"));
  }

  // Allocate per-rank staging buffers, sentinel-push buffers, device barrier
  // flags (kMaxBarrierBlocks * kMaxP2PRanks per slot for parallel push-flag
  // barriers), and events. Shared peer-visible buffers live in GPU VRAM under
  // full-mesh NVLink P2P or pinned portable zero-copy host RAM under PCIe.
  auto alloc_shared = [&](auto** out_ptr, size_t bytes, int init_byte,
                          bool do_init) -> OnecatStatus {
    void* raw = nullptr;
    if (host_mapped) {
      ONECAT_CUDA_CHECK(cudaHostAlloc(
          &raw, bytes, cudaHostAllocMapped | cudaHostAllocPortable));
      if (do_init) {
        std::memset(raw, init_byte, bytes);
      }
    } else {
      ONECAT_CUDA_CHECK(cudaMalloc(&raw, bytes));
      if (do_init) {
        ONECAT_CUDA_CHECK(cudaMemset(raw, init_byte, bytes));
      }
    }
    *out_ptr = static_cast<std::remove_pointer_t<decltype(out_ptr)>>(raw);
    return ONECAT_OK;
  };
  const size_t flag_bytes =
      static_cast<size_t>(onecat::comm::kMaxBarrierBlocks) *
      static_cast<size_t>(onecat::comm::kMaxP2PRanks) * sizeof(uint32_t);
  const size_t push_slot_bytes = static_cast<size_t>(world_size) *
                                 onecat::comm::kPushMaxElems * sizeof(__half);
  const size_t ll_ar_slot_bytes =
      static_cast<size_t>(world_size) * onecat::comm::kLlArMaxBytes;
  for (int32_t r = 0; r < world_size; ++r) {
    onecat::detail::ScopedDevice sd(dev_ids[r]);
    ONECAT_CUDA_CHECK(sd.err);

    for (int s = 0; s < 2; ++s) {
      OnecatStatus st = alloc_shared(&group->stage_in[s][r],
                                     onecat::comm::kStageSlotBytes, 0, false);
      if (st != ONECAT_OK) return st;
      st = alloc_shared(&group->stage_out[s][r], onecat::comm::kStageSlotBytes,
                        0, false);
      if (st != ONECAT_OK) return st;
      st = alloc_shared(&group->pair_buf[s][r], onecat::comm::kPairSlotBytes, 0,
                        true);
      if (st != ONECAT_OK) return st;
      if (world_size == 2 || world_size == 4) {
        // Pre-fill sentinel 0x7F7F across every 16-bit half slot.
        st = alloc_shared(&group->push_buf[s][r], push_slot_bytes, 0x7F, true);
        if (st != ONECAT_OK) return st;
        // Pre-fill all-ones sentinel (NaN in both FP16 0xFFFF and FP32 0xFFFFFFFF).
        st = alloc_shared(&group->ll_ar_buf[s][r], ll_ar_slot_bytes, 0xFF, true);
        if (st != ONECAT_OK) return st;
      }
      st = alloc_shared(&group->ready_flags[s][r], flag_bytes, 0, true);
      if (st != ONECAT_OK) return st;
      st = alloc_shared(&group->gather_flags[s][r], flag_bytes, 0, true);
      if (st != ONECAT_OK) return st;
      const size_t pair_flag_bytes =
          static_cast<size_t>(onecat::comm::kMaxBarrierBlocks) *
          sizeof(uint32_t);
      st = alloc_shared(&group->pair_flags[s][r], pair_flag_bytes, 0, true);
      if (st != ONECAT_OK) return st;

      ONECAT_CUDA_CHECK(cudaEventCreateWithFlags(&group->bcast_ready_ev[s][r],
                                                 cudaEventDisableTiming));
      ONECAT_CUDA_CHECK(cudaEventCreateWithFlags(&group->bcast_done_ev[s][r],
                                                 cudaEventDisableTiming));
      ONECAT_CUDA_CHECK(cudaEventCreateWithFlags(&group->gather_ready_ev[s][r],
                                                 cudaEventDisableTiming));
      ONECAT_CUDA_CHECK(cudaEventCreateWithFlags(&group->gather_done_ev[s][r],
                                                 cudaEventDisableTiming));
      ONECAT_CUDA_CHECK(cudaEventCreateWithFlags(
          &group->fallback_ready_ev[s][r], cudaEventDisableTiming));
      ONECAT_CUDA_CHECK(cudaEventCreateWithFlags(&group->fallback_done_ev[s][r],
                                                 cudaEventDisableTiming));
    }
    ONECAT_CUDA_CHECK(cudaMalloc(&group->local_gen[r], sizeof(uint32_t)));
    ONECAT_CUDA_CHECK(cudaMemset(group->local_gen[r], 0, sizeof(uint32_t)));
    ONECAT_CUDA_CHECK(cudaMalloc(&group->done_counter[r], sizeof(uint32_t)));
    ONECAT_CUDA_CHECK(cudaMemset(group->done_counter[r], 0, sizeof(uint32_t)));
    ONECAT_CUDA_CHECK(cudaMalloc(&group->push_gen[r], sizeof(uint32_t)));
    ONECAT_CUDA_CHECK(cudaMemset(group->push_gen[r], 0, sizeof(uint32_t)));
    ONECAT_CUDA_CHECK(
        cudaMalloc(&group->push_done_counter[r], sizeof(uint32_t)));
    ONECAT_CUDA_CHECK(
        cudaMemset(group->push_done_counter[r], 0, sizeof(uint32_t)));
    ONECAT_CUDA_CHECK(cudaMalloc(&group->pair_gen[r], sizeof(uint32_t)));
    ONECAT_CUDA_CHECK(cudaMemset(group->pair_gen[r], 0, sizeof(uint32_t)));
    ONECAT_CUDA_CHECK(
        cudaMalloc(&group->pair_done_counter[r], sizeof(uint32_t)));
    ONECAT_CUDA_CHECK(
        cudaMemset(group->pair_done_counter[r], 0, sizeof(uint32_t)));
    if (world_size == 2 || world_size == 4) {
      const size_t ll_ar_cnt_bytes =
          static_cast<size_t>(onecat::comm::kLlArBlocks) * sizeof(uint32_t);
      ONECAT_CUDA_CHECK(cudaMalloc(&group->ll_ar_counter[r], ll_ar_cnt_bytes));
      ONECAT_CUDA_CHECK(
          cudaMemset(group->ll_ar_counter[r], 0, ll_ar_cnt_bytes));
      const size_t top1x_bytes =
          4u * static_cast<size_t>(onecat::comm::kTop1xMaxRows) * sizeof(uint4);
      OnecatStatus st = alloc_shared(&group->top1x_buf[r], top1x_bytes, 0, true);
      if (st != ONECAT_OK) return st;
      ONECAT_CUDA_CHECK(cudaMalloc(&group->top1x_seq[r], sizeof(uint32_t)));
      ONECAT_CUDA_CHECK(cudaMemset(group->top1x_seq[r], 0, sizeof(uint32_t)));
    }

    for (int32_t p = 0; p < world_size; ++p) {
      if (p != r) {
        ONECAT_CUDA_CHECK(cudaEventCreateWithFlags(
            &group->mailboxes[r][p].ready_ev, cudaEventDisableTiming));
        ONECAT_CUDA_CHECK(cudaEventCreateWithFlags(
            &group->mailboxes[p][r].done_ev, cudaEventDisableTiming));
      }
    }
  }

  // Publish full-mesh peer pointer table to each rank's device memory.
  // In host_mapped mode, resolve each pinned portable buffer's device pointer
  // on rank `r`'s context via cudaHostGetDevicePointer.
  for (int32_t r = 0; r < world_size; ++r) {
    onecat::detail::ScopedDevice sd(dev_ids[r]);
    ONECAT_CUDA_CHECK(sd.err);

    auto map_ptr = [&](auto* src, auto*& dst) -> OnecatStatus {
      if (!src || !host_mapped) {
        dst = src;
        return ONECAT_OK;
      }
      void* dev_p = nullptr;
      ONECAT_CUDA_CHECK(cudaHostGetDevicePointer(&dev_p, src, 0));
      dst = static_cast<std::remove_reference_t<decltype(dst)>>(dev_p);
      return ONECAT_OK;
    };

    onecat::comm::P2PDevTable host_tbl{};
    for (int s = 0; s < 2; ++s) {
      for (int32_t p = 0; p < world_size; ++p) {
        OnecatStatus st = map_ptr(group->stage_in[s][p], host_tbl.stage_in[s][p]);
        if (st != ONECAT_OK) return st;
        st = map_ptr(group->stage_out[s][p], host_tbl.stage_out[s][p]);
        if (st != ONECAT_OK) return st;
        st = map_ptr(group->push_buf[s][p], host_tbl.push_buf[s][p]);
        if (st != ONECAT_OK) return st;
        st = map_ptr(group->pair_buf[s][p], host_tbl.pair_buf[s][p]);
        if (st != ONECAT_OK) return st;
        st = map_ptr(group->ll_ar_buf[s][p], host_tbl.ll_ar_buf[s][p]);
        if (st != ONECAT_OK) return st;
        st = map_ptr(group->ready_flags[s][p], host_tbl.ready_flags[s][p]);
        if (st != ONECAT_OK) return st;
        st = map_ptr(group->gather_flags[s][p], host_tbl.gather_flags[s][p]);
        if (st != ONECAT_OK) return st;
        st = map_ptr(group->pair_flags[s][p], host_tbl.pair_flags[s][p]);
        if (st != ONECAT_OK) return st;
      }
    }
    for (int32_t p = 0; p < world_size; ++p) {
      OnecatStatus st = map_ptr(group->top1x_buf[p], host_tbl.top1x_buf[p]);
      if (st != ONECAT_OK) return st;
    }
    host_tbl.local_gen = group->local_gen[r];
    host_tbl.done_counter = group->done_counter[r];
    host_tbl.push_gen = group->push_gen[r];
    host_tbl.push_done_counter = group->push_done_counter[r];
    host_tbl.pair_gen = group->pair_gen[r];
    host_tbl.pair_done_counter = group->pair_done_counter[r];
    host_tbl.ll_ar_counter = group->ll_ar_counter[r];
    host_tbl.top1x_seq = group->top1x_seq[r];

    ONECAT_CUDA_CHECK(
        cudaMalloc(&group->dev_tables[r], sizeof(onecat::comm::P2PDevTable)));
    ONECAT_CUDA_CHECK(cudaMemcpy(group->dev_tables[r], &host_tbl,
                                 sizeof(host_tbl), cudaMemcpyHostToDevice));

    // Preload all split P2P comm CUDA modules on each rank device upfront so
    // CUDA 12 lazy loading never deadlocks under concurrent multi-rank launches
    // (applies to BOTH NVLink P2P and host-mapped zero-copy PCIe LL comm!).
    if (group->has_device_comm()) {
      onecat::comm::preload_comm_init_module(world_size);
      onecat::comm::preload_comm_allreduce_module(world_size);
      onecat::comm::preload_comm_fused_norm_module(world_size);
      onecat::comm::preload_comm_direct_push_module(world_size);
      if (group->pcie_p2p && world_size == 4) {
        onecat::comm::preload_comm_pcie_pairwise_module();
      }
      (void)cudaGetLastError();
    }
  }

  uint32_t caps = 0u;
  if (all_p2p && !pcie_p2p) {
    caps = ONECAT_COMM_CAP_P2P_LL | ONECAT_COMM_CAP_DIRECT_PUSH |
           ONECAT_COMM_CAP_PEER_ATOMIC | ONECAT_COMM_CAP_GRAPH_SAFE;
  } else if (pcie_p2p) {
    caps = ONECAT_COMM_CAP_P2P_LL | ONECAT_COMM_CAP_DIRECT_PUSH |
           ONECAT_COMM_CAP_GRAPH_SAFE | ONECAT_COMM_CAP_PAIRWISE_LARGE;
  } else if (host_mapped) {
    caps = ONECAT_COMM_CAP_GRAPH_SAFE | ONECAT_COMM_CAP_HOST_MAPPED;
  }

  std::vector<std::unique_ptr<OnecatCommImpl>> handles;
  handles.reserve(static_cast<size_t>(world_size));
  for (int32_t r = 0; r < world_size; ++r) {
    std::unique_ptr<OnecatCommImpl> impl(new (std::nothrow) OnecatCommImpl());
    if (!impl) {
      onecat::detail::set_last_error("onecat_comm_create_local: host OOM");
      return ONECAT_ERR_OOM;
    }
    impl->backend = onecat::comm::CommBackend::LOCAL_P2P;
    impl->rank = r;
    impl->world_size = world_size;
    impl->device_id = dev_ids[r];
    impl->has_nvlink_p2p = (all_p2p && !pcie_p2p);
    impl->interconnect_tier = active_tier;
    impl->active_mode = active_mode;
    impl->cap_flags = caps;
    impl->p2p_group = group;
    handles.push_back(std::move(impl));
  }

  for (int32_t r = 0; r < world_size; ++r) {
    out_comms[r] = handles[static_cast<size_t>(r)].release();
  }
  return ONECAT_OK;
}

}  // extern "C"
