// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L1 Full-Mesh NVLink P2P AllReduce (1-Shot & RS+AG) & AllGather (SM70).
// SILICON HYGIENE: Zero local-memory spill (lmem == 0), <= 64 regs, 100% AOT sm_70.
#include "comm/nvlink_comm_common.cuh"

namespace onecat::comm {

namespace {

// ---- Kernel 1b: 1-RTT Zero-Barrier Sentinel-Push LL AllReduce (TP2/TP4) ----
// Direct NVLink volatile push into peer mailbox [parity][src_rank] with
// all-ones NaN sentinel (0xFFFF for FP16, 0xFFFFFFFF for FP32): zero
// __threadfence_system(), zero flag barrier RTT, bit-exact rank 0..W-1 sum,
// CUDA-Graph safe via per-block parity counter, strictly lmem == 0.

template <bool HALF>
__device__ __forceinline__ uint32_t ll_ar_escape(uint32_t w) {
  if constexpr (HALF) {
    if ((w & 0xFFFFu) == 0xFFFFu) w = (w & 0xFFFF0000u) | 0x7E00u;
    if ((w >> 16) == 0xFFFFu) w = (w & 0x0000FFFFu) | 0x7E000000u;
    return w;
  } else {
    return (w == 0xFFFFFFFFu) ? 0x7FC00000u : w;
  }
}

template <bool HALF>
__device__ __forceinline__ uint4 ll_ar_escape_u4(uint4 v) {
  v.x = ll_ar_escape<HALF>(v.x);
  v.y = ll_ar_escape<HALF>(v.y);
  v.z = ll_ar_escape<HALF>(v.z);
  v.w = ll_ar_escape<HALF>(v.w);
  return v;
}

template <bool HALF>
__device__ __forceinline__ bool ll_ar_ready_u4(uint4 v) {
  if constexpr (HALF) {
    return (__vcmpeq2(v.x, 0xFFFFFFFFu) | __vcmpeq2(v.y, 0xFFFFFFFFu) |
            __vcmpeq2(v.z, 0xFFFFFFFFu) | __vcmpeq2(v.w, 0xFFFFFFFFu)) == 0u;
  } else {
    return (v.x != 0xFFFFFFFFu) && (v.y != 0xFFFFFFFFu) &&
           (v.z != 0xFFFFFFFFu) && (v.w != 0xFFFFFFFFu);
  }
}

template <bool HALF>
__device__ __forceinline__ uint4 ll_ar_poll_peer(const uint4* addr) {
  uint4 v;
  do {
    v = ld_volatile_v4_u32(addr);
  } while (!ll_ar_ready_u4<HALF>(v));
  return v;
}

template <bool HALF>
__device__ __forceinline__ uint4 ll_ar_sum2(uint4 v0, uint4 v1) {
  if constexpr (HALF) {
    float a0, a1, a2, a3, a4, a5, a6, a7;
    unpack_u4_to_f8(v0, a0, a1, a2, a3, a4, a5, a6, a7);
    add_u4_to_f8(v1, a0, a1, a2, a3, a4, a5, a6, a7);
    return pack_f8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);
  } else {
    return make_uint4(
        __float_as_uint(__uint_as_float(v0.x) + __uint_as_float(v1.x)),
        __float_as_uint(__uint_as_float(v0.y) + __uint_as_float(v1.y)),
        __float_as_uint(__uint_as_float(v0.z) + __uint_as_float(v1.z)),
        __float_as_uint(__uint_as_float(v0.w) + __uint_as_float(v1.w)));
  }
}

template <bool HALF>
__device__ __forceinline__ uint4 ll_ar_sum4(uint4 v0, uint4 v1, uint4 v2,
                                            uint4 v3) {
  if constexpr (HALF) {
    float a0, a1, a2, a3, a4, a5, a6, a7;
    unpack_u4_to_f8(v0, a0, a1, a2, a3, a4, a5, a6, a7);
    add_u4_to_f8(v1, a0, a1, a2, a3, a4, a5, a6, a7);
    add_u4_to_f8(v2, a0, a1, a2, a3, a4, a5, a6, a7);
    add_u4_to_f8(v3, a0, a1, a2, a3, a4, a5, a6, a7);
    return pack_f8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);
  } else {
    const float x = __uint_as_float(v0.x) + __uint_as_float(v1.x) +
                    __uint_as_float(v2.x) + __uint_as_float(v3.x);
    const float y = __uint_as_float(v0.y) + __uint_as_float(v1.y) +
                    __uint_as_float(v2.y) + __uint_as_float(v3.y);
    const float z = __uint_as_float(v0.z) + __uint_as_float(v1.z) +
                    __uint_as_float(v2.z) + __uint_as_float(v3.z);
    const float w = __uint_as_float(v0.w) + __uint_as_float(v1.w) +
                    __uint_as_float(v2.w) + __uint_as_float(v3.w);
    return make_uint4(__float_as_uint(x), __float_as_uint(y),
                      __float_as_uint(z), __float_as_uint(w));
  }
}

template <int WORLD_SIZE, bool HALF>
__global__ __launch_bounds__(kLlArThreads) void p2p_ll_allreduce_kernel(
    const P2PDevTable* __restrict__ tbl, const uint4* __restrict__ in_v,
    uint4* __restrict__ out_v, int npack, int self) {
  static_assert(WORLD_SIZE == 2 || WORLD_SIZE == 4);
  constexpr size_t kChanU4 = kLlArMaxBytes >> 4;
  const uint32_t parity = ld_global_cv_u32(tbl->ll_ar_counter + blockIdx.x) & 1u;
  const int first = static_cast<int>(blockIdx.x) * kLlArThreads +
                    static_cast<int>(threadIdx.x);
  const int stride = kLlArBlocks * kLlArThreads;
  uint4* const mine = tbl->ll_ar_buf[parity][self];
  const uint4 kEmpty =
      make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);

  const int p1 = (WORLD_SIZE == 2) ? (self ^ 1) : ((self + 1) & 3);
  const int p2 = (WORLD_SIZE == 4) ? ((self + 2) & 3) : 0;
  const int p3 = (WORLD_SIZE == 4) ? ((self + 3) & 3) : 0;
  uint4* const tx1 =
      tbl->ll_ar_buf[parity][p1] + static_cast<size_t>(self) * kChanU4;
  uint4* const tx2 = (WORLD_SIZE == 4)
                         ? (tbl->ll_ar_buf[parity][p2] +
                            static_cast<size_t>(self) * kChanU4)
                         : nullptr;
  uint4* const tx3 = (WORLD_SIZE == 4)
                         ? (tbl->ll_ar_buf[parity][p3] +
                            static_cast<size_t>(self) * kChanU4)
                         : nullptr;

  if (npack <= stride) {
    if (first < npack) {
      const uint4 own_v = ll_ar_escape_u4<HALF>(in_v[first]);
      st_volatile_v4_u32(tx1 + first, own_v);
      if constexpr (WORLD_SIZE == 4) {
        st_volatile_v4_u32(tx2 + first, own_v);
        st_volatile_v4_u32(tx3 + first, own_v);
      }
      if constexpr (WORLD_SIZE == 2) {
        const uint4 r0 = (self == 0) ? own_v : ll_ar_poll_peer<HALF>(mine + first);
        const uint4 r1 = (self == 1)
                             ? own_v
                             : ll_ar_poll_peer<HALF>(mine + kChanU4 + first);
        out_v[first] = ll_ar_sum2<HALF>(r0, r1);
        st_volatile_v4_u32(mine + static_cast<size_t>(p1) * kChanU4 + first,
                           kEmpty);
      } else {
        const uint4 r0 =
            (self == 0) ? own_v : ll_ar_poll_peer<HALF>(mine + first);
        const uint4 r1 = (self == 1)
                             ? own_v
                             : ll_ar_poll_peer<HALF>(mine + kChanU4 + first);
        const uint4 r2 =
            (self == 2) ? own_v
                        : ll_ar_poll_peer<HALF>(mine + 2u * kChanU4 + first);
        const uint4 r3 =
            (self == 3) ? own_v
                        : ll_ar_poll_peer<HALF>(mine + 3u * kChanU4 + first);
        out_v[first] = ll_ar_sum4<HALF>(r0, r1, r2, r3);
        st_volatile_v4_u32(mine + static_cast<size_t>(p1) * kChanU4 + first,
                           kEmpty);
        st_volatile_v4_u32(mine + static_cast<size_t>(p2) * kChanU4 + first,
                           kEmpty);
        st_volatile_v4_u32(mine + static_cast<size_t>(p3) * kChanU4 + first,
                           kEmpty);
      }
    }
  } else {
    for (int p = first; p < npack; p += stride) {
      const uint4 own_v = ll_ar_escape_u4<HALF>(in_v[p]);
      st_volatile_v4_u32(tx1 + p, own_v);
      if constexpr (WORLD_SIZE == 4) {
        st_volatile_v4_u32(tx2 + p, own_v);
        st_volatile_v4_u32(tx3 + p, own_v);
      }
    }
    for (int p = first; p < npack; p += stride) {
      const uint4 own_v = ll_ar_escape_u4<HALF>(in_v[p]);
      if constexpr (WORLD_SIZE == 2) {
        const uint4 r0 = (self == 0) ? own_v : ll_ar_poll_peer<HALF>(mine + p);
        const uint4 r1 =
            (self == 1) ? own_v : ll_ar_poll_peer<HALF>(mine + kChanU4 + p);
        out_v[p] = ll_ar_sum2<HALF>(r0, r1);
        st_volatile_v4_u32(mine + static_cast<size_t>(p1) * kChanU4 + p, kEmpty);
      } else {
        const uint4 r0 = (self == 0) ? own_v : ll_ar_poll_peer<HALF>(mine + p);
        const uint4 r1 =
            (self == 1) ? own_v : ll_ar_poll_peer<HALF>(mine + kChanU4 + p);
        const uint4 r2 = (self == 2)
                             ? own_v
                             : ll_ar_poll_peer<HALF>(mine + 2u * kChanU4 + p);
        const uint4 r3 = (self == 3)
                             ? own_v
                             : ll_ar_poll_peer<HALF>(mine + 3u * kChanU4 + p);
        out_v[p] = ll_ar_sum4<HALF>(r0, r1, r2, r3);
        st_volatile_v4_u32(mine + static_cast<size_t>(p1) * kChanU4 + p, kEmpty);
        st_volatile_v4_u32(mine + static_cast<size_t>(p2) * kChanU4 + p, kEmpty);
        st_volatile_v4_u32(mine + static_cast<size_t>(p3) * kChanU4 + p, kEmpty);
      }
    }
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    tbl->ll_ar_counter[blockIdx.x] = parity ^ 1u;
  }
}

// ---- Kernel 2: 1-Shot NVLink P2P AllReduce FP16 (FP32 accum, zero lmem) ----

template <int WORLD_SIZE, bool VEC16>
__global__ void p2p_allreduce_oneshot_fp16_kernel(
    const P2PDevTable* __restrict__ tbl, const __half* __restrict__ send_buf,
    __half* __restrict__ recv_buf, size_t count, int self, int world_size) {
  const uint32_t gen = ld_global_cv_u32(tbl->local_gen) + 1u;
  const uint32_t slot = gen & 1u;

  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

  if constexpr (VEC16) {
    const size_t vec_count = count >> 3;
    const uint4* src_v = reinterpret_cast<const uint4*>(send_buf);
    uint4* self_stage_v = reinterpret_cast<uint4*>(tbl->stage_in[slot][self]);
    for (size_t i = tid; i < vec_count; i += stride) {
      self_stage_v[i] = src_v[i];
    }
    const size_t tail_base = vec_count << 3;
    uint16_t* self_stage_s =
        reinterpret_cast<uint16_t*>(tbl->stage_in[slot][self]);
    const uint16_t* src_s = reinterpret_cast<const uint16_t*>(send_buf);
    for (size_t i = tail_base + tid; i < count; i += stride) {
      self_stage_s[i] = src_s[i];
    }

    p2p_block_barrier<WORLD_SIZE>(tbl->ready_flags[slot], self, world_size,
                                  gen);

    uint4* dst_v = reinterpret_cast<uint4*>(recv_buf);
    for (size_t i = tid; i < vec_count; i += stride) {
      float a0, a1, a2, a3, a4, a5, a6, a7;
      p2p_load_reduce_fp16_v4<WORLD_SIZE>(tbl->stage_in[slot], i, self,
                                          world_size, a0, a1, a2, a3, a4, a5,
                                          a6, a7);
      dst_v[i] = pack_f8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);
    }

    for (size_t i = tail_base + tid; i < count; i += stride) {
      float acc = 0.0f;
      const int W = (WORLD_SIZE > 0) ? WORLD_SIZE : world_size;
      for (int p = 0; p < W; ++p) {
        const uint16_t* p_ptr =
            reinterpret_cast<const uint16_t*>(tbl->stage_in[slot][p]);
        const uint16_t raw =
            (p == self) ? p_ptr[i] : ld_global_cv_u16(&p_ptr[i]);
        acc += __half2float(u16_to_half(raw));
      }
      recv_buf[i] = __float2half_rn(acc);
    }
  } else {
    uint16_t* self_stage_s =
        reinterpret_cast<uint16_t*>(tbl->stage_in[slot][self]);
    const uint16_t* src_s = reinterpret_cast<const uint16_t*>(send_buf);
    for (size_t i = tid; i < count; i += stride) {
      self_stage_s[i] = src_s[i];
    }

    p2p_block_barrier<WORLD_SIZE>(tbl->ready_flags[slot], self, world_size,
                                  gen);

    const int W = (WORLD_SIZE > 0) ? WORLD_SIZE : world_size;
    for (size_t i = tid; i < count; i += stride) {
      float acc = 0.0f;
      for (int p = 0; p < W; ++p) {
        const uint16_t* p_ptr =
            reinterpret_cast<const uint16_t*>(tbl->stage_in[slot][p]);
        const uint16_t raw =
            (p == self) ? p_ptr[i] : ld_global_cv_u16(&p_ptr[i]);
        acc += __half2float(u16_to_half(raw));
      }
      recv_buf[i] = __float2half_rn(acc);
    }
  }

  p2p_commit_generation(tbl, gen);
}

// ---- Kernel 3: 1-Shot NVLink P2P AllReduce FP32 (zero lmem) ----

template <int WORLD_SIZE, bool VEC16>
__global__ void p2p_allreduce_oneshot_fp32_kernel(
    const P2PDevTable* __restrict__ tbl, const float* __restrict__ send_buf,
    float* __restrict__ recv_buf, size_t count, int self, int world_size) {
  const uint32_t gen = ld_global_cv_u32(tbl->local_gen) + 1u;
  const uint32_t slot = gen & 1u;

  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

  if constexpr (VEC16) {
    const size_t vec_count = count >> 2;
    const uint4* src_v = reinterpret_cast<const uint4*>(send_buf);
    uint4* self_stage_v = reinterpret_cast<uint4*>(tbl->stage_in[slot][self]);
    for (size_t i = tid; i < vec_count; i += stride) {
      self_stage_v[i] = src_v[i];
    }
    const size_t tail_base = vec_count << 2;
    float* self_stage_s = reinterpret_cast<float*>(tbl->stage_in[slot][self]);
    for (size_t i = tail_base + tid; i < count; i += stride) {
      self_stage_s[i] = send_buf[i];
    }

    p2p_block_barrier<WORLD_SIZE>(tbl->ready_flags[slot], self, world_size,
                                  gen);

    uint4* dst_v = reinterpret_cast<uint4*>(recv_buf);
    for (size_t i = tid; i < vec_count; i += stride) {
      float a0, a1, a2, a3;
      p2p_load_reduce_fp32_v4<WORLD_SIZE>(tbl->stage_in[slot], i, self,
                                          world_size, a0, a1, a2, a3);
      uint4 out_v;
      out_v.x = __float_as_uint(a0);
      out_v.y = __float_as_uint(a1);
      out_v.z = __float_as_uint(a2);
      out_v.w = __float_as_uint(a3);
      dst_v[i] = out_v;
    }

    const int W_tail = (WORLD_SIZE > 0) ? WORLD_SIZE : world_size;
    for (size_t i = tail_base + tid; i < count; i += stride) {
      float acc = 0.0f;
      for (int p = 0; p < W_tail; ++p) {
        const uint32_t* p_ptr =
            reinterpret_cast<const uint32_t*>(tbl->stage_in[slot][p]);
        const uint32_t raw =
            (p == self) ? p_ptr[i] : ld_global_cv_u32(&p_ptr[i]);
        acc += __uint_as_float(raw);
      }
      recv_buf[i] = acc;
    }
  } else {
    float* self_stage_s = reinterpret_cast<float*>(tbl->stage_in[slot][self]);
    for (size_t i = tid; i < count; i += stride) {
      self_stage_s[i] = send_buf[i];
    }

    p2p_block_barrier<WORLD_SIZE>(tbl->ready_flags[slot], self, world_size,
                                  gen);

    const int W = (WORLD_SIZE > 0) ? WORLD_SIZE : world_size;
    for (size_t i = tid; i < count; i += stride) {
      float acc = 0.0f;
      for (int p = 0; p < W; ++p) {
        const uint32_t* p_ptr =
            reinterpret_cast<const uint32_t*>(tbl->stage_in[slot][p]);
        const uint32_t raw =
            (p == self) ? p_ptr[i] : ld_global_cv_u32(&p_ptr[i]);
        acc += __uint_as_float(raw);
      }
      recv_buf[i] = acc;
    }
  }

  p2p_commit_generation(tbl, gen);
}

// ---- Kernel 4: Single-Launch Multi-Chunk RS + AG P2P AllReduce FP16 ----
// Handles arbitrary tensor sizes (up to 100M+ elems) in ONE kernel launch
// via an in-kernel double-buffered 16 MiB chunk loop (zero host launch
// overhead, optimal 2*(W-1)/W NVLink traffic, ring-rotated peer order to avoid
// incast).

template <int WORLD_SIZE>
__device__ __forceinline__ void p2p_rs_ag_push_slices_v4(
    void* const stage_in_slot[kMaxP2PRanks], const uint4* src_v,
    size_t vec_count, size_t kMaxSliceVec, int self, int W, size_t tid,
    size_t stride) {
  if constexpr (WORLD_SIZE == 4) {
    const uint32_t vc = static_cast<uint32_t>(vec_count);
    const uint32_t lmin = vc >> 2;
    const uint32_t self_off = static_cast<uint32_t>(self) * static_cast<uint32_t>(kMaxSliceVec);
    const int p1 = (self + 1) & 3, p2 = (self + 2) & 3, p3 = (self + 3) & 3;
    const uint32_t sb1 = (vc * static_cast<uint32_t>(p1)) >> 2;
    const uint32_t sb2 = (vc * static_cast<uint32_t>(p2)) >> 2;
    const uint32_t sb3 = (vc * static_cast<uint32_t>(p3)) >> 2;
    uint4* b1 = reinterpret_cast<uint4*>(stage_in_slot[p1]) + self_off;
    uint4* b2 = reinterpret_cast<uint4*>(stage_in_slot[p2]) + self_off;
    uint4* b3 = reinterpret_cast<uint4*>(stage_in_slot[p3]) + self_off;
    const uint32_t t32 = static_cast<uint32_t>(tid), s32 = static_cast<uint32_t>(stride);
    for (uint32_t k = t32; k < lmin; k += s32) {
      st_cg_v4_u32(b1 + k, src_v[sb1 + k]);
      st_cg_v4_u32(b2 + k, src_v[sb2 + k]);
      st_cg_v4_u32(b3 + k, src_v[sb3 + k]);
    }
    if (tid == 0 && (vc & 3u) != 0u) {
      for (int step = 1; step < 4; ++step) {
        const int p = (self + step) & 3;
        const uint32_t sb = (vc * static_cast<uint32_t>(p)) >> 2;
        const uint32_t se = (vc * static_cast<uint32_t>(p + 1)) >> 2;
        if (se - sb > lmin) {
          st_cg_v4_u32(reinterpret_cast<uint4*>(stage_in_slot[p]) + self_off + lmin,
                       src_v[sb + lmin]);
        }
      }
    }
  } else {
    for (int step = 1; step < W; ++step) {
      const int p = (self + step < W) ? (self + step) : (self + step - W);
      const size_t sb = (vec_count * static_cast<size_t>(p)) / static_cast<size_t>(W);
      const size_t se = (vec_count * static_cast<size_t>(p + 1)) / static_cast<size_t>(W);
      uint4* peer_in = reinterpret_cast<uint4*>(stage_in_slot[p]) +
                       static_cast<size_t>(self) * kMaxSliceVec;
      for (size_t k = tid; k < se - sb; k += stride) st_cg_v4_u32(&peer_in[k], src_v[sb + k]);
    }
  }
}

template <int WORLD_SIZE>
__device__ __forceinline__ void p2p_rs_ag_gather_slices_v4(
    const uint4* my_out_v, uint4* dst_v, size_t vec_count, size_t kMaxSliceVec,
    int self, int W, size_t tid, size_t stride) {
  for (int step = 1; step < W; ++step) {
    const int p = (self + step < W) ? (self + step) : (self + step - W);
    const size_t sb = (vec_count * static_cast<size_t>(p)) / static_cast<size_t>(W);
    const size_t se = (vec_count * static_cast<size_t>(p + 1)) / static_cast<size_t>(W);
    const size_t p_base = static_cast<size_t>(p) * kMaxSliceVec;
    for (size_t k = tid; k < se - sb; k += stride) {
      dst_v[sb + k] = ld_global_cv_v4_u32(&my_out_v[p_base + k]);
    }
  }
}

template <int WORLD_SIZE>
__device__ __forceinline__ void p2p_rs_ag_push_out_v4(
    void* const stage_out_slot[kMaxP2PRanks], size_t k, uint4 out_v,
    size_t kMaxSliceVec, int self, int W) {
  if constexpr (WORLD_SIZE == 4) {
    const size_t off = static_cast<size_t>(self) * kMaxSliceVec + k;
    st_cg_v4_u32(reinterpret_cast<uint4*>(stage_out_slot[(self + 1) & 3]) + off, out_v);
    st_cg_v4_u32(reinterpret_cast<uint4*>(stage_out_slot[(self + 2) & 3]) + off, out_v);
    st_cg_v4_u32(reinterpret_cast<uint4*>(stage_out_slot[(self + 3) & 3]) + off, out_v);
  } else {
#pragma unroll 1
    for (int step = 1; step < W; ++step) {
      const int p = (self + step < W) ? (self + step) : (self + step - W);
      uint4* peer_out = reinterpret_cast<uint4*>(stage_out_slot[p]) +
                        static_cast<size_t>(self) * kMaxSliceVec;
      st_cg_v4_u32(&peer_out[k], out_v);
    }
  }
}

template <int WORLD_SIZE, bool VEC16>
__global__ __launch_bounds__(256, (WORLD_SIZE == 2 || WORLD_SIZE == 4) ? 4 : 2)
void p2p_allreduce_rs_ag_fp16_kernel(
    const P2PDevTable* __restrict__ tbl, const __half* __restrict__ send_buf,
    __half* __restrict__ recv_buf, size_t count, int self, int world_size) {
  const int W = (WORLD_SIZE > 0) ? WORLD_SIZE : world_size;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

  // Reserve last 32 bytes (2 uint4) of each 16 MiB slot for scalar tail
  // (owned exclusively by blockIdx.x == 0). Each slice s occupies a fixed
  // stride kMaxSliceVec in stage_in (and offset 0 in stage_out) so distinct
  // blocks NEVER alias across chunks, even on partial final chunks!
  const size_t kMaxSliceVec =
      ((kStageSlotBytes / sizeof(uint4)) - 2u) / static_cast<size_t>(W);
  const size_t kMaxSliceScalar =
      (kStageSlotBytes / sizeof(__half)) / static_cast<size_t>(W);
  const size_t kMaxChunk = VEC16 ? (kMaxSliceVec * static_cast<size_t>(W) * 8u)
                                 : (kMaxSliceScalar * static_cast<size_t>(W));

  uint32_t cur_gen = ld_global_cv_u32(tbl->local_gen) + 1u;

  for (size_t offset = 0; offset < count; offset += kMaxChunk, ++cur_gen) {
    const uint32_t slot = cur_gen & 1u;
    const size_t chunk =
        (count - offset < kMaxChunk) ? (count - offset) : kMaxChunk;
    const __half* c_send = send_buf + offset;
    __half* c_recv = recv_buf + offset;

    if constexpr (VEC16) {
      const size_t vec_count = chunk >> 3;
      const uint4* src_v = reinterpret_cast<const uint4*>(c_send);
      uint4* dst_v = reinterpret_cast<uint4*>(c_recv);

      // Phase 1: Ring-rotated NVLink P2P PUSH directly into peers' stage_in.
      p2p_rs_ag_push_slices_v4<WORLD_SIZE>(tbl->stage_in[slot], src_v,
                                           vec_count, kMaxSliceVec, self, W,
                                           tid, stride);
      const size_t tail_base = vec_count << 3;
      if (blockIdx.x == 0 && tail_base < chunk) {
        uint16_t* self_in_tail = reinterpret_cast<uint16_t*>(
            reinterpret_cast<uint8_t*>(tbl->stage_in[slot][self]) +
            (kStageSlotBytes - 32u));
        const uint16_t* src_s = reinterpret_cast<const uint16_t*>(c_send);
        const size_t tlen = chunk - tail_base;
        for (size_t k = threadIdx.x; k < tlen; k += blockDim.x) {
          self_in_tail[k] = src_s[tail_base + k];
        }
      }

      p2p_block_barrier<WORLD_SIZE>(tbl->ready_flags[slot], self, world_size,
                                    cur_gen);

      // Phase 2: Local HBM2 reduce (rank 0..W-1 order) + NVLink P2P PUSH to peers' stage_out.
      const uint4* my_in_v =
          reinterpret_cast<const uint4*>(tbl->stage_in[slot][self]);
      const size_t my_sb =
          (vec_count * static_cast<size_t>(self)) / static_cast<size_t>(W);
      const size_t my_se =
          (vec_count * static_cast<size_t>(self + 1)) / static_cast<size_t>(W);
      const size_t my_slen = my_se - my_sb;
      for (size_t k = tid; k < my_slen; k += stride) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
#pragma unroll 1
        for (int p = 0; p < W; ++p) {
          const uint4 v =
              (p == self)
                  ? src_v[my_sb + k]
                  : ld_global_cv_v4_u32(
                        &my_in_v[static_cast<size_t>(p) * kMaxSliceVec + k]);
          if (p == 0) {
            unpack_u4_to_f8(v, a0, a1, a2, a3, a4, a5, a6, a7);
          } else {
            add_u4_to_f8(v, a0, a1, a2, a3, a4, a5, a6, a7);
          }
        }
        const uint4 out_v = pack_f8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);
        dst_v[my_sb + k] = out_v;
        p2p_rs_ag_push_out_v4<WORLD_SIZE>(tbl->stage_out[slot], k, out_v,
                                          kMaxSliceVec, self, W);
      }
      if (self == W - 1 && blockIdx.x == 0 && tail_base < chunk) {
        __half* self_out_tail = reinterpret_cast<__half*>(
            reinterpret_cast<uint8_t*>(tbl->stage_out[slot][self]) +
            (kStageSlotBytes - 32u));
        const size_t tlen = chunk - tail_base;
        for (size_t k = threadIdx.x; k < tlen; k += blockDim.x) {
          float acc = 0.0f;
          for (int p = 0; p < W; ++p) {
            const uint16_t* p_tail = reinterpret_cast<const uint16_t*>(
                reinterpret_cast<const uint8_t*>(tbl->stage_in[slot][p]) +
                (kStageSlotBytes - 32u));
            const uint16_t raw =
                (p == self) ? p_tail[k] : ld_global_cv_u16(&p_tail[k]);
            acc += __half2float(u16_to_half(raw));
          }
          const __half res = __float2half_rn(acc);
          c_recv[tail_base + k] = res;
          self_out_tail[k] = res;
        }
      }

      p2p_block_barrier<WORLD_SIZE>(tbl->gather_flags[slot], self, world_size,
                                    cur_gen);

      // Phase 3: Local HBM2 gather from own stage_out (zero remote P2P reads!).
      const uint4* my_out_v =
          reinterpret_cast<const uint4*>(tbl->stage_out[slot][self]);
      p2p_rs_ag_gather_slices_v4<WORLD_SIZE>(my_out_v, dst_v, vec_count,
                                             kMaxSliceVec, self, W, tid, stride);
      if (self != W - 1 && blockIdx.x == 0 && tail_base < chunk) {
        const uint16_t* last_out_tail = reinterpret_cast<const uint16_t*>(
            reinterpret_cast<const uint8_t*>(tbl->stage_out[slot][W - 1]) +
            (kStageSlotBytes - 32u));
        uint16_t* dst_s = reinterpret_cast<uint16_t*>(c_recv);
        const size_t tlen = chunk - tail_base;
        for (size_t k = threadIdx.x; k < tlen; k += blockDim.x) {
          dst_s[tail_base + k] = ld_global_cv_u16(&last_out_tail[k]);
        }
      }
    } else {
      // Unaligned scalar RS+AG fallback (single-launch, fixed slice offsets).
      uint16_t* self_in_s = reinterpret_cast<uint16_t*>(tbl->stage_in[slot][self]);
      __half* self_out_h = reinterpret_cast<__half*>(tbl->stage_out[slot][self]);
      const uint16_t* src_s = reinterpret_cast<const uint16_t*>(c_send);
      for (int s = 0; s < W; ++s) {
        const size_t sb = (chunk * static_cast<size_t>(s)) / static_cast<size_t>(W);
        const size_t se = (chunk * static_cast<size_t>(s + 1)) / static_cast<size_t>(W);
        const size_t s_base = static_cast<size_t>(s) * kMaxSliceScalar;
        for (size_t k = tid; k < se - sb; k += stride) self_in_s[s_base + k] = src_s[sb + k];
      }
      p2p_block_barrier<WORLD_SIZE>(tbl->ready_flags[slot], self, world_size, cur_gen);
      const size_t my_sb = (chunk * static_cast<size_t>(self)) / static_cast<size_t>(W);
      const size_t my_se = (chunk * static_cast<size_t>(self + 1)) / static_cast<size_t>(W);
      const size_t my_base = static_cast<size_t>(self) * kMaxSliceScalar;
      for (size_t k = tid; k < my_se - my_sb; k += stride) {
        float acc = 0.0f;
        for (int p = 0; p < W; ++p) {
          const uint16_t* p_ptr = reinterpret_cast<const uint16_t*>(tbl->stage_in[slot][p]);
          const uint16_t raw = (p == self) ? p_ptr[my_base + k] : ld_global_cv_u16(&p_ptr[my_base + k]);
          acc += __half2float(u16_to_half(raw));
        }
        const __half res = __float2half_rn(acc);
        c_recv[my_sb + k] = res;
        self_out_h[k] = res;
      }
      p2p_block_barrier<WORLD_SIZE>(tbl->gather_flags[slot], self, world_size, cur_gen);
      uint16_t* dst_s = reinterpret_cast<uint16_t*>(c_recv);
      for (int step = 1; step < W; ++step) {
        const int p = (self + step < W) ? (self + step) : (self + step - W);
        const size_t sb = (chunk * static_cast<size_t>(p)) / static_cast<size_t>(W);
        const size_t se = (chunk * static_cast<size_t>(p + 1)) / static_cast<size_t>(W);
        const uint16_t* peer_out_s = reinterpret_cast<const uint16_t*>(tbl->stage_out[slot][p]);
        for (size_t k = tid; k < se - sb; k += stride) dst_s[sb + k] = ld_global_cv_u16(&peer_out_s[k]);
      }
    }
  }

  p2p_commit_generation(tbl, cur_gen - 1u);
}

// ---- Kernel 5: Single-Launch Multi-Chunk RS + AG P2P AllReduce FP32 ----

template <int WORLD_SIZE, bool VEC16>
__global__ __launch_bounds__(256, (WORLD_SIZE == 2 || WORLD_SIZE == 4) ? 4 : 2)
void p2p_allreduce_rs_ag_fp32_kernel(
    const P2PDevTable* __restrict__ tbl, const float* __restrict__ send_buf,
    float* __restrict__ recv_buf, size_t count, int self, int world_size) {
  const int W = (WORLD_SIZE > 0) ? WORLD_SIZE : world_size;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

  const size_t kMaxSliceVec =
      ((kStageSlotBytes / sizeof(uint4)) - 2u) / static_cast<size_t>(W);
  const size_t kMaxSliceScalar =
      (kStageSlotBytes / sizeof(float)) / static_cast<size_t>(W);
  const size_t kMaxChunk = VEC16 ? (kMaxSliceVec * static_cast<size_t>(W) * 4u)
                                 : (kMaxSliceScalar * static_cast<size_t>(W));

  uint32_t cur_gen = ld_global_cv_u32(tbl->local_gen) + 1u;

  for (size_t offset = 0; offset < count; offset += kMaxChunk, ++cur_gen) {
    const uint32_t slot = cur_gen & 1u;
    const size_t chunk =
        (count - offset < kMaxChunk) ? (count - offset) : kMaxChunk;
    const float* c_send = send_buf + offset;
    float* c_recv = recv_buf + offset;

    if constexpr (VEC16) {
      const size_t vec_count = chunk >> 2;
      const uint4* src_v = reinterpret_cast<const uint4*>(c_send);
      uint4* dst_v = reinterpret_cast<uint4*>(c_recv);

      p2p_rs_ag_push_slices_v4<WORLD_SIZE>(tbl->stage_in[slot], src_v,
                                           vec_count, kMaxSliceVec, self, W,
                                           tid, stride);
      const size_t tail_base = vec_count << 2;
      if (blockIdx.x == 0 && tail_base < chunk) {
        float* self_in_tail = reinterpret_cast<float*>(
            reinterpret_cast<uint8_t*>(tbl->stage_in[slot][self]) +
            (kStageSlotBytes - 32u));
        const size_t tlen = chunk - tail_base;
        for (size_t k = threadIdx.x; k < tlen; k += blockDim.x) {
          self_in_tail[k] = c_send[tail_base + k];
        }
      }

      p2p_block_barrier<WORLD_SIZE>(tbl->ready_flags[slot], self, world_size,
                                    cur_gen);

      const uint4* my_in_v =
          reinterpret_cast<const uint4*>(tbl->stage_in[slot][self]);
      const size_t my_sb =
          (vec_count * static_cast<size_t>(self)) / static_cast<size_t>(W);
      const size_t my_se =
          (vec_count * static_cast<size_t>(self + 1)) / static_cast<size_t>(W);
      const size_t my_slen = my_se - my_sb;
      for (size_t k = tid; k < my_slen; k += stride) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll 1
        for (int p = 0; p < W; ++p) {
          const uint4 v =
              (p == self)
                  ? src_v[my_sb + k]
                  : ld_global_cv_v4_u32(
                        &my_in_v[static_cast<size_t>(p) * kMaxSliceVec + k]);
          a0 += __uint_as_float(v.x);
          a1 += __uint_as_float(v.y);
          a2 += __uint_as_float(v.z);
          a3 += __uint_as_float(v.w);
        }
        const uint4 out_v =
            make_uint4(__float_as_uint(a0), __float_as_uint(a1),
                       __float_as_uint(a2), __float_as_uint(a3));
        dst_v[my_sb + k] = out_v;
        p2p_rs_ag_push_out_v4<WORLD_SIZE>(tbl->stage_out[slot], k, out_v,
                                          kMaxSliceVec, self, W);
      }
      if (self == W - 1 && blockIdx.x == 0 && tail_base < chunk) {
        float* self_out_tail = reinterpret_cast<float*>(
            reinterpret_cast<uint8_t*>(tbl->stage_out[slot][self]) +
            (kStageSlotBytes - 32u));
        const size_t tlen = chunk - tail_base;
        for (size_t k = threadIdx.x; k < tlen; k += blockDim.x) {
          float acc = 0.0f;
          for (int p = 0; p < W; ++p) {
            const uint32_t* p_tail = reinterpret_cast<const uint32_t*>(
                reinterpret_cast<const uint8_t*>(tbl->stage_in[slot][p]) +
                (kStageSlotBytes - 32u));
            const uint32_t raw =
                (p == self) ? p_tail[k] : ld_global_cv_u32(&p_tail[k]);
            acc += __uint_as_float(raw);
          }
          c_recv[tail_base + k] = acc;
          self_out_tail[k] = acc;
        }
      }

      p2p_block_barrier<WORLD_SIZE>(tbl->gather_flags[slot], self, world_size,
                                    cur_gen);

      const uint4* my_out_v =
          reinterpret_cast<const uint4*>(tbl->stage_out[slot][self]);
      p2p_rs_ag_gather_slices_v4<WORLD_SIZE>(my_out_v, dst_v, vec_count,
                                             kMaxSliceVec, self, W, tid, stride);
      if (self != W - 1 && blockIdx.x == 0 && tail_base < chunk) {
        const uint32_t* last_out_tail = reinterpret_cast<const uint32_t*>(
            reinterpret_cast<const uint8_t*>(tbl->stage_out[slot][W - 1]) +
            (kStageSlotBytes - 32u));
        uint32_t* dst_u = reinterpret_cast<uint32_t*>(c_recv);
        const size_t tlen = chunk - tail_base;
        for (size_t k = threadIdx.x; k < tlen; k += blockDim.x) {
          dst_u[tail_base + k] = ld_global_cv_u32(&last_out_tail[k]);
        }
      }
    } else {
      float* self_in_s = reinterpret_cast<float*>(tbl->stage_in[slot][self]);
      float* self_out_s = reinterpret_cast<float*>(tbl->stage_out[slot][self]);
      for (int s = 0; s < W; ++s) {
        const size_t sb =
            (chunk * static_cast<size_t>(s)) / static_cast<size_t>(W);
        const size_t se =
            (chunk * static_cast<size_t>(s + 1)) / static_cast<size_t>(W);
        const size_t slen = se - sb;
        const size_t s_base = static_cast<size_t>(s) * kMaxSliceScalar;
        for (size_t k = tid; k < slen; k += stride) {
          self_in_s[s_base + k] = c_send[sb + k];
        }
      }

      p2p_block_barrier<WORLD_SIZE>(tbl->ready_flags[slot], self, world_size,
                                    cur_gen);

      const size_t my_sb =
          (chunk * static_cast<size_t>(self)) / static_cast<size_t>(W);
      const size_t my_se =
          (chunk * static_cast<size_t>(self + 1)) / static_cast<size_t>(W);
      const size_t my_slen = my_se - my_sb;
      const size_t my_base = static_cast<size_t>(self) * kMaxSliceScalar;
      for (size_t k = tid; k < my_slen; k += stride) {
        float acc = 0.0f;
        for (int p = 0; p < W; ++p) {
          const uint32_t* p_ptr =
              reinterpret_cast<const uint32_t*>(tbl->stage_in[slot][p]);
          const uint32_t raw = (p == self)
                                   ? p_ptr[my_base + k]
                                   : ld_global_cv_u32(&p_ptr[my_base + k]);
          acc += __uint_as_float(raw);
        }
        c_recv[my_sb + k] = acc;
        self_out_s[k] = acc;
      }

      p2p_block_barrier<WORLD_SIZE>(tbl->gather_flags[slot], self, world_size,
                                    cur_gen);

      uint32_t* dst_u = reinterpret_cast<uint32_t*>(c_recv);
      for (int step = 1; step < W; ++step) {
        const int p = (self + step < W) ? (self + step) : (self + step - W);
        const size_t sb =
            (chunk * static_cast<size_t>(p)) / static_cast<size_t>(W);
        const size_t se =
            (chunk * static_cast<size_t>(p + 1)) / static_cast<size_t>(W);
        const size_t slen = se - sb;
        const uint32_t* peer_out_u =
            reinterpret_cast<const uint32_t*>(tbl->stage_out[slot][p]);
        for (size_t k = tid; k < slen; k += stride) {
          dst_u[sb + k] = ld_global_cv_u32(&peer_out_u[k]);
        }
      }
    }
  }

  p2p_commit_generation(tbl, cur_gen - 1u);
}

// ---- Kernel 5b: Host-Free On-Device NVLink P2P AllGather (1-RTT LL + Push Chunked) ----

template <int W>
__global__ __launch_bounds__(128, 4) void p2p_allgather_ll_kernel(
    const P2PDevTable* __restrict__ tbl, const uint8_t* __restrict__ send_buf,
    uint8_t* __restrict__ recv_buf, size_t slice_bytes, int self) {
  static_assert(W == 2 || W == 4);
  uint32_t* ag_ptr = &tbl->pair_flags[1][self][64 + blockIdx.x];
  uint32_t gen = ld_global_cv_u32(ag_ptr);
  gen = (gen == 0xFFFFFFFFu) ? 1u : (gen + 1u);
  const size_t tid = static_cast<size_t>(blockIdx.x) * 128u + threadIdx.x;
  constexpr size_t stride = static_cast<size_t>(kAgLlBlocks) * 128u;
  const size_t n8 = slice_bytes >> 3;
  const bool src_a8 = ((reinterpret_cast<uintptr_t>(send_buf) & 7u) == 0u);
  const bool recv_a8 = ((reinterpret_cast<uintptr_t>(recv_buf) & 7u) == 0u);
  uint8_t* self_dst = recv_buf + static_cast<size_t>(self) * slice_bytes;
  const uint32_t slot = gen & 1u;
  const uint4* my_ag = reinterpret_cast<const uint4*>(
      static_cast<const uint8_t*>(tbl->pair_buf[slot][self]) + kAgLlOff);
  for (size_t i = tid; i < n8; i += stride) {
    const uint2 d = p2p_ld_u2(send_buf, i, src_a8);
    if (self_dst != send_buf) p2p_st_u2(self_dst, i, d, recv_a8);
    const uint4 pkt = make_uint4(d.x, gen, d.y, gen);
#pragma unroll
    for (int step = 1; step < W; ++step) {
      const int p = (self + step < W) ? (self + step) : (self + step - W);
      uint4* pb = reinterpret_cast<uint4*>(
          static_cast<uint8_t*>(tbl->pair_buf[slot][p]) + kAgLlOff);
      st_volatile_v4_u32(pb + static_cast<size_t>(self) * kAgLlChanU4 + i, pkt);
    }
  }
  if (static_cast<size_t>(blockIdx.x) * 128u >= n8 && threadIdx.x == 0) {
    const uint4 spkt = make_uint4(0u, gen, 0u, gen);
    const size_t sb = 4u * kAgLlChanU4 + static_cast<size_t>(blockIdx.x) * 128u;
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
      p2p_st_u2(recv_buf + static_cast<size_t>(p) * slice_bytes, i,
                p2p_ll_poll(my_ag + static_cast<size_t>(p) * kAgLlChanU4 + i, gen),
                recv_a8);
    }
  }
  if (threadIdx.x == 0) *ag_ptr = gen;
}

template <int WORLD_SIZE>
__global__ __launch_bounds__(256, 4) void p2p_allgather_oneshot_kernel(
    const P2PDevTable* __restrict__ tbl, const uint8_t* __restrict__ send_buf,
    uint8_t* __restrict__ recv_buf, size_t slice_bytes, int self, int world_size) {
  uint32_t cur_gen = ld_global_cv_u32(tbl->local_gen) + 1u;
  const int W = (WORLD_SIZE > 0) ? WORLD_SIZE : world_size;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const bool src_a16 = ((reinterpret_cast<uintptr_t>(send_buf) & 15u) == 0u);
  const bool recv_a16 = ((reinterpret_cast<uintptr_t>(recv_buf) & 15u) == 0u);
  if (slice_bytes >= 16u && (slice_bytes & 15u) == 0u && src_a16 && recv_a16) {
    const size_t max_chunk =
        (kStageSlotBytes / static_cast<size_t>(W)) & ~size_t(15u);
    for (size_t off = 0; off < slice_bytes; off += max_chunk) {
      const size_t chunk = (slice_bytes - off > max_chunk) ? max_chunk
                                                           : (slice_bytes - off);
      const size_t n16 = chunk >> 4;
      const uint32_t slot = cur_gen & 1u;
      const uint4* src_v = reinterpret_cast<const uint4*>(send_buf + off);
      uint4* self_dst = reinterpret_cast<uint4*>(
          recv_buf + static_cast<size_t>(self) * slice_bytes + off);
      if constexpr (WORLD_SIZE == 4) {
        const int p1 = (self + 1) & 3, p2 = (self + 2) & 3, p3 = (self + 3) & 3;
        uint4* b1 = reinterpret_cast<uint4*>(tbl->stage_in[slot][p1]) + static_cast<size_t>(self) * n16;
        uint4* b2 = reinterpret_cast<uint4*>(tbl->stage_in[slot][p2]) + static_cast<size_t>(self) * n16;
        uint4* b3 = reinterpret_cast<uint4*>(tbl->stage_in[slot][p3]) + static_cast<size_t>(self) * n16;
        for (size_t i = tid; i < n16; i += stride) {
          const uint4 v = src_v[i];
          st_cg_v4_u32(b1 + i, v);
          st_cg_v4_u32(b2 + i, v);
          st_cg_v4_u32(b3 + i, v);
          if (self_dst != src_v) self_dst[i] = v;
        }
        p2p_block_barrier<WORLD_SIZE>(tbl->ready_flags[slot], self, world_size, cur_gen);
        const uint4* my_box = reinterpret_cast<const uint4*>(tbl->stage_in[slot][self]);
        const uint4* r1 = my_box + static_cast<size_t>(p1) * n16;
        const uint4* r2 = my_box + static_cast<size_t>(p2) * n16;
        const uint4* r3 = my_box + static_cast<size_t>(p3) * n16;
        uint4* d1 = reinterpret_cast<uint4*>(recv_buf + static_cast<size_t>(p1) * slice_bytes + off);
        uint4* d2 = reinterpret_cast<uint4*>(recv_buf + static_cast<size_t>(p2) * slice_bytes + off);
        uint4* d3 = reinterpret_cast<uint4*>(recv_buf + static_cast<size_t>(p3) * slice_bytes + off);
        for (size_t i = tid; i < n16; i += stride) {
          d1[i] = ld_global_cv_v4_u32(r1 + i);
          d2[i] = ld_global_cv_v4_u32(r2 + i);
          d3[i] = ld_global_cv_v4_u32(r3 + i);
        }
      } else {
        for (size_t i = tid; i < n16; i += stride) {
          const uint4 v = src_v[i];
          if (self_dst != src_v) self_dst[i] = v;
          for (int step = 1; step < W; ++step) {
            const int p = (self + step < W) ? (self + step) : (self + step - W);
            st_cg_v4_u32(reinterpret_cast<uint4*>(tbl->stage_in[slot][p]) +
                             static_cast<size_t>(self) * n16 + i,
                         v);
          }
        }
        p2p_block_barrier<WORLD_SIZE>(tbl->ready_flags[slot], self, world_size, cur_gen);
        const uint4* my_box = reinterpret_cast<const uint4*>(tbl->stage_in[slot][self]);
        for (int step = 1; step < W; ++step) {
          const int p = (self + step < W) ? (self + step) : (self + step - W);
          const size_t base_v = static_cast<size_t>(p) * n16;
          uint4* dst_p = reinterpret_cast<uint4*>(
              recv_buf + static_cast<size_t>(p) * slice_bytes + off);
          for (size_t i = tid; i < n16; i += stride)
            dst_p[i] = ld_global_cv_v4_u32(&my_box[base_v + i]);
        }
      }
      ++cur_gen;
    }
    p2p_commit_generation(tbl, cur_gen - 1u);
    return;
  }
  const uint32_t slot = cur_gen & 1u;
  uint8_t* self_stage = static_cast<uint8_t*>(tbl->stage_in[slot][self]);
  const size_t n16 = slice_bytes >> 4, tail_base = n16 << 4;
  if (n16 > 0 && src_a16) {
    uint4* stg_v = reinterpret_cast<uint4*>(self_stage);
    const uint4* src_v = reinterpret_cast<const uint4*>(send_buf);
    for (size_t i = tid; i < n16; i += stride) stg_v[i] = src_v[i];
    if (blockIdx.x == 0)
      for (size_t k = tail_base + threadIdx.x; k < slice_bytes; k += blockDim.x)
        self_stage[k] = send_buf[k];
  } else {
    for (size_t i = tid; i < slice_bytes; i += stride) self_stage[i] = send_buf[i];
  }
  p2p_block_barrier<WORLD_SIZE>(tbl->ready_flags[slot], self, world_size, cur_gen);
  for (int step = 0; step < W; ++step) {
    const int p = (self + step < W) ? (self + step) : (self + step - W);
    uint8_t* dst_b = recv_buf + static_cast<size_t>(p) * slice_bytes;
    const uint8_t* peer_b = static_cast<const uint8_t*>(tbl->stage_in[slot][p]);
    if (n16 > 0 && ((reinterpret_cast<uintptr_t>(dst_b) & 15u) == 0u)) {
      const uint4* peer_v = reinterpret_cast<const uint4*>(peer_b);
      uint4* dst_v = reinterpret_cast<uint4*>(dst_b);
      for (size_t i = tid; i < n16; i += stride)
        dst_v[i] = (p == self) ? peer_v[i] : ld_global_cv_v4_u32(&peer_v[i]);
      if (blockIdx.x == 0)
        for (size_t k = tail_base + threadIdx.x; k < slice_bytes; k += blockDim.x)
          dst_b[k] = (p == self) ? peer_b[k] : ld_global_cv_u8(&peer_b[k]);
    } else {
      for (size_t i = tid; i < slice_bytes; i += stride)
        dst_b[i] = (p == self) ? peer_b[i] : ld_global_cv_u8(&peer_b[i]);
    }
  }
  p2p_commit_generation(tbl, cur_gen);
}


// ---- Kernel 8: Non-P2P Fallback Local Reduction Kernels (zero lmem) ----

__global__ void local_reduce_sum_fp16_kernel(const __half* __restrict__ stacked,
                                             __half* __restrict__ dst,
                                             size_t count, int world_size) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = idx; i < count; i += stride) {
    float acc = 0.0f;
    for (int r = 0; r < world_size; ++r) {
      acc += __half2float(stacked[static_cast<size_t>(r) * count + i]);
    }
    dst[i] = __float2half_rn(acc);
  }
}

__global__ void local_reduce_sum_fp32_kernel(const float* __restrict__ stacked,
                                             float* __restrict__ dst,
                                             size_t count, int world_size) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = idx; i < count; i += stride) {
    float acc = 0.0f;
    for (int r = 0; r < world_size; ++r) {
      acc += stacked[static_cast<size_t>(r) * count + i];
    }
    dst[i] = acc;
  }
}


#define ONECAT_P2P_DISPATCH_W(KERNEL_PREFIX, VEC16_ARG, B, T, ST, ...)        \
  switch (world_size) {                                                       \
    case 2: KERNEL_PREFIX<2, VEC16_ARG><<<B, T, 0, ST>>>(__VA_ARGS__, 2); break; \
    case 4: KERNEL_PREFIX<4, VEC16_ARG><<<B, T, 0, ST>>>(__VA_ARGS__, 4); break; \
    case 8: KERNEL_PREFIX<8, VEC16_ARG><<<B, T, 0, ST>>>(__VA_ARGS__, 8); break; \
    default: KERNEL_PREFIX<0, VEC16_ARG><<<B, T, 0, ST>>>(__VA_ARGS__, world_size); break; \
  }

template <bool VEC16>
void dispatch_oneshot_fp16(int world_size, int blocks, cudaStream_t stream,
                           const P2PDevTable* tbl, const __half* send_buf,
                           __half* recv_buf, size_t count, int self) {
  ONECAT_P2P_DISPATCH_W(p2p_allreduce_oneshot_fp16_kernel, VEC16, blocks,
                        kThreadsPerBlock, stream, tbl, send_buf, recv_buf,
                        count, self);
}

template <bool VEC16>
void dispatch_oneshot_fp32(int world_size, int blocks, cudaStream_t stream,
                           const P2PDevTable* tbl, const float* send_buf,
                           float* recv_buf, size_t count, int self) {
  ONECAT_P2P_DISPATCH_W(p2p_allreduce_oneshot_fp32_kernel, VEC16, blocks,
                        kThreadsPerBlock, stream, tbl, send_buf, recv_buf,
                        count, self);
}

template <bool VEC16>
void dispatch_rs_ag_fp16(int world_size, int blocks, cudaStream_t stream,
                         const P2PDevTable* tbl, const __half* send_buf,
                         __half* recv_buf, size_t count, int self) {
  ONECAT_P2P_DISPATCH_W(p2p_allreduce_rs_ag_fp16_kernel, VEC16, blocks,
                        kThreadsPerBlock, stream, tbl, send_buf, recv_buf,
                        count, self);
}

template <bool VEC16>
void dispatch_rs_ag_fp32(int world_size, int blocks, cudaStream_t stream,
                         const P2PDevTable* tbl, const float* send_buf,
                         float* recv_buf, size_t count, int self) {
  ONECAT_P2P_DISPATCH_W(p2p_allreduce_rs_ag_fp32_kernel, VEC16, blocks,
                        kThreadsPerBlock, stream, tbl, send_buf, recv_buf,
                        count, self);
}

#undef ONECAT_P2P_DISPATCH_W

void dispatch_allgather_oneshot(int world_size, int blocks, int threads,
                                cudaStream_t stream, const P2PDevTable* tbl,
                                const uint8_t* send_buf, uint8_t* recv_buf,
                                size_t slice_bytes, int self) {
  switch (world_size) {
    case 2: p2p_allgather_oneshot_kernel<2><<<blocks, threads, 0, stream>>>(tbl, send_buf, recv_buf, slice_bytes, self, 2); break;
    case 4: p2p_allgather_oneshot_kernel<4><<<blocks, threads, 0, stream>>>(tbl, send_buf, recv_buf, slice_bytes, self, 4); break;
    case 8: p2p_allgather_oneshot_kernel<8><<<blocks, threads, 0, stream>>>(tbl, send_buf, recv_buf, slice_bytes, self, 8); break;
    default: p2p_allgather_oneshot_kernel<0><<<blocks, threads, 0, stream>>>(tbl, send_buf, recv_buf, slice_bytes, self, world_size); break;
  }
}

OnecatStatus p2p_all_reduce_non_p2p_fallback(OnecatComm comm,
                                             const void* send_buf,
                                             void* recv_buf, size_t count,
                                             OnecatDtype dtype,
                                             OnecatStream stream) {
  auto& g = *comm->p2p_group;
  const int32_t self = comm->rank;
  const int32_t W = g.world_size;
  const size_t elem_bytes = dtype_element_bytes(dtype);
  const size_t total_bytes = count * elem_bytes;
  const size_t stacked_bytes = total_bytes * static_cast<size_t>(W);
  cudaStream_t cu_stream = detail::unwrap_stream(stream);

  detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);

  if (g.fallback_stage_bytes[self] < stacked_bytes) {
    if (g.fallback_stage[self] != nullptr) {
      (void)cudaFree(g.fallback_stage[self]);
      g.fallback_stage[self] = nullptr;
      g.fallback_stage_bytes[self] = 0;
    }
    ONECAT_CUDA_CHECK(cudaMalloc(&g.fallback_stage[self], stacked_bytes));
    g.fallback_stage_bytes[self] = stacked_bytes;
  }

  const uint64_t gen0 = g.fallback_barrier.arrive_and_wait(W);
  const int ev_slot = static_cast<int>(gen0 & 1u);

  g.fallback_src_ptrs[self] = send_buf;
  ONECAT_CUDA_CHECK(
      cudaEventRecord(g.fallback_ready_ev[ev_slot][self], cu_stream));
  (void)g.fallback_barrier.arrive_and_wait(W);

  uint8_t* dst_stack = static_cast<uint8_t*>(g.fallback_stage[self]);
  for (int32_t p = 0; p < W; ++p) {
    uint8_t* slot_dst = dst_stack + static_cast<size_t>(p) * total_bytes;
    if (p == self) {
      ONECAT_CUDA_CHECK(cudaMemcpyAsync(slot_dst, send_buf, total_bytes,
                                        cudaMemcpyDeviceToDevice, cu_stream));
    } else {
      ONECAT_CUDA_CHECK(
          cudaStreamWaitEvent(cu_stream, g.fallback_ready_ev[ev_slot][p], 0));
      ONECAT_CUDA_CHECK(
          cudaMemcpyPeerAsync(slot_dst, comm->device_id, g.fallback_src_ptrs[p],
                              g.device_ids[p], total_bytes, cu_stream));
    }
  }
  ONECAT_CUDA_CHECK(
      cudaEventRecord(g.fallback_done_ev[ev_slot][self], cu_stream));
  (void)g.fallback_barrier.arrive_and_wait(W);

  for (int32_t p = 0; p < W; ++p) {
    if (p != self) {
      ONECAT_CUDA_CHECK(
          cudaStreamWaitEvent(cu_stream, g.fallback_done_ev[ev_slot][p], 0));
    }
  }

  const int32_t blocks = choose_ar_blocks(count, 4);
  if (dtype == ONECAT_DTYPE_FP16) {
    local_reduce_sum_fp16_kernel<<<blocks, kThreadsPerBlock, 0, cu_stream>>>(
        static_cast<const __half*>(g.fallback_stage[self]),
        static_cast<__half*>(recv_buf), count, W);
  } else {
    local_reduce_sum_fp32_kernel<<<blocks, kThreadsPerBlock, 0, cu_stream>>>(
        static_cast<const float*>(g.fallback_stage[self]),
        static_cast<float*>(recv_buf), count, W);
  }
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

}  // namespace

OnecatStatus p2p_all_reduce(OnecatComm comm, const void* send_buf,
                            void* recv_buf, size_t count, OnecatDtype dtype,
                            OnecatStream stream) {
  if (count == 0) {
    return ONECAT_OK;
  }
  if (dtype != ONECAT_DTYPE_FP16 && dtype != ONECAT_DTYPE_FP32) {
    detail::set_last_error(
        "onecat_comm_all_reduce: unsupported dtype %d (only FP16/FP32)",
        static_cast<int>(dtype));
    return ONECAT_ERR_UNSUPPORTED;
  }

  auto& g = *comm->p2p_group;
  if (!g.all_p2p) {
    return p2p_all_reduce_non_p2p_fallback(comm, send_buf, recv_buf, count,
                                           dtype, stream);
  }

  detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);

  cudaStream_t cu_stream = detail::unwrap_stream(stream);
  const P2PDevTable* tbl = g.dev_tables[comm->rank];
  const int self = comm->rank;
  const int W = g.world_size;

  const bool ptrs_vec16 = (((reinterpret_cast<uintptr_t>(send_buf) |
                             reinterpret_cast<uintptr_t>(recv_buf)) &
                            15u) == 0u);
  const size_t total_bytes =
      count * ((dtype == ONECAT_DTYPE_FP16) ? sizeof(__half) : sizeof(float));

  // 1-RTT zero-barrier sentinel-push LL AllReduce for small/medium TP2/TP4
  // tensors (<= 256 KiB, 16B aligned): cuts NVLink latency in half on all
  // decode/verify FP16 & FP32 AllReduces with zero __threadfence_system().
  if ((W == 2 || W == 4) && ptrs_vec16 && total_bytes <= kLlArMaxBytes &&
      (total_bytes & 15u) == 0u) {
    const int npack = static_cast<int>(total_bytes >> 4);
    const uint4* in_v = static_cast<const uint4*>(send_buf);
    uint4* out_v = static_cast<uint4*>(recv_buf);
    if (W == 4) {
      if (dtype == ONECAT_DTYPE_FP16) {
        p2p_ll_allreduce_kernel<4, true>
            <<<kLlArBlocks, kLlArThreads, 0, cu_stream>>>(tbl, in_v, out_v,
                                                          npack, self);
      } else {
        p2p_ll_allreduce_kernel<4, false>
            <<<kLlArBlocks, kLlArThreads, 0, cu_stream>>>(tbl, in_v, out_v,
                                                          npack, self);
      }
    } else {
      if (dtype == ONECAT_DTYPE_FP16) {
        p2p_ll_allreduce_kernel<2, true>
            <<<kLlArBlocks, kLlArThreads, 0, cu_stream>>>(tbl, in_v, out_v,
                                                          npack, self);
      } else {
        p2p_ll_allreduce_kernel<2, false>
            <<<kLlArBlocks, kLlArThreads, 0, cu_stream>>>(tbl, in_v, out_v,
                                                          npack, self);
      }
    }
    ONECAT_CUDA_CHECK(cudaGetLastError());
    return ONECAT_OK;
  }

  if (count <= kOneShotMaxElems) {
    if (dtype == ONECAT_DTYPE_FP16) {
      const int blocks = choose_ar_blocks(count, ptrs_vec16 ? 8 : 1);
      if (ptrs_vec16) {
        dispatch_oneshot_fp16<true>(
            W, blocks, cu_stream, tbl, static_cast<const __half*>(send_buf),
            static_cast<__half*>(recv_buf), count, self);
      } else {
        dispatch_oneshot_fp16<false>(
            W, blocks, cu_stream, tbl, static_cast<const __half*>(send_buf),
            static_cast<__half*>(recv_buf), count, self);
      }
    } else {
      const int blocks = choose_ar_blocks(count, ptrs_vec16 ? 4 : 1);
      if (ptrs_vec16) {
        dispatch_oneshot_fp32<true>(W, blocks, cu_stream, tbl,
                                    static_cast<const float*>(send_buf),
                                    static_cast<float*>(recv_buf), count, self);
      } else {
        dispatch_oneshot_fp32<false>(
            W, blocks, cu_stream, tbl, static_cast<const float*>(send_buf),
            static_cast<float*>(recv_buf), count, self);
      }
    }
    ONECAT_CUDA_CHECK(cudaGetLastError());
    return ONECAT_OK;
  }

  // Single-launch multi-chunk P2P Reduce-Scatter + All-Gather for large tensors
  // (count > kOneShotMaxElems): handles arbitrary sizes (100M+ elems) in ONE
  // kernel launch with 16 MiB double-buffered slots and zero host launch loop!
  if (dtype == ONECAT_DTYPE_FP16) {
    const size_t max_chunk = kStageSlotBytes / sizeof(__half);
    const size_t slice_elems =
        std::min<size_t>(count, max_chunk) / static_cast<size_t>(W);
    const int blocks = choose_ar_blocks(slice_elems, ptrs_vec16 ? 8 : 1);
    if (ptrs_vec16) {
      dispatch_rs_ag_fp16<true>(W, blocks, cu_stream, tbl,
                                static_cast<const __half*>(send_buf),
                                static_cast<__half*>(recv_buf), count, self);
    } else {
      dispatch_rs_ag_fp16<false>(W, blocks, cu_stream, tbl,
                                 static_cast<const __half*>(send_buf),
                                 static_cast<__half*>(recv_buf), count, self);
    }
  } else {
    const size_t max_chunk = kStageSlotBytes / sizeof(float);
    const size_t slice_elems =
        std::min<size_t>(count, max_chunk) / static_cast<size_t>(W);
    const int blocks = choose_ar_blocks(slice_elems, ptrs_vec16 ? 4 : 1);
    if (ptrs_vec16) {
      dispatch_rs_ag_fp32<true>(W, blocks, cu_stream, tbl,
                                static_cast<const float*>(send_buf),
                                static_cast<float*>(recv_buf), count, self);
    } else {
      dispatch_rs_ag_fp32<false>(W, blocks, cu_stream, tbl,
                                 static_cast<const float*>(send_buf),
                                 static_cast<float*>(recv_buf), count, self);
    }
  }
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

OnecatStatus p2p_all_gather(OnecatComm comm, const void* send_buf,
                            void* recv_buf, size_t send_count,
                            OnecatDtype dtype, OnecatStream stream) {
  if (send_count == 0) {
    return ONECAT_OK;
  }
  const size_t elem_bytes = dtype_element_bytes(dtype);
  if (elem_bytes == 0) {
    detail::set_last_error("onecat_comm_all_gather: unsupported dtype %d",
                           static_cast<int>(dtype));
    return ONECAT_ERR_UNSUPPORTED;
  }

  auto& g = *comm->p2p_group;
  const int32_t W = g.world_size;
  const int32_t self = comm->rank;
  const size_t slice_bytes = send_count * elem_bytes;
  cudaStream_t cu_stream = detail::unwrap_stream(stream);

  detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);

  const bool ptrs_a16 =
      (((reinterpret_cast<uintptr_t>(send_buf) |
         reinterpret_cast<uintptr_t>(recv_buf)) &
        15u) == 0u);
  if (g.all_p2p &&
      (slice_bytes <= kStageSlotBytes ||
       ((slice_bytes & 15u) == 0u && ptrs_a16))) {
    const P2PDevTable* tbl = g.dev_tables[self];
    const auto* sb = static_cast<const uint8_t*>(send_buf);
    auto* rb = static_cast<uint8_t*>(recv_buf);
    if ((W == 2 || W == 4) && slice_bytes >= 8u && (slice_bytes & 7u) == 0u &&
        (slice_bytes >> 3) <= kAgLlChanU4) {
      if (W == 4)
        p2p_allgather_ll_kernel<4>
            <<<kAgLlBlocks, 128, 0, cu_stream>>>(tbl, sb, rb, slice_bytes, self);
      else
        p2p_allgather_ll_kernel<2>
            <<<kAgLlBlocks, 128, 0, cu_stream>>>(tbl, sb, rb, slice_bytes, self);
      ONECAT_CUDA_CHECK(cudaGetLastError());
      return ONECAT_OK;
    }
    int blocks = (slice_bytes <= 4096u) ? 1 : choose_ar_blocks(slice_bytes, 16);
    int threads = (slice_bytes <= 128u)
                      ? 32
                      : ((slice_bytes <= 4096u) ? 128 : kThreadsPerBlock);
    dispatch_allgather_oneshot(W, blocks, threads, cu_stream, tbl, sb, rb,
                               slice_bytes, self);
    ONECAT_CUDA_CHECK(cudaGetLastError());
    return ONECAT_OK;
  }
  const int ev_slot = static_cast<int>(g.gather_barrier.arrive_and_wait(W) & 1u);
  g.gather_send_ptrs[self] = send_buf;
  ONECAT_CUDA_CHECK(cudaEventRecord(g.gather_ready_ev[ev_slot][self], cu_stream));
  (void)g.gather_barrier.arrive_and_wait(W);
  uint8_t* dst_base = static_cast<uint8_t*>(recv_buf);
  for (int32_t p = 0; p < W; ++p) {
    uint8_t* dst_slice = dst_base + static_cast<size_t>(p) * slice_bytes;
    if (p == self) {
      if (dst_slice != send_buf)
        ONECAT_CUDA_CHECK(cudaMemcpyAsync(dst_slice, send_buf, slice_bytes, cudaMemcpyDeviceToDevice, cu_stream));
    } else {
      ONECAT_CUDA_CHECK(cudaStreamWaitEvent(cu_stream, g.gather_ready_ev[ev_slot][p], 0));
      ONECAT_CUDA_CHECK(cudaMemcpyPeerAsync(dst_slice, comm->device_id, g.gather_send_ptrs[p],
                                            g.device_ids[p], slice_bytes, cu_stream));
    }
  }
  ONECAT_CUDA_CHECK(cudaEventRecord(g.gather_done_ev[ev_slot][self], cu_stream));
  (void)g.gather_barrier.arrive_and_wait(W);
  for (int32_t p = 0; p < W; ++p)
    if (p != self) ONECAT_CUDA_CHECK(cudaStreamWaitEvent(cu_stream, g.gather_done_ev[ev_slot][p], 0));
  return ONECAT_OK;
}

// ---- Kernel 5c: 1-RTT Zero-Fence LL + 32-CTA Pipelined 1-Hop NVLink P2P Pair Exchange ----
__device__ __forceinline__ void p2p_pair_barrier(
    const P2PDevTable* __restrict__ tbl, uint32_t slot, int self, int peer, uint32_t gen) {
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
  if (g.all_p2p) {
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

void preload_comm_allreduce_module(int world_size) {
  cudaFuncAttributes attr{};
  (void)cudaFuncGetAttributes(&attr, p2p_pair_exchange_kernel);
  (void)cudaFuncGetAttributes(&attr, p2p_pair_exchange_bulk_kernel);
  auto touch = [&]<int W>() {
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_oneshot_fp16_kernel<W, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_oneshot_fp16_kernel<W, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_oneshot_fp32_kernel<W, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_oneshot_fp32_kernel<W, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_rs_ag_fp16_kernel<W, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_rs_ag_fp16_kernel<W, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_rs_ag_fp32_kernel<W, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_rs_ag_fp32_kernel<W, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allgather_oneshot_kernel<W>);
  };
  if (world_size == 2) {
    touch.template operator()<2>();
    (void)cudaFuncGetAttributes(&attr, p2p_ll_allreduce_kernel<2, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_ll_allreduce_kernel<2, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allgather_ll_kernel<2>);
  } else if (world_size == 4) {
    touch.template operator()<4>();
    (void)cudaFuncGetAttributes(&attr, p2p_ll_allreduce_kernel<4, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_ll_allreduce_kernel<4, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allgather_ll_kernel<4>);
  } else if (world_size == 8) {
    touch.template operator()<8>();
  } else {
    touch.template operator()<0>();
  }
}

}  // namespace onecat::comm
