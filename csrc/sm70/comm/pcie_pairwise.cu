// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L1 Congestion-Free PCIe Switch Pairwise Butterfly P2P
// Collectives (TP=4, >256 KiB payloads).
//
// On PCIe Switch 4xV100 servers (e.g. PEX8747, 1x PCIe Gen3 x16 uplink per GPU),
// simultaneous 3-peer fanout causes 3-to-1 switch ingress contention (~5-6 GB/s).
// Scheduling every bulk transfer strictly 1-to-1 pairwise ((0<->1, 2<->3) then
// (0<->2, 1<->3)) eliminates switch contention while achieving the optimal 1.5xN
// Rabenseifner Butterfly AllReduce, 3xS AllGather, and 2-step Binary-Tree Broadcast
// in a single CUDA-Graph-capturable, Green-Context-safe (<=16 CTAs) kernel launch.
// SILICON HYGIENE: Zero local-memory spill (lmem == 0), <= 64 regs, 100% AOT sm_70.
#include "comm/nvlink_comm_common.cuh"

namespace onecat::comm {

namespace {

constexpr int32_t kPciePairwiseMaxBlocks = 16;

// 4-step Rabenseifner Butterfly AllReduce (W=4, strictly 1-to-1 peer per step).
// Total data sent per rank = 0.5N + 0.25N + 0.25N + 0.5N = 1.5N (exact optimum).
// Double-buffered across `stage_in[0/1]` via monotonic `cur_gen`:
//   Step 1 (g1, s1): push other half to p1 = self^1 -> barrier -> local sum -> stage_out[s1][self]
//   Step 2 (g2, s2): push peer quarter to p2 = self^2 -> barrier -> local sum -> recv_buf[my_q] & stage_out[s2][self]
//   Step 3 (g3, s1): push my_q to p2 = self^2 -> barrier -> copy to recv_buf[peer2_q]
//   Step 4 (g4, s2): push my_half (2*q) to p1 = self^1 -> barrier -> copy to recv_buf[other_half]
// Next chunk/call starts at g1' = g4 + 1 -> s1' = s2 ^ 1, strictly disjoint from Step 4's read slot!
template <bool HALF>
__global__ __launch_bounds__(kThreadsPerBlock, 4) void pcie_pairwise_allreduce_tp4_kernel(
    const P2PDevTable* __restrict__ tbl, const uint4* __restrict__ send_v,
    uint4* __restrict__ recv_v, size_t total_u4, int self) {
  uint32_t cur_gen = ld_global_cv_u32(tbl->local_gen) + 1u;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const int p1 = self ^ 1;
  const int p2 = self ^ 2;
  const int h_keep = self & 1;         // 0 -> [0..2q), 1 -> [2q..4q)
  const int h_send = h_keep ^ 1;
  const int q_keep = (self >> 1) & 1;  // 0 -> first quarter of kept half, 1 -> second
  const int q_send = q_keep ^ 1;
  const int my_q = (h_keep << 1) | q_keep;
  const int peer2_q = my_q ^ 1;

  // Each chunk fits 2 quarters (half) in stage_in[slot] (16 MiB -> 1M uint4),
  // so max full chunk is 32 MiB = 2M uint4; cap at kStageSlotBytes (1M uint4)
  // so stage_out[s1][self] also easily holds the kept half (<= 8 MiB).
  constexpr size_t kMaxChunkU4 = (kStageSlotBytes >> 4) & ~size_t(3u);

  for (size_t off = 0; off < total_u4; off += kMaxChunkU4) {
    const size_t rem = total_u4 - off;
    const size_t chunk_u4 = (rem > kMaxChunkU4) ? kMaxChunkU4 : rem;
    const size_t q_u4 = chunk_u4 >> 2;
    const size_t h_u4 = q_u4 << 1;
    const uint4* c_send = send_v + off;
    uint4* c_recv = recv_v + off;

    // --- Step 1 (RS round 1, pairwise self <-> self^1) ---
    const uint32_t s1 = cur_gen & 1u;
    uint4* p1_in = reinterpret_cast<uint4*>(tbl->stage_in[s1][p1]);
    const uint4* send_half = c_send + static_cast<size_t>(h_send) * h_u4;
    for (size_t i = tid; i < h_u4; i += stride) {
      st_cg_v4_u32(&p1_in[i], send_half[i]);
    }
    p2p_block_barrier<4>(tbl->ready_flags[s1], self, 4, cur_gen);

    const uint4* my_in1 = reinterpret_cast<const uint4*>(tbl->stage_in[s1][self]);
    const uint4* keep_half = c_send + static_cast<size_t>(h_keep) * h_u4;
    uint4* local_h = reinterpret_cast<uint4*>(tbl->stage_out[s1][self]);
    for (size_t i = tid; i < h_u4; i += stride) {
      local_h[i] = ll_ar_sum2<HALF>(keep_half[i], ld_global_cv_v4_u32(&my_in1[i]));
    }
    ++cur_gen;

    // --- Step 2 (RS round 2, pairwise self <-> self^2) ---
    const uint32_t s2 = cur_gen & 1u;
    uint4* p2_in = reinterpret_cast<uint4*>(tbl->stage_in[s2][p2]);
    const uint4* local_q_send = local_h + static_cast<size_t>(q_send) * q_u4;
    for (size_t i = tid; i < q_u4; i += stride) {
      st_cg_v4_u32(&p2_in[i], local_q_send[i]);
    }
    p2p_block_barrier<4>(tbl->ready_flags[s2], self, 4, cur_gen);

    const uint4* my_in2 = reinterpret_cast<const uint4*>(tbl->stage_in[s2][self]);
    const uint4* local_q_keep = local_h + static_cast<size_t>(q_keep) * q_u4;
    uint4* local_q_final = reinterpret_cast<uint4*>(tbl->stage_out[s2][self]);
    uint4* dst_my_q = c_recv + static_cast<size_t>(my_q) * q_u4;
    for (size_t i = tid; i < q_u4; i += stride) {
      const uint4 v =
          ll_ar_sum2<HALF>(local_q_keep[i], ld_global_cv_v4_u32(&my_in2[i]));
      local_q_final[i] = v;
      dst_my_q[i] = v;
    }
    ++cur_gen;

    // --- Step 3 (AG round 1, pairwise self <-> self^2) ---
    const uint32_t s3 = cur_gen & 1u;  // == s1 (retired before Step 2 barrier)
    uint4* p2_ag = reinterpret_cast<uint4*>(tbl->stage_in[s3][p2]);
    for (size_t i = tid; i < q_u4; i += stride) {
      st_cg_v4_u32(&p2_ag[i], local_q_final[i]);
    }
    p2p_block_barrier<4>(tbl->ready_flags[s3], self, 4, cur_gen);

    const uint4* my_ag1 = reinterpret_cast<const uint4*>(tbl->stage_in[s3][self]);
    uint4* dst_peer2_q = c_recv + static_cast<size_t>(peer2_q) * q_u4;
    for (size_t i = tid; i < q_u4; i += stride) {
      dst_peer2_q[i] = ld_global_cv_v4_u32(&my_ag1[i]);
    }
    ++cur_gen;

    // --- Step 4 (AG round 2, pairwise self <-> self^1) ---
    const uint32_t s4 = cur_gen & 1u;  // == s2 (retired before Step 3 barrier)
    uint4* p1_ag = reinterpret_cast<uint4*>(tbl->stage_in[s4][p1]);
    const uint4* my_full_half = c_recv + static_cast<size_t>(h_keep) * h_u4;
    for (size_t i = tid; i < h_u4; i += stride) {
      st_cg_v4_u32(&p1_ag[i], my_full_half[i]);
    }
    p2p_block_barrier<4>(tbl->ready_flags[s4], self, 4, cur_gen);

    const uint4* my_ag2 = reinterpret_cast<const uint4*>(tbl->stage_in[s4][self]);
    uint4* dst_other_half = c_recv + static_cast<size_t>(h_send) * h_u4;
    for (size_t i = tid; i < h_u4; i += stride) {
      dst_other_half[i] = ld_global_cv_v4_u32(&my_ag2[i]);
    }
    ++cur_gen;
  }

  p2p_commit_generation(tbl, cur_gen - 1u);
}

// 2-step Butterfly AllGather (W=4, strictly 1-to-1 peer per step).
// Total data sent per rank = 1S + 2S = 3S (exact optimum, zero switch contention).
__global__ __launch_bounds__(kThreadsPerBlock, 4) void pcie_pairwise_allgather_tp4_kernel(
    const P2PDevTable* __restrict__ tbl, const uint4* __restrict__ send_v,
    uint4* __restrict__ recv_v, size_t slice_u4, int self) {
  uint32_t cur_gen = ld_global_cv_u32(tbl->local_gen) + 1u;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const int p1 = self ^ 1;
  const int p2 = self ^ 2;
  const int pair_lo = (self < p1) ? self : p1;
  const int pair_hi = pair_lo ^ 1;
  const int other_lo = pair_lo ^ 2;
  const int other_hi = other_lo ^ 1;
  // Step 2 transfers 2 slices in one stage_in[slot] (16 MiB -> 8 MiB max chunk).
  constexpr size_t kMaxChunkU4 = (kStageSlotBytes >> 5);

  for (size_t off = 0; off < slice_u4; off += kMaxChunkU4) {
    const size_t rem = slice_u4 - off;
    const size_t chunk_u4 = (rem > kMaxChunkU4) ? kMaxChunkU4 : rem;

    // --- Step 1 (pairwise self <-> self^1): exchange 1 slice ---
    const uint32_t s1 = cur_gen & 1u;
    uint4* p1_in = reinterpret_cast<uint4*>(tbl->stage_in[s1][p1]);
    uint4* dst_self = recv_v + static_cast<size_t>(self) * slice_u4 + off;
    const uint4* src_self = send_v + off;
    const bool need_copy_self = (dst_self != src_self);
    for (size_t i = tid; i < chunk_u4; i += stride) {
      const uint4 v = src_self[i];
      if (need_copy_self) dst_self[i] = v;
      st_cg_v4_u32(&p1_in[i], v);
    }
    p2p_block_barrier<4>(tbl->ready_flags[s1], self, 4, cur_gen);

    const uint4* my_in1 = reinterpret_cast<const uint4*>(tbl->stage_in[s1][self]);
    uint4* dst_p1 = recv_v + static_cast<size_t>(p1) * slice_u4 + off;
    for (size_t i = tid; i < chunk_u4; i += stride) {
      dst_p1[i] = ld_global_cv_v4_u32(&my_in1[i]);
    }
    ++cur_gen;

    // --- Step 2 (pairwise self <-> self^2): exchange both local pair slices ---
    const uint32_t s2 = cur_gen & 1u;
    uint4* p2_in = reinterpret_cast<uint4*>(tbl->stage_in[s2][p2]);
    const uint4* src_lo = recv_v + static_cast<size_t>(pair_lo) * slice_u4 + off;
    const uint4* src_hi = recv_v + static_cast<size_t>(pair_hi) * slice_u4 + off;
    for (size_t i = tid; i < chunk_u4; i += stride) {
      st_cg_v4_u32(&p2_in[i], src_lo[i]);
      st_cg_v4_u32(&p2_in[chunk_u4 + i], src_hi[i]);
    }
    p2p_block_barrier<4>(tbl->ready_flags[s2], self, 4, cur_gen);

    const uint4* my_in2 = reinterpret_cast<const uint4*>(tbl->stage_in[s2][self]);
    uint4* dst_olo = recv_v + static_cast<size_t>(other_lo) * slice_u4 + off;
    uint4* dst_ohi = recv_v + static_cast<size_t>(other_hi) * slice_u4 + off;
    for (size_t i = tid; i < chunk_u4; i += stride) {
      dst_olo[i] = ld_global_cv_v4_u32(&my_in2[i]);
      dst_ohi[i] = ld_global_cv_v4_u32(&my_in2[chunk_u4 + i]);
    }
    ++cur_gen;
  }

  p2p_commit_generation(tbl, cur_gen - 1u);
}

// 2-step Binary-Tree Broadcast (W=4, strictly 1-to-1 peer per step).
// Step 1: root -> root^2; Step 2: root -> root^1 AND (root^2) -> (root^3).
__global__ __launch_bounds__(kThreadsPerBlock, 4) void pcie_pairwise_broadcast_tp4_kernel(
    const P2PDevTable* __restrict__ tbl, uint4* __restrict__ buf_v,
    size_t total_u4, int self, int root_rank) {
  uint32_t cur_gen = ld_global_cv_u32(tbl->local_gen) + 1u;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const int mid = root_rank ^ 2;
  const int leaf_a = root_rank ^ 1;
  const int leaf_b = root_rank ^ 3;
  constexpr size_t kMaxChunkU4 = (kStageSlotBytes >> 4);

  for (size_t off = 0; off < total_u4; off += kMaxChunkU4) {
    const size_t rem = total_u4 - off;
    const size_t chunk_u4 = (rem > kMaxChunkU4) ? kMaxChunkU4 : rem;
    uint4* c_buf = buf_v + off;

    // --- Step 1: root -> mid (1-to-1) ---
    const uint32_t s1 = cur_gen & 1u;
    if (self == root_rank) {
      uint4* dst_mid = reinterpret_cast<uint4*>(tbl->stage_in[s1][mid]);
      for (size_t i = tid; i < chunk_u4; i += stride) {
        st_cg_v4_u32(&dst_mid[i], c_buf[i]);
      }
    }
    p2p_block_barrier<4>(tbl->ready_flags[s1], self, 4, cur_gen);
    if (self == mid) {
      const uint4* my_in = reinterpret_cast<const uint4*>(tbl->stage_in[s1][self]);
      for (size_t i = tid; i < chunk_u4; i += stride) {
        c_buf[i] = ld_global_cv_v4_u32(&my_in[i]);
      }
    }
    ++cur_gen;

    // --- Step 2: root -> leaf_a AND mid -> leaf_b (parallel 1-to-1 pairs) ---
    const uint32_t s2 = cur_gen & 1u;
    if (self == root_rank || self == mid) {
      const int target = self ^ 1;  // root -> leaf_a, mid -> leaf_b
      uint4* dst_leaf = reinterpret_cast<uint4*>(tbl->stage_in[s2][target]);
      for (size_t i = tid; i < chunk_u4; i += stride) {
        st_cg_v4_u32(&dst_leaf[i], c_buf[i]);
      }
    }
    p2p_block_barrier<4>(tbl->ready_flags[s2], self, 4, cur_gen);
    if (self == leaf_a || self == leaf_b) {
      const uint4* my_in = reinterpret_cast<const uint4*>(tbl->stage_in[s2][self]);
      for (size_t i = tid; i < chunk_u4; i += stride) {
        c_buf[i] = ld_global_cv_v4_u32(&my_in[i]);
      }
    }
    ++cur_gen;
  }

  p2p_commit_generation(tbl, cur_gen - 1u);
}

inline int choose_pairwise_blocks(size_t u4_count) noexcept {
  const int raw = choose_ar_blocks(u4_count, 1);
  return std::max<int>(1, std::min<int>(raw, kPciePairwiseMaxBlocks));
}

}  // namespace

OnecatStatus pcie_pairwise_all_reduce(OnecatComm comm, const void* send_buf,
                                      void* recv_buf, size_t count,
                                      OnecatDtype dtype, OnecatStream stream) {
  auto& g = *comm->p2p_group;
  const size_t elem_bytes = (dtype == ONECAT_DTYPE_FP16) ? sizeof(__half) : sizeof(float);
  const size_t total_bytes = count * elem_bytes;
  const size_t total_u4 = total_bytes >> 4;
  cudaStream_t cu_stream = detail::unwrap_stream(stream);
  const P2PDevTable* tbl = g.dev_tables[comm->rank];
  const int blocks = choose_pairwise_blocks(total_u4 >> 2);
  if (dtype == ONECAT_DTYPE_FP16) {
    pcie_pairwise_allreduce_tp4_kernel<true>
        <<<blocks, kThreadsPerBlock, 0, cu_stream>>>(
            tbl, static_cast<const uint4*>(send_buf),
            static_cast<uint4*>(recv_buf), total_u4, comm->rank);
  } else {
    pcie_pairwise_allreduce_tp4_kernel<false>
        <<<blocks, kThreadsPerBlock, 0, cu_stream>>>(
            tbl, static_cast<const uint4*>(send_buf),
            static_cast<uint4*>(recv_buf), total_u4, comm->rank);
  }
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

OnecatStatus pcie_pairwise_all_gather(OnecatComm comm, const void* send_buf,
                                      void* recv_buf, size_t slice_bytes,
                                      OnecatStream stream) {
  auto& g = *comm->p2p_group;
  const size_t slice_u4 = slice_bytes >> 4;
  cudaStream_t cu_stream = detail::unwrap_stream(stream);
  const P2PDevTable* tbl = g.dev_tables[comm->rank];
  const int blocks = choose_pairwise_blocks(slice_u4);
  pcie_pairwise_allgather_tp4_kernel<<<blocks, kThreadsPerBlock, 0, cu_stream>>>(
      tbl, static_cast<const uint4*>(send_buf), static_cast<uint4*>(recv_buf),
      slice_u4, comm->rank);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

OnecatStatus pcie_pairwise_broadcast(OnecatComm comm, void* buf, size_t nbytes,
                                     int32_t root_rank, OnecatStream stream) {
  auto& g = *comm->p2p_group;
  const size_t total_u4 = nbytes >> 4;
  cudaStream_t cu_stream = detail::unwrap_stream(stream);
  const P2PDevTable* tbl = g.dev_tables[comm->rank];
  const int blocks = choose_pairwise_blocks(total_u4);
  pcie_pairwise_broadcast_tp4_kernel<<<blocks, kThreadsPerBlock, 0, cu_stream>>>(
      tbl, static_cast<uint4*>(buf), total_u4, comm->rank, root_rank);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

void preload_comm_pcie_pairwise_module() {
  cudaFuncAttributes attr{};
  (void)cudaFuncGetAttributes(&attr, pcie_pairwise_allreduce_tp4_kernel<true>);
  (void)cudaFuncGetAttributes(&attr, pcie_pairwise_allreduce_tp4_kernel<false>);
  (void)cudaFuncGetAttributes(&attr, pcie_pairwise_allgather_tp4_kernel);
  (void)cudaFuncGetAttributes(&attr, pcie_pairwise_broadcast_tp4_kernel);
}

}  // namespace onecat::comm
