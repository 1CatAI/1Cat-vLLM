// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Internal L1 Comm header shared by nvlink_comm.cu &
// nccl_comm.cpp.
#ifndef ONECAT_COMM_INTERNAL_HPP
#define ONECAT_COMM_INTERNAL_HPP

#include <cstddef>
#include <cstdint>
#include <memory>

#include "onecat/comm.h"
#include "runtime/internal.hpp"

namespace onecat::comm {

inline constexpr int32_t kMaxP2PRanks = 8;

enum class CommBackend : int32_t {
  SINGLE_GPU = 0,
  LOCAL_P2P = 1,
  NCCL = 2,
};

struct P2PGroup;

inline size_t dtype_element_bytes(OnecatDtype dtype) noexcept {
  switch (dtype) {
    case ONECAT_DTYPE_FP16:
    case ONECAT_DTYPE_BF16:
      return 2;
    case ONECAT_DTYPE_FP32:
    case ONECAT_DTYPE_INT32:
      return 4;
    case ONECAT_DTYPE_FP8_E4M3:
    case ONECAT_DTYPE_FP8_E5M2:
    case ONECAT_DTYPE_INT8:
    case ONECAT_DTYPE_UINT8:
      return 1;
    case ONECAT_DTYPE_INT64:
      return 8;
    default:
      return 0;
  }
}

// Local P2P backend entry points (implemented in nvlink_comm.cu).
OnecatStatus p2p_all_reduce(OnecatComm comm, const void* send_buf,
                            void* recv_buf, size_t count, OnecatDtype dtype,
                            OnecatStream stream);

OnecatStatus p2p_broadcast(OnecatComm comm, void* buf, size_t nbytes,
                           int32_t root_rank, OnecatStream stream);

OnecatStatus p2p_all_gather(OnecatComm comm, const void* send_buf,
                            void* recv_buf, size_t send_count,
                            OnecatDtype dtype, OnecatStream stream);

OnecatStatus p2p_all_to_all(OnecatComm comm, const void* send_buf,
                            void* recv_buf, size_t slice_count,
                            OnecatDtype dtype, OnecatStream stream);

OnecatStatus p2p_pair_exchange(OnecatComm comm, const void* send_buf,
                               void* recv_buf, void* self_dst, size_t nbytes,
                               int32_t peer_rank, OnecatStream stream);

OnecatStatus p2p_send(OnecatComm comm, const void* buf, size_t nbytes,
                      int32_t peer_rank, OnecatStream stream);

OnecatStatus p2p_recv(OnecatComm comm, void* buf, size_t nbytes,
                      int32_t peer_rank, OnecatStream stream);

OnecatStatus p2p_all_reduce_rms_norm_fp16(OnecatComm comm, void* hidden_inout,
                                          void* residual_inout,
                                          const void* norm_weight, float eps,
                                          bool gemma_style, int32_t num_tokens,
                                          int32_t hidden_size,
                                          OnecatStream stream);

OnecatStatus p2p_barrier(OnecatComm comm, OnecatStream stream);

// Standalone zero-spill SM70 residual-add + RMSNorm FP16 kernel (used for
// world_size == 1, large-batch fused fallback, and NCCL backend).
OnecatStatus launch_rms_norm_residual_fp16(
    int32_t device_id, void* hidden_inout, void* residual_inout,
    const void* norm_weight, float eps, bool gemma_style, int32_t num_tokens,
    int32_t hidden_size, OnecatStream stream);

// NCCL backend helpers (implemented in nccl_comm.cpp).
void nccl_destroy_handle(void* nccl_comm_ptr, int32_t device_id,
                         void* barrier_buf);

OnecatStatus nccl_create_local_group(const OnecatSession* sessions,
                                     int32_t world_size,
                                     OnecatInterconnectTier detected_tier,
                                     OnecatComm* out_comms);

// Congestion-free PCIe Switch P2P Pairwise Butterfly collectives (TP=4, >256 KiB).
constexpr size_t kPciePairwiseThresholdBytes = 262144u;

OnecatStatus pcie_pairwise_all_reduce(OnecatComm comm, const void* send_buf,
                                      void* recv_buf, size_t count,
                                      OnecatDtype dtype, OnecatStream stream);

OnecatStatus pcie_pairwise_all_gather(OnecatComm comm, const void* send_buf,
                                      void* recv_buf, size_t slice_bytes,
                                      OnecatStream stream);

OnecatStatus pcie_pairwise_broadcast(OnecatComm comm, void* buf, size_t nbytes,
                                     int32_t root_rank, OnecatStream stream);

void preload_comm_pcie_pairwise_module();

// Internal L1->L2 accessor for P2P-LL top1x mailbox buffers (not part of public C ABI).
OnecatStatus p2p_ll_get_top1_bufs(void* handle, void* out_bufs);

// Internal L1->L2 helper: exchanges 3 device pointers across all local full-mesh
// NVLink P2P ranks via the group's host barrier.
bool p2p_exchange_3ptrs(OnecatComm comm, const void* p0, void* p1, void* p2,
                        const void* out_p0[kMaxP2PRanks],
                        void* out_p1[kMaxP2PRanks],
                        void* out_p2[kMaxP2PRanks]);

// CUDA-Graph-safe cached variant: looks up `(p0, p1)` in the per-rank P2PGroup
// cache and derives `out_p2[r] = out_p1[r] + (p2 - p1)` with zero host barrier.
// When `allow_barrier` is true and the pair is uncached, exchanges & caches it.
bool p2p_exchange_3ptrs_cached(OnecatComm comm, const void* p0, void* p1,
                               void* p2, bool allow_barrier,
                               const void* out_p0[kMaxP2PRanks],
                               void* out_p1[kMaxP2PRanks],
                               void* out_p2[kMaxP2PRanks]);

}  // namespace onecat::comm

struct OnecatCommImpl {
  onecat::comm::CommBackend backend = onecat::comm::CommBackend::SINGLE_GPU;
  int32_t rank = 0;
  int32_t world_size = 1;
  int32_t device_id = 0;
  bool has_nvlink_p2p = false;
  OnecatInterconnectTier interconnect_tier = ONECAT_INTERCONNECT_SINGLE_GPU;
  OnecatCommMode active_mode = ONECAT_COMM_MODE_AUTO;
  uint32_t cap_flags = ONECAT_COMM_CAP_GRAPH_SAFE;

  // Owned for LOCAL_P2P backend (shared across all ranks in the group).
  std::shared_ptr<onecat::comm::P2PGroup> p2p_group;

  // Owned for NCCL backend (opaque ncclComm_t loaded via dlopen).
  void* nccl_comm = nullptr;
  void* nccl_barrier_buf = nullptr;

  ~OnecatCommImpl() {
    if (backend == onecat::comm::CommBackend::NCCL) {
      onecat::comm::nccl_destroy_handle(nccl_comm, device_id, nccl_barrier_buf);
      nccl_comm = nullptr;
      nccl_barrier_buf = nullptr;
    }
  }
};

#endif  // ONECAT_COMM_INTERNAL_HPP
