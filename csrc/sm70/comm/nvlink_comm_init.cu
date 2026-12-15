// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L1 Full-Mesh NVLink P2P Group Init, Barrier, Broadcast & Send/Recv.
// SILICON HYGIENE: Zero local-memory spill (lmem == 0), <= 64 regs, 100% AOT sm_70.
#include "comm/nvlink_comm_common.cuh"

namespace onecat::comm {

namespace {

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

}  // namespace

static void preload_comm_init_module(int world_size) {
  cudaFuncAttributes attr{};
  if (world_size == 2) {
    (void)cudaFuncGetAttributes(&attr, p2p_device_barrier_kernel<2>);
  } else if (world_size == 4) {
    (void)cudaFuncGetAttributes(&attr, p2p_device_barrier_kernel<4>);
  } else if (world_size == 8) {
    (void)cudaFuncGetAttributes(&attr, p2p_device_barrier_kernel<8>);
  } else {
    (void)cudaFuncGetAttributes(&attr, p2p_device_barrier_kernel<0>);
  }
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
  if (!g.all_p2p) {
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

}  // namespace onecat::comm

extern "C" {

OnecatStatus onecat_comm_create_local_p2p(const OnecatSession* sessions,
                                          int32_t world_size,
                                          OnecatComm* out_comms) {
  if (!sessions || !out_comms || world_size <= 0 ||
      world_size > onecat::comm::kMaxP2PRanks) {
    onecat::detail::set_last_error(
        "onecat_comm_create_local_p2p: invalid arg (world_size=%d, max=%d)",
        world_size, onecat::comm::kMaxP2PRanks);
    return ONECAT_ERR_INVALID_ARG;
  }

  for (int32_t r = 0; r < world_size; ++r) {
    out_comms[r] = nullptr;
    if (!sessions[r]) {
      onecat::detail::set_last_error(
          "onecat_comm_create_local_p2p: sessions[%d] is NULL", r);
      return ONECAT_ERR_INVALID_ARG;
    }
  }

  if (world_size == 1) {
    std::unique_ptr<OnecatCommImpl> impl(new (std::nothrow) OnecatCommImpl());
    if (!impl) {
      onecat::detail::set_last_error("onecat_comm_create_local_p2p: host OOM");
      return ONECAT_ERR_OOM;
    }
    impl->backend = onecat::comm::CommBackend::SINGLE_GPU;
    impl->rank = 0;
    impl->world_size = 1;
    impl->device_id = onecat::detail::unwrap_device(sessions[0]);
    impl->has_nvlink_p2p = false;
    out_comms[0] = impl.release();
    return ONECAT_OK;
  }

  // Validate distinct GPU IDs across all ranks.
  int32_t dev_ids[onecat::comm::kMaxP2PRanks] = {};
  for (int32_t r = 0; r < world_size; ++r) {
    dev_ids[r] = onecat::detail::unwrap_device(sessions[r]);
    if (dev_ids[r] < 0) {
      onecat::detail::set_last_error(
          "onecat_comm_create_local_p2p: invalid device_id on rank %d", r);
      return ONECAT_ERR_INVALID_ARG;
    }
    for (int32_t prev = 0; prev < r; ++prev) {
      if (dev_ids[prev] == dev_ids[r]) {
        onecat::detail::set_last_error(
            "onecat_comm_create_local_p2p: duplicate device_id %d for ranks "
            "%d and %d",
            dev_ids[r], prev, r);
        return ONECAT_ERR_INVALID_ARG;
      }
    }
  }

  auto group = std::make_shared<onecat::comm::P2PGroup>();
  group->world_size = world_size;
  for (int32_t r = 0; r < world_size; ++r) {
    group->device_ids[r] = dev_ids[r];
  }

  // Enable Full-Mesh NVLink P2P access for every (i, j) pair.
  bool all_p2p = true;
  for (int32_t i = 0; i < world_size; ++i) {
    onecat::detail::ScopedDevice sd(dev_ids[i]);
    ONECAT_CUDA_CHECK(sd.err);
    for (int32_t j = 0; j < world_size; ++j) {
      if (i == j) {
        continue;
      }
      int can_access = 0;
      ONECAT_CUDA_CHECK(
          cudaDeviceCanAccessPeer(&can_access, dev_ids[i], dev_ids[j]));
      if (can_access != 0) {
        cudaError_t perr = cudaDeviceEnablePeerAccess(dev_ids[j], 0);
        if (perr == cudaErrorPeerAccessAlreadyEnabled) {
          (void)cudaGetLastError();
        } else if (perr != cudaSuccess) {
          return onecat::detail::check_cuda(perr, __FILE__, __LINE__);
        }
      } else {
        all_p2p = false;
      }
    }
  }
  group->all_p2p = all_p2p;

  // Allocate per-rank staging buffers, sentinel-push buffers, device barrier
  // flags (kMaxBarrierBlocks * kMaxP2PRanks per slot for parallel push-flag
  // barriers), and events.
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
      ONECAT_CUDA_CHECK(
          cudaMalloc(&group->stage_in[s][r], onecat::comm::kStageSlotBytes));
      ONECAT_CUDA_CHECK(
          cudaMalloc(&group->stage_out[s][r], onecat::comm::kStageSlotBytes));
      ONECAT_CUDA_CHECK(
          cudaMalloc(&group->pair_buf[s][r], onecat::comm::kPairSlotBytes));
      if (world_size == 2 || world_size == 4) {
        ONECAT_CUDA_CHECK(cudaMalloc(&group->push_buf[s][r], push_slot_bytes));
        // Pre-fill sentinel 0x7F7F across every 16-bit half slot.
        ONECAT_CUDA_CHECK(
            cudaMemset(group->push_buf[s][r], 0x7F, push_slot_bytes));
        ONECAT_CUDA_CHECK(
            cudaMalloc(&group->ll_ar_buf[s][r], ll_ar_slot_bytes));
        // Pre-fill all-ones sentinel (NaN in both FP16 0xFFFF and FP32 0xFFFFFFFF).
        ONECAT_CUDA_CHECK(
            cudaMemset(group->ll_ar_buf[s][r], 0xFF, ll_ar_slot_bytes));
      }
      ONECAT_CUDA_CHECK(cudaMalloc(&group->ready_flags[s][r], flag_bytes));
      ONECAT_CUDA_CHECK(cudaMemset(group->ready_flags[s][r], 0, flag_bytes));
      ONECAT_CUDA_CHECK(cudaMalloc(&group->gather_flags[s][r], flag_bytes));
      ONECAT_CUDA_CHECK(cudaMemset(group->gather_flags[s][r], 0, flag_bytes));
      const size_t pair_flag_bytes =
          static_cast<size_t>(onecat::comm::kMaxBarrierBlocks) *
          sizeof(uint32_t);
      ONECAT_CUDA_CHECK(cudaMalloc(&group->pair_flags[s][r], pair_flag_bytes));
      ONECAT_CUDA_CHECK(
          cudaMemset(group->pair_flags[s][r], 0, pair_flag_bytes));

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
      ONECAT_CUDA_CHECK(cudaMalloc(&group->top1x_buf[r], top1x_bytes));
      ONECAT_CUDA_CHECK(cudaMemset(group->top1x_buf[r], 0, top1x_bytes));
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
  for (int32_t r = 0; r < world_size; ++r) {
    onecat::detail::ScopedDevice sd(dev_ids[r]);
    ONECAT_CUDA_CHECK(sd.err);

    onecat::comm::P2PDevTable host_tbl{};
    for (int s = 0; s < 2; ++s) {
      for (int32_t p = 0; p < world_size; ++p) {
        host_tbl.stage_in[s][p] = group->stage_in[s][p];
        host_tbl.stage_out[s][p] = group->stage_out[s][p];
        host_tbl.push_buf[s][p] = group->push_buf[s][p];
        host_tbl.pair_buf[s][p] = group->pair_buf[s][p];
        host_tbl.ll_ar_buf[s][p] = group->ll_ar_buf[s][p];
        host_tbl.ready_flags[s][p] = group->ready_flags[s][p];
        host_tbl.gather_flags[s][p] = group->gather_flags[s][p];
        host_tbl.pair_flags[s][p] = group->pair_flags[s][p];
      }
    }
    for (int32_t p = 0; p < world_size; ++p) {
      host_tbl.top1x_buf[p] = group->top1x_buf[p];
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
    // CUDA 12 lazy loading never deadlocks under concurrent multi-rank P2P launches.
    if (all_p2p) {
      onecat::comm::preload_comm_init_module(world_size);
      onecat::comm::preload_comm_allreduce_module(world_size);
      onecat::comm::preload_comm_fused_norm_module(world_size);
      onecat::comm::preload_comm_direct_push_module(world_size);
      (void)cudaGetLastError();
    }
  }

  std::vector<std::unique_ptr<OnecatCommImpl>> handles;
  handles.reserve(static_cast<size_t>(world_size));
  for (int32_t r = 0; r < world_size; ++r) {
    std::unique_ptr<OnecatCommImpl> impl(new (std::nothrow) OnecatCommImpl());
    if (!impl) {
      onecat::detail::set_last_error("onecat_comm_create_local_p2p: host OOM");
      return ONECAT_ERR_OOM;
    }
    impl->backend = onecat::comm::CommBackend::LOCAL_P2P;
    impl->rank = r;
    impl->world_size = world_size;
    impl->device_id = dev_ids[r];
    impl->has_nvlink_p2p = all_p2p;
    impl->p2p_group = group;
    handles.push_back(std::move(impl));
  }

  for (int32_t r = 0; r < world_size; ++r) {
    out_comms[r] = handles[static_cast<size_t>(r)].release();
  }
  return ONECAT_OK;
}

}  // extern "C"
