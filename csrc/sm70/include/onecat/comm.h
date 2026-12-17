// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L1 Multi-GPU NVLink P2P & Multi-Node NCCL/IB Collectives C
// ABI.
#ifndef ONECAT_COMM_H
#define ONECAT_COMM_H

#include "onecat/types.h"

#ifdef __cplusplus
extern "C" {
#endif

#define ONECAT_NCCL_ID_BYTES 128u

// Detected intra-node multi-GPU interconnect tier (L0/L1 Comm HAL).
typedef enum OnecatInterconnectTier {
  ONECAT_INTERCONNECT_SINGLE_GPU = 0,
  ONECAT_INTERCONNECT_NVLINK_FULL_MESH = 1,
  ONECAT_INTERCONNECT_PCIE_SWITCH_P2P = 2,
  ONECAT_INTERCONNECT_PCIE_HOST_MAPPED = 3,
  ONECAT_INTERCONNECT_NCCL_ONLY = 4
} OnecatInterconnectTier;

// Selectable intra-node communicator transport backend (`--comm-backend`).
typedef enum OnecatCommMode {
  ONECAT_COMM_MODE_AUTO = 0,
  ONECAT_COMM_MODE_NVLINK_P2P = 1,
  ONECAT_COMM_MODE_PCIE_P2P = 2,
  ONECAT_COMM_MODE_HOST_MAPPED = 3,
  ONECAT_COMM_MODE_NCCL = 4
} OnecatCommMode;

// Bitmask flags reported in `OnecatCommCaps.flags`.
#define ONECAT_COMM_CAP_P2P_LL         (1u << 0)
#define ONECAT_COMM_CAP_DIRECT_PUSH    (1u << 1)
#define ONECAT_COMM_CAP_PEER_ATOMIC    (1u << 2)
#define ONECAT_COMM_CAP_GRAPH_SAFE     (1u << 3)
#define ONECAT_COMM_CAP_PAIRWISE_LARGE (1u << 4)
#define ONECAT_COMM_CAP_HOST_MAPPED    (1u << 5)

typedef struct OnecatCommCaps {
  int32_t tier;         // OnecatInterconnectTier
  int32_t active_mode;  // OnecatCommMode
  uint32_t flags;       // ONECAT_COMM_CAP_* bitmask
  int32_t world_size;
  int32_t rank;
  int32_t device_id;
} OnecatCommCaps;

// Generates a 128-byte NCCL unique ID on rank 0 for out-of-band broadcast.
OnecatStatus onecat_comm_get_nccl_unique_id(
    uint8_t out_id[ONECAT_NCCL_ID_BYTES]);

// Initializes a communicator supporting both intra-node Full-Mesh NVLink P2P
// and (when world_size > local_size or requested) NCCL over 56G FDR IB.
// `unique_id` may be NULL only when world_size == 1 or intra-node
// single-process P2P.
OnecatStatus onecat_comm_create(OnecatSession sess, int32_t rank,
                                int32_t world_size, int32_t local_rank,
                                int32_t local_world_size,
                                const uint8_t* unique_id_128b,
                                const char* ipc_shm_prefix,
                                OnecatComm* out_comm);

// Multi-GPU single-process communicator via Unified Comm HAL (auto-selects
// NVLink P2P, PCIe Switch Pairwise P2P, Zero-Copy Host-Mapped PCIe LL, or
// single-process dlopen NCCL according to topology and `requested_mode`).
OnecatStatus onecat_comm_create_local(const OnecatSession* sessions,
                                      int32_t world_size,
                                      OnecatCommMode requested_mode,
                                      OnecatComm* out_comms);

// Legacy alias for `onecat_comm_create_local(..., ONECAT_COMM_MODE_AUTO, ...)`.
OnecatStatus onecat_comm_create_local_p2p(const OnecatSession* sessions,
                                          int32_t world_size,
                                          OnecatComm* out_comms);

// Queries the active interconnect tier, transport mode, and capability flags.
OnecatStatus onecat_comm_get_caps(OnecatComm comm, OnecatCommCaps* out_caps);

void onecat_comm_destroy(OnecatComm comm);
int32_t onecat_comm_rank(OnecatComm comm);
int32_t onecat_comm_world_size(OnecatComm comm);
bool onecat_comm_has_nvlink_p2p(OnecatComm comm);

// High-speed NVLink P2P / NCCL AllReduce (sum) in FP16 or FP32.
OnecatStatus onecat_comm_all_reduce(OnecatComm comm, const void* send_buf,
                                    void* recv_buf, size_t count,
                                    OnecatDtype dtype, OnecatStream stream);

// Broadcast raw bytes from `root_rank` across peers (used by .1cw weight loader
// for 100+ GB/s NVLink shared-weight replication).
OnecatStatus onecat_comm_broadcast(OnecatComm comm, void* buf, size_t nbytes,
                                   int32_t root_rank, OnecatStream stream);

// AllGather along leading dimension (`send_count` elements per rank).
OnecatStatus onecat_comm_all_gather(OnecatComm comm, const void* send_buf,
                                    void* recv_buf, size_t send_count,
                                    OnecatDtype dtype, OnecatStream stream);

// All-to-All personalized exchange: rank `r` sends slice `p` (`slice_count`
// elements of `dtype`) from `send_buf` to rank `p` and receives rank `p`'s
// slice for `r` into slice `p` of `recv_buf`.
OnecatStatus onecat_comm_all_to_all(OnecatComm comm, const void* send_buf,
                                    void* recv_buf, size_t slice_count,
                                    OnecatDtype dtype, OnecatStream stream);

// 1-hop bidirectional NVLink P2P pair exchange (`self <-> peer_rank`).
// When `self_dst != NULL && self_dst != send_buf`, copies `send_buf` into
// `self_dst` in the same register pass as the NVLink push (zero extra reads).
OnecatStatus onecat_comm_pair_exchange(OnecatComm comm, const void* send_buf,
                                       void* recv_buf, void* self_dst,
                                       size_t nbytes, int32_t peer_rank,
                                       OnecatStream stream);

// 1-hop fused LL NVLink pair exchange of `(O_fp16, LSE_fp32)` + exact FP32
// 2-shard LSE combine + optional `q_gate` sigmoid epilogue (SM70 DCP=2).
// Returns `ONECAT_ERR_UNSUPPORTED` when device P2P is unavailable or geometry
// exceeds the LL mailbox capacity so callers fall back cleanly.
OnecatStatus onecat_comm_pair_dcp_lse_combine_fp16(
    OnecatComm comm, const void* send_o, const float* send_lse,
    const void* self_o, const float* self_lse, const void* q_gate,
    void* output, int32_t total_rows, int32_t head_dim, int32_t peer_rank,
    OnecatStream stream);

// 1-hop fused LL NVLink DCP=2 Split-K reduce + pair exchange + exact FP32 LSE
// combine + optional `q_gate` sigmoid epilogue (`head_dim == 256`, `<= 80` splits).
OnecatStatus onecat_comm_pair_dcp_splitk_reduce_combine_fp16(
    OnecatComm comm, const void* split_o, const float* split_lse,
    const void* send_o, const float* send_lse, const void* self_o,
    const float* self_lse, const void* q_gate, void* output, int32_t num_tokens,
    int32_t local_q_heads, int32_t head_dim, int32_t num_splits,
    int32_t self_sub, int32_t peer_rank, OnecatStream stream);

// Point-to-point Send/Recv (for multi-node PP4xTP4 over 56G FDR IB).
OnecatStatus onecat_comm_send(OnecatComm comm, const void* buf, size_t nbytes,
                              int32_t peer_rank, OnecatStream stream);
OnecatStatus onecat_comm_recv(OnecatComm comm, void* buf, size_t nbytes,
                              int32_t peer_rank, OnecatStream stream);

// Fused P2P AllReduce / DirectPush + Residual Add + RMSNorm descriptor.
typedef struct OnecatCommRmsNormDesc {
  void* hidden_inout;
  void* residual_inout;    // Input/output residual (or residual_out for overwrite_res)
  const void* norm_weight;
  void* k16_output;        // Optional K16 output (NULL when unused)
  int32_t num_tokens;
  int32_t hidden_size;
  float eps;
  bool gemma_style;
  bool recv_only;
} OnecatCommRmsNormDesc;

OnecatStatus onecat_comm_all_reduce_rms_norm_fp16(
    OnecatComm comm, const OnecatCommRmsNormDesc* desc, OnecatStream stream);

OnecatStatus onecat_comm_barrier(OnecatComm comm, OnecatStream stream);

// Direct-push NVLink mailbox + 1-stage fused push-AllReduce-RMSNorm (SM70).
OnecatStatus onecat_comm_get_direct_push_mailbox(
    OnecatComm comm, void** out_slot0_peers, void** out_slot1_peers,
    uint32_t** out_push_gen, int32_t* out_world_size, int32_t* out_rank,
    int64_t* out_max_elems);

OnecatStatus onecat_comm_1stage_push_rms_norm_fp16(
    OnecatComm comm, const OnecatCommRmsNormDesc* desc, OnecatStream stream);

OnecatStatus onecat_comm_prefill_push_rs_rms_norm_ag_fp16(
    OnecatComm comm, const OnecatCommRmsNormDesc* desc, OnecatStream stream);

// Wave-3 Low-Latency NVLink P2P Collectives & Mailbox Primitives.
OnecatStatus onecat_comm_1stage_push_rms_norm_fp16_overwrite_res(
    OnecatComm comm, const OnecatCommRmsNormDesc* desc, OnecatStream stream);

OnecatStatus onecat_comm_top1x_argmax(OnecatComm comm, const void* local_packed,
                                      int32_t* out_ids, int32_t num_rows,
                                      OnecatStream stream);

OnecatStatus onecat_p2p_ll_init(OnecatComm comm, void** out_handle);
void onecat_p2p_ll_release(void* handle);
OnecatStatus onecat_p2p_ll_get_bufs(void* handle, void* out_bufs);

OnecatStatus onecat_p2p_ll_top1x(void* handle,
                                 const void* local_vals_or_packed,
                                 const int32_t* local_ids, int32_t* out_ids,
                                 void* out_gather_packed, int32_t num_rows,
                                 OnecatStream stream);

typedef struct OnecatP2pArConvRmsNormDesc {
  const void* partial;
  const void* delta;
  const void* base;
  const void* residual_f32;
  const void* norm_weight;
  const void* row_scales;
  void* out_norm;
  void* out_res_f32;
  int32_t num_tokens;
  int32_t hidden_size;  // <= 0 defaults to 2048
  int32_t block_size;
  int32_t d_stride0;
  int32_t d_stride1;
  float residual_scale;
  float eps;
} OnecatP2pArConvRmsNormDesc;

OnecatStatus onecat_p2p_ll_ar_conv_rmsnorm(
    void* handle, const OnecatP2pArConvRmsNormDesc* desc, OnecatStream stream);

#ifdef __cplusplus
}
#endif

#endif  // ONECAT_COMM_H
