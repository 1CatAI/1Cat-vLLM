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

// Multi-GPU single-process NVLink P2P communicator (zero IPC latency, ideal for
// 1-node 4xV100 Rust multi-thread TP4 with 100+ GB/s P2P broadcast &
// AllReduce!).
OnecatStatus onecat_comm_create_local_p2p(const OnecatSession* sessions,
                                          int32_t world_size,
                                          OnecatComm* out_comms);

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

// 1-stage zero-barrier sentinel-push AllReduce + fused post-RMSNorm + residual
// add + next pre-RMSNorm (sandwich-norm, FP16, optional K16-packed twin output).
typedef struct OnecatCommSandwichNormDesc {
  void* hidden_inout;            // [num_tokens, hidden_size] FP16 (in: partial, out: next normed)
  void* residual_inout;          // [num_tokens, hidden_size] FP16 (updated in place)
  const void* post_norm_weight;  // [hidden_size] FP16
  const void* next_norm_weight;  // [hidden_size] FP16
  void* k16_output;              // Optional K16 output of `hidden_inout` (NULL when unused)
  int32_t num_tokens;
  int32_t hidden_size;
  float post_eps;
  float next_eps;
  bool post_gemma_style;
  bool next_gemma_style;
  bool recv_only;
} OnecatCommSandwichNormDesc;

OnecatStatus onecat_comm_1stage_push_sandwich_norm_fp16(
    OnecatComm comm, const OnecatCommSandwichNormDesc* desc, OnecatStream stream);

// 1-stage zero-barrier sentinel-push AllReduce + multi-stream wide residual
// write + optional dual-read RMSNorm (FP16).
typedef struct OnecatCommWideResDesc {
  const void* streams_in;       // [num_tokens, num_streams, hidden_size] FP16
  void* streams_out;            // [num_tokens, num_streams, hidden_size] FP16 (may alias streams_in)
  const void* update_partial;   // [num_tokens, hidden_size] FP16 rank-local partial update
  const float* write_logit;     // [num_streams] FP32
  const float* retention_logit; // [num_streams] FP32
  const float* read_logit1;     // [num_streams] FP32 (NULL to skip read1)
  const void* norm_weight1;     // [hidden_size] FP16
  void* out1;                   // [num_tokens, hidden_size] FP16
  const float* read_logit2;     // [num_streams] FP32 (NULL to skip read2)
  const void* norm_weight2;     // [hidden_size] FP16
  void* out2;                   // [num_tokens, hidden_size] FP16
  int32_t num_tokens;
  int32_t num_streams;
  int32_t hidden_size;
  float max_forget;
  float eps1;
  float eps2;
} OnecatCommWideResDesc;

OnecatStatus onecat_comm_1stage_push_wide_res_rmsnorm_fp16(
    OnecatComm comm, const OnecatCommWideResDesc* desc, OnecatStream stream);

OnecatStatus onecat_comm_prefill_push_rs_wide_res_rmsnorm_ag_fp16(
    OnecatComm comm, const OnecatCommWideResDesc* desc, OnecatStream stream);

// 1-stage zero-barrier sentinel-push AllReduce + deterministic FP32 MoE
// route-sum + RMSNorm (FP16 output, decode M <= 32, top_k <= 32).
typedef struct OnecatCommMoeRouteSumRmsNormDesc {
  const float* down_f32;        // [num_tokens, top_k, hidden_size] FP32
  const int32_t* expert_ids;    // [num_tokens, top_k] INT32
  const float* expert_weights;  // [num_tokens, top_k] FP32
  const void* norm_weight;      // [hidden_size] FP16
  void* output;                 // [num_tokens, hidden_size] FP16
  int32_t num_tokens;
  int32_t num_experts;
  int32_t top_k;
  int32_t hidden_size;
  float eps;
} OnecatCommMoeRouteSumRmsNormDesc;

OnecatStatus onecat_comm_1stage_push_moe_route_sum_rms_norm_fp16(
    OnecatComm comm, const OnecatCommMoeRouteSumRmsNormDesc* desc,
    OnecatStream stream);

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
