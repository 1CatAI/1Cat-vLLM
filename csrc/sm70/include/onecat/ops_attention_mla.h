// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 Capability-Family SM70 C ABI: MLA Window Ring,
// Per-64-Group INT8 Paged Latent KV, DCP-Sharded HMMA884 Indexer & Candidate
// Pruning, and DCP-Sharded INT8 MLA Attention + LSE/InvRoPE Combine.
#ifndef ONECAT_OPS_ATTENTION_MLA_H
#define ONECAT_OPS_ATTENTION_MLA_H

#include "onecat/types.h"

#ifdef __cplusplus
extern "C" {
#endif

// ---- Sliding Window FP16 Ring Prep & Prefill Tail Commit ----

typedef struct OnecatMlaRingPrepDesc {
  void* q_inout;                   // [num_tokens, num_q_heads, head_dim] FP16
  const void* kv_raw_fp16;         // [num_tokens, 512] FP16 (may alias kv_normed_out_fp16)
  const void* kv_norm_w_fp16;      // [512] FP16
  void* kv_normed_out_fp16;        // Optional [num_tokens, 512] FP16
  void* win_ring_fp16;             // Optional [total_slots, win_ring_len, 512] FP16
  const float* cos_sin_cache;      // [max_position, 64] FP32
  const int32_t* token_to_seq;     // [num_tokens]
  const int32_t* state_slots;      // [num_seqs]
  const int32_t* positions;        // [num_tokens]
  int32_t num_tokens;
  int32_t num_q_heads;
  int32_t head_dim;
  int32_t win_ring_len;
  int32_t max_position;
  float norm_eps;
  int32_t direct_ring_write;       // 1: write win_ring directly (max_q_len <= 16); 0: defer to commit
} OnecatMlaRingPrepDesc;

OnecatStatus onecat_attn_mla_ring_prep_fp16(const OnecatMlaRingPrepDesc* desc,
                                            OnecatStream stream);

typedef struct OnecatMlaRingCommitDesc {
  const void* kv_normed_fp16;      // [num_tokens, 512] FP16
  void* win_ring_fp16;             // [total_slots, win_ring_len, 512] FP16
  const int32_t* query_start_loc;  // [num_seqs + 1]
  const int32_t* state_slots;      // [num_seqs]
  const int32_t* positions;        // [num_tokens]
  int32_t num_seqs;
  int32_t window_size;
  int32_t win_ring_len;
} OnecatMlaRingCommitDesc;

OnecatStatus onecat_attn_mla_ring_commit_fp16(
    const OnecatMlaRingCommitDesc* desc, OnecatStream stream);

// ---- Per-64-Group Symmetric INT8 Paged Latent Write & Byte Block Copy ----

typedef struct OnecatPagedLatentInt8WriteDesc {
  const void* src_fp16;            // [num_tokens, dim] FP16
  void* kv_cache_i8;               // [phys_blocks, comp_bs, dim] INT8
  float* kv_scales_fp32;           // [phys_blocks, comp_bs, dim / 64] FP32
  const int32_t* block_table;      // [num_seqs, max_blocks_per_seq] virtual block IDs
  const int32_t* token_to_seq;     // [num_tokens]
  const int32_t* positions;        // [num_tokens]
  int32_t num_tokens;
  int32_t max_blocks_per_seq;
  int32_t block_size;
  int32_t ratio;                   // 1 or 2
  int32_t dim;                     // 512 or 128 (multiple of 64)
  int32_t dcp_size;                // 1, 2, 4, 8
  int32_t dcp_rank;                // [0, dcp_size)
  int32_t virtual_dummy_block;
  int32_t phys_dummy_block;
} OnecatPagedLatentInt8WriteDesc;

OnecatStatus onecat_attn_paged_latent_write_int8(
    const OnecatPagedLatentInt8WriteDesc* desc, OnecatStream stream);

OnecatStatus onecat_kv_block_copy_bytes(void* cache_bytes,
                                        const int32_t* src_vblocks,
                                        const int32_t* dst_vblocks,
                                        int32_t num_pairs,
                                        int32_t bytes_per_block,
                                        int32_t dcp_size, int32_t dcp_rank,
                                        int32_t virtual_dummy_block,
                                        int32_t phys_dummy_block,
                                        OnecatStream stream);

// Generic paged KV block gather (is_scatter == 0: paged -> contiguous) or
// scatter (is_scatter == 1: contiguous -> paged) for cross-node PD KV transfer.
typedef struct OnecatKvBlockTransferDesc {
  void* cache_bytes;         // [phys_blocks, bytes_per_block] paged cache buffer
  void* linear_bytes;        // [num_blocks, bytes_per_block] contiguous staging buffer
  const int32_t* phys_blocks;  // [num_blocks] local physical block IDs (< 0 skipped)
  int32_t num_blocks;
  int32_t bytes_per_block;
  int32_t is_scatter;        // 0: paged -> linear; 1: linear -> paged
} OnecatKvBlockTransferDesc;

OnecatStatus onecat_kv_block_transfer_bytes(
    const OnecatKvBlockTransferDesc* desc, OnecatStream stream);

// ---- DCP-Sharded INT8 HMMA884 MLA Indexer + Two-Stage Candidate Pruning ----

typedef struct OnecatMlaIndexInt8Desc {
  const void* q_idx_fp16;          // [num_rows, idx_heads, 128] or [dcp_size, num_rows, H/dcp, 128]
  const void* k_idx_cache_i8;      // [phys_blocks, page_size_comp, 128] INT8
  const float* k_idx_scales_fp32;  // [phys_blocks, page_size_comp, 2] FP32
  const float* q_weights_fp32;     // [num_rows, idx_heads] or [dcp_size, num_rows, H/dcp]
  const int32_t* block_table;      // [num_seqs, max_blocks_per_seq] virtual block IDs
  const int32_t* token_to_seq;     // [num_rows]
  const int32_t* positions;        // [num_rows]
  const int32_t* cand_blocks;      // Optional [num_rows, num_cand_blocks] global 8-tok block IDs
  void* out_scores_fp16;           // [num_rows, score_stride] FP16
  void* out_blk_max_fp16;          // Optional [num_rows, score_stride / 8] FP16 (ratio == 1)
  int32_t* out_owned_lb;           // Mode A: [num_seqs, max_owned_blocks] compacted logical blocks
  int32_t* out_owned_counts;       // Mode A: [num_seqs] count of owned logical blocks
  int32_t num_seqs;
  int32_t num_rows;
  int32_t idx_heads;               // 4, 8, or 32
  int32_t page_size_comp;          // block_size / ratio (8 or 16)
  int32_t max_blocks_per_seq;
  int32_t max_owned_blocks;
  int32_t ratio;                   // 1 or 2
  int32_t max_comp_len;
  int32_t score_stride;
  int32_t num_cand_blocks;         // Mode B count (e.g. 2048); 0 in Mode A
  int32_t dcp_size;                // 1, 2, 4, 8
  int32_t dcp_rank;                // [0, dcp_size)
  int32_t virtual_dummy_block;
  int32_t phys_dummy_block;
  int32_t q_is_ag_layout;          // 0: [num_rows, H, 128]; 1: [dcp_size, num_rows, H/dcp, 128]
} OnecatMlaIndexInt8Desc;

OnecatStatus onecat_attn_mla_index_score_int8_dcp(
    OnecatSession sess, const OnecatMlaIndexInt8Desc* desc,
    OnecatStream stream);

typedef struct OnecatMlaTopkLocalDesc {
  const void* scores_fp16;         // [num_rows, score_stride] FP16
  const int32_t* token_to_seq;     // [num_rows]
  const int32_t* positions;        // [num_rows]
  const int32_t* owned_lb;         // Mode A: [num_seqs, max_owned_blocks]
  const int32_t* owned_counts;     // Mode A: [num_seqs]
  const int32_t* cand_blocks;      // Mode B: [num_rows, num_cand_blocks] (NULL in Mode A)
  int32_t* out_topk_i32;           // Optional [num_rows, topk] global IDs (-1 padded)
  uint64_t* out_pairs_u64;         // Optional [num_rows, topk] packed (ordered_u16 << 32 | id)
  int32_t num_rows;
  int32_t score_stride;
  int32_t max_owned_blocks;
  int32_t page_size_comp;          // 8 or 16 (tokens), or 2 (8-tok blocks when elem_group_size == 8)
  int32_t ratio;                   // 1 or 2
  int32_t elem_group_size;         // 1 (tokens) or 8 (8-tok candidate blocks)
  int32_t num_cand_blocks;         // Mode B count (0 in Mode A)
  int32_t topk;                    // 512 or 2048
} OnecatMlaTopkLocalDesc;

OnecatStatus onecat_attn_mla_index_topk_local(
    const OnecatMlaTopkLocalDesc* desc, OnecatStream stream);

typedef struct OnecatMlaTopkMergeDesc {
  const uint64_t* gathered_pairs_u64;  // [dcp_size, num_rows, topk]
  int32_t* out_topk_i32;               // [num_rows, topk] global IDs (-1 padded)
  int32_t num_rows;
  int32_t dcp_size;                    // 2, 4, 8
  int32_t topk;                        // 512 or 2048
  int32_t sort_ascending;              // 1: sort valid global IDs ascending
} OnecatMlaTopkMergeDesc;

OnecatStatus onecat_attn_mla_index_topk_merge(
    const OnecatMlaTopkMergeDesc* desc, OnecatStream stream);

// ---- DCP-Sharded INT8 MLA Attention + FP32 LSE / Sink / InvRoPE Combine ----

typedef struct OnecatMlaDcpInt8AttnDesc {
  const void* q_fp16;              // [dcp_size, num_tokens, local_q_heads, 512] FP16
  const void* win_ring_fp16;       // [total_slots, win_ring_len, 512] FP16
  const void* kv_normed_fp16;      // Optional [total_step_tokens, 512] FP16 (prefill wp >= first_pos)
  const void* comp_cache_i8;       // Optional [phys_blocks, comp_bs, 512] INT8
  const float* comp_scales_fp32;   // Optional [phys_blocks, comp_bs, 8] FP32
  const int32_t* block_table;      // [num_seqs, max_blocks_per_seq] virtual block IDs
  const int32_t* token_to_seq;     // [num_tokens] (current chunk slice)
  const int32_t* query_start_loc;  // [num_seqs + 1] (full step)
  const int32_t* state_slots;      // [num_seqs]
  const int32_t* positions;        // [total_step_tokens] (full step; chunk begins at token_offset)
  const int32_t* topk_indices;     // Optional [num_tokens, topk] global comp indices
  void* out_local_fp16;            // [dcp_size] slots @ peer_stride_bytes: [num_tokens, local_q_heads, 512]
  float* lse_local_fp32;           // [dcp_size] slots @ peer_stride_bytes: [num_tokens, local_q_heads]
  void* workspace;                 // Split-K scratch
  size_t workspace_bytes;
  int64_t peer_stride_bytes;
  int32_t num_tokens;
  int32_t token_offset;
  int32_t local_q_heads;
  int32_t head_dim;
  int32_t max_blocks_per_seq;
  int32_t block_size;
  int32_t ratio;                   // 0, 1, or 2
  int32_t window_size;             // 128
  int32_t win_ring_len;            // 144
  int32_t topk;                    // 512 (or 0 when ratio == 0)
  int32_t dcp_size;                // 1, 2, 4, 8
  int32_t dcp_rank;                // [0, dcp_size)
  int32_t virtual_dummy_block;
  int32_t phys_dummy_block;
  float softmax_scale;
} OnecatMlaDcpInt8AttnDesc;

OnecatStatus onecat_attn_mla_dcp_int8(OnecatSession sess,
                                      const OnecatMlaDcpInt8AttnDesc* desc,
                                      OnecatStream stream);

// Direct-P2P fused DCP INT8 MLA attention: exchanges Q and O+LSE directly over
// local full-mesh NVLink inside the kernel (zero AG Q / A2A O+LSE launches or
// staging HBM traffic). `desc->q_fp16` is this rank's local Q slice;
// `desc->out_local_fp16` & `desc->lse_local_fp32` receive all peer partials.
OnecatStatus onecat_attn_mla_dcp_int8_p2p(
    OnecatSession sess, OnecatComm comm,
    const OnecatMlaDcpInt8AttnDesc* desc, OnecatStream stream);

typedef struct OnecatMlaDcpCombineDesc {
  const void* out_partials_fp16;   // Shard 0 base (stride peer_stride_bytes across shards)
  const float* lse_partials_fp32;  // Shard 0 LSE base (stride peer_stride_bytes across shards)
  const float* attn_sink_fp32;     // [num_q_heads] FP32
  const float* cos_sin_cache;      // Optional [max_position, 64] FP32
  const int32_t* positions;        // [num_tokens] (current chunk slice)
  void* out_fp16;                  // [num_tokens, H, 512] or [2, out_group_stride_tokens, 8, 512]
  int64_t peer_stride_bytes;
  int32_t num_tokens;
  int32_t num_q_heads;
  int32_t head_dim;
  int32_t num_shards;
  int32_t max_position;
  int32_t group2_layout;
  int32_t out_group_stride_tokens;
  int32_t out_token_offset;
} OnecatMlaDcpCombineDesc;

OnecatStatus onecat_attn_mla_dcp_combine_invrope(
    const OnecatMlaDcpCombineDesc* desc, OnecatStream stream);

// ---- DCP-Sharded Token-Sparse MQA/GQA Paged Attention + Exact FP32 LSE ----

typedef struct OnecatDcpTokenSparseMqaDesc {
  const void* q;                   // [num_tokens, num_q_heads, head_dim] FP16
                                   // or [dcp_size, num_tokens, num_q_heads, head_dim] if q_is_ag_layout != 0
  const void* k_cache;             // [phys_blocks, block_size, num_kv_heads, head_dim] (FP16/FP8/INT8)
  const void* v_cache;             // [phys_blocks, block_size, num_kv_heads, head_dim] (FP16/FP8/INT8)
  const float* k_scales;           // Optional [phys_blocks, block_size, num_kv_heads] FP32 (FP8/INT8 KV)
  const float* v_scales;           // Optional [phys_blocks, block_size, num_kv_heads] FP32 (FP8/INT8 KV)
  const int32_t* block_table;      // [num_seqs, max_blocks_per_seq] virtual block IDs
  const int32_t* topk_tokens;      // [num_tokens, topk_stride] selected logical token positions (-1 padded)
  const int32_t* token_to_seq;     // Optional [num_tokens] (NULL -> tok / max_q_len if max_q_len > 0 else tok)
  const int32_t* seq_lens;         // [num_seqs] total KV length per sequence
  const int32_t* query_positions;  // Optional [num_tokens] causal max position per query (NULL -> seq_lens only)
  void* out_local;                 // [num_tokens, num_q_heads, head_dim] FP16 (or [dcp_size] slots @ peer_stride_bytes)
  float* lse_local;                // [num_tokens, num_q_heads] FP32 (optional if dcp_size == 1; -INF when 0 keys)
  void* workspace;                 // Optional Split-K FP32 scratch
  size_t workspace_bytes;
  int64_t peer_stride_bytes;       // 0 = contiguous; >0 = byte stride per sub-rank slot when q_is_ag_layout != 0
  int32_t num_seqs;
  int32_t num_tokens;
  int32_t max_q_len;               // Used when token_to_seq == NULL
  int32_t top_k;                   // Selected logical token indices per query (e.g. 64..2048)
  int32_t topk_stride;             // Row stride in topk_tokens (<= 0 defaults to top_k)
  int32_t max_blocks_per_seq;
  int32_t num_q_heads;             // Q heads per rank group (e.g. 4 on TP4, 16 on TP1)
  int32_t num_kv_heads;            // KV heads (e.g. 1 for MQA-1; general GQA num_q_heads % num_kv_heads == 0)
  int32_t head_dim;                // 256
  int32_t block_size;              // Paged KV block size (typically 16)
  int32_t dcp_size;                // Power of 2 (1, 2, 4, ...)
  int32_t dcp_rank;                // [0, dcp_size)
  int32_t virtual_dummy_block;     // Reserved CUDA-Graph virtual dummy block (<= 0 disables)
  int32_t phys_dummy_block;        // Local physical dummy block mapped from virtual_dummy_block
  int32_t q_is_ag_layout;          // 0: flat [M, Hq, D]; 1: AllGathered [dcp_size, M, Hq, D] + strided peer outputs
  float softmax_scale;
  OnecatKvCodec kv_codec;          // ONECAT_KV_FP16, ONECAT_KV_FP8_E4M3, or ONECAT_KV_INT8_PER_TOKEN_HEAD
} OnecatDcpTokenSparseMqaDesc;

OnecatStatus onecat_attn_dcp_token_sparse_mqa(
    const OnecatDcpTokenSparseMqaDesc* desc, OnecatStream stream);

// ---- LayerNorm, DSA Indexer Prep & DCP MQA/GQA Paged KV Write ----

typedef struct OnecatLayerNormDesc {
  const void* input;   // [num_tokens, hidden_size] FP16
  const void* weight;  // [hidden_size] FP16
  const void* bias;    // Optional [hidden_size] FP16 (NULL = zero bias)
  void* output;        // [num_tokens, hidden_size] FP16 (may alias input)
  int32_t num_tokens;
  int32_t hidden_size;
  float eps;           // e.g. 1e-6f
} OnecatLayerNormDesc;

OnecatStatus onecat_layernorm_fp16(const OnecatLayerNormDesc* desc,
                                   OnecatStream stream);

typedef struct OnecatDsaIndexerPrepDesc {
  const void* k_raw_fp16;          // [num_tokens, 128] FP16
  const void* k_norm_weight_fp16;  // [128] FP16 (LayerNorm weight)
  const void* k_norm_bias_fp16;    // Optional [128] FP16 (LayerNorm bias)
  const void* weights_raw_fp16;    // Optional [num_tokens, idx_heads] FP16
  void* k_cache_i8;                // [phys_blocks, page_size, 128] INT8 (matches mla_indexer_v4)
  float* k_scales_fp32;            // [phys_blocks, page_size, 2] FP32 (per-64-group symmetric INT8 scale)
  float* q_weights_out_fp32;       // Optional [num_tokens, idx_heads] FP32 (scaled by weights_scale)
  const int32_t* block_table;      // [num_seqs, max_blocks_per_seq] virtual block IDs
  const int32_t* token_to_seq;     // [num_tokens]
  const int32_t* positions;        // [num_tokens]
  int32_t num_tokens;
  int32_t idx_heads;               // e.g. 4, 8, or 32
  int32_t max_blocks_per_seq;
  int32_t block_size;              // Paged KV block size (e.g. 16 or 64)
  int32_t dcp_size;                // Power of 2 (1, 2, 4, 8)
  int32_t dcp_rank;                // [0, dcp_size)
  int32_t virtual_dummy_block;     // Reserved CUDA-Graph virtual dummy block (<= 0 disables)
  int32_t phys_dummy_block;        // Local physical dummy block mapped from virtual_dummy_block
  float norm_eps;                  // e.g. 1e-6f
  float weights_scale;             // e.g. (head_dim * idx_heads)^(-0.5)
} OnecatDsaIndexerPrepDesc;

OnecatStatus onecat_dsa_indexer_prep_int8(const OnecatDsaIndexerPrepDesc* desc,
                                          OnecatStream stream);

typedef struct OnecatDcpMqaKvWriteDesc {
  const void* k_src_fp16;          // [num_tokens, num_kv_heads * head_dim] FP16 (strided via k_row_stride)
  const void* v_src_fp16;          // [num_tokens, num_kv_heads * head_dim] FP16 (strided via v_row_stride)
  void* k_cache;                   // [phys_blocks, block_size, num_kv_heads, head_dim] (FP16/FP8/INT8; matches dcp_token_sparse_mqa)
  void* v_cache;                   // Same layout as k_cache (matches dcp_token_sparse_mqa)
  float* k_scales;                 // FP8/INT8: [phys_blocks, block_size, num_kv_heads] FP32 (matches dcp_token_sparse_mqa); FP16: NULL
  float* v_scales;                 // Same layout as k_scales
  const int32_t* block_table;      // [num_seqs, max_blocks_per_seq] virtual block IDs
  const int32_t* token_to_seq;     // [num_tokens]
  const int32_t* positions;        // [num_tokens]
  int32_t num_tokens;
  int32_t k_row_stride;            // Elements per token in k_src_fp16 (<= 0 => num_kv_heads * head_dim)
  int32_t v_row_stride;            // Elements per token in v_src_fp16 (<= 0 => num_kv_heads * head_dim)
  int32_t num_kv_heads;            // KV heads (e.g. 1 for MQA-1)
  int32_t head_dim;                // Head dimension (e.g. 256)
  int32_t max_blocks_per_seq;
  int32_t block_size;
  int32_t dcp_size;
  int32_t dcp_rank;
  int32_t virtual_dummy_block;     // Reserved CUDA-Graph virtual dummy block (<= 0 disables)
  int32_t phys_dummy_block;
  int32_t kv_codec;                // OnecatKvCodec: ONECAT_KV_FP16, ONECAT_KV_FP8_E4M3, ONECAT_KV_INT8_PER_TOKEN_HEAD
  float fp8_amax_floor;            // e.g. 0.0f or 1e-10f
} OnecatDcpMqaKvWriteDesc;

OnecatStatus onecat_dcp_mqa_kv_write(const OnecatDcpMqaKvWriteDesc* desc,
                                     OnecatStream stream);

#ifdef __cplusplus
}
#endif

#endif  // ONECAT_OPS_ATTENTION_MLA_H
