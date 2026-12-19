// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Attention (RoPE, KV Codecs, Flash-V100, QSA, MLA,
// DSpark) SM70 Kernel C ABI.
// STRICT HYGIENE: 100% pure C. Zero CUDA / cuBLAS / NCCL / Torch / Python headers.
#pragma once

#include "onecat/types.h"

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Family 3: Attention (RoPE FP64 Cache, KV Codecs, Flash-V100, QSA, MLA)
// ============================================================================

// Precomputes cos/sin cache in chunked FP64 to prevent 1M-context drift
// (#1800).
OnecatStatus onecat_rope_init_fp64_cache(void* cos_sin_cache_fp32,
                                         int32_t max_position,
                                         int32_t rotary_dim, double rope_theta,
                                         double yarn_factor,
                                         OnecatStream stream);

// Extended FP64 RoPE cache initializer honoring explicit YaRN
// `original_max_position_embeddings` (`yarn_original_max_position > 0`) so
// `--max-context` only sizes table rows without shifting the YaRN correction
// range (#1935). Pass 0 to fall back to `max_position / yarn_factor`.
OnecatStatus onecat_rope_init_fp64_cache_ex(
    void* cos_sin_cache_fp32, int32_t max_position, int32_t rotary_dim,
    double rope_theta, double yarn_factor, int32_t yarn_original_max_position,
    OnecatStream stream);

typedef struct OnecatQkNormRopeKvDesc {
  void* q;  // [num_tokens, num_q_heads, head_dim] FP16 (in-place norm+rope)
  void* k;  // [num_tokens, num_kv_heads, head_dim] FP16
  const void* v;                // [num_tokens, num_kv_heads, head_dim] FP16
  const void* q_norm_w;         // Optional [head_dim] FP16
  const void* k_norm_w;         // Optional [head_dim] FP16
  const void* cos_sin_cache;    // [max_pos, rotary_dim] FP32 (cos then sin)
  const int32_t* positions;     // [num_tokens]
  const int32_t* slot_mapping;  // [num_tokens] physical slot index in KV cache
  void* k_cache;   // [num_blocks, block_size, num_kv_heads, head_dim]
  void* v_cache;   // [num_blocks, block_size, num_kv_heads, head_dim]
  void* k_scales;  // Optional [num_blocks, block_size, num_kv_heads] FP32
                   // (INT8/FP8 KV)
  void* v_scales;  // Optional [num_blocks, block_size, num_kv_heads] FP32
  int32_t num_tokens;
  int32_t num_q_heads;
  int32_t num_kv_heads;
  int32_t head_dim;
  int32_t rotary_dim;  // <= head_dim (supports partial rotary factor, e.g. 64
                       // of 256!)
  int32_t block_size;
  float rms_eps;
  bool gemma_norm;         // true for Qwen3.5/3.8/4 (1 + w)
  bool neox_style;         // true = split-half NeoX, false = interleaved
  OnecatKvCodec kv_codec;  // FP16 or INT8_PER_TOKEN_HEAD or FP8_E4M3
} OnecatQkNormRopeKvDesc;

OnecatStatus onecat_qk_norm_rope_kv_write(const OnecatQkNormRopeKvDesc* desc,
                                          OnecatStream stream);

typedef struct OnecatQkNormMropeKvDesc {
  void* q;  // [num_tokens, num_q_heads, head_dim] FP16 (in-place norm+mrope)
  void* k;  // [num_tokens, num_kv_heads, head_dim] FP16
  const void* v;                   // [num_tokens, num_kv_heads, head_dim] FP16
  const void* q_norm_w;            // Optional [head_dim] FP16
  const void* k_norm_w;            // Optional [head_dim] FP16
  const void* cos_sin_cache;       // Optional [max_pos, rotary_dim] FP32
  const int32_t* mrope_positions;  // [num_tokens, 3] INT32 ([T, H, W])
  const int32_t* slot_mapping;     // Optional [num_tokens] physical KV slot
  void* k_cache;   // [num_blocks, kv_block_size, num_kv_heads, head_dim]
  void* v_cache;   // [num_blocks, kv_block_size, num_kv_heads, head_dim]
  void* k_scales;  // Optional [num_blocks, kv_block_size, num_kv_heads] FP32
  void* v_scales;  // Optional [num_blocks, kv_block_size, num_kv_heads] FP32
  double rope_theta;               // Used when cos_sin_cache == NULL
  int32_t mrope_section[3];        // [sec_t, sec_h, sec_w], sum == rotary_dim/2
  int32_t num_tokens;
  int32_t num_q_heads;
  int32_t num_kv_heads;
  int32_t head_dim;
  int32_t rotary_dim;     // <= head_dim, even (supports partial rotary dim)
  int32_t qkv_stride;     // Optional row stride in elems (<= 0 = contiguous)
  int32_t kv_block_size;  // KV cache page/block size
  float eps;
  OnecatKvCodec kv_codec;  // FP16, INT8_PER_TOKEN_HEAD, or FP8_E4M3
  bool gemma_norm;         // true for Qwen3.5/3.8/4 (1 + w)
  bool neox_style;         // true = split-half NeoX, false = interleaved pairs
  bool interleaved_mrope;  // true = [T,H,W,...], false = contiguous [T..H..W..]
} OnecatQkNormMropeKvDesc;

OnecatStatus onecat_attn_qk_norm_mrope_kv_write(
    const OnecatQkNormMropeKvDesc* desc, OnecatStream stream);

typedef struct OnecatPagedAttnDesc {
  const void* q;         // [num_tokens, num_q_heads, head_dim] FP16
  const void* k_cache;   // [num_blocks, block_size, num_kv_heads, head_dim]
  const void* v_cache;   // [num_blocks, block_size, num_kv_heads, head_dim]
  const void* k_scales;  // Optional FP32 per-token-head scales (for INT8 KV)
  const void* v_scales;  // Optional FP32 per-token-head scales
  const int32_t* block_table;  // [num_seqs, max_blocks_per_seq]
  const int32_t* seq_lens;     // [num_seqs] total KV length per seq (including
                               // current tokens)
  const int32_t* query_start_loc;  // [num_seqs + 1] cumulative query offsets
  void* output;                    // [num_tokens, num_q_heads, head_dim] FP16
  void* workspace;                 // Scratch for Split-K / staged FP16 gather
  size_t workspace_bytes;
  int32_t num_seqs;
  int32_t num_tokens;
  int32_t max_q_len;
  int32_t max_kv_len;
  int32_t max_blocks_per_seq;
  int32_t num_q_heads;
  int32_t num_kv_heads;
  int32_t head_dim;
  int32_t block_size;
  int32_t sliding_window;  // <= 0 disables sliding window
  float softmax_scale;
  OnecatKvCodec kv_codec;
  bool is_causal;
} OnecatPagedAttnDesc;

// Unified Flash-V100 Paged Attention (handles Prefill, Chunked Prefill, Verify
// & Decode).
OnecatStatus onecat_paged_attention(OnecatSession sess,
                                    const OnecatPagedAttnDesc* desc,
                                    OnecatStream stream);

OnecatStatus onecat_paged_attention_gated_fp16(OnecatSession sess,
                                               const OnecatPagedAttnDesc* desc,
                                               const void* gate,
                                               OnecatStream stream);

// QSA Paged Indexer Scorer — 4-warp zero-spill SM70 kernel (#1789 fix baked
// in!).
typedef struct OnecatQsaScorerDesc {
  const void* q_idx;            // [num_rows, idx_heads, idx_dim] FP16
  const void* k_idx_cache;      // [num_blocks, page_size, 1, idx_dim] FP16
  const int32_t* block_table;   // [num_seqs, max_pages]
  const int32_t* token_to_seq;  // [num_rows]
  const int32_t* seq_lens;      // [num_seqs]
  float* out_scores;            // [num_rows, max_pages_scored] FP32
  int32_t* out_topk_indices;  // [num_rows, topk] INT32 (optional if topk == 0)
  int32_t num_rows;
  int32_t idx_heads;
  int32_t idx_dim;
  int32_t page_size;
  int32_t max_pages;
  int32_t topk;
} OnecatQsaScorerDesc;

OnecatStatus onecat_qsa_index_score(OnecatSession sess,
                                    const OnecatQsaScorerDesc* desc,
                                    OnecatStream stream);

OnecatStatus onecat_qsa_index_score_gated(OnecatSession sess,
                                          const OnecatQsaScorerDesc* desc,
                                          int32_t min_sparse_cblocks,
                                          OnecatStream stream);

OnecatStatus onecat_qsa_index_score_sharded(OnecatSession sess,
                                            const OnecatQsaScorerDesc* desc,
                                            int32_t min_sparse_cblocks,
                                            int32_t shard_rank,
                                            int32_t shard_count,
                                            OnecatStream stream);

// Qwen4 QSA Sparse Paged Attention (attends over topk selected KV pages per
// query).
typedef struct OnecatQsaSparseAttnDesc {
  const void* q;         // [num_tokens, num_q_heads, head_dim] FP16
  const void* k_cache;   // [num_blocks, block_size, num_kv_heads, head_dim]
  const void* v_cache;   // [num_blocks, block_size, num_kv_heads, head_dim]
  const void* k_scales;  // Optional FP32 per-token-head scales (INT8 KV)
  const void* v_scales;  // Optional FP32 per-token-head scales
  const int32_t* block_table;      // [num_seqs, max_blocks_per_seq]
  const int32_t* topk_pages;       // [num_tokens, topk_num_pages] logical page
                                   // indices (-1 padded)
  const int32_t* token_to_seq;     // [num_tokens]
  const int32_t* seq_lens;         // [num_seqs]
  const int32_t* query_positions;  // [num_tokens] causal position per query
  void* output;                    // [num_tokens, num_q_heads, head_dim] FP16
  void* workspace;
  size_t workspace_bytes;
  int32_t num_seqs;
  int32_t num_tokens;
  int32_t topk_num_pages;
  int32_t max_blocks_per_seq;
  int32_t num_q_heads;
  int32_t num_kv_heads;
  int32_t head_dim;
  int32_t block_size;
  float softmax_scale;
  OnecatKvCodec kv_codec;
} OnecatQsaSparseAttnDesc;

OnecatStatus onecat_qsa_sparse_attention(OnecatSession sess,
                                         const OnecatQsaSparseAttnDesc* desc,
                                         OnecatStream stream);

typedef struct OnecatQsaPreIndexDesc {
  const void* qk_raw;
  const void* q_norm_w;
  const void* k_norm_w;
  const void* cos_sin_cache;
  const int32_t* positions;
  const int32_t* query_start_loc;
  const int32_t* block_table;
  const int32_t* state_slots;
  const int32_t* out_state_slots;
  void* raw_k_ring;
  void* k_idx_cache;
  void* q_idx_out;
  int32_t num_seqs;
  int32_t num_tokens;
  int32_t idx_heads;
  int32_t idx_dim;
  int32_t rotary_dim;
  int32_t page_size_idx;
  int32_t max_pages;
  float rms_eps;
  bool compute_q;
  bool write_ring;
} OnecatQsaPreIndexDesc;

OnecatStatus onecat_attn_qsa_pre_index_fp16(
    const OnecatQsaPreIndexDesc* desc, OnecatStream stream);

typedef struct OnecatQsaTopkPagesDesc {
  const float* scores;
  const int32_t* token_to_seq;
  const int32_t* query_positions;
  const int32_t* seq_lens;
  int32_t* out_topk_pages;
  int32_t num_seqs;
  int32_t num_tokens;
  int32_t max_pages;
  int32_t page_size_idx;
  int32_t block_size;
  int32_t topk_num_pages;
  int32_t min_sparse_kv_len;  // <= 0 disables gating
} OnecatQsaTopkPagesDesc;

OnecatStatus onecat_attn_qsa_scores_to_topk_pages(
    const OnecatQsaTopkPagesDesc* desc, OnecatStream stream);

OnecatStatus onecat_qsa_scores_to_topk_pages_gated(
    const OnecatQsaTopkPagesDesc* desc, OnecatStream stream);

OnecatStatus onecat_qsa_topk_pages_local_sharded(
    const OnecatQsaTopkPagesDesc* desc, void* out_local_pairs,
    int32_t shard_rank, int32_t shard_count, OnecatStream stream);

OnecatStatus onecat_qsa_topk_pages_merge_sharded(
    const OnecatQsaTopkPagesDesc* desc, const void* gathered_pairs,
    int32_t shard_count, OnecatStream stream);

OnecatStatus onecat_qsa_sparse_decode_gated(
    OnecatSession sess, const OnecatQsaSparseAttnDesc* desc, const void* q_gate,
    int32_t min_sparse_kv_len, OnecatStream stream);

OnecatStatus onecat_qsa_sparse_prefill_union_d256_fp16(
    OnecatSession sess, const OnecatQsaSparseAttnDesc* desc, const void* q_gate,
    OnecatStream stream);

typedef struct OnecatQsaDenseDecodeDesc {
  const void* q;
  const void* k_cache;
  const void* v_cache;
  const int32_t* block_table;
  const int32_t* token_to_seq;
  const int32_t* seq_lens;
  const int32_t* query_positions;
  const void* q_gate;
  void* output;
  void* workspace;
  size_t workspace_bytes;
  int32_t num_seqs;
  int32_t num_tokens;
  int32_t max_blocks_per_seq;
  int32_t num_q_heads;
  int32_t num_kv_heads;
  int32_t block_size;
  float softmax_scale;
  int32_t max_dense_kv_len;
} OnecatQsaDenseDecodeDesc;

OnecatStatus onecat_qsa_dense_decode_g4_m8_fp16(
    const OnecatQsaDenseDecodeDesc* desc, OnecatStream stream);

typedef struct OnecatSpecPagedGqaDesc {
  const void* q;
  const void* k_cache;
  const void* v_cache;
  const int32_t* block_table;
  const int32_t* seq_lens;
  void* output;
  void* workspace;
  size_t workspace_bytes;
  int32_t num_seqs;
  int32_t max_blocks_per_seq;
  int32_t num_q_heads;
  int32_t num_kv_heads;
  int32_t block_size;
  int32_t sliding_window;
  float softmax_scale;
  bool is_causal;
} OnecatSpecPagedGqaDesc;

OnecatStatus onecat_spec_paged_gqa_fp16(const OnecatSpecPagedGqaDesc* desc,
                                        OnecatStream stream);

typedef struct OnecatQsaFusedPrepDesc {
  void* q;
  void* k;
  const void* v;
  const void* q_norm_w;
  const void* k_norm_w;
  const void* cos_sin_cache;
  const int32_t* positions;
  const int32_t* slot_mapping;
  void* k_cache;
  void* v_cache;
  const void* qk_raw;
  const void* idx_q_norm_w;
  const void* idx_k_norm_w;
  const int32_t* query_start_loc;
  const int32_t* block_table;
  const int32_t* state_slots;
  const int32_t* out_state_slots;
  void* raw_k_ring;
  void* k_idx_cache;
  void* q_idx_out;
  int32_t num_seqs;
  int32_t num_tokens;
  int32_t num_q_heads;
  int32_t num_kv_heads;
  int32_t idx_heads;
  int32_t page_size_idx;
  int32_t max_pages;
  float rms_eps;
  bool gemma_norm;
  bool compute_q;
} OnecatQsaFusedPrepDesc;

OnecatStatus onecat_qsa_qk_norm_rope_kv_write_and_pre_index_fp16(
    const OnecatQsaFusedPrepDesc* desc, OnecatStream stream);

OnecatStatus onecat_qsa_qk_norm_rope_kv_write_and_pre_index_quant(
    const OnecatQsaFusedPrepDesc* desc, OnecatKvCodec kv_codec,
    float* k_scales, float* v_scales, OnecatStream stream);

typedef struct OnecatSpecCtxKvWriteDesc {
  const void* ctx_kv_all;
  const void* const* k_norm_ptrs;
  void* const* k_cache_ptrs;
  void* const* v_cache_ptrs;
  const void* cos_sin_cache;
  const int32_t* positions;
  const int32_t* slot_mapping;
  int32_t num_layers;  // <= 0 defaults to 5
  int32_t num_tokens;
  int32_t num_kv_heads;
  float rms_eps;
} OnecatSpecCtxKvWriteDesc;

OnecatStatus onecat_spec_ctx_kv_norm_rope_write(
    const OnecatSpecCtxKvWriteDesc* desc, OnecatStream stream);

// ---- MLA Indexer, Latent Cache, Attention & Speculative Draft Attn ----
typedef struct OnecatMlaIndexerDesc {
  const void* q_idx;            // [num_rows, idx_heads, idx_dim] FP16
  const void* k_idx_cache;      // [num_blocks, page_size, idx_dim] FP16 or INT8
  const void* q_weights;        // [num_rows, idx_heads] FP32 head weights
  const int32_t* block_table;   // [num_seqs, max_pages]
  const int32_t* token_to_seq;  // [num_rows]
  const int32_t* seq_lens;      // [num_seqs]
  float* out_scores;            // [num_rows, max_kv_len] FP32
  int32_t* out_topk_indices;    // Optional [num_rows, topk] INT32
  int32_t num_rows;
  int32_t idx_heads;
  int32_t idx_dim;
  int32_t page_size;
  int32_t max_pages;
  int32_t max_kv_len;
  int32_t topk;
} OnecatMlaIndexerDesc;

OnecatStatus onecat_mla_index_score(OnecatSession sess,
                                    const OnecatMlaIndexerDesc* desc,
                                    OnecatStream stream);

OnecatStatus onecat_rope_init_cache(float* cos_sin_cache_fp32,
                                    int32_t max_position, bool compressed,
                                    OnecatStream stream);

typedef struct OnecatRopeTailDesc {
  void* x_inout;
  const float* cos_sin_cache;
  const int32_t* positions;
  int32_t num_tokens;
  int32_t num_heads;
  int32_t head_dim;
  int32_t max_position;
  int32_t pos_offset;
  bool inverse;
} OnecatRopeTailDesc;

OnecatStatus onecat_rope_apply_tail64_fp16(const OnecatRopeTailDesc* desc,
                                           OnecatStream stream);

typedef struct OnecatC2PoolNormDesc {
  const float* kv_fp32;
  const float* score_fp32;
  const void* norm_w_fp16;
  const int32_t* positions;
  const int32_t* token_to_seq;
  const int32_t* query_start_loc;
  const int32_t* state_slots;
  float* partial_state_fp32;
  void* out_fp16;
  int32_t num_seqs;
  int32_t num_tokens;
  float eps;
} OnecatC2PoolNormDesc;

OnecatStatus onecat_attn_c2_pool_norm_fp16(const OnecatC2PoolNormDesc* desc,
                                           OnecatStream stream);

typedef struct OnecatPagedLatentWriteDesc {
  const void* src_fp16;
  void* kv_cache_fp16;
  const int32_t* block_table;
  const int32_t* token_to_seq;
  const int32_t* positions;
  int32_t num_tokens;
  int32_t max_blocks_per_seq;
  int32_t block_size;
  int32_t ratio;
  int32_t dim;
} OnecatPagedLatentWriteDesc;

OnecatStatus onecat_attn_paged_latent_write_fp16(
    const OnecatPagedLatentWriteDesc* desc, OnecatStream stream);

typedef struct OnecatMlaIndexPartialDesc {
  const void* q_idx_fp16;
  const void* k_idx_cache_fp16;
  const float* q_weights_fp32;
  const int32_t* block_table;
  const int32_t* token_to_seq;
  const int32_t* positions;
  void* out_scores;  // FP32 for partial, FP16 for partial_fp16
  int32_t num_rows;
  int32_t idx_heads;
  int32_t page_size_comp;
  int32_t max_blocks_per_seq;
  int32_t ratio;
  int32_t max_comp_len;
} OnecatMlaIndexPartialDesc;

OnecatStatus onecat_attn_mla_index_score_partial(
    OnecatSession sess, const OnecatMlaIndexPartialDesc* desc,
    OnecatStream stream);

typedef struct OnecatMlaTopkCausalDesc {
  const void* scores;  // FP32 or FP16 depending on entry point
  const int32_t* positions;
  int32_t* out_topk_i32;
  int32_t num_rows;
  int32_t ratio;
  int32_t max_comp_len;
  int32_t max_pages_cap;
  int32_t topk;
} OnecatMlaTopkCausalDesc;

OnecatStatus onecat_attn_mla_index_topk_causal(
    const OnecatMlaTopkCausalDesc* desc, OnecatStream stream);

typedef struct OnecatMlaAttnDesc {
  const void* q_fp16;
  const void* win_cache_fp16;
  const void* comp_cache_fp16;
  const int32_t* block_table;
  const int32_t* token_to_seq;
  const int32_t* positions;
  const int32_t* topk_indices;
  const float* attn_sink_fp32;
  const float* cos_sin_cache;  // Optional: invrope variant
  int32_t max_position;
  void* out_fp16;
  void* workspace;
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_q_heads;
  int32_t head_dim;  // <= 0 defaults to 512
  int32_t max_blocks_per_seq;
  int32_t block_size;
  int32_t ratio;
  int32_t window_size;
  int32_t topk;
  float softmax_scale;
} OnecatMlaAttnDesc;

OnecatStatus onecat_attn_mla_fp16(OnecatSession sess,
                                  const OnecatMlaAttnDesc* desc,
                                  OnecatStream stream);

OnecatStatus onecat_attn_mla_invrope_fp16(OnecatSession sess,
                                          const OnecatMlaAttnDesc* desc,
                                          OnecatStream stream);

OnecatStatus onecat_attn_mla_index_score_partial_fp16(
    OnecatSession sess, const OnecatMlaIndexPartialDesc* desc,
    OnecatStream stream);

OnecatStatus onecat_attn_mla_index_topk_causal_fp16(
    const OnecatMlaTopkCausalDesc* desc, OnecatStream stream);

typedef struct OnecatMlaPrepDesc {
  void* q_inout;
  const void* kv_raw_fp16;
  const void* kv_norm_w_fp16;
  void* win_cache_fp16;
  const float* cos_sin_cache;
  const int32_t* block_table;
  const int32_t* token_to_seq;
  const int32_t* positions;
  int32_t num_tokens;
  int32_t num_q_heads;
  int32_t head_dim;  // <= 0 defaults to 512
  int32_t max_blocks_per_seq;
  int32_t block_size;
  int32_t max_position;
  float norm_eps;
} OnecatMlaPrepDesc;

OnecatStatus onecat_attn_mla_prep_fp16(const OnecatMlaPrepDesc* desc,
                                       OnecatStream stream);

typedef struct OnecatSpecDraftPrepDesc {
  void* q_inout;               // draft_prep only (NULL for ctx_prep_ring)
  const void* kv_raw_fp16;
  const void* kv_norm_w_fp16;
  void* out_kv_fp16;           // ring_fp16 or query_kv_out
  const float* cos_sin_cache;
  const int32_t* state_slots;  // ctx_prep_ring only
  const int32_t* positions;
  int32_t count;               // count or num_tokens
  int32_t num_q_heads;         // draft_prep only
  int32_t head_dim;            // <= 0 defaults to 512
  int32_t ring_len;            // ctx_prep_ring only
  int32_t max_position;
  float norm_eps;
} OnecatSpecDraftPrepDesc;

OnecatStatus onecat_spec_ctx_prep_ring_fp16(const OnecatSpecDraftPrepDesc* desc,
                                            OnecatStream stream);

OnecatStatus onecat_spec_draft_prep_fp16(const OnecatSpecDraftPrepDesc* desc,
                                         OnecatStream stream);

typedef struct OnecatSpecDraftAttnDesc {
  const void* q_fp16;
  const void* ring_fp16;
  const void* query_kv_fp16;
  const int32_t* state_slots;
  const int32_t* anchor_positions;
  const float* attn_sink_fp32;
  const float* cos_sin_cache;
  void* out_fp16;
  int32_t num_seqs;
  int32_t block_size;
  int32_t ring_len;
  int32_t num_q_heads;  // <= 0 defaults to 16
  int32_t head_dim;     // <= 0 defaults to 512
  int32_t max_position;
  float softmax_scale;
} OnecatSpecDraftAttnDesc;

OnecatStatus onecat_spec_draft_attn_invrope_fp16(
    OnecatSession sess, const OnecatSpecDraftAttnDesc* desc,
    OnecatStream stream);

OnecatStatus onecat_attn_c2_save_verify_fp32(const float* kv_fp32,
                                             const float* score_fp32,
                                             float* hist_fp32,
                                             int32_t num_tokens,
                                             OnecatStream stream);

OnecatStatus onecat_attn_c2_commit_accept_fp32(
    const float* hist_fp32, const int32_t* state_slots,
    const int32_t* accept_idx, float* partial_state_fp32, int32_t num_seqs,
    int32_t verify_k, OnecatStream stream);

OnecatStatus onecat_kv_block_copy_fp16(void* cache_fp16,
                                       const int32_t* src_blocks,
                                       const int32_t* dst_blocks,
                                       int32_t num_pairs,
                                       int32_t elems_per_block,
                                       OnecatStream stream);

// ---- Relative-Bias Paged Attention, Log-Scaling Tau & Per-Head L2-Clip ----
OnecatStatus onecat_attn_log_scaling_tau(const int32_t* positions,
                                         float* out_tau_fp32,
                                         int32_t num_tokens, int32_t n_floor,
                                         float alpha, OnecatStream stream);

typedef struct OnecatQrClipScaleDesc {
  void* q_inout;               // [num_tokens, num_q_heads, head_dim] FP16
  void* r_inout;               // Optional [num_tokens, num_q_heads, d_rel] FP16
  const void* q_scale;         // Optional [num_q_heads, head_dim] or [num_q_heads] FP16
  const void* r_scale;         // Optional [num_q_heads, d_rel] or [num_q_heads] FP16
  const float* tau_fp32;       // Optional [num_tokens] FP32 (global layers only)
  int32_t num_tokens;
  int32_t num_q_heads;
  int32_t head_dim;
  int32_t d_rel;
  float qk_clip_threshold;
  float rel_clip_threshold;
  float eps;
  bool q_scale_per_head_only;
  bool r_scale_per_head_only;
} OnecatQrClipScaleDesc;

OnecatStatus onecat_attn_qr_l2_clip_scale(const OnecatQrClipScaleDesc* desc,
                                          OnecatStream stream);

typedef struct OnecatKvClipNormWriteDesc {
  const void* k;                 // [num_tokens, num_kv_heads, head_dim] FP16
  const void* v;                 // [num_tokens, num_kv_heads, head_dim] FP16
  const int32_t* slot_mapping;   // [num_tokens]
  void* k_cache;                 // [num_blocks, block_size, num_kv_heads, head_dim]
  void* v_cache;                 // [num_blocks, block_size, num_kv_heads, head_dim]
  float* k_scales;               // Optional per-(slot, kv_head) FP32 scale
  float* v_scales;               // Optional per-(slot, kv_head) FP32 scale
  int32_t num_tokens;
  int32_t num_kv_heads;
  int32_t head_dim;
  int32_t block_size;
  float qk_clip_threshold;
  float eps;
  bool normalize_v_no_gamma;
  OnecatKvCodec kv_codec;
} OnecatKvClipNormWriteDesc;

OnecatStatus onecat_attn_kv_clip_norm_write(
    const OnecatKvClipNormWriteDesc* desc, OnecatStream stream);

typedef struct OnecatRelPagedAttnDesc {
  const void* q;                   // [num_tokens, num_q_heads, head_dim] FP16
  const void* r;                   // Optional [num_tokens, num_q_heads, d_rel] FP16
  const void* rel_logits_proj;     // Optional [d_rel, rel_extent] FP16
  const void* k_cache;             // [num_blocks, block_size, num_kv_heads, head_dim]
  const void* v_cache;             // [num_blocks, block_size, num_kv_heads, head_dim]
  const float* k_scales;           // Optional
  const float* v_scales;           // Optional
  const int32_t* block_table;      // [num_seqs, max_blocks_per_seq]
  const int32_t* seq_lens;         // [num_seqs]
  const int32_t* query_start_loc;  // [num_seqs + 1]
  const void* gate;                // Optional [num_tokens, num_q_heads, head_dim] FP16
  const void* sinks;               // Optional [num_tokens, num_q_heads] FP16
  void* output;                    // [num_tokens, num_q_heads, head_dim] FP16
  void* workspace;                 // Scratch for Split-K decode
  size_t workspace_bytes;
  int32_t num_seqs;
  int32_t num_tokens;
  int32_t max_q_len;
  int32_t max_kv_len;
  int32_t max_blocks_per_seq;
  int32_t num_q_heads;
  int32_t num_kv_heads;
  int32_t head_dim;
  int32_t d_rel;
  int32_t rel_extent;
  int32_t block_size;
  int32_t sliding_window;
  float softmax_scale;
  OnecatKvCodec kv_codec;
} OnecatRelPagedAttnDesc;

OnecatStatus onecat_rel_paged_attention(OnecatSession sess,
                                        const OnecatRelPagedAttnDesc* desc,
                                        OnecatStream stream);

// ---- Decode Context Parallelism (DCP): Sharded KV Slot Map, Paged LSE & Combine ----
typedef struct OnecatDcpSlotMapDesc {
  const int32_t* virtual_slots;  // [num_tokens] virtual slot_mapping (or < 0)
  int32_t* phys_slots;           // [num_tokens] physical slot for this DCP rank (or -1)
  int32_t num_tokens;
  int32_t block_size;
  int32_t dcp_size;              // power-of-2 >= 2
  int32_t dcp_rank;              // [0, dcp_size)
  int32_t virtual_dummy_block;
  int32_t phys_dummy_block;
} OnecatDcpSlotMapDesc;

OnecatStatus onecat_attn_dcp_map_slots(const OnecatDcpSlotMapDesc* desc,
                                       OnecatStream stream);

typedef struct OnecatDcpPagedLseDesc {
  const void* q;                   // [dcp_size, num_tokens, local_q_heads, head_dim] FP16
  const void* k_cache;             // [phys_blocks, block_size, num_kv_heads, head_dim]
  const void* v_cache;             // [phys_blocks, block_size, num_kv_heads, head_dim]
  const float* k_scales;           // Optional FP32 [phys_blocks, block_size, num_kv_heads]
  const float* v_scales;           // Optional FP32 [phys_blocks, block_size, num_kv_heads]
  const int32_t* block_table;      // [num_seqs, max_blocks_per_seq] virtual block IDs
  const int32_t* topk_pages;       // Optional [num_tokens, topk_num_pages] (QSA sparse)
  const int32_t* seq_lens;         // [num_seqs]
  const int32_t* query_start_loc;  // [num_seqs + 1]
  const int32_t* query_positions;  // Optional [num_tokens] (used when topk_pages != NULL)
  void* out_local;                 // [dcp_size, num_tokens, local_q_heads, head_dim] FP16 (or strided)
  float* lse_local;                // [dcp_size, num_tokens, local_q_heads] FP32 (or strided)
  void* workspace;                 // Split-K partial scratch
  size_t workspace_bytes;
  int64_t peer_stride_bytes;       // 0 = contiguous separate arrays; >0 = byte stride per sub-rank
  int32_t num_seqs;
  int32_t num_tokens;
  int32_t max_q_len;
  int32_t max_kv_len;
  int32_t max_blocks_per_seq;
  int32_t topk_num_pages;
  int32_t dcp_size;
  int32_t dcp_rank;
  int32_t virtual_dummy_block;
  int32_t phys_dummy_block;
  int32_t local_q_heads;
  int32_t num_kv_heads;
  int32_t head_dim;
  int32_t block_size;
  float softmax_scale;
  OnecatKvCodec kv_codec;
  bool is_causal;
} OnecatDcpPagedLseDesc;

OnecatStatus onecat_attn_dcp_paged_lse(OnecatSession sess,
                                       const OnecatDcpPagedLseDesc* desc,
                                       OnecatStream stream);

typedef struct OnecatDcpLseCombineDesc {
  const void* out_partials;       // Shard 0 FP16 [num_tokens, num_q_heads, head_dim]
  const float* lse_partials;      // Shard 0 FP32 [num_tokens, num_q_heads]
  const void* peer_out_base;      // Optional shard 1 FP16 base (2-shard zero-copy fast path)
  const float* peer_lse_base;     // Optional shard 1 FP32 base
  const void* q_gate;             // Optional [num_tokens, num_q_heads, head_dim] FP16 sigmoid gate
  void* output;                   // [num_tokens, num_q_heads, head_dim] FP16
  int64_t peer_stride_bytes;      // Byte stride between shards when peer_out_base == NULL
  int32_t num_tokens;
  int32_t num_q_heads;
  int32_t head_dim;
  int32_t num_shards;             // dcp_size >= 2
} OnecatDcpLseCombineDesc;

OnecatStatus onecat_attn_dcp_lse_combine(const OnecatDcpLseCombineDesc* desc,
                                         OnecatStream stream);

#ifdef __cplusplus
}
#endif
