// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Speculative Decoding & GPU Sampling SM70 Kernel C ABI.
// STRICT HYGIENE: 100% pure C. Zero CUDA / cuBLAS / NCCL / Torch / Python headers.
#pragma once

#include "onecat/types.h"

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Family 6: Speculative Decoding & GPU Sampling
// ============================================================================

OnecatStatus onecat_argmax_fp16(const void* logits, int32_t* out_token_ids,
                                int32_t batch_size, int32_t vocab_size,
                                bool logits_fp32, OnecatStream stream);

// Vocab-parallel TP local argmax over a shard [batch_size, local_vocab_size]
// writing (max_val, vocab_offset + local_idx) pairs (8 bytes/row -> tiny P2P
// gather!).
OnecatStatus onecat_local_argmax_fp16(const void* logits, float* out_max_vals,
                                      int32_t* out_max_ids, int32_t batch_size,
                                      int32_t local_vocab_size,
                                      int32_t vocab_offset,
                                      OnecatStream stream);

// Reduces TP-gathered [world_size, batch_size] (max_val, global_id) ->
// [batch_size] final token IDs.
OnecatStatus onecat_reduce_local_argmax(const float* gathered_vals,
                                        const int32_t* gathered_ids,
                                        int32_t* out_token_ids,
                                        int32_t world_size, int32_t batch_size,
                                        OnecatStream stream);

// Generic 4-way row-split [T, d0+d1+d2+d3] FP16 -> up to 4 contiguous outputs
// (any d_i == 0 skipped).
typedef struct OnecatSplit4WayDesc {
  const void* src;
  void* out0;
  void* out1;
  void* out2;
  void* out3;
  int32_t num_tokens;
  int32_t d0;
  int32_t d1;
  int32_t d2;
  int32_t d3;
} OnecatSplit4WayDesc;

OnecatStatus onecat_split_4way_fp16(const OnecatSplit4WayDesc* desc,
                                    OnecatStream stream);

// Generic 2-way row-concat [T, da] + [T, db] FP16 -> [T, da+db] FP16 (e.g. MTP
// [embed, hidden]).
OnecatStatus onecat_concat_2way_fp16(const void* a, const void* b, void* out,
                                     int32_t num_tokens, int32_t da, int32_t db,
                                     OnecatStream stream);

typedef struct OnecatSampleDesc {
  const void* logits;         // [batch_size, vocab_size] FP16 or FP32
  int32_t* out_token_ids;     // [batch_size]
  const float* temperatures;  // [batch_size] (0.0 = greedy)
  const float* top_ps;        // [batch_size]
  const int32_t* top_ks;      // [batch_size]
  uint64_t seed;
  uint64_t step_offset;
  int32_t batch_size;
  int32_t vocab_size;
  bool logits_fp32;
  const float* min_ps;           // Optional [batch_size] (NULL or <= 0 disabled)
  const uint64_t* seeds;         // Optional [batch_size] (NULL => scalar seed)
  float* out_token_logprobs;     // Optional [batch_size] sampled token logprob
  float* out_top_logprob_vals;   // Optional [batch_size, top_logprobs_n]
  int32_t* out_top_logprob_ids;  // Optional [batch_size, top_logprobs_n]
  int32_t top_logprobs_n;        // 0..=20
} OnecatSampleDesc;

OnecatStatus onecat_sample_tokens(const OnecatSampleDesc* desc,
                                  OnecatStream stream);

// ---- Packed Argmax, MTP & Markov Speculative Helpers ----
OnecatStatus onecat_local_argmax_remap_fp16(const void* logits,
                                            const int32_t* vocab_map,
                                            void* out_packed, int32_t num_rows,
                                            int32_t vocab_local,
                                            OnecatStream stream);

OnecatStatus onecat_reduce_packed_argmax(const void* gather_packed,
                                         int32_t* out_ids, int32_t tp_size,
                                         int32_t num_rows, OnecatStream stream);

typedef struct OnecatMtpPrepRoundDesc {
  const int32_t* meta;
  int32_t* d_token_ids;
  int32_t* d_positions;
  int32_t* d_slot_mapping;
  int32_t* d_seq_lens;
  int32_t* d_query_start_loc;
  int32_t* d_state_slots;
  int32_t* mtp_d_out_state_slots;
  int32_t* mtp_d_token_ids;
  int32_t* mtp_d_positions;
  int32_t* mtp_d_slot_mapping;
  int32_t* mtp_d_seq_lens;
  int32_t* mtp_d_query_start_loc;
  int32_t* mtp_d_draft_out;
  const void* mtp_d_seq_hidden;
  const int32_t* mtp_d_seq_draft0;
  void* mtp_d_in_hidden;
  int32_t actual_b;
  int32_t eff_b;
  int32_t k;
  int32_t hidden_size;
} OnecatMtpPrepRoundDesc;

OnecatStatus onecat_mtp_prep_round(const OnecatMtpPrepRoundDesc* desc,
                                   OnecatStream stream);

typedef struct OnecatMtpAdvanceDesc {
  const int32_t* meta;
  const int32_t* mtp_d_draft_next_tok;
  int32_t* mtp_d_token_ids;
  int32_t* d_token_ids;
  int32_t* mtp_d_draft_out;
  int32_t* mtp_d_positions;
  int32_t* mtp_d_slot_mapping;
  int32_t* mtp_d_seq_lens;
  int32_t actual_b;
  int32_t eff_b;
  int32_t k;
  int32_t step_s;
} OnecatMtpAdvanceDesc;

OnecatStatus onecat_mtp_advance_draft(const OnecatMtpAdvanceDesc* desc,
                                      OnecatStream stream);

OnecatStatus onecat_mtp_prep_sync(const int32_t* sync_meta,
                                  int32_t* mtp_d_token_ids,
                                  int32_t* mtp_d_accept_indices,
                                  int32_t total_toks, int32_t eff_b,
                                  OnecatStream stream);

OnecatStatus onecat_mtp_greedy_prep_sync(const int32_t* round_meta,
                                         const int32_t* round_out,
                                         int32_t* sync_meta,
                                         int32_t draft_out_cap, int32_t eff_b,
                                         int32_t k, OnecatStream stream);

OnecatStatus onecat_mtp_compact_sync_rows(
    void* q_inout, void* gate_inout, void* residual_inout,
    const int32_t* verify_seq_lens, const int32_t* accept_indices,
    int32_t* out_sync_seq_lens, int32_t* out_sync_q_start, int32_t eff_b,
    int32_t k, int32_t q_dim, int32_t hidden_size, OnecatStream stream);

typedef struct OnecatMtpCommitSyncDesc {
  const int32_t* sync_meta;
  const void* d_last_hidden;
  const int32_t* mtp_d_draft_next_tok;
  void* mtp_d_seq_hidden;
  int32_t* mtp_d_seq_draft0;
  int32_t slots_offset;
  int32_t actual_b;
  int32_t hidden_size;
} OnecatMtpCommitSyncDesc;

OnecatStatus onecat_mtp_commit_sync(const OnecatMtpCommitSyncDesc* desc,
                                    OnecatStream stream);

OnecatStatus onecat_spec_scatter_draft_tokens(const int32_t* draft_ids,
                                              int32_t* ver_tokens,
                                              int32_t num_seqs, int32_t k,
                                              OnecatStream stream);

typedef struct OnecatSpecMarkovDesc {
  const void* base_logits_fp16;
  const void* markov_embed_fp16;
  const void* markov_head_bf16;
  const int32_t* prev_or_anchor_tokens;
  const float* gathered_pairs_fp32;
  float* out_pair_fp32;
  int32_t* prev_tokens_inout;
  int32_t* draft_out;
  void* workspace;
  size_t workspace_bytes;
  void* p2p_ll_handle;
  int32_t num_seqs;
  int32_t tp_size;
  int32_t block_size;
  int32_t step;
  int32_t local_vocab;
  int32_t full_vocab;
  int32_t vocab_start;
  int32_t rank_dim;  // <= 0 defaults to 256
} OnecatSpecMarkovDesc;

OnecatStatus onecat_spec_markov_step_local_argmax_bf16(
    const OnecatSpecMarkovDesc* desc, OnecatStream stream);

OnecatStatus onecat_spec_markov_pick_global_argmax(
    const OnecatSpecMarkovDesc* desc, OnecatStream stream);

// Single-launch 80-CTA persistent multi-step Markov transition + inline
// 1-hop NVLink P2P-LL top-1 argmax (CUDA-Graph safe, lmem == 0).
OnecatStatus onecat_spec_markov_multi_step_bf16(
    const OnecatSpecMarkovDesc* desc, OnecatStream stream);

// Zero-CPU-sync greedy verify accept + coalesced draft-metadata packer
// (`[tokens, positions, slots, anchors, markov_prev]`, 1-CTA, lmem == 0).
OnecatStatus onecat_spec_greedy_pack_draft_meta(
    const int32_t* verify_tokens, const int32_t* input_tokens,
    const int32_t* positions, const int32_t* state_slots,
    int32_t* out_draft_meta, int32_t actual_b, int32_t run_b,
    int32_t verify_k, int32_t draft_block_size, int32_t max_draft_batch,
    int32_t dummy_state_slot, int32_t noise_token_id, OnecatStream stream);

// ============================================================================
// GPU-Fused Penalties, Bitmask, Sparse Top-K & Speculative Rejection Sampling
// (Pure AOT SM70, zero libtorch, zero getenv(), lmem == 0, CUDA-Graph safe)
// ============================================================================

typedef struct OnecatPenaltyMaskDesc {
  void* logits;                        // [num_rows, local_vocab_size] FP16/FP32 in-place
  int32_t num_rows;
  int32_t local_vocab_size;
  int32_t vocab_offset;                // Global token ID of local column 0
  int32_t full_vocab_size;
  bool logits_fp32;

  const int32_t* row_to_seq;           // Optional [num_rows] (NULL => identity or row/verify_k)
  int32_t num_seqs;                    // <= 0 => defaults to num_rows

  const float* repetition_penalties;   // Optional [num_seqs] (default 1.0f)
  const float* presence_penalties;     // Optional [num_seqs] (default 0.0f)
  const float* frequency_penalties;    // Optional [num_seqs] (default 0.0f)

  // Optional CSR unique token history per sequence:
  // count == 0 => prompt-only (repetition_penalty only); count > 0 => output count.
  const int32_t* hist_offsets;         // Optional [num_seqs + 1]
  const int32_t* hist_token_ids;       // Optional [total_hist]
  const int32_t* hist_token_counts;    // Optional [total_hist]

  // Optional speculative verify incremental prefix draft tokens:
  // Row r has local step j = r % verify_k; drafts [0..j) add to output counts.
  const int32_t* spec_draft_tokens;    // Optional [num_seqs * draft_row_stride]
  int32_t verify_k;                    // <= 1 standard decode; > 1 spec verify
  int32_t draft_row_stride;            // <= 0 => verify_k - 1
  int32_t draft_col_offset;            // 0 for [B, K], 1 for verify input [B, K+1]

  // Optional CSR per-sequence logit biases:
  const int32_t* bias_offsets;         // Optional [num_seqs + 1]
  const int32_t* bias_token_ids;       // Optional [total_bias]
  const float* bias_values;            // Optional [total_bias]

  // Optional compact u32 grammar bitmask:
  // bit (global_id & 31) of grammar_bitmask[mask_row * bitmask_words + (global_id >> 5)] == 0 => -inf.
  const uint32_t* grammar_bitmask;     // Optional [num_mask_rows, bitmask_words]
  const int32_t* row_bitmask_indices;  // Optional [num_rows] (< 0 => unconstrained; NULL => row)
  int32_t bitmask_words;               // <= 0 => (full_vocab_size + 31) / 32
} OnecatPenaltyMaskDesc;

OnecatStatus onecat_apply_penalties_and_mask_fp16(
    const OnecatPenaltyMaskDesc* desc, OnecatStream stream);

typedef struct OnecatLocalTopkDesc {
  const void* logits;             // [num_rows, local_vocab_size] FP16 or FP32
  const float* temperatures;      // Optional [num_seqs] (NULL or <= 0 => 1.0f for LSE)
  const int32_t* probe_token_ids; // Optional [num_rows] global token ID to probe exact logit
  float* out_topk_vals;           // Optional [num_rows, k] FP32 (descending)
  int32_t* out_topk_ids;          // Optional [num_rows, k] INT32 global token IDs
  float* out_local_lse;           // Optional [num_rows] FP32 exact local logsumexp(logits/T_eff)
  float* out_probe_vals;          // Optional [num_rows] FP32 (-inf if probe not on this shard)
  uint32_t* out_packed;           // Optional [num_rows, 2*k + 2] packed u32 for 1-call TP AllGather
  int32_t num_rows;
  int32_t local_vocab_size;
  int32_t vocab_offset;
  int32_t k;                      // 1..=64 (default 64)
  int32_t rows_per_seq;           // <= 1 => seq = row; > 1 => seq = row / rows_per_seq
  bool logits_fp32;
} OnecatLocalTopkDesc;

OnecatStatus onecat_local_topk_fp16(const OnecatLocalTopkDesc* desc,
                                    OnecatStream stream);

typedef struct OnecatTpMergeSampleDesc {
  // Either provide gathered_packed [tp_size, num_rows, 2*k + 2] OR separate arrays:
  const uint32_t* gathered_packed;     // Optional [tp_size, num_rows, 2*k + 2]
  const float* gathered_vals;          // Optional [tp_size, num_rows, k]
  const int32_t* gathered_ids;         // Optional [tp_size, num_rows, k]
  const float* gathered_lse;           // Optional [tp_size, num_rows]

  const float* temperatures;           // Optional [num_rows] (NULL => 0.0 greedy)
  const float* top_ps;                 // Optional [num_rows] (NULL => 1.0)
  const int32_t* top_ks;               // Optional [num_rows] (NULL or <= 0 => k)
  const float* min_ps;                 // Optional [num_rows] (NULL or <= 0 => disabled)

  int32_t* out_token_ids;              // [num_rows] sampled global token IDs
  float* out_token_logprobs;           // Optional [num_rows] exact logprob of sampled token
  float* out_top_logprob_vals;         // Optional [num_rows, top_logprobs_n]
  int32_t* out_top_logprob_ids;        // Optional [num_rows, top_logprobs_n]
  float* out_merged_vals;              // Optional [num_rows, k] global sorted Top-K logits
  int32_t* out_merged_ids;             // Optional [num_rows, k] global sorted Top-K IDs
  float* out_global_lse;               // Optional [num_rows] exact global logsumexp

  uint64_t seed;
  uint64_t step_offset;
  int32_t tp_size;
  int32_t num_rows;
  int32_t k;                           // 1..=64
  int32_t top_logprobs_n;              // 0..=k
  const uint64_t* seeds;               // Optional [num_rows] (NULL => scalar seed)
} OnecatTpMergeSampleDesc;

OnecatStatus onecat_tp_merge_topk_and_sample(
    const OnecatTpMergeSampleDesc* desc, OnecatStream stream);

typedef struct OnecatSpecRejectionTopkDesc {
  // Total verify rows = num_seqs * verify_k.
  // Either provide gathered_packed [tp_size, num_seqs * verify_k, 2*k + 2] OR separate arrays:
  const uint32_t* gathered_packed;     // Optional [tp_size, num_seqs * verify_k, 2*k + 2]
  const float* gathered_vals;          // Optional [tp_size, num_seqs * verify_k, k]
  const int32_t* gathered_ids;         // Optional [tp_size, num_seqs * verify_k, k]
  const float* gathered_lse;           // Optional [tp_size, num_seqs * verify_k]
  const float* gathered_probe_vals;    // Optional [tp_size, num_seqs * verify_k]

  // Draft tokens for sequence s, draft j in [0, verify_k - 1):
  //   draft_tokens[s * draft_row_stride + draft_col_offset + j]
  const int32_t* draft_tokens;         // [num_seqs * draft_row_stride]
  const float* draft_probs;            // Optional [num_seqs, verify_k - 1] (NULL => one-hot q=1.0)

  const float* temperatures;           // Optional [num_seqs] (NULL => 0.0 greedy)
  const float* top_ps;                 // Optional [num_seqs] (NULL => 1.0)
  const int32_t* top_ks;               // Optional [num_seqs] (NULL or <= 0 => k)
  const float* min_ps;                 // Optional [num_seqs] (NULL or <= 0 => disabled)

  int32_t* out_accepted_counts;        // [num_seqs] in 1..=verify_k
  int32_t* out_accepted_tokens;        // [num_seqs, verify_k] (-1 for unaccepted trailing slots)
  float* out_accepted_logprobs;        // Optional [num_seqs, verify_k]

  uint64_t seed;
  uint64_t step_offset;
  int32_t tp_size;
  int32_t num_seqs;
  int32_t verify_k;                    // >= 1 (e.g. 5 for MTP4, 6 for DSpark5, 8 for DFlash2-7)
  int32_t k;                           // 1..=64
  int32_t draft_row_stride;            // <= 0 => verify_k - 1
  int32_t draft_col_offset;            // 0 for compact [B, K], 1 for verify_in [B, K+1]
  const uint64_t* seeds;               // Optional [num_seqs] (NULL => scalar seed)
} OnecatSpecRejectionTopkDesc;

OnecatStatus onecat_spec_rejection_sample_topk(
    const OnecatSpecRejectionTopkDesc* desc, OnecatStream stream);

// 1-CTA device-side decode token-ring advance for Zero-Bubble OverlapScheduler v2:
// advances token_ids, positions (+1), seq_lens (+1), and optional paged KV slot_mapping
// directly on compute_stream (safe for in-place aliasing of positions/seq_lens).
typedef struct OnecatDecodeRingAdvanceDesc {
  const int32_t* d_sampled_tokens;  // [batch_size]
  const int32_t* d_positions;       // [batch_size] (may alias d_next_positions)
  const int32_t* d_seq_lens;        // [batch_size] (may alias d_next_seq_lens)
  const int32_t* block_table;       // Optional [batch_size, max_blocks_per_seq]
  int32_t* d_next_token_ids;        // [batch_size]
  int32_t* d_next_positions;        // [batch_size]
  int32_t* d_next_seq_lens;         // [batch_size]
  int32_t* d_next_slot_mapping;     // Optional [batch_size] (NULL to skip)
  int32_t batch_size;
  int32_t max_blocks_per_seq;
  int32_t block_size;
} OnecatDecodeRingAdvanceDesc;

OnecatStatus onecat_spec_advance_decode_ring(
    const OnecatDecodeRingAdvanceDesc* desc, OnecatStream stream);

// ---- Logit Softcap + Tail Mask, Multi-Tap Mix-RMSNorm & RNN Markov Head ----
typedef struct OnecatLogitSoftcapDesc {
  void* logits;                 // [num_rows, local_vocab_size] FP16 or FP32 in-place
  int32_t num_rows;
  int32_t local_vocab_size;
  int32_t vocab_offset;
  int32_t unpadded_vocab_size;  // <= 0 disables tail -inf masking
  float softcap;                // <= 0 disables softcap * tanh(x / softcap)
  bool logits_fp32;
} OnecatLogitSoftcapDesc;

OnecatStatus onecat_logit_softcap_mask_fp16(const OnecatLogitSoftcapDesc* desc,
                                            OnecatStream stream);

typedef struct OnecatSpecMixRmsNormDesc {
  const void* taps;             // [num_taps, tap_stride_tokens, hidden_size] FP16
  const int32_t* row_indices;   // Optional [num_rows] source token index per output row
  const float* alpha_fp32;      // [num_taps] FP32 softmax weights
  const void* norm_weight;      // [hidden_size] FP16
  void* output;                 // [num_rows, hidden_size] FP16
  int32_t num_rows;
  int32_t num_taps;
  int32_t tap_stride_tokens;
  int32_t hidden_size;
  float eps;
} OnecatSpecMixRmsNormDesc;

OnecatStatus onecat_spec_mix_rmsnorm_fp16(const OnecatSpecMixRmsNormDesc* desc,
                                          OnecatStream stream);

typedef struct OnecatSpecRnnMarkovDesc {
  const float* ctx_fp32;         // [num_seqs, 3 * rank_dim] FP32
  const void* w_state_fp16;      // [3 * rank_dim, 2 * rank_dim] FP16
  const void* markov_w1_fp16;    // [padded_vocab_size, rank_dim] FP16
  const int32_t* prev_tokens;    // [num_seqs] INT32
  float* state_inout_fp32;       // [num_seqs, rank_dim] FP32
  void* latent_out_fp16;         // [num_seqs, rank_dim] FP16
  const void* base_logits;       // [num_seqs * stride, local_vocab_size] FP16 or FP32
  const void* fold_weight_fp16;  // [local_vocab_size, rank_dim] FP16
  const float* fold_bias_fp32;   // [local_vocab_size] FP32
  float* out_max_vals;           // [num_seqs] FP32
  int32_t* out_max_ids;          // [num_seqs] INT32
  void* workspace;               // Scratch for vocab_argmax chunk reduction
  size_t workspace_bytes;
  int32_t num_seqs;
  int32_t rank_dim;
  int32_t local_vocab_size;
  int32_t vocab_offset;
  int32_t unpadded_vocab_size;   // <= 0 disables tail masking
  int32_t base_row_stride;       // Row stride in elements between seqs in base_logits
  float softcap;                 // <= 0 disables softcap
  bool base_logits_fp32;
} OnecatSpecRnnMarkovDesc;

OnecatStatus onecat_spec_markov_rnn_step(const OnecatSpecRnnMarkovDesc* desc,
                                         OnecatStream stream);

OnecatStatus onecat_spec_markov_vocab_argmax(
    const OnecatSpecRnnMarkovDesc* desc, OnecatStream stream);

#ifdef __cplusplus
}
#endif
