// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Norm, Activation, Residual, Embedding & HyperConnection
// SM70 Kernel C ABI.
// STRICT HYGIENE: 100% pure C. Zero CUDA / cuBLAS / NCCL / Torch / Python headers.
#pragma once

#include "onecat/types.h"

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Family 2: Norm, Activation, Residual, Embedding, HyperConnection & PLE
// ============================================================================

OnecatStatus onecat_embedding_lookup_fp16(const int32_t* token_ids,
                                          const void* embed_table, void* output,
                                          int32_t num_tokens,
                                          int32_t hidden_size,
                                          int32_t vocab_size,
                                          OnecatStream stream);

typedef struct OnecatRmsNormDesc {
  const void* input;       // rms_norm / rms_norm_gated x
  void* hidden_inout;      // fused_add_rms_norm
  void* residual_inout;    // fused_add_rms_norm
  const void* gate_z;      // rms_norm_gated z
  const void* weight;
  void* output;            // rms_norm / rms_norm_gated
  int32_t num_tokens;
  int32_t num_heads;       // rms_norm_gated only
  int32_t hidden_size;     // hidden_size or head_dim
  float eps;
  bool gemma_style;
} OnecatRmsNormDesc;

OnecatStatus onecat_rms_norm_fp16(const OnecatRmsNormDesc* desc,
                                  OnecatStream stream);

OnecatStatus onecat_fused_add_rms_norm_fp16(const OnecatRmsNormDesc* desc,
                                            OnecatStream stream);

// Exact Gated RMSNorm: output = RMSNorm(x, w) * SiLU(z).
OnecatStatus onecat_rms_norm_gated_fp16(const OnecatRmsNormDesc* desc,
                                        OnecatStream stream);

// Fused SiLU(gate) * up with optional clamp limit (limit <= 0 disables
// clamping).
OnecatStatus onecat_silu_and_mul_fp16(const void* gate_up, void* output,
                                      int32_t num_tokens,
                                      int32_t intermediate_size, float limit,
                                      OnecatStream stream);

// Elementwise sigmoid gate multiplication: out[i] = x[i] * sigmoid(gate[i]).
OnecatStatus onecat_sigmoid_mul_fp16(const void* x, const void* gate,
                                     void* output, int64_t numel,
                                     OnecatStream stream);

// Residual add: out = a + b.
OnecatStatus onecat_add_fp16(const void* a, const void* b, void* output,
                             int64_t numel, OnecatStream stream);

// Multi-Stream Gated Hyper-Connections (HC / mHC).
typedef struct OnecatHcNormDesc {
  const void* x;
  const void* weight;
  const void* w_inj;       // Optional: hc_rms_norm_inj only
  void* output;
  void* out_inj;           // Optional: hc_rms_norm_inj only
  int32_t num_tokens;
  int32_t hc_count;        // <= 0 defaults to 4
  int32_t hidden_size;     // <= 0 defaults to 2048
  float eps;
  bool per_branch_weight;
} OnecatHcNormDesc;

OnecatStatus onecat_hc_rms_norm_fp16(const OnecatHcNormDesc* desc,
                                     OnecatStream stream);

OnecatStatus onecat_silu_scale_fp16(const void* x, void* output, int64_t numel,
                                    float scale, OnecatStream stream);

OnecatStatus onecat_hc_mix_epilogue_fp16(const void* x_normed,
                                         const void* gate_logits,
                                         void* out_mixed, int32_t num_tokens,
                                         int32_t hc_count, int32_t hidden_size,
                                         OnecatStream stream);

typedef struct OnecatHcCombineDesc {
  const void* x_residual;
  const void* block_out;
  const void* inj_logits;
  const void* norm_w;      // Optional: combine_rms_norm*
  const void* next_w_inj;  // Optional: combine_rms_norm_inj
  void* out_hyper;
  void* out_normed;        // Optional: combine_rms_norm*
  void* out_next_inj;      // Optional: combine_rms_norm_inj
  int32_t num_tokens;
  int32_t hc_count;        // <= 0 defaults to 4
  int32_t hidden_size;     // <= 0 defaults to 2048
  float eps;
  bool per_branch_weight;
} OnecatHcCombineDesc;

OnecatStatus onecat_hc_combine_fp16(const OnecatHcCombineDesc* desc,
                                    OnecatStream stream);

// ---- N-Gram Embedding (PLE / Engram) & Speculative Norm/Conv Helpers ----
typedef struct OnecatNgramGateDesc {
  const void* key;
  const void* query;
  const void* value;
  const void* norm_key_w;     // gate_norm only
  const void* norm_query_w;   // gate_norm only
  const void* norm_conv_w;    // gate_norm only
  const float* q_weight_fp32; // gate_fp32 only
  const float* k_weight_fp32; // gate_fp32 only
  float* hidden_inout_fp32;   // gate_fp32 only
  void* out_gated;
  void* out_normalized;       // gate_norm only
  int32_t num_tokens;
  int32_t hc_count;           // <= 0 defaults to 4
  int32_t hidden_size;        // <= 0 defaults to 2048
  int32_t tp_size;            // gate_fp32 only
  int32_t local_cols;         // gate_fp32 only
  float eps;
} OnecatNgramGateDesc;

OnecatStatus onecat_ngram_embed_gate_mul_fp16(const OnecatNgramGateDesc* desc,
                                              OnecatStream stream);

typedef struct OnecatNgramDilatedConvDesc {
  const void* conv_in;
  const void* gated_value;
  const void* conv_weight;
  void* conv_state;
  const int32_t* state_slots;
  const int32_t* out_state_slots;
  const int32_t* query_start_loc;
  void* hyper_inout;
  int32_t num_seqs;
  int32_t num_tokens;
  int32_t channels;
} OnecatNgramDilatedConvDesc;

OnecatStatus onecat_ngram_embed_dilated_conv_add_fp16(
    const OnecatNgramDilatedConvDesc* desc, OnecatStream stream);

typedef struct OnecatSpecGroupedConvDesc {
  const void* x;
  const void* delta_full;
  const void* base;
  void* out;
  const float* in_row_scales;
  int32_t num_tokens;
  int32_t hidden_size;
  int32_t block_size;
  int32_t num_groups;
  int32_t group_size;
  int32_t taps;
  int32_t delta_row_stride;
  int32_t delta_side_offset;
  float output_scale;
  float in_residual_scale;
} OnecatSpecGroupedConvDesc;

OnecatStatus onecat_spec_grouped_conv_fp16(
    const OnecatSpecGroupedConvDesc* desc, OnecatStream stream);

typedef struct OnecatSpecRmsNormResDesc {
  const void* x;
  void* residual_f32;
  const void* weight;
  void* out;
  int32_t num_tokens;
  int32_t hidden_size;
  float eps;
  float residual_scale;
  bool has_residual;
} OnecatSpecRmsNormResDesc;

OnecatStatus onecat_spec_rmsnorm_f32_res(const OnecatSpecRmsNormResDesc* desc,
                                         OnecatStream stream);

OnecatStatus onecat_spec_silu_mul_sm70(const void* gate_up, void* out,
                                       void* out_row_scales, int32_t num_tokens,
                                       int32_t n_cols, float gate_up_scale,
                                       OnecatStream stream);
OnecatStatus onecat_spec_scale_rows_fp16(void* x_inout, const void* row_scales,
                                         int32_t num_tokens,
                                         int32_t hidden_size,
                                         float residual_scale,
                                         OnecatStream stream);
OnecatStatus onecat_ssm_gdn_sigmoid_gate_fp16(void* out_inout, const void* z,
                                              int64_t numel,
                                              OnecatStream stream);

// ---- Wave-2 Norm / HyperConnection / N-Gram Embed ----
OnecatStatus onecat_hc_combine_rms_norm_fp16(const OnecatHcCombineDesc* desc,
                                             OnecatStream stream);

OnecatStatus onecat_hc_down_silu_inj(const void* x_normed, const void* w_down,
                                     const void* w_inj, void* out_lora,
                                     void* out_inj, int32_t num_tokens,
                                     OnecatStream stream);

OnecatStatus onecat_hc_up_mix(const void* lora, const void* w_up,
                              const void* x_normed, void* out_hidden,
                              int32_t num_tokens, OnecatStream stream);

typedef struct OnecatConcat5WayDesc {
  const void* src0;
  const void* src1;
  const void* src2;
  const void* src3;
  const void* src4;
  void* dst;
  int32_t num_rows;
  int32_t cols_per_src;
} OnecatConcat5WayDesc;

OnecatStatus onecat_concat_5way_fp16(const OnecatConcat5WayDesc* desc,
                                     OnecatStream stream);

OnecatStatus onecat_ngram_embed_gate_norm_fp16(const OnecatNgramGateDesc* desc,
                                               OnecatStream stream);

OnecatStatus onecat_hc_combine_rms_norm_inj_fp16(
    const OnecatHcCombineDesc* desc, OnecatStream stream);

OnecatStatus onecat_hc_rms_norm_inj_fp16(const OnecatHcNormDesc* desc,
                                         OnecatStream stream);

OnecatStatus onecat_hc_pack_m8_weights(const void* w_down, const void* w_inj,
                                       void* dst_down_packed, const void* w_up,
                                       void* dst_up_packed,
                                       OnecatStream stream);

OnecatStatus onecat_hc_down_silu_inj_m8_packed(
    const void* x_normed, const void* w_down_packed, void* out_lora,
    void* out_inj, int32_t num_tokens, bool has_inj, OnecatStream stream);

OnecatStatus onecat_hc_up_mix_m8_packed(const void* lora,
                                        const void* w_up_packed,
                                        const void* x_normed, void* out_hidden,
                                        int32_t num_tokens,
                                        OnecatStream stream);

// ---- Wave-3 Norm / HyperConnection: 1-Hop Fused HCX ----
typedef struct OnecatHcPack1HopDesc {
  const void* w_down;
  const void* w_inj;
  const void* w_up;
  void* dst_wd_fp16;
  void* dst_inj_w;
  void* dst_wu_fp16;
  int32_t rank;
  int32_t world_size;   // <= 0 defaults to 4
  int32_t hidden_size;  // <= 0 defaults to 2048
  int32_t lora_dim;     // <= 0 defaults to 256
  int32_t hc_count;     // <= 0 defaults to 4
} OnecatHcPack1HopDesc;

OnecatStatus onecat_hc_pack_1hop_fp16_weights(const OnecatHcPack1HopDesc* desc,
                                              OnecatStream stream);

typedef struct OnecatHc1HopDesc {
  void* p2p_ll_handle;
  const void* partial;
  const void* oproj_codes;
  const void* oproj_scales;
  int32_t qpn8_mode;
  const void* res_in;
  const void* inj_in;
  const void* norm_w;
  const void* wd_fp16;
  const void* inj_w;
  const void* wu_fp16;
  void* res_out;
  void* blk_out;
  void* inj_out;
  int32_t num_tokens;
  int32_t hidden_size;  // <= 0 defaults to 2048
  int32_t lora_dim;     // <= 0 defaults to 256
  int32_t hc_count;     // <= 0 defaults to 4
  bool per_branch_norm;
  bool prepushed;       // ar_combine only
  float eps;
} OnecatHc1HopDesc;

OnecatStatus onecat_hc_1hop_ex(const OnecatHc1HopDesc* desc,
                               OnecatStream stream);

OnecatStatus onecat_hc_1hop_ar_combine(const OnecatHc1HopDesc* desc,
                                       OnecatStream stream);

OnecatStatus onecat_hc_1hop(const OnecatHc1HopDesc* desc, OnecatStream stream);

// ---- Sinkhorn HyperConnection (mHC), N-Gram Embed & Tensor Utility Helpers ----
OnecatStatus onecat_hc_init_fp32(const void* embed_fp16, float* hidden_fp32,
                                 float* pre_fp32, int32_t num_tokens,
                                 int32_t hidden_size, OnecatStream stream);

typedef struct OnecatHcMixesDesc {
  const float* hidden_fp32;
  const void* fn_weight_fp16;
  const float* scale_fp32;
  const float* base_fp32;
  float* out_pre_fp32;
  float* out_post_fp32;
  float* out_comb_fp32;
  float* ws_mixes_fp32;
  int32_t num_tokens;
  int32_t hidden_size;
  float norm_eps;
  float hc_eps;
  int32_t sinkhorn_iters;
} OnecatHcMixesDesc;

OnecatStatus onecat_hc_mixes_fp32(const OnecatHcMixesDesc* desc,
                                  OnecatStream stream);

typedef struct OnecatHcCollapseExpandDesc {
  const void* block_out;      // expand only
  const float* hidden_fp32;   // collapse_norm only
  float* hidden_inout_fp32;   // expand only
  const float* pre_fp32;      // collapse_norm only
  const float* post_fp32;     // expand only
  const float* comb_fp32;     // expand only
  const void* norm_w_fp16;    // collapse_norm only
  void* out_fp16;             // collapse_norm only
  int32_t num_tokens;
  int32_t hidden_size;
  float eps;                  // collapse_norm only
  bool block_out_fp32;        // expand only
} OnecatHcCollapseExpandDesc;

OnecatStatus onecat_hc_collapse_norm_fp16(
    const OnecatHcCollapseExpandDesc* desc, OnecatStream stream);

OnecatStatus onecat_hc_expand_fp32(const OnecatHcCollapseExpandDesc* desc,
                                   OnecatStream stream);

OnecatStatus onecat_ngram_embed_decode_rows_fp16(const uint8_t* raw_rows,
                                                 void* out_fp16,
                                                 int32_t num_rows,
                                                 int32_t row_bias,
                                                 OnecatStream stream);

// GGUF IQ4_NL Engram rows (144 B = 8 blocks of fp16 d + 16 nibble bytes) -> FP16
// [num_rows, 256], value = fp16(float(d) * kvalues_iq4nl[nibble]) as in ggml.
OnecatStatus onecat_ngram_embed_decode_rows_iq4nl_fp16(const uint8_t* raw_rows,
                                                       void* out_fp16,
                                                       int32_t num_rows,
                                                       OnecatStream stream);

OnecatStatus onecat_ngram_embed_gate_fp32(const OnecatNgramGateDesc* desc,
                                          OnecatStream stream);

typedef struct OnecatSliceCopyDesc {
  const void* src;
  void* dst;
  int32_t num_rows;
  int32_t copy_cols;
  int32_t src_stride;
  int32_t src_col_off;
  int32_t dst_stride;
  int32_t dst_col_off;
} OnecatSliceCopyDesc;

OnecatStatus onecat_tensor_slice_copy_fp16(const OnecatSliceCopyDesc* desc,
                                           OnecatStream stream);

OnecatStatus onecat_tensor_add_fp32_fp16(const float* a_fp32,
                                         const void* b_fp16, float* out_fp32,
                                         int64_t numel, OnecatStream stream);

typedef struct OnecatHcTransitionDesc {
  const void* prev_block_out;
  float* hidden_inout_fp32;
  const float* prev_post_fp32;
  const float* prev_comb_fp32;
  const float* collapse_pre_fp32;       // transition only
  const void* collapse_norm_w_fp16;     // transition only
  void* collapse_out_fp16;              // transition only
  float* collapse_cbuf_fp32;            // transition only
  float* collapse_inv_rms_fp32;         // transition only
  const void* next_fn_weight_fp16;
  const float* next_scale_fp32;
  const float* next_base_fp32;
  float* out_pre_fp32;
  float* out_post_fp32;
  float* out_comb_fp32;
  float* ws_mixes_fp32;
  int32_t num_tokens;
  int32_t hidden_size;
  bool prev_block_out_fp32;
  float norm_eps;
  float hc_eps;
  int32_t sinkhorn_iters;
} OnecatHcTransitionDesc;

OnecatStatus onecat_hc_expand_and_mixes_fp32(const OnecatHcTransitionDesc* desc,
                                             OnecatStream stream);

OnecatStatus onecat_hc_mixes_split80_fp32(const OnecatHcMixesDesc* desc,
                                          OnecatStream stream);

OnecatStatus onecat_tensor_concat2_fp16(const void* src0, const void* src1,
                                        void* dst, int32_t num_rows,
                                        int32_t half_cols, OnecatStream stream);

OnecatStatus onecat_hc_transition_fp32(const OnecatHcTransitionDesc* desc,
                                       OnecatStream stream);

OnecatStatus onecat_comm_ll_ar_mhc_transition_fp32(
    OnecatComm comm, const OnecatHcTransitionDesc* desc, OnecatStream stream);

OnecatStatus onecat_tensor_aux_capture_fp16(const float* hidden_fp32,
                                            const int32_t* src_tok_indices,
                                            void* out_aux_fp16, int32_t count,
                                            int32_t slot_idx,
                                            int32_t hidden_size,
                                            OnecatStream stream);

OnecatStatus onecat_tensor_pack_fp32_to_fp16_scaled(
    const float* src_fp32, void* dst_fp16, float* dst_scales, int32_t num_rows,
    int32_t cols, OnecatStream stream);

OnecatStatus onecat_tensor_unpack_fp16_scaled_to_fp32(
    const void* src_fp16, const float* src_scales, float* dst_fp32,
    int32_t num_rows, int32_t cols, OnecatStream stream);

// ---- Speculative Draft Fused Conv-Prepare, Gate-Up-SwiGLU & WMMA GEMM ----
typedef struct OnecatSpecConvPrepareDesc {
  const void* input;
  const void* weight;
  const void* packed_weight;
  const void* base_s0;
  void* conv_out;
  void* coeff_side1;
  int32_t num_tokens;
  int32_t hidden_size;
  int32_t num_groups;
  int32_t block_size;
  int32_t tile;
  int32_t warps;
  float output_scale;
} OnecatSpecConvPrepareDesc;

OnecatStatus onecat_spec_conv_prepare_pack(const void* weight, void* dst_packed,
                                           int32_t num_groups,
                                           int32_t hidden_size, int32_t tile,
                                           OnecatStream stream);

OnecatStatus onecat_spec_conv_prepare_fp16(
    const OnecatSpecConvPrepareDesc* desc, OnecatStream stream);

typedef struct OnecatSpecGateUpSiluDesc {
  const void* x;
  const void* gate_up_weight;
  void* output;
  float* output_scales;
  void* workspace;
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t inter_size;
  int32_t k;
  float inv_input_scale;
  float gate_up_scale;
} OnecatSpecGateUpSiluDesc;

OnecatStatus onecat_spec_gate_up_silu_fp16(const OnecatSpecGateUpSiluDesc* desc,
                                           OnecatStream stream);

typedef struct OnecatSpecGemmWmmaDesc {
  const void* input;
  const void* weight;
  void* output;
  void* workspace;
  size_t workspace_bytes;
  int32_t m;
  int32_t n;
  int32_t k;
  float inv_input_scale;
} OnecatSpecGemmWmmaDesc;

OnecatStatus onecat_spec_gemm_fp16_wmma_scaled(
    const OnecatSpecGemmWmmaDesc* desc, OnecatStream stream);

// ---- Sequence-Parallel NVLink P2P HyperConnection Prefill Peer Pool ----
typedef struct OnecatHcPeerReduceDesc {
  const void* first;
  const void* second;
  const void* x_residual;
  const void* inj_logits;
  const void* norm_w;
  const void* next_w_inj;
  void* out_hyper;
  void* out_normed;
  void* out_next_inj;
  int32_t valid_rows;
  int32_t stride_rows;
  int32_t local_rows;
  float eps;
  bool per_branch_weight;
  bool skip_stage;
  bool pre_scaled8;
} OnecatHcPeerReduceDesc;

typedef struct OnecatHcPeerUpMixDesc {
  const void* x_normed;
  const void* lora;
  const void* w_up;
  void* out_hidden;
  int32_t stride_rows;
  int32_t local_rows;
  int32_t out_rows;
} OnecatHcPeerUpMixDesc;

OnecatStatus onecat_hc_prefill_peer_create(OnecatSession sess, OnecatComm comm,
                                           int32_t max_rows,
                                           int32_t hidden_size,
                                           OnecatStream stream,
                                           OnecatHcPeerPool* out_pool);

void onecat_hc_prefill_peer_destroy(OnecatHcPeerPool pool);

OnecatStatus onecat_hc_prefill_peer_rs_slot_ptr(OnecatHcPeerPool pool,
                                                void** out_ptr);

OnecatStatus onecat_hc_prefill_peer_reduce_combine_norm(
    OnecatHcPeerPool pool, const OnecatHcPeerReduceDesc* desc,
    OnecatStream stream);

OnecatStatus onecat_hc_prefill_peer_up_mix_allgather(
    OnecatHcPeerPool pool, const OnecatHcPeerUpMixDesc* desc,
    void** out_ag_ptr, OnecatStream stream);

/// Computes the elementwise arithmetic mean across `hc_count` hyper-connection
/// streams: `out_fp16[t, c] = (1 / hc_count) * sum_{s=0..hc_count-1} hyper_in[t, s, c]`.
OnecatStatus onecat_hc_stream_mean_fp16(const void* hyper_in, void* out_fp16,
                                        int32_t num_tokens, int32_t hc_count,
                                        int32_t hidden_size,
                                        OnecatStream stream);

// ---- Speculative Top-K TP Pack/Merge & Low-Rank Bilinear Path Selector ----
typedef struct OnecatSpecSelectorDesc {
  const void* hidden_proj;
  const float* unary_logits;
  const void* lookup_reduced;
  const void* pred_table;
  const void* succ_table;
  const int32_t* candidate_ids;
  const int32_t* anchor_ids;
  void* out_lookup;
  float* out_scores;
  int32_t* out_draft_ids;
  int32_t batch_size;
  int32_t steps;
  int32_t top_k;
  int32_t rank_dim;
  int32_t vocab_size;
  int32_t vocab_start;
  int32_t rows_per_rank;
  int32_t anchor_stride;
} OnecatSpecSelectorDesc;

OnecatStatus onecat_spec_topk_pack_pairs_u64(const float* vals,
                                             const int32_t* ids,
                                             uint64_t* out_packed,
                                             int32_t count,
                                             OnecatStream stream);

OnecatStatus onecat_spec_topk_merge_packed_u64(const uint64_t* gathered_packed,
                                               float* out_vals,
                                               int32_t* out_ids,
                                               int32_t tp_size,
                                               int32_t num_rows, int32_t top_k,
                                               OnecatStream stream);

OnecatStatus onecat_spec_selector_lookup_sharded(
    const OnecatSpecSelectorDesc* desc, OnecatStream stream);

OnecatStatus onecat_spec_selector_score_and_walk_greedy(
    const OnecatSpecSelectorDesc* desc, OnecatStream stream);

// ---- Multi-Stream Wide Residual, Clamped-ReLU2 & Sigmoid-Bias Top-K Router ----
OnecatStatus onecat_wide_res_init_fp16(const void* hidden_in, void* streams_out,
                                       int32_t num_tokens, int32_t num_streams,
                                       int32_t hidden_size,
                                       OnecatStream stream);

typedef struct OnecatWideResDesc {
  const void* streams_in;       // [num_tokens, num_streams * hidden_size] FP16
  void* streams_out;            // Optional [num_tokens, num_streams * hidden_size] FP16 (may alias streams_in)
  const void* update;           // Optional [num_tokens, hidden_size] FP16 (NULL = read-only, no write)
  const void* extra_update;     // Optional [num_tokens, hidden_size] FP16 (added to update before write)
  const float* write_logit;     // Optional [num_streams] FP32 (required when update != NULL)
  const float* retention_logit; // Optional [num_streams] FP32 (required when update != NULL)
  const float* read_logit1;     // Optional [num_streams] FP32 (NULL = write-only, no read1)
  const void* norm_weight1;     // Optional [hidden_size] FP16 (required when read_logit1 != NULL)
  void* out1;                   // Optional [num_tokens, hidden_size] FP16 (required when read_logit1 != NULL)
  const float* read_logit2;     // Optional [num_streams] FP32 (optional second read + RMSNorm)
  const void* norm_weight2;     // Optional [hidden_size] FP16 (required when read_logit2 != NULL)
  void* out2;                   // Optional [num_tokens, hidden_size] FP16 (required when read_logit2 != NULL)
  int32_t num_tokens;
  int32_t num_streams;          // Supported range: 1..8
  int32_t hidden_size;
  float max_forget;
  float eps1;
  float eps2;
} OnecatWideResDesc;

OnecatStatus onecat_wide_res_write_read_rmsnorm_fp16(
    const OnecatWideResDesc* desc, OnecatStream stream);

// Non-gated tanh-clamped squared ReLU:
//   clamped = clamp_scale > 0 ? clamp_scale * tanh(x / clamp_scale) : x
//   out = relu(fp16(clamped))^2  (propagates NaN; supports in-place output == input)
OnecatStatus onecat_clamped_relu2_fp16(const void* input, void* output,
                                       int64_t numel, float clamp_scale,
                                       OnecatStream stream);

typedef struct OnecatMoeSigmoidTopkDesc {
  const void* hidden_fp16;       // gate_sigmoid_bias_topk_fp16 only: [num_tokens, hidden_size] FP16
  const void* gate_weight_fp16;  // gate_sigmoid_bias_topk_fp16 only: [num_experts, hidden_size] FP16
  const float* logits_fp32;      // sigmoid_bias_topk_fp32 only: [num_tokens, num_experts] FP32
  const float* router_biases;    // Optional [num_experts] FP32 (NULL = no bias)
  float* logits_scratch;         // Optional [num_tokens, num_experts] FP32 scratch for 2D split-E gate GEMV
  int32_t* out_topk_ids;         // [num_tokens, top_k] int32
  float* out_topk_weights;       // [num_tokens, top_k] FP32
  int32_t num_tokens;
  int32_t hidden_size;           // gate_sigmoid_bias_topk_fp16 only
  int32_t num_experts;           // Fast path up to 1024; generic fallback for larger counts
  int32_t top_k;                 // Supported range: 1..32
  float routed_scale;
  bool bias_on_logits;           // false = score space (sigmoid(logits) + bias); true = logit space (logits + bias)
} OnecatMoeSigmoidTopkDesc;

OnecatStatus onecat_moe_sigmoid_bias_topk_fp32(
    const OnecatMoeSigmoidTopkDesc* desc, OnecatStream stream);

OnecatStatus onecat_moe_gate_sigmoid_bias_topk_fp16(
    const OnecatMoeSigmoidTopkDesc* desc, OnecatStream stream);

#ifdef __cplusplus
}
#endif
