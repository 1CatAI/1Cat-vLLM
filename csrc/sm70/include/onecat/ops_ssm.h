// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 SSM / GDN (Gated DeltaNet + Causal Conv1D)
// SM70 Kernel C ABI.
// STRICT HYGIENE: 100% pure C. Zero CUDA / cuBLAS / NCCL / Torch / Python headers.
#pragma once

#include "onecat/types.h"

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Family 5: SSM / GDN (Gated DeltaNet Linear Attention + Causal Conv1D)
// ============================================================================

typedef struct OnecatGdnStepDesc {
  const void* qkv;          // [num_tokens, qkv_dim] FP16 (post-projection)
  const void* z;            // [num_tokens, v_dim] FP16 (output gate)
  const void* b;            // [num_tokens, num_v_heads] FP16 (beta input)
  const void* a;            // [num_tokens, num_v_heads] FP16 (alpha input)
  const void* conv_weight;  // [qkv_dim, conv_kernel] FP16
  const void* conv_bias;    // Optional [qkv_dim] FP16
  const void* a_log;        // [num_v_heads] FP32
  const void* dt_bias;      // [num_v_heads] FP16 or FP32
  const void* norm_weight;  // [v_head_dim] FP16
  void* conv_state;  // [max_slots, qkv_dim, conv_kernel-1] FP16 (in-place
                     // updated)
  void* ssm_state;   // [max_slots, num_v_heads, k_head_dim, v_head_dim] FP32
                     // (in-place updated)
  const int32_t* state_slots;  // [num_seqs] input slot index per sequence
  const int32_t*
      out_state_slots;  // Optional [num_tokens] per-token output slot for spec
                        // verify (NULL = in-place state_slots)
  const int32_t*
      query_start_loc;  // [num_seqs + 1] token boundaries per sequence
  void* output;         // [num_tokens, v_dim] FP16
  void* workspace;  // Optional scratch for Chunked WY TensorCore prefill (NULL
                    // = sequential)
  size_t workspace_bytes;
  int32_t num_seqs;
  int32_t num_tokens;
  int32_t num_k_heads;
  int32_t num_v_heads;
  int32_t k_head_dim;
  int32_t v_head_dim;
  int32_t conv_kernel;  // Typically 4
  float rms_eps;
  bool dt_bias_fp32;
  bool gemma_norm;
} OnecatGdnStepDesc;

// Complete fused GDN step: CausalConv1D + SiLU + L2-Norm(Q,K) + DeltaRule +
// Gated RMSNorm. 100% AOT CUDA — zero Triton JIT! Handles both prefill
// (multi-token) and decode (1-token).
OnecatStatus onecat_gdn_forward(OnecatSession sess,
                                const OnecatGdnStepDesc* desc,
                                OnecatStream stream);

// Splits combined GDN projection tails [mixed_qkvz, mixed_ba] -> [qkv, z, b, a].
typedef struct OnecatGdnSplitDesc {
  const void* mixed_qkvz;
  const void* mixed_ba;
  void* out_qkv;
  void* out_z;
  void* out_b;
  void* out_a;
  int32_t num_tokens;
  int32_t qkv_dim;
  int32_t z_dim;
  int32_t ba_dim;
} OnecatGdnSplitDesc;

OnecatStatus onecat_gdn_split_qkvz_ba(const OnecatGdnSplitDesc* desc,
                                      OnecatStream stream);

// Causal Short-Conv / Attention-Residual blend.
typedef struct OnecatSconvStepDesc {
  const void* input;           // [num_tokens, channels] FP16
  const void* weight;          // [channels, kernel_size] FP16
  const void* bias;            // Optional [channels] FP16
  void* conv_state;            // [max_slots, channels, kernel_size - 1] FP16
  const int32_t* state_slots;  // [num_seqs]
  const int32_t* query_start_loc;  // [num_seqs + 1]
  void* output;                    // [num_tokens, channels] FP16
  int32_t num_seqs;
  int32_t num_tokens;
  int32_t channels;
  int32_t kernel_size;
  bool apply_silu;
} OnecatSconvStepDesc;

OnecatStatus onecat_sconv_forward(OnecatSession sess,
                                  const OnecatSconvStepDesc* desc,
                                  OnecatStream stream);

OnecatStatus onecat_attn_res_blend_fp16(const void* prev, const void* cur,
                                        const void* alpha, void* out,
                                        int32_t num_tokens, int32_t hidden_size,
                                        OnecatStream stream);

// ---- Wave-2 SSM / GDN: VK-layout forward & 3-in-1 fused speculative verify
// ----
OnecatStatus onecat_gdn_forward_vk(OnecatSession sess,
                                   const OnecatGdnStepDesc* desc,
                                   OnecatStream stream);

typedef struct OnecatGdnVerify3In1Desc {
  const void* qkv_ptr;
  const void* z_ptr;
  const void* b_ptr;
  const void* a_ptr;
  const void* conv_weight;
  const void* conv_bias;
  const void* a_log;
  const void* dt_bias;
  const void* norm_weight;
  void* conv_state;
  void* ssm_state;
  void* rbuf;
  void* conv_hist;
  const int32_t* state_slots;
  const int32_t* query_start_loc;
  const int32_t* replay_lens;
  const int32_t* rmap;
  void* output;
  void* out_k16;
  float* o_f32_scratch;  // Optional [num_tokens, num_v_heads, 128] FP32
                         // workspace for pre-RMSNorm recurrence outputs (when
                         // non-null, avoids FP16 truncation before RMSNorm;
                         // when NULL, falls back to staging in `output`).
  int32_t num_seqs;
  int32_t num_tokens;
  int32_t num_k_heads;
  int32_t num_v_heads;
  int32_t num_slots;
  int32_t rbuf_nmax;
  int32_t qkv_row_stride;
  int32_t z_row_stride;
  int32_t ba_row_stride;
  float rms_eps;
  bool dt_bias_fp32;
  bool gemma_norm;
} OnecatGdnVerify3In1Desc;

OnecatStatus onecat_gdn_verify_fused_3in1(OnecatSession sess,
                                          const OnecatGdnVerify3In1Desc* desc,
                                          OnecatStream stream);

// ---- Wave-3 SSM / Short-Conv Residual & Dynamic, AttnRes Stack & Loop ----
typedef struct OnecatSconvResidualDesc {
  const void* input;               // [num_tokens, channels] FP16
  const void* weight;              // [channels, kernel_size] FP16 (oldest tap first)
  const void* residual;            // Optional [num_tokens, channels] FP16
  const void* addend;              // Optional [num_tokens, channels] FP16
  void* conv_state;                // [max_slots, channels, kernel_size - 1] FP16
  const int32_t* state_slots;      // [num_seqs]
  const int32_t* query_start_loc;  // [num_seqs + 1]
  void* output;                    // [num_tokens, channels] FP16
  int32_t num_seqs;
  int32_t num_tokens;
  int32_t channels;
  int32_t kernel_size;
  float output_scale;              // <= 0 defaults to rsqrt(kernel_size + 1)
} OnecatSconvResidualDesc;

OnecatStatus onecat_sconv_residual_forward(
    OnecatSession sess, const OnecatSconvResidualDesc* desc,
    OnecatStream stream);

OnecatStatus onecat_sconv_residual_verify(
    OnecatSession sess, const OnecatSconvResidualDesc* desc,
    const int32_t* out_state_slots, OnecatStream stream);

typedef struct OnecatSconvDynamicDesc {
  const void* input;               // [num_tokens, num_heads * head_dim] FP16
  const void* static_weight;       // [kernel_size, num_heads * head_dim] FP16 (newest tap first)
  const void* dyn_weight;          // [num_tokens, num_heads, kernel_size] FP16 (newest tap first)
  void* conv_state;                // [max_slots, num_heads * head_dim, kernel_size - 1] FP16
  const int32_t* state_slots;      // [num_seqs]
  const int32_t* query_start_loc;  // [num_seqs + 1]
  void* output;                    // [num_tokens, num_heads * head_dim] FP16
  int32_t num_seqs;
  int32_t num_tokens;
  int32_t num_heads;
  int32_t head_dim;
  int32_t kernel_size;
  float output_scale;              // <= 0 defaults to rsqrt(2 * kernel_size + 1)
} OnecatSconvDynamicDesc;

OnecatStatus onecat_sconv_dynamic_forward(OnecatSession sess,
                                          const OnecatSconvDynamicDesc* desc,
                                          OnecatStream stream);

OnecatStatus onecat_sconv_dynamic_verify(OnecatSession sess,
                                         const OnecatSconvDynamicDesc* desc,
                                         const int32_t* out_state_slots,
                                         OnecatStream stream);

typedef struct OnecatAttnResStackDesc {
  const void* stack;           // Optional [num_stack, stack_stride_tokens, hidden_size] FP16
  const void* last;            // [num_tokens, hidden_size] FP16
  const void* addend;          // Optional [num_tokens, hidden_size] FP16
  const float* queries_fp32;   // [num_queries, hidden_size] FP32 (pre-scaled by H^-0.5)
  const void* norm_weight;     // Optional [num_queries, hidden_size] FP16 (NULL => FP32 output)
  void* output;                // [num_queries, num_tokens, hidden_size] FP16 or FP32
  int32_t num_tokens;
  int32_t num_stack;
  int32_t num_queries;
  int32_t hidden_size;
  int32_t stack_stride_tokens;
  float eps;
  float norm_eps;
  bool normalize_values;
} OnecatAttnResStackDesc;

OnecatStatus onecat_attn_res_stack_mix(const OnecatAttnResStackDesc* desc,
                                       OnecatStream stream);

typedef struct OnecatLoopControllerDesc {
  const float* dest_fp32;         // [num_dest_streams, num_tokens, hidden_size] FP32
  const float* msg_fp32;          // [num_streams, num_tokens, hidden_size] FP32
  const float* gain_forget_fp32;  // blend_norm only: [num_streams, num_tokens, 2*H] FP32
  const void* norm_weight;        // blend_norm only: [num_norm_streams, hidden_size] FP16
  void* output_fp16;              // pair_norm: [S, T, 2*H]; blend_norm: [S, T, H] FP16
  int32_t num_streams;
  int32_t num_dest_streams;
  int32_t num_norm_streams;
  int32_t num_tokens;
  int32_t hidden_size;
  float eps;
  float norm_eps;
} OnecatLoopControllerDesc;

OnecatStatus onecat_loop_controller_pair_norm(
    const OnecatLoopControllerDesc* desc, OnecatStream stream);

OnecatStatus onecat_loop_controller_blend_norm(
    const OnecatLoopControllerDesc* desc, OnecatStream stream);

// ---- Wave-4 SSM / Gated DeltaProduct (Rank-R Householder Linear Attn) ----
// Exact layout (generalized; zero model/shape hardcoding):
//   q_dim    = num_k_heads * k_head_dim
//   k_dim    = num_k_heads * householder_rank * k_head_dim  (head-major [Hk, R, Dk])
//   v_dim    = num_v_heads * householder_rank * v_head_dim  (head-major [Hv, R, Dv])
//   conv_dim = q_dim + k_dim + v_dim
//   out_dim  = num_v_heads * v_head_dim
typedef struct OnecatGdpStepDesc {
  const void* qkv_raw;          // [num_tokens, conv_dim] FP16 (stride qkv_row_stride)
  const void* gate_z;           // [num_tokens, out_dim] FP16 (stride z_row_stride)
  const void* decay_raw;        // [num_tokens, num_v_heads] FP16 (stride decay_row_stride)
  const void* beta_raw;         // [num_tokens, num_v_heads * R] FP16 [Hv, R] (stride beta_row_stride)
  const void* conv_weight;      // [conv_dim, conv_kernel] FP16 (oldest tap first)
  const void* conv_bias;        // Optional [conv_dim] FP16 (NULL = 0)
  const void* a_log;            // [num_v_heads] FP32
  const void* dt_bias;          // Optional [num_v_heads] FP32 or FP16 (NULL = 0)
  const void* o_norm_weight;    // [out_dim] FP16 if per_channel_norm_weight, else [v_head_dim] FP16
  void* conv_state;             // [max_slots, conv_dim, conv_kernel - 1] FP16
  void* ssm_state;              // [max_slots, num_v_heads, v_head_dim, k_head_dim] FP32 (VK layout)
  const int32_t* state_slots;   // [num_seqs] input slot per sequence (< 0 = skip/padding)
  const int32_t* out_state_slots;  // Optional [num_tokens] per-token snapshot slot (NULL = in-place)
  const int32_t* query_start_loc;  // [num_seqs + 1] token boundaries per sequence
  void* qkv_conv_scratch;       // [num_tokens, conv_dim] FP16 workspace for post-conv1d+SiLU [q,k,v]
  float* o_f32_scratch;         // Optional [num_tokens, out_dim] FP32 pre-norm staging (NULL = stage in output)
  void* output;                 // [num_tokens, out_dim] FP16 (stride out_row_stride)
  int32_t num_seqs;
  int32_t num_tokens;
  int32_t num_k_heads;
  int32_t num_v_heads;
  int32_t k_head_dim;
  int32_t v_head_dim;
  int32_t householder_rank;     // R >= 1 (fast unrolled path for 1 <= R <= 4)
  int32_t conv_kernel;          // Typically 4
  int32_t qkv_row_stride;       // FP16 elements per row of qkv_raw (0 = conv_dim)
  int32_t z_row_stride;         // FP16 elements per row of gate_z (0 = out_dim)
  int32_t decay_row_stride;     // FP16 elements per row of decay_raw (0 = num_v_heads)
  int32_t beta_row_stride;      // FP16 elements per row of beta_raw (0 = num_v_heads * R)
  int32_t out_row_stride;       // FP16 elements per row of output (0 = out_dim)
  float rms_eps;                // RMSNorm epsilon (<= 0 defaults to 1e-5f)
  float qk_l2_eps;              // Q/K L2-norm epsilon (<= 0 defaults to 1e-6f)
  float decay_lower_bound;      // Min log-decay clamp (finite && < 0 enables clamp; >= 0 disables)
  bool dt_bias_fp32;            // true: dt_bias is FP32; false: FP16
  bool norm_before_gate;        // false: RMSNorm(o * silu(z)) * w; true: RMSNorm(o) * w * silu(z)
  bool per_channel_norm_weight; // true: o_norm_weight is [out_dim]; false: [v_head_dim]
} OnecatGdpStepDesc;

// Fused SM70 AOT Gated DeltaProduct step: CausalConv1D+SiLU + Rank-R
// Householder DeltaRule recurrence (single decay before r=0, single readout
// after r=R-1) + Gated RMSNorm. Supports prefill, decode, and speculative
// verify snapshots via out_state_slots.
OnecatStatus onecat_gdp_forward(OnecatSession sess,
                                const OnecatGdpStepDesc* desc,
                                OnecatStream stream);

#ifdef __cplusplus
}
#endif
