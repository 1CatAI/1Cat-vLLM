// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 MoE (Router, NVFP4/FP8/MXFP4 Grouped & Skinny MoE)
// SM70 Kernel C ABI.
// STRICT HYGIENE: 100% pure C. Zero CUDA / cuBLAS / NCCL / Torch / Python headers.
#pragma once

#include "onecat/types.h"

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Family 4: MoE (Router, Permute, NVFP4/FP8/MXFP4 Grouped & Skinny MoE)
// ============================================================================

typedef struct OnecatMoeRouterDesc {
  const void* logits;         // [num_tokens, num_experts] FP16 or FP32
  const void* e_score_bias;   // Optional [num_experts] FP32 (DeepSeek noaux_tc)
  int32_t* out_expert_ids;    // [num_tokens, top_k]
  float* out_expert_weights;  // [num_tokens, top_k]
  int32_t num_tokens;
  int32_t num_experts;
  int32_t top_k;
  int32_t scoring_func;  // 0 = softmax, 1 = sigmoid, 2 = sqrtsoftplus
  bool norm_topk_prob;
  float routed_scaling_factor;
  bool logits_fp32;
} OnecatMoeRouterDesc;

OnecatStatus onecat_moe_router_topk(const OnecatMoeRouterDesc* desc,
                                    OnecatStream stream);

typedef struct OnecatMoeFusedDesc {
  const void* hidden_states;  // [num_tokens, hidden_size] FP16
  const void* w13_codes;      // [num_experts, 2*inter, hidden] quantized
  const void* w13_scales;
  const void* w2_codes;  // [num_experts, hidden, inter] quantized
  const void* w2_scales;
  const int32_t* expert_ids;    // [num_tokens, top_k]
  const float* expert_weights;  // [num_tokens, top_k]
  void* output;                 // [num_tokens, hidden_size] FP16
  void* workspace;
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_experts;
  int32_t top_k;
  int32_t hidden_size;
  int32_t intermediate_size;
  float swiglu_limit;  // <= 0 disables clamp (DSv4.1 uses 10.0)
  OnecatQuantLayout layout;
  int32_t block_n;
  int32_t block_k;
  const float* per_expert_scale;  // Optional [num_experts] FP32 (NULL => 1.0f)
  OnecatMoeActivation activation; // 0 = SwiGLU, 1 = GeGLU (gelu_tanh)
} OnecatMoeFusedDesc;

OnecatStatus onecat_moe_fused_forward(OnecatSession sess,
                                      const OnecatMoeFusedDesc* desc,
                                      OnecatStream stream);

OnecatStatus onecat_moe_fused_forward_fp32(OnecatSession sess,
                                           const OnecatMoeFusedDesc* desc,
                                           OnecatStream stream);

OnecatStatus onecat_moe_fp8_block128_prefill(
    OnecatSession sess, const OnecatMoeFusedDesc* desc, OnecatStream stream);

// ---- Wave-2 MoE: Skinny FP8 QPN8 + Fused Router-Shared-Plan ----
OnecatStatus onecat_moe_fp8_qpn8_prepack(const void* src_qweight,
                                         void* dst_qcodes, int32_t num_experts,
                                         int32_t n, int32_t k,
                                         OnecatStream stream);

OnecatStatus onecat_moe_fp8_prescale_f32_to_f16(const float* src_scale_inv,
                                                void* dst_scale_f16,
                                                int32_t count,
                                                OnecatStream stream);

typedef struct OnecatMoeSkinnyW13Desc {
  const void* x;
  const void* w13_qcodes;
  const void* w13_scales_f16;
  const int32_t* perm;
  const int32_t* gids;
  const int32_t* goff;
  void* inter_slots;
  int32_t num_tokens;
  int32_t num_experts;
  int32_t hidden_size;  // <= 0 defaults to 2048
  int32_t inter_size;
  int32_t top_k;        // <= 0 defaults to 8
  float swiglu_limit;
} OnecatMoeSkinnyW13Desc;

OnecatStatus onecat_moe_skinny_fp8_w13_silu(
    const OnecatMoeSkinnyW13Desc* desc, OnecatStream stream);

typedef struct OnecatMoeSkinnyW2Desc {
  void* p2p_ll_handle;  // Optional P2P-LL handle for direct-push HCX (NULL disables)
  const void* inter_slots;
  const void* w2_qcodes;
  const void* w2_scales_f16;
  const float* topk_weights;
  const int32_t* perm;
  const int32_t* gids;
  const int32_t* goff;
  const void* hidden_x;
  const void* shared_act;
  const void* shared_down_w;
  const void* shared_gate_w;
  void* output;
  void* workspace;         // Optional zero-atomic W2 scratch workspace (NULL -> fallback)
  size_t workspace_bytes;  // Size in bytes of `workspace`
  int32_t num_tokens;
  int32_t hidden_size;  // <= 0 defaults to 2048
  int32_t inter_size;   // <= 0 defaults to 128
  int32_t top_k;        // <= 0 defaults to 8 (must be <= 32)
  int32_t num_experts;  // <= 0 defaults to S = num_tokens * top_k
} OnecatMoeSkinnyW2Desc;

OnecatStatus onecat_moe_skinny_fp8_w2_fused(
    const OnecatMoeSkinnyW2Desc* desc, OnecatStream stream);

typedef struct OnecatMoeSkinnyPrefillDesc {
  const void* x;
  const void* w13_qcodes;
  const void* w13_scales_f16;
  const void* w2_qcodes;
  const void* w2_scales_f16;
  const int32_t* topk_ids;
  const float* topk_weights;
  const void* shared_out;
  const void* shared_gate_logits;
  void* output;
  void* workspace;
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_experts;
  int32_t top_k;
  int32_t hidden_size;
  int32_t inter_size;
  float swiglu_limit;
} OnecatMoeSkinnyPrefillDesc;

OnecatStatus onecat_moe_skinny_fp8_prefill(
    const OnecatMoeSkinnyPrefillDesc* desc, OnecatStream stream);

OnecatStatus onecat_router_pack_fp16_weights(const void* src_rw, void* dst_rw,
                                             const void* src_sw, void* dst_sw,
                                             OnecatStream stream);

typedef struct OnecatMoeRouterPlanDesc {
  const void* x;
  const void* rw_packed;
  const void* sw_packed;
  void* router_out;
  void* shared_out;
  float* weights;
  int32_t* perm;
  int32_t* gids;
  int32_t* goff;
  int32_t num_tokens;
  int32_t num_experts;   // <= 0 defaults to 256
  int32_t hidden_size;   // <= 0 defaults to 2048
  int32_t shared_inter;  // <= 0 defaults to 128
  int32_t top_k;         // <= 0 defaults to 8
} OnecatMoeRouterPlanDesc;

OnecatStatus onecat_moe_router_plan_shared_up(
    const OnecatMoeRouterPlanDesc* desc, OnecatStream stream);

// ---- Wave-3 MoE: HCX-Fused FP8 Skinny W2, Native MXFP4 QPN MoE & Router ----
OnecatStatus onecat_moe_skinny_fp8_w2_fused_hcx(
    const OnecatMoeSkinnyW2Desc* desc, OnecatStream stream);

typedef struct OnecatMoeMxfp4PrepackDesc {
  void* codes_inout;
  void* scales_inout;
  float* gscales_out;
  void* workspace;
  size_t workspace_bytes;
  int32_t num_experts;
  int32_t n_rows;
  int32_t k_cols;
} OnecatMoeMxfp4PrepackDesc;

OnecatStatus onecat_moe_mxfp4_qpn_prepack(OnecatSession sess,
                                          const OnecatMoeMxfp4PrepackDesc* desc,
                                          OnecatStream stream);

typedef struct OnecatMoeMxfp4ForwardDesc {
  const void* hidden_states;
  const void* w13_qcodes;
  const void* w13_qscales;
  const float* w13_gscales;
  const void* w2_qcodes;
  const void* w2_qscales;
  const float* w2_gscales;
  const int32_t* expert_ids;
  const float* expert_weights;
  const void* shared_out_fp16;
  OnecatEvent shared_done_event;  // Optional event for overlap variant (NULL otherwise)
  float* output_fp32;
  void* workspace;
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_experts;
  int32_t top_k;
  int32_t hidden_size;
  int32_t intermediate_size;
  float swiglu_limit;
} OnecatMoeMxfp4ForwardDesc;

OnecatStatus onecat_moe_mxfp4_qpn_forward_fp32(
    OnecatSession sess, const OnecatMoeMxfp4ForwardDesc* desc,
    OnecatStream stream);

OnecatStatus onecat_moe_mxfp4_qpn_forward_overlap_fp32(
    OnecatSession sess, const OnecatMoeMxfp4ForwardDesc* desc,
    OnecatStream stream);

typedef struct OnecatMoeRouterSqrtSpDesc {
  const float* logits_fp32;   // Top-K variant (NULL for GEMV variant)
  const void* x_fp16;         // GEMV variant (NULL for Top-K variant)
  const void* w_fp16;         // GEMV variant (NULL for Top-K variant)
  const float* bias_fp32;
  float* ws_scores_fp32;      // GEMV variant scratch
  int32_t* out_ids;
  float* out_weights;
  int32_t num_tokens;
  int32_t num_experts;
  int32_t hidden_size;        // GEMV variant only
  int32_t top_k;
  float routed_scaling_factor;
  bool norm_topk_prob;
} OnecatMoeRouterSqrtSpDesc;

OnecatStatus onecat_moe_router_topk_sqrtsoftplus_fp32(
    const OnecatMoeRouterSqrtSpDesc* desc, OnecatStream stream);

OnecatStatus onecat_moe_router_gemv_topk_sqrtsoftplus_fp32(
    const OnecatMoeRouterSqrtSpDesc* desc, OnecatStream stream);

// ---- Wave-F1 Unified MoE WNA16 (AWQ / GPTQ / W4A16 / W8A16) ----
typedef struct OnecatMoeWna16Desc {
  const void* hidden_states;    // [num_tokens, hidden_size] FP16
  const void* w13_qweight;      // [num_experts, 2*inter, hidden/(8/bits)]
  const void* w13_scales;       // [num_experts, 2*inter, hidden/group_size] FP16
  const void* w13_qzeros;       // Optional
  const void* w2_qweight;       // [num_experts, hidden, inter/(8/bits)]
  const void* w2_scales;        // [num_experts, hidden, inter/group_size] FP16
  const void* w2_qzeros;        // Optional
  const int32_t* expert_ids;    // [num_tokens, top_k]
  const float* expert_weights;  // [num_tokens, top_k]
  void* output;                 // [num_tokens, hidden_size] FP16
  void* workspace;
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_experts;
  int32_t top_k;
  int32_t hidden_size;
  int32_t intermediate_size;
  int32_t bits;                 // 4 or 8
  int32_t group_size;           // 32, 64, 128, or -1
  bool has_zero_point;
  bool zeros_are_fp16;
  float swiglu_limit;           // <= 0 disables clamp
  OnecatQuantLayout layout;     // ROW_MAJOR, AWQ_QPN, or MARLIN
  const float* per_expert_scale;  // Optional [num_experts] FP32 (NULL => 1.0f)
  OnecatMoeActivation activation; // 0 = SwiGLU, 1 = GeGLU (gelu_tanh)
} OnecatMoeWna16Desc;

OnecatStatus onecat_moe_wna16_forward(OnecatSession sess,
                                      const OnecatMoeWna16Desc* desc,
                                      OnecatStream stream);

// ---- Wave-F1 Full 15-Format Native GGUF MoE (__dp4a + Fused SwiGLU->Q8_1) ----
typedef struct OnecatMoeGgufDesc {
  const void* hidden_states;    // [num_tokens, hidden_size] FP16
  const void* w13_weight;       // [num_experts, 2*inter, hidden_blocks] raw GGML
  const void* w2_weight;        // [num_experts, hidden, inter_blocks] raw GGML
  const int32_t* expert_ids;    // [num_tokens, top_k]
  const float* expert_weights;  // [num_tokens, top_k]
  void* output;                 // [num_tokens, hidden_size] FP16
  void* workspace;
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_experts;
  int32_t top_k;
  int32_t hidden_size;
  int32_t intermediate_size;
  float swiglu_limit;           // <= 0 disables clamp
  OnecatGgmlType w13_type;      // Supports mixed quant (e.g. w13=IQ3_S, w2=IQ4_XS/Q4_K)
  OnecatGgmlType w2_type;
} OnecatMoeGgufDesc;

OnecatStatus onecat_moe_gguf_forward(OnecatSession sess,
                                     const OnecatMoeGgufDesc* desc,
                                     OnecatStream stream);

// ---- GGUF MoE split into W13 and W2 for tensor parallelism over the
// intermediate ("down rows", DeepSeek-V4.1 GGUF at TP > 1) ----
// W13: one rank's slice of the intermediate. inter_q8 receives
// [num_tokens * top_k, intermediate_size / 32] Q8_1 blocks (36 B each).
typedef struct OnecatMoeGgufW13Desc {
  const void* hidden_states;    // [num_tokens, hidden_size] FP16
  const void* w13_weight;       // [num_experts, 2*inter_local, hidden_blocks] raw GGML
  const int32_t* expert_ids;    // [num_tokens, top_k]
  void* inter_q8;               // [num_tokens*top_k, inter_local/32] BlockQ8_1
  void* workspace;              // >= hidden_size/32 * 36 B (more = larger token chunks)
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_experts;
  int32_t top_k;
  int32_t hidden_size;
  int32_t intermediate_size;    // this rank's slice
  float swiglu_limit;           // <= 0 disables clamp
  OnecatGgmlType w13_type;
  // Optional device table [num_experts] of per-expert W13 bases (device
  // memory or device-mapped pinned host memory: routed-expert offload). When
  // set, expert e is read at w13_expert_ptrs[e] and w13_weight may be null;
  // when null, at w13_weight + e * expert bytes.
  const void* const* w13_expert_ptrs;
} OnecatMoeGgufW13Desc;

OnecatStatus onecat_moe_gguf_w13_q8(OnecatSession sess,
                                    const OnecatMoeGgufW13Desc* desc,
                                    OnecatStream stream);

// W2: out_rows rows of W2 (one rank's slice of the hidden size) over the full
// intermediate. inter_q8 holds inter_ranks rank-major blocks of
// [num_slots, intermediate_size / inter_ranks / 32] Q8_1 groups (an
// all-gather of the W13 outputs). Row t of the output starts at
// t * out_ld + out_col_offset; only out_rows columns are written.
typedef struct OnecatMoeGgufW2Desc {
  const void* inter_q8;
  const void* w2_weight;        // [num_experts, out_rows, inter_blocks] raw GGML
  const int32_t* expert_ids;    // [num_tokens, top_k]
  const float* expert_weights;  // [num_tokens, top_k]
  void* output;                 // [num_tokens, out_ld] FP16, or FP32 if output_fp32
  int32_t num_tokens;
  int32_t num_slots;            // slots per rank block (>= num_tokens * top_k)
  int32_t num_experts;
  int32_t top_k;
  int32_t out_rows;
  int32_t out_ld;
  int32_t out_col_offset;
  int32_t intermediate_size;    // full W2 K
  int32_t inter_ranks;
  int32_t output_fp32;
  OnecatGgmlType w2_type;
  // Optional device table [num_experts] of per-expert W2 bases, as
  // w13_expert_ptrs above.
  const void* const* w2_expert_ptrs;
} OnecatMoeGgufW2Desc;

OnecatStatus onecat_moe_gguf_w2_accum(OnecatSession sess,
                                      const OnecatMoeGgufW2Desc* desc,
                                      OnecatStream stream);

// ---- GGUF MoE expert slot cache (routed experts offloaded to host memory) ----
// One layer of one rank keeps num_slots experts in device memory and the rest
// at num_host positions of device-mapped pinned host memory. The per-expert
// tables the GGUF MoE stages read (w13_expert_ptrs / w2_expert_ptrs) always
// point at an expert's current home. One step, before a pass's W13:
//   1. a one-warp kernel marks the pass's routed experts; a routed expert at a
//      host position takes the least recently used device slot no routed
//      expert of the pass uses (empty slots first), at most max_swaps per pass
//      (the rest are read in place over PCIe); the tables are updated;
//   2. a copy kernel swaps the bytes: the incoming expert from its host
//      position into the slot, the slot's previous expert (if any) back to that
//      host position (H2D and D2H at once, 16-byte loads when aligned).
// Everything lives in device memory and every launch is fixed-size: CUDA-graph
// safe. Layouts (per layer):
//   state  int32 [E + 2N + 1]: where[E] (>= 0 slot, < 0 -(host position + 1)),
//          slot_owner[N] (-1 empty), slot_stamp[N] (pass of last use), clock.
//   addrs  uint64 [2N + 2C + 4]: slot W13 bases [N], slot W2 bases [N], host
//          W13 bases [C], host W2 bases [C] (device-visible), then counters
//          hits / misses / swaps / spills (routed experts per pass, summed).
//   jobs   int32 [1 + 2 * max_swaps]: count, then (slot, host position) pairs;
//          the position is -(p + 1) when the slot was empty (nothing to save).
// Limits: E <= 1024, N <= 2048, max_swaps <= 256.
typedef struct OnecatMoeGgufExpertCacheDesc {
  const int32_t* expert_ids;  // [num_routes] (< 0 or >= E: skipped)
  uint64_t* w13_table;        // [E] live W13 bases
  uint64_t* w2_table;         // [E] live W2 bases
  int32_t* state;
  uint64_t* addrs;
  int32_t* jobs;              // scratch, may be shared by a rank's layers
  uint64_t* host_stats;       // optional [4]: counters mirrored (plain stores)
  uint64_t w13_expert_bytes;
  uint64_t w2_expert_bytes;
  int32_t num_routes;
  int32_t num_experts;
  int32_t num_slots;
  int32_t num_host;
  int32_t max_swaps;
} OnecatMoeGgufExpertCacheDesc;

OnecatStatus onecat_moe_gguf_expert_cache_step(
    OnecatSession sess, const OnecatMoeGgufExpertCacheDesc* desc,
    OnecatStream stream);

// dst[i] = to + (src[i] - lo) when src[i] lies in [lo, lo + len), else src[i]:
// an expert table with every host-resident expert moved into a staging copy
// of the host arena (n <= 65536).
OnecatStatus onecat_moe_gguf_expert_table_rebase(const uint64_t* src,
                                                 uint64_t* dst, int32_t n,
                                                 uint64_t lo, uint64_t len,
                                                 uint64_t to,
                                                 OnecatStream stream);

// ---- Wave-2.2.1 Native NVFP4 Skinny & Grouped MoE (Decode + Prefill) ----
typedef struct OnecatMoeNvfp4PrepackDesc {
  const void* raw_codes;   // [num_experts, n_rows, k_cols/2] uint8 RAW E2M1
  const void* raw_scales;  // [num_experts, n_rows, k_cols/16] uint8 FP8 E4M3FN
  void* dst_qcodes;        // QPN2 [E, N/32, K/16, 32] uint2 (or VEC4 interleaved)
  void* dst_qscales;       // QPN2 [E, N/32, K/16, 32] uint8 (or VEC4 uint32)
  int32_t num_experts;
  int32_t n_rows;          // Full N (W13: 2 * inter_size; W2: hidden_size)
  int32_t k_cols;
  bool vec4_interleaved;   // true = gate+up VEC4 (W13) or K-pair VEC4 (W2)
  bool is_w13;             // Only used when vec4_interleaved=true
} OnecatMoeNvfp4PrepackDesc;

OnecatStatus onecat_moe_nvfp4_qpn_prepack(
    const OnecatMoeNvfp4PrepackDesc* desc, OnecatStream stream);

typedef struct OnecatMoeSkinnyNvfp4W13Desc {
  const void* x;               // [num_tokens, hidden_size] FP16
  const void* w13_qcodes;      // QPN2 (or VEC4) packed E2M1 codes
  const void* w13_qscales;     // QPN2 (or VEC4) FP8 E4M3FN scales
  const float* w13_gscales;    // Optional [num_experts] FP32 global scales
  float w13_global_scale_host; // Applied when w13_gscales == NULL
  const int32_t* perm;         // [S] sorted slot indices
  const int32_t* gids;         // [max_groups] active expert IDs
  const int32_t* goff;         // [max_groups + 1] CSR group offsets
  void* inter_slots;           // [S, inter_size] FP16 SwiGLU output
  int32_t num_tokens;
  int32_t num_experts;
  int32_t hidden_size;
  int32_t inter_size;
  int32_t top_k;
  float swiglu_limit;          // <= 0 disables clamp
  bool vec4_interleaved;       // true = VEC4 gate+up interleaved layout
} OnecatMoeSkinnyNvfp4W13Desc;

OnecatStatus onecat_moe_skinny_nvfp4_w13_swiglu(
    const OnecatMoeSkinnyNvfp4W13Desc* desc, OnecatStream stream);

typedef struct OnecatMoeSkinnyNvfp4W2Desc {
  void* p2p_ll_handle;         // Optional P2P-LL handle for direct-push HCX
  const void* inter_slots;     // [S, inter_size] FP16
  const void* w2_qcodes;       // QPN2 (or VEC4) packed E2M1 codes
  const void* w2_qscales;      // QPN2 (or VEC4) FP8 E4M3FN scales
  const float* w2_gscales;     // Optional [num_experts] FP32 global scales
  float w2_global_scale_host;  // Applied when w2_gscales == NULL
  const float* topk_weights;   // [num_tokens, top_k] FP32 routing weights
  const int32_t* perm;         // [S] sorted slot indices
  const int32_t* gids;         // [max_groups] active expert IDs
  const int32_t* goff;         // [max_groups + 1] CSR group offsets
  const void* hidden_x;        // Optional [num_tokens, hidden_size] FP16
  const void* shared_act;      // Optional [num_tokens, inter_size] FP16
  const void* shared_down_w;   // Optional [hidden_size, inter_size] FP16
  const void* shared_gate_w;   // Optional [hidden_size] FP16
  void* output;                // [num_tokens, hidden_size] FP16
  void* workspace;             // Optional zero-atomic W2 scratch workspace (NULL -> fallback)
  size_t workspace_bytes;      // Size in bytes of `workspace`
  int32_t num_tokens;
  int32_t hidden_size;
  int32_t inter_size;
  int32_t top_k;
  int32_t num_experts;
  bool vec4_packed;            // true = K-pair VEC4 QPN2 layout
} OnecatMoeSkinnyNvfp4W2Desc;

OnecatStatus onecat_moe_skinny_nvfp4_w2(
    const OnecatMoeSkinnyNvfp4W2Desc* desc, OnecatStream stream);

typedef struct OnecatMoeNvfp4GroupedDesc {
  const void* hidden_states;      // [num_tokens, hidden_size] FP16
  const void* w13_codes;          // [E, ...] RAW or QPN2 (or VEC4) NVFP4 codes
  const void* w13_scales;         // [E, ...] FP8 E4M3FN scales
  const float* w13_gscales;       // Optional [E] FP32 global scales
  float w13_global_scale_host;    // Applied when w13_gscales == NULL
  const void* w2_codes;           // [E, ...] RAW or QPN2 (or VEC4) NVFP4 codes
  const void* w2_scales;          // [E, ...] FP8 E4M3FN scales
  const float* w2_gscales;        // Optional [E] FP32 global scales
  float w2_global_scale_host;     // Applied when w2_gscales == NULL
  const int32_t* expert_ids;      // [num_tokens, top_k]
  const float* expert_weights;    // [num_tokens, top_k]
  const void* shared_out;         // Optional [num_tokens, hidden_size] FP16
  const void* shared_gate_logits; // Optional [num_tokens] FP16 (NULL -> ungated)
  void* output;                   // [num_tokens, hidden_size] FP16
  void* workspace;
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_experts;
  int32_t top_k;
  int32_t hidden_size;
  int32_t intermediate_size;
  float swiglu_limit;             // <= 0 disables clamp
  OnecatQuantLayout layout;       // NVFP4_RAW or NVFP4_QPN2
  bool vec4_interleaved;          // true = VEC4 QPN2 layout for W13 & W2
  const float* per_expert_scale;  // Optional [num_experts] FP32 (NULL => 1.0f)
  OnecatMoeActivation activation; // 0 = SwiGLU, 1 = GeGLU (gelu_tanh)
} OnecatMoeNvfp4GroupedDesc;

OnecatStatus onecat_moe_nvfp4_grouped_forward(
    OnecatSession sess, const OnecatMoeNvfp4GroupedDesc* desc,
    OnecatStream stream);

// ---- Wave-2.2.1 Dense FP16 / BF16 MoE Forward (Zero BF16 Overflow) ----
typedef struct OnecatMoeDenseDesc {
  const void* hidden_states;    // [num_tokens, hidden_size] FP16
  const void* w13_weight;       // [num_experts, 2*inter, hidden] FP16 or BF16
  const void* w2_weight;        // [num_experts, hidden, inter] FP16 or BF16
  const int32_t* expert_ids;    // [num_tokens, top_k]
  const float* expert_weights;  // [num_tokens, top_k]
  void* output;                 // [num_tokens, hidden_size] FP16 or FP32
  void* workspace;              // Scratch [num_tokens * top_k * inter * 2] bytes
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_experts;
  int32_t top_k;
  int32_t hidden_size;
  int32_t intermediate_size;
  float swiglu_limit;           // <= 0 disables clamp
  OnecatDtype weight_dtype;     // ONECAT_DTYPE_FP16 or ONECAT_DTYPE_BF16
  bool out_fp32;
} OnecatMoeDenseDesc;

OnecatStatus onecat_moe_dense_forward(OnecatSession sess,
                                      const OnecatMoeDenseDesc* desc,
                                      OnecatStream stream);

// ---- Wave-2.2.4 GPU-Resident FP16 GeGLU MoE (CUDA-Graph Capturable) ----
// Optional `per_expert_scale` ([num_experts] FP32 device pointer, NULL = 1.0f).
OnecatStatus onecat_moe_fp16_geglu_forward(OnecatSession sess,
                                           const OnecatMoeDenseDesc* desc,
                                           const float* per_expert_scale,
                                           OnecatStream stream);

// ---- Softcapped SwiGLU MoE (NVFP4 RAW & Dense FP16/BF16) ----
// Exact formula: (gate_cap * tanh(g / gate_cap)) * sigmoid(g) * (up_cap * tanh(u / up_cap))
typedef struct OnecatMoeNvfp4SoftcapDesc {
  const void* hidden_states;      // [num_tokens, hidden_size] FP16
  const void* w13_codes;          // [E, 2*inter, hidden/2] uint8 NVFP4 RAW
  const void* w13_scales;         // [E, 2*inter, hidden/16] FP8 E4M3FN
  const float* w13_gscales;       // Optional [E] FP32 global scales
  float w13_global_scale_host;    // Applied when w13_gscales == NULL
  const void* w2_codes;           // [E, hidden, inter/2] uint8 NVFP4 RAW
  const void* w2_scales;          // [E, hidden, inter/16] FP8 E4M3FN
  const float* w2_gscales;        // Optional [E] FP32 global scales
  float w2_global_scale_host;     // Applied when w2_gscales == NULL
  const int32_t* expert_ids;      // [num_tokens, top_k]
  const float* expert_weights;    // [num_tokens, top_k]
  void* output;                   // [num_tokens, hidden_size] FP16
  void* workspace;                // Scratch >= num_tokens * top_k * inter * 2 bytes
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_experts;
  int32_t top_k;
  int32_t hidden_size;
  int32_t intermediate_size;
  float gate_softcap;             // <= 0 disables gate tanh softcap
  float up_softcap;               // <= 0 disables up tanh softcap
  OnecatQuantLayout layout;       // ONECAT_LAYOUT_NVFP4_RAW
} OnecatMoeNvfp4SoftcapDesc;

OnecatStatus onecat_moe_nvfp4_softcap_forward(
    OnecatSession sess, const OnecatMoeNvfp4SoftcapDesc* desc,
    OnecatStream stream);

typedef struct OnecatMoeDenseSoftcapDesc {
  const void* hidden_states;    // [num_tokens, hidden_size] FP16
  const void* w13_weight;       // [num_experts, 2*inter, hidden] FP16 or BF16
  const void* w2_weight;        // [num_experts, hidden, inter] FP16 or BF16
  const int32_t* expert_ids;    // [num_tokens, top_k]
  const float* expert_weights;  // [num_tokens, top_k]
  void* output;                 // [num_tokens, hidden_size] FP16 or FP32
  void* workspace;              // Scratch >= num_tokens * top_k * inter * 2 bytes
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_experts;
  int32_t top_k;
  int32_t hidden_size;
  int32_t intermediate_size;
  float gate_softcap;           // <= 0 disables gate tanh softcap
  float up_softcap;             // <= 0 disables up tanh softcap
  OnecatDtype weight_dtype;     // ONECAT_DTYPE_FP16 or ONECAT_DTYPE_BF16
  bool out_fp32;
} OnecatMoeDenseSoftcapDesc;

OnecatStatus onecat_moe_dense_softcap_forward(
    OnecatSession sess, const OnecatMoeDenseSoftcapDesc* desc,
    OnecatStream stream);

// ---- Non-Gated 2-Matrix Clamped-ReLU^2 Latent MoE (QPN MXFP4 / NVFP4) ----
// Exact activation: a = max(limit > 0 ? limit * tanh(y / limit) : y, 0)^2.
// Computes out[t] = sum_k expert_weights[t, k] * (W2[e] @ a(W1[e] @ x[t])).
typedef struct OnecatMoeMxfp4LatentDesc {
  const void* hidden_states;    // [num_tokens, hidden_size] FP16
  const void* w1_qcodes;        // QPN [E, I/32, H/16, 32] uint2 (non-gated)
  const void* w1_qscales;       // QPN [E, I/32, H/32 (MXFP4) or H/16 (NVFP4), 32] uint8
  const float* w1_gscales;      // [E] FP32 per-expert global scales (NULL => 1.0f in NVFP4)
  const void* w2_qcodes;        // QPN [E, H/32, I/16, 32] uint2
  const void* w2_qscales;       // QPN [E, H/32, I/32 (MXFP4) or I/16 (NVFP4), 32] uint8
  const float* w2_gscales;      // [E] FP32 per-expert global scales (NULL => 1.0f in NVFP4)
  const int32_t* expert_ids;    // [num_tokens, top_k]
  const float* expert_weights;  // [num_tokens, top_k] (normalized * routed_scale)
  void* output;                 // [num_tokens, hidden_size] FP16 (or FP32 if out_fp32)
  void* workspace;              // Scratch workspace (CUDA-Graph safe, 0 allocs)
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_experts;
  int32_t top_k;
  int32_t hidden_size;          // Latent dim (H % 64 == 0)
  int32_t intermediate_size;    // Per-rank expert intermediate dim (I % 64 == 0)
  float clamp_limit;            // > 0: limit * tanh(x / limit) before ReLU^2; <= 0: ReLU^2
  int32_t scale_mode;           // 0 = MXFP4_E8M0_32, 1 = NVFP4_FP8_16
  bool out_fp32;                // false = FP16 output, true = FP32 output
  bool defer_route_sum;         // Decode (M<=16) only: write FP32 [M*top_k, H] to output, skip sum
  const float* router_logits_fp32;  // Optional [M, E] FP32: fuse sigmoid-bias topk + route plan
  const float* router_biases;       // Optional [E] FP32 score-space biases
  int32_t* out_expert_ids;          // Required [M, top_k] when router_logits_fp32 != NULL
  float* out_expert_weights;        // Required [M, top_k] when router_logits_fp32 != NULL
  float routed_scale;               // Applied when router_logits_fp32 != NULL
} OnecatMoeMxfp4LatentDesc;

OnecatStatus onecat_moe_mxfp4_qpn_latent_forward(
    const OnecatMoeMxfp4LatentDesc* desc, OnecatStream stream);

#ifdef __cplusplus
}
#endif
