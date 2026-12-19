// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 GEMM & Quantized Linear SM70 Kernel C ABI.
// STRICT HYGIENE: 100% pure C. Zero CUDA / cuBLAS / NCCL / Torch / Python headers.
#pragma once

#include "onecat/types.h"

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Family 1: GEMM / Quantized Linear (FP16, NVFP4, FP8, INT8/INT4 QPN, LM-Head)
// ============================================================================

typedef struct OnecatGemmFp16Desc {
  const void* a;     // [M, K] FP16
  const void* b;     // [N, K] FP16 (row-major B, i.e., C = A @ B^T)
  const void* bias;  // optional [N] FP16 (NULL = no bias)
  void* c;           // [M, N] FP16 (or FP32 when out_fp32=true)
  int32_t m;
  int32_t n;
  int32_t k;
  float alpha;
  float beta;
  bool out_fp32;
  bool accumulate_fp32;  // Force FP32 accumulation (required for V100 precision
                         // parity)
} OnecatGemmFp16Desc;

OnecatStatus onecat_gemm_fp16(OnecatSession sess,
                              const OnecatGemmFp16Desc* desc,
                              OnecatStream stream);

typedef struct OnecatGemmNvfp4Desc {
  const void* input;         // [M, K] FP16
  const void* weight_codes;  // Packed NVFP4 (layout specified below)
  const void*
      weight_scales;  // FP8 E4M3 group-16 scales (layout matches weight_codes)
  const void*
      global_scale;  // Device FP32 scalar (1/global_scale or combined scale)
  float global_scale_host;  // Host FP32 multiplier (applied if global_scale ==
                            // NULL)
  const void* bias;         // Optional [N] FP16
  void* output;             // [M, N] FP16
  void* workspace;  // Optional scratch buffer (for prefill dequant+cuBLASLt)
  size_t workspace_bytes;
  int32_t m;
  int32_t n;
  int32_t k;
  OnecatQuantLayout layout;  // RAW, NVFP4_QPN2, NVFP4_TURBOMIND
  bool fuse_silu_mul;  // If true: weights are [2*N_out, K] gate+up -> output
                       // [M, N_out]
} OnecatGemmNvfp4Desc;

OnecatStatus onecat_gemm_nvfp4(OnecatSession sess,
                               const OnecatGemmNvfp4Desc* desc,
                               OnecatStream stream);

// Offline/load-time NVFP4 layout repacker (Raw [N, K/2] + [N, K/16] -> SM70
// QPN2). Signature preserved for direct onecat-weights loader call site.
OnecatStatus onecat_repack_nvfp4_to_qpn2(OnecatSession sess,
                                         const void* raw_codes,
                                         const void* raw_scales,
                                         void* out_qpn2_codes,
                                         void* out_qpn2_scales, int32_t n,
                                         int32_t k, OnecatStream stream);

typedef struct OnecatDequantNvfp4Desc {
  const void* weight_codes;
  const void* weight_scales;
  void* out_fp16;
  float global_scale;
  int32_t n;
  int32_t k;
  OnecatQuantLayout layout;
} OnecatDequantNvfp4Desc;

// Dequantize NVFP4 weights to FP16 [N, K] (for large-M prefill cuBLASLt &
// parity tests).
OnecatStatus onecat_dequant_nvfp4_to_fp16(OnecatSession sess,
                                          const OnecatDequantNvfp4Desc* desc,
                                          OnecatStream stream);

typedef struct OnecatGemmFp8Desc {
  const void* input;          // [M, K] FP16
  const void* weight_codes;   // FP8 E4M3 (Block32/128 or QPN8)
  const void* weight_scales;  // FP32 block scales [ceil(N/bn), ceil(K/bk)] or
                              // QPN8 scales
  const void* bias;           // Optional [N] FP16
  void* output;               // [M, N] FP16
  void* workspace;            // Scratch for prefill dequant
  size_t workspace_bytes;
  int32_t m;
  int32_t n;
  int32_t k;
  int32_t block_n;           // e.g. 128 or 32
  int32_t block_k;           // e.g. 128 or 32
  OnecatQuantLayout layout;  // FP8_BLOCK32 or FP8_QPN8
} OnecatGemmFp8Desc;

OnecatStatus onecat_gemm_fp8(OnecatSession sess, const OnecatGemmFp8Desc* desc,
                             OnecatStream stream);

// Fused 2-group FP8-QPN8 GEMM for grouped low-rank projections (e.g., MLA wo_a):
// input is [2, M, K] FP16, weights are contiguous [2, N/2, K] FP8-QPN8, and
// output is [M, N] FP16 directly (group 0 -> cols [0..N/2), group 1 -> [N/2..N)).
OnecatStatus onecat_gemm_fp8_grouped2_sm70(OnecatSession sess,
                                           const OnecatGemmFp8Desc* desc,
                                           OnecatStream stream);

// ---- Fast Quantization & Bounded INT8 LM-Head Helpers ----
OnecatStatus onecat_fp16_absmax(const void* data, int64_t numel,
                                float* dev_out_max, OnecatStream stream);

typedef struct OnecatQuantizeNvfp4Desc {
  const void* src_fp16;
  const int32_t* row_indices;
  void* out_codes;
  void* out_scales;
  int32_t num_rows;
  int32_t k;
  float global_scale;
} OnecatQuantizeNvfp4Desc;

OnecatStatus onecat_quantize_fp16_to_nvfp4_raw(
    const OnecatQuantizeNvfp4Desc* desc, OnecatStream stream);

OnecatStatus onecat_gather_rows_fp16(const void* src, const int32_t* indices,
                                     void* dst, int32_t num_seqs,
                                     int32_t stride_rows, int32_t hidden_size,
                                     OnecatStream stream);
OnecatStatus onecat_remap_ids_i32(int32_t* ids, const int32_t* vocab_map,
                                  int32_t count, OnecatStream stream);
OnecatStatus onecat_quantize_fp16_to_int8_g128_bounded(
    const void* w_fp16, void* w_i8, void* s_g128_fp16, float* e_row_l2,
    int32_t n, int32_t k, OnecatStream stream);

typedef struct OnecatBoundedLmHeadDesc {
  const void* x_fp16;
  const void* w_fp16;
  const void* w_i8;          // Phase 1 only (NULL in Phase 2)
  const void* s_g128_fp16;   // Phase 1 only
  const float* e_row_l2;     // Phase 1 only
  const void* gather_packed; // Phase 2 only
  void* workspace;
  size_t workspace_bytes;
  void* out_packed;
  int32_t tp_size;           // Phase 2 only
  int32_t m;
  int32_t n_local;
  int32_t k;
  int32_t vocab_offset;
} OnecatBoundedLmHeadDesc;

OnecatStatus onecat_bounded_int8_lm_head_phase1(
    const OnecatBoundedLmHeadDesc* desc, OnecatStream stream);
OnecatStatus onecat_bounded_int8_lm_head_phase2(
    const OnecatBoundedLmHeadDesc* desc, OnecatStream stream);

// ---- Wave-2 GEMM: NVFP4 QPN2 extended / direct-push, Packed M8 & HMMA884 ----
typedef struct OnecatNvfp4Qpn2ExDesc {
  const void* a_fp16;
  const void* a_k16;
  const void* w_codes;
  const void* w_scales;
  float global_scale;
  void* out_fp16;
  void* out_k16;
  void* workspace;
  size_t workspace_bytes;
  int32_t m;
  int32_t n;
  int32_t k;
  bool fuse_silu_mul;
} OnecatNvfp4Qpn2ExDesc;

OnecatStatus onecat_nvfp4_gemm_qpn2_ex(OnecatSession sess,
                                       const OnecatNvfp4Qpn2ExDesc* desc,
                                       OnecatStream stream);

typedef struct OnecatNvfp4DirectPushDesc {
  const void* a_fp16;
  const void* a_k16;
  const void* w_codes;
  const void* w_scales;
  float global_scale;
  void* out_fp16;
  void* workspace;
  size_t workspace_bytes;
  int32_t m;
  int32_t n;
  int32_t k;
  void* slot0_peer0;
  void* slot0_peer1;
  void* slot0_peer2;
  void* slot1_peer0;
  void* slot1_peer1;
  void* slot1_peer2;
  const uint32_t* push_gen;
  int32_t push_world_size;
} OnecatNvfp4DirectPushDesc;

OnecatStatus onecat_nvfp4_gemm_direct_push(
    OnecatSession sess, const OnecatNvfp4DirectPushDesc* desc,
    OnecatStream stream);

typedef struct OnecatGemmFp16HmmaDesc {
  const void* a;
  const void* b;
  void* c;
  void* workspace;
  size_t workspace_bytes;
  int32_t m;
  int32_t n;
  int32_t k;
  float alpha;
} OnecatGemmFp16HmmaDesc;

OnecatStatus onecat_gemm_fp16_hmma_sm70(OnecatSession sess,
                                        const OnecatGemmFp16HmmaDesc* desc,
                                        OnecatStream stream);

typedef struct OnecatGemmFp16MultiDesc {
  const void* a;
  const void* const* weights;
  void* const* outputs;
  const int32_t* n_list;
  int32_t num_outs;
  const void* w_tail16;
  void* out_tail16;
  int32_t m;
  int32_t k;
} OnecatGemmFp16MultiDesc;

OnecatStatus onecat_gemm_fp16_multi5_sm70(const OnecatGemmFp16MultiDesc* desc,
                                          OnecatStream stream);

OnecatStatus onecat_fp16_pack_m8_concat(const void* const* srcs,
                                        const int32_t* n_list, int32_t num_srcs,
                                        void* dst_packed, int32_t k,
                                        int32_t tile, OnecatStream stream);

typedef struct OnecatGemmFp16M8PackedDesc {
  const void* a;
  const void* w_packed;
  void* c;                 // Single output (NULL for split)
  void* const* outputs;    // Split outputs (NULL for single)
  const int32_t* n_list;   // Split N list (NULL for single)
  int32_t num_outs;
  int32_t m;
  int32_t n;
  int32_t k;
  int32_t tile;
  int32_t warps;
  float alpha;
  float beta;              // 0.0 = overwrite C; != 0.0 = accumulate into FP16 C
  float clamp_limit;       // >0: Clamped-ReLU^2; <0: ReLU^2; 0: linear
  int32_t a_row_stride;    // Row stride of A in FP16 elems (0 = contiguous k)
  int32_t out_fp32;        // Non-zero: write FP32 output (single linear c)
  const void* a1;          // Optional 2nd input [M, k1] for K-concat weight (NULL = single A)
  int32_t k0;              // Columns of `a` (mult of 16; 0 when a1 == NULL)
  int32_t k1;              // Columns of `a1` (mult of 16; 0 when a1 == NULL)
  int32_t a1_row_stride;   // Row stride of `a1` in FP16 elems (0 = contiguous k1)
} OnecatGemmFp16M8PackedDesc;

OnecatStatus onecat_gemm_fp16_m8_packed(const OnecatGemmFp16M8PackedDesc* desc,
                                        OnecatStream stream);

OnecatStatus onecat_gemm_fp16_m8_packed_split(
    const OnecatGemmFp16M8PackedDesc* desc, OnecatStream stream);

// ---- Wave-3 GEMM: Fused NVFP4 QKVZ+BA / Split-4 / M=1 Argmax, QPN8/QPN4 ----
typedef struct OnecatNvfp4QkvzBaDesc {
  const void* a_fp16;
  const void* qkvz_codes;
  const void* qkvz_scales;
  float qkvz_global_scale;
  const void* ba_fp16_weight;
  void* out_qkvz;
  void* out_ba;
  int32_t m;
  int32_t n_qkvz;
  int32_t n_ba;
  int32_t k;
} OnecatNvfp4QkvzBaDesc;

OnecatStatus onecat_nvfp4_gemm_qkvz_ba_m8(OnecatSession sess,
                                          const OnecatNvfp4QkvzBaDesc* desc,
                                          OnecatStream stream);

typedef struct OnecatNvfp4Qpn2Split4Desc {
  const void* a_fp16;
  const void* a_k16;
  const void* w_codes;
  const void* w_scales;
  float global_scale;
  void* out0;
  void* out1;
  void* out2;
  void* out3;
  int32_t w0;
  int32_t w1;
  int32_t w2;
  int32_t w3;
  void* workspace;
  size_t workspace_bytes;
  int32_t m;
  int32_t k;
} OnecatNvfp4Qpn2Split4Desc;

OnecatStatus onecat_nvfp4_gemm_qpn2_split4(
    OnecatSession sess, const OnecatNvfp4Qpn2Split4Desc* desc,
    OnecatStream stream);

typedef struct OnecatNvfp4ArgmaxRemapDesc {
  const void* a_fp16;
  const void* w_codes;
  const void* w_scales;
  float global_scale;
  const int32_t* vocab_map;
  void* out_packed;
  void* workspace;
  size_t workspace_bytes;
  int32_t n;
  int32_t k;
} OnecatNvfp4ArgmaxRemapDesc;

OnecatStatus onecat_nvfp4_gemm_qpn2_m1_argmax_remap(
    OnecatSession sess, const OnecatNvfp4ArgmaxRemapDesc* desc,
    OnecatStream stream);

OnecatStatus onecat_int8_qpn8_quant_pack_fp16(const void* const* srcs,
                                              const int32_t* n_list,
                                              int32_t num_srcs, void* dst_codes,
                                              void* dst_scales_f16, int32_t k,
                                              OnecatStream stream);

typedef struct OnecatGemmInt8Qpn8Desc {
  const void* a;
  const void* codes;
  const void* scales_f16;
  void* const* outputs;
  const int32_t* n_list;
  int32_t num_outs;
  const void* ba_weight;
  void* b_out;
  void* a_out;
  int32_t ba_n;
  int32_t m;
  int32_t k;
  float alpha;
} OnecatGemmInt8Qpn8Desc;

OnecatStatus onecat_gemm_int8_qpn8_sm70(const OnecatGemmInt8Qpn8Desc* desc,
                                        OnecatStream stream);

OnecatStatus onecat_gemm_int4_qpn4_sm70(const OnecatGemmInt8Qpn8Desc* desc,
                                        OnecatStream stream);

typedef struct OnecatLmHeadQpnDesc {
  const void* input;
  const void* codes;
  const void* scales_f16;
  const void* fp16_weight;  // Optional: certify_fp16 only
  const int32_t* hot_ids;   // Optional: hot_argmax only
  float* out_vals;
  int32_t* out_ids;
  int32_t m;
  int32_t n;
  int32_t k;
  int32_t vocab_offset;
} OnecatLmHeadQpnDesc;

OnecatStatus onecat_lm_head_int8_qpn8_argmax_sm70(
    const OnecatLmHeadQpnDesc* desc, OnecatStream stream);

OnecatStatus onecat_lm_head_int8_qpn8_certify_fp16_sm70(
    const OnecatLmHeadQpnDesc* desc, OnecatStream stream);

OnecatStatus onecat_int4_qpn4_quant_pack_fp16(const void* src_fp16,
                                              void* dst_codes,
                                              void* dst_scales_f16, int32_t n,
                                              int32_t k, OnecatStream stream);

OnecatStatus onecat_lm_head_int4_qpn4_argmax_sm70(
    const OnecatLmHeadQpnDesc* desc, OnecatStream stream);

OnecatStatus onecat_lm_head_int4_qpn4_hot_argmax_sm70(
    const OnecatLmHeadQpnDesc* desc, OnecatStream stream);

OnecatStatus onecat_lm_head_int8_qpn8_hot_argmax_sm70(
    const OnecatLmHeadQpnDesc* desc, OnecatStream stream);

OnecatStatus onecat_qpn_gather_rows_fp16(const void* src,
                                         const int32_t* row_ids, void* dst,
                                         int32_t num_rows, int32_t k,
                                         OnecatStream stream);

OnecatStatus onecat_lm_head_int4_qpn4_certify_fp16_sm70(
    const OnecatLmHeadQpnDesc* desc, OnecatStream stream);

OnecatStatus onecat_lm_head_int4_qpn4_topk_sm70(
    const OnecatLmHeadQpnDesc* desc, int32_t top_k, OnecatStream stream);

OnecatStatus onecat_lm_head_int8_qpn8_topk_sm70(
    const OnecatLmHeadQpnDesc* desc, int32_t top_k, OnecatStream stream);

// Top-64 of each row for sampling, packed as onecat_local_topk_fp16 packs k = 64: INT4 logits (left
// in `coarse_logits`, [m, n] FP16) choose up to 256 candidates and exact FP16-weight products rank them.
// The probe slot holds a ceiling for the logits of all tokens left out: a sampler that only uses
// tokens above every shard's ceiling sees exactly what full FP16 logits would give it. m <= 32.
OnecatStatus onecat_lm_head_int4_qpn4_sampled_topk_sm70(
    const OnecatLmHeadQpnDesc* desc, void* coarse_logits, void* out_packed,
    OnecatStream stream);

// ---- Wave-F1 Unified WNA16 (AWQ / GPTQ / W4A16 / W8A16) ----
typedef struct OnecatGemmWna16Desc {
  const void* input;    // [M, K] FP16
  const void* qweight;  // Row-major [N, K/(8/bits)] uint8 or AWQ_QPN/MARLIN packed
  const void* scales;   // FP16 [N, num_groups] (row-major) or QPN/Marlin packed
  const void* qzeros;   // Optional zero-points: [N, num_groups] FP16 or packed uint8
  const void* bias;     // Optional [N] FP16
  void* output;         // [M, N] FP16 (or [M, N/2] when fuse_silu_mul=true)
  void* workspace;      // Optional scratch (prefill tile-dequant + cuBLASLt / split-K)
  size_t workspace_bytes;
  int32_t m;
  int32_t n;
  int32_t k;
  int32_t bits;              // 4 (W4A16/AWQ/GPTQ) or 8 (W8A16)
  int32_t group_size;        // 32, 64, 128, or -1 (per-channel = K)
  bool has_zero_point;       // true = asymmetric (scale*(q-z)), false = symmetric (u4b8/u8b128)
  bool zeros_are_fp16;       // true = qzeros is FP16 [N, num_groups], false = packed uint4/uint8
  bool fuse_silu_mul;        // true = gate+up [2*N_out, K] -> silu(gate)*up [M, N_out]
  OnecatQuantLayout layout;  // ROW_MAJOR, AWQ_QPN, or MARLIN
} OnecatGemmWna16Desc;

OnecatStatus onecat_gemm_wna16(OnecatSession sess,
                               const OnecatGemmWna16Desc* desc,
                               OnecatStream stream);

// Signature preserved for direct onecat-weights loader call site.
OnecatStatus onecat_repack_wna16_to_qpn(
    OnecatSession sess, const void* src_qweight, const void* src_scales,
    const void* src_qzeros, void* dst_qweight, void* dst_scales,
    void* dst_qzeros, int32_t n, int32_t k, int32_t bits, int32_t group_size,
    bool has_zero_point, bool zeros_are_fp16, OnecatStream stream);

typedef struct OnecatDequantWna16Desc {
  const void* qweight;
  const void* scales;
  const void* qzeros;
  void* out_fp16;
  int32_t n;
  int32_t k;
  int32_t bits;
  int32_t group_size;
  bool has_zero_point;
  bool zeros_are_fp16;
  OnecatQuantLayout layout;
} OnecatDequantWna16Desc;

OnecatStatus onecat_dequant_wna16_to_fp16(OnecatSession sess,
                                          const OnecatDequantWna16Desc* desc,
                                          OnecatStream stream);

// ---- Wave-F1 Full 15-Format Native GGUF (__dp4a Decode + Tile-Dequant Prefill) ----
typedef struct OnecatGemmGgufDesc {
  const void* input;    // [M, K] FP16 (or Q8_1 [M, K/32] when input_is_q8_1=true)
  const void* weight;   // [N, K_blocks] native GGML raw blocks (exact llama.cpp layout)
  const void* bias;     // Optional [N] FP16
  void* output;         // [M, N] FP16 (or [M, N/2] when fuse_silu_mul=true)
  void* workspace;      // Scratch for Q8_1 activations or prefill tile-dequant FP16
  size_t workspace_bytes;
  int32_t m;
  int32_t n;
  int32_t k;
  OnecatGgmlType ggml_type;  // All 15 native SM70 formats (Q4_0..IQ1_M incl. IQ3_S)
  bool input_is_q8_1;        // true = `input` is pre-quantized Q8_1 (36B per 32 elems)
  bool fuse_silu_mul;        // true = gate+up [2*N_out, K] -> silu(gate)*up [M, N_out]
} OnecatGemmGgufDesc;

OnecatStatus onecat_gguf_quantize_q8_1(const void* input_fp16, void* out_q8_1,
                                       int32_t m, int32_t k,
                                       OnecatStream stream);

OnecatStatus onecat_gemm_gguf(OnecatSession sess,
                              const OnecatGemmGgufDesc* desc,
                              OnecatStream stream);

OnecatStatus onecat_dequant_gguf_to_fp16(const void* weight, void* out_fp16,
                                         int32_t n, int32_t k,
                                         OnecatGgmlType ggml_type,
                                         OnecatStream stream);

// ---- Wave-2.2.1 On-the-Fly BF16 Weight Linear (Zero FP16 Weight Overflow) ----
typedef struct OnecatGemmBf16Desc {
  const void* input;     // [M, K] FP16 (or FP32 when input_fp32=true)
  const void* weight;    // [N, K] raw BF16 uint16_t row-major (C = A @ B^T)
  const void* bias;      // Optional [N] FP16 (or FP32 when bias_fp32=true)
  void* output;          // [M, N] FP16 (or FP32 when out_fp32=true)
  void* workspace;       // Optional scratch for large-M tiled FP32 SGEMM
  size_t workspace_bytes;
  int32_t m;
  int32_t n;
  int32_t k;
  float alpha;           // Output scale (1.0f for standard linear)
  bool input_fp32;
  bool out_fp32;
  bool bias_fp32;
} OnecatGemmBf16Desc;

OnecatStatus onecat_gemm_bf16_forward(OnecatSession sess,
                                      const OnecatGemmBf16Desc* desc,
                                      OnecatStream stream);

// ---- Unified Multi-Quantization Dense Linear Ex (NVFP4/FP8/W4A16/W8A16/BF16/FP16/GGUF) ----
// Supports single projection, fused Gate+Up+SiLU-Mul (+ optional K16 twin),
// multi-weight / Split4 (up to 4 weights -> up to 4 outputs + optional FP16 BA tail),
// and DirectPush 1-Hop NVLink epilogue (M <= 256 / 512).
typedef struct OnecatDenseLinearExDesc {
  const void* a_fp16;          // [M, K] row-major FP16 activation
  const void* a_k16;           // Optional [K/16, M, 16] K16-packed activation
  const void* const* w_codes;  // [num_weights] weight code/data ptrs (1..4)
  const void* const* w_scales; // [num_weights] scale ptrs (optional for FP16/BF16/GGUF)
  const void* const* w_zeros;  // Optional [num_weights] zero-point ptrs (WNA16)
  const float* global_scales;  // Optional [num_weights] FP32 global scales (NVFP4)
  const void* ba_fp16_weight;  // Optional [n_ba, K] FP16 tail weight
  void* const* outputs;        // [num_outs] output FP16 ptrs (1..4)
  void* out_k16;               // Optional [N_out/16, M, 16] K16 twin (fused SiLU-Mul)
  void* out_ba;                // Optional [M, n_ba] FP16 output
  const int32_t* w_n_list;     // [num_weights] N of each weight tensor
  const int32_t* out_n_list;   // [num_outs] N of each output tensor
  void* workspace;             // Optional scratch buffer
  size_t workspace_bytes;
  void* slot0_peer0;           // Optional DirectPush mailbox (NULL = disabled)
  void* slot0_peer1;
  void* slot0_peer2;
  void* slot1_peer0;
  void* slot1_peer1;
  void* slot1_peer2;
  const uint32_t* push_gen;
  int32_t push_world_size;     // 0 = disabled, 2 or 4 = DirectPush 1-hop NVLink
  int32_t num_weights;         // 1..4
  int32_t num_outs;            // 1..4
  int32_t n_ba;                // 0 if no fused FP16 BA tail
  int32_t m;
  int32_t k;
  int32_t block_n;             // FP8 block_n (e.g. 128) or WNA16 bits (4/8)
  int32_t block_k;             // FP8 block_k (e.g. 128) or WNA16 group_size
  OnecatDtype weight_dtype;
  OnecatQuantLayout layout;
  OnecatGgmlType ggml_type;
  bool fuse_silu_mul;
  bool has_zero_point;
  bool zeros_are_fp16;
} OnecatDenseLinearExDesc;

OnecatStatus onecat_dense_linear_ex(OnecatSession sess,
                                    const OnecatDenseLinearExDesc* desc,
                                    OnecatStream stream);

// ---- Dynamic Multi-Tenant LoRA Batched BGMV (FP16) ----
typedef struct OnecatLoraBgmvDesc {
  const void* input;              // [num_tokens, in_features] FP16
  void* output;                   // [num_tokens, out_features] FP16 (in-place +=)
  const void* lora_a;             // [num_adapters, max_rank, in_features] FP16
  const void* lora_b;             // [num_adapters, out_features, max_rank] FP16
  const float* adapter_scales;    // [num_adapters] FP32 (lora_alpha / r)
  const int32_t* adapter_ranks;   // [num_adapters] active rank <= max_rank
  const int32_t* token_adapters;  // [num_tokens] adapter idx in [0, A), < 0 skip
  void* scratch;                  // [num_tokens, max_rank] FP32
  int32_t num_tokens;
  int32_t in_features;
  int32_t out_features;
  int32_t num_adapters;
  int32_t max_rank;               // 1..=128
} OnecatLoraBgmvDesc;

OnecatStatus onecat_lora_bgmv_add_fp16(const OnecatLoraBgmvDesc* desc,
                                       OnecatStream stream);

#ifdef __cplusplus
}
#endif
