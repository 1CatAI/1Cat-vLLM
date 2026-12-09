#pragma once

#include <optional>
#include <string>
#include <torch/library.h>
#include <tuple>

#include "core/scalar_type.hpp"

#include <vector>

torch::Tensor weak_ref_tensor(torch::Tensor& tensor) {
  // Ensure tensor is on CUDA
  if (!tensor.is_cuda()) {
    throw std::runtime_error("Tensor must be on CUDA device");
  }

  // Get the raw data pointer
  void* data_ptr = tensor.data_ptr();

  // Get tensor sizes and strides
  std::vector<int64_t> sizes = tensor.sizes().vec();
  std::vector<int64_t> strides = tensor.strides().vec();

  // Get tensor options (dtype, device)
  auto options = tensor.options();

  // Create a new tensor from the raw data pointer
  auto new_tensor = torch::from_blob(data_ptr, sizes, strides, options);

  return new_tensor;
}

// rms_norm and fused_add_rms_norm declarations also exist in
// csrc/libtorch_stable/ops.h (torch::stable ABI for CUDA). They remain here
// because the CPU build still uses these torch::Tensor declarations.
void rms_norm(torch::Tensor& out, torch::Tensor& input, torch::Tensor& weight,
              double epsilon);

void fused_add_rms_norm(torch::Tensor& input, torch::Tensor& residual,
                        torch::Tensor& weight, double epsilon);

torch::Tensor fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
    torch::Tensor const& q_in, torch::Tensor const& kv, torch::Tensor& k_cache,
    torch::Tensor const& slot_mapping, torch::Tensor const& position_ids,
    torch::Tensor const& cos_sin_cache, int64_t q_head_padded, double eps,
    int64_t cache_block_size);

void silu_and_mul_per_block_quant(torch::Tensor& out,
                                  torch::Tensor const& input,
                                  torch::Tensor& scales, int64_t group_size,
                                  std::optional<torch::Tensor> scale_ub,
                                  bool is_scale_transposed);

// rotary_embedding also exist in csrc/libtorch_stable/ops.h (torch::stable
// ABI for CUDA). It remains here because the CPU build still uses these
// torch::Tensor declarations.
void rotary_embedding(torch::Tensor& positions, torch::Tensor& query,
                      std::optional<torch::Tensor> key, int64_t head_size,
                      torch::Tensor& cos_sin_cache, bool is_neox,
                      int64_t rope_dim_offset, bool inverse);

void silu_and_mul(torch::Tensor& out, torch::Tensor& input);

void silu_and_mul_clamp(torch::Tensor& out, torch::Tensor& input, double limit);

void silu_and_mul_quant(torch::Tensor& out, torch::Tensor& input,
                        torch::Tensor& scale);

void persistent_masked_m_silu_mul_quant(
    const at::Tensor& input,   // (E, T, 2*H)
    const at::Tensor& counts,  // (E)
    at::Tensor& y_q,           // (E, T, H) [OUT]
    at::Tensor& y_s,           // (E, T, H//group_size) [OUT]
    bool use_ue8m0);

void gelu_and_mul(torch::Tensor& out, torch::Tensor& input);

void gelu_tanh_and_mul(torch::Tensor& out, torch::Tensor& input);

void gelu_new(torch::Tensor& out, torch::Tensor& input);

void gelu_fast(torch::Tensor& out, torch::Tensor& input);

void gelu_quick(torch::Tensor& out, torch::Tensor& input);

void cutlass_mla_decode(torch::Tensor const& out, torch::Tensor const& q_nope,
                        torch::Tensor const& q_pe,
                        torch::Tensor const& kv_c_and_k_pe_cache,
                        torch::Tensor const& seq_lens,
                        torch::Tensor const& page_table, double scale);

torch::Tensor get_cuda_view_from_cpu_tensor(torch::Tensor& cpu_tensor);

#if !defined(USE_ROCM) && defined(ENABLE_SM70_TURBOMIND)
void silu_and_mul_interleaved(torch::Tensor& out, torch::Tensor& input);

std::vector<torch::Tensor> awq_sm70_prepare(torch::Tensor _kernel,
                                            torch::Tensor _scaling_factors,
                                            torch::Tensor _zeros,
                                            int64_t group_size,
                                            bool interleave_gated_silu);

std::vector<torch::Tensor> gguf_affine_sm70_prepare(torch::Tensor codes,
                                                    torch::Tensor scales,
                                                    torch::Tensor mins,
                                                    int64_t bits,
                                                    int64_t group_size);
void gguf_affine_gemm_sm70_out(torch::Tensor out, torch::Tensor input,
                               torch::Tensor weight, torch::Tensor stats,
                               int64_t bits, int64_t k_ld, int64_t q_ld,
                               int64_t group_size);
void gguf_affine_grouped_gemm_sm70_out(torch::Tensor out, torch::Tensor input,
                                       torch::Tensor offsets,
                                       torch::Tensor weight_ptrs,
                                       torch::Tensor stats_ptrs, int64_t bits,
                                       int64_t num_experts, int64_t group_size);

void gguf_affine_dequantize_sm70_out(torch::Tensor out, torch::Tensor weight,
                                     torch::Tensor stats, int64_t bits,
                                     int64_t group_size);
void gguf_affine_blas_sm70_out(torch::Tensor out, torch::Tensor input,
                               torch::Tensor weight, torch::Tensor stats,
                               int64_t bits, torch::Tensor scratch,
                               int64_t group_size);
std::vector<torch::Tensor> gguf_lut4_sm70_prepare(torch::Tensor codes,
                                                  torch::Tensor scales,
                                                  int64_t lut_id,
                                                  int64_t group_size);
void gguf_lut4_gemm_sm70_out(torch::Tensor out, torch::Tensor input,
                             torch::Tensor weight, torch::Tensor stats,
                             int64_t lut_id, int64_t k_ld, int64_t q_ld,
                             int64_t group_size);
void gguf_lut4_grouped_gemm_sm70_out(torch::Tensor out, torch::Tensor input,
                                     torch::Tensor offsets,
                                     torch::Tensor weight_ptrs,
                                     torch::Tensor stats_ptrs, int64_t lut_id,
                                     int64_t num_experts, int64_t group_size);

std::vector<torch::Tensor> awq_sm70_prepare_compact(
    torch::Tensor _kernel, torch::Tensor _scaling_factors, torch::Tensor _zeros,
    int64_t group_size, bool interleave_gated_silu);

void awq_sm70_dequantize_out(torch::Tensor out, torch::Tensor _kernel,
                             torch::Tensor _scaling_factors,
                             int64_t group_size);

std::vector<torch::Tensor> uint4_sm70_prepare(torch::Tensor _kernel,
                                              torch::Tensor _scaling_factors,
                                              torch::Tensor _zeros,
                                              int64_t group_size,
                                              bool interleave_gated_silu);

std::vector<torch::Tensor> fp8_sm70_prepare(torch::Tensor _kernel,
                                            torch::Tensor _scaling_factors,
                                            int64_t group_size,
                                            bool interleave_gated_silu);

void fp8_sm70_dequantize_out(torch::Tensor out, torch::Tensor _kernel,
                             torch::Tensor _scaling_factors,
                             int64_t group_size);

std::vector<torch::Tensor> mxfp4_sm70_prepare(torch::Tensor _kernel,
                                              torch::Tensor _scaling_factors,
                                              int64_t group_size,
                                              bool interleave_gated_silu);

std::vector<torch::Tensor> nvfp4_sm70_prepare(torch::Tensor _kernel,
                                              torch::Tensor _scaling_factors,
                                              int64_t group_size,
                                              bool interleave_gated_silu);

std::vector<torch::Tensor> sm70_f16_prepare(torch::Tensor _kernel);

void sm70_glm53_tp8_cublaslt_out(torch::Tensor out, torch::Tensor input,
                                 torch::Tensor weight);

torch::Tensor awq_gemm_sm70(torch::Tensor _in_feats, torch::Tensor _kernel,
                            torch::Tensor _scaling_factors, int64_t group_size,
                            int64_t k_ld, int64_t q_ld);

torch::Tensor sm70_f16_gemm(torch::Tensor _in_feats, torch::Tensor _kernel);

void awq_gemm_sm70_out(torch::Tensor out, torch::Tensor _in_feats,
                       torch::Tensor _kernel, torch::Tensor _scaling_factors,
                       int64_t group_size, int64_t k_ld, int64_t q_ld,
                       bool gated_silu);

void awq_gemm_sm70_out_tile_reduce(
    torch::Tensor out, torch::Tensor staging, torch::Tensor _in_feats,
    torch::Tensor _kernel, torch::Tensor _scaling_factors, int64_t group_size,
    int64_t k_ld, int64_t q_ld, int64_t fa_ptr, int64_t tile_numel,
    int64_t reducer_blocks, int64_t kernel_reducer_blocks, bool overlap);

void fp8_gemm_sm70_out(torch::Tensor out, torch::Tensor _in_feats,
                       torch::Tensor _kernel, torch::Tensor _scaling_factors,
                       int64_t group_size, int64_t k_ld, int64_t q_ld,
                       bool gated_silu,
                       bool preserve_default_partition = false);

void sm70_dflash2_fp16_m8_out(torch::Tensor output, torch::Tensor input,
                              torch::Tensor packed, int64_t tile,
                              int64_t warps);
void sm70_dflash2_fp16_dispatch_out(torch::Tensor output, torch::Tensor input,
                                    torch::Tensor packed, torch::Tensor weight,
                                    int64_t tile, int64_t warps);
void sm70_fp16_candidate_scores_out(torch::Tensor scores, torch::Tensor input,
                                    torch::Tensor weight, torch::Tensor ids,
                                    bool tiled_multirow = false);
void sm70_fp16_masked_head_out(torch::Tensor scores, torch::Tensor input,
                               torch::Tensor weight, torch::Tensor certified,
                               bool tiled_multirow = false);

std::vector<torch::Tensor> fp8_qpn8_prepare_sm70(torch::Tensor qweight,
                                                 torch::Tensor scales);

void fp8_qpn8_dequantize_sm70_out(torch::Tensor out, torch::Tensor codes,
                                  torch::Tensor group_scales);

void fp8_qpn8_prefill_sm70_out(torch::Tensor out, int64_t dense_weight_ptr,
                               torch::Tensor input, torch::Tensor codes,
                               torch::Tensor group_scales, bool gated_silu);

void fp8_qpn8_dispatch_sm70_out(torch::Tensor out, int64_t dense_weight_ptr,
                                torch::Tensor input, torch::Tensor codes,
                                torch::Tensor group_scales, int64_t split_k,
                                int64_t accumulator_chains, bool prefetch_codes,
                                bool gated_silu);

void fp8_qpn8_gemm_sm70_out(torch::Tensor out, torch::Tensor input,
                            torch::Tensor codes, torch::Tensor group_scales,
                            int64_t split_k, int64_t accumulator_chains,
                            bool fast_decoder, bool prefetch_codes);

void fp8_qpn8_gemm_ba_split_sm70_out(torch::Tensor qkv_out, torch::Tensor z_out,
                                     torch::Tensor b_out, torch::Tensor a_out,
                                     torch::Tensor input, torch::Tensor codes,
                                     torch::Tensor group_scales,
                                     torch::Tensor ba_weight);

void fp8_qpn8_dispatch_ba_split_sm70_out(
    torch::Tensor qkv_out, torch::Tensor z_out, torch::Tensor b_out,
    torch::Tensor a_out, torch::Tensor qkvz_staging, torch::Tensor ba_staging,
    int64_t dense_weight_ptr, torch::Tensor input, torch::Tensor codes,
    torch::Tensor group_scales, torch::Tensor ba_weight);

void fp8_qpn8_dispatch_ba_masked_sm70_out(
    torch::Tensor qkv_out, torch::Tensor z_out, torch::Tensor b_out,
    torch::Tensor a_out, torch::Tensor qkvz_staging, torch::Tensor ba_staging,
    int64_t dense_weight_ptr, torch::Tensor input, torch::Tensor codes,
    torch::Tensor group_scales, torch::Tensor ba_weight);

void fp8_qpn8_gated_pair_sm70_out(torch::Tensor out, torch::Tensor input,
                                  torch::Tensor codes,
                                  torch::Tensor group_scales, int64_t split_k,
                                  int64_t accumulator_chains, bool fast_decoder,
                                  bool prefetch_codes);

void fp8_qpn8_block_native_sm70_out(torch::Tensor out, torch::Tensor input,
                                    torch::Tensor codes,
                                    torch::Tensor group_scales, int64_t split_k,
                                    int64_t k_unroll, bool packed_input,
                                    bool gated);

void fp8_qpn8_hc_dispatch_sm70_out(
    torch::Tensor block_out, torch::Tensor injection_out,
    torch::Tensor down_staging, torch::Tensor lora_staging,
    torch::Tensor gate_staging, torch::Tensor partials,
    int64_t dense_weight_ptr, torch::Tensor xn, torch::Tensor down_codes,
    torch::Tensor down_scales, torch::Tensor up_codes, torch::Tensor up_scales);

std::vector<torch::Tensor> int4_qpn4_prepare_sm70(torch::Tensor qweight,
                                                  torch::Tensor scales);

void int4_qpn4_gemm_sm70_out(torch::Tensor out, torch::Tensor input,
                             torch::Tensor codes, torch::Tensor group_scales,
                             int64_t split_k);

std::vector<torch::Tensor> nvfp4_qpn4_prepare_sm70(torch::Tensor qweight,
                                                   torch::Tensor scales);

std::vector<torch::Tensor> nvfp4_qpn4_prepare_scale_code_sm70(
    torch::Tensor qweight, torch::Tensor scale_codes);

void nvfp4_qpn4_dequantize_sm70_out(torch::Tensor out, torch::Tensor codes,
                                    torch::Tensor scales, double global_scale,
                                    bool use_scale_code);

void nvfp4_qpn4_prefill_sm70_out(torch::Tensor out, int64_t dense_weight_ptr,
                                 torch::Tensor input, torch::Tensor codes,
                                 torch::Tensor scales, double global_scale,
                                 bool use_scale_code, bool gated_silu);

void nvfp4_qpn4_dispatch_sm70_out(torch::Tensor out, int64_t dense_weight_ptr,
                                  torch::Tensor input, torch::Tensor codes,
                                  torch::Tensor scales, double global_scale,
                                  bool use_scale_code, bool gated_silu);

void fp8_gemm_sm70_prefill_prescaled_out(torch::Tensor out,
                                         torch::Tensor _in_feats,
                                         torch::Tensor _kernel,
                                         torch::Tensor _prescaled_factors,
                                         int64_t group_size, int64_t k_ld,
                                         int64_t q_ld);

void fp8_gemm_sm70_prescaled_m1_out(torch::Tensor out, torch::Tensor _in_feats,
                                    torch::Tensor _kernel,
                                    torch::Tensor _prescaled_factors,
                                    int64_t group_size, int64_t k_ld,
                                    int64_t q_ld);

int64_t nvfp4_qpn2_max_rows_sm70();
std::vector<torch::Tensor> nvfp4_qpn2_prepare_sm70(torch::Tensor weight_packed,
                                                   torch::Tensor weight_scale);

std::vector<torch::Tensor> nvfp4_qpn2_bundle_sm70(torch::Tensor codes,
                                                  torch::Tensor scales);

torch::Tensor nvfp4_qpn2_prepare_scales_sm70(torch::Tensor weight_scale);
void nvfp4_qpn2_restore_tm_scales_sm70_out(torch::Tensor out,
                                           torch::Tensor scales,
                                           double global_scale);
void nvfp4_qpn2_compact_tm_gemm_sm70_out(torch::Tensor out, torch::Tensor input,
                                         torch::Tensor weight,
                                         torch::Tensor scales,
                                         double global_scale, int64_t k_ld,
                                         int64_t q_ld, bool gated_silu);

void nvfp4_qpn2_tm_dispatch_sm70_out(
    torch::Tensor out, torch::Tensor input, torch::Tensor tm_weight,
    torch::Tensor scales, double global_scale, int64_t split_k,
    int64_t accumulator_chains, torch::Tensor tm_scales, int64_t tm_group_size,
    int64_t tm_k_ld, int64_t tm_q_ld, bool gated_silu, int64_t min_prefill_m,
    bool prescaled_scales = false);

void nvfp4_qpn2_gemm_sm70_out(torch::Tensor out, torch::Tensor input,
                              torch::Tensor codes, torch::Tensor scales,
                              double global_scale, int64_t split_k,
                              int64_t accumulator_chains);

torch::Tensor skinny_qpn_gemm_sm70(torch::Tensor x, torch::Tensor qcodes,
                                   torch::Tensor qscales, double gscale,
                                   int64_t n);

void skinny_moe_qpn_sm70(torch::Tensor x, torch::Tensor qcodes,
                         torch::Tensor qscales, torch::Tensor gscales,
                         torch::Tensor perm, torch::Tensor gids,
                         torch::Tensor goff, int64_t topk,
                         torch::Tensor y_slots, bool x_slot_major,
                         int64_t num_tokens, int64_t splitk, int64_t nacc,
                         int64_t scale_mode);

void skinny_moe_qpn_prefill_sm70(
    torch::Tensor output, torch::Tensor x, torch::Tensor topk_ids,
    torch::Tensor topk_weights, torch::Tensor w1_codes, torch::Tensor w1_scales,
    torch::Tensor g1, torch::Tensor w2_codes, torch::Tensor w2_scales,
    torch::Tensor g2, torch::Tensor ws_counts, torch::Tensor ws_offsets,
    torch::Tensor ws_cursors, torch::Tensor ws_sorted_tok,
    torch::Tensor ws_sorted_wt, torch::Tensor ws_tile_exp,
    torch::Tensor ws_tile_start, torch::Tensor ws_tile_count,
    torch::Tensor ws_num_tiles, torch::Tensor ws_act,
    torch::Tensor ws_accum_f32, int64_t scale_mode,
    std::optional<torch::Tensor> shared_out = std::nullopt,
    std::optional<torch::Tensor> shared_gate_logits = std::nullopt,
    bool scale_0125 = false, double swiglu_limit = 0.0);

void nvfp4_qpn2_gated_sm70_out(torch::Tensor out, torch::Tensor input,
                               torch::Tensor codes, torch::Tensor scales,
                               double global_scale, int64_t split_k,
                               int64_t accumulator_chains);

void nvfp4_qpn2_dispatch_sm70_out(torch::Tensor out, torch::Tensor input,
                                  torch::Tensor codes, torch::Tensor scales,
                                  double global_scale, int64_t split_k,
                                  int64_t accumulator_chains,
                                  torch::Tensor tm_weight,
                                  torch::Tensor tm_scales,
                                  int64_t tm_group_size, int64_t tm_k_ld,
                                  int64_t tm_q_ld, bool gated_silu);

void nvfp4_qpn2_prefill_dispatch_sm70_out(
    torch::Tensor out, torch::Tensor input, torch::Tensor codes,
    torch::Tensor scales, double global_scale, int64_t split_k,
    int64_t accumulator_chains, torch::Tensor tm_weight,
    torch::Tensor tm_scales, int64_t tm_group_size, int64_t tm_k_ld,
    int64_t tm_q_ld, bool gated_silu, int64_t min_prefill_m);

void fp8_gemm_sm70_prefill_dispatch_out(
    torch::Tensor out, int64_t dense_weight_ptr, torch::Tensor _in_feats,
    torch::Tensor _kernel, torch::Tensor _scaling_factors, int64_t group_size,
    int64_t k_ld, int64_t q_ld, bool gated_silu, int64_t min_prefill_m);

void mxfp4_gemm_sm70_out(torch::Tensor out, torch::Tensor _in_feats,
                         torch::Tensor _kernel, torch::Tensor _scaling_factors,
                         int64_t group_size, int64_t k_ld, int64_t q_ld,
                         bool gated_silu);

void nvfp4_gemm_sm70_out(torch::Tensor out, torch::Tensor _in_feats,
                         torch::Tensor _kernel, torch::Tensor _scaling_factors,
                         int64_t group_size, int64_t k_ld, int64_t q_ld,
                         bool gated_silu);

void nvfp4_gemm_sm70_prescaled_out(torch::Tensor out, torch::Tensor input,
                                   torch::Tensor weight, torch::Tensor scales,
                                   int64_t group_size, int64_t k_ld,
                                   int64_t q_ld, bool gated_silu);

void nvfp4_gemv_sm70_raw_out(torch::Tensor out, torch::Tensor _in_feats,
                             torch::Tensor _kernel,
                             torch::Tensor _scaling_factors,
                             torch::Tensor partials, int64_t group_size,
                             int64_t split_k);

void nvfp4_gemv_sm70_warp_out(torch::Tensor out, torch::Tensor _in_feats,
                              torch::Tensor _kernel,
                              torch::Tensor _scaling_factors,
                              int64_t group_size);

void nvfp4_gemv_sm70_h2_out(torch::Tensor out, torch::Tensor _in_feats,
                            torch::Tensor _kernel,
                            torch::Tensor _scaling_factors,
                            torch::Tensor partials, int64_t group_size,
                            int64_t split_k);

void fp8_gemm_sm70_out_auto(torch::Tensor out, torch::Tensor _in_feats,
                            torch::Tensor _kernel,
                            torch::Tensor _scaling_factors);

void fp8_gemm_sm70_out_meta(torch::Tensor out, torch::Tensor _in_feats,
                            torch::Tensor _kernel,
                            torch::Tensor _scaling_factors, torch::Tensor _meta,
                            bool gated_silu);

void sm70_f16_gemm_out(torch::Tensor out, torch::Tensor _in_feats,
                       torch::Tensor _kernel, int64_t k_ld, bool gated_silu);

void sm70_f16_indexed_rerank_out(torch::Tensor out, torch::Tensor _in_feats,
                                 torch::Tensor _kernel,
                                 torch::Tensor candidate_ids,
                                 torch::Tensor selected_raw,
                                 torch::Tensor selected_packed,
                                 torch::Tensor expanded, torch::Tensor partials,
                                 torch::Tensor barriers, int64_t cta_n,
                                 int64_t split_k);

void sm70_f16_indexed_rerank_packed_out(
    torch::Tensor out, torch::Tensor _in_feats, torch::Tensor _packed_kernel,
    torch::Tensor candidate_ids, torch::Tensor selected_packed,
    torch::Tensor expanded, torch::Tensor partials, torch::Tensor barriers,
    int64_t cta_n, int64_t split_k);

void sm70_f16_rerank_keys_out(torch::Tensor keys, torch::Tensor logits,
                              torch::Tensor candidate_ids);

void sm70_f16_rerank_topk_out(torch::Tensor values_out, torch::Tensor ids_out,
                              torch::Tensor logits, torch::Tensor candidate_ids,
                              int64_t vocab_start_index);

void sm70_glm_mhc_pre_norm_out(
    torch::Tensor gemm_mul, torch::Tensor gemm_sqrsum, torch::Tensor hc_scale,
    torch::Tensor hc_base, torch::Tensor residual, torch::Tensor post_mix,
    torch::Tensor comb_mix, torch::Tensor layer_input,
    torch::Tensor norm_weight, double rms_eps, double hc_pre_eps,
    double hc_sinkhorn_eps, double hc_post_mult, int64_t sinkhorn_repeat,
    double norm_eps);

void sm70_glm_mhc_pre_norm_configured_out(
    torch::Tensor gemm_mul, torch::Tensor gemm_sqrsum, torch::Tensor hc_scale,
    torch::Tensor hc_base, torch::Tensor residual, torch::Tensor post_mix,
    torch::Tensor comb_mix, torch::Tensor layer_input,
    torch::Tensor norm_weight, double rms_eps, double hc_pre_eps,
    double hc_sinkhorn_eps, double hc_post_mult, int64_t sinkhorn_repeat,
    double norm_eps, int64_t configured_threads);

void sm70_glm_mhc_post_dot_q8_out(torch::Tensor residual_out,
                                  torch::Tensor gemm_mul,
                                  torch::Tensor gemm_sqrsum,
                                  torch::Tensor comb_mix,
                                  torch::Tensor residual,
                                  torch::Tensor post_mix, torch::Tensor x,
                                  torch::Tensor weight, int64_t tile_n);

void sm70_glm_kda_fg_b_out(torch::Tensor f_out, torch::Tensor g_out,
                           torch::Tensor f_input, torch::Tensor g_input,
                           torch::Tensor f_weight, torch::Tensor g_weight);

void sm70_glm53_fp16_gemv_out(torch::Tensor output, torch::Tensor input,
                              torch::Tensor weight);

void exl3_moe_pre_out(torch::Tensor out, std::optional<torch::Tensor> out2,
                      torch::Tensor x, torch::Tensor topk_ids,
                      torch::Tensor suh, std::optional<torch::Tensor> suh2);

void exl3_moe_gemv_out(torch::Tensor y, std::optional<torch::Tensor> y2,
                       torch::Tensor x, std::optional<torch::Tensor> x2,
                       torch::Tensor trellis,
                       std::optional<torch::Tensor> trellis2,
                       torch::Tensor expert_ids,
                       std::optional<torch::Tensor> group_rows, bool colmajor,
                       int64_t codebook);

void exl3_moe_gemv_mixed_out(torch::Tensor y, std::optional<torch::Tensor> y2,
                             torch::Tensor x, std::optional<torch::Tensor> x2,
                             torch::Tensor trellis,
                             std::optional<torch::Tensor> trellis2,
                             torch::Tensor offsets, torch::Tensor kbits,
                             torch::Tensor expert_ids,
                             std::optional<torch::Tensor> group_rows,
                             bool colmajor, int64_t codebook, int64_t n,
                             int64_t ksplit);

void exl3_moe_mid_out(torch::Tensor out, torch::Tensor yg, torch::Tensor yu,
                      torch::Tensor topk_ids, torch::Tensor g_svh,
                      torch::Tensor u_svh, torch::Tensor d_suh,
                      double limit, int64_t ksplit);

void exl3_moe_post_out(torch::Tensor out, torch::Tensor yd,
                       torch::Tensor topk_ids, torch::Tensor topk_weights,
                       torch::Tensor d_svh, int64_t ksplit);
void exl3_moe_group_out(torch::Tensor gexp, torch::Tensor rows,
                        torch::Tensor topk_ids, int64_t num_experts);

void sm70_glm53_moe_permute_q8_out(torch::Tensor input, torch::Tensor topk_ids,
                                   torch::Tensor permuted_input,
                                   torch::Tensor sorted_row_idx,
                                   torch::Tensor inv_permuted_idx,
                                   torch::Tensor compact_offsets,
                                   torch::Tensor active_expert_ids);

void sm70_f16_lm_head_top1_out(torch::Tensor values_out,
                               torch::Tensor indices_out,
                               torch::Tensor _in_feats, torch::Tensor _kernel,
                               int64_t k_ld, int64_t vocab_start_index,
                               int64_t num_vocab_padding);

void sm70_f16_lm_head_top1_tc_out(torch::Tensor values_out,
                                  torch::Tensor indices_out,
                                  torch::Tensor _in_feats,
                                  torch::Tensor _kernel, int64_t k_ld,
                                  int64_t vocab_start_index,
                                  int64_t num_vocab_padding);

void sm70_f16_lm_head_top20_tc_out(torch::Tensor values_out,
                                   torch::Tensor indices_out,
                                   torch::Tensor _in_feats,
                                   torch::Tensor _kernel, int64_t k_ld,
                                   int64_t vocab_start_index,
                                   int64_t num_vocab_padding);

void sm70_merge_tail_top20_pack_out(torch::Tensor pairs_out,
                                    torch::Tensor base_values,
                                    torch::Tensor base_indices,
                                    torch::Tensor base_token_id_map,
                                    torch::Tensor tail_logits,
                                    torch::Tensor tail_token_ids,
                                    int64_t tail_row_start);

void sm70_sample_packed_top20_out(torch::Tensor sampled_token_out,
                                  torch::Tensor sparse_ids_out,
                                  torch::Tensor sparse_probs_out,
                                  torch::Tensor gathered_pairs,
                                  torch::Tensor exponential, double top_p);

void sm70_dynamic_draft_vocab_update_tail_out(
    torch::Tensor lru_token_ids, torch::Tensor local_tail_token_ids,
    torch::Tensor source_row_indices, torch::Tensor observed_output_ids,
    torch::Tensor target_candidate_ids, torch::Tensor base_token_mask,
    int64_t full_vocab_size, int64_t local_shard_start,
    int64_t local_shard_end);

void sm70_dynamic_draft_vocab_refresh_tail_weight_out(
    torch::Tensor local_tail_weight, torch::Tensor source_weight,
    torch::Tensor source_row_indices);

void sm70_f16_gate_mul_out(torch::Tensor out, torch::Tensor _in_feats,
                           torch::Tensor _gate_weight);

void qwen38_shared_gate_exact_out(torch::Tensor out, torch::Tensor input,
                                  torch::Tensor weight);

void qwen38_shared_gate_sigmoid_mul_out(torch::Tensor out,
                                        torch::Tensor logits);

int64_t sm70_gemm_import_cache(torch::Tensor device_hint,
                               const std::string& path);

int64_t sm70_gemm_export_cache(torch::Tensor device_hint,
                               const std::string& path);

int64_t sm70_gemm_freeze_tuning(torch::Tensor device_hint);

std::vector<torch::Tensor> awq_moe_build_strided_ptrs(torch::Tensor tm_weights,
                                                      torch::Tensor tm_scales,
                                                      int64_t k_ld,
                                                      int64_t q_ld,
                                                      int64_t num_experts);

void awq_moe_gemm_sm70_out(torch::Tensor out, torch::Tensor sorted_input,
                           torch::Tensor expert_offsets,
                           torch::Tensor strided_ptrs_w,
                           torch::Tensor strided_ptrs_s, int64_t num_experts,
                           int64_t k, int64_t n, int64_t group_size,
                           bool gated_silu);

void awq_moe_gemm_sm70_per_expert_dispatch_out(
    torch::Tensor out, torch::Tensor sorted_input, torch::Tensor expert_offsets,
    torch::Tensor strided_ptrs_w, torch::Tensor strided_ptrs_s,
    int64_t num_experts, int64_t k, int64_t n, int64_t group_size,
    bool gated_silu);

void awq_moe_dense_stage_sm70_out(torch::Tensor out, torch::Tensor input,
                                  torch::Tensor expert_offsets,
                                  torch::Tensor dense_expert_ids,
                                  torch::Tensor ptrs_w, torch::Tensor ptrs_s,
                                  int64_t num_experts, int64_t k, int64_t n,
                                  int64_t group_size);

void awq_moe_indexed_dense_w13_sm70_out(
    torch::Tensor out, torch::Tensor input, torch::Tensor input_row_indices,
    torch::Tensor expert_offsets, torch::Tensor dense_expert_ids,
    torch::Tensor ptrs_w, torch::Tensor ptrs_s, int64_t num_experts, int64_t k,
    int64_t n, int64_t group_size);

void awq_moe_active_dense_stage_sm70_out(
    torch::Tensor out, torch::Tensor input, torch::Tensor permuted_experts_id,
    torch::Tensor active_expert_offsets, torch::Tensor active_expert_ids,
    torch::Tensor ptrs_w, torch::Tensor ptrs_s, int64_t total_slots, int64_t k,
    int64_t n, int64_t group_size);

void awq_moe_chunked_w2_sm70_out(
    torch::Tensor out, torch::Tensor chunk_output, torch::Tensor input,
    torch::Tensor expert_offsets, torch::Tensor permuted_idx,
    torch::Tensor topk_weights, torch::Tensor chunk_expert_offsets,
    torch::Tensor chunk_range_begin, torch::Tensor chunk_range_end,
    torch::Tensor chunk_a_indices, torch::Tensor chunk_inv_permuted_idx,
    torch::Tensor ptrs_w, torch::Tensor ptrs_s, int64_t num_tokens,
    int64_t top_k, int64_t num_experts, int64_t k, int64_t n,
    int64_t hidden_logical_size, int64_t group_size, int64_t chunk_tokens);

void awq_moe_single_token_dense_stage_sm70_out(
    torch::Tensor out, torch::Tensor input, torch::Tensor expert_offsets,
    torch::Tensor sorted_expert_ids, torch::Tensor ptrs_w, torch::Tensor ptrs_s,
    int64_t top_k, int64_t k, int64_t n, int64_t group_size);

void awq_moe_single_token_indexed_dense_stage_sm70_out(
    torch::Tensor out, torch::Tensor input, torch::Tensor expert_offsets,
    torch::Tensor sorted_expert_ids, torch::Tensor ptrs_w, torch::Tensor ptrs_s,
    int64_t top_k, int64_t k, int64_t n, int64_t group_size);

void awq_moe_single_token_dense_w13_sm70_out(
    torch::Tensor gate_up, torch::Tensor compact_input, torch::Tensor x,
    torch::Tensor topk_ids, torch::Tensor w13_ptrs_w, torch::Tensor w13_ptrs_s,
    torch::Tensor expert_offsets, torch::Tensor expert_offsets64,
    torch::Tensor inv_permuted_idx, torch::Tensor sorted_expert_ids,
    int64_t w13_k, int64_t w13_n, int64_t group_size,
    int64_t hidden_logical_size);

void awq_moe_single_token_indexed_dense_w13_sm70_out(
    torch::Tensor gate_up, torch::Tensor compact_input, torch::Tensor x,
    torch::Tensor topk_ids, torch::Tensor w13_ptrs_w, torch::Tensor w13_ptrs_s,
    torch::Tensor expert_offsets, torch::Tensor expert_offsets64,
    torch::Tensor inv_permuted_idx, torch::Tensor sorted_expert_ids,
    int64_t w13_k, int64_t w13_n, int64_t group_size,
    int64_t hidden_logical_size);

void awq_moe_single_token_compact_dense_w13_sm70_out(
    torch::Tensor gate_up, torch::Tensor compact_input, torch::Tensor x,
    torch::Tensor topk_ids, torch::Tensor w13_ptrs_w, torch::Tensor w13_ptrs_s,
    torch::Tensor compact_w13_ptrs_w, torch::Tensor compact_w13_ptrs_s,
    torch::Tensor expert_offsets, torch::Tensor expert_offsets64,
    torch::Tensor inv_permuted_idx, torch::Tensor sorted_expert_ids,
    int64_t w13_k, int64_t w13_n, int64_t group_size,
    int64_t hidden_logical_size);

void awq_moe_single_token_exact_layout_prepare(
    torch::Tensor topk_ids, torch::Tensor x, torch::Tensor compact_input,
    torch::Tensor expert_offsets, torch::Tensor expert_offsets64,
    torch::Tensor inv_permuted_idx, int64_t num_experts);

void awq_moe_single_token_weighted_reduce_out(torch::Tensor sorted_output,
                                              torch::Tensor topk_weights,
                                              torch::Tensor inv_permuted_idx,
                                              torch::Tensor out, int64_t top_k,
                                              int64_t hidden_logical_size);

void awq_moe_single_token_sm70_out(
    torch::Tensor out, torch::Tensor x, torch::Tensor topk_weights,
    torch::Tensor topk_ids, torch::Tensor src_w13_ptrs_w_rows,
    torch::Tensor src_w13_ptrs_s_rows, torch::Tensor src_w2_ptrs_w_rows,
    torch::Tensor src_w2_ptrs_s_rows, torch::Tensor compact_input,
    torch::Tensor intermediate, torch::Tensor sorted_output,
    torch::Tensor sorted_weights, torch::Tensor dst_w13_ptrs_w_rows,
    torch::Tensor dst_w13_ptrs_s_rows, torch::Tensor dst_w2_ptrs_w_rows,
    torch::Tensor dst_w2_ptrs_s_rows, torch::Tensor expert_offsets,
    torch::Tensor inv_permuted_idx, int64_t w13_k, int64_t w13_n, int64_t w2_k,
    int64_t w2_n, int64_t group_size, int64_t hidden_logical_size);

void awq_moe_qpn_m1_sm70_out(torch::Tensor out, torch::Tensor intermediate,
                             const torch::Tensor& input,
                             const torch::Tensor& w13, const torch::Tensor& s13,
                             const torch::Tensor& w2, const torch::Tensor& s2,
                             const torch::Tensor& ids,
                             const torch::Tensor& topk);

void fp8_moe_gemm_sm70_out(torch::Tensor out, torch::Tensor sorted_input,
                           torch::Tensor expert_offsets,
                           torch::Tensor strided_ptrs_w,
                           torch::Tensor strided_ptrs_s, int64_t num_experts,
                           int64_t k, int64_t n, int64_t group_size,
                           bool gated_silu);

void fp8_moe_gemm_sm70_per_expert_dispatch_out(
    torch::Tensor out, torch::Tensor sorted_input, torch::Tensor expert_offsets,
    torch::Tensor strided_ptrs_w, torch::Tensor strided_ptrs_s,
    int64_t num_experts, int64_t k, int64_t n, int64_t group_size,
    bool gated_silu);

void fp8_moe_dense_stage_sm70_out(torch::Tensor out, torch::Tensor input,
                                  torch::Tensor expert_offsets,
                                  torch::Tensor dense_expert_ids,
                                  torch::Tensor ptrs_w, torch::Tensor ptrs_s,
                                  int64_t num_experts, int64_t k, int64_t n,
                                  int64_t group_size);

void mxfp4_moe_dense_stage_sm70_out(torch::Tensor out, torch::Tensor input,
                                    torch::Tensor expert_offsets,
                                    torch::Tensor dense_expert_ids,
                                    torch::Tensor ptrs_w, torch::Tensor ptrs_s,
                                    int64_t num_experts, int64_t k, int64_t n,
                                    int64_t group_size);

void mxfp4_moe_qpn_m1_sm70_out(torch::Tensor out, torch::Tensor input,
                               torch::Tensor weights, torch::Tensor scales,
                               torch::Tensor expert_ids, bool broadcast_input);

void nvfp4_moe_qpn_m1_sm70_out(torch::Tensor out, torch::Tensor input,
                               torch::Tensor weights, torch::Tensor scales,
                               torch::Tensor expert_ids, bool broadcast_input,
                               int64_t split_k);

void nvfp4_expand_raw_scales_sm70_out(torch::Tensor out,
                                      torch::Tensor scale_codes,
                                      torch::Tensor global_scales,
                                      bool interleaved_w13,
                                      bool fast_decode_rounding);

void nvfp4_moe_qpn_raw_scale_sm70_out(torch::Tensor out, torch::Tensor input,
                                      torch::Tensor weights,
                                      torch::Tensor scale_codes,
                                      torch::Tensor global_scales,
                                      torch::Tensor expert_ids,
                                      bool broadcast_input,
                                      bool interleaved_w13, int64_t split_k);

void nvfp4_moe_qpn_w13_swiglu_batch_sm70_out(
    torch::Tensor out, torch::Tensor input, torch::Tensor weights,
    torch::Tensor scales, torch::Tensor expert_ids, bool interleaved);

void nvfp4_moe_qpn_raw_w13_swiglu_batch_sm70_out(
    torch::Tensor out, torch::Tensor input, torch::Tensor weights,
    torch::Tensor scale_codes, torch::Tensor global_scales,
    torch::Tensor expert_ids, bool interleaved);

void nvfp4_moe_qpn_w2_reduce_sm70_out(torch::Tensor out, torch::Tensor input,
                                      torch::Tensor weights,
                                      torch::Tensor scales,
                                      torch::Tensor expert_ids,
                                      torch::Tensor topk_weights);

void nvfp4_moe_qpn_raw_w2_reduce_sm70_out(
    torch::Tensor out, torch::Tensor input, torch::Tensor weights,
    torch::Tensor scale_codes, torch::Tensor global_scales,
    torch::Tensor expert_ids, torch::Tensor topk_weights);

void nvfp4_qwen38_w2_direct_reduce_out(torch::Tensor out, torch::Tensor input,
                                       torch::Tensor weights,
                                       torch::Tensor scales,
                                       torch::Tensor expert_ids,
                                       torch::Tensor topk_weights);

void nvfp4_qwen38_w13_fused_swiglu_out(torch::Tensor out, torch::Tensor input,
                                       torch::Tensor weights,
                                       torch::Tensor scales,
                                       torch::Tensor expert_ids);

void nvfp4_glm53_moe_q8_qpn_sm70_out(torch::Tensor out, torch::Tensor input,
                                     torch::Tensor weights,
                                     torch::Tensor scales,
                                     torch::Tensor expert_ids,
                                     torch::Tensor sorted_row_idx, bool w13);

void nvfp4_moe_qpn_mtp5_sm70_out(torch::Tensor out, torch::Tensor input,
                                 torch::Tensor weights, torch::Tensor scales,
                                 torch::Tensor expert_ids, bool broadcast_input,
                                 int64_t split_k);

void nvfp4_moe_dense_stage_sm70_out(torch::Tensor out, torch::Tensor input,
                                    torch::Tensor expert_offsets,
                                    torch::Tensor dense_expert_ids,
                                    torch::Tensor ptrs_w, torch::Tensor ptrs_s,
                                    int64_t num_experts, int64_t k, int64_t n,
                                    int64_t group_size);

void nvfp4_moe_indexed_dense_stage_sm70_out(
    torch::Tensor out, torch::Tensor input, torch::Tensor input_row_indices,
    torch::Tensor expert_offsets, torch::Tensor dense_expert_ids,
    torch::Tensor ptrs_w, torch::Tensor ptrs_s, int64_t num_experts, int64_t k,
    int64_t n, int64_t group_size);

void nvfp4_moe_indexed_fused_swiglu_sm70_out(
    torch::Tensor out, torch::Tensor input, torch::Tensor input_row_indices,
    torch::Tensor expert_offsets, torch::Tensor dense_expert_ids,
    torch::Tensor ptrs_w, torch::Tensor ptrs_s, int64_t num_experts, int64_t k,
    int64_t n, int64_t group_size);

void mxfp4_moe_single_token_prepare_w13_sm70_out(
    torch::Tensor gate_up, torch::Tensor compact_input, torch::Tensor x,
    torch::Tensor topk_ids, torch::Tensor w13_ptrs_w, torch::Tensor w13_ptrs_s,
    torch::Tensor expert_offsets, torch::Tensor inv_permuted_idx,
    torch::Tensor sorted_expert_ids, int64_t w13_k, int64_t w13_n,
    int64_t group_size, int64_t hidden_logical_size);

void fp8_moe_single_token_dense_stage_sm70_out(
    torch::Tensor out, torch::Tensor input, torch::Tensor expert_offsets,
    torch::Tensor sorted_expert_ids, torch::Tensor ptrs_w, torch::Tensor ptrs_s,
    int64_t top_k, int64_t k, int64_t n, int64_t group_size);

void fp8_moe_single_token_indexed_dense_stage_sm70_out(
    torch::Tensor out, torch::Tensor input, torch::Tensor expert_offsets,
    torch::Tensor sorted_expert_ids, torch::Tensor ptrs_w, torch::Tensor ptrs_s,
    int64_t top_k, int64_t k, int64_t n, int64_t group_size);

void fp8_moe_single_token_dense_w13_sm70_out(
    torch::Tensor gate_up, torch::Tensor compact_input, torch::Tensor x,
    torch::Tensor topk_ids, torch::Tensor w13_ptrs_w, torch::Tensor w13_ptrs_s,
    torch::Tensor expert_offsets, torch::Tensor expert_offsets64,
    torch::Tensor inv_permuted_idx, torch::Tensor sorted_expert_ids,
    int64_t w13_k, int64_t w13_n, int64_t group_size,
    int64_t hidden_logical_size);

void fp8_moe_single_token_indexed_dense_w13_sm70_out(
    torch::Tensor gate_up, torch::Tensor compact_input, torch::Tensor x,
    torch::Tensor topk_ids, torch::Tensor w13_ptrs_w, torch::Tensor w13_ptrs_s,
    torch::Tensor expert_offsets, torch::Tensor expert_offsets64,
    torch::Tensor inv_permuted_idx, torch::Tensor sorted_expert_ids,
    int64_t w13_k, int64_t w13_n, int64_t group_size,
    int64_t hidden_logical_size);

void fp8_moe_single_token_compact_dense_w13_sm70_out(
    torch::Tensor gate_up, torch::Tensor compact_input, torch::Tensor x,
    torch::Tensor topk_ids, torch::Tensor w13_ptrs_w, torch::Tensor w13_ptrs_s,
    torch::Tensor compact_w13_ptrs_w, torch::Tensor compact_w13_ptrs_s,
    torch::Tensor expert_offsets, torch::Tensor expert_offsets64,
    torch::Tensor inv_permuted_idx, torch::Tensor sorted_expert_ids,
    int64_t w13_k, int64_t w13_n, int64_t group_size,
    int64_t hidden_logical_size);

void fp8_moe_single_token_sm70_out(
    torch::Tensor out, torch::Tensor x, torch::Tensor topk_weights,
    torch::Tensor topk_ids, torch::Tensor src_w13_ptrs_w_rows,
    torch::Tensor src_w13_ptrs_s_rows, torch::Tensor src_w2_ptrs_w_rows,
    torch::Tensor src_w2_ptrs_s_rows, torch::Tensor compact_input,
    torch::Tensor gate_up, torch::Tensor intermediate,
    torch::Tensor sorted_output, torch::Tensor sorted_weights,
    torch::Tensor dst_w13_ptrs_w_rows, torch::Tensor dst_w13_ptrs_s_rows,
    torch::Tensor dst_w2_ptrs_w_rows, torch::Tensor dst_w2_ptrs_s_rows,
    torch::Tensor expert_offsets, torch::Tensor inv_permuted_idx,
    torch::Tensor sorted_expert_ids, torch::Tensor broadcast_input_indices,
    torch::Tensor w2_raw_weight, torch::Tensor w2_raw_scale_inv, int64_t w13_k,
    int64_t w13_n, int64_t w2_k, int64_t w2_n, int64_t group_size,
    int64_t hidden_logical_size, bool fused_gated_silu,
    bool fused_weighted_reduce, bool broadcast_input, bool w2_direct_reduce,
    bool indexed_expert_ptrs, bool exact_per_route);
#endif

void static_scaled_int8_quant(torch::Tensor& out, torch::Tensor const& input,
                              torch::Tensor const& scale,
                              std::optional<torch::Tensor> const& azp);

void dynamic_scaled_int8_quant(torch::Tensor& out, torch::Tensor const& input,
                               torch::Tensor& scales,
                               std::optional<torch::Tensor> const& azp);

torch::Tensor dynamic_4bit_int_moe_cpu(
    torch::Tensor x, torch::Tensor topk_ids, torch::Tensor topk_weights,
    torch::Tensor w13_packed, torch::Tensor w2_packed, int64_t H, int64_t I,
    int64_t I2, int64_t group_size, bool apply_router_weight_on_input,
    int64_t activation_kind);

using fptr_t = int64_t;
fptr_t init_custom_ar(const std::vector<int64_t>& fake_ipc_ptrs,
                      torch::Tensor& rank_data, int64_t rank,
                      bool fully_connected);
fptr_t init_custom_ar_configured(const std::vector<int64_t>& fake_ipc_ptrs,
                                 torch::Tensor& rank_data, int64_t rank,
                                 bool fully_connected,
                                 const std::vector<std::string>& policy);
void all_reduce(fptr_t _fa, torch::Tensor& inp, torch::Tensor& out,
                fptr_t reg_buffer, int64_t reg_buffer_sz_bytes);
void sm70_all_reduce_gemma_rms_norm(
    fptr_t fa, torch::Tensor& inp, torch::Tensor& residual,
    torch::Tensor& weight, torch::Tensor& normalized_out,
    torch::Tensor& residual_out, fptr_t reg_buffer, int64_t reg_buffer_sz_bytes,
    double epsilon);

void sm70_tp2_all_reduce_gemma_rms_norm(
    fptr_t _fa, torch::Tensor& inp, torch::Tensor& residual,
    torch::Tensor& weight, torch::Tensor& normalized_out,
    torch::Tensor& residual_out, fptr_t reg_buffer, int64_t reg_buffer_sz_bytes,
    double epsilon);
void sm70_tp4_all_reduce_gemma_rms_norm(
    fptr_t _fa, torch::Tensor& inp, torch::Tensor& residual,
    torch::Tensor& weight, torch::Tensor& normalized_out,
    torch::Tensor& residual_out, fptr_t reg_buffer, int64_t reg_buffer_sz_bytes,
    double epsilon);

void sm70_tp4_all_reduce_gemma_rms_norm_reference(
    fptr_t _fa, torch::Tensor& inp, torch::Tensor& residual,
    torch::Tensor& weight, torch::Tensor& normalized_out,
    torch::Tensor& residual_out, fptr_t reg_buffer, int64_t reg_buffer_sz_bytes,
    double epsilon);
void sm70_tp4_reduce_scatter_gemma_rms_norm_all_gather(
    fptr_t _fa, torch::Tensor& inp, torch::Tensor& residual,
    torch::Tensor& weight, torch::Tensor& normalized_out,
    torch::Tensor& residual_out, fptr_t reg_input_buffer,
    fptr_t reg_output_buffer, int64_t reg_buffer_sz_bytes, double epsilon);
void all_reduce_sum2(fptr_t _fa, torch::Tensor& inp_a, torch::Tensor& inp_b,
                     torch::Tensor& out);
void sm70_qwen38_hc_down_allgather(fptr_t _fa, torch::Tensor& input,
                                   torch::Tensor& output);
void sm70_qwen38_hc_batch(fptr_t _fa, torch::Tensor input,
                          torch::Tensor packed_down, torch::Tensor packed_up,
                          torch::Tensor partials, torch::Tensor lora,
                          torch::Tensor local_output, torch::Tensor output,
                          torch::Tensor injection, bool round_down_partials,
                          bool cooperative, bool full_unroll, bool fused_chain,
                          int64_t cta_split_warps);
void sm70_qwen38_hc_gate_mix(fptr_t _fa, torch::Tensor& local_gate,
                             torch::Tensor& branches, torch::Tensor& output);
void sm70_qwen38_hc_down_local(torch::Tensor input, torch::Tensor packed,
                               torch::Tensor partials, torch::Tensor output,
                               int64_t rank);
void sm70_qwen38_hc_up_local(torch::Tensor lora, torch::Tensor packed,
                             torch::Tensor branches, torch::Tensor output,
                             int64_t rank);
void sm70_qwen38_hc_replicated(torch::Tensor input, torch::Tensor packed_down,
                               torch::Tensor packed_up, torch::Tensor partials,
                               torch::Tensor lora, torch::Tensor output,
                               torch::Tensor injection);
void sm70_qwen38_hc_output_allgather(fptr_t _fa, torch::Tensor& local_block,
                                     torch::Tensor& output);

void sm70_qwen38_hc_up_mix_allgather(fptr_t _fa, torch::Tensor& lora,
                                     torch::Tensor& weight,
                                     torch::Tensor& branches,
                                     torch::Tensor& output);
void top1_argmax(fptr_t _fa, torch::Tensor& input_pair, torch::Tensor& output,
                 fptr_t reg_buffer, int64_t reg_buffer_sz_bytes);
void tile_runtime_all_reduce(fptr_t _fa, torch::Tensor& inp, torch::Tensor& out,
                             fptr_t reg_buffer, int64_t reg_buffer_sz_bytes,
                             int64_t tile_numel, int64_t engine_blocks,
                             int64_t compute_iters);
void tile_runtime_all_reduce_engine(fptr_t _fa, torch::Tensor& inp,
                                    torch::Tensor& out, fptr_t reg_buffer,
                                    int64_t reg_buffer_sz_bytes,
                                    int64_t tile_numel, int64_t producer_blocks,
                                    int64_t reducer_blocks,
                                    int64_t compute_iters);
void tile_runtime_wait_reduce(fptr_t _fa, torch::Tensor& staging,
                              torch::Tensor& out, int64_t tile_numel,
                              int64_t reducer_blocks);
void dispose(fptr_t _fa);
int64_t meta_size();
int64_t sm70_tp2_push_allreduce_buffer_size();
int64_t sm70_tp4_push_allreduce_buffer_size();
int64_t sm70_tp8_hierarchical_push_allreduce_buffer_size();
void register_buffer(fptr_t _fa, const std::vector<int64_t>& fake_ipc_ptrs);
void register_sm70_tp2_push_allreduce_buffer(
    fptr_t _fa, const std::vector<int64_t>& fake_ipc_ptrs);
void register_sm70_tp4_push_allreduce_buffer(
    fptr_t _fa, const std::vector<int64_t>& fake_ipc_ptrs);
void register_sm70_tp8_hierarchical_push_allreduce_buffer(
    fptr_t _fa, const std::vector<int64_t>& fake_ipc_ptrs);
std::tuple<std::vector<int64_t>, std::vector<int64_t>>
get_graph_buffer_ipc_meta(fptr_t _fa);
void register_graph_buffers(fptr_t _fa,
                            const std::vector<std::vector<int64_t>>& handles,
                            const std::vector<std::vector<int64_t>>& offsets);
std::tuple<int64_t, torch::Tensor> allocate_shared_buffer_and_handle(
    int64_t size);
int64_t open_mem_handle(torch::Tensor& mem_handle);
void free_shared_buffer(int64_t buffer);

#ifdef USE_ROCM
fptr_t init_custom_qr(int64_t rank, int64_t world_size,
                      std::optional<int64_t> qr_max_size = std::nullopt);
void qr_destroy(fptr_t _fa);
torch::Tensor qr_get_handle(fptr_t _fa);
void qr_open_handles(fptr_t _fa, const std::vector<torch::Tensor>& handles);
void qr_all_reduce(fptr_t _fa, torch::Tensor& inp, torch::Tensor& out,
                   int64_t quant_level, bool cast_bf2half = false);
int64_t qr_max_size();
#endif

#ifndef USE_ROCM
torch::Tensor minimax_allreduce_rms(torch::Tensor const& input,
                                    torch::Tensor const& norm_weight,
                                    torch::Tensor workspace, int64_t const rank,
                                    int64_t const nranks, double const eps);
std::tuple<torch::Tensor, torch::Tensor> minimax_allreduce_rms_qk(
    torch::Tensor qkv, torch::Tensor const& norm_weight_q,
    torch::Tensor const& norm_weight_k, torch::Tensor workspace,
    int64_t const q_size, int64_t const kv_size, int64_t const rank,
    int64_t const nranks, double const eps);
#endif

std::vector<torch::Tensor> gguf_lattice_sm70_prepare(torch::Tensor codes,
                                                     torch::Tensor scales,
                                                     int64_t source_type,
                                                     int64_t group_size);
void gguf_lattice_gemm_sm70_out(torch::Tensor out, torch::Tensor input,
                                torch::Tensor weight, torch::Tensor stats,
                                int64_t source_type, int64_t k_ld, int64_t q_ld,
                                int64_t group_size);
void gguf_lattice_grouped_gemm_sm70_out(
    torch::Tensor out, torch::Tensor input, torch::Tensor offsets,
    torch::Tensor weight_ptrs, torch::Tensor stats_ptrs, int64_t source_type,
    int64_t num_experts, int64_t group_size);
void gguf_grouped_prefill_gemm_sm70_out(
    torch::Tensor out, torch::Tensor input, torch::Tensor offsets,
    torch::Tensor weight_ptrs, torch::Tensor stats_ptrs, int64_t family,
    int64_t decoder, int64_t n, int64_t num_experts, int64_t group_size,
    bool gated, bool tune, std::optional<torch::Tensor> a_indices);
void gguf_prefill_transcode_sm70(torch::Tensor dst_w, torch::Tensor dst_s,
                                 int64_t w_stride, int64_t s_stride,
                                 torch::Tensor src0,
                                 std::optional<torch::Tensor> src1,
                                 torch::Tensor experts, torch::Tensor count,
                                 int64_t ctas, int64_t source_type,
                                 int64_t n_out, int64_t k, int64_t k_offset,
                                 int64_t src_stride, torch::Tensor error);

void gguf_lattice_grouped_vec_sm70_out(torch::Tensor out, torch::Tensor input,
                                       torch::Tensor offsets,
                                       torch::Tensor weight_ptrs,
                                       torch::Tensor stats_ptrs,
                                       int64_t source_type, int64_t num_experts,
                                       int64_t group_size);

void ple_disk_gather_u8(torch::Tensor ids, torch::Tensor pointers,
                        int64_t shard_size, int64_t num_rows, int64_t row_bytes,
                        torch::Tensor out, int64_t prefetch_window_bytes);
void ple_disk_cached_gather_u8(torch::Tensor ids, torch::Tensor pointers,
                               int64_t shard_size, int64_t num_rows,
                               int64_t row_bytes, torch::Tensor out,
                               torch::Tensor cache_ids,
                               torch::Tensor cache_rows,
                               int64_t prefetch_window_bytes);

int64_t ple_fast_lane_start(
    torch::Tensor request, int64_t max_reqs, int64_t max_tokens,
    int64_t table_ptr, int64_t row_bytes, int64_t num_rows,
    std::vector<int64_t> multipliers, std::vector<int64_t> sizes,
    std::vector<int64_t> offsets, int64_t eos, std::vector<int64_t> result_ptrs,
    std::vector<int64_t> flag_ptrs, int64_t cache_bytes, int64_t idle_spin_us,
    bool clamp_tokens, std::optional<torch::Tensor> draft_ring,
    int64_t ring_reqs, int64_t ring_spec, std::vector<int64_t> shard_ptrs,
    int64_t shard_rows, bool iq4_rows);
torch::Tensor ple_fast_lane_stats(int64_t handle);

std::vector<torch::Tensor> gguf_dmv13_decode_pack(torch::Tensor raw,
                                                  int64_t gtype,
                                                  int64_t num_threads);
void ple_fast_lane_stop(int64_t handle);
void ple_fast_lane_publish_seq(torch::Tensor request, int64_t seq);

int64_t ple_fast_lane_trellis_start(
    torch::Tensor request, int64_t max_reqs, int64_t max_tokens,
    std::vector<int64_t> shard_ptrs, int64_t shard_rows, int64_t src_row_bytes,
    int64_t num_rows, int64_t K, torch::Tensor head_bias,
    std::vector<int64_t> multipliers, std::vector<int64_t> sizes,
    std::vector<int64_t> offsets, int64_t eos, std::vector<int64_t> result_ptrs,
    std::vector<int64_t> flag_ptrs, int64_t cache_bytes, int64_t idle_spin_us,
    bool clamp_tokens, std::optional<torch::Tensor> draft_ring,
    int64_t ring_reqs, int64_t ring_spec, int64_t num_threads);
torch::Tensor ple_fast_lane_trellis_stats(int64_t handle);
void ple_fast_lane_trellis_stop(int64_t handle);
torch::Tensor exl3_ngram_trellis_decode_rows_cpu(
    std::vector<int64_t> shard_ptrs, int64_t shard_rows, int64_t src_row_bytes,
    int64_t num_rows, int64_t K, torch::Tensor head_bias,
    torch::Tensor head_offsets, torch::Tensor row_ids, int64_t num_threads);

void gguf_lattice_dequantize_sm70_out(torch::Tensor out, torch::Tensor weight,
                                      torch::Tensor stats, int64_t source_type,
                                      int64_t group_size);
void gguf_lattice_blas_sm70_out(torch::Tensor out, torch::Tensor input,
                                torch::Tensor weight, torch::Tensor stats,
                                int64_t source_type, torch::Tensor scratch,
                                int64_t group_size);

void gguf_small_grouped_vec_sm70_out(torch::Tensor out, torch::Tensor input,
                                     torch::Tensor offsets,
                                     torch::Tensor weight_ptrs,
                                     torch::Tensor stats_ptrs,
                                     int64_t source_type, int64_t num_experts,
                                     int64_t group_size);

void gguf_lattice_raw_dequantize_sm70_out(torch::Tensor out,
                                          torch::Tensor weight,
                                          int64_t source_type);
void gguf_lattice_raw_grouped_gate_up_sm70_out(
    torch::Tensor gate, torch::Tensor up, torch::Tensor input,
    torch::Tensor gate_weights, torch::Tensor up_weights, torch::Tensor offsets,
    torch::Tensor ids, int64_t source_type, int64_t top_k);

void gguf_iq3_gated_sm70_out(torch::Tensor out, torch::Tensor input,
                             torch::Tensor gate, torch::Tensor up);

void gguf_native_pair_sm70_out(torch::Tensor out, torch::Tensor input,
                               torch::Tensor gate, torch::Tensor up,
                               int64_t gate_type, int64_t up_type);

void gguf_native_linear_sm70_out(torch::Tensor out, torch::Tensor input,
                                 torch::Tensor weight, int64_t source_type);

void gguf_native_linear_n64_sm70_out(torch::Tensor out, torch::Tensor input,
                                     torch::Tensor weight,
                                     torch::Tensor partials,
                                     torch::Tensor counters,
                                     int64_t source_type);

void gguf_dp4a_down_unroute_sm70_out(torch::Tensor out, torch::Tensor input,
                                     torch::Tensor ids,
                                     torch::Tensor route_weights,
                                     torch::Tensor weight_ptrs,
                                     torch::Tensor stats_ptrs,
                                     int64_t source_type, int64_t num_experts);

void gguf_dp4a_raw_down_unroute_sm70_out(torch::Tensor out, torch::Tensor input,
                                         torch::Tensor ids,
                                         torch::Tensor probabilities,
                                         torch::Tensor weights,
                                         int64_t source_type, int64_t left);
void gguf_quantize_q8_1_sm70_out(torch::Tensor out, torch::Tensor input);
void gguf_dp4a_scalar_lut_gate_up_sm70_out(torch::Tensor out,
                                           torch::Tensor activation,
                                           torch::Tensor ids,
                                           torch::Tensor gate, torch::Tensor up,
                                           int64_t source_type, bool activated);
void gguf_dp4a_gate_up_sm70_out(torch::Tensor out, torch::Tensor activation,
                                torch::Tensor ids, torch::Tensor gate,
                                torch::Tensor up, int64_t source_type,
                                bool activated, int64_t lanes_per_row,
                                bool bank_aware);
void gguf_dp4a_gate_up_grouped_sm70_out(torch::Tensor out,
                                        torch::Tensor activation,
                                        torch::Tensor ids, torch::Tensor gate,
                                        torch::Tensor up, int64_t source_type,
                                        bool bank_aware, int64_t per_cta);
void gguf_dp4a_lut4_gate_up_sm70_out(
    torch::Tensor out, torch::Tensor activation, torch::Tensor ids,
    torch::Tensor gate, torch::Tensor gate_stats, torch::Tensor up,
    torch::Tensor up_stats, int64_t num_experts, int64_t lanes_per_row);

void gguf_dense_segments_sm70_out(
    torch::Tensor x, std::vector<torch::Tensor> codes,
    std::vector<torch::Tensor> high, std::vector<torch::Tensor> scale,
    std::vector<torch::Tensor> out, std::vector<int64_t> fmt,
    std::vector<int64_t> n, int64_t k, int64_t split, int64_t warps,
    torch::Tensor ws, torch::Tensor cnt, std::optional<torch::Tensor> sgate);
void gguf_shared_gate_up_sm70_out(torch::Tensor x,
                                  std::vector<torch::Tensor> gate,
                                  std::vector<torch::Tensor> up,
                                  std::vector<int64_t> fmts, torch::Tensor wg,
                                  torch::Tensor h, torch::Tensor sg,
                                  torch::Tensor ws, torch::Tensor cnt,
                                  int64_t split, int64_t warps);

void gguf_dense_restore_canonical_sm70_out(
    torch::Tensor weight, torch::Tensor stats, torch::Tensor codes,
    torch::Tensor high, torch::Tensor scale, int64_t fmt, int64_t k, int64_t n);

void sm70_hc_ll_down_out(torch::Tensor x, torch::Tensor wd, torch::Tensor part,
                         torch::Tensor cnt, std::vector<int64_t> ll,
                         torch::Tensor seq, int64_t rank, int64_t variant,
                         bool optimized_loads);
void sm70_hc_ll_up_out(int64_t ll_lora, torch::Tensor wu, torch::Tensor x,
                       torch::Tensor cnt, std::vector<int64_t> ll,
                       torch::Tensor seq, torch::Tensor down_seq, int64_t rank,
                       torch::Tensor out, torch::Tensor lora_out,
                       torch::Tensor inj_out, int64_t warps,
                       bool optimized_loads);
void gguf_canonical_linear_n64_sm70_out(
    torch::Tensor output, torch::Tensor input, torch::Tensor weight,
    torch::Tensor stats, torch::Tensor partials, torch::Tensor counters,
    int64_t bits, int64_t group_size);

void gguf_qkvz_sm70_out(torch::Tensor output, torch::Tensor input,
                        const std::vector<torch::Tensor>& weights,
                        const std::vector<torch::Tensor>& stats,
                        const std::vector<int64_t>& types,
                        torch::Tensor partials, torch::Tensor counters);
void gguf_qkv_sm70_out(torch::Tensor output, torch::Tensor input,
                       const std::vector<torch::Tensor>& weights,
                       const std::vector<torch::Tensor>& stats,
                       const std::vector<int64_t>& types,
                       torch::Tensor partials, torch::Tensor counters);

void gguf_small_output_sm70_out(torch::Tensor output, torch::Tensor input,
                                torch::Tensor weight, torch::Tensor partials,
                                torch::Tensor counters, int64_t type,
                                int64_t splits, bool gdn_head_tiling);

void sm70_hcx_out(
    torch::Tensor p0, std::optional<torch::Tensor> p1, torch::Tensor res,
    torch::Tensor inj, torch::Tensor nw, double eps, torch::Tensor wd,
    torch::Tensor wu, torch::Tensor res_out, torch::Tensor blk_out,
    torch::Tensor inj_out, torch::Tensor xn, torch::Tensor sq,
    torch::Tensor dpart, torch::Tensor bar, torch::Tensor seq,
    std::vector<int64_t> ar, std::vector<int64_t> lora, std::vector<int64_t> hb,
    int64_t rank, std::optional<torch::Tensor> dbg, int64_t full,
    std::optional<torch::Tensor> ox, std::optional<torch::Tensor> ocodes,
    std::optional<torch::Tensor> ohigh, std::optional<torch::Tensor> oscale,
    int64_t ofmt, std::optional<torch::Tensor> gz,
    std::optional<torch::Tensor> gw, double geps,
    std::optional<torch::Tensor> gscr, bool local_schedule);

void sm70_hcx_init_sentinel_ar(int64_t ar_ptr, int64_t num_bytes);

void sm70_hcx_h2048_1hop_out(
    torch::Tensor p0, std::optional<torch::Tensor> p1, torch::Tensor res,
    torch::Tensor inj, torch::Tensor nw, double eps, torch::Tensor wd_q8,
    torch::Tensor wd_sc, torch::Tensor wu_q8, torch::Tensor wu_sc,
    torch::Tensor res_out, torch::Tensor blk_out, torch::Tensor inj_out,
    torch::Tensor sq, torch::Tensor dpart, torch::Tensor bar, torch::Tensor seq,
    std::vector<int64_t> ar, std::vector<int64_t> lora, std::vector<int64_t> hb,
    int64_t rank, std::optional<torch::Tensor> ox,
    std::optional<torch::Tensor> ocodes, std::optional<torch::Tensor> oscale,
    int64_t ofmt, bool ar_prepushed);

void sm70_dmv13_out(torch::Tensor x, std::vector<torch::Tensor> codes,
                    std::vector<torch::Tensor> high,
                    std::vector<torch::Tensor> scale,
                    std::vector<torch::Tensor> out, std::vector<int64_t> fmt,
                    std::vector<int64_t> n, int64_t K, int64_t split,
                    int64_t warps, torch::Tensor ws, torch::Tensor cnt,
                    int64_t tp, std::optional<torch::Tensor> extra_weight,
                    std::optional<torch::Tensor> extra_out);

void qsa_prep_sm70_out(torch::Tensor qkv, torch::Tensor pos,
                       torch::Tensor cos_sin, torch::Tensor qw,
                       torch::Tensor kw, double eps, torch::Tensor query,
                       torch::Tensor kc, torch::Tensor vc, torch::Tensor slot);

void sm70_top1x_out(torch::Tensor out, torch::Tensor pairs,
                    std::vector<int64_t> buffers, torch::Tensor seq,
                    int64_t rank);

void sm70_gdn_verify_out(torch::Tensor qkv, torch::Tensor a, torch::Tensor b,
                         torch::Tensor A_log, torch::Tensor dt_bias,
                         torch::Tensor state, torch::Tensor o, torch::Tensor cu,
                         torch::Tensor idx, std::optional<torch::Tensor> nacc,
                         int64_t H, int64_t HV, double scale, int64_t cfg,
                         std::optional<torch::Tensor> rbuf,
                         std::optional<torch::Tensor> rn,
                         std::optional<torch::Tensor> ctr, int64_t tmax,
                         std::optional<torch::Tensor> rmap,
                         std::optional<torch::Tensor> ckt,
                         std::optional<torch::Tensor> cks);

void qsa_dense_decode_sm70_out(
    torch::Tensor out, torch::Tensor query, torch::Tensor key_cache,
    torch::Tensor value_cache, torch::Tensor block_table,
    torch::Tensor token_to_req, torch::Tensor positions,
    std::optional<torch::Tensor> gate, torch::Tensor ws_o, torch::Tensor ws_ml,
    int64_t num_requests, int64_t splits, int64_t warps);

void gguf_moe_gate_up_sm70_out(torch::Tensor hidden, torch::Tensor input,
                               torch::Tensor ids, torch::Tensor gate_codes,
                               torch::Tensor gate_scale, torch::Tensor up_codes,
                               torch::Tensor up_scale, int64_t format,
                               torch::Tensor table, int64_t kw);

void gguf_dmv_sm70_out(
    torch::Tensor input, std::vector<torch::Tensor> codes,
    std::vector<torch::Tensor> high, std::vector<torch::Tensor> scale,
    std::vector<torch::Tensor> outputs, std::vector<int64_t> formats,
    std::vector<int64_t> widths, int64_t k, int64_t split, int64_t kw,
    torch::Tensor workspace, torch::Tensor counters, int64_t tn,
    std::optional<torch::Tensor> sigmoid_gate,
    std::optional<torch::Tensor> table,
    std::optional<torch::Tensor> floating_weight,
    std::optional<torch::Tensor> floating_output,
    std::optional<torch::Tensor> pair_output, bool gdn_heads);

void gguf_dmv_sm70_clocked_out(
    torch::Tensor clock_data, torch::Tensor input,
    std::vector<torch::Tensor> codes, std::vector<torch::Tensor> high,
    std::vector<torch::Tensor> scale, std::vector<torch::Tensor> outputs,
    std::vector<int64_t> formats, std::vector<int64_t> widths, int64_t k,
    int64_t split, int64_t kw, torch::Tensor workspace, torch::Tensor counters,
    int64_t tn, std::optional<torch::Tensor> sigmoid_gate,
    std::optional<torch::Tensor> table,
    std::optional<torch::Tensor> floating_weight,
    std::optional<torch::Tensor> floating_output,
    std::optional<torch::Tensor> pair_output, bool gdn_heads);

void gguf_dmv_restore_sm70_out(torch::Tensor weight, torch::Tensor stats,
                               torch::Tensor codes, torch::Tensor scale,
                               int64_t fmt, int64_t k, int64_t n);

void gguf_dmvq_sm70_out(torch::Tensor output, torch::Tensor input,
                        torch::Tensor weight, torch::Tensor workspace,
                        torch::Tensor counters, torch::Tensor table,
                        int64_t type, int64_t kw, int64_t split);
void gguf_dmvq_book_sm70_out(torch::Tensor table, int64_t type);
