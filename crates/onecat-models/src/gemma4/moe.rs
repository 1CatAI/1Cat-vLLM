// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Gemma 4 Parallel MoE (`26B-A4B`, E=128, K=8 across FP16/FP8/NVFP4/WNA16)
// and Per-Layer Embedding (PLE) Layer Forward Helpers.
//
// Zero unsafe. Zero production `.unwrap()/.expect()`.

use std::ptr;

use anyhow::{Result, bail};
use onecat_ops::OnecatQuantLayout;
use onecat_ops::linear as ops_linear;
use onecat_ops::moe as ops_moe;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::ssm as ops_ssm;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::vision as ops_vision;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatGemmFp16Desc, OnecatMoeActivation,
    OnecatMoeDenseDesc, OnecatMoeFusedDesc, OnecatMoeNvfp4GroupedDesc, OnecatMoeRouterDesc,
    OnecatMoeWna16Desc, OnecatSliceCopyDesc, OnecatStream, Session,
};

use crate::LinearWeight;

use super::Gemma4Rank;
use super::types::{
    Gemma4MoeExperts, Gemma4MoeWeights, Gemma4PleLayerWeights, should_use_fp8_block128_prefill,
};

impl Gemma4Rank {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_layer_moe(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        moe: &Gemma4MoeWeights,
        num_tokens: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let num_experts = self.meta.num_experts as i32;
        let top_k = self.meta.top_k_experts as i32;
        let inv_sqrt_h = (self.hidden_size as f32).powf(-0.5);

        // Gemma 4 router: `rms_norm_no_weight(res) * router.scale * H^-0.5 -> router.proj -> softmax -> topk -> renorm`.
        self.rms_norm(
            DevicePtr::from_buf(&self.bufs.d_residual),
            moe.router_scale,
            DeviceMutPtr::from_buf(&self.bufs.d_router_in),
            num_tokens,
            self.hidden_size,
            stream,
        )?;
        let logits_fp32 = match moe.router_proj {
            LinearWeight::Fp16 { weight, .. } => {
                gemm_fp16_raw(
                    sess,
                    self.bufs.d_router_in.as_ptr(),
                    weight.as_ptr(),
                    self.bufs.d_router_logits.as_mut_ptr(),
                    num_tokens,
                    num_experts,
                    self.hidden_size,
                    inv_sqrt_h,
                    0.0,
                    true,
                    stream,
                )?;
                true
            }
            other => {
                self.scale_fp16_inplace(
                    DeviceMutPtr::from_buf(&self.bufs.d_router_in),
                    num_tokens,
                    self.hidden_size,
                    inv_sqrt_h,
                    stream,
                )?;
                other.forward(
                    sess,
                    self.bufs.d_router_in.as_ptr(),
                    self.bufs.d_router_logits.as_mut_ptr(),
                    num_tokens,
                    ws_ptr.as_mut_ptr(),
                    ws_bytes,
                    stream,
                )?;
                false
            }
        };
        ops_moe::moe_router_topk(
            &OnecatMoeRouterDesc {
                logits: self.bufs.d_router_logits.as_ptr(),
                e_score_bias: ptr::null(),
                out_expert_ids: DeviceMutPtr::from_buf(&self.bufs.d_expert_ids)
                    .as_typed_mut_ptr::<i32>(),
                out_expert_weights: DeviceMutPtr::from_buf(&self.bufs.d_expert_weights)
                    .as_typed_mut_ptr::<f32>(),
                num_tokens,
                num_experts,
                top_k,
                scoring_func: 0,
                norm_topk_prob: true,
                routed_scaling_factor: 1.0,
                logits_fp32,
            },
            stream,
        )?;
        self.rms_norm(
            DevicePtr::from_buf(&self.bufs.d_residual),
            moe.pre_ffn_norm_2,
            DeviceMutPtr::from_buf(&self.bufs.d_moe_in),
            num_tokens,
            self.hidden_size,
            stream,
        )?;

        let exp_ids = DevicePtr::from_buf(&self.bufs.d_expert_ids).as_typed_ptr::<i32>();
        let exp_w = DevicePtr::from_buf(&self.bufs.d_expert_weights).as_typed_ptr::<f32>();
        let per_expert_scale = moe.per_expert_scale.as_typed_ptr::<f32>();
        match &moe.experts {
            Gemma4MoeExperts::Fp16 { w13, w2 } => {
                ops_moe::moe_fp16_geglu_forward(
                    sess,
                    &OnecatMoeDenseDesc {
                        hidden_states: self.bufs.d_moe_in.as_ptr(),
                        w13_weight: w13.as_ptr(),
                        w2_weight: w2.as_ptr(),
                        expert_ids: exp_ids,
                        expert_weights: exp_w,
                        output: self.bufs.d_moe_out.as_mut_ptr(),
                        workspace: ws_ptr.as_mut_ptr(),
                        workspace_bytes: ws_bytes,
                        num_tokens,
                        num_experts,
                        top_k,
                        hidden_size: self.hidden_size,
                        intermediate_size: moe.inter_local,
                        swiglu_limit: 0.0,
                        weight_dtype: OnecatDtype::ONECAT_DTYPE_FP16,
                        out_fp32: false,
                    },
                    moe.per_expert_scale,
                    stream,
                )?;
            }
            Gemma4MoeExperts::Fp8 {
                w13_codes,
                w13_scales,
                w2_codes,
                w2_scales,
                layout,
                block_n,
                block_k,
            } => {
                let desc = OnecatMoeFusedDesc {
                    hidden_states: self.bufs.d_moe_in.as_ptr(),
                    w13_codes: w13_codes.as_ptr(),
                    w13_scales: w13_scales.as_ptr(),
                    w2_codes: w2_codes.as_ptr(),
                    w2_scales: w2_scales.as_ptr(),
                    expert_ids: exp_ids,
                    expert_weights: exp_w,
                    output: self.bufs.d_moe_out.as_mut_ptr(),
                    workspace: ws_ptr.as_mut_ptr(),
                    workspace_bytes: ws_bytes,
                    num_tokens,
                    num_experts,
                    top_k,
                    hidden_size: self.hidden_size,
                    intermediate_size: moe.inter_local,
                    swiglu_limit: 0.0,
                    layout: *layout,
                    block_n: *block_n,
                    block_k: *block_k,
                    per_expert_scale,
                    activation: OnecatMoeActivation::ONECAT_MOE_ACT_GEGLU,
                };
                if should_use_fp8_block128_prefill(
                    *block_n,
                    *block_k,
                    num_tokens,
                    self.hidden_size,
                    moe.inter_local,
                ) {
                    ops_moe::moe_fp8_block128_prefill(sess, &desc, stream)?;
                } else {
                    ops_moe::moe_fused_forward(sess, &desc, stream)?;
                }
            }
            Gemma4MoeExperts::Nvfp4 {
                w13_codes,
                w13_scales,
                w13_gscales,
                w13_global_scale,
                w2_codes,
                w2_scales,
                w2_gscales,
                w2_global_scale,
                layout,
            } => {
                ops_moe::moe_nvfp4_grouped_forward(
                    sess,
                    &OnecatMoeNvfp4GroupedDesc {
                        hidden_states: self.bufs.d_moe_in.as_ptr(),
                        w13_codes: w13_codes.as_ptr(),
                        w13_scales: w13_scales.as_ptr(),
                        w13_gscales: w13_gscales.as_typed_ptr::<f32>(),
                        w13_global_scale_host: *w13_global_scale,
                        w2_codes: w2_codes.as_ptr(),
                        w2_scales: w2_scales.as_ptr(),
                        w2_gscales: w2_gscales.as_typed_ptr::<f32>(),
                        w2_global_scale_host: *w2_global_scale,
                        expert_ids: exp_ids,
                        expert_weights: exp_w,
                        shared_out: ptr::null(),
                        shared_gate_logits: ptr::null(),
                        output: self.bufs.d_moe_out.as_mut_ptr(),
                        workspace: ws_ptr.as_mut_ptr(),
                        workspace_bytes: ws_bytes,
                        num_tokens,
                        num_experts,
                        top_k,
                        hidden_size: self.hidden_size,
                        intermediate_size: moe.inter_local,
                        swiglu_limit: 0.0,
                        layout: *layout,
                        vec4_interleaved: false,
                        per_expert_scale,
                        activation: OnecatMoeActivation::ONECAT_MOE_ACT_GEGLU,
                    },
                    stream,
                )?;
            }
            Gemma4MoeExperts::Wna16 {
                w13_qweight,
                w13_scales,
                w13_qzeros,
                w2_qweight,
                w2_scales,
                w2_qzeros,
                bits,
                group_size,
                has_zero_point,
                zeros_are_fp16,
                layout,
            } => {
                ops_moe::moe_wna16_forward(
                    sess,
                    &OnecatMoeWna16Desc {
                        hidden_states: self.bufs.d_moe_in.as_ptr(),
                        w13_qweight: w13_qweight.as_ptr(),
                        w13_scales: w13_scales.as_ptr(),
                        w13_qzeros: w13_qzeros.as_ptr(),
                        w2_qweight: w2_qweight.as_ptr(),
                        w2_scales: w2_scales.as_ptr(),
                        w2_qzeros: w2_qzeros.as_ptr(),
                        expert_ids: exp_ids,
                        expert_weights: exp_w,
                        output: self.bufs.d_moe_out.as_mut_ptr(),
                        workspace: ws_ptr.as_mut_ptr(),
                        workspace_bytes: ws_bytes,
                        num_tokens,
                        num_experts,
                        top_k,
                        hidden_size: self.hidden_size,
                        intermediate_size: moe.inter_local,
                        bits: *bits,
                        group_size: *group_size,
                        has_zero_point: *has_zero_point,
                        zeros_are_fp16: *zeros_are_fp16,
                        swiglu_limit: 0.0,
                        layout: *layout,
                        per_expert_scale,
                        activation: OnecatMoeActivation::ONECAT_MOE_ACT_GEGLU,
                    },
                    stream,
                )?;
            }
        }
        self.tp_all_reduce_fp16(
            comm,
            DeviceMutPtr::from_buf(&self.bufs.d_moe_out),
            num_tokens,
            self.hidden_size,
            stream,
        )
    }

    pub(super) fn forward_ple_layer(
        &self,
        sess: &Session,
        layer_idx: usize,
        ple_dim: i32,
        ple_l: &Gemma4PleLayerWeights,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let total_cols = (self.meta.num_hidden_layers as i32) * ple_dim;
        ops_tensor::tensor_slice_copy_fp16(
            &OnecatSliceCopyDesc {
                src: self.bufs.d_ple_all.as_ptr(),
                dst: self.bufs.d_ple_slice.as_mut_ptr(),
                num_rows: num_tokens,
                copy_cols: ple_dim,
                src_stride: total_cols,
                src_col_off: (layer_idx as i32) * ple_dim,
                dst_stride: ple_dim,
                dst_col_off: 0,
            },
            stream,
        )?;
        gemm_fp16_raw(
            sess,
            self.bufs.d_residual.as_ptr(),
            ple_l.input_gate.as_ptr(),
            self.bufs.d_ple_gate.as_mut_ptr(),
            num_tokens,
            ple_dim,
            self.hidden_size,
            1.0,
            0.0,
            false,
            stream,
        )?;
        ops_vision::gelu_fp16(
            DevicePtr::from_buf(&self.bufs.d_ple_gate),
            DeviceMutPtr::from_buf(&self.bufs.d_ple_gate),
            i64::from(num_tokens) * i64::from(ple_dim),
            stream,
        )?;
        ops_ssm::attn_res_blend_fp16(
            DevicePtr::from_buf(&self.bufs.d_zeros_f16),
            DevicePtr::from_buf(&self.bufs.d_ple_slice),
            DevicePtr::from_buf(&self.bufs.d_ple_gate),
            DeviceMutPtr::from_buf(&self.bufs.d_ple_gate),
            num_tokens,
            ple_dim,
            stream,
        )?;
        gemm_fp16_raw(
            sess,
            self.bufs.d_ple_gate.as_ptr(),
            ple_l.projection.as_ptr(),
            self.bufs.d_ple_contrib.as_mut_ptr(),
            num_tokens,
            self.hidden_size,
            ple_dim,
            1.0,
            0.0,
            false,
            stream,
        )?;
        self.rms_norm(
            DevicePtr::from_buf(&self.bufs.d_ple_contrib),
            ple_l.post_norm,
            DeviceMutPtr::from_buf(&self.bufs.d_ple_contrib),
            num_tokens,
            self.hidden_size,
            stream,
        )?;
        ops_norm::add_fp16(
            DevicePtr::from_buf(&self.bufs.d_ple_contrib),
            DevicePtr::from_buf(&self.bufs.d_residual),
            DeviceMutPtr::from_buf(&self.bufs.d_residual),
            i64::from(num_tokens) * i64::from(self.hidden_size),
            stream,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn gemm_fp16_raw(
    sess: &Session,
    a: *const std::ffi::c_void,
    b: *const std::ffi::c_void,
    c: *mut std::ffi::c_void,
    m: i32,
    n: i32,
    k: i32,
    alpha: f32,
    beta: f32,
    out_fp32: bool,
    stream: OnecatStream,
) -> Result<()> {
    ops_linear::gemm_fp16(
        sess,
        &OnecatGemmFp16Desc {
            a,
            b,
            bias: ptr::null(),
            c,
            m,
            n,
            k,
            alpha,
            beta,
            out_fp32,
            accumulate_fp32: true,
        },
        stream,
    )
}

impl Gemma4MoeExperts {
    /// Validates Gemma 4 MoE expert metadata & device pointers across all 4 native SM70 GeGLU
    /// backends (`FP16`, `FP8`, `NVFP4`, `WNA16`), each supporting optional `per_expert_scale`
    /// and (for NVFP4) per-expert or host `global_scale` propagation.
    pub(super) fn validate_gemma4_support(
        &self,
        layer_idx: usize,
        _has_unfolded_per_expert_scale: bool,
    ) -> Result<()> {
        match *self {
            Self::Fp16 { w13, w2 } => {
                if w13.is_null() || w2.is_null() {
                    bail!("Gemma 4 layer {layer_idx} FP16 MoE has null expert weight pointer");
                }
                Ok(())
            }
            Self::Fp8 {
                w13_codes,
                w13_scales,
                w2_codes,
                w2_scales,
                layout,
                block_n,
                block_k,
            } => {
                if w13_codes.is_null()
                    || w13_scales.is_null()
                    || w2_codes.is_null()
                    || w2_scales.is_null()
                {
                    bail!("Gemma 4 layer {layer_idx} FP8 MoE has null expert code/scale pointer");
                }
                if layout != OnecatQuantLayout::ONECAT_LAYOUT_FP8_BLOCK32 {
                    bail!(
                        "Gemma 4 layer {layer_idx} FP8 MoE unsupported layout {layout:?} \
                         (expected ONECAT_LAYOUT_FP8_BLOCK32)"
                    );
                }
                if block_n <= 0 || block_k <= 0 {
                    bail!(
                        "Gemma 4 layer {layer_idx} FP8 MoE invalid block dims {block_n}x{block_k}"
                    );
                }
                Ok(())
            }
            Self::Nvfp4 {
                w13_codes,
                w13_scales,
                w13_gscales,
                w13_global_scale,
                w2_codes,
                w2_scales,
                w2_gscales,
                w2_global_scale,
                layout,
            } => {
                if w13_codes.is_null()
                    || w13_scales.is_null()
                    || w2_codes.is_null()
                    || w2_scales.is_null()
                {
                    bail!("Gemma 4 layer {layer_idx} NVFP4 MoE has null expert code/scale pointer");
                }
                if !matches!(
                    layout,
                    OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_RAW
                        | OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2
                ) {
                    bail!(
                        "Gemma 4 layer {layer_idx} NVFP4 MoE unsupported layout {layout:?} \
                         (expected NVFP4_RAW or NVFP4_QPN2)"
                    );
                }
                if w13_gscales.is_null()
                    && !(w13_global_scale.is_finite() && w13_global_scale > 0.0)
                {
                    bail!(
                        "Gemma 4 layer {layer_idx} NVFP4 MoE invalid w13_global_scale={w13_global_scale}"
                    );
                }
                if w2_gscales.is_null() && !(w2_global_scale.is_finite() && w2_global_scale > 0.0) {
                    bail!(
                        "Gemma 4 layer {layer_idx} NVFP4 MoE invalid w2_global_scale={w2_global_scale}"
                    );
                }
                Ok(())
            }
            Self::Wna16 {
                w13_qweight,
                w13_scales,
                w13_qzeros,
                w2_qweight,
                w2_scales,
                w2_qzeros,
                bits,
                group_size,
                has_zero_point,
                zeros_are_fp16: _,
                layout,
            } => {
                if w13_qweight.is_null()
                    || w13_scales.is_null()
                    || w2_qweight.is_null()
                    || w2_scales.is_null()
                    || (has_zero_point && (w13_qzeros.is_null() || w2_qzeros.is_null()))
                {
                    bail!(
                        "Gemma 4 layer {layer_idx} WNA16 MoE has null expert weight/scale/zero pointer"
                    );
                }
                if bits != 4 && bits != 8 {
                    bail!(
                        "Gemma 4 layer {layer_idx} WNA16 MoE unsupported bits={bits} (expected 4 or 8)"
                    );
                }
                if !matches!(group_size, -1 | 32 | 64 | 128) {
                    bail!(
                        "Gemma 4 layer {layer_idx} WNA16 MoE unsupported group_size={group_size} \
                         (expected -1, 32, 64, or 128)"
                    );
                }
                if !matches!(
                    layout,
                    OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR
                        | OnecatQuantLayout::ONECAT_LAYOUT_AWQ_QPN
                        | OnecatQuantLayout::ONECAT_LAYOUT_MARLIN
                ) {
                    bail!("Gemma 4 layer {layer_idx} WNA16 MoE unsupported layout {layout:?}");
                }
                Ok(())
            }
        }
    }
}
