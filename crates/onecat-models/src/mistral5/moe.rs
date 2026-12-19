// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Mistral 5 (NemoChonk) Shortcut LatentMoE (512E MXFP4/NVFP4 + Clamped-ReLU2
// Shared Expert + Single-AllReduce Epilogue). Pure safe Rust (zero unsafe, zero panic).

use std::ptr;

use anyhow::{Result, bail, ensure};
use onecat_ops::comm as ops_comm;
use onecat_ops::moe as ops_moe;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatCommMoeRouteSumRmsNormDesc, OnecatCommRmsNormDesc,
    OnecatDtype, OnecatMoeMxfp4LatentDesc, OnecatMoeSigmoidTopkDesc, OnecatSliceCopyDesc,
    OnecatStream, Session,
};

use crate::LinearWeight;
use crate::blocks::require_comm;

use super::layers::{all_reduce_fp16, gemm_fp16, gemm_fp16_beta, rms_norm_fp16};
use super::m8_pack::{
    M8_PACKED_MAX_TOKENS, forward_m8_packed, forward_m8_packed_beta_strided,
    forward_m8_packed_dual_a, forward_m8_packed_fp32, forward_m8_packed_relu2,
    forward_m8_packed_split_dual_a_relu2, forward_m8_packed_split_fp32_mask,
};
use super::types::{Mistral5ExecView, Mistral5LatentMoEWeights};

/// Bytes for `d_moe_normed`: holds either `[max_tokens, latent]` FP16 or up to `64` tokens of
/// deferred FP32 routed-expert partials (`64 * top_k * latent * 4`) for 1-stage NVLink route-sum AR.
#[inline]
pub(super) fn moe_normed_scratch_bytes(max_tokens: usize, top_k: usize, latent: usize) -> usize {
    let fp16_bytes = max_tokens.saturating_mul(latent).saturating_mul(2);
    let route_sum_f32_bytes = 64usize
        .saturating_mul(top_k)
        .saturating_mul(latent)
        .saturating_mul(4);
    fp16_bytes.max(route_sum_f32_bytes)
}

/// Returns `true` when SM70 LatentMoE can fuse Sigmoid+Bias Top-K + route planning (`M <= 64`).
#[inline]
pub(super) fn can_fuse_router_plan(num_tokens: i32, num_experts: i32, top_k: i32) -> bool {
    num_tokens > 0
        && num_tokens <= 64
        && num_tokens.saturating_mul(top_k) <= 640
        && num_experts <= 512
        && top_k > 0
        && top_k <= 16
}

/// Returns `true` when LatentMoE W2 can defer FP32 partials into `d_moe_normed` for fused
/// 1-stage NVLink route-sum + AllReduce + latent RMSNorm (`M <= 64`, `top_k <= 32`).
#[inline]
pub(super) fn can_fuse_route_sum_ar(
    fuse_routed_ar: bool,
    num_tokens: i32,
    top_k: i32,
    moe_latent_dim: i32,
    d_moe_normed_len: usize,
) -> bool {
    if !fuse_routed_ar || num_tokens <= 0 || num_tokens > 64 || top_k <= 0 || top_k > 32 {
        return false;
    }
    let down_f32_bytes = (num_tokens as usize)
        .saturating_mul(top_k as usize)
        .saturating_mul(moe_latent_dim.max(0) as usize)
        .saturating_mul(4);
    down_f32_bytes <= d_moe_normed_len
}

impl Mistral5ExecView<'_> {
    /// Executes one Shortcut LatentMoE layer (512E MXFP4/NVFP4 routed experts + Clamped-ReLU2
    /// shared expert + single-AllReduce fused epilogue). Shared by trunk blocks and MTP3.
    /// When `defer_output_ar` is `true`, leaves the rank-local partial sum in `out_buf` so the
    /// caller can fuse TP AllReduce directly into the trailing Wide Residual write+read+RMSNorm.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_latent_moe(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        moe: &Mistral5LatentMoEWeights,
        ffn_in: DevicePtr,
        shortcut_in: DevicePtr,
        out_buf: DeviceMutPtr,
        num_tokens: i32,
        defer_output_ar: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        if num_tokens <= 0 {
            return Ok(());
        }
        let (sh, sc) = (self.shared, self.scratch);
        let (h, tp) = (sh.ctx.hidden_size, sh.ctx.tp_size);
        let num_tokens_u = num_tokens as usize;
        let (ws_ptr, ws_b) = (
            DeviceMutPtr::from_buf(&sc.d_workspace),
            sc.d_workspace.len(),
        );
        let ws_raw = ws_ptr.as_mut_ptr();
        let rep_cache = moe.down_rep_cache.get();

        // 1 & 2. Replicated Sigmoid + score-space bias Top-K router + latent down-projection.
        //    For 1 <= M <= 32 with `down_gate_m8`, fuse [down_proj_rep (FP16), gate (FP32)] into
        //    ONE 80-CTA Tile=16 HMMA884 launch (zero quantization, 1x shortcut_in read).
        let mut r_desc = OnecatMoeSigmoidTopkDesc {
            router_biases: moe.router_biases.as_typed_ptr::<f32>(),
            out_topk_ids: DeviceMutPtr::from_buf(&sc.d_topk_ids).as_typed_mut_ptr::<i32>(),
            out_topk_weights: DeviceMutPtr::from_buf(&sc.d_topk_weights).as_typed_mut_ptr::<f32>(),
            num_tokens,
            hidden_size: h,
            num_experts: sh.num_experts,
            top_k: sh.top_k,
            routed_scale: sh.moe_routed_scale,
            bias_on_logits: false,
            ..Default::default()
        };
        let fuse_router_plan = can_fuse_router_plan(num_tokens, sh.num_experts, sh.top_k);
        let mut router_fused_in_moe = false;
        let mut shared_w1_done = false;
        let latent_in = if (1..=M8_PACKED_MAX_TOKENS).contains(&num_tokens)
            && let Some(dgs) = rep_cache.and_then(|c| c.down_gate_shared_m8.as_ref())
        {
            forward_m8_packed_split_dual_a_relu2(
                dgs,
                shortcut_in,
                ffn_in,
                sh.moe_latent_dim + sh.num_experts,
                &[
                    DeviceMutPtr::from_buf(&sc.d_latent_full),
                    DeviceMutPtr::from_buf(&sc.d_router_logits),
                    DeviceMutPtr::from_buf(&sc.d_ffn_inter),
                ],
                &[sh.moe_latent_dim, sh.num_experts, sh.shared_inter_local],
                0b010,
                sh.moe_clamp_limit,
                num_tokens,
                stream,
            )?;
            shared_w1_done = true;
            if fuse_router_plan {
                router_fused_in_moe = true;
            } else {
                r_desc.logits_fp32 = DevicePtr::from_buf(&sc.d_router_logits).as_typed_ptr::<f32>();
                ops_norm::moe_sigmoid_bias_topk_fp32(&r_desc, stream)?;
            }
            DevicePtr::from_buf(&sc.d_latent_full)
        } else if (1..=M8_PACKED_MAX_TOKENS).contains(&num_tokens)
            && let Some(dg) = rep_cache.and_then(|c| c.down_gate_m8.as_ref())
        {
            forward_m8_packed_split_fp32_mask(
                dg,
                shortcut_in,
                &[
                    DeviceMutPtr::from_buf(&sc.d_latent_full),
                    DeviceMutPtr::from_buf(&sc.d_router_logits),
                ],
                &[sh.moe_latent_dim, sh.num_experts],
                0b10,
                num_tokens,
                stream,
            )?;
            if fuse_router_plan {
                router_fused_in_moe = true;
            } else {
                r_desc.logits_fp32 = DevicePtr::from_buf(&sc.d_router_logits).as_typed_ptr::<f32>();
                ops_norm::moe_sigmoid_bias_topk_fp32(&r_desc, stream)?;
            }
            DevicePtr::from_buf(&sc.d_latent_full)
        } else {
            if (1..=M8_PACKED_MAX_TOKENS).contains(&num_tokens)
                && let Some(ref m8) = moe.gate_m8
            {
                forward_m8_packed_fp32(
                    m8,
                    shortcut_in,
                    DeviceMutPtr::from_buf(&sc.d_router_logits),
                    num_tokens,
                    stream,
                )?;
                if fuse_router_plan {
                    router_fused_in_moe = true;
                } else {
                    r_desc.logits_fp32 =
                        DevicePtr::from_buf(&sc.d_router_logits).as_typed_ptr::<f32>();
                    ops_norm::moe_sigmoid_bias_topk_fp32(&r_desc, stream)?;
                }
            } else if num_tokens <= 32 {
                r_desc.hidden_fp16 = shortcut_in.as_ptr();
                r_desc.gate_weight_fp16 = moe.gate_weight.as_ptr();
                r_desc.logits_scratch =
                    DeviceMutPtr::from_buf(&sc.d_router_logits).as_typed_mut_ptr::<f32>();
                ops_norm::moe_gate_sigmoid_bias_topk_fp16(&r_desc, stream)?;
            } else {
                gemm_fp16(
                    sess,
                    shortcut_in,
                    moe.gate_weight,
                    DeviceMutPtr::from_buf(&sc.d_router_logits),
                    num_tokens,
                    sh.num_experts,
                    h,
                    true,
                    stream,
                )?;
                r_desc.logits_fp32 = DevicePtr::from_buf(&sc.d_router_logits).as_typed_ptr::<f32>();
                ops_norm::moe_sigmoid_bias_topk_fp32(&r_desc, stream)?;
            }

            if (1..=M8_PACKED_MAX_TOKENS).contains(&num_tokens)
                && let Some(m8) = rep_cache.and_then(|c| c.rep_m8.as_ref())
            {
                forward_m8_packed(
                    m8,
                    shortcut_in,
                    DeviceMutPtr::from_buf(&sc.d_latent_full),
                    num_tokens,
                    stream,
                )?;
                DevicePtr::from_buf(&sc.d_latent_full)
            } else if let Some(rep_buf) = rep_cache.map(|c| &c.rep) {
                gemm_fp16(
                    sess,
                    shortcut_in,
                    DevicePtr::from_buf(rep_buf),
                    DeviceMutPtr::from_buf(&sc.d_latent_full),
                    num_tokens,
                    sh.moe_latent_dim,
                    h,
                    false,
                    stream,
                )?;
                DevicePtr::from_buf(&sc.d_latent_full)
            } else {
                moe.down_proj.forward(
                    sess,
                    shortcut_in.as_ptr(),
                    sc.d_latent_local.as_mut_ptr(),
                    num_tokens,
                    ws_raw,
                    ws_b,
                    stream,
                )?;
                if tp > 1 {
                    let comm_ref = require_comm(comm, "Mistral5 LatentMoE down_proj AllGather")?;
                    let local_cols = sh.moe_latent_local as usize;
                    if num_tokens_u == 1 {
                        ops_comm::all_gather(
                            comm_ref,
                            DevicePtr::from_buf(&sc.d_latent_local),
                            DeviceMutPtr::from_buf(&sc.d_latent_full),
                            local_cols,
                            OnecatDtype::ONECAT_DTYPE_FP16,
                            stream,
                        )?;
                    } else {
                        let rank_bytes = num_tokens_u * local_cols * 2;
                        if tp * rank_bytes > ws_b {
                            bail!(
                                "LatentMoE AllGather ({} B) > workspace ({ws_b} B)",
                                tp * rank_bytes
                            );
                        }
                        ops_comm::all_gather(
                            comm_ref,
                            DevicePtr::from_buf(&sc.d_latent_local),
                            ws_ptr,
                            num_tokens_u * local_cols,
                            OnecatDtype::ONECAT_DTYPE_FP16,
                            stream,
                        )?;
                        for r in 0..tp {
                            let cp = OnecatSliceCopyDesc {
                                src: ws_ptr.as_const().byte_add(r * rank_bytes).as_ptr(),
                                dst: sc.d_latent_full.as_mut_ptr(),
                                num_rows: num_tokens,
                                copy_cols: sh.moe_latent_local,
                                src_stride: sh.moe_latent_local,
                                src_col_off: 0,
                                dst_stride: sh.moe_latent_dim,
                                dst_col_off: (r as i32) * sh.moe_latent_local,
                            };
                            ops_tensor::tensor_slice_copy_fp16(&cp, stream)?;
                        }
                    }
                    DevicePtr::from_buf(&sc.d_latent_full)
                } else {
                    DevicePtr::from_buf(&sc.d_latent_local)
                }
            }
        };

        // 3. Routed 512E MXFP4/NVFP4 latent MoE -> TP AllReduce -> latent RMSNorm.
        //    When 1-stage NVLink AR is active on decode (M <= 32, top_k <= 32), W2 writes FP32
        //    slots directly into unused `d_moe_normed` (`defer_route_sum = true`) and the fused
        //    NVLink push kernel executes deterministic FP32 route-sum + AR + RMSNorm in 1 launch!
        let fuse_routed_ar = self.allow_fused_1stage_ar
            && (tp == 2 || tp == 4)
            && comm.is_some_and(|c| c.has_nvlink_p2p())
            && num_tokens <= 64
            && (sh.moe_latent_dim & 15) == 0
            && sh.moe_latent_dim <= 6144;
        let fuse_route_sum_ar = can_fuse_route_sum_ar(
            fuse_routed_ar,
            num_tokens,
            sh.top_k,
            sh.moe_latent_dim,
            sc.d_moe_normed.len(),
        );
        let moe_desc = OnecatMoeMxfp4LatentDesc {
            hidden_states: latent_in.as_ptr(),
            w1_qcodes: moe.w1_qcodes.as_ptr(),
            w1_qscales: moe.w1_qscales.as_ptr(),
            w1_gscales: moe.w1_gscales.as_typed_ptr::<f32>(),
            w2_qcodes: moe.w2_qcodes.as_ptr(),
            w2_qscales: moe.w2_qscales.as_ptr(),
            w2_gscales: moe.w2_gscales.as_typed_ptr::<f32>(),
            expert_ids: DevicePtr::from_buf(&sc.d_topk_ids).as_typed_ptr::<i32>(),
            expert_weights: DevicePtr::from_buf(&sc.d_topk_weights).as_typed_ptr::<f32>(),
            output: if fuse_route_sum_ar {
                sc.d_moe_normed.as_mut_ptr()
            } else {
                sc.d_moe_out.as_mut_ptr()
            },
            workspace: ws_raw,
            workspace_bytes: ws_b,
            num_tokens,
            num_experts: sh.num_experts,
            top_k: sh.top_k,
            hidden_size: sh.moe_latent_dim,
            intermediate_size: sh.moe_inter_local,
            clamp_limit: sh.moe_clamp_limit,
            scale_mode: moe.scale_mode,
            out_fp32: false,
            defer_route_sum: fuse_route_sum_ar,
            router_logits_fp32: if router_fused_in_moe {
                DevicePtr::from_buf(&sc.d_router_logits).as_typed_ptr::<f32>()
            } else {
                ptr::null()
            },
            router_biases: if router_fused_in_moe {
                moe.router_biases.as_typed_ptr::<f32>()
            } else {
                ptr::null()
            },
            out_expert_ids: if router_fused_in_moe {
                DeviceMutPtr::from_buf(&sc.d_topk_ids).as_typed_mut_ptr::<i32>()
            } else {
                ptr::null_mut()
            },
            out_expert_weights: if router_fused_in_moe {
                DeviceMutPtr::from_buf(&sc.d_topk_weights).as_typed_mut_ptr::<f32>()
            } else {
                ptr::null_mut()
            },
            routed_scale: sh.moe_routed_scale,
        };
        ops_moe::moe_mxfp4_qpn_latent_forward(&moe_desc, stream)?;
        let moe_normed_buf = if fuse_route_sum_ar && let Some(c) = comm {
            let desc = OnecatCommMoeRouteSumRmsNormDesc {
                down_f32: DevicePtr::from_buf(&sc.d_moe_normed).as_typed_ptr::<f32>(),
                expert_ids: DevicePtr::from_buf(&sc.d_topk_ids).as_typed_ptr::<i32>(),
                expert_weights: DevicePtr::from_buf(&sc.d_topk_weights).as_typed_ptr::<f32>(),
                norm_weight: moe.routed_norm.as_ptr(),
                output: sc.d_moe_out.as_mut_ptr(),
                num_tokens,
                num_experts: sh.num_experts,
                top_k: sh.top_k,
                hidden_size: sh.moe_latent_dim,
                eps: sh.ctx.rms_eps,
            };
            ops_comm::push_1stage_moe_route_sum_rms_norm_fp16(c, &desc, stream)?;
            &sc.d_moe_out
        } else if fuse_routed_ar && let Some(c) = comm {
            let desc = OnecatCommRmsNormDesc {
                hidden_inout: sc.d_moe_out.as_mut_ptr(),
                residual_inout: ptr::null_mut(),
                norm_weight: moe.routed_norm.as_ptr(),
                k16_output: ptr::null_mut(),
                num_tokens,
                hidden_size: sh.moe_latent_dim,
                eps: sh.ctx.rms_eps,
                gemma_style: false,
                recv_only: false,
            };
            ops_comm::push_1stage_rms_norm_fp16_overwrite_res(c, &desc, stream)?;
            &sc.d_moe_out
        } else if (tp == 2 || tp == 4)
            && comm.is_some_and(|c| c.has_nvlink_p2p())
            && num_tokens > 64
            && (num_tokens as usize).is_multiple_of(tp)
            && (sh.moe_latent_dim & 7) == 0
            && sh.moe_latent_dim <= 8192
            && let Some(c) = comm
        {
            let desc = OnecatCommRmsNormDesc {
                hidden_inout: sc.d_moe_out.as_mut_ptr(),
                residual_inout: ptr::null_mut(),
                norm_weight: moe.routed_norm.as_ptr(),
                k16_output: ptr::null_mut(),
                num_tokens,
                hidden_size: sh.moe_latent_dim,
                eps: sh.ctx.rms_eps,
                gemma_style: false,
                recv_only: false,
            };
            ops_comm::prefill_push_rs_rms_norm_ag_fp16(c, &desc, stream)?;
            &sc.d_moe_out
        } else {
            all_reduce_fp16(
                tp,
                comm,
                DeviceMutPtr::from_buf(&sc.d_moe_out),
                num_tokens_u * (sh.moe_latent_dim as usize),
                "Mistral5 LatentMoE routed AllReduce",
                stream,
            )?;
            rms_norm_fp16(
                DevicePtr::from_buf(&sc.d_moe_out),
                moe.routed_norm,
                DeviceMutPtr::from_buf(&sc.d_moe_normed),
                num_tokens,
                sh.moe_latent_dim,
                sh.ctx.rms_eps,
                stream,
            )?;
            &sc.d_moe_normed
        };

        // 4. Fused Single-AllReduce Epilogue: shared_expert + beta=1 up_proj -> ONE AllReduce.
        ensure!(
            sh.shared_inter_local > 0,
            "Mistral5 shared_inter_local must be positive"
        );
        if !shared_w1_done {
            if (1..=M8_PACKED_MAX_TOKENS).contains(&num_tokens)
                && let Some(ref m8) = moe.shared_w1_m8
            {
                forward_m8_packed_relu2(
                    m8,
                    ffn_in,
                    DeviceMutPtr::from_buf(&sc.d_ffn_inter),
                    num_tokens,
                    sh.moe_clamp_limit,
                    stream,
                )?;
            } else {
                moe.shared_w1.forward(
                    sess,
                    ffn_in.as_ptr(),
                    sc.d_ffn_inter.as_mut_ptr(),
                    num_tokens,
                    ws_raw,
                    ws_b,
                    stream,
                )?;
                ops_norm::clamped_relu2_fp16(
                    DevicePtr::from_buf(&sc.d_ffn_inter),
                    DeviceMutPtr::from_buf(&sc.d_ffn_inter),
                    (num_tokens as i64) * (sh.shared_inter_local as i64),
                    sh.moe_clamp_limit,
                    stream,
                )?;
            }
        }
        if (1..=M8_PACKED_MAX_TOKENS).contains(&num_tokens)
            && let Some(ref m8) = moe.shared_up_m8
        {
            let up_ptr = if tp == 1 {
                DevicePtr::from_buf(moe_normed_buf)
            } else {
                DevicePtr::from_buf_offset(
                    moe_normed_buf,
                    sh.ctx.rank * (sh.moe_latent_local as usize) * 2,
                )
            };
            let a1_stride = if tp == 1 { 0 } else { sh.moe_latent_dim };
            forward_m8_packed_dual_a(
                m8,
                DevicePtr::from_buf(&sc.d_ffn_inter),
                sh.shared_inter_local,
                up_ptr,
                sh.moe_latent_local,
                a1_stride,
                out_buf,
                num_tokens,
                stream,
            )?;
        } else {
            if (1..=M8_PACKED_MAX_TOKENS).contains(&num_tokens)
                && let Some(ref m8) = moe.shared_w2_m8
            {
                forward_m8_packed(
                    m8,
                    DevicePtr::from_buf(&sc.d_ffn_inter),
                    out_buf,
                    num_tokens,
                    stream,
                )?;
            } else {
                moe.shared_w2.forward(
                    sess,
                    sc.d_ffn_inter.as_ptr(),
                    out_buf.as_mut_ptr(),
                    num_tokens,
                    ws_raw,
                    ws_b,
                    stream,
                )?;
            }

            if (1..=M8_PACKED_MAX_TOKENS).contains(&num_tokens)
                && let Some(ref m8) = moe.up_proj_m8
            {
                let up_ptr = if tp == 1 {
                    DevicePtr::from_buf(moe_normed_buf)
                } else {
                    DevicePtr::from_buf_offset(
                        moe_normed_buf,
                        sh.ctx.rank * (sh.moe_latent_local as usize) * 2,
                    )
                };
                let a_stride = if tp == 1 { 0 } else { sh.moe_latent_dim };
                forward_m8_packed_beta_strided(
                    m8, up_ptr, out_buf, num_tokens, 1.0, a_stride, stream,
                )?;
            } else {
                let up_in = if tp == 1 {
                    DevicePtr::from_buf(moe_normed_buf)
                } else if num_tokens_u == 1 {
                    DevicePtr::from_buf_offset(
                        moe_normed_buf,
                        sh.ctx.rank * (sh.moe_latent_local as usize) * 2,
                    )
                } else {
                    let cp = OnecatSliceCopyDesc {
                        src: moe_normed_buf.as_ptr(),
                        dst: sc.d_latent_local.as_mut_ptr(),
                        num_rows: num_tokens,
                        copy_cols: sh.moe_latent_local,
                        src_stride: sh.moe_latent_dim,
                        src_col_off: (sh.ctx.rank as i32) * sh.moe_latent_local,
                        dst_stride: sh.moe_latent_local,
                        dst_col_off: 0,
                    };
                    ops_tensor::tensor_slice_copy_fp16(&cp, stream)?;
                    DevicePtr::from_buf(&sc.d_latent_local)
                };
                if let LinearWeight::Fp16 { weight, n, k } = moe.up_proj {
                    gemm_fp16_beta(
                        sess, up_in, weight, out_buf, num_tokens, n, k, 1.0, false, stream,
                    )?;
                } else {
                    moe.up_proj.forward(
                        sess,
                        up_in.as_ptr(),
                        sc.d_update_tmp.as_mut_ptr(),
                        num_tokens,
                        ws_raw,
                        ws_b,
                        stream,
                    )?;
                    ops_norm::add_fp16(
                        out_buf.as_const(),
                        DevicePtr::from_buf(&sc.d_update_tmp),
                        out_buf,
                        (num_tokens as i64) * (h as i64),
                        stream,
                    )?;
                }
            }
        }
        if !defer_output_ar {
            all_reduce_fp16(
                tp,
                comm,
                out_buf,
                num_tokens_u * (h as usize),
                "Mistral5 LatentMoE fused epilogue AllReduce",
                stream,
            )?;
        }
        Ok(())
    }
}
