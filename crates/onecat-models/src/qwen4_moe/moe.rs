// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Qwen4-MoE Polymorphic MLP / MoE (FP8, NVFP4, Dense FP16/BF16, WNA16, GGUF)
// & Shared Expert + post-MLP HC combine (safe Rust).

use std::ptr;

use anyhow::Result;
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::moe as ops_moe;
use onecat_ops::norm_hc as ops_hc;
use onecat_ops::spec as ops_spec;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, HcPeerPool, OnecatDtype, OnecatGemmBf16Desc, OnecatGemmFp16Desc,
    OnecatHc1HopDesc, OnecatHcCombineDesc, OnecatMoeRouterDesc, OnecatStream, P2pLlHandle, Session,
};

use crate::LinearWeight;
use crate::blocks::moe_dispatch::{MoeExperts, MoeForwardArgs};
use crate::blocks::require_comm;

use super::linear::linear_forward_fast;
use super::shared::Qwen4ExecView;
use super::types::{HcWeights, MoeExpertFormat, MoeExpertsWeights, MoeOrDenseMlp};

pub(super) struct PostMlpHcState {
    pub(super) hc_mix_done: bool,
    pub(super) hc_norm_done: bool,
    pub(super) hc_inj_done: bool,
    pub(super) hc_mix_in_tap: Option<usize>,
}

impl Qwen4ExecView<'_> {
    /// Runs standard softmax top-k routing (`gate.forward` + `moe_router_topk`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_moe_router_topk(
        &self,
        sess: &Session,
        gate: &LinearWeight,
        mlp_in_ptr: DevicePtr,
        num_tokens: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let sh = self.shared;
        let sc = self.scratch;
        gate.forward(
            sess,
            mlp_in_ptr.as_ptr(),
            sc.d_router_logits.as_mut_ptr(),
            num_tokens,
            ws_ptr.as_mut_ptr(),
            ws_bytes,
            stream,
        )?;
        let router_desc = OnecatMoeRouterDesc {
            logits: sc.d_router_logits.as_ptr(),
            e_score_bias: ptr::null(),
            out_expert_ids: DeviceMutPtr::from_buf(&sc.d_expert_ids).as_typed_mut_ptr::<i32>(),
            out_expert_weights: DeviceMutPtr::from_buf(&sc.d_expert_weights)
                .as_typed_mut_ptr::<f32>(),
            num_tokens,
            num_experts: sh.num_experts,
            top_k: sh.top_k,
            scoring_func: 0,
            norm_topk_prob: sh.norm_topk_prob,
            routed_scaling_factor: 1.0,
            logits_fp32: false,
        };
        ops_moe::moe_router_topk(&router_desc, stream)
    }

    /// Computes optional shared-expert output into `self.scratch.d_shared_out` and optional
    /// gate logits into `self.scratch.d_shared_gate_logit`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn compute_shared_expert(
        &self,
        sess: &Session,
        moe: &MoeExpertsWeights,
        mlp_in_ptr: DevicePtr,
        num_tokens: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<(DevicePtr, DevicePtr)> {
        let (Some(sh_gu), Some(sh_down)) = (&moe.shared_gate_up, &moe.shared_down) else {
            return Ok((DevicePtr::null(), DevicePtr::null()));
        };
        let sc = self.scratch;
        sh_gu.forward(
            sess,
            mlp_in_ptr.as_ptr(),
            sc.d_gate_up.as_mut_ptr(),
            num_tokens,
            ws_ptr.as_mut_ptr(),
            ws_bytes,
            stream,
        )?;
        ops_hc::silu_and_mul_fp16(
            DevicePtr::from_buf(&sc.d_gate_up),
            DeviceMutPtr::from_buf(&sc.d_mlp_mid),
            num_tokens,
            self.shared.shared_inter_local,
            0.0,
            stream,
        )?;
        sh_down.forward(
            sess,
            sc.d_mlp_mid.as_ptr(),
            sc.d_shared_out.as_mut_ptr(),
            num_tokens,
            ws_ptr.as_mut_ptr(),
            ws_bytes,
            stream,
        )?;
        let sh_gate_ptr = if let Some(ref sh_gate) = moe.shared_gate {
            sh_gate.forward(
                sess,
                mlp_in_ptr.as_ptr(),
                sc.d_shared_gate_logit.as_mut_ptr(),
                num_tokens,
                ws_ptr.as_mut_ptr(),
                ws_bytes,
                stream,
            )?;
            DevicePtr::from_buf(&sc.d_shared_gate_logit)
        } else {
            DevicePtr::null()
        };
        Ok((DevicePtr::from_buf(&sc.d_shared_out), sh_gate_ptr))
    }

    /// Combines optional shared expert with `self.scratch.d_moe_out` into `self.scratch.d_hidden`.
    /// Returns `true` when final output remains in `self.scratch.d_moe_out` (no shared expert).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn combine_shared_expert_with_moe_out(
        &self,
        sess: &Session,
        moe: &MoeExpertsWeights,
        mlp_in_ptr: DevicePtr,
        num_tokens: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<bool> {
        let (Some(sh_gu), Some(sh_down)) = (&moe.shared_gate_up, &moe.shared_down) else {
            return Ok(true);
        };
        let sh = self.shared;
        let sc = self.scratch;
        sh_gu.forward(
            sess,
            mlp_in_ptr.as_ptr(),
            sc.d_gate_up.as_mut_ptr(),
            num_tokens,
            ws_ptr.as_mut_ptr(),
            ws_bytes,
            stream,
        )?;
        ops_hc::silu_and_mul_fp16(
            DevicePtr::from_buf(&sc.d_gate_up),
            DeviceMutPtr::from_buf(&sc.d_mlp_mid),
            num_tokens,
            sh.shared_inter_local,
            0.0,
            stream,
        )?;
        if let Some(ref sh_gate) = moe.shared_gate {
            sh_gate.forward(
                sess,
                mlp_in_ptr.as_ptr(),
                sc.d_shared_gate_logit.as_mut_ptr(),
                num_tokens,
                ws_ptr.as_mut_ptr(),
                ws_bytes,
                stream,
            )?;
            match *sh_down {
                LinearWeight::Fp16 { weight, n, k } => {
                    let desc = OnecatGemmFp16Desc {
                        a: sc.d_mlp_mid.as_ptr(),
                        b: weight.as_ptr(),
                        bias: ptr::null(),
                        c: sc.d_shared_out.as_mut_ptr(),
                        m: num_tokens,
                        n,
                        k,
                        alpha: 0.5,
                        beta: 0.0,
                        out_fp32: false,
                        accumulate_fp32: true,
                    };
                    ops_linear::gemm_fp16(sess, &desc, stream)?;
                }
                LinearWeight::Bf16 { weight, n, k } => {
                    let desc = OnecatGemmBf16Desc {
                        input: sc.d_mlp_mid.as_ptr(),
                        weight: weight.as_ptr(),
                        bias: ptr::null(),
                        output: sc.d_shared_out.as_mut_ptr(),
                        workspace: ws_ptr.as_mut_ptr(),
                        workspace_bytes: ws_bytes,
                        m: num_tokens,
                        n,
                        k,
                        alpha: 0.5,
                        input_fp32: false,
                        out_fp32: false,
                        bias_fp32: false,
                    };
                    ops_linear::gemm_bf16(sess, &desc, stream)?;
                }
                _ => {
                    sh_down.forward(
                        sess,
                        sc.d_mlp_mid.as_ptr(),
                        sc.d_shared_out.as_mut_ptr(),
                        num_tokens,
                        ws_ptr.as_mut_ptr(),
                        ws_bytes,
                        stream,
                    )?;
                    // `hc_combine_fp16` (`hc_count = 1`) computes `x + 2.0 * sigmoid(gate) * y`;
                    // scale `d_shared_out` by `0.5` (`1.0 / 2.0`) to match FP16/BF16 alpha=0.5.
                    ops_spec::spec_scale_rows_fp16(
                        DeviceMutPtr::from_buf(&sc.d_shared_out),
                        DevicePtr::from_buf(&sc.d_ones_f32),
                        num_tokens,
                        sh.hidden_size,
                        2.0,
                        stream,
                    )?;
                }
            }
            ops_hc::hc_combine_fp16(
                &OnecatHcCombineDesc {
                    x_residual: sc.d_moe_out.as_ptr(),
                    block_out: sc.d_shared_out.as_ptr(),
                    inj_logits: sc.d_shared_gate_logit.as_ptr(),
                    out_hyper: sc.d_hidden.as_mut_ptr(),
                    num_tokens,
                    hc_count: 1,
                    hidden_size: sh.hidden_size,
                    ..Default::default()
                },
                stream,
            )?;
        } else {
            sh_down.forward(
                sess,
                sc.d_mlp_mid.as_ptr(),
                sc.d_shared_out.as_mut_ptr(),
                num_tokens,
                ws_ptr.as_mut_ptr(),
                ws_bytes,
                stream,
            )?;
            ops_hc::add_fp16(
                DevicePtr::from_buf(&sc.d_moe_out),
                DevicePtr::from_buf(&sc.d_shared_out),
                DeviceMutPtr::from_buf(&sc.d_hidden),
                (num_tokens as i64) * (sh.hidden_size as i64),
                stream,
            )?;
        }
        Ok(false)
    }

    /// Executes Dense MLP or Polymorphic MoE without post-MLP AllReduce/HC combine.
    /// Returns `(out_in_moe_buf, moe_ar_prepushed, wrote_rs_ipc)`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_mlp_compute(
        &self,
        sess: &Session,
        p2p_ll: Option<&P2pLlHandle>,
        mlp: &MoeOrDenseMlp,
        mlp_in_ptr: DevicePtr,
        rs_out_dst: Option<DeviceMutPtr>,
        next_after_mlp_hc: Option<&HcWeights>,
        num_tokens: i32,
        max_q_len: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<(bool, bool, bool)> {
        let sc = self.scratch;
        match mlp {
            MoeOrDenseMlp::Dense { gate_up, down } => {
                let dense_inter = gate_up.out_features() / 2;
                linear_forward_fast(
                    gate_up,
                    sess,
                    mlp_in_ptr,
                    DeviceMutPtr::from_buf(&sc.d_gate_up),
                    num_tokens,
                    1.0,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
                ops_hc::silu_and_mul_fp16(
                    DevicePtr::from_buf(&sc.d_gate_up),
                    DeviceMutPtr::from_buf(&sc.d_mlp_mid),
                    num_tokens,
                    dense_inter,
                    0.0,
                    stream,
                )?;
                let out_dst = rs_out_dst.unwrap_or_else(|| DeviceMutPtr::from_buf(&sc.d_hidden));
                linear_forward_fast(
                    down,
                    sess,
                    DevicePtr::from_buf(&sc.d_mlp_mid),
                    out_dst,
                    num_tokens,
                    1.0,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
                Ok((false, false, rs_out_dst.is_some()))
            }
            MoeOrDenseMlp::Moe(moe) => self.run_polymorphic_moe_compute(
                sess,
                p2p_ll,
                moe,
                mlp_in_ptr,
                rs_out_dst,
                next_after_mlp_hc,
                num_tokens,
                max_q_len,
                ws_ptr,
                ws_bytes,
                stream,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_polymorphic_moe_compute(
        &self,
        sess: &Session,
        p2p_ll: Option<&P2pLlHandle>,
        moe: &MoeExpertsWeights,
        mlp_in_ptr: DevicePtr,
        rs_out_dst: Option<DeviceMutPtr>,
        next_after_mlp_hc: Option<&HcWeights>,
        num_tokens: i32,
        max_q_len: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<(bool, bool, bool)> {
        let sh = self.shared;
        let sc = self.scratch;
        match &moe.format {
            MoeExpertFormat::Fp8Block {
                w13_codes,
                w13_scales,
                w2_codes,
                w2_scales,
                layout,
                block_n,
                block_k,
                qpn8_prepacked,
                w13_scales_f16,
                w2_scales_f16,
                rw_packed,
                sw_packed,
            } => self.run_moe_fp8_block(
                sess,
                p2p_ll,
                moe,
                mlp_in_ptr,
                rs_out_dst,
                *w13_codes,
                *w13_scales,
                *w2_codes,
                *w2_scales,
                *layout,
                *block_n,
                *block_k,
                *qpn8_prepacked,
                w13_scales_f16.as_ref(),
                w2_scales_f16.as_ref(),
                rw_packed.as_ref(),
                sw_packed.as_ref(),
                next_after_mlp_hc,
                num_tokens,
                max_q_len,
                ws_ptr,
                ws_bytes,
                stream,
            ),
            MoeExpertFormat::Nvfp4 {
                w13_codes,
                w13_scales,
                w13_gscales,
                w13_global_scale_host,
                w2_codes,
                w2_scales,
                w2_gscales,
                w2_global_scale_host,
                layout,
                vec4_interleaved,
                qpn_w13_codes,
                qpn_w13_scales,
                qpn_w2_codes,
                qpn_w2_scales,
                rw_packed,
                sw_packed,
            } => self.run_moe_nvfp4(
                sess,
                p2p_ll,
                moe,
                mlp_in_ptr,
                rs_out_dst,
                *w13_codes,
                *w13_scales,
                *w13_gscales,
                *w13_global_scale_host,
                *w2_codes,
                *w2_scales,
                *w2_gscales,
                *w2_global_scale_host,
                *layout,
                *vec4_interleaved,
                qpn_w13_codes.as_ref(),
                qpn_w13_scales.as_ref(),
                qpn_w2_codes.as_ref(),
                qpn_w2_scales.as_ref(),
                rw_packed.as_ref(),
                sw_packed.as_ref(),
                next_after_mlp_hc,
                num_tokens,
                max_q_len,
                ws_ptr,
                ws_bytes,
                stream,
            ),
            MoeExpertFormat::Dense {
                w13_weight,
                w2_weight,
                weight_dtype,
            } => {
                self.run_moe_router_topk(
                    sess, &moe.gate, mlp_in_ptr, num_tokens, ws_ptr, ws_bytes, stream,
                )?;
                let experts = if *weight_dtype == OnecatDtype::ONECAT_DTYPE_BF16 {
                    MoeExperts::Bf16 {
                        w13_weight: *w13_weight,
                        w2_weight: *w2_weight,
                        num_experts: sh.num_experts,
                        hidden_size: sh.hidden_size,
                        inter_size: sh.moe_inter_local,
                    }
                } else {
                    MoeExperts::Fp16 {
                        w13_weight: *w13_weight,
                        w2_weight: *w2_weight,
                        num_experts: sh.num_experts,
                        hidden_size: sh.hidden_size,
                        inter_size: sh.moe_inter_local,
                    }
                };
                experts.forward(
                    sess,
                    &MoeForwardArgs {
                        hidden_states: mlp_in_ptr,
                        expert_ids: DevicePtr::from_buf(&sc.d_expert_ids),
                        expert_weights: DevicePtr::from_buf(&sc.d_expert_weights),
                        output: DeviceMutPtr::from_buf(&sc.d_moe_out),
                        workspace: ws_ptr,
                        workspace_bytes: ws_bytes,
                        num_tokens,
                        top_k: sh.top_k,
                        ..Default::default()
                    },
                    stream,
                )?;
                let out_in_moe = self.combine_shared_expert_with_moe_out(
                    sess, moe, mlp_in_ptr, num_tokens, ws_ptr, ws_bytes, stream,
                )?;
                Ok((out_in_moe, false, false))
            }
            MoeExpertFormat::Wna16 {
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
                self.run_moe_router_topk(
                    sess, &moe.gate, mlp_in_ptr, num_tokens, ws_ptr, ws_bytes, stream,
                )?;
                let experts = MoeExperts::Wna16 {
                    w13_qweight: *w13_qweight,
                    w13_scales: *w13_scales,
                    w13_qzeros: *w13_qzeros,
                    w2_qweight: *w2_qweight,
                    w2_scales: *w2_scales,
                    w2_qzeros: *w2_qzeros,
                    bits: *bits,
                    group_size: *group_size,
                    has_zero_point: *has_zero_point,
                    zeros_are_fp16: *zeros_are_fp16,
                    layout: *layout,
                    num_experts: sh.num_experts,
                    hidden_size: sh.hidden_size,
                    inter_size: sh.moe_inter_local,
                };
                experts.forward(
                    sess,
                    &MoeForwardArgs {
                        hidden_states: mlp_in_ptr,
                        expert_ids: DevicePtr::from_buf(&sc.d_expert_ids),
                        expert_weights: DevicePtr::from_buf(&sc.d_expert_weights),
                        output: DeviceMutPtr::from_buf(&sc.d_moe_out),
                        workspace: ws_ptr,
                        workspace_bytes: ws_bytes,
                        num_tokens,
                        top_k: sh.top_k,
                        ..Default::default()
                    },
                    stream,
                )?;
                let out_in_moe = self.combine_shared_expert_with_moe_out(
                    sess, moe, mlp_in_ptr, num_tokens, ws_ptr, ws_bytes, stream,
                )?;
                Ok((out_in_moe, false, false))
            }
            MoeExpertFormat::GgufNative {
                w13_weight,
                w2_weight,
                w13_type,
                w2_type,
            } => {
                self.run_moe_router_topk(
                    sess, &moe.gate, mlp_in_ptr, num_tokens, ws_ptr, ws_bytes, stream,
                )?;
                let experts = MoeExperts::GgufNative {
                    w13_weight: *w13_weight,
                    w2_weight: *w2_weight,
                    w13_type: *w13_type,
                    w2_type: *w2_type,
                    num_experts: sh.num_experts,
                    hidden_size: sh.hidden_size,
                    inter_size: sh.moe_inter_local,
                };
                experts.forward(
                    sess,
                    &MoeForwardArgs {
                        hidden_states: mlp_in_ptr,
                        expert_ids: DevicePtr::from_buf(&sc.d_expert_ids),
                        expert_weights: DevicePtr::from_buf(&sc.d_expert_weights),
                        output: DeviceMutPtr::from_buf(&sc.d_moe_out),
                        workspace: ws_ptr,
                        workspace_bytes: ws_bytes,
                        num_tokens,
                        top_k: sh.top_k,
                        ..Default::default()
                    },
                    stream,
                )?;
                let out_in_moe = self.combine_shared_expert_with_moe_out(
                    sess, moe, mlp_in_ptr, num_tokens, ws_ptr, ws_bytes, stream,
                )?;
                Ok((out_in_moe, false, false))
            }
        }
    }

    /// Executes one layer's Dense MLP or polymorphic MoE + shared expert,
    /// followed by post-MLP AllReduce / 1-hop TP4 HCX / SP-TP4 HC combine.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_mlp_and_post_combine(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        p2p_ll: Option<&P2pLlHandle>,
        hc_peer: Option<&HcPeerPool>,
        layer_idx: usize,
        num_layers: usize,
        mlp: &MoeOrDenseMlp,
        mlp_in_ptr: DevicePtr,
        next_after_mlp_hc: Option<&HcWeights>,
        next_tap_idx: Option<usize>,
        next_blk_dst: DeviceMutPtr,
        sp_hc_active: bool,
        sp_hc_graph_safe: bool,
        sp_row_start: usize,
        sp_my_rows: i32,
        sp_lt: usize,
        num_tokens: i32,
        max_q_len: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<PostMlpHcState> {
        let sh = self.shared;
        let sc = self.scratch;
        let can_hcx_after_mlp = sh.use_hc
            && !sp_hc_active
            && (self.can_hc_1hop_tp4(p2p_ll, next_after_mlp_hc, num_tokens)
                || (p2p_ll.is_some()
                    && sh.tp_size == 4
                    && matches!(sh.hidden_size, 2048 | 2560)
                    && sh.hc_count == 4
                    && num_tokens > 0
                    && num_tokens <= 512
                    && next_after_mlp_hc.is_none()));
        let rs_out_dst =
            if sp_hc_active && !can_hcx_after_mlp && (!sp_hc_graph_safe || num_tokens % 4 == 0) {
                if let Some(peer) = hc_peer {
                    Some(peer.rs_slot_ptr()?)
                } else {
                    None
                }
            } else {
                None
            };
        let (out_in_moe_buf, moe_ar_prepushed, wrote_rs_ipc) = self.run_mlp_compute(
            sess,
            p2p_ll,
            mlp,
            mlp_in_ptr,
            rs_out_dst,
            next_after_mlp_hc,
            num_tokens,
            max_q_len,
            ws_ptr,
            ws_bytes,
            stream,
        )?;
        let src_ptr = if out_in_moe_buf {
            DevicePtr::from_buf(&sc.d_moe_out)
        } else {
            DevicePtr::from_buf(&sc.d_hidden)
        };

        if sh.use_hc {
            let hcx_mode = if out_in_moe_buf && moe_ar_prepushed {
                3
            } else {
                0
            };
            if !sp_hc_active
                && self.try_hc_1hop_tp4_ex_dst(
                    p2p_ll,
                    src_ptr,
                    DevicePtr::null(),
                    DevicePtr::null(),
                    hcx_mode,
                    next_after_mlp_hc,
                    next_blk_dst,
                    num_tokens,
                    stream,
                )?
            {
                return Ok(PostMlpHcState {
                    hc_mix_done: true,
                    hc_norm_done: false,
                    hc_inj_done: false,
                    hc_mix_in_tap: next_tap_idx,
                });
            }
            if !sp_hc_active
                && out_in_moe_buf
                && let Some(handle) = p2p_ll
                && sh.tp_size == 4
                && matches!(sh.hidden_size, 2048 | 2560)
                && sh.hc_count == 4
                && num_tokens > 0
                && num_tokens <= 512
                && next_after_mlp_hc.is_none()
            {
                ops_hc::hc_1hop_ar_combine(
                    &OnecatHc1HopDesc {
                        p2p_ll_handle: handle.raw(),
                        partial: sc.d_moe_out.as_ptr(),
                        res_in: sc.d_hyper.as_ptr(),
                        inj_in: sc.d_hc_inj.as_ptr(),
                        res_out: sc.d_hyper.as_mut_ptr(),
                        num_tokens,
                        hidden_size: sh.hidden_size,
                        hc_count: sh.hc_count,
                        prepushed: moe_ar_prepushed && num_tokens <= 64,
                        ..Default::default()
                    },
                    stream,
                )?;
                return Ok(PostMlpHcState {
                    hc_mix_done: false,
                    hc_norm_done: false,
                    hc_inj_done: false,
                    hc_mix_in_tap: None,
                });
            }
            let (nd, id) = if sp_hc_active {
                self.all_reduce_and_hc_combine_sp_tp4(
                    require_comm(comm, "TP4 SP-HC")?,
                    hc_peer,
                    src_ptr,
                    wrote_rs_ipc,
                    next_after_mlp_hc,
                    num_tokens,
                    sp_row_start,
                    sp_my_rows,
                    sp_lt,
                    stream,
                )?
            } else {
                self.all_reduce_and_hc_combine_from(
                    comm,
                    src_ptr,
                    next_after_mlp_hc,
                    num_tokens,
                    stream,
                )?
            };
            Ok(PostMlpHcState {
                hc_mix_done: false,
                hc_norm_done: nd,
                hc_inj_done: id,
                hc_mix_in_tap: None,
            })
        } else {
            if out_in_moe_buf {
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf(&sc.d_hidden),
                    DevicePtr::from_buf(&sc.d_moe_out),
                    (num_tokens as usize) * (sh.hidden_size as usize) * 2,
                    stream,
                )?;
            }
            let next_norm = if layer_idx + 1 < num_layers {
                sh.layers[layer_idx + 1].input_layernorm
            } else {
                sh.final_norm
            };
            self.all_reduce_add_rms_norm(comm, next_norm, num_tokens, stream)?;
            Ok(PostMlpHcState {
                hc_mix_done: false,
                hc_norm_done: false,
                hc_inj_done: false,
                hc_mix_in_tap: None,
            })
        }
    }
}
