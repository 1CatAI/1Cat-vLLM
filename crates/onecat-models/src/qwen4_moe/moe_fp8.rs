// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Qwen4-MoE / Flash-Next Single-Pass Skinny FP8 & NVFP4 MoE paths (safe Rust).
// Eliminates all 2x64 double-read chunking via unified `blocks::moe_dispatch::skinny` (M = 1..=512).

use std::ptr;

use anyhow::Result;
use onecat_ops::moe as ops_moe;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatMoeFusedDesc, OnecatMoeNvfp4GroupedDesc,
    OnecatMoeSkinnyPrefillDesc, OnecatQuantLayout, OnecatStream, P2pLlHandle, Session,
};

use crate::LinearWeight;
use crate::blocks::moe_dispatch::{
    SkinnyMoeCommonArgs, SkinnyMoeFp8Weights, SkinnyMoeNvfp4Weights, run_skinny_fp8_single_pass,
    run_skinny_nvfp4_single_pass,
};

use super::shared::{Qwen4ExecView, qwen4_allow_skinny_single_pass_moe};
use super::types::{HcWeights, MoeExpertsWeights};

impl Qwen4ExecView<'_> {
    #[inline]
    fn resolve_skinny_router_shared_ptrs(
        &self,
        moe: &MoeExpertsWeights,
        rw_packed: Option<&DeviceBuffer>,
        sw_packed: Option<&DeviceBuffer>,
    ) -> Option<(DevicePtr, DevicePtr, DevicePtr, DevicePtr)> {
        let sh = self.shared;
        let (
            Some(LinearWeight::Fp16 {
                weight: sh_down_w, ..
            }),
            Some(LinearWeight::Fp16 {
                weight: sh_gate_w, ..
            }),
        ) = (moe.shared_down.as_ref(), moe.shared_gate.as_ref())
        else {
            return None;
        };
        if let (Some(rw_buf), Some(sw_buf)) = (rw_packed, sw_packed) {
            return Some((
                DevicePtr::from_buf(rw_buf),
                DevicePtr::from_buf(sw_buf),
                *sh_down_w,
                *sh_gate_w,
            ));
        }
        // Generalized non-flagship shapes (e.g. Flash-Next H=2560, I=160, E=512, K=10):
        // pass raw FP16 router & shared_gate_up directly to the generic router/shared_up path.
        // Never feed raw weights into flagship packed-weight shapes (H=2048, E=256, K=8,
        // shared_inter in {128, 256, 512}).
        let is_flagship_router = sh.hidden_size == 2048
            && sh.num_experts == 256
            && sh.top_k == 8
            && matches!(sh.shared_inter_local, 128 | 256 | 512);
        if sh.norm_topk_prob
            && !is_flagship_router
            && let (
                LinearWeight::Fp16 { weight: rw_raw, .. },
                Some(LinearWeight::Fp16 { weight: sw_raw, .. }),
            ) = (&moe.gate, moe.shared_gate_up.as_ref())
            && sh.hidden_size % 128 == 0
            && sh.moe_inter_local % 32 == 0
            && sh.shared_inter_local % 32 == 0
            && sh.num_experts <= 512
            && sh.top_k <= 10
        {
            return Some((*rw_raw, *sw_raw, *sh_down_w, *sh_gate_w));
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn build_skinny_common_args(
        &self,
        p2p_ll: Option<&P2pLlHandle>,
        mlp_in_ptr: DevicePtr,
        rw_ptr: DevicePtr,
        sw_ptr: DevicePtr,
        sh_down_w: DevicePtr,
        sh_gate_w: DevicePtr,
        rs_out_dst: Option<DeviceMutPtr>,
        next_after_mlp_hc: Option<&HcWeights>,
        allow_wide_inter_hcx: bool,
        num_tokens: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
    ) -> (SkinnyMoeCommonArgs, bool, bool) {
        let sh = self.shared;
        let sc = self.scratch;
        let inter_ok = if allow_wide_inter_hcx {
            matches!(sh.moe_inter_local, 128 | 256 | 512)
        } else {
            sh.moe_inter_local == 128
        };
        let is_flagship_w2 = (sh.hidden_size == 2048 && sh.top_k == 8 && inter_ok)
            || (!allow_wide_inter_hcx
                && sh.hidden_size == 2560
                && sh.top_k == 10
                && sh.moe_inter_local == 160);
        let can_ar_combine_1hop = sh.use_hc
            && p2p_ll.is_some()
            && sh.tp_size == 4
            && matches!(sh.hidden_size, 2048 | 2560)
            && sh.hc_count == 4
            && num_tokens <= 64
            && next_after_mlp_hc.is_none();
        let direct_hcx_push = is_flagship_w2
            && num_tokens <= 64
            && rs_out_dst.is_none()
            && ((sh.use_hc && self.can_hc_1hop_tp4(p2p_ll, next_after_mlp_hc, num_tokens))
                || can_ar_combine_1hop);
        let p2p_ptr = if direct_hcx_push && let Some(handle) = p2p_ll {
            handle.raw()
        } else {
            ptr::null_mut()
        };
        let prepushed = !p2p_ptr.is_null();
        let wrote_rs_ipc = !prepushed && rs_out_dst.is_some();
        let out_dst = if prepushed {
            DeviceMutPtr::from_buf(&sc.d_moe_out)
        } else {
            rs_out_dst.unwrap_or_else(|| DeviceMutPtr::from_buf(&sc.d_moe_out))
        };
        let args = SkinnyMoeCommonArgs {
            x: mlp_in_ptr,
            rw_packed: rw_ptr,
            sw_packed: sw_ptr,
            router_logits: DeviceMutPtr::from_buf(&sc.d_router_logits),
            shared_act: DeviceMutPtr::from_buf(&sc.d_mlp_mid),
            shared_down_w: sh_down_w,
            shared_gate_w: sh_gate_w,
            expert_weights: DeviceMutPtr::from_buf(&sc.d_expert_weights),
            perm: DeviceMutPtr::from_buf(&sc.d_moe_perm),
            gids: DeviceMutPtr::from_buf(&sc.d_moe_gids),
            goff: DeviceMutPtr::from_buf(&sc.d_moe_goff),
            inter_slots: DeviceMutPtr::from_buf(&sc.d_moe_inter_slots),
            output: out_dst,
            workspace: ws_ptr,
            workspace_bytes: ws_bytes,
            p2p_ll_handle: p2p_ptr,
            num_tokens,
            num_experts: sh.num_experts,
            hidden_size: sh.hidden_size,
            inter_size: sh.moe_inter_local,
            shared_inter: sh.shared_inter_local,
            top_k: sh.top_k,
            swiglu_limit: 0.0,
        };
        (args, prepushed, wrote_rs_ipc)
    }

    /// Executes FP8 block-quantized MoE: unified single-pass QPN8 skinny (`M = 1..=512`,
    /// zero 2x64 double-read, DirectHcxPush for `M <= 64`, direct RS-IPC for SP-HC),
    /// QPN8 zero-atomic prefill (`M > 512`), block128 prefill, and generic fused FP8 fallback.
    /// Returns `(out_in_moe_buf, moe_ar_prepushed, wrote_rs_ipc)`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_moe_fp8_block(
        &self,
        sess: &Session,
        p2p_ll: Option<&P2pLlHandle>,
        moe: &MoeExpertsWeights,
        mlp_in_ptr: DevicePtr,
        rs_out_dst: Option<DeviceMutPtr>,
        w13_codes: DevicePtr,
        w13_scales: DevicePtr,
        w2_codes: DevicePtr,
        w2_scales: DevicePtr,
        layout: OnecatQuantLayout,
        block_n: i32,
        block_k: i32,
        qpn8_prepacked: bool,
        w13_scales_f16: Option<&DeviceBuffer>,
        w2_scales_f16: Option<&DeviceBuffer>,
        rw_packed: Option<&DeviceBuffer>,
        sw_packed: Option<&DeviceBuffer>,
        next_after_mlp_hc: Option<&HcWeights>,
        num_tokens: i32,
        max_q_len: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<(bool, bool, bool)> {
        let sh = self.shared;
        let sc = self.scratch;
        if qpn8_prepacked
            && qwen4_allow_skinny_single_pass_moe(
                self.allow_global_bss_decode_kernels(),
                num_tokens,
                self.path_q(max_q_len),
            )
            && let (Some(w13_buf), Some(w2_buf), Some((rw_ptr, sw_ptr, sh_down_w, sh_gate_w))) = (
                w13_scales_f16,
                w2_scales_f16,
                self.resolve_skinny_router_shared_ptrs(moe, rw_packed, sw_packed),
            )
        {
            let (args, prepushed, wrote_rs_ipc) = self.build_skinny_common_args(
                p2p_ll,
                mlp_in_ptr,
                rw_ptr,
                sw_ptr,
                sh_down_w,
                sh_gate_w,
                rs_out_dst,
                next_after_mlp_hc,
                true,
                num_tokens,
                ws_ptr,
                ws_bytes,
            );
            let weights = SkinnyMoeFp8Weights {
                w13_qcodes: w13_codes,
                w13_scales_f16: DevicePtr::from_buf(w13_buf),
                w2_qcodes: w2_codes,
                w2_scales_f16: DevicePtr::from_buf(w2_buf),
            };
            run_skinny_fp8_single_pass(&weights, &args, prepushed, stream)?;
            return Ok((true, prepushed, wrote_rs_ipc));
        }

        if qpn8_prepacked && let (Some(w13_buf), Some(w2_buf)) = (w13_scales_f16, w2_scales_f16) {
            self.run_moe_router_topk(
                sess, &moe.gate, mlp_in_ptr, num_tokens, ws_ptr, ws_bytes, stream,
            )?;
            let (sh_out_ptr, sh_gate_ptr) = self.compute_shared_expert(
                sess, moe, mlp_in_ptr, num_tokens, ws_ptr, ws_bytes, stream,
            )?;
            let out_dst = rs_out_dst.unwrap_or_else(|| DeviceMutPtr::from_buf(&sc.d_moe_out));
            ops_moe::moe_skinny_fp8_prefill(
                &OnecatMoeSkinnyPrefillDesc {
                    x: mlp_in_ptr.as_ptr(),
                    w13_qcodes: w13_codes.as_ptr(),
                    w13_scales_f16: w13_buf.as_ptr(),
                    w2_qcodes: w2_codes.as_ptr(),
                    w2_scales_f16: w2_buf.as_ptr(),
                    topk_ids: DevicePtr::from_buf(&sc.d_expert_ids).as_typed_ptr::<i32>(),
                    topk_weights: DevicePtr::from_buf(&sc.d_expert_weights).as_typed_ptr::<f32>(),
                    shared_out: sh_out_ptr.as_ptr(),
                    shared_gate_logits: sh_gate_ptr.as_ptr(),
                    output: out_dst.as_mut_ptr(),
                    workspace: ws_ptr.as_mut_ptr(),
                    workspace_bytes: ws_bytes,
                    num_tokens,
                    num_experts: sh.num_experts,
                    top_k: sh.top_k,
                    hidden_size: sh.hidden_size,
                    inter_size: sh.moe_inter_local,
                    swiglu_limit: 0.0,
                },
                stream,
            )?;
            return Ok((true, false, rs_out_dst.is_some()));
        }

        // Generic FP8 block path (covers arbitrary non-QPN8 block sizes)
        self.run_moe_router_topk(
            sess, &moe.gate, mlp_in_ptr, num_tokens, ws_ptr, ws_bytes, stream,
        )?;
        let moe_desc = OnecatMoeFusedDesc {
            hidden_states: mlp_in_ptr.as_ptr(),
            w13_codes: w13_codes.as_ptr(),
            w13_scales: w13_scales.as_ptr(),
            w2_codes: w2_codes.as_ptr(),
            w2_scales: w2_scales.as_ptr(),
            expert_ids: DevicePtr::from_buf(&sc.d_expert_ids).as_typed_ptr::<i32>(),
            expert_weights: DevicePtr::from_buf(&sc.d_expert_weights).as_typed_ptr::<f32>(),
            output: sc.d_moe_out.as_mut_ptr(),
            workspace: ws_ptr.as_mut_ptr(),
            workspace_bytes: ws_bytes,
            num_tokens,
            num_experts: sh.num_experts,
            top_k: sh.top_k,
            hidden_size: sh.hidden_size,
            intermediate_size: sh.moe_inter_local,
            swiglu_limit: 0.0,
            layout,
            block_n,
            block_k,
            ..Default::default()
        };
        if num_tokens > 16
            && layout == OnecatQuantLayout::ONECAT_LAYOUT_FP8_BLOCK32
            && block_n == 128
            && block_k == 128
            && sh.hidden_size % 128 == 0
            && sh.moe_inter_local % 128 == 0
        {
            ops_moe::moe_fp8_block128_prefill(sess, &moe_desc, stream)?;
        } else {
            ops_moe::moe_fused_forward(sess, &moe_desc, stream)?;
        }
        let out_in_moe = self.combine_shared_expert_with_moe_out(
            sess, moe, mlp_in_ptr, num_tokens, ws_ptr, ws_bytes, stream,
        )?;
        Ok((out_in_moe, false, false))
    }

    /// Executes native NVFP4 MoE: unified single-pass skinny (`M = 1..=512`, zero 2x64 double-read,
    /// DirectHcxPush for `M <= 64`, direct RS-IPC for SP-HC) with prepacked QPN2/VEC4 weights,
    /// and grouped/prefill HMMA884 (`M > 512` or raw layout) otherwise.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_moe_nvfp4(
        &self,
        sess: &Session,
        p2p_ll: Option<&P2pLlHandle>,
        moe: &MoeExpertsWeights,
        mlp_in_ptr: DevicePtr,
        rs_out_dst: Option<DeviceMutPtr>,
        w13_codes: DevicePtr,
        w13_scales: DevicePtr,
        w13_gscales: DevicePtr,
        w13_global_scale_host: f32,
        w2_codes: DevicePtr,
        w2_scales: DevicePtr,
        w2_gscales: DevicePtr,
        w2_global_scale_host: f32,
        layout: OnecatQuantLayout,
        vec4_interleaved: bool,
        qpn_w13_codes: Option<&DeviceBuffer>,
        qpn_w13_scales: Option<&DeviceBuffer>,
        qpn_w2_codes: Option<&DeviceBuffer>,
        qpn_w2_scales: Option<&DeviceBuffer>,
        rw_packed: Option<&DeviceBuffer>,
        sw_packed: Option<&DeviceBuffer>,
        next_after_mlp_hc: Option<&HcWeights>,
        num_tokens: i32,
        max_q_len: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<(bool, bool, bool)> {
        let sh = self.shared;
        let sc = self.scratch;
        let (eff_w13_c, eff_w13_s, eff_w2_c, eff_w2_s, eff_layout) =
            if let (Some(qc13), Some(qs13), Some(qc2), Some(qs2)) =
                (qpn_w13_codes, qpn_w13_scales, qpn_w2_codes, qpn_w2_scales)
            {
                (
                    DevicePtr::from_buf(qc13),
                    DevicePtr::from_buf(qs13),
                    DevicePtr::from_buf(qc2),
                    DevicePtr::from_buf(qs2),
                    OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2,
                )
            } else {
                (w13_codes, w13_scales, w2_codes, w2_scales, layout)
            };

        if eff_layout == OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2
            && qwen4_allow_skinny_single_pass_moe(
                self.allow_global_bss_decode_kernels(),
                num_tokens,
                self.path_q(max_q_len),
            )
            && let Some((rw_ptr, sw_ptr, sh_down_w, sh_gate_w)) =
                self.resolve_skinny_router_shared_ptrs(moe, rw_packed, sw_packed)
        {
            let (args, prepushed, wrote_rs_ipc) = self.build_skinny_common_args(
                p2p_ll,
                mlp_in_ptr,
                rw_ptr,
                sw_ptr,
                sh_down_w,
                sh_gate_w,
                rs_out_dst,
                next_after_mlp_hc,
                false,
                num_tokens,
                ws_ptr,
                ws_bytes,
            );
            let weights = SkinnyMoeNvfp4Weights {
                w13_qcodes: eff_w13_c,
                w13_qscales: eff_w13_s,
                w13_gscales,
                w13_global_scale_host,
                w2_qcodes: eff_w2_c,
                w2_qscales: eff_w2_s,
                w2_gscales,
                w2_global_scale_host,
                vec4_interleaved,
            };
            run_skinny_nvfp4_single_pass(&weights, &args, prepushed, stream)?;
            return Ok((true, prepushed, wrote_rs_ipc));
        }

        self.run_moe_router_topk(
            sess, &moe.gate, mlp_in_ptr, num_tokens, ws_ptr, ws_bytes, stream,
        )?;
        let (sh_out_ptr, sh_gate_ptr) = self
            .compute_shared_expert(sess, moe, mlp_in_ptr, num_tokens, ws_ptr, ws_bytes, stream)?;
        let out_dst = rs_out_dst.unwrap_or_else(|| DeviceMutPtr::from_buf(&sc.d_moe_out));
        ops_moe::moe_nvfp4_grouped_forward(
            sess,
            &OnecatMoeNvfp4GroupedDesc {
                hidden_states: mlp_in_ptr.as_ptr(),
                w13_codes: eff_w13_c.as_ptr(),
                w13_scales: eff_w13_s.as_ptr(),
                w13_gscales: w13_gscales.as_typed_ptr::<f32>(),
                w13_global_scale_host,
                w2_codes: eff_w2_c.as_ptr(),
                w2_scales: eff_w2_s.as_ptr(),
                w2_gscales: w2_gscales.as_typed_ptr::<f32>(),
                w2_global_scale_host,
                expert_ids: DevicePtr::from_buf(&sc.d_expert_ids).as_typed_ptr::<i32>(),
                expert_weights: DevicePtr::from_buf(&sc.d_expert_weights).as_typed_ptr::<f32>(),
                shared_out: sh_out_ptr.as_ptr(),
                shared_gate_logits: sh_gate_ptr.as_ptr(),
                output: out_dst.as_mut_ptr(),
                workspace: ws_ptr.as_mut_ptr(),
                workspace_bytes: ws_bytes,
                num_tokens,
                num_experts: sh.num_experts,
                top_k: sh.top_k,
                hidden_size: sh.hidden_size,
                intermediate_size: sh.moe_inter_local,
                swiglu_limit: 0.0,
                layout: eff_layout,
                vec4_interleaved,
                ..Default::default()
            },
            stream,
        )?;
        Ok((true, false, rs_out_dst.is_some()))
    }
}
