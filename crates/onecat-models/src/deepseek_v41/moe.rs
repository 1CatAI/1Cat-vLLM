// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 FP32 mHC transitions & async-overlapped Shared+Routed MXFP4 MoE.

use std::ptr;

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::mhc as ops_mhc;
use onecat_ops::moe as ops_moe;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatGemmFp16Desc, OnecatHcMixesDesc,
    OnecatHcTransitionDesc, OnecatMoeFusedDesc, OnecatMoeMxfp4ForwardDesc, OnecatMoeRouterDesc,
    OnecatMoeRouterSqrtSpDesc, OnecatStream, Session,
};

use crate::blocks::require_comm;

use super::DeepseekV41Rank;
use super::types::{
    DSV41_HC_EPS, DSV41_HC_SINKHORN_ITERS, DSV41_RMS_EPS, DSV41_ROUTED_SCALING_FACTOR,
    DSV41_SWIGLU_LIMIT, MhcWeights, MoeWeights, is_qpn8_direct, linear_forward_fast,
};

impl DeepseekV41Rank {
    pub(super) fn run_mhc_mixes(
        &self,
        hc: &MhcWeights,
        out_pre: DeviceMutPtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        ops_mhc::hc_mixes_split80_fp32(
            &OnecatHcMixesDesc {
                hidden_fp32: DevicePtr::from_buf(&self.d_hidden_fp32).as_typed_ptr::<f32>(),
                fn_weight_fp16: hc.fn_weight.as_ptr(),
                scale_fp32: hc.scale.as_typed_ptr::<f32>(),
                base_fp32: hc.base.as_typed_ptr::<f32>(),
                out_pre_fp32: out_pre.as_typed_mut_ptr::<f32>(),
                out_post_fp32: DeviceMutPtr::from_buf(&self.d_post_fp32).as_typed_mut_ptr::<f32>(),
                out_comb_fp32: DeviceMutPtr::from_buf(&self.d_comb_fp32).as_typed_mut_ptr::<f32>(),
                ws_mixes_fp32: DeviceMutPtr::from_buf(&self.d_hc_mixes_ws)
                    .as_typed_mut_ptr::<f32>(),
                num_tokens,
                hidden_size: self.hidden_size,
                norm_eps: DSV41_RMS_EPS,
                hc_eps: DSV41_HC_EPS,
                sinkhorn_iters: DSV41_HC_SINKHORN_ITERS,
            },
            stream,
        )
    }

    #[inline]
    pub(super) fn can_fuse_ll_ar_mhc(&self, comm: Option<&Comm>, num_tokens: i32) -> bool {
        self.tp_size > 1
            && self.hidden_size == 5120
            && (1..=64).contains(&num_tokens)
            && comm
                .is_some_and(|c| c.has_nvlink_p2p() && (c.world_size() == 2 || c.world_size() == 4))
    }

    /// Fused mHC transition: optionally performs 1-RTT NVLink LL AllReduce on `prev_block_out`
    /// when `fuse_ar_comm` is `Some`, expands into 4-stream `d_hidden_fp32`, collapses with
    /// `collapse_pre` + `collapse_norm_w` -> `d_block_in`, and computes next block's
    /// `(out_pre, d_post_fp32, d_comb_fp32)` mixes in one kernel pass.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_mhc_transition(
        &self,
        fuse_ar_comm: Option<&Comm>,
        prev_block_out: DevicePtr,
        collapse_pre: DevicePtr,
        collapse_norm_w: DevicePtr,
        next_hc: &MhcWeights,
        out_pre: DeviceMutPtr,
        num_tokens: i32,
        prev_block_out_fp32: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let desc = OnecatHcTransitionDesc {
            prev_block_out: prev_block_out.as_ptr(),
            hidden_inout_fp32: DeviceMutPtr::from_buf(&self.d_hidden_fp32)
                .as_typed_mut_ptr::<f32>(),
            prev_post_fp32: DevicePtr::from_buf(&self.d_post_fp32).as_typed_ptr::<f32>(),
            prev_comb_fp32: DevicePtr::from_buf(&self.d_comb_fp32).as_typed_ptr::<f32>(),
            collapse_pre_fp32: collapse_pre.as_typed_ptr::<f32>(),
            collapse_norm_w_fp16: collapse_norm_w.as_ptr(),
            collapse_out_fp16: self.d_block_in.as_mut_ptr(),
            collapse_cbuf_fp32: DeviceMutPtr::from_buf(&self.d_moe_out_fp32)
                .as_typed_mut_ptr::<f32>(),
            collapse_inv_rms_fp32: DeviceMutPtr::from_buf(&self.d_hc_mixes_ws)
                .as_typed_mut_ptr::<f32>(),
            next_fn_weight_fp16: next_hc.fn_weight.as_ptr(),
            next_scale_fp32: next_hc.scale.as_typed_ptr::<f32>(),
            next_base_fp32: next_hc.base.as_typed_ptr::<f32>(),
            out_pre_fp32: out_pre.as_typed_mut_ptr::<f32>(),
            out_post_fp32: DeviceMutPtr::from_buf(&self.d_post_fp32).as_typed_mut_ptr::<f32>(),
            out_comb_fp32: DeviceMutPtr::from_buf(&self.d_comb_fp32).as_typed_mut_ptr::<f32>(),
            ws_mixes_fp32: DeviceMutPtr::from_buf_offset(
                &self.d_hc_mixes_ws,
                self.step_io.max_step_tokens * 4,
            )
            .as_typed_mut_ptr::<f32>(),
            num_tokens,
            hidden_size: self.hidden_size,
            prev_block_out_fp32,
            norm_eps: DSV41_RMS_EPS,
            hc_eps: DSV41_HC_EPS,
            sinkhorn_iters: DSV41_HC_SINKHORN_ITERS,
        };
        if let Some(c) = fuse_ar_comm {
            ops_mhc::comm_ll_ar_mhc_transition_fp32(c, &desc, stream)
        } else {
            ops_mhc::hc_transition_fp32(&desc, stream)
        }
    }

    /// Runs Shared FP8 Expert (asynchronously overlapped on `shared_stream` for ALL `num_tokens >= 1`
    /// using strictly disjoint scratch buffers `d_shared_gate_up`/`d_shared_mid`/`d_shared_out_fp16`/
    /// `d_shared_workspace` with CUDA-Graph-capturable fork/join events) + Router + Volta QPN MXFP4
    /// Routed MoE + optional TP4 FP32 AllReduce (skipped when fused into next mHC transition).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_moe_block(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        moe: &MoeWeights,
        num_experts: i32,
        top_k: i32,
        num_tokens: i32,
        hidden_elems: usize,
        skip_output_ar: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let ws_ptr = DeviceMutPtr::from_buf(&self.d_workspace);
        let ws_bytes = self.d_workspace.len();

        // P0-3: Overlap FP8 shared_experts on dedicated `shared_stream` ONLY when BOTH projections
        // execute via direct SM70 QPN8 HMMA884 (`M <= 64`, zero cuBLAS / zero workspace), matching
        // `mla_proj.rs`. Prefill (`M > 64`) or non-QPN8 weights use the shared `cublasHandle_t` /
        // `cublas_workspace` and larger dequant scratch, so they must run sequentially on `stream`
        // to avoid multi-stream cuBLAS races and 16 MiB `d_shared_workspace` overflow.
        let overlap_shared = num_tokens >= 1
            && is_qpn8_direct(&moe.shared_gate_up, num_tokens)
            && is_qpn8_direct(&moe.shared_down, num_tokens);
        let sh_stream = if overlap_shared {
            ops_mem::event_record(&self.ev_shared_start, stream)?;
            ops_mem::stream_wait_event(self.shared_stream.raw(), &self.ev_shared_start)?;
            self.shared_stream.raw()
        } else {
            stream
        };
        let sh_ws_ptr = if overlap_shared {
            DeviceMutPtr::from_buf(&self.d_shared_workspace)
        } else {
            ws_ptr
        };
        let sh_ws_bytes = if overlap_shared {
            self.d_shared_workspace.len()
        } else {
            ws_bytes
        };

        linear_forward_fast(
            &moe.shared_gate_up,
            sess,
            DevicePtr::from_buf(&self.d_block_in),
            DeviceMutPtr::from_buf(&self.d_shared_gate_up),
            num_tokens,
            sh_ws_ptr,
            sh_ws_bytes,
            sh_stream,
        )?;
        ops_norm::silu_and_mul_fp16(
            DevicePtr::from_buf(&self.d_shared_gate_up),
            DeviceMutPtr::from_buf(&self.d_shared_mid),
            num_tokens,
            self.shared_inter_local,
            DSV41_SWIGLU_LIMIT,
            sh_stream,
        )?;
        linear_forward_fast(
            &moe.shared_down,
            sess,
            DevicePtr::from_buf(&self.d_shared_mid),
            DeviceMutPtr::from_buf(&self.d_shared_out_fp16),
            num_tokens,
            sh_ws_ptr,
            sh_ws_bytes,
            sh_stream,
        )?;
        if overlap_shared {
            ops_mem::event_record(&self.ev_shared_done, sh_stream)?;
        }

        // Main stream: fused router GEMV+TopK (M<=64, covers all C=1..16 decode/verify batches
        // while keeping the 3.9 MiB router weight hot in V100's 6 MiB L2) or GEMM + 4-warp TopK.
        const V41_FUSED_ROUTER_MAX_TOKENS: i32 = 64;
        let is_fast_v41_router =
            (num_experts == 384 && top_k == 6) || (num_experts == 128 && top_k == 3);
        let router_pairs_bytes = (num_tokens as usize) * (num_experts as usize) * 8;
        let use_bias_vl = !self.step_image_runs.is_empty() && moe.gate_bias_vl.is_some();
        if !use_bias_vl
            && num_tokens <= V41_FUSED_ROUTER_MAX_TOKENS
            && is_fast_v41_router
            && (self.hidden_size & 255) == 0
            && router_pairs_bytes <= self.d_router_logits.len()
        {
            ops_moe::moe_router_gemv_topk_sqrtsoftplus_fp32(
                &OnecatMoeRouterSqrtSpDesc {
                    x_fp16: self.d_block_in.as_ptr(),
                    w_fp16: moe.gate_weight.as_ptr(),
                    bias_fp32: moe.gate_bias.as_typed_ptr::<f32>(),
                    ws_scores_fp32: DeviceMutPtr::from_buf(&self.d_router_logits)
                        .as_typed_mut_ptr::<f32>(),
                    out_ids: DeviceMutPtr::from_buf(&self.d_expert_ids).as_typed_mut_ptr::<i32>(),
                    out_weights: DeviceMutPtr::from_buf(&self.d_expert_weights)
                        .as_typed_mut_ptr::<f32>(),
                    num_tokens,
                    num_experts,
                    hidden_size: self.hidden_size,
                    top_k,
                    routed_scaling_factor: DSV41_ROUTED_SCALING_FACTOR,
                    norm_topk_prob: true,
                    ..Default::default()
                },
                stream,
            )?;
        } else {
            let gate_desc = OnecatGemmFp16Desc {
                a: self.d_block_in.as_ptr(),
                b: moe.gate_weight.as_ptr(),
                bias: ptr::null(),
                c: self.d_router_logits.as_mut_ptr(),
                m: num_tokens,
                n: num_experts,
                k: self.hidden_size,
                alpha: 1.0,
                beta: 0.0,
                out_fp32: true,
                accumulate_fp32: true,
            };
            ops_linear::gemm_fp16(sess, &gate_desc, stream)?;

            if use_bias_vl && let Some(bias_vl) = moe.gate_bias_vl {
                for &(run_start, run_len, is_img) in &self.step_image_runs {
                    if run_len <= 0 || run_start >= num_tokens {
                        continue;
                    }
                    let eff_len = run_len.min(num_tokens - run_start);
                    let rs = run_start as usize;
                    ops_moe::moe_router_topk_sqrtsoftplus_fp32(
                        &OnecatMoeRouterSqrtSpDesc {
                            logits_fp32: DevicePtr::from_buf_offset(
                                &self.d_router_logits,
                                rs * (num_experts as usize) * 4,
                            )
                            .as_typed_ptr::<f32>(),
                            bias_fp32: if is_img { bias_vl } else { moe.gate_bias }
                                .as_typed_ptr::<f32>(),
                            out_ids: DeviceMutPtr::from_buf_offset(
                                &self.d_expert_ids,
                                rs * (top_k as usize) * 4,
                            )
                            .as_typed_mut_ptr::<i32>(),
                            out_weights: DeviceMutPtr::from_buf_offset(
                                &self.d_expert_weights,
                                rs * (top_k as usize) * 4,
                            )
                            .as_typed_mut_ptr::<f32>(),
                            num_tokens: eff_len,
                            num_experts,
                            top_k,
                            routed_scaling_factor: DSV41_ROUTED_SCALING_FACTOR,
                            norm_topk_prob: true,
                            ..Default::default()
                        },
                        stream,
                    )?;
                }
            } else if is_fast_v41_router {
                ops_moe::moe_router_topk_sqrtsoftplus_fp32(
                    &OnecatMoeRouterSqrtSpDesc {
                        logits_fp32: DevicePtr::from_buf(&self.d_router_logits)
                            .as_typed_ptr::<f32>(),
                        bias_fp32: moe.gate_bias.as_typed_ptr::<f32>(),
                        out_ids: DeviceMutPtr::from_buf(&self.d_expert_ids)
                            .as_typed_mut_ptr::<i32>(),
                        out_weights: DeviceMutPtr::from_buf(&self.d_expert_weights)
                            .as_typed_mut_ptr::<f32>(),
                        num_tokens,
                        num_experts,
                        top_k,
                        routed_scaling_factor: DSV41_ROUTED_SCALING_FACTOR,
                        norm_topk_prob: true,
                        ..Default::default()
                    },
                    stream,
                )?;
            } else {
                let router_desc = OnecatMoeRouterDesc {
                    logits: self.d_router_logits.as_ptr(),
                    e_score_bias: moe.gate_bias.as_ptr(),
                    out_expert_ids: self.d_expert_ids.as_mut_ptr() as *mut i32,
                    out_expert_weights: self.d_expert_weights.as_mut_ptr() as *mut f32,
                    num_tokens,
                    num_experts,
                    top_k,
                    scoring_func: 2, // DeepSeek-V4.1 sqrtsoftplus
                    norm_topk_prob: true,
                    routed_scaling_factor: DSV41_ROUTED_SCALING_FACTOR,
                    logits_fp32: true,
                };
                ops_moe::moe_router_topk(&router_desc, stream)?;
            }
        }

        if moe.qpn_prepacked {
            let mxfp4_desc = OnecatMoeMxfp4ForwardDesc {
                hidden_states: self.d_block_in.as_ptr(),
                w13_qcodes: moe.w13_codes.as_ptr(),
                w13_qscales: moe.w13_scales.as_ptr(),
                w13_gscales: DevicePtr::from_buf(&moe.w13_gscales).as_typed_ptr::<f32>(),
                w2_qcodes: moe.w2_codes.as_ptr(),
                w2_qscales: moe.w2_scales.as_ptr(),
                w2_gscales: DevicePtr::from_buf(&moe.w2_gscales).as_typed_ptr::<f32>(),
                expert_ids: DevicePtr::from_buf(&self.d_expert_ids).as_typed_ptr::<i32>(),
                expert_weights: DevicePtr::from_buf(&self.d_expert_weights).as_typed_ptr::<f32>(),
                shared_out_fp16: self.d_shared_out_fp16.as_ptr(),
                shared_done_event: if overlap_shared {
                    self.ev_shared_done.raw()
                } else {
                    ptr::null_mut()
                },
                output_fp32: DeviceMutPtr::from_buf(&self.d_block_out_fp32)
                    .as_typed_mut_ptr::<f32>(),
                workspace: ws_ptr.as_mut_ptr(),
                workspace_bytes: ws_bytes,
                num_tokens,
                num_experts,
                top_k,
                hidden_size: self.hidden_size,
                intermediate_size: self.moe_inter_local,
                swiglu_limit: DSV41_SWIGLU_LIMIT,
            };
            if overlap_shared {
                ops_moe::moe_mxfp4_qpn_forward_overlap_fp32(sess, &mxfp4_desc, stream)?;
            } else {
                ops_moe::moe_mxfp4_qpn_forward_fp32(sess, &mxfp4_desc, stream)?;
            }
        } else {
            if let Some(g) = &moe.gguf {
                self.run_gguf_routed(sess, comm, g, num_experts, top_k, num_tokens, stream)?;
            } else {
                self.run_fused_routed(sess, moe, num_experts, top_k, num_tokens, stream)?;
            }
            if overlap_shared {
                ops_mem::stream_wait_event(stream, &self.ev_shared_done)?;
            }
            ops_mhc::tensor_add_fp32_fp16(
                DevicePtr::from_buf(&self.d_moe_out_fp32),
                DevicePtr::from_buf(&self.d_shared_out_fp16),
                DeviceMutPtr::from_buf(&self.d_block_out_fp32),
                hidden_elems as i64,
                stream,
            )?;
        }

        if self.tp_size > 1 && !skip_output_ar {
            ops_comm::all_reduce(
                require_comm(comm, "DeepSeek-V4.1 MoE all_reduce")?,
                DevicePtr::from_buf(&self.d_block_out_fp32),
                DeviceMutPtr::from_buf(&self.d_block_out_fp32),
                hidden_elems,
                OnecatDtype::ONECAT_DTYPE_FP32,
                stream,
            )?;
        }
        Ok(())
    }

    /// Routed experts through the generic fused MoE kernel into `d_moe_out_fp32`.
    fn run_fused_routed(
        &self,
        sess: &Session,
        moe: &MoeWeights,
        num_experts: i32,
        top_k: i32,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let ws_ptr = DeviceMutPtr::from_buf(&self.d_workspace);
        let ws_bytes = self.d_workspace.len();
        let moe_desc = OnecatMoeFusedDesc {
            hidden_states: self.d_block_in.as_ptr(),
            w13_codes: moe.w13_codes.as_ptr(),
            w13_scales: moe.w13_scales.as_ptr(),
            w2_codes: moe.w2_codes.as_ptr(),
            w2_scales: moe.w2_scales.as_ptr(),
            expert_ids: self.d_expert_ids.as_ptr() as *const i32,
            expert_weights: self.d_expert_weights.as_ptr() as *const f32,
            output: self.d_moe_out_fp32.as_mut_ptr(),
            workspace: ws_ptr.as_mut_ptr(),
            workspace_bytes: ws_bytes,
            num_tokens,
            num_experts,
            top_k,
            hidden_size: self.hidden_size,
            intermediate_size: self.moe_inter_local,
            swiglu_limit: DSV41_SWIGLU_LIMIT,
            layout: moe.moe_layout,
            block_n: 1,
            block_k: 32,
            ..Default::default()
        };
        ops_moe::moe_fused_forward_fp32(sess, &moe_desc, stream)
    }
}
