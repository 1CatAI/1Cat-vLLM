// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.2 — Qwen3.5 / Qwen3.8 Dense target decoder forward loop (GDN/FullGQA + Dense/Separate MLP).

use anyhow::Result;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, DirectPushMailbox, OnecatRmsNormDesc, OnecatStream, Session,
};

use crate::blocks::dense_ops::{
    DenseLinearExCall, supports_k16_activation, try_forward_dense_linear_ex,
};
use crate::blocks::{
    DenseMlpWeights, LayerCancelPacer, StepCancelContext, forward_linear_opt_bias,
};

use super::Qwen35DenseRank;
use super::types::{
    AttnBlockWeights, FullAttnQkvProj, GdnQkvzProj, Qwen35ExecView, TargetForwardPtrs,
};

#[inline]
fn attn_supports_k16(attn: &AttnBlockWeights) -> bool {
    match attn {
        AttnBlockWeights::Gdn(g) => match &g.in_proj_qkvz {
            GdnQkvzProj::Fused(w) => supports_k16_activation(w),
            GdnQkvzProj::Separate { in_proj_qkv, .. } => supports_k16_activation(in_proj_qkv),
        },
        AttnBlockWeights::Full(a) => match &a.qkv {
            FullAttnQkvProj::FusedAll { qkv_gate, .. } => supports_k16_activation(qkv_gate),
            FullAttnQkvProj::FusedQGate { q_qgate, .. } => supports_k16_activation(q_qgate),
            FullAttnQkvProj::Separate { q_proj, .. } => supports_k16_activation(q_proj),
        },
    }
}

#[inline]
fn mlp_supports_k16(mlp: &DenseMlpWeights) -> bool {
    match mlp {
        DenseMlpWeights::FusedGateUp { gate_up_proj, .. } => supports_k16_activation(gate_up_proj),
        DenseMlpWeights::Separate { gate_proj, .. } => supports_k16_activation(gate_proj),
    }
}

impl Qwen35DenseRank {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_target_layers(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        out_state_slots: DevicePtr,
        stream: OnecatStream,
    ) -> Result<()> {
        let _ = self.forward_target_layers_cancelable(
            sess,
            comm,
            num_seqs,
            num_tokens,
            max_q_len,
            max_kv_len,
            max_blocks_per_seq,
            out_state_slots,
            None,
            stream,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_target_layers_cancelable(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        out_state_slots: DevicePtr,
        cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<bool> {
        let (replay_lens, rmap) = if let Some(ref replay) = self.shared.gdn_pool.replay {
            (
                DevicePtr::from_buf(&replay.d_replay_meta),
                DevicePtr::from_buf_offset(&replay.d_replay_meta, replay.rbuf_nmax * 4),
            )
        } else {
            (DevicePtr::null(), DevicePtr::null())
        };
        let ptrs = TargetForwardPtrs {
            token_ids: DevicePtr::from_buf(&self.step_io.d_token_ids),
            positions: DevicePtr::from_buf(&self.step_io.d_positions),
            slot_mapping: DevicePtr::from_buf(&self.step_io.d_slot_mapping),
            block_table: DevicePtr::from_buf(&self.step_io.d_block_table),
            seq_lens: DevicePtr::from_buf(&self.step_io.d_seq_lens),
            query_start_loc: DevicePtr::from_buf(&self.step_io.d_query_start_loc),
            state_slots: DevicePtr::from_buf(&self.step_io.d_state_slots),
            replay_lens,
            rmap,
            out_state_slots,
        };
        self.exec_view().forward_target_layers_with_ptrs_cancelable(
            sess,
            comm,
            num_seqs,
            num_tokens,
            max_q_len,
            max_kv_len,
            max_blocks_per_seq,
            &ptrs,
            cancel,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_target_layers_with_ptrs(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        ptrs: &TargetForwardPtrs,
        stream: OnecatStream,
    ) -> Result<()> {
        let _ = self
            .exec_view()
            .forward_target_layers_with_ptrs_cancelable(
                sess,
                comm,
                num_seqs,
                num_tokens,
                max_q_len,
                max_kv_len,
                max_blocks_per_seq,
                ptrs,
                None,
                stream,
            )?;
        Ok(())
    }
}

impl Qwen35ExecView<'_> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_target_layers_with_ptrs(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        ptrs: &TargetForwardPtrs,
        stream: OnecatStream,
    ) -> Result<()> {
        let _ = self.forward_target_layers_with_ptrs_cancelable(
            sess,
            comm,
            num_seqs,
            num_tokens,
            max_q_len,
            max_kv_len,
            max_blocks_per_seq,
            ptrs,
            None,
            stream,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_target_layers_with_ptrs_cancelable(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        ptrs: &TargetForwardPtrs,
        cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<bool> {
        let sh = self.shared;
        let sc = self.scratch;
        let ws_ptr = DeviceMutPtr::from_buf(&sc.d_workspace);
        let ws_bytes = sc.d_workspace.len();
        let mut pacer = LayerCancelPacer::new(cancel, num_tokens);

        // 1. Embedding -> d_residual [num_tokens, hidden_size]
        ops_tensor::embedding_lookup_fp16(
            ptrs.token_ids,
            sh.embed_tokens,
            DeviceMutPtr::from_buf(&sc.d_residual),
            num_tokens,
            sh.hidden_size,
            sh.vocab_size,
            stream,
        )?;

        // 1b. Prefill-only multimodal vision scatter at `<|image_pad|>` token positions.
        if let Some(vision) = self.vision {
            vision.scatter_if_pending(
                DeviceMutPtr::from_buf(&sc.d_residual),
                num_tokens,
                stream,
            )?;
        }

        // 2. Layer 0 input_layernorm (GemmaRMSNorm 1+w) -> d_hidden
        ops_norm::rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: sc.d_residual.as_ptr(),
                weight: sh.layers[0].input_layernorm.as_ptr(),
                output: sc.d_hidden.as_mut_ptr(),
                num_tokens,
                hidden_size: sh.hidden_size,
                eps: sh.rms_eps,
                gemma_style: sh.gemma_rms_norm,
                ..Default::default()
            },
            stream,
        )?;

        let num_layers = sh.layers.len();
        let softmax_scale = 1.0f32 / (sh.head_dim as f32).sqrt();
        let dp_info = if num_tokens <= 256 && (sh.tp_size == 2 || sh.tp_size == 4) {
            comm.and_then(DirectPushMailbox::query)
        } else {
            None
        };
        let use_gdn_verify_3in1 = self.allow_verify_gdn_3in1
            && !ptrs.out_state_slots.is_null()
            && max_q_len <= 8
            && sh.gdn_pool.verify_replay_enabled()
            && num_seqs <= sh.gdn_pool.rbuf_nmax() as i32
            && num_tokens <= (sh.gdn_pool.rbuf_nmax() as i32) * 8;
        let mut hidden_k16_valid = false;

        // 3. Execute all hybrid decoder layers
        for i in 0..num_layers {
            if pacer.before_layer(i)? {
                return Ok(false);
            }
            let a_hidden_k16 = if hidden_k16_valid {
                DevicePtr::from_buf(&sc.d_hidden_k16)
            } else {
                DevicePtr::null()
            };
            let lora = self
                .lora
                .map_or_else(crate::blocks::lora::LayerLora::default, |p| p.layer(i));
            let did_attn_dp = match &sh.layers[i].attn {
                AttnBlockWeights::Gdn(gdn) => self.forward_gdn_block(
                    sess,
                    dp_info.as_ref(),
                    gdn,
                    a_hidden_k16,
                    num_seqs,
                    num_tokens,
                    ptrs,
                    use_gdn_verify_3in1,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?,
                AttnBlockWeights::Full(attn) => self.forward_full_attn_block(
                    sess,
                    lora,
                    dp_info.as_ref(),
                    attn,
                    a_hidden_k16,
                    num_seqs,
                    num_tokens,
                    max_q_len,
                    max_kv_len,
                    max_blocks_per_seq,
                    softmax_scale,
                    ptrs,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?,
            };

            // (b) Fused TP AllReduce + Residual Add + post_attention_layernorm (Gemma 1+w)
            hidden_k16_valid = self.all_reduce_add_rms_norm_target(
                comm,
                sh.layers[i].post_attention_layernorm,
                num_tokens,
                did_attn_dp,
                mlp_supports_k16(&sh.layers[i].mlp),
                true,
                stream,
            )?;

            // (c) Dense SwiGLU MLP: fused NVFP4 QPN2-EX / cuBLASLt OR mixed-quant separate gate+up
            let a_mlp_k16 = if hidden_k16_valid {
                DevicePtr::from_buf(&sc.d_hidden_k16)
            } else {
                DevicePtr::null()
            };
            let did_mlp_dp = if lora.gate_up_active()
                || lora.has(onecat_weights::lora::PeftLoraTarget::DownProj)
            {
                let gate_up_buf = self
                    .lora
                    .map_or(&sc.d_gate_up, |p| p.gate_up(&sc.d_gate_up));
                crate::blocks::forward_dense_mlp(
                    sess,
                    lora,
                    &sh.layers[i].mlp,
                    sh.rank,
                    sh.inter_local,
                    &sc.d_hidden,
                    gate_up_buf,
                    &sc.d_mlp_mid,
                    &sc.d_mlp_aux,
                    num_tokens,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
                false
            } else {
                let (mlp_down, down_bias, mlp_mid_k16_valid) = match &sh.layers[i].mlp {
                    DenseMlpWeights::FusedGateUp {
                        gate_up_proj,
                        down_proj,
                        down_bias,
                    } => {
                        let (ran_gu_ex, mid_k16) = self.forward_linear_qpn2_ex(
                            sess,
                            gate_up_proj,
                            DevicePtr::from_buf(&sc.d_hidden),
                            a_mlp_k16,
                            DeviceMutPtr::from_buf(&sc.d_mlp_mid),
                            DeviceMutPtr::from_buf(&sc.d_mlp_mid_k16),
                            num_tokens,
                            true,
                            ws_ptr,
                            ws_bytes,
                            stream,
                        )?;
                        if !ran_gu_ex {
                            let fused = gate_up_proj.try_forward_fused_silu_mul(
                                sess,
                                sc.d_hidden.as_ptr(),
                                sc.d_mlp_mid.as_mut_ptr(),
                                num_tokens,
                                ws_ptr.as_mut_ptr(),
                                ws_bytes,
                                stream,
                            )?;
                            if !fused {
                                gate_up_proj.forward(
                                    sess,
                                    sc.d_hidden.as_ptr(),
                                    sc.d_gate_up.as_mut_ptr(),
                                    num_tokens,
                                    ws_ptr.as_mut_ptr(),
                                    ws_bytes,
                                    stream,
                                )?;
                                ops_norm::silu_and_mul_fp16(
                                    DevicePtr::from_buf(&sc.d_gate_up),
                                    DeviceMutPtr::from_buf(&sc.d_mlp_mid),
                                    num_tokens,
                                    sh.inter_local,
                                    0.0,
                                    stream,
                                )?;
                            }
                        }
                        (down_proj, *down_bias, mid_k16)
                    }
                    DenseMlpWeights::Separate {
                        gate_proj,
                        up_proj,
                        down_proj,
                        down_bias,
                    } => {
                        let (ran_fused, mid_k16) = if num_tokens <= 256 {
                            let ws = [gate_proj, up_proj];
                            let outs = [(DeviceMutPtr::from_buf(&sc.d_mlp_mid), sh.inter_local)];
                            try_forward_dense_linear_ex(
                                sess,
                                &DenseLinearExCall {
                                    a_fp16: DevicePtr::from_buf(&sc.d_hidden),
                                    a_k16: a_mlp_k16,
                                    weights: &ws,
                                    outputs: &outs,
                                    out_k16: DeviceMutPtr::from_buf(&sc.d_mlp_mid_k16),
                                    ba_tail: None,
                                    dp: None,
                                    num_tokens,
                                    fuse_silu_mul: true,
                                    ws_ptr,
                                    ws_bytes,
                                },
                                stream,
                            )?
                        } else {
                            (false, false)
                        };
                        if !ran_fused {
                            gate_proj.forward(
                                sess,
                                sc.d_hidden.as_ptr(),
                                sc.d_mlp_mid.as_mut_ptr(),
                                num_tokens,
                                ws_ptr.as_mut_ptr(),
                                ws_bytes,
                                stream,
                            )?;
                            up_proj.forward(
                                sess,
                                sc.d_hidden.as_ptr(),
                                sc.d_mlp_aux.as_mut_ptr(),
                                num_tokens,
                                ws_ptr.as_mut_ptr(),
                                ws_bytes,
                                stream,
                            )?;
                            ops_tensor::concat_2way_fp16(
                                DevicePtr::from_buf(&sc.d_mlp_mid),
                                DevicePtr::from_buf(&sc.d_mlp_aux),
                                DeviceMutPtr::from_buf(&sc.d_gate_up),
                                num_tokens,
                                sh.inter_local,
                                sh.inter_local,
                                stream,
                            )?;
                            ops_norm::silu_and_mul_fp16(
                                DevicePtr::from_buf(&sc.d_gate_up),
                                DeviceMutPtr::from_buf(&sc.d_mlp_mid),
                                num_tokens,
                                sh.inter_local,
                                0.0,
                                stream,
                            )?;
                        }
                        (down_proj, *down_bias, mid_k16)
                    }
                };

                // Rank-invariant guard so all TP ranks agree on `did_mlp_dp = false` when a
                // replicated `down_bias` is present; only rank 0 adds the bias before AllReduce.
                if !down_bias.is_null() {
                    let eff_bias = if sh.rank == 0 {
                        down_bias
                    } else {
                        DevicePtr::null()
                    };
                    forward_linear_opt_bias(
                        sess,
                        mlp_down,
                        eff_bias,
                        DevicePtr::from_buf(&sc.d_mlp_mid),
                        DeviceMutPtr::from_buf(&sc.d_hidden),
                        num_tokens,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    )?;
                    false
                } else {
                    self.forward_row_parallel_direct_push(
                        sess,
                        dp_info.as_ref(),
                        mlp_down,
                        DevicePtr::from_buf(&sc.d_mlp_mid),
                        if mlp_mid_k16_valid {
                            DevicePtr::from_buf(&sc.d_mlp_mid_k16)
                        } else {
                            DevicePtr::null()
                        },
                        DeviceMutPtr::from_buf(&sc.d_hidden),
                        num_tokens,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    )?
                }
            };

            // (d) Fused TP AllReduce + Residual Add + (next input_layernorm OR final_norm)
            //     When DFlash2 is active, capture post-layer residual into caller's `aux_taps`.
            let next_norm = if i + 1 < num_layers {
                sh.layers[i + 1].input_layernorm
            } else {
                sh.final_norm
            };
            let next_attn_k16 = i + 1 < num_layers && attn_supports_k16(&sh.layers[i + 1].attn);
            if let (Some(df_sh), Some(aux_taps)) = (sh.dflash2_shared.as_deref(), self.df_aux_taps)
            {
                let (k16, used_prefill_sp) = self.ar_norm_target_with_sp_flag(
                    comm,
                    next_norm,
                    num_tokens,
                    did_mlp_dp,
                    next_attn_k16,
                    true,
                    stream,
                )?;
                hidden_k16_valid = k16;
                df_sh.capture_target_hidden_into(
                    i,
                    &sc.d_residual,
                    aux_taps,
                    num_tokens,
                    used_prefill_sp,
                    comm,
                    stream,
                )?;
            } else {
                hidden_k16_valid = self.all_reduce_add_rms_norm_target(
                    comm,
                    next_norm,
                    num_tokens,
                    did_mlp_dp,
                    next_attn_k16,
                    true,
                    stream,
                )?;
            }
            pacer.after_layer(i, stream)?;
        }

        Ok(!pacer.check_before_head(num_layers))
    }
}
