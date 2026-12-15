// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Inkling-2 & Inkling-2-Mini forward backbone, logit softcap/tail-mask & verify head.

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::lm_head as ops_lm_head;
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::spec as ops_spec;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatLogitSoftcapDesc, OnecatRmsNormDesc,
    OnecatStream, Session,
};

use crate::blocks::{
    DenseGqaBuffers, DenseGqaDims, ForwardOutcome, LayerCancelPacer, StepCancelContext,
    all_reduce_add_rms_norm_dense, forward_dense_gqa_attn, forward_dense_mlp, require_comm,
};

use super::Inkling2Rank;
use super::sconv::VerifySconvCtx;
use super::types::{Inkling2Mlp, LayerMixer};

impl Inkling2Rank {
    #[inline]
    fn all_reduce_add_rms_norm(
        &self,
        comm: Option<&Comm>,
        norm_weight: DevicePtr,
        num_tokens: i32,
        needs_tp_ar: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        all_reduce_add_rms_norm_dense(
            comm,
            self.tp_size,
            needs_tp_ar,
            &self.d_hidden,
            &self.d_residual,
            norm_weight,
            num_tokens,
            self.hidden_size,
            self.rms_eps,
            self.gemma_rms_norm,
            stream,
        )
    }

    #[inline]
    pub(super) fn all_reduce_hidden_in_place(
        &self,
        comm: Option<&Comm>,
        num_tokens: i32,
        needs_tp_ar: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        if needs_tp_ar && self.tp_size > 1 {
            let numel = (num_tokens as usize) * (self.hidden_size as usize);
            let comm_ref = require_comm(comm, "Inkling2 all_reduce_hidden_in_place")?;
            ops_comm::all_reduce(
                comm_ref,
                DevicePtr::from_buf(&self.d_hidden),
                DeviceMutPtr::from_buf(&self.d_hidden),
                numel,
                OnecatDtype::ONECAT_DTYPE_FP16,
                stream,
            )?;
        }
        Ok(())
    }

    #[inline]
    fn all_reduce_add_residual(
        &self,
        comm: Option<&Comm>,
        num_tokens: i32,
        needs_tp_ar: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let numel = (num_tokens as usize) * (self.hidden_size as usize);
        self.all_reduce_hidden_in_place(comm, num_tokens, needs_tp_ar, stream)?;
        ops_norm::add_fp16(
            DevicePtr::from_buf(&self.d_residual),
            DevicePtr::from_buf(&self.d_hidden),
            DeviceMutPtr::from_buf(&self.d_blend_tmp),
            numel as i64,
            stream,
        )?;
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf(&self.d_residual),
            DevicePtr::from_buf(&self.d_blend_tmp),
            numel * 2,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_layer_mlp(
        &self,
        sess: &Session,
        layer_idx: usize,
        num_tokens: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        match &self.layers[layer_idx].mlp {
            Inkling2Mlp::Dense(dense) => forward_dense_mlp(
                sess,
                Default::default(),
                dense,
                self.rank,
                self.inter_local,
                &self.d_hidden,
                &self.d_gate_up,
                &self.d_mlp_mid,
                &self.d_mlp_aux,
                num_tokens,
                ws_ptr,
                ws_bytes,
                stream,
            ),
            Inkling2Mlp::Moe(moe) => {
                self.forward_inkling2_moe(sess, moe, num_tokens, ws_ptr, ws_bytes, stream)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer_mixer_from_unnorm(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        gqa_bufs: &DenseGqaBuffers<'_>,
        gqa_dims: DenseGqaDims,
        layer_idx: usize,
        unnorm_in: DevicePtr,
        tau_ptr: DevicePtr,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        softmax_scale: f32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        verify_sconv: Option<&VerifySconvCtx<'_>>,
        stream: OnecatStream,
    ) -> Result<bool> {
        let layer = &self.layers[layer_idx];
        match &layer.mixer {
            LayerMixer::RelAttn(rel) => self.forward_rel_attn_mixer(
                sess,
                comm,
                rel,
                unnorm_in,
                tau_ptr,
                num_seqs,
                num_tokens,
                max_q_len,
                max_kv_len,
                max_blocks_per_seq,
                ws_ptr,
                ws_bytes,
                verify_sconv,
                stream,
            ),
            LayerMixer::SConv(sc) => {
                ops_norm::rms_norm_fp16(
                    &OnecatRmsNormDesc {
                        input: unnorm_in.as_ptr(),
                        weight: layer.input_layernorm.as_ptr(),
                        output: self.d_hidden.as_mut_ptr(),
                        num_tokens,
                        hidden_size: self.hidden_size,
                        eps: self.rms_eps,
                        gemma_style: self.gemma_rms_norm,
                        ..Default::default()
                    },
                    stream,
                )?;
                self.forward_sconv_mixer(
                    sess,
                    sc,
                    num_seqs,
                    num_tokens,
                    ws_ptr,
                    ws_bytes,
                    verify_sconv,
                    stream,
                )
            }
            LayerMixer::Gqa(gqa) => {
                ops_norm::rms_norm_fp16(
                    &OnecatRmsNormDesc {
                        input: unnorm_in.as_ptr(),
                        weight: layer.input_layernorm.as_ptr(),
                        output: self.d_hidden.as_mut_ptr(),
                        num_tokens,
                        hidden_size: self.hidden_size,
                        eps: self.rms_eps,
                        gemma_style: self.gemma_rms_norm,
                        ..Default::default()
                    },
                    stream,
                )?;
                forward_dense_gqa_attn(
                    sess,
                    Default::default(),
                    gqa_bufs,
                    gqa_dims,
                    &gqa.qkv,
                    gqa.q_norm_w,
                    gqa.k_norm_w,
                    &gqa.o_proj,
                    gqa.o_bias,
                    gqa.kv_layer_idx,
                    num_seqs,
                    num_tokens,
                    max_q_len,
                    max_kv_len,
                    max_blocks_per_seq,
                    softmax_scale,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
                if let Some(ref post_sc) = gqa.attn_sconv {
                    self.run_post_hidden_sconv(
                        sess,
                        comm,
                        post_sc,
                        num_seqs,
                        num_tokens,
                        self.tp_size > 1,
                        verify_sconv,
                        stream,
                    )?;
                    Ok(false)
                } else {
                    Ok(self.tp_size > 1)
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_backbone_tokens(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        verify_sconv: Option<&VerifySconvCtx<'_>>,
        stream: OnecatStream,
    ) -> Result<()> {
        let _ = self.forward_backbone_tokens_cancelable(
            sess,
            comm,
            num_seqs,
            num_tokens,
            max_q_len,
            max_kv_len,
            max_blocks_per_seq,
            verify_sconv,
            None,
            stream,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_backbone_tokens_cancelable(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        verify_sconv: Option<&VerifySconvCtx<'_>>,
        cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<bool> {
        let ws_ptr = DeviceMutPtr::from_buf(&self.d_workspace);
        let ws_bytes = self.d_workspace.len();
        let hidden_bytes = (num_tokens as usize) * (self.hidden_size as usize) * 2;
        let mut pacer = LayerCancelPacer::new(cancel, num_tokens);

        if self.embed_norm.is_null() {
            ops_tensor::embedding_lookup_fp16(
                DevicePtr::from_buf(&self.step_io.d_token_ids),
                self.embed_tokens,
                DeviceMutPtr::from_buf(&self.d_residual),
                num_tokens,
                self.hidden_size,
                self.vocab_size,
                stream,
            )?;
        } else {
            ops_tensor::embedding_lookup_fp16(
                DevicePtr::from_buf(&self.step_io.d_token_ids),
                self.embed_tokens,
                DeviceMutPtr::from_buf(&self.d_hidden),
                num_tokens,
                self.hidden_size,
                self.vocab_size,
                stream,
            )?;
            ops_norm::rms_norm_fp16(
                &OnecatRmsNormDesc {
                    input: self.d_hidden.as_ptr(),
                    weight: self.embed_norm.as_ptr(),
                    output: self.d_residual.as_mut_ptr(),
                    num_tokens,
                    hidden_size: self.hidden_size,
                    eps: self.rms_eps,
                    gemma_style: self.gemma_rms_norm,
                    ..Default::default()
                },
                stream,
            )?;
        }
        self.vision.scatter_if_pending(
            DeviceMutPtr::from_buf(&self.d_residual),
            num_tokens,
            stream,
        )?;

        let gqa_bufs = DenseGqaBuffers {
            d_hidden: &self.d_hidden,
            d_fused_proj: &self.d_fused_proj,
            d_q: &self.d_q,
            d_gate: &self.d_gate,
            d_k: &self.d_k,
            d_v: &self.d_v,
            d_attn_out: &self.d_attn_out,
            cos_sin_cache: &self.cos_sin_cache,
            step_io: &self.step_io,
            kv_arena: &self.kv_arena,
        };
        let gqa_dims = DenseGqaDims {
            rank: self.rank,
            local_q_heads: self.local_q_heads,
            local_kv_heads: self.local_kv_heads,
            head_dim: self.head_dim,
            rotary_dim: self.rotary_dim,
            rope_theta: self.rope_theta,
            mrope_section: self.mrope_section,
            mrope_interleaved: self.mrope_interleaved,
            rms_eps: self.rms_eps,
            gemma_rms_norm: self.gemma_rms_norm,
        };

        if self.attn_res_stack.is_some() {
            return self.forward_backbone_attn_res_stack(
                sess,
                comm,
                &gqa_bufs,
                gqa_dims,
                num_seqs,
                num_tokens,
                max_q_len,
                max_kv_len,
                max_blocks_per_seq,
                verify_sconv,
                cancel,
                stream,
            );
        }

        let tau_ptr = self.compute_step_tau(num_tokens, stream)?;
        if self.has_attn_res {
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf(&self.d_block_anchor),
                DevicePtr::from_buf(&self.d_residual),
                hidden_bytes,
                stream,
            )?;
        }

        let num_layers = self.layers.len();
        let softmax_scale = 1.0f32 / (self.head_dim as f32).sqrt();
        for i in 0..num_layers {
            if pacer.before_layer(i)? {
                return Ok(false);
            }
            if let Some(ref ds) = self.dspark {
                ds.capture_target_tap(
                    i as i32,
                    DevicePtr::from_buf(&self.d_residual),
                    num_tokens,
                    self.hidden_size,
                    stream,
                )?;
            }
            let unnorm_in = if let Some(ref blend) = self.layers[i].attn_res {
                self.apply_attn_res_blend(
                    sess,
                    blend,
                    DevicePtr::from_buf(&self.d_block_anchor),
                    DevicePtr::from_buf(&self.d_residual),
                    DeviceMutPtr::from_buf(&self.d_blend_tmp),
                    num_tokens,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
                DevicePtr::from_buf(&self.d_blend_tmp)
            } else {
                DevicePtr::from_buf(&self.d_residual)
            };

            let attn_needs_ar = self.run_layer_mixer_from_unnorm(
                sess,
                comm,
                &gqa_bufs,
                gqa_dims,
                i,
                unnorm_in,
                tau_ptr,
                num_seqs,
                num_tokens,
                max_q_len,
                max_kv_len,
                max_blocks_per_seq,
                softmax_scale,
                ws_ptr,
                ws_bytes,
                verify_sconv,
                stream,
            )?;
            self.all_reduce_add_rms_norm(
                comm,
                self.layers[i].post_attention_layernorm,
                num_tokens,
                attn_needs_ar,
                stream,
            )?;
            self.run_layer_mlp(sess, i, num_tokens, ws_ptr, ws_bytes, stream)?;

            let mut mlp_needs_ar = self.tp_size > 1;
            if let Some(ref post_sc) = self.layers[i].mlp_sconv {
                self.run_post_hidden_sconv(
                    sess,
                    comm,
                    post_sc,
                    num_seqs,
                    num_tokens,
                    mlp_needs_ar,
                    verify_sconv,
                    stream,
                )?;
                mlp_needs_ar = false;
            }

            if i + 1 < num_layers {
                self.all_reduce_add_residual(comm, num_tokens, mlp_needs_ar, stream)?;
                if self.has_attn_res && (i + 1).is_multiple_of(self.attn_res_block_size) {
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf(&self.d_block_anchor),
                        DevicePtr::from_buf(&self.d_residual),
                        hidden_bytes,
                        stream,
                    )?;
                }
            } else if let Some(ref blend) = self.final_attn_res {
                self.all_reduce_add_residual(comm, num_tokens, mlp_needs_ar, stream)?;
                self.apply_attn_res_blend(
                    sess,
                    blend,
                    DevicePtr::from_buf(&self.d_block_anchor),
                    DevicePtr::from_buf(&self.d_residual),
                    DeviceMutPtr::from_buf(&self.d_blend_tmp),
                    num_tokens,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
                ops_norm::rms_norm_fp16(
                    &OnecatRmsNormDesc {
                        input: self.d_blend_tmp.as_ptr(),
                        weight: self.final_norm.as_ptr(),
                        output: self.d_hidden.as_mut_ptr(),
                        num_tokens,
                        hidden_size: self.hidden_size,
                        eps: self.rms_eps,
                        gemma_style: self.gemma_rms_norm,
                        ..Default::default()
                    },
                    stream,
                )?;
            } else {
                self.all_reduce_add_rms_norm(
                    comm,
                    self.final_norm,
                    num_tokens,
                    mlp_needs_ar,
                    stream,
                )?;
            }
            pacer.after_layer(i, stream)?;
        }
        if pacer.check_before_head(num_layers) {
            return Ok(false);
        }
        if let Some(ref ds) = self.dspark {
            ds.capture_target_tap(
                num_layers as i32,
                DevicePtr::from_buf(&self.d_hidden),
                num_tokens,
                self.hidden_size,
                stream,
            )?;
            ds.capture_target_tap(
                -1,
                DevicePtr::from_buf(&self.d_hidden),
                num_tokens,
                self.hidden_size,
                stream,
            )?;
        }
        Ok(true)
    }

    /// Applies Inkling-2 `final_logit_softcapping` (`30 * tanh(x / 30)`) and masks padding
    /// vocabulary entries `unpadded_vocab_size..vocab_size` to `-inf` on `self.lm_head.d_logits`.
    pub(super) fn apply_logit_softcap_and_mask(
        &self,
        num_rows: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let needs_mask = self.unpadded_vocab_size > 0 && self.unpadded_vocab_size < self.vocab_size;
        if num_rows <= 0 || (self.final_logit_softcapping <= 0.0 && !needs_mask) {
            return Ok(());
        }
        if !self.lm_head.is_sharded() && self.rank != 0 {
            return Ok(());
        }
        let local_vocab = if self.lm_head.is_sharded() {
            self.lm_head.vocab_local
        } else {
            self.vocab_size
        };
        ops_spec::logit_softcap_mask_fp16(
            &OnecatLogitSoftcapDesc {
                logits: self.lm_head.d_logits.as_mut_ptr(),
                num_rows,
                local_vocab_size: local_vocab,
                vocab_offset: if self.lm_head.is_sharded() {
                    self.lm_head.vocab_offset
                } else {
                    0
                },
                unpadded_vocab_size: self.unpadded_vocab_size,
                softcap: self.final_logit_softcapping,
                logits_fp32: false,
            },
            stream,
        )
    }

    /// Projects `lm_input` into `self.lm_head.d_logits`, applies Inkling-2 softcap + unpadded
    /// vocab tail mask, and runs local argmax when sharded.
    pub(super) fn project_inkling2_logits_and_local_argmax(
        &self,
        sess: &Session,
        lm_input: DevicePtr,
        num_rows: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if (!self.lm_head.is_sharded() && self.rank != 0) || num_rows <= 0 {
            return Ok(());
        }
        self.lm_head.project_logits_only(
            sess,
            lm_input,
            num_rows,
            DeviceMutPtr::from_buf(&self.d_workspace),
            self.d_workspace.len(),
            0,
            0,
            stream,
        )?;
        self.apply_logit_softcap_and_mask(num_rows, stream)?;
        if self.lm_head.is_sharded() {
            ops_lm_head::local_argmax_fp16(
                DevicePtr::from_buf(&self.lm_head.d_logits),
                DeviceMutPtr::from_buf(&self.lm_head.d_local_max_vals),
                DeviceMutPtr::from_buf(&self.lm_head.d_local_max_ids),
                num_rows,
                self.lm_head.vocab_local,
                self.lm_head.vocab_offset,
                stream,
            )?;
        }
        Ok(())
    }

    /// Completes Target Verify LM head with exact Inkling-2 softcap & unpadded vocab masking.
    pub(super) fn finish_inkling2_verify_lm_head(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        actual_tokens: i32,
        materialize_logits: bool,
        drafts: Vec<i32>,
        stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        if materialize_logits {
            self.lm_head.project_logits_only(
                sess,
                DevicePtr::from_buf(&self.d_hidden),
                actual_tokens,
                DeviceMutPtr::from_buf(&self.d_workspace),
                self.d_workspace.len(),
                0,
                0,
                stream,
            )?;
            self.apply_logit_softcap_and_mask(actual_tokens, stream)?;
            return Ok((drafts, vec![0i32; actual_tokens as usize]));
        }
        self.project_inkling2_logits_and_local_argmax(
            sess,
            DevicePtr::from_buf(&self.d_hidden),
            actual_tokens,
            stream,
        )?;
        self.lm_head.finish_greedy_argmax(
            comm,
            actual_tokens,
            DeviceMutPtr::from_buf(&self.lm_head.d_verify_tokens),
            true,
            true,
            false,
            stream,
        )?;
        let mut verify_tokens = vec![0i32; actual_tokens as usize];
        self.lm_head
            .d_verify_tokens
            .copy_to_host_slice(&mut verify_tokens, stream)?;
        ops_mem::stream_sync(stream)?;
        Ok((drafts, verify_tokens))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_prepared_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        logit_token_indices: Option<&[i32]>,
        cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<ForwardOutcome> {
        if num_seqs == 0 || num_tokens == 0 {
            return Ok(ForwardOutcome::Completed(self.lm_head.logits_ptr()));
        }
        let completed = self.forward_backbone_tokens_cancelable(
            sess,
            comm,
            num_seqs,
            num_tokens,
            max_q_len,
            max_kv_len,
            max_blocks_per_seq,
            None,
            cancel,
            stream,
        )?;
        self.vision.clear_pending();
        if !completed {
            return Ok(ForwardOutcome::Aborted);
        }
        if self.lm_head.is_sharded() || self.rank == 0 {
            let (lm_input, lm_rows) = self.lm_head.select_lm_input(
                &self.d_hidden,
                num_seqs,
                num_tokens,
                logit_token_indices,
                true,
                stream,
            )?;
            self.project_inkling2_logits_and_local_argmax(sess, lm_input, lm_rows, stream)?;
        }
        Ok(ForwardOutcome::Completed(self.lm_head.logits_ptr()))
    }
}
