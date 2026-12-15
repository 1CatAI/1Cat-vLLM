// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Generic Llama / Qwen / Mistral dense GQA forward & N-gram speculative verify.

use anyhow::{Result, bail};
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, GraphCache, OnecatRmsNormDesc, OnecatStream, Session,
};

use crate::blocks::{
    DenseGqaBuffers, DenseGqaDims, ForwardOutcome, LayerCancelPacer, StepCancelContext,
    all_reduce_add_rms_norm_dense, finish_ngram_verify_lm_head, forward_dense_gqa_attn,
    forward_dense_mlp,
};
use crate::{MTP_VERIFY_GRAPH_BASE, MtpRoundInput, MtpSyncInput};

use super::LlamaQwenRank;

impl LlamaQwenRank {
    #[inline]
    fn all_reduce_add_rms_norm(
        &self,
        comm: Option<&Comm>,
        norm_weight: DevicePtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        all_reduce_add_rms_norm_dense(
            comm,
            self.tp_size,
            true,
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

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_backbone_tokens(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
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
            None,
            stream,
        )?;
        Ok(())
    }

    /// Runs the dense backbone, returning `Ok(false)` when cooperatively aborted via `cancel`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_backbone_tokens_cancelable(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<bool> {
        let ws_ptr = DeviceMutPtr::from_buf(&self.d_workspace);
        let ws_bytes = self.d_workspace.len();
        let mut pacer = LayerCancelPacer::new(cancel, num_tokens);

        ops_tensor::embedding_lookup_fp16(
            DevicePtr::from_buf(&self.step_io.d_token_ids),
            self.embed_tokens,
            DeviceMutPtr::from_buf(&self.d_residual),
            num_tokens,
            self.hidden_size,
            self.vocab_size,
            stream,
        )?;
        if !self.pending_vision.is_empty() {
            let vision_inputs = std::mem::take(&mut self.pending_vision);
            let Some(ref mut vb) = self.vision_bridge else {
                bail!(
                    "received {} multimodal item(s) in prefill, but loaded .1cw pack has no VisionTower weights",
                    vision_inputs.len()
                );
            };
            vb.encode_and_scatter(
                sess,
                false,
                &vision_inputs,
                DeviceMutPtr::from_buf(&self.d_residual),
                num_tokens,
                stream,
            )?;
        }
        ops_norm::rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: self.d_residual.as_ptr(),
                weight: self.layers[0].input_layernorm.as_ptr(),
                output: self.d_hidden.as_mut_ptr(),
                num_tokens,
                hidden_size: self.hidden_size,
                eps: self.rms_eps,
                gemma_style: self.gemma_rms_norm,
                ..Default::default()
            },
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

        let num_layers = self.layers.len();
        let softmax_scale = 1.0f32 / (self.head_dim as f32).sqrt();
        for i in 0..num_layers {
            if pacer.before_layer(i)? {
                return Ok(false);
            }
            let layer = &self.layers[i];
            forward_dense_gqa_attn(
                sess,
                self.lora.layer(i),
                &gqa_bufs,
                gqa_dims,
                &layer.qkv,
                layer.q_norm_w,
                layer.k_norm_w,
                &layer.o_proj,
                layer.o_bias,
                i,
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
            self.all_reduce_add_rms_norm(comm, layer.post_attention_layernorm, num_tokens, stream)?;
            forward_dense_mlp(
                sess,
                self.lora.layer(i),
                &layer.mlp,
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
            )?;

            let next_norm = if i + 1 < num_layers {
                self.layers[i + 1].input_layernorm
            } else {
                self.final_norm
            };
            self.all_reduce_add_rms_norm(comm, next_norm, num_tokens, stream)?;
            pacer.after_layer(i, stream)?;
        }
        Ok(!pacer.check_before_head(num_layers))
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
        if !self.forward_backbone_tokens_cancelable(
            sess,
            comm,
            num_seqs,
            num_tokens,
            max_q_len,
            max_kv_len,
            max_blocks_per_seq,
            cancel,
            stream,
        )? {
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
            self.lm_head.project_and_local_argmax(
                sess,
                lm_input,
                lm_rows,
                DeviceMutPtr::from_buf(&self.d_workspace),
                self.d_workspace.len(),
                0,
                0,
                stream,
            )?;
        }
        Ok(ForwardOutcome::Completed(self.lm_head.logits_ptr()))
    }

    pub(super) fn execute_ngram_round_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        round: &MtpRoundInput,
        bucket_size: Option<usize>,
        stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        let drafter = self
            .ngram_drafter
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("N-gram drafter not active on LlamaQwenRank"))?;
        let actual_b = round.num_seqs as usize;
        let k = round.mtp_steps as usize;
        let k1 = k + 1;
        if actual_b == 0 || k == 0 || k > drafter.steps() {
            bail!(
                "invalid N-gram verify round: num_seqs={actual_b}, k={k}, max_k={}",
                drafter.steps()
            );
        }

        let drafts = drafter.draft_batch(round);
        let use_graph = k == drafter.steps()
            && bucket_size.is_some_and(|b| {
                b >= actual_b
                    && b <= drafter.max_batch()
                    && round.max_kv_len <= self.graph_max_kv_len
                    && graph_cache.has(MTP_VERIFY_GRAPH_BASE + b as u64)
            });
        let eff_b = if use_graph {
            bucket_size.unwrap_or(actual_b)
        } else {
            actual_b
        };
        self.pending_vision.clear();
        let (dst_stride, eff_max_kv_len) = self.step_io.upload_mtp_verify_round(
            round,
            &drafts,
            eff_b,
            use_graph,
            self.kv_arena.dummy_block,
            self.kv_arena.block_size,
            0,
            self.graph_max_kv_len,
            stream,
        )?;

        if use_graph {
            graph_cache.launch(MTP_VERIFY_GRAPH_BASE + eff_b as u64, stream)?;
        } else {
            self.forward_backbone_tokens(
                sess,
                comm,
                eff_b as i32,
                (eff_b * k1) as i32,
                k1 as i32,
                eff_max_kv_len,
                dst_stride as i32,
                stream,
            )?;
        }

        finish_ngram_verify_lm_head(
            sess,
            comm,
            &self.lm_head,
            &self.d_hidden,
            &self.d_workspace,
            (actual_b * k1) as i32,
            round.materialize_logits,
            drafts,
            stream,
        )
    }

    pub(super) fn execute_ngram_sync_impl(&mut self, sync: &MtpSyncInput) -> Result<()> {
        if let Some(drafter) = self.ngram_drafter.as_mut() {
            drafter.observe_sync(sync);
        }
        Ok(())
    }
}
