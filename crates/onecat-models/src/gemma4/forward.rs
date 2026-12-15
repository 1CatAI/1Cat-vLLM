// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Gemma 4 Backbone Forward (Scaled Embeddings, Unified/SigLIP Vision
// Scatter, Per-Layer Embeddings Init, Decoder Stack, Final Norm, LM-Head & Softcap).
//
// Zero unsafe. Zero production `.unwrap()/.expect()`.

use std::ptr;

use anyhow::{Result, bail};
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::spec as ops_spec;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::vision as ops_vision;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, GraphCache, OnecatGemmFp16Desc, OnecatLogitSoftcapDesc,
    OnecatStream, Session,
};
use onecat_vision::gemma4_vit::prepare_gemma4_image_patches;

use crate::blocks::{
    ForwardOutcome, LayerCancelPacer, StepCancelContext, finish_ngram_verify_lm_head,
};
use crate::{MTP_VERIFY_GRAPH_BASE, MtpRoundInput, MtpSyncInput};

use super::Gemma4Rank;
use super::types::{Gemma4PleGlobalWeights, build_clamped_ple_verify_tokens};

impl Gemma4Rank {
    /// Runs the full Gemma 4 text (+ optional multimodal vision & PLE) backbone on prepared
    /// step staging buffers, writing post-final-norm hidden states into `self.bufs.d_hidden`.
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
        let ws_ptr = DeviceMutPtr::from_buf(&self.bufs.d_workspace);
        let ws_bytes = self.bufs.d_workspace.len();
        let mut pacer = LayerCancelPacer::new(cancel, num_tokens);

        // 1. Token embedding lookup scaled by `sqrt(hidden_size)` (`v1.6.1:gemma4.py:926`).
        ops_tensor::embedding_lookup_fp16(
            DevicePtr::from_buf(&self.step_io.d_token_ids),
            self.embed_tokens,
            DeviceMutPtr::from_buf(&self.bufs.d_residual),
            num_tokens,
            self.hidden_size,
            self.vocab_size,
            stream,
        )?;
        self.scale_fp16_inplace(
            DeviceMutPtr::from_buf(&self.bufs.d_residual),
            num_tokens,
            self.hidden_size,
            (self.hidden_size as f32).sqrt(),
            stream,
        )?;

        // 2. Scatter multimodal vision embeddings (Unified encoder-free OR SigLIP VisionBridge).
        //    Applied AFTER `embed * sqrt(hidden_size)` so vision tokens are NOT rescaled.
        if !self.pending_vision.is_empty() {
            self.scatter_pending_vision(sess, num_tokens, stream)?;
        }

        // 3. Per-Layer Embedding (PLE) pre-loop global projection (`E2B` / `E4B`).
        if let Some(ref ple_g) = self.ple_global {
            self.prepare_ple_inputs(sess, ple_g, num_tokens, stream)?;
        }

        // 4. Decoder layer stack (heterogeneous sliding/full + YOCO + K=V + GeGLU + MoE + PLE + layer_scalar).
        let num_layers = self.layers.len();
        for i in 0..num_layers {
            if pacer.before_layer(i)? {
                return Ok(false);
            }
            self.forward_decoder_layer(
                sess,
                comm,
                &self.layers[i],
                num_seqs,
                num_tokens,
                max_q_len,
                max_kv_len,
                max_blocks_per_seq,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
            pacer.after_layer(i, stream)?;
        }
        if pacer.check_before_head(num_layers) {
            return Ok(false);
        }

        // 5. Final standard RMSNorm (`gemma_style = false`) into `d_hidden`.
        self.rms_norm(
            DevicePtr::from_buf(&self.bufs.d_residual),
            self.final_norm,
            DeviceMutPtr::from_buf(&self.bufs.d_hidden),
            num_tokens,
            self.hidden_size,
            stream,
        )?;
        Ok(true)
    }

    fn scatter_pending_vision(
        &mut self,
        sess: &Session,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let vision_inputs = std::mem::take(&mut self.pending_vision);
        if let Some(ref unified) = self.unified_vision {
            for vi in &vision_inputs {
                let prepared = prepare_gemma4_image_patches(&vi.image, &self.vision_cfg, None)?;
                let d_emb = unified.encode_patches(sess, &prepared, stream)?;
                let n_vis = prepared.grid.num_patches.min(vi.step_token_positions.len());
                if n_vis == 0 {
                    continue;
                }
                let d_pos = sess.alloc_buffer(n_vis * 4)?;
                d_pos.copy_from_host_slice(&vi.step_token_positions[..n_vis], stream)?;
                ops_vision::scatter_embed_fp16(
                    DevicePtr::from_buf(&d_emb),
                    DevicePtr::from_buf(&d_pos),
                    DeviceMutPtr::from_buf(&self.bufs.d_residual),
                    n_vis as i32,
                    num_tokens,
                    self.hidden_size,
                    stream,
                )?;
                // Sync before temporary `d_emb` / `d_pos` DeviceBuffers are freed on drop.
                ops_mem::stream_sync(stream)?;
            }
            return Ok(());
        }
        if let Some(ref mut vb) = self.vision_bridge {
            let _ = vb.encode_and_scatter(
                sess,
                false,
                &vision_inputs,
                DeviceMutPtr::from_buf(&self.bufs.d_residual),
                num_tokens,
                stream,
            )?;
            return Ok(());
        }
        bail!(
            "received {} multimodal item(s) in prefill, but loaded Gemma 4 .1cw has no vision weights",
            vision_inputs.len()
        )
    }

    /// Computes `[T, num_layers * d_ple]` per-layer inputs once per step (`v1.6.1:gemma4.py:868-919`):
    /// `ple = (per_layer_projection_norm(per_layer_model_projection(inputs_embeds) * H^-0.5)
    ///         + embed_tokens_per_layer(clamped_ids) * sqrt(d_ple)) * (1 / sqrt(2))`.
    fn prepare_ple_inputs(
        &self,
        sess: &Session,
        ple: &Gemma4PleGlobalWeights,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let num_layers = self.meta.num_hidden_layers as i32;
        let d_ple = ple.ple_dim;
        let total_cols = num_layers * d_ple;
        let inv_sqrt_h = (self.hidden_size as f32).powf(-0.5);
        let sqrt_ple = (d_ple as f32).sqrt();
        let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;

        // 1. `ple_emb = embed_tokens_per_layer(token_ids) * sqrt(d_ple)` (`[T, L * d_ple]`).
        let tok_src = if self.ple_clamped_uploaded {
            DevicePtr::from_buf(&self.bufs.d_ple_tok_ids)
        } else {
            DevicePtr::from_buf(&self.step_io.d_token_ids)
        };
        ops_tensor::embedding_lookup_fp16(
            tok_src,
            ple.embed_tokens_per_layer,
            DeviceMutPtr::from_buf(&self.bufs.d_ple_all),
            num_tokens,
            total_cols,
            ple.ple_vocab,
            stream,
        )?;
        self.scale_fp16_inplace(
            DeviceMutPtr::from_buf(&self.bufs.d_ple_all),
            num_tokens,
            total_cols,
            sqrt_ple,
            stream,
        )?;

        // 2. `ple_proj = per_layer_model_projection(inputs_embeds) * H^-0.5`, RMSNorm per `[T*L, d_ple]`.
        ops_linear::gemm_fp16(
            sess,
            &OnecatGemmFp16Desc {
                a: self.bufs.d_residual.as_ptr(),
                b: ple.per_layer_model_projection.as_ptr(),
                bias: ptr::null(),
                c: self.bufs.d_ple_proj.as_mut_ptr(),
                m: num_tokens,
                n: total_cols,
                k: self.hidden_size,
                alpha: inv_sqrt_h,
                beta: 0.0,
                out_fp32: false,
                accumulate_fp32: true,
            },
            stream,
        )?;
        self.rms_norm(
            DevicePtr::from_buf(&self.bufs.d_ple_proj),
            ple.per_layer_projection_norm,
            DeviceMutPtr::from_buf(&self.bufs.d_ple_proj),
            num_tokens * num_layers,
            d_ple,
            stream,
        )?;

        // 3. `ple_all = (ple_all + ple_proj) * (1 / sqrt(2))`.
        ops_norm::add_fp16(
            DevicePtr::from_buf(&self.bufs.d_ple_all),
            DevicePtr::from_buf(&self.bufs.d_ple_proj),
            DeviceMutPtr::from_buf(&self.bufs.d_ple_all),
            i64::from(num_tokens) * i64::from(total_cols),
            stream,
        )?;
        self.scale_fp16_inplace(
            DeviceMutPtr::from_buf(&self.bufs.d_ple_all),
            num_tokens,
            total_cols,
            inv_sqrt2,
            stream,
        )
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
                &self.bufs.d_hidden,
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
                DeviceMutPtr::from_buf(&self.bufs.d_workspace),
                self.bufs.d_workspace.len(),
                0,
                0,
                stream,
            )?;
            self.apply_local_logit_softcap_gpu(lm_rows, stream)?;
        }
        Ok(ForwardOutcome::Completed(self.lm_head.logits_ptr()))
    }

    /// Applies exact Gemma 4 `final_logit_softcapping` (`cap * tanh(x / cap)`) in-place on GPU
    /// over local FP16 logits `[num_rows, vocab_local]` so unsharded TP=1, sharded TP>1,
    /// CUDA-Graph capture, non-greedy sampling, and `top_logprobs` all observe exact softcapped
    /// logits with zero host round-trips.
    pub(super) fn apply_local_logit_softcap_gpu(
        &self,
        num_rows: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(cap) = self.meta.final_logit_softcapping.filter(|&c| c > 0.0) else {
            return Ok(());
        };
        if num_rows <= 0 || (!self.lm_head.is_sharded() && self.rank != 0) {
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
                unpadded_vocab_size: self.vocab_size,
                softcap: cap,
                logits_fp32: false,
            },
            stream,
        )
    }

    /// Uploads clamped `[eff_b * (k + 1)]` PLE token IDs (`token_id >= ple_vocab -> 0`) into
    /// `self.bufs.d_ple_tok_ids` for N-gram and Q-only MTP verify rounds so OOB/multimodal IDs
    /// resolve to `embed_tokens_per_layer[0]` identically to normal prefill/decode.
    pub(super) fn upload_clamped_ple_verify_tokens(
        &mut self,
        round: &MtpRoundInput,
        drafts: &[i32],
        eff_b: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.ple_clamped_uploaded = false;
        if let Some(ref ple) = self.ple_global {
            let clamped = build_clamped_ple_verify_tokens(
                &round.last_accepted_tokens,
                drafts,
                round.num_seqs as usize,
                eff_b,
                round.mtp_steps as usize,
                ple.ple_vocab,
            );
            self.bufs
                .d_ple_tok_ids
                .copy_from_host_slice(&clamped, stream)?;
            self.ple_clamped_uploaded = true;
        }
        Ok(())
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
            .ok_or_else(|| anyhow::anyhow!("N-gram drafter not active on Gemma4Rank"))?;
        let actual_b = round.num_seqs as usize;
        let k = round.mtp_steps as usize;
        let k1 = k + 1;
        if actual_b == 0 || k == 0 || k > drafter.steps() {
            bail!(
                "invalid Gemma 4 N-gram verify round: num_seqs={actual_b}, k={k}, max_k={}",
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
        self.upload_clamped_ple_verify_tokens(round, &drafts, eff_b, stream)?;
        let (dst_stride, eff_max_kv_len) = self.step_io.upload_mtp_verify_round(
            round,
            &drafts,
            eff_b,
            use_graph,
            self.bufs.dummy_kv_block,
            self.bufs.block_size,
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

        let out = finish_ngram_verify_lm_head(
            sess,
            comm,
            &self.lm_head,
            &self.bufs.d_hidden,
            &self.bufs.d_workspace,
            (actual_b * k1) as i32,
            round.materialize_logits,
            drafts,
            stream,
        )?;
        if round.materialize_logits {
            self.apply_local_logit_softcap_gpu((actual_b * k1) as i32, stream)?;
        }
        Ok(out)
    }

    pub(super) fn execute_ngram_sync_impl(&mut self, sync: &MtpSyncInput) -> Result<()> {
        if let Some(drafter) = self.ngram_drafter.as_mut() {
            drafter.observe_sync(sync);
        }
        Ok(())
    }
}
