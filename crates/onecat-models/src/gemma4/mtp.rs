// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Gemma 4 Q-Only Multi-Token Prediction (`gemma4_assistant`) Drafter.
//
// Directly ported from `v1.6.1:vllm/model_executor/models/gemma4_mtp.py`:
//   - `pre_projection(concat([embed(tokens) * sqrt(H_backbone), prev_hidden]))`
//   - Q-only KV-shared MTP layers reading K/V directly from backbone's last non-shared
//     sliding/full `KvLayerStorage` (ZERO extra KV cache VRAM!)
//   - Standard RMSNorm + GeGLU MLP + `layer_scalar` + `post_projection` -> LM head argmax.
//
// Zero unsafe. Zero production `.unwrap()/.expect()`.

use std::ptr;

use anyhow::{Result, bail};
use onecat_ops::attention as ops_attention;
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, GraphCache, OnecatGemmFp16Desc,
    OnecatPagedAttnDesc, OnecatQkNormRopeKvDesc, OnecatStream, Session,
};

use crate::blocks::{SpecRoundHelpers, finish_ngram_verify_lm_head};
use crate::{MTP_VERIFY_GRAPH_BASE, MtpRoundInput, MtpSyncInput, StepInput};

use super::Gemma4Rank;
use super::types::Gemma4MtpWeights;

/// Runtime buffers and state for Gemma 4 Q-only MTP speculative decoding.
pub(super) struct Gemma4MtpState {
    pub(super) weights: Gemma4MtpWeights,
    pub(super) steps: usize,
    pub(super) max_batch: usize,
    /// Per-sequence saved backbone hidden state `[max_batch, backbone_hidden_size]` FP16.
    pub(super) d_seq_hidden: DeviceBuffer,
    /// Step scratch buffers for Q-only MTP drafting.
    pub(super) d_token_ids: DeviceBuffer,
    pub(super) d_positions: DeviceBuffer,
    pub(super) d_seq_lens: DeviceBuffer,
    pub(super) d_q_start: DeviceBuffer,
    pub(super) d_embed: DeviceBuffer,
    pub(super) d_concat: DeviceBuffer,
    pub(super) d_draft_res: DeviceBuffer,
    pub(super) d_draft_h: DeviceBuffer,
    pub(super) d_draft_out: DeviceBuffer,
    pub(super) d_draft_tok_out: DeviceBuffer,
}

impl Gemma4MtpState {
    pub(super) fn alloc(
        sess: &Session,
        weights: Gemma4MtpWeights,
        backbone_hidden: usize,
        steps: usize,
        max_batch: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let draft_h = weights.draft_hidden_size as usize;
        let mb = max_batch.max(1);
        Ok(Self {
            weights,
            steps: steps.clamp(1, 7),
            max_batch: mb,
            d_seq_hidden: sess.alloc_zeroed(mb * backbone_hidden * 2, stream)?,
            d_token_ids: sess.alloc_zeroed(mb * 4, stream)?,
            d_positions: sess.alloc_zeroed(mb * 4, stream)?,
            d_seq_lens: sess.alloc_zeroed(mb * 4, stream)?,
            d_q_start: sess.alloc_zeroed((mb + 1) * 4, stream)?,
            d_embed: sess.alloc_buffer(mb * backbone_hidden * 2)?,
            d_concat: sess.alloc_buffer(mb * (2 * backbone_hidden) * 2)?,
            d_draft_res: sess.alloc_buffer(mb * draft_h * 2)?,
            d_draft_h: sess.alloc_buffer(mb * draft_h * 2)?,
            d_draft_out: sess.alloc_buffer(mb * backbone_hidden * 2)?,
            d_draft_tok_out: sess.alloc_zeroed(mb * 4, stream)?,
        })
    }
}

impl Gemma4Rank {
    /// Captures final backbone hidden states after prefill into `mtp.d_seq_hidden[slot]`.
    pub(super) fn gemma4_mtp_prefill_sync(
        &mut self,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(ref mtp) = self.gemma4_mtp else {
            return Ok(());
        };
        let num_seqs = input.num_seqs.max(0) as usize;
        let row_bytes = (self.hidden_size as usize) * 2;
        for s in 0..num_seqs {
            if !input.mtp_produces_output.get(s).copied().unwrap_or(false) {
                continue;
            }
            let slot = input.mtp_seq_slots.get(s).copied().unwrap_or(-1);
            if slot < 0 || (slot as usize) >= mtp.max_batch {
                continue;
            }
            let Some(&src_tok) = input.logit_token_indices.get(s) else {
                continue;
            };
            if src_tok < 0 || src_tok >= input.num_tokens {
                continue;
            }
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(&mtp.d_seq_hidden, (slot as usize) * row_bytes),
                DevicePtr::from_buf_offset(&self.bufs.d_hidden, (src_tok as usize) * row_bytes),
                row_bytes,
                stream,
            )?;
        }
        Ok(())
    }

    /// Executes one full Gemma 4 Q-only MTP speculative Draft (`K` steps) + Target Verify (`K+1`).
    pub(super) fn execute_gemma4_mtp_round(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        round: &MtpRoundInput,
        bucket_size: Option<usize>,
        stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        let (max_k, max_b) = match self.gemma4_mtp.as_ref() {
            Some(m) => (m.steps, m.max_batch),
            None => bail!("Gemma 4 Q-only MTP state not active"),
        };
        let actual_b = round.num_seqs as usize;
        let k = round.mtp_steps as usize;
        let k1 = k + 1;
        if actual_b == 0 || actual_b > max_b || k == 0 || k > max_k {
            bail!(
                "invalid Gemma 4 MTP round: num_seqs={actual_b}, k={k} (max_b={max_b}, max_k={max_k})"
            );
        }

        // 1. Upload block_table for shared-KV Q-only drafting.
        let bt_stride = round.max_blocks_per_seq as usize;
        self.step_io
            .d_block_table
            .copy_from_host_slice(&round.block_table[..actual_b * bt_stride], stream)?;

        // Gather each active sequence's committed hidden state into contiguous `d_draft_out`.
        let row_bytes = (self.hidden_size as usize) * 2;
        if let Some(ref mtp) = self.gemma4_mtp {
            for (b, &slot) in round.mtp_seq_slots.iter().enumerate().take(actual_b) {
                if slot < 0 || (slot as usize) >= mtp.max_batch {
                    bail!(
                        "Gemma 4 MTP slot {slot} out of bounds (max_batch={})",
                        mtp.max_batch
                    );
                }
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf_offset(&mtp.d_draft_out, b * row_bytes),
                    DevicePtr::from_buf_offset(&mtp.d_seq_hidden, (slot as usize) * row_bytes),
                    row_bytes,
                    stream,
                )?;
            }
        }

        // 2. Run K sequential Q-only MTP draft steps reading backbone's committed KV caches!
        let mut cur_tokens = round.last_accepted_tokens[..actual_b].to_vec();
        let mut drafts = vec![0i32; actual_b * k];
        let q_start: Vec<i32> = (0..=actual_b).map(|i| i as i32).collect();
        let mut step_out = vec![0i32; actual_b];

        for step in 0..k {
            let positions: Vec<i32> = (0..actual_b)
                .map(|b| round.base_kv_lens[b] + step as i32)
                .collect();
            let seq_lens: Vec<i32> = (0..actual_b)
                .map(|b| round.base_kv_lens[b].max(1))
                .collect();
            self.run_gemma4_mtp_step(
                sess,
                comm,
                &cur_tokens,
                &positions,
                &seq_lens,
                &q_start,
                round.max_kv_len,
                round.max_blocks_per_seq,
                &mut step_out,
                stream,
            )?;
            for b in 0..actual_b {
                drafts[b * k + step] = step_out[b];
                cur_tokens[b] = step_out[b];
            }
        }

        // 3. Target Verify over `[last_accepted, draft_0..draft_{K-1}]` (`actual_b * (K+1)` tokens).
        let use_graph = k == max_k
            && bucket_size.is_some_and(|b| {
                b >= actual_b
                    && b <= max_b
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

    /// Saves the last accepted verify token's backbone hidden state back into `mtp.d_seq_hidden`.
    pub(super) fn execute_gemma4_mtp_sync(
        &mut self,
        sync: &MtpSyncInput,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(ref mtp) = self.gemma4_mtp else {
            return Ok(());
        };
        let num_seqs = sync.num_seqs.max(0) as usize;
        let k = sync.mtp_steps.max(0) as usize;
        let k1 = k + 1;
        let row_bytes = (self.hidden_size as usize) * 2;
        for s in 0..num_seqs {
            let slot = sync.mtp_seq_slots.get(s).copied().unwrap_or(-1);
            if slot < 0 || (slot as usize) >= mtp.max_batch {
                continue;
            }
            let acc_idx = SpecRoundHelpers::clamped_accept_index(&sync.accept_indices, s, k);
            let src_row = s * k1 + acc_idx;
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(&mtp.d_seq_hidden, (slot as usize) * row_bytes),
                DevicePtr::from_buf_offset(&self.bufs.d_hidden, src_row * row_bytes),
                row_bytes,
                stream,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_gemma4_mtp_step(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        tokens: &[i32],
        positions: &[i32],
        seq_lens: &[i32],
        q_start: &[i32],
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        out_tokens: &mut [i32],
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(ref mtp) = self.gemma4_mtp else {
            bail!("Gemma 4 MTP missing during draft step");
        };
        let b = tokens.len() as i32;
        let h_bb = self.hidden_size;
        let h_dr = mtp.weights.draft_hidden_size;
        let ws_ptr = DeviceMutPtr::from_buf(&self.bufs.d_workspace);
        let ws_bytes = self.bufs.d_workspace.len();

        mtp.d_token_ids.copy_from_host_slice(tokens, stream)?;
        mtp.d_positions.copy_from_host_slice(positions, stream)?;
        mtp.d_seq_lens.copy_from_host_slice(seq_lens, stream)?;
        mtp.d_q_start.copy_from_host_slice(q_start, stream)?;

        // 1. `embed = embed_tokens(tokens) * sqrt(H_backbone)`
        ops_tensor::embedding_lookup_fp16(
            DevicePtr::from_buf(&mtp.d_token_ids),
            self.embed_tokens,
            DeviceMutPtr::from_buf(&mtp.d_embed),
            b,
            h_bb,
            self.vocab_size,
            stream,
        )?;
        self.scale_fp16_inplace(
            DeviceMutPtr::from_buf(&mtp.d_embed),
            b,
            h_bb,
            (h_bb as f32).sqrt(),
            stream,
        )?;

        // 2. `concat([embed, prev_hidden])` -> `pre_projection` -> `d_draft_res [B, h_dr]`
        ops_tensor::tensor_concat2_fp16(
            DevicePtr::from_buf(&mtp.d_embed),
            DevicePtr::from_buf(&mtp.d_draft_out),
            DeviceMutPtr::from_buf(&mtp.d_concat),
            b,
            h_bb,
            stream,
        )?;
        ops_linear::gemm_fp16(
            sess,
            &OnecatGemmFp16Desc {
                a: mtp.d_concat.as_ptr(),
                b: mtp.weights.pre_projection.as_ptr(),
                bias: ptr::null(),
                c: mtp.d_draft_res.as_mut_ptr(),
                m: b,
                n: h_dr,
                k: 2 * h_bb,
                alpha: 1.0,
                beta: 0.0,
                out_fp32: false,
                accumulate_fp32: true,
            },
            stream,
        )?;

        // 3. Q-only MTP decoder layers reading backbone's last non-shared KV storage!
        let numel_dr = i64::from(b) * i64::from(h_dr);
        for layer in &mtp.weights.layers {
            self.rms_norm(
                DevicePtr::from_buf(&mtp.d_draft_res),
                layer.input_layernorm,
                DeviceMutPtr::from_buf(&mtp.d_draft_h),
                b,
                h_dr,
                stream,
            )?;
            layer.q_proj.forward(
                sess,
                mtp.d_draft_h.as_ptr(),
                self.bufs.d_q.as_mut_ptr(),
                b,
                ws_ptr.as_mut_ptr(),
                ws_bytes,
                stream,
            )?;
            let kv_arena = self.bufs.kv_arena(layer.kind)?;
            let kv = kv_arena.layer(layer.kv_arena_slot_idx);
            let cos_sin = self.bufs.cos_sin(layer.kind);
            ops_attention::qk_norm_rope_kv_write(
                &OnecatQkNormRopeKvDesc {
                    q: self.bufs.d_q.as_mut_ptr(),
                    k: ptr::null_mut(),
                    v: ptr::null(),
                    q_norm_w: layer.q_norm.as_ptr(),
                    k_norm_w: ptr::null(),
                    cos_sin_cache: cos_sin.as_ptr(),
                    positions: mtp.d_positions.as_ptr() as *const i32,
                    slot_mapping: ptr::null(),
                    k_cache: ptr::null_mut(),
                    v_cache: ptr::null_mut(),
                    k_scales: ptr::null_mut(),
                    v_scales: ptr::null_mut(),
                    num_tokens: b,
                    num_q_heads: self.local_q_heads,
                    num_kv_heads: 0,
                    head_dim: layer.head_dim,
                    rotary_dim: layer.head_dim,
                    block_size: kv_arena.block_size,
                    rms_eps: self.rms_eps,
                    gemma_norm: false,
                    neox_style: true,
                    kv_codec: kv_arena.kv_codec,
                },
                stream,
            )?;
            ops_attention::paged_attention(
                sess,
                &OnecatPagedAttnDesc {
                    q: self.bufs.d_q.as_ptr(),
                    k_cache: kv.k_cache.as_ptr(),
                    v_cache: kv.v_cache.as_ptr(),
                    k_scales: kv.k_scales_ptr(),
                    v_scales: kv.v_scales_ptr(),
                    block_table: self.step_io.d_block_table.as_ptr() as *const i32,
                    seq_lens: mtp.d_seq_lens.as_ptr() as *const i32,
                    query_start_loc: mtp.d_q_start.as_ptr() as *const i32,
                    output: self.bufs.d_attn_out.as_mut_ptr(),
                    workspace: ws_ptr.as_mut_ptr(),
                    workspace_bytes: ws_bytes,
                    num_seqs: b,
                    num_tokens: b,
                    max_q_len: 1,
                    max_kv_len,
                    max_blocks_per_seq,
                    num_q_heads: self.local_q_heads,
                    num_kv_heads: layer.local_kv_heads,
                    head_dim: layer.head_dim,
                    block_size: kv_arena.block_size,
                    sliding_window: layer.sliding_window,
                    softmax_scale: 1.0,
                    kv_codec: kv_arena.kv_codec,
                    is_causal: true,
                },
                stream,
            )?;
            layer.o_proj.forward(
                sess,
                self.bufs.d_attn_out.as_ptr(),
                mtp.d_draft_h.as_mut_ptr(),
                b,
                ws_ptr.as_mut_ptr(),
                ws_bytes,
                stream,
            )?;
            self.tp_all_reduce_fp16(
                comm,
                DeviceMutPtr::from_buf(&mtp.d_draft_h),
                b,
                h_dr,
                stream,
            )?;
            self.rms_norm(
                DevicePtr::from_buf(&mtp.d_draft_h),
                layer.post_attention_layernorm,
                DeviceMutPtr::from_buf(&mtp.d_draft_h),
                b,
                h_dr,
                stream,
            )?;
            ops_norm::add_fp16(
                DevicePtr::from_buf(&mtp.d_draft_h),
                DevicePtr::from_buf(&mtp.d_draft_res),
                DeviceMutPtr::from_buf(&mtp.d_draft_res),
                numel_dr,
                stream,
            )?;

            self.rms_norm(
                DevicePtr::from_buf(&mtp.d_draft_res),
                layer.pre_feedforward_layernorm,
                DeviceMutPtr::from_buf(&mtp.d_draft_h),
                b,
                h_dr,
                stream,
            )?;
            self.forward_dense_geglu_mlp(
                sess,
                &layer.mlp,
                layer.mlp_inter_local,
                DevicePtr::from_buf(&mtp.d_draft_h),
                DeviceMutPtr::from_buf(&mtp.d_draft_h),
                b,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
            self.tp_all_reduce_fp16(
                comm,
                DeviceMutPtr::from_buf(&mtp.d_draft_h),
                b,
                h_dr,
                stream,
            )?;
            self.rms_norm(
                DevicePtr::from_buf(&mtp.d_draft_h),
                layer.post_feedforward_layernorm,
                DeviceMutPtr::from_buf(&mtp.d_draft_h),
                b,
                h_dr,
                stream,
            )?;
            ops_norm::add_fp16(
                DevicePtr::from_buf(&mtp.d_draft_h),
                DevicePtr::from_buf(&mtp.d_draft_res),
                DeviceMutPtr::from_buf(&mtp.d_draft_res),
                numel_dr,
                stream,
            )?;
            self.scale_fp16_inplace(
                DeviceMutPtr::from_buf(&mtp.d_draft_res),
                b,
                h_dr,
                layer.layer_scalar,
                stream,
            )?;
        }

        // 4. `norm` -> `post_projection` -> `lm_head` greedy argmax -> `out_tokens`
        self.rms_norm(
            DevicePtr::from_buf(&mtp.d_draft_res),
            mtp.weights.final_norm,
            DeviceMutPtr::from_buf(&mtp.d_draft_h),
            b,
            h_dr,
            stream,
        )?;
        ops_linear::gemm_fp16(
            sess,
            &OnecatGemmFp16Desc {
                a: mtp.d_draft_h.as_ptr(),
                b: mtp.weights.post_projection.as_ptr(),
                bias: ptr::null(),
                c: mtp.d_draft_out.as_mut_ptr(),
                m: b,
                n: h_bb,
                k: h_dr,
                alpha: 1.0,
                beta: 0.0,
                out_fp32: false,
                accumulate_fp32: true,
            },
            stream,
        )?;
        self.lm_head.project_and_local_argmax(
            sess,
            DevicePtr::from_buf(&mtp.d_draft_out),
            b,
            ws_ptr,
            ws_bytes,
            0,
            0,
            stream,
        )?;
        self.lm_head.finish_greedy_argmax(
            comm,
            b,
            DeviceMutPtr::from_buf(&mtp.d_draft_tok_out),
            true,
            true,
            false,
            stream,
        )?;
        mtp.d_draft_tok_out.copy_to_host_slice(out_tokens, stream)?;
        ops_mem::stream_sync(stream)
    }
}
