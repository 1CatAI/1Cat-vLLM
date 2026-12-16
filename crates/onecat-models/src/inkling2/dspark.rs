// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Inkling-2-Mini DSpark-7 speculative draft, Markov sampling, target verify & sync.

use std::ptr;

use anyhow::{Result, bail};
use onecat_ops::attention as ops_attention;
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::spec as ops_spec;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, GraphCache, OnecatDtype, OnecatPagedAttnDesc,
    OnecatQkNormRopeKvDesc, OnecatRmsNormDesc, OnecatSpecMarkovDesc, OnecatSplit4WayDesc,
    OnecatStream, P2pLlHandle, Session,
};

use crate::blocks::{all_reduce_add_rms_norm_dense, forward_dense_mlp, require_comm};
use crate::{MtpRoundInput, MtpSyncInput, StepInput};

use super::Inkling2Rank;
use super::sconv::VerifySconvCtx;

impl Inkling2Rank {
    /// Commits prefill target aux features into DSpark's context KV cache and updates per-seq `f_rnn`.
    pub(super) fn dspark_prefill_sync_impl(
        &mut self,
        sess: &Session,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(ref dspark) = self.dspark else {
            return Ok(());
        };
        if input.num_tokens <= 0 {
            return Ok(());
        }
        let swa_slots = self
            .swa_ring
            .as_ref()
            .map(super::swa_ring::SwaRingManager::d_slot_mapping_dev_ptr);
        dspark.commit_context_kv(
            sess,
            DevicePtr::from_buf(&self.step_io.d_positions),
            DevicePtr::from_buf(&self.step_io.d_slot_mapping),
            swa_slots,
            input.num_tokens,
            self.hidden_size,
            DeviceMutPtr::from_buf(&self.d_workspace),
            self.d_workspace.len(),
            stream,
        )?;
        if let Some(ref mk) = dspark.rnn_markov
            && !input.mtp_seq_slots.is_empty()
            && !input.logit_token_indices.is_empty()
        {
            mk.update_seq_f_rnn(
                DevicePtr::from_buf(&dspark.d_aux_taps),
                dspark.max_step_tokens as i32,
                dspark.target_layer_ids.len() as i32,
                dspark.alpha_row_ptr(dspark.layers.len()),
                &input.logit_token_indices,
                &input.mtp_seq_slots,
                self.hidden_size,
                dspark.rms_eps,
                stream,
            )?;
        }
        if let (Some(swa), Some(ds_src), Some(ds_prefix)) = (
            self.swa_ring.as_mut(),
            dspark.swa_kv_arena.as_ref(),
            dspark.prefix_swa_kv_arena.as_ref(),
        ) {
            swa.flush_dspark_prefix_saves(ds_src, ds_prefix, stream)?;
        }
        Ok(())
    }

    /// Runs one DSpark-7 speculative draft + target multi-token verify round.
    pub(super) fn execute_dspark_round_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        _graph_cache: &GraphCache,
        round: &MtpRoundInput,
        _bucket_size: Option<usize>,
        stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        let actual_b = round.num_seqs as usize;
        let k = round.mtp_steps as usize;
        let k1 = k + 1;
        let (draft_block_size, max_b) = {
            let ds = self
                .dspark
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("DSpark drafter not active on Inkling2Rank"))?;
            (ds.draft_block_size, ds.max_batch())
        };
        if actual_b == 0 || actual_b > max_b || k == 0 || k1 > draft_block_size {
            bail!(
                "invalid Inkling2 DSpark round: num_seqs={actual_b} (max={max_b}), k={k}, block={draft_block_size}"
            );
        }

        let ws_ptr = DeviceMutPtr::from_buf(&self.d_workspace);
        let ws_bytes = self.d_workspace.len();
        let total_draft_tokens = actual_b * k1;
        let h = self.hidden_size as usize;

        let mut h_positions = Vec::with_capacity(total_draft_tokens);
        let mut h_seq_lens = Vec::with_capacity(actual_b);
        let mut h_q_start = Vec::with_capacity(actual_b + 1);
        let mut max_kv_len = 0i32;
        h_q_start.push(0i32);
        for (s, &base) in round.base_kv_lens.iter().enumerate().take(actual_b) {
            for j in 0..k1 {
                h_positions.push(base + j as i32);
            }
            let seq_len = base + k1 as i32;
            max_kv_len = max_kv_len.max(seq_len);
            h_seq_lens.push(seq_len);
            h_q_start.push(((s + 1) * k1) as i32);
        }
        let max_blocks = round.max_blocks_per_seq.max(1) as usize;
        let bt_len = actual_b * max_blocks;
        let swa_verify_slots = if let Some(ref mut swa) = self.swa_ring {
            Some(swa.stage_mtp_verify(round, actual_b, max_blocks, stream)?)
        } else {
            None
        };
        let swa_ptrs = self
            .swa_ring
            .as_ref()
            .map(|swa| (swa.d_slot_mapping_ptr(), swa.d_block_table_ptr()));

        {
            let ds = self
                .dspark
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("DSpark drafter missing"))?;
            ds.last_verify_slots.clear();
            ds.last_verify_slots
                .extend_from_slice(&round.verify_slot_mapping[..total_draft_tokens]);
            ds.last_verify_swa_slots.clear();
            if let Some(ref ss) = swa_verify_slots {
                ds.last_verify_swa_slots.extend_from_slice(ss);
            }
            ds.last_verify_positions.clear();
            ds.last_verify_positions.extend_from_slice(&h_positions);
            ds.last_verify_mtp_slots.clear();
            ds.last_verify_mtp_slots
                .extend_from_slice(&round.mtp_seq_slots[..actual_b.min(round.mtp_seq_slots.len())]);
            ds.last_verify_b = actual_b;
            ds.last_verify_k1 = k1;

            ds.d_anchor_ids
                .copy_from_host_slice(&round.last_accepted_tokens[..actual_b], stream)?;
            ds.d_draft_positions
                .copy_from_host_slice(&h_positions, stream)?;
            ds.d_draft_slots
                .copy_from_host_slice(&round.verify_slot_mapping[..total_draft_tokens], stream)?;
            ds.d_draft_block_table
                .copy_from_host_slice(&round.block_table[..bt_len], stream)?;
            ds.d_draft_seq_lens
                .copy_from_host_slice(&h_seq_lens, stream)?;
            ds.d_draft_q_start
                .copy_from_host_slice(&h_q_start, stream)?;

            ops_tensor::embedding_lookup_fp16(
                DevicePtr::from_buf(&ds.d_zero_ids),
                ds.mask_embed,
                DeviceMutPtr::from_buf(&ds.d_residual),
                total_draft_tokens as i32,
                self.hidden_size,
                1,
                stream,
            )?;
            ops_tensor::embedding_lookup_fp16(
                DevicePtr::from_buf(&ds.d_anchor_ids),
                self.embed_tokens,
                DeviceMutPtr::from_buf(&ds.d_anchor_embed),
                actual_b as i32,
                self.hidden_size,
                self.vocab_size,
                stream,
            )?;
            if !self.embed_norm.is_null() {
                ops_norm::rms_norm_fp16(
                    &OnecatRmsNormDesc {
                        input: ds.d_anchor_embed.as_ptr(),
                        weight: self.embed_norm.as_ptr(),
                        output: ds.d_anchor_embed.as_mut_ptr(),
                        num_tokens: actual_b as i32,
                        hidden_size: self.hidden_size,
                        eps: self.rms_eps,
                        gemma_style: self.gemma_rms_norm,
                        ..Default::default()
                    },
                    stream,
                )?;
            }
            let row_bytes = h * 2;
            for s in 0..actual_b {
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf_offset(&ds.d_residual, s * k1 * row_bytes),
                    DevicePtr::from_buf_offset(&ds.d_anchor_embed, s * row_bytes),
                    row_bytes,
                    stream,
                )?;
            }

            let t = total_draft_tokens as i32;
            let q_dim = ds.local_q_heads * ds.head_dim;
            let kv_dim = ds.local_kv_heads * ds.head_dim;
            let softmax_scale = 1.0f32 / (ds.head_dim as f32).sqrt();

            ops_norm::rms_norm_fp16(
                &OnecatRmsNormDesc {
                    input: ds.d_residual.as_ptr(),
                    weight: ds.layers[0].input_layernorm.as_ptr(),
                    output: ds.d_hidden.as_mut_ptr(),
                    num_tokens: t,
                    hidden_size: self.hidden_size,
                    eps: ds.rms_eps,
                    gemma_style: false,
                    ..Default::default()
                },
                stream,
            )?;

            let num_draft_layers = ds.layers.len();
            for li in 0..num_draft_layers {
                let layer = &ds.layers[li];
                layer.qkv_proj.forward(
                    sess,
                    ds.d_hidden.as_ptr(),
                    ds.d_fused_proj.as_mut_ptr(),
                    t,
                    ws_ptr.as_mut_ptr(),
                    ws_bytes,
                    stream,
                )?;
                ops_tensor::split_4way_fp16(
                    &OnecatSplit4WayDesc {
                        src: ds.d_fused_proj.as_ptr(),
                        out0: ds.d_q.as_mut_ptr(),
                        out1: ds.d_k.as_mut_ptr(),
                        out2: ds.d_v.as_mut_ptr(),
                        out3: DeviceMutPtr::null().as_mut_ptr(),
                        num_tokens: t,
                        d0: q_dim,
                        d1: kv_dim,
                        d2: kv_dim,
                        d3: 0,
                    },
                    stream,
                )?;
                let (kv, layer_slots_ptr, layer_bt_ptr) = if layer.is_local {
                    let swa_arena = ds
                        .swa_kv_arena
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("DSpark SWA KV arena missing"))?;
                    let (sp, bp) =
                        swa_ptrs.ok_or_else(|| anyhow::anyhow!("DSpark SWA staging missing"))?;
                    (swa_arena.layer(layer.kv_layer_idx), sp, bp)
                } else {
                    (
                        ds.kv_arena.layer(layer.kv_layer_idx),
                        ds.d_draft_slots.as_ptr() as *const i32,
                        ds.d_draft_block_table.as_ptr() as *const i32,
                    )
                };
                ops_attention::qk_norm_rope_kv_write(
                    &OnecatQkNormRopeKvDesc {
                        q: ds.d_q.as_mut_ptr(),
                        k: ds.d_k.as_mut_ptr(),
                        v: ds.d_v.as_ptr(),
                        q_norm_w: layer.q_norm.as_ptr(),
                        k_norm_w: layer.k_norm.as_ptr(),
                        cos_sin_cache: ds.cos_sin_cache.as_ptr(),
                        positions: ds.d_draft_positions.as_ptr() as *const i32,
                        slot_mapping: layer_slots_ptr,
                        k_cache: kv.k_cache.as_mut_ptr(),
                        v_cache: kv.v_cache.as_mut_ptr(),
                        k_scales: kv.k_scales_mut_ptr(),
                        v_scales: kv.v_scales_mut_ptr(),
                        num_tokens: t,
                        num_q_heads: ds.local_q_heads,
                        num_kv_heads: ds.local_kv_heads,
                        head_dim: ds.head_dim,
                        rotary_dim: ds.head_dim,
                        block_size: ds.kv_arena.block_size,
                        rms_eps: ds.rms_eps,
                        gemma_norm: false,
                        neox_style: true,
                        kv_codec: ds.kv_arena.kv_codec,
                    },
                    stream,
                )?;
                ops_attention::paged_attention(
                    sess,
                    &OnecatPagedAttnDesc {
                        q: ds.d_q.as_ptr(),
                        k_cache: kv.k_cache.as_ptr(),
                        v_cache: kv.v_cache.as_ptr(),
                        k_scales: kv.k_scales_ptr(),
                        v_scales: kv.v_scales_ptr(),
                        block_table: layer_bt_ptr,
                        seq_lens: ds.d_draft_seq_lens.as_ptr() as *const i32,
                        query_start_loc: ds.d_draft_q_start.as_ptr() as *const i32,
                        output: ds.d_attn_out.as_mut_ptr(),
                        workspace: ws_ptr.as_mut_ptr(),
                        workspace_bytes: ws_bytes,
                        num_seqs: actual_b as i32,
                        num_tokens: t,
                        max_q_len: k1 as i32,
                        max_kv_len,
                        max_blocks_per_seq: max_blocks as i32,
                        num_q_heads: ds.local_q_heads,
                        num_kv_heads: ds.local_kv_heads,
                        head_dim: ds.head_dim,
                        block_size: ds.kv_arena.block_size,
                        sliding_window: layer.sliding_window,
                        softmax_scale,
                        kv_codec: ds.kv_arena.kv_codec,
                        is_causal: false,
                    },
                    stream,
                )?;
                layer.o_proj.forward(
                    sess,
                    ds.d_attn_out.as_ptr(),
                    ds.d_hidden.as_mut_ptr(),
                    t,
                    ws_ptr.as_mut_ptr(),
                    ws_bytes,
                    stream,
                )?;
                all_reduce_add_rms_norm_dense(
                    comm,
                    self.tp_size,
                    self.tp_size > 1,
                    &ds.d_hidden,
                    &ds.d_residual,
                    layer.post_attention_layernorm,
                    t,
                    self.hidden_size,
                    ds.rms_eps,
                    false,
                    stream,
                )?;
                forward_dense_mlp(
                    sess,
                    Default::default(),
                    &layer.mlp,
                    self.rank,
                    ds.inter_local,
                    &ds.d_hidden,
                    &ds.d_gate_up,
                    &ds.d_mlp_mid,
                    &ds.d_mlp_aux,
                    t,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
                let next_norm = if li + 1 < num_draft_layers {
                    ds.layers[li + 1].input_layernorm
                } else {
                    ds.final_norm
                };
                all_reduce_add_rms_norm_dense(
                    comm,
                    self.tp_size,
                    self.tp_size > 1,
                    &ds.d_hidden,
                    &ds.d_residual,
                    next_norm,
                    t,
                    self.hidden_size,
                    ds.rms_eps,
                    false,
                    stream,
                )?;
            }
        }

        let drafts = self.sample_dspark_draft_tokens(sess, comm, round, actual_b, k, k1, stream)?;

        let (dst_stride, eff_max_kv_len) = self.step_io.upload_mtp_verify_round(
            round,
            &drafts,
            actual_b,
            false,
            self.kv_arena.dummy_block,
            self.kv_arena.block_size,
            self.dummy_state_slot,
            self.graph_max_kv_len,
            stream,
        )?;
        if dst_stride != max_blocks
            && let Some(ref mut swa) = self.swa_ring
        {
            let _ = swa.stage_mtp_verify(round, actual_b, dst_stride, stream)?;
        }
        let has_sconv = !self.sconv_states.is_empty();
        let vctx = if has_sconv {
            self.d_verify_out_slots
                .copy_from_host_slice(&round.out_state_slots[..total_draft_tokens], stream)?;
            Some(VerifySconvCtx {
                actual_b,
                k1,
                in_slots: &round.state_slots,
                out_slots: &round.out_state_slots,
            })
        } else {
            None
        };
        self.forward_backbone_tokens(
            sess,
            comm,
            actual_b as i32,
            total_draft_tokens as i32,
            k1 as i32,
            eff_max_kv_len,
            dst_stride as i32,
            vctx.as_ref(),
            stream,
        )?;

        self.finish_inkling2_verify_lm_head(
            sess,
            comm,
            total_draft_tokens as i32,
            round.materialize_logits,
            drafts,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn sample_dspark_draft_tokens(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        round: &MtpRoundInput,
        actual_b: usize,
        k: usize,
        k1: usize,
        stream: OnecatStream,
    ) -> Result<Vec<i32>> {
        let has_rnn_markov = self
            .dspark
            .as_ref()
            .is_some_and(|ds| ds.rnn_markov.is_some());
        if has_rnn_markov {
            return self.sample_rnn_markov_drafts(sess, comm, round, actual_b, k, k1, stream);
        }

        let ws_ptr = DeviceMutPtr::from_buf(&self.d_workspace);
        let ws_bytes = self.d_workspace.len();
        let t = (actual_b * k1) as i32;
        let ds = self
            .dspark
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("DSpark drafter missing"))?;

        if let Some(ref mk) = ds.legacy_markov {
            ds.d_markov_prev
                .copy_from_host_slice(&round.last_accepted_tokens[..actual_b], stream)?;
            self.lm_head.project_logits_only(
                sess,
                DevicePtr::from_buf(&ds.d_hidden),
                t,
                ws_ptr,
                ws_bytes,
                32,
                4096,
                stream,
            )?;
            self.apply_logit_softcap_and_mask(t, stream)?;
            let p2p_ll = self.lm_head.p2p_ll_handle();
            if self.tp_size > 1 && !self.lm_head.is_sharded() {
                // Tied/replicated LM head only materializes `d_logits` on rank 0; run multi-step
                // Markov decoding on rank 0 without P2P-LL and broadcast drafted IDs to all ranks.
                if self.rank == 0 {
                    ops_spec::spec_markov_multi_step_bf16(
                        &OnecatSpecMarkovDesc {
                            base_logits_fp16: self.lm_head.d_logits.as_ptr(),
                            markov_embed_fp16: mk.markov_embed.as_ptr(),
                            markov_head_bf16: mk.markov_head_bf16.as_ptr(),
                            prev_or_anchor_tokens: ds.d_markov_prev.as_ptr() as *const i32,
                            draft_out: ds.d_draft_out.as_mut_ptr() as *mut i32,
                            workspace: ds.d_markov_state_ws.as_mut_ptr(),
                            workspace_bytes: ds.d_markov_state_ws.len(),
                            p2p_ll_handle: ptr::null_mut(),
                            num_seqs: actual_b as i32,
                            block_size: k1 as i32,
                            local_vocab: self.vocab_size,
                            full_vocab: self.vocab_size,
                            vocab_start: 0,
                            rank_dim: mk.markov_rank,
                            ..Default::default()
                        },
                        stream,
                    )?;
                }
                ops_comm::broadcast(
                    require_comm(comm, "Inkling2 DSpark markov broadcast")?,
                    DeviceMutPtr::from_buf(&ds.d_draft_out),
                    actual_b * k1 * std::mem::size_of::<i32>(),
                    0,
                    stream,
                )?;
            } else if self.tp_size == 1 || p2p_ll.is_some() {
                let p2p_raw = if self.tp_size > 1 {
                    p2p_ll.map_or(ptr::null_mut(), P2pLlHandle::raw)
                } else {
                    ptr::null_mut()
                };
                ops_spec::spec_markov_multi_step_bf16(
                    &OnecatSpecMarkovDesc {
                        base_logits_fp16: self.lm_head.d_logits.as_ptr(),
                        markov_embed_fp16: mk.markov_embed.as_ptr(),
                        markov_head_bf16: mk.markov_head_bf16.as_ptr(),
                        prev_or_anchor_tokens: ds.d_markov_prev.as_ptr() as *const i32,
                        draft_out: ds.d_draft_out.as_mut_ptr() as *mut i32,
                        workspace: ds.d_markov_state_ws.as_mut_ptr(),
                        workspace_bytes: ds.d_markov_state_ws.len(),
                        p2p_ll_handle: p2p_raw,
                        num_seqs: actual_b as i32,
                        block_size: k1 as i32,
                        local_vocab: self.lm_head.vocab_local,
                        full_vocab: self.vocab_size,
                        vocab_start: self.lm_head.vocab_offset,
                        rank_dim: mk.markov_rank,
                        ..Default::default()
                    },
                    stream,
                )?;
            } else {
                for step in 0..(k1 as i32) {
                    ops_spec::spec_markov_step_local_argmax_bf16(
                        &OnecatSpecMarkovDesc {
                            base_logits_fp16: self.lm_head.d_logits.as_ptr(),
                            markov_embed_fp16: mk.markov_embed.as_ptr(),
                            markov_head_bf16: mk.markov_head_bf16.as_ptr(),
                            prev_or_anchor_tokens: ds.d_markov_prev.as_ptr() as *const i32,
                            out_pair_fp32: ds.d_markov_local_pair.as_mut_ptr() as *mut f32,
                            workspace: ws_ptr.as_mut_ptr(),
                            workspace_bytes: ws_bytes,
                            num_seqs: actual_b as i32,
                            block_size: k1 as i32,
                            step,
                            local_vocab: self.lm_head.vocab_local,
                            full_vocab: self.vocab_size,
                            vocab_start: self.lm_head.vocab_offset,
                            rank_dim: mk.markov_rank,
                            ..Default::default()
                        },
                        stream,
                    )?;
                    let gathered = if self.tp_size > 1 {
                        ops_comm::all_gather(
                            require_comm(comm, "Inkling2 DSpark markov all_gather")?,
                            DevicePtr::from_buf(&ds.d_markov_local_pair),
                            DeviceMutPtr::from_buf(&ds.d_markov_gather_pair),
                            actual_b * 2,
                            OnecatDtype::ONECAT_DTYPE_FP32,
                            stream,
                        )?;
                        DevicePtr::from_buf(&ds.d_markov_gather_pair)
                    } else {
                        DevicePtr::from_buf(&ds.d_markov_local_pair)
                    };
                    ops_spec::spec_markov_pick_global_argmax(
                        &OnecatSpecMarkovDesc {
                            gathered_pairs_fp32: gathered.as_typed_ptr::<f32>(),
                            prev_tokens_inout: ds.d_markov_prev.as_mut_ptr() as *mut i32,
                            draft_out: ds.d_draft_out.as_mut_ptr() as *mut i32,
                            num_seqs: actual_b as i32,
                            tp_size: self.tp_size as i32,
                            block_size: k1 as i32,
                            step,
                            ..Default::default()
                        },
                        stream,
                    )?;
                }
            }
            let mut full_out = vec![0i32; actual_b * k1];
            ds.d_draft_out.copy_to_host_slice(&mut full_out, stream)?;
            ops_mem::stream_sync(stream)?;
            let mut drafts = Vec::with_capacity(actual_b * k);
            for s in 0..actual_b {
                // `sample_from_anchor = false`: mask rows are `1..k1`.
                drafts.extend_from_slice(&full_out[s * k1 + 1..s * k1 + k1]);
            }
            return Ok(drafts);
        }

        self.project_inkling2_logits_and_local_argmax(
            sess,
            DevicePtr::from_buf(&ds.d_hidden),
            t,
            stream,
        )?;
        self.lm_head.finish_greedy_argmax(
            comm,
            t,
            DeviceMutPtr::from_buf(&ds.d_draft_out),
            true,
            true,
            false,
            stream,
        )?;
        let mut full_out = vec![0i32; actual_b * k1];
        ds.d_draft_out.copy_to_host_slice(&mut full_out, stream)?;
        ops_mem::stream_sync(stream)?;
        let mut drafts = Vec::with_capacity(actual_b * k);
        for s in 0..actual_b {
            // `sample_from_anchor = false`: mask rows are `1..k1`.
            drafts.extend_from_slice(&full_out[s * k1 + 1..s * k1 + k1]);
        }
        Ok(drafts)
    }

    /// Post-verify DSpark sync: overwrites accepted token positions in `dspark.kv_arena`
    /// with true DFlare-mixed target context K/V and updates per-seq `f_rnn` at `s * k1 + acc`.
    pub(super) fn execute_dspark_sync_impl(
        &mut self,
        sess: &Session,
        sync: &MtpSyncInput,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(ref dspark) = self.dspark else {
            return Ok(());
        };
        let b = dspark.last_verify_b.min(sync.num_seqs.max(0) as usize);
        let k1 = dspark.last_verify_k1;
        if b == 0 || k1 == 0 {
            return Ok(());
        }
        let total = b * k1;
        let has_swa_ctx =
            dspark.swa_kv_arena.is_some() && dspark.last_verify_swa_slots.len() >= total;
        let mut commit_slots = vec![-1i32; total];
        let mut commit_swa_slots = if has_swa_ctx {
            vec![-1i32; total]
        } else {
            Vec::new()
        };
        let mut commit_pos = vec![0i32; total];
        let mut f_rnn_rows = Vec::with_capacity(b);
        let mut f_rnn_slots = Vec::with_capacity(b);
        for s in 0..b {
            let acc = sync
                .accept_indices
                .get(s)
                .copied()
                .unwrap_or(0)
                .clamp(0, (k1 - 1) as i32) as usize;
            let keep = (acc + 1).min(k1);
            for j in 0..keep {
                let idx = s * k1 + j;
                commit_slots[idx] = dspark.last_verify_slots[idx];
                if has_swa_ctx {
                    commit_swa_slots[idx] = dspark.last_verify_swa_slots[idx];
                }
                commit_pos[idx] = dspark.last_verify_positions[idx];
            }
            f_rnn_rows.push((s * k1 + acc) as i32);
            let slot = sync
                .mtp_seq_slots
                .get(s)
                .copied()
                .or_else(|| dspark.last_verify_mtp_slots.get(s).copied())
                .unwrap_or(-1);
            f_rnn_slots.push(slot);
        }
        dspark
            .d_ctx_slots
            .copy_from_host_slice(&commit_slots, stream)?;
        let swa_ctx_ptr = if has_swa_ctx {
            dspark
                .d_swa_ctx_slots
                .copy_from_host_slice(&commit_swa_slots, stream)?;
            Some(DevicePtr::from_buf(&dspark.d_swa_ctx_slots))
        } else {
            None
        };
        dspark
            .d_ctx_positions
            .copy_from_host_slice(&commit_pos, stream)?;
        dspark.commit_context_kv(
            sess,
            DevicePtr::from_buf(&dspark.d_ctx_positions),
            DevicePtr::from_buf(&dspark.d_ctx_slots),
            swa_ctx_ptr,
            total as i32,
            self.hidden_size,
            DeviceMutPtr::from_buf(&self.d_workspace),
            self.d_workspace.len(),
            stream,
        )?;
        if let Some(ref mk) = dspark.rnn_markov {
            mk.update_seq_f_rnn(
                DevicePtr::from_buf(&dspark.d_aux_taps),
                dspark.max_step_tokens as i32,
                dspark.target_layer_ids.len() as i32,
                dspark.alpha_row_ptr(dspark.layers.len()),
                &f_rnn_rows,
                &f_rnn_slots,
                self.hidden_size,
                dspark.rms_eps,
                stream,
            )?;
        }
        if let Some(ref mut swa) = self.swa_ring {
            swa.commit_mtp_sync(&sync.accept_indices);
        }
        Ok(())
    }
}
