// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 DSpark5 speculative drafter: aux capture, ctx KV commit, & 5-token draft.

use std::ptr;
use std::sync::Arc;

use anyhow::{Result, bail};
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::mhc as ops_mhc;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::spec as ops_spec;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, Event, OnecatDtype, OnecatHcCollapseExpandDesc,
    OnecatRmsNormDesc, OnecatSpecDraftAttnDesc, OnecatSpecDraftPrepDesc, OnecatSpecMarkovDesc,
    OnecatStream, P2pLlHandle, Session,
};

use crate::StepInput;
use crate::blocks::require_comm;

use super::DeepseekV41Rank;
use super::types::{
    DSPARK_AUX_MAX_TOKS, DSPARK_BLOCK_SIZE, DSPARK_MAX_DRAFT_BATCH, DSPARK_META_OFF_ANCHORS,
    DSPARK_META_OFF_MARKOV_PREV, DSPARK_META_OFF_POSITIONS, DSPARK_META_OFF_SLOTS,
    DSPARK_META_OFF_TOKENS, DSPARK_NOISE_TOKEN_ID, DSPARK_NUM_EXPERTS, DSPARK_RING_LEN,
    DSPARK_TOP_K, DSV41_RMS_EPS, DSV41_SLIDING_WINDOW, DsparkDraftTicket, linear_forward_fast,
};

pub(super) const fn dspark_trimmed_graph_key(batch_size: usize, draft_steps: usize) -> usize {
    1024 + draft_steps * 64 + batch_size
}

impl DeepseekV41Rank {
    /// Configures target aux feature capture for an eager prefill chunk (last <=128 tokens/seq).
    /// Returns `(ctx_slots, ctx_positions)` to pass to `dspark_commit_context_kv` right after forward.
    pub fn dspark_prepare_prefill_aux(
        &mut self,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        let Some(dspark) = &mut self.dspark else {
            return Ok((Vec::new(), Vec::new()));
        };
        let mut src_indices = Vec::new();
        let mut ctx_slots = Vec::new();
        let mut ctx_positions = Vec::new();
        let per_seq_cap = (DSPARK_AUX_MAX_TOKS / (input.num_seqs.max(1) as usize))
            .min(DSV41_SLIDING_WINDOW as usize)
            .max(1);
        for s in 0..(input.num_seqs as usize) {
            let first = input.query_start_loc[s] as usize;
            let end = input.query_start_loc[s + 1] as usize;
            if end <= first {
                continue;
            }
            let slot = input
                .state_slots
                .get(s)
                .copied()
                .unwrap_or(self.dummy_state_slot);
            let keep_start = end.saturating_sub(per_seq_cap).max(first);
            for (tok, &pos) in input
                .positions
                .iter()
                .enumerate()
                .take(end)
                .skip(keep_start)
            {
                if src_indices.len() >= DSPARK_AUX_MAX_TOKS {
                    break;
                }
                src_indices.push(tok as i32);
                ctx_slots.push(slot);
                ctx_positions.push(pos);
            }
        }
        let count = src_indices.len();
        if count > 0 {
            dspark
                .d_aux_src_idx
                .copy_from_host_slice(&src_indices, stream)?;
        }
        dspark.aux_capture_count = count as i32;
        dspark.aux_capture_direct = false;
        Ok((ctx_slots, ctx_positions))
    }

    /// Disables target aux capture for standard non-speculative steps.
    pub fn dspark_clear_aux_capture(&mut self) {
        if let Some(dspark) = &mut self.dspark {
            dspark.aux_capture_count = 0;
            dspark.aux_capture_direct = false;
        }
    }

    /// Enables direct aux capture of `[0..num_tokens]` for eager verify steps on Stage 3.
    pub fn dspark_set_direct_aux_capture(&mut self, num_tokens: i32) {
        if let Some(dspark) = &mut self.dspark {
            dspark.aux_capture_count = num_tokens.min(DSPARK_AUX_MAX_TOKS as i32);
            dspark.aux_capture_direct = num_tokens > 0;
        }
    }

    pub(super) fn run_dspark_ctx_commit_raw(
        &self,
        sess: &Session,
        count: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(dspark) = &self.dspark else {
            return Ok(());
        };
        let ws_ptr = DeviceMutPtr::from_buf(&self.d_workspace);
        let ws_bytes = self.d_workspace.len();

        linear_forward_fast(
            &dspark.main_proj,
            sess,
            DevicePtr::from_buf(&dspark.d_aux_cat),
            DeviceMutPtr::from_buf(&self.d_block_in),
            count,
            ws_ptr,
            ws_bytes,
            stream,
        )?;
        ops_norm::rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: self.d_block_in.as_ptr(),
                weight: dspark.main_norm.as_ptr(),
                output: self.d_block_in.as_mut_ptr(),
                num_tokens: count,
                hidden_size: self.hidden_size,
                eps: DSV41_RMS_EPS,
                gemma_style: false,
                ..Default::default()
            },
            stream,
        )?;
        let rope_ptr = DevicePtr::from_buf(&self.window_rope_cache);
        for (li, layer) in dspark.layers.iter().enumerate() {
            linear_forward_fast(
                &layer.wkv,
                sess,
                DevicePtr::from_buf(&self.d_block_in),
                DeviceMutPtr::from_buf(&self.d_kv_latent),
                count,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
            ops_spec::spec_ctx_prep_ring_fp16(
                &OnecatSpecDraftPrepDesc {
                    kv_raw_fp16: self.d_kv_latent.as_ptr(),
                    kv_norm_w_fp16: layer.kv_norm.as_ptr(),
                    out_kv_fp16: dspark.ctx_rings[li].as_mut_ptr(),
                    cos_sin_cache: rope_ptr.as_typed_ptr::<f32>(),
                    state_slots: DevicePtr::from_buf(&dspark.d_ctx_slots).as_typed_ptr::<i32>(),
                    positions: DevicePtr::from_buf(&dspark.d_ctx_positions).as_typed_ptr::<i32>(),
                    count,
                    head_dim: self.head_dim,
                    ring_len: DSPARK_RING_LEN,
                    max_position: self.max_rope_pos,
                    norm_eps: DSV41_RMS_EPS,
                    ..Default::default()
                },
                stream,
            )?;
        }
        Ok(())
    }

    /// Pre-stages verify context KV metadata (`d_ctx_slots`, `d_ctx_positions`) BEFORE the
    /// Stage-3 verify forward graph runs (zero extra sync; overlapped with Stage 2).
    /// Writing all `verify_k <= 6` positions into the 256-entry ring is 100% bit-exact because
    /// draft attention only reads `[anchor_pos - 128 .. anchor_pos - 1]` and `128 + 5 < 256`.
    pub fn dspark_stage_verify_ctx_meta(
        &mut self,
        input: &StepInput,
        verify_k: usize,
        stream: OnecatStream,
    ) -> Result<usize> {
        let b = input.num_seqs.max(0) as usize;
        let count = (b * verify_k).min(DSPARK_AUX_MAX_TOKS);
        if count == 0 || self.dspark.is_none() {
            return Ok(0);
        }
        let run_count = self
            .dspark_ref()?
            .ctx_runner
            .select_bucket(count)
            .unwrap_or(count);
        {
            let dspark = self.dspark_mut()?;
            let mut idx = 0usize;
            for s in 0..b {
                let slot = input.state_slots.get(s).copied().unwrap_or(-1);
                let base = s * verify_k;
                for j in 0..verify_k {
                    if idx >= count {
                        break;
                    }
                    dspark.h_ctx_slots[idx] = slot;
                    dspark.h_ctx_positions[idx] =
                        input.positions.get(base + j).copied().unwrap_or(0);
                    idx += 1;
                }
            }
            for i in idx..run_count {
                dspark.h_ctx_slots[i] = -1;
                dspark.h_ctx_positions[i] = 0;
            }
            dspark
                .d_ctx_slots
                .copy_from_host_slice(&dspark.h_ctx_slots[..run_count], stream)?;
            dspark
                .d_ctx_positions
                .copy_from_host_slice(&dspark.h_ctx_positions[..run_count], stream)?;
        }
        Ok(count)
    }

    /// Launches the pre-staged `ctx_commit` CUDA Graph immediately after the verify forward graph
    /// on `stream` with ZERO host sync, overlapping GPU context KV commit with `copy_stream`
    /// verify-token D2H + CPU greedy accept + draft metadata packing!
    pub fn dspark_launch_staged_ctx_commit(
        &self,
        sess: &Session,
        count: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if count == 0 || self.dspark.is_none() {
            return Ok(());
        }
        if let Some(bucket) = self.dspark_ref()?.ctx_runner.select_bucket(count) {
            self.dspark_ref()?
                .ctx_runner
                .launch_bucket(bucket, stream)?;
        } else {
            self.run_dspark_ctx_commit_raw(sess, count as i32, stream)?;
        }
        Ok(())
    }

    /// Projects captured `[count, 3 * 5120]` target aux features through `main_proj` -> `main_norm`
    /// -> 3x `(wkv -> kv_norm -> window_rope -> FP8 QDQ -> ctx_ring[slot, pos % 256])`.
    /// Entries with `state_slots[i] < 0` are cleanly skipped on GPU!
    pub fn dspark_commit_context_kv(
        &mut self,
        sess: &Session,
        state_slots: &[i32],
        positions: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        let count = state_slots
            .len()
            .min(positions.len())
            .min(DSPARK_AUX_MAX_TOKS);
        if count == 0 || self.dspark.is_none() {
            return Ok(());
        }
        let use_bucket = self.dspark_ref()?.ctx_runner.select_bucket(count);
        let run_count = use_bucket.unwrap_or(count);
        {
            let dspark = self.dspark_mut()?;
            dspark.h_ctx_slots[..count].copy_from_slice(&state_slots[..count]);
            dspark.h_ctx_positions[..count].copy_from_slice(&positions[..count]);
            for i in count..run_count {
                dspark.h_ctx_slots[i] = -1;
                dspark.h_ctx_positions[i] = 0;
            }
            dspark
                .d_ctx_slots
                .copy_from_host_slice(&dspark.h_ctx_slots[..run_count], stream)?;
            dspark
                .d_ctx_positions
                .copy_from_host_slice(&dspark.h_ctx_positions[..run_count], stream)?;
        }
        if let Some(bucket) = use_bucket {
            self.dspark_ref()?
                .ctx_runner
                .launch_bucket(bucket, stream)?;
        } else {
            self.run_dspark_ctx_commit_raw(sess, count as i32, stream)?;
        }
        Ok(())
    }

    pub(super) fn run_dspark_draft_forward_raw(
        &self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        batch_size: usize,
        draft_steps: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let dspark = self
            .dspark
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("DSpark5 drafter not loaded"))?;
        let b = batch_size as i32;
        let t = (batch_size * DSPARK_BLOCK_SIZE) as i32;
        let steps = draft_steps.clamp(1, DSPARK_BLOCK_SIZE);
        let ws_ptr = DeviceMutPtr::from_buf(&self.d_workspace);
        let ws_bytes = self.d_workspace.len();
        let hidden_elems = (t as usize) * (self.hidden_size as usize);
        let softmax_scale = (self.head_dim as f32).sqrt().recip();
        let rope_ptr = DevicePtr::from_buf(&self.window_rope_cache);

        ops_tensor::embedding_lookup_fp16(
            dspark.draft_tokens_ptr(),
            dspark.embed_tokens,
            DeviceMutPtr::from_buf(&self.d_block_in),
            t,
            self.hidden_size,
            self.vocab_size,
            stream,
        )?;
        ops_mhc::hc_init_fp32(
            DevicePtr::from_buf(&self.d_block_in),
            DeviceMutPtr::from_buf(&self.d_hidden_fp32),
            DeviceMutPtr::from_buf(&self.d_pre_a),
            t,
            self.hidden_size,
            stream,
        )?;

        let mut attn_mhc_precomputed = false;
        for (li, layer) in dspark.layers.iter().enumerate() {
            if !attn_mhc_precomputed {
                self.run_mhc_mixes(
                    &layer.hc_attn,
                    DeviceMutPtr::from_buf(&self.d_pre_b),
                    t,
                    stream,
                )?;
                ops_mhc::hc_collapse_norm_fp16(
                    &OnecatHcCollapseExpandDesc {
                        hidden_fp32: DevicePtr::from_buf(&self.d_hidden_fp32).as_typed_ptr::<f32>(),
                        pre_fp32: DevicePtr::from_buf(&self.d_pre_a).as_typed_ptr::<f32>(),
                        norm_w_fp16: layer.attn_norm.as_ptr(),
                        out_fp16: self.d_block_in.as_mut_ptr(),
                        num_tokens: t,
                        hidden_size: self.hidden_size,
                        eps: DSV41_RMS_EPS,
                        ..Default::default()
                    },
                    stream,
                )?;
            }

            self.run_mla_qkv_proj(
                sess,
                &layer.wq_a,
                layer.q_norm,
                &layer.wq_b,
                &layer.wkv,
                t,
                stream,
            )?;
            ops_spec::spec_draft_prep_fp16(
                &OnecatSpecDraftPrepDesc {
                    q_inout: self.d_q_full.as_mut_ptr(),
                    kv_raw_fp16: self.d_kv_latent.as_ptr(),
                    kv_norm_w_fp16: layer.kv_norm.as_ptr(),
                    out_kv_fp16: dspark.d_draft_query_kv.as_mut_ptr(),
                    cos_sin_cache: rope_ptr.as_typed_ptr::<f32>(),
                    positions: dspark.draft_positions_ptr().as_typed_ptr::<i32>(),
                    count: t,
                    num_q_heads: self.local_q_heads,
                    head_dim: self.head_dim,
                    max_position: self.max_rope_pos,
                    norm_eps: DSV41_RMS_EPS,
                    ..Default::default()
                },
                stream,
            )?;
            ops_spec::spec_draft_attn_invrope_fp16(
                sess,
                &OnecatSpecDraftAttnDesc {
                    q_fp16: self.d_q_full.as_ptr(),
                    ring_fp16: dspark.ctx_rings[li].as_ptr(),
                    query_kv_fp16: dspark.d_draft_query_kv.as_ptr(),
                    state_slots: dspark.draft_slots_ptr().as_typed_ptr::<i32>(),
                    anchor_positions: dspark.draft_anchors_ptr().as_typed_ptr::<i32>(),
                    attn_sink_fp32: layer.attn_sink.as_typed_ptr::<f32>(),
                    cos_sin_cache: rope_ptr.as_typed_ptr::<f32>(),
                    out_fp16: self.d_attn_out.as_mut_ptr(),
                    num_seqs: b,
                    block_size: DSPARK_BLOCK_SIZE as i32,
                    ring_len: DSPARK_RING_LEN,
                    num_q_heads: self.local_q_heads,
                    head_dim: self.head_dim,
                    max_position: self.max_rope_pos,
                    softmax_scale,
                },
                stream,
            )?;

            self.run_grouped_wo_a(sess, &layer.wo_a, t, stream)?;
            linear_forward_fast(
                &layer.wo_b,
                sess,
                DevicePtr::from_buf(&self.d_o_mid),
                DeviceMutPtr::from_buf(&self.d_block_out_fp16),
                t,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
            let fuse_ll_ar_mhc = self.can_fuse_ll_ar_mhc(tp_comm, t);
            let fused_ar_comm = fuse_ll_ar_mhc.then_some(tp_comm).flatten();
            if self.tp_size > 1 && !fuse_ll_ar_mhc {
                ops_comm::all_reduce(
                    require_comm(tp_comm, "DSpark5 attn all_reduce")?,
                    DevicePtr::from_buf(&self.d_block_out_fp16),
                    DeviceMutPtr::from_buf(&self.d_block_out_fp16),
                    hidden_elems,
                    OnecatDtype::ONECAT_DTYPE_FP16,
                    stream,
                )?;
            }

            self.run_mhc_transition(
                fused_ar_comm,
                DevicePtr::from_buf(&self.d_block_out_fp16),
                DevicePtr::from_buf(&self.d_pre_b),
                layer.ffn_norm,
                &layer.hc_ffn,
                DeviceMutPtr::from_buf(&self.d_pre_a),
                t,
                false,
                stream,
            )?;

            // P0-2: Async-overlapped FP8 shared expert on `shared_stream` + QPN MXFP4 MoE!
            let can_fuse_next = li + 1 < dspark.layers.len();
            let fuse_moe_ar = can_fuse_next && fuse_ll_ar_mhc;
            self.run_moe_block(
                sess,
                tp_comm,
                &layer.moe,
                DSPARK_NUM_EXPERTS,
                DSPARK_TOP_K,
                t,
                hidden_elems,
                fuse_moe_ar,
                stream,
            )?;

            if can_fuse_next {
                let next_layer = &dspark.layers[li + 1];
                self.run_mhc_transition(
                    fuse_moe_ar.then_some(tp_comm).flatten(),
                    DevicePtr::from_buf(&self.d_block_out_fp32),
                    DevicePtr::from_buf(&self.d_pre_a),
                    next_layer.attn_norm,
                    &next_layer.hc_attn,
                    DeviceMutPtr::from_buf(&self.d_pre_b),
                    t,
                    true,
                    stream,
                )?;
                attn_mhc_precomputed = true;
            } else {
                ops_mhc::hc_expand_fp32(
                    &OnecatHcCollapseExpandDesc {
                        block_out: self.d_block_out_fp32.as_ptr(),
                        hidden_inout_fp32: DeviceMutPtr::from_buf(&self.d_hidden_fp32)
                            .as_typed_mut_ptr::<f32>(),
                        post_fp32: DevicePtr::from_buf(&self.d_post_fp32).as_typed_ptr::<f32>(),
                        comb_fp32: DevicePtr::from_buf(&self.d_comb_fp32).as_typed_ptr::<f32>(),
                        num_tokens: t,
                        hidden_size: self.hidden_size,
                        block_out_fp32: true,
                        ..Default::default()
                    },
                    stream,
                )?;
                attn_mhc_precomputed = false;
            }
        }

        // Final collapse + reuse Stage 3's vocab-sharded lm_head -> [B*steps, vocab_local] FP16.
        // Under Track B dynamic widths (`steps < 5`), compact only the needed `steps` rows per seq
        // into `d_block_in` so `lm_head` and persistent Markov skip unused trailing draft slots!
        ops_mhc::hc_collapse_norm_fp16(
            &OnecatHcCollapseExpandDesc {
                hidden_fp32: DevicePtr::from_buf(&self.d_hidden_fp32).as_typed_ptr::<f32>(),
                pre_fp32: DevicePtr::from_buf(&self.d_pre_a).as_typed_ptr::<f32>(),
                norm_w_fp16: dspark.final_norm.as_ptr(),
                out_fp16: self.d_block_out_fp16.as_mut_ptr(),
                num_tokens: t,
                hidden_size: self.hidden_size,
                eps: DSV41_RMS_EPS,
                ..Default::default()
            },
            stream,
        )?;
        let (lm_in_ptr, lm_rows) = if steps < DSPARK_BLOCK_SIZE {
            let row_bytes = (self.hidden_size as usize) * 2;
            let keep_bytes = steps * row_bytes;
            let src_stride = DSPARK_BLOCK_SIZE * row_bytes;
            for s in 0..batch_size {
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf_offset(&self.d_block_in, s * keep_bytes),
                    DevicePtr::from_buf_offset(&self.d_block_out_fp16, s * src_stride),
                    keep_bytes,
                    stream,
                )?;
            }
            (
                DevicePtr::from_buf(&self.d_block_in),
                (batch_size * steps) as i32,
            )
        } else {
            (DevicePtr::from_buf(&self.d_block_out_fp16), t)
        };
        self.lm_head.project_qpn8_logits_only(
            sess, lm_in_ptr, lm_rows, ws_ptr, ws_bytes, 0, 4096, stream,
        )?;

        // `steps` sequential Markov rank-256 transition steps (1..=5):
        // Fast path: 1 single persistent kernel launch with inline 1-hop NVLink P2P-LL
        // TP4 top-1 exchange (replaces 20 kernel launches + 5x 2-RTT AllGathers!).
        let p2p_ll = self.lm_head.p2p_ll_handle();
        let steps_i32 = steps as i32;
        if self.tp_size == 1 || p2p_ll.is_some() {
            let p2p_raw = if self.tp_size > 1 {
                p2p_ll.map_or(ptr::null_mut(), P2pLlHandle::raw)
            } else {
                ptr::null_mut()
            };
            ops_spec::spec_markov_multi_step_bf16(
                &OnecatSpecMarkovDesc {
                    base_logits_fp16: self.lm_head.d_logits.as_ptr(),
                    markov_embed_fp16: dspark.markov_embed.as_ptr(),
                    markov_head_bf16: dspark.markov_head_bf16.as_ptr(),
                    prev_or_anchor_tokens: dspark.markov_prev_ptr().as_typed_ptr::<i32>(),
                    draft_out: DeviceMutPtr::from_buf(&dspark.d_draft_out)
                        .as_typed_mut_ptr::<i32>(),
                    workspace: dspark.d_markov_state_ws.as_mut_ptr(),
                    workspace_bytes: dspark.d_markov_state_ws.len(),
                    p2p_ll_handle: p2p_raw,
                    num_seqs: b,
                    block_size: steps_i32,
                    local_vocab: self.lm_head.vocab_local,
                    full_vocab: self.vocab_size,
                    vocab_start: self.lm_head.vocab_offset,
                    ..Default::default()
                },
                stream,
            )?;
        } else {
            for step in 0..steps_i32 {
                ops_spec::spec_markov_step_local_argmax_bf16(
                    &OnecatSpecMarkovDesc {
                        base_logits_fp16: self.lm_head.d_logits.as_ptr(),
                        markov_embed_fp16: dspark.markov_embed.as_ptr(),
                        markov_head_bf16: dspark.markov_head_bf16.as_ptr(),
                        prev_or_anchor_tokens: dspark.markov_prev_ptr().as_typed_ptr::<i32>(),
                        out_pair_fp32: DeviceMutPtr::from_buf(&dspark.d_markov_local_pair)
                            .as_typed_mut_ptr::<f32>(),
                        workspace: ws_ptr.as_mut_ptr(),
                        workspace_bytes: ws_bytes,
                        num_seqs: b,
                        block_size: steps_i32,
                        step,
                        local_vocab: self.lm_head.vocab_local,
                        full_vocab: self.vocab_size,
                        vocab_start: self.lm_head.vocab_offset,
                        ..Default::default()
                    },
                    stream,
                )?;
                let gathered_ptr = if self.tp_size > 1 {
                    ops_comm::all_gather(
                        require_comm(tp_comm, "DSpark5 markov all_gather")?,
                        DevicePtr::from_buf(&dspark.d_markov_local_pair),
                        DeviceMutPtr::from_buf(&dspark.d_markov_gather_pair),
                        batch_size * 2,
                        OnecatDtype::ONECAT_DTYPE_FP32,
                        stream,
                    )?;
                    DevicePtr::from_buf(&dspark.d_markov_gather_pair)
                } else {
                    DevicePtr::from_buf(&dspark.d_markov_local_pair)
                };
                ops_spec::spec_markov_pick_global_argmax(
                    &OnecatSpecMarkovDesc {
                        gathered_pairs_fp32: gathered_ptr.as_typed_ptr::<f32>(),
                        prev_tokens_inout: dspark.markov_prev_mut_ptr().as_typed_mut_ptr::<i32>(),
                        draft_out: DeviceMutPtr::from_buf(&dspark.d_draft_out)
                            .as_typed_mut_ptr::<i32>(),
                        num_seqs: b,
                        tp_size: self.tp_size as i32,
                        block_size: steps_i32,
                        step,
                        ..Default::default()
                    },
                    stream,
                )?;
            }
        }
        Ok(())
    }

    /// Stages coalesced draft metadata, optionally records `ev_meta_done` right after H2D,
    /// launches the `DSpark5` draft CUDA Graph (or trimmed `draft_steps` graph / eager fallback),
    /// and enqueues rank-0 double-buffered async `copy_stream` D2H WITHOUT calling `stream_sync`.
    #[allow(clippy::too_many_arguments)]
    pub fn dspark_enqueue_draft_5(
        &mut self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        anchor_tokens: &[i32],
        anchor_positions: &[i32],
        state_slots: &[i32],
        draft_steps: usize,
        stream: OnecatStream,
        ev_meta_done: Option<&Event>,
    ) -> Result<Option<DsparkDraftTicket>> {
        let actual_b = anchor_tokens.len();
        if actual_b == 0 || self.dspark.is_none() {
            return Ok(None);
        }
        if actual_b > DSPARK_MAX_DRAFT_BATCH {
            bail!(
                "dspark_draft_5 batch {actual_b} exceeds max {}",
                DSPARK_MAX_DRAFT_BATCH
            );
        }
        let req_steps = draft_steps.clamp(1, DSPARK_BLOCK_SIZE);
        let dummy_slot = self.dummy_state_slot;
        let use_bucket = self.dspark_ref()?.draft_runner.select_bucket(actual_b);
        let run_b = use_bucket.unwrap_or(actual_b);
        let (launch_key, eff_steps) = match use_bucket {
            Some(b) if req_steps < DSPARK_BLOCK_SIZE => {
                let tk = dspark_trimmed_graph_key(b, req_steps);
                if self.dspark_ref()?.draft_runner.has_bucket(tk) {
                    (Some(tk), req_steps)
                } else {
                    (Some(b), DSPARK_BLOCK_SIZE)
                }
            }
            Some(b) => (Some(b), DSPARK_BLOCK_SIZE),
            None => (None, req_steps),
        };

        let is_rank0 = self.rank == 0;
        {
            let dspark = self.dspark_mut()?;
            for s in 0..actual_b {
                let tok = anchor_tokens[s];
                let pos = anchor_positions[s];
                dspark.h_draft_meta[DSPARK_META_OFF_SLOTS + s] = state_slots[s];
                dspark.h_draft_meta[DSPARK_META_OFF_ANCHORS + s] = pos;
                dspark.h_draft_meta[DSPARK_META_OFF_MARKOV_PREV + s] = tok;
                for j in 0..DSPARK_BLOCK_SIZE {
                    dspark.h_draft_meta[DSPARK_META_OFF_TOKENS + s * DSPARK_BLOCK_SIZE + j] =
                        if j == 0 { tok } else { DSPARK_NOISE_TOKEN_ID };
                    dspark.h_draft_meta[DSPARK_META_OFF_POSITIONS + s * DSPARK_BLOCK_SIZE + j] =
                        pos + (j as i32);
                }
            }
            for s in actual_b..run_b {
                dspark.h_draft_meta[DSPARK_META_OFF_SLOTS + s] = dummy_slot;
                dspark.h_draft_meta[DSPARK_META_OFF_ANCHORS + s] = 1;
                dspark.h_draft_meta[DSPARK_META_OFF_MARKOV_PREV + s] = 0;
                for j in 0..DSPARK_BLOCK_SIZE {
                    dspark.h_draft_meta[DSPARK_META_OFF_TOKENS + s * DSPARK_BLOCK_SIZE + j] =
                        if j == 0 { 0 } else { DSPARK_NOISE_TOKEN_ID };
                    dspark.h_draft_meta[DSPARK_META_OFF_POSITIONS + s * DSPARK_BLOCK_SIZE + j] =
                        1 + (j as i32);
                }
            }
            // Single coalesced 832B async H2D copy instead of 5 separate cudaMemcpyAsync calls.
            dspark
                .d_draft_meta
                .copy_from_host_slice(dspark.h_draft_meta.as_slice(), stream)?;
            if let Some(ev) = ev_meta_done {
                ev.record(stream)?;
            }
            // Ensure prior micro-batch's `copy_stream` D2H finished reading `d_draft_out`.
            if is_rank0 && dspark.has_prev_draft_d2h {
                ops_mem::stream_wait_event(stream, &dspark.ev_prev_draft_d2h)?;
            }
        }

        if let Some(key) = launch_key {
            self.dspark_ref()?.draft_runner.launch_bucket(key, stream)?;
        } else {
            self.run_dspark_draft_forward_raw(sess, tp_comm, run_b, eff_steps, stream)?;
        }

        if self.rank == 0 {
            let out_n = actual_b * eff_steps;
            let copy_stream = sess.copy_stream();
            let dspark = self.dspark_mut()?;
            let slot = dspark.next_draft_slot & 1;
            dspark.next_draft_slot = dspark.next_draft_slot.wrapping_add(1);
            dspark.ev_draft_compute[slot].record(stream)?;
            {
                let mut guard = dspark.draft_d2h_ring.slots[slot]
                    .lock()
                    .map_err(|_| anyhow::anyhow!("draft_d2h_ring slot mutex poisoned"))?;
                ops_mem::stream_wait_event(copy_stream, &dspark.ev_draft_compute[slot])?;
                dspark
                    .d_draft_out
                    .copy_to_host_slice(&mut guard.h_buf[..out_n], copy_stream)?;
                guard.ev_d2h_done.record(copy_stream)?;
                dspark.ev_prev_draft_d2h.record(copy_stream)?;
            }
            dspark.has_prev_draft_d2h = true;
            Ok(Some(DsparkDraftTicket {
                slot,
                actual_b,
                eff_steps,
                ring: Arc::clone(&dspark.draft_d2h_ring),
            }))
        } else {
            Ok(None)
        }
    }

    /// Runs `DSpark5` synchronously to draft 5 speculative tokens per sequence from
    /// `(anchor_tokens, anchor_positions, state_slots)`.
    /// Returns `[actual_b * 5]` drafted tokens on rank 0 (empty on ranks 1..tp-1).
    pub fn dspark_draft_5(
        &mut self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        anchor_tokens: &[i32],
        anchor_positions: &[i32],
        state_slots: &[i32],
        stream: OnecatStream,
    ) -> Result<Vec<i32>> {
        let ticket = self.dspark_enqueue_draft_5(
            sess,
            tp_comm,
            anchor_tokens,
            anchor_positions,
            state_slots,
            DSPARK_BLOCK_SIZE,
            stream,
            None,
        )?;
        if let Some(ticket) = ticket {
            ticket.finish()
        } else {
            ops_mem::stream_sync(stream)?;
            Ok(Vec::new())
        }
    }
}
