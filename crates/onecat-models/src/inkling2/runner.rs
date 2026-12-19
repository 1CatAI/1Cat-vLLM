// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Inkling-2 & Inkling-2-Mini ModelRunner trait, N-gram fallback & embedding helpers.

use std::ffi::c_void;

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    Comm, DeviceMutPtr, Event, GraphCache, HostMutPtr, HostPtr, OnecatStream, Session,
};
use onecat_plan::AccelerationProfile;

use crate::blocks::{
    NgramLookupDrafter, PoolingStrategy, build_dummy_embed_step, pool_and_normalize,
    read_fp16_hidden_f32,
};
use crate::{
    GraphCaptureDims, MTP_VERIFY_GRAPH_BASE, ModelRunner, MtpRoundInput, MtpSyncInput, StepInput,
};

use super::Inkling2Rank;
use super::sconv::VerifySconvCtx;

impl Inkling2Rank {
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
            .ok_or_else(|| anyhow::anyhow!("N-gram drafter not active on Inkling2Rank"))?;
        let actual_b = round.num_seqs as usize;
        let k = round.mtp_steps as usize;
        let k1 = k + 1;
        if actual_b == 0 || k == 0 || k > drafter.steps() {
            bail!(
                "invalid Inkling2 N-gram round: num_seqs={actual_b}, k={k}, max_k={}",
                drafter.steps()
            );
        }

        let drafts = drafter.draft_batch(round);
        let has_sconv = !self.sconv_states.is_empty();
        let use_graph = !has_sconv
            && k == drafter.steps()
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
        let (dst_stride, eff_max_kv_len) = self.step_io.upload_mtp_verify_round(
            round,
            &drafts,
            eff_b,
            use_graph,
            self.kv_arena.dummy_block,
            self.kv_arena.block_size,
            self.dummy_state_slot,
            self.graph_max_kv_len,
            stream,
        )?;
        if let Some(ref mut swa) = self.swa_ring {
            let _ = swa.stage_mtp_verify(round, eff_b, dst_stride, stream)?;
        }

        if use_graph {
            graph_cache.launch(MTP_VERIFY_GRAPH_BASE + eff_b as u64, stream)?;
        } else {
            let actual_tokens = actual_b * k1;
            let vctx = if has_sconv {
                self.d_verify_out_slots
                    .copy_from_host_slice(&round.out_state_slots[..actual_tokens], stream)?;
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
                eff_b as i32,
                (eff_b * k1) as i32,
                k1 as i32,
                eff_max_kv_len,
                dst_stride as i32,
                vctx.as_ref(),
                stream,
            )?;
        }

        self.finish_inkling2_verify_lm_head(
            sess,
            comm,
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
        if self.dspark.is_none()
            && let Some(ref mut swa) = self.swa_ring
        {
            swa.commit_mtp_sync(&sync.accept_indices);
        }
        Ok(())
    }

    pub(super) fn embed_step_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        step: &StepInput,
        stream: OnecatStream,
    ) -> Result<Option<Vec<f32>>> {
        self.prepare_step(sess, step, stream)?;
        let dims = step.forward_dims();
        self.forward_backbone_tokens(
            sess,
            comm,
            dims.num_seqs,
            dims.num_tokens,
            dims.max_q_len,
            dims.max_kv_len,
            dims.max_blocks_per_seq,
            None,
            stream,
        )?;
        self.vision.clear_pending();
        let hidden = read_fp16_hidden_f32(
            &self.d_hidden,
            dims.num_tokens as usize,
            self.hidden_size as usize,
            self.rank,
            stream,
        )?;
        Ok(Some(hidden))
    }

    pub(super) fn embed_tokens_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        token_ids: &[i32],
        pooling: PoolingStrategy,
        dimensions: Option<usize>,
        stream: OnecatStream,
    ) -> Result<Option<Vec<f32>>> {
        if token_ids.is_empty() {
            return Ok(Some(Vec::new()));
        }
        let step = build_dummy_embed_step(
            token_ids,
            self.kv_arena.dummy_block,
            self.kv_arena.block_size,
            self.dummy_state_slot,
        )?;
        let Some(hidden) = self.embed_step_impl(sess, comm, &step, stream)? else {
            return Ok(None);
        };
        if self.rank != 0 {
            return Ok(Some(Vec::new()));
        }
        Ok(Some(pool_and_normalize(
            &hidden,
            token_ids.len(),
            self.hidden_size as usize,
            pooling,
            dimensions,
        )))
    }
}

impl ModelRunner for Inkling2Rank {
    fn prepare_step(
        &mut self,
        sess: &Session,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        self.step_io.validate_step(input)?;
        self.zero_sconv_slots(&input.reset_state_slots, stream)?;
        if let Some(ref mut swa) = self.swa_ring {
            swa.reset_slots(&input.reset_state_slots);
            swa.stage_step(input, stream)?;
        }
        self.vision
            .prepare_prefill(sess, input.is_pure_decode, &input.vision_inputs, stream)?;
        self.step_io.upload_step(input, |s| s, stream)
    }

    fn prepare_graph_capture(
        &mut self,
        _sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        let dims = self.step_io.prepare_decode_graph_capture(
            bucket_size,
            self.kv_arena.dummy_block,
            self.kv_arena.block_size,
            self.dummy_state_slot,
            self.graph_max_kv_len,
            stream,
        )?;
        if let Some(ref mut swa) = self.swa_ring {
            swa.stage_graph_capture(bucket_size, dims.max_blocks_per_seq as usize, stream)?;
        }
        Ok(dims)
    }

    fn prepare_graph_replay(
        &mut self,
        _sess: &Session,
        input: &StepInput,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        debug_assert!(input.is_pure_decode);
        self.zero_sconv_slots(&input.reset_state_slots, stream)?;
        self.step_io.prepare_decode_graph_replay(
            input,
            bucket_size,
            self.kv_arena.dummy_block,
            self.kv_arena.block_size,
            self.dummy_state_slot,
            |s| s,
            stream,
        )?;
        if let Some(ref mut swa) = self.swa_ring {
            // Unregister GPU-only OverlapScheduler v2 ring chaining so every decode step
            // refreshes `d_swa_slot_mapping` cleanly via `prepare_graph_replay`.
            self.step_io.unregister_decode_ring();
            swa.reset_slots(&input.reset_state_slots);
            swa.stage_graph_replay(
                input,
                bucket_size,
                self.step_io.max_blocks_per_seq_cap,
                stream,
            )?;
        }
        Ok(())
    }

    fn forward_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        match self.forward_prepared_cancelable(
            sess,
            comm,
            dims,
            logit_token_indices,
            None,
            stream,
        )? {
            crate::ForwardOutcome::Completed(ptr) => Ok(ptr),
            crate::ForwardOutcome::Aborted => Ok(self.lm_head.logits_ptr()),
        }
    }

    fn forward_prepared_cancelable(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        cancel: Option<crate::StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<crate::ForwardOutcome> {
        self.forward_prepared_impl(
            sess,
            comm,
            dims.num_seqs,
            dims.num_tokens,
            dims.max_q_len,
            dims.max_kv_len,
            dims.max_blocks_per_seq,
            logit_token_indices,
            cancel,
            stream,
        )
    }

    #[inline]
    fn logits_ptr(&self) -> *const c_void {
        self.lm_head.logits_ptr()
    }

    #[inline]
    fn lm_head_is_sharded(&self) -> bool {
        self.lm_head.is_sharded()
    }

    fn greedy_argmax_prepared(
        &mut self,
        comm: Option<&Comm>,
        num_rows: i32,
        out_token_ids: *mut i32,
        stream: OnecatStream,
    ) -> Result<()> {
        self.lm_head.finish_greedy_argmax(
            comm,
            num_rows,
            DeviceMutPtr::from_typed(out_token_ids),
            false,
            true,
            false,
            stream,
        )
    }

    fn gather_full_logits(
        &mut self,
        comm: Option<&Comm>,
        num_rows: i32,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        self.lm_head.gather_full_logits(comm, num_rows, stream)
    }

    #[inline]
    fn graph_max_kv_len(&self) -> i32 {
        self.graph_max_kv_len
    }

    #[inline]
    fn usable_kv_blocks(&self) -> usize {
        self.kv_arena.usable_blocks
    }

    #[inline]
    fn usable_gdn_slots(&self) -> usize {
        self.usable_state_slots
    }

    #[inline]
    fn num_gdn_prefix_slots(&self) -> usize {
        self.num_prefix_state_slots
    }

    #[inline]
    fn gdn_prefix_slot_start(&self) -> i32 {
        (self.usable_state_slots + 1) as i32
    }

    fn restore_gdn_states(&mut self, copies: &[(i32, i32)], stream: OnecatStream) -> Result<()> {
        if let Some(ref swa) = self.swa_ring {
            swa.validate_prefix_restores(copies)?;
        }
        self.copy_sconv_state_slots(copies, stream)?;
        if let Some(ref mut swa) = self.swa_ring {
            let dspark_arenas = self
                .dspark
                .as_ref()
                .and_then(|ds| Some((ds.prefix_swa_kv_arena.as_ref()?, ds.swa_kv_arena.as_ref()?)));
            swa.restore_prefix_tails(copies, dspark_arenas, stream)?;
        }
        Ok(())
    }

    fn save_gdn_states(&mut self, copies: &[(i32, i32)], stream: OnecatStream) -> Result<()> {
        self.copy_sconv_state_slots(copies, stream)?;
        if let Some(ref mut swa) = self.swa_ring {
            let defer_dspark = self
                .dspark
                .as_ref()
                .is_some_and(|ds| ds.prefix_swa_kv_arena.is_some());
            swa.save_prefix_tails(copies, defer_dspark, stream)?;
        }
        Ok(())
    }

    fn release_gdn_slots(&mut self, slots: &[i32]) {
        if let Some(ref mut swa) = self.swa_ring {
            swa.release_slots(slots);
        }
    }

    #[inline]
    fn accel_profile(&self) -> Option<&AccelerationProfile> {
        Some(&self.accel)
    }

    #[inline]
    fn has_mtp(&self) -> bool {
        self.dspark.is_some() || self.ngram_drafter.is_some()
    }

    #[inline]
    fn mtp_steps(&self) -> usize {
        if let Some(ref ds) = self.dspark {
            ds.steps()
        } else {
            self.ngram_drafter
                .as_ref()
                .map_or(0, NgramLookupDrafter::steps)
        }
    }

    #[inline]
    fn has_vision_tower(&self) -> bool {
        self.vision.has_vision()
    }

    #[inline]
    fn mtp_max_batch(&self) -> usize {
        if let Some(ref ds) = self.dspark {
            ds.max_batch()
        } else {
            self.ngram_drafter
                .as_ref()
                .map_or(0, NgramLookupDrafter::max_batch)
        }
    }

    fn prepare_mtp_draft_capture(
        &mut self,
        _sess: &Session,
        _bucket_size: usize,
        _stream: OnecatStream,
    ) -> Result<()> {
        Ok(())
    }

    fn forward_mtp_draft_prepared(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        _bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        ops_mem::memset_async(
            DeviceMutPtr::from_buf(&self.lm_head.d_verify_tokens),
            0,
            4,
            stream,
        )
    }

    fn prepare_mtp_verify_capture(
        &mut self,
        _sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.dspark.is_some() || !self.sconv_states.is_empty() {
            return Ok(());
        }
        let k1 = self.mtp_steps() + 1;
        let _ = self.step_io.prepare_verify_graph_capture(
            bucket_size,
            k1,
            self.kv_arena.dummy_block,
            self.kv_arena.block_size,
            self.dummy_state_slot,
            self.graph_max_kv_len,
            stream,
        )?;
        Ok(())
    }

    fn forward_mtp_verify_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.dspark.is_some() || !self.sconv_states.is_empty() {
            return ops_mem::memset_async(
                DeviceMutPtr::from_buf(&self.lm_head.d_verify_tokens),
                0,
                4,
                stream,
            );
        }
        let k1 = self.mtp_steps() + 1;
        self.forward_backbone_tokens(
            sess,
            comm,
            bucket_size as i32,
            (bucket_size * k1) as i32,
            k1 as i32,
            self.graph_max_kv_len,
            self.step_io.max_blocks_per_seq_cap as i32,
            None,
            stream,
        )
    }

    fn prepare_mtp_sync_capture(
        &mut self,
        _sess: &Session,
        _bucket_size: usize,
        _stream: OnecatStream,
    ) -> Result<()> {
        Ok(())
    }

    fn forward_mtp_sync_prepared(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        _bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        ops_mem::memset_async(
            DeviceMutPtr::from_buf(&self.lm_head.d_verify_tokens),
            0,
            4,
            stream,
        )
    }

    fn mtp_prefill_sync(
        &mut self,
        sess: &Session,
        _comm: Option<&Comm>,
        input: &StepInput,
        sampled_tokens: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        if self.dspark.is_some() {
            self.dspark_prefill_sync_impl(sess, input, stream)?;
        }
        if let Some(drafter) = self.ngram_drafter.as_mut() {
            drafter.observe_prefill(input, sampled_tokens);
        }
        Ok(())
    }

    fn execute_mtp_round(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        round: &MtpRoundInput,
        bucket_size: Option<usize>,
        stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        if self.dspark.is_some() {
            self.execute_dspark_round_impl(sess, comm, graph_cache, round, bucket_size, stream)
        } else {
            self.execute_ngram_round_impl(sess, comm, graph_cache, round, bucket_size, stream)
        }
    }

    fn execute_mtp_sync(
        &mut self,
        sess: &Session,
        _comm: Option<&Comm>,
        _graph_cache: &GraphCache,
        sync: &MtpSyncInput,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.dspark.is_some() {
            self.execute_dspark_sync_impl(sess, sync, stream)?;
        }
        self.execute_ngram_sync_impl(sync)
    }

    #[inline]
    fn kv_host_bytes_per_block(&self) -> usize {
        self.kv_arena.host_bytes_per_block()
    }

    fn evict_kv_block_to_host_async(
        &self,
        block_id: usize,
        dst_host_buf: HostMutPtr,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        self.kv_arena
            .evict_block_to_host_async(block_id, dst_host_buf, dma_stream, done_event)
    }

    fn prefetch_kv_block_from_host_async(
        &self,
        src_host_buf: HostPtr,
        block_id: usize,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        self.kv_arena
            .prefetch_block_from_host_async(src_host_buf, block_id, dma_stream, done_event)
    }

    #[inline]
    fn gdn_host_bytes_per_slot(&self) -> usize {
        self.sconv_host_bytes_per_slot()
    }

    fn evict_gdn_slot_to_host_async(
        &self,
        slot: usize,
        dst_host_buf: HostMutPtr,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        self.evict_sconv_slot_to_host_async(slot, dst_host_buf, dma_stream, done_event)
    }

    fn prefetch_gdn_slot_from_host_async(
        &self,
        src_host_buf: HostPtr,
        slot: usize,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        self.prefetch_sconv_slot_from_host_async(src_host_buf, slot, dma_stream, done_event)
    }

    #[inline]
    fn supports_embeddings(&self) -> bool {
        true
    }

    fn embed_step(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        step: &StepInput,
        stream: OnecatStream,
    ) -> Result<Option<Vec<f32>>> {
        self.embed_step_impl(sess, comm, step, stream)
    }

    fn embed_tokens(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        token_ids: &[i32],
        pooling: PoolingStrategy,
        dimensions: Option<usize>,
        stream: OnecatStream,
    ) -> Result<Option<Vec<f32>>> {
        self.embed_tokens_impl(sess, comm, token_ids, pooling, dimensions, stream)
    }

    fn warmup_comm(
        &mut self,
        _sess: &Session,
        comm: Option<&Comm>,
        _stream: OnecatStream,
    ) -> Result<()> {
        if self.lm_head.is_sharded() {
            let _ = self.lm_head.ensure_p2p_ll_ready(comm, false)?;
        }
        Ok(())
    }
}
