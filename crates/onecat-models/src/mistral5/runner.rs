// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — ModelRunner trait implementation for Mistral5Rank (NemoChonk).
// Pure safe Rust (zero unsafe, zero production unwrap/expect).

use std::ffi::c_void;

use anyhow::{Result, ensure};
use onecat_ops::{
    Comm, DeviceMutPtr, Event, GraphCache, HostMutPtr, HostPtr, OnecatStream, Session,
};
use onecat_plan::AccelerationProfile;

use crate::blocks::{
    ForwardOutcome, PoolingStrategy, SpecGpuTiming, StepCancelContext, build_dummy_embed_step,
    pool_and_normalize, read_fp16_hidden_f32,
};
use crate::{GraphCaptureDims, ModelRunner, MtpRoundInput, MtpSyncInput, StepInput};

use super::types::Mistral5Rank;

impl ModelRunner for Mistral5Rank {
    fn prepare_step(
        &mut self,
        _sess: &Session,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        self.step_io.validate_step(input)?;
        self.gdn_pool.zero_slots(&input.reset_state_slots, stream)?;

        let num_seqs = input.num_seqs as usize;
        let phys_slots = self
            .gdn_pool
            .map_logical_slots_to_phys(&input.state_slots[..num_seqs])?;
        self.h_gdn_state_slots[..num_seqs].copy_from_slice(&phys_slots);
        self.step_io.upload_step(input, |s| s, stream)?;
        self.d_gdn_state_slots
            .copy_from_host_slice(&self.h_gdn_state_slots[..num_seqs], stream)?;
        if let Some(ref mut mtp) = self.mtp {
            mtp.sync_launched_in_round = false;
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
            ForwardOutcome::Completed(ptr) => Ok(ptr),
            ForwardOutcome::Aborted => Ok(self.lm_head.logits_ptr()),
        }
    }

    fn forward_prepared_cancelable(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<ForwardOutcome> {
        let completed = self.forward_backbone(sess, comm, dims, None, cancel, stream)?;
        if !completed {
            return Ok(ForwardOutcome::Aborted);
        }
        if self.lm_head.is_sharded() || self.ctx.rank == 0 {
            let (lm_input, lm_rows) = self.lm_head.select_lm_input(
                &self.scratch.d_hidden,
                dims.num_seqs,
                dims.num_tokens,
                logit_token_indices,
                false,
                stream,
            )?;
            self.lm_head.project_and_local_argmax(
                sess,
                lm_input,
                lm_rows,
                DeviceMutPtr::from_buf(&self.scratch.d_workspace),
                self.scratch.d_workspace.len(),
                8,
                0,
                stream,
            )?;
        }
        Ok(ForwardOutcome::Completed(self.lm_head.logits_ptr()))
    }

    fn prepare_graph_capture(
        &mut self,
        _sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        ensure!(
            bucket_size > 0 && bucket_size <= self.max_batch,
            "Mistral5 prepare_graph_capture: bucket_size {bucket_size} out of 1..={}",
            self.max_batch
        );
        self.h_gdn_state_slots[..bucket_size].fill(self.gdn_pool.phys_dummy_slot);
        let dims = self.step_io.prepare_decode_graph_capture(
            bucket_size,
            self.dsa_kv.virtual_dummy_block,
            self.dsa_kv.block_size,
            self.gdn_pool.dummy_slot,
            self.graph_max_kv_len,
            stream,
        )?;
        self.d_gdn_state_slots
            .copy_from_host_slice(&self.h_gdn_state_slots[..bucket_size], stream)?;
        if let Some(ref mut mtp) = self.mtp {
            mtp.sync_launched_in_round = false;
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
        let actual_b = input.num_seqs as usize;
        ensure!(
            bucket_size > 0 && bucket_size <= self.max_batch && actual_b <= bucket_size,
            "Mistral5 prepare_graph_replay: actual_b={actual_b} bucket={bucket_size} max={}",
            self.max_batch
        );
        self.gdn_pool.zero_slots(&input.reset_state_slots, stream)?;
        let phys_slots = self
            .gdn_pool
            .map_logical_slots_to_phys(&input.state_slots[..actual_b])?;
        self.h_gdn_state_slots[..actual_b].copy_from_slice(&phys_slots);
        self.h_gdn_state_slots[actual_b..bucket_size].fill(self.gdn_pool.phys_dummy_slot);
        self.step_io.prepare_decode_graph_replay(
            input,
            bucket_size,
            self.dsa_kv.virtual_dummy_block,
            self.dsa_kv.block_size,
            self.gdn_pool.dummy_slot,
            |s| s,
            stream,
        )?;
        self.d_gdn_state_slots
            .copy_from_host_slice(&self.h_gdn_state_slots[..bucket_size], stream)?;
        if let Some(ref mut mtp) = self.mtp {
            mtp.sync_launched_in_round = false;
        }
        Ok(())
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
        self.dsa_kv.usable_virtual_blocks
    }

    #[inline]
    fn usable_gdn_slots(&self) -> usize {
        self.gdn_pool.usable_slots
    }

    #[inline]
    fn num_gdn_prefix_slots(&self) -> usize {
        self.gdn_pool.prefix_slots
    }

    fn restore_gdn_states(&mut self, copies: &[(i32, i32)], stream: OnecatStream) -> Result<()> {
        self.gdn_pool.restore_prefix_states(copies, stream)
    }

    fn save_gdn_states(&mut self, copies: &[(i32, i32)], stream: OnecatStream) -> Result<()> {
        self.gdn_pool.save_prefix_states(copies, stream)
    }

    fn release_gdn_slots(&mut self, slots: &[i32]) {
        self.gdn_pool.release_slots(slots);
    }

    #[inline]
    fn accel_profile(&self) -> Option<&AccelerationProfile> {
        Some(&self.ctx.accel)
    }

    #[inline]
    fn has_mtp(&self) -> bool {
        self.mtp.is_some() && self.weights.mtp.is_some()
    }

    #[inline]
    fn mtp_steps(&self) -> usize {
        self.mtp.as_ref().map_or(0, |m| m.steps)
    }

    #[inline]
    fn mtp_max_batch(&self) -> usize {
        self.mtp.as_ref().map_or(0, |m| m.max_batch)
    }

    fn spec_capture_widths(&self) -> Vec<usize> {
        crate::blocks::dflash2::discrete_spec_capture_widths(self.mtp_steps())
    }

    fn set_mtp_capture_width(&mut self, k: usize) {
        if let Some(ref mut mtp) = self.mtp {
            mtp.capture_k = k.clamp(1, mtp.steps.max(1));
        }
    }

    fn prepare_mtp_draft_capture(
        &mut self,
        sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.prepare_mtp_draft_capture_impl(sess, bucket_size, stream)
    }

    fn forward_mtp_draft_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.forward_mtp_draft_prepared_impl(sess, comm, bucket_size, stream)
    }

    fn prepare_mtp_verify_capture(
        &mut self,
        sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.prepare_mtp_verify_capture_impl(sess, bucket_size, stream)
    }

    fn forward_mtp_verify_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.forward_mtp_verify_prepared_impl(sess, comm, bucket_size, stream)
    }

    fn prepare_mtp_sync_capture(
        &mut self,
        sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.prepare_mtp_sync_capture_impl(sess, bucket_size, stream)
    }

    fn forward_mtp_sync_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.forward_mtp_sync_prepared_impl(sess, comm, bucket_size, stream)
    }

    fn mtp_prefill_sync(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        input: &StepInput,
        sampled_tokens: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        self.mtp_prefill_sync_impl(sess, comm, input, sampled_tokens, stream)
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
        self.execute_mtp_round_impl(sess, comm, graph_cache, round, bucket_size, stream)
    }

    fn execute_mtp_sync(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        sync: &MtpSyncInput,
        stream: OnecatStream,
    ) -> Result<()> {
        self.execute_mtp_sync_impl(sess, comm, graph_cache, sync, stream)
    }

    #[inline]
    fn mtp_sync_launched_in_round(&self) -> bool {
        self.mtp.as_ref().is_some_and(|m| m.sync_launched_in_round)
    }

    fn set_spec_gpu_timing(&mut self, enabled: bool) {
        self.spec_timer.set_enabled(enabled);
    }

    fn finish_spec_gpu_timing(&mut self) -> Option<SpecGpuTiming> {
        self.spec_timer.finish_already_synced(false);
        self.spec_timer.take_last()
    }

    #[inline]
    fn kv_host_bytes_per_block(&self) -> usize {
        self.dsa_kv.host_bytes_per_block(self.mtp.is_some())
    }

    fn evict_kv_block_to_host_async(
        &self,
        block_id: usize,
        dst_host_buf: HostMutPtr,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        self.dsa_kv.evict_block_to_host_async(
            block_id,
            dst_host_buf,
            self.mtp.as_ref().map(|m| &m.kv_layer),
            dma_stream,
            done_event,
        )
    }

    fn prefetch_kv_block_from_host_async(
        &self,
        src_host_buf: HostPtr,
        block_id: usize,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        self.dsa_kv.prefetch_block_from_host_async(
            src_host_buf,
            block_id,
            self.mtp.as_ref().map(|m| &m.kv_layer),
            dma_stream,
            done_event,
        )
    }

    #[inline]
    fn gdn_host_bytes_per_slot(&self) -> usize {
        self.gdn_pool.host_bytes_per_slot()
    }

    fn evict_gdn_slot_to_host_async(
        &self,
        slot: usize,
        dst_host_buf: HostMutPtr,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        self.gdn_pool
            .evict_slot_to_host_async(slot, dst_host_buf, dma_stream, done_event)
    }

    fn prefetch_gdn_slot_from_host_async(
        &self,
        src_host_buf: HostPtr,
        slot: usize,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        self.gdn_pool
            .prefetch_slot_from_host_async(src_host_buf, slot, dma_stream, done_event)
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
        self.prepare_step(sess, step, stream)?;
        let dims = step.forward_dims();
        self.forward_backbone(sess, comm, dims, None, None, stream)?;
        let hidden = read_fp16_hidden_f32(
            &self.scratch.d_hidden,
            dims.num_tokens as usize,
            self.ctx.hidden_size as usize,
            self.ctx.rank,
            stream,
        )?;
        Ok(Some(hidden))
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
        if token_ids.is_empty() {
            return Ok(Some(Vec::new()));
        }
        let step = build_dummy_embed_step(
            token_ids,
            self.dsa_kv.virtual_dummy_block,
            self.dsa_kv.block_size,
            self.gdn_pool.dummy_slot,
        )?;
        let Some(hidden) = self.embed_step(sess, comm, &step, stream)? else {
            return Ok(None);
        };
        if self.ctx.rank != 0 {
            return Ok(Some(Vec::new()));
        }
        Ok(Some(pool_and_normalize(
            &hidden,
            token_ids.len(),
            self.ctx.hidden_size as usize,
            pooling,
            dimensions,
        )))
    }

    fn warmup_comm(
        &mut self,
        _sess: &Session,
        comm: Option<&Comm>,
        _stream: OnecatStream,
    ) -> Result<()> {
        if self.lm_head.is_sharded() || self.mtp.is_some() {
            let _ = self.lm_head.ensure_p2p_ll_ready(comm, false)?;
        }
        Ok(())
    }
}
