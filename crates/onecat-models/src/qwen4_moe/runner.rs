// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — ModelRunner trait implementation for Qwen4MoeRank (safe Rust).
// onecat-loc-exempt: cohesive Qwen4-MoE runner state machine (DFlash2 capture, wide-suffix verify)

use std::ffi::c_void;
use std::sync::Arc;

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, Event, GraphCache, HostMutPtr, HostPtr, OnecatStream, Session,
};
use onecat_plan::{AccelerationProfile, SPEC_VERIFY_K_CEIL};

use crate::blocks::{
    PoolingStrategy, build_dummy_embed_step, pool_and_normalize, read_fp16_hidden_f32,
};
use crate::{
    GraphCaptureDims, ModelRunner, MtpRoundInput, MtpSyncInput, PrefillLaneRunner, StepInput,
};

use super::Qwen4MoeRank;
use super::prefill_lane::Qwen4PrefillLaneRunner;

impl ModelRunner for Qwen4MoeRank {
    fn prepare_step(
        &mut self,
        sess: &Session,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        self.step_io.validate_step(input)?;
        self.vision.clear_pending();
        self.shared.gdn_pool.reclaim_abandoned_verify_round_shared();
        self.zero_recurrent_slots(&input.reset_state_slots, stream)?;
        self.flush_pending_gdn_replays(sess, &input.state_slots, stream)?;
        let _ = self.vision.prepare_prefill(
            sess,
            input.is_pure_decode,
            &input.vision_inputs,
            stream,
        )?;

        let num_seqs = input.num_seqs as usize;
        let num_tokens = input.num_tokens as usize;

        if let (Some(ple), Some(ple_scratch)) =
            (self.shared.ple.as_deref(), self.ple_scratch.as_mut())
        {
            // Overlap async pinned PCIe DMA of PLE embeddings on copy_stream with Layer 0!
            ple.prepare_batch_embeddings(
                ple_scratch,
                &input.token_ids,
                &input.query_start_loc,
                &input.state_slots,
                None,
                num_seqs,
                num_tokens,
                stream,
                sess.copy_stream(),
                true,
            )?;
        }
        if let (Some(fe), Some(fe_scratch)) = (
            self.shared.foreign_engram.as_deref(),
            self.foreign_engram_scratch.as_mut(),
        ) {
            fe.prepare_batch_rows(
                fe_scratch,
                &input.token_ids,
                &input.query_start_loc,
                &input.state_slots,
                None,
                num_seqs,
                num_tokens,
                stream,
                sess.copy_stream(),
                true,
            )?;
        }

        let phys_slots = self
            .shared
            .gdn_pool
            .map_logical_slots_to_phys(&input.state_slots[..num_seqs])?;
        for ((seq_cb, gdn_slot), (&seq_len, &phys_slot)) in self
            .h_seq_lens_cblocks
            .iter_mut()
            .zip(self.h_pad_gdn_state_slots.iter_mut())
            .zip(input.seq_lens.iter().zip(phys_slots.iter()))
            .take(num_seqs)
        {
            *seq_cb = seq_len / 4;
            *gdn_slot = phys_slot;
        }

        self.step_io.upload_step(input, |s| s, stream)?;
        if !input.rope_pos_deltas.is_empty() && input.rope_pos_deltas.iter().any(|&d| d != 0) {
            for s in 0..num_seqs {
                let delta = input.rope_pos_deltas.get(s).copied().unwrap_or(0);
                let beg = input.query_start_loc.get(s).copied().unwrap_or(0).max(0) as usize;
                let end = input
                    .query_start_loc
                    .get(s + 1)
                    .copied()
                    .unwrap_or(num_tokens as i32)
                    .max(beg as i32) as usize;
                for t in beg..end.min(num_tokens) {
                    self.h_rope_positions[t] = (input.positions[t] + delta).max(0);
                }
            }
            self.d_rope_positions
                .copy_from_host_slice(&self.h_rope_positions[..num_tokens], stream)?;
            self.has_rope_pos_delta = true;
        } else {
            self.has_rope_pos_delta = false;
        }
        if let Some(ref mut df) = self.dflash2 {
            df.invalidate_bt_cache();
        }
        if let Some(ref mut mtp) = self.mtp {
            mtp.invalidate_bt_cache();
            mtp.sync_launched_in_round = false;
        }
        self.d_seq_lens_cblocks
            .copy_from_host_slice(&self.h_seq_lens_cblocks[..num_seqs], stream)?;
        self.d_gdn_state_slots
            .copy_from_host_slice(&self.h_pad_gdn_state_slots[..num_seqs], stream)?;
        Ok(())
    }

    fn prepare_graph_capture(
        &mut self,
        _sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        self.vision.clear_pending();
        self.has_rope_pos_delta = false;
        let dummy_gdn = self.shared.gdn_pool.dummy_slot;
        let phys_dummy_gdn = self.shared.gdn_pool.phys_dummy_slot;
        for i in 0..bucket_size {
            self.h_pad_seq_lens_cb[i] = 0;
            self.h_pad_gdn_state_slots[i] = phys_dummy_gdn;
        }
        if let Some(ref ple_scratch) = self.ple_scratch {
            ops_mem::memset_async(
                DeviceMutPtr::from_buf(&ple_scratch.d_emb),
                0,
                bucket_size * (self.shared.hidden_size as usize) * 2,
                stream,
            )?;
            ple_scratch.pending_async_wait.set(false);
        }
        if let Some(ref fe_scratch) = self.foreign_engram_scratch {
            fe_scratch.zero_for_capture(bucket_size, stream)?;
        }
        let dims = self.step_io.prepare_decode_graph_capture(
            bucket_size,
            self.shared.kv_arena.dummy_block,
            self.shared.kv_arena.block_size,
            dummy_gdn,
            self.shared.graph_max_kv_len,
            stream,
        )?;
        self.d_seq_lens_cblocks
            .copy_from_host_slice(&self.h_pad_seq_lens_cb[..bucket_size], stream)?;
        self.d_gdn_state_slots
            .copy_from_host_slice(&self.h_pad_gdn_state_slots[..bucket_size], stream)?;
        if let Some(ref mut df) = self.dflash2 {
            df.invalidate_bt_cache();
        }
        if let Some(ref mut mtp) = self.mtp {
            mtp.invalidate_bt_cache();
            mtp.sync_launched_in_round = false;
        }
        Ok(dims)
    }

    fn prepare_graph_replay(
        &mut self,
        sess: &Session,
        input: &StepInput,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.vision.clear_pending();
        self.step_io.has_active_mrope = false;
        self.has_rope_pos_delta = false;
        let actual_b = input.num_seqs as usize;
        self.shared.gdn_pool.reclaim_abandoned_verify_round_shared();
        self.zero_recurrent_slots(&input.reset_state_slots, stream)?;
        self.flush_pending_gdn_replays(sess, &input.state_slots, stream)?;

        let dummy_kv = self.shared.kv_arena.dummy_block;
        let block_size = self.shared.kv_arena.block_size;
        let dummy_slot = dummy_kv * block_size;
        let dummy_gdn = self.shared.gdn_pool.dummy_slot;
        let phys_dummy_gdn = self.shared.gdn_pool.phys_dummy_slot;
        let dst_stride = self.step_io.max_blocks_per_seq_cap;
        let src_stride = input.max_blocks_per_seq as usize;

        let phys_slots = self
            .shared
            .gdn_pool
            .map_logical_slots_to_phys(&input.state_slots[..actual_b])?;
        for (i, &phys_slot) in phys_slots.iter().enumerate().take(actual_b) {
            self.step_io.h_pad_tokens[i] = input.token_ids[i];
            self.step_io.h_pad_positions[i] = input.positions[i];
            self.step_io.h_pad_slots[i] = input.slot_mapping[i];
            self.step_io.h_pad_seq_lens[i] = input.seq_lens[i];
            self.h_pad_seq_lens_cb[i] = input.seq_lens[i] / 4;
            self.step_io.h_pad_token_to_seq[i] = i as i32;
            self.step_io.h_pad_q_start[i] = i as i32;
            self.step_io.h_pad_state_slots[i] = input.state_slots[i];
            self.h_pad_gdn_state_slots[i] = phys_slot;
            let active_blocks = (input.seq_lens[i].max(1) as usize).div_ceil(block_size as usize);
            let copy_len = active_blocks.min(src_stride).min(dst_stride);
            let src_row = if copy_len > 0 {
                &input.block_table[i * src_stride..i * src_stride + copy_len]
            } else {
                &[]
            };
            self.step_io
                .upload_active_block_table_row(i, src_row, dummy_kv, stream)?;
        }
        for i in actual_b..bucket_size {
            self.step_io.h_pad_tokens[i] = 0;
            self.step_io.h_pad_positions[i] = 0;
            self.step_io.h_pad_slots[i] = dummy_slot;
            self.step_io.h_pad_seq_lens[i] = 1;
            self.h_pad_seq_lens_cb[i] = 0;
            self.step_io.h_pad_token_to_seq[i] = i as i32;
            self.step_io.h_pad_q_start[i] = i as i32;
            self.step_io.h_pad_state_slots[i] = dummy_gdn;
            self.h_pad_gdn_state_slots[i] = phys_dummy_gdn;
            self.step_io
                .upload_active_block_table_row(i, &[], dummy_kv, stream)?;
        }
        self.step_io.h_pad_q_start[bucket_size] = bucket_size as i32;

        if let (Some(ple), Some(ple_scratch)) =
            (self.shared.ple.as_deref(), self.ple_scratch.as_mut())
        {
            ple.prepare_padded_decode_embeddings(
                ple_scratch,
                &input.token_ids,
                &input.state_slots,
                actual_b,
                bucket_size,
                stream,
            )?;
        }
        if let (Some(fe), Some(fe_scratch)) = (
            self.shared.foreign_engram.as_deref(),
            self.foreign_engram_scratch.as_mut(),
        ) {
            fe.prepare_padded_decode_rows(
                fe_scratch,
                &input.token_ids,
                &input.state_slots,
                actual_b,
                bucket_size,
                stream,
            )?;
        }

        self.step_io
            .d_token_ids
            .copy_from_host_slice(&self.step_io.h_pad_tokens[..bucket_size], stream)?;
        self.step_io
            .d_positions
            .copy_from_host_slice(&self.step_io.h_pad_positions[..bucket_size], stream)?;
        self.step_io
            .d_slot_mapping
            .copy_from_host_slice(&self.step_io.h_pad_slots[..bucket_size], stream)?;
        self.step_io
            .d_seq_lens
            .copy_from_host_slice(&self.step_io.h_pad_seq_lens[..bucket_size], stream)?;
        self.d_seq_lens_cblocks
            .copy_from_host_slice(&self.h_pad_seq_lens_cb[..bucket_size], stream)?;
        self.step_io
            .d_token_to_seq
            .copy_from_host_slice(&self.step_io.h_pad_token_to_seq[..bucket_size], stream)?;
        self.step_io
            .d_query_start_loc
            .copy_from_host_slice(&self.step_io.h_pad_q_start[..=bucket_size], stream)?;
        self.step_io
            .d_state_slots
            .copy_from_host_slice(&self.step_io.h_pad_state_slots[..bucket_size], stream)?;
        self.d_gdn_state_slots
            .copy_from_host_slice(&self.h_pad_gdn_state_slots[..bucket_size], stream)?;
        if let Some(ref mut df) = self.dflash2 {
            df.invalidate_bt_cache();
        }
        if let Some(ref mut mtp) = self.mtp {
            mtp.invalidate_bt_cache();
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
        let GraphCaptureDims {
            num_seqs,
            num_tokens,
            max_q_len,
            max_kv_len,
            max_blocks_per_seq,
        } = dims;
        let ptrs = self.resolve_target_step_ptrs(false, DevicePtr::null())?;
        let p2p_ll = self.lm_head.ensure_p2p_ll_ready(comm, true)?;
        let sp_hc_graph_safe = self.dflash2.is_some() || self.mtp.is_some();
        let completed = self
            .exec_view(sp_hc_graph_safe)
            .forward_target_layers_range_with_ptrs(
                sess,
                comm,
                p2p_ll,
                &ptrs,
                0,
                self.shared.layers.len(),
                true,
                true,
                num_seqs,
                num_tokens,
                max_q_len,
                max_kv_len,
                max_blocks_per_seq,
                cancel,
                stream,
            )?;
        self.vision.clear_pending();
        if !completed {
            return Ok(crate::ForwardOutcome::Aborted);
        }

        if self.lm_head.is_sharded() || self.shared.rank == 0 {
            let (lm_input, lm_rows) = self.lm_head.select_lm_input(
                &self.scratch.d_hidden,
                num_seqs,
                num_tokens,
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
        Ok(crate::ForwardOutcome::Completed(self.lm_head.logits_ptr()))
    }

    fn logits_ptr(&self) -> *const c_void {
        self.lm_head.logits_ptr()
    }

    fn lm_head_is_sharded(&self) -> bool {
        self.lm_head.is_sharded()
    }

    fn sampled_topk(
        &self,
        num_rows: i32,
        out_packed: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<bool> {
        if self.dflash2.is_none() {
            return Ok(false);
        }
        let hidden = DevicePtr::from_buf(&self.scratch.d_hidden);
        self.lm_head
            .project_sampled_topk(hidden, num_rows, out_packed, stream)
    }

    fn materialize_round_logits(
        &self,
        sess: &Session,
        num_rows: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        self.lm_head.project_logits_only(
            sess,
            DevicePtr::from_buf(&self.scratch.d_hidden),
            num_rows,
            DeviceMutPtr::from_buf(&self.scratch.d_workspace),
            self.scratch.d_workspace.len(),
            8,
            0,
            stream,
        )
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
            true,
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

    fn graph_max_kv_len(&self) -> i32 {
        self.shared.graph_max_kv_len
    }

    fn usable_kv_blocks(&self) -> usize {
        self.shared.kv_arena.usable_blocks
    }

    fn usable_gdn_slots(&self) -> usize {
        self.shared.gdn_pool.usable_slots
    }

    fn num_gdn_prefix_slots(&self) -> usize {
        self.shared.gdn_pool.prefix_slots
    }

    fn restore_gdn_states(&mut self, copies: &[(i32, i32)], stream: OnecatStream) -> Result<()> {
        self.restore_gdn_states_impl(copies, stream)
    }

    fn save_gdn_states(&mut self, copies: &[(i32, i32)], stream: OnecatStream) -> Result<()> {
        self.save_gdn_states_impl(copies, stream)
    }

    fn release_gdn_slots(&mut self, slots: &[i32]) {
        self.shared.gdn_pool.release_slots_shared(slots);
    }

    fn accel_profile(&self) -> Option<&AccelerationProfile> {
        Some(&self.accel)
    }

    fn has_mtp(&self) -> bool {
        self.dflash2.is_some() || self.mtp.is_some()
    }

    fn mtp_steps(&self) -> usize {
        self.max_spec_steps()
    }

    fn mtp_max_batch(&self) -> usize {
        self.dflash2
            .as_ref()
            .map(|d| d.shared.max_batch)
            .or_else(|| self.mtp.as_ref().map(|m| m.shared.max_batch))
            .unwrap_or(0)
    }

    /// DFlash2 refreshes its context KV in MTP_SYNC from the verify pass's own aux taps
    /// (independent of who proposed the drafts), so a round may skip MTP_DRAFT and verify host
    /// drafts instead. Native-MTP rounds chain draft hidden states and cannot.
    fn accepts_external_drafts(&self) -> bool {
        self.dflash2.is_some()
    }

    fn spec_capture_widths(&self) -> Vec<usize> {
        crate::blocks::dflash2::discrete_spec_capture_widths(self.mtp_steps())
    }

    fn set_mtp_capture_width(&mut self, k: usize) {
        // Stage 2 (wide verification): suffix-drafted rounds capture verify/sync graphs up to
        // the fused-GDN verify ceiling, beyond the model drafter's own step count.
        let max_k = self.mtp_steps().max(1).max(SPEC_VERIFY_K_CEIL);
        self.capture_spec_k = k.clamp(1, max_k);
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

    fn draft_prefix_sync(
        &self,
        input: &StepInput,
        copies: &[(i32, i32)],
        restore: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        if let Some(df) = &self.dflash2
            && let Some(ring) = &df.ring
        {
            ring.sync_prefix(
                &df.shared,
                &self.shared.gdn_pool,
                input,
                copies,
                restore,
                stream,
            )?;
        }
        Ok(())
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
        self.dflash2
            .as_ref()
            .is_some_and(|df| df.sync_launched_in_round)
            || self.mtp.as_ref().is_some_and(|m| m.sync_launched_in_round)
    }

    fn set_spec_gpu_timing(&mut self, enabled: bool) {
        self.spec_timer.set_enabled(enabled);
    }

    fn finish_spec_gpu_timing(&mut self) -> Option<crate::blocks::SpecGpuTiming> {
        self.spec_timer.finish_already_synced(false);
        self.spec_timer.take_last()
    }

    #[inline]
    fn kv_host_bytes_per_block(&self) -> usize {
        self.kv_host_bytes_per_block_impl()
    }

    fn evict_kv_block_to_host_async(
        &self,
        block_id: usize,
        dst_host_buf: HostMutPtr,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        self.evict_kv_block_to_host_async_impl(block_id, dst_host_buf, dma_stream, done_event)
    }

    fn prefetch_kv_block_from_host_async(
        &self,
        src_host_buf: HostPtr,
        block_id: usize,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        self.prefetch_kv_block_from_host_async_impl(src_host_buf, block_id, dma_stream, done_event)
    }

    #[inline]
    fn gdn_host_bytes_per_slot(&self) -> usize {
        self.gdn_host_bytes_per_slot_impl()
    }

    fn evict_gdn_slot_to_host_async(
        &self,
        slot: usize,
        dst_host_buf: HostMutPtr,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        self.evict_gdn_slot_to_host_async_impl(slot, dst_host_buf, dma_stream, done_event)
    }

    fn prefetch_gdn_slot_from_host_async(
        &self,
        src_host_buf: HostPtr,
        slot: usize,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        self.prefetch_gdn_slot_from_host_async_impl(src_host_buf, slot, dma_stream, done_event)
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
        self.forward_target_layers(
            sess,
            comm,
            dims.num_seqs,
            dims.num_tokens,
            dims.max_q_len,
            dims.max_kv_len,
            dims.max_blocks_per_seq,
            DevicePtr::null(),
            false,
            stream,
        )?;
        self.vision.clear_pending();
        let hidden = read_fp16_hidden_f32(
            &self.scratch.d_hidden,
            dims.num_tokens as usize,
            self.shared.hidden_size as usize,
            self.shared.rank,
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
            self.shared.kv_arena.dummy_block,
            self.shared.kv_arena.block_size,
            self.shared.gdn_pool.dummy_slot,
        )?;
        let Some(hidden) = self.embed_step(sess, comm, &step, stream)? else {
            return Ok(None);
        };
        if self.shared.rank != 0 {
            return Ok(Some(Vec::new()));
        }
        Ok(Some(pool_and_normalize(
            &hidden,
            token_ids.len(),
            self.shared.hidden_size as usize,
            pooling,
            dimensions,
        )))
    }

    fn has_vision_tower(&self) -> bool {
        self.vision.has_vision()
    }

    fn warmup_comm(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        stream: OnecatStream,
    ) -> Result<()> {
        let sh = &self.shared;
        if sh.use_hc
            && sh.tp_size == 4
            && matches!(sh.hidden_size, 2048 | 2560)
            && let Some(c) = comm
        {
            let _ = self.exec_view(false).ensure_hc_peer_pool(sess, c, stream);
        }
        if self.lm_head.is_sharded() || self.dflash2.is_some() || sh.use_hc {
            let _ = self.lm_head.ensure_p2p_ll_ready(comm, false)?;
        }
        if let Some(ref mtp) = self.mtp
            && let Some(ref own) = mtp.own_lm_head
            && own.is_sharded()
        {
            let _ = own.ensure_p2p_ll_ready(comm, false)?;
        }
        Ok(())
    }

    fn create_prefill_lane_runner(
        &self,
        lane_sess: &Session,
        max_chunk_tokens: usize,
        stream: OnecatStream,
    ) -> Result<Option<Box<dyn PrefillLaneRunner>>> {
        Ok(Some(Box::new(Qwen4PrefillLaneRunner::new(
            lane_sess,
            Arc::clone(&self.shared),
            max_chunk_tokens,
            stream,
        )?)))
    }
}
