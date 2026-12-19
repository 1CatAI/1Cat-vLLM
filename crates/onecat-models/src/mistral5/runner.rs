// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — ModelRunner trait implementation for Mistral5Rank (NemoChonk).
// Pure safe Rust (zero unsafe, zero production unwrap/expect).

use std::ffi::c_void;
use std::sync::Arc;

use anyhow::{Result, ensure};
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, Event, GraphCache, HostMutPtr, HostPtr, OnecatDtype,
    OnecatStream, Session, device_query,
};
use onecat_plan::AccelerationProfile;

use crate::blocks::{
    ForwardOutcome, PoolingStrategy, SpecGpuTiming, StepCancelContext, build_dummy_embed_step,
    pool_and_normalize, read_fp16_hidden_f32,
};
use crate::{
    GraphCaptureDims, LinearWeight, ModelRunner, MtpRoundInput, MtpSyncInput, PrefillLaneRunner,
    StepInput,
};

use super::m8_pack::{
    MIN_FREE_AFTER_STATIC_M8, estimate_static_m8_bytes, has_static_m8, pack_m8_pair,
    pack_m8_single, pack_m8_triple, pack_mistral5_static_m8_unchecked,
};
use super::prefill_lane::Mistral5PrefillLaneRunner;
use super::types::{
    DownProjRepCache, Mistral5ExecView, Mistral5FfnWeights, Mistral5LatentMoEWeights, Mistral5Rank,
    StaticM8Dims,
};
use super::{comm_sync_vram_bounds, qpn8_qpn4_bytes};

impl ModelRunner for Mistral5Rank {
    fn prepare_step(
        &mut self,
        _sess: &Session,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        self.step_io.validate_step(input)?;
        self.vision
            .stage_prefill(input.is_pure_decode, &input.vision_inputs)?;
        self.shared
            .gdn_pool
            .zero_slots_shared(&input.reset_state_slots, stream)?;

        let num_seqs = input.num_seqs as usize;
        let phys_slots = self
            .shared
            .gdn_pool
            .map_logical_slots_to_phys(&input.state_slots[..num_seqs])?;
        self.h_gdn_state_slots[..num_seqs].copy_from_slice(&phys_slots);
        self.step_io.upload_step(input, |s| s, stream)?;
        self.d_gdn_state_slots
            .copy_from_host_slice(&self.h_gdn_state_slots[..num_seqs], stream)?;
        if let Some(ref mut mtp) = self.mtp {
            mtp.invalidate_after_flat_bt_write(
                input.block_table.len(),
                self.step_io.max_blocks_per_seq_cap,
            );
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
        let ev = Mistral5ExecView {
            shared: &self.shared,
            scratch: &self.scratch,
            step_io: &self.step_io,
            d_gdn_state_slots: &self.d_gdn_state_slots,
            d_embed_local_ids: None,
            allow_fused_1stage_ar: true,
        };
        let completed = ev.forward_backbone(
            sess,
            comm,
            dims,
            None,
            Some(&mut self.vision),
            cancel,
            stream,
        )?;
        if !completed {
            return Ok(ForwardOutcome::Aborted);
        }
        if self.lm_head.is_sharded() || self.shared.ctx.rank == 0 {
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
        self.h_gdn_state_slots[..bucket_size].fill(self.shared.gdn_pool.phys_dummy_slot);
        let dims = self.step_io.prepare_decode_graph_capture(
            bucket_size,
            self.shared.dsa_kv.virtual_dummy_block,
            self.shared.dsa_kv.block_size,
            self.shared.gdn_pool.dummy_slot,
            self.shared.graph_max_kv_len,
            stream,
        )?;
        self.d_gdn_state_slots
            .copy_from_host_slice(&self.h_gdn_state_slots[..bucket_size], stream)?;
        if let Some(ref mut mtp) = self.mtp {
            mtp.invalidate_after_strided_bt_write(0, bucket_size, 1);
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
        self.shared
            .gdn_pool
            .zero_slots_shared(&input.reset_state_slots, stream)?;
        let phys_slots = self
            .shared
            .gdn_pool
            .map_logical_slots_to_phys(&input.state_slots[..actual_b])?;
        self.h_gdn_state_slots[..actual_b].copy_from_slice(&phys_slots);
        self.h_gdn_state_slots[actual_b..bucket_size].fill(self.shared.gdn_pool.phys_dummy_slot);
        let dst_stride = self.step_io.max_blocks_per_seq_cap;
        let active_cols = (input.max_blocks_per_seq.max(0) as usize).min(dst_stride);
        if bucket_size == 1
            && actual_b == 1
            && let Some(prev) = self
                .mtp
                .as_ref()
                .and_then(|m| m.bt_dirty_cols.first().copied())
            && prev > active_cols
        {
            ops_mem::memset_async(
                DeviceMutPtr::from_buf_offset(&self.step_io.d_block_table, active_cols * 4),
                0xFF,
                (prev - active_cols) * 4,
                stream,
            )?;
        }
        self.step_io.prepare_decode_graph_replay(
            input,
            bucket_size,
            self.shared.dsa_kv.virtual_dummy_block,
            self.shared.dsa_kv.block_size,
            self.shared.gdn_pool.dummy_slot,
            |s| s,
            stream,
        )?;
        self.d_gdn_state_slots
            .copy_from_host_slice(&self.h_gdn_state_slots[..bucket_size], stream)?;
        if let Some(ref mut mtp) = self.mtp {
            mtp.invalidate_after_strided_bt_write(actual_b, bucket_size, active_cols);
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
        self.shared.graph_max_kv_len
    }

    #[inline]
    fn usable_kv_blocks(&self) -> usize {
        self.shared.dsa_kv.usable_virtual_blocks
    }

    #[inline]
    fn usable_gdn_slots(&self) -> usize {
        self.shared.gdn_pool.usable_slots
    }

    #[inline]
    fn num_gdn_prefix_slots(&self) -> usize {
        self.shared.gdn_pool.prefix_slots
    }

    fn restore_gdn_states(&mut self, copies: &[(i32, i32)], stream: OnecatStream) -> Result<()> {
        self.shared
            .gdn_pool
            .restore_prefix_states_main(copies, stream)
    }

    fn save_gdn_states(&mut self, copies: &[(i32, i32)], stream: OnecatStream) -> Result<()> {
        self.shared.gdn_pool.save_prefix_states(copies, stream)
    }

    fn release_gdn_slots(&mut self, slots: &[i32]) {
        self.shared.gdn_pool.release_slots_shared(slots);
    }

    #[inline]
    fn accel_profile(&self) -> Option<&AccelerationProfile> {
        Some(&self.shared.ctx.accel)
    }

    #[inline]
    fn has_mtp(&self) -> bool {
        self.mtp.is_some() && self.shared.weights.mtp.is_some()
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
        self.vision.clear_pending();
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
        self.vision.clear_pending();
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
        self.vision.clear_pending();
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

    fn take_last_draft_dist(&mut self) -> Option<crate::DraftTopKDist> {
        self.mtp.as_mut().and_then(|m| m.last_draft_dist.take())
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
        self.shared.dsa_kv.host_bytes_per_block(self.mtp.is_some())
    }

    fn evict_kv_block_to_host_async(
        &self,
        block_id: usize,
        dst_host_buf: HostMutPtr,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        self.shared.dsa_kv.evict_block_to_host_async(
            block_id,
            dst_host_buf,
            self.shared.mtp_kv_layer.as_ref(),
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
        self.shared.dsa_kv.prefetch_block_from_host_async(
            src_host_buf,
            block_id,
            self.shared.mtp_kv_layer.as_ref(),
            dma_stream,
            done_event,
        )
    }

    #[inline]
    fn gdn_host_bytes_per_slot(&self) -> usize {
        self.shared.gdn_pool.host_bytes_per_slot()
    }

    fn evict_gdn_slot_to_host_async(
        &self,
        slot: usize,
        dst_host_buf: HostMutPtr,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        self.shared
            .gdn_pool
            .evict_slot_to_host_async(slot, dst_host_buf, dma_stream, done_event)
    }

    fn prefetch_gdn_slot_from_host_async(
        &self,
        src_host_buf: HostPtr,
        slot: usize,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        self.shared.gdn_pool.prefetch_slot_from_host_async(
            src_host_buf,
            slot,
            dma_stream,
            done_event,
        )
    }

    #[inline]
    fn has_vision_tower(&self) -> bool {
        self.vision.has_vision()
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
        let ev = Mistral5ExecView {
            shared: &self.shared,
            scratch: &self.scratch,
            step_io: &self.step_io,
            d_gdn_state_slots: &self.d_gdn_state_slots,
            d_embed_local_ids: None,
            allow_fused_1stage_ar: true,
        };
        ev.forward_backbone(sess, comm, dims, None, Some(&mut self.vision), None, stream)?;
        let hidden = read_fp16_hidden_f32(
            &self.scratch.d_hidden,
            dims.num_tokens as usize,
            self.shared.ctx.hidden_size as usize,
            self.shared.ctx.rank,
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
            self.shared.dsa_kv.virtual_dummy_block,
            self.shared.dsa_kv.block_size,
            self.shared.gdn_pool.dummy_slot,
        )?;
        let Some(hidden) = self.embed_step(sess, comm, &step, stream)? else {
            return Ok(None);
        };
        if self.shared.ctx.rank != 0 {
            return Ok(Some(Vec::new()));
        }
        Ok(Some(pool_and_normalize(
            &hidden,
            token_ids.len(),
            self.shared.ctx.hidden_size as usize,
            pooling,
            dimensions,
        )))
    }

    fn warmup_comm(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.lm_head.is_sharded() || self.mtp.is_some() {
            let _ = self.lm_head.ensure_p2p_ll_ready(comm, false)?;
        }
        let sh = &self.shared;
        let tp = sh.ctx.tp_size;
        let Some(comm_ref) = comm.filter(|_| tp > 1) else {
            return Ok(());
        };
        let latent_dim = sh.moe_latent_dim.max(0) as usize;
        let latent_local = sh.moe_latent_local.max(0) as usize;
        let hidden = sh.ctx.hidden_size.max(0) as usize;
        let per_layer_bytes = latent_dim.saturating_mul(hidden).saturating_mul(2);
        let moe_count = sh
            .weights
            .blocks
            .iter()
            .filter(|b| matches!(b.ffn, Mistral5FfnWeights::LatentMoE(_)))
            .count()
            + usize::from(sh.weights.mtp.is_some());
        if per_layer_bytes > 0 && moe_count > 0 {
            // Deterministic across all TP ranks (exact VRAM already reserved in `buffers.rs`).
            let gather_one = |moe: &Mistral5LatentMoEWeights| -> Result<()> {
                if moe.down_rep_cache.get().is_some() {
                    return Ok(());
                }
                if let LinearWeight::Fp16 { weight, n, k } = moe.down_proj
                    && (n as usize) == latent_local
                    && (k as usize) == hidden
                {
                    let dst = sess.alloc_buffer(per_layer_bytes)?;
                    ops_comm::all_gather(
                        comm_ref,
                        weight,
                        DeviceMutPtr::from_buf(&dst),
                        latent_local * hidden,
                        OnecatDtype::ONECAT_DTYPE_FP16,
                        stream,
                    )?;
                    let down_gate_shared_m8 = if let LinearWeight::Fp16 {
                        weight: sw1_w,
                        n: sw1_n,
                        k: sw1_k,
                    } = moe.shared_w1
                        && sw1_k == (hidden as i32)
                    {
                        pack_m8_triple(
                            sess,
                            DevicePtr::from_buf(&dst),
                            latent_dim as i32,
                            moe.gate_weight,
                            sh.num_experts,
                            sw1_w,
                            sw1_n,
                            hidden as i32,
                            stream,
                        )?
                    } else {
                        None
                    };
                    let down_gate_m8 = if down_gate_shared_m8.is_none() {
                        pack_m8_pair(
                            sess,
                            DevicePtr::from_buf(&dst),
                            latent_dim as i32,
                            moe.gate_weight,
                            sh.num_experts,
                            hidden as i32,
                            stream,
                        )?
                    } else {
                        None
                    };
                    let rep_m8 = if down_gate_shared_m8.is_none() && down_gate_m8.is_none() {
                        pack_m8_single(
                            sess,
                            DevicePtr::from_buf(&dst),
                            latent_dim as i32,
                            hidden as i32,
                            stream,
                        )?
                    } else {
                        None
                    };
                    let _ = moe.down_rep_cache.set(DownProjRepCache {
                        rep: dst,
                        rep_m8,
                        down_gate_m8,
                        down_gate_shared_m8,
                    });
                }
                Ok(())
            };
            for block in &sh.weights.blocks {
                if let Mistral5FfnWeights::LatentMoE(ref moe) = block.ffn {
                    gather_one(moe)?;
                }
            }
            if let Some(ref mtp_w) = sh.weights.mtp {
                gather_one(&mtp_w.moe)?;
            }
            ops_mem::stream_sync(stream)?;
        }

        // Cross-rank lockstep QPN8/QPN4 LM-head init (all TP ranks sync global min free VRAM).
        const TWO_GIB: usize = 2 * 1024 * 1024 * 1024;
        let (qpn8_b, qpn4_b) = if self.lm_head.is_active()
            && self.lm_head.qpn8_target().is_none()
            && self.shared.weights.lm_head_weight.as_fp16_ptr().is_some()
        {
            qpn8_qpn4_bytes(self.shared.weights.vocab_local, self.shared.ctx.hidden_size)
        } else {
            (0, 0)
        };
        let live_free = device_query(sess.device_id())?.free_vram_bytes as usize;
        let [min_pre, min_live, max_q8, max_q4_tot, max_floor] = comm_sync_vram_bounds(
            sess,
            Some(comm_ref),
            tp,
            [
                self.pre_kv_free_bytes,
                live_free,
                qpn8_b,
                qpn8_b.saturating_add(qpn4_b),
                self.warmup_floor_bytes,
            ],
            stream,
        )?;
        if qpn8_b > 0
            && min_pre >= max_q8.saturating_add(TWO_GIB)
            && min_live >= max_q8.saturating_add(max_floor)
        {
            let enable_qpn4 = qpn4_b > 0
                && min_pre >= max_q4_tot.saturating_add(TWO_GIB)
                && min_live >= max_q4_tot.saturating_add(max_floor);
            self.lm_head
                .init_qpn8_qpn4_heads(sess, enable_qpn4, stream)?;
            ops_mem::stream_sync(stream)?;
        }

        // Cross-rank lockstep static M8 weight packing (all TP ranks sync global min free VRAM).
        let m8_dims = StaticM8Dims::from_shared(&self.shared);
        let m8_est = if has_static_m8(&self.shared.weights) {
            0
        } else {
            estimate_static_m8_bytes(&self.shared.weights, m8_dims)
        };
        let live_after_qpn = device_query(sess.device_id())?.free_vram_bytes as usize;
        let [min_pre_m8, min_live_m8, max_est_m8, _, max_floor_m8] = comm_sync_vram_bounds(
            sess,
            Some(comm_ref),
            tp,
            [
                self.pre_kv_free_bytes,
                live_after_qpn,
                m8_est,
                0,
                self.warmup_floor_bytes,
            ],
            stream,
        )?;
        if max_est_m8 > 0
            && min_pre_m8 >= max_est_m8.saturating_add(MIN_FREE_AFTER_STATIC_M8)
            && min_live_m8 >= max_est_m8.saturating_add(max_floor_m8)
            && let Some(shared_mut) = Arc::get_mut(&mut self.shared)
        {
            pack_mistral5_static_m8_unchecked(sess, &mut shared_mut.weights, m8_dims, stream)?;
        }
        Ok(())
    }

    fn create_prefill_lane_runner(
        &self,
        lane_sess: &Session,
        max_chunk_tokens: usize,
        stream: OnecatStream,
    ) -> Result<Option<Box<dyn PrefillLaneRunner>>> {
        Ok(Some(Box::new(Mistral5PrefillLaneRunner::new(
            lane_sess,
            Arc::clone(&self.shared),
            max_chunk_tokens,
            stream,
        )?)))
    }
}
