// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — `ModelRunner` trait implementation for `Qwen35DenseRank`.

use std::ffi::c_void;
use std::sync::Arc;

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, Event, GraphCache, HostMutPtr, HostPtr, OnecatStream, Session,
};
use onecat_plan::{AccelerationProfile, LmHeadTop1Policy, SPEC_VERIFY_K_CEIL};

use crate::blocks::PoolingStrategy;
use crate::blocks::dflash2::DFlash2RoundLayout;
use crate::{
    GraphCaptureDims, MTP_DRAFT_GRAPH_BASE, MTP_VERIFY_GRAPH_BASE, ModelRunner, MtpRoundInput,
    MtpSyncInput, PrefillLaneRunner, StepInput, spec_graph_key,
};

use super::Qwen35DenseRank;
use super::prefill_lane::Qwen35PrefillLaneRunner;

impl ModelRunner for Qwen35DenseRank {
    fn supports_lora(&self) -> bool {
        true
    }
    fn load_lora_adapter(
        &mut self,
        sess: &Session,
        name: &str,
        path: &std::path::Path,
        stream: OnecatStream,
    ) -> Result<crate::LoraAdapterSummary> {
        let sh = &self.shared;
        let dims = crate::blocks::lora::Geometry {
            hidden: sh.hidden_size as usize,
            head_dim: sh.head_dim as usize,
            q: (sh.local_q_heads * sh.head_dim) as usize,
            kv: (sh.local_kv_heads * sh.head_dim) as usize,
            intermediate: sh.inter_local as usize,
            max_tokens: self.scratch.d_hidden.len() / (2 * sh.hidden_size as usize),
            attention: sh
                .layers
                .iter()
                .map(|layer| match &layer.attn {
                    super::types::AttnBlockWeights::Gdn(_) => None,
                    super::types::AttnBlockWeights::Full(attn) => Some(attn.qkv.has_output_gate()),
                })
                .collect(),
        };
        self.lora.load(
            sess,
            name,
            path,
            (sh.rank, sh.tp_size),
            dims,
            self.scratch.d_gate_up.len(),
            stream,
        )
    }
    fn unload_lora_adapter(&mut self, name: &str) -> Result<bool> {
        Ok(self.lora.unload(name))
    }
    fn list_lora_adapters(&self) -> Vec<crate::LoraAdapterSummary> {
        self.lora.list()
    }
    fn prepare_step(
        &mut self,
        sess: &Session,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        self.step_io.validate_step(input)?;
        self.lora.prepare(input, stream)?;
        self.vision.clear_pending();
        if let Some(ref mut df) = self.dflash2 {
            df.invalidate_bt_cache();
        }
        if let Some(ref mut mtp) = self.mtp {
            mtp.invalidate_bt_cache();
        }
        self.shared.gdn_pool.reclaim_abandoned_verify_round_shared();
        self.shared
            .gdn_pool
            .zero_slots_shared(&input.reset_state_slots, stream)?;
        self.flush_pending_gdn_replays(sess, &input.state_slots, stream)?;
        let _ = self.vision.prepare_prefill(
            sess,
            input.is_pure_decode,
            &input.vision_inputs,
            stream,
        )?;
        let gdn_pool = &self.shared.gdn_pool;
        self.step_io
            .upload_step(input, |s| gdn_pool.translate_slot(s), stream)
    }

    fn prepare_graph_capture(
        &mut self,
        _sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        self.lora.clear();
        self.vision.clear_pending();
        if let Some(ref mut df) = self.dflash2 {
            df.invalidate_bt_cache();
        }
        if let Some(ref mut mtp) = self.mtp {
            mtp.invalidate_bt_cache();
        }
        self.step_io.prepare_decode_graph_capture(
            bucket_size,
            self.shared.kv_arena.dummy_block,
            self.shared.kv_arena.block_size,
            self.shared.gdn_pool.phys_dummy_slot,
            self.shared.graph_max_kv_len,
            stream,
        )
    }

    fn prepare_graph_replay(
        &mut self,
        sess: &Session,
        input: &StepInput,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.lora.clear();
        self.vision.clear_pending();
        if let Some(ref mut df) = self.dflash2 {
            df.invalidate_bt_cache();
        }
        if let Some(ref mut mtp) = self.mtp {
            mtp.invalidate_bt_cache();
        }
        debug_assert!(input.is_pure_decode && (input.num_seqs as usize) <= bucket_size);
        self.shared.gdn_pool.reclaim_abandoned_verify_round_shared();
        self.shared
            .gdn_pool
            .zero_slots_shared(&input.reset_state_slots, stream)?;
        self.flush_pending_gdn_replays(sess, &input.state_slots, stream)?;
        let gdn_pool = &self.shared.gdn_pool;
        self.step_io.prepare_decode_graph_replay(
            input,
            bucket_size,
            self.shared.kv_arena.dummy_block,
            self.shared.kv_arena.block_size,
            gdn_pool.phys_dummy_slot,
            |s| gdn_pool.translate_slot(s),
            stream,
        )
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
        let res = self.forward_target_layers_cancelable(
            sess,
            comm,
            num_seqs,
            num_tokens,
            max_q_len,
            max_kv_len,
            max_blocks_per_seq,
            DevicePtr::null(),
            cancel,
            stream,
        );
        self.lora.clear();
        self.vision.clear_pending();
        if !res? {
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
                0,
                0,
                stream,
            )?;
        }
        Ok(crate::ForwardOutcome::Completed(self.lm_head.logits_ptr()))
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
        let use_p2p_ll = self.accel.lm_head_top1.policy == LmHeadTop1Policy::P2pLl1HopTop1x;
        self.lm_head.finish_greedy_argmax(
            comm,
            num_rows,
            DeviceMutPtr::from_typed(out_token_ids),
            self.mtp.is_some() || self.dflash2.is_some(),
            use_p2p_ll,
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
        self.shared.kv_arena.usable_blocks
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
        Some(&self.accel)
    }

    #[inline]
    fn has_mtp(&self) -> bool {
        self.mtp.is_some() || self.dflash2.is_some()
    }

    #[inline]
    fn mtp_steps(&self) -> usize {
        self.max_spec_steps()
    }

    #[inline]
    fn mtp_max_batch(&self) -> usize {
        self.dflash2.as_ref().map_or_else(
            || self.mtp.as_ref().map_or(0, |m| m.max_batch),
            |df| df.max_batch(),
        )
    }

    #[inline]
    fn spec_capture_widths(&self) -> Vec<usize> {
        crate::blocks::dflash2::discrete_spec_capture_widths(self.mtp_steps())
    }

    #[inline]
    fn set_mtp_capture_width(&mut self, k: usize) {
        // Stage 2 (wide verification): see qwen4_moe/runner.rs — capture widths may exceed
        // the model drafter's step count up to the fused-GDN verify ceiling.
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

    fn has_vision_tower(&self) -> bool {
        self.vision.has_vision()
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
        self.mtp_sync_launched_in_round_impl()
    }

    fn set_spec_gpu_timing(&mut self, enabled: bool) {
        self.spec_timer.set_enabled(enabled);
        if let Some(ref mut df) = self.dflash2 {
            df.spec_timer.set_enabled(enabled);
        }
    }

    fn finish_spec_gpu_timing(&mut self) -> Option<crate::blocks::SpecGpuTiming> {
        if let Some(ref mut df) = self.dflash2 {
            df.spec_timer.finish_already_synced(false);
            return df.spec_timer.take_last();
        }
        self.spec_timer.finish_already_synced(self.last_spec_fused);
        self.spec_timer.take_last()
    }

    #[inline]
    fn kv_host_bytes_per_block(&self) -> usize {
        self.shared.kv_arena.host_bytes_per_block()
    }

    fn evict_kv_block_to_host_async(
        &self,
        block_id: usize,
        dst_host_buf: HostMutPtr,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        self.shared.kv_arena.evict_block_to_host_async(
            block_id,
            dst_host_buf,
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
        self.shared.kv_arena.prefetch_block_from_host_async(
            src_host_buf,
            block_id,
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
        sess: &Session,
        comm: Option<&Comm>,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.lm_head.is_sharded() || self.dflash2.is_some() {
            let _ = self.lm_head.ensure_p2p_ll_ready(comm, false)?;
        }
        if self.mtp.is_some() || self.dflash2.is_some() {
            self.lm_head.ensure_hot_nvfp4_draft_ready(
                sess,
                comm,
                &self.scratch.d_workspace,
                stream,
            )?;
        }
        Ok(())
    }

    fn create_prefill_lane_runner(
        &self,
        lane_sess: &Session,
        max_chunk_tokens: usize,
        stream: OnecatStream,
    ) -> Result<Option<Box<dyn PrefillLaneRunner>>> {
        let runner = Qwen35PrefillLaneRunner::new(
            Arc::clone(&self.shared),
            lane_sess,
            max_chunk_tokens,
            stream,
        )?;
        Ok(Some(Box::new(runner)))
    }
}

impl Qwen35DenseRank {
    /// Zero-copy active-prefix `block_table` diff + overlapped DFlash2 draft & verify prep.
    /// Avoids copying 32 KiB of `block_table` into pinned memory every round and skips
    /// `d_draft_out_ids` D2H on non-zero ranks when `!need_draft_d2h`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dflash2_prepare_draft_direct(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        round: &MtpRoundInput,
        bucket_size: Option<usize>,
        need_draft_d2h: bool,
        stream: OnecatStream,
    ) -> Result<DFlash2RoundLayout> {
        let actual_b = round.num_seqs as usize;
        let df = self
            .dflash2
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("Qwen35 DFlash2 state not initialized"))?;
        df.finish_pending_draft_d2h(sess)?;
        if actual_b == 0 || actual_b > df.shared.max_batch {
            bail!(
                "Qwen35 DFlash2: num_seqs {actual_b} out of 1..={}",
                df.shared.max_batch
            );
        }
        let active_k = (round.mtp_steps as usize).clamp(1, df.shared.steps);
        let k1 = active_k + 1;
        let has_rope_delta = round.rope_pos_deltas.iter().any(|&d| d != 0);
        let use_graph = !has_rope_delta
            && bucket_size.is_some_and(|b| {
                let dk = spec_graph_key(MTP_DRAFT_GRAPH_BASE, b, active_k, df.shared.steps);
                let vk = spec_graph_key(MTP_VERIFY_GRAPH_BASE, b, active_k, df.shared.steps);
                b <= df.shared.max_batch && graph_cache.has(dk) && graph_cache.has(vk)
            });
        let eff_b = if use_graph {
            bucket_size.unwrap_or(actual_b)
        } else {
            actual_b
        };
        let mut row_copy_lens = [0usize; 64];
        anyhow::ensure!(
            eff_b <= row_copy_lens.len(),
            "Qwen35 DFlash2: eff_b {eff_b} > 64"
        );
        let dst_stride = if use_graph {
            df.shared.host.max_blocks_per_seq_cap
        } else {
            (round.max_blocks_per_seq as usize).max(1)
        };
        let src_stride = round.max_blocks_per_seq as usize;
        let dummy_kv = df.shared.host.dummy_kv_block;
        let block_size_i32 = df.shared.host.block_size;
        let block_size = (block_size_i32 as usize).max(1);
        let dummy_slot = dummy_kv * block_size_i32;

        df.last_verify_eff_b = eff_b;
        df.last_verify_k = active_k;
        df.sync_launched_in_round = false;
        let s = df.meta_slot_elems;
        let mask_id = df.shared.mask_token_id;
        for (i, copy_slot) in row_copy_lens[..actual_b].iter_mut().enumerate() {
            let base_len = round.base_kv_lens[i];
            let seq_kv_len = base_len + k1 as i32;
            df.h_df_meta_slab[3 * s + i] = seq_kv_len;
            df.h_df_meta_slab[4 * s + i] = (i * k1) as i32;
            *copy_slot = (seq_kv_len.max(1) as usize)
                .div_ceil(block_size)
                .min(src_stride)
                .min(dst_stride);
            let delta = round.rope_pos_deltas.get(i).copied().unwrap_or(0);
            for j in 0..k1 {
                df.h_df_meta_slab[i * k1 + j] = if j == 0 {
                    round.last_accepted_tokens[i]
                } else {
                    mask_id
                };
                df.h_df_meta_slab[s + i * k1 + j] = (base_len + delta + j as i32).max(0);
                df.h_df_meta_slab[2 * s + i * k1 + j] = round.verify_slot_mapping[i * k1 + j];
            }
        }
        for i in actual_b..eff_b {
            df.h_df_meta_slab[3 * s + i] = k1 as i32;
            df.h_df_meta_slab[4 * s + i] = (i * k1) as i32;
            for j in 0..k1 {
                df.h_df_meta_slab[i * k1 + j] = if j == 0 { 0 } else { mask_id };
                df.h_df_meta_slab[s + i * k1 + j] = j as i32;
                df.h_df_meta_slab[2 * s + i * k1 + j] =
                    dummy_slot + (j as i32).min(block_size_i32 - 1);
            }
        }
        df.h_df_meta_slab[4 * s + eff_b] = (eff_b * k1) as i32;

        let copy_stream = sess.copy_stream();
        let overlapped_df_h2d = df.prev_round_synced_async;
        df.prev_round_synced_async = false;
        let upload_stream = if overlapped_df_h2d {
            copy_stream
        } else {
            stream
        };
        df.d_df_meta_slab
            .copy_from_host_slice(&df.h_df_meta_slab[..5 * s], upload_stream)?;

        if df.last_uploaded_bt_stride != dst_stride {
            df.last_uploaded_bt_row_lens.fill(0);
            df.last_uploaded_bt_stride = dst_stride;
        }
        let needed_bt = eff_b * dst_stride;
        if df.last_uploaded_bt.len() < needed_bt {
            df.last_uploaded_bt.resize(needed_bt, 0);
        }
        if df.last_uploaded_bt_row_lens.len() < eff_b {
            df.last_uploaded_bt_row_lens.resize(eff_b, 0);
        }
        let dummy_row = [dummy_kv];
        for (i, &copy_len) in row_copy_lens.iter().enumerate().take(eff_b) {
            let row_off = i * dst_stride;
            let prev_len = df.last_uploaded_bt_row_lens[i];
            let src_row: &[i32] = if i < actual_b && copy_len > 0 {
                &round.block_table[i * src_stride..i * src_stride + copy_len]
            } else {
                &dummy_row
            };
            let cached = &df.last_uploaded_bt[row_off..row_off + prev_len.min(src_row.len())];
            let (diff_lo, diff_hi) =
                super::mtp_exec::block_table_diff_range(prev_len, cached, src_row);
            if diff_lo < diff_hi {
                let rng = row_off + diff_lo..row_off + diff_hi;
                df.h_ver_block_table[rng.clone()].copy_from_slice(&src_row[diff_lo..diff_hi]);
                ops_mem::memcpy_h2d_slice_async(
                    DeviceMutPtr::from_buf_offset(
                        &self.step_io.d_block_table,
                        (row_off + diff_lo) * 4,
                    ),
                    &df.h_ver_block_table[rng.clone()],
                    upload_stream,
                )?;
                df.last_uploaded_bt[rng].copy_from_slice(&src_row[diff_lo..diff_hi]);
                df.last_uploaded_bt_row_lens[i] = src_row.len();
            }
        }
        if overlapped_df_h2d {
            df.df_meta_h2d_done_ev.record(upload_stream)?;
            ops_mem::stream_wait_event(stream, &df.df_meta_h2d_done_ev)?;
        }

        let layout = DFlash2RoundLayout {
            actual_b,
            eff_b,
            active_k,
            k1,
            dst_stride,
            use_graph,
            has_rope_delta,
        };
        df.ver_meta_safe_ev.record(stream)?;
        df.spec_timer.mark_start(sess, stream)?;
        if use_graph {
            let dk = spec_graph_key(MTP_DRAFT_GRAPH_BASE, eff_b, active_k, df.shared.steps);
            graph_cache.launch(dk, stream)?;
        } else {
            df.forward_draft(
                sess,
                comm,
                self.shared.embed_tokens,
                &self.lm_head,
                &self.step_io.d_block_table,
                &self.scratch.d_workspace,
                eff_b,
                active_k,
                round.max_kv_len,
                dst_stride as i32,
                stream,
            )?;
        }
        df.spec_timer.mark_after_draft(stream)?;
        if need_draft_d2h {
            df.draft_ids_ready_ev.record(stream)?;
        }

        df.fill_verify_meta_slab(Some(&self.shared.gdn_pool), round, layout, false);
        ops_mem::stream_wait_event(copy_stream, &df.ver_meta_safe_ev)?;
        df.upload_verify_meta_slab(has_rope_delta, copy_stream)?;
        df.ver_meta_h2d_done_ev.record(copy_stream)?;

        ops_mem::stream_wait_event(stream, &df.ver_meta_h2d_done_ev)?;
        if !use_graph {
            df.scatter_draft_tokens_to_verify(eff_b, active_k, stream)?;
        }
        if need_draft_d2h {
            ops_mem::stream_wait_event(copy_stream, &df.draft_ids_ready_ev)?;
            df.d_draft_out_ids
                .copy_to_host_slice(&mut df.h_draft_ids[..actual_b * active_k], copy_stream)?;
            df.draft_d2h_pending = true;
        }
        Ok(layout)
    }
}
