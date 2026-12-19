// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — `ModelRunner` Implementation for `Gemma4Rank` (CUDA Graph Capture/Replay,
// Dual-Arena HiCache KV DMA, Q-Only MTP / N-gram Speculation, and Real GPU Embeddings).
//
// Zero unsafe. Zero production `.unwrap()/.expect()`.

use std::ffi::c_void;

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    Comm, DeviceMutPtr, Event, GraphCache, HostMutPtr, HostPtr, OnecatStream, Session,
};
use onecat_plan::AccelerationProfile;

use crate::blocks::{
    NgramLookupDrafter, PoolingStrategy, build_dummy_embed_step, pool_and_normalize,
    read_fp16_hidden_f32,
};
use crate::{GraphCaptureDims, ModelRunner, MtpRoundInput, MtpSyncInput, StepInput};

use super::Gemma4Rank;

impl ModelRunner for Gemma4Rank {
    fn prepare_step(
        &mut self,
        _sess: &Session,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        self.step_io.validate_step(input)?;
        self.pending_vision.clear();
        if !input.is_pure_decode && !input.vision_inputs.is_empty() {
            self.pending_vision.extend_from_slice(&input.vision_inputs);
        }
        // Clamp out-of-range / multimodal token IDs to 0 for PLE table lookup (`gemma4.py:880`).
        self.ple_clamped_uploaded = false;
        if let Some(ref ple) = self.ple_global {
            let clamped: Vec<i32> = input
                .token_ids
                .iter()
                .map(|&t| if t >= 0 && t < ple.ple_vocab { t } else { 0 })
                .collect();
            self.bufs
                .d_ple_tok_ids
                .copy_from_host_slice(&clamped, stream)?;
            self.ple_clamped_uploaded = true;
        }
        self.step_io.upload_step(input, |s| s, stream)
    }

    fn prepare_graph_capture(
        &mut self,
        _sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        self.pending_vision.clear();
        self.ple_clamped_uploaded = false;
        if self.ple_global.is_some() {
            ops_mem::memset_async(
                DeviceMutPtr::from_buf(&self.bufs.d_ple_tok_ids),
                0,
                bucket_size * 4,
                stream,
            )?;
            self.ple_clamped_uploaded = true;
        }
        self.step_io.prepare_decode_graph_capture(
            bucket_size,
            self.bufs.dummy_kv_block,
            self.bufs.block_size,
            0,
            self.graph_max_kv_len,
            stream,
        )
    }

    fn prepare_graph_replay(
        &mut self,
        _sess: &Session,
        input: &StepInput,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        debug_assert!(input.is_pure_decode);
        self.pending_vision.clear();
        self.ple_clamped_uploaded = false;
        if let Some(ref ple) = self.ple_global {
            let mut clamped = vec![0i32; bucket_size];
            for (dst, &t) in clamped.iter_mut().zip(input.token_ids.iter()) {
                *dst = if t >= 0 && t < ple.ple_vocab { t } else { 0 };
            }
            self.bufs
                .d_ple_tok_ids
                .copy_from_host_slice(&clamped, stream)?;
            self.ple_clamped_uploaded = true;
        }
        self.step_io.prepare_decode_graph_replay(
            input,
            bucket_size,
            self.bufs.dummy_kv_block,
            self.bufs.block_size,
            0,
            |s| s,
            stream,
        )?;
        if self.ple_global.is_some() {
            // PLE requires host-side clamping (`token_id >= ple_vocab -> 0`) into `d_ple_tok_ids`
            // on every decode step; zero-host GPU decode-ring lookahead only advances `d_token_ids`
            // and would leave `d_ple_tok_ids` stale across lookahead steps.
            self.step_io.unregister_decode_ring();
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
        self.bufs.usable_kv_blocks
    }

    #[inline]
    fn usable_gdn_slots(&self) -> usize {
        if let Some(ref mtp) = self.gemma4_mtp {
            mtp.max_batch
        } else if let Some(ref d) = self.ngram_drafter {
            self.max_batch + 2 + d.max_batch() * (d.steps() + 1)
        } else {
            self.max_batch
        }
    }

    #[inline]
    fn accel_profile(&self) -> Option<&AccelerationProfile> {
        Some(&self.accel)
    }

    #[inline]
    fn has_mtp(&self) -> bool {
        self.gemma4_mtp.is_some() || self.ngram_drafter.is_some()
    }

    #[inline]
    fn mtp_steps(&self) -> usize {
        if let Some(ref m) = self.gemma4_mtp {
            m.steps
        } else {
            self.ngram_drafter
                .as_ref()
                .map_or(0, NgramLookupDrafter::steps)
        }
    }

    #[inline]
    fn mtp_max_batch(&self) -> usize {
        if let Some(ref m) = self.gemma4_mtp {
            m.max_batch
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
        let k1 = self.mtp_steps() + 1;
        self.pending_vision.clear();
        self.ple_clamped_uploaded = false;
        if self.ple_global.is_some() {
            ops_mem::memset_async(
                DeviceMutPtr::from_buf(&self.bufs.d_ple_tok_ids),
                0,
                bucket_size * k1 * 4,
                stream,
            )?;
            self.ple_clamped_uploaded = true;
        }
        let _ = self.step_io.prepare_verify_graph_capture(
            bucket_size,
            k1,
            self.bufs.dummy_kv_block,
            self.bufs.block_size,
            0,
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
        let k1 = self.mtp_steps() + 1;
        self.forward_backbone_tokens(
            sess,
            comm,
            bucket_size as i32,
            (bucket_size * k1) as i32,
            k1 as i32,
            self.graph_max_kv_len,
            self.step_io.max_blocks_per_seq_cap as i32,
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
        _sess: &Session,
        _comm: Option<&Comm>,
        input: &StepInput,
        sampled_tokens: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        if self.gemma4_mtp.is_some() {
            self.gemma4_mtp_prefill_sync(input, stream)?;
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
        if self.gemma4_mtp.is_some() {
            self.execute_gemma4_mtp_round(sess, comm, graph_cache, round, bucket_size, stream)
        } else {
            self.execute_ngram_round_impl(sess, comm, graph_cache, round, bucket_size, stream)
        }
    }

    fn execute_mtp_sync(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        _graph_cache: &GraphCache,
        sync: &MtpSyncInput,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.gemma4_mtp.is_some() {
            self.execute_gemma4_mtp_sync(sync, stream)
        } else {
            self.execute_ngram_sync_impl(sync)
        }
    }

    #[inline]
    fn kv_host_bytes_per_block(&self) -> usize {
        let s = self
            .bufs
            .sliding_kv_arena
            .as_ref()
            .map_or(0, |a| a.host_bytes_per_block());
        let f = self
            .bufs
            .full_kv_arena
            .as_ref()
            .map_or(0, |a| a.host_bytes_per_block());
        s + f
    }

    fn evict_kv_block_to_host_async(
        &self,
        block_id: usize,
        dst_host_buf: HostMutPtr,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        let mut off = 0usize;
        if let Some(ref s) = self.bufs.sliding_kv_arena {
            off += s.evict_block_to_host_async(block_id, dst_host_buf, dma_stream, done_event)?;
        }
        if let Some(ref f) = self.bufs.full_kv_arena {
            off += f.evict_block_to_host_async(
                block_id,
                dst_host_buf.byte_add(off),
                dma_stream,
                done_event,
            )?;
        }
        Ok(off)
    }

    fn prefetch_kv_block_from_host_async(
        &self,
        src_host_buf: HostPtr,
        block_id: usize,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        let mut off = 0usize;
        if let Some(ref s) = self.bufs.sliding_kv_arena {
            off +=
                s.prefetch_block_from_host_async(src_host_buf, block_id, dma_stream, done_event)?;
        }
        if let Some(ref f) = self.bufs.full_kv_arena {
            off += f.prefetch_block_from_host_async(
                src_host_buf.byte_add(off),
                block_id,
                dma_stream,
                done_event,
            )?;
        }
        Ok(off)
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
        self.forward_backbone_tokens(
            sess,
            comm,
            dims.num_seqs,
            dims.num_tokens,
            dims.max_q_len,
            dims.max_kv_len,
            dims.max_blocks_per_seq,
            stream,
        )?;
        let hidden = read_fp16_hidden_f32(
            &self.bufs.d_hidden,
            dims.num_tokens as usize,
            self.hidden_size as usize,
            self.rank,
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
        let step =
            build_dummy_embed_step(token_ids, self.bufs.dummy_kv_block, self.bufs.block_size, 0)?;
        let Some(hidden) = self.embed_step(sess, comm, &step, stream)? else {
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

    fn has_vision_tower(&self) -> bool {
        self.vision_bridge.is_some() || self.unified_vision.is_some()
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
