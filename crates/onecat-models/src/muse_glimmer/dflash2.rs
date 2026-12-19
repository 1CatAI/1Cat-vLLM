// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — DFlash-2 parallel-block speculative decoding lifecycle for `MuseGlimmerRank`.
//
// Zero unsafe. Zero production `.unwrap()/.expect()`.

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, GraphCache, OnecatStream, Session};

use crate::blocks::SharedDFlash2Engine;
use crate::{
    MTP_SYNC_GRAPH_BASE, MTP_VERIFY_GRAPH_BASE, MtpRoundInput, MtpSyncInput, StepInput,
    spec_graph_key,
};

use super::MuseGlimmerRank;
use super::layers::forward_backbone;
use super::types::StepPtrs;

impl MuseGlimmerRank {
    #[inline]
    pub(super) fn df_ref(&self) -> Result<&SharedDFlash2Engine> {
        self.dflash2
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("MuseGlimmer DFlash-2 state not initialized"))
    }

    #[inline]
    pub(super) fn active_capture_k(&self) -> usize {
        let max_k = self
            .dflash2
            .as_ref()
            .map_or(0, SharedDFlash2Engine::max_steps);
        if max_k == 0 {
            0
        } else {
            self.capture_spec_k.clamp(1, max_k)
        }
    }

    #[inline]
    fn verify_step_ptrs(
        df: &SharedDFlash2Engine,
        d_bt: DevicePtr,
        has_rope_delta: bool,
    ) -> StepPtrs {
        StepPtrs {
            token_ids: df.ver_slot_ptr(0),
            positions: if has_rope_delta {
                df.ver_slot_ptr(12)
            } else {
                df.ver_slot_ptr(1)
            },
            slot_mapping: df.ver_slot_ptr(2),
            block_table: d_bt,
            seq_lens: df.ver_slot_ptr(3),
            query_start_loc: df.ver_slot_ptr(6),
        }
    }

    pub(super) fn dflash2_prefill_sync(
        &self,
        sess: &Session,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(ref df) = self.dflash2 else {
            return Ok(());
        };
        df.prefill_sync(
            sess,
            input.num_tokens,
            DevicePtr::from_buf(&self.step_io.d_positions),
            DevicePtr::from_buf(&self.step_io.d_slot_mapping),
            &self.scratch.d_workspace,
            stream,
        )
    }

    pub(super) fn prepare_draft_capture(
        &mut self,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let k = self.active_capture_k();
        let df = self
            .dflash2
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("MuseGlimmer DFlash-2 state not initialized"))?;
        df.prepare_draft_capture_with_k(
            bucket_size,
            k,
            &self.step_io.d_block_table,
            &mut self.step_io.h_pad_block_table,
            stream,
        )
    }

    pub(super) fn forward_draft_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let k = self.active_capture_k();
        let df = self.df_ref()?;
        df.forward_draft(
            sess,
            comm,
            self.shared.embed_tokens,
            &self.lm_head,
            &self.step_io.d_block_table,
            &self.scratch.d_workspace,
            bucket_size,
            k,
            self.shared.graph_max_kv_len,
            self.step_io.max_blocks_per_seq_cap as i32,
            stream,
        )
    }

    pub(super) fn prepare_verify_capture(
        &mut self,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let k = self.active_capture_k();
        let df = self
            .dflash2
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("MuseGlimmer DFlash-2 state not initialized"))?;
        df.prepare_verify_capture_with_k(bucket_size, k, &self.step_io.d_block_table, stream)
    }

    pub(super) fn forward_verify_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.lm_head.is_sharded() {
            let _ = self.lm_head.ensure_p2p_ll_ready(comm, false)?;
        }
        let k = self.active_capture_k();
        let k1 = k + 1;
        let verify_tokens = (bucket_size * k1) as i32;
        let df = self.df_ref()?;
        df.scatter_draft_tokens_to_verify(bucket_size, k, stream)?;
        let ptrs =
            Self::verify_step_ptrs(df, DevicePtr::from_buf(&self.step_io.d_block_table), false);
        let _ = forward_backbone(
            sess,
            comm,
            &self.shared,
            &self.scratch,
            Some(&df.shared),
            Some(&df.d_aux_taps),
            bucket_size as i32,
            verify_tokens,
            k1 as i32,
            self.shared.graph_max_kv_len,
            self.step_io.max_blocks_per_seq_cap as i32,
            &ptrs,
            None,
            stream,
        )?;
        if self.lm_head.can_capture_argmax(comm) {
            self.run_verify_greedy_argmax(
                sess,
                comm,
                verify_tokens,
                DeviceMutPtr::from_buf(&df.d_verify_out_ids),
                stream,
            )?;
        }
        Ok(())
    }

    pub(super) fn prepare_sync_capture(
        &mut self,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let k = self.active_capture_k();
        let df = self
            .dflash2
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("MuseGlimmer DFlash-2 state not initialized"))?;
        df.prepare_sync_capture_with_k(bucket_size, k, &self.step_io.d_block_table, stream)
    }

    pub(super) fn forward_sync_prepared(
        &mut self,
        sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let k = self.active_capture_k();
        let df = self.df_ref()?;
        df.populate_context_kv(
            sess,
            (bucket_size * (k + 1)) as i32,
            df.ver_slot_ptr(1),
            df.ver_slot_ptr(2),
            &self.scratch.d_workspace,
            stream,
        )
    }

    pub(super) fn execute_dflash2_round(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        round: &MtpRoundInput,
        bucket_size: Option<usize>,
        stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        let max_k = self.df_ref()?.max_steps();
        let lm_sharded = self.lm_head.is_sharded();
        let rank = self.shared.rank;
        let layout = {
            let df = self
                .dflash2
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("MuseGlimmer DFlash-2 state not initialized"))?;
            df.draft_and_prepare_verify_zero_bubble(
                sess,
                comm,
                graph_cache,
                self.shared.embed_tokens,
                &self.lm_head,
                None,
                round,
                bucket_size,
                &self.step_io.d_block_table,
                &self.scratch.d_workspace,
                true,
                stream,
            )?
        };
        self.has_rope_pos_delta = layout.has_rope_delta;

        let verify_lm_in_graph = layout.use_graph && self.lm_head.can_capture_argmax(comm);
        if layout.use_graph {
            let vk = spec_graph_key(MTP_VERIFY_GRAPH_BASE, layout.eff_b, layout.active_k, max_k);
            graph_cache.launch(vk, stream)?;
        } else {
            let df = self.df_ref()?;
            let ptrs = Self::verify_step_ptrs(
                df,
                DevicePtr::from_buf(&self.step_io.d_block_table),
                layout.has_rope_delta,
            );
            let _ = forward_backbone(
                sess,
                comm,
                &self.shared,
                &self.scratch,
                Some(&df.shared),
                Some(&df.d_aux_taps),
                layout.eff_b as i32,
                (layout.eff_b * layout.k1) as i32,
                layout.k1 as i32,
                round.max_kv_len,
                layout.dst_stride as i32,
                &ptrs,
                None,
                stream,
            )?;
        }

        let n_verify = (layout.actual_b * layout.k1) as i32;
        if round.materialize_logits {
            self.project_exact_logits(
                sess,
                DevicePtr::from_buf(&self.scratch.d_hidden),
                n_verify,
                false,
                stream,
            )?;
            let df = self
                .dflash2
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("MuseGlimmer DFlash-2 state not initialized"))?;
            df.spec_timer.mark_after_verify(stream)?;
            df.finish_pending_draft_d2h(sess)?;
            return Ok((
                df.collect_draft_tokens(layout.actual_b, layout.active_k),
                Vec::new(),
            ));
        }

        if !verify_lm_in_graph {
            let out_ptr = DeviceMutPtr::from_buf(&self.df_ref()?.d_verify_out_ids);
            self.run_verify_greedy_argmax(sess, comm, n_verify, out_ptr, stream)?;
        }

        let sync_on_host = rank == 0 || comm.is_none() || !lm_sharded;
        let copy_stream = sess.copy_stream();
        let ver_count = layout.actual_b * layout.k1;
        let sync_key = spec_graph_key(MTP_SYNC_GRAPH_BASE, layout.eff_b, layout.active_k, max_k);
        let df = self
            .dflash2
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("MuseGlimmer DFlash-2 state not initialized"))?;
        if sync_on_host {
            df.spec_timer.mark_after_verify(stream)?;
            df.ver_meta_h2d_done_ev.record(stream)?;
        }
        if layout.use_graph && graph_cache.has(sync_key) {
            graph_cache.launch(sync_key, stream)?;
        } else {
            let pos_ptr = if layout.has_rope_delta {
                df.ver_slot_ptr(12)
            } else {
                df.ver_slot_ptr(1)
            };
            df.populate_context_kv(
                sess,
                (layout.eff_b * layout.k1) as i32,
                pos_ptr,
                df.ver_slot_ptr(2),
                &self.scratch.d_workspace,
                stream,
            )?;
        }
        df.sync_launched_in_round = true;
        df.prev_round_synced_async = true;
        if sync_on_host {
            ops_mem::stream_wait_event(copy_stream, &df.ver_meta_h2d_done_ev)?;
            if rank == 0 || lm_sharded {
                df.d_verify_out_ids
                    .copy_to_host_slice(&mut df.h_verify_ids[..ver_count], copy_stream)?;
            }
            df.verify_ids_done.record(copy_stream)?;
            df.verify_ids_done.sync()?;
            df.draft_d2h_pending = false;
            let drafts = df.collect_draft_tokens(layout.actual_b, layout.active_k);
            let verify = if rank == 0 || lm_sharded {
                df.h_verify_ids[..ver_count].to_vec()
            } else {
                vec![0i32; ver_count]
            };
            Ok((drafts, verify))
        } else {
            Ok((Vec::new(), Vec::new()))
        }
    }

    pub(super) fn execute_dflash2_sync(
        &mut self,
        sess: &Session,
        graph_cache: &GraphCache,
        sync: &MtpSyncInput,
        stream: OnecatStream,
    ) -> Result<()> {
        let has_rope_delta = self.has_rope_pos_delta;
        let df = self
            .dflash2
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("MuseGlimmer DFlash-2 state not initialized"))?;
        df.sync_post_verify(
            sess,
            graph_cache,
            None,
            sync,
            has_rope_delta,
            &self.scratch.d_workspace,
            stream,
        )
    }

    /// Runs strictly-monotonic greedy target verify LM head + masked argmax (skips `tanh` softcap).
    pub(super) fn run_verify_greedy_argmax(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        num_rows: i32,
        out_ids: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.lm_head.qpn4_draft().is_some() || self.lm_head.qpn8_target().is_some() {
            return self.lm_head.run_qpn8_certify_argmax(
                sess,
                comm,
                DevicePtr::from_buf(&self.scratch.d_hidden),
                num_rows,
                out_ids,
                true,
                DeviceMutPtr::from_buf(&self.scratch.d_workspace),
                self.scratch.d_workspace.len(),
                stream,
            );
        }
        self.lm_head.project_and_local_argmax(
            sess,
            DevicePtr::from_buf(&self.scratch.d_hidden),
            num_rows,
            DeviceMutPtr::from_buf(&self.scratch.d_workspace),
            self.scratch.d_workspace.len(),
            8,
            0,
            stream,
        )?;
        self.lm_head
            .finish_greedy_argmax(comm, num_rows, out_ids, true, true, false, stream)
    }
}
