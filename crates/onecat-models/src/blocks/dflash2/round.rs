// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Shared DFlash2 round orchestration, Dynamic-K verify prep, and post-verify sync (safe Rust).

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::spec as ops_spec;
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, GraphCache, OnecatStream, Session};

use crate::blocks::{HybridGdnPool, UnifiedLmHead};
use crate::{
    MTP_DRAFT_GRAPH_BASE, MTP_SYNC_GRAPH_BASE, MTP_VERIFY_GRAPH_BASE, MtpRoundInput, MtpSyncInput,
    spec_graph_key,
};

use super::{DFlash2RoundLayout, SharedDFlash2Engine};

impl SharedDFlash2Engine {
    /// Resolves round dimensions (supporting both Track A Fixed-K and Track B Adaptive Dynamic-K),
    /// populates the 5-slot draft metadata slab, performs per-row active-prefix `block_table` diff
    /// upload, and returns the resolved `DFlash2RoundLayout`.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_draft_round(
        &mut self,
        sess: &Session,
        graph_cache: &GraphCache,
        round: &MtpRoundInput,
        bucket_size: Option<usize>,
        d_block_table: &DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<DFlash2RoundLayout> {
        let actual_b = round.num_seqs as usize;
        self.finish_pending_draft_d2h(sess)?;
        if actual_b == 0 || actual_b > self.shared.max_batch {
            bail!(
                "DFlash2 prepare_draft_round: num_seqs {actual_b} out of 1..={}",
                self.shared.max_batch
            );
        }
        let active_k = (round.mtp_steps as usize).clamp(1, self.shared.steps);
        let k1 = active_k + 1;
        let has_rope_delta = round.rope_pos_deltas.iter().any(|&d| d != 0);
        let use_graph = !has_rope_delta
            && bucket_size.is_some_and(|b| {
                let draft_key =
                    spec_graph_key(MTP_DRAFT_GRAPH_BASE, b, active_k, self.shared.steps);
                let verify_key =
                    spec_graph_key(MTP_VERIFY_GRAPH_BASE, b, active_k, self.shared.steps);
                b <= self.shared.max_batch
                    && graph_cache.has(draft_key)
                    && graph_cache.has(verify_key)
            });
        let eff_b = if use_graph {
            bucket_size.unwrap_or(actual_b)
        } else {
            actual_b
        };
        let dst_stride = if use_graph {
            self.shared.host.max_blocks_per_seq_cap
        } else {
            (round.max_blocks_per_seq as usize).max(1)
        };
        let src_stride = round.max_blocks_per_seq as usize;
        let dummy_kv = self.shared.host.dummy_kv_block;
        let block_size_i32 = self.shared.host.block_size;
        let block_size = block_size_i32 as usize;
        let dummy_slot = dummy_kv * block_size_i32;

        self.last_verify_eff_b = eff_b;
        self.last_verify_k = active_k;
        self.sync_launched_in_round = false;

        let s = self.meta_slot_elems;
        let mask_id = self.shared.mask_token_id;
        if self.scratch_row_active_lens.len() < eff_b {
            self.scratch_row_active_lens.resize(eff_b, 1);
        }

        for i in 0..actual_b {
            let base_len = round.base_kv_lens[i];
            let seq_kv_len = base_len + k1 as i32;
            self.h_df_meta_slab[3 * s + i] = seq_kv_len;
            self.h_df_meta_slab[4 * s + i] = (i * k1) as i32;
            let active_blocks = (seq_kv_len.max(1) as usize).div_ceil(block_size);
            let copy_len = active_blocks.min(src_stride).min(dst_stride);
            if copy_len > 0 {
                self.h_ver_block_table[i * dst_stride..i * dst_stride + copy_len]
                    .copy_from_slice(&round.block_table[i * src_stride..i * src_stride + copy_len]);
                self.scratch_row_active_lens[i] = copy_len;
            } else {
                self.h_ver_block_table[i * dst_stride] = dummy_kv;
                self.scratch_row_active_lens[i] = 1;
            }
            let delta = round.rope_pos_deltas.get(i).copied().unwrap_or(0);
            for j in 0..k1 {
                self.h_df_meta_slab[i * k1 + j] = if j == 0 {
                    round.last_accepted_tokens[i]
                } else {
                    mask_id
                };
                self.h_df_meta_slab[s + i * k1 + j] = (base_len + delta + j as i32).max(0);
                self.h_df_meta_slab[2 * s + i * k1 + j] = round.verify_slot_mapping[i * k1 + j];
            }
        }
        for i in actual_b..eff_b {
            self.h_df_meta_slab[3 * s + i] = k1 as i32;
            self.h_df_meta_slab[4 * s + i] = (i * k1) as i32;
            self.h_ver_block_table[i * dst_stride] = dummy_kv;
            self.scratch_row_active_lens[i] = 1;
            for j in 0..k1 {
                self.h_df_meta_slab[i * k1 + j] = if j == 0 { 0 } else { mask_id };
                self.h_df_meta_slab[s + i * k1 + j] = j as i32;
                self.h_df_meta_slab[2 * s + i * k1 + j] =
                    dummy_slot + (j as i32).min(block_size_i32 - 1);
            }
        }
        self.h_df_meta_slab[4 * s + eff_b] = (eff_b * k1) as i32;

        let overlapped_df_h2d = self.prev_round_synced_async;
        self.prev_round_synced_async = false;
        let upload_stream = if overlapped_df_h2d {
            sess.copy_stream()
        } else {
            stream
        };

        self.d_df_meta_slab
            .copy_from_host_slice(&self.h_df_meta_slab[..5 * s], upload_stream)?;

        self.upload_block_table_diff(d_block_table, eff_b, dst_stride, upload_stream)?;

        if overlapped_df_h2d {
            self.df_meta_h2d_done_ev.record(upload_stream)?;
            ops_mem::stream_wait_event(stream, &self.df_meta_h2d_done_ev)?;
        }

        Ok(DFlash2RoundLayout {
            actual_b,
            eff_b,
            active_k,
            k1,
            dst_stride,
            use_graph,
            has_rope_delta,
        })
    }

    /// Standard single-call host hook: prepares draft metadata, runs DFlash2 parallel draft
    /// (CUDA Graph when Fixed-K + bucketed, eager otherwise — including Dynamic-K), reads drafted
    /// tokens to host, fills the 13-slot Target Verify slab (with optional `HybridGdnPool` 3-in-1
    /// deferred replay setup), and uploads the verify metadata slab to GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_and_prepare_verify(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        embed_tokens: DevicePtr,
        lm_head: &UnifiedLmHead,
        gdn_pool: Option<&HybridGdnPool>,
        round: &MtpRoundInput,
        bucket_size: Option<usize>,
        d_block_table: &DeviceBuffer,
        d_workspace: &DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<DFlash2RoundLayout> {
        let layout =
            self.prepare_draft_round(sess, graph_cache, round, bucket_size, d_block_table, stream)?;

        self.spec_timer.mark_start(sess, stream)?;
        if layout.use_graph {
            let draft_key = spec_graph_key(
                MTP_DRAFT_GRAPH_BASE,
                layout.eff_b,
                layout.active_k,
                self.shared.steps,
            );
            graph_cache.launch(draft_key, stream)?;
        } else {
            self.forward_draft(
                sess,
                comm,
                embed_tokens,
                lm_head,
                d_block_table,
                d_workspace,
                layout.eff_b,
                layout.active_k,
                round.max_kv_len,
                layout.dst_stride as i32,
                stream,
            )?;
        }
        self.spec_timer.mark_after_draft(stream)?;

        self.read_draft_ids_to_host(layout.eff_b, layout.active_k, stream)?;
        self.fill_verify_meta_slab(gdn_pool, round, layout, true);
        self.upload_verify_meta_slab(layout.has_rope_delta, stream)?;
        Ok(layout)
    }

    /// Scatters `d_draft_out_ids` (`[eff_b, active_k]`) directly into verify token slab slot 0
    /// (`ver_tokens[seq * (active_k + 1) + 1 + j]`) on GPU with zero CPU round-trip.
    #[inline]
    pub fn scatter_draft_tokens_to_verify(
        &self,
        eff_b: usize,
        active_k: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        ops_spec::spec_scatter_draft_tokens(
            DevicePtr::from_buf(&self.d_draft_out_ids),
            self.ver_slot_ptr_mut(0),
            eff_b as i32,
            active_k as i32,
            stream,
        )
    }

    /// Zero-Bubble Overlapped Draft -> Verify pipeline for runners without host-side PLE lookup
    /// (such as `Qwen35DenseRank` `Qwen3.8-27B` DFlash2-7):
    ///   1. `stream`: `ver_meta_safe_ev` -> Draft (`MTP_DRAFT_GRAPH` or eager) -> `draft_ids_ready_ev`
    ///   2. CPU + `copy_stream` (hidden inside GPU Draft): build & H2D `d_ver_meta_slab`
    ///   3. `stream` (ZERO host sync!): wait `ver_meta_h2d_done_ev` -> GPU scatter -> Target Verify
    ///   4. `copy_stream` (hidden inside Target Verify): wait `draft_ids_ready_ev` -> D2H draft IDs
    ///
    /// Set `scatter_in_verify_graph = true` when the caller captures `scatter_draft_tokens_to_verify`
    /// as the first node of `MTP_VERIFY_GRAPH`.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_and_prepare_verify_zero_bubble(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        embed_tokens: DevicePtr,
        lm_head: &UnifiedLmHead,
        gdn_pool: Option<&HybridGdnPool>,
        round: &MtpRoundInput,
        bucket_size: Option<usize>,
        d_block_table: &DeviceBuffer,
        d_workspace: &DeviceBuffer,
        scatter_in_verify_graph: bool,
        stream: OnecatStream,
    ) -> Result<DFlash2RoundLayout> {
        let layout =
            self.prepare_draft_round(sess, graph_cache, round, bucket_size, d_block_table, stream)?;
        let copy_stream = sess.copy_stream();

        self.ver_meta_safe_ev.record(stream)?;
        self.spec_timer.mark_start(sess, stream)?;
        if layout.use_graph {
            let draft_key = spec_graph_key(
                MTP_DRAFT_GRAPH_BASE,
                layout.eff_b,
                layout.active_k,
                self.shared.steps,
            );
            graph_cache.launch(draft_key, stream)?;
        } else {
            self.forward_draft(
                sess,
                comm,
                embed_tokens,
                lm_head,
                d_block_table,
                d_workspace,
                layout.eff_b,
                layout.active_k,
                round.max_kv_len,
                layout.dst_stride as i32,
                stream,
            )?;
        }
        self.spec_timer.mark_after_draft(stream)?;
        self.draft_ids_ready_ev.record(stream)?;

        // Build verify metadata on CPU while GPU executes Draft (j = 1..k1 tokens scattered on GPU).
        self.fill_verify_meta_slab(gdn_pool, round, layout, false);

        // Upload `d_ver_meta_slab` on `copy_stream` once prior round's MTP_SYNC finishes reading it.
        ops_mem::stream_wait_event(copy_stream, &self.ver_meta_safe_ev)?;
        self.upload_verify_meta_slab(layout.has_rope_delta, copy_stream)?;
        self.ver_meta_h2d_done_ev.record(copy_stream)?;

        // Queue GPU scatter (when not already captured in MTP_VERIFY_GRAPH) with zero host bubble.
        ops_mem::stream_wait_event(stream, &self.ver_meta_h2d_done_ev)?;
        if !(layout.use_graph && scatter_in_verify_graph) {
            self.scatter_draft_tokens_to_verify(layout.eff_b, layout.active_k, stream)?;
        }

        // Overlap D2H readback of drafted token IDs on `copy_stream` behind 64-layer Target Verify.
        ops_mem::stream_wait_event(copy_stream, &self.draft_ids_ready_ev)?;
        let draft_count = layout.actual_b * layout.active_k;
        self.d_draft_out_ids
            .copy_to_host_slice(&mut self.h_draft_ids[..draft_count], copy_stream)?;
        self.draft_d2h_pending = true;
        Ok(layout)
    }

    /// Completes any in-flight overlapped `d_draft_out_ids` D2H transfer on `copy_stream`.
    #[inline]
    pub fn finish_pending_draft_d2h(&mut self, sess: &Session) -> Result<()> {
        if self.draft_d2h_pending {
            ops_mem::stream_sync(sess.copy_stream())?;
            self.draft_d2h_pending = false;
        }
        Ok(())
    }

    /// Reads drafted token IDs (`eff_b * active_k`) into pinned `self.h_draft_ids` and syncs `stream`.
    pub fn read_draft_ids_to_host(
        &mut self,
        eff_b: usize,
        active_k: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.d_draft_out_ids
            .copy_to_host_slice(&mut self.h_draft_ids[..eff_b * active_k], stream)?;
        ops_mem::stream_sync(stream)?;
        self.draft_d2h_pending = false;
        Ok(())
    }

    /// Populates `self.h_ver_meta_slab` for Target Verify (`actual_b` live + `eff_b - actual_b`
    /// padded dummy sequences) with optional `HybridGdnPool` 3-in-1 deferred replay setup.
    pub fn fill_verify_meta_slab(
        &mut self,
        gdn_pool: Option<&HybridGdnPool>,
        round: &MtpRoundInput,
        layout: DFlash2RoundLayout,
        fill_draft_tokens_from_host: bool,
    ) {
        let DFlash2RoundLayout {
            actual_b,
            eff_b,
            active_k,
            k1,
            ..
        } = layout;
        let block_size = self.shared.host.block_size;
        let dummy_slot = self.shared.host.dummy_kv_block * block_size;
        let dummy_gdn_slot = gdn_pool.map_or(self.shared.host.dummy_gdn_slot, |g| g.dummy_slot);
        let phys_dummy_gdn_slot =
            gdn_pool.map_or(self.shared.host.phys_dummy_gdn_slot, |g| g.phys_dummy_slot);

        let use_gdn_replay = if let Some(g) = gdn_pool {
            g.begin_verify_round_shared(k1);
            g.verify_replay_enabled() && eff_b <= self.shared.max_batch && k1 <= 8
        } else {
            false
        };

        let s = self.meta_slot_elems;
        for i in 0..actual_b {
            let base_len = round.base_kv_lens[i];
            let delta = round.rope_pos_deltas.get(i).copied().unwrap_or(0);
            self.h_ver_meta_slab[3 * s + i] = base_len + k1 as i32;
            self.h_ver_meta_slab[4 * s + i] = (base_len + k1 as i32) / 4;
            self.h_ver_meta_slab[6 * s + i] = (i * k1) as i32;

            let log_s = round.state_slots.get(i).copied().unwrap_or(dummy_gdn_slot);
            self.h_ver_meta_slab[7 * s + i] = log_s;
            let (phys_s, rlen, rmap) = if let Some(g) = gdn_pool {
                let out_slice = if round.out_state_slots.len() >= (i + 1) * k1 {
                    &round.out_state_slots[i * k1..(i + 1) * k1]
                } else {
                    &[]
                };
                g.prepare_verify_seq_shared(
                    log_s,
                    round.mtp_seq_slots.get(i).copied().unwrap_or(-1),
                    out_slice,
                    use_gdn_replay && !out_slice.is_empty(),
                )
            } else {
                (phys_dummy_gdn_slot, 0, -1)
            };
            self.h_ver_meta_slab[8 * s + i] = phys_s;
            self.h_ver_meta_slab[9 * s + i] = rlen;
            self.h_ver_meta_slab[10 * s + i] = rmap;

            for j in 0..k1 {
                self.h_ver_meta_slab[i * k1 + j] = if j == 0 {
                    round.last_accepted_tokens[i]
                } else if fill_draft_tokens_from_host {
                    self.h_draft_ids[i * active_k + (j - 1)]
                } else {
                    0
                };
                self.h_ver_meta_slab[s + i * k1 + j] = base_len + j as i32;
                self.h_ver_meta_slab[2 * s + i * k1 + j] = round.verify_slot_mapping[i * k1 + j];
                self.h_ver_meta_slab[5 * s + i * k1 + j] = i as i32;
                self.h_ver_meta_slab[11 * s + i * k1 + j] = round
                    .out_state_slots
                    .get(i * k1 + j)
                    .copied()
                    .unwrap_or(dummy_gdn_slot);
                self.h_ver_meta_slab[12 * s + i * k1 + j] = (base_len + delta + j as i32).max(0);
            }
        }
        for i in actual_b..eff_b {
            self.h_ver_meta_slab[3 * s + i] = k1 as i32;
            self.h_ver_meta_slab[4 * s + i] = (k1 as i32) / 4;
            self.h_ver_meta_slab[6 * s + i] = (i * k1) as i32;
            self.h_ver_meta_slab[7 * s + i] = dummy_gdn_slot;
            self.h_ver_meta_slab[8 * s + i] = phys_dummy_gdn_slot;
            self.h_ver_meta_slab[9 * s + i] = 0;
            self.h_ver_meta_slab[10 * s + i] = -1;
            for j in 0..k1 {
                self.h_ver_meta_slab[i * k1 + j] = 0;
                self.h_ver_meta_slab[s + i * k1 + j] = j as i32;
                self.h_ver_meta_slab[2 * s + i * k1 + j] =
                    dummy_slot + (j as i32).min(block_size - 1);
                self.h_ver_meta_slab[5 * s + i * k1 + j] = i as i32;
                self.h_ver_meta_slab[11 * s + i * k1 + j] = dummy_gdn_slot;
                self.h_ver_meta_slab[12 * s + i * k1 + j] = j as i32;
            }
        }
        self.h_ver_meta_slab[6 * s + eff_b] = (eff_b * k1) as i32;
    }

    /// Uploads `self.h_ver_meta_slab` (12 slots when no RoPE delta, 13 slots with RoPE delta).
    pub fn upload_verify_meta_slab(
        &self,
        has_rope_delta: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let slab_slots = if has_rope_delta { 13 } else { 12 };
        self.d_ver_meta_slab.copy_from_host_slice(
            &self.h_ver_meta_slab[..slab_slots * self.meta_slot_elems],
            stream,
        )?;
        Ok(())
    }

    /// Copies the drafted token slice (`actual_b * active_k`) from pinned `h_draft_ids` into a `Vec<i32>`.
    #[inline]
    pub fn collect_draft_tokens(&self, actual_b: usize, active_k: usize) -> Vec<i32> {
        self.h_draft_ids[..actual_b * active_k].to_vec()
    }

    /// Copies greedy Target Verify token IDs (`actual_b * k1`) to host, overlaps DFlash2 context KV
    /// population (`MTP_SYNC_GRAPH` or eager `populate_context_kv`) while the host waits for verify
    /// IDs, and returns `(out_drafts, out_verify)`.
    #[allow(clippy::too_many_arguments)]
    pub fn finish_greedy_verify_and_overlap_sync(
        &mut self,
        sess: &Session,
        graph_cache: &GraphCache,
        layout: DFlash2RoundLayout,
        lm_sharded: bool,
        d_workspace: &DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        let ver_count = layout.actual_b * layout.k1;
        let mut out_verify = vec![0i32; ver_count];

        if self.shared.host.rank == 0 || lm_sharded {
            self.d_verify_out_ids
                .copy_to_host_slice(&mut self.h_verify_ids[..ver_count], stream)?;
        }
        self.verify_ids_done.record(stream)?;

        // Overlap DFlash2 context KV population (depends only on tapped target hiddens + verify
        // positions/slots, independent of acceptance!) behind the verify D2H copy.
        let sync_key = spec_graph_key(
            MTP_SYNC_GRAPH_BASE,
            layout.eff_b,
            layout.active_k,
            self.shared.steps,
        );
        if layout.use_graph && graph_cache.has(sync_key) {
            graph_cache.launch(sync_key, stream)?;
        } else {
            let pos_ptr = if layout.has_rope_delta {
                self.ver_slot_ptr(12)
            } else {
                self.ver_slot_ptr(1)
            };
            let slot_ptr = self.ver_slot_ptr(2);
            self.populate_context_kv(
                sess,
                (layout.eff_b * layout.k1) as i32,
                pos_ptr,
                slot_ptr,
                d_workspace,
                stream,
            )?;
        }

        self.sync_launched_in_round = true;
        self.verify_ids_done.sync()?;
        self.finish_pending_draft_d2h(sess)?;
        self.prev_round_synced_async = true;
        let out_drafts = self.collect_draft_tokens(layout.actual_b, layout.active_k);
        if self.shared.host.rank == 0 || lm_sharded {
            out_verify.copy_from_slice(&self.h_verify_ids[..ver_count]);
        }
        Ok((out_drafts, out_verify))
    }

    /// Populates DFlash2 context KV cache after a target prefill chunk.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_sync(
        &self,
        sess: &Session,
        num_tokens: i32,
        positions_ptr: DevicePtr,
        slot_mapping_ptr: DevicePtr,
        d_workspace: &DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<()> {
        self.populate_context_kv(
            sess,
            num_tokens,
            positions_ptr,
            slot_mapping_ptr,
            d_workspace,
            stream,
        )
    }

    /// Commits optional `HybridGdnPool` verify acceptance and populates DFlash2 context KV when it
    /// was not already overlapped during greedy Target Verify (e.g. non-greedy `materialize_logits`).
    #[allow(clippy::too_many_arguments)]
    pub fn sync_post_verify(
        &mut self,
        sess: &Session,
        graph_cache: &GraphCache,
        gdn_pool: Option<&HybridGdnPool>,
        sync: &MtpSyncInput,
        has_rope_pos_delta: bool,
        d_workspace: &DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<()> {
        let actual_b = sync.num_seqs as usize;
        if let Some(g) = gdn_pool {
            g.commit_verify_accept_shared(
                &sync.accept_indices,
                &sync.mtp_seq_slots,
                actual_b,
                true,
            );
        }
        if self.sync_launched_in_round {
            self.sync_launched_in_round = false;
            return Ok(());
        }
        let sync_k = (sync.mtp_steps as usize).clamp(1, self.shared.steps);
        let verified_k = self.last_verify_k.clamp(1, self.shared.steps);
        let k1 = verified_k + 1;
        let eff_b = self.last_verify_eff_b;
        if eff_b == 0 {
            return Ok(());
        }
        let sync_key = spec_graph_key(MTP_SYNC_GRAPH_BASE, eff_b, verified_k, self.shared.steps);
        if !has_rope_pos_delta
            && sync_k == verified_k
            && let Some(b) = sync.bucket_size
            && b == eff_b
            && graph_cache.has(sync_key)
        {
            graph_cache.launch(sync_key, stream)?;
            return Ok(());
        }
        let pos_ptr = if has_rope_pos_delta {
            self.ver_slot_ptr(12)
        } else {
            self.ver_slot_ptr(1)
        };
        let slot_ptr = self.ver_slot_ptr(2);
        self.populate_context_kv(
            sess,
            (eff_b * k1) as i32,
            pos_ptr,
            slot_ptr,
            d_workspace,
            stream,
        )
    }

    fn upload_block_table_diff(
        &mut self,
        d_block_table: &DeviceBuffer,
        eff_b: usize,
        dst_stride: usize,
        upload_stream: OnecatStream,
    ) -> Result<()> {
        if self.last_uploaded_bt_stride != dst_stride {
            self.last_uploaded_bt_row_lens.fill(0);
            self.last_uploaded_bt_stride = dst_stride;
        }
        let needed_bt = eff_b * dst_stride;
        if self.last_uploaded_bt.len() < needed_bt {
            self.last_uploaded_bt.resize(needed_bt, 0);
        }
        if self.last_uploaded_bt_row_lens.len() < eff_b {
            self.last_uploaded_bt_row_lens.resize(eff_b, 0);
        }
        for i in 0..eff_b {
            let row_len = self.scratch_row_active_lens[i];
            let row_off = i * dst_stride;
            let prev_len = self.last_uploaded_bt_row_lens[i];
            let bt_row = &self.h_ver_block_table[row_off..row_off + row_len];
            let cached_row = &self.last_uploaded_bt[row_off..row_off + prev_len.min(row_len)];
            let (diff_lo, diff_hi) = if prev_len == 0 || prev_len > row_len {
                (0usize, row_len)
            } else if cached_row == &bt_row[..prev_len] {
                (prev_len, row_len)
            } else {
                let mut lo = 0usize;
                while lo < prev_len && cached_row[lo] == bt_row[lo] {
                    lo += 1;
                }
                let mut hi = row_len.max(prev_len);
                if row_len == prev_len {
                    while hi > lo && cached_row[hi - 1] == bt_row[hi - 1] {
                        hi -= 1;
                    }
                }
                (lo, hi)
            };
            if diff_lo < diff_hi {
                ops_mem::memcpy_h2d_slice_async(
                    DeviceMutPtr::from_buf_offset(d_block_table, (row_off + diff_lo) * 4),
                    &bt_row[diff_lo..diff_hi],
                    upload_stream,
                )?;
                self.last_uploaded_bt[row_off + diff_lo..row_off + diff_hi]
                    .copy_from_slice(&bt_row[diff_lo..diff_hi]);
                self.last_uploaded_bt_row_lens[i] = row_len;
            }
        }
        Ok(())
    }
}
