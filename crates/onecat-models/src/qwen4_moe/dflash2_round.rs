// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DFlash2 speculative round execution with per-row active-prefix block_table diff (safe Rust).

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, GraphCache, OnecatStream, Session};

use crate::blocks::HybridGdnPool;
use crate::{
    MTP_DRAFT_GRAPH_BASE, MTP_SYNC_GRAPH_BASE, MTP_VERIFY_GRAPH_BASE, MtpRoundInput, spec_graph_key,
};

use super::Qwen4MoeRank;

impl Qwen4MoeRank {
    pub(super) fn execute_mtp_round_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        round: &MtpRoundInput,
        bucket_size: Option<usize>,
        stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        if self.dflash2.is_none() && self.mtp.is_some() {
            return self.execute_mtp_round_dmtp(
                sess,
                comm,
                graph_cache,
                round,
                bucket_size,
                stream,
            );
        }
        self.step_io.has_active_mrope = false;
        let has_rope_delta = round.rope_pos_deltas.iter().any(|&d| d != 0);
        self.has_rope_pos_delta = has_rope_delta;
        let actual_b = round.num_seqs as usize;
        // Stage 2 (wide verification): host-proposed (suffix) drafts may verify up to the fused
        // GDN ceiling even when the model drafter is shallower; model-drafted rounds stay at
        // the drafter's own step count.
        let ext_candidate = !round.external_drafts.is_empty();
        let (k, k1, eff_b, use_graph, draft_key, verify_key, sync_key, sub_key) = {
            let df = self.dflash2_ref()?;
            let max_k = if ext_candidate {
                df.shared.steps.max(crate::blocks::GDN_VERIFY_TMAX - 1)
            } else {
                df.shared.steps
            };
            let k = (round.mtp_steps as usize).clamp(1, max_k);
            let k1 = k + 1;
            let use_graph = !has_rope_delta
                && bucket_size.is_some_and(|b| {
                    b <= df.shared.max_batch
                        && (ext_candidate
                            || graph_cache.has(spec_graph_key(
                                MTP_DRAFT_GRAPH_BASE,
                                b,
                                k,
                                df.shared.steps,
                            )))
                        && graph_cache.has(spec_graph_key(
                            MTP_VERIFY_GRAPH_BASE,
                            b,
                            k,
                            df.shared.steps,
                        ))
                });
            let eff_b = if use_graph {
                bucket_size.unwrap_or(actual_b)
            } else {
                actual_b
            };
            // Graph keys keep `df.shared.steps` as their fourth component on both the capture
            // and the execute side (the engine captures with `runner.mtp_steps()`), so wide
            // suffix rounds find their graphs regardless of the clamped width above.
            let draft_key = spec_graph_key(MTP_DRAFT_GRAPH_BASE, eff_b, k, df.shared.steps);
            let verify_key = spec_graph_key(MTP_VERIFY_GRAPH_BASE, eff_b, k, df.shared.steps);
            let sync_key = spec_graph_key(MTP_SYNC_GRAPH_BASE, eff_b, k, df.shared.steps);
            let sub_key = spec_graph_key(0, eff_b, k, df.shared.steps) as usize;
            (
                k, k1, eff_b, use_graph, draft_key, verify_key, sync_key, sub_key,
            )
        };
        // Host-proposed drafts replace MTP_DRAFT. DFlash2 context KV is still refreshed by
        // MTP_SYNC from this round's verify taps, so skipping the draft is lossless.
        // A malformed batch falls back to DFlash2's own drafts; the returned drafts say which ran.
        let use_ext = ext_candidate && round.external_drafts.len() == actual_b * k;

        let dummy_kv = self.shared.kv_arena.dummy_block;
        let block_size_i32 = self.shared.kv_arena.block_size;
        let dummy_slot = dummy_kv * block_size_i32;
        let dst_stride = if use_graph {
            self.step_io.max_blocks_per_seq_cap
        } else {
            (round.max_blocks_per_seq as usize).max(1)
        };
        let src_stride = round.max_blocks_per_seq as usize;

        // 1. Prepare DFlash2 parallel block draft inputs [anchor, mask_1..mask_K]
        // Single coalesced H2D DMA for all 5 draft metadata arrays (`5 * meta_slot_elems * 4` bytes)
        // plus per-row active-prefix block_table diff (P0-5: never scans/copies 4097 unused zeros!).
        {
            let df = self
                .dflash2
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("Qwen4 DFlash2 state not initialized"))?;
            df.last_verify_eff_b = eff_b;
            df.last_verify_k = k;
            df.sync_launched_in_round = false;
            let s = df.meta_slot_elems;
            let mask_id = df.shared.mask_token_id;
            let block_size = block_size_i32 as usize;
            let mut row_copy_lens = [0usize; 64];
            anyhow::ensure!(
                actual_b <= eff_b && eff_b <= row_copy_lens.len(),
                "invalid DFlash2 batch size"
            );

            for (i, copy_len_slot) in row_copy_lens[..actual_b].iter_mut().enumerate() {
                let base_len = round.base_kv_lens[i];
                let seq_kv_len = base_len + k1 as i32;
                df.h_df_meta_slab[3 * s + i] = seq_kv_len;
                df.h_df_meta_slab[4 * s + i] = (i * k1) as i32;
                let active_blocks = (seq_kv_len.max(1) as usize).div_ceil(block_size);
                *copy_len_slot = active_blocks.min(src_stride).min(dst_stride);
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

            let overlapped_df_h2d = df.prev_round_synced_async;
            df.prev_round_synced_async = false;
            let upload_stream = if overlapped_df_h2d {
                sess.copy_stream()
            } else {
                stream
            };

            if let Some(r) = &mut df.ring {
                r.draft(
                    Some(round),
                    dst_stride,
                    k1,
                    &mut df.h_df_meta_slab[2 * s..2 * s + eff_b * k1],
                    upload_stream,
                )?;
            }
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
                let row_len = src_row.len();
                let cached_row = &df.last_uploaded_bt[row_off..row_off + prev_len.min(row_len)];
                let (diff_lo, diff_hi) = if prev_len == 0 || prev_len > row_len {
                    (0usize, row_len)
                } else if cached_row == &src_row[..prev_len] {
                    (prev_len, row_len)
                } else {
                    let mut lo = 0usize;
                    while lo < prev_len && cached_row[lo] == src_row[lo] {
                        lo += 1;
                    }
                    let mut hi = if row_len > prev_len {
                        row_len
                    } else {
                        prev_len
                    };
                    if row_len == prev_len {
                        while hi > lo && cached_row[hi - 1] == src_row[hi - 1] {
                            hi -= 1;
                        }
                    }
                    (lo, hi)
                };
                if diff_lo < diff_hi {
                    let pinned_diff =
                        &mut df.h_ver_block_table[row_off + diff_lo..row_off + diff_hi];
                    pinned_diff.copy_from_slice(&src_row[diff_lo..diff_hi]);
                    ops_mem::memcpy_h2d_slice_async(
                        DeviceMutPtr::from_buf_offset(
                            &self.step_io.d_block_table,
                            (row_off + diff_lo) * 4,
                        ),
                        pinned_diff,
                        upload_stream,
                    )?;
                    df.last_uploaded_bt[row_off + diff_lo..row_off + diff_hi]
                        .copy_from_slice(&src_row[diff_lo..diff_hi]);
                    df.last_uploaded_bt_row_lens[i] = row_len;
                }
            }
            if overlapped_df_h2d {
                df.df_meta_h2d_done_ev.record(upload_stream)?;
                ops_mem::stream_wait_event(stream, &df.df_meta_h2d_done_ev)?;
            }
        }

        let use_split_verify = use_graph
            && self.shared.use_hc
            && self.shared.ple.as_ref().is_some_and(|p| p.layer_idx == 1)
            && self.shared.layers.len() > 1
            && {
                let df = self.dflash2_ref()?;
                df.verify_l0_graphs.has_bucket(sub_key)
                    && df.long_verify_l1_39_graphs.has_bucket(sub_key)
            };

        // 2. Run DFlash2 draft forward + greedy argmax (both captured inside MTP_DRAFT_GRAPH!)
        let use_short_graph = use_graph
            && self.shared.qsa_indexer_budget > 0
            && self.shared.graph_max_kv_len > self.shared.qsa_indexer_budget
            && round.max_kv_len <= self.shared.qsa_indexer_budget;

        let can_capture_greedy_lm = self.lm_head.can_capture_argmax(comm);
        let mut verify_lm_head_done = false;
        if use_split_verify {
            // Zero-Bubble Overlapped Draft -> Verify Layer-0 pipeline:
            //   1. `stream`: ver_meta_safe_ev -> MTP_DRAFT_GRAPH -> draft_ids_ready_ev
            //   2. CPU + `copy_stream` (hidden inside ~650 us Draft): build & H2D `d_ver_meta_slab`
            //   3. `stream` (ZERO CPU sync!): wait ver_meta_h2d -> scatter draft_ids -> verify_l0_graph
            //   4. `copy_stream` + CPU (hidden inside ~160 us Layer-0!): D2H draft_ids -> PLE ngram + H2D
            //   5. `stream`: wait ple.h2d_done (already ready!) -> verify_l1_39_graph
            let copy_stream = sess.copy_stream();
            self.dflash2_ref()?.ver_meta_safe_ev.record(stream)?;
            self.spec_timer.mark_start(sess, stream)?;
            if use_ext {
                self.upload_external_drafts(round, actual_b, eff_b, k, stream)?;
            } else {
                graph_cache.launch(draft_key, stream)?;
            }
            self.spec_timer.mark_after_draft(stream)?;
            self.dflash2_ref()?.draft_ids_ready_ev.record(stream)?;

            // Build `h_ver_meta_slab` on CPU while `MTP_DRAFT_GRAPH` runs on GPU.
            // Draft token slots (`j = 1..k1`) are filled directly on GPU by
            // `spec_scatter_draft_tokens` before Layer-0 embedding lookup.
            let total = eff_b * k1;
            let s = {
                let df = self
                    .dflash2
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("Qwen4 DFlash2 state not initialized"))?;
                fill_verify_meta_slab(
                    df,
                    &self.shared.gdn_pool,
                    round,
                    actual_b,
                    eff_b,
                    k,
                    k1,
                    block_size_i32,
                    dummy_slot,
                    false,
                );
                let s = df.meta_slot_elems;

                // Upload `d_ver_meta_slab` on `copy_stream` once prior round's MTP_SYNC finishes.
                ops_mem::stream_wait_event(copy_stream, &df.ver_meta_safe_ev)?;
                df.d_ver_meta_slab.copy_from_host_slice(
                    &df.h_ver_meta_slab[..df.verify_slots(false) * s],
                    copy_stream,
                )?;
                df.ver_meta_h2d_done_ev.record(copy_stream)?;

                // Queue Layer-0 Verify (includes captured scatter) directly behind Draft on `stream` (ZERO host bubble!).
                ops_mem::stream_wait_event(stream, &df.ver_meta_h2d_done_ev)?;
                df.verify_l0_graphs.launch_bucket(sub_key, stream)?;

                // Queue D2H of `actual_b * k` drafted IDs on `copy_stream` (waits for `draft_ids_ready_ev`).
                ops_mem::stream_wait_event(copy_stream, &df.draft_ids_ready_ev)?;
                df.d_draft_out_ids
                    .copy_to_host_slice(&mut df.h_draft_ids[..actual_b * k], copy_stream)?;
                s
            };

            // Hide `pinned_ring.acquire`, anchor (`j == 0`), and padded PLE decode inside
            // `MTP_DRAFT_GRAPH` BEFORE `stream_sync(copy_stream)`, leaving only `actual_b * k`
            // drafted tokens on the Layer-0 overlap critical path!
            if let (Some(df), Some(ple), Some(ple_scratch)) = (
                self.dflash2.as_ref(),
                self.shared.ple.as_deref(),
                self.ple_scratch.as_mut(),
            ) {
                ple.prepare_split_verify_embeddings(
                    ple_scratch,
                    &round.last_accepted_tokens[..actual_b],
                    &df.h_ver_meta_slab[7 * s..7 * s + eff_b],
                    &df.h_ver_meta_slab[11 * s..11 * s + total],
                    actual_b,
                    eff_b,
                    k,
                    copy_stream,
                    || {
                        ops_mem::stream_sync(copy_stream)?;
                        Ok(&df.h_draft_ids[..actual_b * k])
                    },
                )?;
            } else {
                ops_mem::stream_sync(copy_stream)?;
            }
            if let (Some(df), Some(fe), Some(fe_scratch)) = (
                self.dflash2.as_ref(),
                self.shared.foreign_engram.as_deref(),
                self.foreign_engram_scratch.as_mut(),
            ) {
                fe.prepare_split_verify_rows(
                    fe_scratch,
                    &round.last_accepted_tokens[..actual_b],
                    &df.h_draft_ids[..actual_b * k],
                    &df.h_ver_meta_slab[7 * s..7 * s + eff_b],
                    &df.h_ver_meta_slab[11 * s..11 * s + total],
                    actual_b,
                    eff_b,
                    k,
                    copy_stream,
                )?;
            }

            if let Some(ref ple_scratch) = self.ple_scratch
                && ple_scratch.pending_async_wait.replace(false)
            {
                ops_mem::stream_wait_event(stream, &ple_scratch.h2d_done)?;
            }
            if let Some(ref fe_scratch) = self.foreign_engram_scratch {
                fe_scratch.wait_all_pending(stream)?;
            }
            let df = self.dflash2_ref()?;
            if round.materialize_logits {
                if use_short_graph && df.short_verify_l1_39_logit_graphs.has_bucket(sub_key) {
                    df.short_verify_l1_39_logit_graphs
                        .launch_bucket(sub_key, stream)?;
                } else if df.long_verify_l1_39_logit_graphs.has_bucket(sub_key) {
                    df.long_verify_l1_39_logit_graphs
                        .launch_bucket(sub_key, stream)?;
                } else if use_short_graph && df.short_verify_l1_39_graphs.has_bucket(sub_key) {
                    df.short_verify_l1_39_graphs
                        .launch_bucket(sub_key, stream)?;
                } else {
                    df.long_verify_l1_39_graphs.launch_bucket(sub_key, stream)?;
                }
            } else {
                if use_short_graph && df.short_verify_l1_39_graphs.has_bucket(sub_key) {
                    df.short_verify_l1_39_graphs
                        .launch_bucket(sub_key, stream)?;
                } else {
                    df.long_verify_l1_39_graphs.launch_bucket(sub_key, stream)?;
                }
                verify_lm_head_done = can_capture_greedy_lm;
            }
        } else {
            self.spec_timer.mark_start(sess, stream)?;
            if use_ext {
                // Drafts are already on the host; the device copy keeps every verify path consistent.
                self.upload_external_drafts(round, actual_b, eff_b, k, stream)?;
            } else if use_graph {
                graph_cache.launch(draft_key, stream)?;
            } else {
                self.forward_dflash2_draft_inner(
                    sess,
                    comm,
                    eff_b,
                    k,
                    round.max_kv_len,
                    dst_stride as i32,
                    stream,
                )?;
            }
            self.spec_timer.mark_after_draft(stream)?;

            // Read drafted tokens to host (needed for PLE ngram lookup + return value)
            if !use_ext {
                let df = self.dflash2_mut()?;
                df.d_draft_out_ids
                    .copy_to_host_slice(&mut df.h_draft_ids[..eff_b * k], stream)?;
                ops_mem::stream_sync(stream)?;
            }

            // 3. Prepare Target Verify inputs `[last_accepted, draft_0..draft_{K-1}]` + pinned PLE DMA.
            {
                let df = self
                    .dflash2
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("Qwen4 DFlash2 state not initialized"))?;
                fill_verify_meta_slab(
                    df,
                    &self.shared.gdn_pool,
                    round,
                    actual_b,
                    eff_b,
                    k,
                    k1,
                    block_size_i32,
                    dummy_slot,
                    true,
                );
                let s = df.meta_slot_elems;
                let total = eff_b * k1;
                if let (Some(ple), Some(ple_scratch)) =
                    (self.shared.ple.as_deref(), self.ple_scratch.as_mut())
                {
                    let (ple_stream, ple_async) = if use_graph {
                        (stream, false)
                    } else {
                        (sess.copy_stream(), true)
                    };
                    ple.prepare_batch_embeddings(
                        ple_scratch,
                        &df.h_ver_meta_slab[0..total],
                        &df.h_ver_meta_slab[6 * s..6 * s + eff_b + 1],
                        &df.h_ver_meta_slab[7 * s..7 * s + eff_b],
                        Some(&df.h_ver_meta_slab[11 * s..11 * s + total]),
                        eff_b,
                        total,
                        stream,
                        ple_stream,
                        ple_async,
                    )?;
                }
                if let (Some(fe), Some(fe_scratch)) = (
                    self.shared.foreign_engram.as_deref(),
                    self.foreign_engram_scratch.as_mut(),
                ) {
                    let (fe_stream, fe_async) = if use_graph {
                        (stream, false)
                    } else {
                        (sess.copy_stream(), true)
                    };
                    fe.prepare_batch_rows(
                        fe_scratch,
                        &df.h_ver_meta_slab[0..total],
                        &df.h_ver_meta_slab[6 * s..6 * s + eff_b + 1],
                        &df.h_ver_meta_slab[7 * s..7 * s + eff_b],
                        Some(&df.h_ver_meta_slab[11 * s..11 * s + total]),
                        eff_b,
                        total,
                        stream,
                        fe_stream,
                        fe_async,
                    )?;
                }

                let slab_slots = df.verify_slots(has_rope_delta);
                df.d_ver_meta_slab
                    .copy_from_host_slice(&df.h_ver_meta_slab[..slab_slots * s], stream)?;
            }

            // 4. Run Target Verify forward + greedy argmax.
            // Never capture `short_verify_graphs` mid-step on live data without TP barriers;
            // only launch if already lockstep-captured during startup warmup.
            if !round.materialize_logits
                && use_short_graph
                && self.dflash2_ref()?.short_verify_graphs.has_bucket(sub_key)
            {
                if let Some(ref ple_scratch) = self.ple_scratch
                    && ple_scratch.pending_async_wait.replace(false)
                {
                    ops_mem::stream_wait_event(stream, &ple_scratch.h2d_done)?;
                }
                if let Some(ref fe_scratch) = self.foreign_engram_scratch {
                    fe_scratch.wait_all_pending(stream)?;
                }
                self.dflash2_ref()?
                    .short_verify_graphs
                    .launch_bucket(sub_key, stream)?;
                verify_lm_head_done = can_capture_greedy_lm;
            } else if use_graph {
                if let Some(ref ple_scratch) = self.ple_scratch
                    && ple_scratch.pending_async_wait.replace(false)
                {
                    ops_mem::stream_wait_event(stream, &ple_scratch.h2d_done)?;
                }
                if let Some(ref fe_scratch) = self.foreign_engram_scratch {
                    fe_scratch.wait_all_pending(stream)?;
                }
                graph_cache.launch(verify_key, stream)?;
            } else {
                let out_slots_ptr = self.dflash2_ref()?.ver_slot_ptr(11);
                self.forward_target_layers(
                    sess,
                    comm,
                    eff_b as i32,
                    (eff_b * k1) as i32,
                    k1 as i32,
                    round.max_kv_len,
                    dst_stride as i32,
                    out_slots_ptr,
                    true,
                    stream,
                )?;
            }
        }

        let out_drafts = self.dflash2_ref()?.h_draft_ids[..actual_b * k].to_vec();

        // 5. Target Verify LM Head: exact FP16 logits for non-greedy rejection sampling OR
        //    lossless QPN4/QPN8-certify + P2P-LL top1x for pure greedy (captured inside verify_l1_39_graphs!).
        if round.materialize_logits {
            if !verify_lm_head_done && !round.sampled_topk_only {
                self.lm_head.project_logits_only(
                    sess,
                    DevicePtr::from_buf(&self.scratch.d_hidden),
                    (actual_b * k1) as i32,
                    DeviceMutPtr::from_buf(&self.scratch.d_workspace),
                    self.scratch.d_workspace.len(),
                    8,
                    0,
                    stream,
                )?;
            }
            // Leave sync_launched_in_round = false so execute_mtp_sync runs MTP_SYNC_GRAPH
            // after GPU sparse rejection sampling returns accepted tokens (zero host bubble!).
            self.spec_timer.mark_after_verify(stream)?;
            return Ok((out_drafts, Vec::new()));
        }

        if !verify_lm_head_done {
            let verify_out_ptr = DeviceMutPtr::from_buf(&self.dflash2_ref()?.d_verify_out_ids);
            self.run_verify_greedy_lm_head_chunked(
                sess,
                comm,
                (actual_b * k1) as i32,
                verify_out_ptr,
                stream,
            )?;
        }

        let lm_sharded = self.lm_head.is_sharded();
        let rank = self.shared.rank;
        // On TP>1 with sharded LM head, `top1x_argmax`/`all_gather` is already a 4-rank GPU barrier
        // and the coordinator only reads rank 0's `out_verify`. Skipping D2H + event sync on ranks
        // 1..N eliminates worst-of-4-ranks OS wakeup jitter and keeps non-zero ranks hot on `cmd_rx`.
        let sync_verify_on_host = rank == 0 || comm.is_none() || !lm_sharded;
        let copy_stream = sess.copy_stream();
        if sync_verify_on_host {
            self.spec_timer.mark_after_verify(stream)?;
            self.dflash2_ref()?.verify_lm_done_ev.record(stream)?;
        }

        // Overlap MTP_SYNC (populates DFlash2 context KV from d_aux_taps/ver_slot_ptr(1,2),
        // independent of accepted tokens!) with `copy_stream` verify-ID D2H, host verification,
        // and next-round scheduling: eliminates D2H serialization before MTP_SYNC_GRAPH!
        if use_graph && graph_cache.has(sync_key) {
            graph_cache.launch(sync_key, stream)?;
        } else {
            let (pos_ptr, slot_ptr) = {
                let df = self.dflash2_ref()?;
                let p = if self.has_rope_pos_delta {
                    df.ver_slot_ptr(12)
                } else {
                    df.ver_slot_ptr(1)
                };
                (p, df.sync_slots())
            };
            self.populate_dflash2_context_kv(
                sess,
                (eff_b * k1) as i32,
                // Stage 2: verify syncs classify as decode/verify (see `Qwen4ExecView::path_q`).
                (k1 as i32).min(8),
                pos_ptr,
                slot_ptr,
                stream,
            )?;
        }

        let out_verify = {
            let df = self.dflash2_mut()?;
            df.sync_launched_in_round = true;
            df.prev_round_synced_async = true;
            if sync_verify_on_host {
                if rank == 0 || lm_sharded {
                    ops_mem::stream_wait_event(copy_stream, &df.verify_lm_done_ev)?;
                    df.d_verify_out_ids
                        .copy_to_host_slice(&mut df.h_verify_ids[..actual_b * k1], copy_stream)?;
                    df.verify_ids_done.record(copy_stream)?;
                } else {
                    df.verify_ids_done.record(stream)?;
                }
                df.verify_ids_done.sync()?;
                if rank == 0 || lm_sharded {
                    df.h_verify_ids[..actual_b * k1].to_vec()
                } else {
                    vec![0i32; actual_b * k1]
                }
            } else {
                Vec::new()
            }
        };
        Ok((out_drafts, out_verify))
    }

    /// Writes host-proposed drafts (`round.external_drafts`, `[actual_b * k]`) where MTP_DRAFT
    /// leaves its argmax: `h_draft_ids` (host verify meta, PLE/Engram prep, returned drafts) and
    /// `d_draft_out_ids` (scattered by the split verify Layer-0 graph). Padded rows get token 0.
    fn upload_external_drafts(
        &mut self,
        round: &MtpRoundInput,
        actual_b: usize,
        eff_b: usize,
        k: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let df = self.dflash2_mut()?;
        let (live, total) = (actual_b * k, eff_b * k);
        anyhow::ensure!(
            round.external_drafts.len() == live && total <= df.h_draft_ids.len(),
            "external drafts: {} tokens for {actual_b}x{k} (buffer {})",
            round.external_drafts.len(),
            df.h_draft_ids.len()
        );
        df.h_draft_ids[..live].copy_from_slice(&round.external_drafts);
        df.h_draft_ids[live..total].fill(0);
        df.d_draft_out_ids
            .copy_from_host_slice(&df.h_draft_ids[..total], stream)?;
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn fill_verify_meta_slab(
    df: &mut super::types::DFlash2State,
    gdn_pool: &HybridGdnPool,
    round: &MtpRoundInput,
    actual_b: usize,
    eff_b: usize,
    k: usize,
    k1: usize,
    block_size: i32,
    dummy_slot: i32,
    fill_draft_tokens_from_host: bool,
) {
    let dummy_gdn_slot = gdn_pool.dummy_slot;
    let phys_dummy_gdn_slot = gdn_pool.phys_dummy_slot;
    gdn_pool.begin_verify_round_shared(k1);
    // Stage 2 (wide verification): the fused replay kernel handles rounds up to GDN_VERIFY_TMAX.
    let use_gdn_replay = gdn_pool.verify_replay_enabled()
        && eff_b <= df.shared.max_batch
        && k1 <= crate::blocks::GDN_VERIFY_TMAX;
    let s = df.meta_slot_elems;

    for i in 0..actual_b {
        let base_len = round.base_kv_lens[i];
        let delta = round.rope_pos_deltas.get(i).copied().unwrap_or(0);
        df.h_ver_meta_slab[3 * s + i] = base_len + k1 as i32;
        df.h_ver_meta_slab[4 * s + i] = (base_len + k1 as i32) / 4;
        df.h_ver_meta_slab[6 * s + i] = (i * k1) as i32;
        let log_s = round.state_slots[i];
        df.h_ver_meta_slab[7 * s + i] = log_s;
        let (phys_s, rlen, rmap) = gdn_pool.prepare_verify_seq_shared(
            log_s,
            round.mtp_seq_slots[i],
            &round.out_state_slots[i * k1..(i + 1) * k1],
            use_gdn_replay,
        );
        df.h_ver_meta_slab[8 * s + i] = phys_s;
        df.h_ver_meta_slab[9 * s + i] = rlen;
        df.h_ver_meta_slab[10 * s + i] = rmap;
        for j in 0..k1 {
            df.h_ver_meta_slab[i * k1 + j] = if j == 0 {
                round.last_accepted_tokens[i]
            } else if fill_draft_tokens_from_host {
                df.h_draft_ids[i * k + (j - 1)]
            } else {
                0
            };
            df.h_ver_meta_slab[s + i * k1 + j] = base_len + j as i32;
            df.h_ver_meta_slab[2 * s + i * k1 + j] = round.verify_slot_mapping[i * k1 + j];
            df.h_ver_meta_slab[5 * s + i * k1 + j] = i as i32;
            df.h_ver_meta_slab[11 * s + i * k1 + j] = round.out_state_slots[i * k1 + j];
            df.h_ver_meta_slab[12 * s + i * k1 + j] = (base_len + delta + j as i32).max(0);
        }
    }
    for i in actual_b..eff_b {
        df.h_ver_meta_slab[3 * s + i] = k1 as i32;
        df.h_ver_meta_slab[4 * s + i] = (k1 as i32) / 4;
        df.h_ver_meta_slab[6 * s + i] = (i * k1) as i32;
        df.h_ver_meta_slab[7 * s + i] = dummy_gdn_slot;
        df.h_ver_meta_slab[8 * s + i] = phys_dummy_gdn_slot;
        df.h_ver_meta_slab[9 * s + i] = 0;
        df.h_ver_meta_slab[10 * s + i] = -1;
        for j in 0..k1 {
            df.h_ver_meta_slab[i * k1 + j] = 0;
            df.h_ver_meta_slab[s + i * k1 + j] = j as i32;
            df.h_ver_meta_slab[2 * s + i * k1 + j] = dummy_slot + (j as i32).min(block_size - 1);
            df.h_ver_meta_slab[5 * s + i * k1 + j] = i as i32;
            df.h_ver_meta_slab[11 * s + i * k1 + j] = dummy_gdn_slot;
            df.h_ver_meta_slab[12 * s + i * k1 + j] = j as i32;
        }
    }
    if df.ring.is_some() {
        df.h_ver_meta_slab[13 * s..13 * s + eff_b * k1]
            .copy_from_slice(&df.h_df_meta_slab[2 * s..2 * s + eff_b * k1]);
    }
    df.h_ver_meta_slab[6 * s + eff_b] = (eff_b * k1) as i32;
}
