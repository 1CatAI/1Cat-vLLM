// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Qwen3.5 / Qwen3.8 Dense MTP prefill sync, speculative round, and post-verify sync.

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::spec as ops_spec;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, GraphCache, OnecatMtpCommitSyncDesc, OnecatStream, Session,
};

use crate::{
    MTP_DRAFT_GRAPH_BASE, MTP_SYNC_GRAPH_BASE, MTP_VERIFY_GRAPH_BASE, MtpRoundInput, MtpSyncInput,
    StepInput, spec_graph_key,
};

use super::Qwen35DenseRank;
use super::mtp_layer::MtpPostKvMode;

impl Qwen35DenseRank {
    pub(super) fn mtp_prefill_sync_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        input: &StepInput,
        sampled_tokens: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        if self.dflash2.is_some() {
            return self.dflash2_prefill_sync(sess, input, stream);
        }
        if self.mtp.is_none() || input.mtp_shifted_tokens.is_empty() {
            return Ok(());
        }
        let num_tokens = input.num_tokens;
        let num_seqs = input.num_seqs;

        // 1. Patch final shifted token for sequences finishing prefill & collect finished targets.
        let mut shifted = input.mtp_shifted_tokens.clone();
        anyhow::ensure!(
            sampled_tokens.len() >= num_seqs as usize,
            "missing MTP prefill samples"
        );
        let max_batch = self.mtp_ref()?.max_batch;
        let mut finished: Vec<(usize, usize, usize)> = Vec::new();
        for (s, &sampled) in sampled_tokens[..num_seqs as usize].iter().enumerate() {
            if input.mtp_produces_output.get(s).copied().unwrap_or(false) {
                let last_idx = input.logit_token_indices[s] as usize;
                shifted[last_idx] = sampled;
                let slot = input.mtp_seq_slots[s];
                if slot >= 0 && (slot as usize) < max_batch {
                    finished.push((s, last_idx, slot as usize));
                }
            }
        }
        let n_fin = finished.len();
        let can_compact = n_fin > 0
            && n_fin < num_tokens as usize
            && n_fin <= max_batch
            && input.query_start_loc.len() > num_seqs as usize
            && input.seq_lens.len() >= num_seqs as usize
            && finished.iter().enumerate().all(|(i, &(s, tok, _))| {
                tok + 1 == input.query_start_loc[s + 1] as usize
                    && (i == 0 || finished[i - 1].1 < tok)
            });

        let (mtp_tok_ptr, compact_seq_ptr, compact_qs_ptr) = {
            let mtp = self.mtp_mut()?;
            mtp.sync_launched_in_round = false;
            mtp.d_token_ids.copy_from_host_slice(&shifted, stream)?;
            if can_compact {
                for (i, &(s, _, _)) in finished.iter().enumerate() {
                    mtp.h_draft_seq_lens[i] = input.seq_lens[s];
                    mtp.h_draft_q_start[i] = i as i32;
                }
                mtp.h_draft_q_start[n_fin] = n_fin as i32;
                mtp.d_seq_lens
                    .copy_from_host_slice(&mtp.h_draft_seq_lens[..n_fin], stream)?;
                mtp.d_query_start_loc
                    .copy_from_host_slice(&mtp.h_draft_q_start[..=n_fin], stream)?;
                if finished.iter().enumerate().any(|(i, &(s, _, _))| s != i) {
                    mtp.invalidate_bt_cache();
                }
            }
            (
                DevicePtr::from_buf(&mtp.d_token_ids),
                DevicePtr::from_buf(&mtp.d_seq_lens),
                DevicePtr::from_buf(&mtp.d_query_start_loc),
            )
        };

        // 2. Run 1 MTP layer: KV-only on intermediate chunks (skips 100% of attn/O/MLP!),
        //    or compact to M = n_fin on the final prefill chunk (100% bit-exact!).
        let compact_pairs: Vec<(usize, usize)> = if can_compact {
            finished.iter().map(|&(s, t, _)| (s, t)).collect()
        } else {
            Vec::new()
        };
        let post_kv = if finished.is_empty() {
            MtpPostKvMode::KvOnly
        } else if can_compact {
            MtpPostKvMode::PrefillCompact {
                finished: &compact_pairs,
                compact_seq_lens: compact_seq_ptr,
                compact_query_start_loc: compact_qs_ptr,
                block_table_mut: DeviceMutPtr::from_buf(&self.step_io.d_block_table),
            }
        } else {
            MtpPostKvMode::Full
        };
        self.forward_mtp_layer_core(
            sess,
            comm,
            mtp_tok_ptr,
            DevicePtr::from_buf(&self.scratch.d_hidden),
            DevicePtr::from_buf(&self.step_io.d_positions),
            DevicePtr::from_buf(&self.step_io.d_slot_mapping),
            DevicePtr::from_buf(&self.step_io.d_block_table),
            DevicePtr::from_buf(&self.step_io.d_seq_lens),
            DevicePtr::from_buf(&self.step_io.d_query_start_loc),
            num_seqs,
            num_tokens,
            input.max_q_len,
            input.max_kv_len,
            input.max_blocks_per_seq,
            post_kv,
            stream,
        )?;
        if finished.is_empty() {
            return Ok(());
        }

        // 3. Save m_{L-1} and compute draft_0 = argmax(lm_head(m_{L-1})) for finished sequences.
        let row_bytes = (self.shared.hidden_size as usize) * 2;
        {
            let mtp = self.mtp_ref()?;
            for (dst_row, &(_, src_tok, slot)) in finished.iter().enumerate() {
                let hidden_row = if can_compact { dst_row } else { src_tok };
                let src_hidden =
                    DevicePtr::from_buf_offset(&self.scratch.d_hidden, hidden_row * row_bytes);
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf_offset(&mtp.d_seq_hidden, slot * row_bytes),
                    src_hidden,
                    row_bytes,
                    stream,
                )?;
                if !can_compact {
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf_offset(
                            &self.lm_head.d_last_hidden,
                            dst_row * row_bytes,
                        ),
                        src_hidden,
                        row_bytes,
                        stream,
                    )?;
                }
            }
        }

        self.lm_head
            .ensure_hot_nvfp4_draft_ready(sess, comm, &self.scratch.d_workspace, stream)?;
        let lm_in = if can_compact {
            DevicePtr::from_buf(&self.scratch.d_hidden)
        } else {
            DevicePtr::from_buf(&self.lm_head.d_last_hidden)
        };
        let n_out = n_fin as i32;
        self.lm_head.run_hot_nvfp4_draft_and_local_argmax(
            sess,
            lm_in,
            n_out,
            DeviceMutPtr::from_buf(&self.scratch.d_workspace),
            self.scratch.d_workspace.len(),
            stream,
        )?;
        let (verify_off, out_ptr) = {
            let mtp = self.mtp_ref()?;
            let off = mtp.draft_out_cap * 4;
            (off, DeviceMutPtr::from_buf_offset(&mtp.d_round_out, off))
        };
        self.lm_head
            .finish_hot_nvfp4_draft_argmax(comm, n_out, out_ptr, stream)?;
        let mtp = self.mtp_ref()?;
        for (row_idx, &(_, _, slot)) in finished.iter().enumerate() {
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(&mtp.d_seq_draft0, slot * 4),
                DevicePtr::from_buf_offset(&mtp.d_round_out, verify_off + row_idx * 4),
                4,
                stream,
            )?;
        }
        Ok(())
    }

    pub(super) fn execute_mtp_round_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        round: &MtpRoundInput,
        bucket_size: Option<usize>,
        stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        if self.dflash2.is_some() {
            return self.dflash2_execute_round(sess, comm, graph_cache, round, bucket_size, stream);
        }
        self.step_io.has_active_mrope = false;
        self.lm_head
            .ensure_hot_nvfp4_draft_ready(sess, comm, &self.scratch.d_workspace, stream)?;
        let actual_b = round.num_seqs as usize;
        let max_k = self.mtp_ref()?.steps;
        let k = (round.mtp_steps as usize).clamp(1, max_k);
        let k1 = k + 1;
        let (draft_key, verify_key) = match bucket_size {
            Some(b) => (
                Some(spec_graph_key(MTP_DRAFT_GRAPH_BASE, b, k, max_k)),
                Some(spec_graph_key(MTP_VERIFY_GRAPH_BASE, b, k, max_k)),
            ),
            None => (None, None),
        };
        let use_graph = verify_key.is_some_and(|vk| graph_cache.has(vk))
            && draft_key.is_some_and(|dk| graph_cache.has(dk));
        let eff_b = if use_graph {
            bucket_size.unwrap_or(actual_b)
        } else {
            actual_b
        };
        let verify_tokens = eff_b * k1;
        let dst_stride = if use_graph {
            self.step_io.max_blocks_per_seq_cap
        } else {
            round.max_blocks_per_seq as usize
        };
        let src_stride = round.max_blocks_per_seq as usize;
        let block_size = self.shared.kv_arena.block_size;
        let dummy_kv = self.shared.kv_arena.dummy_block;
        let dummy_slot = dummy_kv * block_size;
        let dummy_gdn = self.shared.gdn_pool.phys_dummy_slot;
        let pad_seq_len = (k1 as i32).min(block_size);
        let max_kv_len = if use_graph {
            self.shared.graph_max_kv_len
        } else {
            round.max_kv_len
        };

        // Step A: Per-row active-prefix incremental block_table upload (shared by Draft, Target
        // Verify, and post-verify MTP Sync). Diffs directly against `mtp.last_bt` before copying
        // into pinned `h_pad_block_table` so steady-state rounds touch 0-4 bytes instead of 32 KiB+.
        {
            let bs = (block_size as usize).max(1);
            let mtp = self
                .mtp
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("MTP not initialized"))?;
            mtp.sync_launched_in_round = false;
            if mtp.last_bt_stride != dst_stride {
                mtp.last_bt_row_lens.fill(0);
                mtp.last_bt_stride = dst_stride;
            }
            let needed_bt = eff_b * dst_stride;
            if mtp.last_bt.len() < needed_bt {
                mtp.last_bt.resize(needed_bt, 0);
            }
            if mtp.last_bt_row_lens.len() < eff_b {
                mtp.last_bt_row_lens.resize(eff_b, 0);
            }
            let dummy_row = [dummy_kv];
            for b in 0..eff_b {
                let src_row: &[i32] = if b < actual_b {
                    let seq_kv_len = round.base_kv_lens[b] + k1 as i32;
                    let active_blocks = (seq_kv_len.max(1) as usize).div_ceil(bs);
                    let copy_len = active_blocks.min(src_stride).min(dst_stride);
                    if copy_len > 0 {
                        let src_off = b * src_stride;
                        &round.block_table[src_off..src_off + copy_len]
                    } else {
                        &dummy_row
                    }
                } else {
                    &dummy_row
                };
                let row_len = src_row.len();
                let row_off = b * dst_stride;
                let prev_len = mtp.last_bt_row_lens[b];
                let cached_row = &mtp.last_bt[row_off..row_off + prev_len.min(row_len)];
                let (diff_lo, diff_hi) =
                    super::mtp_exec::block_table_diff_range(prev_len, cached_row, src_row);
                if diff_lo < diff_hi {
                    let rng = row_off + diff_lo..row_off + diff_hi;
                    self.step_io.h_pad_block_table[rng.clone()]
                        .copy_from_slice(&src_row[diff_lo..diff_hi]);
                    ops_mem::memcpy_h2d_slice_async(
                        DeviceMutPtr::from_buf_offset(
                            &self.step_io.d_block_table,
                            (row_off + diff_lo) * 4,
                        ),
                        &self.step_io.h_pad_block_table[rng.clone()],
                        stream,
                    )?;
                    mtp.last_bt[rng].copy_from_slice(&src_row[diff_lo..diff_hi]);
                    mtp.last_bt_row_lens[b] = row_len;
                }
            }
        }

        // Step B+C+D-init: Pack ALL Target Verify, seq_slots & Draft step metadata into ONE
        // contiguous pinned H2D overlapped on `copy_stream` behind prior round's `MTP_SYNC_GRAPH`.
        let split_graphs = if use_graph && self.lm_head.can_capture_argmax(comm) {
            draft_key.zip(verify_key)
        } else {
            None
        };
        let sync_super_key = if !round.materialize_logits && split_graphs.is_some() {
            bucket_size
                .map(|b| spec_graph_key(MTP_SYNC_GRAPH_BASE, b, k, max_k))
                .filter(|&sk| graph_cache.has(sk))
        } else {
            None
        };
        let copy_stream = sess.copy_stream();
        {
            let use_gdn_replay = self.shared.gdn_pool.verify_replay_enabled()
                && eff_b <= self.shared.gdn_pool.rbuf_nmax()
                && k1 <= 8;
            self.shared.gdn_pool.begin_verify_round_shared(k1);
            let mtp = self
                .mtp
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("MTP not initialized"))?;
            mtp.last_verify_max_blocks = dst_stride as i32;
            mtp.last_verify_max_kv_len = max_kv_len;

            let off_v_tok = 0usize;
            let off_v_pos = verify_tokens;
            let off_v_slot = 2 * verify_tokens;
            let off_v_out_ss = 3 * verify_tokens;
            let off_v_seq = 4 * verify_tokens;
            let off_v_qs = off_v_seq + eff_b;
            let off_v_ss = off_v_qs + eff_b + 1;
            let off_seq_slots = off_v_ss + eff_b;
            let draft_stride = if k > 1 { (k - 1) * eff_b } else { 0 };
            let off_d_pos = off_seq_slots + eff_b;
            let off_d_slot = off_d_pos + draft_stride;
            let off_d_seq = off_d_slot + draft_stride;
            let meta_len = off_d_seq + draft_stride;

            let mut replay_pairs = [(0i32, -1i32); 64];
            anyhow::ensure!(
                actual_b <= replay_pairs.len(),
                "Qwen35DenseRank::execute_mtp_round: actual_b {} > 64",
                actual_b
            );
            for (b, rp_slot) in replay_pairs[..actual_b].iter_mut().enumerate() {
                let base_len = round.base_kv_lens[b];
                let delta = round.rope_pos_deltas.get(b).copied().unwrap_or(0);
                mtp.h_round_meta[off_v_tok + b * k1] = round.last_accepted_tokens[b];
                for t in 1..k1 {
                    mtp.h_round_meta[off_v_tok + b * k1 + t] = 0;
                }
                for t in 0..k1 {
                    let idx = b * k1 + t;
                    mtp.h_round_meta[off_v_pos + idx] = (base_len + delta + t as i32).max(0);
                    mtp.h_round_meta[off_v_slot + idx] = round.verify_slot_mapping[idx];
                    mtp.h_round_meta[off_v_out_ss + idx] = round.out_state_slots[idx];
                }
                mtp.h_round_meta[off_v_seq + b] = base_len + k1 as i32;
                mtp.h_round_meta[off_v_qs + b] = (b * k1) as i32;

                let mtp_slot = round.mtp_seq_slots[b];
                if mtp_slot < 0 || (mtp_slot as usize) >= mtp.max_batch {
                    bail!(
                        "Qwen35DenseRank::execute_mtp_round: mtp_seq_slot {} out of bounds (max_batch={})",
                        mtp_slot,
                        mtp.max_batch
                    );
                }
                let (phys_s, rlen, rmap) = self.shared.gdn_pool.prepare_verify_seq_shared(
                    round.state_slots[b],
                    mtp_slot,
                    &round.out_state_slots[b * k1..(b + 1) * k1],
                    use_gdn_replay,
                );
                mtp.h_round_meta[off_v_ss + b] = phys_s;
                *rp_slot = (rlen, rmap);
                mtp.h_round_meta[off_seq_slots + b] = mtp_slot;
            }
            for b in actual_b..eff_b {
                for t in 0..k1 {
                    let idx = b * k1 + t;
                    mtp.h_round_meta[off_v_tok + idx] = 0;
                    mtp.h_round_meta[off_v_pos + idx] = (t as i32).min(pad_seq_len - 1);
                    mtp.h_round_meta[off_v_slot + idx] =
                        dummy_slot + (t as i32).min(block_size - 1);
                    mtp.h_round_meta[off_v_out_ss + idx] = -1;
                }
                mtp.h_round_meta[off_v_seq + b] = pad_seq_len;
                mtp.h_round_meta[off_v_qs + b] = (b * k1) as i32;
                mtp.h_round_meta[off_v_ss + b] = dummy_gdn;
                mtp.h_round_meta[off_seq_slots + b] = -1;
            }
            mtp.h_round_meta[off_v_qs + eff_b] = verify_tokens as i32;

            for s in 1..k {
                let s_off = (s - 1) * eff_b;
                for b in 0..actual_b {
                    let base_len = round.base_kv_lens[b];
                    let delta = round.rope_pos_deltas.get(b).copied().unwrap_or(0);
                    mtp.h_round_meta[off_d_pos + s_off + b] =
                        (base_len + delta + (s - 1) as i32).max(0);
                    mtp.h_round_meta[off_d_slot + s_off + b] =
                        round.verify_slot_mapping[b * k1 + (s - 1)];
                    mtp.h_round_meta[off_d_seq + s_off + b] = base_len + s as i32;
                }
                for b in actual_b..eff_b {
                    mtp.h_round_meta[off_d_pos + s_off + b] = 0;
                    mtp.h_round_meta[off_d_slot + s_off + b] = dummy_slot;
                    mtp.h_round_meta[off_d_seq + s_off + b] = 1;
                }
            }

            // Wait on prior `verify_done_ev` (after `mtp_greedy_prep_sync` read `d_round_meta`),
            // overlap both H2Ds on `copy_stream` behind prior `MTP_SYNC_GRAPH`, then fence `stream`.
            ops_mem::stream_wait_event(copy_stream, &mtp.verify_done_ev)?;
            let _ = self
                .shared
                .gdn_pool
                .upload_replay_meta_pairs(&replay_pairs[..actual_b], copy_stream)?;
            mtp.d_round_meta
                .copy_from_host_slice(&mtp.h_round_meta[..meta_len], copy_stream)?;
            mtp.verify_done_ev.record(copy_stream)?;
            ops_mem::stream_wait_event(stream, &mtp.verify_done_ev)?;
        }
        if split_graphs.is_none() {
            self.launch_mtp_prep_round(eff_b as i32, k as i32, stream)?;
        }

        // Two-graph split (`MTP_DRAFT_GRAPH` + `MTP_VERIFY_GRAPH`): zero overhead when timing is
        // off, and reports exact CUDA-Graph `draft_p50`/`verify_p50` with `--spec-gpu-timing`.
        self.last_spec_fused = false;
        self.spec_timer.mark_start(sess, stream)?;
        if let Some((dk, vk)) = split_graphs {
            graph_cache.launch(dk, stream)?;
            self.spec_timer.mark_after_draft(stream)?;
            graph_cache.launch(vk, stream)?;
        } else {
            // Step D: Run K - 1 autoregressive MTP Draft steps (s = 1..K) with ZERO H2D/D2D memcpys!
            if k > 1 {
                let active_draft_key = if use_graph { draft_key } else { None };
                for s in 1..k {
                    match active_draft_key {
                        Some(key) if graph_cache.has(key) => {
                            graph_cache.launch(key, stream)?;
                        }
                        _ => {
                            self.forward_mtp_draft_inner(
                                sess,
                                comm,
                                eff_b,
                                max_kv_len,
                                dst_stride as i32,
                                stream,
                            )?;
                        }
                    }

                    if !self.lm_head.can_capture_argmax(comm) {
                        let next_tok = DeviceMutPtr::from_buf(&self.mtp_ref()?.d_draft_next_tok);
                        self.lm_head.finish_hot_nvfp4_draft_argmax(
                            comm,
                            eff_b as i32,
                            next_tok,
                            stream,
                        )?;
                    }

                    self.launch_mtp_advance_draft(eff_b as i32, k as i32, s as i32, stream)?;
                }
            }

            // Step E: Target Verify (64 layers, B*(K+1) tokens, zero-copy GDN out_state_slots!)
            self.spec_timer.mark_after_draft(stream)?;
            match if use_graph { verify_key } else { None } {
                Some(key) if graph_cache.has(key) => {
                    graph_cache.launch(key, stream)?;
                }
                _ => {
                    self.forward_mtp_verify_inner(
                        sess,
                        comm,
                        eff_b,
                        k,
                        max_kv_len,
                        dst_stride as i32,
                        stream,
                    )?;
                }
            }
        }

        // Step E2: Target Verify LM Head (greedy bounded INT8 vs non-greedy exact FP16 logits).
        let n_drafts = actual_b * k;
        let n_verify = actual_b * k1;
        if round.materialize_logits {
            self.lm_head.project_logits_only(
                sess,
                DevicePtr::from_buf(&self.scratch.d_hidden),
                n_verify as i32,
                DeviceMutPtr::from_buf(&self.scratch.d_workspace),
                self.scratch.d_workspace.len(),
                0,
                0,
                stream,
            )?;
            self.spec_timer.mark_after_verify(stream)?;
            let mtp = self.mtp_mut()?;
            ops_mem::memcpy_d2h_slice_async(
                &mut mtp.h_round_out[..n_drafts],
                DevicePtr::from_buf(&mtp.d_round_out),
                stream,
            )?;
            ops_mem::stream_sync(stream)?;
            return Ok((mtp.h_round_out[..n_drafts].to_vec(), Vec::new()));
        }

        if split_graphs.is_none() {
            self.run_target_verify_lm_head_greedy(sess, comm, n_verify as i32, stream)?;
        }
        self.spec_timer.mark_after_verify(stream)?;

        // Step F: Launch `mtp_greedy_prep_sync` + `MTP_SYNC_GRAPH` immediately on `stream` on ALL
        // ranks, then overlap Rank 0's `d_round_out` D2H + sync on `copy_stream` (skipping host
        // sync entirely on non-zero ranks when sharded LM head already synced via 4-rank `top1x`).
        let is_rank0 = self.shared.rank == 0;
        let sync_verify_on_host = is_rank0 || comm.is_none() || !self.lm_head.is_sharded();
        let draft_cap = if let Some(sk) = sync_super_key {
            let dc = {
                let mtp = self.mtp_mut()?;
                ops_spec::mtp_greedy_prep_sync(
                    DevicePtr::from_buf(&mtp.d_round_meta),
                    DevicePtr::from_buf(&mtp.d_round_out),
                    DeviceMutPtr::from_buf(&mtp.d_sync_meta),
                    mtp.draft_out_cap as i32,
                    eff_b as i32,
                    k as i32,
                    stream,
                )?;
                mtp.verify_done_ev.record(stream)?;
                graph_cache.launch(sk, stream)?;
                mtp.sync_launched_in_round = true;
                let dc = mtp.draft_out_cap;
                if sync_verify_on_host {
                    ops_mem::stream_wait_event(copy_stream, &mtp.verify_done_ev)?;
                    if is_rank0 {
                        ops_mem::memcpy_d2h_slice_async(
                            &mut mtp.h_round_out[..dc + n_verify],
                            DevicePtr::from_buf(&mtp.d_round_out),
                            copy_stream,
                        )?;
                    }
                }
                dc
            };
            if sync_verify_on_host {
                ops_mem::stream_sync(copy_stream)?;
            }
            dc
        } else {
            let dc = if self.shared.rank == 0 {
                let mtp = self.mtp_mut()?;
                let dc = mtp.draft_out_cap;
                ops_mem::memcpy_d2h_slice_async(
                    &mut mtp.h_round_out[..dc + n_verify],
                    DevicePtr::from_buf(&mtp.d_round_out),
                    stream,
                )?;
                dc
            } else {
                0
            };
            ops_mem::stream_sync(stream)?;
            dc
        };

        if self.shared.rank == 0 {
            let mtp = self.mtp_ref()?;
            Ok((
                mtp.h_round_out[..n_drafts].to_vec(),
                mtp.h_round_out[draft_cap..draft_cap + n_verify].to_vec(),
            ))
        } else {
            Ok((Vec::new(), Vec::new()))
        }
    }

    pub(super) fn execute_mtp_sync_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        sync: &MtpSyncInput,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.dflash2.is_some() {
            return self.dflash2_execute_sync(sess, graph_cache, sync, stream);
        }
        let actual_b = sync.num_seqs as usize;
        self.shared.gdn_pool.commit_verify_accept_shared(
            &sync.accept_indices,
            &sync.mtp_seq_slots,
            actual_b,
            true,
        );
        {
            let mtp = self.mtp_mut()?;
            if mtp.sync_launched_in_round {
                mtp.sync_launched_in_round = false;
                return Ok(());
            }
        }
        let max_k = self.mtp_ref()?.steps;
        let k = (sync.mtp_steps as usize).clamp(1, max_k);
        let k1 = k + 1;
        let sync_key = sync
            .bucket_size
            .map(|b| spec_graph_key(MTP_SYNC_GRAPH_BASE, b, k, max_k))
            .filter(|&key| graph_cache.has(key));
        let use_sync_graph = sync_key.is_some();
        let eff_b = if use_sync_graph {
            sync.bucket_size.unwrap_or(actual_b)
        } else {
            actual_b
        };
        let total_toks = eff_b * k1;

        let slots_off = total_toks + eff_b;
        let sync_meta_len = slots_off + eff_b;
        let sync_super_key = if self.lm_head.can_capture_argmax(comm) {
            sync_key
        } else {
            None
        };
        let (max_kv_len, max_blocks) = {
            let mtp = self
                .mtp
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("MTP not initialized"))?;
            let copy_len = (actual_b * k1).min(sync.sync_tokens.len());
            mtp.h_sync_meta[..copy_len].copy_from_slice(&sync.sync_tokens[..copy_len]);
            for v in &mut mtp.h_sync_meta[copy_len..total_toks] {
                *v = 0;
            }
            for b in 0..actual_b {
                let idx = sync.accept_indices.get(b).copied().unwrap_or(0);
                mtp.h_sync_meta[total_toks + b] = idx.clamp(0, (k1 as i32) - 1);
            }
            for b in actual_b..eff_b {
                mtp.h_sync_meta[total_toks + b] = 0;
            }
            for b in 0..actual_b {
                mtp.h_sync_meta[slots_off + b] = sync.mtp_seq_slots[b];
            }
            for b in actual_b..eff_b {
                mtp.h_sync_meta[slots_off + b] = -1;
            }
            mtp.d_sync_meta
                .copy_from_host_slice(&mtp.h_sync_meta[..sync_meta_len], stream)?;
            if sync_super_key.is_none() {
                ops_spec::mtp_prep_sync(
                    DevicePtr::from_buf(&mtp.d_sync_meta),
                    DeviceMutPtr::from_buf(&mtp.d_token_ids),
                    DeviceMutPtr::from_buf(&mtp.d_accept_indices),
                    total_toks as i32,
                    eff_b as i32,
                    stream,
                )?;
            }
            (mtp.last_verify_max_kv_len, mtp.last_verify_max_blocks)
        };

        if let Some(key) = sync_super_key {
            // Single super-graph launch: prep_sync + mtp_sync + commit_sync!
            graph_cache.launch(key, stream)?;
        } else {
            match sync_key {
                Some(key) if graph_cache.has(key) => {
                    graph_cache.launch(key, stream)?;
                }
                _ => {
                    self.forward_mtp_sync_inner(
                        sess, comm, eff_b, k, max_kv_len, max_blocks, stream,
                    )?;
                }
            }

            if !self.lm_head.can_capture_argmax(comm) {
                let next_tok = DeviceMutPtr::from_buf(&self.mtp_ref()?.d_draft_next_tok);
                self.lm_head
                    .finish_hot_nvfp4_draft_argmax(comm, eff_b as i32, next_tok, stream)?;
            }

            let mtp = self.mtp_ref()?;
            ops_spec::mtp_commit_sync(
                &OnecatMtpCommitSyncDesc {
                    sync_meta: DevicePtr::from_buf(&mtp.d_sync_meta).as_typed_ptr::<i32>(),
                    d_last_hidden: self.scratch.d_hidden.as_ptr(),
                    mtp_d_draft_next_tok: DevicePtr::from_buf(&mtp.d_draft_next_tok)
                        .as_typed_ptr::<i32>(),
                    mtp_d_seq_hidden: mtp.d_seq_hidden.as_mut_ptr(),
                    mtp_d_seq_draft0: DeviceMutPtr::from_buf(&mtp.d_seq_draft0)
                        .as_typed_mut_ptr::<i32>(),
                    slots_offset: slots_off as i32,
                    actual_b: eff_b as i32,
                    hidden_size: self.shared.hidden_size,
                },
                stream,
            )?;
        }
        // Stream-ordered: no stream_sync needed; next round chains directly on compute_stream!
        Ok(())
    }

    #[inline]
    pub(super) fn mtp_sync_launched_in_round_impl(&self) -> bool {
        if let Some(ref df) = self.dflash2 {
            df.sync_launched_in_round
        } else {
            self.mtp.as_ref().is_some_and(|m| m.sync_launched_in_round)
        }
    }
}
