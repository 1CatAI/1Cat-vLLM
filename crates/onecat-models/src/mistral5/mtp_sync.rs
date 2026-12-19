// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Mistral 5 (NemoChonk) Built-in MTP3 Round Execution, Sync & Graph Capture.
// Pure safe Rust (zero unsafe, zero production unwrap/expect).

use anyhow::{Result, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::spec::{self as ops_spec, MtpCompactSyncArgs};
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, GraphCache, OnecatMtpCommitSyncDesc, OnecatSliceCopyDesc,
    OnecatStream, Session,
};

use crate::{
    MTP_DRAFT_GRAPH_BASE, MTP_SYNC_GRAPH_BASE, MTP_VERIFY_GRAPH_BASE, MtpRoundInput, MtpSyncInput,
    spec_graph_key,
};

use super::m8_pack::{M8_PACKED_MAX_TOKENS, forward_m8_packed};
use super::mtp::{MtpCtrlPtrs, MtpStepArgs, MtpStepScratch};
use super::types::{Mistral5MtpState, Mistral5Rank};

/// C ABI element offsets inside `h_round_meta` / `d_round_meta` for `onecat_mtp_*`.
#[derive(Debug, Clone, Copy)]
struct RoundMetaOffsets {
    vt: usize,
    v_tok: usize,
    v_pos: usize,
    v_slot: usize,
    v_out_ss: usize,
    v_seq: usize,
    v_qs: usize,
    v_ss: usize,
    seq_slots: usize,
    d_pos: usize,
    d_slot: usize,
    d_seq: usize,
    total_len: usize,
}

#[inline]
fn round_meta_offsets(eff_b: usize, k: usize) -> RoundMetaOffsets {
    let vt = eff_b * (k + 1);
    let (v_seq, v_qs, v_ss, seq_slots) = (
        4 * vt,
        4 * vt + eff_b,
        4 * vt + 2 * eff_b + 1,
        4 * vt + 3 * eff_b + 1,
    );
    let ds = if k > 1 { (k - 1) * eff_b } else { 0 };
    let (d_pos, d_slot, d_seq) = (
        seq_slots + eff_b,
        seq_slots + eff_b + ds,
        seq_slots + eff_b + 2 * ds,
    );
    RoundMetaOffsets {
        vt,
        v_tok: 0,
        v_pos: vt,
        v_slot: 2 * vt,
        v_out_ss: 3 * vt,
        v_seq,
        v_qs,
        v_ss,
        seq_slots,
        d_pos,
        d_slot,
        d_seq,
        total_len: d_seq + ds,
    }
}

impl Mistral5Rank {
    #[allow(clippy::too_many_arguments)]
    fn fill_dummy_round_meta_tail(
        mtp: &mut Mistral5MtpState,
        off: RoundMetaOffsets,
        actual_b: usize,
        eff_b: usize,
        k: usize,
        block_size: i32,
        dummy_slot: i32,
        phys_dummy_gdn: i32,
    ) {
        let k1 = k + 1;
        for b in actual_b..eff_b {
            mtp.h_round_meta[off.v_seq + b] = k1 as i32;
            mtp.h_round_meta[off.v_qs + b] = (b * k1) as i32;
            mtp.h_round_meta[off.v_ss + b] = phys_dummy_gdn;
            mtp.h_round_meta[off.seq_slots + b] = -1;
            for j in 0..k1 {
                let idx = b * k1 + j;
                mtp.h_round_meta[off.v_tok + idx] = 0;
                mtp.h_round_meta[off.v_pos + idx] = j as i32;
                mtp.h_round_meta[off.v_slot + idx] = dummy_slot + (j as i32).min(block_size - 1);
                mtp.h_round_meta[off.v_out_ss + idx] = phys_dummy_gdn;
            }
        }
        mtp.h_round_meta[off.v_qs + eff_b] = off.vt as i32;
        for step in 1..k {
            let s_off = (step - 1) * eff_b;
            mtp.h_round_meta[off.d_pos + s_off + actual_b..off.d_pos + s_off + eff_b].fill(0);
            mtp.h_round_meta[off.d_slot + s_off + actual_b..off.d_slot + s_off + eff_b]
                .fill(dummy_slot);
            mtp.h_round_meta[off.d_seq + s_off + actual_b..off.d_seq + s_off + eff_b].fill(1);
        }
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
        let actual_b = round.num_seqs as usize;
        if actual_b == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let _ = self.lm_head.ensure_p2p_ll_ready(comm, false)?;
        let (max_k, max_batch_mtp, max_slots) = self
            .mtp_ref()
            .map(|m| (m.steps, m.max_batch, m.d_draft0_tokens.len() / 4))?;
        let k = (round.mtp_steps as usize).clamp(1, max_k);
        // `commit.rs` already includes `+(k + 1)` in `round.max_kv_len`; avoid double-adding it.
        let k1 = k + 1;
        let verify_max_kv = round.max_kv_len.max(k1 as i32);
        let use_graph = self.lm_head.can_capture_argmax(comm)
            && verify_max_kv <= self.shared.graph_max_kv_len
            && bucket_size.is_some_and(|b| {
                b >= actual_b
                    && b <= max_batch_mtp
                    && graph_cache.has(spec_graph_key(MTP_DRAFT_GRAPH_BASE, b, k, max_k))
                    && graph_cache.has(spec_graph_key(MTP_VERIFY_GRAPH_BASE, b, k, max_k))
            });
        let eff_b = if use_graph {
            bucket_size.unwrap_or(actual_b)
        } else {
            actual_b
        };
        ensure!(actual_b <= eff_b && eff_b <= max_batch_mtp, "MTP batch OOB");

        let (actual_verify, off) = (actual_b * k1, round_meta_offsets(eff_b, k));
        let block_size = self.shared.dsa_kv.block_size.max(1);
        let (dummy_slot, phys_dummy_gdn) = (
            self.shared.dsa_kv.virtual_dummy_block * block_size,
            self.shared.gdn_pool.phys_dummy_slot,
        );
        let phys_in = self
            .shared
            .gdn_pool
            .map_logical_slots_to_phys(&round.state_slots[..actual_b])?;
        let phys_out = self
            .shared
            .gdn_pool
            .map_logical_slots_to_phys(&round.out_state_slots[..actual_verify])?;

        self.upload_mtp_bt_and_t2s(
            Some((
                &round.block_table,
                (round.max_blocks_per_seq as usize).max(1),
            )),
            actual_b,
            eff_b,
            k1,
            true,
            stream,
        )?;
        {
            let mtp = self.mtp_mut()?;
            if mtp.draft_d2h_inflight {
                mtp.draft_d2h_done_ev.sync()?;
                mtp.draft_d2h_inflight = false;
            }
            mtp.sync_launched_in_round = false;
            mtp.last_draft_dist = None;
            let cap = mtp.h_round_meta.len();
            ensure!(off.total_len + 3 <= cap, "h_round_meta overflow");
            for (b, &phys_in_b) in phys_in.iter().enumerate().take(actual_b) {
                let (slot, base) = (round.mtp_seq_slots[b], round.base_kv_lens[b]);
                ensure!(
                    slot >= 0 && (slot as usize) < max_slots,
                    "mtp_seq_slots[{b}]={slot} OOB"
                );
                mtp.h_round_meta[off.v_seq + b] = base + (k1 as i32);
                mtp.h_round_meta[off.v_qs + b] = (b * k1) as i32;
                mtp.h_round_meta[off.v_ss + b] = phys_in_b;
                mtp.h_round_meta[off.seq_slots + b] = slot;
                for j in 0..k1 {
                    let idx = b * k1 + j;
                    mtp.h_round_meta[off.v_tok + idx] = if j == 0 {
                        round.last_accepted_tokens[b]
                    } else {
                        0
                    };
                    mtp.h_round_meta[off.v_pos + idx] = base + (j as i32);
                    mtp.h_round_meta[off.v_slot + idx] = round.verify_slot_mapping[idx];
                    mtp.h_round_meta[off.v_out_ss + idx] = phys_out[idx];
                }
            }
            for step in 1..k {
                let s_off = (step - 1) * eff_b;
                for b in 0..actual_b {
                    let base = round.base_kv_lens[b];
                    mtp.h_round_meta[off.d_pos + s_off + b] = (base + (step as i32) - 1).max(0);
                    mtp.h_round_meta[off.d_slot + s_off + b] =
                        round.verify_slot_mapping[b * k1 + (step - 1)];
                    mtp.h_round_meta[off.d_seq + s_off + b] = base + (step as i32);
                }
            }
            Self::fill_dummy_round_meta_tail(
                mtp,
                off,
                actual_b,
                eff_b,
                k,
                block_size,
                dummy_slot,
                phys_dummy_gdn,
            );
            // Host-only trailer consumed by execute_mtp_sync_impl (never uploaded beyond off.total_len).
            mtp.h_round_meta[cap - 3] = eff_b as i32;
            mtp.h_round_meta[cap - 2] = verify_max_kv;
            mtp.h_round_meta[cap - 1] = i32::from(use_graph);
            mtp.d_round_meta
                .copy_from_host_slice(&mtp.h_round_meta[..off.total_len], stream)?;
        }

        let dst_stride = self.step_io.max_blocks_per_seq_cap as i32;
        let use_stochastic = round.materialize_logits
            && !round.draft_sampling.is_empty()
            && round.draft_sampling.iter().any(|s| s.temperature > 0.0)
            && self.can_run_stochastic_qpn8_draft(actual_b);
        self.spec_timer.mark_start(sess, stream)?;
        let mut stoch_drafts: Option<Vec<i32>> = None;
        if use_stochastic {
            let base_max_kv = round
                .base_kv_lens
                .iter()
                .take(actual_b)
                .copied()
                .max()
                .unwrap_or(0);
            stoch_drafts = Some(self.run_mtp_draft_steps_stochastic(
                sess,
                comm,
                actual_b,
                eff_b,
                k,
                base_max_kv,
                dst_stride,
                &round.draft_sampling,
                stream,
            )?);
        } else if use_graph {
            graph_cache.launch(
                spec_graph_key(MTP_DRAFT_GRAPH_BASE, eff_b, k, max_k),
                stream,
            )?;
        } else {
            let base_max_kv = round
                .base_kv_lens
                .iter()
                .take(actual_b)
                .copied()
                .max()
                .unwrap_or(0);
            self.run_mtp_draft_steps(sess, comm, eff_b, k, base_max_kv, dst_stride, false, stream)?;
        }
        self.spec_timer.mark_after_draft(stream)?;

        // Overlap non-greedy draft token D2H on `copy_stream` with the 7.5 ms Target Verify pass
        // so sampling starts immediately without a blocking `stream_sync` before rejection.
        let mut overlapped_draft_d2h = false;
        let n_drafts = actual_b * k;
        if round.materialize_logits && stoch_drafts.is_none() {
            let copy_stream = sess.copy_stream();
            if !copy_stream.is_null() && copy_stream != stream {
                let mtp = self.mtp_mut()?;
                ensure!(
                    n_drafts <= mtp.h_round_out.len(),
                    "h_round_out draft overflow"
                );
                mtp.draft_done_ev.record(stream)?;
                ops_mem::stream_wait_event(copy_stream, &mtp.draft_done_ev)?;
                let d_draft = DevicePtr::from_buf(&mtp.d_round_out);
                ops_mem::memcpy_d2h_slice_async(
                    &mut mtp.h_round_out[..n_drafts],
                    d_draft,
                    copy_stream,
                )?;
                mtp.draft_d2h_done_ev.record(copy_stream)?;
                mtp.draft_d2h_inflight = true;
                overlapped_draft_d2h = true;
            }
        }

        if use_graph {
            graph_cache.launch(
                spec_graph_key(MTP_VERIFY_GRAPH_BASE, eff_b, k, max_k),
                stream,
            )?;
        } else {
            self.run_mtp_verify_backbone(sess, comm, eff_b, k1, verify_max_kv, dst_stride, stream)?;
        }

        let d_hid = DevicePtr::from_buf(&self.scratch.d_hidden);
        let draft_out_cap = self.mtp_ref()?.draft_out_cap;
        if round.materialize_logits {
            let rows = actual_verify as i32;
            if (1..=M8_PACKED_MAX_TOKENS).contains(&rows)
                && (self.lm_head.is_sharded() || self.shared.ctx.rank == 0)
                && let Some(ref m8) = self.shared.weights.lm_head_m8
            {
                forward_m8_packed(
                    m8,
                    d_hid,
                    DeviceMutPtr::from_buf(&self.lm_head.d_logits),
                    rows,
                    stream,
                )?;
            } else {
                let (ws, ws_b) = (
                    DeviceMutPtr::from_buf(&self.scratch.d_workspace),
                    self.scratch.d_workspace.len(),
                );
                self.lm_head
                    .project_logits_only(sess, d_hid, rows, ws, ws_b, 32, 0, stream)?;
            }
            self.spec_timer.mark_after_verify(stream)?;
            if let Some(drafts) = stoch_drafts {
                return Ok((drafts, Vec::new()));
            }
            let mtp = self.mtp_mut()?;
            if overlapped_draft_d2h {
                mtp.draft_d2h_done_ev.sync()?;
                mtp.draft_d2h_inflight = false;
            } else {
                ensure!(
                    n_drafts <= mtp.h_round_out.len(),
                    "h_round_out draft overflow"
                );
                let d_draft = DevicePtr::from_buf(&mtp.d_round_out);
                ops_mem::memcpy_d2h_slice_async(&mut mtp.h_round_out[..n_drafts], d_draft, stream)?;
                ops_mem::stream_sync(stream)?;
            }
            return Ok((mtp.h_round_out[..n_drafts].to_vec(), Vec::new()));
        }

        let ver_out =
            DeviceMutPtr::from_buf_offset(&self.mtp_ref()?.d_round_out, draft_out_cap * 4);
        self.run_mtp_lm_head_argmax(sess, comm, d_hid, actual_verify as i32, ver_out, stream)?;

        // Overlapped in-round MTP_SYNC_GRAPH + single pinned D2H on copy_stream (eliminates
        // post-verify IPC stall & lets non-zero TP ranks stay 100% asynchronous).
        let sync_verify_on_host =
            self.shared.ctx.rank == 0 || comm.is_none() || !self.lm_head.is_sharded();
        if sync_verify_on_host {
            self.spec_timer.mark_after_verify(stream)?;
            self.mtp_ref()?.verify_lm_done_ev.record(stream)?;
        }

        let sync_key = spec_graph_key(MTP_SYNC_GRAPH_BASE, eff_b, k, max_k);
        let can_launch_sync_in_round =
            use_graph && self.lm_head.can_capture_argmax(comm) && graph_cache.has(sync_key);
        if can_launch_sync_in_round {
            let mtp = self.mtp_mut()?;
            ops_spec::mtp_greedy_prep_sync(
                DevicePtr::from_buf(&mtp.d_round_meta),
                DevicePtr::from_buf(&mtp.d_round_out),
                DeviceMutPtr::from_buf(&mtp.d_sync_meta),
                draft_out_cap as i32,
                eff_b as i32,
                k as i32,
                stream,
            )?;
            graph_cache.launch(sync_key, stream)?;
            mtp.sync_launched_in_round = true;
        }

        if !sync_verify_on_host {
            return Ok((Vec::new(), Vec::new()));
        }
        let d2h_stream = if can_launch_sync_in_round {
            sess.copy_stream()
        } else {
            stream
        };
        let (n_drafts, mtp) = (actual_b * k, self.mtp_mut()?);
        ensure!(
            draft_out_cap + actual_verify <= mtp.h_round_out.len(),
            "h_round_out overflow"
        );
        if can_launch_sync_in_round {
            ops_mem::stream_wait_event(d2h_stream, &mtp.verify_lm_done_ev)?;
        }
        let d_all = DevicePtr::from_buf(&mtp.d_round_out);
        ops_mem::memcpy_d2h_slice_async(
            &mut mtp.h_round_out[..draft_out_cap + actual_verify],
            d_all,
            d2h_stream,
        )?;
        mtp.verify_done_ev.record(d2h_stream)?;
        mtp.verify_done_ev.sync()?;
        Ok((
            mtp.h_round_out[..n_drafts].to_vec(),
            mtp.h_round_out[draft_out_cap..draft_out_cap + actual_verify].to_vec(),
        ))
    }

    pub(super) fn execute_mtp_sync_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        sync: &MtpSyncInput,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.mtp.is_none() || self.shared.weights.mtp.is_none() || sync.num_seqs <= 0 {
            return Ok(());
        }
        let actual_b = sync.num_seqs as usize;
        let (max_k, max_batch_mtp) = self.mtp_ref().map(|m| (m.steps, m.max_batch))?;
        let k = (sync.mtp_steps as usize).clamp(1, max_k);
        let k1 = k + 1;

        let (eff_b, max_kv_len, verify_used_graph) = {
            let mtp = self.mtp_mut()?;
            if mtp.sync_launched_in_round {
                mtp.sync_launched_in_round = false;
                return Ok(());
            }
            let cap = mtp.h_round_meta.len();
            let last_eff =
                (mtp.h_round_meta[cap - 3].max(actual_b as i32) as usize).min(max_batch_mtp);
            let last_kv = mtp.h_round_meta[cap - 2].max(k1 as i32);
            let last_g = mtp.h_round_meta[cap - 1] != 0;
            let eff_b = if last_g && sync.bucket_size == Some(last_eff) {
                last_eff
            } else {
                actual_b
            };
            let (total, slots_off, len) = (eff_b * k1, eff_b * k1 + eff_b, eff_b * k1 + 2 * eff_b);
            ensure!(len <= mtp.h_sync_meta.len(), "h_sync_meta overflow");
            let copy_len = (actual_b * k1).min(sync.sync_tokens.len());
            mtp.h_sync_meta[..copy_len].copy_from_slice(&sync.sync_tokens[..copy_len]);
            mtp.h_sync_meta[copy_len..total].fill(0);
            for b in 0..actual_b {
                mtp.h_sync_meta[total + b] = sync
                    .accept_indices
                    .get(b)
                    .copied()
                    .unwrap_or(0)
                    .clamp(0, k as i32);
                mtp.h_sync_meta[slots_off + b] = sync.mtp_seq_slots.get(b).copied().unwrap_or(-1);
            }
            mtp.h_sync_meta[total + actual_b..slots_off].fill(0);
            mtp.h_sync_meta[slots_off + actual_b..len].fill(-1);
            mtp.d_sync_meta
                .copy_from_host_slice(&mtp.h_sync_meta[..len], stream)?;
            (eff_b, last_kv, last_g)
        };

        let sync_key = spec_graph_key(MTP_SYNC_GRAPH_BASE, eff_b, k, max_k);
        if verify_used_graph
            && self.lm_head.can_capture_argmax(comm)
            && max_kv_len <= self.shared.graph_max_kv_len
            && sync.bucket_size == Some(eff_b)
            && graph_cache.has(sync_key)
        {
            graph_cache.launch(sync_key, stream)?;
            return Ok(());
        }
        let bt_cap = self.step_io.max_blocks_per_seq_cap as i32;
        self.run_mtp_sync_body(sess, comm, eff_b, k, max_kv_len, bt_cap, stream)
    }

    pub(super) fn prepare_mtp_draft_capture_impl(
        &mut self,
        _s: &Session,
        b: usize,
        st: OnecatStream,
    ) -> Result<()> {
        let k = self.active_capture_k()?;
        self.upload_mtp_bt_and_t2s(None, 0, b, k + 1, false, st)?;
        let bs = self.shared.dsa_kv.block_size.max(1);
        let dummy_gdn = self.shared.gdn_pool.phys_dummy_slot;
        let row_b = (self.shared.ctx.hidden_size as usize) * 2;
        let (dummy_slot, off) = (
            self.shared.dsa_kv.virtual_dummy_block * bs,
            round_meta_offsets(b, k),
        );
        let mtp = self.mtp_mut()?;
        ensure!(
            off.total_len + 3 <= mtp.h_round_meta.len(),
            "capture h_round_meta overflow"
        );
        Self::fill_dummy_round_meta_tail(mtp, off, 0, b, k, bs, dummy_slot, dummy_gdn);
        mtp.d_round_meta
            .copy_from_host_slice(&mtp.h_round_meta[..off.total_len], st)?;
        ops_mem::memset_async(DeviceMutPtr::from_buf(&mtp.d_draft_h_in), 0, b * row_b, st)
    }

    pub(super) fn forward_mtp_draft_prepared_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        b: usize,
        st: OnecatStream,
    ) -> Result<()> {
        let k = self.active_capture_k()?;
        let bt = self.step_io.max_blocks_per_seq_cap as i32;
        self.run_mtp_draft_steps(sess, comm, b, k, self.shared.graph_max_kv_len, bt, true, st)
    }

    pub(super) fn prepare_mtp_verify_capture_impl(
        &mut self,
        sess: &Session,
        b: usize,
        st: OnecatStream,
    ) -> Result<()> {
        self.prepare_mtp_draft_capture_impl(sess, b, st)?;
        let k = self.active_capture_k()?;
        self.upload_mtp_bt_and_t2s(None, 0, b, k + 1, true, st)?;
        let ctrl = self.mtp_ctrl_ptrs(b)?;
        ops_spec::mtp_prep_round(&self.prep_round_desc(self.mtp_ref()?, &ctrl, b, k), st)
    }

    pub(super) fn forward_mtp_verify_prepared_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        b: usize,
        st: OnecatStream,
    ) -> Result<()> {
        let k = self.active_capture_k()?;
        let bt = self.step_io.max_blocks_per_seq_cap as i32;
        self.run_mtp_verify_backbone(sess, comm, b, k + 1, self.shared.graph_max_kv_len, bt, st)
    }

    pub(super) fn prepare_mtp_sync_capture_impl(
        &mut self,
        sess: &Session,
        b: usize,
        st: OnecatStream,
    ) -> Result<()> {
        self.prepare_mtp_verify_capture_impl(sess, b, st)?;
        let mtp = self.mtp_mut()?;
        let k = mtp.capture_k.clamp(1, mtp.steps.max(1));
        let (slots_off, len) = (b * (k + 1) + b, b * (k + 1) + 2 * b);
        ensure!(len <= mtp.h_sync_meta.len(), "capture h_sync_meta overflow");
        mtp.h_sync_meta[..slots_off].fill(0);
        mtp.h_sync_meta[slots_off..len].fill(-1);
        mtp.d_sync_meta
            .copy_from_host_slice(&mtp.h_sync_meta[..len], st)?;
        Ok(())
    }

    /// Gathers exact accepted token positions `d_positions[b * k1 + accept[b]] -> ctrl.d_pos[b]`
    /// on GPU (100% CUDA-Graph safe, exact for all `pos >= 0` including `pos == 0`).
    fn compact_mtp_sync_positions(
        &self,
        ctrl: &MtpCtrlPtrs,
        eff_b: usize,
        k1: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let total = eff_b * k1;
        let wide_b = (total * 16).next_multiple_of(256);
        ensure!(
            wide_b + eff_b * 16 <= self.scratch.d_update_tmp.len(),
            "d_update_tmp too small for MTP sync position compaction"
        );
        let tmp_w = DeviceMutPtr::from_buf(&self.scratch.d_update_tmp);
        let tmp_g = DeviceMutPtr::from_buf_offset(&self.scratch.d_update_tmp, wide_b);
        let cp = |src, dst, rows, ss, ds| {
            ops_tensor::tensor_slice_copy_fp16(
                &OnecatSliceCopyDesc {
                    src,
                    dst,
                    num_rows: rows,
                    copy_cols: 2,
                    src_stride: ss,
                    src_col_off: 0,
                    dst_stride: ds,
                    dst_col_off: 0,
                },
                stream,
            )
        };
        cp(
            self.step_io.d_positions.as_ptr(),
            tmp_w.as_mut_ptr(),
            total as i32,
            2,
            8,
        )?;
        ops_tensor::gather_rows_fp16(
            tmp_w.as_const(),
            ctrl.d_accept.as_const(),
            tmp_g,
            eff_b as i32,
            k1 as i32,
            8,
            stream,
        )?;
        cp(tmp_g.as_ptr(), ctrl.d_pos.as_mut_ptr(), eff_b as i32, 8, 2)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_mtp_sync_body(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        eff_b: usize,
        k: usize,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let (mtp, ctrl) = (self.mtp_ref()?, self.mtp_ctrl_ptrs(eff_b)?);
        let (k1, total, h) = (k + 1, eff_b * (k + 1), self.shared.ctx.hidden_size);
        // Reuse `step_io.d_token_ids` (sized >= eff_b*(k+1)) since Verify already consumed it.
        ops_spec::mtp_prep_sync(
            DevicePtr::from_buf(&mtp.d_sync_meta),
            DeviceMutPtr::from_buf(&self.step_io.d_token_ids),
            ctrl.d_accept,
            total as i32,
            eff_b as i32,
            stream,
        )?;
        let full_dims = (
            eff_b as i32,
            total as i32,
            k1 as i32,
            max_kv_len,
            max_blocks_per_seq,
        );
        let kv_args = MtpStepArgs::from_step_io(
            &self.step_io,
            DevicePtr::from_buf(&mtp.d_verify_hidden),
            DeviceMutPtr::from_buf(&mtp.d_x),
            full_dims,
        );
        if k == 0 {
            let step_args = MtpStepArgs {
                out: DeviceMutPtr::from_buf(&mtp.d_draft_h_out),
                ..kv_args
            };
            self.forward_mtp_step(sess, comm, &step_args, stream)?;
        } else {
            // 1. Populate MTP KV + INT8 indexer cache for verify tokens & produce `d_x`/`d_norm1`.
            self.exec_view().forward_mtp_kv_only(
                sess,
                comm,
                &kv_args,
                &mtp.d_eh_cat,
                &mtp.d_x,
                stream,
            )?;
            // 2. Compact final-accepted rows (`b*(k+1) + j_acc -> b`) so DSA readout, 512E MoE,
            //    and AR run on ONLY `eff_b` rows instead of `eff_b*(k+1)` (4x less compute at K=3).
            ops_spec::mtp_compact_sync_rows(
                &MtpCompactSyncArgs {
                    q_inout: DeviceMutPtr::from_buf(&self.scratch.d_norm1),
                    gate_inout: DeviceMutPtr::null(),
                    residual_inout: DeviceMutPtr::from_buf(&mtp.d_x),
                    verify_seq_lens: DevicePtr::from_buf(&self.step_io.d_seq_lens),
                    accept_indices: ctrl.d_accept.as_const(),
                    out_sync_seq_lens: ctrl.d_seq_lens,
                    out_sync_q_start: ctrl.d_q_start,
                    eff_b: eff_b as i32,
                    k: k as i32,
                    q_dim: h,
                    hidden_size: h,
                },
                stream,
            )?;
            self.compact_mtp_sync_positions(&ctrl, eff_b, k1, stream)?;
            // 3. Run DSA readout + 512E LatentMoE + mtp.norm on ONLY `eff_b` compacted rows,
            //    writing directly to `mtp.d_draft_h_out` (idempotently rewriting `j_acc` KV slot).
            let compact_args = MtpStepArgs {
                tok: DevicePtr::null(),
                hid: DevicePtr::null(),
                bt: DevicePtr::from_buf(&self.step_io.d_block_table),
                t2s: ctrl.d_q_start.as_const(),
                pos: ctrl.d_pos.as_const(),
                sl: ctrl.d_seq_lens.as_const(),
                out: DeviceMutPtr::from_buf(&mtp.d_draft_h_out),
                dims: (
                    eff_b as i32,
                    eff_b as i32,
                    1,
                    max_kv_len,
                    max_blocks_per_seq,
                ),
            };
            let mtp_sc = MtpStepScratch {
                d_eh_cat: &mtp.d_eh_cat,
                d_x: &mtp.d_x,
                d_res: &mtp.d_res,
            };
            self.exec_view().forward_mtp_post_prologue(
                sess,
                comm,
                &compact_args,
                &mtp_sc,
                stream,
            )?;
        }
        self.run_mtp_lm_head_argmax(
            sess,
            comm,
            DevicePtr::from_buf(&mtp.d_draft_h_out),
            eff_b as i32,
            ctrl.d_next_tok,
            stream,
        )?;
        let commit = OnecatMtpCommitSyncDesc {
            sync_meta: DevicePtr::from_buf(&mtp.d_sync_meta).as_typed_ptr::<i32>(),
            d_last_hidden: mtp.d_draft_h_out.as_ptr(),
            mtp_d_draft_next_tok: ctrl.d_next_tok.as_const().as_typed_ptr::<i32>(),
            mtp_d_seq_hidden: mtp.d_hidden_slots.as_mut_ptr(),
            mtp_d_seq_draft0: DeviceMutPtr::from_buf(&mtp.d_draft0_tokens)
                .as_typed_mut_ptr::<i32>(),
            slots_offset: (total + eff_b) as i32,
            actual_b: eff_b as i32,
            hidden_size: h,
        };
        ops_spec::mtp_commit_sync(&commit, stream)
    }

    pub(super) fn forward_mtp_sync_prepared_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        b: usize,
        st: OnecatStream,
    ) -> Result<()> {
        let k = self.active_capture_k()?;
        let bt = self.step_io.max_blocks_per_seq_cap as i32;
        self.run_mtp_sync_body(sess, comm, b, k, self.shared.graph_max_kv_len, bt, st)
    }
}
