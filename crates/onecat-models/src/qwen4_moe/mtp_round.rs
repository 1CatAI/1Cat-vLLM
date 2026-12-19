// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Standalone Qwen4 / Flash-Next (dmtp/MTP-5) & Qwen3.5/3.6-MoE MTP
// zero-sync K-step autoregressive draft + Split/Short Target Verify + overlapped sync (safe Rust).

use anyhow::{Result, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::spec as ops_spec;
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, GraphCache, OnecatStream, Session};

use crate::{
    MTP_DRAFT_GRAPH_BASE, MTP_SYNC_GRAPH_BASE, MTP_VERIFY_GRAPH_BASE, MtpRoundInput, spec_graph_key,
};

use super::Qwen4MoeRank;

#[cfg(test)]
#[path = "mtp_tests.rs"]
mod tests;

/// Exact element offsets inside `Qwen4MtpState::h_round_meta` / `d_round_meta` matching the
/// C ABI layout of `onecat_mtp_prep_round`, `onecat_mtp_advance_draft`, and
/// `onecat_mtp_greedy_prep_sync`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct MtpRoundMetaOffsets {
    pub(super) verify_toks: usize,
    pub(super) v_tok: usize,
    pub(super) v_pos: usize,
    pub(super) v_slot: usize,
    pub(super) v_out_ss: usize,
    pub(super) v_seq: usize,
    pub(super) v_qs: usize,
    pub(super) v_ss: usize,
    pub(super) seq_slots: usize,
    pub(super) d_pos: usize,
    pub(super) d_slot: usize,
    pub(super) d_seq: usize,
    pub(super) total_len: usize,
}

#[inline]
pub(super) fn mtp_round_meta_offsets(eff_b: usize, k: usize) -> MtpRoundMetaOffsets {
    let k1 = k + 1;
    let verify_toks = eff_b * k1;
    let v_tok = 0usize;
    let v_pos = verify_toks;
    let v_slot = 2 * verify_toks;
    let v_out_ss = 3 * verify_toks;
    let v_seq = 4 * verify_toks;
    let v_qs = v_seq + eff_b;
    let v_ss = v_qs + eff_b + 1;
    let seq_slots = v_ss + eff_b;
    let draft_stride = if k > 1 { (k - 1) * eff_b } else { 0 };
    let d_pos = seq_slots + eff_b;
    let d_slot = d_pos + draft_stride;
    let d_seq = d_slot + draft_stride;
    let total_len = d_seq + draft_stride;
    MtpRoundMetaOffsets {
        verify_toks,
        v_tok,
        v_pos,
        v_slot,
        v_out_ss,
        v_seq,
        v_qs,
        v_ss,
        seq_slots,
        d_pos,
        d_slot,
        d_seq,
        total_len,
    }
}

/// Computes the minimal half-open `[lo, hi)` slice of `src` that differs from the previously
/// uploaded active-prefix block_table row `cached[..prev_len]`.
#[inline]
pub(super) fn compute_bt_row_diff(cached: &[i32], prev_len: usize, src: &[i32]) -> (usize, usize) {
    let row_len = src.len();
    if prev_len == 0 || prev_len > row_len {
        return (0, row_len);
    }
    let prefix = &cached[..prev_len];
    if prefix == &src[..prev_len] {
        return (prev_len, row_len);
    }
    let mut lo = 0usize;
    while lo < prev_len && prefix[lo] == src[lo] {
        lo += 1;
    }
    let mut hi = row_len;
    if row_len == prev_len {
        while hi > lo && prefix[hi - 1] == src[hi - 1] {
            hi -= 1;
        }
    }
    (lo, hi)
}

/// Returns the index into `round.verify_slot_mapping` for autoregressive draft step `step`
/// (`1..k`) at position `base_kv_len + (step - 1)`.
#[inline]
pub(super) fn draft_step_kv_slot_index(seq_idx: usize, k1: usize, step: usize) -> usize {
    seq_idx * k1 + (step - 1)
}

impl Qwen4MoeRank {
    /// Full standalone MTP step with explicit `rope_positions_ptr`, `out_state_slots_ptr`,
    /// and 1-hop TP4 P2P-LL HCX acceleration.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_mtp_step_core_ex(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        layer_idx: usize,
        token_ids_ptr: DevicePtr,
        in_hidden_ptr: DevicePtr,
        positions_ptr: DevicePtr,
        rope_positions_ptr: DevicePtr,
        slot_mapping_ptr: DevicePtr,
        seq_lens_ptr: DevicePtr,
        seq_lens_cb_ptr: DevicePtr,
        tok_to_seq_ptr: DevicePtr,
        q_start_ptr: DevicePtr,
        state_slots_ptr: DevicePtr,
        out_state_slots_ptr: DevicePtr,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let mtp = self.mtp_ref()?;
        let mtp_sc = mtp.step_scratch_ref();
        let p2p_ll = self.lm_head.p2p_ll_handle();
        self.exec_view(false).forward_mtp_step_core_ex(
            sess,
            comm,
            p2p_ll,
            &mtp.shared,
            &mtp_sc,
            layer_idx,
            token_ids_ptr,
            in_hidden_ptr,
            positions_ptr,
            rope_positions_ptr,
            slot_mapping_ptr,
            seq_lens_ptr,
            seq_lens_cb_ptr,
            tok_to_seq_ptr,
            q_start_ptr,
            state_slots_ptr,
            out_state_slots_ptr,
            num_seqs,
            num_tokens,
            max_q_len,
            max_kv_len,
            max_blocks_per_seq,
            stream,
        )
    }

    /// Executes one K-step standalone MTP Draft + Target Verify round with:
    /// - Per-row active-prefix incremental `block_table` diff (0-4B steady-state H2D)
    /// - Zero mid-round host sync (GPU-side `mtp_prep_round` / `mtp_advance_draft` +
    ///   Split-Verify Layer-0/PLE overlap when PLE is enabled, direct chain when PLE is absent)
    /// - Lossless INT4/INT8-QPN Target Verify greedy argmax
    /// - Overlapped in-round `MTP_SYNC_GRAPH` via `mtp_greedy_prep_sync` + single pinned D2H
    /// - Optional zero-overhead CUDA Event pure-GPU `draft_us` / `verify_us` timing
    pub(super) fn execute_mtp_round_dmtp(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        round: &MtpRoundInput,
        bucket_size: Option<usize>,
        stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        self.step_io.has_active_mrope = false;
        let has_rope_delta = round.rope_pos_deltas.iter().any(|&d| d != 0);
        self.has_rope_pos_delta = has_rope_delta;

        let actual_b = round.num_seqs as usize;
        if actual_b == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let (max_k, max_batch_mtp, draft_out_cap) = {
            let mtp = self.mtp_ref()?;
            (mtp.shared.steps, mtp.shared.max_batch, mtp.draft_out_cap)
        };
        let k = (round.mtp_steps as usize).clamp(1, max_k);
        let k1 = k + 1;
        let use_graph = !has_rope_delta
            && self.can_capture_mtp_lm_head(comm)
            && bucket_size.is_some_and(|b| {
                b <= max_batch_mtp
                    && graph_cache.has(spec_graph_key(MTP_DRAFT_GRAPH_BASE, b, k, max_k))
                    && graph_cache.has(spec_graph_key(MTP_VERIFY_GRAPH_BASE, b, k, max_k))
            });
        let eff_b = if use_graph {
            bucket_size.unwrap_or(actual_b)
        } else {
            actual_b
        };
        ensure!(
            actual_b <= eff_b && eff_b <= max_batch_mtp,
            "invalid MTP batch size actual_b={actual_b} eff_b={eff_b} max_batch={max_batch_mtp}"
        );
        let draft_key = spec_graph_key(MTP_DRAFT_GRAPH_BASE, eff_b, k, max_k);
        let verify_key = spec_graph_key(MTP_VERIFY_GRAPH_BASE, eff_b, k, max_k);
        let sync_key = spec_graph_key(MTP_SYNC_GRAPH_BASE, eff_b, k, max_k);
        let sub_key = spec_graph_key(0, eff_b, k, max_k) as usize;
        let verify_tokens = eff_b * k1;
        let actual_verify_tokens = actual_b * k1;
        let off = mtp_round_meta_offsets(eff_b, k);

        let src_stride = (round.max_blocks_per_seq as usize).max(1);
        let dst_stride = if use_graph {
            self.step_io.max_blocks_per_seq_cap
        } else {
            src_stride.min(self.step_io.max_blocks_per_seq_cap)
        };
        let block_size_i32 = self.shared.kv_arena.block_size;
        let block_size = (block_size_i32 as usize).max(1);
        let dummy_kv = self.shared.kv_arena.dummy_block;
        let dummy_slot = dummy_kv * block_size_i32;
        let dummy_gdn = self.shared.gdn_pool.dummy_slot;
        let phys_dummy_gdn = self.shared.gdn_pool.phys_dummy_slot;

        // 1. Incremental per-row active-prefix block_table diff + coalesced round/verify/draft H2D
        let mut draft_rope_steps = if has_rope_delta && k > 1 {
            Some(vec![vec![0i32; eff_b]; k - 1])
        } else {
            None
        };
        let mut verify_rope_pos = if has_rope_delta {
            Some(vec![0i32; verify_tokens])
        } else {
            None
        };

        let use_gdn_replay = self.shared.gdn_pool.verify_replay_enabled()
            && eff_b <= self.shared.gdn_pool.rbuf_nmax()
            && k1 <= 8;
        self.shared.gdn_pool.begin_verify_round_shared(k1);
        {
            let mtp = self
                .mtp
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("Qwen4 standalone MTP state not initialized"))?;
            mtp.sync_launched_in_round = false;

            if mtp.last_uploaded_bt_stride != dst_stride {
                mtp.last_uploaded_bt_row_lens.fill(0);
                mtp.last_uploaded_bt_stride = dst_stride;
            }
            let needed_bt = eff_b * dst_stride;
            if mtp.last_uploaded_bt.len() < needed_bt {
                mtp.last_uploaded_bt.resize(needed_bt, 0);
            }
            if mtp.last_uploaded_bt_row_lens.len() < eff_b {
                mtp.last_uploaded_bt_row_lens.resize(eff_b, 0);
            }
            let dummy_row = [dummy_kv];
            for b in 0..eff_b {
                let src_row: &[i32] = if b < actual_b {
                    let seq_kv_len = round.base_kv_lens[b] + k1 as i32;
                    let active_blocks = (seq_kv_len.max(1) as usize).div_ceil(block_size);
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
                let prev_len = mtp.last_uploaded_bt_row_lens[b];
                let cached = &mtp.last_uploaded_bt[row_off..row_off + prev_len.min(row_len)];
                let (diff_lo, diff_hi) = compute_bt_row_diff(cached, prev_len, src_row);
                if diff_lo < diff_hi {
                    let pinned_diff =
                        &mut self.step_io.h_pad_block_table[row_off + diff_lo..row_off + diff_hi];
                    pinned_diff.copy_from_slice(&src_row[diff_lo..diff_hi]);
                    ops_mem::memcpy_h2d_slice_async(
                        DeviceMutPtr::from_buf_offset(
                            &self.step_io.d_block_table,
                            (row_off + diff_lo) * 4,
                        ),
                        pinned_diff,
                        stream,
                    )?;
                    mtp.last_uploaded_bt[row_off + diff_lo..row_off + diff_hi]
                        .copy_from_slice(&src_row[diff_lo..diff_hi]);
                    mtp.last_uploaded_bt_row_lens[b] = row_len;
                }
            }

            // Pack coalesced `h_round_meta` + pinned Qwen4 verify/draft aux arrays
            for b in 0..actual_b {
                let slot = round.mtp_seq_slots[b];
                ensure!(
                    slot >= 0 && (slot as usize) < max_batch_mtp,
                    "mtp_seq_slots[{b}]={slot} out of 0..{max_batch_mtp}"
                );
                let base = round.base_kv_lens[b];
                let delta = round.rope_pos_deltas.get(b).copied().unwrap_or(0);
                let v_seq = base + (k1 as i32);
                mtp.h_round_meta[off.v_seq + b] = v_seq;
                mtp.h_round_meta[off.v_qs + b] = (b * k1) as i32;
                mtp.h_round_meta[off.v_ss + b] = round.state_slots[b];
                mtp.h_round_meta[off.seq_slots + b] = slot;
                mtp.h_ver_seq_lens_cb[b] = v_seq / 4;
                mtp.h_draft_tok_to_seq[b] = b as i32;
                let out_slice = &round.out_state_slots[b * k1..(b + 1) * k1];
                let (phys, rlen, rmap) = self.shared.gdn_pool.prepare_verify_seq_shared(
                    round.state_slots[b],
                    slot,
                    out_slice,
                    use_gdn_replay,
                );
                mtp.h_ver_gdn_slots[b] = phys;
                mtp.h_ver_rlen[b] = rlen;
                mtp.h_ver_rmap[b] = rmap;
                for j in 0..k1 {
                    let idx = b * k1 + j;
                    mtp.h_round_meta[off.v_tok + idx] = if j == 0 {
                        round.last_accepted_tokens[b]
                    } else {
                        0
                    };
                    mtp.h_round_meta[off.v_pos + idx] = base + (j as i32);
                    mtp.h_round_meta[off.v_slot + idx] = round.verify_slot_mapping[idx];
                    mtp.h_round_meta[off.v_out_ss + idx] = round.out_state_slots[idx];
                    mtp.h_ver_tok_to_seq[idx] = b as i32;
                    if let Some(ref mut v_rope) = verify_rope_pos {
                        v_rope[idx] = (base + delta + (j as i32)).max(0);
                    }
                }
            }
            for b in actual_b..eff_b {
                mtp.h_round_meta[off.v_seq + b] = k1 as i32;
                mtp.h_round_meta[off.v_qs + b] = (b * k1) as i32;
                mtp.h_round_meta[off.v_ss + b] = dummy_gdn;
                mtp.h_round_meta[off.seq_slots + b] = -1;
                mtp.h_ver_seq_lens_cb[b] = (k1 as i32) / 4;
                mtp.h_ver_gdn_slots[b] = phys_dummy_gdn;
                mtp.h_ver_rlen[b] = 0;
                mtp.h_ver_rmap[b] = -1;
                mtp.h_draft_tok_to_seq[b] = b as i32;
                for j in 0..k1 {
                    let idx = b * k1 + j;
                    mtp.h_round_meta[off.v_tok + idx] = 0;
                    mtp.h_round_meta[off.v_pos + idx] = j as i32;
                    mtp.h_round_meta[off.v_slot + idx] =
                        dummy_slot + (j as i32).min(block_size_i32 - 1);
                    mtp.h_round_meta[off.v_out_ss + idx] = dummy_gdn;
                    mtp.h_ver_tok_to_seq[idx] = b as i32;
                    if let Some(ref mut v_rope) = verify_rope_pos {
                        v_rope[idx] = j as i32;
                    }
                }
            }
            mtp.h_round_meta[off.v_qs + eff_b] = verify_tokens as i32;

            for step in 1..k {
                let s_off = (step - 1) * eff_b;
                for b in 0..actual_b {
                    let base = round.base_kv_lens[b];
                    let delta = round.rope_pos_deltas.get(b).copied().unwrap_or(0);
                    let pos = (base + (step as i32) - 1).max(0);
                    let sl = base + (step as i32);
                    mtp.h_round_meta[off.d_pos + s_off + b] = pos;
                    mtp.h_round_meta[off.d_slot + s_off + b] =
                        round.verify_slot_mapping[draft_step_kv_slot_index(b, k1, step)];
                    mtp.h_round_meta[off.d_seq + s_off + b] = sl;
                    mtp.h_draft_seq_lens_cb[s_off + b] = sl / 4;
                    mtp.h_draft_in_ss[s_off + b] = if step == 1 {
                        round.state_slots[b]
                    } else {
                        round.out_state_slots[b * k1 + (step - 2)]
                    };
                    mtp.h_draft_out_ss[s_off + b] = round.out_state_slots[b * k1 + (step - 1)];
                    if let Some(ref mut steps_rope) = draft_rope_steps {
                        steps_rope[step - 1][b] = (base + delta + (step as i32) - 1).max(0);
                    }
                }
                for b in actual_b..eff_b {
                    mtp.h_round_meta[off.d_pos + s_off + b] = 0;
                    mtp.h_round_meta[off.d_slot + s_off + b] = dummy_slot;
                    mtp.h_round_meta[off.d_seq + s_off + b] = 1;
                    mtp.h_draft_seq_lens_cb[s_off + b] = 0;
                    mtp.h_draft_in_ss[s_off + b] = dummy_gdn;
                    mtp.h_draft_out_ss[s_off + b] = -1;
                    if let Some(ref mut steps_rope) = draft_rope_steps {
                        steps_rope[step - 1][b] = 0;
                    }
                }
            }

            mtp.d_round_meta
                .copy_from_host_slice(&mtp.h_round_meta[..off.total_len], stream)?;
            self.d_seq_lens_cblocks
                .copy_from_host_slice(&mtp.h_ver_seq_lens_cb[..eff_b], stream)?;
            self.step_io
                .d_token_to_seq
                .copy_from_host_slice(&mtp.h_ver_tok_to_seq[..verify_tokens], stream)?;
            self.d_gdn_state_slots
                .copy_from_host_slice(&mtp.h_ver_gdn_slots[..eff_b], stream)?;
            mtp.d_gdn_replay_lens
                .copy_from_host_slice(&mtp.h_ver_rlen[..eff_b], stream)?;
            mtp.d_gdn_rmap
                .copy_from_host_slice(&mtp.h_ver_rmap[..eff_b], stream)?;
            if k > 1 {
                let n_draft = (k - 1) * eff_b;
                mtp.d_tok_to_seq
                    .copy_from_host_slice(&mtp.h_draft_tok_to_seq[..eff_b], stream)?;
                mtp.d_seq_lens_cb
                    .copy_from_host_slice(&mtp.h_draft_seq_lens_cb[..n_draft], stream)?;
                mtp.d_draft_in_ss
                    .copy_from_host_slice(&mtp.h_draft_in_ss[..n_draft], stream)?;
                mtp.d_draft_out_ss
                    .copy_from_host_slice(&mtp.h_draft_out_ss[..n_draft], stream)?;
            }
        }

        let use_split_verify = use_graph
            && self.shared.use_hc
            && self.shared.ple.as_ref().is_some_and(|p| p.layer_idx == 1)
            && self.shared.layers.len() > 1
            && {
                let mtp = self.mtp_ref()?;
                mtp.verify_l0_graphs.has_bucket(sub_key)
                    && mtp.long_verify_l1_n_graphs.has_bucket(sub_key)
            };
        let use_short_graph = use_graph
            && self.shared.qsa_indexer_budget > 0
            && self.shared.graph_max_kv_len > self.shared.qsa_indexer_budget
            && (round.max_kv_len + (k1 as i32)) <= self.shared.qsa_indexer_budget;

        // 2. Draft + Target Verify (zero mid-round host sync when PLE is absent or Split-Verify active!)
        let mut drafts_on_host = false;
        self.spec_timer.mark_start(sess, stream)?;
        if use_graph {
            graph_cache.launch(draft_key, stream)?;
        } else {
            self.run_mtp_draft_steps_dmtp(
                sess,
                comm,
                eff_b,
                k,
                round.max_kv_len,
                dst_stride as i32,
                false,
                draft_rope_steps.as_deref(),
                stream,
            )?;
        }
        self.spec_timer.mark_after_draft(stream)?;

        if let Some(ref v_rope) = verify_rope_pos {
            self.d_rope_positions.copy_from_host_slice(v_rope, stream)?;
        }

        if use_split_verify {
            let copy_stream = sess.copy_stream();
            {
                let mtp = self.mtp_mut()?;
                mtp.draft_ids_ready_ev.record(stream)?;
                mtp.verify_l0_graphs.launch_bucket(sub_key, stream)?;
                ops_mem::stream_wait_event(copy_stream, &mtp.draft_ids_ready_ev)?;
                ops_mem::memcpy_d2h_slice_async(
                    &mut mtp.h_round_out[..actual_b * k],
                    DevicePtr::from_buf(&mtp.d_round_out),
                    copy_stream,
                )?;
            }
            if let (Some(mtp), Some(ple), Some(ple_scratch)) = (
                self.mtp.as_ref(),
                self.shared.ple.as_deref(),
                self.ple_scratch.as_mut(),
            ) {
                ple.prepare_split_verify_embeddings(
                    ple_scratch,
                    &round.last_accepted_tokens[..actual_b],
                    &mtp.h_round_meta[off.v_ss..off.v_ss + eff_b],
                    &mtp.h_round_meta[off.v_out_ss..off.v_out_ss + verify_tokens],
                    actual_b,
                    eff_b,
                    k,
                    copy_stream,
                    || {
                        ops_mem::stream_sync(copy_stream)?;
                        Ok(&mtp.h_round_out[..actual_b * k])
                    },
                )?;
            } else {
                ops_mem::stream_sync(copy_stream)?;
            }
            if let (Some(mtp), Some(fe), Some(fe_scratch)) = (
                self.mtp.as_ref(),
                self.shared.foreign_engram.as_deref(),
                self.foreign_engram_scratch.as_mut(),
            ) {
                fe.prepare_split_verify_rows(
                    fe_scratch,
                    &round.last_accepted_tokens[..actual_b],
                    &mtp.h_round_out[..actual_b * k],
                    &mtp.h_round_meta[off.v_ss..off.v_ss + eff_b],
                    &mtp.h_round_meta[off.v_out_ss..off.v_out_ss + verify_tokens],
                    actual_b,
                    eff_b,
                    k,
                    copy_stream,
                )?;
            }
            drafts_on_host = true;
            if let Some(ref ple_scratch) = self.ple_scratch
                && ple_scratch.pending_async_wait.replace(false)
            {
                ops_mem::stream_wait_event(stream, &ple_scratch.h2d_done)?;
            }
            if let Some(ref fe_scratch) = self.foreign_engram_scratch {
                fe_scratch.wait_all_pending(stream)?;
            }
            let mtp = self.mtp_ref()?;
            if use_short_graph && mtp.short_verify_l1_n_graphs.has_bucket(sub_key) {
                mtp.short_verify_l1_n_graphs
                    .launch_bucket(sub_key, stream)?;
            } else {
                mtp.long_verify_l1_n_graphs.launch_bucket(sub_key, stream)?;
            }
        } else {
            if self.shared.ple.is_some() || self.shared.foreign_engram.is_some() {
                {
                    let mtp = self.mtp_mut()?;
                    ops_mem::memcpy_d2h_slice_async(
                        &mut mtp.h_round_out[..actual_b * k],
                        DevicePtr::from_buf(&mtp.d_round_out),
                        stream,
                    )?;
                    ops_mem::stream_sync(stream)?;
                }
                drafts_on_host = true;
                let mut v_tokens = vec![0i32; verify_tokens];
                {
                    let mtp = self.mtp_ref()?;
                    for b in 0..actual_b {
                        v_tokens[b * k1] = round.last_accepted_tokens[b];
                        v_tokens[b * k1 + 1..b * k1 + 1 + k]
                            .copy_from_slice(&mtp.h_round_out[b * k..(b + 1) * k]);
                    }
                }
                if let (Some(mtp), Some(ple), Some(ple_scratch)) = (
                    self.mtp.as_ref(),
                    self.shared.ple.as_deref(),
                    self.ple_scratch.as_mut(),
                ) {
                    let (ple_stream, ple_async) = if use_graph {
                        (stream, false)
                    } else {
                        (sess.copy_stream(), true)
                    };
                    ple.prepare_batch_embeddings(
                        ple_scratch,
                        &v_tokens,
                        &mtp.h_round_meta[off.v_qs..off.v_qs + eff_b + 1],
                        &mtp.h_round_meta[off.v_ss..off.v_ss + eff_b],
                        Some(&mtp.h_round_meta[off.v_out_ss..off.v_out_ss + verify_tokens]),
                        eff_b,
                        verify_tokens,
                        stream,
                        ple_stream,
                        ple_async,
                    )?;
                }
                if let (Some(mtp), Some(fe), Some(fe_scratch)) = (
                    self.mtp.as_ref(),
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
                        &v_tokens,
                        &mtp.h_round_meta[off.v_qs..off.v_qs + eff_b + 1],
                        &mtp.h_round_meta[off.v_ss..off.v_ss + eff_b],
                        Some(&mtp.h_round_meta[off.v_out_ss..off.v_out_ss + verify_tokens]),
                        eff_b,
                        verify_tokens,
                        stream,
                        fe_stream,
                        fe_async,
                    )?;
                }
            }
            if use_short_graph && self.mtp_ref()?.short_verify_graphs.has_bucket(sub_key) {
                if let Some(ref ple_scratch) = self.ple_scratch
                    && ple_scratch.pending_async_wait.replace(false)
                {
                    ops_mem::stream_wait_event(stream, &ple_scratch.h2d_done)?;
                }
                if let Some(ref fe_scratch) = self.foreign_engram_scratch {
                    fe_scratch.wait_all_pending(stream)?;
                }
                self.mtp_ref()?
                    .short_verify_graphs
                    .launch_bucket(sub_key, stream)?;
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
                let out_ss_ptr = DevicePtr::from_buf(&self.mtp_ref()?.d_out_state_slots);
                self.forward_target_layers(
                    sess,
                    comm,
                    eff_b as i32,
                    verify_tokens as i32,
                    k1 as i32,
                    round.max_kv_len + (k1 as i32),
                    dst_stride as i32,
                    out_ss_ptr,
                    false,
                    stream,
                )?;
                self.copy_verify_target_hidden_dmtp(verify_tokens, stream)?;
            }
        }

        {
            let mtp = self.mtp_mut()?;
            mtp.last_verify_max_kv_len = round.max_kv_len + (k1 as i32);
            mtp.last_verify_max_blocks_per_seq = dst_stride as i32;
            mtp.last_verify_k = k;
            mtp.last_verify_eff_b = eff_b;
            mtp.last_verify_used_graph = use_graph;
        }

        // 3. Target LM Head (exact FP16 logits for stochastic/grammar OR lossless QPN8-certify greedy)
        if round.materialize_logits {
            self.lm_head.project_logits_only(
                sess,
                DevicePtr::from_buf(&self.scratch.d_hidden),
                actual_verify_tokens as i32,
                DeviceMutPtr::from_buf(&self.scratch.d_workspace),
                self.scratch.d_workspace.len(),
                8,
                0,
                stream,
            )?;
            self.spec_timer.mark_after_verify(stream)?;
            let mtp = self.mtp_mut()?;
            if !drafts_on_host {
                ops_mem::memcpy_d2h_slice_async(
                    &mut mtp.h_round_out[..actual_b * k],
                    DevicePtr::from_buf(&mtp.d_round_out),
                    stream,
                )?;
                ops_mem::stream_sync(stream)?;
            }
            return Ok((mtp.h_round_out[..actual_b * k].to_vec(), Vec::new()));
        }

        let ver_out_ptr =
            DeviceMutPtr::from_buf_offset(&self.mtp_ref()?.d_round_out, draft_out_cap * 4);
        self.lm_head.run_qpn8_certify_argmax(
            sess,
            comm,
            DevicePtr::from_buf(&self.scratch.d_hidden),
            actual_verify_tokens as i32,
            ver_out_ptr,
            true,
            DeviceMutPtr::from_buf(&self.scratch.d_workspace),
            self.scratch.d_workspace.len(),
            stream,
        )?;

        // 4. Overlapped in-round MTP_SYNC_GRAPH + single pinned D2H (eliminates MtpSync IPC!)
        let lm_sharded = self.lm_head.is_sharded();
        let rank = self.shared.rank;
        let sync_verify_on_host = rank == 0 || comm.is_none() || !lm_sharded;
        if sync_verify_on_host {
            self.spec_timer.mark_after_verify(stream)?;
            self.mtp_ref()?.verify_lm_done_ev.record(stream)?;
        }

        let can_launch_sync_in_round =
            use_graph && self.can_capture_mtp_lm_head(comm) && graph_cache.has(sync_key);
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
        let mtp = self.mtp_mut()?;
        if can_launch_sync_in_round {
            ops_mem::stream_wait_event(d2h_stream, &mtp.verify_lm_done_ev)?;
        }
        if drafts_on_host {
            ops_mem::memcpy_d2h_slice_async(
                &mut mtp.h_round_out[draft_out_cap..draft_out_cap + actual_verify_tokens],
                DevicePtr::from_buf_offset(&mtp.d_round_out, draft_out_cap * 4),
                d2h_stream,
            )?;
        } else {
            ops_mem::memcpy_d2h_slice_async(
                &mut mtp.h_round_out[..draft_out_cap + actual_verify_tokens],
                DevicePtr::from_buf(&mtp.d_round_out),
                d2h_stream,
            )?;
        }
        mtp.verify_done_ev.record(d2h_stream)?;
        mtp.verify_done_ev.sync()?;
        Ok((
            mtp.h_round_out[..actual_b * k].to_vec(),
            mtp.h_round_out[draft_out_cap..draft_out_cap + actual_verify_tokens].to_vec(),
        ))
    }
}
