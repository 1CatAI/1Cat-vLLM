// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Standalone Qwen4 / Flash-Next MTP CUDA Graph capture setup,
// Split-Verify / Short-Verify pre-capture, and shared GPU draft step runner (safe Rust).

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::spec as ops_spec;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatMtpAdvanceDesc, OnecatMtpPrepRoundDesc, OnecatStream,
    Session,
};

use crate::spec_graph_key;

use super::super::Qwen4MoeRank;
use super::super::mtp_round::mtp_round_meta_offsets;

impl Qwen4MoeRank {
    /// Copies target verify hidden/hyper output into `mtp.d_verify_target_hidden`.
    pub(in crate::qwen4_moe) fn copy_verify_target_hidden_dmtp(
        &self,
        total_tokens: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let mtp = self.mtp_ref()?;
        let seq_h_bytes = (mtp.shared.seq_hidden_dim as usize) * 2;
        let src_h = if mtp.shared.use_hc {
            DevicePtr::from_buf(&self.scratch.d_hyper)
        } else {
            DevicePtr::from_buf(&self.scratch.d_hidden)
        };
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf(&mtp.d_verify_target_hidden),
            src_h,
            total_tokens * seq_h_bytes,
            stream,
        )
    }

    /// Runs GPU-orchestrated `mtp_prep_round` + `K-1` autoregressive draft steps +
    /// `mtp_advance_draft` (shared by both CUDA Graph capture and eager fallback).
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4_moe) fn run_mtp_draft_steps_dmtp(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        eff_b: usize,
        k: usize,
        base_max_kv_len: i32,
        max_blocks_per_seq: i32,
        fixed_max_kv: bool,
        rope_pos_steps: Option<&[Vec<i32>]>,
        stream: OnecatStream,
    ) -> Result<()> {
        let _ = self.lm_head.ensure_p2p_ll_ready(comm, false)?;
        let seq_h_bytes = {
            let mtp = self.mtp_ref()?;
            let dim = mtp.shared.seq_hidden_dim;
            ops_spec::mtp_prep_round(
                &OnecatMtpPrepRoundDesc {
                    meta: DevicePtr::from_buf(&mtp.d_round_meta).as_typed_ptr::<i32>(),
                    d_token_ids: DeviceMutPtr::from_buf(&self.step_io.d_token_ids)
                        .as_typed_mut_ptr::<i32>(),
                    d_positions: DeviceMutPtr::from_buf(&self.step_io.d_positions)
                        .as_typed_mut_ptr::<i32>(),
                    d_slot_mapping: DeviceMutPtr::from_buf(&self.step_io.d_slot_mapping)
                        .as_typed_mut_ptr::<i32>(),
                    d_seq_lens: DeviceMutPtr::from_buf(&self.step_io.d_seq_lens)
                        .as_typed_mut_ptr::<i32>(),
                    d_query_start_loc: DeviceMutPtr::from_buf(&self.step_io.d_query_start_loc)
                        .as_typed_mut_ptr::<i32>(),
                    d_state_slots: DeviceMutPtr::from_buf(&self.step_io.d_state_slots)
                        .as_typed_mut_ptr::<i32>(),
                    mtp_d_out_state_slots: DeviceMutPtr::from_buf(&mtp.d_out_state_slots)
                        .as_typed_mut_ptr::<i32>(),
                    mtp_d_token_ids: DeviceMutPtr::from_buf(&mtp.d_tokens)
                        .as_typed_mut_ptr::<i32>(),
                    mtp_d_positions: DeviceMutPtr::from_buf(&mtp.d_positions)
                        .as_typed_mut_ptr::<i32>(),
                    mtp_d_slot_mapping: DeviceMutPtr::from_buf(&mtp.d_slots)
                        .as_typed_mut_ptr::<i32>(),
                    mtp_d_seq_lens: DeviceMutPtr::from_buf(&mtp.d_seq_lens)
                        .as_typed_mut_ptr::<i32>(),
                    mtp_d_query_start_loc: DeviceMutPtr::from_buf(&mtp.d_q_start)
                        .as_typed_mut_ptr::<i32>(),
                    mtp_d_draft_out: DeviceMutPtr::from_buf(&mtp.d_round_out)
                        .as_typed_mut_ptr::<i32>(),
                    mtp_d_seq_hidden: mtp.d_seq_hidden.as_ptr(),
                    mtp_d_seq_draft0: DevicePtr::from_buf(&mtp.d_seq_draft0).as_typed_ptr::<i32>(),
                    mtp_d_in_hidden: mtp.d_in_hidden.as_mut_ptr(),
                    actual_b: eff_b as i32,
                    eff_b: eff_b as i32,
                    k: k as i32,
                    hidden_size: dim,
                },
                stream,
            )?;
            (dim as usize) * 2
        };

        for step in 1..k {
            if let Some(steps_rope) = rope_pos_steps
                && let Some(step_rope) = steps_rope.get(step - 1)
            {
                self.d_rope_positions
                    .copy_from_host_slice(step_rope, stream)?;
            }
            let step_off = (step - 1) * eff_b * 4;
            let (
                tok_p,
                in_h_p,
                pos_p,
                rope_pos_p,
                slot_p,
                sl_p,
                slcb_p,
                t2s_p,
                qs_p,
                in_ss_p,
                out_ss_p,
            ) = {
                let mtp = self.mtp_ref()?;
                let pos_p = DevicePtr::from_buf(&mtp.d_positions);
                let rope_pos_p = if rope_pos_steps.is_some() {
                    DevicePtr::from_buf(&self.d_rope_positions)
                } else {
                    pos_p
                };
                (
                    DevicePtr::from_buf(&mtp.d_tokens),
                    DevicePtr::from_buf(&mtp.d_in_hidden),
                    pos_p,
                    rope_pos_p,
                    DevicePtr::from_buf(&mtp.d_slots),
                    DevicePtr::from_buf(&mtp.d_seq_lens),
                    DevicePtr::from_buf_offset(&mtp.d_seq_lens_cb, step_off),
                    DevicePtr::from_buf(&mtp.d_tok_to_seq),
                    DevicePtr::from_buf(&mtp.d_q_start),
                    DevicePtr::from_buf_offset(&mtp.d_draft_in_ss, step_off),
                    DevicePtr::from_buf_offset(&mtp.d_draft_out_ss, step_off),
                )
            };
            let step_max_kv = if fixed_max_kv {
                base_max_kv_len
            } else {
                base_max_kv_len + (step as i32)
            };
            self.forward_mtp_step_core_ex(
                sess,
                comm,
                step,
                tok_p,
                in_h_p,
                pos_p,
                rope_pos_p,
                slot_p,
                sl_p,
                slcb_p,
                t2s_p,
                qs_p,
                in_ss_p,
                out_ss_p,
                eff_b as i32,
                eff_b as i32,
                1,
                step_max_kv,
                max_blocks_per_seq,
                stream,
            )?;

            let next_tok_ptr = DeviceMutPtr::from_buf(&self.mtp_ref()?.d_draft_next_tok);
            self.run_mtp_lm_head_argmax(
                sess,
                comm,
                DevicePtr::from_buf(&self.scratch.d_hidden),
                eff_b as i32,
                next_tok_ptr,
                stream,
            )?;

            let mtp = self.mtp_ref()?;
            ops_spec::mtp_advance_draft(
                &OnecatMtpAdvanceDesc {
                    meta: DevicePtr::from_buf(&mtp.d_round_meta).as_typed_ptr::<i32>(),
                    mtp_d_draft_next_tok: DevicePtr::from_buf(&mtp.d_draft_next_tok)
                        .as_typed_ptr::<i32>(),
                    mtp_d_token_ids: DeviceMutPtr::from_buf(&mtp.d_tokens)
                        .as_typed_mut_ptr::<i32>(),
                    d_token_ids: DeviceMutPtr::from_buf(&self.step_io.d_token_ids)
                        .as_typed_mut_ptr::<i32>(),
                    mtp_d_draft_out: DeviceMutPtr::from_buf(&mtp.d_round_out)
                        .as_typed_mut_ptr::<i32>(),
                    mtp_d_positions: DeviceMutPtr::from_buf(&mtp.d_positions)
                        .as_typed_mut_ptr::<i32>(),
                    mtp_d_slot_mapping: DeviceMutPtr::from_buf(&mtp.d_slots)
                        .as_typed_mut_ptr::<i32>(),
                    mtp_d_seq_lens: DeviceMutPtr::from_buf(&mtp.d_seq_lens)
                        .as_typed_mut_ptr::<i32>(),
                    actual_b: eff_b as i32,
                    eff_b: eff_b as i32,
                    k: k as i32,
                    step_s: step as i32,
                },
                stream,
            )?;
            if step + 1 < k {
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf(&mtp.d_in_hidden),
                    DevicePtr::from_buf(&mtp.d_out_multi),
                    eff_b * seq_h_bytes,
                    stream,
                )?;
            }
        }
        Ok(())
    }

    pub(in crate::qwen4_moe) fn prepare_mtp_draft_capture_dmtp(
        &mut self,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.step_io.has_active_mrope = false;
        self.has_rope_pos_delta = false;
        let active_k = self.active_capture_k();
        let dummy_kv = self.shared.kv_arena.dummy_block;
        let block_size = self.shared.kv_arena.block_size;
        let dummy_slot = dummy_kv * block_size;
        let dummy_gdn = self.shared.gdn_pool.dummy_slot;
        let stride = self.step_io.max_blocks_per_seq_cap;

        for b in 0..bucket_size {
            self.step_io.h_pad_block_table[b * stride] = dummy_kv;
        }
        self.step_io.d_block_table.copy_from_host_slice(
            &self.step_io.h_pad_block_table[..bucket_size * stride],
            stream,
        )?;

        let mtp = self.mtp_mut()?;
        let k = active_k.clamp(1, mtp.shared.steps);
        let k1 = k + 1;
        let total = bucket_size * k1;
        let off = mtp_round_meta_offsets(bucket_size, k);
        let seq_h_bytes = (mtp.shared.seq_hidden_dim as usize) * 2;

        for b in 0..bucket_size {
            mtp.h_round_meta[off.v_seq + b] = k1 as i32;
            mtp.h_round_meta[off.v_qs + b] = (b * k1) as i32;
            mtp.h_round_meta[off.v_ss + b] = dummy_gdn;
            mtp.h_round_meta[off.seq_slots + b] = -1;
            mtp.h_draft_tok_to_seq[b] = b as i32;
            for j in 0..k1 {
                let idx = b * k1 + j;
                mtp.h_round_meta[off.v_tok + idx] = 0;
                mtp.h_round_meta[off.v_pos + idx] = j as i32;
                mtp.h_round_meta[off.v_slot + idx] = dummy_slot + (j as i32).min(block_size - 1);
                mtp.h_round_meta[off.v_out_ss + idx] = dummy_gdn;
            }
        }
        mtp.h_round_meta[off.v_qs + bucket_size] = total as i32;
        for step in 1..k {
            let s_off = (step - 1) * bucket_size;
            for b in 0..bucket_size {
                mtp.h_round_meta[off.d_pos + s_off + b] = 0;
                mtp.h_round_meta[off.d_slot + s_off + b] = dummy_slot;
                mtp.h_round_meta[off.d_seq + s_off + b] = 1;
                mtp.h_draft_seq_lens_cb[s_off + b] = 0;
                mtp.h_draft_in_ss[s_off + b] = dummy_gdn;
                mtp.h_draft_out_ss[s_off + b] = -1;
            }
        }

        ops_mem::memset_async(
            DeviceMutPtr::from_buf(&mtp.d_in_hidden),
            0,
            bucket_size * seq_h_bytes,
            stream,
        )?;
        mtp.d_round_meta
            .copy_from_host_slice(&mtp.h_round_meta[..off.total_len], stream)?;
        if k > 1 {
            let n_draft = (k - 1) * bucket_size;
            mtp.d_tok_to_seq
                .copy_from_host_slice(&mtp.h_draft_tok_to_seq[..bucket_size], stream)?;
            mtp.d_seq_lens_cb
                .copy_from_host_slice(&mtp.h_draft_seq_lens_cb[..n_draft], stream)?;
            mtp.d_draft_in_ss
                .copy_from_host_slice(&mtp.h_draft_in_ss[..n_draft], stream)?;
            mtp.d_draft_out_ss
                .copy_from_host_slice(&mtp.h_draft_out_ss[..n_draft], stream)?;
        }
        mtp.invalidate_bt_cache();
        Ok(())
    }

    pub(in crate::qwen4_moe) fn forward_mtp_draft_prepared_dmtp(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let k = self
            .active_capture_k()
            .clamp(1, self.mtp_ref()?.shared.steps);
        self.run_mtp_draft_steps_dmtp(
            sess,
            comm,
            bucket_size,
            k,
            self.shared.graph_max_kv_len,
            self.step_io.max_blocks_per_seq_cap as i32,
            true,
            None,
            stream,
        )
    }

    pub(in crate::qwen4_moe) fn prepare_mtp_verify_capture_dmtp(
        &mut self,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.step_io.has_active_mrope = false;
        self.has_rope_pos_delta = false;
        let k = self
            .active_capture_k()
            .clamp(1, self.mtp_ref()?.shared.steps);
        let k1 = k + 1;
        let total = bucket_size * k1;
        let dummy_kv = self.shared.kv_arena.dummy_block;
        let block_size = self.shared.kv_arena.block_size;
        let dummy_slot = dummy_kv * block_size;
        let dummy_gdn = self.shared.gdn_pool.dummy_slot;
        let phys_dummy_gdn = self.shared.gdn_pool.phys_dummy_slot;
        let stride = self.step_io.max_blocks_per_seq_cap;

        let mut v_tokens = vec![0i32; total];
        let mut v_pos = vec![0i32; total];
        let mut v_slots = vec![0i32; total];
        let mut v_out_ss = vec![dummy_gdn; total];
        let mut v_seq_lens = vec![k1 as i32; bucket_size];
        let mut v_q_start = vec![0i32; bucket_size + 1];
        let v_ss = vec![dummy_gdn; bucket_size];

        {
            let mtp = self
                .mtp
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("Qwen4 standalone MTP state not initialized"))?;
            for b in 0..bucket_size {
                v_seq_lens[b] = k1 as i32;
                v_q_start[b] = (b * k1) as i32;
                mtp.h_ver_seq_lens_cb[b] = (k1 as i32) / 4;
                mtp.h_ver_gdn_slots[b] = phys_dummy_gdn;
                mtp.h_ver_rlen[b] = 0;
                mtp.h_ver_rmap[b] = -1;
                self.step_io.h_pad_block_table[b * stride] = dummy_kv;
                for j in 0..k1 {
                    let idx = b * k1 + j;
                    v_tokens[idx] = 0;
                    v_pos[idx] = j as i32;
                    v_slots[idx] = dummy_slot + (j as i32).min(block_size - 1);
                    v_out_ss[idx] = dummy_gdn;
                    mtp.h_ver_tok_to_seq[idx] = b as i32;
                }
            }
            v_q_start[bucket_size] = total as i32;

            if let Some(ref ple_scratch) = self.ple_scratch {
                ops_mem::memset_async(
                    DeviceMutPtr::from_buf(&ple_scratch.d_emb),
                    0,
                    total * (self.shared.hidden_size as usize) * 2,
                    stream,
                )?;
                ple_scratch.pending_async_wait.set(false);
            }
            if let Some(ref fe_scratch) = self.foreign_engram_scratch {
                fe_scratch.zero_for_capture(total, stream)?;
            }

            self.step_io
                .d_token_ids
                .copy_from_host_slice(&v_tokens, stream)?;
            self.step_io
                .d_positions
                .copy_from_host_slice(&v_pos, stream)?;
            self.step_io
                .d_slot_mapping
                .copy_from_host_slice(&v_slots, stream)?;
            self.step_io
                .d_seq_lens
                .copy_from_host_slice(&v_seq_lens, stream)?;
            self.d_seq_lens_cblocks
                .copy_from_host_slice(&mtp.h_ver_seq_lens_cb[..bucket_size], stream)?;
            self.step_io
                .d_token_to_seq
                .copy_from_host_slice(&mtp.h_ver_tok_to_seq[..total], stream)?;
            self.step_io
                .d_query_start_loc
                .copy_from_host_slice(&v_q_start, stream)?;
            self.step_io
                .d_state_slots
                .copy_from_host_slice(&v_ss, stream)?;
            self.d_gdn_state_slots
                .copy_from_host_slice(&mtp.h_ver_gdn_slots[..bucket_size], stream)?;
            self.step_io.d_block_table.copy_from_host_slice(
                &self.step_io.h_pad_block_table[..bucket_size * stride],
                stream,
            )?;
            mtp.d_out_state_slots
                .copy_from_host_slice(&v_out_ss, stream)?;
            mtp.d_gdn_replay_lens
                .copy_from_host_slice(&mtp.h_ver_rlen[..bucket_size], stream)?;
            mtp.d_gdn_rmap
                .copy_from_host_slice(&mtp.h_ver_rmap[..bucket_size], stream)?;
            mtp.invalidate_bt_cache();
        }
        Ok(())
    }

    pub(in crate::qwen4_moe) fn forward_mtp_verify_prepared_dmtp(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let can_split_verify = self.shared.use_hc
            && self.shared.ple.as_ref().is_some_and(|p| p.layer_idx == 1)
            && self.shared.layers.len() > 1;
        let has_short_mode = self.shared.qsa_indexer_budget > 0
            && self.shared.graph_max_kv_len > self.shared.qsa_indexer_budget;
        let active_k = self.active_capture_k();
        let (k1, sub_key, out_ss_ptr, need_split_capture, need_short_capture) = {
            let mtp = self.mtp_ref()?;
            let k_eff = active_k.clamp(1, mtp.shared.steps);
            let sub_key = spec_graph_key(0, bucket_size, k_eff, mtp.shared.steps) as usize;
            let in_batch_cap = bucket_size > 0 && bucket_size <= mtp.shared.max_batch;
            let need_split = can_split_verify
                && in_batch_cap
                && mtp.verify_l0_graphs.should_capture_on_warmup(sub_key);
            let need_short = !can_split_verify
                && has_short_mode
                && in_batch_cap
                && mtp.short_verify_graphs.should_capture_on_warmup(sub_key);
            (
                k_eff + 1,
                sub_key,
                DevicePtr::from_buf(&mtp.d_out_state_slots),
                need_split,
                need_short,
            )
        };
        let total = bucket_size * k1;
        let num_seqs = bucket_size as i32;
        let num_tokens = total as i32;
        let max_bt = self.step_io.max_blocks_per_seq_cap as i32;

        self.forward_target_layers(
            sess,
            comm,
            num_seqs,
            num_tokens,
            k1 as i32,
            self.shared.graph_max_kv_len,
            max_bt,
            out_ss_ptr,
            false,
            stream,
        )?;
        self.copy_verify_target_hidden_dmtp(total, stream)?;

        // During startup warmup (before engine.rs captures monolithic MTP_VERIFY_GRAPH),
        // pre-capture Split-Verify L0 / L1..N graphs (PLE active) or Short-Verify dense-QSA
        // graphs (PLE absent) with zero extra runtime overhead.
        if need_split_capture {
            let num_layers = self.shared.layers.len();
            ops_mem::stream_sync(stream)?;

            self.mtp_ref()?.verify_l0_graphs.begin_capture(stream)?;
            self.forward_target_layers_range(
                sess,
                comm,
                0,
                1,
                true,
                false,
                num_seqs,
                num_tokens,
                k1 as i32,
                self.shared.graph_max_kv_len,
                max_bt,
                out_ss_ptr,
                false,
                stream,
            )?;
            self.mtp_ref()?
                .verify_l0_graphs
                .end_capture_bucket(sub_key, stream)?;
            self.mtp_mut()?
                .verify_l0_graphs
                .record_captured_bucket(sub_key);

            if has_short_mode {
                self.mtp_ref()?
                    .short_verify_l1_n_graphs
                    .begin_capture(stream)?;
                self.forward_target_layers_range(
                    sess,
                    comm,
                    1,
                    num_layers,
                    false,
                    true,
                    num_seqs,
                    num_tokens,
                    k1 as i32,
                    self.shared.qsa_indexer_budget,
                    max_bt,
                    out_ss_ptr,
                    false,
                    stream,
                )?;
                self.copy_verify_target_hidden_dmtp(total, stream)?;
                self.mtp_ref()?
                    .short_verify_l1_n_graphs
                    .end_capture_bucket(sub_key, stream)?;
                self.mtp_mut()?
                    .short_verify_l1_n_graphs
                    .record_captured_bucket(sub_key);
            }

            self.mtp_ref()?
                .long_verify_l1_n_graphs
                .begin_capture(stream)?;
            self.forward_target_layers_range(
                sess,
                comm,
                1,
                num_layers,
                false,
                true,
                num_seqs,
                num_tokens,
                k1 as i32,
                self.shared.graph_max_kv_len,
                max_bt,
                out_ss_ptr,
                false,
                stream,
            )?;
            self.copy_verify_target_hidden_dmtp(total, stream)?;
            self.mtp_ref()?
                .long_verify_l1_n_graphs
                .end_capture_bucket(sub_key, stream)?;
            self.mtp_mut()?
                .long_verify_l1_n_graphs
                .record_captured_bucket(sub_key);
        } else if need_short_capture {
            ops_mem::stream_sync(stream)?;
            self.mtp_ref()?.short_verify_graphs.begin_capture(stream)?;
            self.forward_target_layers(
                sess,
                comm,
                num_seqs,
                num_tokens,
                k1 as i32,
                self.shared.qsa_indexer_budget,
                max_bt,
                out_ss_ptr,
                false,
                stream,
            )?;
            self.copy_verify_target_hidden_dmtp(total, stream)?;
            self.mtp_ref()?
                .short_verify_graphs
                .end_capture_bucket(sub_key, stream)?;
            self.mtp_mut()?
                .short_verify_graphs
                .record_captured_bucket(sub_key);
        }
        Ok(())
    }

    pub(in crate::qwen4_moe) fn prepare_mtp_sync_capture_dmtp(
        &mut self,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.prepare_mtp_verify_capture_dmtp(bucket_size, stream)?;
        let active_k = self.active_capture_k();
        let mtp = self.mtp_mut()?;
        let k = active_k.clamp(1, mtp.shared.steps);
        let k1 = k + 1;
        let total = bucket_size * k1;
        let seq_h_bytes = (mtp.shared.seq_hidden_dim as usize) * 2;
        let slots_off = total + bucket_size;
        let sync_meta_len = slots_off + bucket_size;

        ops_mem::memset_async(
            DeviceMutPtr::from_buf(&mtp.d_verify_target_hidden),
            0,
            total * seq_h_bytes,
            stream,
        )?;
        mtp.h_sync_meta[..slots_off].fill(0);
        mtp.h_sync_meta[slots_off..sync_meta_len].fill(-1);
        mtp.d_sync_meta
            .copy_from_host_slice(&mtp.h_sync_meta[..sync_meta_len], stream)?;
        Ok(())
    }

    pub(in crate::qwen4_moe) fn forward_mtp_sync_prepared_dmtp(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let _ = self.lm_head.ensure_p2p_ll_ready(comm, false)?;
        let k = self
            .active_capture_k()
            .clamp(1, self.mtp_ref()?.shared.steps);
        let capture_commit = self.can_capture_mtp_lm_head(comm);
        self.run_mtp_sync_body_dmtp(
            sess,
            comm,
            bucket_size,
            k,
            self.shared.graph_max_kv_len,
            self.step_io.max_blocks_per_seq_cap as i32,
            false,
            capture_commit,
            stream,
        )
    }
}
