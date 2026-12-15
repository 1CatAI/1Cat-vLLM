// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Qwen3.5 / Qwen3.8 Dense MTP draft/verify/sync kernels & CUDA Graph capture.

use anyhow::Result;
use onecat_ops::lm_head as ops_lm_head;
use onecat_ops::mem as ops_mem;
use onecat_ops::spec as ops_spec;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatLmHeadQpnDesc, OnecatMtpAdvanceDesc,
    OnecatMtpCommitSyncDesc, OnecatMtpPrepRoundDesc, OnecatStream, Session,
};

use crate::blocks::lm_head_quant::pack_qpn4_lm_head;

use super::Qwen35DenseRank;
use super::mtp_layer::{MtpPostKvMode, MtpSyncCompact};

impl Qwen35DenseRank {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_mtp_draft_step(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        eff_b: usize,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        in_hidden: DevicePtr,
        copy_out_to_in: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let mtp = self.mtp_ref()?;
        let b_i32 = eff_b as i32;
        self.forward_mtp_layer_core(
            sess,
            comm,
            DevicePtr::from_buf(&mtp.d_token_ids),
            in_hidden,
            DevicePtr::from_buf(&mtp.d_positions),
            DevicePtr::from_buf(&mtp.d_slot_mapping),
            DevicePtr::from_buf(&self.step_io.d_block_table),
            DevicePtr::from_buf(&mtp.d_seq_lens),
            DevicePtr::from_buf(&mtp.d_query_start_loc),
            b_i32,
            b_i32,
            1,
            max_kv_len,
            max_blocks_per_seq,
            MtpPostKvMode::Full,
            stream,
        )?;
        if copy_out_to_in {
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf(&mtp.d_in_hidden),
                DevicePtr::from_buf(&self.scratch.d_hidden),
                eff_b * (self.shared.hidden_size as usize) * 2,
                stream,
            )?;
        }
        self.lm_head.run_hot_nvfp4_draft_and_local_argmax(
            sess,
            DevicePtr::from_buf(&self.scratch.d_hidden),
            b_i32,
            DeviceMutPtr::from_buf(&self.scratch.d_workspace),
            self.scratch.d_workspace.len(),
            stream,
        )?;
        if self.lm_head.can_capture_argmax(comm) {
            self.lm_head.finish_hot_nvfp4_draft_argmax(
                comm,
                b_i32,
                DeviceMutPtr::from_buf(&mtp.d_draft_next_tok),
                stream,
            )?;
        }
        Ok(())
    }

    pub(super) fn forward_mtp_draft_inner(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        eff_b: usize,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let in_hidden = DevicePtr::from_buf(&self.mtp_ref()?.d_in_hidden);
        self.forward_mtp_draft_step(
            sess,
            comm,
            eff_b,
            max_kv_len,
            max_blocks_per_seq,
            in_hidden,
            true,
            stream,
        )
    }

    pub(super) fn launch_mtp_prep_round(
        &self,
        eff_b: i32,
        k: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let mtp = self.mtp_ref()?;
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
                mtp_d_token_ids: DeviceMutPtr::from_buf(&mtp.d_token_ids).as_typed_mut_ptr::<i32>(),
                mtp_d_positions: DeviceMutPtr::from_buf(&mtp.d_positions).as_typed_mut_ptr::<i32>(),
                mtp_d_slot_mapping: DeviceMutPtr::from_buf(&mtp.d_slot_mapping)
                    .as_typed_mut_ptr::<i32>(),
                mtp_d_seq_lens: DeviceMutPtr::from_buf(&mtp.d_seq_lens).as_typed_mut_ptr::<i32>(),
                mtp_d_query_start_loc: DeviceMutPtr::from_buf(&mtp.d_query_start_loc)
                    .as_typed_mut_ptr::<i32>(),
                mtp_d_draft_out: DeviceMutPtr::from_buf(&mtp.d_round_out).as_typed_mut_ptr::<i32>(),
                mtp_d_seq_hidden: mtp.d_seq_hidden.as_ptr(),
                mtp_d_seq_draft0: DevicePtr::from_buf(&mtp.d_seq_draft0).as_typed_ptr::<i32>(),
                mtp_d_in_hidden: mtp.d_in_hidden.as_mut_ptr(),
                actual_b: eff_b,
                eff_b,
                k,
                hidden_size: self.shared.hidden_size,
            },
            stream,
        )
    }

    pub(super) fn launch_mtp_advance_draft(
        &self,
        eff_b: i32,
        k: i32,
        step_s: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let mtp = self.mtp_ref()?;
        ops_spec::mtp_advance_draft(
            &OnecatMtpAdvanceDesc {
                meta: DevicePtr::from_buf(&mtp.d_round_meta).as_typed_ptr::<i32>(),
                mtp_d_draft_next_tok: DevicePtr::from_buf(&mtp.d_draft_next_tok)
                    .as_typed_ptr::<i32>(),
                mtp_d_token_ids: DeviceMutPtr::from_buf(&mtp.d_token_ids).as_typed_mut_ptr::<i32>(),
                d_token_ids: DeviceMutPtr::from_buf(&self.step_io.d_token_ids)
                    .as_typed_mut_ptr::<i32>(),
                mtp_d_draft_out: DeviceMutPtr::from_buf(&mtp.d_round_out).as_typed_mut_ptr::<i32>(),
                mtp_d_positions: DeviceMutPtr::from_buf(&mtp.d_positions).as_typed_mut_ptr::<i32>(),
                mtp_d_slot_mapping: DeviceMutPtr::from_buf(&mtp.d_slot_mapping)
                    .as_typed_mut_ptr::<i32>(),
                mtp_d_seq_lens: DeviceMutPtr::from_buf(&mtp.d_seq_lens).as_typed_mut_ptr::<i32>(),
                actual_b: eff_b,
                eff_b,
                k,
                step_s,
            },
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_mtp_verify_inner(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        eff_b: usize,
        k_steps: usize,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let mtp = self.mtp_ref()?;
        let k1 = (k_steps + 1) as i32;
        let num_seqs = eff_b as i32;
        let num_tokens = num_seqs * k1;
        // Leaves exact post-final-norm hidden states in `self.d_hidden` so greedy and non-greedy
        // rounds share the exact same captured 64-layer super-graph without running LM head twice!
        self.forward_target_layers(
            sess,
            comm,
            num_seqs,
            num_tokens,
            k1,
            max_kv_len,
            max_blocks_per_seq,
            DevicePtr::from_buf(&mtp.d_out_state_slots),
            stream,
        )
    }

    /// Lazily packs the INT4-QPN4 Target Verify coarse LM head once before CUDA-Graph capture.
    pub(super) fn ensure_qpn4_verify_ready(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.mtp.as_ref().is_none_or(|m| m.qpn4_verify_initialized) {
            return Ok(());
        }
        if let Some(ref mut mtp) = self.mtp {
            mtp.qpn4_verify_initialized = true;
        }
        if self.lm_head.is_sharded() {
            let _ = self.lm_head.ensure_p2p_ll_ready(comm, false)?;
        }
        if !self.lm_head.can_capture_argmax(comm) {
            return Ok(());
        }
        let Some(fp16_ptr) = self.lm_head.weight.as_fp16_ptr() else {
            return Ok(());
        };
        let packed = pack_qpn4_lm_head(
            sess,
            comm,
            self.lm_head.rank,
            self.lm_head.tp_size,
            fp16_ptr,
            self.lm_head.vocab_owned(),
            self.lm_head.vocab_local,
            self.lm_head.hidden_size,
            &self.lm_head.d_local_max_ids,
            &self.lm_head.d_gather_max_ids,
            stream,
        )?;
        if let Some(ref mut mtp) = self.mtp {
            mtp.qpn4_verify_head = packed;
        }
        Ok(())
    }

    /// Runs the lossless Target Verify greedy LM head (INT4-QPN4 coarse + exact FP16 Stage-2
    /// certification for `1 <= M <= 8`, `BoundedW8A8` + exact FP16 certification for `M <= 256`,
    /// else exact FP16) + TP reduction into `mtp.d_round_out`.
    pub(super) fn run_target_verify_lm_head_greedy(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let mtp = self.mtp_ref()?;
        let verify_out = DeviceMutPtr::from_buf_offset(&mtp.d_round_out, mtp.draft_out_cap * 4);
        if (1..=8).contains(&num_tokens)
            && self.lm_head.vocab_owned()
            && self.lm_head.can_capture_argmax(comm)
            && let (Some(pw4), Some(fp16_ptr)) = (
                mtp.qpn4_verify_head.as_ref(),
                self.lm_head.weight.as_fp16_ptr(),
            )
        {
            ops_lm_head::lm_head_int4_qpn4_certify_fp16_sm70(
                &OnecatLmHeadQpnDesc {
                    input: self.scratch.d_hidden.as_ptr(),
                    codes: pw4.codes.as_ptr(),
                    scales_f16: pw4.scales_f16.as_ptr(),
                    fp16_weight: fp16_ptr.as_ptr(),
                    out_vals: DeviceMutPtr::from_buf(&self.lm_head.d_local_max_vals)
                        .as_typed_mut_ptr::<f32>(),
                    out_ids: DeviceMutPtr::from_buf(&self.lm_head.d_local_max_ids)
                        .as_typed_mut_ptr::<i32>(),
                    m: num_tokens,
                    n: self.lm_head.vocab_local,
                    k: self.lm_head.hidden_size,
                    vocab_offset: self.lm_head.vocab_offset,
                    ..Default::default()
                },
                stream,
            )?;
            return if self.lm_head.tp_size == 1 {
                ops_mem::memcpy_d2d_async(
                    verify_out,
                    DevicePtr::from_buf(&self.lm_head.d_local_max_ids),
                    (num_tokens as usize) * 4,
                    stream,
                )
            } else {
                self.lm_head
                    .finish_greedy_argmax(comm, num_tokens, verify_out, true, true, false, stream)
            };
        }
        self.lm_head.run_bounded_w8a8_verify_argmax(
            sess,
            comm,
            DevicePtr::from_buf(&self.scratch.d_hidden),
            num_tokens,
            verify_out,
            DeviceMutPtr::from_buf(&self.scratch.d_workspace),
            self.scratch.d_workspace.len(),
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_mtp_sync_inner(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        eff_b: usize,
        k_steps: usize,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let mtp = self.mtp_ref()?;
        let k1 = (k_steps + 1) as i32;
        let num_seqs = eff_b as i32;
        let num_tokens = num_seqs * k1;
        // Reads Target Verify's post-final-norm hidden states directly from self.scratch.d_hidden,
        // writes all `eff_b * (K+1)` KV entries, then compacts to ONLY the `eff_b` accepted rows
        // for `M = eff_b` attention, O-proj, and SwiGLU MLP (output lands directly in d_hidden[0..eff_b]).
        self.forward_mtp_layer_core(
            sess,
            comm,
            DevicePtr::from_buf(&mtp.d_token_ids),
            DevicePtr::from_buf(&self.scratch.d_hidden),
            DevicePtr::from_buf(&self.step_io.d_positions),
            DevicePtr::from_buf(&self.step_io.d_slot_mapping),
            DevicePtr::from_buf(&self.step_io.d_block_table),
            DevicePtr::from_buf(&self.step_io.d_seq_lens),
            DevicePtr::from_buf(&self.step_io.d_query_start_loc),
            num_seqs,
            num_tokens,
            k1,
            max_kv_len,
            max_blocks_per_seq,
            MtpPostKvMode::SyncCompact(MtpSyncCompact {
                accept_indices: DevicePtr::from_buf(&mtp.d_accept_indices),
                sync_seq_lens: DeviceMutPtr::from_buf(&mtp.d_seq_lens),
                sync_query_start_loc: DeviceMutPtr::from_buf(&mtp.d_query_start_loc),
                k_steps: k_steps as i32,
            }),
            stream,
        )?;
        self.lm_head.run_hot_nvfp4_draft_and_local_argmax(
            sess,
            DevicePtr::from_buf(&self.scratch.d_hidden),
            num_seqs,
            DeviceMutPtr::from_buf(&self.scratch.d_workspace),
            self.scratch.d_workspace.len(),
            stream,
        )?;
        if self.lm_head.can_capture_argmax(comm) {
            self.lm_head.finish_hot_nvfp4_draft_argmax(
                comm,
                num_seqs,
                DeviceMutPtr::from_buf(&mtp.d_draft_next_tok),
                stream,
            )?;
        }
        Ok(())
    }

    pub(super) fn prepare_mtp_draft_capture_impl(
        &mut self,
        sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.step_io.has_active_mrope = false;
        self.has_rope_pos_delta = false;
        let active_k = self.active_capture_k();
        if let Some(ref mut df) = self.dflash2 {
            return df.prepare_draft_capture_with_k(
                bucket_size,
                active_k,
                &self.step_io.d_block_table,
                &mut self.step_io.h_pad_block_table,
                stream,
            );
        }
        // Populate `d_round_meta`, `d_block_table`, `d_in_hidden`, and verify staging so
        // `MTP_DRAFT_GRAPH` can capture `mtp_prep_round` + `(K-1) * (draft + advance_draft)`.
        self.prepare_mtp_verify_capture_impl(sess, bucket_size, stream)?;
        let dummy_slot = self.shared.kv_arena.dummy_block * self.shared.kv_arena.block_size;
        let mtp = self
            .mtp
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("MTP not initialized"))?;

        for i in 0..bucket_size {
            self.step_io.h_pad_tokens[i] = 0;
            mtp.h_draft_pos[i] = 0;
            mtp.h_draft_slots[i] = dummy_slot;
            mtp.h_draft_seq_lens[i] = 1;
            mtp.h_draft_q_start[i] = i as i32;
        }
        mtp.h_draft_q_start[bucket_size] = bucket_size as i32;

        mtp.d_token_ids
            .copy_from_host_slice(&self.step_io.h_pad_tokens[..bucket_size], stream)?;
        mtp.d_positions
            .copy_from_host_slice(&mtp.h_draft_pos[..bucket_size], stream)?;
        mtp.d_slot_mapping
            .copy_from_host_slice(&mtp.h_draft_slots[..bucket_size], stream)?;
        mtp.d_seq_lens
            .copy_from_host_slice(&mtp.h_draft_seq_lens[..bucket_size], stream)?;
        mtp.d_query_start_loc
            .copy_from_host_slice(&mtp.h_draft_q_start[..=bucket_size], stream)?;
        Ok(())
    }

    pub(super) fn forward_mtp_draft_prepared_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.dflash2.is_some() {
            return self.dflash2_forward_draft_prepared(sess, comm, bucket_size, stream);
        }
        self.lm_head
            .ensure_hot_nvfp4_draft_ready(sess, comm, &self.scratch.d_workspace, stream)?;
        self.ensure_qpn4_verify_ready(sess, comm, stream)?;
        if self.lm_head.can_capture_argmax(comm) {
            let k = self.active_capture_k();
            let eff_b_i32 = bucket_size as i32;
            let k_i32 = k as i32;
            self.launch_mtp_prep_round(eff_b_i32, k_i32, stream)?;
            if k > 1 {
                let first_in = DevicePtr::from_buf(&self.mtp_ref()?.d_in_hidden);
                let chained_in = DevicePtr::from_buf(&self.scratch.d_hidden);
                for s in 1..k {
                    self.forward_mtp_draft_step(
                        sess,
                        comm,
                        bucket_size,
                        self.shared.graph_max_kv_len,
                        self.step_io.max_blocks_per_seq_cap as i32,
                        if s == 1 { first_in } else { chained_in },
                        false,
                        stream,
                    )?;
                    self.launch_mtp_advance_draft(eff_b_i32, k_i32, s as i32, stream)?;
                }
            }
            return Ok(());
        }
        self.forward_mtp_draft_inner(
            sess,
            comm,
            bucket_size,
            self.shared.graph_max_kv_len,
            self.step_io.max_blocks_per_seq_cap as i32,
            stream,
        )
    }

    pub(super) fn prepare_mtp_verify_capture_impl(
        &mut self,
        _sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.step_io.has_active_mrope = false;
        self.has_rope_pos_delta = false;
        let k = self.active_capture_k();
        if let Some(ref mut df) = self.dflash2 {
            return df.prepare_verify_capture_with_k(
                bucket_size,
                k,
                &self.step_io.d_block_table,
                stream,
            );
        }
        let block_size = self.shared.kv_arena.block_size;
        let dummy_kv = self.shared.kv_arena.dummy_block;
        let dummy_slot = dummy_kv * block_size;
        let dummy_gdn = self.shared.gdn_pool.phys_dummy_slot;
        let stride = self.step_io.max_blocks_per_seq_cap;
        let mtp = self
            .mtp
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("MTP not initialized"))?;
        let k1 = k + 1;
        let total_toks = bucket_size * k1;
        let pad_seq_len = (k1 as i32).min(block_size);

        let off_v_tok = 0usize;
        let off_v_pos = total_toks;
        let off_v_slot = 2 * total_toks;
        let off_v_out_ss = 3 * total_toks;
        let off_v_seq = 4 * total_toks;
        let off_v_qs = off_v_seq + bucket_size;
        let off_v_ss = off_v_qs + bucket_size + 1;
        let off_seq_slots = off_v_ss + bucket_size;
        let draft_stride = if k > 1 { (k - 1) * bucket_size } else { 0 };
        let off_d_pos = off_seq_slots + bucket_size;
        let off_d_slot = off_d_pos + draft_stride;
        let off_d_seq = off_d_slot + draft_stride;
        let meta_len = off_d_seq + draft_stride;

        for b in 0..bucket_size {
            for t in 0..k1 {
                let idx = b * k1 + t;
                mtp.h_verify_tokens[idx] = 0;
                mtp.h_verify_pos[idx] = (t as i32).min(pad_seq_len - 1);
                mtp.h_verify_slots[idx] = dummy_slot + (t as i32).min(block_size - 1);
                mtp.h_verify_out_state_slots[idx] = -1;
                mtp.h_round_meta[off_v_tok + idx] = 0;
                mtp.h_round_meta[off_v_pos + idx] = (t as i32).min(pad_seq_len - 1);
                mtp.h_round_meta[off_v_slot + idx] = dummy_slot + (t as i32).min(block_size - 1);
                mtp.h_round_meta[off_v_out_ss + idx] = -1;
            }
            mtp.h_verify_seq_lens[b] = pad_seq_len;
            mtp.h_verify_q_start[b] = (b * k1) as i32;
            mtp.h_verify_state_slots[b] = dummy_gdn;
            mtp.h_round_meta[off_v_seq + b] = pad_seq_len;
            mtp.h_round_meta[off_v_qs + b] = (b * k1) as i32;
            mtp.h_round_meta[off_v_ss + b] = dummy_gdn;
            mtp.h_round_meta[off_seq_slots + b] = -1;
            self.step_io.h_pad_block_table[b * stride] = dummy_kv;
        }
        mtp.h_verify_q_start[bucket_size] = total_toks as i32;
        mtp.h_round_meta[off_v_qs + bucket_size] = total_toks as i32;
        for s in 1..k {
            let s_off = (s - 1) * bucket_size;
            for b in 0..bucket_size {
                mtp.h_round_meta[off_d_pos + s_off + b] = 0;
                mtp.h_round_meta[off_d_slot + s_off + b] = dummy_slot;
                mtp.h_round_meta[off_d_seq + s_off + b] = 1;
            }
        }

        self.step_io
            .d_token_ids
            .copy_from_host_slice(&mtp.h_verify_tokens[..total_toks], stream)?;
        self.step_io
            .d_positions
            .copy_from_host_slice(&mtp.h_verify_pos[..total_toks], stream)?;
        self.step_io
            .d_slot_mapping
            .copy_from_host_slice(&mtp.h_verify_slots[..total_toks], stream)?;
        self.step_io
            .d_seq_lens
            .copy_from_host_slice(&mtp.h_verify_seq_lens[..bucket_size], stream)?;
        self.step_io
            .d_query_start_loc
            .copy_from_host_slice(&mtp.h_verify_q_start[..=bucket_size], stream)?;
        self.step_io
            .d_state_slots
            .copy_from_host_slice(&mtp.h_verify_state_slots[..bucket_size], stream)?;
        mtp.d_out_state_slots
            .copy_from_host_slice(&mtp.h_verify_out_state_slots[..total_toks], stream)?;
        mtp.d_round_meta
            .copy_from_host_slice(&mtp.h_round_meta[..meta_len], stream)?;
        mtp.d_in_hidden.memset(0, stream)?;
        let _ = self.shared.gdn_pool.upload_replay_meta_pairs(&[], stream)?;
        self.step_io.d_block_table.copy_from_host_slice(
            &self.step_io.h_pad_block_table[..bucket_size * stride],
            stream,
        )?;
        mtp.invalidate_bt_cache();
        Ok(())
    }

    pub(super) fn forward_mtp_verify_prepared_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.dflash2.is_some() {
            return self.dflash2_forward_verify_prepared(sess, comm, bucket_size, stream);
        }
        self.lm_head
            .ensure_hot_nvfp4_draft_ready(sess, comm, &self.scratch.d_workspace, stream)?;
        self.ensure_qpn4_verify_ready(sess, comm, stream)?;
        let k = self.active_capture_k();
        self.forward_mtp_verify_inner(
            sess,
            comm,
            bucket_size,
            k,
            self.shared.graph_max_kv_len,
            self.step_io.max_blocks_per_seq_cap as i32,
            stream,
        )?;
        if self.lm_head.can_capture_argmax(comm) {
            self.run_target_verify_lm_head_greedy(
                sess,
                comm,
                (bucket_size * (k + 1)) as i32,
                stream,
            )?;
        }
        Ok(())
    }

    pub(super) fn prepare_mtp_sync_capture_impl(
        &mut self,
        sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let k = self.active_capture_k();
        if let Some(ref mut df) = self.dflash2 {
            self.step_io.has_active_mrope = false;
            self.has_rope_pos_delta = false;
            return df.prepare_sync_capture_with_k(
                bucket_size,
                k,
                &self.step_io.d_block_table,
                stream,
            );
        }
        // Reuse exact Target Verify metadata setup and zero d_hidden + mtp.d_token_ids + accept indices.
        self.prepare_mtp_verify_capture_impl(sess, bucket_size, stream)?;
        let mtp = self.mtp_mut()?;
        let total_toks = bucket_size * (k + 1);
        let slots_off = total_toks + bucket_size;
        for v in &mut mtp.h_sync_tokens[..total_toks] {
            *v = 0;
        }
        for v in &mut mtp.h_accept_indices[..bucket_size] {
            *v = 0;
        }
        for v in &mut mtp.h_sync_meta[..slots_off] {
            *v = 0;
        }
        for v in &mut mtp.h_sync_meta[slots_off..slots_off + bucket_size] {
            *v = -1;
        }
        mtp.d_token_ids
            .copy_from_host_slice(&mtp.h_sync_tokens[..total_toks], stream)?;
        mtp.d_accept_indices
            .copy_from_host_slice(&mtp.h_accept_indices[..bucket_size], stream)?;
        mtp.d_sync_meta
            .copy_from_host_slice(&mtp.h_sync_meta[..slots_off + bucket_size], stream)?;
        ops_mem::memset_async(
            DeviceMutPtr::from_buf(&self.scratch.d_hidden),
            0,
            total_toks * (self.shared.hidden_size as usize) * 2,
            stream,
        )?;
        Ok(())
    }

    pub(super) fn forward_mtp_sync_prepared_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.dflash2.is_some() {
            return self.dflash2_forward_sync_prepared(sess, bucket_size, stream);
        }
        let capture_full = self.lm_head.can_capture_argmax(comm);
        let k_steps = self.active_capture_k();
        let total_toks = bucket_size * (k_steps + 1);
        if capture_full {
            let mtp = self.mtp_ref()?;
            ops_spec::mtp_prep_sync(
                DevicePtr::from_buf(&mtp.d_sync_meta),
                DeviceMutPtr::from_buf(&mtp.d_token_ids),
                DeviceMutPtr::from_buf(&mtp.d_accept_indices),
                total_toks as i32,
                bucket_size as i32,
                stream,
            )?;
        }
        self.forward_mtp_sync_inner(
            sess,
            comm,
            bucket_size,
            k_steps,
            self.shared.graph_max_kv_len,
            self.step_io.max_blocks_per_seq_cap as i32,
            stream,
        )?;
        if capture_full {
            let mtp = self.mtp_ref()?;
            let slots_off = total_toks + bucket_size;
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
                    actual_b: bucket_size as i32,
                    hidden_size: self.shared.hidden_size,
                },
                stream,
            )?;
        }
        Ok(())
    }
}

/// Computes minimal changed subslice `(lo, hi)` between cached active prefix and `src_row`.
#[inline]
pub(super) fn block_table_diff_range(
    prev_len: usize,
    cached_row: &[i32],
    src_row: &[i32],
) -> (usize, usize) {
    let row_len = src_row.len();
    if prev_len == 0 || prev_len > row_len {
        (0, row_len)
    } else if cached_row == &src_row[..prev_len] {
        (prev_len, row_len)
    } else {
        let mut lo = 0usize;
        while lo < prev_len && cached_row[lo] == src_row[lo] {
            lo += 1;
        }
        let mut hi = row_len;
        if row_len == prev_len {
            while hi > lo && cached_row[hi - 1] == src_row[hi - 1] {
                hi -= 1;
            }
        }
        (lo, hi)
    }
}
