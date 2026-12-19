// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DFlash2 & standalone MTP post-verify sync, prefill sync dispatch,
// and GDN deferred replay commit (safe Rust).

#[path = "mtp_capture.rs"]
mod mtp_capture;

use anyhow::Result;
use onecat_ops::spec as ops_spec;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, GraphCache, OnecatMtpCommitSyncDesc, OnecatStream, Session,
};

use crate::{MTP_SYNC_GRAPH_BASE, MtpSyncInput, StepInput, spec_graph_key};

use super::Qwen4MoeRank;

impl Qwen4MoeRank {
    /// Runs `mtp_prep_sync` + MTP sync forward over `eff_b * (k + 1)` verified tokens +
    /// accepted-row gathers + optional MTP LM head & `mtp_commit_sync`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_mtp_sync_body_dmtp(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        eff_b: usize,
        k: usize,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        use_rope_delta: bool,
        run_lm_and_commit: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let k1 = k + 1;
        let total = eff_b * k1;
        let (tok_p, in_h_p, out_ss_p, seq_hidden_dim) = {
            let mtp = self.mtp_ref()?;
            ops_spec::mtp_prep_sync(
                DevicePtr::from_buf(&mtp.d_sync_meta),
                DeviceMutPtr::from_buf(&mtp.d_tokens),
                DeviceMutPtr::from_buf(&mtp.d_accept_indices),
                total as i32,
                eff_b as i32,
                stream,
            )?;
            (
                DevicePtr::from_buf(&mtp.d_tokens),
                DevicePtr::from_buf(&mtp.d_verify_target_hidden),
                DevicePtr::from_buf(&mtp.d_out_state_slots),
                mtp.shared.seq_hidden_dim,
            )
        };

        let pos_p = DevicePtr::from_buf(&self.step_io.d_positions);
        let rope_pos_p = if use_rope_delta {
            DevicePtr::from_buf(&self.d_rope_positions)
        } else {
            pos_p
        };
        self.forward_mtp_step_core_ex(
            sess,
            comm,
            0,
            tok_p,
            in_h_p,
            pos_p,
            rope_pos_p,
            DevicePtr::from_buf(&self.step_io.d_slot_mapping),
            DevicePtr::from_buf(&self.step_io.d_seq_lens),
            DevicePtr::from_buf(&self.d_seq_lens_cblocks),
            DevicePtr::from_buf(&self.step_io.d_token_to_seq),
            DevicePtr::from_buf(&self.step_io.d_query_start_loc),
            DevicePtr::from_buf(&self.step_io.d_state_slots),
            out_ss_p,
            eff_b as i32,
            total as i32,
            k1 as i32,
            max_kv_len,
            max_blocks_per_seq,
            stream,
        )?;

        {
            let mtp = self.mtp_ref()?;
            let acc_p = DevicePtr::from_buf(&mtp.d_accept_indices);
            ops_tensor::gather_rows_fp16(
                DevicePtr::from_buf(&mtp.d_out_multi),
                acc_p,
                DeviceMutPtr::from_buf(&mtp.d_in_hidden),
                eff_b as i32,
                k1 as i32,
                seq_hidden_dim,
                stream,
            )?;
            ops_tensor::gather_rows_fp16(
                DevicePtr::from_buf(&self.scratch.d_hidden),
                acc_p,
                DeviceMutPtr::from_buf(&self.lm_head.d_last_hidden),
                eff_b as i32,
                k1 as i32,
                self.shared.hidden_size,
                stream,
            )?;
        }

        if run_lm_and_commit {
            let next_tok_ptr = DeviceMutPtr::from_buf(&self.mtp_ref()?.d_draft_next_tok);
            self.run_mtp_lm_head_argmax(
                sess,
                comm,
                DevicePtr::from_buf(&self.lm_head.d_last_hidden),
                eff_b as i32,
                next_tok_ptr,
                stream,
            )?;
            let mtp = self.mtp_ref()?;
            ops_spec::mtp_commit_sync(
                &OnecatMtpCommitSyncDesc {
                    sync_meta: DevicePtr::from_buf(&mtp.d_sync_meta).as_typed_ptr::<i32>(),
                    d_last_hidden: mtp.d_in_hidden.as_ptr(),
                    mtp_d_draft_next_tok: DevicePtr::from_buf(&mtp.d_draft_next_tok)
                        .as_typed_ptr::<i32>(),
                    mtp_d_seq_hidden: mtp.d_seq_hidden.as_mut_ptr(),
                    mtp_d_seq_draft0: DeviceMutPtr::from_buf(&mtp.d_seq_draft0)
                        .as_typed_mut_ptr::<i32>(),
                    slots_offset: (total + eff_b) as i32,
                    actual_b: eff_b as i32,
                    hidden_size: seq_hidden_dim,
                },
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
        if self.dflash2.is_none() && self.mtp.is_some() {
            return self.prepare_mtp_sync_capture_dmtp(bucket_size, stream);
        }
        self.prepare_mtp_verify_capture_impl(sess, bucket_size, stream)
    }

    pub(super) fn forward_mtp_sync_prepared_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.dflash2.is_none() && self.mtp.is_some() {
            return self.forward_mtp_sync_prepared_dmtp(sess, comm, bucket_size, stream);
        }
        let active_k = self.active_capture_k();
        let (k1, pos_ptr, slot_ptr) = {
            let df = self.dflash2_ref()?;
            (
                active_k.clamp(1, df.shared.steps.max(crate::blocks::GDN_VERIFY_TMAX - 1)) + 1,
                df.ver_slot_ptr(1),
                df.sync_slots(),
            )
        };
        let num_tokens = (bucket_size * k1) as i32;
        // Stage 2: a verify sync (k1 <= GDN_VERIFY_TMAX) takes the decode/verify ctx kernels.
        let class_q = (k1 as i32).min(8);
        self.populate_dflash2_context_kv(sess, num_tokens, class_q, pos_ptr, slot_ptr, stream)
    }

    pub(super) fn mtp_prefill_sync_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        input: &StepInput,
        sampled_tokens: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        if self.dflash2.is_none() {
            if self.mtp.is_some() {
                return self.mtp_prefill_sync_dmtp(sess, comm, input, sampled_tokens, stream);
            }
            return Ok(());
        }
        let pos_ptr = if self.has_rope_pos_delta {
            DevicePtr::from_buf(&self.d_rope_positions)
        } else {
            DevicePtr::from_buf(&self.step_io.d_positions)
        };
        let slots = if let Some(df) = &mut self.dflash2
            && let Some(r) = &mut df.ring
        {
            r.prefill(input, &self.shared.gdn_pool, df.shared.max_batch, stream)?
        } else {
            DevicePtr::from_buf(&self.step_io.d_slot_mapping)
        };
        self.populate_dflash2_context_kv(
            sess,
            input.num_tokens,
            input.max_q_len,
            pos_ptr,
            slots,
            stream,
        )
    }

    pub(super) fn execute_mtp_sync_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        sync: &MtpSyncInput,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.dflash2.is_none() {
            if self.mtp.is_some() {
                return self.execute_mtp_sync_dmtp(sess, comm, graph_cache, sync, stream);
            }
            return Ok(());
        }
        let actual_b = sync.num_seqs as usize;
        self.shared.gdn_pool.commit_verify_accept_shared(
            &sync.accept_indices,
            &sync.mtp_seq_slots,
            actual_b,
            true,
        );
        let Some(ref mut df) = self.dflash2 else {
            return Ok(());
        };
        if df.sync_launched_in_round {
            df.sync_launched_in_round = false;
            return Ok(());
        }
        let max_k = df.shared.steps;
        // Stage 2 (wide verification): a suffix round may have verified beyond the drafter's
        // depth; sync exactly the verified width (graph keys keep `steps` as their 4th part).
        let verified_k = df
            .last_verify_k
            .clamp(1, max_k.max(crate::blocks::GDN_VERIFY_TMAX - 1));
        let eff_b = df.last_verify_eff_b.max(actual_b);
        let k1 = verified_k + 1;
        let num_tokens = (eff_b * k1) as i32;
        let pos_ptr = if self.has_rope_pos_delta {
            df.ver_slot_ptr(12)
        } else {
            df.ver_slot_ptr(1)
        };
        let slot_ptr = df.sync_slots();
        let sync_key = spec_graph_key(MTP_SYNC_GRAPH_BASE, eff_b, verified_k, max_k);
        if !self.has_rope_pos_delta && sync.bucket_size == Some(eff_b) && graph_cache.has(sync_key)
        {
            graph_cache.launch(sync_key, stream)?;
            return Ok(());
        }
        // Stage 2: a verify sync (k1 <= GDN_VERIFY_TMAX) takes the decode/verify ctx kernels.
        let class_q = (k1 as i32).min(8);
        self.populate_dflash2_context_kv(sess, num_tokens, class_q, pos_ptr, slot_ptr, stream)
    }

    /// Commits GDN verify accept, skips GPU launch if `MTP_SYNC_GRAPH` was already overlapped
    /// in-round, or launches `MTP_SYNC_GRAPH` / eager sync reading `step_io.*` directly from Verify.
    pub(super) fn execute_mtp_sync_dmtp(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        sync: &MtpSyncInput,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.mtp.is_none() {
            return Ok(());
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

        let (k, max_k, last_eff_b, last_used_graph, max_kv, max_blk, seq_hidden_dim) = {
            let mtp = self.mtp_ref()?;
            (
                mtp.last_verify_k,
                mtp.shared.steps,
                mtp.last_verify_eff_b,
                mtp.last_verify_used_graph,
                mtp.last_verify_max_kv_len,
                mtp.last_verify_max_blocks_per_seq,
                mtp.shared.seq_hidden_dim,
            )
        };
        if actual_b == 0 || k == 0 {
            return Ok(());
        }
        let k1 = k + 1;
        let eff_b = last_eff_b.max(actual_b);
        let total = eff_b * k1;
        let slots_off = total + eff_b;
        let sync_meta_len = slots_off + eff_b;
        let sync_key = spec_graph_key(MTP_SYNC_GRAPH_BASE, eff_b, k, max_k);
        let use_sync_graph = last_used_graph
            && !self.has_rope_pos_delta
            && sync.bucket_size == Some(eff_b)
            && graph_cache.has(sync_key);

        {
            let mtp = self.mtp_mut()?;
            let copy_len = (actual_b * k1).min(sync.sync_tokens.len());
            mtp.h_sync_meta[..copy_len].copy_from_slice(&sync.sync_tokens[..copy_len]);
            mtp.h_sync_meta[copy_len..total].fill(0);
            for b in 0..actual_b {
                let acc = sync.accept_indices.get(b).copied().unwrap_or(0);
                mtp.h_sync_meta[total + b] = acc.clamp(0, k as i32);
                mtp.h_sync_meta[slots_off + b] = sync.mtp_seq_slots.get(b).copied().unwrap_or(-1);
            }
            mtp.h_sync_meta[total + actual_b..slots_off].fill(0);
            mtp.h_sync_meta[slots_off + actual_b..sync_meta_len].fill(-1);
            mtp.d_sync_meta
                .copy_from_host_slice(&mtp.h_sync_meta[..sync_meta_len], stream)?;
        }

        if use_sync_graph {
            graph_cache.launch(sync_key, stream)?;
            if !self.can_capture_mtp_lm_head(comm) {
                let next_tok_ptr = DeviceMutPtr::from_buf(&self.mtp_ref()?.d_draft_next_tok);
                self.run_mtp_lm_head_argmax(
                    sess,
                    comm,
                    DevicePtr::from_buf(&self.lm_head.d_last_hidden),
                    eff_b as i32,
                    next_tok_ptr,
                    stream,
                )?;
                let mtp = self.mtp_ref()?;
                ops_spec::mtp_commit_sync(
                    &OnecatMtpCommitSyncDesc {
                        sync_meta: DevicePtr::from_buf(&mtp.d_sync_meta).as_typed_ptr::<i32>(),
                        d_last_hidden: mtp.d_in_hidden.as_ptr(),
                        mtp_d_draft_next_tok: DevicePtr::from_buf(&mtp.d_draft_next_tok)
                            .as_typed_ptr::<i32>(),
                        mtp_d_seq_hidden: mtp.d_seq_hidden.as_mut_ptr(),
                        mtp_d_seq_draft0: DeviceMutPtr::from_buf(&mtp.d_seq_draft0)
                            .as_typed_mut_ptr::<i32>(),
                        slots_offset: slots_off as i32,
                        actual_b: eff_b as i32,
                        hidden_size: seq_hidden_dim,
                    },
                    stream,
                )?;
            }
            return Ok(());
        }

        self.run_mtp_sync_body_dmtp(
            sess,
            comm,
            eff_b,
            k,
            max_kv,
            max_blk,
            self.has_rope_pos_delta,
            true,
            stream,
        )
    }
}
