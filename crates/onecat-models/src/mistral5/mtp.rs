// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Mistral 5 (NemoChonk) Built-in 1-Layer Sequential MTP3 (depth=3)
// Prefill Sync, K-Step Draft + Target Verify Round, Post-Verify Sync & CUDA Graph Capture.
// Pure safe Rust (zero unsafe, zero production unwrap/expect).

use std::ptr;

use anyhow::{Result, ensure};
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::spec as ops_spec;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatCommRmsNormDesc, OnecatKvCodec,
    OnecatMtpAdvanceDesc, OnecatMtpCommitSyncDesc, OnecatMtpPrepRoundDesc, OnecatStream, Session,
};

use crate::blocks::StepDeviceStaging;
use crate::{GraphCaptureDims, StepInput};

use super::dsa::DsaLayerArgs;
use super::layers::rms_norm_fp16;
use super::m8_pack::forward_m8_packed;
use super::types::{Mistral5ExecView, Mistral5MtpState, Mistral5Rank};

/// Tiny 256B-aligned MTP control buffers carved from `self.scratch.d_streams` (idle during
/// single-stream MTP Draft and MTP Sync). `d_q_start[0..eff_b]` == `[0..eff_b)` == `token_to_seq`.
pub(super) struct MtpCtrlPtrs {
    pub(super) d_pos: DeviceMutPtr,
    pub(super) d_slot: DeviceMutPtr,
    pub(super) d_seq_lens: DeviceMutPtr,
    pub(super) d_q_start: DeviceMutPtr,
    pub(super) d_next_tok: DeviceMutPtr,
    pub(super) d_accept: DeviceMutPtr,
}

pub(super) struct MtpStepArgs {
    pub(super) tok: DevicePtr,
    pub(super) hid: DevicePtr,
    pub(super) bt: DevicePtr,
    pub(super) t2s: DevicePtr,
    pub(super) pos: DevicePtr,
    pub(super) sl: DevicePtr,
    pub(super) out: DeviceMutPtr,
    pub(super) dims: (i32, i32, i32, i32, i32),
}

pub(super) struct MtpStepScratch<'a> {
    pub(super) d_eh_cat: &'a DeviceBuffer,
    pub(super) d_x: &'a DeviceBuffer,
    pub(super) d_res: &'a DeviceBuffer,
}

impl MtpStepArgs {
    #[inline]
    pub(super) fn from_step_io(
        io: &StepDeviceStaging,
        hid: DevicePtr,
        out: DeviceMutPtr,
        dims: (i32, i32, i32, i32, i32),
    ) -> Self {
        Self {
            tok: DevicePtr::from_buf(&io.d_token_ids),
            hid,
            bt: DevicePtr::from_buf(&io.d_block_table),
            t2s: DevicePtr::from_buf(&io.d_token_to_seq),
            pos: DevicePtr::from_buf(&io.d_positions),
            sl: DevicePtr::from_buf(&io.d_seq_lens),
            out,
            dims,
        }
    }
}

impl Mistral5ExecView<'_> {
    /// Shared MTP3 prologue: `embed + norm_e/norm_h + [e, h] concat + eh_proj -> d_x + attn_norm -> d_norm1`.
    fn forward_mtp_prologue(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        a: &MtpStepArgs,
        d_eh_cat: &DeviceBuffer,
        d_x: &DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<()> {
        let num_tokens = a.dims.1;
        let sh = self.shared;
        let mtp_w = sh
            .weights
            .mtp
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("MTP weights missing"))?;
        let (sc, h, eps) = (self.scratch, sh.ctx.hidden_size, sh.ctx.rms_eps);
        let norm = |inp, w, out| rms_norm_fp16(inp, w, out, num_tokens, h, eps, stream);
        let (n1_p, n1_m) = (
            DevicePtr::from_buf(&sc.d_norm1),
            DeviceMutPtr::from_buf(&sc.d_norm1),
        );
        let (n2_p, n2_m) = (
            DevicePtr::from_buf(&sc.d_norm2),
            DeviceMutPtr::from_buf(&sc.d_norm2),
        );

        sh.weights.embed.lookup_with_scratch(
            comm,
            a.tok,
            n1_m,
            self.d_embed_local_ids,
            num_tokens,
            stream,
        )?;
        let e_ptr = if !mtp_w.norm_e.is_null() {
            norm(n1_p, mtp_w.norm_e, DeviceMutPtr::from_buf(&sc.d_update_tmp))?;
            DevicePtr::from_buf(&sc.d_update_tmp)
        } else {
            n1_p
        };
        let h_ptr = if !mtp_w.norm_h.is_null() {
            norm(a.hid, mtp_w.norm_h, n2_m)?;
            n2_p
        } else {
            a.hid
        };
        let eh_m = DeviceMutPtr::from_buf(d_eh_cat);
        ops_tensor::concat_2way_fp16(e_ptr, h_ptr, eh_m, num_tokens, h, h, stream)?;
        if (1..=8).contains(&num_tokens)
            && let Some(ref m8) = mtp_w.eh_proj_m8
        {
            forward_m8_packed(
                m8,
                DevicePtr::from_buf(d_eh_cat),
                DeviceMutPtr::from_buf(d_x),
                num_tokens,
                stream,
            )?;
        } else {
            let (ws, ws_b) = (sc.d_workspace.as_mut_ptr(), sc.d_workspace.len());
            mtp_w.eh_proj.forward(
                sess,
                d_eh_cat.as_ptr(),
                d_x.as_mut_ptr(),
                num_tokens,
                ws,
                ws_b,
                stream,
            )?;
        }
        norm(DevicePtr::from_buf(d_x), mtp_w.attn_norm, n1_m)
    }

    /// KV-only MTP3 pass for intermediate prefill chunks (`!produces_output`) and the Mini-PD
    /// prefill lane: runs the exact prologue + DSA KV/indexer-K writes only, skipping `wq`,
    /// indexer scoring/TopK, sparse MQA, `o_proj`, AR, and 512E MoE since `d_x` is discarded.
    /// MTP has zero GDP recurrent state; only `mtp_kv_layer` persists across chunks.
    pub(super) fn forward_mtp_kv_only(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        a: &MtpStepArgs,
        d_eh_cat: &DeviceBuffer,
        d_x: &DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<()> {
        let (num_seqs, num_tokens, max_q_len, max_kv_len, max_blocks_per_seq) = a.dims;
        if num_seqs <= 0 || num_tokens <= 0 {
            return Ok(());
        }
        let sh = self.shared;
        let mtp_w = sh
            .weights
            .mtp
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("MTP weights missing"))?;
        let mtp_kv = sh
            .mtp_kv_layer
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("MTP KV layer missing"))?;
        self.forward_mtp_prologue(sess, comm, a, d_eh_cat, d_x, stream)?;
        let dsa_args = DsaLayerArgs {
            dsa: &mtp_w.dsa,
            kv_layer: mtp_kv,
            kv_codec: OnecatKvCodec::ONECAT_KV_FP16,
            normed_attn: DevicePtr::from_buf(&self.scratch.d_norm1),
            block_table: a.bt,
            token_to_seq: a.t2s,
            positions: a.pos,
            seq_lens: a.sl,
            out_attn: DeviceMutPtr::null(),
            num_seqs,
            num_tokens,
            max_q_len,
            max_kv_len,
            max_blocks_per_seq,
            defer_output_ar: false,
        };
        self.forward_dsa_kv_only(sess, &dsa_args, stream)
    }

    /// Executes one single-stream 1-layer Mistral 5 MTP step (`[e, h]` -> `eh_proj` ->
    /// 4-head NoPE DSA with FP16 KV cache -> Shortcut LatentMoE -> `mtp.norm` -> `out`).
    /// Never modifies `self.scratch.d_hidden` or `self.scratch.d_streams`.
    pub(super) fn forward_mtp_step(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        a: &MtpStepArgs,
        mtp_sc: &MtpStepScratch<'_>,
        stream: OnecatStream,
    ) -> Result<()> {
        let (num_seqs, num_tokens, max_q_len, max_kv_len, max_blocks_per_seq) = a.dims;
        if num_seqs <= 0 || num_tokens <= 0 {
            return Ok(());
        }
        let sh = self.shared;
        let mtp_w = sh
            .weights
            .mtp
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("MTP weights missing"))?;
        let mtp_kv = sh
            .mtp_kv_layer
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("MTP KV layer missing"))?;
        let (sc, h, eps) = (self.scratch, sh.ctx.hidden_size, sh.ctx.rms_eps);
        let norm = |inp, w, out| rms_norm_fp16(inp, w, out, num_tokens, h, eps, stream);
        let (n1_p, n1_m) = (
            DevicePtr::from_buf(&sc.d_norm1),
            DeviceMutPtr::from_buf(&sc.d_norm1),
        );
        let (n2_p, n2_m) = (
            DevicePtr::from_buf(&sc.d_norm2),
            DeviceMutPtr::from_buf(&sc.d_norm2),
        );
        let (res_p, res_m) = (
            DevicePtr::from_buf(mtp_sc.d_res),
            DeviceMutPtr::from_buf(mtp_sc.d_res),
        );
        let (upd_p, upd_m) = (
            DevicePtr::from_buf(&sc.d_update),
            DeviceMutPtr::from_buf(&sc.d_update),
        );

        // 1. Prologue (`embed + norm_e/h + [e, h] concat + eh_proj -> d_x + attn_norm -> d_norm1`).
        self.forward_mtp_prologue(sess, comm, a, mtp_sc.d_eh_cat, mtp_sc.d_x, stream)?;

        // 2. Single-stream residual: d_res = d_x (also pre-attention shortcut).
        let x_p = DevicePtr::from_buf(mtp_sc.d_x);
        ops_mem::memcpy_d2d_async(res_m, x_p, (num_tokens as usize) * (h as usize) * 2, stream)?;
        let has_shortcut = !mtp_w.moe.shortcut_norm.is_null();
        if has_shortcut {
            norm(res_p, mtp_w.moe.shortcut_norm, n2_m)?;
        }

        // 3. MTP 4-head NoPE DSA with FP16 KV cache (official mtp.dsa.fp8_kv_cache == false).
        let fuse_mtp_ar = self.allow_fused_1stage_ar
            && (sh.ctx.tp_size == 2 || sh.ctx.tp_size == 4)
            && comm.is_some_and(|c| c.has_nvlink_p2p())
            && num_tokens <= 32
            && (h & 7) == 0
            && h <= 6144;
        let mut mode_a_compacted = false;
        let dsa_args = DsaLayerArgs {
            dsa: &mtp_w.dsa,
            kv_layer: mtp_kv,
            kv_codec: OnecatKvCodec::ONECAT_KV_FP16,
            normed_attn: n1_p,
            block_table: a.bt,
            token_to_seq: a.t2s,
            positions: a.pos,
            seq_lens: a.sl,
            out_attn: upd_m,
            num_seqs,
            num_tokens,
            max_q_len,
            max_kv_len,
            max_blocks_per_seq,
            defer_output_ar: fuse_mtp_ar,
        };
        self.forward_dsa_layer(sess, comm, &dsa_args, &mut mode_a_compacted, stream)?;

        // 4. Residual add + ffn_norm -> LatentMoE -> final residual add + mtp.norm.
        if fuse_mtp_ar && let Some(c) = comm {
            let attn_ar_desc = OnecatCommRmsNormDesc {
                hidden_inout: upd_m.as_mut_ptr(),
                residual_inout: res_m.as_mut_ptr(),
                norm_weight: mtp_w.ffn_norm.as_ptr(),
                k16_output: ptr::null_mut(),
                num_tokens,
                hidden_size: h,
                eps,
                gemma_style: false,
                recv_only: false,
            };
            ops_comm::push_1stage_rms_norm_fp16(c, &attn_ar_desc, stream)?;
            let sc_in = if has_shortcut { n2_p } else { upd_p };
            self.forward_latent_moe(
                sess, comm, &mtp_w.moe, upd_p, sc_in, a.out, num_tokens, true, stream,
            )?;
            let ffn_ar_desc = OnecatCommRmsNormDesc {
                hidden_inout: a.out.as_mut_ptr(),
                residual_inout: res_m.as_mut_ptr(),
                norm_weight: mtp_w.norm.as_ptr(),
                k16_output: ptr::null_mut(),
                num_tokens,
                hidden_size: h,
                eps,
                gemma_style: false,
                recv_only: false,
            };
            ops_comm::push_1stage_rms_norm_fp16(c, &ffn_ar_desc, stream)
        } else {
            let numel = (num_tokens as i64) * (h as i64);
            ops_norm::add_fp16(res_p, upd_p, res_m, numel, stream)?;
            norm(res_p, mtp_w.ffn_norm, n1_m)?;
            let sc_in = if has_shortcut { n2_p } else { n1_p };
            self.forward_latent_moe(
                sess, comm, &mtp_w.moe, n1_p, sc_in, upd_m, num_tokens, false, stream,
            )?;
            ops_norm::add_fp16(res_p, upd_p, res_m, numel, stream)?;
            norm(res_p, mtp_w.norm, a.out)
        }
    }
}

impl Mistral5Rank {
    #[inline]
    pub(super) fn mtp_ref(&self) -> Result<&Mistral5MtpState> {
        self.mtp
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Mistral5 MTP state not initialized"))
    }

    #[inline]
    pub(super) fn mtp_mut(&mut self) -> Result<&mut Mistral5MtpState> {
        self.mtp
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("Mistral5 MTP state not initialized"))
    }

    #[inline]
    pub(super) fn active_capture_k(&self) -> Result<usize> {
        self.mtp_ref().map(|m| m.capture_k.clamp(1, m.steps.max(1)))
    }

    pub(super) fn mtp_ctrl_ptrs(&self, eff_b: usize) -> Result<MtpCtrlPtrs> {
        let stride = ((eff_b.max(1) + 1) * 4).next_multiple_of(256);
        ensure!(
            stride * 6 <= self.scratch.d_streams.len(),
            "d_streams too small for MTP ctrl"
        );
        let at = |i: usize| DeviceMutPtr::from_buf_offset(&self.scratch.d_streams, i * stride);
        Ok(MtpCtrlPtrs {
            d_pos: at(0),
            d_slot: at(1),
            d_seq_lens: at(2),
            d_q_start: at(3),
            d_next_tok: at(4),
            d_accept: at(5),
        })
    }

    pub(super) fn prep_round_desc(
        &self,
        mtp: &Mistral5MtpState,
        ctrl: &MtpCtrlPtrs,
        eff_b: usize,
        k: usize,
    ) -> OnecatMtpPrepRoundDesc {
        let io = &self.step_io;
        OnecatMtpPrepRoundDesc {
            meta: DevicePtr::from_buf(&mtp.d_round_meta).as_typed_ptr::<i32>(),
            d_token_ids: DeviceMutPtr::from_buf(&io.d_token_ids).as_typed_mut_ptr::<i32>(),
            d_positions: DeviceMutPtr::from_buf(&io.d_positions).as_typed_mut_ptr::<i32>(),
            d_slot_mapping: DeviceMutPtr::from_buf(&io.d_slot_mapping).as_typed_mut_ptr::<i32>(),
            d_seq_lens: DeviceMutPtr::from_buf(&io.d_seq_lens).as_typed_mut_ptr::<i32>(),
            d_query_start_loc: DeviceMutPtr::from_buf(&io.d_query_start_loc)
                .as_typed_mut_ptr::<i32>(),
            d_state_slots: DeviceMutPtr::from_buf(&self.d_gdn_state_slots)
                .as_typed_mut_ptr::<i32>(),
            mtp_d_out_state_slots: DeviceMutPtr::from_buf(&self.d_verify_out_gdn_slots)
                .as_typed_mut_ptr::<i32>(),
            mtp_d_token_ids: DeviceMutPtr::from_buf(&mtp.d_draft_tokens_in)
                .as_typed_mut_ptr::<i32>(),
            mtp_d_positions: ctrl.d_pos.as_typed_mut_ptr::<i32>(),
            mtp_d_slot_mapping: ctrl.d_slot.as_typed_mut_ptr::<i32>(),
            mtp_d_seq_lens: ctrl.d_seq_lens.as_typed_mut_ptr::<i32>(),
            mtp_d_query_start_loc: ctrl.d_q_start.as_typed_mut_ptr::<i32>(),
            mtp_d_draft_out: DeviceMutPtr::from_buf(&mtp.d_round_out).as_typed_mut_ptr::<i32>(),
            mtp_d_seq_hidden: mtp.d_hidden_slots.as_ptr(),
            mtp_d_seq_draft0: DevicePtr::from_buf(&mtp.d_draft0_tokens).as_typed_ptr::<i32>(),
            mtp_d_in_hidden: mtp.d_draft_h_in.as_mut_ptr(),
            actual_b: eff_b as i32,
            eff_b: eff_b as i32,
            k: k as i32,
            hidden_size: self.shared.ctx.hidden_size,
        }
    }

    /// Exact FP16-certified argmax for MTP draft & verify (INT4/INT8 Stage-1 coarse + exact FP16
    /// Stage-2 certification across 256 global candidates): eliminates 4-bit argmax flips on
    /// Mistral 5's 262,144-token Tekken vocabulary (+8.1% Chinese / +1.7% English MTP acceptance).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_mtp_lm_head_argmax(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        lm_input: DevicePtr,
        num_rows: i32,
        out_tok: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<()> {
        let (ws, ws_b) = (
            DeviceMutPtr::from_buf(&self.scratch.d_workspace),
            self.scratch.d_workspace.len(),
        );
        if (self.lm_head.qpn4_draft().is_some() || self.lm_head.qpn8_target().is_some())
            && self.lm_head.can_capture_argmax(comm)
        {
            return self.lm_head.run_qpn8_certify_argmax(
                sess, comm, lm_input, num_rows, out_tok, true, ws, ws_b, stream,
            );
        }
        self.lm_head
            .project_and_local_argmax(sess, lm_input, num_rows, ws, ws_b, 8, 0, stream)?;
        self.lm_head
            .finish_greedy_argmax(comm, num_rows, out_tok, true, true, false, stream)
    }

    /// Runs target verify backbone + copies post-norm hidden states into `mtp.d_verify_hidden`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_mtp_verify_backbone(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        eff_b: usize,
        k1: usize,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let vt = eff_b * k1;
        let dims = GraphCaptureDims {
            num_seqs: eff_b as i32,
            num_tokens: vt as i32,
            max_q_len: k1 as i32,
            max_kv_len,
            max_blocks_per_seq,
        };
        let out_ss = Some(DevicePtr::from_buf(&self.d_verify_out_gdn_slots));
        self.exec_view()
            .forward_backbone(sess, comm, dims, out_ss, None, stream)?;
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf(&self.mtp_ref()?.d_verify_hidden),
            DevicePtr::from_buf(&self.scratch.d_hidden),
            vt * (self.shared.ctx.hidden_size as usize) * 2,
            stream,
        )
    }

    fn forward_mtp_step(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        a: &MtpStepArgs,
        stream: OnecatStream,
    ) -> Result<()> {
        let mtp_s = self.mtp_ref()?;
        let mtp_sc = MtpStepScratch {
            d_eh_cat: &mtp_s.d_eh_cat,
            d_x: &mtp_s.d_x,
            d_res: &mtp_s.d_res,
        };
        self.exec_view()
            .forward_mtp_step(sess, comm, a, &mtp_sc, stream)
    }

    /// Populates MTP DSA KV/indexer cache after a target prefill step and saves
    /// `(d_hidden_slots[slot], d_draft0_tokens[slot])` for sequences finishing prefill.
    pub(super) fn mtp_prefill_sync_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        input: &StepInput,
        sampled_tokens: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        if self.mtp.is_none()
            || self.shared.weights.mtp.is_none()
            || input.mtp_shifted_tokens.is_empty()
            || input.num_tokens <= 0
            || input.num_seqs <= 0
        {
            return Ok(());
        }
        let (num_seqs, num_tokens) = (input.num_seqs as usize, input.num_tokens as usize);
        let mut shifted = input.mtp_shifted_tokens.clone();
        for s in 0..num_seqs {
            if input.mtp_produces_output.get(s).copied().unwrap_or(false)
                && let Some(&idx) = input.logit_token_indices.get(s)
                && idx >= 0
                && (idx as usize) < shifted.len()
                && s < sampled_tokens.len()
            {
                shifted[idx as usize] = sampled_tokens[s];
            }
        }
        ensure!(
            shifted.len() <= self.max_step_tokens,
            "MTP prefill shifted tokens overflow"
        );
        self.step_io
            .d_token_ids
            .copy_from_host_slice(&shifted, stream)?;
        let (max_slots, d_x_m) = {
            let mtp = self.mtp_mut()?;
            mtp.sync_launched_in_round = false;
            (
                mtp.d_draft0_tokens.len() / 4,
                DeviceMutPtr::from_buf(&mtp.d_x),
            )
        };
        let dims = (
            input.num_seqs,
            input.num_tokens,
            input.max_q_len,
            input.max_kv_len,
            input.max_blocks_per_seq,
        );
        let step_args = MtpStepArgs::from_step_io(
            &self.step_io,
            DevicePtr::from_buf(&self.scratch.d_hidden),
            d_x_m,
            dims,
        );
        let mut finished = Vec::new();
        for s in 0..num_seqs {
            if !input.mtp_produces_output.get(s).copied().unwrap_or(false) {
                continue;
            }
            let (slot, tok) = (
                input.mtp_seq_slots.get(s).copied().unwrap_or(-1),
                input.logit_token_indices.get(s).copied().unwrap_or(-1),
            );
            if slot >= 0 && (slot as usize) < max_slots && tok >= 0 && (tok as usize) < num_tokens {
                finished.push((slot as usize, tok as usize));
            }
        }
        // RadixCache prefix-hit boundary note: this chunk only carries `target_hidden[start..end)`
        // and `positions[start..end)`, so MTP writes strictly to `[start..end)` and leaves cached
        // prefix slot `start - 1` untouched (never mutating shared read-only prefix blocks; exact
        // boundary recomputation would require storing `target_hidden[start - 1]` in RadixCache).
        if finished.is_empty() {
            let mtp_s = self.mtp_ref()?;
            return self.exec_view().forward_mtp_kv_only(
                sess,
                comm,
                &step_args,
                &mtp_s.d_eh_cat,
                &mtp_s.d_x,
                stream,
            );
        }
        self.forward_mtp_step(sess, comm, &step_args, stream)?;
        let row_b = (self.shared.ctx.hidden_size as usize) * 2;
        {
            let mtp = self.mtp_ref()?;
            for (r, &(slot, tok)) in finished.iter().enumerate() {
                let src = DevicePtr::from_buf_offset(&mtp.d_x, tok * row_b);
                let h_dst = DeviceMutPtr::from_buf_offset(&mtp.d_hidden_slots, slot * row_b);
                let l_dst = DeviceMutPtr::from_buf_offset(&self.lm_head.d_last_hidden, r * row_b);
                ops_mem::memcpy_d2d_async(h_dst, src, row_b, stream)?;
                ops_mem::memcpy_d2d_async(l_dst, src, row_b, stream)?;
            }
        }
        let ctrl = self.mtp_ctrl_ptrs(finished.len())?;
        let lm_in = DevicePtr::from_buf(&self.lm_head.d_last_hidden);
        self.run_mtp_lm_head_argmax(
            sess,
            comm,
            lm_in,
            finished.len() as i32,
            ctrl.d_next_tok,
            stream,
        )?;
        let mtp = self.mtp_ref()?;
        for (r, &(slot, _)) in finished.iter().enumerate() {
            let dst = DeviceMutPtr::from_buf_offset(&mtp.d_draft0_tokens, slot * 4);
            ops_mem::memcpy_d2d_async(dst, ctrl.d_next_tok.as_const().byte_add(r * 4), 4, stream)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_mtp_draft_steps(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        eff_b: usize,
        k: usize,
        base_max_kv_len: i32,
        max_blocks_per_seq: i32,
        fixed_max_kv: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let (mtp, ctrl) = (self.mtp_ref()?, self.mtp_ctrl_ptrs(eff_b)?);
        let row_b = (self.shared.ctx.hidden_size as usize) * 2;
        ops_spec::mtp_prep_round(&self.prep_round_desc(mtp, &ctrl, eff_b, k), stream)?;

        for step in 1..k {
            let max_kv = if fixed_max_kv {
                base_max_kv_len
            } else {
                base_max_kv_len + (step as i32)
            };
            let step_args = MtpStepArgs {
                tok: DevicePtr::from_buf(&mtp.d_draft_tokens_in),
                hid: DevicePtr::from_buf(&mtp.d_draft_h_in),
                bt: DevicePtr::from_buf(&self.step_io.d_block_table),
                t2s: ctrl.d_q_start.as_const(),
                pos: ctrl.d_pos.as_const(),
                sl: ctrl.d_seq_lens.as_const(),
                out: DeviceMutPtr::from_buf(&mtp.d_draft_h_out),
                dims: (eff_b as i32, eff_b as i32, 1, max_kv, max_blocks_per_seq),
            };
            self.forward_mtp_step(sess, comm, &step_args, stream)?;
            self.run_mtp_lm_head_argmax(
                sess,
                comm,
                DevicePtr::from_buf(&mtp.d_draft_h_out),
                eff_b as i32,
                ctrl.d_next_tok,
                stream,
            )?;
            let adv = OnecatMtpAdvanceDesc {
                meta: DevicePtr::from_buf(&mtp.d_round_meta).as_typed_ptr::<i32>(),
                mtp_d_draft_next_tok: ctrl.d_next_tok.as_const().as_typed_ptr::<i32>(),
                mtp_d_token_ids: DeviceMutPtr::from_buf(&mtp.d_draft_tokens_in)
                    .as_typed_mut_ptr::<i32>(),
                d_token_ids: DeviceMutPtr::from_buf(&self.step_io.d_token_ids)
                    .as_typed_mut_ptr::<i32>(),
                mtp_d_draft_out: DeviceMutPtr::from_buf(&mtp.d_round_out).as_typed_mut_ptr::<i32>(),
                mtp_d_positions: ctrl.d_pos.as_typed_mut_ptr::<i32>(),
                mtp_d_slot_mapping: ctrl.d_slot.as_typed_mut_ptr::<i32>(),
                mtp_d_seq_lens: ctrl.d_seq_lens.as_typed_mut_ptr::<i32>(),
                actual_b: eff_b as i32,
                eff_b: eff_b as i32,
                k: k as i32,
                step_s: step as i32,
            };
            ops_spec::mtp_advance_draft(&adv, stream)?;
            if step + 1 < k {
                let (dst, src) = (
                    DeviceMutPtr::from_buf(&mtp.d_draft_h_in),
                    DevicePtr::from_buf(&mtp.d_draft_h_out),
                );
                ops_mem::memcpy_d2d_async(dst, src, eff_b * row_b, stream)?;
            }
        }
        Ok(())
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
        let dims = (
            eff_b as i32,
            total as i32,
            k1 as i32,
            max_kv_len,
            max_blocks_per_seq,
        );
        let step_args = MtpStepArgs::from_step_io(
            &self.step_io,
            DevicePtr::from_buf(&mtp.d_verify_hidden),
            DeviceMutPtr::from_buf(&mtp.d_x),
            dims,
        );
        self.forward_mtp_step(sess, comm, &step_args, stream)?;
        ops_tensor::gather_rows_fp16(
            DevicePtr::from_buf(&mtp.d_x),
            ctrl.d_accept.as_const(),
            DeviceMutPtr::from_buf(&mtp.d_draft_h_out),
            eff_b as i32,
            k1 as i32,
            h,
            stream,
        )?;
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

    pub(super) fn upload_mtp_bt_and_t2s(
        &mut self,
        bt_src: Option<(&[i32], usize)>,
        actual_b: usize,
        eff_b: usize,
        k1: usize,
        upload_t2s: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let (dst_stride, dummy_kv) = (
            self.step_io.max_blocks_per_seq_cap,
            self.shared.dsa_kv.virtual_dummy_block,
        );
        for b in 0..eff_b {
            let row = b * dst_stride;
            if let Some((src, src_stride)) = bt_src
                && b < actual_b
            {
                let s0 = b * src_stride;
                let avail = src.len().saturating_sub(s0).min(src_stride.min(dst_stride));
                self.step_io.h_pad_block_table[row..row + avail]
                    .copy_from_slice(&src[s0..s0 + avail]);
                self.step_io.h_pad_block_table[row + avail..row + dst_stride].fill(-1);
            } else {
                self.step_io.h_pad_block_table[row] = dummy_kv;
                self.step_io.h_pad_block_table[row + 1..row + dst_stride].fill(-1);
            }
            if upload_t2s {
                self.step_io.h_pad_token_to_seq[b * k1..(b + 1) * k1].fill(b as i32);
            }
        }
        self.step_io.d_block_table.copy_from_host_slice(
            &self.step_io.h_pad_block_table[..eff_b * dst_stride],
            stream,
        )?;
        if upload_t2s {
            self.step_io
                .d_token_to_seq
                .copy_from_host_slice(&self.step_io.h_pad_token_to_seq[..eff_b * k1], stream)?;
        }
        Ok(())
    }
}
