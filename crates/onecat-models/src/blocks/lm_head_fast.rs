// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Quantized & Hot-Vocab Fast-Path Methods for `UnifiedLmHead`.
//
// Houses SM70 `BoundedW8A8`, `HotVocabNvfp4` (QPN2-EX), `Qpn8Certify`, and `HotVocabQpn4`
// dispatch paths plus packed-argmax TP reduction (`top1x_argmax` / AllGather).

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::linear as ops_linear;
use onecat_ops::lm_head as ops_lm_head;
use onecat_ops::spec as ops_spec;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatBoundedLmHeadDesc, OnecatDtype, OnecatGemmInt8Qpn8Desc,
    OnecatLmHeadQpnDesc, OnecatLogitSoftcapDesc, OnecatNvfp4ArgmaxRemapDesc, OnecatQuantLayout,
    OnecatStream, Session,
};

use crate::LinearWeight;

use super::lm_head::UnifiedLmHead;
use super::{is_unsupported, require_comm};

impl UnifiedLmHead {
    /// Masks padded tail vocabulary columns `[unpadded_vocab_size..vocab_size)` to `-inf` in
    /// `self.d_logits` when this rank owns any tail rows (no-op for unpadded models and low ranks).
    #[inline]
    pub fn mask_padded_tail_fp16(&self, num_rows: i32, stream: OnecatStream) -> Result<()> {
        let u = self.unpadded_vocab_size;
        if u <= 0 || u >= self.vocab_size || num_rows <= 0 || (!self.sharded && self.rank != 0) {
            return Ok(());
        }
        let (local_vocab, vocab_offset) = if self.sharded {
            (self.vocab_local, self.vocab_offset)
        } else {
            (self.vocab_size, 0)
        };
        if vocab_offset + local_vocab <= u {
            return Ok(());
        }
        ops_spec::logit_softcap_mask_fp16(
            &OnecatLogitSoftcapDesc {
                logits: self.d_logits.as_mut_ptr(),
                num_rows,
                local_vocab_size: local_vocab,
                vocab_offset,
                unpadded_vocab_size: u,
                softcap: 0.0,
                logits_fp32: false,
            },
            stream,
        )
    }

    /// Applies optional `softcap * tanh(x / softcap)` and unpadded vocab tail mask on `d_logits`,
    /// then updates `d_local_max_{vals,ids}` when `vocab_owned()` (TP-sharded or TP=1).
    pub fn apply_softcap_mask_and_local_argmax(
        &self,
        num_rows: i32,
        softcap: f32,
        run_local_argmax: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        if num_rows <= 0 || !self.is_active() || (!self.sharded && self.rank != 0) {
            return Ok(());
        }
        let u = if self.unpadded_vocab_size > 0 {
            self.unpadded_vocab_size
        } else {
            self.vocab_size
        };
        let (local_vocab, vocab_offset) = if self.sharded {
            (self.vocab_local, self.vocab_offset)
        } else {
            (self.vocab_size, 0)
        };
        let needs_mask = u < self.vocab_size && vocab_offset + local_vocab > u;
        if softcap > 0.0 || needs_mask {
            ops_spec::logit_softcap_mask_fp16(
                &OnecatLogitSoftcapDesc {
                    logits: self.d_logits.as_mut_ptr(),
                    num_rows,
                    local_vocab_size: local_vocab,
                    vocab_offset,
                    unpadded_vocab_size: u,
                    softcap: softcap.max(0.0),
                    logits_fp32: false,
                },
                stream,
            )?;
        }
        if run_local_argmax && self.vocab_owned() {
            ops_lm_head::local_argmax_fp16(
                DevicePtr::from_buf(&self.d_logits),
                DeviceMutPtr::from_buf(&self.d_local_max_vals),
                DeviceMutPtr::from_buf(&self.d_local_max_ids),
                num_rows,
                self.vocab_local,
                self.vocab_offset,
                stream,
            )?;
            self.mark_local_argmax_ready();
        }
        Ok(())
    }

    /// Runs Qwen3.5/3.8 lossless `BoundedW8A8` Target Verify greedy argmax (`M <= 40`),
    /// falling back transparently to exact FP16 `project_and_local_argmax` + `finish_greedy_argmax`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_bounded_w8a8_verify_argmax(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        lm_input: DevicePtr,
        num_tokens: i32,
        out_token_ids: DeviceMutPtr,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let used_bounded = if num_tokens <= 256
            && self.vocab_owned()
            && self.can_capture_argmax(comm)
            && !self.d_local_argmax_packed.is_empty()
            && let (Some(bh), Some(fp16_ptr)) =
                (self.bounded_w8a8.as_ref(), self.weight.as_fp16_ptr())
        {
            ops_lm_head::bounded_int8_lm_head_phase1(
                &OnecatBoundedLmHeadDesc {
                    x_fp16: lm_input.as_ptr(),
                    w_fp16: fp16_ptr.as_ptr(),
                    w_i8: bh.w_i8.as_ptr(),
                    s_g128_fp16: bh.s_g128.as_ptr(),
                    e_row_l2: DevicePtr::from_buf(&bh.e_row_l2).as_typed_ptr::<f32>(),
                    workspace: ws_ptr.as_mut_ptr(),
                    workspace_bytes: ws_bytes,
                    out_packed: self.d_local_argmax_packed.as_mut_ptr(),
                    m: num_tokens,
                    n_local: self.vocab_local,
                    k: self.hidden_size,
                    vocab_offset: self.vocab_offset,
                    ..Default::default()
                },
                stream,
            )?;
            let gather_packed = if self.tp_size > 1 {
                let comm_ref = require_comm(comm, "bounded W8A8 phase1 all_gather")?;
                ops_comm::all_gather(
                    comm_ref,
                    DevicePtr::from_buf(&self.d_local_argmax_packed),
                    DeviceMutPtr::from_buf(&self.d_gather_argmax_packed),
                    (num_tokens as usize) * 2,
                    OnecatDtype::ONECAT_DTYPE_INT32,
                    stream,
                )?;
                DevicePtr::from_buf(&self.d_gather_argmax_packed)
            } else {
                DevicePtr::from_buf(&self.d_local_argmax_packed)
            };
            ops_lm_head::bounded_int8_lm_head_phase2(
                &OnecatBoundedLmHeadDesc {
                    x_fp16: lm_input.as_ptr(),
                    w_fp16: fp16_ptr.as_ptr(),
                    gather_packed: gather_packed.as_ptr(),
                    workspace: ws_ptr.as_mut_ptr(),
                    workspace_bytes: ws_bytes,
                    out_packed: self.d_local_argmax_packed.as_mut_ptr(),
                    tp_size: self.tp_size as i32,
                    m: num_tokens,
                    n_local: self.vocab_local,
                    k: self.hidden_size,
                    vocab_offset: self.vocab_offset,
                    ..Default::default()
                },
                stream,
            )?;
            true
        } else {
            self.project_and_local_argmax(
                sess, lm_input, num_tokens, ws_ptr, ws_bytes, 0, 0, stream,
            )?;
            false
        };
        if used_bounded {
            self.finish_packed_argmax(comm, num_tokens, out_token_ids, stream)
        } else {
            self.finish_greedy_argmax(comm, num_tokens, out_token_ids, true, false, false, stream)
        }
    }

    /// Runs Qwen3.5/3.8 hot-vocab NVFP4 QPN2 draft LM head + local argmax (or exact FP16 fallback).
    #[allow(clippy::too_many_arguments)]
    pub fn run_hot_nvfp4_draft_and_local_argmax(
        &self,
        sess: &Session,
        lm_input: DevicePtr,
        num_rows: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if let Some(ref draft_head) = self.hot_nvfp4_draft {
            if self.vocab_owned() || self.rank == 0 {
                let mut ran_fused_m1 = false;
                if num_rows == 1
                    && let LinearWeight::Nvfp4 {
                        codes,
                        scales,
                        global_scale,
                        layout: OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2,
                        n,
                        k,
                    } = draft_head.weight
                    && n == draft_head.vocab_local
                {
                    match ops_lm_head::nvfp4_gemm_qpn2_m1_argmax_remap(
                        sess,
                        &OnecatNvfp4ArgmaxRemapDesc {
                            a_fp16: lm_input.as_ptr(),
                            w_codes: codes.as_ptr(),
                            w_scales: scales.as_ptr(),
                            global_scale,
                            vocab_map: DevicePtr::from_buf(&draft_head.d_vocab_ids)
                                .as_typed_ptr::<i32>(),
                            out_packed: self.d_local_argmax_packed.as_mut_ptr(),
                            workspace: ws_ptr.as_mut_ptr(),
                            workspace_bytes: ws_bytes,
                            n,
                            k,
                        },
                        stream,
                    ) {
                        Ok(()) => ran_fused_m1 = true,
                        Err(err) if is_unsupported(&err) => {}
                        Err(err) => return Err(err),
                    }
                }
                if !ran_fused_m1 {
                    draft_head.weight.forward(
                        sess,
                        lm_input.as_ptr(),
                        self.d_logits.as_mut_ptr(),
                        num_rows,
                        ws_ptr.as_mut_ptr(),
                        ws_bytes,
                        stream,
                    )?;
                    ops_lm_head::local_argmax_remap_fp16(
                        DevicePtr::from_buf(&self.d_logits),
                        DevicePtr::from_buf(&draft_head.d_vocab_ids),
                        DeviceMutPtr::from_buf(&self.d_local_argmax_packed),
                        num_rows,
                        draft_head.vocab_local,
                        stream,
                    )?;
                }
            }
            return Ok(());
        }
        self.project_and_local_argmax(sess, lm_input, num_rows, ws_ptr, ws_bytes, 0, 0, stream)
    }

    /// Finishes Qwen3.5/3.8 hot-vocab NVFP4 draft greedy argmax (`top1x_argmax` / packed AllGather).
    pub fn finish_hot_nvfp4_draft_argmax(
        &self,
        comm: Option<&Comm>,
        num_rows: i32,
        out_token_ids: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.hot_nvfp4_draft.is_some() {
            return self.finish_packed_argmax(comm, num_rows, out_token_ids, stream);
        }
        self.finish_greedy_argmax(comm, num_rows, out_token_ids, true, false, false, stream)
    }

    pub(super) fn finish_packed_argmax(
        &self,
        comm: Option<&Comm>,
        num_rows: i32,
        out_token_ids: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.tp_size > 1 {
            let comm_ref = require_comm(comm, "packed greedy argmax")?;
            if (self.tp_size == 2 || self.tp_size == 4) && num_rows <= 512 {
                match ops_comm::top1x_argmax(
                    comm_ref,
                    DevicePtr::from_buf(&self.d_local_argmax_packed),
                    out_token_ids,
                    num_rows,
                    stream,
                ) {
                    Ok(()) => return Ok(()),
                    Err(err) if is_unsupported(&err) => {}
                    Err(err) => return Err(err),
                }
            }
            ops_comm::all_gather(
                comm_ref,
                DevicePtr::from_buf(&self.d_local_argmax_packed),
                DeviceMutPtr::from_buf(&self.d_gather_argmax_packed),
                (num_rows as usize) * 2,
                OnecatDtype::ONECAT_DTYPE_INT32,
                stream,
            )?;
            ops_lm_head::reduce_packed_argmax(
                DevicePtr::from_buf(&self.d_gather_argmax_packed),
                out_token_ids,
                self.tp_size as i32,
                num_rows,
                stream,
            )
        } else {
            ops_lm_head::reduce_packed_argmax(
                DevicePtr::from_buf(&self.d_local_argmax_packed),
                out_token_ids,
                1,
                num_rows,
                stream,
            )
        }
    }

    /// Runs Qwen4 lossless INT4-QPN4 (64-cand/rank = 256 global) or INT8-QPN8 coarse + exact
    /// FP16 certification greedy argmax.
    #[allow(clippy::too_many_arguments)]
    pub fn run_qpn8_certify_argmax(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        lm_input: DevicePtr,
        num_rows: i32,
        out_token_ids: DeviceMutPtr,
        broadcast_replicated: bool,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.vocab_owned()
            && num_rows > 0
            && num_rows <= 64
            && self.hidden_size >= 1024
            && (self.hidden_size % 128) == 0
            && let (Some(pw4), Some(fp16_ptr)) =
                (self.qpn4_draft.as_ref(), self.weight.as_fp16_ptr())
        {
            ops_lm_head::lm_head_int4_qpn4_certify_fp16_sm70(
                &OnecatLmHeadQpnDesc {
                    input: lm_input.as_ptr(),
                    codes: pw4.codes.as_ptr(),
                    scales_f16: pw4.scales_f16.as_ptr(),
                    fp16_weight: fp16_ptr.as_ptr(),
                    out_vals: DeviceMutPtr::from_buf(&self.d_local_max_vals)
                        .as_typed_mut_ptr::<f32>(),
                    out_ids: DeviceMutPtr::from_buf(&self.d_local_max_ids)
                        .as_typed_mut_ptr::<i32>(),
                    m: num_rows,
                    n: self.vocab_local,
                    k: self.hidden_size,
                    vocab_offset: self.vocab_offset,
                    ..Default::default()
                },
                stream,
            )?;
            self.mark_local_argmax_ready();
            return self.finish_greedy_argmax(
                comm,
                num_rows,
                out_token_ids,
                broadcast_replicated,
                true,
                true,
                stream,
            );
        }
        if self.vocab_owned()
            && num_rows > 0
            && num_rows <= 64
            && let (Some(pw), Some(fp16_ptr)) =
                (self.qpn8_target.as_ref(), self.weight.as_fp16_ptr())
        {
            ops_lm_head::lm_head_int8_qpn8_certify_fp16_sm70(
                &OnecatLmHeadQpnDesc {
                    input: lm_input.as_ptr(),
                    codes: pw.codes.as_ptr(),
                    scales_f16: pw.scales_f16.as_ptr(),
                    fp16_weight: fp16_ptr.as_ptr(),
                    out_vals: DeviceMutPtr::from_buf(&self.d_local_max_vals)
                        .as_typed_mut_ptr::<f32>(),
                    out_ids: DeviceMutPtr::from_buf(&self.d_local_max_ids)
                        .as_typed_mut_ptr::<i32>(),
                    m: num_rows,
                    n: self.vocab_local,
                    k: self.hidden_size,
                    vocab_offset: self.vocab_offset,
                    ..Default::default()
                },
                stream,
            )?;
            self.mark_local_argmax_ready();
            return self.finish_greedy_argmax(
                comm,
                num_rows,
                out_token_ids,
                broadcast_replicated,
                true,
                true,
                stream,
            );
        }
        self.project_and_local_argmax(sess, lm_input, num_rows, ws_ptr, ws_bytes, 8, 0, stream)?;
        self.finish_greedy_argmax(
            comm,
            num_rows,
            out_token_ids,
            broadcast_replicated,
            true,
            true,
            stream,
        )
    }

    /// Runs Qwen4 DFlash2 draft argmax (`HotVocabQpn4` / `Qpn4` / `Qpn8` + 1-hop P2P-LL top1x).
    #[allow(clippy::too_many_arguments)]
    pub fn run_qpn_draft_argmax(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        lm_input: DevicePtr,
        num_rows: i32,
        out_token_ids: DeviceMutPtr,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.vocab_owned()
            && num_rows > 0
            && num_rows <= 64
            && self.hidden_size >= 1024
            && (self.hidden_size % 128) == 0
        {
            if let Some(ref hot) = self.hot_qpn_draft {
                if num_rows <= 16 || self.hidden_size >= 2560 {
                    ops_lm_head::lm_head_int4_qpn4_hot_argmax_sm70(
                        &OnecatLmHeadQpnDesc {
                            input: lm_input.as_ptr(),
                            codes: hot.qpn4.codes.as_ptr(),
                            scales_f16: hot.qpn4.scales_f16.as_ptr(),
                            hot_ids: DevicePtr::from_buf(&hot.d_hot_ids).as_typed_ptr::<i32>(),
                            out_vals: DeviceMutPtr::from_buf(&self.d_local_max_vals)
                                .as_typed_mut_ptr::<f32>(),
                            out_ids: DeviceMutPtr::from_buf(&self.d_local_max_ids)
                                .as_typed_mut_ptr::<i32>(),
                            m: num_rows,
                            n: hot.hot_n,
                            k: self.hidden_size,
                            ..Default::default()
                        },
                        stream,
                    )?;
                } else {
                    ops_lm_head::lm_head_int8_qpn8_hot_argmax_sm70(
                        &OnecatLmHeadQpnDesc {
                            input: lm_input.as_ptr(),
                            codes: hot.qpn8.codes.as_ptr(),
                            scales_f16: hot.qpn8.scales_f16.as_ptr(),
                            hot_ids: DevicePtr::from_buf(&hot.d_hot_ids).as_typed_ptr::<i32>(),
                            out_vals: DeviceMutPtr::from_buf(&self.d_local_max_vals)
                                .as_typed_mut_ptr::<f32>(),
                            out_ids: DeviceMutPtr::from_buf(&self.d_local_max_ids)
                                .as_typed_mut_ptr::<i32>(),
                            m: num_rows,
                            n: hot.hot_n,
                            k: self.hidden_size,
                            ..Default::default()
                        },
                        stream,
                    )?;
                }
                self.mark_local_argmax_ready();
                return self.finish_greedy_argmax(
                    comm,
                    num_rows,
                    out_token_ids,
                    true,
                    true,
                    true,
                    stream,
                );
            }
            if (num_rows <= 16 || self.hidden_size >= 2560)
                && let Some(ref pw4) = self.qpn4_draft
            {
                ops_lm_head::lm_head_int4_qpn4_argmax_sm70(
                    &OnecatLmHeadQpnDesc {
                        input: lm_input.as_ptr(),
                        codes: pw4.codes.as_ptr(),
                        scales_f16: pw4.scales_f16.as_ptr(),
                        out_vals: DeviceMutPtr::from_buf(&self.d_local_max_vals)
                            .as_typed_mut_ptr::<f32>(),
                        out_ids: DeviceMutPtr::from_buf(&self.d_local_max_ids)
                            .as_typed_mut_ptr::<i32>(),
                        m: num_rows,
                        n: self.vocab_local,
                        k: self.hidden_size,
                        vocab_offset: self.vocab_offset,
                        ..Default::default()
                    },
                    stream,
                )?;
                self.mark_local_argmax_ready();
                return self.finish_greedy_argmax(
                    comm,
                    num_rows,
                    out_token_ids,
                    true,
                    true,
                    true,
                    stream,
                );
            }
            if let Some(ref pw8) = self.qpn8_target {
                ops_lm_head::lm_head_int8_qpn8_argmax_sm70(
                    &OnecatLmHeadQpnDesc {
                        input: lm_input.as_ptr(),
                        codes: pw8.codes.as_ptr(),
                        scales_f16: pw8.scales_f16.as_ptr(),
                        out_vals: DeviceMutPtr::from_buf(&self.d_local_max_vals)
                            .as_typed_mut_ptr::<f32>(),
                        out_ids: DeviceMutPtr::from_buf(&self.d_local_max_ids)
                            .as_typed_mut_ptr::<i32>(),
                        m: num_rows,
                        n: self.vocab_local,
                        k: self.hidden_size,
                        vocab_offset: self.vocab_offset,
                        ..Default::default()
                    },
                    stream,
                )?;
                self.mark_local_argmax_ready();
                return self.finish_greedy_argmax(
                    comm,
                    num_rows,
                    out_token_ids,
                    true,
                    true,
                    true,
                    stream,
                );
            }
        }
        self.run_qpn8_certify_argmax(
            sess,
            comm,
            lm_input,
            num_rows,
            out_token_ids,
            true,
            ws_ptr,
            ws_bytes,
            stream,
        )
    }

    /// Returns `true` when INT4-QPN4 coarse + exact FP16 Stage-2 certified local argmax is ready.
    #[inline]
    pub fn has_qpn4_certify(&self) -> bool {
        self.vocab_owned() && self.qpn4_draft.is_some() && self.weight.as_fp16_ptr().is_some()
    }

    /// Projects `[num_rows, hidden_size]` into local `d_local_max_vals` / `d_local_max_ids` via
    /// INT4-QPN4 Stage-1 + exact FP16 Stage-2 certification (64 cands/rank = 256 global on TP4).
    /// Returns `Ok(true)` when executed; `Ok(false)` when caller should run exact FP16 fallback.
    pub fn project_qpn4_certify_local_argmax(
        &self,
        lm_input: DevicePtr,
        num_rows: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        if self.vocab_owned()
            && (1..=512).contains(&num_rows)
            && let (Some(pw4), Some(fp16_ptr)) =
                (self.qpn4_draft.as_ref(), self.weight.as_fp16_ptr())
        {
            ops_lm_head::lm_head_int4_qpn4_certify_fp16_sm70(
                &OnecatLmHeadQpnDesc {
                    input: lm_input.as_ptr(),
                    codes: pw4.codes.as_ptr(),
                    scales_f16: pw4.scales_f16.as_ptr(),
                    fp16_weight: fp16_ptr.as_ptr(),
                    out_vals: DeviceMutPtr::from_buf(&self.d_local_max_vals)
                        .as_typed_mut_ptr::<f32>(),
                    out_ids: DeviceMutPtr::from_buf(&self.d_local_max_ids)
                        .as_typed_mut_ptr::<i32>(),
                    m: num_rows,
                    n: self.vocab_local,
                    k: self.hidden_size,
                    vocab_offset: self.vocab_offset,
                    ..Default::default()
                },
                stream,
            )?;
            self.mark_local_argmax_ready();
            return Ok(true);
        }
        Ok(false)
    }

    /// Writes each row's packed top-64 for sampling into `out_packed` without full FP16 logits
    /// (`self.d_logits` holds the INT4 ones afterwards). `Ok(false)`: not available for this head
    /// or row count, nothing was launched.
    pub fn project_sampled_topk(
        &self,
        lm_input: DevicePtr,
        num_rows: i32,
        out_packed: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<bool> {
        let parts = if num_rows <= 8 { 10 } else { 5 };
        if !self.vocab_owned()
            || !(1..=32).contains(&num_rows)
            || self.vocab_local < 65_536
            || self.vocab_local % (parts * 8) != 0
            || self.hidden_size % 256 != 0
            || self.hidden_size > 4096
        {
            return Ok(false);
        }
        let (Some(pw4), Some(fp16_ptr)) = (self.qpn4_draft.as_ref(), self.weight.as_fp16_ptr())
        else {
            return Ok(false);
        };
        ops_lm_head::lm_head_int4_qpn4_sampled_topk_sm70(
            &OnecatLmHeadQpnDesc {
                input: lm_input.as_ptr(),
                codes: pw4.codes.as_ptr(),
                scales_f16: pw4.scales_f16.as_ptr(),
                fp16_weight: fp16_ptr.as_ptr(),
                m: num_rows,
                n: self.vocab_local,
                k: self.hidden_size,
                vocab_offset: self.vocab_offset,
                ..Default::default()
            },
            DeviceMutPtr::from_buf(&self.d_logits),
            out_packed,
            stream,
        )?;
        Ok(true)
    }

    /// Projects `[num_rows, hidden_size]` into `self.d_logits` using prepacked INT8-QPN8 HMMA884
    /// (47 dB SQNR, 2x smaller HBM traffic for speculative draft logits), falling back to exact
    /// FP16 `project_logits_only` when QPN8 is unavailable or `num_rows > 512`.
    #[allow(clippy::too_many_arguments)]
    pub fn project_qpn8_logits_only(
        &self,
        sess: &Session,
        lm_input: DevicePtr,
        num_rows: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        hmma_max_m: i32,
        min_hmma_vocab: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.vocab_owned()
            && (1..=512).contains(&num_rows)
            && let Some(pw8) = self.qpn8_target.as_ref()
        {
            let mut outs = [self.d_logits.as_mut_ptr()];
            let n_list = [self.vocab_local];
            ops_linear::gemm_int8_qpn8_sm70(
                &OnecatGemmInt8Qpn8Desc {
                    a: lm_input.as_ptr(),
                    codes: pw8.codes.as_ptr(),
                    scales_f16: pw8.scales_f16.as_ptr(),
                    outputs: outs.as_mut_ptr(),
                    n_list: n_list.as_ptr(),
                    num_outs: 1,
                    m: num_rows,
                    k: self.hidden_size,
                    alpha: 1.0,
                    ..Default::default()
                },
                stream,
            )?;
            return Ok(());
        }
        self.project_logits_only(
            sess,
            lm_input,
            num_rows,
            ws_ptr,
            ws_bytes,
            hmma_max_m,
            min_hmma_vocab,
            stream,
        )
    }

    /// Projects `[num_rows, hidden_size]` into `self.d_logits` using prepacked INT4-QPN4 HMMA884
    /// (2x smaller HBM traffic than QPN8 for speculative draft logits, zero extra VRAM since
    /// `qpn4_draft` is already packed for certified target verify), falling back to QPN8 / FP16.
    #[allow(clippy::too_many_arguments)]
    pub fn project_qpn4_logits_only(
        &self,
        sess: &Session,
        lm_input: DevicePtr,
        num_rows: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        hmma_max_m: i32,
        min_hmma_vocab: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.vocab_owned()
            && (1..=512).contains(&num_rows)
            && (self.vocab_local % 32) == 0
            && (self.hidden_size % 64) == 0
            && let Some(pw4) = self.qpn4_draft.as_ref()
        {
            let mut outs = [self.d_logits.as_mut_ptr()];
            let n_list = [self.vocab_local];
            ops_linear::gemm_int4_qpn4_sm70(
                &OnecatGemmInt8Qpn8Desc {
                    a: lm_input.as_ptr(),
                    codes: pw4.codes.as_ptr(),
                    scales_f16: pw4.scales_f16.as_ptr(),
                    outputs: outs.as_mut_ptr(),
                    n_list: n_list.as_ptr(),
                    num_outs: 1,
                    m: num_rows,
                    k: self.hidden_size,
                    alpha: 1.0,
                    ..Default::default()
                },
                stream,
            )?;
            return Ok(());
        }
        self.project_qpn8_logits_only(
            sess,
            lm_input,
            num_rows,
            ws_ptr,
            ws_bytes,
            hmma_max_m,
            min_hmma_vocab,
            stream,
        )
    }
}
