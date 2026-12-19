// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Unified LM-Head Execution Block (`UnifiedLmHead`).
//
// Consolidates all 5 duplicated `lm_head.rs` implementations (`qwen35_dense`, `qwen4_moe`,
// `deepseek_v41`, `inkling2`, `llama_qwen`), dispatched cleanly via `LmHeadAccelPolicy` and
// `LmHeadTop1Policy` while preserving 100% of every SM70 fast path and exact logprobs.

use std::ffi::c_void;
use std::ptr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Result, bail};
use onecat_ops::comm as ops_comm;
use onecat_ops::linear as ops_linear;
use onecat_ops::lm_head as ops_lm_head;
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatGemmFp16Desc,
    OnecatGemmFp16HmmaDesc, OnecatStream, P2pLlHandle, Session,
};
use onecat_plan::{LmHeadAccelPolicy, LmHeadTop1Policy};
use tracing::warn;

use crate::LinearWeight;

use super::lm_head_quant::{
    BoundedW8A8State, HotNvfp4DraftHead, HotQpnDraftHead, PackedQpnWeight,
    build_hot_nvfp4_draft_head, init_bounded_w8a8, pack_qpn8_qpn4_lm_heads,
};
use super::require_comm;

/// Backing LM-head weight representation across all 5 model families.
#[derive(Debug, Clone, Copy)]
pub enum LmHeadWeight {
    /// Generic polymorphic `LinearWeight` (FP16 / FP8 / NVFP4 / WNA16 / GGUF).
    Linear(LinearWeight),
    /// Raw FP16 `[vocab_local, hidden_size]` device pointer (Qwen3.5 / Qwen4 / DeepSeek-V4.1).
    RawFp16(DevicePtr),
    /// Inactive pipeline stage with no LM head (DeepSeek-V4.1 PP stages `0..PP-1`).
    Inactive,
}

impl LmHeadWeight {
    #[inline]
    pub fn as_fp16_ptr(&self) -> Option<DevicePtr> {
        match *self {
            Self::RawFp16(p) if !p.is_null() => Some(p),
            Self::Linear(LinearWeight::Fp16 { weight, .. }) if !weight.is_null() => Some(weight),
            _ => None,
        }
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        match *self {
            Self::Inactive => false,
            Self::RawFp16(p) => !p.is_null(),
            Self::Linear(_) => true,
        }
    }
}

/// Construction parameters for `UnifiedLmHead`.
pub struct LmHeadConfig {
    pub rank: usize,
    pub tp_size: usize,
    pub vocab_size: i32,
    pub hidden_size: i32,
    pub vocab_local: i32,
    pub vocab_offset: i32,
    pub sharded: bool,
    pub max_logit_rows: usize,
    pub max_full_logit_rows: usize,
    pub max_last_hidden_rows: usize,
    pub alloc_packed_argmax: bool,
    pub alloc_verify_tokens: usize,
    pub lm_head_policy: LmHeadAccelPolicy,
    pub top1_policy: LmHeadTop1Policy,
    pub weight: LmHeadWeight,
}

/// Unified LM-Head + distributed greedy Top-1 argmax + exact full-logits block.
pub struct UnifiedLmHead {
    pub rank: usize,
    pub tp_size: usize,
    pub vocab_size: i32,
    /// Original unpadded vocab size (`0` = `vocab_size`). Ranks owning tail rows mask to `-inf`.
    pub unpadded_vocab_size: i32,
    pub hidden_size: i32,
    pub vocab_local: i32,
    pub vocab_offset: i32,
    pub sharded: bool,
    pub lm_head_policy: LmHeadAccelPolicy,
    pub top1_policy: LmHeadTop1Policy,
    pub weight: LmHeadWeight,

    pub d_last_hidden: DeviceBuffer,
    pub d_logits: DeviceBuffer,
    pub d_full_logits: DeviceBuffer,
    pub d_local_max_vals: DeviceBuffer,
    pub d_local_max_ids: DeviceBuffer,
    pub d_gather_max_vals: DeviceBuffer,
    pub d_gather_max_ids: DeviceBuffer,
    pub d_local_argmax_packed: DeviceBuffer,
    pub d_gather_argmax_packed: DeviceBuffer,
    pub d_verify_tokens: DeviceBuffer,

    p2p_ll_handle: OnceLock<Option<P2pLlHandle>>,
    local_argmax_ready: AtomicBool,
    pub(super) bounded_w8a8: Option<BoundedW8A8State>,
    pub(super) hot_nvfp4_draft: Option<HotNvfp4DraftHead>,
    hot_nvfp4_initialized: bool,
    pub(super) qpn8_target: Option<PackedQpnWeight>,
    pub(super) qpn4_draft: Option<PackedQpnWeight>,
    pub(super) hot_qpn_draft: Option<HotQpnDraftHead>,
}

impl UnifiedLmHead {
    pub fn new(sess: &Session, cfg: LmHeadConfig, stream: OnecatStream) -> Result<Self> {
        let active = cfg.weight.is_active();
        let max_logit_rows = cfg.max_logit_rows.max(1);
        let max_full_rows = cfg.max_full_logit_rows.max(1);
        let max_last_rows = cfg.max_last_hidden_rows.max(1);

        let d_last_hidden = sess.alloc_buffer(max_last_rows * (cfg.hidden_size as usize) * 2)?;
        let logits_bytes = if !active {
            0
        } else if cfg.sharded {
            max_logit_rows * (cfg.vocab_local as usize) * 2
        } else if cfg.rank == 0 {
            max_logit_rows * (cfg.vocab_size as usize) * 2
        } else {
            0
        };
        let d_logits = sess.alloc_buffer(logits_bytes)?;
        let d_full_logits = sess.alloc_buffer(if active && cfg.sharded && cfg.tp_size > 1 {
            max_full_rows * (cfg.vocab_size as usize) * 2
        } else {
            0
        })?;
        let d_local_max_vals = sess.alloc_zeroed(max_logit_rows * 4, stream)?;
        let d_local_max_ids = sess.alloc_zeroed(max_logit_rows * 4, stream)?;
        let d_gather_max_vals = sess.alloc_zeroed(cfg.tp_size * max_logit_rows * 4, stream)?;
        let d_gather_max_ids = sess.alloc_zeroed(cfg.tp_size * max_logit_rows * 4, stream)?;
        let (d_local_argmax_packed, d_gather_argmax_packed) = if cfg.alloc_packed_argmax {
            (
                sess.alloc_zeroed(max_logit_rows * 8, stream)?,
                sess.alloc_zeroed(cfg.tp_size * max_logit_rows * 8, stream)?,
            )
        } else {
            (sess.alloc_buffer(0)?, sess.alloc_buffer(0)?)
        };
        let d_verify_tokens = if cfg.alloc_verify_tokens > 0 {
            sess.alloc_zeroed(cfg.alloc_verify_tokens * 4, stream)?
        } else {
            sess.alloc_buffer(0)?
        };

        Ok(Self {
            rank: cfg.rank,
            tp_size: cfg.tp_size,
            vocab_size: cfg.vocab_size,
            unpadded_vocab_size: 0,
            hidden_size: cfg.hidden_size,
            vocab_local: cfg.vocab_local,
            vocab_offset: cfg.vocab_offset,
            sharded: cfg.sharded,
            lm_head_policy: cfg.lm_head_policy,
            top1_policy: cfg.top1_policy,
            weight: cfg.weight,
            d_last_hidden,
            d_logits,
            d_full_logits,
            d_local_max_vals,
            d_local_max_ids,
            d_gather_max_vals,
            d_gather_max_ids,
            d_local_argmax_packed,
            d_gather_argmax_packed,
            d_verify_tokens,
            p2p_ll_handle: OnceLock::new(),
            local_argmax_ready: AtomicBool::new(false),
            bounded_w8a8: None,
            hot_nvfp4_draft: None,
            hot_nvfp4_initialized: false,
            qpn8_target: None,
            qpn4_draft: None,
            hot_qpn_draft: None,
        })
    }

    #[inline]
    pub fn with_unpadded_vocab_size(mut self, unpadded: i32) -> Self {
        self.unpadded_vocab_size = unpadded.clamp(0, self.vocab_size);
        self
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.weight.is_active()
    }

    #[inline]
    pub fn logits_ptr(&self) -> *const c_void {
        if self.is_active() && (self.sharded || self.rank == 0) {
            self.d_logits.as_ptr()
        } else {
            ptr::null()
        }
    }

    #[inline]
    pub fn is_sharded(&self) -> bool {
        self.sharded
    }

    /// Returns `true` when this rank owns a disjoint vocabulary slice (vocab-sharded on TP>1,
    /// or 100% of the vocabulary on TP=1 where `vocab_local == vocab_size, vocab_offset == 0`).
    #[inline]
    pub fn vocab_owned(&self) -> bool {
        self.sharded || self.tp_size == 1
    }

    #[inline]
    pub(super) fn mark_local_argmax_ready(&self) {
        self.local_argmax_ready.store(true, Ordering::Relaxed);
    }

    #[inline]
    fn has_local_argmax(&self) -> bool {
        self.sharded || (self.vocab_owned() && self.local_argmax_ready.load(Ordering::Relaxed))
    }

    #[inline]
    pub fn can_capture_argmax(&self, comm: Option<&Comm>) -> bool {
        self.vocab_owned() && (self.tp_size == 1 || comm.is_none_or(|c| c.has_nvlink_p2p()))
    }

    /// Returns the already-initialized TP4 NVLink P2P-LL handle, if probed and available.
    #[inline]
    pub fn p2p_ll_handle(&self) -> Option<&P2pLlHandle> {
        self.p2p_ll_handle.get().and_then(Option::as_ref)
    }

    /// Lazily initializes the TP4 NVLink P2P-LL handle once (lock-free, safe outside graph capture).
    /// When `strict_err` is true, returns initialization errors; otherwise warns and falls back cleanly.
    pub fn ensure_p2p_ll_ready(
        &self,
        comm: Option<&Comm>,
        strict_err: bool,
    ) -> Result<Option<&P2pLlHandle>> {
        if let Some(opt) = self.p2p_ll_handle.get() {
            return Ok(opt.as_ref());
        }
        if self.tp_size != 4 {
            return Ok(None);
        }
        let Some(c) = comm else {
            return Ok(None);
        };
        if !c.has_nvlink_p2p() {
            let _ = self.p2p_ll_handle.set(None);
            return Ok(None);
        }
        match P2pLlHandle::init(c) {
            Ok(handle) => {
                let _ = self.p2p_ll_handle.set(Some(handle));
                Ok(self.p2p_ll_handle())
            }
            Err(e) if strict_err => Err(e),
            Err(e) => {
                warn!(
                    rank = self.rank,
                    error = %e,
                    "P2pLlHandle::init unavailable; falling back to AllGather argmax"
                );
                let _ = self.p2p_ll_handle.set(None);
                Ok(None)
            }
        }
    }

    /// Initializes the lossless W8A8 `__dp4a` bounded Target Verify head (Qwen3.5/3.8 MTP).
    pub fn init_bounded_w8a8(&mut self, sess: &Session, stream: OnecatStream) -> Result<()> {
        if let Some(fp16_ptr) = self.weight.as_fp16_ptr() {
            self.bounded_w8a8 = init_bounded_w8a8(
                sess,
                fp16_ptr,
                self.vocab_local,
                self.hidden_size,
                self.vocab_owned(),
                self.rank,
                stream,
            )?;
        }
        Ok(())
    }

    /// Initializes INT8-QPN8 target-certify and optional INT4-QPN4 draft copies (Qwen4).
    pub fn init_qpn8_qpn4_heads(
        &mut self,
        sess: &Session,
        enable_qpn4: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        if let Some(fp16_ptr) = self.weight.as_fp16_ptr() {
            let (q8, q4) = pack_qpn8_qpn4_lm_heads(
                sess,
                fp16_ptr,
                self.vocab_owned(),
                self.vocab_local,
                self.hidden_size,
                enable_qpn4,
                stream,
            )?;
            self.qpn8_target = q8;
            self.qpn4_draft = q4;
        }
        Ok(())
    }

    pub fn set_hot_qpn_draft(&mut self, hot: HotQpnDraftHead) {
        self.hot_qpn_draft = Some(hot);
    }

    #[inline]
    pub fn has_hot_qpn_draft(&self) -> bool {
        self.hot_qpn_draft.is_some()
    }

    #[inline]
    pub fn qpn8_target(&self) -> Option<&PackedQpnWeight> {
        self.qpn8_target.as_ref()
    }

    #[inline]
    pub fn qpn4_draft(&self) -> Option<&PackedQpnWeight> {
        self.qpn4_draft.as_ref()
    }

    #[inline]
    pub fn max_logit_rows_cap(&self) -> usize {
        let row_elems = if self.sharded {
            self.vocab_local as usize
        } else {
            self.vocab_size as usize
        };
        if row_elems == 0 {
            0
        } else {
            self.d_logits.len() / (row_elems * 2)
        }
    }

    /// Lazily constructs the NVFP4 QPN2 hot-vocabulary draft head once in TP lockstep (Qwen3.5/3.8).
    pub fn ensure_hot_nvfp4_draft_ready(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        d_workspace: &DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.hot_nvfp4_initialized {
            return Ok(());
        }
        self.hot_nvfp4_initialized = true;
        let Some(fp16_ptr) = self.weight.as_fp16_ptr() else {
            return Ok(());
        };
        self.hot_nvfp4_draft = build_hot_nvfp4_draft_head(
            sess,
            comm,
            self.rank,
            self.tp_size,
            self.vocab_size,
            self.hidden_size,
            self.vocab_local,
            self.vocab_owned(),
            fp16_ptr,
            &self.d_local_max_vals,
            &self.d_gather_max_vals,
            d_workspace,
            stream,
        )?;
        Ok(())
    }

    /// Selects the rows of `d_hidden` to project through `lm_head`, gathering into `d_last_hidden`
    /// when `logit_token_indices` is provided or `num_tokens != num_seqs`.
    pub fn select_lm_input(
        &self,
        d_hidden: &DeviceBuffer,
        num_seqs: i32,
        num_tokens: i32,
        logit_token_indices: Option<&[i32]>,
        validate_bounds: bool,
        stream: OnecatStream,
    ) -> Result<(DevicePtr, i32)> {
        if num_tokens == num_seqs && logit_token_indices.is_none() {
            return Ok((DevicePtr::from_buf(d_hidden), num_seqs));
        }
        let Some(indices) = logit_token_indices else {
            if validate_bounds {
                bail!(
                    "logit_token_indices required when num_tokens ({num_tokens}) != num_seqs ({num_seqs})"
                );
            }
            return Ok((DevicePtr::from_buf(&self.d_last_hidden), num_seqs));
        };
        if validate_bounds && indices.len() != num_seqs as usize {
            bail!(
                "logit_token_indices len {} != num_seqs {num_seqs}",
                indices.len()
            );
        }
        let row_bytes = (self.hidden_size as usize) * 2;
        for (dst_row, &src_tok) in indices.iter().enumerate() {
            if validate_bounds && (src_tok < 0 || src_tok >= num_tokens) {
                bail!("logit_token_indices[{dst_row}]={src_tok} out of 0..{num_tokens}");
            }
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(&self.d_last_hidden, dst_row * row_bytes),
                DevicePtr::from_buf_offset(d_hidden, (src_tok as usize) * row_bytes),
                row_bytes,
                stream,
            )?;
        }
        Ok((
            DevicePtr::from_buf(&self.d_last_hidden),
            indices.len() as i32,
        ))
    }

    /// Projects `[num_rows, hidden_size]` FP16 hidden states into `self.d_logits` without local argmax.
    /// Uses SM70 HMMA884 FP16 GEMM when `1 <= num_rows <= hmma_max_m` and FP16 dimensions align.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn project_logits_only(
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
        if !self.is_active() || (!self.sharded && self.rank != 0) || num_rows <= 0 {
            return Ok(());
        }
        match self.weight {
            LmHeadWeight::Inactive => Ok(()),
            LmHeadWeight::RawFp16(w_ptr) => {
                let n_align = if min_hmma_vocab >= 4096 { 32 } else { 8 };
                if hmma_max_m > 0
                    && num_rows <= hmma_max_m
                    && self.vocab_local >= min_hmma_vocab
                    && (self.vocab_local % n_align) == 0
                    && (self.hidden_size % 64) == 0
                {
                    ops_linear::gemm_fp16_hmma_sm70(
                        sess,
                        &OnecatGemmFp16HmmaDesc {
                            a: lm_input.as_ptr(),
                            b: w_ptr.as_ptr(),
                            c: self.d_logits.as_mut_ptr(),
                            workspace: ws_ptr.as_mut_ptr(),
                            workspace_bytes: ws_bytes,
                            m: num_rows,
                            n: self.vocab_local,
                            k: self.hidden_size,
                            alpha: 1.0,
                        },
                        stream,
                    )
                } else {
                    let desc = OnecatGemmFp16Desc {
                        a: lm_input.as_ptr(),
                        b: w_ptr.as_ptr(),
                        bias: ptr::null(),
                        c: self.d_logits.as_mut_ptr(),
                        m: num_rows,
                        n: self.vocab_local,
                        k: self.hidden_size,
                        alpha: 1.0,
                        beta: 0.0,
                        out_fp32: false,
                        accumulate_fp32: true,
                    };
                    ops_linear::gemm_fp16(sess, &desc, stream)
                }
            }
            LmHeadWeight::Linear(w) => w.forward(
                sess,
                lm_input.as_ptr(),
                self.d_logits.as_mut_ptr(),
                num_rows,
                ws_ptr.as_mut_ptr(),
                ws_bytes,
                stream,
            ),
        }
    }

    /// Projects `[num_rows, hidden_size]` into `d_logits` and runs `local_argmax_fp16` when vocab-owned.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn project_and_local_argmax(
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
        if !self.is_active() || (!self.vocab_owned() && self.rank != 0) || num_rows <= 0 {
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
        )?;
        self.mask_padded_tail_fp16(num_rows, stream)?;
        if self.vocab_owned() {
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

    /// Runs 1-hop TP4 P2P-LL top1x directly into `d_verify_tokens` (used inside DeepSeek-V4.1 verify graphs).
    #[inline]
    pub fn try_fuse_p2p_ll_verify_top1x(
        &self,
        num_rows: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        if self.sharded
            && self.tp_size == 4
            && (1..=512).contains(&num_rows)
            && !self.d_verify_tokens.is_empty()
            && let Some(handle) = self.p2p_ll_handle()
        {
            ops_comm::p2p_ll_top1x(
                handle,
                DevicePtr::from_buf(&self.d_local_max_vals),
                DevicePtr::from_buf(&self.d_local_max_ids),
                DeviceMutPtr::from_buf(&self.d_verify_tokens),
                DeviceMutPtr::null(),
                num_rows,
                stream,
            )?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Completes deterministic global greedy Top-1 argmax over already-computed local maxes/logits.
    /// Uses 1-hop `p2p_ll_top1x_tp4` when `use_p2p_ll && top1_policy == P2pLl1HopTop1x`.
    #[allow(clippy::too_many_arguments)]
    pub fn finish_greedy_argmax(
        &self,
        comm: Option<&Comm>,
        num_rows: i32,
        out_token_ids: DeviceMutPtr,
        broadcast_replicated: bool,
        use_p2p_ll: bool,
        strict_p2p_ll_err: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        if !self.is_active() || num_rows <= 0 {
            return Ok(());
        }
        if self.has_local_argmax() {
            if self.tp_size > 1 {
                if use_p2p_ll
                    && self.top1_policy == LmHeadTop1Policy::P2pLl1HopTop1x
                    && self.tp_size == 4
                    && (1..=512).contains(&num_rows)
                    && let Some(handle) = self.ensure_p2p_ll_ready(comm, strict_p2p_ll_err)?
                {
                    ops_comm::p2p_ll_top1x(
                        handle,
                        DevicePtr::from_buf(&self.d_local_max_vals),
                        DevicePtr::from_buf(&self.d_local_max_ids),
                        out_token_ids,
                        DeviceMutPtr::null(),
                        num_rows,
                        stream,
                    )?;
                    return Ok(());
                }
                let comm_ref = require_comm(comm, "sharded greedy argmax")?;
                ops_comm::all_gather(
                    comm_ref,
                    DevicePtr::from_buf(&self.d_local_max_vals),
                    DeviceMutPtr::from_buf(&self.d_gather_max_vals),
                    num_rows as usize,
                    OnecatDtype::ONECAT_DTYPE_FP32,
                    stream,
                )?;
                ops_comm::all_gather(
                    comm_ref,
                    DevicePtr::from_buf(&self.d_local_max_ids),
                    DeviceMutPtr::from_buf(&self.d_gather_max_ids),
                    num_rows as usize,
                    OnecatDtype::ONECAT_DTYPE_INT32,
                    stream,
                )?;
                ops_lm_head::reduce_local_argmax(
                    DevicePtr::from_buf(&self.d_gather_max_vals),
                    DevicePtr::from_buf(&self.d_gather_max_ids),
                    out_token_ids,
                    self.tp_size as i32,
                    num_rows,
                    stream,
                )?;
            } else {
                ops_mem::memcpy_d2d_async(
                    out_token_ids,
                    DevicePtr::from_buf(&self.d_local_max_ids),
                    (num_rows as usize) * 4,
                    stream,
                )?;
            }
        } else {
            if self.rank == 0 {
                ops_lm_head::argmax_fp16(
                    DevicePtr::from_buf(&self.d_logits),
                    out_token_ids,
                    num_rows,
                    self.vocab_size,
                    false,
                    stream,
                )?;
            }
            if broadcast_replicated && self.tp_size > 1 {
                let comm_ref = require_comm(comm, "replicated greedy argmax broadcast")?;
                ops_comm::broadcast(comm_ref, out_token_ids, (num_rows as usize) * 4, 0, stream)?;
            }
        }
        Ok(())
    }

    /// Maximum rows fitting in pre-allocated `d_full_logits` for one sharded AllGather chunk.
    #[inline]
    pub fn max_full_logit_rows(&self) -> usize {
        if self.sharded && self.tp_size > 1 {
            let row_bytes = (self.vocab_size.max(1) as usize) * 2;
            self.d_full_logits.len() / row_bytes
        } else {
            usize::MAX
        }
    }

    /// Gathers exact `[num_rows, vocab_size]` FP16 logits starting at `row_start` across TP ranks
    /// into pre-allocated `d_full_logits` (zero hot-path `cuMemAlloc`).
    pub fn gather_full_logits_range(
        &self,
        comm: Option<&Comm>,
        row_start: usize,
        num_rows: usize,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        if !self.is_active() || num_rows == 0 {
            return Ok(self.logits_ptr());
        }
        let full_v = self.vocab_size as usize;
        if self.sharded && self.tp_size > 1 {
            let cap = self.max_full_logit_rows();
            if num_rows > cap {
                bail!(
                    "gather_full_logits_range: requested {num_rows} rows exceeds d_full_logits capacity {cap}"
                );
            }
            let comm_ref = require_comm(comm, "gather_full_logits_range")?;
            let local_v = self.vocab_local as usize;
            for r in 0..num_rows {
                let src = DevicePtr::from_buf_offset(&self.d_logits, (row_start + r) * local_v * 2);
                let dst = DeviceMutPtr::from_buf_offset(&self.d_full_logits, r * full_v * 2);
                ops_comm::all_gather(
                    comm_ref,
                    src,
                    dst,
                    local_v,
                    OnecatDtype::ONECAT_DTYPE_FP16,
                    stream,
                )?;
            }
            Ok(self.d_full_logits.as_ptr())
        } else {
            let ptr = self.logits_ptr();
            if ptr.is_null() {
                Ok(ptr)
            } else {
                Ok(DevicePtr::from_raw(ptr)
                    .byte_add(row_start * full_v * 2)
                    .as_ptr())
            }
        }
    }

    /// Gathers exact `[num_rows, vocab_size]` FP16 logits across TP ranks for non-greedy sampling.
    pub fn gather_full_logits(
        &self,
        comm: Option<&Comm>,
        num_rows: i32,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        if num_rows <= 0 {
            return Ok(self.logits_ptr());
        }
        self.gather_full_logits_range(comm, 0, num_rows as usize, stream)
    }
}

/// Finishes an N-gram speculative verify round's LM-head step (exact logits or greedy argmax+D2H).
#[allow(clippy::too_many_arguments)]
pub fn finish_ngram_verify_lm_head(
    sess: &Session,
    comm: Option<&Comm>,
    lm_head: &UnifiedLmHead,
    d_hidden: &DeviceBuffer,
    d_workspace: &DeviceBuffer,
    actual_tokens: i32,
    materialize_logits: bool,
    drafts: Vec<i32>,
    stream: OnecatStream,
) -> Result<(Vec<i32>, Vec<i32>)> {
    let ws_ptr = DeviceMutPtr::from_buf(d_workspace);
    let ws_bytes = d_workspace.len();
    if materialize_logits {
        lm_head.project_logits_only(
            sess,
            DevicePtr::from_buf(d_hidden),
            actual_tokens,
            ws_ptr,
            ws_bytes,
            0,
            0,
            stream,
        )?;
        return Ok((drafts, vec![0i32; actual_tokens as usize]));
    }
    lm_head.project_and_local_argmax(
        sess,
        DevicePtr::from_buf(d_hidden),
        actual_tokens,
        ws_ptr,
        ws_bytes,
        0,
        0,
        stream,
    )?;
    lm_head.finish_greedy_argmax(
        comm,
        actual_tokens,
        DeviceMutPtr::from_buf(&lm_head.d_verify_tokens),
        true,
        true,
        false,
        stream,
    )?;
    let mut verify_tokens = vec![0i32; actual_tokens as usize];
    lm_head
        .d_verify_tokens
        .copy_to_host_slice(&mut verify_tokens, stream)?;
    ops_mem::stream_sync(stream)?;
    Ok((drafts, verify_tokens))
}
