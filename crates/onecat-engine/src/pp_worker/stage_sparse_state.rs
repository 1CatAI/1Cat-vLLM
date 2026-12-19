// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — PP Final-Stage Sparse Sampler VRAM Pool, Penalty/Bias/Bitmask & Top-K State.

use std::cell::RefCell;
use std::ffi::c_void;
use std::sync::Barrier;

use anyhow::{Result, bail};
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::spec::{
    self as ops_spec, OnecatLocalTopkDesc, OnecatPenaltyMaskDesc, SPARSE_TOPK_MAX_K,
    sparse_topk_packed_u32_stride,
};
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatStream, PinnedBuf, Session, VramPool,
    stream_sync,
};

use crate::engine::sampler::SEED_STEP_MIX;
use crate::request::MAX_TOP_LOGPROBS;

use super::stage_step_pack::{BiasCsr, PackedBitmaskBatch};
use super::wire::{PpStepWire, SlotPenaltyHistory, pad_slice};

pub(super) const SPARSE_K: usize = SPARSE_TOPK_MAX_K;
pub(super) const SPARSE_PACK_STRIDE: usize = sparse_topk_packed_u32_stride(SPARSE_K);

pub(super) const B_TEMP: usize = 0;
pub(super) const B_TOPP: usize = 1;
pub(super) const B_TOPK: usize = 2;
pub(super) const B_MINP: usize = 3;
const B_REP: usize = 4;
const B_PRES: usize = 5;
const B_FREQ: usize = 6;
pub(super) const B_ACNT: usize = 7;

thread_local! {
    static SPARSE_STATE: RefCell<Option<StageSparseState>> = const { RefCell::new(None) };
}

#[inline]
fn align256(n: usize) -> usize {
    (n + 255) & !255
}

#[inline]
pub(super) fn pinned_h2d<T: Copy + Send>(
    dst_dev: *mut c_void,
    pinned: &mut PinnedBuf<T>,
    src: &[T],
    stream: OnecatStream,
) -> Result<()> {
    let n = src.len();
    if n == 0 {
        return Ok(());
    }
    if n <= pinned.len() {
        pinned[..n].copy_from_slice(src);
        ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_raw(dst_dev), &pinned[..n], stream)
    } else {
        ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_raw(dst_dev), src, stream)
    }
}

#[inline]
pub(super) fn pinned_d2h<T: Copy + Send>(
    dst_pinned: &mut PinnedBuf<T>,
    src_dev: *const c_void,
    n: usize,
    stream: OnecatStream,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    ops_mem::memcpy_d2h_slice_async(&mut dst_pinned[..n], DevicePtr::from_raw(src_dev), stream)
}

pub(super) struct StageSparseState {
    _pool: VramPool,
    world_size: usize,
    max_seqs: usize,
    max_rows: usize,
    hist_cap: usize,
    bias_cap: usize,
    bitmask_rows_cap: usize,
    bitmask_words: usize,
    d_local_packed: *mut c_void,
    d_gather_packed: *mut c_void,
    pub(super) d_seq: [*mut c_void; 8],
    pub(super) d_seeds: *mut c_void,
    pub(super) d_draft_tokens: *mut c_void,
    pub(super) d_acc_tokens: *mut c_void,
    d_hist_offsets: *mut c_void,
    d_hist_ids: *mut c_void,
    d_hist_counts: *mut c_void,
    d_bias_offsets: *mut c_void,
    d_bias_ids: *mut c_void,
    d_bias_vals: *mut c_void,
    d_row_bitmask_idx: *mut c_void,
    d_bitmask: *mut c_void,
    pub(super) d_out_logprobs: *mut c_void,
    pub(super) d_out_top_lp_vals: *mut c_void,
    pub(super) d_out_top_lp_ids: *mut c_void,
    pub(super) d_spec_row_temps: *mut c_void,
    pub(super) d_spec_row_top_ps: *mut c_void,
    pub(super) d_spec_row_top_ks: *mut c_void,
    pub(super) d_spec_row_min_ps: *mut c_void,
    pub(super) d_spec_scratch_tokens: *mut c_void,
    // Pre-allocated pinned host staging buffers: avoids pageable cudaMemcpyAsync H2D/D2H stalls
    // holding libcuda's process-global UVA rwlock on NVIDIA R575+/R580 multi-GPU drivers.
    pub(super) h_counts: PinnedBuf<i32>,
    pub(super) h_tokens: PinnedBuf<i32>,
    pub(super) h_draft_tokens: PinnedBuf<i32>,
    pub(super) h_temps: PinnedBuf<f32>,
    pub(super) h_top_p: PinnedBuf<f32>,
    pub(super) h_top_k: PinnedBuf<i32>,
    pub(super) h_min_p: PinnedBuf<f32>,
    h_rep: PinnedBuf<f32>,
    h_pres: PinnedBuf<f32>,
    h_freq: PinnedBuf<f32>,
    pub(super) h_seeds: PinnedBuf<u64>,
    pub(super) h_row_temps: PinnedBuf<f32>,
    pub(super) h_row_top_p: PinnedBuf<f32>,
    pub(super) h_row_top_k: PinnedBuf<i32>,
    pub(super) h_row_min_p: PinnedBuf<f32>,
    pub(super) h_gathered_packed: PinnedBuf<f32>,
    h_hist_offsets: PinnedBuf<i32>,
    h_hist_ids: PinnedBuf<i32>,
    h_hist_counts: PinnedBuf<i32>,
    h_bias_offsets: PinnedBuf<i32>,
    h_bias_ids: PinnedBuf<i32>,
    h_bias_vals: PinnedBuf<f32>,
    h_row_bitmask_idx: PinnedBuf<i32>,
    h_bitmask: PinnedBuf<u32>,
    pub(super) h_lp_vals: PinnedBuf<f32>,
    pub(super) h_top_vals: PinnedBuf<f32>,
    pub(super) h_top_ids: PinnedBuf<i32>,
    pub(super) hist: SlotPenaltyHistory,
}

impl StageSparseState {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn ensure<'a>(
        slot: &'a mut Option<Self>,
        sess: &Session,
        world_size: usize,
        req_seqs: usize,
        req_rows: usize,
        req_hist: usize,
        req_bias: usize,
        req_bitmask_rows: usize,
        req_bitmask_words: usize,
        tp_barrier: Option<&Barrier>,
        stream: Option<OnecatStream>,
    ) -> Result<&'a mut Self> {
        let need_new = slot.as_ref().is_none_or(|st| {
            st.world_size != world_size
                || req_seqs > st.max_seqs
                || req_rows > st.max_rows
                || req_hist > st.hist_cap
                || req_bias > st.bias_cap
                || (req_bitmask_rows > 0
                    && (req_bitmask_rows > st.bitmask_rows_cap
                        || req_bitmask_words > st.bitmask_words))
        });
        if need_new {
            // Drain GPU streams and lockstep-barrier all local TP ranks before freeing/allocating
            // VRAM + pinned buffers so cuMemAlloc_v2/cuMemFree_v2 never races with peer P2P-LL
            // kernels or pageable copies under NVIDIA R575+/R580's process-global UVA rwlock.
            if let Some(s) = stream {
                stream_sync(s)?;
            }
            if let Some(bar) = tp_barrier {
                bar.wait();
            }
            let (hist, prev_seqs, prev_rows, prev_hist, prev_bias, prev_bm_rows, prev_bm_words) =
                match slot.take() {
                    Some(s) => (
                        s.hist,
                        s.max_seqs,
                        s.max_rows,
                        s.hist_cap,
                        s.bias_cap,
                        s.bitmask_rows_cap,
                        s.bitmask_words,
                    ),
                    None => (SlotPenaltyHistory::default(), 0, 0, 0, 0, 0, 0),
                };
            let max_seqs = req_seqs.max(prev_seqs).max(64);
            let max_rows = req_rows.max(prev_rows).max(512);
            let hist_cap = req_hist.max(prev_hist).max(262_144);
            let bias_cap = req_bias.max(prev_bias).max(4_096);
            let bitmask_rows_cap = if req_bitmask_rows > 0 {
                req_bitmask_rows.max(prev_bm_rows).max(64)
            } else {
                prev_bm_rows
            };
            let bitmask_words = if req_bitmask_rows > 0 {
                req_bitmask_words.max(prev_bm_words).max(1)
            } else {
                prev_bm_words
            };
            let local_b = max_rows * SPARSE_PACK_STRIDE * 4;
            let gather_b = world_size.max(1) * local_b;
            let seq_b = max_seqs * 4;
            let seq_off_b = (max_seqs + 1) * 4;
            let row_b = max_rows * 4;
            let hist_b = hist_cap * 4;
            let bias_b = bias_cap * 4;
            let top_lp_b = max_rows * MAX_TOP_LOGPROBS * 4;
            let bitmask_elems = (bitmask_rows_cap * bitmask_words).max(1);
            let bitmask_b = bitmask_elems * 4;
            let total = align256(local_b)
                + align256(gather_b)
                + align256(row_b * 2)
                + 8 * align256(seq_b)
                + 9 * align256(row_b)
                + 2 * align256(seq_off_b)
                + 2 * align256(hist_b)
                + 2 * align256(bias_b)
                + 2 * align256(top_lp_b)
                + align256(bitmask_b)
                + 8192;
            let pool = VramPool::new(sess, total)?;
            let alloc = |p: &VramPool, n: usize| p.alloc(n.max(4), 256);
            let d_seq = [
                alloc(&pool, seq_b)?,
                alloc(&pool, seq_b)?,
                alloc(&pool, seq_b)?,
                alloc(&pool, seq_b)?,
                alloc(&pool, seq_b)?,
                alloc(&pool, seq_b)?,
                alloc(&pool, seq_b)?,
                alloc(&pool, seq_b)?,
            ];
            let d_local_packed = alloc(&pool, local_b)?;
            let d_gather_packed = alloc(&pool, gather_b)?;
            let d_seeds = alloc(&pool, row_b * 2)?;
            let d_draft_tokens = alloc(&pool, row_b)?;
            let d_acc_tokens = alloc(&pool, row_b)?;
            let d_hist_offsets = alloc(&pool, seq_off_b)?;
            let d_hist_ids = alloc(&pool, hist_b)?;
            let d_hist_counts = alloc(&pool, hist_b)?;
            let d_bias_offsets = alloc(&pool, seq_off_b)?;
            let d_bias_ids = alloc(&pool, bias_b)?;
            let d_bias_vals = alloc(&pool, bias_b)?;
            let d_row_bitmask_idx = alloc(&pool, row_b)?;
            let d_bitmask = alloc(&pool, bitmask_b)?;
            let d_out_logprobs = alloc(&pool, row_b)?;
            let d_out_top_lp_vals = alloc(&pool, top_lp_b)?;
            let d_out_top_lp_ids = alloc(&pool, top_lp_b)?;
            let d_spec_row_temps = alloc(&pool, row_b)?;
            let d_spec_row_top_ps = alloc(&pool, row_b)?;
            let d_spec_row_top_ks = alloc(&pool, row_b)?;
            let d_spec_row_min_ps = alloc(&pool, row_b)?;
            let d_spec_scratch_tokens = alloc(&pool, row_b)?;
            let h_counts = PinnedBuf::zeroed(max_seqs)?;
            let h_tokens = PinnedBuf::zeroed(max_rows)?;
            let h_draft_tokens = PinnedBuf::zeroed(max_rows)?;
            let h_temps = PinnedBuf::zeroed(max_seqs)?;
            let h_top_p = PinnedBuf::zeroed(max_seqs)?;
            let h_top_k = PinnedBuf::zeroed(max_seqs)?;
            let h_min_p = PinnedBuf::zeroed(max_seqs)?;
            let h_rep = PinnedBuf::zeroed(max_seqs)?;
            let h_pres = PinnedBuf::zeroed(max_seqs)?;
            let h_freq = PinnedBuf::zeroed(max_seqs)?;
            let h_seeds = PinnedBuf::zeroed(max_rows)?;
            let h_row_temps = PinnedBuf::zeroed(max_rows)?;
            let h_row_top_p = PinnedBuf::zeroed(max_rows)?;
            let h_row_top_k = PinnedBuf::zeroed(max_rows)?;
            let h_row_min_p = PinnedBuf::zeroed(max_rows)?;
            let h_gathered_packed =
                PinnedBuf::zeroed(world_size.max(1) * max_rows * SPARSE_PACK_STRIDE)?;
            let h_hist_offsets = PinnedBuf::zeroed(max_seqs + 1)?;
            let h_hist_ids = PinnedBuf::zeroed(hist_cap)?;
            let h_hist_counts = PinnedBuf::zeroed(hist_cap)?;
            let h_bias_offsets = PinnedBuf::zeroed(max_seqs + 1)?;
            let h_bias_ids = PinnedBuf::zeroed(bias_cap)?;
            let h_bias_vals = PinnedBuf::zeroed(bias_cap)?;
            let h_row_bitmask_idx = PinnedBuf::zeroed(max_rows)?;
            let h_bitmask = PinnedBuf::zeroed(bitmask_elems)?;
            let h_lp_vals = PinnedBuf::zeroed(max_rows)?;
            let h_top_vals = PinnedBuf::zeroed(max_rows * MAX_TOP_LOGPROBS)?;
            let h_top_ids = PinnedBuf::zeroed(max_rows * MAX_TOP_LOGPROBS)?;
            *slot = Some(Self {
                d_local_packed,
                d_gather_packed,
                d_seq,
                d_seeds,
                d_draft_tokens,
                d_acc_tokens,
                d_hist_offsets,
                d_hist_ids,
                d_hist_counts,
                d_bias_offsets,
                d_bias_ids,
                d_bias_vals,
                d_row_bitmask_idx,
                d_bitmask,
                d_out_logprobs,
                d_out_top_lp_vals,
                d_out_top_lp_ids,
                d_spec_row_temps,
                d_spec_row_top_ps,
                d_spec_row_top_ks,
                d_spec_row_min_ps,
                d_spec_scratch_tokens,
                h_counts,
                h_tokens,
                h_draft_tokens,
                h_temps,
                h_top_p,
                h_top_k,
                h_min_p,
                h_rep,
                h_pres,
                h_freq,
                h_seeds,
                h_row_temps,
                h_row_top_p,
                h_row_top_k,
                h_row_min_p,
                h_gathered_packed,
                h_hist_offsets,
                h_hist_ids,
                h_hist_counts,
                h_bias_offsets,
                h_bias_ids,
                h_bias_vals,
                h_row_bitmask_idx,
                h_bitmask,
                h_lp_vals,
                h_top_vals,
                h_top_ids,
                _pool: pool,
                world_size,
                max_seqs,
                max_rows,
                hist_cap,
                bias_cap,
                bitmask_rows_cap,
                bitmask_words,
                hist,
            });
            if let Some(bar) = tp_barrier {
                bar.wait();
            }
        }
        slot.as_mut()
            .ok_or_else(|| anyhow::anyhow!("StageSparseState not initialized"))
    }

    fn reset_slots(&mut self, slots: &[i32]) {
        self.hist.reset_slots(slots);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_penalties_and_topk_gather(
        &mut self,
        rank: usize,
        world_size: usize,
        tp_comm: Option<&Comm>,
        logits_ptr: *const c_void,
        sharded: bool,
        step: &PpStepWire,
        temps: &[f32],
        csr: &(Vec<i32>, Vec<i32>, Vec<i32>),
        bias_csr: &BiasCsr,
        packed_masks: &PackedBitmaskBatch,
        num_rows: usize,
        verify_k: i32,
        vocab_size: i32,
        run_topk: bool,
        stream: OnecatStream,
    ) -> Result<*const u32> {
        let b = step.input.num_seqs as usize;
        let local_vocab = if sharded {
            vocab_size / (world_size as i32)
        } else {
            vocab_size
        };
        let vocab_offset = if sharded {
            (rank as i32) * local_vocab
        } else {
            0
        };
        if sharded || rank == 0 {
            if logits_ptr.is_null() {
                bail!("stage sparse sampler: null logits_ptr on active rank {rank}");
            }
            let has_pen = step.has_penalties();
            let has_bias = !bias_csr.ids.is_empty();
            let has_mask = packed_masks.num_masked_rows > 0;
            if has_pen || has_bias || has_mask {
                let hd = verify_k > 1;
                let mut desc = OnecatPenaltyMaskDesc {
                    logits: logits_ptr as *mut c_void,
                    num_rows: num_rows as i32,
                    local_vocab_size: local_vocab,
                    vocab_offset,
                    full_vocab_size: vocab_size,
                    num_seqs: b as i32,
                    verify_k,
                    draft_row_stride: if hd { verify_k } else { 0 },
                    draft_col_offset: i32::from(hd),
                    ..OnecatPenaltyMaskDesc::default()
                };
                if has_pen {
                    pinned_h2d(
                        self.d_seq[B_REP],
                        &mut self.h_rep,
                        &pad_slice(&step.repetition_penalties, b, 1.0),
                        stream,
                    )?;
                    pinned_h2d(
                        self.d_seq[B_PRES],
                        &mut self.h_pres,
                        &pad_slice(&step.presence_penalties, b, 0.0),
                        stream,
                    )?;
                    pinned_h2d(
                        self.d_seq[B_FREQ],
                        &mut self.h_freq,
                        &pad_slice(&step.frequency_penalties, b, 0.0),
                        stream,
                    )?;
                    pinned_h2d(
                        self.d_hist_offsets,
                        &mut self.h_hist_offsets,
                        &csr.0,
                        stream,
                    )?;
                    desc.repetition_penalties = self.d_seq[B_REP] as *const f32;
                    desc.presence_penalties = self.d_seq[B_PRES] as *const f32;
                    desc.frequency_penalties = self.d_seq[B_FREQ] as *const f32;
                    desc.hist_offsets = self.d_hist_offsets as *const i32;
                    if !csr.1.is_empty() {
                        pinned_h2d(self.d_hist_ids, &mut self.h_hist_ids, &csr.1, stream)?;
                        pinned_h2d(self.d_hist_counts, &mut self.h_hist_counts, &csr.2, stream)?;
                        desc.hist_token_ids = self.d_hist_ids as *const i32;
                        desc.hist_token_counts = self.d_hist_counts as *const i32;
                    }
                    if hd {
                        desc.spec_draft_tokens = self.d_draft_tokens as *const i32;
                    }
                }
                if has_bias {
                    pinned_h2d(
                        self.d_bias_offsets,
                        &mut self.h_bias_offsets,
                        &bias_csr.offsets,
                        stream,
                    )?;
                    pinned_h2d(self.d_bias_ids, &mut self.h_bias_ids, &bias_csr.ids, stream)?;
                    pinned_h2d(
                        self.d_bias_vals,
                        &mut self.h_bias_vals,
                        &bias_csr.vals,
                        stream,
                    )?;
                    desc.bias_offsets = self.d_bias_offsets as *const i32;
                    desc.bias_token_ids = self.d_bias_ids as *const i32;
                    desc.bias_values = self.d_bias_vals as *const f32;
                }
                if has_mask {
                    pinned_h2d(
                        self.d_row_bitmask_idx,
                        &mut self.h_row_bitmask_idx,
                        &packed_masks.row_indices,
                        stream,
                    )?;
                    pinned_h2d(
                        self.d_bitmask,
                        &mut self.h_bitmask,
                        &packed_masks.words,
                        stream,
                    )?;
                    desc.grammar_bitmask = self.d_bitmask as *const u32;
                    desc.row_bitmask_indices = self.d_row_bitmask_idx as *const i32;
                    desc.bitmask_words = packed_masks.bitmask_words as i32;
                }
                ops_spec::apply_penalties_and_mask_fp16(&desc, stream)?;
            }
            if run_topk {
                pinned_h2d(self.d_seq[B_TEMP], &mut self.h_temps, temps, stream)?;
                ops_spec::local_topk_fp16(
                    &OnecatLocalTopkDesc {
                        logits: logits_ptr,
                        temperatures: self.d_seq[B_TEMP] as *const f32,
                        out_packed: self.d_local_packed as *mut u32,
                        num_rows: num_rows as i32,
                        local_vocab_size: local_vocab,
                        vocab_offset,
                        k: SPARSE_K as i32,
                        rows_per_seq: verify_k,
                        ..OnecatLocalTopkDesc::default()
                    },
                    stream,
                )?;
            }
        }
        if run_topk && sharded && world_size > 1 {
            let c = tp_comm.ok_or_else(|| {
                anyhow::anyhow!("TP > 1 requires Comm for sparse top-k all_gather")
            })?;
            ops_comm::all_gather(
                c,
                DevicePtr::from_raw(self.d_local_packed as *const c_void),
                DeviceMutPtr::from_raw(self.d_gather_packed),
                num_rows * SPARSE_PACK_STRIDE,
                OnecatDtype::ONECAT_DTYPE_INT32,
                stream,
            )?;
            Ok(self.d_gather_packed as *const u32)
        } else {
            Ok(self.d_local_packed as *const u32)
        }
    }

    pub(super) fn upload_filter_params(
        &mut self,
        step: &PpStepWire,
        b: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if step.seeds.len() != b {
            anyhow::bail!("PP sequence seed count mismatch");
        }
        pinned_h2d(self.d_seeds, &mut self.h_seeds, &step.seeds, stream)?;
        pinned_h2d(
            self.d_seq[B_TOPP],
            &mut self.h_top_p,
            &pad_slice(&step.top_ps, b, 1.0),
            stream,
        )?;
        pinned_h2d(
            self.d_seq[B_TOPK],
            &mut self.h_top_k,
            &pad_slice(&step.top_ks, b, -1),
            stream,
        )?;
        pinned_h2d(
            self.d_seq[B_MINP],
            &mut self.h_min_p,
            &pad_slice(&step.min_ps, b, 0.0),
            stream,
        )
    }

    pub(super) fn upload_verify_row_params(
        &mut self,
        step: &PpStepWire,
        b: usize,
        vk: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if step.seeds.len() != b {
            anyhow::bail!("PP verify sequence seed count mismatch");
        }
        let total = b * vk;
        let mut row_temps = Vec::with_capacity(total);
        let mut row_top_ps = Vec::with_capacity(total);
        let mut row_top_ks = Vec::with_capacity(total);
        let mut row_min_ps = Vec::with_capacity(total);
        let mut row_seeds = Vec::with_capacity(total);
        for s in 0..b {
            let t = step.temperatures.get(s).copied().unwrap_or(0.0);
            let p = step.top_ps.get(s).copied().unwrap_or(1.0);
            let k = step.top_ks.get(s).copied().unwrap_or(-1);
            let m = step.min_ps.get(s).copied().unwrap_or(0.0);
            let base_seed = step.seeds[s];
            for j in 0..vk {
                row_temps.push(t);
                row_top_ps.push(p);
                row_top_ks.push(k);
                row_min_ps.push(m);
                row_seeds.push(base_seed.wrapping_add((j as u64).wrapping_mul(SEED_STEP_MIX)));
            }
        }
        pinned_h2d(
            self.d_spec_row_temps,
            &mut self.h_row_temps,
            &row_temps,
            stream,
        )?;
        pinned_h2d(
            self.d_spec_row_top_ps,
            &mut self.h_row_top_p,
            &row_top_ps,
            stream,
        )?;
        pinned_h2d(
            self.d_spec_row_top_ks,
            &mut self.h_row_top_k,
            &row_top_ks,
            stream,
        )?;
        pinned_h2d(
            self.d_spec_row_min_ps,
            &mut self.h_row_min_p,
            &row_min_ps,
            stream,
        )?;
        pinned_h2d(self.d_seeds, &mut self.h_seeds, &row_seeds, stream)
    }
}

pub(super) fn build_step_csr(
    guard: &Option<StageSparseState>,
    step: &PpStepWire,
    b: usize,
) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
    if !step.has_penalties() {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    guard.as_ref().map_or_else(
        || (vec![0; b + 1], Vec::new(), Vec::new()),
        |s| s.hist.build_csr(&step.input.state_slots),
    )
}

pub(super) fn with_sparse_state<R>(f: impl FnOnce(&mut Option<StageSparseState>) -> R) -> R {
    SPARSE_STATE.with(|cell| {
        let mut guard = cell.borrow_mut();
        f(&mut guard)
    })
}

pub(super) fn reset_sparse_slots_tls(slots: &[i32]) {
    with_sparse_state(|guard| {
        if let Some(st) = guard.as_mut() {
            st.reset_slots(slots);
        }
    });
}

pub(super) fn preinit_sparse_state_tls(
    sess: &Session,
    world_size: usize,
    vocab_size: usize,
) -> Result<()> {
    let bm_words = vocab_size.div_ceil(32).max(1);
    with_sparse_state(|guard| {
        let _ = StageSparseState::ensure(
            guard, sess, world_size, 64, 512, 262_144, 4_096, 64, bm_words, None, None,
        )?;
        Ok(())
    })
}

pub(super) fn record_prompt_tokens_tls(
    sess: &Session,
    world_size: usize,
    step: &PpStepWire,
    tp_barrier: &Barrier,
    stream: OnecatStream,
) -> Result<()> {
    with_sparse_state(|guard| {
        StageSparseState::ensure(
            guard,
            sess,
            world_size,
            64,
            512,
            262_144,
            0,
            0,
            0,
            Some(tp_barrier),
            Some(stream),
        )?
        .hist
        .record_prompt(step);
        Ok(())
    })
}

pub(super) fn seed_penalty_slots_tls(
    sess: &Session,
    world_size: usize,
    seeds: &[(i32, Vec<(i32, i32)>)],
    tp_barrier: &Barrier,
    stream: OnecatStream,
) -> Result<()> {
    if seeds.is_empty() {
        return Ok(());
    }
    with_sparse_state(|guard| {
        StageSparseState::ensure(
            guard,
            sess,
            world_size,
            64,
            512,
            262_144,
            0,
            0,
            0,
            Some(tp_barrier),
            Some(stream),
        )?
        .hist
        .seed_slots(seeds);
        Ok(())
    })
}

pub(super) fn record_output_tokens_tls(state_slots: &[i32], tokens: &[i32]) {
    with_sparse_state(|guard| {
        if let Some(st) = guard.as_mut() {
            st.hist.record_outputs(state_slots, tokens);
        }
    });
}
