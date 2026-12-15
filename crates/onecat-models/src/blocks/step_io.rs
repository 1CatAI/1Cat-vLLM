// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Shared Step Metadata Device Staging & Double-Buffered Pinned H2D.

use std::ops::Range;
use std::sync::atomic::Ordering;

use anyhow::{Result, bail};
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, Event, OnecatStream, PinnedBuf, Session};

use crate::blocks::VisionBridge;
use crate::blocks::step_io_ring::{ACTIVE_DECODE_RING, ActiveDecodeRing, NEXT_RING_ID};
use crate::{GraphCaptureDims, MtpRoundInput, StepInput, VisionStepInput};

pub use crate::blocks::step_io_ring::{
    advance_active_decode_ring, clear_active_decode_ring, has_active_decode_ring,
};

fn alloc_pinned_bank(cfg: &StepStagingConfig, d: [usize; 4]) -> Result<[PinnedBuf<i32>; 8]> {
    let [toks, mb, mpad, mbt] = d;
    let pin = |on: bool, n: usize, v: i32| PinnedBuf::filled(if on { n } else { 0 }, v);
    Ok([
        PinnedBuf::filled(mpad, 0)?,
        PinnedBuf::filled(mpad, 0)?,
        pin(cfg.has_slot_mapping, mpad, 0)?,
        PinnedBuf::filled(mb, 1)?,
        PinnedBuf::filled(mb + 1, 0)?,
        pin(cfg.has_state_slots, mb, cfg.dummy_state_slot)?,
        pin(cfg.has_token_to_seq, toks.max(mpad), 0)?,
        PinnedBuf::filled(mb * mbt, -1)?,
    ])
}

/// Configuration for allocating `StepDeviceStaging` fixed device & pinned host staging buffers.
#[derive(Debug, Clone, Copy)]
pub struct StepStagingConfig {
    pub max_step_tokens: usize,
    pub max_batch: usize,
    pub max_pad_tokens: usize,
    pub max_blocks_per_seq_cap: usize,
    pub dummy_kv_block: i32,
    pub dummy_state_slot: i32,
    pub has_slot_mapping: bool,
    pub has_state_slots: bool,
    pub has_token_to_seq: bool,
    pub has_mrope_positions: bool,
}

/// Consolidated fixed-address step-metadata device buffers + A/B double-buffered pinned host ring.
pub struct StepDeviceStaging {
    pub max_step_tokens: usize,
    pub max_batch: usize,
    pub max_pad_tokens: usize,
    pub max_blocks_per_seq_cap: usize,
    pub d_token_ids: DeviceBuffer,
    pub d_positions: DeviceBuffer,
    pub d_slot_mapping: DeviceBuffer,
    pub d_block_table: DeviceBuffer,
    pub d_seq_lens: DeviceBuffer,
    pub d_query_start_loc: DeviceBuffer,
    pub d_state_slots: DeviceBuffer,
    pub d_token_to_seq: DeviceBuffer,
    /// Optional 3D M-RoPE position buffer `[max_step_tokens, 3]` INT32 for multimodal models.
    pub d_mrope_positions: Option<DeviceBuffer>,
    /// True only during multimodal prefill steps with uploaded 3D M-RoPE `[T, H, W]` coordinates.
    pub has_active_mrope: bool,
    h_mrope_positions: Vec<i32>,
    /// Optional VisionBridge attached on models whose runner delegates vision staging here.
    pub vision_bridge: Option<Box<VisionBridge>>,
    pub(super) pending_vision_inputs: Vec<VisionStepInput>,
    /// Active A/B pinned host staging bank index (`0` or `1`).
    pub active_buf: usize,
    /// Dedicated copy stream for zero-host-stall async metadata H2D staging.
    pub copy_stream: Option<OnecatStream>,
    /// Recorded on `copy_stream` after H2D; awaited on `compute_stream` via hardware event.
    pub h2d_ready_event: Option<Event>,
    pub(super) compute_done_event: Option<Event>,
    pub(super) slot_dma_done: [Option<Event>; 2],
    pub(super) slot_dma_inflight: [bool; 2],
    pub(super) last_row_bt_len: Vec<usize>,
    pub(super) row_upload_starts: Vec<usize>,
    pub(super) row_upload_lens: Vec<usize>,
    pub(super) bt_shadow: Vec<Vec<i32>>,
    pub(super) bt_shadow_valid: Vec<bool>,
    pub(super) d_slot_block_table: Option<DeviceBuffer>,
    pub(super) slot_bt_shadow: Vec<Vec<i32>>,
    pub(super) slot_bt_shadow_valid: Vec<bool>,
    pub(super) row_upload_target_slot: Vec<i32>,
    pub(super) row_cached_slot: Vec<i32>,
    pub(super) row_d2d_slot: Vec<i32>,
    pub(super) row_d2d_len: Vec<usize>,
    pub(super) row_d2d_clear_end: Vec<usize>,
    ring_id: u64,
    pub h_pad_tokens: PinnedBuf<i32>,
    pub h_pad_positions: PinnedBuf<i32>,
    pub h_pad_slots: PinnedBuf<i32>,
    pub h_pad_seq_lens: PinnedBuf<i32>,
    pub h_pad_q_start: PinnedBuf<i32>,
    pub h_pad_state_slots: PinnedBuf<i32>,
    pub h_pad_token_to_seq: PinnedBuf<i32>,
    pub h_pad_block_table: PinnedBuf<i32>,
    pub(super) h_alt: [PinnedBuf<i32>; 8],
}

impl StepDeviceStaging {
    pub fn alloc(sess: &Session, cfg: &StepStagingConfig, stream: OnecatStream) -> Result<Self> {
        let (max_step_tokens, max_batch) = (cfg.max_step_tokens.max(1), cfg.max_batch.max(1));
        let (max_pad_tokens, max_bt) = (
            cfg.max_pad_tokens.max(max_batch),
            cfg.max_blocks_per_seq_cap.max(1),
        );
        let _ = cfg.has_mrope_positions;
        let dims = [max_step_tokens, max_batch, max_pad_tokens, max_bt];
        let [t, p, sl, ql, qs, ss, t2s, bt] = alloc_pinned_bank(cfg, dims)?;
        let h_alt = alloc_pinned_bank(cfg, dims)?;
        let cp = sess.copy_stream();
        let opt = |on: bool, bytes: usize| -> Result<DeviceBuffer> {
            Ok(if on {
                sess.alloc_zeroed(bytes, stream)?
            } else {
                sess.alloc_buffer(0)?
            })
        };
        let d_block_table = sess.alloc_buffer(max_batch * max_bt * 4)?;
        d_block_table.memset(0xFF, stream)?;
        let slot_bt_bytes = max_batch * max_bt * 4;
        let d_slot_block_table = if cfg.has_state_slots && slot_bt_bytes <= 32 * 1024 * 1024 {
            let buf = sess.alloc_buffer(slot_bt_bytes)?;
            buf.memset(0xFF, stream)?;
            Some(buf)
        } else {
            None
        };
        Ok(Self {
            max_step_tokens,
            max_batch,
            max_pad_tokens,
            max_blocks_per_seq_cap: max_bt,
            d_token_ids: sess.alloc_zeroed(max_step_tokens * 4, stream)?,
            d_positions: sess.alloc_zeroed(max_step_tokens * 4, stream)?,
            d_slot_mapping: opt(cfg.has_slot_mapping, max_step_tokens * 4)?,
            d_block_table,
            d_seq_lens: sess.alloc_zeroed(max_batch * 4, stream)?,
            d_query_start_loc: sess.alloc_zeroed((max_batch + 1) * 4, stream)?,
            d_state_slots: opt(cfg.has_state_slots, max_batch * 4)?,
            d_token_to_seq: opt(cfg.has_token_to_seq, max_step_tokens * 4)?,
            d_mrope_positions: Some(sess.alloc_zeroed(3 * max_step_tokens * 4, stream)?),
            has_active_mrope: false,
            h_mrope_positions: Vec::new(),
            vision_bridge: None,
            pending_vision_inputs: Vec::new(),
            active_buf: 0,
            copy_stream: (!cp.is_null()).then_some(cp),
            h2d_ready_event: Some(Event::new(sess, false)?),
            compute_done_event: Some(Event::new(sess, false)?),
            slot_dma_done: [
                Some(Event::new(sess, false)?),
                Some(Event::new(sess, false)?),
            ],
            slot_dma_inflight: [false, false],
            last_row_bt_len: vec![0; max_batch],
            row_upload_starts: vec![0; max_batch],
            row_upload_lens: vec![0; max_batch],
            bt_shadow: vec![Vec::new(); max_batch],
            bt_shadow_valid: vec![false; max_batch],
            d_slot_block_table,
            slot_bt_shadow: vec![Vec::new(); max_batch],
            slot_bt_shadow_valid: vec![false; max_batch],
            row_upload_target_slot: vec![-1; max_batch],
            row_cached_slot: vec![-1; max_batch],
            row_d2d_slot: vec![-1; max_batch],
            row_d2d_len: vec![0; max_batch],
            row_d2d_clear_end: vec![0; max_batch],
            ring_id: NEXT_RING_ID.fetch_add(1, Ordering::Relaxed),
            h_pad_tokens: t,
            h_pad_positions: p,
            h_pad_slots: sl,
            h_pad_seq_lens: ql,
            h_pad_q_start: qs,
            h_pad_state_slots: ss,
            h_pad_token_to_seq: t2s,
            h_pad_block_table: bt,
            h_alt,
        })
    }

    fn opt_flags(&self) -> [bool; 3] {
        let (sl, t2s, st) = (
            &self.d_slot_mapping,
            &self.d_token_to_seq,
            &self.d_state_slots,
        );
        [!sl.is_empty(), !t2s.is_empty(), !st.is_empty()]
    }

    fn as_decode_ring(&self, block_size: i32) -> ActiveDecodeRing {
        let d_slot = if self.d_slot_mapping.is_empty() {
            DeviceMutPtr::null()
        } else {
            DeviceMutPtr::from_buf(&self.d_slot_mapping)
        };
        ActiveDecodeRing {
            ring_id: self.ring_id,
            d_tok: DeviceMutPtr::from_buf(&self.d_token_ids),
            d_pos: DeviceMutPtr::from_buf(&self.d_positions),
            d_sl: DeviceMutPtr::from_buf(&self.d_seq_lens),
            d_slot,
            d_bt: DevicePtr::from_buf(&self.d_block_table),
            max_bt: self.max_blocks_per_seq_cap as i32,
            block_size,
        }
    }

    pub fn unregister_decode_ring(&self) {
        ACTIVE_DECODE_RING.with(|c| {
            if c.get().is_some_and(|r| r.ring_id == self.ring_id) {
                c.set(None);
            }
        });
    }

    pub(super) fn wait_active_bank_ready(&mut self) -> Result<()> {
        let idx = self.active_buf & 1;
        if self.slot_dma_inflight[idx] {
            if let Some(ev) = self.slot_dma_done[idx].as_ref() {
                ev.sync()?;
            }
            self.slot_dma_inflight[idx] = false;
        }
        Ok(())
    }

    fn begin_padded_prep(&mut self, clear_ring: bool) -> Result<()> {
        if clear_ring {
            self.unregister_decode_ring();
        }
        self.has_active_mrope = false;
        self.pending_vision_inputs.clear();
        self.wait_active_bank_ready()
    }

    fn copy_bt_row(&mut self, row: usize, src: &[i32], src_stride: usize, dst_stride: usize) {
        let (len, s0, d0) = (
            src_stride.min(dst_stride),
            row * src_stride,
            row * dst_stride,
        );
        if len > 0 && s0 + len <= src.len() {
            self.h_pad_block_table[d0..d0 + len].copy_from_slice(&src[s0..s0 + len]);
        }
        if len < dst_stride {
            self.h_pad_block_table[d0 + len..d0 + dst_stride].fill(-1);
        }
    }

    /// Advances this staging instance's decode metadata in-place on GPU using `d_sampled_tokens`.
    pub fn advance_decode_ring_on_device(
        &self,
        d_sampled_tokens: DevicePtr,
        batch_size: i32,
        block_size: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        self.as_decode_ring(block_size)
            .advance(d_sampled_tokens, batch_size, stream)
    }

    /// Validates `input.num_tokens` and `input.num_seqs` against pre-allocated bounds.
    pub fn validate_step(&self, input: &StepInput) -> Result<()> {
        if input.num_tokens as usize > self.max_step_tokens {
            bail!(
                "step num_tokens {} exceeds {}",
                input.num_tokens,
                self.max_step_tokens
            );
        }
        if input.num_seqs as usize > self.max_batch {
            bail!(
                "step num_seqs {} exceeds {}",
                input.num_seqs,
                self.max_batch
            );
        }
        Ok(())
    }

    fn mark_flat_bt_write(&mut self, written_elems: usize) {
        self.bt_shadow_valid.fill(false);
        self.row_cached_slot.fill(-1);
        let stride = self.max_blocks_per_seq_cap;
        for (r, slot) in self.last_row_bt_len.iter_mut().enumerate() {
            let start = r * stride;
            if written_elems <= start {
                break;
            }
            let touched = (written_elems - start).min(stride);
            *slot = (*slot).max(touched);
        }
    }

    /// Uploads eager prefill / decode step metadata to fixed device buffers.
    pub fn upload_step<F>(
        &mut self,
        input: &StepInput,
        mut translate_state_slot: F,
        stream: OnecatStream,
    ) -> Result<()>
    where
        F: FnMut(i32) -> i32,
    {
        self.unregister_decode_ring();
        self.wait_active_bank_ready()?;
        self.mark_flat_bt_write(input.block_table.len());
        let slots: &[i32] = if self.d_slot_mapping.is_empty() {
            &[]
        } else {
            &input.slot_mapping
        };
        let direct = [
            (&self.d_token_ids, input.token_ids.as_slice()),
            (&self.d_positions, input.positions.as_slice()),
            (&self.d_slot_mapping, slots),
            (&self.d_block_table, input.block_table.as_slice()),
            (&self.d_seq_lens, input.seq_lens.as_slice()),
            (&self.d_query_start_loc, input.query_start_loc.as_slice()),
        ];
        for (dst, src) in direct {
            if !src.is_empty() {
                dst.copy_from_host_slice(src, stream)?;
            }
        }
        if !self.d_token_to_seq.is_empty() {
            let (n, qsl) = (input.num_tokens as usize, &input.query_start_loc);
            for s in 0..(input.num_seqs as usize) {
                self.h_pad_token_to_seq[qsl[s] as usize..qsl[s + 1] as usize].fill(s as i32);
            }
            self.d_token_to_seq
                .copy_from_host_slice(&self.h_pad_token_to_seq[..n], stream)?;
        }
        if !self.d_state_slots.is_empty() && !input.state_slots.is_empty() {
            let n = input.state_slots.len();
            for (i, &log_s) in input.state_slots.iter().enumerate() {
                self.h_pad_state_slots[i] = translate_state_slot(log_s);
            }
            self.d_state_slots
                .copy_from_host_slice(&self.h_pad_state_slots[..n], stream)?;
        }
        self.has_active_mrope = false;
        if let Some(ref pos3d) = input.mrope_positions
            && !pos3d.is_empty()
        {
            if pos3d.len() > self.max_step_tokens {
                bail!(
                    "mrope_positions len {} exceeds {}",
                    pos3d.len(),
                    self.max_step_tokens
                );
            }
            self.h_mrope_positions.clear();
            self.h_mrope_positions.reserve(pos3d.len() * 3);
            for &[t, h, w] in pos3d {
                self.h_mrope_positions.extend_from_slice(&[t, h, w]);
            }
            if let Some(ref d_mrope) = self.d_mrope_positions {
                d_mrope.copy_from_host_slice(&self.h_mrope_positions, stream)?;
                self.has_active_mrope = true;
            }
        }
        Ok(())
    }

    fn finish_padded_rows(
        &mut self,
        spec: (Range<usize>, usize, usize, usize, i32),
        pad: (i32, i32, i32),
        flags: [bool; 3],
        stream: OnecatStream,
    ) -> Result<()> {
        let (dummy_range, q_len, dst_stride, bt_len, pad_seq_len) = spec;
        let (dummy_kv, block_size, dummy_state) = pad;
        let [has_slots, has_t2s, has_state] = flags;
        let (dummy_slot, num_seqs) = (dummy_kv * block_size, dummy_range.end);
        for s in dummy_range {
            self.h_pad_seq_lens[s] = pad_seq_len;
            self.h_pad_q_start[s] = (s * q_len) as i32;
            if has_state {
                self.h_pad_state_slots[s] = dummy_state;
            }
            self.h_pad_block_table[s * dst_stride] = dummy_kv;
            if dst_stride > 1 {
                self.h_pad_block_table[s * dst_stride + 1..(s + 1) * dst_stride].fill(-1);
            }
            for j in 0..q_len {
                let idx = s * q_len + j;
                self.h_pad_tokens[idx] = 0;
                self.h_pad_positions[idx] = (j as i32).min(pad_seq_len - 1);
                if has_slots {
                    self.h_pad_slots[idx] = dummy_slot + (j as i32).min(block_size - 1);
                }
                if has_t2s {
                    self.h_pad_token_to_seq[idx] = s as i32;
                }
            }
        }
        let total = num_seqs * q_len;
        self.h_pad_q_start[num_seqs] = total as i32;
        self.row_cached_slot.fill(-1);
        self.flush_padded_h2d(total, num_seqs, bt_len, flags, stream)
    }

    fn prepare_capture_common(
        &mut self,
        batch_size: usize,
        q_len: usize,
        pad: (i32, i32, i32),
        graph_max_kv_len: i32,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        let total = batch_size * q_len;
        if batch_size == 0 || batch_size > self.max_batch || total > self.max_pad_tokens {
            bail!(
                "capture ({batch_size},{q_len}) > ({},{})",
                self.max_batch,
                self.max_pad_tokens
            );
        }
        self.begin_padded_prep(true)?;
        let (stride, flags, pad_sl) = (
            self.max_blocks_per_seq_cap,
            self.opt_flags(),
            (q_len as i32).min(pad.1.max(1)),
        );
        let spec = (0..batch_size, q_len, stride, batch_size * stride, pad_sl);
        self.finish_padded_rows(spec, pad, flags, stream)?;
        self.last_row_bt_len[..batch_size].fill(1);
        self.bt_shadow_valid.fill(false);
        Ok(GraphCaptureDims {
            num_seqs: batch_size as i32,
            num_tokens: total as i32,
            max_q_len: q_len as i32,
            max_kv_len: graph_max_kv_len,
            max_blocks_per_seq: stride as i32,
        })
    }

    /// Uploads fixed dummy metadata for capturing a pure-decode CUDA Graph of `bucket_size`.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_decode_graph_capture(
        &mut self,
        bucket_size: usize,
        dummy_kv_block: i32,
        block_size: i32,
        dummy_state_slot: i32,
        graph_max_kv_len: i32,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        let pad = (dummy_kv_block, block_size, dummy_state_slot);
        self.prepare_capture_common(bucket_size, 1, pad, graph_max_kv_len, stream)
    }

    /// Uploads real pure-decode inputs padded up to `bucket_size` into fixed device buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_decode_graph_replay<F>(
        &mut self,
        input: &StepInput,
        bucket_size: usize,
        dummy_kv_block: i32,
        block_size: i32,
        dummy_state_slot: i32,
        mut translate_state_slot: F,
        stream: OnecatStream,
    ) -> Result<()>
    where
        F: FnMut(i32) -> i32,
    {
        let actual_b = input.num_seqs as usize;
        if bucket_size == 0 || bucket_size > self.max_batch || actual_b > bucket_size {
            bail!(
                "invalid graph replay: {actual_b}/{bucket_size} (max {})",
                self.max_batch
            );
        }
        self.begin_padded_prep(false)?;
        let (dst_stride, src_stride) = (
            self.max_blocks_per_seq_cap,
            input.max_blocks_per_seq.max(0) as usize,
        );
        let flags = self.opt_flags();
        for i in 0..actual_b {
            self.h_pad_tokens[i] = input.token_ids[i];
            self.h_pad_positions[i] = input.positions[i];
            if flags[0] {
                self.h_pad_slots[i] = input.slot_mapping[i];
            }
            self.h_pad_seq_lens[i] = input.seq_lens[i];
            self.h_pad_q_start[i] = i as i32;
            if flags[1] {
                self.h_pad_token_to_seq[i] = i as i32;
            }
            if flags[2] {
                let raw = input
                    .state_slots
                    .get(i)
                    .copied()
                    .unwrap_or(dummy_state_slot);
                self.h_pad_state_slots[i] = translate_state_slot(raw);
            }
            self.copy_bt_row(i, &input.block_table, src_stride, dst_stride);
        }
        let cur = src_stride.min(dst_stride);
        let bt_len = if bucket_size == 1 && actual_b == 1 && src_stride > 0 {
            let upload = cur.max(self.last_row_bt_len[0]).min(dst_stride);
            self.last_row_bt_len[0] = cur;
            upload
        } else {
            self.last_row_bt_len[..actual_b].fill(cur);
            self.last_row_bt_len[actual_b..bucket_size].fill(1);
            bucket_size * dst_stride
        };
        let pad = (dummy_kv_block, block_size, dummy_state_slot);
        let spec = (actual_b..bucket_size, 1, dst_stride, bt_len, 1);
        self.bt_shadow_valid.fill(false);
        self.finish_padded_rows(spec, pad, flags, stream)?;
        let ring = self.as_decode_ring(block_size);
        ACTIVE_DECODE_RING.with(|c| c.set(Some(ring)));
        Ok(())
    }

    /// Uploads dummy multi-token `(batch_size, batch_size * verify_k)` metadata for verify capture.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_verify_graph_capture(
        &mut self,
        batch_size: usize,
        verify_k: usize,
        dummy_kv_block: i32,
        block_size: i32,
        dummy_state_slot: i32,
        graph_max_kv_len: i32,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        let pad = (dummy_kv_block, block_size, dummy_state_slot);
        self.prepare_capture_common(batch_size, verify_k, pad, graph_max_kv_len, stream)
    }

    /// Uploads padded multi-token verify inputs from a `StepInput` (e.g. DeepSeek-V4.1 PP verify).
    /// Copies ONLY each sequence's active `block_table` prefix `[0..src_stride]` (instead of
    /// memsetting & DMA-ing `batch_bucket * max_blocks_per_seq_cap` up to 4 MB per step!).
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_verify_step_replay(
        &mut self,
        input: &StepInput,
        batch_bucket: usize,
        verify_k: usize,
        dummy_kv_block: i32,
        dummy_state_slot: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let actual_b = input.num_seqs as usize;
        self.begin_padded_prep(true)?;
        let (dst_stride, src_stride) = (
            self.max_blocks_per_seq_cap,
            input.max_blocks_per_seq.max(0) as usize,
        );
        let active_len = src_stride.min(dst_stride);
        let sparse_bt = active_len > 0 && active_len * 2 < dst_stride;
        let flags = [
            false,
            !self.d_token_to_seq.is_empty(),
            !self.d_state_slots.is_empty(),
        ];
        for s in 0..actual_b {
            self.h_pad_seq_lens[s] = input.seq_lens[s];
            self.h_pad_q_start[s] = (s * verify_k) as i32;
            if flags[2] {
                self.h_pad_state_slots[s] = input
                    .state_slots
                    .get(s)
                    .copied()
                    .unwrap_or(dummy_state_slot);
            }
            if sparse_bt {
                let s0 = s * src_stride;
                let copy_len = input.block_table.len().saturating_sub(s0).min(active_len);
                let slot = if flags[2] {
                    self.h_pad_state_slots[s]
                } else {
                    -1
                };
                if self.d_slot_block_table.is_some()
                    && slot >= 0
                    && (slot as usize) < self.max_batch
                {
                    self.stage_slot_bt_row(
                        s,
                        slot as usize,
                        &input.block_table[s0..s0 + copy_len],
                        dst_stride,
                    );
                } else {
                    self.stage_sparse_bt_row(s, &input.block_table[s0..s0 + copy_len], dst_stride);
                }
            } else {
                self.copy_bt_row(s, &input.block_table, src_stride, dst_stride);
            }
            for j in 0..verify_k {
                let idx = s * verify_k + j;
                self.h_pad_tokens[idx] = input.token_ids[idx];
                self.h_pad_positions[idx] = input.positions[idx];
                if flags[1] {
                    self.h_pad_token_to_seq[idx] = s as i32;
                }
            }
        }
        if sparse_bt {
            for s in actual_b..batch_bucket {
                self.h_pad_seq_lens[s] = verify_k as i32;
                self.h_pad_q_start[s] = (s * verify_k) as i32;
                if flags[2] {
                    self.h_pad_state_slots[s] = dummy_state_slot;
                }
                self.stage_sparse_bt_row(s, &[dummy_kv_block], dst_stride);
                for j in 0..verify_k {
                    let idx = s * verify_k + j;
                    self.h_pad_tokens[idx] = 0;
                    self.h_pad_positions[idx] = (j as i32).min(verify_k as i32 - 1);
                    if flags[1] {
                        self.h_pad_token_to_seq[idx] = s as i32;
                    }
                }
            }
            let total = batch_bucket * verify_k;
            self.h_pad_q_start[batch_bucket] = total as i32;
            self.flush_padded_h2d_sparse_bt(total, batch_bucket, dst_stride, flags, stream)
        } else {
            let bt_len = batch_bucket * dst_stride;
            let spec = (
                actual_b..batch_bucket,
                verify_k,
                dst_stride,
                bt_len,
                verify_k as i32,
            );
            self.bt_shadow_valid.fill(false);
            self.finish_padded_rows(spec, (dummy_kv_block, 1, dummy_state_slot), flags, stream)?;
            self.last_row_bt_len[..actual_b].fill(active_len);
            self.last_row_bt_len[actual_b..batch_bucket].fill(1);
            Ok(())
        }
    }

    /// Uploads `[eff_b * (k + 1)]` verify metadata for an `MtpRoundInput` with host drafts.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_mtp_verify_round(
        &mut self,
        round: &MtpRoundInput,
        drafts: &[i32],
        eff_b: usize,
        use_graph: bool,
        dummy_kv_block: i32,
        block_size: i32,
        dummy_state_slot: i32,
        graph_max_kv_len: i32,
        stream: OnecatStream,
    ) -> Result<(usize, i32)> {
        let (actual_b, k) = (round.num_seqs as usize, round.mtp_steps as usize);
        let (k1, total) = (k + 1, eff_b * (k + 1));
        self.begin_padded_prep(true)?;
        if eff_b > self.max_batch || total > self.max_pad_tokens {
            bail!(
                "verify ({eff_b}, {total}) > ({}, {})",
                self.max_batch,
                self.max_pad_tokens
            );
        }
        let src_stride = round.max_blocks_per_seq.max(0) as usize;
        let dst_stride = if use_graph {
            self.max_blocks_per_seq_cap
        } else {
            src_stride.max(1)
        };
        let flags = [
            !self.d_slot_mapping.is_empty(),
            false,
            !self.d_state_slots.is_empty(),
        ];
        for b in 0..actual_b {
            let base = round.base_kv_lens[b];
            let delta = round.rope_pos_deltas.get(b).copied().unwrap_or(0);
            self.h_pad_seq_lens[b] = base + k1 as i32;
            self.h_pad_q_start[b] = (b * k1) as i32;
            if flags[2] {
                self.h_pad_state_slots[b] = round
                    .state_slots
                    .get(b)
                    .copied()
                    .unwrap_or(dummy_state_slot);
            }
            self.copy_bt_row(b, &round.block_table, src_stride, dst_stride);
            for j in 0..k1 {
                let idx = b * k1 + j;
                self.h_pad_tokens[idx] = if j == 0 {
                    round.last_accepted_tokens[b]
                } else {
                    drafts[b * k + j - 1]
                };
                self.h_pad_positions[idx] = (base + delta + j as i32).max(0);
                if flags[0] {
                    self.h_pad_slots[idx] = round.verify_slot_mapping[idx];
                }
            }
        }
        let pad_sl = (k1 as i32).min(block_size.max(1));
        let spec = (actual_b..eff_b, k1, dst_stride, eff_b * dst_stride, pad_sl);
        let pad = (dummy_kv_block, block_size, dummy_state_slot);
        self.bt_shadow_valid.fill(false);
        self.finish_padded_rows(spec, pad, flags, stream)?;
        if use_graph {
            self.last_row_bt_len[..actual_b].fill(src_stride.min(dst_stride));
            self.last_row_bt_len[actual_b..eff_b].fill(1);
        } else {
            self.mark_flat_bt_write(eff_b * dst_stride);
        }
        Ok((
            dst_stride,
            if use_graph {
                graph_max_kv_len
            } else {
                round.max_kv_len
            },
        ))
    }
}
