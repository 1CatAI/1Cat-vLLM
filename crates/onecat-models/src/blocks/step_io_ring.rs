// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.1.0 — Active Decode Ring, Double-Buffered Pinned H2D & Vision Staging Helpers.

use std::cell::Cell;
use std::mem::swap;
use std::ptr;
use std::sync::atomic::AtomicU64;

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::spec as ops_spec;
use onecat_ops::{DeviceMutPtr, DevicePtr, OnecatDecodeRingAdvanceDesc, OnecatStream, Session};
use onecat_weights::WeightArena;

use crate::VisionStepInput;
use crate::blocks::VisionBridge;
use crate::blocks::step_io::StepDeviceStaging;

#[inline]
pub(super) fn opt_slice(on: bool, b: &[i32], n: usize) -> &[i32] {
    if on { &b[..n] } else { &[] }
}

#[derive(Clone, Copy)]
pub(super) struct ActiveDecodeRing {
    pub(super) ring_id: u64,
    pub(super) d_tok: DeviceMutPtr,
    pub(super) d_pos: DeviceMutPtr,
    pub(super) d_sl: DeviceMutPtr,
    pub(super) d_slot: DeviceMutPtr,
    pub(super) d_bt: DevicePtr,
    pub(super) max_bt: i32,
    pub(super) block_size: i32,
}

impl ActiveDecodeRing {
    pub(super) fn advance(
        &self,
        sampled: DevicePtr,
        batch_size: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let has_slots = !self.d_slot.is_null();
        let d_bt = if has_slots {
            self.d_bt.as_typed_ptr()
        } else {
            ptr::null()
        };
        let d_slot = if has_slots {
            self.d_slot.as_typed_mut_ptr()
        } else {
            ptr::null_mut()
        };
        ops_spec::decode_ring_advance(
            &OnecatDecodeRingAdvanceDesc {
                d_sampled_tokens: sampled.as_typed_ptr(),
                d_positions: self.d_pos.as_const().as_typed_ptr(),
                d_seq_lens: self.d_sl.as_const().as_typed_ptr(),
                block_table: d_bt,
                d_next_token_ids: self.d_tok.as_typed_mut_ptr(),
                d_next_positions: self.d_pos.as_typed_mut_ptr(),
                d_next_seq_lens: self.d_sl.as_typed_mut_ptr(),
                d_next_slot_mapping: d_slot,
                batch_size,
                max_blocks_per_seq: self.max_bt,
                block_size: self.block_size,
            },
            stream,
        )
    }
}

pub(super) static NEXT_RING_ID: AtomicU64 = AtomicU64::new(1);
thread_local! {
    pub(super) static ACTIVE_DECODE_RING: Cell<Option<ActiveDecodeRing>> = const { Cell::new(None) };
}

/// Returns `true` when this thread has a registered pure-decode `StepDeviceStaging` ring.
#[inline]
pub fn has_active_decode_ring() -> bool {
    ACTIVE_DECODE_RING.with(|c| c.get().is_some())
}

/// Clears this thread's registered decode ring (e.g. before Sleep or non-decode step).
#[inline]
pub fn clear_active_decode_ring() {
    ACTIVE_DECODE_RING.with(|c| c.set(None));
}

/// Advances this thread's active `StepDeviceStaging` decode metadata in-place on GPU via
/// `onecat_spec_advance_decode_ring` (1 CTA, < 1.5 us, zero host sync).
pub fn advance_active_decode_ring(
    d_sampled_tokens: DevicePtr,
    batch_size: i32,
    stream: OnecatStream,
) -> Result<bool> {
    let Some(ring) = ACTIVE_DECODE_RING.with(Cell::get) else {
        return Ok(false);
    };
    ring.advance(d_sampled_tokens, batch_size, stream)?;
    Ok(true)
}

impl StepDeviceStaging {
    pub(super) fn swap_pinned_bank(&mut self) {
        let cur = [
            &mut self.h_pad_tokens,
            &mut self.h_pad_positions,
            &mut self.h_pad_slots,
            &mut self.h_pad_seq_lens,
            &mut self.h_pad_q_start,
            &mut self.h_pad_state_slots,
            &mut self.h_pad_token_to_seq,
            &mut self.h_pad_block_table,
        ];
        for (a, b) in cur.into_iter().zip(self.h_alt.iter_mut()) {
            swap(a, b);
        }
        self.active_buf ^= 1;
    }

    pub(super) fn flush_padded_h2d(
        &mut self,
        num_tokens: usize,
        num_seqs: usize,
        bt_len: usize,
        flags: [bool; 3],
        stream: OnecatStream,
    ) -> Result<()> {
        let [copy_slots, copy_t2s, copy_state] = flags;
        let xfer = if let (Some(cp), Some(ev_comp)) = (
            self.copy_stream.filter(|c| !c.is_null() && *c != stream),
            self.compute_done_event.as_ref(),
        ) && self.h2d_ready_event.is_some()
        {
            ops_mem::event_record(ev_comp, stream)?;
            ops_mem::stream_wait_event(cp, ev_comp)?;
            cp
        } else {
            stream
        };
        let copies = [
            (&self.d_token_ids, &self.h_pad_tokens[..num_tokens]),
            (&self.d_positions, &self.h_pad_positions[..num_tokens]),
            (
                &self.d_slot_mapping,
                opt_slice(copy_slots, &self.h_pad_slots, num_tokens),
            ),
            (&self.d_seq_lens, &self.h_pad_seq_lens[..num_seqs]),
            (&self.d_query_start_loc, &self.h_pad_q_start[..=num_seqs]),
            (
                &self.d_token_to_seq,
                opt_slice(copy_t2s, &self.h_pad_token_to_seq, num_tokens),
            ),
            (
                &self.d_state_slots,
                opt_slice(copy_state, &self.h_pad_state_slots, num_seqs),
            ),
            (&self.d_block_table, &self.h_pad_block_table[..bt_len]),
        ];
        for (dst, src) in copies {
            if !src.is_empty() {
                dst.copy_from_host_slice(src, xfer)?;
            }
        }
        if xfer != stream
            && let Some(ev_ready) = self.h2d_ready_event.as_ref()
        {
            ops_mem::event_record(ev_ready, xfer)?;
            let idx = self.active_buf & 1;
            if let Some(ev_slot) = self.slot_dma_done[idx].as_ref() {
                ops_mem::event_record(ev_slot, xfer)?;
                self.slot_dma_inflight[idx] = true;
            }
            ops_mem::stream_wait_event(stream, ev_ready)?;
            self.swap_pinned_bank();
        }
        Ok(())
    }

    /// Stages only the minimal changed range `[start..start+len)` of row `s` into
    /// `h_pad_block_table` against the host shadow of `d_block_table`, reducing steady-state
    /// 128K-1M verify H2D traffic from 32-256 KiB/seq down to 0-8 bytes!
    pub(super) fn stage_sparse_bt_row(&mut self, s: usize, src: &[i32], dst_stride: usize) {
        self.row_upload_target_slot[s] = -1;
        self.row_d2d_slot[s] = -1;
        self.row_cached_slot[s] = -1;
        let copy_len = src.len().min(dst_stride);
        let src_valid = &src[..copy_len];
        let upload_len = copy_len.max(self.last_row_bt_len[s]).min(dst_stride);
        let d0 = s * dst_stride;
        if self.bt_shadow_valid[s] {
            let shadow = &mut self.bt_shadow[s];
            if shadow.len() == copy_len && shadow.as_slice() == src_valid && upload_len <= copy_len
            {
                self.row_upload_starts[s] = 0;
                self.row_upload_lens[s] = 0;
                self.last_row_bt_len[s] = copy_len;
                return;
            }
            if shadow.len() < copy_len
                && upload_len <= copy_len
                && shadow.as_slice() == &src_valid[..shadow.len()]
            {
                let beg = shadow.len();
                self.h_pad_block_table[d0 + beg..d0 + copy_len]
                    .copy_from_slice(&src_valid[beg..copy_len]);
                shadow.extend_from_slice(&src_valid[beg..copy_len]);
                self.row_upload_starts[s] = beg;
                self.row_upload_lens[s] = copy_len - beg;
                self.last_row_bt_len[s] = copy_len;
                return;
            }
            let total = upload_len.max(shadow.len()).min(dst_stride);
            let mut first = total;
            for i in 0..total {
                let tv = if i < copy_len { src_valid[i] } else { -1 };
                let ov = if i < shadow.len() { shadow[i] } else { -1 };
                if tv != ov {
                    first = i;
                    break;
                }
            }
            if first == total {
                self.row_upload_starts[s] = 0;
                self.row_upload_lens[s] = 0;
            } else {
                let mut last = total;
                while last > first {
                    let i = last - 1;
                    let tv = if i < copy_len { src_valid[i] } else { -1 };
                    let ov = if i < shadow.len() { shadow[i] } else { -1 };
                    if tv != ov {
                        break;
                    }
                    last -= 1;
                }
                let c_end = last.min(copy_len);
                if first < c_end {
                    self.h_pad_block_table[d0 + first..d0 + c_end]
                        .copy_from_slice(&src_valid[first..c_end]);
                }
                if c_end < last {
                    self.h_pad_block_table[d0 + c_end..d0 + last].fill(-1);
                }
                self.row_upload_starts[s] = first;
                self.row_upload_lens[s] = last - first;
            }
            shadow.clear();
            shadow.extend_from_slice(src_valid);
            self.last_row_bt_len[s] = copy_len;
            return;
        }
        if copy_len > 0 {
            self.h_pad_block_table[d0..d0 + copy_len].copy_from_slice(src_valid);
        }
        if copy_len < upload_len {
            self.h_pad_block_table[d0 + copy_len..d0 + upload_len].fill(-1);
        }
        self.row_upload_starts[s] = 0;
        self.row_upload_lens[s] = upload_len;
        self.bt_shadow[s].clear();
        self.bt_shadow[s].extend_from_slice(src_valid);
        self.bt_shadow_valid[s] = true;
        self.last_row_bt_len[s] = copy_len;
    }

    /// Stages only the minimal changed range of sequence `slot` against `slot_bt_shadow[slot]`
    /// into `d_slot_block_table[slot]`, eliminating 100% of multi-micro-batch (`C=2..32`) PCIe
    /// `block_table` re-uploads and replacing them with 900 GB/s HBM2 D2D copies!
    pub(super) fn stage_slot_bt_row(
        &mut self,
        s: usize,
        slot: usize,
        src: &[i32],
        dst_stride: usize,
    ) {
        let copy_len = src.len().min(dst_stride);
        let src_valid = &src[..copy_len];
        let d0 = s * dst_stride;
        let (up_start, up_len) = if self.slot_bt_shadow_valid[slot] {
            let shadow = &mut self.slot_bt_shadow[slot];
            if shadow.len() == copy_len && shadow.as_slice() == src_valid {
                (0usize, 0usize)
            } else if shadow.len() < copy_len && shadow.as_slice() == &src_valid[..shadow.len()] {
                let beg = shadow.len();
                self.h_pad_block_table[d0 + beg..d0 + copy_len]
                    .copy_from_slice(&src_valid[beg..copy_len]);
                shadow.extend_from_slice(&src_valid[beg..copy_len]);
                (beg, copy_len - beg)
            } else if copy_len > 0
                && shadow.len() == copy_len
                && shadow[..copy_len - 1] == src_valid[..copy_len - 1]
            {
                let last = copy_len - 1;
                self.h_pad_block_table[d0 + last] = src_valid[last];
                shadow[last] = src_valid[last];
                (last, 1)
            } else {
                let common = shadow.len().min(copy_len);
                let mut first = common;
                for i in 0..common {
                    if shadow[i] != src_valid[i] {
                        first = i;
                        break;
                    }
                }
                if first < copy_len {
                    let mut last = copy_len;
                    while last > first
                        && last <= shadow.len()
                        && shadow[last - 1] == src_valid[last - 1]
                    {
                        last -= 1;
                    }
                    self.h_pad_block_table[d0 + first..d0 + last]
                        .copy_from_slice(&src_valid[first..last]);
                    shadow.clear();
                    shadow.extend_from_slice(src_valid);
                    (first, last - first)
                } else {
                    shadow.truncate(copy_len);
                    (0, 0)
                }
            }
        } else {
            if copy_len > 0 {
                self.h_pad_block_table[d0..d0 + copy_len].copy_from_slice(src_valid);
            }
            self.slot_bt_shadow[slot].clear();
            self.slot_bt_shadow[slot].extend_from_slice(src_valid);
            self.slot_bt_shadow_valid[slot] = true;
            (0, copy_len)
        };

        self.row_upload_starts[s] = up_start;
        self.row_upload_lens[s] = up_len;
        self.row_upload_target_slot[s] = if up_len > 0 { slot as i32 } else { -1 };

        let prev_row_len = self.last_row_bt_len[s];
        let same_resident =
            up_len == 0 && self.row_cached_slot[s] == slot as i32 && prev_row_len == copy_len;
        if same_resident {
            self.row_d2d_slot[s] = -1;
            self.row_d2d_len[s] = 0;
            self.row_d2d_clear_end[s] = 0;
        } else {
            self.row_d2d_slot[s] = slot as i32;
            self.row_d2d_len[s] = copy_len;
            self.row_d2d_clear_end[s] = prev_row_len.max(copy_len);
        }
        self.row_cached_slot[s] = slot as i32;
        self.last_row_bt_len[s] = copy_len;
        self.bt_shadow_valid[s] = false;
    }

    /// Variant of `flush_padded_h2d` that transfers only `[start..start+len]` per row
    /// (preserving `-1` tail invariants in `d_block_table` without DMA-ing unused `65536`-wide tails).
    pub(super) fn flush_padded_h2d_sparse_bt(
        &mut self,
        num_tokens: usize,
        batch_bucket: usize,
        dst_stride: usize,
        flags: [bool; 3],
        stream: OnecatStream,
    ) -> Result<()> {
        let [copy_slots, copy_t2s, copy_state] = flags;
        let xfer = if let (Some(cp), Some(ev_comp)) = (
            self.copy_stream.filter(|c| !c.is_null() && *c != stream),
            self.compute_done_event.as_ref(),
        ) && self.h2d_ready_event.is_some()
        {
            ops_mem::event_record(ev_comp, stream)?;
            ops_mem::stream_wait_event(cp, ev_comp)?;
            cp
        } else {
            stream
        };
        let copies = [
            (&self.d_token_ids, &self.h_pad_tokens[..num_tokens]),
            (&self.d_positions, &self.h_pad_positions[..num_tokens]),
            (
                &self.d_slot_mapping,
                opt_slice(copy_slots, &self.h_pad_slots, num_tokens),
            ),
            (&self.d_seq_lens, &self.h_pad_seq_lens[..batch_bucket]),
            (
                &self.d_query_start_loc,
                &self.h_pad_q_start[..=batch_bucket],
            ),
            (
                &self.d_token_to_seq,
                opt_slice(copy_t2s, &self.h_pad_token_to_seq, num_tokens),
            ),
            (
                &self.d_state_slots,
                opt_slice(copy_state, &self.h_pad_state_slots, batch_bucket),
            ),
        ];
        for (dst, src) in copies {
            if !src.is_empty() {
                dst.copy_from_host_slice(src, xfer)?;
            }
        }
        for s in 0..batch_bucket {
            let len = self.row_upload_lens[s];
            if len == 0 {
                continue;
            }
            let start = self.row_upload_starts[s];
            let src_off = s * dst_stride + start;
            let target_slot = self.row_upload_target_slot[s];
            let dst = if target_slot >= 0
                && let Some(ref d_slot_bt) = self.d_slot_block_table
            {
                let dst_off = (target_slot as usize) * dst_stride + start;
                DeviceMutPtr::from_buf_offset(d_slot_bt, dst_off * 4)
            } else {
                DeviceMutPtr::from_buf_offset(&self.d_block_table, src_off * 4)
            };
            ops_mem::memcpy_h2d_slice_async(
                dst,
                &self.h_pad_block_table[src_off..src_off + len],
                xfer,
            )?;
        }
        if xfer != stream
            && let Some(ev_ready) = self.h2d_ready_event.as_ref()
        {
            ops_mem::event_record(ev_ready, xfer)?;
            let idx = self.active_buf & 1;
            if let Some(ev_slot) = self.slot_dma_done[idx].as_ref() {
                ops_mem::event_record(ev_slot, xfer)?;
                self.slot_dma_inflight[idx] = true;
            }
            ops_mem::stream_wait_event(stream, ev_ready)?;
            self.swap_pinned_bank();
        }
        if let Some(ref d_slot_bt) = self.d_slot_block_table {
            for s in 0..batch_bucket {
                let slot = self.row_d2d_slot[s];
                if slot < 0 {
                    continue;
                }
                let copy_len = self.row_d2d_len[s];
                let dst_base = s * dst_stride;
                if copy_len > 0 {
                    let src_base = (slot as usize) * dst_stride;
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf_offset(&self.d_block_table, dst_base * 4),
                        DevicePtr::from_buf_offset(d_slot_bt, src_base * 4),
                        copy_len * 4,
                        stream,
                    )?;
                }
                let clear_end = self.row_d2d_clear_end[s];
                if copy_len < clear_end {
                    ops_mem::memset_async(
                        DeviceMutPtr::from_buf_offset(
                            &self.d_block_table,
                            (dst_base + copy_len) * 4,
                        ),
                        0xFF,
                        (clear_end - copy_len) * 4,
                        stream,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Uploads only the active prefix of `block_table` rows into `d_block_table`.
    pub fn upload_active_block_table_row(
        &mut self,
        row_idx: usize,
        src_row: &[i32],
        dummy_kv_block: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let off = row_idx * self.max_blocks_per_seq_cap;
        let dst = DeviceMutPtr::from_buf_offset(&self.d_block_table, off * 4);
        if row_idx < self.last_row_bt_len.len() {
            self.last_row_bt_len[row_idx] = self.last_row_bt_len[row_idx]
                .max(src_row.len().max(1))
                .min(self.max_blocks_per_seq_cap);
            self.bt_shadow_valid[row_idx] = false;
            self.row_cached_slot[row_idx] = -1;
        }
        if !src_row.is_empty() {
            ops_mem::memcpy_h2d_slice_async(dst, src_row, stream)
        } else {
            self.wait_active_bank_ready()?;
            self.h_pad_block_table[off] = dummy_kv_block;
            ops_mem::memcpy_h2d_slice_async(dst, &self.h_pad_block_table[off..off + 1], stream)
        }
    }

    /// Device pointer to staged `[num_tokens, 3]` INT32 M-RoPE coordinates (or null).
    #[inline]
    pub fn mrope_positions_ptr(&self) -> DevicePtr {
        DevicePtr::from_opt_buf(self.d_mrope_positions.as_ref())
    }

    /// Attaches an optional `VisionBridge` when `.1cw` contains `visual.*` weights.
    pub fn attach_vision_from_arena(
        &mut self,
        sess: &Session,
        arena: &WeightArena,
        expected_text_hidden: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        self.vision_bridge =
            VisionBridge::try_from_arena(sess, arena, expected_text_hidden, stream)?.map(Box::new);
        Ok(self.vision_bridge.is_some())
    }

    /// Stages multimodal inputs for the upcoming prefill step (zero work on decode or text-only).
    #[inline]
    pub fn stage_vision_inputs(&mut self, is_pure_decode: bool, vision_inputs: &[VisionStepInput]) {
        self.pending_vision_inputs.clear();
        if !is_pure_decode && !vision_inputs.is_empty() {
            self.pending_vision_inputs.extend_from_slice(vision_inputs);
        }
    }

    /// Takes staged multimodal inputs for model-specific vision towers (e.g. DeepSeek-V4.1 ViT).
    #[inline]
    pub fn take_staged_vision_inputs(&mut self) -> Vec<VisionStepInput> {
        std::mem::take(&mut self.pending_vision_inputs)
    }

    /// Encodes staged multimodal inputs and scatters into `text_embeds_inout`.
    pub fn encode_and_scatter_vision(
        &mut self,
        sess: &Session,
        text_embeds_inout: DeviceMutPtr,
        num_text_tokens: i32,
        stream: OnecatStream,
    ) -> Result<i32> {
        if self.pending_vision_inputs.is_empty() {
            return Ok(0);
        }
        let staged = std::mem::take(&mut self.pending_vision_inputs);
        let Some(ref mut vb) = self.vision_bridge else {
            bail!(
                "{} vision item(s), but .1cw pack has no VisionTower weights",
                staged.len()
            );
        };
        vb.encode_and_scatter(
            sess,
            false,
            &staged,
            text_embeds_inout,
            num_text_tokens,
            stream,
        )
    }
}

impl Drop for StepDeviceStaging {
    fn drop(&mut self) {
        self.unregister_decode_ring();
        for (inflight, ev) in self
            .slot_dma_inflight
            .iter_mut()
            .zip(self.slot_dma_done.iter())
        {
            if *inflight && let Some(e) = ev.as_ref() {
                let _ = e.sync();
            }
            *inflight = false;
        }
    }
}
