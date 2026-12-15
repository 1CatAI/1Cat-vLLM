// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 6-token speculative verify capture/replay, C2 rollback, & KV block copy.

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::mla as ops_mla;
use onecat_ops::{DeviceMutPtr, DevicePtr, OnecatStream, Session};

use crate::{GraphCaptureDims, StepInput};

use super::DeepseekV41Rank;
use super::types::{DSPARK_VERIFY_K, DSV41_ENGRAM_HEADS, DSV41_ENGRAM_ROW_BYTES};

impl DeepseekV41Rank {
    pub(super) fn reset_c2_slots(&self, slots: &[i32], stream: OnecatStream) -> Result<()> {
        if slots.is_empty() || self.c2_partial_states.is_empty() {
            return Ok(());
        }
        let slot_bytes = 2 * 512 * 4;
        for &slot in slots {
            if slot < 0 || slot >= self.dummy_state_slot {
                continue;
            }
            let off = (slot as usize) * slot_bytes;
            for buf in &self.c2_partial_states {
                ops_mem::memset_async(
                    DeviceMutPtr::from_buf_offset(buf, off),
                    0,
                    slot_bytes,
                    stream,
                )?;
            }
        }
        Ok(())
    }

    /// Prepares fixed-shape `(batch_size, batch_size * verify_k)` dummy metadata for capturing
    /// a 6-token speculative verify CUDA Graph across all 4 PP stages.
    pub fn prepare_verify_capture(
        &mut self,
        _sess: &Session,
        batch_size: usize,
        verify_k: usize,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        let total_toks = batch_size * verify_k;
        let dims = self.step_io.prepare_verify_graph_capture(
            batch_size,
            verify_k,
            self.dummy_kv_block,
            self.block_size,
            self.dummy_state_slot,
            self.graph_max_kv_len,
            stream,
        )?;
        for channel in &self.engram_channels {
            ops_mem::memset_async(
                DeviceMutPtr::from_buf(&channel.raw),
                0,
                total_toks * DSV41_ENGRAM_HEADS * DSV41_ENGRAM_ROW_BYTES,
                stream,
            )?;
        }
        self.verify_save_c2 = true;
        if let Some(dspark) = &mut self.dspark {
            dspark.aux_capture_count = total_toks as i32;
            dspark.aux_capture_direct = true;
        }
        Ok(dims)
    }

    pub fn end_verify_capture(&mut self) {
        self.verify_save_c2 = false;
        if let Some(dspark) = &mut self.dspark {
            dspark.aux_capture_count = 0;
            dspark.aux_capture_direct = false;
        }
    }

    /// Uploads `actual_b * verify_k` verify tokens padded to `batch_bucket * verify_k` for
    /// 6-token CUDA Graph verify replay (including Engram rows with pre-verify history snapshot!).
    pub fn prepare_verify_replay(
        &mut self,
        _sess: &Session,
        input: &StepInput,
        batch_bucket: usize,
        verify_k: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let total_toks = batch_bucket * verify_k;
        self.reset_c2_slots(&input.reset_state_slots, stream)?;
        self.prepare_engram_rows(input, total_toks, false, stream)?;
        self.step_io.prepare_verify_step_replay(
            input,
            batch_bucket,
            verify_k,
            self.dummy_kv_block,
            self.dummy_state_slot,
            stream,
        )
    }

    /// Snapshots per-batch C2 verify history (`c2_verify_hists[0..vb*verify_k]`) into per-slot
    /// history (`c2_slot_hists[slot * DSPARK_VERIFY_K ..]`) right after verify forward so concurrent
    /// pipelined PP4 micro-batches never overwrite each other's rollback state, even when `verify_k`
    /// varies dynamically across rounds (`#1690` adaptive widths).
    pub fn snapshot_verify_c2_by_slot(
        &self,
        state_slots: &[i32],
        verify_k: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.c2_slot_hists.is_empty() || state_slots.is_empty() || verify_k == 0 {
            return Ok(());
        }
        let max_slot = self.dummy_state_slot as usize;
        let state_bytes = 2 * 512 * 4;
        let copy_bytes = verify_k.min(DSPARK_VERIFY_K) * state_bytes;
        let src_stride_bytes = verify_k * state_bytes;
        let dst_stride_bytes = DSPARK_VERIFY_K * state_bytes;
        for c2_idx in 0..self.c2_slot_hists.len() {
            let src_buf = &self.c2_verify_hists[c2_idx];
            let dst_buf = &self.c2_slot_hists[c2_idx];
            for (s, &slot) in state_slots.iter().enumerate() {
                if slot < 0 || (slot as usize) > max_slot {
                    continue;
                }
                let src_off = s * src_stride_bytes;
                let dst_off = (slot as usize) * dst_stride_bytes;
                if src_off + copy_bytes <= src_buf.len() && dst_off + copy_bytes <= dst_buf.len() {
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf_offset(dst_buf, dst_off),
                        DevicePtr::from_buf_offset(src_buf, src_off),
                        copy_bytes,
                        stream,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Commits exact post-verify C2 partial compressor states and Engram 3-token histories
    /// after `accept_idx[s] in 0..verify_k` (`accept_len = accept_idx + 1`) tokens were accepted.
    pub fn commit_verify_accept(
        &mut self,
        state_slots: &[i32],
        accept_idx: &[i32],
        verify_k: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let n = state_slots.len().min(accept_idx.len());
        if n == 0 || verify_k <= 0 {
            return Ok(());
        }
        if !self.c2_partial_states.is_empty() {
            let max_slot = self.dummy_state_slot as usize;
            let max_acc = (verify_k as usize).min(DSPARK_VERIFY_K);
            let state_bytes = 2 * 512 * 4;
            for c2_idx in 0..self.c2_partial_states.len() {
                let hist_buf = &self.c2_slot_hists[c2_idx];
                let ps_buf = &self.c2_partial_states[c2_idx];
                for i in 0..n {
                    let slot = state_slots[i];
                    let acc = accept_idx[i];
                    if slot < 0
                        || (slot as usize) > max_slot
                        || acc < 0
                        || (acc as usize) >= max_acc
                    {
                        continue;
                    }
                    let src_off =
                        ((slot as usize) * DSPARK_VERIFY_K + (acc as usize)) * state_bytes;
                    let dst_off = (slot as usize) * state_bytes;
                    if src_off + state_bytes <= hist_buf.len()
                        && dst_off + state_bytes <= ps_buf.len()
                    {
                        ops_mem::memcpy_d2d_async(
                            DeviceMutPtr::from_buf_offset(ps_buf, dst_off),
                            DevicePtr::from_buf_offset(hist_buf, src_off),
                            state_bytes,
                            stream,
                        )?;
                    }
                }
            }
        }
        // Only rank 0 updates the shared per-node Engram channel history to avoid redundant work.
        if self.rank == 0 && !self.engram_channels.is_empty() {
            let acc_lens: Vec<usize> = accept_idx[..n]
                .iter()
                .map(|&a| (a.max(0) as usize) + 1)
                .collect();
            for channel in &self.engram_channels {
                channel
                    .host
                    .commit_verify_accept(&state_slots[..n], &acc_lens);
            }
        }
        Ok(())
    }

    /// Copies physical KV blocks (`src_blocks[i] -> dst_blocks[i]`) across all window,
    /// compressed latent, and MLA indexer-K caches on this stage (used when speculative verify
    /// crosses a 16-token page boundary into a reserved staging block before scheduler allocation).
    pub fn copy_kv_blocks(
        &mut self,
        src_blocks: &[i32],
        dst_blocks: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        let n = src_blocks.len().min(dst_blocks.len());
        if n == 0 {
            return Ok(());
        }
        let max_pairs = (self.d_kv_copy_src.len() / std::mem::size_of::<i32>())
            .min(self.d_kv_copy_dst.len() / std::mem::size_of::<i32>());
        if max_pairs == 0 {
            return Ok(());
        }
        let mut off = 0usize;
        while off < n {
            let chunk = (n - off).min(max_pairs);
            // Copy directly from the pageable caller slices: CUDA synchronously stages pageable
            // H2D copies before returning, preventing chunk `i+1` or back-to-back calls from
            // overwriting a shared pinned staging buffer while chunk `i`'s DMA is still in flight.
            self.d_kv_copy_src
                .copy_from_host_slice(&src_blocks[off..off + chunk], stream)?;
            self.d_kv_copy_dst
                .copy_from_host_slice(&dst_blocks[off..off + chunk], stream)?;
            let win_elems = self.block_size * 512;
            for buf in &self.win_kv_caches {
                ops_mla::kv_block_copy_fp16(
                    DeviceMutPtr::from_buf(buf),
                    DevicePtr::from_buf(&self.d_kv_copy_src),
                    DevicePtr::from_buf(&self.d_kv_copy_dst),
                    chunk as i32,
                    win_elems,
                    stream,
                )?;
            }
            for (i, &ratio) in self.comp_cache_ratios.iter().enumerate() {
                let comp_bs = self.block_size / ratio.max(1);
                ops_mla::kv_block_copy_fp16(
                    DeviceMutPtr::from_buf(&self.comp_kv_caches[i]),
                    DevicePtr::from_buf(&self.d_kv_copy_src),
                    DevicePtr::from_buf(&self.d_kv_copy_dst),
                    chunk as i32,
                    comp_bs * 512,
                    stream,
                )?;
                ops_mla::kv_block_copy_fp16(
                    DeviceMutPtr::from_buf(&self.k_idx_caches[i]),
                    DevicePtr::from_buf(&self.d_kv_copy_src),
                    DevicePtr::from_buf(&self.d_kv_copy_dst),
                    chunk as i32,
                    comp_bs * 128,
                    stream,
                )?;
            }
            off += chunk;
        }
        Ok(())
    }

    /// Sets `verify_save_c2` flag (used for eager verify steps outside CUDA Graphs).
    pub fn set_verify_save_c2(&mut self, enabled: bool) {
        self.verify_save_c2 = enabled;
    }
}
