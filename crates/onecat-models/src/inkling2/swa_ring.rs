// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Bounded per-sequence Sliding-Window Attention (SWA) modulo-ring KV manager.
//
// Inkling-2-Mini has 40 SWA-1024 main visits + 2 SWA-1032 DSpark visits alongside 8+1 global visits.
// Allocating full-length paged KV for SWA visits wastes 82.4% of KV VRAM on dead tokens outside
// the sliding window. Because `rel_paged_attention` and `paged_attention` index physical blocks
// exclusively through `block_table[seq, lb]` and `slot_mapping[tok]`, mapping each active
// sequence's SWA layers into a fixed `O(1)` modulo ring of `R = ceil((W + max_chunk) / block) + 1`
// blocks gives bit-exact FP8 parity with zero CUDA kernel changes.

use std::collections::VecDeque;

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};
use onecat_plan::KvCodecKind;

use crate::blocks::PagedKvArena;
use crate::{MtpRoundInput, StepInput};

/// Computes the exact `(start_blk, count)` logical block range covering every live token in
/// `[seq_len.saturating_sub(window), seq_len)` for arbitrary unaligned `seq_len % block_size`.
/// Fails explicitly if `needed > max_tail_blocks` (undersized tail arena) rather than clamping.
#[inline]
pub(super) fn live_tail_block_range(
    seq_len: usize,
    window: usize,
    block_size: usize,
    max_tail_blocks: usize,
) -> Result<(usize, usize)> {
    if seq_len == 0 || block_size == 0 || max_tail_blocks == 0 {
        return Ok((0, 0));
    }
    let hi_blk = seq_len.div_ceil(block_size);
    let lo_tok = seq_len.saturating_sub(window);
    let lo_blk = lo_tok / block_size;
    let needed = hi_blk.saturating_sub(lo_blk);
    if needed > max_tail_blocks {
        bail!(
            "SwaRingManager::live_tail_block_range: undersized tail arena (needed={needed} > max_tail_blocks={max_tail_blocks}, seq_len={seq_len}, window={window}, block_size={block_size})"
        );
    }
    Ok((hi_blk.saturating_sub(needed), needed))
}

/// Splits a `[start_blk .. end_blk)` logical block range into at most 2 contiguous physical
/// runs inside a modulo-`ring_blocks` ring starting at `ring_base`.
#[inline]
fn ring_tail_runs(
    ring_base: usize,
    ring_blocks: usize,
    start_blk: usize,
    count: usize,
) -> [(usize, usize, usize); 2] {
    if count == 0 || ring_blocks == 0 {
        return [(0, 0, 0), (0, 0, 0)];
    }
    let ring_off = start_blk % ring_blocks;
    let first = count.min(ring_blocks - ring_off);
    let second = count - first;
    [(ring_base + ring_off, 0, first), (ring_base, first, second)]
}

/// Copies `num_blks` contiguous blocks across every layer from `src[src_blk..]` to `dst[dst_blk..]`.
fn copy_kv_blocks_d2d(
    src: &PagedKvArena,
    src_blk: usize,
    dst: &PagedKvArena,
    dst_blk: usize,
    num_blks: usize,
    stream: OnecatStream,
) -> Result<()> {
    if num_blks == 0 {
        return Ok(());
    }
    let data_bytes = num_blks * src.data_bytes_per_block;
    let scale_bytes = num_blks * src.scale_bytes_per_block;
    let src_data_off = src_blk * src.data_bytes_per_block;
    let dst_data_off = dst_blk * dst.data_bytes_per_block;
    let src_scale_off = src_blk * src.scale_bytes_per_block;
    let dst_scale_off = dst_blk * dst.scale_bytes_per_block;
    for (sl, dl) in src.layers.iter().zip(dst.layers.iter()) {
        if data_bytes > 0 {
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(&dl.k_cache, dst_data_off),
                DevicePtr::from_buf_offset(&sl.k_cache, src_data_off),
                data_bytes,
                stream,
            )?;
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(&dl.v_cache, dst_data_off),
                DevicePtr::from_buf_offset(&sl.v_cache, src_data_off),
                data_bytes,
                stream,
            )?;
        }
        if scale_bytes > 0
            && let (Some(sk), Some(dk)) = (sl.k_scales.as_ref(), dl.k_scales.as_ref())
        {
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(dk, dst_scale_off),
                DevicePtr::from_buf_offset(sk, src_scale_off),
                scale_bytes,
                stream,
            )?;
        }
        if scale_bytes > 0
            && let (Some(sv), Some(dv)) = (sl.v_scales.as_ref(), dl.v_scales.as_ref())
        {
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(dv, dst_scale_off),
                DevicePtr::from_buf_offset(sv, src_scale_off),
                scale_bytes,
                stream,
            )?;
        }
    }
    Ok(())
}

/// Per-rank bounded SWA modulo-ring KV storage, prefix tail snapshots, and device metadata staging.
pub(super) struct SwaRingManager {
    pub(super) arena: PagedKvArena,
    prefix_arena: Option<PagedKvArena>,
    pub(super) ring_blocks: usize,
    pub(super) tail_blocks: usize,
    pub(super) max_swa_window: usize,
    pub(super) block_size: usize,
    pub(super) num_active_rings: usize,
    pub(super) dummy_ring: usize,
    pub(super) dummy_state_slot: i32,
    prefix_slot_start: i32,
    num_prefix_slots: usize,
    prefix_seq_len: Vec<usize>,
    prefix_gen: Vec<u64>,
    prefix_valid: Vec<bool>,
    /// Deferred `(src_active, src_gen, dst_prefix, dst_pgen)` flushed after DSpark prefill sync.
    pending_dspark_prefix_saves: Vec<(i32, u64, i32, u64)>,
    slot_to_ring: Vec<Option<usize>>,
    slot_seq_len: Vec<usize>,
    slot_gen: Vec<u64>,
    next_gen: u64,
    free_rings: VecDeque<usize>,
    /// Cached `(ring_idx)` per row for `d_swa_block_table` at `last_bt_stride` so steady-state
    /// decode skips redundant H2D uploads of invariant `ring_base + (lb % R)` rows.
    last_bt_stride: usize,
    last_row_ring: Vec<Option<usize>>,
    max_batch: usize,
    max_step_tokens: usize,
    max_blocks_per_seq_cap: usize,
    pub(super) d_block_table: DeviceBuffer,
    pub(super) d_slot_mapping: DeviceBuffer,
    h_block_table: Vec<i32>,
    h_slot_mapping: Vec<i32>,
    /// Last MTP verify round `(old_state_slot, candidate_out_state_slots)` for O(1) ring handoff.
    last_mtp_slots: Vec<(i32, Vec<i32>)>,
}

impl SwaRingManager {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn alloc(
        sess: &Session,
        num_swa_layers: usize,
        num_active_rings: usize,
        ring_blocks: usize,
        tail_blocks: usize,
        max_swa_window: usize,
        block_size: usize,
        local_kv_heads: usize,
        head_dim: usize,
        kv_codec: KvCodecKind,
        total_state_slots: usize,
        dummy_state_slot: i32,
        prefix_slot_start: i32,
        num_prefix_slots: usize,
        max_batch: usize,
        max_step_tokens: usize,
        max_blocks_per_seq_cap: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let dummy_ring = num_active_rings;
        // Reserve 1 extra block at the end as `PagedKvArena::dummy_block`.
        let total_blocks = (num_active_rings + 1) * ring_blocks + 1;
        let arena = PagedKvArena::alloc(
            sess,
            num_swa_layers,
            total_blocks,
            block_size,
            local_kv_heads,
            head_dim,
            kv_codec,
            stream,
        )?;
        let prefix_arena = if num_prefix_slots > 0 && tail_blocks > 0 {
            Some(PagedKvArena::alloc(
                sess,
                num_swa_layers,
                num_prefix_slots * tail_blocks + 1,
                block_size,
                local_kv_heads,
                head_dim,
                kv_codec,
                stream,
            )?)
        } else {
            None
        };
        let mut free_rings = VecDeque::with_capacity(num_active_rings);
        for r in 0..num_active_rings {
            free_rings.push_back(r);
        }
        let bt_elems = max_batch.max(1) * max_blocks_per_seq_cap.max(1);
        let tok_elems = max_step_tokens.max(1);
        let d_block_table = sess.alloc_zeroed(bt_elems * 4, stream)?;
        let d_slot_mapping = sess.alloc_zeroed(tok_elems * 4, stream)?;
        Ok(Self {
            arena,
            prefix_arena,
            ring_blocks,
            tail_blocks,
            max_swa_window,
            block_size,
            num_active_rings,
            dummy_ring,
            dummy_state_slot,
            prefix_slot_start,
            num_prefix_slots,
            prefix_seq_len: vec![0; num_prefix_slots.max(1)],
            prefix_gen: vec![0; num_prefix_slots.max(1)],
            prefix_valid: vec![false; num_prefix_slots.max(1)],
            pending_dspark_prefix_saves: Vec::new(),
            slot_to_ring: vec![None; total_state_slots.max(1)],
            slot_seq_len: vec![0; total_state_slots.max(1)],
            slot_gen: vec![0; total_state_slots.max(1)],
            next_gen: 1,
            free_rings,
            last_bt_stride: 0,
            last_row_ring: vec![None; max_batch.max(1)],
            max_batch: max_batch.max(1),
            max_step_tokens: tok_elems,
            max_blocks_per_seq_cap: max_blocks_per_seq_cap.max(1),
            d_block_table,
            d_slot_mapping,
            h_block_table: vec![0i32; bt_elems],
            h_slot_mapping: vec![0i32; tok_elems],
            last_mtp_slots: Vec::new(),
        })
    }

    #[inline]
    pub(super) fn d_block_table_ptr(&self) -> *const i32 {
        self.d_block_table.as_ptr() as *const i32
    }

    #[inline]
    pub(super) fn d_slot_mapping_ptr(&self) -> *const i32 {
        self.d_slot_mapping.as_ptr() as *const i32
    }

    #[inline]
    pub(super) fn d_slot_mapping_dev_ptr(&self) -> DevicePtr {
        DevicePtr::from_buf(&self.d_slot_mapping)
    }

    /// Maps `state_slot` to its active SWA ring (allocating one from `free_rings` on first use).
    pub(super) fn bind_slot(&mut self, state_slot: i32) -> Result<usize> {
        if state_slot < 0 || state_slot == self.dummy_state_slot {
            return Ok(self.dummy_ring);
        }
        let idx = state_slot as usize;
        if idx >= self.slot_to_ring.len() {
            bail!(
                "SwaRingManager::bind_slot out of range: slot={state_slot}, cap={}",
                self.slot_to_ring.len()
            );
        }
        if let Some(ring) = self.slot_to_ring[idx] {
            return Ok(ring);
        }
        let ring = self.free_rings.pop_front().ok_or_else(|| {
            anyhow::anyhow!(
                "SwaRingManager exhausted all {} active rings (slot={state_slot})",
                self.num_active_rings
            )
        })?;
        self.slot_to_ring[idx] = Some(ring);
        Ok(ring)
    }

    #[inline]
    fn bump_gen(&mut self) -> u64 {
        let g = self.next_gen;
        self.next_gen = self.next_gen.wrapping_add(1).max(1);
        g
    }

    /// Resets logical sequence-length tracking and bumps generation IDs for newly started `slots`.
    pub(super) fn reset_slots(&mut self, slots: &[i32]) {
        for &s in slots {
            if s >= 0 && s != self.dummy_state_slot {
                let idx = s as usize;
                if idx < self.slot_seq_len.len() {
                    self.slot_seq_len[idx] = 0;
                    self.slot_gen[idx] = self.bump_gen();
                }
            }
        }
    }

    /// Releases active SWA rings owned by finished/cancelled/preempted `slots`.
    pub(super) fn release_slots(&mut self, slots: &[i32]) {
        for &s in slots {
            if s >= 0 && s != self.dummy_state_slot {
                let idx = s as usize;
                if idx < self.slot_to_ring.len() {
                    self.slot_gen[idx] = self.bump_gen();
                    self.slot_seq_len[idx] = 0;
                    if let Some(ring) = self.slot_to_ring[idx].take() {
                        self.free_rings.push_back(ring);
                        for cached in &mut self.last_row_ring {
                            if *cached == Some(ring) {
                                *cached = None;
                            }
                        }
                    }
                }
            }
        }
    }

    /// Transfers ring ownership from `old_slot` to `new_slot` in O(1) (0 GPU bytes copied)
    /// after speculative verify commits `chosen_gdn_slot`.
    pub(super) fn migrate_slot(&mut self, old_slot: i32, new_slot: i32) {
        if old_slot == new_slot || old_slot < 0 || old_slot == self.dummy_state_slot {
            return;
        }
        let old_idx = old_slot as usize;
        if old_idx >= self.slot_to_ring.len() {
            return;
        }
        let Some(ring) = self.slot_to_ring[old_idx].take() else {
            return;
        };
        let seq_len = self.slot_seq_len[old_idx];
        self.slot_seq_len[old_idx] = 0;
        self.slot_gen[old_idx] = self.bump_gen();
        if new_slot >= 0
            && new_slot != self.dummy_state_slot
            && (new_slot as usize) < self.slot_to_ring.len()
        {
            let new_idx = new_slot as usize;
            if let Some(prev) = self.slot_to_ring[new_idx].replace(ring) {
                self.free_rings.push_back(prev);
            }
            self.slot_seq_len[new_idx] = seq_len;
            self.slot_gen[new_idx] = self.bump_gen();
        } else {
            self.free_rings.push_back(ring);
        }
    }

    /// Computes physical SWA slot for `(ring, logical_pos)`.
    #[inline]
    pub(super) fn phys_slot(&self, ring: usize, pos: i32) -> i32 {
        let p = pos.max(0) as usize;
        let lb = p / self.block_size;
        let off = p % self.block_size;
        let phys_blk = ring * self.ring_blocks + (lb % self.ring_blocks);
        (phys_blk * self.block_size + off) as i32
    }

    fn fill_bt_row(&mut self, row: usize, ring: usize, stride: usize) {
        let base = (ring * self.ring_blocks) as i32;
        let r = self.ring_blocks;
        let row_slice = &mut self.h_block_table[row * stride..(row + 1) * stride];
        for (lb, dst) in row_slice.iter_mut().enumerate() {
            *dst = base + (lb % r) as i32;
        }
    }

    /// Stages SWA `block_table` and `slot_mapping` for an eager prefill or decode step.
    pub(super) fn stage_step(&mut self, input: &StepInput, stream: OnecatStream) -> Result<()> {
        let num_seqs = input.num_seqs.max(0) as usize;
        let num_tokens = input.num_tokens.max(0) as usize;
        let stride = input.max_blocks_per_seq.max(1) as usize;
        if num_seqs > self.max_batch || num_tokens > self.max_step_tokens {
            bail!(
                "SwaRingManager::stage_step bounds exceeded: seqs={num_seqs}/{}, tok={num_tokens}/{}",
                self.max_batch,
                self.max_step_tokens
            );
        }
        if stride > self.max_blocks_per_seq_cap {
            bail!(
                "SwaRingManager::stage_step stride={stride} > cap={}",
                self.max_blocks_per_seq_cap
            );
        }
        if self.last_bt_stride != stride {
            self.last_row_ring.fill(None);
            self.last_bt_stride = stride;
        }

        let mut any_bt_dirty = false;
        for s in 0..num_seqs {
            let slot = input.state_slots.get(s).copied().unwrap_or(self.dummy_state_slot);
            let ring = self.bind_slot(slot)?;
            if slot >= 0 && slot != self.dummy_state_slot {
                let kv_len = input.seq_lens.get(s).copied().unwrap_or(0).max(0) as usize;
                self.slot_seq_len[slot as usize] = kv_len;
            }
            if self.last_row_ring[s] != Some(ring) {
                self.fill_bt_row(s, ring, stride);
                self.last_row_ring[s] = Some(ring);
                any_bt_dirty = true;
            }
            let q0 = input.query_start_loc.get(s).copied().unwrap_or(0).max(0) as usize;
            let q1 = input
                .query_start_loc
                .get(s + 1)
                .copied()
                .unwrap_or(q0 as i32)
                .max(q0 as i32) as usize;
            for t in q0..q1.min(num_tokens) {
                let pos = input.positions.get(t).copied().unwrap_or(0);
                self.h_slot_mapping[t] = self.phys_slot(ring, pos);
            }
        }
        if any_bt_dirty && num_seqs > 0 {
            self.d_block_table
                .copy_from_host_slice(&self.h_block_table[..num_seqs * stride], stream)?;
        }
        if num_tokens > 0 {
            self.d_slot_mapping
                .copy_from_host_slice(&self.h_slot_mapping[..num_tokens], stream)?;
        }
        Ok(())
    }

    /// Stages dummy SWA metadata for pure-decode CUDA Graph capture.
    pub(super) fn stage_graph_capture(
        &mut self,
        bucket_size: usize,
        stride: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.last_row_ring.fill(None);
        self.last_bt_stride = stride;
        let dummy_slot = self.phys_slot(self.dummy_ring, 0);
        for s in 0..bucket_size {
            self.fill_bt_row(s, self.dummy_ring, stride);
            self.last_row_ring[s] = Some(self.dummy_ring);
            self.h_slot_mapping[s] = dummy_slot;
        }
        if bucket_size > 0 {
            self.d_block_table
                .copy_from_host_slice(&self.h_block_table[..bucket_size * stride], stream)?;
            self.d_slot_mapping
                .copy_from_host_slice(&self.h_slot_mapping[..bucket_size], stream)?;
        }
        Ok(())
    }

    /// Stages padded SWA metadata for pure-decode CUDA Graph replay.
    pub(super) fn stage_graph_replay(
        &mut self,
        input: &StepInput,
        bucket_size: usize,
        stride: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.last_bt_stride != stride {
            self.last_row_ring.fill(None);
            self.last_bt_stride = stride;
        }
        let actual_b = input.num_seqs.max(0) as usize;
        let dummy_slot = self.phys_slot(self.dummy_ring, 0);
        let mut any_bt_dirty = false;
        for s in 0..bucket_size {
            let ring = if s < actual_b {
                let slot = input.state_slots.get(s).copied().unwrap_or(self.dummy_state_slot);
                let r = self.bind_slot(slot)?;
                if slot >= 0 && slot != self.dummy_state_slot {
                    let kv_len = input.seq_lens.get(s).copied().unwrap_or(0).max(0) as usize;
                    self.slot_seq_len[slot as usize] = kv_len;
                }
                let pos = input.positions.get(s).copied().unwrap_or(0);
                self.h_slot_mapping[s] = self.phys_slot(r, pos);
                r
            } else {
                self.h_slot_mapping[s] = dummy_slot;
                self.dummy_ring
            };
            if self.last_row_ring[s] != Some(ring) {
                self.fill_bt_row(s, ring, stride);
                self.last_row_ring[s] = Some(ring);
                any_bt_dirty = true;
            }
        }
        if any_bt_dirty && bucket_size > 0 {
            self.d_block_table
                .copy_from_host_slice(&self.h_block_table[..bucket_size * stride], stream)?;
        }
        if bucket_size > 0 {
            self.d_slot_mapping
                .copy_from_host_slice(&self.h_slot_mapping[..bucket_size], stream)?;
        }
        Ok(())
    }

    /// Stages SWA `block_table` and `slot_mapping` for an MTP (DSpark or N-gram) verify round,
    /// returning the flat `[actual_b * (K + 1)]` SWA slots for post-verify DSpark sync.
    pub(super) fn stage_mtp_verify(
        &mut self,
        round: &MtpRoundInput,
        eff_b: usize,
        stride: usize,
        stream: OnecatStream,
    ) -> Result<Vec<i32>> {
        let actual_b = round.num_seqs.max(0) as usize;
        let k1 = round.mtp_steps.max(0) as usize + 1;
        let total_toks = eff_b * k1;
        if eff_b > self.max_batch || total_toks > self.max_step_tokens {
            bail!(
                "SwaRingManager::stage_mtp_verify bounds exceeded: b={eff_b}/{}, tok={total_toks}/{}",
                self.max_batch,
                self.max_step_tokens
            );
        }
        if self.last_bt_stride != stride {
            self.last_row_ring.fill(None);
            self.last_bt_stride = stride;
        }
        self.last_mtp_slots.clear();
        let dummy_slot = self.phys_slot(self.dummy_ring, 0);
        let mut out_slots = vec![dummy_slot; actual_b * k1];
        let mut any_bt_dirty = false;
        for s in 0..eff_b {
            let ring = if s < actual_b {
                let slot = round.state_slots.get(s).copied().unwrap_or(self.dummy_state_slot);
                let r = self.bind_slot(slot)?;
                let base = round.base_kv_lens.get(s).copied().unwrap_or(0);
                if slot >= 0 && slot != self.dummy_state_slot {
                    self.slot_seq_len[slot as usize] = (base + k1 as i32).max(0) as usize;
                }
                let cand_start = s * k1;
                let cand_end = ((s + 1) * k1).min(round.out_state_slots.len());
                let cands = if cand_start < cand_end {
                    round.out_state_slots[cand_start..cand_end].to_vec()
                } else {
                    Vec::new()
                };
                self.last_mtp_slots.push((slot, cands));
                for j in 0..k1 {
                    let ps = self.phys_slot(r, base + j as i32);
                    self.h_slot_mapping[s * k1 + j] = ps;
                    out_slots[s * k1 + j] = ps;
                }
                r
            } else {
                for j in 0..k1 {
                    self.h_slot_mapping[s * k1 + j] = dummy_slot;
                }
                self.dummy_ring
            };
            if self.last_row_ring[s] != Some(ring) {
                self.fill_bt_row(s, ring, stride);
                self.last_row_ring[s] = Some(ring);
                any_bt_dirty = true;
            }
        }
        if any_bt_dirty && eff_b > 0 {
            self.d_block_table
                .copy_from_host_slice(&self.h_block_table[..eff_b * stride], stream)?;
        }
        if total_toks > 0 {
            self.d_slot_mapping
                .copy_from_host_slice(&self.h_slot_mapping[..total_toks], stream)?;
        }
        Ok(out_slots)
    }

    /// Commits O(1) SWA ring migration from `old_state_slot` to `chosen_out_state_slot`
    /// after speculative verify acceptance.
    pub(super) fn commit_mtp_sync(&mut self, accept_indices: &[i32]) {
        let saved = std::mem::take(&mut self.last_mtp_slots);
        for (s, (old_slot, cands)) in saved.into_iter().enumerate() {
            let acc = accept_indices
                .get(s)
                .copied()
                .unwrap_or(0)
                .max(0) as usize;
            if let Some(&chosen) = cands.get(acc) {
                self.migrate_slot(old_slot, chosen);
            }
        }
    }

    #[inline]
    fn prefix_slot_index(&self, slot: i32) -> Option<usize> {
        if self.num_prefix_slots == 0 || slot < self.prefix_slot_start {
            return None;
        }
        let idx = (slot - self.prefix_slot_start) as usize;
        (idx < self.num_prefix_slots).then_some(idx)
    }

    /// Saves the exact live SWA tail covering `[seq_len - W, seq_len)` from each
    /// `(src_active, dst_prefix)` ring into the disjoint `prefix_arena` snapshot pool.
    /// When `defer_dspark=true`, the snapshot stays unpublished (`prefix_valid=false`) until
    /// `flush_dspark_prefix_saves` verifies matching slot & prefix generation IDs and completes
    /// the DSpark tail copy (all-or-nothing publication).
    pub(super) fn save_prefix_tails(
        &mut self,
        copies: &[(i32, i32)],
        defer_dspark: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.prefix_arena.is_none() {
            return Ok(());
        }
        for &(src_active, dst_prefix) in copies {
            let Some(p_idx) = self.prefix_slot_index(dst_prefix) else {
                continue;
            };
            let pgen = self.bump_gen();
            self.prefix_gen[p_idx] = pgen;
            self.prefix_valid[p_idx] = false;
            if src_active < 0 || src_active == self.dummy_state_slot {
                continue;
            }
            let su = src_active as usize;
            let Some(src_ring) = self.slot_to_ring.get(su).copied().flatten() else {
                continue;
            };
            let seq_len = self.slot_seq_len.get(su).copied().unwrap_or(0);
            let src_gen = self.slot_gen.get(su).copied().unwrap_or(0);
            self.prefix_seq_len[p_idx] = seq_len;
            let (start_blk, count) = live_tail_block_range(
                seq_len,
                self.max_swa_window,
                self.block_size,
                self.tail_blocks,
            )?;
            let dst_base = p_idx * self.tail_blocks;
            let runs = ring_tail_runs(
                src_ring * self.ring_blocks,
                self.ring_blocks,
                start_blk,
                count,
            );
            if let Some(ref prefix_arena) = self.prefix_arena {
                for (ring_phys, snap_off, len) in runs {
                    copy_kv_blocks_d2d(
                        &self.arena,
                        ring_phys,
                        prefix_arena,
                        dst_base + snap_off,
                        len,
                        stream,
                    )?;
                }
            }
            if defer_dspark {
                self.pending_dspark_prefix_saves
                    .push((src_active, src_gen, dst_prefix, pgen));
            } else {
                self.prefix_valid[p_idx] = true;
            }
        }
        Ok(())
    }

    /// Flushes deferred DSpark SWA tail snapshots right after `dspark_prefill_sync_impl` commits
    /// DFlare context K/V. Rejects any entry whose active or prefix slot generation changed
    /// (cancellation, reset, or slot recycle between save and flush).
    pub(super) fn flush_dspark_prefix_saves(
        &mut self,
        dspark_src: &PagedKvArena,
        dspark_prefix: &PagedKvArena,
        stream: OnecatStream,
    ) -> Result<()> {
        let pending = std::mem::take(&mut self.pending_dspark_prefix_saves);
        for (src_active, src_gen, dst_prefix, dst_pgen) in pending {
            let Some(p_idx) = self.prefix_slot_index(dst_prefix) else {
                continue;
            };
            if self.prefix_gen[p_idx] != dst_pgen {
                continue;
            }
            let su = src_active as usize;
            if self.slot_gen.get(su).copied() != Some(src_gen) {
                continue;
            }
            let Some(src_ring) = self.slot_to_ring.get(su).copied().flatten() else {
                continue;
            };
            let seq_len = self.prefix_seq_len[p_idx];
            let (start_blk, count) = live_tail_block_range(
                seq_len,
                self.max_swa_window,
                self.block_size,
                self.tail_blocks,
            )?;
            let dst_base = p_idx * self.tail_blocks;
            let runs = ring_tail_runs(
                src_ring * self.ring_blocks,
                self.ring_blocks,
                start_blk,
                count,
            );
            for (ring_phys, snap_off, len) in runs {
                copy_kv_blocks_d2d(
                    dspark_src,
                    ring_phys,
                    dspark_prefix,
                    dst_base + snap_off,
                    len,
                    stream,
                )?;
            }
            self.prefix_valid[p_idx] = true;
        }
        Ok(())
    }

    /// Validates that every requested `(src_prefix, _)` snapshot is finalized before any
    /// destination conv or SWA state is mutated (atomic all-or-nothing pre-check).
    pub(super) fn validate_prefix_restores(&self, copies: &[(i32, i32)]) -> Result<()> {
        if self.prefix_arena.is_none() {
            return Ok(());
        }
        for &(src_prefix, _) in copies {
            let Some(p_idx) = self.prefix_slot_index(src_prefix) else {
                continue;
            };
            if !self.prefix_valid[p_idx] {
                bail!(
                    "SwaRingManager::validate_prefix_restores: prefix slot {src_prefix} is not finalized (stale or aborted DSpark save)"
                );
            }
        }
        Ok(())
    }

    /// Restores the saved live SWA tail from each `(src_prefix, dst_active)` snapshot into
    /// `dst_active`'s private ring. Fails closed if the snapshot was never finalized.
    pub(super) fn restore_prefix_tails(
        &mut self,
        copies: &[(i32, i32)],
        dspark_arenas: Option<(&PagedKvArena, &PagedKvArena)>,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.prefix_arena.is_none() {
            return Ok(());
        }
        for &(src_prefix, dst_active) in copies {
            let Some(p_idx) = self.prefix_slot_index(src_prefix) else {
                continue;
            };
            if !self.prefix_valid[p_idx] {
                bail!(
                    "SwaRingManager::restore_prefix_tails: prefix slot {src_prefix} was not finalized (stale or aborted DSpark save)"
                );
            }
            if dst_active < 0 || dst_active == self.dummy_state_slot {
                continue;
            }
            let dst_ring = self.bind_slot(dst_active)?;
            let seq_len = self.prefix_seq_len[p_idx];
            let du = dst_active as usize;
            if du < self.slot_seq_len.len() {
                self.slot_seq_len[du] = seq_len;
                self.slot_gen[du] = self.bump_gen();
            }
            let (start_blk, count) = live_tail_block_range(
                seq_len,
                self.max_swa_window,
                self.block_size,
                self.tail_blocks,
            )?;
            let src_base = p_idx * self.tail_blocks;
            let runs = ring_tail_runs(
                dst_ring * self.ring_blocks,
                self.ring_blocks,
                start_blk,
                count,
            );
            if let Some(ref prefix_arena) = self.prefix_arena {
                for (ring_phys, snap_off, len) in runs {
                    copy_kv_blocks_d2d(
                        prefix_arena,
                        src_base + snap_off,
                        &self.arena,
                        ring_phys,
                        len,
                        stream,
                    )?;
                }
            }
            if let Some((dspark_prefix, dspark_dst)) = dspark_arenas {
                for (ring_phys, snap_off, len) in runs {
                    copy_kv_blocks_d2d(
                        dspark_prefix,
                        src_base + snap_off,
                        dspark_dst,
                        ring_phys,
                        len,
                        stream,
                    )?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "swa_ring_tests.rs"]
mod tests;
