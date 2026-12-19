// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Foreign Engram weights, per-slot token history, row staging and scratch buffers.

use std::cell::Cell;
use std::fs::File;
use std::sync::{Arc, Mutex};

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, Event, OnecatStream, PinnedRing, Session};
use rayon::prelude::*;

use super::super::types::PackedM8Weight;
use super::bridge::{
    DualTokenizerKeyBridge, FOREIGN_ENGRAM_CONCAT_DIM, MAX_FACTORIZED_RANK, QwenHist,
};
use crate::LinearWeight;
use crate::deepseek_v41::engram_io::{EngramPreadPool, EngramRowRamCache, fill_engram_rows_cached};
use crate::deepseek_v41::engram_peer::EngramRamPool;
use crate::deepseek_v41::types::{DSV41_ENGRAM_HEADS, DSV41_ENGRAM_ROW_BYTES};

// Load-time-only enum: constructed once per layer while loading weights, never in the decode
// hot path; boxing the larger variant would only churn the loader for no runtime gain.
#[allow(clippy::large_enum_variant)]
pub(in crate::qwen4_moe) enum ForeignEngramProj {
    FullRank {
        _key_proj_buf: DeviceBuffer,
        _value_proj_buf: DeviceBuffer,
        key_proj: LinearWeight,
        value_proj: LinearWeight,
        m8_kv_proj: Option<PackedM8Weight>,
        m8_kv_ns: [i32; 2],
    },
    Factorized {
        _key_down_buf: DeviceBuffer,
        _key_up_buf: DeviceBuffer,
        _val_down_buf: DeviceBuffer,
        _val_up_buf: DeviceBuffer,
        key_down: LinearWeight,
        key_up: LinearWeight,
        val_down: LinearWeight,
        val_up: LinearWeight,
        m8_down: Option<PackedM8Weight>,
        m8_down_ns: [i32; 2],
        m8_key_up: Option<PackedM8Weight>,
        m8_key_up_ns: [i32; 1],
        m8_val_up: Option<PackedM8Weight>,
        m8_val_up_ns: [i32; 1],
    },
}

pub(in crate::qwen4_moe) struct ForeignEngramLayerWeights {
    pub(in crate::qwen4_moe) target_layer_idx: usize,
    pub(in crate::qwen4_moe) channel: usize,
    pub(in crate::qwen4_moe) row_bias: i32,
    pub(in crate::qwen4_moe) row_file: Arc<File>,
    pub(in crate::qwen4_moe) ram_cache: Arc<Mutex<EngramRowRamCache>>,
    pub(in crate::qwen4_moe) ram_pool: Arc<EngramRamPool>,
    pub(in crate::qwen4_moe) proj: ForeignEngramProj,
    pub(super) _norm_key_buf: DeviceBuffer,
    pub(super) _norm_query_buf: DeviceBuffer,
    pub(super) _norm_conv_buf: DeviceBuffer,
    pub(super) _conv_weight_buf: DeviceBuffer,
    pub(in crate::qwen4_moe) norm_key: DevicePtr,
    pub(in crate::qwen4_moe) norm_query: DevicePtr,
    pub(in crate::qwen4_moe) norm_conv: DevicePtr,
    pub(in crate::qwen4_moe) conv_weight: DevicePtr,
    pub(in crate::qwen4_moe) conv_state: DeviceBuffer,
    pub(in crate::qwen4_moe) conv_slot_bytes: usize,
}

pub(in crate::qwen4_moe) struct ForeignEngramShared {
    pub(in crate::qwen4_moe) bridge: DualTokenizerKeyBridge,
    pub(in crate::qwen4_moe) pread_pool: Arc<EngramPreadPool>,
    pub(in crate::qwen4_moe) layers: Vec<ForeignEngramLayerWeights>,
    pub(in crate::qwen4_moe) q_hists: Vec<Mutex<QwenHist>>,
}

impl ForeignEngramShared {
    #[inline]
    pub(in crate::qwen4_moe) fn layer_for(
        &self,
        layer_idx: usize,
    ) -> Option<(usize, &ForeignEngramLayerWeights)> {
        self.layers
            .iter()
            .enumerate()
            .find(|(_, l)| l.target_layer_idx == layer_idx)
    }

    #[inline]
    fn hist_at(&self, slot: i32) -> QwenHist {
        if slot < 0 {
            return QwenHist::default();
        }
        self.q_hists
            .get(slot as usize)
            .and_then(|m| m.lock().ok().map(|g| *g))
            .unwrap_or_default()
    }

    #[inline]
    fn set_hist(&self, slot: i32, h: QwenHist) {
        if slot >= 0
            && let Some(m) = self.q_hists.get(slot as usize)
            && let Ok(mut g) = m.lock()
        {
            *g = h;
        }
    }

    #[inline]
    pub(in crate::qwen4_moe) fn copy_ctx(&self, src_slot: usize, dst_slot: usize) {
        if src_slot == dst_slot {
            return;
        }
        if let (Some(src), Some(dst)) = (self.q_hists.get(src_slot), self.q_hists.get(dst_slot))
            && let Ok(s) = src.lock()
        {
            let h = *s;
            drop(s);
            if let Ok(mut d) = dst.lock() {
                *d = h;
            }
        }
    }

    #[inline]
    pub(in crate::qwen4_moe) fn reset_slot(&self, slot: usize) {
        if let Some(m) = self.q_hists.get(slot)
            && let Ok(mut g) = m.lock()
        {
            g.clear();
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4_moe) fn prepare_batch_rows(
        &self,
        scratch: &mut ForeignEngramScratch,
        token_ids: &[i32],
        query_start_loc: &[i32],
        state_slots: &[i32],
        out_state_slots: Option<&[i32]>,
        num_seqs: usize,
        num_tokens: usize,
        compute_stream: OnecatStream,
        h2d_stream: OnecatStream,
        overlap_layer0: bool,
    ) -> Result<()> {
        if num_tokens == 0 {
            return Ok(());
        }
        // 1. Build per-token rolling QwenHist snapshots (sequential per seq, <10us for 4k tokens)
        //    and update slot histories (supporting DFlash2 `out_state_slots`).
        let mut tok_hists = vec![QwenHist::default(); num_tokens];
        let mut is_boundary = vec![false; num_tokens];
        for s in 0..num_seqs {
            let start = query_start_loc[s] as usize;
            let end = query_start_loc[s + 1] as usize;
            let mut h = self.hist_at(state_slots[s]);
            for tok in start..end {
                let qid = token_ids[tok];
                if self.bridge.is_qwen_boundary(qid) {
                    h.clear();
                    is_boundary[tok] = true;
                } else {
                    h.push(qid);
                    tok_hists[tok] = h;
                }
                if let Some(out_slots) = out_state_slots {
                    self.set_hist(out_slots[tok], h);
                }
            }
            if out_state_slots.is_none() {
                self.set_hist(state_slots[s], h);
            }
        }

        // 2. Compute DeepSeek compressed lag-4 quads (data-parallel on CPU for prefill chunks!)
        let lags_per_tok: Vec<[i64; 4]> = if num_tokens >= 64 {
            tok_hists
                .par_iter()
                .zip(is_boundary.par_iter())
                .map(|(h, &b)| {
                    if b {
                        [-1i64; 4]
                    } else {
                        self.bridge.window_to_lags(h)
                    }
                })
                .collect()
        } else {
            tok_hists
                .iter()
                .zip(is_boundary.iter())
                .map(|(h, &b)| {
                    if b {
                        [-1i64; 4]
                    } else {
                        self.bridge.window_to_lags(h)
                    }
                })
                .collect()
        };

        // 3. For each attached foreign Engram channel (Layer 1 & Layer 14), hash -> disk/cache fetch -> pinned H2D.
        let total_rows = num_tokens * DSV41_ENGRAM_HEADS;
        let total_bytes = total_rows * DSV41_ENGRAM_ROW_BYTES;
        if self.layers.len() == 2 && scratch.channels.len() == 2 {
            let (ch0_slice, ch1_slice) = scratch.channels.split_at_mut(1);
            let ch0 = &mut ch0_slice[0];
            let ch1 = &mut ch1_slice[0];
            let l0 = &self.layers[0];
            let l1 = &self.layers[1];
            let (slot0, h0) =
                ops_mem::pinned_ring_acquire_slice::<u8>(&mut ch0.pinned_ring, total_bytes)?;
            let (slot1, h1) =
                ops_mem::pinned_ring_acquire_slice::<u8>(&mut ch1.pinned_ring, total_bytes)?;
            let (r0, r1) = rayon::join(
                || -> Result<()> {
                    let mut row_ids = vec![0u64; total_rows];
                    for (tok, &lags) in lags_per_tok.iter().enumerate() {
                        let base = tok * DSV41_ENGRAM_HEADS;
                        self.bridge.hash_lags_for_channel(
                            l0.channel,
                            lags,
                            &mut row_ids[base..base + DSV41_ENGRAM_HEADS],
                        );
                    }
                    fill_engram_rows_cached(
                        &self.pread_pool,
                        &l0.ram_cache,
                        &l0.ram_pool,
                        &l0.row_file,
                        &row_ids,
                        h0,
                    )
                },
                || -> Result<()> {
                    let mut row_ids = vec![0u64; total_rows];
                    for (tok, &lags) in lags_per_tok.iter().enumerate() {
                        let base = tok * DSV41_ENGRAM_HEADS;
                        self.bridge.hash_lags_for_channel(
                            l1.channel,
                            lags,
                            &mut row_ids[base..base + DSV41_ENGRAM_HEADS],
                        );
                    }
                    fill_engram_rows_cached(
                        &self.pread_pool,
                        &l1.ram_cache,
                        &l1.ram_pool,
                        &l1.row_file,
                        &row_ids,
                        h1,
                    )
                },
            );
            r0?;
            r1?;
            ch0.submit_h2d(
                slot0,
                total_bytes,
                Some(compute_stream),
                h2d_stream,
                overlap_layer0,
            )?;
            ch1.submit_h2d(
                slot1,
                total_bytes,
                Some(compute_stream),
                h2d_stream,
                overlap_layer0,
            )?;
        } else {
            let mut row_ids = vec![0u64; total_rows];
            for (ci, layer) in self.layers.iter().enumerate() {
                for (tok, &lags) in lags_per_tok.iter().enumerate() {
                    let base = tok * DSV41_ENGRAM_HEADS;
                    self.bridge.hash_lags_for_channel(
                        layer.channel,
                        lags,
                        &mut row_ids[base..base + DSV41_ENGRAM_HEADS],
                    );
                }
                let ch_scratch = &mut scratch.channels[ci];
                let (slot_idx, h_buf) = ops_mem::pinned_ring_acquire_slice::<u8>(
                    &mut ch_scratch.pinned_ring,
                    total_bytes,
                )?;
                fill_engram_rows_cached(
                    &self.pread_pool,
                    &layer.ram_cache,
                    &layer.ram_pool,
                    &layer.row_file,
                    &row_ids,
                    h_buf,
                )?;
                ch_scratch.submit_h2d(
                    slot_idx,
                    total_bytes,
                    Some(compute_stream),
                    h2d_stream,
                    overlap_layer0,
                )?;
            }
        }
        Ok(())
    }

    pub(in crate::qwen4_moe) fn prepare_padded_decode_rows(
        &self,
        scratch: &mut ForeignEngramScratch,
        token_ids: &[i32],
        state_slots: &[i32],
        actual_b: usize,
        bucket_size: usize,
        h2d_stream: OnecatStream,
    ) -> Result<()> {
        let mut lags_per_tok = vec![[-1i64; 4]; actual_b];
        for i in 0..actual_b {
            let slot = state_slots[i];
            let qid = token_ids[i];
            let mut h = self.hist_at(slot);
            if self.bridge.is_qwen_boundary(qid) {
                h.clear();
                lags_per_tok[i] = [-1i64; 4];
            } else {
                h.push(qid);
                lags_per_tok[i] = self.bridge.window_to_lags(&h);
            }
            self.set_hist(slot, h);
        }

        let active_rows = actual_b * DSV41_ENGRAM_HEADS;
        let bucket_bytes = bucket_size * DSV41_ENGRAM_HEADS * DSV41_ENGRAM_ROW_BYTES;
        let mut row_ids = vec![0u64; active_rows];

        for (ci, layer) in self.layers.iter().enumerate() {
            for (i, &lags) in lags_per_tok.iter().enumerate() {
                let base = i * DSV41_ENGRAM_HEADS;
                self.bridge.hash_lags_for_channel(
                    layer.channel,
                    lags,
                    &mut row_ids[base..base + DSV41_ENGRAM_HEADS],
                );
            }
            let ch_scratch = &mut scratch.channels[ci];
            let (slot_idx, h_buf) = ops_mem::pinned_ring_acquire_slice::<u8>(
                &mut ch_scratch.pinned_ring,
                bucket_bytes,
            )?;
            fill_engram_rows_cached(
                &self.pread_pool,
                &layer.ram_cache,
                &layer.ram_pool,
                &layer.row_file,
                &row_ids,
                h_buf,
            )?;
            ch_scratch.submit_h2d(slot_idx, bucket_bytes, None, h2d_stream, false)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4_moe) fn prepare_split_verify_rows(
        &self,
        scratch: &mut ForeignEngramScratch,
        anchor_tokens: &[i32],
        draft_ids: &[i32],
        state_slots: &[i32],
        out_state_slots: &[i32],
        actual_b: usize,
        eff_b: usize,
        k: usize,
        h2d_stream: OnecatStream,
    ) -> Result<()> {
        let k1 = k + 1;
        let total = eff_b * k1;
        let mut q_tokens = vec![0i32; total];
        let mut qsl = Vec::with_capacity(eff_b + 1);
        for s in 0..eff_b {
            qsl.push((s * k1) as i32);
            for j in 0..k1 {
                let tok = s * k1 + j;
                q_tokens[tok] = if s >= actual_b {
                    -1
                } else if j == 0 {
                    anchor_tokens[s]
                } else {
                    draft_ids[s * k + (j - 1)]
                };
            }
        }
        qsl.push(total as i32);
        self.prepare_batch_rows(
            scratch,
            &q_tokens,
            &qsl,
            state_slots,
            Some(out_state_slots),
            eff_b,
            total,
            h2d_stream,
            h2d_stream,
            true,
        )
    }
}

pub(in crate::qwen4_moe) struct ForeignEngramChannelScratch {
    pub(in crate::qwen4_moe) d_raw: DeviceBuffer, // [max_tokens * 24 * 264] u8
    pub(in crate::qwen4_moe) pinned_ring: PinnedRing,
    pub(in crate::qwen4_moe) h2d_done: Event,
    pub(in crate::qwen4_moe) d_raw_safe: Event,
    pub(in crate::qwen4_moe) pending_async_wait: Cell<bool>,
}

impl ForeignEngramChannelScratch {
    fn alloc(sess: &Session, max_tokens: usize, stream: OnecatStream) -> Result<Self> {
        let raw_bytes = max_tokens * DSV41_ENGRAM_HEADS * DSV41_ENGRAM_ROW_BYTES;
        Ok(Self {
            d_raw: sess.alloc_zeroed(raw_bytes, stream)?,
            pinned_ring: PinnedRing::new(sess, 2, raw_bytes)?,
            h2d_done: Event::new(sess, false)?,
            d_raw_safe: Event::new(sess, false)?,
            pending_async_wait: Cell::new(false),
        })
    }

    #[inline]
    fn submit_h2d(
        &self,
        slot_idx: u32,
        nbytes: usize,
        wait_compute_stream: Option<OnecatStream>,
        h2d_stream: OnecatStream,
        overlap: bool,
    ) -> Result<()> {
        if let Some(comp_stream) = wait_compute_stream
            && comp_stream != h2d_stream
        {
            ops_mem::stream_wait_event(h2d_stream, &self.d_raw_safe)?;
        }
        ops_mem::pinned_ring_submit_h2d(
            &self.pinned_ring,
            slot_idx,
            DeviceMutPtr::from_buf(&self.d_raw),
            nbytes,
            h2d_stream,
        )?;
        if overlap {
            self.h2d_done.record(h2d_stream)?;
            self.pending_async_wait.set(true);
        } else {
            self.pending_async_wait.set(false);
        }
        Ok(())
    }
}

pub(in crate::qwen4_moe) struct ForeignEngramScratch {
    pub(in crate::qwen4_moe) channels: Vec<ForeignEngramChannelScratch>,
    pub(in crate::qwen4_moe) d_emb: DeviceBuffer, // [max_tokens, 6144] FP16
    pub(in crate::qwen4_moe) d_gated_val: DeviceBuffer, // [max_tokens, 8192] FP16
    pub(in crate::qwen4_moe) d_bottleneck_k: DeviceBuffer, // [max_tokens, MAX_FACTORIZED_RANK] FP16
    pub(in crate::qwen4_moe) d_bottleneck_v: DeviceBuffer, // [max_tokens, MAX_FACTORIZED_RANK] FP16
}

impl ForeignEngramScratch {
    pub(in crate::qwen4_moe) fn alloc(
        sess: &Session,
        num_channels: usize,
        hyper_dim: i32,
        max_tokens: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let mut channels = Vec::with_capacity(num_channels);
        for _ in 0..num_channels {
            channels.push(ForeignEngramChannelScratch::alloc(
                sess, max_tokens, stream,
            )?);
        }
        Ok(Self {
            channels,
            d_emb: sess.alloc_zeroed(max_tokens * FOREIGN_ENGRAM_CONCAT_DIM * 2, stream)?,
            d_gated_val: sess.alloc_buffer(max_tokens * (hyper_dim as usize) * 2)?,
            d_bottleneck_k: sess.alloc_buffer(max_tokens * MAX_FACTORIZED_RANK * 2)?,
            d_bottleneck_v: sess.alloc_buffer(max_tokens * MAX_FACTORIZED_RANK * 2)?,
        })
    }

    pub(in crate::qwen4_moe) fn wait_all_pending(&self, stream: OnecatStream) -> Result<()> {
        for ch in &self.channels {
            if ch.pending_async_wait.replace(false) {
                ops_mem::stream_wait_event(stream, &ch.h2d_done)?;
            }
        }
        Ok(())
    }

    pub(in crate::qwen4_moe) fn zero_for_capture(
        &self,
        num_tokens: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let nbytes = num_tokens * DSV41_ENGRAM_HEADS * DSV41_ENGRAM_ROW_BYTES;
        for ch in &self.channels {
            ops_mem::memset_async(
                DeviceMutPtr::from_buf(&ch.d_raw),
                0,
                nbytes.min(ch.d_raw.len()),
                stream,
            )?;
            ch.pending_async_wait.set(false);
        }
        Ok(())
    }
}
