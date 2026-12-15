// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Shared DFlash2 target hidden-state capture & CUDA Graph prep (safe Rust).

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatStream, PinnedBuf, Session,
};
use tracing::info;

use crate::blocks::{HotQpnDraftHead, PackedQpnWeight, UnifiedLmHead, require_comm};

use super::weights::pack_m8_concat;
use super::{DFlash2Shared, SharedDFlash2Engine};

impl DFlash2Shared {
    /// Captures the post-layer target hidden state (un-normalized residual stream `hidden + residual`)
    /// into caller-owned `d_aux_taps` after decoder layer `layer_idx` finishes, when `layer_idx` is
    /// in `self.target_layer_ids`. Safe for concurrent Main Path + Prefill Lane execution on
    /// separate `d_aux_taps` and `comm` handles.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn capture_target_hidden_into(
        &self,
        layer_idx: usize,
        d_residual: &DeviceBuffer,
        d_aux_taps: &[DeviceBuffer],
        num_tokens: i32,
        used_prefill_sp: bool,
        comm: Option<&Comm>,
        stream: OnecatStream,
    ) -> Result<bool> {
        let Some(&slot_i8) = self.tap_slot_for_layer.get(layer_idx) else {
            return Ok(false);
        };
        if slot_i8 < 0 || num_tokens <= 0 {
            return Ok(false);
        }
        let tap_slot = slot_i8 as usize;
        let h = self.hidden_size as usize;
        let tp = self.host.tp_size;
        let total_toks = num_tokens as usize;

        if used_prefill_sp && tp > 1 && total_toks.is_multiple_of(tp) {
            let comm_ref = require_comm(comm, "DFlash2 capture_target_hidden SP all_gather")?;
            let tpr = total_toks / tp;
            let rank_off_bytes = self.host.rank * tpr * h * 2;
            ops_comm::all_gather(
                comm_ref,
                DevicePtr::from_buf_offset(d_residual, rank_off_bytes),
                DeviceMutPtr::from_buf(&d_aux_taps[tap_slot]),
                tpr * h,
                OnecatDtype::ONECAT_DTYPE_FP16,
                stream,
            )?;
        } else {
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf(&d_aux_taps[tap_slot]),
                DevicePtr::from_buf(d_residual),
                total_toks * h * 2,
                stream,
            )?;
        }
        Ok(true)
    }

    /// Captures a contiguous `[num_tokens, hidden_size]` FP16 target hidden buffer into caller-owned
    /// `d_aux_taps` after decoder layer `layer_idx` finishes.
    #[inline]
    pub fn capture_target_hidden_ptr_into(
        &self,
        layer_idx: usize,
        src_fp16: DevicePtr,
        d_aux_taps: &[DeviceBuffer],
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        let Some(&slot_i8) = self.tap_slot_for_layer.get(layer_idx) else {
            return Ok(false);
        };
        if slot_i8 < 0 || num_tokens <= 0 {
            return Ok(false);
        }
        let bytes = (num_tokens as usize) * (self.hidden_size as usize) * 2;
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf(&d_aux_taps[slot_i8 as usize]),
            src_fp16,
            bytes,
            stream,
        )?;
        Ok(true)
    }

    /// Captures the collapsed block input of decoder layer `next_layer_idx` (`== target_layer_id + 1`)
    /// into caller-owned `d_aux_taps`.
    #[inline]
    pub fn capture_target_hidden_pre_layer_into(
        &self,
        next_layer_idx: usize,
        d_block_input: DevicePtr,
        d_aux_taps: &[DeviceBuffer],
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        let Some(&slot_i8) = self.tap_slot_for_next_layer.get(next_layer_idx) else {
            return Ok(false);
        };
        if slot_i8 < 0 || num_tokens <= 0 {
            return Ok(false);
        }
        let bytes = (num_tokens as usize) * (self.hidden_size as usize) * 2;
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf(&d_aux_taps[slot_i8 as usize]),
            d_block_input,
            bytes,
            stream,
        )?;
        Ok(true)
    }
}

impl SharedDFlash2Engine {
    /// Captures the post-layer target hidden state after decoder layer `layer_idx` finishes.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn capture_target_hidden(
        &self,
        layer_idx: usize,
        d_residual: &DeviceBuffer,
        num_tokens: i32,
        used_prefill_sp: bool,
        comm: Option<&Comm>,
        stream: OnecatStream,
    ) -> Result<bool> {
        self.shared.capture_target_hidden_into(
            layer_idx,
            d_residual,
            &self.d_aux_taps,
            num_tokens,
            used_prefill_sp,
            comm,
            stream,
        )
    }

    /// Captures a contiguous `[num_tokens, hidden_size]` FP16 target hidden buffer after decoder
    /// layer `layer_idx` finishes (zero-overhead O(1) no-op for non-tapped layers).
    #[inline]
    pub fn capture_target_hidden_ptr(
        &self,
        layer_idx: usize,
        src_fp16: DevicePtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        self.shared.capture_target_hidden_ptr_into(
            layer_idx,
            src_fp16,
            &self.d_aux_taps,
            num_tokens,
            stream,
        )
    }

    /// Captures the collapsed block input of decoder layer `next_layer_idx` (`== target_layer_id + 1`).
    #[inline]
    pub fn capture_target_hidden_pre_layer(
        &self,
        next_layer_idx: usize,
        d_block_input: DevicePtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        self.shared.capture_target_hidden_pre_layer_into(
            next_layer_idx,
            d_block_input,
            &self.d_aux_taps,
            num_tokens,
            stream,
        )
    }

    /// Prepares fixed dummy metadata for capturing `MTP_DRAFT_GRAPH` at fixed `active_k = self.shared.steps`
    /// and batch bucket `bucket_size`.
    pub fn prepare_draft_capture(
        &mut self,
        bucket_size: usize,
        d_block_table: &DeviceBuffer,
        h_pad_block_table: &mut PinnedBuf<i32>,
        stream: OnecatStream,
    ) -> Result<()> {
        self.prepare_draft_capture_with_k(
            bucket_size,
            self.shared.steps,
            d_block_table,
            h_pad_block_table,
            stream,
        )
    }

    /// Prepares fixed dummy metadata for capturing `MTP_DRAFT_GRAPH` at `(bucket_size, active_k)`.
    pub fn prepare_draft_capture_with_k(
        &mut self,
        bucket_size: usize,
        active_k: usize,
        d_block_table: &DeviceBuffer,
        h_pad_block_table: &mut PinnedBuf<i32>,
        stream: OnecatStream,
    ) -> Result<()> {
        let k1 = active_k.clamp(1, self.shared.steps) + 1;
        let total = bucket_size * k1;
        let dummy_kv = self.shared.host.dummy_kv_block;
        let block_size = self.shared.host.block_size;
        let dummy_slot = dummy_kv * block_size;
        let stride = self.shared.host.max_blocks_per_seq_cap;
        let s = self.meta_slot_elems;
        let mask_id = self.shared.mask_token_id;

        for i in 0..bucket_size {
            self.h_df_meta_slab[3 * s + i] = k1 as i32;
            self.h_df_meta_slab[4 * s + i] = (i * k1) as i32;
            h_pad_block_table[i * stride] = dummy_kv;
            for j in 0..k1 {
                self.h_df_meta_slab[i * k1 + j] = if j == 0 { 0 } else { mask_id };
                self.h_df_meta_slab[s + i * k1 + j] = j as i32;
                self.h_df_meta_slab[2 * s + i * k1 + j] =
                    dummy_slot + (j as i32).min(block_size - 1);
            }
        }
        self.h_df_meta_slab[4 * s + bucket_size] = total as i32;

        self.d_df_meta_slab
            .copy_from_host_slice(&self.h_df_meta_slab[..5 * s], stream)?;
        d_block_table.copy_from_host_slice(&h_pad_block_table[..bucket_size * stride], stream)?;
        self.invalidate_bt_cache();
        Ok(())
    }

    /// Prepares fixed dummy metadata for capturing `MTP_VERIFY_GRAPH` at fixed `active_k = self.shared.steps`
    /// and batch bucket `bucket_size`.
    pub fn prepare_verify_capture(
        &mut self,
        bucket_size: usize,
        d_block_table: &DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<()> {
        self.prepare_verify_capture_with_k(bucket_size, self.shared.steps, d_block_table, stream)
    }

    /// Prepares fixed dummy metadata for capturing `MTP_VERIFY_GRAPH` at `(bucket_size, active_k)`.
    pub fn prepare_verify_capture_with_k(
        &mut self,
        bucket_size: usize,
        active_k: usize,
        d_block_table: &DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<()> {
        let k1 = active_k.clamp(1, self.shared.steps) + 1;
        let total = bucket_size * k1;
        let dummy_kv = self.shared.host.dummy_kv_block;
        let block_size = self.shared.host.block_size;
        let dummy_slot = dummy_kv * block_size;
        let dummy_gdn = self.shared.host.dummy_gdn_slot;
        let phys_dummy_gdn = self.shared.host.phys_dummy_gdn_slot;
        let stride = self.shared.host.max_blocks_per_seq_cap;
        let s = self.meta_slot_elems;

        for i in 0..bucket_size {
            self.h_ver_meta_slab[3 * s + i] = k1 as i32;
            self.h_ver_meta_slab[4 * s + i] = (k1 as i32) / 4;
            self.h_ver_meta_slab[6 * s + i] = (i * k1) as i32;
            self.h_ver_meta_slab[7 * s + i] = dummy_gdn;
            self.h_ver_meta_slab[8 * s + i] = phys_dummy_gdn;
            self.h_ver_meta_slab[9 * s + i] = 0;
            self.h_ver_meta_slab[10 * s + i] = -1;
            self.h_ver_block_table[i * stride] = dummy_kv;
            for j in 0..k1 {
                self.h_ver_meta_slab[i * k1 + j] = 0;
                self.h_ver_meta_slab[s + i * k1 + j] = j as i32;
                self.h_ver_meta_slab[2 * s + i * k1 + j] =
                    dummy_slot + (j as i32).min(block_size - 1);
                self.h_ver_meta_slab[5 * s + i * k1 + j] = i as i32;
                self.h_ver_meta_slab[11 * s + i * k1 + j] = dummy_gdn;
                self.h_ver_meta_slab[12 * s + i * k1 + j] = j as i32;
            }
        }
        self.h_ver_meta_slab[6 * s + bucket_size] = total as i32;

        self.d_ver_meta_slab
            .copy_from_host_slice(&self.h_ver_meta_slab[..13 * s], stream)?;
        d_block_table
            .copy_from_host_slice(&self.h_ver_block_table[..bucket_size * stride], stream)?;
        self.invalidate_bt_cache();
        Ok(())
    }

    /// Prepares fixed dummy metadata for capturing `MTP_SYNC_GRAPH` at batch bucket `bucket_size`.
    pub fn prepare_sync_capture(
        &mut self,
        bucket_size: usize,
        d_block_table: &DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<()> {
        self.prepare_sync_capture_with_k(bucket_size, self.shared.steps, d_block_table, stream)
    }

    /// Prepares fixed dummy metadata for capturing `MTP_SYNC_GRAPH` at `(bucket_size, active_k)`.
    pub fn prepare_sync_capture_with_k(
        &mut self,
        bucket_size: usize,
        active_k: usize,
        d_block_table: &DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<()> {
        self.prepare_verify_capture_with_k(bucket_size, active_k, d_block_table, stream)
    }

    /// Lazily builds the FR-Spec QPN4+QPN8 Draft Hot Vocabulary for TP4 `H=2048` 248K-vocab runners
    /// (no-op for other geometries; Qwen3.5/3.8 `H=5120` uses `UnifiedLmHead::ensure_hot_nvfp4_draft_ready`).
    pub fn ensure_hot_qpn_draft_head(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        lm_head: &mut UnifiedLmHead,
        d_workspace: &DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<()> {
        let sh = &self.shared;
        if lm_head.has_hot_qpn_draft() {
            return Ok(());
        }
        if !(lm_head.is_sharded()
            && sh.host.tp_size == 4
            && sh.host.vocab_size == 248_320
            && lm_head.vocab_local == 62_080
            && sh.hidden_size == 2048)
        {
            return Ok(());
        }
        let Some(lm_head_fp16) = lm_head.weight.as_fp16_ptr() else {
            return Ok(());
        };
        let Some(c) = comm else {
            return Ok(());
        };
        const HOT_TOTAL: usize = 147_456;
        const SPECIAL_START: i32 = 248_044;
        const SPECIAL_END: i32 = 248_077;
        const N_BPE: usize = HOT_TOTAL - ((SPECIAL_END - SPECIAL_START) as usize);
        let hot_local = HOT_TOTAL / 4;
        let hot_fp16_bytes = hot_local * (sh.hidden_size as usize) * 2;
        if d_workspace.len() < hot_fp16_bytes {
            return Ok(());
        }

        let mut my_hot_ids = Vec::with_capacity(hot_local);
        for g_idx in (sh.host.rank..HOT_TOTAL).step_by(4) {
            let gid = if g_idx < N_BPE {
                g_idx as i32
            } else {
                SPECIAL_START + ((g_idx - N_BPE) as i32)
            };
            my_hot_ids.push(gid);
        }

        const CHUNK_ROWS: usize = 4096;
        let row_bytes = (sh.hidden_size as usize) * 2;
        let d_bcast = sess.alloc_buffer(CHUNK_ROWS * row_bytes)?;
        let d_src_idx = sess.alloc_buffer(CHUNK_ROWS * 4)?;
        let mut h_src_idx = Vec::with_capacity(CHUNK_ROWS);
        let d_hot_fp16_base = DeviceMutPtr::from_buf(d_workspace);
        let shard_rows = lm_head.vocab_local as usize;

        let mut cur_j = 0usize;
        for owner in 0..4usize {
            let owner_start = (owner * shard_rows) as i32;
            let mut off = 0usize;
            while off < shard_rows {
                let cnt = (shard_rows - off).min(CHUNK_ROWS);
                let lo = owner_start + (off as i32);
                let hi = lo + (cnt as i32);
                let need_chunk = lo < (N_BPE as i32) || (hi > SPECIAL_START && lo < SPECIAL_END);
                if need_chunk {
                    if sh.host.rank == owner {
                        ops_mem::memcpy_d2d_async(
                            DeviceMutPtr::from_buf(&d_bcast),
                            lm_head_fp16.byte_add(off * row_bytes),
                            cnt * row_bytes,
                            stream,
                        )?;
                    }
                    ops_comm::broadcast(
                        c,
                        DeviceMutPtr::from_buf(&d_bcast),
                        cnt * row_bytes,
                        owner as i32,
                        stream,
                    )?;
                    h_src_idx.clear();
                    let j_begin = cur_j;
                    while cur_j < hot_local && my_hot_ids[cur_j] >= lo && my_hot_ids[cur_j] < hi {
                        h_src_idx.push(my_hot_ids[cur_j] - lo);
                        cur_j += 1;
                    }
                    if !h_src_idx.is_empty() {
                        d_src_idx.copy_from_host_slice(&h_src_idx, stream)?;
                        ops_tensor::qpn_gather_rows_fp16(
                            DevicePtr::from_buf(&d_bcast),
                            DevicePtr::from_buf(&d_src_idx),
                            d_hot_fp16_base.byte_add(j_begin * row_bytes),
                            h_src_idx.len() as i32,
                            sh.hidden_size,
                            stream,
                        )?;
                    }
                }
                off += cnt;
            }
        }

        let d_hot_ids = sess.alloc_buffer(hot_local * 4)?;
        d_hot_ids.copy_from_host_slice(&my_hot_ids, stream)?;

        let q4_codes = sess.alloc_buffer((hot_local * (sh.hidden_size as usize)) / 2)?;
        let q4_scales = sess.alloc_buffer(((sh.hidden_size as usize) / 64) * hot_local * 2)?;
        ops_linear::int4_qpn4_quant_pack_fp16(
            d_hot_fp16_base.as_const(),
            DeviceMutPtr::from_buf(&q4_codes),
            DeviceMutPtr::from_buf(&q4_scales),
            hot_local as i32,
            sh.hidden_size,
            stream,
        )?;
        let q8 = pack_m8_concat(
            sess,
            &[(d_hot_fp16_base.as_const(), hot_local as i32)],
            sh.hidden_size,
            stream,
        )?
        .ok_or_else(|| anyhow::anyhow!("hot QPN8 pack requires valid aligned dims"))?;
        ops_mem::stream_sync(stream)?;

        if sh.host.rank == 0 {
            info!(
                hot_total = HOT_TOTAL,
                hot_per_rank = hot_local,
                "initialized FR-Spec Draft Hot Vocab (QPN4+QPN8, 100% lossless on target)"
            );
        }
        lm_head.set_hot_qpn_draft(HotQpnDraftHead {
            hot_n: hot_local as i32,
            d_hot_ids,
            qpn4: PackedQpnWeight {
                codes: q4_codes,
                scales_f16: q4_scales,
                n: hot_local as i32,
                k: sh.hidden_size,
            },
            qpn8: PackedQpnWeight {
                codes: q8.codes,
                scales_f16: q8.scales_f16,
                n: q8.n,
                k: q8.k,
            },
        });
        Ok(())
    }
}
