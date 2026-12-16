// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Complete Qwen4-MoE L2 CPU HiCache host offload (GDN + QSA + PLE + k_idx).

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceMutPtr, DevicePtr, Event, HostMutPtr, HostPtr, OnecatStream};

use super::Qwen4MoeRank;

/// Serialized host byte width of one PLE `ngram_ctx` slot (`[i64; 2]`, little-endian).
pub(super) const PLE_NGRAM_SLOT_BYTES: usize = std::mem::size_of::<[i64; 2]>();

/// Contiguous L2 CPU HiCache host-buffer byte layout for one Qwen4-MoE recurrent slot:
/// `[gdn_pool | qsa_raw_k_rings | ple_conv_state | ple_ngram_ctx | draft window]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Qwen4RecurrentHostLayout {
    pub(super) gdn_bytes: usize,
    pub(super) qsa_rings_offset: usize,
    pub(super) qsa_rings_bytes: usize,
    pub(super) qsa_num_layers: usize,
    pub(super) qsa_ring_slot_bytes: usize,
    pub(super) ple_conv_offset: usize,
    pub(super) ple_conv_bytes: usize,
    pub(super) ple_ngram_offset: usize,
    pub(super) ple_ngram_bytes: usize,
    pub(super) total_bytes: usize,
}

impl Qwen4RecurrentHostLayout {
    #[inline]
    pub(super) fn new(
        gdn_bytes: usize,
        has_qsa_indexer: bool,
        num_qsa_rings: usize,
        qsa_ring_slot_bytes: usize,
        has_ple: bool,
        ple_conv_slot_bytes: usize,
    ) -> Self {
        let qsa_num_layers = if has_qsa_indexer { num_qsa_rings } else { 0 };
        let qsa_rings_offset = gdn_bytes;
        let qsa_rings_bytes = qsa_num_layers.saturating_mul(qsa_ring_slot_bytes);
        let ple_conv_offset = qsa_rings_offset.saturating_add(qsa_rings_bytes);
        let ple_conv_bytes = if has_ple { ple_conv_slot_bytes } else { 0 };
        let ple_ngram_offset = ple_conv_offset.saturating_add(ple_conv_bytes);
        let ple_ngram_bytes = if has_ple { PLE_NGRAM_SLOT_BYTES } else { 0 };
        let total_bytes = ple_ngram_offset.saturating_add(ple_ngram_bytes);
        Self {
            gdn_bytes,
            qsa_rings_offset,
            qsa_rings_bytes,
            qsa_num_layers,
            qsa_ring_slot_bytes,
            ple_conv_offset,
            ple_conv_bytes,
            ple_ngram_offset,
            ple_ngram_bytes,
            total_bytes,
        }
    }
}

/// Contiguous L2 CPU HiCache host-buffer byte layout for one Qwen4-MoE KV block:
/// `[kv_arena | qsa_k_idx_caches (if has_qsa_indexer)]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Qwen4KvBlockHostLayout {
    pub(super) kv_arena_bytes: usize,
    pub(super) qsa_idx_offset: usize,
    pub(super) qsa_idx_num_layers: usize,
    pub(super) qsa_idx_block_bytes: usize,
    pub(super) qsa_idx_bytes: usize,
    pub(super) total_bytes: usize,
}

impl Qwen4KvBlockHostLayout {
    #[inline]
    pub(super) fn new(
        kv_arena_bytes: usize,
        has_qsa_indexer: bool,
        num_qsa_idx_layers: usize,
        qsa_page_size_idx: usize,
        qsa_indexer_dim: usize,
    ) -> Self {
        let qsa_idx_num_layers = if has_qsa_indexer {
            num_qsa_idx_layers
        } else {
            0
        };
        let qsa_idx_block_bytes = if qsa_idx_num_layers > 0 {
            qsa_page_size_idx
                .saturating_mul(qsa_indexer_dim)
                .saturating_mul(2)
        } else {
            0
        };
        let qsa_idx_offset = kv_arena_bytes;
        let qsa_idx_bytes = qsa_idx_num_layers.saturating_mul(qsa_idx_block_bytes);
        let total_bytes = qsa_idx_offset.saturating_add(qsa_idx_bytes);
        Self {
            kv_arena_bytes,
            qsa_idx_offset,
            qsa_idx_num_layers,
            qsa_idx_block_bytes,
            qsa_idx_bytes,
            total_bytes,
        }
    }
}

#[inline]
fn encode_ngram_ctx(ctx: [i64; 2]) -> [u8; PLE_NGRAM_SLOT_BYTES] {
    let mut out = [0u8; PLE_NGRAM_SLOT_BYTES];
    out[..8].copy_from_slice(&ctx[0].to_le_bytes());
    out[8..16].copy_from_slice(&ctx[1].to_le_bytes());
    out
}

#[inline]
fn decode_ngram_ctx(bytes: &[u8]) -> Result<[i64; 2]> {
    if bytes.len() < PLE_NGRAM_SLOT_BYTES {
        bail!(
            "Qwen4 PLE ngram_ctx host buffer too short: {} < {}",
            bytes.len(),
            PLE_NGRAM_SLOT_BYTES
        );
    }
    let c0 = i64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]);
    let c1 = i64::from_le_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]);
    Ok([c0, c1])
}

#[inline]
fn write_ngram_ctx_to_host(dst_host_buf: HostMutPtr, byte_offset: usize, ctx: [i64; 2]) {
    let encoded = encode_ngram_ctx(ctx);
    dst_host_buf.byte_add(byte_offset).copy_from_slice(&encoded);
}

#[inline]
fn read_ngram_ctx_from_host(src_host_buf: HostPtr, byte_offset: usize) -> Result<[i64; 2]> {
    let raw = src_host_buf
        .byte_add(byte_offset)
        .read_slice::<u8>(PLE_NGRAM_SLOT_BYTES);
    decode_ngram_ctx(raw)
}

impl Qwen4MoeRank {
    #[inline]
    pub(super) fn recurrent_host_layout(&self) -> Qwen4RecurrentHostLayout {
        let sh = &self.shared;
        let (has_ple, ple_conv_slot_bytes) = match sh.ple.as_deref() {
            Some(ple) => (true, ple.conv_slot_bytes),
            None => (false, 0),
        };
        let mut layout = Qwen4RecurrentHostLayout::new(
            sh.gdn_pool.host_bytes_per_slot(),
            sh.has_qsa_indexer,
            sh.qsa_raw_k_rings.len(),
            sh.qsa_ring_slot_bytes,
            has_ple,
            ple_conv_slot_bytes,
        );
        layout.total_bytes += self.draft_snapshot_bytes();
        layout
    }

    #[inline]
    pub(super) fn kv_block_host_layout(&self) -> Qwen4KvBlockHostLayout {
        let sh = &self.shared;
        Qwen4KvBlockHostLayout::new(
            sh.kv_arena.host_bytes_per_block(),
            sh.has_qsa_indexer,
            sh.k_idx_caches.len(),
            sh.qsa_page_size_idx.max(0) as usize,
            sh.qsa_indexer_dim.max(0) as usize,
        )
    }

    #[inline]
    pub(super) fn kv_host_bytes_per_block_impl(&self) -> usize {
        self.kv_block_host_layout().total_bytes
    }

    fn validate_kv_block_qsa(
        &self,
        op_name: &str,
        block_id: usize,
        layout: &Qwen4KvBlockHostLayout,
    ) -> Result<()> {
        let sh = &self.shared;
        if block_id >= sh.kv_arena.usable_blocks {
            bail!(
                "Qwen4MoeRank::{op_name}: block_id {block_id} >= usable_blocks {}",
                sh.kv_arena.usable_blocks
            );
        }
        let idx_end = (block_id + 1).saturating_mul(layout.qsa_idx_block_bytes);
        for (li, k_idx) in sh
            .k_idx_caches
            .iter()
            .take(layout.qsa_idx_num_layers)
            .enumerate()
        {
            if idx_end > k_idx.len() {
                bail!(
                    "Qwen4MoeRank::{op_name}: k_idx_caches[{li}] len {} < required {idx_end}",
                    k_idx.len()
                );
            }
        }
        Ok(())
    }

    pub(super) fn evict_kv_block_to_host_async_impl(
        &self,
        block_id: usize,
        dst_host_buf: HostMutPtr,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        let sh = &self.shared;
        let layout = self.kv_block_host_layout();
        if layout.qsa_idx_bytes == 0 {
            return sh.kv_arena.evict_block_to_host_async(
                block_id,
                dst_host_buf,
                dma_stream,
                done_event,
            );
        }
        self.validate_kv_block_qsa("evict_kv_block_to_host_async", block_id, &layout)?;
        if dst_host_buf.is_null() {
            bail!("Qwen4MoeRank::evict_kv_block_to_host_async: dst_host_buf is null");
        }

        let mut copied_kv = 0usize;
        if let Some(phys_block) = sh.kv_arena.virtual_to_phys_block(block_id) {
            let data_off = phys_block * sh.kv_arena.data_bytes_per_block;
            let scale_off = phys_block * sh.kv_arena.scale_bytes_per_block;
            for layer in &sh.kv_arena.layers {
                ops_mem::memcpy_d2h_host_async(
                    dst_host_buf.byte_add(copied_kv),
                    DevicePtr::from_buf_offset(&layer.k_cache, data_off),
                    sh.kv_arena.data_bytes_per_block,
                    dma_stream,
                )?;
                copied_kv += sh.kv_arena.data_bytes_per_block;
                ops_mem::memcpy_d2h_host_async(
                    dst_host_buf.byte_add(copied_kv),
                    DevicePtr::from_buf_offset(&layer.v_cache, data_off),
                    sh.kv_arena.data_bytes_per_block,
                    dma_stream,
                )?;
                copied_kv += sh.kv_arena.data_bytes_per_block;
                if sh.kv_arena.scale_bytes_per_block > 0 {
                    for scale_buf in [&layer.k_scales, &layer.v_scales].into_iter().flatten() {
                        ops_mem::memcpy_d2h_host_async(
                            dst_host_buf.byte_add(copied_kv),
                            DevicePtr::from_buf_offset(scale_buf, scale_off),
                            sh.kv_arena.scale_bytes_per_block,
                            dma_stream,
                        )?;
                        copied_kv += sh.kv_arena.scale_bytes_per_block;
                    }
                }
            }
            if copied_kv != layout.kv_arena_bytes {
                bail!(
                    "Qwen4MoeRank::evict_kv_block_to_host_async: KV bytes mismatch \
                     ({copied_kv} != {})",
                    layout.kv_arena_bytes
                );
            }
        }

        let idx_dev_off = block_id * layout.qsa_idx_block_bytes;
        for (li, k_idx) in sh
            .k_idx_caches
            .iter()
            .take(layout.qsa_idx_num_layers)
            .enumerate()
        {
            let host_off = layout.qsa_idx_offset + li * layout.qsa_idx_block_bytes;
            ops_mem::memcpy_d2h_host_async(
                dst_host_buf.byte_add(host_off),
                DevicePtr::from_buf_offset(k_idx, idx_dev_off),
                layout.qsa_idx_block_bytes,
                dma_stream,
            )?;
        }
        ops_mem::event_record(done_event, dma_stream)?;
        Ok(copied_kv + layout.qsa_idx_bytes)
    }

    pub(super) fn prefetch_kv_block_from_host_async_impl(
        &self,
        src_host_buf: HostPtr,
        block_id: usize,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        let sh = &self.shared;
        let layout = self.kv_block_host_layout();
        if layout.qsa_idx_bytes == 0 {
            return sh.kv_arena.prefetch_block_from_host_async(
                src_host_buf,
                block_id,
                dma_stream,
                done_event,
            );
        }
        self.validate_kv_block_qsa("prefetch_kv_block_from_host_async", block_id, &layout)?;
        if src_host_buf.is_null() {
            bail!("Qwen4MoeRank::prefetch_kv_block_from_host_async: src_host_buf is null");
        }

        let mut copied_kv = 0usize;
        if let Some(phys_block) = sh.kv_arena.virtual_to_phys_block(block_id) {
            let data_off = phys_block * sh.kv_arena.data_bytes_per_block;
            let scale_off = phys_block * sh.kv_arena.scale_bytes_per_block;
            for layer in &sh.kv_arena.layers {
                ops_mem::memcpy_h2d_host_async(
                    DeviceMutPtr::from_buf_offset(&layer.k_cache, data_off),
                    src_host_buf.byte_add(copied_kv),
                    sh.kv_arena.data_bytes_per_block,
                    dma_stream,
                )?;
                copied_kv += sh.kv_arena.data_bytes_per_block;
                ops_mem::memcpy_h2d_host_async(
                    DeviceMutPtr::from_buf_offset(&layer.v_cache, data_off),
                    src_host_buf.byte_add(copied_kv),
                    sh.kv_arena.data_bytes_per_block,
                    dma_stream,
                )?;
                copied_kv += sh.kv_arena.data_bytes_per_block;
                if sh.kv_arena.scale_bytes_per_block > 0 {
                    for scale_buf in [&layer.k_scales, &layer.v_scales].into_iter().flatten() {
                        ops_mem::memcpy_h2d_host_async(
                            DeviceMutPtr::from_buf_offset(scale_buf, scale_off),
                            src_host_buf.byte_add(copied_kv),
                            sh.kv_arena.scale_bytes_per_block,
                            dma_stream,
                        )?;
                        copied_kv += sh.kv_arena.scale_bytes_per_block;
                    }
                }
            }
            if copied_kv != layout.kv_arena_bytes {
                bail!(
                    "Qwen4MoeRank::prefetch_kv_block_from_host_async: KV bytes mismatch \
                     ({copied_kv} != {})",
                    layout.kv_arena_bytes
                );
            }
        }

        let idx_dev_off = block_id * layout.qsa_idx_block_bytes;
        for (li, k_idx) in sh
            .k_idx_caches
            .iter()
            .take(layout.qsa_idx_num_layers)
            .enumerate()
        {
            let host_off = layout.qsa_idx_offset + li * layout.qsa_idx_block_bytes;
            ops_mem::memcpy_h2d_host_async(
                DeviceMutPtr::from_buf_offset(k_idx, idx_dev_off),
                src_host_buf.byte_add(host_off),
                layout.qsa_idx_block_bytes,
                dma_stream,
            )?;
        }
        ops_mem::event_record(done_event, dma_stream)?;
        Ok(copied_kv + layout.qsa_idx_bytes)
    }

    #[inline]
    pub(super) fn gdn_host_bytes_per_slot_impl(&self) -> usize {
        self.recurrent_host_layout().total_bytes
    }

    fn validate_recurrent_slot(
        &self,
        op_name: &str,
        slot: usize,
        layout: &Qwen4RecurrentHostLayout,
    ) -> Result<Option<usize>> {
        let sh = &self.shared;
        if slot >= sh.gdn_pool.total_slots {
            bail!(
                "Qwen4MoeRank::{op_name}: slot {slot} >= total_slots {}",
                sh.gdn_pool.total_slots
            );
        }
        let slot_i32 = i32::try_from(slot)
            .map_err(|_| anyhow::anyhow!("Qwen4MoeRank::{op_name}: slot {slot} overflows i32"))?;

        let phys_opt = if layout.gdn_bytes > 0 {
            let phys = sh.gdn_pool.translate_slot(slot_i32);
            if phys < 0 || (phys as usize) >= sh.gdn_pool.phys_total_slots {
                bail!(
                    "Qwen4MoeRank::{op_name}: slot {slot} (phys {phys}) >= phys_total_slots {}",
                    sh.gdn_pool.phys_total_slots
                );
            }
            let phys_u = phys as usize;
            let conv_end = (phys_u + 1).saturating_mul(sh.gdn_pool.conv_slot_bytes);
            let ssm_end = (phys_u + 1).saturating_mul(sh.gdn_pool.ssm_slot_bytes);
            for (li, gl) in sh.gdn_pool.layers.iter().enumerate() {
                if conv_end > gl.conv_state.len() || ssm_end > gl.ssm_state.len() {
                    bail!(
                        "Qwen4MoeRank::{op_name}: GDN layer {li} buffer too small \
                         for phys slot {phys_u}"
                    );
                }
            }
            Some(phys_u)
        } else {
            None
        };

        if layout.qsa_rings_bytes > 0 {
            let ring_end = (slot + 1).saturating_mul(layout.qsa_ring_slot_bytes);
            for (li, ring) in sh
                .qsa_raw_k_rings
                .iter()
                .take(layout.qsa_num_layers)
                .enumerate()
            {
                if ring_end > ring.len() {
                    bail!(
                        "Qwen4MoeRank::{op_name}: qsa_raw_k_rings[{li}] len {} < {ring_end}",
                        ring.len()
                    );
                }
            }
        }

        if let Some(ple) = sh.ple.as_deref() {
            let conv_end = (slot + 1).saturating_mul(layout.ple_conv_bytes);
            if conv_end > ple.conv_state.len() {
                bail!(
                    "Qwen4MoeRank::{op_name}: ple.conv_state len {} < required {conv_end}",
                    ple.conv_state.len()
                );
            }
            if slot >= ple.ngram_ctx.len() {
                bail!(
                    "Qwen4MoeRank::{op_name}: slot {slot} >= ple.ngram_ctx.len() {}",
                    ple.ngram_ctx.len()
                );
            }
        }

        Ok(phys_opt)
    }

    pub(super) fn evict_gdn_slot_to_host_async_impl(
        &self,
        slot: usize,
        dst_host_buf: HostMutPtr,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        let sh = &self.shared;
        let layout = self.recurrent_host_layout();
        let phys_opt =
            self.validate_recurrent_slot("evict_gdn_slot_to_host_async", slot, &layout)?;
        if layout.total_bytes == 0 {
            ops_mem::event_record(done_event, dma_stream)?;
            return Ok(0);
        }
        if dst_host_buf.is_null() {
            bail!("Qwen4MoeRank::evict_gdn_slot_to_host_async: dst_host_buf is null");
        }

        let mut gdn_off = 0usize;
        if let Some(phys_u) = phys_opt {
            let conv_off = phys_u * sh.gdn_pool.conv_slot_bytes;
            let ssm_off = phys_u * sh.gdn_pool.ssm_slot_bytes;
            for gl in &sh.gdn_pool.layers {
                ops_mem::memcpy_d2h_host_async(
                    dst_host_buf.byte_add(gdn_off),
                    DevicePtr::from_buf_offset(&gl.conv_state, conv_off),
                    sh.gdn_pool.conv_slot_bytes,
                    dma_stream,
                )?;
                gdn_off += sh.gdn_pool.conv_slot_bytes;
                ops_mem::memcpy_d2h_host_async(
                    dst_host_buf.byte_add(gdn_off),
                    DevicePtr::from_buf_offset(&gl.ssm_state, ssm_off),
                    sh.gdn_pool.ssm_slot_bytes,
                    dma_stream,
                )?;
                gdn_off += sh.gdn_pool.ssm_slot_bytes;
            }
        }
        if gdn_off != layout.gdn_bytes {
            bail!(
                "Qwen4MoeRank::evict_gdn_slot_to_host_async: GDN byte mismatch ({gdn_off} != {})",
                layout.gdn_bytes
            );
        }

        if layout.qsa_rings_bytes > 0 {
            let ring_off = slot * layout.qsa_ring_slot_bytes;
            for (li, ring) in sh
                .qsa_raw_k_rings
                .iter()
                .take(layout.qsa_num_layers)
                .enumerate()
            {
                let host_off = layout.qsa_rings_offset + li * layout.qsa_ring_slot_bytes;
                ops_mem::memcpy_d2h_host_async(
                    dst_host_buf.byte_add(host_off),
                    DevicePtr::from_buf_offset(ring, ring_off),
                    layout.qsa_ring_slot_bytes,
                    dma_stream,
                )?;
            }
        }

        if let Some(ple) = sh.ple.as_deref() {
            let conv_off = slot * layout.ple_conv_bytes;
            ops_mem::memcpy_d2h_host_async(
                dst_host_buf.byte_add(layout.ple_conv_offset),
                DevicePtr::from_buf_offset(&ple.conv_state, conv_off),
                layout.ple_conv_bytes,
                dma_stream,
            )?;
            if slot >= ple.ngram_ctx.len() {
                bail!(
                    "Qwen4MoeRank::evict_gdn_slot_to_host_async: slot {slot} >= ngram_ctx len {}",
                    ple.ngram_ctx.len()
                );
            }
            debug_assert_eq!(layout.ple_ngram_bytes, PLE_NGRAM_SLOT_BYTES);
            write_ngram_ctx_to_host(
                dst_host_buf,
                layout.ple_ngram_offset,
                ple.ctx_at(slot as i32),
            );
        }

        self.draft_host_copy(
            slot,
            layout.total_bytes,
            Some(dst_host_buf),
            None,
            dma_stream,
        )?;
        ops_mem::event_record(done_event, dma_stream)?;
        Ok(layout.total_bytes)
    }

    pub(super) fn prefetch_gdn_slot_from_host_async_impl(
        &self,
        src_host_buf: HostPtr,
        slot: usize,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        let sh = &self.shared;
        let layout = self.recurrent_host_layout();
        let phys_opt =
            self.validate_recurrent_slot("prefetch_gdn_slot_from_host_async", slot, &layout)?;
        if layout.total_bytes == 0 {
            ops_mem::event_record(done_event, dma_stream)?;
            return Ok(0);
        }
        if src_host_buf.is_null() {
            bail!("Qwen4MoeRank::prefetch_gdn_slot_from_host_async: src_host_buf is null");
        }

        let mut gdn_off = 0usize;
        if let Some(phys_u) = phys_opt {
            let conv_off = phys_u * sh.gdn_pool.conv_slot_bytes;
            let ssm_off = phys_u * sh.gdn_pool.ssm_slot_bytes;
            for gl in &sh.gdn_pool.layers {
                ops_mem::memcpy_h2d_host_async(
                    DeviceMutPtr::from_buf_offset(&gl.conv_state, conv_off),
                    src_host_buf.byte_add(gdn_off),
                    sh.gdn_pool.conv_slot_bytes,
                    dma_stream,
                )?;
                gdn_off += sh.gdn_pool.conv_slot_bytes;
                ops_mem::memcpy_h2d_host_async(
                    DeviceMutPtr::from_buf_offset(&gl.ssm_state, ssm_off),
                    src_host_buf.byte_add(gdn_off),
                    sh.gdn_pool.ssm_slot_bytes,
                    dma_stream,
                )?;
                gdn_off += sh.gdn_pool.ssm_slot_bytes;
            }
        }
        if gdn_off != layout.gdn_bytes {
            bail!(
                "Qwen4MoeRank::prefetch_gdn_slot_from_host_async: GDN byte mismatch \
                 ({gdn_off} != {})",
                layout.gdn_bytes
            );
        }

        if layout.qsa_rings_bytes > 0 {
            let ring_off = slot * layout.qsa_ring_slot_bytes;
            for (li, ring) in sh
                .qsa_raw_k_rings
                .iter()
                .take(layout.qsa_num_layers)
                .enumerate()
            {
                let host_off = layout.qsa_rings_offset + li * layout.qsa_ring_slot_bytes;
                ops_mem::memcpy_h2d_host_async(
                    DeviceMutPtr::from_buf_offset(ring, ring_off),
                    src_host_buf.byte_add(host_off),
                    layout.qsa_ring_slot_bytes,
                    dma_stream,
                )?;
            }
        }

        if let Some(ple) = sh.ple.as_deref() {
            let conv_off = slot * layout.ple_conv_bytes;
            ops_mem::memcpy_h2d_host_async(
                DeviceMutPtr::from_buf_offset(&ple.conv_state, conv_off),
                src_host_buf.byte_add(layout.ple_conv_offset),
                layout.ple_conv_bytes,
                dma_stream,
            )?;
            if layout.ple_ngram_bytes != PLE_NGRAM_SLOT_BYTES {
                bail!(
                    "Qwen4MoeRank::prefetch_gdn_slot_from_host_async: PLE ngram byte mismatch \
                     ({} != {PLE_NGRAM_SLOT_BYTES})",
                    layout.ple_ngram_bytes
                );
            }
            let restored_ctx = read_ngram_ctx_from_host(src_host_buf, layout.ple_ngram_offset)?;
            if slot >= ple.ngram_ctx.len() {
                bail!(
                    "Qwen4MoeRank::prefetch_gdn_slot: slot {slot} >= ngram_ctx len {}",
                    ple.ngram_ctx.len()
                );
            }
            ple.set_ctx(slot as i32, restored_ctx);
        }

        self.draft_host_copy(
            slot,
            layout.total_bytes,
            None,
            Some(src_host_buf),
            dma_stream,
        )?;
        ops_mem::event_record(done_event, dma_stream)?;
        Ok(layout.total_bytes)
    }
}

#[cfg(test)]
#[path = "hicache_tests.rs"]
mod tests;
