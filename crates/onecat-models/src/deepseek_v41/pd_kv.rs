// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Zero-Unsafe DeepSeek-V4.1 PD KV & Slot State Transfer View.
//
// Exposes immutable GPU buffer pointers (`DeviceMutPtr`, `Copy + Send + Sync`) for a stage rank's
// persistent INT8 DCP-sharded KV caches, 144-token FP16 Sliding Window Rings, C2 partial states,
// and Stage-3 DSpark-5 draft context rings so a dedicated `pd_xfer_stream` can gather/scatter and
// transfer delta KV over IB NCCL concurrently with ongoing Decode CUDA-Graph execution on
// `compute_stream` with ZERO `unsafe` and ZERO data races.

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::mla as ops_mla;
use onecat_ops::{DeviceMutPtr, DevicePtr, OnecatKvBlockTransferDesc, OnecatStream};

use super::DeepseekV41Rank;
use super::types::{DSPARK_RING_LEN, DSV41_WIN_RING_LEN};

/// Byte-stride descriptors for one DCP-sharded compressed INT8 MLA KV + Indexer-K cache group.
#[derive(Debug, Clone, Copy)]
pub struct PdCompCacheView {
    pub comp_kv_i8: DeviceMutPtr,
    pub comp_kv_scales: DeviceMutPtr,
    pub k_idx_i8: DeviceMutPtr,
    pub k_idx_scales: DeviceMutPtr,
    pub ratio: i32,
    pub comp_bs: usize,
}

impl PdCompCacheView {
    #[inline]
    pub const fn bytes_kv(&self) -> usize {
        self.comp_bs * 512
    }

    #[inline]
    pub const fn bytes_kv_scales(&self) -> usize {
        self.comp_bs * 8 * 4
    }

    #[inline]
    pub const fn bytes_idx_k(&self) -> usize {
        self.comp_bs * 128
    }

    #[inline]
    pub const fn bytes_idx_scales(&self) -> usize {
        self.comp_bs * 2 * 4
    }

    /// Total contiguous bytes per physical block across all 4 buffers (`comp_bs * 680`).
    #[inline]
    pub const fn bytes_per_phys_block(&self) -> usize {
        self.bytes_kv() + self.bytes_kv_scales() + self.bytes_idx_k() + self.bytes_idx_scales()
    }
}

/// Complete persistent KV + per-slot recurrent state view for one PP stage rank.
#[derive(Debug, Clone)]
pub struct PdStageKvView {
    pub rank: usize,
    pub tp_size: usize,
    pub dcp_size: usize,
    pub dcp_rank: usize,
    pub pp_stage: usize,
    pub pp_size: usize,
    pub block_size: i32,
    pub total_state_slots: usize,
    pub comp_caches: Vec<PdCompCacheView>,
    pub win_ring_caches: Vec<DeviceMutPtr>,
    pub c2_partial_states: Vec<DeviceMutPtr>,
    pub dspark_ctx_rings: Vec<DeviceMutPtr>,
}

impl PdStageKvView {
    /// Bytes per physical block owned by this rank across all compressed KV cache groups.
    #[inline]
    pub fn bytes_per_phys_block(&self) -> usize {
        self.comp_caches
            .iter()
            .map(PdCompCacheView::bytes_per_phys_block)
            .sum()
    }

    /// Exact contiguous bytes for one active sequence's per-slot states on this stage
    /// (`win_ring_caches` + `c2_partial_states` + optional Stage-3 `dspark.ctx_rings`).
    #[inline]
    pub fn slot_state_bytes(&self, include_dspark: bool) -> usize {
        let win_bytes = self.win_ring_caches.len() * (DSV41_WIN_RING_LEN as usize) * 512 * 2;
        let c2_bytes = self.c2_partial_states.len() * 2 * 512 * 4;
        let dspark_bytes = if include_dspark {
            self.dspark_ctx_rings.len() * (DSPARK_RING_LEN as usize) * 512 * 2
        } else {
            0
        };
        win_bytes + c2_bytes + dspark_bytes
    }

    /// Filters a virtual block list `vblocks` to the local physical block IDs owned by `self.dcp_rank`.
    pub fn filter_owned_phys_blocks(&self, vblocks: &[i32]) -> Vec<i32> {
        let dcp = self.dcp_size.max(1);
        let mut out = Vec::with_capacity(vblocks.len().div_ceil(dcp));
        for &vb in vblocks {
            if vb >= 0 && ((vb as usize) % dcp) == self.dcp_rank {
                out.push((vb as usize / dcp) as i32);
            }
        }
        out
    }

    /// Gathers (`is_scatter == false`) or scatters (`is_scatter == true`) `num_blocks` local
    /// physical KV blocks between this stage rank's paged caches and a contiguous `linear_buf`.
    /// Returns exact bytes transferred in `linear_buf`.
    pub fn transfer_kv_blocks_chunk(
        &self,
        d_phys_blocks: DevicePtr,
        num_blocks: usize,
        linear_buf: DeviceMutPtr,
        linear_cap: usize,
        is_scatter: bool,
        stream: OnecatStream,
    ) -> Result<usize> {
        if num_blocks == 0 || self.comp_caches.is_empty() {
            return Ok(0);
        }
        let need = num_blocks.saturating_mul(self.bytes_per_phys_block());
        if need > linear_cap {
            bail!("PdStageKvView linear staging buffer too small: need {need}B, cap {linear_cap}B");
        }
        let is_sc = i32::from(is_scatter);
        let mut off = 0usize;
        for c in &self.comp_caches {
            for (cache_ptr, bpb) in [
                (c.comp_kv_i8, c.bytes_kv()),
                (c.comp_kv_scales, c.bytes_kv_scales()),
                (c.k_idx_i8, c.bytes_idx_k()),
                (c.k_idx_scales, c.bytes_idx_scales()),
            ] {
                ops_mla::kv_block_transfer_bytes(
                    &OnecatKvBlockTransferDesc {
                        cache_bytes: cache_ptr.as_mut_ptr(),
                        linear_bytes: linear_buf.byte_add(off).as_mut_ptr(),
                        phys_blocks: d_phys_blocks.as_typed_ptr::<i32>(),
                        num_blocks: num_blocks as i32,
                        bytes_per_block: bpb as i32,
                        is_scatter: is_sc,
                    },
                    stream,
                )?;
                off += num_blocks * bpb;
            }
        }
        Ok(off)
    }

    /// Packs (`is_unpack == false`) or unpacks (`is_unpack == true`) one sequence's per-slot
    /// sliding-window rings, C2 partial compressor states, and optional DSpark-5 draft context
    /// rings between paged slot buffers and `linear_buf`. Returns exact bytes packed/unpacked.
    pub fn transfer_slot_state(
        &self,
        slot: i32,
        include_dspark: bool,
        linear_buf: DeviceMutPtr,
        linear_cap: usize,
        is_unpack: bool,
        stream: OnecatStream,
    ) -> Result<usize> {
        if slot < 0 || (slot as usize) >= self.total_state_slots {
            bail!(
                "PdStageKvView invalid state slot {slot} (total_state_slots={})",
                self.total_state_slots
            );
        }
        let need = self.slot_state_bytes(include_dspark);
        if need > linear_cap {
            bail!("PdStageKvView slot staging buffer too small: need {need}B, cap {linear_cap}B");
        }
        let su = slot as usize;
        let win_bytes = (DSV41_WIN_RING_LEN as usize) * 512 * 2;
        let c2_bytes = 2 * 512 * 4;
        let dspark_bytes = (DSPARK_RING_LEN as usize) * 512 * 2;
        let mut off = 0usize;

        let copy_one =
            |paged_base: DeviceMutPtr, slot_bytes: usize, off: &mut usize| -> Result<()> {
                let paged_slot = paged_base.byte_add(su * slot_bytes);
                let lin_slice = linear_buf.byte_add(*off);
                if is_unpack {
                    ops_mem::memcpy_d2d_async(
                        paged_slot,
                        DevicePtr::from_raw_u64(lin_slice.as_u64()),
                        slot_bytes,
                        stream,
                    )?;
                } else {
                    ops_mem::memcpy_d2d_async(
                        lin_slice,
                        DevicePtr::from_raw_u64(paged_slot.as_u64()),
                        slot_bytes,
                        stream,
                    )?;
                }
                *off += slot_bytes;
                Ok(())
            };

        for &ring in &self.win_ring_caches {
            copy_one(ring, win_bytes, &mut off)?;
        }
        for &c2 in &self.c2_partial_states {
            copy_one(c2, c2_bytes, &mut off)?;
        }
        if include_dspark {
            for &dr in &self.dspark_ctx_rings {
                copy_one(dr, dspark_bytes, &mut off)?;
            }
        }
        Ok(off)
    }
}

impl DeepseekV41Rank {
    /// Returns a zero-`unsafe` immutable GPU pointer view of this stage rank's persistent KV
    /// caches and per-slot states for background `pd_xfer_stream` IB RDMA transfers.
    pub fn pd_stage_kv_view(&self) -> PdStageKvView {
        let comp_caches: Vec<PdCompCacheView> = self
            .comp_cache_ratios
            .iter()
            .enumerate()
            .map(|(i, &ratio)| PdCompCacheView {
                comp_kv_i8: DeviceMutPtr::from_buf(&self.comp_kv_i8[i]),
                comp_kv_scales: DeviceMutPtr::from_buf(&self.comp_kv_scales[i]),
                k_idx_i8: DeviceMutPtr::from_buf(&self.k_idx_i8[i]),
                k_idx_scales: DeviceMutPtr::from_buf(&self.k_idx_scales[i]),
                ratio,
                comp_bs: (self.block_size / ratio.max(1)) as usize,
            })
            .collect();
        let win_ring_caches = self
            .win_ring_caches
            .iter()
            .map(DeviceMutPtr::from_buf)
            .collect();
        let c2_partial_states = self
            .c2_partial_states
            .iter()
            .map(DeviceMutPtr::from_buf)
            .collect();
        let dspark_ctx_rings = self
            .dspark
            .as_ref()
            .map(|ds| ds.ctx_rings.iter().map(DeviceMutPtr::from_buf).collect())
            .unwrap_or_default();
        let total_state_slots = (self.prefix_slot_start as usize) + self.num_prefix_slots;
        PdStageKvView {
            rank: self.rank,
            tp_size: self.tp_size,
            dcp_size: self.dcp_size,
            dcp_rank: self.dcp_rank,
            pp_stage: self.pp_stage,
            pp_size: self.pp_size,
            block_size: self.block_size,
            total_state_slots,
            comp_caches,
            win_ring_caches,
            c2_partial_states,
            dspark_ctx_rings,
        }
    }
}
