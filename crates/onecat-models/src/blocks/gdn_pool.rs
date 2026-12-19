// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Shared Hybrid GDN State Pool (`HybridGdnPool`).
//
// Consolidates `qwen35_dense` and `qwen4_moe` recurrent state pools:
//   - Per-layer conv_state (FP16) & ssm_state (FP32) pools
//   - Physical/logical slot decoupling (`phys_usable_slots = max_batch + 4` while preserving
//     full scheduler-visible `usable_slots` for speculative candidates -> reclaims 2–14 GB/GPU)
//   - Reserved CUDA-Graph dummy slot & prefix-cache checkpoint save/restore
//   - 3-in-1 fused GDN speculative verify + deferred replay

use std::sync::{Mutex, MutexGuard};

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, Event, HostMutPtr, HostPtr, OnecatStream, PinnedBuf,
    Session,
};

#[path = "gdn_pool_replay.rs"]
mod gdn_pool_replay;
#[path = "gdn_slot_map.rs"]
mod gdn_slot_map;
pub use gdn_slot_map::{
    GDN_VERIFY_TMAX, GdnReplayTracker, GdnSlotMapper, compute_dynamic_prefix_gdn_slots,
    compute_dynamic_prefix_gdn_slots_with_kv_floor, compute_prefix_gdn_slots,
    verify_replay_dims_eligible,
};

/// Device buffers for one GDN linear-attention layer's recurrent state pool.
pub struct GdnLayerStorage {
    pub conv_state: DeviceBuffer,
    pub ssm_state: DeviceBuffer,
}

/// Optional 3-in-1 GDN speculative verify + deferred replay state.
pub struct GdnReplayState {
    pub enabled: bool,
    pub rbuf_nmax: usize,
    pub rbuf_layer_bytes: usize,
    pub chist_layer_bytes: usize,
    pub d_rbuf: Option<DeviceBuffer>,
    pub d_conv_hist: Option<DeviceBuffer>,
    /// Standalone contiguous `[replay_lens[0..nmax], rmap[0..nmax]]` for Qwen3.5 1-DMA upload.
    pub d_replay_meta: DeviceBuffer,
    pub h_replay_meta: Mutex<PinnedBuf<i32>>,
    pub tracker: Mutex<GdnReplayTracker>,
}

/// Geometry & budgeting parameters for allocating a `HybridGdnPool`.
#[derive(Debug, Clone, Copy)]
pub struct GdnPoolConfig {
    pub num_layers: usize,
    pub k_heads_local: i32,
    pub v_heads_local: i32,
    pub k_head_dim: i32,
    pub v_head_dim: i32,
    pub conv_kernel: i32,
    /// Scheduler-visible logical usable slots (includes speculative candidate headroom).
    pub usable_slots: usize,
    /// Physical GPU slots to allocate (`0` = same as `usable_slots`).
    pub phys_usable_slots: usize,
    pub enable_prefix_cache: bool,
    pub prefix_budget_bytes: usize,
}

/// Consolidated GDN recurrent state pool shared by `Qwen35DenseRank` and `Qwen4MoeRank`.
pub struct HybridGdnPool {
    pub k_heads_local: i32,
    pub v_heads_local: i32,
    pub k_head_dim: i32,
    pub v_head_dim: i32,
    pub conv_kernel: i32,
    pub qkv_dim_local: i32,
    pub v_dim_local: i32,
    pub conv_slot_bytes: usize,
    pub ssm_slot_bytes: usize,
    /// Scheduler-visible logical slot counts & logical dummy slot (also sizes tiny QSA/PLE rings).
    pub usable_slots: usize,
    pub prefix_slots: usize,
    pub total_slots: usize,
    pub dummy_slot: i32,
    /// Physical GPU slot counts & physical dummy slot backing `conv_state` and `ssm_state`.
    pub phys_usable_slots: usize,
    pub phys_total_slots: usize,
    pub phys_dummy_slot: i32,
    pub mapper: Mutex<GdnSlotMapper>,
    pub layers: Vec<GdnLayerStorage>,
    pub replay: Option<GdnReplayState>,
}

impl HybridGdnPool {
    pub fn alloc(sess: &Session, cfg: &GdnPoolConfig, stream: OnecatStream) -> Result<Self> {
        Self::alloc_with_conv_dim(sess, cfg, 0, stream)
    }

    /// Allocates a hybrid linear-attention state pool with an optional explicit `conv_dim_local`
    /// override (used by rank-R Householder GDP where `conv_dim = (1+R)*Hk*Dk + R*Hv*Dv`).
    pub fn alloc_with_conv_dim(
        sess: &Session,
        cfg: &GdnPoolConfig,
        conv_dim_override: i32,
        stream: OnecatStream,
    ) -> Result<Self> {
        let qkv_dim_local = if conv_dim_override > 0 {
            conv_dim_override
        } else {
            2 * cfg.k_heads_local * cfg.k_head_dim + cfg.v_heads_local * cfg.v_head_dim
        };
        let v_dim_local = cfg.v_heads_local * cfg.v_head_dim;
        let conv_slot_bytes =
            (qkv_dim_local as usize) * ((cfg.conv_kernel as usize).saturating_sub(1)) * 2;
        let ssm_slot_bytes = (cfg.v_heads_local as usize)
            * (cfg.k_head_dim as usize)
            * (cfg.v_head_dim as usize)
            * 4;
        let prefix_slots = compute_prefix_gdn_slots(
            cfg.enable_prefix_cache,
            cfg.num_layers,
            conv_slot_bytes,
            ssm_slot_bytes,
            cfg.prefix_budget_bytes,
        );
        let phys_usable_slots = if cfg.phys_usable_slots == 0 {
            cfg.usable_slots
        } else {
            cfg.phys_usable_slots.min(cfg.usable_slots)
        };
        let mapper = GdnSlotMapper::new(cfg.usable_slots, phys_usable_slots, prefix_slots);
        let dummy_slot = mapper.logical_dummy();
        let total_slots = mapper.logical_total();
        let phys_dummy_slot = mapper.phys_dummy();
        let phys_total_slots = mapper.phys_total();

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for _ in 0..cfg.num_layers {
            let conv_state = sess.alloc_zeroed(phys_total_slots * conv_slot_bytes, stream)?;
            let ssm_state = sess.alloc_zeroed(phys_total_slots * ssm_slot_bytes, stream)?;
            layers.push(GdnLayerStorage {
                conv_state,
                ssm_state,
            });
        }

        Ok(Self {
            k_heads_local: cfg.k_heads_local,
            v_heads_local: cfg.v_heads_local,
            k_head_dim: cfg.k_head_dim,
            v_head_dim: cfg.v_head_dim,
            conv_kernel: cfg.conv_kernel,
            qkv_dim_local,
            v_dim_local,
            conv_slot_bytes,
            ssm_slot_bytes,
            usable_slots: cfg.usable_slots,
            prefix_slots,
            total_slots,
            dummy_slot,
            phys_usable_slots,
            phys_total_slots,
            phys_dummy_slot,
            mapper: Mutex::new(mapper),
            layers,
            replay: None,
        })
    }

    #[inline]
    fn lock_mapper(&self) -> Result<MutexGuard<'_, GdnSlotMapper>> {
        self.mapper
            .lock()
            .map_err(|_| anyhow::anyhow!("HybridGdnPool mapper mutex poisoned"))
    }

    #[inline]
    fn lock_mapper_infallible(&self) -> MutexGuard<'_, GdnSlotMapper> {
        self.mapper.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[inline]
    fn lock_tracker(r: &GdnReplayState) -> Result<MutexGuard<'_, GdnReplayTracker>> {
        r.tracker
            .lock()
            .map_err(|_| anyhow::anyhow!("HybridGdnPool replay tracker mutex poisoned"))
    }

    #[inline]
    fn lock_tracker_infallible(r: &GdnReplayState) -> MutexGuard<'_, GdnReplayTracker> {
        r.tracker.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[inline]
    fn lock_replay_meta(r: &GdnReplayState) -> Result<MutexGuard<'_, PinnedBuf<i32>>> {
        r.h_replay_meta
            .lock()
            .map_err(|_| anyhow::anyhow!("HybridGdnPool replay meta mutex poisoned"))
    }

    #[inline]
    pub fn verify_replay_enabled(&self) -> bool {
        self.replay.as_ref().is_some_and(|r| r.enabled)
    }

    #[inline]
    pub fn rbuf_nmax(&self) -> usize {
        self.replay.as_ref().map_or(0, |r| r.rbuf_nmax)
    }

    /// Total physical GPU bytes occupied by all GDN `conv_state` + `ssm_state` buffers.
    #[inline]
    pub fn physical_vram_bytes(&self) -> usize {
        self.phys_total_slots
            .saturating_mul(self.host_bytes_per_slot())
    }

    /// Total contiguous host bytes required to serialize one GDN recurrent state slot
    /// (`conv_state` + `ssm_state` across all GDN layers) for L2 pinned CPU RAM HiCache DMA.
    #[inline]
    pub fn host_bytes_per_slot(&self) -> usize {
        self.layers
            .len()
            .saturating_mul(self.conv_slot_bytes.saturating_add(self.ssm_slot_bytes))
    }

    /// Asynchronously evicts one GDN recurrent state slot into a pinned host buffer on `dma_stream`.
    pub fn evict_slot_to_host_async(
        &self,
        slot: usize,
        dst_host_buf: HostMutPtr,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        let phys = self.translate_slot(slot as i32);
        if phys < 0 || (phys as usize) >= self.phys_total_slots {
            bail!(
                "HybridGdnPool::evict_slot_to_host_async: slot {slot} (phys {phys}) >= phys_total_slots {}",
                self.phys_total_slots
            );
        }
        if dst_host_buf.is_null() {
            bail!("HybridGdnPool::evict_slot_to_host_async: dst_host_buf is null");
        }
        let s = phys as usize;
        let conv_off = s * self.conv_slot_bytes;
        let ssm_off = s * self.ssm_slot_bytes;
        let mut host_off = 0usize;
        for gl in &self.layers {
            ops_mem::memcpy_d2h_host_async(
                dst_host_buf.byte_add(host_off),
                DevicePtr::from_buf_offset(&gl.conv_state, conv_off),
                self.conv_slot_bytes,
                dma_stream,
            )?;
            host_off += self.conv_slot_bytes;
            ops_mem::memcpy_d2h_host_async(
                dst_host_buf.byte_add(host_off),
                DevicePtr::from_buf_offset(&gl.ssm_state, ssm_off),
                self.ssm_slot_bytes,
                dma_stream,
            )?;
            host_off += self.ssm_slot_bytes;
        }
        ops_mem::event_record(done_event, dma_stream)?;
        Ok(host_off)
    }

    /// Asynchronously restores one GDN recurrent state slot from a pinned host buffer on `dma_stream`.
    pub fn prefetch_slot_from_host_async(
        &self,
        src_host_buf: HostPtr,
        slot: usize,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        let phys = self.translate_slot(slot as i32);
        if phys < 0 || (phys as usize) >= self.phys_total_slots {
            bail!(
                "HybridGdnPool::prefetch_slot_from_host_async: slot {slot} (phys {phys}) >= phys_total_slots {}",
                self.phys_total_slots
            );
        }
        if src_host_buf.is_null() {
            bail!("HybridGdnPool::prefetch_slot_from_host_async: src_host_buf is null");
        }
        let s = phys as usize;
        let conv_off = s * self.conv_slot_bytes;
        let ssm_off = s * self.ssm_slot_bytes;
        let mut host_off = 0usize;
        for gl in &self.layers {
            ops_mem::memcpy_h2d_host_async(
                DeviceMutPtr::from_buf_offset(&gl.conv_state, conv_off),
                src_host_buf.byte_add(host_off),
                self.conv_slot_bytes,
                dma_stream,
            )?;
            host_off += self.conv_slot_bytes;
            ops_mem::memcpy_h2d_host_async(
                DeviceMutPtr::from_buf_offset(&gl.ssm_state, ssm_off),
                src_host_buf.byte_add(host_off),
                self.ssm_slot_bytes,
                dma_stream,
            )?;
            host_off += self.ssm_slot_bytes;
        }
        ops_mem::event_record(done_event, dma_stream)?;
        Ok(host_off)
    }

    #[inline]
    pub fn translate_slot(&self, log_slot: i32) -> i32 {
        self.lock_mapper_infallible().translate(log_slot)
    }

    /// Thread-safe batch translation of logical slots to physical GPU slots under one lock.
    pub fn map_logical_slots_to_phys(&self, logical_slots: &[i32]) -> Result<Vec<i32>> {
        let mapper = self.lock_mapper()?;
        Ok(logical_slots.iter().map(|&s| mapper.translate(s)).collect())
    }

    /// Thread-safe release of physical slots owned by finished/cancelled/preempted logical slots.
    pub fn release_slots_shared(&self, slots: &[i32]) {
        if slots.is_empty() {
            return;
        }
        let mut mapper = self.lock_mapper_infallible();
        if !mapper.is_decoupled() {
            return;
        }
        let mut freed = Vec::with_capacity(slots.len());
        for &s in slots {
            if let Some(p) = mapper.release_logical(s) {
                freed.push(p);
            }
        }
        if let Some(ref r) = self.replay {
            Self::lock_tracker_infallible(r).clear_pending_for(&freed);
        }
    }

    /// Releases physical slots owned by finished/cancelled/preempted logical active slots.
    pub fn release_slots(&mut self, slots: &[i32]) {
        self.release_slots_shared(slots);
    }

    /// Thread-safe reclamation of an abandoned verify round (Main Path only; never call from lane).
    pub fn reclaim_abandoned_verify_round_shared(&self) {
        if let Some(ref r) = self.replay {
            let mut mapper = self.lock_mapper_infallible();
            Self::lock_tracker_infallible(r).reclaim_abandoned_verify_round(&mut mapper);
        }
    }

    /// The scheduler explicitly releases completed or cancelled rows. Neither an
    /// ordinary batch nor a verification batch enumerates all resident sequences.
    pub fn reclaim_abandoned_verify_round(&mut self) {
        self.reclaim_abandoned_verify_round_shared();
    }

    #[inline]
    pub fn layer_replay_ptrs(&self, layer_idx: usize) -> Result<(DeviceMutPtr, DeviceMutPtr)> {
        let r = self
            .replay
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("GDN verify replay state not initialized"))?;
        let rbuf = r
            .d_rbuf
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("GDN verify rbuf buffer missing"))?;
        let chist = r
            .d_conv_hist
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("GDN verify conv_hist buffer missing"))?;
        Ok((
            DeviceMutPtr::from_buf_offset(rbuf, layer_idx * r.rbuf_layer_bytes),
            DeviceMutPtr::from_buf_offset(chist, layer_idx * r.chist_layer_bytes),
        ))
    }

    /// Thread-safe acquire + async zero of GDN slots (safe for Prefill Lane; never reclaims verify).
    pub fn zero_logical_slots_async(
        &self,
        logical_slots: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        if logical_slots.is_empty() || self.layers.is_empty() {
            return Ok(());
        }
        let mut acquired = Vec::with_capacity(logical_slots.len());
        {
            let mut mapper = self.lock_mapper()?;
            let mut tracker = match self.replay.as_ref() {
                Some(r) => Some(Self::lock_tracker(r)?),
                None => None,
            };
            for &log_slot in logical_slots {
                let phys = mapper.acquire_or_reset(log_slot);
                if phys < 0 || (phys as usize) >= self.phys_total_slots {
                    continue;
                }
                if let Some(ref mut t) = tracker {
                    t.clear_phys_pending(phys);
                }
                acquired.push(phys as usize);
            }
        }
        for s in acquired {
            let conv_off = s * self.conv_slot_bytes;
            let ssm_off = s * self.ssm_slot_bytes;
            for gl in &self.layers {
                ops_mem::memset_async(
                    DeviceMutPtr::from_buf_offset(&gl.conv_state, conv_off),
                    0,
                    self.conv_slot_bytes,
                    stream,
                )?;
                ops_mem::memset_async(
                    DeviceMutPtr::from_buf_offset(&gl.ssm_state, ssm_off),
                    0,
                    self.ssm_slot_bytes,
                    stream,
                )?;
            }
        }
        Ok(())
    }

    /// Main-path thread-safe zero: reclaims abandoned verify rounds, then acquires & zeroes slots.
    pub fn zero_slots_shared(&self, log_slots: &[i32], stream: OnecatStream) -> Result<()> {
        if !log_slots.is_empty() && !self.layers.is_empty() {
            self.reclaim_abandoned_verify_round_shared();
        }
        self.zero_logical_slots_async(log_slots, stream)
    }

    /// Acquires (if decoupled) and zeroes GDN `conv_state` + `ssm_state` for newly allocated slots.
    pub fn zero_slots(&mut self, log_slots: &[i32], stream: OnecatStream) -> Result<()> {
        self.zero_slots_shared(log_slots, stream)
    }

    fn copy_slot_d2d(&self, src_s: usize, dst_s: usize, stream: OnecatStream) -> Result<()> {
        for gl in &self.layers {
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(&gl.conv_state, dst_s * self.conv_slot_bytes),
                DevicePtr::from_buf_offset(&gl.conv_state, src_s * self.conv_slot_bytes),
                self.conv_slot_bytes,
                stream,
            )?;
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(&gl.ssm_state, dst_s * self.ssm_slot_bytes),
                DevicePtr::from_buf_offset(&gl.ssm_state, src_s * self.ssm_slot_bytes),
                self.ssm_slot_bytes,
                stream,
            )?;
        }
        Ok(())
    }

    /// Thread-safe prefix-snapshot restore `(src_prefix, dst_active_log)` via async D2D copies.
    /// Safe for concurrent Prefill Lane use (does not reclaim Main Path's verify round).
    pub fn restore_prefix_states_shared(
        &self,
        copies: &[(i32, i32)],
        stream: OnecatStream,
    ) -> Result<()> {
        if copies.is_empty() || self.layers.is_empty() {
            return Ok(());
        }
        let mut phys_pairs = Vec::with_capacity(copies.len());
        {
            let mut mapper = self.lock_mapper()?;
            let mut tracker = match self.replay.as_ref() {
                Some(r) => Some(Self::lock_tracker(r)?),
                None => None,
            };
            let prefix_start = mapper.logical_prefix_start();
            for &(src_prefix, dst_active_log) in copies {
                if src_prefix < prefix_start || (src_prefix as usize) >= self.total_slots {
                    bail!(
                        "restore_gdn_states: invalid src_prefix {src_prefix} (valid {prefix_start}..{})",
                        self.total_slots
                    );
                }
                let src_phys = mapper.translate(src_prefix);
                let dst_phys = mapper.acquire_or_reset(dst_active_log);
                if dst_phys < 0 || (dst_phys as usize) >= self.phys_usable_slots {
                    bail!(
                        "restore_gdn_states: invalid dst_active_log {dst_active_log} -> phys {dst_phys}"
                    );
                }
                if let Some(ref mut t) = tracker {
                    t.clear_phys_pending(dst_phys);
                }
                phys_pairs.push((src_phys as usize, dst_phys as usize));
            }
        }
        for (src_s, dst_s) in phys_pairs {
            self.copy_slot_d2d(src_s, dst_s, stream)?;
        }
        Ok(())
    }

    /// Main-path thread-safe prefix restore (reclaims abandoned verify round first).
    pub fn restore_prefix_states_main(
        &self,
        copies: &[(i32, i32)],
        stream: OnecatStream,
    ) -> Result<()> {
        if !copies.is_empty() && !self.layers.is_empty() {
            self.reclaim_abandoned_verify_round_shared();
        }
        self.restore_prefix_states_shared(copies, stream)
    }

    /// Restores GDN `conv_state` + `ssm_state` from dedicated prefix-snapshot slots.
    pub fn restore_prefix_states(
        &mut self,
        copies: &[(i32, i32)],
        stream: OnecatStream,
    ) -> Result<()> {
        self.restore_prefix_states_main(copies, stream)
    }

    /// Saves GDN `conv_state` + `ssm_state` from active slots into dedicated prefix-snapshot slots.
    pub fn save_prefix_states(&self, copies: &[(i32, i32)], stream: OnecatStream) -> Result<()> {
        if copies.is_empty() || self.layers.is_empty() {
            return Ok(());
        }
        let mut phys_pairs = Vec::with_capacity(copies.len());
        {
            let mapper = self.lock_mapper()?;
            let prefix_start = mapper.logical_prefix_start();
            for &(src_active_log, dst_prefix) in copies {
                if dst_prefix < prefix_start || (dst_prefix as usize) >= self.total_slots {
                    bail!(
                        "save_gdn_states: invalid dst_prefix {dst_prefix} (valid {prefix_start}..{})",
                        self.total_slots
                    );
                }
                let src_phys = mapper.translate(src_active_log);
                let dst_phys = mapper.translate(dst_prefix);
                if src_phys < 0 || (src_phys as usize) >= self.phys_usable_slots {
                    bail!(
                        "save_gdn_states: invalid src_active_log {src_active_log} -> phys {src_phys}"
                    );
                }
                phys_pairs.push((src_phys as usize, dst_phys as usize));
            }
        }
        for (src_s, dst_s) in phys_pairs {
            self.copy_slot_d2d(src_s, dst_s, stream)?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "gdn_pool_tests.rs"]
mod tests;
