// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — 3-in-1 fused GDN speculative verify & deferred replay methods for `HybridGdnPool`.

use std::sync::Mutex;

use anyhow::{Result, bail};
use onecat_ops::ssm as ops_ssm;
use onecat_ops::{DevicePtr, OnecatGdnVerify3In1Desc, OnecatStream, PinnedBuf, Session};
use tracing::info;

use super::{
    GDN_VERIFY_TMAX, GdnReplayState, GdnReplayTracker, HybridGdnPool, verify_replay_dims_eligible,
};

impl HybridGdnPool {
    /// Initializes 3-in-1 fused GDN verify + deferred replay buffers when hardware & shape qualify.
    #[allow(clippy::too_many_arguments)]
    pub fn init_verify_replay(
        &mut self,
        sess: &Session,
        rank: usize,
        max_batch: usize,
        k1: usize,
        alloc_standalone_meta: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let num_layers = self.layers.len();
        let enabled = verify_replay_dims_eligible(
            num_layers,
            self.k_head_dim,
            self.v_head_dim,
            self.conv_kernel,
            self.v_heads_local,
            max_batch,
            k1,
        );
        let is_decoupled = self.lock_mapper()?.is_decoupled();
        if is_decoupled && !enabled {
            bail!(
                "HybridGdnPool allocated decoupled phys_usable_slots={} < logical usable_slots={} \
                 but verify replay is ineligible (layers={}, kd={}, vd={}, conv={}, v_heads={}, max_batch={}, k1={})",
                self.phys_usable_slots,
                self.usable_slots,
                num_layers,
                self.k_head_dim,
                self.v_head_dim,
                self.conv_kernel,
                self.v_heads_local,
                max_batch,
                k1
            );
        }

        let rbuf_layer_bytes = if enabled {
            let seq_floats = GDN_VERIFY_TMAX
                * ((self.k_heads_local as usize) * 128
                    + (self.v_heads_local as usize) * 128
                    + (self.v_heads_local as usize) * 2);
            2 * max_batch * seq_floats * 4
        } else {
            0
        };
        let chist_layer_bytes = if enabled {
            2 * max_batch * GDN_VERIFY_TMAX * (self.qkv_dim_local as usize) * 2
        } else {
            0
        };
        let (d_rbuf, d_conv_hist) = if enabled {
            let rbuf = sess.alloc_zeroed(num_layers * rbuf_layer_bytes, stream)?;
            let chist = sess.alloc_zeroed(num_layers * chist_layer_bytes, stream)?;
            if rank == 0 {
                let mb = (num_layers * (rbuf_layer_bytes + chist_layer_bytes)) as f64
                    / (1024.0 * 1024.0);
                let saved_mb = ((self.usable_slots - self.phys_usable_slots)
                    * self.host_bytes_per_slot()) as f64
                    / (1024.0 * 1024.0);
                info!(
                    gdn_layers = num_layers,
                    max_batch,
                    logical_slots = self.usable_slots,
                    phys_slots = self.phys_usable_slots,
                    reclaimed_vram_mb = format!("{saved_mb:.1}"),
                    replay_vram_mb = format!("{mb:.1}"),
                    "initialized 3-in-1 fused GDN verify + decoupled physical slot pool"
                );
            }
            (Some(rbuf), Some(chist))
        } else {
            (None, None)
        };

        let meta_elems = if alloc_standalone_meta {
            2 * max_batch
        } else {
            0
        };
        let d_replay_meta = if meta_elems > 0 {
            sess.alloc_zeroed(meta_elems * 4, stream)?
        } else {
            sess.alloc_buffer(0)?
        };
        let mut h_replay_meta = PinnedBuf::filled(meta_elems, 0i32)?;
        if meta_elems > 0 {
            for v in &mut h_replay_meta[max_batch..2 * max_batch] {
                *v = -1;
            }
        }

        self.replay = Some(GdnReplayState {
            enabled,
            rbuf_nmax: max_batch,
            rbuf_layer_bytes,
            chist_layer_bytes,
            d_rbuf,
            d_conv_hist,
            d_replay_meta,
            h_replay_meta: Mutex::new(h_replay_meta),
            tracker: Mutex::new(GdnReplayTracker::new(
                enabled,
                self.phys_total_slots,
                max_batch,
                k1,
            )),
        });
        Ok(())
    }

    /// Thread-safe upload of `(replay_len, rmap)` pairs into standalone `d_replay_meta`.
    /// Trailing slots up to `rbuf_nmax` are cleared to `(0, -1)`.
    pub fn upload_replay_meta_pairs(
        &self,
        pairs: &[(i32, i32)],
        stream: OnecatStream,
    ) -> Result<Option<(DevicePtr, DevicePtr)>> {
        let Some(ref r) = self.replay else {
            return Ok(None);
        };
        if !r.enabled || r.rbuf_nmax == 0 {
            return Ok(None);
        }
        let mb = r.rbuf_nmax;
        let mut h = Self::lock_replay_meta(r)?;
        for i in 0..mb {
            let (rlen, rmap) = pairs.get(i).copied().unwrap_or((0, -1));
            h[i] = rlen;
            h[mb + i] = rmap;
        }
        r.d_replay_meta.copy_from_host_slice(&h[..2 * mb], stream)?;
        Ok(Some((
            DevicePtr::from_buf(&r.d_replay_meta),
            DevicePtr::from_buf_offset(&r.d_replay_meta, mb * 4),
        )))
    }

    /// Thread-safe extraction & clearing of pending deferred replays `(phys, rlen, rmap)`.
    pub fn take_pending_replays_shared(&self, log_slots: &[i32]) -> Vec<(i32, i32, i32)> {
        if self.layers.is_empty() {
            return Vec::new();
        }
        match self.replay {
            Some(ref r) => {
                let mapper = self.lock_mapper_infallible();
                Self::lock_tracker_infallible(r).take_pending_replays(&mapper, log_slots)
            }
            None => Vec::new(),
        }
    }

    /// Extracts and clears any pending deferred replays for `log_slots` as `(phys, rlen, rmap)`.
    pub fn take_pending_replays(&mut self, log_slots: &[i32]) -> Vec<(i32, i32, i32)> {
        self.take_pending_replays_shared(log_slots)
    }

    /// Launches the deferred replay flush kernel across all GDN layers using caller-uploaded metadata.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_replay_flush(
        &self,
        sess: &Session,
        d_state_slots: DevicePtr,
        d_replay_lens: DevicePtr,
        d_rmap: DevicePtr,
        num_pending: i32,
        rms_eps_signed: f32,
        stream: OnecatStream,
    ) -> Result<()> {
        if num_pending <= 0 || self.layers.is_empty() {
            return Ok(());
        }
        let r = self
            .replay
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("GDN replay flush requires initialized replay state"))?;
        let num_phys_slots = (self.phys_usable_slots + 1) as i32;
        for (lidx, gl) in self.layers.iter().enumerate() {
            let (rbuf_ptr, chist_ptr) = self.layer_replay_ptrs(lidx)?;
            ops_ssm::gdn_verify_fused_3in1(
                sess,
                &OnecatGdnVerify3In1Desc {
                    conv_state: gl.conv_state.as_mut_ptr(),
                    ssm_state: gl.ssm_state.as_mut_ptr(),
                    rbuf: rbuf_ptr.as_mut_ptr(),
                    conv_hist: chist_ptr.as_mut_ptr(),
                    state_slots: d_state_slots.as_typed_ptr::<i32>(),
                    replay_lens: d_replay_lens.as_typed_ptr::<i32>(),
                    rmap: d_rmap.as_typed_ptr::<i32>(),
                    num_seqs: num_pending,
                    num_k_heads: self.k_heads_local,
                    num_v_heads: self.v_heads_local,
                    num_slots: num_phys_slots,
                    rbuf_nmax: r.rbuf_nmax as i32,
                    rms_eps: rms_eps_signed,
                    dt_bias_fp32: true,
                    ..Default::default()
                },
                stream,
            )?;
        }
        Ok(())
    }

    /// Thread-safe start of a verify round (reclaims any prior abandoned verify round).
    pub fn begin_verify_round_shared(&self, k1: usize) {
        self.reclaim_abandoned_verify_round_shared();
        if let Some(ref r) = self.replay {
            Self::lock_tracker_infallible(r).begin_verify_round(k1);
        }
    }

    /// Prepares the per-round replay bookkeeping vectors before filling verify metadata.
    pub fn begin_verify_round(&mut self, k1: usize) {
        self.begin_verify_round_shared(k1);
    }

    /// Thread-safe resolution of `(phys_slot, replay_len, rmap)` for one active verify sequence.
    pub fn prepare_verify_seq_shared(
        &self,
        log_s: i32,
        mtp_seq_slot: i32,
        out_slots: &[i32],
        use_gdn_replay: bool,
    ) -> (i32, i32, i32) {
        let mut mapper = self.lock_mapper_infallible();
        match self.replay {
            Some(ref r) => Self::lock_tracker_infallible(r).prepare_verify_seq(
                &mut mapper,
                log_s,
                mtp_seq_slot,
                out_slots,
                use_gdn_replay,
            ),
            None => (mapper.translate(log_s), 0, -1),
        }
    }

    /// Resolves `(phys_slot, replay_len, rmap)` for one active verify sequence and records it.
    pub fn prepare_verify_seq(
        &mut self,
        log_s: i32,
        mtp_seq_slot: i32,
        out_slots: &[i32],
        use_gdn_replay: bool,
    ) -> (i32, i32, i32) {
        self.prepare_verify_seq_shared(log_s, mtp_seq_slot, out_slots, use_gdn_replay)
    }

    /// Thread-safe commit of verify acceptance into logical->physical ownership and deferred replay.
    pub fn commit_verify_accept_shared(
        &self,
        accept_indices: &[i32],
        mtp_seq_slots: &[i32],
        actual_b: usize,
        clear_after: bool,
    ) {
        if let Some(ref r) = self.replay {
            let mut mapper = self.lock_mapper_infallible();
            Self::lock_tracker_infallible(r).commit_verify_accept(
                &mut mapper,
                accept_indices,
                mtp_seq_slots,
                actual_b,
                clear_after,
            );
        }
    }

    /// Updates logical->physical ownership and deferred replay queue after verify acceptance.
    pub fn commit_verify_accept(
        &mut self,
        accept_indices: &[i32],
        mtp_seq_slots: &[i32],
        actual_b: usize,
        clear_after: bool,
    ) {
        self.commit_verify_accept_shared(accept_indices, mtp_seq_slots, actual_b, clear_after);
    }
}
