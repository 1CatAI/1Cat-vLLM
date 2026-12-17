// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Same-GPU Mini-PD `PrefillLaneRunner` for `Qwen4MoeRank` (safe Rust).
//
// Shares read-only weights, RoPE cache, `PagedKvArena`, thread-safe `HybridGdnPool`, QSA aux
// caches, `PleShared`, and speculative context KV caches (`Qwen4DFlash2Shared` / `Qwen4MtpShared`)
// via `Arc<Qwen4Shared>`, while allocating strictly private per-lane scratch, `StepDeviceStaging`,
// `PleScratch`, `Qwen4DFlash2CtxScratch` / `Qwen4LaneMtpScratch`, `DcpAttentionState`,
// `P2pLlHandle`, and `HcPeerPool` bound ONLY to `lane_sess` and `lane_comm`.
// Zero LM-head compute on the Prefill Lane.

use std::sync::{Arc, OnceLock};

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, HcPeerPool, OnecatStream, Session};

use crate::blocks::{DcpAttentionState, StepDeviceStaging, StepStagingConfig};
use crate::{PrefillLaneChunkInput, PrefillLaneRunner};

use super::mtp_weights::Qwen4LaneMtpScratch;
use super::shared::{Qwen4ExecView, Qwen4Scratch, Qwen4Shared};
use super::types::{PleScratch, Qwen4DFlash2CtxScratch, TargetStepPtrs};

const MIN_QWEN4_LANE_WS_BYTES: usize = 64 * 1024 * 1024;
const MAX_QWEN4_LANE_WS_BYTES: usize = 240 * 1024 * 1024;

/// Computes the private Prefill Lane workspace size (`[64 MiB, 192 MiB]`) covering full
/// single-pass FP8 MoE W2 strips and GDN WY tensor-core prefill up to `alloc_tokens = 4096`.
#[inline]
fn compute_qwen4_lane_workspace_bytes(
    alloc_tokens: usize,
    hidden_size: usize,
    top_k: usize,
    moe_inter_local: usize,
    gdn_heads: Option<(usize, usize)>,
) -> usize {
    let min_moe_ws = alloc_tokens
        .saturating_mul(top_k)
        .saturating_mul(moe_inter_local)
        .saturating_mul(2)
        .saturating_add(alloc_tokens.saturating_mul(hidden_size).saturating_mul(4))
        .saturating_add(8 * 1024 * 1024);
    let full_w2_strip_ws = alloc_tokens
        .saturating_mul(top_k)
        .saturating_mul(hidden_size.saturating_add(moe_inter_local))
        .saturating_mul(2)
        .saturating_add(8 * 1024 * 1024);
    let gdn_wy_ws = match gdn_heads {
        Some((k_heads, v_heads)) => {
            let k_bytes = k_heads.saturating_mul(512);
            let v_bytes = v_heads.saturating_mul(1160);
            let per_tok = k_bytes.saturating_add(v_bytes);
            alloc_tokens.saturating_mul(per_tok).saturating_add(4096)
        }
        None => 0,
    };
    full_w2_strip_ws
        .max(min_moe_ws)
        .max(gdn_wy_ws)
        .clamp(MIN_QWEN4_LANE_WS_BYTES, MAX_QWEN4_LANE_WS_BYTES)
}

/// Concurrent Same-GPU Mini-PD prefill lane runner for Qwen4-MoE (mHC + PLE + GDN + QSA + MoE).
pub(super) struct Qwen4PrefillLaneRunner {
    shared: Arc<Qwen4Shared>,
    scratch: Qwen4Scratch,
    step_io: StepDeviceStaging,
    dcp: Option<DcpAttentionState>,
    d_embed_local_ids: Option<DeviceBuffer>,
    lane_hc_peer_pool: OnceLock<Option<HcPeerPool>>,
    ple_scratch: Option<PleScratch>,
    df_scratch: Option<Qwen4DFlash2CtxScratch>,
    mtp_scratch: Option<Qwen4LaneMtpScratch>,

    d_seq_lens_cblocks: DeviceBuffer,
    d_gdn_state_slots: DeviceBuffer,
    d_rope_positions: DeviceBuffer,
    h_seq_lens_cblocks: Vec<i32>,
    h_gdn_state_slots: Vec<i32>,
    h_rope_positions: Vec<i32>,
    has_rope_pos_delta: bool,
    max_chunk_tokens: usize,
}

impl Qwen4PrefillLaneRunner {
    pub(super) fn new(
        lane_sess: &Session,
        shared: Arc<Qwen4Shared>,
        max_chunk_tokens: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let max_chunk_tokens = max_chunk_tokens.max(1);
        // Pad allocated scratch capacity to a multiple of 4 so TP4 SP-HC (`4 * ceil(T/4) <= cap`)
        // stays eligible for every chunk size while `max_chunk_tokens()` reports the exact cap.
        let alloc_tokens = max_chunk_tokens.next_multiple_of(4);
        let max_lane_seqs = 4usize;

        let alloc_residual = !shared.use_hc || shared.mtp.as_ref().is_some_and(|m| !m.use_hc);
        let moe_decode_slots = 512usize.min(alloc_tokens).max(1) * (shared.top_k as usize).max(8);
        let gdn_heads = if shared.gdn_pool.layers.is_empty() {
            None
        } else {
            let k_h = shared.gdn_pool.k_heads_local.max(0) as usize;
            let v_h = shared.gdn_pool.v_heads_local.max(0) as usize;
            Some((k_h, v_h))
        };
        let lane_ws_bytes = compute_qwen4_lane_workspace_bytes(
            alloc_tokens,
            shared.hidden_size.max(0) as usize,
            shared.top_k.max(1) as usize,
            shared.moe_inter_local.max(0) as usize,
            gdn_heads,
        );

        let scratch_cfg = shared.scratch_config(
            alloc_tokens,
            moe_decode_slots,
            lane_ws_bytes,
            alloc_residual,
        );
        let scratch = Qwen4Scratch::alloc(lane_sess, &scratch_cfg, stream)?;

        let step_io = StepDeviceStaging::alloc(
            lane_sess,
            &StepStagingConfig {
                max_step_tokens: alloc_tokens,
                max_batch: max_lane_seqs,
                max_pad_tokens: max_lane_seqs,
                max_blocks_per_seq_cap: shared.max_blocks_per_seq_cap,
                dummy_kv_block: shared.kv_arena.dummy_block,
                dummy_state_slot: shared.gdn_pool.dummy_slot,
                has_slot_mapping: true,
                has_state_slots: true,
                has_token_to_seq: true,
                has_mrope_positions: false,
            },
            stream,
        )?;

        let dcp = if shared.dcp_size > 1 {
            Some(DcpAttentionState::alloc(
                lane_sess,
                shared.rank,
                shared.tp_size,
                shared.dcp_size,
                alloc_tokens,
                shared.local_q_heads,
                shared.head_dim,
                stream,
            )?)
        } else {
            None
        };

        let d_embed_local_ids = if shared.vocab_embed.is_sharded() {
            Some(lane_sess.alloc_zeroed(alloc_tokens * 4, stream)?)
        } else {
            None
        };

        let ple_scratch = if shared.ple.is_some() {
            Some(PleScratch::alloc(
                lane_sess,
                shared.hidden_size,
                shared.hyper_dim,
                alloc_tokens,
                stream,
            )?)
        } else {
            None
        };

        let df_scratch = match shared.dflash2.as_deref() {
            Some(df) => Some(Qwen4DFlash2CtxScratch::alloc(
                lane_sess,
                df,
                alloc_tokens,
                alloc_tokens.min(1024),
            )?),
            None => None,
        };

        let mtp_scratch = match shared.mtp.as_deref() {
            Some(mtp) => Some(Qwen4LaneMtpScratch::alloc(
                lane_sess,
                mtp,
                shared.hidden_size,
                alloc_tokens,
                stream,
            )?),
            None => None,
        };

        let d_seq_lens_cblocks = lane_sess.alloc_zeroed(max_lane_seqs * 4, stream)?;
        let d_gdn_state_slots = lane_sess.alloc_zeroed(max_lane_seqs * 4, stream)?;
        let d_rope_positions = lane_sess.alloc_zeroed(alloc_tokens * 4, stream)?;
        let phys_dummy_gdn = shared.gdn_pool.phys_dummy_slot;

        // Drain async zeroing / `d_ones_f32` H2D queued on `lane_sess.compute_stream()` before
        // `lane_worker` launches the first chunk on a partition stream (`part_restricted`/`part_full`).
        ops_mem::stream_sync(stream)?;

        Ok(Self {
            shared,
            scratch,
            step_io,
            dcp,
            d_embed_local_ids,
            lane_hc_peer_pool: OnceLock::new(),
            ple_scratch,
            df_scratch,
            mtp_scratch,
            d_seq_lens_cblocks,
            d_gdn_state_slots,
            d_rope_positions,
            h_seq_lens_cblocks: vec![0; max_lane_seqs],
            h_gdn_state_slots: vec![phys_dummy_gdn; max_lane_seqs],
            h_rope_positions: vec![0; alloc_tokens],
            has_rope_pos_delta: false,
            max_chunk_tokens,
        })
    }

    #[inline]
    fn exec_view(&self) -> Qwen4ExecView<'_> {
        Qwen4ExecView {
            shared: &self.shared,
            scratch: &self.scratch,
            dcp: self.dcp.as_ref(),
            d_block_table: &self.step_io.d_block_table,
            max_step_tokens: self.step_io.max_step_tokens,
            has_active_mrope: false,
            has_rope_pos_delta: self.has_rope_pos_delta,
            mrope_positions_ptr: DevicePtr::null(),
            vision: None,
            d_embed_local_ids: self.d_embed_local_ids.as_ref(),
            hc_peer_pool: &self.lane_hc_peer_pool,
            ple_scratch: self.ple_scratch.as_ref(),
            df_aux_taps: self.df_scratch.as_ref().map(|s| s.d_aux_taps.as_slice()),
            allow_verify_gdn_3in1: false,
            sp_hc_graph_safe: false,
        }
    }
}

impl PrefillLaneRunner for Qwen4PrefillLaneRunner {
    fn warmup_lane(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        stream: OnecatStream,
    ) -> Result<()> {
        let sh = &self.shared;
        if sh.use_hc
            && sh.tp_size == 4
            && matches!(sh.hidden_size, 2048 | 2560)
            && let Some(c) = comm
        {
            let _ = self.exec_view().ensure_hc_peer_pool(sess, c, stream);
        }
        Ok(())
    }

    #[inline]
    fn max_chunk_tokens(&self) -> usize {
        self.max_chunk_tokens
    }

    fn execute_lane_chunk(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        chunk: &PrefillLaneChunkInput,
        stream: OnecatStream,
    ) -> Result<()> {
        let step = &chunk.step;
        if step.num_tokens <= 0 || step.num_seqs <= 0 {
            return Ok(());
        }
        if (step.num_tokens as usize) > self.max_chunk_tokens {
            bail!(
                "Qwen4PrefillLaneRunner: num_tokens {} exceeds max_chunk_tokens {}",
                step.num_tokens,
                self.max_chunk_tokens
            );
        }
        if !step.vision_inputs.is_empty() {
            bail!("Qwen4PrefillLaneRunner does not support multimodal vision prefill offload");
        }
        if step.mrope_positions.is_some() {
            bail!("Qwen4PrefillLaneRunner does not support 3D M-RoPE prefill offload");
        }
        if !step.lora_adapter_ids.is_empty() {
            bail!("Qwen4PrefillLaneRunner does not support LoRA-active prefill offload");
        }
        if step.mtp_produces_output.iter().any(|&produces| produces) {
            bail!("Qwen4PrefillLaneRunner cannot execute final MTP output chunk without LM head");
        }
        self.step_io.validate_step(step)?;

        // 1. Restore prefix-cache recurrent states (GDN + QSA raw-K rings + MTP QSA rings + PLE)
        //    on disjoint logical slots without reclaiming Main Path's active verify round.
        if !chunk.restore_gdn_copies.is_empty() {
            self.shared
                .restore_recurrent_slots_shared(&chunk.restore_gdn_copies, false, stream)?;
        }

        // 2. Acquire & zero freshly allocated recurrent slots on the lane stream.
        if !step.reset_state_slots.is_empty() {
            self.shared
                .zero_recurrent_slots_shared(&step.reset_state_slots, false, stream)?;
        }

        // 2b. Restore or zero disjoint DFlash2 2048 sliding-ring slices on the lane stream.
        if (!chunk.restore_gdn_copies.is_empty() || !step.reset_state_slots.is_empty())
            && let Some(df) = self.shared.dflash2.as_deref()
            && let Some(ring_meta) = df.ring_meta
        {
            ring_meta.sync_prefix(
                df,
                &self.shared.gdn_pool,
                step,
                &chunk.restore_gdn_copies,
                true,
                stream,
            )?;
        }

        let num_seqs = step.num_seqs as usize;
        let num_tokens = step.num_tokens as usize;

        // 3. Overlap async pinned PCIe DMA of Layer-1 PLE embeddings into private `self.ple_scratch`
        //    on `lane_sess.copy_stream()` with Layer 0 execution on `stream`.
        if let (Some(ple), Some(ple_scratch)) =
            (self.shared.ple.as_deref(), self.ple_scratch.as_mut())
        {
            ple.prepare_batch_embeddings(
                ple_scratch,
                &step.token_ids,
                &step.query_start_loc,
                &step.state_slots,
                None,
                num_seqs,
                num_tokens,
                stream,
                sess.copy_stream(),
                true,
            )?;
        }

        // 4. Translate logical GDN slots under one mutex lock and stage step metadata into private lane buffers.
        let phys_slots = self
            .shared
            .gdn_pool
            .map_logical_slots_to_phys(&step.state_slots[..num_seqs])?;
        for ((seq_cb, gdn_slot), (&seq_len, &phys_slot)) in self
            .h_seq_lens_cblocks
            .iter_mut()
            .zip(self.h_gdn_state_slots.iter_mut())
            .zip(step.seq_lens.iter().zip(phys_slots.iter()))
            .take(num_seqs)
        {
            *seq_cb = seq_len / 4;
            *gdn_slot = phys_slot;
        }
        self.step_io.upload_step(step, |s| s, stream)?;
        if !step.rope_pos_deltas.is_empty() && step.rope_pos_deltas.iter().any(|&d| d != 0) {
            for s in 0..num_seqs {
                let delta = step.rope_pos_deltas.get(s).copied().unwrap_or(0);
                let beg = step.query_start_loc.get(s).copied().unwrap_or(0).max(0) as usize;
                let end = step
                    .query_start_loc
                    .get(s + 1)
                    .copied()
                    .unwrap_or(num_tokens as i32)
                    .max(beg as i32) as usize;
                for t in beg..end.min(num_tokens) {
                    self.h_rope_positions[t] = (step.positions[t] + delta).max(0);
                }
            }
            self.d_rope_positions
                .copy_from_host_slice(&self.h_rope_positions[..num_tokens], stream)?;
            self.has_rope_pos_delta = true;
        } else {
            self.has_rope_pos_delta = false;
        }
        self.d_seq_lens_cblocks
            .copy_from_host_slice(&self.h_seq_lens_cblocks[..num_seqs], stream)?;
        self.d_gdn_state_slots
            .copy_from_host_slice(&self.h_gdn_state_slots[..num_seqs], stream)?;

        let dims = step.forward_dims();
        let pos_ptr = DevicePtr::from_buf(&self.step_io.d_positions);
        let rope_pos_ptr = if self.has_rope_pos_delta {
            DevicePtr::from_buf(&self.d_rope_positions)
        } else {
            pos_ptr
        };
        let ptrs = TargetStepPtrs {
            token_ids: DevicePtr::from_buf(&self.step_io.d_token_ids),
            positions: pos_ptr,
            rope_positions: rope_pos_ptr,
            slot_mapping: DevicePtr::from_buf(&self.step_io.d_slot_mapping),
            seq_lens: DevicePtr::from_buf(&self.step_io.d_seq_lens),
            seq_lens_cb: DevicePtr::from_buf(&self.d_seq_lens_cblocks),
            tok_to_seq: DevicePtr::from_buf(&self.step_io.d_token_to_seq),
            q_start: DevicePtr::from_buf(&self.step_io.d_query_start_loc),
            state_slots: DevicePtr::from_buf(&self.step_io.d_state_slots),
            gdn_state_slots: DevicePtr::from_buf(&self.d_gdn_state_slots),
            gdn_replay_lens: DevicePtr::null(),
            gdn_rmap: DevicePtr::null(),
            out_state_slots: DevicePtr::null(),
        };

        // 5. Execute all target layers (PLE + mHC + GDN + QSA + MoE) on private lane scratch & comm.
        //    Pass `p2p_ll = None` so Prefill Lane NEVER invokes the 64-CTA 1-hop decode kernel on
        //    its restricted SM partition (Layers 1..39 use barrier-free 3-link NVLink `hc_peer`,
        //    and Layer 0 / tiny tail chunks use `hc_mix_fast` + `all_reduce <= 32 CTAs`).
        let _ = self.exec_view().forward_target_layers_range_with_ptrs(
            sess,
            comm,
            None,
            &ptrs,
            0,
            self.shared.layers.len(),
            true,
            true,
            dims.num_seqs,
            dims.num_tokens,
            dims.max_q_len,
            dims.max_kv_len,
            dims.max_blocks_per_seq,
            None,
            stream,
        )?;

        // 6. Populate speculative context KV on the lane stream (DFlash2 OR standalone MTP).
        if let (Some(df), Some(df_sc)) = (self.shared.dflash2.as_deref(), self.df_scratch.as_mut())
        {
            let df_slot_mapping = if let Some(ring_meta) = df.ring_meta {
                let (Some(d_slots), Some(h_slots)) =
                    (df_sc.d_ring_slots.as_ref(), df_sc.h_ring_slots.as_mut())
                else {
                    bail!("Qwen4PrefillLaneRunner missing private DFlash2 ring slot buffers");
                };
                let host = &mut h_slots[..num_tokens];
                ring_meta
                    .layout
                    .prefill(step, &self.shared.gdn_pool, ring_meta.active, host)?;
                d_slots.copy_from_host_slice(host, stream)?;
                DevicePtr::from_buf(d_slots)
            } else {
                ptrs.slot_mapping
            };
            let sc_ref = df_sc.as_ref();
            df.populate_context_kv_with_scratch(
                sess,
                &sc_ref,
                &self.shared.kv_arena,
                self.shared.rms_eps,
                &self.scratch.d_workspace,
                dims.num_tokens,
                dims.max_q_len,
                ptrs.rope_positions,
                df_slot_mapping,
                stream,
            )?;
        } else if let (Some(mtp), Some(mtp_sc)) =
            (self.shared.mtp.as_deref(), self.mtp_scratch.as_ref())
            && !step.mtp_shifted_tokens.is_empty()
        {
            if step.mtp_shifted_tokens.len() < num_tokens {
                bail!(
                    "Qwen4PrefillLaneRunner: mtp_shifted_tokens len {} < num_tokens {num_tokens}",
                    step.mtp_shifted_tokens.len()
                );
            }
            mtp_sc
                .d_tokens
                .copy_from_host_slice(&step.mtp_shifted_tokens[..num_tokens], stream)?;
            let src_h = if mtp.use_hc {
                DevicePtr::from_buf(&self.scratch.d_hyper)
            } else {
                DevicePtr::from_buf(&self.scratch.d_hidden)
            };
            let seq_h_bytes = (mtp.seq_hidden_dim as usize) * 2;
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf(&mtp_sc.d_in_hidden),
                src_h,
                num_tokens * seq_h_bytes,
                stream,
            )?;
            let mtp_sc_ref = mtp_sc.step_scratch_ref();
            self.exec_view().forward_mtp_step_core(
                sess,
                comm,
                mtp,
                &mtp_sc_ref,
                0,
                DevicePtr::from_buf(&mtp_sc.d_tokens),
                DevicePtr::from_buf(&mtp_sc.d_in_hidden),
                ptrs.rope_positions,
                ptrs.slot_mapping,
                ptrs.seq_lens,
                ptrs.seq_lens_cb,
                ptrs.tok_to_seq,
                ptrs.q_start,
                ptrs.state_slots,
                dims.num_seqs,
                dims.num_tokens,
                dims.max_q_len,
                dims.max_kv_len,
                dims.max_blocks_per_seq,
                stream,
            )?;
        }

        // 7. Save post-forward recurrent prefix checkpoints (GDN + QSA raw-K + MTP QSA + PLE +
        //    DFlash2 sliding ring) on the lane stream into newly allocated exclusive prefix slots.
        if !chunk.save_gdn_copies.is_empty() {
            self.shared
                .save_recurrent_slots_shared(&chunk.save_gdn_copies, stream)?;
            if let Some(df) = self.shared.dflash2.as_deref()
                && let Some(ring_meta) = df.ring_meta
            {
                ring_meta.sync_prefix(
                    df,
                    &self.shared.gdn_pool,
                    step,
                    &chunk.save_gdn_copies,
                    false,
                    stream,
                )?;
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::mtp_weights::Qwen4MtpShared;
    use super::super::types::{PleShared, Qwen4DFlash2Shared};
    use super::*;

    #[test]
    fn qwen4_shared_is_send_sync_and_prefill_lane_runner_is_send() {
        fn assert_send_sync<T: Send + Sync>() {}
        fn assert_send<T: Send>() {}
        assert_send_sync::<Qwen4Shared>();
        assert_send_sync::<PleShared>();
        assert_send_sync::<Qwen4DFlash2Shared>();
        assert_send_sync::<Qwen4MtpShared>();
        assert_send::<Qwen4PrefillLaneRunner>();
    }

    #[test]
    fn qwen4_lane_workspace_fits_4096_w2_strip_and_gdn_wy() {
        let mib = 1024 * 1024;
        // Qwen4-35B TP4 (`H=2048, top_k=8, moe_inter_local=128, GDN k=4/v=8`).
        let tp4_2048 = compute_qwen4_lane_workspace_bytes(2048, 2048, 8, 128, Some((4, 8)));
        assert_eq!(tp4_2048, 76 * mib);

        let tp4_4096 = compute_qwen4_lane_workspace_bytes(4096, 2048, 8, 128, Some((4, 8)));
        assert_eq!(tp4_4096, 144 * mib);
        assert!(tp4_4096 <= MAX_QWEN4_LANE_WS_BYTES);

        // Qwen4-35B TP1 (`moe_inter_local=512, GDN k=16/v=32`) fits GDN WY within 192 MiB cap.
        let tp1_4096 = compute_qwen4_lane_workspace_bytes(4096, 2048, 8, 512, Some((16, 32)));
        assert!(tp1_4096 > 176 * mib);
        assert!(tp1_4096 <= MAX_QWEN4_LANE_WS_BYTES);
    }
}
