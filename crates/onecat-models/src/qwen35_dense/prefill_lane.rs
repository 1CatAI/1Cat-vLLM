// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Same-GPU Mini-PD `PrefillLaneRunner` for `Qwen35DenseRank` (safe Rust).
//
// Shares immutable model weights, RoPE cache, `PagedKvArena`, thread-safe `HybridGdnPool`, and
// speculative context KV caches (`DFlash2Shared` / `MtpShared`) via `Arc<Qwen35Shared>`, while
// allocating strictly private per-lane activation/workspace/staging/spec-tap scratch on `lane_sess`.
// Never shares `Comm` / `DirectPushMailbox`, `StepDeviceStaging`, or activation buffers with Main Path,
// and executes zero LM-head compute.

use std::sync::Arc;

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, DeviceBuffer, DevicePtr, OnecatStream, Session};

use crate::blocks::dflash2::DFlash2CtxScratch;
use crate::blocks::{StepDeviceStaging, StepStagingConfig};
use crate::{PrefillLaneChunkInput, PrefillLaneRunner};

use super::types::{
    Qwen35ExecView, Qwen35MtpCoreScratch, Qwen35Scratch, Qwen35Shared, TargetForwardPtrs,
};

struct Qwen35LaneMtpScratch {
    d_token_ids: DeviceBuffer,
    d_norm_tmp: DeviceBuffer,
    d_fc_buf: DeviceBuffer,
}

impl Qwen35LaneMtpScratch {
    fn alloc(
        sess: &Session,
        tp_size: usize,
        hidden_size: i32,
        max_chunk_tokens: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let max_t = max_chunk_tokens.max(1);
        let h = hidden_size as usize;
        let fc_buf_cols = if tp_size == 1 { 2 * h } else { h };
        Ok(Self {
            d_token_ids: sess.alloc_zeroed(max_t * 4, stream)?,
            d_norm_tmp: sess.alloc_buffer(max_t * h * 2)?,
            d_fc_buf: sess.alloc_buffer(max_t * fc_buf_cols * 2)?,
        })
    }

    #[inline]
    fn as_core_ref(&self) -> Qwen35MtpCoreScratch<'_> {
        Qwen35MtpCoreScratch {
            d_norm_tmp: &self.d_norm_tmp,
            d_fc_buf: &self.d_fc_buf,
        }
    }
}

/// Concurrent Same-GPU Mini-PD prefill lane runner for Qwen3.5 / Qwen3.8 Dense models.
pub(super) struct Qwen35PrefillLaneRunner {
    shared: Arc<Qwen35Shared>,
    scratch: Qwen35Scratch,
    step_io: StepDeviceStaging,
    df_scratch: Option<DFlash2CtxScratch>,
    mtp_scratch: Option<Qwen35LaneMtpScratch>,
    max_chunk_tokens: usize,
}

impl Qwen35PrefillLaneRunner {
    pub(super) fn new(
        shared: Arc<Qwen35Shared>,
        lane_sess: &Session,
        max_chunk_tokens: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let max_t = max_chunk_tokens.max(1);
        let max_lane_seqs = shared.max_lane_seqs.max(4);
        let has_mtp = shared.mtp_shared.is_some();

        let scratch = Qwen35Scratch::alloc(
            lane_sess,
            &shared.layers,
            shared.hidden_size,
            shared.inter_local,
            shared.local_q_heads,
            shared.local_kv_heads,
            shared.head_dim,
            &shared.gdn_pool,
            max_t,
            has_mtp,
            true,
        )?;

        let step_io = StepDeviceStaging::alloc(
            lane_sess,
            &StepStagingConfig {
                max_step_tokens: max_t,
                max_batch: max_lane_seqs,
                max_pad_tokens: max_lane_seqs,
                max_blocks_per_seq_cap: shared.max_blocks_per_seq_cap,
                dummy_kv_block: shared.kv_arena.dummy_block,
                dummy_state_slot: shared.gdn_pool.phys_dummy_slot,
                has_slot_mapping: true,
                has_state_slots: true,
                has_token_to_seq: false,
                has_mrope_positions: false,
            },
            stream,
        )?;

        let df_scratch = match shared.dflash2_shared.as_deref() {
            Some(df_sh) => Some(DFlash2CtxScratch::alloc(
                lane_sess,
                df_sh,
                max_t,
                max_t.min(256),
            )?),
            None => None,
        };

        let mtp_scratch = if has_mtp {
            Some(Qwen35LaneMtpScratch::alloc(
                lane_sess,
                shared.tp_size,
                shared.hidden_size,
                max_t,
                stream,
            )?)
        } else {
            None
        };

        // Drain async zeroing queued on `lane_sess.compute_stream()` before `lane_worker` launches
        // the first chunk on a partition stream (`part_restricted`/`part_full`).
        ops_mem::stream_sync(stream)?;

        Ok(Self {
            shared,
            scratch,
            step_io,
            df_scratch,
            mtp_scratch,
            max_chunk_tokens: max_t,
        })
    }

    #[inline]
    fn exec_view(&self) -> Qwen35ExecView<'_> {
        Qwen35ExecView {
            shared: &self.shared,
            scratch: &self.scratch,
            has_active_mrope: self.step_io.has_active_mrope,
            mrope_positions_ptr: self.step_io.mrope_positions_ptr(),
            vision: None,
            lora: None,
            df_aux_taps: self.df_scratch.as_ref().map(|s| s.d_aux_taps.as_slice()),
            allow_verify_gdn_3in1: false,
        }
    }
}

impl PrefillLaneRunner for Qwen35PrefillLaneRunner {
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
        if !step.vision_inputs.is_empty() {
            bail!("Qwen35PrefillLaneRunner does not support multimodal vision prefill offload");
        }
        if step.mrope_positions.is_some() {
            bail!("Qwen35PrefillLaneRunner does not support 3D M-RoPE prefill offload");
        }
        if !step.lora_adapter_ids.is_empty() {
            bail!("Qwen35PrefillLaneRunner does not support LoRA-active prefill offload");
        }
        if step.mtp_produces_output.iter().any(|&produces| produces) {
            bail!("Qwen35PrefillLaneRunner cannot execute final MTP output chunk without LM head");
        }
        self.step_io.validate_step(step)?;

        // 1. Restore prefix-cache GDN snapshots on the lane stream (disjoint slots, no verify reclaim).
        if !chunk.restore_gdn_copies.is_empty() {
            self.shared
                .gdn_pool
                .restore_prefix_states_shared(&chunk.restore_gdn_copies, stream)?;
        }

        // 2. Acquire & zero newly allocated GDN logical slots on the lane stream.
        if !step.reset_state_slots.is_empty() {
            self.shared
                .gdn_pool
                .zero_logical_slots_async(&step.reset_state_slots, stream)?;
        }

        // 3. Translate logical state slots under a single mutex lock and upload step metadata.
        let phys_slots = self
            .shared
            .gdn_pool
            .map_logical_slots_to_phys(&step.state_slots)?;
        let mut phys_iter = phys_slots.iter().copied();
        let gdn_pool = &self.shared.gdn_pool;
        self.step_io.upload_step(
            step,
            |log_s| {
                phys_iter
                    .next()
                    .unwrap_or_else(|| gdn_pool.translate_slot(log_s))
            },
            stream,
        )?;

        let dims = step.forward_dims();
        let ptrs = TargetForwardPtrs {
            token_ids: DevicePtr::from_buf(&self.step_io.d_token_ids),
            positions: DevicePtr::from_buf(&self.step_io.d_positions),
            slot_mapping: DevicePtr::from_buf(&self.step_io.d_slot_mapping),
            block_table: DevicePtr::from_buf(&self.step_io.d_block_table),
            seq_lens: DevicePtr::from_buf(&self.step_io.d_seq_lens),
            query_start_loc: DevicePtr::from_buf(&self.step_io.d_query_start_loc),
            state_slots: DevicePtr::from_buf(&self.step_io.d_state_slots),
            replay_lens: DevicePtr::null(),
            rmap: DevicePtr::null(),
            out_state_slots: DevicePtr::null(),
        };

        // 4. Execute all 64 target layers (48 GDN + 16 Full GQA + Dense MLP) on lane scratch & comm.
        //    Zero LM-head compute; DFlash2 auxiliary taps write into private `self.df_scratch`.
        self.exec_view().forward_target_layers_with_ptrs(
            sess,
            comm,
            dims.num_seqs,
            dims.num_tokens,
            dims.max_q_len,
            dims.max_kv_len,
            dims.max_blocks_per_seq,
            &ptrs,
            stream,
        )?;

        // 5. Populate speculative context KV on the lane stream (DFlash2 OR standalone MTP).
        if let (Some(df_sh), Some(df_sc)) = (
            self.shared.dflash2_shared.as_deref(),
            self.df_scratch.as_ref(),
        ) {
            let scratch_ref = df_sc.as_ref();
            df_sh.populate_context_kv_with_scratch(
                sess,
                &scratch_ref,
                dims.num_tokens,
                ptrs.positions,
                ptrs.slot_mapping,
                &self.scratch.d_workspace,
                stream,
            )?;
        } else if let (Some(mtp_sh), Some(mtp_sc)) =
            (self.shared.mtp_shared.as_deref(), self.mtp_scratch.as_ref())
            && !step.mtp_shifted_tokens.is_empty()
        {
            let n_toks = dims.num_tokens as usize;
            if step.mtp_shifted_tokens.len() < n_toks {
                bail!(
                    "Qwen35PrefillLaneRunner: mtp_shifted_tokens len {} < num_tokens {n_toks}",
                    step.mtp_shifted_tokens.len()
                );
            }
            mtp_sc
                .d_token_ids
                .copy_from_host_slice(&step.mtp_shifted_tokens[..n_toks], stream)?;
            let core_sc = mtp_sc.as_core_ref();
            self.exec_view().forward_mtp_layer_core(
                sess,
                comm,
                mtp_sh,
                &core_sc,
                DevicePtr::from_buf(&mtp_sc.d_token_ids),
                DevicePtr::from_buf(&self.scratch.d_hidden),
                ptrs.positions,
                ptrs.slot_mapping,
                ptrs.block_table,
                ptrs.seq_lens,
                ptrs.query_start_loc,
                dims.num_seqs,
                dims.num_tokens,
                dims.max_q_len,
                dims.max_kv_len,
                dims.max_blocks_per_seq,
                stream,
            )?;
        }

        // 6. Save post-forward GDN prefix checkpoint snapshots on the lane stream (disjoint slots).
        if !chunk.save_gdn_copies.is_empty() {
            self.shared
                .gdn_pool
                .save_prefix_states(&chunk.save_gdn_copies, stream)?;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen35_shared_is_send_sync_and_prefill_lane_runner_is_send() {
        fn assert_send_sync<T: Send + Sync>() {}
        fn assert_send<T: Send>() {}
        assert_send_sync::<Qwen35Shared>();
        assert_send_sync::<super::super::types::MtpShared>();
        assert_send::<Qwen35PrefillLaneRunner>();
    }
}
