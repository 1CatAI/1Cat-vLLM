// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Same-GPU Mini-PD `PrefillLaneRunner` for `Mistral5Rank` (NemoChonk).
//
// Shares read-only weights (incl. `OnceLock<DownProjRepCache>`), `HybridGdnPool`, DCP-DSA KV
// pool (`Mistral5DsaKvPool`), and FP16 MTP KV layer via `Arc<Mistral5Shared>`, while allocating
// strictly private per-lane `Mistral5Scratch`, `StepDeviceStaging`, `d_embed_local_ids`, and
// `Mistral5LaneMtpScratch` bound ONLY to `lane_sess` and `lane_comm`. Zero LM-head compute.
// Pure safe Rust (zero unsafe, zero production unwrap/expect).

use std::sync::Arc;

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};

use crate::blocks::{StepDeviceStaging, StepStagingConfig};
use crate::{PrefillLaneChunkInput, PrefillLaneRunner};

use super::buffers::alloc_mistral5_scratch;
use super::mtp::{MtpStepArgs, MtpStepScratch};
use super::types::{Mistral5ExecView, Mistral5Scratch, Mistral5Shared};

struct Mistral5LaneMtpScratch {
    d_tokens: DeviceBuffer,
    d_eh_cat: DeviceBuffer,
    d_x: DeviceBuffer,
    d_res: DeviceBuffer,
}

impl Mistral5LaneMtpScratch {
    fn alloc(
        sess: &Session,
        hidden_size: usize,
        max_tokens: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        Ok(Self {
            d_tokens: sess.alloc_zeroed(max_tokens * 4, stream)?,
            d_eh_cat: sess.alloc_buffer(max_tokens * 2 * hidden_size * 2)?,
            d_x: sess.alloc_buffer(max_tokens * hidden_size * 2)?,
            d_res: sess.alloc_buffer(max_tokens * hidden_size * 2)?,
        })
    }
}

/// Concurrent Same-GPU Mini-PD prefill lane runner for Mistral 5 (Wide-Res + GDP + DCP-DSA + MoE).
pub(super) struct Mistral5PrefillLaneRunner {
    shared: Arc<Mistral5Shared>,
    scratch: Mistral5Scratch,
    step_io: StepDeviceStaging,
    d_embed_local_ids: Option<DeviceBuffer>,
    mtp_scratch: Option<Mistral5LaneMtpScratch>,
    d_gdn_state_slots: DeviceBuffer,
    h_gdn_state_slots: Vec<i32>,
    max_chunk_tokens: usize,
}

impl Mistral5PrefillLaneRunner {
    pub(super) fn new(
        lane_sess: &Session,
        shared: Arc<Mistral5Shared>,
        max_chunk_tokens: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let max_chunk_tokens = max_chunk_tokens.max(1);
        let max_lane_seqs = 4usize;

        let sc_cfg = shared.scratch_cfg(max_chunk_tokens, max_lane_seqs);
        let scratch = alloc_mistral5_scratch(lane_sess, &sc_cfg, stream)?;
        let step_io = StepDeviceStaging::alloc(
            lane_sess,
            &StepStagingConfig {
                max_step_tokens: max_chunk_tokens,
                max_batch: max_lane_seqs,
                max_pad_tokens: max_lane_seqs,
                max_blocks_per_seq_cap: shared.max_blocks_per_seq_cap,
                dummy_kv_block: shared.dsa_kv.virtual_dummy_block,
                dummy_state_slot: shared.gdn_pool.dummy_slot,
                has_slot_mapping: true,
                has_state_slots: true,
                has_token_to_seq: true,
                has_mrope_positions: false,
            },
            stream,
        )?;
        let d_embed_local_ids = if shared.weights.embed.is_sharded() {
            Some(lane_sess.alloc_zeroed(max_chunk_tokens * 4, stream)?)
        } else {
            None
        };
        let mtp_scratch = if shared.weights.mtp.is_some() && shared.mtp_kv_layer.is_some() {
            Some(Mistral5LaneMtpScratch::alloc(
                lane_sess,
                shared.ctx.hidden_size.max(1) as usize,
                max_chunk_tokens,
                stream,
            )?)
        } else {
            None
        };
        let d_gdn_state_slots = lane_sess.alloc_zeroed(max_lane_seqs * 4, stream)?;
        let phys_dummy_gdn = shared.gdn_pool.phys_dummy_slot;

        // Drain async zeroing on `lane_sess.compute_stream()` before partition stream launches.
        ops_mem::stream_sync(stream)?;

        Ok(Self {
            shared,
            scratch,
            step_io,
            d_embed_local_ids,
            mtp_scratch,
            d_gdn_state_slots,
            h_gdn_state_slots: vec![phys_dummy_gdn; max_lane_seqs],
            max_chunk_tokens,
        })
    }

    #[inline]
    fn exec_view(&self) -> Mistral5ExecView<'_> {
        Mistral5ExecView {
            shared: &self.shared,
            scratch: &self.scratch,
            step_io: &self.step_io,
            d_gdn_state_slots: &self.d_gdn_state_slots,
            d_embed_local_ids: self.d_embed_local_ids.as_ref(),
            allow_fused_1stage_ar: false,
        }
    }
}

impl PrefillLaneRunner for Mistral5PrefillLaneRunner {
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
        let (num_seqs, num_tokens) = (step.num_seqs as usize, step.num_tokens as usize);
        if num_tokens > self.max_chunk_tokens {
            bail!(
                "Mistral5PrefillLaneRunner: num_tokens {num_tokens} > max_chunk_tokens {}",
                self.max_chunk_tokens
            );
        }
        if !step.vision_inputs.is_empty() {
            bail!("Mistral5PrefillLaneRunner does not support multimodal vision offload");
        }
        if step.mrope_positions.is_some() {
            bail!("Mistral5PrefillLaneRunner does not support 3D M-RoPE offload");
        }
        if !step.lora_adapter_ids.is_empty() {
            bail!("Mistral5PrefillLaneRunner does not support LoRA-active prefill offload");
        }
        if step.mtp_produces_output.iter().any(|&produces| produces) {
            bail!(
                "Mistral5PrefillLaneRunner cannot execute final MTP output chunk without LM head"
            );
        }
        self.step_io.validate_step(step)?;

        // 1. Restore prefix-cache GDP states on disjoint logical slots.
        if !chunk.restore_gdn_copies.is_empty() {
            self.shared
                .gdn_pool
                .restore_prefix_states_shared(&chunk.restore_gdn_copies, stream)?;
        }

        // 2. Acquire & zero freshly allocated GDP slots (never reclaims Main Path verify round).
        if !step.reset_state_slots.is_empty() {
            self.shared
                .gdn_pool
                .zero_logical_slots_async(&step.reset_state_slots, stream)?;
        }

        // 3. Translate logical GDP slots under one lock & upload step metadata into lane buffers.
        let phys_slots = self
            .shared
            .gdn_pool
            .map_logical_slots_to_phys(&step.state_slots[..num_seqs])?;
        self.h_gdn_state_slots[..num_seqs].copy_from_slice(&phys_slots);
        self.step_io.upload_step(step, |s| s, stream)?;
        self.d_gdn_state_slots
            .copy_from_host_slice(&self.h_gdn_state_slots[..num_seqs], stream)?;

        // 4. Execute all 40 Mistral 5 trunk blocks on private lane scratch & comm (zero LM head).
        let dims = step.forward_dims();
        let _ = self
            .exec_view()
            .forward_backbone(sess, comm, dims, None, None, stream)?;

        // 5. Populate shared FP16 MTP3 KV + INT8 indexer cache for intermediate prefill chunks.
        if let Some(ref mtp_sc) = self.mtp_scratch
            && !step.mtp_shifted_tokens.is_empty()
        {
            if step.mtp_shifted_tokens.len() < num_tokens {
                bail!(
                    "Mistral5PrefillLaneRunner: mtp_shifted_tokens len {} < num_tokens {num_tokens}",
                    step.mtp_shifted_tokens.len()
                );
            }
            mtp_sc
                .d_tokens
                .copy_from_host_slice(&step.mtp_shifted_tokens[..num_tokens], stream)?;
            let step_args = MtpStepArgs {
                tok: DevicePtr::from_buf(&mtp_sc.d_tokens),
                hid: DevicePtr::from_buf(&self.scratch.d_hidden),
                bt: DevicePtr::from_buf(&self.step_io.d_block_table),
                t2s: DevicePtr::from_buf(&self.step_io.d_token_to_seq),
                pos: DevicePtr::from_buf(&self.step_io.d_positions),
                sl: DevicePtr::from_buf(&self.step_io.d_seq_lens),
                out: DeviceMutPtr::from_buf(&mtp_sc.d_x),
                dims: (
                    dims.num_seqs,
                    dims.num_tokens,
                    dims.max_q_len,
                    dims.max_kv_len,
                    dims.max_blocks_per_seq,
                ),
            };
            let sc_ref = MtpStepScratch {
                d_eh_cat: &mtp_sc.d_eh_cat,
                d_x: &mtp_sc.d_x,
                d_res: &mtp_sc.d_res,
            };
            self.exec_view()
                .forward_mtp_step(sess, comm, &step_args, &sc_ref, stream)?;
        }

        // 6. Save post-forward GDP prefix checkpoints into exclusive prefix slots on lane stream.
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
    fn mistral5_shared_is_send_sync_and_prefill_lane_runner_is_send() {
        fn assert_send_sync<T: Send + Sync>() {}
        fn assert_send<T: Send>() {}
        assert_send_sync::<Mistral5Shared>();
        assert_send::<Mistral5PrefillLaneRunner>();
    }
}
