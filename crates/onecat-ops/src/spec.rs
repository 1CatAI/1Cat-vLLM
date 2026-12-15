// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Safe wrappers for token sampling, MTP, speculative draft, and Markov ops.

use anyhow::Result;
use onecat_sys::ffi::{
    OnecatLogitSoftcapDesc, OnecatMtpAdvanceDesc, OnecatMtpCommitSyncDesc, OnecatMtpPrepRoundDesc,
    OnecatSampleDesc, OnecatSpecConvPrepareDesc, OnecatSpecDraftAttnDesc, OnecatSpecDraftPrepDesc,
    OnecatSpecGateUpSiluDesc, OnecatSpecGemmWmmaDesc, OnecatSpecGroupedConvDesc,
    OnecatSpecMarkovDesc, OnecatSpecMixRmsNormDesc, OnecatSpecRmsNormResDesc,
    OnecatSpecRnnMarkovDesc, OnecatSpecSelectorDesc, OnecatStream,
};
use onecat_sys::{Session, check, ffi};

use crate::mem::{DeviceMutPtr, DevicePtr};

// ============================================================================
// Token Sampler
// ============================================================================

#[inline]
pub fn sample_tokens(desc: &OnecatSampleDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_sample_tokens(desc, stream) })?;
    Ok(())
}

// ============================================================================
// MTP (Multi-Token Prediction) Speculative Orchestration
// ============================================================================

#[inline]
pub fn mtp_prep_round(desc: &OnecatMtpPrepRoundDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_mtp_prep_round(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn mtp_advance_draft(desc: &OnecatMtpAdvanceDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_mtp_advance_draft(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn mtp_prep_sync(
    sync_meta: DevicePtr,
    mtp_d_token_ids: DeviceMutPtr,
    mtp_d_accept_indices: DeviceMutPtr,
    total_toks: i32,
    eff_b: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_mtp_prep_sync(
            sync_meta.as_typed_ptr::<i32>(),
            mtp_d_token_ids.as_typed_mut_ptr::<i32>(),
            mtp_d_accept_indices.as_typed_mut_ptr::<i32>(),
            total_toks,
            eff_b,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn mtp_greedy_prep_sync(
    round_meta: DevicePtr,
    round_out: DevicePtr,
    sync_meta: DeviceMutPtr,
    draft_out_cap: i32,
    eff_b: i32,
    k: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_mtp_greedy_prep_sync(
            round_meta.as_typed_ptr::<i32>(),
            round_out.as_typed_ptr::<i32>(),
            sync_meta.as_typed_mut_ptr::<i32>(),
            draft_out_cap,
            eff_b,
            k,
            stream,
        )
    })?;
    Ok(())
}

/// Typed parameter bundle for alias-free in-place MTP sync accepted-row compaction (`M = eff_b`).
#[derive(Debug, Copy, Clone)]
pub struct MtpCompactSyncArgs {
    pub q_inout: DeviceMutPtr,
    pub gate_inout: DeviceMutPtr,
    pub residual_inout: DeviceMutPtr,
    pub verify_seq_lens: DevicePtr,
    pub accept_indices: DevicePtr,
    pub out_sync_seq_lens: DeviceMutPtr,
    pub out_sync_q_start: DeviceMutPtr,
    pub eff_b: i32,
    pub k: i32,
    pub q_dim: i32,
    pub hidden_size: i32,
}

#[inline]
pub fn mtp_compact_sync_rows(args: &MtpCompactSyncArgs, stream: OnecatStream) -> Result<()> {
    check(unsafe {
        ffi::onecat_mtp_compact_sync_rows(
            args.q_inout.as_mut_ptr(),
            args.gate_inout.as_mut_ptr(),
            args.residual_inout.as_mut_ptr(),
            args.verify_seq_lens.as_typed_ptr::<i32>(),
            args.accept_indices.as_typed_ptr::<i32>(),
            args.out_sync_seq_lens.as_typed_mut_ptr::<i32>(),
            args.out_sync_q_start.as_typed_mut_ptr::<i32>(),
            args.eff_b,
            args.k,
            args.q_dim,
            args.hidden_size,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn mtp_commit_sync(desc: &OnecatMtpCommitSyncDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_mtp_commit_sync(desc, stream) })?;
    Ok(())
}

// ============================================================================
// Speculative Grouped-Conv / RMSNorm / SiLU / Scatter Ops
// ============================================================================

#[inline]
pub fn spec_grouped_conv_fp16(
    desc: &OnecatSpecGroupedConvDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_spec_grouped_conv_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn spec_rmsnorm_f32_res(desc: &OnecatSpecRmsNormResDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_spec_rmsnorm_f32_res(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn spec_silu_mul_sm70(
    gate_up: DevicePtr,
    out: DeviceMutPtr,
    out_row_scales: DeviceMutPtr,
    num_tokens: i32,
    n_cols: i32,
    gate_up_scale: f32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_spec_silu_mul_sm70(
            gate_up.as_ptr(),
            out.as_mut_ptr(),
            out_row_scales.as_mut_ptr(),
            num_tokens,
            n_cols,
            gate_up_scale,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn spec_scale_rows_fp16(
    x_inout: DeviceMutPtr,
    row_scales: DevicePtr,
    num_tokens: i32,
    hidden_size: i32,
    residual_scale: f32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_spec_scale_rows_fp16(
            x_inout.as_mut_ptr(),
            row_scales.as_ptr(),
            num_tokens,
            hidden_size,
            residual_scale,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn spec_scatter_draft_tokens(
    draft_ids: DevicePtr,
    ver_tokens: DeviceMutPtr,
    num_seqs: i32,
    k: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_spec_scatter_draft_tokens(
            draft_ids.as_typed_ptr::<i32>(),
            ver_tokens.as_typed_mut_ptr::<i32>(),
            num_seqs,
            k,
            stream,
        )
    })?;
    Ok(())
}

// ============================================================================
// Aux Capture, Draft Attention & Markov Speculative Ops
// ============================================================================

#[inline]
pub fn tensor_aux_capture_fp16(
    hidden_fp32: DevicePtr,
    src_tok_indices: DevicePtr,
    out_aux_fp16: DeviceMutPtr,
    count: i32,
    slot_idx: i32,
    hidden_size: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_tensor_aux_capture_fp16(
            hidden_fp32.as_typed_ptr::<f32>(),
            src_tok_indices.as_typed_ptr::<i32>(),
            out_aux_fp16.as_mut_ptr(),
            count,
            slot_idx,
            hidden_size,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn spec_ctx_prep_ring_fp16(desc: &OnecatSpecDraftPrepDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_spec_ctx_prep_ring_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn spec_draft_prep_fp16(desc: &OnecatSpecDraftPrepDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_spec_draft_prep_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn spec_draft_attn_invrope_fp16(
    sess: &Session,
    desc: &OnecatSpecDraftAttnDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_spec_draft_attn_invrope_fp16(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn spec_markov_step_local_argmax_bf16(
    desc: &OnecatSpecMarkovDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_spec_markov_step_local_argmax_bf16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn spec_markov_pick_global_argmax(
    desc: &OnecatSpecMarkovDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_spec_markov_pick_global_argmax(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn spec_markov_multi_step_bf16(
    desc: &OnecatSpecMarkovDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_spec_markov_multi_step_bf16(desc, stream) })?;
    Ok(())
}

/// Typed argument bundle for zero-CPU-sync greedy verify accept + coalesced draft metadata packing.
#[derive(Debug, Copy, Clone)]
pub struct SpecGreedyPackDraftMetaArgs {
    pub verify_tokens: DevicePtr,
    pub input_tokens: DevicePtr,
    pub positions: DevicePtr,
    pub state_slots: DevicePtr,
    pub out_draft_meta: DeviceMutPtr,
    pub actual_b: i32,
    pub run_b: i32,
    pub verify_k: i32,
    pub draft_block_size: i32,
    pub max_draft_batch: i32,
    pub dummy_state_slot: i32,
    pub noise_token_id: i32,
}

#[inline]
pub fn spec_greedy_pack_draft_meta(
    args: &SpecGreedyPackDraftMetaArgs,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_spec_greedy_pack_draft_meta(
            args.verify_tokens.as_typed_ptr::<i32>(),
            args.input_tokens.as_typed_ptr::<i32>(),
            args.positions.as_typed_ptr::<i32>(),
            args.state_slots.as_typed_ptr::<i32>(),
            args.out_draft_meta.as_typed_mut_ptr::<i32>(),
            args.actual_b,
            args.run_b,
            args.verify_k,
            args.draft_block_size,
            args.max_draft_batch,
            args.dummy_state_slot,
            args.noise_token_id,
            stream,
        )
    })?;
    Ok(())
}

// ============================================================================
// GPU-Fused Penalties, Bitmask, Sparse Top-K & Speculative Rejection Sampling
// ============================================================================

pub use onecat_sys::ffi::{
    OnecatDecodeRingAdvanceDesc, OnecatLocalTopkDesc, OnecatPenaltyMaskDesc,
    OnecatSpecRejectionTopkDesc, OnecatTpMergeSampleDesc,
};

pub const SPARSE_TOPK_MAX_K: usize = 64;

#[inline]
pub const fn sparse_topk_packed_u32_stride(k: usize) -> usize {
    2 * k + 2
}

#[inline]
pub fn apply_penalties_and_mask_fp16(
    desc: &OnecatPenaltyMaskDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_apply_penalties_and_mask_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn local_topk_fp16(desc: &OnecatLocalTopkDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_local_topk_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn tp_merge_topk_and_sample(
    desc: &OnecatTpMergeSampleDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_tp_merge_topk_and_sample(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn spec_rejection_sample_topk(
    desc: &OnecatSpecRejectionTopkDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_spec_rejection_sample_topk(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn decode_ring_advance(desc: &OnecatDecodeRingAdvanceDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_spec_advance_decode_ring(desc, stream) })?;
    Ok(())
}

// ============================================================================
// Fused Speculative Draft Conv-Prepare, Gate-Up-SwiGLU & WMMA GEMM
// ============================================================================

#[inline]
pub fn spec_conv_prepare_pack(
    weight: DevicePtr,
    dst_packed: DeviceMutPtr,
    num_groups: i32,
    hidden_size: i32,
    tile: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_spec_conv_prepare_pack(
            weight.as_ptr(),
            dst_packed.as_mut_ptr(),
            num_groups,
            hidden_size,
            tile,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn spec_conv_prepare_fp16(
    desc: &OnecatSpecConvPrepareDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_spec_conv_prepare_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn spec_gate_up_silu_fp16(desc: &OnecatSpecGateUpSiluDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_spec_gate_up_silu_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn spec_gemm_fp16_wmma_scaled(
    desc: &OnecatSpecGemmWmmaDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_spec_gemm_fp16_wmma_scaled(desc, stream) })?;
    Ok(())
}

// ============================================================================
// Logit Softcap + Tail Mask, Multi-Tap Mix-RMSNorm & RNN Markov Head
// ============================================================================

#[inline]
pub fn logit_softcap_mask_fp16(desc: &OnecatLogitSoftcapDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_logit_softcap_mask_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn spec_mix_rmsnorm_fp16(desc: &OnecatSpecMixRmsNormDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_spec_mix_rmsnorm_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn spec_markov_rnn_step(desc: &OnecatSpecRnnMarkovDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_spec_markov_rnn_step(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn spec_markov_vocab_argmax(
    desc: &OnecatSpecRnnMarkovDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_spec_markov_vocab_argmax(desc, stream) })?;
    Ok(())
}

// ============================================================================
// Speculative Top-K TP Pack/Merge & Low-Rank Bilinear Path Selector
// ============================================================================

#[inline]
pub fn spec_topk_pack_pairs_u64(
    vals: DevicePtr,
    ids: DevicePtr,
    out_packed: DeviceMutPtr,
    count: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_spec_topk_pack_pairs_u64(
            vals.as_typed_ptr::<f32>(),
            ids.as_typed_ptr::<i32>(),
            out_packed.as_typed_mut_ptr::<u64>(),
            count,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn spec_topk_merge_packed_u64(
    gathered_packed: DevicePtr,
    out_vals: DeviceMutPtr,
    out_ids: DeviceMutPtr,
    tp_size: i32,
    num_rows: i32,
    top_k: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_spec_topk_merge_packed_u64(
            gathered_packed.as_typed_ptr::<u64>(),
            out_vals.as_typed_mut_ptr::<f32>(),
            out_ids.as_typed_mut_ptr::<i32>(),
            tp_size,
            num_rows,
            top_k,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn spec_selector_lookup_sharded(
    desc: &OnecatSpecSelectorDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_spec_selector_lookup_sharded(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn spec_selector_score_and_walk_greedy(
    desc: &OnecatSpecSelectorDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_spec_selector_score_and_walk_greedy(desc, stream) })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_topk_packed_u32_stride_invariants() {
        assert_eq!(SPARSE_TOPK_MAX_K, 64);
        assert_eq!(sparse_topk_packed_u32_stride(0), 2);
        assert_eq!(sparse_topk_packed_u32_stride(1), 4);
        assert_eq!(sparse_topk_packed_u32_stride(16), 34);
        assert_eq!(sparse_topk_packed_u32_stride(SPARSE_TOPK_MAX_K), 130);

        let mut prev = 0usize;
        for k in 0..=SPARSE_TOPK_MAX_K {
            let stride = sparse_topk_packed_u32_stride(k);
            assert_eq!(stride, 2 * k + 2);
            assert_eq!(stride % 2, 0);
            assert!(stride > prev);
            prev = stride;
        }
    }
}
