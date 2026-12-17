// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Safe wrappers for RoPE, KV-write, Paged Attention, QSA Sparse/Dense, and Spec GQA.

use anyhow::Result;
use onecat_sys::ffi::{
    OnecatDcpLseCombineDesc, OnecatDcpPagedLseDesc, OnecatDcpSlotMapDesc,
    OnecatKvClipNormWriteDesc, OnecatKvCodec, OnecatPagedAttnDesc, OnecatQkNormMropeKvDesc,
    OnecatQkNormRopeKvDesc, OnecatQrClipScaleDesc, OnecatQsaDenseDecodeDesc,
    OnecatQsaFusedPrepDesc, OnecatQsaPreIndexDesc, OnecatQsaScorerDesc, OnecatQsaSparseAttnDesc,
    OnecatQsaTopkPagesDesc, OnecatRelPagedAttnDesc, OnecatSpecCtxKvWriteDesc,
    OnecatSpecPagedGqaDesc, OnecatStream,
};
use onecat_sys::{Session, check, ffi};

use crate::mem::{DeviceMutPtr, DevicePtr};

pub use crate::mla::*;

// ============================================================================
// RoPE, QK-Norm+KV-Write, and Paged Attention
// ============================================================================

#[inline]
pub fn rope_init_fp64_cache(
    cos_sin_cache_fp32: DeviceMutPtr,
    max_position: i32,
    rotary_dim: i32,
    rope_theta: f64,
    yarn_factor: f64,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_rope_init_fp64_cache(
            cos_sin_cache_fp32.as_mut_ptr(),
            max_position,
            rotary_dim,
            rope_theta,
            yarn_factor,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn qk_norm_rope_kv_write(desc: &OnecatQkNormRopeKvDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_qk_norm_rope_kv_write(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn qk_norm_mrope_kv_write(desc: &OnecatQkNormMropeKvDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_attn_qk_norm_mrope_kv_write(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn paged_attention(
    sess: &Session,
    desc: &OnecatPagedAttnDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_paged_attention(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn paged_attention_gated_fp16(
    sess: &Session,
    desc: &OnecatPagedAttnDesc,
    gate: DevicePtr,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_paged_attention_gated_fp16(sess.raw(), desc, gate.as_ptr(), stream)
    })?;
    Ok(())
}

// ============================================================================
// QSA Indexer & Sparse / Dense Attention
// ============================================================================

#[inline]
pub fn qsa_index_score(
    sess: &Session,
    desc: &OnecatQsaScorerDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_qsa_index_score(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn qsa_index_score_gated(
    sess: &Session,
    desc: &OnecatQsaScorerDesc,
    min_sparse_cblocks: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_qsa_index_score_gated(sess.raw(), desc, min_sparse_cblocks, stream)
    })?;
    Ok(())
}

#[inline]
pub fn qsa_index_score_sharded(
    sess: &Session,
    desc: &OnecatQsaScorerDesc,
    min_sparse_cblocks: i32,
    shard_rank: i32,
    shard_count: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_qsa_index_score_sharded(
            sess.raw(),
            desc,
            min_sparse_cblocks,
            shard_rank,
            shard_count,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn qsa_sparse_attention(
    sess: &Session,
    desc: &OnecatQsaSparseAttnDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_qsa_sparse_attention(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn qsa_sparse_decode_gated(
    sess: &Session,
    desc: &OnecatQsaSparseAttnDesc,
    q_gate: DevicePtr,
    min_sparse_kv_len: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_qsa_sparse_decode_gated(
            sess.raw(),
            desc,
            q_gate.as_ptr(),
            min_sparse_kv_len,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn qsa_sparse_prefill_union_d256_fp16(
    sess: &Session,
    desc: &OnecatQsaSparseAttnDesc,
    q_gate: DevicePtr,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_qsa_sparse_prefill_union_d256_fp16(sess.raw(), desc, q_gate.as_ptr(), stream)
    })?;
    Ok(())
}

#[inline]
pub fn qsa_dense_decode_g4_m8_fp16(
    desc: &OnecatQsaDenseDecodeDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_qsa_dense_decode_g4_m8_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_qsa_pre_index_fp16(desc: &OnecatQsaPreIndexDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_attn_qsa_pre_index_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_qsa_scores_to_topk_pages(
    desc: &OnecatQsaTopkPagesDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_qsa_scores_to_topk_pages(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn qsa_scores_to_topk_pages_gated(
    desc: &OnecatQsaTopkPagesDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_qsa_scores_to_topk_pages_gated(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn qsa_topk_pages_local_sharded(
    desc: &OnecatQsaTopkPagesDesc,
    out_local_pairs: DeviceMutPtr,
    shard_rank: i32,
    shard_count: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_qsa_topk_pages_local_sharded(
            desc,
            out_local_pairs.as_mut_ptr(),
            shard_rank,
            shard_count,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn qsa_topk_pages_merge_sharded(
    desc: &OnecatQsaTopkPagesDesc,
    gathered_pairs: DevicePtr,
    shard_count: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_qsa_topk_pages_merge_sharded(desc, gathered_pairs.as_ptr(), shard_count, stream)
    })?;
    Ok(())
}

#[inline]
pub fn qsa_qk_norm_rope_kv_write_and_pre_index_fp16(
    desc: &OnecatQsaFusedPrepDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_qsa_qk_norm_rope_kv_write_and_pre_index_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn qsa_qk_norm_rope_kv_write_and_pre_index_quant(
    desc: &OnecatQsaFusedPrepDesc,
    kv_codec: OnecatKvCodec,
    k_scales: DeviceMutPtr,
    v_scales: DeviceMutPtr,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_qsa_qk_norm_rope_kv_write_and_pre_index_quant(
            desc,
            kv_codec,
            k_scales.as_typed_mut_ptr::<f32>(),
            v_scales.as_typed_mut_ptr::<f32>(),
            stream,
        )
    })?;
    Ok(())
}

// ============================================================================
// Speculative Paged GQA & Multi-Layer Context KV Write
// ============================================================================

#[inline]
pub fn spec_paged_gqa_fp16(desc: &OnecatSpecPagedGqaDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_spec_paged_gqa_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn spec_ctx_kv_norm_rope_write(
    desc: &OnecatSpecCtxKvWriteDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_spec_ctx_kv_norm_rope_write(desc, stream) })?;
    Ok(())
}

// ============================================================================
// Relative-Bias Paged Attention, Log-Scaling Tau & Per-Head L2-Clip
// ============================================================================

#[inline]
pub fn attn_log_scaling_tau(
    positions: DevicePtr,
    out_tau_fp32: DeviceMutPtr,
    num_tokens: i32,
    n_floor: i32,
    alpha: f32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_attn_log_scaling_tau(
            positions.as_typed_ptr::<i32>(),
            out_tau_fp32.as_typed_mut_ptr::<f32>(),
            num_tokens,
            n_floor,
            alpha,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn attn_qr_l2_clip_scale(desc: &OnecatQrClipScaleDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_attn_qr_l2_clip_scale(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_kv_clip_norm_write(
    desc: &OnecatKvClipNormWriteDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_kv_clip_norm_write(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn rel_paged_attention(
    sess: &Session,
    desc: &OnecatRelPagedAttnDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_rel_paged_attention(sess.raw(), desc, stream) })?;
    Ok(())
}

// ============================================================================
// Decode Context Parallelism (DCP): Sharded KV Slot Map, Paged LSE & Combine
// ============================================================================

#[inline]
pub fn attn_dcp_map_slots(desc: &OnecatDcpSlotMapDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_attn_dcp_map_slots(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_dcp_paged_lse(
    sess: &Session,
    desc: &OnecatDcpPagedLseDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_dcp_paged_lse(sess.raw(), desc, stream) })?;
    Ok(())
}

/// Runs sharded DCP attention and defers Split-K reduction when `num_splits > 1` so the caller
/// can fuse Split-K reduce + NVLink pair exchange + LSE combine into a single LL kernel.
#[inline]
pub fn attn_dcp_paged_lse_defer_splitk(
    sess: &Session,
    desc: &OnecatDcpPagedLseDesc,
    stream: OnecatStream,
) -> Result<Option<(crate::DevicePtr, crate::DevicePtr, i32)>> {
    let mut split_o: *const std::ffi::c_void = std::ptr::null();
    let mut split_lse: *const f32 = std::ptr::null();
    let mut num_splits: i32 = 0;
    check(unsafe {
        ffi::onecat_attn_dcp_paged_lse_defer_splitk(
            sess.raw(),
            desc,
            &mut split_o,
            &mut split_lse,
            &mut num_splits,
            stream,
        )
    })?;
    if num_splits > 1 && !split_o.is_null() && !split_lse.is_null() {
        Ok(Some((
            crate::DevicePtr::from_raw(split_o),
            crate::DevicePtr::from_typed(split_lse),
            num_splits,
        )))
    } else {
        Ok(None)
    }
}

#[inline]
pub fn attn_dcp_lse_combine(desc: &OnecatDcpLseCombineDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_attn_dcp_lse_combine(desc, stream) })?;
    Ok(())
}
