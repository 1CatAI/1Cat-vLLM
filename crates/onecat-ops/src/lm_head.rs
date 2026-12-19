// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Safe wrappers for LM-Head, bounded INT8/INT4/NVFP4 argmax, and ID remap ops.

use anyhow::Result;
use onecat_sys::ffi::{
    OnecatBoundedLmHeadDesc, OnecatLmHeadQpnDesc, OnecatNvfp4ArgmaxRemapDesc, OnecatStream,
};
use onecat_sys::{Session, check, ffi};

use crate::mem::{DeviceMutPtr, DevicePtr};

#[inline]
pub fn argmax_fp16(
    logits: DevicePtr,
    out_token_ids: DeviceMutPtr,
    batch_size: i32,
    vocab_size: i32,
    logits_fp32: bool,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_argmax_fp16(
            logits.as_ptr(),
            out_token_ids.as_typed_mut_ptr::<i32>(),
            batch_size,
            vocab_size,
            logits_fp32,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn local_argmax_fp16(
    logits: DevicePtr,
    out_max_vals: DeviceMutPtr,
    out_max_ids: DeviceMutPtr,
    batch_size: i32,
    local_vocab_size: i32,
    vocab_offset: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_local_argmax_fp16(
            logits.as_ptr(),
            out_max_vals.as_typed_mut_ptr::<f32>(),
            out_max_ids.as_typed_mut_ptr::<i32>(),
            batch_size,
            local_vocab_size,
            vocab_offset,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn reduce_local_argmax(
    gathered_vals: DevicePtr,
    gathered_ids: DevicePtr,
    out_token_ids: DeviceMutPtr,
    world_size: i32,
    batch_size: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_reduce_local_argmax(
            gathered_vals.as_typed_ptr::<f32>(),
            gathered_ids.as_typed_ptr::<i32>(),
            out_token_ids.as_typed_mut_ptr::<i32>(),
            world_size,
            batch_size,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn remap_ids_i32(
    ids: DeviceMutPtr,
    vocab_map: DevicePtr,
    count: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_remap_ids_i32(
            ids.as_typed_mut_ptr::<i32>(),
            vocab_map.as_typed_ptr::<i32>(),
            count,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn quantize_fp16_to_int8_g128_bounded(
    w_fp16: DevicePtr,
    w_i8: DeviceMutPtr,
    s_g128_fp16: DeviceMutPtr,
    e_row_l2: DeviceMutPtr,
    n: i32,
    k: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_quantize_fp16_to_int8_g128_bounded(
            w_fp16.as_ptr(),
            w_i8.as_mut_ptr(),
            s_g128_fp16.as_mut_ptr(),
            e_row_l2.as_typed_mut_ptr::<f32>(),
            n,
            k,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn bounded_int8_lm_head_phase1(
    desc: &OnecatBoundedLmHeadDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_bounded_int8_lm_head_phase1(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn bounded_int8_lm_head_phase2(
    desc: &OnecatBoundedLmHeadDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_bounded_int8_lm_head_phase2(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn local_argmax_remap_fp16(
    logits: DevicePtr,
    vocab_map: DevicePtr,
    out_packed: DeviceMutPtr,
    num_rows: i32,
    vocab_local: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_local_argmax_remap_fp16(
            logits.as_ptr(),
            vocab_map.as_typed_ptr::<i32>(),
            out_packed.as_mut_ptr(),
            num_rows,
            vocab_local,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn reduce_packed_argmax(
    gather_packed: DevicePtr,
    out_ids: DeviceMutPtr,
    tp_size: i32,
    num_rows: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_reduce_packed_argmax(
            gather_packed.as_ptr(),
            out_ids.as_typed_mut_ptr::<i32>(),
            tp_size,
            num_rows,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn nvfp4_gemm_qpn2_m1_argmax_remap(
    sess: &Session,
    desc: &OnecatNvfp4ArgmaxRemapDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_nvfp4_gemm_qpn2_m1_argmax_remap(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn lm_head_int8_qpn8_argmax_sm70(
    desc: &OnecatLmHeadQpnDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_lm_head_int8_qpn8_argmax_sm70(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn lm_head_int8_qpn8_certify_fp16_sm70(
    desc: &OnecatLmHeadQpnDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_lm_head_int8_qpn8_certify_fp16_sm70(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn lm_head_int8_qpn8_hot_argmax_sm70(
    desc: &OnecatLmHeadQpnDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_lm_head_int8_qpn8_hot_argmax_sm70(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn lm_head_int4_qpn4_argmax_sm70(
    desc: &OnecatLmHeadQpnDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_lm_head_int4_qpn4_argmax_sm70(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn lm_head_int4_qpn4_hot_argmax_sm70(
    desc: &OnecatLmHeadQpnDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_lm_head_int4_qpn4_hot_argmax_sm70(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn lm_head_int4_qpn4_certify_fp16_sm70(
    desc: &OnecatLmHeadQpnDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_lm_head_int4_qpn4_certify_fp16_sm70(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn lm_head_int4_qpn4_topk_sm70(
    desc: &OnecatLmHeadQpnDesc,
    top_k: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_lm_head_int4_qpn4_topk_sm70(desc, top_k, stream) })?;
    Ok(())
}

/// Packed top-64 per row for sampling: INT4 logits (left in `coarse_logits`) choose up to 256
/// candidates and exact FP16 products rank them. The probe slot bounds every token left out.
#[inline]
pub fn lm_head_int4_qpn4_sampled_topk_sm70(
    desc: &OnecatLmHeadQpnDesc,
    coarse_logits: DeviceMutPtr,
    out_packed: DeviceMutPtr,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_lm_head_int4_qpn4_sampled_topk_sm70(
            desc,
            coarse_logits.as_mut_ptr(),
            out_packed.as_mut_ptr(),
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn lm_head_int8_qpn8_topk_sm70(
    desc: &OnecatLmHeadQpnDesc,
    top_k: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_lm_head_int8_qpn8_topk_sm70(desc, top_k, stream) })?;
    Ok(())
}
