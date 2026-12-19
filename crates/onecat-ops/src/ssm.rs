// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Safe wrappers for GDN delta-rule and sconv/residual-blend ops.

use anyhow::Result;
use onecat_sys::ffi::{
    OnecatAttnResStackDesc, OnecatGdnSplitDesc, OnecatGdnStepDesc, OnecatGdnVerify3In1Desc,
    OnecatGdpStepDesc, OnecatLoopControllerDesc, OnecatSconvDynamicDesc, OnecatSconvResidualDesc,
    OnecatSconvStepDesc, OnecatStream,
};
use onecat_sys::{Session, check, ffi};

use crate::mem::{DeviceMutPtr, DevicePtr};

#[inline]
pub fn gdn_forward(sess: &Session, desc: &OnecatGdnStepDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_gdn_forward(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn gdn_forward_vk(
    sess: &Session,
    desc: &OnecatGdnStepDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_gdn_forward_vk(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn gdn_split_qkvz_ba(desc: &OnecatGdnSplitDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_gdn_split_qkvz_ba(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn gdn_verify_fused_3in1(
    sess: &Session,
    desc: &OnecatGdnVerify3In1Desc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_gdn_verify_fused_3in1(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn ssm_gdn_sigmoid_gate_fp16(
    out_inout: DeviceMutPtr,
    z: DevicePtr,
    numel: i64,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_ssm_gdn_sigmoid_gate_fp16(out_inout.as_mut_ptr(), z.as_ptr(), numel, stream)
    })?;
    Ok(())
}

#[inline]
pub fn sconv_forward(
    sess: &Session,
    desc: &OnecatSconvStepDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_sconv_forward(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_res_blend_fp16(
    prev: DevicePtr,
    cur: DevicePtr,
    alpha: DevicePtr,
    out: DeviceMutPtr,
    num_tokens: i32,
    hidden_size: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_attn_res_blend_fp16(
            prev.as_ptr(),
            cur.as_ptr(),
            alpha.as_ptr(),
            out.as_mut_ptr(),
            num_tokens,
            hidden_size,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn sconv_residual_forward(
    sess: &Session,
    desc: &OnecatSconvResidualDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_sconv_residual_forward(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn sconv_residual_verify(
    sess: &Session,
    desc: &OnecatSconvResidualDesc,
    out_state_slots: DevicePtr,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_sconv_residual_verify(
            sess.raw(),
            desc,
            out_state_slots.as_typed_ptr::<i32>(),
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn sconv_dynamic_forward(
    sess: &Session,
    desc: &OnecatSconvDynamicDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_sconv_dynamic_forward(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn sconv_dynamic_verify(
    sess: &Session,
    desc: &OnecatSconvDynamicDesc,
    out_state_slots: DevicePtr,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_sconv_dynamic_verify(
            sess.raw(),
            desc,
            out_state_slots.as_typed_ptr::<i32>(),
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn attn_res_stack_mix(desc: &OnecatAttnResStackDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_attn_res_stack_mix(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn loop_controller_pair_norm(
    desc: &OnecatLoopControllerDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_loop_controller_pair_norm(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn loop_controller_blend_norm(
    desc: &OnecatLoopControllerDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_loop_controller_blend_norm(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn gdp_forward(sess: &Session, desc: &OnecatGdpStepDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_gdp_forward(sess.raw(), desc, stream) })?;
    Ok(())
}
