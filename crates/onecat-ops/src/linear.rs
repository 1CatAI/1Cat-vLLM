// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Safe wrappers for SM70 FP16, FP8, NVFP4, INT8-QPN8, and INT4-QPN4 GEMM/repack ops.

use std::ffi::c_void;

use anyhow::{Result, bail};
use onecat_sys::ffi::{
    OnecatDequantNvfp4Desc, OnecatDequantWna16Desc, OnecatGemmFp8Desc, OnecatGemmFp16Desc,
    OnecatGemmFp16HmmaDesc, OnecatGemmFp16M8PackedDesc, OnecatGemmFp16MultiDesc,
    OnecatGemmGgufDesc, OnecatGemmInt8Qpn8Desc, OnecatGemmNvfp4Desc, OnecatGemmWna16Desc,
    OnecatGgmlType, OnecatNvfp4DirectPushDesc, OnecatNvfp4QkvzBaDesc, OnecatNvfp4Qpn2ExDesc,
    OnecatNvfp4Qpn2Split4Desc, OnecatStream,
};
use onecat_sys::{Session, check, ffi};

use crate::mem::{DeviceMutPtr, DevicePtr};

pub use crate::lm_head::*;
pub use crate::tensor::*;
pub use onecat_sys::ffi::{OnecatDenseLinearExDesc, OnecatGemmBf16Desc, OnecatLoraBgmvDesc};

/// Typed parameter bundle for WNA16 QPN repacking.
#[derive(Debug, Copy, Clone)]
pub struct Wna16RepackArgs {
    pub src_qweight: DevicePtr,
    pub src_scales: DevicePtr,
    pub src_qzeros: DevicePtr,
    pub dst_qweight: DeviceMutPtr,
    pub dst_scales: DeviceMutPtr,
    pub dst_qzeros: DeviceMutPtr,
    pub n: i32,
    pub k: i32,
    pub bits: i32,
    pub group_size: i32,
    pub has_zero_point: bool,
    pub zeros_are_fp16: bool,
}

// ============================================================================
// Descriptor-Based GEMM & Quantization Repack / Dequant
// ============================================================================

#[inline]
pub fn gemm_fp16(sess: &Session, desc: &OnecatGemmFp16Desc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_gemm_fp16(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn gemm_nvfp4(sess: &Session, desc: &OnecatGemmNvfp4Desc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_gemm_nvfp4(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn gemm_fp8(sess: &Session, desc: &OnecatGemmFp8Desc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_gemm_fp8(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn gemm_fp8_grouped2_sm70(
    sess: &Session,
    desc: &OnecatGemmFp8Desc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_gemm_fp8_grouped2_sm70(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn gemm_wna16(sess: &Session, desc: &OnecatGemmWna16Desc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_gemm_wna16(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn repack_wna16_to_qpn(
    sess: &Session,
    args: &Wna16RepackArgs,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_repack_wna16_to_qpn(
            sess.raw(),
            args.src_qweight.as_ptr(),
            args.src_scales.as_ptr(),
            args.src_qzeros.as_ptr(),
            args.dst_qweight.as_mut_ptr(),
            args.dst_scales.as_mut_ptr(),
            args.dst_qzeros.as_mut_ptr(),
            args.n,
            args.k,
            args.bits,
            args.group_size,
            args.has_zero_point,
            args.zeros_are_fp16,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn dequant_wna16_to_fp16(
    sess: &Session,
    desc: &OnecatDequantWna16Desc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_dequant_wna16_to_fp16(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn gguf_quantize_q8_1(
    input_fp16: DevicePtr,
    out_q8_1: DeviceMutPtr,
    m: i32,
    k: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_gguf_quantize_q8_1(input_fp16.as_ptr(), out_q8_1.as_mut_ptr(), m, k, stream)
    })?;
    Ok(())
}

#[inline]
pub fn gemm_gguf(sess: &Session, desc: &OnecatGemmGgufDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_gemm_gguf(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn gemm_bf16(sess: &Session, desc: &OnecatGemmBf16Desc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_gemm_bf16_forward(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn dense_linear_ex(
    sess: &Session,
    desc: &OnecatDenseLinearExDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_dense_linear_ex(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn dequant_gguf_to_fp16(
    weight: DevicePtr,
    out_fp16: DeviceMutPtr,
    n: i32,
    k: i32,
    ggml_type: OnecatGgmlType,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_dequant_gguf_to_fp16(
            weight.as_ptr(),
            out_fp16.as_mut_ptr(),
            n,
            k,
            ggml_type,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn repack_nvfp4_to_qpn2(
    sess: &Session,
    raw_codes: DevicePtr,
    raw_scales: DevicePtr,
    out_qpn2_codes: DeviceMutPtr,
    out_qpn2_scales: DeviceMutPtr,
    shape: (i32, i32),
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_repack_nvfp4_to_qpn2(
            sess.raw(),
            raw_codes.as_ptr(),
            raw_scales.as_ptr(),
            out_qpn2_codes.as_mut_ptr(),
            out_qpn2_scales.as_mut_ptr(),
            shape.0,
            shape.1,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn dequant_nvfp4_to_fp16(
    sess: &Session,
    desc: &OnecatDequantNvfp4Desc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_dequant_nvfp4_to_fp16(sess.raw(), desc, stream) })?;
    Ok(())
}

// ============================================================================
// Specialized SM70 FP16 / NVFP4 / INT8-QPN8 / INT4-QPN4 GEMMs & Packers
// ============================================================================

#[inline]
pub fn nvfp4_gemm_qpn2_ex(
    sess: &Session,
    desc: &OnecatNvfp4Qpn2ExDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_nvfp4_gemm_qpn2_ex(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn nvfp4_gemm_direct_push(
    sess: &Session,
    desc: &OnecatNvfp4DirectPushDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_nvfp4_gemm_direct_push(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn nvfp4_gemm_qkvz_ba_m8(
    sess: &Session,
    desc: &OnecatNvfp4QkvzBaDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_nvfp4_gemm_qkvz_ba_m8(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn nvfp4_gemm_qpn2_split4(
    sess: &Session,
    desc: &OnecatNvfp4Qpn2Split4Desc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_nvfp4_gemm_qpn2_split4(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn gemm_fp16_hmma_sm70(
    sess: &Session,
    desc: &OnecatGemmFp16HmmaDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_gemm_fp16_hmma_sm70(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn gemm_fp16_multi5_sm70(desc: &OnecatGemmFp16MultiDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_gemm_fp16_multi5_sm70(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn fp16_pack_m8_concat(
    srcs: &[DevicePtr],
    n_list: &[i32],
    dst_packed: DeviceMutPtr,
    k: i32,
    tile: i32,
    stream: OnecatStream,
) -> Result<()> {
    if srcs.len() != n_list.len() {
        bail!(
            "fp16_pack_m8_concat slice length mismatch: srcs={}, n_list={}",
            srcs.len(),
            n_list.len()
        );
    }
    check(unsafe {
        ffi::onecat_fp16_pack_m8_concat(
            srcs.as_ptr() as *const *const c_void,
            n_list.as_ptr(),
            n_list.len() as i32,
            dst_packed.as_mut_ptr(),
            k,
            tile,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn gemm_fp16_m8_packed(desc: &OnecatGemmFp16M8PackedDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_gemm_fp16_m8_packed(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn gemm_fp16_m8_packed_split(
    desc: &OnecatGemmFp16M8PackedDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_gemm_fp16_m8_packed_split(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn int8_qpn8_quant_pack_fp16(
    srcs: &[DevicePtr],
    n_list: &[i32],
    dst_codes: DeviceMutPtr,
    dst_scales_f16: DeviceMutPtr,
    k: i32,
    stream: OnecatStream,
) -> Result<()> {
    if srcs.len() != n_list.len() {
        bail!(
            "int8_qpn8_quant_pack_fp16 slice length mismatch: srcs={}, n_list={}",
            srcs.len(),
            n_list.len()
        );
    }
    check(unsafe {
        ffi::onecat_int8_qpn8_quant_pack_fp16(
            srcs.as_ptr() as *const *const c_void,
            n_list.as_ptr(),
            n_list.len() as i32,
            dst_codes.as_mut_ptr(),
            dst_scales_f16.as_mut_ptr(),
            k,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn gemm_int8_qpn8_sm70(desc: &OnecatGemmInt8Qpn8Desc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_gemm_int8_qpn8_sm70(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn gemm_int4_qpn4_sm70(desc: &OnecatGemmInt8Qpn8Desc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_gemm_int4_qpn4_sm70(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn int4_qpn4_quant_pack_fp16(
    src_fp16: DevicePtr,
    dst_codes: DeviceMutPtr,
    dst_scales_f16: DeviceMutPtr,
    n: i32,
    k: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_int4_qpn4_quant_pack_fp16(
            src_fp16.as_ptr(),
            dst_codes.as_mut_ptr(),
            dst_scales_f16.as_mut_ptr(),
            n,
            k,
            stream,
        )
    })?;
    Ok(())
}

/// Apply dynamic multi-tenant FP16 LoRA adapters in-place (`output += scale * (x @ A^T) @ B^T`).
#[inline]
pub fn lora_bgmv_add_fp16(desc: &OnecatLoraBgmvDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_lora_bgmv_add_fp16(desc, stream) })?;
    Ok(())
}
