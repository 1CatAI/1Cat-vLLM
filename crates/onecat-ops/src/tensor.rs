// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Safe wrappers for embedding lookup, row gather, split/concat, slice copy, and quant prep.

use anyhow::Result;
use onecat_sys::ffi::{
    OnecatConcat5WayDesc, OnecatQuantizeNvfp4Desc, OnecatSliceCopyDesc, OnecatSplit4WayDesc,
    OnecatStream,
};
use onecat_sys::{check, ffi};

use crate::mem::{DeviceMutPtr, DevicePtr};

#[inline]
pub fn fp16_absmax(
    data: DevicePtr,
    numel: i64,
    dev_out_max: DeviceMutPtr,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_fp16_absmax(
            data.as_ptr(),
            numel,
            dev_out_max.as_typed_mut_ptr::<f32>(),
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn quantize_fp16_to_nvfp4_raw(
    desc: &OnecatQuantizeNvfp4Desc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_quantize_fp16_to_nvfp4_raw(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn embedding_lookup_fp16(
    token_ids: DevicePtr,
    embed_table: DevicePtr,
    output: DeviceMutPtr,
    num_tokens: i32,
    hidden_size: i32,
    vocab_size: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_embedding_lookup_fp16(
            token_ids.as_typed_ptr::<i32>(),
            embed_table.as_ptr(),
            output.as_mut_ptr(),
            num_tokens,
            hidden_size,
            vocab_size,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn gather_rows_fp16(
    src: DevicePtr,
    indices: DevicePtr,
    dst: DeviceMutPtr,
    num_seqs: i32,
    stride_rows: i32,
    hidden_size: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_gather_rows_fp16(
            src.as_ptr(),
            indices.as_typed_ptr::<i32>(),
            dst.as_mut_ptr(),
            num_seqs,
            stride_rows,
            hidden_size,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn qpn_gather_rows_fp16(
    src: DevicePtr,
    row_ids: DevicePtr,
    dst: DeviceMutPtr,
    num_rows: i32,
    k: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_qpn_gather_rows_fp16(
            src.as_ptr(),
            row_ids.as_typed_ptr::<i32>(),
            dst.as_mut_ptr(),
            num_rows,
            k,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn split_4way_fp16(desc: &OnecatSplit4WayDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_split_4way_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn concat_2way_fp16(
    a: DevicePtr,
    b: DevicePtr,
    out: DeviceMutPtr,
    num_tokens: i32,
    da: i32,
    db: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_concat_2way_fp16(
            a.as_ptr(),
            b.as_ptr(),
            out.as_mut_ptr(),
            num_tokens,
            da,
            db,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn concat_5way_fp16(desc: &OnecatConcat5WayDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_concat_5way_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn tensor_concat2_fp16(
    src0: DevicePtr,
    src1: DevicePtr,
    dst: DeviceMutPtr,
    num_rows: i32,
    half_cols: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_tensor_concat2_fp16(
            src0.as_ptr(),
            src1.as_ptr(),
            dst.as_mut_ptr(),
            num_rows,
            half_cols,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn tensor_slice_copy_fp16(desc: &OnecatSliceCopyDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_tensor_slice_copy_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn tensor_pack_fp32_to_fp16_scaled(
    src_fp32: DevicePtr,
    dst_fp16: DeviceMutPtr,
    dst_scales: DeviceMutPtr,
    num_rows: i32,
    cols: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_tensor_pack_fp32_to_fp16_scaled(
            src_fp32.as_typed_ptr::<f32>(),
            dst_fp16.as_mut_ptr(),
            dst_scales.as_typed_mut_ptr::<f32>(),
            num_rows,
            cols,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn tensor_unpack_fp16_scaled_to_fp32(
    src_fp16: DevicePtr,
    src_scales: DevicePtr,
    dst_fp32: DeviceMutPtr,
    num_rows: i32,
    cols: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_tensor_unpack_fp16_scaled_to_fp32(
            src_fp16.as_ptr(),
            src_scales.as_typed_ptr::<f32>(),
            dst_fp32.as_typed_mut_ptr::<f32>(),
            num_rows,
            cols,
            stream,
        )
    })?;
    Ok(())
}
