// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Safe Rust wrappers for L2 Pure-SM70 Vision Tower kernels.
//
// Exposes typed descriptor and `DevicePtr` / `DeviceMutPtr` entrypoints for all 7
// `onecat_vision_*` C ABI operations so `crates/onecat-vision/` runs end-to-end ViTs
// with zero `unsafe`.

use anyhow::Result;
use onecat_sys::ffi::{
    OnecatStream, OnecatVisionLayerNormDesc, OnecatVisionPatchifyDesc, OnecatVisionRope2dDesc,
    OnecatVisionSdpaDesc, OnecatVisionSpatialMergeDesc,
};
use onecat_sys::{check, ffi};

use crate::mem::{DeviceMutPtr, DevicePtr};

/// Converts packed uint8 RGB patch pixels into FP16 normalized patch vectors.
#[inline]
pub fn normalize_patchify_fp16(
    desc: &OnecatVisionPatchifyDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_vision_normalize_patchify_fp16(desc, stream) })?;
    Ok(())
}

/// Exact FP32-accumulated LayerNorm on FP16 tokens with optional fused residual add and bias.
#[inline]
pub fn layernorm_fp16(desc: &OnecatVisionLayerNormDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_vision_layernorm_fp16(desc, stream) })?;
    Ok(())
}

/// Fast exact tanh-approx GELU activation on `[numel]` FP16 (supports in-place & out-of-place).
#[inline]
pub fn gelu_fp16(
    input: DevicePtr,
    output: DeviceMutPtr,
    numel: i64,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_vision_gelu_fp16(input.as_ptr(), output.as_mut_ptr(), numel, stream)
    })?;
    Ok(())
}

/// Applies 2D Rotary Position Embedding in-place to `q_inout` and optional `k_inout`.
#[inline]
pub fn rope_2d_fp16(desc: &OnecatVisionRope2dDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_vision_rope_2d_fp16(desc, stream) })?;
    Ok(())
}

/// Variable-length multi-image Flash-style Vision Self-Attention (bidirectional, FP32 softmax).
#[inline]
pub fn varlen_sdpa_fp16(desc: &OnecatVisionSdpaDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_vision_varlen_sdpa_fp16(desc, stream) })?;
    Ok(())
}

/// Spatial patch merger (`[num_patches, hidden_size]` -> `[num_patches/(m*m), m*m*hidden_size]`).
#[inline]
pub fn spatial_merge_fp16(desc: &OnecatVisionSpatialMergeDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_vision_spatial_merge_fp16(desc, stream) })?;
    Ok(())
}

/// Scatters projected vision embeddings `[num_vision_tokens, hidden_size]` FP16 into
/// `text_embeds_inout` `[num_text_tokens, hidden_size]` FP16 at `vision_positions`.
#[inline]
pub fn scatter_embed_fp16(
    vision_embeds: DevicePtr,
    vision_positions: DevicePtr,
    text_embeds_inout: DeviceMutPtr,
    num_vision_tokens: i32,
    num_text_tokens: i32,
    hidden_size: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_vision_scatter_embed_fp16(
            vision_embeds.as_ptr(),
            vision_positions.as_typed_ptr::<i32>(),
            text_embeds_inout.as_mut_ptr(),
            num_vision_tokens,
            num_text_tokens,
            hidden_size,
            stream,
        )
    })?;
    Ok(())
}

/// Fused LayerScale + residual add: `residual_inout[t, d] += gamma[d] * x[t, d]` (FP32 acc).
#[inline]
pub fn layerscale_add_fp16(
    residual_inout: DeviceMutPtr,
    x: DevicePtr,
    gamma: DevicePtr,
    num_tokens: i32,
    hidden_size: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_vision_layerscale_add_fp16(
            residual_inout.as_mut_ptr(),
            x.as_ptr(),
            gamma.as_ptr(),
            num_tokens,
            hidden_size,
            stream,
        )
    })?;
    Ok(())
}
