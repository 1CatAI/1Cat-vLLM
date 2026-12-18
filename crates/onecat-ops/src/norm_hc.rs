// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Safe wrappers for RMSNorm, activations, HyperConnection (HC/1-hop), and N-gram embed ops.

use std::ffi::c_void;
use std::ptr;

use anyhow::Result;
use onecat_sys::ffi::{
    OnecatHc1HopDesc, OnecatHcCombineDesc, OnecatHcNormDesc, OnecatHcPack1HopDesc,
    OnecatHcPeerPool, OnecatHcPeerReduceDesc, OnecatHcPeerUpMixDesc, OnecatMoeSigmoidTopkDesc,
    OnecatNgramDilatedConvDesc, OnecatNgramGateDesc, OnecatRmsNormDesc, OnecatStatus, OnecatStream,
    OnecatWideResDesc,
};
use onecat_sys::{Comm, Session, check, ffi};

use crate::mem::{DeviceMutPtr, DevicePtr};

pub use crate::mhc::*;

// ============================================================================
// RMSNorm, SwiGLU / SiLU / Sigmoid / Elementwise Add
// ============================================================================

#[inline]
pub fn rms_norm_fp16(desc: &OnecatRmsNormDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_rms_norm_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn fused_add_rms_norm_fp16(desc: &OnecatRmsNormDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_fused_add_rms_norm_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn rms_norm_gated_fp16(desc: &OnecatRmsNormDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_rms_norm_gated_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn silu_and_mul_fp16(
    gate_up: DevicePtr,
    output: DeviceMutPtr,
    num_tokens: i32,
    intermediate_size: i32,
    limit: f32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_silu_and_mul_fp16(
            gate_up.as_ptr(),
            output.as_mut_ptr(),
            num_tokens,
            intermediate_size,
            limit,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn sigmoid_mul_fp16(
    x: DevicePtr,
    gate: DevicePtr,
    output: DeviceMutPtr,
    numel: i64,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_sigmoid_mul_fp16(
            x.as_ptr(),
            gate.as_ptr(),
            output.as_mut_ptr(),
            numel,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn add_fp16(
    a: DevicePtr,
    b: DevicePtr,
    output: DeviceMutPtr,
    numel: i64,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_add_fp16(a.as_ptr(), b.as_ptr(), output.as_mut_ptr(), numel, stream)
    })?;
    Ok(())
}

#[inline]
pub fn silu_scale_fp16(
    x: DevicePtr,
    output: DeviceMutPtr,
    numel: i64,
    scale: f32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_silu_scale_fp16(x.as_ptr(), output.as_mut_ptr(), numel, scale, stream)
    })?;
    Ok(())
}

// ============================================================================
// HyperConnection (HC) Mix / Combine / Packed-M8 / 1-Hop
// ============================================================================

#[inline]
pub fn hc_rms_norm_fp16(desc: &OnecatHcNormDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_hc_rms_norm_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn hc_mix_epilogue_fp16(
    x_normed: DevicePtr,
    gate_logits: DevicePtr,
    out_mixed: DeviceMutPtr,
    num_tokens: i32,
    hc_count: i32,
    hidden_size: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_hc_mix_epilogue_fp16(
            x_normed.as_ptr(),
            gate_logits.as_ptr(),
            out_mixed.as_mut_ptr(),
            num_tokens,
            hc_count,
            hidden_size,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn hc_combine_fp16(desc: &OnecatHcCombineDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_hc_combine_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn hc_combine_rms_norm_fp16(desc: &OnecatHcCombineDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_hc_combine_rms_norm_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn hc_down_silu_inj(
    x_normed: DevicePtr,
    w_down: DevicePtr,
    w_inj: DevicePtr,
    out_lora: DeviceMutPtr,
    out_inj: DeviceMutPtr,
    num_tokens: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_hc_down_silu_inj(
            x_normed.as_ptr(),
            w_down.as_ptr(),
            w_inj.as_ptr(),
            out_lora.as_mut_ptr(),
            out_inj.as_mut_ptr(),
            num_tokens,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn hc_up_mix(
    lora: DevicePtr,
    w_up: DevicePtr,
    x_normed: DevicePtr,
    out_hidden: DeviceMutPtr,
    num_tokens: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_hc_up_mix(
            lora.as_ptr(),
            w_up.as_ptr(),
            x_normed.as_ptr(),
            out_hidden.as_mut_ptr(),
            num_tokens,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn hc_combine_rms_norm_inj_fp16(
    desc: &OnecatHcCombineDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_hc_combine_rms_norm_inj_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn hc_rms_norm_inj_fp16(desc: &OnecatHcNormDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_hc_rms_norm_inj_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn hc_pack_m8_weights(
    w_down: DevicePtr,
    w_inj: DevicePtr,
    dst_down_packed: DeviceMutPtr,
    w_up: DevicePtr,
    dst_up_packed: DeviceMutPtr,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_hc_pack_m8_weights(
            w_down.as_ptr(),
            w_inj.as_ptr(),
            dst_down_packed.as_mut_ptr(),
            w_up.as_ptr(),
            dst_up_packed.as_mut_ptr(),
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn hc_down_silu_inj_m8_packed(
    x_normed: DevicePtr,
    w_down_packed: DevicePtr,
    out_lora: DeviceMutPtr,
    out_inj: DeviceMutPtr,
    num_tokens: i32,
    has_inj: bool,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_hc_down_silu_inj_m8_packed(
            x_normed.as_ptr(),
            w_down_packed.as_ptr(),
            out_lora.as_mut_ptr(),
            out_inj.as_mut_ptr(),
            num_tokens,
            has_inj,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn hc_up_mix_m8_packed(
    lora: DevicePtr,
    w_up_packed: DevicePtr,
    x_normed: DevicePtr,
    out_hidden: DeviceMutPtr,
    num_tokens: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_hc_up_mix_m8_packed(
            lora.as_ptr(),
            w_up_packed.as_ptr(),
            x_normed.as_ptr(),
            out_hidden.as_mut_ptr(),
            num_tokens,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn hc_pack_1hop_fp16_weights(desc: &OnecatHcPack1HopDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_hc_pack_1hop_fp16_weights(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn hc_1hop_ex(desc: &OnecatHc1HopDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_hc_1hop_ex(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn hc_1hop_ar_combine(desc: &OnecatHc1HopDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_hc_1hop_ar_combine(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn hc_1hop(desc: &OnecatHc1HopDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_hc_1hop(desc, stream) })?;
    Ok(())
}

/// Computes `out_fp16[t, c] = (1 / hc_count) * sum_{s=0..hc_count-1} hyper_in[t, s, c]`.
#[inline]
pub fn hc_stream_mean_fp16(
    hyper_in: DevicePtr,
    out_fp16: DeviceMutPtr,
    num_tokens: i32,
    hc_count: i32,
    hidden_size: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_hc_stream_mean_fp16(
            hyper_in.as_ptr(),
            out_fp16.as_mut_ptr(),
            num_tokens,
            hc_count,
            hidden_size,
            stream,
        )
    })?;
    Ok(())
}

// ============================================================================
// N-Gram Per-Layer Embedding Gate & Dilated Conv Ops
// ============================================================================

#[inline]
pub fn ngram_embed_gate_mul_fp16(desc: &OnecatNgramGateDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_ngram_embed_gate_mul_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn ngram_embed_dilated_conv_add_fp16(
    desc: &OnecatNgramDilatedConvDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_ngram_embed_dilated_conv_add_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn ngram_embed_gate_norm_fp16(desc: &OnecatNgramGateDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_ngram_embed_gate_norm_fp16(desc, stream) })?;
    Ok(())
}

// ============================================================================
// Sequence-Parallel NVLink P2P HyperConnection Prefill Peer Pool
// ============================================================================

/// RAII handle for 4-GPU NVLink P2P double-buffered HyperConnection prefill banks.
pub struct HcPeerPool {
    raw: OnecatHcPeerPool,
    max_rows: i32,
}

unsafe impl Send for HcPeerPool {}
unsafe impl Sync for HcPeerPool {}

impl HcPeerPool {
    /// Creates a TP4 NVLink P2P peer pool, returning `Ok(None)` if P2P is unsupported.
    pub fn try_create(
        sess: &Session,
        comm: &Comm,
        max_rows: i32,
        hidden_size: i32,
        stream: OnecatStream,
    ) -> Result<Option<Self>> {
        let mut raw: OnecatHcPeerPool = ptr::null_mut();
        let st = unsafe {
            ffi::onecat_hc_prefill_peer_create(
                sess.raw(),
                comm.raw(),
                max_rows,
                hidden_size,
                stream,
                &mut raw,
            )
        };
        if st == OnecatStatus::ONECAT_ERR_UNSUPPORTED {
            return Ok(None);
        }
        check(st)?;
        let padded = ((max_rows + 3) / 4) * 4;
        Ok(Some(Self {
            raw,
            max_rows: padded,
        }))
    }

    #[inline]
    pub fn max_rows(&self) -> i32 {
        self.max_rows
    }

    /// Returns the current double-buffered RS-IPC slot pointer for direct-to-IPC outputs.
    #[inline]
    pub fn rs_slot_ptr(&self) -> Result<DeviceMutPtr> {
        let mut ptr_out: *mut c_void = ptr::null_mut();
        check(unsafe { ffi::onecat_hc_prefill_peer_rs_slot_ptr(self.raw, &mut ptr_out) })?;
        Ok(DeviceMutPtr::from_raw(ptr_out))
    }

    #[inline]
    pub fn reduce_combine_norm(
        &self,
        desc: &OnecatHcPeerReduceDesc,
        stream: OnecatStream,
    ) -> Result<()> {
        check(unsafe { ffi::onecat_hc_prefill_peer_reduce_combine_norm(self.raw, desc, stream) })?;
        Ok(())
    }

    #[inline]
    pub fn up_mix_allgather(
        &self,
        desc: &OnecatHcPeerUpMixDesc,
        stream: OnecatStream,
    ) -> Result<DevicePtr> {
        let mut ag_ptr: *mut c_void = ptr::null_mut();
        check(unsafe {
            ffi::onecat_hc_prefill_peer_up_mix_allgather(self.raw, desc, &mut ag_ptr, stream)
        })?;
        Ok(DevicePtr::from_raw(ag_ptr))
    }
}

impl Drop for HcPeerPool {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { ffi::onecat_hc_prefill_peer_destroy(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

#[inline]
pub fn wide_res_init_fp16(
    hidden_in: DevicePtr,
    streams_out: DeviceMutPtr,
    num_tokens: i32,
    num_streams: i32,
    hidden_size: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_wide_res_init_fp16(
            hidden_in.as_ptr(),
            streams_out.as_mut_ptr(),
            num_tokens,
            num_streams,
            hidden_size,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn wide_res_write_read_rmsnorm_fp16(
    desc: &OnecatWideResDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_wide_res_write_read_rmsnorm_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn clamped_relu2_fp16(
    input: DevicePtr,
    output: DeviceMutPtr,
    numel: i64,
    clamp_scale: f32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_clamped_relu2_fp16(
            input.as_ptr(),
            output.as_mut_ptr(),
            numel,
            clamp_scale,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn moe_sigmoid_bias_topk_fp32(
    desc: &OnecatMoeSigmoidTopkDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_sigmoid_bias_topk_fp32(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_gate_sigmoid_bias_topk_fp16(
    desc: &OnecatMoeSigmoidTopkDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_gate_sigmoid_bias_topk_fp16(desc, stream) })?;
    Ok(())
}
