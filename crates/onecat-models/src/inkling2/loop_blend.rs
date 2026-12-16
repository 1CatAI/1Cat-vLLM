// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Inkling-2 Loop Controller Blend Dispatch (Sub-step 1B, ref only).
//
// Two paths, both preserving the legacy FP16/FP32 rounding boundaries and
// CUDA-graph safe:
//   - `Legacy`: per-stream pair_norm -> down GEMM -> gain/forget GEMM ->
//     blend_norm reference path.
//   - `Reference`: one batched multi-stream pair_norm launch, per-stream down /
//     gain-forget `gemm_fp16` GEMMs into `[S, T, *]` scratch, then one batched
//     multi-stream blend_norm launch. Semantics are bitwise identical to Legacy.
//
// Both paths use only pre-existing C ABI entry points, so this is ABI-neutral.

use anyhow::Result;
use onecat_ops::linear as ops_linear;
use onecat_ops::ssm as ops_ssm;
use onecat_ops::{
    DeviceMutPtr, DevicePtr, OnecatGemmFp16Desc, OnecatLoopControllerDesc, OnecatStream, Session,
};

use super::types::LoopControllerWeights;
use super::{Inkling2Rank, LoopBlendMode};

impl Inkling2Rank {
    /// Runs low-rank `tanh` loop message controller blending for streams
    /// `stream_start..stream_start + num_streams`, writing normalized FP16 `[num_streams, T, H]`
    /// into `out_fp16` (exact `v1.6.1:loop.py::Inkling2LoopDecoderLayer::blend`).
    ///
    /// Dispatches between the legacy per-stream reference path and the batched
    /// multi-stream reference path (`ref`). Both preserve the legacy FP16/FP32
    /// rounding boundaries and are CUDA-graph safe.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_loop_controller_blend(
        &self,
        sess: &Session,
        ctrl: &LoopControllerWeights,
        gate_rank: i32,
        stream_start: usize,
        num_streams: usize,
        dest_fp32: DevicePtr,
        num_dest_streams: i32,
        msg_fp32: DevicePtr,
        norm_weight: DevicePtr,
        num_norm_streams: i32,
        out_fp16: DeviceMutPtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        match self.loop_blend_mode {
            LoopBlendMode::Legacy => self.run_loop_controller_blend_legacy(
                sess,
                ctrl,
                gate_rank,
                stream_start,
                num_streams,
                dest_fp32,
                num_dest_streams,
                msg_fp32,
                norm_weight,
                num_norm_streams,
                out_fp16,
                num_tokens,
                stream,
            ),
            LoopBlendMode::Reference => self.run_loop_controller_blend_reference(
                sess,
                ctrl,
                gate_rank,
                stream_start,
                num_streams,
                dest_fp32,
                num_dest_streams,
                msg_fp32,
                norm_weight,
                num_norm_streams,
                out_fp16,
                num_tokens,
                stream,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_loop_controller_blend_legacy(
        &self,
        sess: &Session,
        ctrl: &LoopControllerWeights,
        gate_rank: i32,
        stream_start: usize,
        num_streams: usize,
        dest_fp32: DevicePtr,
        num_dest_streams: i32,
        msg_fp32: DevicePtr,
        norm_weight: DevicePtr,
        num_norm_streams: i32,
        out_fp16: DeviceMutPtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let h = self.hidden_size;
        let h_usize = h as usize;
        let r = gate_rank as usize;
        let tok_f32_bytes = (num_tokens as usize) * h_usize * 4;
        let tok_f16_bytes = (num_tokens as usize) * h_usize * 2;
        let norm_row_bytes = h_usize * 2;
        let down_stream_bytes = r * (2 * h_usize) * 2;
        let gf_stream_bytes = (2 * h_usize) * r * 2;

        for s in 0..num_streams {
            let si = stream_start + s;
            let ds = if num_dest_streams == 1 { 0 } else { s };
            let ns = if num_norm_streams == 1 { 0 } else { s };
            let d_s = dest_fp32.byte_add(ds * tok_f32_bytes);
            let m_s = msg_fp32.byte_add(s * tok_f32_bytes);
            let n_s = norm_weight.byte_add(ns * norm_row_bytes);
            let o_s = out_fp16.byte_add(s * tok_f16_bytes);

            ops_ssm::loop_controller_pair_norm(
                &OnecatLoopControllerDesc {
                    dest_fp32: d_s.as_typed_ptr::<f32>(),
                    msg_fp32: m_s.as_typed_ptr::<f32>(),
                    output_fp16: self.d_ctrl_pair.as_mut_ptr(),
                    num_streams: 1,
                    num_dest_streams: 1,
                    num_norm_streams: 1,
                    num_tokens,
                    hidden_size: h,
                    eps: 1e-6,
                    norm_eps: self.rms_eps,
                    ..Default::default()
                },
                stream,
            )?;
            ops_linear::gemm_fp16(
                sess,
                &OnecatGemmFp16Desc {
                    a: self.d_ctrl_pair.as_ptr(),
                    b: ctrl.down_weight.byte_add(si * down_stream_bytes).as_ptr(),
                    bias: std::ptr::null(),
                    c: self.d_ctrl_mid.as_mut_ptr(),
                    m: num_tokens,
                    n: gate_rank,
                    k: 2 * h,
                    alpha: 1.0,
                    beta: 0.0,
                    out_fp32: false,
                    accumulate_fp32: true,
                },
                stream,
            )?;
            ops_linear::gemm_fp16(
                sess,
                &OnecatGemmFp16Desc {
                    a: self.d_ctrl_mid.as_ptr(),
                    b: ctrl
                        .gain_forget_weight
                        .byte_add(si * gf_stream_bytes)
                        .as_ptr(),
                    bias: std::ptr::null(),
                    c: self.d_ctrl_gf.as_mut_ptr(),
                    m: num_tokens,
                    n: 2 * h,
                    k: gate_rank,
                    alpha: 1.0,
                    beta: 0.0,
                    out_fp32: true,
                    accumulate_fp32: true,
                },
                stream,
            )?;
            ops_ssm::loop_controller_blend_norm(
                &OnecatLoopControllerDesc {
                    dest_fp32: d_s.as_typed_ptr::<f32>(),
                    msg_fp32: m_s.as_typed_ptr::<f32>(),
                    gain_forget_fp32: self.d_ctrl_gf.as_ptr() as *const f32,
                    norm_weight: n_s.as_ptr(),
                    output_fp16: o_s.as_mut_ptr(),
                    num_streams: 1,
                    num_dest_streams: 1,
                    num_norm_streams: 1,
                    num_tokens,
                    hidden_size: h,
                    eps: 1e-6,
                    norm_eps: self.rms_eps,
                },
                stream,
            )?;
        }
        Ok(())
    }

    /// Sub-step 1B batched reference: one multi-stream pair_norm launch, per-stream
    /// down/gain-forget GEMMs into `[S, T, *]` scratch, and one multi-stream
    /// blend_norm launch. Semantics are bitwise identical to the per-stream legacy
    /// path (same FP16 normalized input, rank-64 intermediate, FP32 gain/forget
    /// and blend math, final FP16 store).
    #[allow(clippy::too_many_arguments)]
    fn run_loop_controller_blend_reference(
        &self,
        sess: &Session,
        ctrl: &LoopControllerWeights,
        gate_rank: i32,
        stream_start: usize,
        num_streams: usize,
        dest_fp32: DevicePtr,
        num_dest_streams: i32,
        msg_fp32: DevicePtr,
        norm_weight: DevicePtr,
        num_norm_streams: i32,
        out_fp16: DeviceMutPtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let h = self.hidden_size;
        let h_usize = h as usize;
        let r = gate_rank as usize;
        let tok_f32_bytes = (num_tokens as usize) * h_usize * 4;
        let tok_f16_bytes = (num_tokens as usize) * h_usize * 2;
        let down_stream_bytes = r * (2 * h_usize) * 2;
        let gf_stream_bytes = (2 * h_usize) * r * 2;
        let pair_out_stream_bytes = 2 * tok_f16_bytes;
        let gf_out_stream_bytes = 2 * tok_f32_bytes;
        let mid_stream_bytes = (num_tokens as usize) * r * 2;
        let s_count = num_streams as i32;

        ops_ssm::loop_controller_pair_norm(
            &OnecatLoopControllerDesc {
                dest_fp32: dest_fp32.as_typed_ptr::<f32>(),
                msg_fp32: msg_fp32.as_typed_ptr::<f32>(),
                gain_forget_fp32: std::ptr::null(),
                norm_weight: std::ptr::null(),
                output_fp16: self.d_ctrl_pair.as_mut_ptr(),
                num_streams: s_count,
                num_dest_streams,
                num_norm_streams: if num_norm_streams == 1 { 1 } else { s_count },
                num_tokens,
                hidden_size: h,
                eps: 1e-6,
                norm_eps: self.rms_eps,
            },
            stream,
        )?;
        for s in 0..num_streams {
            let si = stream_start + s;
            ops_linear::gemm_fp16(
                sess,
                &OnecatGemmFp16Desc {
                    a: self.d_ctrl_pair.offset_ptr(s * pair_out_stream_bytes),
                    b: ctrl.down_weight.byte_add(si * down_stream_bytes).as_ptr(),
                    bias: std::ptr::null(),
                    c: self.d_ctrl_mid.offset_mut_ptr(s * mid_stream_bytes),
                    m: num_tokens,
                    n: gate_rank,
                    k: 2 * h,
                    alpha: 1.0,
                    beta: 0.0,
                    out_fp32: false,
                    accumulate_fp32: true,
                },
                stream,
            )?;
            ops_linear::gemm_fp16(
                sess,
                &OnecatGemmFp16Desc {
                    a: self.d_ctrl_mid.offset_ptr(s * mid_stream_bytes),
                    b: ctrl
                        .gain_forget_weight
                        .byte_add(si * gf_stream_bytes)
                        .as_ptr(),
                    bias: std::ptr::null(),
                    c: self.d_ctrl_gf.offset_mut_ptr(s * gf_out_stream_bytes),
                    m: num_tokens,
                    n: 2 * h,
                    k: gate_rank,
                    alpha: 1.0,
                    beta: 0.0,
                    out_fp32: true,
                    accumulate_fp32: true,
                },
                stream,
            )?;
        }
        ops_ssm::loop_controller_blend_norm(
            &OnecatLoopControllerDesc {
                dest_fp32: dest_fp32.as_typed_ptr::<f32>(),
                msg_fp32: msg_fp32.as_typed_ptr::<f32>(),
                gain_forget_fp32: self.d_ctrl_gf.as_ptr() as *const f32,
                norm_weight: norm_weight.as_ptr(),
                output_fp16: out_fp16.as_mut_ptr(),
                num_streams: s_count,
                num_dest_streams,
                num_norm_streams,
                num_tokens,
                hidden_size: h,
                eps: 1e-6,
                norm_eps: self.rms_eps,
            },
            stream,
        )?;
        Ok(())
    }
}
