// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Inkling-2 Short-Conv1D (static residual, global dynamic, legacy) & prefix state copy.

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::ssm as ops_ssm;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatSconvDynamicDesc, OnecatSconvResidualDesc,
    OnecatSconvStepDesc, OnecatSplit4WayDesc, OnecatStream, Session,
};

use crate::blocks::{forward_linear_opt_bias, require_comm};

use super::Inkling2Rank;
use super::types::{AttnResBlend, SConvMixerWeights, SConvOpKind, SConvOpWeights};

/// Per-token SConv branching metadata during multi-token speculative verify.
pub(super) struct VerifySconvCtx<'a> {
    pub(super) actual_b: usize,
    pub(super) k1: usize,
    pub(super) in_slots: &'a [i32],
    pub(super) out_slots: &'a [i32],
}

impl Inkling2Rank {
    pub(super) fn zero_sconv_slots(&self, slots: &[i32], stream: OnecatStream) -> Result<()> {
        if slots.is_empty() || self.sconv_states.is_empty() {
            return Ok(());
        }
        let max_slots = self.usable_state_slots + 1 + self.num_prefix_state_slots;
        for &slot in slots {
            if slot < 0 || (slot as usize) >= max_slots {
                continue;
            }
            let s = slot as usize;
            for st in &self.sconv_states {
                if st.slot_bytes > 0 {
                    let dst = DeviceMutPtr::from_buf_offset(&st.conv_state, s * st.slot_bytes);
                    ops_mem::memset_async(dst, 0, st.slot_bytes, stream)?;
                }
            }
        }
        Ok(())
    }

    /// Copies all persistent sconv states across `(src_slot, dst_slot)` pairs for prefix caching.
    pub(super) fn copy_sconv_state_slots(
        &self,
        copies: &[(i32, i32)],
        stream: OnecatStream,
    ) -> Result<()> {
        if copies.is_empty() || self.sconv_states.is_empty() {
            return Ok(());
        }
        let total = self.usable_state_slots + 1 + self.num_prefix_state_slots;
        for &(src, dst) in copies {
            if src == dst || src < 0 || dst < 0 {
                continue;
            }
            let (su, du) = (src as usize, dst as usize);
            if su >= total || du >= total {
                continue;
            }
            for st in &self.sconv_states {
                if st.slot_bytes > 0 {
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf_offset(&st.conv_state, du * st.slot_bytes),
                        DevicePtr::from_buf_offset(&st.conv_state, su * st.slot_bytes),
                        st.slot_bytes,
                        stream,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Executes one Inkling-2 Short-Conv1D op (residual-scaled static, global dynamic, or legacy)
    /// for a given loop `pass_idx`, supporting optional fused `residual`/`addend` and verify branching.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_sconv_op_ext(
        &self,
        sess: &Session,
        op: &SConvOpWeights,
        pass_idx: usize,
        input: DevicePtr,
        dyn_in: DevicePtr,
        residual: DevicePtr,
        addend: DevicePtr,
        output: DeviceMutPtr,
        num_seqs: i32,
        num_tokens: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        verify_sconv: Option<&VerifySconvCtx<'_>>,
        stream: OnecatStream,
    ) -> Result<()> {
        let st = &self.sconv_states[op.state_idx(pass_idx)];
        let dyn_ptr = match &op.kind {
            SConvOpKind::Dynamic { weight_proj, .. } => {
                weight_proj.forward(
                    sess,
                    dyn_in.as_ptr(),
                    self.d_sconv_dyn.as_mut_ptr(),
                    num_tokens,
                    ws_ptr.as_mut_ptr(),
                    ws_bytes,
                    stream,
                )?;
                DevicePtr::from_buf(&self.d_sconv_dyn)
            }
            SConvOpKind::Static { .. } => DevicePtr::null(),
        };

        if let Some(vctx) = verify_sconv {
            // Fast path: fused 1-launch batched verify kernel for kernel_size==4 (eliminates
            // actual_b * k1 * 2 = up to 128x per-token memcpy + kernel launches per SConv op!).
            if op.kernel_size == 4 {
                let state_slots = self.step_io.d_state_slots.as_ptr() as *const i32;
                let query_start_loc = self.step_io.d_query_start_loc.as_ptr() as *const i32;
                let out_slots_ptr = self.d_verify_out_slots.as_ptr() as *const i32;
                match &op.kind {
                    SConvOpKind::Dynamic {
                        static_w,
                        num_heads,
                        head_dim,
                        ..
                    } => {
                        return ops_ssm::sconv_dynamic_verify(
                            sess,
                            &OnecatSconvDynamicDesc {
                                input: input.as_ptr(),
                                static_weight: static_w.as_ptr(),
                                dyn_weight: dyn_ptr.as_ptr(),
                                conv_state: st.conv_state.as_mut_ptr(),
                                state_slots,
                                query_start_loc,
                                output: output.as_mut_ptr(),
                                num_seqs: vctx.actual_b as i32,
                                num_tokens: (vctx.actual_b * vctx.k1) as i32,
                                num_heads: *num_heads,
                                head_dim: *head_dim,
                                kernel_size: op.kernel_size,
                                output_scale: 0.0,
                            },
                            out_slots_ptr,
                            stream,
                        );
                    }
                    SConvOpKind::Static { weight, .. } if op.is_residual_scaled => {
                        return ops_ssm::sconv_residual_verify(
                            sess,
                            &OnecatSconvResidualDesc {
                                input: input.as_ptr(),
                                weight: weight.as_ptr(),
                                residual: residual.as_ptr(),
                                addend: addend.as_ptr(),
                                conv_state: st.conv_state.as_mut_ptr(),
                                state_slots,
                                query_start_loc,
                                output: output.as_mut_ptr(),
                                num_seqs: vctx.actual_b as i32,
                                num_tokens: (vctx.actual_b * vctx.k1) as i32,
                                channels: op.channels,
                                kernel_size: op.kernel_size,
                                output_scale: 0.0,
                            },
                            out_slots_ptr,
                            stream,
                        );
                    }
                    _ => {}
                }
            }
            let token_bytes = (op.channels as usize) * 2;
            let dyn_tok_bytes = match &op.kind {
                SConvOpKind::Dynamic { num_heads, .. } => {
                    ((*num_heads as usize) * (op.kernel_size as usize)) * 2
                }
                SConvOpKind::Static { .. } => 0,
            };
            for b in 0..vctx.actual_b {
                let mut prev_slot = vctx
                    .in_slots
                    .get(b)
                    .copied()
                    .unwrap_or(self.dummy_state_slot);
                for t in 0..vctx.k1 {
                    let tok_idx = b * vctx.k1 + t;
                    let out_slot = vctx
                        .out_slots
                        .get(tok_idx)
                        .copied()
                        .unwrap_or(self.dummy_state_slot);
                    if st.slot_bytes > 0 && out_slot != prev_slot && prev_slot >= 0 && out_slot >= 0
                    {
                        ops_mem::memcpy_d2d_async(
                            DeviceMutPtr::from_buf_offset(
                                &st.conv_state,
                                (out_slot as usize) * st.slot_bytes,
                            ),
                            DevicePtr::from_buf_offset(
                                &st.conv_state,
                                (prev_slot as usize) * st.slot_bytes,
                            ),
                            st.slot_bytes,
                            stream,
                        )?;
                    }
                    let slot_ptr =
                        DevicePtr::from_buf_offset(&self.d_verify_out_slots, tok_idx * 4)
                            .as_typed_ptr::<i32>();
                    let q_start_ptr = self.d_unit_q_start.as_ptr() as *const i32;
                    let in_t = input.byte_add(tok_idx * token_bytes);
                    let out_t = output.byte_add(tok_idx * token_bytes);
                    let res_t = if residual.is_null() {
                        DevicePtr::null()
                    } else {
                        residual.byte_add(tok_idx * token_bytes)
                    };
                    let add_t = if addend.is_null() {
                        DevicePtr::null()
                    } else {
                        addend.byte_add(tok_idx * token_bytes)
                    };
                    self.dispatch_sconv_kernel(
                        sess,
                        op,
                        st.conv_state.as_mut_ptr(),
                        in_t,
                        if dyn_ptr.is_null() {
                            DevicePtr::null()
                        } else {
                            dyn_ptr.byte_add(tok_idx * dyn_tok_bytes)
                        },
                        res_t,
                        add_t,
                        out_t,
                        slot_ptr,
                        q_start_ptr,
                        1,
                        1,
                        stream,
                    )?;
                    prev_slot = out_slot;
                }
            }
            return Ok(());
        }

        self.dispatch_sconv_kernel(
            sess,
            op,
            st.conv_state.as_mut_ptr(),
            input,
            dyn_ptr,
            residual,
            addend,
            output,
            self.step_io.d_state_slots.as_ptr() as *const i32,
            self.step_io.d_query_start_loc.as_ptr() as *const i32,
            num_seqs,
            num_tokens,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn dispatch_sconv_kernel(
        &self,
        sess: &Session,
        op: &SConvOpWeights,
        conv_state: *mut std::ffi::c_void,
        input: DevicePtr,
        dyn_weight: DevicePtr,
        residual: DevicePtr,
        addend: DevicePtr,
        output: DeviceMutPtr,
        state_slots: *const i32,
        query_start_loc: *const i32,
        num_seqs: i32,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        match &op.kind {
            SConvOpKind::Dynamic {
                static_w,
                num_heads,
                head_dim,
                ..
            } => ops_ssm::sconv_dynamic_forward(
                sess,
                &OnecatSconvDynamicDesc {
                    input: input.as_ptr(),
                    static_weight: static_w.as_ptr(),
                    dyn_weight: dyn_weight.as_ptr(),
                    conv_state,
                    state_slots,
                    query_start_loc,
                    output: output.as_mut_ptr(),
                    num_seqs,
                    num_tokens,
                    num_heads: *num_heads,
                    head_dim: *head_dim,
                    kernel_size: op.kernel_size,
                    output_scale: 0.0,
                },
                stream,
            ),
            SConvOpKind::Static { weight, .. } if op.is_residual_scaled => {
                ops_ssm::sconv_residual_forward(
                    sess,
                    &OnecatSconvResidualDesc {
                        input: input.as_ptr(),
                        weight: weight.as_ptr(),
                        residual: residual.as_ptr(),
                        addend: addend.as_ptr(),
                        conv_state,
                        state_slots,
                        query_start_loc,
                        output: output.as_mut_ptr(),
                        num_seqs,
                        num_tokens,
                        channels: op.channels,
                        kernel_size: op.kernel_size,
                        output_scale: 0.0,
                    },
                    stream,
                )
            }
            SConvOpKind::Static { weight, bias } => ops_ssm::sconv_forward(
                sess,
                &OnecatSconvStepDesc {
                    input: input.as_ptr(),
                    weight: weight.as_ptr(),
                    bias: bias.as_ptr(),
                    conv_state,
                    state_slots,
                    query_start_loc,
                    output: output.as_mut_ptr(),
                    num_seqs,
                    num_tokens,
                    channels: op.channels,
                    kernel_size: op.kernel_size,
                    apply_silu: op.apply_silu,
                },
                stream,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn run_sconv_op(
        &self,
        sess: &Session,
        op: &SConvOpWeights,
        input: DevicePtr,
        output: DeviceMutPtr,
        num_seqs: i32,
        num_tokens: i32,
        verify_sconv: Option<&VerifySconvCtx<'_>>,
        stream: OnecatStream,
    ) -> Result<()> {
        self.run_sconv_op_ext(
            sess,
            op,
            0,
            input,
            DevicePtr::null(),
            DevicePtr::null(),
            DevicePtr::null(),
            output,
            num_seqs,
            num_tokens,
            DeviceMutPtr::from_buf(&self.d_workspace),
            self.d_workspace.len(),
            verify_sconv,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply_attn_res_blend(
        &self,
        sess: &Session,
        blend: &AttnResBlend,
        prev: DevicePtr,
        cur: DevicePtr,
        out: DeviceMutPtr,
        num_tokens: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let alpha_ptr = match blend {
            AttnResBlend::StaticVec(alpha_1d) if num_tokens == 1 => *alpha_1d,
            AttnResBlend::StaticVec(alpha_1d) => {
                ops_tensor::embedding_lookup_fp16(
                    DevicePtr::from_buf(&self.d_zero_ids),
                    *alpha_1d,
                    DeviceMutPtr::from_buf(&self.d_alpha),
                    num_tokens,
                    self.hidden_size,
                    1,
                    stream,
                )?;
                DevicePtr::from_buf(&self.d_alpha)
            }
            AttnResBlend::GateProj(proj) => {
                proj.forward(
                    sess,
                    cur.as_ptr(),
                    self.d_alpha_raw.as_mut_ptr(),
                    num_tokens,
                    ws_ptr.as_mut_ptr(),
                    ws_bytes,
                    stream,
                )?;
                let numel = (num_tokens as i64) * (self.hidden_size as i64);
                ops_norm::sigmoid_mul_fp16(
                    DevicePtr::from_buf(&self.d_ones),
                    DevicePtr::from_buf(&self.d_alpha_raw),
                    DeviceMutPtr::from_buf(&self.d_alpha),
                    numel,
                    stream,
                )?;
                DevicePtr::from_buf(&self.d_alpha)
            }
        };
        ops_ssm::attn_res_blend_fp16(
            prev,
            cur,
            alpha_ptr,
            out,
            num_tokens,
            self.hidden_size,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_post_hidden_sconv(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        post_sc: &SConvOpWeights,
        num_seqs: i32,
        num_tokens: i32,
        needs_ar: bool,
        verify_sconv: Option<&VerifySconvCtx<'_>>,
        stream: OnecatStream,
    ) -> Result<()> {
        let numel = (num_tokens as usize) * (self.hidden_size as usize);
        if needs_ar {
            let comm_ref = require_comm(comm, "Inkling2 run_post_hidden_sconv")?;
            ops_comm::all_reduce(
                comm_ref,
                DevicePtr::from_buf(&self.d_hidden),
                DeviceMutPtr::from_buf(&self.d_hidden),
                numel,
                OnecatDtype::ONECAT_DTYPE_FP16,
                stream,
            )?;
        }
        self.run_sconv_op(
            sess,
            post_sc,
            DevicePtr::from_buf(&self.d_hidden),
            DeviceMutPtr::from_buf(&self.d_sconv_out),
            num_seqs,
            num_tokens,
            verify_sconv,
            stream,
        )?;
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf(&self.d_hidden),
            DevicePtr::from_buf(&self.d_sconv_out),
            numel * 2,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_sconv_mixer(
        &self,
        sess: &Session,
        sc: &SConvMixerWeights,
        num_seqs: i32,
        num_tokens: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        verify_sconv: Option<&VerifySconvCtx<'_>>,
        stream: OnecatStream,
    ) -> Result<bool> {
        let conv_in = match &sc.in_proj {
            Some(in_proj) if sc.has_gate => {
                in_proj.forward(
                    sess,
                    self.d_hidden.as_ptr(),
                    self.d_fused_proj.as_mut_ptr(),
                    num_tokens,
                    ws_ptr.as_mut_ptr(),
                    ws_bytes,
                    stream,
                )?;
                ops_tensor::split_4way_fp16(
                    &OnecatSplit4WayDesc {
                        src: self.d_fused_proj.as_ptr(),
                        out0: self.d_sconv_in.as_mut_ptr(),
                        out1: self.d_sconv_gate.as_mut_ptr(),
                        out2: DeviceMutPtr::null().as_mut_ptr(),
                        out3: DeviceMutPtr::null().as_mut_ptr(),
                        num_tokens,
                        d0: sc.sconv.channels,
                        d1: sc.sconv.channels,
                        d2: 0,
                        d3: 0,
                    },
                    stream,
                )?;
                DevicePtr::from_buf(&self.d_sconv_in)
            }
            Some(in_proj) => {
                in_proj.forward(
                    sess,
                    self.d_hidden.as_ptr(),
                    self.d_sconv_in.as_mut_ptr(),
                    num_tokens,
                    ws_ptr.as_mut_ptr(),
                    ws_bytes,
                    stream,
                )?;
                DevicePtr::from_buf(&self.d_sconv_in)
            }
            None => DevicePtr::from_buf(&self.d_hidden),
        };
        self.run_sconv_op(
            sess,
            &sc.sconv,
            conv_in,
            DeviceMutPtr::from_buf(&self.d_sconv_out),
            num_seqs,
            num_tokens,
            verify_sconv,
            stream,
        )?;
        let post_conv = if sc.has_gate {
            let numel = (num_tokens as i64) * (sc.sconv.channels as i64);
            ops_norm::sigmoid_mul_fp16(
                DevicePtr::from_buf(&self.d_sconv_out),
                DevicePtr::from_buf(&self.d_sconv_gate),
                DeviceMutPtr::from_buf(&self.d_sconv_in),
                numel,
                stream,
            )?;
            DevicePtr::from_buf(&self.d_sconv_in)
        } else {
            DevicePtr::from_buf(&self.d_sconv_out)
        };
        if let Some(ref out_proj) = sc.out_proj {
            let o_bias = if self.rank == 0 {
                sc.out_bias
            } else {
                DevicePtr::null()
            };
            forward_linear_opt_bias(
                sess,
                out_proj,
                o_bias,
                post_conv,
                DeviceMutPtr::from_buf(&self.d_hidden),
                num_tokens,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
            Ok(self.tp_size > 1)
        } else {
            let bytes = (num_tokens as usize) * (self.hidden_size as usize) * 2;
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf(&self.d_hidden),
                post_conv,
                bytes,
                stream,
            )?;
            Ok(false)
        }
    }
}
