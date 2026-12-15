// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Qwen3.5 / Qwen3.8 Dense AR+RMSNorm, QPN2-EX, DirectPush, and QKV helpers.

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, DirectPushMailbox, OnecatCommRmsNormDesc, OnecatRmsNormDesc,
    OnecatSplit4WayDesc, OnecatStream, Session,
};

use crate::blocks::dense_ops::{DenseLinearExCall, try_forward_dense_linear_ex};
use crate::blocks::{
    PoolingStrategy, build_dummy_embed_step, pool_and_normalize, read_fp16_hidden_f32, require_comm,
};
use crate::{LinearWeight, ModelRunner, StepInput};

use super::Qwen35DenseRank;
use super::types::{FullAttnQkvProj, KvProj, Qwen35ExecView};

impl Qwen35ExecView<'_> {
    #[inline]
    pub(super) fn all_reduce_add_rms_norm(
        &self,
        comm: Option<&Comm>,
        norm_weight: DevicePtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let sh = self.shared;
        let sc = self.scratch;
        if sh.tp_size > 1 {
            let comm = require_comm(comm, "Qwen35 all_reduce_add_rms_norm")?;
            ops_comm::all_reduce_rms_norm_fp16(
                comm,
                &OnecatCommRmsNormDesc {
                    hidden_inout: sc.d_hidden.as_mut_ptr(),
                    residual_inout: sc.d_residual.as_mut_ptr(),
                    norm_weight: norm_weight.as_ptr(),
                    num_tokens,
                    hidden_size: sh.hidden_size,
                    eps: sh.rms_eps,
                    gemma_style: sh.gemma_rms_norm,
                    ..Default::default()
                },
                stream,
            )?;
        } else {
            ops_norm::fused_add_rms_norm_fp16(
                &OnecatRmsNormDesc {
                    hidden_inout: sc.d_hidden.as_mut_ptr(),
                    residual_inout: sc.d_residual.as_mut_ptr(),
                    weight: norm_weight.as_ptr(),
                    num_tokens,
                    hidden_size: sh.hidden_size,
                    eps: sh.rms_eps,
                    gemma_style: sh.gemma_rms_norm,
                    ..Default::default()
                },
                stream,
            )?;
        }
        Ok(())
    }

    /// Target-layer AR + Residual + RMSNorm with:
    /// - DirectPush recv-only (when `did_direct_push == true`) + optional K16 twin
    /// - Prefill / C=16 verify 1-kernel PUSH RS + SP-Residual + RMSNorm + PUSH AG (`num_tokens > 64`)
    /// - Standard fallback otherwise.
    ///
    /// Returns `true` iff `self.scratch.d_hidden_k16` was populated with a valid K16 twin.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn all_reduce_add_rms_norm_target(
        &self,
        comm: Option<&Comm>,
        norm_weight: DevicePtr,
        num_tokens: i32,
        did_direct_push: bool,
        want_k16: bool,
        allow_prefill_sp: bool,
        stream: OnecatStream,
    ) -> Result<bool> {
        let sh = self.shared;
        let sc = self.scratch;
        if sh.tp_size > 1 {
            let comm_ref = require_comm(comm, "Qwen35 all_reduce_add_rms_norm_target")?;
            if did_direct_push || (want_k16 && num_tokens <= 40) {
                // Only request K16 twin write alongside DirectPush (`recv_only=true`) for
                // M=9..40 (M<=8 is faster reading contiguous row-major `a_fp16` in L1; M>40
                // uses `dense_tiled_hmma`).
                let k16_ptr = if did_direct_push && want_k16 && (9..=40).contains(&num_tokens) {
                    DeviceMutPtr::from_buf(&sc.d_hidden_k16)
                } else {
                    DeviceMutPtr::null()
                };
                match ops_comm::push_1stage_rms_norm_fp16(
                    comm_ref,
                    &OnecatCommRmsNormDesc {
                        hidden_inout: sc.d_hidden.as_mut_ptr(),
                        residual_inout: sc.d_residual.as_mut_ptr(),
                        norm_weight: norm_weight.as_ptr(),
                        k16_output: k16_ptr.as_mut_ptr(),
                        num_tokens,
                        hidden_size: sh.hidden_size,
                        eps: sh.rms_eps,
                        gemma_style: sh.gemma_rms_norm,
                        recv_only: did_direct_push,
                    },
                    stream,
                ) {
                    Ok(()) => return Ok(!k16_ptr.is_null()),
                    Err(err) if did_direct_push => return Err(err),
                    Err(_) => {}
                }
            }
            if allow_prefill_sp
                && num_tokens > 64
                && (sh.tp_size == 2 || sh.tp_size == 4)
                && (num_tokens as usize).is_multiple_of(sh.tp_size)
                && ops_comm::prefill_push_rs_rms_norm_ag_fp16(
                    comm_ref,
                    &OnecatCommRmsNormDesc {
                        hidden_inout: sc.d_hidden.as_mut_ptr(),
                        residual_inout: sc.d_residual.as_mut_ptr(),
                        norm_weight: norm_weight.as_ptr(),
                        num_tokens,
                        hidden_size: sh.hidden_size,
                        eps: sh.rms_eps,
                        gemma_style: sh.gemma_rms_norm,
                        ..Default::default()
                    },
                    stream,
                )
                .is_ok()
            {
                return Ok(false);
            }
        }
        self.all_reduce_add_rms_norm(comm, norm_weight, num_tokens, stream)?;
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn forward_linear_qpn2_ex(
        &self,
        sess: &Session,
        w: &LinearWeight,
        a_fp16: DevicePtr,
        a_k16: DevicePtr,
        out_fp16: DeviceMutPtr,
        out_k16: DeviceMutPtr,
        num_tokens: i32,
        fuse_silu_mul: bool,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<(bool, bool)> {
        if num_tokens <= 256 {
            let n = w.out_features();
            let n_out = if fuse_silu_mul { n / 2 } else { n };
            if !fuse_silu_mul || (n % 2 == 0) {
                let weights = [w];
                let outputs = [(out_fp16, n_out)];
                let call = DenseLinearExCall {
                    a_fp16,
                    a_k16,
                    weights: &weights,
                    outputs: &outputs,
                    out_k16,
                    ba_tail: None,
                    dp: None,
                    num_tokens,
                    fuse_silu_mul,
                    ws_ptr,
                    ws_bytes,
                };
                return try_forward_dense_linear_ex(sess, &call, stream);
            }
        }
        Ok((false, false))
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn forward_row_parallel_direct_push(
        &self,
        sess: &Session,
        dp: Option<&DirectPushMailbox>,
        w: &LinearWeight,
        a_fp16: DevicePtr,
        a_k16: DevicePtr,
        out_fp16: DeviceMutPtr,
        num_tokens: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<bool> {
        let n = w.out_features();
        if let Some(mb) = dp
            && num_tokens > 0
            && num_tokens <= 256
            && n == self.shared.hidden_size
            && (num_tokens as i64) * (self.shared.hidden_size as i64) <= mb.max_elems
        {
            let weights = [w];
            let outputs = [(out_fp16, n)];
            let call = DenseLinearExCall {
                a_fp16,
                a_k16,
                weights: &weights,
                outputs: &outputs,
                out_k16: DeviceMutPtr::null(),
                ba_tail: None,
                dp: Some(mb),
                num_tokens,
                fuse_silu_mul: false,
                ws_ptr,
                ws_bytes,
            };
            let (ran_dp, _) = try_forward_dense_linear_ex(sess, &call, stream)?;
            if ran_dp {
                return Ok(true);
            }
        }
        let (ran_ex, _) = self.forward_linear_qpn2_ex(
            sess,
            w,
            a_fp16,
            a_k16,
            out_fp16,
            DeviceMutPtr::null(),
            num_tokens,
            false,
            ws_ptr,
            ws_bytes,
            stream,
        )?;
        if ran_ex {
            return Ok(false);
        }
        w.forward(
            sess,
            a_fp16.as_ptr(),
            out_fp16.as_mut_ptr(),
            num_tokens,
            ws_ptr.as_mut_ptr(),
            ws_bytes,
            stream,
        )?;
        Ok(false)
    }

    #[inline]
    pub(super) fn run_kv_proj(
        &self,
        sess: &Session,
        kv: &KvProj,
        num_tokens: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let sc = self.scratch;
        let kv_dim_local = self.shared.local_kv_heads * self.shared.head_dim;
        match kv {
            KvProj::Fused(kv_proj) => {
                kv_proj.forward(
                    sess,
                    sc.d_hidden.as_ptr(),
                    sc.d_fused_proj.as_mut_ptr(),
                    num_tokens,
                    ws_ptr.as_mut_ptr(),
                    ws_bytes,
                    stream,
                )?;
                ops_tensor::split_4way_fp16(
                    &OnecatSplit4WayDesc {
                        src: sc.d_fused_proj.as_ptr(),
                        out0: sc.d_k.as_mut_ptr(),
                        out1: sc.d_v.as_mut_ptr(),
                        out2: DeviceMutPtr::null().as_mut_ptr(),
                        out3: DeviceMutPtr::null().as_mut_ptr(),
                        num_tokens,
                        d0: kv_dim_local,
                        d1: kv_dim_local,
                        d2: 0,
                        d3: 0,
                    },
                    stream,
                )?;
            }
            KvProj::Separate { k_proj, v_proj } => {
                k_proj.forward(
                    sess,
                    sc.d_hidden.as_ptr(),
                    sc.d_k.as_mut_ptr(),
                    num_tokens,
                    ws_ptr.as_mut_ptr(),
                    ws_bytes,
                    stream,
                )?;
                v_proj.forward(
                    sess,
                    sc.d_hidden.as_ptr(),
                    sc.d_v.as_mut_ptr(),
                    num_tokens,
                    ws_ptr.as_mut_ptr(),
                    ws_bytes,
                    stream,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn run_full_attn_qkv(
        &self,
        sess: &Session,
        qkv: &FullAttnQkvProj,
        a_k16: DevicePtr,
        num_tokens: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let sc = self.scratch;
        let q_dim_local = self.shared.local_q_heads * self.shared.head_dim;
        let kv_dim_local = self.shared.local_kv_heads * self.shared.head_dim;
        match qkv {
            FullAttnQkvProj::FusedAll { qkv_gate, has_gate } => {
                let mut ran_fused_split4 = false;
                if num_tokens <= 256 {
                    let weights = [qkv_gate];
                    let outputs_4 = [
                        (DeviceMutPtr::from_buf(&sc.d_qkv), q_dim_local),
                        (DeviceMutPtr::from_buf(&sc.d_z_or_gate), q_dim_local),
                        (DeviceMutPtr::from_buf(&sc.d_k), kv_dim_local),
                        (DeviceMutPtr::from_buf(&sc.d_v), kv_dim_local),
                    ];
                    let outputs_3 = [
                        (DeviceMutPtr::from_buf(&sc.d_qkv), q_dim_local),
                        (DeviceMutPtr::from_buf(&sc.d_k), kv_dim_local),
                        (DeviceMutPtr::from_buf(&sc.d_v), kv_dim_local),
                    ];
                    let call = DenseLinearExCall {
                        a_fp16: DevicePtr::from_buf(&sc.d_hidden),
                        a_k16,
                        weights: &weights,
                        outputs: if *has_gate { &outputs_4 } else { &outputs_3 },
                        out_k16: DeviceMutPtr::null(),
                        ba_tail: None,
                        dp: None,
                        num_tokens,
                        fuse_silu_mul: false,
                        ws_ptr,
                        ws_bytes,
                    };
                    let (ran, _) = try_forward_dense_linear_ex(sess, &call, stream)?;
                    ran_fused_split4 = ran;
                }
                if !ran_fused_split4 {
                    let (ran_ex, _) = self.forward_linear_qpn2_ex(
                        sess,
                        qkv_gate,
                        DevicePtr::from_buf(&sc.d_hidden),
                        a_k16,
                        DeviceMutPtr::from_buf(&sc.d_fused_proj),
                        DeviceMutPtr::null(),
                        num_tokens,
                        false,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    )?;
                    if !ran_ex {
                        qkv_gate.forward(
                            sess,
                            sc.d_hidden.as_ptr(),
                            sc.d_fused_proj.as_mut_ptr(),
                            num_tokens,
                            ws_ptr.as_mut_ptr(),
                            ws_bytes,
                            stream,
                        )?;
                    }
                    if *has_gate {
                        ops_tensor::split_4way_fp16(
                            &OnecatSplit4WayDesc {
                                src: sc.d_fused_proj.as_ptr(),
                                out0: sc.d_qkv.as_mut_ptr(),
                                out1: sc.d_z_or_gate.as_mut_ptr(),
                                out2: sc.d_k.as_mut_ptr(),
                                out3: sc.d_v.as_mut_ptr(),
                                num_tokens,
                                d0: q_dim_local,
                                d1: q_dim_local,
                                d2: kv_dim_local,
                                d3: kv_dim_local,
                            },
                            stream,
                        )?;
                    } else {
                        ops_tensor::split_4way_fp16(
                            &OnecatSplit4WayDesc {
                                src: sc.d_fused_proj.as_ptr(),
                                out0: sc.d_qkv.as_mut_ptr(),
                                out1: sc.d_k.as_mut_ptr(),
                                out2: sc.d_v.as_mut_ptr(),
                                out3: DeviceMutPtr::null().as_mut_ptr(),
                                num_tokens,
                                d0: q_dim_local,
                                d1: kv_dim_local,
                                d2: kv_dim_local,
                                d3: 0,
                            },
                            stream,
                        )?;
                    }
                }
            }
            FullAttnQkvProj::FusedQGate { q_qgate, kv } => {
                if num_tokens <= 256 {
                    let outputs_4 = [
                        (DeviceMutPtr::from_buf(&sc.d_qkv), q_dim_local),
                        (DeviceMutPtr::from_buf(&sc.d_z_or_gate), q_dim_local),
                        (DeviceMutPtr::from_buf(&sc.d_k), kv_dim_local),
                        (DeviceMutPtr::from_buf(&sc.d_v), kv_dim_local),
                    ];
                    let ran = match kv {
                        KvProj::Fused(kv_proj) => {
                            let ws = [q_qgate, kv_proj];
                            try_forward_dense_linear_ex(
                                sess,
                                &DenseLinearExCall {
                                    a_fp16: DevicePtr::from_buf(&sc.d_hidden),
                                    a_k16,
                                    weights: &ws,
                                    outputs: &outputs_4,
                                    out_k16: DeviceMutPtr::null(),
                                    ba_tail: None,
                                    dp: None,
                                    num_tokens,
                                    fuse_silu_mul: false,
                                    ws_ptr,
                                    ws_bytes,
                                },
                                stream,
                            )?
                            .0
                        }
                        KvProj::Separate { k_proj, v_proj } => {
                            let ws = [q_qgate, k_proj, v_proj];
                            try_forward_dense_linear_ex(
                                sess,
                                &DenseLinearExCall {
                                    a_fp16: DevicePtr::from_buf(&sc.d_hidden),
                                    a_k16,
                                    weights: &ws,
                                    outputs: &outputs_4,
                                    out_k16: DeviceMutPtr::null(),
                                    ba_tail: None,
                                    dp: None,
                                    num_tokens,
                                    fuse_silu_mul: false,
                                    ws_ptr,
                                    ws_bytes,
                                },
                                stream,
                            )?
                            .0
                        }
                    };
                    if ran {
                        return Ok(());
                    }
                }
                q_qgate.forward(
                    sess,
                    sc.d_hidden.as_ptr(),
                    sc.d_fused_proj.as_mut_ptr(),
                    num_tokens,
                    ws_ptr.as_mut_ptr(),
                    ws_bytes,
                    stream,
                )?;
                ops_tensor::split_4way_fp16(
                    &OnecatSplit4WayDesc {
                        src: sc.d_fused_proj.as_ptr(),
                        out0: sc.d_qkv.as_mut_ptr(),
                        out1: sc.d_z_or_gate.as_mut_ptr(),
                        out2: DeviceMutPtr::null().as_mut_ptr(),
                        out3: DeviceMutPtr::null().as_mut_ptr(),
                        num_tokens,
                        d0: q_dim_local,
                        d1: q_dim_local,
                        d2: 0,
                        d3: 0,
                    },
                    stream,
                )?;
                self.run_kv_proj(sess, kv, num_tokens, ws_ptr, ws_bytes, stream)?;
            }
            FullAttnQkvProj::Separate {
                q_proj,
                q_gate_proj,
                kv,
            } => {
                if num_tokens <= 256 {
                    let ran = match (q_gate_proj, kv) {
                        (Some(q_gate), KvProj::Separate { k_proj, v_proj }) => {
                            let ws = [q_proj, q_gate, k_proj, v_proj];
                            let outs = [
                                (DeviceMutPtr::from_buf(&sc.d_qkv), q_dim_local),
                                (DeviceMutPtr::from_buf(&sc.d_z_or_gate), q_dim_local),
                                (DeviceMutPtr::from_buf(&sc.d_k), kv_dim_local),
                                (DeviceMutPtr::from_buf(&sc.d_v), kv_dim_local),
                            ];
                            try_forward_dense_linear_ex(
                                sess,
                                &DenseLinearExCall {
                                    a_fp16: DevicePtr::from_buf(&sc.d_hidden),
                                    a_k16,
                                    weights: &ws,
                                    outputs: &outs,
                                    out_k16: DeviceMutPtr::null(),
                                    ba_tail: None,
                                    dp: None,
                                    num_tokens,
                                    fuse_silu_mul: false,
                                    ws_ptr,
                                    ws_bytes,
                                },
                                stream,
                            )?
                            .0
                        }
                        (None, KvProj::Separate { k_proj, v_proj }) => {
                            let ws = [q_proj, k_proj, v_proj];
                            let outs = [
                                (DeviceMutPtr::from_buf(&sc.d_qkv), q_dim_local),
                                (DeviceMutPtr::from_buf(&sc.d_k), kv_dim_local),
                                (DeviceMutPtr::from_buf(&sc.d_v), kv_dim_local),
                            ];
                            try_forward_dense_linear_ex(
                                sess,
                                &DenseLinearExCall {
                                    a_fp16: DevicePtr::from_buf(&sc.d_hidden),
                                    a_k16,
                                    weights: &ws,
                                    outputs: &outs,
                                    out_k16: DeviceMutPtr::null(),
                                    ba_tail: None,
                                    dp: None,
                                    num_tokens,
                                    fuse_silu_mul: false,
                                    ws_ptr,
                                    ws_bytes,
                                },
                                stream,
                            )?
                            .0
                        }
                        (Some(q_gate), KvProj::Fused(kv_proj)) => {
                            let ws = [q_proj, q_gate, kv_proj];
                            let outs = [
                                (DeviceMutPtr::from_buf(&sc.d_qkv), q_dim_local),
                                (DeviceMutPtr::from_buf(&sc.d_z_or_gate), q_dim_local),
                                (DeviceMutPtr::from_buf(&sc.d_k), kv_dim_local),
                                (DeviceMutPtr::from_buf(&sc.d_v), kv_dim_local),
                            ];
                            try_forward_dense_linear_ex(
                                sess,
                                &DenseLinearExCall {
                                    a_fp16: DevicePtr::from_buf(&sc.d_hidden),
                                    a_k16,
                                    weights: &ws,
                                    outputs: &outs,
                                    out_k16: DeviceMutPtr::null(),
                                    ba_tail: None,
                                    dp: None,
                                    num_tokens,
                                    fuse_silu_mul: false,
                                    ws_ptr,
                                    ws_bytes,
                                },
                                stream,
                            )?
                            .0
                        }
                        (None, KvProj::Fused(kv_proj)) => {
                            let ws = [q_proj, kv_proj];
                            let outs = [
                                (DeviceMutPtr::from_buf(&sc.d_qkv), q_dim_local),
                                (DeviceMutPtr::from_buf(&sc.d_k), kv_dim_local),
                                (DeviceMutPtr::from_buf(&sc.d_v), kv_dim_local),
                            ];
                            try_forward_dense_linear_ex(
                                sess,
                                &DenseLinearExCall {
                                    a_fp16: DevicePtr::from_buf(&sc.d_hidden),
                                    a_k16,
                                    weights: &ws,
                                    outputs: &outs,
                                    out_k16: DeviceMutPtr::null(),
                                    ba_tail: None,
                                    dp: None,
                                    num_tokens,
                                    fuse_silu_mul: false,
                                    ws_ptr,
                                    ws_bytes,
                                },
                                stream,
                            )?
                            .0
                        }
                    };
                    if ran {
                        return Ok(());
                    }
                }
                q_proj.forward(
                    sess,
                    sc.d_hidden.as_ptr(),
                    sc.d_qkv.as_mut_ptr(),
                    num_tokens,
                    ws_ptr.as_mut_ptr(),
                    ws_bytes,
                    stream,
                )?;
                if let Some(q_gate) = q_gate_proj {
                    q_gate.forward(
                        sess,
                        sc.d_hidden.as_ptr(),
                        sc.d_z_or_gate.as_mut_ptr(),
                        num_tokens,
                        ws_ptr.as_mut_ptr(),
                        ws_bytes,
                        stream,
                    )?;
                }
                self.run_kv_proj(sess, kv, num_tokens, ws_ptr, ws_bytes, stream)?;
            }
        }
        Ok(())
    }
}

impl Qwen35DenseRank {
    pub(super) fn embed_step_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        step: &StepInput,
        stream: OnecatStream,
    ) -> Result<Option<Vec<f32>>> {
        self.prepare_step(sess, step, stream)?;
        let dims = step.forward_dims();
        self.forward_target_layers(
            sess,
            comm,
            dims.num_seqs,
            dims.num_tokens,
            dims.max_q_len,
            dims.max_kv_len,
            dims.max_blocks_per_seq,
            DevicePtr::null(),
            stream,
        )?;
        self.vision.clear_pending();
        let hidden = read_fp16_hidden_f32(
            &self.scratch.d_hidden,
            dims.num_tokens as usize,
            self.shared.hidden_size as usize,
            self.shared.rank,
            stream,
        )?;
        Ok(Some(hidden))
    }

    pub(super) fn embed_tokens_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        token_ids: &[i32],
        pooling: PoolingStrategy,
        dimensions: Option<usize>,
        stream: OnecatStream,
    ) -> Result<Option<Vec<f32>>> {
        if token_ids.is_empty() {
            return Ok(Some(Vec::new()));
        }
        let step = build_dummy_embed_step(
            token_ids,
            self.shared.kv_arena.dummy_block,
            self.shared.kv_arena.block_size,
            self.shared.gdn_pool.dummy_slot,
        )?;
        let Some(hidden) = self.embed_step_impl(sess, comm, &step, stream)? else {
            return Ok(None);
        };
        if self.shared.rank != 0 {
            return Ok(Some(Vec::new()));
        }
        Ok(Some(pool_and_normalize(
            &hidden,
            token_ids.len(),
            self.shared.hidden_size as usize,
            pooling,
            dimensions,
        )))
    }
}
