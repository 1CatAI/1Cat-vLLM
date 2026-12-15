// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.2 — Qwen3.5 / Qwen3.8 Dense attention blocks (GDN linear attention + Full GQA).

use std::ptr;

use anyhow::Result;
use onecat_ops::attention as ops_attention;
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::ssm as ops_ssm;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, DirectPushMailbox, OnecatGdnSplitDesc, OnecatGdnStepDesc,
    OnecatGdnVerify3In1Desc, OnecatPagedAttnDesc, OnecatQkNormMropeKvDesc, OnecatQkNormRopeKvDesc,
    OnecatStream, Session,
};

use crate::LinearWeight;
use crate::blocks::dense_ops::{
    DenseLinearExCall, supports_k16_activation, try_forward_dense_linear_ex,
};
use crate::blocks::require_comm;

use super::types::{
    FullAttnLayerWeights, GdnBaProj, GdnLayerWeights, GdnQkvzProj, Qwen35ExecView,
    Qwen35MtpCoreScratch, TargetForwardPtrs,
};

impl Qwen35ExecView<'_> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_gdn_block(
        &self,
        sess: &Session,
        dp_info: Option<&DirectPushMailbox>,
        gdn: &GdnLayerWeights,
        a_hidden_k16: DevicePtr,
        num_seqs: i32,
        num_tokens: i32,
        ptrs: &TargetForwardPtrs,
        use_gdn_verify_3in1: bool,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<bool> {
        let sh = self.shared;
        let sc = self.scratch;
        let fp16_ba = match &gdn.in_proj_ba {
            GdnBaProj::Fused(LinearWeight::Fp16 { weight, n, .. }) => {
                Some((*weight, DeviceMutPtr::from_buf(&sc.d_ba_fused), *n))
            }
            _ => None,
        };
        let (ran_unified_gdn, fused_qkvz_u, fused_ba_u) = if num_tokens <= 256 {
            match &gdn.in_proj_qkvz {
                GdnQkvzProj::Fused(qkvz) => {
                    let ws = [qkvz];
                    let outs = [(
                        DeviceMutPtr::from_buf(&sc.d_fused_proj),
                        qkvz.out_features(),
                    )];
                    let (ran, _) = try_forward_dense_linear_ex(
                        sess,
                        &DenseLinearExCall {
                            a_fp16: DevicePtr::from_buf(&sc.d_hidden),
                            a_k16: a_hidden_k16,
                            weights: &ws,
                            outputs: &outs,
                            out_k16: DeviceMutPtr::null(),
                            ba_tail: fp16_ba,
                            dp: None,
                            num_tokens,
                            fuse_silu_mul: false,
                            ws_ptr,
                            ws_bytes,
                        },
                        stream,
                    )?;
                    (ran, true, fp16_ba.is_some())
                }
                GdnQkvzProj::Separate {
                    in_proj_qkv,
                    in_proj_z,
                } => {
                    let ws = [in_proj_qkv, in_proj_z];
                    let outs = [
                        (
                            DeviceMutPtr::from_buf(&sc.d_qkv),
                            in_proj_qkv.out_features(),
                        ),
                        (
                            DeviceMutPtr::from_buf(&sc.d_z_or_gate),
                            in_proj_z.out_features(),
                        ),
                    ];
                    let (ran, _) = try_forward_dense_linear_ex(
                        sess,
                        &DenseLinearExCall {
                            a_fp16: DevicePtr::from_buf(&sc.d_hidden),
                            a_k16: a_hidden_k16,
                            weights: &ws,
                            outputs: &outs,
                            out_k16: DeviceMutPtr::null(),
                            ba_tail: fp16_ba,
                            dp: None,
                            num_tokens,
                            fuse_silu_mul: false,
                            ws_ptr,
                            ws_bytes,
                        },
                        stream,
                    )?;
                    (ran, false, fp16_ba.is_some())
                }
            }
        } else {
            (false, false, false)
        };

        let (fused_qkvz, fused_ba) = if ran_unified_gdn && fused_ba_u {
            (fused_qkvz_u, true)
        } else {
            let fused_qkvz = if ran_unified_gdn {
                fused_qkvz_u
            } else {
                match &gdn.in_proj_qkvz {
                    GdnQkvzProj::Fused(qkvz) => {
                        let (ran_ex, _) = self.forward_linear_qpn2_ex(
                            sess,
                            qkvz,
                            DevicePtr::from_buf(&sc.d_hidden),
                            a_hidden_k16,
                            DeviceMutPtr::from_buf(&sc.d_fused_proj),
                            DeviceMutPtr::null(),
                            num_tokens,
                            false,
                            ws_ptr,
                            ws_bytes,
                            stream,
                        )?;
                        if !ran_ex {
                            qkvz.forward(
                                sess,
                                sc.d_hidden.as_ptr(),
                                sc.d_fused_proj.as_mut_ptr(),
                                num_tokens,
                                ws_ptr.as_mut_ptr(),
                                ws_bytes,
                                stream,
                            )?;
                        }
                        true
                    }
                    GdnQkvzProj::Separate {
                        in_proj_qkv,
                        in_proj_z,
                    } => {
                        in_proj_qkv.forward(
                            sess,
                            sc.d_hidden.as_ptr(),
                            sc.d_qkv.as_mut_ptr(),
                            num_tokens,
                            ws_ptr.as_mut_ptr(),
                            ws_bytes,
                            stream,
                        )?;
                        in_proj_z.forward(
                            sess,
                            sc.d_hidden.as_ptr(),
                            sc.d_z_or_gate.as_mut_ptr(),
                            num_tokens,
                            ws_ptr.as_mut_ptr(),
                            ws_bytes,
                            stream,
                        )?;
                        false
                    }
                }
            };

            let fused_ba = match &gdn.in_proj_ba {
                GdnBaProj::Fused(ba) => {
                    ba.forward(
                        sess,
                        sc.d_hidden.as_ptr(),
                        sc.d_ba_fused.as_mut_ptr(),
                        num_tokens,
                        ws_ptr.as_mut_ptr(),
                        ws_bytes,
                        stream,
                    )?;
                    true
                }
                GdnBaProj::Separate {
                    in_proj_a,
                    in_proj_b,
                } => {
                    in_proj_a.forward(
                        sess,
                        sc.d_hidden.as_ptr(),
                        sc.d_a.as_mut_ptr(),
                        num_tokens,
                        ws_ptr.as_mut_ptr(),
                        ws_bytes,
                        stream,
                    )?;
                    in_proj_b.forward(
                        sess,
                        sc.d_hidden.as_ptr(),
                        sc.d_b.as_mut_ptr(),
                        num_tokens,
                        ws_ptr.as_mut_ptr(),
                        ws_bytes,
                        stream,
                    )?;
                    false
                }
            };
            (fused_qkvz, fused_ba)
        };

        let state = &sh.gdn_pool.layers[gdn.gdn_state_idx];
        let attn_out_k16_ptr = if use_gdn_verify_3in1 {
            let replay = sh
                .gdn_pool
                .replay
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("GDN replay state missing"))?;
            let (rbuf_ptr, chist_ptr) = sh.gdn_pool.layer_replay_ptrs(gdn.gdn_state_idx)?;
            let qkv_ptr = if fused_qkvz {
                DevicePtr::from_buf(&sc.d_fused_proj)
            } else {
                DevicePtr::from_buf(&sc.d_qkv)
            };
            let z_ptr = if fused_qkvz {
                DevicePtr::from_buf_offset(
                    &sc.d_fused_proj,
                    (sh.gdn_pool.qkv_dim_local as usize) * 2,
                )
            } else {
                DevicePtr::from_buf(&sc.d_z_or_gate)
            };
            let qkv_stride = if fused_qkvz {
                sh.gdn_pool.qkv_dim_local + sh.gdn_pool.v_dim_local
            } else {
                sh.gdn_pool.qkv_dim_local
            };
            let z_stride = if fused_qkvz {
                sh.gdn_pool.qkv_dim_local + sh.gdn_pool.v_dim_local
            } else {
                sh.gdn_pool.v_dim_local
            };
            let b_ptr = if fused_ba {
                DevicePtr::from_buf(&sc.d_ba_fused)
            } else {
                DevicePtr::from_buf(&sc.d_b)
            };
            let a_ptr = if fused_ba {
                DevicePtr::from_buf_offset(&sc.d_ba_fused, (sh.gdn_pool.v_heads_local as usize) * 2)
            } else {
                DevicePtr::from_buf(&sc.d_a)
            };
            let ba_stride = if fused_ba {
                2 * sh.gdn_pool.v_heads_local
            } else {
                sh.gdn_pool.v_heads_local
            };
            let want_out_k16 =
                (9..=40).contains(&num_tokens) && supports_k16_activation(&gdn.out_proj);
            let out_k16 = if want_out_k16 {
                DeviceMutPtr::from_buf(&sc.d_attn_out_k16)
            } else {
                DeviceMutPtr::null()
            };
            let o_f32_bytes = (num_tokens.max(0) as usize)
                .saturating_mul(sh.gdn_pool.v_heads_local.max(0) as usize)
                .saturating_mul(128 * 4);
            let o_f32_scratch = if o_f32_bytes > 0 && ws_bytes >= o_f32_bytes {
                ws_ptr.as_typed_mut_ptr::<f32>()
            } else {
                ptr::null_mut()
            };
            ops_ssm::gdn_verify_fused_3in1(
                sess,
                &OnecatGdnVerify3In1Desc {
                    qkv_ptr: qkv_ptr.as_ptr(),
                    z_ptr: z_ptr.as_ptr(),
                    b_ptr: b_ptr.as_ptr(),
                    a_ptr: a_ptr.as_ptr(),
                    conv_weight: gdn.conv_weight.as_ptr(),
                    conv_bias: gdn.conv_bias.as_ptr(),
                    a_log: gdn.a_log.as_ptr(),
                    dt_bias: gdn.dt_bias.as_ptr(),
                    norm_weight: gdn.norm_weight.as_ptr(),
                    conv_state: state.conv_state.as_mut_ptr(),
                    ssm_state: state.ssm_state.as_mut_ptr(),
                    rbuf: rbuf_ptr.as_mut_ptr(),
                    conv_hist: chist_ptr.as_mut_ptr(),
                    state_slots: ptrs.state_slots.as_typed_ptr::<i32>(),
                    query_start_loc: ptrs.query_start_loc.as_typed_ptr::<i32>(),
                    replay_lens: ptrs.replay_lens.as_typed_ptr::<i32>(),
                    rmap: ptrs.rmap.as_typed_ptr::<i32>(),
                    output: sc.d_attn_out.as_mut_ptr(),
                    out_k16: out_k16.as_mut_ptr(),
                    o_f32_scratch,
                    num_seqs,
                    num_tokens,
                    num_k_heads: sh.gdn_pool.k_heads_local,
                    num_v_heads: sh.gdn_pool.v_heads_local,
                    num_slots: (sh.gdn_pool.phys_usable_slots + 1) as i32,
                    rbuf_nmax: replay.rbuf_nmax as i32,
                    qkv_row_stride: qkv_stride,
                    z_row_stride: z_stride,
                    ba_row_stride: ba_stride,
                    rms_eps: sh.rms_eps,
                    dt_bias_fp32: true,
                    gemma_norm: false,
                },
                stream,
            )?;
            if want_out_k16 {
                DevicePtr::from_buf(&sc.d_attn_out_k16)
            } else {
                DevicePtr::null()
            }
        } else {
            if fused_qkvz || fused_ba {
                ops_ssm::gdn_split_qkvz_ba(
                    &OnecatGdnSplitDesc {
                        mixed_qkvz: if fused_qkvz {
                            sc.d_fused_proj.as_ptr()
                        } else {
                            DevicePtr::null().as_ptr()
                        },
                        mixed_ba: if fused_ba {
                            sc.d_ba_fused.as_ptr()
                        } else {
                            DevicePtr::null().as_ptr()
                        },
                        out_qkv: if fused_qkvz {
                            sc.d_qkv.as_mut_ptr()
                        } else {
                            DeviceMutPtr::null().as_mut_ptr()
                        },
                        out_z: if fused_qkvz {
                            sc.d_z_or_gate.as_mut_ptr()
                        } else {
                            DeviceMutPtr::null().as_mut_ptr()
                        },
                        out_b: if fused_ba {
                            sc.d_b.as_mut_ptr()
                        } else {
                            DeviceMutPtr::null().as_mut_ptr()
                        },
                        out_a: if fused_ba {
                            sc.d_a.as_mut_ptr()
                        } else {
                            DeviceMutPtr::null().as_mut_ptr()
                        },
                        num_tokens,
                        qkv_dim: if fused_qkvz {
                            sh.gdn_pool.qkv_dim_local
                        } else {
                            0
                        },
                        z_dim: if fused_qkvz {
                            sh.gdn_pool.v_dim_local
                        } else {
                            0
                        },
                        ba_dim: if fused_ba {
                            sh.gdn_pool.v_heads_local
                        } else {
                            0
                        },
                    },
                    stream,
                )?;
            }
            let gdn_desc = OnecatGdnStepDesc {
                qkv: sc.d_qkv.as_ptr(),
                z: sc.d_z_or_gate.as_ptr(),
                b: sc.d_b.as_ptr(),
                a: sc.d_a.as_ptr(),
                conv_weight: gdn.conv_weight.as_ptr(),
                conv_bias: gdn.conv_bias.as_ptr(),
                a_log: gdn.a_log.as_ptr(),
                dt_bias: gdn.dt_bias.as_ptr(),
                norm_weight: gdn.norm_weight.as_ptr(),
                conv_state: state.conv_state.as_mut_ptr(),
                ssm_state: state.ssm_state.as_mut_ptr(),
                state_slots: ptrs.state_slots.as_typed_ptr::<i32>(),
                out_state_slots: ptrs.out_state_slots.as_typed_ptr::<i32>(),
                query_start_loc: ptrs.query_start_loc.as_typed_ptr::<i32>(),
                output: sc.d_attn_out.as_mut_ptr(),
                workspace: ws_ptr.as_mut_ptr(),
                workspace_bytes: ws_bytes,
                num_seqs,
                num_tokens,
                num_k_heads: sh.gdn_pool.k_heads_local,
                num_v_heads: sh.gdn_pool.v_heads_local,
                k_head_dim: sh.gdn_pool.k_head_dim,
                v_head_dim: sh.gdn_pool.v_head_dim,
                conv_kernel: sh.gdn_pool.conv_kernel,
                rms_eps: sh.rms_eps,
                dt_bias_fp32: true,
                // Verified against QwenGatedDeltaNetAttention: RMSNormGated uses w (not 1+w).
                gemma_norm: false,
            };
            if sh.gdn_pool.verify_replay_enabled() {
                ops_ssm::gdn_forward_vk(sess, &gdn_desc, stream)?;
            } else {
                ops_ssm::gdn_forward(sess, &gdn_desc, stream)?;
            }
            DevicePtr::null()
        };

        self.forward_row_parallel_direct_push(
            sess,
            dp_info,
            &gdn.out_proj,
            DevicePtr::from_buf(&sc.d_attn_out),
            attn_out_k16_ptr,
            DeviceMutPtr::from_buf(&sc.d_hidden),
            num_tokens,
            ws_ptr,
            ws_bytes,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_full_attn_block(
        &self,
        sess: &Session,
        lora: crate::blocks::lora::LayerLora<'_>,
        dp_info: Option<&DirectPushMailbox>,
        attn: &FullAttnLayerWeights,
        a_hidden_k16: DevicePtr,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        softmax_scale: f32,
        ptrs: &TargetForwardPtrs,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<bool> {
        let sh = self.shared;
        let sc = self.scratch;
        self.run_full_attn_qkv(
            sess,
            &attn.qkv,
            a_hidden_k16,
            num_tokens,
            ws_ptr,
            ws_bytes,
            stream,
        )?;

        lora.qkv(
            &sc.d_hidden,
            &sc.d_qkv,
            &sc.d_z_or_gate,
            &sc.d_k,
            &sc.d_v,
            stream,
        )?;
        let kv = sh.kv_arena.layer(attn.kv_layer_idx);
        if self.has_active_mrope {
            let mrope_desc = OnecatQkNormMropeKvDesc {
                q: sc.d_qkv.as_mut_ptr(),
                k: sc.d_k.as_mut_ptr(),
                v: sc.d_v.as_ptr(),
                q_norm_w: attn.q_norm_w.as_ptr(),
                k_norm_w: attn.k_norm_w.as_ptr(),
                cos_sin_cache: sh.cos_sin_cache.as_ptr(),
                mrope_positions: self.mrope_positions_ptr.as_typed_ptr::<i32>(),
                slot_mapping: ptrs.slot_mapping.as_typed_ptr::<i32>(),
                k_cache: kv.k_cache.as_mut_ptr(),
                v_cache: kv.v_cache.as_mut_ptr(),
                k_scales: kv.k_scales_mut_ptr(),
                v_scales: kv.v_scales_mut_ptr(),
                rope_theta: f64::from(sh.rope_theta),
                mrope_section: sh.mrope_section,
                num_tokens,
                num_q_heads: sh.local_q_heads,
                num_kv_heads: sh.local_kv_heads,
                head_dim: sh.head_dim,
                rotary_dim: sh.rotary_dim,
                qkv_stride: 0,
                kv_block_size: sh.kv_arena.block_size,
                eps: sh.rms_eps,
                kv_codec: sh.kv_arena.kv_codec,
                gemma_norm: sh.gemma_rms_norm,
                neox_style: true,
                interleaved_mrope: sh.mrope_interleaved,
            };
            ops_attention::qk_norm_mrope_kv_write(&mrope_desc, stream)?;
        } else {
            let qk_desc = OnecatQkNormRopeKvDesc {
                q: sc.d_qkv.as_mut_ptr(),
                k: sc.d_k.as_mut_ptr(),
                v: sc.d_v.as_ptr(),
                q_norm_w: attn.q_norm_w.as_ptr(),
                k_norm_w: attn.k_norm_w.as_ptr(),
                cos_sin_cache: sh.cos_sin_cache.as_ptr(),
                positions: ptrs.positions.as_typed_ptr::<i32>(),
                slot_mapping: ptrs.slot_mapping.as_typed_ptr::<i32>(),
                k_cache: kv.k_cache.as_mut_ptr(),
                v_cache: kv.v_cache.as_mut_ptr(),
                k_scales: kv.k_scales_mut_ptr(),
                v_scales: kv.v_scales_mut_ptr(),
                num_tokens,
                num_q_heads: sh.local_q_heads,
                num_kv_heads: sh.local_kv_heads,
                head_dim: sh.head_dim,
                rotary_dim: sh.rotary_dim,
                block_size: sh.kv_arena.block_size,
                rms_eps: sh.rms_eps,
                gemma_norm: sh.gemma_rms_norm,
                neox_style: true,
                kv_codec: sh.kv_arena.kv_codec,
            };
            ops_attention::qk_norm_rope_kv_write(&qk_desc, stream)?;
        }

        let pa_desc = OnecatPagedAttnDesc {
            q: sc.d_qkv.as_ptr(),
            k_cache: kv.k_cache.as_ptr(),
            v_cache: kv.v_cache.as_ptr(),
            k_scales: kv.k_scales_ptr(),
            v_scales: kv.v_scales_ptr(),
            block_table: ptrs.block_table.as_typed_ptr::<i32>(),
            seq_lens: ptrs.seq_lens.as_typed_ptr::<i32>(),
            query_start_loc: ptrs.query_start_loc.as_typed_ptr::<i32>(),
            output: sc.d_attn_out.as_mut_ptr(),
            workspace: ws_ptr.as_mut_ptr(),
            workspace_bytes: ws_bytes,
            num_seqs,
            num_tokens,
            max_q_len,
            max_kv_len,
            max_blocks_per_seq,
            num_q_heads: sh.local_q_heads,
            num_kv_heads: sh.local_kv_heads,
            head_dim: sh.head_dim,
            block_size: sh.kv_arena.block_size,
            sliding_window: 0,
            softmax_scale,
            kv_codec: sh.kv_arena.kv_codec,
            is_causal: true,
        };
        if attn.qkv.has_output_gate() {
            ops_attention::paged_attention_gated_fp16(
                sess,
                &pa_desc,
                DevicePtr::from_buf(&sc.d_z_or_gate),
                stream,
            )?;
        } else {
            ops_attention::paged_attention(sess, &pa_desc, stream)?;
        }

        let target = onecat_weights::lora::PeftLoraTarget::OProj;
        let pushed = self.forward_row_parallel_direct_push(
            sess,
            if lora.has(target) { None } else { dp_info },
            &attn.o_proj,
            DevicePtr::from_buf(&sc.d_attn_out),
            DevicePtr::null(),
            DeviceMutPtr::from_buf(&sc.d_hidden),
            num_tokens,
            ws_ptr,
            ws_bytes,
            stream,
        )?;
        lora.apply(target, &sc.d_attn_out, &sc.d_hidden, stream)?;
        Ok(pushed)
    }

    /// Compacts ONLY the `finished` rows (`(seq_idx, src_tok)` in strictly ascending order) of
    /// Q, optional output gate, pre-attention residual (broadcasting from SP owner when
    /// `used_fc_prefill_sp`), and block_table so final-chunk MTP prefill runs attention + O + MLP
    /// at `M = finished.len()` instead of `M = num_tokens`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn compact_mtp_prefill_rows(
        &self,
        comm: Option<&Comm>,
        mtp_sc: &Qwen35MtpCoreScratch<'_>,
        finished: &[(usize, usize)],
        has_gate: bool,
        used_fc_prefill_sp: bool,
        num_tokens: i32,
        max_blocks_per_seq: i32,
        block_table: DevicePtr,
        block_table_mut: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<()> {
        let sh = self.shared;
        let sc = self.scratch;
        let q_rb = (sh.local_q_heads * sh.head_dim) as usize * 2;
        let h_rb = (sh.hidden_size as usize) * 2;
        let bt_rb = (max_blocks_per_seq as usize) * 4;
        for (i, &(seq_idx, src_tok)) in finished.iter().enumerate() {
            if src_tok != i {
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf_offset(&sc.d_qkv, i * q_rb),
                    DevicePtr::from_buf_offset(&sc.d_qkv, src_tok * q_rb),
                    q_rb,
                    stream,
                )?;
                if has_gate {
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf_offset(&sc.d_z_or_gate, i * q_rb),
                        DevicePtr::from_buf_offset(&sc.d_z_or_gate, src_tok * q_rb),
                        q_rb,
                        stream,
                    )?;
                }
                if !used_fc_prefill_sp {
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf_offset(&sc.d_residual, i * h_rb),
                        DevicePtr::from_buf_offset(&sc.d_residual, src_tok * h_rb),
                        h_rb,
                        stream,
                    )?;
                }
            }
            if seq_idx != i {
                ops_mem::memcpy_d2d_async(
                    block_table_mut.byte_add(i * bt_rb),
                    block_table.byte_add(seq_idx * bt_rb),
                    bt_rb,
                    stream,
                )?;
            }
        }
        if used_fc_prefill_sp {
            let c = require_comm(comm, "Qwen35 MTP prefill compact residual")?;
            let tpr = (num_tokens as usize) / sh.tp_size;
            for (i, &(_, src_tok)) in finished.iter().enumerate() {
                let owner = (src_tok / tpr).min(sh.tp_size - 1);
                let dst = DeviceMutPtr::from_buf_offset(mtp_sc.d_norm_tmp, i * h_rb);
                if sh.rank == owner {
                    ops_mem::memcpy_d2d_async(
                        dst,
                        DevicePtr::from_buf_offset(&sc.d_residual, src_tok * h_rb),
                        h_rb,
                        stream,
                    )?;
                }
                ops_comm::broadcast(c, dst, h_rb, owner as i32, stream)?;
            }
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf(&sc.d_residual),
                DevicePtr::from_buf(mtp_sc.d_norm_tmp),
                finished.len() * h_rb,
                stream,
            )?;
        }
        Ok(())
    }
}
