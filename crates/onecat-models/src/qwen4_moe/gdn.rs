// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Qwen4-MoE GDN linear-attention block forward (safe Rust).

use std::ptr;

use anyhow::Result;
use onecat_ops::linear as ops_linear;
use onecat_ops::ssm as ops_ssm;
use onecat_ops::{
    DeviceMutPtr, DevicePtr, OnecatGdnSplitDesc, OnecatGdnStepDesc, OnecatGdnVerify3In1Desc,
    OnecatGemmFp16Desc, OnecatGemmFp16MultiDesc, OnecatGemmInt8Qpn8Desc, OnecatStream, Session,
};

use crate::LinearWeight;

use super::Qwen4MoeRank;
use super::linear::{linear_forward_fast, linear_forward_m8_or_fast};
use super::shared::Qwen4ExecView;
use super::types::{PackedM8Weight, Qwen4GdnBa, Qwen4GdnWeights, TargetStepPtrs};

impl Qwen4ExecView<'_> {
    /// Executes one Qwen4 GDN linear-attention block. Returns `Some(pw)` when `out_proj`
    /// is deferred into the immediately following 1-hop TP4 HCX kernel.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_gdn_block<'a>(
        &self,
        sess: &Session,
        gdn: &'a Qwen4GdnWeights,
        attn_in_ptr: DevicePtr,
        attn_out_dst: DeviceMutPtr,
        ptrs: &TargetStepPtrs,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        can_hcx_after_attn: bool,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<Option<&'a PackedM8Weight>> {
        let sh = self.shared;
        let sc = self.scratch;
        let spec_max_b = sh
            .dflash2
            .as_ref()
            .map(|d| d.max_batch)
            .or_else(|| sh.mtp.as_ref().map(|m| m.max_batch))
            .unwrap_or(0);
        let use_gdn_verify_3in1 = self.allow_verify_gdn_3in1
            && !ptrs.out_state_slots.is_null()
            && sh.gdn_pool.verify_replay_enabled()
            && spec_max_b > 0
            && (num_seqs as usize) <= spec_max_b
            // Stage 2 (wide verification): suffix rounds verify up to GDN_VERIFY_TMAX tokens.
            && (max_q_len as usize) <= crate::blocks::GDN_VERIFY_TMAX;
        let mut gdn_in_fused = false;
        let mut ba_is_fused = false;

        if self.allow_m8_decode_proj(max_q_len)
            && num_tokens <= 32
            && let Some(ref pw) = gdn.m8_in_proj
        {
            let outs_arr = [
                DeviceMutPtr::from_buf(&sc.d_qkv),
                DeviceMutPtr::from_buf(&sc.d_z_or_gate),
            ];
            if gdn.m8_in_ba_fused {
                let baw_opt: Option<(DevicePtr, i32)> = if let Some(ref ba_buf) = gdn.m8_ba_fp16 {
                    Some((DevicePtr::from_buf(ba_buf), gdn.m8_ba_n))
                } else if let Qwen4GdnBa::Fused(LinearWeight::Fp16 {
                    weight: baw,
                    n: ban,
                    ..
                }) = gdn.in_proj_ba
                {
                    Some((baw, ban))
                } else {
                    None
                };
                if let Some((baw, ban)) = baw_opt {
                    ops_linear::gemm_int8_qpn8_sm70(
                        &OnecatGemmInt8Qpn8Desc {
                            a: attn_in_ptr.as_ptr(),
                            codes: pw.codes.as_ptr(),
                            scales_f16: pw.scales_f16.as_ptr(),
                            outputs: DeviceMutPtr::slice_as_raw_ptrs(&outs_arr),
                            n_list: gdn.m8_in_ns.as_ptr(),
                            num_outs: gdn.m8_in_ns.len() as i32,
                            ba_weight: baw.as_ptr(),
                            b_out: sc.d_b.as_mut_ptr(),
                            a_out: sc.d_a.as_mut_ptr(),
                            ba_n: ban,
                            m: num_tokens,
                            k: pw.k,
                            alpha: 1.0,
                        },
                        stream,
                    )?;
                    gdn_in_fused = true;
                }
            } else {
                ops_linear::gemm_int8_qpn8_sm70(
                    &OnecatGemmInt8Qpn8Desc {
                        a: attn_in_ptr.as_ptr(),
                        codes: pw.codes.as_ptr(),
                        scales_f16: pw.scales_f16.as_ptr(),
                        outputs: DeviceMutPtr::slice_as_raw_ptrs(&outs_arr),
                        n_list: gdn.m8_in_ns.as_ptr(),
                        num_outs: gdn.m8_in_ns.len() as i32,
                        ba_weight: ptr::null(),
                        b_out: ptr::null_mut(),
                        a_out: ptr::null_mut(),
                        ba_n: 0,
                        m: num_tokens,
                        k: pw.k,
                        alpha: 1.0,
                    },
                    stream,
                )?;
                match &gdn.in_proj_ba {
                    Qwen4GdnBa::Fused(ba) => {
                        linear_forward_fast(
                            ba,
                            sess,
                            attn_in_ptr,
                            DeviceMutPtr::from_buf(&sc.d_ba_fused),
                            num_tokens,
                            1.0,
                            ws_ptr,
                            ws_bytes,
                            stream,
                        )?;
                        ba_is_fused = true;
                        if !use_gdn_verify_3in1 {
                            ops_ssm::gdn_split_qkvz_ba(
                                &OnecatGdnSplitDesc {
                                    mixed_ba: sc.d_ba_fused.as_ptr(),
                                    out_b: sc.d_b.as_mut_ptr(),
                                    out_a: sc.d_a.as_mut_ptr(),
                                    num_tokens,
                                    ba_dim: sh.gdn_pool.v_heads_local,
                                    ..Default::default()
                                },
                                stream,
                            )?;
                        }
                    }
                    Qwen4GdnBa::Separate {
                        in_proj_a,
                        in_proj_b,
                    } => {
                        linear_forward_fast(
                            in_proj_a,
                            sess,
                            attn_in_ptr,
                            DeviceMutPtr::from_buf(&sc.d_a),
                            num_tokens,
                            1.0,
                            ws_ptr,
                            ws_bytes,
                            stream,
                        )?;
                        linear_forward_fast(
                            in_proj_b,
                            sess,
                            attn_in_ptr,
                            DeviceMutPtr::from_buf(&sc.d_b),
                            num_tokens,
                            1.0,
                            ws_ptr,
                            ws_bytes,
                            stream,
                        )?;
                    }
                }
                gdn_in_fused = true;
            }
        }

        if !gdn_in_fused
            && num_tokens <= 8
            && let (
                LinearWeight::Fp16 {
                    weight: qw,
                    n: qn,
                    k: qk,
                },
                LinearWeight::Fp16 {
                    weight: zw,
                    n: zn,
                    k: zk,
                },
                Qwen4GdnBa::Fused(LinearWeight::Fp16 {
                    weight: baw,
                    n: 16,
                    k: bak,
                }),
            ) = (&gdn.in_proj_qkv, &gdn.in_proj_z, &gdn.in_proj_ba)
            && *qk == *zk
            && *qk == *bak
            && (*qk % 64) == 0
            && (*qn % 16) == 0
            && (*zn % 16) == 0
        {
            let ws_arr = [*qw, *zw];
            let outs_arr = [
                DeviceMutPtr::from_buf(&sc.d_qkv),
                DeviceMutPtr::from_buf(&sc.d_z_or_gate),
            ];
            let ns_arr = [*qn, *zn];
            ops_linear::gemm_fp16_multi5_sm70(
                &OnecatGemmFp16MultiDesc {
                    a: attn_in_ptr.as_ptr(),
                    weights: DevicePtr::slice_as_raw_ptrs(&ws_arr),
                    outputs: DeviceMutPtr::slice_as_raw_ptrs(&outs_arr),
                    n_list: ns_arr.as_ptr(),
                    num_outs: ns_arr.len() as i32,
                    w_tail16: baw.as_ptr(),
                    out_tail16: sc.d_ba_fused.as_mut_ptr(),
                    m: num_tokens,
                    k: *qk,
                },
                stream,
            )?;
            ba_is_fused = true;
            if !use_gdn_verify_3in1 {
                ops_ssm::gdn_split_qkvz_ba(
                    &OnecatGdnSplitDesc {
                        mixed_ba: sc.d_ba_fused.as_ptr(),
                        out_b: sc.d_b.as_mut_ptr(),
                        out_a: sc.d_a.as_mut_ptr(),
                        num_tokens,
                        ba_dim: sh.gdn_pool.v_heads_local,
                        ..Default::default()
                    },
                    stream,
                )?;
            }
            gdn_in_fused = true;
        }

        if !gdn_in_fused {
            linear_forward_fast(
                &gdn.in_proj_qkv,
                sess,
                attn_in_ptr,
                DeviceMutPtr::from_buf(&sc.d_qkv),
                num_tokens,
                1.0,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
            linear_forward_fast(
                &gdn.in_proj_z,
                sess,
                attn_in_ptr,
                DeviceMutPtr::from_buf(&sc.d_z_or_gate),
                num_tokens,
                1.0,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
            match &gdn.in_proj_ba {
                Qwen4GdnBa::Fused(ba_proj) => {
                    linear_forward_fast(
                        ba_proj,
                        sess,
                        attn_in_ptr,
                        DeviceMutPtr::from_buf(&sc.d_ba_fused),
                        num_tokens,
                        1.0,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    )?;
                    ba_is_fused = true;
                    if !use_gdn_verify_3in1 {
                        ops_ssm::gdn_split_qkvz_ba(
                            &OnecatGdnSplitDesc {
                                mixed_ba: sc.d_ba_fused.as_ptr(),
                                out_b: sc.d_b.as_mut_ptr(),
                                out_a: sc.d_a.as_mut_ptr(),
                                num_tokens,
                                ba_dim: sh.gdn_pool.v_heads_local,
                                ..Default::default()
                            },
                            stream,
                        )?;
                    }
                }
                Qwen4GdnBa::Separate {
                    in_proj_a,
                    in_proj_b,
                } => {
                    // When load-time packed `m8_ba_fp16` (`[W_b; W_a]`, `[2*V, H]` FP16) is
                    // available, fuse `in_proj_b` + `in_proj_a` into one `N = 2*V` GEMM + split
                    // instead of two narrow `N = V` split-K GEMMs + two splitKreduce passes.
                    if let Some(ref ba_buf) = gdn.m8_ba_fp16
                        && gdn.m8_ba_n == 2 * sh.gdn_pool.v_heads_local
                        && let LinearWeight::Fp16 { k: ak, .. } = *in_proj_a
                        && let LinearWeight::Fp16 { k: bk, .. } = *in_proj_b
                        && ak == sh.hidden_size
                        && bk == sh.hidden_size
                    {
                        ops_linear::gemm_fp16(
                            sess,
                            &OnecatGemmFp16Desc {
                                a: attn_in_ptr.as_ptr(),
                                b: ba_buf.as_ptr(),
                                bias: ptr::null(),
                                c: sc.d_ba_fused.as_mut_ptr(),
                                m: num_tokens,
                                n: gdn.m8_ba_n,
                                k: sh.hidden_size,
                                alpha: 1.0,
                                beta: 0.0,
                                out_fp32: false,
                                accumulate_fp32: true,
                            },
                            stream,
                        )?;
                        ba_is_fused = true;
                        if !use_gdn_verify_3in1 {
                            ops_ssm::gdn_split_qkvz_ba(
                                &OnecatGdnSplitDesc {
                                    mixed_ba: sc.d_ba_fused.as_ptr(),
                                    out_b: sc.d_b.as_mut_ptr(),
                                    out_a: sc.d_a.as_mut_ptr(),
                                    num_tokens,
                                    ba_dim: sh.gdn_pool.v_heads_local,
                                    ..Default::default()
                                },
                                stream,
                            )?;
                        }
                    } else {
                        linear_forward_fast(
                            in_proj_a,
                            sess,
                            attn_in_ptr,
                            DeviceMutPtr::from_buf(&sc.d_a),
                            num_tokens,
                            1.0,
                            ws_ptr,
                            ws_bytes,
                            stream,
                        )?;
                        linear_forward_fast(
                            in_proj_b,
                            sess,
                            attn_in_ptr,
                            DeviceMutPtr::from_buf(&sc.d_b),
                            num_tokens,
                            1.0,
                            ws_ptr,
                            ws_bytes,
                            stream,
                        )?;
                    }
                }
            }
        }

        let state = &sh.gdn_pool.layers[gdn.gdn_state_idx];
        let gdn_rms_eps = if sh.gdn_sigmoid_output_gate {
            -sh.rms_eps
        } else {
            sh.rms_eps
        };
        if use_gdn_verify_3in1 {
            let (rbuf_ptr, chist_ptr) = sh.gdn_pool.layer_replay_ptrs(gdn.gdn_state_idx)?;
            let b_ptr = if ba_is_fused {
                DevicePtr::from_buf(&sc.d_ba_fused)
            } else {
                DevicePtr::from_buf(&sc.d_b)
            };
            let a_ptr = if ba_is_fused {
                DevicePtr::from_buf_offset(&sc.d_ba_fused, (sh.gdn_pool.v_heads_local as usize) * 2)
            } else {
                DevicePtr::from_buf(&sc.d_a)
            };
            let ba_stride = if ba_is_fused {
                2 * sh.gdn_pool.v_heads_local
            } else {
                sh.gdn_pool.v_heads_local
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
                    qkv_ptr: sc.d_qkv.as_ptr(),
                    z_ptr: sc.d_z_or_gate.as_ptr(),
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
                    state_slots: ptrs.gdn_state_slots.as_typed_ptr::<i32>(),
                    query_start_loc: ptrs.q_start.as_typed_ptr::<i32>(),
                    replay_lens: ptrs.gdn_replay_lens.as_typed_ptr::<i32>(),
                    rmap: ptrs.gdn_rmap.as_typed_ptr::<i32>(),
                    output: sc.d_attn_out.as_mut_ptr(),
                    out_k16: ptr::null_mut(),
                    o_f32_scratch,
                    num_seqs,
                    num_tokens,
                    num_k_heads: sh.gdn_pool.k_heads_local,
                    num_v_heads: sh.gdn_pool.v_heads_local,
                    num_slots: (sh.gdn_pool.phys_usable_slots + 1) as i32,
                    rbuf_nmax: sh.gdn_pool.rbuf_nmax() as i32,
                    qkv_row_stride: sh.gdn_pool.qkv_dim_local,
                    z_row_stride: sh.gdn_pool.v_dim_local,
                    ba_row_stride: ba_stride,
                    rms_eps: gdn_rms_eps,
                    dt_bias_fp32: true,
                    gemma_norm: false,
                },
                stream,
            )?;
        } else {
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
                state_slots: ptrs.gdn_state_slots.as_typed_ptr::<i32>(),
                out_state_slots: ptrs.out_state_slots.as_typed_ptr::<i32>(),
                query_start_loc: ptrs.q_start.as_typed_ptr::<i32>(),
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
                rms_eps: gdn_rms_eps,
                dt_bias_fp32: true,
                gemma_norm: false,
            };
            if sh.gdn_pool.verify_replay_enabled() {
                ops_ssm::gdn_forward_vk(sess, &gdn_desc, stream)?;
            } else {
                ops_ssm::gdn_forward(sess, &gdn_desc, stream)?;
            }
        }

        let mut attn_oproj_fused_qpn8: Option<&'a PackedM8Weight> = None;
        if can_hcx_after_attn
            && self.allow_m8_decode_proj(max_q_len)
            && let Some(ref pw) = gdn.m8_out_proj
            && ((pw.k == 1024 && pw.n == 2048) || (pw.k == 1536 && pw.n == 2560))
        {
            attn_oproj_fused_qpn8 = Some(pw);
        }
        if attn_oproj_fused_qpn8.is_none() {
            let m8_out_proj = if self.allow_m8_decode_proj(max_q_len) {
                gdn.m8_out_proj.as_ref()
            } else {
                None
            };
            linear_forward_m8_or_fast(
                &gdn.out_proj,
                m8_out_proj,
                sess,
                DevicePtr::from_buf(&sc.d_attn_out),
                attn_out_dst,
                num_tokens,
                1.0,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
        }
        Ok(attn_oproj_fused_qpn8)
    }
}

impl Qwen4MoeRank {
    /// Restores ALL Qwen4 recurrent states (30-layer GDN conv/ssm, 10-layer QSA raw-K rings,
    /// standalone MTP QSA rings, and Layer-1 PLE dilated conv + CPU n-gram history) from dedicated
    /// prefix-snapshot slots `(src_prefix, dst_active_log)` BEFORE `prepare_step` runs.
    pub(super) fn restore_gdn_states_impl(
        &mut self,
        copies: &[(i32, i32)],
        stream: OnecatStream,
    ) -> Result<()> {
        self.shared
            .restore_recurrent_slots_shared(copies, true, stream)
    }

    /// Saves ALL Qwen4 recurrent states (GDN conv/ssm, QSA raw-K rings, standalone MTP QSA rings,
    /// Layer-1 PLE conv + n-gram) from active slots into dedicated prefix-snapshot slots
    /// `(src_active_log, dst_prefix)` AFTER prefill chunk forward completes.
    pub(super) fn save_gdn_states_impl(
        &mut self,
        copies: &[(i32, i32)],
        stream: OnecatStream,
    ) -> Result<()> {
        self.shared.save_recurrent_slots_shared(copies, stream)
    }
}
