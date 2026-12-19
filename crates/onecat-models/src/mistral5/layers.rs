// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Mistral 5 (NemoChonk) 40-Block Wide-Residual + GDP + DSA +
// Clamped-ReLU2 Dense + Shortcut LatentMoE Backbone (pure safe Rust, zero unsafe, zero panic).

use std::ptr;

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::linear as ops_linear;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::ssm as ops_ssm;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatCommWideResDesc, OnecatDtype, OnecatGdpStepDesc,
    OnecatGemmFp16Desc, OnecatRmsNormDesc, OnecatStream, OnecatWideResDesc, Session,
};

use crate::GraphCaptureDims;
use crate::blocks::{LayerCancelPacer, StepCancelContext, require_comm};

use super::dsa::DsaLayerArgs;
use super::m8_pack::{M8_PACKED_MAX_TOKENS, forward_m8_packed, forward_m8_packed_relu2};
use super::types::{
    Mistral5BlockWeights, Mistral5DenseFfnWeights, Mistral5ExecView, Mistral5FfnWeights,
    Mistral5GdpWeights, Mistral5MixerWeights, WideResLogits,
};

struct WideReadPair {
    r1: DevicePtr,
    nw1: DevicePtr,
    o1: DeviceMutPtr,
    r2: DevicePtr,
    nw2: DevicePtr,
    o2: DeviceMutPtr,
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn rms_norm_fp16(
    input: DevicePtr,
    weight: DevicePtr,
    output: DeviceMutPtr,
    num_tokens: i32,
    hidden_size: i32,
    eps: f32,
    stream: OnecatStream,
) -> Result<()> {
    let desc = OnecatRmsNormDesc {
        input: input.as_ptr(),
        weight: weight.as_ptr(),
        output: output.as_mut_ptr(),
        num_tokens,
        hidden_size,
        eps,
        gemma_style: false,
        ..Default::default()
    };
    ops_norm::rms_norm_fp16(&desc, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn gemm_fp16_beta(
    sess: &Session,
    a: DevicePtr,
    b: DevicePtr,
    c: DeviceMutPtr,
    m: i32,
    n: i32,
    k: i32,
    beta: f32,
    out_fp32: bool,
    stream: OnecatStream,
) -> Result<()> {
    let desc = OnecatGemmFp16Desc {
        a: a.as_ptr(),
        b: b.as_ptr(),
        c: c.as_mut_ptr(),
        m,
        n,
        k,
        alpha: 1.0,
        beta,
        out_fp32,
        accumulate_fp32: true,
        ..Default::default()
    };
    ops_linear::gemm_fp16(sess, &desc, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn gemm_fp16(
    sess: &Session,
    a: DevicePtr,
    b: DevicePtr,
    c: DeviceMutPtr,
    m: i32,
    n: i32,
    k: i32,
    out_fp32: bool,
    stream: OnecatStream,
) -> Result<()> {
    gemm_fp16_beta(sess, a, b, c, m, n, k, 0.0, out_fp32, stream)
}

#[inline]
pub(super) fn all_reduce_fp16(
    tp_size: usize,
    comm: Option<&Comm>,
    buf: DeviceMutPtr,
    elems: usize,
    label: &str,
    stream: OnecatStream,
) -> Result<()> {
    if tp_size > 1 {
        let c = require_comm(comm, label)?;
        ops_comm::all_reduce(
            c,
            buf.as_const(),
            buf,
            elems,
            OnecatDtype::ONECAT_DTYPE_FP16,
            stream,
        )?;
    }
    Ok(())
}

impl Mistral5ExecView<'_> {
    #[inline]
    fn block_pre_read(&self, block: &Mistral5BlockWeights) -> WideReadPair {
        let (r2, nw2, o2) = match &block.ffn {
            Mistral5FfnWeights::LatentMoE(moe) if !moe.shortcut_read_logit.is_null() => (
                moe.shortcut_read_logit,
                moe.shortcut_norm,
                DeviceMutPtr::from_buf(&self.scratch.d_norm2),
            ),
            _ => (DevicePtr::null(), DevicePtr::null(), DeviceMutPtr::null()),
        };
        WideReadPair {
            r1: block.attn_conn.read,
            nw1: block.attn_norm,
            o1: DeviceMutPtr::from_buf(&self.scratch.d_norm1),
            r2,
            nw2,
            o2,
        }
    }

    #[inline]
    fn single_read(r1: DevicePtr, nw1: DevicePtr, o1: DeviceMutPtr) -> WideReadPair {
        WideReadPair {
            r1,
            nw1,
            o1,
            r2: DevicePtr::null(),
            nw2: DevicePtr::null(),
            o2: DeviceMutPtr::null(),
        }
    }

    /// Launches fused Wide-Residual write (optional) + 1-or-2 stream read + RMSNorm,
    /// with a single-stream fallback when synthetic configs omit wide-res logits.
    fn wide_res_step(
        &self,
        write_conn: Option<WideResLogits>,
        update: DevicePtr,
        reads: &WideReadPair,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let sh = self.shared;
        let (h, eps, d_st) = (sh.ctx.hidden_size, sh.ctx.rms_eps, &self.scratch.d_streams);
        if sh.wide_streams <= 1
            && (write_conn.is_some_and(|c| c.write.is_null()) || reads.r1.is_null())
        {
            let st_p = DevicePtr::from_buf(d_st);
            if write_conn.is_some() && !update.is_null() {
                let n = (num_tokens as i64) * (h as i64);
                ops_norm::add_fp16(st_p, update, DeviceMutPtr::from_buf(d_st), n, stream)?;
            }
            if !reads.nw1.is_null() && !reads.o1.is_null() {
                rms_norm_fp16(st_p, reads.nw1, reads.o1, num_tokens, h, eps, stream)?;
            }
            if !reads.nw2.is_null() && !reads.o2.is_null() {
                rms_norm_fp16(st_p, reads.nw2, reads.o2, num_tokens, h, eps, stream)?;
            }
            return Ok(());
        }
        let (st_out, upd_p, wl, rl) = match write_conn {
            Some(c) => (
                d_st.as_mut_ptr(),
                update.as_ptr(),
                c.write.as_typed_ptr::<f32>(),
                c.retention.as_typed_ptr::<f32>(),
            ),
            None => (ptr::null_mut(), ptr::null(), ptr::null(), ptr::null()),
        };
        let desc = OnecatWideResDesc {
            streams_in: d_st.as_ptr(),
            streams_out: st_out,
            update: upd_p,
            extra_update: ptr::null(),
            write_logit: wl,
            retention_logit: rl,
            read_logit1: reads.r1.as_typed_ptr::<f32>(),
            norm_weight1: reads.nw1.as_ptr(),
            out1: reads.o1.as_mut_ptr(),
            read_logit2: reads.r2.as_typed_ptr::<f32>(),
            norm_weight2: reads.nw2.as_ptr(),
            out2: reads.o2.as_mut_ptr(),
            num_tokens,
            num_streams: sh.wide_streams,
            hidden_size: h,
            max_forget: sh.wide_max_forget,
            eps1: eps,
            eps2: eps,
        };
        ops_norm::wide_res_write_read_rmsnorm_fp16(&desc, stream)
    }

    /// Fuses TP2/TP4 NVLink AllReduce directly into Wide Residual write+read+RMSNorm:
    /// - `fuse_ar_decode` (`M <= 64`): 1-stage sentinel-push AllReduce + Wide-Res + RMSNorm
    /// - `fuse_ar_prefill` (`M > 64`, `M % TP == 0`): sequence-parallel RS + 1/TP Wide-Res + RMSNorm + AG
    #[allow(clippy::too_many_arguments)]
    fn wide_res_ar_step(
        &self,
        comm: Option<&Comm>,
        write_conn: WideResLogits,
        update: DevicePtr,
        reads: &WideReadPair,
        num_tokens: i32,
        fuse_ar_decode: bool,
        fuse_ar_prefill: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        if (fuse_ar_decode || fuse_ar_prefill)
            && let Some(c) = comm
        {
            let sh = self.shared;
            let (h, eps, d_st) = (sh.ctx.hidden_size, sh.ctx.rms_eps, &self.scratch.d_streams);
            let desc = OnecatCommWideResDesc {
                streams_in: d_st.as_ptr(),
                streams_out: d_st.as_mut_ptr(),
                update_partial: update.as_ptr(),
                write_logit: write_conn.write.as_typed_ptr::<f32>(),
                retention_logit: write_conn.retention.as_typed_ptr::<f32>(),
                read_logit1: reads.r1.as_typed_ptr::<f32>(),
                norm_weight1: reads.nw1.as_ptr(),
                out1: reads.o1.as_mut_ptr(),
                read_logit2: reads.r2.as_typed_ptr::<f32>(),
                norm_weight2: reads.nw2.as_ptr(),
                out2: reads.o2.as_mut_ptr(),
                num_tokens,
                num_streams: sh.wide_streams,
                hidden_size: h,
                max_forget: sh.wide_max_forget,
                eps1: eps,
                eps2: eps,
            };
            if fuse_ar_prefill {
                return ops_comm::prefill_push_rs_wide_res_rmsnorm_ag_fp16(c, &desc, stream);
            }
            return ops_comm::push_1stage_wide_res_rmsnorm_fp16(c, &desc, stream);
        }
        self.wide_res_step(Some(write_conn), update, reads, num_tokens, stream)
    }

    /// Runs the 40-block Mistral 5 backbone and writes final normalized hidden states
    /// `[dims.num_tokens, hidden_size]` FP16 into `self.scratch.d_hidden`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_backbone(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        out_state_slots: Option<DevicePtr>,
        vision: Option<&mut super::vision::Mistral5VisionState>,
        cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<bool> {
        let (num_seqs, num_tokens) = (dims.num_seqs, dims.num_tokens);
        if num_seqs <= 0 || num_tokens <= 0 {
            return Ok(true);
        }
        let sh = self.shared;
        let (h, num_blocks, sc) = (sh.ctx.hidden_size, sh.weights.blocks.len(), self.scratch);
        let d_hid_p = DevicePtr::from_buf(&sc.d_hidden);
        let d_hid_m = DeviceMutPtr::from_buf(&sc.d_hidden);
        sh.weights.embed.lookup_with_scratch(
            comm,
            DevicePtr::from_buf(&self.step_io.d_token_ids),
            d_hid_m,
            self.d_embed_local_ids,
            num_tokens,
            stream,
        )?;
        if let Some(vis) = vision {
            vis.encode_and_scatter_if_pending(sess, comm, d_hid_m, num_tokens, stream)?;
        }
        ops_norm::wide_res_init_fp16(
            d_hid_p,
            DeviceMutPtr::from_buf(&sc.d_streams),
            num_tokens,
            sh.wide_streams,
            h,
            stream,
        )?;
        if num_blocks == 0 {
            rms_norm_fp16(
                d_hid_p,
                sh.weights.final_norm,
                d_hid_m,
                num_tokens,
                h,
                sh.ctx.rms_eps,
                stream,
            )?;
            return Ok(true);
        }

        let init_reads = self.block_pre_read(&sh.weights.blocks[0]);
        self.wide_res_step(None, DevicePtr::null(), &init_reads, num_tokens, stream)?;
        let wide_res_comm_ok = (sh.ctx.tp_size == 2 || sh.ctx.tp_size == 4)
            && sh.wide_streams == 3
            && comm.is_some_and(|c| c.has_nvlink_p2p())
            && (h & 7) == 0
            && h <= 6144;
        let fuse_ar_decode = self.allow_fused_1stage_ar && wide_res_comm_ok && num_tokens <= 64;
        let fuse_ar_prefill = wide_res_comm_ok
            && num_tokens > 64
            && (num_tokens as usize).is_multiple_of(sh.ctx.tp_size);
        let fuse_ar = fuse_ar_decode || fuse_ar_prefill;
        let mut mode_a_compacted = false;
        let mut pacer = LayerCancelPacer::new(cancel, num_tokens);

        for b_idx in 0..num_blocks {
            if pacer.before_layer(b_idx)? {
                return Ok(false);
            }
            let block = &sh.weights.blocks[b_idx];
            match &block.mixer {
                Mistral5MixerWeights::Gdp(gdp) => {
                    let li = block.spec.gdp_layer_idx.ok_or_else(|| {
                        anyhow::anyhow!("block {b_idx} GDP missing gdp_layer_idx")
                    })?;
                    self.forward_gdp_mixer(
                        sess,
                        comm,
                        gdp,
                        li,
                        num_seqs,
                        num_tokens,
                        out_state_slots,
                        fuse_ar,
                        stream,
                    )?;
                }
                Mistral5MixerWeights::Dsa(dsa) => {
                    let li = block.spec.dsa_layer_idx.ok_or_else(|| {
                        anyhow::anyhow!("block {b_idx} DSA missing dsa_layer_idx")
                    })?;
                    let kv_layer = sh
                        .dsa_kv
                        .layers
                        .get(li)
                        .ok_or_else(|| anyhow::anyhow!("DSA layer {li} out of bounds"))?;
                    let dsa_args = DsaLayerArgs {
                        dsa,
                        kv_layer,
                        kv_codec: sh.dsa_kv.kv_codec,
                        normed_attn: DevicePtr::from_buf(&sc.d_norm1),
                        block_table: DevicePtr::from_buf(&self.step_io.d_block_table),
                        token_to_seq: DevicePtr::from_buf(&self.step_io.d_token_to_seq),
                        positions: DevicePtr::from_buf(&self.step_io.d_positions),
                        seq_lens: DevicePtr::from_buf(&self.step_io.d_seq_lens),
                        out_attn: DeviceMutPtr::from_buf(&sc.d_update),
                        num_seqs,
                        num_tokens,
                        max_q_len: dims.max_q_len,
                        max_kv_len: dims.max_kv_len,
                        max_blocks_per_seq: dims.max_blocks_per_seq,
                        defer_output_ar: fuse_ar,
                    };
                    self.forward_dsa_layer(sess, comm, &dsa_args, &mut mode_a_compacted, stream)?;
                }
            }

            let next_reads = if b_idx + 1 < num_blocks {
                self.block_pre_read(&sh.weights.blocks[b_idx + 1])
            } else {
                Self::single_read(
                    sh.weights.wide_readout_logit,
                    sh.weights.final_norm,
                    d_hid_m,
                )
            };
            let upd = DevicePtr::from_buf(&sc.d_update);
            if matches!(block.ffn, Mistral5FfnWeights::None) {
                self.wide_res_ar_step(
                    comm,
                    block.attn_conn,
                    upd,
                    &next_reads,
                    num_tokens,
                    fuse_ar_decode,
                    fuse_ar_prefill,
                    stream,
                )?;
            } else {
                let ffn_conn = block
                    .ffn_conn
                    .ok_or_else(|| anyhow::anyhow!("block {b_idx} FFN missing ffn_conn"))?;
                let ffn_r = Self::single_read(
                    ffn_conn.read,
                    block.ffn_norm,
                    DeviceMutPtr::from_buf(&sc.d_norm1),
                );
                self.wide_res_ar_step(
                    comm,
                    block.attn_conn,
                    upd,
                    &ffn_r,
                    num_tokens,
                    fuse_ar_decode,
                    fuse_ar_prefill,
                    stream,
                )?;
                match &block.ffn {
                    Mistral5FfnWeights::Dense(dense) => {
                        self.forward_dense_ffn(sess, comm, dense, num_tokens, fuse_ar, stream)?;
                    }
                    Mistral5FfnWeights::LatentMoE(moe) => {
                        let sc_in = if moe.shortcut_read_logit.is_null() {
                            DevicePtr::from_buf(&sc.d_norm1)
                        } else {
                            DevicePtr::from_buf(&sc.d_norm2)
                        };
                        self.forward_latent_moe(
                            sess,
                            comm,
                            moe,
                            DevicePtr::from_buf(&sc.d_norm1),
                            sc_in,
                            DeviceMutPtr::from_buf(&sc.d_update),
                            num_tokens,
                            fuse_ar,
                            stream,
                        )?;
                    }
                    Mistral5FfnWeights::None => {}
                }
                self.wide_res_ar_step(
                    comm,
                    ffn_conn,
                    upd,
                    &next_reads,
                    num_tokens,
                    fuse_ar_decode,
                    fuse_ar_prefill,
                    stream,
                )?;
            }
            pacer.after_layer(b_idx, stream)?;
        }
        Ok(!pacer.check_before_head(num_blocks))
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_gdp_mixer(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        gdp: &Mistral5GdpWeights,
        gdp_layer_idx: usize,
        num_seqs: i32,
        num_tokens: i32,
        out_state_slots: Option<DevicePtr>,
        defer_output_ar: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let sh = self.shared;
        let state = sh
            .gdn_pool
            .layers
            .get(gdp_layer_idx)
            .ok_or_else(|| anyhow::anyhow!("GDP layer {gdp_layer_idx} out of bounds"))?;
        let (sc, h, conv_dim) = (self.scratch, sh.ctx.hidden_size, sh.gdp_conv_dim_local);
        let out_dim = sh.local_v_heads * sh.gdp_v_dim;
        let qkv_gate_dim = conv_dim + out_dim;
        let db_dim = sh.local_v_heads * (1 + sh.gdp_rank);
        let fused_stride = ((qkv_gate_dim + db_dim) as usize).next_multiple_of(32) as i32;
        let norm1 = DevicePtr::from_buf(&sc.d_norm1);

        if (1..=M8_PACKED_MAX_TOKENS).contains(&num_tokens)
            && let Some(ref m8) = gdp.wqkv_gate_m8
        {
            forward_m8_packed(
                m8,
                norm1,
                DeviceMutPtr::from_buf(&sc.d_qkv_gate),
                num_tokens,
                stream,
            )?;
        } else {
            gemm_fp16(
                sess,
                norm1,
                DevicePtr::from_buf(&gdp.wqkv_gate),
                DeviceMutPtr::from_buf(&sc.d_qkv_gate),
                num_tokens,
                fused_stride,
                h,
                false,
                stream,
            )?;
        }

        let gdp_desc = OnecatGdpStepDesc {
            qkv_raw: sc.d_qkv_gate.as_ptr(),
            gate_z: DevicePtr::from_buf_offset(&sc.d_qkv_gate, (conv_dim as usize) * 2).as_ptr(),
            decay_raw: DevicePtr::from_buf_offset(&sc.d_qkv_gate, (qkv_gate_dim as usize) * 2)
                .as_ptr(),
            beta_raw: DevicePtr::from_buf_offset(
                &sc.d_qkv_gate,
                ((qkv_gate_dim + sh.local_v_heads) as usize) * 2,
            )
            .as_ptr(),
            conv_weight: gdp.conv1d_weight.as_ptr(),
            conv_bias: gdp.conv1d_bias.as_ptr(),
            a_log: gdp.a_log.as_ptr(),
            dt_bias: gdp.dt_bias.as_ptr(),
            o_norm_weight: gdp.o_norm.as_ptr(),
            conv_state: state.conv_state.as_mut_ptr(),
            ssm_state: state.ssm_state.as_mut_ptr(),
            state_slots: DevicePtr::from_buf(self.d_gdn_state_slots).as_typed_ptr::<i32>(),
            out_state_slots: DevicePtr::from_opt(out_state_slots).as_typed_ptr::<i32>(),
            query_start_loc: DevicePtr::from_buf(&self.step_io.d_query_start_loc)
                .as_typed_ptr::<i32>(),
            qkv_conv_scratch: sc.d_conv_scratch.as_mut_ptr(),
            o_f32_scratch: DeviceMutPtr::from_buf(&sc.d_o_f32).as_typed_mut_ptr::<f32>(),
            output: sc.d_gdp_out.as_mut_ptr(),
            num_seqs,
            num_tokens,
            num_k_heads: sh.local_k_heads,
            num_v_heads: sh.local_v_heads,
            k_head_dim: sh.gdp_k_dim,
            v_head_dim: sh.gdp_v_dim,
            householder_rank: sh.gdp_rank,
            conv_kernel: sh.gdp_conv_kernel,
            qkv_row_stride: fused_stride,
            z_row_stride: fused_stride,
            decay_row_stride: fused_stride,
            beta_row_stride: fused_stride,
            out_row_stride: out_dim,
            rms_eps: sh.ctx.rms_eps,
            qk_l2_eps: 1e-6,
            decay_lower_bound: 0.0,
            dt_bias_fp32: true,
            norm_before_gate: false,
            per_channel_norm_weight: true,
        };
        ops_ssm::gdp_forward(sess, &gdp_desc, stream)?;

        if (1..=M8_PACKED_MAX_TOKENS).contains(&num_tokens)
            && let Some(ref m8) = gdp.o_proj_m8
        {
            forward_m8_packed(
                m8,
                DevicePtr::from_buf(&sc.d_gdp_out),
                DeviceMutPtr::from_buf(&sc.d_update),
                num_tokens,
                stream,
            )?;
        } else {
            let (ws, ws_b) = (sc.d_workspace.as_mut_ptr(), sc.d_workspace.len());
            gdp.o_proj.forward(
                sess,
                sc.d_gdp_out.as_ptr(),
                sc.d_update.as_mut_ptr(),
                num_tokens,
                ws,
                ws_b,
                stream,
            )?;
        }
        if !defer_output_ar {
            all_reduce_fp16(
                sh.ctx.tp_size,
                comm,
                DeviceMutPtr::from_buf(&sc.d_update),
                (num_tokens as usize) * (h as usize),
                "Mistral5 GDP o_proj AllReduce",
                stream,
            )?;
        }
        Ok(())
    }

    fn forward_dense_ffn(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        dense: &Mistral5DenseFfnWeights,
        num_tokens: i32,
        defer_output_ar: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let (sh, sc) = (self.shared, self.scratch);
        let (ws, ws_b) = (sc.d_workspace.as_mut_ptr(), sc.d_workspace.len());
        if (1..=M8_PACKED_MAX_TOKENS).contains(&num_tokens)
            && let Some(ref m8) = dense.w1_m8
        {
            forward_m8_packed_relu2(
                m8,
                DevicePtr::from_buf(&sc.d_norm1),
                DeviceMutPtr::from_buf(&sc.d_ffn_inter),
                num_tokens,
                sh.moe_clamp_limit,
                stream,
            )?;
        } else {
            dense.w1.forward(
                sess,
                sc.d_norm1.as_ptr(),
                sc.d_ffn_inter.as_mut_ptr(),
                num_tokens,
                ws,
                ws_b,
                stream,
            )?;
            ops_norm::clamped_relu2_fp16(
                DevicePtr::from_buf(&sc.d_ffn_inter),
                DeviceMutPtr::from_buf(&sc.d_ffn_inter),
                (num_tokens as i64) * (sh.dense_inter_local as i64),
                sh.moe_clamp_limit,
                stream,
            )?;
        }
        if (1..=M8_PACKED_MAX_TOKENS).contains(&num_tokens)
            && let Some(ref m8) = dense.w2_m8
        {
            forward_m8_packed(
                m8,
                DevicePtr::from_buf(&sc.d_ffn_inter),
                DeviceMutPtr::from_buf(&sc.d_update),
                num_tokens,
                stream,
            )?;
        } else {
            dense.w2.forward(
                sess,
                sc.d_ffn_inter.as_ptr(),
                sc.d_update.as_mut_ptr(),
                num_tokens,
                ws,
                ws_b,
                stream,
            )?;
        }
        if !defer_output_ar {
            all_reduce_fp16(
                sh.ctx.tp_size,
                comm,
                DeviceMutPtr::from_buf(&sc.d_update),
                (num_tokens as usize) * (sh.ctx.hidden_size as usize),
                "Mistral5 Dense FFN AllReduce",
                stream,
            )?;
        }
        Ok(())
    }
}
