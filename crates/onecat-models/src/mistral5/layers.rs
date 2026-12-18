// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Mistral 5 (NemoChonk) 40-Block Wide-Residual + GDP + DSA +
// Clamped-ReLU2 Dense + Shortcut LatentMoE Backbone (pure safe Rust, zero unsafe, zero panic).

use std::ptr;

use anyhow::{Result, bail, ensure};
use onecat_ops::comm as ops_comm;
use onecat_ops::linear as ops_linear;
use onecat_ops::moe as ops_moe;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::ssm as ops_ssm;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatGdpStepDesc, OnecatGemmFp16Desc,
    OnecatMoeMxfp4LatentDesc, OnecatMoeSigmoidTopkDesc, OnecatRmsNormDesc, OnecatSliceCopyDesc,
    OnecatStream, OnecatWideResDesc, Session,
};

use crate::GraphCaptureDims;
use crate::blocks::{LayerCancelPacer, StepCancelContext, require_comm};

use super::dsa::DsaLayerArgs;
use super::types::{
    Mistral5BlockWeights, Mistral5DenseFfnWeights, Mistral5FfnWeights, Mistral5GdpWeights,
    Mistral5LatentMoEWeights, Mistral5MixerWeights, Mistral5Rank, WideResLogits,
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
fn gemm_fp16(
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
    let desc = OnecatGemmFp16Desc {
        a: a.as_ptr(),
        b: b.as_ptr(),
        c: c.as_mut_ptr(),
        m,
        n,
        k,
        alpha: 1.0,
        out_fp32,
        accumulate_fp32: true,
        ..Default::default()
    };
    ops_linear::gemm_fp16(sess, &desc, stream)
}

#[inline]
fn all_reduce_fp16(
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

impl Mistral5Rank {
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
        let (h, eps, d_st) = (
            self.ctx.hidden_size,
            self.ctx.rms_eps,
            &self.scratch.d_streams,
        );
        if self.wide_streams <= 1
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
            num_streams: self.wide_streams,
            hidden_size: h,
            max_forget: self.wide_max_forget,
            eps1: eps,
            eps2: eps,
        };
        ops_norm::wide_res_write_read_rmsnorm_fp16(&desc, stream)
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
        cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<bool> {
        let (num_seqs, num_tokens) = (dims.num_seqs, dims.num_tokens);
        if num_seqs <= 0 || num_tokens <= 0 {
            return Ok(true);
        }
        let (h, num_blocks, sc) = (
            self.ctx.hidden_size,
            self.weights.blocks.len(),
            &self.scratch,
        );
        let d_hid_p = DevicePtr::from_buf(&sc.d_hidden);
        let d_hid_m = DeviceMutPtr::from_buf(&sc.d_hidden);
        self.weights.embed.lookup(
            comm,
            DevicePtr::from_buf(&self.step_io.d_token_ids),
            d_hid_m,
            num_tokens,
            stream,
        )?;
        ops_norm::wide_res_init_fp16(
            d_hid_p,
            DeviceMutPtr::from_buf(&sc.d_streams),
            num_tokens,
            self.wide_streams,
            h,
            stream,
        )?;
        if num_blocks == 0 {
            rms_norm_fp16(
                d_hid_p,
                self.weights.final_norm,
                d_hid_m,
                num_tokens,
                h,
                self.ctx.rms_eps,
                stream,
            )?;
            return Ok(true);
        }

        let init_reads = self.block_pre_read(&self.weights.blocks[0]);
        self.wide_res_step(None, DevicePtr::null(), &init_reads, num_tokens, stream)?;
        let mut mode_a_compacted = false;
        let mut pacer = LayerCancelPacer::new(cancel, num_tokens);

        for b_idx in 0..num_blocks {
            if pacer.before_layer(b_idx)? {
                return Ok(false);
            }
            let block = &self.weights.blocks[b_idx];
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
                        stream,
                    )?;
                }
                Mistral5MixerWeights::Dsa(dsa) => {
                    let li = block.spec.dsa_layer_idx.ok_or_else(|| {
                        anyhow::anyhow!("block {b_idx} DSA missing dsa_layer_idx")
                    })?;
                    let kv_layer = self
                        .dsa_kv
                        .layers
                        .get(li)
                        .ok_or_else(|| anyhow::anyhow!("DSA layer {li} out of bounds"))?;
                    let dsa_args = DsaLayerArgs {
                        dsa,
                        kv_layer,
                        kv_codec: self.dsa_kv.kv_codec,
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
                    };
                    self.forward_dsa_layer(sess, comm, &dsa_args, &mut mode_a_compacted, stream)?;
                }
            }

            let next_reads = if b_idx + 1 < num_blocks {
                self.block_pre_read(&self.weights.blocks[b_idx + 1])
            } else {
                Self::single_read(
                    self.weights.wide_readout_logit,
                    self.weights.final_norm,
                    d_hid_m,
                )
            };
            let upd = DevicePtr::from_buf(&sc.d_update);
            if matches!(block.ffn, Mistral5FfnWeights::None) {
                self.wide_res_step(Some(block.attn_conn), upd, &next_reads, num_tokens, stream)?;
            } else {
                let ffn_conn = block
                    .ffn_conn
                    .ok_or_else(|| anyhow::anyhow!("block {b_idx} FFN missing ffn_conn"))?;
                let ffn_r = Self::single_read(
                    ffn_conn.read,
                    block.ffn_norm,
                    DeviceMutPtr::from_buf(&sc.d_norm1),
                );
                self.wide_res_step(Some(block.attn_conn), upd, &ffn_r, num_tokens, stream)?;
                match &block.ffn {
                    Mistral5FfnWeights::Dense(dense) => {
                        self.forward_dense_ffn(sess, comm, dense, num_tokens, stream)?;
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
                            stream,
                        )?;
                    }
                    Mistral5FfnWeights::None => {}
                }
                self.wide_res_step(Some(ffn_conn), upd, &next_reads, num_tokens, stream)?;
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
        stream: OnecatStream,
    ) -> Result<()> {
        let state = self
            .gdn_pool
            .layers
            .get(gdp_layer_idx)
            .ok_or_else(|| anyhow::anyhow!("GDP layer {gdp_layer_idx} out of bounds"))?;
        let (sc, h, conv_dim) = (&self.scratch, self.ctx.hidden_size, self.gdp_conv_dim_local);
        let out_dim = self.local_v_heads * self.gdp_v_dim;
        let (qkv_stride, db_stride) =
            (conv_dim + out_dim, self.local_v_heads * (1 + self.gdp_rank));
        let norm1 = DevicePtr::from_buf(&sc.d_norm1);

        gemm_fp16(
            sess,
            norm1,
            DevicePtr::from_buf(&gdp.wqkv_gate),
            DeviceMutPtr::from_buf(&sc.d_qkv_gate),
            num_tokens,
            qkv_stride,
            h,
            false,
            stream,
        )?;
        gemm_fp16(
            sess,
            norm1,
            DevicePtr::from_buf(&gdp.w_decay_beta),
            DeviceMutPtr::from_buf(&sc.d_decay_beta),
            num_tokens,
            db_stride,
            h,
            false,
            stream,
        )?;

        let gdp_desc = OnecatGdpStepDesc {
            qkv_raw: sc.d_qkv_gate.as_ptr(),
            gate_z: DevicePtr::from_buf_offset(&sc.d_qkv_gate, (conv_dim as usize) * 2).as_ptr(),
            decay_raw: sc.d_decay_beta.as_ptr(),
            beta_raw: DevicePtr::from_buf_offset(
                &sc.d_decay_beta,
                (self.local_v_heads as usize) * 2,
            )
            .as_ptr(),
            conv_weight: gdp.conv1d_weight.as_ptr(),
            conv_bias: gdp.conv1d_bias.as_ptr(),
            a_log: gdp.a_log.as_ptr(),
            dt_bias: gdp.dt_bias.as_ptr(),
            o_norm_weight: gdp.o_norm.as_ptr(),
            conv_state: state.conv_state.as_mut_ptr(),
            ssm_state: state.ssm_state.as_mut_ptr(),
            state_slots: DevicePtr::from_buf(&self.d_gdn_state_slots).as_typed_ptr::<i32>(),
            out_state_slots: DevicePtr::from_opt(out_state_slots).as_typed_ptr::<i32>(),
            query_start_loc: DevicePtr::from_buf(&self.step_io.d_query_start_loc)
                .as_typed_ptr::<i32>(),
            qkv_conv_scratch: sc.d_conv_scratch.as_mut_ptr(),
            o_f32_scratch: DeviceMutPtr::from_buf(&sc.d_o_f32).as_typed_mut_ptr::<f32>(),
            output: sc.d_gdp_out.as_mut_ptr(),
            num_seqs,
            num_tokens,
            num_k_heads: self.local_k_heads,
            num_v_heads: self.local_v_heads,
            k_head_dim: self.gdp_k_dim,
            v_head_dim: self.gdp_v_dim,
            householder_rank: self.gdp_rank,
            conv_kernel: self.gdp_conv_kernel,
            qkv_row_stride: qkv_stride,
            z_row_stride: qkv_stride,
            decay_row_stride: db_stride,
            beta_row_stride: db_stride,
            out_row_stride: out_dim,
            rms_eps: self.ctx.rms_eps,
            qk_l2_eps: 1e-6,
            decay_lower_bound: 0.0,
            dt_bias_fp32: true,
            norm_before_gate: false,
            per_channel_norm_weight: true,
        };
        ops_ssm::gdp_forward(sess, &gdp_desc, stream)?;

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
        all_reduce_fp16(
            self.ctx.tp_size,
            comm,
            DeviceMutPtr::from_buf(&sc.d_update),
            (num_tokens as usize) * (h as usize),
            "Mistral5 GDP o_proj AllReduce",
            stream,
        )
    }

    fn forward_dense_ffn(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        dense: &Mistral5DenseFfnWeights,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let sc = &self.scratch;
        let (ws, ws_b) = (sc.d_workspace.as_mut_ptr(), sc.d_workspace.len());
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
            (num_tokens as i64) * (self.dense_inter_local as i64),
            self.moe_clamp_limit,
            stream,
        )?;
        dense.w2.forward(
            sess,
            sc.d_ffn_inter.as_ptr(),
            sc.d_update.as_mut_ptr(),
            num_tokens,
            ws,
            ws_b,
            stream,
        )?;
        all_reduce_fp16(
            self.ctx.tp_size,
            comm,
            DeviceMutPtr::from_buf(&sc.d_update),
            (num_tokens as usize) * (self.ctx.hidden_size as usize),
            "Mistral5 Dense FFN AllReduce",
            stream,
        )
    }

    /// Executes one Shortcut LatentMoE layer (512E MXFP4/NVFP4 routed experts + Clamped-ReLU2
    /// shared expert + single-AllReduce fused epilogue). Shared by trunk blocks and MTP3.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_latent_moe(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        moe: &Mistral5LatentMoEWeights,
        ffn_in: DevicePtr,
        shortcut_in: DevicePtr,
        out_buf: DeviceMutPtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if num_tokens <= 0 {
            return Ok(());
        }
        let (sc, h, tp) = (&self.scratch, self.ctx.hidden_size, self.ctx.tp_size);
        let num_tokens_u = num_tokens as usize;
        let (ws_ptr, ws_b) = (
            DeviceMutPtr::from_buf(&sc.d_workspace),
            sc.d_workspace.len(),
        );
        let ws_raw = ws_ptr.as_mut_ptr();

        // 1. Replicated Sigmoid + score-space load-balancing bias Top-K router.
        let mut r_desc = OnecatMoeSigmoidTopkDesc {
            router_biases: moe.router_biases.as_typed_ptr::<f32>(),
            out_topk_ids: DeviceMutPtr::from_buf(&sc.d_topk_ids).as_typed_mut_ptr::<i32>(),
            out_topk_weights: DeviceMutPtr::from_buf(&sc.d_topk_weights).as_typed_mut_ptr::<f32>(),
            num_tokens,
            hidden_size: h,
            num_experts: self.num_experts,
            top_k: self.top_k,
            routed_scale: self.moe_routed_scale,
            bias_on_logits: false,
            ..Default::default()
        };
        if num_tokens <= 32 {
            r_desc.hidden_fp16 = shortcut_in.as_ptr();
            r_desc.gate_weight_fp16 = moe.gate_weight.as_ptr();
            r_desc.logits_scratch =
                DeviceMutPtr::from_buf(&sc.d_router_logits).as_typed_mut_ptr::<f32>();
            ops_norm::moe_gate_sigmoid_bias_topk_fp16(&r_desc, stream)?;
        } else {
            gemm_fp16(
                sess,
                shortcut_in,
                moe.gate_weight,
                DeviceMutPtr::from_buf(&sc.d_router_logits),
                num_tokens,
                self.num_experts,
                h,
                true,
                stream,
            )?;
            r_desc.logits_fp32 = DevicePtr::from_buf(&sc.d_router_logits).as_typed_ptr::<f32>();
            ops_norm::moe_sigmoid_bias_topk_fp32(&r_desc, stream)?;
        }

        // 2. Column-sharded down_proj [latent_local, H] + TP AllGather -> [T, moe_latent_dim].
        moe.down_proj.forward(
            sess,
            shortcut_in.as_ptr(),
            sc.d_latent_local.as_mut_ptr(),
            num_tokens,
            ws_raw,
            ws_b,
            stream,
        )?;
        let latent_in = if tp > 1 {
            let comm_ref = require_comm(comm, "Mistral5 LatentMoE down_proj AllGather")?;
            let local_cols = self.moe_latent_local as usize;
            if num_tokens_u == 1 {
                ops_comm::all_gather(
                    comm_ref,
                    DevicePtr::from_buf(&sc.d_latent_local),
                    DeviceMutPtr::from_buf(&sc.d_latent_full),
                    local_cols,
                    OnecatDtype::ONECAT_DTYPE_FP16,
                    stream,
                )?;
            } else {
                let rank_bytes = num_tokens_u * local_cols * 2;
                if tp * rank_bytes > ws_b {
                    bail!(
                        "LatentMoE AllGather ({} B) > workspace ({ws_b} B)",
                        tp * rank_bytes
                    );
                }
                ops_comm::all_gather(
                    comm_ref,
                    DevicePtr::from_buf(&sc.d_latent_local),
                    ws_ptr,
                    num_tokens_u * local_cols,
                    OnecatDtype::ONECAT_DTYPE_FP16,
                    stream,
                )?;
                for r in 0..tp {
                    let cp = OnecatSliceCopyDesc {
                        src: ws_ptr.as_const().byte_add(r * rank_bytes).as_ptr(),
                        dst: sc.d_latent_full.as_mut_ptr(),
                        num_rows: num_tokens,
                        copy_cols: self.moe_latent_local,
                        src_stride: self.moe_latent_local,
                        src_col_off: 0,
                        dst_stride: self.moe_latent_dim,
                        dst_col_off: (r as i32) * self.moe_latent_local,
                    };
                    ops_tensor::tensor_slice_copy_fp16(&cp, stream)?;
                }
            }
            DevicePtr::from_buf(&sc.d_latent_full)
        } else {
            DevicePtr::from_buf(&sc.d_latent_local)
        };

        // 3. Routed 512E MXFP4/NVFP4 latent MoE -> TP AllReduce -> latent RMSNorm.
        let moe_desc = OnecatMoeMxfp4LatentDesc {
            hidden_states: latent_in.as_ptr(),
            w1_qcodes: moe.w1_qcodes.as_ptr(),
            w1_qscales: moe.w1_qscales.as_ptr(),
            w1_gscales: moe.w1_gscales.as_typed_ptr::<f32>(),
            w2_qcodes: moe.w2_qcodes.as_ptr(),
            w2_qscales: moe.w2_qscales.as_ptr(),
            w2_gscales: moe.w2_gscales.as_typed_ptr::<f32>(),
            expert_ids: DevicePtr::from_buf(&sc.d_topk_ids).as_typed_ptr::<i32>(),
            expert_weights: DevicePtr::from_buf(&sc.d_topk_weights).as_typed_ptr::<f32>(),
            output: sc.d_moe_out.as_mut_ptr(),
            workspace: ws_raw,
            workspace_bytes: ws_b,
            num_tokens,
            num_experts: self.num_experts,
            top_k: self.top_k,
            hidden_size: self.moe_latent_dim,
            intermediate_size: self.moe_inter_local,
            clamp_limit: self.moe_clamp_limit,
            scale_mode: moe.scale_mode,
            out_fp32: false,
        };
        ops_moe::moe_mxfp4_qpn_latent_forward(&moe_desc, stream)?;
        all_reduce_fp16(
            tp,
            comm,
            DeviceMutPtr::from_buf(&sc.d_moe_out),
            num_tokens_u * (self.moe_latent_dim as usize),
            "Mistral5 LatentMoE routed AllReduce",
            stream,
        )?;
        rms_norm_fp16(
            DevicePtr::from_buf(&sc.d_moe_out),
            moe.routed_norm,
            DeviceMutPtr::from_buf(&sc.d_moe_normed),
            num_tokens,
            self.moe_latent_dim,
            self.ctx.rms_eps,
            stream,
        )?;

        // 4. Fused Single-AllReduce Epilogue: up_proj(slice) + shared_expert -> ONE AllReduce.
        let up_in = if tp == 1 {
            DevicePtr::from_buf(&sc.d_moe_normed)
        } else if num_tokens_u == 1 {
            DevicePtr::from_buf_offset(
                &sc.d_moe_normed,
                self.ctx.rank * (self.moe_latent_local as usize) * 2,
            )
        } else {
            let cp = OnecatSliceCopyDesc {
                src: sc.d_moe_normed.as_ptr(),
                dst: sc.d_latent_local.as_mut_ptr(),
                num_rows: num_tokens,
                copy_cols: self.moe_latent_local,
                src_stride: self.moe_latent_dim,
                src_col_off: (self.ctx.rank as i32) * self.moe_latent_local,
                dst_stride: self.moe_latent_local,
                dst_col_off: 0,
            };
            ops_tensor::tensor_slice_copy_fp16(&cp, stream)?;
            DevicePtr::from_buf(&sc.d_latent_local)
        };
        moe.up_proj.forward(
            sess,
            up_in.as_ptr(),
            sc.d_update_tmp.as_mut_ptr(),
            num_tokens,
            ws_raw,
            ws_b,
            stream,
        )?;

        ensure!(
            self.shared_inter_local > 0,
            "Mistral5 shared_inter_local must be positive"
        );
        moe.shared_w1.forward(
            sess,
            ffn_in.as_ptr(),
            sc.d_ffn_inter.as_mut_ptr(),
            num_tokens,
            ws_raw,
            ws_b,
            stream,
        )?;
        ops_norm::clamped_relu2_fp16(
            DevicePtr::from_buf(&sc.d_ffn_inter),
            DeviceMutPtr::from_buf(&sc.d_ffn_inter),
            (num_tokens as i64) * (self.shared_inter_local as i64),
            self.moe_clamp_limit,
            stream,
        )?;
        moe.shared_w2.forward(
            sess,
            sc.d_ffn_inter.as_ptr(),
            out_buf.as_mut_ptr(),
            num_tokens,
            ws_raw,
            ws_b,
            stream,
        )?;
        ops_norm::add_fp16(
            out_buf.as_const(),
            DevicePtr::from_buf(&sc.d_update_tmp),
            out_buf,
            (num_tokens as i64) * (h as i64),
            stream,
        )?;
        all_reduce_fp16(
            tp,
            comm,
            out_buf,
            num_tokens_u * (h as usize),
            "Mistral5 LatentMoE fused epilogue AllReduce",
            stream,
        )
    }
}
