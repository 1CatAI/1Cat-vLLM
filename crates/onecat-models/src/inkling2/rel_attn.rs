// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Inkling-2-Mini Exact Relative-Bias Attention
// (Per-token log-scaling tau + Q/R/K L2-clip + Static/Dynamic K/V SConv + V-norm + RelBias + Sink/Gate).

use anyhow::Result;
use onecat_ops::attention as ops_attention;
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatKvClipNormWriteDesc, OnecatQrClipScaleDesc,
    OnecatRelPagedAttnDesc, OnecatRmsNormDesc, OnecatStream, Session,
};

use crate::blocks::forward_linear_opt_bias;

use super::Inkling2Rank;
use super::sconv::VerifySconvCtx;
use super::types::RelAttnWeights;

impl Inkling2Rank {
    /// Computes per-token global log-scaling factor `tau[t] = 1 + alpha * ln(max((pos[t]+1)/n_floor, 1))`
    /// into `self.d_tau_fp32` once per forward step (returns null when log-scaling is disabled).
    #[inline]
    pub(super) fn compute_step_tau(
        &self,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<DevicePtr> {
        if self.log_scaling_n_floor <= 0 || self.d_tau_fp32.is_empty() || num_tokens <= 0 {
            return Ok(DevicePtr::null());
        }
        ops_attention::attn_log_scaling_tau(
            DevicePtr::from_buf(&self.step_io.d_positions),
            DeviceMutPtr::from_buf(&self.d_tau_fp32),
            num_tokens,
            self.log_scaling_n_floor,
            self.log_scaling_alpha,
            stream,
        )?;
        Ok(DevicePtr::from_buf(&self.d_tau_fp32))
    }

    /// Executes Inkling-2-Mini Relative-Bias Attention from ALREADY-NORMALIZED `(x_q, x_k, x_v)`
    /// FP16 inputs for loop pass `pass_idx`, writing this rank's unreduced `wo_ud` partial into
    /// `self.d_hidden` (exact `v1.6.1:sm70/attention.py` math, zero TP AllReduce inside).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_rel_attn_from_normed(
        &self,
        sess: &Session,
        rel: &RelAttnWeights,
        pass_idx: usize,
        x_q: DevicePtr,
        x_k: DevicePtr,
        x_v: DevicePtr,
        tau_ptr: DevicePtr,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        verify_sconv: Option<&VerifySconvCtx<'_>>,
        stream: OnecatStream,
    ) -> Result<()> {
        // 1. Project Q, Gate, R, Sinks from `x_q`; K from `x_k`; V from `x_v`.
        rel.wq_du.forward(
            sess,
            x_q.as_ptr(),
            self.d_q.as_mut_ptr(),
            num_tokens,
            ws_ptr.as_mut_ptr(),
            ws_bytes,
            stream,
        )?;
        if let Some(ref gate_proj) = rel.gate_attn {
            gate_proj.forward(
                sess,
                x_q.as_ptr(),
                self.d_gate.as_mut_ptr(),
                num_tokens,
                ws_ptr.as_mut_ptr(),
                ws_bytes,
                stream,
            )?;
        }
        if let Some(ref wr) = rel.wr_du
            && !self.d_rel_r.is_empty()
        {
            wr.forward(
                sess,
                x_q.as_ptr(),
                self.d_rel_r.as_mut_ptr(),
                num_tokens,
                ws_ptr.as_mut_ptr(),
                ws_bytes,
                stream,
            )?;
        }
        if let Some(ref sink_proj) = rel.attn_sink_proj
            && !self.d_rel_sink.is_empty()
        {
            sink_proj.forward(
                sess,
                x_q.as_ptr(),
                self.d_rel_sink.as_mut_ptr(),
                num_tokens,
                ws_ptr.as_mut_ptr(),
                ws_bytes,
                stream,
            )?;
        }
        rel.wk_dv.forward(
            sess,
            x_k.as_ptr(),
            self.d_k.as_mut_ptr(),
            num_tokens,
            ws_ptr.as_mut_ptr(),
            ws_bytes,
            stream,
        )?;
        rel.wv_dv.forward(
            sess,
            x_v.as_ptr(),
            self.d_v.as_mut_ptr(),
            num_tokens,
            ws_ptr.as_mut_ptr(),
            ws_bytes,
            stream,
        )?;

        // 2. Per-head Q/R scale + L2-clip + per-token global log-scaling tau.
        let eff_tau = if rel.is_local {
            DevicePtr::null()
        } else {
            tau_ptr
        };
        let has_r = rel.wr_du.is_some() && !self.d_rel_r.is_empty();
        ops_attention::attn_qr_l2_clip_scale(
            &OnecatQrClipScaleDesc {
                q_inout: self.d_q.as_mut_ptr(),
                r_inout: if has_r {
                    self.d_rel_r.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                },
                q_scale: rel.q_scale.as_ptr(),
                r_scale: rel.r_scale.as_ptr(),
                tau_fp32: eff_tau.as_typed_ptr::<f32>(),
                num_tokens,
                num_q_heads: self.local_q_heads,
                head_dim: self.head_dim,
                d_rel: rel.d_rel,
                qk_clip_threshold: self.qk_l2_clip_threshold,
                rel_clip_threshold: self.rel_l2_clip_threshold,
                eps: 1e-6,
                q_scale_per_head_only: rel.q_scale_per_head_only,
                r_scale_per_head_only: rel.r_scale_per_head_only,
            },
            stream,
        )?;

        // 3. Causal K and V short-convolutions (static on local layers, dynamic on global layers).
        let kv_bytes = (num_tokens as usize) * ((self.local_kv_heads * self.head_dim) as usize) * 2;
        if let Some(ref k_sc) = rel.k_sconv {
            self.run_sconv_op_ext(
                sess,
                k_sc,
                pass_idx,
                DevicePtr::from_buf(&self.d_k),
                x_k,
                DevicePtr::null(),
                DevicePtr::null(),
                DeviceMutPtr::from_buf(&self.d_sconv_out),
                num_seqs,
                num_tokens,
                ws_ptr,
                ws_bytes,
                verify_sconv,
                stream,
            )?;
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf(&self.d_k),
                DevicePtr::from_buf(&self.d_sconv_out),
                kv_bytes,
                stream,
            )?;
        }
        if let Some(ref v_sc) = rel.v_sconv {
            self.run_sconv_op_ext(
                sess,
                v_sc,
                pass_idx,
                DevicePtr::from_buf(&self.d_v),
                x_v,
                DevicePtr::null(),
                DevicePtr::null(),
                DeviceMutPtr::from_buf(&self.d_sconv_out),
                num_seqs,
                num_tokens,
                ws_ptr,
                ws_bytes,
                verify_sconv,
                stream,
            )?;
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf(&self.d_v),
                DevicePtr::from_buf(&self.d_sconv_out),
                kv_bytes,
                stream,
            )?;
        }

        // 4. Fused per-head K L2-clip + param-free V RMSNorm + paged KV cache write (for pass `pass_idx`).
        let (kv, slot_mapping_ptr, block_table_ptr, kv_codec) =
            if rel.is_local && rel.sliding_window > 0 {
                let swa = self.swa_ring.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("Inkling2Rank missing SWA ring for local layer")
                })?;
                (
                    swa.arena.layer(rel.kv_layer_idx(pass_idx)),
                    swa.d_slot_mapping_ptr(),
                    swa.d_block_table_ptr(),
                    swa.arena.kv_codec,
                )
            } else {
                (
                    self.kv_arena.layer(rel.kv_layer_idx(pass_idx)),
                    self.step_io.d_slot_mapping.as_ptr() as *const i32,
                    self.step_io.d_block_table.as_ptr() as *const i32,
                    self.kv_arena.kv_codec,
                )
            };
        ops_attention::attn_kv_clip_norm_write(
            &OnecatKvClipNormWriteDesc {
                k: self.d_k.as_ptr(),
                v: self.d_v.as_ptr(),
                slot_mapping: slot_mapping_ptr,
                k_cache: kv.k_cache.as_mut_ptr(),
                v_cache: kv.v_cache.as_mut_ptr(),
                k_scales: kv.k_scales_mut_ptr().cast::<f32>(),
                v_scales: kv.v_scales_mut_ptr().cast::<f32>(),
                num_tokens,
                num_kv_heads: self.local_kv_heads,
                head_dim: self.head_dim,
                block_size: self.kv_arena.block_size,
                qk_clip_threshold: self.qk_l2_clip_threshold,
                eps: self.rms_eps,
                normalize_v_no_gamma: self.use_value_norm_no_gamma,
                kv_codec,
            },
            stream,
        )?;

        // 5. Exact SM70 Relative-Bias Paged GQA + Gate + Per-Token Sink (`out * sig(gate) * sig(lse - sink)`).
        let softmax_scale = 1.0f32 / (self.head_dim as f32).sqrt();
        ops_attention::rel_paged_attention(
            sess,
            &OnecatRelPagedAttnDesc {
                q: self.d_q.as_ptr(),
                r: if has_r && !rel.rel_logits_proj.is_null() {
                    self.d_rel_r.as_ptr()
                } else {
                    std::ptr::null()
                },
                rel_logits_proj: rel.rel_logits_proj.as_ptr(),
                k_cache: kv.k_cache.as_ptr(),
                v_cache: kv.v_cache.as_ptr(),
                k_scales: kv.k_scales_ptr().cast::<f32>(),
                v_scales: kv.v_scales_ptr().cast::<f32>(),
                block_table: block_table_ptr,
                seq_lens: self.step_io.d_seq_lens.as_ptr() as *const i32,
                query_start_loc: self.step_io.d_query_start_loc.as_ptr() as *const i32,
                gate: if rel.gate_attn.is_some() && !self.d_gate.is_empty() {
                    self.d_gate.as_ptr()
                } else {
                    std::ptr::null()
                },
                sinks: if rel.attn_sink_proj.is_some() && !self.d_rel_sink.is_empty() {
                    self.d_rel_sink.as_ptr()
                } else {
                    std::ptr::null()
                },
                output: self.d_attn_out.as_mut_ptr(),
                workspace: ws_ptr.as_mut_ptr(),
                workspace_bytes: ws_bytes,
                num_seqs,
                num_tokens,
                max_q_len,
                max_kv_len,
                max_blocks_per_seq,
                num_q_heads: self.local_q_heads,
                num_kv_heads: self.local_kv_heads,
                head_dim: self.head_dim,
                d_rel: rel.d_rel,
                rel_extent: rel.rel_extent,
                block_size: self.kv_arena.block_size,
                sliding_window: rel.sliding_window,
                softmax_scale,
                kv_codec,
            },
            stream,
        )?;

        // 6. Output projection (`wo_ud`) into `self.d_hidden` (rank-local partial).
        let eff_bias = if self.rank == 0 {
            rel.wo_bias
        } else {
            DevicePtr::null()
        };
        forward_linear_opt_bias(
            sess,
            &rel.wo_ud,
            eff_bias,
            DevicePtr::from_buf(&self.d_attn_out),
            DeviceMutPtr::from_buf(&self.d_hidden),
            num_tokens,
            ws_ptr,
            ws_bytes,
            stream,
        )
    }

    /// Legacy non-AttnRes-stack wrapper: norms `unnorm_in`, runs `forward_rel_attn_from_normed`,
    /// and applies optional post-attention `attn_sconv`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_rel_attn_mixer(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        rel: &RelAttnWeights,
        unnorm_in: DevicePtr,
        tau_ptr: DevicePtr,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        verify_sconv: Option<&VerifySconvCtx<'_>>,
        stream: OnecatStream,
    ) -> Result<bool> {
        let q_in = DevicePtr::from_buf(&self.d_hidden);
        ops_norm::rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: unnorm_in.as_ptr(),
                weight: rel.q_norm_in.as_ptr(),
                output: self.d_hidden.as_mut_ptr(),
                num_tokens,
                hidden_size: self.hidden_size,
                eps: self.rms_eps,
                gemma_style: self.gemma_rms_norm,
                ..Default::default()
            },
            stream,
        )?;
        let (k_in, v_in) = if rel.has_separate_qkv_norms {
            ops_norm::rms_norm_fp16(
                &OnecatRmsNormDesc {
                    input: unnorm_in.as_ptr(),
                    weight: rel.k_norm_in.as_ptr(),
                    output: self.d_rel_k_in.as_mut_ptr(),
                    num_tokens,
                    hidden_size: self.hidden_size,
                    eps: self.rms_eps,
                    gemma_style: self.gemma_rms_norm,
                    ..Default::default()
                },
                stream,
            )?;
            ops_norm::rms_norm_fp16(
                &OnecatRmsNormDesc {
                    input: unnorm_in.as_ptr(),
                    weight: rel.v_norm_in.as_ptr(),
                    output: self.d_rel_v_in.as_mut_ptr(),
                    num_tokens,
                    hidden_size: self.hidden_size,
                    eps: self.rms_eps,
                    gemma_style: self.gemma_rms_norm,
                    ..Default::default()
                },
                stream,
            )?;
            (
                DevicePtr::from_buf(&self.d_rel_k_in),
                DevicePtr::from_buf(&self.d_rel_v_in),
            )
        } else {
            (q_in, q_in)
        };
        self.forward_rel_attn_from_normed(
            sess,
            rel,
            0,
            q_in,
            k_in,
            v_in,
            tau_ptr,
            num_seqs,
            num_tokens,
            max_q_len,
            max_kv_len,
            max_blocks_per_seq,
            ws_ptr,
            ws_bytes,
            verify_sconv,
            stream,
        )?;
        if let Some(ref post_sc) = rel.attn_sconv {
            self.run_post_hidden_sconv(
                sess,
                comm,
                post_sc,
                num_seqs,
                num_tokens,
                self.tp_size > 1,
                verify_sconv,
                stream,
            )?;
            Ok(false)
        } else {
            Ok(self.tp_size > 1)
        }
    }
}
