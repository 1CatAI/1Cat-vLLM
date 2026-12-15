// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Gemma 4 Decoder Layer Execution (Heterogeneous Sliding/Full Attention,
// Param-Free v_norm, K=V, YOCO KV-Sharing Q-Only, 4-Norm, Exact GeGLU, Double-Wide MLP,
// 26B-A4B Parallel MoE, PLE, and `layer_scalar`).
//
// Zero unsafe. Zero production `.unwrap()/.expect()`.

use std::ptr;

use anyhow::Result;
use onecat_ops::attention as ops_attention;
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::spec as ops_spec;
use onecat_ops::ssm as ops_ssm;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::vision as ops_vision;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatPagedAttnDesc,
    OnecatQkNormRopeKvDesc, OnecatRmsNormDesc, OnecatSliceCopyDesc, OnecatStream, Session,
};

use crate::blocks::{DenseMlpWeights, KvLayerStorage, require_comm};

use super::Gemma4Rank;
use super::types::{Gemma4AttnProj, Gemma4LayerWeights};

impl Gemma4Rank {
    /// Multiplies `[num_tokens, cols]` FP16 tensor in-place by scalar `alpha` on GPU
    /// (CUDA-Graph-capturable via `spec_scale_rows_fp16` with constant `d_ones_f32`).
    pub(super) fn scale_fp16_inplace(
        &self,
        buf: DeviceMutPtr,
        num_tokens: i32,
        cols: i32,
        alpha: f32,
        stream: OnecatStream,
    ) -> Result<()> {
        if num_tokens <= 0 || cols <= 0 || (alpha - 1.0).abs() < 1e-6 {
            return Ok(());
        }
        if alpha.abs() < 1e-30 {
            return ops_mem::memset_async(
                buf,
                0,
                (num_tokens as usize) * (cols as usize) * 2,
                stream,
            );
        }
        ops_spec::spec_scale_rows_fp16(
            buf,
            DevicePtr::from_buf(&self.bufs.d_ones_f32),
            num_tokens,
            cols,
            1.0f32 / alpha,
            stream,
        )
    }

    /// Standard Gemma 4 RMSNorm (`gemma_style = false`, i.e., `x * inv_rms * w`).
    #[inline]
    pub(super) fn rms_norm(
        &self,
        input: DevicePtr,
        weight: DevicePtr,
        output: DeviceMutPtr,
        num_tokens: i32,
        cols: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        ops_norm::rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: input.as_ptr(),
                weight: weight.as_ptr(),
                output: output.as_mut_ptr(),
                num_tokens,
                hidden_size: cols,
                eps: self.rms_eps,
                gemma_style: false,
                ..Default::default()
            },
            stream,
        )
    }

    /// Exact GPU GeGLU (`gelu_tanh(gate) * up`) from fused `[T, 2*inter]` into `[T, inter]` FP16.
    pub(super) fn geglu_from_fused(
        &self,
        gate_up: DevicePtr,
        out_mid: DeviceMutPtr,
        num_tokens: i32,
        inter: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        for (dst, col_off) in [
            (self.bufs.d_gate.as_mut_ptr(), 0),
            (self.bufs.d_up.as_mut_ptr(), inter),
        ] {
            ops_tensor::tensor_slice_copy_fp16(
                &OnecatSliceCopyDesc {
                    src: gate_up.as_ptr(),
                    dst,
                    num_rows: num_tokens,
                    copy_cols: inter,
                    src_stride: 2 * inter,
                    src_col_off: col_off,
                    dst_stride: inter,
                    dst_col_off: 0,
                },
                stream,
            )?;
        }
        ops_vision::gelu_fp16(
            DevicePtr::from_buf(&self.bufs.d_gate),
            DeviceMutPtr::from_buf(&self.bufs.d_gate),
            i64::from(num_tokens) * i64::from(inter),
            stream,
        )?;
        // `attn_res_blend(prev=0, cur=up, alpha=gelu(gate)) = gelu(gate) * up`!
        ops_ssm::attn_res_blend_fp16(
            DevicePtr::from_buf(&self.bufs.d_zeros_f16),
            DevicePtr::from_buf(&self.bufs.d_up),
            DevicePtr::from_buf(&self.bufs.d_gate),
            out_mid,
            num_tokens,
            inter,
            stream,
        )
    }

    /// Executes one full Gemma 4 decoder layer `i`, updating `self.bufs.d_residual` in-place.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_decoder_layer(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        layer: &Gemma4LayerWeights,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let numel_h = i64::from(num_tokens) * i64::from(self.hidden_size);
        let h_in = DevicePtr::from_buf(&self.bufs.d_hidden);
        let h_out = DeviceMutPtr::from_buf(&self.bufs.d_hidden);
        let r_in = DevicePtr::from_buf(&self.bufs.d_residual);
        let r_out = DeviceMutPtr::from_buf(&self.bufs.d_residual);

        // 1. Pre-attn norm -> sliding/full attn -> TP AR -> post-attn norm -> residual add.
        self.rms_norm(
            r_in,
            layer.input_layernorm,
            h_out,
            num_tokens,
            self.hidden_size,
            stream,
        )?;
        self.forward_layer_attn(
            sess,
            layer,
            num_seqs,
            num_tokens,
            max_q_len,
            max_kv_len,
            max_blocks_per_seq,
            ws_ptr,
            ws_bytes,
            stream,
        )?;
        self.tp_all_reduce_fp16(comm, h_out, num_tokens, self.hidden_size, stream)?;
        self.rms_norm(
            h_in,
            layer.post_attention_layernorm,
            h_out,
            num_tokens,
            self.hidden_size,
            stream,
        )?;
        ops_norm::add_fp16(h_in, r_in, r_out, numel_h, stream)?;

        // 2. Dense GeGLU MLP branch (runs unconditionally on BOTH Dense & MoE Gemma 4 models!).
        self.rms_norm(
            r_in,
            layer.pre_feedforward_layernorm,
            h_out,
            num_tokens,
            self.hidden_size,
            stream,
        )?;
        let ba_in = DevicePtr::from_buf(&self.bufs.d_branch_a);
        let ba_out = DeviceMutPtr::from_buf(&self.bufs.d_branch_a);
        self.forward_dense_geglu_mlp(
            sess,
            &layer.mlp,
            layer.mlp_inter_local,
            h_in,
            ba_out,
            num_tokens,
            ws_ptr,
            ws_bytes,
            stream,
        )?;
        self.tp_all_reduce_fp16(comm, ba_out, num_tokens, self.hidden_size, stream)?;

        // 3. Optional parallel MoE branch (`26B-A4B`, E=128, K=8) summed with dense MLP branch.
        if let Some(ref moe) = layer.moe {
            let bb_in = DevicePtr::from_buf(&self.bufs.d_branch_b);
            let bb_out = DeviceMutPtr::from_buf(&self.bufs.d_branch_b);
            self.rms_norm(
                ba_in,
                moe.post_ffn_norm_1,
                ba_out,
                num_tokens,
                self.hidden_size,
                stream,
            )?;
            self.forward_layer_moe(sess, comm, moe, num_tokens, ws_ptr, ws_bytes, stream)?;
            self.rms_norm(
                DevicePtr::from_buf(&self.bufs.d_moe_out),
                moe.post_ffn_norm_2,
                bb_out,
                num_tokens,
                self.hidden_size,
                stream,
            )?;
            ops_norm::add_fp16(ba_in, bb_in, ba_out, numel_h, stream)?;
        }

        // 4. Unified post-FFN norm + residual add.
        self.rms_norm(
            ba_in,
            layer.post_feedforward_layernorm,
            h_out,
            num_tokens,
            self.hidden_size,
            stream,
        )?;
        ops_norm::add_fp16(h_in, r_in, r_out, numel_h, stream)?;

        // 5. Optional Per-Layer Embedding (PLE) residual gate (`E2B` / `E4B`).
        if let (Some(ple_g), Some(ple_l)) = (&self.ple_global, &layer.ple) {
            self.forward_ple_layer(
                sess,
                layer.plan.layer_idx,
                ple_g.ple_dim,
                ple_l,
                num_tokens,
                stream,
            )?;
        }

        // 6. Per-layer scalar multiplier (`hidden_states *= layer_scalar`).
        self.scale_fp16_inplace(
            r_out,
            num_tokens,
            self.hidden_size,
            layer.layer_scalar,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_layer_attn(
        &self,
        sess: &Session,
        layer: &Gemma4LayerWeights,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let lp = layer.plan;
        let kv_arena = self.bufs.kv_arena(lp.kind)?;
        let kv = kv_arena.layer(lp.kv_arena_slot_idx);
        let cos_sin = self.bufs.cos_sin(lp.kind);
        let ones = DevicePtr::from_buf(&self.bufs.d_ones_f16);
        let x = self.bufs.d_hidden.as_ptr();

        match &layer.attn {
            Gemma4AttnProj::FullQkv {
                q_proj,
                k_proj,
                v_proj,
            } => {
                q_proj.forward(
                    sess,
                    x,
                    self.bufs.d_q.as_mut_ptr(),
                    num_tokens,
                    ws_ptr.as_mut_ptr(),
                    ws_bytes,
                    stream,
                )?;
                k_proj.forward(
                    sess,
                    x,
                    self.bufs.d_k.as_mut_ptr(),
                    num_tokens,
                    ws_ptr.as_mut_ptr(),
                    ws_bytes,
                    stream,
                )?;
                v_proj.forward(
                    sess,
                    x,
                    self.bufs.d_v.as_mut_ptr(),
                    num_tokens,
                    ws_ptr.as_mut_ptr(),
                    ws_bytes,
                    stream,
                )?;
                // Param-free `v_norm` (`rms_norm_no_weight`) applied before KV write.
                self.rms_norm(
                    DevicePtr::from_buf(&self.bufs.d_v),
                    ones,
                    DeviceMutPtr::from_buf(&self.bufs.d_v),
                    num_tokens * lp.local_kv_heads,
                    lp.head_dim,
                    stream,
                )?;
                self.run_qk_norm_rope_kv_write(layer, cos_sin, kv, num_tokens, false, stream)?;
            }
            Gemma4AttnProj::KEqV { q_proj, k_proj } => {
                // `attention_k_eq_v`: V = v_norm(k_raw) BEFORE k_norm/RoPE mutates d_k!
                q_proj.forward(
                    sess,
                    x,
                    self.bufs.d_q.as_mut_ptr(),
                    num_tokens,
                    ws_ptr.as_mut_ptr(),
                    ws_bytes,
                    stream,
                )?;
                k_proj.forward(
                    sess,
                    x,
                    self.bufs.d_k.as_mut_ptr(),
                    num_tokens,
                    ws_ptr.as_mut_ptr(),
                    ws_bytes,
                    stream,
                )?;
                self.rms_norm(
                    DevicePtr::from_buf(&self.bufs.d_k),
                    ones,
                    DeviceMutPtr::from_buf(&self.bufs.d_v),
                    num_tokens * lp.local_kv_heads,
                    lp.head_dim,
                    stream,
                )?;
                self.run_qk_norm_rope_kv_write(layer, cos_sin, kv, num_tokens, false, stream)?;
            }
            Gemma4AttnProj::QOnly { q_proj } => {
                // YOCO KV-shared layer: ONLY Q projection + Q-norm + RoPE, zero KV write!
                q_proj.forward(
                    sess,
                    x,
                    self.bufs.d_q.as_mut_ptr(),
                    num_tokens,
                    ws_ptr.as_mut_ptr(),
                    ws_bytes,
                    stream,
                )?;
                self.run_qk_norm_rope_kv_write(layer, cos_sin, kv, num_tokens, true, stream)?;
            }
        }

        // Gemma 4 softmax_scale is ALWAYS 1.0 (Q/K learnable RMSNorms handle scale!).
        ops_attention::paged_attention(
            sess,
            &OnecatPagedAttnDesc {
                q: self.bufs.d_q.as_ptr(),
                k_cache: kv.k_cache.as_ptr(),
                v_cache: kv.v_cache.as_ptr(),
                k_scales: kv.k_scales_ptr(),
                v_scales: kv.v_scales_ptr(),
                block_table: self.step_io.d_block_table.as_ptr() as *const i32,
                seq_lens: self.step_io.d_seq_lens.as_ptr() as *const i32,
                query_start_loc: self.step_io.d_query_start_loc.as_ptr() as *const i32,
                output: self.bufs.d_attn_out.as_mut_ptr(),
                workspace: ws_ptr.as_mut_ptr(),
                workspace_bytes: ws_bytes,
                num_seqs,
                num_tokens,
                max_q_len,
                max_kv_len,
                max_blocks_per_seq,
                num_q_heads: self.local_q_heads,
                num_kv_heads: lp.local_kv_heads,
                head_dim: lp.head_dim,
                block_size: kv_arena.block_size,
                sliding_window: lp.sliding_window,
                softmax_scale: 1.0,
                kv_codec: kv_arena.kv_codec,
                is_causal: true,
            },
            stream,
        )?;
        layer.o_proj.forward(
            sess,
            self.bufs.d_attn_out.as_ptr(),
            self.bufs.d_hidden.as_mut_ptr(),
            num_tokens,
            ws_ptr.as_mut_ptr(),
            ws_bytes,
            stream,
        )
    }

    fn run_qk_norm_rope_kv_write(
        &self,
        layer: &Gemma4LayerWeights,
        cos_sin: &DeviceBuffer,
        kv: &KvLayerStorage,
        num_tokens: i32,
        q_only: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let lp = layer.plan;
        let kv_arena = self.bufs.kv_arena(lp.kind)?;
        ops_attention::qk_norm_rope_kv_write(
            &OnecatQkNormRopeKvDesc {
                q: self.bufs.d_q.as_mut_ptr(),
                k: if q_only {
                    ptr::null_mut()
                } else {
                    self.bufs.d_k.as_mut_ptr()
                },
                v: if q_only {
                    ptr::null()
                } else {
                    self.bufs.d_v.as_ptr()
                },
                q_norm_w: layer.q_norm.as_ptr(),
                k_norm_w: if q_only {
                    ptr::null()
                } else {
                    layer.k_norm.as_ptr()
                },
                cos_sin_cache: cos_sin.as_ptr(),
                positions: self.step_io.d_positions.as_ptr() as *const i32,
                slot_mapping: if q_only {
                    ptr::null()
                } else {
                    self.step_io.d_slot_mapping.as_ptr() as *const i32
                },
                k_cache: if q_only {
                    ptr::null_mut()
                } else {
                    kv.k_cache.as_mut_ptr()
                },
                v_cache: if q_only {
                    ptr::null_mut()
                } else {
                    kv.v_cache.as_mut_ptr()
                },
                k_scales: if q_only {
                    ptr::null_mut()
                } else {
                    kv.k_scales_mut_ptr()
                },
                v_scales: if q_only {
                    ptr::null_mut()
                } else {
                    kv.v_scales_mut_ptr()
                },
                num_tokens,
                num_q_heads: self.local_q_heads,
                num_kv_heads: if q_only { 0 } else { lp.local_kv_heads },
                head_dim: lp.head_dim,
                rotary_dim: lp.head_dim,
                block_size: kv_arena.block_size,
                rms_eps: self.rms_eps,
                gemma_norm: false,
                neox_style: true,
                kv_codec: kv_arena.kv_codec,
            },
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_dense_geglu_mlp(
        &self,
        sess: &Session,
        mlp: &DenseMlpWeights,
        inter_local: i32,
        input: DevicePtr,
        output: DeviceMutPtr,
        num_tokens: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let down = match mlp {
            DenseMlpWeights::FusedGateUp {
                gate_up_proj,
                down_proj,
                ..
            } => {
                gate_up_proj.forward(
                    sess,
                    input.as_ptr(),
                    self.bufs.d_gate_up.as_mut_ptr(),
                    num_tokens,
                    ws_ptr.as_mut_ptr(),
                    ws_bytes,
                    stream,
                )?;
                self.geglu_from_fused(
                    DevicePtr::from_buf(&self.bufs.d_gate_up),
                    DeviceMutPtr::from_buf(&self.bufs.d_mlp_mid),
                    num_tokens,
                    inter_local,
                    stream,
                )?;
                down_proj
            }
            DenseMlpWeights::Separate {
                gate_proj,
                up_proj,
                down_proj,
                ..
            } => {
                gate_proj.forward(
                    sess,
                    input.as_ptr(),
                    self.bufs.d_gate.as_mut_ptr(),
                    num_tokens,
                    ws_ptr.as_mut_ptr(),
                    ws_bytes,
                    stream,
                )?;
                up_proj.forward(
                    sess,
                    input.as_ptr(),
                    self.bufs.d_up.as_mut_ptr(),
                    num_tokens,
                    ws_ptr.as_mut_ptr(),
                    ws_bytes,
                    stream,
                )?;
                ops_vision::gelu_fp16(
                    DevicePtr::from_buf(&self.bufs.d_gate),
                    DeviceMutPtr::from_buf(&self.bufs.d_gate),
                    i64::from(num_tokens) * i64::from(inter_local),
                    stream,
                )?;
                ops_ssm::attn_res_blend_fp16(
                    DevicePtr::from_buf(&self.bufs.d_zeros_f16),
                    DevicePtr::from_buf(&self.bufs.d_up),
                    DevicePtr::from_buf(&self.bufs.d_gate),
                    DeviceMutPtr::from_buf(&self.bufs.d_mlp_mid),
                    num_tokens,
                    inter_local,
                    stream,
                )?;
                down_proj
            }
        };
        down.forward(
            sess,
            self.bufs.d_mlp_mid.as_ptr(),
            output.as_mut_ptr(),
            num_tokens,
            ws_ptr.as_mut_ptr(),
            ws_bytes,
            stream,
        )
    }

    pub(super) fn tp_all_reduce_fp16(
        &self,
        comm: Option<&Comm>,
        buf: DeviceMutPtr,
        num_tokens: i32,
        cols: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.tp_size <= 1 || num_tokens <= 0 || cols <= 0 {
            return Ok(());
        }
        let comm_ref = require_comm(comm, "Gemma4Rank::tp_all_reduce_fp16")?;
        let count = (num_tokens as usize) * (cols as usize);
        ops_comm::all_reduce(
            comm_ref,
            buf.as_const(),
            buf,
            count,
            OnecatDtype::ONECAT_DTYPE_FP16,
            stream,
        )
    }
}
