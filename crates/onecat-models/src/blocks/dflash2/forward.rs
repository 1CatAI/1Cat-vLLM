// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Shared DFlash2 parallel-block draft forward (safe Rust).
//
// Supports:
//   - Track A Fixed-K (`active_k == max_steps`) & Track B Dynamic-K (`1 <= active_k <= max_steps`)
//   - All KV cache codecs (`FP16`, `FP8_E4M3`, `INT8_PER_TOKEN_HEAD`)
//   - `G=4` long-context attention path when `max_kv_len > 16384` (matching `v1.6.1`)
//   - Causal (`is_causal = true`) and bidirectional (`is_causal = false`) draft blocks

use std::ptr;

use anyhow::{Result, bail};
use onecat_ops::attention as ops_attn;
use onecat_ops::comm as ops_comm;
use onecat_ops::linear as ops_linear;
use onecat_ops::spec as ops_spec;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatGemmFp16MultiDesc,
    OnecatGemmInt8Qpn8Desc, OnecatKvCodec, OnecatP2pArConvRmsNormDesc, OnecatPagedAttnDesc,
    OnecatQkNormRopeKvDesc, OnecatSpecGroupedConvDesc, OnecatSpecPagedGqaDesc,
    OnecatSpecRmsNormResDesc, OnecatStream, Session,
};

use crate::LinearWeight;
use crate::blocks::dense_ops::{DenseLinearExCall, try_forward_dense_linear_ex};
use crate::blocks::{UnifiedLmHead, require_comm};

use super::weights::{linear_forward_fast, linear_forward_m8_or_fast};
use super::{DFlash2DraftHeadMode, SharedDFlash2Engine};

/// Matches `v1.6.1` (`dflash2_fp16_m8_sm70.cu`): route small-batch long contexts (`> 16384`
/// effective context length) through `paged_attention`'s `G=4` 1.0x KV streaming path instead of
/// `spec_paged_gqa_fp16`'s H=1 path (which reads KV 4x for `num_seqs <= 2`).
pub const DFLASH2_G4_LONG_CTX_THRESHOLD: i32 = 16_384;

const DFLASH_SM70_GATE_UP_INPUT_SCALE: f32 = 32.0;
const DFLASH_SM70_WIDE_OUTPUT_SCALE: f32 = 256.0;

impl SharedDFlash2Engine {
    /// Runs DFlash2 parallel-block draft forward for `eff_b * (active_k + 1)` tokens
    /// (`[anchor, mask_1..mask_{active_k}]` per sequence) -> draft `lm_head` + greedy argmax into
    /// `self.d_draft_out_ids` (`[eff_b * active_k]`).
    ///
    /// Cleanly handles both Track A Fixed-K (`active_k == self.steps`) and Track B Adaptive
    /// Dynamic-K (`1 <= active_k <= self.steps`), all 3 KV codecs, and `G=4` long contexts.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_draft(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        embed_tokens: DevicePtr,
        lm_head: &UnifiedLmHead,
        d_block_table: &DeviceBuffer,
        d_workspace: &DeviceBuffer,
        eff_b: usize,
        active_k: usize,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let sh = &self.shared;
        if eff_b == 0 || eff_b > sh.max_batch {
            bail!(
                "DFlash2 forward_draft: eff_b {eff_b} out of 1..={}",
                sh.max_batch
            );
        }
        if active_k == 0 || active_k > sh.steps {
            bail!(
                "DFlash2 forward_draft: active_k {active_k} out of 1..={}",
                sh.steps
            );
        }
        let k1 = active_k + 1;
        let num_seqs = eff_b as i32;
        let num_tokens = (eff_b * k1) as i32;
        let h = sh.hidden_size;
        let ws_ptr = DeviceMutPtr::from_buf(d_workspace);
        let ws_bytes = d_workspace.len();
        let delta_row_stride = 2 * sh.conv_taps * sh.conv_num_groups;
        let delta_side1_off = sh.conv_taps * sh.conv_num_groups;
        let softmax_scale = 1.0f32 / (sh.head_dim as f32).sqrt();
        let p2p_ll = lm_head.ensure_p2p_ll_ready(comm, false)?;
        let can_fused_df_ar = sh.host.tp_size == 4
            && h == 2048
            && (8 % k1) == 0
            && sh.conv_taps == 2
            && sh.conv_group_size == 16
            && (num_tokens % 8) == 0
            && p2p_ll.is_some();

        // 1. Embed query block `[anchor, mask_1..mask_{active_k}]` -> FP32 residual + layer 0 norm.
        ops_tensor::embedding_lookup_fp16(
            self.df_slot_ptr(0),
            embed_tokens,
            DeviceMutPtr::from_buf(&self.d_draft_embed_fp16),
            num_tokens,
            h,
            sh.host.vocab_size,
            stream,
        )?;
        ops_spec::spec_rmsnorm_f32_res(
            &OnecatSpecRmsNormResDesc {
                x: self.d_draft_embed_fp16.as_ptr(),
                residual_f32: self.d_draft_residual.as_mut_ptr(),
                weight: sh.layers[0].input_layernorm.as_ptr(),
                out: self.d_draft_hidden.as_mut_ptr(),
                num_tokens,
                hidden_size: h,
                eps: sh.host.rms_eps,
                residual_scale: 1.0,
                has_residual: false,
            },
            stream,
        )?;

        // 2. Execute DFlash2 layers (BF16-RNE residual + grouped conv + paged GQA + SwiGLU).
        let has_scales = sh.host.kv_codec.has_scales();
        let effective_ctx_len = if sh.sliding_window > 0 {
            max_kv_len.min(sh.sliding_window + k1 as i32)
        } else {
            max_kv_len
        };
        let prefer_g4_long_ctx = num_seqs <= 2 && effective_ctx_len > DFLASH2_G4_LONG_CTX_THRESHOLD;
        let use_spec_paged_gqa = sh.kv_codec == OnecatKvCodec::ONECAT_KV_FP16
            && k1 == 8
            && sh.head_dim == 128
            && (sh.local_q_heads & 3) == 0
            && sh.local_kv_heads > 0
            && (sh.local_q_heads % sh.local_kv_heads) == 0
            && ((sh.local_q_heads / sh.local_kv_heads) & 3) == 0
            && num_seqs * (sh.local_q_heads >> 2) <= 1024
            && !prefer_g4_long_ctx;
        let conv_side1_bytes = (sh.conv_taps as usize) * (h as usize) * 2;

        for (d, l) in sh.layers.iter().enumerate() {
            // 2a. attention_conv.prepare
            linear_forward_m8_or_fast(
                &l.attn_conv_proj,
                l.m8_attn_conv.as_ref(),
                sess,
                DevicePtr::from_buf(&self.d_draft_hidden),
                DeviceMutPtr::from_buf(&self.d_draft_conv_delta),
                num_tokens,
                1.0,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
            ops_spec::spec_grouped_conv_fp16(
                &OnecatSpecGroupedConvDesc {
                    x: self.d_draft_hidden.as_ptr(),
                    delta_full: self.d_draft_conv_delta.as_ptr(),
                    base: l.attn_conv_base.as_ptr(),
                    out: self.d_draft_conv_out.as_mut_ptr(),
                    in_row_scales: ptr::null(),
                    num_tokens,
                    hidden_size: h,
                    block_size: k1 as i32,
                    num_groups: sh.conv_num_groups,
                    group_size: sh.conv_group_size,
                    taps: sh.conv_taps,
                    delta_row_stride,
                    delta_side_offset: 0,
                    output_scale: 1.0,
                    in_residual_scale: 1.0,
                },
                stream,
            )?;

            // 2b. Fused or separate Q/K/V projections on conv output.
            self.project_draft_qkv(sess, l, num_tokens, ws_ptr, ws_bytes, stream)?;

            let (df_ks, df_vs) = if has_scales {
                if sh.k_caches[d].len() < sh.df_kv_bytes || sh.v_caches[d].len() < sh.df_kv_bytes {
                    bail!(
                        "DFlash2 layer {d} quantized KV buffer ({} B) smaller than expected layout ({} B)",
                        sh.k_caches[d].len(),
                        sh.df_kv_bytes
                    );
                }
                (
                    DeviceMutPtr::from_buf_offset(&sh.k_caches[d], sh.df_scale_off),
                    DeviceMutPtr::from_buf_offset(&sh.v_caches[d], sh.df_scale_off),
                )
            } else {
                (DeviceMutPtr::null(), DeviceMutPtr::null())
            };

            let qk_desc = OnecatQkNormRopeKvDesc {
                q: self.d_draft_q.as_mut_ptr(),
                k: self.d_draft_k.as_mut_ptr(),
                v: self.d_draft_v.as_ptr(),
                q_norm_w: l.q_norm_w.as_ptr(),
                k_norm_w: l.k_norm_w.as_ptr(),
                cos_sin_cache: sh.cos_sin_cache.as_ptr(),
                positions: self.df_slot_ptr(1).as_typed_ptr::<i32>(),
                slot_mapping: self.df_slot_ptr(2).as_typed_ptr::<i32>(),
                k_cache: sh.k_caches[d].as_mut_ptr(),
                v_cache: sh.v_caches[d].as_mut_ptr(),
                k_scales: df_ks.as_mut_ptr(),
                v_scales: df_vs.as_mut_ptr(),
                num_tokens,
                num_q_heads: sh.local_q_heads,
                num_kv_heads: sh.local_kv_heads,
                head_dim: sh.head_dim,
                rotary_dim: sh.head_dim,
                block_size: sh.host.block_size,
                rms_eps: sh.host.rms_eps,
                gemma_norm: false,
                neox_style: true,
                kv_codec: sh.kv_codec,
            };
            ops_attn::qk_norm_rope_kv_write(&qk_desc, stream)?;

            // 2c. Paged GQA attention over `[context KV | query block]`.
            //     Supports FP16/FP8/INT8 KV codecs, Dynamic-K `k1 in 2..=8`, `is_causal`, and `G=4` > 16K.
            if use_spec_paged_gqa {
                ops_attn::spec_paged_gqa_fp16(
                    &OnecatSpecPagedGqaDesc {
                        q: self.d_draft_q.as_ptr(),
                        k_cache: sh.k_caches[d].as_ptr(),
                        v_cache: sh.v_caches[d].as_ptr(),
                        block_table: DevicePtr::from_buf(d_block_table).as_typed_ptr::<i32>(),
                        seq_lens: self.df_slot_ptr(3).as_typed_ptr::<i32>(),
                        output: self.d_draft_attn_out.as_mut_ptr(),
                        workspace: ws_ptr.as_mut_ptr(),
                        workspace_bytes: ws_bytes,
                        num_seqs,
                        max_blocks_per_seq,
                        num_q_heads: sh.local_q_heads,
                        num_kv_heads: sh.local_kv_heads,
                        block_size: sh.host.block_size,
                        sliding_window: sh.sliding_window,
                        softmax_scale,
                        is_causal: sh.is_causal,
                    },
                    stream,
                )?;
            } else {
                let pa_desc = OnecatPagedAttnDesc {
                    q: self.d_draft_q.as_ptr(),
                    k_cache: sh.k_caches[d].as_ptr(),
                    v_cache: sh.v_caches[d].as_ptr(),
                    k_scales: df_ks.as_ptr(),
                    v_scales: df_vs.as_ptr(),
                    block_table: DevicePtr::from_buf(d_block_table).as_typed_ptr::<i32>(),
                    seq_lens: self.df_slot_ptr(3).as_typed_ptr::<i32>(),
                    query_start_loc: self.df_slot_ptr(4).as_typed_ptr::<i32>(),
                    output: self.d_draft_attn_out.as_mut_ptr(),
                    workspace: ws_ptr.as_mut_ptr(),
                    workspace_bytes: ws_bytes,
                    num_seqs,
                    num_tokens,
                    max_q_len: k1 as i32,
                    max_kv_len,
                    max_blocks_per_seq,
                    num_q_heads: sh.local_q_heads,
                    num_kv_heads: sh.local_kv_heads,
                    head_dim: sh.head_dim,
                    block_size: sh.host.block_size,
                    sliding_window: sh.sliding_window,
                    softmax_scale,
                    kv_codec: sh.kv_codec,
                    is_causal: sh.is_causal,
                };
                ops_attn::paged_attention(sess, &pa_desc, stream)?;
            }

            // 2d. Range-preserving `o_proj` (alpha = 1/256 when FP16) + AllReduce + attn_conv.finish + norm.
            let o_scaled = matches!(l.o_proj, LinearWeight::Fp16 { .. });
            let o_alpha = if o_scaled {
                1.0 / DFLASH_SM70_WIDE_OUTPUT_SCALE
            } else {
                1.0
            };
            let attn_res_scale = if o_scaled {
                DFLASH_SM70_WIDE_OUTPUT_SCALE
            } else {
                1.0
            };
            linear_forward_m8_or_fast(
                &l.o_proj,
                l.m8_o.as_ref(),
                sess,
                DevicePtr::from_buf(&self.d_draft_attn_out),
                DeviceMutPtr::from_buf(&self.d_draft_hidden),
                num_tokens,
                o_alpha,
                ws_ptr,
                ws_bytes,
                stream,
            )?;

            let attn_base1 = l.attn_conv_base.byte_add(conv_side1_bytes);
            if can_fused_df_ar
                && o_scaled
                && let Some(handle) = p2p_ll
            {
                ops_comm::p2p_ll_ar_conv_rmsnorm(
                    handle,
                    &OnecatP2pArConvRmsNormDesc {
                        partial: self.d_draft_hidden.as_ptr(),
                        delta: DevicePtr::from_buf_offset(
                            &self.d_draft_conv_delta,
                            (delta_side1_off as usize) * 2,
                        )
                        .as_ptr(),
                        base: attn_base1.as_ptr(),
                        residual_f32: self.d_draft_residual.as_ptr(),
                        norm_weight: l.post_attention_layernorm.as_ptr(),
                        row_scales: ptr::null(),
                        out_norm: self.d_draft_hidden.as_mut_ptr(),
                        out_res_f32: self.d_draft_residual.as_mut_ptr(),
                        num_tokens,
                        hidden_size: 0,
                        block_size: k1 as i32,
                        d_stride0: delta_row_stride,
                        d_stride1: sh.conv_num_groups,
                        residual_scale: DFLASH_SM70_WIDE_OUTPUT_SCALE,
                        eps: sh.host.rms_eps,
                    },
                    stream,
                )?;
            } else {
                if sh.host.tp_size > 1 {
                    ops_comm::all_reduce(
                        require_comm(comm, "DFlash2 attn all_reduce")?,
                        DevicePtr::from_buf(&self.d_draft_hidden),
                        DeviceMutPtr::from_buf(&self.d_draft_hidden),
                        (num_tokens as usize) * (h as usize),
                        OnecatDtype::ONECAT_DTYPE_FP16,
                        stream,
                    )?;
                }
                ops_spec::spec_grouped_conv_fp16(
                    &OnecatSpecGroupedConvDesc {
                        x: self.d_draft_hidden.as_ptr(),
                        delta_full: self.d_draft_conv_delta.as_ptr(),
                        base: attn_base1.as_ptr(),
                        out: self.d_draft_conv_out.as_mut_ptr(),
                        in_row_scales: ptr::null(),
                        num_tokens,
                        hidden_size: h,
                        block_size: k1 as i32,
                        num_groups: sh.conv_num_groups,
                        group_size: sh.conv_group_size,
                        taps: sh.conv_taps,
                        delta_row_stride,
                        delta_side_offset: delta_side1_off,
                        output_scale: 1.0,
                        in_residual_scale: 1.0,
                    },
                    stream,
                )?;
                ops_spec::spec_rmsnorm_f32_res(
                    &OnecatSpecRmsNormResDesc {
                        x: self.d_draft_conv_out.as_ptr(),
                        residual_f32: self.d_draft_residual.as_mut_ptr(),
                        weight: l.post_attention_layernorm.as_ptr(),
                        out: self.d_draft_hidden.as_mut_ptr(),
                        num_tokens,
                        hidden_size: h,
                        eps: sh.host.rms_eps,
                        residual_scale: attn_res_scale,
                        has_residual: true,
                    },
                    stream,
                )?;
            }

            // 2e. mlp_conv.prepare + SwiGLU + down_proj + AllReduce + mlp_conv.finish + next/final norm.
            linear_forward_m8_or_fast(
                &l.mlp_conv_proj,
                l.m8_mlp_conv.as_ref(),
                sess,
                DevicePtr::from_buf(&self.d_draft_hidden),
                DeviceMutPtr::from_buf(&self.d_draft_conv_delta),
                num_tokens,
                1.0,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
            ops_spec::spec_grouped_conv_fp16(
                &OnecatSpecGroupedConvDesc {
                    x: self.d_draft_hidden.as_ptr(),
                    delta_full: self.d_draft_conv_delta.as_ptr(),
                    base: l.mlp_conv_base.as_ptr(),
                    out: self.d_draft_conv_out.as_mut_ptr(),
                    in_row_scales: ptr::null(),
                    num_tokens,
                    hidden_size: h,
                    block_size: k1 as i32,
                    num_groups: sh.conv_num_groups,
                    group_size: sh.conv_group_size,
                    taps: sh.conv_taps,
                    delta_row_stride,
                    delta_side_offset: 0,
                    output_scale: 1.0 / DFLASH_SM70_GATE_UP_INPUT_SCALE,
                    in_residual_scale: 1.0,
                },
                stream,
            )?;
            linear_forward_m8_or_fast(
                &l.gate_up_proj,
                l.m8_gate_up.as_ref(),
                sess,
                DevicePtr::from_buf(&self.d_draft_conv_out),
                DeviceMutPtr::from_buf(&self.d_draft_gate_up),
                num_tokens,
                1.0,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
            ops_spec::spec_silu_mul_sm70(
                DevicePtr::from_buf(&self.d_draft_gate_up),
                DeviceMutPtr::from_buf(&self.d_draft_mlp_mid),
                DeviceMutPtr::from_buf(&self.d_draft_row_scales),
                num_tokens,
                sh.inter_local,
                DFLASH_SM70_GATE_UP_INPUT_SCALE,
                stream,
            )?;
            linear_forward_m8_or_fast(
                &l.down_proj,
                l.m8_down.as_ref(),
                sess,
                DevicePtr::from_buf(&self.d_draft_mlp_mid),
                DeviceMutPtr::from_buf(&self.d_draft_hidden),
                num_tokens,
                1.0,
                ws_ptr,
                ws_bytes,
                stream,
            )?;

            let mlp_base1 = l.mlp_conv_base.byte_add(conv_side1_bytes);
            let next_norm_w = if d + 1 < sh.num_layers {
                sh.layers[d + 1].input_layernorm
            } else {
                sh.final_norm
            };
            if can_fused_df_ar && let Some(handle) = p2p_ll {
                ops_comm::p2p_ll_ar_conv_rmsnorm(
                    handle,
                    &OnecatP2pArConvRmsNormDesc {
                        partial: self.d_draft_hidden.as_ptr(),
                        delta: DevicePtr::from_buf_offset(
                            &self.d_draft_conv_delta,
                            (delta_side1_off as usize) * 2,
                        )
                        .as_ptr(),
                        base: mlp_base1.as_ptr(),
                        residual_f32: self.d_draft_residual.as_ptr(),
                        norm_weight: next_norm_w.as_ptr(),
                        row_scales: self.d_draft_row_scales.as_ptr(),
                        out_norm: self.d_draft_hidden.as_mut_ptr(),
                        out_res_f32: self.d_draft_residual.as_mut_ptr(),
                        num_tokens,
                        hidden_size: 0,
                        block_size: k1 as i32,
                        d_stride0: delta_row_stride,
                        d_stride1: sh.conv_num_groups,
                        residual_scale: DFLASH_SM70_WIDE_OUTPUT_SCALE,
                        eps: sh.host.rms_eps,
                    },
                    stream,
                )?;
            } else {
                ops_spec::spec_scale_rows_fp16(
                    DeviceMutPtr::from_buf(&self.d_draft_hidden),
                    DevicePtr::from_buf(&self.d_draft_row_scales),
                    num_tokens,
                    h,
                    DFLASH_SM70_WIDE_OUTPUT_SCALE,
                    stream,
                )?;
                if sh.host.tp_size > 1 {
                    ops_comm::all_reduce(
                        require_comm(comm, "DFlash2 mlp all_reduce")?,
                        DevicePtr::from_buf(&self.d_draft_hidden),
                        DeviceMutPtr::from_buf(&self.d_draft_hidden),
                        (num_tokens as usize) * (h as usize),
                        OnecatDtype::ONECAT_DTYPE_FP16,
                        stream,
                    )?;
                }
                ops_spec::spec_grouped_conv_fp16(
                    &OnecatSpecGroupedConvDesc {
                        x: self.d_draft_hidden.as_ptr(),
                        delta_full: self.d_draft_conv_delta.as_ptr(),
                        base: mlp_base1.as_ptr(),
                        out: self.d_draft_conv_out.as_mut_ptr(),
                        in_row_scales: ptr::null(),
                        num_tokens,
                        hidden_size: h,
                        block_size: k1 as i32,
                        num_groups: sh.conv_num_groups,
                        group_size: sh.conv_group_size,
                        taps: sh.conv_taps,
                        delta_row_stride,
                        delta_side_offset: delta_side1_off,
                        output_scale: 1.0,
                        in_residual_scale: 1.0,
                    },
                    stream,
                )?;
                ops_spec::spec_rmsnorm_f32_res(
                    &OnecatSpecRmsNormResDesc {
                        x: self.d_draft_conv_out.as_ptr(),
                        residual_f32: self.d_draft_residual.as_mut_ptr(),
                        weight: next_norm_w.as_ptr(),
                        out: self.d_draft_hidden.as_mut_ptr(),
                        num_tokens,
                        hidden_size: h,
                        eps: sh.host.rms_eps,
                        residual_scale: DFLASH_SM70_WIDE_OUTPUT_SCALE,
                        has_residual: true,
                    },
                    stream,
                )?;
            }
        }

        // 3. Gather mask rows `[1..=active_k]` per seq -> Draft LM Head + greedy argmax.
        //    When `eff_b == 1`, rows `[1..=active_k]` are already contiguous at offset +1 row.
        let row_bytes = (h as usize) * 2;
        let num_draft_rows = (eff_b * active_k) as i32;
        let mask_hidden_ptr = if eff_b == 1 {
            DevicePtr::from_buf_offset(&self.d_draft_hidden, row_bytes)
        } else {
            let row_ids_ptr = DevicePtr::from_buf_offset(
                &self.d_draft_mask_row_ids,
                active_k * self.draft_mask_stride * 4,
            );
            ops_tensor::qpn_gather_rows_fp16(
                DevicePtr::from_buf(&self.d_draft_hidden),
                row_ids_ptr,
                DeviceMutPtr::from_buf(&self.d_draft_mask_hidden),
                num_draft_rows,
                h,
                stream,
            )?;
            DevicePtr::from_buf(&self.d_draft_mask_hidden)
        };

        let out_draft_ptr = DeviceMutPtr::from_buf(&self.d_draft_out_ids);
        if let Some(ref selector) = self.candidate_selector
            && lm_head.vocab_owned()
        {
            return selector.select_greedy(
                sess,
                comm,
                lm_head,
                mask_hidden_ptr,
                self.df_slot_ptr(0),
                k1 as i32,
                eff_b,
                active_k,
                out_draft_ptr,
                ws_ptr,
                ws_bytes,
                stream,
            );
        }
        match sh.host.draft_head_mode {
            DFlash2DraftHeadMode::QpnOrCertify => {
                lm_head.run_qpn_draft_argmax(
                    sess,
                    comm,
                    mask_hidden_ptr,
                    num_draft_rows,
                    out_draft_ptr,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
            }
            DFlash2DraftHeadMode::HotNvfp4OrFp16 => {
                lm_head.run_hot_nvfp4_draft_and_local_argmax(
                    sess,
                    mask_hidden_ptr,
                    num_draft_rows,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
                lm_head.finish_hot_nvfp4_draft_argmax(
                    comm,
                    num_draft_rows,
                    out_draft_ptr,
                    stream,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn project_draft_qkv(
        &self,
        sess: &Session,
        l: &super::DFlash2LayerWeights,
        num_tokens: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if let Some(ref pw) = l.m8_qkv
            && (num_tokens <= 40 || (num_tokens <= 128 && pw.n >= 4096))
        {
            let outs_arr = [
                DeviceMutPtr::from_buf(&self.d_draft_q),
                DeviceMutPtr::from_buf(&self.d_draft_k),
                DeviceMutPtr::from_buf(&self.d_draft_v),
            ];
            ops_linear::gemm_int8_qpn8_sm70(
                &OnecatGemmInt8Qpn8Desc {
                    a: self.d_draft_conv_out.as_ptr(),
                    codes: pw.codes.as_ptr(),
                    scales_f16: pw.scales_f16.as_ptr(),
                    outputs: DeviceMutPtr::slice_as_raw_ptrs(&outs_arr),
                    n_list: l.m8_qkv_ns.as_ptr(),
                    num_outs: l.m8_qkv_ns.len() as i32,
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
            return Ok(());
        }
        if num_tokens <= 8
            && let (
                LinearWeight::Fp16 {
                    weight: qw,
                    n: qn,
                    k: qk,
                },
                LinearWeight::Fp16 {
                    weight: kw,
                    n: kn,
                    k: kk,
                },
                LinearWeight::Fp16 {
                    weight: vw,
                    n: vn,
                    k: vk,
                },
            ) = (&l.q_proj, &l.k_proj, &l.v_proj)
            && *qk == *kk
            && *qk == *vk
            && (*qk % 64) == 0
            && (*qn % 16) == 0
            && (*kn % 16) == 0
            && (*vn % 16) == 0
        {
            let ws_arr = [*qw, *kw, *vw];
            let outs_arr = [
                DeviceMutPtr::from_buf(&self.d_draft_q),
                DeviceMutPtr::from_buf(&self.d_draft_k),
                DeviceMutPtr::from_buf(&self.d_draft_v),
            ];
            let ns_arr = [*qn, *kn, *vn];
            ops_linear::gemm_fp16_multi5_sm70(
                &OnecatGemmFp16MultiDesc {
                    a: self.d_draft_conv_out.as_ptr(),
                    weights: DevicePtr::slice_as_raw_ptrs(&ws_arr),
                    outputs: DeviceMutPtr::slice_as_raw_ptrs(&outs_arr),
                    n_list: ns_arr.as_ptr(),
                    num_outs: ns_arr.len() as i32,
                    w_tail16: ptr::null(),
                    out_tail16: ptr::null_mut(),
                    m: num_tokens,
                    k: *qk,
                },
                stream,
            )?;
            return Ok(());
        }
        if (16..=512).contains(&num_tokens) {
            let ws = [&l.q_proj, &l.k_proj, &l.v_proj];
            let outs = [
                (
                    DeviceMutPtr::from_buf(&self.d_draft_q),
                    l.q_proj.out_features(),
                ),
                (
                    DeviceMutPtr::from_buf(&self.d_draft_k),
                    l.k_proj.out_features(),
                ),
                (
                    DeviceMutPtr::from_buf(&self.d_draft_v),
                    l.v_proj.out_features(),
                ),
            ];
            let (ran, _) = try_forward_dense_linear_ex(
                sess,
                &DenseLinearExCall {
                    a_fp16: DevicePtr::from_buf(&self.d_draft_conv_out),
                    a_k16: DevicePtr::null(),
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
            )?;
            if ran {
                return Ok(());
            }
        }
        linear_forward_fast(
            &l.q_proj,
            sess,
            DevicePtr::from_buf(&self.d_draft_conv_out),
            DeviceMutPtr::from_buf(&self.d_draft_q),
            num_tokens,
            1.0,
            ws_ptr,
            ws_bytes,
            stream,
        )?;
        linear_forward_fast(
            &l.k_proj,
            sess,
            DevicePtr::from_buf(&self.d_draft_conv_out),
            DeviceMutPtr::from_buf(&self.d_draft_k),
            num_tokens,
            1.0,
            ws_ptr,
            ws_bytes,
            stream,
        )?;
        linear_forward_fast(
            &l.v_proj,
            sess,
            DevicePtr::from_buf(&self.d_draft_conv_out),
            DeviceMutPtr::from_buf(&self.d_draft_v),
            num_tokens,
            1.0,
            ws_ptr,
            ws_bytes,
            stream,
        )
    }
}
