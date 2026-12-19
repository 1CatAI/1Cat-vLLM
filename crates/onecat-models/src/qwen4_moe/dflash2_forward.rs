// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DFlash2 5-layer parallel block draft forward (safe Rust).

use std::ptr;

use anyhow::{Result, bail};
use onecat_ops::attention as ops_attn;
use onecat_ops::comm as ops_comm;
use onecat_ops::linear as ops_linear;
use onecat_ops::spec as ops_spec;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatGemmFp16MultiDesc, OnecatGemmInt8Qpn8Desc,
    OnecatP2pArConvRmsNormDesc, OnecatPagedAttnDesc, OnecatQkNormRopeKvDesc,
    OnecatSpecConvPrepareDesc, OnecatSpecGateUpSiluDesc, OnecatSpecGemmWmmaDesc,
    OnecatSpecGroupedConvDesc, OnecatSpecPagedGqaDesc, OnecatSpecRmsNormResDesc, OnecatStream,
    Session,
};

use crate::LinearWeight;
use crate::blocks::require_comm;

use super::Qwen4MoeRank;
use super::linear::{linear_forward_fast, linear_forward_m8_or_fast};

impl Qwen4MoeRank {
    /// Runs DFlash2 5-layer parallel block forward pass for `eff_b * (active_k + 1)` tokens
    /// (`[anchor, mask_1..mask_K]` per seq) -> `lm_head` + `local_argmax_fp16` on the `eff_b * active_k` mask positions.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_dflash2_draft_inner(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        eff_b: usize,
        active_k: usize,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let df = self.dflash2_ref()?;
        let s = &df.shared;
        let sh = &self.shared;
        let table = df
            .ring
            .as_ref()
            .map_or(&self.step_io.d_block_table, |r| &r.table);
        let k = active_k.clamp(1, s.steps);
        let k1 = k + 1;
        let num_seqs = eff_b as i32;
        let num_tokens = (eff_b * k1) as i32;
        let h = s.hidden_size;
        let ws_ptr = DeviceMutPtr::from_buf(&self.scratch.d_workspace);
        let ws_bytes = self.scratch.d_workspace.len();
        let delta_row_stride = 2 * s.conv_taps * s.conv_num_groups;
        let delta_side1_off = s.conv_taps * s.conv_num_groups;
        let softmax_scale = 1.0f32 / (s.head_dim as f32).sqrt();
        let p2p_ll = self.lm_head.ensure_p2p_ll_ready(comm, true)?;
        let use_fused_df_ar = sh.tp_size == 4
            && h == 2048
            && (8 % k1) == 0
            && s.conv_taps == 2
            && s.conv_group_size == 16
            && (num_tokens % 8) == 0
            && p2p_ll.is_some();

        const DFLASH_SM70_GATE_UP_INPUT_SCALE: f32 = 32.0;
        const DFLASH_SM70_WIDE_OUTPUT_SCALE: f32 = 256.0;

        // 1. Embed query block [anchor, mask, ..., mask] with target embed_tokens -> FP32 residual + layer 0 input_layernorm
        sh.vocab_embed.lookup(
            comm,
            df.df_slot_ptr(0),
            DeviceMutPtr::from_buf(&df.d_draft_embed_fp16),
            num_tokens,
            stream,
        )?;
        ops_spec::spec_rmsnorm_f32_res(
            &OnecatSpecRmsNormResDesc {
                x: df.d_draft_embed_fp16.as_ptr(),
                residual_f32: df.d_draft_residual.as_mut_ptr(),
                weight: s.layers[0].input_layernorm.as_ptr(),
                out: df.d_draft_hidden.as_mut_ptr(),
                num_tokens,
                hidden_size: h,
                eps: sh.rms_eps,
                residual_scale: 1.0,
                has_residual: false,
            },
            stream,
        )?;

        // 2. Execute 5 DFlash2 layers (exact dflash_sm70 BF16-RNE + causal SWA=2048 attn + grouped conv + SwiGLU)
        let kv_codec_kind = super::buffers::effective_df_kv_codec(sh.kv_arena.kv_codec_kind);
        let kv_codec = kv_codec_kind.to_ffi();
        let (df_kv_bytes, df_scale_off, _) = super::buffers::df_kv_buffer_layout(
            s.kv_blocks,
            sh.kv_arena.block_size as usize,
            s.local_kv_heads as usize,
            s.head_dim as usize,
            kv_codec_kind,
        );
        let conv_side1_bytes = (s.conv_taps as usize) * (h as usize) * 2;
        let can_fused_conv_prep = s.conv_taps == 2
            && s.conv_group_size == 16
            && (h % 128) == 0
            && (s.conv_num_groups % 4) == 0;
        for d in 0..s.num_layers {
            let l = &s.layers[d];

            // attention_conv.prepare: fused kernel_projection + side-0 grouped conv + compact side-1
            let (attn_d_stride0, attn_side1_off) = if can_fused_conv_prep
                && let LinearWeight::Fp16 { weight, n, k } = l.attn_conv_proj
                && n == 4 * s.conv_num_groups
                && k == h
            {
                ops_spec::spec_conv_prepare_fp16(
                    &OnecatSpecConvPrepareDesc {
                        input: df.d_draft_hidden.as_ptr(),
                        weight: weight.as_ptr(),
                        packed_weight: l
                            .packed_attn_conv
                            .as_ref()
                            .map_or(ptr::null(), |b| b.as_ptr()),
                        base_s0: l.attn_conv_base.as_ptr(),
                        conv_out: df.d_draft_conv_out.as_mut_ptr(),
                        coeff_side1: df.d_draft_conv_delta.as_mut_ptr(),
                        num_tokens,
                        hidden_size: h,
                        num_groups: s.conv_num_groups,
                        block_size: k1 as i32,
                        tile: 8,
                        warps: 8,
                        output_scale: 1.0,
                    },
                    stream,
                )?;
                (2 * s.conv_num_groups, 0)
            } else {
                linear_forward_m8_or_fast(
                    &l.attn_conv_proj,
                    l.m8_attn_conv.as_ref(),
                    sess,
                    DevicePtr::from_buf(&df.d_draft_hidden),
                    DeviceMutPtr::from_buf(&df.d_draft_conv_delta),
                    num_tokens,
                    1.0,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
                ops_spec::spec_grouped_conv_fp16(
                    &OnecatSpecGroupedConvDesc {
                        x: df.d_draft_hidden.as_ptr(),
                        delta_full: df.d_draft_conv_delta.as_ptr(),
                        base: l.attn_conv_base.as_ptr(),
                        out: df.d_draft_conv_out.as_mut_ptr(),
                        in_row_scales: ptr::null(),
                        num_tokens,
                        hidden_size: h,
                        block_size: k1 as i32,
                        num_groups: s.conv_num_groups,
                        group_size: s.conv_group_size,
                        taps: s.conv_taps,
                        delta_row_stride,
                        delta_side_offset: 0,
                        output_scale: 1.0,
                        in_residual_scale: 1.0,
                    },
                    stream,
                )?;
                (delta_row_stride, delta_side1_off)
            };

            // Fused Q/K/V projections on conv output (1 INT8 QPN8 launch at 1 <= M <= 32, cuBLAS for M > 32)
            let mut qkv_fused = false;
            if num_tokens <= 32
                && let Some(ref pw) = l.m8_qkv
            {
                let outs_arr = [
                    DeviceMutPtr::from_buf(&df.d_draft_q),
                    DeviceMutPtr::from_buf(&df.d_draft_k),
                    DeviceMutPtr::from_buf(&df.d_draft_v),
                ];
                ops_linear::gemm_int8_qpn8_sm70(
                    &OnecatGemmInt8Qpn8Desc {
                        a: df.d_draft_conv_out.as_ptr(),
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
                qkv_fused = true;
            }
            if !qkv_fused
                && num_tokens <= 8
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
                    DeviceMutPtr::from_buf(&df.d_draft_q),
                    DeviceMutPtr::from_buf(&df.d_draft_k),
                    DeviceMutPtr::from_buf(&df.d_draft_v),
                ];
                let ns_arr = [*qn, *kn, *vn];
                ops_linear::gemm_fp16_multi5_sm70(
                    &OnecatGemmFp16MultiDesc {
                        a: df.d_draft_conv_out.as_ptr(),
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
                qkv_fused = true;
            }
            if !qkv_fused {
                linear_forward_fast(
                    &l.q_proj,
                    sess,
                    DevicePtr::from_buf(&df.d_draft_conv_out),
                    DeviceMutPtr::from_buf(&df.d_draft_q),
                    num_tokens,
                    1.0,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
                linear_forward_fast(
                    &l.k_proj,
                    sess,
                    DevicePtr::from_buf(&df.d_draft_conv_out),
                    DeviceMutPtr::from_buf(&df.d_draft_k),
                    num_tokens,
                    1.0,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
                linear_forward_fast(
                    &l.v_proj,
                    sess,
                    DevicePtr::from_buf(&df.d_draft_conv_out),
                    DeviceMutPtr::from_buf(&df.d_draft_v),
                    num_tokens,
                    1.0,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
            }

            let (df_ks, df_vs) = if kv_codec_kind.has_scales() {
                if s.k_caches[d].len() < df_kv_bytes || s.v_caches[d].len() < df_kv_bytes {
                    bail!(
                        "DFlash2 layer {d} quantized KV buffer ({} B) smaller than expected layout ({df_kv_bytes} B)",
                        s.k_caches[d].len()
                    );
                }
                (
                    DeviceMutPtr::from_buf_offset(&s.k_caches[d], df_scale_off),
                    DeviceMutPtr::from_buf_offset(&s.v_caches[d], df_scale_off),
                )
            } else {
                (DeviceMutPtr::null(), DeviceMutPtr::null())
            };
            let qk_desc = OnecatQkNormRopeKvDesc {
                q: df.d_draft_q.as_mut_ptr(),
                k: df.d_draft_k.as_mut_ptr(),
                v: df.d_draft_v.as_ptr(),
                q_norm_w: l.q_norm_w.as_ptr(),
                k_norm_w: l.k_norm_w.as_ptr(),
                cos_sin_cache: s.cos_sin_cache.as_ptr(),
                positions: df.df_slot_ptr(1).as_typed_ptr::<i32>(),
                slot_mapping: df.df_slot_ptr(2).as_typed_ptr::<i32>(),
                k_cache: s.k_caches[d].as_mut_ptr(),
                v_cache: s.v_caches[d].as_mut_ptr(),
                k_scales: df_ks.as_mut_ptr(),
                v_scales: df_vs.as_mut_ptr(),
                num_tokens,
                num_q_heads: s.local_q_heads,
                num_kv_heads: s.local_kv_heads,
                head_dim: s.head_dim,
                rotary_dim: s.head_dim,
                block_size: sh.kv_arena.block_size,
                rms_eps: sh.rms_eps,
                gemma_norm: false,
                neox_style: true,
                kv_codec,
            };
            ops_attn::qk_norm_rope_kv_write(&qk_desc, stream)?;

            // Sliding-window paged attention honoring `s.is_causal` from `dflash2.config_meta`.
            // FP8/INT8 quantized KV codecs take the unified `paged_attention` path with scale pointers.
            if !kv_codec_kind.has_scales()
                && k1 == 8
                && s.head_dim == 128
                && (s.local_q_heads & 3) == 0
                && s.local_kv_heads > 0
                && (s.local_q_heads % s.local_kv_heads) == 0
                && ((s.local_q_heads / s.local_kv_heads) & 3) == 0
            {
                ops_attn::spec_paged_gqa_fp16(
                    &OnecatSpecPagedGqaDesc {
                        q: df.d_draft_q.as_ptr(),
                        k_cache: s.k_caches[d].as_ptr(),
                        v_cache: s.v_caches[d].as_ptr(),
                        block_table: DevicePtr::from_buf(table).as_typed_ptr::<i32>(),
                        seq_lens: df.df_slot_ptr(3).as_typed_ptr::<i32>(),
                        output: df.d_draft_attn_out.as_mut_ptr(),
                        workspace: ws_ptr.as_mut_ptr(),
                        workspace_bytes: ws_bytes,
                        num_seqs,
                        max_blocks_per_seq,
                        num_q_heads: s.local_q_heads,
                        num_kv_heads: s.local_kv_heads,
                        block_size: sh.kv_arena.block_size,
                        sliding_window: s.sliding_window,
                        softmax_scale,
                        is_causal: s.is_causal,
                    },
                    stream,
                )?;
            } else {
                let pa_desc = OnecatPagedAttnDesc {
                    q: df.d_draft_q.as_ptr(),
                    k_cache: s.k_caches[d].as_ptr(),
                    v_cache: s.v_caches[d].as_ptr(),
                    k_scales: df_ks.as_ptr(),
                    v_scales: df_vs.as_ptr(),
                    block_table: DevicePtr::from_buf(table).as_typed_ptr::<i32>(),
                    seq_lens: df.df_slot_ptr(3).as_typed_ptr::<i32>(),
                    query_start_loc: df.df_slot_ptr(4).as_typed_ptr::<i32>(),
                    output: df.d_draft_attn_out.as_mut_ptr(),
                    workspace: ws_ptr.as_mut_ptr(),
                    workspace_bytes: ws_bytes,
                    num_seqs,
                    num_tokens,
                    max_q_len: k1 as i32,
                    max_kv_len,
                    max_blocks_per_seq,
                    num_q_heads: s.local_q_heads,
                    num_kv_heads: s.local_kv_heads,
                    head_dim: s.head_dim,
                    block_size: sh.kv_arena.block_size,
                    sliding_window: s.sliding_window,
                    softmax_scale,
                    kv_codec,
                    is_causal: s.is_causal,
                };
                ops_attn::paged_attention(sess, &pa_desc, stream)?;
            }

            // Range-preserving o_proj with alpha = 1 / 256.0 (exact match to DFLASH_SM70_WIDE_OUTPUT_SCALE)
            if num_tokens > 8
                && let LinearWeight::Fp16 { weight, n, k } = l.o_proj
                && (n % 32) == 0
                && (k % 32) == 0
            {
                ops_spec::spec_gemm_fp16_wmma_scaled(
                    &OnecatSpecGemmWmmaDesc {
                        input: df.d_draft_attn_out.as_ptr(),
                        weight: weight.as_ptr(),
                        output: df.d_draft_hidden.as_mut_ptr(),
                        workspace: ws_ptr.as_mut_ptr(),
                        workspace_bytes: ws_bytes,
                        m: num_tokens,
                        n,
                        k,
                        inv_input_scale: 1.0 / DFLASH_SM70_WIDE_OUTPUT_SCALE,
                    },
                    stream,
                )?;
            } else {
                linear_forward_m8_or_fast(
                    &l.o_proj,
                    l.m8_o.as_ref(),
                    sess,
                    DevicePtr::from_buf(&df.d_draft_attn_out),
                    DeviceMutPtr::from_buf(&df.d_draft_hidden),
                    num_tokens,
                    1.0 / DFLASH_SM70_WIDE_OUTPUT_SCALE,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
            }
            let attn_base1 = l.attn_conv_base.byte_add(conv_side1_bytes);
            if use_fused_df_ar && let Some(handle) = p2p_ll {
                // Fused 16-SM TP4 NVLink AllReduce + Grouped Conv(side1) + BF16-RNE Residual Add & RMSNorm
                ops_comm::p2p_ll_ar_conv_rmsnorm(
                    handle,
                    &OnecatP2pArConvRmsNormDesc {
                        partial: df.d_draft_hidden.as_ptr(),
                        delta: DevicePtr::from_buf_offset(
                            &df.d_draft_conv_delta,
                            (attn_side1_off as usize) * 2,
                        )
                        .as_ptr(),
                        base: attn_base1.as_ptr(),
                        residual_f32: df.d_draft_residual.as_ptr(),
                        norm_weight: l.post_attention_layernorm.as_ptr(),
                        row_scales: ptr::null(),
                        out_norm: df.d_draft_hidden.as_mut_ptr(),
                        out_res_f32: df.d_draft_residual.as_mut_ptr(),
                        num_tokens,
                        hidden_size: 0,
                        block_size: k1 as i32,
                        d_stride0: attn_d_stride0,
                        d_stride1: s.conv_num_groups,
                        residual_scale: DFLASH_SM70_WIDE_OUTPUT_SCALE,
                        eps: sh.rms_eps,
                    },
                    stream,
                )?;
            } else {
                if sh.tp_size > 1 {
                    ops_comm::all_reduce(
                        require_comm(comm, "DFlash2 attn all_reduce")?,
                        DevicePtr::from_buf(&df.d_draft_hidden),
                        DeviceMutPtr::from_buf(&df.d_draft_hidden),
                        (num_tokens as usize) * (h as usize),
                        OnecatDtype::ONECAT_DTYPE_FP16,
                        stream,
                    )?;
                }

                // attention_conv.finish (on 1/256-scaled output) + FP32 residual add (* 256) + BF16-RNE post_attention_layernorm
                ops_spec::spec_grouped_conv_fp16(
                    &OnecatSpecGroupedConvDesc {
                        x: df.d_draft_hidden.as_ptr(),
                        delta_full: df.d_draft_conv_delta.as_ptr(),
                        base: attn_base1.as_ptr(),
                        out: df.d_draft_conv_out.as_mut_ptr(),
                        in_row_scales: ptr::null(),
                        num_tokens,
                        hidden_size: h,
                        block_size: k1 as i32,
                        num_groups: s.conv_num_groups,
                        group_size: s.conv_group_size,
                        taps: s.conv_taps,
                        delta_row_stride: attn_d_stride0,
                        delta_side_offset: attn_side1_off,
                        output_scale: 1.0,
                        in_residual_scale: 1.0,
                    },
                    stream,
                )?;
                ops_spec::spec_rmsnorm_f32_res(
                    &OnecatSpecRmsNormResDesc {
                        x: df.d_draft_conv_out.as_ptr(),
                        residual_f32: df.d_draft_residual.as_mut_ptr(),
                        weight: l.post_attention_layernorm.as_ptr(),
                        out: df.d_draft_hidden.as_mut_ptr(),
                        num_tokens,
                        hidden_size: h,
                        eps: sh.rms_eps,
                        residual_scale: DFLASH_SM70_WIDE_OUTPUT_SCALE,
                        has_residual: true,
                    },
                    stream,
                )?;
            }

            // mlp_conv.prepare with output_scale = 1 / 32.0 (DFLASH_SM70_GATE_UP_INPUT_SCALE)
            let (mlp_d_stride0, mlp_side1_off) = if can_fused_conv_prep
                && let LinearWeight::Fp16 { weight, n, k } = l.mlp_conv_proj
                && n == 4 * s.conv_num_groups
                && k == h
            {
                ops_spec::spec_conv_prepare_fp16(
                    &OnecatSpecConvPrepareDesc {
                        input: df.d_draft_hidden.as_ptr(),
                        weight: weight.as_ptr(),
                        packed_weight: l
                            .packed_mlp_conv
                            .as_ref()
                            .map_or(ptr::null(), |b| b.as_ptr()),
                        base_s0: l.mlp_conv_base.as_ptr(),
                        conv_out: df.d_draft_conv_out.as_mut_ptr(),
                        coeff_side1: df.d_draft_conv_delta.as_mut_ptr(),
                        num_tokens,
                        hidden_size: h,
                        num_groups: s.conv_num_groups,
                        block_size: k1 as i32,
                        tile: 8,
                        warps: 8,
                        output_scale: 1.0 / DFLASH_SM70_GATE_UP_INPUT_SCALE,
                    },
                    stream,
                )?;
                (2 * s.conv_num_groups, 0)
            } else {
                linear_forward_m8_or_fast(
                    &l.mlp_conv_proj,
                    l.m8_mlp_conv.as_ref(),
                    sess,
                    DevicePtr::from_buf(&df.d_draft_hidden),
                    DeviceMutPtr::from_buf(&df.d_draft_conv_delta),
                    num_tokens,
                    1.0,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
                ops_spec::spec_grouped_conv_fp16(
                    &OnecatSpecGroupedConvDesc {
                        x: df.d_draft_hidden.as_ptr(),
                        delta_full: df.d_draft_conv_delta.as_ptr(),
                        base: l.mlp_conv_base.as_ptr(),
                        out: df.d_draft_conv_out.as_mut_ptr(),
                        in_row_scales: ptr::null(),
                        num_tokens,
                        hidden_size: h,
                        block_size: k1 as i32,
                        num_groups: s.conv_num_groups,
                        group_size: s.conv_group_size,
                        taps: s.conv_taps,
                        delta_row_stride,
                        delta_side_offset: 0,
                        output_scale: 1.0 / DFLASH_SM70_GATE_UP_INPUT_SCALE,
                        in_residual_scale: 1.0,
                    },
                    stream,
                )?;
                (delta_row_stride, delta_side1_off)
            };

            let gu_ws_need = (num_tokens as usize) * (s.inter_local as usize) * 4;
            if num_tokens > 8
                && let LinearWeight::Fp16 { weight, n, k } = l.gate_up_proj
                && n == 2 * s.inter_local
                && (s.inter_local % 32) == 0
                && s.inter_local <= 8192
                && (k % 64) == 0
                && ws_bytes >= gu_ws_need
            {
                ops_spec::spec_gate_up_silu_fp16(
                    &OnecatSpecGateUpSiluDesc {
                        x: df.d_draft_conv_out.as_ptr(),
                        gate_up_weight: weight.as_ptr(),
                        output: df.d_draft_mlp_mid.as_mut_ptr(),
                        output_scales: DeviceMutPtr::from_buf(&df.d_draft_row_scales)
                            .as_typed_mut_ptr::<f32>(),
                        workspace: ws_ptr.as_mut_ptr(),
                        workspace_bytes: ws_bytes,
                        num_tokens,
                        inter_size: s.inter_local,
                        k,
                        inv_input_scale: 1.0,
                        gate_up_scale: DFLASH_SM70_GATE_UP_INPUT_SCALE,
                    },
                    stream,
                )?;
            } else {
                linear_forward_m8_or_fast(
                    &l.gate_up_proj,
                    l.m8_gate_up.as_ref(),
                    sess,
                    DevicePtr::from_buf(&df.d_draft_conv_out),
                    DeviceMutPtr::from_buf(&df.d_draft_gate_up),
                    num_tokens,
                    1.0,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
                ops_spec::spec_silu_mul_sm70(
                    DevicePtr::from_buf(&df.d_draft_gate_up),
                    DeviceMutPtr::from_buf(&df.d_draft_mlp_mid),
                    DeviceMutPtr::from_buf(&df.d_draft_row_scales),
                    num_tokens,
                    s.inter_local,
                    DFLASH_SM70_GATE_UP_INPUT_SCALE,
                    stream,
                )?;
            }
            if num_tokens > 8
                && let LinearWeight::Fp16 { weight, n, k } = l.down_proj
                && (n % 32) == 0
                && (k % 32) == 0
            {
                ops_spec::spec_gemm_fp16_wmma_scaled(
                    &OnecatSpecGemmWmmaDesc {
                        input: df.d_draft_mlp_mid.as_ptr(),
                        weight: weight.as_ptr(),
                        output: df.d_draft_hidden.as_mut_ptr(),
                        workspace: ws_ptr.as_mut_ptr(),
                        workspace_bytes: ws_bytes,
                        m: num_tokens,
                        n,
                        k,
                        inv_input_scale: 1.0,
                    },
                    stream,
                )?;
            } else {
                linear_forward_m8_or_fast(
                    &l.down_proj,
                    l.m8_down.as_ref(),
                    sess,
                    DevicePtr::from_buf(&df.d_draft_mlp_mid),
                    DeviceMutPtr::from_buf(&df.d_draft_hidden),
                    num_tokens,
                    1.0,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
            }
            let mlp_base1 = l.mlp_conv_base.byte_add(conv_side1_bytes);
            let next_norm_w = if d + 1 < s.num_layers {
                s.layers[d + 1].input_layernorm
            } else {
                s.final_norm
            };
            if use_fused_df_ar && let Some(handle) = p2p_ll {
                // Fused row-scale + 16-SM TP4 NVLink AllReduce + Grouped Conv(side1) + BF16-RNE Residual Add & RMSNorm
                ops_comm::p2p_ll_ar_conv_rmsnorm(
                    handle,
                    &OnecatP2pArConvRmsNormDesc {
                        partial: df.d_draft_hidden.as_ptr(),
                        delta: DevicePtr::from_buf_offset(
                            &df.d_draft_conv_delta,
                            (mlp_side1_off as usize) * 2,
                        )
                        .as_ptr(),
                        base: mlp_base1.as_ptr(),
                        residual_f32: df.d_draft_residual.as_ptr(),
                        norm_weight: next_norm_w.as_ptr(),
                        row_scales: df.d_draft_row_scales.as_ptr(),
                        out_norm: df.d_draft_hidden.as_mut_ptr(),
                        out_res_f32: df.d_draft_residual.as_mut_ptr(),
                        num_tokens,
                        hidden_size: 0,
                        block_size: k1 as i32,
                        d_stride0: mlp_d_stride0,
                        d_stride1: s.conv_num_groups,
                        residual_scale: DFLASH_SM70_WIDE_OUTPUT_SCALE,
                        eps: sh.rms_eps,
                    },
                    stream,
                )?;
            } else {
                // Rescale each rank's partial down_proj output by `row_scales_local / 256.0`
                // BEFORE TP AllReduce so all ranks sum in identical 1/256-scaled coordinates!
                ops_spec::spec_scale_rows_fp16(
                    DeviceMutPtr::from_buf(&df.d_draft_hidden),
                    DevicePtr::from_buf(&df.d_draft_row_scales),
                    num_tokens,
                    h,
                    DFLASH_SM70_WIDE_OUTPUT_SCALE,
                    stream,
                )?;
                if sh.tp_size > 1 {
                    ops_comm::all_reduce(
                        require_comm(comm, "DFlash2 mlp all_reduce")?,
                        DevicePtr::from_buf(&df.d_draft_hidden),
                        DeviceMutPtr::from_buf(&df.d_draft_hidden),
                        (num_tokens as usize) * (h as usize),
                        OnecatDtype::ONECAT_DTYPE_FP16,
                        stream,
                    )?;
                }

                // mlp_conv.finish (already in 1/256-scaled coords!) + FP32 residual add (* 256) + next norm (or final norm!)
                ops_spec::spec_grouped_conv_fp16(
                    &OnecatSpecGroupedConvDesc {
                        x: df.d_draft_hidden.as_ptr(),
                        delta_full: df.d_draft_conv_delta.as_ptr(),
                        base: mlp_base1.as_ptr(),
                        out: df.d_draft_conv_out.as_mut_ptr(),
                        in_row_scales: ptr::null(),
                        num_tokens,
                        hidden_size: h,
                        block_size: k1 as i32,
                        num_groups: s.conv_num_groups,
                        group_size: s.conv_group_size,
                        taps: s.conv_taps,
                        delta_row_stride: mlp_d_stride0,
                        delta_side_offset: mlp_side1_off,
                        output_scale: 1.0,
                        in_residual_scale: 1.0,
                    },
                    stream,
                )?;
                ops_spec::spec_rmsnorm_f32_res(
                    &OnecatSpecRmsNormResDesc {
                        x: df.d_draft_conv_out.as_ptr(),
                        residual_f32: df.d_draft_residual.as_mut_ptr(),
                        weight: next_norm_w.as_ptr(),
                        out: df.d_draft_hidden.as_mut_ptr(),
                        num_tokens,
                        hidden_size: h,
                        eps: sh.rms_eps,
                        residual_scale: DFLASH_SM70_WIDE_OUTPUT_SCALE,
                        has_residual: true,
                    },
                    stream,
                )?;
            }
        }

        // 3. Gather mask rows [1..=K] -> CandidateSelector (when present) or full-vocab QPN argmax.
        let row_bytes = (h as usize) * 2;
        let total_draft_rows = eff_b * k;
        let mask_hidden_ptr = if eff_b == 1 {
            DevicePtr::from_buf_offset(&df.d_draft_hidden, row_bytes)
        } else {
            let row_ids_ptr =
                DevicePtr::from_buf_offset(&df.d_draft_mask_row_ids, k * df.draft_mask_stride * 4);
            ops_tensor::qpn_gather_rows_fp16(
                DevicePtr::from_buf(&df.d_draft_hidden),
                row_ids_ptr,
                DeviceMutPtr::from_buf(&df.d_draft_mask_hidden),
                total_draft_rows as i32,
                h,
                stream,
            )?;
            DevicePtr::from_buf(&df.d_draft_mask_hidden)
        };
        if let Some(ref selector) = df.candidate_selector
            && self.lm_head.vocab_owned()
        {
            return selector.select_greedy(
                sess,
                comm,
                &self.lm_head,
                mask_hidden_ptr,
                df.df_slot_ptr(0),
                k1 as i32,
                eff_b,
                k,
                DeviceMutPtr::from_buf(&df.d_draft_out_ids),
                ws_ptr,
                ws_bytes,
                stream,
            );
        }
        let chunk_max = if total_draft_rows <= 128 {
            64
        } else {
            total_draft_rows
        };
        let mut row_off = 0usize;
        while row_off < total_draft_rows {
            let chunk = (total_draft_rows - row_off).min(chunk_max);
            self.lm_head.run_qpn_draft_argmax(
                sess,
                comm,
                mask_hidden_ptr.byte_add(row_off * row_bytes),
                chunk as i32,
                DeviceMutPtr::from_buf_offset(&df.d_draft_out_ids, row_off * 4),
                ws_ptr,
                ws_bytes,
                stream,
            )?;
            row_off += chunk;
        }
        Ok(())
    }
}
