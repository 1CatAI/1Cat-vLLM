// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Inkling-2-Mini Loop Transformer & Block AttnRes Execution Driver.
//
// Exact `v1.6.1:vllm/models/inkling2/sm70/loop.py` & `model.py` forward:
//   - Looped schedule: prelude `0..core_start`, core `core_start..core_end` x `num_passes`,
//     coda `core_end..num_layers` (48 visits, 48 KV layers, per-pass sconv states for 24L).
//   - Non-looped schedule: `0..num_layers` x 1 pass.
//   - Cross-pass message `attn_res` over the previous pass's block bank + low-rank `tanh`
//     controller blending into `(x_q, x_k, x_v)` and `mlp_in` on passes `1..num_passes-1`.
//   - DSpark target feature tap capture at layer visit indices (e.g. `[5, 23, 41, 48]`).

use anyhow::Result;
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::ssm as ops_ssm;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatGemmFp16Desc, OnecatLoopControllerDesc, OnecatRmsNormDesc,
    OnecatStream, Session,
};

use crate::blocks::{DenseGqaBuffers, DenseGqaDims, forward_dense_gqa_attn};

use super::Inkling2Rank;
use super::sconv::VerifySconvCtx;
use super::types::{LayerMixer, LoopControllerWeights};

impl Inkling2Rank {
    /// Runs low-rank `tanh` loop message controller blending for streams
    /// `stream_start..stream_start + num_streams`, writing normalized FP16 `[num_streams, T, H]`
    /// into `out_fp16` (exact `v1.6.1:loop.py::Inkling2LoopDecoderLayer::blend`).
    #[allow(clippy::too_many_arguments)]
    fn run_loop_controller_blend(
        &self,
        sess: &Session,
        ctrl: &LoopControllerWeights,
        gate_rank: i32,
        stream_start: usize,
        num_streams: usize,
        dest_fp32: DevicePtr,
        num_dest_streams: i32,
        msg_fp32: DevicePtr,
        norm_weight: DevicePtr,
        num_norm_streams: i32,
        out_fp16: DeviceMutPtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let h = self.hidden_size;
        let h_usize = h as usize;
        let r = gate_rank as usize;
        let tok_f32_bytes = (num_tokens as usize) * h_usize * 4;
        let tok_f16_bytes = (num_tokens as usize) * h_usize * 2;
        let norm_row_bytes = h_usize * 2;
        let down_stream_bytes = r * (2 * h_usize) * 2;
        let gf_stream_bytes = (2 * h_usize) * r * 2;

        for s in 0..num_streams {
            let si = stream_start + s;
            let ds = if num_dest_streams == 1 { 0 } else { s };
            let ns = if num_norm_streams == 1 { 0 } else { s };
            let d_s = dest_fp32.byte_add(ds * tok_f32_bytes);
            let m_s = msg_fp32.byte_add(s * tok_f32_bytes);
            let n_s = norm_weight.byte_add(ns * norm_row_bytes);
            let o_s = out_fp16.byte_add(s * tok_f16_bytes);

            ops_ssm::loop_controller_pair_norm(
                &OnecatLoopControllerDesc {
                    dest_fp32: d_s.as_typed_ptr::<f32>(),
                    msg_fp32: m_s.as_typed_ptr::<f32>(),
                    output_fp16: self.d_ctrl_pair.as_mut_ptr(),
                    num_streams: 1,
                    num_dest_streams: 1,
                    num_norm_streams: 1,
                    num_tokens,
                    hidden_size: h,
                    eps: 1e-6,
                    norm_eps: self.rms_eps,
                    ..Default::default()
                },
                stream,
            )?;
            ops_linear::gemm_fp16(
                sess,
                &OnecatGemmFp16Desc {
                    a: self.d_ctrl_pair.as_ptr(),
                    b: ctrl.down_weight.byte_add(si * down_stream_bytes).as_ptr(),
                    bias: std::ptr::null(),
                    c: self.d_ctrl_mid.as_mut_ptr(),
                    m: num_tokens,
                    n: gate_rank,
                    k: 2 * h,
                    alpha: 1.0,
                    beta: 0.0,
                    out_fp32: false,
                    accumulate_fp32: true,
                },
                stream,
            )?;
            ops_linear::gemm_fp16(
                sess,
                &OnecatGemmFp16Desc {
                    a: self.d_ctrl_mid.as_ptr(),
                    b: ctrl
                        .gain_forget_weight
                        .byte_add(si * gf_stream_bytes)
                        .as_ptr(),
                    bias: std::ptr::null(),
                    c: self.d_ctrl_gf.as_mut_ptr(),
                    m: num_tokens,
                    n: 2 * h,
                    k: gate_rank,
                    alpha: 1.0,
                    beta: 0.0,
                    out_fp32: true,
                    accumulate_fp32: true,
                },
                stream,
            )?;
            ops_ssm::loop_controller_blend_norm(
                &OnecatLoopControllerDesc {
                    dest_fp32: d_s.as_typed_ptr::<f32>(),
                    msg_fp32: m_s.as_typed_ptr::<f32>(),
                    gain_forget_fp32: self.d_ctrl_gf.as_ptr() as *const f32,
                    norm_weight: n_s.as_ptr(),
                    output_fp16: o_s.as_mut_ptr(),
                    num_streams: 1,
                    num_dest_streams: 1,
                    num_norm_streams: 1,
                    num_tokens,
                    hidden_size: h,
                    eps: 1e-6,
                    norm_eps: self.rms_eps,
                },
                stream,
            )?;
        }
        Ok(())
    }

    /// Inkling-2-Mini block Attention-Residual + Loop Transformer backbone
    /// (exact `v1.6.1:loop.py` & `v1.6.1:model.py` parity for both looped and non-looped packs).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_backbone_attn_res_stack(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        gqa_bufs: &DenseGqaBuffers<'_>,
        gqa_dims: DenseGqaDims,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        verify_sconv: Option<&VerifySconvCtx<'_>>,
        cancel: Option<crate::StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<bool> {
        let mut pacer = crate::LayerCancelPacer::new(cancel, num_tokens);
        let stack = self
            .attn_res_stack
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("AttnResStackState missing"))?;
        let ws_ptr = DeviceMutPtr::from_buf(&self.d_workspace);
        let ws_bytes = self.d_workspace.len();
        let softmax_scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let num_layers = self.layers.len();
        let block_size = stack.block_size();
        let norm_vals = stack.weights.normalize_values;
        let h_usize = self.hidden_size as usize;
        let row_f16_bytes = (num_tokens as usize) * h_usize * 2;
        let row_f32_bytes = row_f16_bytes * 2;

        // Build exact layer-visit schedule (`[(layer_idx, pass_idx)]`).
        let mut visits: Vec<(usize, usize)> = Vec::with_capacity(self.num_layer_visits);
        if let Some(ref lc) = self.loop_cfg {
            for i in 0..lc.core_start {
                visits.push((i, 0));
            }
            for p in 0..lc.num_passes {
                for i in lc.core_start..lc.core_end {
                    visits.push((i, p));
                }
            }
            for i in lc.core_end..num_layers {
                visits.push((i, 0));
            }
        } else {
            for i in 0..num_layers {
                visits.push((i, 0));
            }
        }
        let total_visits = visits.len();

        stack.write_block(0, DevicePtr::from_buf(&self.d_residual), num_tokens, stream)?;
        let tau_ptr = self.compute_step_tau(num_tokens, stream)?;

        let mut num_blocks = 0usize;
        let mut has_prev_inputs = false;
        let mut prev_input_count = 1i32;
        let mut prelude_blocks = 0usize;
        let mut bank_len = 0usize;
        let mut prelude_dests_ready = false;
        let mut prelude_dests_count = 1i32;
        let mut pass_messages_batched = false;

        for (visit, &(i, pass_idx)) in visits.iter().enumerate() {
            if pacer.before_layer(visit)? {
                return Ok(false);
            }
            let looped = pass_idx > 0;
            if let Some(ref lc) = self.loop_cfg
                && i == lc.core_start
            {
                if !looped {
                    prelude_blocks = num_blocks;
                    pass_messages_batched = false;
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf(&stack.d_prelude_partial),
                        stack.block_ptr(num_blocks),
                        row_f16_bytes,
                        stream,
                    )?;
                } else {
                    bank_len = num_blocks.saturating_sub(prelude_blocks);
                    for b in 0..bank_len {
                        ops_mem::memcpy_d2d_async(
                            stack.bank_mut_ptr(b),
                            stack.block_ptr(prelude_blocks + 1 + b),
                            row_f16_bytes,
                            stream,
                        )?;
                    }
                    num_blocks = prelude_blocks;
                    ops_mem::memcpy_d2d_async(
                        stack.block_mut_ptr(num_blocks),
                        DevicePtr::from_buf(&stack.d_prelude_partial),
                        row_f16_bytes,
                        stream,
                    )?;
                    if !prelude_dests_ready {
                        let q_ptr = stack.weights.attn_queries[i - 1];
                        let q_cnt = stack.weights.attn_query_counts[i - 1];
                        stack.mix_raw(
                            stack.block_ptr(0),
                            num_blocks,
                            DevicePtr::from_buf(&stack.d_prelude_partial),
                            DevicePtr::null(),
                            q_ptr,
                            q_cnt,
                            DevicePtr::null(),
                            DeviceMutPtr::from_buf(&stack.d_prelude_dests_f32),
                            num_tokens,
                            self.rms_eps,
                            true,
                            stream,
                        )?;
                        prelude_dests_ready = true;
                        prelude_dests_count = q_cnt;
                    }
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf(&stack.d_inputs_f32),
                        DevicePtr::from_buf(&stack.d_prelude_dests_f32),
                        (prelude_dests_count as usize) * row_f32_bytes,
                        stream,
                    )?;
                    has_prev_inputs = true;
                    prev_input_count = prelude_dests_count;

                    // Sub-step 1A: batch all_messages once per loop pass over the immutable bank
                    // when submitted token count fits in the pre-allocated d_pass_messages_f32 cap.
                    let num_core = lc.core_end.saturating_sub(lc.core_start);
                    if super::attn_res::should_batch_pass_messages(
                        stack.pass_messages_max_tokens,
                        num_tokens,
                        num_core,
                        bank_len,
                    ) {
                        let num_bank_stack = bank_len.saturating_sub(1);
                        stack.mix_raw(
                            stack.bank_ptr(0),
                            num_bank_stack,
                            stack.bank_ptr(num_bank_stack),
                            DevicePtr::null(),
                            lc.message_queries,
                            (num_core * 4) as i32,
                            DevicePtr::null(),
                            DeviceMutPtr::from_buf(&stack.d_pass_messages_f32),
                            num_tokens,
                            self.rms_eps,
                            true,
                            stream,
                        )?;
                        pass_messages_batched = true;
                    } else {
                        pass_messages_batched = false;
                    }
                }
            }

            if let Some(ref ds) = self.dspark {
                ds.capture_target_tap(
                    visit as i32,
                    stack.block_ptr(num_blocks),
                    num_tokens,
                    self.hidden_size,
                    stream,
                )?;
            }

            let layer = &self.layers[i];
            let partial_ptr = stack.block_ptr(num_blocks);

            // 1. Prepare normalized FP16 attention inputs `(x_q, x_k, x_v)`.
            let (x_q, x_k, x_v) = if looped && let Some(ref lc) = self.loop_cfg {
                let core_idx = i - lc.core_start;
                let msg_base = if pass_messages_batched {
                    DevicePtr::from_buf_offset(
                        &stack.d_pass_messages_f32,
                        super::attn_res::pass_message_offset_bytes(
                            core_idx,
                            0,
                            num_tokens as usize,
                            h_usize,
                        ),
                    )
                } else {
                    let msg_q = lc.message_queries.byte_add(core_idx * 4 * h_usize * 4);
                    let num_bank_stack = bank_len.saturating_sub(1);
                    stack.mix_raw(
                        stack.bank_ptr(0),
                        num_bank_stack,
                        stack.bank_ptr(num_bank_stack),
                        DevicePtr::null(),
                        msg_q,
                        4,
                        DevicePtr::null(),
                        DeviceMutPtr::from_buf(&stack.d_messages_f32),
                        num_tokens,
                        self.rms_eps,
                        true,
                        stream,
                    )?;
                    DevicePtr::from_buf(&stack.d_messages_f32)
                };
                let (norm_ptr, norm_cnt) = match &layer.mixer {
                    LayerMixer::RelAttn(rel) => rel.stacked_norm_ptr(),
                    _ => (layer.input_layernorm, 1),
                };
                self.run_loop_controller_blend(
                    sess,
                    &lc.controllers[core_idx],
                    lc.gate_rank,
                    0,
                    3,
                    DevicePtr::from_buf(&stack.d_inputs_f32),
                    prev_input_count,
                    msg_base,
                    norm_ptr,
                    norm_cnt,
                    DeviceMutPtr::from_buf(&stack.d_inputs_fp16),
                    num_tokens,
                    stream,
                )?;
                (
                    DevicePtr::from_buf_offset(&stack.d_inputs_fp16, 0),
                    DevicePtr::from_buf_offset(&stack.d_inputs_fp16, row_f16_bytes),
                    DevicePtr::from_buf_offset(&stack.d_inputs_fp16, 2 * row_f16_bytes),
                )
            } else if !has_prev_inputs {
                match &layer.mixer {
                    LayerMixer::RelAttn(rel) if rel.has_separate_qkv_norms => {
                        for (j, nw) in [rel.q_norm_in, rel.k_norm_in, rel.v_norm_in]
                            .into_iter()
                            .enumerate()
                        {
                            ops_norm::rms_norm_fp16(
                                &OnecatRmsNormDesc {
                                    input: partial_ptr.as_ptr(),
                                    weight: nw.as_ptr(),
                                    output: DeviceMutPtr::from_buf_offset(
                                        &stack.d_inputs_fp16,
                                        j * row_f16_bytes,
                                    )
                                    .as_mut_ptr(),
                                    num_tokens,
                                    hidden_size: self.hidden_size,
                                    eps: self.rms_eps,
                                    gemma_style: self.gemma_rms_norm,
                                    ..Default::default()
                                },
                                stream,
                            )?;
                        }
                        (
                            DevicePtr::from_buf_offset(&stack.d_inputs_fp16, 0),
                            DevicePtr::from_buf_offset(&stack.d_inputs_fp16, row_f16_bytes),
                            DevicePtr::from_buf_offset(&stack.d_inputs_fp16, 2 * row_f16_bytes),
                        )
                    }
                    _ => {
                        ops_norm::rms_norm_fp16(
                            &OnecatRmsNormDesc {
                                input: partial_ptr.as_ptr(),
                                weight: layer.input_layernorm.as_ptr(),
                                output: stack.d_inputs_fp16.as_mut_ptr(),
                                num_tokens,
                                hidden_size: self.hidden_size,
                                eps: self.rms_eps,
                                gemma_style: self.gemma_rms_norm,
                                ..Default::default()
                            },
                            stream,
                        )?;
                        let x0 = DevicePtr::from_buf(&stack.d_inputs_fp16);
                        (x0, x0, x0)
                    }
                }
            } else if prev_input_count == 3 {
                (
                    DevicePtr::from_buf_offset(&stack.d_inputs_fp16, 0),
                    DevicePtr::from_buf_offset(&stack.d_inputs_fp16, row_f16_bytes),
                    DevicePtr::from_buf_offset(&stack.d_inputs_fp16, 2 * row_f16_bytes),
                )
            } else {
                let x0 = DevicePtr::from_buf(&stack.d_inputs_fp16);
                (x0, x0, x0)
            };

            // 2. Attention + TP AllReduce + `attn_sconv` -> `stack.d_attn_out_fp16`.
            let attn_sconv_opt = match &layer.mixer {
                LayerMixer::RelAttn(rel) => {
                    self.forward_rel_attn_from_normed(
                        sess,
                        rel,
                        pass_idx,
                        x_q,
                        x_k,
                        x_v,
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
                    self.all_reduce_hidden_in_place(comm, num_tokens, self.tp_size > 1, stream)?;
                    rel.attn_sconv.as_ref()
                }
                LayerMixer::Gqa(gqa) => {
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf(&self.d_hidden),
                        x_q,
                        row_f16_bytes,
                        stream,
                    )?;
                    forward_dense_gqa_attn(
                        sess,
                        Default::default(),
                        gqa_bufs,
                        gqa_dims,
                        &gqa.qkv,
                        gqa.q_norm_w,
                        gqa.k_norm_w,
                        &gqa.o_proj,
                        gqa.o_bias,
                        gqa.kv_layer_idx,
                        num_seqs,
                        num_tokens,
                        max_q_len,
                        max_kv_len,
                        max_blocks_per_seq,
                        softmax_scale,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    )?;
                    self.all_reduce_hidden_in_place(comm, num_tokens, self.tp_size > 1, stream)?;
                    gqa.attn_sconv.as_ref()
                }
                LayerMixer::SConv(sc) => {
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf(&self.d_hidden),
                        x_q,
                        row_f16_bytes,
                        stream,
                    )?;
                    let needs_ar = self.forward_sconv_mixer(
                        sess,
                        sc,
                        num_seqs,
                        num_tokens,
                        ws_ptr,
                        ws_bytes,
                        verify_sconv,
                        stream,
                    )?;
                    self.all_reduce_hidden_in_place(comm, num_tokens, needs_ar, stream)?;
                    None
                }
            };
            if let Some(attn_sc) = attn_sconv_opt {
                self.run_sconv_op_ext(
                    sess,
                    attn_sc,
                    pass_idx,
                    DevicePtr::from_buf(&self.d_hidden),
                    DevicePtr::null(),
                    DevicePtr::null(),
                    DevicePtr::null(),
                    DeviceMutPtr::from_buf(&stack.d_attn_out_fp16),
                    num_seqs,
                    num_tokens,
                    ws_ptr,
                    ws_bytes,
                    verify_sconv,
                    stream,
                )?;
            } else {
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf(&stack.d_attn_out_fp16),
                    DevicePtr::from_buf(&self.d_hidden),
                    row_f16_bytes,
                    stream,
                )?;
            }

            // 3. MLP AttnRes mix (+ optional loop MLP controller blend) -> `self.d_hidden` FP16.
            let first = i.is_multiple_of(block_size);
            let num_stack_mlp = num_blocks + usize::from(first);
            let (last_mlp, addend_mlp) = if first {
                (
                    DevicePtr::from_buf(&stack.d_attn_out_fp16),
                    DevicePtr::null(),
                )
            } else {
                (partial_ptr, DevicePtr::from_buf(&stack.d_attn_out_fp16))
            };
            if looped && let Some(ref lc) = self.loop_cfg {
                stack.mix_raw(
                    stack.block_ptr(0),
                    num_stack_mlp,
                    last_mlp,
                    addend_mlp,
                    stack.weights.mlp_queries[i],
                    1,
                    DevicePtr::null(),
                    DeviceMutPtr::from_buf(&stack.d_mlp_in_f32),
                    num_tokens,
                    self.rms_eps,
                    norm_vals,
                    stream,
                )?;
                let core_idx = i - lc.core_start;
                let mlp_msg_ptr = if pass_messages_batched {
                    DevicePtr::from_buf_offset(
                        &stack.d_pass_messages_f32,
                        super::attn_res::pass_message_offset_bytes(
                            core_idx,
                            3,
                            num_tokens as usize,
                            h_usize,
                        ),
                    )
                } else {
                    DevicePtr::from_buf_offset(&stack.d_messages_f32, 3 * row_f32_bytes)
                };
                self.run_loop_controller_blend(
                    sess,
                    &lc.controllers[core_idx],
                    lc.gate_rank,
                    3,
                    1,
                    DevicePtr::from_buf(&stack.d_mlp_in_f32),
                    1,
                    mlp_msg_ptr,
                    layer.post_attention_layernorm,
                    1,
                    DeviceMutPtr::from_buf(&self.d_hidden),
                    num_tokens,
                    stream,
                )?;
            } else {
                stack.mix_raw(
                    stack.block_ptr(0),
                    num_stack_mlp,
                    last_mlp,
                    addend_mlp,
                    stack.weights.mlp_queries[i],
                    1,
                    layer.post_attention_layernorm,
                    DeviceMutPtr::from_buf(&self.d_hidden),
                    num_tokens,
                    self.rms_eps,
                    norm_vals,
                    stream,
                )?;
            }

            // 4. MLP + TP AllReduce + `mlp_sconv` fused residual/addend -> `stack[num_blocks]`.
            self.run_layer_mlp(sess, i, num_tokens, ws_ptr, ws_bytes, stream)?;
            self.all_reduce_hidden_in_place(comm, num_tokens, self.tp_size > 1, stream)?;
            let residual_ptr = if first {
                DevicePtr::null()
            } else {
                partial_ptr
            };
            if first {
                num_blocks += 1;
            }
            let dst_block = stack.block_mut_ptr(num_blocks);
            if let Some(ref mlp_sc) = layer.mlp_sconv {
                self.run_sconv_op_ext(
                    sess,
                    mlp_sc,
                    pass_idx,
                    DevicePtr::from_buf(&self.d_hidden),
                    DevicePtr::null(),
                    residual_ptr,
                    DevicePtr::from_buf(&stack.d_attn_out_fp16),
                    dst_block,
                    num_seqs,
                    num_tokens,
                    ws_ptr,
                    ws_bytes,
                    verify_sconv,
                    stream,
                )?;
            } else {
                let numel = (num_tokens as i64) * (self.hidden_size as i64);
                ops_norm::add_fp16(
                    DevicePtr::from_buf(&self.d_hidden),
                    DevicePtr::from_buf(&stack.d_attn_out_fp16),
                    DeviceMutPtr::from_buf(&self.d_blend_tmp),
                    numel,
                    stream,
                )?;
                if !residual_ptr.is_null() {
                    ops_norm::add_fp16(
                        residual_ptr,
                        DevicePtr::from_buf(&self.d_blend_tmp),
                        dst_block,
                        numel,
                        stream,
                    )?;
                } else {
                    ops_mem::memcpy_d2d_async(
                        dst_block,
                        DevicePtr::from_buf(&self.d_blend_tmp),
                        row_f16_bytes,
                        stream,
                    )?;
                }
            }

            // 5. Prepare next visit's AttnRes inputs (or final-norm output on last visit).
            if visit + 1 == total_visits {
                stack.mix_raw(
                    stack.block_ptr(0),
                    num_blocks,
                    stack.block_ptr(num_blocks),
                    DevicePtr::null(),
                    stack.weights.output_query,
                    1,
                    self.final_norm,
                    DeviceMutPtr::from_buf(&self.d_hidden),
                    num_tokens,
                    self.rms_eps,
                    norm_vals,
                    stream,
                )?;
            } else {
                let (next_i, next_pass) = visits[visit + 1];
                let is_loop_reentry = self
                    .loop_cfg
                    .as_ref()
                    .is_some_and(|lc| next_i == lc.core_start && next_pass > 0);
                if is_loop_reentry {
                    has_prev_inputs = false;
                } else {
                    let next_q = stack.weights.attn_queries[next_i - 1];
                    let next_q_cnt = stack.weights.attn_query_counts[next_i - 1];
                    if next_pass > 0 {
                        stack.mix_raw(
                            stack.block_ptr(0),
                            num_blocks,
                            stack.block_ptr(num_blocks),
                            DevicePtr::null(),
                            next_q,
                            next_q_cnt,
                            DevicePtr::null(),
                            DeviceMutPtr::from_buf(&stack.d_inputs_f32),
                            num_tokens,
                            self.rms_eps,
                            norm_vals,
                            stream,
                        )?;
                    } else {
                        let (next_norm, _) = match &self.layers[next_i].mixer {
                            LayerMixer::RelAttn(rel) => rel.stacked_norm_ptr(),
                            _ => (self.layers[next_i].input_layernorm, 1),
                        };
                        stack.mix_raw(
                            stack.block_ptr(0),
                            num_blocks,
                            stack.block_ptr(num_blocks),
                            DevicePtr::null(),
                            next_q,
                            next_q_cnt,
                            next_norm,
                            DeviceMutPtr::from_buf(&stack.d_inputs_fp16),
                            num_tokens,
                            self.rms_eps,
                            norm_vals,
                            stream,
                        )?;
                    }
                    has_prev_inputs = true;
                    prev_input_count = next_q_cnt;
                }
            }
            pacer.after_layer(visit, stream)?;
        }
        if pacer.check_before_head(total_visits) {
            return Ok(false);
        }

        if let Some(ref ds) = self.dspark {
            ds.capture_target_tap(
                total_visits as i32,
                DevicePtr::from_buf(&self.d_hidden),
                num_tokens,
                self.hidden_size,
                stream,
            )?;
            ds.capture_target_tap(
                -1,
                DevicePtr::from_buf(&self.d_hidden),
                num_tokens,
                self.hidden_size,
                stream,
            )?;
        }
        Ok(true)
    }
}
