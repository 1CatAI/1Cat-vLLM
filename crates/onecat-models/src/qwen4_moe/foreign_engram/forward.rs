// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Foreign Engram layer forward (decode rows, project, gate, dilated conv).

use anyhow::Result;
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::mhc as ops_mhc;
use onecat_ops::norm_hc as ops_hc;
use onecat_ops::{
    DeviceMutPtr, DevicePtr, OnecatGemmInt8Qpn8Desc, OnecatNgramDilatedConvDesc,
    OnecatNgramGateDesc, OnecatStream, Session,
};

use super::super::linear::linear_forward_fast;
use super::super::shared::Qwen4ExecView;
use super::state::{ForeignEngramLayerWeights, ForeignEngramProj, ForeignEngramScratch};
use crate::deepseek_v41::types::DSV41_ENGRAM_HEADS;

impl Qwen4ExecView<'_> {
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen4_moe) fn run_foreign_engram_layer(
        &self,
        sess: &Session,
        fe_scratch: &ForeignEngramScratch,
        channel_pos: usize,
        layer: &ForeignEngramLayerWeights,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        state_slots_ptr: DevicePtr,
        out_state_slots: DevicePtr,
        query_start_loc_ptr: DevicePtr,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let ch_scratch = &fe_scratch.channels[channel_pos];
        let was_async = ch_scratch.pending_async_wait.replace(false);
        if was_async {
            ops_mem::stream_wait_event(stream, &ch_scratch.h2d_done)?;
        }

        // 1. Decode 24 x 264B DeepSeek rows -> [num_tokens, 6144] FP16 on V100 SM70!
        let num_rows = num_tokens * (DSV41_ENGRAM_HEADS as i32);
        ops_mhc::ngram_embed_decode_rows_fp16(
            DevicePtr::from_buf(&ch_scratch.d_raw),
            DeviceMutPtr::from_buf(&fe_scratch.d_emb),
            num_rows,
            layer.row_bias,
            stream,
        )?;
        if was_async {
            ch_scratch.d_raw_safe.record(stream)?;
        }

        // 2. FP16/QPN8 projections: [M, 6144] -> key [M, 8192] & value [M, 2048]
        //    Supports both FullRank (v1) and direct unfolded Factorized r=256 (v2, 10.8x lower HBM traffic).
        match &layer.proj {
            ForeignEngramProj::FullRank {
                key_proj,
                value_proj,
                m8_kv_proj,
                m8_kv_ns,
                ..
            } => {
                let mut kv_fused = false;
                if self.allow_m8_decode_proj(max_q_len)
                    && num_tokens <= 32
                    && let Some(pw) = m8_kv_proj
                {
                    let outs_arr = [
                        DeviceMutPtr::from_buf(&self.scratch.d_hc_gate_logits),
                        DeviceMutPtr::from_buf(&self.scratch.d_hidden),
                    ];
                    ops_linear::gemm_int8_qpn8_sm70(
                        &OnecatGemmInt8Qpn8Desc {
                            a: fe_scratch.d_emb.as_ptr(),
                            codes: pw.codes.as_ptr(),
                            scales_f16: pw.scales_f16.as_ptr(),
                            outputs: DeviceMutPtr::slice_as_raw_ptrs(&outs_arr),
                            n_list: m8_kv_ns.as_ptr(),
                            num_outs: m8_kv_ns.len() as i32,
                            m: num_tokens,
                            k: pw.k,
                            alpha: 1.0,
                            ..Default::default()
                        },
                        stream,
                    )?;
                    kv_fused = true;
                }
                if !kv_fused {
                    linear_forward_fast(
                        key_proj,
                        sess,
                        DevicePtr::from_buf(&fe_scratch.d_emb),
                        DeviceMutPtr::from_buf(&self.scratch.d_hc_gate_logits),
                        num_tokens,
                        1.0,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    )?;
                    linear_forward_fast(
                        value_proj,
                        sess,
                        DevicePtr::from_buf(&fe_scratch.d_emb),
                        DeviceMutPtr::from_buf(&self.scratch.d_hidden),
                        num_tokens,
                        1.0,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    )?;
                }
            }
            ForeignEngramProj::Factorized {
                key_down,
                key_up,
                val_down,
                val_up,
                m8_down,
                m8_down_ns,
                m8_key_up,
                m8_key_up_ns,
                m8_val_up,
                m8_val_up_ns,
                ..
            } => {
                let use_m8 = self.allow_m8_decode_proj(max_q_len) && num_tokens <= 32;
                if use_m8 && let Some(pw) = m8_down {
                    let outs_arr = [
                        DeviceMutPtr::from_buf(&fe_scratch.d_bottleneck_k),
                        DeviceMutPtr::from_buf(&fe_scratch.d_bottleneck_v),
                    ];
                    ops_linear::gemm_int8_qpn8_sm70(
                        &OnecatGemmInt8Qpn8Desc {
                            a: fe_scratch.d_emb.as_ptr(),
                            codes: pw.codes.as_ptr(),
                            scales_f16: pw.scales_f16.as_ptr(),
                            outputs: DeviceMutPtr::slice_as_raw_ptrs(&outs_arr),
                            n_list: m8_down_ns.as_ptr(),
                            num_outs: m8_down_ns.len() as i32,
                            m: num_tokens,
                            k: pw.k,
                            alpha: 1.0,
                            ..Default::default()
                        },
                        stream,
                    )?;
                } else {
                    linear_forward_fast(
                        key_down,
                        sess,
                        DevicePtr::from_buf(&fe_scratch.d_emb),
                        DeviceMutPtr::from_buf(&fe_scratch.d_bottleneck_k),
                        num_tokens,
                        1.0,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    )?;
                    linear_forward_fast(
                        val_down,
                        sess,
                        DevicePtr::from_buf(&fe_scratch.d_emb),
                        DeviceMutPtr::from_buf(&fe_scratch.d_bottleneck_v),
                        num_tokens,
                        1.0,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    )?;
                }

                if use_m8 && let Some(pw) = m8_key_up {
                    let outs_arr = [DeviceMutPtr::from_buf(&self.scratch.d_hc_gate_logits)];
                    ops_linear::gemm_int8_qpn8_sm70(
                        &OnecatGemmInt8Qpn8Desc {
                            a: fe_scratch.d_bottleneck_k.as_ptr(),
                            codes: pw.codes.as_ptr(),
                            scales_f16: pw.scales_f16.as_ptr(),
                            outputs: DeviceMutPtr::slice_as_raw_ptrs(&outs_arr),
                            n_list: m8_key_up_ns.as_ptr(),
                            num_outs: 1,
                            m: num_tokens,
                            k: pw.k,
                            alpha: 1.0,
                            ..Default::default()
                        },
                        stream,
                    )?;
                } else {
                    linear_forward_fast(
                        key_up,
                        sess,
                        DevicePtr::from_buf(&fe_scratch.d_bottleneck_k),
                        DeviceMutPtr::from_buf(&self.scratch.d_hc_gate_logits),
                        num_tokens,
                        1.0,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    )?;
                }

                if use_m8 && let Some(pw) = m8_val_up {
                    let outs_arr = [DeviceMutPtr::from_buf(&self.scratch.d_hidden)];
                    ops_linear::gemm_int8_qpn8_sm70(
                        &OnecatGemmInt8Qpn8Desc {
                            a: fe_scratch.d_bottleneck_v.as_ptr(),
                            codes: pw.codes.as_ptr(),
                            scales_f16: pw.scales_f16.as_ptr(),
                            outputs: DeviceMutPtr::slice_as_raw_ptrs(&outs_arr),
                            n_list: m8_val_up_ns.as_ptr(),
                            num_outs: 1,
                            m: num_tokens,
                            k: pw.k,
                            alpha: 1.0,
                            ..Default::default()
                        },
                        stream,
                    )?;
                } else {
                    linear_forward_fast(
                        val_up,
                        sess,
                        DevicePtr::from_buf(&fe_scratch.d_bottleneck_v),
                        DeviceMutPtr::from_buf(&self.scratch.d_hidden),
                        num_tokens,
                        1.0,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    )?;
                }
            }
        }

        // 3. Existing fused Qwen4 SM70 4-stream gate + dilated causal Conv1D (d=3, k=4) -> d_hyper!
        ops_hc::ngram_embed_gate_norm_fp16(
            &OnecatNgramGateDesc {
                key: self.scratch.d_hc_gate_logits.as_ptr(),
                query: self.scratch.d_hyper.as_ptr(),
                value: self.scratch.d_hidden.as_ptr(),
                norm_key_w: layer.norm_key.as_ptr(),
                norm_query_w: layer.norm_query.as_ptr(),
                norm_conv_w: layer.norm_conv.as_ptr(),
                out_gated: fe_scratch.d_gated_val.as_mut_ptr(),
                out_normalized: self.scratch.d_hc_normed.as_mut_ptr(),
                num_tokens,
                hc_count: self.shared.hc_count,
                hidden_size: self.shared.hidden_size,
                eps: self.shared.rms_eps,
                ..Default::default()
            },
            stream,
        )?;
        ops_hc::ngram_embed_dilated_conv_add_fp16(
            &OnecatNgramDilatedConvDesc {
                conv_in: self.scratch.d_hc_normed.as_ptr(),
                gated_value: fe_scratch.d_gated_val.as_ptr(),
                conv_weight: layer.conv_weight.as_ptr(),
                conv_state: layer.conv_state.as_mut_ptr(),
                state_slots: state_slots_ptr.as_typed_ptr::<i32>(),
                out_state_slots: out_state_slots.as_typed_ptr::<i32>(),
                query_start_loc: query_start_loc_ptr.as_typed_ptr::<i32>(),
                hyper_inout: self.scratch.d_hyper.as_mut_ptr(),
                num_seqs,
                num_tokens,
                channels: self.shared.hyper_dim,
            },
            stream,
        )?;
        Ok(())
    }
}
