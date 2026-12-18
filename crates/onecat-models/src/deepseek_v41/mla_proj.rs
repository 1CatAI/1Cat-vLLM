// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 Parallel Q/KV & Grouped `wo_a` Projections (Volta 80-SM Overlap).

use anyhow::Result;
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    DeviceMutPtr, DevicePtr, OnecatDenseLinearExDesc, OnecatDtype, OnecatGemmFp8Desc,
    OnecatQuantLayout, OnecatRmsNormDesc, OnecatSliceCopyDesc, OnecatStream, Session,
};

use crate::LinearWeight;

use super::DeepseekV41Rank;
use super::types::{DSV41_RMS_EPS, is_qpn8_direct, linear_forward_fast};

impl DeepseekV41Rank {
    /// Runs `wq_a -> q_norm -> wq_b` and `wkv` for both target MLA and DSpark5 layers.
    /// When `wq_a` and `wkv` are both FP8-QPN8 with matching `block_n/block_k` and `M <= 512`,
    /// executes them as ONE fused Multi-Weight/Multi-Out SM70 HMMA884 kernel (zero `shared_stream`
    /// fork/join events, 2x activation reuse, full 128-CTA V100 occupancy!).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_mla_qkv_proj(
        &self,
        sess: &Session,
        wq_a: &LinearWeight,
        q_norm: DevicePtr,
        wq_b: &LinearWeight,
        idx_wq_b: Option<&LinearWeight>,
        wkv: &LinearWeight,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        let ws_ptr = DeviceMutPtr::from_buf(&self.d_workspace);
        let ws_bytes = self.d_workspace.len();

        let fused_q_kv = match (wq_a, wkv) {
            (
                LinearWeight::Fp8 {
                    codes: qc,
                    scales: qs,
                    layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
                    block_n: qbn,
                    block_k: qbk,
                    n: qn,
                    k: qk,
                },
                LinearWeight::Fp8 {
                    codes: kvc,
                    scales: kvs,
                    layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
                    block_n: kvbn,
                    block_k: kvbk,
                    n: kvn,
                    k: kvk,
                },
            ) if num_tokens <= 512
                && qk == kvk
                && (*qk % 128) == 0
                && qbn == kvbn
                && qbk == kvbk
                && (*qbn % 32) == 0
                && (*qbk % 16) == 0
                && (*qn % 32) == 0
                && (*kvn % 32) == 0 =>
            {
                let w_codes = [qc.as_ptr(), kvc.as_ptr()];
                let w_scales = [qs.as_ptr(), kvs.as_ptr()];
                let w_n = [*qn, *kvn];
                let outputs = [self.d_q_latent.as_mut_ptr(), self.d_kv_latent.as_mut_ptr()];
                ops_linear::dense_linear_ex(
                    sess,
                    &OnecatDenseLinearExDesc {
                        a_fp16: self.d_block_in.as_ptr(),
                        w_codes: w_codes.as_ptr(),
                        w_scales: w_scales.as_ptr(),
                        outputs: outputs.as_ptr(),
                        w_n_list: w_n.as_ptr(),
                        out_n_list: w_n.as_ptr(),
                        workspace: ws_ptr.as_mut_ptr(),
                        workspace_bytes: ws_bytes,
                        num_weights: 2,
                        num_outs: 2,
                        m: num_tokens,
                        k: *qk,
                        block_n: *qbn,
                        block_k: *qbk,
                        weight_dtype: OnecatDtype::ONECAT_DTYPE_FP8_E4M3,
                        layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
                        ..Default::default()
                    },
                    stream,
                )?;
                true
            }
            _ => false,
        };

        let parallel_kv = !fused_q_kv
            && is_qpn8_direct(wkv, num_tokens)
            && is_qpn8_direct(wq_a, num_tokens)
            && is_qpn8_direct(wq_b, num_tokens);

        if parallel_kv {
            ops_mem::event_record(&self.ev_shared_start, stream)?;
            ops_mem::stream_wait_event(self.shared_stream.raw(), &self.ev_shared_start)?;
            linear_forward_fast(
                wkv,
                sess,
                DevicePtr::from_buf(&self.d_block_in),
                DeviceMutPtr::from_buf(&self.d_kv_latent),
                num_tokens,
                DeviceMutPtr::from_buf(&self.d_shared_workspace),
                self.d_shared_workspace.len(),
                self.shared_stream.raw(),
            )?;
            ops_mem::event_record(&self.ev_shared_done, self.shared_stream.raw())?;
        }

        if !fused_q_kv {
            linear_forward_fast(
                wq_a,
                sess,
                DevicePtr::from_buf(&self.d_block_in),
                DeviceMutPtr::from_buf(&self.d_q_latent),
                num_tokens,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
        }
        ops_norm::rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: self.d_q_latent.as_ptr(),
                weight: q_norm.as_ptr(),
                output: self.d_q_latent.as_mut_ptr(),
                num_tokens,
                hidden_size: self.q_lora_rank,
                eps: DSV41_RMS_EPS,
                gemma_style: false,
                ..Default::default()
            },
            stream,
        )?;
        let fused_wq_b_idx = match (wq_b, idx_wq_b) {
            (
                LinearWeight::Fp8 {
                    codes: qc,
                    scales: qs,
                    layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
                    block_n: qbn,
                    block_k: qbk,
                    n: qn,
                    k: qk,
                },
                Some(LinearWeight::Fp8 {
                    codes: ic,
                    scales: isc,
                    layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
                    block_n: ibn,
                    block_k: ibk,
                    n: in_,
                    k: ik,
                }),
            ) if num_tokens <= 512
                && qk == ik
                && (*qk % 128) == 0
                && qbn == ibn
                && qbk == ibk
                && (*qbn % 32) == 0
                && (*qbk % 16) == 0
                && (*qn % 32) == 0
                && (*in_ % 32) == 0 =>
            {
                let w_codes = [qc.as_ptr(), ic.as_ptr()];
                let w_scales = [qs.as_ptr(), isc.as_ptr()];
                let w_n = [*qn, *in_];
                let outputs = [self.d_q_full.as_mut_ptr(), self.d_idx_q.as_mut_ptr()];
                ops_linear::dense_linear_ex(
                    sess,
                    &OnecatDenseLinearExDesc {
                        a_fp16: self.d_q_latent.as_ptr(),
                        w_codes: w_codes.as_ptr(),
                        w_scales: w_scales.as_ptr(),
                        outputs: outputs.as_ptr(),
                        w_n_list: w_n.as_ptr(),
                        out_n_list: w_n.as_ptr(),
                        workspace: ws_ptr.as_mut_ptr(),
                        workspace_bytes: ws_bytes,
                        num_weights: 2,
                        num_outs: 2,
                        m: num_tokens,
                        k: *qk,
                        block_n: *qbn,
                        block_k: *qbk,
                        weight_dtype: OnecatDtype::ONECAT_DTYPE_FP8_E4M3,
                        layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
                        ..Default::default()
                    },
                    stream,
                )?;
                true
            }
            _ => false,
        };
        if !fused_wq_b_idx {
            linear_forward_fast(
                wq_b,
                sess,
                DevicePtr::from_buf(&self.d_q_latent),
                DeviceMutPtr::from_buf(&self.d_q_full),
                num_tokens,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
        }

        if parallel_kv {
            ops_mem::stream_wait_event(stream, &self.ev_shared_done)?;
        } else if !fused_q_kv {
            linear_forward_fast(
                wkv,
                sess,
                DevicePtr::from_buf(&self.d_block_in),
                DeviceMutPtr::from_buf(&self.d_kv_latent),
                num_tokens,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
        }
        Ok(fused_wq_b_idx)
    }

    /// Runs grouped low-rank output projection `wo_a`.
    /// On standard TP4 geometry (`local_o_groups == 2`, `local_q_heads == 16`), attention writes
    /// `d_attn_out` in 2-group-major `[2, T, 8, 512]` layout (zero input slice copy!). When
    /// `wo_a` uses direct SM70 QPN8 (`M <= 64`), runs Group 0 (`stream`) and Group 1
    /// (`shared_stream`) concurrently across Volta's 80 SMs inside CUDA Graphs.
    pub(super) fn run_grouped_wo_a(
        &self,
        sess: &Session,
        wo_a: &LinearWeight,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let ws_ptr = DeviceMutPtr::from_buf(&self.d_workspace);
        let ws_bytes = self.d_workspace.len();
        if self.local_o_groups <= 1 {
            return linear_forward_fast(
                wo_a,
                sess,
                DevicePtr::from_buf(&self.d_attn_out),
                DeviceMutPtr::from_buf(&self.d_o_mid),
                num_tokens,
                ws_ptr,
                ws_bytes,
                stream,
            );
        }

        let g_out = self.o_lora_rank;
        let g_in = self.wo_a_in_dim;
        let full_in_cols = self.local_q_heads * self.head_dim;
        let full_out_cols = self.wo_a_out_dim;

        let slice_group_weight = |g: usize| -> Result<LinearWeight> {
            Ok(match *wo_a {
                LinearWeight::Fp8 {
                    codes,
                    scales,
                    layout,
                    block_n,
                    block_k,
                    k,
                    ..
                } => {
                    let row_byte_off = g * (g_out as usize) * (k as usize);
                    let scale_row_off =
                        g * ((g_out / block_n) as usize) * ((k / block_k) as usize) * 4;
                    LinearWeight::Fp8 {
                        codes: codes.byte_add(row_byte_off),
                        scales: scales.byte_add(scale_row_off),
                        layout,
                        block_n,
                        block_k,
                        n: g_out,
                        k,
                    }
                }
                LinearWeight::Fp16 { weight, k, .. } => {
                    let row_byte_off = g * (g_out as usize) * (k as usize) * 2;
                    LinearWeight::Fp16 {
                        weight: weight.byte_add(row_byte_off),
                        n: g_out,
                        k,
                    }
                }
                LinearWeight::Bf16 { weight, k, .. } => {
                    let row_byte_off = g * (g_out as usize) * (k as usize) * 2;
                    LinearWeight::Bf16 {
                        weight: weight.byte_add(row_byte_off),
                        n: g_out,
                        k,
                    }
                }
                // Raw GGML rows: group g starts g * g_out rows in.
                LinearWeight::GgufNative {
                    weight,
                    ggml_type,
                    k,
                    ..
                } => {
                    let row_bytes = onecat_weights::SourceDtype::from_ggml_id(ggml_type as u32)
                        .ok_or_else(|| anyhow::anyhow!("wo_a: unknown GGML type {ggml_type:?}"))?
                        .row_bytes(k as usize)?;
                    LinearWeight::GgufNative {
                        weight: weight.byte_add(g * (g_out as usize) * row_bytes),
                        ggml_type,
                        n: g_out,
                        k,
                    }
                }
                LinearWeight::Nvfp4 { .. } | LinearWeight::Wna16 { .. } => *wo_a,
            })
        };

        if (1..=48).contains(&num_tokens)
            && self.local_o_groups == 2
            && self.local_q_heads == 16
            && (g_out & 31) == 0
            && let LinearWeight::Fp8 {
                codes,
                scales,
                layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
                block_n,
                block_k,
                k,
                ..
            } = *wo_a
            && k == g_in
            && (k % 128) == 0
            && block_n > 0
            && (block_n % 32) == 0
            && (g_out % block_n) == 0
            && block_k > 0
            && (block_k % 16) == 0
        {
            let desc = OnecatGemmFp8Desc {
                input: self.d_attn_out.as_ptr(),
                weight_codes: codes.as_ptr(),
                weight_scales: scales.as_ptr(),
                bias: std::ptr::null(),
                output: self.d_o_mid.as_mut_ptr(),
                workspace: std::ptr::null_mut(),
                workspace_bytes: 0,
                m: num_tokens,
                n: full_out_cols,
                k,
                block_n,
                block_k,
                layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
            };
            return ops_linear::gemm_fp8_grouped2_sm70(sess, &desc, stream);
        }

        let parallel_groups = self.local_o_groups == 2 && is_qpn8_direct(wo_a, num_tokens);

        if num_tokens > 1
            && self.local_o_groups == 2
            && self.local_q_heads == 16
            && (g_out & 7) == 0
        {
            let in_group_bytes = (num_tokens as usize) * (g_in as usize) * 2;
            let out_group_bytes = (num_tokens as usize) * (g_out as usize) * 2;
            let w0 = slice_group_weight(0)?;
            let w1 = slice_group_weight(1)?;
            if parallel_groups {
                ops_mem::event_record(&self.ev_shared_start, stream)?;
                ops_mem::stream_wait_event(self.shared_stream.raw(), &self.ev_shared_start)?;
                linear_forward_fast(
                    &w1,
                    sess,
                    DevicePtr::from_buf_offset(&self.d_attn_out, in_group_bytes),
                    DeviceMutPtr::from_buf_offset(&self.d_q_full, out_group_bytes),
                    num_tokens,
                    DeviceMutPtr::from_buf(&self.d_shared_workspace),
                    self.d_shared_workspace.len(),
                    self.shared_stream.raw(),
                )?;
                ops_mem::event_record(&self.ev_shared_done, self.shared_stream.raw())?;
                linear_forward_fast(
                    &w0,
                    sess,
                    DevicePtr::from_buf(&self.d_attn_out),
                    DeviceMutPtr::from_buf(&self.d_q_full),
                    num_tokens,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
                ops_mem::stream_wait_event(stream, &self.ev_shared_done)?;
            } else {
                for (g, gw) in [(0usize, w0), (1usize, w1)] {
                    linear_forward_fast(
                        &gw,
                        sess,
                        DevicePtr::from_buf_offset(&self.d_attn_out, g * in_group_bytes),
                        DeviceMutPtr::from_buf_offset(&self.d_q_full, g * out_group_bytes),
                        num_tokens,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    )?;
                }
            }
            ops_tensor::tensor_concat2_fp16(
                DevicePtr::from_buf(&self.d_q_full),
                DevicePtr::from_buf_offset(&self.d_q_full, out_group_bytes),
                DeviceMutPtr::from_buf(&self.d_o_mid),
                num_tokens,
                g_out,
                stream,
            )?;
            return Ok(());
        }

        if num_tokens == 1 && parallel_groups {
            let w0 = slice_group_weight(0)?;
            let w1 = slice_group_weight(1)?;
            ops_mem::event_record(&self.ev_shared_start, stream)?;
            ops_mem::stream_wait_event(self.shared_stream.raw(), &self.ev_shared_start)?;
            linear_forward_fast(
                &w1,
                sess,
                DevicePtr::from_buf_offset(&self.d_attn_out, (g_in as usize) * 2),
                DeviceMutPtr::from_buf_offset(&self.d_o_mid, (g_out as usize) * 2),
                1,
                DeviceMutPtr::from_buf(&self.d_shared_workspace),
                self.d_shared_workspace.len(),
                self.shared_stream.raw(),
            )?;
            ops_mem::event_record(&self.ev_shared_done, self.shared_stream.raw())?;
            linear_forward_fast(
                &w0,
                sess,
                DevicePtr::from_buf(&self.d_attn_out),
                DeviceMutPtr::from_buf(&self.d_o_mid),
                1,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
            ops_mem::stream_wait_event(stream, &self.ev_shared_done)?;
            return Ok(());
        }

        for g in 0..(self.local_o_groups as usize) {
            let group_weight = slice_group_weight(g)?;
            if num_tokens == 1 {
                let in_ptr = DevicePtr::from_buf_offset(&self.d_attn_out, g * (g_in as usize) * 2);
                let out_ptr =
                    DeviceMutPtr::from_buf_offset(&self.d_o_mid, g * (g_out as usize) * 2);
                linear_forward_fast(
                    &group_weight,
                    sess,
                    in_ptr,
                    out_ptr,
                    1,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
            } else {
                // Reuse dead post-attention scratch buffers `d_q_full` (8192>=4096) & `d_q_latent` (1280>=1024).
                ops_tensor::tensor_slice_copy_fp16(
                    &OnecatSliceCopyDesc {
                        src: self.d_attn_out.as_ptr(),
                        dst: self.d_q_full.as_mut_ptr(),
                        num_rows: num_tokens,
                        copy_cols: g_in,
                        src_stride: full_in_cols,
                        src_col_off: (g as i32) * g_in,
                        dst_stride: g_in,
                        dst_col_off: 0,
                    },
                    stream,
                )?;
                linear_forward_fast(
                    &group_weight,
                    sess,
                    DevicePtr::from_buf(&self.d_q_full),
                    DeviceMutPtr::from_buf(&self.d_q_latent),
                    num_tokens,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
                ops_tensor::tensor_slice_copy_fp16(
                    &OnecatSliceCopyDesc {
                        src: self.d_q_latent.as_ptr(),
                        dst: self.d_o_mid.as_mut_ptr(),
                        num_rows: num_tokens,
                        copy_cols: g_out,
                        src_stride: g_out,
                        src_col_off: 0,
                        dst_stride: full_out_cols,
                        dst_col_off: (g as i32) * g_out,
                    },
                    stream,
                )?;
            }
        }
        Ok(())
    }
}
