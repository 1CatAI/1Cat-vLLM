// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Inkling-2-Mini Block-Major Attention-Residual Stack & Loop Bank Storage.
//
// Exact `v1.6.1:vllm/models/inkling2/sm70/ops/attn_res.py` math via `onecat_attn_res_stack_mix`:
//   - Block-major stack layout `[max_blocks, max_step_tokens, H]` FP16 (zero scatter/gather!)
//   - Pre-scaled FP32 queries (`[Q, H]`, `Q in {1, 3, 4}`), optional FP32 `last + addend`
//   - When `normalize_values = true`, weights normalized source vectors (`x * rstd`)
//   - When `norm_weight != null`, fuses output RMSNorm into FP16 `[Q, T, H]`;
//     when `norm_weight == null`, writes unnormalized FP32 `[Q, T, H]` for loop controllers.

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::ssm as ops_ssm;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatAttnResStackDesc, OnecatStream, Session,
};

use super::types::AttnResStackWeights;

pub(super) struct AttnResStackState {
    pub(super) weights: AttnResStackWeights,
    pub(super) max_step_tokens: usize,
    pub(super) hidden_size: i32,
    pub(super) block_stride_bytes: usize,
    /// Block-major stack `[max_blocks, max_step_tokens, H]` FP16.
    pub(super) d_block_stack: DeviceBuffer,
    /// Saved prelude partial block `[max_step_tokens, H]` FP16 (for looped core restore).
    pub(super) d_prelude_partial: DeviceBuffer,
    /// Saved previous-pass core block bank `[max_blocks, max_step_tokens, H]` FP16.
    pub(super) d_bank: DeviceBuffer,
    /// Cached prelude destinations `[3, max_step_tokens, H]` FP32 (pass 1 reused by pass 2+).
    pub(super) d_prelude_dests_f32: DeviceBuffer,
    /// Current layer input destinations `[3, max_step_tokens, H]` FP32 (for looped passes).
    pub(super) d_inputs_f32: DeviceBuffer,
    /// Current layer normalized inputs `[3, max_step_tokens, H]` FP16 (`(x_q, x_k, x_v)`).
    pub(super) d_inputs_fp16: DeviceBuffer,
    /// Cross-pass messages `[4, max_step_tokens, H]` FP32 (`(attn, k, v, mlp)`).
    pub(super) d_messages_f32: DeviceBuffer,
    /// Unnormalized MLP destination `[max_step_tokens, H]` FP32 (for looped MLP controller).
    pub(super) d_mlp_in_f32: DeviceBuffer,
    /// Post-`attn_sconv` output `[max_step_tokens, H]` FP16 (kept alive until `mlp_sconv` addend).
    pub(super) d_attn_out_fp16: DeviceBuffer,
}

impl AttnResStackState {
    pub(super) fn alloc(
        sess: &Session,
        weights: AttnResStackWeights,
        num_layers: usize,
        max_step_tokens: usize,
        hidden_size: i32,
        has_loop: bool,
    ) -> Result<Self> {
        if hidden_size <= 0 || hidden_size % 8 != 0 {
            bail!("Inkling2 AttnRes requires hidden_size divisible by 8, got {hidden_size}");
        }
        let max_blocks = num_layers.div_ceil(weights.block_size.max(1)) + 1;
        let h = hidden_size as usize;
        let block_stride_bytes = max_step_tokens
            .checked_mul(h)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| anyhow::anyhow!("AttnRes block stride overflow"))?;
        let stack_bytes = block_stride_bytes
            .checked_mul(max_blocks)
            .ok_or_else(|| anyhow::anyhow!("AttnRes stack buffer overflow"))?;
        let d_block_stack = sess.alloc_buffer(stack_bytes)?;
        let d_inputs_fp16 = sess.alloc_buffer(3 * block_stride_bytes)?;
        let d_attn_out_fp16 = sess.alloc_buffer(block_stride_bytes)?;
        let (
            d_prelude_partial,
            d_bank,
            d_prelude_dests_f32,
            d_inputs_f32,
            d_messages_f32,
            d_mlp_in_f32,
        ) = if has_loop {
            let row_f32 = block_stride_bytes * 2;
            (
                sess.alloc_buffer(block_stride_bytes)?,
                sess.alloc_buffer(stack_bytes)?,
                sess.alloc_buffer(3 * row_f32)?,
                sess.alloc_buffer(3 * row_f32)?,
                sess.alloc_buffer(4 * row_f32)?,
                sess.alloc_buffer(row_f32)?,
            )
        } else {
            (
                sess.alloc_buffer(0)?,
                sess.alloc_buffer(0)?,
                sess.alloc_buffer(0)?,
                sess.alloc_buffer(0)?,
                sess.alloc_buffer(0)?,
                sess.alloc_buffer(0)?,
            )
        };

        Ok(Self {
            weights,
            max_step_tokens,
            hidden_size,
            block_stride_bytes,
            d_block_stack,
            d_prelude_partial,
            d_bank,
            d_prelude_dests_f32,
            d_inputs_f32,
            d_inputs_fp16,
            d_messages_f32,
            d_mlp_in_f32,
            d_attn_out_fp16,
        })
    }

    #[inline]
    pub(super) fn block_size(&self) -> usize {
        self.weights.block_size
    }

    #[inline]
    pub(super) fn block_ptr(&self, block_idx: usize) -> DevicePtr {
        DevicePtr::from_buf_offset(&self.d_block_stack, block_idx * self.block_stride_bytes)
    }

    #[inline]
    pub(super) fn block_mut_ptr(&self, block_idx: usize) -> DeviceMutPtr {
        DeviceMutPtr::from_buf_offset(&self.d_block_stack, block_idx * self.block_stride_bytes)
    }

    #[inline]
    pub(super) fn bank_ptr(&self, bank_idx: usize) -> DevicePtr {
        DevicePtr::from_buf_offset(&self.d_bank, bank_idx * self.block_stride_bytes)
    }

    #[inline]
    pub(super) fn bank_mut_ptr(&self, bank_idx: usize) -> DeviceMutPtr {
        DeviceMutPtr::from_buf_offset(&self.d_bank, bank_idx * self.block_stride_bytes)
    }

    #[inline]
    pub(super) fn write_block(
        &self,
        block_idx: usize,
        src: DevicePtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let bytes = (num_tokens as usize) * (self.hidden_size as usize) * 2;
        ops_mem::memcpy_d2d_async(self.block_mut_ptr(block_idx), src, bytes, stream)
    }

    /// Executes `onecat_attn_res_stack_mix` reading `num_stack` blocks from `stack_base`
    /// (with block stride `self.max_step_tokens` tokens) plus `last` (+ optional `addend`).
    /// When `norm_weight` is non-null, writes FP16 `[num_queries, T, H]`;
    /// when `norm_weight` is null, writes FP32 `[num_queries, T, H]`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn mix_raw(
        &self,
        stack_base: DevicePtr,
        num_stack: usize,
        last: DevicePtr,
        addend: DevicePtr,
        queries_fp32: DevicePtr,
        num_queries: i32,
        norm_weight: DevicePtr,
        output: DeviceMutPtr,
        num_tokens: i32,
        rms_eps: f32,
        normalize_values: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        ops_ssm::attn_res_stack_mix(
            &OnecatAttnResStackDesc {
                stack: if num_stack > 0 {
                    stack_base.as_ptr()
                } else {
                    std::ptr::null()
                },
                last: last.as_ptr(),
                addend: addend.as_ptr(),
                queries_fp32: queries_fp32.as_typed_ptr::<f32>(),
                norm_weight: norm_weight.as_ptr(),
                output: output.as_mut_ptr(),
                num_tokens,
                num_stack: num_stack as i32,
                num_queries,
                hidden_size: self.hidden_size,
                stack_stride_tokens: self.max_step_tokens as i32,
                eps: 1e-6,
                norm_eps: rms_eps,
                normalize_values,
            },
            stream,
        )
    }
}
