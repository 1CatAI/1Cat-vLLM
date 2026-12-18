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
use tracing::warn;

use super::loop_blend_mode::is_oom_alloc_error;
use super::types::AttnResStackWeights;

/// Maximum submitted token count for the Sub-step 1A batched loop-message scratch
/// buffer (`d_pass_messages_f32`). `0` disables batching (per-visit fallback).
/// Batching is always enabled when the loop geometry allows it: `1A+ref` is
/// bitwise-identical to the legacy path and strictly faster, with bounded scratch
/// (`num_core_layers * 4 * 16 * H * 4` bytes), so there is no runtime knob.
pub(super) fn pass_messages_cap(
    has_loop: bool,
    num_core_layers: usize,
    max_step_tokens: usize,
) -> i32 {
    if has_loop && num_core_layers > 0 {
        // Clamp before the usize -> i32 narrowing cast so the helper
        // implements its own contract without relying on caller assumptions.
        (max_step_tokens.min(16)) as i32
    } else {
        0
    }
}

/// Sub-step 1A batching predicate: batch all `num_core_layers * 4` message streams
/// once per pass only when the submitted token count (including graph padding/spec
/// rows) fits the pre-allocated cap, with `T >= 17` (or oversized buckets) falling
/// back to the per-visit `d_messages_f32` path.
#[inline]
pub(super) fn should_batch_pass_messages(
    pass_messages_max_tokens: i32,
    num_tokens: i32,
    num_core_layers: usize,
    bank_len: usize,
) -> bool {
    pass_messages_max_tokens > 0
        && num_tokens > 0
        && num_tokens <= pass_messages_max_tokens
        && num_core_layers > 0
        && bank_len > 0
}

/// Byte offset of `(core_idx, stream)` message row in `d_pass_messages_f32`
/// (`[num_core_layers * 4, T, H]` FP32 contiguous output of one batched
/// `attn_res_stack_mix` launch).
#[inline]
pub(super) fn pass_message_offset_bytes(
    core_idx: usize,
    stream: usize,
    num_tokens: usize,
    hidden_size: usize,
) -> usize {
    (core_idx * 4 + stream) * num_tokens * hidden_size * 4
}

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
    /// Batched per-pass messages `[num_core_layers * 4, pass_messages_max_tokens, H]` FP32
    /// (populated once per loop pass for `T <= pass_messages_max_tokens`, replacing 24 -> 2 launches).
    pub(super) d_pass_messages_f32: DeviceBuffer,
    pub(super) pass_messages_max_tokens: i32,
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
        num_core_layers: usize,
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
        let mut pass_messages_max_tokens =
            pass_messages_cap(has_loop, num_core_layers, max_step_tokens);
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
        // Sub-step 1A optional scratch: the batched per-pass message buffer.
        // When it cannot be allocated for lack of memory, fall back to the
        // existing per-visit path (cap = 0 makes should_batch_pass_messages
        // false for every step); unrelated allocation failures propagate.
        let pass_msg_bytes = if pass_messages_max_tokens > 0 {
            num_core_layers
                .checked_mul(4)
                .and_then(|v| v.checked_mul(pass_messages_max_tokens as usize))
                .and_then(|v| v.checked_mul(h))
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| anyhow::anyhow!("AttnRes pass_messages buffer overflow"))?
        } else {
            0
        };
        let d_pass_messages_f32 = match sess.alloc_buffer(pass_msg_bytes) {
            Ok(buf) => buf,
            Err(err) if pass_msg_bytes > 0 && is_oom_alloc_error(&err) => {
                warn!(
                    num_core_layers,
                    pass_messages_max_tokens,
                    pass_msg_bytes,
                    error = %err,
                    "Inkling2 1A batched message scratch allocation failed (OOM); \
                     falling back to the per-visit path"
                );
                pass_messages_max_tokens = 0;
                sess.alloc_buffer(0)?
            }
            Err(err) => return Err(err.into()),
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
            d_pass_messages_f32,
            pass_messages_max_tokens,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pass_messages_cap_clamps_to_sixteen_and_respects_gates() {
        for max_tokens in [1usize, 5, 8, 16] {
            assert_eq!(pass_messages_cap(true, 24, max_tokens), max_tokens as i32);
        }
        for max_tokens in [17usize, 64, 512] {
            assert_eq!(pass_messages_cap(true, 24, max_tokens), 16);
        }
        assert_eq!(pass_messages_cap(false, 24, 16), 0);
        assert_eq!(pass_messages_cap(true, 0, 16), 0);
    }

    #[test]
    fn pass_messages_predicate_batches_t_le_16_and_falls_back_at_17() {
        let cap = pass_messages_cap(true, 24, 16);
        for t in [1i32, 5, 8, 16] {
            assert!(should_batch_pass_messages(cap, t, 24, 12), "T={t}");
        }
        assert!(!should_batch_pass_messages(cap, 17, 24, 12));
        assert!(!should_batch_pass_messages(cap, 64, 24, 12));
        // Fallback/disabled gates.
        assert!(!should_batch_pass_messages(0, 8, 24, 12));
        assert!(!should_batch_pass_messages(cap, 8, 0, 12));
        assert!(!should_batch_pass_messages(cap, 8, 24, 0));
        assert!(!should_batch_pass_messages(cap, 0, 24, 12));
        // Graph bucket clamp populated from max_step_tokens (e.g. max=8 -> cap 8).
        let cap8 = pass_messages_cap(true, 24, 8);
        assert!(should_batch_pass_messages(cap8, 8, 24, 12));
        assert!(!should_batch_pass_messages(cap8, 9, 24, 12));
    }

    #[test]
    fn pass_message_offsets_are_distinct_and_fit_preallocated_scratch() {
        let h = 2304usize;
        let num_core = 12usize; // 48 message queries per pass (12 core layers x 4 streams)
        let cap = 16usize;
        let row_bytes = h * 4;
        let allocated = num_core * 4 * cap * row_bytes;
        // At the T = cap boundary every (core, stream) slice must fit whole in
        // the preallocated buffer; the last stream ends exactly at the end.
        let mut seen = std::collections::HashSet::new();
        for core_idx in 0..num_core {
            for stream in 0..4 {
                let off = pass_message_offset_bytes(core_idx, stream, cap, h);
                assert!(
                    seen.insert(off),
                    "duplicate offset core={core_idx} stream={stream}"
                );
                assert_eq!(off % row_bytes, 0);
                assert_eq!(off, (core_idx * 4 + stream) * cap * row_bytes);
                assert!(
                    off + cap * row_bytes <= allocated,
                    "full T=cap slice overruns scratch core={core_idx} stream={stream}"
                );
            }
        }
        // Actual T < cap uses contiguous [Q, T, H] rows: exact packed offsets,
        // no cross-stream overlap, and the whole T-row slice fits.
        let mut seen_t5 = std::collections::HashSet::new();
        for core_idx in 0..num_core {
            for stream in 0..4 {
                let off = pass_message_offset_bytes(core_idx, stream, 5, h);
                assert_eq!(off, (core_idx * 4 + stream) * 5 * row_bytes);
                assert!(
                    seen_t5.insert(off),
                    "duplicate T=5 offset core={core_idx} stream={stream}"
                );
                assert!(off + 5 * row_bytes <= allocated);
            }
        }
        assert_eq!(allocated, 7_077_888); // 48 * 16 * 2304 * 4 bytes (6.75 MiB)
    }
}
