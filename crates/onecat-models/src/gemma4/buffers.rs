// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Gemma 4 Dual Heterogeneous PagedKvArenas (Sliding + Full, YOCO-Aware),
// Dual Proportional RoPE Tables, Constant Utility Buffers, and Fixed Activation Scratch.
//
// Zero unsafe. Zero runtime cudaMalloc during decode/graph capture.

use anyhow::{Result, bail};
use onecat_ops::attention as ops_attention;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, OnecatStream, Session};
use onecat_plan::SM70ExecutionPlan;

use crate::blocks::PagedKvArena;

use super::types::{
    Gemma4AttnKind, Gemma4Meta, Gemma4Schedule, build_proportional_rope_table_fp32,
};

/// All fixed GPU caches and activation scratch buffers owned by one `Gemma4Rank`.
pub(super) struct Gemma4Buffers {
    /// Separate heterogeneous KV arenas sharing identical `(total_blocks, usable_blocks, dummy_block)`.
    pub(super) sliding_kv_arena: Option<PagedKvArena>,
    pub(super) full_kv_arena: Option<PagedKvArena>,
    pub(super) usable_kv_blocks: usize,
    pub(super) dummy_kv_block: i32,
    pub(super) block_size: i32,

    /// Dual FP32 `(cos | sin)` RoPE tables (`[max_pos, head_dim]`).
    pub(super) cos_sin_sliding: DeviceBuffer,
    pub(super) cos_sin_full: DeviceBuffer,

    /// Constant utility buffers (zero allocation in hot path, 100% CUDA-Graph capturable):
    /// - `d_ones_f16`: all `1.0f16` for param-free `v_norm` (`rms_norm_no_weight`)
    /// - `d_ones_f32`: all `1.0f32` of len `max_step_tokens` for `spec_scale_rows_fp16`
    /// - `d_zeros_f16`: all `0.0f16` for `attn_res_blend_fp16` exact `a * b` GeGLU / PLE multiply
    pub(super) d_ones_f16: DeviceBuffer,
    pub(super) d_ones_f32: DeviceBuffer,
    pub(super) d_zeros_f16: DeviceBuffer,

    /// Core hidden & residual activation scratch (`[max_step_tokens, hidden_size]` FP16).
    pub(super) d_hidden: DeviceBuffer,
    pub(super) d_residual: DeviceBuffer,
    pub(super) d_branch_a: DeviceBuffer,
    pub(super) d_branch_b: DeviceBuffer,

    /// Attention scratch sized for `max(sliding, full)` head dimensions.
    pub(super) d_q: DeviceBuffer,
    pub(super) d_k: DeviceBuffer,
    pub(super) d_v: DeviceBuffer,
    pub(super) d_attn_out: DeviceBuffer,

    /// Dense GeGLU MLP scratch sized for `max(inter_base, inter_double_wide)`.
    pub(super) d_gate_up: DeviceBuffer,
    pub(super) d_gate: DeviceBuffer,
    pub(super) d_up: DeviceBuffer,
    pub(super) d_mlp_mid: DeviceBuffer,

    /// Optional MoE (`26B-A4B`) scratch buffers.
    pub(super) d_router_in: DeviceBuffer,
    pub(super) d_router_logits: DeviceBuffer,
    pub(super) d_expert_ids: DeviceBuffer,
    pub(super) d_expert_weights: DeviceBuffer,
    pub(super) d_moe_in: DeviceBuffer,
    pub(super) d_moe_out: DeviceBuffer,

    /// Optional PLE (`E2B` / `E4B`) scratch buffers.
    pub(super) d_ple_all: DeviceBuffer,
    pub(super) d_ple_proj: DeviceBuffer,
    pub(super) d_ple_slice: DeviceBuffer,
    pub(super) d_ple_gate: DeviceBuffer,
    pub(super) d_ple_contrib: DeviceBuffer,
    pub(super) d_ple_tok_ids: DeviceBuffer,

    /// Shared workspace for cuBLASLt / FP8 / NVFP4 / WNA16 / PagedAttention Split-K / MoE.
    pub(super) d_workspace: DeviceBuffer,
}

impl Gemma4Buffers {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn alloc(
        sess: &Session,
        meta: &Gemma4Meta,
        schedule: &Gemma4Schedule,
        plan: &SM70ExecutionPlan,
        arena_bytes: usize,
        max_step_tokens: usize,
        max_mlp_inter_local: i32,
        moe_inter_local: i32,
        stream: OnecatStream,
    ) -> Result<Self> {
        let tp = plan.tp_size;
        let hidden = meta.hidden_size;
        let local_q_heads = meta.num_attention_heads / tp;
        let sliding_kv_local = (meta.num_key_value_heads / tp).max(1);
        let full_kv_local = (meta.num_global_key_value_heads / tp).max(1);
        let block_size = plan.block_size.max(1);

        // 1. Compute shared block count across BOTH heterogeneous KV arenas (respecting YOCO
        //    AND actual loaded `.1cw` arena size including PLE/vision weights so default
        //    `--gpu-memory-util 0.90` never over-allocates KV and OOMs).
        let max_pos = plan.max_context.max(1024);
        let max_head_dim = meta.head_dim.max(meta.global_head_dim);
        let max_q_dim = (local_q_heads * max_head_dim).max(1);
        let max_kv_dim = (sliding_kv_local * meta.head_dim)
            .max(full_kv_local * meta.global_head_dim)
            .max(1);
        let max_inter = (max_mlp_inter_local as usize)
            .max(moe_inter_local as usize)
            .max(1);
        let largest_n = (2 * max_inter).max(max_q_dim).max(hidden);
        let largest_k = max_inter.max(hidden).max(max_q_dim);
        let dequant_ws = largest_n * hidden * 2
            + max_step_tokens * (2 * max_inter) * 2
            + max_step_tokens * largest_k.div_ceil(32) * 36
            + 4096;
        let moe_ws = if meta.enable_moe_block {
            compute_moe_workspace_bytes(
                max_step_tokens,
                meta.num_experts,
                meta.top_k_experts,
                hidden,
                moe_inter_local as usize,
            )
        } else {
            0
        };
        let ws_bytes = dequant_ws
            .max(moe_ws)
            .saturating_add(4 * 1024 * 1024)
            .max(64 * 1024 * 1024);
        let ple_scratch_bytes = if meta.hidden_size_per_layer_input > 0 {
            let d_ple = meta.hidden_size_per_layer_input;
            max_step_tokens * (meta.num_hidden_layers * d_ple * 4 + d_ple * 4 + hidden * 2 + 4)
        } else {
            0
        };
        let rope_bytes = max_pos * (meta.head_dim + meta.global_head_dim) * 4;
        let act_bytes = max_step_tokens
            * (hidden * 8 + max_q_dim * 4 + max_kv_dim * 4 + max_inter * 12)
            + ple_scratch_bytes
            + rope_bytes
            + ws_bytes
            + 512 * 1024 * 1024;
        let total_blocks = compute_shared_kv_blocks(
            plan,
            meta,
            schedule,
            sliding_kv_local,
            full_kv_local,
            block_size,
            arena_bytes.saturating_add(act_bytes),
        );
        onecat_plan::VramBudget::require_blocks(total_blocks, 16)?;
        let sliding_kv_arena = if schedule.num_sliding_kv_layers > 0 {
            Some(PagedKvArena::alloc(
                sess,
                schedule.num_sliding_kv_layers,
                total_blocks,
                block_size,
                sliding_kv_local,
                meta.head_dim,
                plan.kv_codec,
                stream,
            )?)
        } else {
            None
        };
        let full_kv_arena = if schedule.num_full_kv_layers > 0 {
            Some(PagedKvArena::alloc(
                sess,
                schedule.num_full_kv_layers,
                total_blocks,
                block_size,
                full_kv_local,
                meta.global_head_dim,
                plan.kv_codec,
                stream,
            )?)
        } else {
            None
        };
        let (usable_kv_blocks, dummy_kv_block) = match (&sliding_kv_arena, &full_kv_arena) {
            (Some(s), _) => (s.usable_blocks, s.dummy_block),
            (None, Some(f)) => (f.usable_blocks, f.dummy_block),
            (None, None) => bail!("Gemma 4 has zero non-shared attention KV layers"),
        };

        // 2. Dual proportional RoPE tables (`cos_sin_sliding` and `cos_sin_full`).
        let cos_sin_sliding = alloc_rope_cache(
            sess,
            max_pos,
            meta.head_dim,
            meta.rope_theta_sliding,
            meta.partial_rotary_factor_sliding,
            stream,
        )?;
        let cos_sin_full = alloc_rope_cache(
            sess,
            max_pos,
            meta.global_head_dim,
            meta.rope_theta_full,
            meta.partial_rotary_factor_full,
            stream,
        )?;

        // 3. Constant GPU utility buffers (`d_ones_f16`, `d_ones_f32`, `d_zeros_f16`).
        let ones_f16_len = hidden
            .max(max_head_dim)
            .max(meta.hidden_size_per_layer_input);
        let d_ones_f16 = sess.alloc_buffer(ones_f16_len * 2)?;
        d_ones_f16.copy_from_host_slice(&vec![0x3C00u16; ones_f16_len], stream)?;

        let d_ones_f32 = sess.alloc_buffer(max_step_tokens * 4)?;
        d_ones_f32.copy_from_host_slice(&vec![1.0f32; max_step_tokens], stream)?;

        let max_elem_mul_cols = (max_mlp_inter_local as usize)
            .max(moe_inter_local as usize)
            .max(meta.hidden_size_per_layer_input)
            .max(1);
        let d_zeros_f16 = sess.alloc_zeroed(max_step_tokens * max_elem_mul_cols * 2, stream)?;

        // 4. Core, attention, and dense GeGLU activation scratch.
        let d_hidden = sess.alloc_buffer(max_step_tokens * hidden * 2)?;
        let d_residual = sess.alloc_buffer(max_step_tokens * hidden * 2)?;
        let d_branch_a = sess.alloc_buffer(max_step_tokens * hidden * 2)?;
        let d_branch_b = sess.alloc_buffer(max_step_tokens * hidden * 2)?;
        let d_q = sess.alloc_buffer(max_step_tokens * max_q_dim * 2)?;
        let d_k = sess.alloc_buffer(max_step_tokens * max_kv_dim * 2)?;
        let d_v = sess.alloc_buffer(max_step_tokens * max_kv_dim * 2)?;
        let d_attn_out = sess.alloc_buffer(max_step_tokens * max_q_dim * 2)?;
        let d_gate_up = sess.alloc_buffer(max_step_tokens * (2 * max_inter) * 2)?;
        let d_gate = sess.alloc_buffer(max_step_tokens * max_inter * 2)?;
        let d_up = sess.alloc_buffer(max_step_tokens * max_inter * 2)?;
        let d_mlp_mid = sess.alloc_buffer(max_step_tokens * max_inter * 2)?;

        // 5. Optional MoE scratch (`26B-A4B`).
        let (d_router_in, d_router_logits, d_expert_ids, d_expert_weights, d_moe_in, d_moe_out) =
            if meta.enable_moe_block {
                let e_cnt = meta.num_experts.max(1);
                let k_top = meta.top_k_experts.max(1);
                (
                    sess.alloc_buffer(max_step_tokens * hidden * 2)?,
                    sess.alloc_buffer(max_step_tokens * e_cnt * 4)?,
                    sess.alloc_buffer(max_step_tokens * k_top * 4)?,
                    sess.alloc_buffer(max_step_tokens * k_top * 4)?,
                    sess.alloc_buffer(max_step_tokens * hidden * 2)?,
                    sess.alloc_buffer(max_step_tokens * hidden * 2)?,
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

        // 6. Optional PLE scratch (`E2B` / `E4B`).
        let (d_ple_all, d_ple_proj, d_ple_slice, d_ple_gate, d_ple_contrib, d_ple_tok_ids) =
            if meta.hidden_size_per_layer_input > 0 {
                let d_ple = meta.hidden_size_per_layer_input;
                let total_ple_cols = meta.num_hidden_layers * d_ple;
                (
                    sess.alloc_buffer(max_step_tokens * total_ple_cols * 2)?,
                    sess.alloc_buffer(max_step_tokens * total_ple_cols * 2)?,
                    sess.alloc_buffer(max_step_tokens * d_ple * 2)?,
                    sess.alloc_buffer(max_step_tokens * d_ple * 2)?,
                    sess.alloc_buffer(max_step_tokens * hidden * 2)?,
                    sess.alloc_zeroed(max_step_tokens * 4, stream)?,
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

        // 7. Workspace sized for largest dequantized weight + Split-K + MoE dispatch.
        let d_workspace = sess.alloc_buffer(ws_bytes)?;

        ops_mem::stream_sync(stream)?;

        Ok(Self {
            sliding_kv_arena,
            full_kv_arena,
            usable_kv_blocks,
            dummy_kv_block,
            block_size: block_size as i32,
            cos_sin_sliding,
            cos_sin_full,
            d_ones_f16,
            d_ones_f32,
            d_zeros_f16,
            d_hidden,
            d_residual,
            d_branch_a,
            d_branch_b,
            d_q,
            d_k,
            d_v,
            d_attn_out,
            d_gate_up,
            d_gate,
            d_up,
            d_mlp_mid,
            d_router_in,
            d_router_logits,
            d_expert_ids,
            d_expert_weights,
            d_moe_in,
            d_moe_out,
            d_ple_all,
            d_ple_proj,
            d_ple_slice,
            d_ple_gate,
            d_ple_contrib,
            d_ple_tok_ids,
            d_workspace,
        })
    }

    #[inline]
    pub(super) fn kv_arena(&self, kind: Gemma4AttnKind) -> Result<&PagedKvArena> {
        match kind {
            Gemma4AttnKind::Sliding => self
                .sliding_kv_arena
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing sliding_kv_arena")),
            Gemma4AttnKind::Full => self
                .full_kv_arena
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing full_kv_arena")),
        }
    }

    #[inline]
    pub(super) fn cos_sin(&self, kind: Gemma4AttnKind) -> &DeviceBuffer {
        match kind {
            Gemma4AttnKind::Sliding => &self.cos_sin_sliding,
            Gemma4AttnKind::Full => &self.cos_sin_full,
        }
    }
}

fn alloc_rope_cache(
    sess: &Session,
    max_pos: usize,
    head_dim: usize,
    rope_theta: f64,
    partial_rotary_factor: f64,
    stream: OnecatStream,
) -> Result<DeviceBuffer> {
    let buf = sess.alloc_buffer(max_pos * head_dim * std::mem::size_of::<f32>())?;
    if (partial_rotary_factor - 1.0).abs() < 1e-9 {
        ops_attention::rope_init_fp64_cache(
            DeviceMutPtr::from_buf(&buf),
            max_pos as i32,
            head_dim as i32,
            rope_theta,
            1.0,
            stream,
        )?;
    } else {
        let host = build_proportional_rope_table_fp32(
            max_pos,
            head_dim,
            rope_theta,
            partial_rotary_factor,
        )?;
        buf.copy_from_host_slice(&host, stream)?;
    }
    Ok(buf)
}

/// Computes MoE scratch workspace covering FP16 GeGLU, FP8 fused & block-128 WMMA prefill,
/// WNA16 grouped prefill, and NVFP4 grouped decode/prefill (zero-atomic strip tiles) at `max_step_tokens`.
pub(super) fn compute_moe_workspace_bytes(
    max_step_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    moe_inter_local: usize,
) -> usize {
    let s = max_step_tokens.saturating_mul(top_k.max(1));
    let e = num_experts.max(1);
    let inter = moe_inter_local.max(1);
    let hidden = hidden_size.max(1);
    let align256 = |n: usize| n.saturating_add(255) & !255;

    // NVFP4 Path C zero-atomic prefill upper bound (covers Path A/B, FP8, WNA16, FP16 as well).
    let max_tiles = s.div_ceil(64).saturating_add(e);
    let inter_b = align256(s.saturating_mul(inter).saturating_mul(2));
    let out_f32_b = align256(max_step_tokens.saturating_mul(hidden).saturating_mul(4));
    let strip_y_b = align256(s.saturating_mul(hidden).saturating_mul(2));
    let meta_b = align256(e.saturating_mul(4))
        .saturating_mul(4)
        .saturating_add(align256(s.saturating_mul(4)).saturating_mul(2))
        .saturating_add(align256(max_tiles.saturating_mul(4)).saturating_mul(3))
        .saturating_add(4096);
    let exact_max = inter_b
        .saturating_add(out_f32_b.max(strip_y_b))
        .saturating_add(meta_b);

    let baseline = s
        .saturating_mul(
            inter
                .saturating_mul(4)
                .saturating_add(hidden.saturating_mul(4)),
        )
        .saturating_add(16 * 1024 * 1024);
    baseline.max(exact_max)
}

/// Computes a unified block count shared by `sliding_kv_arena` and `full_kv_arena` so both arenas
/// fit within `min(plan.vram.kv_cache_bytes, usable_vram_bytes - reserved_non_kv_bytes)` while
/// accounting for YOCO KV sharing, heterogeneous head dims, and actual PLE/vision arena bytes.
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_shared_kv_blocks(
    plan: &SM70ExecutionPlan,
    meta: &Gemma4Meta,
    schedule: &Gemma4Schedule,
    sliding_kv_local: usize,
    full_kv_local: usize,
    block_size: usize,
    reserved_non_kv_bytes: usize,
) -> usize {
    let elem_x2 = plan.kv_codec.bytes_per_elem_x2();
    let scale_b = if plan.kv_codec.has_scales() {
        4usize
    } else {
        0usize
    };
    let sliding_per_blk = 2
        * ((block_size * sliding_kv_local * meta.head_dim * elem_x2) / 2
            + block_size * sliding_kv_local * scale_b);
    let full_per_blk = 2
        * ((block_size * full_kv_local * meta.global_head_dim * elem_x2) / 2
            + block_size * full_kv_local * scale_b);
    let combined_per_blk = schedule.num_sliding_kv_layers * sliding_per_blk
        + schedule.num_full_kv_layers * full_per_blk;

    let avail_from_usable =
        (plan.vram.usable_vram_bytes as usize).saturating_sub(reserved_non_kv_bytes);
    let kv_budget = if plan.vram.usable_vram_bytes > 0 && reserved_non_kv_bytes > 0 {
        (plan.vram.kv_cache_bytes as usize).min(avail_from_usable)
    } else {
        plan.vram.kv_cache_bytes as usize
    };
    kv_budget.checked_div(combined_per_blk).unwrap_or(0)
}
