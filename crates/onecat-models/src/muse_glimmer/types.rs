// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Muse-Glimmer 1.5 runtime types, device scratch, and bucket-aware K policy.
//
// Zero unsafe. Zero production `.unwrap()/.expect()`.

use anyhow::Result;
use onecat_ops::{DeviceBuffer, DevicePtr, OnecatStream, Session};
use onecat_weights::{MuseGlimmerPackMeta, WeightArena};

use crate::LinearWeight;
use crate::blocks::PagedKvArena;

/// Returns concurrency-aware Track B (`--spec-dynamic`) speculative draft widths (sorted
/// descending) for a given decode batch bucket:
///   - `C <= 4`: `K = 7` (with `[7, 4, 2, 1]` adaptive fallback tiers)
///   - `C <= 8`: `K = 4` (with `[4, 2, 1]`)
///   - `C >= 16`: `K = 3` (with `[3, 2, 1]`, benchmarkable against `K = 2`)
///
/// Track A (`--no-spec-dynamic`) bypasses this in `rank_worker_init` and runs fixed `[max_k]`.
#[inline]
pub fn muse_glimmer_spec_widths_for_bucket(max_k: usize, bucket_size: usize) -> Vec<usize> {
    if max_k == 0 {
        return Vec::new();
    }
    let cap = match bucket_size {
        0..=4 => max_k,
        5..=8 => max_k.min(4),
        _ => max_k.min(3),
    };
    match cap {
        0 => Vec::new(),
        1 => vec![1],
        2 => vec![2, 1],
        3 => vec![3, 2, 1],
        4 => vec![4, 2, 1],
        5 => vec![5, 3, 1],
        6 => vec![6, 3, 1],
        7 => vec![7, 4, 2, 1],
        k => vec![k, (k / 2).max(1), 1],
    }
}

/// Device weight pointers for one Muse-Glimmer 1.5 decoder layer.
pub(super) struct MuseGlimmerLayerWeights {
    pub(super) input_layernorm: DevicePtr,
    pub(super) post_attention_layernorm: DevicePtr,
    pub(super) pre_feedforward_layernorm: DevicePtr,
    pub(super) post_feedforward_layernorm: DevicePtr,
    pub(super) qkvg_proj: LinearWeight,
    pub(super) o_proj: LinearWeight,
    pub(super) mlp_gate_up_proj: LinearWeight,
    pub(super) mlp_down_proj: LinearWeight,
    pub(super) sliding_window: i32,
    pub(super) rotary_dim: i32,
}

/// Immutable rank-owned weights, RoPE table, constant unit vectors, and paged KV arena.
pub(super) struct MuseGlimmerShared {
    pub(super) _arena: WeightArena,
    pub(super) rank: usize,
    pub(super) tp_size: usize,
    pub(super) meta: MuseGlimmerPackMeta,
    pub(super) vocab_size: i32,
    pub(super) hidden_size: i32,
    pub(super) inter_local: i32,
    pub(super) local_q_heads: i32,
    pub(super) local_kv_heads: i32,
    pub(super) head_dim: i32,
    pub(super) softmax_scale: f32,
    pub(super) embed_tokens: DevicePtr,
    pub(super) final_norm: DevicePtr,
    pub(super) layers: Vec<MuseGlimmerLayerWeights>,
    pub(super) cos_sin_cache: DeviceBuffer,
    pub(super) d_ones_h: DeviceBuffer,
    pub(super) d_ones_d: DeviceBuffer,
    pub(super) kv_arena: PagedKvArena,
    pub(super) graph_max_kv_len: i32,
    pub(super) use_direct_push: bool,
}

/// Non-owning step-metadata device pointers shared across standard steps and DFlash-2 verify.
#[derive(Clone, Copy)]
pub(super) struct StepPtrs {
    pub(super) token_ids: DevicePtr,
    pub(super) positions: DevicePtr,
    pub(super) slot_mapping: DevicePtr,
    pub(super) block_table: DevicePtr,
    pub(super) seq_lens: DevicePtr,
    pub(super) query_start_loc: DevicePtr,
}

/// Pre-allocated activation and workspace scratch buffers (zero runtime `cudaMalloc`).
pub(super) struct MuseGlimmerScratch {
    pub(super) d_residual: DeviceBuffer,
    pub(super) d_hidden: DeviceBuffer,
    pub(super) d_hidden_k16: DeviceBuffer,
    pub(super) d_q: DeviceBuffer,
    pub(super) d_gate: DeviceBuffer,
    pub(super) d_k: DeviceBuffer,
    pub(super) d_v: DeviceBuffer,
    pub(super) d_attn_out: DeviceBuffer,
    pub(super) d_gate_up: DeviceBuffer,
    pub(super) d_mlp_mid: DeviceBuffer,
    pub(super) d_mlp_mid_k16: DeviceBuffer,
    pub(super) d_ones_f32: DeviceBuffer,
    pub(super) d_lm_scaled: DeviceBuffer,
    pub(super) d_workspace: DeviceBuffer,
}

impl MuseGlimmerScratch {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn alloc(
        sess: &Session,
        max_step_tokens: usize,
        max_logit_rows: usize,
        hidden_size: i32,
        inter_local: i32,
        local_q_heads: i32,
        local_kv_heads: i32,
        head_dim: i32,
        workspace_bytes: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let t = max_step_tokens.max(1);
        let h = hidden_size as usize;
        let il = inter_local as usize;
        let qd = (local_q_heads * head_dim) as usize;
        let kvd = (local_kv_heads * head_dim) as usize;
        let ones_len = max_logit_rows.max(t);
        let d_ones_f32 = sess.alloc_buffer(ones_len * 4)?;
        d_ones_f32.copy_from_host_slice(&vec![1.0f32; ones_len], stream)?;
        Ok(Self {
            d_residual: sess.alloc_buffer(t * h * 2)?,
            d_hidden: sess.alloc_buffer(t * h * 2)?,
            d_hidden_k16: sess.alloc_buffer(64 * h * 2)?,
            d_q: sess.alloc_buffer(t * qd * 2)?,
            d_gate: sess.alloc_buffer(t * qd * 2)?,
            d_k: sess.alloc_buffer(t * kvd * 2)?,
            d_v: sess.alloc_buffer(t * kvd * 2)?,
            d_attn_out: sess.alloc_buffer(t * qd * 2)?,
            d_gate_up: sess.alloc_buffer(t * (2 * il).max(2 * qd + 2 * kvd) * 2)?,
            d_mlp_mid: sess.alloc_buffer(t * il * 2)?,
            d_mlp_mid_k16: sess.alloc_buffer(64 * il * 2)?,
            d_ones_f32,
            d_lm_scaled: sess.alloc_buffer(max_logit_rows.max(1) * h * 2)?,
            d_workspace: sess.alloc_buffer(workspace_bytes.max(64 * 1024 * 1024))?,
        })
    }
}
