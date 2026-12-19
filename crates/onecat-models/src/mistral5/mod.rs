// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Mistral 5 (NemoChonk) Rank Runner Module & Constructor.
// Pure safe Rust (zero unsafe, zero production unwrap/expect).

mod buffers;
mod dsa;
mod layers;
mod m8_pack;
mod moe;
mod mtp;
mod mtp_stochastic;
mod mtp_sync;
mod prefill_lane;
mod runner;
pub mod types;
mod vision;
mod weights;

#[cfg(test)]
mod tests;

use std::sync::Arc;

use anyhow::{Result, bail, ensure};
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatStream, Session};
use onecat_plan::{LayerKind, ModelConfig, SM70ExecutionPlan};
use onecat_weights::WeightArena;

use crate::blocks::{ModelContext, SpecGpuTimer};

use buffers::MIB;
use m8_pack::{MIN_FREE_AFTER_STATIC_M8, estimate_static_m8_bytes};
pub use types::{Mistral5BlockSpec, Mistral5Rank, build_mistral5_blocks};
use types::{Mistral5Shared, Mistral5Weights, StaticM8Dims};
use vision::Mistral5VisionState;

const GIB: usize = 1024 * 1024 * 1024;

fn resolve_hybrid_pattern(model_cfg: &ModelConfig) -> Result<String> {
    if !model_cfg.hybrid_layer_pattern.is_empty() {
        return Ok(model_cfg.hybrid_layer_pattern.clone());
    }
    if model_cfg.layer_types.is_empty() {
        bail!("Mistral5 requires non-empty hybrid_layer_pattern or layer_types");
    }
    let mut pat = String::with_capacity(model_cfg.layer_types.len());
    for &kind in &model_cfg.layer_types {
        let ch = match kind {
            LayerKind::LinearAttention => 'M',
            LayerKind::FullAttention | LayerKind::QsaAttention | LayerKind::MlaAttention => '*',
            LayerKind::MoeFfn => 'E',
            LayerKind::DenseFfn => '-',
        };
        pat.push(ch);
    }
    Ok(pat)
}

/// Validates Mistral 5 model/plan invariants before allocating weights or runtime buffers.
pub(super) fn validate_mistral5_config(
    model_cfg: &ModelConfig,
    tp_size: usize,
    rank: usize,
) -> Result<Vec<Mistral5BlockSpec>> {
    let tp = tp_size.max(1);
    ensure!(rank < tp, "Mistral5 rank {rank} >= tp_size {tp}");
    ensure!(
        model_cfg.hidden_size > 0,
        "Mistral5 hidden_size must be positive"
    );
    ensure!(
        model_cfg.num_key_value_heads == 1,
        "Mistral5 currently requires MQA-1 (num_key_value_heads == 1), got {}",
        model_cfg.num_key_value_heads
    );
    ensure!(
        model_cfg.num_attention_heads > 0 && model_cfg.num_attention_heads.is_multiple_of(tp),
        "Mistral5 num_attention_heads ({}) must be divisible by tp_size ({tp})",
        model_cfg.num_attention_heads
    );

    let pattern = resolve_hybrid_pattern(model_cfg)?;
    let blocks = build_mistral5_blocks(&pattern)?;
    let num_gdp_layers = blocks.iter().filter(|b| b.is_gdp).count();
    let has_moe = blocks.iter().any(|b| b.is_moe);
    let has_dense = blocks.iter().any(|b| b.has_ffn && !b.is_moe);

    if num_gdp_layers > 0 {
        ensure!(
            model_cfg.linear_num_key_heads.is_multiple_of(tp)
                && model_cfg.linear_num_value_heads.is_multiple_of(tp),
            "Mistral5 GDP heads (k={}, v={}) must be divisible by tp_size ({tp})",
            model_cfg.linear_num_key_heads,
            model_cfg.linear_num_value_heads
        );
    }
    if has_moe {
        ensure!(
            model_cfg.moe_latent_dim > 0 && model_cfg.moe_latent_dim.is_multiple_of(tp),
            "Mistral5 moe_latent_dim ({}) must be divisible by tp_size ({tp})",
            model_cfg.moe_latent_dim
        );
        ensure!(
            model_cfg.moe_intermediate_size > 0
                && model_cfg.moe_intermediate_size.is_multiple_of(tp),
            "Mistral5 moe_intermediate_size ({}) must be divisible by tp_size ({tp})",
            model_cfg.moe_intermediate_size
        );
        ensure!(
            model_cfg.shared_expert_intermediate_size > 0
                && model_cfg.shared_expert_intermediate_size.is_multiple_of(tp),
            "Mistral5 shared_expert_intermediate_size ({}) must be divisible by tp_size ({tp})",
            model_cfg.shared_expert_intermediate_size
        );
    }
    if has_dense {
        ensure!(
            model_cfg.intermediate_size > 0 && model_cfg.intermediate_size.is_multiple_of(tp),
            "Mistral5 intermediate_size ({}) must be divisible by tp_size ({tp})",
            model_cfg.intermediate_size
        );
    }
    Ok(blocks)
}

/// Synchronizes `[pre_kv_free, live_free, req_a, req_b, floor]` across all TP ranks via
/// `all_gather`, returning global `(min_pre, min_live, max_a, max_b, max_floor)` so optional
/// VRAM-gated allocations (QPN8/QPN4 LM-head, static M8 packs) decide in 100% lockstep.
pub(super) fn comm_sync_vram_bounds(
    sess: &Session,
    comm: Option<&Comm>,
    tp_size: usize,
    local: [usize; 5],
    stream: OnecatStream,
) -> Result<[usize; 5]> {
    if tp_size <= 1 {
        return Ok(local);
    }
    let Some(comm_ref) = comm else {
        return Ok(local);
    };
    let send = local.map(|v| v as u64);
    let msg_bytes = std::mem::size_of_val(&send);
    let d_in = sess.alloc_buffer(msg_bytes)?;
    let d_out = sess.alloc_buffer(tp_size * msg_bytes)?;
    d_in.copy_from_host_slice(&send, stream)?;
    ops_comm::all_gather(
        comm_ref,
        DevicePtr::from_buf(&d_in),
        DeviceMutPtr::from_buf(&d_out),
        msg_bytes,
        OnecatDtype::ONECAT_DTYPE_UINT8,
        stream,
    )?;
    let mut gathered = vec![0u64; tp_size * 5];
    d_out.copy_to_host_slice(&mut gathered, stream)?;
    ops_mem::stream_sync(stream)?;
    let mut out = send;
    for chunk in gathered.chunks_exact(5) {
        out[0] = out[0].min(chunk[0]);
        out[1] = out[1].min(chunk[1]);
        out[2] = out[2].max(chunk[2]);
        out[3] = out[3].max(chunk[3]);
        out[4] = out[4].max(chunk[4]);
    }
    Ok(out.map(|v| v as usize))
}

/// Exact `(qpn8_bytes, qpn4_bytes)` for a vocab-owned FP16 LM head matching `lm_head_quant.rs`.
#[inline]
pub(super) fn qpn8_qpn4_bytes(vocab_local: i32, hidden_size: i32) -> (usize, usize) {
    if vocab_local <= 0 || (vocab_local % 32) != 0 || hidden_size <= 0 || (hidden_size % 128) != 0 {
        return (0, 0);
    }
    let (n, k) = (vocab_local as usize, hidden_size as usize);
    let q8 = n.saturating_mul(k).saturating_add((k / 128) * n * 2);
    let q4 = (n.saturating_mul(k) / 2).saturating_add((k / 64) * n * 2);
    (q8, q4)
}

/// Computes total VRAM to reserve before GDP prefix & DSA KV sizing for deferred TP>1
/// `warmup_comm` allocations (`down_rep_cache`, static M8 packs, and QPN8/QPN4 LM-head).
fn compute_warmup_vram_reserve(
    weights: &Mistral5Weights,
    model_cfg: &ModelConfig,
    tp_size: usize,
    rank: usize,
    has_mtp: bool,
    lm_active: bool,
    pre_kv_free: usize,
) -> usize {
    if tp_size <= 1 {
        return 0;
    }
    let hidden = model_cfg.hidden_size.max(1);
    let num_moe_total =
        weights.blocks.iter().filter(|b| b.spec.is_moe).count() + usize::from(has_mtp);
    let down_rep_res = if num_moe_total > 0 {
        let shared_loc = (model_cfg.shared_expert_intermediate_size / tp_size).max(1);
        let rows = 2 * model_cfg.moe_latent_dim.max(1) + model_cfg.num_experts.max(1) + shared_loc;
        (num_moe_total * rows * hidden * 2).next_multiple_of(MIB)
    } else {
        0
    };
    let est_m8 = estimate_static_m8_bytes(
        weights,
        StaticM8Dims::from_model_cfg(model_cfg, tp_size, rank),
    );
    let static_m8_res =
        if est_m8 > 0 && pre_kv_free >= est_m8.saturating_add(MIN_FREE_AFTER_STATIC_M8) {
            est_m8.next_multiple_of(MIB)
        } else {
            0
        };
    let qpn_lm_res = if lm_active && weights.lm_head_weight.as_fp16_ptr().is_some() {
        let (q8, q4) = qpn8_qpn4_bytes(weights.vocab_local, hidden as i32);
        let rem = pre_kv_free.saturating_sub(static_m8_res);
        if q8 > 0 && rem >= q8.saturating_add(2 * GIB) {
            (if rem >= q8 + q4 + 2 * GIB {
                q8 + q4
            } else {
                q8
            })
            .next_multiple_of(MIB)
        } else {
            0
        }
    } else {
        0
    };
    down_rep_res + static_m8_res + qpn_lm_res
}

impl Mistral5Rank {
    /// Loads Mistral 5 (`NemoChonk`) weights, fuses projections, prepacks QPN routed experts,
    /// allocates DCP-DSA KV + GDP recurrent state + optional MTP3 runtime pools, and returns
    /// a ready-to-serve rank runner.
    pub fn new(
        sess: &Session,
        arena: WeightArena,
        model_cfg: &ModelConfig,
        plan: &SM70ExecutionPlan,
        rank: usize,
    ) -> Result<Self> {
        let tp = plan.tp_size.max(1);
        let blocks = validate_mistral5_config(model_cfg, tp, rank)?;
        let num_gdp_layers = blocks.iter().filter(|b| b.is_gdp).count();
        let num_dsa_layers = blocks.iter().filter(|b| !b.is_gdp).count();

        let stream = sess.compute_stream();
        let vision = Mistral5VisionState::from_arena(&arena, tp)?;
        let has_vision = vision.has_vision();
        let weights =
            weights::load_mistral5_weights(sess, arena, model_cfg, plan, &blocks, rank, stream)?;
        let alloc = buffers::alloc_mistral5_runtime(
            sess,
            model_cfg,
            plan,
            &weights,
            num_gdp_layers,
            num_dsa_layers,
            has_vision,
            rank,
            stream,
        )?;

        let local_q_heads = (model_cfg.num_attention_heads / tp).max(1) as i32;
        let head_dim = model_cfg.head_dim.max(1) as i32;
        let local_k_heads = (model_cfg.linear_num_key_heads / tp).max(1) as i32;
        let local_v_heads = (model_cfg.linear_num_value_heads / tp).max(1) as i32;
        let gdp_k_dim = model_cfg.linear_key_head_dim.max(1) as i32;
        let gdp_v_dim = model_cfg.linear_value_head_dim.max(1) as i32;
        let gdp_rank = model_cfg.gdp_householder_rank.max(1) as i32;
        let gdp_conv_kernel = model_cfg.linear_conv_kernel_dim.max(1) as i32;
        let gdp_conv_dim_local =
            local_k_heads * gdp_k_dim * (1 + gdp_rank) + local_v_heads * gdp_rank * gdp_v_dim;
        let moe_latent_dim = model_cfg.moe_latent_dim.max(1) as i32;
        let moe_latent_local = (model_cfg.moe_latent_dim / tp).max(1) as i32;
        let moe_inter_local = (model_cfg.moe_intermediate_size / tp).max(1) as i32;
        let shared_inter_local = (model_cfg.shared_expert_intermediate_size / tp).max(1) as i32;
        let dense_inter_local = (model_cfg.intermediate_size / tp).max(1) as i32;
        let moe_routed_scale = if model_cfg.moe_routed_scale > 0.0 {
            model_cfg.moe_routed_scale
        } else {
            1.0
        };
        let dsa_norm_eps = if model_cfg.dsa_norm_eps > 0.0 {
            model_cfg.dsa_norm_eps
        } else {
            1e-6
        };
        let dcp_size = alloc.dsa_kv.dcp_size;
        let dcp_rank = alloc.dsa_kv.dcp_rank;

        let ctx = ModelContext::from_plan(
            rank,
            model_cfg.vocab_size as i32,
            model_cfg.hidden_size as i32,
            model_cfg.rms_norm_eps,
            false,
            plan,
        );

        let shared = Arc::new(Mistral5Shared {
            ctx,
            weights,
            gdn_pool: alloc.gdn_pool,
            dsa_kv: alloc.dsa_kv,
            mtp_kv_layer: alloc.mtp_kv_layer,
            num_gdp_layers,
            num_dsa_layers,
            dcp_size,
            dcp_rank,
            local_q_heads,
            local_kv_heads: alloc.local_kv_heads,
            head_dim,
            local_k_heads,
            local_v_heads,
            gdp_k_dim,
            gdp_v_dim,
            gdp_rank,
            gdp_conv_kernel,
            gdp_conv_dim_local,
            num_experts: model_cfg.num_experts.max(1) as i32,
            top_k: model_cfg.num_experts_per_tok.max(1) as i32,
            moe_latent_dim,
            moe_latent_local,
            moe_inter_local,
            shared_inter_local,
            dense_inter_local,
            moe_routed_scale,
            moe_clamp_limit: model_cfg.moe_act_tanh_clamp,
            wide_streams: model_cfg.wide_residual_streams.max(1) as i32,
            wide_max_forget: model_cfg.wide_residual_max_forget,
            dsa_topk: model_cfg.dsa_topk.max(1) as i32,
            dsa_heads: model_cfg.dsa_num_heads.max(1) as i32,
            dsa_head_dim: model_cfg.dsa_head_dim.max(64) as i32,
            dsa_norm_eps,
            graph_max_kv_len: alloc.graph_max_kv_len,
            max_blocks_per_seq_cap: alloc.max_blocks_per_seq_cap,
            idx_score_stride: alloc.idx_score_stride,
        });

        Ok(Self {
            shared,
            lm_head: alloc.lm_head,
            step_io: alloc.step_io,
            scratch: alloc.scratch,
            mtp: alloc.mtp,
            spec_timer: SpecGpuTimer::default(),
            max_step_tokens: alloc.max_step_tokens,
            max_batch: alloc.max_batch,
            d_gdn_state_slots: alloc.d_gdn_state_slots,
            h_gdn_state_slots: alloc.h_gdn_state_slots,
            d_verify_out_gdn_slots: alloc.d_verify_out_gdn_slots,
            pre_kv_free_bytes: alloc.pre_kv_free_bytes,
            warmup_floor_bytes: alloc.warmup_floor_bytes,
            vision,
        })
    }

    /// Number of Gated DeltaProduct (GDP) linear-attention layers in this Mistral 5 model.
    #[inline]
    pub fn num_gdp_layers(&self) -> usize {
        self.shared.num_gdp_layers
    }

    /// Number of trunk Token-Sparse DSA attention layers in this Mistral 5 model.
    #[inline]
    pub fn num_dsa_layers(&self) -> usize {
        self.shared.num_dsa_layers
    }

    /// Copies paged DSA KV + INT8 indexer blocks across all trunk DSA layers and optional MTP3.
    pub fn copy_kv_blocks(
        &self,
        src_blocks: DevicePtr,
        dst_blocks: DevicePtr,
        num_pairs: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        self.shared.dsa_kv.copy_blocks(
            src_blocks,
            dst_blocks,
            num_pairs,
            self.shared.mtp_kv_layer.as_ref(),
            stream,
        )
    }
}
