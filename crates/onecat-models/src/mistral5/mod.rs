// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Mistral 5 (NemoChonk) Rank Runner Module & Constructor.
// Pure safe Rust (zero unsafe, zero production unwrap/expect).

mod buffers;
mod dsa;
mod layers;
mod m8_pack;
mod moe;
mod mtp;
mod mtp_sync;
mod prefill_lane;
mod runner;
pub mod types;
mod weights;

#[cfg(test)]
mod tests;

use std::sync::Arc;

use anyhow::{Result, bail, ensure};
use onecat_ops::{DevicePtr, OnecatStream, Session};
use onecat_plan::{LayerKind, ModelConfig, SM70ExecutionPlan};
use onecat_weights::WeightArena;

use crate::blocks::{ModelContext, SpecGpuTimer};

use types::Mistral5Shared;
pub use types::{Mistral5BlockSpec, Mistral5Rank, build_mistral5_blocks};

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
        ensure!(rank < tp, "Mistral5 rank {rank} >= tp_size {tp}");
        ensure!(
            model_cfg.hidden_size > 0,
            "Mistral5 hidden_size must be positive"
        );
        ensure!(
            model_cfg.num_attention_heads > 0 && model_cfg.num_attention_heads.is_multiple_of(tp),
            "Mistral5 num_attention_heads ({}) must be divisible by tp_size ({tp})",
            model_cfg.num_attention_heads
        );

        let pattern = resolve_hybrid_pattern(model_cfg)?;
        let blocks = build_mistral5_blocks(&pattern)?;
        let num_gdp_layers = blocks.iter().filter(|b| b.is_gdp).count();
        let num_dsa_layers = blocks.iter().filter(|b| !b.is_gdp).count();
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

        let stream = sess.compute_stream();
        let weights =
            weights::load_mistral5_weights(sess, arena, model_cfg, plan, &blocks, rank, stream)?;
        let alloc = buffers::alloc_mistral5_runtime(
            sess,
            model_cfg,
            plan,
            &weights,
            num_gdp_layers,
            num_dsa_layers,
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
