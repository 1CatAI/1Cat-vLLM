// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Shared types, block topology & runtime state structs for Mistral 5 (NemoChonk).
// Pure safe Rust (zero unsafe, zero production unwrap/expect).

use anyhow::{Result, bail};
use onecat_ops::{DeviceBuffer, DevicePtr, OnecatKvCodec, PinnedBuf};
use onecat_weights::WeightArena;

use crate::LinearWeight;
use crate::blocks::{
    HybridGdnPool, LmHeadWeight, ModelContext, SpecGpuTimer, StepDeviceStaging, UnifiedLmHead,
    VocabParallelEmbed,
};

/// Resolved decoder-block topology pairing each mixer (`M`=GDP, `*`=DSA) with its optional
/// following FFN (`-`=Dense at `i+1`, `E`=Shortcut LatentMoE folded into checkpoint `layers.{i}`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mistral5BlockSpec {
    pub block_idx: usize,
    pub mixer_sublayer: usize,
    pub ffn_sublayer: Option<usize>,
    pub is_gdp: bool,
    pub is_moe: bool,
    pub has_ffn: bool,
    pub gdp_layer_idx: Option<usize>,
    pub dsa_layer_idx: Option<usize>,
}

/// Parses Mistral 5 `hybrid_layer_pattern` (`M`, `*`, `-`, `E`) into ordered decoder blocks
/// matching the official checkpoint layout (`blocks_of_sublayers`).
pub fn build_mistral5_blocks(pattern: &str) -> Result<Vec<Mistral5BlockSpec>> {
    if pattern.is_empty() {
        bail!("Mistral5 hybrid_layer_pattern must not be empty");
    }
    let chars: Vec<char> = pattern.chars().collect();
    let mut blocks = Vec::new();
    let mut gdp_count = 0usize;
    let mut dsa_count = 0usize;
    let mut i = 0usize;
    while i < chars.len() {
        let is_gdp = match chars[i] {
            'M' => true,
            '*' => false,
            other => {
                bail!("unexpected symbol '{other}' at index {i} of Mistral5 hybrid_layer_pattern")
            }
        };
        let (has_ffn, is_moe, ffn_sublayer, step) = match chars.get(i + 1).copied() {
            Some('E') => (true, true, Some(i), 2usize),
            Some('-') => (true, false, Some(i + 1), 2usize),
            _ => (false, false, None, 1usize),
        };
        let gdp_layer_idx = if is_gdp {
            let idx = gdp_count;
            gdp_count += 1;
            Some(idx)
        } else {
            None
        };
        let dsa_layer_idx = if !is_gdp {
            let idx = dsa_count;
            dsa_count += 1;
            Some(idx)
        } else {
            None
        };
        blocks.push(Mistral5BlockSpec {
            block_idx: blocks.len(),
            mixer_sublayer: i,
            ffn_sublayer,
            is_gdp,
            is_moe,
            has_ffn,
            gdp_layer_idx,
            dsa_layer_idx,
        });
        i += step;
    }
    Ok(blocks)
}

/// Three FP32 wide-residual connection vectors (`[num_streams]`) for one sublayer.
#[derive(Debug, Clone, Copy)]
pub(super) struct WideResLogits {
    pub(super) read: DevicePtr,
    pub(super) write: DevicePtr,
    pub(super) retention: DevicePtr,
}

/// GPU-resident weights for one Gated DeltaProduct (GDP) linear-attention mixer.
pub(super) struct Mistral5GdpWeights {
    /// Fused `[q_dim + k_dim + v_dim + out_dim, hidden_size]` FP16 projection (column-sharded).
    pub(super) wqkv_gate: DeviceBuffer,
    /// Fused `[local_v_heads + local_v_heads * rank, hidden_size]` FP16 projection.
    pub(super) w_decay_beta: DeviceBuffer,
    /// Fused `[conv_dim_local, conv_kernel]` FP16 causal conv1d filter.
    pub(super) conv1d_weight: DeviceBuffer,
    /// Optional `[conv_dim_local]` FP16 conv1d bias (null if absent).
    pub(super) conv1d_bias: DevicePtr,
    /// `[local_v_heads]` FP32 decay `A_log`.
    pub(super) a_log: DevicePtr,
    /// `[local_v_heads]` FP32 decay `dt_bias`.
    pub(super) dt_bias: DevicePtr,
    /// `[local_v_heads * v_head_dim]` FP16 per-channel gated RMSNorm weight.
    pub(super) o_norm: DevicePtr,
    /// `[hidden_size, local_out_dim]` row-sharded output projection.
    pub(super) o_proj: LinearWeight,
}

/// GPU-resident weights for one 4-head NoPE DSA lightning indexer (replicated across TP/DCP).
pub(super) struct Mistral5DsaIndexerWeights {
    pub(super) q_input_norm_w: DevicePtr,
    pub(super) q_input_norm_b: DevicePtr,
    pub(super) wq_b: LinearWeight,
    /// Fused `[idx_head_dim + idx_heads, hidden_size]` FP16 `[wk; weights_proj]`.
    pub(super) wk_weights_proj: DeviceBuffer,
    pub(super) k_norm_w: DevicePtr,
    pub(super) k_norm_b: DevicePtr,
}

/// GPU-resident weights for one Token-Sparse MQA-1 `D=256` DSA attention mixer.
pub(super) struct Mistral5DsaWeights {
    /// Fused `[local_q_heads * head_dim + 2 * head_dim, hidden_size]` FP16 `[wq; wk; wv]`.
    pub(super) wqkv: DeviceBuffer,
    /// `[hidden_size, local_q_heads * head_dim]` row-sharded output projection.
    pub(super) o_proj: LinearWeight,
    pub(super) indexer: Mistral5DsaIndexerWeights,
}

pub(super) enum Mistral5MixerWeights {
    Gdp(Mistral5GdpWeights),
    Dsa(Mistral5DsaWeights),
}

pub(super) struct Mistral5DenseFfnWeights {
    pub(super) w1: LinearWeight,
    pub(super) w2: LinearWeight,
}

/// GPU-resident weights for one Shortcut LatentMoE (512E MXFP4/NVFP4 + Clamped-ReLU2 shared expert).
pub(super) struct Mistral5LatentMoEWeights {
    /// `[num_streams]` FP32 shortcut wide-residual read logits (null in single-stream MTP).
    pub(super) shortcut_read_logit: DevicePtr,
    /// `[hidden_size]` FP16 shortcut pre-norm weight.
    pub(super) shortcut_norm: DevicePtr,
    /// `[num_experts, hidden_size]` FP16 replicated router gate weight.
    pub(super) gate_weight: DevicePtr,
    /// Optional `[num_experts]` FP32 load-balancing router biases (score space).
    pub(super) router_biases: DevicePtr,
    /// `[latent_local, hidden_size]` column-sharded down-projection.
    pub(super) down_proj: LinearWeight,
    /// `[latent_dim]` FP16 replicated latent RMSNorm weight.
    pub(super) routed_norm: DevicePtr,
    /// `[hidden_size, latent_local]` row-sharded up-projection (fused with `shared_w2` AllReduce).
    pub(super) up_proj: LinearWeight,
    pub(super) shared_w1: LinearWeight,
    pub(super) shared_w2: LinearWeight,
    /// QPN-prepacked routed expert matrices (`scale_mode`: 0=MXFP4, 1=NVFP4).
    pub(super) w1_qcodes: DevicePtr,
    pub(super) w1_qscales: DevicePtr,
    pub(super) w1_gscales: DevicePtr,
    pub(super) w2_qcodes: DevicePtr,
    pub(super) w2_qscales: DevicePtr,
    pub(super) w2_gscales: DevicePtr,
    pub(super) scale_mode: i32,
    /// Owned device buffers for prepacked QPN copies and/or computed MXFP4 `gscales_out`.
    pub(super) _owned_bufs: Vec<DeviceBuffer>,
}

pub(super) enum Mistral5FfnWeights {
    None,
    Dense(Mistral5DenseFfnWeights),
    LatentMoE(Box<Mistral5LatentMoEWeights>),
}

pub(super) struct Mistral5BlockWeights {
    pub(super) spec: Mistral5BlockSpec,
    pub(super) attn_conn: WideResLogits,
    pub(super) attn_norm: DevicePtr,
    pub(super) mixer: Mistral5MixerWeights,
    pub(super) ffn_conn: Option<WideResLogits>,
    pub(super) ffn_norm: DevicePtr,
    pub(super) ffn: Mistral5FfnWeights,
}

/// Built-in 1-layer sequential MTP3 (`depth=3`) weights (single-stream residual).
pub(super) struct Mistral5MtpWeights {
    pub(super) norm_e: DevicePtr,
    pub(super) norm_h: DevicePtr,
    pub(super) norm: DevicePtr,
    pub(super) eh_proj: LinearWeight,
    pub(super) attn_norm: DevicePtr,
    pub(super) dsa: Mistral5DsaWeights,
    pub(super) ffn_norm: DevicePtr,
    pub(super) moe: Mistral5LatentMoEWeights,
}

/// Complete rank-local GPU weight set for Mistral 5.
pub(super) struct Mistral5Weights {
    pub(super) _arena: WeightArena,
    pub(super) embed: VocabParallelEmbed,
    pub(super) wide_readout_logit: DevicePtr,
    pub(super) final_norm: DevicePtr,
    pub(super) lm_head_weight: LmHeadWeight,
    pub(super) lm_head_sharded: bool,
    pub(super) vocab_local: i32,
    pub(super) vocab_offset: i32,
    pub(super) blocks: Vec<Mistral5BlockWeights>,
    pub(super) mtp: Option<Mistral5MtpWeights>,
}

/// Per-layer DCP-sharded paged KV + INT8 DSA indexer key cache buffers.
pub(super) struct Mistral5DsaKvLayer {
    pub(super) k_cache: DeviceBuffer,
    pub(super) v_cache: DeviceBuffer,
    pub(super) k_scales: Option<DeviceBuffer>,
    pub(super) v_scales: Option<DeviceBuffer>,
    pub(super) idx_k_cache_i8: DeviceBuffer,
    pub(super) idx_k_scales_fp32: DeviceBuffer,
}

/// Pool of all 8 trunk DSA layers' DCP-sharded KV + indexer key caches.
pub(super) struct Mistral5DsaKvPool {
    pub(super) kv_codec: OnecatKvCodec,
    pub(super) block_size: i32,
    pub(super) dcp_size: usize,
    pub(super) dcp_rank: usize,
    pub(super) usable_virtual_blocks: usize,
    pub(super) virtual_dummy_block: i32,
    pub(super) phys_blocks: usize,
    pub(super) phys_dummy_block: i32,
    pub(super) kv_bytes_per_block: usize,
    pub(super) kv_scale_bytes_per_block: usize,
    pub(super) idx_k_bytes_per_block: usize,
    pub(super) idx_s_bytes_per_block: usize,
    pub(super) layers: Vec<Mistral5DsaKvLayer>,
}

/// Runtime scratch buffers for all 40 blocks + DSA indexer + DCP + LatentMoE (zero runtime alloc).
pub(super) struct Mistral5Scratch {
    pub(super) d_hidden: DeviceBuffer,
    pub(super) d_streams: DeviceBuffer,
    pub(super) d_norm1: DeviceBuffer,
    pub(super) d_norm2: DeviceBuffer,
    pub(super) d_update: DeviceBuffer,
    pub(super) d_update_tmp: DeviceBuffer,
    pub(super) d_qkv_gate: DeviceBuffer,
    pub(super) d_decay_beta: DeviceBuffer,
    pub(super) d_conv_scratch: DeviceBuffer,
    pub(super) d_gdp_out: DeviceBuffer,
    pub(super) d_o_f32: DeviceBuffer,
    pub(super) d_dsa_qkv: DeviceBuffer,
    pub(super) d_dsa_q_ag: DeviceBuffer,
    pub(super) d_dsa_out_local: DeviceBuffer,
    pub(super) d_dsa_lse_local: DeviceBuffer,
    pub(super) d_dsa_out_ag: DeviceBuffer,
    pub(super) d_dsa_lse_ag: DeviceBuffer,
    pub(super) d_dsa_out: DeviceBuffer,
    pub(super) d_idx_q_in: DeviceBuffer,
    pub(super) d_idx_q: DeviceBuffer,
    pub(super) d_idx_kw: DeviceBuffer,
    pub(super) d_idx_q_weights: DeviceBuffer,
    pub(super) d_idx_scores: DeviceBuffer,
    pub(super) d_idx_owned_lb: DeviceBuffer,
    pub(super) d_idx_owned_counts: DeviceBuffer,
    pub(super) d_idx_pairs_local: DeviceBuffer,
    pub(super) d_idx_pairs_ag: DeviceBuffer,
    pub(super) d_idx_topk: DeviceBuffer,
    pub(super) idx_score_stride: usize,
    pub(super) idx_score_chunk_rows: usize,
    pub(super) idx_max_owned_blocks: usize,
    pub(super) d_ffn_inter: DeviceBuffer,
    pub(super) d_latent_local: DeviceBuffer,
    pub(super) d_latent_full: DeviceBuffer,
    pub(super) d_moe_out: DeviceBuffer,
    pub(super) d_moe_normed: DeviceBuffer,
    pub(super) d_router_logits: DeviceBuffer,
    pub(super) d_topk_ids: DeviceBuffer,
    pub(super) d_topk_weights: DeviceBuffer,
    pub(super) d_workspace: DeviceBuffer,
}

/// Built-in 1-layer sequential MTP3 (`depth=3`) runtime state & staging buffers.
pub(super) struct Mistral5MtpState {
    pub(super) steps: usize,
    pub(super) max_batch: usize,
    pub(super) capture_k: usize,
    pub(super) kv_layer: Mistral5DsaKvLayer,
    /// `[max_mtp_slots, hidden_size]` FP16 last committed target hidden states.
    pub(super) d_hidden_slots: DeviceBuffer,
    /// `[max_mtp_slots]` INT32 pre-computed `draft_0` token IDs per sequence slot.
    pub(super) d_draft0_tokens: DeviceBuffer,
    /// `[max_step_tokens, 2 * hidden_size]` FP16 `[norm_e(e), norm_h(h)]` input to `mtp_linear`.
    pub(super) d_eh_cat: DeviceBuffer,
    /// `[max_step_tokens, hidden_size]` FP16 single-stream hidden state.
    pub(super) d_x: DeviceBuffer,
    /// `[max_step_tokens, hidden_size]` FP16 single-stream residual.
    pub(super) d_res: DeviceBuffer,
    /// `[max_batch, hidden_size]` FP16 draft step input/output hidden buffers.
    pub(super) d_draft_h_in: DeviceBuffer,
    pub(super) d_draft_h_out: DeviceBuffer,
    /// `[max_batch * (K + 1), hidden_size]` FP16 saved target verify post-norm hidden states.
    pub(super) d_verify_hidden: DeviceBuffer,
    pub(super) d_draft_tokens_in: DeviceBuffer,
    pub(super) d_draft_tokens_out: DeviceBuffer,
    pub(super) h_draft_tokens_out: PinnedBuf<i32>,
    pub(super) d_verify_tokens_out: DeviceBuffer,
    pub(super) h_verify_tokens_out: PinnedBuf<i32>,
    pub(super) d_round_meta: DeviceBuffer,
    pub(super) h_round_meta: PinnedBuf<i32>,
    pub(super) d_sync_meta: DeviceBuffer,
    pub(super) h_sync_meta: PinnedBuf<i32>,
    pub(super) sync_launched_in_round: bool,
}

/// Full rank-local Mistral 5 (`NemoChonk`) execution engine implementing `ModelRunner`.
pub struct Mistral5Rank {
    pub(super) ctx: ModelContext,
    pub(super) weights: Mistral5Weights,
    pub(super) gdn_pool: HybridGdnPool,
    pub(super) dsa_kv: Mistral5DsaKvPool,
    pub(super) lm_head: UnifiedLmHead,
    pub(super) step_io: StepDeviceStaging,
    pub(super) scratch: Mistral5Scratch,
    pub(super) mtp: Option<Mistral5MtpState>,
    pub(super) spec_timer: SpecGpuTimer,

    // Geometry constants
    pub(super) num_gdp_layers: usize,
    pub(super) num_dsa_layers: usize,
    pub(super) dcp_size: usize,
    pub(super) dcp_rank: usize,
    pub(super) local_q_heads: i32,
    pub(super) head_dim: i32,
    pub(super) local_k_heads: i32,
    pub(super) local_v_heads: i32,
    pub(super) gdp_k_dim: i32,
    pub(super) gdp_v_dim: i32,
    pub(super) gdp_rank: i32,
    pub(super) gdp_conv_kernel: i32,
    pub(super) gdp_conv_dim_local: i32,
    pub(super) num_experts: i32,
    pub(super) top_k: i32,
    pub(super) moe_latent_dim: i32,
    pub(super) moe_latent_local: i32,
    pub(super) moe_inter_local: i32,
    pub(super) shared_inter_local: i32,
    pub(super) dense_inter_local: i32,
    pub(super) moe_routed_scale: f32,
    pub(super) moe_clamp_limit: f32,
    pub(super) wide_streams: i32,
    pub(super) wide_max_forget: f32,
    pub(super) dsa_topk: i32,
    pub(super) dsa_heads: i32,
    pub(super) dsa_head_dim: i32,
    pub(super) dsa_norm_eps: f32,
    pub(super) graph_max_kv_len: i32,
    pub(super) max_step_tokens: usize,
    pub(super) max_batch: usize,

    // Physical GDN/GDP state slot staging (decoupled logical -> physical mapping)
    pub(super) d_gdn_state_slots: DeviceBuffer,
    pub(super) h_gdn_state_slots: PinnedBuf<i32>,
    pub(super) d_verify_out_gdn_slots: DeviceBuffer,
}
