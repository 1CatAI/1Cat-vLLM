// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Shared types, block topology & runtime state structs for Mistral 5 (NemoChonk).
// Pure safe Rust (zero unsafe, zero production unwrap/expect).

use std::sync::{Arc, OnceLock};

use anyhow::{Result, bail};
use onecat_ops::{DeviceBuffer, DevicePtr, Event, OnecatKvCodec, PinnedBuf};
use onecat_weights::WeightArena;

use onecat_plan::ModelConfig;

use crate::blocks::{
    HybridGdnPool, LmHeadWeight, ModelContext, SpecGpuTimer, StepDeviceStaging, UnifiedLmHead,
    VocabParallelEmbed,
};
use crate::{DraftTopKDist, LinearWeight};

use super::m8_pack::{PackedDsaFusedM8, PackedFp16M8};
use super::mtp_stochastic::MtpStochasticScratch;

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
    /// Fused `[q_dim + k_dim + v_dim + out_dim + decay + beta, hidden_size]` FP16 projection.
    pub(super) wqkv_gate: DeviceBuffer,
    /// Optional exact-FP16 M8-packed `wqkv_gate` for `1 <= M <= 32` decode/verify.
    pub(super) wqkv_gate_m8: Option<PackedFp16M8>,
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
    /// Optional exact-FP16 M8-packed `o_proj` for `1 <= M <= 32` decode/verify.
    pub(super) o_proj_m8: Option<PackedFp16M8>,
}

/// GPU-resident weights for one 4-head NoPE DSA lightning indexer (replicated across TP/DCP).
pub(super) struct Mistral5DsaIndexerWeights {
    pub(super) q_input_norm_w: DevicePtr,
    pub(super) q_input_norm_b: DevicePtr,
    pub(super) wq_b: LinearWeight,
    pub(super) wq_b_m8: Option<PackedFp16M8>,
    /// Fused `[idx_head_dim + idx_heads, hidden_size]` FP16 `[wk; weights_proj]`.
    pub(super) wk_weights_proj: DeviceBuffer,
    pub(super) k_norm_w: DevicePtr,
    pub(super) k_norm_b: DevicePtr,
}

/// GPU-resident weights for one Token-Sparse MQA-1 `D=256` DSA attention mixer.
pub(super) struct Mistral5DsaWeights {
    /// Fused `[local_q_heads * head_dim + 2 * head_dim, hidden_size]` FP16 `[wq; wk; wv]`.
    pub(super) wqkv: DeviceBuffer,
    /// Optional 4-way exact-FP16 M8-packed `[wq, wkv, idx_wk, idx_wproj]` split projection (`M<=32`).
    pub(super) wqkv_idx_m8: Option<PackedDsaFusedM8>,
    /// `[hidden_size, local_q_heads * head_dim]` row-sharded output projection.
    pub(super) o_proj: LinearWeight,
    pub(super) o_proj_m8: Option<PackedFp16M8>,
    pub(super) indexer: Mistral5DsaIndexerWeights,
}

pub(super) enum Mistral5MixerWeights {
    Gdp(Mistral5GdpWeights),
    Dsa(Mistral5DsaWeights),
}

pub(super) struct Mistral5DenseFfnWeights {
    pub(super) w1: LinearWeight,
    pub(super) w1_m8: Option<PackedFp16M8>,
    pub(super) w2: LinearWeight,
    pub(super) w2_m8: Option<PackedFp16M8>,
}

/// TP-replicated `down_proj` FP16 weight + exact-FP16 M8-packed copies initialized once in
/// `warmup_comm` (lock-free atomic read on every MoE decode/verify step).
pub(super) struct DownProjRepCache {
    pub(super) rep: DeviceBuffer,
    pub(super) rep_m8: Option<PackedFp16M8>,
    pub(super) down_gate_m8: Option<PackedFp16M8>,
    /// Optional 3-way N-split dual-A `[down_proj_rep, gate (FP32), shared_w1 (ClampedRelu2)]` M8.
    pub(super) down_gate_shared_m8: Option<PackedFp16M8>,
}

/// GPU-resident weights for one Shortcut LatentMoE (512E MXFP4/NVFP4 + Clamped-ReLU2 shared expert).
pub(super) struct Mistral5LatentMoEWeights {
    /// `[num_streams]` FP32 shortcut wide-residual read logits (null in single-stream MTP).
    pub(super) shortcut_read_logit: DevicePtr,
    /// `[hidden_size]` FP16 shortcut pre-norm weight.
    pub(super) shortcut_norm: DevicePtr,
    /// `[num_experts, hidden_size]` FP16 replicated router gate weight.
    pub(super) gate_weight: DevicePtr,
    /// Optional exact-FP16 M8-packed `gate_weight` (`out_fp32`) for `1 <= M <= 32`.
    pub(super) gate_m8: Option<PackedFp16M8>,
    /// Optional `[num_experts]` FP32 load-balancing router biases (score space).
    pub(super) router_biases: DevicePtr,
    /// `[latent_local, hidden_size]` column-sharded down-projection.
    pub(super) down_proj: LinearWeight,
    /// TP-replicated `down_proj` + fused `[down_proj_rep (FP16), gate (FP32)]` M8 cache populated
    /// once during `warmup_comm` before any concurrent Mini-PD Prefill Lane execution.
    pub(super) down_rep_cache: OnceLock<DownProjRepCache>,
    /// `[latent_dim]` FP16 replicated latent RMSNorm weight.
    pub(super) routed_norm: DevicePtr,
    /// `[hidden_size, latent_local]` row-sharded up-projection (fused with `shared_w2` AllReduce).
    pub(super) up_proj: LinearWeight,
    /// Optional exact-FP16 M8-packed `up_proj` (`beta=1.0`, strided A) for `1 <= M <= 32`.
    pub(super) up_proj_m8: Option<PackedFp16M8>,
    pub(super) shared_w1: LinearWeight,
    pub(super) shared_w1_m8: Option<PackedFp16M8>,
    pub(super) shared_w2: LinearWeight,
    pub(super) shared_w2_m8: Option<PackedFp16M8>,
    /// Optional K-concatenated `[shared_w2, up_proj, zero_pad]` M8 weight for single-launch `1<=M<=32`.
    pub(super) shared_up_m8: Option<PackedFp16M8>,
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
    pub(super) eh_proj_m8: Option<PackedFp16M8>,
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
    pub(super) lm_head_m8: Option<PackedFp16M8>,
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
    pub(super) d_conv_scratch: DeviceBuffer,
    pub(super) d_gdp_out: DeviceBuffer,
    pub(super) d_o_f32: DeviceBuffer,
    pub(super) d_dsa_qkv: DeviceBuffer,
    pub(super) d_dsa_q_ag: DeviceBuffer,
    pub(super) d_dsa_out_local: DeviceBuffer,
    pub(super) d_dsa_out_ag: DeviceBuffer,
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

/// Geometry inputs for allocating either Main Path or Mini-PD Prefill Lane `Mistral5Scratch`.
#[derive(Debug, Clone, Copy)]
pub(super) struct Mistral5ScratchCfg {
    pub(super) tp: usize,
    pub(super) dcp: usize,
    pub(super) max_tokens: usize,
    pub(super) max_batch: usize,
    pub(super) max_bt: usize,
    pub(super) idx_stride: usize,
    pub(super) gdp_conv_dim: usize,
    pub(super) hidden_size: usize,
    pub(super) wide_streams: usize,
    pub(super) local_q_heads: usize,
    pub(super) local_kv_heads: usize,
    pub(super) head_dim: usize,
    pub(super) local_v_heads: usize,
    pub(super) gdp_v_dim: usize,
    pub(super) gdp_rank: usize,
    pub(super) dsa_heads: usize,
    pub(super) dsa_head_dim: usize,
    pub(super) dsa_topk: usize,
    pub(super) num_experts: usize,
    pub(super) top_k: usize,
    pub(super) moe_latent_dim: usize,
    pub(super) moe_latent_local: usize,
    pub(super) moe_inter_local: usize,
    pub(super) ffn_inter_local: usize,
}

impl Mistral5ScratchCfg {
    pub(super) fn from_model_cfg(
        cfg: &ModelConfig,
        dims: [usize; 7],
        local_kv_heads: usize,
    ) -> Self {
        let [
            tp,
            dcp,
            max_tokens,
            max_batch,
            max_bt,
            idx_stride,
            gdp_conv_dim,
        ] = dims;
        Self {
            tp,
            dcp,
            max_tokens,
            max_batch,
            max_bt,
            idx_stride,
            gdp_conv_dim,
            hidden_size: cfg.hidden_size.max(1),
            wide_streams: cfg.wide_residual_streams.max(1),
            local_q_heads: (cfg.num_attention_heads / tp).max(1),
            local_kv_heads,
            head_dim: cfg.head_dim.max(1),
            local_v_heads: (cfg.linear_num_value_heads / tp).max(1),
            gdp_v_dim: cfg.linear_value_head_dim.max(1),
            gdp_rank: cfg.gdp_householder_rank.max(1),
            dsa_heads: cfg.dsa_num_heads.max(1),
            dsa_head_dim: cfg.dsa_head_dim.max(64),
            dsa_topk: cfg.dsa_topk.max(1),
            num_experts: cfg.num_experts.max(1),
            top_k: cfg.num_experts_per_tok.max(1),
            moe_latent_dim: cfg.moe_latent_dim.max(1),
            moe_latent_local: (cfg.moe_latent_dim.max(1) / tp).max(1),
            moe_inter_local: (cfg.moe_intermediate_size / tp).max(1),
            ffn_inter_local: (cfg.intermediate_size / tp)
                .max(cfg.shared_expert_intermediate_size / tp)
                .max(1),
        }
    }
}

/// Built-in 1-layer sequential MTP3 (`depth=3`) Main-Path runtime state & staging buffers.
/// The shared FP16 KV + INT8 indexer layer lives in `Mistral5Shared::mtp_kv_layer` so Main Path
/// and Same-GPU Mini-PD Prefill Lane populate disjoint positions safely in parallel.
pub(super) struct Mistral5MtpState {
    pub(super) steps: usize,
    pub(super) max_batch: usize,
    pub(super) capture_k: usize,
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
    /// Contiguous `[draft_out_cap + verify_out_cap]` INT32 output buffer matching
    /// `onecat_mtp_greedy_prep_sync` layout (`[0..draft_out_cap]` drafts, `[draft_out_cap..]` verify).
    pub(super) draft_out_cap: usize,
    pub(super) d_round_out: DeviceBuffer,
    pub(super) h_round_out: PinnedBuf<i32>,
    pub(super) d_round_meta: DeviceBuffer,
    pub(super) h_round_meta: PinnedBuf<i32>,
    pub(super) d_sync_meta: DeviceBuffer,
    pub(super) h_sync_meta: PinnedBuf<i32>,
    pub(super) verify_lm_done_ev: Event,
    pub(super) verify_done_ev: Event,
    /// Events & inflight guard for overlapping non-greedy draft D2H on `copy_stream` with Verify.
    pub(super) draft_done_ev: Event,
    pub(super) draft_d2h_done_ev: Event,
    pub(super) draft_d2h_inflight: bool,
    pub(super) sync_launched_in_round: bool,
    /// Per-row dirty-column high-water mark & host shadow for delta `d_block_table` uploads.
    /// Invariant: `d_block_table[r * dst_stride + c] == -1` for all `c >= bt_dirty_cols[r]`.
    pub(super) bt_dirty_cols: Vec<usize>,
    pub(super) bt_shadow: Vec<Vec<i32>>,
    pub(super) bt_shadow_valid: Vec<bool>,
    /// Cached `(eff_b, k1)` currently resident in `step_io.d_token_to_seq`.
    pub(super) last_t2s_key: Option<(usize, usize)>,
    /// Lazy scratch & last-round Top-32 draft distribution for lossless stochastic drafting (`T > 0`).
    pub(super) stochastic: Option<MtpStochasticScratch>,
    pub(super) last_draft_dist: Option<DraftTopKDist>,
}

impl Mistral5MtpState {
    /// Marks flat `upload_step` block-table writes and invalidates cached `d_token_to_seq`.
    pub(super) fn invalidate_after_flat_bt_write(&mut self, written: usize, dst_stride: usize) {
        self.sync_launched_in_round = false;
        self.last_t2s_key = None;
        self.bt_shadow_valid.fill(false);
        if dst_stride == 0 {
            return;
        }
        for (r, dirty) in self.bt_dirty_cols.iter_mut().enumerate() {
            let start = r * dst_stride;
            if written <= start {
                break;
            }
            *dirty = (*dirty).max((written - start).min(dst_stride));
        }
    }

    /// Marks strided `prepare_decode_graph_{capture,replay}` writes and invalidates `d_token_to_seq`.
    pub(super) fn invalidate_after_strided_bt_write(
        &mut self,
        actual_b: usize,
        bucket_size: usize,
        active_cols: usize,
    ) {
        self.sync_launched_in_round = false;
        self.last_t2s_key = None;
        self.bt_shadow_valid.fill(false);
        let n = bucket_size.min(self.bt_dirty_cols.len());
        let act = actual_b.min(n);
        self.bt_dirty_cols[..act].fill(active_cols);
        self.bt_dirty_cols[act..n].fill(1);
    }
}

impl Drop for Mistral5MtpState {
    fn drop(&mut self) {
        if self.draft_d2h_inflight {
            let _ = self.draft_d2h_done_ev.sync();
            self.draft_d2h_inflight = false;
        }
    }
}

/// Strips trailing `-1` sentinels from a host `block_table` row so active-prefix uploads ignore
/// padding slots beyond the sequence's live pages.
#[inline]
pub(super) fn trim_trailing_neg_one(row: &[i32]) -> &[i32] {
    let mut end = row.len();
    while end > 0 && row[end - 1] == -1 {
        end -= 1;
    }
    &row[..end]
}

/// Computes the minimal `[start, end)` column span to H2D-upload for one `block_table` row so
/// `d_block_table[row, 0..dst_stride]` matches `new_row` padded with `-1` up to `dst_stride`.
pub(super) fn compute_bt_row_delta(
    prev_shadow: Option<&[i32]>,
    prev_dirty: usize,
    new_row: &[i32],
    dst_stride: usize,
) -> (usize, usize) {
    let new_len = new_row.len().min(dst_stride);
    let Some(shadow) = prev_shadow else {
        return (0, new_len.max(prev_dirty).min(dst_stride));
    };
    let total = new_len.max(shadow.len()).max(prev_dirty).min(dst_stride);
    let at = |s: &[i32], i: usize| s.get(i).copied().unwrap_or(-1);
    let mut first = 0usize;
    while first < total && at(new_row, first) == at(shadow, first) {
        first += 1;
    }
    if first == total {
        return (0, 0);
    }
    let mut last = total;
    while last > first && at(new_row, last - 1) == at(shadow, last - 1) {
        last -= 1;
    }
    (first, last)
}

/// Thread-safe read-only weights, KV arenas & GDP pool shared between `Mistral5Rank` (Main Path)
/// and `Mistral5PrefillLaneRunner` (Same-GPU Mini-PD Prefill Lane) via `Arc<Mistral5Shared>`.
pub(super) struct Mistral5Shared {
    pub(super) ctx: ModelContext,
    pub(super) weights: Mistral5Weights,
    pub(super) gdn_pool: HybridGdnPool,
    pub(super) dsa_kv: Mistral5DsaKvPool,
    pub(super) mtp_kv_layer: Option<Mistral5DsaKvLayer>,
    pub(super) num_gdp_layers: usize,
    pub(super) num_dsa_layers: usize,
    pub(super) dcp_size: usize,
    pub(super) dcp_rank: usize,
    pub(super) local_q_heads: i32,
    pub(super) local_kv_heads: usize,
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
    pub(super) max_blocks_per_seq_cap: usize,
    pub(super) idx_score_stride: usize,
}

impl Mistral5Shared {
    pub(super) fn scratch_cfg(&self, max_tokens: usize, max_batch: usize) -> Mistral5ScratchCfg {
        Mistral5ScratchCfg {
            tp: self.ctx.tp_size.max(1),
            dcp: self.dcp_size.max(1),
            max_tokens,
            max_batch,
            max_bt: self.max_blocks_per_seq_cap,
            idx_stride: self.idx_score_stride,
            gdp_conv_dim: self.gdp_conv_dim_local.max(1) as usize,
            hidden_size: self.ctx.hidden_size.max(1) as usize,
            wide_streams: self.wide_streams.max(1) as usize,
            local_q_heads: self.local_q_heads.max(1) as usize,
            local_kv_heads: self.local_kv_heads.max(1),
            head_dim: self.head_dim.max(1) as usize,
            local_v_heads: self.local_v_heads.max(1) as usize,
            gdp_v_dim: self.gdp_v_dim.max(1) as usize,
            gdp_rank: self.gdp_rank.max(1) as usize,
            dsa_heads: self.dsa_heads.max(1) as usize,
            dsa_head_dim: self.dsa_head_dim.max(64) as usize,
            dsa_topk: self.dsa_topk.max(1) as usize,
            num_experts: self.num_experts.max(1) as usize,
            top_k: self.top_k.max(1) as usize,
            moe_latent_dim: self.moe_latent_dim.max(1) as usize,
            moe_latent_local: self.moe_latent_local.max(1) as usize,
            moe_inter_local: self.moe_inter_local.max(1) as usize,
            ffn_inter_local: self.dense_inter_local.max(self.shared_inter_local).max(1) as usize,
        }
    }
}

/// Projection dimensions for estimating & packing static exact-FP16 M8 weights.
#[derive(Debug, Clone, Copy)]
pub(super) struct StaticM8Dims {
    pub(super) tp: usize,
    pub(super) rank: usize,
    pub(super) hidden: i32,
    pub(super) dsa_q_dim: i32,
    pub(super) dsa_kv_dim: i32,
    pub(super) idx_dim: i32,
    pub(super) idx_heads: i32,
    pub(super) num_experts: i32,
    pub(super) latent_dim: i32,
    pub(super) shared_loc: i32,
}

impl StaticM8Dims {
    pub(super) fn from_model_cfg(cfg: &ModelConfig, tp_size: usize, rank: usize) -> Self {
        let tp = tp_size.max(1);
        let head_dim = cfg.head_dim.max(1) as i32;
        Self {
            tp,
            rank,
            hidden: cfg.hidden_size.max(1) as i32,
            dsa_q_dim: ((cfg.num_attention_heads / tp).max(1) as i32) * head_dim,
            dsa_kv_dim: 2 * head_dim,
            idx_dim: cfg.dsa_head_dim.max(64) as i32,
            idx_heads: cfg.dsa_num_heads.max(1) as i32,
            num_experts: cfg.num_experts.max(1) as i32,
            latent_dim: cfg.moe_latent_dim.max(1) as i32,
            shared_loc: (cfg.shared_expert_intermediate_size / tp).max(1) as i32,
        }
    }

    pub(super) fn from_shared(sh: &Mistral5Shared) -> Self {
        Self {
            tp: sh.ctx.tp_size.max(1),
            rank: sh.ctx.rank,
            hidden: sh.ctx.hidden_size.max(1),
            dsa_q_dim: sh.local_q_heads.max(1) * sh.head_dim.max(1),
            dsa_kv_dim: 2 * sh.head_dim.max(1),
            idx_dim: sh.dsa_head_dim.max(64),
            idx_heads: sh.dsa_heads.max(1),
            num_experts: sh.num_experts.max(1),
            latent_dim: sh.moe_latent_dim.max(1),
            shared_loc: sh.shared_inter_local.max(1),
        }
    }
}

/// Zero-copy borrowed execution view uniting shared weights/arenas with per-lane private scratch
/// (`Mistral5Rank` sets `allow_fused_1stage_ar = true`; `Mistral5PrefillLaneRunner` sets `false`).
pub(super) struct Mistral5ExecView<'a> {
    pub(super) shared: &'a Mistral5Shared,
    pub(super) scratch: &'a Mistral5Scratch,
    pub(super) step_io: &'a StepDeviceStaging,
    pub(super) d_gdn_state_slots: &'a DeviceBuffer,
    pub(super) d_embed_local_ids: Option<&'a DeviceBuffer>,
    pub(super) allow_fused_1stage_ar: bool,
}

/// All rank-local runtime buffers, state pools, KV caches, and optional MTP3 state for Mistral 5.
pub(super) struct Mistral5RuntimeAlloc {
    pub(super) gdn_pool: HybridGdnPool,
    pub(super) dsa_kv: Mistral5DsaKvPool,
    pub(super) mtp_kv_layer: Option<Mistral5DsaKvLayer>,
    pub(super) lm_head: UnifiedLmHead,
    pub(super) step_io: StepDeviceStaging,
    pub(super) scratch: Mistral5Scratch,
    pub(super) mtp: Option<Mistral5MtpState>,
    pub(super) local_kv_heads: usize,
    pub(super) graph_max_kv_len: i32,
    pub(super) max_blocks_per_seq_cap: usize,
    pub(super) idx_score_stride: usize,
    pub(super) max_step_tokens: usize,
    pub(super) max_batch: usize,
    pub(super) d_gdn_state_slots: DeviceBuffer,
    pub(super) h_gdn_state_slots: PinnedBuf<i32>,
    pub(super) d_verify_out_gdn_slots: DeviceBuffer,
    pub(super) pre_kv_free_bytes: usize,
    pub(super) warmup_floor_bytes: usize,
}

/// Full rank-local Mistral 5 (`NemoChonk`) execution engine implementing `ModelRunner`.
pub struct Mistral5Rank {
    pub(super) shared: Arc<Mistral5Shared>,
    pub(super) lm_head: UnifiedLmHead,
    pub(super) step_io: StepDeviceStaging,
    pub(super) scratch: Mistral5Scratch,
    pub(super) mtp: Option<Mistral5MtpState>,
    pub(super) spec_timer: SpecGpuTimer,
    pub(super) max_step_tokens: usize,
    pub(super) max_batch: usize,
    // Physical GDN/GDP state slot staging (decoupled logical -> physical mapping)
    pub(super) d_gdn_state_slots: DeviceBuffer,
    pub(super) h_gdn_state_slots: PinnedBuf<i32>,
    pub(super) d_verify_out_gdn_slots: DeviceBuffer,
    // Saved pre-KV free VRAM & post-warmup floor for TP-lockstep warmup_comm gates.
    pub(super) pre_kv_free_bytes: usize,
    pub(super) warmup_floor_bytes: usize,
    pub(super) vision: super::vision::Mistral5VisionState,
}

impl Mistral5Rank {
    #[inline]
    pub(super) fn exec_view(&self) -> Mistral5ExecView<'_> {
        Mistral5ExecView {
            shared: &self.shared,
            scratch: &self.scratch,
            step_io: &self.step_io,
            d_gdn_state_slots: &self.d_gdn_state_slots,
            d_embed_local_ids: None,
            allow_fused_1stage_ar: true,
        }
    }
}
