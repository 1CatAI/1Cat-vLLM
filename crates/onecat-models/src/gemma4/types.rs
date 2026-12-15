// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Gemma 4 Architecture Metadata, Layer Plan (YOCO KV Sharing, K=V,
// Double-Wide MLP), Exact FP64 Proportional RoPE Table Builder, and Weight Structs.
//
// Zero unsafe. Zero external JSON deps (self-contained flat JSON parser for `gemma4.meta_json`).

use anyhow::{Result, bail};
use onecat_ops::{DevicePtr, OnecatQuantLayout};
use onecat_plan::ModelConfig;
use onecat_weights::WeightArena;

use crate::LinearWeight;
use crate::blocks::DenseMlpWeights;

/// Attention layer geometry class in Gemma 4 (`sliding_attention` vs `full_attention`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gemma4AttnKind {
    Sliding,
    Full,
}

/// Complete Gemma 4 runtime metadata loaded from `.1cw` replicated tensor `gemma4.meta_json`
/// (with deterministic fallback inferred from `WeightArena` + `ModelConfig`).
#[derive(Debug, Clone, PartialEq)]
pub struct Gemma4Meta {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub num_global_key_value_heads: usize,
    pub head_dim: usize,
    pub global_head_dim: usize,
    pub intermediate_size: usize,
    pub rms_norm_eps: f32,
    pub tie_word_embeddings: bool,
    pub sliding_window: usize,
    pub layer_types: Vec<Gemma4AttnKind>,
    pub attention_k_eq_v: bool,
    pub num_kv_shared_layers: usize,
    pub use_double_wide_mlp: bool,
    pub attn_logit_softcapping: Option<f32>,
    pub final_logit_softcapping: Option<f32>,
    pub rope_theta_sliding: f64,
    pub partial_rotary_factor_sliding: f64,
    pub rope_theta_full: f64,
    pub partial_rotary_factor_full: f64,
    pub enable_moe_block: bool,
    pub num_experts: usize,
    pub top_k_experts: usize,
    pub moe_intermediate_size: usize,
    pub moe_per_expert_scale_folded_in_w2: bool,
    pub hidden_size_per_layer_input: usize,
    pub vocab_size_per_layer_input: usize,
    pub use_bidirectional_vision_attention: bool,
    pub has_mtp: bool,
    pub mtp_num_layers: usize,
    pub mtp_hidden_size: usize,
}

impl Gemma4Meta {
    /// Parses `Gemma4Meta` from UTF-8 `gemma4.meta_json` bytes embedded in `.1cw`.
    pub fn from_json_bytes(bytes: &[u8], fallback: &ModelConfig) -> Result<Self> {
        let s = std::str::from_utf8(bytes)
            .map_err(|e| anyhow::anyhow!("invalid UTF-8 in gemma4.meta_json: {e}"))?;
        let num_layers = json_usize(s, "num_hidden_layers").unwrap_or(fallback.num_hidden_layers);
        let head_dim = json_usize(s, "head_dim").unwrap_or(fallback.head_dim);
        let num_kv = json_usize(s, "num_key_value_heads").unwrap_or(fallback.num_key_value_heads);
        let vocab_size = json_usize(s, "vocab_size").unwrap_or(fallback.vocab_size);
        let hidden_size = json_usize(s, "hidden_size").unwrap_or(fallback.hidden_size);
        let inter = json_usize(s, "intermediate_size").unwrap_or(fallback.intermediate_size);

        let layer_types = match json_str_array(s, "layer_types") {
            Some(arr) if arr.len() == num_layers => arr
                .into_iter()
                .map(|t| {
                    if t == "full_attention" {
                        Gemma4AttnKind::Full
                    } else {
                        Gemma4AttnKind::Sliding
                    }
                })
                .collect(),
            _ => default_layer_types(num_layers, 6),
        };

        let enable_moe = json_bool(s, "enable_moe_block")
            .unwrap_or_else(|| json_usize(s, "num_experts").unwrap_or(0) > 0);
        let ple_dim = json_usize(s, "hidden_size_per_layer_input").unwrap_or(0);

        Ok(Self {
            vocab_size,
            hidden_size,
            num_hidden_layers: num_layers,
            num_attention_heads: json_usize(s, "num_attention_heads")
                .unwrap_or(fallback.num_attention_heads),
            num_key_value_heads: num_kv,
            num_global_key_value_heads: json_usize(s, "num_global_key_value_heads")
                .unwrap_or(num_kv),
            head_dim,
            global_head_dim: json_usize(s, "global_head_dim").unwrap_or(head_dim),
            intermediate_size: inter,
            rms_norm_eps: json_f64(s, "rms_norm_eps").unwrap_or(f64::from(fallback.rms_norm_eps))
                as f32,
            tie_word_embeddings: json_bool(s, "tie_word_embeddings")
                .unwrap_or(fallback.tie_word_embeddings),
            sliding_window: json_usize(s, "sliding_window").unwrap_or(512),
            layer_types,
            attention_k_eq_v: json_bool(s, "attention_k_eq_v").unwrap_or(false),
            num_kv_shared_layers: json_usize(s, "num_kv_shared_layers").unwrap_or(0),
            use_double_wide_mlp: json_bool(s, "use_double_wide_mlp").unwrap_or(false),
            attn_logit_softcapping: json_f64(s, "attn_logit_softcapping").map(|v| v as f32),
            final_logit_softcapping: json_f64(s, "final_logit_softcapping").map(|v| v as f32),
            rope_theta_sliding: json_f64(s, "rope_theta_sliding").unwrap_or(10_000.0),
            partial_rotary_factor_sliding: json_f64(s, "partial_rotary_factor_sliding")
                .unwrap_or(1.0),
            rope_theta_full: json_f64(s, "rope_theta_full").unwrap_or(fallback.rope_theta),
            partial_rotary_factor_full: json_f64(s, "partial_rotary_factor_full").unwrap_or(1.0),
            enable_moe_block: enable_moe,
            num_experts: json_usize(s, "num_experts").unwrap_or(0),
            top_k_experts: json_usize(s, "top_k_experts").unwrap_or(if enable_moe { 8 } else { 0 }),
            moe_intermediate_size: json_usize(s, "moe_intermediate_size")
                .unwrap_or(if enable_moe { inter } else { 0 }),
            moe_per_expert_scale_folded_in_w2: json_bool(s, "moe_per_expert_scale_folded_in_w2")
                .unwrap_or(false),
            hidden_size_per_layer_input: ple_dim,
            vocab_size_per_layer_input: json_usize(s, "vocab_size_per_layer_input")
                .unwrap_or(if ple_dim > 0 { vocab_size } else { 0 }),
            use_bidirectional_vision_attention: json_bool(s, "use_bidirectional_vision_attention")
                .unwrap_or(true),
            has_mtp: json_bool(s, "has_mtp").unwrap_or(false),
            mtp_num_layers: json_usize(s, "mtp_num_layers").unwrap_or(0),
            mtp_hidden_size: json_usize(s, "mtp_hidden_size").unwrap_or(0),
        })
    }

    /// Fallback inference when `gemma4.meta_json` is not present in `arena`.
    pub fn infer_from_arena(arena: &WeightArena, cfg: &ModelConfig, tp_size: usize) -> Self {
        let n = cfg.num_hidden_layers;
        let local_q = (cfg.num_attention_heads / tp_size).max(1);
        let mut head_dim = cfg.head_dim;
        let mut global_head_dim = cfg.head_dim;
        let mut layer_types = Vec::with_capacity(n);
        let mut shared_count = 0usize;
        let mut k_eq_v = false;
        let mut global_kv = cfg.num_key_value_heads;

        for i in 0..n {
            let hd_i = arena
                .get_opt(&format!("layers.{i}.self_attn.q_norm.weight"))
                .and_then(|(m, _)| m.shape.first().copied())
                .map(|d| d as usize)
                .or_else(|| {
                    LinearWeight::resolve_opt(arena, &format!("layers.{i}.self_attn.q_proj"))
                        .map(|w| (w.out_features() as usize) / local_q)
                })
                .unwrap_or(cfg.head_dim);
            if i == 0 {
                head_dim = hd_i;
            }
            let is_full = hd_i > head_dim || (i + 1) % 6 == 0;
            if is_full {
                global_head_dim = hd_i;
                layer_types.push(Gemma4AttnKind::Full);
            } else {
                layer_types.push(Gemma4AttnKind::Sliding);
            }
            let has_k =
                LinearWeight::resolve_opt(arena, &format!("layers.{i}.self_attn.k_proj")).is_some();
            let has_v =
                LinearWeight::resolve_opt(arena, &format!("layers.{i}.self_attn.v_proj")).is_some();
            if !has_k {
                shared_count += 1;
            } else if is_full && !has_v {
                k_eq_v = true;
                if let Some(kw) =
                    LinearWeight::resolve_opt(arena, &format!("layers.{i}.self_attn.k_proj"))
                {
                    let local_kv = (kw.out_features() as usize / hd_i.max(1)).max(1);
                    global_kv = (local_kv * tp_size).min(cfg.num_attention_heads);
                }
            }
        }

        let enable_moe = arena.has("layers.0.router.proj.weight");
        let num_experts = arena
            .get_opt("layers.0.router.proj.weight")
            .and_then(|(m, _)| m.shape.first().copied())
            .unwrap_or(0) as usize;
        let moe_inter = arena
            .get_opt("layers.0.moe.experts.w2.weight")
            .or_else(|| arena.get_opt("layers.0.moe.experts.w2.qweight"))
            .or_else(|| arena.get_opt("layers.0.moe.experts.w2.weight_packed"))
            .and_then(|(m, _)| m.shape.get(2).copied())
            .map(|d| (d as usize) * tp_size)
            .unwrap_or(0);
        let ple_dim = arena
            .get_opt("per_layer_projection_norm.weight")
            .and_then(|(m, _)| m.shape.first().copied())
            .unwrap_or(0) as usize;
        let ple_vocab = arena
            .get_opt("embed_tokens_per_layer.weight")
            .and_then(|(m, _)| m.shape.first().copied())
            .unwrap_or(0) as usize;
        let has_mtp = arena.has("mtp.pre_projection.weight");
        let mtp_hidden = arena
            .get_opt("mtp.pre_projection.weight")
            .and_then(|(m, _)| m.shape.first().copied())
            .unwrap_or(0) as usize;
        let mut mtp_layers = 0usize;
        if has_mtp {
            while arena.has(&format!("mtp.layers.{mtp_layers}.input_layernorm.weight")) {
                mtp_layers += 1;
            }
        }

        Self {
            vocab_size: cfg.vocab_size,
            hidden_size: cfg.hidden_size,
            num_hidden_layers: n,
            num_attention_heads: cfg.num_attention_heads,
            num_key_value_heads: cfg.num_key_value_heads,
            num_global_key_value_heads: global_kv,
            head_dim,
            global_head_dim,
            intermediate_size: cfg.intermediate_size,
            rms_norm_eps: cfg.rms_norm_eps,
            tie_word_embeddings: cfg.tie_word_embeddings,
            sliding_window: 512,
            layer_types,
            attention_k_eq_v: k_eq_v,
            num_kv_shared_layers: shared_count,
            use_double_wide_mlp: false,
            attn_logit_softcapping: None,
            final_logit_softcapping: None,
            rope_theta_sliding: 10_000.0,
            partial_rotary_factor_sliding: 1.0,
            rope_theta_full: cfg.rope_theta,
            partial_rotary_factor_full: 1.0,
            enable_moe_block: enable_moe,
            num_experts,
            top_k_experts: if enable_moe { 8 } else { 0 },
            moe_intermediate_size: moe_inter,
            moe_per_expert_scale_folded_in_w2: false,
            hidden_size_per_layer_input: ple_dim,
            vocab_size_per_layer_input: ple_vocab,
            use_bidirectional_vision_attention: true,
            has_mtp,
            mtp_num_layers: mtp_layers,
            mtp_hidden_size: mtp_hidden,
        }
    }
}

/// Static execution plan for one Gemma 4 decoder layer (`0..num_hidden_layers`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gemma4LayerPlan {
    pub layer_idx: usize,
    pub kind: Gemma4AttnKind,
    pub head_dim: i32,
    pub local_kv_heads: i32,
    pub sliding_window: i32,
    pub is_k_eq_v: bool,
    pub is_kv_shared: bool,
    /// Index into either `sliding_kv_arena` (if `Sliding`) or `full_kv_arena` (if `Full`).
    /// For YOCO KV-shared layers, points to the last non-shared layer of the same `kind`.
    pub kv_arena_slot_idx: usize,
    pub use_double_wide_mlp: bool,
}

/// Resolved per-layer plans + counts of unique (non-shared) sliding and full KV layers.
#[derive(Debug, Clone)]
pub struct Gemma4Schedule {
    pub layers: Vec<Gemma4LayerPlan>,
    pub num_sliding_kv_layers: usize,
    pub num_full_kv_layers: usize,
    pub last_nonshared_sliding_slot: Option<usize>,
    pub last_nonshared_full_slot: Option<usize>,
}

/// Builds per-layer heterogeneous attention + YOCO KV-sharing schedule matching
/// `v1.6.1:gemma4.py:488-510`.
pub fn build_gemma4_schedule(meta: &Gemma4Meta, tp_size: usize) -> Result<Gemma4Schedule> {
    if meta.num_hidden_layers == 0 || meta.layer_types.len() != meta.num_hidden_layers {
        bail!(
            "Gemma 4 layer_types len {} != num_hidden_layers {}",
            meta.layer_types.len(),
            meta.num_hidden_layers
        );
    }
    let first_shared = meta
        .num_hidden_layers
        .saturating_sub(meta.num_kv_shared_layers);
    let sliding_kv_local = (meta.num_key_value_heads / tp_size).max(1) as i32;
    let full_kv_local = (meta.num_global_key_value_heads / tp_size).max(1) as i32;

    let mut num_sliding_kv = 0usize;
    let mut num_full_kv = 0usize;
    let mut last_sliding_slot: Option<usize> = None;
    let mut last_full_slot: Option<usize> = None;
    let mut layers = Vec::with_capacity(meta.num_hidden_layers);

    for (i, &kind) in meta.layer_types.iter().enumerate() {
        let is_kv_shared = meta.num_kv_shared_layers > 0 && i >= first_shared;
        let (head_dim, local_kv_heads, sliding_window, is_k_eq_v) = match kind {
            Gemma4AttnKind::Sliding => (
                meta.head_dim as i32,
                sliding_kv_local,
                meta.sliding_window as i32,
                false,
            ),
            Gemma4AttnKind::Full => (
                meta.global_head_dim as i32,
                full_kv_local,
                0,
                meta.attention_k_eq_v,
            ),
        };
        let kv_arena_slot_idx = if !is_kv_shared {
            match kind {
                Gemma4AttnKind::Sliding => {
                    let s = num_sliding_kv;
                    num_sliding_kv += 1;
                    last_sliding_slot = Some(s);
                    s
                }
                Gemma4AttnKind::Full => {
                    let s = num_full_kv;
                    num_full_kv += 1;
                    last_full_slot = Some(s);
                    s
                }
            }
        } else {
            match kind {
                Gemma4AttnKind::Sliding => last_sliding_slot.ok_or_else(|| {
                    anyhow::anyhow!("YOCO sliding layer {i} has no prior non-shared sliding layer")
                })?,
                Gemma4AttnKind::Full => last_full_slot.ok_or_else(|| {
                    anyhow::anyhow!("YOCO full layer {i} has no prior non-shared full layer")
                })?,
            }
        };

        layers.push(Gemma4LayerPlan {
            layer_idx: i,
            kind,
            head_dim,
            local_kv_heads,
            sliding_window,
            is_k_eq_v,
            is_kv_shared,
            kv_arena_slot_idx,
            use_double_wide_mlp: meta.use_double_wide_mlp && is_kv_shared,
        });
    }

    Ok(Gemma4Schedule {
        layers,
        num_sliding_kv_layers: num_sliding_kv,
        num_full_kv_layers: num_full_kv,
        last_nonshared_sliding_slot: last_sliding_slot,
        last_nonshared_full_slot: last_full_slot,
    })
}

/// Computes exact FP64 Gemma 4 Proportional RoPE `[max_pos, head_dim]` FP32 `(cos | sin)` table
/// matching `v1.6.1:vllm/model_executor/layers/rotary_embedding/gemma4_rope.py`.
///
/// Key property: frequency exponent denominator is ALWAYS full `head_dim` (NOT `rotary_dim`),
/// and trailing `nope_angles = head_dim/2 - rope_angles` slots use `inv_freq = 0.0` (`cos=1, sin=0`).
pub fn build_proportional_rope_table_fp32(
    max_pos: usize,
    head_dim: usize,
    rope_theta: f64,
    partial_rotary_factor: f64,
) -> Result<Vec<f32>> {
    if head_dim == 0 || !head_dim.is_multiple_of(2) || !(rope_theta > 0.0 && rope_theta.is_finite())
    {
        bail!("invalid Gemma 4 RoPE params: head_dim={head_dim}, theta={rope_theta}");
    }
    let half = head_dim / 2;
    let rotary_dim = (((head_dim as f64) * partial_rotary_factor.clamp(0.0, 1.0)) as usize) & !1;
    let rope_angles = (rotary_dim / 2).min(half);

    let mut inv_freq = vec![0.0f64; half];
    for (j, slot) in inv_freq.iter_mut().enumerate().take(rope_angles) {
        let exponent = (2 * j) as f64 / (head_dim as f64);
        *slot = 1.0 / rope_theta.powf(exponent);
    }

    let mut table = vec![0.0f32; max_pos * head_dim];
    for pos in 0..max_pos {
        let pf = pos as f64;
        let row = &mut table[pos * head_dim..(pos + 1) * head_dim];
        for j in 0..half {
            let angle = pf * inv_freq[j];
            let (s, c) = angle.sin_cos();
            row[j] = c as f32;
            row[half + j] = s as f32;
        }
    }
    Ok(table)
}

/// Attention projections bound for one Gemma 4 layer.
pub(super) enum Gemma4AttnProj {
    /// Non-shared layer with full Q, K, and separate V projections.
    FullQkv {
        q_proj: LinearWeight,
        k_proj: LinearWeight,
        v_proj: LinearWeight,
    },
    /// Non-shared full-attention layer with `attention_k_eq_v = true` (no `v_proj`; V reuses K pre-norm!).
    KEqV {
        q_proj: LinearWeight,
        k_proj: LinearWeight,
    },
    /// YOCO KV-shared layer (`q_proj` only; reads K/V from target non-shared layer!).
    QOnly { q_proj: LinearWeight },
}

/// Polymorphic MoE expert storage bound into `WeightArena` for `26B-A4B`.
pub(super) enum Gemma4MoeExperts {
    Fp16 {
        w13: DevicePtr,
        w2: DevicePtr,
    },
    Fp8 {
        w13_codes: DevicePtr,
        w13_scales: DevicePtr,
        w2_codes: DevicePtr,
        w2_scales: DevicePtr,
        layout: OnecatQuantLayout,
        block_n: i32,
        block_k: i32,
    },
    Nvfp4 {
        w13_codes: DevicePtr,
        w13_scales: DevicePtr,
        w13_gscales: DevicePtr,
        w13_global_scale: f32,
        w2_codes: DevicePtr,
        w2_scales: DevicePtr,
        w2_gscales: DevicePtr,
        w2_global_scale: f32,
        layout: OnecatQuantLayout,
    },
    Wna16 {
        w13_qweight: DevicePtr,
        w13_scales: DevicePtr,
        w13_qzeros: DevicePtr,
        w2_qweight: DevicePtr,
        w2_scales: DevicePtr,
        w2_qzeros: DevicePtr,
        bits: i32,
        group_size: i32,
        has_zero_point: bool,
        zeros_are_fp16: bool,
        layout: OnecatQuantLayout,
    },
}

/// Validates that Gemma 4 MoE `w13` and `w2` share an identical quantization layout
/// (preventing silent QPN2/raw layout mismatches).
pub(super) fn validate_moe_layout_match(
    base: &str,
    format: &str,
    w13_layout: OnecatQuantLayout,
    w2_layout: OnecatQuantLayout,
) -> Result<()> {
    if w13_layout != w2_layout {
        bail!(
            "Gemma 4 {format} MoE '{base}' layout mismatch: w13={w13_layout:?} != w2={w2_layout:?}"
        );
    }
    Ok(())
}

/// Returns `true` when Gemma 4 FP8 MoE should take the WMMA block-128 prefill fast path
/// (`onecat_moe_fp8_block128_prefill`, which natively supports GeGLU + `per_expert_scale`).
#[inline]
pub(super) fn should_use_fp8_block128_prefill(
    block_n: i32,
    block_k: i32,
    num_tokens: i32,
    hidden_size: i32,
    inter_local: i32,
) -> bool {
    block_n == 128
        && block_k == 128
        && num_tokens > 16
        && hidden_size > 0
        && inter_local > 0
        && hidden_size % 128 == 0
        && inter_local % 128 == 0
}

/// Builds `[eff_b * (k + 1)]` PLE token IDs for speculative verify (`[anchor, draft_0..k-1]`
/// per active sequence, `0`-padded for dummy bucket rows), clamping any ID outside `0..ple_vocab`
/// to `0` to match normal prefill/decode PLE lookup semantics.
pub(super) fn build_clamped_ple_verify_tokens(
    last_accepted_tokens: &[i32],
    drafts: &[i32],
    actual_b: usize,
    eff_b: usize,
    k: usize,
    ple_vocab: i32,
) -> Vec<i32> {
    let k1 = k + 1;
    let clamp_ple = |t: i32| if (0..ple_vocab).contains(&t) { t } else { 0 };
    let mut clamped = vec![0i32; eff_b * k1];
    for b in 0..actual_b {
        let anchor = last_accepted_tokens.get(b).copied().unwrap_or(0);
        clamped[b * k1] = clamp_ple(anchor);
        for j in 0..k {
            let tok = drafts.get(b * k + j).copied().unwrap_or(0);
            clamped[b * k1 + 1 + j] = clamp_ple(tok);
        }
    }
    clamped
}

pub(super) struct Gemma4MoeWeights {
    pub(super) post_ffn_norm_1: DevicePtr,
    pub(super) pre_ffn_norm_2: DevicePtr,
    pub(super) post_ffn_norm_2: DevicePtr,
    pub(super) router_scale: DevicePtr,
    pub(super) router_proj: LinearWeight,
    /// Optional GPU `[num_experts]` FP32 per-expert scale (null when folded into `w2` or absent).
    pub(super) per_expert_scale: DevicePtr,
    pub(super) experts: Gemma4MoeExperts,
    pub(super) inter_local: i32,
}

pub(super) struct Gemma4PleGlobalWeights {
    pub(super) embed_tokens_per_layer: DevicePtr,
    pub(super) per_layer_model_projection: DevicePtr,
    pub(super) per_layer_projection_norm: DevicePtr,
    pub(super) ple_dim: i32,
    pub(super) ple_vocab: i32,
}

pub(super) struct Gemma4PleLayerWeights {
    pub(super) input_gate: DevicePtr,
    pub(super) projection: DevicePtr,
    pub(super) post_norm: DevicePtr,
}

pub(super) struct Gemma4LayerWeights {
    pub(super) plan: Gemma4LayerPlan,
    pub(super) input_layernorm: DevicePtr,
    pub(super) post_attention_layernorm: DevicePtr,
    pub(super) pre_feedforward_layernorm: DevicePtr,
    pub(super) post_feedforward_layernorm: DevicePtr,
    pub(super) q_norm: DevicePtr,
    pub(super) k_norm: DevicePtr,
    pub(super) attn: Gemma4AttnProj,
    pub(super) o_proj: LinearWeight,
    pub(super) mlp: DenseMlpWeights,
    pub(super) mlp_inter_local: i32,
    pub(super) moe: Option<Gemma4MoeWeights>,
    pub(super) ple: Option<Gemma4PleLayerWeights>,
    pub(super) layer_scalar: f32,
}

pub(super) struct Gemma4MtpLayerWeights {
    pub(super) kind: Gemma4AttnKind,
    pub(super) head_dim: i32,
    pub(super) local_kv_heads: i32,
    pub(super) sliding_window: i32,
    pub(super) kv_arena_slot_idx: usize,
    pub(super) input_layernorm: DevicePtr,
    pub(super) post_attention_layernorm: DevicePtr,
    pub(super) pre_feedforward_layernorm: DevicePtr,
    pub(super) post_feedforward_layernorm: DevicePtr,
    pub(super) q_norm: DevicePtr,
    pub(super) q_proj: LinearWeight,
    pub(super) o_proj: LinearWeight,
    pub(super) mlp: DenseMlpWeights,
    pub(super) mlp_inter_local: i32,
    pub(super) layer_scalar: f32,
}

pub(super) struct Gemma4MtpWeights {
    pub(super) draft_hidden_size: i32,
    pub(super) pre_projection: DevicePtr,
    pub(super) post_projection: DevicePtr,
    pub(super) final_norm: DevicePtr,
    pub(super) layers: Vec<Gemma4MtpLayerWeights>,
}

// ============================================================================
// Self-Contained Flat JSON Field Extractors (zero external deps in onecat-models)
// ============================================================================

fn default_layer_types(num_layers: usize, pattern: usize) -> Vec<Gemma4AttnKind> {
    let p = pattern.max(1);
    (0..num_layers)
        .map(|i| {
            if (i + 1) % p == 0 {
                Gemma4AttnKind::Full
            } else {
                Gemma4AttnKind::Sliding
            }
        })
        .collect()
}

fn find_json_val<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\"");
    let mut rest = json;
    while let Some(pos) = rest.find(&needle) {
        let after = rest[pos + needle.len()..].trim_start();
        if let Some(v) = after.strip_prefix(':') {
            return Some(v.trim_start());
        }
        rest = &rest[pos + needle.len()..];
    }
    None
}

fn json_usize(json: &str, key: &str) -> Option<usize> {
    let v = find_json_val(json, key)?;
    if v.starts_with("null") {
        return None;
    }
    let end = v.find(|c: char| !c.is_ascii_digit()).unwrap_or(v.len());
    v[..end].parse::<usize>().ok()
}

fn json_f64(json: &str, key: &str) -> Option<f64> {
    let v = find_json_val(json, key)?;
    if v.starts_with("null") {
        return None;
    }
    let end = v
        .find(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E')))
        .unwrap_or(v.len());
    v[..end].parse::<f64>().ok()
}

fn json_bool(json: &str, key: &str) -> Option<bool> {
    let v = find_json_val(json, key)?;
    if v.starts_with("true") {
        Some(true)
    } else if v.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

fn json_str_array(json: &str, key: &str) -> Option<Vec<String>> {
    let v = find_json_val(json, key)?.strip_prefix('[')?;
    let end = v.find(']')?;
    let inner = &v[..end];
    let mut out = Vec::new();
    let mut cur = inner;
    while let Some(q1) = cur.find('"') {
        let after = &cur[q1 + 1..];
        let q2 = after.find('"')?;
        out.push(after[..q2].to_string());
        cur = &after[q2 + 1..];
    }
    Some(out)
}
