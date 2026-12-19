// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Mistral 5 (NemoChonk) params.json parser, hybrid pattern decoder,
// and exact SM70 VRAM / Mini-PD v2 Prefill Lane budgeting helpers (pure Rust, zero unsafe).

use std::fs;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use onecat_ops::DeviceInfo;
use serde_json::{Value, json};

use crate::accel::{OnecwPackProbe, SpecAccelPolicy};
use crate::capacity::VramBudget;
use crate::config::EngineConfig;
use crate::lane::{
    LANE_ACTIVATION_SCRATCH_BYTES, LANE_COMM_STAGING_BYTES, LANE_CUBLAS_HANDLE_BYTES,
    PrefillLanePlan,
};
use crate::model_config::{LayerKind, ModelConfig, ModelFamily, ModelSources, QuantScheme};
use crate::vram_budget::{
    CandidateEval, GIB, MIB, TIGHT_POST_BASE_BYTES, bytes_per_linear_param,
    compute_dynamic_prefix_gdn_slots_plan, estimate_dcp_scratch_bytes, target_min_kv_bytes,
};

impl ModelConfig {
    /// Alias for [`Self::num_gdn_layers`] matching linear/GDP terminology.
    pub fn num_linear_layers(&self) -> usize {
        self.num_gdn_layers()
    }

    /// Number of standalone MoE FFN layers (`E` in Mistral 5 hybrid pattern).
    pub fn num_moe_ffn_layers(&self) -> usize {
        self.count_layer_kind(LayerKind::MoeFfn)
    }

    /// Number of standalone Dense FFN layers (`-` in Mistral 5 hybrid pattern).
    pub fn num_dense_ffn_layers(&self) -> usize {
        self.count_layer_kind(LayerKind::DenseFfn)
    }

    fn count_layer_kind(&self, kind: LayerKind) -> usize {
        self.layer_types.iter().filter(|&&k| k == kind).count()
    }
}

/// Loads a Mistral 5 (`NemoChonk`) [`ModelConfig`] directly from an official `params.json`.
pub fn load_from_mistral_params(params_path: &Path, model_dir: &Path) -> Result<ModelConfig> {
    let raw = fs::read_to_string(params_path)
        .with_context(|| format!("failed to read {}", params_path.display()))?;
    let root: Value = serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse JSON in {}", params_path.display()))?;
    let mut cfg = from_mistral_params_value(&root)?;
    cfg.sources = Arc::new(ModelSources {
        model_dir: model_dir.to_owned(),
        pack_dir: model_dir.to_owned(),
    });
    Ok(cfg)
}

/// Parses an official Mistral 5 `params.json` JSON object into a normalized [`ModelConfig`].
pub fn from_mistral_params_value(root: &Value) -> Result<ModelConfig> {
    let h = opt_usize(root, "dim").unwrap_or(0);
    let n_layers = opt_usize(root, "n_layers").unwrap_or(0);
    let n_heads = opt_usize(root, "n_heads").unwrap_or(0);
    if h == 0 || n_layers == 0 || n_heads == 0 {
        bail!(
            "Mistral params.json requires positive dim ({h}), n_layers ({n_layers}), \
             n_heads ({n_heads})"
        );
    }
    let inter = opt_usize(root, "hidden_dim").unwrap_or(h * 4);
    let vocab = opt_usize(root, "vocab_size").unwrap_or(262_144);
    let head_dim =
        opt_usize(root, "head_dim").unwrap_or_else(|| h.checked_div(n_heads).unwrap_or(256));
    let (dsa, gdp, moe) = (root.get("dsa"), root.get("gdp"), root.get("moe"));
    let u = |o: Option<&Value>, k: &str, d: usize| o.map_or(0, |v| opt_usize(v, k).unwrap_or(d));
    let is_nope = is_nope_value(root.get("nope"))
        || dsa.is_some_and(|d| {
            get_bool(d, "match_nope", false) && opt_usize(d, "rope_head_dim").unwrap_or(0) == 0
        });
    let partial_rotary = if is_nope {
        0.0
    } else {
        opt_f64(root, "partial_rotary_factor").unwrap_or(1.0)
    };
    let pat = root
        .get("hybrid_layer_pattern")
        .and_then(Value::as_str)
        .unwrap_or("");
    let moe_inter = u(moe, "expert_hidden_dim", 4096);
    let shared_inter = moe
        .and_then(|m| {
            opt_usize(m, "shared_expert_intermediate_size")
                .or_else(|| opt_usize(m, "shared_expert_hidden_dim"))
        })
        .unwrap_or_else(|| u(moe, "num_shared_experts", 0).saturating_mul(moe_inter));
    let norm_topk = moe
        .and_then(|m| m.get("renorm_strategy").and_then(Value::as_str))
        .is_none_or(|s| {
            let up = s.to_ascii_uppercase();
            up.contains("NORMALIZED") || up.contains("SOFTMAX")
        });
    let arch = if root.get("vision_encoder").is_some_and(|v| !v.is_null()) {
        "Mistral5ForConditionalGeneration"
    } else {
        "Mistral5ForCausalLM"
    };
    let mut normalized = json!({
        "architectures": [arch],
        "model_type": "mistral5",
        "vocab_size": vocab,
        "unpadded_vocab_size": opt_usize(root, "unpadded_vocab_size").unwrap_or(vocab),
        "hidden_size": h,
        "intermediate_size": inter,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": opt_usize(root, "n_kv_heads").unwrap_or(1).max(1),
        "head_dim": head_dim,
        "rms_norm_eps": opt_f64(root, "norm_eps").unwrap_or(1e-5),
        "max_position_embeddings": opt_usize(root, "max_position_embeddings").unwrap_or(1_048_576),
        "tie_word_embeddings": get_bool(root, "tied_embeddings", false),
        "rope_theta": opt_f64(root, "rope_theta").unwrap_or(10_000.0),
        "partial_rotary_factor": partial_rotary,
        "hybrid_layer_pattern": pat,
        "linear_num_key_heads": u(gdp, "n_qk_heads", 24),
        "linear_num_value_heads": u(gdp, "n_v_heads", 24),
        "linear_key_head_dim": u(gdp, "qk_head_dim", 128),
        "linear_value_head_dim": u(gdp, "v_head_dim", 64),
        "linear_conv_kernel_dim": u(gdp, "conv_kernel_size", 4),
        "num_experts": u(moe, "num_experts", 0),
        "num_experts_per_tok": u(moe, "num_experts_per_tok", 10),
        "moe_intermediate_size": u(moe, "expert_hidden_dim", 4096),
        "shared_expert_intermediate_size": shared_inter,
        "norm_topk_prob": norm_topk,
        "dcp_enabled": get_bool(root, "dcp_enabled", true),
    });
    if let Some(obj) = normalized.as_object_mut() {
        for key in ["bos_token_id", "eos_token_id"] {
            if let Some(v) = root.get(key).filter(|v| !v.is_null()) {
                obj.insert(key.into(), v.clone());
            }
        }
        if pat.is_empty() {
            let kind = if dsa.is_some() {
                "qsa_attention"
            } else {
                "full_attention"
            };
            obj.insert("layer_types".into(), json!(vec![kind; n_layers]));
        }
    }
    let mut cfg = ModelConfig::from_json_value(&normalized)?;
    apply_mistral5_json_overrides(&mut cfg, root, root);
    if gdp.is_none() {
        cfg.gdp_householder_rank = 0;
    }
    (cfg.quant_scheme, cfg.quant_bits_per_weight) = detect_params_quant(root);
    Ok(cfg)
}

/// Decodes Mistral 5 `hybrid_layer_pattern` (`M`=GDP, `*`=DSA, `E`=MoE FFN, `-`=Dense FFN).
pub fn parse_hybrid_layer_pattern(pattern: &str, expected_layers: usize) -> Result<Vec<LayerKind>> {
    if pattern.len() != expected_layers {
        bail!(
            "hybrid_layer_pattern length {} does not match num_hidden_layers {}",
            pattern.len(),
            expected_layers
        );
    }
    pattern
        .chars()
        .map(|ch| match ch {
            'M' => Ok(LayerKind::LinearAttention),
            '*' => Ok(LayerKind::QsaAttention),
            'E' => Ok(LayerKind::MoeFfn),
            '-' => Ok(LayerKind::DenseFfn),
            other => bail!("unknown symbol '{other}' in Mistral5 hybrid_layer_pattern"),
        })
        .collect()
}

/// Populates Mistral 5 fields and normalized `config.json` defaults after `from_json_value`.
pub(crate) fn apply_mistral5_json_overrides(cfg: &mut ModelConfig, root: &Value, text: &Value) {
    let sub = |k: &str| text.get(k).or_else(|| root.get(k));
    if is_nope_value(sub("nope")) {
        cfg.partial_rotary_factor = 0.0;
        cfg.rotary_dim = 0;
    }
    cfg.hybrid_layer_pattern = sub("hybrid_layer_pattern")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();

    let (gdp, moe, mtp, dsa) = (sub("gdp"), sub("moe"), sub("mtp"), sub("dsa"));
    let wide = sub("residual").and_then(|r| r.get("wide_residual"));
    let ret = wide.and_then(|w| w.get("retention"));
    let u_in = |k: &str, grp: Option<&Value>, gk: &str| {
        opt_usize(text, k)
            .or_else(|| opt_usize(root, k))
            .or_else(|| grp.and_then(|g| opt_usize(g, gk)))
    };
    let f_in = |k: &str, grp: Option<&Value>, gk: &str| {
        opt_f64(text, k)
            .or_else(|| opt_f64(root, k))
            .or_else(|| grp.and_then(|g| opt_f64(g, gk)))
    };
    let is_m5 = cfg.family == ModelFamily::Mistral5;

    cfg.gdp_householder_rank =
        u_in("gdp_householder_rank", gdp, "num_householder").unwrap_or(if is_m5 { 3 } else { 0 });
    cfg.moe_latent_dim = u_in("moe_latent_dim", moe, "expert_latent_dim").unwrap_or(0);
    cfg.moe_routed_scale = f_in("moe_routed_scale", moe, "routed_scale")
        .map_or(if is_m5 { 1.0 } else { 0.0 }, |v| v as f32);
    cfg.moe_act_tanh_clamp = f_in(
        "moe_act_tanh_clamp",
        Some(text),
        "squared_relu_tanh_clamp_scale",
    )
    .or_else(|| opt_f64(root, "squared_relu_tanh_clamp_scale"))
    .map_or(0.0, |v| v as f32);
    cfg.shortcut_moe_pos1 = sub("shortcut_moe_pos1")
        .or_else(|| moe.and_then(|m| m.get("shortcut_moe_pos1")))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    cfg.wide_residual_streams = u_in("wide_residual_streams", wide, "num_residuals").unwrap_or(0);
    cfg.wide_residual_max_forget =
        f_in("wide_residual_max_forget", ret, "max_forget").map_or(0.0, |v| v as f32);
    cfg.mtp_depth = u_in("mtp_depth", mtp, "depth").unwrap_or(0);
    cfg.dsa_topk = u_in("dsa_topk", dsa, "topk").unwrap_or(0);
    cfg.dsa_num_heads = u_in("dsa_num_heads", dsa, "n_heads").unwrap_or(0);
    cfg.dsa_head_dim = u_in("dsa_head_dim", dsa, "head_dim").unwrap_or(0);
    cfg.dsa_norm_eps = f_in("dsa_norm_eps", dsa, "norm_eps").map_or(0.0, |v| v as f32);

    if !is_m5 {
        return;
    }
    if text.get("rms_norm_eps").is_none() {
        cfg.rms_norm_eps = opt_f64(root, "rms_norm_eps")
            .or_else(|| f_in("norm_eps", None, ""))
            .unwrap_or(1e-5) as f32;
    }
    if cfg.mtp_num_hidden_layers == 0
        && let Some(n) = mtp.and_then(|m| opt_usize(m, "n_layers"))
    {
        cfg.mtp_num_hidden_layers = n;
    }
    if cfg.quant_scheme == QuantScheme::Fp16
        && (root.get("quantization").is_some() || root.get("converted").is_some())
    {
        (cfg.quant_scheme, cfg.quant_bits_per_weight) = detect_params_quant(root);
    }
    if cfg.bos_token_id.is_none() {
        cfg.bos_token_id = Some(1);
    }
    if cfg.eos_token_ids.is_empty() {
        cfg.eos_token_ids.push(2);
    }
}

/// Detects MXFP4 (official) vs NVFP4 (repack variant) vs FP8/FP16 from Mistral `params.json`.
pub(crate) fn detect_params_quant(root: &Value) -> (QuantScheme, f32) {
    let (conv, quant, moe) = (
        root.get("converted"),
        root.get("quantization"),
        root.get("moe"),
    );
    let has = |opt: Option<&Value>, k: &str, needle: &str| {
        opt.and_then(|v| v.get(k))
            .and_then(Value::as_str)
            .is_some_and(|s| s.to_ascii_lowercase().contains(needle))
    };
    if conv.is_some_and(|c| get_bool(c, "PackNvfp4RoutedExperts", false))
        || has(quant, "routed_experts_qformat", "nvfp4")
        || has(moe, "experts_fake_quant", "nvfp4")
        || has(quant, "qformat_weight", "nvfp4")
    {
        (QuantScheme::Nvfp4, 4.5)
    } else if conv.is_some_and(|c| get_bool(c, "PackMxfp4RoutedExperts", false))
        || has(quant, "routed_experts_qformat", "mxfp4")
        || has(moe, "experts_fake_quant", "mxfp4")
        || has(quant, "qformat_weight", "mxfp4")
    {
        (QuantScheme::Mxfp4, 4.5)
    } else if has(quant, "qformat_weight", "fp8") || has(quant, "qformat_weight", "float8") {
        (QuantScheme::Fp8Block, 8.16)
    } else {
        (QuantScheme::Fp16, 16.0)
    }
}

fn effective_latent(c: &ModelConfig) -> usize {
    if c.moe_latent_dim > 0 {
        c.moe_latent_dim
    } else {
        c.hidden_size
    }
}

fn gdp_conv_channels(c: &ModelConfig, tp: usize) -> usize {
    let r = c.gdp_householder_rank.max(1);
    let qk = (1 + r) * c.linear_num_key_heads * c.linear_key_head_dim;
    let v = r * c.linear_num_value_heads * c.linear_value_head_dim;
    (qk + v) / tp.max(1)
}

fn mistral5_act_cols(c: &ModelConfig, tp: usize, base_h_mult: usize) -> usize {
    let local_q = (c.num_attention_heads / tp).max(1) * c.head_dim;
    let local_kv = (c.num_key_value_heads / tp).max(1) * c.head_dim;
    let mlp_cols = (c.intermediate_size / tp)
        .max(c.moe_intermediate_size / tp)
        .max(128);
    let wide = c.wide_residual_streams.max(1);
    (base_h_mult + 2 * wide) * c.hidden_size
        + gdp_conv_channels(c, tp).max(local_q)
        + 2 * local_q
        + 2 * local_kv
        + 2 * mlp_cols
}

/// Per-rank bytes for one Mistral 5 GDP recurrent slot across all 32 `M` layers:
/// FP32 state `[n_v_heads/tp, qk_head_dim, v_head_dim]` (`[24/tp, 128, 64]`) + FP16 conv state.
pub(crate) fn mistral5_gdp_slot_bytes_per_rank(c: &ModelConfig, tp_size: usize) -> u64 {
    let tp = tp_size.max(1);
    let lv = (c.linear_num_value_heads / tp) as u64;
    let conv_k = c.linear_conv_kernel_dim.saturating_sub(1) as u64;
    let conv_b = (gdp_conv_channels(c, tp) as u64) * conv_k * 2;
    let ssm_b = lv * (c.linear_key_head_dim as u64) * (c.linear_value_head_dim as u64) * 4;
    (c.num_gdn_layers() as u64).saturating_mul(conv_b + ssm_b)
}

/// Estimates per-rank VRAM reserved by Mistral 5's Same-GPU Mini-PD v2 Prefill Lane.
pub(crate) fn estimate_mistral5_lane_reserve_bytes(
    config: &EngineConfig,
    c: &ModelConfig,
    max_chunk_tokens: usize,
) -> usize {
    let (tp, max_t, top_k) = (
        config.tp_size.max(1),
        max_chunk_tokens.max(1).next_multiple_of(4),
        c.num_experts_per_tok.max(1),
    );
    let (latent, moe_inter, r) = (
        effective_latent(c),
        (c.moe_intermediate_size / tp).max(128),
        c.gdp_householder_rank.max(1),
    );
    let gdp_wy = if c.num_gdn_layers() > 0 {
        let kh = (c.linear_num_key_heads / tp).max(1);
        let vh = (c.linear_num_value_heads / tp).max(1);
        max_t * r * (kh * 512 + vh * 640) + 4096
    } else {
        0
    };
    let moe_ws = (max_t * top_k * (latent + moe_inter) * 2 + 8 * 1024 * 1024)
        .max(max_t * top_k * moe_inter * 2 + max_t * latent * 4 + 8 * 1024 * 1024);
    let lane_ws = moe_ws
        .max(gdp_wy)
        .clamp(64 * 1024 * 1024, 256 * 1024 * 1024);
    let acts = max_t * mistral5_act_cols(c, tp, 10) * 2;
    let router = max_t * (c.num_experts * 2 + top_k * 8 + 4096);
    let local_q = (c.num_attention_heads / tp).max(1) * c.head_dim;
    let dcp_size =
        if tp > 1 && c.dcp_enabled && c.num_key_value_heads > 0 && c.num_key_value_heads < tp {
            (tp / c.num_key_value_heads).max(1)
        } else {
            1
        };
    let dcp_b = if dcp_size > 1 {
        max_t * local_q * 2 * (tp + 2 * dcp_size)
    } else {
        0
    };
    let comm_b = if tp > 1 { LANE_COMM_STAGING_BYTES } else { 0 };
    LANE_ACTIVATION_SCRATCH_BYTES.max(lane_ws + acts + router + dcp_b + 16 * 1024 * 1024)
        + comm_b
        + LANE_CUBLAS_HANDLE_BYTES
}

/// Deterministic pre-load VRAM & Mini-PD v2 budget evaluator for Mistral 5 (`NemoChonk`).
pub(crate) fn evaluate_mistral5_single(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    hw: (&DeviceInfo, bool, u64, u64),
    args: (SpecAccelPolicy, usize, usize, usize),
    pack_probe: Option<OnecwPackProbe>,
) -> CandidateEval {
    let (first_gpu, nvlink_full_mesh, total_vram, free_vram) = hw;
    let (spec_policy, mtp_steps, dcp_size, prefill_chunk) = args;
    let usable = (((total_vram as f64) * f64::from(config.gpu_memory_util)) as u64).min(free_vram);
    let mtp_kv_l = if mtp_steps == 0 || spec_policy == SpecAccelPolicy::DFlash2Parallel {
        0
    } else if let Some(p) = pack_probe
        && p.mtp_kv_layers > 0
    {
        p.mtp_kv_layers
    } else {
        model_cfg.mtp_num_hidden_layers.max(1)
    };
    let weights = match pack_probe.filter(|p| p.arena_bytes > 0 && config.pp_size <= 1) {
        Some(p) => p.arena_bytes,
        None => estimate_mistral5_weights_bytes(config, model_cfg, mtp_kv_l),
    };
    let (tp, max_batch) = (config.tp_size.max(1), config.max_concurrency.max(1));
    let spec_b = if mtp_steps > 0 {
        max_batch.clamp(1, if total_vram >= 24 * GIB { 64 } else { 32 })
    } else {
        0
    };
    let max_tokens = prefill_chunk
        .max(max_batch)
        .max(spec_b * (mtp_steps + 1))
        .max(256);
    let (n_gdp, n_kv) = (
        model_cfg.num_gdn_layers(),
        model_cfg.num_kv_layers().div_ceil(config.pp_size.max(1)),
    );
    let gdp_slot = mistral5_gdp_slot_bytes_per_rank(model_cfg, tp);
    // Compact GDP verify replay is not yet implemented in runtime (`replay_ok = false`);
    // honestly budget the physical candidate GDP slots allocated by `buffers.rs`.
    let extra_gdp = if mtp_steps > 0 && n_gdp > 0 {
        spec_b * (mtp_steps + 1)
    } else {
        0
    };
    let base_gdp = ((max_batch + 5 + extra_gdp) as u64).saturating_mul(gdp_slot);
    let scratch = estimate_mistral5_scratch_bytes(
        config,
        model_cfg,
        (dcp_size, max_tokens, max_batch, mtp_steps),
        mtp_kv_l,
        free_vram.saturating_sub(weights),
    );
    let free_before = usable
        .saturating_sub(weights.saturating_add(base_gdp))
        .saturating_sub(scratch);
    let mut lane_cfg = config.clone();
    lane_cfg.prefill_chunk = prefill_chunk;
    let lane = PrefillLanePlan::resolve_for_plan(
        &lane_cfg,
        first_gpu,
        model_cfg,
        nvlink_full_mesh,
        free_before,
    );
    let (lane_res, lane_gdp) = if lane.enabled {
        (
            lane.estimated_vram_reserve_bytes as u64,
            (lane.max_concurrent_jobs as u64).saturating_mul(gdp_slot),
        )
    } else {
        (0, 0)
    };
    let free_after = free_before.saturating_sub(lane_res.saturating_add(lane_gdp));
    let kv_blk = compute_mistral5_kv_block_bytes(config, model_cfg, dcp_size, n_kv, mtp_kv_l);
    let min_kv = target_min_kv_bytes(config, model_cfg, kv_blk, free_after);
    let (prefix_slots, prefix_budget) = compute_dynamic_prefix_gdn_slots_plan(
        config.enable_prefix_cache,
        n_gdp,
        gdp_slot,
        free_after,
        max_batch,
        min_kv,
    );
    let charged = if free_after < TIGHT_POST_BASE_BYTES {
        prefix_budget
    } else {
        (prefix_slots.min(16) as u64).saturating_mul(gdp_slot)
    };
    let to_blks = |d: u64| {
        free_after
            .saturating_sub(d)
            .checked_div(kv_blk)
            .unwrap_or(0) as usize
    };
    let (num_kv_blocks, exact_blocks) = (to_blks(charged), to_blks(prefix_budget));
    let to_toks = |b: usize| b.saturating_sub(1).saturating_mul(config.block_size);
    CandidateEval {
        max_concurrency: config.max_concurrency,
        prefill_chunk,
        vram: VramBudget {
            total_vram_bytes: total_vram,
            usable_vram_bytes: usable,
            estimated_weights_bytes: weights,
            activation_workspace_bytes: scratch.saturating_add(lane_res),
            gdn_state_bytes: base_gdp.saturating_add(lane_gdp).saturating_add(charged),
            kv_cache_bytes: (num_kv_blocks as u64).saturating_mul(kv_blk),
            kv_block_bytes: kv_blk,
            num_kv_blocks,
            kv_capacity_tokens: to_toks(num_kv_blocks),
        },
        prefill_lane: lane,
        effective_kv_tokens: to_toks(exact_blocks),
        prefix_gdn_slots: prefix_slots,
    }
}

fn compute_mistral5_kv_block_bytes(
    config: &EngineConfig,
    c: &ModelConfig,
    dcp_size: usize,
    local_full_layers: usize,
    mtp_kv_layers: usize,
) -> u64 {
    let (main_l, mtp_l) = ((local_full_layers as u64).max(1), mtp_kv_layers as u64);
    let lkv = (c.num_key_value_heads / config.tp_size.max(1)).max(1) as u64;
    let (hd, blk, dcp) = (
        c.head_dim as u64,
        config.block_size as u64,
        dcp_size.max(1) as u64,
    );
    let data = (blk * lkv * hd * config.kv_codec.bytes_per_elem_x2() as u64) / 2;
    let scale = if config.kv_codec.has_scales() {
        blk * lkv * 4
    } else {
        0
    };
    let main_b = (main_l * 2 * (data + scale)).div_ceil(dcp);
    let dsa_hd = if c.dsa_head_dim > 0 {
        c.dsa_head_dim.max(64) as u64
    } else {
        128
    };
    let idx_w = dsa_hd + (dsa_hd / 64).max(1) * 4;
    let idx_b = ((main_l + mtp_l) * blk * idx_w).div_ceil(dcp);
    // Official `mtp.dsa.fp8_kv_cache == false`: budget MTP KV in FP16, sharded across DCP.
    let mtp_b = (mtp_l * 2 * blk * lkv * hd * 2).div_ceil(dcp);
    (main_b + idx_b + mtp_b).max(1)
}

fn estimate_mistral5_weights_bytes(
    config: &EngineConfig,
    c: &ModelConfig,
    mtp_kv_layers: usize,
) -> u64 {
    let (tp, pp, h) = (
        config.tp_size.max(1) as f64,
        config.pp_size.max(1) as f64,
        c.hidden_size as f64,
    );
    let vocab_b = (c.vocab_size as f64) * h * 2.0;
    let lm_b = if c.tie_word_embeddings {
        0.0
    } else {
        (local_vocab_size(c, config.tp_size.max(1)) as f64) * h * 2.0
    };
    let embed_lm = if config.pp_size > 1 {
        vocab_b.max(lm_b)
    } else {
        vocab_b + lm_b
    };
    let (routed_bpe, dense_bpe) = match c.quant_scheme {
        QuantScheme::Mxfp4 => (0.53125_f64, 1.03125_f64),
        QuantScheme::Nvfp4 => (0.5625_f64, 1.03125_f64),
        QuantScheme::Fp8Block => (1.02_f64, 1.03125_f64),
        QuantScheme::Fp16 => (2.0_f64, 2.0_f64),
        _ => {
            let b = bytes_per_linear_param(c);
            (b, b)
        }
    };
    let (n_gdp, n_dsa, n_dense) = (
        c.num_gdn_layers() as f64,
        c.num_full_attention_layers() as f64,
        c.num_dense_ffn_layers() as f64,
    );
    let n_moe = mistral5_moe_layer_count(c) as f64;
    let r = c.gdp_householder_rank.max(1) as f64;
    let qk = (c.linear_num_key_heads * c.linear_key_head_dim) as f64;
    let vd = (c.linear_num_value_heads * c.linear_value_head_dim) as f64;
    let gdp_p = h * ((1.0 + r) * qk + (2.0 + r) * vd);
    let qd = (c.num_attention_heads * c.head_dim) as f64;
    let kvd = (c.num_key_value_heads * c.head_dim) as f64;
    let idx_d = ((c.dsa_num_heads.max(4) + 1) * c.dsa_head_dim.max(128)) as f64;
    let dsa_p = h * (2.0 * qd + 2.0 * kvd + idx_d);
    let latent = effective_latent(c) as f64;
    let routed_p = (c.num_experts as f64) * 2.0 * latent * (c.moe_intermediate_size as f64);
    let latent_p = if c.moe_latent_dim > 0 {
        2.0 * h * latent
    } else {
        0.0
    };
    let shared_p = 2.0 * h * (c.shared_expert_intermediate_size as f64);
    let dense_tot = n_gdp * gdp_p
        + n_dsa * dsa_p
        + n_dense * (2.0 * h * (c.intermediate_size as f64))
        + n_moe * (latent_p + shared_p + h * (c.num_experts as f64));
    let mtp_b = if mtp_kv_layers > 0 {
        let (nm, d) = (mtp_kv_layers as f64, c.mtp_depth.max(1) as f64);
        ((d * 2.0 * h * h + nm * (dsa_p + latent_p + shared_p)) / tp) * dense_bpe
            + ((nm * routed_p) / tp) * routed_bpe
    } else {
        0.0
    };
    let vis_b = if c.architecture.contains("ConditionalGeneration") {
        // Replicated patch_conv/norms/merger/adapter (~68 MiB) + TP-sharded 30L Pixtral ViT (~3.05 GiB / tp).
        (68.0 * (MIB as f64)) + (3.05 * (GIB as f64)) / tp
    } else {
        0.0
    };
    let total = embed_lm
        + (dense_tot * dense_bpe + n_moe * routed_p * routed_bpe) / (tp * pp)
        + mtp_b
        + vis_b;
    (total * 1.03).ceil() as u64
}

fn local_vocab_size(c: &ModelConfig, tp: usize) -> usize {
    if tp > 1 && c.vocab_size.is_multiple_of(tp) {
        c.vocab_size / tp
    } else {
        c.vocab_size
    }
}

fn mistral5_moe_layer_count(c: &ModelConfig) -> usize {
    if c.num_moe_ffn_layers() == 0 && c.num_dense_ffn_layers() == 0 && c.num_experts > 0 {
        c.num_hidden_layers
    } else {
        c.num_moe_ffn_layers()
    }
}

fn pick_m8_geom_ok(n: usize, k: usize) -> Option<(usize, usize)> {
    const RULES: [(usize, usize, usize, usize, usize); 6] = [
        (16_384, usize::MAX, 32, 128, 8),
        (1025, usize::MAX, 16, 256, 8),
        (1, 1024, 8, 512, 8),
        (1, usize::MAX, 16, 256, 8),
        (1, usize::MAX, 32, 128, 8),
        (1, usize::MAX, 32, 64, 4),
    ];
    if n == 0 || k == 0 {
        return None;
    }
    RULES
        .into_iter()
        .find(|&(lo, hi, nt, kt, _)| {
            n >= lo && n <= hi && n.is_multiple_of(nt) && k.is_multiple_of(kt)
        })
        .map(|(_, _, nt, _, w)| (nt, w))
}

/// Exact per-rank VRAM reserved for replicated `down_proj_rep` + fused `down_gate_shared_m8`
/// (`down + gate + shared_w1`), matching `buffers.rs` and `runner.rs`.
pub(crate) fn estimate_mistral5_down_rep_bytes(
    config: &EngineConfig,
    c: &ModelConfig,
    mtp_kv_l: usize,
) -> u64 {
    let tp = config.tp_size.max(1);
    let n_moe = mistral5_moe_layer_count(c);
    if tp <= 1 || n_moe == 0 || c.moe_latent_dim == 0 {
        return 0;
    }
    let total = n_moe + usize::from(mtp_kv_l > 0);
    let shared_loc = (c.shared_expert_intermediate_size / tp).max(1);
    let rows = 2 * c.moe_latent_dim + c.num_experts.max(1) + shared_loc;
    ((total * rows * c.hidden_size * 2) as u64).next_multiple_of(MIB)
}

/// Exact per-rank VRAM used by `pack_mistral5_static_m8` when `free_after_weights` clears
/// `MIN_FREE_AFTER_STATIC_M8` (`5 GiB`), matching `m8_pack.rs`.
pub(crate) fn estimate_mistral5_static_m8_bytes(
    config: &EngineConfig,
    c: &ModelConfig,
    mtp_kv_l: usize,
    free_after_weights: u64,
) -> u64 {
    const MIN_FREE_AFTER_STATIC_M8: u64 = 5 * GIB;
    let (tp, h) = (config.tp_size.max(1), c.hidden_size.max(1));
    let lin = |n, k| pick_m8_geom_ok(n, k).map_or(0, |_| (n as u64) * (k as u64) * 2);
    let mut est = 0u64;
    if c.num_gdn_layers() > 0 {
        let (lv, vd, r) = (
            (c.linear_num_value_heads / tp).max(1),
            c.linear_value_head_dim.max(1),
            c.gdp_householder_rank.max(1),
        );
        let gdp_n = (gdp_conv_channels(c, tp) + lv * vd + lv + r * lv).next_multiple_of(32);
        est += (c.num_gdn_layers() as u64) * (lin(gdp_n, h) + lin(h, lv * vd));
    }
    let n_dsa = c.num_full_attention_layers() + mtp_kv_l;
    if n_dsa > 0 {
        let dsa_q = (c.num_attention_heads / tp).max(1) * c.head_dim.max(1);
        let dsa_kv = 2 * ((c.num_key_value_heads / tp).max(1) * c.head_dim.max(1));
        let (idx_d, idx_h) = (c.dsa_head_dim.max(64), c.dsa_num_heads.max(1));
        let dsa_n = (dsa_q + dsa_kv + idx_d + idx_h).next_multiple_of(16);
        est += (n_dsa as u64) * (lin(dsa_n, h) + lin(idx_h * idx_d, h) + lin(h, dsa_q));
    }
    if c.num_dense_ffn_layers() > 0 {
        let il = (c.intermediate_size / tp).max(1);
        est += (c.num_dense_ffn_layers() as u64) * (lin(il, h) + lin(h, il));
    }
    let n_moe = mistral5_moe_layer_count(c);
    if n_moe > 0 {
        let (lat, ne) = (c.moe_latent_dim.max(1), c.num_experts.max(1));
        let ll = (c.moe_latent_dim / tp).max(1);
        let sl = (c.shared_expert_intermediate_size / tp).max(1);
        let fused_dgs = tp > 1
            && pick_m8_geom_ok(lat + ne + sl, h)
                .is_some_and(|(t, w)| (w == 8 || w == 16) && (lat + ne).is_multiple_of(t));
        let fused_dg = fused_dgs
            || (tp > 1 && pick_m8_geom_ok(lat + ne, h).is_some_and(|(_, w)| w == 8 || w == 16));
        let k_pad = (sl + ll).next_multiple_of(256);
        let up_b = if (sl & 15) == 0 && (ll & 15) == 0 && pick_m8_geom_ok(h, k_pad).is_some() {
            (h as u64) * (k_pad as u64) * 2
        } else {
            lin(h, ll) + lin(h, sl)
        };
        let per = u64::from(!fused_dg) * lin(ne, h) + u64::from(!fused_dgs) * lin(sl, h) + up_b;
        est += ((n_moe + usize::from(mtp_kv_l > 0)) as u64) * per;
    }
    if mtp_kv_l > 0 {
        est += lin(h, 2 * h);
    }
    est += lin(local_vocab_size(c, tp), h);
    if est > 0 && free_after_weights >= est.saturating_add(MIN_FREE_AFTER_STATIC_M8) {
        est
    } else {
        0
    }
}

/// Exact per-rank VRAM used by `UnifiedLmHead::init_qpn8_qpn4_heads` (INT8-QPN8 + INT4-QPN4
/// codes and FP16 scales), matching `buffers.rs` and `lm_head_quant.rs`.
pub(crate) fn estimate_mistral5_lm_qpn_bytes(
    config: &EngineConfig,
    c: &ModelConfig,
    free_after_m8: u64,
) -> u64 {
    let (tp, h) = (config.tp_size.max(1), c.hidden_size);
    let lv = local_vocab_size(c, tp);
    if lv == 0 || !lv.is_multiple_of(32) || h == 0 || !h.is_multiple_of(128) {
        return 0;
    }
    let (lv64, h64) = (lv as u64, h as u64);
    let q8 = lv64 * h64 + (h64 / 128) * lv64 * 2;
    let q4 = (lv64 * h64) / 2 + (h64 / 64) * lv64 * 2;
    if free_after_m8 >= q8 + q4 + 2 * GIB {
        q8 + q4
    } else if free_after_m8 >= q8 + 2 * GIB {
        q8
    } else {
        0
    }
}

fn estimate_mistral5_scratch_bytes(
    config: &EngineConfig,
    c: &ModelConfig,
    dims: (usize, usize, usize, usize),
    mtp_kv_l: usize,
    free_after_weights: u64,
) -> u64 {
    let (dcp_size, max_step_tokens, max_batch, mtp_steps) = dims;
    let tp = config.tp_size.max(1);
    let top_k = c.num_experts_per_tok.max(1);
    let runtime_ws = ((max_step_tokens * top_k * effective_latent(c) * 2) + 32 * (MIB as usize))
        .clamp(160 * (MIB as usize), 320 * (MIB as usize)) as u64;
    let act_b = (max_step_tokens as u64) * (mistral5_act_cols(c, tp, 6) as u64) * 2;
    let lvocab = local_vocab_size(c, tp);
    let max_rows = max_batch.max(max_batch.min(64) * (mtp_steps + 1)).max(1);
    let logits_b = (max_rows as u64) * (lvocab as u64) * 4
        + (max_batch.max(16) as u64) * (c.vocab_size as u64) * 2;
    let local_q = (c.num_attention_heads / tp).max(1);
    let dcp_b = estimate_dcp_scratch_bytes(tp, dcp_size, max_step_tokens, local_q, c.head_dim);
    let m8_b = estimate_mistral5_static_m8_bytes(config, c, mtp_kv_l, free_after_weights);
    let qpn_b = estimate_mistral5_lm_qpn_bytes(config, c, free_after_weights.saturating_sub(m8_b));
    let down_b = estimate_mistral5_down_rep_bytes(config, c, mtp_kv_l);
    let vis_ws = if c.architecture.contains("ConditionalGeneration") {
        256 * MIB
    } else {
        0
    };
    let extra = if mtp_steps > 0 { 384 * MIB } else { 320 * MIB };
    runtime_ws + act_b + logits_b + dcp_b + down_b + m8_b + qpn_b + vis_ws + extra
}

fn is_nope_value(v: Option<&Value>) -> bool {
    v.is_some_and(|x| x.as_bool() == Some(true) || x.as_str() == Some("nope"))
}
fn get_bool(v: &Value, key: &str, default: bool) -> bool {
    v.get(key).and_then(Value::as_bool).unwrap_or(default)
}
fn opt_usize(v: &Value, key: &str) -> Option<usize> {
    v.get(key).and_then(Value::as_u64).map(|x| x as usize)
}
fn opt_f64(v: &Value, key: &str) -> Option<f64> {
    v.get(key).and_then(Value::as_f64)
}

#[cfg(test)]
#[path = "mistral5_config_tests.rs"]
mod tests;
