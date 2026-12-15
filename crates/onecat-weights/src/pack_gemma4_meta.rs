// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Gemma 4 architecture config/metadata parsing and TP validation.

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::pack_wna16::{Wna16Config, detect_wna16_from_json};
use crate::source::WeightSource;

/// Complete Gemma 4 architecture metadata persisted BOTH as replicated `.1cw` tensor
/// `"gemma4.meta_json"` and sidecar `out_dir/gemma4_meta.json`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Gemma4PackMeta {
    pub model_arch: String,
    pub model_type: String,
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
    pub layer_types: Vec<String>,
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
    pub has_vision_tower: bool,
    pub has_unified_vision: bool,
    pub use_bidirectional_vision_attention: bool,
    pub has_mtp: bool,
    pub mtp_num_layers: usize,
    pub mtp_hidden_size: usize,
}

pub(crate) struct Gemma4ResolvedSpec {
    pub(crate) meta: Gemma4PackMeta,
    pub(crate) prefix: String,
    pub(crate) embed_key: String,
    pub(crate) norm_key: String,
    pub(crate) lm_head_prefix: Option<String>,
    pub(crate) lm_head_sharded: bool,
    pub(crate) mtp_prefix: Option<String>,
    pub(crate) wna16_cfg: Option<Wna16Config>,
}

/// Parses complete `Gemma4PackMeta` from HuggingFace `config.json` + checkpoint tensor inspection.
pub fn parse_gemma4_meta(root: &Value, src: &dyn WeightSource) -> Result<Gemma4PackMeta> {
    let text = root.get("text_config").unwrap_or(root);
    let arch = root
        .get("architectures")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(Value::as_str)
        .unwrap_or("Gemma4ForCausalLM")
        .to_string();
    let model_type = text
        .get("model_type")
        .or_else(|| root.get("model_type"))
        .and_then(Value::as_str)
        .unwrap_or("gemma4_text")
        .to_string();

    let vocab_size = req_usize(text, root, "vocab_size")?;
    let hidden_size = req_usize(text, root, "hidden_size")?;
    let num_hidden_layers = req_usize(text, root, "num_hidden_layers")?;
    let num_attention_heads = req_usize(text, root, "num_attention_heads")?;
    let num_key_value_heads =
        opt_usize(text, root, "num_key_value_heads").unwrap_or(num_attention_heads);
    let head_dim = opt_usize(text, root, "head_dim")
        .unwrap_or_else(|| hidden_size / num_attention_heads.max(1));
    let global_head_dim = opt_usize(text, root, "global_head_dim").unwrap_or(head_dim);
    let num_global_key_value_heads =
        opt_usize(text, root, "num_global_key_value_heads").unwrap_or(num_key_value_heads);
    let intermediate_size = req_usize(text, root, "intermediate_size")?;
    let num_experts = opt_usize(text, root, "num_experts").unwrap_or(0);
    let enable_moe_block = opt_bool(text, root, "enable_moe_block").unwrap_or(num_experts > 0);
    let hidden_size_per_layer_input =
        opt_usize(text, root, "hidden_size_per_layer_input").unwrap_or(0);
    let (
        rope_theta_sliding,
        partial_rotary_factor_sliding,
        rope_theta_full,
        partial_rotary_factor_full,
    ) = parse_dual_rope_params(text, root);
    let names = src.tensor_names();
    let (has_mtp, mtp_num_layers, mtp_hidden_size) = detect_mtp_info(src, text, root);

    Ok(Gemma4PackMeta {
        model_arch: arch,
        model_type,
        vocab_size,
        hidden_size,
        num_hidden_layers,
        num_attention_heads,
        num_key_value_heads,
        num_global_key_value_heads,
        head_dim,
        global_head_dim,
        intermediate_size,
        rms_norm_eps: opt_f64(text, root, "rms_norm_eps").unwrap_or(1e-6) as f32,
        tie_word_embeddings: opt_bool(text, root, "tie_word_embeddings").unwrap_or(true),
        sliding_window: opt_usize(text, root, "sliding_window").unwrap_or(512),
        layer_types: parse_layer_types(text, root, num_hidden_layers),
        attention_k_eq_v: opt_bool(text, root, "attention_k_eq_v").unwrap_or(false),
        num_kv_shared_layers: opt_usize(text, root, "num_kv_shared_layers").unwrap_or(0),
        use_double_wide_mlp: opt_bool(text, root, "use_double_wide_mlp").unwrap_or(false),
        attn_logit_softcapping: opt_f64(text, root, "attn_logit_softcapping").map(|v| v as f32),
        final_logit_softcapping: opt_f64(text, root, "final_logit_softcapping").map(|v| v as f32),
        rope_theta_sliding,
        partial_rotary_factor_sliding,
        rope_theta_full,
        partial_rotary_factor_full,
        enable_moe_block,
        num_experts,
        top_k_experts: opt_usize(text, root, "top_k_experts")
            .or_else(|| opt_usize(text, root, "num_experts_per_tok"))
            .unwrap_or(if enable_moe_block { 8 } else { 0 }),
        moe_intermediate_size: opt_usize(text, root, "moe_intermediate_size").unwrap_or(
            if enable_moe_block {
                intermediate_size
            } else {
                0
            },
        ),
        moe_per_expert_scale_folded_in_w2: false,
        hidden_size_per_layer_input,
        vocab_size_per_layer_input: opt_usize(text, root, "vocab_size_per_layer_input").unwrap_or(
            if hidden_size_per_layer_input > 0 {
                vocab_size
            } else {
                0
            },
        ),
        has_vision_tower: names
            .iter()
            .any(|n| n.starts_with("model.vision_tower.") || n.starts_with("vision_tower.")),
        has_unified_vision: names
            .iter()
            .any(|n| n.starts_with("model.vision_embedder.") || n.starts_with("vision_embedder.")),
        use_bidirectional_vision_attention: text
            .get("use_bidirectional_attention")
            .or_else(|| root.get("use_bidirectional_attention"))
            .and_then(Value::as_str)
            .is_some_and(|s| s.eq_ignore_ascii_case("vision") || s.eq_ignore_ascii_case("all")),
        has_mtp,
        mtp_num_layers,
        mtp_hidden_size,
    })
}

pub(super) fn resolve_gemma4_spec(
    root: &Value,
    src: &dyn WeightSource,
    tp: usize,
) -> Result<Gemma4ResolvedSpec> {
    let meta = parse_gemma4_meta(root, src)?;
    let prefix = ["model.language_model", "language_model.model", "model"]
        .into_iter()
        .find(|p| {
            src.meta(&format!("{p}.layers.0.input_layernorm.weight"))
                .is_some()
        })
        .ok_or_else(|| anyhow::anyhow!("cannot locate Gemma 4 layer 0 tensors"))?
        .to_string();
    let embed_key = first_key(
        src,
        &[
            format!("{prefix}.embed_tokens.weight"),
            "model.embed_tokens.weight".into(),
        ],
    )
    .ok_or_else(|| anyhow::anyhow!("missing Gemma 4 embed_tokens.weight"))?;
    let norm_key = first_key(
        src,
        &[format!("{prefix}.norm.weight"), "model.norm.weight".into()],
    )
    .ok_or_else(|| anyhow::anyhow!("missing Gemma 4 final norm.weight"))?;
    let wna16_cfg = detect_wna16_from_json(root);
    let lm_head_prefix = ["lm_head", "language_model.lm_head"]
        .into_iter()
        .find(|p| {
            src.meta(&format!("{p}.weight")).is_some()
                || src.meta(&format!("{p}.qweight")).is_some()
                || src.meta(&format!("{p}.weight_packed")).is_some()
        })
        .map(str::to_string);
    let lm_head_sharded = lm_head_prefix.is_some()
        && !meta.tie_word_embeddings
        && tp > 1
        && meta.vocab_size.is_multiple_of(tp);
    let mtp_prefix = if meta.has_mtp {
        ["mtp", "model.mtp", "gemma4_assistant"]
            .into_iter()
            .find(|p| {
                src.tensor_names()
                    .iter()
                    .any(|n| n.starts_with(&format!("{p}.")))
            })
            .map(str::to_string)
    } else {
        None
    };
    Ok(Gemma4ResolvedSpec {
        meta,
        prefix,
        embed_key,
        norm_key,
        lm_head_prefix,
        lm_head_sharded,
        mtp_prefix,
        wna16_cfg,
    })
}

pub(super) fn validate_gemma4_tp(meta: &Gemma4PackMeta, tp: usize) -> Result<()> {
    if !meta.num_attention_heads.is_multiple_of(tp) {
        bail!(
            "num_attention_heads={} not divisible by tp={tp}",
            meta.num_attention_heads
        );
    }
    for (label, kvh) in [
        ("num_key_value_heads", meta.num_key_value_heads),
        (
            "num_global_key_value_heads",
            meta.num_global_key_value_heads,
        ),
    ] {
        if kvh == 0
            || (kvh >= tp && !kvh.is_multiple_of(tp))
            || (kvh < tp && !tp.is_multiple_of(kvh))
        {
            bail!("invalid Gemma 4 {label}={kvh} for tp={tp}");
        }
    }
    if !meta.intermediate_size.is_multiple_of(tp) {
        bail!(
            "intermediate_size={} not divisible by tp={tp}",
            meta.intermediate_size
        );
    }
    if meta.enable_moe_block && !meta.moe_intermediate_size.is_multiple_of(tp) {
        bail!(
            "moe_intermediate_size={} not divisible by tp={tp}",
            meta.moe_intermediate_size
        );
    }
    Ok(())
}

fn parse_layer_types(text: &Value, root: &Value, num_layers: usize) -> Vec<String> {
    if let Some(arr) = text
        .get("layer_types")
        .or_else(|| root.get("layer_types"))
        .and_then(Value::as_array)
        && arr.len() == num_layers
    {
        return arr
            .iter()
            .map(|v| v.as_str().unwrap_or("sliding_attention").to_string())
            .collect();
    }
    let pat = opt_usize(text, root, "sliding_window_pattern")
        .or_else(|| opt_usize(text, root, "_sliding_window_pattern"))
        .unwrap_or(6)
        .max(1);
    (0..num_layers)
        .map(|i| {
            if (i + 1) % pat == 0 {
                "full_attention"
            } else {
                "sliding_attention"
            }
            .to_string()
        })
        .collect()
}

fn parse_dual_rope_params(text: &Value, root: &Value) -> (f64, f64, f64, f64) {
    let rp = text
        .get("rope_parameters")
        .or_else(|| root.get("rope_parameters"));
    let sl = rp.and_then(|v| v.get("sliding_attention"));
    let fl = rp.and_then(|v| v.get("full_attention"));
    (
        sl.and_then(|v| v.get("rope_theta").and_then(Value::as_f64))
            .or_else(|| opt_f64(text, root, "rope_local_base_freq"))
            .unwrap_or(10_000.0),
        sl.and_then(|v| v.get("partial_rotary_factor").and_then(Value::as_f64))
            .unwrap_or(1.0),
        fl.and_then(|v| v.get("rope_theta").and_then(Value::as_f64))
            .or_else(|| opt_f64(text, root, "rope_theta"))
            .unwrap_or(1_000_000.0),
        fl.and_then(|v| v.get("partial_rotary_factor").and_then(Value::as_f64))
            .or_else(|| opt_f64(text, root, "partial_rotary_factor"))
            .unwrap_or(1.0),
    )
}

fn detect_mtp_info(src: &dyn WeightSource, text: &Value, root: &Value) -> (bool, usize, usize) {
    let names = src.tensor_names();
    for p in ["mtp", "model.mtp", "gemma4_assistant"] {
        if let Some(m) = src.meta(&format!("{p}.pre_projection.weight")) {
            let mut n = 0usize;
            while names
                .iter()
                .any(|k| k.starts_with(&format!("{p}.layers.{n}.")))
            {
                n += 1;
            }
            let h = m
                .shape
                .first()
                .copied()
                .unwrap_or_else(|| opt_usize(text, root, "hidden_size").unwrap_or(0));
            return (true, n.max(1), h);
        }
    }
    (false, 0, 0)
}

pub(super) fn first_key(src: &dyn WeightSource, candidates: &[String]) -> Option<String> {
    candidates.iter().find(|k| src.meta(k).is_some()).cloned()
}

fn req_usize(text: &Value, root: &Value, key: &str) -> Result<usize> {
    opt_usize(text, root, key)
        .ok_or_else(|| anyhow::anyhow!("missing required Gemma 4 config key '{key}'"))
}

fn opt_usize(text: &Value, root: &Value, key: &str) -> Option<usize> {
    text.get(key)
        .or_else(|| root.get(key))
        .and_then(Value::as_u64)
        .map(|v| v as usize)
}

fn opt_bool(text: &Value, root: &Value, key: &str) -> Option<bool> {
    text.get(key)
        .or_else(|| root.get(key))
        .and_then(Value::as_bool)
}

fn opt_f64(text: &Value, root: &Value, key: &str) -> Option<f64> {
    text.get(key)
        .or_else(|| root.get(key))
        .and_then(Value::as_f64)
}
