// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — HuggingFace config inspection, architecture detection, and specialized dispatch.

use std::fs;
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde_json::Value;

use crate::hf_linear::has_linear;
use crate::pack_dsv41::{
    DsparkPackOptions, Dsv41PackOptions, pack_deepseek_v41_dspark, pack_deepseek_v41_stage,
};
use crate::pack_gemma4::{Gemma4PackOptions, pack_gemma4_to_onecw};
use crate::pack_inkling2::{Inkling2PackOptions, pack_inkling2_to_onecw};
use crate::pack_mistral5::{Mistral5PackOptions, is_mistral5_params_json, pack_mistral5_to_onecw};
use crate::pack_muse_glimmer::{MuseGlimmerPackOptions, pack_muse_glimmer_to_onecw};
use crate::pack_qwen4::{Qwen4PackOptions, pack_qwen4_to_onecw};
use crate::safetensors::SafetensorsSource;
use crate::source::WeightSource;

use super::{HfPackOptions, PackSummary};

pub(super) struct HfPackSpec {
    pub(super) arch: String,
    pub(super) prefix: String,
    pub(super) mtp_prefix: Option<String>,
    pub(super) num_layers: usize,
    pub(super) num_heads: usize,
    pub(super) num_kv_heads: usize,
    pub(super) head_dim: usize,
    pub(super) attn_output_gate: bool,
    pub(super) key_dim: usize,
    pub(super) val_dim: usize,
    pub(super) linear_v_heads: usize,
    pub(super) is_linear_layer: Vec<bool>,
    pub(super) embed_key: String,
    pub(super) norm_key: String,
    pub(super) lm_head_key: Option<String>,
    pub(super) lm_head_sharded: bool,
}

pub(super) fn build_hf_spec(
    cfg_dir: &Path,
    src: &SafetensorsSource,
    tp_size: usize,
) -> Result<HfPackSpec> {
    let cfg_path = cfg_dir.join("config.json");
    let raw_cfg = fs::read_to_string(&cfg_path)
        .with_context(|| format!("failed to read '{}'", cfg_path.display()))?;
    let root: Value = serde_json::from_str(&raw_cfg)
        .with_context(|| format!("failed to parse '{}'", cfg_path.display()))?;
    let text = root.get("text_config").unwrap_or(&root);

    let arch = root
        .get("architectures")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(Value::as_str)
        .unwrap_or("Qwen3_5ForConditionalGeneration")
        .to_string();

    let num_layers = req_usize(text, "num_hidden_layers")?;
    let hidden_size = req_usize(text, "hidden_size")?;
    let num_heads = req_usize(text, "num_attention_heads")?;
    let num_kv_heads = opt_usize(text, "num_key_value_heads").unwrap_or(num_heads);
    let head_dim = opt_usize(text, "head_dim").unwrap_or_else(|| hidden_size / num_heads.max(1));
    let tie_word_embeddings = text
        .get("tie_word_embeddings")
        .or_else(|| root.get("tie_word_embeddings"))
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let linear_k_heads = opt_usize(text, "linear_num_key_heads").unwrap_or(16);
    let linear_v_heads = opt_usize(text, "linear_num_value_heads").unwrap_or(48);
    let linear_k_dim = opt_usize(text, "linear_key_head_dim").unwrap_or(128);
    let linear_v_dim = opt_usize(text, "linear_value_head_dim").unwrap_or(128);
    let key_dim = linear_k_heads * linear_k_dim;
    let val_dim = linear_v_heads * linear_v_dim;

    let prefix = detect_hf_prefix(src);
    let mtp_prefix = detect_mtp_prefix(src);

    let is_linear_layer = resolve_layer_types(text, src, &prefix, num_layers)?;
    if is_linear_layer.iter().any(|&is_lin| !is_lin) {
        if num_heads == 0 || !num_heads.is_multiple_of(tp_size) {
            bail!("num_attention_heads={num_heads} not divisible by tp={tp_size}");
        }
        if num_kv_heads == 0 {
            bail!("num_key_value_heads must be > 0");
        }
        if num_kv_heads >= tp_size {
            if !num_kv_heads.is_multiple_of(tp_size) {
                bail!("num_key_value_heads={num_kv_heads} not divisible by tp={tp_size}");
            }
        } else if !tp_size.is_multiple_of(num_kv_heads) {
            bail!(
                "tp={tp_size} must be divisible by num_key_value_heads={num_kv_heads} for KV replication"
            );
        }
    }
    if is_linear_layer.iter().any(|&is_lin| is_lin)
        && (!linear_k_heads.is_multiple_of(tp_size) || !linear_v_heads.is_multiple_of(tp_size))
    {
        bail!(
            "GDN heads (linear_num_key_heads={linear_k_heads}, linear_num_value_heads={linear_v_heads}) not divisible by tp={tp_size}"
        );
    }
    let attn_output_gate =
        resolve_attn_output_gate(text, src, &prefix, &is_linear_layer, num_heads, head_dim);

    let embed_key = resolve_key(
        src,
        &[
            format!("{prefix}.embed_tokens.weight"),
            "model.language_model.embed_tokens.weight".to_string(),
            "model.embed_tokens.weight".to_string(),
        ],
    )
    .ok_or_else(|| anyhow::anyhow!("could not locate embed_tokens.weight in safetensors"))?;

    let norm_key = resolve_key(
        src,
        &[
            format!("{prefix}.norm.weight"),
            "model.language_model.norm.weight".to_string(),
            "model.norm.weight".to_string(),
        ],
    )
    .ok_or_else(|| anyhow::anyhow!("could not locate final norm.weight in safetensors"))?;

    let lm_head_key = resolve_key(
        src,
        &[
            "lm_head.weight".to_string(),
            format!("{prefix}.lm_head.weight"),
            "model.lm_head.weight".to_string(),
        ],
    );
    let lm_head_sharded = match (&lm_head_key, tie_word_embeddings) {
        (Some(k), false) if tp_size > 1 => src
            .meta(k)
            .is_some_and(|m| m.shape.len() == 2 && m.shape[0] % tp_size == 0),
        (None, false) => bail!("lm_head.weight not found and tie_word_embeddings=false"),
        _ => false,
    };

    Ok(HfPackSpec {
        arch,
        prefix,
        mtp_prefix,
        num_layers,
        num_heads,
        num_kv_heads,
        head_dim,
        attn_output_gate,
        key_dim,
        val_dim,
        linear_v_heads,
        is_linear_layer,
        embed_key,
        norm_key,
        lm_head_key,
        lm_head_sharded,
    })
}

fn detect_hf_prefix(src: &SafetensorsSource) -> String {
    let names = src.tensor_names();
    for (needle, prefix) in [
        ("model.language_model.layers.", "model.language_model"),
        ("language_model.model.layers.", "language_model.model"),
        ("model.layers.", "model"),
    ] {
        if names.iter().any(|n| n.starts_with(needle)) {
            return prefix.to_string();
        }
    }
    "model".to_string()
}

fn detect_mtp_prefix(src: &SafetensorsSource) -> Option<String> {
    for cand in ["mtp", "model.mtp"] {
        if has_linear(src, &format!("{cand}.fc")) {
            return Some(cand.to_string());
        }
    }
    None
}

fn resolve_key(src: &SafetensorsSource, candidates: &[String]) -> Option<String> {
    candidates.iter().find(|k| src.meta(k).is_some()).cloned()
}

fn resolve_layer_types(
    text: &Value,
    src: &SafetensorsSource,
    prefix: &str,
    num_layers: usize,
) -> Result<Vec<bool>> {
    if let Some(arr) = text.get("layer_types").and_then(Value::as_array) {
        if arr.len() != num_layers {
            bail!(
                "layer_types len {} != num_hidden_layers {num_layers}",
                arr.len()
            );
        }
        return Ok(arr
            .iter()
            .map(|v| matches!(v.as_str(), Some("linear_attention" | "gdn")))
            .collect());
    }
    let has_gdn = src
        .meta(&format!("{prefix}.layers.0.linear_attn.conv1d.weight"))
        .is_some()
        || has_linear(src, &format!("{prefix}.layers.0.linear_attn.in_proj_qkv"));
    if !has_gdn {
        return Ok(vec![false; num_layers]);
    }
    let interval = opt_usize(text, "full_attention_interval")
        .unwrap_or(4)
        .max(1);
    Ok((0..num_layers).map(|i| (i + 1) % interval != 0).collect())
}

fn resolve_attn_output_gate(
    text: &Value,
    src: &SafetensorsSource,
    prefix: &str,
    is_linear_layer: &[bool],
    num_heads: usize,
    head_dim: usize,
) -> bool {
    if let Some(v) = text.get("attn_output_gate").and_then(Value::as_bool) {
        return v;
    }
    if let Some(full_idx) = is_linear_layer.iter().position(|&lin| !lin) {
        let base = format!("{prefix}.layers.{full_idx}.self_attn.q_proj");
        let meta = src
            .meta(&format!("{base}.weight_packed"))
            .or_else(|| src.meta(&format!("{base}.weight")));
        if let Some(m) = meta
            && let Some(&dim0) = m.shape.first()
        {
            return dim0 == 2 * num_heads * head_dim;
        }
    }
    false
}

fn req_usize(v: &Value, key: &str) -> Result<usize> {
    opt_usize(v, key).ok_or_else(|| anyhow::anyhow!("config.json missing required integer '{key}'"))
}

fn opt_usize(v: &Value, key: &str) -> Option<usize> {
    v.get(key).and_then(Value::as_u64).map(|x| x as usize)
}

fn dispatch_mistral5(cfg_dir: &Path, out_dir: &Path, opts: &HfPackOptions) -> Result<PackSummary> {
    if opts.pp_size != 1 {
        bail!("Mistral 5 packer requires pp_size=1 (got {})", opts.pp_size);
    }
    let m5_opts = Mistral5PackOptions {
        tp_size: opts.tp_size,
        dflash2_dir: opts.dflash2_dir.clone(),
        dedup_replicated: opts.dedup_replicated,
        skip_embedded_mtp: opts.dflash2_dir.is_some(),
        ..Mistral5PackOptions::default()
    };
    pack_mistral5_to_onecw(cfg_dir, out_dir, &m5_opts)
}

pub(super) fn dispatch_specialized_family(
    cfg_dir: &Path,
    out_dir: &Path,
    opts: &HfPackOptions,
) -> Result<Option<PackSummary>> {
    let cfg_path = cfg_dir.join("config.json");
    if !cfg_path.is_file() {
        let params_path = cfg_dir.join("params.json");
        if params_path.is_file() {
            let root: Value = serde_json::from_str(&fs::read_to_string(&params_path)?)?;
            if is_mistral5_params_json(&root) {
                return Ok(Some(dispatch_mistral5(cfg_dir, out_dir, opts)?));
            }
        }
        return Ok(None);
    }
    let root: Value = serde_json::from_str(&fs::read_to_string(&cfg_path)?)?;
    let text = root.get("text_config").unwrap_or(&root);
    let arch = root
        .get("architectures")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    let mt = text
        .get("model_type")
        .or_else(|| root.get("model_type"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    if arch.contains("mistral5")
        || mt.contains("mistral5")
        || arch.contains("nemochonk")
        || mt.contains("nemochonk")
    {
        return Ok(Some(dispatch_mistral5(cfg_dir, out_dir, opts)?));
    }
    let num_experts = opt_usize(text, "num_experts")
        .or_else(|| opt_usize(text, "n_routed_experts"))
        .unwrap_or(0);
    let num_hidden_layers = opt_usize(text, "num_hidden_layers").unwrap_or(0);
    let is_standalone_dspark = arch.contains("dspark")
        || ((root.get("dspark_n_routed_experts").is_some()
            || text.get("dspark_n_routed_experts").is_some())
            && num_hidden_layers > 0
            && num_hidden_layers <= 8);
    if is_standalone_dspark {
        let ds_opts = DsparkPackOptions {
            tp_size: opts.tp_size,
            embed_from: opts.embed_from.clone(),
            dedup_replicated: opts.dedup_replicated,
            ..DsparkPackOptions::default()
        };
        return Ok(Some(pack_deepseek_v41_dspark(cfg_dir, out_dir, &ds_opts)?));
    }
    if arch.contains("deepseek") || mt.contains("deepseek") {
        let v41_opts = Dsv41PackOptions {
            tp_size: opts.tp_size,
            pp_size: opts.pp_size,
            pp_stage: opts.pp_stage,
            layer_split: opts.layer_split.clone(),
            dspark_dir: opts.dspark_dir.clone(),
            dedup_replicated: opts.dedup_replicated,
            ..Dsv41PackOptions::default()
        };
        return Ok(Some(pack_deepseek_v41_stage(cfg_dir, out_dir, &v41_opts)?));
    }
    if arch.contains("muse_glimmer")
        || arch.contains("museglimmer")
        || mt.contains("muse_glimmer")
        || mt.contains("museglimmer")
    {
        if opts.pp_size != 1 {
            bail!(
                "Muse-Glimmer packer requires pp_size=1 (got {})",
                opts.pp_size
            );
        }
        let mg_opts = MuseGlimmerPackOptions {
            tp_size: opts.tp_size,
            dflash2_dir: opts.dflash2_dir.clone(),
            prepack_qpn2: opts.prepack_qpn2,
            dedup_replicated: opts.dedup_replicated,
        };
        return Ok(Some(pack_muse_glimmer_to_onecw(
            cfg_dir, out_dir, &mg_opts,
        )?));
    }
    if arch.contains("gemma4") || mt.contains("gemma4") {
        if opts.pp_size != 1 {
            bail!("Gemma 4 packer requires pp_size=1 (got {})", opts.pp_size);
        }
        let g4_opts = Gemma4PackOptions {
            tp_size: opts.tp_size,
            dedup_replicated: opts.dedup_replicated,
            prepack_qpn2: opts.prepack_qpn2,
            fold_per_expert_scale: true,
        };
        return Ok(Some(pack_gemma4_to_onecw(cfg_dir, out_dir, &g4_opts)?));
    }
    if arch.contains("inkling2") || mt.contains("inkling2") {
        if opts.pp_size != 1 {
            bail!("Inkling2 packer requires pp_size=1 (got {})", opts.pp_size);
        }
        let ink_opts = Inkling2PackOptions {
            tp_size: opts.tp_size,
            dspark_dir: opts.dspark_dir.clone(),
            dedup_replicated: opts.dedup_replicated,
        };
        return Ok(Some(pack_inkling2_to_onecw(cfg_dir, out_dir, &ink_opts)?));
    }
    if arch.contains("qwen4")
        || mt.contains("qwen4")
        || ((arch.contains("qwen3_5")
            || arch.contains("qwen3_6")
            || mt.contains("qwen3_5_moe")
            || mt.contains("qwen3_6_moe"))
            && num_experts > 0)
    {
        if opts.pp_size != 1 {
            bail!("Qwen4-MoE packer requires pp_size=1 (got {})", opts.pp_size);
        }
        let q4_opts = Qwen4PackOptions {
            tp_size: opts.tp_size,
            dflash2_dir: opts.dflash2_dir.clone(),
            dedup_replicated: opts.dedup_replicated,
            skip_ple_if_exists: true,
        };
        return Ok(Some(pack_qwen4_to_onecw(cfg_dir, out_dir, &q4_opts)?));
    }
    Ok(None)
}
