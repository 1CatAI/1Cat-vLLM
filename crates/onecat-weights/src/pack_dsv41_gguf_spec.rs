// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 GGUF names, expected shapes (V1's `DeepseekV41Adapter`) and the
// HuggingFace-style `config.json` written from the GGUF's metadata.

use std::collections::{BTreeMap, HashMap};

use anyhow::{Result, bail};
use serde_json::{Value, json};

use crate::gguf::{GgufSource, GgufValue};
use crate::pack_dsv41_gguf::{DSV41_GGUF_ARCH, DSV41_HF_ARCH};
use crate::source::{SourceDtype, SourceTensorMeta, WeightSource};

/// llama.cpp layout names that the converted (ISTA) layout spells differently: `(llama.cpp, ours)`.
const LAYER_NAME_ALIASES: &[(&str, &str)] = &[("engram_kv.weight", "engram_wkv.weight")];
/// Per-layer tensors that may be present and are not required: the vision router bias
/// (packed when present) and llama.cpp's fused Engram gate (the Engram sidecar writer's).
const OPTIONAL_LAYER: &[&str] = &["exp_probs_b_vl.bias", "engram_gate.weight"];
/// Global tensors that may be present and are not packed here: llama.cpp's Engram table.
const OPTIONAL_GLOBAL: &[&str] = &["per_layer_token_embd.weight"];

/// Geometry of a DeepSeek-V4.1 GGUF, from its metadata (tensor shapes where metadata is silent).
#[derive(Debug, Clone)]
pub(crate) struct Dsv41GgufConfig {
    pub(crate) num_layers: usize,
    pub(crate) hidden: usize,
    pub(crate) vocab: usize,
    pub(crate) heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) q_lora_rank: usize,
    pub(crate) o_groups: usize,
    pub(crate) o_lora_rank: usize,
    pub(crate) num_experts: usize,
    pub(crate) top_k: usize,
    pub(crate) moe_inter: usize,
    pub(crate) hc_mult: usize,
    pub(crate) index_heads: usize,
    pub(crate) index_head_dim: usize,
    pub(crate) kv_source_layers: Vec<usize>,
    pub(crate) index_source_layers: Vec<usize>,
    pub(crate) engram_layers: Vec<usize>,
    pub(crate) engram_wkv_k: usize,
    pub(crate) engram_hash_heads: usize,
    pub(crate) engram_max_ngram: usize,
    pub(crate) compress_ratios: Vec<i64>,
}

struct Kv<'a> {
    src: &'a GgufSource,
}

impl Kv<'_> {
    fn get(&self, key: &str) -> Option<&GgufValue> {
        self.src.metadata().get(&format!("{DSV41_GGUF_ARCH}.{key}"))
    }
    fn usize(&self, key: &str) -> Option<usize> {
        self.get(key).and_then(scalar_usize)
    }
    fn f64(&self, key: &str) -> Option<f64> {
        self.get(key).and_then(scalar_f64)
    }
    fn list(&self, key: &str) -> Option<Vec<i64>> {
        let arr = self.get(key)?.as_array()?;
        arr.iter().map(scalar_i64).collect()
    }
}

// The converter writes some scalars as one-element arrays; read either form.
fn scalar_usize(v: &GgufValue) -> Option<usize> {
    v.as_usize()
        .or_else(|| v.as_array().and_then(|a| a.first()).and_then(scalar_usize))
}
fn scalar_i64(v: &GgufValue) -> Option<i64> {
    v.as_i64()
        .or_else(|| v.as_array().and_then(|a| a.first()).and_then(scalar_i64))
}
fn scalar_f64(v: &GgufValue) -> Option<f64> {
    v.as_f64()
        .or_else(|| v.as_i64().map(|i| i as f64))
        .or_else(|| v.as_array().and_then(|a| a.first()).and_then(scalar_f64))
}

fn layer_ids(v: Option<Vec<i64>>, default: &[usize]) -> Vec<usize> {
    v.map(|l| {
        l.into_iter()
            .filter_map(|x| usize::try_from(x).ok())
            .collect()
    })
    .unwrap_or_else(|| default.to_vec())
}

impl Dsv41GgufConfig {
    pub(crate) fn from_source(src: &GgufSource) -> Result<Self> {
        let kv = Kv { src };
        let embd = src
            .meta("token_embd.weight")
            .ok_or_else(|| anyhow::anyhow!("DeepSeek-V4.1 GGUF missing 'token_embd.weight'"))?;
        if embd.shape.len() != 2 {
            bail!("'token_embd.weight' expected 2D, got {:?}", embd.shape);
        }
        let (vocab, hidden) = (embd.shape[0], embd.shape[1]);
        let num_layers = kv.usize("block_count").unwrap_or_else(|| {
            (0..)
                .take_while(|n| src.meta(&format!("blk.{n}.attn_norm.weight")).is_some())
                .count()
        });
        let exps = src.meta("blk.0.ffn_gate_exps.weight");
        let engram_heads = kv.usize("engram_n_heads").unwrap_or(8);
        let engram_head_dim = kv.usize("engram_head_dim").unwrap_or(256);
        let engram_max_ngram = kv.usize("engram_max_ngram_size").unwrap_or(4);
        let engram_present = kv.get("engram.present").and_then(GgufValue::as_bool);
        let engram_layers = if engram_present == Some(false) {
            Vec::new()
        } else {
            layer_ids(kv.list("engram.layer_ids"), &[1, 14])
        };
        Ok(Self {
            num_layers,
            hidden,
            vocab,
            heads: kv.usize("attention.head_count").unwrap_or(64),
            head_dim: kv.usize("attention.key_length").unwrap_or(512),
            q_lora_rank: kv.usize("attention.q_lora_rank").unwrap_or(1280),
            o_groups: kv.usize("attention.output_group_count").unwrap_or(8),
            o_lora_rank: kv.usize("attention.output_lora_rank").unwrap_or(1024),
            num_experts: kv
                .usize("expert_count")
                .or_else(|| exps.and_then(|m| m.shape.first().copied()))
                .unwrap_or(384),
            top_k: kv.usize("expert_used_count").unwrap_or(6),
            moe_inter: kv
                .usize("expert_feed_forward_length")
                .or_else(|| exps.and_then(|m| m.shape.get(1).copied()))
                .unwrap_or(2304),
            hc_mult: kv.usize("hyper_connection.count").unwrap_or(4),
            index_heads: kv.usize("attention.indexer.head_count").unwrap_or(32),
            index_head_dim: kv.usize("attention.indexer.key_length").unwrap_or(128),
            kv_source_layers: layer_ids(kv.list("kv_source_layer_ids"), &[2, 8, 14, 20]),
            index_source_layers: layer_ids(
                kv.list("index_source_layer_ids"),
                &[2, 8, 14, 20, 24, 28, 32, 36],
            ),
            engram_layers,
            engram_wkv_k: engram_heads * engram_head_dim * engram_max_ngram.saturating_sub(1),
            engram_hash_heads: engram_heads * engram_max_ngram.saturating_sub(1),
            engram_max_ngram,
            compress_ratios: kv.list("attention.compress_ratios").unwrap_or_default(),
        })
    }

    /// Every tensor the converted layout must carry, with its GGUF `ne` shape (fastest dim first):
    /// the same set and shapes as V1's `DeepseekV41Adapter.expected_shapes`.
    pub(crate) fn expected_shapes(&self) -> BTreeMap<String, Vec<usize>> {
        let (h, inter, e, hc) = (self.hidden, self.moe_inter, self.num_experts, self.hc_mult);
        let hd = self.head_dim;
        let common: Vec<(&str, Vec<usize>)> = vec![
            ("attn_norm.weight", vec![h]),
            ("ffn_norm.weight", vec![h]),
            ("attn_q_a.weight", vec![h, self.q_lora_rank]),
            ("attn_q_a_norm.weight", vec![self.q_lora_rank]),
            ("attn_q_b.weight", vec![self.q_lora_rank, self.heads * hd]),
            ("attn_kv.weight", vec![h, hd]),
            ("attn_kv_a_norm.weight", vec![hd]),
            (
                "attn_output_a.weight",
                vec![
                    self.heads * hd / self.o_groups.max(1),
                    self.o_lora_rank,
                    self.o_groups,
                ],
            ),
            (
                "attn_output_b.weight",
                vec![self.o_groups * self.o_lora_rank, h],
            ),
            ("attn_sinks.weight", vec![self.heads]),
            ("ffn_gate_inp.weight", vec![h, e]),
            ("exp_probs_b.bias", vec![e]),
            ("ffn_gate_exps.weight", vec![h, inter, e]),
            ("ffn_up_exps.weight", vec![h, inter, e]),
            ("ffn_down_exps.weight", vec![inter, h, e]),
            ("ffn_gate_shexp.weight", vec![h, inter]),
            ("ffn_up_shexp.weight", vec![h, inter]),
            ("ffn_down_shexp.weight", vec![inter, h]),
            ("hc_attn_fn.weight", vec![hc * h, (2 + hc) * hc]),
            ("hc_attn_base.weight", vec![(2 + hc) * hc]),
            ("hc_attn_scale.weight", vec![3]),
            ("hc_ffn_fn.weight", vec![hc * h, (2 + hc) * hc]),
            ("hc_ffn_base.weight", vec![(2 + hc) * hc]),
            ("hc_ffn_scale.weight", vec![3]),
        ];
        let mut out = BTreeMap::new();
        out.insert("token_embd.weight".to_string(), vec![h, self.vocab]);
        out.insert("output.weight".to_string(), vec![h, self.vocab]);
        out.insert("output_norm.weight".to_string(), vec![h]);
        if !self.engram_layers.is_empty() {
            out.insert("engram_token_map.weight".to_string(), vec![self.vocab]);
            out.insert(
                "engram_primes.weight".to_string(),
                vec![self.engram_hash_heads, 2],
            );
            out.insert(
                "engram_offsets.weight".to_string(),
                vec![self.engram_hash_heads, 2],
            );
            out.insert(
                "engram_multipliers.weight".to_string(),
                vec![self.engram_max_ngram, 2],
            );
        }
        for l in 0..self.num_layers {
            let mut v = common.clone();
            if self.kv_source_layers.contains(&l) {
                v.push(("attn_compressor_kv.weight", vec![h, hd]));
                v.push(("attn_compressor_norm.weight", vec![hd]));
                v.push(("indexer.attn_k.weight", vec![hd, self.index_head_dim]));
                v.push(("indexer.k_norm.weight", vec![self.index_head_dim]));
                if self.compress_ratios.get(l) == Some(&2) {
                    v.push(("attn_compressor_gate.weight", vec![h, hd]));
                }
            }
            if self.index_source_layers.contains(&l) {
                v.push((
                    "indexer.attn_q_b.weight",
                    vec![self.q_lora_rank, self.index_heads * self.index_head_dim],
                ));
                v.push(("indexer.proj.weight", vec![h, self.index_heads]));
            }
            if self.engram_layers.contains(&l) {
                v.push(("engram_q.weight", vec![h, hc]));
                v.push(("engram_k.weight", vec![h, hc]));
                v.push(("engram_wkv.weight", vec![self.engram_wkv_k, (hc + 1) * h]));
            }
            for (n, s) in v {
                out.insert(format!("blk.{l}.{n}"), s);
            }
        }
        out
    }
}

/// The GGUF's tensors under the converted layout's names (`LAYER_NAME_ALIASES` applied).
pub(crate) struct Dsv41Tensors<'a> {
    pub(crate) src: &'a GgufSource,
    names: HashMap<String, String>,
}

impl<'a> Dsv41Tensors<'a> {
    pub(crate) fn new(src: &'a GgufSource) -> Self {
        let mut names = HashMap::new();
        for raw in src.tensor_names() {
            let canon = LAYER_NAME_ALIASES
                .iter()
                .find_map(|(theirs, ours)| {
                    raw.strip_suffix(theirs)
                        .filter(|p| p.starts_with("blk.") && p.ends_with('.'))
                        .map(|p| format!("{p}{ours}"))
                })
                .unwrap_or_else(|| raw.to_string());
            names.insert(canon, raw.to_string());
        }
        Self { src, names }
    }

    pub(crate) fn key(&self, canon: &str) -> Option<&str> {
        self.names.get(canon).map(String::as_str)
    }

    pub(crate) fn meta(&self, canon: &str) -> Option<&'a SourceTensorMeta> {
        self.key(canon).and_then(|k| self.src.meta(k))
    }

    pub(crate) fn req(&self, canon: &str) -> Result<(&str, &'a SourceTensorMeta)> {
        let k = self
            .key(canon)
            .ok_or_else(|| anyhow::anyhow!("DeepSeek-V4.1 GGUF missing '{canon}'"))?;
        let m = self
            .src
            .meta(k)
            .ok_or_else(|| anyhow::anyhow!("DeepSeek-V4.1 GGUF missing '{k}'"))?;
        Ok((k, m))
    }

    /// Checks names, shapes and expert formats against `cfg` before anything is written.
    pub(crate) fn validate(&self, cfg: &Dsv41GgufConfig) -> Result<()> {
        let expected = cfg.expected_shapes();
        let mut missing = Vec::new();
        let mut bad_shape = Vec::new();
        for (name, ne) in &expected {
            let Some(m) = self.meta(name) else {
                // llama.cpp's fused Engram gate stands in for engram_q / engram_k.
                let fused_gate = name
                    .strip_suffix("engram_q.weight")
                    .or_else(|| name.strip_suffix("engram_k.weight"))
                    .and_then(|base| self.meta(&format!("{base}engram_gate.weight")));
                if fused_gate.is_none() {
                    missing.push(name.clone());
                }
                continue;
            };
            let got: Vec<usize> = m.shape.iter().rev().copied().collect();
            let flat_ok = name.ends_with(".attn_output_a.weight")
                && got.len() == 2
                && got[0] == ne[0]
                && got[1] == ne[1] * ne[2];
            if got != *ne && !flat_ok {
                bad_shape.push(format!("{name}: {got:?} != {ne:?}"));
            }
        }
        let extra: Vec<&String> = self
            .names
            .keys()
            .filter(|n| !expected.contains_key(*n))
            .filter(|n| {
                !OPTIONAL_GLOBAL.contains(&n.as_str())
                    && !n
                        .split_once('.')
                        .and_then(|(_, rest)| rest.split_once('.'))
                        .is_some_and(|(_, suffix)| OPTIONAL_LAYER.contains(&suffix))
            })
            .collect();
        if !missing.is_empty() || !extra.is_empty() || !bad_shape.is_empty() {
            missing.sort();
            let mut extra: Vec<&String> = extra;
            extra.sort();
            bail!(
                "DeepSeek-V4.1 GGUF tensor set mismatch: missing {} {:?}, extra {} {:?}, shape {:?}",
                missing.len(),
                &missing[..missing.len().min(8)],
                extra.len(),
                &extra[..extra.len().min(8)],
                &bad_shape[..bad_shape.len().min(8)]
            );
        }
        for l in 0..cfg.num_layers {
            let (_, g) = self.req(&format!("blk.{l}.ffn_gate_exps.weight"))?;
            let (_, u) = self.req(&format!("blk.{l}.ffn_up_exps.weight"))?;
            let (_, d) = self.req(&format!("blk.{l}.ffn_down_exps.weight"))?;
            if g.dtype != u.dtype {
                bail!(
                    "DeepSeek-V4.1 GGUF layer {l}: gate/up expert formats differ ({:?} vs {:?})",
                    g.dtype,
                    u.dtype
                );
            }
            for (what, m) in [("gate/up", g), ("down", d)] {
                if m.dtype.onecw_gguf_dtype_str().is_none() {
                    bail!(
                        "DeepSeek-V4.1 GGUF layer {l}: {what} experts {:?} have no native GGML kernel",
                        m.dtype
                    );
                }
            }
        }
        Ok(())
    }
}

fn ggml_name(dtype: SourceDtype) -> &'static str {
    dtype
        .onecw_gguf_dtype_str()
        .and_then(|s| s.strip_prefix("gguf_"))
        .unwrap_or("f16")
}

/// HuggingFace-style `config.json` (the 1214 checkpoint's structure) from the GGUF's metadata,
/// marked `quant_method: gguf` so the planner picks `QuantScheme::GgufNative`.
pub(crate) fn dsv41_gguf_config_json(src: &GgufSource) -> Result<Value> {
    let cfg = Dsv41GgufConfig::from_source(src)?;
    let kv = Kv { src };
    let md = src.metadata();
    // Expert bytes dominate: name the format most expert weights use and the average bits.
    let (mut counts, mut bits, mut elems) = (BTreeMap::<&str, usize>::new(), 0f64, 0f64);
    for l in 0..cfg.num_layers {
        for p in ["gate", "up", "down"] {
            if let Some(m) = src.meta(&format!("blk.{l}.ffn_{p}_exps.weight")) {
                *counts.entry(ggml_name(m.dtype)).or_default() += m.num_elements();
                bits += m.num_elements() as f64 * f64::from(m.dtype.bits_per_weight());
                elems += m.num_elements() as f64;
            }
        }
    }
    let primary = counts
        .iter()
        .max_by_key(|(_, n)| **n)
        .map_or("f16", |(k, _)| *k);
    let avg_bpw = if elems > 0.0 { bits / elems } else { 16.0 };
    let f = |key: &str, d: f64| kv.f64(key).unwrap_or(d);
    let u = |key: &str, d: usize| kv.usize(key).unwrap_or(d);
    let list = |key: &str| kv.list(key).unwrap_or_default();
    let swiglu = kv
        .get("swiglu_clamp_exp")
        .and_then(scalar_f64)
        .unwrap_or(10.0);
    let rope_type = kv
        .get("rope.scaling.type")
        .and_then(GgufValue::as_str)
        .unwrap_or("yarn");
    let scoring = kv
        .get("expert_scoring_func")
        .and_then(GgufValue::as_str)
        .unwrap_or("sqrtsoftplus");
    let tok_id = |k: &str| md.get(k).and_then(GgufValue::as_i64);
    let mut text = json!({
        "model_type": "deepseek_v41_text",
        "vocab_size": cfg.vocab,
        "hidden_size": cfg.hidden,
        "moe_intermediate_size": cfg.moe_inter,
        "num_hidden_layers": cfg.num_layers,
        "num_attention_heads": cfg.heads,
        "num_key_value_heads": u("attention.head_count_kv", 1),
        "head_dim": cfg.head_dim,
        "qk_rope_head_dim": u("rope.dimension_count", 64),
        "q_lora_rank": cfg.q_lora_rank,
        "o_lora_rank": cfg.o_lora_rank,
        "o_groups": cfg.o_groups,
        "hidden_act": "silu",
        "swiglu_limit": swiglu,
        "rms_norm_eps": f("attention.layer_norm_rms_epsilon", 1e-20),
        "attention_bias": false,
        "tie_word_embeddings": false,
        "max_position_embeddings": u("context_length", 1_048_576),
        "rope_theta": f("rope.freq_base", 10_000.0),
        "rope_scaling": {
            "rope_type": rope_type,
            "factor": f("rope.scaling.factor", 16.0),
            "beta_fast": f("rope.scaling.yarn_beta_fast", 32.0),
            "beta_slow": f("rope.scaling.yarn_beta_slow", 1.0),
            "original_max_position_embeddings": u("rope.scaling.original_context_length", 65_536),
        },
        "n_routed_experts": cfg.num_experts,
        "n_shared_experts": u("expert_shared_count", 1),
        "num_experts_per_tok": cfg.top_k,
        "scoring_func": scoring,
        "topk_method": "noaux_tc",
        "norm_topk_prob": kv.get("expert_weights_norm").and_then(GgufValue::as_bool).unwrap_or(true),
        "routed_scaling_factor": f("expert_weights_scale", 1.5),
        "sliding_window": u("attention.sliding_window", 128),
        "compress_ratios": cfg.compress_ratios,
        "compress_rope_theta": f("attention.compress_rope_freq_base", 160_000.0),
        "kv_source_layer_ids": cfg.kv_source_layers,
        "index_source_layer_ids": cfg.index_source_layers,
        "index_n_heads": cfg.index_heads,
        "index_head_dim": cfg.index_head_dim,
        "index_topk": u("attention.indexer.top_k", 512),
        "candidate_source_layer_id": u("attention.candidate_source_layer_id", 20),
        "candidate_topk_blocks": u("attention.candidate_topk_blocks", 2048),
        "candidate_block_size": u("attention.candidate_block_size", 8),
        "hc_mult": cfg.hc_mult,
        "hc_sinkhorn_iters": u("hyper_connection.sinkhorn_iterations", 20),
        "hc_eps": f("hyper_connection.epsilon", 1e-6),
    });
    if let Some(t) = text.as_object_mut()
        && !cfg.engram_layers.is_empty()
    {
        t.insert("engram_layer_ids".into(), json!(cfg.engram_layers));
        t.insert(
            "engram_num_embeddings".into(),
            json!(list("engram.num_embeddings")),
        );
        t.insert("engram_max_ngram_size".into(), json!(cfg.engram_max_ngram));
        t.insert(
            "engram_vocab_size".into(),
            json!(u("engram_vocab_size", 16_000_000)),
        );
        t.insert("engram_n_heads".into(), json!(u("engram_n_heads", 8)));
        t.insert("engram_head_dim".into(), json!(u("engram_head_dim", 256)));
        t.insert(
            "engram_pad_token_id".into(),
            json!(u("engram_pad_token_id", 2)),
        );
        t.insert(
            "engram_compressed_vocab_size".into(),
            json!(u("engram_compressed_vocab_size", 99_092)),
        );
    }
    let mut root = json!({
        "architectures": [DSV41_HF_ARCH],
        "model_type": "deepseek_v41",
        "gguf_architecture": DSV41_GGUF_ARCH,
        "torch_dtype": "float16",
        "quantization_config": {
            "quant_method": "gguf",
            "ggml_type": primary,
            "avg_bits_per_weight": (avg_bpw * 100.0).round() / 100.0,
        },
        "text_config": text,
    });
    if let Some(r) = root.as_object_mut() {
        for (key, field) in [
            ("tokenizer.ggml.bos_token_id", "bos_token_id"),
            ("tokenizer.ggml.eos_token_id", "eos_token_id"),
            ("tokenizer.ggml.padding_token_id", "pad_token_id"),
        ] {
            if let Some(id) = tok_id(key) {
                r.insert(field.into(), json!(id));
            }
        }
    }
    Ok(root)
}
