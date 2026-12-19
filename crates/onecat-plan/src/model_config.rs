// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — HuggingFace config.json / Mistral params.json parser across all V2 model families.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelFamily {
    Qwen35Dense,
    Qwen4Moe,
    DeepseekV41,
    Inkling2,
    Gemma4,
    Mistral5,
    MuseGlimmer,
}

impl ModelFamily {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Qwen35Dense => "qwen35_dense",
            Self::Qwen4Moe => "qwen4_moe",
            Self::DeepseekV41 => "deepseek_v41",
            Self::Inkling2 => "inkling2",
            Self::Gemma4 => "gemma4",
            Self::Mistral5 => "mistral5",
            Self::MuseGlimmer => "muse_glimmer",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerKind {
    LinearAttention,
    FullAttention,
    QsaAttention,
    MlaAttention,
    MoeFfn,
    DenseFfn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantScheme {
    Fp16,
    Nvfp4,
    Fp8Block,
    Mxfp4,
    Awq,
    Gptq,
    W4A16,
    W8A16,
    GgufNative,
}

impl QuantScheme {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Nvfp4 => "nvfp4_group16",
            Self::Fp8Block => "fp8_e4m3_block",
            Self::Mxfp4 => "mxfp4_ue8m0",
            Self::Awq => "awq_w4a16",
            Self::Gptq => "gptq_w4a16",
            Self::W4A16 => "w4a16",
            Self::W8A16 => "w8a16",
            Self::GgufNative => "gguf_native",
        }
    }
}

/// Source locations shared by ranks of one engine, never serialized into model metadata.
#[derive(Debug, Default)]
pub struct ModelSources {
    pub model_dir: PathBuf,
    pub pack_dir: PathBuf,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    #[serde(skip)]
    pub sources: Arc<ModelSources>,
    #[serde(default)]
    pub has_dflash2: bool,
    pub family: ModelFamily,
    pub architecture: String,
    pub model_type: String,
    pub quant_scheme: QuantScheme,
    #[serde(default)]
    pub quant_bits_per_weight: f32,
    pub vocab_size: usize,
    #[serde(default)]
    pub unpadded_vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    #[serde(default)]
    pub loop_extra_kv_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub max_position_embeddings: usize,
    pub tie_word_embeddings: bool,
    pub rope_theta: f64,
    pub partial_rotary_factor: f64,
    pub rotary_dim: usize,
    pub yarn_factor: f64,
    #[serde(default)]
    pub mrope_section: Option<[i32; 3]>,
    #[serde(default)]
    pub mrope_interleaved: Option<bool>,
    pub attn_output_gate: bool,
    pub gemma_rms_norm: bool,
    pub layer_types: Vec<LayerKind>,

    // GDN / Linear attention parameters
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,

    // MoE parameters
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub norm_topk_prob: bool,
    pub decoder_sparse_step: usize,
    /// Enables default MoE Decode Context Parallelism (DCP) when `num_kv_heads < tp_size`.
    /// Defaults to `true`; can be explicitly disabled via `"dcp_enabled": false` in config.json.
    #[serde(default = "default_dcp_enabled")]
    pub dcp_enabled: bool,

    // MTP speculative decoding parameters
    pub mtp_num_hidden_layers: usize,

    // Mistral 5 hybrid pattern, GDP, LatentMoE, wide-residual, DSA & MTP depth parameters
    #[serde(default)]
    pub hybrid_layer_pattern: String,
    #[serde(default)]
    pub gdp_householder_rank: usize,
    #[serde(default)]
    pub moe_latent_dim: usize,
    #[serde(default)]
    pub moe_routed_scale: f32,
    #[serde(default)]
    pub moe_act_tanh_clamp: f32,
    #[serde(default)]
    pub shortcut_moe_pos1: bool,
    #[serde(default)]
    pub wide_residual_streams: usize,
    #[serde(default)]
    pub wide_residual_max_forget: f32,
    #[serde(default)]
    pub mtp_depth: usize,
    #[serde(default)]
    pub dsa_topk: usize,
    #[serde(default)]
    pub dsa_num_heads: usize,
    #[serde(default)]
    pub dsa_head_dim: usize,
    #[serde(default)]
    pub dsa_norm_eps: f32,

    // Token IDs
    pub bos_token_id: Option<i32>,
    pub eos_token_ids: Vec<i32>,
}

impl ModelConfig {
    pub fn from_engine_config(config: &crate::EngineConfig) -> Result<Self> {
        Self::load(&config.model_path, &config.pack_dir)
    }

    pub fn pack_metadata(dir: &Path) -> Option<Value> {
        if dir.as_os_str().is_empty() {
            return None;
        }
        serde_json::from_slice(&fs::read(dir.join("pack_meta.json")).ok()?).ok()
    }

    pub fn from_model_dir(model_dir: &Path) -> Result<Self> {
        Self::load(model_dir, model_dir)
    }

    fn load(model_dir: &Path, pack_dir: &Path) -> Result<Self> {
        let cfg_path = model_dir.join("config.json");
        let params_path = model_dir.join("params.json");
        let mut cfg = if !cfg_path.exists() && params_path.exists() {
            crate::mistral5_config::load_from_mistral_params(&params_path, model_dir)?
        } else {
            let raw_text = fs::read_to_string(&cfg_path)
                .with_context(|| format!("failed to read {}", cfg_path.display()))?;
            let root: Value = serde_json::from_str(&raw_text)
                .with_context(|| format!("failed to parse JSON in {}", cfg_path.display()))?;
            Self::from_json_value(&root)?
        };
        cfg.sources = Arc::new(ModelSources {
            model_dir: model_dir.to_owned(),
            pack_dir: pack_dir.to_owned(),
        });
        cfg.has_dflash2 = crate::accel::pack_has_dflash2(pack_dir);

        // Merge EOS token IDs from generation_config.json when present.
        let gen_cfg_path = model_dir.join("generation_config.json");
        if gen_cfg_path.exists()
            && let Ok(gen_text) = fs::read_to_string(&gen_cfg_path)
            && let Ok(gen_val) = serde_json::from_str::<Value>(&gen_text)
        {
            for id in parse_token_ids(gen_val.get("eos_token_id")) {
                if !cfg.eos_token_ids.contains(&id) {
                    cfg.eos_token_ids.push(id);
                }
            }
        }
        if cfg.eos_token_ids.is_empty() {
            cfg.eos_token_ids = match cfg.family {
                ModelFamily::Mistral5 => vec![2],
                ModelFamily::MuseGlimmer => vec![200_001, 200_008],
                // Safe Qwen3.5/3.8 defaults (<|im_end|>, <|endoftext|>)
                _ => vec![248046, 248044, 151645, 151643],
            };
        }
        Ok(cfg)
    }

    pub fn from_json_value(root: &Value) -> Result<Self> {
        let text = root.get("text_config").unwrap_or(root);

        let architecture = root
            .get("architectures")
            .and_then(|v| v.as_array())
            .and_then(|a| a.first())
            .and_then(|v| v.as_str())
            .unwrap_or("Qwen3_5ForConditionalGeneration")
            .to_string();

        let model_type = text
            .get("model_type")
            .or_else(|| root.get("model_type"))
            .and_then(|v| v.as_str())
            .unwrap_or("qwen3_5_text")
            .to_string();

        let num_experts = get_usize(text, "num_experts", get_usize(text, "n_routed_experts", 0));
        let family = detect_family(&architecture, &model_type, num_experts);
        let arch_lc = architecture.to_ascii_lowercase();
        let mt_lc = model_type.to_ascii_lowercase();
        let is_hybrid_qwen35 = family == ModelFamily::Qwen35Dense
            && (arch_lc.contains("qwen3_5")
                || arch_lc.contains("qwen3_6")
                || arch_lc.contains("qwen3_8")
                || mt_lc.contains("qwen3_5")
                || mt_lc.contains("qwen3_6")
                || mt_lc.contains("qwen3_8")
                || text.get("linear_num_key_heads").is_some()
                || text.get("full_attention_interval").is_some());

        let raw_vocab_size = get_usize(text, "vocab_size", 248320);
        let unpadded_vocab_size = get_usize(text, "unpadded_vocab_size", raw_vocab_size);
        // Muse-Glimmer's 202,048 vocab leaves 50,512 (not % 32) rows/rank on TP=4; pad to 256.
        let vocab_size = if family == ModelFamily::MuseGlimmer {
            raw_vocab_size.next_multiple_of(256)
        } else {
            raw_vocab_size
        };
        let hidden_size = get_usize(text, "hidden_size", 5120);
        let intermediate_size = get_usize(text, "intermediate_size", 17408);
        let num_hidden_layers = get_usize(text, "num_hidden_layers", 64);
        let loop_extra_kv_layers =
            text.get("loop_config")
                .and_then(|v| v.as_object())
                .map_or(0, |lc| {
                    let cs = lc.get("core_start").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    let ce = lc.get("core_end").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    let np = lc.get("num_passes").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
                    ce.saturating_sub(cs) * np.saturating_sub(1)
                });
        let num_attention_heads = get_usize(text, "num_attention_heads", 24);
        let num_key_value_heads = get_usize(text, "num_key_value_heads", 4);
        let head_dim = get_usize(
            text,
            "head_dim",
            hidden_size.checked_div(num_attention_heads).unwrap_or(256),
        );
        let rms_norm_eps = get_f64(text, "rms_norm_eps", 1e-6) as f32;
        let max_position_embeddings = get_usize(text, "max_position_embeddings", 262144);
        let tie_word_embeddings = text
            .get("tie_word_embeddings")
            .or_else(|| root.get("tie_word_embeddings"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let rope_params = text
            .get("rope_parameters")
            .or_else(|| text.get("rope_scaling"));
        let rope_theta = rope_params
            .and_then(|rp| rp.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .or_else(|| text.get("rope_theta").and_then(|v| v.as_f64()))
            .unwrap_or(10_000_000.0);

        let partial_rotary_factor = rope_params
            .and_then(|rp| rp.get("partial_rotary_factor"))
            .and_then(|v| v.as_f64())
            .or_else(|| text.get("partial_rotary_factor").and_then(|v| v.as_f64()))
            .unwrap_or(if family == ModelFamily::Mistral5 {
                0.0
            } else if is_hybrid_qwen35 || family == ModelFamily::Qwen4Moe {
                0.25
            } else {
                1.0
            });

        let rotary_dim = if partial_rotary_factor <= 0.0 {
            0
        } else {
            let raw = ((head_dim as f64) * partial_rotary_factor).round() as usize;
            raw.clamp(2, head_dim) & !1
        };

        let yarn_factor = rope_params
            .and_then(|rp| rp.get("factor"))
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0);

        let mrope_section = rope_params
            .and_then(|rp| rp.get("mrope_section"))
            .or_else(|| text.get("mrope_section"))
            .or_else(|| root.get("mrope_section"))
            .and_then(|v| v.as_array())
            .and_then(|arr| {
                if arr.len() == 3 {
                    Some([
                        arr[0].as_i64()? as i32,
                        arr[1].as_i64()? as i32,
                        arr[2].as_i64()? as i32,
                    ])
                } else {
                    None
                }
            });
        let mrope_interleaved = rope_params
            .and_then(|rp| {
                rp.get("mrope_interleaved")
                    .or_else(|| rp.get("interleaved_mrope"))
            })
            .or_else(|| text.get("mrope_interleaved"))
            .or_else(|| root.get("mrope_interleaved"))
            .and_then(|v| v.as_bool());

        let attn_output_gate = text
            .get("attn_output_gate")
            .and_then(|v| v.as_bool())
            .unwrap_or(
                is_hybrid_qwen35
                    || matches!(family, ModelFamily::Qwen4Moe | ModelFamily::MuseGlimmer),
            );

        // Gemma 4 uses standard `x * w` RMSNorm (NOT Gemma2/3 `1 + w`), whereas Qwen3.5/3.8,
        // Qwen4, and Muse-Glimmer layer sandwich norms use `(1 + w)`.
        let gemma_rms_norm =
            is_hybrid_qwen35 || matches!(family, ModelFamily::Qwen4Moe | ModelFamily::MuseGlimmer);

        let layer_types =
            parse_layer_types(root, text, num_hidden_layers, family, is_hybrid_qwen35)?;

        let linear_num_key_heads = get_usize(text, "linear_num_key_heads", 16);
        let linear_num_value_heads = get_usize(text, "linear_num_value_heads", 48);
        let linear_key_head_dim = get_usize(text, "linear_key_head_dim", 128);
        let linear_value_head_dim = get_usize(text, "linear_value_head_dim", 128);
        let linear_conv_kernel_dim = get_usize(text, "linear_conv_kernel_dim", 4);

        let num_experts_per_tok =
            get_usize(text, "num_experts_per_tok", get_usize(text, "top_k", 8));
        let moe_intermediate_size = get_usize(
            text,
            "moe_intermediate_size",
            if num_experts > 0 {
                intermediate_size
            } else {
                512
            },
        );
        let shared_expert_intermediate_size =
            get_usize(text, "shared_expert_intermediate_size", 512);
        let norm_topk_prob = text
            .get("norm_topk_prob")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let decoder_sparse_step = get_usize(text, "decoder_sparse_step", 1);
        let dcp_enabled = text
            .get("dcp_enabled")
            .or_else(|| root.get("dcp_enabled"))
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        let mut mtp_num_hidden_layers = text
            .get("mtp_num_hidden_layers")
            .or_else(|| text.get("num_nextn_predict_layers"))
            .or_else(|| root.get("mtp_num_hidden_layers"))
            .or_else(|| root.get("num_nextn_predict_layers"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(0);
        if mtp_num_hidden_layers == 0
            && let Some(mc) = root.get("mtp_config").or_else(|| text.get("mtp_config"))
        {
            mtp_num_hidden_layers = get_usize(mc, "num_hidden_layers", 0);
            if mtp_num_hidden_layers == 0 {
                mtp_num_hidden_layers = mc
                    .get("local_layer_ids")
                    .and_then(|v| v.as_array())
                    .map_or(3, |a| a.len().max(1));
            }
        }

        let (quant_scheme, quant_bits_per_weight) = detect_quant_scheme(root, text);

        let bos_token_id = text
            .get("bos_token_id")
            .or_else(|| root.get("bos_token_id"))
            .and_then(|v| v.as_i64())
            .map(|v| v as i32);

        let mut eos_token_ids = parse_token_ids(
            text.get("eos_token_id")
                .or_else(|| root.get("eos_token_id")),
        );
        if eos_token_ids.is_empty()
            && let Some(root_eos) = root.get("eos_token_id")
        {
            eos_token_ids = parse_token_ids(Some(root_eos));
        }

        let mut cfg = Self {
            sources: Arc::default(),
            has_dflash2: false,
            family,
            architecture,
            model_type,
            quant_scheme,
            quant_bits_per_weight,
            vocab_size,
            unpadded_vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            loop_extra_kv_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rms_norm_eps,
            max_position_embeddings,
            tie_word_embeddings,
            rope_theta,
            partial_rotary_factor,
            rotary_dim,
            yarn_factor,
            mrope_section,
            mrope_interleaved,
            attn_output_gate,
            gemma_rms_norm,
            layer_types,
            linear_num_key_heads,
            linear_num_value_heads,
            linear_key_head_dim,
            linear_value_head_dim,
            linear_conv_kernel_dim,
            num_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            shared_expert_intermediate_size,
            norm_topk_prob,
            decoder_sparse_step,
            dcp_enabled,
            mtp_num_hidden_layers,
            hybrid_layer_pattern: String::new(),
            gdp_householder_rank: 0,
            moe_latent_dim: 0,
            moe_routed_scale: 0.0,
            moe_act_tanh_clamp: 0.0,
            shortcut_moe_pos1: false,
            wide_residual_streams: 0,
            wide_residual_max_forget: 0.0,
            mtp_depth: 0,
            dsa_topk: 0,
            dsa_num_heads: 0,
            dsa_head_dim: 0,
            dsa_norm_eps: 0.0,
            bos_token_id,
            eos_token_ids,
        };
        crate::mistral5_config::apply_mistral5_json_overrides(&mut cfg, root, text);
        Ok(cfg)
    }

    pub fn num_full_attention_layers(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|&&k| {
                matches!(
                    k,
                    LayerKind::FullAttention | LayerKind::QsaAttention | LayerKind::MlaAttention
                )
            })
            .count()
    }

    pub fn num_kv_layers(&self) -> usize {
        self.num_full_attention_layers() + self.loop_extra_kv_layers
    }

    pub fn num_gdn_layers(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|&&k| k == LayerKind::LinearAttention)
            .count()
    }

    pub fn has_qsa_layers(&self) -> bool {
        self.layer_types.contains(&LayerKind::QsaAttention)
    }

    pub fn gdn_qkv_dim(&self) -> usize {
        2 * self.linear_num_key_heads * self.linear_key_head_dim
            + self.linear_num_value_heads * self.linear_value_head_dim
    }

    pub fn gdn_v_dim(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }
}

fn default_dcp_enabled() -> bool {
    true
}

fn detect_family(arch: &str, model_type: &str, num_experts: usize) -> ModelFamily {
    let a = arch.to_ascii_lowercase();
    let m = model_type.to_ascii_lowercase();
    if a.contains("mistral5")
        || m.contains("mistral5")
        || a.contains("nemochonk")
        || m.contains("nemochonk")
    {
        ModelFamily::Mistral5
    } else if a.contains("gemma4") || m.contains("gemma4") {
        ModelFamily::Gemma4
    } else if a.contains("muse_glimmer")
        || a.contains("museglimmer")
        || m.contains("muse_glimmer")
        || m.contains("museglimmer")
    {
        ModelFamily::MuseGlimmer
    } else if a.contains("qwen4")
        || m.contains("qwen4")
        || ((a.contains("qwen3_5")
            || a.contains("qwen3_6")
            || m.contains("qwen3_5")
            || m.contains("qwen3_6"))
            && num_experts > 0)
    {
        ModelFamily::Qwen4Moe
    } else if a.contains("deepseek") || m.contains("deepseek") {
        ModelFamily::DeepseekV41
    } else if a.contains("inkling") || m.contains("inkling") {
        ModelFamily::Inkling2
    } else {
        ModelFamily::Qwen35Dense
    }
}

fn detect_quant_scheme(root: &Value, text: &Value) -> (QuantScheme, f32) {
    let qc = root
        .get("quantization_config")
        .or_else(|| text.get("quantization_config"));
    let Some(qc) = qc else {
        return (QuantScheme::Fp16, 16.0);
    };
    let method = qc
        .get("quant_method")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    let bits = qc.get("bits").and_then(Value::as_u64);
    let avg_bpw = qc
        .get("avg_bits_per_weight")
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .filter(|&v| v > 0.0);

    match method.as_str() {
        "gguf" => return (QuantScheme::GgufNative, avg_bpw.unwrap_or(4.5)),
        "awq" => {
            return if bits == Some(8) {
                (QuantScheme::W8A16, 8.25)
            } else {
                (QuantScheme::Awq, 4.25)
            };
        }
        "gptq" | "gptq_v2" | "gptq_marlin" => {
            return if bits == Some(8) {
                (QuantScheme::W8A16, 8.25)
            } else {
                (QuantScheme::Gptq, 4.25)
            };
        }
        "w4a16" | "int4" => return (QuantScheme::W4A16, 4.25),
        "w8a16" => return (QuantScheme::W8A16, 8.25),
        _ => {}
    }

    let s = qc.to_string().to_ascii_lowercase();
    if s.contains("nvfp4") {
        (QuantScheme::Nvfp4, 4.5)
    } else if s.contains("mxfp4") || (s.contains("ue8m0") && s.contains("fp4")) {
        (QuantScheme::Mxfp4, 4.5)
    } else if s.contains("fp4") {
        (QuantScheme::Nvfp4, 4.5)
    } else if s.contains("fp8") || s.contains("float8") {
        (QuantScheme::Fp8Block, 8.16)
    } else if method == "compressed-tensors" {
        detect_compressed_tensors_wna16(qc)
            .or_else(|| detect_compressed_tensors_fp8(qc))
            .unwrap_or((QuantScheme::Fp16, 16.0))
    } else if s.contains("gguf") {
        (QuantScheme::GgufNative, avg_bpw.unwrap_or(4.5))
    } else if s.contains("awq") {
        (QuantScheme::Awq, 4.25)
    } else if s.contains("gptq") {
        if bits == Some(8) {
            (QuantScheme::W8A16, 8.25)
        } else {
            (QuantScheme::Gptq, 4.25)
        }
    } else {
        (QuantScheme::Fp16, 16.0)
    }
}

fn detect_compressed_tensors_wna16(qc: &Value) -> Option<(QuantScheme, f32)> {
    let groups = qc.get("config_groups")?.as_object()?;
    for group in groups.values() {
        let Some(w) = group.get("weights").and_then(Value::as_object) else {
            continue;
        };
        let is_int = w
            .get("type")
            .and_then(Value::as_str)
            .is_some_and(|t| t.eq_ignore_ascii_case("int"));
        if !is_int {
            continue;
        }
        if group.get("input_activations").is_some_and(|a| !a.is_null()) {
            continue;
        }
        match w.get("num_bits").and_then(Value::as_u64) {
            Some(4) => return Some((QuantScheme::W4A16, 4.25)),
            Some(8) => return Some((QuantScheme::W8A16, 8.25)),
            _ => {}
        }
    }
    None
}

fn detect_compressed_tensors_fp8(qc: &Value) -> Option<(QuantScheme, f32)> {
    let groups = qc.get("config_groups")?.as_object()?;
    for group in groups.values() {
        let Some(w) = group.get("weights").and_then(Value::as_object) else {
            continue;
        };
        let is_float = w
            .get("type")
            .and_then(Value::as_str)
            .is_some_and(|t| t.eq_ignore_ascii_case("float"));
        if is_float && w.get("num_bits").and_then(Value::as_u64) == Some(8) {
            return Some((QuantScheme::Fp8Block, 8.16));
        }
    }
    None
}

fn parse_layer_types(
    root: &Value,
    text: &Value,
    num_layers: usize,
    family: ModelFamily,
    is_hybrid_qwen35: bool,
) -> Result<Vec<LayerKind>> {
    if let Some(arr) = text.get("layer_types").and_then(|v| v.as_array()) {
        if arr.len() != num_layers {
            bail!(
                "layer_types length {} does not match num_hidden_layers {}",
                arr.len(),
                num_layers
            );
        }
        let mut out = Vec::with_capacity(num_layers);
        for item in arr {
            let s = item.as_str().unwrap_or("full_attention");
            let kind = match s {
                "linear_attention" | "gdn" | "gdp" => LayerKind::LinearAttention,
                "full_attention" | "attention" | "sliding_attention" => LayerKind::FullAttention,
                "qsa" | "qsa_attention" | "sparse_attention" | "dsa" | "dsa_attention" => {
                    LayerKind::QsaAttention
                }
                "mla" | "mla_attention" => LayerKind::MlaAttention,
                "moe_ffn" | "moe" => LayerKind::MoeFfn,
                "dense_ffn" | "ffn" | "mlp" => LayerKind::DenseFfn,
                other => bail!("unknown layer_type '{other}' in config.json"),
            };
            out.push(kind);
        }
        return Ok(out);
    }

    if family == ModelFamily::Mistral5
        && let Some(pat) = text
            .get("hybrid_layer_pattern")
            .or_else(|| root.get("hybrid_layer_pattern"))
            .and_then(Value::as_str)
        && !pat.is_empty()
    {
        return crate::mistral5_config::parse_hybrid_layer_pattern(pat, num_layers);
    }

    let interval = get_usize(text, "full_attention_interval", 4).max(1);
    let mut out = Vec::with_capacity(num_layers);
    for i in 0..num_layers {
        let kind = match family {
            ModelFamily::Qwen35Dense if is_hybrid_qwen35 => {
                if (i + 1) % interval == 0 {
                    LayerKind::FullAttention
                } else {
                    LayerKind::LinearAttention
                }
            }
            ModelFamily::Qwen35Dense => LayerKind::FullAttention,
            ModelFamily::Qwen4Moe | ModelFamily::Mistral5 => {
                if (i + 1) % interval == 0 {
                    LayerKind::QsaAttention
                } else {
                    LayerKind::LinearAttention
                }
            }
            ModelFamily::DeepseekV41 => LayerKind::MlaAttention,
            ModelFamily::Inkling2 | ModelFamily::Gemma4 | ModelFamily::MuseGlimmer => {
                LayerKind::FullAttention
            }
        };
        out.push(kind);
    }
    Ok(out)
}

fn get_usize(v: &Value, key: &str, default: usize) -> usize {
    v.get(key)
        .and_then(|x| x.as_u64())
        .map(|x| x as usize)
        .unwrap_or(default)
}

fn get_f64(v: &Value, key: &str, default: f64) -> f64 {
    v.get(key).and_then(|x| x.as_f64()).unwrap_or(default)
}

fn parse_token_ids(v: Option<&Value>) -> Vec<i32> {
    match v {
        Some(Value::Number(n)) => n.as_i64().map(|x| vec![x as i32]).unwrap_or_default(),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|x| x.as_i64().map(|n| n as i32))
            .collect(),
        _ => Vec::new(),
    }
}
