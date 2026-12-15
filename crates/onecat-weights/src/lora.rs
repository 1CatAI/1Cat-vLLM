// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Pure-Rust HuggingFace PEFT LoRA Loader (adapter_config.json + Safetensors).
//
// Zero unsafe. Zero production `.unwrap()/.expect()`. Supports single & sharded safetensors,
// FP16/BF16/FP32 -> IEEE FP16 conversion, rsLoRA scaling, and mathematically exact TP sharding.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::Deserialize;

use crate::gguf_dequant::{bf16_to_f16, f32_to_f16};
use crate::safetensors::SafetensorsSource;
use crate::source::{SourceDtype, WeightSource};

/// Maximum LoRA rank accepted by the PEFT loader.
pub const MAX_PEFT_LORA_RANK: usize = 128;

/// Canonical transformer projection targets supported by dynamic LoRA adapters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PeftLoraTarget {
    QProj,
    KProj,
    VProj,
    OProj,
    GateProj,
    UpProj,
    DownProj,
}

impl PeftLoraTarget {
    pub const ALL: [Self; 7] = [
        Self::QProj,
        Self::KProj,
        Self::VProj,
        Self::OProj,
        Self::GateProj,
        Self::UpProj,
        Self::DownProj,
    ];

    #[inline]
    pub const fn is_col_parallel(self) -> bool {
        matches!(
            self,
            Self::QProj | Self::KProj | Self::VProj | Self::GateProj | Self::UpProj
        )
    }

    #[inline]
    pub const fn is_row_parallel(self) -> bool {
        matches!(self, Self::OProj | Self::DownProj)
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::QProj => "q_proj",
            Self::KProj => "k_proj",
            Self::VProj => "v_proj",
            Self::OProj => "o_proj",
            Self::GateProj => "gate_proj",
            Self::UpProj => "up_proj",
            Self::DownProj => "down_proj",
        }
    }
}

/// Validated metadata parsed from HuggingFace PEFT `adapter_config.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct PeftLoraConfig {
    pub rank: usize,
    pub lora_alpha: f32,
    pub use_rslora: bool,
    pub scale: f32,
    pub target_modules: Vec<String>,
}

/// One rank-local `(layer, target)` LoRA `(A, B)` pair stored in row-major IEEE FP16 (`u16`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PeftLoraLayerWeights {
    pub layer_idx: usize,
    pub target: PeftLoraTarget,
    pub rank: usize,
    /// Rank-local `in_features` (col-sharded for `OProj`/`DownProj`, full for col-parallel).
    pub in_features: usize,
    /// Rank-local `out_features` (row-sharded for `Q/K/V/Gate/Up`, full for row-parallel).
    pub out_features: usize,
    /// Row-major `[rank, in_features]` IEEE FP16 bits.
    pub lora_a_fp16: Vec<u16>,
    /// Row-major `[out_features, rank]` IEEE FP16 bits.
    pub lora_b_fp16: Vec<u16>,
}

/// Complete TP-sharded PEFT LoRA adapter ready for GPU slab upload.
#[derive(Debug, Clone)]
pub struct LoadedPeftLora {
    pub config: PeftLoraConfig,
    pub modules: Vec<PeftLoraLayerWeights>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(untagged)]
enum TargetModulesField {
    List(Vec<String>),
    Single(String),
    #[default]
    Empty,
}

impl TargetModulesField {
    fn into_vec(self) -> Vec<String> {
        match self {
            Self::List(v) => v,
            Self::Single(s) => vec![s],
            Self::Empty => Vec::new(),
        }
    }
}

#[derive(Debug, Deserialize)]
struct RawPeftAdapterConfig {
    #[serde(default)]
    peft_type: Option<String>,
    r: usize,
    lora_alpha: f32,
    #[serde(default)]
    target_modules: TargetModulesField,
    #[serde(default)]
    use_rslora: bool,
    #[serde(default)]
    fan_in_fan_out: bool,
    #[serde(default)]
    use_dora: bool,
    #[serde(default)]
    lora_bias: bool,
    bias: Option<String>,
    #[serde(default)]
    rank_pattern: BTreeMap<String, usize>,
    #[serde(default)]
    alpha_pattern: BTreeMap<String, f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoraMatrixKind {
    A,
    B,
}

/// Parses and validates a HuggingFace PEFT `adapter_config.json` payload.
pub fn parse_peft_adapter_config(raw_json: &str) -> Result<PeftLoraConfig> {
    let raw: RawPeftAdapterConfig =
        serde_json::from_str(raw_json).context("failed to parse PEFT adapter_config.json")?;
    if let Some(ref pt) = raw.peft_type
        && !pt.eq_ignore_ascii_case("LORA")
    {
        bail!("unsupported PEFT adapter type '{pt}' (expected 'LORA')");
    }
    if raw.r == 0 || raw.r > MAX_PEFT_LORA_RANK {
        bail!(
            "invalid PEFT LoRA rank r={} (expected 1..={MAX_PEFT_LORA_RANK})",
            raw.r
        );
    }
    if !raw.lora_alpha.is_finite() {
        bail!(
            "invalid PEFT lora_alpha={} (must be finite)",
            raw.lora_alpha
        );
    }
    if raw.fan_in_fan_out {
        bail!("PEFT LoRA fan_in_fan_out=true is not supported for linear transformer projections");
    }
    if raw.use_dora || raw.lora_bias || raw.bias.as_deref().is_some_and(|b| b != "none") {
        bail!("DoRA and LoRA bias updates are not supported");
    }
    if !raw.rank_pattern.is_empty() || !raw.alpha_pattern.is_empty() {
        bail!("per-layer PEFT rank_pattern and alpha_pattern are not supported");
    }
    let scale = if raw.use_rslora {
        raw.lora_alpha / (raw.r as f32).sqrt()
    } else {
        raw.lora_alpha / (raw.r as f32)
    };
    if !scale.is_finite() {
        bail!("computed non-finite LoRA scale {scale}");
    }
    Ok(PeftLoraConfig {
        rank: raw.r,
        lora_alpha: raw.lora_alpha,
        use_rslora: raw.use_rslora,
        scale,
        target_modules: raw.target_modules.into_vec(),
    })
}

/// Parses a HuggingFace PEFT safetensors key into `(layer_idx, target, A|B)`.
///
/// Strips common wrappers such as `base_model.model.model.layers.{L}.self_attn.{proj}.lora_A.weight`,
/// `base_model.model.model.language_model.layers.{L}.mlp.{proj}.lora_B.default.weight`, or
/// `model.layers.{L}.self_attn.{proj}.lora_A.weight`.
fn parse_peft_tensor_key(key: &str) -> Option<(usize, PeftLoraTarget, LoraMatrixKind)> {
    let parts: Vec<&str> = key.split('.').collect();
    if parts.len() < 4 || *parts.last()? != "weight" {
        return None;
    }
    if parts.iter().any(|&seg| {
        matches!(
            seg,
            "visual" | "vision_tower" | "vision_model" | "mtp" | "embed_tokens" | "lm_head"
        )
    }) {
        return None;
    }

    // Strip `.lora_{A,B}.weight` or `.lora_{A,B}.{adapter_name}.weight`.
    let n = parts.len();
    let (prefix_end, kind) = if parts[n - 2] == "lora_A" {
        (n - 2, LoraMatrixKind::A)
    } else if parts[n - 2] == "lora_B" {
        (n - 2, LoraMatrixKind::B)
    } else if n >= 5 && parts[n - 3] == "lora_A" {
        (n - 3, LoraMatrixKind::A)
    } else if n >= 5 && parts[n - 3] == "lora_B" {
        (n - 3, LoraMatrixKind::B)
    } else {
        return None;
    };
    if prefix_end < 3 {
        return None;
    }

    let proj_seg = parts[prefix_end - 1];
    let target = match proj_seg {
        "q_proj" => PeftLoraTarget::QProj,
        "k_proj" => PeftLoraTarget::KProj,
        "v_proj" => PeftLoraTarget::VProj,
        "o_proj" => PeftLoraTarget::OProj,
        "gate_proj" => PeftLoraTarget::GateProj,
        "up_proj" => PeftLoraTarget::UpProj,
        "down_proj" => PeftLoraTarget::DownProj,
        _ => return None,
    };

    // Locate `layers.{L}` before `proj_seg` (allowing optional `self_attn`/`attn`/`mlp`/`feed_forward`).
    let lpos = parts[..prefix_end - 2]
        .iter()
        .rposition(|&s| s == "layers")?;
    let layer_idx = parts[lpos + 1].parse::<usize>().ok()?;
    let middle = &parts[lpos + 2..prefix_end - 1];
    let middle_ok = match middle {
        [] => true,
        ["self_attn" | "attn"] => matches!(
            target,
            PeftLoraTarget::QProj
                | PeftLoraTarget::KProj
                | PeftLoraTarget::VProj
                | PeftLoraTarget::OProj
        ),
        ["mlp" | "feed_forward"] => matches!(
            target,
            PeftLoraTarget::GateProj | PeftLoraTarget::UpProj | PeftLoraTarget::DownProj
        ),
        _ => false,
    };
    if !middle_ok {
        return None;
    }

    Some((layer_idx, target, kind))
}

/// Converts raw little-endian FP16/BF16/FP32 safetensors bytes to row-major IEEE FP16 (`Vec<u16>`).
fn decode_bytes_to_fp16_u16(raw: &[u8], dtype: SourceDtype, name: &str) -> Result<Vec<u16>> {
    match dtype {
        SourceDtype::F16 => {
            if !raw.len().is_multiple_of(2) {
                bail!("LoRA tensor '{name}' F16 byte length {} is odd", raw.len());
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| u16::from_le_bytes(c))
                .collect())
        }
        SourceDtype::Bf16 => {
            if !raw.len().is_multiple_of(2) {
                bail!("LoRA tensor '{name}' BF16 byte length {} is odd", raw.len());
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16_to_f16(u16::from_le_bytes(c)))
                .collect())
        }
        SourceDtype::F32 => {
            if !raw.len().is_multiple_of(4) {
                bail!(
                    "LoRA tensor '{name}' F32 byte length {} not a multiple of 4",
                    raw.len()
                );
            }
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32_to_f16(f32::from_le_bytes(c)))
                .collect())
        }
        other => bail!(
            "LoRA tensor '{name}' has unsupported dtype {other:?} (expected F16, BF16, or F32)"
        ),
    }
}

fn open_adapter_safetensors(adapter_dir: &Path) -> Result<SafetensorsSource> {
    let sharded_idx = adapter_dir.join("adapter_model.safetensors.index.json");
    if sharded_idx.is_file() {
        return SafetensorsSource::open(&sharded_idx);
    }
    let single = adapter_dir.join("adapter_model.safetensors");
    if single.is_file() {
        return SafetensorsSource::open(&single);
    }
    bail!("missing adapter_model.safetensors or its index")
}

/// Loads a HuggingFace PEFT LoRA directory (`adapter_config.json` + `adapter_model.safetensors`
/// or sharded `adapter_model.safetensors.index.json`), converts tensors to row-major FP16,
/// and applies exact Tensor-Parallel sharding for `(tp_rank, tp_size)`.
pub fn load_peft_lora_dir(
    adapter_dir: &Path,
    tp_rank: usize,
    tp_size: usize,
) -> Result<LoadedPeftLora> {
    if tp_size == 0 || tp_rank >= tp_size {
        bail!("invalid TP coordinates: tp_rank={tp_rank}, tp_size={tp_size}");
    }
    if !adapter_dir.is_dir() {
        bail!(
            "LoRA adapter path '{}' is not an existing directory",
            adapter_dir.display()
        );
    }

    let cfg_path = adapter_dir.join("adapter_config.json");
    let cfg_raw = std::fs::read_to_string(&cfg_path)
        .with_context(|| format!("failed to read '{}'", cfg_path.display()))?;
    let config = parse_peft_adapter_config(&cfg_raw)?;

    let src = open_adapter_safetensors(adapter_dir)?;

    let mut pairs: BTreeMap<(usize, PeftLoraTarget), (Option<String>, Option<String>)> =
        BTreeMap::new();
    for name in src.tensor_names() {
        let Some((layer_idx, target, kind)) = parse_peft_tensor_key(name) else {
            bail!("unsupported PEFT tensor {name}");
        };
        let entry = pairs.entry((layer_idx, target)).or_insert((None, None));
        match kind {
            LoraMatrixKind::A => {
                if entry.0.replace(name.to_string()).is_some() {
                    bail!(
                        "duplicate lora_A key for layer {layer_idx} {}",
                        target.as_str()
                    );
                }
            }
            LoraMatrixKind::B => {
                if entry.1.replace(name.to_string()).is_some() {
                    bail!(
                        "duplicate lora_B key for layer {layer_idx} {}",
                        target.as_str()
                    );
                }
            }
        }
    }

    if pairs.is_empty() {
        bail!(
            "no recognized transformer LoRA tensors found in '{}'",
            adapter_dir.display()
        );
    }

    let mut modules = Vec::with_capacity(pairs.len());
    for ((layer_idx, target), (a_opt, b_opt)) in pairs {
        let a_key = a_opt.ok_or_else(|| {
            anyhow::anyhow!(
                "missing lora_A weight for layer {layer_idx} {}",
                target.as_str()
            )
        })?;
        let b_key = b_opt.ok_or_else(|| {
            anyhow::anyhow!(
                "missing lora_B weight for layer {layer_idx} {}",
                target.as_str()
            )
        })?;
        let a_meta = src
            .meta(&a_key)
            .ok_or_else(|| anyhow::anyhow!("missing metadata for '{a_key}'"))?;
        let b_meta = src
            .meta(&b_key)
            .ok_or_else(|| anyhow::anyhow!("missing metadata for '{b_key}'"))?;
        if a_meta.shape.len() != 2 || b_meta.shape.len() != 2 {
            bail!(
                "LoRA layer {layer_idx} {} must be 2D (got A={:?}, B={:?})",
                target.as_str(),
                a_meta.shape,
                b_meta.shape
            );
        }
        let (r_a, full_in) = (a_meta.shape[0], a_meta.shape[1]);
        let (full_out, r_b) = (b_meta.shape[0], b_meta.shape[1]);
        if r_a != r_b || r_a == 0 || r_a > MAX_PEFT_LORA_RANK || r_a != config.rank {
            bail!(
                "LoRA layer {layer_idx} {} rank mismatch: A={:?}, B={:?}, config.r={}",
                target.as_str(),
                a_meta.shape,
                b_meta.shape,
                config.rank
            );
        }
        if full_in == 0 || full_out == 0 {
            bail!(
                "LoRA layer {layer_idx} {} has zero feature dim (in={full_in}, out={full_out})",
                target.as_str()
            );
        }

        let (a_raw, b_raw, local_in, local_out) = if tp_size == 1 {
            (
                src.read_tensor_vec(&a_key)?,
                src.read_tensor_vec(&b_key)?,
                full_in,
                full_out,
            )
        } else if target.is_col_parallel() {
            if !full_out.is_multiple_of(tp_size) {
                bail!(
                    "col-parallel LoRA '{}' out_features={full_out} not divisible by tp_size={tp_size}",
                    b_key
                );
            }
            let local_out = full_out / tp_size;
            let row_start = tp_rank * local_out;
            (
                src.read_tensor_vec(&a_key)?,
                src.read_row_slice(&b_key, row_start, local_out)?,
                full_in,
                local_out,
            )
        } else {
            // Row-parallel (`o_proj`, `down_proj`): col-shard A along `in_features`, replicate B.
            // Because `(sum_r x_r @ A_r^T) @ B^T == sum_r ((x_r @ A_r^T) @ B^T)`, applying LoRA
            // locally right BEFORE TP AllReduce is 100% mathematically exact with zero extra comm.
            if !full_in.is_multiple_of(tp_size) {
                bail!(
                    "row-parallel LoRA '{}' in_features={full_in} not divisible by tp_size={tp_size}",
                    a_key
                );
            }
            let local_in = full_in / tp_size;
            let col_start = tp_rank * local_in;
            (
                src.read_col_slice(&a_key, col_start, local_in)?,
                src.read_tensor_vec(&b_key)?,
                local_in,
                full_out,
            )
        };

        let lora_a_fp16 = decode_bytes_to_fp16_u16(&a_raw, a_meta.dtype, &a_key)?;
        let lora_b_fp16 = decode_bytes_to_fp16_u16(&b_raw, b_meta.dtype, &b_key)?;
        if lora_a_fp16.len() != r_a * local_in || lora_b_fp16.len() != local_out * r_a {
            bail!(
                "LoRA layer {layer_idx} {} decoded element count mismatch (A={}, B={})",
                target.as_str(),
                lora_a_fp16.len(),
                lora_b_fp16.len()
            );
        }

        if lora_a_fp16
            .iter()
            .chain(&lora_b_fp16)
            .any(|v| v & 0x7c00 == 0x7c00)
        {
            bail!("non-finite FP16 LoRA weights in layer {layer_idx}");
        }
        modules.push(PeftLoraLayerWeights {
            layer_idx,
            target,
            rank: r_a,
            in_features: local_in,
            out_features: local_out,
            lora_a_fp16,
            lora_b_fp16,
        });
    }

    Ok(LoadedPeftLora { config, modules })
}

#[cfg(test)]
#[path = "lora_tests.rs"]
mod tests;
