// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Pure-Rust streaming GGUF v2/v3 (single-file & multi-shard) -> TP-sharded
// native raw-block `.1cw` packer (Dense + MoE 3D experts + GDN + Hyper-Connection + QSA indexer),
// HuggingFace `config.json` generator, and GGUF tokenizer synthesizer.

use std::fs;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde_json::{Map, Value, json};
use tracing::info;

use crate::auto_pack::PackSummary;
use crate::gguf::{GgufSource, GgufValue};
use crate::onecw_writer::{OnecwWriteStats, OnecwWriter};
use crate::pack_dflash2::{
    detect_dflash2_source, detect_dmtp_source, pack_dflash2_replicated_phase,
    pack_dflash2_sharded_phase, pack_dmtp_replicated_phase, pack_dmtp_sharded_phase,
};
use crate::pack_ops::copy_hf_aux_files;
use crate::source::{SourceDtype, WeightSource};

#[cfg(test)]
pub(crate) mod tests;
mod tokenizer;
mod tokenizer_refresh;
#[cfg(test)]
mod tokenizer_tests;
mod writer;
mod writer_hybrid;

pub(crate) use tokenizer::write_gguf_tokenizer_files;
pub use tokenizer::{
    GGUF_TOKENIZER_SCHEMA_VERSION, detect_stale_gguf_tokenizer_pack,
    is_gguf_pack_tokenizer_current, synthesize_gguf_tokenizer_json,
};
pub use tokenizer_refresh::refresh_gguf_tokenizer_in_pack;

pub(super) struct GgufModelSpec {
    pub(super) gguf_arch: String,
    pub(super) hf_arch: String,
    pub(super) model_type: String,
    pub(super) vocab_size: usize,
    pub(super) hidden_size: usize,
    pub(super) intermediate_size: usize,
    pub(super) num_layers: usize,
    pub(super) num_heads: usize,
    pub(super) num_kv_heads: usize,
    pub(super) head_dim: usize,
    pub(super) rms_norm_eps: f32,
    pub(super) rope_theta: f64,
    pub(super) max_position_embeddings: usize,
    pub(super) partial_rotary_factor: f64,
    pub(super) gemma_rms_norm: bool,
    pub(super) attn_output_gate: bool,
    pub(super) layer_types: Vec<String>,
    // MoE parameters (0 when dense)
    pub(super) num_experts: usize,
    pub(super) num_experts_per_tok: usize,
    pub(super) moe_intermediate_size: usize,
    pub(super) shared_expert_intermediate_size: usize,
    // GDN linear-attention parameters (0 when no GDN layers)
    pub(super) linear_num_key_heads: usize,
    pub(super) linear_num_value_heads: usize,
    pub(super) linear_key_head_dim: usize,
    pub(super) linear_value_head_dim: usize,
    pub(super) linear_conv_kernel_dim: usize,
    // Hyper-Connection parameters (0 when no HC)
    pub(super) hc_count: usize,
    pub(super) hc_lowrank: usize,
    pub(super) bos_token_id: Option<i64>,
    pub(super) eos_token_ids: Vec<i64>,
    pub(super) has_output_weight: bool,
    pub(super) lm_head_sharded: bool,
    pub(super) primary_ggml_quant: Option<String>,
    pub(super) avg_bits_per_weight: f32,
}

/// Packs a single-file or multi-shard GGUF v2/v3 checkpoint into TP-sharded `.1cw` rank files
/// preserving native raw GGML blocks for all block-aligned linear & MoE expert projections,
/// plus synthesized `config.json`.
pub fn pack_gguf_to_onecw(
    gguf_path: &Path,
    out_dir: &Path,
    tp_size: usize,
    pp_size: usize,
    dedup_replicated: bool,
) -> Result<PackSummary> {
    pack_gguf_to_onecw_with_dflash2(gguf_path, out_dir, tp_size, pp_size, dedup_replicated, None)
}

/// Variant of `pack_gguf_to_onecw` that also embeds an optional DFlash2 / DMTP sidecar
/// (Safetensors directory or `Q8_0` GGUF) into the packed `.1cw` rank files.
pub fn pack_gguf_to_onecw_with_dflash2(
    gguf_path: &Path,
    out_dir: &Path,
    tp_size: usize,
    pp_size: usize,
    dedup_replicated: bool,
    dflash2_dir: Option<&Path>,
) -> Result<PackSummary> {
    let t0 = Instant::now();
    if !matches!(tp_size, 1 | 2 | 4 | 8) {
        bail!("tp_size must be 1, 2, 4, or 8 (got {tp_size})");
    }
    if crate::pack_dsv41_gguf::is_deepseek41_gguf(gguf_path) && dflash2_dir.is_none() {
        let opts = crate::pack_dsv41_gguf::Dsv41GgufPackOptions {
            tp_size,
            pp_size,
            dedup_replicated,
            ..Default::default()
        };
        return crate::pack_dsv41_gguf::pack_deepseek_v41_gguf_all_stages(
            gguf_path, out_dir, &opts,
        );
    }
    if pp_size != 1 {
        bail!("pure-Rust GGUF auto-packer currently supports pp_size=1 (got {pp_size})");
    }
    fs::create_dir_all(out_dir)
        .with_context(|| format!("failed to create pack output dir '{}'", out_dir.display()))?;

    let src = GgufSource::open(gguf_path)?;
    let spec = extract_gguf_spec(&src, tp_size)?;
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum DraftKind {
        None,
        DFlash2,
        Dmtp,
    }
    let draft_kind = if let Some(df) = dflash2_dir {
        if detect_dflash2_source(df)?.is_some() {
            DraftKind::DFlash2
        } else if detect_dmtp_source(df)?.is_some() {
            DraftKind::Dmtp
        } else {
            bail!(
                "GGUF pack --dflash2-dir '{}' is neither a recognized DFlash2 nor DMTP checkpoint",
                df.display()
            );
        }
    } else {
        DraftKind::None
    };
    info!(
        gguf = %src.path().display(),
        shards = src.shard_count(),
        arch = %spec.hf_arch,
        quant = spec.primary_ggml_quant.as_deref().unwrap_or("fp16"),
        avg_bpw = format_args!("{:.2}", spec.avg_bits_per_weight),
        layers = spec.num_layers,
        hidden = spec.hidden_size,
        experts = spec.num_experts,
        tp = tp_size,
        has_draft = draft_kind != DraftKind::None,
        "packing GGUF weights to native .1cw in pure Rust"
    );

    let mut writers = Vec::with_capacity(tp_size);
    for rank in 0..tp_size {
        let rank_path = out_dir.join(format!("rank{rank}.1cw"));
        writers.push(OnecwWriter::create(
            &rank_path,
            rank as u32,
            tp_size as u32,
            tp_size as u32,
            1,
            &spec.hf_arch,
            dedup_replicated,
            false,
        )?);
    }

    // Phase 1: Replicated weights (parallel across ranks) + optional DFlash2/DMTP replicated phase.
    std::thread::scope(|scope| -> Result<()> {
        let handles: Vec<_> = writers
            .iter_mut()
            .enumerate()
            .map(|(rank, w)| {
                let (src_ref, spec_ref) = (&src, &spec);
                scope.spawn(move || {
                    writer::pack_gguf_replicated_phase(src_ref, spec_ref, w, rank, tp_size)
                })
            })
            .collect();
        for h in handles {
            h.join()
                .map_err(|_| anyhow::anyhow!("GGUF replicated pack worker panicked"))??;
        }
        Ok(())
    })?;
    if let Some(df) = dflash2_dir {
        match draft_kind {
            DraftKind::DFlash2 => {
                let _ = pack_dflash2_replicated_phase(df, &mut writers, tp_size)?;
            }
            DraftKind::Dmtp => {
                let _ = pack_dmtp_replicated_phase(df, &mut writers, tp_size)?;
            }
            DraftKind::None => {}
        }
    }
    for w in &mut writers {
        w.finish_replicated_phase()?;
    }

    // Phase 2: TP-sharded weights (parallel across ranks) + optional DFlash2/DMTP sharded phase.
    std::thread::scope(|scope| -> Result<()> {
        let handles: Vec<_> = writers
            .iter_mut()
            .enumerate()
            .map(|(rank, w)| {
                let (src_ref, spec_ref) = (&src, &spec);
                scope.spawn(move || {
                    writer::pack_gguf_sharded_phase(src_ref, spec_ref, w, rank, tp_size)
                })
            })
            .collect();
        for h in handles {
            h.join()
                .map_err(|_| anyhow::anyhow!("GGUF sharded pack worker panicked"))??;
        }
        Ok(())
    })?;
    if let Some(df) = dflash2_dir {
        match draft_kind {
            DraftKind::DFlash2 => {
                let _ = pack_dflash2_sharded_phase(df, &mut writers, tp_size)?;
            }
            DraftKind::Dmtp => {
                let _ = pack_dmtp_sharded_phase(df, &mut writers, tp_size)?;
            }
            DraftKind::None => {}
        }
    }
    let mut rank_stats: Vec<OnecwWriteStats> = Vec::with_capacity(tp_size);
    for w in writers {
        rank_stats.push(w.finish()?);
    }

    let copied = src
        .path()
        .parent()
        .and_then(|parent| copy_hf_aux_files(parent, out_dir).ok())
        .unwrap_or_default();
    let copied_tok_cfg = copied.iter().any(|f| f == "tokenizer_config.json");
    let copied_tok_json = copied.iter().any(|f| f == "tokenizer.json");
    write_gguf_config_json(out_dir, &spec)?;
    let tok_pre = tokenizer::maybe_write_gguf_tokenizer_files(
        out_dir,
        src.metadata(),
        &spec,
        !copied_tok_cfg,
        !copied_tok_json,
    )?;

    let has_mtp = draft_kind == DraftKind::Dmtp;
    let has_dflash2 = draft_kind == DraftKind::DFlash2;
    let total_disk_bytes: u64 = rank_stats.iter().map(|s| s.file_bytes).sum();
    let arena_bytes = rank_stats.first().map_or(0, |s| s.arena_bytes);
    let replicated_bytes = rank_stats.first().map_or(0, |s| s.replicated_bytes);
    let elapsed_s = t0.elapsed().as_secs_f64();
    let meta_json = json!({
        "source_model": src.path().display().to_string(),
        "source_format": "gguf",
        "gguf_shards": src.shard_count(),
        "gguf_tokenizer_schema": GGUF_TOKENIZER_SCHEMA_VERSION,
        "gguf_tokenizer_pre": tok_pre,
        "native_gguf_blocks": spec.primary_ggml_quant.is_some(),
        "primary_ggml_quant": spec.primary_ggml_quant,
        "avg_bits_per_weight": (spec.avg_bits_per_weight * 100.0).round() / 100.0,
        "model_arch": spec.hf_arch,
        "num_experts": spec.num_experts,
        "tp_size": tp_size,
        "pp_size": pp_size,
        "qpn2_prepacked": false,
        "dedup_replicated": dedup_replicated && tp_size > 1,
        "lm_head_sharded": spec.lm_head_sharded,
        "has_mtp": has_mtp,
        "has_dflash2": has_dflash2,
        "total_disk_bytes": total_disk_bytes,
        "elapsed_s": (elapsed_s * 1000.0).round() / 1000.0,
    });
    fs::write(
        out_dir.join("pack_meta.json"),
        serde_json::to_vec_pretty(&meta_json)?,
    )?;
    Ok(PackSummary {
        out_dir: out_dir.to_path_buf(),
        model_arch: spec.hf_arch,
        tp_size,
        pp_size,
        total_disk_bytes,
        arena_bytes,
        replicated_bytes,
        elapsed_s,
        has_mtp,
        has_dflash2,
    })
}

fn layer_is_gdn(src: &GgufSource, layer: usize) -> bool {
    src.meta(&format!("blk.{layer}.ssm_out.weight")).is_some()
        || src
            .meta(&format!("blk.{layer}.attn_qkv_gate.weight"))
            .is_some()
        || (src.meta(&format!("blk.{layer}.attn_qkv.weight")).is_some()
            && src.meta(&format!("blk.{layer}.attn_gate.weight")).is_some())
}

fn layer_is_moe(src: &GgufSource, layer: usize) -> bool {
    src.meta(&format!("blk.{layer}.ffn_gate_exps.weight"))
        .is_some()
}

fn extract_gguf_spec(src: &GgufSource, tp_size: usize) -> Result<GgufModelSpec> {
    let md = src.metadata();
    let gguf_arch = md.arch().unwrap_or("llama").to_ascii_lowercase();
    let get_u = |suffix: &str| -> Option<usize> {
        md.get(&format!("{gguf_arch}.{suffix}"))
            .and_then(GgufValue::as_usize)
    };

    let embed = src
        .meta("token_embd.weight")
        .ok_or_else(|| anyhow::anyhow!("GGUF missing 'token_embd.weight'"))?;
    if embed.shape.len() != 2 {
        bail!(
            "GGUF 'token_embd.weight' expected 2D shape, got {:?}",
            embed.shape
        );
    }
    let (vocab_size, hidden_size) = (embed.shape[0], md.hidden_size().unwrap_or(embed.shape[1]));
    let num_layers = md.num_layers().unwrap_or_else(|| {
        (0..)
            .take_while(|n| {
                src.meta(&format!("blk.{n}.attn_norm.weight")).is_some()
                    || src.meta(&format!("blk.{n}.hc_attn_norm.weight")).is_some()
            })
            .count()
    });
    if num_layers == 0 {
        bail!("GGUF reports 0 transformer layers");
    }

    let num_experts = get_u("expert_count")
        .or_else(|| {
            (0..num_layers).find_map(|i| {
                src.meta(&format!("blk.{i}.ffn_gate_exps.weight"))
                    .and_then(|m| (m.shape.len() == 3).then_some(m.shape[0]))
            })
        })
        .unwrap_or(0);
    let num_experts_per_tok =
        get_u("expert_used_count").unwrap_or(if num_experts > 0 { 8 } else { 0 });
    let moe_intermediate_size = get_u("expert_feed_forward_length")
        .or_else(|| {
            (0..num_layers).find_map(|i| {
                src.meta(&format!("blk.{i}.ffn_gate_exps.weight"))
                    .and_then(|m| (m.shape.len() == 3).then_some(m.shape[1]))
            })
        })
        .unwrap_or(0);
    let shared_expert_intermediate_size = get_u("expert_shared_feed_forward_length")
        .or_else(|| {
            (0..num_layers).find_map(|i| {
                src.meta(&format!("blk.{i}.ffn_gate_shexp.weight"))
                    .map(|m| m.shape[0])
            })
        })
        .unwrap_or(0);

    let has_hc = src.meta("output_hc_norm.weight").is_some()
        || src.meta("blk.0.hc_attn_norm.weight").is_some();
    let (hf_arch, model_type) = match gguf_arch.as_str() {
        "qwen4exp" | "qwen4" | "qwen4moe" => {
            if num_experts > 0 || has_hc {
                ("Qwen4MoeForConditionalGeneration", "qwen4_moe_text")
            } else {
                ("Qwen3_5ForConditionalGeneration", "qwen3_5_text")
            }
        }
        "qwen35moe" | "qwen3_5_moe" => ("Qwen3_5MoeForConditionalGeneration", "qwen3_5_moe_text"),
        "qwen35" | "qwen3_5" => {
            if num_experts > 0 {
                ("Qwen3_5MoeForConditionalGeneration", "qwen3_5_moe_text")
            } else {
                ("Qwen3_5ForConditionalGeneration", "qwen3_5_text")
            }
        }
        "qwen3moe" | "qwen3_moe" => ("Qwen3MoeForCausalLM", "qwen3_moe"),
        "qwen3" => ("Qwen3ForCausalLM", "qwen3"),
        "qwen2" => ("Qwen2ForCausalLM", "qwen2"),
        "mixtral" => ("MixtralForCausalLM", "mixtral"),
        "mistral" => {
            if num_experts > 0 {
                ("MixtralForCausalLM", "mixtral")
            } else {
                ("MistralForCausalLM", "mistral")
            }
        }
        other => ("LlamaForCausalLM", other),
    };
    let (hf_arch, model_type) = (hf_arch.to_string(), model_type.to_string());
    let gemma_rms_norm = matches!(
        gguf_arch.as_str(),
        "qwen35" | "qwen3_5" | "qwen35moe" | "qwen3_5_moe" | "qwen4exp" | "qwen4" | "qwen4moe"
    );

    let num_heads = md
        .num_heads()
        .ok_or_else(|| anyhow::anyhow!("GGUF missing '{gguf_arch}.attention.head_count'"))?;
    let num_kv_heads = md.num_kv_heads().unwrap_or(num_heads);
    if num_heads == 0 || !num_heads.is_multiple_of(tp_size) {
        bail!("GGUF num_attention_heads={num_heads} not divisible by tp={tp_size}");
    }
    if num_kv_heads == 0 {
        bail!("GGUF num_key_value_heads must be > 0");
    }
    if num_kv_heads >= tp_size {
        if !num_kv_heads.is_multiple_of(tp_size) {
            bail!("GGUF num_key_value_heads={num_kv_heads} not divisible by tp={tp_size}");
        }
    } else if !tp_size.is_multiple_of(num_kv_heads) {
        bail!(
            "GGUF tp={tp_size} must be divisible by num_key_value_heads={num_kv_heads} for KV replication"
        );
    }
    let head_dim = md
        .head_dim()
        .unwrap_or_else(|| hidden_size.checked_div(num_heads).unwrap_or(128));

    let intermediate_size = md
        .intermediate_size()
        .or_else(|| {
            (0..num_layers).find_map(|i| {
                src.meta(&format!("blk.{i}.ffn_gate.weight"))
                    .map(|m| m.shape[0])
            })
        })
        .unwrap_or(moe_intermediate_size);
    if num_experts == 0 && intermediate_size == 0 {
        bail!("GGUF missing '{gguf_arch}.feed_forward_length'");
    }
    if intermediate_size > 0
        && (0..num_layers).any(|i| !layer_is_moe(src, i))
        && !intermediate_size.is_multiple_of(tp_size)
    {
        bail!("GGUF intermediate_size={intermediate_size} not divisible by tp={tp_size}");
    }
    if moe_intermediate_size > 0 && !moe_intermediate_size.is_multiple_of(tp_size) {
        bail!("GGUF moe_intermediate_size={moe_intermediate_size} not divisible by tp={tp_size}");
    }

    let layer_types: Vec<String> = (0..num_layers)
        .map(|i| {
            if layer_is_gdn(src, i) {
                "linear_attention".to_string()
            } else {
                "full_attention".to_string()
            }
        })
        .collect();
    let has_gdn = layer_types.iter().any(|t| t == "linear_attention");

    // Detect Q+Gate interleaved `attn_q` on full-attention layers (Qwen3.5/Qwen4).
    let attn_output_gate = (0..num_layers).any(|i| {
        layer_types[i] == "full_attention"
            && src
                .meta(&format!("blk.{i}.attn_q.weight"))
                .is_some_and(|m| m.shape[0] == 2 * num_heads * head_dim)
    });

    // GDN linear-attention dimensions (from GGUF metadata or inferred from layer tensors).
    let (
        linear_num_key_heads,
        linear_num_value_heads,
        linear_key_head_dim,
        linear_value_head_dim,
        linear_conv_kernel_dim,
    ) = if has_gdn {
        let gdn_idx = layer_types
            .iter()
            .position(|t| t == "linear_attention")
            .unwrap_or(0);
        let conv_k = get_u("ssm.conv_kernel")
            .or_else(|| {
                src.meta(&format!("blk.{gdn_idx}.ssm_conv1d.weight"))
                    .and_then(|m| m.shape.last().copied())
            })
            .unwrap_or(4);
        let k_dim = get_u("ssm.state_size").unwrap_or(128);
        let v_heads = get_u("ssm.time_step_rank")
            .or_else(|| {
                src.meta(&format!("blk.{gdn_idx}.ssm_dt.bias"))
                    .map(|m| m.shape[0])
            })
            .unwrap_or(num_heads * 2);
        let inner_v = get_u("ssm.inner_size")
            .or_else(|| {
                src.meta(&format!("blk.{gdn_idx}.ssm_out.weight"))
                    .map(|m| m.shape[1])
            })
            .unwrap_or(v_heads * k_dim);
        let v_dim = inner_v.checked_div(v_heads.max(1)).unwrap_or(k_dim);
        let k_heads = get_u("ssm.group_count")
            .or_else(|| {
                src.meta(&format!("blk.{gdn_idx}.attn_qkv.weight"))
                    .map(|m| {
                        let qk_rows = m.shape[0].saturating_sub(inner_v);
                        qk_rows / (2 * k_dim).max(1)
                    })
            })
            .unwrap_or(v_heads / 2)
            .max(1);
        if !k_heads.is_multiple_of(tp_size) || !v_heads.is_multiple_of(tp_size) {
            bail!("GGUF GDN heads (k={k_heads}, v={v_heads}) not divisible by tp={tp_size}");
        }
        (k_heads, v_heads, k_dim, v_dim, conv_k)
    } else {
        (0, 0, 0, 0, 0)
    };

    let (hc_count, hc_lowrank) = if has_hc {
        let count = get_u("hc_count")
            .or_else(|| {
                src.meta("output_hc_norm.weight")
                    .or_else(|| src.meta("blk.0.hc_attn_norm.weight"))
                    .and_then(|m| {
                        let tot = m.num_elements();
                        (hidden_size > 0 && tot.is_multiple_of(hidden_size))
                            .then_some(tot / hidden_size)
                    })
            })
            .unwrap_or(4);
        let lowrank = get_u("hc_lowrank")
            .or_else(|| {
                src.meta("blk.0.hc_attn_down.weight")
                    .or_else(|| src.meta("output_hc_down.weight"))
                    .map(|m| m.shape[0])
            })
            .or_else(|| {
                src.meta("blk.0.hc_attn_down_inject.weight")
                    .map(|m| m.shape[0].saturating_sub(count))
            })
            .unwrap_or(32);
        (count, lowrank)
    } else {
        (0, 0)
    };

    let rms_norm_eps = md.rms_norm_eps().unwrap_or(1e-6);
    let rope_theta = md.rope_theta().unwrap_or(10_000.0);
    let max_position_embeddings = get_u("context_length").unwrap_or(32768);
    let partial_rotary_factor = get_u("rope.dimension_count")
        .map(|rd| (rd as f64) / (head_dim.max(1) as f64))
        .unwrap_or(1.0)
        .clamp(0.0, 1.0);
    let bos_token_id = md
        .get("tokenizer.ggml.bos_token_id")
        .and_then(GgufValue::as_i64);
    let mut eos_token_ids = Vec::new();
    for key in ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"] {
        if let Some(id) = md.get(key).and_then(GgufValue::as_i64)
            && !eos_token_ids.contains(&id)
        {
            eos_token_ids.push(id);
        }
    }
    let has_output_weight = src.meta("output.weight").is_some();
    let lm_head_sharded = has_output_weight && tp_size > 1 && vocab_size.is_multiple_of(tp_size);
    let (primary_ggml_quant, avg_bits_per_weight) = summarize_layer0_quant(src, tp_size);

    Ok(GgufModelSpec {
        gguf_arch,
        hf_arch,
        model_type,
        vocab_size,
        hidden_size,
        intermediate_size,
        num_layers,
        num_heads,
        num_kv_heads,
        head_dim,
        rms_norm_eps,
        rope_theta,
        max_position_embeddings,
        partial_rotary_factor,
        gemma_rms_norm,
        attn_output_gate,
        layer_types,
        num_experts,
        num_experts_per_tok,
        moe_intermediate_size,
        shared_expert_intermediate_size,
        linear_num_key_heads,
        linear_num_value_heads,
        linear_key_head_dim,
        linear_value_head_dim,
        linear_conv_kernel_dim,
        hc_count,
        hc_lowrank,
        bos_token_id,
        eos_token_ids,
        has_output_weight,
        lm_head_sharded,
        primary_ggml_quant,
        avg_bits_per_weight,
    })
}

fn summarize_layer0_quant(src: &GgufSource, tp_size: usize) -> (Option<String>, f32) {
    let keys = [
        ("blk.0.attn_q.weight", false),
        ("blk.0.attn_qkv.weight", false),
        ("blk.0.attn_qkv_gate.weight", false),
        ("blk.0.attn_k.weight", false),
        ("blk.0.attn_v.weight", false),
        ("blk.0.attn_output.weight", true),
        ("blk.0.ssm_out.weight", true),
        ("blk.0.ffn_gate.weight", false),
        ("blk.0.ffn_up.weight", false),
        ("blk.0.ffn_down.weight", true),
        ("blk.0.ffn_gate_exps.weight", false),
        ("blk.0.ffn_up_exps.weight", false),
        ("blk.0.ffn_down_exps.weight", true),
    ];
    let (mut total_elems, mut total_bits, mut best_elems, mut primary) = (0f64, 0f64, 0usize, None);
    for (key, col_sharded) in keys {
        let Some(m) = src
            .meta(key)
            .filter(|m| m.shape.len() == 2 || m.shape.len() == 3)
        else {
            continue;
        };
        let elems = m.num_elements();
        let inner = *m.shape.last().unwrap_or(&0);
        let k_loc = if col_sharded && inner.is_multiple_of(tp_size) {
            inner / tp_size
        } else {
            inner
        };
        let bpw = if let Some(tag) = can_pack_native_gguf(m.dtype, 0, k_loc) {
            if elems > best_elems {
                best_elems = elems;
                primary = Some(tag.strip_prefix("gguf_").unwrap_or(tag).to_string());
            }
            m.dtype.bits_per_weight() as f64
        } else {
            16.0
        };
        total_elems += elems as f64;
        total_bits += (elems as f64) * bpw;
    }
    let avg = if total_elems > 0.0 {
        (total_bits / total_elems) as f32
    } else {
        16.0
    };
    (primary, avg)
}

#[inline]
pub(crate) fn can_pack_native_gguf(
    dtype: SourceDtype,
    col_start: usize,
    col_count: usize,
) -> Option<&'static str> {
    let tag = dtype.onecw_gguf_dtype_str()?;
    let blk = dtype.block_elements();
    (col_start.is_multiple_of(blk) && col_count.is_multiple_of(blk)).then_some(tag)
}

/// Read-only GGUF metadata inspection that synthesizes HuggingFace `config.json` in memory
/// without writing any `.1cw` pack files or loading tensor payloads (used by `onecat plan`).
pub fn synthesize_gguf_config_json(gguf_path: &Path, tp_size: usize) -> Result<Value> {
    if !matches!(tp_size, 1 | 2 | 4 | 8) {
        bail!("tp_size must be 1, 2, 4, or 8 (got {tp_size})");
    }
    let src = GgufSource::open(gguf_path)?;
    if src.metadata().arch() == Some(crate::pack_dsv41_gguf::DSV41_GGUF_ARCH) {
        return crate::pack_dsv41_gguf_spec::dsv41_gguf_config_json(&src);
    }
    let spec = extract_gguf_spec(&src, tp_size)?;
    Ok(build_gguf_config_json(&spec))
}

fn build_gguf_config_json(spec: &GgufModelSpec) -> Value {
    let mut obj = Map::new();
    obj.insert("architectures".into(), json!([spec.hf_arch]));
    obj.insert("model_type".into(), json!(spec.model_type));
    obj.insert("gguf_architecture".into(), json!(spec.gguf_arch));
    obj.insert("vocab_size".into(), json!(spec.vocab_size));
    obj.insert("hidden_size".into(), json!(spec.hidden_size));
    obj.insert("intermediate_size".into(), json!(spec.intermediate_size));
    obj.insert("num_hidden_layers".into(), json!(spec.num_layers));
    obj.insert("num_attention_heads".into(), json!(spec.num_heads));
    obj.insert("num_key_value_heads".into(), json!(spec.num_kv_heads));
    obj.insert("head_dim".into(), json!(spec.head_dim));
    obj.insert("rms_norm_eps".into(), json!(spec.rms_norm_eps));
    obj.insert("rope_theta".into(), json!(spec.rope_theta));
    obj.insert(
        "partial_rotary_factor".into(),
        json!(spec.partial_rotary_factor),
    );
    obj.insert(
        "max_position_embeddings".into(),
        json!(spec.max_position_embeddings),
    );
    obj.insert("tie_word_embeddings".into(), json!(!spec.has_output_weight));
    obj.insert("attn_output_gate".into(), json!(spec.attn_output_gate));
    obj.insert("layer_types".into(), json!(spec.layer_types));
    obj.insert("torch_dtype".into(), json!("float16"));
    if spec.num_experts > 0 {
        obj.insert("num_experts".into(), json!(spec.num_experts));
        obj.insert(
            "num_experts_per_tok".into(),
            json!(spec.num_experts_per_tok),
        );
        obj.insert(
            "moe_intermediate_size".into(),
            json!(spec.moe_intermediate_size),
        );
        if spec.shared_expert_intermediate_size > 0 {
            obj.insert(
                "shared_expert_intermediate_size".into(),
                json!(spec.shared_expert_intermediate_size),
            );
        }
    }
    if spec.linear_num_value_heads > 0 {
        obj.insert(
            "linear_num_key_heads".into(),
            json!(spec.linear_num_key_heads),
        );
        obj.insert(
            "linear_num_value_heads".into(),
            json!(spec.linear_num_value_heads),
        );
        obj.insert(
            "linear_key_head_dim".into(),
            json!(spec.linear_key_head_dim),
        );
        obj.insert(
            "linear_value_head_dim".into(),
            json!(spec.linear_value_head_dim),
        );
        obj.insert(
            "linear_conv_kernel_dim".into(),
            json!(spec.linear_conv_kernel_dim),
        );
    }
    if spec.hc_count > 0 {
        obj.insert("hc_count".into(), json!(spec.hc_count));
        obj.insert("hc_lowrank".into(), json!(spec.hc_lowrank));
    }
    if let Some(ref qname) = spec.primary_ggml_quant {
        obj.insert(
            "quantization_config".into(),
            json!({
                "quant_method": "gguf",
                "ggml_type": qname,
                "avg_bits_per_weight": (spec.avg_bits_per_weight * 100.0).round() / 100.0,
            }),
        );
    }
    if let Some(bos) = spec.bos_token_id {
        obj.insert("bos_token_id".into(), json!(bos));
    }
    if spec.eos_token_ids.len() == 1 {
        obj.insert("eos_token_id".into(), json!(spec.eos_token_ids[0]));
    } else if !spec.eos_token_ids.is_empty() {
        obj.insert("eos_token_id".into(), json!(spec.eos_token_ids));
    }
    Value::Object(obj)
}

fn write_gguf_config_json(out_dir: &Path, spec: &GgufModelSpec) -> Result<()> {
    let val = build_gguf_config_json(spec);
    fs::write(
        out_dir.join("config.json"),
        serde_json::to_vec_pretty(&val)?,
    )
    .context("failed to write synthesized config.json from GGUF metadata")
}
