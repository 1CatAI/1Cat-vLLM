// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Pure-Rust Gemma 4 (E2B / E4B / 26B-A4B MoE / 31B Dense / Unified)
// `.1cw` Packer across FP16, BF16, FP8, NVFP4, AWQ, GPTQ, and W8A16 for TP1/TP2/TP4.

use std::fs;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use tracing::info;

pub(crate) use self::meta::Gemma4ResolvedSpec;
pub use self::meta::{Gemma4PackMeta, parse_gemma4_meta};
use self::meta::{first_key, resolve_gemma4_spec, validate_gemma4_tp};
use crate::auto_pack::PackSummary;
use crate::gguf_dequant::f32_to_f16;
use crate::hf_linear::{LinearFmt, RankCtx, detect_linear_fmt, load_rank_col_fp16};
use crate::onecw_writer::{OnecwWriteStats, OnecwWriter};
use crate::pack_ops::{bytes_to_f32, bytes_to_fp16, copy_hf_aux_files, dequant_fp8_block_to_fp16};
use crate::pack_wna16::{PreparedWna16, Wna16Config, dequant_wna16_to_f32, extract_wna16_linear};
use crate::safetensors::SafetensorsSource;
use crate::source::{SourceDtype, WeightSource};

#[path = "pack_gemma4_layers.rs"]
mod layers;
#[path = "pack_gemma4_meta.rs"]
mod meta;
#[path = "pack_gemma4_moe.rs"]
mod moe;

#[cfg(test)]
#[path = "pack_gemma4_moe_tests.rs"]
mod moe_tests;
#[cfg(test)]
#[path = "pack_gemma4_tests.rs"]
mod tests;

/// Options controlling Gemma 4 `.1cw` packing.
#[derive(Debug, Clone)]
pub struct Gemma4PackOptions {
    pub tp_size: usize,
    pub dedup_replicated: bool,
    pub prepack_qpn2: bool,
    /// Pre-folds `per_expert_scale[e]` into expert `w2` while preserving raw `moe.per_expert_scale`.
    pub fold_per_expert_scale: bool,
}

impl Default for Gemma4PackOptions {
    fn default() -> Self {
        Self {
            tp_size: 1,
            dedup_replicated: true,
            prepack_qpn2: true,
            fold_per_expert_scale: true,
        }
    }
}

/// Packs a Gemma 4 HuggingFace Safetensors checkpoint into TP1/TP2/TP4 `.1cw` shards.
pub fn pack_gemma4_to_onecw(
    model_dir: &Path,
    out_dir: &Path,
    opts: &Gemma4PackOptions,
) -> Result<PackSummary> {
    let t0 = Instant::now();
    let tp = opts.tp_size;
    if !matches!(tp, 1 | 2 | 4) {
        bail!("Gemma 4 packer supports tp_size in {{1, 2, 4}} (got {tp})");
    }
    fs::create_dir_all(out_dir)
        .with_context(|| format!("failed creating '{}'", out_dir.display()))?;

    let src = SafetensorsSource::open(model_dir)?;
    let cfg_path = model_dir.join("config.json");
    let root: Value = serde_json::from_str(
        &fs::read_to_string(&cfg_path)
            .with_context(|| format!("failed reading '{}'", cfg_path.display()))?,
    )?;

    let mut spec = resolve_gemma4_spec(&root, &src, tp)?;
    validate_gemma4_tp(&spec.meta, tp)?;
    spec.meta.moe_per_expert_scale_folded_in_w2 =
        opts.fold_per_expert_scale && spec.meta.enable_moe_block;

    info!(
        model = %model_dir.display(),
        arch = %spec.meta.model_arch,
        tp,
        layers = spec.meta.num_hidden_layers,
        kv_shared = spec.meta.num_kv_shared_layers,
        k_eq_v = spec.meta.attention_k_eq_v,
        moe = spec.meta.enable_moe_block,
        ple_dim = spec.meta.hidden_size_per_layer_input,
        "packing Gemma 4 Safetensors to .1cw in pure Rust"
    );

    let mut writers: Vec<OnecwWriter> = (0..tp)
        .map(|rank| {
            OnecwWriter::create(
                out_dir.join(format!("rank{rank}.1cw")),
                rank as u32,
                tp as u32,
                tp as u32,
                1,
                &spec.meta.model_arch,
                opts.dedup_replicated,
                opts.prepack_qpn2,
            )
        })
        .collect::<Result<Vec<_>>>()?;

    // Phase 1: Replicated tensors (meta JSON, embeddings, norms, scalars, routers, PLE, vision, MTP).
    let meta_bytes = serde_json::to_vec(&spec.meta)?;
    emit_rep_raw_all(
        &mut writers,
        "gemma4.meta_json",
        &meta_bytes,
        "uint8",
        "row_major",
        vec![meta_bytes.len() as i64],
    )?;
    emit_rep_fp16_all(&mut writers, &src, &spec.embed_key, "embed_tokens.weight")?;
    if let Some(ref lp) = spec.lm_head_prefix
        && !spec.lm_head_sharded
    {
        emit_rep_linear_all(
            &mut writers,
            &src,
            lp,
            "lm_head",
            spec.wna16_cfg.as_ref(),
            opts.prepack_qpn2,
        )?;
    }
    emit_rep_fp16_all(&mut writers, &src, &spec.norm_key, "norm.weight")?;

    if spec.meta.hidden_size_per_layer_input > 0 {
        for rel in [
            "embed_tokens_per_layer.weight",
            "per_layer_model_projection.weight",
            "per_layer_projection_norm.weight",
        ] {
            if let Some(sk) = first_key(
                &src,
                &[format!("{}.{rel}", spec.prefix), format!("model.{rel}")],
            ) {
                emit_rep_fp16_all(&mut writers, &src, &sk, rel)?;
            }
        }
    }

    let first_shared = spec
        .meta
        .num_hidden_layers
        .saturating_sub(spec.meta.num_kv_shared_layers);
    for i in 0..spec.meta.num_hidden_layers {
        let lp = format!("{}.layers.{i}", spec.prefix);
        let is_kv_shared = spec.meta.num_kv_shared_layers > 0 && i >= first_shared;
        for suf in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
        ] {
            emit_rep_fp16_all(
                &mut writers,
                &src,
                &format!("{lp}.{suf}"),
                &format!("layers.{i}.{suf}"),
            )?;
        }
        for (cond, suf) in [
            (true, "self_attn.q_norm.weight"),
            (!is_kv_shared, "self_attn.k_norm.weight"),
        ] {
            let sk = format!("{lp}.{suf}");
            if cond && src.meta(&sk).is_some() {
                emit_rep_fp16_all(&mut writers, &src, &sk, &format!("layers.{i}.{suf}"))?;
            }
        }
        let ls_f32 = read_scalar_f32_bytes(&src, &format!("{lp}.layer_scalar"), 1.0)?;
        emit_rep_raw_all(
            &mut writers,
            &format!("layers.{i}.layer_scalar"),
            &ls_f32,
            "fp32",
            "row_major",
            vec![1],
        )?;

        if spec.meta.enable_moe_block {
            for suf in [
                "post_feedforward_layernorm_1.weight",
                "pre_feedforward_layernorm_2.weight",
                "post_feedforward_layernorm_2.weight",
                "router.scale",
            ] {
                let sk = format!("{lp}.{suf}");
                if src.meta(&sk).is_some() {
                    emit_rep_fp16_all(&mut writers, &src, &sk, &format!("layers.{i}.{suf}"))?;
                }
            }
            emit_rep_fp16_linear_all(
                &mut writers,
                &src,
                &format!("{lp}.router.proj"),
                &format!("layers.{i}.router.proj.weight"),
                spec.wna16_cfg.as_ref(),
            )?;
            let pes = layers::read_per_expert_scale_f32(&src, &lp, spec.meta.num_experts)?;
            let pes_b: Vec<u8> = pes.iter().flat_map(|v| v.to_le_bytes()).collect();
            emit_rep_raw_all(
                &mut writers,
                &format!("layers.{i}.moe.per_expert_scale"),
                &pes_b,
                "fp32",
                "row_major",
                vec![pes.len() as i64],
            )?;
        }

        if spec.meta.hidden_size_per_layer_input > 0 {
            for suf in [
                "per_layer_input_gate.weight",
                "per_layer_projection.weight",
                "post_per_layer_input_norm.weight",
            ] {
                let sk = format!("{lp}.{suf}");
                if src.meta(&sk).is_some() {
                    emit_rep_fp16_all(&mut writers, &src, &sk, &format!("layers.{i}.{suf}"))?;
                }
            }
        }
    }

    let vision_tensors = pack_gemma4_vision_replicated(&src, &mut writers)?;
    if let Some(ref mp) = spec.mtp_prefix {
        emit_gemma4_mtp_replicated(
            &src,
            mp,
            spec.meta.mtp_num_layers,
            spec.wna16_cfg.as_ref(),
            &mut writers,
        )?;
    }
    for w in &mut writers {
        w.finish_replicated_phase()?;
    }

    // Phase 2: TP-sharded attention, Dense MLP (including double-wide), MoE experts, and MTP.
    layers::emit_sharded_phase(&src, &spec, opts, &mut writers)?;

    let rank_stats = std::thread::scope(|scope| -> Result<Vec<OnecwWriteStats>> {
        let handles: Vec<_> = writers
            .into_iter()
            .map(|w| scope.spawn(move || w.finish()))
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .map_err(|_| anyhow::anyhow!("Gemma 4 writer panicked"))?
            })
            .collect()
    })?;

    copy_hf_aux_files(model_dir, out_dir)?;
    fs::write(
        out_dir.join("gemma4_meta.json"),
        serde_json::to_vec_pretty(&spec.meta)?,
    )?;

    let total_disk_bytes: u64 = rank_stats.iter().map(|s| s.file_bytes).sum();
    let arena_bytes = rank_stats.first().map_or(0, |s| s.arena_bytes);
    let replicated_bytes = rank_stats.first().map_or(0, |s| s.replicated_bytes);
    let elapsed_s = t0.elapsed().as_secs_f64();
    let pack_meta = json!({
        "source_model": model_dir.display().to_string(),
        "source_format": "safetensors",
        "model_family": "gemma4",
        "model_arch": spec.meta.model_arch,
        "tp_size": tp,
        "pp_size": 1,
        "dedup_replicated": opts.dedup_replicated && tp > 1,
        "prepack_qpn2": opts.prepack_qpn2,
        "lm_head_sharded": spec.lm_head_sharded,
        "enable_moe_block": spec.meta.enable_moe_block,
        "vision_tensors": vision_tensors,
        "has_mtp": spec.meta.has_mtp,
        "total_disk_bytes": total_disk_bytes,
        "elapsed_s": (elapsed_s * 1000.0).round() / 1000.0,
    });
    fs::write(
        out_dir.join("pack_meta.json"),
        serde_json::to_vec_pretty(&pack_meta)?,
    )?;

    Ok(PackSummary {
        out_dir: out_dir.to_path_buf(),
        model_arch: spec.meta.model_arch,
        tp_size: tp,
        pp_size: 1,
        total_disk_bytes,
        arena_bytes,
        replicated_bytes,
        elapsed_s,
        has_mtp: spec.meta.has_mtp,
        has_dflash2: false,
    })
}

fn pack_gemma4_vision_replicated(
    src: &dyn WeightSource,
    writers: &mut [OnecwWriter],
) -> Result<usize> {
    let mut keys: Vec<&str> = src
        .tensor_names()
        .into_iter()
        .filter(|n| is_gemma4_vision_key(n))
        .collect();
    keys.sort_unstable();
    let mut count = 0usize;
    for sk in keys {
        if sk.ends_with(".weight_scale_inv")
            && src
                .meta(sk.trim_end_matches("_scale_inv"))
                .is_some_and(|m| m.dtype == SourceDtype::Fp8E4m3)
        {
            continue;
        }
        let meta = src
            .meta(sk)
            .ok_or_else(|| anyhow::anyhow!("missing vision tensor '{sk}'"))?;
        let canon = sk.strip_prefix("model.").unwrap_or(sk);
        let fp16 = if meta.dtype == SourceDtype::Fp8E4m3 {
            let sc_key = format!("{sk}_scale_inv");
            let sc_meta = src
                .meta(&sc_key)
                .ok_or_else(|| anyhow::anyhow!("missing '{sc_key}'"))?;
            let s_f32 = bytes_to_f32(sc_meta.dtype, &src.read_tensor_vec(&sc_key)?)?;
            dequant_fp8_block_to_fp16(
                &src.read_tensor_vec(sk)?,
                &s_f32,
                meta.shape[0],
                meta.shape[1],
                sc_meta.shape[0],
                sc_meta.shape[1],
            )?
        } else {
            bytes_to_fp16(meta.dtype, &src.read_tensor_vec(sk)?)?
        };
        let shape: Vec<i64> = meta.shape.iter().map(|&d| d as i64).collect();
        emit_rep_raw_all(writers, canon, &fp16, "fp16", "row_major", shape)?;
        count += 1;
    }
    Ok(count)
}

fn is_gemma4_vision_key(name: &str) -> bool {
    if name.contains("embed_vision.embedding.")
        || name.starts_with("model.audio_tower.")
        || name.starts_with("audio_tower.")
        || name.starts_with("model.embed_audio.")
        || name.starts_with("embed_audio.")
    {
        return false;
    }
    name.starts_with("model.vision_tower.")
        || name.starts_with("vision_tower.")
        || name.starts_with("model.vision_embedder.")
        || name.starts_with("vision_embedder.")
        || name.starts_with("model.embed_vision.")
        || name.starts_with("embed_vision.")
}

fn emit_gemma4_mtp_replicated(
    src: &dyn WeightSource,
    mp: &str,
    mtp_layers: usize,
    wna16_cfg: Option<&Wna16Config>,
    writers: &mut [OnecwWriter],
) -> Result<()> {
    for proj in ["pre_projection", "post_projection"] {
        let hf = format!("{mp}.{proj}");
        if src.meta(&format!("{hf}.weight")).is_some()
            || src.meta(&format!("{hf}.weight_packed")).is_some()
            || src.meta(&format!("{hf}.qweight")).is_some()
        {
            emit_rep_fp16_linear_all(writers, src, &hf, &format!("mtp.{proj}.weight"), wna16_cfg)?;
        }
    }
    for rel in [
        "norm.weight",
        "masked_embedding.centroids",
        "masked_embedding.token_ordering",
    ] {
        let sk = format!("{mp}.{rel}");
        if let Some(m) = src.meta(&sk) {
            let raw = src.read_tensor_vec(&sk)?;
            let shape: Vec<i64> = m.shape.iter().map(|&d| d as i64).collect();
            if matches!(m.dtype, SourceDtype::I32 | SourceDtype::I64) {
                let dt = if m.dtype == SourceDtype::I64 {
                    "int64"
                } else {
                    "int32"
                };
                emit_rep_raw_all(writers, &format!("mtp.{rel}"), &raw, dt, "row_major", shape)?;
            } else {
                let fp16 = bytes_to_fp16(m.dtype, &raw)?;
                emit_rep_raw_all(
                    writers,
                    &format!("mtp.{rel}"),
                    &fp16,
                    "fp16",
                    "row_major",
                    shape,
                )?;
            }
        }
    }
    for j in 0..mtp_layers {
        for suf in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
            "self_attn.q_norm.weight",
        ] {
            let sk = format!("{mp}.layers.{j}.{suf}");
            if src.meta(&sk).is_some() {
                emit_rep_fp16_all(writers, src, &sk, &format!("mtp.layers.{j}.{suf}"))?;
            }
        }
        let ls = read_scalar_f32_bytes(src, &format!("{mp}.layers.{j}.layer_scalar"), 1.0)?;
        emit_rep_raw_all(
            writers,
            &format!("mtp.layers.{j}.layer_scalar"),
            &ls,
            "fp32",
            "row_major",
            vec![1],
        )?;
    }
    Ok(())
}

fn read_scalar_f32_bytes(src: &dyn WeightSource, key: &str, default_val: f32) -> Result<Vec<u8>> {
    if let Some(m) = src.meta(key) {
        let f32b = bytes_to_f32(m.dtype, &src.read_tensor_vec(key)?)?;
        if f32b.len() >= 4 {
            return Ok(f32b[..4].to_vec());
        }
    }
    Ok(default_val.to_le_bytes().to_vec())
}

pub(crate) fn emit_rep_raw_all(
    writers: &mut [OnecwWriter],
    canon: &str,
    bytes: &[u8],
    dtype: &str,
    layout: &str,
    shape: Vec<i64>,
) -> Result<()> {
    for w in writers.iter_mut() {
        let data = (!w.omits_replicated_bytes()).then_some(bytes);
        w.add_tensor(
            canon,
            data,
            dtype,
            layout,
            shape.clone(),
            bytes.len() as u64,
            true,
            1.0,
            false,
        )?;
    }
    Ok(())
}

pub(crate) fn emit_rep_fp16_all(
    writers: &mut [OnecwWriter],
    src: &dyn WeightSource,
    src_key: &str,
    canon: &str,
) -> Result<()> {
    let meta = src
        .meta(src_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{src_key}'"))?;
    let fp16 = bytes_to_fp16(meta.dtype, &src.read_tensor_vec(src_key)?)?;
    let shape: Vec<i64> = meta.shape.iter().map(|&d| d as i64).collect();
    emit_rep_raw_all(writers, canon, &fp16, "fp16", "row_major", shape)
}

fn emit_rep_linear_all(
    writers: &mut [OnecwWriter],
    src: &dyn WeightSource,
    hf_prefix: &str,
    canon_prefix: &str,
    wna16_cfg: Option<&Wna16Config>,
    prepack_qpn2: bool,
) -> Result<()> {
    if let Some(wcfg) = wna16_cfg
        && let Some(w) = extract_wna16_linear(src, hf_prefix, wcfg)?
    {
        let prep = PreparedWna16::build(&w, prepack_qpn2)?;
        for wtr in writers.iter_mut() {
            prep.write_to(wtr, canon_prefix, true)?;
        }
        return Ok(());
    }
    let ctx = RankCtx {
        rank: 0,
        tp_size: 1,
        prepack_qpn2,
    };
    let (fp16, sh) = load_rank_col_fp16(src, hf_prefix, detect_linear_fmt(src, hf_prefix)?, ctx)?;
    emit_rep_raw_all(
        writers,
        &format!("{canon_prefix}.weight"),
        &fp16,
        "fp16",
        "row_major",
        vec![sh[0] as i64, sh[1] as i64],
    )
}

fn emit_rep_fp16_linear_all(
    writers: &mut [OnecwWriter],
    src: &dyn WeightSource,
    hf_prefix: &str,
    canon_weight: &str,
    wna16_cfg: Option<&Wna16Config>,
) -> Result<()> {
    if let Some(wcfg) = wna16_cfg
        && let Some(w) = extract_wna16_linear(src, hf_prefix, wcfg)?
    {
        let fp16: Vec<u8> = dequant_wna16_to_f32(&w)
            .into_iter()
            .flat_map(|v| f32_to_f16(v).to_le_bytes())
            .collect();
        return emit_rep_raw_all(
            writers,
            canon_weight,
            &fp16,
            "fp16",
            "row_major",
            vec![w.n as i64, w.k as i64],
        );
    }
    let fmt = detect_linear_fmt(src, hf_prefix)?;
    let (fp16, sh) = if fmt == LinearFmt::Dense {
        let key = format!("{hf_prefix}.weight");
        let m = src
            .meta(&key)
            .ok_or_else(|| anyhow::anyhow!("missing '{key}'"))?;
        (
            bytes_to_fp16(m.dtype, &src.read_tensor_vec(&key)?)?,
            [m.shape[0], m.shape[1]],
        )
    } else {
        load_rank_col_fp16(
            src,
            hf_prefix,
            fmt,
            RankCtx {
                rank: 0,
                tp_size: 1,
                prepack_qpn2: false,
            },
        )?
    };
    emit_rep_raw_all(
        writers,
        canon_weight,
        &fp16,
        "fp16",
        "row_major",
        vec![sh[0] as i64, sh[1] as i64],
    )
}
