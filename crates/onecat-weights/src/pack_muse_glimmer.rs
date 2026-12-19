// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Pure-Rust Muse-Glimmer 1.5 (NVFP4 ModelOpt & BF16->FP16) `.1cw` Packer.
//
// Phase 1-3 packs the 52L text backbone (4-Norm sandwich, iRoPE 3:1 SWA/NoPE, gated GQA,
// weightless-normed embeddings kept RAW for DFlash-2, padded 256-aligned vocab, skipped vision
// tower) plus optional official DFlash-2 `-assistant` sidecar (NVFP4 QAT or BF16).

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tracing::info;

use crate::auto_pack::PackSummary;
use crate::hf_linear::{
    LinearFmt, RankCtx, ShardMode, detect_linear_fmt, emit_fp16_tensor, emit_fused_gate_up,
    emit_nvfp4_pair, emit_sharded_linear, has_linear, resolve_nvfp4_keys, slice_2d_for_rank,
};
use crate::onecw_writer::{OnecwWriteStats, OnecwWriter};
use crate::pack_ops::{
    bytes_to_fp16, bytes_to_fp16_scaled, concat_rows, copy_hf_aux_files, dequant_nvfp4_to_fp16,
    qpn2_prepack_nvfp4, rescale_fp8_e4m3_inplace,
};
use crate::safetensors::SafetensorsSource;
use crate::source::WeightSource;

#[path = "pack_muse_glimmer_dflash2.rs"]
mod dflash2;

#[cfg(test)]
#[path = "pack_muse_glimmer_tests.rs"]
mod tests;

/// Vocabulary alignment ensuring `vocab_local % 32 == 0` for TP in `{1, 2, 4, 8}`.
pub const MUSE_GLIMMER_VOCAB_ALIGN: usize = 256;

/// Returns the 256-aligned padded vocabulary size (e.g. `202_048 -> 202_240`).
#[inline]
pub const fn muse_glimmer_padded_vocab(raw_vocab: usize) -> usize {
    raw_vocab.next_multiple_of(MUSE_GLIMMER_VOCAB_ALIGN)
}

/// Options controlling Muse-Glimmer `.1cw` packing.
#[derive(Debug, Clone)]
pub struct MuseGlimmerPackOptions {
    pub tp_size: usize,
    pub dflash2_dir: Option<PathBuf>,
    pub prepack_qpn2: bool,
    pub dedup_replicated: bool,
}

impl Default for MuseGlimmerPackOptions {
    fn default() -> Self {
        Self {
            tp_size: 4,
            dflash2_dir: None,
            prepack_qpn2: true,
            dedup_replicated: true,
        }
    }
}

/// Serialized architectural metadata emitted as `muse_glimmer.meta_json` in every `.1cw` shard.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MuseGlimmerPackMeta {
    pub model_arch: String,
    pub vocab_size: usize,
    pub unpadded_vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub post_norm_eps: f32,
    pub qk_scale_factor: f32,
    pub output_multiplier: f32,
    pub final_logit_softcapping: f32,
    pub sliding_window: usize,
    pub rope_theta: f64,
    pub layer_is_sliding: Vec<bool>,
    pub layer_use_rope: Vec<bool>,
    pub lm_head_sharded: bool,
    pub is_nvfp4: bool,
}

/// Parses `muse_glimmer.meta_json` bytes from a `.1cw` tensor or sidecar file.
pub fn parse_muse_glimmer_meta(bytes: &[u8]) -> Result<MuseGlimmerPackMeta> {
    serde_json::from_slice(bytes).context("failed to parse muse_glimmer.meta_json")
}

struct ResolvedSpec {
    meta: MuseGlimmerPackMeta,
    prefix: String,
    embed_prefix: String,
    norm_key: String,
    lm_head_prefix: String,
    legacy_norm_names: bool,
}

/// Packs a Muse-Glimmer HuggingFace Safetensors checkpoint (NVFP4 or BF16/FP16) into `.1cw` shards.
pub fn pack_muse_glimmer_to_onecw(
    model_dir: &Path,
    out_dir: &Path,
    opts: &MuseGlimmerPackOptions,
) -> Result<PackSummary> {
    let t0 = Instant::now();
    let tp = opts.tp_size;
    if !matches!(tp, 1 | 2 | 4 | 8) {
        bail!("Muse-Glimmer packer supports tp_size in {{1, 2, 4, 8}} (got {tp})");
    }
    fs::create_dir_all(out_dir)
        .with_context(|| format!("failed creating '{}'", out_dir.display()))?;

    let src = SafetensorsSource::open(model_dir)?;
    let cfg_path = model_dir.join("config.json");
    let root: Value = serde_json::from_str(
        &fs::read_to_string(&cfg_path)
            .with_context(|| format!("failed reading '{}'", cfg_path.display()))?,
    )
    .with_context(|| format!("failed parsing '{}'", cfg_path.display()))?;
    let spec = resolve_spec(&root, &src, tp)?;
    let m = &spec.meta;

    let skipped_vision = src
        .tensor_names()
        .iter()
        .filter(|n| n.contains("vision_"))
        .count();
    info!(
        model = %model_dir.display(),
        arch = %m.model_arch,
        tp,
        layers = m.num_hidden_layers,
        hidden = m.hidden_size,
        vocab = m.vocab_size,
        unpadded_vocab = m.unpadded_vocab_size,
        nvfp4 = m.is_nvfp4,
        prepack_qpn2 = opts.prepack_qpn2,
        has_dflash2 = opts.dflash2_dir.is_some(),
        skipped_vision,
        "packing Muse-Glimmer Safetensors to .1cw in pure Rust"
    );

    let mut writers: Vec<OnecwWriter> = (0..tp)
        .map(|rank| {
            OnecwWriter::create(
                out_dir.join(format!("rank{rank}.1cw")),
                rank as u32,
                tp as u32,
                tp as u32,
                1,
                &m.model_arch,
                opts.dedup_replicated,
                opts.prepack_qpn2,
            )
        })
        .collect::<Result<Vec<_>>>()?;

    // Phase 1: Replicated tensors (meta JSON, RAW padded FP16 embed_tokens, norms, DFlash-2 rep).
    let meta_bytes = serde_json::to_vec(m)?;
    emit_rep_raw_all(
        &mut writers,
        "muse_glimmer.meta_json",
        &meta_bytes,
        "uint8",
        "row_major",
        vec![meta_bytes.len() as i64],
        1.0,
    )?;
    emit_padded_embed_fp16(&mut writers, &src, &spec)?;
    emit_rep_fp16_all(&mut writers, &src, &spec.norm_key, "norm.weight")?;

    for i in 0..m.num_hidden_layers {
        let lp = format!("{}.layers.{i}", spec.prefix);
        emit_rep_fp16_all(
            &mut writers,
            &src,
            &format!("{lp}.input_layernorm.weight"),
            &format!("layers.{i}.input_layernorm.weight"),
        )?;
        let (post_attn_src, pre_ffn_src) = if spec.legacy_norm_names {
            ("post_attn_norm.weight", "post_attention_layernorm.weight")
        } else {
            (
                "post_attention_layernorm.weight",
                "pre_feedforward_layernorm.weight",
            )
        };
        emit_rep_fp16_all(
            &mut writers,
            &src,
            &format!("{lp}.{post_attn_src}"),
            &format!("layers.{i}.post_attention_layernorm.weight"),
        )?;
        emit_rep_fp16_all(
            &mut writers,
            &src,
            &format!("{lp}.{pre_ffn_src}"),
            &format!("layers.{i}.pre_feedforward_layernorm.weight"),
        )?;
        emit_rep_fp16_all(
            &mut writers,
            &src,
            &format!("{lp}.post_feedforward_layernorm.weight"),
            &format!("layers.{i}.post_feedforward_layernorm.weight"),
        )?;
    }

    let has_dflash2 = if let Some(ref df_dir) = opts.dflash2_dir {
        dflash2::emit_replicated(df_dir, &mut writers, tp, opts.prepack_qpn2)?;
        true
    } else {
        false
    };
    for w in &mut writers {
        w.finish_replicated_phase()?;
    }

    // Phase 2: TP-sharded layer weights (in parallel across ranks for fast NVFP4 packing).
    let (src_ref, spec_ref) = (&src, &spec);
    std::thread::scope(|scope| -> Result<()> {
        let handles: Vec<_> = writers
            .iter_mut()
            .enumerate()
            .map(|(rank, writer)| {
                let ctx = RankCtx {
                    rank,
                    tp_size: tp,
                    prepack_qpn2: opts.prepack_qpn2,
                };
                scope.spawn(move || emit_rank_layers_and_head(writer, src_ref, spec_ref, ctx))
            })
            .collect();
        for h in handles {
            h.join()
                .map_err(|_| anyhow::anyhow!("Muse-Glimmer shard packer thread panicked"))??;
        }
        Ok(())
    })?;

    if let Some(ref df_dir) = opts.dflash2_dir {
        dflash2::emit_sharded(df_dir, &mut writers, tp, m.vocab_size, opts.prepack_qpn2)?;
    }

    let rank_stats = std::thread::scope(|scope| -> Result<Vec<OnecwWriteStats>> {
        let handles: Vec<_> = writers
            .into_iter()
            .map(|w| scope.spawn(move || w.finish()))
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .map_err(|_| anyhow::anyhow!("Muse-Glimmer writer panicked"))?
            })
            .collect()
    })?;

    copy_hf_aux_files(model_dir, out_dir)?;
    fs::write(
        out_dir.join("muse_glimmer_meta.json"),
        serde_json::to_vec_pretty(m)?,
    )?;

    let total_disk_bytes: u64 = rank_stats.iter().map(|s| s.file_bytes).sum();
    let arena_bytes = rank_stats.first().map_or(0, |s| s.arena_bytes);
    let replicated_bytes = rank_stats.first().map_or(0, |s| s.replicated_bytes);
    let elapsed_s = t0.elapsed().as_secs_f64();
    let pack_meta = json!({
        "source_model": model_dir.display().to_string(),
        "source_format": "safetensors",
        "model_family": "muse_glimmer",
        "model_arch": m.model_arch,
        "tp_size": tp,
        "pp_size": 1,
        "vocab_size": m.vocab_size,
        "unpadded_vocab_size": m.unpadded_vocab_size,
        "dedup_replicated": opts.dedup_replicated && tp > 1,
        "prepack_qpn2": opts.prepack_qpn2,
        "lm_head_sharded": m.lm_head_sharded,
        "is_nvfp4": m.is_nvfp4,
        "has_mtp": false,
        "has_dflash2": has_dflash2,
        "skipped_vision_tensors": skipped_vision,
        "total_disk_bytes": total_disk_bytes,
        "elapsed_s": (elapsed_s * 1000.0).round() / 1000.0,
    });
    fs::write(
        out_dir.join("pack_meta.json"),
        serde_json::to_vec_pretty(&pack_meta)?,
    )?;

    Ok(PackSummary {
        out_dir: out_dir.to_path_buf(),
        model_arch: m.model_arch.clone(),
        tp_size: tp,
        pp_size: 1,
        total_disk_bytes,
        arena_bytes,
        replicated_bytes,
        elapsed_s,
        has_mtp: false,
        has_dflash2,
    })
}

fn emit_rank_layers_and_head(
    writer: &mut OnecwWriter,
    src: &SafetensorsSource,
    spec: &ResolvedSpec,
    ctx: RankCtx,
) -> Result<()> {
    let m = &spec.meta;
    let kvh = Some(m.num_key_value_heads);
    for i in 0..m.num_hidden_layers {
        let lp = format!("{}.layers.{i}", spec.prefix);
        let cp = format!("layers.{i}");
        let gate_src = if has_linear(src, &format!("{lp}.self_attn.gate_proj")) {
            format!("{lp}.self_attn.gate_proj")
        } else {
            format!("{lp}.self_attn.output_gate_proj")
        };
        emit_fused_qkvg(
            writer,
            src,
            [
                (&format!("{lp}.self_attn.q_proj"), ShardMode::Col, None),
                (&gate_src, ShardMode::Col, None),
                (&format!("{lp}.self_attn.k_proj"), ShardMode::KvCol, kvh),
                (&format!("{lp}.self_attn.v_proj"), ShardMode::KvCol, kvh),
            ],
            &format!("{cp}.self_attn.qkvg_proj"),
            ctx,
        )?;
        emit_sharded_linear(
            writer,
            src,
            &format!("{lp}.self_attn.o_proj"),
            &format!("{cp}.self_attn.o_proj"),
            ShardMode::Row,
            ctx,
            None,
        )?;
        emit_fused_gate_up(
            writer,
            src,
            &format!("{lp}.mlp.gate_proj"),
            &format!("{lp}.mlp.up_proj"),
            &format!("{cp}.mlp.gate_up_proj"),
            ctx,
        )?;
        emit_sharded_linear(
            writer,
            src,
            &format!("{lp}.mlp.down_proj"),
            &format!("{cp}.mlp.down_proj"),
            ShardMode::Row,
            ctx,
            None,
        )?;
    }
    emit_padded_lm_head(writer, src, spec, ctx)
}

/// Fuses `[q, gate, k, v]` into a single rank-local row-concatenated tensor so SM70 hits
/// `onecat_nvfp4_gemm_qpn2_split4` (`M <= 40`) losslessly (all 52/52 official NVFP4 layers share
/// bit-identical `weight_scale_2`; differing scales rescale their FP8 E4M3 blocks cleanly).
fn emit_fused_qkvg(
    writer: &mut OnecwWriter,
    src: &SafetensorsSource,
    parts: [(&str, ShardMode, Option<usize>); 4],
    dst_prefix: &str,
    ctx: RankCtx,
) -> Result<()> {
    let fmts = [
        detect_linear_fmt(src, parts[0].0)?,
        detect_linear_fmt(src, parts[1].0)?,
        detect_linear_fmt(src, parts[2].0)?,
        detect_linear_fmt(src, parts[3].0)?,
    ];
    let all_nvfp4 = fmts
        .iter()
        .all(|f| matches!(f, LinearFmt::Nvfp4Ct | LinearFmt::Nvfp4Modelopt));
    if all_nvfp4 {
        let mut keys = Vec::with_capacity(4);
        let mut common = 0.0f32;
        for (i, (pfx, _, _)) in parts.iter().enumerate() {
            let k = resolve_nvfp4_keys(src, pfx, fmts[i])?;
            common = common.max(k.eff_scale);
            keys.push(k);
        }
        let (mut codes, mut scales, mut rows, mut k_bytes) = (Vec::new(), Vec::new(), 0usize, 0);
        for (k, &(_, mode, kv)) in keys.iter().zip(parts.iter()) {
            let (c, c_sh, _) = slice_2d_for_rank(src, &k.codes_key, mode, ctx, kv)?;
            let (mut s, _, _) = slice_2d_for_rank(src, &k.scales_key, mode, ctx, kv)?;
            if common > 0.0 && (k.eff_scale - common).abs() / common > 1e-6 && k.eff_scale < common
            {
                rescale_fp8_e4m3_inplace(&mut s, k.eff_scale / common);
            }
            rows += c_sh[0];
            k_bytes = c_sh[1];
            codes.push(c);
            scales.push(s);
        }
        let c_refs: Vec<&[u8]> = codes.iter().map(Vec::as_slice).collect();
        let s_refs: Vec<&[u8]> = scales.iter().map(Vec::as_slice).collect();
        return emit_nvfp4_pair(
            writer,
            dst_prefix,
            concat_rows(&c_refs),
            concat_rows(&s_refs),
            [rows, k_bytes],
            common,
            ctx.prepack_qpn2,
        );
    }
    let (mut bufs, mut rows, mut k_cols) = (Vec::new(), 0usize, 0usize);
    for (pfx, mode, kv) in parts {
        let key = format!("{pfx}.weight");
        let (raw, sh, dt) = slice_2d_for_rank(src, &key, mode, ctx, kv)?;
        rows += sh[0];
        k_cols = sh[1];
        bufs.push(bytes_to_fp16(dt, &raw)?);
    }
    let refs: Vec<&[u8]> = bufs.iter().map(Vec::as_slice).collect();
    emit_fp16_tensor(
        writer,
        format!("{dst_prefix}.weight"),
        &concat_rows(&refs),
        vec![rows as i64, k_cols as i64],
    )
}

fn emit_padded_embed_fp16(
    writers: &mut [OnecwWriter],
    src: &SafetensorsSource,
    spec: &ResolvedSpec,
) -> Result<()> {
    let m = &spec.meta;
    let h = m.hidden_size;
    let unpadded = m.unpadded_vocab_size;
    let padded = m.vocab_size;
    let fmt = detect_linear_fmt(src, &spec.embed_prefix)?;
    let mut out = vec![0u8; padded * h * 2];
    const CHUNK: usize = 4096;
    match fmt {
        LinearFmt::Nvfp4Ct | LinearFmt::Nvfp4Modelopt => {
            let k = resolve_nvfp4_keys(src, &spec.embed_prefix, fmt)?;
            let mut row = 0usize;
            while row < unpadded {
                let cnt = (unpadded - row).min(CHUNK);
                let c = src.read_row_slice(&k.codes_key, row, cnt)?;
                let s = src.read_row_slice(&k.scales_key, row, cnt)?;
                let fp16 = dequant_nvfp4_to_fp16(&c, &s, cnt, h, k.eff_scale)?;
                out[row * h * 2..(row + cnt) * h * 2].copy_from_slice(&fp16);
                row += cnt;
            }
        }
        LinearFmt::Dense => {
            let key = format!("{}.weight", spec.embed_prefix);
            let meta = src
                .meta(&key)
                .ok_or_else(|| anyhow::anyhow!("missing embed tensor '{key}'"))?;
            let mut row = 0usize;
            while row < unpadded {
                let cnt = (unpadded - row).min(CHUNK);
                let raw = src.read_row_slice(&key, row, cnt)?;
                let fp16 = bytes_to_fp16(meta.dtype, &raw)?;
                out[row * h * 2..(row + cnt) * h * 2].copy_from_slice(&fp16);
                row += cnt;
            }
        }
        other => bail!(
            "unsupported embed_tokens format {other:?} for '{}'",
            spec.embed_prefix
        ),
    }
    emit_rep_raw_all(
        writers,
        "embed_tokens.weight",
        &out,
        "fp16",
        "row_major",
        vec![padded as i64, h as i64],
        1.0,
    )
}

fn emit_padded_lm_head(
    writer: &mut OnecwWriter,
    src: &SafetensorsSource,
    spec: &ResolvedSpec,
    ctx: RankCtx,
) -> Result<()> {
    let m = &spec.meta;
    let h = m.hidden_size;
    let unpadded = m.unpadded_vocab_size;
    let vl = m.vocab_size / ctx.tp_size;
    let r_start = ctx.rank * vl;
    let valid_end = (r_start + vl).min(unpadded);
    let valid_cnt = valid_end.saturating_sub(r_start);
    let fmt = detect_linear_fmt(src, &spec.lm_head_prefix)?;
    match fmt {
        LinearFmt::Nvfp4Ct | LinearFmt::Nvfp4Modelopt => {
            let k = resolve_nvfp4_keys(src, &spec.lm_head_prefix, fmt)?;
            let k_half = h / 2;
            let k_groups = h / 16;
            let mut codes = vec![0u8; vl * k_half];
            let mut scales = vec![0u8; vl * k_groups];
            if valid_cnt > 0 {
                let c = src.read_row_slice(&k.codes_key, r_start, valid_cnt)?;
                let s = src.read_row_slice(&k.scales_key, r_start, valid_cnt)?;
                codes[..c.len()].copy_from_slice(&c);
                scales[..s.len()].copy_from_slice(&s);
            }
            emit_nvfp4_pair(
                writer,
                "lm_head",
                codes,
                scales,
                [vl, k_half],
                k.eff_scale,
                ctx.prepack_qpn2,
            )
        }
        LinearFmt::Dense => {
            let key = format!("{}.weight", spec.lm_head_prefix);
            let meta = src
                .meta(&key)
                .ok_or_else(|| anyhow::anyhow!("missing lm_head tensor '{key}'"))?;
            let mut fp16 = vec![0u8; vl * h * 2];
            if valid_cnt > 0 {
                let raw = src.read_row_slice(&key, r_start, valid_cnt)?;
                let conv = bytes_to_fp16_scaled(meta.dtype, &raw, spec.meta.output_multiplier)?;
                fp16[..conv.len()].copy_from_slice(&conv);
            }
            emit_fp16_tensor(
                writer,
                "lm_head.weight".to_string(),
                &fp16,
                vec![vl as i64, h as i64],
            )
        }
        other => bail!(
            "unsupported lm_head format {other:?} for '{}'",
            spec.lm_head_prefix
        ),
    }
}

fn resolve_spec(root: &Value, src: &SafetensorsSource, tp: usize) -> Result<ResolvedSpec> {
    let text = root.get("text_config").unwrap_or(root);
    let model_arch = root
        .get("architectures")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(Value::as_str)
        .unwrap_or("MuseGlimmerForConditionalGeneration")
        .to_string();
    let req_u = |k: &str| {
        text.get(k)
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .ok_or_else(|| anyhow::anyhow!("Muse-Glimmer config missing '{k}'"))
    };
    let opt_u = |k: &str| text.get(k).and_then(Value::as_u64).map(|v| v as usize);
    let opt_f = |k: &str, d: f64| text.get(k).and_then(Value::as_f64).unwrap_or(d);

    let unpadded_vocab_size = req_u("vocab_size")?;
    let vocab_size = muse_glimmer_padded_vocab(unpadded_vocab_size);
    let hidden_size = req_u("hidden_size")?;
    let intermediate_size = req_u("intermediate_size")?;
    let num_hidden_layers = req_u("num_hidden_layers")?;
    let num_attention_heads = req_u("num_attention_heads")?;
    let num_key_value_heads = opt_u("num_key_value_heads").unwrap_or(num_attention_heads);
    let head_dim = opt_u("head_dim").unwrap_or(128);

    if !num_attention_heads.is_multiple_of(tp) {
        bail!("num_attention_heads={num_attention_heads} not divisible by tp={tp}");
    }
    if !intermediate_size.is_multiple_of(tp) {
        bail!("intermediate_size={intermediate_size} not divisible by tp={tp}");
    }
    if num_key_value_heads >= tp {
        if !num_key_value_heads.is_multiple_of(tp) {
            bail!("num_key_value_heads={num_key_value_heads} not divisible by tp={tp}");
        }
    } else if !tp.is_multiple_of(num_key_value_heads.max(1)) {
        bail!("tp={tp} not divisible by num_key_value_heads={num_key_value_heads}");
    }

    let names = src.tensor_names();
    let prefix = if names
        .iter()
        .any(|n| n.starts_with("model.language_model.layers."))
    {
        "model.language_model"
    } else if names
        .iter()
        .any(|n| n.starts_with("language_model.model.layers."))
    {
        "language_model.model"
    } else {
        "model"
    }
    .to_string();

    let embed_prefix = [
        format!("{prefix}.embed_tokens"),
        "model.language_model.embed_tokens".to_string(),
        "model.embed_tokens".to_string(),
    ]
    .into_iter()
    .find(|p| has_linear(src, p))
    .ok_or_else(|| anyhow::anyhow!("missing Muse-Glimmer embed_tokens weight"))?;
    let norm_key = [
        format!("{prefix}.norm.weight"),
        "model.language_model.norm.weight".to_string(),
        "model.norm.weight".to_string(),
    ]
    .into_iter()
    .find(|k| src.meta(k).is_some())
    .ok_or_else(|| anyhow::anyhow!("missing Muse-Glimmer final norm.weight"))?;
    let lm_head_prefix = [
        "lm_head".to_string(),
        format!("{prefix}.lm_head"),
        "model.lm_head".to_string(),
    ]
    .into_iter()
    .find(|p| has_linear(src, p))
    .ok_or_else(|| anyhow::anyhow!("missing Muse-Glimmer lm_head weight"))?;

    let legacy_norm_names = src
        .meta(&format!("{prefix}.layers.0.post_attn_norm.weight"))
        .is_some();
    let layer_is_sliding: Vec<bool> = match text.get("layer_types").and_then(Value::as_array) {
        Some(arr) if arr.len() == num_hidden_layers => arr
            .iter()
            .map(|v| v.as_str() == Some("sliding_attention"))
            .collect(),
        _ => (0..num_hidden_layers).map(|i| (i + 1) % 4 != 0).collect(),
    };
    let layer_use_rope = match text.get("layer_rope_theta").and_then(Value::as_array) {
        Some(arr) if arr.len() == num_hidden_layers => arr
            .iter()
            .map(|v| v.as_f64().is_some_and(|t| t > 0.0))
            .collect(),
        _ => layer_is_sliding.clone(),
    };
    let rope_theta = text
        .get("rope_parameters")
        .and_then(|rp| rp.get("rope_theta"))
        .and_then(Value::as_f64)
        .or_else(|| text.get("rope_theta").and_then(Value::as_f64))
        .unwrap_or(500_000.0);
    let is_nvfp4 = matches!(
        detect_linear_fmt(src, &format!("{prefix}.layers.0.mlp.gate_proj"))?,
        LinearFmt::Nvfp4Ct | LinearFmt::Nvfp4Modelopt
    );
    Ok(ResolvedSpec {
        meta: MuseGlimmerPackMeta {
            model_arch,
            vocab_size,
            unpadded_vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rms_norm_eps: opt_f("rms_norm_eps", 1e-5) as f32,
            post_norm_eps: opt_f("post_norm_eps", 1e-8) as f32,
            qk_scale_factor: opt_f("qk_scale_factor", 1.0) as f32,
            output_multiplier: opt_f("output_multiplier", 1.0) as f32,
            final_logit_softcapping: opt_f("final_logit_softcapping", 0.0) as f32,
            sliding_window: opt_u("sliding_window").unwrap_or(2048),
            rope_theta,
            layer_is_sliding,
            layer_use_rope,
            lm_head_sharded: tp > 1,
            is_nvfp4,
        },
        prefix,
        embed_prefix,
        norm_key,
        lm_head_prefix,
        legacy_norm_names,
    })
}

pub(super) fn emit_rep_raw_all(
    writers: &mut [OnecwWriter],
    name: &str,
    data: &[u8],
    dtype: &str,
    layout: &str,
    shape: Vec<i64>,
    global_scale: f32,
) -> Result<()> {
    let nb = data.len() as u64;
    for w in writers.iter_mut() {
        let payload = (!w.omits_replicated_bytes()).then_some(data);
        w.add_tensor(
            name,
            payload,
            dtype,
            layout,
            shape.clone(),
            nb,
            true,
            global_scale,
            false,
        )?;
    }
    Ok(())
}

pub(super) fn emit_rep_fp16_all(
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
    emit_rep_raw_all(writers, canon, &fp16, "fp16", "row_major", shape, 1.0)
}

pub(super) fn emit_rep_linear_all(
    writers: &mut [OnecwWriter],
    src: &dyn WeightSource,
    hf_prefix: &str,
    canon_prefix: &str,
    prepack_qpn2: bool,
) -> Result<()> {
    match detect_linear_fmt(src, hf_prefix)? {
        fmt @ (LinearFmt::Nvfp4Ct | LinearFmt::Nvfp4Modelopt) => {
            let k = resolve_nvfp4_keys(src, hf_prefix, fmt)?;
            let c_meta = src
                .meta(&k.codes_key)
                .ok_or_else(|| anyhow::anyhow!("missing '{}'", k.codes_key))?;
            if c_meta.shape.len() != 2 {
                bail!(
                    "expected 2D NVFP4 '{}', got {:?}",
                    k.codes_key,
                    c_meta.shape
                );
            }
            let (n, k_half) = (c_meta.shape[0], c_meta.shape[1]);
            let k_full = k_half * 2;
            let k_groups = k_full / 16;
            let codes = src.read_tensor_vec(&k.codes_key)?;
            let scales = src.read_tensor_vec(&k.scales_key)?;
            let (fc, fs, layout) =
                if prepack_qpn2 && n.is_multiple_of(32) && k_full.is_multiple_of(16) {
                    let (qc, qs) = qpn2_prepack_nvfp4(&codes, &scales, n, k_full)?;
                    (qc, qs, "nvfp4_qpn2")
                } else {
                    (codes, scales, "nvfp4_raw")
                };
            emit_rep_raw_all(
                writers,
                &format!("{canon_prefix}.weight_packed"),
                &fc,
                "nvfp4_e2m1",
                layout,
                vec![n as i64, k_half as i64],
                k.eff_scale,
            )?;
            emit_rep_raw_all(
                writers,
                &format!("{canon_prefix}.weight_scale"),
                &fs,
                "fp8_e4m3",
                layout,
                vec![n as i64, k_groups as i64],
                k.eff_scale,
            )
        }
        LinearFmt::Dense => emit_rep_fp16_all(
            writers,
            src,
            &format!("{hf_prefix}.weight"),
            &format!("{canon_prefix}.weight"),
        ),
        other => bail!("unsupported replicated linear format {other:?} for '{hf_prefix}'"),
    }
}
