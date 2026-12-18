// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 GGUF (`deepseek41`) -> per-PP-stage TP-sharded `.1cw` packer.
//
// Dense projections keep their raw GGML blocks (`gemm_gguf`); a projection whose rank slice of K
// breaks the block grid (the shared expert's down projection: 576 columns at TP4) is restored to
// FP16. Routed experts are split "down rows": rank r holds W13 = [gate rows; up rows] of its slice
// of the intermediate (K = hidden) and W2 rows of its slice of the hidden size over the full
// intermediate (K = intermediate), so every rank keeps whole GGML blocks. Each expert's bytes are
// contiguous inside `layers.N.ffn.experts.{w13,w2}.weight` ([E, rows, row_bytes]), so a later
// host-offload loader can address any expert from the `.1cw` tensor offset without repacking.
// Names, shapes and config: `pack_dsv41_gguf_spec`; tensor emission: `pack_dsv41_gguf_emit`.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde_json::json;
use tracing::info;

use crate::auto_pack::PackSummary;
use crate::gguf::{GgufSource, GgufValue};
use crate::gguf_pack::{GGUF_TOKENIZER_SCHEMA_VERSION, write_gguf_tokenizer_files};
use crate::pack_dsv41::{
    DsparkPackOptions, compute_stage_layer_range, pack_deepseek_v41_dspark, resolve_pp_partition,
};
use crate::pack_dsv41_gguf_emit::{
    dequant_rows_f16, emit_gguf_experts_down_rows, prepare_rep_layer, prepare_sharded_layer,
    rep_f16,
};
use crate::pack_dsv41_gguf_spec::{Dsv41GgufConfig, Dsv41Tensors, dsv41_gguf_config_json};
use crate::pack_dsv41_layers::{
    PreparedRepEntry, PreparedShardedEntry, emit_rep_bytes, finalize_and_verify,
    write_sharded_entries_parallel,
};
use crate::pack_engram_gguf::write_dsv41_engram_sidecars_from_gguf;
use crate::pack_qwen4_aux::{packer_threads, run_ordered_pipeline, write_ranks_parallel};
use crate::stream_writer::StreamingOnecwWriter;

/// GGUF `general.architecture` of DeepSeek-V4.1 Flash.
pub const DSV41_GGUF_ARCH: &str = "deepseek41";
/// HuggingFace architecture the packed stages declare (the HF FP8/MXFP4 path declares the same).
pub(crate) const DSV41_HF_ARCH: &str = "DeepseekV41ForCausalLM";

#[derive(Debug, Clone)]
pub struct Dsv41GgufPackOptions {
    pub tp_size: usize,
    pub pp_size: usize,
    pub pp_stage: usize,
    pub layer_split: Option<String>,
    /// Engram table GGUF (IQ4_NL). `None`: a single `*Engram*.gguf` beside the backbone is used.
    pub engram_gguf: Option<PathBuf>,
    /// DSpark5 draft (HF FP8/MXFP4 safetensors). Packed on the last stage into `dsv41_dspark`
    /// (see `dspark_sidecar_dir`) with the backbone's own FP16 embedding.
    pub dspark_dir: Option<PathBuf>,
    pub dedup_replicated: bool,
    pub checksum: bool,
    pub skip_verify: bool,
}

impl Default for Dsv41GgufPackOptions {
    fn default() -> Self {
        Self {
            tp_size: 4,
            pp_size: 1,
            pp_stage: 0,
            layer_split: None,
            engram_gguf: None,
            dspark_dir: None,
            dedup_replicated: true,
            checksum: false,
            skip_verify: false,
        }
    }
}

/// True when `path` is a GGUF whose `general.architecture` is `deepseek41`.
pub fn is_deepseek41_gguf(path: &Path) -> bool {
    GgufSource::open(path)
        .ok()
        .is_some_and(|src| src.metadata().arch() == Some(DSV41_GGUF_ARCH))
}

fn find_engram_gguf(backbone: &Path) -> Option<PathBuf> {
    let dir = backbone.parent()?;
    let mut found: Vec<PathBuf> = fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p != backbone
                && p.extension().and_then(|e| e.to_str()) == Some("gguf")
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.to_ascii_lowercase().contains("engram"))
        })
        .collect();
    (found.len() == 1).then(|| found.remove(0))
}

/// Where a stage's DSpark5 sidecar goes, where the engine looks for it (`locate_dspark_dir`):
/// inside a single-stage pack, else beside the `dsv41_stage{s}` directories.
pub(crate) fn dspark_sidecar_dir(out_dir: &Path, pp_size: usize) -> PathBuf {
    match out_dir.parent().filter(|p| !p.as_os_str().is_empty()) {
        Some(parent) if pp_size > 1 => parent.join("dsv41_dspark"),
        _ => out_dir.join("dsv41_dspark"),
    }
}

/// Packs one pipeline stage of a DeepSeek-V4.1 GGUF into TP-sharded `.1cw` rank files plus
/// `config.json`, tokenizer files, `stage_info.json`, `pack_meta.json` and (on stages that hold an
/// Engram layer) the Engram sidecars.
pub fn pack_deepseek_v41_gguf_stage(
    gguf_path: &Path,
    out_dir: &Path,
    opts: &Dsv41GgufPackOptions,
) -> Result<PackSummary> {
    let t0 = Instant::now();
    let tp = opts.tp_size;
    if !matches!(tp, 1 | 2 | 4 | 8) {
        bail!("DeepSeek-V4.1 GGUF packer requires tp_size in {{1, 2, 4, 8}} (got {tp})");
    }
    fs::create_dir_all(out_dir)
        .with_context(|| format!("failed to create '{}'", out_dir.display()))?;
    let src = GgufSource::open(gguf_path)?;
    if src.metadata().arch() != Some(DSV41_GGUF_ARCH) {
        bail!(
            "'{}' is not a {DSV41_GGUF_ARCH} GGUF (arch {:?})",
            gguf_path.display(),
            src.metadata().arch()
        );
    }
    let cfg = Dsv41GgufConfig::from_source(&src)?;
    let t = Dsv41Tensors::new(&src);
    t.validate(&cfg)?;
    if !cfg.heads.is_multiple_of(tp) || !cfg.o_groups.is_multiple_of(tp) {
        bail!(
            "DeepSeek-V4.1 heads={} / o_groups={} not divisible by tp={tp}",
            cfg.heads,
            cfg.o_groups
        );
    }
    let (pp, stage) = (opts.pp_size, opts.pp_stage);
    let pp_counts = resolve_pp_partition(cfg.num_layers, pp, opts.layer_split.as_deref())?;
    let (start, end) =
        compute_stage_layer_range(cfg.num_layers, pp, stage, opts.layer_split.as_deref())?;
    let (is_first, is_last) = (stage == 0, stage + 1 == pp);
    let shard_lm_head = tp > 1;
    if shard_lm_head && !cfg.vocab.is_multiple_of(tp) {
        bail!("DeepSeek-V4.1 vocab {} not divisible by tp={tp}", cfg.vocab);
    }
    info!(
        gguf = %gguf_path.display(), pp, tp, stage, start, end,
        experts = cfg.num_experts, workers = packer_threads(),
        "packing DeepSeek-V4.1 GGUF PP stage to native .1cw"
    );

    let mut writers: Vec<StreamingOnecwWriter> = (0..tp)
        .map(|r| {
            StreamingOnecwWriter::create(
                out_dir.join(format!("rank{r}.1cw")),
                r as u32,
                tp as u32,
                tp as u32,
                pp as u32,
                stage as u32,
                Some(start),
                Some(end),
                DSV41_HF_ARCH,
                opts.dedup_replicated,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let emit_rep = |writers: &mut [StreamingOnecwWriter], e: PreparedRepEntry| {
        emit_rep_bytes(
            writers,
            &e.name,
            &e.bytes,
            e.dtype,
            e.layout,
            e.shape,
            opts.checksum,
        )
    };

    // Phase 1: replicated tensors.
    if is_first {
        emit_rep(
            &mut writers,
            rep_f16(&t, "token_embd.weight", "embed_tokens.weight".into())?,
        )?;
    }
    if is_last {
        emit_rep(
            &mut writers,
            rep_f16(&t, "output_norm.weight", "norm.weight".into())?,
        )?;
        if !shard_lm_head {
            emit_rep(
                &mut writers,
                rep_f16(&t, "output.weight", "lm_head.weight".into())?,
            )?;
        }
    }
    run_ordered_pipeline(
        end - start,
        4,
        packer_threads().min(4),
        |off| prepare_rep_layer(&t, start + off),
        |_off, entries| {
            for e in entries {
                emit_rep(&mut writers, e)?;
            }
            Ok(())
        },
    )?;
    for w in &mut writers {
        w.finish_replicated_phase()?;
    }

    // Phase 2: TP-sharded tensors and the routed experts.
    for l in start..end {
        let entries = prepare_sharded_layer(&t, l, tp)?;
        write_sharded_entries_parallel(&mut writers, &entries, opts.checksum)?;
        emit_gguf_experts_down_rows(&mut writers, &t, l)?;
        write_ranks_parallel(&mut writers, |_r, w| w.flush_data())?;
    }
    if is_last && shard_lm_head {
        let (k, m) = t.req("output.weight")?;
        let vl = cfg.vocab / tp;
        let src_ref = &src;
        let per_rank = std::thread::scope(|s| -> Result<Vec<Vec<u8>>> {
            let hs: Vec<_> = (0..tp)
                .map(|r| s.spawn(move || dequant_rows_f16(src_ref, k, m, r * vl, vl)))
                .collect();
            hs.into_iter()
                .map(|h| {
                    h.join()
                        .map_err(|_| anyhow::anyhow!("lm_head worker panicked"))?
                })
                .collect()
        })?;
        let head = PreparedShardedEntry {
            name: "lm_head.weight".into(),
            dtype: "fp16",
            layout: "row_major",
            shape: vec![vl as i64, cfg.hidden as i64],
            per_rank,
        };
        write_sharded_entries_parallel(&mut writers, &[head], opts.checksum)?;
    }
    let stats = finalize_and_verify(writers, opts.skip_verify)?;

    // Config, tokenizer and the Engram sidecars beside the rank files.
    let config = dsv41_gguf_config_json(&src)?;
    fs::write(
        out_dir.join("config.json"),
        serde_json::to_vec_pretty(&config)?,
    )
    .context("failed to write DeepSeek-V4.1 GGUF config.json")?;
    let md = src.metadata();
    let tok_id = |k: &str| md.get(k).and_then(GgufValue::as_i64);
    let eos: Vec<i64> = tok_id("tokenizer.ggml.eos_token_id").into_iter().collect();
    let tok_pre = write_gguf_tokenizer_files(
        out_dir,
        md,
        DSV41_GGUF_ARCH,
        tok_id("tokenizer.ggml.bos_token_id"),
        &eos,
        true,
        true,
    )?;
    let stage_engram: Vec<usize> = cfg
        .engram_layers
        .iter()
        .copied()
        .filter(|l| (start..end).contains(l))
        .collect();
    let engram_src = if stage_engram.is_empty() {
        None
    } else {
        opts.engram_gguf
            .clone()
            .or_else(|| find_engram_gguf(gguf_path))
    };
    if let Some(eg) = &engram_src {
        write_dsv41_engram_sidecars_from_gguf(gguf_path, eg, out_dir, tp)?;
    } else if !stage_engram.is_empty() {
        tracing::warn!(
            layers = ?stage_engram,
            "no Engram GGUF given or found beside the backbone: Engram sidecars not written"
        );
    }

    let dspark = match (&opts.dspark_dir, is_last) {
        (Some(src_dir), true) => Some(pack_deepseek_v41_dspark(
            src_dir,
            &dspark_sidecar_dir(out_dir, pp),
            &DsparkPackOptions {
                tp_size: tp,
                embed_from: Some(gguf_path.to_path_buf()),
                dedup_replicated: opts.dedup_replicated,
                checksum: opts.checksum,
                skip_verify: opts.skip_verify,
            },
        )?),
        _ => None,
    };

    let total_disk: u64 = stats.iter().map(|s| s.file_bytes).sum();
    let elapsed_s = t0.elapsed().as_secs_f64();
    let stage_meta = json!({
        "model_arch": DSV41_HF_ARCH,
        "model_dir": gguf_path.display().to_string(),
        "pp_size": pp,
        "tp_size": tp,
        "pp_stage": stage,
        "pp_partition": pp_counts,
        "start_layer": start,
        "end_layer": end,
        "num_experts": cfg.num_experts,
        "dedup_replicated": opts.dedup_replicated,
        "shard_lm_head": shard_lm_head,
        "experts_layout": "gguf_down_rows",
        "engram_gguf": engram_src.as_ref().map(|p| p.display().to_string()),
        "dspark_dir": dspark.as_ref().map(|d| d.out_dir.display().to_string()),
        "total_disk_bytes": total_disk,
        "pack_elapsed_s": (elapsed_s * 1000.0).round() / 1000.0,
    });
    fs::write(
        out_dir.join("stage_info.json"),
        serde_json::to_vec_pretty(&stage_meta)?,
    )?;
    let pack_meta = json!({
        "source_model": gguf_path.display().to_string(),
        "source_format": "gguf",
        "gguf_shards": src.shard_count(),
        "gguf_tokenizer_schema": GGUF_TOKENIZER_SCHEMA_VERSION,
        "gguf_tokenizer_pre": tok_pre,
        "native_gguf_blocks": true,
        "primary_ggml_quant": config["quantization_config"]["ggml_type"],
        "avg_bits_per_weight": config["quantization_config"]["avg_bits_per_weight"],
        "model_arch": DSV41_HF_ARCH,
        "num_experts": cfg.num_experts,
        "tp_size": tp,
        "pp_size": pp,
        "pp_stage": stage,
        "qpn2_prepacked": false,
        "dedup_replicated": opts.dedup_replicated && tp > 1,
        "lm_head_sharded": shard_lm_head,
        "has_mtp": false,
        "has_dflash2": false,
        "total_disk_bytes": total_disk,
        "elapsed_s": (elapsed_s * 1000.0).round() / 1000.0,
    });
    fs::write(
        out_dir.join("pack_meta.json"),
        serde_json::to_vec_pretty(&pack_meta)?,
    )?;

    Ok(PackSummary {
        out_dir: out_dir.to_path_buf(),
        model_arch: DSV41_HF_ARCH.to_string(),
        tp_size: tp,
        pp_size: pp,
        total_disk_bytes: total_disk,
        arena_bytes: stats.first().map_or(0, |s| s.arena_bytes),
        replicated_bytes: stats.first().map_or(0, |s| s.replicated_bytes),
        elapsed_s,
        has_mtp: dspark.is_some(),
        has_dflash2: false,
    })
}

/// One stage for the auto-packer's cache (`onecat serve --model x.gguf --pp N --pp-stage S`).
pub(crate) fn pack_stage_with_hf_options(
    gguf_path: &Path,
    out_dir: &Path,
    opts: &crate::auto_pack::HfPackOptions,
) -> Result<PackSummary> {
    if opts.dflash2_dir.is_some() {
        bail!("DeepSeek-V4.1 GGUF packing takes no --dflash2-dir draft overlay");
    }
    let stage_opts = Dsv41GgufPackOptions {
        tp_size: opts.tp_size,
        pp_size: opts.pp_size,
        pp_stage: opts.pp_stage,
        layer_split: opts.layer_split.clone(),
        dspark_dir: opts.dspark_dir.clone(),
        dedup_replicated: opts.dedup_replicated,
        ..Default::default()
    };
    pack_deepseek_v41_gguf_stage(gguf_path, out_dir, &stage_opts)
}

/// Packs every stage: `pp == 1` into `out_dir`, else into `out_dir/dsv41_stage{s}`.
pub fn pack_deepseek_v41_gguf_all_stages(
    gguf_path: &Path,
    out_dir: &Path,
    opts: &Dsv41GgufPackOptions,
) -> Result<PackSummary> {
    if opts.pp_size <= 1 {
        return pack_deepseek_v41_gguf_stage(
            gguf_path,
            out_dir,
            &Dsv41GgufPackOptions {
                pp_size: 1,
                pp_stage: 0,
                ..opts.clone()
            },
        );
    }
    let t0 = Instant::now();
    let mut last: Option<PackSummary> = None;
    let mut total = 0u64;
    for s in 0..opts.pp_size {
        let sum = pack_deepseek_v41_gguf_stage(
            gguf_path,
            &out_dir.join(format!("dsv41_stage{s}")),
            &Dsv41GgufPackOptions {
                pp_stage: s,
                ..opts.clone()
            },
        )?;
        total += sum.total_disk_bytes;
        last = Some(sum);
    }
    let mut sum = last.ok_or_else(|| anyhow::anyhow!("no stages packed"))?;
    sum.out_dir = out_dir.to_path_buf();
    sum.total_disk_bytes = total;
    sum.elapsed_s = t0.elapsed().as_secs_f64();
    Ok(sum)
}

#[cfg(test)]
#[path = "pack_dsv41_gguf_tests.rs"]
mod tests;
