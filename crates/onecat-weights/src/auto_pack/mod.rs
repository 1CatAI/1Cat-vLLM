// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Pure-Rust direct HF Safetensors / GGUF auto-packer and transparent
// `.1cw` disk pack cache resolver (`resolve_or_prepare_pack_dir`).

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde_json::json;
use tracing::info;

use crate::cache::{PackCache, PackCacheKey, pack_tag};
use crate::format::ONECW_VERSION;
use crate::gguf_pack::{is_gguf_pack_tokenizer_current, pack_gguf_to_onecw_with_dflash2};
use crate::hf_linear::RankCtx;
use crate::onecw_writer::{OnecwWriteStats, OnecwWriter};
use crate::pack_dflash2::{
    inspect_dflash2_spec, pack_dflash2_replicated_phase, pack_dflash2_sharded_phase,
};
use crate::pack_ops::copy_hf_aux_files;
use crate::pack_wna16::{detect_wna16_config, pack_wna16_to_onecw};
use crate::safetensors::SafetensorsSource;
use crate::source::{SourceFormat, WeightSource};

mod detect;
mod pack;

use detect::{build_hf_spec, dispatch_specialized_family};
use pack::{create_hf_writer, emit_hf_replicated_phase, emit_hf_sharded_phase, pack_hf_rank};

/// Extended options for pure-Rust HuggingFace Safetensors -> `.1cw` packing across all families.
#[derive(Debug, Clone)]
pub struct HfPackOptions {
    pub tp_size: usize,
    pub pp_size: usize,
    pub pp_stage: usize,
    pub layer_split: Option<String>,
    pub dflash2_dir: Option<PathBuf>,
    pub dspark_dir: Option<PathBuf>,
    pub embed_from: Option<PathBuf>,
    pub prepack_qpn2: bool,
    pub dedup_replicated: bool,
}

impl Default for HfPackOptions {
    fn default() -> Self {
        Self {
            tp_size: 4,
            pp_size: 1,
            pp_stage: 0,
            layer_split: None,
            dflash2_dir: None,
            dspark_dir: None,
            embed_from: None,
            prepack_qpn2: false,
            dedup_replicated: true,
        }
    }
}

/// Summary returned after packing a HuggingFace Safetensors or GGUF model to `.1cw`.
#[derive(Debug, Clone)]
pub struct PackSummary {
    pub out_dir: PathBuf,
    pub model_arch: String,
    pub tp_size: usize,
    pub pp_size: usize,
    pub total_disk_bytes: u64,
    pub arena_bytes: u64,
    pub replicated_bytes: u64,
    pub elapsed_s: f64,
    pub has_mtp: bool,
    pub has_dflash2: bool,
}

/// Resolves an existing `.1cw` pack dir or transparently packs HF Safetensors / GGUF into the
/// deterministic on-disk `PackCache` (atomic commit, instant warm-boot cache hits).
pub fn resolve_or_prepare_pack_dir(
    model_path: &Path,
    explicit_pack_dir: Option<&Path>,
    cache_root: Option<&Path>,
    tp_size: usize,
    pp_size: usize,
    pp_stage: usize,
) -> Result<PathBuf> {
    resolve_or_prepare_pack_dir_with_options(
        model_path,
        explicit_pack_dir,
        cache_root,
        &HfPackOptions {
            tp_size,
            pp_size,
            pp_stage,
            ..HfPackOptions::default()
        },
    )
}

/// Extended variant of [`resolve_or_prepare_pack_dir`] honoring optional auxiliary drafter/embed
/// directories (`dflash2_dir`, `dspark_dir`, `embed_from`) with collision-free cache keys.
pub fn resolve_or_prepare_pack_dir_with_options(
    model_path: &Path,
    explicit_pack_dir: Option<&Path>,
    cache_root: Option<&Path>,
    opts: &HfPackOptions,
) -> Result<PathBuf> {
    crate::preflight::validate_overlays_for_source(
        model_path,
        explicit_pack_dir,
        opts.dflash2_dir.as_deref(),
        opts.dspark_dir.as_deref(),
        opts.embed_from.as_deref(),
        None,
    )?;
    if let Some(p) = explicit_pack_dir {
        return Ok(p.to_path_buf());
    }
    let fmt = SourceFormat::detect(model_path)?;
    if fmt == SourceFormat::Onecw {
        let dir = if model_path.is_file() {
            model_path
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .to_path_buf()
        } else {
            model_path.to_path_buf()
        };
        crate::loader::WeightArena::validate_pack(&dir, opts.tp_size, opts.pp_size, opts.pp_stage)?;
        info!(pack_dir = %dir.display(), "using pre-packed .1cw directory directly");
        return Ok(dir);
    }
    let (tp_size, pp_size, pp_stage) = (opts.tp_size, opts.pp_size, opts.pp_stage);
    let ds_gguf =
        fmt == SourceFormat::Gguf && crate::pack_dsv41_gguf::is_deepseek41_gguf(model_path);
    if pp_size != 1 && fmt != SourceFormat::Safetensors && !ds_gguf {
        bail!(
            "direct auto-packing of {} models currently requires pp_size=1 (got pp={pp_size}); pass --pack-dir for multi-node PP",
            fmt.as_str()
        );
    }

    let cache = match cache_root {
        Some(r) => PackCache::new(r),
        None => PackCache::default_location(),
    };
    let canonical_model = fs::canonicalize(model_path).unwrap_or_else(|_| model_path.to_path_buf());
    let cfg_dir = if model_path.is_file() {
        model_path.parent().unwrap_or_else(|| Path::new("."))
    } else {
        model_path
    };
    let base_tag = match fmt {
        SourceFormat::Safetensors if detect_wna16_config(cfg_dir)?.is_some() => "auto_v21_wna16",
        SourceFormat::Safetensors => "auto_v2_st",
        SourceFormat::Gguf => "auto_v22_gguf",
        SourceFormat::Onecw => unreachable!(),
    };
    let key = PackCacheKey {
        model_path: canonical_model,
        tp_size: u32::try_from(tp_size)?,
        pp_size: u32::try_from(pp_size)?,
        pp_stage: u32::try_from(pp_stage)?,
        quant_tag: pack_tag(base_tag, opts)?,
        format_version: ONECW_VERSION,
    };

    if let Some(hit) = cache.lookup(&key)?
        && (fmt != SourceFormat::Gguf
            || (hit.join("config.json").is_file() && is_gguf_pack_tokenizer_current(&hit)))
    {
        info!(pack_dir = %hit.display(), format = fmt.as_str(), tp = tp_size, "cache HIT: reusing pre-packed .1cw weights");
        return Ok(hit);
    }

    let _lock = cache.acquire_lock(&key)?;
    if let Some(hit) = cache.lookup(&key)?
        && (fmt != SourceFormat::Gguf
            || (hit.join("config.json").is_file() && is_gguf_pack_tokenizer_current(&hit)))
    {
        info!(pack_dir = %hit.display(), format = fmt.as_str(), tp = tp_size, "cache HIT after lock: reusing pre-packed .1cw weights");
        return Ok(hit);
    }
    cache.check_disk_space(model_path)?;
    eprintln!(
        "[onecat auto-pack] stage=packing progress=5% model={} format={} tp={} cache={}",
        model_path.display(),
        fmt.as_str(),
        tp_size,
        cache.root().display()
    );
    let staging = cache.begin_write(&key)?;
    let summary = match fmt {
        SourceFormat::Safetensors => {
            pack_hf_safetensors_with_options(model_path, staging.path(), opts)?
        }
        SourceFormat::Gguf if ds_gguf => {
            crate::pack_dsv41_gguf::pack_stage_with_hf_options(model_path, staging.path(), opts)?
        }
        SourceFormat::Gguf => pack_gguf_to_onecw_with_dflash2(
            model_path,
            staging.path(),
            tp_size,
            pp_size,
            opts.dedup_replicated,
            opts.dflash2_dir.as_deref(),
        )?,
        SourceFormat::Onecw => unreachable!(),
    };
    let committed = staging.commit()?;
    eprintln!(
        "[onecat auto-pack] stage=done progress=100% arch={} disk={:.2}GB elapsed={:.1}s out={}",
        summary.model_arch,
        summary.total_disk_bytes as f64 / 1e9,
        summary.elapsed_s,
        committed.display()
    );
    Ok(committed)
}

/// Pure-Rust streaming HuggingFace Safetensors -> `.1cw` v1 packer supporting:
/// - `Qwen4Moe` (FP8 block-128 MoE + GDN + QSA + 4-stream mHC + PLE + optional DFlash2)
/// - `DeepseekV41` (FP8 block-32 MLA + mHC + 384 MXFP4 experts + optional DSpark5)
/// - `Qwen3_5ForConditionalGeneration` / `Qwen3.8-27B-QUASAR-NVFP4` (GDN + gated FullAttn + NVFP4 + MTP + ViT)
/// - Standard Llama / Qwen2 / Qwen2.5 / Qwen3 / Qwen3.6 dense GQA (FP16 / BF16 / FP8 / NVFP4)
pub fn pack_hf_safetensors_to_onecw(
    model_path: &Path,
    out_dir: &Path,
    tp_size: usize,
    pp_size: usize,
    prepack_qpn2: bool,
    dedup_replicated: bool,
) -> Result<PackSummary> {
    pack_hf_safetensors_with_options(
        model_path,
        out_dir,
        &HfPackOptions {
            tp_size,
            pp_size,
            prepack_qpn2,
            dedup_replicated,
            ..HfPackOptions::default()
        },
    )
}

/// Extended pure-Rust HuggingFace Safetensors -> `.1cw` v1 packer dispatching Qwen4-MoE,
/// DeepSeek-V4.1 (+ DSpark5), and dense Qwen3.5/Llama/Qwen3 checkpoints.
pub fn pack_hf_safetensors_with_options(
    model_path: &Path,
    out_dir: &Path,
    opts: &HfPackOptions,
) -> Result<PackSummary> {
    let t0 = Instant::now();
    let tp_size = opts.tp_size;
    let pp_size = opts.pp_size;
    let prepack_qpn2 = opts.prepack_qpn2;
    let dedup_replicated = opts.dedup_replicated;
    if !matches!(tp_size, 1 | 2 | 4 | 8) {
        bail!("tp_size must be 1, 2, 4, or 8 (got {tp_size})");
    }
    let cfg_dir = if model_path.is_file() {
        model_path.parent().unwrap_or_else(|| Path::new("."))
    } else {
        model_path
    };

    // Route specialized MoE / MLA families (Qwen4-MoE, DeepSeek-V4.1, DSpark5) first.
    if let Some(routed) = dispatch_specialized_family(cfg_dir, out_dir, opts)? {
        return Ok(routed);
    }
    // Route dense WNA16 (AWQ / GPTQ / W4A16 / W8A16) HF checkpoints to pure-Rust WNA16 packer.
    if let Some(wna16_cfg) = detect_wna16_config(cfg_dir)? {
        return pack_wna16_to_onecw(model_path, cfg_dir, out_dir, &wna16_cfg, opts);
    }

    if pp_size != 1 {
        bail!("pure-Rust dense HF packer currently supports pp_size=1 (got {pp_size})");
    }
    fs::create_dir_all(out_dir)
        .with_context(|| format!("failed to create output dir '{}'", out_dir.display()))?;

    let src = SafetensorsSource::open(model_path)?;
    let mut spec = build_hf_spec(cfg_dir, &src, tp_size)?;
    if opts.dflash2_dir.is_some() {
        // Explicit DFlash2 sidecar supersedes embedded MTP layers (~2.1 GB/rank VRAM savings).
        spec.mtp_prefix = None;
    }
    let df_spec = if let Some(ref df_dir) = opts.dflash2_dir {
        let ds = inspect_dflash2_spec(df_dir)?;
        if let Some(embed_meta) = src.meta(&spec.embed_key)
            && embed_meta.shape.len() == 2
            && embed_meta.shape[1] != ds.hidden_size
        {
            bail!(
                "DFlash2 hidden_size={} does not match target model hidden_size={}",
                ds.hidden_size,
                embed_meta.shape[1]
            );
        }
        Some(ds)
    } else {
        None
    };

    let df_label = opts
        .dflash2_dir
        .as_deref()
        .map_or_else(|| "none".to_string(), |p| p.display().to_string());
    info!(
        model = %model_path.display(),
        arch = %spec.arch,
        prefix = %spec.prefix,
        layers = spec.num_layers,
        tp = tp_size,
        qpn2 = prepack_qpn2,
        lm_head_sharded = spec.lm_head_sharded,
        mtp = spec.mtp_prefix.as_deref().unwrap_or("none"),
        dflash2 = %df_label,
        "packing HuggingFace Safetensors to .1cw in pure Rust"
    );

    let rank_stats = if let Some(ref df_dir) = opts.dflash2_dir {
        let mut writers: Vec<OnecwWriter> = (0..tp_size)
            .map(|rank| {
                let rank_path = out_dir.join(format!("rank{rank}.1cw"));
                let ctx = RankCtx {
                    rank,
                    tp_size,
                    prepack_qpn2,
                };
                create_hf_writer(&spec, &rank_path, ctx, dedup_replicated)
            })
            .collect::<Result<Vec<_>>>()?;

        // Phase 1: Parallel dense replicated tensors + DFlash2 replicated metadata/norms/convs.
        std::thread::scope(|scope| -> Result<()> {
            let mut handles = Vec::with_capacity(tp_size);
            for writer in &mut writers {
                let src_ref = &src;
                let spec_ref = &spec;
                handles
                    .push(scope.spawn(move || emit_hf_replicated_phase(writer, src_ref, spec_ref)));
            }
            for h in handles {
                match h.join() {
                    Ok(res) => res?,
                    Err(_) => bail!("HF Safetensors replicated packing worker panicked"),
                }
            }
            Ok(())
        })?;
        pack_dflash2_replicated_phase(df_dir, &mut writers, tp_size)?;
        for writer in &mut writers {
            writer.finish_replicated_phase()?;
        }

        // Phase 2: Parallel dense sharded tensors + TP-sharded DFlash2 projections.
        std::thread::scope(|scope| -> Result<()> {
            let mut handles = Vec::with_capacity(tp_size);
            for (rank, writer) in writers.iter_mut().enumerate() {
                let src_ref = &src;
                let spec_ref = &spec;
                let ctx = RankCtx {
                    rank,
                    tp_size,
                    prepack_qpn2,
                };
                handles.push(
                    scope.spawn(move || emit_hf_sharded_phase(writer, src_ref, spec_ref, ctx)),
                );
            }
            for h in handles {
                match h.join() {
                    Ok(res) => res?,
                    Err(_) => bail!("HF Safetensors sharded packing worker panicked"),
                }
            }
            Ok(())
        })?;
        pack_dflash2_sharded_phase(df_dir, &mut writers, tp_size)?;

        writers
            .into_iter()
            .map(OnecwWriter::finish)
            .collect::<Result<Vec<_>>>()?
    } else {
        std::thread::scope(|scope| -> Result<Vec<OnecwWriteStats>> {
            let mut handles = Vec::with_capacity(tp_size);
            for rank in 0..tp_size {
                let src_ref = &src;
                let spec_ref = &spec;
                let rank_path = out_dir.join(format!("rank{rank}.1cw"));
                handles.push(scope.spawn(move || -> Result<OnecwWriteStats> {
                    let ctx = RankCtx {
                        rank,
                        tp_size,
                        prepack_qpn2,
                    };
                    pack_hf_rank(src_ref, spec_ref, &rank_path, ctx, dedup_replicated)
                }));
            }
            let mut stats = Vec::with_capacity(tp_size);
            for h in handles {
                match h.join() {
                    Ok(res) => stats.push(res?),
                    Err(_) => bail!("HF Safetensors packing worker thread panicked"),
                }
            }
            Ok(stats)
        })?
    };

    copy_hf_aux_files(cfg_dir, out_dir)?;
    let total_disk_bytes: u64 = rank_stats.iter().map(|s| s.file_bytes).sum();
    let arena_bytes = rank_stats.first().map_or(0, |s| s.arena_bytes);
    let replicated_bytes = rank_stats.first().map_or(0, |s| s.replicated_bytes);
    let elapsed_s = t0.elapsed().as_secs_f64();
    let has_dflash2 = df_spec.is_some();
    let has_mtp = spec.mtp_prefix.is_some();

    let meta_json = json!({
        "source_model": model_path.display().to_string(),
        "source_format": "safetensors",
        "model_arch": spec.arch,
        "tp_size": tp_size,
        "pp_size": pp_size,
        "qpn2_prepacked": prepack_qpn2,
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
        model_arch: spec.arch,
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

#[cfg(test)]
#[path = "../auto_pack_tests.rs"]
mod tests;

#[cfg(test)]
mod dflash2_pack_tests {
    use std::fs::File;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    use serde_json::Value;

    use super::*;
    use crate::format::ONECW_FLAG_REPLICATED_OMITTED;
    use crate::onecw_writer::OnecwFile;

    struct TmpGuard(PathBuf);
    impl TmpGuard {
        fn new(tag: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let p = std::env::temp_dir()
                .join(format!("onecat_dense_df2_{tag}_{}_{n}", std::process::id()));
            let _ = fs::remove_dir_all(&p);
            fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for TmpGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn bf16_zeros(n: usize) -> Vec<u8> {
        vec![0u8; n * 2]
    }

    fn write_st(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
        let mut hdr = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let start = payload.len();
            payload.extend_from_slice(bytes);
            hdr.insert(
                (*name).to_string(),
                json!({"dtype": dtype, "shape": shape, "data_offsets": [start, payload.len()]}),
            );
        }
        let hb = serde_json::to_vec(&Value::Object(hdr)).unwrap();
        let mut f = File::create(path).unwrap();
        f.write_all(&(hb.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&hb).unwrap();
        f.write_all(&payload).unwrap();
    }

    fn build_synthetic_dflash2(dir: &Path, h: usize) {
        fs::create_dir_all(dir).unwrap();
        let hd = 16usize;
        let q_dim = 2 * hd;
        let cfg = json!({
            "architectures": ["Qwen3DFlash2ForCausalLM"],
            "model_type": "dflash",
            "num_hidden_layers": 1,
            "hidden_size": h,
            "intermediate_size": h,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": hd,
            "is_causal": false,
            "rope_theta": 1000000.0,
            "dflash_config": {
                "target_layer_ids": [0],
                "block_size": 8,
                "mask_token_id": 248077,
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "sliding_window": 2048
            }
        });
        fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
        let num_groups = h / 16;
        let delta_rows = 2 * 2 * num_groups;
        let tensors: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = vec![
            ("fc.weight", "BF16", vec![h, h], bf16_zeros(h * h)),
            ("hidden_norm.weight", "BF16", vec![h], bf16_zeros(h)),
            ("norm.weight", "BF16", vec![h], bf16_zeros(h)),
            (
                "layers.0.input_layernorm.weight",
                "BF16",
                vec![h],
                bf16_zeros(h),
            ),
            (
                "layers.0.post_attention_layernorm.weight",
                "BF16",
                vec![h],
                bf16_zeros(h),
            ),
            (
                "layers.0.self_attn.q_norm.weight",
                "BF16",
                vec![hd],
                bf16_zeros(hd),
            ),
            (
                "layers.0.self_attn.k_norm.weight",
                "BF16",
                vec![hd],
                bf16_zeros(hd),
            ),
            (
                "layers.0.attention_conv.base_kernel",
                "BF16",
                vec![2, 2, h],
                bf16_zeros(4 * h),
            ),
            (
                "layers.0.attention_conv.kernel_projection.weight",
                "BF16",
                vec![delta_rows, h],
                bf16_zeros(delta_rows * h),
            ),
            (
                "layers.0.mlp_conv.base_kernel",
                "BF16",
                vec![2, 2, h],
                bf16_zeros(4 * h),
            ),
            (
                "layers.0.mlp_conv.kernel_projection.weight",
                "BF16",
                vec![delta_rows, h],
                bf16_zeros(delta_rows * h),
            ),
            (
                "layers.0.self_attn.q_proj.weight",
                "BF16",
                vec![q_dim, h],
                bf16_zeros(q_dim * h),
            ),
            (
                "layers.0.self_attn.k_proj.weight",
                "BF16",
                vec![q_dim, h],
                bf16_zeros(q_dim * h),
            ),
            (
                "layers.0.self_attn.v_proj.weight",
                "BF16",
                vec![q_dim, h],
                bf16_zeros(q_dim * h),
            ),
            (
                "layers.0.self_attn.o_proj.weight",
                "BF16",
                vec![h, q_dim],
                bf16_zeros(h * q_dim),
            ),
            (
                "layers.0.mlp.gate_proj.weight",
                "BF16",
                vec![h, h],
                bf16_zeros(h * h),
            ),
            (
                "layers.0.mlp.up_proj.weight",
                "BF16",
                vec![h, h],
                bf16_zeros(h * h),
            ),
            (
                "layers.0.mlp.down_proj.weight",
                "BF16",
                vec![h, h],
                bf16_zeros(h * h),
            ),
        ];
        write_st(&dir.join("model.safetensors"), &tensors);
    }

    #[test]
    fn dense_hf_packer_embeds_dflash2_sidecar_and_validates_hidden_size() {
        let tmp = TmpGuard::new("tp2");
        let model_dir = tmp.0.join("Qwen38-Dense-Tiny");
        let df_dir = tmp.0.join("DFlash2-Tiny");
        let df_bad_dir = tmp.0.join("DFlash2-BadHidden");
        let out_dir = tmp.0.join("out_1cw");
        fs::create_dir_all(&model_dir).unwrap();

        let cfg = json!({
            "architectures": ["Qwen3ForCausalLM"],
            "model_type": "qwen3",
            "hidden_size": 32,
            "intermediate_size": 32,
            "vocab_size": 8,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "tie_word_embeddings": false
        });
        fs::write(
            model_dir.join("config.json"),
            serde_json::to_vec(&cfg).unwrap(),
        )
        .unwrap();
        let dense_tensors: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = vec![
            (
                "model.embed_tokens.weight",
                "BF16",
                vec![8, 32],
                bf16_zeros(8 * 32),
            ),
            ("lm_head.weight", "BF16", vec![8, 32], bf16_zeros(8 * 32)),
            ("model.norm.weight", "BF16", vec![32], bf16_zeros(32)),
            (
                "model.layers.0.input_layernorm.weight",
                "BF16",
                vec![32],
                bf16_zeros(32),
            ),
            (
                "model.layers.0.post_attention_layernorm.weight",
                "BF16",
                vec![32],
                bf16_zeros(32),
            ),
            (
                "model.layers.0.self_attn.q_proj.weight",
                "BF16",
                vec![32, 32],
                bf16_zeros(32 * 32),
            ),
            (
                "model.layers.0.self_attn.k_proj.weight",
                "BF16",
                vec![32, 32],
                bf16_zeros(32 * 32),
            ),
            (
                "model.layers.0.self_attn.v_proj.weight",
                "BF16",
                vec![32, 32],
                bf16_zeros(32 * 32),
            ),
            (
                "model.layers.0.self_attn.o_proj.weight",
                "BF16",
                vec![32, 32],
                bf16_zeros(32 * 32),
            ),
            (
                "model.layers.0.mlp.gate_proj.weight",
                "BF16",
                vec![32, 32],
                bf16_zeros(32 * 32),
            ),
            (
                "model.layers.0.mlp.up_proj.weight",
                "BF16",
                vec![32, 32],
                bf16_zeros(32 * 32),
            ),
            (
                "model.layers.0.mlp.down_proj.weight",
                "BF16",
                vec![32, 32],
                bf16_zeros(32 * 32),
            ),
        ];
        write_st(&model_dir.join("model.safetensors"), &dense_tensors);

        build_synthetic_dflash2(&df_dir, 32);
        let summary = pack_hf_safetensors_with_options(
            &model_dir,
            &out_dir,
            &HfPackOptions {
                tp_size: 2,
                dflash2_dir: Some(df_dir),
                dedup_replicated: true,
                ..HfPackOptions::default()
            },
        )
        .unwrap();
        assert!(!summary.has_mtp);
        assert!(summary.has_dflash2);

        let meta_raw = fs::read(out_dir.join("pack_meta.json")).unwrap();
        let meta_json: Value = serde_json::from_slice(&meta_raw).unwrap();
        assert_eq!(meta_json["has_dflash2"], json!(true));
        assert_eq!(meta_json["has_mtp"], json!(false));

        let f0 = OnecwFile::open(&out_dir.join("rank0.1cw")).unwrap();
        let f1 = OnecwFile::open(&out_dir.join("rank1.1cw")).unwrap();
        assert_ne!(f0.header().flags & ONECW_FLAG_REPLICATED_OMITTED, 0);
        assert_ne!(f1.header().flags & ONECW_FLAG_REPLICATED_OMITTED, 0);
        assert_eq!(f1.read_tensor_bytes("dflash2.meta").unwrap(), None);

        let df_meta_bytes = f0.read_tensor_bytes("dflash2.meta").unwrap().unwrap();
        assert_eq!(df_meta_bytes.len(), 22 * 4);
        let df_meta: Vec<i32> = df_meta_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect();
        assert_eq!(df_meta[0], 1); // num_layers
        assert_eq!(df_meta[1], 32); // hidden_size
        assert_eq!(df_meta[6], 8); // block_size
        assert_eq!(df_meta[20], 0); // is_causal == false (bidirectional)
        assert!(f0.tensor("dflash2.fc.weight").unwrap().replicated);
        assert!(f1.tensor("dflash2.fc.weight").unwrap().replicated);
        assert_eq!(
            f0.tensor("dflash2.layers.0.self_attn.q_proj.weight")
                .unwrap()
                .shape,
            vec![16, 32]
        );
        assert_eq!(
            f1.tensor("dflash2.layers.0.mlp.gate_up_proj.weight")
                .unwrap()
                .shape,
            vec![32, 32]
        );

        // Hidden-size mismatch must fail fast with a clear error.
        build_synthetic_dflash2(&df_bad_dir, 64);
        let err = pack_hf_safetensors_with_options(
            &model_dir,
            &tmp.0.join("out_bad"),
            &HfPackOptions {
                tp_size: 2,
                dflash2_dir: Some(df_bad_dir),
                ..HfPackOptions::default()
            },
        );
        assert!(err.is_err());
    }
}
