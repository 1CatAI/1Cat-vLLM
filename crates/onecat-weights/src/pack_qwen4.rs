// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Pure-Rust parallel streaming packer for Qwen4-MoE (FP8 block-128 MoE + GDN +
// QSA + 4-stream mHC + Layer-1 PLE `ple_ngram_fp8.bin` + optional DFlash2 speculative drafter).

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use tracing::info;

pub(crate) use self::pack_qwen4_linear::{
    emit_fused_gate_up_fp16, emit_kv_sharded_fp16, emit_sharded_fp16,
};
use crate::auto_pack::PackSummary;
use crate::onecw_writer::OnecwWriteStats;
use crate::pack_qwen4_aux::{
    PleTableInfo, emit_dflash2_replicated, emit_ple_replicated, pack_ple_ngram_bin, packer_threads,
    parallel_bytes_to_fp16, run_ordered_pipeline,
};
use crate::pack_qwen4_layers::emit_sharded_phase;
use crate::st_reader::RawSafetensorsStore;
use crate::stream_writer::{
    StreamingOnecwWriter, bytes_to_fp16_raw, copy_support_files_with_compat,
};

#[path = "pack_qwen4_linear.rs"]
pub(crate) mod pack_qwen4_linear;
#[path = "pack_qwen4_moe.rs"]
pub(crate) mod pack_qwen4_moe;
#[path = "pack_qwen4_moe_3d.rs"]
pub(crate) mod pack_qwen4_moe_3d;
#[path = "pack_qwen4_moe_write.rs"]
pub(crate) mod pack_qwen4_moe_write;
#[path = "pack_qwen4_mtp.rs"]
pub(crate) mod pack_qwen4_mtp;

use self::pack_qwen4_mtp::{
    MtpPackSource, emit_mtp_replicated, is_dflash2_checkpoint, resolve_mtp_source,
};

/// Options for packing a Qwen4-MoE HuggingFace Safetensors checkpoint into `.1cw`.
#[derive(Debug, Clone)]
pub struct Qwen4PackOptions {
    pub tp_size: usize,
    pub dflash2_dir: Option<PathBuf>,
    pub dedup_replicated: bool,
    pub skip_ple_if_exists: bool,
}

impl Default for Qwen4PackOptions {
    fn default() -> Self {
        Self {
            tp_size: 4,
            dflash2_dir: None,
            dedup_replicated: true,
            skip_ple_if_exists: true,
        }
    }
}

pub(crate) struct Qwen4Spec {
    pub(crate) arch: String,
    pub(crate) prefix: String,
    pub(crate) num_layers: usize,
    pub(crate) hidden_size: usize,
    pub(crate) hc_count: usize,
    pub(crate) hc_lowrank: usize,
    pub(crate) num_q_heads: usize,
    pub(crate) num_kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) lin_k_heads: usize,
    pub(crate) lin_v_heads: usize,
    pub(crate) lin_k_dim: usize,
    pub(crate) lin_v_dim: usize,
    pub(crate) num_experts: usize,
    pub(crate) moe_inter: usize,
    pub(crate) layer_types: Vec<String>,
    pub(crate) ple_layer_idx: Option<usize>,
    pub(crate) eos_token_id: i64,
    pub(crate) ngram_size: i64,
    pub(crate) heads_per_ngram: i64,
    pub(crate) ple_conv_kernel_size: i64,
    pub(crate) use_hc: bool,
    pub(crate) tie_word_embeddings: bool,
}

/// Packs Qwen4-MoE / Qwen3.8-Flash-Next / Qwen3.5-3.6-MoE (+ optional PLE, DFlash2, or
/// standalone/inline MTP-4/5) into TP1/TP2/TP4 `.1cw` files.
pub fn pack_qwen4_to_onecw(
    model_dir: &Path,
    out_dir: &Path,
    opts: &Qwen4PackOptions,
) -> Result<PackSummary> {
    pack_qwen4_to_onecw_with_mtp(model_dir, out_dir, opts, None)
}

/// Same as `pack_qwen4_to_onecw`, with an explicit standalone `--mtp-dir` (`dmtp` / `Flash-Next-MTP`).
pub fn pack_qwen4_to_onecw_with_mtp(
    model_dir: &Path,
    out_dir: &Path,
    opts: &Qwen4PackOptions,
    mtp_dir: Option<&Path>,
) -> Result<PackSummary> {
    pack_qwen4_to_onecw_with_options(model_dir, out_dir, opts, mtp_dir, false)
}

/// Same as `pack_qwen4_to_onecw_with_mtp`, with optional TP vocab-parallel `embed_tokens.weight`
/// sharding (`[V/tp, H]` per rank when `shard_embed_tokens && opts.tp_size > 1`, saving
/// `728 MiB/GPU` on Qwen4-35B / `1.82 GiB/GPU` on 27B; auto-detected by `VocabParallelEmbed`).
pub fn pack_qwen4_to_onecw_with_options(
    model_dir: &Path,
    out_dir: &Path,
    opts: &Qwen4PackOptions,
    mtp_dir: Option<&Path>,
    shard_embed_tokens: bool,
) -> Result<PackSummary> {
    let t0 = Instant::now();
    let tp = opts.tp_size;
    if !matches!(tp, 1 | 2 | 4) {
        bail!("Qwen4 packer supports tp_size in {{1, 2, 4}} (got {tp})");
    }
    fs::create_dir_all(out_dir)
        .with_context(|| format!("failed to create '{}'", out_dir.display()))?;

    let store = RawSafetensorsStore::open(model_dir)?;
    let spec = parse_qwen4_spec(model_dir, &store, tp)?;
    info!(
        model = %model_dir.display(),
        arch = %spec.arch,
        prefix = %spec.prefix,
        tp,
        workers = packer_threads(),
        layers = spec.num_layers,
        experts = spec.num_experts,
        use_hc = spec.use_hc,
        hc_count = spec.hc_count,
        hc_lowrank = spec.hc_lowrank,
        ple = ?spec.ple_layer_idx,
        "packing Qwen4/Qwen3.8/Qwen3.5-MoE to .1cw in parallel pure Rust"
    );

    let ple_info = if let Some(pli) = spec.ple_layer_idx {
        Some(pack_ple_ngram_bin(
            &store,
            &spec.prefix,
            pli,
            out_dir,
            opts.skip_ple_if_exists,
        )?)
    } else {
        None
    };

    // Classify draft directory: explicit `mtp_dir`, DFlash2 `dflash2_dir`, standalone `dmtp` passed
    // via `dflash2_dir`, or inline `mtp.*` tensors embedded inside `model_dir`.
    let mut dflash: Option<(RawSafetensorsStore, Value)> = None;
    let mut mtp_src: Option<MtpPackSource> = None;
    if let Some(dir) = mtp_dir {
        mtp_src = resolve_mtp_source(dir, &spec, false)?;
        if mtp_src.is_none() {
            bail!(
                "no standalone MTP weights found in '--mtp-dir' '{}'",
                dir.display()
            );
        }
    }
    if let Some(ref dir) = opts.dflash2_dir {
        if is_dflash2_checkpoint(dir) {
            let cfg_raw = fs::read_to_string(dir.join("config.json"))
                .with_context(|| format!("failed reading DFlash2 config in '{}'", dir.display()))?;
            let cfg: Value = serde_json::from_str(&cfg_raw)?;
            let df_store = RawSafetensorsStore::open(dir)?;
            dflash = Some((df_store, cfg));
        } else if mtp_src.is_none() {
            mtp_src = resolve_mtp_source(dir, &spec, false)?;
            if mtp_src.is_none() {
                bail!(
                    "draft dir '{}' is neither DFlash2 nor standalone dmtp/MTP",
                    dir.display()
                );
            }
        }
    }
    if dflash.is_none() && mtp_src.is_none() {
        mtp_src = resolve_mtp_source(model_dir, &spec, true)?;
    }

    let mut writers: Vec<StreamingOnecwWriter> = (0..tp)
        .map(|r| {
            StreamingOnecwWriter::create(
                out_dir.join(format!("rank{r}.1cw")),
                r as u32,
                tp as u32,
                tp as u32,
                1,
                0,
                None,
                None,
                &spec.arch,
                opts.dedup_replicated,
            )
        })
        .collect::<Result<Vec<_>>>()?;

    let shard_embed = shard_embed_tokens && tp > 1;
    emit_replicated_phase(
        &mut writers,
        &store,
        &spec,
        ple_info.as_ref(),
        dflash.as_ref(),
        mtp_src.as_ref(),
        out_dir,
        shard_embed,
    )?;
    if store.has("model.visual.patch_embed.proj.weight")
        || store.has("visual.patch_embed.proj.weight")
    {
        let n_vis =
            crate::pack_vision::emit_vision_tensors_to_streaming_writers(&store, &mut writers)?;
        info!(
            vision_tensors = n_vis,
            "packed replicated vision tower into Qwen4 .1cw"
        );
    }
    for w in &mut writers {
        w.finish_replicated_phase()?;
    }
    if shard_embed {
        emit_sharded_fp16(
            &mut writers,
            &store,
            &format!("{}.embed_tokens.weight", spec.prefix),
            "embed_tokens.weight",
            0,
        )?;
    }
    emit_sharded_phase(
        &mut writers,
        &store,
        &spec,
        dflash.as_ref(),
        mtp_src.as_ref(),
        tp,
    )?;

    let stats: Vec<OnecwWriteStats> = std::thread::scope(|s| -> Result<Vec<OnecwWriteStats>> {
        let mut handles = Vec::with_capacity(writers.len());
        for w in writers {
            handles.push(s.spawn(move || w.finish()));
        }
        let mut out = Vec::with_capacity(handles.len());
        for h in handles {
            out.push(
                h.join()
                    .map_err(|_| anyhow::anyhow!("rank finalize thread panicked"))??,
            );
        }
        Ok(out)
    })?;
    copy_support_files_with_compat(model_dir, out_dir)?;

    let total_disk_bytes: u64 = stats.iter().map(|s| s.file_bytes).sum();
    let arena_bytes = stats.first().map_or(0, |s| s.arena_bytes);
    let replicated_bytes = stats.first().map_or(0, |s| s.replicated_bytes);
    let elapsed_s = t0.elapsed().as_secs_f64();
    let has_dflash2 = dflash.is_some();
    let has_dmtp = mtp_src.is_some();

    let meta_json = json!({
        "source_model": model_dir.display().to_string(),
        "source_format": "safetensors",
        "model_arch": spec.arch,
        "tp_size": tp,
        "pp_size": 1,
        "dedup_replicated": opts.dedup_replicated && tp > 1,
        "shard_embed_tokens": shard_embed,
        "has_ple": ple_info.is_some(),
        "has_dflash2": has_dflash2,
        "has_mtp": has_dmtp,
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
        tp_size: tp,
        pp_size: 1,
        total_disk_bytes,
        arena_bytes,
        replicated_bytes,
        elapsed_s,
        has_mtp: has_dmtp,
        has_dflash2,
    })
}

fn parse_qwen4_spec(model_dir: &Path, store: &RawSafetensorsStore, tp: usize) -> Result<Qwen4Spec> {
    let raw = fs::read_to_string(model_dir.join("config.json"))
        .with_context(|| format!("failed reading config.json in '{}'", model_dir.display()))?;
    let root: Value = serde_json::from_str(&raw)?;
    let text = root.get("text_config").unwrap_or(&root);

    let arch = root
        .get("architectures")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(Value::as_str)
        .unwrap_or("Qwen4MoeForConditionalGeneration")
        .to_string();
    let num_layers = req_u(text, "num_hidden_layers")?;
    let hidden_size = req_u(text, "hidden_size")?;
    let vocab_size = req_u(text, "vocab_size")?;
    let hc_count = opt_u(text, "hc_count").unwrap_or(4);
    let hc_lowrank = opt_u(text, "hc_lowrank").unwrap_or(256);
    let num_q_heads = req_u(text, "num_attention_heads")?;
    let num_kv_heads = req_u(text, "num_key_value_heads")?;
    let head_dim = opt_u(text, "head_dim").unwrap_or_else(|| hidden_size / num_q_heads.max(1));
    let lin_k_heads = opt_u(text, "linear_num_key_heads").unwrap_or(16);
    let lin_v_heads = opt_u(text, "linear_num_value_heads").unwrap_or(32);
    let lin_k_dim = opt_u(text, "linear_key_head_dim").unwrap_or(128);
    let lin_v_dim = opt_u(text, "linear_value_head_dim").unwrap_or(128);
    let num_experts = req_u(text, "num_experts")?;
    let moe_inter = req_u(text, "moe_intermediate_size")?;
    let shared_inter = opt_u(text, "shared_expert_intermediate_size").unwrap_or(0);
    let tie_word_embeddings = text
        .get("tie_word_embeddings")
        .or_else(|| root.get("tie_word_embeddings"))
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let layer_types: Vec<String> =
        if let Some(arr) = text.get("layer_types").and_then(Value::as_array) {
            arr.iter()
                .map(|v| {
                    let s = v.as_str().unwrap_or("full_attention");
                    if s == "qwen_sparse_attention" {
                        "full_attention".to_string()
                    } else {
                        s.to_string()
                    }
                })
                .collect()
        } else {
            let interval = opt_u(text, "full_attention_interval").unwrap_or(4).max(1);
            (0..num_layers)
                .map(|i| {
                    if (i + 1) % interval == 0 {
                        "full_attention".to_string()
                    } else {
                        "linear_attention".to_string()
                    }
                })
                .collect()
        };
    if layer_types.len() != num_layers {
        bail!(
            "layer_types len {} != num_hidden_layers {num_layers}",
            layer_types.len()
        );
    }
    if !vocab_size.is_multiple_of(tp) {
        bail!("Qwen4 vocab_size={vocab_size} is not divisible by tp={tp}");
    }
    if !num_q_heads.is_multiple_of(tp) {
        bail!("Qwen4 num_attention_heads={num_q_heads} is not divisible by tp={tp}");
    }
    if num_kv_heads == 0
        || (num_kv_heads >= tp && !num_kv_heads.is_multiple_of(tp))
        || (num_kv_heads < tp && !tp.is_multiple_of(num_kv_heads))
    {
        bail!("Qwen4 num_key_value_heads={num_kv_heads} is incompatible with tp={tp}");
    }
    if !moe_inter.is_multiple_of(tp) {
        bail!("Qwen4 moe_intermediate_size={moe_inter} is not divisible by tp={tp}");
    }
    if shared_inter > 0 && !shared_inter.is_multiple_of(tp) {
        bail!("Qwen4 shared_expert_intermediate_size={shared_inter} is not divisible by tp={tp}");
    }
    if layer_types
        .iter()
        .any(|t| t == "linear_attention" || t == "gdn")
        && (!lin_k_heads.is_multiple_of(tp) || !lin_v_heads.is_multiple_of(tp))
    {
        bail!(
            "Qwen4 GDN heads (linear_num_key_heads={lin_k_heads}, linear_num_value_heads={lin_v_heads}) are not divisible by tp={tp}"
        );
    }

    let prefix = detect_prefix(store);
    let use_hc = store.has(&format!("{prefix}.hyper_connection_mixer.hc_norm.weight"));
    // Infer `hc_count` and `hc_lowrank` from tensor shapes when present (e.g. Flash-Next H=2560, hc_lowrank=320)
    let (hc_count, hc_lowrank) = if use_hc {
        if let Some(dm) = store.meta(&format!(
            "{prefix}.hyper_connection_mixer.input_mix_weight_down.weight"
        )) && dm.shape.len() == 2
        {
            let lr = dm.shape[0].max(1);
            let hc = (dm.shape[1] / hidden_size.max(1)).max(1);
            (hc, lr)
        } else {
            (hc_count, hc_lowrank)
        }
    } else {
        (1, 1)
    };

    let ple_layer_idx = text
        .get("ple_layer_ids")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(Value::as_u64)
        .map(|lid| (lid as usize).saturating_sub(1))
        .filter(|&pli| {
            store.has(&format!(
                "{prefix}.layers.{pli}.ple.ple_embedding.ngram_embedding.shard_0.weight"
            ))
        });

    let eos_token_id = text
        .get("eos_token_id")
        .or_else(|| root.get("eos_token_id"))
        .and_then(|v| {
            v.as_i64()
                .or_else(|| v.as_array().and_then(|a| a.first()).and_then(Value::as_i64))
        })
        .unwrap_or(248044);

    Ok(Qwen4Spec {
        arch,
        prefix,
        num_layers,
        hidden_size,
        hc_count,
        hc_lowrank,
        num_q_heads,
        num_kv_heads,
        head_dim,
        lin_k_heads,
        lin_v_heads,
        lin_k_dim,
        lin_v_dim,
        num_experts,
        moe_inter,
        layer_types,
        ple_layer_idx,
        eos_token_id,
        ngram_size: opt_u(text, "ngram_size").unwrap_or(3) as i64,
        heads_per_ngram: opt_u(text, "heads_per_ngram").unwrap_or(8) as i64,
        ple_conv_kernel_size: opt_u(text, "ple_conv_kernel_size").unwrap_or(4) as i64,
        use_hc,
        tie_word_embeddings,
    })
}

fn detect_prefix(store: &RawSafetensorsStore) -> String {
    for (needle, pref) in [
        ("model.language_model.layers.", "model.language_model"),
        ("language_model.model.layers.", "language_model.model"),
        ("model.layers.", "model"),
    ] {
        if store.keys().iter().any(|k| k.starts_with(needle)) {
            return pref.to_string();
        }
    }
    "model".to_string()
}

pub(crate) fn emit_rep_fp16(
    writers: &mut [StreamingOnecwWriter],
    store: &RawSafetensorsStore,
    src_key: &str,
    canon: &str,
) -> Result<()> {
    let meta = store
        .meta(src_key)
        .ok_or_else(|| anyhow::anyhow!("missing replicated tensor '{src_key}'"))?;
    let (dtype, raw) = pack_qwen4_linear::read_tensor_fp16_if_fp8(store, src_key)?;
    let fp16 = parallel_bytes_to_fp16(dtype, &raw)?;
    let shape: Vec<i64> = meta.shape.iter().map(|&d| d as i64).collect();
    emit_rep_raw(writers, canon, &fp16, "fp16", shape)
}

pub(crate) fn emit_rep_raw(
    writers: &mut [StreamingOnecwWriter],
    canon: &str,
    bytes: &[u8],
    dtype: &str,
    shape: Vec<i64>,
) -> Result<()> {
    let nbytes = bytes.len() as u64;
    for w in writers.iter_mut() {
        let data = if w.omits_replicated_bytes() {
            None
        } else {
            Some(bytes)
        };
        w.add_tensor(
            canon,
            data,
            dtype,
            "row_major",
            shape.clone(),
            nbytes,
            true,
            1.0,
            false,
        )?;
    }
    Ok(())
}

struct PreparedRepTensor {
    canon: String,
    bytes: Vec<u8>,
    shape: Vec<i64>,
}

fn read_rep_fp16(
    store: &RawSafetensorsStore,
    src_key: &str,
    canon: String,
) -> Result<PreparedRepTensor> {
    let meta = store
        .meta(src_key)
        .ok_or_else(|| anyhow::anyhow!("missing replicated tensor '{src_key}'"))?;
    let (dtype, raw) = pack_qwen4_linear::read_tensor_fp16_if_fp8(store, src_key)?;
    let bytes = bytes_to_fp16_raw(dtype, &raw)?;
    let shape: Vec<i64> = meta.shape.iter().map(|&d| d as i64).collect();
    Ok(PreparedRepTensor {
        canon,
        bytes,
        shape,
    })
}

fn prepare_replicated_layer(
    store: &RawSafetensorsStore,
    spec: &Qwen4Spec,
    i: usize,
) -> Result<Vec<PreparedRepTensor>> {
    let lp = format!("{}.layers.{i}", spec.prefix);
    let mut out = Vec::with_capacity(14);
    if spec.use_hc {
        for hc in ["attn_hyper_connection", "mlp_hyper_connection"] {
            for sub in [
                "hc_norm.weight",
                "input_mix_weight_down.weight",
                "input_mix_weight_up.weight",
                "block_inject_weight.weight",
            ] {
                out.push(read_rep_fp16(
                    store,
                    &format!("{lp}.{hc}.{sub}"),
                    format!("layers.{i}.{hc}.{sub}"),
                )?);
            }
        }
    } else {
        out.push(read_rep_fp16(
            store,
            &format!("{lp}.input_layernorm.weight"),
            format!("layers.{i}.input_layernorm.weight"),
        )?);
        out.push(read_rep_fp16(
            store,
            &format!("{lp}.post_attention_layernorm.weight"),
            format!("layers.{i}.post_attention_layernorm.weight"),
        )?);
    }

    if matches!(spec.layer_types[i].as_str(), "linear_attention" | "gdn") {
        out.push(read_rep_fp16(
            store,
            &format!("{lp}.linear_attn.norm.weight"),
            format!("layers.{i}.linear_attn.norm.weight"),
        )?);
    } else {
        for n in ["q_norm.weight", "k_norm.weight"] {
            let k = format!("{lp}.self_attn.{n}");
            if store.has(&k) {
                out.push(read_rep_fp16(
                    store,
                    &k,
                    format!("layers.{i}.self_attn.{n}"),
                )?);
            }
        }
        if store.has(&format!("{lp}.self_attn.indexer.index_qk_proj.weight")) {
            for sub in [
                "index_qk_proj.weight",
                "q_layernorm.weight",
                "k_layernorm.weight",
            ] {
                out.push(read_rep_fp16(
                    store,
                    &format!("{lp}.self_attn.indexer.{sub}"),
                    format!("layers.{i}.self_attn.indexer.{sub}"),
                )?);
            }
        }
    }
    let gate_k = format!("{lp}.mlp.gate.weight");
    if store.has(&gate_k) {
        out.push(read_rep_fp16(
            store,
            &gate_k,
            format!("layers.{i}.mlp.gate.weight"),
        )?);
    }
    let sg = format!("{lp}.mlp.shared_expert_gate.weight");
    if store.has(&sg) {
        out.push(read_rep_fp16(
            store,
            &sg,
            format!("layers.{i}.mlp.shared_expert_gate.weight"),
        )?);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn emit_replicated_phase(
    writers: &mut [StreamingOnecwWriter],
    store: &RawSafetensorsStore,
    spec: &Qwen4Spec,
    ple_info: Option<&(PathBuf, usize, usize)>,
    dflash: Option<&(RawSafetensorsStore, Value)>,
    mtp_src: Option<&MtpPackSource>,
    out_dir: &Path,
    shard_embed: bool,
) -> Result<()> {
    let p = &spec.prefix;
    if !shard_embed {
        emit_rep_fp16(
            writers,
            store,
            &format!("{p}.embed_tokens.weight"),
            "embed_tokens.weight",
        )?;
    }

    if spec.use_hc {
        for sub in [
            "hc_norm.weight",
            "input_mix_weight_down.weight",
            "input_mix_weight_up.weight",
        ] {
            emit_rep_fp16(
                writers,
                store,
                &format!("{p}.hyper_connection_mixer.{sub}"),
                &format!("hyper_connection_mixer.{sub}"),
            )?;
        }
    } else {
        emit_rep_fp16(writers, store, &format!("{p}.norm.weight"), "norm.weight")?;
    }

    run_ordered_pipeline(
        spec.num_layers,
        4,
        packer_threads().min(4),
        |i| prepare_replicated_layer(store, spec, i),
        |_i, tensors| {
            for t in tensors {
                emit_rep_raw(writers, &t.canon, &t.bytes, "fp16", t.shape)?;
            }
            Ok(())
        },
    )?;

    if let (Some(pli), Some((bin_path, total_rows, row_dim))) = (spec.ple_layer_idx, ple_info) {
        emit_ple_replicated(
            writers,
            store,
            spec,
            pli,
            PleTableInfo {
                bin_path,
                total_rows: *total_rows,
                row_dim: *row_dim,
            },
            out_dir,
        )?;
    }
    if let Some((df_store, df_cfg)) = dflash {
        emit_dflash2_replicated(writers, df_store, df_cfg)?;
    }
    if let Some(mtp) = mtp_src {
        emit_mtp_replicated(writers, mtp)?;
    }
    Ok(())
}

pub(crate) fn req_u(v: &Value, key: &str) -> Result<usize> {
    opt_u(v, key).ok_or_else(|| anyhow::anyhow!("config.json missing integer '{key}'"))
}

pub(crate) fn opt_u(v: &Value, key: &str) -> Option<usize> {
    v.get(key).and_then(Value::as_u64).map(|x| x as usize)
}

#[cfg(test)]
#[path = "pack_qwen4_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "pack_qwen4_extra_tests.rs"]
mod extra_tests;

#[cfg(test)]
#[path = "pack_qwen4_sharded_tests.rs"]
mod sharded_embed_tests;
