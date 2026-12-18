// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Pure-Rust parallel streaming `.1cw` v1 packer for Mistral 5 (NemoChonk):
// MXFP4/NVFP4 LatentMoE (512E), 32L GDP linear attention, 8L DSA sparse attention, 4L Dense FFN,
// 3-stream Wide Residual, 1L depth=3 built-in MTP, optional DFlash2, and params.json normalization.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use tracing::info;

use crate::auto_pack::PackSummary;
use crate::pack_dsv41_layers::{
    PreparedRepEntry, emit_rep_bytes, emit_rep_fp16, emit_rep_fp32, finalize_and_verify,
    write_sharded_entries_parallel,
};
pub use crate::pack_mistral5_layers::shard_gdp_householder_rows;
use crate::pack_mistral5_layers::{
    emit_mistral5_sharded_layer, prepare_mistral5_rep_layer, prepare_rep_linear_fp16,
    prepare_sharded_linear_fp16,
};
use crate::pack_mistral5_moe::{detect_params_quant_tag, set_quant_config};
use crate::pack_qwen4_aux::{
    emit_dflash2_replicated, emit_dflash2_sharded, packer_threads, run_ordered_pipeline,
};
use crate::st_reader::{RawSafetensorsStore, RawStDtype};
use crate::stream_writer::{StreamingOnecwWriter, copy_support_files_with_compat};

/// Options for packing a Mistral 5 (`NemoChonk`) Safetensors checkpoint into `.1cw`.
#[derive(Debug, Clone)]
pub struct Mistral5PackOptions {
    pub tp_size: usize,
    pub dflash2_dir: Option<PathBuf>,
    pub dedup_replicated: bool,
    pub shard_embed_tokens: bool,
    pub skip_embedded_mtp: bool,
    pub gdp_heads_major: bool,
    pub checksum: bool,
    pub skip_verify: bool,
}

impl Default for Mistral5PackOptions {
    fn default() -> Self {
        Self {
            tp_size: 4,
            dflash2_dir: None,
            dedup_replicated: true,
            shard_embed_tokens: false,
            skip_embedded_mtp: false,
            gdp_heads_major: true,
            checksum: false,
            skip_verify: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mistral5ExpertQuant {
    None,
    Mxfp4,
    Nvfp4,
}

impl Mistral5ExpertQuant {
    const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Mxfp4 => "mxfp4",
            Self::Nvfp4 => "nvfp4",
        }
    }
}

pub(crate) struct Mistral5Spec {
    pub(crate) arch: String,
    pub(crate) hidden_size: usize,
    pub(crate) num_layers: usize,
    pub(crate) num_heads: usize,
    pub(crate) tie_word_embeddings: bool,
    pub(crate) linear_num_key_heads: usize,
    pub(crate) linear_num_value_heads: usize,
    pub(crate) linear_key_head_dim: usize,
    pub(crate) linear_value_head_dim: usize,
    pub(crate) gdp_householder_rank: usize,
    pub(crate) num_experts: usize,
    pub(crate) normalized_config: Option<Value>,
}

pub(crate) const LAYER_NORM_KEYS: &[&str] = &[
    "attention_norm.weight",
    "ffn_norm.weight",
    "shortcut_moe_pre_norm.weight",
];

pub(crate) fn detect_moe_prefix(store: &RawSafetensorsStore, lp: &str) -> Option<String> {
    ["", ".ffn", ".feed_forward", ".mlp"]
        .into_iter()
        .map(|sub| format!("{lp}{sub}"))
        .find(|p| {
            store.has(&format!("{p}.experts.0.w1.weight"))
                || store.has(&format!("{p}.experts.0.w1.weight_packed"))
                || store.has(&format!("{p}.gate.weight"))
        })
}

pub(crate) fn detect_expert_quant_in_layer(
    store: &RawSafetensorsStore,
    moe_src: &str,
) -> Mistral5ExpertQuant {
    let ep0 = format!("{moe_src}.experts.0");
    if !store.has(&format!("{ep0}.w1.weight")) && !store.has(&format!("{ep0}.w1.weight_packed")) {
        return Mistral5ExpertQuant::None;
    }
    let is_nv = store.has(&format!("{ep0}.w1.weight_scale_2"))
        || store.has(&format!("{ep0}.w1.weight_global_scale"))
        || store
            .meta(&format!("{ep0}.w1.weight_scale"))
            .or_else(|| store.meta(&format!("{ep0}.w1.scale")))
            .is_some_and(|m| m.dtype == RawStDtype::Fp8E4m3);
    if is_nv {
        Mistral5ExpertQuant::Nvfp4
    } else {
        Mistral5ExpertQuant::Mxfp4
    }
}

pub(crate) fn layer_has_any_weights(store: &RawSafetensorsStore, lp: &str) -> bool {
    store.has(&format!("{lp}.attention.w_beta.weight"))
        || store.has(&format!("{lp}.attention.indexer.wk.weight"))
        || store.has(&format!("{lp}.attention.wq.weight"))
        || store.has(&format!("{lp}.ffn.ffn.w1.weight"))
        || store.has(&format!("{lp}.ffn.w1.weight"))
        || detect_moe_prefix(store, lp).is_some()
        || LAYER_NORM_KEYS
            .iter()
            .any(|k| store.has(&format!("{lp}.{k}")))
}

/// Returns `true` if `root` is a Mistral 5 (`NemoChonk`) `params.json` object.
pub(crate) fn is_mistral5_params_json(root: &Value) -> bool {
    if opt_u(root, "dim").is_none_or(|d| d == 0) || opt_u(root, "n_layers").is_none_or(|n| n == 0) {
        return false;
    }
    root.get("hybrid_layer_pattern")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.is_empty())
        || root.get("gdp").is_some_and(Value::is_object)
        || root.get("dsa").is_some_and(Value::is_object)
        || root
            .get("residual")
            .and_then(|r| r.get("wide_residual"))
            .is_some_and(Value::is_object)
        || root.get("converted").is_some_and(|c| {
            get_b(c, "PackMxfp4RoutedExperts", false) || get_b(c, "PackNvfp4RoutedExperts", false)
        })
        || root.get("moe").is_some_and(|m| {
            m.get("expert_latent_dim").is_some() || m.get("shortcut_moe_pos1").is_some()
        })
}

/// Packs an official Mistral 5 (`NemoChonk`) `params.json` or normalized `config.json` Safetensors
/// checkpoint into TP1/TP2/TP4/TP8 `.1cw` v1 files.
pub fn pack_mistral5_to_onecw(
    model_dir: &Path,
    out_dir: &Path,
    opts: &Mistral5PackOptions,
) -> Result<PackSummary> {
    let t0 = Instant::now();
    let tp = opts.tp_size;
    if !matches!(tp, 1 | 2 | 4 | 8) {
        bail!("Mistral 5 packer supports tp_size in {{1, 2, 4, 8}} (got {tp})");
    }
    fs::create_dir_all(out_dir)
        .with_context(|| format!("failed to create '{}'", out_dir.display()))?;

    let store = RawSafetensorsStore::open(model_dir)?;
    let mut spec = parse_mistral5_spec(model_dir, &store, tp)?;
    let expert_quant = detect_store_expert_quant(&store, spec.num_layers);
    if let Some(ref mut cfg) = spec.normalized_config {
        match expert_quant {
            Mistral5ExpertQuant::Nvfp4 => set_quant_config(cfg, "nvfp4"),
            Mistral5ExpertQuant::Mxfp4 => set_quant_config(cfg, "mxfp4"),
            Mistral5ExpertQuant::None => {}
        }
    }

    let dflash = load_optional_dflash2(opts.dflash2_dir.as_deref(), spec.hidden_size)?;
    let (mtp_pref, mtp_layers) = detect_mtp_layers(&store);
    let has_embedded_mtp = store
        .resolve_key(&["mtp_linear.weight", "mtp.eh_proj.weight"])
        .is_some()
        || mtp_layers > 0;
    let pack_embedded_mtp = !opts.skip_embedded_mtp && dflash.is_none() && has_embedded_mtp;

    let skipped_vision = count_skipped_vision_tensors(&store);
    if skipped_vision > 0 {
        info!(
            skipped_vision_tensors = skipped_vision,
            "skipping Mistral 5 vision encoder tensors (wired in Stage 3)"
        );
    }

    let req = |cands: &[&str], lbl: &str| {
        store
            .resolve_key(cands)
            .ok_or_else(|| anyhow::anyhow!("missing {lbl} in Mistral 5"))
    };
    let embed_key = req(
        &[
            "tok_embeddings.weight",
            "model.embed_tokens.weight",
            "embed_tokens.weight",
        ],
        "tok_embeddings.weight",
    )?;
    let shard_embed = opts.shard_embed_tokens && tp > 1;
    let bad_emb = store
        .meta(&embed_key)
        .and_then(|m| m.shape.first().copied())
        .is_none_or(|rows| !rows.is_multiple_of(tp));
    if shard_embed && bad_emb {
        bail!("Mistral 5 '{embed_key}' vocab rows not divisible by tp={tp}");
    }
    let norm_key = req(&["norm.weight", "model.norm.weight"], "final norm.weight")?;
    let lm_head_key = store.resolve_key(&["output.weight", "lm_head.weight"]);
    if lm_head_key.is_none() && !spec.tie_word_embeddings {
        bail!("missing output.weight / lm_head.weight and tie_word_embeddings=false");
    }
    let shard_lm_head = lm_head_key.as_deref().is_some_and(|k| {
        store
            .meta(k)
            .is_some_and(|m| m.shape.len() == 2 && m.shape[0].is_multiple_of(tp))
    });

    info!(
        model = %model_dir.display(), arch = %spec.arch, tp, layers = spec.num_layers,
        experts = spec.num_experts, expert_quant = expert_quant.as_str(), pack_embedded_mtp,
        mtp_layers, has_dflash2 = dflash.is_some(), shard_embed,
        dedup_replicated = opts.dedup_replicated && tp > 1, workers = packer_threads(),
        "packing Mistral 5 (NemoChonk) to .1cw in parallel pure Rust"
    );

    let mut writers: Vec<StreamingOnecwWriter> = (0..tp)
        .map(|r| {
            let p = out_dir.join(format!("rank{r}.1cw"));
            StreamingOnecwWriter::create(
                p,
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

    // Phase 1: Replicated tensors (globals + ordered layer pipeline + optional MTP/DFlash2).
    if !shard_embed {
        emit_rep_fp16(
            &mut writers,
            &store,
            &embed_key,
            "embed_tokens.weight",
            opts.checksum,
        )?;
        store.release_shard(&embed_key);
    }
    emit_rep_fp16(
        &mut writers,
        &store,
        &norm_key,
        "norm.weight",
        opts.checksum,
    )?;
    let wr = "wide_residual_readout.read_logit";
    if store.has(wr) {
        emit_rep_fp32(&mut writers, &store, wr, wr, opts.checksum)?;
    }
    if let Some(ref hk) = lm_head_key
        && !shard_lm_head
    {
        emit_rep_fp16(&mut writers, &store, hk, "lm_head.weight", opts.checksum)?;
        store.release_shard(hk);
    }

    run_ordered_pipeline(
        spec.num_layers,
        4,
        packer_threads().min(4),
        |i| {
            let lp = format!("layers.{i}");
            prepare_mistral5_rep_layer(&store, &lp, &lp)
        },
        |_i, entries| emit_rep_entries(&mut writers, entries, opts.checksum),
    )?;

    if pack_embedded_mtp {
        emit_embedded_mtp_replicated(&mut writers, &store, mtp_pref, mtp_layers, opts.checksum)?;
    }
    if let Some((ref df_store, ref df_cfg)) = dflash {
        emit_dflash2_replicated(&mut writers, df_store, df_cfg)?;
    }
    for w in &mut writers {
        w.finish_replicated_phase()?;
    }

    // Phase 2: TP-sharded tensors (optional embed + layers + optional MTP/DFlash2 + lm_head).
    if shard_embed {
        emit_sharded_vocab(
            &mut writers,
            &store,
            &embed_key,
            "embed_tokens",
            opts.checksum,
        )?;
    }
    for i in 0..spec.num_layers {
        let lp = format!("layers.{i}");
        let _ = emit_mistral5_sharded_layer(&mut writers, &store, &lp, &lp, &spec, opts)?;
    }
    if pack_embedded_mtp {
        for m in 0..mtp_layers {
            let (s_lp, d_lp) = (format!("{mtp_pref}.{m}"), format!("mtp.layers.{m}"));
            let _ = emit_mistral5_sharded_layer(&mut writers, &store, &s_lp, &d_lp, &spec, opts)?;
        }
    }
    if let Some((ref df_store, ref df_cfg)) = dflash {
        emit_dflash2_sharded(&mut writers, df_store, df_cfg)?;
    }
    if let Some(ref hk) = lm_head_key
        && shard_lm_head
    {
        emit_sharded_vocab(&mut writers, &store, hk, "lm_head", opts.checksum)?;
    }

    let stats = finalize_and_verify(writers, opts.skip_verify)?;
    let copied = copy_support_files_with_compat(model_dir, out_dir)?;
    if let Some(ref norm_cfg) = spec.normalized_config {
        fs::write(
            out_dir.join("config.json"),
            serde_json::to_vec_pretty(norm_cfg)?,
        )?;
    }

    let total_disk_bytes: u64 = stats.iter().map(|s| s.file_bytes).sum();
    let arena_bytes = stats.first().map_or(0, |s| s.arena_bytes);
    let replicated_bytes = stats.first().map_or(0, |s| s.replicated_bytes);
    let elapsed_s = t0.elapsed().as_secs_f64();
    let has_dflash2 = dflash.is_some();

    let meta_json = json!({
        "source_model": model_dir.display().to_string(), "source_format": "safetensors",
        "model_arch": spec.arch, "tp_size": tp, "pp_size": 1,
        "dedup_replicated": opts.dedup_replicated && tp > 1,
        "shard_embed_tokens": shard_embed, "lm_head_sharded": shard_lm_head && tp > 1,
        "expert_quant": expert_quant.as_str(), "has_mtp": pack_embedded_mtp,
        "has_dflash2": has_dflash2, "skipped_vision_tensors": skipped_vision,
        "copied_files": copied, "total_disk_bytes": total_disk_bytes,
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
        has_mtp: pack_embedded_mtp,
        has_dflash2,
    })
}

fn emit_rep_entries(
    writers: &mut [StreamingOnecwWriter],
    entries: Vec<PreparedRepEntry>,
    checksum: bool,
) -> Result<()> {
    for e in entries {
        emit_rep_bytes(
            writers, &e.name, &e.bytes, e.dtype, e.layout, e.shape, checksum,
        )?;
    }
    Ok(())
}

fn emit_sharded_vocab(
    writers: &mut [StreamingOnecwWriter],
    store: &RawSafetensorsStore,
    src_key: &str,
    dst_prefix: &str,
    checksum: bool,
) -> Result<()> {
    let pref = src_key.strip_suffix(".weight").unwrap_or(src_key);
    let entries =
        prepare_sharded_linear_fp16(store, pref, dst_prefix, 0, writers.len(), packer_threads())?;
    write_sharded_entries_parallel(writers, &entries, checksum)?;
    store.release_shard(src_key);
    Ok(())
}

fn emit_embedded_mtp_replicated(
    writers: &mut [StreamingOnecwWriter],
    store: &RawSafetensorsStore,
    mtp_pref: &str,
    mtp_layers: usize,
    checksum: bool,
) -> Result<()> {
    for (cands, canon) in [
        (
            &["mtp_norm_h.weight", "mtp.norm_h.weight"][..],
            "mtp.norm_h.weight",
        ),
        (
            &["mtp_norm_e.weight", "mtp.norm_e.weight"][..],
            "mtp.norm_e.weight",
        ),
        (
            &["mtp_norm.weight", "mtp.norm.weight"][..],
            "mtp.norm.weight",
        ),
    ] {
        if let Some(k) = store.resolve_key(cands) {
            emit_rep_fp16(writers, store, &k, canon, checksum)?;
        }
    }
    if let Some(eh_k) = store.resolve_key(&["mtp_linear.weight", "mtp.eh_proj.weight"]) {
        let pref = eh_k.strip_suffix(".weight").unwrap_or(&eh_k);
        emit_rep_entries(
            writers,
            prepare_rep_linear_fp16(store, pref, "mtp.eh_proj")?,
            checksum,
        )?;
    }
    let wr = [
        "mtp_wide_residual_readout.read_logit",
        "mtp.wide_residual_readout.read_logit",
    ];
    if let Some(wr_k) = store.resolve_key(&wr) {
        emit_rep_fp32(
            writers,
            store,
            &wr_k,
            "mtp.wide_residual_readout.read_logit",
            checksum,
        )?;
    }
    for m in 0..mtp_layers {
        let (slp, dlp) = (format!("{mtp_pref}.{m}"), format!("mtp.layers.{m}"));
        emit_rep_entries(
            writers,
            prepare_mistral5_rep_layer(store, &slp, &dlp)?,
            checksum,
        )?;
    }
    Ok(())
}

fn read_json(path: &Path) -> Result<Value> {
    let raw =
        fs::read_to_string(path).with_context(|| format!("failed to read '{}'", path.display()))?;
    serde_json::from_str(&raw).with_context(|| format!("failed to parse '{}'", path.display()))
}

fn load_optional_dflash2(
    df_dir: Option<&Path>,
    target_hidden: usize,
) -> Result<Option<(RawSafetensorsStore, Value)>> {
    let Some(dir) = df_dir else {
        return Ok(None);
    };
    let cfg = read_json(&dir.join("config.json"))?;
    if let Some(df_h) = opt_u(cfg.get("text_config").unwrap_or(&cfg), "hidden_size")
        && df_h != target_hidden
    {
        bail!("DFlash2 hidden_size={df_h} does not match Mistral 5 hidden_size={target_hidden}");
    }
    Ok(Some((RawSafetensorsStore::open(dir)?, cfg)))
}

fn detect_mtp_layers(store: &RawSafetensorsStore) -> (&'static str, usize) {
    ["mtp_layers", "mtp.layers"]
        .into_iter()
        .find_map(|pref| {
            let n = (0usize..)
                .take_while(|i| layer_has_any_weights(store, &format!("{pref}.{i}")))
                .count();
            (n > 0).then_some((pref, n))
        })
        .unwrap_or(("mtp_layers", 0))
}

fn count_skipped_vision_tensors(store: &RawSafetensorsStore) -> usize {
    const P: &[&str] = &[
        "vision_encoder.",
        "patch_merger.",
        "pre_mm_projector_norm.",
        "vision_language_adapter.",
    ];
    store
        .keys()
        .iter()
        .filter(|k| P.iter().any(|p| k.starts_with(p)))
        .count()
}

fn detect_store_expert_quant(
    store: &RawSafetensorsStore,
    num_layers: usize,
) -> Mistral5ExpertQuant {
    let extras = ["mtp_layers.0".to_string(), "mtp.layers.0".to_string()];
    (0..num_layers)
        .map(|i| format!("layers.{i}"))
        .chain(extras)
        .filter_map(|lp| detect_moe_prefix(store, &lp))
        .map(|mp| detect_expert_quant_in_layer(store, &mp))
        .find(|&q| q != Mistral5ExpertQuant::None)
        .unwrap_or(Mistral5ExpertQuant::None)
}

fn parse_mistral5_spec(
    model_dir: &Path,
    store: &RawSafetensorsStore,
    tp: usize,
) -> Result<Mistral5Spec> {
    let (cfg_path, params_path) = (model_dir.join("config.json"), model_dir.join("params.json"));
    let spec = if cfg_path.is_file() {
        parse_from_normalized_config(&read_json(&cfg_path)?)?
    } else if params_path.is_file() {
        parse_from_params_json(&read_json(&params_path)?)?
    } else {
        bail!(
            "Mistral 5 dir '{}' missing params.json and config.json",
            model_dir.display()
        );
    };
    let has_gdp =
        (0..spec.num_layers).any(|i| store.has(&format!("layers.{i}.attention.w_beta.weight")));
    let (kh, vh) = (spec.linear_num_key_heads, spec.linear_num_value_heads);
    if has_gdp && (!kh.is_multiple_of(tp) || !vh.is_multiple_of(tp)) {
        bail!("Mistral 5 GDP heads (k={kh}, v={vh}) not divisible by tp={tp}");
    }
    let has_dsa = (0..spec.num_layers).any(|i| {
        !store.has(&format!("layers.{i}.attention.w_beta.weight"))
            && store.has(&format!("layers.{i}.attention.wq.weight"))
    });
    if has_dsa && !spec.num_heads.is_multiple_of(tp) {
        bail!(
            "Mistral 5 num_attention_heads={} not divisible by tp={tp}",
            spec.num_heads
        );
    }
    Ok(spec)
}

pub(crate) fn parse_from_params_json(root: &Value) -> Result<Mistral5Spec> {
    let (h, n_layers, n_heads) = (
        opt_u(root, "dim").unwrap_or(0),
        opt_u(root, "n_layers").unwrap_or(0),
        opt_u(root, "n_heads").unwrap_or(0),
    );
    if h == 0 || n_layers == 0 || n_heads == 0 {
        bail!("Mistral params.json requires dim ({h}), n_layers ({n_layers}), n_heads ({n_heads})");
    }
    let inter = opt_u(root, "hidden_dim").unwrap_or(h * 4);
    let vocab = opt_u(root, "vocab_size").unwrap_or(262_144);
    let unpad = opt_u(root, "unpadded_vocab_size").unwrap_or(vocab);
    let n_kv = opt_u(root, "n_kv_heads").unwrap_or(1).max(1);
    let head_dim = opt_u(root, "head_dim").unwrap_or_else(|| h.checked_div(n_heads).unwrap_or(256));
    let (dsa, gdp, moe, mtp) = (
        root.get("dsa"),
        root.get("gdp"),
        root.get("moe"),
        root.get("mtp"),
    );
    let wide = root.get("residual").and_then(|r| r.get("wide_residual"));
    let ret = wide.and_then(|w| w.get("retention"));
    let u = |o: Option<&Value>, k: &str, d: usize| o.map_or(0, |v| opt_u(v, k).unwrap_or(d));
    let is_nope = is_nope_val(root.get("nope"))
        || dsa.is_some_and(|d| {
            get_b(d, "match_nope", false) && opt_u(d, "rope_head_dim").unwrap_or(0) == 0
        });
    let partial_rotary = if is_nope {
        0.0
    } else {
        opt_f(root, "partial_rotary_factor").unwrap_or(1.0)
    };
    let moe_inter = u(moe, "expert_hidden_dim", 4096);
    let shared_inter = moe
        .and_then(|m| {
            opt_u(m, "shared_expert_intermediate_size")
                .or_else(|| opt_u(m, "shared_expert_hidden_dim"))
        })
        .unwrap_or_else(|| u(moe, "num_shared_experts", 0).saturating_mul(moe_inter));
    let norm_topk = moe
        .and_then(|m| m.get("renorm_strategy").and_then(Value::as_str))
        .is_none_or(|s| {
            let up = s.to_ascii_uppercase();
            up.contains("NORMALIZED") || up.contains("SOFTMAX")
        });
    let has_vis = root.get("vision_encoder").is_some_and(|v| !v.is_null());
    let arch = if has_vis {
        "Mistral5ForConditionalGeneration"
    } else {
        "Mistral5ForCausalLM"
    }
    .to_string();
    let pat = root
        .get("hybrid_layer_pattern")
        .and_then(Value::as_str)
        .unwrap_or("");
    let (lin_kh, lin_vh) = (u(gdp, "n_qk_heads", 24), u(gdp, "n_v_heads", 24));
    let (lin_kd, lin_vd) = (u(gdp, "qk_head_dim", 128), u(gdp, "v_head_dim", 64));
    let (gdp_r, num_experts) = (u(gdp, "num_householder", 3), u(moe, "num_experts", 0));
    let tied = get_b(root, "tied_embeddings", false);
    let tok = |k: &str, d: i64| {
        root.get(k)
            .filter(|v| !v.is_null())
            .cloned()
            .unwrap_or_else(|| json!(d))
    };

    let mut cfg = json!({
        "architectures": [&arch],
        "model_type": "mistral5",
        "vocab_size": vocab,
        "unpadded_vocab_size": unpad,
        "hidden_size": h,
        "intermediate_size": inter,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv,
        "head_dim": head_dim,
        "rms_norm_eps": opt_f(root, "norm_eps").unwrap_or(1e-5),
        "max_position_embeddings": opt_u(root, "max_position_embeddings").unwrap_or(1_048_576),
        "tie_word_embeddings": tied,
        "rope_theta": opt_f(root, "rope_theta").unwrap_or(10_000.0),
        "partial_rotary_factor": partial_rotary,
        "hybrid_layer_pattern": pat,
        "linear_num_key_heads": lin_kh,
        "linear_num_value_heads": lin_vh,
        "linear_key_head_dim": lin_kd,
        "linear_value_head_dim": lin_vd,
        "linear_conv_kernel_dim": u(gdp, "conv_kernel_size", 4),
        "gdp_householder_rank": gdp_r,
    });
    let extra = json!({
        "num_experts": num_experts,
        "num_experts_per_tok": u(moe, "num_experts_per_tok", 10),
        "moe_intermediate_size": u(moe, "expert_hidden_dim", 4096),
        "shared_expert_intermediate_size": shared_inter,
        "moe_latent_dim": u(moe, "expert_latent_dim", 0),
        "moe_routed_scale": moe.and_then(|m| opt_f(m, "routed_scale")).unwrap_or(1.0),
        "moe_act_tanh_clamp": opt_f(root, "squared_relu_tanh_clamp_scale").unwrap_or(0.0),
        "shortcut_moe_pos1": moe.is_some_and(|m| get_b(m, "shortcut_moe_pos1", false)),
        "norm_topk_prob": norm_topk,
        "wide_residual_streams": u(wide, "num_residuals", 0),
        "wide_residual_max_forget": ret.and_then(|r| opt_f(r, "max_forget")).unwrap_or(0.0),
        "mtp_num_hidden_layers": u(mtp, "n_layers", 0),
        "mtp_depth": u(mtp, "depth", 0),
        "dsa_topk": u(dsa, "topk", 0),
        "dsa_num_heads": u(dsa, "n_heads", 0),
        "dsa_head_dim": u(dsa, "head_dim", 0),
        "dsa_norm_eps": dsa.and_then(|d| opt_f(d, "norm_eps")).unwrap_or(0.0),
        "dcp_enabled": get_b(root, "dcp_enabled", true),
        "bos_token_id": tok("bos_token_id", 1),
        "eos_token_id": tok("eos_token_id", 2),
    });
    if let (Some(dst), Some(src)) = (cfg.as_object_mut(), extra.as_object()) {
        for (k, v) in src {
            dst.insert(k.clone(), v.clone());
        }
    }
    set_quant_config(&mut cfg, detect_params_quant_tag(root));
    if pat.is_empty()
        && let Some(obj) = cfg.as_object_mut()
    {
        let kind = if dsa.is_some() {
            "qsa_attention"
        } else {
            "full_attention"
        };
        obj.insert("layer_types".into(), json!(vec![kind; n_layers]));
    }
    Ok(Mistral5Spec {
        arch,
        hidden_size: h,
        num_layers: n_layers,
        num_heads: n_heads,
        tie_word_embeddings: tied,
        linear_num_key_heads: lin_kh,
        linear_num_value_heads: lin_vh,
        linear_key_head_dim: lin_kd,
        linear_value_head_dim: lin_vd,
        gdp_householder_rank: gdp_r,
        num_experts,
        normalized_config: Some(cfg),
    })
}

fn parse_from_normalized_config(root: &Value) -> Result<Mistral5Spec> {
    let text = root.get("text_config").unwrap_or(root);
    let sub = |k: &str| text.get(k).or_else(|| root.get(k));
    let arch = root
        .get("architectures")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(Value::as_str)
        .unwrap_or("Mistral5ForConditionalGeneration")
        .to_string();
    let (h, n_layers, n_heads) = (
        opt_u(text, "hidden_size").unwrap_or(0),
        opt_u(text, "num_hidden_layers").unwrap_or(0),
        opt_u(text, "num_attention_heads").unwrap_or(0),
    );
    if h == 0 || n_layers == 0 || n_heads == 0 {
        bail!("Mistral 5 config needs hidden_size ({h}), layers ({n_layers}), heads ({n_heads})");
    }
    let u_in = |k: &str, d: usize| sub(k).and_then(Value::as_u64).map_or(d, |x| x as usize);
    Ok(Mistral5Spec {
        arch,
        hidden_size: h,
        num_layers: n_layers,
        num_heads: n_heads,
        tie_word_embeddings: sub("tie_word_embeddings")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        linear_num_key_heads: u_in("linear_num_key_heads", 24),
        linear_num_value_heads: u_in("linear_num_value_heads", 24),
        linear_key_head_dim: u_in("linear_key_head_dim", 128),
        linear_value_head_dim: u_in("linear_value_head_dim", 64),
        gdp_householder_rank: u_in("gdp_householder_rank", 3),
        num_experts: u_in("num_experts", 0),
        normalized_config: None,
    })
}

fn is_nope_val(v: Option<&Value>) -> bool {
    v.is_some_and(|x| x.as_bool() == Some(true) || x.as_str() == Some("nope"))
}
fn get_b(v: &Value, k: &str, d: bool) -> bool {
    v.get(k).and_then(Value::as_bool).unwrap_or(d)
}
fn opt_u(v: &Value, k: &str) -> Option<usize> {
    v.get(k).and_then(Value::as_u64).map(|x| x as usize)
}
fn opt_f(v: &Value, k: &str) -> Option<f64> {
    v.get(k).and_then(Value::as_f64)
}

#[cfg(test)]
#[path = "pack_mistral5_tests.rs"]
mod tests;
