// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Pure-Rust streaming `.1cw` packer for Inkling-2 & Inkling-2-Mini (0 unsafe).
//
// Supports `Inkling2ForConditionalGeneration` / `Inkling2LoopForConditionalGeneration`:
//   - Relative-Bias Attention (`wq_du`/`wr_du`/`gate_attn`/`attn_sink_proj`/`wk_dv`/`wv_dv`/`wo_ud`,
//     `q_scale`/`r_scale`/`rel_logits_proj`, TP-sharded `k_sconv`/`v_sconv`, replicated `attn_sconv`/`mlp_sconv`)
//   - 8-block AttnRes queries (`attn_queries`/`mlp_queries`/`output_query`), logit softcap 30.0
//   - 384-choose-8 MoE: NVFP4 (gate/up de-interleave + `amax/denom`), MXFP8 (`e4m3 * 2^(e8m0-127)` -> FP16), Dense
//   - Multimodal Vision (`model.visual.*`) & DSpark-7 + Markov head (`mtp.safetensors` / `--dspark-dir`)

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use tracing::info;

use crate::auto_pack::PackSummary;
use crate::onecw_writer::OnecwWriteStats;
use crate::pack_vision::emit_vision_tensors_to_streaming_writers;
use crate::st_reader::RawSafetensorsStore;
use crate::stream_writer::{
    StreamingOnecwWriter, bytes_to_f32_raw, bytes_to_fp16_raw, copy_support_files_with_compat,
};

#[path = "pack_inkling2_layers.rs"]
mod layers;

const INKLING2_META_MAGIC: f32 = 202602.0;
const DSPARK_META_MAGIC: f32 = 202607.0;

/// Options for packing an Inkling-2 / Inkling-2-Mini Safetensors checkpoint into `.1cw`.
#[derive(Debug, Clone)]
pub struct Inkling2PackOptions {
    pub tp_size: usize,
    pub dspark_dir: Option<PathBuf>,
    pub dedup_replicated: bool,
}

impl Default for Inkling2PackOptions {
    fn default() -> Self {
        Self {
            tp_size: 4,
            dspark_dir: None,
            dedup_replicated: true,
        }
    }
}

struct Inkling2Spec {
    arch: String,
    prefix: String,
    num_layers: usize,
    hidden_size: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    sliding_window: usize,
    num_experts: usize,
    tie_word_embeddings: bool,
    loop_core_start: usize,
    loop_core_end: usize,
    loop_num_passes: usize,
    loop_gate_rank: usize,
    meta_vals: [f32; 27],
}

struct DSparkSpec {
    store: RawSafetensorsStore,
    num_layers: usize,
    meta_vals: Vec<f32>,
}

/// Packs an Inkling-2 / Inkling-2-Mini HuggingFace Safetensors checkpoint into TP1/TP2/TP4 `.1cw`.
pub fn pack_inkling2_to_onecw(
    model_dir: &Path,
    out_dir: &Path,
    opts: &Inkling2PackOptions,
) -> Result<PackSummary> {
    let t0 = Instant::now();
    let tp = opts.tp_size;
    if !matches!(tp, 1 | 2 | 4) {
        bail!("Inkling2 packer supports tp_size in {{1, 2, 4}} (got {tp})");
    }
    fs::create_dir_all(out_dir)
        .with_context(|| format!("failed to create '{}'", out_dir.display()))?;

    let store = RawSafetensorsStore::open(model_dir)?;
    let spec = parse_inkling2_spec(model_dir, &store, tp)?;
    let dspark = resolve_dspark_spec(model_dir, opts.dspark_dir.as_deref(), &spec)?;
    info!(
        model = %model_dir.display(), arch = %spec.arch, prefix = %spec.prefix,
        tp, layers = spec.num_layers, hidden = spec.hidden_size,
        experts = spec.num_experts, has_dspark = dspark.is_some(),
        "packing Inkling2 to .1cw in pure Rust"
    );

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
                opts.dedup_replicated && tp > 1,
            )
        })
        .collect::<Result<Vec<_>>>()?;

    emit_replicated_phase(&store, &spec, dspark.as_ref(), &mut writers)?;
    let vis_count = emit_vision_tensors_to_streaming_writers(&store, &mut writers)?;
    for w in &mut writers {
        w.finish_replicated_phase()?;
    }
    layers::emit_sharded_phase(&store, &spec, dspark.as_ref(), &mut writers, tp)?;

    let stats: Vec<OnecwWriteStats> = std::thread::scope(|s| -> Result<Vec<OnecwWriteStats>> {
        let handles: Vec<_> = writers
            .into_iter()
            .map(|w| s.spawn(move || w.finish()))
            .collect();
        let mut out = Vec::with_capacity(handles.len());
        for h in handles {
            out.push(
                h.join()
                    .map_err(|_| anyhow::anyhow!("Inkling2 rank finalize panicked"))??,
            );
        }
        Ok(out)
    })?;

    copy_support_files_with_compat(model_dir, out_dir)?;
    let total_disk_bytes: u64 = stats.iter().map(|s| s.file_bytes).sum();
    let arena_bytes = stats.first().map_or(0, |s| s.arena_bytes);
    let replicated_bytes = stats.first().map_or(0, |s| s.replicated_bytes);
    let elapsed_s = t0.elapsed().as_secs_f64();
    let has_dspark = dspark.is_some();

    let meta_json = json!({
        "source_model": model_dir.display().to_string(), "source_format": "safetensors",
        "model_arch": spec.arch, "tp_size": tp, "pp_size": 1,
        "dedup_replicated": opts.dedup_replicated && tp > 1, "vision_tensors": vis_count,
        "has_dspark": has_dspark, "total_disk_bytes": total_disk_bytes,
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
        has_mtp: has_dspark,
        has_dflash2: false,
    })
}

fn opt_u(v: &Value, k: &str) -> Option<usize> {
    v.get(k).and_then(Value::as_u64).map(|x| x as usize)
}
fn opt_f(v: &Value, k: &str) -> Option<f32> {
    v.get(k).and_then(Value::as_f64).map(|x| x as f32)
}
fn opt_b(v: &Value, k: &str) -> Option<bool> {
    v.get(k).and_then(Value::as_bool)
}

fn parse_inkling2_spec(
    model_dir: &Path,
    store: &RawSafetensorsStore,
    tp: usize,
) -> Result<Inkling2Spec> {
    let raw = fs::read_to_string(model_dir.join("config.json"))
        .with_context(|| format!("failed reading config.json in '{}'", model_dir.display()))?;
    let root: Value = serde_json::from_str(&raw)?;
    let text = root.get("text_config").unwrap_or(&root);
    let arch = root
        .get("architectures")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(Value::as_str)
        .unwrap_or("Inkling2ForConditionalGeneration")
        .to_string();

    let prefix = if store.has("model.llm.embed.weight")
        || store.has("model.llm.layers.0.mlp_norm.weight")
        || store.has("model.llm.layers.0.attn.wq_du.weight")
    {
        "model.llm."
    } else if store.has("model.embed_tokens.weight")
        || store.has("model.layers.0.input_layernorm.weight")
        || store.has("model.layers.0.attn_norm.weight")
    {
        "model."
    } else {
        ""
    }
    .to_string();

    let num_layers = opt_u(text, "num_hidden_layers")
        .or_else(|| opt_u(text, "n_layers"))
        .ok_or_else(|| anyhow::anyhow!("Inkling2 config.json missing num_hidden_layers"))?;
    let hidden_size = opt_u(text, "hidden_size")
        .ok_or_else(|| anyhow::anyhow!("Inkling2 config.json missing hidden_size"))?;
    let num_q_heads = opt_u(text, "num_attention_heads")
        .ok_or_else(|| anyhow::anyhow!("Inkling2 config.json missing num_attention_heads"))?;
    let num_kv_heads = opt_u(text, "num_key_value_heads").unwrap_or(num_q_heads);
    let head_dim = opt_u(text, "head_dim").unwrap_or_else(|| hidden_size / num_q_heads.max(1));
    if !num_q_heads.is_multiple_of(tp) || !num_kv_heads.is_multiple_of(tp) {
        bail!("Inkling2 heads ({num_q_heads}, {num_kv_heads}) not divisible by tp={tp}");
    }

    let vocab_size = opt_u(text, "padded_vocab_size")
        .or_else(|| opt_u(text, "vocab_size"))
        .unwrap_or(201_024);
    let unpadded_vocab_size = opt_u(text, "unpadded_vocab_size").unwrap_or(vocab_size);
    let sliding_window = opt_u(text, "sliding_window_size")
        .or_else(|| opt_u(text, "sliding_window"))
        .unwrap_or(1024);
    let num_experts = opt_u(text, "n_routed_experts")
        .or_else(|| opt_u(text, "num_experts"))
        .unwrap_or(0);

    let mut has_local_ids = false;
    let mut local_layer_mask = 0u64;
    if let Some(arr) = text.get("local_layer_ids").and_then(Value::as_array) {
        has_local_ids = true;
        for idx in arr.iter().filter_map(Value::as_u64).filter(|&i| i < 64) {
            local_layer_mask |= 1u64 << idx;
        }
    }

    let (loop_core_start, loop_core_end, loop_num_passes, loop_gate_rank) =
        if let Some(lc) = text.get("loop_config").and_then(Value::as_object) {
            let cs = lc.get("core_start").and_then(Value::as_u64).unwrap_or(0) as usize;
            let ce = lc.get("core_end").and_then(Value::as_u64).unwrap_or(0) as usize;
            let np = lc.get("num_passes").and_then(Value::as_u64).unwrap_or(1) as usize;
            let gr = lc.get("gate_rank").and_then(Value::as_u64).unwrap_or(64) as usize;
            (cs, ce, np.max(1), gr)
        } else {
            (0, 0, 1, 0)
        };

    let gate_cap = opt_f(text, "mlp_gate_softcap")
        .or_else(|| opt_f(text, "swiglu_gate_cap"))
        .unwrap_or(0.0);
    let up_cap = opt_f(text, "mlp_up_softcap")
        .or_else(|| opt_f(text, "swiglu_up_cap"))
        .unwrap_or(0.0);

    let meta_vals = [
        INKLING2_META_MAGIC,
        opt_u(text, "d_rel")
            .or_else(|| opt_u(text, "rel_dim"))
            .unwrap_or(16) as f32,
        opt_u(text, "rel_extent").unwrap_or(sliding_window) as f32,
        sliding_window as f32,
        opt_u(text, "n_layers_per_attn_res_block").unwrap_or(6) as f32,
        f32::from(opt_b(text, "attn_res_normalize_values").unwrap_or(true)),
        f32::from(opt_b(text, "use_value_norm_no_gamma").unwrap_or(true)),
        opt_u(text, "log_scaling_n_floor").unwrap_or(0) as f32,
        opt_f(text, "log_scaling_alpha").unwrap_or(0.1),
        opt_f(text, "qk_l2_clip_threshold").unwrap_or(22.627_417),
        opt_f(text, "rel_l2_clip_threshold").unwrap_or(8.0),
        opt_f(text, "final_logit_softcapping").unwrap_or(0.0),
        num_experts as f32,
        opt_u(text, "top_k")
            .or_else(|| opt_u(text, "num_experts_per_tok"))
            .unwrap_or(8) as f32,
        opt_f(text, "route_scale").unwrap_or(8.0),
        gate_cap,
        up_cap,
        unpadded_vocab_size as f32,
        f32::from(has_local_ids),
        (local_layer_mask & 0xFFFF) as f32,
        ((local_layer_mask >> 16) & 0xFFFF) as f32,
        ((local_layer_mask >> 32) & 0xFFFF) as f32,
        ((local_layer_mask >> 48) & 0xFFFF) as f32,
        loop_core_start as f32,
        loop_core_end as f32,
        loop_num_passes as f32,
        loop_gate_rank as f32,
    ];

    Ok(Inkling2Spec {
        arch,
        prefix,
        num_layers,
        hidden_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        sliding_window,
        num_experts,
        tie_word_embeddings: opt_b(text, "tie_word_embeddings")
            .or_else(|| opt_b(&root, "tie_word_embeddings"))
            .unwrap_or(false),
        loop_core_start,
        loop_core_end,
        loop_num_passes,
        loop_gate_rank,
        meta_vals,
    })
}

fn resolve_dspark_spec(
    model_dir: &Path,
    explicit_dir: Option<&Path>,
    spec: &Inkling2Spec,
) -> Result<Option<DSparkSpec>> {
    let mtp_path = match explicit_dir {
        Some(d) if d.is_file() => d.to_path_buf(),
        Some(d) if d.join("mtp.safetensors").is_file() => d.join("mtp.safetensors"),
        Some(d) => d.to_path_buf(),
        None => {
            let c = model_dir.join("mtp.safetensors");
            if !c.is_file() {
                return Ok(None);
            }
            c
        }
    };
    let store = RawSafetensorsStore::open(&mtp_path)?;
    let mut num_layers = 0usize;
    while store.has(&format!("layers.{num_layers}.input_layernorm.weight")) {
        num_layers += 1;
    }
    if num_layers == 0 {
        return Ok(None);
    }

    let cfg_dir = explicit_dir
        .map(|d| {
            if d.is_file() {
                d.parent().unwrap_or(model_dir)
            } else {
                d
            }
        })
        .unwrap_or(model_dir);
    let root: Value = fs::read_to_string(cfg_dir.join("config.json"))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_else(|| json!({}));
    let mc = root
        .get("mtp_config")
        .or_else(|| root.get("dspark_config"))
        .unwrap_or(&root);

    let head_dim = opt_u(mc, "head_dim")
        .or_else(|| {
            store
                .meta("layers.0.self_attn.q_norm.weight")
                .and_then(|m| m.shape.first().copied())
        })
        .unwrap_or(spec.head_dim);
    let q_heads = opt_u(mc, "num_attention_heads")
        .or_else(|| {
            store
                .meta("layers.0.self_attn.q_proj.weight")
                .map(|m| m.shape[0] / head_dim.max(1))
        })
        .unwrap_or(spec.num_q_heads);
    let kv_heads = opt_u(mc, "num_key_value_heads")
        .or_else(|| {
            store
                .meta("layers.0.self_attn.k_proj.weight")
                .map(|m| m.shape[0] / head_dim.max(1))
        })
        .unwrap_or(spec.num_kv_heads);
    let inter = opt_u(mc, "intermediate_size")
        .or_else(|| {
            store
                .meta("layers.0.mlp.down_proj.weight")
                .map(|m| m.shape[1])
        })
        .unwrap_or(spec.hidden_size * 2);
    let markov_rank = opt_u(mc, "markov_rank")
        .or_else(|| {
            store
                .meta("markov_head.markov_w1.weight")
                .and_then(|m| m.shape.get(1).copied())
        })
        .unwrap_or(0);

    let mut local_mask = 0u64;
    if let Some(arr) = mc.get("local_layer_ids").and_then(Value::as_array) {
        for idx in arr.iter().filter_map(Value::as_u64).filter(|&i| i < 64) {
            local_mask |= 1u64 << idx;
        }
    }
    let total_visits = spec.num_layers
        + spec
            .loop_core_end
            .saturating_sub(spec.loop_core_start)
            .saturating_mul(spec.loop_num_passes.saturating_sub(1));
    let targets: Vec<i32> = mc
        .get("target_layer_ids")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(Value::as_i64)
                .map(|x| x as i32)
                .collect()
        })
        .filter(|v: &Vec<i32>| !v.is_empty())
        .unwrap_or_else(|| {
            let n = store
                .meta("fuse_weight")
                .and_then(|m| m.shape.get(1).copied())
                .unwrap_or(1);
            (0..n)
                .map(|k| ((k + 1) * total_visits / n.max(1)).min(total_visits) as i32)
                .collect()
        });

    let mut meta_vals = vec![
        DSPARK_META_MAGIC,
        opt_u(mc, "block_size")
            .or_else(|| opt_u(mc, "draft_block_size"))
            .unwrap_or(8) as f32,
        num_layers as f32,
        q_heads as f32,
        kv_heads as f32,
        head_dim as f32,
        inter as f32,
        opt_u(mc, "sliding_window_size").unwrap_or(spec.sliding_window) as f32,
        opt_f(mc, "rope_theta").unwrap_or(100_000.0),
        markov_rank as f32,
        local_mask as f32,
        targets.len() as f32,
    ];
    meta_vals.extend(targets.iter().map(|&id| id as f32));
    Ok(Some(DSparkSpec {
        store,
        num_layers,
        meta_vals,
    }))
}

pub(super) fn emit_rep_raw(
    writers: &mut [StreamingOnecwWriter],
    name: &str,
    dtype: &str,
    shape: Vec<i64>,
    payload: &[u8],
) -> Result<()> {
    let nbytes = payload.len() as u64;
    for w in writers.iter_mut() {
        let data = (!w.omits_replicated_bytes()).then_some(payload);
        w.add_tensor(
            name,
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

fn emit_rep_opt(
    store: &RawSafetensorsStore,
    writers: &mut [StreamingOnecwWriter],
    cands: &[String],
    dst: &str,
    as_f32: bool,
) -> Result<bool> {
    for key in cands {
        if let Some(meta) = store.meta(key) {
            let shape: Vec<i64> = meta.shape.iter().map(|&d| d as i64).collect();
            let raw = store.read_tensor(key)?;
            let (dt, buf) = if as_f32 {
                ("fp32", bytes_to_f32_raw(meta.dtype, &raw)?)
            } else {
                ("fp16", bytes_to_fp16_raw(meta.dtype, &raw)?)
            };
            emit_rep_raw(writers, dst, dt, shape, &buf)?;
            return Ok(true);
        }
    }
    Ok(false)
}

fn emit_rep_scaled_f32_opt(
    store: &RawSafetensorsStore,
    writers: &mut [StreamingOnecwWriter],
    cands: &[String],
    dst: &str,
    scale: f32,
) -> Result<bool> {
    for key in cands {
        if let Some(meta) = store.meta(key) {
            let shape: Vec<i64> = meta.shape.iter().map(|&d| d as i64).collect();
            let raw_f32 = bytes_to_f32_raw(meta.dtype, &store.read_tensor(key)?)?;
            let scaled: Vec<f32> = raw_f32
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c) * scale)
                .collect();
            emit_rep_raw(writers, dst, "fp32", shape, &f32_slice_to_bytes(&scaled))?;
            return Ok(true);
        }
    }
    Ok(false)
}

fn f32_slice_to_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn emit_replicated_phase(
    store: &RawSafetensorsStore,
    spec: &Inkling2Spec,
    dspark: Option<&DSparkSpec>,
    writers: &mut [StreamingOnecwWriter],
) -> Result<()> {
    emit_rep_raw(
        writers,
        "inkling2.config_meta",
        "fp32",
        vec![spec.meta_vals.len() as i64],
        &f32_slice_to_bytes(&spec.meta_vals),
    )?;

    let p = &spec.prefix;
    let globals: [(&str, bool, &[String]); 3] = [
        (
            "embed_tokens.weight",
            true,
            &[
                format!("{p}embed.weight"),
                format!("{p}embed_tokens.weight"),
                "embed_tokens.weight".into(),
            ],
        ),
        (
            "embed_norm.weight",
            false,
            &[format!("{p}embed_norm.weight"), "embed_norm.weight".into()],
        ),
        (
            "norm.weight",
            true,
            &[format!("{p}norm.weight"), "norm.weight".into()],
        ),
    ];
    for (dst, required, cands) in globals {
        if !emit_rep_opt(store, writers, cands, dst, false)? && required {
            bail!("missing required Inkling2 weight '{dst}'");
        }
    }

    let ar_scale = (spec.hidden_size as f64).powf(-0.5) as f32;
    let oq_cands = [
        format!("{p}attn_res.output_query"),
        "attn_res.output_query".into(),
    ];
    if emit_rep_scaled_f32_opt(store, writers, &oq_cands, "attn_res.output_query", ar_scale)? {
        for i in 0..spec.num_layers.saturating_sub(1) {
            let c = [
                format!("{p}attn_res.attn_queries.{i}"),
                format!("attn_res.attn_queries.{i}"),
            ];
            emit_rep_scaled_f32_opt(
                store,
                writers,
                &c,
                &format!("attn_res.attn_queries.{i}"),
                ar_scale,
            )?;
        }
        for i in 0..spec.num_layers {
            let c = [
                format!("{p}attn_res.mlp_queries.{i}"),
                format!("attn_res.mlp_queries.{i}"),
            ];
            emit_rep_scaled_f32_opt(
                store,
                writers,
                &c,
                &format!("attn_res.mlp_queries.{i}"),
                ar_scale,
            )?;
        }
    }
    layers::emit_loop_replicated(store, spec, writers, ar_scale)?;

    let layer_fp16: [(&[&str], &str); 11] = [
        (&["q_input_norm.weight"], "q_input_norm.weight"),
        (&["k_input_norm.weight"], "k_input_norm.weight"),
        (&["v_input_norm.weight"], "v_input_norm.weight"),
        (
            &["attn_norm.weight", "input_layernorm.weight"],
            "attn_norm.weight",
        ),
        (
            &["mlp_norm.weight", "post_attention_layernorm.weight"],
            "mlp_norm.weight",
        ),
        (
            &["attn.rel_logits_proj.proj", "attn.rel_logits_proj"],
            "attn.rel_logits_proj",
        ),
        (
            &["attn_sconv.weight", "attn_sconv.conv1d.weight"],
            "attn_sconv.weight",
        ),
        (
            &["attn_sconv.bias", "attn_sconv.conv1d.bias"],
            "attn_sconv.bias",
        ),
        (
            &["mlp_sconv.weight", "mlp_sconv.conv1d.weight"],
            "mlp_sconv.weight",
        ),
        (
            &["mlp_sconv.bias", "mlp_sconv.conv1d.bias"],
            "mlp_sconv.bias",
        ),
        (&["mlp.gate.weight"], "mlp.gate.weight"),
    ];
    for i in 0..spec.num_layers {
        let (lp, dst) = (format!("{p}layers.{i}"), format!("layers.{i}"));
        for (sufs, out_suf) in layer_fp16 {
            let cands: Vec<String> = sufs.iter().map(|s| format!("{lp}.{s}")).collect();
            emit_rep_opt(store, writers, &cands, &format!("{dst}.{out_suf}"), false)?;
        }
        let bias_c = [
            format!("{lp}.mlp.gate.bias"),
            format!("{lp}.mlp.gate.e_score_correction_bias"),
        ];
        emit_rep_opt(
            store,
            writers,
            &bias_c,
            &format!("{dst}.mlp.gate.bias"),
            true,
        )?;
    }

    if let Some(ds) = dspark {
        emit_rep_raw(
            writers,
            "dspark.config_meta",
            "fp32",
            vec![ds.meta_vals.len() as i64],
            &f32_slice_to_bytes(&ds.meta_vals),
        )?;
        emit_rep_opt(
            &ds.store,
            writers,
            &["fuse_weight".into()],
            "dspark.fuse_weight",
            true,
        )?;
        for (k, as_f32) in [
            ("mask_embed", false),
            ("norm.weight", false),
            ("markov_head.markov_w1.weight", false),
            ("markov_head.rnn_proj.weight", false),
            ("markov_head.rnn_proj.bias", true),
            ("markov_head.hidden_out.weight", false),
            ("markov_head.hidden_out.bias", true),
            ("markov_head.dflare_norm.weight", false),
            ("markov_embed.weight", false),
        ] {
            emit_rep_opt(
                &ds.store,
                writers,
                &[k.into()],
                &format!("dspark.{k}"),
                as_f32,
            )?;
        }
        for l in 0..ds.num_layers {
            for suf in [
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "dflare_norm.weight",
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
                "self_attn.k_norm_ctx.weight",
            ] {
                let k = format!("layers.{l}.{suf}");
                emit_rep_opt(
                    &ds.store,
                    writers,
                    std::slice::from_ref(&k),
                    &format!("dspark.{k}"),
                    false,
                )?;
            }
        }
    }
    Ok(())
}

/// Row-major FP16 sub-projection tuple: `(rows, cols, fp16_bytes)`.
pub(crate) type Fp16SubProj = (usize, usize, Vec<u8>);

/// Loads either a pre-fused 2D weight tensor (splitting into sub-projections along dim 0) or
/// separate `parts_keys` tensors into FP16 sub-projection buffers, validating TP divisibility.
pub(crate) fn load_fused_or_direct_fp16_parts(
    store: &RawSafetensorsStore,
    direct_key: &str,
    parts_keys: &[String],
    direct_splits: Option<&[usize]>,
    tp: usize,
) -> Result<(Vec<Fp16SubProj>, usize)> {
    if store.has(direct_key) {
        let m = store
            .meta(direct_key)
            .ok_or_else(|| anyhow::anyhow!("missing fused '{direct_key}'"))?;
        if m.shape.len() != 2 {
            bail!("invalid fused shape {:?} for '{direct_key}'", m.shape);
        }
        let (rows, cols) = (m.shape[0], m.shape[1]);
        let equal_parts = parts_keys.len();
        let splits: Vec<usize> = match direct_splits {
            Some(s) if s.iter().sum::<usize>() == rows => s.to_vec(),
            Some(s) => bail!("fused '{direct_key}' rows={rows} != sum({s:?})"),
            None if equal_parts > 0 && rows.is_multiple_of(equal_parts) => {
                vec![rows / equal_parts; equal_parts]
            }
            None => bail!("fused '{direct_key}' rows={rows} not divisible by {equal_parts}"),
        };
        let fp16 = bytes_to_fp16_raw(m.dtype, &store.read_tensor(direct_key)?)?;
        let mut parts = Vec::with_capacity(splits.len());
        let mut off = 0usize;
        for part_rows in splits {
            if !part_rows.is_multiple_of(tp) {
                bail!(
                    "fused '{direct_key}' sub-projection rows={part_rows} not divisible by tp={tp}"
                );
            }
            let bytes = part_rows * cols * 2;
            parts.push((part_rows, cols, fp16[off..off + bytes].to_vec()));
            off += bytes;
        }
        return Ok((parts, cols));
    }
    let mut parts = Vec::with_capacity(parts_keys.len());
    let mut k_cols = 0usize;
    for key in parts_keys {
        let m = store
            .meta(key)
            .ok_or_else(|| anyhow::anyhow!("missing fused '{key}'"))?;
        if m.shape.len() != 2 || !m.shape[0].is_multiple_of(tp) {
            bail!("invalid fused shape {:?} for '{key}' with tp={tp}", m.shape);
        }
        k_cols = m.shape[1];
        parts.push((
            m.shape[0],
            m.shape[1],
            bytes_to_fp16_raw(m.dtype, &store.read_tensor(key)?)?,
        ));
    }
    Ok((parts, k_cols))
}

#[cfg(test)]
#[path = "pack_inkling2_tests.rs"]
mod tests;
