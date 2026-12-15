// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Per-rank WNA16 (AWQ / GPTQ / Compressed-Tensors) `.1cw` emission pipeline.

use std::fs;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use tracing::info;

use self::hybrid::{
    detect_wna16_hf_prefix, detect_wna16_mtp_prefix, emit_wna16_mtp_replicated,
    has_wna16_or_dense_linear, pack_wna16_gdn_layer, pack_wna16_mtp_sharded,
    resolve_wna16_attn_output_gate, resolve_wna16_layer_types,
};
use self::layers::{pack_wna16_gate_up, pack_wna16_qkv, pack_wna16_sharded_lm_head};
use crate::auto_pack::{HfPackOptions, PackSummary};
use crate::gguf_dequant::f32_to_f16;
use crate::onecw_writer::{OnecwWriteStats, OnecwWriter};
use crate::pack_dflash2::{
    inspect_dflash2_spec, pack_dflash2_replicated_phase, pack_dflash2_sharded_phase,
};
use crate::pack_ops::{bytes_to_fp16, copy_hf_aux_files};
use crate::pack_vision::pack_vision_tensors_to_writers;
use crate::pack_wna16::moe::{
    MoeLayerLayout, detect_moe_layer, emit_moe_replicated_layer, pack_wna16_moe_layer,
};
use crate::pack_wna16::{
    PreparedWna16, Wna16Config, dequant_wna16_to_f32, emit_wna16, extract_wna16_linear,
};
use crate::safetensors::SafetensorsSource;
use crate::source::WeightSource;

#[path = "pack_wna16_hybrid.rs"]
mod hybrid;
#[path = "pack_wna16_layers.rs"]
mod layers;

/// Packs an AWQ / GPTQ / Compressed-Tensors WNA16 HuggingFace Safetensors model into `.1cw`.
pub fn pack_wna16_to_onecw(
    model_path: &Path,
    cfg_dir: &Path,
    out_dir: &Path,
    wna16_cfg: &Wna16Config,
    opts: &HfPackOptions,
) -> Result<PackSummary> {
    let t0 = Instant::now();
    let (tp_size, pp_size) = (opts.tp_size, opts.pp_size);
    if !matches!(tp_size, 1 | 2 | 4 | 8) {
        bail!("tp_size must be 1, 2, 4, or 8 (got {tp_size})");
    }
    if pp_size != 1 {
        bail!("WNA16 packer currently supports pp_size=1 (got {pp_size})");
    }
    fs::create_dir_all(out_dir)?;

    let src = SafetensorsSource::open(model_path)?;
    let root: Value = serde_json::from_str(&fs::read_to_string(cfg_dir.join("config.json"))?)?;
    let text = root.get("text_config").unwrap_or(&root);
    let arch = root
        .get("architectures")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(Value::as_str)
        .unwrap_or("LlamaForCausalLM")
        .to_string();
    let num_layers = req_usize(text, "num_hidden_layers")?;
    let hidden_size = req_usize(text, "hidden_size")?;
    let num_heads = req_usize(text, "num_attention_heads")?;
    let num_kv_heads = opt_usize(text, "num_key_value_heads").unwrap_or(num_heads);
    let head_dim = opt_usize(text, "head_dim").unwrap_or_else(|| hidden_size / num_heads.max(1));
    let tie = text
        .get("tie_word_embeddings")
        .or_else(|| root.get("tie_word_embeddings"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let linear_k_heads = opt_usize(text, "linear_num_key_heads").unwrap_or(16);
    let linear_v_heads = opt_usize(text, "linear_num_value_heads").unwrap_or(48);
    let linear_k_dim = opt_usize(text, "linear_key_head_dim").unwrap_or(128);
    let linear_v_dim = opt_usize(text, "linear_value_head_dim").unwrap_or(128);
    let key_dim = linear_k_heads * linear_k_dim;
    let val_dim = linear_v_heads * linear_v_dim;
    let prefix = detect_wna16_hf_prefix(&src);
    let is_linear_layer = resolve_wna16_layer_types(text, &src, prefix, num_layers)?;
    if is_linear_layer.iter().any(|&lin| !lin) {
        validate_wna16_tp_heads(num_heads, num_kv_heads, tp_size)?;
    }
    if is_linear_layer.iter().any(|&lin| lin)
        && (!linear_k_heads.is_multiple_of(tp_size) || !linear_v_heads.is_multiple_of(tp_size))
    {
        bail!(
            "WNA16 GDN heads (linear_num_key_heads={linear_k_heads}, linear_num_value_heads={linear_v_heads}) not divisible by tp={tp_size}"
        );
    }
    let attn_output_gate = resolve_wna16_attn_output_gate(
        text,
        &src,
        prefix,
        &is_linear_layer,
        num_heads,
        head_dim,
        wna16_cfg,
    );
    let mtp_prefix = if opts.dflash2_dir.is_some() {
        None
    } else {
        detect_wna16_mtp_prefix(&src)
    };
    if let Some(ref df_dir) = opts.dflash2_dir {
        let ds = inspect_dflash2_spec(df_dir)?;
        if ds.hidden_size != hidden_size {
            bail!(
                "DFlash2 hidden_size={} does not match WNA16 target hidden_size={hidden_size}",
                ds.hidden_size
            );
        }
    }
    let embed_key = first_existing(
        &src,
        &[
            format!("{prefix}.embed_tokens.weight"),
            "model.language_model.embed_tokens.weight".into(),
            "model.embed_tokens.weight".into(),
        ],
    )
    .ok_or_else(|| anyhow::anyhow!("missing embed_tokens.weight"))?;
    let norm_key = first_existing(
        &src,
        &[
            format!("{prefix}.norm.weight"),
            "model.language_model.norm.weight".into(),
            "model.norm.weight".into(),
        ],
    )
    .ok_or_else(|| anyhow::anyhow!("missing final norm.weight"))?;
    let lm_prefix = [
        "lm_head".to_string(),
        format!("{prefix}.lm_head"),
        "model.lm_head".to_string(),
    ]
    .into_iter()
    .find(|cand| has_wna16_or_dense_linear(&src, cand));
    let vocab_size = src
        .meta(&embed_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{embed_key}'"))?
        .shape[0];
    let lm_head_sharded =
        lm_prefix.is_some() && !tie && tp_size > 1 && vocab_size.is_multiple_of(tp_size);
    let cfg_num_experts = opt_usize(text, "num_experts")
        .or_else(|| opt_usize(text, "num_local_experts"))
        .or_else(|| opt_usize(text, "n_routed_experts"))
        .unwrap_or(0);
    let moe_layouts: Vec<Option<MoeLayerLayout>> = (0..num_layers)
        .map(|i| detect_moe_layer(&src, &format!("{prefix}.layers.{i}"), cfg_num_experts))
        .collect();
    let num_experts = moe_layouts
        .iter()
        .flatten()
        .map(|m| m.num_experts)
        .next()
        .unwrap_or(0);
    let has_dflash2 = opts.dflash2_dir.is_some();
    let has_mtp = mtp_prefix.is_some();

    info!(
        model = %model_path.display(),
        arch = %arch,
        method = wna16_cfg.method.as_str(),
        bits = wna16_cfg.bits,
        group_size = wna16_cfg.group_size,
        zp = wna16_cfg.has_zero_point,
        tp = tp_size,
        qpn = opts.prepack_qpn2,
        gdn_layers = is_linear_layer.iter().filter(|&&l| l).count(),
        mtp = mtp_prefix.unwrap_or("none"),
        dflash2 = has_dflash2,
        "packing WNA16 Safetensors to .1cw in pure Rust"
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
            &arch,
            opts.dedup_replicated,
            opts.prepack_qpn2,
        )?);
    }

    // Phase 1: Replicated + MTP/DFlash2/Vision weights (converted once across TP).
    emit_rep_fp16_all(&mut writers, &src, &embed_key, "embed_tokens.weight")?;
    if let Some(ref lp) = lm_prefix
        && !lm_head_sharded
    {
        if let Some(w) = extract_wna16_linear(&src, lp, wna16_cfg)? {
            let payload = PreparedWna16::build(&w, opts.prepack_qpn2)?;
            for writer in &mut writers {
                payload.write_to(writer, "lm_head", true)?;
            }
        } else {
            emit_rep_fp16_all(
                &mut writers,
                &src,
                &format!("{lp}.weight"),
                "lm_head.weight",
            )?;
        }
    }
    emit_rep_fp16_all(&mut writers, &src, &norm_key, "norm.weight")?;
    for (i, ml_opt) in moe_layouts.iter().enumerate() {
        let lp = format!("{prefix}.layers.{i}");
        for suf in ["input_layernorm.weight", "post_attention_layernorm.weight"] {
            let (sk, dk) = (format!("{lp}.{suf}"), format!("layers.{i}.{suf}"));
            emit_rep_fp16_all(&mut writers, &src, &sk, &dk)?;
        }
        if is_linear_layer[i] {
            emit_rep_fp16_all(
                &mut writers,
                &src,
                &format!("{lp}.linear_attn.norm.weight"),
                &format!("layers.{i}.linear_attn.norm.weight"),
            )?;
        } else {
            for suf in [
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
                "self_attn.o_proj.bias",
            ] {
                let sk = format!("{lp}.{suf}");
                if src.meta(&sk).is_some() {
                    emit_rep_fp16_all(&mut writers, &src, &sk, &format!("layers.{i}.{suf}"))?;
                }
            }
        }
        let down_bias_k = format!("{lp}.mlp.down_proj.bias");
        if src.meta(&down_bias_k).is_some() {
            emit_rep_fp16_all(
                &mut writers,
                &src,
                &down_bias_k,
                &format!("layers.{i}.mlp.down_proj.bias"),
            )?;
        }
        if let Some(ml) = ml_opt {
            emit_moe_replicated_layer(&mut writers, &src, &lp, i, ml)?;
        }
    }
    if let Some(mp) = mtp_prefix {
        emit_wna16_mtp_replicated(&mut writers, &src, mp)?;
    }
    let vision_tensors =
        pack_vision_tensors_to_writers(&src, &mut writers, tp_size, opts.dedup_replicated)?;
    if vision_tensors > 0 {
        info!(
            vision_tensors,
            "packed WNA16 model vision tower into replicated .1cw prefix"
        );
    }
    if let Some(ref df_dir) = opts.dflash2_dir {
        pack_dflash2_replicated_phase(df_dir, &mut writers, tp_size)?;
    }
    for w in &mut writers {
        w.finish_replicated_phase()?;
    }

    // Phase 2: Sharded weights — unpack each WNA16 linear ONCE and shard across TP ranks.
    if lm_head_sharded && let Some(ref lp) = lm_prefix {
        pack_wna16_sharded_lm_head(
            &mut writers,
            &src,
            wna16_cfg,
            lp,
            vocab_size,
            hidden_size,
            opts.prepack_qpn2,
        )?;
    }
    for (i, ml_opt) in moe_layouts.iter().enumerate() {
        let lp = format!("{prefix}.layers.{i}");
        if is_linear_layer[i] {
            pack_wna16_gdn_layer(
                &mut writers,
                &src,
                wna16_cfg,
                &lp,
                i,
                key_dim,
                val_dim,
                linear_v_heads,
                opts.prepack_qpn2,
            )?;
        } else {
            pack_wna16_qkv(
                &mut writers,
                &src,
                wna16_cfg,
                &lp,
                &format!("layers.{i}.self_attn"),
                num_heads,
                num_kv_heads,
                head_dim,
                attn_output_gate,
                opts.prepack_qpn2,
            )?;
            pack_wna16_col_sharded(
                &mut writers,
                &src,
                wna16_cfg,
                &format!("{lp}.self_attn.o_proj"),
                &format!("layers.{i}.self_attn.o_proj"),
                opts.prepack_qpn2,
            )?;
        }
        if let Some(ml) = ml_opt {
            pack_wna16_moe_layer(&mut writers, &src, wna16_cfg, i, ml, opts.prepack_qpn2)?;
        } else {
            pack_wna16_gate_up(
                &mut writers,
                &src,
                wna16_cfg,
                &lp,
                &format!("layers.{i}.mlp"),
                opts.prepack_qpn2,
            )?;
            pack_wna16_col_sharded(
                &mut writers,
                &src,
                wna16_cfg,
                &format!("{lp}.mlp.down_proj"),
                &format!("layers.{i}.mlp.down_proj"),
                opts.prepack_qpn2,
            )?;
        }
    }
    if let Some(mp) = mtp_prefix {
        pack_wna16_mtp_sharded(
            &mut writers,
            &src,
            wna16_cfg,
            mp,
            num_heads,
            num_kv_heads,
            head_dim,
            attn_output_gate,
            opts.prepack_qpn2,
        )?;
    }
    if let Some(ref df_dir) = opts.dflash2_dir {
        pack_dflash2_sharded_phase(df_dir, &mut writers, tp_size)?;
    }

    let rank_stats = std::thread::scope(|scope| -> Result<Vec<OnecwWriteStats>> {
        let handles: Vec<_> = writers
            .into_iter()
            .map(|w| scope.spawn(move || w.finish()))
            .collect();
        let mut stats = Vec::with_capacity(tp_size);
        for h in handles {
            stats.push(
                h.join()
                    .map_err(|_| anyhow::anyhow!("WNA16 writer finalize panicked"))??,
            );
        }
        Ok(stats)
    })?;

    copy_hf_aux_files(cfg_dir, out_dir)?;
    let total_disk_bytes: u64 = rank_stats.iter().map(|s| s.file_bytes).sum();
    let arena_bytes = rank_stats.first().map_or(0, |s| s.arena_bytes);
    let replicated_bytes = rank_stats.first().map_or(0, |s| s.replicated_bytes);
    let elapsed_s = t0.elapsed().as_secs_f64();
    let meta_json = json!({
        "source_model": model_path.display().to_string(),
        "source_format": "safetensors",
        "wna16_method": wna16_cfg.method.as_str(),
        "bits": wna16_cfg.bits,
        "group_size": wna16_cfg.group_size,
        "has_zero_point": wna16_cfg.has_zero_point,
        "model_arch": arch,
        "num_experts": num_experts,
        "tp_size": tp_size,
        "pp_size": pp_size,
        "qpn2_prepacked": opts.prepack_qpn2,
        "dedup_replicated": opts.dedup_replicated && tp_size > 1,
        "lm_head_sharded": lm_head_sharded,
        "has_mtp": has_mtp,
        "has_dflash2": has_dflash2,
        "vision_tensors": vision_tensors,
        "total_disk_bytes": total_disk_bytes,
        "elapsed_s": (elapsed_s * 1000.0).round() / 1000.0,
    });
    fs::write(
        out_dir.join("pack_meta.json"),
        serde_json::to_vec_pretty(&meta_json)?,
    )?;
    Ok(PackSummary {
        out_dir: out_dir.to_path_buf(),
        model_arch: arch,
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

fn validate_wna16_tp_heads(num_heads: usize, num_kv_heads: usize, tp_size: usize) -> Result<()> {
    if num_heads == 0 || !num_heads.is_multiple_of(tp_size) {
        bail!("WNA16 num_attention_heads={num_heads} not divisible by tp={tp_size}");
    }
    if num_kv_heads == 0 {
        bail!("WNA16 num_key_value_heads must be > 0");
    }
    if num_kv_heads >= tp_size {
        if !num_kv_heads.is_multiple_of(tp_size) {
            bail!("WNA16 num_key_value_heads={num_kv_heads} not divisible by tp={tp_size}");
        }
    } else if !tp_size.is_multiple_of(num_kv_heads) {
        bail!(
            "WNA16 tp={tp_size} must be divisible by num_key_value_heads={num_kv_heads} for KV replication"
        );
    }
    Ok(())
}

pub(crate) fn for_each_rank_parallel<F>(writers: &mut [OnecwWriter], f: F) -> Result<()>
where
    F: Fn(usize, &mut OnecwWriter) -> Result<()> + Sync,
{
    if writers.len() <= 1 {
        if let Some(w) = writers.first_mut() {
            f(0, w)?;
        }
        return Ok(());
    }
    std::thread::scope(|scope| -> Result<()> {
        let handles: Vec<_> = writers
            .iter_mut()
            .enumerate()
            .map(|(rank, w)| {
                let f_ref = &f;
                scope.spawn(move || f_ref(rank, w))
            })
            .collect();
        for h in handles {
            h.join()
                .map_err(|_| anyhow::anyhow!("WNA16 rank shard worker panicked"))??;
        }
        Ok(())
    })
}

pub(crate) fn add_fp16_sharded(
    writer: &mut OnecwWriter,
    name: impl Into<String>,
    fp16: &[u8],
    shape: Vec<i64>,
) -> Result<()> {
    writer.add_tensor(
        name,
        Some(fp16),
        "fp16",
        "row_major",
        shape,
        fp16.len() as u64,
        false,
        1.0,
        false,
    )
}

pub(crate) fn pack_wna16_col_sharded(
    writers: &mut [OnecwWriter],
    src: &SafetensorsSource,
    cfg: &Wna16Config,
    hf_prefix: &str,
    canon_prefix: &str,
    prepack_qpn: bool,
) -> Result<()> {
    let tp_size = writers.len();
    if let Some(w) = extract_wna16_linear(src, hf_prefix, cfg)? {
        if !w.k.is_multiple_of(tp_size) {
            bail!(
                "WNA16 '{hf_prefix}' K={} not divisible by tp={tp_size}",
                w.k
            );
        }
        let k_loc = w.k / tp_size;
        let can_slice_cols = (w.bits != 4 || k_loc.is_multiple_of(2))
            && (w.group_size <= 0 || k_loc.is_multiple_of(w.group_size as usize));
        if can_slice_cols {
            return for_each_rank_parallel(writers, |rank, writer| {
                let sliced = w.slice_cols(rank * k_loc, k_loc)?.ok_or_else(|| {
                    anyhow::anyhow!("unexpected unaligned col slice for '{hf_prefix}'")
                })?;
                emit_wna16(writer, canon_prefix, &sliced, prepack_qpn)
            });
        }
        // Unaligned group fallback: dequantize ONCE and slice columns across all ranks in parallel.
        let full = dequant_wna16_to_f32(&w);
        let (n_rows, k_full) = (w.n, w.k);
        return for_each_rank_parallel(writers, |rank, writer| {
            let mut fp16 = Vec::with_capacity(n_rows * k_loc * 2);
            for r in 0..n_rows {
                for c in (rank * k_loc)..((rank + 1) * k_loc) {
                    fp16.extend_from_slice(&f32_to_f16(full[r * k_full + c]).to_le_bytes());
                }
            }
            add_fp16_sharded(
                writer,
                format!("{canon_prefix}.weight"),
                &fp16,
                vec![n_rows as i64, k_loc as i64],
            )
        });
    }
    let key = format!("{hf_prefix}.weight");
    let m = src
        .meta(&key)
        .ok_or_else(|| anyhow::anyhow!("missing '{key}'"))?;
    if !m.shape[1].is_multiple_of(tp_size) {
        bail!(
            "WNA16 dense '{key}' cols={} not divisible by tp={tp_size}",
            m.shape[1]
        );
    }
    let (k_loc, rows, dtype) = (m.shape[1] / tp_size, m.shape[0], m.dtype);
    for_each_rank_parallel(writers, |rank, writer| {
        let fp16 = bytes_to_fp16(dtype, &src.read_col_slice(&key, rank * k_loc, k_loc)?)?;
        add_fp16_sharded(
            writer,
            format!("{canon_prefix}.weight"),
            &fp16,
            vec![rows as i64, k_loc as i64],
        )
    })
}

pub(crate) fn emit_rep_fp16_all(
    writers: &mut [OnecwWriter],
    src: &SafetensorsSource,
    src_k: &str,
    dst_k: &str,
) -> Result<()> {
    let m = src
        .meta(src_k)
        .ok_or_else(|| anyhow::anyhow!("missing '{src_k}'"))?;
    let shape: Vec<i64> = m.shape.iter().map(|&d| d as i64).collect();
    let nbytes = (m.num_elements() * 2) as u64;
    let fp16 = if writers.iter().any(|w| !w.omits_replicated_bytes()) {
        Some(
            bytes_to_fp16(m.dtype, &src.read_tensor_vec(src_k)?).with_context(|| {
                format!(
                    "failed to convert WNA16 replicated tensor '{src_k}' (dtype={:?}, shape={:?}) to FP16",
                    m.dtype, m.shape
                )
            })?,
        )
    } else {
        None
    };
    for writer in writers.iter_mut() {
        let data = (!writer.omits_replicated_bytes())
            .then_some(fp16.as_deref())
            .flatten();
        writer.add_tensor(
            dst_k,
            data,
            "fp16",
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

pub(crate) fn read_fp16_row_slice(
    src: &SafetensorsSource,
    key: &str,
    start: usize,
    count: usize,
) -> Result<Vec<u8>> {
    let m = src
        .meta(key)
        .ok_or_else(|| anyhow::anyhow!("missing '{key}'"))?;
    bytes_to_fp16(m.dtype, &src.read_row_slice(key, start, count)?).with_context(|| {
        format!(
            "failed to convert WNA16 row slice '{key}' (dtype={:?}, shape={:?}) to FP16",
            m.dtype, m.shape
        )
    })
}

fn first_existing(src: &SafetensorsSource, cands: &[String]) -> Option<String> {
    cands.iter().find(|k| src.meta(k).is_some()).cloned()
}

fn req_usize(v: &Value, k: &str) -> Result<usize> {
    opt_usize(v, k).ok_or_else(|| anyhow::anyhow!("config.json missing integer '{k}'"))
}

fn opt_usize(v: &Value, k: &str) -> Option<usize> {
    v.get(k).and_then(Value::as_u64).map(|x| x as usize)
}
