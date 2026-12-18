// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Pure-Rust parallel streaming per-PP-stage `.1cw` v1 packer for DeepSeek-V4.1
// (FP8 block-32 UE8M0->FP32 MLA + 4-stream mHC + compressor/indexer + 384 MXFP4 experts +
// optional DSpark5 3-layer speculative drafter with BF16 Markov transition head).

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use tracing::info;

use crate::auto_pack::PackSummary;
pub use crate::pack_dsv41_dspark::pack_deepseek_v41_dspark;
use crate::pack_dsv41_layers::{
    Fp8Mode, PreparedRepEntry, PreparedShardedEntry, emit_mxfp4_experts_streaming, emit_rep_bytes,
    emit_rep_fp16, finalize_and_verify, prepare_rep_fp8_linear_entries, prepare_rep_fp16_entry,
    prepare_rep_fp32_entry, prepare_sharded_fp8_linear_entries, prepare_shared_expert_fp8_entries,
    write_sharded_entries_parallel,
};
use crate::pack_qwen4_aux::{
    packer_threads, parallel_bytes_to_fp16_with_threads, row_slice_bytes, run_ordered_pipeline,
    write_ranks_parallel,
};
use crate::st_reader::RawSafetensorsStore;
use crate::stream_writer::{
    StreamingOnecwWriter, bytes_to_f32_raw, bytes_to_fp16_raw, copy_support_files_with_compat,
};

#[derive(Debug, Clone)]
pub struct Dsv41PackOptions {
    pub tp_size: usize,
    pub pp_size: usize,
    pub pp_stage: usize,
    pub layer_split: Option<String>,
    pub dspark_dir: Option<PathBuf>,
    pub dedup_replicated: bool,
    pub shard_lm_head: bool,
    pub checksum: bool,
    pub skip_verify: bool,
}

impl Default for Dsv41PackOptions {
    fn default() -> Self {
        Self {
            tp_size: 4,
            pp_size: 4,
            pp_stage: 0,
            layer_split: None,
            dspark_dir: None,
            dedup_replicated: true,
            shard_lm_head: true,
            checksum: false,
            skip_verify: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DsparkPackOptions {
    pub tp_size: usize,
    pub embed_from: Option<PathBuf>,
    pub dedup_replicated: bool,
    pub checksum: bool,
    pub skip_verify: bool,
}

impl Default for DsparkPackOptions {
    fn default() -> Self {
        Self {
            tp_size: 4,
            embed_from: None,
            dedup_replicated: true,
            checksum: false,
            skip_verify: false,
        }
    }
}

/// Resolves per-stage layer counts (`[8, 12, 12, 8]` default for 40-layer PP4).
pub fn resolve_pp_partition(
    num_layers: usize,
    pp_size: usize,
    layer_split: Option<&str>,
) -> Result<Vec<usize>> {
    if pp_size == 0 {
        bail!("invalid pp_size=0");
    }
    if let Some(raw) = layer_split.map(str::trim).filter(|s| !s.is_empty()) {
        let mut counts = Vec::new();
        for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let c = tok
                .parse::<usize>()
                .with_context(|| format!("invalid --layer-split entry '{tok}' in '{raw}'"))?;
            if c == 0 {
                bail!("--layer-split '{raw}' must contain only positive integers");
            }
            counts.push(c);
        }
        if counts.len() != pp_size {
            bail!(
                "--layer-split '{raw}' has {} entries, expected pp_size={pp_size}",
                counts.len()
            );
        }
        let total: usize = counts.iter().sum();
        if total != num_layers {
            bail!("--layer-split '{raw}' sums to {total}, expected num_layers={num_layers}");
        }
        return Ok(counts);
    }
    if num_layers == 40 && pp_size == 4 {
        return Ok(vec![8, 12, 12, 8]);
    }
    let base = num_layers / pp_size;
    let rem = num_layers % pp_size;
    Ok((0..pp_size).map(|s| base + usize::from(s < rem)).collect())
}

pub fn compute_stage_layer_range(
    num_layers: usize,
    pp_size: usize,
    stage: usize,
    layer_split: Option<&str>,
) -> Result<(usize, usize)> {
    if pp_size == 0 || stage >= pp_size {
        bail!("invalid pp_size={pp_size}, stage={stage}");
    }
    let counts = resolve_pp_partition(num_layers, pp_size, layer_split)?;
    let start: usize = counts[..stage].iter().sum();
    Ok((start, start + counts[stage]))
}

fn prepare_v41_rep_layer(store: &RawSafetensorsStore, l: usize) -> Result<Vec<PreparedRepEntry>> {
    let lp = format!("layers.{l}");
    let mut out = Vec::with_capacity(22);
    for suffix in [
        "attn_norm.weight",
        "ffn_norm.weight",
        "attn.q_norm.weight",
        "attn.kv_norm.weight",
    ] {
        let k = format!("{lp}.{suffix}");
        out.push(prepare_rep_fp16_entry(store, &k, k.clone())?);
    }
    for hc in ["hc_attn", "hc_ffn"] {
        out.push(prepare_rep_fp16_entry(
            store,
            &format!("{lp}.{hc}_fn"),
            format!("{lp}.{hc}_fn.weight"),
        )?);
        let bk = format!("{lp}.{hc}_base");
        out.push(prepare_rep_fp32_entry(store, &bk, bk.clone())?);
        let sk = format!("{lp}.{hc}_scale");
        out.push(prepare_rep_fp32_entry(store, &sk, sk.clone())?);
    }
    out.extend(prepare_rep_fp8_linear_entries(
        store,
        &format!("{lp}.attn.wq_a"),
        &format!("{lp}.attn.wq_a"),
    )?);
    out.extend(prepare_rep_fp8_linear_entries(
        store,
        &format!("{lp}.attn.wkv"),
        &format!("{lp}.attn.wkv"),
    )?);
    if store.has(&format!("{lp}.attn.compressor.wkv.weight")) {
        for sub in ["wkv.weight", "norm.weight", "wgate.weight"] {
            let k = format!("{lp}.attn.compressor.{sub}");
            if store.has(&k) {
                out.push(prepare_rep_fp16_entry(store, &k, k.clone())?);
            }
        }
    }
    if store.has(&format!("{lp}.attn.indexer.wk.weight")) {
        for sub in ["wk.weight", "k_norm.weight"] {
            let k = format!("{lp}.attn.indexer.{sub}");
            out.push(prepare_rep_fp16_entry(store, &k, k.clone())?);
        }
    }
    let gk = format!("{lp}.ffn.gate.weight");
    out.push(prepare_rep_fp16_entry(store, &gk, gk.clone())?);
    let gbk = format!("{lp}.ffn.gate.bias");
    out.push(prepare_rep_fp32_entry(store, &gbk, gbk.clone())?);
    let gbk_vl = format!("{lp}.ffn.gate.bias_vl");
    if store.has(&gbk_vl) {
        out.push(prepare_rep_fp32_entry(store, &gbk_vl, gbk_vl.clone())?);
    }
    Ok(out)
}

fn prepare_v41_non_expert_sharded_layer(
    store: &RawSafetensorsStore,
    lp: &str,
    tp: usize,
) -> Result<Vec<PreparedShardedEntry>> {
    let has_idx = store.has(&format!("{lp}.attn.indexer.wq_b.weight"));
    std::thread::scope(|s| -> Result<Vec<PreparedShardedEntry>> {
        let h_wqb = s.spawn(|| {
            prepare_sharded_fp8_linear_entries(
                store,
                &format!("{lp}.attn.wq_b"),
                &format!("{lp}.attn.wq_b"),
                Fp8Mode::Col,
                tp,
            )
        });
        let h_woa = s.spawn(|| {
            prepare_sharded_fp8_linear_entries(
                store,
                &format!("{lp}.attn.wo_a"),
                &format!("{lp}.attn.wo_a"),
                Fp8Mode::Col,
                tp,
            )
        });
        let h_wob = s.spawn(|| {
            prepare_sharded_fp8_linear_entries(
                store,
                &format!("{lp}.attn.wo_b"),
                &format!("{lp}.attn.wo_b"),
                Fp8Mode::Row,
                tp,
            )
        });
        let h_shared = s.spawn(|| prepare_shared_expert_fp8_entries(store, lp, lp, tp));

        let sink_k = format!("{lp}.attn.attn_sink");
        let sink_m = store
            .meta(&sink_k)
            .ok_or_else(|| anyhow::anyhow!("missing '{sink_k}'"))?;
        if !sink_m.shape[0].is_multiple_of(tp) {
            bail!(
                "DeepSeek-V4.1 '{sink_k}' dim0={} is not divisible by tp={tp}",
                sink_m.shape[0]
            );
        }
        let sink_chunk = sink_m.shape[0] / tp;
        let sink_raw = store.read_tensor(&sink_k)?;
        let sink_eb = sink_m.dtype.elem_bytes();
        let mut sink_ranks = Vec::with_capacity(tp);
        for r in 0..tp {
            let sl = row_slice_bytes(
                &sink_raw,
                &sink_m.shape,
                sink_eb,
                r * sink_chunk,
                sink_chunk,
            )?;
            sink_ranks.push(bytes_to_f32_raw(sink_m.dtype, sl)?);
        }
        let sink_entry = PreparedShardedEntry {
            name: sink_k,
            dtype: "fp32",
            layout: "row_major",
            shape: vec![sink_chunk as i64],
            per_rank: sink_ranks,
        };

        let idx_entries = if has_idx {
            let mut v = Vec::with_capacity(3);
            v.extend(prepare_sharded_fp8_linear_entries(
                store,
                &format!("{lp}.attn.indexer.wq_b"),
                &format!("{lp}.attn.indexer.wq_b"),
                Fp8Mode::Col,
                tp,
            )?);
            let wpk = format!("{lp}.attn.indexer.weights_proj.weight");
            let wpm = store
                .meta(&wpk)
                .ok_or_else(|| anyhow::anyhow!("missing '{wpk}'"))?;
            if !wpm.shape[0].is_multiple_of(tp) {
                bail!(
                    "DeepSeek-V4.1 '{wpk}' rows={} is not divisible by tp={tp}",
                    wpm.shape[0]
                );
            }
            let wpc = wpm.shape[0] / tp;
            let wp_raw = store.read_tensor(&wpk)?;
            let wp_eb = wpm.dtype.elem_bytes();
            let mut wp_ranks = Vec::with_capacity(tp);
            for r in 0..tp {
                let sl = row_slice_bytes(&wp_raw, &wpm.shape, wp_eb, r * wpc, wpc)?;
                wp_ranks.push(bytes_to_fp16_raw(wpm.dtype, sl)?);
            }
            v.push(PreparedShardedEntry {
                name: wpk,
                dtype: "fp16",
                layout: "row_major",
                shape: vec![wpc as i64, wpm.shape[1] as i64],
                per_rank: wp_ranks,
            });
            v
        } else {
            Vec::new()
        };

        let mut out = Vec::with_capacity(14);
        out.extend(
            h_wqb
                .join()
                .map_err(|_| anyhow::anyhow!("v41 wq_b worker panicked"))??,
        );
        out.extend(
            h_woa
                .join()
                .map_err(|_| anyhow::anyhow!("v41 wo_a worker panicked"))??,
        );
        out.extend(
            h_wob
                .join()
                .map_err(|_| anyhow::anyhow!("v41 wo_b worker panicked"))??,
        );
        out.push(sink_entry);
        out.extend(idx_entries);
        out.extend(
            h_shared
                .join()
                .map_err(|_| anyhow::anyhow!("v41 shared_expert worker panicked"))??,
        );
        Ok(out)
    })
}

/// Packs one DeepSeek-V4.1 pipeline stage into TP-sharded `.1cw` v1 files.
pub fn pack_deepseek_v41_stage(
    model_dir: &Path,
    out_dir: &Path,
    opts: &Dsv41PackOptions,
) -> Result<PackSummary> {
    let t0 = Instant::now();
    fs::create_dir_all(out_dir)?;
    let cfg_raw = fs::read_to_string(model_dir.join("config.json"))
        .with_context(|| format!("failed reading config.json in '{}'", model_dir.display()))?;
    let cfg_root: Value = serde_json::from_str(&cfg_raw)?;
    let text = cfg_root.get("text_config").unwrap_or(&cfg_root);
    let arch = cfg_root
        .get("architectures")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(Value::as_str)
        .unwrap_or("DeepseekV41ForCausalLM")
        .to_string();
    let num_layers = text
        .get("num_hidden_layers")
        .and_then(Value::as_u64)
        .unwrap_or(40) as usize;
    let num_experts = text
        .get("n_routed_experts")
        .or_else(|| text.get("num_experts"))
        .and_then(Value::as_u64)
        .unwrap_or(384) as usize;
    let tp = opts.tp_size;
    if !matches!(tp, 1 | 2 | 4 | 8) {
        bail!("DeepSeek-V4.1 packer requires tp_size in {{1, 2, 4, 8}} (got {tp})");
    }
    if let Some(heads) = text.get("num_attention_heads").and_then(Value::as_u64)
        && !(heads as usize).is_multiple_of(tp)
    {
        bail!("DeepSeek-V4.1 num_attention_heads={heads} is not divisible by tp={tp}");
    }
    let pp = opts.pp_size;
    let stage = opts.pp_stage;
    let pp_counts = resolve_pp_partition(num_layers, pp, opts.layer_split.as_deref())?;
    let (start_layer, end_layer) =
        compute_stage_layer_range(num_layers, pp, stage, opts.layer_split.as_deref())?;
    let is_first = stage == 0;
    let is_last = stage + 1 == pp;
    let shard_lm_head = opts.shard_lm_head && tp > 1;

    info!(
        model = %model_dir.display(),
        arch = %arch,
        pp, tp, stage, start_layer, end_layer, num_experts,
        workers = packer_threads(),
        "packing DeepSeek-V4.1 PP stage to .1cw in parallel pure Rust"
    );

    let store = RawSafetensorsStore::open(model_dir)?;
    let mut writers: Vec<StreamingOnecwWriter> = (0..tp)
        .map(|r| {
            StreamingOnecwWriter::create(
                out_dir.join(format!("rank{r}.1cw")),
                r as u32,
                tp as u32,
                tp as u32,
                pp as u32,
                stage as u32,
                Some(start_layer),
                Some(end_layer),
                &arch,
                opts.dedup_replicated,
            )
        })
        .collect::<Result<Vec<_>>>()?;

    // Phase 1: Replicated tensors (bounded layer pipeline in strict layer order)
    if is_first {
        let ek = store
            .resolve_key(&["embed.weight", "model.embed_tokens.weight"])
            .ok_or_else(|| anyhow::anyhow!("missing embed weight"))?;
        emit_rep_fp16(
            &mut writers,
            &store,
            &ek,
            "embed_tokens.weight",
            opts.checksum,
        )?;
        store.release_shard(&ek);
        if store
            .keys()
            .iter()
            .any(|k| k.starts_with("model.visual.") || k.starts_with("visual."))
        {
            let n_vis =
                crate::pack_vision::emit_vision_tensors_to_streaming_writers(&store, &mut writers)?;
            info!(
                vision_tensors = n_vis,
                "packed replicated vision tower into DeepSeek-V4.1 .1cw"
            );
        }
    }
    if is_last {
        let nk = store
            .resolve_key(&["norm.weight", "model.norm.weight"])
            .ok_or_else(|| anyhow::anyhow!("missing final norm.weight"))?;
        emit_rep_fp16(&mut writers, &store, &nk, "norm.weight", opts.checksum)?;
        if !shard_lm_head {
            let hk = store
                .resolve_key(&["head.weight", "lm_head.weight"])
                .ok_or_else(|| anyhow::anyhow!("missing head/lm_head weight"))?;
            emit_rep_fp16(&mut writers, &store, &hk, "lm_head.weight", opts.checksum)?;
            store.release_shard(&hk);
        }
    }

    let stage_layers = end_layer.saturating_sub(start_layer);
    run_ordered_pipeline(
        stage_layers,
        4,
        packer_threads().min(4),
        |off| prepare_v41_rep_layer(&store, start_layer + off),
        |off, entries| {
            for e in entries {
                emit_rep_bytes(
                    &mut writers,
                    &e.name,
                    &e.bytes,
                    e.dtype,
                    e.layout,
                    e.shape,
                    opts.checksum,
                )?;
            }
            store.release_shard(&format!("layers.{}.attn_norm.weight", start_layer + off));
            Ok(())
        },
    )?;
    for w in &mut writers {
        w.finish_replicated_phase()?;
    }

    // Phase 2: TP-sharded tensors (parallel attention/shared-expert prep + pipelined MXFP4 batches)
    for l in start_layer..end_layer {
        let lp = format!("layers.{l}");
        let entries = prepare_v41_non_expert_sharded_layer(&store, &lp, tp)?;
        write_sharded_entries_parallel(&mut writers, &entries, opts.checksum)?;
        emit_mxfp4_experts_streaming(&mut writers, &store, &lp, &lp, num_experts)?;
        store.release_shard(&format!("{lp}.attn.wq_b.weight"));
        write_ranks_parallel(&mut writers, |_r, w| w.flush_data())?;
    }

    if is_last && shard_lm_head {
        let hk = store
            .resolve_key(&["head.weight", "lm_head.weight"])
            .ok_or_else(|| anyhow::anyhow!("missing head/lm_head"))?;
        let hm = store
            .meta(&hk)
            .ok_or_else(|| anyhow::anyhow!("missing head/lm_head metadata '{hk}'"))?;
        if !hm.shape[0].is_multiple_of(tp) {
            bail!(
                "DeepSeek-V4.1 '{hk}' vocab rows={} is not divisible by tp={tp}",
                hm.shape[0]
            );
        }
        let vc = hm.shape[0] / tp;
        let h_raw = store.read_tensor(&hk)?;
        let h_eb = hm.dtype.elem_bytes();
        let sub_threads = (packer_threads() / tp).max(1);
        let per_rank: Vec<Vec<u8>> = std::thread::scope(|s| -> Result<Vec<Vec<u8>>> {
            let mut handles = Vec::with_capacity(tp);
            for r in 0..tp {
                let sl = row_slice_bytes(&h_raw, &hm.shape, h_eb, r * vc, vc)?;
                let dt = hm.dtype;
                handles.push(
                    s.spawn(move || parallel_bytes_to_fp16_with_threads(dt, sl, sub_threads)),
                );
            }
            let mut out = Vec::with_capacity(tp);
            for h in handles {
                out.push(
                    h.join()
                        .map_err(|_| anyhow::anyhow!("v41 lm_head worker panicked"))??,
                );
            }
            Ok(out)
        })?;
        let head_entry = PreparedShardedEntry {
            name: "lm_head.weight".to_string(),
            dtype: "fp16",
            layout: "row_major",
            shape: vec![vc as i64, hm.shape[1] as i64],
            per_rank,
        };
        write_sharded_entries_parallel(&mut writers, &[head_entry], opts.checksum)?;
        store.release_shard(&hk);
    }

    let stats = finalize_and_verify(writers, opts.skip_verify)?;
    let copied = copy_support_files_with_compat(model_dir, out_dir)?;
    let total_disk: u64 = stats.iter().map(|s| s.file_bytes).sum();
    let arena_bytes = stats.first().map_or(0, |s| s.arena_bytes);
    let replicated_bytes = stats.first().map_or(0, |s| s.replicated_bytes);
    let elapsed_s = t0.elapsed().as_secs_f64();

    let stage_meta = json!({
        "model_arch": arch,
        "model_dir": model_dir.display().to_string(),
        "pp_size": pp,
        "tp_size": tp,
        "pp_stage": stage,
        "pp_partition": pp_counts,
        "start_layer": start_layer,
        "end_layer": end_layer,
        "num_experts": num_experts,
        "dedup_replicated": opts.dedup_replicated,
        "shard_lm_head": shard_lm_head,
        "total_disk_bytes": total_disk,
        "pack_elapsed_s": (elapsed_s * 1000.0).round() / 1000.0,
        "copied_files": copied,
    });
    fs::write(
        out_dir.join("stage_info.json"),
        serde_json::to_vec_pretty(&stage_meta)?,
    )?;

    // Optional paired DSpark5 sidecar packing (placed in sibling `dsv41_dspark` directory).
    let mut has_dspark = false;
    if let Some(ref dspark_src) = opts.dspark_dir {
        let dspark_out = out_dir
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map_or_else(|| out_dir.join("dsv41_dspark"), |p| p.join("dsv41_dspark"));
        pack_deepseek_v41_dspark(
            dspark_src,
            &dspark_out,
            &DsparkPackOptions {
                tp_size: tp,
                embed_from: Some(model_dir.to_path_buf()),
                dedup_replicated: opts.dedup_replicated,
                checksum: opts.checksum,
                skip_verify: opts.skip_verify,
            },
        )?;
        has_dspark = true;
    }

    Ok(PackSummary {
        out_dir: out_dir.to_path_buf(),
        model_arch: arch,
        tp_size: tp,
        pp_size: pp,
        total_disk_bytes: total_disk,
        arena_bytes,
        replicated_bytes,
        elapsed_s,
        has_mtp: has_dspark,
        has_dflash2: false,
    })
}

#[cfg(test)]
#[path = "pack_dsv41_tests.rs"]
pub(crate) mod tests;
