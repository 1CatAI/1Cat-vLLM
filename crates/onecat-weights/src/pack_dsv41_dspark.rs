// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Pure-Rust parallel DSpark5 3-layer speculative drafter `.1cw` packer.

use std::fs;
use std::path::Path;
use std::time::Instant;

use anyhow::{Result, bail};
use serde_json::Value;

use crate::auto_pack::PackSummary;
use crate::pack_dsv41::DsparkPackOptions;
use crate::pack_dsv41_layers::{
    Fp8Mode, PreparedShardedEntry, emit_fp8_linear, emit_mxfp4_experts_streaming, emit_rep_bytes,
    emit_rep_fp16, emit_rep_fp32, emit_shared_expert_fp8, finalize_and_verify,
    load_embed_tokens_fp16, write_sharded_entries_parallel,
};
use crate::pack_qwen4_aux::{row_slice_bytes, write_ranks_parallel};
use crate::st_reader::RawSafetensorsStore;
use crate::stream_writer::{
    StreamingOnecwWriter, bytes_to_bf16_raw, bytes_to_f32_raw, copy_support_files_with_compat,
};

/// Packs the DeepSeek-V4.1 DSpark5 3-layer speculative drafter into a TP-sharded `.1cw` sidecar.
pub fn pack_deepseek_v41_dspark(
    model_dir: &Path,
    out_dir: &Path,
    opts: &DsparkPackOptions,
) -> Result<PackSummary> {
    let t0 = Instant::now();
    fs::create_dir_all(out_dir)?;
    let cfg: Value = serde_json::from_str(&fs::read_to_string(model_dir.join("config.json"))?)?;
    let num_layers = cfg
        .get("num_hidden_layers")
        .and_then(Value::as_u64)
        .unwrap_or(3) as usize;
    let num_experts = cfg
        .get("dspark_n_routed_experts")
        .or_else(|| cfg.get("n_routed_experts"))
        .and_then(Value::as_u64)
        .unwrap_or(128) as usize;
    let tp = opts.tp_size;
    if !matches!(tp, 1 | 2 | 4 | 8) {
        bail!("DSpark5 packer requires tp_size in {{1, 2, 4, 8}} (got {tp})");
    }
    let arch = "DSparkDeepseekV41ForCausalLM";
    let last_l = num_layers.saturating_sub(1);

    let store = RawSafetensorsStore::open(model_dir)?;
    let mut writers: Vec<StreamingOnecwWriter> = (0..tp)
        .map(|r| {
            StreamingOnecwWriter::create(
                out_dir.join(format!("rank{r}.1cw")),
                r as u32,
                tp as u32,
                tp as u32,
                1,
                0,
                Some(0),
                Some(num_layers),
                arch,
                opts.dedup_replicated,
            )
        })
        .collect::<Result<Vec<_>>>()?;

    // Phase 1: Replicated
    if let Some(ref ef) = opts.embed_from {
        let (eb, esh) = load_embed_tokens_fp16(ef)?;
        emit_rep_bytes(
            &mut writers,
            "embed_tokens.weight",
            &eb,
            "fp16",
            "row_major",
            esh,
            opts.checksum,
        )?;
    }
    emit_fp8_linear(
        &mut writers,
        &store,
        "mtp.0.main_proj",
        "main_proj",
        Fp8Mode::Replicated,
        opts.checksum,
    )?;
    emit_rep_fp16(
        &mut writers,
        &store,
        "mtp.0.main_norm.weight",
        "main_norm.weight",
        opts.checksum,
    )?;
    let last_norm = format!("mtp.{last_l}.norm.weight");
    emit_rep_fp16(
        &mut writers,
        &store,
        &last_norm,
        "norm.weight",
        opts.checksum,
    )?;
    let m_emb = format!("mtp.{last_l}.markov_head.embed.weight");
    emit_rep_fp16(
        &mut writers,
        &store,
        &m_emb,
        "markov_embed.weight",
        opts.checksum,
    )?;

    for l in 0..num_layers {
        let sp = format!("mtp.{l}");
        let dp = format!("layers.{l}");
        for suffix in [
            "attn_norm.weight",
            "ffn_norm.weight",
            "attn.q_norm.weight",
            "attn.kv_norm.weight",
        ] {
            emit_rep_fp16(
                &mut writers,
                &store,
                &format!("{sp}.{suffix}"),
                &format!("{dp}.{suffix}"),
                opts.checksum,
            )?;
        }
        for hc in ["hc_attn", "hc_ffn"] {
            emit_rep_fp16(
                &mut writers,
                &store,
                &format!("{sp}.{hc}_fn"),
                &format!("{dp}.{hc}_fn.weight"),
                opts.checksum,
            )?;
            emit_rep_fp32(
                &mut writers,
                &store,
                &format!("{sp}.{hc}_base"),
                &format!("{dp}.{hc}_base"),
                opts.checksum,
            )?;
            emit_rep_fp32(
                &mut writers,
                &store,
                &format!("{sp}.{hc}_scale"),
                &format!("{dp}.{hc}_scale"),
                opts.checksum,
            )?;
        }
        emit_fp8_linear(
            &mut writers,
            &store,
            &format!("{sp}.attn.wq_a"),
            &format!("{dp}.attn.wq_a"),
            Fp8Mode::Replicated,
            opts.checksum,
        )?;
        emit_fp8_linear(
            &mut writers,
            &store,
            &format!("{sp}.attn.wkv"),
            &format!("{dp}.attn.wkv"),
            Fp8Mode::Replicated,
            opts.checksum,
        )?;
        emit_rep_fp16(
            &mut writers,
            &store,
            &format!("{sp}.ffn.gate.weight"),
            &format!("{dp}.ffn.gate.weight"),
            opts.checksum,
        )?;
        emit_rep_fp32(
            &mut writers,
            &store,
            &format!("{sp}.ffn.gate.bias"),
            &format!("{dp}.ffn.gate.bias"),
            opts.checksum,
        )?;
    }
    for w in &mut writers {
        w.finish_replicated_phase()?;
    }

    // Phase 2: Sharded (parallel FP8 single-read + pipelined MXFP4 expert streaming)
    for l in 0..num_layers {
        let sp = format!("mtp.{l}");
        let dp = format!("layers.{l}");
        emit_fp8_linear(
            &mut writers,
            &store,
            &format!("{sp}.attn.wq_b"),
            &format!("{dp}.attn.wq_b"),
            Fp8Mode::Col,
            opts.checksum,
        )?;
        emit_fp8_linear(
            &mut writers,
            &store,
            &format!("{sp}.attn.wo_a"),
            &format!("{dp}.attn.wo_a"),
            Fp8Mode::Col,
            opts.checksum,
        )?;
        emit_fp8_linear(
            &mut writers,
            &store,
            &format!("{sp}.attn.wo_b"),
            &format!("{dp}.attn.wo_b"),
            Fp8Mode::Row,
            opts.checksum,
        )?;
        let sk = format!("{sp}.attn.attn_sink");
        let sm = store
            .meta(&sk)
            .ok_or_else(|| anyhow::anyhow!("missing '{sk}'"))?;
        if !sm.shape[0].is_multiple_of(tp) {
            bail!(
                "DSpark5 '{sk}' dim0={} is not divisible by tp={tp}",
                sm.shape[0]
            );
        }
        let sc = sm.shape[0] / tp;
        let s_raw = store.read_tensor(&sk)?;
        let s_eb = sm.dtype.elem_bytes();
        let mut sink_ranks = Vec::with_capacity(tp);
        for r in 0..tp {
            let sl = row_slice_bytes(&s_raw, &sm.shape, s_eb, r * sc, sc)?;
            sink_ranks.push(bytes_to_f32_raw(sm.dtype, sl)?);
        }
        let sink_entry = PreparedShardedEntry {
            name: format!("{dp}.attn.attn_sink"),
            dtype: "fp32",
            layout: "row_major",
            shape: vec![sc as i64],
            per_rank: sink_ranks,
        };
        write_sharded_entries_parallel(&mut writers, &[sink_entry], opts.checksum)?;
        emit_shared_expert_fp8(&mut writers, &store, &sp, &dp, opts.checksum)?;
        emit_mxfp4_experts_streaming(&mut writers, &store, &sp, &dp, num_experts)?;
        write_ranks_parallel(&mut writers, |_r, w| w.flush_data())?;
    }

    // Vocab-sharded Markov transition head [vocab/tp, 256] BF16 (single read + parallel write)
    let mhk = format!("mtp.{last_l}.markov_head.head.weight");
    let mhm = store
        .meta(&mhk)
        .ok_or_else(|| anyhow::anyhow!("missing '{mhk}'"))?;
    if !mhm.shape[0].is_multiple_of(tp) {
        bail!(
            "DSpark5 '{mhk}' rows={} is not divisible by tp={tp}",
            mhm.shape[0]
        );
    }
    let vc = mhm.shape[0] / tp;
    let mh_raw = store.read_tensor(&mhk)?;
    let mh_eb = mhm.dtype.elem_bytes();
    let per_rank: Vec<Vec<u8>> = std::thread::scope(|s| -> Result<Vec<Vec<u8>>> {
        let mut handles = Vec::with_capacity(tp);
        for r in 0..tp {
            let sl = row_slice_bytes(&mh_raw, &mhm.shape, mh_eb, r * vc, vc)?;
            let dt = mhm.dtype;
            handles.push(s.spawn(move || bytes_to_bf16_raw(dt, sl)));
        }
        let mut out = Vec::with_capacity(tp);
        for h in handles {
            out.push(
                h.join()
                    .map_err(|_| anyhow::anyhow!("dspark markov_head worker panicked"))??,
            );
        }
        Ok(out)
    })?;
    let markov_entry = PreparedShardedEntry {
        name: "markov_head.weight".to_string(),
        dtype: "bf16",
        layout: "row_major",
        shape: vec![vc as i64, mhm.shape[1] as i64],
        per_rank,
    };
    write_sharded_entries_parallel(&mut writers, &[markov_entry], opts.checksum)?;

    let stats = finalize_and_verify(writers, opts.skip_verify)?;
    copy_support_files_with_compat(model_dir, out_dir)?;
    let total_disk: u64 = stats.iter().map(|s| s.file_bytes).sum();
    let arena_bytes = stats.first().map_or(0, |s| s.arena_bytes);
    let replicated_bytes = stats.first().map_or(0, |s| s.replicated_bytes);
    let elapsed_s = t0.elapsed().as_secs_f64();

    Ok(PackSummary {
        out_dir: out_dir.to_path_buf(),
        model_arch: arch.to_string(),
        tp_size: tp,
        pp_size: 1,
        total_disk_bytes: total_disk,
        arena_bytes,
        replicated_bytes,
        elapsed_s,
        has_mtp: true,
        has_dflash2: false,
    })
}
