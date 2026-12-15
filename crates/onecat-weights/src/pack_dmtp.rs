// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Standalone pure-Rust DMTP sidecar packer (`Qwen4-35B-A3B-dmtp`, `Flash-Next-MTP`).

use std::path::Path;

use anyhow::{Result, bail};

use super::{
    OnecwTensorSink, Shard2d, emit_2d, emit_fused_gu_2d, emit_rank, emit_rep_raw, join_pfx, opt_u,
    read_json, read_st_fp16, validate_writers,
};
use crate::pack_ops::deinterleave_q_and_gate;
use crate::st_reader::RawSafetensorsStore;

/// Parsed specification for a standalone DMTP directory (`Qwen4-35B-A3B-dmtp`, `Flash-Next-MTP`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DmtpSpec {
    pub prefix: String,
    pub num_layers: usize,
    pub num_steps: usize,
    pub use_hc: bool,
    pub hidden_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub attn_output_gate: bool,
}

/// Detects a standalone DMTP directory (`Qwen4-35B-A3B-dmtp`, `Flash-Next-MTP-BF16`).
pub fn detect_dmtp_source(path: &Path) -> Result<Option<DmtpSpec>> {
    let Ok(store) = RawSafetensorsStore::open(path) else {
        return Ok(None);
    };
    let Some(prefix) = ["", "mtp", "model.mtp", "model", "model.language_model.mtp"]
        .into_iter()
        .find(|&p| {
            store.has(&join_pfx(p, "layers.0.self_attn.q_proj.weight"))
                && (store.has(&join_pfx(p, "fc_embedding.weight"))
                    || store.has(&join_pfx(p, "fc.weight"))
                    || store.has(&join_pfx(p, "pre_fc_norm_embedding.weight")))
        })
    else {
        return Ok(None);
    };
    let mut num_layers = 0usize;
    while store.has(&join_pfx(
        prefix,
        &format!("layers.{num_layers}.self_attn.q_proj.weight"),
    )) {
        num_layers += 1;
    }
    let cfg = read_json(&path.join("config.json")).ok();
    let root = cfg.as_ref().map(|c| c.get("text_config").unwrap_or(c));
    let ropt = |k| root.and_then(|r| opt_u(r, k));
    let dim0 = |s| {
        store
            .meta(&join_pfx(prefix, s))
            .and_then(|m| m.shape.first().copied())
    };
    let hidden_size = ropt("hidden_size")
        .or_else(|| dim0("fc_embedding.weight").or_else(|| dim0("fc.weight")))
        .ok_or_else(|| anyhow::anyhow!("cannot determine DMTP hidden_size"))?;
    let q_rows = dim0("layers.0.self_attn.q_proj.weight").unwrap_or(0);
    let k_rows = dim0("layers.0.self_attn.k_proj.weight").unwrap_or(0);
    let head_dim = ropt("head_dim")
        .or_else(|| dim0("layers.0.self_attn.q_norm.weight"))
        .unwrap_or(128);
    let num_heads =
        ropt("num_attention_heads").unwrap_or_else(|| (hidden_size / head_dim.max(1)).max(1));
    let num_kv_heads =
        ropt("num_key_value_heads").unwrap_or_else(|| (k_rows / head_dim.max(1)).max(1));
    let num_steps = ropt("num_nextn_predict_layers")
        .or_else(|| ropt("mtp_num_hidden_layers"))
        .or_else(|| ropt("num_mtp_layers"))
        .unwrap_or(num_layers)
        .max(num_layers);
    let use_hc = store.has(&join_pfx(prefix, "fc_embedding.weight"))
        && (store.has(&join_pfx(
            prefix,
            "layers.0.attn_hyper_connection.hc_norm.weight",
        )) || store.has(&join_pfx(prefix, "hyper_connection_mixer.hc_norm.weight")));
    Ok(Some(DmtpSpec {
        prefix: prefix.to_string(),
        num_layers,
        num_steps,
        use_hc,
        hidden_size,
        num_heads,
        num_kv_heads,
        head_dim,
        attn_output_gate: q_rows == 2 * num_heads * head_dim,
    }))
}

fn open_dmtp(path: &Path) -> Result<(RawSafetensorsStore, DmtpSpec)> {
    let spec = detect_dmtp_source(path)?.ok_or_else(|| {
        anyhow::anyhow!("'{}' is not a recognized DMTP directory", path.display())
    })?;
    Ok((RawSafetensorsStore::open(path)?, spec))
}

/// Emits replicated DMTP tensors (`mtp.config_meta`, `fc*`, norms, HC mixers, optional indexers).
pub fn pack_dmtp_replicated_phase<W: OnecwTensorSink>(
    p: &Path,
    ws: &mut [W],
    tp: usize,
) -> Result<DmtpSpec> {
    validate_writers(ws, tp)?;
    let (store, spec) = open_dmtp(p)?;
    emit_dmtp_replicated(&store, &spec, ws)?;
    Ok(spec)
}

/// Emits TP-sharded DMTP tensors (`q/q_gate/k/v/o_proj`, fused `gate_up_proj`, `down_proj`).
pub fn pack_dmtp_sharded_phase<W: OnecwTensorSink>(
    p: &Path,
    ws: &mut [W],
    tp: usize,
) -> Result<DmtpSpec> {
    validate_writers(ws, tp)?;
    let (store, spec) = open_dmtp(p)?;
    emit_dmtp_sharded(&store, &spec, ws, tp)?;
    Ok(spec)
}

/// Packs a complete standalone DMTP directory (replicated + sharded phases) into `out_writers`.
pub fn pack_dmtp_sidecar<W: OnecwTensorSink>(
    p: &Path,
    ws: &mut [W],
    tp: usize,
) -> Result<DmtpSpec> {
    validate_writers(ws, tp)?;
    let (store, spec) = open_dmtp(p)?;
    emit_dmtp_replicated(&store, &spec, ws)?;
    emit_dmtp_sharded(&store, &spec, ws, tp)?;
    Ok(spec)
}

fn emit_dmtp_replicated<W: OnecwTensorSink>(
    store: &RawSafetensorsStore,
    spec: &DmtpSpec,
    ws: &mut [W],
) -> Result<()> {
    let meta = [
        spec.num_steps as i32,
        spec.num_layers as i32,
        i32::from(spec.use_hc),
        spec.hidden_size as i32,
    ];
    let mb: Vec<u8> = meta.iter().flat_map(|v| v.to_le_bytes()).collect();
    emit_rep_raw(ws, "mtp.config_meta", &mb, "int32", vec![meta.len() as i64])?;
    let mut emit_opt = |rel: &str| -> Result<()> {
        let src = join_pfx(&spec.prefix, rel);
        if store.has(&src) {
            let (fp16, sh) = read_st_fp16(store, &src)?;
            let s64 = sh.iter().map(|&d| d as i64).collect();
            emit_rep_raw(ws, &format!("mtp.{rel}"), &fp16, "fp16", s64)?;
        }
        Ok(())
    };
    const TOP: [&str; 7] = [
        "pre_fc_norm_embedding.weight",
        "pre_fc_norm_hidden.weight",
        "fc_embedding.weight",
        "fc_hidden.weight",
        "fc.weight",
        "norm.weight",
        "shared_head.norm.weight",
    ];
    for rel in TOP {
        emit_opt(rel)?;
    }
    if spec.use_hc {
        for sub in ["hc_norm", "input_mix_weight_down", "input_mix_weight_up"] {
            emit_opt(&format!("hyper_connection_mixer.{sub}.weight"))?;
        }
    }
    const HC_SUB: [&str; 4] = [
        "hc_norm",
        "input_mix_weight_down",
        "input_mix_weight_up",
        "block_inject_weight",
    ];
    const L_OPT: [&str; 9] = [
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
        "self_attn.indexer.index_qk_proj.weight",
        "self_attn.indexer.q_layernorm.weight",
        "self_attn.indexer.k_layernorm.weight",
        "mlp.gate.weight",
        "mlp.shared_expert_gate.weight",
    ];
    for d in 0..spec.num_layers {
        let lp = format!("layers.{d}");
        if spec.use_hc {
            for hc in ["attn_hyper_connection", "mlp_hyper_connection"] {
                for sub in HC_SUB {
                    emit_opt(&format!("{lp}.{hc}.{sub}.weight"))?;
                }
            }
        }
        for sub in L_OPT {
            emit_opt(&format!("{lp}.{sub}"))?;
        }
    }
    Ok(())
}

fn emit_dmtp_sharded<W: OnecwTensorSink>(
    store: &RawSafetensorsStore,
    spec: &DmtpSpec,
    ws: &mut [W],
    tp: usize,
) -> Result<()> {
    let (p, kv) = (&spec.prefix, Shard2d::Kv(spec.num_kv_heads, spec.head_dim));
    for d in 0..spec.num_layers {
        let lp = format!("layers.{d}");
        let (q, qs) = read_st_fp16(
            store,
            &join_pfx(p, &format!("{lp}.self_attn.q_proj.weight")),
        )?;
        if spec.attn_output_gate {
            if !spec.num_heads.is_multiple_of(tp) {
                bail!("DMTP num_heads {} not divisible by tp={tp}", spec.num_heads);
            }
            let (lh, rb) = (spec.num_heads / tp, qs[1] * 2);
            let (qr, chunk) = (lh * spec.head_dim, lh * 2 * spec.head_dim * rb);
            for (r, w) in ws.iter_mut().enumerate() {
                let sl = &q[r * chunk..(r + 1) * chunk];
                let (qo, qg) = deinterleave_q_and_gate(sl, lh, spec.head_dim, rb)?;
                emit_rank(
                    w,
                    &format!("mtp.{lp}.self_attn.q_proj.weight"),
                    &qo,
                    qr,
                    qs[1],
                )?;
                emit_rank(
                    w,
                    &format!("mtp.{lp}.self_attn.q_gate_proj.weight"),
                    &qg,
                    qr,
                    qs[1],
                )?;
            }
        } else {
            emit_2d(
                ws,
                &format!("mtp.{lp}.self_attn.q_proj.weight"),
                &q,
                &qs,
                Shard2d::Axis0,
                tp,
            )?;
        }
        for (sub, mode) in [
            ("self_attn.k_proj.weight", kv),
            ("self_attn.v_proj.weight", kv),
            ("self_attn.o_proj.weight", Shard2d::Axis1),
        ] {
            let (raw, sh) = read_st_fp16(store, &join_pfx(p, &format!("{lp}.{sub}")))?;
            emit_2d(ws, &format!("mtp.{lp}.{sub}"), &raw, &sh, mode, tp)?;
        }
        emit_dmtp_mlp(
            store,
            p,
            &format!("{lp}.mlp"),
            &format!("mtp.{lp}.mlp"),
            ws,
            tp,
        )?;
        let (ss, sd) = (
            format!("{lp}.mlp.shared_expert"),
            format!("mtp.{lp}.mlp.shared_expert"),
        );
        if store.has(&join_pfx(p, &format!("{ss}.gate_proj.weight"))) {
            emit_dmtp_mlp(store, p, &ss, &sd, ws, tp)?;
        }
    }
    for sub in ["lm_head.weight", "shared_head.head.weight"] {
        let sk = join_pfx(p, sub);
        if store.has(&sk) {
            let (raw, sh) = read_st_fp16(store, &sk)?;
            emit_2d(ws, &format!("mtp.{sub}"), &raw, &sh, Shard2d::Axis0, tp)?;
        }
    }
    Ok(())
}

fn emit_dmtp_mlp<W: OnecwTensorSink>(
    store: &RawSafetensorsStore,
    pfx: &str,
    src: &str,
    dst: &str,
    ws: &mut [W],
    tp: usize,
) -> Result<()> {
    let gu_k = join_pfx(pfx, &format!("{src}.gate_up_proj.weight"));
    let gu_dst = format!("{dst}.gate_up_proj.weight");
    if store.has(&gu_k) {
        let (gu, gus) = read_st_fp16(store, &gu_k)?;
        if gus.len() != 2 || !gus[0].is_multiple_of(2) {
            bail!("unexpected DMTP gate_up_proj shape {gus:?}");
        }
        let (hr, cols) = (gus[0] / 2, gus[1]);
        let hb = hr * cols * 2;
        emit_fused_gu_2d(
            ws,
            &gu_dst,
            &gu[..hb],
            &[hr, cols],
            &gu[hb..],
            &[hr, cols],
            tp,
        )?;
    } else if store.has(&join_pfx(pfx, &format!("{src}.gate_proj.weight"))) {
        let (g, gs) = read_st_fp16(store, &join_pfx(pfx, &format!("{src}.gate_proj.weight")))?;
        let (u, us) = read_st_fp16(store, &join_pfx(pfx, &format!("{src}.up_proj.weight")))?;
        emit_fused_gu_2d(ws, &gu_dst, &g, &gs, &u, &us, tp)?;
    } else {
        return Ok(());
    }
    let (dn, dns) = read_st_fp16(store, &join_pfx(pfx, &format!("{src}.down_proj.weight")))?;
    emit_2d(
        ws,
        &format!("{dst}.down_proj.weight"),
        &dn,
        &dns,
        Shard2d::Axis1,
        tp,
    )
}
