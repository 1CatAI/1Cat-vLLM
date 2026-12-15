// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Hybrid GDN (`linear_attention`) and embedded MTP helpers for WNA16 packing.

use anyhow::{Context, Result, bail};
use serde_json::Value;

use super::layers::{pack_wna16_gate_up, pack_wna16_qkv};
use super::{
    add_fp16_sharded, emit_rep_fp16_all, for_each_rank_parallel, pack_wna16_col_sharded,
    read_fp16_row_slice,
};
use crate::gguf_dequant::f32_to_f16;
use crate::hf_linear::{RankCtx, slice_gdn_qkv_rows};
use crate::onecw_writer::OnecwWriter;
use crate::pack_ops::{bytes_to_f32, bytes_to_fp16, concat_rows};
use crate::pack_wna16::{
    Wna16Config, Wna16Linear, Wna16Method, concat_wna16, dequant_wna16_to_f32, emit_wna16,
    extract_wna16_linear,
};
use crate::safetensors::SafetensorsSource;
use crate::source::WeightSource;

pub(super) fn has_wna16_or_dense_linear(src: &SafetensorsSource, hf_prefix: &str) -> bool {
    src.meta(&format!("{hf_prefix}.qweight")).is_some()
        || src.meta(&format!("{hf_prefix}.weight_packed")).is_some()
        || src.meta(&format!("{hf_prefix}.weight")).is_some()
}

pub(super) fn detect_wna16_hf_prefix(src: &SafetensorsSource) -> &'static str {
    let names = src.tensor_names();
    for (needle, prefix) in [
        ("model.language_model.layers.", "model.language_model"),
        ("language_model.model.layers.", "language_model.model"),
        ("model.layers.", "model"),
    ] {
        if names.iter().any(|n| n.starts_with(needle)) {
            return prefix;
        }
    }
    "model"
}

pub(super) fn detect_wna16_mtp_prefix(src: &SafetensorsSource) -> Option<&'static str> {
    ["mtp", "model.mtp"]
        .into_iter()
        .find(|cand| has_wna16_or_dense_linear(src, &format!("{cand}.fc")))
}

pub(super) fn resolve_wna16_layer_types(
    text: &Value,
    src: &SafetensorsSource,
    prefix: &str,
    num_layers: usize,
) -> Result<Vec<bool>> {
    if let Some(arr) = text.get("layer_types").and_then(Value::as_array) {
        if arr.len() != num_layers {
            bail!(
                "WNA16 layer_types len {} != num_hidden_layers {num_layers}",
                arr.len()
            );
        }
        return Ok(arr
            .iter()
            .map(|v| matches!(v.as_str(), Some("linear_attention" | "gdn")))
            .collect());
    }
    let has_gdn = src
        .meta(&format!("{prefix}.layers.0.linear_attn.conv1d.weight"))
        .is_some()
        || has_wna16_or_dense_linear(src, &format!("{prefix}.layers.0.linear_attn.in_proj_qkv"));
    if !has_gdn {
        return Ok(vec![false; num_layers]);
    }
    let interval = text
        .get("full_attention_interval")
        .and_then(Value::as_u64)
        .map(|x| x as usize)
        .unwrap_or(4)
        .max(1);
    Ok((0..num_layers).map(|i| (i + 1) % interval != 0).collect())
}

pub(super) fn resolve_wna16_attn_output_gate(
    text: &Value,
    src: &SafetensorsSource,
    prefix: &str,
    is_linear_layer: &[bool],
    num_heads: usize,
    head_dim: usize,
    cfg: &Wna16Config,
) -> bool {
    if let Some(v) = text.get("attn_output_gate").and_then(Value::as_bool) {
        return v;
    }
    let Some(full_idx) = is_linear_layer.iter().position(|&lin| !lin) else {
        return false;
    };
    let expected = 2 * num_heads * head_dim;
    let base = format!("{prefix}.layers.{full_idx}.self_attn.q_proj");
    if let Some(m) = src.meta(&format!("{base}.weight_packed")) {
        return m.shape.first().copied() == Some(expected);
    }
    if let Some(m) = src.meta(&format!("{base}.qweight"))
        && m.shape.len() == 2
    {
        return match cfg.method {
            Wna16Method::Awq => m.shape[1] * 8 == expected,
            Wna16Method::Gptq => m.shape[1] == expected,
            Wna16Method::CompressedTensors => m.shape[0] == expected,
        };
    }
    if let Some(m) = src.meta(&format!("{base}.weight")) {
        return m.shape.first().copied() == Some(expected);
    }
    false
}

fn wna16_linear_compatible(a: &Wna16Linear, b: &Wna16Linear) -> bool {
    a.k == b.k
        && a.bits == b.bits
        && a.group_size == b.group_size
        && a.dtype_str == b.dtype_str
        && a.qzeros.is_some() == b.qzeros.is_some()
}

fn dequant_wna16_to_fp16_bytes(w: &Wna16Linear) -> Vec<u8> {
    let f32s = dequant_wna16_to_f32(w);
    let mut out = Vec::with_capacity(f32s.len() * 2);
    for v in f32s {
        out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
    }
    out
}

fn slice_gdn_wna16_for_rank(
    qkv: &Wna16Linear,
    key_dim: usize,
    val_dim: usize,
    rank: usize,
    tp_size: usize,
) -> Result<Wna16Linear> {
    let kl = key_dim / tp_size;
    let vl = val_dim / tp_size;
    let q = qkv.slice_rows(rank * kl, kl)?;
    let k = qkv.slice_rows(key_dim + rank * kl, kl)?;
    let v = qkv.slice_rows(2 * key_dim + rank * vl, vl)?;
    concat_wna16(&[&q, &k, &v])
}

#[allow(clippy::too_many_arguments)]
pub(super) fn pack_wna16_gdn_layer(
    writers: &mut [OnecwWriter],
    src: &SafetensorsSource,
    cfg: &Wna16Config,
    lp: &str,
    layer: usize,
    key_dim: usize,
    val_dim: usize,
    linear_v_heads: usize,
    prepack_qpn: bool,
) -> Result<()> {
    let tp_size = writers.len();
    if !key_dim.is_multiple_of(tp_size)
        || !val_dim.is_multiple_of(tp_size)
        || !linear_v_heads.is_multiple_of(tp_size)
    {
        bail!(
            "WNA16 GDN dims (key_dim={key_dim}, val_dim={val_dim}, v_heads={linear_v_heads}) not divisible by tp={tp_size}"
        );
    }
    let nv_local = linear_v_heads / tp_size;

    // 1. Depthwise causal conv1d weight (and optional bias)
    let conv_key = format!("{lp}.linear_attn.conv1d.weight");
    let conv_meta = src
        .meta(&conv_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{conv_key}'"))?;
    let conv_tail: Vec<i64> = if conv_meta.shape.len() == 3 && conv_meta.shape[1] == 1 {
        vec![conv_meta.shape[2] as i64]
    } else {
        conv_meta.shape[1..].iter().map(|&d| d as i64).collect()
    };
    let bias_key = format!("{lp}.linear_attn.conv1d.bias");
    let has_conv_bias = src.meta(&bias_key).is_some();

    for_each_rank_parallel(writers, |rank, writer| {
        let ctx = RankCtx {
            rank,
            tp_size,
            prepack_qpn2: prepack_qpn,
        };
        let (conv_raw, conv_rows, conv_dt) =
            slice_gdn_qkv_rows(src, &conv_key, key_dim, val_dim, ctx)?;
        let conv_f16 = bytes_to_fp16(conv_dt, &conv_raw).with_context(|| {
            format!("failed to convert '{conv_key}' (dtype={conv_dt:?}) to FP16")
        })?;
        let mut shape = vec![conv_rows as i64];
        shape.extend_from_slice(&conv_tail);
        add_fp16_sharded(
            writer,
            format!("layers.{layer}.linear_attn.conv1d.weight"),
            &conv_f16,
            shape,
        )?;
        if has_conv_bias {
            let (b_raw, b_rows, b_dt) = slice_gdn_qkv_rows(src, &bias_key, key_dim, val_dim, ctx)?;
            let b_f16 = bytes_to_fp16(b_dt, &b_raw).with_context(|| {
                format!("failed to convert '{bias_key}' (dtype={b_dt:?}) to FP16")
            })?;
            add_fp16_sharded(
                writer,
                format!("layers.{layer}.linear_attn.conv1d.bias"),
                &b_f16,
                vec![b_rows as i64],
            )?;
        }
        for field in ["A_log", "dt_bias"] {
            let key = format!("{lp}.linear_attn.{field}");
            let meta = src
                .meta(&key)
                .ok_or_else(|| anyhow::anyhow!("missing '{key}'"))?;
            let raw = src.read_row_slice(&key, rank * nv_local, nv_local)?;
            let f32_bytes = bytes_to_f32(meta.dtype, &raw).with_context(|| {
                format!("failed to convert '{key}' (dtype={:?}) to FP32", meta.dtype)
            })?;
            writer.add_tensor(
                format!("layers.{layer}.linear_attn.{field}"),
                Some(&f32_bytes),
                "fp32",
                "row_major",
                vec![nv_local as i64],
                f32_bytes.len() as u64,
                false,
                1.0,
                false,
            )?;
        }
        Ok(())
    })?;

    // 2. in_proj_qkv + in_proj_z (fuse into `in_proj_qkvz` when formats match, else emit separate)
    pack_wna16_gdn_qkvz(writers, src, cfg, lp, layer, key_dim, val_dim, prepack_qpn)?;

    // 3. in_proj_b + in_proj_a -> fused FP16 `in_proj_ba` (enables SM70 ba_tail fusion)
    pack_wna16_gdn_ba(writers, src, cfg, lp, layer, nv_local)?;

    // 4. Row-parallel `out_proj` (sharded along K)
    pack_wna16_col_sharded(
        writers,
        src,
        cfg,
        &format!("{lp}.linear_attn.out_proj"),
        &format!("layers.{layer}.linear_attn.out_proj"),
        prepack_qpn,
    )
}

#[allow(clippy::too_many_arguments)]
fn pack_wna16_gdn_qkvz(
    writers: &mut [OnecwWriter],
    src: &SafetensorsSource,
    cfg: &Wna16Config,
    lp: &str,
    layer: usize,
    key_dim: usize,
    val_dim: usize,
    prepack_qpn: bool,
) -> Result<()> {
    let tp_size = writers.len();
    let qkv_p = format!("{lp}.linear_attn.in_proj_qkv");
    let z_p = format!("{lp}.linear_attn.in_proj_z");
    let qkv_w = extract_wna16_linear(src, &qkv_p, cfg)?;
    let z_w = extract_wna16_linear(src, &z_p, cfg)?;
    let expected_qkv_n = 2 * key_dim + val_dim;

    match (qkv_w, z_w) {
        (Some(qkv), Some(z)) => {
            if qkv.n != expected_qkv_n || z.n != val_dim {
                bail!(
                    "WNA16 GDN layer {layer} shape mismatch: in_proj_qkv N={} (expected {expected_qkv_n}), in_proj_z N={} (expected {val_dim})",
                    qkv.n,
                    z.n
                );
            }
            let vl = val_dim / tp_size;
            if wna16_linear_compatible(&qkv, &z) {
                for_each_rank_parallel(writers, |rank, writer| {
                    let qkv_r = slice_gdn_wna16_for_rank(&qkv, key_dim, val_dim, rank, tp_size)?;
                    let z_r = z.slice_rows(rank * vl, vl)?;
                    let fused = concat_wna16(&[&qkv_r, &z_r])?;
                    emit_wna16(
                        writer,
                        &format!("layers.{layer}.linear_attn.in_proj_qkvz"),
                        &fused,
                        prepack_qpn,
                    )
                })
            } else {
                for_each_rank_parallel(writers, |rank, writer| {
                    let qkv_r = slice_gdn_wna16_for_rank(&qkv, key_dim, val_dim, rank, tp_size)?;
                    let z_r = z.slice_rows(rank * vl, vl)?;
                    emit_wna16(
                        writer,
                        &format!("layers.{layer}.linear_attn.in_proj_qkv"),
                        &qkv_r,
                        prepack_qpn,
                    )?;
                    emit_wna16(
                        writer,
                        &format!("layers.{layer}.linear_attn.in_proj_z"),
                        &z_r,
                        prepack_qpn,
                    )
                })
            }
        }
        (None, None) => {
            let (qk, zk) = (format!("{qkv_p}.weight"), format!("{z_p}.weight"));
            let qm = src
                .meta(&qk)
                .ok_or_else(|| anyhow::anyhow!("missing '{qk}'"))?;
            let zm = src
                .meta(&zk)
                .ok_or_else(|| anyhow::anyhow!("missing '{zk}'"))?;
            if qm.shape.len() != 2 || zm.shape.len() != 2 || qm.shape[1] != zm.shape[1] {
                bail!(
                    "WNA16 dense GDN layer {layer} shape mismatch: '{qk}' {:?} vs '{zk}' {:?}",
                    qm.shape,
                    zm.shape
                );
            }
            let (cols, vl) = (qm.shape[1], val_dim / tp_size);
            for_each_rank_parallel(writers, |rank, writer| {
                let ctx = RankCtx {
                    rank,
                    tp_size,
                    prepack_qpn2: prepack_qpn,
                };
                let (qr, q_rows, q_dt) = slice_gdn_qkv_rows(src, &qk, key_dim, val_dim, ctx)?;
                let q_f16 = bytes_to_fp16(q_dt, &qr).with_context(|| {
                    format!("failed to convert '{qk}' (dtype={q_dt:?}) to FP16")
                })?;
                let z_f16 = read_fp16_row_slice(src, &zk, rank * vl, vl)?;
                let fused = concat_rows(&[&q_f16, &z_f16]);
                add_fp16_sharded(
                    writer,
                    format!("layers.{layer}.linear_attn.in_proj_qkvz.weight"),
                    &fused,
                    vec![(q_rows + vl) as i64, cols as i64],
                )
            })
        }
        (qkv_opt, z_opt) => {
            let vl = val_dim / tp_size;
            if let Some(qkv) = qkv_opt {
                if qkv.n != expected_qkv_n {
                    bail!(
                        "WNA16 GDN '{qkv_p}' N={} != expected {expected_qkv_n}",
                        qkv.n
                    );
                }
                for_each_rank_parallel(writers, |rank, writer| {
                    let qkv_r = slice_gdn_wna16_for_rank(&qkv, key_dim, val_dim, rank, tp_size)?;
                    emit_wna16(
                        writer,
                        &format!("layers.{layer}.linear_attn.in_proj_qkv"),
                        &qkv_r,
                        prepack_qpn,
                    )
                })?;
            } else {
                let qk = format!("{qkv_p}.weight");
                let cols = src
                    .meta(&qk)
                    .ok_or_else(|| anyhow::anyhow!("missing '{qk}'"))?
                    .shape[1];
                for_each_rank_parallel(writers, |rank, writer| {
                    let ctx = RankCtx {
                        rank,
                        tp_size,
                        prepack_qpn2: prepack_qpn,
                    };
                    let (qr, q_rows, q_dt) = slice_gdn_qkv_rows(src, &qk, key_dim, val_dim, ctx)?;
                    let q_f16 = bytes_to_fp16(q_dt, &qr)?;
                    add_fp16_sharded(
                        writer,
                        format!("layers.{layer}.linear_attn.in_proj_qkv.weight"),
                        &q_f16,
                        vec![q_rows as i64, cols as i64],
                    )
                })?;
            }
            if let Some(z) = z_opt {
                if z.n != val_dim {
                    bail!("WNA16 GDN '{z_p}' N={} != expected {val_dim}", z.n);
                }
                for_each_rank_parallel(writers, |rank, writer| {
                    emit_wna16(
                        writer,
                        &format!("layers.{layer}.linear_attn.in_proj_z"),
                        &z.slice_rows(rank * vl, vl)?,
                        prepack_qpn,
                    )
                })?;
            } else {
                let zk = format!("{z_p}.weight");
                let cols = src
                    .meta(&zk)
                    .ok_or_else(|| anyhow::anyhow!("missing '{zk}'"))?
                    .shape[1];
                for_each_rank_parallel(writers, |rank, writer| {
                    let z_f16 = read_fp16_row_slice(src, &zk, rank * vl, vl)?;
                    add_fp16_sharded(
                        writer,
                        format!("layers.{layer}.linear_attn.in_proj_z.weight"),
                        &z_f16,
                        vec![vl as i64, cols as i64],
                    )
                })?;
            }
            Ok(())
        }
    }
}

fn pack_wna16_gdn_ba(
    writers: &mut [OnecwWriter],
    src: &SafetensorsSource,
    cfg: &Wna16Config,
    lp: &str,
    layer: usize,
    nv_local: usize,
) -> Result<()> {
    let b_p = format!("{lp}.linear_attn.in_proj_b");
    let a_p = format!("{lp}.linear_attn.in_proj_a");
    let b_w = extract_wna16_linear(src, &b_p, cfg)?;
    let a_w = extract_wna16_linear(src, &a_p, cfg)?;
    let hidden = if let Some(ref b) = b_w {
        b.k
    } else {
        let bk = format!("{b_p}.weight");
        src.meta(&bk)
            .ok_or_else(|| anyhow::anyhow!("missing '{bk}'"))?
            .shape[1]
    };
    let (bk, ak) = (format!("{b_p}.weight"), format!("{a_p}.weight"));
    for_each_rank_parallel(writers, |rank, writer| {
        let bf = match b_w.as_ref() {
            Some(w) => dequant_wna16_to_fp16_bytes(&w.slice_rows(rank * nv_local, nv_local)?),
            None => read_fp16_row_slice(src, &bk, rank * nv_local, nv_local)?,
        };
        let af = match a_w.as_ref() {
            Some(w) => dequant_wna16_to_fp16_bytes(&w.slice_rows(rank * nv_local, nv_local)?),
            None => read_fp16_row_slice(src, &ak, rank * nv_local, nv_local)?,
        };
        let fused = concat_rows(&[&bf, &af]);
        add_fp16_sharded(
            writer,
            format!("layers.{layer}.linear_attn.in_proj_ba.weight"),
            &fused,
            vec![(2 * nv_local) as i64, hidden as i64],
        )
    })
}

pub(super) fn emit_wna16_mtp_replicated(
    writers: &mut [OnecwWriter],
    src: &SafetensorsSource,
    mp: &str,
) -> Result<()> {
    for rel in [
        "pre_fc_norm_embedding.weight",
        "pre_fc_norm_hidden.weight",
        "norm.weight",
        "layers.0.input_layernorm.weight",
        "layers.0.post_attention_layernorm.weight",
    ] {
        emit_rep_fp16_all(writers, src, &format!("{mp}.{rel}"), &format!("mtp.{rel}"))?;
    }
    for opt_rel in [
        "layers.0.self_attn.q_norm.weight",
        "layers.0.self_attn.k_norm.weight",
    ] {
        let key = format!("{mp}.{opt_rel}");
        if src.meta(&key).is_some() {
            emit_rep_fp16_all(writers, src, &key, &format!("mtp.{opt_rel}"))?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn pack_wna16_mtp_sharded(
    writers: &mut [OnecwWriter],
    src: &SafetensorsSource,
    cfg: &Wna16Config,
    mp: &str,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    attn_output_gate: bool,
    prepack_qpn: bool,
) -> Result<()> {
    pack_wna16_col_sharded(
        writers,
        src,
        cfg,
        &format!("{mp}.fc"),
        "mtp.fc",
        prepack_qpn,
    )?;
    let lp = format!("{mp}.layers.0");
    pack_wna16_qkv(
        writers,
        src,
        cfg,
        &lp,
        "mtp.layers.0.self_attn",
        num_heads,
        num_kv_heads,
        head_dim,
        attn_output_gate,
        prepack_qpn,
    )?;
    pack_wna16_col_sharded(
        writers,
        src,
        cfg,
        &format!("{lp}.self_attn.o_proj"),
        "mtp.layers.0.self_attn.o_proj",
        prepack_qpn,
    )?;
    pack_wna16_gate_up(writers, src, cfg, &lp, "mtp.layers.0.mlp", prepack_qpn)?;
    pack_wna16_col_sharded(
        writers,
        src,
        cfg,
        &format!("{lp}.mlp.down_proj"),
        "mtp.layers.0.mlp.down_proj",
        prepack_qpn,
    )
}

#[cfg(test)]
#[path = "pack_wna16_hybrid_tests.rs"]
mod tests;
