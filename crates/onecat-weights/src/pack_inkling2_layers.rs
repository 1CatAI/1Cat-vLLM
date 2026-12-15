// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Inkling-2 & DSpark-7 TP-sharded layer, 3D MoE (NVFP4/MXFP8/Dense),
// and Markov head `.1cw` emission helpers.

use anyhow::{Result, bail};

use super::{
    DSparkSpec, Inkling2Spec, emit_rep_raw, f32_slice_to_bytes, load_fused_or_direct_fp16_parts,
};
use crate::gguf_dequant::f32_to_f16;
use crate::pack_ops::fp8_e4m3_to_f32;
use crate::st_reader::{RawSafetensorsStore, RawStDtype};
use crate::stream_writer::{
    StreamingOnecwWriter, bytes_to_bf16_raw, bytes_to_f32_raw, bytes_to_fp16_raw,
};

#[inline]
fn add_sharded(
    w: &mut StreamingOnecwWriter,
    name: impl Into<String>,
    bytes: &[u8],
    dtype: &str,
    layout: &str,
    shape: Vec<i64>,
) -> Result<()> {
    w.add_tensor(
        name,
        Some(bytes),
        dtype,
        layout,
        shape,
        bytes.len() as u64,
        false,
        1.0,
        false,
    )
}

fn shard_2d_rows_bytes(raw: &[u8], rows: usize, row_bytes: usize, tp: usize, r: usize) -> Vec<u8> {
    let local = rows / tp;
    let start = r * local * row_bytes;
    raw[start..start + local * row_bytes].to_vec()
}

fn shard_2d_cols_bytes(
    raw: &[u8],
    rows: usize,
    cols: usize,
    elem_b: usize,
    tp: usize,
    r: usize,
) -> Vec<u8> {
    let (dst_s, src_s) = ((cols / tp) * elem_b, cols * elem_b);
    let off = r * dst_s;
    let mut out = Vec::with_capacity(rows * dst_s);
    for row in 0..rows {
        out.extend_from_slice(&raw[row * src_s + off..row * src_s + off + dst_s]);
    }
    out
}

fn emit_sharded_fp16_dim0(
    store: &RawSafetensorsStore,
    writers: &mut [StreamingOnecwWriter],
    src_key: &str,
    dst_name: &str,
    tp: usize,
) -> Result<()> {
    let meta = store
        .meta(src_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{src_key}'"))?;
    if meta.shape.is_empty() {
        bail!("expected >=1D tensor for '{src_key}', got {:?}", meta.shape);
    }
    let rows = meta.shape[0];
    let tail: usize = meta.shape[1..].iter().product::<usize>().max(1);
    if !rows.is_multiple_of(tp) {
        bail!("'{src_key}' dim0={rows} not divisible by tp={tp}");
    }
    let fp16 = bytes_to_fp16_raw(meta.dtype, &store.read_tensor(src_key)?)?;
    let mut shape = vec![(rows / tp) as i64];
    shape.extend(meta.shape[1..].iter().map(|&d| d as i64));
    for (r, w) in writers.iter_mut().enumerate() {
        let chunk = shard_2d_rows_bytes(&fp16, rows, tail * 2, tp, r);
        add_sharded(w, dst_name, &chunk, "fp16", "row_major", shape.clone())?;
    }
    Ok(())
}

fn emit_sharded_fp16_2d(
    store: &RawSafetensorsStore,
    writers: &mut [StreamingOnecwWriter],
    src_key: &str,
    dst_name: &str,
    shard_dim: usize,
    tp: usize,
) -> Result<()> {
    let meta = store
        .meta(src_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{src_key}'"))?;
    if meta.shape.len() < 2 {
        bail!("expected >=2D tensor for '{src_key}', got {:?}", meta.shape);
    }
    let (rows, cols) = (meta.shape[0], meta.shape[1..].iter().product::<usize>());
    let fp16 = bytes_to_fp16_raw(meta.dtype, &store.read_tensor(src_key)?)?;
    if shard_dim == 0 {
        if !rows.is_multiple_of(tp) {
            bail!("'{src_key}' rows={rows} not divisible by tp={tp}");
        }
        let mut shape = vec![(rows / tp) as i64];
        shape.extend(meta.shape[1..].iter().map(|&d| d as i64));
        for (r, w) in writers.iter_mut().enumerate() {
            let chunk = shard_2d_rows_bytes(&fp16, rows, cols * 2, tp, r);
            add_sharded(w, dst_name, &chunk, "fp16", "row_major", shape.clone())?;
        }
    } else {
        if !cols.is_multiple_of(tp) {
            bail!("'{src_key}' cols={cols} not divisible by tp={tp}");
        }
        let shape = vec![rows as i64, (cols / tp) as i64];
        for (r, w) in writers.iter_mut().enumerate() {
            let chunk = shard_2d_cols_bytes(&fp16, rows, cols, 2, tp, r);
            add_sharded(w, dst_name, &chunk, "fp16", "row_major", shape.clone())?;
        }
    }
    Ok(())
}

/// De-interleaves `[E, 2*I, X]` (`2j`=gate, `2j+1`=up) into rank `r`'s `[E, 2*I/tp, X]` `[gate_r; up_r]`.
fn deinterleave_and_shard_w13(
    raw: &[u8],
    num_experts: usize,
    two_inter: usize,
    row_bytes: usize,
    tp: usize,
    r: usize,
) -> Vec<u8> {
    let local_inter = (two_inter / 2) / tp;
    let exp_stride = two_inter * row_bytes;
    let mut out = Vec::with_capacity(num_experts * 2 * local_inter * row_bytes);
    let (j0, j1) = (r * local_inter, (r + 1) * local_inter);
    for e in 0..num_experts {
        let base = e * exp_stride;
        for j in j0..j1 {
            let off = base + (2 * j) * row_bytes;
            out.extend_from_slice(&raw[off..off + row_bytes]);
        }
        for j in j0..j1 {
            let off = base + (2 * j + 1) * row_bytes;
            out.extend_from_slice(&raw[off..off + row_bytes]);
        }
    }
    out
}

fn shard_3d_last_bytes(
    raw: &[u8],
    e: usize,
    rows: usize,
    rb: usize,
    tp: usize,
    r: usize,
) -> Vec<u8> {
    let local_rb = rb / tp;
    let off = r * local_rb;
    let mut out = Vec::with_capacity(e * rows * local_rb);
    for idx in 0..(e * rows) {
        out.extend_from_slice(&raw[idx * rb + off..idx * rb + off + local_rb]);
    }
    out
}

/// Exact MXFP8 dequantization (`val = e4m3[code] * 2^(e8m0 - 127)` per 32 along K) -> FP16 bytes.
fn dequant_mxfp8_to_fp16(
    codes: &[u8],
    scales_e8m0: &[u8],
    total_rows: usize,
    k: usize,
) -> Result<Vec<u8>> {
    if !k.is_multiple_of(32) {
        bail!("MXFP8 dequant requires K divisible by 32, got K={k}");
    }
    let groups = k / 32;
    let mut out = Vec::with_capacity(total_rows * k * 2);
    for row in 0..total_rows {
        let c_row = &codes[row * k..(row + 1) * k];
        let s_row = &scales_e8m0[row * groups..(row + 1) * groups];
        for (g, &e8m0) in s_row.iter().enumerate() {
            let scale = match e8m0 {
                255 => f32::NAN,
                0 => f32::from_bits(1u32 << 22),
                v => f32::from_bits((v as u32) << 23),
            };
            for &code in &c_row[g * 32..(g + 1) * 32] {
                out.extend_from_slice(&f32_to_f16(fp8_e4m3_to_f32(code) * scale).to_le_bytes());
            }
        }
    }
    Ok(out)
}

fn compute_nvfp4_gscales(
    store: &RawSafetensorsStore,
    amax_key: &str,
    denom_key: &str,
    num_experts: usize,
) -> Result<Vec<u8>> {
    let denom = if let Some(dm) = store.meta(denom_key) {
        let f32b = bytes_to_f32_raw(dm.dtype, &store.read_tensor(denom_key)?)?;
        let v = f32b
            .get(0..4)
            .map_or(1.0, |c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        if v.abs() > 1e-30 { v } else { 1.0 }
    } else {
        1.0
    };
    let mut vals = vec![1.0f32; num_experts];
    if let Some(am) = store.meta(amax_key) {
        let f32b = bytes_to_f32_raw(am.dtype, &store.read_tensor(amax_key)?)?;
        for (e, slot) in vals.iter_mut().enumerate() {
            let amax = f32b
                .get(e * 4..(e + 1) * 4)
                .map_or(1.0, |c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            *slot = amax / denom;
        }
    }
    Ok(f32_slice_to_bytes(&vals))
}

fn emit_inkling2_moe_experts(
    store: &RawSafetensorsStore,
    writers: &mut [StreamingOnecwWriter],
    src_mlp: &str,
    dst_mlp: &str,
    tp: usize,
) -> Result<()> {
    let (k13, k2) = (
        format!("{src_mlp}.experts.w13_weight"),
        format!("{src_mlp}.experts.w2_weight"),
    );
    let m13 = store
        .meta(&k13)
        .ok_or_else(|| anyhow::anyhow!("missing '{k13}'"))?;
    let m2 = store
        .meta(&k2)
        .ok_or_else(|| anyhow::anyhow!("missing '{k2}'"))?;
    if m13.shape.len() != 3 || m2.shape.len() != 3 {
        bail!(
            "expected 3D Inkling2 MoE tensors, got {:?} / {:?}",
            m13.shape,
            m2.shape
        );
    }
    let (e, two_inter, k13_last) = (m13.shape[0], m13.shape[1], m13.shape[2]);
    let (h, k2_last) = (m2.shape[1], m2.shape[2]);
    let inter = two_inter / 2;
    if !inter.is_multiple_of(tp) || !k2_last.is_multiple_of(tp) {
        bail!("Inkling2 MoE inter={inter} / k2_last={k2_last} not divisible by tp={tp}");
    }
    let local_inter = inter / tp;
    let (raw13, raw2) = (store.read_tensor(&k13)?, store.read_tensor(&k2)?);

    if m13.dtype == RawStDtype::U8 || m13.dtype == RawStDtype::Fp8E4m3 {
        let (ks13, ks2) = (
            format!("{src_mlp}.experts.w13_weight_scale"),
            format!("{src_mlp}.experts.w2_weight_scale"),
        );
        let s13_cols = store
            .meta(&ks13)
            .ok_or_else(|| anyhow::anyhow!("missing '{ks13}'"))?
            .shape[2];
        let s2_cols = store
            .meta(&ks2)
            .ok_or_else(|| anyhow::anyhow!("missing '{ks2}'"))?
            .shape[2];
        if !s2_cols.is_multiple_of(tp) {
            bail!("MoE w2_weight_scale cols={s2_cols} not divisible by tp={tp}");
        }
        let (raw_s13, raw_s2) = (store.read_tensor(&ks13)?, store.read_tensor(&ks2)?);
        let is_nvfp4 = m13.dtype == RawStDtype::U8;
        let (g13, g2) = if is_nvfp4 {
            (
                compute_nvfp4_gscales(
                    store,
                    &format!("{src_mlp}.experts.w13_weight_amax"),
                    &format!("{src_mlp}.experts.w13_weight_outer_scale_denominator"),
                    e,
                )?,
                compute_nvfp4_gscales(
                    store,
                    &format!("{src_mlp}.experts.w2_weight_amax"),
                    &format!("{src_mlp}.experts.w2_weight_outer_scale_denominator"),
                    e,
                )?,
            )
        } else {
            (Vec::new(), Vec::new())
        };
        for (r, w) in writers.iter_mut().enumerate() {
            let c13 = deinterleave_and_shard_w13(&raw13, e, two_inter, k13_last, tp, r);
            let sc13 = deinterleave_and_shard_w13(&raw_s13, e, two_inter, s13_cols, tp, r);
            let c2 = shard_3d_last_bytes(&raw2, e, h, k2_last, tp, r);
            let sc2 = shard_3d_last_bytes(&raw_s2, e, h, s2_cols, tp, r);
            if is_nvfp4 {
                type ShardedItem<'a> = (String, &'a [u8], &'static str, &'static str, Vec<i64>);
                let items: [ShardedItem<'_>; 6] = [
                    (
                        format!("{dst_mlp}.experts.w13.weight_packed"),
                        &c13,
                        "uint8",
                        "nvfp4_raw",
                        vec![e as i64, (2 * local_inter) as i64, k13_last as i64],
                    ),
                    (
                        format!("{dst_mlp}.experts.w13.weight_scale"),
                        &sc13,
                        "fp8_e4m3",
                        "row_major",
                        vec![e as i64, (2 * local_inter) as i64, s13_cols as i64],
                    ),
                    (
                        format!("{dst_mlp}.experts.w13.weight_scale_2"),
                        &g13,
                        "fp32",
                        "row_major",
                        vec![e as i64],
                    ),
                    (
                        format!("{dst_mlp}.experts.w2.weight_packed"),
                        &c2,
                        "uint8",
                        "nvfp4_raw",
                        vec![e as i64, h as i64, (k2_last / tp) as i64],
                    ),
                    (
                        format!("{dst_mlp}.experts.w2.weight_scale"),
                        &sc2,
                        "fp8_e4m3",
                        "row_major",
                        vec![e as i64, h as i64, (s2_cols / tp) as i64],
                    ),
                    (
                        format!("{dst_mlp}.experts.w2.weight_scale_2"),
                        &g2,
                        "fp32",
                        "row_major",
                        vec![e as i64],
                    ),
                ];
                for (name, bytes, dt, lay, sh) in items {
                    add_sharded(w, name, bytes, dt, lay, sh)?;
                }
            } else {
                let fp16_13 = dequant_mxfp8_to_fp16(&c13, &sc13, e * 2 * local_inter, k13_last)?;
                let fp16_2 = dequant_mxfp8_to_fp16(&c2, &sc2, e * h, k2_last / tp)?;
                add_sharded(
                    w,
                    format!("{dst_mlp}.experts.w13.weight"),
                    &fp16_13,
                    "fp16",
                    "row_major",
                    vec![e as i64, (2 * local_inter) as i64, k13_last as i64],
                )?;
                add_sharded(
                    w,
                    format!("{dst_mlp}.experts.w2.weight"),
                    &fp16_2,
                    "fp16",
                    "row_major",
                    vec![e as i64, h as i64, (k2_last / tp) as i64],
                )?;
            }
        }
    } else {
        let (fp16_13, fp16_2) = (
            bytes_to_fp16_raw(m13.dtype, &raw13)?,
            bytes_to_fp16_raw(m2.dtype, &raw2)?,
        );
        for (r, w) in writers.iter_mut().enumerate() {
            let c13 = deinterleave_and_shard_w13(&fp16_13, e, two_inter, k13_last * 2, tp, r);
            let c2 = shard_3d_last_bytes(&fp16_2, e, h, k2_last * 2, tp, r);
            add_sharded(
                w,
                format!("{dst_mlp}.experts.w13.weight"),
                &c13,
                "fp16",
                "row_major",
                vec![e as i64, (2 * local_inter) as i64, k13_last as i64],
            )?;
            add_sharded(
                w,
                format!("{dst_mlp}.experts.w2.weight"),
                &c2,
                "fp16",
                "row_major",
                vec![e as i64, h as i64, (k2_last / tp) as i64],
            )?;
        }
    }
    Ok(())
}

fn emit_fused_or_direct_rows(
    store: &RawSafetensorsStore,
    writers: &mut [StreamingOnecwWriter],
    direct_key: &str,
    parts_keys: &[String],
    direct_splits: Option<&[usize]>,
    dst_name: &str,
    tp: usize,
) -> Result<()> {
    let (parts, k_cols) =
        load_fused_or_direct_fp16_parts(store, direct_key, parts_keys, direct_splits, tp)?;
    let total_local: usize = parts.iter().map(|(r, _, _)| r / tp).sum();
    for (rank, w) in writers.iter_mut().enumerate() {
        let mut buf = Vec::with_capacity(total_local * k_cols * 2);
        for (rows, cols, fp16) in &parts {
            buf.extend_from_slice(&shard_2d_rows_bytes(fp16, *rows, *cols * 2, tp, rank));
        }
        add_sharded(
            w,
            dst_name,
            &buf,
            "fp16",
            "row_major",
            vec![total_local as i64, k_cols as i64],
        )?;
    }
    Ok(())
}

pub(super) fn emit_sharded_phase(
    store: &RawSafetensorsStore,
    spec: &Inkling2Spec,
    dspark: Option<&DSparkSpec>,
    writers: &mut [StreamingOnecwWriter],
    tp: usize,
) -> Result<()> {
    let p = &spec.prefix;
    if !spec.tie_word_embeddings
        && let Some(k) = [
            format!("{p}unembed.weight"),
            "lm_head.weight".into(),
            format!("{p}lm_head.weight"),
        ]
        .into_iter()
        .find(|k| store.has(k))
    {
        emit_sharded_fp16_2d(store, writers, &k, "lm_head.weight", 0, tp)?;
    }

    for i in 0..spec.num_layers {
        let (lp, dst) = (format!("{p}layers.{i}"), format!("layers.{i}"));
        if store.has(&format!("{lp}.attn.wq_du.weight")) {
            for proj in [
                "wq_du",
                "wr_du",
                "gate_attn",
                "attn_sink_proj",
                "wk_dv",
                "wv_dv",
            ] {
                let sk = format!("{lp}.attn.{proj}.weight");
                if store.has(&sk) {
                    emit_sharded_fp16_2d(
                        store,
                        writers,
                        &sk,
                        &format!("{dst}.attn.{proj}.weight"),
                        0,
                        tp,
                    )?;
                }
            }
            emit_sharded_fp16_2d(
                store,
                writers,
                &format!("{lp}.attn.wo_ud.weight"),
                &format!("{dst}.attn.wo_ud.weight"),
                1,
                tp,
            )?;
            for (cands, out_suf) in [
                (
                    [
                        format!("{lp}.attn.q_l2_clip.scale"),
                        format!("{lp}.attn.q_scale"),
                    ],
                    "attn.q_scale",
                ),
                (
                    [
                        format!("{lp}.attn.rel_l2_clip.scale"),
                        format!("{lp}.attn.r_scale"),
                    ],
                    "attn.r_scale",
                ),
            ] {
                if let Some(k) = cands.into_iter().find(|k| store.has(k)) {
                    emit_sharded_fp16_dim0(store, writers, &k, &format!("{dst}.{out_suf}"), tp)?;
                }
            }
            for kv_sc in ["k_sconv", "v_sconv"] {
                if let Some(k) = [
                    format!("{lp}.attn.{kv_sc}.weight"),
                    format!("{lp}.attn.{kv_sc}.conv1d.weight"),
                ]
                .into_iter()
                .find(|k| store.has(k))
                {
                    emit_sharded_fp16_2d(
                        store,
                        writers,
                        &k,
                        &format!("{dst}.attn.{kv_sc}.weight"),
                        0,
                        tp,
                    )?;
                }
                let sw_key = format!("{lp}.attn.{kv_sc}.static_w");
                if store.has(&sw_key) {
                    emit_sharded_fp16_2d(
                        store,
                        writers,
                        &sw_key,
                        &format!("{dst}.attn.{kv_sc}.static_w"),
                        1,
                        tp,
                    )?;
                }
                if let Some(wp_key) = [
                    format!("{lp}.attn.{kv_sc}.weight_proj"),
                    format!("{lp}.attn.{kv_sc}.weight_proj.weight"),
                ]
                .into_iter()
                .find(|k| store.has(k))
                {
                    emit_sharded_fp16_2d(
                        store,
                        writers,
                        &wp_key,
                        &format!("{dst}.attn.{kv_sc}.weight_proj.weight"),
                        0,
                        tp,
                    )?;
                }
            }
        } else if store.has(&format!("{lp}.self_attn.q_proj.weight")) {
            for proj in ["q_proj", "k_proj", "v_proj"] {
                emit_sharded_fp16_2d(
                    store,
                    writers,
                    &format!("{lp}.self_attn.{proj}.weight"),
                    &format!("{dst}.self_attn.{proj}.weight"),
                    0,
                    tp,
                )?;
            }
            emit_sharded_fp16_2d(
                store,
                writers,
                &format!("{lp}.self_attn.o_proj.weight"),
                &format!("{dst}.self_attn.o_proj.weight"),
                1,
                tp,
            )?;
        }

        if store.has(&format!("{lp}.mlp.experts.w13_weight")) {
            emit_inkling2_moe_experts(
                store,
                writers,
                &format!("{lp}.mlp"),
                &format!("{dst}.mlp"),
                tp,
            )?;
        } else if store.has(&format!("{lp}.mlp.gate_proj.weight"))
            || store.has(&format!("{lp}.mlp.gate_up_proj.weight"))
        {
            emit_fused_or_direct_rows(
                store,
                writers,
                &format!("{lp}.mlp.gate_up_proj.weight"),
                &[
                    format!("{lp}.mlp.gate_proj.weight"),
                    format!("{lp}.mlp.up_proj.weight"),
                ],
                None,
                &format!("{dst}.mlp.gate_up_proj.weight"),
                tp,
            )?;
            emit_sharded_fp16_2d(
                store,
                writers,
                &format!("{lp}.mlp.down_proj.weight"),
                &format!("{dst}.mlp.down_proj.weight"),
                1,
                tp,
            )?;
        }
    }

    if let Some(ds) = dspark {
        let (ds_qh, ds_kvh, ds_hd) = (
            ds.meta_vals[3] as usize,
            ds.meta_vals[4] as usize,
            ds.meta_vals[5] as usize,
        );
        let qkv_splits = [ds_qh * ds_hd, ds_kvh * ds_hd, ds_kvh * ds_hd];
        let kv_splits = [ds_kvh * ds_hd, ds_kvh * ds_hd];
        for l in 0..ds.num_layers {
            let (sp, dp) = (format!("layers.{l}"), format!("dspark.layers.{l}"));
            emit_fused_or_direct_rows(
                &ds.store,
                writers,
                &format!("{sp}.self_attn.qkv_proj.weight"),
                &[
                    format!("{sp}.self_attn.q_proj.weight"),
                    format!("{sp}.self_attn.k_proj.weight"),
                    format!("{sp}.self_attn.v_proj.weight"),
                ],
                Some(&qkv_splits),
                &format!("{dp}.self_attn.qkv_proj.weight"),
                tp,
            )?;
            emit_fused_or_direct_rows(
                &ds.store,
                writers,
                &format!("{sp}.self_attn.kv_proj_ctx.weight"),
                &[
                    format!("{sp}.self_attn.k_proj_ctx.weight"),
                    format!("{sp}.self_attn.v_proj_ctx.weight"),
                ],
                Some(&kv_splits),
                &format!("{dp}.self_attn.kv_proj_ctx.weight"),
                tp,
            )?;
            emit_sharded_fp16_2d(
                &ds.store,
                writers,
                &format!("{sp}.self_attn.o_proj.weight"),
                &format!("{dp}.self_attn.o_proj.weight"),
                1,
                tp,
            )?;
            emit_fused_or_direct_rows(
                &ds.store,
                writers,
                &format!("{sp}.mlp.gate_up_proj.weight"),
                &[
                    format!("{sp}.mlp.gate_proj.weight"),
                    format!("{sp}.mlp.up_proj.weight"),
                ],
                None,
                &format!("{dp}.mlp.gate_up_proj.weight"),
                tp,
            )?;
            emit_sharded_fp16_2d(
                &ds.store,
                writers,
                &format!("{sp}.mlp.down_proj.weight"),
                &format!("{dp}.mlp.down_proj.weight"),
                1,
                tp,
            )?;
        }
        if let Some(mk_meta) = ds.store.meta("markov_head.weight")
            && mk_meta.shape.len() == 2
            && mk_meta.shape[0].is_multiple_of(tp)
        {
            let bf16 =
                bytes_to_bf16_raw(mk_meta.dtype, &ds.store.read_tensor("markov_head.weight")?)?;
            let (rows, cols) = (mk_meta.shape[0], mk_meta.shape[1]);
            for (r, w) in writers.iter_mut().enumerate() {
                let chunk = shard_2d_rows_bytes(&bf16, rows, cols * 2, tp, r);
                add_sharded(
                    w,
                    "dspark.markov_head.weight",
                    &chunk,
                    "bf16",
                    "row_major",
                    vec![(rows / tp) as i64, cols as i64],
                )?;
            }
        }
    }
    Ok(())
}

fn read_f32_vec(store: &RawSafetensorsStore, cands: &[String]) -> Result<Vec<f32>> {
    for key in cands {
        if let Some(meta) = store.meta(key) {
            let raw_f32 = bytes_to_f32_raw(meta.dtype, &store.read_tensor(key)?)?;
            return Ok(raw_f32
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect());
        }
    }
    bail!("missing required tensor (tried {:?})", cands)
}

pub(super) fn emit_loop_replicated(
    store: &RawSafetensorsStore,
    spec: &Inkling2Spec,
    writers: &mut [StreamingOnecwWriter],
    scale: f32,
) -> Result<()> {
    let core_len = spec.loop_core_end.saturating_sub(spec.loop_core_start);
    if core_len == 0 || spec.loop_num_passes <= 1 {
        return Ok(());
    }
    let (p, h) = (&spec.prefix, spec.hidden_size);
    let q_vals = read_f32_vec(
        store,
        &[
            format!("{p}middle_cycle_cross_pass_queries"),
            "middle_cycle_cross_pass_queries".into(),
        ],
    )?;
    let kv_vals = read_f32_vec(
        store,
        &[
            format!("{p}middle_cycle_cross_pass_kv_queries"),
            "middle_cycle_cross_pass_kv_queries".into(),
        ],
    )?;
    if q_vals.len() != 2 * core_len * h || kv_vals.len() != 2 * core_len * h {
        bail!("loop cross-pass queries len mismatch");
    }
    let mut stacked = Vec::with_capacity(core_len * 4 * h);
    for c in 0..core_len {
        for src in [
            &q_vals[(2 * c) * h..(2 * c + 1) * h],
            &kv_vals[(2 * c) * h..(2 * c + 1) * h],
            &kv_vals[(2 * c + 1) * h..(2 * c + 2) * h],
            &q_vals[(2 * c + 1) * h..(2 * c + 2) * h],
        ] {
            stacked.extend(src.iter().map(|&v| v * scale));
        }
    }
    emit_rep_raw(
        writers,
        "loop.message_queries",
        "fp32",
        vec![core_len as i64, 4, h as i64],
        &f32_slice_to_bytes(&stacked),
    )?;
    let r = spec.loop_gate_rank;
    let read_fp16 = |k: &str| -> Result<Vec<u8>> {
        let m = store
            .meta(k)
            .ok_or_else(|| anyhow::anyhow!("missing '{k}'"))?;
        bytes_to_fp16_raw(m.dtype, &store.read_tensor(k)?)
    };
    for i in spec.loop_core_start..spec.loop_core_end {
        let lp = format!("{p}layers.{i}.controllers");
        let (mut down_all, mut gf_all) = (
            Vec::with_capacity(4 * r * 2 * h * 2),
            Vec::with_capacity(4 * 2 * h * r * 2),
        );
        for s in ["attn", "k", "v", "mlp"] {
            down_all.extend_from_slice(&read_fp16(&format!("{lp}.{s}.down_weight"))?);
            gf_all.extend_from_slice(&read_fp16(&format!("{lp}.{s}.gain_weight"))?);
            gf_all.extend_from_slice(&read_fp16(&format!("{lp}.{s}.forget_weight"))?);
        }
        emit_rep_raw(
            writers,
            &format!("layers.{i}.controllers.down_weight"),
            "fp16",
            vec![4, r as i64, (2 * h) as i64],
            &down_all,
        )?;
        emit_rep_raw(
            writers,
            &format!("layers.{i}.controllers.gain_forget_weight"),
            "fp16",
            vec![4, (2 * h) as i64, r as i64],
            &gf_all,
        )?;
    }
    Ok(())
}
