// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Sharded FP16 & NVFP4 linear projection packing helpers for Qwen4-MoE.

use anyhow::{Result, bail};

use crate::pack_ops::{concat_rows, dequant_fp8_block_to_fp16, rescale_fp8_e4m3_inplace};
use crate::pack_qwen4_aux::{
    packer_threads, parallel_bytes_to_fp16_with_threads, row_slice_bytes, split_cols_tp,
    write_ranks_parallel,
};
use crate::st_reader::{RawSafetensorsStore, RawStDtype};
use crate::stream_writer::{StreamingOnecwWriter, bytes_to_f32_raw, bytes_to_fp16_raw};

const PARALLEL_WRITE_THRESHOLD: usize = 256 * 1024;

pub(crate) struct ShardedTensor {
    pub(crate) canon: String,
    pub(crate) dtype: &'static str,
    pub(crate) layout: &'static str,
    pub(crate) global_scale: f32,
    pub(crate) shape: Vec<i64>,
    pub(crate) per_rank: Vec<Vec<u8>>,
}

pub(crate) fn write_rank_tensor(
    w: &mut StreamingOnecwWriter,
    t: &ShardedTensor,
    r: usize,
) -> Result<()> {
    let payload = &t.per_rank[r];
    w.add_tensor(
        &t.canon,
        Some(payload),
        t.dtype,
        t.layout,
        t.shape.clone(),
        payload.len() as u64,
        false,
        t.global_scale,
        false,
    )
}

pub(crate) fn write_sharded_tensor(
    writers: &mut [StreamingOnecwWriter],
    t: &ShardedTensor,
) -> Result<()> {
    let per_rank_bytes = t.per_rank.first().map_or(0, Vec::len);
    if writers.len() > 1 && per_rank_bytes >= PARALLEL_WRITE_THRESHOLD {
        write_ranks_parallel(writers, |r, w| write_rank_tensor(w, t, r))
    } else {
        for (r, w) in writers.iter_mut().enumerate() {
            write_rank_tensor(w, t, r)?;
        }
        Ok(())
    }
}

pub(crate) fn nvfp4_linear_info(
    store: &RawSafetensorsStore,
    prefix: &str,
) -> Result<Option<(String, String, f32)>> {
    let pk = format!("{prefix}.weight_packed");
    let sk = format!("{prefix}.weight_scale");
    if store.has(&pk) && store.has(&sk) {
        let gsk = format!("{prefix}.weight_global_scale");
        let eff = if let Some(m) = store.meta(&gsk) {
            let b = bytes_to_f32_raw(m.dtype, &store.read_tensor(&gsk)?)?;
            let raw = b
                .get(..4)
                .and_then(|s| s.try_into().ok())
                .map_or(1.0f32, f32::from_le_bytes);
            if raw != 0.0 { 1.0 / raw } else { 1.0 }
        } else {
            1.0
        };
        return Ok(Some((pk, sk, eff)));
    }
    let wk = format!("{prefix}.weight");
    let ws2 = format!("{prefix}.weight_scale_2");
    if store.has(&wk) && store.has(&sk) && store.has(&ws2) {
        let m = store
            .meta(&ws2)
            .ok_or_else(|| anyhow::anyhow!("missing '{ws2}'"))?;
        let b = bytes_to_f32_raw(m.dtype, &store.read_tensor(&ws2)?)?;
        let eff = b
            .get(..4)
            .and_then(|s| s.try_into().ok())
            .map_or(1.0f32, f32::from_le_bytes);
        return Ok(Some((wk, sk, eff)));
    }
    Ok(None)
}

pub(crate) fn read_tensor_fp16_if_fp8(
    store: &RawSafetensorsStore,
    src_key: &str,
) -> Result<(RawStDtype, Vec<u8>)> {
    let meta = store
        .meta(src_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{src_key}'"))?;
    let raw = store.read_tensor(src_key)?;
    if meta.dtype != RawStDtype::Fp8E4m3 {
        return Ok((meta.dtype, raw));
    }
    if meta.shape.len() != 2 {
        bail!(
            "FP8 block dequant requires 2D tensor for '{src_key}', got {:?}",
            meta.shape
        );
    }
    let scale_key = if let Some(prefix) = src_key.strip_suffix(".weight") {
        let inv = format!("{prefix}.weight_scale_inv");
        if store.has(&inv) {
            inv
        } else {
            format!("{prefix}.weight_scale")
        }
    } else {
        format!("{src_key}_scale_inv")
    };
    let sm = store
        .meta(&scale_key)
        .ok_or_else(|| anyhow::anyhow!("missing FP8 scale '{scale_key}' for '{src_key}'"))?;
    let s_f32 = bytes_to_f32_raw(sm.dtype, &store.read_tensor(&scale_key)?)?;
    let (s_rows, s_cols) = match sm.shape.as_slice() {
        [sr, sc] => (*sr, *sc),
        [sr] => (*sr, 1),
        [] => (1, 1),
        other => bail!("unsupported FP8 scale shape {other:?} for '{scale_key}'"),
    };
    let fp16 =
        dequant_fp8_block_to_fp16(&raw, &s_f32, meta.shape[0], meta.shape[1], s_rows, s_cols)?;
    Ok((RawStDtype::F16, fp16))
}

pub(crate) fn prepare_sharded_fp16(
    store: &RawSafetensorsStore,
    src_key: &str,
    canon: String,
    axis: usize,
    tp: usize,
    max_threads: usize,
) -> Result<ShardedTensor> {
    let meta = store
        .meta(src_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{src_key}'"))?;
    if meta.shape.len() != 2 {
        bail!("expected 2D tensor for '{src_key}', got {:?}", meta.shape);
    }
    let (rows, cols) = (meta.shape[0], meta.shape[1]);
    let (dtype, raw) = read_tensor_fp16_if_fp8(store, src_key)?;
    let eb = dtype.elem_bytes();
    let budget = max_threads.max(1);

    if axis == 0 {
        if !rows.is_multiple_of(tp) {
            bail!("'{src_key}' rows {rows} not divisible by tp={tp}");
        }
        let chunk = rows / tp;
        let per_rank = if tp > 1 && budget > 1 && raw.len() >= 2 * 1024 * 1024 {
            let sub_threads = (budget / tp).max(1);
            std::thread::scope(|s| -> Result<Vec<Vec<u8>>> {
                let mut handles = Vec::with_capacity(tp);
                for r in 0..tp {
                    let slice = row_slice_bytes(&raw, &meta.shape, eb, r * chunk, chunk)?;
                    handles.push(s.spawn(move || {
                        parallel_bytes_to_fp16_with_threads(dtype, slice, sub_threads)
                    }));
                }
                let mut out = Vec::with_capacity(tp);
                for h in handles {
                    out.push(
                        h.join()
                            .map_err(|_| anyhow::anyhow!("sharded fp16 worker panicked"))??,
                    );
                }
                Ok(out)
            })?
        } else {
            (0..tp)
                .map(|r| {
                    let sl = row_slice_bytes(&raw, &meta.shape, eb, r * chunk, chunk)?;
                    parallel_bytes_to_fp16_with_threads(dtype, sl, budget)
                })
                .collect::<Result<Vec<_>>>()?
        };
        Ok(ShardedTensor {
            canon,
            dtype: "fp16",
            layout: "row_major",
            global_scale: 1.0,
            shape: vec![chunk as i64, cols as i64],
            per_rank,
        })
    } else {
        if !cols.is_multiple_of(tp) {
            bail!("'{src_key}' cols {cols} not divisible by tp={tp}");
        }
        let chunk = cols / tp;
        let per_rank = split_cols_tp(&raw, rows, cols, eb, tp)?
            .into_iter()
            .map(|sh| parallel_bytes_to_fp16_with_threads(dtype, &sh, budget))
            .collect::<Result<Vec<_>>>()?;
        Ok(ShardedTensor {
            canon,
            dtype: "fp16",
            layout: "row_major",
            global_scale: 1.0,
            shape: vec![rows as i64, chunk as i64],
            per_rank,
        })
    }
}

pub(crate) fn prepare_sharded_linear(
    store: &RawSafetensorsStore,
    src_prefix: &str,
    canon_prefix: &str,
    axis: usize,
    tp: usize,
    max_threads: usize,
) -> Result<Vec<ShardedTensor>> {
    if let Some((ck, sk, eff)) = nvfp4_linear_info(store, src_prefix)? {
        let cm = store
            .meta(&ck)
            .ok_or_else(|| anyhow::anyhow!("missing '{ck}'"))?;
        let sm = store
            .meta(&sk)
            .ok_or_else(|| anyhow::anyhow!("missing '{sk}'"))?;
        let c_raw = store.read_tensor(&ck)?;
        let s_raw = store.read_tensor(&sk)?;
        let (rows, c_cols, s_cols) = (cm.shape[0], cm.shape[1], sm.shape[1]);
        if axis == 0 {
            if !rows.is_multiple_of(tp) {
                bail!("NVFP4 row-sharded tensor '{ck}' rows={rows} is not divisible by tp={tp}");
            }
            let chunk = rows / tp;
            let c_per_rank = (0..tp)
                .map(|r| Ok(row_slice_bytes(&c_raw, &cm.shape, 1, r * chunk, chunk)?.to_vec()))
                .collect::<Result<Vec<_>>>()?;
            let s_per_rank = (0..tp)
                .map(|r| Ok(row_slice_bytes(&s_raw, &sm.shape, 1, r * chunk, chunk)?.to_vec()))
                .collect::<Result<Vec<_>>>()?;
            return Ok(vec![
                ShardedTensor {
                    canon: format!("{canon_prefix}.weight_packed"),
                    dtype: "nvfp4_e2m1",
                    layout: "nvfp4_raw",
                    global_scale: eff,
                    shape: vec![chunk as i64, c_cols as i64],
                    per_rank: c_per_rank,
                },
                ShardedTensor {
                    canon: format!("{canon_prefix}.weight_scale"),
                    dtype: "fp8_e4m3",
                    layout: "nvfp4_raw",
                    global_scale: eff,
                    shape: vec![chunk as i64, s_cols as i64],
                    per_rank: s_per_rank,
                },
            ]);
        }
        let c_per_rank = split_cols_tp(&c_raw, rows, c_cols, 1, tp)?;
        let s_per_rank = split_cols_tp(&s_raw, rows, s_cols, 1, tp)?;
        return Ok(vec![
            ShardedTensor {
                canon: format!("{canon_prefix}.weight_packed"),
                dtype: "nvfp4_e2m1",
                layout: "nvfp4_raw",
                global_scale: eff,
                shape: vec![rows as i64, (c_cols / tp) as i64],
                per_rank: c_per_rank,
            },
            ShardedTensor {
                canon: format!("{canon_prefix}.weight_scale"),
                dtype: "fp8_e4m3",
                layout: "nvfp4_raw",
                global_scale: eff,
                shape: vec![rows as i64, (s_cols / tp) as i64],
                per_rank: s_per_rank,
            },
        ]);
    }
    Ok(vec![prepare_sharded_fp16(
        store,
        &format!("{src_prefix}.weight"),
        format!("{canon_prefix}.weight"),
        axis,
        tp,
        max_threads,
    )?])
}

pub(crate) fn prepare_kv_sharded_linear(
    store: &RawSafetensorsStore,
    src_prefix: &str,
    canon_prefix: &str,
    num_kv_heads: usize,
    head_dim: usize,
    tp: usize,
    max_threads: usize,
) -> Result<Vec<ShardedTensor>> {
    if num_kv_heads >= tp {
        return prepare_sharded_linear(store, src_prefix, canon_prefix, 0, tp, max_threads);
    }
    if !tp.is_multiple_of(num_kv_heads) {
        bail!("tp={tp} not divisible by num_kv_heads={num_kv_heads}");
    }
    let rep = tp / num_kv_heads;
    if let Some((ck, sk, eff)) = nvfp4_linear_info(store, src_prefix)? {
        let cm = store
            .meta(&ck)
            .ok_or_else(|| anyhow::anyhow!("missing '{ck}'"))?;
        let sm = store
            .meta(&sk)
            .ok_or_else(|| anyhow::anyhow!("missing '{sk}'"))?;
        let c_raw = store.read_tensor(&ck)?;
        let s_raw = store.read_tensor(&sk)?;
        let mut c_heads = Vec::with_capacity(num_kv_heads);
        let mut s_heads = Vec::with_capacity(num_kv_heads);
        for h in 0..num_kv_heads {
            c_heads.push(row_slice_bytes(&c_raw, &cm.shape, 1, h * head_dim, head_dim)?.to_vec());
            s_heads.push(row_slice_bytes(&s_raw, &sm.shape, 1, h * head_dim, head_dim)?.to_vec());
        }
        return Ok(vec![
            ShardedTensor {
                canon: format!("{canon_prefix}.weight_packed"),
                dtype: "nvfp4_e2m1",
                layout: "nvfp4_raw",
                global_scale: eff,
                shape: vec![head_dim as i64, cm.shape[1] as i64],
                per_rank: (0..tp).map(|r| c_heads[r / rep].clone()).collect(),
            },
            ShardedTensor {
                canon: format!("{canon_prefix}.weight_scale"),
                dtype: "fp8_e4m3",
                layout: "nvfp4_raw",
                global_scale: eff,
                shape: vec![head_dim as i64, sm.shape[1] as i64],
                per_rank: (0..tp).map(|r| s_heads[r / rep].clone()).collect(),
            },
        ]);
    }
    Ok(vec![prepare_kv_sharded_fp16(
        store,
        &format!("{src_prefix}.weight"),
        format!("{canon_prefix}.weight"),
        num_kv_heads,
        head_dim,
        tp,
        max_threads,
    )?])
}

pub(crate) fn prepare_kv_sharded_fp16(
    store: &RawSafetensorsStore,
    src_key: &str,
    canon: String,
    num_kv_heads: usize,
    head_dim: usize,
    tp: usize,
    max_threads: usize,
) -> Result<ShardedTensor> {
    if num_kv_heads >= tp {
        return prepare_sharded_fp16(store, src_key, canon, 0, tp, max_threads);
    }
    if !tp.is_multiple_of(num_kv_heads) {
        bail!("tp={tp} not divisible by num_kv_heads={num_kv_heads}");
    }
    let meta = store
        .meta(src_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{src_key}'"))?;
    let cols = meta.shape[1];
    let (dtype, raw) = read_tensor_fp16_if_fp8(store, src_key)?;
    let eb = dtype.elem_bytes();
    let rep = tp / num_kv_heads;
    let mut head_fp16 = Vec::with_capacity(num_kv_heads);
    for h in 0..num_kv_heads {
        let slice = row_slice_bytes(&raw, &meta.shape, eb, h * head_dim, head_dim)?;
        head_fp16.push(bytes_to_fp16_raw(dtype, slice)?);
    }
    let per_rank: Vec<Vec<u8>> = (0..tp).map(|r| head_fp16[r / rep].clone()).collect();
    Ok(ShardedTensor {
        canon,
        dtype: "fp16",
        layout: "row_major",
        global_scale: 1.0,
        shape: vec![head_dim as i64, cols as i64],
        per_rank,
    })
}

pub(crate) fn prepare_prefused_gate_up_linear(
    store: &RawSafetensorsStore,
    src_prefix: &str,
    canon_prefix: &str,
    tp: usize,
) -> Result<Vec<ShardedTensor>> {
    if let Some((ck, sk, eff)) = nvfp4_linear_info(store, src_prefix)? {
        let cm = store
            .meta(&ck)
            .ok_or_else(|| anyhow::anyhow!("missing '{ck}'"))?;
        let sm = store
            .meta(&sk)
            .ok_or_else(|| anyhow::anyhow!("missing '{sk}'"))?;
        if cm.shape.len() != 2 || sm.shape.len() != 2 || cm.shape[0] != sm.shape[0] {
            bail!(
                "invalid pre-fused NVFP4 gate_up shapes codes={:?}, scales={:?}",
                cm.shape,
                sm.shape
            );
        }
        if !cm.shape[0].is_multiple_of(2 * tp) {
            bail!(
                "pre-fused NVFP4 '{ck}' rows={} not divisible by 2*tp={}",
                cm.shape[0],
                2 * tp
            );
        }
        let inter = cm.shape[0] / 2;
        let chunk = inter / tp;
        let c_raw = store.read_tensor(&ck)?;
        let s_raw = store.read_tensor(&sk)?;
        let (mut c_ranks, mut s_ranks) = (Vec::with_capacity(tp), Vec::with_capacity(tp));
        for r in 0..tp {
            let gcr = row_slice_bytes(&c_raw, &cm.shape, 1, r * chunk, chunk)?;
            let ucr = row_slice_bytes(&c_raw, &cm.shape, 1, inter + r * chunk, chunk)?;
            let gsr = row_slice_bytes(&s_raw, &sm.shape, 1, r * chunk, chunk)?;
            let usr = row_slice_bytes(&s_raw, &sm.shape, 1, inter + r * chunk, chunk)?;
            c_ranks.push(concat_rows(&[gcr, ucr]));
            s_ranks.push(concat_rows(&[gsr, usr]));
        }
        return Ok(vec![
            ShardedTensor {
                canon: format!("{canon_prefix}.weight_packed"),
                dtype: "nvfp4_e2m1",
                layout: "nvfp4_raw",
                global_scale: eff,
                shape: vec![(2 * chunk) as i64, cm.shape[1] as i64],
                per_rank: c_ranks,
            },
            ShardedTensor {
                canon: format!("{canon_prefix}.weight_scale"),
                dtype: "fp8_e4m3",
                layout: "nvfp4_raw",
                global_scale: eff,
                shape: vec![(2 * chunk) as i64, sm.shape[1] as i64],
                per_rank: s_ranks,
            },
        ]);
    }
    let w_key = format!("{src_prefix}.weight");
    let meta = store
        .meta(&w_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{w_key}'"))?;
    if meta.shape.len() != 2 || !meta.shape[0].is_multiple_of(2 * tp) {
        bail!(
            "pre-fused '{w_key}' shape {:?} not 2D or rows not divisible by 2*tp={}",
            meta.shape,
            2 * tp
        );
    }
    let inter = meta.shape[0] / 2;
    let chunk = inter / tp;
    let cols = meta.shape[1];
    let (dtype, raw) = read_tensor_fp16_if_fp8(store, &w_key)?;
    let eb = dtype.elem_bytes();
    let mut per_rank = Vec::with_capacity(tp);
    for r in 0..tp {
        let g = bytes_to_fp16_raw(
            dtype,
            row_slice_bytes(&raw, &meta.shape, eb, r * chunk, chunk)?,
        )?;
        let u = bytes_to_fp16_raw(
            dtype,
            row_slice_bytes(&raw, &meta.shape, eb, inter + r * chunk, chunk)?,
        )?;
        per_rank.push(concat_rows(&[&g, &u]));
    }
    Ok(vec![ShardedTensor {
        canon: format!("{canon_prefix}.weight"),
        dtype: "fp16",
        layout: "row_major",
        global_scale: 1.0,
        shape: vec![(2 * chunk) as i64, cols as i64],
        per_rank,
    }])
}

pub(crate) fn prepare_fused_gate_up_linear(
    store: &RawSafetensorsStore,
    gate_prefix: &str,
    up_prefix: &str,
    canon_prefix: &str,
    tp: usize,
) -> Result<Vec<ShardedTensor>> {
    if let (Some((gck, gsk, sg)), Some((uck, usk, su))) = (
        nvfp4_linear_info(store, gate_prefix)?,
        nvfp4_linear_info(store, up_prefix)?,
    ) {
        let gcm = store
            .meta(&gck)
            .ok_or_else(|| anyhow::anyhow!("missing '{gck}'"))?;
        let ucm = store
            .meta(&uck)
            .ok_or_else(|| anyhow::anyhow!("missing '{uck}'"))?;
        let gsm = store
            .meta(&gsk)
            .ok_or_else(|| anyhow::anyhow!("missing '{gsk}'"))?;
        let usm = store
            .meta(&usk)
            .ok_or_else(|| anyhow::anyhow!("missing '{usk}'"))?;
        let (gc, uc) = (store.read_tensor(&gck)?, store.read_tensor(&uck)?);
        let (mut gs, mut us) = (store.read_tensor(&gsk)?, store.read_tensor(&usk)?);
        let common = sg.abs().max(su.abs()).max(1e-30);
        if (sg - common).abs() > 1e-12 {
            rescale_fp8_e4m3_inplace(&mut gs, sg / common);
        }
        if (su - common).abs() > 1e-12 {
            rescale_fp8_e4m3_inplace(&mut us, su / common);
        }
        let chunk = gcm.shape[0] / tp;
        let (mut c_ranks, mut s_ranks) = (Vec::with_capacity(tp), Vec::with_capacity(tp));
        for r in 0..tp {
            let gcr = row_slice_bytes(&gc, &gcm.shape, 1, r * chunk, chunk)?;
            let ucr = row_slice_bytes(&uc, &ucm.shape, 1, r * chunk, chunk)?;
            let gsr = row_slice_bytes(&gs, &gsm.shape, 1, r * chunk, chunk)?;
            let usr = row_slice_bytes(&us, &usm.shape, 1, r * chunk, chunk)?;
            c_ranks.push(concat_rows(&[gcr, ucr]));
            s_ranks.push(concat_rows(&[gsr, usr]));
        }
        return Ok(vec![
            ShardedTensor {
                canon: format!("{canon_prefix}.weight_packed"),
                dtype: "nvfp4_e2m1",
                layout: "nvfp4_raw",
                global_scale: common,
                shape: vec![(2 * chunk) as i64, gcm.shape[1] as i64],
                per_rank: c_ranks,
            },
            ShardedTensor {
                canon: format!("{canon_prefix}.weight_scale"),
                dtype: "fp8_e4m3",
                layout: "nvfp4_raw",
                global_scale: common,
                shape: vec![(2 * chunk) as i64, gsm.shape[1] as i64],
                per_rank: s_ranks,
            },
        ]);
    }
    Ok(vec![prepare_fused_gate_up_fp16(
        store,
        &format!("{gate_prefix}.weight"),
        &format!("{up_prefix}.weight"),
        format!("{canon_prefix}.weight"),
        tp,
    )?])
}

pub(crate) fn prepare_fused_gate_up_fp16(
    store: &RawSafetensorsStore,
    gate_key: &str,
    up_key: &str,
    canon: String,
    tp: usize,
) -> Result<ShardedTensor> {
    let gm = store
        .meta(gate_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{gate_key}'"))?;
    let um = store
        .meta(up_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{up_key}'"))?;
    if !gm.shape[0].is_multiple_of(tp) || !um.shape[0].is_multiple_of(tp) {
        bail!("gate/up rows not divisible by tp={tp}");
    }
    let chunk = gm.shape[0] / tp;
    let cols = gm.shape[1];
    let (g_dtype, g_raw) = read_tensor_fp16_if_fp8(store, gate_key)?;
    let (u_dtype, u_raw) = read_tensor_fp16_if_fp8(store, up_key)?;
    let (geb, ueb) = (g_dtype.elem_bytes(), u_dtype.elem_bytes());
    let mut per_rank = Vec::with_capacity(tp);
    for r in 0..tp {
        let g = bytes_to_fp16_raw(
            g_dtype,
            row_slice_bytes(&g_raw, &gm.shape, geb, r * chunk, chunk)?,
        )?;
        let u = bytes_to_fp16_raw(
            u_dtype,
            row_slice_bytes(&u_raw, &um.shape, ueb, r * chunk, chunk)?,
        )?;
        per_rank.push(concat_rows(&[&g, &u]));
    }
    Ok(ShardedTensor {
        canon,
        dtype: "fp16",
        layout: "row_major",
        global_scale: 1.0,
        shape: vec![(2 * chunk) as i64, cols as i64],
        per_rank,
    })
}

pub(crate) fn emit_sharded_fp16(
    writers: &mut [StreamingOnecwWriter],
    store: &RawSafetensorsStore,
    src_key: &str,
    canon: &str,
    axis: usize,
) -> Result<()> {
    write_sharded_tensor(
        writers,
        &prepare_sharded_fp16(
            store,
            src_key,
            canon.to_string(),
            axis,
            writers.len(),
            packer_threads(),
        )?,
    )
}

pub(crate) fn emit_kv_sharded_fp16(
    writers: &mut [StreamingOnecwWriter],
    store: &RawSafetensorsStore,
    src_key: &str,
    canon: &str,
    num_kv_heads: usize,
    head_dim: usize,
) -> Result<()> {
    write_sharded_tensor(
        writers,
        &prepare_kv_sharded_fp16(
            store,
            src_key,
            canon.to_string(),
            num_kv_heads,
            head_dim,
            writers.len(),
            packer_threads(),
        )?,
    )
}

pub(crate) fn emit_fused_gate_up_fp16(
    writers: &mut [StreamingOnecwWriter],
    store: &RawSafetensorsStore,
    gate_key: &str,
    up_key: &str,
    canon: &str,
) -> Result<()> {
    write_sharded_tensor(
        writers,
        &prepare_fused_gate_up_fp16(store, gate_key, up_key, canon.to_string(), writers.len())?,
    )
}
