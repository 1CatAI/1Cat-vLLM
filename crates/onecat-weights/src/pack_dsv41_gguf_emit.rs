// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 GGUF tensor emission: replicated and TP-split dense tensors
// (raw GGML blocks where the rank slice keeps whole blocks, else FP16) and the routed experts
// split "down rows" (see `pack_dsv41_gguf`).

use anyhow::{Result, bail};

use crate::gguf::{GgufSource, dequant_to_f16};
use crate::gguf_pack::can_pack_native_gguf;
use crate::pack_dsv41_gguf_spec::Dsv41Tensors;
use crate::pack_dsv41_layers::{PreparedRepEntry, PreparedShardedEntry};
use crate::pack_qwen4_aux::{packer_threads, run_ordered_pipeline, write_ranks_parallel};
use crate::source::{SourceDtype, SourceTensorMeta, WeightSource};
use crate::stream_writer::StreamingOnecwWriter;

const EXPERT_BATCH: usize = 16;

fn f16_le(vals: &[u16]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub(crate) fn dequant_rows_f16(
    src: &GgufSource,
    key: &str,
    meta: &SourceTensorMeta,
    row_start: usize,
    rows: usize,
) -> Result<Vec<u8>> {
    let raw = read_flat_rows(src, key, row_start, rows)?;
    let mut out = vec![0u16; rows * meta.shape.last().copied().unwrap_or(0)];
    dequant_to_f16(meta.dtype, &raw, &mut out)?;
    Ok(f16_le(&out))
}

fn read_f32_vec(src: &GgufSource, key: &str, meta: &SourceTensorMeta) -> Result<Vec<u8>> {
    if meta.dtype == SourceDtype::F32 {
        return src.read_tensor_vec(key);
    }
    Ok(src
        .read_tensor_f16(key)?
        .into_iter()
        .flat_map(|h| crate::gguf::f16_to_f32(h).to_le_bytes())
        .collect())
}

fn shape_i64(shape: &[usize]) -> Vec<i64> {
    shape.iter().map(|&d| d as i64).collect()
}

/// Replicated FP16 copy (norms, router, compressor, indexer K, HC mixes).
pub(crate) fn rep_f16(t: &Dsv41Tensors<'_>, canon: &str, name: String) -> Result<PreparedRepEntry> {
    let (k, m) = t.req(canon)?;
    Ok(PreparedRepEntry {
        name,
        bytes: f16_le(&t.src.read_tensor_f16(k)?),
        dtype: "fp16",
        layout: "row_major",
        shape: shape_i64(&m.shape),
    })
}

fn rep_f32(t: &Dsv41Tensors<'_>, canon: &str, name: String) -> Result<PreparedRepEntry> {
    let (k, m) = t.req(canon)?;
    Ok(PreparedRepEntry {
        name,
        bytes: read_f32_vec(t.src, k, m)?,
        dtype: "fp32",
        layout: "row_major",
        shape: shape_i64(&m.shape),
    })
}

/// Replicated linear: raw GGML blocks when K is block-aligned, else FP16.
fn rep_linear(t: &Dsv41Tensors<'_>, canon: &str, name: String) -> Result<PreparedRepEntry> {
    let (k, m) = t.req(canon)?;
    if m.shape.len() == 2
        && let Some(tag) = can_pack_native_gguf(m.dtype, 0, m.shape[1])
    {
        return Ok(PreparedRepEntry {
            name,
            bytes: t.src.read_tensor_vec(k)?,
            dtype: tag,
            layout: "gguf_native",
            shape: shape_i64(&m.shape),
        });
    }
    rep_f16(t, canon, name)
}

/// Row-split linear (`rows` = each rank's output rows): raw GGML blocks when the rows' K is
/// block-aligned, else FP16. `parts` are `(canon, first row of rank 0, rows per rank)` stacked
/// in order for each rank; a 3D tensor is read as `[outer * rows, K]` (wo_a's groups).
fn row_split(
    t: &Dsv41Tensors<'_>,
    name: String,
    parts: &[(&str, usize, usize)],
    tp: usize,
) -> Result<PreparedShardedEntry> {
    let first_canon = parts
        .first()
        .map(|p| p.0)
        .ok_or_else(|| anyhow::anyhow!("'{name}': nothing to split"))?;
    let (_, first) = t.req(first_canon)?;
    let cols = *first.shape.last().unwrap_or(&0);
    let tag = parts
        .iter()
        .map(|p| t.req(p.0).map(|(_, m)| m.dtype))
        .collect::<Result<Vec<_>>>()?
        .windows(2)
        .all(|w| w[0] == w[1])
        .then(|| can_pack_native_gguf(first.dtype, 0, cols))
        .flatten();
    let mut per_rank = Vec::with_capacity(tp);
    let mut total_rows = 0usize;
    for r in 0..tp {
        let mut bytes = Vec::new();
        total_rows = 0;
        for &(canon, base, rows) in parts {
            let (k, m) = t.req(canon)?;
            let start = base + r * rows;
            if tag.is_some() {
                bytes.extend_from_slice(&read_flat_rows(t.src, k, start, rows)?);
            } else {
                bytes.extend_from_slice(&dequant_rows_f16(t.src, k, m, start, rows)?);
            }
            total_rows += rows;
        }
        per_rank.push(bytes);
    }
    Ok(PreparedShardedEntry {
        name,
        dtype: tag.unwrap_or("fp16"),
        layout: if tag.is_some() {
            "gguf_native"
        } else {
            "row_major"
        },
        shape: vec![total_rows as i64, cols as i64],
        per_rank,
    })
}

/// Rows `[row_start, row_start + rows)` of `key` viewed as 2D `[outer * rows, K]`: a 3D tensor's
/// outer slices are contiguous rows of that view.
fn read_flat_rows(src: &GgufSource, key: &str, row_start: usize, rows: usize) -> Result<Vec<u8>> {
    let m = src
        .meta(key)
        .ok_or_else(|| anyhow::anyhow!("missing '{key}'"))?;
    if m.shape.len() == 2 {
        return src.read_row_slice(key, row_start, rows);
    }
    let row_bytes = m.dtype.row_bytes(*m.shape.last().unwrap_or(&0))?;
    let inner_rows = m
        .shape
        .get(m.shape.len().wrapping_sub(2))
        .copied()
        .unwrap_or(0);
    if inner_rows == 0 {
        bail!("'{key}' {:?} has no rows", m.shape);
    }
    let mut out = Vec::with_capacity(rows * row_bytes);
    let mut row = row_start;
    while row < row_start + rows {
        let (outer, in_row) = (row / inner_rows, row % inner_rows);
        let n = (inner_rows - in_row).min(row_start + rows - row);
        let block = src.read_row_slice(key, outer, 1)?;
        let part = block
            .get(in_row * row_bytes..(in_row + n) * row_bytes)
            .ok_or_else(|| anyhow::anyhow!("'{key}' short read at row {row}"))?;
        out.extend_from_slice(part);
        row += n;
    }
    Ok(out)
}

/// Column-split linear (K split): raw GGML blocks when each rank's K slice is block-aligned,
/// else FP16 restored from whole rows.
fn col_split(
    t: &Dsv41Tensors<'_>,
    canon: &str,
    name: String,
    tp: usize,
) -> Result<PreparedShardedEntry> {
    let (k, m) = t.req(canon)?;
    if m.shape.len() != 2 || !m.shape[1].is_multiple_of(tp) {
        bail!("'{k}' {:?}: columns not divisible by tp={tp}", m.shape);
    }
    let (rows, cols) = (m.shape[0], m.shape[1]);
    let local = cols / tp;
    let native = (0..tp).all(|r| can_pack_native_gguf(m.dtype, r * local, local).is_some());
    let per_rank = if native {
        (0..tp)
            .map(|r| t.src.read_col_slice(k, r * local, local))
            .collect::<Result<Vec<_>>>()?
    } else {
        let full = dequant_rows_f16(t.src, k, m, 0, rows)?;
        (0..tp)
            .map(|r| {
                let mut out = Vec::with_capacity(rows * local * 2);
                for row in 0..rows {
                    let off = (row * cols + r * local) * 2;
                    out.extend_from_slice(&full[off..off + local * 2]);
                }
                out
            })
            .collect()
    };
    Ok(PreparedShardedEntry {
        name,
        dtype: if native {
            m.dtype.onecw_gguf_dtype_str().unwrap_or("fp16")
        } else {
            "fp16"
        },
        layout: if native { "gguf_native" } else { "row_major" },
        shape: vec![rows as i64, local as i64],
        per_rank,
    })
}

/// FP16 / FP32 rows split evenly over ranks (indexer projections, attention sinks).
fn row_split_float(
    t: &Dsv41Tensors<'_>,
    canon: &str,
    name: String,
    tp: usize,
    fp32: bool,
) -> Result<PreparedShardedEntry> {
    let (k, m) = t.req(canon)?;
    if !m.shape[0].is_multiple_of(tp) {
        bail!("'{k}' rows {} not divisible by tp={tp}", m.shape[0]);
    }
    let rows = m.shape[0] / tp;
    let inner: usize = m.shape[1..].iter().product();
    let per_rank = if fp32 {
        let all = read_f32_vec(t.src, k, m)?;
        (0..tp)
            .map(|r| all[r * rows * inner * 4..(r + 1) * rows * inner * 4].to_vec())
            .collect()
    } else {
        (0..tp)
            .map(|r| dequant_rows_f16(t.src, k, m, r * rows, rows))
            .collect::<Result<Vec<_>>>()?
    };
    let mut shape = vec![rows as i64];
    shape.extend(m.shape[1..].iter().map(|&d| d as i64));
    Ok(PreparedShardedEntry {
        name,
        dtype: if fp32 { "fp32" } else { "fp16" },
        layout: "row_major",
        shape,
        per_rank,
    })
}

pub(crate) fn prepare_rep_layer(t: &Dsv41Tensors<'_>, l: usize) -> Result<Vec<PreparedRepEntry>> {
    let (b, lp) = (format!("blk.{l}"), format!("layers.{l}"));
    let mut out = Vec::with_capacity(20);
    for (g, c) in [
        ("attn_norm.weight", "attn_norm.weight"),
        ("ffn_norm.weight", "ffn_norm.weight"),
        ("attn_q_a_norm.weight", "attn.q_norm.weight"),
        ("attn_kv_a_norm.weight", "attn.kv_norm.weight"),
    ] {
        out.push(rep_f16(t, &format!("{b}.{g}"), format!("{lp}.{c}"))?);
    }
    for hc in ["hc_attn", "hc_ffn"] {
        out.push(rep_f16(
            t,
            &format!("{b}.{hc}_fn.weight"),
            format!("{lp}.{hc}_fn.weight"),
        )?);
        out.push(rep_f32(
            t,
            &format!("{b}.{hc}_base.weight"),
            format!("{lp}.{hc}_base"),
        )?);
        out.push(rep_f32(
            t,
            &format!("{b}.{hc}_scale.weight"),
            format!("{lp}.{hc}_scale"),
        )?);
    }
    out.push(rep_linear(
        t,
        &format!("{b}.attn_q_a.weight"),
        format!("{lp}.attn.wq_a.weight"),
    )?);
    out.push(rep_linear(
        t,
        &format!("{b}.attn_kv.weight"),
        format!("{lp}.attn.wkv.weight"),
    )?);
    for (g, c) in [
        ("attn_compressor_kv.weight", "attn.compressor.wkv.weight"),
        ("attn_compressor_norm.weight", "attn.compressor.norm.weight"),
        (
            "attn_compressor_gate.weight",
            "attn.compressor.wgate.weight",
        ),
        ("indexer.attn_k.weight", "attn.indexer.wk.weight"),
        ("indexer.k_norm.weight", "attn.indexer.k_norm.weight"),
    ] {
        let canon = format!("{b}.{g}");
        if t.meta(&canon).is_some() {
            out.push(rep_f16(t, &canon, format!("{lp}.{c}"))?);
        }
    }
    out.push(rep_f16(
        t,
        &format!("{b}.ffn_gate_inp.weight"),
        format!("{lp}.ffn.gate.weight"),
    )?);
    out.push(rep_f32(
        t,
        &format!("{b}.exp_probs_b.bias"),
        format!("{lp}.ffn.gate.bias"),
    )?);
    let vl = format!("{b}.exp_probs_b_vl.bias");
    if t.meta(&vl).is_some() {
        out.push(rep_f32(t, &vl, format!("{lp}.ffn.gate.bias_vl"))?);
    }
    Ok(out)
}

pub(crate) fn prepare_sharded_layer(
    t: &Dsv41Tensors<'_>,
    l: usize,
    tp: usize,
) -> Result<Vec<PreparedShardedEntry>> {
    let (b, lp) = (format!("blk.{l}"), format!("layers.{l}"));
    let mut out = Vec::with_capacity(10);
    let qb = format!("{b}.attn_q_b.weight");
    let (_, qbm) = t.req(&qb)?;
    out.push(row_split(
        t,
        format!("{lp}.attn.wq_b.weight"),
        &[(&qb, 0, qbm.shape[0] / tp)],
        tp,
    )?);
    // wo_a: [groups, rows, K] -> [groups * rows, K], group-major; each rank owns whole groups.
    let oa = format!("{b}.attn_output_a.weight");
    let (_, oam) = t.req(&oa)?;
    let oa_rows: usize = oam.shape[..oam.shape.len() - 1].iter().product();
    if !oa_rows.is_multiple_of(tp) {
        bail!("'{oa}' rows {oa_rows} not divisible by tp={tp}");
    }
    out.push(row_split(
        t,
        format!("{lp}.attn.wo_a.weight"),
        &[(&oa, 0, oa_rows / tp)],
        tp,
    )?);
    out.push(col_split(
        t,
        &format!("{b}.attn_output_b.weight"),
        format!("{lp}.attn.wo_b.weight"),
        tp,
    )?);
    out.push(row_split_float(
        t,
        &format!("{b}.attn_sinks.weight"),
        format!("{lp}.attn.attn_sink"),
        tp,
        true,
    )?);
    let iqb = format!("{b}.indexer.attn_q_b.weight");
    if t.meta(&iqb).is_some() {
        out.push(row_split_float(
            t,
            &iqb,
            format!("{lp}.attn.indexer.wq_b.weight"),
            tp,
            false,
        )?);
        out.push(row_split_float(
            t,
            &format!("{b}.indexer.proj.weight"),
            format!("{lp}.attn.indexer.weights_proj.weight"),
            tp,
            false,
        )?);
    }
    let (gs, us) = (
        format!("{b}.ffn_gate_shexp.weight"),
        format!("{b}.ffn_up_shexp.weight"),
    );
    let (_, gsm) = t.req(&gs)?;
    if !gsm.shape[0].is_multiple_of(tp) {
        bail!("'{gs}' rows {} not divisible by tp={tp}", gsm.shape[0]);
    }
    let sl = gsm.shape[0] / tp;
    out.push(row_split(
        t,
        format!("{lp}.ffn.shared_experts.gate_up_proj.weight"),
        &[(&gs, 0, sl), (&us, 0, sl)],
        tp,
    )?);
    out.push(col_split(
        t,
        &format!("{b}.ffn_down_shexp.weight"),
        format!("{lp}.ffn.shared_experts.down_proj.weight"),
        tp,
    )?);
    let wkv = format!("{b}.engram_wkv.weight");
    if let Some(m) = t.meta(&wkv) {
        if !m.shape[0].is_multiple_of(tp) {
            bail!("'{wkv}' rows {} not divisible by tp={tp}", m.shape[0]);
        }
        out.push(row_split(
            t,
            format!("{lp}.engram.wkv.weight"),
            &[(&wkv, 0, m.shape[0] / tp)],
            tp,
        )?);
    }
    Ok(out)
}

/// Streams one layer's routed experts ("down rows") into every rank:
/// `w13.weight` [E, 2 * I/tp, H] (gate rows then up rows of the rank's intermediate slice) and
/// `w2.weight` [E, H/tp, I] (the rank's hidden rows over the full intermediate), raw GGML bytes.
pub(crate) fn emit_gguf_experts_down_rows(
    writers: &mut [StreamingOnecwWriter],
    t: &Dsv41Tensors<'_>,
    l: usize,
) -> Result<()> {
    let tp = writers.len();
    let lp = format!("layers.{l}");
    let (gk, gm) = t.req(&format!("blk.{l}.ffn_gate_exps.weight"))?;
    let (uk, um) = t.req(&format!("blk.{l}.ffn_up_exps.weight"))?;
    let (dk, dm) = t.req(&format!("blk.{l}.ffn_down_exps.weight"))?;
    let (e_cnt, inter, hidden) = (gm.shape[0], gm.shape[1], gm.shape[2]);
    if gm.dtype != um.dtype || um.shape != gm.shape || dm.shape != [e_cnt, hidden, inter] {
        bail!(
            "layer {l}: expert gate {:?} {:?} / up {:?} {:?} / down {:?} do not match",
            gm.dtype,
            gm.shape,
            um.dtype,
            um.shape,
            dm.shape
        );
    }
    if !inter.is_multiple_of(tp) || !hidden.is_multiple_of(tp) {
        bail!("layer {l}: experts I={inter} H={hidden} not divisible by tp={tp}");
    }
    let (i_loc, h_loc) = (inter / tp, hidden / tp);
    let w13_tag = can_pack_native_gguf(gm.dtype, 0, hidden).ok_or_else(|| {
        anyhow::anyhow!(
            "layer {l}: {:?} gate/up rows of K={hidden} are not whole GGML blocks",
            gm.dtype
        )
    })?;
    let w2_tag = can_pack_native_gguf(dm.dtype, 0, inter).ok_or_else(|| {
        anyhow::anyhow!(
            "layer {l}: {:?} down rows of K={inter} are not whole GGML blocks",
            dm.dtype
        )
    })?;
    if !i_loc.is_multiple_of(32) {
        bail!("layer {l}: per-rank intermediate {i_loc} is not a multiple of 32 (Q8_1 groups)");
    }
    let (g_row, d_row) = (gm.dtype.row_bytes(hidden)?, dm.dtype.row_bytes(inter)?);
    let batches = e_cnt.div_ceil(EXPERT_BATCH);
    let workers = packer_threads().min(4);

    // W13: per expert, the rank's gate rows then its up rows.
    let w13_expert = 2 * i_loc * g_row;
    for w in writers.iter_mut() {
        w.begin_streamed_tensor(
            format!("{lp}.ffn.experts.w13.weight"),
            w13_tag,
            "gguf_native",
            vec![e_cnt as i64, (2 * i_loc) as i64, hidden as i64],
            (e_cnt * w13_expert) as u64,
            false,
            1.0,
        )?;
    }
    run_ordered_pipeline(
        batches,
        3,
        workers,
        |bi| -> Result<Vec<Vec<u8>>> {
            let e0 = bi * EXPERT_BATCH;
            let cnt = EXPERT_BATCH.min(e_cnt - e0);
            let gate = t.src.read_row_slice(gk, e0, cnt)?;
            let up = t.src.read_row_slice(uk, e0, cnt)?;
            let mut ranks: Vec<Vec<u8>> = (0..tp)
                .map(|_| Vec::with_capacity(cnt * w13_expert))
                .collect();
            for e in 0..cnt {
                let base = e * inter * g_row;
                for (r, buf) in ranks.iter_mut().enumerate() {
                    let s = base + r * i_loc * g_row;
                    buf.extend_from_slice(&gate[s..s + i_loc * g_row]);
                    buf.extend_from_slice(&up[s..s + i_loc * g_row]);
                }
            }
            Ok(ranks)
        },
        |_bi, ranks| write_ranks_parallel(writers, |r, w| w.write_streamed_chunk(&ranks[r])),
    )?;
    write_ranks_parallel(writers, |_r, w| w.end_streamed_tensor(0))?;

    // W2: per expert, the rank's hidden rows over the whole intermediate.
    let w2_expert = h_loc * d_row;
    for w in writers.iter_mut() {
        w.begin_streamed_tensor(
            format!("{lp}.ffn.experts.w2.weight"),
            w2_tag,
            "gguf_native",
            vec![e_cnt as i64, h_loc as i64, inter as i64],
            (e_cnt * w2_expert) as u64,
            false,
            1.0,
        )?;
    }
    run_ordered_pipeline(
        batches,
        3,
        workers,
        |bi| -> Result<Vec<Vec<u8>>> {
            let e0 = bi * EXPERT_BATCH;
            let cnt = EXPERT_BATCH.min(e_cnt - e0);
            let down = t.src.read_row_slice(dk, e0, cnt)?;
            let mut ranks: Vec<Vec<u8>> = (0..tp)
                .map(|_| Vec::with_capacity(cnt * w2_expert))
                .collect();
            for e in 0..cnt {
                let base = e * hidden * d_row;
                for (r, buf) in ranks.iter_mut().enumerate() {
                    let s = base + r * w2_expert;
                    buf.extend_from_slice(&down[s..s + w2_expert]);
                }
            }
            Ok(ranks)
        },
        |_bi, ranks| write_ranks_parallel(writers, |r, w| w.write_streamed_chunk(&ranks[r])),
    )?;
    write_ranks_parallel(writers, |_r, w| w.end_streamed_tensor(0))
}
