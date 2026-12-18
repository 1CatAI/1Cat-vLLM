// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 & DSpark5 parallel FP8/MXFP4 layer emission & verification.

use std::path::Path;

use anyhow::{Result, bail};

use crate::onecw_writer::{OnecwFile, OnecwWriteStats};
use crate::pack_ops::concat_rows;
use crate::pack_qwen4_aux::{
    append_col_split_tp, packer_threads, parallel_bytes_to_fp16, row_slice_bytes,
    run_ordered_pipeline, split_cols_tp, write_ranks_parallel,
};
use crate::st_reader::RawSafetensorsStore;
use crate::stream_writer::{StreamingOnecwWriter, bytes_to_f32_raw};

const MXFP4_EXPERT_BATCH: usize = 16;

#[derive(Clone, Copy)]
pub(crate) enum Fp8Mode {
    Replicated,
    Col,
    Row,
}

pub(crate) struct PreparedRepEntry {
    pub(crate) name: String,
    pub(crate) bytes: Vec<u8>,
    pub(crate) dtype: &'static str,
    pub(crate) layout: &'static str,
    pub(crate) shape: Vec<i64>,
}

pub(crate) struct PreparedShardedEntry {
    pub(crate) name: String,
    pub(crate) dtype: &'static str,
    pub(crate) layout: &'static str,
    pub(crate) shape: Vec<i64>,
    pub(crate) per_rank: Vec<Vec<u8>>,
}

pub(crate) fn emit_rep_bytes(
    writers: &mut [StreamingOnecwWriter],
    name: &str,
    bytes: &[u8],
    dtype: &str,
    layout: &str,
    shape: Vec<i64>,
    checksum: bool,
) -> Result<()> {
    let nbytes = bytes.len() as u64;
    for w in writers.iter_mut() {
        let data = if w.omits_replicated_bytes() {
            None
        } else {
            Some(bytes)
        };
        w.add_tensor(
            name,
            data,
            dtype,
            layout,
            shape.clone(),
            nbytes,
            true,
            1.0,
            checksum,
        )?;
    }
    Ok(())
}

pub(crate) fn emit_rep_fp16(
    writers: &mut [StreamingOnecwWriter],
    store: &RawSafetensorsStore,
    src_key: &str,
    canon: &str,
    checksum: bool,
) -> Result<()> {
    let m = store
        .meta(src_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{src_key}'"))?;
    let f16 = parallel_bytes_to_fp16(m.dtype, &store.read_tensor(src_key)?)?;
    let shape: Vec<i64> = m.shape.iter().map(|&d| d as i64).collect();
    emit_rep_bytes(writers, canon, &f16, "fp16", "row_major", shape, checksum)
}

pub(crate) fn emit_rep_fp32(
    writers: &mut [StreamingOnecwWriter],
    store: &RawSafetensorsStore,
    src_key: &str,
    canon: &str,
    checksum: bool,
) -> Result<()> {
    let m = store
        .meta(src_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{src_key}'"))?;
    let f32b = bytes_to_f32_raw(m.dtype, &store.read_tensor(src_key)?)?;
    let shape: Vec<i64> = m.shape.iter().map(|&d| d as i64).collect();
    emit_rep_bytes(writers, canon, &f32b, "fp32", "row_major", shape, checksum)
}

pub(crate) fn prepare_rep_fp16_entry(
    store: &RawSafetensorsStore,
    src_key: &str,
    canon: String,
) -> Result<PreparedRepEntry> {
    let m = store
        .meta(src_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{src_key}'"))?;
    let bytes = parallel_bytes_to_fp16(m.dtype, &store.read_tensor(src_key)?)?;
    let shape: Vec<i64> = m.shape.iter().map(|&d| d as i64).collect();
    Ok(PreparedRepEntry {
        name: canon,
        bytes,
        dtype: "fp16",
        layout: "row_major",
        shape,
    })
}

pub(crate) fn prepare_rep_fp32_entry(
    store: &RawSafetensorsStore,
    src_key: &str,
    canon: String,
) -> Result<PreparedRepEntry> {
    let m = store
        .meta(src_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{src_key}'"))?;
    let bytes = bytes_to_f32_raw(m.dtype, &store.read_tensor(src_key)?)?;
    let shape: Vec<i64> = m.shape.iter().map(|&d| d as i64).collect();
    Ok(PreparedRepEntry {
        name: canon,
        bytes,
        dtype: "fp32",
        layout: "row_major",
        shape,
    })
}

pub(crate) fn prepare_rep_fp8_linear_entries(
    store: &RawSafetensorsStore,
    hf_prefix: &str,
    canon_prefix: &str,
) -> Result<[PreparedRepEntry; 2]> {
    let wk = format!("{hf_prefix}.weight");
    let sk_scale = format!("{hf_prefix}.scale");
    let sk = if store.has(&sk_scale) {
        sk_scale
    } else {
        format!("{hf_prefix}.weight_scale_inv")
    };
    let wm = store
        .meta(&wk)
        .ok_or_else(|| anyhow::anyhow!("missing '{wk}'"))?;
    let sm = store
        .meta(&sk)
        .ok_or_else(|| anyhow::anyhow!("missing '{sk}'"))?;
    let wb = store.read_tensor(&wk)?;
    let sb = bytes_to_f32_raw(sm.dtype, &store.read_tensor(&sk)?)?;
    Ok([
        PreparedRepEntry {
            name: format!("{canon_prefix}.weight"),
            bytes: wb,
            dtype: wm.dtype.onecw_name(),
            layout: "fp8_block32",
            shape: wm.shape.iter().map(|&d| d as i64).collect(),
        },
        PreparedRepEntry {
            name: format!("{canon_prefix}.weight_scale_inv"),
            bytes: sb,
            dtype: "fp32",
            layout: "fp8_block32",
            shape: sm.shape.iter().map(|&d| d as i64).collect(),
        },
    ])
}

pub(crate) fn prepare_sharded_fp8_linear_entries(
    store: &RawSafetensorsStore,
    hf_prefix: &str,
    canon_prefix: &str,
    mode: Fp8Mode,
    tp: usize,
) -> Result<[PreparedShardedEntry; 2]> {
    let wk = format!("{hf_prefix}.weight");
    let sk_scale = format!("{hf_prefix}.scale");
    let sk = if store.has(&sk_scale) {
        sk_scale
    } else {
        format!("{hf_prefix}.weight_scale_inv")
    };
    let wm = store
        .meta(&wk)
        .ok_or_else(|| anyhow::anyhow!("missing '{wk}'"))?;
    let sm = store
        .meta(&sk)
        .ok_or_else(|| anyhow::anyhow!("missing '{sk}'"))?;
    let w_dtype = wm.dtype.onecw_name();
    let dim = usize::from(matches!(mode, Fp8Mode::Row));
    if !wm.shape[dim].is_multiple_of(tp) || !sm.shape[dim].is_multiple_of(tp) {
        bail!(
            "cannot shard '{hf_prefix}' w={:?} s={:?} along dim={dim} for tp={tp}",
            wm.shape,
            sm.shape
        );
    }
    let wc = wm.shape[dim] / tp;
    let sc = sm.shape[dim] / tp;
    let w_raw = store.read_tensor(&wk)?;
    let s_f32 = bytes_to_f32_raw(sm.dtype, &store.read_tensor(&sk)?)?;
    let w_eb = wm.dtype.elem_bytes();

    let (w_per_rank, w_shape, s_per_rank, s_shape) = if dim == 0 {
        let mut w_out = Vec::with_capacity(tp);
        let mut s_out = Vec::with_capacity(tp);
        for r in 0..tp {
            w_out.push(row_slice_bytes(&w_raw, &wm.shape, w_eb, r * wc, wc)?.to_vec());
            s_out.push(row_slice_bytes(&s_f32, &sm.shape, 4, r * sc, sc)?.to_vec());
        }
        (
            w_out,
            vec![wc as i64, wm.shape[1] as i64],
            s_out,
            vec![sc as i64, sm.shape[1] as i64],
        )
    } else {
        (
            split_cols_tp(&w_raw, wm.shape[0], wm.shape[1], w_eb, tp)?,
            vec![wm.shape[0] as i64, wc as i64],
            split_cols_tp(&s_f32, sm.shape[0], sm.shape[1], 4, tp)?,
            vec![sm.shape[0] as i64, sc as i64],
        )
    };

    Ok([
        PreparedShardedEntry {
            name: format!("{canon_prefix}.weight"),
            dtype: w_dtype,
            layout: "fp8_block32",
            shape: w_shape,
            per_rank: w_per_rank,
        },
        PreparedShardedEntry {
            name: format!("{canon_prefix}.weight_scale_inv"),
            dtype: "fp32",
            layout: "fp8_block32",
            shape: s_shape,
            per_rank: s_per_rank,
        },
    ])
}

pub(crate) fn write_sharded_entries_parallel(
    writers: &mut [StreamingOnecwWriter],
    entries: &[PreparedShardedEntry],
    checksum: bool,
) -> Result<()> {
    write_ranks_parallel(writers, |r, w| {
        for e in entries {
            let payload = &e.per_rank[r];
            w.add_tensor(
                &e.name,
                Some(payload),
                e.dtype,
                e.layout,
                e.shape.clone(),
                payload.len() as u64,
                false,
                1.0,
                checksum,
            )?;
        }
        Ok(())
    })
}

pub(crate) fn emit_fp8_linear(
    writers: &mut [StreamingOnecwWriter],
    store: &RawSafetensorsStore,
    hf_prefix: &str,
    canon_prefix: &str,
    mode: Fp8Mode,
    checksum: bool,
) -> Result<()> {
    if matches!(mode, Fp8Mode::Replicated) {
        let entries = prepare_rep_fp8_linear_entries(store, hf_prefix, canon_prefix)?;
        for e in entries {
            emit_rep_bytes(
                writers, &e.name, &e.bytes, e.dtype, e.layout, e.shape, checksum,
            )?;
        }
        return Ok(());
    }
    let entries =
        prepare_sharded_fp8_linear_entries(store, hf_prefix, canon_prefix, mode, writers.len())?;
    write_sharded_entries_parallel(writers, &entries, checksum)
}

pub(crate) fn prepare_shared_expert_fp8_entries(
    store: &RawSafetensorsStore,
    src_lp: &str,
    dst_lp: &str,
    tp: usize,
) -> Result<Vec<PreparedShardedEntry>> {
    let sp = format!("{src_lp}.ffn.shared_experts");
    let dp = format!("{dst_lp}.ffn.shared_experts");
    let w1k = format!("{sp}.w1.weight");
    let w3k = format!("{sp}.w3.weight");
    let s1k = if store.has(&format!("{sp}.w1.scale")) {
        format!("{sp}.w1.scale")
    } else {
        format!("{sp}.w1.weight_scale_inv")
    };
    let s3k = if store.has(&format!("{sp}.w3.scale")) {
        format!("{sp}.w3.scale")
    } else {
        format!("{sp}.w3.weight_scale_inv")
    };
    let w1m = store
        .meta(&w1k)
        .ok_or_else(|| anyhow::anyhow!("missing '{w1k}'"))?;
    let w3m = store
        .meta(&w3k)
        .ok_or_else(|| anyhow::anyhow!("missing '{w3k}'"))?;
    let s1m = store
        .meta(&s1k)
        .ok_or_else(|| anyhow::anyhow!("missing '{s1k}'"))?;
    let s3m = store
        .meta(&s3k)
        .ok_or_else(|| anyhow::anyhow!("missing '{s3k}'"))?;
    if !w1m.shape[0].is_multiple_of(tp)
        || !w3m.shape[0].is_multiple_of(tp)
        || !s1m.shape[0].is_multiple_of(tp)
        || !s3m.shape[0].is_multiple_of(tp)
    {
        bail!(
            "DeepSeek-V4.1 shared_experts '{sp}' rows (w1={}, w3={}, s1={}, s3={}) not divisible by tp={tp}",
            w1m.shape[0],
            w3m.shape[0],
            s1m.shape[0],
            s3m.shape[0],
        );
    }
    let inter_local = w1m.shape[0] / tp;
    let s_local = s1m.shape[0] / tp;
    let w_dtype = w1m.dtype.onecw_name();
    let w1_raw = store.read_tensor(&w1k)?;
    let w3_raw = store.read_tensor(&w3k)?;
    let s1_f32 = bytes_to_f32_raw(s1m.dtype, &store.read_tensor(&s1k)?)?;
    let s3_f32 = bytes_to_f32_raw(s3m.dtype, &store.read_tensor(&s3k)?)?;
    let (w1_eb, w3_eb) = (w1m.dtype.elem_bytes(), w3m.dtype.elem_bytes());

    let mut gu_w_ranks = Vec::with_capacity(tp);
    let mut gu_s_ranks = Vec::with_capacity(tp);
    for r in 0..tp {
        let w1r = row_slice_bytes(&w1_raw, &w1m.shape, w1_eb, r * inter_local, inter_local)?;
        let w3r = row_slice_bytes(&w3_raw, &w3m.shape, w3_eb, r * inter_local, inter_local)?;
        gu_w_ranks.push(concat_rows(&[w1r, w3r]));
        let s1r = row_slice_bytes(&s1_f32, &s1m.shape, 4, r * s_local, s_local)?;
        let s3r = row_slice_bytes(&s3_f32, &s3m.shape, 4, r * s_local, s_local)?;
        gu_s_ranks.push(concat_rows(&[s1r, s3r]));
    }
    let down = prepare_sharded_fp8_linear_entries(
        store,
        &format!("{sp}.w2"),
        &format!("{dp}.down_proj"),
        Fp8Mode::Row,
        tp,
    )?;
    let mut out = Vec::with_capacity(4);
    out.push(PreparedShardedEntry {
        name: format!("{dp}.gate_up_proj.weight"),
        dtype: w_dtype,
        layout: "fp8_block32",
        shape: vec![(2 * inter_local) as i64, w1m.shape[1] as i64],
        per_rank: gu_w_ranks,
    });
    out.push(PreparedShardedEntry {
        name: format!("{dp}.gate_up_proj.weight_scale_inv"),
        dtype: "fp32",
        layout: "fp8_block32",
        shape: vec![(2 * s_local) as i64, s1m.shape[1] as i64],
        per_rank: gu_s_ranks,
    });
    out.extend(down);
    Ok(out)
}

pub(crate) fn emit_shared_expert_fp8(
    writers: &mut [StreamingOnecwWriter],
    store: &RawSafetensorsStore,
    src_lp: &str,
    dst_lp: &str,
    checksum: bool,
) -> Result<()> {
    let entries = prepare_shared_expert_fp8_entries(store, src_lp, dst_lp, writers.len())?;
    write_sharded_entries_parallel(writers, &entries, checksum)
}

struct Mxfp4Batch {
    w_ranks: Vec<Vec<u8>>,
    s_ranks: Vec<Vec<u8>>,
}

pub(crate) fn emit_mxfp4_experts_streaming(
    writers: &mut [StreamingOnecwWriter],
    store: &RawSafetensorsStore,
    src_lp: &str,
    dst_lp: &str,
    num_experts: usize,
) -> Result<()> {
    let tp = writers.len();
    let ep0 = format!("{src_lp}.ffn.experts.0");
    let w1m = store
        .meta(&format!("{ep0}.w1.weight"))
        .ok_or_else(|| anyhow::anyhow!("missing '{ep0}.w1.weight'"))?;
    let w2m = store
        .meta(&format!("{ep0}.w2.weight"))
        .ok_or_else(|| anyhow::anyhow!("missing '{ep0}.w2.weight'"))?;
    let inter_full = w1m.shape[0];
    let h_half = w1m.shape[1];
    let hidden = w2m.shape[0];
    let h_groups = h_half / 16;

    if !inter_full.is_multiple_of(tp) {
        bail!("inter_full={inter_full} not divisible by tp={tp}");
    }
    let inter_local = inter_full / tp;
    if !inter_local.is_multiple_of(32) {
        bail!("inter_local={inter_local} must be a multiple of 32 for MXFP4");
    }
    let i_local_half = inter_local / 2;
    let i_local_groups = inter_local / 32;
    let num_batches = num_experts.div_ceil(MXFP4_EXPERT_BATCH);
    let workers = packer_threads().min(4);

    // Pass A: Bounded parallel producer-consumer stream for w13.weight + w13.scale (<= ~1 GiB RAM).
    let w13_nbytes = (num_experts * 2 * inter_local * h_half) as u64;
    let mut w13_scales: Vec<Vec<u8>> = (0..tp)
        .map(|_| Vec::with_capacity(num_experts * 2 * inter_local * h_groups))
        .collect();
    for w in writers.iter_mut() {
        w.begin_streamed_tensor(
            format!("{dst_lp}.ffn.experts.w13.weight"),
            "mxfp4_e2m1",
            "mxfp4_v41",
            vec![num_experts as i64, (2 * inter_local) as i64, h_half as i64],
            w13_nbytes,
            false,
            1.0,
        )?;
    }
    run_ordered_pipeline(
        num_batches,
        3,
        workers,
        |b_idx| -> Result<Mxfp4Batch> {
            let e_start = b_idx * MXFP4_EXPERT_BATCH;
            let e_end = (e_start + MXFP4_EXPERT_BATCH).min(num_experts);
            let cnt = e_end - e_start;
            let mut w_ranks: Vec<Vec<u8>> = (0..tp)
                .map(|_| Vec::with_capacity(cnt * 2 * inter_local * h_half))
                .collect();
            let mut s_ranks: Vec<Vec<u8>> = (0..tp)
                .map(|_| Vec::with_capacity(cnt * 2 * inter_local * h_groups))
                .collect();
            for e in e_start..e_end {
                let ep = format!("{src_lp}.ffn.experts.{e}");
                let (w1k, w3k) = (format!("{ep}.w1.weight"), format!("{ep}.w3.weight"));
                let (s1k, s3k) = (format!("{ep}.w1.scale"), format!("{ep}.w3.scale"));
                let m_w1 = store
                    .meta(&w1k)
                    .ok_or_else(|| anyhow::anyhow!("missing '{w1k}'"))?;
                let m_w3 = store
                    .meta(&w3k)
                    .ok_or_else(|| anyhow::anyhow!("missing '{w3k}'"))?;
                let m_s1 = store
                    .meta(&s1k)
                    .ok_or_else(|| anyhow::anyhow!("missing '{s1k}'"))?;
                let m_s3 = store
                    .meta(&s3k)
                    .ok_or_else(|| anyhow::anyhow!("missing '{s3k}'"))?;
                let w1_raw = store.read_tensor(&w1k)?;
                let w3_raw = store.read_tensor(&w3k)?;
                let s1_raw = store.read_tensor(&s1k)?;
                let s3_raw = store.read_tensor(&s3k)?;
                let (w1_eb, w3_eb) = (m_w1.dtype.elem_bytes(), m_w3.dtype.elem_bytes());
                let (s1_eb, s3_eb) = (m_s1.dtype.elem_bytes(), m_s3.dtype.elem_bytes());
                for r in 0..tp {
                    let row0 = r * inter_local;
                    w_ranks[r].extend_from_slice(row_slice_bytes(
                        &w1_raw,
                        &m_w1.shape,
                        w1_eb,
                        row0,
                        inter_local,
                    )?);
                    w_ranks[r].extend_from_slice(row_slice_bytes(
                        &w3_raw,
                        &m_w3.shape,
                        w3_eb,
                        row0,
                        inter_local,
                    )?);
                    s_ranks[r].extend_from_slice(row_slice_bytes(
                        &s1_raw,
                        &m_s1.shape,
                        s1_eb,
                        row0,
                        inter_local,
                    )?);
                    s_ranks[r].extend_from_slice(row_slice_bytes(
                        &s3_raw,
                        &m_s3.shape,
                        s3_eb,
                        row0,
                        inter_local,
                    )?);
                }
            }
            Ok(Mxfp4Batch { w_ranks, s_ranks })
        },
        |_b_idx, batch| {
            write_ranks_parallel(writers, |r, w| w.write_streamed_chunk(&batch.w_ranks[r]))?;
            for (dst, src) in w13_scales.iter_mut().zip(&batch.s_ranks) {
                dst.extend_from_slice(src);
            }
            Ok(())
        },
    )?;
    write_ranks_parallel(writers, |r, w| {
        w.end_streamed_tensor(0)?;
        w.add_tensor(
            format!("{dst_lp}.ffn.experts.w13.scale"),
            Some(&w13_scales[r]),
            "uint8",
            "mxfp4_v41",
            vec![
                num_experts as i64,
                (2 * inter_local) as i64,
                h_groups as i64,
            ],
            w13_scales[r].len() as u64,
            false,
            1.0,
            false,
        )
    })?;

    // Pass B: Bounded parallel producer-consumer stream for w2.weight + w2.scale (single-read col split!).
    let w2_nbytes = (num_experts * hidden * i_local_half) as u64;
    let mut w2_scales: Vec<Vec<u8>> = (0..tp)
        .map(|_| Vec::with_capacity(num_experts * hidden * i_local_groups))
        .collect();
    for w in writers.iter_mut() {
        w.begin_streamed_tensor(
            format!("{dst_lp}.ffn.experts.w2.weight"),
            "mxfp4_e2m1",
            "mxfp4_v41",
            vec![num_experts as i64, hidden as i64, i_local_half as i64],
            w2_nbytes,
            false,
            1.0,
        )?;
    }
    run_ordered_pipeline(
        num_batches,
        3,
        workers,
        |b_idx| -> Result<Mxfp4Batch> {
            let e_start = b_idx * MXFP4_EXPERT_BATCH;
            let e_end = (e_start + MXFP4_EXPERT_BATCH).min(num_experts);
            let cnt = e_end - e_start;
            let mut w_ranks: Vec<Vec<u8>> = (0..tp)
                .map(|_| Vec::with_capacity(cnt * hidden * i_local_half))
                .collect();
            let mut s_ranks: Vec<Vec<u8>> = (0..tp)
                .map(|_| Vec::with_capacity(cnt * hidden * i_local_groups))
                .collect();
            for e in e_start..e_end {
                let ep = format!("{src_lp}.ffn.experts.{e}");
                let (w2k, s2k) = (format!("{ep}.w2.weight"), format!("{ep}.w2.scale"));
                let m_w2 = store
                    .meta(&w2k)
                    .ok_or_else(|| anyhow::anyhow!("missing '{w2k}'"))?;
                let m_s2 = store
                    .meta(&s2k)
                    .ok_or_else(|| anyhow::anyhow!("missing '{s2k}'"))?;
                let w2_raw = store.read_tensor(&w2k)?;
                let s2_raw = store.read_tensor(&s2k)?;
                append_col_split_tp(
                    &w2_raw,
                    hidden,
                    i_local_half * tp,
                    m_w2.dtype.elem_bytes(),
                    &mut w_ranks,
                )?;
                append_col_split_tp(
                    &s2_raw,
                    hidden,
                    i_local_groups * tp,
                    m_s2.dtype.elem_bytes(),
                    &mut s_ranks,
                )?;
            }
            Ok(Mxfp4Batch { w_ranks, s_ranks })
        },
        |_b_idx, batch| {
            write_ranks_parallel(writers, |r, w| w.write_streamed_chunk(&batch.w_ranks[r]))?;
            for (dst, src) in w2_scales.iter_mut().zip(&batch.s_ranks) {
                dst.extend_from_slice(src);
            }
            Ok(())
        },
    )?;
    write_ranks_parallel(writers, |r, w| {
        w.end_streamed_tensor(0)?;
        w.add_tensor(
            format!("{dst_lp}.ffn.experts.w2.scale"),
            Some(&w2_scales[r]),
            "uint8",
            "mxfp4_v41",
            vec![num_experts as i64, hidden as i64, i_local_groups as i64],
            w2_scales[r].len() as u64,
            false,
            1.0,
            false,
        )
    })
}

pub(crate) fn load_embed_tokens_fp16(embed_from: &Path) -> Result<(Vec<u8>, Vec<i64>)> {
    if embed_from.is_file()
        && embed_from
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("1cw"))
    {
        let f = OnecwFile::open(embed_from)?;
        let tm = f.tensor("embed_tokens.weight").ok_or_else(|| {
            anyhow::anyhow!(
                "embed_tokens.weight not found in '{}'",
                embed_from.display()
            )
        })?;
        let raw = f.read_tensor_bytes("embed_tokens.weight")?.ok_or_else(|| {
            anyhow::anyhow!("embed_tokens.weight omitted in '{}'", embed_from.display())
        })?;
        return Ok((raw, tm.shape.clone()));
    }
    if embed_from.is_file()
        && embed_from
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        // A DeepSeek-V4.1 GGUF backbone: `token_embd.weight` restored to FP16, as its own pack
        // stores `embed_tokens.weight` (so a DSpark draft shares the backbone's exact embedding).
        let src = crate::gguf::GgufSource::open(embed_from)?;
        let e = crate::pack_dsv41_gguf_emit::rep_f16(
            &crate::pack_dsv41_gguf_spec::Dsv41Tensors::new(&src),
            "token_embd.weight",
            "embed_tokens.weight".into(),
        )?;
        return Ok((e.bytes, e.shape));
    }
    let st = RawSafetensorsStore::open(embed_from)?;
    let key = st
        .resolve_key(&["embed.weight", "model.embed_tokens.weight"])
        .ok_or_else(|| anyhow::anyhow!("embed weight missing in '{}'", embed_from.display()))?;
    let m = st
        .meta(&key)
        .ok_or_else(|| anyhow::anyhow!("missing embed metadata '{key}'"))?;
    let f16 = parallel_bytes_to_fp16(m.dtype, &st.read_tensor(&key)?)?;
    let shape: Vec<i64> = m.shape.iter().map(|&d| d as i64).collect();
    Ok((f16, shape))
}

pub(crate) fn finalize_and_verify(
    writers: Vec<StreamingOnecwWriter>,
    skip_verify: bool,
) -> Result<Vec<OnecwWriteStats>> {
    std::thread::scope(|s| -> Result<Vec<OnecwWriteStats>> {
        let mut handles = Vec::with_capacity(writers.len());
        for w in writers {
            handles.push(s.spawn(move || -> Result<OnecwWriteStats> {
                let st = w.finish()?;
                if !skip_verify {
                    let _ = OnecwFile::open(&st.path)?;
                }
                Ok(st)
            }));
        }
        let mut stats = Vec::with_capacity(handles.len());
        for h in handles {
            stats.push(
                h.join()
                    .map_err(|_| anyhow::anyhow!("rank finalize/verify worker panicked"))??,
            );
        }
        Ok(stats)
    })
}
