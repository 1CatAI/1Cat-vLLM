// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Mistral 5 (NemoChonk) streaming per-layer sharding for GDP linear attention,
// DSA sparse attention, Dense FFN, LatentMoE (MXFP4/NVFP4 512E), Shared Expert & Wide Residual.

use anyhow::{Result, bail};

use crate::pack_dsv41_layers::{
    PreparedRepEntry, PreparedShardedEntry, prepare_rep_fp16_entry, prepare_rep_fp32_entry,
    write_sharded_entries_parallel,
};
use crate::pack_mistral5::{
    LAYER_NORM_KEYS, Mistral5ExpertQuant, Mistral5PackOptions, Mistral5Spec,
    detect_expert_quant_in_layer, detect_moe_prefix, layer_has_any_weights,
};
use crate::pack_mistral5_moe::emit_mistral5_experts;
use crate::pack_ops::dequant_fp8_block_to_fp16;
use crate::pack_qwen4_aux::{
    packer_threads, parallel_bytes_to_fp16_with_threads, row_slice_bytes, split_cols_tp,
    write_ranks_parallel,
};
use crate::st_reader::{RawSafetensorsStore, RawStDtype};
use crate::stream_writer::{StreamingOnecwWriter, bytes_to_f32_raw};

const WIDE_RES_LOGIT_KEYS: &[&str] = &[
    "attention_connection.reader.read_logit",
    "attention_connection.writer.discount.retention_logit",
    "attention_connection.writer.write_logit",
    "ffn_connection.reader.read_logit",
    "ffn_connection.writer.discount.retention_logit",
    "ffn_connection.writer.write_logit",
    "shortcut_moe_reader.read_logit",
];

/// Shards a GDP Householder row-major buffer (`num_heads * householder * head_dim` rows) across
/// tensor-parallel ranks (`heads_major = true`: contiguous `[H/tp, R, D]`; `false`: interleaved
/// `[R, H, D]` gathering `[h_idx * num_heads + head_slice]`).
#[allow(clippy::too_many_arguments)]
pub fn shard_gdp_householder_rows(
    bytes: &[u8],
    num_heads: usize,
    householder: usize,
    head_dim: usize,
    row_bytes_per_elem: usize,
    tp_rank: usize,
    tp_size: usize,
    heads_major: bool,
) -> Result<Vec<u8>> {
    if tp_size == 0 || tp_rank >= tp_size {
        bail!("invalid GDP TP rank {tp_rank} for tp_size={tp_size}");
    }
    if num_heads == 0 || !num_heads.is_multiple_of(tp_size) {
        bail!("GDP num_heads={num_heads} is not divisible by tp_size={tp_size}");
    }
    if householder == 0 || head_dim == 0 || row_bytes_per_elem == 0 {
        bail!(
            "invalid GDP Householder dims: r={householder}, hd={head_dim}, rb={row_bytes_per_elem}"
        );
    }
    let expected = num_heads
        .checked_mul(householder)
        .and_then(|v| v.checked_mul(head_dim))
        .and_then(|v| v.checked_mul(row_bytes_per_elem))
        .ok_or_else(|| anyhow::anyhow!("GDP Householder byte length overflow"))?;
    if bytes.len() != expected {
        bail!(
            "GDP Householder byte len {} != expected {expected}",
            bytes.len()
        );
    }
    let (local_heads, hd_bytes) = (num_heads / tp_size, head_dim * row_bytes_per_elem);
    let head_start = tp_rank * local_heads;
    if heads_major {
        let start = head_start * householder * hd_bytes;
        return Ok(bytes[start..start + local_heads * householder * hd_bytes].to_vec());
    }
    let chunk = local_heads * hd_bytes;
    let mut out = Vec::with_capacity(householder * chunk);
    for hh in 0..householder {
        let start = (hh * num_heads + head_start) * hd_bytes;
        out.extend_from_slice(&bytes[start..start + chunk]);
    }
    Ok(out)
}

fn is_dsa_layer(store: &RawSafetensorsStore, lp: &str) -> bool {
    !store.has(&format!("{lp}.attention.w_beta.weight"))
        && (store.has(&format!("{lp}.attention.indexer.wk.weight"))
            || store.has(&format!("{lp}.attention.wq.weight")))
}

fn sharded(
    name: String,
    dtype: &'static str,
    shape: Vec<i64>,
    per_rank: Vec<Vec<u8>>,
) -> PreparedShardedEntry {
    PreparedShardedEntry {
        name,
        dtype,
        layout: "row_major",
        shape,
        per_rank,
    }
}

fn dequant_fp8_to_fp16(
    w_fp8: &[u8],
    s_f32: &[u8],
    dims: (usize, usize, usize, usize),
    max_threads: usize,
) -> Result<Vec<u8>> {
    let (rows, cols, s_rows, s_cols) = dims;
    if w_fp8.len() != rows * cols || s_f32.len() != s_rows * s_cols * 4 {
        bail!("Mistral5 FP8 dequant buffer mismatch for {dims:?}");
    }
    let threads = if s_rows == rows && rows * cols >= 2 * 1024 * 1024 {
        max_threads.min(rows.div_ceil(128).max(1))
    } else {
        1
    };
    if threads <= 1 {
        return dequant_fp8_block_to_fp16(w_fp8, s_f32, rows, cols, s_rows, s_cols);
    }
    let band = rows.div_ceil(threads);
    let chunks: Vec<Vec<u8>> = std::thread::scope(|s| -> Result<Vec<Vec<u8>>> {
        let mut hs = Vec::with_capacity(threads);
        for r0 in (0..rows).step_by(band) {
            let take = (rows - r0).min(band);
            let w_sl = &w_fp8[r0 * cols..(r0 + take) * cols];
            let s_sl = &s_f32[r0 * s_cols * 4..(r0 + take) * s_cols * 4];
            hs.push(
                s.spawn(move || dequant_fp8_block_to_fp16(w_sl, s_sl, take, cols, take, s_cols)),
            );
        }
        hs.into_iter()
            .map(|h| {
                h.join()
                    .map_err(|_| anyhow::anyhow!("Mistral5 FP8 worker panicked"))?
            })
            .collect()
    })?;
    let mut out = Vec::with_capacity(rows * cols * 2);
    for c in chunks {
        out.extend_from_slice(&c);
    }
    Ok(out)
}

fn read_linear_as_fp16(
    store: &RawSafetensorsStore,
    src_prefix: &str,
    max_threads: usize,
) -> Result<(Vec<u8>, Vec<usize>)> {
    let wk = format!("{src_prefix}.weight");
    let wm = store
        .meta(&wk)
        .ok_or_else(|| anyhow::anyhow!("missing '{wk}'"))?;
    let raw = store.read_tensor(&wk)?;
    if wm.dtype != RawStDtype::Fp8E4m3 {
        let f16 = parallel_bytes_to_fp16_with_threads(wm.dtype, &raw, max_threads)?;
        return Ok((f16, wm.shape.clone()));
    }
    if wm.shape.len() != 2 {
        bail!("FP8 weight '{wk}' must be 2D, got {:?}", wm.shape);
    }
    let sk = ["qscale_weight", "weight_scale_inv", "weight_scale", "scale"]
        .into_iter()
        .map(|s| format!("{src_prefix}.{s}"))
        .find(|k| store.has(k))
        .ok_or_else(|| anyhow::anyhow!("missing FP8 scale for '{wk}'"))?;
    let sm = store
        .meta(&sk)
        .ok_or_else(|| anyhow::anyhow!("missing '{sk}'"))?;
    let s_f32 = bytes_to_f32_raw(sm.dtype, &store.read_tensor(&sk)?)?;
    let (sr, sc) = match sm.shape.as_slice() {
        [sr, sc] => (*sr, *sc),
        [sr] => (*sr, 1),
        [] => (1, 1),
        other => bail!("unsupported FP8 scale shape {other:?} for '{sk}'"),
    };
    let f16 = dequant_fp8_to_fp16(
        &raw,
        &s_f32,
        (wm.shape[0], wm.shape[1], sr, sc),
        max_threads,
    )?;
    Ok((f16, wm.shape.clone()))
}

pub(crate) fn prepare_rep_linear_fp16(
    store: &RawSafetensorsStore,
    src_prefix: &str,
    dst_prefix: &str,
) -> Result<Vec<PreparedRepEntry>> {
    let (f16, shape) = read_linear_as_fp16(store, src_prefix, packer_threads())?;
    let mut out = vec![PreparedRepEntry {
        name: format!("{dst_prefix}.weight"),
        bytes: f16,
        dtype: "fp16",
        layout: "row_major",
        shape: shape.iter().map(|&d| d as i64).collect(),
    }];
    let qsk = format!("{src_prefix}.qscale_weight");
    if store.has(&qsk) {
        out.push(prepare_rep_fp32_entry(
            store,
            &qsk,
            format!("{dst_prefix}.qscale_weight"),
        )?);
    }
    Ok(out)
}

fn shard_2d(
    raw: &[u8],
    sh: &[usize],
    eb: usize,
    axis: usize,
    tp: usize,
) -> Result<(Vec<Vec<u8>>, Vec<i64>)> {
    if axis == 0 {
        let c = sh[0] / tp;
        let ranks = (0..tp)
            .map(|r| Ok(row_slice_bytes(raw, sh, eb, r * c, c)?.to_vec()))
            .collect::<Result<Vec<_>>>()?;
        Ok((ranks, vec![c as i64, sh[1] as i64]))
    } else {
        Ok((
            split_cols_tp(raw, sh[0], sh[1], eb, tp)?,
            vec![sh[0] as i64, (sh[1] / tp) as i64],
        ))
    }
}

pub(crate) fn prepare_sharded_linear_fp16(
    store: &RawSafetensorsStore,
    src_prefix: &str,
    dst_prefix: &str,
    axis: usize,
    tp: usize,
    max_threads: usize,
) -> Result<Vec<PreparedShardedEntry>> {
    let (f16, sh) = read_linear_as_fp16(store, src_prefix, max_threads)?;
    if sh.len() != 2 || !sh[axis].is_multiple_of(tp) {
        bail!("'{src_prefix}.weight' shape {sh:?} invalid for axis={axis} tp={tp}");
    }
    let (per_rank, shape) = shard_2d(&f16, &sh, 2, axis, tp)?;
    let mut out = vec![sharded(
        format!("{dst_prefix}.weight"),
        "fp16",
        shape,
        per_rank,
    )];
    let qsk = format!("{src_prefix}.qscale_weight");
    if let Some(sm) = store.meta(&qsk)
        && sm.shape.len() == 2
        && sm.shape[axis].is_multiple_of(tp)
    {
        let s_f32 = bytes_to_f32_raw(sm.dtype, &store.read_tensor(&qsk)?)?;
        let (sr, ss) = shard_2d(&s_f32, &sm.shape, 4, axis, tp)?;
        out.push(sharded(
            format!("{dst_prefix}.qscale_weight"),
            "fp32",
            ss,
            sr,
        ));
    }
    Ok(out)
}

#[derive(Clone, Copy)]
struct LayerCtx<'a> {
    store: &'a RawSafetensorsStore,
    tp: usize,
    threads: usize,
    heads_major: bool,
}

impl LayerCtx<'_> {
    fn push_projs(
        self,
        out: &mut Vec<PreparedShardedEntry>,
        src: &str,
        dst: &str,
        projs: &[(&str, usize)],
        optional: bool,
    ) -> Result<()> {
        for &(p, ax) in projs {
            let sp = format!("{src}.{p}");
            if optional && !self.store.has(&format!("{sp}.weight")) {
                continue;
            }
            let dp = format!("{dst}.{p}");
            out.extend(prepare_sharded_linear_fp16(
                self.store,
                &sp,
                &dp,
                ax,
                self.tp,
                self.threads,
            )?);
        }
        Ok(())
    }

    fn row_sharded(
        self,
        src_key: &str,
        dst_key: String,
        as_fp32: bool,
        squeeze_mid: bool,
    ) -> Result<PreparedShardedEntry> {
        let m = self
            .store
            .meta(src_key)
            .ok_or_else(|| anyhow::anyhow!("missing '{src_key}'"))?;
        let rows = *m
            .shape
            .first()
            .ok_or_else(|| anyhow::anyhow!("scalar '{src_key}'"))?;
        if !rows.is_multiple_of(self.tp) {
            bail!("'{src_key}' dim0={rows} not divisible by tp={}", self.tp);
        }
        let (chunk, eb) = (rows / self.tp, m.dtype.elem_bytes());
        let raw = self.store.read_tensor(src_key)?;
        let per_rank = (0..self.tp)
            .map(|r| {
                let sl = row_slice_bytes(&raw, &m.shape, eb, r * chunk, chunk)?;
                if as_fp32 {
                    bytes_to_f32_raw(m.dtype, sl)
                } else {
                    parallel_bytes_to_fp16_with_threads(m.dtype, sl, 1)
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let shape = if squeeze_mid && m.shape.len() == 3 && m.shape[1] == 1 {
            vec![chunk as i64, m.shape[2] as i64]
        } else {
            let mut s: Vec<i64> = m.shape.iter().map(|&d| d as i64).collect();
            s[0] = chunk as i64;
            s
        };
        Ok(sharded(
            dst_key,
            if as_fp32 { "fp32" } else { "fp16" },
            shape,
            per_rank,
        ))
    }

    fn hh_entry(
        self,
        name: String,
        dtype: &'static str,
        bytes: &[u8],
        g: (usize, usize, usize),
        cols: Option<usize>,
    ) -> Result<PreparedShardedEntry> {
        let rb = cols.unwrap_or(1) * if dtype == "fp32" { 4 } else { 2 };
        let ranks = (0..self.tp)
            .map(|r| {
                shard_gdp_householder_rows(bytes, g.0, g.1, g.2, rb, r, self.tp, self.heads_major)
            })
            .collect::<Result<Vec<_>>>()?;
        let lr = (g.0 * g.1 * g.2 / self.tp) as i64;
        let shape = cols.map_or_else(|| vec![lr], |c| vec![lr, c as i64]);
        Ok(sharded(name, dtype, shape, ranks))
    }

    fn push_hh(
        self,
        out: &mut Vec<PreparedShardedEntry>,
        src: &str,
        dst: &str,
        g: (usize, usize, usize),
        is_conv: bool,
    ) -> Result<()> {
        let exp = g.0 * g.1 * g.2;
        let (f16, cols) = if is_conv {
            let w_k = format!("{src}.weight");
            let wk = if self.store.has(&w_k) {
                w_k
            } else {
                src.to_string()
            };
            let m = self
                .store
                .meta(&wk)
                .ok_or_else(|| anyhow::anyhow!("missing '{wk}'"))?;
            let c = match m.shape.as_slice() {
                [r, c] | [r, 1, c] if *r == exp => *c,
                other => bail!("invalid GDP conv shape {other:?} for '{wk}'"),
            };
            let raw = self.store.read_tensor(&wk)?;
            (parallel_bytes_to_fp16_with_threads(m.dtype, &raw, 1)?, c)
        } else {
            let (f16, sh) = read_linear_as_fp16(self.store, src, self.threads)?;
            if sh.len() != 2 || sh[0] != exp {
                bail!("GDP '{src}.weight' shape {sh:?} mismatch for {g:?}");
            }
            (f16, sh[1])
        };
        out.push(self.hh_entry(format!("{dst}.weight"), "fp16", &f16, g, Some(cols))?);
        if is_conv {
            let bk = format!("{src}.bias");
            if let Some(bm) = self.store.meta(&bk) {
                let raw = self.store.read_tensor(&bk)?;
                let bf = parallel_bytes_to_fp16_with_threads(bm.dtype, &raw, 1)?;
                out.push(self.hh_entry(format!("{dst}.bias"), "fp16", &bf, g, None)?);
            }
        } else {
            let qk = format!("{src}.qscale_weight");
            if let Some(sm) = self.store.meta(&qk)
                && sm.shape.len() == 2
                && sm.shape[0] == exp
            {
                let sf = bytes_to_f32_raw(sm.dtype, &self.store.read_tensor(&qk)?)?;
                let qn = format!("{dst}.qscale_weight");
                out.push(self.hh_entry(qn, "fp32", &sf, g, Some(sm.shape[1]))?);
            }
        }
        Ok(())
    }
}

fn push_opt_rep(
    store: &RawSafetensorsStore,
    out: &mut Vec<PreparedRepEntry>,
    src_lp: &str,
    dst_lp: &str,
    keys: &[&str],
    as_fp32: bool,
) -> Result<()> {
    for &suf in keys {
        let k = format!("{src_lp}.{suf}");
        if store.has(&k) {
            let dst = format!("{dst_lp}.{suf}");
            out.push(if as_fp32 {
                prepare_rep_fp32_entry(store, &k, dst)?
            } else {
                prepare_rep_fp16_entry(store, &k, dst)?
            });
        }
    }
    Ok(())
}

/// Prepares all replicated tensors for one Mistral 5 layer (`layers.{i}` or `mtp_layers.{m}`).
/// Returns an empty vector for empty shortcut `'E'` layers.
pub(crate) fn prepare_mistral5_rep_layer(
    store: &RawSafetensorsStore,
    src_lp: &str,
    dst_lp: &str,
) -> Result<Vec<PreparedRepEntry>> {
    if !layer_has_any_weights(store, src_lp) {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(24);
    push_opt_rep(store, &mut out, src_lp, dst_lp, LAYER_NORM_KEYS, false)?;
    push_opt_rep(store, &mut out, src_lp, dst_lp, WIDE_RES_LOGIT_KEYS, true)?;

    if is_dsa_layer(store, src_lp) {
        // Keep MQA-1 K/V and full 4-head DSA indexer replicated for zero-comm DCP scoring.
        for p in [
            "attention.wk",
            "attention.wv",
            "attention.indexer.wk",
            "attention.indexer.wq_b",
            "attention.indexer.weights_proj",
        ] {
            let (sp, dp) = (format!("{src_lp}.{p}"), format!("{dst_lp}.{p}"));
            if store.has(&format!("{sp}.weight")) {
                out.extend(prepare_rep_linear_fp16(store, &sp, &dp)?);
            }
        }
        let dsa_norms = [
            "attention.q_norm.weight",
            "attention.k_norm.weight",
            "attention.indexer.q_input_norm.weight",
            "attention.indexer.q_input_norm.bias",
            "attention.indexer.k_norm.weight",
            "attention.indexer.k_norm.bias",
        ];
        push_opt_rep(store, &mut out, src_lp, dst_lp, &dsa_norms, false)?;
    }

    if let Some(moe_src) = detect_moe_prefix(store, src_lp) {
        let (sg, dg) = (format!("{moe_src}.gate"), format!("{dst_lp}.gate"));
        if store.has(&format!("{sg}.weight")) {
            out.extend(prepare_rep_linear_fp16(store, &sg, &dg)?);
        }
        for bsuf in ["router_biases", "gate.bias", "gate.e_score_correction_bias"] {
            let bk = format!("{moe_src}.{bsuf}");
            if store.has(&bk) {
                out.push(prepare_rep_fp32_entry(
                    store,
                    &bk,
                    format!("{dst_lp}.router_biases"),
                )?);
                break;
            }
        }
        push_opt_rep(
            store,
            &mut out,
            &moe_src,
            dst_lp,
            &["routed_expert_norm.weight"],
            false,
        )?;
    }
    Ok(out)
}

fn prepare_gdp_entries(
    ctx: LayerCtx<'_>,
    src_lp: &str,
    dst_lp: &str,
    spec: &Mistral5Spec,
) -> Result<Vec<PreparedShardedEntry>> {
    let r = spec.gdp_householder_rank.max(1);
    let k_g = (spec.linear_num_key_heads, r, spec.linear_key_head_dim);
    let v_g = (spec.linear_num_value_heads, r, spec.linear_value_head_dim);
    let b_g = (spec.linear_num_value_heads, r, 1);
    let (sa, da) = (format!("{src_lp}.attention"), format!("{dst_lp}.attention"));
    let mut out = Vec::with_capacity(20);
    let projs = [("wq", 0), ("wo_gate", 0), ("w_decay", 0), ("wo", 1)];
    ctx.push_projs(&mut out, &sa, &da, &projs, false)?;
    for (name, g, is_conv) in [
        ("wk", k_g, false),
        ("wv", v_g, false),
        ("w_beta", b_g, false),
        ("k_conv1d", k_g, true),
        ("v_conv1d", v_g, true),
    ] {
        ctx.push_hh(
            &mut out,
            &format!("{sa}.{name}"),
            &format!("{da}.{name}"),
            g,
            is_conv,
        )?;
    }
    let req_v = [
        ("q_conv1d", "q_conv1d.weight", true),
        ("o_norm", "o_norm.weight", false),
    ];
    for (base, dst_suf, squeeze) in req_v {
        let w = format!("{sa}.{base}.weight");
        let sk = if ctx.store.has(&w) {
            w
        } else {
            format!("{sa}.{base}")
        };
        out.push(ctx.row_sharded(&sk, format!("{da}.{dst_suf}"), false, squeeze)?);
    }
    let opt_v = [
        ("q_conv1d.bias", false),
        ("decay.A_log", true),
        ("decay.dt_bias", true),
    ];
    for (suf, as_fp32) in opt_v {
        let sk = format!("{sa}.{suf}");
        if ctx.store.has(&sk) {
            out.push(ctx.row_sharded(&sk, format!("{da}.{suf}"), as_fp32, false)?);
        }
    }
    Ok(out)
}

/// Emits all TP-sharded tensors for one Mistral 5 layer (GDP / DSA / Dense FFN / LatentMoE
/// trunk + streamed MXFP4 or NVFP4 routed experts). Returns `Ok(false)` for empty `'E'` layers.
pub(crate) fn emit_mistral5_sharded_layer(
    writers: &mut [StreamingOnecwWriter],
    store: &RawSafetensorsStore,
    src_lp: &str,
    dst_lp: &str,
    spec: &Mistral5Spec,
    opts: &Mistral5PackOptions,
) -> Result<bool> {
    let ctx = LayerCtx {
        store,
        tp: writers.len(),
        threads: packer_threads(),
        heads_major: opts.gdp_heads_major,
    };
    let is_gdp = store.has(&format!("{src_lp}.attention.w_beta.weight"));
    let is_dsa = is_dsa_layer(store, src_lp);
    let dense_ffn = ["ffn.ffn", "ffn"]
        .into_iter()
        .map(|s| format!("{src_lp}.{s}"))
        .find(|p| store.has(&format!("{p}.w1.weight")));
    let moe_src = detect_moe_prefix(store, src_lp);
    if !is_gdp && !is_dsa && dense_ffn.is_none() && moe_src.is_none() {
        return Ok(false);
    }

    let mut entries = Vec::with_capacity(24);
    if is_gdp {
        entries.extend(prepare_gdp_entries(ctx, src_lp, dst_lp, spec)?);
    } else if is_dsa {
        let (sa, da) = (format!("{src_lp}.attention"), format!("{dst_lp}.attention"));
        ctx.push_projs(&mut entries, &sa, &da, &[("wq", 0), ("wo", 1)], false)?;
    }
    if let Some(ref ffn_p) = dense_ffn {
        let dst_ffn = format!("{dst_lp}.ffn.ffn");
        ctx.push_projs(
            &mut entries,
            ffn_p,
            &dst_ffn,
            &[("w1", 0), ("w2", 1)],
            false,
        )?;
    }
    if let Some(ref mp) = moe_src {
        let moe_projs = [
            ("routed_expert_down_proj", 0),
            ("routed_expert_up_proj", 1),
            ("shared_experts.w1", 0),
            ("shared_experts.w2", 1),
        ];
        ctx.push_projs(&mut entries, mp, dst_lp, &moe_projs, true)?;
    }
    if !entries.is_empty() {
        write_sharded_entries_parallel(writers, &entries, opts.checksum)?;
    }
    if let Some(ref mp) = moe_src {
        let eq = detect_expert_quant_in_layer(store, mp);
        if eq != Mistral5ExpertQuant::None {
            let is_nv = eq == Mistral5ExpertQuant::Nvfp4;
            emit_mistral5_experts(
                writers,
                store,
                mp,
                dst_lp,
                spec.num_experts,
                is_nv,
                opts.checksum,
            )?;
        }
    }
    store.release_shard(&format!("{src_lp}.attention.wq.weight"));
    if let Some(ref ffn_p) = dense_ffn {
        store.release_shard(&format!("{ffn_p}.w1.weight"));
    }
    if let Some(ref mp) = moe_src {
        store.release_shard(&format!("{mp}.experts.0.w1.weight"));
    }
    write_ranks_parallel(writers, |_r, w| w.flush_data())?;
    Ok(true)
}
