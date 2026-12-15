// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Pure-Rust HuggingFace Safetensors linear projection sharding & MLP fusion
// (NVFP4 Compressed-Tensors/ModelOpt, FP8 block, Dense FP16/BF16/F32) matching `pack_1cw.py`.

use anyhow::{Context, Result, bail};

use crate::hf_fp8::{
    emit_fp8_fused_gate_up, emit_fp8_sharded_linear, fp8_scale_dims, is_fp8_weight_dtype,
    load_fp8_rank_col_fp16, resolve_fp8_scale_key,
};
use crate::onecw_writer::OnecwWriter;
use crate::pack_ops::{
    bytes_to_f32, bytes_to_fp16, concat_rows, deinterleave_q_and_gate, dequant_fp8_block_to_fp16,
    dequant_nvfp4_to_fp16, infer_fp8_block_size, qpn2_prepack_nvfp4, read_scalar_max_f32,
    rescale_fp8_e4m3_inplace,
};
use crate::source::{SourceDtype, WeightSource};

#[derive(Debug, Clone, Copy)]
pub(crate) struct RankCtx {
    pub(crate) rank: usize,
    pub(crate) tp_size: usize,
    pub(crate) prepack_qpn2: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LinearFmt {
    Nvfp4Ct,
    Nvfp4Modelopt,
    Fp8Block,
    Dense,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ShardMode {
    Col,
    Row,
    KvCol,
}

pub(crate) struct Nvfp4Keys {
    pub(crate) codes_key: String,
    pub(crate) scales_key: String,
    pub(crate) eff_scale: f32,
}

pub(crate) fn has_linear(src: &dyn WeightSource, hf_prefix: &str) -> bool {
    src.meta(&format!("{hf_prefix}.weight_packed")).is_some()
        || src.meta(&format!("{hf_prefix}.weight")).is_some()
}

pub(crate) fn detect_linear_fmt(src: &dyn WeightSource, hf_prefix: &str) -> Result<LinearFmt> {
    if src.meta(&format!("{hf_prefix}.weight_packed")).is_some()
        && src.meta(&format!("{hf_prefix}.weight_scale")).is_some()
    {
        return Ok(LinearFmt::Nvfp4Ct);
    }
    let w_key = format!("{hf_prefix}.weight");
    if let Some(w_meta) = src.meta(&w_key) {
        let has_scale = src.meta(&format!("{hf_prefix}.weight_scale")).is_some();
        if src.meta(&format!("{hf_prefix}.weight_scale_2")).is_some() && has_scale {
            return Ok(LinearFmt::Nvfp4Modelopt);
        }
        if src.meta(&format!("{hf_prefix}.weight_scale_inv")).is_some() {
            return Ok(LinearFmt::Fp8Block);
        }
        if is_fp8_weight_dtype(w_meta.dtype) {
            if has_scale {
                return Ok(LinearFmt::Fp8Block);
            }
            bail!(
                "FP8 linear weight '{w_key}' (dtype={:?}, shape={:?}) has neither '.weight_scale_inv' nor '.weight_scale'",
                w_meta.dtype,
                w_meta.shape
            );
        }
        return Ok(LinearFmt::Dense);
    }
    bail!("linear module '{hf_prefix}' not found in safetensors checkpoint")
}

pub(crate) fn resolve_nvfp4_keys(
    src: &dyn WeightSource,
    hf_prefix: &str,
    fmt: LinearFmt,
) -> Result<Nvfp4Keys> {
    match fmt {
        LinearFmt::Nvfp4Ct => {
            let codes_key = format!("{hf_prefix}.weight_packed");
            let scales_key = format!("{hf_prefix}.weight_scale");
            let wgs_key = format!("{hf_prefix}.weight_global_scale");
            let eff_scale = if src.meta(&wgs_key).is_some() {
                let raw = read_scalar_max_f32(src, &wgs_key)?;
                if raw != 0.0 { 1.0 / raw } else { 1.0 }
            } else {
                1.0
            };
            Ok(Nvfp4Keys {
                codes_key,
                scales_key,
                eff_scale,
            })
        }
        LinearFmt::Nvfp4Modelopt => {
            let codes_key = format!("{hf_prefix}.weight");
            let scales_key = format!("{hf_prefix}.weight_scale");
            let ws2_key = format!("{hf_prefix}.weight_scale_2");
            let eff_scale = read_scalar_max_f32(src, &ws2_key)?;
            Ok(Nvfp4Keys {
                codes_key,
                scales_key,
                eff_scale,
            })
        }
        _ => bail!("expected NVFP4 linear for '{hf_prefix}', got {fmt:?}"),
    }
}

fn fp8_dtype_str(dtype: SourceDtype) -> &'static str {
    match dtype {
        SourceDtype::Fp8E5m2 => "fp8_e5m2",
        _ => "fp8_e4m3",
    }
}

pub(crate) fn emit_nvfp4_pair(
    writer: &mut OnecwWriter,
    canonical_prefix: &str,
    codes: Vec<u8>,
    scales: Vec<u8>,
    shape: [usize; 2],
    global_scale: f32,
    prepack_qpn2: bool,
) -> Result<()> {
    let [n, k_half] = shape;
    let k = k_half * 2;
    let k_groups = k / 16;
    let (final_codes, final_scales, layout) =
        if prepack_qpn2 && n.is_multiple_of(32) && k.is_multiple_of(16) {
            let (qc, qs) = qpn2_prepack_nvfp4(&codes, &scales, n, k)?;
            (qc, qs, "nvfp4_qpn2")
        } else {
            (codes, scales, "nvfp4_raw")
        };
    writer.add_tensor(
        format!("{canonical_prefix}.weight_packed"),
        Some(&final_codes),
        "nvfp4_e2m1",
        layout,
        vec![n as i64, k_half as i64],
        final_codes.len() as u64,
        false,
        global_scale,
        false,
    )?;
    writer.add_tensor(
        format!("{canonical_prefix}.weight_scale"),
        Some(&final_scales),
        "fp8_e4m3",
        layout,
        vec![n as i64, k_groups as i64],
        final_scales.len() as u64,
        false,
        global_scale,
        false,
    )
}

pub(crate) fn emit_fp16_tensor(
    writer: &mut OnecwWriter,
    name: String,
    bytes: &[u8],
    shape: Vec<i64>,
) -> Result<()> {
    writer.add_tensor(
        name,
        Some(bytes),
        "fp16",
        "row_major",
        shape,
        bytes.len() as u64,
        false,
        1.0,
        false,
    )
}

pub(crate) fn emit_fp8_pair(
    writer: &mut OnecwWriter,
    canonical_prefix: &str,
    w_bytes: &[u8],
    w_dtype: SourceDtype,
    w_shape: [usize; 2],
    s_bytes: &[u8],
    s_shape: [usize; 2],
) -> Result<()> {
    writer.add_tensor(
        format!("{canonical_prefix}.weight"),
        Some(w_bytes),
        fp8_dtype_str(w_dtype),
        "fp8_block32",
        vec![w_shape[0] as i64, w_shape[1] as i64],
        w_bytes.len() as u64,
        false,
        1.0,
        false,
    )?;
    writer.add_tensor(
        format!("{canonical_prefix}.weight_scale_inv"),
        Some(s_bytes),
        "fp32",
        "fp8_block32",
        vec![s_shape[0] as i64, s_shape[1] as i64],
        s_bytes.len() as u64,
        false,
        1.0,
        false,
    )
}

pub(crate) fn slice_2d_for_rank(
    src: &dyn WeightSource,
    key: &str,
    mode: ShardMode,
    ctx: RankCtx,
    kv_heads: Option<usize>,
) -> Result<(Vec<u8>, [usize; 2], SourceDtype)> {
    let meta = src
        .meta(key)
        .ok_or_else(|| anyhow::anyhow!("missing 2D tensor '{key}'"))?;
    if meta.shape.len() != 2 {
        bail!("expected 2D tensor for '{key}', got {:?}", meta.shape);
    }
    let (rows, cols) = (meta.shape[0], meta.shape[1]);
    let tp = ctx.tp_size;
    match mode {
        ShardMode::Row => {
            if cols % tp != 0 {
                bail!("row-parallel '{key}' cols {cols} not divisible by tp={tp}");
            }
            let chunk = cols / tp;
            let bytes = src.read_col_slice(key, ctx.rank * chunk, chunk)?;
            Ok((bytes, [rows, chunk], meta.dtype))
        }
        ShardMode::Col => {
            if rows % tp != 0 {
                bail!("col-parallel '{key}' rows {rows} not divisible by tp={tp}");
            }
            let chunk = rows / tp;
            let bytes = src.read_row_slice(key, ctx.rank * chunk, chunk)?;
            Ok((bytes, [chunk, cols], meta.dtype))
        }
        ShardMode::KvCol => {
            if let Some(kvh) = kv_heads
                && kvh > 0
                && kvh < tp
            {
                if !tp.is_multiple_of(kvh) || rows % kvh != 0 {
                    bail!("kv_col '{key}' invalid replication: rows={rows}, kv={kvh}, tp={tp}");
                }
                let kv_rank = ctx.rank / (tp / kvh);
                let chunk = rows / kvh;
                let bytes = src.read_row_slice(key, kv_rank * chunk, chunk)?;
                return Ok((bytes, [chunk, cols], meta.dtype));
            }
            if rows % tp != 0 {
                bail!("kv_col '{key}' rows {rows} not divisible by tp={tp}");
            }
            let chunk = rows / tp;
            let bytes = src.read_row_slice(key, ctx.rank * chunk, chunk)?;
            Ok((bytes, [chunk, cols], meta.dtype))
        }
    }
}

/// Reads independent `[Q_r, K_r, V_r]` row slices from a GDN tensor along axis 0.
pub(crate) fn slice_gdn_qkv_rows(
    src: &dyn WeightSource,
    key: &str,
    key_dim: usize,
    val_dim: usize,
    ctx: RankCtx,
) -> Result<(Vec<u8>, usize, SourceDtype)> {
    let meta = src
        .meta(key)
        .ok_or_else(|| anyhow::anyhow!("missing GDN tensor '{key}'"))?;
    let tp = ctx.tp_size;
    if !key_dim.is_multiple_of(tp) || !val_dim.is_multiple_of(tp) {
        bail!("GDN dims key_dim={key_dim}, val_dim={val_dim} not divisible by tp={tp}");
    }
    let k_local = key_dim / tp;
    let v_local = val_dim / tp;
    let q = src.read_row_slice(key, ctx.rank * k_local, k_local)?;
    let k = src.read_row_slice(key, key_dim + ctx.rank * k_local, k_local)?;
    let v = src.read_row_slice(key, 2 * key_dim + ctx.rank * v_local, v_local)?;
    Ok((
        concat_rows(&[&q, &k, &v]),
        2 * k_local + v_local,
        meta.dtype,
    ))
}

pub(crate) type SlicedQAndGate = (Vec<u8>, Option<Vec<u8>>, [usize; 2], SourceDtype);

pub(crate) fn slice_q_and_gate_2d(
    src: &dyn WeightSource,
    key: &str,
    num_heads: usize,
    head_dim: usize,
    attn_output_gate: bool,
    ctx: RankCtx,
) -> Result<SlicedQAndGate> {
    let meta = src
        .meta(key)
        .ok_or_else(|| anyhow::anyhow!("missing q_proj tensor '{key}'"))?;
    if meta.shape.len() != 2 {
        bail!("expected 2D q_proj tensor '{key}', got {:?}", meta.shape);
    }
    let (rows, cols) = (meta.shape[0], meta.shape[1]);
    if !attn_output_gate {
        let (bytes, shape, dt) = slice_2d_for_rank(src, key, ShardMode::Col, ctx, None)?;
        return Ok((bytes, None, shape, dt));
    }
    if !num_heads.is_multiple_of(ctx.tp_size) {
        bail!("num_heads={num_heads} not divisible by tp={}", ctx.tp_size);
    }
    let expected_rows = num_heads * 2 * head_dim;
    if rows != expected_rows {
        bail!("gated q_proj '{key}' dim0={rows} != {expected_rows}");
    }
    let local_heads = num_heads / ctx.tp_size;
    let chunk_rows = local_heads * 2 * head_dim;
    let raw = src.read_row_slice(key, ctx.rank * chunk_rows, chunk_rows)?;
    let (q, g) = deinterleave_q_and_gate(&raw, local_heads, head_dim, meta.inner_row_bytes()?)?;
    Ok((q, Some(g), [local_heads * head_dim, cols], meta.dtype))
}

pub(crate) fn load_rank_col_fp16(
    src: &dyn WeightSource,
    hf_prefix: &str,
    fmt: LinearFmt,
    ctx: RankCtx,
) -> Result<(Vec<u8>, [usize; 2])> {
    match fmt {
        LinearFmt::Nvfp4Ct | LinearFmt::Nvfp4Modelopt => {
            let k = resolve_nvfp4_keys(src, hf_prefix, fmt)?;
            let (c_r, c_sh, _) = slice_2d_for_rank(src, &k.codes_key, ShardMode::Col, ctx, None)?;
            let (s_r, _, _) = slice_2d_for_rank(src, &k.scales_key, ShardMode::Col, ctx, None)?;
            let fp16 = dequant_nvfp4_to_fp16(&c_r, &s_r, c_sh[0], c_sh[1] * 2, k.eff_scale)?;
            Ok((fp16, [c_sh[0], c_sh[1] * 2]))
        }
        LinearFmt::Fp8Block => load_fp8_rank_col_fp16(src, hf_prefix, ctx),
        LinearFmt::Dense => {
            let w_key = format!("{hf_prefix}.weight");
            let (raw, shape, dt) = slice_2d_for_rank(src, &w_key, ShardMode::Col, ctx, None)?;
            let fp16 = bytes_to_fp16(dt, &raw).with_context(|| {
                format!("failed to convert dense weight '{w_key}' (dtype={dt:?}, shape={shape:?}) to FP16")
            })?;
            Ok((fp16, shape))
        }
    }
}

/// Reads & shards an optional 1D bias tensor (`[N]`) into FP16 bytes for `ctx.rank`.
pub(crate) fn slice_1d_bias_fp16(
    src: &dyn WeightSource,
    key: &str,
    mode: ShardMode,
    ctx: RankCtx,
    kv_heads: Option<usize>,
) -> Result<Option<(Vec<u8>, usize)>> {
    let Some(meta) = src.meta(key) else {
        return Ok(None);
    };
    if meta.shape.len() != 1 {
        bail!("expected 1D bias tensor for '{key}', got {:?}", meta.shape);
    }
    let n = meta.shape[0];
    let raw = src.read_tensor_vec(key)?;
    let fp16 = bytes_to_fp16(meta.dtype, &raw)?;
    let tp = ctx.tp_size;
    match mode {
        ShardMode::Row => Ok(Some((fp16, n))),
        ShardMode::Col => {
            if n % tp != 0 {
                bail!("col-parallel bias '{key}' len {n} not divisible by tp={tp}");
            }
            let chunk = n / tp;
            let start = ctx.rank * chunk * 2;
            Ok(Some((fp16[start..start + chunk * 2].to_vec(), chunk)))
        }
        ShardMode::KvCol => {
            if let Some(kvh) = kv_heads
                && kvh > 0
                && kvh < tp
            {
                if !tp.is_multiple_of(kvh) || n % kvh != 0 {
                    bail!("kv_col bias '{key}' invalid replication: len={n}, kv={kvh}, tp={tp}");
                }
                let kv_rank = ctx.rank / (tp / kvh);
                let chunk = n / kvh;
                let start = kv_rank * chunk * 2;
                return Ok(Some((fp16[start..start + chunk * 2].to_vec(), chunk)));
            }
            if n % tp != 0 {
                bail!("kv_col bias '{key}' len {n} not divisible by tp={tp}");
            }
            let chunk = n / tp;
            let start = ctx.rank * chunk * 2;
            Ok(Some((fp16[start..start + chunk * 2].to_vec(), chunk)))
        }
    }
}

/// Emits an optional sharded 1D FP16 bias (`{canonical_prefix}.bias`) when `{hf_prefix}.bias` exists.
pub(crate) fn emit_sharded_bias(
    writer: &mut OnecwWriter,
    src: &dyn WeightSource,
    hf_prefix: &str,
    canonical_prefix: &str,
    mode: ShardMode,
    ctx: RankCtx,
    kv_heads: Option<usize>,
) -> Result<()> {
    let bias_key = format!("{hf_prefix}.bias");
    if let Some((fp16, n_loc)) = slice_1d_bias_fp16(src, &bias_key, mode, ctx, kv_heads)? {
        emit_fp16_tensor(
            writer,
            format!("{canonical_prefix}.bias"),
            &fp16,
            vec![n_loc as i64],
        )?;
    }
    Ok(())
}

pub(crate) fn slice_2d_bytes_for_rank(
    full: &[u8],
    rows: usize,
    cols: usize,
    elem_bytes: usize,
    mode: ShardMode,
    ctx: RankCtx,
    kv_heads: Option<usize>,
) -> Result<(Vec<u8>, [usize; 2])> {
    let tp = ctx.tp_size;
    let row_bytes = cols * elem_bytes;
    match mode {
        ShardMode::Row => {
            if !cols.is_multiple_of(tp) {
                bail!("row-parallel cols {cols} not divisible by tp={tp}");
            }
            let chunk = cols / tp;
            let chunk_b = chunk * elem_bytes;
            let off_b = ctx.rank * chunk_b;
            let mut out = Vec::with_capacity(rows * chunk_b);
            for r in 0..rows {
                let base = r * row_bytes + off_b;
                out.extend_from_slice(&full[base..base + chunk_b]);
            }
            Ok((out, [rows, chunk]))
        }
        ShardMode::Col => {
            if !rows.is_multiple_of(tp) {
                bail!("col-parallel rows {rows} not divisible by tp={tp}");
            }
            let chunk = rows / tp;
            let start = ctx.rank * chunk * row_bytes;
            Ok((
                full[start..start + chunk * row_bytes].to_vec(),
                [chunk, cols],
            ))
        }
        ShardMode::KvCol => {
            if let Some(kvh) = kv_heads
                && kvh > 0
                && kvh < tp
            {
                if !tp.is_multiple_of(kvh) || !rows.is_multiple_of(kvh) {
                    bail!("kv_col invalid replication: rows={rows}, kv={kvh}, tp={tp}");
                }
                let kv_rank = ctx.rank / (tp / kvh);
                let chunk = rows / kvh;
                let start = kv_rank * chunk * row_bytes;
                return Ok((
                    full[start..start + chunk * row_bytes].to_vec(),
                    [chunk, cols],
                ));
            }
            if !rows.is_multiple_of(tp) {
                bail!("kv_col rows {rows} not divisible by tp={tp}");
            }
            let chunk = rows / tp;
            let start = ctx.rank * chunk * row_bytes;
            Ok((
                full[start..start + chunk * row_bytes].to_vec(),
                [chunk, cols],
            ))
        }
    }
}

/// Reads and dequantizes a 2D block-scaled FP8 weight + scale_inv tensor into contiguous FP16 bytes.
pub(crate) fn dequant_fp8_2d_to_fp16(
    src: &dyn WeightSource,
    w_key: &str,
    s_key: &str,
) -> Result<(Vec<u8>, [usize; 2])> {
    let w_meta = src
        .meta(w_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{w_key}'"))?;
    let s_meta = src
        .meta(s_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{s_key}'"))?;
    if w_meta.shape.len() != 2 {
        bail!("expected 2D FP8 weight '{w_key}', got {:?}", w_meta.shape);
    }
    if w_meta.dtype == SourceDtype::Fp8E5m2 {
        bail!("FP8 E5M2 fallback dequant unsupported for '{w_key}'");
    }
    let (s_rows, s_cols) = fp8_scale_dims(s_meta, s_key)?;
    let (w_rows, w_cols) = (w_meta.shape[0], w_meta.shape[1]);
    let w_all = src.read_tensor_vec(w_key)?;
    let s_all = bytes_to_f32(s_meta.dtype, &src.read_tensor_vec(s_key)?).with_context(|| {
        format!(
            "failed to convert FP8 scale '{s_key}' (dtype={:?}, shape={:?}) to FP32",
            s_meta.dtype, s_meta.shape
        )
    })?;
    let full_f16 = dequant_fp8_block_to_fp16(&w_all, &s_all, w_rows, w_cols, s_rows, s_cols)?;
    Ok((full_f16, [w_rows, w_cols]))
}

/// Dequantizes a contiguous row slice `[row_start .. row_start + row_count)` of a 2D FP8 E4M3
/// weight (e.g. Unsloth/compressed-tensors per-channel or blockwise FP8 `lm_head.weight`) to FP16
/// without materializing the full vocabulary matrix when scale rows align with the slice.
pub(crate) fn dequant_fp8_row_slice_to_fp16(
    src: &dyn WeightSource,
    w_key: &str,
    row_start: usize,
    row_count: usize,
) -> Result<Vec<u8>> {
    let w_meta = src
        .meta(w_key)
        .ok_or_else(|| anyhow::anyhow!("missing FP8 tensor '{w_key}'"))?;
    if w_meta.shape.len() != 2 {
        bail!("expected 2D FP8 weight '{w_key}', got {:?}", w_meta.shape);
    }
    if w_meta.dtype == SourceDtype::Fp8E5m2 {
        bail!("FP8 E5M2 dequant unsupported for '{w_key}'");
    }
    let hf_prefix = w_key.strip_suffix(".weight").unwrap_or(w_key);
    let s_key = resolve_fp8_scale_key(src, hf_prefix)?;
    let s_meta = src
        .meta(&s_key)
        .ok_or_else(|| anyhow::anyhow!("missing FP8 scale '{s_key}'"))?;
    let (w_rows, w_cols) = (w_meta.shape[0], w_meta.shape[1]);
    let (s_rows, s_cols) = fp8_scale_dims(s_meta, &s_key)?;
    if row_start.saturating_add(row_count) > w_rows {
        bail!(
            "FP8 row slice [{row_start}..+{row_count}) out of bounds for '{w_key}' rows={w_rows}"
        );
    }
    let bn = infer_fp8_block_size(w_rows, s_rows);
    let aligned_slice = s_rows == 1
        || (w_rows == s_rows.saturating_mul(bn)
            && row_start.is_multiple_of(bn)
            && row_count.is_multiple_of(bn));
    if aligned_slice {
        let w_slice = src.read_row_slice(w_key, row_start, row_count)?;
        let (s_raw, s_rows_local) = if s_rows == 1 {
            (src.read_tensor_vec(&s_key)?, 1)
        } else {
            let s_start = row_start / bn;
            let s_cnt = row_count / bn;
            (src.read_row_slice(&s_key, s_start, s_cnt)?, s_cnt)
        };
        let s_f32 = bytes_to_f32(s_meta.dtype, &s_raw).with_context(|| {
            format!(
                "failed to convert FP8 scale '{s_key}' (dtype={:?}, shape={:?}) to FP32",
                s_meta.dtype, s_meta.shape
            )
        })?;
        return dequant_fp8_block_to_fp16(
            &w_slice,
            &s_f32,
            row_count,
            w_cols,
            s_rows_local,
            s_cols,
        );
    }
    let (full_f16, [_, c]) = dequant_fp8_2d_to_fp16(src, w_key, &s_key)?;
    let byte_start = row_start * c * 2;
    let byte_end = (row_start + row_count) * c * 2;
    Ok(full_f16[byte_start..byte_end].to_vec())
}

pub(crate) fn emit_sharded_linear(
    writer: &mut OnecwWriter,
    src: &dyn WeightSource,
    hf_prefix: &str,
    canonical_prefix: &str,
    mode: ShardMode,
    ctx: RankCtx,
    kv_heads: Option<usize>,
) -> Result<()> {
    let fmt = detect_linear_fmt(src, hf_prefix)?;
    match fmt {
        LinearFmt::Nvfp4Ct | LinearFmt::Nvfp4Modelopt => {
            let k = resolve_nvfp4_keys(src, hf_prefix, fmt)?;
            let (c_r, c_sh, _) = slice_2d_for_rank(src, &k.codes_key, mode, ctx, kv_heads)?;
            let (s_r, _, _) = slice_2d_for_rank(src, &k.scales_key, mode, ctx, kv_heads)?;
            emit_nvfp4_pair(
                writer,
                canonical_prefix,
                c_r,
                s_r,
                c_sh,
                k.eff_scale,
                ctx.prepack_qpn2,
            )?;
        }
        LinearFmt::Fp8Block => {
            emit_fp8_sharded_linear(
                writer,
                src,
                hf_prefix,
                canonical_prefix,
                mode,
                ctx,
                kv_heads,
            )?;
        }
        LinearFmt::Dense => {
            let w_key = format!("{hf_prefix}.weight");
            let (raw, shape, dt) = slice_2d_for_rank(src, &w_key, mode, ctx, kv_heads)?;
            let fp16 = bytes_to_fp16(dt, &raw).with_context(|| {
                format!("failed to convert dense weight '{w_key}' (dtype={dt:?}, shape={shape:?}) to FP16")
            })?;
            emit_fp16_tensor(
                writer,
                format!("{canonical_prefix}.weight"),
                &fp16,
                vec![shape[0] as i64, shape[1] as i64],
            )?;
        }
    }
    emit_sharded_bias(
        writer,
        src,
        hf_prefix,
        canonical_prefix,
        mode,
        ctx,
        kv_heads,
    )
}

pub(crate) fn emit_fused_gate_up(
    writer: &mut OnecwWriter,
    src: &dyn WeightSource,
    hf_gate_prefix: &str,
    hf_up_prefix: &str,
    canonical_prefix: &str,
    ctx: RankCtx,
) -> Result<()> {
    let g_fmt = detect_linear_fmt(src, hf_gate_prefix)?;
    let u_fmt = detect_linear_fmt(src, hf_up_prefix)?;
    match (g_fmt, u_fmt) {
        (
            LinearFmt::Nvfp4Ct | LinearFmt::Nvfp4Modelopt,
            LinearFmt::Nvfp4Ct | LinearFmt::Nvfp4Modelopt,
        ) => {
            let gk = resolve_nvfp4_keys(src, hf_gate_prefix, g_fmt)?;
            let uk = resolve_nvfp4_keys(src, hf_up_prefix, u_fmt)?;
            let common_eff = gk.eff_scale.max(uk.eff_scale);
            let (gc, g_sh, _) = slice_2d_for_rank(src, &gk.codes_key, ShardMode::Col, ctx, None)?;
            let (mut gs, _, _) = slice_2d_for_rank(src, &gk.scales_key, ShardMode::Col, ctx, None)?;
            let (uc, u_sh, _) = slice_2d_for_rank(src, &uk.codes_key, ShardMode::Col, ctx, None)?;
            let (mut us, _, _) = slice_2d_for_rank(src, &uk.scales_key, ShardMode::Col, ctx, None)?;
            if common_eff > 0.0 && (gk.eff_scale - uk.eff_scale).abs() / common_eff > 1e-6 {
                if gk.eff_scale < common_eff {
                    rescale_fp8_e4m3_inplace(&mut gs, gk.eff_scale / common_eff);
                }
                if uk.eff_scale < common_eff {
                    rescale_fp8_e4m3_inplace(&mut us, uk.eff_scale / common_eff);
                }
            }
            emit_nvfp4_pair(
                writer,
                canonical_prefix,
                concat_rows(&[&gc, &uc]),
                concat_rows(&[&gs, &us]),
                [g_sh[0] + u_sh[0], g_sh[1]],
                common_eff,
                ctx.prepack_qpn2,
            )
        }
        (LinearFmt::Fp8Block, LinearFmt::Fp8Block) => emit_fp8_fused_gate_up(
            writer,
            src,
            hf_gate_prefix,
            hf_up_prefix,
            canonical_prefix,
            ctx,
        ),
        (LinearFmt::Dense, LinearFmt::Dense) => {
            let g_key = format!("{hf_gate_prefix}.weight");
            let u_key = format!("{hf_up_prefix}.weight");
            let (gr, g_sh, g_dt) = slice_2d_for_rank(src, &g_key, ShardMode::Col, ctx, None)?;
            let (ur, u_sh, u_dt) = slice_2d_for_rank(src, &u_key, ShardMode::Col, ctx, None)?;
            let g_f16 = bytes_to_fp16(g_dt, &gr).with_context(|| {
                format!("failed to convert dense gate weight '{g_key}' (dtype={g_dt:?}, shape={g_sh:?}) to FP16")
            })?;
            let u_f16 = bytes_to_fp16(u_dt, &ur).with_context(|| {
                format!("failed to convert dense up weight '{u_key}' (dtype={u_dt:?}, shape={u_sh:?}) to FP16")
            })?;
            let fused = concat_rows(&[&g_f16, &u_f16]);
            emit_fp16_tensor(
                writer,
                format!("{canonical_prefix}.weight"),
                &fused,
                vec![(g_sh[0] + u_sh[0]) as i64, g_sh[1] as i64],
            )
        }
        _ => {
            let (g_f16, g_sh) = load_rank_col_fp16(src, hf_gate_prefix, g_fmt, ctx)?;
            let (u_f16, u_sh) = load_rank_col_fp16(src, hf_up_prefix, u_fmt, ctx)?;
            let fused = concat_rows(&[&g_f16, &u_f16]);
            emit_fp16_tensor(
                writer,
                format!("{canonical_prefix}.weight"),
                &fused,
                vec![(g_sh[0] + u_sh[0]) as i64, g_sh[1] as i64],
            )
        }
    }
}
