// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Lock-free `pread` row/column tensor slicing helpers shared
// across Safetensors and GGUF weight sources (zero full-tensor RAM staging).

use std::fs::File;
use std::os::unix::fs::FileExt;

use anyhow::{Context, Result, bail};

use crate::source::SourceTensorMeta;

const COL_STRIP_MAX_BYTES: usize = 1024 * 1024;

/// Lock-free `pread` row slice along axis 0 (works for 1D, 2D, 3D+ and block-quantized tensors).
pub(crate) fn pread_row_slice(
    file: &File,
    file_offset: u64,
    meta: &SourceTensorMeta,
    row_start: usize,
    row_count: usize,
) -> Result<Vec<u8>> {
    if meta.shape.is_empty() {
        bail!("cannot row-slice 0D scalar tensor '{}'", meta.name);
    }
    let total_rows = meta.shape[0];
    let row_end = row_start
        .checked_add(row_count)
        .ok_or_else(|| anyhow::anyhow!("row slice overflow for '{}'", meta.name))?;
    if row_end > total_rows {
        bail!(
            "row slice [{row_start}..{row_end}) out of bounds for '{}' (rows={total_rows})",
            meta.name
        );
    }
    if row_count == 0 {
        return Ok(Vec::new());
    }

    let (byte_off, byte_len) = if meta.shape.len() == 1 {
        (
            meta.dtype.row_bytes(row_start)?,
            meta.dtype.row_bytes(row_count)?,
        )
    } else {
        let row_stride = meta.dtype.tensor_bytes(&meta.shape[1..])?;
        (
            row_start
                .checked_mul(row_stride)
                .ok_or_else(|| anyhow::anyhow!("row offset overflow for '{}'", meta.name))?,
            row_count
                .checked_mul(row_stride)
                .ok_or_else(|| anyhow::anyhow!("row length overflow for '{}'", meta.name))?,
        )
    };

    let mut dst = vec![0u8; byte_len];
    if !dst.is_empty() {
        file.read_exact_at(&mut dst, file_offset + byte_off as u64)
            .with_context(|| format!("pread row slice failed for '{}'", meta.name))?;
    }
    Ok(dst)
}

/// Lock-free `pread` column slice along the innermost axis (works for 2D/3D+ weights).
pub(crate) fn pread_col_slice(
    file: &File,
    file_offset: u64,
    meta: &SourceTensorMeta,
    col_start: usize,
    col_count: usize,
) -> Result<Vec<u8>> {
    let ndim = meta.shape.len();
    if ndim < 2 {
        bail!(
            "cannot col-slice {ndim}D tensor '{}' (need rank >= 2)",
            meta.name
        );
    }
    let total_cols = meta.shape[ndim - 1];
    let col_end = col_start
        .checked_add(col_count)
        .ok_or_else(|| anyhow::anyhow!("col slice overflow for '{}'", meta.name))?;
    if col_end > total_cols {
        bail!(
            "col slice [{col_start}..{col_end}) out of bounds for '{}' (cols={total_cols})",
            meta.name
        );
    }
    let outer_rows: usize = meta.shape[..ndim - 1].iter().copied().product();
    if col_count == 0 || outer_rows == 0 {
        return Ok(Vec::new());
    }

    let src_row_bytes = meta.dtype.row_bytes(total_cols)?;
    let col_byte_off = meta.dtype.row_bytes(col_start)?;
    let dst_row_bytes = meta.dtype.row_bytes(col_count)?;
    let out_bytes = outer_rows
        .checked_mul(dst_row_bytes)
        .ok_or_else(|| anyhow::anyhow!("col slice output overflow for '{}'", meta.name))?;
    let mut dst = vec![0u8; out_bytes];

    if col_start == 0 && col_count == total_cols {
        file.read_exact_at(&mut dst, file_offset)
            .with_context(|| format!("pread full col slice failed for '{}'", meta.name))?;
        return Ok(dst);
    }

    if dst_row_bytes >= 4096 || outer_rows <= 64 {
        for r in 0..outer_rows {
            let src_off = file_offset + (r * src_row_bytes + col_byte_off) as u64;
            let dst_off = r * dst_row_bytes;
            file.read_exact_at(&mut dst[dst_off..dst_off + dst_row_bytes], src_off)
                .with_context(|| format!("pread col slice row {r} failed for '{}'", meta.name))?;
        }
        return Ok(dst);
    }

    let strip_rows = (COL_STRIP_MAX_BYTES / src_row_bytes.max(1))
        .max(1)
        .min(outer_rows);
    let mut strip = vec![0u8; strip_rows * src_row_bytes];
    let mut row = 0usize;
    while row < outer_rows {
        let n = (outer_rows - row).min(strip_rows);
        let strip_len = n * src_row_bytes;
        let off = file_offset + (row * src_row_bytes) as u64;
        file.read_exact_at(&mut strip[..strip_len], off)
            .with_context(|| format!("pread col strip at row {row} failed for '{}'", meta.name))?;
        for i in 0..n {
            let s0 = i * src_row_bytes + col_byte_off;
            let d0 = (row + i) * dst_row_bytes;
            dst[d0..d0 + dst_row_bytes].copy_from_slice(&strip[s0..s0 + dst_row_bytes]);
        }
        row += n;
    }
    Ok(dst)
}
