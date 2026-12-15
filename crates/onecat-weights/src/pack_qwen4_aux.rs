// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Qwen4 Layer-1 PLE sidecar (`ple_ngram_fp8.bin` + `ple_meta.json`),
// DFlash2 packing helpers, and shared pure-Rust bounded parallel packer primitives (zero unsafe).

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, mpsc};

use anyhow::{Result, bail};
use serde_json::json;

pub(crate) use self::dflash2::{emit_dflash2_replicated, emit_dflash2_sharded};
use crate::pack_qwen4::{Qwen4Spec, emit_rep_fp16, emit_rep_raw};
use crate::safetensors::{bf16_to_fp16_slice, f32_to_fp16_slice};
use crate::st_reader::{RawSafetensorsStore, RawStDtype};
use crate::stream_writer::{
    StreamingOnecwWriter, bytes_to_f32_raw, bytes_to_fp16_raw, bytes_to_i64_vec,
};

#[path = "pack_qwen4_dflash2.rs"]
mod dflash2;

/// Bounded worker count (`num_cpus.min(8)`) for pure-Rust parallel packers.
pub(crate) fn packer_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 8)
}

/// Multi-threaded BF16/F32 -> FP16 conversion for large tensors (`>= 2 MiB`), bit-exact with scalar.
pub(crate) fn parallel_bytes_to_fp16(dtype: RawStDtype, raw: &[u8]) -> Result<Vec<u8>> {
    parallel_bytes_to_fp16_with_threads(dtype, raw, packer_threads())
}

/// Bounded multi-threaded BF16/F32 -> FP16 conversion capped at `max_threads` (prevents nested
/// `tp * 8` thread explosion when called inside per-rank or per-layer worker scopes).
pub(crate) fn parallel_bytes_to_fp16_with_threads(
    dtype: RawStDtype,
    raw: &[u8],
    max_threads: usize,
) -> Result<Vec<u8>> {
    const PARALLEL_THRESHOLD: usize = 2 * 1024 * 1024;
    if max_threads <= 1
        || raw.len() < PARALLEL_THRESHOLD
        || !matches!(dtype, RawStDtype::Bf16 | RawStDtype::F32)
    {
        return bytes_to_fp16_raw(dtype, raw);
    }
    let elem_in = dtype.elem_bytes();
    if !raw.len().is_multiple_of(elem_in) {
        return bytes_to_fp16_raw(dtype, raw);
    }
    let num_elems = raw.len() / elem_in;
    let threads = max_threads.min(num_elems.div_ceil(512 * 1024).max(1));
    if threads <= 1 {
        return bytes_to_fp16_raw(dtype, raw);
    }
    let chunk_elems = num_elems.div_ceil(threads);
    let mut dst = vec![0u8; num_elems * 2];
    std::thread::scope(|s| -> Result<()> {
        let mut handles = Vec::with_capacity(threads);
        for (idx, dst_chunk) in dst.chunks_mut(chunk_elems * 2).enumerate() {
            let elem_start = idx * chunk_elems;
            let elem_end = (elem_start + chunk_elems).min(num_elems);
            let src_chunk = &raw[elem_start * elem_in..elem_end * elem_in];
            handles.push(s.spawn(move || match dtype {
                RawStDtype::Bf16 => bf16_to_fp16_slice(src_chunk, dst_chunk),
                RawStDtype::F32 => f32_to_fp16_slice(src_chunk, dst_chunk),
                _ => Ok(()),
            }));
        }
        for h in handles {
            h.join()
                .map_err(|_| anyhow::anyhow!("parallel fp16 conversion worker panicked"))??;
        }
        Ok(())
    })?;
    Ok(dst)
}

/// Executes per-rank `.1cw` writer closures concurrently across all TP ranks.
pub(crate) fn write_ranks_parallel<F>(writers: &mut [StreamingOnecwWriter], f: F) -> Result<()>
where
    F: Fn(usize, &mut StreamingOnecwWriter) -> Result<()> + Sync,
{
    if writers.len() <= 1 {
        if let Some(w) = writers.first_mut() {
            f(0, w)?;
        }
        return Ok(());
    }
    let f_ref = &f;
    std::thread::scope(|s| -> Result<()> {
        let mut handles = Vec::with_capacity(writers.len());
        for (r, w) in writers.iter_mut().enumerate() {
            handles.push(s.spawn(move || f_ref(r, w)));
        }
        for h in handles {
            h.join()
                .map_err(|_| anyhow::anyhow!("rank writer thread panicked"))??;
        }
        Ok(())
    })
}

/// Slices contiguous rows `[row_start..row_start+row_count)` from a single-read tensor buffer.
pub(crate) fn row_slice_bytes<'a>(
    raw: &'a [u8],
    shape: &[usize],
    elem_bytes: usize,
    row_start: usize,
    row_count: usize,
) -> Result<&'a [u8]> {
    let total_rows = *shape
        .first()
        .ok_or_else(|| anyhow::anyhow!("cannot row-slice scalar tensor"))?;
    if row_start.saturating_add(row_count) > total_rows {
        bail!("row slice [{row_start}..+{row_count}] out of bounds (rows={total_rows})");
    }
    let tail_elems: usize = shape[1..].iter().copied().product();
    let row_bytes = tail_elems * elem_bytes;
    let start = row_start * row_bytes;
    let end = start + row_count * row_bytes;
    raw.get(start..end)
        .ok_or_else(|| anyhow::anyhow!("row slice [{start}..{end}] exceeds raw len {}", raw.len()))
}

/// Splits a 2D `[outer, cols]` buffer across `dst.len()` TP column shards in one pass.
pub(crate) fn append_col_split_tp(
    raw: &[u8],
    outer: usize,
    cols: usize,
    elem_bytes: usize,
    dst: &mut [Vec<u8>],
) -> Result<()> {
    let tp = dst.len();
    if !cols.is_multiple_of(tp) {
        bail!("cols {cols} not divisible by tp={tp}");
    }
    let full_row = cols * elem_bytes;
    let sub_row = (cols / tp) * elem_bytes;
    if raw.len() != outer * full_row {
        bail!(
            "raw byte len {} != expected {} (outer={outer}, cols={cols}, eb={elem_bytes})",
            raw.len(),
            outer * full_row
        );
    }
    for row in 0..outer {
        let base = row * full_row;
        for (r, out) in dst.iter_mut().enumerate() {
            let s = base + r * sub_row;
            out.extend_from_slice(&raw[s..s + sub_row]);
        }
    }
    Ok(())
}

/// Allocates and splits a 2D `[rows, cols]` tensor into `tp` column shards from a single read.
pub(crate) fn split_cols_tp(
    raw: &[u8],
    rows: usize,
    cols: usize,
    elem_bytes: usize,
    tp: usize,
) -> Result<Vec<Vec<u8>>> {
    if !cols.is_multiple_of(tp) {
        bail!("cols {cols} not divisible by tp={tp}");
    }
    let sub_row = (cols / tp) * elem_bytes;
    let mut shards: Vec<Vec<u8>> = (0..tp)
        .map(|_| Vec::with_capacity(rows * sub_row))
        .collect();
    append_col_split_tp(raw, rows, cols, elem_bytes, &mut shards)?;
    Ok(shards)
}

/// Bounded producer-consumer pipeline preserving strict deterministic order `0..total`.
/// Keeps at most `max_in_flight` produced items in memory simultaneously.
pub(crate) fn run_ordered_pipeline<T, P, C>(
    total: usize,
    max_in_flight: usize,
    workers: usize,
    produce: P,
    mut consume: C,
) -> Result<()>
where
    T: Send,
    P: Fn(usize) -> Result<T> + Sync,
    C: FnMut(usize, T) -> Result<()>,
{
    if total == 0 {
        return Ok(());
    }
    let depth = max_in_flight.clamp(1, total);
    let n_workers = workers.clamp(1, depth);
    if n_workers <= 1 {
        for i in 0..total {
            let item = produce(i)?;
            consume(i, item)?;
        }
        return Ok(());
    }

    struct Window {
        next: usize,
        committed: usize,
        aborted: bool,
    }
    struct AbortGuard<'a> {
        win: &'a (Mutex<Window>, Condvar),
        armed: bool,
    }
    impl Drop for AbortGuard<'_> {
        fn drop(&mut self) {
            if self.armed {
                let mut st = match self.win.0.lock() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                st.aborted = true;
                self.win.1.notify_all();
            }
        }
    }

    let window = (
        Mutex::new(Window {
            next: 0,
            committed: 0,
            aborted: false,
        }),
        Condvar::new(),
    );
    let (tx, rx) = mpsc::sync_channel::<(usize, Result<T>)>(depth);
    let produce_ref = &produce;

    std::thread::scope(|s| -> Result<()> {
        let mut handles = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            let tx_w = tx.clone();
            let win_ref = &window;
            handles.push(s.spawn(move || {
                // RAII panic guard: if `produce_ref` unwinds without completing normally,
                // mark `aborted = true` and wake all sibling workers so the consumer never hangs.
                let mut panic_guard = AbortGuard {
                    win: win_ref,
                    armed: true,
                };
                loop {
                    let idx = {
                        let Ok(mut st) = win_ref.0.lock() else {
                            return;
                        };
                        while !st.aborted && st.next < total && st.next >= st.committed + depth {
                            let Ok(next_st) = win_ref.1.wait(st) else {
                                return;
                            };
                            st = next_st;
                        }
                        if st.aborted || st.next >= total {
                            panic_guard.armed = false;
                            return;
                        }
                        let i = st.next;
                        st.next += 1;
                        i
                    };
                    let res = produce_ref(idx);
                    let failed = res.is_err();
                    if tx_w.send((idx, res)).is_err() || failed {
                        // Keep `panic_guard` armed so `Drop` marks aborted + notifies all waiters.
                        return;
                    }
                }
            }));
        }
        drop(tx);

        let mut consumer_guard = AbortGuard {
            win: &window,
            armed: true,
        };
        let mut pending: BTreeMap<usize, T> = BTreeMap::new();
        let mut next_write = 0usize;
        let mut first_err: Option<anyhow::Error> = None;

        while next_write < total {
            while let Some(item) = pending.remove(&next_write) {
                if let Err(e) = consume(next_write, item) {
                    first_err = Some(e);
                    if let Ok(mut st) = window.0.lock() {
                        st.aborted = true;
                        window.1.notify_all();
                    }
                    break;
                }
                next_write += 1;
                if let Ok(mut st) = window.0.lock() {
                    st.committed = next_write;
                    window.1.notify_all();
                }
            }
            if first_err.is_some() || next_write >= total {
                break;
            }
            match rx.recv() {
                Ok((idx, Ok(item))) => {
                    pending.insert(idx, item);
                }
                Ok((_, Err(e))) => {
                    first_err = Some(e);
                    if let Ok(mut st) = window.0.lock() {
                        st.aborted = true;
                        window.1.notify_all();
                    }
                    break;
                }
                Err(_) => {
                    first_err = Some(anyhow::anyhow!(
                        "parallel packer pipeline closed early at item {next_write}/{total}"
                    ));
                    break;
                }
            }
        }
        if first_err.is_none() {
            consumer_guard.armed = false;
        }
        drop(consumer_guard);
        drop(rx);
        drop(pending);
        for h in handles {
            if h.join().is_err() && first_err.is_none() {
                first_err = Some(anyhow::anyhow!(
                    "parallel packer worker thread panicked during ordered pipeline"
                ));
            }
        }
        if let Some(e) = first_err {
            return Err(e);
        }
        Ok(())
    })
}

pub(crate) fn pack_ple_ngram_bin(
    store: &RawSafetensorsStore,
    prefix: &str,
    ple_layer_idx: usize,
    out_dir: &Path,
    skip_if_exists: bool,
) -> Result<(PathBuf, usize, usize)> {
    let shard_prefix =
        format!("{prefix}.layers.{ple_layer_idx}.ple.ple_embedding.ngram_embedding.shard_");
    let mut shards: Vec<(usize, String)> = Vec::new();
    for k in store.keys() {
        if let Some(rest) = k.strip_prefix(&shard_prefix)
            && let Some(id_str) = rest.strip_suffix(".weight")
            && let Ok(id) = id_str.parse::<usize>()
        {
            shards.push((id, k.clone()));
        }
    }
    shards.sort_by_key(|(id, _)| *id);
    if shards.is_empty() {
        bail!("no PLE ngram_embedding.shard_*.weight tensors found for layer {ple_layer_idx}");
    }
    let first_meta = store
        .meta(&shards[0].1)
        .ok_or_else(|| anyhow::anyhow!("missing PLE shard metadata '{}'", shards[0].1))?;
    let row_dim = *first_meta
        .shape
        .get(1)
        .ok_or_else(|| anyhow::anyhow!("expected 2D PLE shard tensor"))?;

    let mut total_rows = 0usize;
    let mut chunks: Vec<(usize, usize, usize, u64)> = Vec::new();
    let rows_per_chunk = (8 * 1024 * 1024 / row_dim.max(1)).max(1);
    let mut file_off = 0u64;
    for (idx, (shard_id, key)) in shards.iter().enumerate() {
        if *shard_id != idx {
            bail!("non-contiguous PLE shard id {shard_id} != {idx}");
        }
        let meta = store
            .meta(key)
            .ok_or_else(|| anyhow::anyhow!("missing PLE shard metadata '{key}'"))?;
        let shard_rows = meta.shape[0];
        let mut r = 0usize;
        while r < shard_rows {
            let take = (shard_rows - r).min(rows_per_chunk);
            chunks.push((idx, r, take, file_off));
            file_off += (take * row_dim) as u64;
            r += take;
        }
        total_rows += shard_rows;
    }
    let expected_bytes = (total_rows * row_dim) as u64;
    let bin_path = out_dir.join("ple_ngram_fp8.bin");

    if skip_if_exists && bin_path.is_file() && fs::metadata(&bin_path)?.len() == expected_bytes {
        return Ok((bin_path, total_rows, row_dim));
    }

    let tmp_path = out_dir.join("ple_ngram_fp8.bin.tmp");
    let written = {
        let out_file = File::create(&tmp_path)?;
        out_file.set_len(expected_bytes)?;
        let workers = packer_threads().min(chunks.len().max(1));
        let next_chunk = AtomicUsize::new(0);
        let written_bytes = AtomicU64::new(0);
        let aborted = AtomicBool::new(false);
        let first_err: Mutex<Option<anyhow::Error>> = Mutex::new(None);

        std::thread::scope(|s| {
            let (chunks_r, shards_r, out_r) = (&chunks, &shards, &out_file);
            let (next_r, wr_r, ab_r, er_r) = (&next_chunk, &written_bytes, &aborted, &first_err);
            for _ in 0..workers {
                s.spawn(move || {
                    while !ab_r.load(Ordering::Acquire) {
                        let ci = next_r.fetch_add(1, Ordering::Relaxed);
                        if ci >= chunks_r.len() {
                            return;
                        }
                        let (shard_idx, row_start, row_count, dst_off) = chunks_r[ci];
                        let res = store
                            .read_row_slice(&shards_r[shard_idx].1, row_start, row_count)
                            .and_then(|buf| {
                                out_r.write_all_at(&buf, dst_off)?;
                                Ok(buf.len() as u64)
                            });
                        match res {
                            Ok(n) => {
                                wr_r.fetch_add(n, Ordering::Relaxed);
                            }
                            Err(e) => {
                                ab_r.store(true, Ordering::Release);
                                if let Ok(mut slot) = er_r.lock()
                                    && slot.is_none()
                                {
                                    *slot = Some(e);
                                }
                                return;
                            }
                        }
                    }
                });
            }
        });

        if let Some(e) = first_err
            .into_inner()
            .map_err(|_| anyhow::anyhow!("PLE packer error mutex poisoned"))?
        {
            let _ = fs::remove_file(&tmp_path);
            return Err(e);
        }
        out_file.sync_data()?;
        written_bytes.load(Ordering::Acquire)
    };

    if written != expected_bytes {
        let _ = fs::remove_file(&tmp_path);
        bail!("PLE bytes {written} != expected {expected_bytes}");
    }
    fs::rename(&tmp_path, &bin_path)?;
    Ok((bin_path, total_rows, row_dim))
}

pub(crate) struct PleTableInfo<'a> {
    pub(crate) bin_path: &'a Path,
    pub(crate) total_rows: usize,
    pub(crate) row_dim: usize,
}

pub(crate) fn emit_ple_replicated(
    writers: &mut [StreamingOnecwWriter],
    store: &RawSafetensorsStore,
    spec: &Qwen4Spec,
    pli: usize,
    ple_bin: PleTableInfo<'_>,
    out_dir: &Path,
) -> Result<()> {
    let PleTableInfo {
        bin_path,
        total_rows,
        row_dim,
    } = ple_bin;
    let pp = format!("{}.layers.{pli}.ple", spec.prefix);
    for sub in [
        "key_proj.weight",
        "value_proj.weight",
        "norm_key.weight",
        "norm_query.weight",
        "norm_conv.weight",
    ] {
        emit_rep_fp16(
            writers,
            store,
            &format!("{pp}.{sub}"),
            &format!("layers.{pli}.ple.{sub}"),
        )?;
    }

    let ck = format!("{pp}.conv1d.weight");
    let cm = store
        .meta(&ck)
        .ok_or_else(|| anyhow::anyhow!("missing '{ck}'"))?;
    let cw_f16 = bytes_to_fp16_raw(cm.dtype, &store.read_tensor(&ck)?)?;
    let cshape = if cm.shape.len() == 3 && cm.shape[1] == 1 {
        vec![cm.shape[0] as i64, cm.shape[2] as i64]
    } else {
        cm.shape.iter().map(|&d| d as i64).collect()
    };
    emit_rep_raw(
        writers,
        &format!("layers.{pli}.ple.conv1d.weight"),
        &cw_f16,
        "fp16",
        cshape,
    )?;

    let read_i64 = |suffix: &str| -> Result<Vec<i64>> {
        let k = format!("{pp}.ple_embedding.{suffix}");
        let m = store
            .meta(&k)
            .ok_or_else(|| anyhow::anyhow!("missing '{k}'"))?;
        bytes_to_i64_vec(m.dtype, &store.read_tensor(&k)?)
    };
    let mult = read_i64("layer_multipliers")?;
    let offs = read_i64("ngram_heads_offsets")?;
    let vsiz = read_i64("ngram_heads_vocab_sizes")?;
    let ws_key = format!("{pp}.ple_embedding.ngram_embedding.weight_scale");
    let ws_meta = store
        .meta(&ws_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{ws_key}'"))?;
    let ws_f32 = bytes_to_f32_raw(ws_meta.dtype, &store.read_tensor(&ws_key)?)?;
    let ws_bytes: [u8; 4] = ws_f32
        .get(..4)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| anyhow::anyhow!("PLE weight_scale '{ws_key}' shorter than 4 bytes"))?;
    let ws_scalar = f32::from_le_bytes(ws_bytes);

    let emit_i64 = |ws: &mut [StreamingOnecwWriter], name: &str, vals: &[i64]| -> Result<()> {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        emit_rep_raw(ws, name, &bytes, "int64", vec![vals.len() as i64])
    };
    emit_i64(
        writers,
        &format!("layers.{pli}.ple.layer_multipliers"),
        &mult,
    )?;
    emit_i64(
        writers,
        &format!("layers.{pli}.ple.ngram_heads_offsets"),
        &offs,
    )?;
    emit_i64(
        writers,
        &format!("layers.{pli}.ple.ngram_heads_vocab_sizes"),
        &vsiz,
    )?;
    let ws_shape: Vec<i64> = ws_meta.shape.iter().map(|&d| d as i64).collect();
    emit_rep_raw(
        writers,
        &format!("layers.{pli}.ple.weight_scale"),
        &ws_f32,
        "fp32",
        ws_shape,
    )?;

    let table_file_name = bin_path
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|n| !n.is_empty())
        .ok_or_else(|| anyhow::anyhow!("invalid PLE table filename '{}'", bin_path.display()))?;
    emit_rep_raw(
        writers,
        &format!("layers.{pli}.ple.table_path_utf8"),
        table_file_name.as_bytes(),
        "uint8",
        vec![table_file_name.len() as i64],
    )?;
    let meta_i64 = [
        pli as i64,
        total_rows as i64,
        row_dim as i64,
        spec.eos_token_id,
        spec.ngram_size,
        spec.heads_per_ngram,
        spec.ple_conv_kernel_size,
        spec.hc_count as i64,
        spec.hc_lowrank as i64,
    ];
    emit_i64(writers, &format!("layers.{pli}.ple.meta_i64"), &meta_i64)?;

    let ple_meta = json!({
        "ple_layer_idx": pli,
        "table_file": table_file_name,
        "num_rows": total_rows,
        "row_dim": row_dim,
        "weight_scale": ws_scalar,
        "eos_token_id": spec.eos_token_id,
        "ngram_size": spec.ngram_size,
        "heads_per_ngram": spec.heads_per_ngram,
        "conv_kernel_size": spec.ple_conv_kernel_size,
        "layer_multipliers": mult,
        "ngram_heads_offsets": offs,
        "ngram_heads_vocab_sizes": vsiz,
    });
    fs::write(
        out_dir.join("ple_meta.json"),
        serde_json::to_vec_pretty(&ple_meta)?,
    )?;
    Ok(())
}

#[cfg(test)]
#[path = "pack_qwen4_aux_tests.rs"]
mod tests;
