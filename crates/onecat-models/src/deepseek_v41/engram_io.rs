// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Engram row storage, concurrent pread and RAM cache.

use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail};
use onecat_plan::model_config::ModelSources;
use rayon::prelude::*;

use super::types::DSV41_ENGRAM_ROW_BYTES;

pub(super) const DSV41_ENGRAM_CACHE_BITS: usize = 20;
pub(super) const DSV41_ENGRAM_CACHE_SIZE: usize = 1 << DSV41_ENGRAM_CACHE_BITS;

/// Locate Engram sidecars shipped with the pack or model (or their `engram/`
/// subdirectories), with an optional `ONECAT_ENGRAM_DIR` fallback.
pub(super) fn engram_paths(
    sources: &ModelSources,
    layer: usize,
) -> Result<(PathBuf, PathBuf, PathBuf)> {
    let filename = format!("engram-{layer:02}.rows");
    let model = &sources.model_dir;
    let pack = &sources.pack_dir;
    let mut dirs = [pack, model]
        .into_iter()
        .filter(|p| !p.as_os_str().is_empty())
        .flat_map(|p| [p.to_owned(), p.join("engram")])
        .collect::<Vec<_>>();
    let env_dir = std::env::var_os("ONECAT_ENGRAM_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    if let Some(dir) = env_dir {
        let sub = dir.join("engram");
        dirs.push(dir);
        dirs.push(sub);
    }
    let complete = |dir: &Path| {
        dir.join("engram_hash.safetensors").is_file()
            && dir.join("engram_small.safetensors").is_file()
    };
    let root = dirs
        .iter()
        .find(|p| complete(p.as_path()))
        .with_context(|| {
            format!(
                "DeepSeek layer {layer} requires engram_hash.safetensors and engram_small.safetensors together in {}, {}, or ONECAT_ENGRAM_DIR",
                model.display(),
                pack.display()
            )
        })?
        .clone();
    let file = dirs
        .iter()
        .map(|dir| dir.join(&filename))
        .find(|p| p.is_file())
        .with_context(|| {
            format!(
                "DeepSeek layer {layer} requires {filename} and its .json metadata in {}, {}, or ONECAT_ENGRAM_DIR",
                model.display(),
                pack.display()
            )
        })?;
    Ok((
        root.join("engram_hash.safetensors"),
        root.join("engram_small.safetensors"),
        file,
    ))
}

pub(super) fn open_engram_rows(path: &Path, layer: usize, rows: u64) -> Result<(Arc<File>, i32)> {
    let metadata = path.with_extension("json");
    let raw = std::fs::read(&metadata)
        .with_context(|| format!("missing Engram row metadata {}", metadata.display()))?;
    let meta: serde_json::Value =
        serde_json::from_slice(&raw).with_context(|| format!("invalid {}", metadata.display()))?;
    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    if meta["layer"] != layer
        || meta["row_bytes"] != DSV41_ENGRAM_ROW_BYTES
        || meta["rows"] != rows
        || rows.checked_mul(DSV41_ENGRAM_ROW_BYTES as u64) != Some(file.metadata()?.len())
    {
        bail!(
            "Engram layer {layer} needs {rows} rows of {DSV41_ENGRAM_ROW_BYTES} bytes, check {} and {}",
            path.display(),
            metadata.display()
        );
    }
    let bias = meta["row_bias"]
        .as_i64()
        .and_then(|n| i32::try_from(n).ok())
        .with_context(|| format!("missing or invalid row_bias in {}", metadata.display()))?;
    Ok((Arc::new(file), bias))
}

// Keep the CPU pool local to the stage. Each batch borrows its own buffers
// until all reads finish, including when another batch is submitted concurrently.
pub(super) struct EngramPreadPool(rayon::ThreadPool);

impl EngramPreadPool {
    pub(super) fn new(n_threads: usize) -> Result<Self> {
        Ok(Self(
            rayon::ThreadPoolBuilder::new()
                .num_threads(n_threads)
                .thread_name(|tid| format!("engram-pread-{tid}"))
                .build()?,
        ))
    }

    pub(super) fn spawn(&self, job: impl FnOnce() + Send + 'static) {
        self.0.spawn(job);
    }

    pub(super) fn read_rows(&self, file: &File, row_ids: &[u64], raw: &mut [u8]) -> Result<()> {
        let read = |(dst, &id): (&mut [u8], &u64)| {
            file.read_exact_at(dst, id * DSV41_ENGRAM_ROW_BYTES as u64)
        };
        if row_ids.len() <= 4 {
            raw.chunks_mut(DSV41_ENGRAM_ROW_BYTES)
                .zip(row_ids)
                .try_for_each(read)?;
        } else {
            self.0.install(|| {
                raw.par_chunks_mut(DSV41_ENGRAM_ROW_BYTES)
                    .zip(row_ids)
                    .try_for_each(read)
            })?;
        }
        Ok(())
    }
}

pub(super) struct EngramRowRamCache {
    keys: Vec<u64>,
    data: Vec<u8>, // [DSV41_ENGRAM_CACHE_SIZE * DSV41_ENGRAM_ROW_BYTES]
}

impl EngramRowRamCache {
    pub(super) fn new() -> Self {
        Self {
            keys: vec![u64::MAX; DSV41_ENGRAM_CACHE_SIZE],
            data: vec![0u8; DSV41_ENGRAM_CACHE_SIZE * DSV41_ENGRAM_ROW_BYTES],
        }
    }

    #[inline]
    fn slot(row_id: u64) -> usize {
        (row_id.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - DSV41_ENGRAM_CACHE_BITS)) as usize
    }

    #[inline]
    pub(super) fn get(&self, row_id: u64) -> Option<&[u8]> {
        let s = Self::slot(row_id);
        if self.keys[s] == row_id {
            let off = s * DSV41_ENGRAM_ROW_BYTES;
            Some(&self.data[off..off + DSV41_ENGRAM_ROW_BYTES])
        } else {
            None
        }
    }

    #[inline]
    pub(super) fn put(&mut self, row_id: u64, bytes: &[u8]) {
        let s = Self::slot(row_id);
        self.keys[s] = row_id;
        let off = s * DSV41_ENGRAM_ROW_BYTES;
        self.data[off..off + DSV41_ENGRAM_ROW_BYTES].copy_from_slice(bytes);
    }
}

pub(super) fn fill_engram_rows_cached(
    pread_pool: &EngramPreadPool,
    ram_cache_mu: &Mutex<EngramRowRamCache>,
    file: &Arc<File>,
    row_ids: &[u64],
    dst: &mut [u8],
) -> Result<()> {
    let active_rows = row_ids.len();
    let active_bytes = active_rows * DSV41_ENGRAM_ROW_BYTES;
    if dst.len() > active_bytes {
        dst[active_bytes..].fill(0);
    }
    if active_rows == 0 {
        return Ok(());
    }

    // 1. Check direct-mapped RAM cache & deduplicate unique misses!
    let mut miss_positions: Vec<(usize, u64)> = Vec::new();
    let mut unique_map: HashMap<u64, usize> = HashMap::new();
    let mut unique_ids: Vec<u64> = Vec::new();
    {
        let cache = ram_cache_mu
            .lock()
            .map_err(|_| anyhow::anyhow!("Engram RAM cache mutex poisoned"))?;
        for (idx, &rid) in row_ids.iter().enumerate() {
            if let Some(hit) = cache.get(rid) {
                let off = idx * DSV41_ENGRAM_ROW_BYTES;
                dst[off..off + DSV41_ENGRAM_ROW_BYTES].copy_from_slice(hit);
            } else {
                miss_positions.push((idx, rid));
                if let std::collections::hash_map::Entry::Vacant(e) = unique_map.entry(rid) {
                    e.insert(unique_ids.len());
                    unique_ids.push(rid);
                }
            }
        }
    }

    if unique_ids.is_empty() {
        return Ok(());
    }

    // 2. Sort unique missing row_ids ascending for optimal OS page-cache / NFS read-ahead.
    unique_ids.sort_unstable();
    for (pos, &rid) in unique_ids.iter().enumerate() {
        unique_map.insert(rid, pos);
    }

    let mut miss_raw = vec![0u8; unique_ids.len() * DSV41_ENGRAM_ROW_BYTES];
    pread_pool.read_rows(file, &unique_ids, &mut miss_raw)?;

    // 3. Populate RAM cache and scatter into destination buffer.
    {
        let mut cache = ram_cache_mu
            .lock()
            .map_err(|_| anyhow::anyhow!("Engram RAM cache mutex poisoned"))?;
        for (u_idx, &rid) in unique_ids.iter().enumerate() {
            let src_off = u_idx * DSV41_ENGRAM_ROW_BYTES;
            cache.put(rid, &miss_raw[src_off..src_off + DSV41_ENGRAM_ROW_BYTES]);
        }
    }
    for &(dst_idx, rid) in &miss_positions {
        let u_idx = unique_map[&rid];
        let src_off = u_idx * DSV41_ENGRAM_ROW_BYTES;
        let dst_off = dst_idx * DSV41_ENGRAM_ROW_BYTES;
        dst[dst_off..dst_off + DSV41_ENGRAM_ROW_BYTES]
            .copy_from_slice(&miss_raw[src_off..src_off + DSV41_ENGRAM_ROW_BYTES]);
    }
    Ok(())
}
