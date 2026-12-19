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

use super::engram_peer::EngramRamPool;
use super::types::DSV41_ENGRAM_ROW_BYTES;

pub(crate) const DSV41_ENGRAM_CACHE_BITS: usize = 20;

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

pub(crate) fn open_engram_rows(path: &Path, layer: usize, rows: u64) -> Result<(Arc<File>, i32)> {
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
pub(crate) struct EngramPreadPool(rayon::ThreadPool);

impl EngramPreadPool {
    pub(crate) fn new(n_threads: usize) -> Result<Self> {
        Ok(Self(
            rayon::ThreadPoolBuilder::new()
                .num_threads(n_threads)
                .thread_name(|tid| format!("engram-pread-{tid}"))
                .build()?,
        ))
    }

    pub(crate) fn spawn(&self, job: impl FnOnce() + Send + 'static) {
        self.0.spawn(job);
    }

    pub(crate) fn read_rows(&self, file: &File, row_ids: &[u64], raw: &mut [u8]) -> Result<()> {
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

pub(crate) struct EngramRowRamCache {
    shift: u32,
    keys: Vec<u64>,
    data: Vec<u8>, // [(1 << bits) * DSV41_ENGRAM_ROW_BYTES]
}

impl EngramRowRamCache {
    pub(crate) fn new() -> Self {
        let bits = std::env::var("ONECAT_ENGRAM_CACHE_BITS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|b| b.clamp(16, 25))
            .unwrap_or(DSV41_ENGRAM_CACHE_BITS);
        Self::with_bits(bits)
    }

    pub(crate) fn with_bits(bits: usize) -> Self {
        let bits = bits.clamp(8, 25);
        let size = 1usize << bits;
        Self {
            shift: (64 - bits) as u32,
            keys: vec![u64::MAX; size],
            data: vec![0u8; size * DSV41_ENGRAM_ROW_BYTES],
        }
    }

    #[inline]
    fn slot(&self, row_id: u64) -> usize {
        (row_id.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> self.shift) as usize
    }

    #[inline]
    pub(crate) fn get(&self, row_id: u64) -> Option<&[u8]> {
        let s = self.slot(row_id);
        if self.keys[s] == row_id {
            let off = s * DSV41_ENGRAM_ROW_BYTES;
            Some(&self.data[off..off + DSV41_ENGRAM_ROW_BYTES])
        } else {
            None
        }
    }

    #[inline]
    pub(crate) fn put(&mut self, row_id: u64, bytes: &[u8]) {
        let s = self.slot(row_id);
        self.keys[s] = row_id;
        let off = s * DSV41_ENGRAM_ROW_BYTES;
        self.data[off..off + DSV41_ENGRAM_ROW_BYTES].copy_from_slice(bytes);
    }
}

pub(crate) fn fill_engram_rows_cached(
    pread_pool: &EngramPreadPool,
    ram_cache_mu: &Mutex<EngramRowRamCache>,
    ram_pool: &EngramRamPool,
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

    let local_slab = ram_pool.local_slab.as_deref();

    // Fast path (steady-state 100% RAM + IB peer): overlap parallel 16-thread local RAM gather
    // directly into `dst` with 4-stripe parallel IB peer fetch for `rid >= split_row`!
    // Keep decode/verify batches (`active_rows < 4096`, incl. C=32 M=48 = 1152 rows) on the
    // 264 MB `ram_cache` path so hot peer rows avoid repeated IB RTT stalls.
    if active_rows >= 4096
        && let Some(slab) = local_slab
        && let Some(peer) = ram_pool.peer.as_deref()
        && slab.is_fully_loaded()
        && slab.covers_range(0, peer.split_row)
    {
        let split_row = peer.split_row;
        let dst_active = &mut dst[..active_bytes];
        let (_, (peer_ids, peer_refs, mut peer_raw, peer_misses)) = pread_pool.0.join(
            || {
                dst_active
                    .par_chunks_mut(DSV41_ENGRAM_ROW_BYTES)
                    .zip(row_ids.par_iter())
                    .for_each(|(out, &rid)| {
                        if rid < split_row
                            && let Some(hit) = slab.get_row(rid)
                        {
                            out.copy_from_slice(hit);
                        }
                    });
            },
            || {
                let mut peer_map: HashMap<u64, usize> = HashMap::with_capacity(active_rows / 2);
                let mut peer_ids: Vec<u64> = Vec::with_capacity(active_rows / 2);
                let mut peer_refs: Vec<(usize, usize)> = Vec::with_capacity(active_rows / 2);
                for (idx, &rid) in row_ids.iter().enumerate() {
                    if rid >= split_row {
                        let u_idx = match peer_map.entry(rid) {
                            std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                            std::collections::hash_map::Entry::Vacant(e) => {
                                let id = peer_ids.len();
                                e.insert(id);
                                peer_ids.push(rid);
                                id
                            }
                        };
                        peer_refs.push((idx, u_idx));
                    }
                }
                let mut peer_raw = vec![0u8; peer_ids.len() * DSV41_ENGRAM_ROW_BYTES];
                let peer_misses = if peer_ids.is_empty() {
                    Vec::new()
                } else {
                    peer.fetch_rows(&peer_ids, &mut peer_raw)
                };
                (peer_ids, peer_refs, peer_raw, peer_misses)
            },
        );
        if !peer_misses.is_empty() {
            let mut disk_pos: Vec<(usize, u64)> = peer_misses
                .into_iter()
                .map(|p_idx| (p_idx, peer_ids[p_idx]))
                .collect();
            disk_pos.sort_unstable_by_key(|&(_, rid)| rid);
            let sorted_ids: Vec<u64> = disk_pos.iter().map(|&(_, rid)| rid).collect();
            let mut disk_raw = vec![0u8; sorted_ids.len() * DSV41_ENGRAM_ROW_BYTES];
            pread_pool.read_rows(file, &sorted_ids, &mut disk_raw)?;
            for (d_idx, &(p_idx, _)) in disk_pos.iter().enumerate() {
                let src_off = d_idx * DSV41_ENGRAM_ROW_BYTES;
                let dst_off = p_idx * DSV41_ENGRAM_ROW_BYTES;
                peer_raw[dst_off..dst_off + DSV41_ENGRAM_ROW_BYTES]
                    .copy_from_slice(&disk_raw[src_off..src_off + DSV41_ENGRAM_ROW_BYTES]);
            }
        }
        for &(dst_idx, p_idx) in &peer_refs {
            let src_off = p_idx * DSV41_ENGRAM_ROW_BYTES;
            let dst_off = dst_idx * DSV41_ENGRAM_ROW_BYTES;
            dst_active[dst_off..dst_off + DSV41_ENGRAM_ROW_BYTES]
                .copy_from_slice(&peer_raw[src_off..src_off + DSV41_ENGRAM_ROW_BYTES]);
        }
        return Ok(());
    }

    // 1. Tier 0 (wait-free local 44 GiB RAM slab) -> Tier 1 (1M direct-mapped gap cache),
    //    deduplicating remaining unique misses.
    let mut miss_positions: Vec<(usize, u64)> = Vec::new();
    let mut unique_map: HashMap<u64, usize> = HashMap::new();
    let mut unique_ids: Vec<u64> = Vec::new();
    {
        let cache = ram_cache_mu
            .lock()
            .map_err(|_| anyhow::anyhow!("Engram RAM cache mutex poisoned"))?;
        for (idx, &rid) in row_ids.iter().enumerate() {
            if let Some(slab) = local_slab
                && let Some(hit) = slab.get_row(rid)
            {
                let off = idx * DSV41_ENGRAM_ROW_BYTES;
                dst[off..off + DSV41_ENGRAM_ROW_BYTES].copy_from_slice(hit);
            } else if let Some(hit) = cache.get(rid) {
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

    // 2. Split unique misses into Tier 2 (remote IB peer RAM slab) and Tier 3 (disk pread).
    let mut miss_raw = vec![0u8; unique_ids.len() * DSV41_ENGRAM_ROW_BYTES];
    let mut disk_pos: Vec<(usize, u64)> = Vec::new();
    let mut peer_pos: Vec<usize> = Vec::new();
    let mut peer_ids: Vec<u64> = Vec::new();

    if let Some(peer) = ram_pool.peer.as_deref() {
        for (u_idx, &rid) in unique_ids.iter().enumerate() {
            if rid >= peer.split_row {
                peer_pos.push(u_idx);
                peer_ids.push(rid);
            } else {
                disk_pos.push((u_idx, rid));
            }
        }
        if !peer_ids.is_empty() {
            let mut peer_raw = vec![0u8; peer_ids.len() * DSV41_ENGRAM_ROW_BYTES];
            let peer_misses = peer.fetch_rows(&peer_ids, &mut peer_raw);
            let mut miss_iter = peer_misses.iter().copied().peekable();
            let mut cache = ram_cache_mu
                .lock()
                .map_err(|_| anyhow::anyhow!("Engram RAM cache mutex poisoned"))?;
            for (p_idx, &u_idx) in peer_pos.iter().enumerate() {
                if miss_iter.peek().copied() == Some(p_idx) {
                    miss_iter.next();
                    disk_pos.push((u_idx, peer_ids[p_idx]));
                } else {
                    let src_off = p_idx * DSV41_ENGRAM_ROW_BYTES;
                    let row_bytes = &peer_raw[src_off..src_off + DSV41_ENGRAM_ROW_BYTES];
                    cache.put(peer_ids[p_idx], row_bytes);
                    let dst_off = u_idx * DSV41_ENGRAM_ROW_BYTES;
                    miss_raw[dst_off..dst_off + DSV41_ENGRAM_ROW_BYTES].copy_from_slice(row_bytes);
                }
            }
        }
    } else {
        disk_pos.reserve(unique_ids.len());
        for (u_idx, &rid) in unique_ids.iter().enumerate() {
            disk_pos.push((u_idx, rid));
        }
    }

    // 3. Tier 3: Sort remaining disk misses ascending for optimal OS/SSD read-ahead, then
    //    populate Tier 1 RAM cache ONLY with disk-read rows (reserving it for the ~6% gap!).
    if !disk_pos.is_empty() {
        disk_pos.sort_unstable_by_key(|&(_, rid)| rid);
        let sorted_ids: Vec<u64> = disk_pos.iter().map(|&(_, rid)| rid).collect();
        let mut disk_raw = vec![0u8; sorted_ids.len() * DSV41_ENGRAM_ROW_BYTES];
        pread_pool.read_rows(file, &sorted_ids, &mut disk_raw)?;
        let mut cache = ram_cache_mu
            .lock()
            .map_err(|_| anyhow::anyhow!("Engram RAM cache mutex poisoned"))?;
        for (d_idx, &(u_idx, rid)) in disk_pos.iter().enumerate() {
            let src_off = d_idx * DSV41_ENGRAM_ROW_BYTES;
            let row_bytes = &disk_raw[src_off..src_off + DSV41_ENGRAM_ROW_BYTES];
            cache.put(rid, row_bytes);
            let dst_off = u_idx * DSV41_ENGRAM_ROW_BYTES;
            miss_raw[dst_off..dst_off + DSV41_ENGRAM_ROW_BYTES].copy_from_slice(row_bytes);
        }
    }

    // 4. Scatter resolved rows into destination buffer.
    for &(dst_idx, rid) in &miss_positions {
        let u_idx = unique_map[&rid];
        let src_off = u_idx * DSV41_ENGRAM_ROW_BYTES;
        let dst_off = dst_idx * DSV41_ENGRAM_ROW_BYTES;
        dst[dst_off..dst_off + DSV41_ENGRAM_ROW_BYTES]
            .copy_from_slice(&miss_raw[src_off..src_off + DSV41_ENGRAM_ROW_BYTES]);
    }
    Ok(())
}
