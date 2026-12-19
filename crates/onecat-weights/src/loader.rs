// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — High-throughput .1cw weight loader:
// Balanced pread + posix_fadvise(SEQUENTIAL) + conditional DONTNEED (<32 GiB host RAM)
// + double-buffered PinnedRing H2D + NVLink P2P broadcast + in-arena GPU QPN2 repacking.

use std::collections::HashMap;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, OnecatDtype, OnecatGgmlType, OnecatQuantLayout, PinnedRing,
    Session, stream_sync,
};
use tracing::info;

use crate::format::{ONECW_FLAG_REPLICATED_OMITTED, OnecwHeader, OnecwManifest};
use crate::loader_io::{
    advise_dontneed, advise_sequential, infer_wna16_group_sizes, pread_parallel,
    repack_nvfp4_in_arena, repack_wna16_in_arena, should_evict_page_cache,
};
use crate::onecw_writer::OnecwFile;

#[derive(Debug, Clone)]
pub struct LoadedTensor {
    pub name: String,
    pub offset: u64,
    pub nbytes: u64,
    pub dtype: OnecatDtype,
    pub ggml_type: Option<OnecatGgmlType>,
    pub layout: OnecatQuantLayout,
    pub shape: Vec<i64>,
    pub replicated: bool,
    pub global_scale: f32,
    pub quant_group_size: i32,
}

#[derive(Debug, Clone, Default)]
pub struct LoadTimings {
    pub header_s: f64,
    pub pread_h2d_s: f64,
    pub broadcast_s: f64,
    pub repack_s: f64,
    pub total_load_s: f64,
    pub file_bytes_read: u64,
    pub arena_bytes: u64,
    pub replicated_bytes: u64,
    pub repacked_tensors: usize,
}

impl LoadTimings {
    pub fn gb_per_s(&self) -> f64 {
        if self.pread_h2d_s > 0.0 {
            (self.file_bytes_read as f64) / 1e9 / self.pread_h2d_s
        } else {
            0.0
        }
    }
}

pub struct LoadOptions {
    pub loader_threads: usize,
    pub ring_slots: u32,
    pub chunk_bytes: usize,
    pub repack_qpn2: bool,
    pub strict_plan: bool,
    /// Routed-expert host offload for GGUF packs (`None` or fraction 0 = everything on the GPU).
    pub expert_offload: Option<crate::expert_offload::ExpertOffloadConfig>,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            loader_threads: 2,
            ring_slots: 4,
            chunk_bytes: 16 * 1024 * 1024, // 16 MiB per pinned ring slot
            repack_qpn2: true,
            strict_plan: true,
            expert_offload: None,
        }
    }
}

/// Owns the single contiguous 256B-aligned VRAM Weight Arena for one GPU rank.
pub struct WeightArena {
    arena: DeviceBuffer,
    pack_dir: PathBuf,
    pub header: OnecwHeader,
    pub manifest: OnecwManifest,
    pub tensors: HashMap<String, LoadedTensor>,
    pub timings: LoadTimings,
    /// Experts kept in device-mapped host memory, and every expert's address, when offloaded.
    offload: Option<crate::expert_offload_load::OffloadedExperts>,
}

unsafe impl Send for WeightArena {}
// SAFETY: `WeightArena` is immutable after load and all weight accesses are read-only
// GPU tensor reads synchronized across concurrent CUDA streams.
unsafe impl Sync for WeightArena {}

impl WeightArena {
    pub fn rank_file_path(pack_dir: &Path, rank: usize) -> PathBuf {
        pack_dir.join(format!("rank{rank}.1cw"))
    }

    pub fn read_header_and_manifest(path: &Path) -> Result<(OnecwHeader, OnecwManifest)> {
        let (_, header, manifest) = OnecwFile::read_metadata(path)?;
        Ok((header, manifest))
    }

    /// Check every local shard before starting any NVLink broadcasts.
    pub fn validate_pack(dir: &Path, tp: usize, pp: usize, stage: usize) -> Result<()> {
        for rank in 0..tp {
            let path = Self::rank_file_path(dir, rank);
            let (_, h) = OnecwHeader::open(&path)?;
            if (
                h.rank as usize,
                h.world_size as usize,
                h.tp_size as usize,
                h.pp_size as usize,
                h.reserved as usize,
            ) != (rank, tp, tp, pp, stage)
            {
                bail!(
                    "{}",
                    crate::preflight::format_pack_mismatch_error(&path, &h, rank, tp, pp, stage)
                );
            }
        }
        Ok(())
    }

    /// Streams `rank{rank}.1cw` into a single 256B-aligned VRAM Weight Arena,
    /// broadcasts replicated weights over NVLink when `world_size > 1`, and optionally
    /// repacks NVFP4 raw weights in-place to SM70 QPN2 layout.
    pub fn load_rank(
        sess: &Session,
        comm: Option<&Comm>,
        pack_dir: &Path,
        rank: usize,
        world_size: usize,
        opts: &LoadOptions,
    ) -> Result<Self> {
        let t_total = Instant::now();
        let path = Self::rank_file_path(pack_dir, rank);

        let t_hdr = Instant::now();
        let (file, header, manifest) = OnecwFile::read_metadata(&path)?;
        if header.rank as usize != rank {
            bail!(
                "{} has header.rank={}, expected rank={rank}",
                path.display(),
                header.rank
            );
        }
        if header.world_size as usize != world_size {
            bail!(
                "{} was packed for world_size={}, current world_size={world_size}",
                path.display(),
                header.world_size
            );
        }
        let header_s = t_hdr.elapsed().as_secs_f64();

        if let Some(cfg) = opts.expert_offload.as_ref().filter(|c| c.enabled()) {
            let t_io = Instant::now();
            let s = crate::expert_offload_load::stream_offloaded(
                sess, &file, &header, &manifest, cfg, rank, opts,
            )?;
            let io = (t_io.elapsed().as_secs_f64(), 0u64);
            return Self::finish_load(
                sess,
                comm,
                (pack_dir, rank, world_size, opts),
                (s.arena, header, manifest, Some(s.offsets), Some(s.experts)),
                (t_total, header_s, io),
            );
        }

        let arena_bytes = manifest.arena_bytes as usize;
        let arena = sess.alloc_buffer(arena_bytes).with_context(|| {
            format!(
                "failed to allocate {:.2} GiB VRAM Weight Arena on rank {rank}",
                arena_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
            )
        })?;

        // 1. Stream this rank's contiguous file payload using multi-threaded pread + PinnedRing H2D
        let t_io = Instant::now();
        let file = Arc::new(file);
        let file_data_bytes = header.data_bytes as usize;
        let arena_dst_base_offset = manifest.file_data_offset_in_arena as usize;
        let ple_evict_bytes = compute_ple_evict_bytes(pack_dir, world_size, file_data_bytes as u64);
        let ple_evict = ple_evict_bytes > 0;
        let ple_retain_bytes = if ple_evict {
            let raw_retain_end = header
                .data_offset
                .saturating_add((file_data_bytes as u64).saturating_sub(ple_evict_bytes));
            let aligned_retain_end = raw_retain_end & !4095u64;
            aligned_retain_end.saturating_sub(header.data_offset) as usize
        } else {
            file_data_bytes
        };
        let mut actual_evict_bytes = 0u64;
        if file_data_bytes > 0 {
            let low_ram_evict = should_evict_page_cache() || is_low_ram_cgroup();
            if !low_ram_evict {
                // Enable aggressive kernel readahead throughout the sequential pread pass;
                // when `ple_evict` is set we stream-drop only the over-budget tail past
                // `ple_retain_bytes` so host-resident PLE tables keep full RAM headroom while
                // preserving as much reusable `.1cw` page cache as fits safely (RSI-0072).
                advise_sequential(&file, header.data_offset, file_data_bytes as u64);
            }

            let chunk_bytes = opts.chunk_bytes.max(1024 * 1024);
            let ring = PinnedRing::new(sess, opts.ring_slots.max(2), chunk_bytes)?;
            let copy_stream = sess.copy_stream();
            let n_threads = opts.loader_threads.clamp(1, 32);

            let mut done = 0usize;
            while done < file_data_bytes {
                let this_len = (file_data_bytes - done).min(chunk_bytes);
                let file_off = header.data_offset + done as u64;
                let (slot_idx, host_ptr) = ring.acquire()?;

                // Balanced pread directly into the acquired pinned host buffer.
                pread_parallel(&file, host_ptr, file_off, this_len, n_threads)?;

                if low_ram_evict {
                    // Low-RAM host/container (<32 GiB): drop each chunk immediately to avoid OOM pressure.
                    advise_dontneed(&file, file_off, this_len as u64);
                } else if ple_evict && done + this_len > ple_retain_bytes {
                    // Stream-drop only the over-budget tail so reading large `.1cw` shards never
                    // displaces resident PLE/Engram tables or retained weight pages mid-load.
                    let evict_start = done.max(ple_retain_bytes);
                    let evict_len = (done + this_len) - evict_start;
                    advise_dontneed(
                        &file,
                        header.data_offset + evict_start as u64,
                        evict_len as u64,
                    );
                }

                let dst_dev = DeviceMutPtr::from_buf_offset(&arena, arena_dst_base_offset + done);
                ops_mem::pinned_ring_submit_h2d(&ring, slot_idx, dst_dev, this_len, copy_stream)?;
                done += this_len;
            }
            ring.sync_all()?;
            stream_sync(copy_stream)?;
            if low_ram_evict {
                actual_evict_bytes = file_data_bytes as u64;
            } else if ple_evict {
                if ple_retain_bytes == 0 {
                    ops_mem::fadvise_dontneed(&file, 0, 0);
                    actual_evict_bytes = file_data_bytes as u64;
                } else {
                    let tail_off = header.data_offset.saturating_add(ple_retain_bytes as u64);
                    ops_mem::fadvise_dontneed(&file, tail_off as i64, 0);
                    actual_evict_bytes = (file_data_bytes - ple_retain_bytes) as u64;
                }
            }
        }
        let io = (t_io.elapsed().as_secs_f64(), actual_evict_bytes);
        Self::finish_load(
            sess,
            comm,
            (pack_dir, rank, world_size, opts),
            (arena, header, manifest, None, None),
            (t_total, header_s, io),
        )
    }

    /// Replicated-prefix broadcast, tensor table (offsets remapped when experts were offloaded),
    /// optional in-arena repacking and timings: shared by the plain and the offloaded load.
    #[allow(clippy::type_complexity)]
    fn finish_load(
        sess: &Session,
        comm: Option<&Comm>,
        (pack_dir, rank, world_size, opts): (&Path, usize, usize, &LoadOptions),
        (arena, header, manifest, offsets, offload): (
            DeviceBuffer,
            OnecwHeader,
            OnecwManifest,
            Option<HashMap<String, u64>>,
            Option<crate::expert_offload_load::OffloadedExperts>,
        ),
        (t_total, header_s, (pread_h2d_s, actual_evict_bytes)): (Instant, f64, (f64, u64)),
    ) -> Result<Self> {
        let ple_evict = actual_evict_bytes > 0;

        // 2. Replicate shared tensors [0..replicated_bytes) from rank 0 over NVLink P2P
        let t_bcast = Instant::now();
        let replicated_bytes = manifest.replicated_bytes as usize;
        let needs_broadcast = world_size > 1
            && replicated_bytes > 0
            && (header.flags & ONECW_FLAG_REPLICATED_OMITTED != 0
                || manifest.file_data_offset_in_arena > 0);
        if needs_broadcast {
            let comm = comm.ok_or_else(|| {
                anyhow::anyhow!(
                    "rank {rank} requires NVLink broadcast for {} replicated bytes, but Comm is None",
                    replicated_bytes
                )
            })?;
            let comm_stream = sess.comm_stream();
            ops_comm::broadcast(
                comm,
                DeviceMutPtr::from_buf(&arena),
                replicated_bytes,
                0,
                comm_stream,
            )?;
            stream_sync(comm_stream)?;
        }
        let broadcast_s = t_bcast.elapsed().as_secs_f64();

        // 3. Build tensor lookup table
        let mut tensors = HashMap::with_capacity(manifest.tensors.len());
        for tm in &manifest.tensors {
            let lt = LoadedTensor {
                name: tm.name.clone(),
                offset: offsets
                    .as_ref()
                    .and_then(|o| o.get(&tm.name).copied())
                    .unwrap_or(tm.offset),
                nbytes: tm.nbytes,
                dtype: tm.parse_dtype()?,
                ggml_type: tm.parse_ggml_type(),
                layout: tm.parse_layout()?,
                shape: tm.shape.clone(),
                replicated: tm.replicated,
                global_scale: tm.global_scale,
                quant_group_size: 0,
            };
            tensors.insert(tm.name.clone(), lt);
        }
        infer_wna16_group_sizes(&manifest.tensors, &mut tensors);

        // 4. Optional GPU in-arena repacking for NVFP4_RAW -> QPN2 and WNA16 ROW_MAJOR -> AWQ_QPN
        let t_repack = Instant::now();
        let mut repacked_tensors = 0usize;
        if opts.repack_qpn2 {
            repacked_tensors = repack_nvfp4_in_arena(
                sess,
                &arena,
                &manifest.tensors,
                &mut tensors,
                opts.strict_plan,
            )?;
            repacked_tensors += repack_wna16_in_arena(
                sess,
                &arena,
                &manifest.tensors,
                &mut tensors,
                opts.strict_plan,
            )?;
        }
        let repack_s = t_repack.elapsed().as_secs_f64();

        let timings = LoadTimings {
            header_s,
            pread_h2d_s,
            broadcast_s,
            repack_s,
            total_load_s: t_total.elapsed().as_secs_f64(),
            file_bytes_read: header.data_bytes,
            arena_bytes: arena.len() as u64,
            replicated_bytes: manifest.replicated_bytes,
            repacked_tensors,
        };

        info!(
            rank,
            file_gb = format_args!("{:.2}", timings.file_bytes_read as f64 / 1e9),
            pread_h2d_s = format_args!("{:.3}", timings.pread_h2d_s),
            gb_per_s = format_args!("{:.2}", timings.gb_per_s()),
            broadcast_s = format_args!("{:.3}", timings.broadcast_s),
            repack_s = format_args!("{:.3}", timings.repack_s),
            repacked = timings.repacked_tensors,
            ple_evict,
            ple_evict_gb = format_args!("{:.2}", actual_evict_bytes as f64 / 1e9),
            ple_retain_gb = format_args!(
                "{:.2}",
                timings.file_bytes_read.saturating_sub(actual_evict_bytes) as f64 / 1e9
            ),
            "loaded .1cw weight arena"
        );

        Ok(Self {
            arena,
            pack_dir: pack_dir.to_path_buf(),
            header,
            manifest,
            tensors,
            timings,
            offload,
        })
    }

    pub fn pack_dir(&self) -> &Path {
        &self.pack_dir
    }

    pub fn get(&self, name: &str) -> Result<(&LoadedTensor, *const c_void)> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("missing tensor '{name}' in .1cw WeightArena"))?;
        let ptr = self.arena.offset_ptr(meta.offset as usize);
        Ok((meta, ptr))
    }

    pub fn get_opt(&self, name: &str) -> Option<(&LoadedTensor, *const c_void)> {
        self.tensors
            .get(name)
            .map(|meta| (meta, self.arena.offset_ptr(meta.offset as usize)))
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn arena_bytes(&self) -> usize {
        self.arena.len()
    }

    /// Device-visible base address of every expert of an offloaded expert tensor (device bank or
    /// mapped host memory), `None` when the tensor is wholly in the arena.
    pub fn expert_table(&self, name: &str) -> Option<&[u64]> {
        self.offload.as_ref().and_then(|o| o.table(name))
    }

    /// The cold experts of an offloaded expert tensor (contiguous in the mapped host arena).
    pub fn expert_cold_block(
        &self,
        name: &str,
    ) -> Option<crate::expert_offload_load::ExpertColdBlock> {
        self.offload.as_ref().and_then(|o| o.cold_block(name))
    }

    /// Bytes of routed experts kept in host memory instead of the arena.
    pub fn offloaded_bytes(&self) -> u64 {
        self.offload.as_ref().map_or(0, |o| o.host_bytes())
    }
}

/// Resolves a recorded PLE sidecar path strictly inside `pack_dir`.
///
/// Supports both new packs that store a relative filename (`"ple_ngram_fp8.bin"`) and legacy packs
/// that embedded an absolute build-time path (`"/old/dir/ple_ngram_fp8.bin"`) by extracting the
/// sidecar filename and resolving it exclusively under `pack_dir`. Never opens external paths or
/// parent-directory traversals.
pub fn resolve_local_ple_sidecar_path(pack_dir: &Path, recorded_path: &str) -> Result<PathBuf> {
    use std::path::Component;

    let trimmed = recorded_path.trim();
    if trimmed.is_empty() {
        bail!("empty PLE sidecar path in pack metadata");
    }
    let raw = Path::new(trimmed);
    if raw.is_absolute() {
        let name = raw.file_name().ok_or_else(|| {
            anyhow::anyhow!("invalid absolute PLE sidecar path '{trimmed}' (missing filename)")
        })?;
        if name.is_empty() || name == "." || name == ".." {
            bail!("invalid PLE sidecar filename in '{trimmed}'");
        }
        return Ok(pack_dir.join(name));
    }
    let mut rel = PathBuf::new();
    for comp in raw.components() {
        match comp {
            Component::Normal(part) => rel.push(part),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                bail!(
                    "PLE sidecar path '{trimmed}' escapes pack directory '{}'",
                    pack_dir.display()
                );
            }
        }
    }
    if rel.as_os_str().is_empty() {
        bail!("invalid relative PLE sidecar path '{trimmed}'");
    }
    Ok(pack_dir.join(rel))
}

/// Resolves and validates a pack-local PLE sidecar file before mmap.
///
/// Rejects missing local sidecars (never falling back to external legacy paths), non-files, and
/// truncated or size-mismatched tables before inference can fault or panic.
pub fn validate_local_ple_sidecar(
    pack_dir: &Path,
    recorded_path: &str,
    num_rows: usize,
    row_dim: usize,
) -> Result<PathBuf> {
    let expected_bytes = (num_rows as u64)
        .checked_mul(row_dim as u64)
        .filter(|&n| n > 0)
        .ok_or_else(|| anyhow::anyhow!("invalid PLE table dimensions {num_rows}x{row_dim}"))?;
    let local_path = resolve_local_ple_sidecar_path(pack_dir, recorded_path)?;
    let meta = std::fs::metadata(&local_path).with_context(|| {
        format!(
            "missing local PLE sidecar '{}' in pack directory '{}' (metadata recorded '{}'; refusing external fallback)",
            local_path.display(),
            pack_dir.display(),
            recorded_path
        )
    })?;
    if !meta.is_file() {
        bail!(
            "local PLE sidecar '{}' is not a regular file",
            local_path.display()
        );
    }
    if meta.len() != expected_bytes {
        bail!(
            "invalid local PLE sidecar '{}' size: got {} bytes, expected {} bytes ({} rows x {} dim)",
            local_path.display(),
            meta.len(),
            expected_bytes,
            num_rows,
            row_dim
        );
    }
    Ok(local_path)
}

const PLE_PAGE_CACHE_HEADROOM_BYTES: u64 = 8 * 1024 * 1024 * 1024; // 8 GiB vs total/cgroup limit
const PLE_AVAIL_HEADROOM_BYTES: u64 = 4 * 1024 * 1024 * 1024; // 4 GiB vs live MemAvailable
const LOW_RAM_CGROUP_LIMIT_BYTES: u64 = 32 * 1024 * 1024 * 1024; // 32 GiB
#[cfg(any(target_os = "linux", test))]
const CGROUP_UNLIMITED_SENTINEL: u64 = 1u64 << 60;

#[derive(Debug, Clone, Copy, Default)]
struct HostMemSnapshot {
    mem_total_bytes: u64,
    mem_available_bytes: Option<u64>,
    cgroup_limit_bytes: Option<u64>,
    cgroup_available_bytes: Option<u64>,
}

fn detect_ple_file_bytes(pack_dir: &Path) -> u64 {
    let meta_path = pack_dir.join("ple_meta.json");
    if let Ok(text) = std::fs::read_to_string(&meta_path)
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&text)
        && let Some(table_file) = val.get("table_file").and_then(|v| v.as_str())
        && let Ok(local) = resolve_local_ple_sidecar_path(pack_dir, table_file)
        && let Ok(meta) = std::fs::metadata(&local)
    {
        return meta.len();
    }
    std::fs::metadata(pack_dir.join("ple_ngram_fp8.bin"))
        .map(|m| m.len())
        .unwrap_or(0)
}

fn total_rank_file_bytes(pack_dir: &Path, world_size: usize, fallback_rank_bytes: u64) -> u64 {
    let mut sum = 0u64;
    for r in 0..world_size.max(1) {
        if let Ok(meta) = std::fs::metadata(WeightArena::rank_file_path(pack_dir, r)) {
            sum = sum.saturating_add(meta.len());
        }
    }
    if sum > 0 {
        sum
    } else {
        fallback_rank_bytes.saturating_mul(world_size.max(1) as u64)
    }
}

#[cfg(any(target_os = "linux", test))]
fn parse_meminfo_snapshot(text: &str) -> Option<(u64, Option<u64>)> {
    let mut total = None;
    let mut avail = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:")
            && let Some(kb) = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
        {
            total = Some(kb.saturating_mul(1024));
        } else if let Some(rest) = line.strip_prefix("MemAvailable:")
            && let Some(kb) = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
        {
            avail = Some(kb.saturating_mul(1024));
        }
    }
    total.map(|t| (t, avail))
}

#[cfg(any(target_os = "linux", test))]
fn parse_cgroup_limit_bytes(text: &str) -> Option<u64> {
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed == "max" {
        return None;
    }
    let bytes = trimmed.parse::<u64>().ok()?;
    (bytes > 0 && bytes < CGROUP_UNLIMITED_SENTINEL).then_some(bytes)
}

#[cfg(any(target_os = "linux", test))]
fn parse_cgroup_reclaimable_file_bytes(stat_text: &str) -> u64 {
    let mut active_file = 0u64;
    let mut inactive_file = 0u64;
    let mut v1_total_cache = 0u64;
    let mut v1_cache = 0u64;
    for line in stat_text.lines() {
        let mut parts = line.split_whitespace();
        let (Some(k), Some(v)) = (parts.next(), parts.next()) else {
            continue;
        };
        let Ok(val) = v.parse::<u64>() else {
            continue;
        };
        match k {
            "active_file" => active_file = val,
            "inactive_file" => inactive_file = val,
            "total_cache" => v1_total_cache = val,
            "cache" => v1_cache = val,
            _ => {}
        }
    }
    let v2 = active_file.saturating_add(inactive_file);
    if v2 > 0 {
        v2
    } else if v1_total_cache > 0 {
        v1_total_cache
    } else {
        v1_cache
    }
}

#[cfg(target_os = "linux")]
fn read_cgroup_memory_limits() -> (Option<u64>, Option<u64>) {
    // Cgroup v2 first
    if let Ok(max_txt) = std::fs::read_to_string("/sys/fs/cgroup/memory.max")
        && let Some(limit) = parse_cgroup_limit_bytes(&max_txt)
    {
        let avail = std::fs::read_to_string("/sys/fs/cgroup/memory.current")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map(|cur| {
                let file_cache = std::fs::read_to_string("/sys/fs/cgroup/memory.stat")
                    .ok()
                    .map_or(0, |st| parse_cgroup_reclaimable_file_bytes(&st));
                limit.saturating_sub(cur.saturating_sub(file_cache))
            });
        return (Some(limit), avail);
    }
    // Cgroup v1 fallback
    if let Ok(lim_txt) = std::fs::read_to_string("/sys/fs/cgroup/memory/memory.limit_in_bytes")
        && let Some(limit) = parse_cgroup_limit_bytes(&lim_txt)
    {
        let avail = std::fs::read_to_string("/sys/fs/cgroup/memory/memory.usage_in_bytes")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map(|cur| {
                let file_cache = std::fs::read_to_string("/sys/fs/cgroup/memory/memory.stat")
                    .ok()
                    .map_or(0, |st| parse_cgroup_reclaimable_file_bytes(&st));
                limit.saturating_sub(cur.saturating_sub(file_cache))
            });
        return (Some(limit), avail);
    }
    (None, None)
}

#[cfg(target_os = "linux")]
fn read_host_mem_snapshot() -> Option<HostMemSnapshot> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let (mem_total_bytes, mem_available_bytes) = parse_meminfo_snapshot(&text)?;
    let (cgroup_limit_bytes, cgroup_available_bytes) = read_cgroup_memory_limits();
    Some(HostMemSnapshot {
        mem_total_bytes,
        mem_available_bytes,
        cgroup_limit_bytes,
        cgroup_available_bytes,
    })
}

#[cfg(not(target_os = "linux"))]
fn read_host_mem_snapshot() -> Option<HostMemSnapshot> {
    None
}

fn is_low_ram_cgroup() -> bool {
    read_host_mem_snapshot()
        .and_then(|s| s.cgroup_limit_bytes)
        .is_some_and(|lim| lim < LOW_RAM_CGROUP_LIMIT_BYTES)
}

/// Computes the proportional over-budget tail bytes of this rank's `.1cw` file to evict from
/// the OS page cache so host-resident PLE/Engram tables and OS safety headroom remain protected
/// while keeping every fitting prefix page hot across restarts (RSI-0072).
fn ple_evict_bytes_for_rank(
    mem: HostMemSnapshot,
    rank_file_total_bytes: u64,
    this_rank_file_bytes: u64,
    ple_bytes: u64,
) -> u64 {
    if ple_bytes == 0 || rank_file_total_bytes == 0 || this_rank_file_bytes == 0 {
        return 0;
    }
    let effective_total = match mem.cgroup_limit_bytes {
        Some(lim) if lim > 0 => mem.mem_total_bytes.min(lim),
        _ => mem.mem_total_bytes,
    };
    let total_headroom = PLE_PAGE_CACHE_HEADROOM_BYTES.max(ple_bytes / 4);
    let avail_headroom = PLE_AVAIL_HEADROOM_BYTES.max(ple_bytes / 6);
    let total_budget = effective_total.saturating_sub(total_headroom);
    let effective_avail = match (mem.mem_available_bytes, mem.cgroup_available_bytes) {
        (Some(a), Some(b)) => Some(a.min(b).min(effective_total)),
        (Some(a), None) | (None, Some(a)) => Some(a.min(effective_total)),
        (None, None) => None,
    };
    let cache_budget = match effective_avail {
        Some(avail) => total_budget.min(avail.saturating_sub(avail_headroom)),
        None => total_budget,
    };
    let retain_total = cache_budget.saturating_sub(ple_bytes);
    if retain_total >= rank_file_total_bytes {
        return 0;
    }
    let deficit = rank_file_total_bytes - retain_total;
    let share = ((deficit as u128) * (this_rank_file_bytes as u128))
        .div_ceil(rank_file_total_bytes as u128) as u64;
    let page_aligned = (share.saturating_add(4095)) & !4095u64;
    page_aligned.min(this_rank_file_bytes)
}

fn compute_ple_evict_bytes(pack_dir: &Path, world_size: usize, this_rank_bytes: u64) -> u64 {
    // Also protect host-resident Engram RAM slabs (`ONECAT_ENGRAM_LOCAL_ROWS` / `ONECAT_ENGRAM_SERVE`,
    // ~47 GiB/node) from being pushed into swap by stale `.1cw` OS page cache after H2D finishes.
    let engram_ram_active = std::env::var_os("ONECAT_ENGRAM_LOCAL_ROWS")
        .is_some_and(|v| !v.is_empty())
        || std::env::var_os("ONECAT_ENGRAM_SERVE").is_some_and(|v| !v.is_empty());
    let ple_bytes = detect_ple_file_bytes(pack_dir);
    let sidecar_bytes = if engram_ram_active {
        ple_bytes.max(48 * 1024 * 1024 * 1024)
    } else {
        ple_bytes
    };
    if sidecar_bytes == 0 || this_rank_bytes == 0 {
        return 0;
    }
    let Some(mem) = read_host_mem_snapshot() else {
        return 0;
    };
    let rank_total_bytes = total_rank_file_bytes(pack_dir, world_size, this_rank_bytes);
    ple_evict_bytes_for_rank(mem, rank_total_bytes, this_rank_bytes, sidecar_bytes)
}

#[cfg(test)]
#[path = "loader_tests.rs"]
mod tests;
