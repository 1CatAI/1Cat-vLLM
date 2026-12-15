// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Pure-Rust streaming `.1cw` v1 binary weight container writer
// (`OnecwWriter`, single-pass 1 MiB reserved prefix) and CPU-only inspector (`OnecwFile`).

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

use crate::format::{
    ONECW_DATA_ALIGN, ONECW_FLAG_QPN2_PREPACKED, ONECW_FLAG_REPLICATED_OMITTED, ONECW_HEADER_BYTES,
    ONECW_MAGIC, ONECW_TENSOR_ALIGN, ONECW_VERSION, OnecwHeader, OnecwManifest, OnecwTensorMeta,
    align_up, fnv1a_64,
};

/// Default reserved header + JSON manifest prefix (`1 MiB`, 4096B aligned) so tensor payloads
/// stream directly to their final file offset in one pass with zero post-write data copy.
pub const ONECW_RESERVED_PREFIX: u64 = 1024 * 1024;
const WRITE_BUF_BYTES: usize = 8 * 1024 * 1024;
const ZERO_PAD_BUF: [u8; 4096] = [0u8; 4096];

/// RAII cleanup guard for `.1cw.tmp` staging files; unlinks on drop unless disarmed after rename.
pub(crate) struct TempFileGuard {
    path: PathBuf,
    armed: bool,
}

impl TempFileGuard {
    pub(crate) fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

pub(crate) fn temp_path_for(target: &Path) -> PathBuf {
    let mut os = target.as_os_str().to_os_string();
    os.push(".tmp");
    PathBuf::from(os)
}

/// Finalized summary for a single rank `.1cw` file.
#[derive(Debug, Clone)]
pub struct OnecwWriteStats {
    pub path: PathBuf,
    pub rank: u32,
    pub file_bytes: u64,
    pub data_bytes: u64,
    pub arena_bytes: u64,
    pub replicated_bytes: u64,
    pub tensor_count: usize,
}

/// Streaming single-pass `.1cw` v1 container writer matching `format.rs` and `loader.rs` bit-exact.
/// Writes atomically to `<target>.tmp` and renames into place only after full finalization.
pub struct OnecwWriter {
    path: PathBuf,
    writer: BufWriter<File>,
    // Declared AFTER `writer` so the file descriptor closes before Drop unlinks the temp file.
    tmp_guard: TempFileGuard,
    rank: u32,
    world_size: u32,
    tp_size: u32,
    pp_size: u32,
    model_arch: String,
    dedup_replicated: bool,
    qpn2_prepacked: bool,
    reserved_prefix: u64,
    arena_cursor: u64,
    file_cursor: u64,
    replicated_bytes: u64,
    file_data_offset_in_arena: u64,
    in_replicated_phase: bool,
    tensors: Vec<OnecwTensorMeta>,
}

impl OnecwWriter {
    /// Creates a new `.1cw` v1 file for `rank` and pre-positions the payload cursor at 1 MiB.
    #[allow(clippy::too_many_arguments)]
    pub fn create(
        path: impl Into<PathBuf>,
        rank: u32,
        world_size: u32,
        tp_size: u32,
        pp_size: u32,
        model_arch: impl Into<String>,
        dedup_replicated: bool,
        qpn2_prepacked: bool,
    ) -> Result<Self> {
        Self::create_with_prefix(
            path,
            rank,
            world_size,
            tp_size,
            pp_size,
            model_arch,
            dedup_replicated,
            qpn2_prepacked,
            ONECW_RESERVED_PREFIX,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn create_with_prefix(
        path: impl Into<PathBuf>,
        rank: u32,
        world_size: u32,
        tp_size: u32,
        pp_size: u32,
        model_arch: impl Into<String>,
        dedup_replicated: bool,
        qpn2_prepacked: bool,
        reserved_prefix: u64,
    ) -> Result<Self> {
        let path = path.into();
        if world_size == 0 || tp_size == 0 || pp_size == 0 {
            bail!(
                "invalid .1cw topology: world_size={world_size} tp_size={tp_size} pp_size={pp_size}"
            );
        }
        if rank >= world_size {
            bail!("invalid .1cw rank {rank} >= world_size {world_size}");
        }
        let prefix = align_up(reserved_prefix.max(ONECW_DATA_ALIGN), ONECW_DATA_ALIGN);
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let tmp_path = temp_path_for(&path);
        let mut file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&tmp_path)
            .with_context(|| {
                format!(
                    "failed to create staging .1cw file '{}'",
                    tmp_path.display()
                )
            })?;
        let tmp_guard = TempFileGuard::new(tmp_path);
        file.seek(SeekFrom::Start(prefix)).with_context(|| {
            format!(
                "failed to seek to reserved prefix in '{}'",
                tmp_guard.path().display()
            )
        })?;

        Ok(Self {
            path,
            writer: BufWriter::with_capacity(WRITE_BUF_BYTES, file),
            tmp_guard,
            rank,
            world_size,
            tp_size,
            pp_size,
            model_arch: model_arch.into(),
            dedup_replicated: dedup_replicated && world_size > 1,
            qpn2_prepacked,
            reserved_prefix: prefix,
            arena_cursor: 0,
            file_cursor: 0,
            replicated_bytes: 0,
            file_data_offset_in_arena: 0,
            in_replicated_phase: true,
            tensors: Vec::new(),
        })
    }

    /// Returns true if this writer omits replicated tensor payloads (`dedup_replicated && rank > 0`).
    #[inline]
    pub fn omits_replicated_bytes(&self) -> bool {
        self.dedup_replicated && self.rank > 0
    }

    #[inline]
    pub fn rank(&self) -> u32 {
        self.rank
    }

    #[inline]
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    /// Appends one tensor entry (256B aligned in arena & file).
    ///
    /// During the replicated phase (`replicated == true`), `data` may be `None` when
    /// `self.omits_replicated_bytes()` is true so ranks > 0 never touch replicated bytes on disk.
    #[allow(clippy::too_many_arguments)]
    pub fn add_tensor(
        &mut self,
        name: impl Into<String>,
        data: Option<&[u8]>,
        dtype: impl Into<String>,
        layout: impl Into<String>,
        shape: Vec<i64>,
        nbytes: u64,
        replicated: bool,
        global_scale: f32,
        compute_checksum: bool,
    ) -> Result<()> {
        let name = name.into();
        if replicated && !self.in_replicated_phase {
            bail!("replicated tensor '{name}' must be added before finish_replicated_phase()");
        }
        if !replicated && self.in_replicated_phase {
            self.finish_replicated_phase()?;
        }

        self.arena_cursor = align_up(self.arena_cursor, ONECW_TENSOR_ALIGN);
        let offset = self.arena_cursor;
        self.arena_cursor = self
            .arena_cursor
            .checked_add(nbytes)
            .ok_or_else(|| anyhow::anyhow!("arena byte offset overflow adding '{name}'"))?;

        let omit = replicated && self.omits_replicated_bytes();
        let mut fnv64 = 0u64;
        if !omit {
            let raw = data.ok_or_else(|| {
                anyhow::anyhow!(
                    "missing tensor payload bytes for '{name}' on rank {}",
                    self.rank
                )
            })?;
            if raw.len() as u64 != nbytes {
                bail!(
                    "byte length mismatch for '{name}': payload len {} != declared nbytes {nbytes}",
                    raw.len()
                );
            }
            if compute_checksum {
                fnv64 = fnv1a_64(raw);
            }
            let pad_target = align_up(self.file_cursor, ONECW_TENSOR_ALIGN);
            if pad_target > self.file_cursor {
                write_zeros(&mut self.writer, pad_target - self.file_cursor)?;
                self.file_cursor = pad_target;
            }
            let expected_rel = offset - self.file_data_offset_in_arena;
            if self.file_cursor != expected_rel {
                bail!(
                    "internal .1cw alignment mismatch for '{name}': file_cursor={} != arena_rel={expected_rel}",
                    self.file_cursor
                );
            }
            self.writer.write_all(raw)?;
            self.file_cursor += nbytes;
        }

        self.tensors.push(OnecwTensorMeta {
            name,
            offset,
            nbytes,
            dtype: dtype.into(),
            layout: layout.into(),
            shape,
            replicated,
            fnv64,
            global_scale,
        });
        Ok(())
    }

    /// Seals the contiguous replicated prefix `[0..replicated_bytes)`.
    pub fn finish_replicated_phase(&mut self) -> Result<()> {
        if !self.in_replicated_phase {
            return Ok(());
        }
        self.arena_cursor = align_up(self.arena_cursor, ONECW_TENSOR_ALIGN);
        self.replicated_bytes = self.arena_cursor;
        if self.omits_replicated_bytes() {
            if self.file_cursor != 0 {
                bail!(
                    "internal error: omitted rank {} wrote {} bytes during replicated phase",
                    self.rank,
                    self.file_cursor
                );
            }
            self.file_data_offset_in_arena = self.replicated_bytes;
        } else {
            if self.file_cursor < self.replicated_bytes {
                write_zeros(&mut self.writer, self.replicated_bytes - self.file_cursor)?;
                self.file_cursor = self.replicated_bytes;
            }
            self.file_data_offset_in_arena = 0;
        }
        self.in_replicated_phase = false;
        Ok(())
    }

    /// Finalizes padding, writes the FNV-1a-64 verified JSON manifest & 80-byte header, and flushes.
    pub fn finish(mut self) -> Result<OnecwWriteStats> {
        if self.in_replicated_phase {
            self.finish_replicated_phase()?;
        }
        self.arena_cursor = align_up(self.arena_cursor, ONECW_TENSOR_ALIGN);
        let expected_file_bytes = self.arena_cursor - self.file_data_offset_in_arena;
        if self.file_cursor < expected_file_bytes {
            write_zeros(&mut self.writer, expected_file_bytes - self.file_cursor)?;
            self.file_cursor = expected_file_bytes;
        }
        self.writer.flush()?;
        let mut file = self
            .writer
            .into_inner()
            .map_err(|e| anyhow::anyhow!("failed flushing .1cw writer: {}", e.error()))?;

        let mut flags = 0u32;
        if self.dedup_replicated {
            flags |= ONECW_FLAG_REPLICATED_OMITTED;
        }
        if self.qpn2_prepacked {
            flags |= ONECW_FLAG_QPN2_PREPACKED;
        }

        let manifest = OnecwManifest {
            format: "1cw_v1".to_string(),
            model_arch: self.model_arch,
            rank: self.rank,
            world_size: self.world_size,
            tp_size: self.tp_size,
            pp_size: self.pp_size,
            arena_bytes: self.arena_cursor,
            replicated_bytes: self.replicated_bytes,
            file_data_offset_in_arena: self.file_data_offset_in_arena,
            data_bytes: self.file_cursor,
            tensors: self.tensors,
        };
        let manifest_bytes =
            serde_json::to_vec(&manifest).context("failed to serialize .1cw JSON manifest")?;
        let manifest_fnv64 = fnv1a_64(&manifest_bytes);
        let manifest_offset = ONECW_HEADER_BYTES as u64;
        let manifest_end = manifest_offset + manifest_bytes.len() as u64;

        let final_data_offset = if manifest_end <= self.reserved_prefix {
            let hdr = build_header(
                manifest_offset,
                manifest_bytes.len() as u64,
                self.reserved_prefix,
                self.file_cursor,
                manifest_fnv64,
                self.rank,
                self.world_size,
                self.tp_size,
                self.pp_size,
                flags,
            );
            file.seek(SeekFrom::Start(0))?;
            file.write_all(&hdr.to_bytes())?;
            file.write_all(&manifest_bytes)?;
            let pad = self.reserved_prefix - manifest_end;
            if pad > 0 {
                write_zeros(&mut file, pad)?;
            }
            if self.file_cursor == 0 {
                // Ensure file size covers the reserved prefix even when payload is empty.
                file.set_len(self.reserved_prefix)?;
            }
            file.flush()?;
            let _ = file.sync_data();
            drop(file);
            fs::rename(self.tmp_guard.path(), &self.path).with_context(|| {
                format!(
                    "failed atomic rename '{}' -> '{}'",
                    self.tmp_guard.path().display(),
                    self.path.display()
                )
            })?;
            self.tmp_guard.disarm();
            self.reserved_prefix
        } else {
            // Rare fallback for huge manifests > reserved_prefix: rewrite cleanly with larger prefix.
            let expanded_offset = align_up(manifest_end, ONECW_DATA_ALIGN);
            let hdr = build_header(
                manifest_offset,
                manifest_bytes.len() as u64,
                expanded_offset,
                self.file_cursor,
                manifest_fnv64,
                self.rank,
                self.world_size,
                self.tp_size,
                self.pp_size,
                flags,
            );
            let rewrite_path = temp_path_for(&self.path.with_extension("1cw.rewrite"));
            let mut rewrite_guard = TempFileGuard::new(rewrite_path);
            {
                let mut dst = BufWriter::with_capacity(
                    WRITE_BUF_BYTES,
                    File::create(rewrite_guard.path()).with_context(|| {
                        format!(
                            "failed creating rewrite file '{}'",
                            rewrite_guard.path().display()
                        )
                    })?,
                );
                dst.write_all(&hdr.to_bytes())?;
                dst.write_all(&manifest_bytes)?;
                write_zeros(&mut dst, expanded_offset - manifest_end)?;
                file.seek(SeekFrom::Start(self.reserved_prefix))?;
                let mut reader = file.take(self.file_cursor);
                io::copy(&mut reader, &mut dst)?;
                dst.flush()?;
                let _ = dst.get_ref().sync_data();
            }
            // `reader` already took ownership of `file` and dropped it above.
            fs::rename(rewrite_guard.path(), &self.path).with_context(|| {
                format!(
                    "failed atomic rename '{}' -> '{}'",
                    rewrite_guard.path().display(),
                    self.path.display()
                )
            })?;
            rewrite_guard.disarm();
            // `self.tmp_guard` remains armed and removes the original `<target>.tmp` on return.
            expanded_offset
        };

        Ok(OnecwWriteStats {
            path: self.path,
            rank: self.rank,
            file_bytes: final_data_offset + self.file_cursor,
            data_bytes: self.file_cursor,
            arena_bytes: self.arena_cursor,
            replicated_bytes: self.replicated_bytes,
            tensor_count: manifest.tensors.len(),
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn build_header(
    manifest_offset: u64,
    manifest_bytes: u64,
    data_offset: u64,
    data_bytes: u64,
    manifest_fnv64: u64,
    rank: u32,
    world_size: u32,
    tp_size: u32,
    pp_size: u32,
    flags: u32,
) -> OnecwHeader {
    OnecwHeader {
        magic: ONECW_MAGIC,
        version: ONECW_VERSION,
        header_bytes: ONECW_HEADER_BYTES,
        manifest_offset,
        manifest_bytes,
        data_offset,
        data_bytes,
        manifest_fnv64,
        rank,
        world_size,
        tp_size,
        pp_size,
        flags,
        reserved: 0,
    }
}

fn write_zeros<W: Write>(w: &mut W, mut count: u64) -> io::Result<()> {
    while count > 0 {
        let chunk = (count as usize).min(ZERO_PAD_BUF.len());
        w.write_all(&ZERO_PAD_BUF[..chunk])?;
        count -= chunk as u64;
    }
    Ok(())
}

/// CPU-only `.1cw` v1 reader for verification, inspection, and pure-Rust tests (zero CUDA needed).
pub struct OnecwFile {
    path: PathBuf,
    file: File,
    header: OnecwHeader,
    manifest: OnecwManifest,
    by_name: HashMap<String, usize>,
}

impl OnecwFile {
    pub(crate) fn read_metadata(path: &Path) -> Result<(File, OnecwHeader, OnecwManifest)> {
        let (file, header) = OnecwHeader::open(path)?;
        let mut manifest_bytes = vec![0u8; usize::try_from(header.manifest_bytes)?];
        file.read_exact_at(&mut manifest_bytes, header.manifest_offset)?;
        let actual_fnv = fnv1a_64(&manifest_bytes);
        if header.manifest_fnv64 != 0 && actual_fnv != header.manifest_fnv64 {
            bail!(
                ".1cw manifest FNV-1a mismatch in '{}': expected {:#018x}, got {:#018x}",
                path.display(),
                header.manifest_fnv64,
                actual_fnv
            );
        }

        let manifest: OnecwManifest = serde_json::from_slice(&manifest_bytes)
            .with_context(|| format!("failed to parse JSON manifest in '{}'", path.display()))?;
        if manifest
            .file_data_offset_in_arena
            .checked_add(header.data_bytes)
            .is_none_or(|end| end > manifest.arena_bytes)
            || manifest.replicated_bytes > manifest.arena_bytes
        {
            bail!("invalid weight arena layout in {}", path.display());
        }
        for tm in &manifest.tensors {
            if tm.offset % ONECW_TENSOR_ALIGN != 0
                || tm
                    .offset
                    .checked_add(tm.nbytes)
                    .is_none_or(|end| end > manifest.arena_bytes)
            {
                bail!(
                    "invalid tensor range or alignment for '{}' in {}",
                    tm.name,
                    path.display()
                );
            }
        }
        Ok((file, header, manifest))
    }

    pub fn open(path: &Path) -> Result<Self> {
        let (file, header, manifest) = Self::read_metadata(path)?;
        let by_name = manifest
            .tensors
            .iter()
            .enumerate()
            .map(|(idx, tm)| (tm.name.clone(), idx))
            .collect();

        Ok(Self {
            path: path.to_path_buf(),
            file,
            header,
            manifest,
            by_name,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn header(&self) -> &OnecwHeader {
        &self.header
    }

    pub fn manifest(&self) -> &OnecwManifest {
        &self.manifest
    }

    pub fn tensor(&self, name: &str) -> Option<&OnecwTensorMeta> {
        self.by_name.get(name).map(|&i| &self.manifest.tensors[i])
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.by_name.contains_key(name)
    }

    pub fn tensor_names(&self) -> Vec<&str> {
        self.manifest
            .tensors
            .iter()
            .map(|t| t.name.as_str())
            .collect()
    }

    /// Reads raw bytes for `name`, returning `Ok(None)` if this tensor was omitted on `rank > 0`
    /// because it lives inside the replicated prefix broadcast from rank 0.
    pub fn read_tensor_bytes(&self, name: &str) -> Result<Option<Vec<u8>>> {
        let tm = self.tensor(name).ok_or_else(|| {
            anyhow::anyhow!("tensor '{name}' not found in '{}'", self.path.display())
        })?;
        if tm.offset < self.manifest.file_data_offset_in_arena {
            return Ok(None);
        }
        let rel = tm.offset - self.manifest.file_data_offset_in_arena;
        if rel + tm.nbytes > self.header.data_bytes {
            bail!(
                "tensor '{name}' payload [{}..{}) exceeds file data_bytes {}",
                rel,
                rel + tm.nbytes,
                self.header.data_bytes
            );
        }
        let mut buf = vec![0u8; usize::try_from(tm.nbytes)?];
        if !buf.is_empty() {
            self.file
                .read_exact_at(&mut buf, self.header.data_offset + rel)?;
        }
        if tm.fnv64 != 0 {
            let actual = fnv1a_64(&buf);
            if actual != tm.fnv64 {
                bail!(
                    "tensor '{name}' FNV-1a mismatch: expected {:#018x}, got {:#018x}",
                    tm.fnv64,
                    actual
                );
            }
        }
        Ok(Some(buf))
    }
}

#[cfg(test)]
#[path = "onecw_writer_tests.rs"]
mod tests;
