// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Pure-Rust bounded-FD Safetensors reader supporting F8_E8M0, FP8, BF16, FP16, FP32, and INT dtypes.

use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use serde_json::Value;

const MAX_ST_HEADER_BYTES: u64 = 128 * 1024 * 1024;
const MAX_OPEN_SHARDS: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RawStDtype {
    F16,
    Bf16,
    F32,
    F64,
    Fp8E4m3,
    Fp8E5m2,
    Fp8E8m0,
    Bool,
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
}

impl RawStDtype {
    pub(crate) fn from_st_str(s: &str) -> Result<Self> {
        match s {
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::Bf16),
            "F32" => Ok(Self::F32),
            "F64" => Ok(Self::F64),
            "F8_E4M3" => Ok(Self::Fp8E4m3),
            "F8_E5M2" => Ok(Self::Fp8E5m2),
            "F8_E8M0" => Ok(Self::Fp8E8m0),
            "BOOL" => Ok(Self::Bool),
            "U8" => Ok(Self::U8),
            "I8" => Ok(Self::I8),
            "U16" => Ok(Self::U16),
            "I16" => Ok(Self::I16),
            "U32" => Ok(Self::U32),
            "I32" => Ok(Self::I32),
            "U64" => Ok(Self::U64),
            "I64" => Ok(Self::I64),
            other => bail!("unsupported safetensors dtype '{other}'"),
        }
    }

    pub(crate) const fn elem_bytes(self) -> usize {
        match self {
            Self::Fp8E4m3 | Self::Fp8E5m2 | Self::Fp8E8m0 | Self::Bool | Self::U8 | Self::I8 => 1,
            Self::F16 | Self::Bf16 | Self::U16 | Self::I16 => 2,
            Self::F32 | Self::U32 | Self::I32 => 4,
            Self::F64 | Self::U64 | Self::I64 => 8,
        }
    }

    pub(crate) const fn onecw_name(self) -> &'static str {
        match self {
            Self::F16 => "fp16",
            Self::Bf16 => "bf16",
            Self::F32 => "fp32",
            Self::Fp8E4m3 => "fp8_e4m3",
            Self::Fp8E5m2 => "fp8_e5m2",
            Self::Fp8E8m0 | Self::U8 | Self::Bool => "uint8",
            Self::I8 => "int8",
            Self::I32 | Self::U32 => "int32",
            Self::I64 | Self::U64 => "int64",
            Self::U16 | Self::I16 | Self::F64 => "uint8",
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct RawStMeta {
    pub(crate) dtype: RawStDtype,
    pub(crate) shape: Vec<usize>,
    pub(crate) byte_len: usize,
}

struct RawStEntry {
    meta: RawStMeta,
    shard_idx: usize,
    file_offset: u64,
}

#[derive(Deserialize)]
struct IndexJson {
    weight_map: HashMap<String, String>,
}

/// Safe, thread-safe, bounded-FD Safetensors reader supporting `F8_E8M0` and huge sharded checkpoints.
pub(crate) struct RawSafetensorsStore {
    shard_paths: Vec<PathBuf>,
    entries: HashMap<String, RawStEntry>,
    keys: Vec<String>,
    fd_cache: Mutex<Vec<(usize, Arc<File>)>>,
}

impl RawSafetensorsStore {
    pub(crate) fn open(path: &Path) -> Result<Self> {
        if !path.exists() {
            bail!("safetensors path '{}' does not exist", path.display());
        }
        let shard_paths = if path.is_file() {
            let low = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default()
                .to_ascii_lowercase();
            if low.ends_with(".safetensors.index.json") {
                resolve_index_shards(path)?
            } else if low.ends_with(".safetensors") {
                vec![path.to_path_buf()]
            } else {
                bail!(
                    "expected .safetensors or index json, got '{}'",
                    path.display()
                );
            }
        } else {
            let def_idx = path.join("model.safetensors.index.json");
            if def_idx.is_file() {
                resolve_index_shards(&def_idx)?
            } else {
                let mut indices = Vec::new();
                let mut shards = Vec::new();
                for ent in std::fs::read_dir(path)
                    .with_context(|| format!("failed to list '{}'", path.display()))?
                {
                    let p = ent?.path();
                    if !p.is_file() {
                        continue;
                    }
                    let low = p
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or_default()
                        .to_ascii_lowercase();
                    if low.ends_with(".safetensors.index.json") {
                        indices.push(p);
                    } else if low.ends_with(".safetensors") {
                        shards.push(p);
                    }
                }
                indices.sort();
                if let Some(idx) = indices.first() {
                    resolve_index_shards(idx)?
                } else {
                    shards.sort();
                    if shards.is_empty() {
                        bail!("no .safetensors files found in '{}'", path.display());
                    }
                    shards
                }
            }
        };

        let mut entries = HashMap::new();
        for (shard_idx, sp) in shard_paths.iter().enumerate() {
            let file = File::open(sp)
                .with_context(|| format!("failed to open shard '{}'", sp.display()))?;
            let flen = file.metadata()?.len();
            parse_header(&file, flen, sp, shard_idx, &mut entries)?;
        }
        let mut keys: Vec<String> = entries.keys().cloned().collect();
        keys.sort();
        Ok(Self {
            shard_paths,
            entries,
            keys,
            fd_cache: Mutex::new(Vec::with_capacity(MAX_OPEN_SHARDS)),
        })
    }

    fn shard_file(&self, shard_idx: usize) -> Result<Arc<File>> {
        {
            let mut guard = self
                .fd_cache
                .lock()
                .map_err(|_| anyhow::anyhow!("fd_cache mutex poisoned"))?;
            if let Some(pos) = guard.iter().position(|(idx, _)| *idx == shard_idx) {
                let item = guard.remove(pos);
                let f = Arc::clone(&item.1);
                guard.push(item);
                return Ok(f);
            }
        }
        // Perform `File::open` outside the mutex so parallel packer threads never serialize on I/O.
        let sp = &self.shard_paths[shard_idx];
        let opened = Arc::new(
            File::open(sp).with_context(|| format!("failed to open shard '{}'", sp.display()))?,
        );
        let mut guard = self
            .fd_cache
            .lock()
            .map_err(|_| anyhow::anyhow!("fd_cache mutex poisoned"))?;
        if let Some(pos) = guard.iter().position(|(idx, _)| *idx == shard_idx) {
            let item = guard.remove(pos);
            let f = Arc::clone(&item.1);
            guard.push(item);
            return Ok(f);
        }
        if guard.len() >= MAX_OPEN_SHARDS {
            guard.remove(0);
        }
        guard.push((shard_idx, Arc::clone(&opened)));
        Ok(opened)
    }

    pub(crate) fn release_shard(&self, key: &str) {
        if let Some(e) = self.entries.get(key)
            && let Ok(mut guard) = self.fd_cache.lock()
        {
            guard.retain(|(idx, _)| *idx != e.shard_idx);
        }
    }

    pub(crate) fn has(&self, key: &str) -> bool {
        self.entries.contains_key(key)
    }

    pub(crate) fn meta(&self, key: &str) -> Option<&RawStMeta> {
        self.entries.get(key).map(|e| &e.meta)
    }

    pub(crate) fn keys(&self) -> &[String] {
        &self.keys
    }

    pub(crate) fn resolve_key(&self, candidates: &[&str]) -> Option<String> {
        candidates
            .iter()
            .find(|&&k| self.entries.contains_key(k))
            .map(|&k| k.to_string())
    }

    pub(crate) fn read_tensor(&self, key: &str) -> Result<Vec<u8>> {
        let e = self
            .entries
            .get(key)
            .ok_or_else(|| anyhow::anyhow!("tensor '{key}' not found in safetensors"))?;
        let file = self.shard_file(e.shard_idx)?;
        let mut buf = vec![0u8; e.meta.byte_len];
        if !buf.is_empty() {
            file.read_exact_at(&mut buf, e.file_offset)
                .with_context(|| format!("pread failed for '{key}'"))?;
        }
        Ok(buf)
    }

    pub(crate) fn read_row_slice(
        &self,
        key: &str,
        row_start: usize,
        row_count: usize,
    ) -> Result<Vec<u8>> {
        let e = self
            .entries
            .get(key)
            .ok_or_else(|| anyhow::anyhow!("tensor '{key}' not found in safetensors"))?;
        let total_rows = *e
            .meta
            .shape
            .first()
            .ok_or_else(|| anyhow::anyhow!("cannot row-slice scalar tensor '{key}'"))?;
        if row_start.saturating_add(row_count) > total_rows {
            bail!(
                "row slice [{row_start}..+{row_count}] out of bounds for '{key}' (rows={total_rows})"
            );
        }
        let tail_elems: usize = e.meta.shape[1..].iter().copied().product();
        let row_bytes = tail_elems * e.meta.dtype.elem_bytes();
        let mut buf = vec![0u8; row_count * row_bytes];
        if !buf.is_empty() {
            let file = self.shard_file(e.shard_idx)?;
            let off = e.file_offset + (row_start * row_bytes) as u64;
            file.read_exact_at(&mut buf, off)
                .with_context(|| format!("row pread failed for '{key}'"))?;
        }
        Ok(buf)
    }
}

fn resolve_index_shards(index_path: &Path) -> Result<Vec<PathBuf>> {
    let base_dir = index_path.parent().unwrap_or_else(|| Path::new("."));
    let raw = std::fs::read_to_string(index_path)
        .with_context(|| format!("failed to read '{}'", index_path.display()))?;
    let idx: IndexJson = serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse '{}'", index_path.display()))?;
    let unique: BTreeSet<String> = idx.weight_map.values().cloned().collect();
    if unique.is_empty() {
        bail!("empty weight_map in '{}'", index_path.display());
    }
    Ok(unique.into_iter().map(|rel| base_dir.join(rel)).collect())
}

fn parse_header(
    file: &File,
    file_len: u64,
    path: &Path,
    shard_idx: usize,
    entries: &mut HashMap<String, RawStEntry>,
) -> Result<()> {
    if file_len < 8 {
        bail!("truncated safetensors '{}'", path.display());
    }
    let mut len_buf = [0u8; 8];
    file.read_exact_at(&mut len_buf, 0)?;
    let hdr_len = u64::from_le_bytes(len_buf);
    if hdr_len == 0 || hdr_len > MAX_ST_HEADER_BYTES {
        bail!(
            "invalid safetensors header_len {hdr_len} in '{}'",
            path.display()
        );
    }
    let data_base = 8u64 + hdr_len;
    if data_base > file_len {
        bail!(
            "safetensors header exceeds file length in '{}'",
            path.display()
        );
    }
    let mut hdr_bytes = vec![0u8; hdr_len as usize];
    file.read_exact_at(&mut hdr_bytes, 8)?;
    let root: Value = serde_json::from_slice(&hdr_bytes)
        .with_context(|| format!("invalid JSON header in '{}'", path.display()))?;
    let obj = root
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("safetensors header is not a JSON object"))?;

    for (name, val) in obj {
        if name == "__metadata__" {
            continue;
        }
        let t = val
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("tensor '{name}' entry is not an object"))?;
        let dtype_str = t
            .get("dtype")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("missing dtype for '{name}'"))?;
        let dtype = RawStDtype::from_st_str(dtype_str)?;
        let shape_arr = t
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| anyhow::anyhow!("missing shape for '{name}'"))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for d in shape_arr {
            shape.push(usize::try_from(d.as_u64().ok_or_else(|| {
                anyhow::anyhow!("invalid shape dim in '{name}'")
            })?)?);
        }
        let offs = t
            .get("data_offsets")
            .and_then(Value::as_array)
            .filter(|a| a.len() == 2)
            .ok_or_else(|| anyhow::anyhow!("invalid data_offsets for '{name}'"))?;
        let start = offs[0]
            .as_u64()
            .ok_or_else(|| anyhow::anyhow!("bad start offset"))?;
        let end = offs[1]
            .as_u64()
            .ok_or_else(|| anyhow::anyhow!("bad end offset"))?;
        let end_abs = data_base
            .checked_add(end)
            .ok_or_else(|| anyhow::anyhow!("tensor '{name}' end offset overflow"))?;
        if start > end || end_abs > file_len {
            bail!("tensor '{name}' offsets [{start}, {end}] out of bounds");
        }
        let file_offset = data_base
            .checked_add(start)
            .ok_or_else(|| anyhow::anyhow!("tensor '{name}' start offset overflow"))?;
        let byte_len = usize::try_from(end - start)?;
        let elem_count = shape.iter().copied().try_fold(1usize, |acc, d| {
            acc.checked_mul(d)
                .ok_or_else(|| anyhow::anyhow!("tensor '{name}' shape overflow: {shape:?}"))
        })?;
        let expected = elem_count
            .checked_mul(dtype.elem_bytes())
            .ok_or_else(|| anyhow::anyhow!("tensor '{name}' byte size overflow: {shape:?}"))?;
        if byte_len != expected {
            bail!("tensor '{name}' byte_len {byte_len} != expected {expected}");
        }
        entries.insert(
            name.clone(),
            RawStEntry {
                meta: RawStMeta {
                    dtype,
                    shape,
                    byte_len,
                },
                shard_idx,
                file_offset,
            },
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    fn write_raw_header(tag: &str, hdr_json: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "onecat_st_ovf_{tag}_{}_{}.safetensors",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let hb = hdr_json.as_bytes();
        let mut f = File::create(&p).unwrap();
        f.write_all(&(hb.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hb).unwrap();
        p
    }

    #[test]
    fn parse_header_rejects_offset_and_shape_overflow() {
        let p_off = write_raw_header(
            "off",
            &format!(
                r#"{{"bad":{{"dtype":"U8","shape":[1],"data_offsets":[0,{}]}}}}"#,
                u64::MAX
            ),
        );
        let err_off = RawSafetensorsStore::open(&p_off).err().unwrap().to_string();
        let _ = fs::remove_file(&p_off);
        assert!(
            err_off.contains("overflow") || err_off.contains("out of bounds"),
            "unexpected offset error: {err_off}"
        );

        let p_sh = write_raw_header(
            "shape",
            &format!(
                r#"{{"bad":{{"dtype":"F16","shape":[{},2],"data_offsets":[0,0]}}}}"#,
                usize::MAX
            ),
        );
        let err_sh = RawSafetensorsStore::open(&p_sh).err().unwrap().to_string();
        let _ = fs::remove_file(&p_sh);
        assert!(
            err_sh.contains("overflow"),
            "unexpected shape overflow error: {err_sh}"
        );
    }
}
