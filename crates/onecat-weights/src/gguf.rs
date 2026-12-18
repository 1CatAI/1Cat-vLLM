// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Native Rust GGUF v2 & v3 binary parser (single-file & multi-shard
// `*-00001-of-0000N.gguf`), `WeightSource` streaming implementation, and re-exports of
// typed metadata + bit-exact CPU dequantizers.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

use crate::format::align_up;
pub use crate::gguf_dequant::{
    bf16_to_f16, bf16_to_f32, dequant_iq1_m_to_f16, dequant_iq2_s_to_f16, dequant_iq2_xs_to_f16,
    dequant_iq2_xxs_to_f16, dequant_iq3_s_to_f16, dequant_iq3_xxs_to_f16, dequant_iq4_nl_to_f16,
    dequant_iq4_xs_to_f16, dequant_q2_k_to_f16, dequant_q3_k_to_f16, dequant_q4_0_to_f16,
    dequant_q4_k_to_f16, dequant_q5_k_to_f16, dequant_q6_k_to_f16, dequant_q8_0_to_f16,
    dequant_to_f16, f16_to_f32, f32_to_f16,
};
pub use crate::gguf_meta::{GgufMetadata, GgufValue};
use crate::slice_io::{pread_col_slice, pread_row_slice};
use crate::source::{SourceDtype, SourceFormat, SourceTensorMeta, WeightSource};

const GGUF_MAGIC: [u8; 4] = *b"GGUF";
const MAX_GGUF_STRING_BYTES: u64 = 64 * 1024 * 1024;
const MAX_GGUF_ARRAY_DEPTH: usize = 8;

struct GgufTensorEntry {
    meta: SourceTensorMeta,
    shard_idx: usize,
    file_offset: u64,
}

/// Thread-safe, `pread`-backed GGUF v2/v3 weight reader (supports single-file and multi-shard
/// `*-00001-of-0000N.gguf` checkpoints opened by directory or any shard path).
///
/// Tensor shapes exposed through [`WeightSource`] are normalized to standard row-major
/// `[outer, ..., inner]` order (reversed from GGUF's innermost-first `ne[0..n_dims]`).
pub struct GgufSource {
    files: Vec<File>,
    shard_paths: Vec<PathBuf>,
    version: u32,
    metadata: GgufMetadata,
    tensor_data_offset: u64,
    entries: HashMap<String, GgufTensorEntry>,
    tensor_order: Vec<String>,
}

impl GgufSource {
    /// Opens a single `.gguf` file, a multi-shard `*-00001-of-0000N.gguf` shard (auto-discovering
    /// all sibling shards `00001..=0000N`), or a directory containing a single `.gguf` file or
    /// complete multi-shard GGUF set.
    pub fn open(path: &Path) -> Result<Self> {
        let shard_paths = resolve_gguf_paths(path)?;
        let mut files = Vec::with_capacity(shard_paths.len());
        let mut meta_map: HashMap<String, GgufValue> = HashMap::new();
        let mut entries: HashMap<String, GgufTensorEntry> = HashMap::new();
        let mut tensor_order: Vec<String> = Vec::new();
        let mut version = 0u32;
        let mut first_data_offset = 0u64;

        for (shard_idx, shard_path) in shard_paths.iter().enumerate() {
            let file = File::open(shard_path)
                .with_context(|| format!("failed to open GGUF file '{}'", shard_path.display()))?;
            let file_len = file.metadata()?.len();
            let mut r = CountingReader::new(file, file_len);

            let mut magic = [0u8; 4];
            r.read_exact(&mut magic)?;
            if magic != GGUF_MAGIC {
                bail!(
                    "invalid GGUF magic {:?} in '{}'",
                    magic,
                    shard_path.display()
                );
            }
            let shard_ver = r.read_u32()?;
            if shard_ver != 2 && shard_ver != 3 {
                bail!(
                    "unsupported GGUF version {shard_ver} in '{}' (expected 2 or 3)",
                    shard_path.display()
                );
            }
            if shard_idx == 0 {
                version = shard_ver;
            }
            let tensor_count = r.read_u64()?;
            let kv_count = r.read_u64()?;

            let mut shard_kv =
                HashMap::with_capacity(usize::try_from(kv_count).unwrap_or(0).min(4096));
            for _ in 0..kv_count {
                let key = r.read_string()?;
                let vtype = r.read_u32()?;
                let val = r.read_value(vtype, 0)?;
                shard_kv.insert(key, val);
            }
            let shard_alignment = shard_kv
                .get("general.alignment")
                .and_then(GgufValue::as_u64)
                .filter(|&a| a >= 1 && a.is_power_of_two())
                .unwrap_or(32);
            if shard_idx == 0 {
                meta_map = shard_kv;
            } else {
                for (k, v) in shard_kv {
                    if !k.starts_with("split.") {
                        meta_map.entry(k).or_insert(v);
                    }
                }
            }

            struct RawInfo {
                name: String,
                shape: Vec<usize>,
                dtype: SourceDtype,
                byte_len: usize,
                rel_offset: u64,
            }
            let t_cap = usize::try_from(tensor_count).unwrap_or(0).min(16384);
            let mut raw_infos = Vec::with_capacity(t_cap);
            for _ in 0..tensor_count {
                let name = r.read_string()?;
                let n_dims = r.read_u32()?;
                if n_dims > 8 {
                    bail!("GGUF tensor '{name}' has invalid n_dims {n_dims} (> 8)");
                }
                let mut shape = Vec::with_capacity(n_dims as usize);
                for _ in 0..n_dims {
                    shape.push(usize::try_from(r.read_u64()?)?);
                }
                shape.reverse(); // GGML ne[0..n_dims] -> row-major [outer..inner]
                let dtype = ggml_type_to_source_dtype(r.read_u32()?, &name)?;
                let rel_offset = r.read_u64()?;
                let byte_len = dtype.tensor_bytes(&shape)?;
                raw_infos.push(RawInfo {
                    name,
                    shape,
                    dtype,
                    byte_len,
                    rel_offset,
                });
            }

            let tensor_data_offset = align_up(r.pos, shard_alignment);
            if tensor_data_offset > file_len {
                bail!(
                    "GGUF tensor_data_offset {tensor_data_offset} exceeds file size {file_len} in '{}'",
                    shard_path.display()
                );
            }
            if shard_idx == 0 {
                first_data_offset = tensor_data_offset;
            }

            for info in raw_infos {
                let abs_off = tensor_data_offset
                    .checked_add(info.rel_offset)
                    .ok_or_else(|| {
                        anyhow::anyhow!("offset overflow for GGUF tensor '{}'", info.name)
                    })?;
                let abs_end = abs_off.checked_add(info.byte_len as u64).ok_or_else(|| {
                    anyhow::anyhow!("end overflow for GGUF tensor '{}'", info.name)
                })?;
                if abs_end > file_len {
                    bail!(
                        "GGUF tensor '{}' range [{abs_off}..{abs_end}) exceeds file size {file_len} in '{}'",
                        info.name,
                        shard_path.display()
                    );
                }
                if entries.contains_key(&info.name) {
                    bail!(
                        "duplicate GGUF tensor '{}' across shard '{}'",
                        info.name,
                        shard_path.display()
                    );
                }
                tensor_order.push(info.name.clone());
                entries.insert(
                    info.name.clone(),
                    GgufTensorEntry {
                        meta: SourceTensorMeta {
                            name: info.name,
                            dtype: info.dtype,
                            shape: info.shape,
                            byte_len: info.byte_len,
                        },
                        shard_idx,
                        file_offset: abs_off,
                    },
                );
            }
            files.push(r.into_file());
        }

        Ok(Self {
            files,
            shard_paths,
            version,
            metadata: GgufMetadata::from_map(meta_map),
            tensor_data_offset: first_data_offset,
            entries,
            tensor_order,
        })
    }

    pub fn version(&self) -> u32 {
        self.version
    }

    pub fn metadata(&self) -> &GgufMetadata {
        &self.metadata
    }

    pub fn tensor_data_offset(&self) -> u64 {
        self.tensor_data_offset
    }

    /// Returns the shard file holding tensor `name` and the absolute byte offset of its data
    /// in that file (for readers that `pread` a tensor in place).
    pub fn tensor_file_offset(&self, name: &str) -> Option<(&Path, u64)> {
        self.entries
            .get(name)
            .map(|e| (self.shard_paths[e.shard_idx].as_path(), e.file_offset))
    }

    /// Returns the primary (shard-0) GGUF file path.
    pub fn path(&self) -> &Path {
        &self.shard_paths[0]
    }

    /// Returns the number of GGUF shards opened (`1` for single-file GGUFs, `N` for multi-shard).
    pub fn shard_count(&self) -> usize {
        self.files.len()
    }

    /// Returns all opened shard file paths in logical shard order `0..N`.
    pub fn shard_paths(&self) -> &[PathBuf] {
        &self.shard_paths
    }

    /// Reads a tensor and dequantizes/converts it on CPU into IEEE 754 FP16 (`u16` bits).
    pub fn read_tensor_f16(&self, name: &str) -> Result<Vec<u16>> {
        let meta = self
            .meta(name)
            .ok_or_else(|| anyhow::anyhow!("tensor '{name}' not found in GGUF source"))?;
        let raw = self.read_tensor_vec(name)?;
        let mut out = vec![0u16; meta.num_elements()];
        dequant_to_f16(meta.dtype, &raw, &mut out)?;
        Ok(out)
    }

    /// Reads row slice `[row_start..row_start + row_count)` of expert `expert_idx` from a 3D
    /// stacked MoE tensor `[num_experts, rows, cols]` directly via `pread`.
    pub fn read_expert_row_slice(
        &self,
        name: &str,
        expert_idx: usize,
        row_start: usize,
        row_count: usize,
    ) -> Result<Vec<u8>> {
        let e = self
            .entries
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("tensor '{name}' not found"))?;
        if e.meta.shape.len() != 3 {
            bail!(
                "expected 3D expert tensor for '{name}', got {:?}",
                e.meta.shape
            );
        }
        let (num_experts, rows, cols) = (e.meta.shape[0], e.meta.shape[1], e.meta.shape[2]);
        if expert_idx >= num_experts {
            bail!("expert_idx {expert_idx} out of bounds for '{name}' (E={num_experts})");
        }
        let expert_bytes = e.meta.dtype.tensor_bytes(&[rows, cols])?;
        let exp_off = e
            .file_offset
            .checked_add((expert_idx as u64) * (expert_bytes as u64))
            .ok_or_else(|| anyhow::anyhow!("expert offset overflow for '{name}'"))?;
        let slice_meta = SourceTensorMeta {
            name: e.meta.name.clone(),
            dtype: e.meta.dtype,
            shape: vec![rows, cols],
            byte_len: expert_bytes,
        };
        pread_row_slice(
            &self.files[e.shard_idx],
            exp_off,
            &slice_meta,
            row_start,
            row_count,
        )
    }

    /// Reads column slice `[col_start..col_start + col_count)` of expert `expert_idx` from a 3D
    /// stacked MoE tensor `[num_experts, rows, cols]` directly via `pread`.
    pub fn read_expert_col_slice(
        &self,
        name: &str,
        expert_idx: usize,
        col_start: usize,
        col_count: usize,
    ) -> Result<Vec<u8>> {
        let e = self
            .entries
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("tensor '{name}' not found"))?;
        if e.meta.shape.len() != 3 {
            bail!(
                "expected 3D expert tensor for '{name}', got {:?}",
                e.meta.shape
            );
        }
        let (num_experts, rows, cols) = (e.meta.shape[0], e.meta.shape[1], e.meta.shape[2]);
        if expert_idx >= num_experts {
            bail!("expert_idx {expert_idx} out of bounds for '{name}' (E={num_experts})");
        }
        let expert_bytes = e.meta.dtype.tensor_bytes(&[rows, cols])?;
        let exp_off = e
            .file_offset
            .checked_add((expert_idx as u64) * (expert_bytes as u64))
            .ok_or_else(|| anyhow::anyhow!("expert offset overflow for '{name}'"))?;
        let slice_meta = SourceTensorMeta {
            name: e.meta.name.clone(),
            dtype: e.meta.dtype,
            shape: vec![rows, cols],
            byte_len: expert_bytes,
        };
        pread_col_slice(
            &self.files[e.shard_idx],
            exp_off,
            &slice_meta,
            col_start,
            col_count,
        )
    }
}

impl WeightSource for GgufSource {
    fn format(&self) -> SourceFormat {
        SourceFormat::Gguf
    }

    fn tensor_names(&self) -> Vec<&str> {
        self.tensor_order.iter().map(String::as_str).collect()
    }

    fn meta(&self, name: &str) -> Option<&SourceTensorMeta> {
        self.entries.get(name).map(|e| &e.meta)
    }

    fn read_tensor_bytes(&self, name: &str, dst: &mut [u8]) -> Result<()> {
        let e = self
            .entries
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("tensor '{name}' not found"))?;
        if dst.len() != e.meta.byte_len {
            bail!(
                "tensor '{name}' buffer len {} != expected {}",
                dst.len(),
                e.meta.byte_len
            );
        }
        if dst.is_empty() {
            return Ok(());
        }
        self.files[e.shard_idx]
            .read_exact_at(dst, e.file_offset)
            .with_context(|| format!("pread failed for GGUF tensor '{name}'"))
    }

    fn read_row_slice(&self, name: &str, row_start: usize, row_count: usize) -> Result<Vec<u8>> {
        let e = self
            .entries
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("tensor '{name}' not found"))?;
        pread_row_slice(
            &self.files[e.shard_idx],
            e.file_offset,
            &e.meta,
            row_start,
            row_count,
        )
    }

    fn read_col_slice(&self, name: &str, col_start: usize, col_count: usize) -> Result<Vec<u8>> {
        let e = self
            .entries
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("tensor '{name}' not found"))?;
        pread_col_slice(
            &self.files[e.shard_idx],
            e.file_offset,
            &e.meta,
            col_start,
            col_count,
        )
    }
}

/// Parses llama.cpp multi-shard filenames like `Qwen3.8-27B-IQ3_S-00001-of-00002.gguf`.
/// Returns `(stem_prefix, 1_based_shard_idx, total_shards, digit_width)`.
pub(crate) fn parse_gguf_shard_name(file_name: &str) -> Option<(String, usize, usize, usize)> {
    let dot = file_name.rfind('.')?;
    if !file_name[dot + 1..].eq_ignore_ascii_case("gguf") {
        return None;
    }
    let stem = &file_name[..dot];
    let of_pos = stem.rfind("-of-")?;
    let total_str = &stem[of_pos + 4..];
    if total_str.is_empty() || !total_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let before_of = &stem[..of_pos];
    let dash_pos = before_of.rfind('-')?;
    let idx_str = &before_of[dash_pos + 1..];
    if idx_str.is_empty() || !idx_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let idx: usize = idx_str.parse().ok()?;
    let total: usize = total_str.parse().ok()?;
    if total < 2 || idx == 0 || idx > total {
        return None;
    }
    Some((
        before_of[..dash_pos].to_string(),
        idx,
        total,
        total_str.len(),
    ))
}

fn collect_shard_set(dir: &Path, prefix: &str, total: usize, width: usize) -> Result<Vec<PathBuf>> {
    let mut indexed: Vec<(usize, PathBuf)> = Vec::with_capacity(total);
    for entry in
        std::fs::read_dir(dir).with_context(|| format!("failed to scan '{}'", dir.display()))?
    {
        let p = entry?.path();
        if !p.is_file() {
            continue;
        }
        let Some(fname) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if let Some((sp, idx, tot, _)) = parse_gguf_shard_name(fname)
            && sp == prefix
            && tot == total
        {
            indexed.push((idx, p));
        }
    }
    indexed.sort_by_key(|(idx, _)| *idx);
    if indexed.len() != total {
        bail!(
            "incomplete multi-shard GGUF set '{prefix}' in '{}': found {} of {total} shards",
            dir.display(),
            indexed.len()
        );
    }
    for (i, (idx, _)) in indexed.iter().enumerate() {
        let expected = i + 1;
        if *idx != expected {
            bail!(
                "incomplete multi-shard GGUF set '{prefix}' in '{}': missing shard {expected:0width$}-of-{total:0width$}",
                dir.display()
            );
        }
    }
    Ok(indexed.into_iter().map(|(_, p)| p).collect())
}

fn resolve_gguf_paths(path: &Path) -> Result<Vec<PathBuf>> {
    if path.is_file() {
        if let Some(fname) = path.file_name().and_then(|s| s.to_str())
            && let Some((prefix, _idx, total, width)) = parse_gguf_shard_name(fname)
        {
            let dir = path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            return collect_shard_set(dir, &prefix, total, width);
        }
        return Ok(vec![path.to_path_buf()]);
    }
    if path.is_dir() {
        let mut found = Vec::new();
        for entry in std::fs::read_dir(path)
            .with_context(|| format!("failed to scan '{}'", path.display()))?
        {
            let p = entry?.path();
            if p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
            {
                found.push(p);
            }
        }
        found.sort();
        match found.len() {
            0 => bail!("no .gguf file found in directory '{}'", path.display()),
            1 => return Ok(found),
            n => {
                // Check if all `.gguf` files in the directory form a single complete shard set.
                let mut parsed: Vec<(String, usize, usize, PathBuf)> = Vec::with_capacity(n);
                for p in &found {
                    if let Some(fname) = p.file_name().and_then(|s| s.to_str())
                        && let Some((prefix, idx, total, _)) = parse_gguf_shard_name(fname)
                    {
                        parsed.push((prefix, idx, total, p.clone()));
                    } else {
                        parsed.clear();
                        break;
                    }
                }
                if parsed.len() == n {
                    let first_prefix = parsed[0].0.clone();
                    let first_total = parsed[0].2;
                    let same_set = first_total == n
                        && parsed
                            .iter()
                            .all(|(pr, _, tot, _)| *pr == first_prefix && *tot == first_total);
                    if same_set {
                        parsed.sort_by_key(|(_, idx, _, _)| *idx);
                        if parsed
                            .iter()
                            .enumerate()
                            .all(|(i, (_, idx, _, _))| *idx == i + 1)
                        {
                            return Ok(parsed.into_iter().map(|(_, _, _, p)| p).collect());
                        }
                    }
                }
                bail!(
                    "found {n} .gguf files in '{}'; pass the exact file path (or shard-1 path for multi-shard GGUFs)",
                    path.display()
                );
            }
        }
    }
    bail!("GGUF path '{}' does not exist", path.display())
}

fn ggml_type_to_source_dtype(ggml_type: u32, name: &str) -> Result<SourceDtype> {
    SourceDtype::from_ggml_id(ggml_type).ok_or_else(|| {
        anyhow::anyhow!("unsupported GGML tensor type {ggml_type} for tensor '{name}'")
    })
}

struct CountingReader {
    inner: BufReader<File>,
    pos: u64,
    file_len: u64,
}

impl CountingReader {
    fn new(file: File, file_len: u64) -> Self {
        Self {
            inner: BufReader::new(file),
            pos: 0,
            file_len,
        }
    }

    fn into_file(self) -> File {
        self.inner.into_inner()
    }

    fn read_exact(&mut self, buf: &mut [u8]) -> Result<()> {
        self.inner.read_exact(buf)?;
        self.pos += buf.len() as u64;
        Ok(())
    }

    fn read_u8(&mut self) -> Result<u8> {
        let mut b = [0u8; 1];
        self.read_exact(&mut b)?;
        Ok(b[0])
    }
    fn read_u16(&mut self) -> Result<u16> {
        let mut b = [0u8; 2];
        self.read_exact(&mut b)?;
        Ok(u16::from_le_bytes(b))
    }
    fn read_u32(&mut self) -> Result<u32> {
        let mut b = [0u8; 4];
        self.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }
    fn read_u64(&mut self) -> Result<u64> {
        let mut b = [0u8; 8];
        self.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    fn read_string(&mut self) -> Result<String> {
        let len = self.read_u64()?;
        if len > MAX_GGUF_STRING_BYTES || self.pos.saturating_add(len) > self.file_len {
            bail!("invalid GGUF string length {len} at offset {}", self.pos);
        }
        let mut buf = vec![0u8; len as usize];
        self.read_exact(&mut buf)?;
        String::from_utf8(buf).context("invalid UTF-8 in GGUF string")
    }

    fn read_value(&mut self, vtype: u32, depth: usize) -> Result<GgufValue> {
        match vtype {
            0 => Ok(GgufValue::U8(self.read_u8()?)),
            1 => Ok(GgufValue::I8(self.read_u8()? as i8)),
            2 => Ok(GgufValue::U16(self.read_u16()?)),
            3 => Ok(GgufValue::I16(self.read_u16()? as i16)),
            4 => Ok(GgufValue::U32(self.read_u32()?)),
            5 => Ok(GgufValue::I32(self.read_u32()? as i32)),
            6 => Ok(GgufValue::F32(f32::from_bits(self.read_u32()?))),
            7 => Ok(GgufValue::Bool(self.read_u8()? != 0)),
            8 => Ok(GgufValue::String(self.read_string()?)),
            9 => {
                if depth >= MAX_GGUF_ARRAY_DEPTH {
                    bail!("GGUF array nesting exceeds max depth {MAX_GGUF_ARRAY_DEPTH}");
                }
                let elem_type = self.read_u32()?;
                let count = self.read_u64()?;
                let count_usize = usize::try_from(count)?;
                if count > self.file_len {
                    bail!(
                        "GGUF array count {count} exceeds file size {}",
                        self.file_len
                    );
                }
                let mut arr = Vec::with_capacity(count_usize.min(65536));
                for _ in 0..count_usize {
                    arr.push(self.read_value(elem_type, depth + 1)?);
                }
                Ok(GgufValue::Array(arr))
            }
            10 => Ok(GgufValue::U64(self.read_u64()?)),
            11 => Ok(GgufValue::I64(self.read_u64()? as i64)),
            12 => Ok(GgufValue::F64(f64::from_bits(self.read_u64()?))),
            other => bail!("unknown GGUF metadata value type {other}"),
        }
    }
}

#[cfg(test)]
#[path = "gguf_tests.rs"]
mod tests;
