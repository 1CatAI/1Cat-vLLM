// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Native Rust HuggingFace Safetensors reader (single & sharded)
// with lock-free parallel pread, TP row/col slicing, and BF16/FP32 -> FP16 conversion.

use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use serde_json::Value;

use crate::gguf_dequant::{bf16_to_f16, f32_to_f16};
use crate::slice_io::{pread_col_slice, pread_row_slice};
use crate::source::{SourceDtype, SourceFormat, SourceTensorMeta, WeightSource};

const MAX_SAFETENSORS_HEADER_BYTES: u64 = 128 * 1024 * 1024;
type ShardExpectation<'a> = (&'a HashMap<String, String>, &'a HashMap<String, usize>);

#[derive(Debug, Deserialize)]
struct SafetensorsIndexJson {
    weight_map: HashMap<String, String>,
}

struct SafetensorsEntry {
    meta: SourceTensorMeta,
    shard_idx: usize,
    file_offset: u64,
}

/// Thread-safe, lock-free `pread`-backed reader over single or sharded HuggingFace Safetensors.
pub struct SafetensorsSource {
    shards: Vec<File>,
    shard_paths: Vec<PathBuf>,
    entries: HashMap<String, SafetensorsEntry>,
    tensor_order: Vec<String>,
    metadata: HashMap<String, String>,
}

impl SafetensorsSource {
    /// Opens a single `.safetensors` file, a `*.safetensors.index.json` file, or a model directory.
    pub fn open(path: &Path) -> Result<Self> {
        if !path.exists() {
            bail!("safetensors path '{}' does not exist", path.display());
        }
        if path.is_file() {
            let fname = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or_default()
                .to_ascii_lowercase();
            if fname.ends_with(".safetensors.index.json") {
                return Self::open_index_file(path);
            }
            if fname.ends_with(".safetensors") {
                return Self::open_shard_list(vec![path.to_path_buf()], None);
            }
            bail!(
                "expected .safetensors or .safetensors.index.json, got '{}'",
                path.display()
            );
        }
        if !path.is_dir() {
            bail!("unsupported safetensors path '{}'", path.display());
        }

        let default_index = path.join("model.safetensors.index.json");
        if default_index.is_file() {
            return Self::open_index_file(&default_index);
        }
        let mut indices = Vec::new();
        let mut shards = Vec::new();
        for entry in std::fs::read_dir(path)
            .with_context(|| format!("failed to scan '{}'", path.display()))?
        {
            let entry = entry?;
            let p = entry.path();
            if !p.is_file() {
                continue;
            }
            let lower = entry.file_name().to_string_lossy().to_ascii_lowercase();
            if lower.ends_with(".safetensors.index.json") {
                indices.push(p);
            } else if lower.ends_with(".safetensors") {
                shards.push(p);
            }
        }
        indices.sort();
        if let Some(idx_path) = indices.first() {
            return Self::open_index_file(idx_path);
        }
        shards.sort();
        if shards.is_empty() {
            bail!("no .safetensors files found in '{}'", path.display());
        }
        Self::open_shard_list(shards, None)
    }

    fn open_index_file(index_path: &Path) -> Result<Self> {
        let base_dir = index_path.parent().unwrap_or_else(|| Path::new("."));
        let raw = std::fs::read_to_string(index_path)
            .with_context(|| format!("failed to read '{}'", index_path.display()))?;
        let index: SafetensorsIndexJson = serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse '{}'", index_path.display()))?;
        if index.weight_map.is_empty() {
            bail!(
                "safetensors index '{}' has empty weight_map",
                index_path.display()
            );
        }
        let unique_shards: BTreeSet<String> = index.weight_map.values().cloned().collect();
        let mut shard_paths = Vec::with_capacity(unique_shards.len());
        let mut shard_name_to_idx = HashMap::with_capacity(unique_shards.len());
        for (idx, rel) in unique_shards.into_iter().enumerate() {
            if rel.is_empty() {
                bail!(
                    "empty shard filename in weight_map of '{}'",
                    index_path.display()
                );
            }
            shard_name_to_idx.insert(rel.clone(), idx);
            shard_paths.push(base_dir.join(rel));
        }
        Self::open_shard_list(shard_paths, Some((&index.weight_map, &shard_name_to_idx)))
    }

    fn open_shard_list(
        shard_paths: Vec<PathBuf>,
        expected_map: Option<ShardExpectation<'_>>,
    ) -> Result<Self> {
        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut entries = HashMap::new();
        let mut metadata = HashMap::new();
        for (shard_idx, path) in shard_paths.iter().enumerate() {
            let file = File::open(path)
                .with_context(|| format!("failed to open shard '{}'", path.display()))?;
            let file_len = file.metadata()?.len();
            parse_safetensors_header(
                &file,
                file_len,
                path,
                shard_idx,
                &mut entries,
                &mut metadata,
            )?;
            shards.push(file);
        }
        if let Some((weight_map, shard_name_to_idx)) = expected_map {
            for (tensor_name, shard_name) in weight_map {
                let expected_idx = shard_name_to_idx[shard_name];
                match entries.get(tensor_name) {
                    Some(e) if e.shard_idx == expected_idx => {}
                    Some(e) => bail!(
                        "tensor '{tensor_name}' mapped to '{shard_name}' (idx {expected_idx}) but found in idx {}",
                        e.shard_idx
                    ),
                    None => bail!("tensor '{tensor_name}' missing from shard '{shard_name}'"),
                }
            }
        }
        let mut tensor_order: Vec<String> = entries.keys().cloned().collect();
        tensor_order.sort();
        Ok(Self {
            shards,
            shard_paths,
            entries,
            tensor_order,
            metadata,
        })
    }

    pub fn shard_paths(&self) -> &[PathBuf] {
        &self.shard_paths
    }

    pub fn metadata(&self) -> &HashMap<String, String> {
        &self.metadata
    }
}

fn parse_safetensors_header(
    file: &File,
    file_len: u64,
    path: &Path,
    shard_idx: usize,
    entries: &mut HashMap<String, SafetensorsEntry>,
    metadata: &mut HashMap<String, String>,
) -> Result<()> {
    if file_len < 8 {
        bail!(
            "safetensors file '{}' is truncated ({file_len} < 8 bytes)",
            path.display()
        );
    }
    let mut len_buf = [0u8; 8];
    file.read_exact_at(&mut len_buf, 0)?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || header_len > MAX_SAFETENSORS_HEADER_BYTES {
        bail!(
            "invalid safetensors header length {header_len} in '{}'",
            path.display()
        );
    }
    let data_base = 8u64
        .checked_add(header_len)
        .ok_or_else(|| anyhow::anyhow!("header length overflow in '{}'", path.display()))?;
    if data_base > file_len {
        bail!(
            "safetensors header ({data_base}B) exceeds file size ({file_len}B) in '{}'",
            path.display()
        );
    }

    let mut header_bytes = vec![0u8; header_len as usize];
    file.read_exact_at(&mut header_bytes, 8)?;
    let root: Value = serde_json::from_slice(&header_bytes)
        .with_context(|| format!("invalid safetensors JSON header in '{}'", path.display()))?;
    let obj = root.as_object().ok_or_else(|| {
        anyhow::anyhow!(
            "safetensors header in '{}' is not an object",
            path.display()
        )
    })?;

    for (name, val) in obj {
        if name == "__metadata__" {
            if let Some(meta_obj) = val.as_object() {
                for (mk, mv) in meta_obj {
                    if let Some(s) = mv.as_str() {
                        metadata.insert(mk.clone(), s.to_string());
                    }
                }
            }
            continue;
        }
        let t_obj = val.as_object().ok_or_else(|| {
            anyhow::anyhow!("tensor '{name}' in '{}' is not an object", path.display())
        })?;
        let dtype_str = t_obj
            .get("dtype")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("missing dtype for '{name}'"))?;
        let dtype = SourceDtype::from_safetensors_str(dtype_str)?;

        let shape_arr = t_obj
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| anyhow::anyhow!("missing shape for '{name}'"))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for dim in shape_arr {
            let d = dim
                .as_u64()
                .ok_or_else(|| anyhow::anyhow!("invalid shape dim in '{name}'"))?;
            shape.push(usize::try_from(d)?);
        }

        let offsets = t_obj
            .get("data_offsets")
            .and_then(Value::as_array)
            .filter(|a| a.len() == 2)
            .ok_or_else(|| anyhow::anyhow!("invalid data_offsets for '{name}'"))?;
        let start = offsets[0]
            .as_u64()
            .ok_or_else(|| anyhow::anyhow!("bad start offset '{name}'"))?;
        let end = offsets[1]
            .as_u64()
            .ok_or_else(|| anyhow::anyhow!("bad end offset '{name}'"))?;
        let abs_end = data_base
            .checked_add(end)
            .ok_or_else(|| anyhow::anyhow!("offset overflow for '{name}'"))?;
        if start > end || abs_end > file_len {
            bail!("tensor '{name}' data_offsets [{start}, {end}] out of bounds (file={file_len})");
        }
        let byte_len = usize::try_from(end - start)?;
        let expected_bytes = dtype.tensor_bytes(&shape)?;
        if byte_len != expected_bytes {
            bail!(
                "tensor '{name}' byte_len {byte_len} != expected {expected_bytes} for {dtype:?} {shape:?}"
            );
        }
        if entries.contains_key(name) {
            bail!("duplicate tensor '{name}' across safetensors shards");
        }
        entries.insert(
            name.clone(),
            SafetensorsEntry {
                meta: SourceTensorMeta {
                    name: name.clone(),
                    dtype,
                    shape,
                    byte_len,
                },
                shard_idx,
                file_offset: data_base + start,
            },
        );
    }
    Ok(())
}

impl WeightSource for SafetensorsSource {
    fn format(&self) -> SourceFormat {
        SourceFormat::Safetensors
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
        self.shards[e.shard_idx]
            .read_exact_at(dst, e.file_offset)
            .with_context(|| format!("pread failed for tensor '{name}'"))
    }

    fn read_row_slice(&self, name: &str, row_start: usize, row_count: usize) -> Result<Vec<u8>> {
        let e = self
            .entries
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("tensor '{name}' not found"))?;
        pread_row_slice(
            &self.shards[e.shard_idx],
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
            &self.shards[e.shard_idx],
            e.file_offset,
            &e.meta,
            col_start,
            col_count,
        )
    }
}

/// Converts raw little-endian BF16 bytes into IEEE 754 FP16 bytes in-place into `dst_fp16_bytes`.
pub fn bf16_to_fp16_slice(src_bf16_bytes: &[u8], dst_fp16_bytes: &mut [u8]) -> Result<()> {
    if !src_bf16_bytes.len().is_multiple_of(2) {
        bail!(
            "bf16 input byte length {} must be even",
            src_bf16_bytes.len()
        );
    }
    if dst_fp16_bytes.len() != src_bf16_bytes.len() {
        bail!(
            "bf16->fp16 output length {} != input length {}",
            dst_fp16_bytes.len(),
            src_bf16_bytes.len()
        );
    }
    for (src, dst) in src_bf16_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .zip(dst_fp16_bytes.as_chunks_mut::<2>().0.iter_mut())
    {
        let h = bf16_to_f16(u16::from_le_bytes(*src));
        *dst = h.to_le_bytes();
    }
    Ok(())
}

/// Convenience allocating wrapper around [`bf16_to_fp16_slice`].
pub fn bf16_to_fp16_vec(src_bf16_bytes: &[u8]) -> Result<Vec<u8>> {
    let mut dst = vec![0u8; src_bf16_bytes.len()];
    bf16_to_fp16_slice(src_bf16_bytes, &mut dst)?;
    Ok(dst)
}

/// Converts raw little-endian FP32 bytes into IEEE 754 FP16 bytes into `dst_fp16_bytes`.
pub fn f32_to_fp16_slice(src_f32_bytes: &[u8], dst_fp16_bytes: &mut [u8]) -> Result<()> {
    if !src_f32_bytes.len().is_multiple_of(4) {
        bail!(
            "f32 input byte length {} must be a multiple of 4",
            src_f32_bytes.len()
        );
    }
    let expected_dst = src_f32_bytes.len() / 2;
    if dst_fp16_bytes.len() != expected_dst {
        bail!(
            "f32->fp16 output length {} != expected {expected_dst}",
            dst_fp16_bytes.len()
        );
    }
    for (src, dst) in src_f32_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dst_fp16_bytes.as_chunks_mut::<2>().0.iter_mut())
    {
        let h = f32_to_f16(f32::from_le_bytes(*src));
        *dst = h.to_le_bytes();
    }
    Ok(())
}

/// Convenience allocating wrapper around [`f32_to_fp16_slice`].
pub fn f32_to_fp16_vec(src_f32_bytes: &[u8]) -> Result<Vec<u8>> {
    let mut dst = vec![0u8; src_f32_bytes.len() / 2];
    f32_to_fp16_slice(src_f32_bytes, &mut dst)?;
    Ok(dst)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf_dequant::f16_to_f32;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TempDirGuard(PathBuf);
    impl TempDirGuard {
        fn new(tag: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let p =
                std::env::temp_dir().join(format!("onecat_st_{tag}_{}_{n}", std::process::id()));
            let _ = std::fs::remove_dir_all(&p);
            std::fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn write_st(path: &Path, tensors: &[(&str, &str, &[usize], &[u8])]) {
        let mut hdr = serde_json::Map::new();
        hdr.insert("__metadata__".into(), serde_json::json!({ "format": "pt" }));
        let mut payload = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let start = payload.len();
            payload.extend_from_slice(bytes);
            hdr.insert(
                (*name).to_string(),
                serde_json::json!({ "dtype": dtype, "shape": shape, "data_offsets": [start, payload.len()] }),
            );
        }
        let hdr_bytes = serde_json::to_vec(&Value::Object(hdr)).unwrap();
        let mut f = File::create(path).unwrap();
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())
            .unwrap();
        f.write_all(&hdr_bytes).unwrap();
        f.write_all(&payload).unwrap();
    }

    #[test]
    fn single_safetensors_row_and_col_slicing_2d_and_3d() {
        let tmp = TempDirGuard::new("single");
        let st_path = tmp.0.join("model.safetensors");
        let w2d: Vec<u8> = (0..4i32)
            .flat_map(|r| (0..6i32).flat_map(move |c| (r * 10 + c).to_le_bytes()))
            .collect();
        let w3d: Vec<u8> = (0..2u8)
            .flat_map(|e| (0..3u8).flat_map(move |r| (0..4u8).map(move |c| e * 100 + r * 10 + c)))
            .collect();
        let w_tall: Vec<u8> = (0..80usize)
            .flat_map(|r| (0..8usize).map(move |c| ((r * 8 + c) & 0xFF) as u8))
            .collect();
        write_st(
            &st_path,
            &[
                ("proj.weight", "I32", &[4, 6], &w2d),
                ("moe.weight", "U8", &[2, 3, 4], &w3d),
                ("tall.weight", "U8", &[80, 8], &w_tall),
            ],
        );

        assert_eq!(
            SourceFormat::detect(&st_path).unwrap(),
            SourceFormat::Safetensors
        );
        assert_eq!(
            SourceFormat::detect(&tmp.0).unwrap(),
            SourceFormat::Safetensors
        );
        let src = SafetensorsSource::open(&st_path).unwrap();
        assert_eq!(src.metadata().get("format").map(String::as_str), Some("pt"));
        assert_eq!(
            src.tensor_names(),
            vec!["moe.weight", "proj.weight", "tall.weight"]
        );

        let row_vals: Vec<i32> = src
            .read_row_slice("proj.weight", 1, 2)
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(
            row_vals,
            vec![10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25]
        );

        let col_vals: Vec<i32> = src
            .read_col_slice("proj.weight", 2, 3)
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(col_vals, vec![2, 3, 4, 12, 13, 14, 22, 23, 24, 32, 33, 34]);

        assert_eq!(
            src.read_col_slice("moe.weight", 1, 2).unwrap(),
            vec![1, 2, 11, 12, 21, 22, 101, 102, 111, 112, 121, 122]
        );
        let tall_col = src.read_col_slice("tall.weight", 3, 3).unwrap();
        assert_eq!(tall_col.len(), 80 * 3);
        for r in 0..80usize {
            for c in 0..3usize {
                assert_eq!(tall_col[r * 3 + c], ((r * 8 + c + 3) & 0xFF) as u8);
            }
        }
        assert!(src.read_row_slice("proj.weight", 3, 2).is_err());
        assert!(src.read_col_slice("proj.weight", 4, 3).is_err());
    }

    #[test]
    fn sharded_safetensors_index_and_parallel_pread() {
        let tmp = TempDirGuard::new("sharded");
        let s1 = tmp.0.join("model-00001-of-00002.safetensors");
        let s2 = tmp.0.join("model-00002-of-00002.safetensors");
        let idx = tmp.0.join("model.safetensors.index.json");
        let a_data: Vec<u8> = (0u8..32).collect();
        let b_data: Vec<u8> = (100u8..148).collect();
        write_st(&s1, &[("layer0.w", "U8", &[4, 8], &a_data)]);
        write_st(&s2, &[("layer1.w", "U8", &[6, 8], &b_data)]);
        let idx_json = serde_json::json!({
            "weight_map": {
                "layer0.w": "model-00001-of-00002.safetensors",
                "layer1.w": "model-00002-of-00002.safetensors"
            }
        });
        std::fs::write(&idx, serde_json::to_vec(&idx_json).unwrap()).unwrap();

        assert_eq!(
            SourceFormat::detect(&tmp.0).unwrap(),
            SourceFormat::Safetensors
        );
        assert_eq!(
            SourceFormat::detect(&idx).unwrap(),
            SourceFormat::Safetensors
        );
        let src = SafetensorsSource::open(&tmp.0).unwrap();
        assert_eq!(src.shard_paths().len(), 2);
        std::thread::scope(|scope| {
            let h1 = scope.spawn(|| src.read_tensor_vec("layer0.w").unwrap());
            let h2 = scope.spawn(|| src.read_row_slice("layer1.w", 2, 3).unwrap());
            assert_eq!(h1.join().unwrap(), a_data);
            assert_eq!(h2.join().unwrap(), &b_data[16..40]);
        });
    }

    #[test]
    fn bf16_and_f32_to_fp16_conversions_are_ieee_exact() {
        let f32_vals: [f32; 6] = [0.0, -0.0, 1.5, -65504.0, 100_000.0, 5.9604645e-8];
        let f32_bytes: Vec<u8> = f32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let fp16_bits: Vec<u16> = f32_to_fp16_vec(&f32_bytes)
            .unwrap()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(
            fp16_bits,
            vec![0x0000, 0x8000, 0x3E00, 0xFBFF, 0x7C00, 0x0001]
        );
        assert_eq!(f16_to_f32(fp16_bits[2]), 1.5);

        let bf16_bytes: Vec<u8> = [1.0f32, -3.5, 0.25]
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let out_f32: Vec<f32> = bf16_to_fp16_vec(&bf16_bytes)
            .unwrap()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        assert_eq!(out_f32, vec![1.0, -3.5, 0.25]);
    }
}
