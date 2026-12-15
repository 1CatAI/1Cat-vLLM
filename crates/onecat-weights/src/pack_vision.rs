// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Pure-Rust Vision Transformer (.1cw) Weight Packer Helper (0 unsafe).
//
// Discovers `model.visual.*` / `visual.*` tensors (e.g. the 333-key Qwen3.5/Qwen4 ViT),
// converts BF16/F32/(FP8) -> FP16, flattens 5D/4D `patch_embed.proj.weight` -> 2D, and
// emits them into the contiguous replicated prefix (`dedup_replicated`: rank 0 stores
// payload once, ranks 1..TP-1 omit bytes on disk and receive via NVLink broadcast).

use anyhow::{Context, Result, bail};

use crate::onecw_writer::OnecwWriter;
use crate::pack_ops::{bytes_to_f32, bytes_to_fp16, dequant_fp8_block_to_fp16};
use crate::source::{SourceDtype, WeightSource};
use crate::st_reader::{RawSafetensorsStore, RawStDtype};
use crate::stream_writer::{StreamingOnecwWriter, bytes_to_f32_raw, bytes_to_fp16_raw};

/// Metadata describing one discovered vision tensor normalized for `.1cw` FP16 storage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionTensorEntry {
    pub src_name: String,
    pub canon_name: String,
    pub shape: Vec<i64>,
    pub nbytes: u64,
    pub scale_inv_key: Option<String>,
}

/// Discovers and deterministically sorts all `model.visual.*` / `visual.*` tensors in `src`.
/// Normalizes `"model.visual.*"` -> `"visual.*"` and flattens 5D/4D `patch_embed.proj.weight`
/// (`[1152, 3, 2, 16, 16]` -> `[1152, 1536]`) for direct FP16 GEMM execution.
pub fn collect_vision_tensors(src: &dyn WeightSource) -> Result<Vec<VisionTensorEntry>> {
    let mut names: Vec<&str> = src
        .tensor_names()
        .into_iter()
        .filter(|n| is_vision_key(n))
        .collect();
    names.sort_unstable();

    let mut entries = Vec::with_capacity(names.len());
    for src_name in names {
        if src_name.ends_with(".weight_scale_inv") {
            let base = src_name.trim_end_matches("_scale_inv");
            if src
                .meta(base)
                .is_some_and(|m| m.dtype == SourceDtype::Fp8E4m3)
            {
                continue;
            }
        }
        let meta = src
            .meta(src_name)
            .ok_or_else(|| anyhow::anyhow!("missing vision tensor metadata '{src_name}'"))?;
        let canon_name = canonicalize_vision_name(src_name);
        let scale_inv_key = if meta.dtype == SourceDtype::Fp8E4m3 {
            let sk = format!("{src_name}_scale_inv");
            if src.meta(&sk).is_some() {
                Some(sk)
            } else {
                bail!("FP8 vision tensor '{src_name}' missing '{sk}'")
            }
        } else {
            None
        };
        let shape = normalize_vision_shape(&canon_name, &meta.shape)?;
        let nbytes = meta
            .num_elements()
            .checked_mul(2)
            .context("vision nbytes overflow")? as u64;
        entries.push(VisionTensorEntry {
            src_name: src_name.to_string(),
            canon_name,
            shape,
            nbytes,
            scale_inv_key,
        });
    }
    Ok(entries)
}

/// Emits all discovered vision tensors into one rank's `OnecwWriter` during Phase 1
/// (before `writer.finish_replicated_phase()`), omitting payload on ranks `1..TP-1` when deduped.
pub fn emit_vision_tensors_for_rank(
    src: &dyn WeightSource,
    writer: &mut OnecwWriter,
) -> Result<usize> {
    let entries = collect_vision_tensors(src)?;
    let omit = writer.omits_replicated_bytes();
    for entry in &entries {
        if omit {
            writer.add_tensor(
                &entry.canon_name,
                None,
                "fp16",
                "row_major",
                entry.shape.clone(),
                entry.nbytes,
                true,
                1.0,
                false,
            )?;
        } else {
            let fp16 = load_vision_tensor_fp16(src, entry)?;
            writer.add_tensor(
                &entry.canon_name,
                Some(&fp16),
                "fp16",
                "row_major",
                entry.shape.clone(),
                entry.nbytes,
                true,
                1.0,
                false,
            )?;
        }
    }
    Ok(entries.len())
}

/// Converts each discovered vision tensor ONCE to FP16 and emits replicated Phase-1 entries across
/// all rank writers (`dedup_replicated` omits payload bytes on ranks `1..tp_size`).
pub fn pack_vision_tensors_to_writers(
    src: &dyn WeightSource,
    writers: &mut [OnecwWriter],
    tp_size: usize,
    dedup_replicated: bool,
) -> Result<usize> {
    if writers.is_empty() {
        return Ok(0);
    }
    let entries = collect_vision_tensors(src)?;
    for entry in &entries {
        let fp16 = load_vision_tensor_fp16(src, entry)?;
        for writer in writers.iter_mut() {
            let omit = writer.omits_replicated_bytes()
                || (dedup_replicated && tp_size > 1 && writer.rank() > 0);
            let data = if omit { None } else { Some(fp16.as_slice()) };
            writer.add_tensor(
                &entry.canon_name,
                data,
                "fp16",
                "row_major",
                entry.shape.clone(),
                entry.nbytes,
                true,
                1.0,
                false,
            )?;
        }
    }
    Ok(entries.len())
}

/// Streaming variant for Qwen4-MoE (`RawSafetensorsStore` + `StreamingOnecwWriter`): emits all
/// `model.visual.*` / `visual.*` tensors as deduplicated Phase-1 FP16 entries before `finish_replicated_phase`.
pub(crate) fn emit_vision_tensors_to_streaming_writers(
    store: &RawSafetensorsStore,
    writers: &mut [StreamingOnecwWriter],
) -> Result<usize> {
    if writers.is_empty() {
        return Ok(0);
    }
    let mut names: Vec<&str> = store
        .keys()
        .iter()
        .map(String::as_str)
        .filter(|n| is_vision_key(n))
        .collect();
    names.sort_unstable();
    let mut emitted = 0usize;
    for src_name in names {
        if src_name.ends_with(".weight_scale_inv") {
            let base = src_name.trim_end_matches("_scale_inv");
            if store
                .meta(base)
                .is_some_and(|m| m.dtype == RawStDtype::Fp8E4m3)
            {
                continue;
            }
        }
        let meta = store
            .meta(src_name)
            .ok_or_else(|| anyhow::anyhow!("missing vision tensor '{src_name}'"))?;
        let canon = canonicalize_vision_name(src_name);
        let shape = normalize_vision_shape(&canon, &meta.shape)?;
        let raw = store.read_tensor(src_name)?;
        let fp16 = if meta.dtype == RawStDtype::Fp8E4m3 {
            let sk = format!("{src_name}_scale_inv");
            let smeta = store
                .meta(&sk)
                .ok_or_else(|| anyhow::anyhow!("missing FP8 scale '{sk}'"))?;
            if meta.shape.len() != 2 || smeta.shape.len() != 2 {
                bail!("FP8 vision tensor '{src_name}' expected 2D weight & scale");
            }
            let s_f32 = bytes_to_f32_raw(smeta.dtype, &store.read_tensor(&sk)?)?;
            dequant_fp8_block_to_fp16(
                &raw,
                &s_f32,
                meta.shape[0],
                meta.shape[1],
                smeta.shape[0],
                smeta.shape[1],
            )?
        } else {
            bytes_to_fp16_raw(meta.dtype, &raw)
                .with_context(|| format!("failed converting vision tensor '{src_name}' to FP16"))?
        };
        let nbytes = fp16.len() as u64;
        for w in writers.iter_mut() {
            let data = if w.omits_replicated_bytes() {
                None
            } else {
                Some(fp16.as_slice())
            };
            w.add_tensor(
                &canon,
                data,
                "fp16",
                "row_major",
                shape.clone(),
                nbytes,
                true,
                1.0,
                false,
            )?;
        }
        emitted += 1;
    }
    Ok(emitted)
}

fn load_vision_tensor_fp16(src: &dyn WeightSource, entry: &VisionTensorEntry) -> Result<Vec<u8>> {
    let meta = src
        .meta(&entry.src_name)
        .ok_or_else(|| anyhow::anyhow!("missing vision tensor '{}'", entry.src_name))?;
    let raw = src.read_tensor_vec(&entry.src_name)?;
    if let Some(ref sk) = entry.scale_inv_key {
        let smeta = src
            .meta(sk)
            .ok_or_else(|| anyhow::anyhow!("missing vision FP8 scale '{sk}'"))?;
        if meta.shape.len() != 2 || smeta.shape.len() != 2 {
            bail!(
                "FP8 vision tensor '{}' expected 2D weight & scale",
                entry.src_name
            );
        }
        let s_f32 = bytes_to_f32(smeta.dtype, &src.read_tensor_vec(sk)?)?;
        return dequant_fp8_block_to_fp16(
            &raw,
            &s_f32,
            meta.shape[0],
            meta.shape[1],
            smeta.shape[0],
            smeta.shape[1],
        );
    }
    bytes_to_fp16(meta.dtype, &raw).with_context(|| {
        format!(
            "failed converting vision tensor '{}' to FP16",
            entry.src_name
        )
    })
}

#[inline]
fn is_vision_key(name: &str) -> bool {
    name.starts_with("model.visual.") || name.starts_with("visual.")
}

#[inline]
fn canonicalize_vision_name(src_name: &str) -> String {
    src_name
        .strip_prefix("model.visual.")
        .map_or_else(|| src_name.to_string(), |rest| format!("visual.{rest}"))
}

fn normalize_vision_shape(canon_name: &str, shape: &[usize]) -> Result<Vec<i64>> {
    if canon_name == "visual.patch_embed.proj.weight" && shape.len() >= 4 {
        let mut patch_dim = 1usize;
        for &d in &shape[1..] {
            patch_dim = patch_dim
                .checked_mul(d)
                .context("patch_embed.proj.weight shape overflow")?;
        }
        return Ok(vec![shape[0] as i64, patch_dim as i64]);
    }
    Ok(shape.iter().map(|&d| d as i64).collect())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;
    use crate::gguf_dequant::f16_to_f32;
    use crate::onecw_writer::OnecwFile;
    use crate::source::{SourceFormat, SourceTensorMeta};

    struct MemSource {
        metas: HashMap<String, SourceTensorMeta>,
        data: HashMap<String, Vec<u8>>,
    }

    impl MemSource {
        fn new() -> Self {
            Self {
                metas: HashMap::new(),
                data: HashMap::new(),
            }
        }
        fn insert(&mut self, name: &str, dtype: SourceDtype, shape: Vec<usize>, bytes: Vec<u8>) {
            let meta = SourceTensorMeta {
                name: name.to_string(),
                dtype,
                shape,
                byte_len: bytes.len(),
            };
            self.metas.insert(name.to_string(), meta);
            self.data.insert(name.to_string(), bytes);
        }
    }

    impl WeightSource for MemSource {
        fn format(&self) -> SourceFormat {
            SourceFormat::Safetensors
        }
        fn tensor_names(&self) -> Vec<&str> {
            self.metas.keys().map(String::as_str).collect()
        }
        fn meta(&self, name: &str) -> Option<&SourceTensorMeta> {
            self.metas.get(name)
        }
        fn read_tensor_bytes(&self, name: &str, dst: &mut [u8]) -> Result<()> {
            dst.copy_from_slice(self.data.get(name).context("missing tensor")?);
            Ok(())
        }
        fn read_row_slice(&self, _n: &str, _r: usize, _c: usize) -> Result<Vec<u8>> {
            bail!("unused")
        }
        fn read_col_slice(&self, _n: &str, _c: usize, _k: usize) -> Result<Vec<u8>> {
            bail!("unused")
        }
    }

    #[test]
    fn pack_vision_flattens_5d_patch_embed_and_dedups_tp2() {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "onecat_pack_vision_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let mut src = MemSource::new();
        let pe_f32: Vec<u8> = (0..96usize)
            .flat_map(|i| ((i as f32) * 0.25).to_le_bytes())
            .collect();
        src.insert(
            "model.visual.patch_embed.proj.weight",
            SourceDtype::F32,
            vec![4, 3, 2, 2, 2],
            pe_f32,
        );
        let pos_bf16: Vec<u8> = (0..16).flat_map(|_| 0x3FC0u16.to_le_bytes()).collect();
        src.insert(
            "model.visual.pos_embed.weight",
            SourceDtype::Bf16,
            vec![4, 4],
            pos_bf16,
        );
        src.insert(
            "model.embed_tokens.weight",
            SourceDtype::F16,
            vec![2, 4],
            vec![0u8; 16],
        );

        let (p0, p1) = (dir.join("rank0.1cw"), dir.join("rank1.1cw"));
        let mut writers = vec![
            OnecwWriter::create(&p0, 0, 2, 2, 1, "Qwen3_5", true, false).unwrap(),
            OnecwWriter::create(&p1, 1, 2, 2, 1, "Qwen3_5", true, false).unwrap(),
        ];

        assert_eq!(
            pack_vision_tensors_to_writers(&src, &mut writers, 2, true).unwrap(),
            2
        );
        let st0 = writers.remove(0).finish().unwrap();
        let st1 = writers.remove(0).finish().unwrap();
        assert_eq!(
            (st0.arena_bytes, st0.replicated_bytes),
            (st1.arena_bytes, st1.replicated_bytes)
        );
        assert_eq!(st1.data_bytes, 0);

        let (f0, f1) = (OnecwFile::open(&p0).unwrap(), OnecwFile::open(&p1).unwrap());
        let pe_meta = f0.tensor("visual.patch_embed.proj.weight").unwrap();
        assert_eq!(pe_meta.shape, vec![4, 24]);
        assert!(pe_meta.replicated && !f0.has_tensor("embed_tokens.weight"));

        let pe_bytes = f0
            .read_tensor_bytes("visual.patch_embed.proj.weight")
            .unwrap()
            .unwrap();
        assert_eq!(pe_bytes.len(), 96 * 2);
        assert_eq!(
            f16_to_f32(u16::from_le_bytes([pe_bytes[6], pe_bytes[7]])),
            0.75
        );
        assert_eq!(
            f1.read_tensor_bytes("visual.patch_embed.proj.weight")
                .unwrap(),
            None
        );

        let pos_bytes = f0
            .read_tensor_bytes("visual.pos_embed.weight")
            .unwrap()
            .unwrap();
        assert_eq!(
            f16_to_f32(u16::from_le_bytes([pos_bytes[0], pos_bytes[1]])),
            1.5
        );
        assert_eq!(
            f1.read_tensor_bytes("visual.pos_embed.weight").unwrap(),
            None
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
