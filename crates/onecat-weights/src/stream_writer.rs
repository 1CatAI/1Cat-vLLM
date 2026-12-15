// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Pure-Rust streaming `.1cw` v1 writer (PP-stage header metadata + chunked
// expert streaming) and zero-unsafe dtype/aux conversion helpers for Qwen4 / DeepSeek-V4.1 / PP4.

use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::Serialize;

use crate::format::{
    ONECW_DATA_ALIGN, ONECW_FLAG_REPLICATED_OMITTED, ONECW_HEADER_BYTES, ONECW_MAGIC,
    ONECW_TENSOR_ALIGN, ONECW_VERSION, OnecwHeader, OnecwTensorMeta, align_up, fnv1a_64,
};
use crate::gguf_dequant::{bf16_to_f32, f16_to_f32};
use crate::onecw_writer::{ONECW_RESERVED_PREFIX, OnecwWriteStats, TempFileGuard, temp_path_for};
use crate::pack_ops::copy_hf_aux_files;
use crate::safetensors::{bf16_to_fp16_vec, f32_to_fp16_vec};
use crate::st_reader::RawStDtype;

const WRITE_BUF_BYTES: usize = 8 * 1024 * 1024;
const ZERO_PAD_BUF: [u8; 4096] = [0u8; 4096];

struct StreamedTensorState {
    name: String,
    offset: u64,
    nbytes: u64,
    written: u64,
    dtype: String,
    layout: String,
    shape: Vec<i64>,
    replicated: bool,
    global_scale: f32,
}

#[derive(Serialize)]
struct ExtendedManifest<'a> {
    format: &'static str,
    model_arch: &'a str,
    rank: u32,
    world_size: u32,
    tp_size: u32,
    pp_size: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pp_stage: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    start_layer: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    end_layer: Option<usize>,
    arena_bytes: u64,
    replicated_bytes: u64,
    file_data_offset_in_arena: u64,
    data_bytes: u64,
    tensors: &'a [OnecwTensorMeta],
}

/// Zero-unsafe streaming `.1cw` v1 container writer supporting PP-stage metadata and chunked writes.
/// Stages into `<target>.tmp` and renames atomically into place only after full finalization.
pub(crate) struct StreamingOnecwWriter {
    path: PathBuf,
    writer: BufWriter<File>,
    // Declared AFTER `writer` so the FD closes before `Drop` removes the staging `.tmp` file.
    tmp_guard: TempFileGuard,
    rank: u32,
    world_size: u32,
    tp_size: u32,
    pp_size: u32,
    pp_stage: u32,
    start_layer: Option<usize>,
    end_layer: Option<usize>,
    model_arch: String,
    dedup_replicated: bool,
    reserved_prefix: u64,
    arena_cursor: u64,
    file_cursor: u64,
    replicated_bytes: u64,
    file_data_offset_in_arena: u64,
    in_replicated_phase: bool,
    tensors: Vec<OnecwTensorMeta>,
    stream_state: Option<StreamedTensorState>,
}

impl StreamingOnecwWriter {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn create(
        path: impl Into<PathBuf>,
        rank: u32,
        world_size: u32,
        tp_size: u32,
        pp_size: u32,
        pp_stage: u32,
        start_layer: Option<usize>,
        end_layer: Option<usize>,
        model_arch: impl Into<String>,
        dedup_replicated: bool,
    ) -> Result<Self> {
        let path = path.into();
        if world_size == 0 || tp_size == 0 || pp_size == 0 || rank >= world_size {
            bail!(
                "invalid .1cw topology: rank={rank} world={world_size} tp={tp_size} pp={pp_size}"
            );
        }
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        let tmp_path = temp_path_for(&path);
        let mut file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&tmp_path)
            .with_context(|| format!("failed creating staging '{}'", tmp_path.display()))?;
        let tmp_guard = TempFileGuard::new(tmp_path);
        file.seek(SeekFrom::Start(ONECW_RESERVED_PREFIX))?;

        Ok(Self {
            path,
            writer: BufWriter::with_capacity(WRITE_BUF_BYTES, file),
            tmp_guard,
            rank,
            world_size,
            tp_size,
            pp_size,
            pp_stage,
            start_layer,
            end_layer,
            model_arch: model_arch.into(),
            dedup_replicated: dedup_replicated && tp_size > 1,
            reserved_prefix: ONECW_RESERVED_PREFIX,
            arena_cursor: 0,
            file_cursor: 0,
            replicated_bytes: 0,
            file_data_offset_in_arena: 0,
            in_replicated_phase: true,
            tensors: Vec::new(),
            stream_state: None,
        })
    }

    #[inline]
    pub(crate) fn omits_replicated_bytes(&self) -> bool {
        self.dedup_replicated && self.rank > 0
    }

    fn pad_file_to_align(&mut self) -> Result<()> {
        let target = align_up(self.file_cursor, ONECW_TENSOR_ALIGN);
        if target > self.file_cursor {
            write_zeros(&mut self.writer, target - self.file_cursor)?;
            self.file_cursor = target;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_tensor(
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
        if self.stream_state.is_some() {
            bail!("cannot call add_tensor while a streamed tensor is active");
        }
        let name = name.into();
        if replicated && !self.in_replicated_phase {
            bail!("replicated tensor '{name}' must precede finish_replicated_phase()");
        }
        if !replicated && self.in_replicated_phase {
            self.finish_replicated_phase()?;
        }
        self.arena_cursor = align_up(self.arena_cursor, ONECW_TENSOR_ALIGN);
        let offset = self.arena_cursor;
        self.arena_cursor += nbytes;

        let omit = replicated && self.omits_replicated_bytes();
        let mut fnv64 = 0u64;
        if !omit {
            let raw = data.ok_or_else(|| {
                anyhow::anyhow!("missing payload for '{name}' on rank {}", self.rank)
            })?;
            if raw.len() as u64 != nbytes {
                bail!(
                    "byte length mismatch for '{name}': {} != {nbytes}",
                    raw.len()
                );
            }
            if compute_checksum {
                fnv64 = fnv1a_64(raw);
            }
            self.pad_file_to_align()?;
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

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn begin_streamed_tensor(
        &mut self,
        name: impl Into<String>,
        dtype: impl Into<String>,
        layout: impl Into<String>,
        shape: Vec<i64>,
        total_nbytes: u64,
        replicated: bool,
        global_scale: f32,
    ) -> Result<()> {
        if self.stream_state.is_some() {
            bail!("nested streamed tensor not allowed");
        }
        if replicated && !self.in_replicated_phase {
            bail!("replicated streamed tensor must precede finish_replicated_phase()");
        }
        if !replicated && self.in_replicated_phase {
            self.finish_replicated_phase()?;
        }
        self.arena_cursor = align_up(self.arena_cursor, ONECW_TENSOR_ALIGN);
        let offset = self.arena_cursor;
        self.arena_cursor += total_nbytes;
        let omit = replicated && self.omits_replicated_bytes();
        if !omit {
            self.pad_file_to_align()?;
        }
        self.stream_state = Some(StreamedTensorState {
            name: name.into(),
            offset,
            nbytes: total_nbytes,
            written: 0,
            dtype: dtype.into(),
            layout: layout.into(),
            shape,
            replicated,
            global_scale,
        });
        Ok(())
    }

    pub(crate) fn write_streamed_chunk(&mut self, chunk: &[u8]) -> Result<()> {
        let st = self.stream_state.as_mut().ok_or_else(|| {
            anyhow::anyhow!("write_streamed_chunk called outside streamed tensor")
        })?;
        self.writer.write_all(chunk)?;
        let n = chunk.len() as u64;
        self.file_cursor += n;
        st.written += n;
        Ok(())
    }

    pub(crate) fn end_streamed_tensor(&mut self, fnv64: u64) -> Result<()> {
        let st = self
            .stream_state
            .take()
            .ok_or_else(|| anyhow::anyhow!("end_streamed_tensor called with no active stream"))?;
        let omit = st.replicated && self.omits_replicated_bytes();
        if !omit && st.written != st.nbytes {
            bail!(
                "streamed tensor '{}' wrote {} bytes, expected {}",
                st.name,
                st.written,
                st.nbytes
            );
        }
        self.tensors.push(OnecwTensorMeta {
            name: st.name,
            offset: st.offset,
            nbytes: st.nbytes,
            dtype: st.dtype,
            layout: st.layout,
            shape: st.shape,
            replicated: st.replicated,
            fnv64,
            global_scale: st.global_scale,
        });
        Ok(())
    }

    pub(crate) fn finish_replicated_phase(&mut self) -> Result<()> {
        if self.stream_state.is_some() {
            bail!("finish_replicated_phase called inside active streamed tensor");
        }
        if !self.in_replicated_phase {
            return Ok(());
        }
        self.arena_cursor = align_up(self.arena_cursor, ONECW_TENSOR_ALIGN);
        self.replicated_bytes = self.arena_cursor;
        if self.omits_replicated_bytes() {
            if self.file_cursor != 0 {
                bail!(
                    "rank {} wrote {} bytes during omitted replicated phase",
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

    pub(crate) fn flush_data(&mut self) -> Result<()> {
        self.writer.flush()?;
        let _ = self.writer.get_ref().sync_data();
        Ok(())
    }

    pub(crate) fn finish(mut self) -> Result<OnecwWriteStats> {
        if self.stream_state.is_some() {
            bail!("finish called while a streamed tensor is still open");
        }
        if self.in_replicated_phase {
            self.finish_replicated_phase()?;
        }
        self.arena_cursor = align_up(self.arena_cursor, ONECW_TENSOR_ALIGN);
        let expected_file = self.arena_cursor - self.file_data_offset_in_arena;
        if self.file_cursor < expected_file {
            write_zeros(&mut self.writer, expected_file - self.file_cursor)?;
            self.file_cursor = expected_file;
        }
        self.writer.flush()?;
        let mut file = self
            .writer
            .into_inner()
            .map_err(|e| anyhow::anyhow!("failed flushing .1cw writer: {}", e.error()))?;

        let flags = if self.dedup_replicated {
            ONECW_FLAG_REPLICATED_OMITTED
        } else {
            0
        };
        let include_pp = self.pp_size > 1 || self.pp_stage > 0 || self.start_layer.is_some();
        let manifest = ExtendedManifest {
            format: "1cw_v1",
            model_arch: &self.model_arch,
            rank: self.rank,
            world_size: self.world_size,
            tp_size: self.tp_size,
            pp_size: self.pp_size,
            pp_stage: include_pp.then_some(self.pp_stage),
            start_layer: self.start_layer,
            end_layer: self.end_layer,
            arena_bytes: self.arena_cursor,
            replicated_bytes: self.replicated_bytes,
            file_data_offset_in_arena: self.file_data_offset_in_arena,
            data_bytes: self.file_cursor,
            tensors: &self.tensors,
        };
        let manifest_bytes = serde_json::to_vec(&manifest)?;
        let manifest_fnv64 = fnv1a_64(&manifest_bytes);
        let manifest_offset = ONECW_HEADER_BYTES as u64;
        let manifest_end = manifest_offset + manifest_bytes.len() as u64;

        let final_data_offset = if manifest_end <= self.reserved_prefix {
            let hdr = OnecwHeader {
                magic: ONECW_MAGIC,
                version: ONECW_VERSION,
                header_bytes: ONECW_HEADER_BYTES,
                manifest_offset,
                manifest_bytes: manifest_bytes.len() as u64,
                data_offset: self.reserved_prefix,
                data_bytes: self.file_cursor,
                manifest_fnv64,
                rank: self.rank,
                world_size: self.world_size,
                tp_size: self.tp_size,
                pp_size: self.pp_size,
                flags,
                reserved: self.pp_stage,
            };
            file.seek(SeekFrom::Start(0))?;
            file.write_all(&hdr.to_bytes())?;
            file.write_all(&manifest_bytes)?;
            let pad = self.reserved_prefix - manifest_end;
            if pad > 0 {
                write_zeros(&mut file, pad)?;
            }
            if self.file_cursor == 0 {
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
            let expanded = align_up(manifest_end, ONECW_DATA_ALIGN);
            let hdr = OnecwHeader {
                magic: ONECW_MAGIC,
                version: ONECW_VERSION,
                header_bytes: ONECW_HEADER_BYTES,
                manifest_offset,
                manifest_bytes: manifest_bytes.len() as u64,
                data_offset: expanded,
                data_bytes: self.file_cursor,
                manifest_fnv64,
                rank: self.rank,
                world_size: self.world_size,
                tp_size: self.tp_size,
                pp_size: self.pp_size,
                flags,
                reserved: self.pp_stage,
            };
            let rewrite_path = temp_path_for(&self.path.with_extension("1cw.rewrite"));
            let mut rewrite_guard = TempFileGuard::new(rewrite_path);
            {
                let mut dst =
                    BufWriter::with_capacity(WRITE_BUF_BYTES, File::create(rewrite_guard.path())?);
                dst.write_all(&hdr.to_bytes())?;
                dst.write_all(&manifest_bytes)?;
                write_zeros(&mut dst, expanded - manifest_end)?;
                file.seek(SeekFrom::Start(self.reserved_prefix))?;
                let mut reader = file.take(self.file_cursor);
                io::copy(&mut reader, &mut dst)?;
                dst.flush()?;
                let _ = dst.get_ref().sync_data();
            }
            fs::rename(rewrite_guard.path(), &self.path).with_context(|| {
                format!(
                    "failed atomic rename '{}' -> '{}'",
                    rewrite_guard.path().display(),
                    self.path.display()
                )
            })?;
            rewrite_guard.disarm();
            expanded
        };

        Ok(OnecwWriteStats {
            path: self.path,
            rank: self.rank,
            file_bytes: final_data_offset + self.file_cursor,
            data_bytes: self.file_cursor,
            arena_bytes: self.arena_cursor,
            replicated_bytes: self.replicated_bytes,
            tensor_count: self.tensors.len(),
        })
    }
}

fn write_zeros<W: Write>(w: &mut W, mut count: u64) -> io::Result<()> {
    while count > 0 {
        let take = (count as usize).min(ZERO_PAD_BUF.len());
        w.write_all(&ZERO_PAD_BUF[..take])?;
        count -= take as u64;
    }
    Ok(())
}

/// Exact bit-level conversion of OCP `F8_E8M0` (UE8M0 exponent byte) to IEEE 754 FP32 `2^(b - 127)`.
pub(crate) fn e8m0_to_fp32_bytes(src_u8: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src_u8.len() * 4);
    for &b in src_u8 {
        let bits: u32 = match b {
            0 => 1u32 << 22,       // 2^-127 (exact IEEE 754 subnormal)
            255 => 0x7FC0_0000u32, // NaN
            v => (v as u32) << 23, // 2^(v - 127)
        };
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

#[inline]
pub(crate) fn f32_to_bf16_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

pub(crate) fn bytes_to_fp16_raw(dtype: RawStDtype, raw: &[u8]) -> Result<Vec<u8>> {
    match dtype {
        RawStDtype::F16 => Ok(raw.to_vec()),
        RawStDtype::Bf16 => bf16_to_fp16_vec(raw),
        RawStDtype::F32 => f32_to_fp16_vec(raw),
        other => bail!("cannot convert {other:?} to FP16"),
    }
}

pub(crate) fn bytes_to_f32_raw(dtype: RawStDtype, raw: &[u8]) -> Result<Vec<u8>> {
    match dtype {
        RawStDtype::F32 => Ok(raw.to_vec()),
        RawStDtype::Bf16 => {
            let mut out = Vec::with_capacity(raw.len() * 2);
            for c in raw.as_chunks::<2>().0 {
                let v = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        RawStDtype::F16 => {
            let mut out = Vec::with_capacity(raw.len() * 2);
            for c in raw.as_chunks::<2>().0 {
                let v = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        RawStDtype::Fp8E8m0 | RawStDtype::U8 => Ok(e8m0_to_fp32_bytes(raw)),
        other => bail!("cannot convert {other:?} to FP32"),
    }
}

pub(crate) fn bytes_to_bf16_raw(dtype: RawStDtype, raw: &[u8]) -> Result<Vec<u8>> {
    match dtype {
        RawStDtype::Bf16 => Ok(raw.to_vec()),
        RawStDtype::F32 => {
            let mut out = Vec::with_capacity(raw.len() / 2);
            for c in raw.as_chunks::<4>().0 {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                out.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
            }
            Ok(out)
        }
        RawStDtype::F16 => {
            let mut out = Vec::with_capacity(raw.len());
            for c in raw.as_chunks::<2>().0 {
                let v = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                out.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
            }
            Ok(out)
        }
        other => bail!("cannot convert {other:?} to BF16"),
    }
}

pub(crate) fn bytes_to_i64_vec(dtype: RawStDtype, raw: &[u8]) -> Result<Vec<i64>> {
    match dtype {
        RawStDtype::I64 => Ok(raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect()),
        RawStDtype::I32 => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64)
            .collect()),
        RawStDtype::U64 => Ok(raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as i64)
            .collect()),
        RawStDtype::U32 => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64)
            .collect()),
        other => bail!("cannot convert {other:?} to INT64"),
    }
}

/// Copies standard HF metadata files and resolves `tokenizer-compat/tokenizer.json` if needed.
pub(crate) fn copy_support_files_with_compat(
    model_dir: &Path,
    out_dir: &Path,
) -> Result<Vec<String>> {
    let mut copied = copy_hf_aux_files(model_dir, out_dir)?;
    if !out_dir.join("tokenizer.json").is_file() {
        let compat = model_dir.join("tokenizer-compat").join("tokenizer.json");
        if compat.is_file() {
            let bytes = fs::read(&compat)?;
            fs::write(out_dir.join("tokenizer.json"), &bytes)?;
            copied.push("tokenizer.json".to_string());
        }
    }
    Ok(copied)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e8m0_to_fp32_matches_exact_ieee_powers_of_two() {
        let bytes = e8m0_to_fp32_bytes(&[0, 1, 126, 127, 128, 254, 255]);
        let vals: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(vals[0].to_bits(), 1u32 << 22); // 2^-127
        assert_eq!(vals[1], 2.0f32.powi(-126));
        assert_eq!(vals[2], 0.5);
        assert_eq!(vals[3], 1.0);
        assert_eq!(vals[4], 2.0);
        assert_eq!(vals[5], 2.0f32.powi(127));
        assert!(vals[6].is_nan());
    }
}
