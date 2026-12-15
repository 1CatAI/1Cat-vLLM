// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — .1cw v1 binary weight container format (80-byte fixed header + JSON manifest).

use std::fs::File;
use std::io::Read;
use std::path::Path;

use anyhow::{Context, Result, bail};
use onecat_ops::{OnecatDtype, OnecatGgmlType, OnecatQuantLayout};
use serde::{Deserialize, Serialize};

pub const ONECW_MAGIC: [u8; 8] = *b"1CW00001";
pub const ONECW_VERSION: u32 = 1;
pub const ONECW_HEADER_BYTES: u32 = 80;
pub const ONECW_DATA_ALIGN: u64 = 4096;
pub const ONECW_TENSOR_ALIGN: u64 = 256;

/// Bit flags stored in `OnecwHeader::flags`.
pub const ONECW_FLAG_REPLICATED_OMITTED: u32 = 1 << 0;
pub const ONECW_FLAG_QPN2_PREPACKED: u32 = 1 << 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OnecwHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub header_bytes: u32,
    pub manifest_offset: u64,
    pub manifest_bytes: u64,
    pub data_offset: u64,
    pub data_bytes: u64,
    pub manifest_fnv64: u64,
    pub rank: u32,
    pub world_size: u32,
    pub tp_size: u32,
    pub pp_size: u32,
    pub flags: u32,
    pub reserved: u32,
}

impl OnecwHeader {
    pub fn from_bytes(buf: &[u8; 80]) -> Result<Self> {
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&buf[0..8]);
        if magic != ONECW_MAGIC {
            bail!(
                "invalid .1cw magic: expected {:?}, got {:?}",
                ONECW_MAGIC,
                magic
            );
        }
        let read_u32 =
            |off: usize| u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
        let read_u64 = |off: usize| {
            u64::from_le_bytes([
                buf[off],
                buf[off + 1],
                buf[off + 2],
                buf[off + 3],
                buf[off + 4],
                buf[off + 5],
                buf[off + 6],
                buf[off + 7],
            ])
        };
        let version = read_u32(8);
        if version != ONECW_VERSION {
            bail!("unsupported .1cw version {version} (expected {ONECW_VERSION})");
        }
        let header_bytes = read_u32(12);
        if header_bytes != ONECW_HEADER_BYTES {
            bail!("invalid .1cw header_bytes {header_bytes} (expected {ONECW_HEADER_BYTES})");
        }
        let manifest_offset = read_u64(16);
        let manifest_bytes = read_u64(24);
        let data_offset = read_u64(32);
        let data_bytes = read_u64(40);
        let manifest_fnv64 = read_u64(48);
        let rank = read_u32(56);
        let world_size = read_u32(60);
        let tp_size = read_u32(64);
        let pp_size = read_u32(68);
        let flags = read_u32(72);
        let reserved = read_u32(76);

        if data_offset % ONECW_DATA_ALIGN != 0 {
            bail!(".1cw data_offset {data_offset} is not {ONECW_DATA_ALIGN}-byte aligned");
        }

        Ok(Self {
            magic,
            version,
            header_bytes,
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
            reserved,
        })
    }

    pub fn read_from<R: Read>(reader: &mut R) -> Result<Self> {
        let mut buf = [0u8; 80];
        reader.read_exact(&mut buf)?;
        Self::from_bytes(&buf)
    }

    /// Read only the fixed header and file length before workers enter TP collectives.
    pub(crate) fn open(path: &Path) -> Result<(File, Self)> {
        let mut file = File::open(path)
            .with_context(|| format!("failed to open .1cw shard {}", path.display()))?;
        let hdr = Self::read_from(&mut file)
            .with_context(|| format!("invalid .1cw header in {}", path.display()))?;
        let len = file.metadata()?.len();
        if hdr
            .manifest_offset
            .checked_add(hdr.manifest_bytes)
            .is_none_or(|end| end > len)
            || hdr
                .data_offset
                .checked_add(hdr.data_bytes)
                .is_none_or(|end| end > len)
        {
            bail!(
                "truncated .1cw shard {} ({len} bytes), re-copy or repack this shard",
                path.display()
            );
        }
        Ok((file, hdr))
    }

    pub fn to_bytes(&self) -> [u8; 80] {
        let mut buf = [0u8; 80];
        buf[0..8].copy_from_slice(&self.magic);
        buf[8..12].copy_from_slice(&self.version.to_le_bytes());
        buf[12..16].copy_from_slice(&self.header_bytes.to_le_bytes());
        buf[16..24].copy_from_slice(&self.manifest_offset.to_le_bytes());
        buf[24..32].copy_from_slice(&self.manifest_bytes.to_le_bytes());
        buf[32..40].copy_from_slice(&self.data_offset.to_le_bytes());
        buf[40..48].copy_from_slice(&self.data_bytes.to_le_bytes());
        buf[48..56].copy_from_slice(&self.manifest_fnv64.to_le_bytes());
        buf[56..60].copy_from_slice(&self.rank.to_le_bytes());
        buf[60..64].copy_from_slice(&self.world_size.to_le_bytes());
        buf[64..68].copy_from_slice(&self.tp_size.to_le_bytes());
        buf[68..72].copy_from_slice(&self.pp_size.to_le_bytes());
        buf[72..76].copy_from_slice(&self.flags.to_le_bytes());
        buf[76..80].copy_from_slice(&self.reserved.to_le_bytes());
        buf
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnecwTensorMeta {
    pub name: String,
    /// 256-byte aligned byte offset inside the VRAM Weight Arena.
    pub offset: u64,
    pub nbytes: u64,
    pub dtype: String,
    pub layout: String,
    pub shape: Vec<i64>,
    #[serde(default)]
    pub replicated: bool,
    #[serde(default)]
    pub fnv64: u64,
    /// Effective dequantization multiplier (e.g., 1.0 / weight_global_scale for CT NVFP4).
    #[serde(default = "default_one_f32")]
    pub global_scale: f32,
}

fn default_one_f32() -> f32 {
    1.0
}

impl OnecwTensorMeta {
    pub fn parse_dtype(&self) -> Result<OnecatDtype> {
        match self.dtype.to_ascii_lowercase().as_str() {
            "fp16" | "f16" | "float16" => Ok(OnecatDtype::ONECAT_DTYPE_FP16),
            "bf16" | "bfloat16" => Ok(OnecatDtype::ONECAT_DTYPE_BF16),
            "fp32" | "f32" | "float32" => Ok(OnecatDtype::ONECAT_DTYPE_FP32),
            "fp8_e4m3" | "f8_e4m3" | "float8_e4m3fn" => Ok(OnecatDtype::ONECAT_DTYPE_FP8_E4M3),
            "fp8_e5m2" | "f8_e5m2" | "float8_e5m2" => Ok(OnecatDtype::ONECAT_DTYPE_FP8_E5M2),
            "int8" | "i8" => Ok(OnecatDtype::ONECAT_DTYPE_INT8),
            "uint8" | "u8" => Ok(OnecatDtype::ONECAT_DTYPE_UINT8),
            "int32" | "i32" => Ok(OnecatDtype::ONECAT_DTYPE_INT32),
            "int64" | "i64" => Ok(OnecatDtype::ONECAT_DTYPE_INT64),
            "nvfp4" | "nvfp4_e2m1" => Ok(OnecatDtype::ONECAT_DTYPE_NVFP4_E2M1),
            "mxfp4" | "mxfp4_e2m1" => Ok(OnecatDtype::ONECAT_DTYPE_MXFP4_E2M1),
            "int4_awq" => Ok(OnecatDtype::ONECAT_DTYPE_INT4_AWQ),
            "int4_gptq" | "w4a16" => Ok(OnecatDtype::ONECAT_DTYPE_INT4_GPTQ),
            "w8a16" | "int8_w8a16" => Ok(OnecatDtype::ONECAT_DTYPE_W8A16),
            "gguf_raw" | "gguf_q4_0" | "gguf_q8_0" | "gguf_q2_k" | "gguf_q3_k" | "gguf_q4_k"
            | "gguf_q5_k" | "gguf_q6_k" | "gguf_iq2_xxs" | "gguf_iq2_xs" | "gguf_iq3_xxs"
            | "gguf_iq4_nl" | "gguf_iq3_s" | "gguf_iq2_s" | "gguf_iq4_xs" | "gguf_iq1_m" => {
                Ok(OnecatDtype::ONECAT_DTYPE_GGUF_RAW)
            }
            other => bail!("unknown .1cw tensor dtype '{other}' for {}", self.name),
        }
    }

    pub fn parse_ggml_type(&self) -> Option<OnecatGgmlType> {
        match self.dtype.to_ascii_lowercase().as_str() {
            "gguf_q4_0" => Some(OnecatGgmlType::ONECAT_GGML_Q4_0),
            "gguf_q8_0" => Some(OnecatGgmlType::ONECAT_GGML_Q8_0),
            "gguf_q2_k" => Some(OnecatGgmlType::ONECAT_GGML_Q2_K),
            "gguf_q3_k" => Some(OnecatGgmlType::ONECAT_GGML_Q3_K),
            "gguf_q4_k" => Some(OnecatGgmlType::ONECAT_GGML_Q4_K),
            "gguf_q5_k" => Some(OnecatGgmlType::ONECAT_GGML_Q5_K),
            "gguf_q6_k" => Some(OnecatGgmlType::ONECAT_GGML_Q6_K),
            "gguf_iq2_xxs" => Some(OnecatGgmlType::ONECAT_GGML_IQ2_XXS),
            "gguf_iq2_xs" => Some(OnecatGgmlType::ONECAT_GGML_IQ2_XS),
            "gguf_iq3_xxs" => Some(OnecatGgmlType::ONECAT_GGML_IQ3_XXS),
            "gguf_iq4_nl" => Some(OnecatGgmlType::ONECAT_GGML_IQ4_NL),
            "gguf_iq3_s" => Some(OnecatGgmlType::ONECAT_GGML_IQ3_S),
            "gguf_iq2_s" => Some(OnecatGgmlType::ONECAT_GGML_IQ2_S),
            "gguf_iq4_xs" => Some(OnecatGgmlType::ONECAT_GGML_IQ4_XS),
            "gguf_iq1_m" => Some(OnecatGgmlType::ONECAT_GGML_IQ1_M),
            _ => None,
        }
    }

    pub fn parse_layout(&self) -> Result<OnecatQuantLayout> {
        match self.layout.to_ascii_lowercase().as_str() {
            "row_major" | "" => Ok(OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR),
            "nvfp4_raw" => Ok(OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_RAW),
            "nvfp4_qpn2" => Ok(OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2),
            "nvfp4_turbomind" => Ok(OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_TURBOMIND),
            "fp8_block32" | "fp8_block128" | "fp8_block" => {
                Ok(OnecatQuantLayout::ONECAT_LAYOUT_FP8_BLOCK32)
            }
            "fp8_qpn8" => Ok(OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8),
            "mxfp4_v41" => Ok(OnecatQuantLayout::ONECAT_LAYOUT_MXFP4_V41),
            "awq_qpn" => Ok(OnecatQuantLayout::ONECAT_LAYOUT_AWQ_QPN),
            "marlin" => Ok(OnecatQuantLayout::ONECAT_LAYOUT_MARLIN),
            "gguf_native" => Ok(OnecatQuantLayout::ONECAT_LAYOUT_GGUF_NATIVE),
            other => bail!("unknown .1cw tensor layout '{other}' for {}", self.name),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnecwManifest {
    pub format: String,
    pub model_arch: String,
    pub rank: u32,
    pub world_size: u32,
    pub tp_size: u32,
    pub pp_size: u32,
    /// Total 256B-aligned VRAM Weight Arena size on this rank.
    pub arena_bytes: u64,
    /// Contiguous prefix [0..replicated_bytes) of the arena holding replicated tensors.
    #[serde(default)]
    pub replicated_bytes: u64,
    /// Arena byte offset where this file's data payload begins (0 on rank 0, replicated_bytes on ranks > 0 when omitted).
    #[serde(default)]
    pub file_data_offset_in_arena: u64,
    pub data_bytes: u64,
    pub tensors: Vec<OnecwTensorMeta>,
}

/// FNV-1a 64-bit hash (matches diw_format.hpp and pack_1cw.py).
pub fn fnv1a_64(data: &[u8]) -> u64 {
    let mut h: u64 = 14695981039346656037;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(1099511628211);
    }
    h
}

pub fn align_up(value: u64, align: u64) -> u64 {
    debug_assert!(align.is_power_of_two());
    (value + align - 1) & !(align - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_meta(dtype: &str, layout: &str) -> OnecwTensorMeta {
        OnecwTensorMeta {
            name: "t".to_string(),
            offset: 0,
            nbytes: 0,
            dtype: dtype.to_string(),
            layout: layout.to_string(),
            shape: vec![32, 256],
            replicated: false,
            fnv64: 0,
            global_scale: 1.0,
        }
    }

    #[test]
    fn parses_all_15_gguf_and_wna16_manifest_dtypes_and_layouts() {
        let gguf_cases = [
            ("gguf_q4_0", OnecatGgmlType::ONECAT_GGML_Q4_0),
            ("gguf_q8_0", OnecatGgmlType::ONECAT_GGML_Q8_0),
            ("gguf_q2_k", OnecatGgmlType::ONECAT_GGML_Q2_K),
            ("gguf_q3_k", OnecatGgmlType::ONECAT_GGML_Q3_K),
            ("gguf_q4_k", OnecatGgmlType::ONECAT_GGML_Q4_K),
            ("gguf_q5_k", OnecatGgmlType::ONECAT_GGML_Q5_K),
            ("gguf_q6_k", OnecatGgmlType::ONECAT_GGML_Q6_K),
            ("gguf_iq2_xxs", OnecatGgmlType::ONECAT_GGML_IQ2_XXS),
            ("gguf_iq2_xs", OnecatGgmlType::ONECAT_GGML_IQ2_XS),
            ("gguf_iq3_xxs", OnecatGgmlType::ONECAT_GGML_IQ3_XXS),
            ("gguf_iq4_nl", OnecatGgmlType::ONECAT_GGML_IQ4_NL),
            ("gguf_iq3_s", OnecatGgmlType::ONECAT_GGML_IQ3_S),
            ("gguf_iq2_s", OnecatGgmlType::ONECAT_GGML_IQ2_S),
            ("gguf_iq4_xs", OnecatGgmlType::ONECAT_GGML_IQ4_XS),
            ("gguf_iq1_m", OnecatGgmlType::ONECAT_GGML_IQ1_M),
        ];
        for (dt, expected) in gguf_cases {
            let m = dummy_meta(dt, "gguf_native");
            assert_eq!(m.parse_dtype().unwrap(), OnecatDtype::ONECAT_DTYPE_GGUF_RAW);
            assert_eq!(m.parse_ggml_type(), Some(expected));
            assert_eq!(
                m.parse_layout().unwrap(),
                OnecatQuantLayout::ONECAT_LAYOUT_GGUF_NATIVE
            );
        }
        assert_eq!(
            dummy_meta("int4_awq", "awq_qpn").parse_dtype().unwrap(),
            OnecatDtype::ONECAT_DTYPE_INT4_AWQ
        );
        assert_eq!(
            dummy_meta("int4_gptq", "row_major").parse_dtype().unwrap(),
            OnecatDtype::ONECAT_DTYPE_INT4_GPTQ
        );
        assert_eq!(
            dummy_meta("w8a16", "row_major").parse_dtype().unwrap(),
            OnecatDtype::ONECAT_DTYPE_W8A16
        );
        assert_eq!(dummy_meta("fp16", "row_major").parse_ggml_type(), None);
    }
}
