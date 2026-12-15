// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Unified WeightSource abstraction, format detection,
// dtype geometry helpers, and bit-exact IEEE 754 FP16/BF16 converters.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use anyhow::{Context, Result, bail};
use onecat_ops::{OnecatDtype, OnecatGgmlType};

use crate::format::ONECW_MAGIC;

/// Detected on-disk model weight container format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SourceFormat {
    Onecw,
    Safetensors,
    Gguf,
}

impl SourceFormat {
    /// Detects the weight container format for a single file or model directory.
    pub fn detect(path: &Path) -> Result<Self> {
        if !path.exists() {
            bail!("weight path '{}' does not exist", path.display());
        }
        if path.is_file() {
            return detect_file(path);
        }
        if path.is_dir() {
            return detect_dir(path);
        }
        bail!(
            "unsupported weight path '{}' (neither regular file nor directory)",
            path.display()
        )
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Onecw => "1cw",
            Self::Safetensors => "safetensors",
            Self::Gguf => "gguf",
        }
    }
}

fn detect_file(path: &Path) -> Result<SourceFormat> {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    if name.ends_with(".1cw") {
        return Ok(SourceFormat::Onecw);
    }
    if name.ends_with(".safetensors") || name.ends_with(".safetensors.index.json") {
        return Ok(SourceFormat::Safetensors);
    }
    if name.ends_with(".gguf") {
        return Ok(SourceFormat::Gguf);
    }

    // Fallback: inspect leading magic bytes for extensionless files.
    let mut f = File::open(path)
        .with_context(|| format!("failed to open '{}' for format detection", path.display()))?;
    let mut magic = [0u8; 8];
    let n = f.read(&mut magic)?;
    if n >= 8 && magic == ONECW_MAGIC {
        return Ok(SourceFormat::Onecw);
    }
    if n >= 4 && &magic[0..4] == b"GGUF" {
        return Ok(SourceFormat::Gguf);
    }
    bail!(
        "could not detect weight format for file '{}': expected .1cw, .safetensors, or .gguf",
        path.display()
    )
}

fn detect_dir(dir: &Path) -> Result<SourceFormat> {
    if dir.join("rank0.1cw").is_file() {
        return Ok(SourceFormat::Onecw);
    }
    let mut has_onecw = false;
    let mut has_safetensors = dir.join("model.safetensors.index.json").is_file();
    let mut has_gguf = false;

    for entry in std::fs::read_dir(dir)
        .with_context(|| format!("failed to scan directory '{}'", dir.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
        if name.ends_with(".1cw") {
            has_onecw = true;
        } else if name.ends_with(".safetensors") || name.ends_with(".safetensors.index.json") {
            has_safetensors = true;
        } else if name.ends_with(".gguf") {
            has_gguf = true;
        }
    }

    if has_onecw {
        Ok(SourceFormat::Onecw)
    } else if has_safetensors {
        Ok(SourceFormat::Safetensors)
    } else if has_gguf {
        Ok(SourceFormat::Gguf)
    } else {
        bail!(
            "could not detect weight format in directory '{}': no .1cw, .safetensors, or .gguf files found",
            dir.display()
        )
    }
}

/// Logical tensor storage dtype across Safetensors, GGUF, and .1cw sources.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SourceDtype {
    F16,
    Bf16,
    F32,
    F64,
    Fp8E4m3,
    Fp8E5m2,
    /// One-byte exponent-only block scale, expanded by the consuming operator.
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
    Q4_0,
    Q8_0,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
    IQ2_XXS,
    IQ2_XS,
    IQ3_XXS,
    IQ4_NL,
    IQ3_S,
    IQ2_S,
    IQ4_XS,
    IQ1_M,
}

impl SourceDtype {
    /// Number of scalar elements represented by one contiguous storage block.
    #[inline]
    pub const fn block_elements(self) -> usize {
        match self {
            Self::F16
            | Self::Bf16
            | Self::F32
            | Self::F64
            | Self::Fp8E4m3
            | Self::Fp8E5m2
            | Self::Fp8E8m0
            | Self::Bool
            | Self::U8
            | Self::I8
            | Self::U16
            | Self::I16
            | Self::U32
            | Self::I32
            | Self::U64
            | Self::I64 => 1,
            Self::Q4_0 | Self::Q8_0 | Self::IQ4_NL => 32,
            Self::Q2_K
            | Self::Q3_K
            | Self::Q4_K
            | Self::Q5_K
            | Self::Q6_K
            | Self::IQ2_XXS
            | Self::IQ2_XS
            | Self::IQ3_XXS
            | Self::IQ3_S
            | Self::IQ2_S
            | Self::IQ4_XS
            | Self::IQ1_M => 256,
        }
    }

    /// Size in bytes of one storage block (`block_elements()` scalars).
    #[inline]
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Fp8E4m3 | Self::Fp8E5m2 | Self::Fp8E8m0 | Self::Bool | Self::U8 | Self::I8 => 1,
            Self::F16 | Self::Bf16 | Self::U16 | Self::I16 => 2,
            Self::F32 | Self::U32 | Self::I32 => 4,
            Self::F64 | Self::U64 | Self::I64 => 8,
            Self::Q4_0 | Self::IQ4_NL => 18,
            Self::Q8_0 => 34,
            Self::Q2_K => 84,
            Self::Q3_K | Self::IQ3_S => 110,
            Self::Q4_K => 144,
            Self::Q5_K => 176,
            Self::Q6_K => 210,
            Self::IQ2_XXS => 66,
            Self::IQ2_XS => 74,
            Self::IQ3_XXS => 98,
            Self::IQ2_S => 82,
            Self::IQ4_XS => 136,
            Self::IQ1_M => 56,
        }
    }

    /// Average bits per scalar element for this storage dtype.
    #[inline]
    pub const fn bits_per_weight(self) -> f32 {
        (self.block_bytes() * 8) as f32 / (self.block_elements() as f32)
    }

    /// Scalar byte width for unquantized dtypes, or `None` for block-quantized dtypes.
    #[inline]
    pub const fn element_bytes(self) -> Option<usize> {
        if self.block_elements() == 1 {
            Some(self.block_bytes())
        } else {
            None
        }
    }

    #[inline]
    pub const fn is_quantized(self) -> bool {
        self.block_elements() > 1
    }

    /// Computes exact byte width for `cols` contiguous elements along the innermost dimension.
    pub fn row_bytes(self, cols: usize) -> Result<usize> {
        let blk_elems = self.block_elements();
        if !cols.is_multiple_of(blk_elems) {
            bail!(
                "dtype {:?} requires innermost dimension divisible by {}, got {cols}",
                self,
                blk_elems
            );
        }
        let n_blocks = cols / blk_elems;
        n_blocks
            .checked_mul(self.block_bytes())
            .ok_or_else(|| anyhow::anyhow!("byte-size overflow for {cols} elements of {:?}", self))
    }

    /// Computes exact total byte size for a row-major tensor of `shape`.
    pub fn tensor_bytes(self, shape: &[usize]) -> Result<usize> {
        let Some(&inner) = shape.last() else {
            return match self.element_bytes() {
                Some(b) => Ok(b),
                None => bail!("quantized dtype {:?} cannot be a 0D scalar", self),
            };
        };
        let inner_bytes = self.row_bytes(inner)?;
        let mut outer = 1usize;
        for &d in &shape[..shape.len() - 1] {
            outer = outer
                .checked_mul(d)
                .ok_or_else(|| anyhow::anyhow!("tensor shape overflow for {:?}", shape))?;
        }
        outer
            .checked_mul(inner_bytes)
            .ok_or_else(|| anyhow::anyhow!("tensor byte-size overflow for {:?}", shape))
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "F16",
            Self::Bf16 => "BF16",
            Self::F32 => "F32",
            Self::F64 => "F64",
            Self::Fp8E4m3 => "F8_E4M3",
            Self::Fp8E5m2 => "F8_E5M2",
            Self::Fp8E8m0 => "F8_E8M0",
            Self::Bool => "BOOL",
            Self::U8 => "U8",
            Self::I8 => "I8",
            Self::U16 => "U16",
            Self::I16 => "I16",
            Self::U32 => "U32",
            Self::I32 => "I32",
            Self::U64 => "U64",
            Self::I64 => "I64",
            Self::Q4_0 => "Q4_0",
            Self::Q8_0 => "Q8_0",
            Self::Q2_K => "Q2_K",
            Self::Q3_K => "Q3_K",
            Self::Q4_K => "Q4_K",
            Self::Q5_K => "Q5_K",
            Self::Q6_K => "Q6_K",
            Self::IQ2_XXS => "IQ2_XXS",
            Self::IQ2_XS => "IQ2_XS",
            Self::IQ3_XXS => "IQ3_XXS",
            Self::IQ4_NL => "IQ4_NL",
            Self::IQ3_S => "IQ3_S",
            Self::IQ2_S => "IQ2_S",
            Self::IQ4_XS => "IQ4_XS",
            Self::IQ1_M => "IQ1_M",
        }
    }

    /// Canonical `.1cw` manifest dtype string (`"gguf_<name>"`) for native GGML quantized types.
    #[inline]
    pub const fn onecw_gguf_dtype_str(self) -> Option<&'static str> {
        match self {
            Self::Q4_0 => Some("gguf_q4_0"),
            Self::Q8_0 => Some("gguf_q8_0"),
            Self::Q2_K => Some("gguf_q2_k"),
            Self::Q3_K => Some("gguf_q3_k"),
            Self::Q4_K => Some("gguf_q4_k"),
            Self::Q5_K => Some("gguf_q5_k"),
            Self::Q6_K => Some("gguf_q6_k"),
            Self::IQ2_XXS => Some("gguf_iq2_xxs"),
            Self::IQ2_XS => Some("gguf_iq2_xs"),
            Self::IQ3_XXS => Some("gguf_iq3_xxs"),
            Self::IQ4_NL => Some("gguf_iq4_nl"),
            Self::IQ3_S => Some("gguf_iq3_s"),
            Self::IQ2_S => Some("gguf_iq2_s"),
            Self::IQ4_XS => Some("gguf_iq4_xs"),
            Self::IQ1_M => Some("gguf_iq1_m"),
            _ => None,
        }
    }

    /// Maps a native GGML quantized `SourceDtype` to the C ABI `OnecatGgmlType` enum.
    #[inline]
    pub const fn to_onecat_ggml_type(self) -> Option<OnecatGgmlType> {
        match self {
            Self::Q4_0 => Some(OnecatGgmlType::ONECAT_GGML_Q4_0),
            Self::Q8_0 => Some(OnecatGgmlType::ONECAT_GGML_Q8_0),
            Self::Q2_K => Some(OnecatGgmlType::ONECAT_GGML_Q2_K),
            Self::Q3_K => Some(OnecatGgmlType::ONECAT_GGML_Q3_K),
            Self::Q4_K => Some(OnecatGgmlType::ONECAT_GGML_Q4_K),
            Self::Q5_K => Some(OnecatGgmlType::ONECAT_GGML_Q5_K),
            Self::Q6_K => Some(OnecatGgmlType::ONECAT_GGML_Q6_K),
            Self::IQ2_XXS => Some(OnecatGgmlType::ONECAT_GGML_IQ2_XXS),
            Self::IQ2_XS => Some(OnecatGgmlType::ONECAT_GGML_IQ2_XS),
            Self::IQ3_XXS => Some(OnecatGgmlType::ONECAT_GGML_IQ3_XXS),
            Self::IQ4_NL => Some(OnecatGgmlType::ONECAT_GGML_IQ4_NL),
            Self::IQ3_S => Some(OnecatGgmlType::ONECAT_GGML_IQ3_S),
            Self::IQ2_S => Some(OnecatGgmlType::ONECAT_GGML_IQ2_S),
            Self::IQ4_XS => Some(OnecatGgmlType::ONECAT_GGML_IQ4_XS),
            Self::IQ1_M => Some(OnecatGgmlType::ONECAT_GGML_IQ1_M),
            _ => None,
        }
    }

    /// Maps an official GGML numeric type ID (`ggml_type`) to `SourceDtype`.
    #[inline]
    pub const fn from_ggml_id(id: u32) -> Option<Self> {
        match id {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::Q4_0),
            8 => Some(Self::Q8_0),
            10 => Some(Self::Q2_K),
            11 => Some(Self::Q3_K),
            12 => Some(Self::Q4_K),
            13 => Some(Self::Q5_K),
            14 => Some(Self::Q6_K),
            16 => Some(Self::IQ2_XXS),
            17 => Some(Self::IQ2_XS),
            18 => Some(Self::IQ3_XXS),
            20 => Some(Self::IQ4_NL),
            21 => Some(Self::IQ3_S),
            22 => Some(Self::IQ2_S),
            23 => Some(Self::IQ4_XS),
            24 => Some(Self::I8),
            25 => Some(Self::I16),
            26 => Some(Self::I32),
            27 => Some(Self::I64),
            28 => Some(Self::F64),
            29 => Some(Self::IQ1_M),
            30 => Some(Self::Bf16),
            _ => None,
        }
    }

    pub fn from_safetensors_str(s: &str) -> Result<Self> {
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

    pub const fn to_onecat_dtype(self) -> Option<OnecatDtype> {
        match self {
            Self::F16 => Some(OnecatDtype::ONECAT_DTYPE_FP16),
            Self::Bf16 => Some(OnecatDtype::ONECAT_DTYPE_BF16),
            Self::F32 => Some(OnecatDtype::ONECAT_DTYPE_FP32),
            Self::Fp8E4m3 => Some(OnecatDtype::ONECAT_DTYPE_FP8_E4M3),
            Self::Fp8E5m2 => Some(OnecatDtype::ONECAT_DTYPE_FP8_E5M2),
            Self::U8 => Some(OnecatDtype::ONECAT_DTYPE_UINT8),
            Self::I8 => Some(OnecatDtype::ONECAT_DTYPE_INT8),
            Self::I32 => Some(OnecatDtype::ONECAT_DTYPE_INT32),
            Self::I64 => Some(OnecatDtype::ONECAT_DTYPE_INT64),
            Self::Q4_0
            | Self::Q8_0
            | Self::Q2_K
            | Self::Q3_K
            | Self::Q4_K
            | Self::Q5_K
            | Self::Q6_K
            | Self::IQ2_XXS
            | Self::IQ2_XS
            | Self::IQ3_XXS
            | Self::IQ4_NL
            | Self::IQ3_S
            | Self::IQ2_S
            | Self::IQ4_XS
            | Self::IQ1_M => Some(OnecatDtype::ONECAT_DTYPE_GGUF_RAW),
            Self::Fp8E8m0
            | Self::F64
            | Self::Bool
            | Self::U16
            | Self::I16
            | Self::U32
            | Self::U64 => None,
        }
    }
}

/// Metadata for a single tensor in a `WeightSource`.
/// `shape` is normalized to standard row-major `[outer, ..., inner]` order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceTensorMeta {
    pub name: String,
    pub dtype: SourceDtype,
    pub shape: Vec<usize>,
    pub byte_len: usize,
}

impl SourceTensorMeta {
    pub fn num_elements(&self) -> usize {
        self.shape.iter().copied().product::<usize>()
    }

    pub fn inner_row_bytes(&self) -> Result<usize> {
        match self.shape.last() {
            Some(&cols) => self.dtype.row_bytes(cols),
            None => self.dtype.tensor_bytes(&[]),
        }
    }
}

/// Unified, thread-safe streaming reader over `.1cw`, Safetensors, or GGUF weights.
pub trait WeightSource: Send + Sync {
    fn format(&self) -> SourceFormat;
    fn tensor_names(&self) -> Vec<&str>;
    fn meta(&self, name: &str) -> Option<&SourceTensorMeta>;

    fn read_tensor_bytes(&self, name: &str, dst: &mut [u8]) -> Result<()>;

    fn read_tensor_vec(&self, name: &str) -> Result<Vec<u8>> {
        let meta = self
            .meta(name)
            .ok_or_else(|| anyhow::anyhow!("tensor '{name}' not found in weight source"))?;
        let mut buf = vec![0u8; meta.byte_len];
        self.read_tensor_bytes(name, &mut buf)?;
        Ok(buf)
    }

    /// Reads rows `[row_start .. row_start + row_count)` along axis 0 without loading the full tensor.
    fn read_row_slice(&self, name: &str, row_start: usize, row_count: usize) -> Result<Vec<u8>>;

    /// Reads columns `[col_start .. col_start + col_count)` along the innermost axis without loading
    /// the full tensor into host RAM.
    fn read_col_slice(&self, name: &str, col_start: usize, col_count: usize) -> Result<Vec<u8>>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_15_ggml_source_dtypes_have_exact_geometries_and_mappings() {
        let specs: [(u32, SourceDtype, usize, usize, OnecatGgmlType, &str); 15] = [
            (
                2,
                SourceDtype::Q4_0,
                32,
                18,
                OnecatGgmlType::ONECAT_GGML_Q4_0,
                "gguf_q4_0",
            ),
            (
                8,
                SourceDtype::Q8_0,
                32,
                34,
                OnecatGgmlType::ONECAT_GGML_Q8_0,
                "gguf_q8_0",
            ),
            (
                10,
                SourceDtype::Q2_K,
                256,
                84,
                OnecatGgmlType::ONECAT_GGML_Q2_K,
                "gguf_q2_k",
            ),
            (
                11,
                SourceDtype::Q3_K,
                256,
                110,
                OnecatGgmlType::ONECAT_GGML_Q3_K,
                "gguf_q3_k",
            ),
            (
                12,
                SourceDtype::Q4_K,
                256,
                144,
                OnecatGgmlType::ONECAT_GGML_Q4_K,
                "gguf_q4_k",
            ),
            (
                13,
                SourceDtype::Q5_K,
                256,
                176,
                OnecatGgmlType::ONECAT_GGML_Q5_K,
                "gguf_q5_k",
            ),
            (
                14,
                SourceDtype::Q6_K,
                256,
                210,
                OnecatGgmlType::ONECAT_GGML_Q6_K,
                "gguf_q6_k",
            ),
            (
                16,
                SourceDtype::IQ2_XXS,
                256,
                66,
                OnecatGgmlType::ONECAT_GGML_IQ2_XXS,
                "gguf_iq2_xxs",
            ),
            (
                17,
                SourceDtype::IQ2_XS,
                256,
                74,
                OnecatGgmlType::ONECAT_GGML_IQ2_XS,
                "gguf_iq2_xs",
            ),
            (
                18,
                SourceDtype::IQ3_XXS,
                256,
                98,
                OnecatGgmlType::ONECAT_GGML_IQ3_XXS,
                "gguf_iq3_xxs",
            ),
            (
                20,
                SourceDtype::IQ4_NL,
                32,
                18,
                OnecatGgmlType::ONECAT_GGML_IQ4_NL,
                "gguf_iq4_nl",
            ),
            (
                21,
                SourceDtype::IQ3_S,
                256,
                110,
                OnecatGgmlType::ONECAT_GGML_IQ3_S,
                "gguf_iq3_s",
            ),
            (
                22,
                SourceDtype::IQ2_S,
                256,
                82,
                OnecatGgmlType::ONECAT_GGML_IQ2_S,
                "gguf_iq2_s",
            ),
            (
                23,
                SourceDtype::IQ4_XS,
                256,
                136,
                OnecatGgmlType::ONECAT_GGML_IQ4_XS,
                "gguf_iq4_xs",
            ),
            (
                29,
                SourceDtype::IQ1_M,
                256,
                56,
                OnecatGgmlType::ONECAT_GGML_IQ1_M,
                "gguf_iq1_m",
            ),
        ];
        for (id, dt, blk_e, blk_b, ggml_ty, tag) in specs {
            assert_eq!(SourceDtype::from_ggml_id(id), Some(dt));
            assert_eq!(dt.block_elements(), blk_e);
            assert_eq!(dt.block_bytes(), blk_b);
            assert_eq!(dt.to_onecat_ggml_type(), Some(ggml_ty));
            assert_eq!(dt.onecw_gguf_dtype_str(), Some(tag));
            assert_eq!(
                dt.to_onecat_dtype(),
                Some(OnecatDtype::ONECAT_DTYPE_GGUF_RAW)
            );
            assert!(dt.is_quantized());
            assert_eq!(dt.tensor_bytes(&[4, blk_e * 2]).unwrap(), 4 * 2 * blk_b);
            assert!(dt.row_bytes(blk_e - 1).is_err());
        }
        assert_eq!(SourceDtype::from_ggml_id(999), None);
        assert_eq!(SourceDtype::F16.to_onecat_ggml_type(), None);
        assert_eq!(SourceDtype::F16.onecw_gguf_dtype_str(), None);
    }
}
