// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.1.0 — Pure-Rust AWQ / GPTQ / Compressed-Tensors W4A16 & W8A16 `.1cw` Packer.
// Unpacks HuggingFace INT32/I8 checkpoints into canonical ROW_MAJOR (and optional bit-exact SM70
// AWQ_QPN matching `csrc/sm70/kernels/gemm/wna16_common.cuh`) with TP row/col sharding.

use std::fs;
use std::path::Path;

use anyhow::{Result, bail};
use serde_json::Value;

use crate::gguf_dequant::f16_to_f32;
use crate::onecw_writer::OnecwWriter;
use crate::pack_ops::deinterleave_q_and_gate;
pub use crate::pack_wna16_pack::pack_wna16_to_onecw;
use crate::pack_wna16_unpack::{
    bytes_to_u16s, u16s_to_bytes, unpack_awq, unpack_ct_int8, unpack_ct_packed, unpack_gptq,
};
use crate::source::{SourceDtype, WeightSource};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wna16Method {
    Awq,
    Gptq,
    CompressedTensors,
}

impl Wna16Method {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Awq => "awq",
            Self::Gptq => "gptq",
            Self::CompressedTensors => "compressed_tensors_wna16",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Wna16Config {
    pub method: Wna16Method,
    pub bits: usize,
    pub group_size: i32,
    pub has_zero_point: bool,
    /// AutoGPTQ stores `qzeros = z - 1` (`gptq_zero_offset = 1`); AWQ / GPTQ-v2 / CT use `0`.
    pub gptq_zero_offset: u8,
}

/// Canonical ROW_MAJOR WNA16 weight matching `csrc/sm70/kernels/gemm/wna16_common.cuh`.
#[derive(Debug, Clone)]
pub struct Wna16Linear {
    /// `bits==4`: `[N, K/2]` uint8 (low nibble=2j, high nibble=2j+1); `bits==8`: `[N, K]` uint8.
    pub qweight: Vec<u8>,
    /// Row-major `[N, num_groups]` IEEE 754 FP16 bits.
    pub scales: Vec<u16>,
    /// Optional row-major `[N, num_groups]` IEEE 754 FP16 zero-points (present iff asymmetric).
    pub qzeros: Option<Vec<u16>>,
    pub n: usize,
    pub k: usize,
    pub bits: usize,
    pub group_size: i32,
    pub dtype_str: &'static str,
}

impl Wna16Linear {
    #[inline]
    pub fn eff_group_size(&self) -> usize {
        if self.group_size <= 0 {
            self.k
        } else {
            self.group_size as usize
        }
    }

    #[inline]
    pub fn num_groups(&self) -> usize {
        self.k / self.eff_group_size()
    }

    #[inline]
    pub fn row_qbytes(&self) -> usize {
        if self.bits == 4 { self.k / 2 } else { self.k }
    }

    pub fn slice_rows(&self, start: usize, count: usize) -> Result<Self> {
        if start + count > self.n {
            bail!(
                "WNA16 row slice [{start}..{}) out of bounds (n={})",
                start + count,
                self.n
            );
        }
        let (rb, ng) = (self.row_qbytes(), self.num_groups());
        Ok(Self {
            qweight: self.qweight[start * rb..(start + count) * rb].to_vec(),
            scales: self.scales[start * ng..(start + count) * ng].to_vec(),
            qzeros: self
                .qzeros
                .as_ref()
                .map(|z| z[start * ng..(start + count) * ng].to_vec()),
            n: count,
            k: self.k,
            bits: self.bits,
            group_size: self.group_size,
            dtype_str: self.dtype_str,
        })
    }

    pub fn deinterleave_q_and_gate(
        &self,
        local_heads: usize,
        head_dim: usize,
    ) -> Result<(Self, Self)> {
        let (rb, ng) = (self.row_qbytes(), self.num_groups());
        let (qq, gq) = deinterleave_q_and_gate(&self.qweight, local_heads, head_dim, rb)?;
        let (qs_b, gs_b) =
            deinterleave_q_and_gate(&u16s_to_bytes(&self.scales), local_heads, head_dim, ng * 2)?;
        let (qz, gz) = match &self.qzeros {
            Some(z) => {
                let (a, b) =
                    deinterleave_q_and_gate(&u16s_to_bytes(z), local_heads, head_dim, ng * 2)?;
                (Some(bytes_to_u16s(&a)), Some(bytes_to_u16s(&b)))
            }
            None => (None, None),
        };
        let n_half = local_heads * head_dim;
        Ok((
            Self {
                qweight: qq,
                scales: bytes_to_u16s(&qs_b),
                qzeros: qz,
                n: n_half,
                k: self.k,
                bits: self.bits,
                group_size: self.group_size,
                dtype_str: self.dtype_str,
            },
            Self {
                qweight: gq,
                scales: bytes_to_u16s(&gs_b),
                qzeros: gz,
                n: n_half,
                k: self.k,
                bits: self.bits,
                group_size: self.group_size,
                dtype_str: self.dtype_str,
            },
        ))
    }

    /// Column-slices along `K`; returns `Ok(None)` if `group_size > 0` does not divide the shard.
    pub fn slice_cols(&self, col_start: usize, col_count: usize) -> Result<Option<Self>> {
        if col_start + col_count > self.k {
            bail!(
                "WNA16 col slice [{col_start}..{}) out of bounds (k={})",
                col_start + col_count,
                self.k
            );
        }
        if self.bits == 4 && (!col_start.is_multiple_of(2) || !col_count.is_multiple_of(2)) {
            return Ok(None);
        }
        let (g_start, g_count, new_gs) = if self.group_size <= 0 {
            (0usize, 1usize, -1i32)
        } else {
            let gs = self.group_size as usize;
            if !col_start.is_multiple_of(gs) || !col_count.is_multiple_of(gs) {
                return Ok(None);
            }
            (col_start / gs, col_count / gs, self.group_size)
        };
        let src_rb = self.row_qbytes();
        let dst_rb = if self.bits == 4 {
            col_count / 2
        } else {
            col_count
        };
        let col_boff = if self.bits == 4 {
            col_start / 2
        } else {
            col_start
        };
        let src_ng = self.num_groups();
        let mut qw = Vec::with_capacity(self.n * dst_rb);
        let mut sc = Vec::with_capacity(self.n * g_count);
        let mut qz = self
            .qzeros
            .as_ref()
            .map(|_| Vec::with_capacity(self.n * g_count));
        for r in 0..self.n {
            qw.extend_from_slice(
                &self.qweight[r * src_rb + col_boff..r * src_rb + col_boff + dst_rb],
            );
            sc.extend_from_slice(
                &self.scales[r * src_ng + g_start..r * src_ng + g_start + g_count],
            );
            if let (Some(dst_z), Some(src_z)) = (qz.as_mut(), self.qzeros.as_ref()) {
                dst_z.extend_from_slice(
                    &src_z[r * src_ng + g_start..r * src_ng + g_start + g_count],
                );
            }
        }
        Ok(Some(Self {
            qweight: qw,
            scales: sc,
            qzeros: qz,
            n: self.n,
            k: col_count,
            bits: self.bits,
            group_size: new_gs,
            dtype_str: self.dtype_str,
        }))
    }
}

pub fn concat_wna16(parts: &[&Wna16Linear]) -> Result<Wna16Linear> {
    let f = parts[0];
    let mut n = 0usize;
    let mut qw = Vec::new();
    let mut sc = Vec::new();
    let mut qz = f.qzeros.as_ref().map(|_| Vec::new());
    for p in parts {
        if p.k != f.k
            || p.bits != f.bits
            || p.group_size != f.group_size
            || p.dtype_str != f.dtype_str
            || p.qzeros.is_some() != f.qzeros.is_some()
        {
            bail!("incompatible WNA16 parts for row concatenation");
        }
        n += p.n;
        qw.extend_from_slice(&p.qweight);
        sc.extend_from_slice(&p.scales);
        if let (Some(dst_z), Some(src_z)) = (qz.as_mut(), p.qzeros.as_ref()) {
            dst_z.extend_from_slice(src_z);
        }
    }
    Ok(Wna16Linear {
        qweight: qw,
        scales: sc,
        qzeros: qz,
        n,
        k: f.k,
        bits: f.bits,
        group_size: f.group_size,
        dtype_str: f.dtype_str,
    })
}

pub type PrepackedWna16 = (Vec<u8>, Vec<u8>, Option<Vec<u8>>);

/// Bit-exact SM70 `ONECAT_LAYOUT_AWQ_QPN` CPU pre-pack matching `wna16_common.cuh`.
pub fn prepack_wna16_to_qpn(w: &Wna16Linear) -> Result<PrepackedWna16> {
    if !w.k.is_multiple_of(8) || !w.eff_group_size().is_multiple_of(8) {
        bail!(
            "AWQ_QPN prepack requires K % 8 == 0 and group_size % 8 == 0, got K={} gs={}",
            w.k,
            w.eff_group_size()
        );
    }
    let (k_chunks, ng) = (w.k / 8, w.num_groups());
    let mut dst_qw = vec![0u8; w.qweight.len()];
    for row in 0..w.n {
        let (tile, r) = (row >> 5, row & 31);
        let tile_start = tile << 5;
        let tile_rows = (w.n - tile_start).min(32);
        for kc in 0..k_chunks {
            let idx = tile_start * k_chunks + kc * tile_rows + r;
            if w.bits == 4 {
                let s = row * (w.k / 2) + kc * 4;
                let raw = u32::from_le_bytes([
                    w.qweight[s],
                    w.qweight[s + 1],
                    w.qweight[s + 2],
                    w.qweight[s + 3],
                ]);
                let qpn = (raw & 0x0000_000F)
                    | ((raw & 0x0000_0F00) >> 4)
                    | ((raw & 0x000F_0000) >> 8)
                    | ((raw & 0x0F00_0000) >> 12)
                    | ((raw & 0x0000_00F0) << 12)
                    | ((raw & 0x0000_F000) << 8)
                    | ((raw & 0x00F0_0000) << 4)
                    | (raw & 0xF000_0000);
                dst_qw[idx * 4..idx * 4 + 4].copy_from_slice(&qpn.to_le_bytes());
            } else {
                let s = row * w.k + kc * 8;
                dst_qw[idx * 8..idx * 8 + 8].copy_from_slice(&w.qweight[s..s + 8]);
            }
        }
    }
    let mut dst_sc = vec![0u8; w.n * ng * 2];
    for g in 0..ng {
        for row in 0..w.n {
            let d = (g * w.n + row) * 2;
            dst_sc[d..d + 2].copy_from_slice(&w.scales[row * ng + g].to_le_bytes());
        }
    }
    let dst_qz = w.qzeros.as_ref().map(|qz| {
        let mut out = vec![0u8; w.n * ng * 2];
        for g in 0..ng {
            for row in 0..w.n {
                let d = (g * w.n + row) * 2;
                out[d..d + 2].copy_from_slice(&qz[row * ng + g].to_le_bytes());
            }
        }
        out
    });
    Ok((dst_qw, dst_sc, dst_qz))
}

/// Exact CPU dequantizer for canonical ROW_MAJOR WNA16 (matches `wna16_common.cuh` math).
pub fn dequant_wna16_to_f32(w: &Wna16Linear) -> Vec<f32> {
    let (eff_gs, ng, rb) = (w.eff_group_size(), w.num_groups(), w.row_qbytes());
    let sym_zero = if w.bits == 4 { 8.0f32 } else { 128.0f32 };
    let mut out = vec![0.0f32; w.n * w.k];
    for r in 0..w.n {
        for c in 0..w.k {
            let q = if w.bits == 4 {
                let b = w.qweight[r * rb + (c / 2)];
                if (c & 1) == 0 {
                    (b & 0x0F) as f32
                } else {
                    (b >> 4) as f32
                }
            } else {
                w.qweight[r * rb + c] as f32
            };
            let g = c / eff_gs;
            let sc = f16_to_f32(w.scales[r * ng + g]);
            let zp = w
                .qzeros
                .as_ref()
                .map_or(sym_zero, |z| f16_to_f32(z[r * ng + g]));
            out[r * w.k + c] = sc * (q - zp);
        }
    }
    out
}

/// Detects AWQ / GPTQ / W4A16 / W8A16 (including Compressed-Tensors INT4/INT8 weight-only,
/// excluding NVFP4/FP8) from `config.json`.
pub fn detect_wna16_config(cfg_dir: &Path) -> Result<Option<Wna16Config>> {
    let cfg_path = cfg_dir.join("config.json");
    if !cfg_path.is_file() {
        return Ok(None);
    }
    let root: Value = serde_json::from_str(&fs::read_to_string(&cfg_path)?)?;
    Ok(detect_wna16_from_json(&root))
}

pub fn detect_wna16_from_json(root: &Value) -> Option<Wna16Config> {
    let text = root.get("text_config").unwrap_or(root);
    let qc = root
        .get("quantization_config")
        .or_else(|| text.get("quantization_config"))?;
    let qm = qc
        .get("quant_method")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    let fmt = qc
        .get("format")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    match qm.as_str() {
        "awq" => Some(Wna16Config {
            method: Wna16Method::Awq,
            bits: qc.get("bits").and_then(Value::as_u64).unwrap_or(4) as usize,
            group_size: qc.get("group_size").and_then(Value::as_i64).unwrap_or(128) as i32,
            has_zero_point: qc
                .get("zero_point")
                .and_then(Value::as_bool)
                .unwrap_or(true),
            gptq_zero_offset: 0,
        }),
        "gptq" => {
            let sym = qc.get("sym").and_then(Value::as_bool).unwrap_or(true);
            let cfmt = qc
                .get("checkpoint_format")
                .and_then(Value::as_str)
                .unwrap_or("gptq");
            Some(Wna16Config {
                method: Wna16Method::Gptq,
                bits: qc.get("bits").and_then(Value::as_u64).unwrap_or(4) as usize,
                group_size: qc.get("group_size").and_then(Value::as_i64).unwrap_or(128) as i32,
                has_zero_point: !sym,
                gptq_zero_offset: u8::from(!cfmt.eq_ignore_ascii_case("gptq_v2")),
            })
        }
        "w4a16" | "w8a16" => Some(Wna16Config {
            method: Wna16Method::CompressedTensors,
            bits: if qm == "w8a16" { 8 } else { 4 },
            group_size: qc.get("group_size").and_then(Value::as_i64).unwrap_or(128) as i32,
            has_zero_point: !qc.get("sym").and_then(Value::as_bool).unwrap_or(true),
            gptq_zero_offset: 0,
        }),
        "compressed-tensors" => {
            if fmt.contains("nvfp4")
                || fmt.contains("fp4")
                || fmt.contains("fp8")
                || fmt.contains("float")
            {
                return None;
            }
            let group = qc
                .get("config_groups")
                .and_then(Value::as_object)
                .and_then(|m| m.values().next());
            let weights = group
                .and_then(|g| g.get("weights"))
                .or_else(|| qc.get("weights"))?;
            if group
                .and_then(|g| g.get("input_activations"))
                .is_some_and(|a| !a.is_null())
            {
                return None;
            }
            let wtype = weights
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_ascii_lowercase();
            let bits = weights.get("num_bits").and_then(Value::as_u64).unwrap_or(0) as usize;
            if wtype != "int" || (bits != 4 && bits != 8) {
                return None;
            }
            let sym = weights
                .get("symmetric")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let strategy = weights
                .get("strategy")
                .and_then(Value::as_str)
                .unwrap_or("group");
            let gs = if strategy.eq_ignore_ascii_case("channel") {
                -1
            } else {
                weights
                    .get("group_size")
                    .and_then(Value::as_i64)
                    .unwrap_or(128) as i32
            };
            Some(Wna16Config {
                method: Wna16Method::CompressedTensors,
                bits,
                group_size: gs,
                has_zero_point: !sym,
                gptq_zero_offset: 0,
            })
        }
        _ => None,
    }
}

/// Extracts and canonicalizes one HF WNA16 projection into ROW_MAJOR `Wna16Linear`.
/// Returns `Ok(None)` if `{hf_prefix}` is stored as unquantized dense FP16/BF16/FP32.
pub fn extract_wna16_linear(
    src: &dyn WeightSource,
    hf_prefix: &str,
    cfg: &Wna16Config,
) -> Result<Option<Wna16Linear>> {
    if cfg.bits != 4 && cfg.bits != 8 {
        bail!(
            "unsupported WNA16 bits={} for '{hf_prefix}' (expected 4 or 8)",
            cfg.bits
        );
    }
    match cfg.method {
        Wna16Method::Awq => {
            if src.meta(&format!("{hf_prefix}.qweight")).is_none() {
                return Ok(None);
            }
            Ok(Some(unpack_awq(src, hf_prefix, cfg)?))
        }
        Wna16Method::Gptq => {
            if src.meta(&format!("{hf_prefix}.qweight")).is_none() {
                return Ok(None);
            }
            Ok(Some(unpack_gptq(src, hf_prefix, cfg)?))
        }
        Wna16Method::CompressedTensors => {
            if src.meta(&format!("{hf_prefix}.weight_packed")).is_some()
                && src.meta(&format!("{hf_prefix}.weight_scale")).is_some()
            {
                return Ok(Some(unpack_ct_packed(src, hf_prefix, cfg)?));
            }
            if let Some(wm) = src.meta(&format!("{hf_prefix}.weight"))
                && matches!(wm.dtype, SourceDtype::I8 | SourceDtype::U8)
                && src.meta(&format!("{hf_prefix}.weight_scale")).is_some()
            {
                return Ok(Some(unpack_ct_int8(src, hf_prefix, cfg)?));
            }
            Ok(None)
        }
    }
}

pub(crate) struct PreparedWna16 {
    pub(crate) dtype_str: &'static str,
    pub(crate) layout: &'static str,
    pub(crate) qw_shape: Vec<i64>,
    pub(crate) sc_shape: Vec<i64>,
    pub(crate) qw: Vec<u8>,
    pub(crate) sc: Vec<u8>,
    pub(crate) qz: Option<Vec<u8>>,
}

impl PreparedWna16 {
    pub(crate) fn build(w: &Wna16Linear, prepack_qpn: bool) -> Result<Self> {
        let ng = w.num_groups();
        let (layout, qw, sc, qz, sc_shape) =
            if prepack_qpn && w.k.is_multiple_of(8) && w.eff_group_size().is_multiple_of(8) {
                let (qw, sc, qz) = prepack_wna16_to_qpn(w)?;
                ("awq_qpn", qw, sc, qz, vec![ng as i64, w.n as i64])
            } else {
                (
                    "row_major",
                    w.qweight.clone(),
                    u16s_to_bytes(&w.scales),
                    w.qzeros.as_ref().map(|z| u16s_to_bytes(z)),
                    vec![w.n as i64, ng as i64],
                )
            };
        Ok(Self {
            dtype_str: w.dtype_str,
            layout,
            qw_shape: vec![w.n as i64, w.k as i64],
            sc_shape,
            qw,
            sc,
            qz,
        })
    }

    pub(crate) fn write_to(
        &self,
        writer: &mut OnecwWriter,
        prefix: &str,
        replicated: bool,
    ) -> Result<()> {
        let omit = replicated && writer.omits_replicated_bytes();
        let mut emit = |suf: &str, bytes: &[u8], dt: &str, shape: Vec<i64>| -> Result<()> {
            writer.add_tensor(
                format!("{prefix}.{suf}"),
                (!omit).then_some(bytes),
                dt,
                self.layout,
                shape,
                bytes.len() as u64,
                replicated,
                1.0,
                false,
            )
        };
        emit("qweight", &self.qw, self.dtype_str, self.qw_shape.clone())?;
        emit("scales", &self.sc, "fp16", self.sc_shape.clone())?;
        if let Some(ref qz) = self.qz {
            emit("qzeros", qz, "fp16", self.sc_shape.clone())?;
        }
        Ok(())
    }
}

pub(crate) fn emit_wna16(
    writer: &mut OnecwWriter,
    prefix: &str,
    w: &Wna16Linear,
    prepack_qpn: bool,
) -> Result<()> {
    PreparedWna16::build(w, prepack_qpn)?.write_to(writer, prefix, false)
}

#[path = "pack_wna16_moe.rs"]
pub(crate) mod moe;

#[cfg(test)]
#[path = "pack_wna16_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "pack_wna16_moe_tests.rs"]
mod moe_tests;
