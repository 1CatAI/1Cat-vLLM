// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Pure-Rust FP8 E4M3FN / NVFP4 E2M1 / QPN2 packing math,
// row/head de-interleaving helpers, and HuggingFace metadata file propagation.

use std::fs;
use std::path::Path;

use anyhow::{Context, Result, bail};

use crate::gguf_dequant::{bf16_to_f32, f16_to_f32, f32_to_f16};
use crate::safetensors::{bf16_to_fp16_vec, f32_to_fp16_vec};
use crate::source::{SourceDtype, WeightSource};

/// Exact NVFP4 E2M1 4-bit code lookup table matching `pack_1cw.py` and SM70 kernels.
pub const NVFP4_E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Standard HuggingFace / Mistral metadata and tokenizer files copied alongside packed `.1cw` shards.
pub const HF_AUX_FILES: &[&str] = &[
    "config.json",
    "params.json",
    "tekken.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "chat_template.jinja",
    "added_tokens.json",
    "preprocessor_config.json",
    "README.md",
    "LICENSE.md",
];

/// Exact OCP FP8 E4M3FN (`torch.float8_e4m3fn`) -> IEEE 754 binary32 conversion.
#[inline]
pub fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = ((b & 0x80) as u32) << 24;
    let exp = (b >> 3) & 0x0F;
    let man = b & 0x07;
    if exp == 0x0F && man == 0x07 {
        return f32::from_bits(sign | 0x7FC0_0000);
    }
    if exp == 0 {
        if man == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal: (-1)^s * man * 2^-9
        let val = (man as f32) * f32::from_bits((127 - 9) << 23);
        return if (b & 0x80) != 0 { -val } else { val };
    }
    let f32_exp = ((exp as u32) + 120) << 23;
    let f32_man = (man as u32) << 20;
    f32::from_bits(sign | f32_exp | f32_man)
}

/// Exact IEEE 754 binary32 -> OCP FP8 E4M3FN with round-to-nearest-even and sat-finite clamp.
#[inline]
pub fn f32_to_fp8_e4m3(x: f32) -> u8 {
    let bits = x.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let abs_bits = bits & 0x7FFF_FFFF;
    if abs_bits > 0x7F80_0000 {
        return sign | 0x7F; // NaN
    }
    let abs_x = f32::from_bits(abs_bits);
    if abs_x >= 448.0 {
        return sign | 0x7E; // Max finite E4M3FN = 448.0
    }
    if abs_x == 0.0 {
        return sign;
    }
    let exp = ((abs_bits >> 23) & 0xFF) as i32 - 127;
    let frac = abs_bits & 0x007F_FFFF;

    if exp >= -6 {
        let rem = frac & 0x000F_FFFF;
        let lsb = (frac >> 20) & 1;
        let round_inc = u32::from(rem > 0x0008_0000 || (rem == 0x0008_0000 && lsb == 1));
        let mut m3 = (frac >> 20) + round_inc;
        let mut e4 = (exp + 7) as u32;
        if m3 == 8 {
            m3 = 0;
            e4 += 1;
        }
        if e4 > 15 || (e4 == 15 && m3 >= 7) {
            return sign | 0x7E;
        }
        return sign | ((e4 as u8) << 3) | (m3 as u8);
    }

    if exp < -10 {
        return sign;
    }
    let sig = 0x0080_0000 | frac;
    let shift = (14 - exp) as u32; // in 21..=24
    let quot = sig >> shift;
    let rem = sig & ((1u32 << shift) - 1);
    let half = 1u32 << (shift - 1);
    let lsb = quot & 1;
    let round_inc = u32::from(rem > half || (rem == half && lsb == 1));
    sign | ((quot + round_inc) as u8)
}

/// Multiplies every OCP FP8 E4M3FN scale byte in-place by `ratio` in FP32 and re-encodes.
pub fn rescale_fp8_e4m3_inplace(scales: &mut [u8], ratio: f32) {
    for b in scales.iter_mut() {
        let v = fp8_e4m3_to_f32(*b) * ratio;
        *b = f32_to_fp8_e4m3(v);
    }
}

/// Exact CPU NVFP4 E2M1 + group-16 FP8 E4M3FN dequantization -> little-endian FP16 bytes `[n, k]`.
pub fn dequant_nvfp4_to_fp16(
    codes: &[u8],
    scales: &[u8],
    n: usize,
    k: usize,
    eff_scale: f32,
) -> Result<Vec<u8>> {
    if !k.is_multiple_of(16) {
        bail!("NVFP4 dequant requires K divisible by 16, got K={k}");
    }
    let k_half = k / 2;
    let k_groups = k / 16;
    if codes.len() != n * k_half {
        bail!(
            "NVFP4 codes byte length {} != expected {} ([{n}, {k_half}])",
            codes.len(),
            n * k_half
        );
    }
    if scales.len() != n * k_groups {
        bail!(
            "NVFP4 scales byte length {} != expected {} ([{n}, {k_groups}])",
            scales.len(),
            n * k_groups
        );
    }

    let mut out = vec![0u8; n * k * 2];
    for r in 0..n {
        let c_row = &codes[r * k_half..(r + 1) * k_half];
        let s_row = &scales[r * k_groups..(r + 1) * k_groups];
        let o_row = &mut out[r * k * 2..(r + 1) * k * 2];
        for (g, &s_byte) in s_row.iter().enumerate() {
            let sc = fp8_e4m3_to_f32(s_byte);
            let c_base = g * 8;
            let o_base = g * 32; // 16 fp16 values * 2 bytes
            for j in 0..8 {
                let byte = c_row[c_base + j];
                let v0 = (NVFP4_E2M1_LUT[(byte & 0x0F) as usize] * sc) * eff_scale;
                let v1 = (NVFP4_E2M1_LUT[((byte >> 4) & 0x0F) as usize] * sc) * eff_scale;
                o_row[o_base + j * 4..o_base + j * 4 + 2]
                    .copy_from_slice(&f32_to_f16(v0).to_le_bytes());
                o_row[o_base + j * 4 + 2..o_base + j * 4 + 4]
                    .copy_from_slice(&f32_to_f16(v1).to_le_bytes());
            }
        }
    }
    Ok(out)
}

/// Exact CPU QPN2 pre-pack matching `pack_1cw.py::qpn2_prepack_nvfp4` and `nvfp4_qpn2_sm70.cu`.
pub fn qpn2_prepack_nvfp4(
    raw_codes: &[u8],
    raw_scales: &[u8],
    n: usize,
    k: usize,
) -> Result<(Vec<u8>, Vec<u8>)> {
    if !n.is_multiple_of(32) || !k.is_multiple_of(16) {
        bail!("QPN2 prepack requires N%32==0 and K%16==0, got ({n}, {k})");
    }
    let k_half = k / 2;
    let k_groups = k / 16;
    if raw_codes.len() != n * k_half || raw_scales.len() != n * k_groups {
        bail!("QPN2 prepack buffer size mismatch for ({n}, {k})");
    }

    let col_from_lane: [usize; 32] = std::array::from_fn(|lane| {
        ((lane >> 2) & 3) * 8 + (lane & 3) + if (lane & 16) != 0 { 4 } else { 0 }
    });
    let logical_k: [usize; 16] = std::array::from_fn(|phys_k| {
        let local_k = phys_k & 7;
        (phys_k & 8) + ((local_k & 3) << 1) + (local_k >> 2)
    });

    let mut qpn2_codes = vec![0u8; raw_codes.len()];
    let mut qpn2_scales = vec![0u8; raw_scales.len()];
    let n_tiles = n / 32;

    for nt in 0..n_tiles {
        let n_base = nt * 32;
        for kt in 0..k_groups {
            let k_base_bytes = kt * 8;
            let dst_tile_c = (nt * k_groups + kt) * 32 * 8;
            let dst_tile_s = (nt * k_groups + kt) * 32;
            for lane in 0..32usize {
                let src_row = n_base + col_from_lane[lane];
                qpn2_scales[dst_tile_s + lane] = raw_scales[src_row * k_groups + kt];
                let src_c_off = src_row * k_half + k_base_bytes;
                let dst_c_off = dst_tile_c + lane * 8;
                for p_pair in 0..8usize {
                    let lk0 = logical_k[p_pair * 2];
                    let lk1 = logical_k[p_pair * 2 + 1];
                    let b0 = raw_codes[src_c_off + (lk0 >> 1)];
                    let nib0 = if (lk0 & 1) == 0 {
                        b0 & 0x0F
                    } else {
                        (b0 >> 4) & 0x0F
                    };
                    let b1 = raw_codes[src_c_off + (lk1 >> 1)];
                    let nib1 = if (lk1 & 1) == 0 {
                        b1 & 0x0F
                    } else {
                        (b1 >> 4) & 0x0F
                    };
                    qpn2_codes[dst_c_off + p_pair] = nib0 | (nib1 << 4);
                }
            }
        }
    }

    Ok((qpn2_codes, qpn2_scales))
}

/// Converts raw bytes of F16, BF16, or F32 into little-endian IEEE 754 FP16 bytes.
pub fn bytes_to_fp16(dtype: SourceDtype, raw: &[u8]) -> Result<Vec<u8>> {
    match dtype {
        SourceDtype::F16 => Ok(raw.to_vec()),
        SourceDtype::Bf16 => bf16_to_fp16_vec(raw),
        SourceDtype::F32 => f32_to_fp16_vec(raw),
        other => bail!("cannot convert dtype {:?} directly to FP16", other),
    }
}

/// Converts raw F16/BF16/F32 bytes to FP16 while folding a positive FP32 scalar `scale`.
pub fn bytes_to_fp16_scaled(dtype: SourceDtype, raw: &[u8], scale: f32) -> Result<Vec<u8>> {
    if (scale - 1.0).abs() <= 1e-6 || scale <= 0.0 {
        return bytes_to_fp16(dtype, raw);
    }
    let f32_bytes = bytes_to_f32(dtype, raw)?;
    let mut out = Vec::with_capacity(f32_bytes.len() / 2);
    for c in f32_bytes.as_chunks::<4>().0 {
        let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]) * scale;
        out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
    }
    Ok(out)
}

/// Converts raw bytes of F32, BF16, or F16 into little-endian IEEE 754 FP32 bytes.
pub fn bytes_to_f32(dtype: SourceDtype, raw: &[u8]) -> Result<Vec<u8>> {
    match dtype {
        SourceDtype::F32 => Ok(raw.to_vec()),
        SourceDtype::Bf16 => {
            if !raw.len().is_multiple_of(2) {
                bail!("BF16 byte len {} must be even", raw.len());
            }
            let mut out = Vec::with_capacity(raw.len() * 2);
            for c in raw.as_chunks::<2>().0 {
                let v = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        SourceDtype::F16 => {
            if !raw.len().is_multiple_of(2) {
                bail!("F16 byte len {} must be even", raw.len());
            }
            let mut out = Vec::with_capacity(raw.len() * 2);
            for c in raw.as_chunks::<2>().0 {
                let v = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        other => bail!("cannot convert dtype {:?} to FP32", other),
    }
}

/// Reads a scalar or 1D scale tensor (`F32`/`BF16`/`F16`) and returns its max finite element.
pub fn read_scalar_max_f32(src: &dyn WeightSource, key: &str) -> Result<f32> {
    let meta = src
        .meta(key)
        .ok_or_else(|| anyhow::anyhow!("scale tensor '{key}' not found"))?;
    let raw = src.read_tensor_vec(key)?;
    let f32_bytes = bytes_to_f32(meta.dtype, &raw)?;
    if f32_bytes.is_empty() {
        return Ok(1.0);
    }
    let mut best = f32::NEG_INFINITY;
    for c in f32_bytes.as_chunks::<4>().0 {
        let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        if v > best {
            best = v;
        }
    }
    Ok(if best.is_finite() { best } else { 1.0 })
}

/// De-interleaves `[local_heads, 2, head_dim, row_bytes]` into contiguous `(q, q_gate)` buffers.
pub fn deinterleave_q_and_gate(
    interleaved: &[u8],
    local_heads: usize,
    head_dim: usize,
    row_bytes: usize,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let block = head_dim
        .checked_mul(row_bytes)
        .ok_or_else(|| anyhow::anyhow!("q/gate block byte size overflow"))?;
    let expected = local_heads
        .checked_mul(2)
        .and_then(|v| v.checked_mul(block))
        .ok_or_else(|| anyhow::anyhow!("q/gate interleaved size overflow"))?;
    if interleaved.len() != expected {
        bail!(
            "q/gate deinterleave length mismatch: got {}, expected {expected} (heads={local_heads}, head_dim={head_dim}, row_bytes={row_bytes})",
            interleaved.len()
        );
    }
    let half_bytes = local_heads * block;
    let mut q_out = Vec::with_capacity(half_bytes);
    let mut g_out = Vec::with_capacity(half_bytes);
    for h in 0..local_heads {
        let base = h * 2 * block;
        q_out.extend_from_slice(&interleaved[base..base + block]);
        g_out.extend_from_slice(&interleaved[base + block..base + 2 * block]);
    }
    Ok((q_out, g_out))
}

/// Concatenates byte buffers along axis 0 into one contiguous vector.
pub fn concat_rows(parts: &[&[u8]]) -> Vec<u8> {
    let total: usize = parts.iter().map(|p| p.len()).sum();
    let mut out = Vec::with_capacity(total);
    for p in parts {
        out.extend_from_slice(p);
    }
    out
}

/// Infers the FP8 quantization block size along an axis of length `dim` with `s_dim` scale tiles.
/// Prefers standard power-of-two block sizes (`16/32/64/128/256`) matching `ceil(dim / b) == s_dim`
/// (mathematically unique whenever `s_dim >= 2`), falling back to `dim.div_ceil(s_dim).max(1)`.
#[inline]
pub fn infer_fp8_block_size(dim: usize, s_dim: usize) -> usize {
    if dim == 0 {
        return 1;
    }
    if s_dim <= 1 {
        return dim;
    }
    for cand in [128usize, 64, 32, 16, 256] {
        if dim.div_ceil(cand) == s_dim {
            return cand;
        }
    }
    dim.div_ceil(s_dim).max(1)
}

/// Dequantizes a block-scaled FP8 E4M3FN matrix `[rows, cols]` with FP32 `scale_inv` `[s_rows, s_cols]`
/// into contiguous FP16 bytes (used for tiny GDN `in_proj_ba` projections on FP8 checkpoints).
pub fn dequant_fp8_block_to_fp16(
    weight_fp8: &[u8],
    scale_inv_f32: &[u8],
    rows: usize,
    cols: usize,
    s_rows: usize,
    s_cols: usize,
) -> Result<Vec<u8>> {
    if s_rows == 0 || s_cols == 0 {
        bail!("FP8 block dequant requires nonzero scale dimensions");
    }
    if weight_fp8.len() != rows * cols || scale_inv_f32.len() != s_rows * s_cols * 4 {
        bail!("FP8 block dequant size mismatch");
    }
    let bn = infer_fp8_block_size(rows, s_rows);
    let bk = infer_fp8_block_size(cols, s_cols);
    let mut out = vec![0u8; rows * cols * 2];
    for r in 0..rows {
        let sr = (r / bn).min(s_rows - 1);
        for c in 0..cols {
            let sc_col = (c / bk).min(s_cols - 1);
            let s_off = (sr * s_cols + sc_col) * 4;
            let scale = f32::from_le_bytes([
                scale_inv_f32[s_off],
                scale_inv_f32[s_off + 1],
                scale_inv_f32[s_off + 2],
                scale_inv_f32[s_off + 3],
            ]);
            let w = fp8_e4m3_to_f32(weight_fp8[r * cols + c]) * scale;
            let o_off = (r * cols + c) * 2;
            out[o_off..o_off + 2].copy_from_slice(&f32_to_f16(w).to_le_bytes());
        }
    }
    Ok(out)
}

/// Copies available HuggingFace config/tokenizer files from `src_dir` into `dst_dir`.
/// Uses read+write instead of `fs::copy` so NAS/CIFS `0000` mode bits are never propagated to local NVMe.
pub fn copy_hf_aux_files(src_dir: &Path, dst_dir: &Path) -> Result<Vec<String>> {
    let mut copied = Vec::new();
    for &fname in HF_AUX_FILES {
        let src = src_dir.join(fname);
        if src.is_file() {
            let dst = dst_dir.join(fname);
            if src != dst {
                let bytes = fs::read(&src)
                    .with_context(|| format!("failed to read '{}'", src.display()))?;
                fs::write(&dst, &bytes)
                    .with_context(|| format!("failed to write '{}'", dst.display()))?;
            }
            copied.push(fname.to_string());
        }
    }
    Ok(copied)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp8_e4m3_roundtrips_all_256_codes_and_clamps_saturation() {
        for b in 0u8..=255 {
            let v = fp8_e4m3_to_f32(b);
            if (b & 0x7F) == 0x7F {
                assert!(v.is_nan(), "expected NaN for {b:#04x}");
                assert_eq!(f32_to_fp8_e4m3(v) & 0x7F, 0x7F);
            } else {
                let re = f32_to_fp8_e4m3(v);
                assert_eq!(re, b, "FP8 E4M3FN roundtrip failed for {b:#04x} (val={v})");
            }
        }
        assert_eq!(fp8_e4m3_to_f32(0x38), 1.0);
        assert_eq!(fp8_e4m3_to_f32(0x7E), 448.0);
        assert_eq!(f32_to_fp8_e4m3(1000.0), 0x7E);
        assert_eq!(f32_to_fp8_e4m3(-1000.0), 0xFE);
        assert_eq!(f32_to_fp8_e4m3(0.0), 0x00);
        assert_eq!(f32_to_fp8_e4m3(-0.0), 0x80);
    }

    #[test]
    fn nvfp4_dequant_and_deinterleave_match_reference() {
        // 2 rows x 16 cols: codes=[2, 8], scales=[2, 1]
        let mut codes = vec![0u8; 16];
        // Row 0: nibbles [2 (1.0), 4 (2.0)] repeated; scale = 0x38 (1.0), eff_scale = 0.5
        for b in &mut codes[0..8] {
            *b = 2u8 | (4u8 << 4);
        }
        // Row 1: nibbles [7 (6.0), 10 (-1.0)] repeated; scale = 0x40 (2.0), eff_scale = 0.5
        for b in &mut codes[8..16] {
            *b = 7u8 | (10u8 << 4);
        }
        let scales = vec![0x38u8, 0x40u8];
        let fp16 = dequant_nvfp4_to_fp16(&codes, &scales, 2, 16, 0.5).unwrap();
        let vals: Vec<f32> = fp16
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        for c in 0..8 {
            assert_eq!(vals[c * 2], 0.5);
            assert_eq!(vals[c * 2 + 1], 1.0);
            assert_eq!(vals[16 + c * 2], 6.0);
            assert_eq!(vals[16 + c * 2 + 1], -1.0);
        }

        // Deinterleave 2 heads, head_dim=2, row_bytes=2:
        // head0_q=[1,2,3,4], head0_g=[5,6,7,8], head1_q=[9,10,11,12], head1_g=[13,14,15,16]
        let interleaved: Vec<u8> = (1u8..=16).collect();
        let (q, g) = deinterleave_q_and_gate(&interleaved, 2, 2, 2).unwrap();
        assert_eq!(q, vec![1, 2, 3, 4, 9, 10, 11, 12]);
        assert_eq!(g, vec![5, 6, 7, 8, 13, 14, 15, 16]);
    }

    #[test]
    fn qpn2_prepack_preserves_dimensions_and_bijection() {
        let codes: Vec<u8> = (0..(32 * 8)).map(|i| (i & 0xFF) as u8).collect();
        let scales: Vec<u8> = (0..32u8).map(|i| 0x38 + (i % 8)).collect();
        let (qc, qs) = qpn2_prepack_nvfp4(&codes, &scales, 32, 16).unwrap();
        assert_eq!(qc.len(), codes.len());
        assert_eq!(qs.len(), scales.len());
        // Lane 0 maps to col 0; lane 16 maps to col 4.
        assert_eq!(qs[0], scales[0]);
        assert_eq!(qs[16], scales[4]);
    }

    #[test]
    fn infer_fp8_block_size_handles_ceil_div_and_partial_tails() {
        assert_eq!(infer_fp8_block_size(151_665, 1185), 128);
        assert_eq!(infer_fp8_block_size(192, 2), 128);
        assert_eq!(infer_fp8_block_size(48, 2), 32);
        assert_eq!(infer_fp8_block_size(256, 2), 128);
        assert_eq!(infer_fp8_block_size(128, 4), 32);
        assert_eq!(infer_fp8_block_size(128, 128), 1);
        assert_eq!(infer_fp8_block_size(96, 1), 96);

        // Partial tail: rows=192 with 128-row blocks -> rows 0..128 use scale 1.0, rows 128..192 use 2.0.
        let one = f32_to_fp8_e4m3(1.0);
        let w = vec![one; 192 * 16];
        let scales: Vec<u8> = [1.0f32, 2.0f32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let fp16 = dequant_fp8_block_to_fp16(&w, &scales, 192, 16, 2, 1).unwrap();
        let row_val = |r: usize| {
            let off = r * 16 * 2;
            f16_to_f32(u16::from_le_bytes([fp16[off], fp16[off + 1]]))
        };
        assert_eq!(row_val(0), 1.0);
        assert_eq!(row_val(127), 1.0);
        assert_eq!(row_val(128), 2.0);
        assert_eq!(row_val(191), 2.0);
    }
}
