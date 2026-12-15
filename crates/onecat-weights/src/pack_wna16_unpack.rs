// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.1.0 — AWQ / GPTQ / Compressed-Tensors WNA16 bit-unpacking and
// offline `g_idx` canonicalization helpers for `pack_wna16.rs`.

use anyhow::{Context, Result, bail};

use crate::gguf_dequant::{f16_to_f32, f32_to_f16};
use crate::pack_ops::bytes_to_fp16;
use crate::pack_wna16::{Wna16Config, Wna16Linear};
use crate::source::{SourceDtype, WeightSource};

/// Maps logical AWQ 4-bit column `0..8` to its nibble position in the packed INT32 word.
pub(crate) const AWQ_REVERSE_ORDER: [usize; 8] = [0, 4, 1, 5, 2, 6, 3, 7];

pub(crate) fn unpack_awq(
    src: &dyn WeightSource,
    prefix: &str,
    cfg: &Wna16Config,
) -> Result<Wna16Linear> {
    if cfg.bits != 4 {
        bail!("AWQ packer currently requires bits=4 (got {})", cfg.bits);
    }
    let (qw_key, sc_key, qz_key) = (
        format!("{prefix}.qweight"),
        format!("{prefix}.scales"),
        format!("{prefix}.qzeros"),
    );
    let qw_m = src
        .meta(&qw_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{qw_key}'"))?;
    let sc_m = src
        .meta(&sc_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{sc_key}'"))?;
    if qw_m.shape.len() != 2 || sc_m.shape.len() != 2 {
        bail!(
            "AWQ '{prefix}' expected 2D qweight/scales, got {:?} / {:?}",
            qw_m.shape,
            sc_m.shape
        );
    }
    let (k, n_pack) = (qw_m.shape[0], qw_m.shape[1]);
    let n = n_pack * 8;
    let ng = sc_m.shape[0];
    let group_size = if ng <= 1 { -1 } else { (k / ng) as i32 };

    let qw_words = bytes_to_u32s(&src.read_tensor_vec(&qw_key)?);
    let mut q_nk = vec![0u8; n * (k / 2)];
    for ki in 0..k {
        for np in 0..n_pack {
            let word = qw_words[ki * n_pack + np];
            for (c, &rev) in AWQ_REVERSE_ORDER.iter().enumerate() {
                let nib = ((word >> (4 * rev)) & 0x0F) as u8;
                let row = np * 8 + c;
                let dst = row * (k / 2) + (ki / 2);
                if (ki & 1) == 0 {
                    q_nk[dst] = nib;
                } else {
                    q_nk[dst] |= nib << 4;
                }
            }
        }
    }

    let scales = transpose_u16(&read_fp16_u16s(src, &sc_key)?, ng, n);
    let qzeros = if cfg.has_zero_point && src.meta(&qz_key).is_some() {
        let qz_words = bytes_to_u32s(&src.read_tensor_vec(&qz_key)?);
        let mut z_tn = vec![0u16; n * ng];
        for g in 0..ng {
            for np in 0..n_pack {
                let word = qz_words[g * n_pack + np];
                for (c, &rev) in AWQ_REVERSE_ORDER.iter().enumerate() {
                    let z = ((word >> (4 * rev)) & 0x0F) as f32;
                    z_tn[(np * 8 + c) * ng + g] = f32_to_f16(z);
                }
            }
        }
        Some(z_tn)
    } else {
        None
    };

    Ok(Wna16Linear {
        qweight: q_nk,
        scales,
        qzeros,
        n,
        k,
        bits: 4,
        group_size,
        dtype_str: "int4_awq",
    })
}

pub(crate) fn unpack_gptq(
    src: &dyn WeightSource,
    prefix: &str,
    cfg: &Wna16Config,
) -> Result<Wna16Linear> {
    let (qw_key, sc_key, qz_key, gidx_key) = (
        format!("{prefix}.qweight"),
        format!("{prefix}.scales"),
        format!("{prefix}.qzeros"),
        format!("{prefix}.g_idx"),
    );
    let qw_m = src
        .meta(&qw_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{qw_key}'"))?;
    let sc_m = src
        .meta(&sc_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{sc_key}'"))?;
    if qw_m.shape.len() != 2 || sc_m.shape.len() != 2 {
        bail!(
            "GPTQ '{prefix}' expected 2D qweight/scales, got {:?} / {:?}",
            qw_m.shape,
            sc_m.shape
        );
    }
    let pack = 32 / cfg.bits;
    let mask = (1u32 << cfg.bits) - 1;
    let (k_pack, n) = (qw_m.shape[0], qw_m.shape[1]);
    let k = k_pack * pack;
    let ng = sc_m.shape[0];
    let group_size = if ng <= 1 { -1 } else { (k / ng) as i32 };

    let qw_words = bytes_to_u32s(&src.read_tensor_vec(&qw_key)?);
    let rb = if cfg.bits == 4 { k / 2 } else { k };
    let mut q_nk = vec![0u8; n * rb];
    for kp in 0..k_pack {
        for ni in 0..n {
            let word = qw_words[kp * n + ni];
            for j in 0..pack {
                let val = ((word >> (j * cfg.bits)) & mask) as u8;
                let ki = kp * pack + j;
                if cfg.bits == 4 {
                    let dst = ni * rb + (ki / 2);
                    if (ki & 1) == 0 {
                        q_nk[dst] = val;
                    } else {
                        q_nk[dst] |= val << 4;
                    }
                } else {
                    q_nk[ni * rb + ki] = val;
                }
            }
        }
    }

    let scales = transpose_u16(&read_fp16_u16s(src, &sc_key)?, ng, n);
    let qzeros = if cfg.has_zero_point && src.meta(&qz_key).is_some() {
        let qz_words = bytes_to_u32s(&src.read_tensor_vec(&qz_key)?);
        let n_pack = n / pack;
        let mut z_tn = vec![0u16; n * ng];
        for g in 0..ng {
            for np in 0..n_pack {
                let word = qz_words[g * n_pack + np];
                for j in 0..pack {
                    let z = ((word >> (j * cfg.bits)) & mask) + (cfg.gptq_zero_offset as u32);
                    z_tn[(np * pack + j) * ng + g] = f32_to_f16(z as f32);
                }
            }
        }
        Some(z_tn)
    } else {
        None
    };

    let mut lin = Wna16Linear {
        qweight: q_nk,
        scales,
        qzeros,
        n,
        k,
        bits: cfg.bits,
        group_size,
        dtype_str: if cfg.bits == 8 { "w8a16" } else { "int4_gptq" },
    };
    if src.meta(&gidx_key).is_some() {
        let g_idx: Vec<i32> = bytes_to_u32s(&src.read_tensor_vec(&gidx_key)?)
            .into_iter()
            .map(|u| u as i32)
            .collect();
        apply_g_idx_offline(&mut lin, &g_idx)?;
    }
    Ok(lin)
}

pub(crate) fn unpack_ct_packed(
    src: &dyn WeightSource,
    prefix: &str,
    cfg: &Wna16Config,
) -> Result<Wna16Linear> {
    let (qw_key, sc_key, qz_key, gidx_key) = (
        format!("{prefix}.weight_packed"),
        format!("{prefix}.weight_scale"),
        format!("{prefix}.weight_zero_point"),
        format!("{prefix}.weight_g_idx"),
    );
    let qw_m = src
        .meta(&qw_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{qw_key}'"))?;
    let sc_m = src
        .meta(&sc_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{sc_key}'"))?;
    if qw_m.shape.len() != 2 {
        bail!(
            "compressed-tensors '{qw_key}' (dtype={:?}) expected 2D shape, got {:?}",
            qw_m.dtype,
            qw_m.shape
        );
    }
    let pack = 32 / cfg.bits;
    let mask = (1u32 << cfg.bits) - 1;
    let (n, k_pack) = (qw_m.shape[0], qw_m.shape[1]);
    let k = k_pack * pack;
    let ws_key = format!("{prefix}.weight_shape");
    if let Some(ws_m) = src.meta(&ws_key)
        && ws_m.shape == [2]
        && ws_m.dtype == SourceDtype::I64
    {
        let raw_ws = src.read_tensor_vec(&ws_key)?;
        let dims: Vec<usize> = raw_ws
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| i64::from_le_bytes(*c) as usize)
            .collect();
        if dims.len() == 2 && (dims[0] != n || dims[1] != k) {
            bail!(
                "compressed-tensors '{qw_key}' unpacked shape [{n}, {k}] != weight_shape {dims:?}"
            );
        }
    }
    let ng = if sc_m.shape.len() == 2 {
        sc_m.shape[1]
    } else {
        1
    };
    if ng == 0 || (ng > 1 && !k.is_multiple_of(ng)) {
        bail!(
            "compressed-tensors '{sc_key}' (dtype={:?}, shape={:?}) incompatible with K={k}",
            sc_m.dtype,
            sc_m.shape
        );
    }
    let group_size = if ng <= 1 { -1 } else { (k / ng) as i32 };

    let qw_words = bytes_to_u32s(&src.read_tensor_vec(&qw_key)?);
    let rb = if cfg.bits == 4 { k / 2 } else { k };
    let mut q_nk = vec![0u8; n * rb];
    for ni in 0..n {
        for kp in 0..k_pack {
            let word = qw_words[ni * k_pack + kp];
            for j in 0..pack {
                let val = ((word >> (j * cfg.bits)) & mask) as u8;
                let ki = kp * pack + j;
                if cfg.bits == 4 {
                    let dst = ni * rb + (ki / 2);
                    if (ki & 1) == 0 {
                        q_nk[dst] = val;
                    } else {
                        q_nk[dst] |= val << 4;
                    }
                } else {
                    q_nk[ni * rb + ki] = val;
                }
            }
        }
    }

    let scales = read_fp16_u16s(src, &sc_key)?;
    let qzeros = if cfg.has_zero_point && src.meta(&qz_key).is_some() {
        Some(unpack_ct_zeros(src, &qz_key, n, ng, cfg.bits)?)
    } else {
        None
    };
    let mut lin = Wna16Linear {
        qweight: q_nk,
        scales,
        qzeros,
        n,
        k,
        bits: cfg.bits,
        group_size,
        dtype_str: if cfg.bits == 8 { "w8a16" } else { "int4_gptq" },
    };
    if src.meta(&gidx_key).is_some() {
        let g_idx: Vec<i32> = bytes_to_u32s(&src.read_tensor_vec(&gidx_key)?)
            .into_iter()
            .map(|u| u as i32)
            .collect();
        apply_g_idx_offline(&mut lin, &g_idx)?;
    }
    Ok(lin)
}

pub(crate) fn unpack_ct_int8(
    src: &dyn WeightSource,
    prefix: &str,
    cfg: &Wna16Config,
) -> Result<Wna16Linear> {
    let (w_key, sc_key, qz_key) = (
        format!("{prefix}.weight"),
        format!("{prefix}.weight_scale"),
        format!("{prefix}.weight_zero_point"),
    );
    let w_m = src
        .meta(&w_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{w_key}'"))?;
    let sc_m = src
        .meta(&sc_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{sc_key}'"))?;
    let (n, k) = (w_m.shape[0], w_m.shape[1]);
    let ng = if sc_m.shape.len() == 2 {
        sc_m.shape[1]
    } else {
        1
    };
    let group_size = if ng <= 1 { -1 } else { (k / ng) as i32 };

    let mut qweight = src.read_tensor_vec(&w_key)?;
    if w_m.dtype == SourceDtype::I8 {
        for b in &mut qweight {
            *b ^= 0x80; // signed i8 [-128..127] -> canonical u8b128 [0..255]
        }
    }
    let scales = read_fp16_u16s(src, &sc_key)?;
    let qzeros = if cfg.has_zero_point && src.meta(&qz_key).is_some() {
        Some(unpack_ct_zeros(src, &qz_key, n, ng, 8)?)
    } else {
        None
    };
    Ok(Wna16Linear {
        qweight,
        scales,
        qzeros,
        n,
        k,
        bits: 8,
        group_size,
        dtype_str: "w8a16",
    })
}

fn unpack_ct_zeros(
    src: &dyn WeightSource,
    key: &str,
    n: usize,
    ng: usize,
    bits: usize,
) -> Result<Vec<u16>> {
    let zm = src
        .meta(key)
        .ok_or_else(|| anyhow::anyhow!("missing '{key}'"))?;
    let raw = src.read_tensor_vec(key)?;
    if matches!(zm.dtype, SourceDtype::I32 | SourceDtype::U32) {
        let (pack, mask) = (32 / bits, (1u32 << bits) - 1);
        let words = bytes_to_u32s(&raw);
        let mut out = vec![0u16; n * ng];
        for np in 0..(n / pack) {
            for g in 0..ng {
                let w = words[np * ng + g];
                for j in 0..pack {
                    out[(np * pack + j) * ng + g] = f32_to_f16(((w >> (j * bits)) & mask) as f32);
                }
            }
        }
        return Ok(out);
    }
    match zm.dtype {
        SourceDtype::U8 => Ok(raw.into_iter().map(|b| f32_to_f16(b as f32)).collect()),
        SourceDtype::I8 => Ok(raw
            .into_iter()
            .map(|b| f32_to_f16((b as i8) as f32 + 128.0))
            .collect()),
        _ => Ok(bytes_to_u16s(&bytes_to_fp16(zm.dtype, &raw)?)),
    }
}

/// Offline `g_idx` canonicalization eliminating runtime `act_order` scatter overhead:
/// 1. Monotonic `g_idx[k] == k / gs`: bit-exact no-op.
/// 2. Block-constant `g_idx` (group permutation): bit-exact `scales`/`qzeros` permutation.
/// 3. Arbitrary `desc_act` `g_idx`: exact FP32 dequant + contiguous group re-quantization.
fn apply_g_idx_offline(w: &mut Wna16Linear, g_idx: &[i32]) -> Result<()> {
    if g_idx.len() != w.k || w.group_size <= 0 {
        return Ok(());
    }
    let (gs, ng) = (w.group_size as usize, w.num_groups());
    if g_idx
        .iter()
        .enumerate()
        .all(|(ki, &g)| g as usize == ki / gs)
    {
        return Ok(());
    }
    let is_block_const = (0..ng).all(|c| {
        let g0 = g_idx[c * gs];
        g0 >= 0 && (g0 as usize) < ng && (0..gs).all(|r| g_idx[c * gs + r] == g0)
    });
    if is_block_const {
        let mut new_sc = vec![0u16; w.n * ng];
        let mut new_qz = w.qzeros.as_ref().map(|_| vec![0u16; w.n * ng]);
        for row in 0..w.n {
            for c in 0..ng {
                let src_g = g_idx[c * gs] as usize;
                new_sc[row * ng + c] = w.scales[row * ng + src_g];
                if let (Some(dst_z), Some(src_z)) = (new_qz.as_mut(), w.qzeros.as_ref()) {
                    dst_z[row * ng + c] = src_z[row * ng + src_g];
                }
            }
        }
        w.scales = new_sc;
        w.qzeros = new_qz;
        return Ok(());
    }

    let rb = w.row_qbytes();
    let max_q = ((1usize << w.bits) - 1) as f32;
    let sym_zero = if w.bits == 4 { 8.0f32 } else { 128.0f32 };
    let sym_max = sym_zero - 1.0;
    let mut new_qw = vec![0u8; w.qweight.len()];
    let mut new_sc = vec![0u16; w.n * ng];
    let mut new_qz = w.qzeros.as_ref().map(|_| vec![0u16; w.n * ng]);
    let mut vals = vec![0.0f32; gs];

    for row in 0..w.n {
        for c in 0..ng {
            let k0 = c * gs;
            for (j, slot) in vals.iter_mut().enumerate() {
                let ki = k0 + j;
                let g = (g_idx[ki] as usize).min(ng - 1);
                let q = if w.bits == 4 {
                    let b = w.qweight[row * rb + (ki / 2)];
                    if (ki & 1) == 0 {
                        (b & 0x0F) as f32
                    } else {
                        (b >> 4) as f32
                    }
                } else {
                    w.qweight[row * rb + ki] as f32
                };
                let sc = f16_to_f32(w.scales[row * ng + g]);
                let zp = w
                    .qzeros
                    .as_ref()
                    .map_or(sym_zero, |z| f16_to_f32(z[row * ng + g]));
                *slot = sc * (q - zp);
            }
            let (scale, zp) = if new_qz.is_some() {
                let mn = vals.iter().copied().fold(0.0f32, f32::min);
                let mx = vals.iter().copied().fold(0.0f32, f32::max);
                let sc = ((mx - mn) / max_q).max(1e-8);
                (sc, (-mn / sc).round().clamp(0.0, max_q))
            } else {
                let amax = vals.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                ((amax / sym_max).max(1e-8), sym_zero)
            };
            let sc_h = f32_to_f16(scale);
            let eff_sc = f16_to_f32(sc_h).max(1e-8);
            new_sc[row * ng + c] = sc_h;
            if let Some(ref mut dst_z) = new_qz {
                dst_z[row * ng + c] = f32_to_f16(zp);
            }
            for (j, &val) in vals.iter().enumerate() {
                let q = (val / eff_sc + zp).round().clamp(0.0, max_q) as u8;
                let ki = k0 + j;
                if w.bits == 4 {
                    let dst = row * rb + (ki / 2);
                    if (ki & 1) == 0 {
                        new_qw[dst] = q;
                    } else {
                        new_qw[dst] |= q << 4;
                    }
                } else {
                    new_qw[row * rb + ki] = q;
                }
            }
        }
    }
    w.qweight = new_qw;
    w.scales = new_sc;
    w.qzeros = new_qz;
    Ok(())
}

fn read_fp16_u16s(src: &dyn WeightSource, key: &str) -> Result<Vec<u16>> {
    let m = src
        .meta(key)
        .ok_or_else(|| anyhow::anyhow!("missing '{key}'"))?;
    let fp16 = bytes_to_fp16(m.dtype, &src.read_tensor_vec(key)?).with_context(|| {
        format!(
            "failed to convert WNA16 tensor '{key}' (dtype={:?}, shape={:?}) to FP16",
            m.dtype, m.shape
        )
    })?;
    Ok(bytes_to_u16s(&fp16))
}
fn transpose_u16(src: &[u16], rows: usize, cols: usize) -> Vec<u16> {
    let mut dst = vec![0u16; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
    dst
}
pub(crate) fn bytes_to_u32s(raw: &[u8]) -> Vec<u32> {
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}
pub(crate) fn bytes_to_u16s(raw: &[u8]) -> Vec<u16> {
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}
pub(crate) fn u16s_to_bytes(vals: &[u16]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}
