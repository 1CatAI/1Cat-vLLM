// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.1.0 — Exact llama.cpp CPU dequantizers for all 8 GGML IQ formats
// (IQ4_NL, IQ4_XS, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M).
// Grid lookup tables retain llama.cpp MIT provenance.

use anyhow::Result;

use crate::gguf_dequant::{f16_to_f32, f32_to_f16, read_f16_le, validate_block_buffers};

mod tables_iq13;
mod tables_iq2;
#[cfg(test)]
mod tests;

use tables_iq2::{IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID};
use tables_iq13::{IQ1S_GRID_GPU, IQ3S_GRID, IQ3XXS_GRID};

const IQ1M_DELTA: f32 = 0.125;

const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Even-parity 7-bit -> 8-bit sign mask table matching llama.cpp `ksigns_iq2xs[128]`.
#[inline]
const fn ksigns_iq2xs(idx: u8) -> u8 {
    let lo = idx & 0x7F;
    lo | (((lo.count_ones() & 1) as u8) << 7)
}

#[inline]
fn sign_f32(signs: u8, bit: usize) -> f32 {
    if (signs & (1u8 << bit)) != 0 {
        -1.0
    } else {
        1.0
    }
}

/// Bit-exact GGML `IQ4_NL` (18B / 32 elems) -> IEEE 754 binary16.
pub fn dequant_iq4_nl_to_f16(src: &[u8], dst_f16: &mut [u16]) -> Result<()> {
    let n_blocks = validate_block_buffers("IQ4_NL", 32, 18, src.len(), dst_f16.len())?;
    for b in 0..n_blocks {
        let blk = &src[b * 18..(b + 1) * 18];
        let d = read_f16_le(&blk[0..2]);
        let qs = &blk[2..18];
        let out = &mut dst_f16[b * 32..(b + 1) * 32];
        for j in 0..16 {
            out[j] = f32_to_f16(d * (KVALUES_IQ4NL[(qs[j] & 0x0F) as usize] as f32));
            out[j + 16] = f32_to_f16(d * (KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32));
        }
    }
    Ok(())
}

/// Bit-exact GGML `IQ4_XS` (136B / 256 elems) -> IEEE 754 binary16.
pub fn dequant_iq4_xs_to_f16(src: &[u8], dst_f16: &mut [u16]) -> Result<()> {
    let n_blocks = validate_block_buffers("IQ4_XS", 256, 136, src.len(), dst_f16.len())?;
    for b in 0..n_blocks {
        let blk = &src[b * 136..(b + 1) * 136];
        let d = read_f16_le(&blk[0..2]);
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];
        let out = &mut dst_f16[b * 256..(b + 1) * 256];
        for ib in 0..8 {
            let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32)
                | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
            let dl = d * ((ls - 32) as f32);
            let q4 = &qs[16 * ib..16 * (ib + 1)];
            let y = &mut out[32 * ib..32 * (ib + 1)];
            for j in 0..16 {
                y[j] = f32_to_f16(dl * (KVALUES_IQ4NL[(q4[j] & 0x0F) as usize] as f32));
                y[j + 16] = f32_to_f16(dl * (KVALUES_IQ4NL[(q4[j] >> 4) as usize] as f32));
            }
        }
    }
    Ok(())
}

/// Bit-exact GGML `IQ3_S` (110B / 256 elems) -> IEEE 754 binary16.
pub fn dequant_iq3_s_to_f16(src: &[u8], dst_f16: &mut [u16]) -> Result<()> {
    let n_blocks = validate_block_buffers("IQ3_S", 256, 110, src.len(), dst_f16.len())?;
    for b in 0..n_blocks {
        let blk = &src[b * 110..(b + 1) * 110];
        let d = read_f16_le(&blk[0..2]);
        let qs = &blk[2..66];
        let qh = &blk[66..74];
        let signs = &blk[74..106];
        let scales = &blk[106..110];
        let out = &mut dst_f16[b * 256..(b + 1) * 256];
        for ib in 0..8 {
            let sc = ((scales[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32;
            let dl = d * ((1 + 2 * sc) as f32);
            let qhb = qh[ib] as usize;
            for il in 0..4 {
                let idx1 = (qs[8 * ib + 2 * il] as usize) | ((qhb << (8 - 2 * il)) & 256);
                let idx2 = (qs[8 * ib + 2 * il + 1] as usize) | ((qhb << (7 - 2 * il)) & 256);
                let g1 = IQ3S_GRID[idx1].to_le_bytes();
                let g2 = IQ3S_GRID[idx2].to_le_bytes();
                let sb = signs[4 * ib + il];
                let base = 32 * ib + 8 * il;
                for j in 0..4 {
                    out[base + j] = f32_to_f16(dl * (g1[j] as f32) * sign_f32(sb, j));
                    out[base + j + 4] = f32_to_f16(dl * (g2[j] as f32) * sign_f32(sb, j + 4));
                }
            }
        }
    }
    Ok(())
}

/// Bit-exact GGML `IQ3_XXS` (98B / 256 elems) -> IEEE 754 binary16.
pub fn dequant_iq3_xxs_to_f16(src: &[u8], dst_f16: &mut [u16]) -> Result<()> {
    let n_blocks = validate_block_buffers("IQ3_XXS", 256, 98, src.len(), dst_f16.len())?;
    for b in 0..n_blocks {
        let blk = &src[b * 98..(b + 1) * 98];
        let d = read_f16_le(&blk[0..2]);
        let qs = &blk[2..66];
        let gas = &blk[66..98];
        let out = &mut dst_f16[b * 256..(b + 1) * 256];
        for ib in 0..8 {
            let aux32 = u32::from_le_bytes([
                gas[4 * ib],
                gas[4 * ib + 1],
                gas[4 * ib + 2],
                gas[4 * ib + 3],
            ]);
            let dl = d * (0.5 + ((aux32 >> 28) as f32)) * 0.5;
            for il in 0..4 {
                let g1 = IQ3XXS_GRID[qs[8 * ib + 2 * il] as usize].to_le_bytes();
                let g2 = IQ3XXS_GRID[qs[8 * ib + 2 * il + 1] as usize].to_le_bytes();
                let sb = ksigns_iq2xs(((aux32 >> (7 * il)) & 127) as u8);
                let base = 32 * ib + 8 * il;
                for j in 0..4 {
                    out[base + j] = f32_to_f16(dl * (g1[j] as f32) * sign_f32(sb, j));
                    out[base + j + 4] = f32_to_f16(dl * (g2[j] as f32) * sign_f32(sb, j + 4));
                }
            }
        }
    }
    Ok(())
}

/// Bit-exact GGML `IQ2_S` (82B / 256 elems) -> IEEE 754 binary16.
pub fn dequant_iq2_s_to_f16(src: &[u8], dst_f16: &mut [u16]) -> Result<()> {
    let n_blocks = validate_block_buffers("IQ2_S", 256, 82, src.len(), dst_f16.len())?;
    for b in 0..n_blocks {
        let blk = &src[b * 82..(b + 1) * 82];
        let d = read_f16_le(&blk[0..2]);
        let qs = &blk[2..66];
        let qh = &blk[66..74];
        let scales = &blk[74..82];
        let out = &mut dst_f16[b * 256..(b + 1) * 256];
        for ib in 0..8 {
            for il in 0..4 {
                let idx =
                    (qs[4 * ib + il] as usize) | (((qh[ib] as usize) << (8 - 2 * il)) & 0x300);
                let grid = IQ2S_GRID[idx].to_le_bytes();
                let sc = ((scales[ib] >> (4 * (il / 2))) & 0x0F) as f32;
                let dl = d * (0.5 + sc) * 0.25;
                let sb = qs[32 + 4 * ib + il];
                let base = 32 * ib + 8 * il;
                for j in 0..8 {
                    out[base + j] = f32_to_f16(dl * (grid[j] as f32) * sign_f32(sb, j));
                }
            }
        }
    }
    Ok(())
}

/// Bit-exact GGML `IQ2_XS` (74B / 256 elems) -> IEEE 754 binary16.
pub fn dequant_iq2_xs_to_f16(src: &[u8], dst_f16: &mut [u16]) -> Result<()> {
    let n_blocks = validate_block_buffers("IQ2_XS", 256, 74, src.len(), dst_f16.len())?;
    for b in 0..n_blocks {
        let blk = &src[b * 74..(b + 1) * 74];
        let d = read_f16_le(&blk[0..2]);
        let qs_bytes = &blk[2..66];
        let scales = &blk[66..74];
        let out = &mut dst_f16[b * 256..(b + 1) * 256];
        for (ib, &sc_byte) in scales.iter().enumerate() {
            for il in 0..4 {
                let off = (4 * ib + il) * 2;
                let q2 = u16::from_le_bytes([qs_bytes[off], qs_bytes[off + 1]]);
                let grid = IQ2XS_GRID[(q2 & 511) as usize].to_le_bytes();
                let sc = ((sc_byte >> (4 * (il / 2))) & 0x0F) as f32;
                let dl = d * (0.5 + sc) * 0.25;
                let sb = ksigns_iq2xs((q2 >> 9) as u8);
                let base = 32 * ib + 8 * il;
                for j in 0..8 {
                    out[base + j] = f32_to_f16(dl * (grid[j] as f32) * sign_f32(sb, j));
                }
            }
        }
    }
    Ok(())
}

/// Bit-exact GGML `IQ2_XXS` (66B / 256 elems) -> IEEE 754 binary16.
pub fn dequant_iq2_xxs_to_f16(src: &[u8], dst_f16: &mut [u16]) -> Result<()> {
    let n_blocks = validate_block_buffers("IQ2_XXS", 256, 66, src.len(), dst_f16.len())?;
    for b in 0..n_blocks {
        let blk = &src[b * 66..(b + 1) * 66];
        let d = read_f16_le(&blk[0..2]);
        let qs = &blk[2..66];
        let out = &mut dst_f16[b * 256..(b + 1) * 256];
        for ib in 0..8 {
            let g = &qs[8 * ib..8 * (ib + 1)];
            let aux32 = u32::from_le_bytes([g[4], g[5], g[6], g[7]]);
            let dl = d * (0.5 + ((aux32 >> 28) as f32)) * 0.25;
            for il in 0..4 {
                let grid = IQ2XXS_GRID[g[il] as usize].to_le_bytes();
                let sb = ksigns_iq2xs(((aux32 >> (7 * il)) & 127) as u8);
                let base = 32 * ib + 8 * il;
                for j in 0..8 {
                    out[base + j] = f32_to_f16(dl * (grid[j] as f32) * sign_f32(sb, j));
                }
            }
        }
    }
    Ok(())
}

/// Bit-exact GGML `IQ1_M` (56B / 256 elems) -> IEEE 754 binary16.
pub fn dequant_iq1_m_to_f16(src: &[u8], dst_f16: &mut [u16]) -> Result<()> {
    let n_blocks = validate_block_buffers("IQ1_M", 256, 56, src.len(), dst_f16.len())?;
    for b in 0..n_blocks {
        let blk = &src[b * 56..(b + 1) * 56];
        let qs = &blk[0..32];
        let qh = &blk[32..48];
        let scales = &blk[48..56];
        let sc = [
            u16::from_le_bytes([scales[0], scales[1]]),
            u16::from_le_bytes([scales[2], scales[3]]),
            u16::from_le_bytes([scales[4], scales[5]]),
            u16::from_le_bytes([scales[6], scales[7]]),
        ];
        let scale_u16 =
            (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
        let d_super = f16_to_f32(scale_u16);
        let out = &mut dst_f16[b * 256..(b + 1) * 256];
        for ib in 0..8 {
            for il in 0..4 {
                let ib16 = 2 * ib + il / 2;
                let s3 = (sc[ib16 / 4] >> (3 * (ib16 % 4))) & 0x7;
                let dl = d_super * ((2 * s3 + 1) as f32);
                let qhb = qh[2 * ib + il / 2];
                let shift = 4 * (il % 2);
                let delta = if (qhb & (0x08u8 << shift)) != 0 {
                    -1.0 - IQ1M_DELTA
                } else {
                    -1.0 + IQ1M_DELTA
                };
                let idx = (qs[4 * ib + il] as usize) | ((((qhb >> shift) & 7) as usize) << 8);
                let g = IQ1S_GRID_GPU[idx];
                let base = 32 * ib + 8 * il;
                for j in 0..4 {
                    let q0 = ((g >> (8 * j)) & 0x0F) as f32;
                    let q1 = ((g >> (8 * j + 4)) & 0x0F) as f32;
                    out[base + j] = f32_to_f16(dl * (q0 + delta));
                    out[base + j + 4] = f32_to_f16(dl * (q1 + delta));
                }
            }
        }
    }
    Ok(())
}
