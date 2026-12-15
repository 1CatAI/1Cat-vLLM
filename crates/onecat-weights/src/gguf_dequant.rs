// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.1.0 — Pure-Rust bit-exact IEEE 754 FP16/BF16 converters and
// full 15-format GGML/GGUF CPU dequantizers (Q4_0, Q8_0, Q2_K..Q6_K, IQ1_M..IQ4_XS).

use anyhow::{Result, bail};

pub use crate::gguf_dequant_iq::{
    dequant_iq1_m_to_f16, dequant_iq2_s_to_f16, dequant_iq2_xs_to_f16, dequant_iq2_xxs_to_f16,
    dequant_iq3_s_to_f16, dequant_iq3_xxs_to_f16, dequant_iq4_nl_to_f16, dequant_iq4_xs_to_f16,
};
use crate::source::SourceDtype;

/// Exact IEEE 754 binary16 -> binary32 conversion.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x001F) as u32;
    let frac = (bits & 0x03FF) as u32;

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut f = frac;
        let mut e: i32 = -14;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03FF;
        let f32_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f32_exp | (f << 13));
    }
    if exp == 31 {
        if frac == 0 {
            return f32::from_bits(sign | 0x7F80_0000);
        }
        return f32::from_bits(sign | 0x7FC0_0000 | (frac << 13));
    }
    let f32_exp = (exp + 112) << 23;
    f32::from_bits(sign | f32_exp | (frac << 13))
}

/// Exact IEEE 754 binary32 -> binary16 conversion with round-to-nearest-even.
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 255 {
        if frac == 0 {
            return sign | 0x7C00;
        }
        return sign | 0x7E00 | ((frac >> 13) as u16);
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased >= -14 {
        let mut h_exp = (unbiased + 15) as u32;
        let rem = frac & 0x1FFF;
        let lsb = (frac >> 13) & 1;
        let round_inc = u32::from(rem > 0x1000 || (rem == 0x1000 && lsb == 1));
        let mut h_mant = (frac >> 13) + round_inc;
        if h_mant == 0x0400 {
            h_mant = 0;
            h_exp += 1;
            if h_exp >= 31 {
                return sign | 0x7C00;
            }
        }
        return sign | ((h_exp as u16) << 10) | (h_mant as u16);
    }
    if unbiased < -25 {
        return sign;
    }

    // Subnormal binary16 range (-25 <= unbiased <= -15), shift in 14..=24.
    let sig = 0x0080_0000 | frac;
    let shift = (-1 - unbiased) as u32;
    let quot = sig >> shift;
    let rem = sig & ((1u32 << shift) - 1);
    let half = 1u32 << (shift - 1);
    let lsb = quot & 1;
    let round_inc = u32::from(rem > half || (rem == half && lsb == 1));
    sign | ((quot + round_inc) as u16)
}

/// Exact bfloat16 -> binary32 conversion.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Exact bfloat16 -> binary16 conversion with round-to-nearest-even.
#[inline]
pub fn bf16_to_f16(bits: u16) -> u16 {
    f32_to_f16(bf16_to_f32(bits))
}

#[inline]
pub(crate) fn read_f16_le(bytes: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]))
}

pub(crate) fn validate_block_buffers(
    name: &str,
    block_elems: usize,
    block_bytes: usize,
    src_len: usize,
    dst_len: usize,
) -> Result<usize> {
    if !dst_len.is_multiple_of(block_elems) {
        bail!("{name} dequant output length {dst_len} must be a multiple of {block_elems}");
    }
    let n_blocks = dst_len / block_elems;
    let expected_src = n_blocks * block_bytes;
    if src_len != expected_src {
        bail!(
            "{name} dequant input length mismatch: expected {expected_src} bytes for {n_blocks} blocks, got {src_len}"
        );
    }
    Ok(n_blocks)
}

/// Bit-exact GGML `Q8_0` (34B / 32 elems) -> IEEE 754 binary16 (`u16` bits).
pub fn dequant_q8_0_to_f16(src: &[u8], dst_f16: &mut [u16]) -> Result<()> {
    let n_blocks = validate_block_buffers("Q8_0", 32, 34, src.len(), dst_f16.len())?;
    for b in 0..n_blocks {
        let blk = &src[b * 34..(b + 1) * 34];
        let d = read_f16_le(&blk[0..2]);
        let qs = &blk[2..34];
        let out = &mut dst_f16[b * 32..(b + 1) * 32];
        for j in 0..32 {
            out[j] = f32_to_f16(d * (qs[j] as i8 as f32));
        }
    }
    Ok(())
}

/// Bit-exact GGML `Q4_0` (18B / 32 elems, split-half nibble order) -> IEEE 754 binary16.
pub fn dequant_q4_0_to_f16(src: &[u8], dst_f16: &mut [u16]) -> Result<()> {
    let n_blocks = validate_block_buffers("Q4_0", 32, 18, src.len(), dst_f16.len())?;
    for b in 0..n_blocks {
        let blk = &src[b * 18..(b + 1) * 18];
        let d = read_f16_le(&blk[0..2]);
        let qs = &blk[2..18];
        let out = &mut dst_f16[b * 32..(b + 1) * 32];
        for j in 0..16 {
            let x0 = ((qs[j] & 0x0F) as i32) - 8;
            let x1 = ((qs[j] >> 4) as i32) - 8;
            out[j] = f32_to_f16(d * (x0 as f32));
            out[j + 16] = f32_to_f16(d * (x1 as f32));
        }
    }
    Ok(())
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        let mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (sc, mn)
    }
}

/// Bit-exact GGML `Q4_K` (144B / 256 elems) -> IEEE 754 binary16.
pub fn dequant_q4_k_to_f16(src: &[u8], dst_f16: &mut [u16]) -> Result<()> {
    let n_blocks = validate_block_buffers("Q4_K", 256, 144, src.len(), dst_f16.len())?;
    for b in 0..n_blocks {
        let blk = &src[b * 144..(b + 1) * 144];
        let d = read_f16_le(&blk[0..2]);
        let dmin = read_f16_le(&blk[2..4]);
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let out = &mut dst_f16[b * 256..(b + 1) * 256];

        for group in 0..4 {
            let is = group * 2;
            let (sc1, m1_u8) = get_scale_min_k4(is, scales);
            let (sc2, m2_u8) = get_scale_min_k4(is + 1, scales);
            let d1 = d * (sc1 as f32);
            let m1 = dmin * (m1_u8 as f32);
            let d2 = d * (sc2 as f32);
            let m2 = dmin * (m2_u8 as f32);

            let q = &qs[group * 32..(group + 1) * 32];
            let j = group * 64;
            for l in 0..32 {
                out[j + l] = f32_to_f16(d1 * ((q[l] & 0x0F) as f32) - m1);
            }
            for l in 0..32 {
                out[j + 32 + l] = f32_to_f16(d2 * ((q[l] >> 4) as f32) - m2);
            }
        }
    }
    Ok(())
}

/// Bit-exact GGML `Q5_K` (176B / 256 elems) -> IEEE 754 binary16.
pub fn dequant_q5_k_to_f16(src: &[u8], dst_f16: &mut [u16]) -> Result<()> {
    let n_blocks = validate_block_buffers("Q5_K", 256, 176, src.len(), dst_f16.len())?;
    for b in 0..n_blocks {
        let blk = &src[b * 176..(b + 1) * 176];
        let d = read_f16_le(&blk[0..2]);
        let dmin = read_f16_le(&blk[2..4]);
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let out = &mut dst_f16[b * 256..(b + 1) * 256];

        for group in 0..4 {
            let is = group * 2;
            let (sc1, m1_u8) = get_scale_min_k4(is, scales);
            let (sc2, m2_u8) = get_scale_min_k4(is + 1, scales);
            let d1 = d * (sc1 as f32);
            let m1 = dmin * (m1_u8 as f32);
            let d2 = d * (sc2 as f32);
            let m2 = dmin * (m2_u8 as f32);

            let u1 = 1u8 << (2 * group);
            let u2 = 1u8 << (2 * group + 1);
            let ql = &qs[group * 32..(group + 1) * 32];
            let j = group * 64;
            for l in 0..32 {
                let q1 = (ql[l] & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                out[j + l] = f32_to_f16(d1 * (q1 as f32) - m1);
            }
            for l in 0..32 {
                let q2 = (ql[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                out[j + 32 + l] = f32_to_f16(d2 * (q2 as f32) - m2);
            }
        }
    }
    Ok(())
}

/// Bit-exact GGML `Q6_K` (210B / 256 elems) -> IEEE 754 binary16.
pub fn dequant_q6_k_to_f16(src: &[u8], dst_f16: &mut [u16]) -> Result<()> {
    let n_blocks = validate_block_buffers("Q6_K", 256, 210, src.len(), dst_f16.len())?;
    for b in 0..n_blocks {
        let blk = &src[b * 210..(b + 1) * 210];
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let scales = &blk[192..208];
        let d = read_f16_le(&blk[208..210]);
        let out = &mut dst_f16[b * 256..(b + 1) * 256];

        for half in 0..2 {
            let y_off = half * 128;
            let ql_off = half * 64;
            let qh_off = half * 32;
            let sc_off = half * 8;
            for l in 0..32 {
                let is = l / 16;
                let hbyte = qh[qh_off + l];
                let q1 = (((ql[ql_off + l] & 0x0F) | ((hbyte & 3) << 4)) as i32) - 32;
                let q2 = (((ql[ql_off + l + 32] & 0x0F) | (((hbyte >> 2) & 3) << 4)) as i32) - 32;
                let q3 = (((ql[ql_off + l] >> 4) | (((hbyte >> 4) & 3) << 4)) as i32) - 32;
                let q4 = (((ql[ql_off + l + 32] >> 4) | (((hbyte >> 6) & 3) << 4)) as i32) - 32;

                out[y_off + l] = f32_to_f16(d * (scales[sc_off + is] as i8 as f32) * (q1 as f32));
                out[y_off + l + 32] =
                    f32_to_f16(d * (scales[sc_off + is + 2] as i8 as f32) * (q2 as f32));
                out[y_off + l + 64] =
                    f32_to_f16(d * (scales[sc_off + is + 4] as i8 as f32) * (q3 as f32));
                out[y_off + l + 96] =
                    f32_to_f16(d * (scales[sc_off + is + 6] as i8 as f32) * (q4 as f32));
            }
        }
    }
    Ok(())
}

/// Bit-exact GGML `Q2_K` (84B / 256 elems) -> IEEE 754 binary16.
pub fn dequant_q2_k_to_f16(src: &[u8], dst_f16: &mut [u16]) -> Result<()> {
    let n_blocks = validate_block_buffers("Q2_K", 256, 84, src.len(), dst_f16.len())?;
    for b in 0..n_blocks {
        let blk = &src[b * 84..(b + 1) * 84];
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = read_f16_le(&blk[80..82]);
        let dmin = read_f16_le(&blk[82..84]);
        let out = &mut dst_f16[b * 256..(b + 1) * 256];

        for n in 0..2 {
            let y_off = 128 * n;
            let q_off = 32 * n;
            for l in 0..32 {
                let is = 8 * n + l / 16;
                let q = qs[q_off + l];
                let d0 = d * ((scales[is] & 0x0F) as f32);
                let m0 = dmin * ((scales[is] >> 4) as f32);
                let d2 = d * ((scales[is + 2] & 0x0F) as f32);
                let m2 = dmin * ((scales[is + 2] >> 4) as f32);
                let d4 = d * ((scales[is + 4] & 0x0F) as f32);
                let m4 = dmin * ((scales[is + 4] >> 4) as f32);
                let d6 = d * ((scales[is + 6] & 0x0F) as f32);
                let m6 = dmin * ((scales[is + 6] >> 4) as f32);
                out[y_off + l] = f32_to_f16(d0 * ((q & 3) as f32) - m0);
                out[y_off + l + 32] = f32_to_f16(d2 * (((q >> 2) & 3) as f32) - m2);
                out[y_off + l + 64] = f32_to_f16(d4 * (((q >> 4) & 3) as f32) - m4);
                out[y_off + l + 96] = f32_to_f16(d6 * (((q >> 6) & 3) as f32) - m6);
            }
        }
    }
    Ok(())
}

/// Bit-exact GGML `Q3_K` (110B / 256 elems) -> IEEE 754 binary16.
pub fn dequant_q3_k_to_f16(src: &[u8], dst_f16: &mut [u16]) -> Result<()> {
    let n_blocks = validate_block_buffers("Q3_K", 256, 110, src.len(), dst_f16.len())?;
    for b in 0..n_blocks {
        let blk = &src[b * 110..(b + 1) * 110];
        let hmask = &blk[0..32];
        let qs = &blk[32..96];
        let scales = &blk[96..108];
        let d = read_f16_le(&blk[108..110]);
        let out = &mut dst_f16[b * 256..(b + 1) * 256];

        for n in 0..2 {
            let q = &qs[32 * n..32 * (n + 1)];
            for j in 0..4 {
                let m = 1u8 << (4 * n + j);
                let shift = 2 * j;
                let y_off = 128 * n + 32 * j;
                for is0 in 0..2 {
                    let is = 8 * n + 2 * j + is0;
                    let us: u8 = if is < 4 {
                        (scales[is] & 0x0F) | ((scales[is + 8] & 3) << 4)
                    } else if is < 8 {
                        (scales[is] & 0x0F) | (((scales[is + 4] >> 2) & 3) << 4)
                    } else if is < 12 {
                        (scales[is - 8] >> 4) | (((scales[is] >> 4) & 3) << 4)
                    } else {
                        (scales[is - 8] >> 4) | (((scales[is - 4] >> 6) & 3) << 4)
                    };
                    let dl = d * ((us as i32 - 32) as f32);
                    for l in (16 * is0)..(16 * is0 + 16) {
                        let qv = (((q[l] >> shift) & 3) as i32)
                            - if (hmask[l] & m) != 0 { 0 } else { 4 };
                        out[y_off + l] = f32_to_f16(dl * (qv as f32));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Dispatches dequantization or float downcasting from any supported `SourceDtype` into FP16 (`u16`).
pub fn dequant_to_f16(dtype: SourceDtype, src: &[u8], dst_f16: &mut [u16]) -> Result<()> {
    match dtype {
        SourceDtype::Q8_0 => dequant_q8_0_to_f16(src, dst_f16),
        SourceDtype::Q4_0 => dequant_q4_0_to_f16(src, dst_f16),
        SourceDtype::Q2_K => dequant_q2_k_to_f16(src, dst_f16),
        SourceDtype::Q3_K => dequant_q3_k_to_f16(src, dst_f16),
        SourceDtype::Q4_K => dequant_q4_k_to_f16(src, dst_f16),
        SourceDtype::Q5_K => dequant_q5_k_to_f16(src, dst_f16),
        SourceDtype::Q6_K => dequant_q6_k_to_f16(src, dst_f16),
        SourceDtype::IQ4_NL => dequant_iq4_nl_to_f16(src, dst_f16),
        SourceDtype::IQ4_XS => dequant_iq4_xs_to_f16(src, dst_f16),
        SourceDtype::IQ3_S => dequant_iq3_s_to_f16(src, dst_f16),
        SourceDtype::IQ3_XXS => dequant_iq3_xxs_to_f16(src, dst_f16),
        SourceDtype::IQ2_S => dequant_iq2_s_to_f16(src, dst_f16),
        SourceDtype::IQ2_XS => dequant_iq2_xs_to_f16(src, dst_f16),
        SourceDtype::IQ2_XXS => dequant_iq2_xxs_to_f16(src, dst_f16),
        SourceDtype::IQ1_M => dequant_iq1_m_to_f16(src, dst_f16),
        SourceDtype::F16 => {
            if src.len() != dst_f16.len() * 2 {
                bail!(
                    "F16 input byte length {} != expected {}",
                    src.len(),
                    dst_f16.len() * 2
                );
            }
            for (d, c) in dst_f16.iter_mut().zip(src.as_chunks::<2>().0) {
                *d = u16::from_le_bytes(*c);
            }
            Ok(())
        }
        SourceDtype::Bf16 => {
            if src.len() != dst_f16.len() * 2 {
                bail!(
                    "BF16 input byte length {} != expected {}",
                    src.len(),
                    dst_f16.len() * 2
                );
            }
            for (d, c) in dst_f16.iter_mut().zip(src.as_chunks::<2>().0) {
                *d = bf16_to_f16(u16::from_le_bytes(*c));
            }
            Ok(())
        }
        SourceDtype::F32 => {
            if src.len() != dst_f16.len() * 4 {
                bail!(
                    "F32 input byte length {} != expected {}",
                    src.len(),
                    dst_f16.len() * 4
                );
            }
            for (d, c) in dst_f16.iter_mut().zip(src.as_chunks::<4>().0) {
                *d = f32_to_f16(f32::from_le_bytes(*c));
            }
            Ok(())
        }
        other => bail!("dequant_to_f16 does not support dtype {:?}", other),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q2_k_and_q3_k_dequant_match_llama_cpp() {
        // Q2_K: d=0.5, dmin=0.25, scales[is] = (min=1 << 4) | (sc=2), qs all 0xE4 = (0,1,2,3)
        let mut q2 = vec![0u8; 84];
        q2[0..16].fill((1u8 << 4) | 2u8);
        q2[16..80].fill(0xE4); // bits: 00, 01, 10, 11
        q2[80..82].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        q2[82..84].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
        let mut out = vec![0u16; 256];
        dequant_to_f16(SourceDtype::Q2_K, &q2, &mut out).unwrap();
        // d*sc = 1.0, dmin*mn = 0.25 -> values are [0-0.25, 1-0.25, 2-0.25, 3-0.25]
        for half in 0..2 {
            for l in 0..32 {
                assert_eq!(f16_to_f32(out[half * 128 + l]), -0.25);
                assert_eq!(f16_to_f32(out[half * 128 + l + 32]), 0.75);
                assert_eq!(f16_to_f32(out[half * 128 + l + 64]), 1.75);
                assert_eq!(f16_to_f32(out[half * 128 + l + 96]), 2.75);
            }
        }

        // Q3_K: d=0.5, hmask=0xFF (no -4 subtraction), qs=0xE4, all 16 scales=33 (us-32=+1)
        let mut q3 = vec![0u8; 110];
        q3[0..32].fill(0xFF);
        q3[32..96].fill(0xE4);
        // 33 = 0b10_0001 -> low4=1 (0x11 in scales[0..8]), hi2=2 (0b10_10_10_10 = 0xAA in scales[8..12])
        q3[96..104].fill(0x11);
        q3[104..108].fill(0xAA);
        q3[108..110].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        dequant_to_f16(SourceDtype::Q3_K, &q3, &mut out).unwrap();
        for half in 0..2 {
            for l in 0..32 {
                assert_eq!(f16_to_f32(out[half * 128 + l]), 0.0);
                assert_eq!(f16_to_f32(out[half * 128 + l + 32]), 0.5);
                assert_eq!(f16_to_f32(out[half * 128 + l + 64]), 1.0);
                assert_eq!(f16_to_f32(out[half * 128 + l + 96]), 1.5);
            }
        }
    }

    #[test]
    fn all_15_ggml_formats_dispatch_through_dequant_to_f16() {
        let formats = [
            SourceDtype::Q4_0,
            SourceDtype::Q8_0,
            SourceDtype::Q2_K,
            SourceDtype::Q3_K,
            SourceDtype::Q4_K,
            SourceDtype::Q5_K,
            SourceDtype::Q6_K,
            SourceDtype::IQ2_XXS,
            SourceDtype::IQ2_XS,
            SourceDtype::IQ3_XXS,
            SourceDtype::IQ4_NL,
            SourceDtype::IQ3_S,
            SourceDtype::IQ2_S,
            SourceDtype::IQ4_XS,
            SourceDtype::IQ1_M,
        ];
        for dt in formats {
            let src = vec![0u8; dt.block_bytes()];
            let mut dst = vec![0xFFFFu16; dt.block_elements()];
            dequant_to_f16(dt, &src, &mut dst).unwrap();
            assert!(dst.iter().all(|&h| f16_to_f32(h).is_finite()));
        }
    }
}
