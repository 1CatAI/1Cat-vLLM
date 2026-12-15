// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.1.0 — Unit tests for GGML IQ CPU dequantizers.

use super::*;

#[test]
fn ksigns_even_parity_matches_llama_cpp() {
    assert_eq!(ksigns_iq2xs(0), 0);
    assert_eq!(ksigns_iq2xs(1), 129);
    assert_eq!(ksigns_iq2xs(2), 130);
    assert_eq!(ksigns_iq2xs(3), 3);
    assert_eq!(ksigns_iq2xs(127), 255);
    for i in 0u8..128 {
        assert_eq!(ksigns_iq2xs(i).count_ones() % 2, 0);
    }
}

#[test]
fn iq4_nl_and_iq4_xs_dequant_exact() {
    // IQ4_NL: d = 0.5, qs[j] = low nibble j, high nibble 15-j
    let mut blk = vec![0u8; 18];
    blk[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
    for j in 0..16u8 {
        blk[2 + j as usize] = j | ((15 - j) << 4);
    }
    let mut out = vec![0u16; 32];
    dequant_iq4_nl_to_f16(&blk, &mut out).unwrap();
    for j in 0..16 {
        assert_eq!(f16_to_f32(out[j]), 0.5 * (KVALUES_IQ4NL[j] as f32));
        assert_eq!(
            f16_to_f32(out[j + 16]),
            0.5 * (KVALUES_IQ4NL[15 - j] as f32)
        );
    }

    // IQ4_XS: d = 0.25, scales = 33 (ls - 32 = +1) for all 8 sub-blocks
    let mut xs = vec![0u8; 136];
    xs[0..2].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
    // 33 = 0b10_0001 -> low nibble = 1 (0x11), high 2 bits = 2 (0b10 repeated -> 0xAAAA)
    xs[2..4].copy_from_slice(&0xAAAAu16.to_le_bytes());
    xs[4..8].fill(0x11);
    for ib in 0..8 {
        for j in 0..16u8 {
            xs[8 + 16 * ib + j as usize] = 8 | (9 << 4); // kvalues[8]=1, kvalues[9]=13
        }
    }
    let mut xs_out = vec![0u16; 256];
    dequant_iq4_xs_to_f16(&xs, &mut xs_out).unwrap();
    for ib in 0..8 {
        for j in 0..16 {
            assert_eq!(f16_to_f32(xs_out[32 * ib + j]), 0.25 * 1.0);
            assert_eq!(f16_to_f32(xs_out[32 * ib + j + 16]), 0.25 * 13.0);
        }
    }
}

#[test]
fn iq3_s_and_iq3_xxs_dequant_exact() {
    // IQ3_S: d = 0.5, scale nibble = 1 -> dl = 0.5 * (1 + 2*1) = 1.5
    // idx1 = 0 -> IQ3S_GRID[0] = 0x01010101 (all 1s); idx2 = 1 -> 0x01010103 ([3,1,1,1])
    let mut s = vec![0u8; 110];
    s[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
    s[106..110].fill(0x11);
    s[2] = 0;
    s[3] = 1;
    s[74] = 0x11; // negate j=0 and j=4
    let mut s_out = vec![0u16; 256];
    dequant_iq3_s_to_f16(&s, &mut s_out).unwrap();
    assert_eq!(f16_to_f32(s_out[0]), -1.5);
    assert_eq!(f16_to_f32(s_out[1]), 1.5);
    assert_eq!(f16_to_f32(s_out[4]), -4.5); // -1.5 * 3
    assert_eq!(f16_to_f32(s_out[5]), 1.5);

    // IQ3_XXS: d = 0.5, aux32 = (1 << 28) -> dl = 0.5 * 1.5 * 0.5 = 0.375
    // IQ3XXS_GRID[0] = 0x04040404 (all 4s) -> 0.375 * 4 = 1.5
    let mut xxs = vec![0u8; 98];
    xxs[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
    xxs[66..70].copy_from_slice(&(1u32 << 28).to_le_bytes());
    let mut xxs_out = vec![0u16; 256];
    dequant_iq3_xxs_to_f16(&xxs, &mut xxs_out).unwrap();
    assert_eq!(f16_to_f32(xxs_out[0]), 1.5);
}

#[test]
fn iq2_s_iq2_xs_iq2_xxs_and_iq1_m_dequant_exact() {
    // IQ2_XXS: d = 1.0, aux32 = (0 << 28) -> dl = 1.0 * 0.5 * 0.25 = 0.125
    // IQ2XXS_GRID[0] = 0x0808080808080808 (all 8s) -> 0.125 * 8 = 1.0
    let mut xxs = vec![0u8; 66];
    xxs[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
    let mut out = vec![0u16; 256];
    dequant_iq2_xxs_to_f16(&xxs, &mut out).unwrap();
    assert_eq!(f16_to_f32(out[0]), 1.0);

    // IQ2_XS: d = 1.0, scales = 0, q2 = 0 -> grid[0]=8, dl=0.125 -> 1.0
    let mut xs = vec![0u8; 74];
    xs[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
    dequant_iq2_xs_to_f16(&xs, &mut out).unwrap();
    assert_eq!(f16_to_f32(out[0]), 1.0);

    // IQ2_S: d = 1.0, scales = 0, qs=0, qh=0, signs=0x01 -> elem 0 = -1.0, elem 1 = 1.0
    let mut s2 = vec![0u8; 82];
    s2[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
    s2[2 + 32] = 0x01;
    dequant_iq2_s_to_f16(&s2, &mut out).unwrap();
    assert_eq!(f16_to_f32(out[0]), -1.0);
    assert_eq!(f16_to_f32(out[1]), 1.0);

    // IQ1_M: encode super-scale f16(1.0) = 0x3C00 into top nibbles of sc[0..4]
    // sc[0]>>12=0x0, sc[1]>>8&0xF0=0x00, sc[2]>>4&0xF00=0xC00, sc[3]&0xF000=0x3000
    let mut m1 = vec![0u8; 56];
    let sc_words: [u16; 4] = [0x0000, 0x0000, 0xC000, 0x3000];
    for (k, w) in sc_words.iter().enumerate() {
        m1[48 + 2 * k..48 + 2 * k + 2].copy_from_slice(&w.to_le_bytes());
    }
    // qs[0] = 1 -> IQ1S_GRID_GPU[1] = 0x00000002 -> q0=2, others=0; delta = -0.875, dl = 1.0
    m1[0] = 1;
    dequant_iq1_m_to_f16(&m1, &mut out).unwrap();
    assert_eq!(f16_to_f32(out[0]), 2.0 - 0.875);
    assert_eq!(f16_to_f32(out[1]), -0.875);
}

#[test]
fn iq_formats_high_bits_scales_signs_and_bf16_dequant_exact() {
    use crate::gguf_dequant::dequant_to_f16;
    use crate::source::SourceDtype;

    let mut out = vec![0u16; 256];

    // 1. IQ2_XXS: non-zero sub-block scale & sign parity bits (ib=1, il=2)
    let mut xxs = vec![0u8; 66];
    xxs[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
    // ib=1 -> block bytes 2 + 8*1..+8; aux0 (grid indices), aux1 (scale=3 in top nibble, sign idx=1 in bits 14..21)
    let aux0: u32 = (7u32 << 16) | 3u32; // il=0 -> idx 3, il=2 -> idx 7
    let aux1: u32 = (3u32 << 28) | (1u32 << 14); // scale=3 -> dl = 0.5*(0.5+3)*0.25 = 0.4375; il=2 signs = ksigns(1) = 0x81
    xxs[10..14].copy_from_slice(&aux0.to_le_bytes());
    xxs[14..18].copy_from_slice(&aux1.to_le_bytes());
    dequant_to_f16(SourceDtype::IQ2_XXS, &xxs, &mut out).unwrap();
    let g7 = IQ2XXS_GRID[7];
    let dl = 0.5 * 3.5 * 0.25;
    let sgn = ksigns_iq2xs(1);
    for j in 0..8 {
        let q = ((g7 >> (8 * j)) & 0xFF) as f32;
        let expected = if (sgn & (1 << j)) != 0 {
            -dl * q
        } else {
            dl * q
        };
        assert!((f16_to_f32(out[32 + 16 + j]) - expected).abs() < 1e-2);
    }

    // 2. IQ2_XS: 9-bit grid index (idx=300) + 7-bit sign (s=2 -> 0x82) + upper nibble scale=4 at ib=3, il=3
    let mut xs = vec![0u8; 74];
    xs[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
    let qs_val: u16 = 300u16 | (2u16 << 9);
    let qs_off = 2 + 2 * (4 * 3 + 3);
    xs[qs_off..qs_off + 2].copy_from_slice(&qs_val.to_le_bytes());
    xs[66 + 3] = 4u8 << 4; // upper nibble for il>=2: dl = 0.5*(0.5+4)*0.25 = 0.5625
    dequant_to_f16(SourceDtype::IQ2_XS, &xs, &mut out).unwrap();
    let g300 = IQ2XS_GRID[300];
    let dl_xs = 0.5 * 4.5 * 0.25;
    let sgn_xs = ksigns_iq2xs(2);
    for j in 0..8 {
        let q = ((g300 >> (8 * j)) & 0xFF) as f32;
        let expected = if (sgn_xs & (1 << j)) != 0 {
            -dl_xs * q
        } else {
            dl_xs * q
        };
        assert!((f16_to_f32(out[32 * 3 + 24 + j]) - expected).abs() < 1e-2);
    }

    // 3. IQ2_S: 10-bit grid index via qh (idx = 0x200 | 0x35 = 565), explicit sign byte 0xA5, scale nibble = 2
    let mut s2 = vec![0u8; 82];
    s2[0..2].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
    // ib=2, il=1 -> qs[4*2+1=9], qh[2] bits 2..4 = 2, signs[9] = 0xA5, scales[2] low nibble = 2
    s2[2 + 9] = 0x35;
    s2[2 + 32 + 9] = 0xA5;
    s2[66 + 2] = 2u8 << 2;
    s2[74 + 2] = 0x02;
    dequant_to_f16(SourceDtype::IQ2_S, &s2, &mut out).unwrap();
    let g565 = IQ2S_GRID[565];
    let dl_s2 = 0.25 * (0.5 + 2.0) * 0.25;
    for j in 0..8 {
        let q = ((g565 >> (8 * j)) & 0xFF) as f32;
        let expected = if (0xA5u8 & (1 << j)) != 0 {
            -dl_s2 * q
        } else {
            dl_s2 * q
        };
        assert!((f16_to_f32(out[32 * 2 + 8 + j]) - expected).abs() < 1e-2);
    }

    // 4. IQ3_XXS: non-zero idx0/idx1 + scale=2 + sign=3 (0x03) at ib=5, il=1
    let mut i3xxs = vec![0u8; 98];
    i3xxs[0..2].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
    i3xxs[2 + 8 * 5 + 2] = 17;
    i3xxs[2 + 8 * 5 + 3] = 42;
    let aux32: u32 = (2u32 << 28) | (3u32 << 7);
    i3xxs[66 + 4 * 5..66 + 4 * 5 + 4].copy_from_slice(&aux32.to_le_bytes());
    dequant_to_f16(SourceDtype::IQ3_XXS, &i3xxs, &mut out).unwrap();
    let dl_3xxs = 0.25 * (0.5 + 2.0) * 0.5;
    let s3 = ksigns_iq2xs(3);
    for j in 0..4 {
        let q0 = ((IQ3XXS_GRID[17] >> (8 * j)) & 0xFF) as f32;
        let q1 = ((IQ3XXS_GRID[42] >> (8 * j)) & 0xFF) as f32;
        let e0 = if (s3 & (1 << j)) != 0 {
            -dl_3xxs * q0
        } else {
            dl_3xxs * q0
        };
        let e1 = if (s3 & (1 << (j + 4))) != 0 {
            -dl_3xxs * q1
        } else {
            dl_3xxs * q1
        };
        assert!((f16_to_f32(out[32 * 5 + 8 + j]) - e0).abs() < 1e-2);
        assert!((f16_to_f32(out[32 * 5 + 12 + j]) - e1).abs() < 1e-2);
    }

    // 5. IQ3_S: 9-bit qh high bits + upper scale nibble at ib=7, il=2
    let mut i3s = vec![0u8; 110];
    i3s[0..2].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
    i3s[2 + 8 * 7 + 4] = 19; // idx0 = 256 + 19 = 275
    i3s[2 + 8 * 7 + 5] = 88; // idx1 = 88
    i3s[66 + 7] = 1u8 << 4; // bit 2*2=4 sets high bit of idx0
    i3s[74 + 4 * 7 + 2] = 0x5A;
    i3s[106 + 3] = 3u8 << 4; // ib=7 -> scales[3] upper nibble = 3 -> dl = 0.25*(1+6) = 1.75
    dequant_to_f16(SourceDtype::IQ3_S, &i3s, &mut out).unwrap();
    let dl_3s = 0.25 * 7.0;
    for j in 0..4 {
        let q0 = ((IQ3S_GRID[275] >> (8 * j)) & 0xFF) as f32;
        let q1 = ((IQ3S_GRID[88] >> (8 * j)) & 0xFF) as f32;
        let e0 = if (0x5Au8 & (1 << j)) != 0 {
            -dl_3s * q0
        } else {
            dl_3s * q0
        };
        let e1 = if (0x5Au8 & (1 << (j + 4))) != 0 {
            -dl_3s * q1
        } else {
            dl_3s * q1
        };
        assert!((f16_to_f32(out[32 * 7 + 16 + j]) - e0).abs() < 1e-1);
        assert!((f16_to_f32(out[32 * 7 + 20 + j]) - e1).abs() < 1e-1);
    }

    // 6. IQ1_M: negative delta (qhl bit 3 set), non-zero 11-bit index (idx=0x305=773), 3-bit sub-scale=5
    let mut m1 = vec![0u8; 56];
    let sc0: u16 = 5u16 << 3; // ib16=1 (ib=0, il=2..3) has s3=5 -> mult=11
    let sc_words: [u16; 4] = [sc0, 0x0000, 0xC000, 0x3000]; // super-scale = 1.0
    for (k, w) in sc_words.iter().enumerate() {
        m1[48 + 2 * k..48 + 2 * k + 2].copy_from_slice(&w.to_le_bytes());
    }
    m1[2] = 0x05; // ib=0, il=2 -> qs[2] = 5
    m1[32 + 1] = 0x0B; // qh[1] low nibble = 0b1011 -> delta = -1.125, high3 = 3 -> idx = 773
    dequant_to_f16(SourceDtype::IQ1_M, &m1, &mut out).unwrap();
    let g773 = IQ1S_GRID_GPU[773];
    for j in 0..4 {
        let q0 = ((g773 >> (8 * j)) & 0x0F) as f32;
        let q1 = ((g773 >> (8 * j + 4)) & 0x0F) as f32;
        assert!((f16_to_f32(out[16 + j]) - 11.0 * (q0 - 1.125)).abs() < 1e-1);
        assert!((f16_to_f32(out[20 + j]) - 11.0 * (q1 - 1.125)).abs() < 1e-1);
    }

    // 7. BF16 -> FP16 via dequant_to_f16
    let vals = [1.5f32, -2.25f32, 0.0f32, -0.0625f32];
    let bf16_bytes: Vec<u8> = vals
        .iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    let mut bf_out = vec![0u16; 4];
    dequant_to_f16(SourceDtype::Bf16, &bf16_bytes, &mut bf_out).unwrap();
    for (i, &v) in vals.iter().enumerate() {
        assert!((f16_to_f32(bf_out[i]) - v).abs() < 1e-4);
    }
}
