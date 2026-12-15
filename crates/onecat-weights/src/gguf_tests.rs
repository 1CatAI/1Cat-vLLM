// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Unit tests for GGUF v2/v3 parser and CPU dequantizers.

use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};

use super::*;

struct TempFileGuard(PathBuf);
impl TempFileGuard {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        Self(
            std::env::temp_dir().join(format!("onecat_gguf_{tag}_{}_{n}.gguf", std::process::id())),
        )
    }
}
impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_kv(buf: &mut Vec<u8>, k: &str, ty: u32) {
    push_str(buf, k);
    buf.extend_from_slice(&ty.to_le_bytes());
}

fn pack_k4(s: &[u8; 8], m: &[u8; 8]) -> [u8; 12] {
    let mut out = [0u8; 12];
    for j in 0..4 {
        out[j] = (s[j] & 63) | ((s[j + 4] >> 4) << 6);
        out[j + 4] = (m[j] & 63) | ((m[j + 4] >> 4) << 6);
        out[j + 8] = (s[j + 4] & 0x0F) | ((m[j + 4] & 0x0F) << 4);
    }
    out
}

#[test]
fn gguf_v3_metadata_and_all_dequantizers_match_reference() {
    let tmp = TempFileGuard::new("full");
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&6u64.to_le_bytes());
    hdr.extend_from_slice(&21u64.to_le_bytes());

    push_kv(&mut hdr, "general.architecture", 8);
    push_str(&mut hdr, "qwen2");
    push_kv(&mut hdr, "general.alignment", 4);
    hdr.extend_from_slice(&64u32.to_le_bytes());
    push_kv(&mut hdr, "qwen2.embedding_length", 4);
    hdr.extend_from_slice(&4096u32.to_le_bytes());
    push_kv(&mut hdr, "qwen2.block_count", 4);
    hdr.extend_from_slice(&32u32.to_le_bytes());
    push_kv(&mut hdr, "qwen2.attention.head_count", 4);
    hdr.extend_from_slice(&32u32.to_le_bytes());
    push_kv(&mut hdr, "qwen2.attention.head_count_kv", 4);
    hdr.extend_from_slice(&8u32.to_le_bytes());
    push_kv(&mut hdr, "qwen2.attention.key_length", 4);
    hdr.extend_from_slice(&128u32.to_le_bytes());
    push_kv(&mut hdr, "qwen2.feed_forward_length", 4);
    hdr.extend_from_slice(&11008u32.to_le_bytes());
    push_kv(&mut hdr, "qwen2.rope.freq_base", 6);
    hdr.extend_from_slice(&1_000_000.0f32.to_le_bytes());
    push_kv(&mut hdr, "qwen2.attention.layer_norm_rms_epsilon", 6);
    hdr.extend_from_slice(&1e-6f32.to_le_bytes());
    push_kv(&mut hdr, "t.u8", 0);
    hdr.push(200);
    push_kv(&mut hdr, "t.i8", 1);
    hdr.push((-42i8) as u8);
    push_kv(&mut hdr, "t.u16", 2);
    hdr.extend_from_slice(&50000u16.to_le_bytes());
    push_kv(&mut hdr, "t.i16", 3);
    hdr.extend_from_slice(&(-1234i16).to_le_bytes());
    push_kv(&mut hdr, "t.i32", 5);
    hdr.extend_from_slice(&(-99999i32).to_le_bytes());
    push_kv(&mut hdr, "t.bool", 7);
    hdr.push(1);
    push_kv(&mut hdr, "t.u64", 10);
    hdr.extend_from_slice(&9_000_000_000u64.to_le_bytes());
    push_kv(&mut hdr, "t.i64", 11);
    hdr.extend_from_slice(&(-9_000_000_000i64).to_le_bytes());
    push_kv(&mut hdr, "t.f64", 12);
    hdr.extend_from_slice(&3.5f64.to_le_bytes());
    push_kv(&mut hdr, "tokenizer.ggml.tokens", 9);
    hdr.extend_from_slice(&8u32.to_le_bytes());
    hdr.extend_from_slice(&3u64.to_le_bytes());
    for tok in ["<bos>", "hello", "world"] {
        push_str(&mut hdr, tok);
    }
    push_kv(&mut hdr, "tokenizer.ggml.merges", 9);
    hdr.extend_from_slice(&8u32.to_le_bytes());
    hdr.extend_from_slice(&1u64.to_le_bytes());
    push_str(&mut hdr, "he llo");

    let f16_vals: [f32; 8] = [1.0, -2.0, 0.5, 4.0, -0.25, 8.0, 0.0, 3.5];
    let f16_raw: Vec<u8> = f16_vals
        .iter()
        .flat_map(|&v| f32_to_f16(v).to_le_bytes())
        .collect();
    let mut q8_raw = Vec::new();
    for row in 0..2 {
        q8_raw.extend_from_slice(&f32_to_f16(0.5).to_le_bytes());
        for j in 0..32i8 {
            q8_raw.push((j - 16 + row) as u8);
        }
    }
    let mut q4_0_raw = f32_to_f16(0.25).to_le_bytes().to_vec();
    for j in 0..16u8 {
        q4_0_raw.push(j | ((15 - j) << 4));
    }

    let s_arr = [1u8, 2, 3, 4, 17, 34, 51, 60];
    let m_arr = [0u8, 1, 2, 3, 18, 35, 52, 61];
    let sc12 = pack_k4(&s_arr, &m_arr);
    let mut qs128 = [0u8; 128];
    for g in 0..4 {
        for l in 0..32 {
            qs128[g * 32 + l] = ((l % 16) as u8) | ((((l + g) % 16) as u8) << 4);
        }
    }
    let qh32: [u8; 32] = std::array::from_fn(|l| (l as u8).wrapping_mul(37) ^ 0x5A);
    let mut q4_k_raw = [
        f32_to_f16(0.25).to_le_bytes(),
        f32_to_f16(0.25).to_le_bytes(),
    ]
    .concat();
    q4_k_raw.extend_from_slice(&sc12);
    q4_k_raw.extend_from_slice(&qs128);
    let mut q5_k_raw = [
        f32_to_f16(0.25).to_le_bytes(),
        f32_to_f16(0.25).to_le_bytes(),
    ]
    .concat();
    q5_k_raw.extend_from_slice(&sc12);
    q5_k_raw.extend_from_slice(&qh32);
    q5_k_raw.extend_from_slice(&qs128);

    let q6_ql: Vec<u8> = (0..128).map(|i| ((i * 7 + 3) & 0xFF) as u8).collect();
    let q6_qh: Vec<u8> = (0..64).map(|i| ((i * 13 + 5) & 0xFF) as u8).collect();
    let q6_sc: Vec<u8> = (0..16).map(|i| ((i as i8) - 8) as u8).collect();
    let mut q6_k_raw = Vec::with_capacity(210);
    q6_k_raw.extend_from_slice(&q6_ql);
    q6_k_raw.extend_from_slice(&q6_qh);
    q6_k_raw.extend_from_slice(&q6_sc);
    q6_k_raw.extend_from_slice(&f32_to_f16(0.25).to_le_bytes());

    let specs: [(&str, &[u64], u32, &[u8]); 6] = [
        ("t.f16", &[4, 2], 1, &f16_raw),
        ("t.q8_0", &[32, 2], 8, &q8_raw),
        ("t.q4_0", &[32, 1], 2, &q4_0_raw),
        ("t.q4_k", &[256, 1], 12, &q4_k_raw),
        ("t.q5_k", &[256, 1], 13, &q5_k_raw),
        ("t.q6_k", &[256, 1], 14, &q6_k_raw),
    ];
    let mut data_blob = Vec::new();
    for (name, ne, ty, bytes) in specs {
        let rel_off = align_up(data_blob.len() as u64, 64);
        data_blob.resize(rel_off as usize, 0);
        data_blob.extend_from_slice(bytes);
        push_str(&mut hdr, name);
        hdr.extend_from_slice(&(ne.len() as u32).to_le_bytes());
        for &d in ne {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&ty.to_le_bytes());
        hdr.extend_from_slice(&rel_off.to_le_bytes());
    }
    let data_start = align_up(hdr.len() as u64, 64);
    hdr.resize(data_start as usize, 0);
    let mut f = File::create(&tmp.0).unwrap();
    f.write_all(&hdr).unwrap();
    f.write_all(&data_blob).unwrap();

    assert_eq!(SourceFormat::detect(&tmp.0).unwrap(), SourceFormat::Gguf);
    let src = GgufSource::open(&tmp.0).unwrap();
    assert_eq!(src.version(), 3);
    assert_eq!(src.tensor_data_offset() % 64, 0);
    let md = src.metadata();
    assert_eq!(md.arch(), Some("qwen2"));
    assert_eq!(md.hidden_size(), Some(4096));
    assert_eq!(md.num_layers(), Some(32));
    assert_eq!(md.num_heads(), Some(32));
    assert_eq!(md.num_kv_heads(), Some(8));
    assert_eq!(md.head_dim(), Some(128));
    assert_eq!(md.intermediate_size(), Some(11008));
    assert_eq!(md.rope_theta(), Some(1_000_000.0));
    assert_eq!(md.rms_norm_eps(), Some(1e-6));
    assert_eq!(md.vocab_size(), Some(3));
    assert_eq!(md.tokenizer_tokens(), Some(vec!["<bos>", "hello", "world"]));
    assert_eq!(md.tokenizer_merges(), Some(vec!["he llo"]));
    assert_eq!(md.get("t.bool").and_then(GgufValue::as_bool), Some(true));
    assert_eq!(
        md.get("t.i64").and_then(GgufValue::as_i64),
        Some(-9_000_000_000)
    );
    assert_eq!(md.get("t.f64").and_then(GgufValue::as_f64), Some(3.5));

    assert_eq!(src.meta("t.f16").unwrap().shape, vec![2, 4]);
    let got_f16: Vec<f32> = src
        .read_tensor_f16("t.f16")
        .unwrap()
        .into_iter()
        .map(f16_to_f32)
        .collect();
    assert_eq!(got_f16, f16_vals);

    let mut q8_out = vec![0u16; 32];
    dequant_q8_0_to_f16(&src.read_row_slice("t.q8_0", 1, 1).unwrap(), &mut q8_out).unwrap();
    for (j, &val) in q8_out.iter().enumerate() {
        assert_eq!(f16_to_f32(val), 0.5 * ((j as i32) - 15) as f32);
    }
    let q4_0_out = src.read_tensor_f16("t.q4_0").unwrap();
    for j in 0..16 {
        assert_eq!(f16_to_f32(q4_0_out[j]), 0.25 * (j as i32 - 8) as f32);
        assert_eq!(
            f16_to_f32(q4_0_out[j + 16]),
            0.25 * ((15 - j as i32) - 8) as f32
        );
    }
    let q4_k_out = src.read_tensor_f16("t.q4_k").unwrap();
    let q5_k_out = src.read_tensor_f16("t.q5_k").unwrap();
    for g in 0..4 {
        for l in 0..32 {
            let q1_4 = (l % 16) as f32;
            let q2_4 = ((l + g) % 16) as f32;
            assert_eq!(
                f16_to_f32(q4_k_out[g * 64 + l]),
                0.25 * s_arr[2 * g] as f32 * q1_4 - 0.25 * m_arr[2 * g] as f32
            );
            assert_eq!(
                f16_to_f32(q4_k_out[g * 64 + 32 + l]),
                0.25 * s_arr[2 * g + 1] as f32 * q2_4 - 0.25 * m_arr[2 * g + 1] as f32
            );
            let q1_5 = q1_4
                + if (qh32[l] & (1u8 << (2 * g))) != 0 {
                    16.0
                } else {
                    0.0
                };
            let q2_5 = q2_4
                + if (qh32[l] & (1u8 << (2 * g + 1))) != 0 {
                    16.0
                } else {
                    0.0
                };
            assert_eq!(
                f16_to_f32(q5_k_out[g * 64 + l]),
                0.25 * s_arr[2 * g] as f32 * q1_5 - 0.25 * m_arr[2 * g] as f32
            );
            assert_eq!(
                f16_to_f32(q5_k_out[g * 64 + 32 + l]),
                0.25 * s_arr[2 * g + 1] as f32 * q2_5 - 0.25 * m_arr[2 * g + 1] as f32
            );
        }
    }
    let q6_k_out = src.read_tensor_f16("t.q6_k").unwrap();
    for half in 0..2 {
        for l in 0..32 {
            let is = l / 16;
            let hb = q6_qh[half * 32 + l];
            let q1 = (((q6_ql[half * 64 + l] & 0x0F) | ((hb & 3) << 4)) as i32 - 32) as f32;
            let q2 =
                (((q6_ql[half * 64 + l + 32] & 0x0F) | (((hb >> 2) & 3) << 4)) as i32 - 32) as f32;
            let q3 = (((q6_ql[half * 64 + l] >> 4) | (((hb >> 4) & 3) << 4)) as i32 - 32) as f32;
            let q4 =
                (((q6_ql[half * 64 + l + 32] >> 4) | (((hb >> 6) & 3) << 4)) as i32 - 32) as f32;
            assert_eq!(
                f16_to_f32(q6_k_out[half * 128 + l]),
                0.25 * (q6_sc[half * 8 + is] as i8 as f32) * q1
            );
            assert_eq!(
                f16_to_f32(q6_k_out[half * 128 + l + 32]),
                0.25 * (q6_sc[half * 8 + is + 2] as i8 as f32) * q2
            );
            assert_eq!(
                f16_to_f32(q6_k_out[half * 128 + l + 64]),
                0.25 * (q6_sc[half * 8 + is + 4] as i8 as f32) * q3
            );
            assert_eq!(
                f16_to_f32(q6_k_out[half * 128 + l + 96]),
                0.25 * (q6_sc[half * 8 + is + 6] as i8 as f32) * q4
            );
        }
    }
}
