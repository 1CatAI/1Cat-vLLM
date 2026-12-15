// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — GGUF Q8_0 DFlash2 & standalone DMTP unit tests.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use serde_json::json;

use super::tests::{TmpGuard, bf16, decode_f16, decode_i32, write_st};
use super::{
    DFlash2SourceKind, DFlash2Spec, detect_dflash2_source, detect_dmtp_source,
    pack_dflash2_sidecar, pack_dmtp_sidecar,
};
use crate::format::align_up;
use crate::gguf::{GgufMetadata, GgufValue, f32_to_f16};
use crate::onecw_writer::{OnecwFile, OnecwWriter};
use crate::stream_writer::StreamingOnecwWriter;

fn f16b(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| f32_to_f16(v).to_le_bytes())
        .collect()
}

fn f32b(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Encodes `[rows, cols]` (`cols % 32 == 0`) as GGUF `Q8_0` blocks (2B fp16 scale + 32 x i8).
fn encode_q8_0(vals: &[f32]) -> Vec<u8> {
    assert!(vals.len().is_multiple_of(32));
    let mut out = Vec::with_capacity((vals.len() / 32) * 34);
    for blk in vals.as_chunks::<32>().0 {
        let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d = if amax == 0.0 { 0.0 } else { amax / 127.0 };
        let inv = if d == 0.0 { 0.0 } else { 1.0 / d };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        for &v in blk {
            out.push((v * inv).round().clamp(-127.0, 127.0) as i8 as u8);
        }
    }
    out
}

enum GgufKv<'a> {
    U32(&'a str, u32),
    I32(&'a str, i32),
    F32(&'a str, f32),
    Bool(&'a str, bool),
    Str(&'a str, &'a str),
    I32Arr(&'a str, &'a [i32]),
    BoolArr(&'a str, &'a [bool]),
}

fn push_gstr(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn write_gguf(path: &Path, kvs: &[GgufKv<'_>], tensors: &[(&str, Vec<usize>, u32, Vec<u8>)]) {
    let align = 32u64;
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for kv in kvs {
        match kv {
            GgufKv::U32(k, v) => {
                push_gstr(&mut buf, k);
                buf.extend_from_slice(&4u32.to_le_bytes());
                buf.extend_from_slice(&v.to_le_bytes());
            }
            GgufKv::I32(k, v) => {
                push_gstr(&mut buf, k);
                buf.extend_from_slice(&5u32.to_le_bytes());
                buf.extend_from_slice(&v.to_le_bytes());
            }
            GgufKv::F32(k, v) => {
                push_gstr(&mut buf, k);
                buf.extend_from_slice(&6u32.to_le_bytes());
                buf.extend_from_slice(&v.to_le_bytes());
            }
            GgufKv::Bool(k, v) => {
                push_gstr(&mut buf, k);
                buf.extend_from_slice(&7u32.to_le_bytes());
                buf.push(u8::from(*v));
            }
            GgufKv::Str(k, v) => {
                push_gstr(&mut buf, k);
                buf.extend_from_slice(&8u32.to_le_bytes());
                push_gstr(&mut buf, v);
            }
            GgufKv::I32Arr(k, arr) => {
                push_gstr(&mut buf, k);
                buf.extend_from_slice(&9u32.to_le_bytes());
                buf.extend_from_slice(&5u32.to_le_bytes());
                buf.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                for &x in *arr {
                    buf.extend_from_slice(&x.to_le_bytes());
                }
            }
            GgufKv::BoolArr(k, arr) => {
                push_gstr(&mut buf, k);
                buf.extend_from_slice(&9u32.to_le_bytes());
                buf.extend_from_slice(&7u32.to_le_bytes());
                buf.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                for &x in *arr {
                    buf.push(u8::from(x));
                }
            }
        }
    }
    let mut data = Vec::new();
    let mut offs = Vec::with_capacity(tensors.len());
    for (_, _, _, raw) in tensors {
        let pad = (align_up(data.len() as u64, align) as usize) - data.len();
        data.resize(data.len() + pad, 0);
        offs.push(data.len() as u64);
        data.extend_from_slice(raw);
    }
    for ((name, row_major_shape, ggml_ty, _), off) in tensors.iter().zip(offs) {
        push_gstr(&mut buf, name);
        buf.extend_from_slice(&(row_major_shape.len() as u32).to_le_bytes());
        // GGUF stores dimensions innermost-first; reverse row-major shape.
        for &d in row_major_shape.iter().rev() {
            buf.extend_from_slice(&(d as u64).to_le_bytes());
        }
        buf.extend_from_slice(&ggml_ty.to_le_bytes());
        buf.extend_from_slice(&off.to_le_bytes());
    }
    let pad = (align_up(buf.len() as u64, align) as usize) - buf.len();
    buf.resize(buf.len() + pad, 0);
    buf.extend_from_slice(&data);
    fs::write(path, buf).unwrap();
}

#[test]
fn gguf_q8_0_dflash2_tp2_pack_and_dequant_verification() {
    let tmp = TmpGuard::new("gguf_tp2");
    let gdir = tmp.0.join("gguf_src");
    let odir = tmp.0.join("out");
    fs::create_dir_all(&gdir).unwrap();
    let gguf_path = gdir.join("Qwen3.8-27B-DFlash2-Q8_0.gguf");

    let kvs = vec![
        GgufKv::Str("general.architecture", "dflash"),
        GgufKv::U32("dflash.block_count", 1),
        GgufKv::U32("dflash.embedding_length", 32),
        GgufKv::U32("dflash.feed_forward_length", 32),
        GgufKv::U32("dflash.attention.head_count", 4),
        GgufKv::U32("dflash.attention.head_count_kv", 2),
        GgufKv::U32("dflash.attention.key_length", 8),
        GgufKv::U32("dflash.block_size", 8),
        GgufKv::U32("dflash.conv_kernel_size", 2),
        GgufKv::U32("dflash.conv_group_size", 8),
        GgufKv::Bool("dflash.attention.causal", false),
        GgufKv::BoolArr("dflash.attention.sliding_window_pattern", &[false]),
        GgufKv::F32("dflash.rope.freq_base", 10_000_000.0),
        // 1-based layer IDs per llama.cpp / v1.6.1 gguf_config.py -> [5, 19, 33, 47, 61]
        GgufKv::I32Arr("dflash.target_layers", &[6, 20, 34, 48, 62]),
        GgufKv::I32("tokenizer.ggml.mask_token_id", 248_070),
    ];

    let mut q_vals = vec![0.0f32; 32 * 32];
    for r in 0..32 {
        for c in 0..32 {
            q_vals[r * 32 + c] = if r < 16 { 1.0 } else { -2.0 };
        }
    }
    let mut o_vals = vec![0.0f32; 32 * 32];
    for r in 0..32 {
        for c in 0..32 {
            o_vals[r * 32 + c] = if c < 16 { 0.5 } else { -1.5 };
        }
    }
    // GGML types: 0 = F32, 1 = F16, 8 = Q8_0.
    let tensors = vec![
        (
            "fc.weight",
            vec![32, 160],
            8,
            encode_q8_0(&vec![0.5; 32 * 160]),
        ),
        ("enc.output_norm.weight", vec![32], 0, f32b(&[1.0; 32])),
        ("output_norm.weight", vec![32], 0, f32b(&[1.25; 32])),
        ("blk.0.attn_norm.weight", vec![32], 0, f32b(&[1.0; 32])),
        ("blk.0.ffn_norm.weight", vec![32], 0, f32b(&[1.0; 32])),
        ("blk.0.attn_q_norm.weight", vec![8], 0, f32b(&[1.0; 8])),
        ("blk.0.attn_k_norm.weight", vec![8], 0, f32b(&[1.0; 8])),
        (
            "blk.0.attn_conv_base",
            vec![2, 2, 32],
            1,
            f16b(&[0.25; 128]),
        ),
        (
            "blk.0.attn_conv_proj.weight",
            vec![16, 32],
            8,
            encode_q8_0(&vec![0.5; 16 * 32]),
        ),
        ("blk.0.ffn_conv_base", vec![2, 2, 32], 1, f16b(&[0.75; 128])),
        (
            "blk.0.ffn_conv_proj.weight",
            vec![16, 32],
            8,
            encode_q8_0(&vec![0.5; 16 * 32]),
        ),
        ("blk.0.attn_q.weight", vec![32, 32], 8, encode_q8_0(&q_vals)),
        (
            "blk.0.attn_k.weight",
            vec![16, 32],
            8,
            encode_q8_0(&vec![1.0; 16 * 32]),
        ),
        (
            "blk.0.attn_v.weight",
            vec![16, 32],
            8,
            encode_q8_0(&vec![-1.0; 16 * 32]),
        ),
        (
            "blk.0.attn_output.weight",
            vec![32, 32],
            8,
            encode_q8_0(&o_vals),
        ),
        (
            "blk.0.ffn_gate.weight",
            vec![32, 32],
            8,
            encode_q8_0(&vec![2.0; 32 * 32]),
        ),
        (
            "blk.0.ffn_up.weight",
            vec![32, 32],
            8,
            encode_q8_0(&vec![-3.0; 32 * 32]),
        ),
        (
            "blk.0.ffn_down.weight",
            vec![32, 32],
            8,
            encode_q8_0(&vec![0.5; 32 * 32]),
        ),
    ];
    write_gguf(&gguf_path, &kvs, &tensors);

    assert_eq!(
        detect_dflash2_source(&gguf_path).unwrap(),
        Some(DFlash2SourceKind::Gguf)
    );
    assert_eq!(
        detect_dflash2_source(&gdir).unwrap(),
        Some(DFlash2SourceKind::Gguf)
    );

    let mut writers = vec![
        OnecwWriter::create(odir.join("r0.1cw"), 0, 2, 2, 1, "dflash2", true, false).unwrap(),
        OnecwWriter::create(odir.join("r1.1cw"), 1, 2, 2, 1, "dflash2", true, false).unwrap(),
    ];
    let spec = pack_dflash2_sidecar(&gguf_path, &mut writers, 2).unwrap();
    for w in writers {
        w.finish().unwrap();
    }
    assert_eq!(spec.source_kind, DFlash2SourceKind::Gguf);
    assert_eq!(spec.target_layer_ids, vec![5, 19, 33, 47, 61]);
    assert_eq!(spec.sliding_window, 0);
    assert!(!spec.is_causal);

    let f0 = OnecwFile::open(&odir.join("r0.1cw")).unwrap();
    let f1 = OnecwFile::open(&odir.join("r1.1cw")).unwrap();
    let meta = decode_i32(&f0.read_tensor_bytes("dflash2.meta").unwrap().unwrap());
    assert_eq!(meta[10], 0); // sliding_window == 0
    assert_eq!(meta[11..17], [5, 5, 19, 33, 47, 61]);
    assert_eq!(meta[20], 0);
    assert_eq!(
        f0.tensor("dflash2.layers.0.attention_conv.base_kernel")
            .unwrap()
            .shape,
        vec![2, 2, 32]
    );

    let q0 = decode_f16(
        &f0.read_tensor_bytes("dflash2.layers.0.self_attn.q_proj.weight")
            .unwrap()
            .unwrap(),
    );
    let q1 = decode_f16(
        &f1.read_tensor_bytes("dflash2.layers.0.self_attn.q_proj.weight")
            .unwrap()
            .unwrap(),
    );
    assert!(q0.iter().all(|&v| (v - 1.0).abs() < 0.02));
    assert!(q1.iter().all(|&v| (v + 2.0).abs() < 0.04));
    let o0 = decode_f16(
        &f0.read_tensor_bytes("dflash2.layers.0.self_attn.o_proj.weight")
            .unwrap()
            .unwrap(),
    );
    let o1 = decode_f16(
        &f1.read_tensor_bytes("dflash2.layers.0.self_attn.o_proj.weight")
            .unwrap()
            .unwrap(),
    );
    assert!(o0.iter().all(|&v| (v - 0.5).abs() < 0.02));
    assert!(o1.iter().all(|&v| (v + 1.5).abs() < 0.03));
    let gu0 = decode_f16(
        &f0.read_tensor_bytes("dflash2.layers.0.mlp.gate_up_proj.weight")
            .unwrap()
            .unwrap(),
    );
    assert_eq!(
        f0.tensor("dflash2.layers.0.mlp.gate_up_proj.weight")
            .unwrap()
            .shape,
        vec![32, 32]
    );
    assert!(gu0[..512].iter().all(|&v| (v - 2.0).abs() < 0.04));
    assert!(gu0[512..].iter().all(|&v| (v + 3.0).abs() < 0.06));
}

#[test]
fn gguf_detection_rejects_non_dflash_and_bad_target_layers() {
    let tmp = TmpGuard::new("gguf_reject");
    let qwen_gguf = tmp.0.join("qwen2.gguf");
    write_gguf(
        &qwen_gguf,
        &[
            GgufKv::Str("general.architecture", "qwen2"),
            GgufKv::U32("qwen2.block_count", 1),
        ],
        &[],
    );
    assert_eq!(detect_dflash2_source(&qwen_gguf).unwrap(), None);

    let make_meta = |targets: Vec<GgufValue>| {
        let mut m = HashMap::new();
        m.insert(
            "general.architecture".into(),
            GgufValue::String("dflash".into()),
        );
        m.insert("dflash.block_count".into(), GgufValue::U32(1));
        m.insert("dflash.embedding_length".into(), GgufValue::U32(32));
        m.insert("dflash.feed_forward_length".into(), GgufValue::U32(32));
        m.insert("dflash.attention.head_count".into(), GgufValue::U32(4));
        m.insert("dflash.target_layers".into(), GgufValue::Array(targets));
        GgufMetadata::from_map(m)
    };
    assert!(
        DFlash2Spec::from_gguf_metadata(&make_meta(vec![GgufValue::I32(0), GgufValue::I32(5)]))
            .is_err()
    );
    assert!(
        DFlash2Spec::from_gguf_metadata(&make_meta(vec![GgufValue::I32(6), GgufValue::I32(6)]))
            .is_err()
    );
}

#[test]
fn standalone_dmtp_hc_and_gated_q_packs_tp2() {
    let tmp = TmpGuard::new("dmtp_hc_tp2");
    let mdir = tmp.0.join("flash_next_dmtp");
    let odir = tmp.0.join("out");
    fs::create_dir_all(&mdir).unwrap();
    fs::write(
        mdir.join("config.json"),
        serde_json::to_vec(&json!({
            "num_nextn_predict_layers": 5, "hidden_size": 32,
            "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 8
        }))
        .unwrap(),
    )
    .unwrap();

    // Interleaved [Q_h0, G_h0, Q_h1, G_h1, Q_h2, G_h2, Q_h3, G_h3] (4 heads, head_dim=8 => 64 rows).
    let mut q_inter = vec![0.0f32; 64 * 32];
    for h in 0..4 {
        for r in 0..8 {
            for c in 0..32 {
                q_inter[((2 * h) * 8 + r) * 32 + c] = (h as f32) + 1.0;
                q_inter[((2 * h + 1) * 8 + r) * 32 + c] = -((h as f32) + 1.0);
            }
        }
    }
    let mut owned: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = vec![
        (
            "pre_fc_norm_embedding.weight".into(),
            "BF16",
            vec![32],
            bf16(&[1.0; 32]),
        ),
        (
            "pre_fc_norm_hidden.weight".into(),
            "BF16",
            vec![64],
            bf16(&[1.0; 64]),
        ),
        (
            "fc_embedding.weight".into(),
            "BF16",
            vec![32, 32],
            bf16(&vec![0.5; 1024]),
        ),
        (
            "fc_hidden.weight".into(),
            "BF16",
            vec![32, 32],
            bf16(&vec![0.5; 1024]),
        ),
        (
            "hyper_connection_mixer.hc_norm.weight".into(),
            "BF16",
            vec![32],
            bf16(&[1.0; 32]),
        ),
        (
            "hyper_connection_mixer.input_mix_weight_down.weight".into(),
            "BF16",
            vec![8, 64],
            bf16(&vec![0.5; 512]),
        ),
        (
            "hyper_connection_mixer.input_mix_weight_up.weight".into(),
            "BF16",
            vec![64, 8],
            bf16(&vec![0.5; 512]),
        ),
        (
            "layers.0.self_attn.q_proj.weight".into(),
            "BF16",
            vec![64, 32],
            bf16(&q_inter),
        ),
        (
            "layers.0.self_attn.k_proj.weight".into(),
            "BF16",
            vec![8, 32],
            bf16(&vec![2.0; 256]),
        ),
        (
            "layers.0.self_attn.v_proj.weight".into(),
            "BF16",
            vec![8, 32],
            bf16(&vec![3.0; 256]),
        ),
        (
            "layers.0.self_attn.o_proj.weight".into(),
            "BF16",
            vec![32, 32],
            bf16(&vec![0.5; 1024]),
        ),
        (
            "layers.0.mlp.gate_proj.weight".into(),
            "BF16",
            vec![16, 32],
            bf16(&vec![1.0; 512]),
        ),
        (
            "layers.0.mlp.up_proj.weight".into(),
            "BF16",
            vec![16, 32],
            bf16(&vec![2.0; 512]),
        ),
        (
            "layers.0.mlp.down_proj.weight".into(),
            "BF16",
            vec![32, 16],
            bf16(&vec![0.5; 512]),
        ),
        (
            "layers.0.mlp.shared_expert.gate_proj.weight".into(),
            "BF16",
            vec![8, 32],
            bf16(&vec![1.0; 256]),
        ),
        (
            "layers.0.mlp.shared_expert.up_proj.weight".into(),
            "BF16",
            vec![8, 32],
            bf16(&vec![2.0; 256]),
        ),
        (
            "layers.0.mlp.shared_expert.down_proj.weight".into(),
            "BF16",
            vec![32, 8],
            bf16(&vec![0.5; 256]),
        ),
        (
            "lm_head.weight".into(),
            "BF16",
            vec![16, 32],
            bf16(&vec![1.0; 512]),
        ),
    ];
    for hc in ["attn_hyper_connection", "mlp_hyper_connection"] {
        owned.push((
            format!("layers.0.{hc}.hc_norm.weight"),
            "BF16",
            vec![32],
            bf16(&[1.0; 32]),
        ));
        owned.push((
            format!("layers.0.{hc}.input_mix_weight_down.weight"),
            "BF16",
            vec![8, 64],
            bf16(&vec![0.5; 512]),
        ));
        owned.push((
            format!("layers.0.{hc}.input_mix_weight_up.weight"),
            "BF16",
            vec![64, 8],
            bf16(&vec![0.5; 512]),
        ));
        owned.push((
            format!("layers.0.{hc}.block_inject_weight.weight"),
            "BF16",
            vec![2, 64],
            bf16(&vec![0.5; 128]),
        ));
    }
    let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = owned
        .iter()
        .map(|(k, d, s, b)| (k.as_str(), *d, s.clone(), b.clone()))
        .collect();
    write_st(&mdir.join("model.safetensors"), &refs);

    let spec = detect_dmtp_source(&mdir).unwrap().unwrap();
    assert!(spec.use_hc && spec.attn_output_gate && spec.num_steps == 5 && spec.num_layers == 1);

    let mut writers = vec![
        StreamingOnecwWriter::create(odir.join("r0.1cw"), 0, 2, 2, 1, 0, None, None, "dmtp", true)
            .unwrap(),
        StreamingOnecwWriter::create(odir.join("r1.1cw"), 1, 2, 2, 1, 0, None, None, "dmtp", true)
            .unwrap(),
    ];
    pack_dmtp_sidecar(&mdir, &mut writers, 2).unwrap();
    for w in writers {
        w.finish().unwrap();
    }

    let f0 = OnecwFile::open(&odir.join("r0.1cw")).unwrap();
    let f1 = OnecwFile::open(&odir.join("r1.1cw")).unwrap();
    assert_eq!(
        decode_i32(&f0.read_tensor_bytes("mtp.config_meta").unwrap().unwrap()),
        vec![5, 1, 1, 32]
    );
    // Rank 0 holds heads 0,1 (+1,+2 for Q; -1,-2 for Gate); rank 1 holds heads 2,3 (+3,+4; -3,-4).
    let q0 = decode_f16(
        &f0.read_tensor_bytes("mtp.layers.0.self_attn.q_proj.weight")
            .unwrap()
            .unwrap(),
    );
    let g0 = decode_f16(
        &f0.read_tensor_bytes("mtp.layers.0.self_attn.q_gate_proj.weight")
            .unwrap()
            .unwrap(),
    );
    let q1 = decode_f16(
        &f1.read_tensor_bytes("mtp.layers.0.self_attn.q_proj.weight")
            .unwrap()
            .unwrap(),
    );
    let g1 = decode_f16(
        &f1.read_tensor_bytes("mtp.layers.0.self_attn.q_gate_proj.weight")
            .unwrap()
            .unwrap(),
    );
    assert!(q0[..256].iter().all(|&v| v == 1.0) && q0[256..].iter().all(|&v| v == 2.0));
    assert!(g0[..256].iter().all(|&v| v == -1.0) && g0[256..].iter().all(|&v| v == -2.0));
    assert!(q1[..256].iter().all(|&v| v == 3.0) && q1[256..].iter().all(|&v| v == 4.0));
    assert!(g1[..256].iter().all(|&v| v == -3.0) && g1[256..].iter().all(|&v| v == -4.0));
    // num_kv_heads=1 replicated across TP=2 -> each rank gets full [8, 32].
    assert_eq!(
        f1.tensor("mtp.layers.0.self_attn.k_proj.weight")
            .unwrap()
            .shape,
        vec![8, 32]
    );
    assert_eq!(
        f0.tensor("mtp.layers.0.mlp.shared_expert.gate_up_proj.weight")
            .unwrap()
            .shape,
        vec![8, 32]
    );
    assert_eq!(f1.tensor("mtp.lm_head.weight").unwrap().shape, vec![8, 32]);
}
