// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Unit tests for MoE WNA16 (AWQ, GPTQ, W8A16) 3D stacked expert packing.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Value, json};

use super::*;
use crate::onecw_writer::OnecwFile;
use crate::pack_wna16_unpack::{AWQ_REVERSE_ORDER, bytes_to_u16s};
use crate::{HfPackOptions, f32_to_f16};

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "onecat_wna16_moe_{tag}_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_st(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
    let (mut hdr, mut payload) = (serde_json::Map::new(), Vec::new());
    for (name, dtype, shape, bytes) in tensors {
        let s = payload.len();
        payload.extend_from_slice(bytes);
        hdr.insert(
            (*name).into(),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [s, payload.len()]}),
        );
    }
    let hb = serde_json::to_vec(&Value::Object(hdr)).unwrap();
    let mut f = File::create(path).unwrap();
    f.write_all(&(hb.len() as u64).to_le_bytes()).unwrap();
    f.write_all(&hb).unwrap();
    f.write_all(&payload).unwrap();
}

fn f16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| f32_to_f16(v).to_le_bytes())
        .collect()
}

fn u32_bytes(vals: &[u32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn pack_awq_word(q8: &[u8]) -> u32 {
    let mut w = 0u32;
    for c in 0..8 {
        w |= ((q8[c] & 0x0F) as u32) << (4 * AWQ_REVERSE_ORDER[c]);
    }
    w
}

fn make_awq_tensor(
    k: usize,
    n: usize,
    gs: usize,
    q_fn: impl Fn(usize, usize) -> u8,
    sc: f32,
    zp: u8,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut qw = vec![0u32; k * (n / 8)];
    for ki in 0..k {
        for np in 0..(n / 8) {
            let q8: Vec<u8> = (0..8).map(|c| q_fn(ki, np * 8 + c)).collect();
            qw[ki * (n / 8) + np] = pack_awq_word(&q8);
        }
    }
    let ng = k / gs;
    (
        u32_bytes(&qw),
        f16_bytes(&vec![sc; ng * n]),
        u32_bytes(&vec![pack_awq_word(&[zp; 8]); ng * (n / 8)]),
    )
}

#[test]
fn moe_awq_4bit_packs_tp2_row_major_and_qpn_with_shared_expert() {
    let tmp = TempDir::new("awq_moe");
    let (model_dir, out_rm, out_qpn) = (
        tmp.0.join("model"),
        tmp.0.join("out_rm"),
        tmp.0.join("out_qpn"),
    );
    fs::create_dir_all(&model_dir).unwrap();
    let cfg = json!({
        "architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3_moe",
        "hidden_size": 64, "intermediate_size": 64, "moe_intermediate_size": 64,
        "num_experts": 4, "num_experts_per_tok": 2,
        "vocab_size": 8, "num_hidden_layers": 1,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
        "tie_word_embeddings": true,
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 32, "zero_point": true}
    });
    fs::write(
        model_dir.join("config.json"),
        serde_json::to_vec(&cfg).unwrap(),
    )
    .unwrap();

    let mut st: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = vec![
        (
            "model.embed_tokens.weight".into(),
            "F16",
            vec![8, 64],
            f16_bytes(&[1.0; 512]),
        ),
        (
            "model.norm.weight".into(),
            "F16",
            vec![64],
            f16_bytes(&[1.0; 64]),
        ),
        (
            "model.layers.0.input_layernorm.weight".into(),
            "F16",
            vec![64],
            f16_bytes(&[1.0; 64]),
        ),
        (
            "model.layers.0.post_attention_layernorm.weight".into(),
            "F16",
            vec![64],
            f16_bytes(&[1.0; 64]),
        ),
        (
            "model.layers.0.mlp.gate.weight".into(),
            "F16",
            vec![4, 64],
            f16_bytes(&[0.25; 256]),
        ),
        (
            "model.layers.0.mlp.shared_expert_gate.weight".into(),
            "F16",
            vec![64],
            f16_bytes(&[0.5; 64]),
        ),
    ];
    let push_awq = |st: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
                    p: &str,
                    k: usize,
                    n: usize,
                    (qw, sc, qz): (Vec<u8>, Vec<u8>, Vec<u8>)| {
        st.push((format!("{p}.qweight"), "I32", vec![k, n / 8], qw));
        st.push((format!("{p}.scales"), "F16", vec![k / 32, n], sc));
        st.push((format!("{p}.qzeros"), "I32", vec![k / 32, n / 8], qz));
    };
    push_awq(
        &mut st,
        "model.layers.0.self_attn.q_proj",
        64,
        64,
        make_awq_tensor(64, 64, 32, |_, _| 9, 0.5, 5),
    );
    push_awq(
        &mut st,
        "model.layers.0.self_attn.k_proj",
        64,
        32,
        make_awq_tensor(64, 32, 32, |_, _| 8, 0.5, 5),
    );
    push_awq(
        &mut st,
        "model.layers.0.self_attn.v_proj",
        64,
        32,
        make_awq_tensor(64, 32, 32, |_, _| 7, 0.5, 5),
    );
    push_awq(
        &mut st,
        "model.layers.0.self_attn.o_proj",
        64,
        64,
        make_awq_tensor(64, 64, 32, |_, _| 6, 0.5, 5),
    );

    // 4 experts with distinct values per expert and distinct rank0 vs rank1 halves.
    for e in 0..4usize {
        let gq = (6 + e) as u8; // gate value = 0.5 * (gq - 5)
        let uq = (10 + e) as u8; // up value = 0.5 * (uq - 5)
        push_awq(
            &mut st,
            &format!("model.layers.0.mlp.experts.{e}.gate_proj"),
            64,
            64,
            make_awq_tensor(64, 64, 32, |_, _| gq, 0.5, 5),
        );
        push_awq(
            &mut st,
            &format!("model.layers.0.mlp.experts.{e}.up_proj"),
            64,
            64,
            make_awq_tensor(64, 64, 32, |_, _| uq, 0.5, 5),
        );
        push_awq(
            &mut st,
            &format!("model.layers.0.mlp.experts.{e}.down_proj"),
            64,
            64,
            make_awq_tensor(
                64,
                64,
                32,
                |k, _| {
                    if k < 32 {
                        (7 + e) as u8
                    } else {
                        (11 + e) as u8
                    }
                },
                0.5,
                5,
            ),
        );
    }
    push_awq(
        &mut st,
        "model.layers.0.mlp.shared_expert.gate_proj",
        64,
        64,
        make_awq_tensor(64, 64, 32, |_, _| 9, 0.5, 5),
    );
    push_awq(
        &mut st,
        "model.layers.0.mlp.shared_expert.up_proj",
        64,
        64,
        make_awq_tensor(64, 64, 32, |_, _| 8, 0.5, 5),
    );
    push_awq(
        &mut st,
        "model.layers.0.mlp.shared_expert.down_proj",
        64,
        64,
        make_awq_tensor(64, 64, 32, |_, _| 7, 0.5, 5),
    );

    let st_refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = st
        .iter()
        .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
        .collect();
    write_st(&model_dir.join("model.safetensors"), &st_refs);

    let wcfg = detect_wna16_config(&model_dir).unwrap().unwrap();
    // 1. ROW_MAJOR pack + exact dequant verification per expert.
    let opts_rm = HfPackOptions {
        tp_size: 2,
        pp_size: 1,
        prepack_qpn2: false,
        dedup_replicated: true,
        ..HfPackOptions::default()
    };
    pack_wna16_to_onecw(&model_dir, &model_dir, &out_rm, &wcfg, &opts_rm).unwrap();

    let f0 = OnecwFile::open(&out_rm.join("rank0.1cw")).unwrap();
    let f1 = OnecwFile::open(&out_rm.join("rank1.1cw")).unwrap();
    assert_eq!(
        f0.tensor("layers.0.mlp.gate.weight").unwrap().shape,
        vec![4, 64]
    );
    assert_eq!(
        f0.tensor("layers.0.mlp.shared_expert_gate.weight")
            .unwrap()
            .shape,
        vec![1, 64]
    );
    assert_eq!(
        f0.tensor("layers.0.mlp.shared_expert.gate_up_proj.qweight")
            .unwrap()
            .shape,
        vec![64, 64]
    );
    assert_eq!(
        f0.tensor("layers.0.mlp.shared_expert.down_proj.qweight")
            .unwrap()
            .shape,
        vec![64, 32]
    );

    let w13_m = f0.tensor("layers.0.mlp.experts.w13.qweight").unwrap();
    let s13_m = f0.tensor("layers.0.mlp.experts.w13.scales").unwrap();
    let w2_m = f1.tensor("layers.0.mlp.experts.w2.qweight").unwrap();
    let s2_m = f1.tensor("layers.0.mlp.experts.w2.scales").unwrap();
    assert_eq!(
        (
            w13_m.dtype.as_str(),
            w13_m.layout.as_str(),
            w13_m.shape.as_slice()
        ),
        ("int4_awq", "row_major", &[4, 64, 64][..])
    );
    assert_eq!(s13_m.shape, vec![4, 64, 2]);
    assert_eq!(
        (
            w2_m.dtype.as_str(),
            w2_m.layout.as_str(),
            w2_m.shape.as_slice()
        ),
        ("int4_awq", "row_major", &[4, 64, 32][..])
    );
    assert_eq!(s2_m.shape, vec![4, 64, 1]);

    // Check dequant values for expert 2 on rank 1 (`w13`: gate=0.5*(8-5)=1.5, up=0.5*(12-5)=3.5; `w2`: rank1 k>=32 -> 0.5*(13-5)=4.0).
    let w13_qw_all = f1
        .read_tensor_bytes("layers.0.mlp.experts.w13.qweight")
        .unwrap()
        .unwrap();
    let w13_sc_all = bytes_to_u16s(
        &f1.read_tensor_bytes("layers.0.mlp.experts.w13.scales")
            .unwrap()
            .unwrap(),
    );
    let w13_qz_all = bytes_to_u16s(
        &f1.read_tensor_bytes("layers.0.mlp.experts.w13.qzeros")
            .unwrap()
            .unwrap(),
    );
    let e2 = 2usize;
    let e2_w13 = Wna16Linear {
        qweight: w13_qw_all[e2 * 64 * 32..(e2 + 1) * 64 * 32].to_vec(),
        scales: w13_sc_all[e2 * 64 * 2..(e2 + 1) * 64 * 2].to_vec(),
        qzeros: Some(w13_qz_all[e2 * 64 * 2..(e2 + 1) * 64 * 2].to_vec()),
        n: 64,
        k: 64,
        bits: 4,
        group_size: 32,
        dtype_str: "int4_awq",
    };
    let v13 = dequant_wna16_to_f32(&e2_w13);
    assert!((v13[0] - 1.5).abs() < 1e-5); // gate row 0
    assert!((v13[32 * 64] - 3.5).abs() < 1e-5); // up row 0

    let w2_qw_all = f1
        .read_tensor_bytes("layers.0.mlp.experts.w2.qweight")
        .unwrap()
        .unwrap();
    let w2_sc_all = bytes_to_u16s(
        &f1.read_tensor_bytes("layers.0.mlp.experts.w2.scales")
            .unwrap()
            .unwrap(),
    );
    let w2_qz_all = bytes_to_u16s(
        &f1.read_tensor_bytes("layers.0.mlp.experts.w2.qzeros")
            .unwrap()
            .unwrap(),
    );
    let e2_w2 = Wna16Linear {
        qweight: w2_qw_all[e2 * 64 * 16..(e2 + 1) * 64 * 16].to_vec(),
        scales: w2_sc_all[e2 * 64..(e2 + 1) * 64].to_vec(),
        qzeros: Some(w2_qz_all[e2 * 64..(e2 + 1) * 64].to_vec()),
        n: 64,
        k: 32,
        bits: 4,
        group_size: 32,
        dtype_str: "int4_awq",
    };
    let v2 = dequant_wna16_to_f32(&e2_w2);
    assert!((v2[0] - 4.0).abs() < 1e-5);

    // 2. AWQ_QPN prepack verification (transposed scale/zero shapes [E, ng, N]).
    let opts_qpn = HfPackOptions {
        tp_size: 2,
        pp_size: 1,
        prepack_qpn2: true,
        dedup_replicated: true,
        ..HfPackOptions::default()
    };
    pack_wna16_to_onecw(&model_dir, &model_dir, &out_qpn, &wcfg, &opts_qpn).unwrap();
    let q0 = OnecwFile::open(&out_qpn.join("rank0.1cw")).unwrap();
    assert_eq!(
        q0.tensor("layers.0.mlp.experts.w13.qweight")
            .unwrap()
            .layout,
        "awq_qpn"
    );
    assert_eq!(
        q0.tensor("layers.0.mlp.experts.w13.scales").unwrap().shape,
        vec![4, 2, 64]
    );
    assert_eq!(
        q0.tensor("layers.0.mlp.experts.w13.qzeros").unwrap().shape,
        vec![4, 2, 64]
    );
    assert_eq!(
        q0.tensor("layers.0.mlp.experts.w2.qweight").unwrap().layout,
        "awq_qpn"
    );
    assert_eq!(
        q0.tensor("layers.0.mlp.experts.w2.scales").unwrap().shape,
        vec![4, 1, 64]
    );
}

#[test]
fn moe_gptq_mixtral_and_ct_w8a16_pack_tp2_exact() {
    // 1. Mixtral GPTQ 4-bit symmetric (`block_sparse_moe.experts.{e}.{w1,w3,w2}`).
    let tmp = TempDir::new("gptq_w8_moe");
    let (gptq_dir, gptq_out) = (tmp.0.join("mixtral_gptq"), tmp.0.join("out_gptq"));
    fs::create_dir_all(&gptq_dir).unwrap();
    let gcfg = json!({
        "architectures": ["MixtralForCausalLM"], "model_type": "mixtral",
        "hidden_size": 64, "intermediate_size": 64, "num_local_experts": 2,
        "vocab_size": 8, "num_hidden_layers": 1,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
        "tie_word_embeddings": true,
        "quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 32, "sym": true}
    });
    fs::write(
        gptq_dir.join("config.json"),
        serde_json::to_vec(&gcfg).unwrap(),
    )
    .unwrap();
    let g_qw64 = u32_bytes(&[0xAAAA_AAAAu32; 8 * 64]);
    let g_qw32 = u32_bytes(&[0xAAAA_AAAAu32; 8 * 32]);
    let g_sc64 = f16_bytes(&[0.5; 2 * 64]);
    let g_sc32 = f16_bytes(&[0.5; 2 * 32]);
    let mut gst: Vec<(String, &str, Vec<usize>, Vec<u8>)> = vec![
        (
            "model.embed_tokens.weight".into(),
            "F16",
            vec![8, 64],
            f16_bytes(&[1.0; 512]),
        ),
        (
            "model.norm.weight".into(),
            "F16",
            vec![64],
            f16_bytes(&[1.0; 64]),
        ),
        (
            "model.layers.0.input_layernorm.weight".into(),
            "F16",
            vec![64],
            f16_bytes(&[1.0; 64]),
        ),
        (
            "model.layers.0.post_attention_layernorm.weight".into(),
            "F16",
            vec![64],
            f16_bytes(&[1.0; 64]),
        ),
        (
            "model.layers.0.block_sparse_moe.gate.weight".into(),
            "F16",
            vec![2, 64],
            f16_bytes(&[0.5; 128]),
        ),
        (
            "model.layers.0.self_attn.q_proj.qweight".into(),
            "I32",
            vec![8, 64],
            g_qw64.clone(),
        ),
        (
            "model.layers.0.self_attn.q_proj.scales".into(),
            "F16",
            vec![2, 64],
            g_sc64.clone(),
        ),
        (
            "model.layers.0.self_attn.k_proj.qweight".into(),
            "I32",
            vec![8, 32],
            g_qw32.clone(),
        ),
        (
            "model.layers.0.self_attn.k_proj.scales".into(),
            "F16",
            vec![2, 32],
            g_sc32.clone(),
        ),
        (
            "model.layers.0.self_attn.v_proj.qweight".into(),
            "I32",
            vec![8, 32],
            g_qw32,
        ),
        (
            "model.layers.0.self_attn.v_proj.scales".into(),
            "F16",
            vec![2, 32],
            g_sc32,
        ),
        (
            "model.layers.0.self_attn.o_proj.qweight".into(),
            "I32",
            vec![8, 64],
            g_qw64.clone(),
        ),
        (
            "model.layers.0.self_attn.o_proj.scales".into(),
            "F16",
            vec![2, 64],
            g_sc64.clone(),
        ),
    ];
    for e in 0..2usize {
        for p in ["w1", "w3", "w2"] {
            gst.push((
                format!("model.layers.0.block_sparse_moe.experts.{e}.{p}.qweight"),
                "I32",
                vec![8, 64],
                g_qw64.clone(),
            ));
            gst.push((
                format!("model.layers.0.block_sparse_moe.experts.{e}.{p}.scales"),
                "F16",
                vec![2, 64],
                g_sc64.clone(),
            ));
        }
    }
    let gst_refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = gst
        .iter()
        .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
        .collect();
    write_st(&gptq_dir.join("model.safetensors"), &gst_refs);

    let gwcfg = detect_wna16_config(&gptq_dir).unwrap().unwrap();
    let opts = HfPackOptions {
        tp_size: 2,
        pp_size: 1,
        prepack_qpn2: true,
        dedup_replicated: true,
        ..HfPackOptions::default()
    };
    pack_wna16_to_onecw(&gptq_dir, &gptq_dir, &gptq_out, &gwcfg, &opts).unwrap();
    let gf0 = OnecwFile::open(&gptq_out.join("rank0.1cw")).unwrap();
    assert_eq!(
        gf0.tensor("layers.0.mlp.experts.w13.qweight")
            .unwrap()
            .dtype,
        "int4_gptq"
    );
    assert_eq!(
        gf0.tensor("layers.0.mlp.experts.w13.qweight")
            .unwrap()
            .layout,
        "awq_qpn"
    );
    assert_eq!(
        gf0.tensor("layers.0.mlp.experts.w13.qweight")
            .unwrap()
            .shape,
        vec![2, 64, 64]
    );
    assert!(gf0.tensor("layers.0.mlp.experts.w13.qzeros").is_none());

    // 2. Compressed-Tensors W8A16 per-channel MoE (INT8, group_size=-1).
    let (w8_dir, w8_out) = (tmp.0.join("ct_w8_moe"), tmp.0.join("out_w8"));
    fs::create_dir_all(&w8_dir).unwrap();
    let w8cfg = json!({
        "architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3_moe",
        "hidden_size": 64, "moe_intermediate_size": 64, "num_experts": 2,
        "vocab_size": 8, "num_hidden_layers": 1,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
        "tie_word_embeddings": true,
        "quantization_config": {
            "quant_method": "compressed-tensors", "format": "int-quantized",
            "config_groups": {"group_0": {
                "weights": {"num_bits": 8, "type": "int", "symmetric": true, "strategy": "channel"},
                "input_activations": null
            }}
        }
    });
    fs::write(
        w8_dir.join("config.json"),
        serde_json::to_vec(&w8cfg).unwrap(),
    )
    .unwrap();
    let i8_64x64 = vec![4u8; 64 * 64];
    let i8_32x64 = vec![2u8; 32 * 64];
    let sc_64 = f16_bytes(&[0.25; 64]);
    let sc_32 = f16_bytes(&[0.25; 32]);
    let mut w8st: Vec<(String, &str, Vec<usize>, Vec<u8>)> = vec![
        (
            "model.embed_tokens.weight".into(),
            "F16",
            vec![8, 64],
            f16_bytes(&[1.0; 512]),
        ),
        (
            "model.norm.weight".into(),
            "F16",
            vec![64],
            f16_bytes(&[1.0; 64]),
        ),
        (
            "model.layers.0.input_layernorm.weight".into(),
            "F16",
            vec![64],
            f16_bytes(&[1.0; 64]),
        ),
        (
            "model.layers.0.post_attention_layernorm.weight".into(),
            "F16",
            vec![64],
            f16_bytes(&[1.0; 64]),
        ),
        (
            "model.layers.0.mlp.gate.weight".into(),
            "F16",
            vec![2, 64],
            f16_bytes(&[0.5; 128]),
        ),
        (
            "model.layers.0.self_attn.q_proj.weight".into(),
            "I8",
            vec![64, 64],
            i8_64x64.clone(),
        ),
        (
            "model.layers.0.self_attn.q_proj.weight_scale".into(),
            "F16",
            vec![64, 1],
            sc_64.clone(),
        ),
        (
            "model.layers.0.self_attn.k_proj.weight".into(),
            "I8",
            vec![32, 64],
            i8_32x64.clone(),
        ),
        (
            "model.layers.0.self_attn.k_proj.weight_scale".into(),
            "F16",
            vec![32, 1],
            sc_32.clone(),
        ),
        (
            "model.layers.0.self_attn.v_proj.weight".into(),
            "I8",
            vec![32, 64],
            i8_32x64,
        ),
        (
            "model.layers.0.self_attn.v_proj.weight_scale".into(),
            "F16",
            vec![32, 1],
            sc_32,
        ),
        (
            "model.layers.0.self_attn.o_proj.weight".into(),
            "I8",
            vec![64, 64],
            i8_64x64.clone(),
        ),
        (
            "model.layers.0.self_attn.o_proj.weight_scale".into(),
            "F16",
            vec![64, 1],
            sc_64.clone(),
        ),
    ];
    for e in 0..2usize {
        for p in ["gate_proj", "up_proj", "down_proj"] {
            w8st.push((
                format!("model.layers.0.mlp.experts.{e}.{p}.weight"),
                "I8",
                vec![64, 64],
                i8_64x64.clone(),
            ));
            w8st.push((
                format!("model.layers.0.mlp.experts.{e}.{p}.weight_scale"),
                "F16",
                vec![64, 1],
                sc_64.clone(),
            ));
        }
    }
    let w8_refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = w8st
        .iter()
        .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
        .collect();
    write_st(&w8_dir.join("model.safetensors"), &w8_refs);

    let w8_detected = detect_wna16_config(&w8_dir).unwrap().unwrap();
    pack_wna16_to_onecw(&w8_dir, &w8_dir, &w8_out, &w8_detected, &opts).unwrap();
    let w8f0 = OnecwFile::open(&w8_out.join("rank0.1cw")).unwrap();
    assert_eq!(
        w8f0.tensor("layers.0.mlp.experts.w13.qweight")
            .unwrap()
            .dtype,
        "w8a16"
    );
    assert_eq!(
        w8f0.tensor("layers.0.mlp.experts.w13.qweight")
            .unwrap()
            .layout,
        "awq_qpn"
    );
    assert_eq!(
        w8f0.tensor("layers.0.mlp.experts.w13.scales")
            .unwrap()
            .shape,
        vec![2, 1, 64]
    );
    assert_eq!(
        w8f0.tensor("layers.0.mlp.experts.w2.scales").unwrap().shape,
        vec![2, 1, 64]
    );
    assert_eq!(
        w8f0.tensor("layers.0.mlp.experts.w2.qweight")
            .unwrap()
            .nbytes,
        2 * 64 * 32
    );
}
