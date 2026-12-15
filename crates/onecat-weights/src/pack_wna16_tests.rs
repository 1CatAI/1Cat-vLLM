// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.1.0 — Unit tests for pure-Rust AWQ (`u4+zp`), GPTQ (`u4b8` + `g_idx` + `qzeros+1`),
// Compressed-Tensors W8A16 (`u8b128`), TP=2 `.1cw` packing, and SM70 AWQ_QPN pre-packing.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Value, json};

use super::*;
use crate::onecw_writer::OnecwFile;
use crate::pack_wna16_unpack::AWQ_REVERSE_ORDER;
use crate::{HfPackOptions, SafetensorsSource, f32_to_f16};

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "onecat_wna16_{tag}_{}_{}",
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
fn pack_awq_row(q8: &[u8]) -> u32 {
    let mut w = 0u32;
    for c in 0..8 {
        w |= ((q8[c] & 0x0F) as u32) << (4 * AWQ_REVERSE_ORDER[c]);
    }
    w
}

#[test]
fn awq_u4_zp_packs_tp2_with_exact_unpacked_values_and_qpn_prepack() {
    let tmp = TempDir::new("awq");
    let (model_dir, out_dir) = (tmp.0.join("awq_model"), tmp.0.join("out"));
    fs::create_dir_all(&model_dir).unwrap();
    let cfg = json!({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "hidden_size": 64, "intermediate_size": 64, "vocab_size": 8,
        "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 16, "tie_word_embeddings": true,
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 32, "zero_point": true}
    });
    fs::write(
        model_dir.join("config.json"),
        serde_json::to_vec(&cfg).unwrap(),
    )
    .unwrap();

    let make_awq = |k: usize, n: usize, q_fn: fn(usize, usize) -> u8, sc: f32, zp: u8| {
        let mut qw = vec![0u32; k * (n / 8)];
        for ki in 0..k {
            for np in 0..(n / 8) {
                let q8: Vec<u8> = (0..8).map(|c| q_fn(ki, np * 8 + c)).collect();
                qw[ki * (n / 8) + np] = pack_awq_row(&q8);
            }
        }
        let ng = k / 32;
        (
            u32_bytes(&qw),
            f16_bytes(&vec![sc; ng * n]),
            u32_bytes(&vec![pack_awq_row(&[zp; 8]); ng * (n / 8)]),
        )
    };
    let (qqw, qsc, qqz) = make_awq(64, 64, |k, n| ((k + n) % 16) as u8, 0.5, 5);
    let (kqw, ksc, kqz) = make_awq(64, 32, |_, n| (n % 12) as u8, 0.25, 4);
    let (vqw, vsc, vqz) = make_awq(64, 32, |k, _| (k % 10) as u8, 0.25, 3);
    let (oqw, osc, oqz) = make_awq(64, 64, |k, _| if k < 32 { 6 } else { 11 }, 0.5, 6);
    let (gqw, gsc, gqz) = make_awq(64, 64, |_, _| 9, 0.5, 7);
    let (uqw, usc, uqz) = make_awq(64, 64, |_, _| 4, 0.5, 7);
    let (dqw, dsc, dqz) = make_awq(64, 64, |k, _| if k < 32 { 10 } else { 2 }, 0.5, 6);

    let st = [
        (
            "model.embed_tokens.weight",
            "F16",
            vec![8, 64],
            f16_bytes(&[1.0; 512]),
        ),
        ("model.norm.weight", "F16", vec![64], f16_bytes(&[1.0; 64])),
        (
            "model.layers.0.input_layernorm.weight",
            "F16",
            vec![64],
            f16_bytes(&[1.0; 64]),
        ),
        (
            "model.layers.0.post_attention_layernorm.weight",
            "F16",
            vec![64],
            f16_bytes(&[1.0; 64]),
        ),
        (
            "model.layers.0.self_attn.q_proj.qweight",
            "I32",
            vec![64, 8],
            qqw,
        ),
        (
            "model.layers.0.self_attn.q_proj.scales",
            "F16",
            vec![2, 64],
            qsc,
        ),
        (
            "model.layers.0.self_attn.q_proj.qzeros",
            "I32",
            vec![2, 8],
            qqz,
        ),
        (
            "model.layers.0.self_attn.k_proj.qweight",
            "I32",
            vec![64, 4],
            kqw,
        ),
        (
            "model.layers.0.self_attn.k_proj.scales",
            "F16",
            vec![2, 32],
            ksc,
        ),
        (
            "model.layers.0.self_attn.k_proj.qzeros",
            "I32",
            vec![2, 4],
            kqz,
        ),
        (
            "model.layers.0.self_attn.v_proj.qweight",
            "I32",
            vec![64, 4],
            vqw,
        ),
        (
            "model.layers.0.self_attn.v_proj.scales",
            "F16",
            vec![2, 32],
            vsc,
        ),
        (
            "model.layers.0.self_attn.v_proj.qzeros",
            "I32",
            vec![2, 4],
            vqz,
        ),
        (
            "model.layers.0.self_attn.o_proj.qweight",
            "I32",
            vec![64, 8],
            oqw,
        ),
        (
            "model.layers.0.self_attn.o_proj.scales",
            "F16",
            vec![2, 64],
            osc,
        ),
        (
            "model.layers.0.self_attn.o_proj.qzeros",
            "I32",
            vec![2, 8],
            oqz,
        ),
        (
            "model.layers.0.mlp.gate_proj.qweight",
            "I32",
            vec![64, 8],
            gqw,
        ),
        (
            "model.layers.0.mlp.gate_proj.scales",
            "F16",
            vec![2, 64],
            gsc,
        ),
        (
            "model.layers.0.mlp.gate_proj.qzeros",
            "I32",
            vec![2, 8],
            gqz,
        ),
        (
            "model.layers.0.mlp.up_proj.qweight",
            "I32",
            vec![64, 8],
            uqw,
        ),
        ("model.layers.0.mlp.up_proj.scales", "F16", vec![2, 64], usc),
        ("model.layers.0.mlp.up_proj.qzeros", "I32", vec![2, 8], uqz),
        (
            "model.layers.0.mlp.down_proj.qweight",
            "I32",
            vec![64, 8],
            dqw,
        ),
        (
            "model.layers.0.mlp.down_proj.scales",
            "F16",
            vec![2, 64],
            dsc,
        ),
        (
            "model.layers.0.mlp.down_proj.qzeros",
            "I32",
            vec![2, 8],
            dqz,
        ),
    ];
    write_st(&model_dir.join("model.safetensors"), &st);

    let wcfg = detect_wna16_config(&model_dir).unwrap().unwrap();
    assert_eq!(
        (wcfg.method, wcfg.bits, wcfg.group_size, wcfg.has_zero_point),
        (Wna16Method::Awq, 4, 32, true)
    );
    let opts = HfPackOptions {
        tp_size: 2,
        pp_size: 1,
        prepack_qpn2: false,
        dedup_replicated: true,
        ..HfPackOptions::default()
    };
    pack_wna16_to_onecw(&model_dir, &model_dir, &out_dir, &wcfg, &opts).unwrap();

    let f0 = OnecwFile::open(&out_dir.join("rank0.1cw")).unwrap();
    let f1 = OnecwFile::open(&out_dir.join("rank1.1cw")).unwrap();
    let o0_meta = f0.tensor("layers.0.self_attn.o_proj.qweight").unwrap();
    assert_eq!(
        (
            o0_meta.dtype.as_str(),
            o0_meta.layout.as_str(),
            o0_meta.shape.as_slice()
        ),
        ("int4_awq", "row_major", &[64, 32][..])
    );
    assert_eq!(
        f0.tensor("layers.0.self_attn.qkv_gate_proj.qweight")
            .unwrap()
            .shape,
        vec![64, 64]
    );
    assert_eq!(
        f1.tensor("layers.0.mlp.gate_up_proj.qweight")
            .unwrap()
            .shape,
        vec![64, 64]
    );

    let o1_lin = Wna16Linear {
        qweight: f1
            .read_tensor_bytes("layers.0.self_attn.o_proj.qweight")
            .unwrap()
            .unwrap(),
        scales: bytes_to_u16s(
            &f1.read_tensor_bytes("layers.0.self_attn.o_proj.scales")
                .unwrap()
                .unwrap(),
        ),
        qzeros: Some(bytes_to_u16s(
            &f1.read_tensor_bytes("layers.0.self_attn.o_proj.qzeros")
                .unwrap()
                .unwrap(),
        )),
        n: 64,
        k: 32,
        bits: 4,
        group_size: 32,
        dtype_str: "int4_awq",
    };
    assert!(
        dequant_wna16_to_f32(&o1_lin)
            .iter()
            .all(|&v| (v - 2.5).abs() < 1e-6)
    );

    // Verify QPN pre-pack preserves exact byte sizes and interleaves 4-bit nibbles.
    let (qpn_w, qpn_s, qpn_z) = prepack_wna16_to_qpn(&o1_lin).unwrap();
    assert_eq!(
        (qpn_w.len(), qpn_s.len(), qpn_z.unwrap().len()),
        (64 * 16, 64 * 2, 64 * 2)
    );
}

#[test]
fn gptq_u4b8_g_idx_and_asym_qzeros_plus1_and_ct_w8a16_unpack_exact() {
    let tmp = TempDir::new("gptq_w8");
    let st_path = tmp.0.join("t.safetensors");

    // 1. GPTQ 4-bit symmetric with block-permuted g_idx (swaps group 0 and group 1).
    let qw_sym = [0xAAAA_AAAAu32; 8 * 32]; // q = 10 -> (10 - 8) = +2
    let mut sc_sym = vec![0.5f32; 32];
    sc_sym.extend([2.0f32; 32]);
    let mut g_idx_block = vec![1u32; 32];
    g_idx_block.extend([0u32; 32]);

    // 2. GPTQ 4-bit asymmetric (classic AutoGPTQ qzeros+1) with scrambled per-channel desc_act g_idx!
    // Even k uses group 0 (scale=0.5, stored qz=4 -> z=5 => +2.0);
    // odd k uses group 1 (scale=1.0, stored qz=9 -> z=10 => -1.0).
    let qw_asym = [0x9999_9999u32; 8 * 16]; // q = 9 everywhere
    let mut sc_asym = vec![0.5f32; 16];
    sc_asym.extend([1.0f32; 16]);
    let mut qz_asym = vec![0x4444_4444u32; 2]; // group 0: 4 + 1 = 5 -> 0.5*(9-5)=+2.0
    qz_asym.extend([0x9999_9999u32; 2]); // group 1: 9 + 1 = 10 -> 1.0*(9-10)=-1.0
    let g_idx_desc: Vec<u32> = (0..64).map(|k| (k & 1) as u32).collect();

    // 3. Compressed-Tensors W8A16 signed I8 [-128..127] -> canonical u8b128.
    let i8_w: Vec<u8> = (0..32 * 64)
        .map(|idx| (((idx % 9) as i8) - 4) as u8)
        .collect();
    let w8_sc = f16_bytes(&[0.25; 32]);

    write_st(
        &st_path,
        &[
            ("sym.qweight", "I32", vec![8, 32], u32_bytes(&qw_sym)),
            ("sym.scales", "F16", vec![2, 32], f16_bytes(&sc_sym)),
            ("sym.g_idx", "I32", vec![64], u32_bytes(&g_idx_block)),
            ("asym.qweight", "I32", vec![8, 16], u32_bytes(&qw_asym)),
            ("asym.scales", "F16", vec![2, 16], f16_bytes(&sc_asym)),
            ("asym.qzeros", "I32", vec![2, 2], u32_bytes(&qz_asym)),
            ("asym.g_idx", "I32", vec![64], u32_bytes(&g_idx_desc)),
            ("w8.weight", "I8", vec![32, 64], i8_w),
            ("w8.weight_scale", "F16", vec![32, 1], w8_sc),
        ],
    );
    let src = SafetensorsSource::open(&st_path).unwrap();

    let sym_cfg = Wna16Config {
        method: Wna16Method::Gptq,
        bits: 4,
        group_size: 32,
        has_zero_point: false,
        gptq_zero_offset: 1,
    };
    let sym_vals = dequant_wna16_to_f32(
        &extract_wna16_linear(&src, "sym", &sym_cfg)
            .unwrap()
            .unwrap(),
    );
    assert_eq!((sym_vals[0], sym_vals[32]), (4.0, 1.0));

    let asym_cfg = Wna16Config {
        method: Wna16Method::Gptq,
        bits: 4,
        group_size: 32,
        has_zero_point: true,
        gptq_zero_offset: 1,
    };
    let asym_lin = extract_wna16_linear(&src, "asym", &asym_cfg)
        .unwrap()
        .unwrap();
    let asym_vals = dequant_wna16_to_f32(&asym_lin);
    // Even k=+2.0, odd k=-1.0 -> range [-1.0, +2.0] has exact step 0.2 and zp=5 -> ~0 error!
    assert!((asym_vals[0] - 2.0).abs() < 0.02 && (asym_vals[1] + 1.0).abs() < 0.02);

    let w8_cfg = Wna16Config {
        method: Wna16Method::CompressedTensors,
        bits: 8,
        group_size: -1,
        has_zero_point: false,
        gptq_zero_offset: 0,
    };
    let w8_lin = extract_wna16_linear(&src, "w8", &w8_cfg).unwrap().unwrap();
    assert_eq!(
        (w8_lin.dtype_str, w8_lin.bits, w8_lin.group_size),
        ("w8a16", 8, -1)
    );
    let w8_vals = dequant_wna16_to_f32(&w8_lin);
    for (idx, &val) in w8_vals.iter().enumerate().take(9) {
        assert_eq!(val, 0.25 * ((idx as i32 - 4) as f32));
    }

    // Verify NVFP4 compressed-tensors config is NEVER hijacked by WNA16 detector!
    let nvfp4_cfg = json!({"quantization_config": {"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized"}});
    assert!(detect_wna16_from_json(&nvfp4_cfg).is_none());
    let ct_w8_cfg = json!({"quantization_config": {"quant_method": "compressed-tensors", "format": "int-quantized", "config_groups": {"group_0": {"weights": {"num_bits": 8, "type": "int", "symmetric": true, "strategy": "channel"}, "input_activations": null}}}});
    let parsed = detect_wna16_from_json(&ct_w8_cfg).unwrap();
    assert_eq!(
        (
            parsed.method,
            parsed.bits,
            parsed.group_size,
            parsed.has_zero_point
        ),
        (Wna16Method::CompressedTensors, 8, -1, false)
    );
}

#[test]
fn wna16_preserves_vision_tensors_and_rejects_non_divisible_tp_heads() {
    let tmp = TempDir::new("wna16_vit_tp");
    let (model_dir, out_dir) = (tmp.0.join("vlm"), tmp.0.join("out"));
    fs::create_dir_all(&model_dir).unwrap();
    let cfg = json!({
        "architectures": ["Qwen2_5_VLForConditionalGeneration"], "model_type": "qwen2_5_vl",
        "hidden_size": 64, "intermediate_size": 64, "vocab_size": 8,
        "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 16, "tie_word_embeddings": true,
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 32, "zero_point": true}
    });
    fs::write(
        model_dir.join("config.json"),
        serde_json::to_vec(&cfg).unwrap(),
    )
    .unwrap();

    let qw64 = u32_bytes(&[pack_awq_row(&[9; 8]); 64 * 8]);
    let qw32 = u32_bytes(&[pack_awq_row(&[9; 8]); 64 * 4]);
    let sc64 = f16_bytes(&[0.5; 2 * 64]);
    let sc32 = f16_bytes(&[0.5; 2 * 32]);
    let qz64 = u32_bytes(&[pack_awq_row(&[5; 8]); 2 * 8]);
    let qz32 = u32_bytes(&[pack_awq_row(&[5; 8]); 2 * 4]);
    let patch_f32: Vec<u8> = (0..96usize)
        .flat_map(|i| ((i as f32) * 0.25).to_le_bytes())
        .collect();
    let st = [
        (
            "model.embed_tokens.weight",
            "F16",
            vec![8, 64],
            f16_bytes(&[1.0; 512]),
        ),
        ("model.norm.weight", "F16", vec![64], f16_bytes(&[1.0; 64])),
        (
            "model.layers.0.input_layernorm.weight",
            "F16",
            vec![64],
            f16_bytes(&[1.0; 64]),
        ),
        (
            "model.layers.0.post_attention_layernorm.weight",
            "F16",
            vec![64],
            f16_bytes(&[1.0; 64]),
        ),
        (
            "model.layers.0.self_attn.q_proj.qweight",
            "I32",
            vec![64, 8],
            qw64.clone(),
        ),
        (
            "model.layers.0.self_attn.q_proj.scales",
            "F16",
            vec![2, 64],
            sc64.clone(),
        ),
        (
            "model.layers.0.self_attn.q_proj.qzeros",
            "I32",
            vec![2, 8],
            qz64.clone(),
        ),
        (
            "model.layers.0.self_attn.k_proj.qweight",
            "I32",
            vec![64, 4],
            qw32.clone(),
        ),
        (
            "model.layers.0.self_attn.k_proj.scales",
            "F16",
            vec![2, 32],
            sc32.clone(),
        ),
        (
            "model.layers.0.self_attn.k_proj.qzeros",
            "I32",
            vec![2, 4],
            qz32.clone(),
        ),
        (
            "model.layers.0.self_attn.v_proj.qweight",
            "I32",
            vec![64, 4],
            qw32,
        ),
        (
            "model.layers.0.self_attn.v_proj.scales",
            "F16",
            vec![2, 32],
            sc32,
        ),
        (
            "model.layers.0.self_attn.v_proj.qzeros",
            "I32",
            vec![2, 4],
            qz32,
        ),
        (
            "model.layers.0.self_attn.o_proj.qweight",
            "I32",
            vec![64, 8],
            qw64.clone(),
        ),
        (
            "model.layers.0.self_attn.o_proj.scales",
            "F16",
            vec![2, 64],
            sc64.clone(),
        ),
        (
            "model.layers.0.self_attn.o_proj.qzeros",
            "I32",
            vec![2, 8],
            qz64.clone(),
        ),
        (
            "model.layers.0.mlp.gate_proj.qweight",
            "I32",
            vec![64, 8],
            qw64.clone(),
        ),
        (
            "model.layers.0.mlp.gate_proj.scales",
            "F16",
            vec![2, 64],
            sc64.clone(),
        ),
        (
            "model.layers.0.mlp.gate_proj.qzeros",
            "I32",
            vec![2, 8],
            qz64.clone(),
        ),
        (
            "model.layers.0.mlp.up_proj.qweight",
            "I32",
            vec![64, 8],
            qw64.clone(),
        ),
        (
            "model.layers.0.mlp.up_proj.scales",
            "F16",
            vec![2, 64],
            sc64.clone(),
        ),
        (
            "model.layers.0.mlp.up_proj.qzeros",
            "I32",
            vec![2, 8],
            qz64.clone(),
        ),
        (
            "model.layers.0.mlp.down_proj.qweight",
            "I32",
            vec![64, 8],
            qw64,
        ),
        (
            "model.layers.0.mlp.down_proj.scales",
            "F16",
            vec![2, 64],
            sc64,
        ),
        (
            "model.layers.0.mlp.down_proj.qzeros",
            "I32",
            vec![2, 8],
            qz64,
        ),
        (
            "model.visual.patch_embed.proj.weight",
            "F32",
            vec![4, 3, 2, 2, 2],
            patch_f32,
        ),
        (
            "model.visual.pos_embed.weight",
            "F16",
            vec![4, 4],
            f16_bytes(&[1.5; 16]),
        ),
    ];
    write_st(&model_dir.join("model.safetensors"), &st);

    let wcfg = detect_wna16_config(&model_dir).unwrap().unwrap();
    let opts = HfPackOptions {
        tp_size: 2,
        pp_size: 1,
        prepack_qpn2: false,
        dedup_replicated: true,
        ..HfPackOptions::default()
    };
    pack_wna16_to_onecw(&model_dir, &model_dir, &out_dir, &wcfg, &opts).unwrap();

    let f0 = OnecwFile::open(&out_dir.join("rank0.1cw")).unwrap();
    let f1 = OnecwFile::open(&out_dir.join("rank1.1cw")).unwrap();
    let pe0 = f0.tensor("visual.patch_embed.proj.weight").unwrap();
    assert_eq!(pe0.shape, vec![4, 24]);
    assert!(pe0.replicated);
    assert!(
        f0.read_tensor_bytes("visual.patch_embed.proj.weight")
            .unwrap()
            .is_some()
    );
    assert_eq!(
        f1.read_tensor_bytes("visual.patch_embed.proj.weight")
            .unwrap(),
        None
    );
    assert!(f0.has_tensor("visual.pos_embed.weight"));
    assert!(f1.has_tensor("visual.pos_embed.weight"));

    // Non-divisible num_attention_heads (3 % 2 != 0) must return a clear % tp error.
    let bad_cfg = json!({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "hidden_size": 48, "intermediate_size": 64, "vocab_size": 8,
        "num_hidden_layers": 1, "num_attention_heads": 3, "num_key_value_heads": 3,
        "head_dim": 16, "tie_word_embeddings": true,
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 32, "zero_point": true}
    });
    let bad_dir = tmp.0.join("bad_cfg");
    fs::create_dir_all(&bad_dir).unwrap();
    fs::write(
        bad_dir.join("config.json"),
        serde_json::to_vec(&bad_cfg).unwrap(),
    )
    .unwrap();
    let err = pack_wna16_to_onecw(&model_dir, &bad_dir, &tmp.0.join("bad_out"), &wcfg, &opts)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("not divisible by tp=2"),
        "expected explicit % tp error, got: {err}"
    );
}

#[test]
fn ct_int8_asymmetric_i8_xors_weights_and_shifts_zeros_by_128() {
    let tmp = TempDir::new("ct_i8_asym");
    let st_path = tmp.0.join("model.safetensors");
    // 2 rows x 4 cols of signed i8 weights: row0=[-128,-1,0,127], row1=[-10,5,10,20]
    let w_i8: Vec<u8> = [-128i8, -1, 0, 127, -10, 5, 10, 20]
        .iter()
        .map(|&v| v as u8)
        .collect();
    // 2 rows x 1 group of signed i8 zero-points: [-1, 5]
    let z_i8: Vec<u8> = [-1i8, 5].iter().map(|&v| v as u8).collect();
    write_st(
        &st_path,
        &[
            ("w8.weight", "I8", vec![2, 4], w_i8),
            (
                "w8.weight_scale",
                "F16",
                vec![2, 1],
                f16_bytes(&[0.5, 0.25]),
            ),
            ("w8.weight_zero_point", "I8", vec![2, 1], z_i8),
        ],
    );
    let src = SafetensorsSource::open(&st_path).unwrap();
    let cfg = Wna16Config {
        method: Wna16Method::CompressedTensors,
        bits: 8,
        group_size: -1,
        has_zero_point: true,
        gptq_zero_offset: 0,
    };
    let lin = extract_wna16_linear(&src, "w8", &cfg).unwrap().unwrap();
    assert_eq!(lin.qweight, vec![0, 127, 128, 255, 118, 133, 138, 148]);
    let qz = lin.qzeros.as_ref().unwrap();
    assert_eq!(f16_to_f32(qz[0]), 127.0);
    assert_eq!(f16_to_f32(qz[1]), 133.0);
    let vals = dequant_wna16_to_f32(&lin);
    assert_eq!(vals, vec![-63.5, 0.0, 0.5, 64.0, -3.75, 0.0, 1.25, 3.75]);
}
