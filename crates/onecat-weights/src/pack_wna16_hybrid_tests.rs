// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Unit tests for RSI-0061 hybrid GDN + FullAttn + MTP + DFlash2
// compressed-tensors INT8 W8A16 (`pack-quantized`, group_size=128) packing across TP2/TP4.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Value, json};

use crate::auto_pack::{HfPackOptions, pack_hf_safetensors_with_options};
use crate::gguf_dequant::f16_to_f32;
use crate::onecw_writer::OnecwFile;
use crate::pack_wna16::{Wna16Linear, dequant_wna16_to_f32};
use crate::pack_wna16_unpack::bytes_to_u16s;

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "onecat_wna16_hyb_{tag}_{}_{}",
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

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn i64_bytes(vals: &[i64]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn write_st(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
    let (mut hdr, mut payload) = (serde_json::Map::new(), Vec::new());
    for (name, dtype, shape, bytes) in tensors {
        let s = payload.len();
        payload.extend_from_slice(bytes);
        hdr.insert(
            (*name).to_string(),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [s, payload.len()]}),
        );
    }
    let hb = serde_json::to_vec(&Value::Object(hdr)).unwrap();
    let mut f = File::create(path).unwrap();
    f.write_all(&(hb.len() as u64).to_le_bytes()).unwrap();
    f.write_all(&hb).unwrap();
    f.write_all(&payload).unwrap();
}

/// Packs canonical `u8b128` 8-bit weights into compressed-tensors `I32 [N, K/4]` + `BF16 [N, K/gs]`.
fn push_ct_int8_packed(
    out: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
    prefix: &str,
    n: usize,
    k: usize,
    gs: usize,
    q_fn: impl Fn(usize, usize) -> u8,
    scale_fn: impl Fn(usize, usize) -> f32,
) {
    let k_pack = k / 4;
    let ng = k / gs;
    let mut packed = Vec::with_capacity(n * k_pack * 4);
    for r in 0..n {
        for kp in 0..k_pack {
            let mut word = 0u32;
            for j in 0..4 {
                let q = q_fn(r, kp * 4 + j) as u32;
                word |= (q & 0xFF) << (j * 8);
            }
            packed.extend_from_slice(&word.to_le_bytes());
        }
    }
    let mut scales = Vec::with_capacity(n * ng);
    for r in 0..n {
        for g in 0..ng {
            scales.push(scale_fn(r, g));
        }
    }
    out.push((
        format!("{prefix}.weight_packed"),
        "I32",
        vec![n, k_pack],
        packed,
    ));
    out.push((
        format!("{prefix}.weight_scale"),
        "BF16",
        vec![n, ng],
        bf16_bytes(&scales),
    ));
    out.push((
        format!("{prefix}.weight_shape"),
        "I64",
        vec![2],
        i64_bytes(&[n as i64, k as i64]),
    ));
}

fn build_synthetic_dflash2(dir: &Path, h: usize) {
    fs::create_dir_all(dir).unwrap();
    let hd = 16usize;
    let q_dim = 4 * hd;
    let cfg = json!({
        "architectures": ["Qwen3DFlash2ForCausalLM"],
        "model_type": "dflash",
        "num_hidden_layers": 1,
        "hidden_size": h,
        "intermediate_size": h,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": hd,
        "is_causal": false,
        "rope_theta": 1000000.0,
        "dflash_config": {
            "target_layer_ids": [0],
            "block_size": 8,
            "mask_token_id": 248077,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "sliding_window": 2048
        }
    });
    fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    let delta_rows = 2 * 2 * (h / 16);
    let zeros = |n: usize| vec![0u8; n * 2];
    let tensors: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = vec![
        ("fc.weight", "BF16", vec![h, h], zeros(h * h)),
        ("hidden_norm.weight", "BF16", vec![h], zeros(h)),
        ("norm.weight", "BF16", vec![h], zeros(h)),
        ("layers.0.input_layernorm.weight", "BF16", vec![h], zeros(h)),
        (
            "layers.0.post_attention_layernorm.weight",
            "BF16",
            vec![h],
            zeros(h),
        ),
        (
            "layers.0.self_attn.q_norm.weight",
            "BF16",
            vec![hd],
            zeros(hd),
        ),
        (
            "layers.0.self_attn.k_norm.weight",
            "BF16",
            vec![hd],
            zeros(hd),
        ),
        (
            "layers.0.attention_conv.base_kernel",
            "BF16",
            vec![2, 2, h],
            zeros(4 * h),
        ),
        (
            "layers.0.attention_conv.kernel_projection.weight",
            "BF16",
            vec![delta_rows, h],
            zeros(delta_rows * h),
        ),
        (
            "layers.0.mlp_conv.base_kernel",
            "BF16",
            vec![2, 2, h],
            zeros(4 * h),
        ),
        (
            "layers.0.mlp_conv.kernel_projection.weight",
            "BF16",
            vec![delta_rows, h],
            zeros(delta_rows * h),
        ),
        (
            "layers.0.self_attn.q_proj.weight",
            "BF16",
            vec![q_dim, h],
            zeros(q_dim * h),
        ),
        (
            "layers.0.self_attn.k_proj.weight",
            "BF16",
            vec![q_dim, h],
            zeros(q_dim * h),
        ),
        (
            "layers.0.self_attn.v_proj.weight",
            "BF16",
            vec![q_dim, h],
            zeros(q_dim * h),
        ),
        (
            "layers.0.self_attn.o_proj.weight",
            "BF16",
            vec![h, q_dim],
            zeros(h * q_dim),
        ),
        (
            "layers.0.mlp.gate_proj.weight",
            "BF16",
            vec![h, h],
            zeros(h * h),
        ),
        (
            "layers.0.mlp.up_proj.weight",
            "BF16",
            vec![h, h],
            zeros(h * h),
        ),
        (
            "layers.0.mlp.down_proj.weight",
            "BF16",
            vec![h, h],
            zeros(h * h),
        ),
    ];
    write_st(&dir.join("model.safetensors"), &tensors);
}

fn build_synthetic_hybrid_int8_model(model_dir: &Path) {
    fs::create_dir_all(model_dir).unwrap();
    // H=64, inter=64, gs=16 (divides 64/4=16 for TP=4!), 2 layers: L0 linear_attention, L1 full_attention.
    // GDN: k_heads=4, v_heads=4, kd=8, vd=16 -> key_dim=32, val_dim=64, qkv_dim=128.
    // FullAttn: heads=4, kv_heads=4, head_dim=16, attn_output_gate=true (omitted in config to test auto-detect!).
    let cfg = json!({
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "text_config": {
            "hidden_size": 64, "intermediate_size": 64, "vocab_size": 8,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 4,
            "head_dim": 16, "tie_word_embeddings": false,
            "linear_num_key_heads": 4, "linear_num_value_heads": 4,
            "linear_key_head_dim": 8, "linear_value_head_dim": 16,
            "layer_types": ["linear_attention", "full_attention"],
            "mtp_num_hidden_layers": 1
        },
        "quantization_config": {
            "format": "pack-quantized",
            "quant_method": "compressed-tensors",
            "config_groups": {
                "group_0": {
                    "format": "pack-quantized",
                    "input_activations": null,
                    "targets": ["Linear"],
                    "weights": {
                        "dynamic": false, "group_size": 16, "num_bits": 8,
                        "strategy": "group", "symmetric": true, "type": "int"
                    }
                }
            }
        }
    });
    fs::write(
        model_dir.join("config.json"),
        serde_json::to_vec(&cfg).unwrap(),
    )
    .unwrap();

    let mut t: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = vec![
        (
            "model.language_model.embed_tokens.weight".into(),
            "BF16",
            vec![8, 64],
            bf16_bytes(&[1.0; 512]),
        ),
        (
            "lm_head.weight".into(),
            "BF16",
            vec![8, 64],
            bf16_bytes(&[0.5; 512]),
        ),
        (
            "model.language_model.norm.weight".into(),
            "BF16",
            vec![64],
            bf16_bytes(&[1.0; 64]),
        ),
        // Layer 0: linear_attention (GDN)
        (
            "model.language_model.layers.0.input_layernorm.weight".into(),
            "BF16",
            vec![64],
            bf16_bytes(&[1.0; 64]),
        ),
        (
            "model.language_model.layers.0.post_attention_layernorm.weight".into(),
            "BF16",
            vec![64],
            bf16_bytes(&[1.0; 64]),
        ),
        (
            "model.language_model.layers.0.linear_attn.norm.weight".into(),
            "BF16",
            vec![16],
            bf16_bytes(&[1.0; 16]),
        ),
        (
            "model.language_model.layers.0.linear_attn.conv1d.weight".into(),
            "BF16",
            vec![128, 1, 4],
            bf16_bytes(&[0.25; 512]),
        ),
        (
            "model.language_model.layers.0.linear_attn.A_log".into(),
            "BF16",
            vec![4],
            bf16_bytes(&[1.0, 2.0, 3.0, 4.0]),
        ),
        (
            "model.language_model.layers.0.linear_attn.dt_bias".into(),
            "F32",
            vec![4],
            f32_bytes(&[0.1, 0.2, 0.3, 0.4]),
        ),
        (
            "model.language_model.layers.0.linear_attn.in_proj_b.weight".into(),
            "BF16",
            vec![4, 64],
            bf16_bytes(&[0.5; 256]),
        ),
        (
            "model.language_model.layers.0.linear_attn.in_proj_a.weight".into(),
            "BF16",
            vec![4, 64],
            bf16_bytes(&[0.25; 256]),
        ),
    ];
    // L0 GDN W8A16: Q rows [0..32) -> q=130 (+2), K rows [32..64) -> q=131 (+3), V rows [64..128) -> q=132 (+4), Z -> q=133 (+5)
    push_ct_int8_packed(
        &mut t,
        "model.language_model.layers.0.linear_attn.in_proj_qkv",
        128,
        64,
        16,
        |r, _| {
            if r < 32 {
                130
            } else if r < 64 {
                131
            } else {
                132
            }
        },
        |_, _| 0.5,
    );
    push_ct_int8_packed(
        &mut t,
        "model.language_model.layers.0.linear_attn.in_proj_z",
        64,
        64,
        16,
        |_, _| 133,
        |_, _| 0.5,
    );
    push_ct_int8_packed(
        &mut t,
        "model.language_model.layers.0.linear_attn.out_proj",
        64,
        64,
        16,
        |_, c| if c < 32 { 130 } else { 126 },
        |_, _| 0.5,
    );
    push_ct_int8_packed(
        &mut t,
        "model.language_model.layers.0.mlp.gate_proj",
        64,
        64,
        16,
        |_, _| 130,
        |_, _| 0.5,
    );
    push_ct_int8_packed(
        &mut t,
        "model.language_model.layers.0.mlp.up_proj",
        64,
        64,
        16,
        |_, _| 126,
        |_, _| 0.5,
    );
    push_ct_int8_packed(
        &mut t,
        "model.language_model.layers.0.mlp.down_proj",
        64,
        64,
        16,
        |_, _| 129,
        |_, _| 0.5,
    );

    // Layer 1: full_attention (gated q_proj [128, 64], k/v [64, 64], o_proj [64, 64])
    t.push((
        "model.language_model.layers.1.input_layernorm.weight".into(),
        "BF16",
        vec![64],
        bf16_bytes(&[1.0; 64]),
    ));
    t.push((
        "model.language_model.layers.1.post_attention_layernorm.weight".into(),
        "BF16",
        vec![64],
        bf16_bytes(&[1.0; 64]),
    ));
    t.push((
        "model.language_model.layers.1.self_attn.q_norm.weight".into(),
        "BF16",
        vec![16],
        bf16_bytes(&[1.0; 16]),
    ));
    t.push((
        "model.language_model.layers.1.self_attn.k_norm.weight".into(),
        "BF16",
        vec![16],
        bf16_bytes(&[1.0; 16]),
    ));
    push_ct_int8_packed(
        &mut t,
        "model.language_model.layers.1.self_attn.q_proj",
        128,
        64,
        16,
        |r, _| if (r / 16) % 2 == 0 { 130 } else { 134 },
        |_, _| 0.5,
    );
    push_ct_int8_packed(
        &mut t,
        "model.language_model.layers.1.self_attn.k_proj",
        64,
        64,
        16,
        |_, _| 131,
        |_, _| 0.5,
    );
    push_ct_int8_packed(
        &mut t,
        "model.language_model.layers.1.self_attn.v_proj",
        64,
        64,
        16,
        |_, _| 132,
        |_, _| 0.5,
    );
    push_ct_int8_packed(
        &mut t,
        "model.language_model.layers.1.self_attn.o_proj",
        64,
        64,
        16,
        |_, _| 129,
        |_, _| 0.5,
    );
    push_ct_int8_packed(
        &mut t,
        "model.language_model.layers.1.mlp.gate_proj",
        64,
        64,
        16,
        |_, _| 130,
        |_, _| 0.5,
    );
    push_ct_int8_packed(
        &mut t,
        "model.language_model.layers.1.mlp.up_proj",
        64,
        64,
        16,
        |_, _| 132,
        |_, _| 0.5,
    );
    push_ct_int8_packed(
        &mut t,
        "model.language_model.layers.1.mlp.down_proj",
        64,
        64,
        16,
        |_, _| 129,
        |_, _| 0.5,
    );

    // Embedded MTP (15 BF16 tensors matching model_mtp.safetensors)
    for k in [
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
        "mtp.norm.weight",
        "mtp.layers.0.input_layernorm.weight",
        "mtp.layers.0.post_attention_layernorm.weight",
    ] {
        t.push((k.into(), "BF16", vec![64], bf16_bytes(&[1.0; 64])));
    }
    t.push((
        "mtp.layers.0.self_attn.q_norm.weight".into(),
        "BF16",
        vec![16],
        bf16_bytes(&[1.0; 16]),
    ));
    t.push((
        "mtp.layers.0.self_attn.k_norm.weight".into(),
        "BF16",
        vec![16],
        bf16_bytes(&[1.0; 16]),
    ));
    t.push((
        "mtp.fc.weight".into(),
        "BF16",
        vec![64, 128],
        bf16_bytes(&[0.5; 64 * 128]),
    ));
    t.push((
        "mtp.layers.0.self_attn.q_proj.weight".into(),
        "BF16",
        vec![128, 64],
        bf16_bytes(&[0.5; 128 * 64]),
    ));
    t.push((
        "mtp.layers.0.self_attn.k_proj.weight".into(),
        "BF16",
        vec![64, 64],
        bf16_bytes(&[0.25; 64 * 64]),
    ));
    t.push((
        "mtp.layers.0.self_attn.v_proj.weight".into(),
        "BF16",
        vec![64, 64],
        bf16_bytes(&[0.75; 64 * 64]),
    ));
    t.push((
        "mtp.layers.0.self_attn.o_proj.weight".into(),
        "BF16",
        vec![64, 64],
        bf16_bytes(&[0.5; 64 * 64]),
    ));
    t.push((
        "mtp.layers.0.mlp.gate_proj.weight".into(),
        "BF16",
        vec![64, 64],
        bf16_bytes(&[0.5; 64 * 64]),
    ));
    t.push((
        "mtp.layers.0.mlp.up_proj.weight".into(),
        "BF16",
        vec![64, 64],
        bf16_bytes(&[0.25; 64 * 64]),
    ));
    t.push((
        "mtp.layers.0.mlp.down_proj.weight".into(),
        "BF16",
        vec![64, 64],
        bf16_bytes(&[0.5; 64 * 64]),
    ));

    let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = t
        .iter()
        .map(|(k, d, s, b)| (k.as_str(), *d, s.clone(), b.clone()))
        .collect();
    write_st(&model_dir.join("model.safetensors"), &refs);
}

#[test]
fn rsi0061_hybrid_int8_wna16_packs_gdn_fullattn_mtp_and_dflash2_across_tp2_tp4() {
    let tmp = TempDir::new("rsi0061");
    let model_dir = tmp.0.join("Qwen38-INT8-W8A16-MTP");
    build_synthetic_hybrid_int8_model(&model_dir);

    for (tp, qpn) in [(2usize, false), (4usize, true)] {
        let out_dir = tmp.0.join(format!("out_tp{tp}"));
        let summary = pack_hf_safetensors_with_options(
            &model_dir,
            &out_dir,
            &HfPackOptions {
                tp_size: tp,
                prepack_qpn2: qpn,
                dedup_replicated: true,
                ..HfPackOptions::default()
            },
        )
        .unwrap_or_else(|e| panic!("TP={tp} qpn={qpn} pack failed: {e:#}"));
        assert!(summary.has_mtp);
        assert!(!summary.has_dflash2);

        let f0 = OnecwFile::open(&out_dir.join("rank0.1cw")).unwrap();
        let flast = OnecwFile::open(&out_dir.join(format!("rank{}.1cw", tp - 1))).unwrap();

        // Layer 0 GDN: fused WNA16 in_proj_qkvz, FP16 in_proj_ba, WNA16 out_proj, conv1d, A_log, dt_bias, norm
        let qkvz_m = f0
            .tensor("layers.0.linear_attn.in_proj_qkvz.qweight")
            .unwrap();
        assert_eq!(qkvz_m.dtype.as_str(), "w8a16");
        assert_eq!(
            qkvz_m.layout.as_str(),
            if qpn { "awq_qpn" } else { "row_major" }
        );
        assert_eq!(qkvz_m.shape, vec![(192 / tp) as i64, 64]);
        assert!(f0.has_tensor("layers.0.linear_attn.norm.weight"));
        assert_eq!(
            f0.tensor("layers.0.linear_attn.conv1d.weight")
                .unwrap()
                .shape,
            vec![(128 / tp) as i64, 4]
        );
        assert_eq!(
            f0.tensor("layers.0.linear_attn.A_log")
                .unwrap()
                .dtype
                .as_str(),
            "fp32"
        );
        assert_eq!(
            f0.tensor("layers.0.linear_attn.in_proj_ba.weight")
                .unwrap()
                .shape,
            vec![(8 / tp) as i64, 64]
        );
        assert_eq!(
            f0.tensor("layers.0.linear_attn.out_proj.qweight")
                .unwrap()
                .shape,
            vec![64, (64 / tp) as i64]
        );

        if !qpn {
            // Verify exact GDN [Q_r, K_r, V_r, Z_r] dequant values on rank0: Q=+1.0, K=+1.5, V=+2.0, Z=+2.5.
            let lin = Wna16Linear {
                qweight: f0
                    .read_tensor_bytes("layers.0.linear_attn.in_proj_qkvz.qweight")
                    .unwrap()
                    .unwrap(),
                scales: bytes_to_u16s(
                    &f0.read_tensor_bytes("layers.0.linear_attn.in_proj_qkvz.scales")
                        .unwrap()
                        .unwrap(),
                ),
                qzeros: None,
                n: 192 / tp,
                k: 64,
                bits: 8,
                group_size: 16,
                dtype_str: "w8a16",
            };
            let vals = dequant_wna16_to_f32(&lin);
            let (kl, vl) = (32 / tp, 64 / tp);
            assert_eq!(vals[0], 1.0); // Q
            assert_eq!(vals[kl * 64], 1.5); // K
            assert_eq!(vals[2 * kl * 64], 2.0); // V
            assert_eq!(vals[(2 * kl + vl) * 64], 2.5); // Z

            // Verify out_proj col-shard values: rank0 has cols [0..32) -> +1.0, rank1 has cols [32..64) -> -1.0.
            let out1 = Wna16Linear {
                qweight: flast
                    .read_tensor_bytes("layers.0.linear_attn.out_proj.qweight")
                    .unwrap()
                    .unwrap(),
                scales: bytes_to_u16s(
                    &flast
                        .read_tensor_bytes("layers.0.linear_attn.out_proj.scales")
                        .unwrap()
                        .unwrap(),
                ),
                qzeros: None,
                n: 64,
                k: 64 / tp,
                bits: 8,
                group_size: 16,
                dtype_str: "w8a16",
            };
            assert!(dequant_wna16_to_f32(&out1).iter().all(|&v| v == -1.0));
        }

        // Layer 1 FullAttn gated QKV auto-detected + fused WNA16 [q, gate, k, v]
        assert_eq!(
            f0.tensor("layers.1.self_attn.qkv_gate_proj.qweight")
                .unwrap()
                .shape,
            vec![(256 / tp) as i64, 64]
        );
        // Embedded MTP packed cleanly!
        assert_eq!(
            f0.tensor("mtp.fc.weight").unwrap().shape,
            vec![64, (128 / tp) as i64]
        );
        assert_eq!(
            f0.tensor("mtp.layers.0.self_attn.qkv_gate_proj.weight")
                .unwrap()
                .shape,
            vec![(256 / tp) as i64, 64]
        );
        let ba0 = f0
            .read_tensor_bytes("layers.0.linear_attn.in_proj_ba.weight")
            .unwrap()
            .unwrap();
        assert_eq!(f16_to_f32(u16::from_le_bytes([ba0[0], ba0[1]])), 0.5);
    }

    // External DFlash2 sidecar supersedes embedded MTP and validates hidden_size.
    let df_dir = tmp.0.join("DFlash2-Tiny");
    build_synthetic_dflash2(&df_dir, 64);
    let out_df = tmp.0.join("out_df_tp2");
    let df_sum = pack_hf_safetensors_with_options(
        &model_dir,
        &out_df,
        &HfPackOptions {
            tp_size: 2,
            dflash2_dir: Some(df_dir),
            prepack_qpn2: true,
            dedup_replicated: true,
            ..HfPackOptions::default()
        },
    )
    .unwrap();
    assert!(!df_sum.has_mtp);
    assert!(df_sum.has_dflash2);
    let f0 = OnecwFile::open(&out_df.join("rank0.1cw")).unwrap();
    assert!(f0.has_tensor("dflash2.meta"));
    assert!(f0.has_tensor("dflash2.layers.0.self_attn.q_proj.weight"));
    assert!(!f0.has_tensor("mtp.fc.weight"));
}
