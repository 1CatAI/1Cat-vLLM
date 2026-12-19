// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Synthetic Safetensors unit tests for Mistral 5 (NemoChonk) `.1cw` packing:
// TP1/TP2/TP4 shapes & dtypes, MXFP4 + NVFP4 experts, FP8 qscale_weight, GDP Householder sharding,
// params.json & normalized config.json auto-detect, --dedup-replicated, and MTP skip/include.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Value, json};

use super::*;
use crate::auto_pack::{HfPackOptions, pack_hf_safetensors_with_options};
use crate::format::ONECW_FLAG_REPLICATED_OMITTED;
use crate::gguf_dequant::f16_to_f32;
use crate::onecw_writer::OnecwFile;

type StItem = (String, &'static str, Vec<usize>, Vec<u8>);

struct TmpGuard(PathBuf);

impl TmpGuard {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "onecat_m5_{tag}_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}

impl Drop for TmpGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn bf16(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

fn f32b(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn push_bf16(items: &mut Vec<StItem>, name: String, sh: Vec<usize>, val: f32) {
    let n: usize = sh.iter().product();
    items.push((name, "BF16", sh, bf16(&vec![val; n])));
}

fn push_fp8(items: &mut Vec<StItem>, p: &str, rows: usize, cols: usize, scale: f32) {
    // 0x38 in FP8 E4M3FN == 1.0, so dequantized FP16 equals `scale`.
    items.push((
        format!("{p}.weight"),
        "F8_E4M3",
        vec![rows, cols],
        vec![0x38; rows * cols],
    ));
    let sc = cols / 32;
    let sb = f32b(&vec![scale; rows * sc]);
    items.push((format!("{p}.qscale_weight"), "F32", vec![rows, sc], sb));
}

fn read_json_file(p: &Path) -> Value {
    serde_json::from_slice(&fs::read(p).unwrap()).unwrap()
}

fn shape_of(f: &OnecwFile, name: &str) -> Vec<i64> {
    f.tensor(name).unwrap().shape.clone()
}

fn write_indexed_st(dir: &Path, items: &[StItem]) {
    let shard = "consolidated-00001-of-00001.safetensors";
    let mut hdr = serde_json::Map::new();
    let mut wmap = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, dt, sh, b) in items {
        let s = payload.len();
        payload.extend_from_slice(b);
        hdr.insert(
            name.clone(),
            json!({"dtype": dt, "shape": sh, "data_offsets": [s, payload.len()]}),
        );
        wmap.insert(name.clone(), json!(shard));
    }
    let hb = serde_json::to_vec(&Value::Object(hdr)).unwrap();
    let mut f = File::create(dir.join(shard)).unwrap();
    f.write_all(&(hb.len() as u64).to_le_bytes()).unwrap();
    f.write_all(&hb).unwrap();
    f.write_all(&payload).unwrap();
    let idx = json!({"metadata": {}, "weight_map": Value::Object(wmap)});
    let idx_bytes = serde_json::to_vec(&idx).unwrap();
    fs::write(dir.join("consolidated.safetensors.index.json"), idx_bytes).unwrap();
}

fn synthetic_params(nvfp4: bool) -> Value {
    json!({
        "dim": 64, "n_layers": 5, "head_dim": 32, "hidden_dim": 128,
        "n_heads": 4, "n_kv_heads": 1, "rope_theta": 10000.0, "norm_eps": 1e-5,
        "vocab_size": 16, "tied_embeddings": false, "max_position_embeddings": 4096,
        "nope": "nope",
        "dsa": {
            "topk": 64, "n_heads": 4, "head_dim": 16, "rope_head_dim": 0,
            "match_nope": true, "norm_eps": 1e-6
        },
        "moe": {
            "num_experts": 4, "num_experts_per_tok": 2, "routed_scale": 3.16,
            "expert_hidden_dim": 128, "num_shared_experts": 1, "expert_latent_dim": 32,
            "shortcut_moe_pos1": true, "renorm_strategy": "NORMALIZED_SIGMOID",
            "experts_fake_quant": if nvfp4 { "nvfp4" } else { "mxfp4" }
        },
        "vision_encoder": { "hidden_size": 32, "num_hidden_layers": 1 },
        "mtp": { "n_layers": 1, "depth": 3, "is_moe": true, "shortcut_moe": true },
        "hybrid_layer_pattern": "M-*EM",
        "squared_relu_tanh_clamp_scale": 16.0,
        "gdp": {
            "n_qk_heads": 4, "n_v_heads": 4, "qk_head_dim": 16, "v_head_dim": 8,
            "conv_kernel_size": 4, "num_householder": 3
        },
        "residual": {
            "wide_residual": { "num_residuals": 3, "retention": { "max_forget": 0.1 } }
        },
        "quantization": { "qformat_weight": "fp8_e4m3", "block_size_out": 1, "block_size_in": 32 },
        "converted": if nvfp4 {
            json!({ "PackNvfp4RoutedExperts": true })
        } else {
            json!({ "PackMxfp4RoutedExperts": true })
        }
    })
}

fn push_wide_res(items: &mut Vec<StItem>, lp: &str, conn: &str) {
    let ks = [
        "reader.read_logit",
        "writer.discount.retention_logit",
        "writer.write_logit",
    ];
    for suf in ks {
        items.push((
            format!("{lp}.{conn}.{suf}"),
            "BF16",
            vec![3],
            bf16(&[0.5, 1.0, 1.5]),
        ));
    }
}

fn push_gdp_layer(items: &mut Vec<StItem>, lp: &str) {
    push_bf16(items, format!("{lp}.attention_norm.weight"), vec![64], 1.0);
    push_wide_res(items, lp, "attention_connection");
    for (k, sh) in [
        ("wq.weight", vec![64, 64]),
        ("wk.weight", vec![192, 64]),
        ("wv.weight", vec![96, 64]),
        ("wo_gate.weight", vec![32, 64]),
        ("wo.weight", vec![64, 32]),
        ("w_decay.weight", vec![4, 64]),
        ("w_beta.weight", vec![12, 64]),
        ("q_conv1d.weight", vec![64, 4]),
        ("k_conv1d.weight", vec![192, 1, 4]),
        ("v_conv1d.weight", vec![96, 4]),
        ("o_norm.weight", vec![32]),
        ("decay.A_log", vec![4]),
        ("decay.dt_bias", vec![4]),
    ] {
        push_bf16(items, format!("{lp}.attention.{k}"), sh, 0.25);
    }
}

fn push_dense_ffn_layer(items: &mut Vec<StItem>, lp: &str) {
    push_bf16(items, format!("{lp}.ffn_norm.weight"), vec![64], 1.0);
    push_wide_res(items, lp, "ffn_connection");
    push_fp8(items, &format!("{lp}.ffn.ffn.w1"), 128, 64, 2.0);
    push_fp8(items, &format!("{lp}.ffn.ffn.w2"), 64, 128, 0.5);
}

fn push_dsa_and_moe_layer(items: &mut Vec<StItem>, lp: &str, nvfp4: bool) {
    push_bf16(items, format!("{lp}.attention_norm.weight"), vec![64], 1.0);
    push_bf16(
        items,
        format!("{lp}.shortcut_moe_pre_norm.weight"),
        vec![64],
        1.0,
    );
    let sr = format!("{lp}.shortcut_moe_reader.read_logit");
    items.push((sr, "BF16", vec![3], bf16(&[0.2, 0.4, 0.6])));
    push_wide_res(items, lp, "attention_connection");
    push_wide_res(items, lp, "ffn_connection");

    // DSA FP8 Q/O + MQA-1 replicated K/V + replicated 4-head indexer.
    push_fp8(items, &format!("{lp}.attention.wq"), 128, 64, 1.5);
    push_fp8(items, &format!("{lp}.attention.wo"), 64, 128, 1.0);
    push_fp8(items, &format!("{lp}.attention.indexer.wq_b"), 64, 64, 1.0);
    for (k, sh, v) in [
        ("attention.wk.weight", vec![32, 64], 0.5),
        ("attention.wv.weight", vec![32, 64], 0.5),
        ("attention.indexer.q_input_norm.weight", vec![64], 1.0),
        ("attention.indexer.q_input_norm.bias", vec![64], 0.0),
        ("attention.indexer.k_norm.weight", vec![16], 1.0),
        ("attention.indexer.k_norm.bias", vec![16], 0.0),
        ("attention.indexer.wk.weight", vec![16, 64], 0.5),
        ("attention.indexer.weights_proj.weight", vec![4, 64], 0.5),
        // LatentMoE trunk + shared expert.
        ("gate.weight", vec![4, 64], 0.5),
        ("routed_expert_down_proj.weight", vec![32, 64], 0.5),
        ("routed_expert_up_proj.weight", vec![64, 32], 0.5),
        ("routed_expert_norm.weight", vec![32], 1.0),
        ("shared_experts.w1.weight", vec![128, 64], 0.5),
        ("shared_experts.w2.weight", vec![64, 128], 0.5),
    ] {
        push_bf16(items, format!("{lp}.{k}"), sh, v);
    }
    items.push((
        format!("{lp}.router_biases"),
        "BF16",
        vec![4],
        bf16(&[0.1, 0.2, 0.3, 0.4]),
    ));

    for e in 0..4usize {
        let ep = format!("{lp}.experts.{e}");
        let w1_b = vec![0x21 + e as u8; 128 * 16];
        let w2_b = vec![0x41 + e as u8; 32 * 64];
        items.push((format!("{ep}.w1.weight"), "U8", vec![128, 16], w1_b));
        items.push((format!("{ep}.w2.weight"), "U8", vec![32, 64], w2_b));
        if nvfp4 {
            let s1_g = f32b(&[0.25 * (e + 1) as f32]);
            let s2_g = f32b(&[1.0 + 0.5 * e as f32]);
            items.push((
                format!("{ep}.w1.weight_scale"),
                "F8_E4M3",
                vec![128, 2],
                vec![0x38; 256],
            ));
            items.push((format!("{ep}.w1.weight_scale_2"), "F32", vec![1], s1_g));
            items.push((
                format!("{ep}.w2.weight_scale"),
                "F8_E4M3",
                vec![32, 8],
                vec![0x38; 256],
            ));
            items.push((format!("{ep}.w2.weight_scale_2"), "F32", vec![1], s2_g));
        } else {
            items.push((
                format!("{ep}.w1.weight_scale"),
                "U8",
                vec![128, 1],
                vec![127u8; 128],
            ));
            items.push((
                format!("{ep}.w2.weight_scale"),
                "U8",
                vec![32, 4],
                vec![127u8; 128],
            ));
        }
    }
}

fn build_synthetic_mistral5(dir: &Path, nvfp4: bool, normalized_cfg_only: bool) {
    fs::create_dir_all(dir).unwrap();
    let params = synthetic_params(nvfp4);
    if normalized_cfg_only {
        let mut cfg = parse_from_params_json(&params)
            .unwrap()
            .normalized_config
            .unwrap();
        cfg["architectures"] = json!(["Mistral5ForCausalLM"]);
        fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    } else {
        fs::write(
            dir.join("params.json"),
            serde_json::to_vec(&params).unwrap(),
        )
        .unwrap();
        fs::write(dir.join("tekken.json"), b"{}").unwrap();
        fs::write(dir.join("README.md"), b"# NemoChonk\n").unwrap();
        fs::write(dir.join("LICENSE.md"), b"Apache-2.0\n").unwrap();
    }

    let mut items: Vec<StItem> = Vec::new();
    for (k, sh, v) in [
        ("tok_embeddings.weight", vec![16, 64], 1.0),
        ("norm.weight", vec![64], 1.0),
        ("output.weight", vec![16, 64], 0.5),
        // Built-in 1L MTP top-level tensors.
        ("mtp_norm_h.weight", vec![64], 1.0),
        ("mtp_norm_e.weight", vec![64], 1.0),
        ("mtp_norm.weight", vec![64], 1.0),
        ("mtp_linear.weight", vec![64, 128], 0.25),
        // Complete 1-layer synthetic Pixtral vision encoder + spatial merger + adapter.
        ("vision_encoder.patch_conv.weight", vec![16, 3, 2, 2], 0.25),
        ("vision_encoder.ln_pre.weight", vec![16], 1.0),
        (
            "vision_encoder.transformer.layers.0.attention_norm.weight",
            vec![16],
            1.0,
        ),
        (
            "vision_encoder.transformer.layers.0.attention.wq.weight",
            vec![16, 16],
            0.1,
        ),
        (
            "vision_encoder.transformer.layers.0.attention.wk.weight",
            vec![16, 16],
            0.2,
        ),
        (
            "vision_encoder.transformer.layers.0.attention.wv.weight",
            vec![16, 16],
            0.3,
        ),
        (
            "vision_encoder.transformer.layers.0.attention.wo.weight",
            vec![16, 16],
            0.4,
        ),
        (
            "vision_encoder.transformer.layers.0.ffn_norm.weight",
            vec![16],
            1.0,
        ),
        (
            "vision_encoder.transformer.layers.0.feed_forward.w1.weight",
            vec![32, 16],
            0.1,
        ),
        (
            "vision_encoder.transformer.layers.0.feed_forward.w3.weight",
            vec![32, 16],
            0.2,
        ),
        (
            "vision_encoder.transformer.layers.0.feed_forward.w2.weight",
            vec![16, 32],
            0.3,
        ),
        ("pre_mm_projector_norm.weight", vec![16], 1.0),
        ("patch_merger.merging_layer.weight", vec![16, 64], 0.5),
        ("vision_language_adapter.w_in.weight", vec![64, 16], 0.25),
        ("vision_language_adapter.w_out.weight", vec![64, 64], 0.25),
    ] {
        push_bf16(&mut items, k.into(), sh, v);
    }
    let wr_k = "wide_residual_readout.read_logit".to_string();
    items.push((wr_k, "BF16", vec![3], bf16(&[0.1, 0.2, 0.3])));
    push_gdp_layer(&mut items, "layers.0");
    push_dense_ffn_layer(&mut items, "layers.1");
    push_dsa_and_moe_layer(&mut items, "layers.2", nvfp4);
    // layers.3 is shortcut 'E': intentionally absent!
    push_gdp_layer(&mut items, "layers.4");
    push_dsa_and_moe_layer(&mut items, "mtp_layers.0", nvfp4);
    write_indexed_st(dir, &items);
}

#[test]
fn shard_gdp_householder_rows_heads_major_and_interleaved() {
    // 4 heads, householder=3, head_dim=2, 1 byte/row -> 24 sequential row ids 0..24.
    let buf: Vec<u8> = (0u8..24).collect();
    // heads_major=true: [H=4, R=3, D=2] -> rank 0 gets 0..12, rank 1 gets 12..24.
    assert_eq!(
        shard_gdp_householder_rows(&buf, 4, 3, 2, 1, 0, 2, true).unwrap(),
        (0u8..12).collect::<Vec<_>>()
    );
    assert_eq!(
        shard_gdp_householder_rows(&buf, 4, 3, 2, 1, 1, 2, true).unwrap(),
        (12u8..24).collect::<Vec<_>>()
    );
    // heads_major=false: [R=3, H=4, D=2] -> rank 1 gathers offsets [4..8) in each of 3 blocks.
    assert_eq!(
        shard_gdp_householder_rows(&buf, 4, 3, 2, 1, 1, 2, false).unwrap(),
        vec![4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23]
    );
    assert_eq!(
        shard_gdp_householder_rows(&buf, 4, 3, 2, 1, 3, 4, false).unwrap(),
        vec![6, 7, 14, 15, 22, 23]
    );
    assert!(shard_gdp_householder_rows(&buf, 4, 3, 2, 1, 0, 3, true).is_err());
    assert!(shard_gdp_householder_rows(&buf[..20], 4, 3, 2, 1, 0, 2, true).is_err());
    assert!(shard_gdp_householder_rows(&buf, 4, 3, 2, 1, 2, 2, true).is_err());
}

#[test]
fn mistral5_params_json_auto_detect_mxfp4_tp1_tp2_tp4_and_dedup() {
    let tmp = TmpGuard::new("mxfp4");
    let mdir = tmp.0.join("NemoChonk-Mini");
    build_synthetic_mistral5(&mdir, false, false);

    for tp in [1usize, 2, 4] {
        let out = tmp.0.join(format!("pack_tp{tp}"));
        let opts = HfPackOptions {
            tp_size: tp,
            dedup_replicated: true,
            ..HfPackOptions::default()
        };
        let summary = pack_hf_safetensors_with_options(&mdir, &out, &opts).unwrap();
        assert_eq!(summary.model_arch, "Mistral5ForConditionalGeneration");
        assert_eq!(summary.tp_size, tp);
        assert!(summary.has_mtp);
        assert!(!summary.has_dflash2);

        for f in [
            "params.json",
            "tekken.json",
            "README.md",
            "LICENSE.md",
            "config.json",
        ] {
            assert!(out.join(f).is_file(), "missing {f} in tp={tp} pack");
        }
        let cfg = read_json_file(&out.join("config.json"));
        assert_eq!(cfg["model_type"], json!("mistral5"));
        assert_eq!(cfg["hybrid_layer_pattern"], json!("M-*EM"));
        assert_eq!(cfg["quantization_config"]["quant_method"], json!("mxfp4"));

        let pm = read_json_file(&out.join("pack_meta.json"));
        assert_eq!(pm["has_mtp"], json!(true));
        assert_eq!(pm["expert_quant"], json!("mxfp4"));
        assert_eq!(pm["has_vision"], json!(true));
        assert_eq!(pm["vision_layers"], json!(1));
        assert_eq!(pm["skipped_vision_tensors"], json!(0));
        assert!(cfg.get("vision_encoder").is_some_and(|v| v.is_object()));

        let f0 = OnecwFile::open(&out.join("rank0.1cw")).unwrap();
        let tpi = tp as i64;
        assert_eq!(
            shape_of(&f0, "vision_encoder.patch_conv.weight"),
            vec![16, 12]
        );
        assert!(
            f0.tensor("vision_encoder.patch_conv.weight")
                .unwrap()
                .replicated
        );
        assert_eq!(
            shape_of(
                &f0,
                "vision_encoder.transformer.layers.0.attention.wqkv.weight"
            ),
            vec![48 / tpi, 16]
        );
        assert_eq!(
            shape_of(
                &f0,
                "vision_encoder.transformer.layers.0.attention.wo.weight"
            ),
            vec![16, 16 / tpi]
        );
        assert_eq!(
            shape_of(
                &f0,
                "vision_encoder.transformer.layers.0.feed_forward.w13.weight"
            ),
            vec![64 / tpi, 16]
        );
        assert_eq!(
            shape_of(
                &f0,
                "vision_encoder.transformer.layers.0.feed_forward.w2.weight"
            ),
            vec![16, 32 / tpi]
        );
        assert_eq!(
            shape_of(&f0, "patch_merger.merging_layer.weight"),
            vec![16, 64]
        );
        assert_eq!(shape_of(&f0, "embed_tokens.weight"), vec![16, 64]);
        assert!(f0.tensor("embed_tokens.weight").unwrap().replicated);
        assert_eq!(shape_of(&f0, "lm_head.weight"), vec![16 / tpi, 64]);
        assert_eq!(
            f0.tensor("wide_residual_readout.read_logit").unwrap().dtype,
            "fp32"
        );
        assert_eq!(
            shape_of(&f0, "layers.0.attention.wk.weight"),
            vec![192 / tpi, 64]
        );
        assert_eq!(
            shape_of(&f0, "layers.0.attention.k_conv1d.weight"),
            vec![192 / tpi, 4]
        );
        assert_eq!(
            shape_of(&f0, "layers.0.attention.w_beta.weight"),
            vec![12 / tpi, 64]
        );
        assert_eq!(
            shape_of(&f0, "layers.0.attention.wo.weight"),
            vec![64, 32 / tpi]
        );
        assert_eq!(
            f0.tensor("layers.0.attention.decay.A_log").unwrap().dtype,
            "fp32"
        );
        assert_eq!(
            shape_of(&f0, "layers.0.attention.decay.A_log"),
            vec![4 / tpi]
        );

        // Dense FFN FP8 dequantization value check + preserved sharded qscale_weight.
        let w1_t = f0.tensor("layers.1.ffn.ffn.w1.weight").unwrap();
        assert_eq!(w1_t.dtype, "fp16");
        assert_eq!(w1_t.shape, vec![128 / tpi, 64]);
        let w1_b = f0
            .read_tensor_bytes("layers.1.ffn.ffn.w1.weight")
            .unwrap()
            .unwrap();
        assert_eq!(f16_to_f32(u16::from_le_bytes([w1_b[0], w1_b[1]])), 2.0);
        assert_eq!(
            shape_of(&f0, "layers.1.ffn.ffn.w1.qscale_weight"),
            vec![128 / tpi, 2]
        );
        assert_eq!(
            shape_of(&f0, "layers.1.ffn.ffn.w2.qscale_weight"),
            vec![64, 4 / tpi]
        );

        // DSA + LatentMoE MXFP4 shapes & dtypes.
        assert!(
            f0.tensor("layers.2.attention.wk.weight")
                .unwrap()
                .replicated
        );
        assert!(
            f0.tensor("layers.2.attention.indexer.wq_b.weight")
                .unwrap()
                .replicated
        );
        assert_eq!(
            shape_of(&f0, "layers.2.attention.wq.weight"),
            vec![128 / tpi, 64]
        );
        assert_eq!(
            shape_of(&f0, "layers.2.attention.wo.weight"),
            vec![64, 128 / tpi]
        );
        assert_eq!(
            shape_of(&f0, "layers.2.routed_expert_down_proj.weight"),
            vec![32 / tpi, 64]
        );
        assert_eq!(
            shape_of(&f0, "layers.2.routed_expert_up_proj.weight"),
            vec![64, 32 / tpi]
        );
        let ew1 = f0.tensor("layers.2.experts.w1.weight").unwrap();
        assert_eq!(
            (ew1.dtype.as_str(), ew1.layout.as_str()),
            ("mxfp4_e2m1", "mxfp4_v41")
        );
        assert_eq!(ew1.shape, vec![4, 128 / tpi, 16]);
        let es1 = f0.tensor("layers.2.experts.w1.weight_scale").unwrap();
        assert_eq!(
            (es1.dtype.as_str(), es1.layout.as_str()),
            ("uint8", "row_major")
        );
        assert_eq!(es1.shape, vec![4, 128 / tpi, 1]);
        assert_eq!(
            shape_of(&f0, "layers.2.experts.w2.weight"),
            vec![4, 32, 64 / tpi]
        );
        assert_eq!(
            shape_of(&f0, "layers.2.experts.w2.weight_scale"),
            vec![4, 32, 4 / tpi]
        );
        // Layer 3 is shortcut 'E' -> no layers.3.* tensors emitted.
        assert!(!f0.tensor_names().iter().any(|n| n.starts_with("layers.3.")));

        // Embedded 1L MTP tensors under canonical `mtp.*` prefix.
        assert_eq!(shape_of(&f0, "mtp.eh_proj.weight"), vec![64, 128]);
        assert_eq!(
            shape_of(&f0, "mtp.layers.0.experts.w1.weight"),
            vec![4, 128 / tpi, 16]
        );

        if tp > 1 {
            let f1 = OnecwFile::open(&out.join("rank1.1cw")).unwrap();
            assert_ne!(f1.header().flags & ONECW_FLAG_REPLICATED_OMITTED, 0);
            for rep_k in [
                "embed_tokens.weight",
                "layers.2.attention.indexer.wq_b.weight",
                "mtp.eh_proj.weight",
            ] {
                assert_eq!(f1.read_tensor_bytes(rep_k).unwrap(), None);
            }
        }
    }
}

#[test]
fn mistral5_nvfp4_repack_skip_mtp_shard_embed_and_normalized_config() {
    let tmp = TmpGuard::new("nvfp4");
    let mdir_nv = tmp.0.join("NemoChonk-NVFP4");
    build_synthetic_mistral5(&mdir_nv, true, false);

    // 1. NVFP4 experts + skip_embedded_mtp + shard_embed_tokens + checksums.
    let out_nv = tmp.0.join("pack_nv_tp2");
    let nv_opts = Mistral5PackOptions {
        tp_size: 2,
        dedup_replicated: true,
        shard_embed_tokens: true,
        skip_embedded_mtp: true,
        checksum: true,
        ..Mistral5PackOptions::default()
    };
    let sum = pack_mistral5_to_onecw(&mdir_nv, &out_nv, &nv_opts).unwrap();
    assert!(!sum.has_mtp);
    let cfg = read_json_file(&out_nv.join("config.json"));
    assert_eq!(cfg["quantization_config"]["quant_method"], json!("nvfp4"));

    let f0 = OnecwFile::open(&out_nv.join("rank0.1cw")).unwrap();
    assert!(!f0.has_tensor("mtp.eh_proj.weight"));
    assert!(!f0.tensor_names().iter().any(|n| n.starts_with("mtp.")));
    assert!(!f0.tensor("embed_tokens.weight").unwrap().replicated);
    assert_eq!(shape_of(&f0, "embed_tokens.weight"), vec![8, 64]);

    let w1 = f0.tensor("layers.2.experts.w1.weight").unwrap();
    assert_eq!(
        (w1.dtype.as_str(), w1.layout.as_str()),
        ("nvfp4_e2m1", "nvfp4_raw")
    );
    assert_eq!(w1.shape, vec![4, 64, 16]);
    let s1 = f0.tensor("layers.2.experts.w1.weight_scale").unwrap();
    assert_eq!(
        (s1.dtype.as_str(), s1.layout.as_str()),
        ("fp8_e4m3", "nvfp4_raw")
    );
    assert_eq!(s1.shape, vec![4, 64, 2]);
    let read_f32s = |k: &str| -> Vec<f32> {
        let b = f0.read_tensor_bytes(k).unwrap().unwrap();
        b.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    };
    assert_eq!(
        read_f32s("layers.2.experts.w1.weight_scale_2"),
        vec![0.25, 0.5, 0.75, 1.0]
    );
    assert_eq!(
        read_f32s("layers.2.experts.w2.weight_scale_2"),
        vec![1.0, 1.5, 2.0, 2.5]
    );
    assert_eq!(
        shape_of(&f0, "layers.2.experts.w2.weight_scale"),
        vec![4, 32, 4]
    );

    // 2. Auto-detect normalized config.json (no params.json) via pack_hf_safetensors_with_options.
    let mdir_norm = tmp.0.join("NemoChonk-NormCfg");
    build_synthetic_mistral5(&mdir_norm, false, true);
    let out_norm = tmp.0.join("pack_norm_tp2");
    let norm_opts = HfPackOptions {
        tp_size: 2,
        ..HfPackOptions::default()
    };
    let sum_norm = pack_hf_safetensors_with_options(&mdir_norm, &out_norm, &norm_opts).unwrap();
    assert_eq!(sum_norm.model_arch, "Mistral5ForCausalLM");
    assert!(sum_norm.has_mtp);
}

#[test]
fn mistral5_packer_rejects_external_dflash2_dir_fail_fast() {
    let tmp = TmpGuard::new("reject_dflash2");
    let mdir = tmp.0.join("NemoChonk-Mini");
    let df_dir = tmp.0.join("fake_dflash2");
    build_synthetic_mistral5(&mdir, false, false);
    fs::create_dir_all(&df_dir).unwrap();

    // 1. Direct `pack_mistral5_to_onecw` with `dflash2_dir` fails fast with a clear MTP3 message.
    let direct_out = tmp.0.join("out_direct");
    let direct_opts = Mistral5PackOptions {
        tp_size: 2,
        dflash2_dir: Some(df_dir.clone()),
        ..Mistral5PackOptions::default()
    };
    let direct_err = pack_mistral5_to_onecw(&mdir, &direct_out, &direct_opts)
        .unwrap_err()
        .to_string();
    assert!(
        direct_err.contains("MTP3") && direct_err.contains("--dflash2-dir"),
        "unexpected direct pack error: {direct_err}"
    );
    assert!(!direct_out.exists());

    // 2. Auto-pack dispatch (`pack_hf_safetensors_with_options`) also rejects `--dflash2-dir`.
    let auto_out = tmp.0.join("out_auto");
    let auto_opts = HfPackOptions {
        tp_size: 2,
        dflash2_dir: Some(df_dir),
        ..HfPackOptions::default()
    };
    let auto_err = pack_hf_safetensors_with_options(&mdir, &auto_out, &auto_opts)
        .unwrap_err()
        .to_string();
    assert!(
        auto_err.contains("MTP3") && auto_err.contains("--dflash2-dir"),
        "unexpected auto-pack error: {auto_err}"
    );
}
