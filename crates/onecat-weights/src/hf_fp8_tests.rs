// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Unit tests for per-channel (`weight_scale` [N, 1] / [N]), per-tensor,
// and official blockwise (`weight_scale_inv`) FP8 packing across TP1/TP2/TP4 + MTP.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Value, json};

use crate::auto_pack::pack_hf_safetensors_to_onecw;
use crate::gguf_dequant::f16_to_f32;
use crate::onecw_writer::OnecwFile;
use crate::pack_ops::{dequant_fp8_block_to_fp16, f32_to_fp8_e4m3};

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "onecat_fp8_{tag}_{}_{}",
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

fn read_f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn write_st(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
    let mut hdr = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let start = payload.len();
        payload.extend_from_slice(bytes);
        hdr.insert(
            (*name).to_string(),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [start, payload.len()]}),
        );
    }
    let hb = serde_json::to_vec(&Value::Object(hdr)).unwrap();
    let mut f = File::create(path).unwrap();
    f.write_all(&(hb.len() as u64).to_le_bytes()).unwrap();
    f.write_all(&hb).unwrap();
    f.write_all(&payload).unwrap();
}

fn fp8_row_pattern(rows: usize, cols: usize, val_fn: impl Fn(usize, usize) -> f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            out.push(f32_to_fp8_e4m3(val_fn(r, c)));
        }
    }
    out
}

fn build_synthetic_per_channel_fp8_model(model_dir: &Path) {
    fs::create_dir_all(model_dir).unwrap();
    // H=32, inter=32, 2 layers (L0 linear_attn BF16 + MLP FP8 channel; L1 full_attn + MLP FP8 channel),
    // num_heads=4, num_kv_heads=2, head_dim=8, attn_output_gate=true, GDN k_heads=4, v_heads=8, kd=4, vd=4.
    let cfg = json!({
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "text_config": {
            "hidden_size": 32, "intermediate_size": 32, "vocab_size": 8,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 8, "attn_output_gate": true, "tie_word_embeddings": false,
            "linear_num_key_heads": 4, "linear_num_value_heads": 8,
            "linear_key_head_dim": 4, "linear_value_head_dim": 4,
            "layer_types": ["linear_attention", "full_attention"]
        },
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": "float-quantized",
            "config_groups": {
                "group_0": {
                    "weights": {"num_bits": 8, "type": "float", "symmetric": true, "strategy": "channel", "dynamic": false},
                    "input_activations": null,
                    "targets": ["Linear"]
                }
            }
        }
    });
    fs::write(
        model_dir.join("config.json"),
        serde_json::to_vec(&cfg).unwrap(),
    )
    .unwrap();

    let mut t: Vec<(&'static str, &'static str, Vec<usize>, Vec<u8>)> = vec![
        (
            "model.language_model.embed_tokens.weight",
            "BF16",
            vec![8, 32],
            bf16_bytes(&[1.0; 256]),
        ),
        (
            "lm_head.weight",
            "BF16",
            vec![8, 32],
            bf16_bytes(&[0.5; 256]),
        ),
        (
            "model.language_model.norm.weight",
            "BF16",
            vec![32],
            bf16_bytes(&[1.0; 32]),
        ),
        // Layer 0: GDN unquantized BF16 (matching hoborific/Qwen3.8-27B-W8A16-FP8 ignore list)
        (
            "model.language_model.layers.0.input_layernorm.weight",
            "BF16",
            vec![32],
            bf16_bytes(&[1.0; 32]),
        ),
        (
            "model.language_model.layers.0.post_attention_layernorm.weight",
            "BF16",
            vec![32],
            bf16_bytes(&[1.0; 32]),
        ),
        (
            "model.language_model.layers.0.linear_attn.norm.weight",
            "BF16",
            vec![4],
            bf16_bytes(&[1.0; 4]),
        ),
        (
            "model.language_model.layers.0.linear_attn.conv1d.weight",
            "BF16",
            vec![64, 1, 4],
            bf16_bytes(&[0.25; 256]),
        ),
        (
            "model.language_model.layers.0.linear_attn.A_log",
            "BF16",
            vec![8],
            bf16_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
        ),
        (
            "model.language_model.layers.0.linear_attn.dt_bias",
            "F32",
            vec![8],
            f32_bytes(&[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]),
        ),
        (
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
            "BF16",
            vec![64, 32],
            bf16_bytes(&[0.5; 64 * 32]),
        ),
        (
            "model.language_model.layers.0.linear_attn.in_proj_z.weight",
            "BF16",
            vec![32, 32],
            bf16_bytes(&[0.5; 32 * 32]),
        ),
        (
            "model.language_model.layers.0.linear_attn.in_proj_b.weight",
            "BF16",
            vec![8, 32],
            bf16_bytes(&[0.5; 8 * 32]),
        ),
        (
            "model.language_model.layers.0.linear_attn.in_proj_a.weight",
            "BF16",
            vec![8, 32],
            bf16_bytes(&[0.25; 8 * 32]),
        ),
        (
            "model.language_model.layers.0.linear_attn.out_proj.weight",
            "BF16",
            vec![32, 32],
            bf16_bytes(&[0.5; 32 * 32]),
        ),
        // Layer 0 MLP: per-channel FP8 with 2D [32, 1] F32 weight_scale
        (
            "model.language_model.layers.0.mlp.gate_proj.weight",
            "F8_E4M3",
            vec![32, 32],
            fp8_row_pattern(32, 32, |_, _| 2.0),
        ),
        (
            "model.language_model.layers.0.mlp.gate_proj.weight_scale",
            "F32",
            vec![32, 1],
            f32_bytes(&(0..32).map(|r| (r + 1) as f32 * 0.25).collect::<Vec<_>>()),
        ),
        (
            "model.language_model.layers.0.mlp.up_proj.weight",
            "F8_E4M3",
            vec![32, 32],
            fp8_row_pattern(32, 32, |_, _| 1.0),
        ),
        (
            "model.language_model.layers.0.mlp.up_proj.weight_scale",
            "F32",
            vec![32, 1],
            f32_bytes(&(0..32).map(|r| (r + 101) as f32 * 0.25).collect::<Vec<_>>()),
        ),
        (
            "model.language_model.layers.0.mlp.down_proj.weight",
            "F8_E4M3",
            vec![32, 32],
            fp8_row_pattern(32, 32, |_, c| if c < 16 { 1.0 } else { 2.0 }),
        ),
        (
            "model.language_model.layers.0.mlp.down_proj.weight_scale",
            "F32",
            vec![32, 1],
            f32_bytes(&(0..32).map(|r| (r + 1) as f32 * 0.5).collect::<Vec<_>>()),
        ),
        // Layer 1 FullAttn: per-channel FP8 gated q_proj [64, 32], k/v_proj [16, 32], o_proj [32, 32]
        // Use 1D [N] weight_scale on k_proj to verify 1D per-channel scales also pack identically.
        (
            "model.language_model.layers.1.input_layernorm.weight",
            "BF16",
            vec![32],
            bf16_bytes(&[1.0; 32]),
        ),
        (
            "model.language_model.layers.1.post_attention_layernorm.weight",
            "BF16",
            vec![32],
            bf16_bytes(&[1.0; 32]),
        ),
        (
            "model.language_model.layers.1.self_attn.q_norm.weight",
            "BF16",
            vec![8],
            bf16_bytes(&[1.0; 8]),
        ),
        (
            "model.language_model.layers.1.self_attn.k_norm.weight",
            "BF16",
            vec![8],
            bf16_bytes(&[1.0; 8]),
        ),
        (
            "model.language_model.layers.1.self_attn.q_proj.weight",
            "F8_E4M3",
            vec![64, 32],
            fp8_row_pattern(64, 32, |r, _| if (r / 8) % 2 == 0 { 1.0 } else { 2.0 }),
        ),
        (
            "model.language_model.layers.1.self_attn.q_proj.weight_scale",
            "F32",
            vec![64, 1],
            f32_bytes(
                &(0..64)
                    .map(|r| {
                        if (r / 8) % 2 == 0 {
                            (r + 1) as f32
                        } else {
                            100.0 + r as f32
                        }
                    })
                    .collect::<Vec<_>>(),
            ),
        ),
        (
            "model.language_model.layers.1.self_attn.k_proj.weight",
            "F8_E4M3",
            vec![16, 32],
            fp8_row_pattern(16, 32, |_, _| 1.5),
        ),
        (
            "model.language_model.layers.1.self_attn.k_proj.weight_scale",
            "F32",
            vec![16],
            f32_bytes(&(0..16).map(|r| (r + 1) as f32 * 0.125).collect::<Vec<_>>()),
        ),
        (
            "model.language_model.layers.1.self_attn.v_proj.weight",
            "F8_E4M3",
            vec![16, 32],
            fp8_row_pattern(16, 32, |_, _| 0.5),
        ),
        (
            "model.language_model.layers.1.self_attn.v_proj.weight_scale",
            "F32",
            vec![16, 1],
            f32_bytes(&(0..16).map(|r| (r + 1) as f32 * 0.25).collect::<Vec<_>>()),
        ),
        (
            "model.language_model.layers.1.self_attn.o_proj.weight",
            "F8_E4M3",
            vec![32, 32],
            fp8_row_pattern(32, 32, |_, c| if c < 16 { 1.0 } else { 3.0 }),
        ),
        (
            "model.language_model.layers.1.self_attn.o_proj.weight_scale",
            "F32",
            vec![32, 1],
            f32_bytes(&(0..32).map(|r| (r + 1) as f32 * 0.25).collect::<Vec<_>>()),
        ),
        (
            "model.language_model.layers.1.mlp.gate_proj.weight",
            "F8_E4M3",
            vec![32, 32],
            fp8_row_pattern(32, 32, |_, _| 1.0),
        ),
        (
            "model.language_model.layers.1.mlp.gate_proj.weight_scale",
            "F32",
            vec![32, 1],
            f32_bytes(&[0.5; 32]),
        ),
        (
            "model.language_model.layers.1.mlp.up_proj.weight",
            "F8_E4M3",
            vec![32, 32],
            fp8_row_pattern(32, 32, |_, _| 1.0),
        ),
        (
            "model.language_model.layers.1.mlp.up_proj.weight_scale",
            "F32",
            vec![32, 1],
            f32_bytes(&[0.25; 32]),
        ),
        (
            "model.language_model.layers.1.mlp.down_proj.weight",
            "F8_E4M3",
            vec![32, 32],
            fp8_row_pattern(32, 32, |_, _| 1.0),
        ),
        (
            "model.language_model.layers.1.mlp.down_proj.weight_scale",
            "F32",
            vec![32, 1],
            f32_bytes(&[0.75; 32]),
        ),
    ];

    // Embedded MTP: mtp.fc is BF16 (ignored), mtp.layers.0.* projections are per-channel FP8!
    for k in [
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
        "mtp.norm.weight",
        "mtp.layers.0.input_layernorm.weight",
        "mtp.layers.0.post_attention_layernorm.weight",
    ] {
        t.push((k, "BF16", vec![32], bf16_bytes(&[1.0; 32])));
    }
    t.push((
        "mtp.fc.weight",
        "BF16",
        vec![32, 64],
        bf16_bytes(&[0.5; 2048]),
    ));
    t.push((
        "mtp.layers.0.self_attn.q_proj.weight",
        "F8_E4M3",
        vec![64, 32],
        fp8_row_pattern(64, 32, |_, _| 1.0),
    ));
    t.push((
        "mtp.layers.0.self_attn.q_proj.weight_scale",
        "F32",
        vec![64, 1],
        f32_bytes(&(0..64).map(|r| (r + 1) as f32 * 0.5).collect::<Vec<_>>()),
    ));
    t.push((
        "mtp.layers.0.self_attn.k_proj.weight",
        "F8_E4M3",
        vec![16, 32],
        fp8_row_pattern(16, 32, |_, _| 1.0),
    ));
    t.push((
        "mtp.layers.0.self_attn.k_proj.weight_scale",
        "F32",
        vec![16, 1],
        f32_bytes(&[0.5; 16]),
    ));
    t.push((
        "mtp.layers.0.self_attn.v_proj.weight",
        "F8_E4M3",
        vec![16, 32],
        fp8_row_pattern(16, 32, |_, _| 1.0),
    ));
    t.push((
        "mtp.layers.0.self_attn.v_proj.weight_scale",
        "F32",
        vec![16, 1],
        f32_bytes(&[0.25; 16]),
    ));
    t.push((
        "mtp.layers.0.self_attn.o_proj.weight",
        "F8_E4M3",
        vec![32, 32],
        fp8_row_pattern(32, 32, |_, _| 1.0),
    ));
    t.push((
        "mtp.layers.0.self_attn.o_proj.weight_scale",
        "F32",
        vec![32, 1],
        f32_bytes(&(0..32).map(|r| (r + 1) as f32 * 0.125).collect::<Vec<_>>()),
    ));
    t.push((
        "mtp.layers.0.mlp.gate_proj.weight",
        "F8_E4M3",
        vec![32, 32],
        fp8_row_pattern(32, 32, |_, _| 1.0),
    ));
    t.push((
        "mtp.layers.0.mlp.gate_proj.weight_scale",
        "F32",
        vec![32, 1],
        f32_bytes(&[0.5; 32]),
    ));
    t.push((
        "mtp.layers.0.mlp.up_proj.weight",
        "F8_E4M3",
        vec![32, 32],
        fp8_row_pattern(32, 32, |_, _| 2.0),
    ));
    t.push((
        "mtp.layers.0.mlp.up_proj.weight_scale",
        "F32",
        vec![32, 1],
        f32_bytes(&[0.25; 32]),
    ));
    t.push((
        "mtp.layers.0.mlp.down_proj.weight",
        "F8_E4M3",
        vec![32, 32],
        fp8_row_pattern(32, 32, |_, _| 1.5),
    ));
    t.push((
        "mtp.layers.0.mlp.down_proj.weight_scale",
        "F32",
        vec![32, 1],
        f32_bytes(&[0.5; 32]),
    ));

    write_st(&model_dir.join("model.safetensors"), &t);
}

#[test]
fn rsi0059_per_channel_fp8_packs_tp1_tp2_tp4_with_exact_scales_and_row_replication() {
    let tmp = TempDir::new("rsi0059");
    let model_dir = tmp.0.join("Qwen38-PerChannel-FP8");
    build_synthetic_per_channel_fp8_model(&model_dir);

    for tp in [1usize, 2, 4] {
        let out_dir = tmp.0.join(format!("out_tp{tp}"));
        let summary = pack_hf_safetensors_to_onecw(&model_dir, &out_dir, tp, 1, false, true)
            .unwrap_or_else(|e| panic!("TP={tp} pack failed: {e:#}"));
        assert!(summary.has_mtp);

        for rank in 0..tp {
            let f = OnecwFile::open(&out_dir.join(format!("rank{rank}.1cw"))).unwrap();

            // 1. Fused MLP gate_up stays native FP8 (`fp8_e4m3` + `weight_scale_inv` [2*32/tp, 1]).
            let gu_w = f.tensor("layers.0.mlp.gate_up_proj.weight").unwrap();
            let gu_s = f
                .tensor("layers.0.mlp.gate_up_proj.weight_scale_inv")
                .unwrap();
            assert_eq!(
                (gu_w.dtype.as_str(), gu_w.layout.as_str()),
                ("fp8_e4m3", "fp8_block32")
            );
            assert_eq!(gu_w.shape, vec![(64 / tp) as i64, 32]);
            assert_eq!(gu_s.shape, vec![(64 / tp) as i64, 1]);
            let gu_s_vals = read_f32s(
                &f.read_tensor_bytes("layers.0.mlp.gate_up_proj.weight_scale_inv")
                    .unwrap()
                    .unwrap(),
            );
            let row0 = rank * (32 / tp);
            assert_eq!(gu_s_vals[0], (row0 + 1) as f32 * 0.25);
            assert_eq!(gu_s_vals[32 / tp], (row0 + 101) as f32 * 0.25);

            // 2. Row-parallel down_proj & o_proj MUST remain FP8 (never bloated to FP16!) with replicated [32, 1] scale!
            let dn_w = f.tensor("layers.0.mlp.down_proj.weight").unwrap();
            let dn_s = f.tensor("layers.0.mlp.down_proj.weight_scale_inv").unwrap();
            assert_eq!(dn_w.dtype.as_str(), "fp8_e4m3");
            assert_eq!(dn_w.shape, vec![32, (32 / tp) as i64]);
            assert_eq!(dn_s.shape, vec![32, 1]);
            let dn_w_bytes = f
                .read_tensor_bytes("layers.0.mlp.down_proj.weight")
                .unwrap()
                .unwrap();
            let dn_s_bytes = f
                .read_tensor_bytes("layers.0.mlp.down_proj.weight_scale_inv")
                .unwrap()
                .unwrap();
            let dn_f16 =
                dequant_fp8_block_to_fp16(&dn_w_bytes, &dn_s_bytes, 32, 32 / tp, 32, 1).unwrap();
            // Verify numerical dequant matches original column shard: cols [0..16) have w=1.0, cols [16..32) have w=2.0.
            let expected_w = if rank * (32 / tp) < 16 { 1.0 } else { 2.0 };
            for r in 0..32 {
                let off = (r * (32 / tp)) * 2;
                let got = f16_to_f32(u16::from_le_bytes([dn_f16[off], dn_f16[off + 1]]));
                let exp = expected_w * ((r + 1) as f32 * 0.5);
                assert!(
                    (got - exp).abs() < 1e-3,
                    "tp={tp} rank={rank} row={r}: got {got} != {exp}"
                );
            }

            // 3. Gated FullAttn q_proj & q_gate_proj de-interleaved with exact per-channel scales!
            let q_s = read_f32s(
                &f.read_tensor_bytes("layers.1.self_attn.q_proj.weight_scale_inv")
                    .unwrap()
                    .unwrap(),
            );
            let g_s = read_f32s(
                &f.read_tensor_bytes("layers.1.self_attn.q_gate_proj.weight_scale_inv")
                    .unwrap()
                    .unwrap(),
            );
            assert_eq!(q_s.len(), 32 / tp);
            assert_eq!(g_s.len(), 32 / tp);
            let head0 = rank * (4 / tp);
            assert_eq!(q_s[0], (head0 * 16 + 1) as f32);
            assert_eq!(g_s[0], 100.0 + (head0 * 16 + 8) as f32);

            // 4. 1D [16] k_proj.weight_scale with KV replication at tp=4 (num_kv_heads=2 < tp=4)!
            let k_s_meta = f
                .tensor("layers.1.self_attn.k_proj.weight_scale_inv")
                .unwrap();
            let expected_k_rows = if tp <= 2 { 16 / tp } else { 8 };
            assert_eq!(k_s_meta.shape, vec![expected_k_rows as i64, 1]);
            let k_s = read_f32s(
                &f.read_tensor_bytes("layers.1.self_attn.k_proj.weight_scale_inv")
                    .unwrap()
                    .unwrap(),
            );
            let kv_rank = if tp <= 2 { rank } else { rank / (tp / 2) };
            assert_eq!(k_s[0], (kv_rank * expected_k_rows + 1) as f32 * 0.125);

            // 5. Row-parallel o_proj & MTP FP8 projections stay native FP8!
            assert_eq!(
                f.tensor("layers.1.self_attn.o_proj.weight")
                    .unwrap()
                    .dtype
                    .as_str(),
                "fp8_e4m3"
            );
            assert_eq!(
                f.tensor("layers.1.self_attn.o_proj.weight_scale_inv")
                    .unwrap()
                    .shape,
                vec![32, 1]
            );
            assert_eq!(f.tensor("mtp.fc.weight").unwrap().dtype.as_str(), "fp16");
            assert_eq!(
                f.tensor("mtp.layers.0.self_attn.q_proj.weight")
                    .unwrap()
                    .dtype
                    .as_str(),
                "fp8_e4m3"
            );
            assert_eq!(
                f.tensor("mtp.layers.0.self_attn.o_proj.weight_scale_inv")
                    .unwrap()
                    .shape,
                vec![32, 1]
            );
            assert_eq!(
                f.tensor("mtp.layers.0.mlp.gate_up_proj.weight_scale_inv")
                    .unwrap()
                    .shape,
                vec![(64 / tp) as i64, 1]
            );
            assert_eq!(
                f.tensor("mtp.layers.0.mlp.down_proj.weight_scale_inv")
                    .unwrap()
                    .shape,
                vec![32, 1]
            );
        }
    }
}

#[test]
fn rsi0059_missing_fp8_scale_reports_tensor_name_and_dtype() {
    let tmp = TempDir::new("rsi0059_err");
    let model_dir = tmp.0.join("Bad-FP8");
    fs::create_dir_all(&model_dir).unwrap();
    let cfg = json!({
        "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
        "hidden_size": 16, "intermediate_size": 16, "vocab_size": 8,
        "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2,
        "head_dim": 8, "tie_word_embeddings": true
    });
    fs::write(
        model_dir.join("config.json"),
        serde_json::to_vec(&cfg).unwrap(),
    )
    .unwrap();
    let st = [
        (
            "model.embed_tokens.weight",
            "BF16",
            vec![8, 16],
            bf16_bytes(&[1.0; 128]),
        ),
        (
            "model.norm.weight",
            "BF16",
            vec![16],
            bf16_bytes(&[1.0; 16]),
        ),
        (
            "model.layers.0.input_layernorm.weight",
            "BF16",
            vec![16],
            bf16_bytes(&[1.0; 16]),
        ),
        (
            "model.layers.0.post_attention_layernorm.weight",
            "BF16",
            vec![16],
            bf16_bytes(&[1.0; 16]),
        ),
        (
            "model.layers.0.self_attn.q_proj.weight",
            "F8_E4M3",
            vec![16, 16],
            vec![0x38; 256],
        ),
        (
            "model.layers.0.self_attn.k_proj.weight",
            "BF16",
            vec![16, 16],
            bf16_bytes(&[1.0; 256]),
        ),
        (
            "model.layers.0.self_attn.v_proj.weight",
            "BF16",
            vec![16, 16],
            bf16_bytes(&[1.0; 256]),
        ),
        (
            "model.layers.0.self_attn.o_proj.weight",
            "BF16",
            vec![16, 16],
            bf16_bytes(&[1.0; 256]),
        ),
        (
            "model.layers.0.mlp.gate_proj.weight",
            "BF16",
            vec![16, 16],
            bf16_bytes(&[1.0; 256]),
        ),
        (
            "model.layers.0.mlp.up_proj.weight",
            "BF16",
            vec![16, 16],
            bf16_bytes(&[1.0; 256]),
        ),
        (
            "model.layers.0.mlp.down_proj.weight",
            "BF16",
            vec![16, 16],
            bf16_bytes(&[1.0; 256]),
        ),
    ];
    write_st(&model_dir.join("model.safetensors"), &st);

    let err = pack_hf_safetensors_to_onecw(&model_dir, &tmp.0.join("out"), 2, 1, false, true)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("model.layers.0.self_attn.q_proj.weight") && err.contains("Fp8E4m3"),
        "expected tensor name + dtype in error, got: {err}"
    );
}
