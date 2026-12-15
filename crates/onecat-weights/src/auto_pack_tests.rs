// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Unit tests for HF Safetensors auto-packing (`Qwen3.5/3.8 NVFP4 + MTP`,
// standard Llama/Qwen3 BF16 dense GQA) and transparent `.1cw` cache resolution.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Value, json};

use super::*;
use crate::format::ONECW_FLAG_REPLICATED_OMITTED;
use crate::gguf_dequant::f16_to_f32;
use crate::onecw_writer::OnecwFile;

struct TempDirGuard(PathBuf);
impl TempDirGuard {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("onecat_apack_{tag}_{}_{n}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}
impl Drop for TempDirGuard {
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

fn write_safetensors(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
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

#[allow(clippy::too_many_arguments)]
fn push_nvfp4_ct(
    out: &mut Vec<(&'static str, &'static str, Vec<usize>, Vec<u8>)>,
    packed_k: &'static str,
    scale_k: &'static str,
    wgs_k: &'static str,
    n: usize,
    k: usize,
    fill_code: u8,
    fill_scale: u8,
    wgs: f32,
) {
    out.push((packed_k, "U8", vec![n, k / 2], vec![fill_code; n * (k / 2)]));
    out.push((
        scale_k,
        "F8_E4M3",
        vec![n, k / 16],
        vec![fill_scale; n * (k / 16)],
    ));
    out.push((wgs_k, "F32", vec![1], f32_bytes(&[wgs])));
}

#[test]
fn synthetic_qwen35_nvfp4_with_gdn_fullattn_mtp_packs_bit_exact_tp2() {
    let tmp = TempDirGuard::new("qwen35_nvfp4");
    let model_dir = tmp.0.join("Qwen3.8-Mini-NVFP4");
    let cache_dir = tmp.0.join("cache");
    fs::create_dir_all(&model_dir).unwrap();

    // H=32, 2 layers (L0 linear_attn, L1 full_attn), 2 heads, 2 kv_heads, head_dim=16,
    // GDN: k_heads=2, v_heads=4, kd=8, vd=8 -> key_dim=16, val_dim=32, qkv_dim=64, inter=32, vocab=8.
    let cfg = json!({
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "text_config": {
            "hidden_size": 32, "intermediate_size": 32, "vocab_size": 8,
            "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 2,
            "head_dim": 16, "attn_output_gate": true, "tie_word_embeddings": false,
            "linear_num_key_heads": 2, "linear_num_value_heads": 4,
            "linear_key_head_dim": 8, "linear_value_head_dim": 8,
            "layer_types": ["linear_attention", "full_attention"]
        }
    });
    fs::write(
        model_dir.join("config.json"),
        serde_json::to_vec(&cfg).unwrap(),
    )
    .unwrap();
    fs::write(model_dir.join("tokenizer.json"), br#"{"version":"1.0"}"#).unwrap();

    let mut t: Vec<(&'static str, &'static str, Vec<usize>, Vec<u8>)> = vec![
        // Include an unrelated I64 vision buffer to verify non-LM tensors never break parsing.
        ("model.visual.pos_ids", "I64", vec![4], vec![0u8; 32]),
        (
            "model.language_model.embed_tokens.weight",
            "BF16",
            vec![8, 32],
            bf16_bytes(&vec![1.5; 256]),
        ),
        (
            "lm_head.weight",
            "BF16",
            vec![8, 32],
            bf16_bytes(&(0..256).map(|i| (i / 32) as f32).collect::<Vec<_>>()),
        ),
        (
            "model.language_model.norm.weight",
            "BF16",
            vec![32],
            bf16_bytes(&[0.5; 32]),
        ),
        // L0 GDN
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
            vec![8],
            bf16_bytes(&[1.0; 8]),
        ),
        (
            "model.language_model.layers.0.linear_attn.conv1d.weight",
            "BF16",
            vec![64, 1, 4],
            bf16_bytes(&vec![0.25; 256]),
        ),
        (
            "model.language_model.layers.0.linear_attn.A_log",
            "BF16",
            vec![4],
            bf16_bytes(&[1.0, 2.0, 3.0, 4.0]),
        ),
        (
            "model.language_model.layers.0.linear_attn.dt_bias",
            "F32",
            vec![4],
            f32_bytes(&[0.1, 0.2, 0.3, 0.4]),
        ),
    ];
    push_nvfp4_ct(
        &mut t,
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight_packed",
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight_scale",
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight_global_scale",
        64,
        32,
        0x22,
        0x38,
        2.0,
    );
    push_nvfp4_ct(
        &mut t,
        "model.language_model.layers.0.linear_attn.in_proj_z.weight_packed",
        "model.language_model.layers.0.linear_attn.in_proj_z.weight_scale",
        "model.language_model.layers.0.linear_attn.in_proj_z.weight_global_scale",
        32,
        32,
        0x33,
        0x38,
        2.0,
    );
    // in_proj_b/a: 4 rows -> 2*nv_local=4 < 32 -> auto-dequantized to FP16 in_proj_ba!
    push_nvfp4_ct(
        &mut t,
        "model.language_model.layers.0.linear_attn.in_proj_b.weight_packed",
        "model.language_model.layers.0.linear_attn.in_proj_b.weight_scale",
        "model.language_model.layers.0.linear_attn.in_proj_b.weight_global_scale",
        4,
        32,
        0x22,
        0x38,
        2.0,
    );
    push_nvfp4_ct(
        &mut t,
        "model.language_model.layers.0.linear_attn.in_proj_a.weight_packed",
        "model.language_model.layers.0.linear_attn.in_proj_a.weight_scale",
        "model.language_model.layers.0.linear_attn.in_proj_a.weight_global_scale",
        4,
        32,
        0x44,
        0x38,
        2.0,
    );
    push_nvfp4_ct(
        &mut t,
        "model.language_model.layers.0.linear_attn.out_proj.weight_packed",
        "model.language_model.layers.0.linear_attn.out_proj.weight_scale",
        "model.language_model.layers.0.linear_attn.out_proj.weight_global_scale",
        32,
        32,
        0x55,
        0x38,
        4.0,
    );
    // L0 MLP with differing global scales (2.0 vs 4.0 -> rescales up scale by 0.5!)
    push_nvfp4_ct(
        &mut t,
        "model.language_model.layers.0.mlp.gate_proj.weight_packed",
        "model.language_model.layers.0.mlp.gate_proj.weight_scale",
        "model.language_model.layers.0.mlp.gate_proj.weight_global_scale",
        32,
        32,
        0x11,
        0x40,
        2.0,
    );
    push_nvfp4_ct(
        &mut t,
        "model.language_model.layers.0.mlp.up_proj.weight_packed",
        "model.language_model.layers.0.mlp.up_proj.weight_scale",
        "model.language_model.layers.0.mlp.up_proj.weight_global_scale",
        32,
        32,
        0x22,
        0x40,
        4.0,
    );
    push_nvfp4_ct(
        &mut t,
        "model.language_model.layers.0.mlp.down_proj.weight_packed",
        "model.language_model.layers.0.mlp.down_proj.weight_scale",
        "model.language_model.layers.0.mlp.down_proj.weight_global_scale",
        32,
        32,
        0x66,
        0x38,
        2.0,
    );

    // L1 Full Attention (ModelOpt weight_scale_2 on q/k/v with different scales -> q_qgate_proj + kv_proj!)
    t.push((
        "model.language_model.layers.1.input_layernorm.weight",
        "BF16",
        vec![32],
        bf16_bytes(&[1.0; 32]),
    ));
    t.push((
        "model.language_model.layers.1.post_attention_layernorm.weight",
        "BF16",
        vec![32],
        bf16_bytes(&[1.0; 32]),
    ));
    t.push((
        "model.language_model.layers.1.self_attn.q_norm.weight",
        "BF16",
        vec![16],
        bf16_bytes(&[1.0; 16]),
    ));
    t.push((
        "model.language_model.layers.1.self_attn.k_norm.weight",
        "BF16",
        vec![16],
        bf16_bytes(&[1.0; 16]),
    ));
    t.push((
        "model.language_model.layers.1.self_attn.q_proj.weight",
        "U8",
        vec![64, 16],
        (0..64u8).flat_map(|r| vec![r; 16]).collect(),
    ));
    t.push((
        "model.language_model.layers.1.self_attn.q_proj.weight_scale",
        "F8_E4M3",
        vec![64, 2],
        vec![0x38; 128],
    ));
    t.push((
        "model.language_model.layers.1.self_attn.q_proj.weight_scale_2",
        "F32",
        vec![1],
        f32_bytes(&[0.5]),
    ));
    t.push((
        "model.language_model.layers.1.self_attn.k_proj.weight",
        "U8",
        vec![32, 16],
        vec![0xAA; 512],
    ));
    t.push((
        "model.language_model.layers.1.self_attn.k_proj.weight_scale",
        "F8_E4M3",
        vec![32, 2],
        vec![0x38; 64],
    ));
    t.push((
        "model.language_model.layers.1.self_attn.k_proj.weight_scale_2",
        "F32",
        vec![1],
        f32_bytes(&[0.25]),
    ));
    t.push((
        "model.language_model.layers.1.self_attn.v_proj.weight",
        "U8",
        vec![32, 16],
        vec![0xBB; 512],
    ));
    t.push((
        "model.language_model.layers.1.self_attn.v_proj.weight_scale",
        "F8_E4M3",
        vec![32, 2],
        vec![0x38; 64],
    ));
    t.push((
        "model.language_model.layers.1.self_attn.v_proj.weight_scale_2",
        "F32",
        vec![1],
        f32_bytes(&[0.25]),
    ));
    push_nvfp4_ct(
        &mut t,
        "model.language_model.layers.1.self_attn.o_proj.weight_packed",
        "model.language_model.layers.1.self_attn.o_proj.weight_scale",
        "model.language_model.layers.1.self_attn.o_proj.weight_global_scale",
        32,
        32,
        0x77,
        0x38,
        2.0,
    );
    push_nvfp4_ct(
        &mut t,
        "model.language_model.layers.1.mlp.gate_proj.weight_packed",
        "model.language_model.layers.1.mlp.gate_proj.weight_scale",
        "model.language_model.layers.1.mlp.gate_proj.weight_global_scale",
        32,
        32,
        0x11,
        0x38,
        2.0,
    );
    push_nvfp4_ct(
        &mut t,
        "model.language_model.layers.1.mlp.up_proj.weight_packed",
        "model.language_model.layers.1.mlp.up_proj.weight_scale",
        "model.language_model.layers.1.mlp.up_proj.weight_global_scale",
        32,
        32,
        0x22,
        0x38,
        2.0,
    );
    push_nvfp4_ct(
        &mut t,
        "model.language_model.layers.1.mlp.down_proj.weight_packed",
        "model.language_model.layers.1.mlp.down_proj.weight_scale",
        "model.language_model.layers.1.mlp.down_proj.weight_global_scale",
        32,
        32,
        0x88,
        0x38,
        2.0,
    );

    // MTP layer 0 (BF16 dense)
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
        bf16_bytes(&vec![0.5; 2048]),
    ));
    t.push((
        "mtp.layers.0.self_attn.q_proj.weight",
        "BF16",
        vec![64, 32],
        bf16_bytes(&vec![0.5; 2048]),
    ));
    t.push((
        "mtp.layers.0.self_attn.k_proj.weight",
        "BF16",
        vec![32, 32],
        bf16_bytes(&vec![0.5; 1024]),
    ));
    t.push((
        "mtp.layers.0.self_attn.v_proj.weight",
        "BF16",
        vec![32, 32],
        bf16_bytes(&vec![0.5; 1024]),
    ));
    t.push((
        "mtp.layers.0.self_attn.o_proj.weight",
        "BF16",
        vec![32, 32],
        bf16_bytes(&vec![0.5; 1024]),
    ));
    t.push((
        "mtp.layers.0.mlp.gate_proj.weight",
        "BF16",
        vec![32, 32],
        bf16_bytes(&vec![0.5; 1024]),
    ));
    t.push((
        "mtp.layers.0.mlp.up_proj.weight",
        "BF16",
        vec![32, 32],
        bf16_bytes(&vec![0.5; 1024]),
    ));
    t.push((
        "mtp.layers.0.mlp.down_proj.weight",
        "BF16",
        vec![32, 32],
        bf16_bytes(&vec![0.5; 1024]),
    ));

    write_safetensors(&model_dir.join("model.safetensors"), &t);

    // Cold pack via transparent cache resolver, then warm hit returns identical directory.
    let pack_dir =
        resolve_or_prepare_pack_dir(&model_dir, None, Some(&cache_dir), 2, 1, 0).unwrap();
    let pack_dir_hit =
        resolve_or_prepare_pack_dir(&model_dir, None, Some(&cache_dir), 2, 1, 0).unwrap();
    assert_eq!(pack_dir, pack_dir_hit);
    assert!(pack_dir.join("config.json").is_file());
    assert!(pack_dir.join("tokenizer.json").is_file());

    // Direct .1cw passthrough and explicit pack_dir override both bypass re-packing.
    assert_eq!(
        resolve_or_prepare_pack_dir(&pack_dir, None, Some(&cache_dir), 2, 1, 0).unwrap(),
        pack_dir
    );
    let custom = tmp.0.join("explicit");
    assert_eq!(
        resolve_or_prepare_pack_dir(&model_dir, Some(&custom), Some(&cache_dir), 2, 1, 0).unwrap(),
        custom
    );

    let f0 = OnecwFile::open(&pack_dir.join("rank0.1cw")).unwrap();
    let f1 = OnecwFile::open(&pack_dir.join("rank1.1cw")).unwrap();
    assert_ne!(f0.header().flags & ONECW_FLAG_REPLICATED_OMITTED, 0);
    assert_eq!(f1.read_tensor_bytes("embed_tokens.weight").unwrap(), None);
    assert_eq!(f0.tensor("lm_head.weight").unwrap().shape, vec![4, 32]);
    assert_eq!(
        f0.tensor("layers.0.linear_attn.conv1d.weight")
            .unwrap()
            .shape,
        vec![32, 4]
    );
    assert_eq!(
        f0.tensor("layers.0.linear_attn.in_proj_qkvz.weight_packed")
            .unwrap()
            .shape,
        vec![48, 16]
    );
    assert_eq!(
        f0.tensor("layers.0.linear_attn.in_proj_qkvz.weight_packed")
            .unwrap()
            .global_scale,
        0.5
    );

    // in_proj_ba auto-dequantized to FP16 [4, 32] (b=0x22 -> 1.0*0.5=0.5, a=0x44 -> 2.0*0.5=1.0)
    let ba0 = f0
        .read_tensor_bytes("layers.0.linear_attn.in_proj_ba.weight")
        .unwrap()
        .unwrap();
    assert_eq!(
        f0.tensor("layers.0.linear_attn.in_proj_ba.weight")
            .unwrap()
            .shape,
        vec![4, 32]
    );
    assert_eq!(f16_to_f32(u16::from_le_bytes([ba0[0], ba0[1]])), 0.5);
    assert_eq!(
        f16_to_f32(u16::from_le_bytes([ba0[2 * 32 * 2], ba0[2 * 32 * 2 + 1]])),
        1.0
    );

    // L0 MLP gate_up rescaled: common_eff=0.5, gate scale=0x40 (2.0), up scale rescaled 2.0*0.5=1.0 (0x38)
    let gu_s = f0
        .read_tensor_bytes("layers.0.mlp.gate_up_proj.weight_scale")
        .unwrap()
        .unwrap();
    assert_eq!(gu_s[0], 0x40);
    assert_eq!(gu_s[16 * 2], 0x38);

    // L1 FullAttn de-interleaved ModelOpt q_qgate_proj (global_scale=0.5) + kv_proj (global_scale=0.25)
    let qq0 = f0
        .read_tensor_bytes("layers.1.self_attn.q_qgate_proj.weight_packed")
        .unwrap()
        .unwrap();
    assert_eq!(
        f0.tensor("layers.1.self_attn.q_qgate_proj.weight_packed")
            .unwrap()
            .global_scale,
        0.5
    );
    assert_eq!(qq0[0], 0); // head 0 q row 0
    assert_eq!(qq0[16 * 16], 16); // head 0 gate row 0
    assert_eq!(
        f0.tensor("layers.1.self_attn.kv_proj.weight_packed")
            .unwrap()
            .global_scale,
        0.25
    );

    // MTP row-parallel fc [32, 32] per rank
    assert_eq!(f1.tensor("mtp.fc.weight").unwrap().shape, vec![32, 32]);
    assert_eq!(
        f1.tensor("mtp.layers.0.self_attn.qkv_gate_proj.weight")
            .unwrap()
            .shape,
        vec![64, 32]
    );
}

#[test]
fn synthetic_standard_llama_qwen3_bf16_dense_gqa_with_kv_replication_tp2() {
    let tmp = TempDirGuard::new("llama_bf16");
    let model_dir = tmp.0.join("Qwen3-Mini-BF16");
    let out_dir = tmp.0.join("out");
    fs::create_dir_all(&model_dir).unwrap();

    // Standard flat config.json (no text_config, no layer_types, no attn_output_gate),
    // num_heads=4, num_kv_heads=1 (< tp=2 -> KV head replication!), tied embeddings.
    let cfg = json!({
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "hidden_size": 32, "intermediate_size": 64, "vocab_size": 16,
        "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 1,
        "head_dim": 8, "tie_word_embeddings": true
    });
    fs::write(
        model_dir.join("config.json"),
        serde_json::to_vec(&cfg).unwrap(),
    )
    .unwrap();

    let t: Vec<(&'static str, &'static str, Vec<usize>, Vec<u8>)> = vec![
        (
            "model.embed_tokens.weight",
            "BF16",
            vec![16, 32],
            bf16_bytes(&vec![1.0; 512]),
        ),
        (
            "model.norm.weight",
            "BF16",
            vec![32],
            bf16_bytes(&[1.0; 32]),
        ),
        (
            "model.layers.0.input_layernorm.weight",
            "BF16",
            vec![32],
            bf16_bytes(&[1.0; 32]),
        ),
        (
            "model.layers.0.post_attention_layernorm.weight",
            "BF16",
            vec![32],
            bf16_bytes(&[1.0; 32]),
        ),
        (
            "model.layers.0.self_attn.q_proj.weight",
            "BF16",
            vec![32, 32],
            bf16_bytes(&(0..1024).map(|i| (i / 32) as f32).collect::<Vec<_>>()),
        ),
        (
            "model.layers.0.self_attn.k_proj.weight",
            "BF16",
            vec![8, 32],
            bf16_bytes(&vec![2.0; 256]),
        ),
        (
            "model.layers.0.self_attn.v_proj.weight",
            "BF16",
            vec![8, 32],
            bf16_bytes(&vec![3.0; 256]),
        ),
        (
            "model.layers.0.self_attn.o_proj.weight",
            "BF16",
            vec![32, 32],
            bf16_bytes(&vec![0.5; 1024]),
        ),
        (
            "model.layers.0.mlp.gate_proj.weight",
            "BF16",
            vec![64, 32],
            bf16_bytes(&vec![1.0; 2048]),
        ),
        (
            "model.layers.0.mlp.up_proj.weight",
            "BF16",
            vec![64, 32],
            bf16_bytes(&vec![-1.0; 2048]),
        ),
        (
            "model.layers.0.mlp.down_proj.weight",
            "BF16",
            vec![32, 64],
            bf16_bytes(&vec![0.25; 2048]),
        ),
    ];
    write_safetensors(&model_dir.join("model.safetensors"), &t);

    let summary = pack_hf_safetensors_to_onecw(&model_dir, &out_dir, 2, 1, false, true).unwrap();
    assert_eq!(summary.model_arch, "Qwen3ForCausalLM");
    assert!(!summary.has_mtp);

    let f0 = OnecwFile::open(&out_dir.join("rank0.1cw")).unwrap();
    let f1 = OnecwFile::open(&out_dir.join("rank1.1cw")).unwrap();
    assert!(!f0.has_tensor("lm_head.weight")); // tied embeddings
    // Q_local=16, K_rep=8, V_rep=8 -> fused qkv_gate_proj = [32, 32] on both ranks!
    assert_eq!(
        f0.tensor("layers.0.self_attn.qkv_gate_proj.weight")
            .unwrap()
            .shape,
        vec![32, 32]
    );
    assert_eq!(
        f1.tensor("layers.0.self_attn.qkv_gate_proj.weight")
            .unwrap()
            .shape,
        vec![32, 32]
    );
    let qkv1 = f1
        .read_tensor_bytes("layers.0.self_attn.qkv_gate_proj.weight")
        .unwrap()
        .unwrap();
    // Rank 1 Q row 0 is global Q row 16 -> value 16.0; K row 0 -> 2.0; V row 0 -> 3.0.
    assert_eq!(f16_to_f32(u16::from_le_bytes([qkv1[0], qkv1[1]])), 16.0);
    assert_eq!(
        f16_to_f32(u16::from_le_bytes([
            qkv1[16 * 32 * 2],
            qkv1[16 * 32 * 2 + 1]
        ])),
        2.0
    );
    assert_eq!(
        f16_to_f32(u16::from_le_bytes([
            qkv1[24 * 32 * 2],
            qkv1[24 * 32 * 2 + 1]
        ])),
        3.0
    );
    assert_eq!(
        f0.tensor("layers.0.self_attn.o_proj.weight").unwrap().shape,
        vec![32, 16]
    );
    assert_eq!(
        f0.tensor("layers.0.mlp.gate_up_proj.weight").unwrap().shape,
        vec![64, 32]
    );
    assert_eq!(
        f1.tensor("layers.0.mlp.down_proj.weight").unwrap().shape,
        vec![32, 32]
    );
}

#[test]
fn auto_pack_dequantizes_fp8_lm_head_with_bf16_per_channel_scale_tp1_and_tp2() {
    let tmp = TempDirGuard::new("fp8_lmhead");
    let model_dir = tmp.0.join("hf_fp8_lmhead");
    fs::create_dir_all(&model_dir).unwrap();
    let cfg = json!({
        "architectures": ["Qwen3ForCausalLM"], "hidden_size": 32, "intermediate_size": 64,
        "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 8, "vocab_size": 8, "tie_word_embeddings": false
    });
    fs::write(model_dir.join("config.json"), cfg.to_string()).unwrap();

    // FP8 E4M3FN byte 0x38 == 1.0f32, 0x40 == 2.0f32; per-row BF16 scales [0.5, 1.0, ..., 4.0].
    let mut lm_fp8 = Vec::with_capacity(8 * 32);
    for row in 0..8usize {
        lm_fp8.extend(std::iter::repeat_n(
            if row < 4 { 0x38u8 } else { 0x40u8 },
            32,
        ));
    }
    let scales: Vec<f32> = (0..8).map(|r| 0.5 * (r as f32 + 1.0)).collect();
    let mut t: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = vec![
        (
            "model.embed_tokens.weight",
            "BF16",
            vec![8, 32],
            bf16_bytes(&[0.125; 256]),
        ),
        ("lm_head.weight", "F8_E4M3", vec![8, 32], lm_fp8),
        (
            "lm_head.weight_scale",
            "BF16",
            vec![8, 1],
            bf16_bytes(&scales),
        ),
    ];
    for name in [
        "model.norm.weight",
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.post_attention_layernorm.weight",
    ] {
        t.push((name, "BF16", vec![32], bf16_bytes(&[1.0; 32])));
    }
    for (name, r, c) in [
        ("model.layers.0.self_attn.q_proj.weight", 32, 32),
        ("model.layers.0.self_attn.k_proj.weight", 16, 32),
        ("model.layers.0.self_attn.v_proj.weight", 16, 32),
        ("model.layers.0.self_attn.o_proj.weight", 32, 32),
        ("model.layers.0.mlp.gate_proj.weight", 64, 32),
        ("model.layers.0.mlp.up_proj.weight", 64, 32),
        ("model.layers.0.mlp.down_proj.weight", 32, 64),
    ] {
        t.push((name, "BF16", vec![r, c], bf16_bytes(&vec![0.5; r * c])));
    }
    write_safetensors(&model_dir.join("model.safetensors"), &t);
    let read_f16 =
        |b: &[u8], row: usize| f16_to_f32(u16::from_le_bytes([b[row * 64], b[row * 64 + 1]]));

    let out_tp1 = tmp.0.join("out_tp1");
    pack_hf_safetensors_to_onecw(&model_dir, &out_tp1, 1, 1, false, true).unwrap();
    let f_tp1 = OnecwFile::open(&out_tp1.join("rank0.1cw")).unwrap();
    let lm1 = f_tp1.read_tensor_bytes("lm_head.weight").unwrap().unwrap();
    assert_eq!(f_tp1.tensor("lm_head.weight").unwrap().shape, vec![8, 32]);
    assert_eq!((read_f16(&lm1, 0), read_f16(&lm1, 4)), (0.5, 5.0));

    let out_tp2 = tmp.0.join("out_tp2");
    pack_hf_safetensors_to_onecw(&model_dir, &out_tp2, 2, 1, false, true).unwrap();
    let (f0, f1) = (
        OnecwFile::open(&out_tp2.join("rank0.1cw")).unwrap(),
        OnecwFile::open(&out_tp2.join("rank1.1cw")).unwrap(),
    );
    let (lm_r0, lm_r1) = (
        f0.read_tensor_bytes("lm_head.weight").unwrap().unwrap(),
        f1.read_tensor_bytes("lm_head.weight").unwrap().unwrap(),
    );
    assert_eq!(f0.tensor("lm_head.weight").unwrap().shape, vec![4, 32]);
    assert_eq!(f1.tensor("lm_head.weight").unwrap().shape, vec![4, 32]);
    assert_eq!(
        (
            read_f16(&lm_r0, 0),
            read_f16(&lm_r1, 0),
            read_f16(&lm_r1, 3)
        ),
        (0.5, 5.0, 8.0)
    );
}
