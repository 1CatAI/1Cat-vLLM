// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Comprehensive unit tests for pure-Rust Gemma 4 `.1cw` packing
// (Synthetic Dense E4B w/ YOCO + Double-Wide MLP + PLE + Unified Vision, Synthetic
// 26B-A4B MoE TP=2 w/ K=V + 3D stacked experts + per_expert_scale folding, and
// FP8 / W8A16 per-expert 2D quantized MoE TP=2).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Map, Value, json};

use crate::gguf_dequant::f32_to_f16;
use crate::onecw_writer::OnecwFile;
use crate::pack_gemma4::{Gemma4PackMeta, Gemma4PackOptions, pack_gemma4_to_onecw};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

pub(super) struct TempTestDir(PathBuf);

impl TempTestDir {
    pub(super) fn new(label: &str) -> Self {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "onecat_gemma4_pack_test_{label}_{}_{}",
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");
        Self(dir)
    }

    pub(super) fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempTestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub(super) struct StEntry {
    pub(super) name: String,
    pub(super) dtype: &'static str,
    pub(super) shape: Vec<usize>,
    pub(super) data: Vec<u8>,
}

pub(super) fn write_safetensors(path: &Path, entries: &[StEntry]) {
    let mut header = Map::new();
    let mut offset = 0usize;
    let mut payload = Vec::new();
    for e in entries {
        let end = offset + e.data.len();
        header.insert(
            e.name.clone(),
            json!({
                "dtype": e.dtype,
                "shape": e.shape,
                "data_offsets": [offset, end],
            }),
        );
        payload.extend_from_slice(&e.data);
        offset = end;
    }
    let hdr_bytes = serde_json::to_vec(&Value::Object(header)).expect("serialize st header");
    let mut out = Vec::with_capacity(8 + hdr_bytes.len() + payload.len());
    out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&hdr_bytes);
    out.extend_from_slice(&payload);
    fs::write(path, out).expect("write safetensors");
}

fn fp16_filled(elems: usize, val: f32) -> Vec<u8> {
    let h = f32_to_f16(val).to_le_bytes();
    let mut out = Vec::with_capacity(elems * 2);
    for _ in 0..elems {
        out.extend_from_slice(&h);
    }
    out
}

fn f32_vec_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub(super) fn push_f16(
    entries: &mut Vec<StEntry>,
    name: impl Into<String>,
    shape: Vec<usize>,
    val: f32,
) {
    let elems: usize = shape.iter().product();
    entries.push(StEntry {
        name: name.into(),
        dtype: "F16",
        shape,
        data: fp16_filled(elems, val),
    });
}

pub(super) fn push_f32(
    entries: &mut Vec<StEntry>,
    name: impl Into<String>,
    shape: Vec<usize>,
    vals: &[f32],
) {
    entries.push(StEntry {
        name: name.into(),
        dtype: "F32",
        shape,
        data: f32_vec_bytes(vals),
    });
}

#[test]
fn pack_synthetic_gemma4_e4b_dense_yoco_double_wide_ple_unified_tp2() {
    let tmp = TempTestDir::new("e4b_dense_tp2");
    let model_dir = tmp.path().join("hf_e4b");
    let out_dir = tmp.path().join("packed_tp2");
    fs::create_dir_all(&model_dir).expect("mkdir hf_e4b");

    let vocab = 64usize;
    let hidden = 32usize;
    let num_heads = 4usize;
    let num_kv = 2usize;
    let head_dim = 8usize;
    let global_head_dim = 16usize;
    let inter = 32usize;
    let ple_dim = 8usize;
    let num_layers = 4usize; // [sliding, sliding, full, sliding]; layer 3 is YOCO KV-shared + double-wide MLP

    let cfg = json!({
        "architectures": ["Gemma4ForConditionalGeneration"],
        "model_type": "gemma4",
        "text_config": {
            "model_type": "gemma4_text",
            "vocab_size": vocab,
            "hidden_size": hidden,
            "num_hidden_layers": num_layers,
            "num_attention_heads": num_heads,
            "num_key_value_heads": num_kv,
            "num_global_key_value_heads": num_kv,
            "head_dim": head_dim,
            "global_head_dim": global_head_dim,
            "intermediate_size": inter,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": true,
            "sliding_window": 128,
            "layer_types": ["sliding_attention", "sliding_attention", "full_attention", "sliding_attention"],
            "num_kv_shared_layers": 1,
            "use_double_wide_mlp": true,
            "hidden_size_per_layer_input": ple_dim,
            "vocab_size_per_layer_input": vocab,
            "final_logit_softcapping": 30.0,
            "use_bidirectional_attention": "vision",
            "rope_parameters": {
                "sliding_attention": { "rope_theta": 10000.0, "partial_rotary_factor": 1.0 },
                "full_attention": { "rope_theta": 1000000.0, "partial_rotary_factor": 0.25 }
            }
        }
    });
    fs::write(
        model_dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg).expect("cfg json"),
    )
    .expect("write config.json");

    let p = "model.language_model";
    let mut tensors = Vec::new();
    push_f16(
        &mut tensors,
        format!("{p}.embed_tokens.weight"),
        vec![vocab, hidden],
        0.25,
    );
    push_f16(&mut tensors, format!("{p}.norm.weight"), vec![hidden], 1.0);
    // PLE global tables
    push_f16(
        &mut tensors,
        format!("{p}.embed_tokens_per_layer.weight"),
        vec![vocab, num_layers * ple_dim],
        0.5,
    );
    push_f16(
        &mut tensors,
        format!("{p}.per_layer_model_projection.weight"),
        vec![num_layers * ple_dim, hidden],
        0.125,
    );
    push_f16(
        &mut tensors,
        format!("{p}.per_layer_projection_norm.weight"),
        vec![ple_dim],
        1.0,
    );

    for i in 0..num_layers {
        let lp = format!("{p}.layers.{i}");
        let is_full = i == 2;
        let is_shared = i == 3;
        let hd = if is_full { global_head_dim } else { head_dim };
        let layer_inter = if is_shared { inter * 2 } else { inter };

        for suf in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
        ] {
            push_f16(&mut tensors, format!("{lp}.{suf}"), vec![hidden], 1.0);
        }
        push_f16(
            &mut tensors,
            format!("{lp}.self_attn.q_norm.weight"),
            vec![hd],
            1.0,
        );
        push_f16(
            &mut tensors,
            format!("{lp}.self_attn.q_proj.weight"),
            vec![num_heads * hd, hidden],
            0.1,
        );
        if !is_shared {
            push_f16(
                &mut tensors,
                format!("{lp}.self_attn.k_norm.weight"),
                vec![hd],
                1.0,
            );
            push_f16(
                &mut tensors,
                format!("{lp}.self_attn.k_proj.weight"),
                vec![num_kv * hd, hidden],
                0.1,
            );
            push_f16(
                &mut tensors,
                format!("{lp}.self_attn.v_proj.weight"),
                vec![num_kv * hd, hidden],
                0.1,
            );
        }
        push_f16(
            &mut tensors,
            format!("{lp}.self_attn.o_proj.weight"),
            vec![hidden, num_heads * hd],
            0.1,
        );
        push_f16(
            &mut tensors,
            format!("{lp}.mlp.gate_proj.weight"),
            vec![layer_inter, hidden],
            0.2,
        );
        push_f16(
            &mut tensors,
            format!("{lp}.mlp.up_proj.weight"),
            vec![layer_inter, hidden],
            0.3,
        );
        push_f16(
            &mut tensors,
            format!("{lp}.mlp.down_proj.weight"),
            vec![hidden, layer_inter],
            0.1,
        );
        push_f32(
            &mut tensors,
            format!("{lp}.layer_scalar"),
            vec![1],
            &[0.5 + i as f32 * 0.25],
        );

        // PLE per-layer weights
        push_f16(
            &mut tensors,
            format!("{lp}.per_layer_input_gate.weight"),
            vec![ple_dim, hidden],
            0.1,
        );
        push_f16(
            &mut tensors,
            format!("{lp}.per_layer_projection.weight"),
            vec![hidden, ple_dim],
            0.1,
        );
        push_f16(
            &mut tensors,
            format!("{lp}.post_per_layer_input_norm.weight"),
            vec![hidden],
            1.0,
        );
    }

    // Unified vision embedder + embed_vision projection (+ vestigial key that MUST be ignored)
    push_f16(
        &mut tensors,
        "model.vision_embedder.patch_ln1.weight",
        vec![12],
        1.0,
    );
    push_f16(
        &mut tensors,
        "model.vision_embedder.patch_dense.weight",
        vec![16, 12],
        0.1,
    );
    push_f16(
        &mut tensors,
        "model.vision_embedder.patch_ln2.weight",
        vec![16],
        1.0,
    );
    push_f16(
        &mut tensors,
        "model.vision_embedder.pos_embedding",
        vec![8, 2, 16],
        0.05,
    );
    push_f16(
        &mut tensors,
        "model.vision_embedder.pos_norm.weight",
        vec![16],
        1.0,
    );
    push_f16(
        &mut tensors,
        "model.embed_vision.embedding_projection.weight",
        vec![hidden, 16],
        0.2,
    );
    push_f16(
        &mut tensors,
        "model.embed_vision.embedding.weight",
        vec![16, 16],
        0.0,
    ); // vestigial

    write_safetensors(&model_dir.join("model.safetensors"), &tensors);

    let opts = Gemma4PackOptions {
        tp_size: 2,
        dedup_replicated: true,
        prepack_qpn2: true,
        fold_per_expert_scale: true,
    };
    let summary = pack_gemma4_to_onecw(&model_dir, &out_dir, &opts).expect("pack E4B TP=2");
    assert_eq!(summary.tp_size, 2);

    let r0 = OnecwFile::open(&out_dir.join("rank0.1cw")).expect("open rank0");
    let r1 = OnecwFile::open(&out_dir.join("rank1.1cw")).expect("open rank1");

    // 1. Metadata round-trip from embedded replicated `gemma4.meta_json`
    let meta_bytes = r0
        .read_tensor_bytes("gemma4.meta_json")
        .expect("read meta")
        .expect("rank0 owns replicated meta");
    assert!(
        r1.read_tensor_bytes("gemma4.meta_json")
            .expect("read r1 meta")
            .is_none(),
        "rank1 must deduplicate replicated prefix"
    );
    let meta: Gemma4PackMeta = serde_json::from_slice(&meta_bytes).expect("parse meta_json");
    assert_eq!(meta.num_kv_shared_layers, 1);
    assert!(meta.use_double_wide_mlp);
    assert_eq!(meta.global_head_dim, global_head_dim);
    assert_eq!(meta.hidden_size_per_layer_input, ple_dim);
    assert!(meta.has_unified_vision);
    assert_eq!(meta.partial_rotary_factor_full, 0.25);

    // 2. Heterogeneous attention & YOCO KV-shared layer checks
    assert_eq!(
        r0.tensor("layers.0.self_attn.q_proj.weight")
            .expect("l0 q")
            .shape,
        vec![(num_heads / 2 * head_dim) as i64, hidden as i64]
    );
    assert_eq!(
        r0.tensor("layers.2.self_attn.q_proj.weight")
            .expect("l2 q")
            .shape,
        vec![(num_heads / 2 * global_head_dim) as i64, hidden as i64]
    );
    assert!(r0.has_tensor("layers.0.self_attn.k_proj.weight"));
    assert!(r0.has_tensor("layers.3.self_attn.q_proj.weight"));
    assert!(!r0.has_tensor("layers.3.self_attn.k_proj.weight"));
    assert!(!r0.has_tensor("layers.3.self_attn.v_proj.weight"));

    // 3. Double-wide MLP on YOCO shared layer 3 (inter*2 = 64 -> local 32 -> gate_up = 64)
    assert_eq!(
        r0.tensor("layers.0.mlp.gate_up_proj.weight")
            .expect("l0 gu")
            .shape,
        vec![inter as i64, hidden as i64]
    );
    assert_eq!(
        r0.tensor("layers.3.mlp.gate_up_proj.weight")
            .expect("l3 gu")
            .shape,
        vec![(inter * 2) as i64, hidden as i64]
    );
    assert_eq!(
        r0.tensor("layers.3.mlp.down_proj.weight")
            .expect("l3 dn")
            .shape,
        vec![hidden as i64, inter as i64]
    );

    // 4. `layer_scalar` exact FP32 value & PLE & Vision canonicalization (no vestigial key)
    let ls3 = r0
        .read_tensor_bytes("layers.3.layer_scalar")
        .expect("read ls3")
        .expect("ls3 bytes");
    let ls3_val = f32::from_le_bytes([ls3[0], ls3[1], ls3[2], ls3[3]]);
    assert!((ls3_val - 1.25).abs() < 1e-6);
    assert!(r0.has_tensor("embed_tokens_per_layer.weight"));
    assert!(r0.has_tensor("vision_embedder.patch_dense.weight"));
    assert!(r0.has_tensor("embed_vision.embedding_projection.weight"));
    assert!(!r0.has_tensor("embed_vision.embedding.weight"));
}
