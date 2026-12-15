// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Unit tests for standalone DFlash2 (Safetensors + GGUF) & DMTP packers.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Value, json};

use super::*;
use crate::gguf::f16_to_f32;
use crate::onecw_writer::OnecwFile;

pub(super) struct TmpGuard(pub(super) PathBuf);
impl TmpGuard {
    pub(super) fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "onecat_df2_{tag}_{}_{}",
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

pub(super) fn bf16(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

pub(super) fn decode_f16(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
        .collect()
}

pub(super) fn decode_i32(bytes: &[u8]) -> Vec<i32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes(*c))
        .collect()
}

pub(super) fn write_st(path: &Path, items: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
    let mut hdr = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, dt, sh, b) in items {
        let s = payload.len();
        payload.extend_from_slice(b);
        hdr.insert(
            (*name).into(),
            json!({"dtype": dt, "shape": sh, "data_offsets": [s, payload.len()]}),
        );
    }
    let hb = serde_json::to_vec(&Value::Object(hdr)).unwrap();
    let mut f = File::create(path).unwrap();
    f.write_all(&(hb.len() as u64).to_le_bytes()).unwrap();
    f.write_all(&hb).unwrap();
    f.write_all(&payload).unwrap();
}

#[test]
fn safetensors_dflash2_tp2_pack_and_meta_roundtrip() {
    let tmp = TmpGuard::new("st_tp2");
    let dfdir = tmp.0.join("qwen38_dflash2");
    let odir = tmp.0.join("out");
    fs::create_dir_all(&dfdir).unwrap();

    let cfg = json!({
        "architectures": ["DFlash2DraftModel"],
        "num_hidden_layers": 2,
        "hidden_size": 32,
        "intermediate_size": 16,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "block_size": 8,
        "conv_kernel_size": 2,
        "conv_group_size": 8,
        "sliding_window": 2048,
        "is_causal": false,
        "rope_parameters": { "rope_theta": 10_000_000.0 },
        "dflash_config": {
            "target_layer_ids": [5, 19, 33, 47, 61],
            "mask_token_id": 248070
        }
    });
    fs::write(dfdir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();

    // Use `model.` prefix + distinct values per row/col to verify TP2 slicing exactness.
    let mut owned: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = vec![
        (
            "model.fc.weight".into(),
            "BF16",
            vec![32, 160],
            bf16(&vec![0.25; 32 * 160]),
        ),
        (
            "model.hidden_norm.weight".into(),
            "BF16",
            vec![32],
            bf16(&[1.0; 32]),
        ),
        (
            "model.norm.weight".into(),
            "BF16",
            vec![32],
            bf16(&[1.5; 32]),
        ),
        (
            "model.candidate_selector.hidden_projection.weight".into(),
            "BF16",
            vec![8, 32],
            bf16(&vec![0.5; 256]),
        ),
        (
            "model.candidate_selector.predecessor_codebook".into(),
            "BF16",
            vec![16, 8],
            bf16(&vec![1.0; 128]),
        ),
        (
            "model.candidate_selector.successor_codebook".into(),
            "BF16",
            vec![16, 8],
            bf16(&vec![2.0; 128]),
        ),
    ];
    for d in 0..2 {
        let p = format!("model.layers.{d}");
        let mut q = vec![0.0f32; 32 * 32];
        for r in 0..32 {
            for c in 0..32 {
                q[r * 32 + c] = if r < 16 { 1.0 } else { 2.0 };
            }
        }
        let mut o = vec![0.0f32; 32 * 32];
        for r in 0..32 {
            for c in 0..32 {
                o[r * 32 + c] = if c < 16 { 3.0 } else { 4.0 };
            }
        }
        let mut g = vec![0.0f32; 16 * 32];
        let mut u = vec![0.0f32; 16 * 32];
        for r in 0..16 {
            for c in 0..32 {
                g[r * 32 + c] = if r < 8 { 5.0 } else { 6.0 };
                u[r * 32 + c] = if r < 8 { 7.0 } else { 8.0 };
            }
        }
        owned.extend([
            (
                format!("{p}.input_layernorm.weight"),
                "BF16",
                vec![32],
                bf16(&[1.0; 32]),
            ),
            (
                format!("{p}.post_attention_layernorm.weight"),
                "BF16",
                vec![32],
                bf16(&[1.0; 32]),
            ),
            (
                format!("{p}.self_attn.q_norm.weight"),
                "BF16",
                vec![8],
                bf16(&[1.0; 8]),
            ),
            (
                format!("{p}.self_attn.k_norm.weight"),
                "BF16",
                vec![8],
                bf16(&[1.0; 8]),
            ),
            (
                format!("{p}.attention_conv.base_kernel"),
                "BF16",
                vec![2, 2, 32],
                bf16(&[0.5; 128]),
            ),
            (
                format!("{p}.attention_conv.kernel_projection.weight"),
                "BF16",
                vec![16, 32],
                bf16(&vec![0.25; 512]),
            ),
            (
                format!("{p}.mlp_conv.base_kernel"),
                "BF16",
                vec![2, 2, 32],
                bf16(&[0.5; 128]),
            ),
            (
                format!("{p}.mlp_conv.kernel_projection.weight"),
                "BF16",
                vec![16, 32],
                bf16(&vec![0.25; 512]),
            ),
            (
                format!("{p}.self_attn.q_proj.weight"),
                "BF16",
                vec![32, 32],
                bf16(&q),
            ),
            (
                format!("{p}.self_attn.k_proj.weight"),
                "BF16",
                vec![16, 32],
                bf16(&vec![1.5; 512]),
            ),
            (
                format!("{p}.self_attn.v_proj.weight"),
                "BF16",
                vec![16, 32],
                bf16(&vec![2.5; 512]),
            ),
            (
                format!("{p}.self_attn.o_proj.weight"),
                "BF16",
                vec![32, 32],
                bf16(&o),
            ),
            (
                format!("{p}.mlp.gate_proj.weight"),
                "BF16",
                vec![16, 32],
                bf16(&g),
            ),
            (
                format!("{p}.mlp.up_proj.weight"),
                "BF16",
                vec![16, 32],
                bf16(&u),
            ),
            (
                format!("{p}.mlp.down_proj.weight"),
                "BF16",
                vec![32, 16],
                bf16(&vec![0.5; 512]),
            ),
        ]);
    }
    let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = owned
        .iter()
        .map(|(k, d, s, b)| (k.as_str(), *d, s.clone(), b.clone()))
        .collect();
    write_st(&dfdir.join("model.safetensors"), &refs);

    assert_eq!(
        detect_dflash2_source(&dfdir).unwrap(),
        Some(DFlash2SourceKind::Safetensors)
    );
    let mut writers = vec![
        OnecwWriter::create(odir.join("r0.1cw"), 0, 2, 2, 1, "dflash2", true, false).unwrap(),
        OnecwWriter::create(odir.join("r1.1cw"), 1, 2, 2, 1, "dflash2", true, false).unwrap(),
    ];
    let spec = pack_dflash2_sidecar(&dfdir, &mut writers, 2).unwrap();
    for w in writers {
        w.finish().unwrap();
    }
    assert_eq!(spec.target_layer_ids, vec![5, 19, 33, 47, 61]);
    assert!(!spec.is_causal);
    assert_eq!(spec.rope_theta, Some(10_000_000.0));

    let f0 = OnecwFile::open(&odir.join("r0.1cw")).unwrap();
    let f1 = OnecwFile::open(&odir.join("r1.1cw")).unwrap();
    for key in ["dflash2.meta", "dflash2.config_meta"] {
        assert_eq!(f0.tensor(key).unwrap().shape, vec![DFLASH2_META_LEN as i64]);
        let vals = decode_i32(&f0.read_tensor_bytes(key).unwrap().unwrap());
        assert_eq!(
            vals[..17],
            [
                2, 32, 16, 4, 2, 8, 8, 248070, 2, 8, 2048, 5, 5, 19, 33, 47, 61
            ]
        );
        assert_eq!(vals[20], 0); // is_causal == false
        assert_eq!(f32::from_bits(vals[21] as u32), 10_000_000.0f32);
        assert!(f1.read_tensor_bytes(key).unwrap().is_none());
    }
    // Verify sharded payloads on rank 0 vs rank 1.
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
    assert!(q0.iter().all(|&v| v == 1.0) && q1.iter().all(|&v| v == 2.0));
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
    assert!(o0.iter().all(|&v| v == 3.0) && o1.iter().all(|&v| v == 4.0));
    let gu0 = decode_f16(
        &f0.read_tensor_bytes("dflash2.layers.0.mlp.gate_up_proj.weight")
            .unwrap()
            .unwrap(),
    );
    let gu1 = decode_f16(
        &f1.read_tensor_bytes("dflash2.layers.0.mlp.gate_up_proj.weight")
            .unwrap()
            .unwrap(),
    );
    assert_eq!(
        f0.tensor("dflash2.layers.0.mlp.gate_up_proj.weight")
            .unwrap()
            .shape,
        vec![16, 32]
    );
    assert!(gu0[..256].iter().all(|&v| v == 5.0) && gu0[256..].iter().all(|&v| v == 7.0));
    assert!(gu1[..256].iter().all(|&v| v == 6.0) && gu1[256..].iter().all(|&v| v == 8.0));
    assert_eq!(
        f1.tensor("dflash2.candidate_selector.predecessor_codebook")
            .unwrap()
            .shape,
        vec![8, 8]
    );
    // Sliding-attention layer_types fallback -> is_causal = true.
    let swa_cfg = json!({
        "num_hidden_layers": 1, "hidden_size": 32, "intermediate_size": 16,
        "num_attention_heads": 4, "layer_types": ["sliding_attention"],
        "dflash_config": { "target_layer_ids": [0, 1] }
    });
    assert!(
        DFlash2Spec::from_safetensors_config(&swa_cfg)
            .unwrap()
            .is_causal
    );
}

#[test]
fn two_phase_dflash2_packs_cleanly_with_streaming_writers() {
    let tmp = TmpGuard::new("df2_2phase");
    let dfdir = tmp.0.join("df2");
    let odir = tmp.0.join("out");
    fs::create_dir_all(&dfdir).unwrap();
    let cfg = json!({
        "num_hidden_layers": 1, "hidden_size": 16, "intermediate_size": 16,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8,
        "dflash_config": { "target_layer_ids": [0, 1] }
    });
    fs::write(dfdir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    write_st(
        &dfdir.join("model.safetensors"),
        &[
            ("fc.weight", "BF16", vec![16, 32], bf16(&vec![0.5; 512])),
            ("hidden_norm.weight", "BF16", vec![16], bf16(&[1.0; 16])),
            ("norm.weight", "BF16", vec![16], bf16(&[1.0; 16])),
            (
                "layers.0.input_layernorm.weight",
                "BF16",
                vec![16],
                bf16(&[1.0; 16]),
            ),
            (
                "layers.0.post_attention_layernorm.weight",
                "BF16",
                vec![16],
                bf16(&[1.0; 16]),
            ),
            (
                "layers.0.self_attn.q_norm.weight",
                "BF16",
                vec![8],
                bf16(&[1.0; 8]),
            ),
            (
                "layers.0.self_attn.k_norm.weight",
                "BF16",
                vec![8],
                bf16(&[1.0; 8]),
            ),
            (
                "layers.0.attention_conv.base_kernel",
                "BF16",
                vec![2, 2, 16],
                bf16(&[0.5; 64]),
            ),
            (
                "layers.0.attention_conv.kernel_projection.weight",
                "BF16",
                vec![4, 16],
                bf16(&[0.25; 64]),
            ),
            (
                "layers.0.mlp_conv.base_kernel",
                "BF16",
                vec![2, 2, 16],
                bf16(&[0.5; 64]),
            ),
            (
                "layers.0.mlp_conv.kernel_projection.weight",
                "BF16",
                vec![4, 16],
                bf16(&[0.25; 64]),
            ),
            (
                "layers.0.self_attn.q_proj.weight",
                "BF16",
                vec![16, 16],
                bf16(&vec![1.0; 256]),
            ),
            (
                "layers.0.self_attn.k_proj.weight",
                "BF16",
                vec![8, 16],
                bf16(&vec![1.0; 128]),
            ),
            (
                "layers.0.self_attn.v_proj.weight",
                "BF16",
                vec![8, 16],
                bf16(&vec![1.0; 128]),
            ),
            (
                "layers.0.self_attn.o_proj.weight",
                "BF16",
                vec![16, 16],
                bf16(&vec![0.5; 256]),
            ),
            (
                "layers.0.mlp.gate_proj.weight",
                "BF16",
                vec![16, 16],
                bf16(&vec![1.0; 256]),
            ),
            (
                "layers.0.mlp.up_proj.weight",
                "BF16",
                vec![16, 16],
                bf16(&vec![1.0; 256]),
            ),
            (
                "layers.0.mlp.down_proj.weight",
                "BF16",
                vec![16, 16],
                bf16(&vec![0.5; 256]),
            ),
        ],
    );

    let mut writers = vec![
        StreamingOnecwWriter::create(odir.join("r0.1cw"), 0, 2, 2, 1, 0, None, None, "df2", true)
            .unwrap(),
        StreamingOnecwWriter::create(odir.join("r1.1cw"), 1, 2, 2, 1, 0, None, None, "df2", true)
            .unwrap(),
    ];
    pack_dflash2_replicated_phase(&dfdir, &mut writers, 2).unwrap();
    for w in &mut writers {
        w.finish_replicated_phase().unwrap();
    }
    pack_dflash2_sharded_phase(&dfdir, &mut writers, 2).unwrap();
    for w in writers {
        w.finish().unwrap();
    }
    let f1 = OnecwFile::open(&odir.join("r1.1cw")).unwrap();
    assert!(f1.read_tensor_bytes("dflash2.fc.weight").unwrap().is_none());
    assert_eq!(
        f1.tensor("dflash2.layers.0.self_attn.k_proj.weight")
            .unwrap()
            .shape,
        vec![8, 16]
    );
}
