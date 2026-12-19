// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Synthetic unit tests for DeepSeek-V4.1 PP-stage + DSpark5 `.1cw` packing.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Value, json};

use super::*;
use crate::onecw_writer::OnecwFile;

struct TmpGuard(PathBuf);
impl TmpGuard {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "onecat_v41_{tag}_{}_{}",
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

fn write_st(path: &Path, items: &[(String, &str, Vec<usize>, Vec<u8>)]) {
    let mut hdr = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, dt, sh, b) in items {
        let s = payload.len();
        payload.extend_from_slice(b);
        hdr.insert(
            name.clone(),
            json!({"dtype": dt, "shape": sh, "data_offsets": [s, payload.len()]}),
        );
    }
    let hb = serde_json::to_vec(&Value::Object(hdr)).unwrap();
    let mut f = File::create(path).unwrap();
    f.write_all(&(hb.len() as u64).to_le_bytes()).unwrap();
    f.write_all(&hb).unwrap();
    f.write_all(&payload).unwrap();
}

fn push_layer(items: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>, p: &str) {
    for s in [
        "attn_norm.weight",
        "ffn_norm.weight",
        "attn.q_norm.weight",
        "attn.kv_norm.weight",
    ] {
        items.push((format!("{p}.{s}"), "BF16", vec![32], bf16(&[1.0; 32])));
    }
    for hc in ["hc_attn", "hc_ffn"] {
        items.push((
            format!("{p}.{hc}_fn"),
            "BF16",
            vec![24, 32],
            bf16(&vec![0.5; 768]),
        ));
        items.push((format!("{p}.{hc}_base"), "F32", vec![24], f32b(&[1.0; 24])));
        items.push((format!("{p}.{hc}_scale"), "F32", vec![3], f32b(&[0.1; 3])));
    }
    for (name, r, c) in [
        ("attn.wq_a", 32, 32),
        ("attn.wkv", 32, 32),
        ("attn.wq_b", 64, 32),
        ("attn.wo_a", 64, 32),
        ("attn.wo_b", 32, 64),
    ] {
        items.push((
            format!("{p}.{name}.weight"),
            "F8_E4M3",
            vec![r, c],
            vec![0x38; r * c],
        ));
        items.push((
            format!("{p}.{name}.scale"),
            "F8_E8M0",
            vec![r / 16, c / 16],
            vec![127u8; (r / 16) * (c / 16)],
        ));
    }
    items.push((
        format!("{p}.attn.attn_sink"),
        "F32",
        vec![8],
        f32b(&[0.0; 8]),
    ));
    items.push((
        format!("{p}.ffn.gate.weight"),
        "BF16",
        vec![2, 32],
        bf16(&vec![1.0; 64]),
    ));
    items.push((
        format!("{p}.ffn.gate.bias"),
        "F32",
        vec![2],
        f32b(&[0.1, 0.2]),
    ));
    for (name, r, c) in [("w1", 64, 32), ("w3", 64, 32), ("w2", 32, 64)] {
        items.push((
            format!("{p}.ffn.shared_experts.{name}.weight"),
            "F8_E4M3",
            vec![r, c],
            vec![0x38; r * c],
        ));
        items.push((
            format!("{p}.ffn.shared_experts.{name}.scale"),
            "F8_E8M0",
            vec![r / 16, c / 16],
            vec![128u8; (r / 16) * (c / 16)],
        ));
    }
    // 2 MXFP4 experts: I_full=64, tp=2 -> inter_local=32, H=32 -> h_half=16, h_groups=1
    for e in 0..2 {
        let ep = format!("{p}.ffn.experts.{e}");
        items.push((
            format!("{ep}.w1.weight"),
            "U8",
            vec![64, 16],
            vec![0x22; 64 * 16],
        ));
        items.push((
            format!("{ep}.w1.scale"),
            "F8_E8M0",
            vec![64, 1],
            vec![127; 64],
        ));
        items.push((
            format!("{ep}.w3.weight"),
            "U8",
            vec![64, 16],
            vec![0x33; 64 * 16],
        ));
        items.push((
            format!("{ep}.w3.scale"),
            "F8_E8M0",
            vec![64, 1],
            vec![127; 64],
        ));
        items.push((
            format!("{ep}.w2.weight"),
            "U8",
            vec![32, 32],
            vec![0x44; 32 * 32],
        ));
        items.push((
            format!("{ep}.w2.scale"),
            "F8_E8M0",
            vec![32, 2],
            vec![127; 64],
        ));
    }
}

/// A one-layer DSpark5 draft (hidden 32, 2 MXFP4 experts, vocab 8) in its HF safetensors
/// layout; its experts split at TP 1 or 2.
pub(crate) fn write_mini_dspark(dsdir: &Path) {
    fs::create_dir_all(dsdir).unwrap();
    fs::write(
        dsdir.join("config.json"),
        serde_json::to_vec(&json!({"num_hidden_layers": 1, "dspark_n_routed_experts": 2})).unwrap(),
    )
    .unwrap();
    let mut d_items = vec![
        (
            "mtp.0.main_proj.weight".into(),
            "F8_E4M3",
            vec![32, 64],
            vec![0x38; 32 * 64],
        ),
        (
            "mtp.0.main_proj.scale".into(),
            "F8_E8M0",
            vec![2, 4],
            vec![127u8; 8],
        ),
        (
            "mtp.0.main_norm.weight".into(),
            "BF16",
            vec![32],
            bf16(&[1.0; 32]),
        ),
        (
            "mtp.0.norm.weight".into(),
            "BF16",
            vec![32],
            bf16(&[1.0; 32]),
        ),
        (
            "mtp.0.markov_head.embed.weight".into(),
            "BF16",
            vec![8, 16],
            bf16(&vec![0.5; 128]),
        ),
        (
            "mtp.0.markov_head.head.weight".into(),
            "BF16",
            vec![8, 16],
            bf16(&vec![0.25; 128]),
        ),
    ];
    push_layer(&mut d_items, "mtp.0");
    write_st(&dsdir.join("model.safetensors"), &d_items);
}

#[test]
fn pp_partition_defaults_and_custom_splits() {
    // 40-layer PP4 MUST default to [8, 12, 12, 8] to balance Stage 3's DSpark5 + LM head tail
    // and align KV/index boundaries at layers 8, 20, and 32.
    assert_eq!(
        resolve_pp_partition(40, 4, None).unwrap(),
        vec![8, 12, 12, 8]
    );
    assert_eq!(
        resolve_pp_partition(40, 4, Some("   ")).unwrap(),
        vec![8, 12, 12, 8]
    );
    let default_ranges: Vec<(usize, usize)> = (0..4)
        .map(|s| compute_stage_layer_range(40, 4, s, None).unwrap())
        .collect();
    assert_eq!(default_ranges, vec![(0, 8), (8, 20), (20, 32), (32, 40)]);

    // Explicit --layer-split overrides remain preserved.
    assert_eq!(
        resolve_pp_partition(40, 4, Some("10,10,10,10")).unwrap(),
        vec![10, 10, 10, 10]
    );
    assert_eq!(
        resolve_pp_partition(40, 4, Some("9,11,12,8")).unwrap(),
        vec![9, 11, 12, 8]
    );
    let override_ranges: Vec<(usize, usize)> = (0..4)
        .map(|s| compute_stage_layer_range(40, 4, s, Some("10,10,10,10")).unwrap())
        .collect();
    assert_eq!(override_ranges, vec![(0, 10), (10, 20), (20, 30), (30, 40)]);

    // Invalid overrides must fail closed.
    assert!(resolve_pp_partition(40, 4, Some("8,8,8,8")).is_err());
    assert!(resolve_pp_partition(40, 4, Some("10,10,20")).is_err());
    assert!(resolve_pp_partition(40, 4, Some("0,14,14,12")).is_err());
    assert!(compute_stage_layer_range(40, 4, 4, None).is_err());
}

#[test]
fn synthetic_dsv41_stage_and_dspark5_pack_tp2_pp2() {
    let tmp = TmpGuard::new("tp2_pp2");
    let mdir = tmp.0.join("dsv41_mini");
    let dsdir = tmp.0.join("dspark_mini");
    let st1_out = tmp.0.join("stage1");
    fs::create_dir_all(&mdir).unwrap();
    fs::create_dir_all(&dsdir).unwrap();

    fs::write(
        mdir.join("config.json"),
        serde_json::to_vec(&json!({
            "architectures": ["DeepseekV41ForCausalLM"],
            "num_hidden_layers": 2,
            "n_routed_experts": 2
        }))
        .unwrap(),
    )
    .unwrap();
    let mut items = vec![
        (
            "embed.weight".into(),
            "BF16",
            vec![8, 32],
            bf16(&vec![1.0; 256]),
        ),
        ("norm.weight".into(), "BF16", vec![32], bf16(&[1.0; 32])),
        (
            "head.weight".into(),
            "BF16",
            vec![8, 32],
            bf16(&vec![0.5; 256]),
        ),
    ];
    push_layer(&mut items, "layers.0");
    push_layer(&mut items, "layers.1");
    write_st(&mdir.join("model.safetensors"), &items);

    write_mini_dspark(&dsdir);

    let sum = pack_deepseek_v41_stage(
        &mdir,
        &st1_out,
        &Dsv41PackOptions {
            tp_size: 2,
            pp_size: 2,
            pp_stage: 1,
            layer_split: Some("1,1".into()),
            dspark_dir: Some(dsdir),
            dedup_replicated: true,
            shard_lm_head: true,
            checksum: true,
            skip_verify: false,
        },
    )
    .unwrap();
    assert!(sum.has_mtp);
    assert!(st1_out.join("stage_info.json").is_file());

    let f0 = OnecwFile::open(&st1_out.join("rank0.1cw")).unwrap();
    assert_eq!(f0.header().reserved, 1);
    assert!(!f0.has_tensor("embed_tokens.weight"));
    assert!(f0.has_tensor("norm.weight"));
    assert_eq!(f0.tensor("lm_head.weight").unwrap().shape, vec![4, 32]);
    assert_eq!(
        f0.tensor("layers.1.ffn.experts.w13.weight").unwrap().shape,
        vec![2, 64, 16]
    );
    assert_eq!(
        f0.tensor("layers.1.ffn.experts.w2.weight").unwrap().shape,
        vec![2, 32, 16]
    );
    let sc = f0
        .read_tensor_bytes("layers.1.ffn.shared_experts.gate_up_proj.weight_scale_inv")
        .unwrap()
        .unwrap();
    assert_eq!(f32::from_le_bytes(sc[..4].try_into().unwrap()), 2.0);

    let ds_f0 = OnecwFile::open(&tmp.0.join("dsv41_dspark/rank0.1cw")).unwrap();
    assert!(ds_f0.has_tensor("embed_tokens.weight"));
    assert_eq!(ds_f0.tensor("markov_head.weight").unwrap().dtype, "bf16");
    assert_eq!(
        ds_f0.tensor("markov_head.weight").unwrap().shape,
        vec![4, 16]
    );
}
