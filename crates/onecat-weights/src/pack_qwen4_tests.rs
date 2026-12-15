// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Synthetic unit tests for pure-Rust Qwen4-MoE + PLE + DFlash2 `.1cw` packing.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Value, json};

use super::*;
use crate::onecw_writer::OnecwFile;

pub(super) struct TmpGuard(pub(super) PathBuf);
impl TmpGuard {
    pub(super) fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "onecat_q4_{tag}_{}_{}",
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
pub(super) fn f32b(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn i64b(vals: &[i64]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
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
fn synthetic_qwen4_moe_ple_dflash2_packs_tp2() {
    let tmp = TmpGuard::new("tp2");
    let mdir = tmp.0.join("qwen4_mini");
    let dfdir = tmp.0.join("dflash2_mini");
    let odir = tmp.0.join("out");
    fs::create_dir_all(mdir.join("tokenizer-compat")).unwrap();
    fs::create_dir_all(&dfdir).unwrap();

    let cfg = json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {
            "hidden_size": 16, "vocab_size": 8, "num_hidden_layers": 2,
            "hc_count": 2, "hc_lowrank": 4, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 8, "linear_num_key_heads": 2, "linear_num_value_heads": 2,
            "linear_key_head_dim": 4, "linear_value_head_dim": 4,
            "num_experts": 2, "moe_intermediate_size": 16, "shared_expert_intermediate_size": 8,
            "layer_types": ["linear_attention", "full_attention"], "ple_layer_ids": [2], "eos_token_id": 248044
        }
    });
    fs::write(mdir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    fs::write(
        mdir.join("tokenizer-compat/tokenizer.json"),
        br#"{"ok":true}"#,
    )
    .unwrap();

    let mut t: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = vec![
        (
            "model.embed_tokens.weight",
            "BF16",
            vec![8, 16],
            bf16(&vec![1.0; 128]),
        ),
        ("lm_head.weight", "BF16", vec![8, 16], bf16(&vec![0.5; 128])),
        (
            "model.hyper_connection_mixer.hc_norm.weight",
            "BF16",
            vec![16],
            bf16(&[1.0; 16]),
        ),
        (
            "model.hyper_connection_mixer.input_mix_weight_down.weight",
            "BF16",
            vec![4, 32],
            bf16(&vec![0.5; 128]),
        ),
        (
            "model.hyper_connection_mixer.input_mix_weight_up.weight",
            "BF16",
            vec![32, 4],
            bf16(&vec![0.5; 128]),
        ),
    ];

    let mut owned: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    for i in 0..2 {
        for hc in ["attn_hyper_connection", "mlp_hyper_connection"] {
            owned.push((
                format!("model.layers.{i}.{hc}.hc_norm.weight"),
                "BF16",
                vec![16],
                bf16(&[1.0; 16]),
            ));
            owned.push((
                format!("model.layers.{i}.{hc}.input_mix_weight_down.weight"),
                "BF16",
                vec![4, 32],
                bf16(&vec![0.5; 128]),
            ));
            owned.push((
                format!("model.layers.{i}.{hc}.input_mix_weight_up.weight"),
                "BF16",
                vec![32, 4],
                bf16(&vec![0.5; 128]),
            ));
            owned.push((
                format!("model.layers.{i}.{hc}.block_inject_weight.weight"),
                "BF16",
                vec![32, 16],
                bf16(&vec![0.5; 512]),
            ));
        }
        owned.push((
            format!("model.layers.{i}.mlp.gate.weight"),
            "BF16",
            vec![2, 16],
            bf16(&[1.0; 32]),
        ));
        owned.push((
            format!("model.layers.{i}.mlp.shared_expert_gate.weight"),
            "BF16",
            vec![1, 16],
            bf16(&[1.0; 16]),
        ));
        owned.push((
            format!("model.layers.{i}.mlp.shared_expert.gate_proj.weight"),
            "BF16",
            vec![8, 16],
            bf16(&vec![1.0; 128]),
        ));
        owned.push((
            format!("model.layers.{i}.mlp.shared_expert.up_proj.weight"),
            "BF16",
            vec![8, 16],
            bf16(&vec![2.0; 128]),
        ));
        owned.push((
            format!("model.layers.{i}.mlp.shared_expert.down_proj.weight"),
            "BF16",
            vec![16, 8],
            bf16(&vec![0.5; 128]),
        ));
        for e in 0..2 {
            owned.push((
                format!("model.layers.{i}.mlp.experts.{e}.gate_proj.weight"),
                "F8_E4M3",
                vec![16, 16],
                vec![0x38; 256],
            ));
            owned.push((
                format!("model.layers.{i}.mlp.experts.{e}.gate_proj.weight_scale_inv"),
                "F32",
                vec![2, 2],
                f32b(&[1.0; 4]),
            ));
            owned.push((
                format!("model.layers.{i}.mlp.experts.{e}.up_proj.weight"),
                "F8_E4M3",
                vec![16, 16],
                vec![0x40; 256],
            ));
            owned.push((
                format!("model.layers.{i}.mlp.experts.{e}.up_proj.weight_scale_inv"),
                "F32",
                vec![2, 2],
                f32b(&[2.0; 4]),
            ));
            owned.push((
                format!("model.layers.{i}.mlp.experts.{e}.down_proj.weight"),
                "F8_E4M3",
                vec![16, 16],
                vec![0x38; 256],
            ));
            owned.push((
                format!("model.layers.{i}.mlp.experts.{e}.down_proj.weight_scale_inv"),
                "F32",
                vec![2, 2],
                f32b(&[0.5; 4]),
            ));
        }
    }
    t.push((
        "model.layers.0.linear_attn.norm.weight",
        "BF16",
        vec![4],
        bf16(&[1.0; 4]),
    ));
    t.push((
        "model.layers.0.linear_attn.in_proj_qkv.weight",
        "BF16",
        vec![24, 16],
        bf16(&vec![1.0; 384]),
    ));
    t.push((
        "model.layers.0.linear_attn.conv1d.weight",
        "BF16",
        vec![24, 1, 4],
        bf16(&vec![0.5; 96]),
    ));
    t.push((
        "model.layers.0.linear_attn.in_proj_z.weight",
        "BF16",
        vec![8, 16],
        bf16(&vec![1.0; 128]),
    ));
    t.push((
        "model.layers.0.linear_attn.in_proj_a.weight",
        "BF16",
        vec![2, 16],
        bf16(&[1.0; 32]),
    ));
    t.push((
        "model.layers.0.linear_attn.in_proj_b.weight",
        "BF16",
        vec![2, 16],
        bf16(&[1.0; 32]),
    ));
    t.push((
        "model.layers.0.linear_attn.A_log",
        "BF16",
        vec![2],
        bf16(&[1.0, 2.0]),
    ));
    t.push((
        "model.layers.0.linear_attn.dt_bias",
        "F32",
        vec![2],
        f32b(&[0.1, 0.2]),
    ));
    t.push((
        "model.layers.0.linear_attn.out_proj.weight",
        "BF16",
        vec![16, 8],
        bf16(&vec![0.5; 128]),
    ));
    t.push((
        "model.layers.1.self_attn.q_norm.weight",
        "BF16",
        vec![8],
        bf16(&[1.0; 8]),
    ));
    t.push((
        "model.layers.1.self_attn.k_norm.weight",
        "BF16",
        vec![8],
        bf16(&[1.0; 8]),
    ));
    t.push((
        "model.layers.1.self_attn.indexer.index_qk_proj.weight",
        "BF16",
        vec![8, 16],
        bf16(&vec![1.0; 128]),
    ));
    t.push((
        "model.layers.1.self_attn.indexer.q_layernorm.weight",
        "BF16",
        vec![4],
        bf16(&[1.0; 4]),
    ));
    t.push((
        "model.layers.1.self_attn.indexer.k_layernorm.weight",
        "BF16",
        vec![4],
        bf16(&[1.0; 4]),
    ));
    t.push((
        "model.layers.1.self_attn.q_proj.weight",
        "BF16",
        vec![32, 16],
        bf16(&vec![1.0; 512]),
    ));
    t.push((
        "model.layers.1.self_attn.k_proj.weight",
        "BF16",
        vec![8, 16],
        bf16(&vec![2.0; 128]),
    ));
    t.push((
        "model.layers.1.self_attn.v_proj.weight",
        "BF16",
        vec![8, 16],
        bf16(&vec![3.0; 128]),
    ));
    t.push((
        "model.layers.1.self_attn.o_proj.weight",
        "BF16",
        vec![16, 16],
        bf16(&vec![0.5; 256]),
    ));
    t.push((
        "model.layers.1.ple.key_proj.weight",
        "BF16",
        vec![32, 16],
        bf16(&vec![1.0; 512]),
    ));
    t.push((
        "model.layers.1.ple.value_proj.weight",
        "BF16",
        vec![32, 16],
        bf16(&vec![1.0; 512]),
    ));
    t.push((
        "model.layers.1.ple.norm_key.weight",
        "BF16",
        vec![16],
        bf16(&[1.0; 16]),
    ));
    t.push((
        "model.layers.1.ple.norm_query.weight",
        "BF16",
        vec![16],
        bf16(&[1.0; 16]),
    ));
    t.push((
        "model.layers.1.ple.norm_conv.weight",
        "BF16",
        vec![16],
        bf16(&[1.0; 16]),
    ));
    t.push((
        "model.layers.1.ple.conv1d.weight",
        "BF16",
        vec![32, 1, 4],
        bf16(&vec![0.5; 128]),
    ));
    t.push((
        "model.layers.1.ple.ple_embedding.layer_multipliers",
        "I64",
        vec![3],
        i64b(&[11, 23, 37]),
    ));
    t.push((
        "model.layers.1.ple.ple_embedding.ngram_heads_offsets",
        "I64",
        vec![16],
        i64b(&[0; 16]),
    ));
    t.push((
        "model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
        "I64",
        vec![16],
        i64b(&[4; 16]),
    ));
    t.push((
        "model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale",
        "F32",
        vec![1],
        f32b(&[0.25]),
    ));
    t.push((
        "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
        "F8_E4M3",
        vec![4, 8],
        vec![0x38; 32],
    ));
    t.push((
        "model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight",
        "F8_E4M3",
        vec![4, 8],
        vec![0x40; 32],
    ));

    let all_refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = t
        .into_iter()
        .chain(
            owned
                .iter()
                .map(|(k, d, s, b)| (k.as_str(), *d, s.clone(), b.clone())),
        )
        .collect();
    write_st(&mdir.join("model.safetensors"), &all_refs);

    fs::write(
        dfdir.join("config.json"),
        serde_json::to_vec(&json!({
            "num_hidden_layers": 1, "hidden_size": 16, "intermediate_size": 16,
            "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 8,
            "dflash_config": {"target_layer_ids": [0, 1], "mask_token_id": 248077}
        }))
        .unwrap(),
    )
    .unwrap();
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
                vec![16, 2],
                bf16(&[1.0; 32]),
            ),
            (
                "layers.0.attention_conv.kernel_projection.weight",
                "BF16",
                vec![4, 16],
                bf16(&vec![1.0; 64]),
            ),
            (
                "layers.0.mlp_conv.base_kernel",
                "BF16",
                vec![16, 2],
                bf16(&[1.0; 32]),
            ),
            (
                "layers.0.mlp_conv.kernel_projection.weight",
                "BF16",
                vec![4, 16],
                bf16(&vec![1.0; 64]),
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
                vec![16, 16],
                bf16(&vec![1.0; 256]),
            ),
            (
                "layers.0.self_attn.v_proj.weight",
                "BF16",
                vec![16, 16],
                bf16(&vec![1.0; 256]),
            ),
            (
                "layers.0.self_attn.o_proj.weight",
                "BF16",
                vec![16, 16],
                bf16(&vec![1.0; 256]),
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
                bf16(&vec![1.0; 256]),
            ),
        ],
    );

    let summary = pack_qwen4_to_onecw(
        &mdir,
        &odir,
        &Qwen4PackOptions {
            tp_size: 2,
            dflash2_dir: Some(dfdir.clone()),
            dedup_replicated: true,
            skip_ple_if_exists: false,
        },
    )
    .unwrap();
    assert!(!summary.has_mtp);
    assert!(summary.has_dflash2);
    assert!(odir.join("ple_ngram_fp8.bin").is_file());
    assert_eq!(
        fs::metadata(odir.join("ple_ngram_fp8.bin")).unwrap().len(),
        64
    );
    assert!(odir.join("ple_meta.json").is_file());
    assert!(odir.join("tokenizer.json").is_file());

    let f0 = OnecwFile::open(&odir.join("rank0.1cw")).unwrap();
    let f1 = OnecwFile::open(&odir.join("rank1.1cw")).unwrap();
    assert_eq!(f1.read_tensor_bytes("embed_tokens.weight").unwrap(), None);
    assert_eq!(
        f0.tensor("layers.0.mlp.experts.w13.weight").unwrap().shape,
        vec![2, 16, 16]
    );
    assert_eq!(
        f0.tensor("layers.0.mlp.experts.w2.weight").unwrap().shape,
        vec![2, 16, 8]
    );
    assert_eq!(
        f0.tensor("layers.1.self_attn.q_proj.weight").unwrap().shape,
        vec![8, 16]
    );
    assert_eq!(
        f0.tensor("layers.1.self_attn.q_gate_proj.weight")
            .unwrap()
            .shape,
        vec![8, 16]
    );
    assert_eq!(f0.tensor("layers.1.ple.meta_i64").unwrap().shape, vec![9]);
    let ple_path_bytes = f0
        .read_tensor_bytes("layers.1.ple.table_path_utf8")
        .unwrap()
        .unwrap();
    assert_eq!(
        std::str::from_utf8(&ple_path_bytes).unwrap(),
        "ple_ngram_fp8.bin"
    );
    let ple_meta_json: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(odir.join("ple_meta.json")).unwrap()).unwrap();
    assert_eq!(
        ple_meta_json.get("table_file").and_then(|v| v.as_str()),
        Some("ple_ngram_fp8.bin")
    );
    assert_eq!(f0.tensor("dflash2.config_meta").unwrap().shape, vec![22]);
    assert_eq!(
        f1.tensor("dflash2.layers.0.mlp.gate_up_proj.weight")
            .unwrap()
            .shape,
        vec![16, 16]
    );

    // RSI-0066: repacking into a different directory must yield bit-identical rank0/rank1 .1cw
    // (no embedded build-time absolute path) and identical ple_meta.json.
    let odir2 = tmp.0.join("pack_relocated_deterministic");
    pack_qwen4_to_onecw(
        &mdir,
        &odir2,
        &Qwen4PackOptions {
            tp_size: 2,
            dflash2_dir: Some(dfdir),
            dedup_replicated: true,
            skip_ple_if_exists: false,
        },
    )
    .unwrap();
    assert_eq!(
        fs::read(odir.join("rank0.1cw")).unwrap(),
        fs::read(odir2.join("rank0.1cw")).unwrap()
    );
    assert_eq!(
        fs::read(odir.join("rank1.1cw")).unwrap(),
        fs::read(odir2.join("rank1.1cw")).unwrap()
    );
    assert_eq!(
        fs::read(odir.join("ple_meta.json")).unwrap(),
        fs::read(odir2.join("ple_meta.json")).unwrap()
    );
}

#[test]
fn rsi_0066_local_ple_sidecar_resolution_and_validation() {
    use crate::{resolve_local_ple_sidecar_path, validate_local_ple_sidecar};

    let tmp = TmpGuard::new("rsi0066_ple_res");
    let old_dir = tmp.0.join("old_pack");
    let new_dir = tmp.0.join("new_pack");
    fs::create_dir_all(&old_dir).unwrap();
    fs::create_dir_all(&new_dir).unwrap();

    let old_ple = old_dir.join("ple_ngram_fp8.bin");
    let new_ple = new_dir.join("ple_ngram_fp8.bin");
    fs::write(&old_ple, vec![0xAAu8; 64]).unwrap();
    fs::write(&new_ple, vec![0xBBu8; 64]).unwrap();

    // 1. New pack relative filename resolves locally.
    assert_eq!(
        validate_local_ple_sidecar(&new_dir, "ple_ngram_fp8.bin", 16, 4).unwrap(),
        new_ple
    );

    // 2. Legacy absolute path pointing at old_dir (even while old_dir still holds different data!)
    //    MUST resolve to new_dir/ple_ngram_fp8.bin, never old_dir/ple_ngram_fp8.bin.
    let legacy_abs = old_ple.to_string_lossy().into_owned();
    let resolved = validate_local_ple_sidecar(&new_dir, &legacy_abs, 16, 4).unwrap();
    assert_eq!(resolved, new_ple);
    assert_eq!(fs::read(&resolved).unwrap(), vec![0xBBu8; 64]);

    // 3. Legacy relocated pack when old_dir no longer exists still resolves locally.
    fs::remove_file(&old_ple).unwrap();
    assert_eq!(
        validate_local_ple_sidecar(&new_dir, &legacy_abs, 16, 4).unwrap(),
        new_ple
    );

    // 4. Missing local sidecar MUST fail even if the old absolute path exists again!
    fs::write(&old_ple, vec![0xAAu8; 64]).unwrap();
    fs::remove_file(&new_ple).unwrap();
    let missing_err = validate_local_ple_sidecar(&new_dir, &legacy_abs, 16, 4)
        .unwrap_err()
        .to_string();
    assert!(
        missing_err.contains("missing local PLE sidecar") && missing_err.contains("refusing"),
        "unexpected missing error: {missing_err}"
    );

    // 5. Truncated local sidecar MUST fail explicitly before mmap.
    fs::write(&new_ple, vec![0xBBu8; 32]).unwrap();
    let trunc_err = validate_local_ple_sidecar(&new_dir, "ple_ngram_fp8.bin", 16, 4)
        .unwrap_err()
        .to_string();
    assert!(
        trunc_err.contains("got 32 bytes, expected 64 bytes"),
        "unexpected truncated error: {trunc_err}"
    );

    // 6. Parent-directory traversal and empty paths MUST be rejected.
    assert!(resolve_local_ple_sidecar_path(&new_dir, "../old_pack/ple_ngram_fp8.bin").is_err());
    assert!(resolve_local_ple_sidecar_path(&new_dir, "").is_err());
}
