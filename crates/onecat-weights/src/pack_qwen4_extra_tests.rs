// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Extra synthetic unit tests for Qwen4 / Flash-Next NVFP4, DMTP, Qwen3.5 3D MoE,
// and parallel conversion/pipeline bit-exactness.

use std::fs;

use serde_json::json;

use super::tests::{TmpGuard, bf16, f32b, write_st};
use super::{Qwen4PackOptions, pack_qwen4_to_onecw, pack_qwen4_to_onecw_with_mtp};
use crate::onecw_writer::OnecwFile;
use crate::pack_qwen4_aux::{parallel_bytes_to_fp16, run_ordered_pipeline, split_cols_tp};
use crate::st_reader::RawStDtype;
use crate::stream_writer::bytes_to_fp16_raw;

#[test]
fn synthetic_flash_next_nvfp4_and_dmtp_packs_tp2() {
    let tmp = TmpGuard::new("flash_next_nvfp4_dmtp");
    let mdir = tmp.0.join("flash_next");
    let mtpdir = tmp.0.join("flash_next_mtp");
    let odir = tmp.0.join("out");
    fs::create_dir_all(&mdir).unwrap();
    fs::create_dir_all(&mtpdir).unwrap();

    let cfg = json!({
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "text_config": {
            "hidden_size": 32, "vocab_size": 8, "num_hidden_layers": 1,
            "hc_count": 2, "hc_lowrank": 8, "num_attention_heads": 2, "num_key_value_heads": 2,
            "head_dim": 16, "num_experts": 2, "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 16,
            "layer_types": ["qwen_sparse_attention"], "eos_token_id": 248044
        }
    });
    fs::write(mdir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();

    let mut owned: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = vec![
        (
            "model.embed_tokens.weight".into(),
            "BF16",
            vec![8, 32],
            bf16(&vec![1.0; 256]),
        ),
        (
            "lm_head.weight".into(),
            "BF16",
            vec![8, 32],
            bf16(&vec![0.5; 256]),
        ),
        (
            "model.hyper_connection_mixer.hc_norm.weight".into(),
            "BF16",
            vec![32],
            bf16(&[1.0; 32]),
        ),
        (
            "model.hyper_connection_mixer.input_mix_weight_down.weight".into(),
            "BF16",
            vec![8, 64],
            bf16(&vec![0.5; 512]),
        ),
        (
            "model.hyper_connection_mixer.input_mix_weight_up.weight".into(),
            "BF16",
            vec![64, 8],
            bf16(&vec![0.5; 512]),
        ),
        (
            "model.layers.0.self_attn.q_proj.weight".into(),
            "BF16",
            vec![32, 32],
            bf16(&vec![1.0; 1024]),
        ),
        (
            "model.layers.0.self_attn.k_proj.weight".into(),
            "BF16",
            vec![32, 32],
            bf16(&vec![1.0; 1024]),
        ),
        (
            "model.layers.0.self_attn.v_proj.weight".into(),
            "BF16",
            vec![32, 32],
            bf16(&vec![1.0; 1024]),
        ),
        (
            "model.layers.0.self_attn.o_proj.weight".into(),
            "BF16",
            vec![32, 32],
            bf16(&vec![0.5; 1024]),
        ),
        (
            "model.layers.0.mlp.gate.weight".into(),
            "BF16",
            vec![2, 32],
            bf16(&[1.0; 64]),
        ),
        (
            "model.layers.0.mlp.shared_expert.gate_proj.weight".into(),
            "BF16",
            vec![16, 32],
            bf16(&vec![1.0; 512]),
        ),
        (
            "model.layers.0.mlp.shared_expert.up_proj.weight".into(),
            "BF16",
            vec![16, 32],
            bf16(&vec![1.0; 512]),
        ),
        (
            "model.layers.0.mlp.shared_expert.down_proj.weight".into(),
            "BF16",
            vec![32, 16],
            bf16(&vec![0.5; 512]),
        ),
    ];
    for hc in ["attn_hyper_connection", "mlp_hyper_connection"] {
        owned.push((
            format!("model.layers.0.{hc}.hc_norm.weight"),
            "BF16",
            vec![32],
            bf16(&[1.0; 32]),
        ));
        owned.push((
            format!("model.layers.0.{hc}.input_mix_weight_down.weight"),
            "BF16",
            vec![8, 64],
            bf16(&vec![0.5; 512]),
        ));
        owned.push((
            format!("model.layers.0.{hc}.input_mix_weight_up.weight"),
            "BF16",
            vec![64, 8],
            bf16(&vec![0.5; 512]),
        ));
        owned.push((
            format!("model.layers.0.{hc}.block_inject_weight.weight"),
            "BF16",
            vec![2, 64],
            bf16(&vec![0.5; 128]),
        ));
    }
    for e in 0..2 {
        for p in ["gate_proj", "up_proj"] {
            owned.push((
                format!("model.layers.0.mlp.experts.{e}.{p}.weight_packed"),
                "U8",
                vec![32, 16],
                vec![0x22; 512],
            ));
            owned.push((
                format!("model.layers.0.mlp.experts.{e}.{p}.weight_scale"),
                "F8_E4M3",
                vec![32, 2],
                vec![0x38; 64],
            ));
            owned.push((
                format!("model.layers.0.mlp.experts.{e}.{p}.weight_global_scale"),
                "F32",
                vec![1],
                f32b(&[2.0]),
            ));
        }
        owned.push((
            format!("model.layers.0.mlp.experts.{e}.down_proj.weight_packed"),
            "U8",
            vec![32, 16],
            vec![0x11; 512],
        ));
        owned.push((
            format!("model.layers.0.mlp.experts.{e}.down_proj.weight_scale"),
            "F8_E4M3",
            vec![32, 2],
            vec![0x38; 64],
        ));
        owned.push((
            format!("model.layers.0.mlp.experts.{e}.down_proj.weight_global_scale"),
            "F32",
            vec![1],
            f32b(&[4.0]),
        ));
    }
    let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = owned
        .iter()
        .map(|(k, d, s, b)| (k.as_str(), *d, s.clone(), b.clone()))
        .collect();
    write_st(&mdir.join("model.safetensors"), &refs);

    // Standalone Flash-Next-MTP (dmtp) checkpoint
    fs::write(
        mtpdir.join("config.json"),
        serde_json::to_vec(&json!({ "num_nextn_predict_layers": 5, "hidden_size": 32 })).unwrap(),
    )
    .unwrap();
    let mut mtp_t: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = vec![
        (
            "pre_fc_norm_embedding.weight".into(),
            "BF16",
            vec![32],
            bf16(&[1.0; 32]),
        ),
        (
            "pre_fc_norm_hidden.weight".into(),
            "BF16",
            vec![64],
            bf16(&[1.0; 64]),
        ),
        (
            "fc_embedding.weight".into(),
            "BF16",
            vec![32, 32],
            bf16(&vec![0.5; 1024]),
        ),
        (
            "fc_hidden.weight".into(),
            "BF16",
            vec![32, 32],
            bf16(&vec![0.5; 1024]),
        ),
        (
            "hyper_connection_mixer.hc_norm.weight".into(),
            "BF16",
            vec![32],
            bf16(&[1.0; 32]),
        ),
        (
            "hyper_connection_mixer.input_mix_weight_down.weight".into(),
            "BF16",
            vec![8, 64],
            bf16(&vec![0.5; 512]),
        ),
        (
            "hyper_connection_mixer.input_mix_weight_up.weight".into(),
            "BF16",
            vec![64, 8],
            bf16(&vec![0.5; 512]),
        ),
        (
            "layers.0.self_attn.q_proj.weight".into(),
            "BF16",
            vec![32, 32],
            bf16(&vec![1.0; 1024]),
        ),
        (
            "layers.0.self_attn.k_proj.weight".into(),
            "BF16",
            vec![32, 32],
            bf16(&vec![1.0; 1024]),
        ),
        (
            "layers.0.self_attn.v_proj.weight".into(),
            "BF16",
            vec![32, 32],
            bf16(&vec![1.0; 1024]),
        ),
        (
            "layers.0.self_attn.o_proj.weight".into(),
            "BF16",
            vec![32, 32],
            bf16(&vec![0.5; 1024]),
        ),
        (
            "layers.0.mlp.gate_proj.weight".into(),
            "BF16",
            vec![32, 32],
            bf16(&vec![0.5; 1024]),
        ),
        (
            "layers.0.mlp.up_proj.weight".into(),
            "BF16",
            vec![32, 32],
            bf16(&vec![0.5; 1024]),
        ),
        (
            "layers.0.mlp.down_proj.weight".into(),
            "BF16",
            vec![32, 32],
            bf16(&vec![0.5; 1024]),
        ),
    ];
    for hc in ["attn_hyper_connection", "mlp_hyper_connection"] {
        mtp_t.push((
            format!("layers.0.{hc}.hc_norm.weight"),
            "BF16",
            vec![32],
            bf16(&[1.0; 32]),
        ));
        mtp_t.push((
            format!("layers.0.{hc}.input_mix_weight_down.weight"),
            "BF16",
            vec![8, 64],
            bf16(&vec![0.5; 512]),
        ));
        mtp_t.push((
            format!("layers.0.{hc}.input_mix_weight_up.weight"),
            "BF16",
            vec![64, 8],
            bf16(&vec![0.5; 512]),
        ));
        mtp_t.push((
            format!("layers.0.{hc}.block_inject_weight.weight"),
            "BF16",
            vec![2, 64],
            bf16(&vec![0.5; 128]),
        ));
    }
    let mtp_refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = mtp_t
        .iter()
        .map(|(k, d, s, b)| (k.as_str(), *d, s.clone(), b.clone()))
        .collect();
    write_st(&mtpdir.join("model.safetensors"), &mtp_refs);

    let summary = pack_qwen4_to_onecw_with_mtp(
        &mdir,
        &odir,
        &Qwen4PackOptions {
            tp_size: 2,
            dflash2_dir: None,
            dedup_replicated: true,
            skip_ple_if_exists: false,
        },
        Some(&mtpdir),
    )
    .unwrap();
    assert!(summary.has_mtp);
    let f0 = OnecwFile::open(&odir.join("rank0.1cw")).unwrap();
    assert_eq!(
        f0.tensor("layers.0.mlp.experts.w13.weight_packed")
            .unwrap()
            .shape,
        vec![2, 32, 16]
    );
    assert_eq!(
        f0.tensor("layers.0.mlp.experts.w13.weight_scale_2")
            .unwrap()
            .shape,
        vec![2]
    );
    assert_eq!(
        f0.tensor("layers.0.mlp.experts.w2.weight_packed")
            .unwrap()
            .shape,
        vec![2, 32, 8]
    );
    assert_eq!(
        f0.tensor("mtp.fc_embedding.weight").unwrap().shape,
        vec![32, 32]
    );
    assert_eq!(
        f0.tensor("mtp.layers.0.mlp.gate_up_proj.weight")
            .unwrap()
            .shape,
        vec![32, 32]
    );
}

#[test]
fn synthetic_qwen35_moe_3d_packed_experts_tp2() {
    let tmp = TmpGuard::new("qwen35_moe_3d");
    let mdir = tmp.0.join("qwen35_moe");
    let odir = tmp.0.join("out");
    fs::create_dir_all(&mdir).unwrap();
    let cfg = json!({
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "text_config": {
            "hidden_size": 16, "vocab_size": 8, "num_hidden_layers": 1,
            "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 8,
            "num_experts": 2, "moe_intermediate_size": 8, "layer_types": ["full_attention"]
        }
    });
    fs::write(mdir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    write_st(
        &mdir.join("model.safetensors"),
        &[
            (
                "model.embed_tokens.weight",
                "BF16",
                vec![8, 16],
                bf16(&vec![1.0; 128]),
            ),
            ("lm_head.weight", "BF16", vec![8, 16], bf16(&vec![0.5; 128])),
            ("model.norm.weight", "BF16", vec![16], bf16(&[1.0; 16])),
            (
                "model.layers.0.input_layernorm.weight",
                "BF16",
                vec![16],
                bf16(&[1.0; 16]),
            ),
            (
                "model.layers.0.post_attention_layernorm.weight",
                "BF16",
                vec![16],
                bf16(&[1.0; 16]),
            ),
            (
                "model.layers.0.self_attn.q_proj.weight",
                "BF16",
                vec![16, 16],
                bf16(&vec![1.0; 256]),
            ),
            (
                "model.layers.0.self_attn.k_proj.weight",
                "BF16",
                vec![16, 16],
                bf16(&vec![1.0; 256]),
            ),
            (
                "model.layers.0.self_attn.v_proj.weight",
                "BF16",
                vec![16, 16],
                bf16(&vec![1.0; 256]),
            ),
            (
                "model.layers.0.self_attn.o_proj.weight",
                "BF16",
                vec![16, 16],
                bf16(&vec![0.5; 256]),
            ),
            (
                "model.layers.0.mlp.gate.weight",
                "BF16",
                vec![2, 16],
                bf16(&[1.0; 32]),
            ),
            (
                "model.layers.0.mlp.experts.gate_up_proj",
                "BF16",
                vec![2, 16, 16],
                bf16(&vec![1.0; 512]),
            ),
            (
                "model.layers.0.mlp.experts.down_proj",
                "BF16",
                vec![2, 16, 8],
                bf16(&vec![0.5; 256]),
            ),
        ],
    );
    let summary = pack_qwen4_to_onecw(
        &mdir,
        &odir,
        &Qwen4PackOptions {
            tp_size: 2,
            dflash2_dir: None,
            dedup_replicated: true,
            skip_ple_if_exists: false,
        },
    )
    .unwrap();
    assert!(!summary.has_mtp);
    let f0 = OnecwFile::open(&odir.join("rank0.1cw")).unwrap();
    assert_eq!(
        f0.tensor("layers.0.mlp.experts.w13.weight").unwrap().shape,
        vec![2, 8, 16]
    );
    assert_eq!(
        f0.tensor("layers.0.mlp.experts.w2.weight").unwrap().shape,
        vec![2, 16, 4]
    );
}

#[test]
fn parallel_fp16_col_split_and_ordered_pipeline_are_bit_exact() {
    let bf16_raw: Vec<u8> = (0..(2 * 1024 * 1024 + 16) as u32)
        .flat_map(|i| (((i.wrapping_mul(17) & 0x3FFF) | 0x3C00) as u16).to_le_bytes())
        .collect();
    let scalar = bytes_to_fp16_raw(RawStDtype::Bf16, &bf16_raw).unwrap();
    let par = parallel_bytes_to_fp16(RawStDtype::Bf16, &bf16_raw).unwrap();
    assert_eq!(scalar, par);

    let mat: Vec<u8> = (0..4u8)
        .flat_map(|r| (0..8u8).map(move |c| r * 10 + c))
        .collect();
    let shards = split_cols_tp(&mat, 4, 8, 1, 4).unwrap();
    assert_eq!(shards.len(), 4);
    assert_eq!(shards[0], vec![0, 1, 10, 11, 20, 21, 30, 31]);
    assert_eq!(shards[3], vec![6, 7, 16, 17, 26, 27, 36, 37]);

    let mut seen = Vec::new();
    run_ordered_pipeline(
        32,
        4,
        4,
        |i| Ok(i * 3 + 1),
        |i, val| {
            seen.push((i, val));
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(seen, (0..32).map(|i| (i, i * 3 + 1)).collect::<Vec<_>>());
}
