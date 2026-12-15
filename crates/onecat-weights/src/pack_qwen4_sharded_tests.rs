// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Unit tests for optional TP-sharded `embed_tokens.weight` packing.

use super::tests::{TmpGuard, bf16, f32b, write_st};
use super::*;
use crate::gguf_dequant::f16_to_f32;
use crate::hf_attn::emit_fused_full_attn_qkv;
use crate::hf_linear::{RankCtx, ShardMode, emit_sharded_linear};
use crate::onecw_writer::{OnecwFile, OnecwWriter};
use crate::pack_inkling2::load_fused_or_direct_fp16_parts;
use crate::pack_ops::f32_to_fp8_e4m3;
use crate::safetensors::SafetensorsSource;
use crate::st_reader::RawSafetensorsStore;

#[test]
fn pack_qwen4_optional_tp_sharded_embed_tokens_splits_rows_cleanly() {
    let tmp = TmpGuard::new("shard_emb");
    let mdir = tmp.0.join("model");
    let o_rep = tmp.0.join("out_rep");
    let o_sh = tmp.0.join("out_sh");
    fs::create_dir_all(&mdir).unwrap();
    let cfg = json!({
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "text_config": {
            "hidden_size": 16,
            "vocab_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "num_experts": 2,
            "moe_intermediate_size": 16,
            "shared_expert_intermediate_size": 8,
            "layer_types": ["full_attention"],
            "eos_token_id": 248044
        }
    });
    fs::write(mdir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    let emb: Vec<f32> = (0..32 * 16).map(|i| (i / 16 + 1) as f32).collect();
    let ones = |n: usize| bf16(&vec![1.0f32; n]);
    write_st(
        &mdir.join("model.safetensors"),
        &[
            (
                "model.embed_tokens.weight",
                "BF16",
                vec![32, 16],
                bf16(&emb),
            ),
            ("model.norm.weight", "BF16", vec![16], ones(16)),
            ("lm_head.weight", "BF16", vec![32, 16], ones(32 * 16)),
            (
                "model.layers.0.input_layernorm.weight",
                "BF16",
                vec![16],
                ones(16),
            ),
            (
                "model.layers.0.post_attention_layernorm.weight",
                "BF16",
                vec![16],
                ones(16),
            ),
            (
                "model.layers.0.self_attn.q_proj.weight",
                "BF16",
                vec![16, 16],
                ones(256),
            ),
            (
                "model.layers.0.self_attn.k_proj.weight",
                "BF16",
                vec![16, 16],
                ones(256),
            ),
            (
                "model.layers.0.self_attn.v_proj.weight",
                "BF16",
                vec![16, 16],
                ones(256),
            ),
            (
                "model.layers.0.self_attn.o_proj.weight",
                "BF16",
                vec![16, 16],
                ones(256),
            ),
            (
                "model.layers.0.mlp.gate.weight",
                "BF16",
                vec![2, 16],
                ones(32),
            ),
            (
                "model.layers.0.mlp.shared_expert_gate.weight",
                "BF16",
                vec![1, 16],
                ones(16),
            ),
            (
                "model.layers.0.mlp.shared_expert.gate_proj.weight",
                "BF16",
                vec![8, 16],
                ones(128),
            ),
            (
                "model.layers.0.mlp.shared_expert.up_proj.weight",
                "BF16",
                vec![8, 16],
                ones(128),
            ),
            (
                "model.layers.0.mlp.shared_expert.down_proj.weight",
                "BF16",
                vec![16, 8],
                ones(128),
            ),
            (
                "model.layers.0.mlp.experts.0.gate_proj.weight",
                "BF16",
                vec![16, 16],
                ones(256),
            ),
            (
                "model.layers.0.mlp.experts.0.up_proj.weight",
                "BF16",
                vec![16, 16],
                ones(256),
            ),
            (
                "model.layers.0.mlp.experts.0.down_proj.weight",
                "BF16",
                vec![16, 16],
                ones(256),
            ),
            (
                "model.layers.0.mlp.experts.1.gate_proj.weight",
                "BF16",
                vec![16, 16],
                ones(256),
            ),
            (
                "model.layers.0.mlp.experts.1.up_proj.weight",
                "BF16",
                vec![16, 16],
                ones(256),
            ),
            (
                "model.layers.0.mlp.experts.1.down_proj.weight",
                "BF16",
                vec![16, 16],
                ones(256),
            ),
        ],
    );
    let opts = Qwen4PackOptions {
        tp_size: 2,
        dflash2_dir: None,
        dedup_replicated: true,
        skip_ple_if_exists: false,
    };
    pack_qwen4_to_onecw(&mdir, &o_rep, &opts).unwrap();
    pack_qwen4_to_onecw_with_options(&mdir, &o_sh, &opts, None, true).unwrap();

    let rep0 = OnecwFile::open(&o_rep.join("rank0.1cw")).unwrap();
    let sh0 = OnecwFile::open(&o_sh.join("rank0.1cw")).unwrap();
    let sh1 = OnecwFile::open(&o_sh.join("rank1.1cw")).unwrap();
    let find_emb = |f: &OnecwFile| {
        f.manifest()
            .tensors
            .iter()
            .find(|t| t.name == "embed_tokens.weight")
            .unwrap()
            .clone()
    };
    assert_eq!(find_emb(&rep0).shape, vec![32, 16]);
    let t0 = find_emb(&sh0);
    let t1 = find_emb(&sh1);
    assert_eq!(t0.shape, vec![16, 16]);
    assert_eq!(t1.shape, vec![16, 16]);
    assert_eq!(t0.nbytes, 16 * 16 * 2);
    assert!(sh0.manifest().arena_bytes < rep0.manifest().arena_bytes);
}

#[test]
fn prefused_gate_up_and_3d_fp8_fallback_shard_cleanly_for_tp2() {
    let tmp = TmpGuard::new("prefused_3dfp8");
    let (mdir, odir) = (tmp.0.join("m"), tmp.0.join("o"));
    fs::create_dir_all(&mdir).unwrap();
    let cfg = json!({
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "text_config": {
            "hidden_size": 16, "vocab_size": 32, "num_hidden_layers": 1,
            "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 8,
            "num_experts": 2, "moe_intermediate_size": 8, "shared_expert_intermediate_size": 4,
            "layer_types": ["full_attention"], "eos_token_id": 248044
        }
    });
    fs::write(mdir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    let ones = |n: usize| bf16(&vec![1.0f32; n]);
    // Pre-fused shared_expert.gate_up_proj [8, 16]: gate rows [1,2,3,4], up rows [10,20,30,40].
    let mut sh_gu = Vec::new();
    for v in [1.0f32, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0] {
        sh_gu.extend_from_slice(&[v; 16]);
    }
    let one_fp8 = f32_to_fp8_e4m3(1.0);
    // 3D FP8 MoE with gsr=2 (not divisible by 2*tp=4) -> must fall back to FP16 DenseExperts!
    write_st(
        &mdir.join("model.safetensors"),
        &[
            (
                "model.embed_tokens.weight",
                "BF16",
                vec![32, 16],
                ones(32 * 16),
            ),
            ("model.norm.weight", "BF16", vec![16], ones(16)),
            ("lm_head.weight", "BF16", vec![32, 16], ones(32 * 16)),
            (
                "model.layers.0.input_layernorm.weight",
                "BF16",
                vec![16],
                ones(16),
            ),
            (
                "model.layers.0.post_attention_layernorm.weight",
                "BF16",
                vec![16],
                ones(16),
            ),
            (
                "model.layers.0.self_attn.q_proj.weight",
                "BF16",
                vec![16, 16],
                ones(256),
            ),
            (
                "model.layers.0.self_attn.k_proj.weight",
                "BF16",
                vec![16, 16],
                ones(256),
            ),
            (
                "model.layers.0.self_attn.v_proj.weight",
                "BF16",
                vec![16, 16],
                ones(256),
            ),
            (
                "model.layers.0.self_attn.o_proj.weight",
                "BF16",
                vec![16, 16],
                ones(256),
            ),
            (
                "model.layers.0.mlp.gate.weight",
                "BF16",
                vec![2, 16],
                ones(32),
            ),
            (
                "model.layers.0.mlp.shared_expert_gate.weight",
                "BF16",
                vec![1, 16],
                ones(16),
            ),
            (
                "model.layers.0.mlp.shared_expert.gate_up_proj.weight",
                "BF16",
                vec![8, 16],
                bf16(&sh_gu),
            ),
            (
                "model.layers.0.mlp.shared_expert.down_proj.weight",
                "BF16",
                vec![16, 4],
                ones(64),
            ),
            (
                "model.layers.0.mlp.experts.gate_up_proj",
                "F8_E4M3",
                vec![2, 16, 16],
                vec![one_fp8; 512],
            ),
            (
                "model.layers.0.mlp.experts.gate_up_proj_scale_inv",
                "F32",
                vec![2, 2, 1],
                f32b(&[0.5, 1.5, 2.0, 3.0]),
            ),
            (
                "model.layers.0.mlp.experts.down_proj",
                "F8_E4M3",
                vec![2, 16, 8],
                vec![one_fp8; 256],
            ),
            (
                "model.layers.0.mlp.experts.down_proj_scale_inv",
                "F32",
                vec![2, 1, 1],
                f32b(&[0.25, 0.75]),
            ),
        ],
    );
    let opts = Qwen4PackOptions {
        tp_size: 2,
        dflash2_dir: None,
        dedup_replicated: true,
        skip_ple_if_exists: false,
    };
    pack_qwen4_to_onecw(&mdir, &odir, &opts).unwrap();
    let r0 = OnecwFile::open(&odir.join("rank0.1cw")).unwrap();
    let r1 = OnecwFile::open(&odir.join("rank1.1cw")).unwrap();
    let read_rows = |f: &OnecwFile, name: &str| -> Vec<f32> {
        let b = f.read_tensor_bytes(name).unwrap().unwrap();
        (0..4)
            .map(|r| f16_to_f32(u16::from_le_bytes([b[r * 32], b[r * 32 + 1]])))
            .collect()
    };
    assert_eq!(
        read_rows(&r0, "layers.0.mlp.shared_expert.gate_up_proj.weight"),
        vec![1.0, 2.0, 10.0, 20.0]
    );
    assert_eq!(
        read_rows(&r1, "layers.0.mlp.shared_expert.gate_up_proj.weight"),
        vec![3.0, 4.0, 30.0, 40.0]
    );
    assert_eq!(
        r0.tensor("layers.0.mlp.experts.w13.weight").unwrap().dtype,
        "fp16"
    );
    assert!(!r0.has_tensor("layers.0.mlp.experts.w13.weight_scale_inv"));
}

#[test]
fn dflash2_subconfig_inkling2_prefused_and_hf_fp8_gated_bias_work() {
    let tmp = TmpGuard::new("subcfg_fp8_bias");
    // 1. Qwen4 DFlash2 reads dflash_config sub-object keys first and clamps target_ids len to 8.
    let df_st = tmp.0.join("df.safetensors");
    write_st(
        &df_st,
        &[
            ("fc.weight", "BF16", vec![4, 4], bf16(&[1.0; 16])),
            ("hidden_norm.weight", "BF16", vec![4], bf16(&[1.0; 4])),
            ("norm.weight", "BF16", vec![4], bf16(&[1.0; 4])),
        ],
    );
    let df_store = RawSafetensorsStore::open(&df_st).unwrap();
    let df_cfg = json!({
        "num_hidden_layers": 0, "hidden_size": 4, "intermediate_size": 8,
        "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 2,
        "block_size": 16,
        "is_causal": false,
        "rope_parameters": { "rope_theta": 10000.0 },
        "dflash_config": {
            "block_size": 4, "mask_token_id": 99, "conv_kernel_size": 3,
            "conv_group_size": 8, "sliding_window": 512,
            "target_layer_ids": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        }
    });
    let df_out = tmp.0.join("df_rank0.1cw");
    let mut sw = [
        StreamingOnecwWriter::create(&df_out, 0, 1, 1, 1, 0, None, None, "qwen4", false).unwrap(),
    ];
    emit_dflash2_replicated(&mut sw, &df_store, &df_cfg).unwrap();
    sw[0].finish_replicated_phase().unwrap();
    let [w_df] = sw;
    w_df.finish().unwrap();
    let df_file = OnecwFile::open(&df_out).unwrap();
    let mb = df_file
        .read_tensor_bytes("dflash2.config_meta")
        .unwrap()
        .unwrap();
    let meta: Vec<i32> = mb
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes(*c))
        .collect();
    assert_eq!(meta.len(), 22);
    assert_eq!(
        (meta[6], meta[7], meta[8], meta[9], meta[10], meta[11]),
        (4, 99, 3, 8, 512, 8)
    );
    assert_eq!(meta[20], 0);
    assert_eq!(f32::from_bits(meta[21] as u32), 10000.0f32);

    // 2. Inkling2 pre-fused qkv_proj splits [Q, K, V] cleanly before per-rank TP slicing.
    let ik_st = tmp.0.join("ik.safetensors");
    let qkv_vals: Vec<f32> = (0..8 * 4).map(|i| (i / 4 + 1) as f32).collect();
    write_st(
        &ik_st,
        &[("qkv.weight", "BF16", vec![8, 4], bf16(&qkv_vals))],
    );
    let ik_store = RawSafetensorsStore::open(&ik_st).unwrap();
    let (parts, cols) =
        load_fused_or_direct_fp16_parts(&ik_store, "qkv.weight", &[], Some(&[4, 2, 2]), 2).unwrap();
    assert_eq!(
        (parts.len(), cols, parts[0].0, parts[1].0, parts[2].0),
        (3, 4, 4, 2, 2)
    );

    // 3. hf_linear FP8 KvCol replication slices scales + non-divisible TP falls back to FP16,
    //    and hf_attn emit_fused_full_attn_qkv deinterleaves gated q_proj.bias!
    let hf_st = tmp.0.join("hf.safetensors");
    let one_fp8 = f32_to_fp8_e4m3(1.0);
    let qb_vals = [10.0f32, 10.0, 100.0, 100.0, 20.0, 20.0, 200.0, 200.0];
    write_st(
        &hf_st,
        &[
            (
                "kv_rep.weight",
                "F8_E4M3",
                vec![64, 32],
                vec![one_fp8; 64 * 32],
            ),
            (
                "kv_rep.weight_scale_inv",
                "F32",
                vec![2, 1],
                f32b(&[1.0, 2.0]),
            ),
            (
                "nondiv.weight",
                "F8_E4M3",
                vec![64, 32],
                vec![one_fp8; 64 * 32],
            ),
            ("nondiv.weight_scale_inv", "F32", vec![1, 1], f32b(&[3.0])),
            ("q.weight", "BF16", vec![8, 4], bf16(&[1.0; 32])),
            ("q.bias", "BF16", vec![8], bf16(&qb_vals)),
            ("k.weight", "BF16", vec![4, 4], bf16(&[1.0; 16])),
            ("k.bias", "BF16", vec![4], bf16(&[2.0, 2.0, 3.0, 3.0])),
            ("v.weight", "BF16", vec![4, 4], bf16(&[1.0; 16])),
            ("v.bias", "BF16", vec![4], bf16(&[4.0, 4.0, 5.0, 5.0])),
        ],
    );
    let hf_src = SafetensorsSource::open(&hf_st).unwrap();
    let hf_out = tmp.0.join("hf_rank2.1cw");
    let mut w = OnecwWriter::create(&hf_out, 2, 4, 4, 1, "test", false, false).unwrap();
    w.finish_replicated_phase().unwrap();
    let ctx_tp4_r2 = RankCtx {
        rank: 2,
        tp_size: 4,
        prepack_qpn2: false,
    };
    emit_sharded_linear(
        &mut w,
        &hf_src,
        "kv_rep",
        "kv_rep",
        ShardMode::KvCol,
        ctx_tp4_r2,
        Some(2),
    )
    .unwrap();
    emit_sharded_linear(
        &mut w,
        &hf_src,
        "nondiv",
        "nondiv",
        ShardMode::Col,
        ctx_tp4_r2,
        None,
    )
    .unwrap();
    let ctx_tp2_r0 = RankCtx {
        rank: 0,
        tp_size: 2,
        prepack_qpn2: false,
    };
    emit_fused_full_attn_qkv(
        &mut w, &hf_src, "q", "k", "v", "attn", 2, 2, 2, true, ctx_tp2_r0,
    )
    .unwrap();
    w.finish().unwrap();
    let hf_file = OnecwFile::open(&hf_out).unwrap();
    assert_eq!(
        hf_file.tensor("kv_rep.weight_scale_inv").unwrap().shape,
        vec![1, 1]
    );
    let kvs = hf_file
        .read_tensor_bytes("kv_rep.weight_scale_inv")
        .unwrap()
        .unwrap();
    assert_eq!(f32::from_le_bytes([kvs[0], kvs[1], kvs[2], kvs[3]]), 2.0);
    assert_eq!(hf_file.tensor("nondiv.weight").unwrap().dtype, "fp16");
    assert!(!hf_file.has_tensor("nondiv.weight_scale_inv"));
    let nd = hf_file.read_tensor_bytes("nondiv.weight").unwrap().unwrap();
    assert_eq!(f16_to_f32(u16::from_le_bytes([nd[0], nd[1]])), 3.0);
    let ab = hf_file
        .read_tensor_bytes("attn.qkv_gate_proj.bias")
        .unwrap()
        .unwrap();
    let av: Vec<f32> = ab
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
        .collect();
    assert_eq!(av, vec![10.0, 10.0, 100.0, 100.0, 2.0, 2.0, 4.0, 4.0]);
}
