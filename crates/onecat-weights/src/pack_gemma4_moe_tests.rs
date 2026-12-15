// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — MoE unit tests for pure-Rust Gemma 4 `.1cw` packing
// (Synthetic 26B-A4B MoE TP=2 w/ K=V + 3D stacked experts + per_expert_scale folding,
// and FP8 per-expert 2D quantized MoE TP=2).

use std::fs;

use serde_json::json;

use super::tests::{StEntry, TempTestDir, push_f16, push_f32, write_safetensors};
use crate::gguf_dequant::f16_to_f32;
use crate::onecw_writer::OnecwFile;
use crate::pack_gemma4::{Gemma4PackOptions, pack_gemma4_to_onecw};
use crate::pack_ops::f32_to_fp8_e4m3;

#[test]
fn pack_synthetic_gemma4_26b_a4b_moe_3d_and_k_eq_v_tp2() {
    let tmp = TempTestDir::new("26b_a4b_moe_tp2");
    let model_dir = tmp.path().join("hf_moe");
    let out_dir = tmp.path().join("packed_moe_tp2");
    fs::create_dir_all(&model_dir).expect("mkdir hf_moe");

    let vocab = 64usize;
    let hidden = 32usize;
    let num_heads = 4usize;
    let num_kv = 2usize;
    let head_dim = 8usize;
    let global_head_dim = 16usize;
    let dense_inter = 16usize;
    let moe_inter = 16usize;
    let num_experts = 4usize;

    let cfg = json!({
        "architectures": ["Gemma4ForConditionalGeneration"],
        "model_type": "gemma4",
        "text_config": {
            "model_type": "gemma4_text",
            "vocab_size": vocab,
            "hidden_size": hidden,
            "num_hidden_layers": 2,
            "num_attention_heads": num_heads,
            "num_key_value_heads": num_kv,
            "num_global_key_value_heads": num_kv,
            "head_dim": head_dim,
            "global_head_dim": global_head_dim,
            "intermediate_size": dense_inter,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": true,
            "sliding_window": 1024,
            "layer_types": ["sliding_attention", "full_attention"],
            "attention_k_eq_v": true,
            "enable_moe_block": true,
            "num_experts": num_experts,
            "top_k_experts": 2,
            "moe_intermediate_size": moe_inter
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
        0.5,
    );
    push_f16(&mut tensors, format!("{p}.norm.weight"), vec![hidden], 1.0);

    let pes = [1.0f32, 2.0, 0.5, 4.0];
    for i in 0..2 {
        let lp = format!("{p}.layers.{i}");
        let is_full = i == 1;
        let hd = if is_full { global_head_dim } else { head_dim };
        for suf in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
            "post_feedforward_layernorm_1.weight",
            "pre_feedforward_layernorm_2.weight",
            "post_feedforward_layernorm_2.weight",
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
            format!("{lp}.self_attn.k_norm.weight"),
            vec![hd],
            1.0,
        );
        push_f16(
            &mut tensors,
            format!("{lp}.self_attn.q_proj.weight"),
            vec![num_heads * hd, hidden],
            0.1,
        );
        push_f16(
            &mut tensors,
            format!("{lp}.self_attn.k_proj.weight"),
            vec![num_kv * hd, hidden],
            0.1,
        );
        if !is_full {
            // `attention_k_eq_v = true`: full_attention layer has NO `v_proj` in checkpoint!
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
            vec![dense_inter, hidden],
            0.2,
        );
        push_f16(
            &mut tensors,
            format!("{lp}.mlp.up_proj.weight"),
            vec![dense_inter, hidden],
            0.2,
        );
        push_f16(
            &mut tensors,
            format!("{lp}.mlp.down_proj.weight"),
            vec![hidden, dense_inter],
            0.2,
        );

        // Gemma 4 router + 3D stacked experts
        push_f16(
            &mut tensors,
            format!("{lp}.router.scale"),
            vec![hidden],
            1.0,
        );
        push_f16(
            &mut tensors,
            format!("{lp}.router.proj.weight"),
            vec![num_experts, hidden],
            0.1,
        );
        push_f32(
            &mut tensors,
            format!("{lp}.router.per_expert_scale"),
            vec![num_experts],
            &pes,
        );
        push_f16(
            &mut tensors,
            format!("{lp}.experts.gate_up_proj"),
            vec![num_experts, 2 * moe_inter, hidden],
            0.25,
        );
        push_f16(
            &mut tensors,
            format!("{lp}.experts.down_proj"),
            vec![num_experts, hidden, moe_inter],
            1.0,
        );
    }

    write_safetensors(&model_dir.join("model.safetensors"), &tensors);

    let opts = Gemma4PackOptions {
        tp_size: 2,
        dedup_replicated: true,
        prepack_qpn2: true,
        fold_per_expert_scale: true,
    };
    pack_gemma4_to_onecw(&model_dir, &out_dir, &opts).expect("pack MoE TP=2");

    let r0 = OnecwFile::open(&out_dir.join("rank0.1cw")).expect("open rank0");
    let r1 = OnecwFile::open(&out_dir.join("rank1.1cw")).expect("open rank1");

    // Sliding layer 0 has v_proj; full layer 1 (k_eq_v) omits v_proj cleanly
    assert!(r0.has_tensor("layers.0.self_attn.v_proj.weight"));
    assert!(!r0.has_tensor("layers.1.self_attn.v_proj.weight"));
    assert!(r0.has_tensor("layers.1.self_attn.k_proj.weight"));

    // Sharded MoE shapes: inter_local = 16 / 2 = 8
    assert_eq!(
        r0.tensor("layers.0.moe.experts.w13.weight")
            .expect("w13")
            .shape,
        vec![
            num_experts as i64,
            (2 * (moe_inter / 2)) as i64,
            hidden as i64
        ]
    );
    assert_eq!(
        r1.tensor("layers.0.moe.experts.w2.weight")
            .expect("w2")
            .shape,
        vec![num_experts as i64, hidden as i64, (moe_inter / 2) as i64]
    );
    // Raw `moe.per_expert_scale` preserved AND folded numerically into `w2.weight`!
    assert!(r0.has_tensor("layers.0.moe.per_expert_scale"));
    let w2_bytes = r0
        .read_tensor_bytes("layers.0.moe.experts.w2.weight")
        .expect("read w2")
        .expect("w2 bytes");
    let exp_bytes = hidden * (moe_inter / 2) * 2;
    for (e, &expected_scale) in pes.iter().enumerate() {
        let h = u16::from_le_bytes([w2_bytes[e * exp_bytes], w2_bytes[e * exp_bytes + 1]]);
        assert!(
            (f16_to_f32(h) - expected_scale).abs() < 1e-2,
            "expert {e} folded w2 mismatch: got {}, expected {expected_scale}",
            f16_to_f32(h)
        );
    }
}

#[test]
fn pack_synthetic_gemma4_moe_fp8_per_expert_2d_tp2() {
    let tmp = TempTestDir::new("26b_fp8_2d_tp2");
    let model_dir = tmp.path().join("hf_fp8");
    let out_dir = tmp.path().join("packed_fp8_tp2");
    fs::create_dir_all(&model_dir).expect("mkdir hf_fp8");

    let vocab = 32usize;
    let hidden = 32usize;
    let num_heads = 2usize;
    let num_kv = 2usize;
    let head_dim = 16usize;
    let dense_inter = 32usize;
    let moe_inter = 32usize;
    let num_experts = 2usize;

    let cfg = json!({
        "architectures": ["Gemma4ForCausalLM"],
        "model_type": "gemma4_text",
        "vocab_size": vocab,
        "hidden_size": hidden,
        "num_hidden_layers": 1,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv,
        "head_dim": head_dim,
        "intermediate_size": dense_inter,
        "tie_word_embeddings": true,
        "layer_types": ["full_attention"],
        "enable_moe_block": true,
        "num_experts": num_experts,
        "top_k_experts": 2,
        "moe_intermediate_size": moe_inter
    });
    fs::write(
        model_dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg).expect("cfg json"),
    )
    .expect("write config.json");

    let mut tensors = Vec::new();
    push_f16(
        &mut tensors,
        "model.embed_tokens.weight",
        vec![vocab, hidden],
        0.5,
    );
    push_f16(&mut tensors, "model.norm.weight", vec![hidden], 1.0);
    for suf in [
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "pre_feedforward_layernorm.weight",
        "post_feedforward_layernorm.weight",
        "post_feedforward_layernorm_1.weight",
        "pre_feedforward_layernorm_2.weight",
        "post_feedforward_layernorm_2.weight",
    ] {
        push_f16(
            &mut tensors,
            format!("model.layers.0.{suf}"),
            vec![hidden],
            1.0,
        );
    }
    push_f16(
        &mut tensors,
        "model.layers.0.self_attn.q_norm.weight",
        vec![head_dim],
        1.0,
    );
    push_f16(
        &mut tensors,
        "model.layers.0.self_attn.k_norm.weight",
        vec![head_dim],
        1.0,
    );
    push_f16(
        &mut tensors,
        "model.layers.0.self_attn.q_proj.weight",
        vec![num_heads * head_dim, hidden],
        0.1,
    );
    push_f16(
        &mut tensors,
        "model.layers.0.self_attn.k_proj.weight",
        vec![num_kv * head_dim, hidden],
        0.1,
    );
    push_f16(
        &mut tensors,
        "model.layers.0.self_attn.v_proj.weight",
        vec![num_kv * head_dim, hidden],
        0.1,
    );
    push_f16(
        &mut tensors,
        "model.layers.0.self_attn.o_proj.weight",
        vec![hidden, num_heads * head_dim],
        0.1,
    );
    push_f16(
        &mut tensors,
        "model.layers.0.mlp.gate_proj.weight",
        vec![dense_inter, hidden],
        0.1,
    );
    push_f16(
        &mut tensors,
        "model.layers.0.mlp.up_proj.weight",
        vec![dense_inter, hidden],
        0.1,
    );
    push_f16(
        &mut tensors,
        "model.layers.0.mlp.down_proj.weight",
        vec![hidden, dense_inter],
        0.1,
    );
    push_f16(
        &mut tensors,
        "model.layers.0.router.scale",
        vec![hidden],
        1.0,
    );
    push_f16(
        &mut tensors,
        "model.layers.0.router.proj.weight",
        vec![num_experts, hidden],
        0.1,
    );
    push_f32(
        &mut tensors,
        "model.layers.0.moe.per_expert_scale",
        vec![num_experts],
        &[1.5, 3.0],
    );

    let one_fp8 = f32_to_fp8_e4m3(1.0);
    for e in 0..num_experts {
        for proj in ["gate_proj", "up_proj"] {
            tensors.push(StEntry {
                name: format!("model.layers.0.experts.{e}.{proj}.weight"),
                dtype: "F8_E4M3",
                shape: vec![moe_inter, hidden],
                data: vec![one_fp8; moe_inter * hidden],
            });
            push_f32(
                &mut tensors,
                format!("model.layers.0.experts.{e}.{proj}.weight_scale_inv"),
                vec![2, 1],
                &[0.5, 0.5],
            );
        }
        tensors.push(StEntry {
            name: format!("model.layers.0.experts.{e}.down_proj.weight"),
            dtype: "F8_E4M3",
            shape: vec![hidden, moe_inter],
            data: vec![one_fp8; hidden * moe_inter],
        });
        push_f32(
            &mut tensors,
            format!("model.layers.0.experts.{e}.down_proj.weight_scale_inv"),
            vec![1, 2],
            &[0.25, 0.25],
        );
    }

    write_safetensors(&model_dir.join("model.safetensors"), &tensors);

    let opts = Gemma4PackOptions {
        tp_size: 2,
        dedup_replicated: true,
        prepack_qpn2: true,
        fold_per_expert_scale: true,
    };
    pack_gemma4_to_onecw(&model_dir, &out_dir, &opts).expect("pack FP8 2D MoE TP=2");

    let r0 = OnecwFile::open(&out_dir.join("rank0.1cw")).expect("open rank0");
    assert_eq!(
        r0.tensor("layers.0.moe.experts.w13.weight")
            .expect("w13")
            .dtype,
        "fp8_e4m3"
    );
    assert_eq!(
        r0.tensor("layers.0.moe.experts.w2.weight_scale_inv")
            .expect("w2_s")
            .shape,
        vec![num_experts as i64, 1, 1]
    );
    let w2_s = r0
        .read_tensor_bytes("layers.0.moe.experts.w2.weight_scale_inv")
        .expect("read w2_s")
        .expect("w2_s bytes");
    let s0 = f32::from_le_bytes([w2_s[0], w2_s[1], w2_s[2], w2_s[3]]);
    let s1 = f32::from_le_bytes([w2_s[4], w2_s[5], w2_s[6], w2_s[7]]);
    assert!((s0 - 0.375).abs() < 1e-6); // 0.25 * 1.5
    assert!((s1 - 0.75).abs() < 1e-6); // 0.25 * 3.0
}

#[allow(clippy::too_many_arguments)]
fn push_gemma4_base_layer(
    tensors: &mut Vec<StEntry>,
    vocab: usize,
    hidden: usize,
    num_heads: usize,
    num_kv: usize,
    head_dim: usize,
    dense_inter: usize,
    num_experts: usize,
    pes: &[f32],
) {
    push_f16(
        tensors,
        "model.embed_tokens.weight",
        vec![vocab, hidden],
        0.5,
    );
    push_f16(tensors, "model.norm.weight", vec![hidden], 1.0);
    for suf in [
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "pre_feedforward_layernorm.weight",
        "post_feedforward_layernorm.weight",
        "post_feedforward_layernorm_1.weight",
        "pre_feedforward_layernorm_2.weight",
        "post_feedforward_layernorm_2.weight",
    ] {
        push_f16(tensors, format!("model.layers.0.{suf}"), vec![hidden], 1.0);
    }
    push_f16(
        tensors,
        "model.layers.0.self_attn.q_norm.weight",
        vec![head_dim],
        1.0,
    );
    push_f16(
        tensors,
        "model.layers.0.self_attn.k_norm.weight",
        vec![head_dim],
        1.0,
    );
    push_f16(
        tensors,
        "model.layers.0.self_attn.q_proj.weight",
        vec![num_heads * head_dim, hidden],
        0.1,
    );
    push_f16(
        tensors,
        "model.layers.0.self_attn.k_proj.weight",
        vec![num_kv * head_dim, hidden],
        0.1,
    );
    push_f16(
        tensors,
        "model.layers.0.self_attn.v_proj.weight",
        vec![num_kv * head_dim, hidden],
        0.1,
    );
    push_f16(
        tensors,
        "model.layers.0.self_attn.o_proj.weight",
        vec![hidden, num_heads * head_dim],
        0.1,
    );
    push_f16(
        tensors,
        "model.layers.0.mlp.gate_proj.weight",
        vec![dense_inter, hidden],
        0.1,
    );
    push_f16(
        tensors,
        "model.layers.0.mlp.up_proj.weight",
        vec![dense_inter, hidden],
        0.1,
    );
    push_f16(
        tensors,
        "model.layers.0.mlp.down_proj.weight",
        vec![hidden, dense_inter],
        0.1,
    );
    push_f16(tensors, "model.layers.0.router.scale", vec![hidden], 1.0);
    push_f16(
        tensors,
        "model.layers.0.router.proj.weight",
        vec![num_experts, hidden],
        0.1,
    );
    push_f32(
        tensors,
        "model.layers.0.moe.per_expert_scale",
        vec![num_experts],
        pes,
    );
}

#[test]
fn gemma4_3d_fp8_moe_non_divisible_tp_falls_back_to_fp16() {
    let tmp = TempTestDir::new("g4_3d_fp8_fb");
    let (mdir, odir) = (tmp.path().join("hf"), tmp.path().join("out"));
    fs::create_dir_all(&mdir).unwrap();
    let (vocab, hidden, num_heads, num_kv, head_dim, dense_inter, moe_inter, e_cnt) =
        (32, 16, 4, 2, 8, 16, 16, 2);
    let cfg = json!({
        "architectures": ["Gemma4ForCausalLM"], "model_type": "gemma4_text",
        "vocab_size": vocab, "hidden_size": hidden, "num_hidden_layers": 1,
        "num_attention_heads": num_heads, "num_key_value_heads": num_kv, "head_dim": head_dim,
        "intermediate_size": dense_inter, "tie_word_embeddings": true,
        "layer_types": ["full_attention"], "enable_moe_block": true,
        "num_experts": e_cnt, "top_k_experts": 1, "moe_intermediate_size": moe_inter
    });
    fs::write(mdir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    let mut tensors = Vec::new();
    push_gemma4_base_layer(
        &mut tensors,
        vocab,
        hidden,
        num_heads,
        num_kv,
        head_dim,
        dense_inter,
        e_cnt,
        &[2.0, 4.0],
    );
    let one_fp8 = f32_to_fp8_e4m3(1.0);
    // gsr = 2 (NOT divisible by 2*tp = 4!) and dsc = 1 (NOT divisible by tp = 2!) -> FP16 fallback.
    tensors.push(StEntry {
        name: "model.layers.0.experts.gate_up_proj".into(),
        dtype: "F8_E4M3",
        shape: vec![e_cnt, 2 * moe_inter, hidden],
        data: vec![one_fp8; e_cnt * 2 * moe_inter * hidden],
    });
    push_f32(
        &mut tensors,
        "model.layers.0.experts.gate_up_proj_scale_inv",
        vec![e_cnt, 2, 1],
        &[0.5, 1.5, 2.0, 3.0],
    );
    tensors.push(StEntry {
        name: "model.layers.0.experts.down_proj".into(),
        dtype: "F8_E4M3",
        shape: vec![e_cnt, hidden, moe_inter],
        data: vec![one_fp8; e_cnt * hidden * moe_inter],
    });
    push_f32(
        &mut tensors,
        "model.layers.0.experts.down_proj_scale_inv",
        vec![e_cnt, 1, 1],
        &[0.25, 0.5],
    );
    write_safetensors(&mdir.join("model.safetensors"), &tensors);
    let opts = Gemma4PackOptions {
        tp_size: 2,
        dedup_replicated: true,
        prepack_qpn2: false,
        fold_per_expert_scale: true,
    };
    pack_gemma4_to_onecw(&mdir, &odir, &opts).unwrap();
    let r0 = OnecwFile::open(&odir.join("rank0.1cw")).unwrap();
    assert_eq!(
        r0.tensor("layers.0.moe.experts.w13.weight").unwrap().dtype,
        "fp16"
    );
    assert!(!r0.has_tensor("layers.0.moe.experts.w13.weight_scale_inv"));
    let w13 = r0
        .read_tensor_bytes("layers.0.moe.experts.w13.weight")
        .unwrap()
        .unwrap();
    let w2 = r0
        .read_tensor_bytes("layers.0.moe.experts.w2.weight")
        .unwrap()
        .unwrap();
    assert_eq!(f16_to_f32(u16::from_le_bytes([w13[0], w13[1]])), 0.5);
    assert_eq!(f16_to_f32(u16::from_le_bytes([w2[0], w2[1]])), 0.5); // 0.25 * pes[0]=2.0
}

#[test]
fn gemma4_nvfp4_moe_requires_q_both_matching_layout() {
    let tmp = TempTestDir::new("g4_nvfp4_qboth");
    let (mdir, odir) = (tmp.path().join("hf"), tmp.path().join("out"));
    fs::create_dir_all(&mdir).unwrap();
    // hidden=48 (div by 16, NOT 32), moe_inter=32, tp=2 -> il=16: q13!=q2 -> both stay nvfp4_raw.
    let (vocab, hidden, num_heads, num_kv, head_dim, dense_inter, moe_inter, e_cnt) =
        (32, 48, 4, 2, 16, 32, 32, 2);
    let cfg = json!({
        "architectures": ["Gemma4ForCausalLM"], "model_type": "gemma4_text",
        "vocab_size": vocab, "hidden_size": hidden, "num_hidden_layers": 1,
        "num_attention_heads": num_heads, "num_key_value_heads": num_kv, "head_dim": head_dim,
        "intermediate_size": dense_inter, "tie_word_embeddings": true,
        "layer_types": ["full_attention"], "enable_moe_block": true,
        "num_experts": e_cnt, "top_k_experts": 1, "moe_intermediate_size": moe_inter
    });
    fs::write(mdir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    let mut tensors = Vec::new();
    push_gemma4_base_layer(
        &mut tensors,
        vocab,
        hidden,
        num_heads,
        num_kv,
        head_dim,
        dense_inter,
        e_cnt,
        &[1.0, 1.0],
    );
    let one_fp8 = f32_to_fp8_e4m3(1.0);
    for e in 0..e_cnt {
        for proj in ["gate_proj", "up_proj"] {
            tensors.push(StEntry {
                name: format!("model.layers.0.experts.{e}.{proj}.weight_packed"),
                dtype: "U8",
                shape: vec![moe_inter, hidden / 2],
                data: vec![0x22u8; moe_inter * (hidden / 2)],
            });
            tensors.push(StEntry {
                name: format!("model.layers.0.experts.{e}.{proj}.weight_scale"),
                dtype: "F8_E4M3",
                shape: vec![moe_inter, hidden / 16],
                data: vec![one_fp8; moe_inter * (hidden / 16)],
            });
            push_f32(
                &mut tensors,
                format!("model.layers.0.experts.{e}.{proj}.weight_global_scale"),
                vec![1],
                &[1.0],
            );
        }
        tensors.push(StEntry {
            name: format!("model.layers.0.experts.{e}.down_proj.weight_packed"),
            dtype: "U8",
            shape: vec![hidden, moe_inter / 2],
            data: vec![0x22u8; hidden * (moe_inter / 2)],
        });
        tensors.push(StEntry {
            name: format!("model.layers.0.experts.{e}.down_proj.weight_scale"),
            dtype: "F8_E4M3",
            shape: vec![hidden, moe_inter / 16],
            data: vec![one_fp8; hidden * (moe_inter / 16)],
        });
        push_f32(
            &mut tensors,
            format!("model.layers.0.experts.{e}.down_proj.weight_global_scale"),
            vec![1],
            &[1.0],
        );
    }
    write_safetensors(&mdir.join("model.safetensors"), &tensors);
    let opts = Gemma4PackOptions {
        tp_size: 2,
        dedup_replicated: true,
        prepack_qpn2: true,
        fold_per_expert_scale: true,
    };
    pack_gemma4_to_onecw(&mdir, &odir, &opts).unwrap();
    let r0 = OnecwFile::open(&odir.join("rank0.1cw")).unwrap();
    assert_eq!(
        r0.tensor("layers.0.moe.experts.w13.weight_packed")
            .unwrap()
            .layout,
        "nvfp4_raw"
    );
    assert_eq!(
        r0.tensor("layers.0.moe.experts.w2.weight_packed")
            .unwrap()
            .layout,
        "nvfp4_raw"
    );
}
