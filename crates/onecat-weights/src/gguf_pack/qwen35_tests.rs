// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.4 — Qwen3.5 GDN head-major untiling, BF16, Q+Gate & Gemma norm GGUF pack tests.

use super::*;

fn encode_iq4_xs_const_block(d_f32: f32, nib: u8) -> [u8; 136] {
    let mut blk = [0u8; 136];
    blk[0..2].copy_from_slice(&f32_to_f16(d_f32).to_le_bytes());
    // scale = 33 -> ls - 32 = +1 for all 8 sub-blocks
    blk[2..4].copy_from_slice(&0xAAAAu16.to_le_bytes());
    blk[4..8].fill(0x11);
    blk[8..136].fill((nib & 0x0F) | ((nib & 0x0F) << 4));
    blk
}

#[test]
fn qwen35_gguf_packs_gdn_head_untiling_bf16_qgate_and_gemma_norms() {
    let tmp = TempDirGuard::new("qwen35_gdn_untile");
    let gguf_path = tmp.0.join("tiny-qwen35.gguf");
    let out_dir = tmp.0.join("packed");

    // 2-layer Qwen3.5 dense (layer 0 = GDN with k_heads=2, v_heads=6, repeat=3, v_dim=128;
    // layer 1 = Full Attn with Q+Gate + mixed IQ2_XS/IQ2_XXS MLP), TP=2.
    let (h, k_heads, v_heads, k_dim, v_dim) = (256usize, 2usize, 6usize, 16usize, 128usize);
    let (q_tot, v_tot) = (k_heads * k_dim, v_heads * v_dim); // 32, 768
    let kvs = vec![
        ("general.architecture", 8, str_val("qwen35")),
        ("general.alignment", 4, 32u32.to_le_bytes().to_vec()),
        (
            "qwen35.embedding_length",
            4,
            (h as u32).to_le_bytes().to_vec(),
        ),
        ("qwen35.block_count", 4, 2u32.to_le_bytes().to_vec()),
        (
            "qwen35.attention.head_count",
            4,
            4u32.to_le_bytes().to_vec(),
        ),
        (
            "qwen35.attention.head_count_kv",
            4,
            2u32.to_le_bytes().to_vec(),
        ),
        (
            "qwen35.attention.key_length",
            4,
            16u32.to_le_bytes().to_vec(),
        ),
        (
            "qwen35.feed_forward_length",
            4,
            (h as u32).to_le_bytes().to_vec(),
        ),
        ("qwen35.ssm.conv_kernel", 4, 4u32.to_le_bytes().to_vec()),
        (
            "qwen35.ssm.state_size",
            4,
            (k_dim as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen35.ssm.group_count",
            4,
            (k_heads as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen35.ssm.time_step_rank",
            4,
            (v_heads as u32).to_le_bytes().to_vec(),
        ),
        (
            "qwen35.ssm.inner_size",
            4,
            (v_tot as u32).to_le_bytes().to_vec(),
        ),
    ];

    let norm_h_plus1 = f32_vec_bytes(&[1.75; 256]);
    let norm_16_plus1 = f32_vec_bytes(&[2.25; 16]);
    let ssm_norm = f32_vec_bytes(&[0.875; 128]);
    let embed_iq2s = vec![0u8; 8 * 82]; // [8, 256] IQ2_S
    let out_q4k = vec![0u8; 8 * 144]; // [8, 256] Q4_K

    // Tag each row of attn_qkv (IQ4_XS, 136B/row) & attn_gate with its head index in byte 8.
    let mut qkv_iq4xs = vec![0u8; (2 * q_tot + v_tot) * 136];
    for r in 0..(2 * q_tot) {
        qkv_iq4xs[r * 136 + 8] = (0xA0 + (r / k_dim)) as u8;
    }
    for vh in 0..v_heads {
        for d in 0..v_dim {
            qkv_iq4xs[(2 * q_tot + vh * v_dim + d) * 136 + 8] = (0x10 + vh) as u8;
        }
    }
    let mut gate_iq4xs = vec![0u8; v_tot * 136];
    for vh in 0..v_heads {
        for d in 0..v_dim {
            gate_iq4xs[(vh * v_dim + d) * 136 + 8] = (0x20 + vh) as u8;
        }
    }
    // BF16 ssm_alpha / ssm_beta: row vh filled with (vh + 1) as BF16.
    let make_bf16_rows = |bias: f32| -> Vec<u8> {
        let mut out = Vec::with_capacity(v_heads * h * 2);
        for vh in 0..v_heads {
            let bf = (((vh as f32 + bias).to_bits()) >> 16) as u16;
            for _ in 0..h {
                out.extend_from_slice(&bf.to_le_bytes());
            }
        }
        out
    };
    let ssm_alpha_bf16 = make_bf16_rows(1.0);
    let ssm_beta_bf16 = make_bf16_rows(10.0);

    // conv1d [2*q_tot + v_tot, 4] F32: Q/K tagged with 100+row, V head vh tagged with vh+1.
    let mut conv_vals = Vec::with_capacity((2 * q_tot + v_tot) * 4);
    for r in 0..(2 * q_tot) {
        conv_vals.extend([100.0 + r as f32; 4]);
    }
    for vh in 0..v_heads {
        for _ in 0..v_dim {
            conv_vals.extend([(vh + 1) as f32; 4]);
        }
    }
    let conv_f32 = f32_vec_bytes(&conv_vals);

    // ssm_a = -exp([0..6]), dt_bias = [10..16] in tiled order [repeat=3, k_heads=2].
    let ssm_a = f32_vec_bytes(&(0..6).map(|i| -(i as f32).exp()).collect::<Vec<_>>());
    let dt_bias = f32_vec_bytes(&[10.0, 11.0, 12.0, 13.0, 14.0, 15.0]);

    // ssm_out [256, 768] IQ4_XS: 3 blocks per row; each half-block (128 elems) = 1 value head.
    let mut ssm_out_iq4xs = Vec::with_capacity(h * 3 * 136);
    for _ in 0..h {
        for blk_idx in 0..3usize {
            let mut blk = encode_iq4_xs_const_block(0.5, 8);
            let d = (blk_idx + 1) as f32;
            blk[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
            for ib in 0..4 {
                blk[8 + 16 * ib..8 + 16 * (ib + 1)].fill(9 | (9 << 4));
            }
            for ib in 4..8 {
                blk[8 + 16 * ib..8 + 16 * (ib + 1)].fill(10 | (10 << 4));
            }
            ssm_out_iq4xs.extend_from_slice(&blk);
        }
    }

    // Layer 1 Full-Attn Q+Gate (4 heads * 16 * 2 = 128 rows, IQ2_XXS 66B/row): tag Q vs Gate rows.
    let mut attn_q_iq2xxs = vec![0u8; 128 * 66];
    for head in 0..4usize {
        for d in 0..16usize {
            attn_q_iq2xxs[(head * 32 + d) * 66 + 2] = (0x40 + head) as u8;
            attn_q_iq2xxs[(head * 32 + 16 + d) * 66 + 2] = (0x80 + head) as u8;
        }
    }
    let kv_iq3s = vec![0x33u8; 32 * 110];
    let o_f16 = vec![0u8; h * 64 * 2];
    let mlp_gate_iq2xs = vec![0x55u8; h * 74];
    let mlp_up_iq2xxs = vec![0x66u8; h * 66];
    let mlp_down_iq2s = vec![0x77u8; h * 82];

    let specs: Vec<(&str, &[u64], u32, &[u8])> = vec![
        ("token_embd.weight", &[256, 8], 22, &embed_iq2s),
        ("output.weight", &[256, 8], 12, &out_q4k),
        ("output_norm.weight", &[256], 0, &norm_h_plus1),
        ("blk.0.attn_norm.weight", &[256], 0, &norm_h_plus1),
        ("blk.0.post_attention_norm.weight", &[256], 0, &norm_h_plus1),
        ("blk.0.attn_qkv.weight", &[256, 832], 23, &qkv_iq4xs),
        ("blk.0.attn_gate.weight", &[256, 768], 23, &gate_iq4xs),
        ("blk.0.ssm_alpha.weight", &[256, 6], 30, &ssm_alpha_bf16),
        ("blk.0.ssm_beta.weight", &[256, 6], 30, &ssm_beta_bf16),
        ("blk.0.ssm_conv1d.weight", &[4, 832], 0, &conv_f32),
        ("blk.0.ssm_norm.weight", &[128], 0, &ssm_norm),
        ("blk.0.ssm_a", &[6], 0, &ssm_a),
        ("blk.0.ssm_dt.bias", &[6], 0, &dt_bias),
        ("blk.0.ssm_out.weight", &[768, 256], 23, &ssm_out_iq4xs),
        ("blk.0.ffn_gate.weight", &[256, 256], 17, &mlp_gate_iq2xs),
        ("blk.0.ffn_up.weight", &[256, 256], 16, &mlp_up_iq2xxs),
        ("blk.0.ffn_down.weight", &[256, 256], 22, &mlp_down_iq2s),
        ("blk.1.attn_norm.weight", &[256], 0, &norm_h_plus1),
        ("blk.1.post_attention_norm.weight", &[256], 0, &norm_h_plus1),
        ("blk.1.attn_q_norm.weight", &[16], 0, &norm_16_plus1),
        ("blk.1.attn_k_norm.weight", &[16], 0, &norm_16_plus1),
        ("blk.1.attn_q.weight", &[256, 128], 16, &attn_q_iq2xxs),
        ("blk.1.attn_k.weight", &[256, 32], 21, &kv_iq3s),
        ("blk.1.attn_v.weight", &[256, 32], 21, &kv_iq3s),
        ("blk.1.attn_output.weight", &[64, 256], 1, &o_f16),
        ("blk.1.ffn_gate.weight", &[256, 256], 17, &mlp_gate_iq2xs),
        ("blk.1.ffn_up.weight", &[256, 256], 16, &mlp_up_iq2xxs),
        ("blk.1.ffn_down.weight", &[256, 256], 22, &mlp_down_iq2s),
    ];
    write_gguf(&gguf_path, &kvs, &specs);

    pack_gguf_to_onecw(&gguf_path, &out_dir, 2, 1, true).unwrap();
    let f0 = OnecwFile::open(&out_dir.join("rank0.1cw")).unwrap();
    let f1 = OnecwFile::open(&out_dir.join("rank1.1cw")).unwrap();

    // 1. Native IQ4_XS preserved for in_proj_qkv & in_proj_z, with untiled V heads:
    //    rank 0 (g=0) owns tiled heads [0, 2, 4]; rank 1 (g=1) owns tiled heads [1, 3, 5].
    for (f, exp_v) in [(&f0, [0usize, 2, 4]), (&f1, [1usize, 3, 5])] {
        let qkv_m = f.tensor("layers.0.linear_attn.in_proj_qkv.weight").unwrap();
        assert_eq!(
            (qkv_m.dtype.as_str(), qkv_m.layout.as_str()),
            ("gguf_iq4_xs", "gguf_native")
        );
        let qkv_b = f
            .read_tensor_bytes("layers.0.linear_attn.in_proj_qkv.weight")
            .unwrap()
            .unwrap();
        let z_b = f
            .read_tensor_bytes("layers.0.linear_attn.in_proj_z.weight")
            .unwrap()
            .unwrap();
        for (slot, &vh) in exp_v.iter().enumerate() {
            assert_eq!(qkv_b[(32 + slot * v_dim) * 136 + 8], (0x10 + vh) as u8);
            assert_eq!(z_b[(slot * v_dim) * 136 + 8], (0x20 + vh) as u8);
        }

        // BF16 -> FP16 untiled in_proj_a & in_proj_b
        let a_b = f
            .read_tensor_bytes("layers.0.linear_attn.in_proj_a.weight")
            .unwrap()
            .unwrap();
        let b_b = f
            .read_tensor_bytes("layers.0.linear_attn.in_proj_b.weight")
            .unwrap()
            .unwrap();
        for (slot, &vh) in exp_v.iter().enumerate() {
            let av = f16_to_f32(u16::from_le_bytes([
                a_b[slot * h * 2],
                a_b[slot * h * 2 + 1],
            ]));
            let bv = f16_to_f32(u16::from_le_bytes([
                b_b[slot * h * 2],
                b_b[slot * h * 2 + 1],
            ]));
            assert!((av - (vh as f32 + 1.0)).abs() < 1e-3);
            assert!((bv - (vh as f32 + 10.0)).abs() < 1e-3);
        }

        // conv1d V-part untiled
        let c_b = f
            .read_tensor_bytes("layers.0.linear_attn.conv1d.weight")
            .unwrap()
            .unwrap();
        for (slot, &vh) in exp_v.iter().enumerate() {
            let off = (32 + slot * v_dim) * 4 * 2;
            let cv = f16_to_f32(u16::from_le_bytes([c_b[off], c_b[off + 1]]));
            assert!((cv - (vh as f32 + 1.0)).abs() < 1e-3);
        }

        // A_log & dt_bias untiled
        let al = f
            .read_tensor_bytes("layers.0.linear_attn.A_log")
            .unwrap()
            .unwrap();
        let dt = f
            .read_tensor_bytes("layers.0.linear_attn.dt_bias")
            .unwrap()
            .unwrap();
        for (slot, &vh) in exp_v.iter().enumerate() {
            let a_v = f32::from_le_bytes(al[slot * 4..slot * 4 + 4].try_into().unwrap());
            let d_v = f32::from_le_bytes(dt[slot * 4..slot * 4 + 4].try_into().unwrap());
            assert!((a_v - vh as f32).abs() < 1e-4);
            assert!((d_v - (10.0 + vh as f32)).abs() < 1e-4);
        }

        // out_proj (IQ4_XS blk=256 > v_dim=128) untiled to FP16 [256, 384]
        let om = f.tensor("layers.0.linear_attn.out_proj.weight").unwrap();
        assert_eq!(
            (om.dtype.as_str(), om.shape.as_slice()),
            ("fp16", &[256, 384][..])
        );
        let ob = f
            .read_tensor_bytes("layers.0.linear_attn.out_proj.weight")
            .unwrap()
            .unwrap();
        for (slot, &vh) in exp_v.iter().enumerate() {
            let expected = ((vh / 2 + 1) as f32) * (if vh % 2 == 0 { 13.0 } else { 25.0 });
            let off = (slot * v_dim) * 2;
            let got = f16_to_f32(u16::from_le_bytes([ob[off], ob[off + 1]]));
            assert!(
                (got - expected).abs() < 1e-2,
                "vh={vh} got={got} exp={expected}"
            );
        }
    }

    // 2. Gemma 1+w subtracted on norms, NOT on ssm_norm; deinterleaved Q+Gate stays native IQ2_XXS.
    let read_h0 = |name: &str| {
        let b = f0.read_tensor_bytes(name).unwrap().unwrap();
        f16_to_f32(u16::from_le_bytes([b[0], b[1]]))
    };
    assert!((read_h0("norm.weight") - 0.75).abs() < 1e-3);
    assert!((read_h0("layers.0.input_layernorm.weight") - 0.75).abs() < 1e-3);
    assert!((read_h0("layers.0.post_attention_layernorm.weight") - 0.75).abs() < 1e-3);
    assert!((read_h0("layers.1.self_attn.q_norm.weight") - 1.25).abs() < 1e-3);
    assert!((read_h0("layers.1.self_attn.k_norm.weight") - 1.25).abs() < 1e-3);
    assert!((read_h0("layers.0.linear_attn.norm.weight") - 0.875).abs() < 1e-3);

    let q1_b = f1
        .read_tensor_bytes("layers.1.self_attn.q_proj.weight")
        .unwrap()
        .unwrap();
    let g1_b = f1
        .read_tensor_bytes("layers.1.self_attn.q_gate_proj.weight")
        .unwrap()
        .unwrap();
    assert_eq!(
        f1.tensor("layers.1.self_attn.q_proj.weight").unwrap().dtype,
        "gguf_iq2_xxs"
    );
    assert_eq!((q1_b[2], q1_b[16 * 66 + 2]), (0x42, 0x43));
    assert_eq!((g1_b[2], g1_b[16 * 66 + 2]), (0x82, 0x83));
    assert_eq!(
        f0.tensor("layers.0.mlp.gate_proj.weight").unwrap().dtype,
        "gguf_iq2_xs"
    );
    assert_eq!(
        f0.tensor("layers.0.mlp.up_proj.weight").unwrap().dtype,
        "gguf_iq2_xxs"
    );
    assert_eq!(f0.tensor("lm_head.weight").unwrap().dtype, "gguf_q4_k");
}
