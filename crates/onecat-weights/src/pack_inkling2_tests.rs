// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Unit tests for Inkling-2-Mini pure-Rust `.1cw` packing (TP1/TP2/TP4, NVFP4, MXFP8, AttnRes, Vision, DSpark-7).

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Value, json};

use super::*;
use crate::gguf_dequant::f16_to_f32;
use crate::onecw_writer::OnecwFile;

struct TmpGuard(PathBuf);
impl TmpGuard {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "onecat_ink2_{tag}_{}_{}",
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

fn write_st(path: &Path, items: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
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

/// Builds a synthetic Inkling-2-Mini checkpoint with 2 layers (layer 0 local, layer 1 global),
/// 8-block AttnRes queries, Relative-Bias Attention + K/V/post short-convs, 4-expert NVFP4 or
/// MXFP8 MoE, and optional `mtp.safetensors` DSpark-7 + Markov head.
fn write_synthetic_inkling2(dir: &Path, use_mxfp8: bool, with_dspark: bool) {
    fs::create_dir_all(dir).unwrap();
    let (h, vocab, hq, hkv, d, d_rel, rel_ext, e, inter) = (
        32usize, 16usize, 4usize, 4usize, 8usize, 4usize, 8usize, 4usize, 64usize,
    );
    let cfg = json!({
        "architectures": ["Inkling2ForConditionalGeneration"],
        "text_config": {
            "hidden_size": h,
            "vocab_size": vocab,
            "padded_vocab_size": vocab,
            "num_hidden_layers": 2,
            "num_attention_heads": hq,
            "num_key_value_heads": hkv,
            "head_dim": d,
            "d_rel": d_rel,
            "rel_extent": rel_ext,
            "sliding_window_size": 1024,
            "n_layers_per_attn_res_block": 1,
            "attn_res_normalize_values": true,
            "use_value_norm_no_gamma": true,
            "log_scaling_n_floor": 128000,
            "log_scaling_alpha": 0.1,
            "qk_l2_clip_threshold": 22.627417,
            "rel_l2_clip_threshold": 8.0,
            "final_logit_softcapping": 30.0,
            "n_routed_experts": e,
            "top_k": 2,
            "intermediate_size": inter,
            "route_scale": 8.0,
            "swiglu_gate_cap": 7.0,
            "swiglu_up_cap": 7.0,
            "tie_word_embeddings": false
        },
        "mtp_config": {
            "draft_block_size": 8,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "head_dim": 8,
            "intermediate_size": 32,
            "sliding_window_size": 1024,
            "rope_theta": 100000.0,
            "markov_rank": 8,
            "local_layer_ids": [0],
            "target_layer_ids": [0, 1]
        }
    });
    fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();

    let mut t: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    let push_bf16 = |dst: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
                     name: String,
                     shape: Vec<usize>,
                     val: f32| {
        let n: usize = shape.iter().product();
        dst.push((name, "BF16", shape, bf16(&vec![val; n])));
    };
    push_bf16(&mut t, "model.llm.embed.weight".into(), vec![vocab, h], 0.5);
    push_bf16(&mut t, "model.llm.embed_norm.weight".into(), vec![h], 1.0);
    push_bf16(&mut t, "model.llm.norm.weight".into(), vec![h], 1.0);
    push_bf16(
        &mut t,
        "model.llm.unembed.weight".into(),
        vec![vocab, h],
        0.25,
    );
    push_bf16(
        &mut t,
        "model.llm.attn_res.output_query".into(),
        vec![h],
        0.1,
    );
    push_bf16(
        &mut t,
        "model.llm.attn_res.attn_queries.0".into(),
        vec![h],
        0.2,
    );
    push_bf16(
        &mut t,
        "model.llm.attn_res.mlp_queries.0".into(),
        vec![h],
        0.3,
    );
    push_bf16(
        &mut t,
        "model.llm.attn_res.mlp_queries.1".into(),
        vec![h],
        0.4,
    );

    for i in 0..2 {
        let lp = format!("model.llm.layers.{i}");
        if i == 0 {
            push_bf16(&mut t, format!("{lp}.attn_norm.weight"), vec![h], 1.0);
        } else {
            for s in ["q_input_norm", "k_input_norm", "v_input_norm"] {
                push_bf16(&mut t, format!("{lp}.{s}.weight"), vec![h], 1.0);
            }
        }
        push_bf16(&mut t, format!("{lp}.mlp_norm.weight"), vec![h], 1.0);
        push_bf16(
            &mut t,
            format!("{lp}.attn.wq_du.weight"),
            vec![hq * d, h],
            0.1,
        );
        push_bf16(
            &mut t,
            format!("{lp}.attn.wr_du.weight"),
            vec![hq * d_rel, h],
            0.1,
        );
        push_bf16(
            &mut t,
            format!("{lp}.attn.gate_attn.weight"),
            vec![hq * d, h],
            0.1,
        );
        push_bf16(
            &mut t,
            format!("{lp}.attn.attn_sink_proj.weight"),
            vec![hq, h],
            0.05,
        );
        push_bf16(
            &mut t,
            format!("{lp}.attn.wk_dv.weight"),
            vec![hkv * d, h],
            0.1,
        );
        push_bf16(
            &mut t,
            format!("{lp}.attn.wv_dv.weight"),
            vec![hkv * d, h],
            0.1,
        );
        push_bf16(
            &mut t,
            format!("{lp}.attn.wo_ud.weight"),
            vec![h, hq * d],
            0.1,
        );
        push_bf16(&mut t, format!("{lp}.attn.q_l2_clip.scale"), vec![hq], 1.0);
        push_bf16(
            &mut t,
            format!("{lp}.attn.rel_l2_clip.scale"),
            vec![hq],
            1.0,
        );
        push_bf16(
            &mut t,
            format!("{lp}.attn.rel_logits_proj.proj"),
            vec![d_rel, rel_ext],
            0.1,
        );
        push_bf16(
            &mut t,
            format!("{lp}.attn.k_sconv.weight"),
            vec![hkv * d, 4],
            0.25,
        );
        push_bf16(
            &mut t,
            format!("{lp}.attn.v_sconv.weight"),
            vec![hkv * d, 4],
            0.25,
        );
        push_bf16(&mut t, format!("{lp}.attn_sconv.weight"), vec![h, 4], 0.25);
        push_bf16(&mut t, format!("{lp}.mlp_sconv.weight"), vec![h, 4], 0.25);
        push_bf16(&mut t, format!("{lp}.mlp.gate.weight"), vec![e, h], 0.05);
        t.push((
            format!("{lp}.mlp.gate.bias"),
            "F32",
            vec![e],
            f32b(&vec![0.1; e]),
        ));

        if use_mxfp8 {
            // Interleaved gate=0x38 (1.0 in E4M3FN), up=0x40 (2.0 in E4M3FN); e8m0=128 (scale=2.0).
            let mut w13 = vec![0u8; e * 2 * inter * h];
            for exp in 0..e {
                for j in 0..inter {
                    let g_off = (exp * 2 * inter + 2 * j) * h;
                    let u_off = (exp * 2 * inter + 2 * j + 1) * h;
                    w13[g_off..g_off + h].fill(0x38); // 1.0
                    w13[u_off..u_off + h].fill(0x40); // 2.0
                }
            }
            let s13 = vec![128u8; e * 2 * inter * (h / 32)]; // 2^(128-127) = 2.0 -> gate=2.0, up=4.0
            let w2 = vec![0x38u8; e * h * inter]; // 1.0
            let s2 = vec![127u8; e * h * (inter / 32)]; // 2^0 = 1.0
            t.push((
                format!("{lp}.mlp.experts.w13_weight"),
                "F8_E4M3",
                vec![e, 2 * inter, h],
                w13,
            ));
            t.push((
                format!("{lp}.mlp.experts.w13_weight_scale"),
                "U8",
                vec![e, 2 * inter, h / 32],
                s13,
            ));
            t.push((
                format!("{lp}.mlp.experts.w2_weight"),
                "F8_E4M3",
                vec![e, h, inter],
                w2,
            ));
            t.push((
                format!("{lp}.mlp.experts.w2_weight_scale"),
                "U8",
                vec![e, h, inter / 32],
                s2,
            ));
        } else {
            // NVFP4: interleaved gate=0x11, up=0x22; amax=[2, 4, 6, 8], denom=2 -> gscales=[1, 2, 3, 4].
            let mut w13 = vec![0u8; e * 2 * inter * (h / 2)];
            for exp in 0..e {
                for j in 0..inter {
                    let g_off = (exp * 2 * inter + 2 * j) * (h / 2);
                    let u_off = (exp * 2 * inter + 2 * j + 1) * (h / 2);
                    w13[g_off..g_off + h / 2].fill(0x11);
                    w13[u_off..u_off + h / 2].fill(0x22);
                }
            }
            let s13 = vec![0x38u8; e * 2 * inter * (h / 16)];
            let w2 = vec![0x33u8; e * h * (inter / 2)];
            let s2 = vec![0x38u8; e * h * (inter / 16)];
            t.push((
                format!("{lp}.mlp.experts.w13_weight"),
                "U8",
                vec![e, 2 * inter, h / 2],
                w13,
            ));
            t.push((
                format!("{lp}.mlp.experts.w13_weight_scale"),
                "F8_E4M3",
                vec![e, 2 * inter, h / 16],
                s13,
            ));
            t.push((
                format!("{lp}.mlp.experts.w13_weight_amax"),
                "F32",
                vec![e],
                f32b(&[2.0, 4.0, 6.0, 8.0]),
            ));
            t.push((
                format!("{lp}.mlp.experts.w13_weight_outer_scale_denominator"),
                "F32",
                vec![1],
                f32b(&[2.0]),
            ));
            t.push((
                format!("{lp}.mlp.experts.w2_weight"),
                "U8",
                vec![e, h, inter / 2],
                w2,
            ));
            t.push((
                format!("{lp}.mlp.experts.w2_weight_scale"),
                "F8_E4M3",
                vec![e, h, inter / 16],
                s2,
            ));
            t.push((
                format!("{lp}.mlp.experts.w2_weight_amax"),
                "F32",
                vec![e],
                f32b(&[4.0, 8.0, 12.0, 16.0]),
            ));
            t.push((
                format!("{lp}.mlp.experts.w2_weight_outer_scale_denominator"),
                "F32",
                vec![1],
                f32b(&[4.0]),
            ));
        }
    }

    let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = t
        .iter()
        .map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.clone(), b.clone()))
        .collect();
    write_st(&dir.join("model.safetensors"), &refs);

    if with_dspark {
        let ds_items: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = vec![
            (
                "fuse_weight",
                "F32",
                vec![2, 2],
                f32b(&[0.5, 0.5, 0.25, 0.75]),
            ),
            ("mask_embed", "BF16", vec![h], bf16(&vec![0.1; h])),
            ("norm.weight", "BF16", vec![h], bf16(&vec![1.0; h])),
            (
                "layers.0.input_layernorm.weight",
                "BF16",
                vec![h],
                bf16(&vec![1.0; h]),
            ),
            (
                "layers.0.post_attention_layernorm.weight",
                "BF16",
                vec![h],
                bf16(&vec![1.0; h]),
            ),
            (
                "layers.0.dflare_norm.weight",
                "BF16",
                vec![h],
                bf16(&vec![1.0; h]),
            ),
            (
                "layers.0.self_attn.q_proj.weight",
                "BF16",
                vec![hq * d, h],
                bf16(&vec![0.1; hq * d * h]),
            ),
            (
                "layers.0.self_attn.k_proj.weight",
                "BF16",
                vec![hkv * d, h],
                bf16(&vec![0.1; hkv * d * h]),
            ),
            (
                "layers.0.self_attn.v_proj.weight",
                "BF16",
                vec![hkv * d, h],
                bf16(&vec![0.1; hkv * d * h]),
            ),
            (
                "layers.0.self_attn.k_proj_ctx.weight",
                "BF16",
                vec![hkv * d, h],
                bf16(&vec![0.1; hkv * d * h]),
            ),
            (
                "layers.0.self_attn.v_proj_ctx.weight",
                "BF16",
                vec![hkv * d, h],
                bf16(&vec![0.1; hkv * d * h]),
            ),
            (
                "layers.0.self_attn.o_proj.weight",
                "BF16",
                vec![h, hq * d],
                bf16(&vec![0.1; h * hq * d]),
            ),
            (
                "layers.0.self_attn.q_norm.weight",
                "BF16",
                vec![d],
                bf16(&vec![1.0; d]),
            ),
            (
                "layers.0.self_attn.k_norm.weight",
                "BF16",
                vec![d],
                bf16(&vec![1.0; d]),
            ),
            (
                "layers.0.self_attn.k_norm_ctx.weight",
                "BF16",
                vec![d],
                bf16(&vec![1.0; d]),
            ),
            (
                "layers.0.mlp.gate_proj.weight",
                "BF16",
                vec![32, h],
                bf16(&vec![0.1; 32 * h]),
            ),
            (
                "layers.0.mlp.up_proj.weight",
                "BF16",
                vec![32, h],
                bf16(&vec![0.1; 32 * h]),
            ),
            (
                "layers.0.mlp.down_proj.weight",
                "BF16",
                vec![h, 32],
                bf16(&vec![0.1; h * 32]),
            ),
            (
                "markov_head.markov_w1.weight",
                "BF16",
                vec![vocab, 8],
                bf16(&vec![0.1; vocab * 8]),
            ),
            (
                "markov_head.rnn_proj.weight",
                "BF16",
                vec![24, 16 + 2 * h],
                bf16(&vec![0.05; 24 * (16 + 2 * h)]),
            ),
            (
                "markov_head.rnn_proj.bias",
                "BF16",
                vec![24],
                bf16(&[0.0; 24]),
            ),
            (
                "markov_head.hidden_out.weight",
                "BF16",
                vec![h, 8],
                bf16(&vec![0.05; h * 8]),
            ),
            (
                "markov_head.hidden_out.bias",
                "BF16",
                vec![h],
                bf16(&vec![0.0; h]),
            ),
            (
                "markov_head.dflare_norm.weight",
                "BF16",
                vec![h],
                bf16(&vec![1.0; h]),
            ),
            (
                "markov_embed.weight",
                "BF16",
                vec![vocab, 8],
                bf16(&vec![0.2; vocab * 8]),
            ),
            (
                "markov_head.weight",
                "BF16",
                vec![vocab, 8],
                bf16(&vec![0.3; vocab * 8]),
            ),
        ];
        write_st(&dir.join("mtp.safetensors"), &ds_items);
    }
}

#[test]
fn synthetic_inkling2_nvfp4_dspark_packs_tp1_tp2_tp4() {
    let tmp = TmpGuard::new("nvfp4_tp");
    let mdir = tmp.0.join("inkling2_nvfp4");
    write_synthetic_inkling2(&mdir, false, true);

    for tp in [1usize, 2, 4] {
        let odir = tmp.0.join(format!("out_tp{tp}"));
        let opts = Inkling2PackOptions {
            tp_size: tp,
            dspark_dir: None,
            dedup_replicated: true,
        };
        let summary = pack_inkling2_to_onecw(&mdir, &odir, &opts).unwrap();
        assert_eq!(summary.tp_size, tp);
        assert!(summary.has_mtp);

        let f0 = OnecwFile::open(&odir.join("rank0.1cw")).unwrap();
        assert!(f0.tensor("inkling2.config_meta").is_some());
        assert_eq!(f0.tensor("inkling2.config_meta").unwrap().shape, vec![27]);
        assert_eq!(f0.tensor("attn_res.output_query").unwrap().dtype, "fp32");
        assert_eq!(f0.tensor("attn_res.attn_queries.0").unwrap().dtype, "fp32");
        assert_eq!(f0.tensor("attn_res.mlp_queries.1").unwrap().dtype, "fp32");
        assert_eq!(
            f0.tensor("layers.0.attn.q_scale").unwrap().shape,
            vec![(4 / tp) as i64]
        );
        assert_eq!(
            f0.tensor("layers.0.attn.r_scale").unwrap().shape,
            vec![(4 / tp) as i64]
        );
        assert_eq!(
            f0.tensor("dspark.markov_head.rnn_proj.bias").unwrap().dtype,
            "fp32"
        );
        assert_eq!(
            f0.tensor("dspark.markov_head.hidden_out.bias")
                .unwrap()
                .dtype,
            "fp32"
        );
        assert_eq!(
            f0.tensor("lm_head.weight").unwrap().shape,
            vec![(16 / tp) as i64, 32]
        );
        assert_eq!(
            f0.tensor("layers.0.attn.k_sconv.weight").unwrap().shape,
            vec![(32 / tp) as i64, 4]
        );
        assert_eq!(
            f0.tensor("layers.1.q_input_norm.weight").unwrap().shape,
            vec![32]
        );

        // Verify NVFP4 gate/up de-interleave (`gate` half = 0x11, `up` half = 0x22) and `amax/denom` gscales!
        let local_inter = 64 / tp;
        let w13_meta = f0.tensor("layers.0.mlp.experts.w13.weight_packed").unwrap();
        assert_eq!(w13_meta.shape, vec![4, (2 * local_inter) as i64, 16]);
        assert_eq!(w13_meta.layout, "nvfp4_raw");
        let w13_bytes = f0
            .read_tensor_bytes("layers.0.mlp.experts.w13.weight_packed")
            .unwrap()
            .unwrap();
        let half_bytes = local_inter * 16;
        assert!(w13_bytes[..half_bytes].iter().all(|&b| b == 0x11));
        assert!(
            w13_bytes[half_bytes..2 * half_bytes]
                .iter()
                .all(|&b| b == 0x22)
        );

        let g13_bytes = f0
            .read_tensor_bytes("layers.0.mlp.experts.w13.weight_scale_2")
            .unwrap()
            .unwrap();
        let g13: Vec<f32> = g13_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        assert_eq!(g13, vec![1.0, 2.0, 3.0, 4.0]);

        // Verify DSpark-7 + Markov head tensors packed & sharded cleanly!
        assert!(f0.tensor("dspark.config_meta").is_some());
        assert_eq!(
            f0.tensor("dspark.layers.0.self_attn.qkv_proj.weight")
                .unwrap()
                .shape,
            vec![(96 / tp) as i64, 32]
        );
        assert_eq!(
            f0.tensor("dspark.layers.0.mlp.gate_up_proj.weight")
                .unwrap()
                .shape,
            vec![(64 / tp) as i64, 32]
        );
        assert_eq!(
            f0.tensor("dspark.markov_head.weight").unwrap().shape,
            vec![(16 / tp) as i64, 8]
        );
    }
}

#[test]
fn synthetic_inkling2_mxfp8_dequant_and_deinterleave_tp2() {
    let tmp = TmpGuard::new("mxfp8_tp2");
    let mdir = tmp.0.join("inkling2_mxfp8");
    let odir = tmp.0.join("out");
    write_synthetic_inkling2(&mdir, true, false);

    let opts = Inkling2PackOptions {
        tp_size: 2,
        dspark_dir: None,
        dedup_replicated: true,
    };
    let summary = pack_inkling2_to_onecw(&mdir, &odir, &opts).unwrap();
    assert!(!summary.has_mtp);

    let f1 = OnecwFile::open(&odir.join("rank1.1cw")).unwrap();
    let w13_meta = f1.tensor("layers.0.mlp.experts.w13.weight").unwrap();
    assert_eq!(w13_meta.dtype, "fp16");
    assert_eq!(w13_meta.shape, vec![4, 64, 32]);
    let w13_raw = f1
        .read_tensor_bytes("layers.0.mlp.experts.w13.weight")
        .unwrap()
        .unwrap();
    let vals: Vec<f32> = w13_raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
        .collect();
    // Gate half = 1.0 * 2.0 = 2.0, Up half = 2.0 * 2.0 = 4.0!
    let half = 32 * 32;
    assert!((vals[0] - 2.0).abs() < 1e-3);
    assert!((vals[half - 1] - 2.0).abs() < 1e-3);
    assert!((vals[half] - 4.0).abs() < 1e-3);
    assert!((vals[2 * half - 1] - 4.0).abs() < 1e-3);
}

#[test]
fn synthetic_inkling2_loop_and_dynamic_sconv_packs_tp2() {
    let tmp = TmpGuard::new("loop_dyn");
    let mdir = tmp.0.join("inkling2_loop");
    let odir = tmp.0.join("out");
    write_synthetic_inkling2(&mdir, false, false);
    // Patch config.json with loop_config, local_layer_ids, unpadded_vocab_size, mlp_*_softcap.
    let mut cfg: Value =
        serde_json::from_slice(&fs::read(mdir.join("config.json")).unwrap()).unwrap();
    let tc = cfg.get_mut("text_config").unwrap().as_object_mut().unwrap();
    tc.insert("unpadded_vocab_size".into(), json!(14));
    tc.insert("local_layer_ids".into(), json!([0]));
    tc.insert("mlp_gate_softcap".into(), json!(4.0));
    tc.insert("mlp_up_softcap".into(), json!(25.0));
    tc.insert(
        "loop_config".into(),
        json!({"core_start": 1, "core_end": 2, "num_passes": 3, "gate_rank": 4}),
    );
    fs::write(mdir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();

    // Add loop + dynamic sconv tensors into a second safetensors shard.
    let (h, hkv, d, r) = (32usize, 4usize, 8usize, 4usize);
    let mut extra_owned: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = vec![
        (
            "model.llm.middle_cycle_cross_pass_queries".into(),
            "F32",
            vec![2, h],
            f32b(&vec![1.0; 2 * h]),
        ),
        (
            "model.llm.middle_cycle_cross_pass_kv_queries".into(),
            "F32",
            vec![2, h],
            f32b(&vec![2.0; 2 * h]),
        ),
    ];
    for s in ["attn", "k", "v", "mlp"] {
        let cp = format!("model.llm.layers.1.controllers.{s}");
        extra_owned.push((
            format!("{cp}.down_weight"),
            "BF16",
            vec![r, 2 * h],
            bf16(&vec![0.1; r * 2 * h]),
        ));
        for w in ["gain_weight", "forget_weight"] {
            extra_owned.push((
                format!("{cp}.{w}"),
                "BF16",
                vec![h, r],
                bf16(&vec![0.1; h * r]),
            ));
        }
    }
    for kv in ["k_sconv", "v_sconv"] {
        extra_owned.push((
            format!("model.llm.layers.1.attn.{kv}.static_w"),
            "BF16",
            vec![4, hkv * d],
            bf16(&vec![0.25; 4 * hkv * d]),
        ));
        extra_owned.push((
            format!("model.llm.layers.1.attn.{kv}.weight_proj"),
            "BF16",
            vec![hkv * 4, h],
            bf16(&vec![0.1; hkv * 4 * h]),
        ));
    }
    let extra: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = extra_owned
        .iter()
        .map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.clone(), b.clone()))
        .collect();
    write_st(&mdir.join("model-00002-of-00002.safetensors"), &extra);
    fs::rename(
        mdir.join("model.safetensors"),
        mdir.join("model-00001-of-00002.safetensors"),
    )
    .unwrap();

    let opts = Inkling2PackOptions {
        tp_size: 2,
        dspark_dir: None,
        dedup_replicated: true,
    };
    pack_inkling2_to_onecw(&mdir, &odir, &opts).unwrap();
    let f0 = OnecwFile::open(&odir.join("rank0.1cw")).unwrap();
    assert_eq!(
        f0.tensor("loop.message_queries").unwrap().shape,
        vec![1, 4, 32]
    );
    assert_eq!(
        f0.tensor("layers.1.controllers.down_weight").unwrap().shape,
        vec![4, 4, 64]
    );
    assert_eq!(
        f0.tensor("layers.1.controllers.gain_forget_weight")
            .unwrap()
            .shape,
        vec![4, 64, 4]
    );
    assert_eq!(
        f0.tensor("layers.1.attn.k_sconv.static_w").unwrap().shape,
        vec![4, 16]
    );
    assert_eq!(
        f0.tensor("layers.1.attn.k_sconv.weight_proj.weight")
            .unwrap()
            .shape,
        vec![8, 32]
    );
    let mb = f0
        .read_tensor_bytes("inkling2.config_meta")
        .unwrap()
        .unwrap();
    let meta: Vec<f32> = mb
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    assert_eq!((meta[15], meta[16], meta[17]), (4.0, 25.0, 14.0));
    assert_eq!((meta[18], meta[19]), (1.0, 1.0));
    assert_eq!(
        (meta[23], meta[24], meta[25], meta[26]),
        (1.0, 2.0, 3.0, 4.0)
    );
}
