// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Synthetic tests for the DeepSeek-V4.1 GGUF (`deepseek41`) packer: a tiny GGUF
// with the converted layout's tensor set, packed TP4 x PP2.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;

use super::*;
use crate::gguf_dequant::f32_to_f16;
use crate::gguf_pack::tests::{push_str, str_val, write_gguf};
use crate::onecw_writer::OnecwFile;
use crate::pack_dsv41_gguf_spec::{Dsv41GgufConfig, Dsv41Tensors};
use crate::source::SourceDtype;

const H: u64 = 64;
const I: u64 = 256;
const E: u64 = 20;
const V: u64 = 8;
const HEADS: u64 = 4;
const HD: u64 = 32;
const QL: u64 = 32;
const OG: u64 = 4;
const OL: u64 = 32;
const HC: u64 = 2;
const IDXH: u64 = 4;
const IDXD: u64 = 8;
const NL: usize = 4;
const TP: usize = 4;
// Engram: 2 heads x 16 dims x (3 - 1) n-grams.
const ENG_K: u64 = 64;

const F32: u32 = 0;
const Q4_0: u32 = 2;
const Q8_0: u32 = 8;
const Q4_K: u32 = 12;
const BF16: u32 = 30;

struct TmpGuard(PathBuf);
impl TmpGuard {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "onecat_dsg_{tag}_{}_{}",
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

struct Tensor {
    name: String,
    ne: Vec<u64>,
    ty: u32,
    bytes: Vec<u8>,
}

/// Deterministic tensor bytes for `ty` (small, finite block scales).
fn gen_bytes(ty: u32, ne: &[u64], seed: u64) -> Vec<u8> {
    let n = ne.iter().product::<u64>() as usize;
    let mut s = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let mut next = move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 33) as u32
    };
    let mut out = Vec::new();
    match ty {
        F32 => (0..n).for_each(|_| {
            out.extend_from_slice(&((next() % 2000) as f32 / 1000.0 - 1.0).to_le_bytes())
        }),
        BF16 => (0..n).for_each(|_| {
            let v = (next() % 2000) as f32 / 1000.0 - 1.0;
            out.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes())
        }),
        Q8_0 | Q4_0 => (0..n / 32).for_each(|_| {
            let d = f32_to_f16(0.01 * (1 + next() % 7) as f32);
            out.extend_from_slice(&d.to_le_bytes());
            let qb = if ty == Q8_0 { 32 } else { 16 };
            (0..qb).for_each(|_| out.push(next() as u8));
        }),
        Q4_K => (0..n / 256).for_each(|_| {
            out.extend_from_slice(&f32_to_f16(0.01).to_le_bytes());
            out.extend_from_slice(&f32_to_f16(0.002).to_le_bytes());
            (0..140).for_each(|_| out.push(next() as u8));
        }),
        _ => panic!("unsupported test ggml type {ty}"),
    }
    out
}

fn kv_u32(k: &str, v: u32) -> (String, u32, Vec<u8>) {
    (format!("deepseek41.{k}"), 4, v.to_le_bytes().to_vec())
}

fn kv_arr_i32(k: &str, vals: &[i32]) -> (String, u32, Vec<u8>) {
    let mut b = 5u32.to_le_bytes().to_vec();
    b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    vals.iter()
        .for_each(|v| b.extend_from_slice(&v.to_le_bytes()));
    (format!("deepseek41.{k}"), 9, b)
}

fn kvs() -> Vec<(String, u32, Vec<u8>)> {
    let mut toks = [8u32.to_le_bytes().as_slice(), 8u64.to_le_bytes().as_slice()].concat();
    for t in ["<bos>", "<eos>", "<pad>", "a", "b", "c", "d", "e"] {
        push_str(&mut toks, t);
    }
    vec![
        ("general.architecture".into(), 8, str_val("deepseek41")),
        ("general.alignment".into(), 4, 32u32.to_le_bytes().to_vec()),
        kv_u32("block_count", NL as u32),
        kv_u32("embedding_length", H as u32),
        kv_u32("context_length", 4096),
        kv_u32("attention.head_count", HEADS as u32),
        kv_u32("attention.head_count_kv", 1),
        kv_u32("attention.key_length", HD as u32),
        kv_u32("attention.q_lora_rank", QL as u32),
        kv_u32("attention.output_group_count", OG as u32),
        kv_u32("attention.output_lora_rank", OL as u32),
        kv_u32("expert_count", E as u32),
        kv_u32("expert_used_count", 2),
        kv_u32("expert_feed_forward_length", I as u32),
        kv_u32("hyper_connection.count", HC as u32),
        kv_u32("attention.indexer.head_count", IDXH as u32),
        kv_u32("attention.indexer.key_length", IDXD as u32),
        kv_u32("engram_n_heads", 2),
        kv_u32("engram_head_dim", 16),
        kv_u32("engram_max_ngram_size", 3),
        kv_arr_i32("kv_source_layer_ids", &[1]),
        kv_arr_i32("index_source_layer_ids", &[1, 2]),
        kv_arr_i32("engram.layer_ids", &[1]),
        kv_arr_i32("attention.compress_ratios", &[0, 2, 1, 0]),
        (
            "deepseek41.expert_weights_scale".into(),
            6,
            1.5f32.to_le_bytes().to_vec(),
        ),
        ("tokenizer.ggml.model".into(), 8, str_val("gpt2")),
        ("tokenizer.ggml.pre".into(), 8, str_val("joyai-llm")),
        ("tokenizer.ggml.tokens".into(), 9, toks),
        (
            "tokenizer.ggml.bos_token_id".into(),
            4,
            0u32.to_le_bytes().to_vec(),
        ),
        (
            "tokenizer.ggml.eos_token_id".into(),
            4,
            1u32.to_le_bytes().to_vec(),
        ),
    ]
}

/// Expert formats per layer: (gate/up, down).
const EXPERT_TYPES: [(u32, u32); NL] = [(Q8_0, Q8_0), (Q4_0, Q8_0), (Q8_0, Q4_0), (Q4_0, Q4_0)];

fn tensors() -> Vec<Tensor> {
    let mut v: Vec<(String, Vec<u64>, u32)> = vec![
        ("token_embd.weight".into(), vec![H, V], Q8_0),
        ("output.weight".into(), vec![H, V], Q8_0),
        ("output_norm.weight".into(), vec![H], F32),
        ("engram_token_map.weight".into(), vec![V], F32),
        ("engram_primes.weight".into(), vec![4, 2], F32),
        ("engram_offsets.weight".into(), vec![4, 2], F32),
        ("engram_multipliers.weight".into(), vec![3, 2], F32),
    ];
    for (l, (gu, dn)) in EXPERT_TYPES.iter().enumerate() {
        let b = |n: &str| format!("blk.{l}.{n}");
        let mut add = |n: &str, ne: Vec<u64>, ty: u32| v.push((b(n), ne, ty));
        add("attn_norm.weight", vec![H], F32);
        add("ffn_norm.weight", vec![H], F32);
        add("attn_q_a.weight", vec![H, QL], Q8_0);
        add("attn_q_a_norm.weight", vec![QL], F32);
        add("attn_q_b.weight", vec![QL, HEADS * HD], Q8_0);
        add("attn_kv.weight", vec![H, HD], Q8_0);
        add("attn_kv_a_norm.weight", vec![HD], F32);
        add("attn_output_a.weight", vec![HEADS * HD / OG, OL, OG], Q8_0);
        add("attn_output_b.weight", vec![OG * OL, H], Q8_0);
        add("attn_sinks.weight", vec![HEADS], F32);
        add("ffn_gate_inp.weight", vec![H, E], F32);
        add("exp_probs_b.bias", vec![E], F32);
        add("ffn_gate_exps.weight", vec![H, I, E], *gu);
        add("ffn_up_exps.weight", vec![H, I, E], *gu);
        add("ffn_down_exps.weight", vec![I, H, E], *dn);
        add("ffn_gate_shexp.weight", vec![H, I], Q8_0);
        add("ffn_up_shexp.weight", vec![H, I], Q8_0);
        add("ffn_down_shexp.weight", vec![I, H], Q4_K);
        for hc in ["hc_attn", "hc_ffn"] {
            add(&format!("{hc}_fn.weight"), vec![HC * H, (2 + HC) * HC], F32);
            add(&format!("{hc}_base.weight"), vec![(2 + HC) * HC], F32);
            add(&format!("{hc}_scale.weight"), vec![3], F32);
        }
        if l == 1 {
            add("attn_compressor_kv.weight", vec![H, HD], BF16);
            add("attn_compressor_norm.weight", vec![HD], F32);
            add("attn_compressor_gate.weight", vec![H, HD], BF16);
            add("indexer.attn_k.weight", vec![HD, IDXD], BF16);
            add("indexer.k_norm.weight", vec![IDXD], F32);
            add("engram_q.weight", vec![H, HC], F32);
            add("engram_k.weight", vec![H, HC], F32);
            // llama.cpp's name for engram_wkv.
            add("engram_kv.weight", vec![ENG_K, (HC + 1) * H], Q8_0);
        }
        if l == 1 || l == 2 {
            add("indexer.attn_q_b.weight", vec![QL, IDXH * IDXD], BF16);
            add("indexer.proj.weight", vec![H, IDXH], BF16);
        }
        if l == 2 {
            add("exp_probs_b_vl.bias", vec![E], F32);
        }
    }
    v.into_iter()
        .enumerate()
        .map(|(i, (name, ne, ty))| Tensor {
            bytes: gen_bytes(ty, &ne, i as u64 + 1),
            name,
            ne,
            ty,
        })
        .collect()
}

fn write(path: &Path, ts: &[Tensor]) {
    let kv = kvs();
    let kv_refs: Vec<(&str, u32, Vec<u8>)> = kv
        .iter()
        .map(|(k, t, b)| (k.as_str(), *t, b.clone()))
        .collect();
    let specs: Vec<(&str, &[u64], u32, &[u8])> = ts
        .iter()
        .map(|t| (t.name.as_str(), t.ne.as_slice(), t.ty, t.bytes.as_slice()))
        .collect();
    write_gguf(path, &kv_refs, &specs);
}

fn src_bytes<'a>(ts: &'a [Tensor], name: &str) -> &'a [u8] {
    &ts.iter().find(|t| t.name == name).unwrap().bytes
}

fn row_bytes(ty: u32, k: u64) -> usize {
    SourceDtype::from_ggml_id(ty)
        .unwrap()
        .row_bytes(k as usize)
        .unwrap()
}

fn pack(gguf: &Path, out: &Path, stage: usize) -> PackSummary {
    pack_deepseek_v41_gguf_stage(
        gguf,
        out,
        &Dsv41GgufPackOptions {
            tp_size: TP,
            pp_size: 2,
            pp_stage: stage,
            checksum: true,
            ..Default::default()
        },
    )
    .unwrap()
}

fn rank(out: &Path, r: usize) -> OnecwFile {
    OnecwFile::open(&out.join(format!("rank{r}.1cw"))).unwrap()
}

fn bytes(f: &OnecwFile, name: &str) -> Vec<u8> {
    f.read_tensor_bytes(name).unwrap().unwrap()
}

#[test]
fn dsv41_gguf_name_map_covers_expected_shapes() {
    let tmp = TmpGuard::new("names");
    let gguf = tmp.0.join("ds.gguf");
    let ts = tensors();
    write(&gguf, &ts);
    let src = GgufSource::open(&gguf).unwrap();
    let cfg = Dsv41GgufConfig::from_source(&src).unwrap();
    let t = Dsv41Tensors::new(&src);
    t.validate(&cfg).unwrap();
    let expected = cfg.expected_shapes();
    // Every tensor but the optional vision bias is in V1's expected set, under its alias.
    assert_eq!(expected.len(), ts.len() - 1);
    assert!(expected.contains_key("blk.1.engram_wkv.weight"));
    assert_eq!(
        t.key("blk.1.engram_wkv.weight"),
        Some("blk.1.engram_kv.weight")
    );
    assert_eq!(cfg.compress_ratios, vec![0, 2, 1, 0]);
    assert_eq!(
        (cfg.engram_wkv_k, cfg.moe_inter, cfg.num_experts),
        (64, 256, 20)
    );

    // A tensor outside the layout and a missing one are both refused before writing.
    let mut extra = tensors();
    extra.push(Tensor {
        name: "blk.0.bogus.weight".into(),
        ne: vec![H],
        ty: F32,
        bytes: gen_bytes(F32, &[H], 99),
    });
    let p = tmp.0.join("extra.gguf");
    write(&p, &extra);
    let err = pack_deepseek_v41_gguf_stage(&p, &tmp.0.join("o1"), &Default::default())
        .unwrap_err()
        .to_string();
    assert!(err.contains("blk.0.bogus.weight"), "{err}");
    let mut missing = tensors();
    missing.retain(|t| t.name != "blk.3.attn_sinks.weight");
    let p = tmp.0.join("missing.gguf");
    write(&p, &missing);
    let err = pack_deepseek_v41_gguf_stage(&p, &tmp.0.join("o2"), &Default::default())
        .unwrap_err()
        .to_string();
    assert!(err.contains("blk.3.attn_sinks.weight"), "{err}");
}

#[test]
fn dsv41_gguf_rejects_gate_up_type_mismatch() {
    let tmp = TmpGuard::new("gu");
    let mut ts = tensors();
    let up = ts
        .iter_mut()
        .find(|t| t.name == "blk.2.ffn_up_exps.weight")
        .unwrap();
    up.ty = Q4_0;
    up.bytes = gen_bytes(Q4_0, &up.ne, 7);
    let gguf = tmp.0.join("ds.gguf");
    write(&gguf, &ts);
    let err = pack_deepseek_v41_gguf_stage(&gguf, &tmp.0.join("out"), &Default::default())
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("layer 2: gate/up expert formats differ"),
        "{err}"
    );
}

#[test]
fn dsv41_gguf_tp4_pp2_down_rows_experts_are_byte_exact() {
    let tmp = TmpGuard::new("experts");
    let gguf = tmp.0.join("ds.gguf");
    let ts = tensors();
    write(&gguf, &ts);
    let (s0, s1) = (tmp.0.join("s0"), tmp.0.join("s1"));
    pack(&gguf, &s0, 0);
    pack(&gguf, &s1, 1);
    let (il, hl) = ((I as usize) / TP, (H as usize) / TP);
    for (l, &(gu, dn)) in EXPERT_TYPES.iter().enumerate().take(NL) {
        let out = if l < 2 { &s0 } else { &s1 };
        let (g_row, d_row) = (row_bytes(gu, H), row_bytes(dn, I));
        let gate = src_bytes(&ts, &format!("blk.{l}.ffn_gate_exps.weight"));
        let up = src_bytes(&ts, &format!("blk.{l}.ffn_up_exps.weight"));
        let down = src_bytes(&ts, &format!("blk.{l}.ffn_down_exps.weight"));
        for r in 0..TP {
            let f = rank(out, r);
            let w13n = format!("layers.{l}.ffn.experts.w13.weight");
            let w2n = format!("layers.{l}.ffn.experts.w2.weight");
            let m13 = f.tensor(&w13n).unwrap();
            assert_eq!(m13.shape, vec![E as i64, 2 * il as i64, H as i64]);
            assert_eq!(m13.layout, "gguf_native");
            let tag = SourceDtype::from_ggml_id(gu)
                .unwrap()
                .onecw_gguf_dtype_str()
                .unwrap();
            assert_eq!(m13.dtype, tag);
            let m2 = f.tensor(&w2n).unwrap();
            assert_eq!(m2.shape, vec![E as i64, hl as i64, I as i64]);
            let w13 = bytes(&f, &w13n);
            let w2 = bytes(&f, &w2n);
            let (e13, e2) = (2 * il * g_row, hl * d_row);
            assert_eq!((w13.len(), w2.len()), (E as usize * e13, E as usize * e2));
            for e in 0..E as usize {
                let g0 = (e * I as usize + r * il) * g_row;
                let exp13 = [&gate[g0..g0 + il * g_row], &up[g0..g0 + il * g_row]].concat();
                assert_eq!(
                    &w13[e * e13..(e + 1) * e13],
                    &exp13[..],
                    "w13 l{l} r{r} e{e}"
                );
                let d0 = (e * H as usize + r * hl) * d_row;
                assert_eq!(
                    &w2[e * e2..(e + 1) * e2],
                    &down[d0..d0 + e2],
                    "w2 l{l} r{r} e{e}"
                );
            }
        }
    }
}

#[test]
fn dsv41_gguf_tp4_pp2_dense_layout_and_stage_contents() {
    let tmp = TmpGuard::new("dense");
    let gguf = tmp.0.join("ds.gguf");
    let ts = tensors();
    write(&gguf, &ts);
    let (s0, s1) = (tmp.0.join("s0"), tmp.0.join("s1"));
    let sum0 = pack(&gguf, &s0, 0);
    pack(&gguf, &s1, 1);
    assert_eq!(sum0.model_arch, "DeepseekV41ForCausalLM");
    WeightArenaCheck::stage(&s0, 0);
    WeightArenaCheck::stage(&s1, 1);

    let f0 = rank(&s0, 0);
    assert!(f0.has_tensor("embed_tokens.weight"));
    assert!(!f0.has_tensor("norm.weight") && !f0.has_tensor("lm_head.weight"));
    assert!(!f0.has_tensor("layers.2.attn_norm.weight"));
    let f1 = rank(&s1, 3);
    assert!(!f1.has_tensor("embed_tokens.weight"));
    assert_eq!(
        f1.tensor("lm_head.weight").unwrap().shape,
        vec![2, H as i64]
    );
    assert_eq!(f1.tensor("lm_head.weight").unwrap().dtype, "fp16");
    assert!(f1.has_tensor("layers.2.ffn.gate.bias_vl"));
    assert!(!f1.has_tensor("layers.1.attn_norm.weight"));

    // Replicated: norms FP16, router FP16 + FP32 bias, HC base FP32, wq_a / wkv native.
    let m = f0.tensor("layers.1.ffn.gate.weight").unwrap();
    assert_eq!(
        (m.dtype.as_str(), m.shape.clone()),
        ("fp16", vec![E as i64, H as i64])
    );
    assert_eq!(f0.tensor("layers.1.ffn.gate.bias").unwrap().dtype, "fp32");
    assert_eq!(f0.tensor("layers.0.hc_attn_base").unwrap().dtype, "fp32");
    assert_eq!(
        f0.tensor("layers.0.hc_attn_fn.weight").unwrap().shape,
        vec![8, 128]
    );
    assert_eq!(
        f0.tensor("layers.0.attn.wq_a.weight").unwrap().dtype,
        "gguf_q8_0"
    );
    assert_eq!(
        f0.tensor("layers.1.attn.compressor.wgate.weight")
            .unwrap()
            .dtype,
        "fp16"
    );
    assert!(!f0.has_tensor("layers.0.attn.compressor.wkv.weight"));
    assert_eq!(
        f0.tensor("layers.1.attn.indexer.wk.weight").unwrap().shape,
        vec![IDXD as i64, HD as i64]
    );

    // wo_a: [groups, rows, K] flattened group-major, one group per rank at TP4.
    let oa = src_bytes(&ts, "blk.1.attn_output_a.weight");
    let grp = (OL as usize) * row_bytes(Q8_0, HEADS * HD / OG);
    // wq_b rows, shared gate_up = [gate rows r; up rows r], engram wkv rows (alias).
    let qb = src_bytes(&ts, "blk.1.attn_q_b.weight");
    let qb_rank = (HEADS * HD) as usize / TP * row_bytes(Q8_0, QL);
    let (gs, us) = (
        src_bytes(&ts, "blk.1.ffn_gate_shexp.weight"),
        src_bytes(&ts, "blk.1.ffn_up_shexp.weight"),
    );
    let sh_rank = (I as usize / TP) * row_bytes(Q8_0, H);
    let wkv = src_bytes(&ts, "blk.1.engram_kv.weight");
    let wkv_rank = ((HC + 1) * H) as usize / TP * row_bytes(Q8_0, ENG_K);
    let src = GgufSource::open(&gguf).unwrap();
    let down_f16 = src.read_tensor_f16("blk.1.ffn_down_shexp.weight").unwrap();
    let sinks = src_bytes(&ts, "blk.1.attn_sinks.weight");
    for r in 0..TP {
        let f = rank(&s0, r);
        let m = f.tensor("layers.1.attn.wo_a.weight").unwrap();
        assert_eq!(m.shape, vec![OL as i64, (HEADS * HD / OG) as i64]);
        assert_eq!(
            bytes(&f, "layers.1.attn.wo_a.weight"),
            &oa[r * grp..(r + 1) * grp]
        );
        assert_eq!(
            bytes(&f, "layers.1.attn.wq_b.weight"),
            &qb[r * qb_rank..(r + 1) * qb_rank]
        );
        assert_eq!(
            f.tensor("layers.1.attn.wq_b.weight").unwrap().layout,
            "gguf_native"
        );
        let gu = bytes(&f, "layers.1.ffn.shared_experts.gate_up_proj.weight");
        let exp = [
            &gs[r * sh_rank..(r + 1) * sh_rank],
            &us[r * sh_rank..(r + 1) * sh_rank],
        ]
        .concat();
        assert_eq!(gu, exp);
        let m = f.tensor("layers.1.engram.wkv.weight").unwrap();
        assert_eq!(
            (m.dtype.as_str(), m.layout.as_str()),
            ("gguf_q8_0", "gguf_native")
        );
        assert_eq!(
            m.shape,
            vec![((HC + 1) * H) as i64 / TP as i64, ENG_K as i64]
        );
        assert_eq!(
            bytes(&f, "layers.1.engram.wkv.weight"),
            &wkv[r * wkv_rank..(r + 1) * wkv_rank]
        );
        // wo_b K split stays native (K/TP = 32, whole Q8_0 blocks).
        let m = f.tensor("layers.1.attn.wo_b.weight").unwrap();
        assert_eq!(
            (m.dtype.as_str(), m.shape.clone()),
            ("gguf_q8_0", vec![H as i64, 32])
        );
        // Shared down: Q4_K K slice of 64 breaks the 256 block, so FP16 restored from rows.
        let m = f
            .tensor("layers.1.ffn.shared_experts.down_proj.weight")
            .unwrap();
        assert_eq!(
            (m.dtype.as_str(), m.shape.clone()),
            ("fp16", vec![H as i64, 64])
        );
        let got = bytes(&f, "layers.1.ffn.shared_experts.down_proj.weight");
        let k = I as usize;
        let want: Vec<u8> = (0..H as usize)
            .flat_map(|row| down_f16[row * k + r * 64..row * k + (r + 1) * 64].to_vec())
            .flat_map(u16::to_le_bytes)
            .collect();
        assert_eq!(got, want);
        assert_eq!(
            bytes(&f, "layers.1.attn.attn_sink"),
            &sinks[r * 4..(r + 1) * 4]
        );
        let m = f.tensor("layers.1.attn.indexer.wq_b.weight").unwrap();
        assert_eq!(
            (m.dtype.as_str(), m.shape.clone()),
            ("fp16", vec![8, QL as i64])
        );
        let m = f
            .tensor("layers.1.attn.indexer.weights_proj.weight")
            .unwrap();
        assert_eq!(m.shape, vec![1, H as i64]);
    }
}

struct WeightArenaCheck;
impl WeightArenaCheck {
    fn stage(dir: &Path, stage: usize) {
        crate::loader::WeightArena::validate_pack(dir, TP, 2, stage).unwrap();
        let f = rank(dir, 0);
        assert_eq!(
            (f.header().reserved as usize, f.header().pp_size as usize),
            (stage, 2)
        );
    }
}

#[test]
fn dsv41_gguf_writes_config_tokenizer_and_meta() {
    let tmp = TmpGuard::new("cfg");
    let gguf = tmp.0.join("ds.gguf");
    write(&gguf, &tensors());
    let out = tmp.0.join("s0");
    pack(&gguf, &out, 0);
    let cfg: Value = serde_json::from_slice(&fs::read(out.join("config.json")).unwrap()).unwrap();
    assert_eq!(cfg["architectures"][0], "DeepseekV41ForCausalLM");
    assert_eq!(cfg["model_type"], "deepseek_v41");
    assert_eq!(cfg["quantization_config"]["quant_method"], "gguf");
    assert_eq!(cfg["bos_token_id"], 0);
    assert_eq!(cfg["eos_token_id"], 1);
    let t = &cfg["text_config"];
    assert_eq!(t["hidden_size"], H);
    assert_eq!(t["vocab_size"], V);
    assert_eq!(t["num_hidden_layers"], NL);
    assert_eq!(t["n_routed_experts"], E);
    assert_eq!(t["num_experts_per_tok"], 2);
    assert_eq!(t["moe_intermediate_size"], I);
    assert_eq!(t["head_dim"], HD);
    assert_eq!(t["o_groups"], OG);
    assert_eq!(t["hc_mult"], HC);
    assert_eq!(t["routed_scaling_factor"], 1.5);
    assert_eq!(t["compress_ratios"], serde_json::json!([0, 2, 1, 0]));
    assert_eq!(t["kv_source_layer_ids"], serde_json::json!([1]));
    assert_eq!(t["engram_layer_ids"], serde_json::json!([1]));
    assert_eq!(cfg, synthesize_config(&gguf));

    let meta: Value =
        serde_json::from_slice(&fs::read(out.join("pack_meta.json")).unwrap()).unwrap();
    assert_eq!(meta["source_format"], "gguf");
    assert_eq!(meta["gguf_tokenizer_pre"], "deepseek-v3");
    assert!(crate::gguf_pack::is_gguf_pack_tokenizer_current(&out));
    assert!(out.join("tokenizer.json").is_file());
    let st: Value =
        serde_json::from_slice(&fs::read(out.join("stage_info.json")).unwrap()).unwrap();
    assert_eq!(
        (st["start_layer"].as_u64(), st["end_layer"].as_u64()),
        (Some(0), Some(2))
    );
    assert_eq!(st["experts_layout"], "gguf_down_rows");
}

fn synthesize_config(gguf: &Path) -> Value {
    crate::gguf_pack::synthesize_gguf_config_json(gguf, TP).unwrap()
}

#[test]
fn dsv41_gguf_generic_entry_packs_every_stage() {
    let tmp = TmpGuard::new("all");
    let gguf = tmp.0.join("ds.gguf");
    write(&gguf, &tensors());
    let out = tmp.0.join("packs");
    let sum =
        crate::gguf_pack::pack_gguf_to_onecw_with_dflash2(&gguf, &out, TP, 2, true, None).unwrap();
    assert_eq!(sum.pp_size, 2);
    for s in 0..2 {
        let dir = out.join(format!("dsv41_stage{s}"));
        crate::loader::WeightArena::validate_pack(&dir, TP, 2, s).unwrap();
    }
}

#[test]
fn dsv41_gguf_packs_dspark_sidecar_with_the_backbone_embedding() {
    let tmp = TmpGuard::new("dspark");
    let gguf = tmp.0.join("ds.gguf");
    write(&gguf, &tensors());
    let dsdir = tmp.0.join("dspark_src");
    crate::pack_dsv41::tests::write_mini_dspark(&dsdir);
    let out = tmp.0.join("pack");
    let sum = pack_deepseek_v41_gguf_stage(
        &gguf,
        &out,
        &Dsv41GgufPackOptions {
            tp_size: 2,
            dspark_dir: Some(dsdir),
            checksum: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(sum.has_mtp);
    let ds = out.join("dsv41_dspark");
    assert_eq!(ds, dspark_sidecar_dir(&out, 1));
    crate::loader::WeightArena::validate_pack(&ds, 2, 1, 0).unwrap();
    let st: Value =
        serde_json::from_slice(&fs::read(out.join("stage_info.json")).unwrap()).unwrap();
    assert_eq!(st["dspark_dir"], ds.display().to_string());

    // The draft's embedding is the backbone's own FP16 one, byte for byte.
    let (b0, d0) = (rank(&out, 0), rank(&ds, 0));
    assert_eq!(
        bytes(&d0, "embed_tokens.weight"),
        bytes(&b0, "embed_tokens.weight")
    );
    assert_eq!(
        d0.tensor("embed_tokens.weight").unwrap().shape,
        b0.tensor("embed_tokens.weight").unwrap().shape
    );
    let (eb, esh) = crate::pack_dsv41_layers::load_embed_tokens_fp16(&gguf).unwrap();
    assert_eq!(eb, bytes(&b0, "embed_tokens.weight"));
    assert_eq!(esh, b0.tensor("embed_tokens.weight").unwrap().shape);
    assert!(
        d0.has_tensor("markov_head.weight") && d0.has_tensor("layers.0.ffn.experts.w13.weight")
    );
}

#[test]
fn dsv41_gguf_dspark_sidecar_sits_where_the_engine_looks() {
    let stage = Path::new("packs").join("dsv41_stage1");
    assert_eq!(
        dspark_sidecar_dir(&stage, 1),
        stage.join("dsv41_dspark"),
        "one stage: inside the pack"
    );
    assert_eq!(
        dspark_sidecar_dir(&stage, 2),
        Path::new("packs").join("dsv41_dspark"),
        "PP stages: beside the stage directories"
    );
    assert_eq!(
        dspark_sidecar_dir(Path::new("solo"), 2),
        Path::new("solo").join("dsv41_dspark")
    );
}
