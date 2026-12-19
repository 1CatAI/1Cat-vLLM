// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.1.0 — Unit tests for GGUF -> native `.1cw` packing.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;

use super::*;
use crate::format::{ONECW_FLAG_REPLICATED_OMITTED, align_up};
use crate::gguf_dequant::{dequant_q8_0_to_f16, f16_to_f32, f32_to_f16};
use crate::onecw_writer::OnecwFile;

struct TempDirGuard(PathBuf);
impl TempDirGuard {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "onecat_gpack_{tag}_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub(crate) fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

pub(crate) fn str_val(s: &str) -> Vec<u8> {
    let mut v = Vec::new();
    push_str(&mut v, s);
    v
}

fn encode_q8_rows(rows: usize, cols: usize, val_fn: impl Fn(usize, usize) -> i8) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows * (cols / 32) * 34);
    for r in 0..rows {
        for blk in 0..(cols / 32) {
            out.extend_from_slice(&f32_to_f16(0.5).to_le_bytes());
            for j in 0..32 {
                out.push(val_fn(r, blk * 32 + j) as u8);
            }
        }
    }
    out
}

pub(crate) fn write_gguf(
    path: &Path,
    kvs: &[(&str, u32, Vec<u8>)],
    specs: &[(&str, &[u64], u32, &[u8])],
) {
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(specs.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, ty, val) in kvs {
        push_str(&mut hdr, k);
        hdr.extend_from_slice(&ty.to_le_bytes());
        hdr.extend_from_slice(val);
    }
    let mut data_blob = Vec::new();
    for (name, ne, ty, bytes) in specs {
        let rel_off = align_up(data_blob.len() as u64, 32);
        data_blob.resize(rel_off as usize, 0);
        data_blob.extend_from_slice(bytes);
        push_str(&mut hdr, name);
        hdr.extend_from_slice(&(ne.len() as u32).to_le_bytes());
        for &d in *ne {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&ty.to_le_bytes());
        hdr.extend_from_slice(&rel_off.to_le_bytes());
    }
    hdr.resize(align_up(hdr.len() as u64, 32) as usize, 0);
    let mut f = File::create(path).unwrap();
    f.write_all(&hdr).unwrap();
    f.write_all(&data_blob).unwrap();
}

#[test]
fn synthetic_gguf_v3_packs_tp2_native_onecw_and_synthesizes_config() {
    let tmp = TempDirGuard::new("tp2");
    let gguf_path = tmp.0.join("tiny-qwen2.gguf");
    let out_dir = tmp.0.join("packed");
    let mut toks = [8u32.to_le_bytes().as_slice(), 8u64.to_le_bytes().as_slice()].concat();
    for t in ["a", "b", "</s>", "d", "e", "f", "g", "h"] {
        push_str(&mut toks, t);
    }
    let kvs = vec![
        ("general.architecture", 8, str_val("qwen2")),
        ("general.alignment", 4, 32u32.to_le_bytes().to_vec()),
        ("qwen2.embedding_length", 4, 64u32.to_le_bytes().to_vec()),
        ("qwen2.block_count", 4, 1u32.to_le_bytes().to_vec()),
        ("qwen2.attention.head_count", 4, 4u32.to_le_bytes().to_vec()),
        (
            "qwen2.attention.head_count_kv",
            4,
            2u32.to_le_bytes().to_vec(),
        ),
        (
            "qwen2.attention.key_length",
            4,
            16u32.to_le_bytes().to_vec(),
        ),
        ("qwen2.feed_forward_length", 4, 64u32.to_le_bytes().to_vec()),
        (
            "qwen2.rope.freq_base",
            6,
            1_000_000.0f32.to_le_bytes().to_vec(),
        ),
        (
            "qwen2.attention.layer_norm_rms_epsilon",
            6,
            1e-6f32.to_le_bytes().to_vec(),
        ),
        (
            "tokenizer.ggml.eos_token_id",
            4,
            2u32.to_le_bytes().to_vec(),
        ),
        ("tokenizer.ggml.tokens", 9, toks),
        (
            "tokenizer.chat_template",
            8,
            str_val("{{ messages[0].content }}"),
        ),
    ];
    let norm_f32: Vec<u8> = (0..64).flat_map(|_| 1.0f32.to_le_bytes()).collect();
    let embed_q8 = encode_q8_rows(8, 64, |r, c| ((r + c) % 16) as i8);
    let out_q8 = encode_q8_rows(8, 64, |r, c| (r as i8) - ((c % 8) as i8));
    let q_q8 = encode_q8_rows(64, 64, |r, _| (r as i8) - 32);
    let k_q8 = encode_q8_rows(32, 64, |r, _| (r as i8) + 1);
    let v_q8 = encode_q8_rows(32, 64, |r, _| -((r as i8) + 1));
    let o_q8 = encode_q8_rows(64, 64, |_, c| (c as i8) - 32);
    let gate_q8 = encode_q8_rows(64, 64, |r, _| (r % 12) as i8);
    let up_q8 = encode_q8_rows(64, 64, |r, _| -((r % 12) as i8));
    let down_q8 = encode_q8_rows(64, 64, |_, c| ((c % 10) as i8) + 1);
    let specs: Vec<(&str, &[u64], u32, &[u8])> = vec![
        ("token_embd.weight", &[64, 8], 8, &embed_q8),
        ("output.weight", &[64, 8], 8, &out_q8),
        ("output_norm.weight", &[64], 0, &norm_f32),
        ("blk.0.attn_norm.weight", &[64], 0, &norm_f32),
        ("blk.0.ffn_norm.weight", &[64], 0, &norm_f32),
        ("blk.0.attn_q.weight", &[64, 64], 8, &q_q8),
        ("blk.0.attn_k.weight", &[64, 32], 8, &k_q8),
        ("blk.0.attn_v.weight", &[64, 32], 8, &v_q8),
        ("blk.0.attn_output.weight", &[64, 64], 8, &o_q8),
        ("blk.0.ffn_gate.weight", &[64, 64], 8, &gate_q8),
        ("blk.0.ffn_up.weight", &[64, 64], 8, &up_q8),
        ("blk.0.ffn_down.weight", &[64, 64], 8, &down_q8),
    ];
    write_gguf(&gguf_path, &kvs, &specs);

    let summary = pack_gguf_to_onecw(&gguf_path, &out_dir, 2, 1, true).unwrap();
    assert_eq!(summary.model_arch, "Qwen2ForCausalLM");
    let cfg: Value =
        serde_json::from_slice(&fs::read(out_dir.join("config.json")).unwrap()).unwrap();
    assert_eq!(cfg["quantization_config"]["quant_method"], "gguf");
    assert_eq!(cfg["quantization_config"]["ggml_type"], "q8_0");

    let f0 = OnecwFile::open(&out_dir.join("rank0.1cw")).unwrap();
    let f1 = OnecwFile::open(&out_dir.join("rank1.1cw")).unwrap();
    assert_ne!(f0.header().flags & ONECW_FLAG_REPLICATED_OMITTED, 0);
    assert_eq!(f0.tensor("embed_tokens.weight").unwrap().dtype, "fp16");
    assert_eq!(f1.read_tensor_bytes("embed_tokens.weight").unwrap(), None);
    assert_eq!(f0.tensor("lm_head.weight").unwrap().dtype, "gguf_q8_0");
    assert_eq!(f0.tensor("lm_head.weight").unwrap().layout, "gguf_native");
    assert_eq!(
        f1.tensor("layers.0.self_attn.o_proj.weight")
            .unwrap()
            .nbytes,
        64 * 34
    );
    let o1_raw = f1
        .read_tensor_bytes("layers.0.self_attn.o_proj.weight")
        .unwrap()
        .unwrap();
    let mut o1_f16 = vec![0u16; 64 * 32];
    dequant_q8_0_to_f16(&o1_raw, &mut o1_f16).unwrap();
    assert_eq!((f16_to_f32(o1_f16[0]), f16_to_f32(o1_f16[1])), (0.0, 0.5));
}

#[test]
fn mixed_quant_iq3_s_q4_k_q8_0_gguf_preserves_native_blocks_and_shrinks_over_3x() {
    let tmp = TempDirGuard::new("mixed_iq3s");
    let gguf_path = tmp.0.join("mixed-iq3s.gguf");
    let out_dir = tmp.0.join("packed");
    let kvs = vec![
        ("general.architecture", 8, str_val("llama")),
        ("general.alignment", 4, 32u32.to_le_bytes().to_vec()),
        ("llama.embedding_length", 4, 512u32.to_le_bytes().to_vec()),
        ("llama.block_count", 4, 1u32.to_le_bytes().to_vec()),
        ("llama.attention.head_count", 4, 8u32.to_le_bytes().to_vec()),
        (
            "llama.attention.head_count_kv",
            4,
            4u32.to_le_bytes().to_vec(),
        ),
        (
            "llama.attention.key_length",
            4,
            64u32.to_le_bytes().to_vec(),
        ),
        (
            "llama.feed_forward_length",
            4,
            512u32.to_le_bytes().to_vec(),
        ),
    ];
    let norm = vec![0u8; 512 * 4];
    let embed_q8 = vec![0u8; 16 * (512 / 32) * 34];
    let q_iq3s = vec![0x11u8; 512 * 2 * 110];
    let k_q4k = vec![0x22u8; 256 * 2 * 144];
    let v_q8 = vec![0x33u8; 256 * 16 * 34];
    let o_iq3s = vec![0x44u8; 512 * 2 * 110];
    let gate_iq3s = vec![0x55u8; 512 * 2 * 110];
    let up_iq3s = vec![0x66u8; 512 * 2 * 110];
    let down_iq3s = vec![0x77u8; 512 * 2 * 110];
    let specs: Vec<(&str, &[u64], u32, &[u8])> = vec![
        ("token_embd.weight", &[512, 16], 8, &embed_q8),
        ("output_norm.weight", &[512], 0, &norm),
        ("blk.0.attn_norm.weight", &[512], 0, &norm),
        ("blk.0.ffn_norm.weight", &[512], 0, &norm),
        ("blk.0.attn_q.weight", &[512, 512], 21, &q_iq3s),
        ("blk.0.attn_k.weight", &[512, 256], 12, &k_q4k),
        ("blk.0.attn_v.weight", &[512, 256], 8, &v_q8),
        ("blk.0.attn_output.weight", &[512, 512], 21, &o_iq3s),
        ("blk.0.ffn_gate.weight", &[512, 512], 21, &gate_iq3s),
        ("blk.0.ffn_up.weight", &[512, 512], 21, &up_iq3s),
        ("blk.0.ffn_down.weight", &[512, 512], 21, &down_iq3s),
    ];
    write_gguf(&gguf_path, &kvs, &specs);

    let summary = pack_gguf_to_onecw(&gguf_path, &out_dir, 2, 1, true).unwrap();
    let f0 = OnecwFile::open(&out_dir.join("rank0.1cw")).unwrap();
    let qt = f0.tensor("layers.0.self_attn.q_proj.weight").unwrap();
    let kt = f0.tensor("layers.0.self_attn.k_proj.weight").unwrap();
    let vt = f0.tensor("layers.0.self_attn.v_proj.weight").unwrap();
    let ot = f0.tensor("layers.0.self_attn.o_proj.weight").unwrap();
    let gut = f0.tensor("layers.0.mlp.gate_up_proj.weight").unwrap();
    let dt = f0.tensor("layers.0.mlp.down_proj.weight").unwrap();
    assert_eq!(
        (qt.dtype.as_str(), qt.layout.as_str(), qt.nbytes),
        ("gguf_iq3_s", "gguf_native", 256 * 2 * 110)
    );
    assert_eq!(
        (kt.dtype.as_str(), kt.layout.as_str()),
        ("gguf_q4_k", "gguf_native")
    );
    assert_eq!(
        (vt.dtype.as_str(), vt.layout.as_str()),
        ("gguf_q8_0", "gguf_native")
    );
    assert_eq!(
        (ot.dtype.as_str(), ot.layout.as_str(), ot.nbytes),
        ("gguf_iq3_s", "gguf_native", 512 * 110)
    );
    assert_eq!(
        (gut.dtype.as_str(), gut.layout.as_str(), gut.nbytes),
        ("gguf_iq3_s", "gguf_native", 512 * 2 * 110)
    );
    assert_eq!(
        (dt.dtype.as_str(), dt.layout.as_str(), dt.nbytes),
        ("gguf_iq3_s", "gguf_native", 512 * 110)
    );
    let fp16_linear: u64 =
        (256 * 512 + 128 * 512 + 128 * 512 + 512 * 256 + 512 * 512 + 512 * 256) * 2;
    let native_linear = qt.nbytes + kt.nbytes + vt.nbytes + ot.nbytes + gut.nbytes + dt.nbytes;
    assert!(
        fp16_linear > native_linear * 3,
        "fp16={fp16_linear}, native={native_linear}"
    );
    assert!(summary.arena_bytes < fp16_linear / 2);
}

fn f32_vec_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn multi_shard_gguf_opens_by_dir_and_shard1_and_packs_moe_gdn_hc() {
    let tmp = TempDirGuard::new("multi_shard_moe_gdn_hc");
    let shard_dir = tmp.0.join("qwen4exp_shards");
    let out_dir = tmp.0.join("packed_dir");
    let out_shard1 = tmp.0.join("packed_shard1");
    fs::create_dir_all(&shard_dir).unwrap();
    let shard1 = shard_dir.join("qwen4exp-00001-of-00002.gguf");
    let shard2 = shard_dir.join("qwen4exp-00002-of-00002.gguf");

    let kvs = vec![
        ("general.architecture", 8, str_val("qwen4exp")),
        ("general.alignment", 4, 32u32.to_le_bytes().to_vec()),
        ("qwen4exp.embedding_length", 4, 64u32.to_le_bytes().to_vec()),
        ("qwen4exp.block_count", 4, 2u32.to_le_bytes().to_vec()),
        (
            "qwen4exp.attention.head_count",
            4,
            4u32.to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.attention.head_count_kv",
            4,
            2u32.to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.attention.key_length",
            4,
            16u32.to_le_bytes().to_vec(),
        ),
        ("qwen4exp.expert_count", 4, 4u32.to_le_bytes().to_vec()),
        ("qwen4exp.expert_used_count", 4, 2u32.to_le_bytes().to_vec()),
        (
            "qwen4exp.expert_feed_forward_length",
            4,
            64u32.to_le_bytes().to_vec(),
        ),
        (
            "qwen4exp.expert_shared_feed_forward_length",
            4,
            64u32.to_le_bytes().to_vec(),
        ),
        ("qwen4exp.ssm.conv_kernel", 4, 4u32.to_le_bytes().to_vec()),
        ("qwen4exp.ssm.state_size", 4, 16u32.to_le_bytes().to_vec()),
        ("qwen4exp.ssm.group_count", 4, 2u32.to_le_bytes().to_vec()),
        (
            "qwen4exp.ssm.time_step_rank",
            4,
            4u32.to_le_bytes().to_vec(),
        ),
        ("qwen4exp.ssm.inner_size", 4, 64u32.to_le_bytes().to_vec()),
        ("qwen4exp.hc_count", 4, 4u32.to_le_bytes().to_vec()),
        ("qwen4exp.hc_lowrank", 4, 8u32.to_le_bytes().to_vec()),
        (
            "qwen4exp.rope.freq_base",
            6,
            10_000_000.0f32.to_le_bytes().to_vec(),
        ),
    ];

    let norm64_plus1 = f32_vec_bytes(&[2.25; 64]); // Gemma 1+w -> should restore to 1.25
    let norm16_plus1 = f32_vec_bytes(&[2.0; 16]); // Gemma 1+w -> should restore to 1.0
    let ssm_norm16 = f32_vec_bytes(&[2.5; 16]); // NOT Gemma 1+w -> must stay 2.5
    let hc_norm256 = f32_vec_bytes(&[2.0; 256]);
    let hc_down = f32_vec_bytes(&[0.5; 8 * 64]);
    let hc_up = f32_vec_bytes(&[0.25; 4 * 8]);
    let hc_merged_12 = {
        let mut v = vec![0.5f32; 8 * 64];
        v.extend([0.75f32; 4 * 64]);
        f32_vec_bytes(&v)
    };
    let embed_q8 = encode_q8_rows(8, 64, |r, c| ((r + c) % 12) as i8);
    let out_q8 = encode_q8_rows(8, 64, |r, _| (r as i8) + 1);
    let router_f32 = f32_vec_bytes(&[0.125; 4 * 64]);
    let sh_gate_1d = f32_vec_bytes(&[0.5; 64]);

    // Layer 0 (GDN + MoE + shared expert + merged HC) in shard 1.
    let qkv_gate = encode_q8_rows(192, 64, |r, _| ((r % 7) as i8) + 1);
    let ba_merged = encode_q8_rows(8, 64, |r, _| (r as i8) + 1);
    let conv1d = f32_vec_bytes(&[0.5; 128 * 4]);
    let ssm_a = f32_vec_bytes(&[-1.0f32, -1.0f32.exp(), -2.0f32.exp(), -3.0f32.exp()]);
    let dt_bias = f32_vec_bytes(&[0.1, 0.2, 0.3, 0.4]);
    let ssm_out = encode_q8_rows(64, 64, |_, c| (c % 10) as i8);
    let exp_gate = encode_q8_rows(4 * 64, 64, |r, _| ((r / 64) as i8) + 1);
    let exp_up = encode_q8_rows(4 * 64, 64, |r, _| -(((r / 64) as i8) + 1));
    let exp_down = encode_q8_rows(4 * 64, 64, |_, c| if c < 32 { 2 } else { 6 });
    let sh_64 = encode_q8_rows(64, 64, |_, _| 3);

    let specs_s1: Vec<(&str, &[u64], u32, &[u8])> = vec![
        ("token_embd.weight", &[64, 8], 8, &embed_q8),
        ("output_norm.weight", &[64], 0, &norm64_plus1),
        ("output_hc_norm.weight", &[256], 0, &hc_norm256),
        ("output_hc_down.weight", &[64, 8], 0, &hc_down),
        ("output_hc_up.weight", &[8, 4], 0, &hc_up),
        ("blk.0.attn_norm.weight", &[64], 0, &norm64_plus1),
        ("blk.0.ffn_norm.weight", &[64], 0, &norm64_plus1),
        ("blk.0.hc_attn_norm.weight", &[256], 0, &hc_norm256),
        ("blk.0.hc_attn_up.weight", &[8, 4], 0, &hc_up),
        (
            "blk.0.hc_attn_down_inject.weight",
            &[64, 12],
            0,
            &hc_merged_12,
        ),
        ("blk.0.attn_qkv_gate.weight", &[64, 192], 8, &qkv_gate),
        ("blk.0.ssm_beta_alpha.weight", &[64, 8], 8, &ba_merged),
        ("blk.0.ssm_conv1d.weight", &[4, 128], 0, &conv1d),
        ("blk.0.ssm_norm.weight", &[16], 0, &ssm_norm16),
        ("blk.0.ssm_a", &[4], 0, &ssm_a),
        ("blk.0.ssm_dt.bias", &[4], 0, &dt_bias),
        ("blk.0.ssm_out.weight", &[64, 64], 8, &ssm_out),
        ("blk.0.ffn_gate_inp.weight", &[64, 4], 0, &router_f32),
        ("blk.0.ffn_gate_exps.weight", &[64, 64, 4], 8, &exp_gate),
        ("blk.0.ffn_up_exps.weight", &[64, 64, 4], 8, &exp_up),
        ("blk.0.ffn_down_exps.weight", &[64, 64, 4], 8, &exp_down),
        ("blk.0.ffn_gate_shexp.weight", &[64, 64], 8, &sh_64),
        ("blk.0.ffn_up_shexp.weight", &[64, 64], 8, &sh_64),
        ("blk.0.ffn_down_shexp.weight", &[64, 64], 8, &sh_64),
        ("blk.0.ffn_gate_inp_shexp.weight", &[64], 0, &sh_gate_1d),
    ];
    write_gguf(&shard1, &kvs, &specs_s1);

    // Layer 1 (Full Q+Gate attention + QSA indexer + MoE) + output.weight in shard 2.
    let q_with_gate = encode_q8_rows(128, 64, |r, _| (r % 11) as i8);
    let kv_32 = encode_q8_rows(32, 64, |_, _| 2);
    let idx_proj = f32_vec_bytes(&[0.5; 16 * 64]);
    let specs_s2: Vec<(&str, &[u64], u32, &[u8])> = vec![
        ("output.weight", &[64, 8], 8, &out_q8),
        ("blk.1.attn_norm.weight", &[64], 0, &norm64_plus1),
        ("blk.1.ffn_norm.weight", &[64], 0, &norm64_plus1),
        ("blk.1.attn_q_norm.weight", &[16], 0, &norm16_plus1),
        ("blk.1.attn_k_norm.weight", &[16], 0, &norm16_plus1),
        ("blk.1.attn_q.weight", &[64, 128], 8, &q_with_gate),
        ("blk.1.attn_k.weight", &[64, 32], 8, &kv_32),
        ("blk.1.attn_v.weight", &[64, 32], 8, &kv_32),
        ("blk.1.attn_output.weight", &[64, 64], 8, &sh_64),
        ("blk.1.indexer.q_norm.weight", &[16], 0, &norm16_plus1),
        ("blk.1.indexer.k_norm.weight", &[16], 0, &norm16_plus1),
        ("blk.1.indexer.q_proj.weight", &[64, 16], 0, &idx_proj),
        ("blk.1.indexer.k_proj.weight", &[64, 16], 0, &idx_proj),
        ("blk.1.ffn_gate_inp.weight", &[64, 4], 0, &router_f32),
        ("blk.1.ffn_gate_exps.weight", &[64, 64, 4], 8, &exp_gate),
        ("blk.1.ffn_up_exps.weight", &[64, 64, 4], 8, &exp_up),
        ("blk.1.ffn_down_exps.weight", &[64, 64, 4], 8, &exp_down),
    ];
    write_gguf(&shard2, &[], &specs_s2);

    // 1. Verify opening via directory AND via shard-1 file both find 2 shards.
    let src_dir = GgufSource::open(&shard_dir).unwrap();
    let src_s1 = GgufSource::open(&shard1).unwrap();
    assert_eq!((src_dir.shard_count(), src_s1.shard_count()), (2, 2));
    assert!(src_dir.meta("blk.1.ffn_down_exps.weight").is_some());

    // 2. Pack via directory and via shard-1 path with TP=2.
    let sum = pack_gguf_to_onecw(&shard_dir, &out_dir, 2, 1, true).unwrap();
    let sum_s1 = pack_gguf_to_onecw(&shard1, &out_shard1, 2, 1, true).unwrap();
    assert_eq!(sum.model_arch, "Qwen4MoeForConditionalGeneration");
    assert_eq!(sum_s1.arena_bytes, sum.arena_bytes);

    let cfg: Value =
        serde_json::from_slice(&fs::read(out_dir.join("config.json")).unwrap()).unwrap();
    assert_eq!(cfg["num_experts"], 4);
    assert_eq!(cfg["num_experts_per_tok"], 2);
    assert_eq!(cfg["moe_intermediate_size"], 64);
    assert_eq!(
        cfg["layer_types"],
        serde_json::json!(["linear_attention", "full_attention"])
    );
    assert_eq!(
        (cfg["hc_count"].as_u64(), cfg["hc_lowrank"].as_u64()),
        (Some(4), Some(8))
    );
    assert_eq!(cfg["attn_output_gate"], true);

    let f0 = OnecwFile::open(&out_dir.join("rank0.1cw")).unwrap();
    let f1 = OnecwFile::open(&out_dir.join("rank1.1cw")).unwrap();

    // Verify 3D native MoE experts [E=4, 2*32=64, 64] & [E=4, 64, 32] in gguf_q8_0.
    let w13_0 = f0.tensor("layers.0.mlp.experts.w13.weight").unwrap();
    let w2_1 = f1.tensor("layers.0.mlp.experts.w2.weight").unwrap();
    assert_eq!(
        (
            w13_0.dtype.as_str(),
            w13_0.layout.as_str(),
            w13_0.shape.as_slice()
        ),
        ("gguf_q8_0", "gguf_native", &[4, 64, 64][..])
    );
    assert_eq!(
        (
            w2_1.dtype.as_str(),
            w2_1.layout.as_str(),
            w2_1.shape.as_slice()
        ),
        ("gguf_q8_0", "gguf_native", &[4, 64, 32][..])
    );
    let w2_1_raw = f1
        .read_tensor_bytes("layers.0.mlp.experts.w2.weight")
        .unwrap()
        .unwrap();
    let mut w2_1_f16 = vec![0u16; 4 * 64 * 32];
    dequant_q8_0_to_f16(&w2_1_raw, &mut w2_1_f16).unwrap();
    assert!((f16_to_f32(w2_1_f16[0]) - 3.0).abs() < 1e-4); // rank1 col>=32 has q=6 * 0.5 = 3.0!

    // Verify shared_expert_gate normalized to [1, 64], Gemma -1 norm vs untouched ssm_norm, A_log, HC, QSA, Q+Gate.
    assert_eq!(
        f0.tensor("layers.0.mlp.shared_expert_gate.weight")
            .unwrap()
            .shape,
        vec![1, 64]
    );
    let in_norm = f0
        .read_tensor_bytes("layers.0.input_layernorm.weight")
        .unwrap()
        .unwrap();
    assert!((f16_to_f32(u16::from_le_bytes([in_norm[0], in_norm[1]])) - 1.25).abs() < 1e-3);
    let gdn_norm = f0
        .read_tensor_bytes("layers.0.linear_attn.norm.weight")
        .unwrap()
        .unwrap();
    assert!((f16_to_f32(u16::from_le_bytes([gdn_norm[0], gdn_norm[1]])) - 2.5).abs() < 1e-3);
    let a_log_r0 = f0
        .read_tensor_bytes("layers.0.linear_attn.A_log")
        .unwrap()
        .unwrap();
    let a0_r0 = f32::from_le_bytes(a_log_r0[0..4].try_into().unwrap());
    let a1_r0 = f32::from_le_bytes(a_log_r0[4..8].try_into().unwrap());
    // GGUF tiled order `[repeat=2, k_heads=2]` = [0, 1, 2, 3] -> rank0 (g=0) owns [0, 2], rank1 (g=1) owns [1, 3].
    assert!((a0_r0 - 0.0).abs() < 1e-4 && (a1_r0 - 2.0).abs() < 1e-4);
    let a_log_r1 = f1
        .read_tensor_bytes("layers.0.linear_attn.A_log")
        .unwrap()
        .unwrap();
    let a0 = f32::from_le_bytes(a_log_r1[0..4].try_into().unwrap());
    let a1 = f32::from_le_bytes(a_log_r1[4..8].try_into().unwrap());
    assert!((a0 - 1.0).abs() < 1e-4 && (a1 - 3.0).abs() < 1e-4);
    assert_eq!(
        f0.tensor("layers.0.attn_hyper_connection.input_mix_weight_down.weight")
            .unwrap()
            .shape,
        vec![8, 64]
    );
    assert_eq!(
        f0.tensor("layers.0.attn_hyper_connection.block_inject_weight.weight")
            .unwrap()
            .shape,
        vec![4, 64]
    );
    assert_eq!(
        f0.tensor("layers.1.self_attn.q_proj.weight").unwrap().shape,
        vec![32, 64]
    );
    assert_eq!(
        f0.tensor("layers.1.self_attn.q_gate_proj.weight")
            .unwrap()
            .shape,
        vec![32, 64]
    );
    assert_eq!(
        f0.tensor("layers.1.self_attn.indexer.index_qk_proj.weight")
            .unwrap()
            .shape,
        vec![32, 64]
    );

    // 3. Verify missing shard fails cleanly with descriptive error.
    fs::remove_file(&shard2).unwrap();
    let err = GgufSource::open(&shard1)
        .err()
        .expect("missing shard must error")
        .to_string();
    assert!(
        err.contains("incomplete multi-shard GGUF") && err.contains("1 of 2"),
        "unexpected error: {err}"
    );
}

#[path = "qwen35_tests.rs"]
mod qwen35;
