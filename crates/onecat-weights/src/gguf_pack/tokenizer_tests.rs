// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Unit tests for family-aware GGUF tokenizer synthesis,
// fail-closed target validation, and atomic rollback-safe in-place refresh.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Value, json};

use super::tokenizer_refresh::refresh_gguf_tokenizer_in_pack_with;
use super::*;
use crate::format::{align_up, fnv1a_64};
use crate::gguf_dequant::f32_to_f16;
use crate::onecw_writer::OnecwWriter;

struct TempDirGuard(PathBuf);
impl TempDirGuard {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "onecat_gtok_{tag}_{}_{}",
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

fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn str_val(s: &str) -> Vec<u8> {
    let mut v = Vec::new();
    push_str(&mut v, s);
    v
}

fn str_array_val(items: &[&str]) -> Vec<u8> {
    let mut out = [
        8u32.to_le_bytes().as_slice(),
        (items.len() as u64).to_le_bytes().as_slice(),
    ]
    .concat();
    for s in items {
        push_str(&mut out, s);
    }
    out
}

fn u32_array_val(items: &[u32]) -> Vec<u8> {
    let mut out = [
        4u32.to_le_bytes().as_slice(),
        (items.len() as u64).to_le_bytes().as_slice(),
    ]
    .concat();
    for &x in items {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn write_minimal_gguf(path: &Path, kvs: &[(&str, u32, Vec<u8>)]) {
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&0u64.to_le_bytes()); // 0 tensors
    hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, ty, val) in kvs {
        push_str(&mut hdr, k);
        hdr.extend_from_slice(&ty.to_le_bytes());
        hdr.extend_from_slice(val);
    }
    hdr.resize(align_up(hdr.len() as u64, 32) as usize, 0);
    let mut f = File::create(path).unwrap();
    f.write_all(&hdr).unwrap();
}

fn encode_q8_rows(rows: usize, cols: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows * (cols / 32) * 34);
    for r in 0..rows {
        for blk in 0..(cols / 32) {
            out.extend_from_slice(&f32_to_f16(0.5).to_le_bytes());
            for j in 0..32 {
                out.push(((r + blk * 32 + j) % 16) as u8);
            }
        }
    }
    out
}

fn write_full_gguf(path: &Path, arch: &str, pre: &str, hidden: usize, vocab: usize) {
    let toks: Vec<String> = (0..vocab)
        .map(|i| {
            if i == 2 {
                "<|im_end|>".to_string()
            } else {
                format!("tok_{i}")
            }
        })
        .collect();
    let tok_refs: Vec<&str> = toks.iter().map(String::as_str).collect();
    let kvs = vec![
        ("general.architecture", 8, str_val(arch)),
        ("general.alignment", 4, 32u32.to_le_bytes().to_vec()),
        ("tokenizer.ggml.model", 8, str_val("gpt2")),
        ("tokenizer.ggml.pre", 8, str_val(pre)),
        ("tokenizer.ggml.tokens", 9, str_array_val(&tok_refs)),
        ("tokenizer.ggml.merges", 9, str_array_val(&[])),
        (
            "tokenizer.ggml.eos_token_id",
            4,
            2u32.to_le_bytes().to_vec(),
        ),
        (
            "tokenizer.chat_template",
            8,
            str_val("{{ messages[0].content }}"),
        ),
    ];
    let arch_kvs = vec![
        (
            format!("{arch}.embedding_length"),
            4u32,
            (hidden as u32).to_le_bytes().to_vec(),
        ),
        (
            format!("{arch}.block_count"),
            4,
            1u32.to_le_bytes().to_vec(),
        ),
        (
            format!("{arch}.attention.head_count"),
            4,
            4u32.to_le_bytes().to_vec(),
        ),
        (
            format!("{arch}.attention.head_count_kv"),
            4,
            2u32.to_le_bytes().to_vec(),
        ),
        (
            format!("{arch}.attention.key_length"),
            4,
            ((hidden / 4) as u32).to_le_bytes().to_vec(),
        ),
        (
            format!("{arch}.feed_forward_length"),
            4,
            (hidden as u32).to_le_bytes().to_vec(),
        ),
    ];
    let norm = vec![0u8; hidden * 4];
    let embed = encode_q8_rows(vocab, hidden);
    let out_w = encode_q8_rows(vocab, hidden);
    let q = encode_q8_rows(hidden, hidden);
    let k = encode_q8_rows(hidden / 2, hidden);
    let v = encode_q8_rows(hidden / 2, hidden);
    let o = encode_q8_rows(hidden, hidden);
    let gate = encode_q8_rows(hidden, hidden);
    let up = encode_q8_rows(hidden, hidden);
    let down = encode_q8_rows(hidden, hidden);
    let h64 = hidden as u64;
    let kv64 = (hidden / 2) as u64;
    let v64 = vocab as u64;
    let specs: Vec<(&str, Vec<u64>, u32, &[u8])> = vec![
        ("token_embd.weight", vec![h64, v64], 8, &embed),
        ("output.weight", vec![h64, v64], 8, &out_w),
        ("output_norm.weight", vec![h64], 0, &norm),
        ("blk.0.attn_norm.weight", vec![h64], 0, &norm),
        ("blk.0.ffn_norm.weight", vec![h64], 0, &norm),
        ("blk.0.attn_q.weight", vec![h64, h64], 8, &q),
        ("blk.0.attn_k.weight", vec![h64, kv64], 8, &k),
        ("blk.0.attn_v.weight", vec![h64, kv64], 8, &v),
        ("blk.0.attn_output.weight", vec![h64, h64], 8, &o),
        ("blk.0.ffn_gate.weight", vec![h64, h64], 8, &gate),
        ("blk.0.ffn_up.weight", vec![h64, h64], 8, &up),
        ("blk.0.ffn_down.weight", vec![h64, h64], 8, &down),
    ];
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(specs.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&((kvs.len() + arch_kvs.len()) as u64).to_le_bytes());
    for (k_name, ty, val) in &kvs {
        push_str(&mut hdr, k_name);
        hdr.extend_from_slice(&(*ty as u32).to_le_bytes());
        hdr.extend_from_slice(val);
    }
    for (k_name, ty, val) in &arch_kvs {
        push_str(&mut hdr, k_name);
        hdr.extend_from_slice(&ty.to_le_bytes());
        hdr.extend_from_slice(val);
    }
    let mut data_blob = Vec::new();
    for (name, ne, ty, bytes) in &specs {
        let rel_off = align_up(data_blob.len() as u64, 32);
        data_blob.resize(rel_off as usize, 0);
        data_blob.extend_from_slice(bytes);
        push_str(&mut hdr, name);
        hdr.extend_from_slice(&(ne.len() as u32).to_le_bytes());
        for &d in ne {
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

fn write_dummy_onecw_rank(path: &Path, rank: u32, tp: u32, arch: &str, vocab: i64, hidden: i64) {
    let mut w = OnecwWriter::create(path, rank, tp, tp, 1, arch, false, false).unwrap();
    let payload = vec![0u8; (vocab * hidden * 2) as usize];
    w.add_tensor(
        "embed_tokens.weight",
        Some(&payload),
        "fp16",
        "row_major",
        vec![vocab, hidden],
        payload.len() as u64,
        true,
        1.0,
        false,
    )
    .unwrap();
    w.finish_replicated_phase().unwrap();
    w.finish().unwrap();
}

fn snapshot_dir_hashes(dir: &Path) -> BTreeMap<String, (u64, Vec<u8>)> {
    let mut out = BTreeMap::new();
    for entry in fs::read_dir(dir).unwrap() {
        let entry = entry.unwrap();
        let p = entry.path();
        assert!(p.is_file(), "unexpected non-file entry '{}'", p.display());
        let name = entry.file_name().to_string_lossy().into_owned();
        let bytes = fs::read(&p).unwrap();
        out.insert(name, (fnv1a_64(&bytes), bytes));
    }
    out
}

#[test]
fn qwen2_llama3_deepseek_default_and_spm_profiles_stay_isolated() {
    let tmp = TempDirGuard::new("profiles");
    let toks = str_array_val(&["a", "<|im_end|>", "<tool_call>", "<unk>"]);
    let ttypes = u32_array_val(&[1, 3, 4, 2]);
    let merges = str_array_val(&[]);

    // 1. Qwen2 explicit pre -> NFC + Qwen2 split regex + ByteLevel(use_regex=false) + special flag split.
    let qwen_gguf = tmp.0.join("qwen2.gguf");
    write_minimal_gguf(
        &qwen_gguf,
        &[
            ("general.architecture", 8, str_val("qwen2")),
            ("tokenizer.ggml.model", 8, str_val("gpt2")),
            ("tokenizer.ggml.pre", 8, str_val("qwen2")),
            ("tokenizer.ggml.tokens", 9, toks.clone()),
            ("tokenizer.ggml.token_type", 9, ttypes.clone()),
            ("tokenizer.ggml.merges", 9, merges.clone()),
        ],
    );
    let (prof, doc) = synthesize_gguf_tokenizer_json(&qwen_gguf).unwrap();
    assert_eq!(prof, "qwen2");
    assert_eq!(doc["normalizer"]["type"], "NFC");
    assert_eq!(doc["pre_tokenizer"]["type"], "Sequence");
    assert_eq!(doc["pre_tokenizer"]["pretokenizers"][0]["type"], "Split");
    assert_eq!(
        doc["pre_tokenizer"]["pretokenizers"][1]["type"],
        "ByteLevel"
    );
    assert_eq!(doc["pre_tokenizer"]["pretokenizers"][1]["use_regex"], false);
    assert_eq!(doc["decoder"]["use_regex"], false);
    // CONTROL (3) -> special=true; USER_DEFINED (4) -> special=false.
    let added = doc["added_tokens"].as_array().unwrap();
    assert_eq!(added.len(), 2);
    assert_eq!(added[0]["content"], "<|im_end|>");
    assert_eq!(added[0]["special"], true);
    assert_eq!(added[1]["content"], "<tool_call>");
    assert_eq!(added[1]["special"], false);

    // 2. Llama3 -> NO NFC normalizer, uses \p{N}{1,3} instead of Qwen2 \p{N}.
    let llama3_gguf = tmp.0.join("llama3.gguf");
    write_minimal_gguf(
        &llama3_gguf,
        &[
            ("general.architecture", 8, str_val("llama")),
            ("tokenizer.ggml.model", 8, str_val("gpt2")),
            ("tokenizer.ggml.pre", 8, str_val("llama3")),
            ("tokenizer.ggml.tokens", 9, toks.clone()),
            ("tokenizer.ggml.merges", 9, merges.clone()),
        ],
    );
    let (prof, doc) = synthesize_gguf_tokenizer_json(&llama3_gguf).unwrap();
    assert_eq!(prof, "llama3");
    assert!(doc["normalizer"].is_null());
    assert!(
        doc["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
            .as_str()
            .unwrap()
            .contains(r"\p{N}{1,3}")
    );

    // 3. Default/unknown non-Qwen BPE -> stays plain GPT-2 ByteLevel(use_regex=true), NO NFC, NO Qwen rules.
    let gpt2_gguf = tmp.0.join("gpt2.gguf");
    write_minimal_gguf(
        &gpt2_gguf,
        &[
            ("general.architecture", 8, str_val("llama")),
            ("tokenizer.ggml.model", 8, str_val("gpt2")),
            ("tokenizer.ggml.pre", 8, str_val("default")),
            ("tokenizer.ggml.tokens", 9, toks.clone()),
            ("tokenizer.ggml.merges", 9, merges.clone()),
        ],
    );
    let (prof, doc) = synthesize_gguf_tokenizer_json(&gpt2_gguf).unwrap();
    assert_eq!(prof, "default");
    assert!(doc["normalizer"].is_null());
    assert_eq!(doc["pre_tokenizer"]["type"], "ByteLevel");
    assert_eq!(doc["pre_tokenizer"]["use_regex"], true);

    // 4. SentencePiece GGUF (`tokenizer.ggml.model == "llama"`) -> Metaspace/Replace + byte_fallback.
    let spm_gguf = tmp.0.join("spm.gguf");
    write_minimal_gguf(
        &spm_gguf,
        &[
            ("general.architecture", 8, str_val("llama")),
            ("tokenizer.ggml.model", 8, str_val("llama")),
            (
                "tokenizer.ggml.unknown_token_id",
                4,
                3u32.to_le_bytes().to_vec(),
            ),
            ("tokenizer.ggml.tokens", 9, toks),
            ("tokenizer.ggml.merges", 9, merges),
        ],
    );
    let (prof, doc) = synthesize_gguf_tokenizer_json(&spm_gguf).unwrap();
    assert_eq!(prof, "spm");
    assert_eq!(doc["model"]["byte_fallback"], true);
    assert_eq!(doc["model"]["unk_token"], "<unk>");
    assert_eq!(doc["normalizer"]["type"], "Sequence");
    assert!(doc["pre_tokenizer"].is_null());
}

#[test]
fn stale_gguf_pack_detector_and_inplace_refresh_preserve_weights() {
    let tmp = TempDirGuard::new("stale_refresh");
    let gguf = tmp.0.join("qwen2.gguf");
    write_minimal_gguf(
        &gguf,
        &[
            ("general.architecture", 8, str_val("qwen2")),
            ("tokenizer.ggml.model", 8, str_val("gpt2")),
            ("tokenizer.ggml.pre", 8, str_val("qwen2")),
            (
                "tokenizer.ggml.tokens",
                9,
                str_array_val(&["a", "<|im_end|>"]),
            ),
            ("tokenizer.ggml.merges", 9, str_array_val(&[])),
            (
                "tokenizer.ggml.eos_token_id",
                4,
                1u32.to_le_bytes().to_vec(),
            ),
            (
                "tokenizer.chat_template",
                8,
                str_val("{{ messages[0].content }}"),
            ),
        ],
    );
    let pack = tmp.0.join("legacy_pack");
    fs::create_dir_all(&pack).unwrap();
    write_dummy_onecw_rank(&pack.join("rank0.1cw"), 0, 1, "Qwen2ForCausalLM", 4, 8);
    let rank0_before = fs::read(pack.join("rank0.1cw")).unwrap();
    let cfg_bytes = serde_json::to_vec(&json!({
        "architectures": ["Qwen2ForCausalLM"],
        "gguf_architecture": "qwen2",
        "model_type": "qwen2",
        "vocab_size": 4,
        "hidden_size": 8
    }))
    .unwrap();
    fs::write(pack.join("config.json"), &cfg_bytes).unwrap();
    fs::write(
        pack.join("pack_meta.json"),
        serde_json::to_vec(&json!({
            "source_model": gguf.display().to_string(),
            "source_format": "gguf",
            "model_arch": "Qwen2ForCausalLM",
            "tp_size": 1,
            "pp_size": 1
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        pack.join("tokenizer.json"),
        serde_json::to_vec(&json!({
            "normalizer": null,
            "pre_tokenizer": {"type": "ByteLevel", "use_regex": true}
        }))
        .unwrap(),
    )
    .unwrap();

    assert!(!is_gguf_pack_tokenizer_current(&pack));
    let warn = detect_stale_gguf_tokenizer_pack(&pack).expect("must flag legacy R0 pack");
    assert!(warn.contains("--refresh-tokenizer"));

    let profile = refresh_gguf_tokenizer_in_pack(&gguf, &pack).unwrap();
    assert_eq!(profile, "qwen2");
    assert!(is_gguf_pack_tokenizer_current(&pack));
    assert!(detect_stale_gguf_tokenizer_pack(&pack).is_none());
    assert_eq!(fs::read(pack.join("rank0.1cw")).unwrap(), rank0_before);
    assert_eq!(fs::read(pack.join("config.json")).unwrap(), cfg_bytes);
    let meta: Value =
        serde_json::from_slice(&fs::read(pack.join("pack_meta.json")).unwrap()).unwrap();
    assert_eq!(meta["gguf_tokenizer_schema"], GGUF_TOKENIZER_SCHEMA_VERSION);
    assert_eq!(meta["gguf_tokenizer_pre"], "qwen2");
    assert_eq!(meta["tp_size"], 1);
    assert!(
        fs::read_dir(&pack).unwrap().all(|e| !e
            .unwrap()
            .file_name()
            .to_string_lossy()
            .ends_with(".tmp"))
    );
}

#[test]
fn refresh_rejects_non_gguf_empty_and_corrupt_targets_leaving_files_untouched() {
    let tmp = TempDirGuard::new("reject_targets");
    let gguf = tmp.0.join("qwen2_src.gguf");
    write_full_gguf(&gguf, "qwen2", "qwen2", 64, 8);

    // 1. Complete Safetensors VLM pack (reproduces RSI-0025 foreign target).
    let st_pack = tmp.0.join("qwen25_vl_safetensors_tp1");
    fs::create_dir_all(&st_pack).unwrap();
    write_dummy_onecw_rank(
        &st_pack.join("rank0.1cw"),
        0,
        1,
        "Qwen2_5_VLForConditionalGeneration",
        16,
        32,
    );
    fs::write(
        st_pack.join("config.json"),
        serde_json::to_vec_pretty(&json!({
            "architectures": ["Qwen2_5_VLForConditionalGeneration"],
            "model_type": "qwen2_5_vl",
            "vocab_size": 16,
            "hidden_size": 32
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        st_pack.join("tokenizer.json"),
        br#"{"version":"1.0","sentinel":"vlm_original"}"#,
    )
    .unwrap();
    fs::write(
        st_pack.join("tokenizer_config.json"),
        serde_json::to_vec_pretty(&json!({
            "chat_template": "<|vision_start|>{{ messages[0].content }}<|vision_end|>",
            "extra_vlm_key": true
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        st_pack.join("pack_meta.json"),
        serde_json::to_vec_pretty(&json!({
            "source_model": "/models/Qwen2.5-VL-3B-Instruct",
            "source_format": "safetensors",
            "model_arch": "Qwen2_5_VLForConditionalGeneration",
            "tp_size": 1,
            "pp_size": 1
        }))
        .unwrap(),
    )
    .unwrap();
    let st_before = snapshot_dir_hashes(&st_pack);
    let err = refresh_gguf_tokenizer_in_pack(&gguf, &st_pack).unwrap_err();
    assert!(
        err.to_string().contains("safetensors"),
        "expected safetensors rejection, got: {err:#}"
    );
    assert_eq!(snapshot_dir_hashes(&st_pack), st_before);

    // 2. Empty directory must fail and stay completely empty.
    let empty_dir = tmp.0.join("empty_target");
    fs::create_dir_all(&empty_dir).unwrap();
    let err = refresh_gguf_tokenizer_in_pack(&gguf, &empty_dir).unwrap_err();
    assert!(err.to_string().contains("pack_meta.json"));
    assert!(snapshot_dir_hashes(&empty_dir).is_empty());

    // 3. Incomplete directory with corrupt pack_meta.json must fail without modifying any file.
    let broken_dir = tmp.0.join("corrupt_meta_target");
    fs::create_dir_all(&broken_dir).unwrap();
    fs::write(broken_dir.join("tokenizer.json"), br#"{"keep":"me"}"#).unwrap();
    fs::write(broken_dir.join("pack_meta.json"), b"{\n").unwrap();
    let broken_before = snapshot_dir_hashes(&broken_dir);
    let err = refresh_gguf_tokenizer_in_pack(&gguf, &broken_dir).unwrap_err();
    assert!(err.to_string().contains("corrupt pack_meta.json"));
    assert_eq!(snapshot_dir_hashes(&broken_dir), broken_before);

    // 4. Non-GGUF source must also be rejected before touching a valid GGUF pack.
    let valid_pack = tmp.0.join("valid_gguf_pack");
    pack_gguf_to_onecw(&gguf, &valid_pack, 1, 1, false).unwrap();
    let valid_before = snapshot_dir_hashes(&valid_pack);
    let st_source_dir = tmp.0.join("hf_st_src");
    fs::create_dir_all(&st_source_dir).unwrap();
    fs::write(st_source_dir.join("model.safetensors"), b"not_gguf").unwrap();
    let err = refresh_gguf_tokenizer_in_pack(&st_source_dir, &valid_pack).unwrap_err();
    assert!(err.to_string().contains("GGUF source"));
    assert_eq!(snapshot_dir_hashes(&valid_pack), valid_before);
}

#[test]
fn refresh_rejects_missing_shards_corrupt_1cw_and_mismatched_gguf_sources() {
    let tmp = TempDirGuard::new("mismatch_sources");
    let qwen_gguf = tmp.0.join("qwen2_a.gguf");
    write_full_gguf(&qwen_gguf, "qwen2", "qwen2", 64, 8);
    let pack = tmp.0.join("pack_tp2");
    pack_gguf_to_onecw(&qwen_gguf, &pack, 2, 1, true).unwrap();

    // Downgrade tokenizer.json + remove schema stamp to simulate a legacy pack.
    fs::write(pack.join("tokenizer.json"), br#"{"legacy":true}"#).unwrap();
    let mut meta: Value =
        serde_json::from_slice(&fs::read(pack.join("pack_meta.json")).unwrap()).unwrap();
    meta.as_object_mut()
        .unwrap()
        .remove("gguf_tokenizer_schema");
    meta.as_object_mut().unwrap().remove("gguf_tokenizer_pre");
    fs::write(
        pack.join("pack_meta.json"),
        serde_json::to_vec_pretty(&meta).unwrap(),
    )
    .unwrap();
    let baseline = snapshot_dir_hashes(&pack);

    // 1. Wrong architecture GGUF (llama3 vs qwen2 pack) -> rejected, target untouched.
    let llama_gguf = tmp.0.join("llama3_other.gguf");
    write_full_gguf(&llama_gguf, "llama", "llama3", 64, 8);
    assert!(refresh_gguf_tokenizer_in_pack(&llama_gguf, &pack).is_err());
    assert_eq!(snapshot_dir_hashes(&pack), baseline);

    // 2. Same architecture, different model dimensions (hidden=128 vs 64) -> rejected.
    let qwen_big = tmp.0.join("qwen2_big.gguf");
    write_full_gguf(&qwen_big, "qwen2", "qwen2", 128, 8);
    assert!(refresh_gguf_tokenizer_in_pack(&qwen_big, &pack).is_err());
    assert_eq!(snapshot_dir_hashes(&pack), baseline);

    // 3. Same architecture & dimensions, different existing source file -> rejected.
    let qwen_other = tmp.0.join("qwen2_other.gguf");
    write_full_gguf(&qwen_other, "qwen2", "qwen2", 64, 8);
    assert!(refresh_gguf_tokenizer_in_pack(&qwen_other, &pack).is_err());
    assert_eq!(snapshot_dir_hashes(&pack), baseline);

    // 4. Missing rank1.1cw shard -> rejected, remaining files untouched.
    let rank1_bytes = fs::read(pack.join("rank1.1cw")).unwrap();
    fs::remove_file(pack.join("rank1.1cw")).unwrap();
    let missing_r1 = snapshot_dir_hashes(&pack);
    let err = refresh_gguf_tokenizer_in_pack(&qwen_gguf, &pack).unwrap_err();
    assert!(err.to_string().contains("rank1.1cw"));
    assert_eq!(snapshot_dir_hashes(&pack), missing_r1);

    // 5. Corrupt rank1.1cw header -> rejected, all files untouched.
    fs::write(pack.join("rank1.1cw"), b"CORRUPT_HEADER").unwrap();
    let corrupt_r1 = snapshot_dir_hashes(&pack);
    assert!(refresh_gguf_tokenizer_in_pack(&qwen_gguf, &pack).is_err());
    assert_eq!(snapshot_dir_hashes(&pack), corrupt_r1);

    // Restore rank1.1cw and verify valid matching source refreshes losslessly.
    fs::write(pack.join("rank1.1cw"), &rank1_bytes).unwrap();
    let profile = refresh_gguf_tokenizer_in_pack(&qwen_gguf, &pack).unwrap();
    assert_eq!(profile, "qwen2");
    assert_eq!(fs::read(pack.join("rank1.1cw")).unwrap(), rank1_bytes);
    assert!(is_gguf_pack_tokenizer_current(&pack));
}

#[test]
fn refresh_rolls_back_all_files_on_interrupted_commit() {
    let tmp = TempDirGuard::new("rollback");
    let gguf = tmp.0.join("qwen2_rb.gguf");
    write_full_gguf(&gguf, "qwen2", "qwen2", 64, 8);
    let pack = tmp.0.join("pack_rb");
    pack_gguf_to_onecw(&gguf, &pack, 1, 1, false).unwrap();

    // Put distinct sentinel contents into all three mutable target files.
    fs::write(pack.join("tokenizer.json"), br#"{"sentinel":"old_tok"}"#).unwrap();
    fs::write(
        pack.join("tokenizer_config.json"),
        br#"{"chat_template":"old_tpl"}"#,
    )
    .unwrap();
    let mut meta: Value =
        serde_json::from_slice(&fs::read(pack.join("pack_meta.json")).unwrap()).unwrap();
    meta.as_object_mut()
        .unwrap()
        .remove("gguf_tokenizer_schema");
    meta.as_object_mut().unwrap().remove("gguf_tokenizer_pre");
    fs::write(
        pack.join("pack_meta.json"),
        serde_json::to_vec_pretty(&meta).unwrap(),
    )
    .unwrap();
    let before = snapshot_dir_hashes(&pack);

    // Inject an I/O interruption on commit step 0 (tokenizer.json), step 1 (tokenizer_config.json),
    // and step 2 (pack_meta.json): every failure must roll back all files and clean up all temps.
    for fail_at in 0..3usize {
        let mut step = 0usize;
        let err = refresh_gguf_tokenizer_in_pack_with(&gguf, &pack, |from, to| {
            let cur = step;
            step += 1;
            if cur == fail_at {
                return Err(io::Error::other(format!("simulated interrupt at {cur}")));
            }
            fs::rename(from, to)
        })
        .unwrap_err();
        assert!(
            err.to_string().contains("interrupted"),
            "fail_at={fail_at}: unexpected error {err:#}"
        );
        assert_eq!(
            snapshot_dir_hashes(&pack),
            before,
            "fail_at={fail_at}: target directory must be byte-for-byte identical after rollback"
        );
    }

    // A clean retry after interrupted commits succeeds completely.
    let profile = refresh_gguf_tokenizer_in_pack(&gguf, &pack).unwrap();
    assert_eq!(profile, "qwen2");
    assert!(is_gguf_pack_tokenizer_current(&pack));
}
