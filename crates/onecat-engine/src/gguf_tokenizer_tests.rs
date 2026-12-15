// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — End-to-end token-ID tests for GGUF-synthesized tokenizers using HF `tokenizers`.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use onecat_weights::{align_up, synthesize_gguf_tokenizer_json};
use tokenizers::Tokenizer;

struct TempDirGuard(PathBuf);
impl TempDirGuard {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "onecat_eng_gtok_{tag}_{}_{}",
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

fn write_gguf(path: &Path, kvs: &[(&str, u32, Vec<u8>)]) {
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&0u64.to_le_bytes());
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

/// Complete GPT-2 byte-level 256-entry base alphabet plus targeted multi-byte merges for testing
/// period+LF, multi-newline, contraction, single-vs-3-digit splitting, and NFC vs NFD behavior.
fn byte_level_alphabet() -> Vec<String> {
    let mut bs: Vec<u8> = (b'!'..=b'~')
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .collect();
    let mut cs: Vec<u32> = bs.iter().map(|&b| u32::from(b)).collect();
    let mut n = 0u32;
    for b in 0u8..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut map = vec![String::new(); 256];
    for (b, c) in bs.into_iter().zip(cs) {
        map[usize::from(b)] = char::from_u32(c).unwrap().to_string();
    }
    map
}

fn encode_byte_level(alpha: &[String], text: &str) -> String {
    text.as_bytes()
        .iter()
        .map(|&b| alpha[usize::from(b)].as_str())
        .collect()
}

fn synth_tokenizer_with_pre(tmp: &Path, tag: &str, arch: &str, pre: &str) -> Tokenizer {
    let alpha = byte_level_alphabet();
    let lf = &alpha[usize::from(b'\n')];
    let dot_lf = format!(".{lf}");
    let lf2 = format!("{lf}{lf}");
    let lf3 = format!("{lf2}{lf}");
    let e_acute = encode_byte_level(&alpha, "\u{00e9}"); // UTF-8 C3 A9
    let e_acute_0 = alpha[0xC3].clone();
    let e_acute_1 = alpha[0xA9].clone();
    let comb_acute = encode_byte_level(&alpha, "\u{0301}"); // UTF-8 CC 81
    let comb_0 = alpha[0xCC].clone();
    let comb_1 = alpha[0x81].clone();

    let mut vocab: Vec<String> = alpha.clone();
    let extras = [
        dot_lf.as_str(),
        lf2.as_str(),
        lf3.as_str(),
        "'T",
        "'L",
        "'LL",
        "12",
        "123",
        e_acute.as_str(),
        comb_acute.as_str(),
    ];
    for e in extras {
        vocab.push(e.to_string());
    }
    let merges = vec![
        format!(". {lf}"),
        format!("{lf} {lf}"),
        format!("{lf2} {lf}"),
        "' T".to_string(),
        "' L".to_string(),
        "'L L".to_string(),
        "1 2".to_string(),
        "12 3".to_string(),
        format!("{e_acute_0} {e_acute_1}"),
        format!("{comb_0} {comb_1}"),
    ];
    let vocab_refs: Vec<&str> = vocab.iter().map(String::as_str).collect();
    let merge_refs: Vec<&str> = merges.iter().map(String::as_str).collect();

    let gguf = tmp.join(format!("{tag}.gguf"));
    write_gguf(
        &gguf,
        &[
            ("general.architecture", 8, str_val(arch)),
            ("tokenizer.ggml.model", 8, str_val("gpt2")),
            ("tokenizer.ggml.pre", 8, str_val(pre)),
            ("tokenizer.ggml.tokens", 9, str_array_val(&vocab_refs)),
            ("tokenizer.ggml.merges", 9, str_array_val(&merge_refs)),
        ],
    );
    let pack = tmp.join(format!("pack_{tag}"));
    fs::create_dir_all(&pack).unwrap();
    let (_, doc) = synthesize_gguf_tokenizer_json(&gguf).unwrap();
    fs::write(pack.join("tokenizer.json"), doc.to_string()).unwrap();
    Tokenizer::from_file(pack.join("tokenizer.json")).unwrap()
}

#[test]
fn gguf_synthesized_qwen2_vs_llama3_vs_default_produce_exact_token_ids() {
    let tmp = TempDirGuard::new("ids");
    let qwen = synth_tokenizer_with_pre(&tmp.0, "qwen2", "qwen2", "qwen2");
    let llama3 = synth_tokenizer_with_pre(&tmp.0, "llama3", "llama", "llama3");
    let gpt2 = synth_tokenizer_with_pre(&tmp.0, "default", "llama", "default");

    let id_dot_lf = 256u32;
    let id_lf2 = 257u32;
    let id_lf3 = 258u32;
    let id_apostrophe_t = 259u32;
    let id_apostrophe_ll = 261u32;
    let id_123 = 263u32;
    let id_e_acute = 264u32;
    let id_comb_acute = 265u32;

    // 1. Period + LF merges under Qwen2/Llama3, stays split under GPT-2 default.
    let q_dot = qwen.encode(".\n", false).unwrap().get_ids().to_vec();
    let g_dot = gpt2.encode(".\n", false).unwrap().get_ids().to_vec();
    assert_eq!(q_dot, vec![id_dot_lf]);
    assert_eq!(g_dot, vec![u32::from(b'.'), u32::from(b'\n')]);

    // 2. Repeated newlines merge into \n\n and \n\n\n under Qwen2.
    assert_eq!(
        qwen.encode("a\n\nb\n\n\nc", false).unwrap().get_ids(),
        &[
            u32::from(b'a'),
            id_lf2,
            u32::from(b'b'),
            id_lf3,
            u32::from(b'c')
        ]
    );

    // 3. Uppercase contractions (?i:'t|'ll) stay atomic under Qwen2/Llama3.
    let q_contr = qwen.encode("DON'T I'LL", false).unwrap().get_ids().to_vec();
    assert!(q_contr.contains(&id_apostrophe_t));
    assert!(q_contr.contains(&id_apostrophe_ll));
    let g_contr = gpt2.encode("DON'T", false).unwrap().get_ids().to_vec();
    assert!(!g_contr.contains(&id_apostrophe_t));

    // 4. Digits: Qwen2 splits single digit (\p{N}), Llama3 groups up to 3 (\p{N}{1,3}).
    assert_eq!(
        qwen.encode("123", false).unwrap().get_ids(),
        &[u32::from(b'1'), u32::from(b'2'), u32::from(b'3')]
    );
    assert_eq!(llama3.encode("123", false).unwrap().get_ids(), &[id_123]);

    // 5. Unicode NFC: Qwen2 normalizes NFD `e\u{0301}` to NFC `\u{00e9}`, Llama3 & GPT-2 do NOT!
    let nfc = "caf\u{00e9}";
    let nfd = "cafe\u{0301}";
    let q_nfc = qwen.encode(nfc, false).unwrap().get_ids().to_vec();
    let q_nfd = qwen.encode(nfd, false).unwrap().get_ids().to_vec();
    assert_eq!(q_nfc, q_nfd);
    assert_eq!(*q_nfd.last().unwrap(), id_e_acute);

    let l_nfd = llama3.encode(nfd, false).unwrap().get_ids().to_vec();
    assert_eq!(*l_nfd.last().unwrap(), id_comb_acute);
    let g_nfd = gpt2.encode(nfd, false).unwrap().get_ids().to_vec();
    assert_eq!(*g_nfd.last().unwrap(), id_comb_acute);
}

#[test]
fn gguf_synthesized_sentencepiece_encodes_and_decodes_cleanly() {
    let tmp = TempDirGuard::new("spm");
    let gguf = tmp.0.join("llama2_spm.gguf");
    let vocab = [
        "<unk>",
        "\u{2581}",
        "H",
        "i",
        "\u{2581}H",
        "\u{2581}Hi",
        "!",
    ];
    let merges = ["\u{2581} H", "\u{2581}H i"];
    write_gguf(
        &gguf,
        &[
            ("general.architecture", 8, str_val("llama")),
            ("tokenizer.ggml.model", 8, str_val("llama")),
            (
                "tokenizer.ggml.unknown_token_id",
                4,
                0u32.to_le_bytes().to_vec(),
            ),
            ("tokenizer.ggml.tokens", 9, str_array_val(&vocab)),
            ("tokenizer.ggml.merges", 9, str_array_val(&merges)),
        ],
    );
    let pack = tmp.0.join("pack_spm");
    fs::create_dir_all(&pack).unwrap();
    let (_, doc) = synthesize_gguf_tokenizer_json(&gguf).unwrap();
    fs::write(pack.join("tokenizer.json"), doc.to_string()).unwrap();
    let tok = Tokenizer::from_file(pack.join("tokenizer.json")).unwrap();
    let ids = tok.encode("Hi!", false).unwrap().get_ids().to_vec();
    assert_eq!(ids, vec![5, 6]);
    assert_eq!(tok.decode(&ids, true).unwrap(), "Hi!");
}
