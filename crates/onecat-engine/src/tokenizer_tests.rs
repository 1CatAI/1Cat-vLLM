// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Unit tests for pure-Rust Mistral Tekken v15 tokenizer & OnecatTokenizer.

use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use serde_json::{Value, json};
use tokio::sync::mpsc;

use super::*;
use crate::scheduler::decode_token_with_raw_bytes;

const TEST_TEKKEN_PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

fn build_synthetic_tekken_v15_json(extra_merges: &[&[u8]]) -> String {
    let b64 = |bytes: &[u8]| base64::engine::general_purpose::STANDARD.encode(bytes);
    let mut vocab: Vec<Value> = Vec::with_capacity(256 + extra_merges.len());
    for byte in 0u16..256 {
        let raw = [byte as u8];
        let token_str = std::str::from_utf8(&raw).ok().map(ToOwned::to_owned);
        vocab.push(json!({
            "rank": byte,
            "token_bytes": b64(&raw),
            "token_str": token_str,
        }));
    }
    for (idx, bytes) in extra_merges.iter().enumerate() {
        let rank = 256 + idx;
        let token_str = std::str::from_utf8(bytes).ok().map(ToOwned::to_owned);
        vocab.push(json!({
            "rank": rank,
            "token_bytes": b64(bytes),
            "token_str": token_str,
        }));
    }
    let default_num_special = 1000usize;
    let total_vocab = default_num_special + vocab.len();
    let doc = json!({
        "config": {
            "pattern": TEST_TEKKEN_PATTERN,
            "num_vocab_tokens": total_vocab,
            "default_vocab_size": total_vocab,
            "default_num_special_tokens": default_num_special,
            "version": "v15"
        },
        "special_tokens": [
            {"rank": 0, "token_str": "<unk>", "is_control": true},
            {"rank": 1, "token_str": "<s>", "is_control": true},
            {"rank": 2, "token_str": "</s>", "is_control": true},
            {"rank": 3, "token_str": "[INST]", "is_control": true},
            {"rank": 4, "token_str": "[/INST]", "is_control": true},
            {"rank": 5, "token_str": "[AVAILABLE_TOOLS]", "is_control": true},
            {"rank": 6, "token_str": "[/AVAILABLE_TOOLS]", "is_control": true},
            {"rank": 7, "token_str": "[TOOL_RESULTS]", "is_control": true},
            {"rank": 8, "token_str": "[/TOOL_RESULTS]", "is_control": true},
            {"rank": 9, "token_str": "[TOOL_CALLS]", "is_control": true},
            {"rank": 10, "token_str": "[IMG]", "is_control": true},
            {"rank": 11, "token_str": "<pad>", "is_control": true},
            {"rank": 17, "token_str": "[SYSTEM_PROMPT]", "is_control": true},
            {"rank": 18, "token_str": "[/SYSTEM_PROMPT]", "is_control": true},
            {"rank": 19, "token_str": "[TOOL_CONTENT]", "is_control": true},
            {"rank": 32, "token_str": "[ARGS]", "is_control": true},
            {"rank": 33, "token_str": "[CALL_ID]", "is_control": true},
            {"rank": 34, "token_str": "[THINK]", "is_control": false},
            {"rank": 35, "token_str": "[/THINK]", "is_control": false},
            {"rank": 36, "token_str": "[MODEL_SETTINGS]", "is_control": true},
            {"rank": 37, "token_str": "[/MODEL_SETTINGS]", "is_control": true},
            {"rank": 38, "token_str": "<SPECIAL_38>", "is_control": true}
        ],
        "vocab": vocab,
        "model_settings_builder": {
            "reasoning_effort": {
                "type": "enum",
                "accepts_none": true,
                "default": "high",
                "values": ["low", "high", "max"]
            }
        }
    });
    doc.to_string()
}

fn temp_test_dir(tag: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "onecat_tekken_test_{tag}_{}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn tekken_v15_priority_rank_bpe_merge_and_roundtrip() {
    // Ranks: 256="ll", 257="llo", 258="he", 259="hell", 260=" world"
    // Notice "ll" (256) < "llo" (257) < "he" (258) < "hell" (259) and "hello" is absent:
    // Priority-rank BPE MUST merge "ll" -> "llo", then "he", yielding ["he", "llo"] (NOT ["hell", "o"]).
    let json = build_synthetic_tekken_v15_json(&[b"ll", b"llo", b"he", b"hell", b" world"]);
    let tok = TekkenTokenizer::from_json_str(&json).unwrap();
    assert_eq!(tok.version(), "v15");
    assert_eq!(tok.num_special_tokens(), 1000);
    assert_eq!(tok.vocab_size(), 1261);
    assert!(tok.model_settings_builder().is_some());

    let ids = tok.encode("hello world", false).unwrap();
    assert_eq!(ids, vec![1000 + 258, 1000 + 257, 1000 + 260]);
    assert_eq!(tok.decode(&ids, true), "hello world");
    assert_eq!(tok.decode(&ids, false), "hello world");

    // Repeated characters tie-break leftmost: "aaa" with rank("aa")=256 -> ["aa", "a"].
    let json_tie = build_synthetic_tekken_v15_json(&[b"aa"]);
    let tok_tie = TekkenTokenizer::from_json_str(&json_tie).unwrap();
    let ids_tie = tok_tie.encode("aaa", false).unwrap();
    assert_eq!(ids_tie, vec![1000 + 256, 1000 + u32::from(b'a')]);
    assert_eq!(tok_tie.decode(&ids_tie, true), "aaa");
}

#[test]
fn tekken_v15_special_tokens_longest_match_and_placeholder_exclusion() {
    let json = build_synthetic_tekken_v15_json(&[b"hi", b"ok", b"plan"]);
    let tok = TekkenTokenizer::from_json_str(&json).unwrap();

    let prompt = "<s>[MODEL_SETTINGS]{\"reasoning_effort\":\"high\"}[/MODEL_SETTINGS][INST]hi[/INST][THINK]plan[/THINK]ok</s>";
    let ids_special = tok.encode(prompt, true).unwrap();
    assert_eq!(ids_special[0], 1); // <s>
    assert_eq!(ids_special[1], 36); // [MODEL_SETTINGS]
    assert!(ids_special.contains(&37)); // [/MODEL_SETTINGS]
    assert!(ids_special.contains(&3)); // [INST]
    assert!(ids_special.contains(&4)); // [/INST]
    assert!(ids_special.contains(&34)); // [THINK]
    assert!(ids_special.contains(&35)); // [/THINK]
    assert_eq!(*ids_special.last().unwrap(), 2); // </s>

    // Full decode keeps all control tokens; skip_special keeps [THINK]/[/THINK] (is_control=false)
    // while omitting control tokens (<s>, [INST], [/INST], [MODEL_SETTINGS], </s>).
    assert_eq!(tok.decode(&ids_special, false), prompt);
    assert_eq!(
        tok.decode(&ids_special, true),
        "{\"reasoning_effort\":\"high\"}hi[THINK]plan[/THINK]ok"
    );

    // add_special_tokens = false MUST encode the literal characters via regex + BPE without special IDs.
    let ids_plain = tok.encode("<s>[INST]hi[/INST]", false).unwrap();
    assert!(ids_plain.iter().all(|&id| id >= 1000));
    assert_eq!(tok.decode(&ids_plain, true), "<s>[INST]hi[/INST]");

    // Placeholder `<SPECIAL_38>` / `<SPECIAL_99>` MUST NOT be matched as special tokens.
    let ids_ph = tok.encode("<SPECIAL_38><SPECIAL_99>", true).unwrap();
    assert!(ids_ph.iter().all(|&id| id >= 1000));
    assert_eq!(tok.decode(&ids_ph, true), "<SPECIAL_38><SPECIAL_99>");
}

#[test]
fn tekken_v15_utf8_split_bytes_raw_bytes_and_toktrie_export() {
    // 4-byte emoji `🚀` = [0xF0, 0x9F, 0x9A, 0x80]; split into 2-byte prefix + 2-byte suffix.
    // Also include a binary [0xFF, 0xFE] entry to ensure to_toktrie_bytes strips unsafe 0xFF-prefixed multi-byte tokens.
    let json = build_synthetic_tekken_v15_json(&[&[0xF0, 0x9F], &[0x9A, 0x80], &[0xFF, 0xFE]]);
    let tok = TekkenTokenizer::from_json_str(&json).unwrap();

    let ids = tok.encode("🚀", false).unwrap();
    assert_eq!(ids, vec![1000 + 256, 1000 + 257]);
    assert_eq!(tok.decode(&ids, true), "🚀");

    // Raw bytes for split UTF-8 tokens, control tokens, and non-control [THINK].
    let (_, b0) = decode_token_with_raw_bytes(&tok, 1000 + 256);
    let (_, b1) = decode_token_with_raw_bytes(&tok, 1000 + 257);
    assert_eq!(b0.as_deref(), Some(&[0xF0, 0x9F][..]));
    assert_eq!(b1.as_deref(), Some(&[0x9A, 0x80][..]));

    let (eos_lbl, eos_bytes) = decode_token_with_raw_bytes(&tok, 2);
    assert_eq!(eos_lbl, "</s>");
    assert!(eos_bytes.is_none());

    let (tc_lbl, tc_bytes) = decode_token_with_raw_bytes(&tok, 9);
    assert_eq!(tc_lbl, "[TOOL_CALLS]");
    assert!(tc_bytes.is_none());

    let (think_lbl, think_bytes) = decode_token_with_raw_bytes(&tok, 34);
    assert_eq!(think_lbl, "[THINK]");
    assert_eq!(think_bytes.as_deref(), Some(b"[THINK]".as_slice()));

    // TokTrie byte table: control tokens marked with 0xFF; [THINK]/[/THINK] unmarked;
    // single byte [0xFF] intact; multi-byte [0xFF, 0xFE] emptied.
    let words = tok.to_toktrie_bytes(0xFF);
    assert_eq!(words.len(), tok.vocab_size());
    assert_eq!(words[2], b"\xff</s>");
    assert_eq!(words[9], b"\xff[TOOL_CALLS]");
    assert_eq!(words[32], b"\xff[ARGS]");
    assert_eq!(words[33], b"\xff[CALL_ID]");
    assert_eq!(words[34], b"[THINK]");
    assert_eq!(words[35], b"[/THINK]");
    assert_eq!(words[1000 + 255], vec![0xFF]);
    assert_eq!(words[1000 + 256], vec![0xF0, 0x9F]);
    assert!(words[1000 + 258].is_empty());
}

#[test]
fn onecat_tokenizer_loads_tekken_fallback_and_preserves_hf_priority() {
    let dir = temp_test_dir("fallback");
    let tekken_path = dir.join("tekken.json");
    fs::write(&tekken_path, build_synthetic_tekken_v15_json(&[b"hello"])).unwrap();

    // 1. Only tekken.json present -> loads Tekken backend.
    let tok = OnecatTokenizer::from_model_dirs(&dir, &dir).unwrap();
    assert!(tok.is_tekken());
    let prompt_ids = tok.encode_prompt("<s>[INST]hello[/INST]").unwrap();
    assert_eq!(prompt_ids, vec![1, 3, 1000 + 256, 4]);
    assert_eq!(tok.decode(&prompt_ids, true).unwrap(), "hello");
    assert_eq!(tok.token_to_id("[TOOL_CALLS]"), Some(9));
    assert_eq!(tok.token_to_id("[THINK]"), Some(34));

    // 2. When tokenizer.json is also present -> HF tokenizer.json takes precedence.
    let hf_json = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"hello":0},"unk_token":"hello"}}"#;
    fs::write(dir.join("tokenizer.json"), hf_json).unwrap();
    let tok_hf = OnecatTokenizer::from_model_dirs(&dir, &dir).unwrap();
    assert!(!tok_hf.is_tekken());
    assert_eq!(tok_hf.encode_prompt("hello").unwrap(), vec![0]);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn tekken_streaming_detokenizer_preserves_mistral_control_tags_and_split_utf8() {
    let json = build_synthetic_tekken_v15_json(&[
        b"plan",
        b"get_weather",
        b"call_1",
        b"{\"q\":\"",
        &[0xF0, 0x9F],
        &[0x9A, 0x80],
        b"\"}",
    ]);
    let tok = OnecatTokenizer::from_tekken(TekkenTokenizer::from_json_str(&json).unwrap());

    let (tx, mut rx) = mpsc::unbounded_channel();
    let kv_pool = onecat_kv::PagedKvPool::new(64, 16, false);
    let mut sched_detok =
        crate::scheduler::ContinuousScheduler::new(kv_pool, 4, 4, 64, 128, false, 0, 0, vec![2])
            .with_vocab_size(tok.vocab_size());
    sched_detok.enqueue(crate::request::GenerateRequest {
        lora_adapter: None,
        id: 1,
        prompt_tokens: vec![1, 3, 1000 + 256, 4],
        vision_images: Vec::new(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling: crate::request::SamplingParams::default(),
        token_mask: None,
        prefix_leader_id: None,
        priority: 0,
        cancel: crate::request::CancellationToken::new(),
        tx,
    });

    // Emit: [THINK] plan [/THINK] [TOOL_CALLS] get_weather [CALL_ID] call_1 [ARGS] {"q":" 🚀 "} </s>
    let seq_tokens: &[i32] = &[
        34, 1256, 35, 9, 1257, 33, 1258, 32, 1259, 1260, 1261, 1262, 2,
    ];
    let step = sched_detok.schedule_next().unwrap();
    let crate::scheduler::ScheduledWork::Standard(first_step) = step else {
        panic!("expected standard prefill step");
    };
    sched_detok.commit_step(&first_step, &[seq_tokens[0]], &tok);
    for &tid in &seq_tokens[1..] {
        let work = sched_detok.schedule_next().unwrap();
        let crate::scheduler::ScheduledWork::Standard(dec_step) = work else {
            panic!("expected standard decode step");
        };
        sched_detok.commit_step(&dec_step, &[tid], &tok);
    }

    let mut assembled = String::new();
    let mut saw_stop = false;
    while let Ok(out) = rx.try_recv() {
        assembled.push_str(&out.text_delta);
        if out.finish_reason == Some(crate::request::FinishReason::Stop) {
            saw_stop = true;
        }
    }
    assert!(saw_stop);
    assert_eq!(
        assembled,
        "[THINK]plan[/THINK][TOOL_CALLS]get_weather[CALL_ID]call_1[ARGS]{\"q\":\"🚀\"}"
    );
}
