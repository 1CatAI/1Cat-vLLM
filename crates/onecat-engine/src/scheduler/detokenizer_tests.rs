// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Unit tests for incremental detokenizer, structural tags, stop strings,
// and RSI-0018 mid-UTF-8 budget truncation vs genuine U+FFFD preservation.

use super::*;

fn byte_to_gpt2_char(b: u8) -> char {
    match b {
        0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF => char::from(b),
        0x00..=0x20 => char::from_u32(0x100 + u32::from(b)).unwrap(),
        0x7F..=0xA0 => char::from_u32(0x121 + u32::from(b - 0x7F)).unwrap(),
        0xAD => char::from_u32(0x143).unwrap(),
    }
}

fn bytes_to_gpt2_piece(bytes: &[u8]) -> String {
    bytes.iter().copied().map(byte_to_gpt2_char).collect()
}

fn json_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn thinking_tokenizer() -> Tokenizer {
    let json = r#"{
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 2, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 3, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": null,
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": {"hello": 0, "world": 1},
            "unk_token": "hello"
        }
    }"#;
    let tok = Tokenizer::from_bytes(json.as_bytes()).unwrap();
    assert_eq!(tok.id_to_token(3).as_deref(), Some("</think>"));
    tok
}

#[test]
fn preserved_structural_tag_persists_in_decoded_text() {
    let tok = thinking_tokenizer();
    let (tx, mut rx) = mpsc::unbounded_channel();
    let mut detok = SeqDetokState::new(4, 0, Vec::new(), tx);

    let think_end = DeferredToken {
        seq_id: 1,
        token_id: 3,
        is_eos: false,
        finish_reason: None,
        completion_tokens: 1,
        logprob_info: None,
    };
    assert!(!emit_deferred_token(&mut detok, &think_end, &tok));
    assert_eq!(detok.decoded_text, "</think>");
    let out = rx.try_recv().unwrap();
    assert_eq!(out.text_delta, "</think>");
    assert!(out.finish_reason.is_none());

    let hello = DeferredToken {
        seq_id: 1,
        token_id: 0,
        is_eos: false,
        finish_reason: None,
        completion_tokens: 2,
        logprob_info: None,
    };
    assert!(!emit_deferred_token(&mut detok, &hello, &tok));
    assert_eq!(detok.decoded_text, "</think>hello");
}

#[test]
fn preserved_structural_tag_in_stop_strings_stops_without_persisting() {
    let tok = thinking_tokenizer();
    let (tx, mut rx) = mpsc::unbounded_channel();
    let mut detok = SeqDetokState::new(4, 0, vec!["</think>".to_string()], tx);

    let think_end = DeferredToken {
        seq_id: 1,
        token_id: 3,
        is_eos: false,
        finish_reason: None,
        completion_tokens: 1,
        logprob_info: None,
    };
    assert!(emit_deferred_token(&mut detok, &think_end, &tok));
    assert_eq!(detok.decoded_text, "");
    let out = rx.try_recv().unwrap();
    assert_eq!(out.text_delta, "");
    assert_eq!(out.finish_reason, Some(FinishReason::Stop));
}

fn gemma4_tokenizer() -> Tokenizer {
    let json = r#"{
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 13, "content": "<|channel>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 14, "content": "<channel|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 15, "content": "<|tool_call>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 16, "content": "<tool_call|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 17, "content": "<|\"|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 18, "content": "<turn|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 19, "content": "<|turn>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 20, "content": "<eos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 21, "content": "<bos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 22, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": null,
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": {"type": "Fuse"},
        "model": {
            "type": "WordLevel",
            "vocab": {
                "thought": 0,
                "\n": 1,
                "15": 2,
                "*": 3,
                "14": 4,
                "=": 5,
                "210": 6,
                ".": 7,
                "Paris": 8,
                "call:get_weather": 9,
                "{city:": 10,
                "Tokyo": 11,
                "}": 12
            },
            "unk_token": "thought"
        }
    }"#;
    Tokenizer::from_bytes(json.as_bytes()).unwrap()
}

fn emit_seq(tok: &Tokenizer, ids: &[i32], stop_strings: Vec<String>) -> (String, String, bool) {
    let (tx, mut rx) = mpsc::unbounded_channel();
    let mut detok = SeqDetokState::new(4, 0, stop_strings, tx);
    let mut streamed = String::new();
    let mut stopped = false;
    for (idx, &token_id) in ids.iter().enumerate() {
        let item = DeferredToken {
            seq_id: 1,
            token_id,
            is_eos: false,
            finish_reason: None,
            completion_tokens: idx + 1,
            logprob_info: None,
        };
        stopped = emit_deferred_token(&mut detok, &item, tok);
        let out = rx.try_recv().unwrap();
        streamed.push_str(&out.text_delta);
        if stopped {
            break;
        }
    }
    (streamed, detok.decoded_text, stopped)
}

#[test]
fn gemma4_channel_tags_preserved_and_turn_control_tokens_stripped() {
    let tok = gemma4_tokenizer();
    let ids = [13, 0, 1, 2, 3, 4, 5, 6, 7, 14, 8, 18, 19, 20, 21, 22];
    let (streamed, decoded, stopped) = emit_seq(&tok, &ids, Vec::new());
    assert!(!stopped);
    assert_eq!(streamed, "<|channel>thought\n15*14=210.<channel|>Paris");
    assert_eq!(decoded, streamed);
}

#[test]
fn gemma4_tool_call_and_escape_quote_tags_preserved_while_turn_stripped() {
    let tok = gemma4_tokenizer();
    let ids = [15, 9, 10, 17, 11, 17, 12, 16, 18];
    let (streamed, decoded, stopped) = emit_seq(&tok, &ids, Vec::new());
    assert!(!stopped);
    assert_eq!(
        streamed,
        "<|tool_call>call:get_weather{city:<|\"|>Tokyo<|\"|>}<tool_call|>"
    );
    assert_eq!(decoded, streamed);
}

#[test]
fn gemma4_channel_close_respects_explicit_stop_string() {
    let tok = gemma4_tokenizer();
    let ids = [13, 0, 1, 2, 14, 8];
    let (streamed, decoded, stopped) = emit_seq(&tok, &ids, vec!["<channel|>".to_string()]);
    assert!(stopped);
    assert_eq!(streamed, "<|channel>thought\n15");
    assert_eq!(decoded, streamed);
}

fn stop_seq_tokenizer() -> Tokenizer {
    let json = r#"{
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 8, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": null,
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": {"type": "Fuse"},
        "model": {
            "type": "WordLevel",
            "vocab": {
                "hello ": 0,
                "STOP": 1,
                "_NOW": 2,
                "_LATER": 3,
                "xABC": 4,
                "\n": 5,
                "ok": 6,
                "world": 7
            },
            "unk_token": "ok"
        }
    }"#;
    let tok = Tokenizer::from_bytes(json.as_bytes()).unwrap();
    assert_eq!(tok.id_to_token(8).as_deref(), Some("</think>"));
    tok
}

#[test]
fn multi_token_stop_holds_back_partial_prefix_and_never_leaks() {
    let tok = stop_seq_tokenizer();
    let (tx, mut rx) = mpsc::unbounded_channel();
    let mut detok = SeqDetokState::new(4, 0, vec!["STOP_NOW".to_string()], tx);

    let t0 = DeferredToken {
        seq_id: 1,
        token_id: 0,
        is_eos: false,
        finish_reason: None,
        completion_tokens: 1,
        logprob_info: None,
    };
    assert!(!emit_deferred_token(&mut detok, &t0, &tok));
    assert_eq!(rx.try_recv().unwrap().text_delta, "hello ");

    let t1 = DeferredToken {
        seq_id: 1,
        token_id: 1,
        is_eos: false,
        finish_reason: None,
        completion_tokens: 2,
        logprob_info: None,
    };
    assert!(!emit_deferred_token(&mut detok, &t1, &tok));
    let o1 = rx.try_recv().unwrap();
    assert_eq!(o1.text_delta, "");
    assert!(o1.finish_reason.is_none());

    let t2 = DeferredToken {
        seq_id: 1,
        token_id: 2,
        is_eos: false,
        finish_reason: Some(FinishReason::Length),
        completion_tokens: 3,
        logprob_info: None,
    };
    assert!(emit_deferred_token(&mut detok, &t2, &tok));
    let o2 = rx.try_recv().unwrap();
    assert_eq!(o2.text_delta, "");
    assert_eq!(o2.finish_reason, Some(FinishReason::Stop));
    assert_eq!(o2.matched_stop.as_deref(), Some("STOP_NOW"));
    assert_eq!(detok.decoded_text, "hello ");
}

#[test]
fn held_back_stop_prefix_flushes_on_mismatch_eos_and_length() {
    let tok = stop_seq_tokenizer();
    let mk = |token_id, is_eos, finish_reason, n| DeferredToken {
        seq_id: 1,
        token_id,
        is_eos,
        finish_reason,
        completion_tokens: n,
        logprob_info: None,
    };

    let (tx, mut rx) = mpsc::unbounded_channel();
    let mut detok = SeqDetokState::new(4, 0, vec!["STOP_NOW".to_string()], tx);
    assert!(!emit_deferred_token(
        &mut detok,
        &mk(0, false, None, 1),
        &tok
    ));
    assert_eq!(rx.try_recv().unwrap().text_delta, "hello ");
    assert!(!emit_deferred_token(
        &mut detok,
        &mk(1, false, None, 2),
        &tok
    ));
    assert_eq!(rx.try_recv().unwrap().text_delta, "");
    assert!(!emit_deferred_token(
        &mut detok,
        &mk(3, false, None, 3),
        &tok
    ));
    assert_eq!(rx.try_recv().unwrap().text_delta, "STOP_LATER");

    let (tx2, mut rx2) = mpsc::unbounded_channel();
    let mut detok2 = SeqDetokState::new(4, 0, vec!["STOP_NOW".to_string()], tx2);
    assert!(!emit_deferred_token(
        &mut detok2,
        &mk(1, false, None, 1),
        &tok
    ));
    assert_eq!(rx2.try_recv().unwrap().text_delta, "");
    assert!(emit_deferred_token(
        &mut detok2,
        &mk(99, true, Some(FinishReason::Stop), 2),
        &tok
    ));
    let eos_out = rx2.try_recv().unwrap();
    assert_eq!(eos_out.text_delta, "STOP");
    assert_eq!(eos_out.finish_reason, Some(FinishReason::Stop));

    let (tx3, mut rx3) = mpsc::unbounded_channel();
    let mut detok3 = SeqDetokState::new(4, 0, vec!["STOP_NOW".to_string()], tx3);
    assert!(emit_deferred_token(
        &mut detok3,
        &mk(1, false, Some(FinishReason::Length), 1),
        &tok
    ));
    let len_out = rx3.try_recv().unwrap();
    assert_eq!(len_out.text_delta, "STOP");
    assert_eq!(len_out.finish_reason, Some(FinishReason::Length));
}

#[test]
fn earliest_stop_match_wins_and_structural_tag_suffix_stop_and_fallback_stay_synced() {
    let tok = stop_seq_tokenizer();

    let (tx, mut rx) = mpsc::unbounded_channel();
    let mut detok = SeqDetokState::new(4, 0, vec!["BC".to_string(), "AB".to_string()], tx);
    let item = DeferredToken {
        seq_id: 1,
        token_id: 4,
        is_eos: false,
        finish_reason: None,
        completion_tokens: 1,
        logprob_info: None,
    };
    assert!(emit_deferred_token(&mut detok, &item, &tok));
    let out = rx.try_recv().unwrap();
    assert_eq!(out.text_delta, "x");
    assert_eq!(out.finish_reason, Some(FinishReason::Stop));
    assert_eq!(out.matched_stop.as_deref(), Some("AB"));

    let (tx2, mut rx2) = mpsc::unbounded_channel();
    let mut detok2 = SeqDetokState::new(4, 0, vec!["\n</think>".to_string()], tx2);
    let mut streamed = String::new();
    let mut stopped = false;
    for (idx, &tid) in [6, 5, 8].iter().enumerate() {
        let done = emit_deferred_token(
            &mut detok2,
            &DeferredToken {
                seq_id: 2,
                token_id: tid,
                is_eos: false,
                finish_reason: None,
                completion_tokens: idx + 1,
                logprob_info: None,
            },
            &tok,
        );
        let o = rx2.try_recv().unwrap();
        streamed.push_str(&o.text_delta);
        if done {
            assert_eq!(o.finish_reason, Some(FinishReason::Stop));
            assert_eq!(o.matched_stop.as_deref(), Some("\n</think>"));
            stopped = true;
            break;
        }
    }
    assert!(stopped);
    assert_eq!(streamed, "ok");
    assert_eq!(detok2.decoded_text, "ok");

    let (tx3, mut rx3) = mpsc::unbounded_channel();
    let mut detok3 = SeqDetokState::new(4, 0, Vec::new(), tx3);
    assert!(!emit_deferred_token(
        &mut detok3,
        &DeferredToken {
            seq_id: 3,
            token_id: 8,
            is_eos: false,
            finish_reason: None,
            completion_tokens: 1,
            logprob_info: None,
        },
        &tok
    ));
    assert_eq!(rx3.try_recv().unwrap().text_delta, "</think>");
    assert_eq!(detok3.raw_decoded_len, 0);
    detok3.prefix_text = "FORCED_MISMATCH".to_string();
    assert!(!emit_deferred_token(
        &mut detok3,
        &DeferredToken {
            seq_id: 3,
            token_id: 7,
            is_eos: false,
            finish_reason: None,
            completion_tokens: 2,
            logprob_info: None,
        },
        &tok
    ));
    assert_eq!(rx3.try_recv().unwrap().text_delta, "world");
    assert_eq!(detok3.decoded_text, "</think>world");
    assert_eq!(detok3.raw_decoded_len, "world".len());
}

fn byte_level_utf8_tokenizer() -> Tokenizer {
    // Models Qwen2.5 ByteLevel BPE splitting `A🧩Z終🌲B` and genuine `\u{FFFD}`:
    //  0: "A"
    //  1: first 2 bytes of 🧩 ([0xF0, 0x9F])
    //  2: last 2 bytes of 🧩 ([0xA7, 0xA9])
    //  3: "Z"
    //  4: first 2 bytes of 終 ([0xE7, 0xB5])
    //  5: last 1 byte of 終 ([0x82])
    //  6: first 2 bytes of 🌲 ([0xF0, 0x9F] shared via distinct token [0xF0, 0x9F, 0x8C])
    //  7: last 1 byte of 🌲 ([0xB2])
    //  8: "B"
    //  9: genuine U+FFFD as single 3-byte token ([0xEF, 0xBF, 0xBD])
    // 10: first 2 bytes of genuine U+FFFD ([0xEF, 0xBF])
    // 11: last 1 byte of genuine U+FFFD ([0xBD])
    // 12: merged ASCII + incomplete emoji prefix ("x" + [0xF0, 0x9F])
    // 13: merged genuine U+FFFD + incomplete emoji prefix ([0xEF, 0xBF, 0xBD, 0xF0, 0x9F])
    // 14: special EOS "<|im_end|>"
    let pieces = [
        bytes_to_gpt2_piece(b"A"),
        bytes_to_gpt2_piece(&"🧩".as_bytes()[..2]),
        bytes_to_gpt2_piece(&"🧩".as_bytes()[2..]),
        bytes_to_gpt2_piece(b"Z"),
        bytes_to_gpt2_piece(&"終".as_bytes()[..2]),
        bytes_to_gpt2_piece(&"終".as_bytes()[2..]),
        bytes_to_gpt2_piece(&"🌲".as_bytes()[..3]),
        bytes_to_gpt2_piece(&"🌲".as_bytes()[3..]),
        bytes_to_gpt2_piece(b"B"),
        bytes_to_gpt2_piece("\u{FFFD}".as_bytes()),
        bytes_to_gpt2_piece(&"\u{FFFD}".as_bytes()[..2]),
        bytes_to_gpt2_piece(&"\u{FFFD}".as_bytes()[2..]),
        bytes_to_gpt2_piece(&[b'x', 0xF0, 0x9F]),
        bytes_to_gpt2_piece(&[0xEF, 0xBF, 0xBD, 0xF0, 0x9F]),
    ];
    let vocab: Vec<String> = pieces
        .iter()
        .enumerate()
        .map(|(idx, p)| format!("{}:{idx}", json_quote(p)))
        .collect();
    let json = format!(
        r#"{{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {{"id": 14, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}}
            ],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": {{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}},
            "model": {{
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": "",
                "end_of_word_suffix": "",
                "fuse_unk": false,
                "byte_fallback": false,
                "vocab": {{{}}},
                "merges": []
            }}
        }}"#,
        vocab.join(",")
    );
    Tokenizer::from_bytes(json.as_bytes()).unwrap()
}

fn byte_fallback_tokenizer() -> Tokenizer {
    let json = r#"{
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 10, "content": "<eos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": null,
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": {
            "type": "Sequence",
            "decoders": [
                {"type": "Replace", "pattern": {"String": "\u2581"}, "content": " "},
                {"type": "ByteFallback"},
                {"type": "Fuse"}
            ]
        },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": false,
            "byte_fallback": true,
            "vocab": {
                "A": 0,
                "<0xF0>": 1,
                "<0x9F>": 2,
                "<0xA7>": 3,
                "<0xA9>": 4,
                "<0xEF>": 5,
                "<0xBF>": 6,
                "<0xBD>": 7,
                "Z": 8,
                "ï": 9
            },
            "merges": []
        }
    }"#;
    Tokenizer::from_bytes(json.as_bytes()).unwrap()
}

fn run_budget(tok: &Tokenizer, ids: &[i32], max_tokens: usize) -> (String, usize, FinishReason) {
    let (tx, mut rx) = mpsc::unbounded_channel();
    let mut detok = SeqDetokState::new(8, 0, Vec::new(), tx);
    let take_n = ids.len().min(max_tokens);
    let mut streamed = String::new();
    let mut last_comp = 0usize;
    let mut last_reason = FinishReason::Stop;
    for (idx, &token_id) in ids[..take_n].iter().enumerate() {
        let is_last = idx + 1 == take_n;
        let finish_reason = if is_last {
            if take_n == max_tokens {
                Some(FinishReason::Length)
            } else {
                Some(FinishReason::Stop)
            }
        } else {
            None
        };
        let done = emit_deferred_token(
            &mut detok,
            &DeferredToken {
                seq_id: 1,
                token_id,
                is_eos: false,
                finish_reason,
                completion_tokens: idx + 1,
                logprob_info: None,
            },
            tok,
        );
        let out = rx.try_recv().unwrap();
        streamed.push_str(&out.text_delta);
        last_comp = out.completion_tokens;
        if let Some(fr) = out.finish_reason {
            last_reason = fr;
        }
        assert_eq!(done, is_last);
    }
    assert_eq!(streamed, detok.decoded_text);
    (streamed, last_comp, last_reason)
}

#[test]
fn gpt2_byte_level_table_is_exact_256_bijection() {
    let mut seen = [false; 256];
    for b in 0u8..=255u8 {
        let ch = byte_to_gpt2_char(b);
        assert_eq!(gpt2_char_to_byte(ch), Some(b), "mismatch at byte {b:#04x}");
        seen[usize::from(b)] = true;
    }
    assert!(seen.iter().all(|&v| v));
    assert_eq!(gpt2_char_to_byte('\u{FFFD}'), None);
    assert_eq!(gpt2_char_to_byte('▁'), None);
}

#[test]
fn rsi_0018_byte_level_max_tokens_mid_emoji_and_cjk_omits_spurious_fffd() {
    let tok = byte_level_utf8_tokenizer();
    // Exact sequence: A 🧩 Z 終 🌲 B (9 tokens)
    let full_ids = [0, 1, 2, 3, 4, 5, 6, 7, 8];

    // Cut mid-emoji (2 tokens: "A" + first half of 🧩) -> "A", zero U+FFFD, usage=2, Length!
    let (s1, c1, r1) = run_budget(&tok, &full_ids, 1);
    assert_eq!((s1.as_str(), c1, r1), ("A", 1, FinishReason::Length));

    let (s2, c2, r2) = run_budget(&tok, &full_ids, 2);
    assert_eq!((s2.as_str(), c2, r2), ("A", 2, FinishReason::Length));
    assert!(!s2.contains('\u{FFFD}'));

    let (s3, c3, r3) = run_budget(&tok, &full_ids, 3);
    assert_eq!((s3.as_str(), c3, r3), ("A🧩", 3, FinishReason::Length));

    // Cut mid-CJK 終 (5 tokens: "A🧩Z" + 2 of 3 bytes of 終) -> "A🧩Z", zero U+FFFD!
    let (s5, c5, r5) = run_budget(&tok, &full_ids, 5);
    assert_eq!((s5.as_str(), c5, r5), ("A🧩Z", 5, FinishReason::Length));
    assert!(!s5.contains('\u{FFFD}'));

    let (s6, c6, r6) = run_budget(&tok, &full_ids, 6);
    assert_eq!((s6.as_str(), c6, r6), ("A🧩Z終", 6, FinishReason::Length));

    // Cut mid-🌲 (7 tokens: 3 of 4 bytes of 🌲) -> "A🧩Z終", zero U+FFFD!
    let (s7, c7, r7) = run_budget(&tok, &full_ids, 7);
    assert_eq!((s7.as_str(), c7, r7), ("A🧩Z終", 7, FinishReason::Length));
    assert!(!s7.contains('\u{FFFD}'));

    // Full budget recovers exact original string!
    let (full, cf, rf) = run_budget(&tok, &full_ids, 48);
    assert_eq!(
        (full.as_str(), cf, rf),
        ("A🧩Z終🌲B", 9, FinishReason::Stop)
    );
}

#[test]
fn rsi_0018_preserves_genuine_fffd_and_valid_prefix_in_merged_tokens() {
    let tok = byte_level_utf8_tokenizer();

    // 1. Single-token genuine U+FFFD in `A\u{FFFD}Z` (both full and truncated right after U+FFFD).
    let (s_full, _, _) = run_budget(&tok, &[0, 9, 3], 48);
    assert_eq!(s_full, "A\u{FFFD}Z");
    let (s_cut, c_cut, r_cut) = run_budget(&tok, &[0, 9, 3], 2);
    assert_eq!(
        (s_cut.as_str(), c_cut, r_cut),
        ("A\u{FFFD}", 2, FinishReason::Length)
    );

    // 2. Multi-token genuine U+FFFD ([0xEF, 0xBF] + [0xBD]):
    //    - Budget 2 cuts mid-U+FFFD -> emits "A", NO spurious replacement char.
    //    - Budget 3 completes U+FFFD -> emits "A\u{FFFD}", preserving genuine U+FFFD!
    let (s_mid, _, _) = run_budget(&tok, &[0, 10, 11, 3], 2);
    assert_eq!(s_mid, "A");
    let (s_done, _, _) = run_budget(&tok, &[0, 10, 11, 3], 3);
    assert_eq!(s_done, "A\u{FFFD}");
    let (s_all, _, _) = run_budget(&tok, &[0, 10, 11, 3], 48);
    assert_eq!(s_all, "A\u{FFFD}Z");

    // 3. Single merged token `"x" + [0xF0, 0x9F]` truncated at max_tokens=2 delivers "Ax" (no U+FFFD).
    let (s_merged, _, _) = run_budget(&tok, &[0, 12], 2);
    assert_eq!(s_merged, "Ax");

    // 4. Merged genuine U+FFFD + trailing incomplete `[0xF0, 0x9F]` preserves real U+FFFD, drops tail.
    let (s_both, _, _) = run_budget(&tok, &[0, 13], 2);
    assert_eq!(s_both, "A\u{FFFD}");

    // 5. EOS after held-back `"x" + [0xF0, 0x9F]` flushes `"x"` and drops incomplete bytes!
    let mk = |seq_id, token_id, is_eos, finish_reason, completion_tokens| DeferredToken {
        seq_id,
        token_id,
        is_eos,
        finish_reason,
        completion_tokens,
        logprob_info: None,
    };
    let (tx, mut rx) = mpsc::unbounded_channel();
    let mut detok = SeqDetokState::new(4, 0, Vec::new(), tx);
    assert!(!emit_deferred_token(
        &mut detok,
        &mk(1, 0, false, None, 1),
        &tok
    ));
    assert_eq!(rx.try_recv().unwrap().text_delta, "A");
    assert!(!emit_deferred_token(
        &mut detok,
        &mk(1, 12, false, None, 2),
        &tok
    ));
    assert_eq!(rx.try_recv().unwrap().text_delta, "");
    assert!(emit_deferred_token(
        &mut detok,
        &mk(1, 14, true, Some(FinishReason::Stop), 3),
        &tok
    ));
    let eos_out = rx.try_recv().unwrap();
    assert_eq!(
        (eos_out.text_delta.as_str(), eos_out.finish_reason),
        ("x", Some(FinishReason::Stop))
    );
    assert_eq!(detok.decoded_text, "Ax");

    // 6. Defensive fallback path (`!window_text.starts_with(&prefix_text)`) omits incomplete U+FFFD too.
    let (tx_fb, mut rx_fb) = mpsc::unbounded_channel();
    let mut detok_fb = SeqDetokState::new(4, 0, Vec::new(), tx_fb);
    assert!(!emit_deferred_token(
        &mut detok_fb,
        &mk(2, 0, false, None, 1),
        &tok
    ));
    assert_eq!(rx_fb.try_recv().unwrap().text_delta, "A");
    detok_fb.prefix_text = "FORCED_MISMATCH".to_string();
    assert!(emit_deferred_token(
        &mut detok_fb,
        &mk(2, 1, false, Some(FinishReason::Length), 2),
        &tok
    ));
    let fb_out = rx_fb.try_recv().unwrap();
    assert_eq!(
        (fb_out.text_delta.as_str(), fb_out.finish_reason),
        ("", Some(FinishReason::Length))
    );
}

#[test]
fn rsi_0018_sentencepiece_byte_fallback_and_non_bytelevel_vocab_handled_cleanly() {
    let tok = byte_fallback_tokenizer();

    // SentencePiece ByteFallback cut mid-emoji ("A" + <0xF0> + <0x9F>) -> "A", ZERO U+FFFD!
    let (s_cut, c_cut, r_cut) = run_budget(&tok, &[0, 1, 2, 3, 4, 8], 3);
    assert_eq!(
        (s_cut.as_str(), c_cut, r_cut),
        ("A", 3, FinishReason::Length)
    );

    // Full emoji via ByteFallback -> "A🧩Z"
    let (s_full, _, _) = run_budget(&tok, &[0, 1, 2, 3, 4, 8], 48);
    assert_eq!(s_full, "A🧩Z");

    // Genuine U+FFFD via ByteFallback (<0xEF><0xBF><0xBD>):
    // cut at 2 bytes -> "A"; complete 3 bytes -> "A\u{FFFD}"!
    let (s_ff_cut, _, _) = run_budget(&tok, &[0, 5, 6, 7, 8], 3);
    assert_eq!(s_ff_cut, "A");
    let (s_ff_done, _, _) = run_budget(&tok, &[0, 5, 6, 7, 8], 4);
    assert_eq!(s_ff_done, "A\u{FFFD}");

    // Non-ByteLevel Latin-1 character "ï" must never be misclassified as raw byte 0xEF!
    let (s_latin, _, _) = run_budget(&tok, &[0, 9], 2);
    assert_eq!(s_latin, "Aï");

    // Plain WordLevel vocabulary with literal U+FFFD preserves it even at max_tokens cut.
    let wl_json = r#"{
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": {"type": "Fuse"},
        "model": {
            "type": "WordLevel",
            "vocab": {"A": 0, "\uFFFD": 1, "Z": 2},
            "unk_token": "A"
        }
    }"#;
    let wl_tok = Tokenizer::from_bytes(wl_json.as_bytes()).unwrap();
    let (s_wl, _, _) = run_budget(&wl_tok, &[0, 1, 2], 2);
    assert_eq!(s_wl, "A\u{FFFD}");
}
