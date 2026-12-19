// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Regression tests for OpenAI protocol & streaming compatibility
// (RSI-0086 candidate/logprobs/vocab bounds, RSI-0087 single-choice Chat SSE usage frame,
// RSI-0088 Completions echo/suffix/best_of, RSI-0089 Chat logprobs raw pre-UTF-8 bytes).

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use onecat_engine::{
    CancellationToken, FinishReason, GenerationHandle, MAX_TOP_LOGPROBS, TokenLogprobInfo,
    TokenOutput, decode_token_with_raw_bytes,
};
use serde_json::{Value, json};
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use crate::metrics::ServeMetrics;
use crate::openai::{
    ChatSseDriver, CompletionRequest, SamplingValidationInput, collect_completion_handle_with,
    derive_choice_seeds, format_chat_token_logprob_with, validate_completion_compat,
    validate_sampling_input,
};
use crate::parsers::{OutputStreamParser, ParserFamily};
use crate::sampling_defaults::MAX_CHOICES_N;

/// Encodes arbitrary raw bytes into their GPT-2 / HuggingFace `ByteLevel` unicode piece string.
fn bytes_to_gpt2_piece(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(|&b| {
            let cp: u32 = match b {
                0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF => u32::from(b),
                0x00..=0x20 => 0x100 + u32::from(b),
                0x7F..=0xA0 => 0x121 + u32::from(b - 0x7F),
                0xAD => 0x143,
            };
            char::from_u32(cp).unwrap()
        })
        .collect()
}

fn build_bytelevel_test_tokenizer(pieces: &[&[u8]], special_tokens: &[&str]) -> Tokenizer {
    let mut vocab_entries = Vec::with_capacity(pieces.len() + special_tokens.len());
    for (id, raw) in pieces.iter().enumerate() {
        let piece = bytes_to_gpt2_piece(raw);
        let escaped = serde_json::to_string(&piece).unwrap();
        vocab_entries.push(format!("{escaped}:{id}"));
    }
    let mut added_entries = Vec::with_capacity(special_tokens.len());
    for (offset, tok) in special_tokens.iter().enumerate() {
        let id = pieces.len() + offset;
        let escaped = serde_json::to_string(tok).unwrap();
        added_entries.push(format!(
            r#"{{"id":{id},"content":{escaped},"single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}}"#
        ));
    }
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[{}],"normalizer":null,"pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true}},"post_processor":null,"decoder":{{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true}},"model":{{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"vocab":{{{}}},"merges":[]}}}}"#,
        added_entries.join(","),
        vocab_entries.join(",")
    );
    Tokenizer::from_bytes(json.as_bytes()).unwrap()
}

fn build_byte_fallback_test_tokenizer(tokens: &[&str], special_tokens: &[&str]) -> Tokenizer {
    let mut vocab_entries = Vec::with_capacity(tokens.len());
    for (id, tok) in tokens.iter().enumerate() {
        let escaped = serde_json::to_string(tok).unwrap();
        vocab_entries.push(format!("{escaped}:{id}"));
    }
    let mut added_entries = Vec::with_capacity(special_tokens.len());
    for (offset, tok) in special_tokens.iter().enumerate() {
        let id = tokens.len() + offset;
        let escaped = serde_json::to_string(tok).unwrap();
        added_entries.push(format!(
            r#"{{"id":{id},"content":{escaped},"single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}}"#
        ));
    }
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[{}],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":{{"type":"Sequence","decoders":[{{"type":"ByteFallback"}},{{"type":"Fuse"}}]}},"model":{{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":true,"vocab":{{{}}},"merges":[]}}}}"#,
        added_entries.join(","),
        vocab_entries.join(",")
    );
    Tokenizer::from_bytes(json.as_bytes()).unwrap()
}

#[test]
fn rsi0086_rejects_out_of_range_n_logprobs_and_oob_logit_bias() {
    assert_eq!(MAX_CHOICES_N, 16);
    assert_eq!(MAX_TOP_LOGPROBS, 20);

    // Valid boundary values pass.
    let ok_bias: HashMap<String, f32> = [("32".to_string(), 100.0), ("248319".to_string(), -50.0)]
        .into_iter()
        .collect();
    assert!(
        validate_sampling_input(&SamplingValidationInput {
            n: Some(16),
            top_logprobs: Some(20),
            logprobs_count: Some(20),
            logit_bias: Some(&ok_bias),
            vocab_size: Some(248_320),
            ..Default::default()
        })
        .is_ok()
    );
    assert_eq!(derive_choice_seeds(Some(42), 16).len(), 16);

    // n == 0 and n == 17 must both fail with parameter name and limit 16.
    for bad_n in [0usize, 17, 64] {
        let err = validate_sampling_input(&SamplingValidationInput {
            n: Some(bad_n),
            ..Default::default()
        })
        .unwrap_err();
        assert!(
            err.contains("`n`") && err.contains("16") && err.contains(&bad_n.to_string()),
            "unexpected n error: {err}"
        );
    }

    // top_logprobs > 20 and completions integer logprobs > 20 must fail explicitly.
    let err_tlp = validate_sampling_input(&SamplingValidationInput {
        top_logprobs: Some(21),
        ..Default::default()
    })
    .unwrap_err();
    assert!(
        err_tlp.contains("`top_logprobs`") && err_tlp.contains("20") && err_tlp.contains("21"),
        "unexpected top_logprobs error: {err_tlp}"
    );
    let err_lp = validate_sampling_input(&SamplingValidationInput {
        logprobs_count: Some(21),
        ..Default::default()
    })
    .unwrap_err();
    assert!(
        err_lp.contains("`logprobs`") && err_lp.contains("20") && err_lp.contains("21"),
        "unexpected logprobs error: {err_lp}"
    );

    // Out-of-vocab logit_bias keys (both vocab_size exact boundary and 9999999) must fail.
    for bad_tok in ["248320", "9999999"] {
        let bias: HashMap<String, f32> = [(bad_tok.to_string(), 100.0)].into_iter().collect();
        let err = validate_sampling_input(&SamplingValidationInput {
            logit_bias: Some(&bias),
            vocab_size: Some(248_320),
            ..Default::default()
        })
        .unwrap_err();
        assert!(
            err.contains("`logit_bias`") && err.contains(bad_tok) && err.contains("248320"),
            "unexpected logit_bias OOV error: {err}"
        );
    }
}

#[test]
fn rsi0087_single_choice_chat_sse_emits_standalone_usage_frame_and_preserves_choice_tail() {
    // 1. include_usage=true: finish choice retains trailing token_ids/logprobs with usage=null,
    //    followed by EXACTLY ONE standalone choices=[] usage frame.
    let parser = OutputStreamParser::new(ParserFamily::Qwen, false, false, false);
    let mut driver = ChatSseDriver::new(
        "chatcmpl-0087".to_string(),
        "flash-native".to_string(),
        1_700_000_087,
        true,
        24,
        parser,
    )
    .with_return_token_ids(true);

    let lp1 = json!({"token": "CODE491", "logprob": -0.01, "bytes": b"CODE491".to_vec(), "top_logprobs": []});
    let lp_eos =
        json!({"token": "<|im_end|>", "logprob": -0.001, "bytes": Value::Null, "top_logprobs": []});

    let mut payloads = Vec::new();
    payloads.extend(driver.push_token_full("CODE491", None, 24, 16, 1, Some(lp1), Some(701)));
    payloads.extend(driver.push_token_full(
        "",
        Some(FinishReason::Stop),
        24,
        16,
        2,
        Some(lp_eos),
        Some(248_046),
    ));

    let chunks: Vec<Value> = payloads
        .iter()
        .map(|p| serde_json::from_str::<Value>(p).unwrap())
        .collect();
    assert_eq!(chunks.len(), 3, "expected delta + finish + usage frames");

    // Frame 0: content delta, usage absent.
    assert_eq!(chunks[0]["choices"][0]["delta"]["content"], "CODE491");
    assert_eq!(chunks[0]["choices"][0]["token_ids"], json!([701]));
    assert!(chunks[0]["usage"].is_null());

    // Frame 1: finish_reason choice carries trailing EOS token_id & logprob, usage absent.
    assert_eq!(chunks[1]["choices"].as_array().unwrap().len(), 1);
    assert_eq!(chunks[1]["choices"][0]["finish_reason"], "stop");
    assert_eq!(chunks[1]["choices"][0]["token_ids"], json!([248_046]));
    assert_eq!(
        chunks[1]["choices"][0]["logprobs"]["content"][0]["token"],
        "<|im_end|>"
    );
    assert!(chunks[1]["usage"].is_null());

    // Frame 2: standalone empty-choices usage frame.
    let usage_frames: Vec<&Value> = chunks.iter().filter(|c| !c["usage"].is_null()).collect();
    assert_eq!(usage_frames.len(), 1);
    assert_eq!(chunks[2]["choices"], json!([]));
    assert_eq!(chunks[2]["usage"]["prompt_tokens"], 24);
    assert_eq!(chunks[2]["usage"]["completion_tokens"], 2);
    assert_eq!(chunks[2]["usage"]["total_tokens"], 26);
    assert_eq!(
        chunks[2]["usage"]["prompt_tokens_details"]["cached_tokens"],
        16
    );

    // 2. include_usage=false: no usage frame at all; last frame is finish choice.
    let parser_no_u = OutputStreamParser::new(ParserFamily::Qwen, false, false, false);
    let mut driver_no_u = ChatSseDriver::new(
        "chatcmpl-0087-off".to_string(),
        "flash-native".to_string(),
        1_700_000_088,
        false,
        24,
        parser_no_u,
    );
    let mut no_u_payloads = Vec::new();
    no_u_payloads.extend(driver_no_u.push_token("CODE491", Some(FinishReason::Length), 24, 1));
    let no_u_chunks: Vec<Value> = no_u_payloads
        .iter()
        .map(|p| serde_json::from_str::<Value>(p).unwrap())
        .collect();
    assert!(no_u_chunks.iter().all(|c| c["usage"].is_null()));
    assert_eq!(
        no_u_chunks.last().unwrap()["choices"][0]["finish_reason"],
        "length"
    );
}

#[tokio::test]
async fn rsi0088_completions_echo_offset_and_suffix_best_of_validation() {
    // Request deserialization retains echo, suffix, best_of.
    let req: CompletionRequest = serde_json::from_value(json!({
        "prompt": "The capital of France is",
        "echo": true,
        "suffix": "Paris.",
        "best_of": 3,
        "max_tokens": 6
    }))
    .unwrap();
    assert_eq!(req.echo, Some(true));
    assert_eq!(req.suffix.as_deref(), Some("Paris."));
    assert_eq!(req.best_of, Some(3));

    // Compatibility validator accepts defaults / no-ops and rejects unsupported non-defaults.
    assert!(validate_completion_compat(None, None, None).is_ok());
    assert!(validate_completion_compat(Some(""), Some(1), None).is_ok());
    assert!(validate_completion_compat(None, Some(4), Some(4)).is_ok());

    let err_suffix = validate_completion_compat(Some("Paris."), None, None).unwrap_err();
    assert!(err_suffix.contains("`suffix`"), "unexpected: {err_suffix}");

    let err_best_gt = validate_completion_compat(None, Some(3), None).unwrap_err();
    assert!(
        err_best_gt.contains("`best_of`") && err_best_gt.contains('3'),
        "unexpected: {err_best_gt}"
    );
    let err_best_lt = validate_completion_compat(None, Some(2), Some(4)).unwrap_err();
    assert!(
        err_best_lt.contains("`best_of`"),
        "unexpected: {err_best_lt}"
    );
    let err_best_zero = validate_completion_compat(None, Some(0), Some(1)).unwrap_err();
    assert!(
        err_best_zero.contains("`best_of`"),
        "unexpected: {err_best_zero}"
    );

    // Non-streaming echo shifts logprobs text_offset by exact prompt char count (ASCII & CJK)
    // while keeping completion_tokens and token_ids scoped strictly to generated tokens.
    let prompt = "法国首都是"; // 5 Unicode chars, 15 UTF-8 bytes
    let initial_offset = prompt.chars().count();
    assert_eq!(initial_offset, 5);
    let (tx, rx) = mpsc::unbounded_channel();
    tx.send(TokenOutput {
        token_id: 10,
        text_delta: "巴黎".to_string(),
        finish_reason: None,
        prompt_tokens: 4,
        cached_tokens: 0,
        completion_tokens: 1,
        logprob_info: Some(TokenLogprobInfo {
            logprob: -0.05,
            top_logprobs: vec![(10, -0.05)],
        }),
        matched_stop: None,
        telemetry: None,
    })
    .unwrap();
    tx.send(TokenOutput {
        token_id: 11,
        text_delta: "。".to_string(),
        finish_reason: Some(FinishReason::Stop),
        prompt_tokens: 4,
        cached_tokens: 0,
        completion_tokens: 2,
        logprob_info: Some(TokenLogprobInfo {
            logprob: -0.02,
            top_logprobs: vec![(11, -0.02)],
        }),
        matched_stop: None,
        telemetry: None,
    })
    .unwrap();
    drop(tx);

    let metrics = Arc::new(ServeMetrics::new());
    let collected = collect_completion_handle_with(
        GenerationHandle::from_channel(88, rx, CancellationToken::new()),
        metrics,
        true,
        true,
        initial_offset,
        Instant::now(),
        |tid| match tid {
            10 => "巴黎".to_string(),
            11 => "。".to_string(),
            _ => String::new(),
        },
        |ids| {
            ids.iter()
                .map(|&tid| if tid == 10 { "巴黎" } else { "。" })
                .collect()
        },
    )
    .await;
    let echoed = format!("{prompt}{}", collected.full_text);
    assert_eq!(echoed, "法国首都是巴黎。");
    assert_eq!(collected.completion_tokens, 2);
    assert_eq!(collected.token_ids, vec![10, 11]);
    assert_eq!(collected.lp_text_offsets, vec![5, 7]);
    let chars: Vec<char> = echoed.chars().collect();
    assert_eq!(
        chars[collected.lp_text_offsets[0]..collected.lp_text_offsets[0] + 2]
            .iter()
            .collect::<String>(),
        "巴黎"
    );
    assert_eq!(chars[collected.lp_text_offsets[1]], '。');
}

#[test]
fn rsi0089_chat_logprobs_raw_bytes_reconstruct_split_utf8_and_distinguish_special_eos() {
    // Real ByteLevel BPE tokenizer covering all 6 required RSI-0089 cases:
    // split emoji (🌙🧬🪻), split CJK Ext-B (𠮷野家), combining chars (é, 🌧️),
    // standalone ASCII/CJK/emoji (OK, 测试, 🚀, 🙂), literal U+FFFD (single & split), and special EOS.
    let pieces: Vec<&[u8]> = vec![
        &[0xF0, 0x9F],         // 0: leading 2 bytes of 🌙 / 🧬 / 🪻
        &[0x8C],               // 1: 3rd byte of 🌙
        &[0x99],               // 2: 4th byte of 🌙
        &[0xA7],               // 3: 3rd byte of 🧬
        &[0xAC],               // 4: 4th byte of 🧬
        &[0xAA],               // 5: 3rd byte of 🪻
        &[0xBB],               // 6: 4th byte of 🪻
        &[0xF0, 0xA0],         // 7: leading 2 bytes of 𠮷 (U+20BB7)
        &[0xAE, 0xB7],         // 8: trailing 2 bytes of 𠮷
        "野家".as_bytes(),     // 9
        b"e",                  // 10
        "\u{0301}".as_bytes(), // 11: combining acute accent
        "🌧".as_bytes(),        // 12
        "\u{FE0F}".as_bytes(), // 13: variation selector-16
        b"OK",                 // 14
        "测试".as_bytes(),     // 15
        "🚀".as_bytes(),       // 16
        "🙂".as_bytes(),       // 17
        "\u{FFFD}".as_bytes(), // 18: literal single-token U+FFFD
        &[0xEF, 0xBF],         // 19: split U+FFFD part 1
        &[0xBD],               // 20: split U+FFFD part 2
    ];
    let eos_id = pieces.len() as i32; // 21: special <|im_end|>
    let tok = build_bytelevel_test_tokenizer(&pieces, &["<|im_end|>"]);

    let cases: &[(&str, &[i32], &str)] = &[
        (
            "split_emoji",
            &[0, 1, 2, 0, 3, 4, 0, 5, 6, eos_id],
            "🌙🧬🪻",
        ),
        ("split_cjk_ext_b", &[7, 8, 9, eos_id], "𠮷野家"),
        ("combining_latin", &[10, 11, eos_id], "e\u{0301}"),
        ("combining_emoji", &[12, 13, eos_id], "🌧\u{FE0F}"),
        ("standalone_mix", &[14, 15, 16, 17, eos_id], "OK测试🚀🙂"),
        ("literal_fffd_single", &[18, eos_id], "\u{FFFD}"),
        ("literal_fffd_split", &[19, 20, eos_id], "\u{FFFD}"),
    ];

    for &(label, ids, expected_text) in cases {
        let mut reconstructed_bytes = Vec::new();
        for (step, &tid) in ids.iter().enumerate() {
            // Put another split fragment AND special EOS into top_logprobs to verify candidates too.
            let alt_id = if tid == 0 { 7 } else { 0 };
            let out = TokenOutput {
                token_id: tid,
                text_delta: String::new(),
                finish_reason: (tid == eos_id).then_some(FinishReason::Stop),
                prompt_tokens: 8,
                cached_tokens: 0,
                completion_tokens: step + 1,
                logprob_info: Some(TokenLogprobInfo {
                    logprob: -0.01,
                    top_logprobs: vec![(tid, -0.01), (alt_id, -1.5), (eos_id, -5.0)],
                }),
                matched_stop: None,
                telemetry: None,
            };
            let entry = format_chat_token_logprob_with(&out, |id| {
                decode_token_with_raw_bytes(&tok, id as u32)
            })
            .unwrap();
            let top = entry["top_logprobs"].as_array().unwrap();
            // Candidate EOS must always carry token "<|im_end|>" and bytes: null.
            assert_eq!(top[2]["token"], "<|im_end|>", "{label} candidate EOS label");
            assert!(
                top[2]["bytes"].is_null(),
                "{label} candidate EOS bytes null"
            );
            // Split-fragment alt candidate must carry its exact raw bytes, never ef bf bd.
            let expected_alt = pieces[alt_id as usize];
            assert_eq!(
                top[1]["bytes"],
                json!(expected_alt.to_vec()),
                "{label} candidate raw bytes"
            );

            if tid == eos_id {
                assert_eq!(entry["token"], "<|im_end|>", "{label} chosen EOS label");
                assert!(entry["bytes"].is_null(), "{label} chosen EOS bytes null");
            } else {
                let b_arr = entry["bytes"]
                    .as_array()
                    .expect("visible token bytes must be non-null array");
                let raw: Vec<u8> = b_arr.iter().map(|v| v.as_u64().unwrap() as u8).collect();
                assert_eq!(raw, pieces[tid as usize], "{label} step {step} raw bytes");
                reconstructed_bytes.extend_from_slice(&raw);
            }
        }
        assert_eq!(
            reconstructed_bytes,
            expected_text.as_bytes(),
            "{label}: concatenated visible bytes must match exact UTF-8 content"
        );
    }

    // SentencePiece <0xHH> ByteFallback tokenizer recovers exact raw bytes for 🌙 too.
    let sp_tok =
        build_byte_fallback_test_tokenizer(&["<0xF0>", "<0x9F>", "<0x8C>", "<0x99>"], &["</s>"]);
    let mut sp_bytes = Vec::new();
    for id in 0..4u32 {
        let (_lbl, b) = decode_token_with_raw_bytes(&sp_tok, id);
        sp_bytes.extend_from_slice(&b.expect("byte-fallback token must yield raw byte"));
    }
    assert_eq!(sp_bytes, "🌙".as_bytes());
    let (sp_eos_lbl, sp_eos_bytes) = decode_token_with_raw_bytes(&sp_tok, 4);
    assert_eq!(sp_eos_lbl, "</s>");
    assert!(sp_eos_bytes.is_none());
}
