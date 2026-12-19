// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Unit tests for OpenAI Chat Completions SSE driver (`cached_tokens` & `return_token_ids`).

use super::*;
use crate::parsers::ParserFamily;

#[test]
fn test_chat_sse_driver_reasoning_and_tool_calls() {
    let parser = OutputStreamParser::new(ParserFamily::Qwen, false, true, true);
    let mut driver = ChatSseDriver::new(
        "chatcmpl-test".to_string(),
        "qwen4".to_string(),
        1_700_000_000,
        true,
        12,
        parser,
    );

    let mut payloads = Vec::new();
    let deltas = [
        ("<th", None, 1),
        ("ink>plan</", None, 2),
        ("think>\n\nHi!<tool_", None, 3),
        (
            "call>{\"name\":\"ping\",\"arguments\":{\"x\":1}}</tool_call>",
            Some(FinishReason::Stop),
            4,
        ),
    ];
    for (txt, fr, ct) in deltas {
        payloads.extend(driver.push_token(txt, fr, 12, ct));
    }

    let chunks: Vec<Value> = payloads
        .iter()
        .map(|p| serde_json::from_str::<Value>(p).unwrap())
        .collect();

    assert!(
        chunks
            .iter()
            .any(|c| c["choices"][0]["delta"]["reasoning_content"] == "plan")
    );
    assert!(
        chunks
            .iter()
            .any(|c| c["choices"][0]["delta"]["content"] == "Hi!")
    );
    assert!(
        chunks
            .iter()
            .any(|c| c["choices"][0]["delta"]["tool_calls"][0]["function"]["name"] == "ping")
    );
    let finish_chunk = &chunks[chunks.len() - 2];
    assert_eq!(finish_chunk["choices"][0]["finish_reason"], "tool_calls");
    assert!(finish_chunk["usage"].is_null());
    let usage_chunk = chunks.last().unwrap();
    assert_eq!(usage_chunk["choices"], json!([]));
    assert_eq!(usage_chunk["usage"]["total_tokens"], 16);
}

#[test]
fn test_chat_sse_driver_qwen4_implicit_think_split() {
    let parser = OutputStreamParser::new(ParserFamily::Qwen, true, true, false);
    let mut driver = ChatSseDriver::new(
        "chatcmpl-q4".to_string(),
        "qwen4".to_string(),
        1_700_000_001,
        false,
        20,
        parser,
    );
    let mut payloads = Vec::new();
    for (txt, fr, ct) in [
        ("The user ", None, 1),
        ("wants 2+2.</th", None, 2),
        ("ink>\n\n4", Some(FinishReason::Stop), 3),
    ] {
        payloads.extend(driver.push_token(txt, fr, 20, ct));
    }
    let chunks: Vec<Value> = payloads
        .iter()
        .map(|p| serde_json::from_str::<Value>(p).unwrap())
        .collect();
    let reasoning: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["reasoning_content"].as_str())
        .collect();
    let content: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(reasoning, "The user wants 2+2.");
    assert_eq!(content, "4");
}

#[test]
fn test_chat_sse_eof_never_fabricates_stop_and_propagates_logprobs() {
    let parser = OutputStreamParser::new(ParserFamily::Qwen, false, false, false);
    let mut driver = ChatSseDriver::new(
        "chatcmpl-err".to_string(),
        "qwen4".to_string(),
        1_700_000_002,
        true,
        10,
        parser,
    );
    let lp = json!({"token": "Hi", "logprob": -0.25, "bytes": [72, 105], "top_logprobs": []});
    let frames = driver.push_token_with_logprob("Hi", None, 10, 1, Some(lp));
    assert_eq!(frames.len(), 1);
    let first: Value = serde_json::from_str(&frames[0]).unwrap();
    assert_eq!(first["choices"][0]["delta"]["content"], "Hi");
    assert_eq!(first["choices"][0]["logprobs"]["content"][0]["token"], "Hi");

    let eof_frames = driver.finish_eof();
    assert!(eof_frames.len() >= 2);
    let parsed: Vec<Value> = eof_frames
        .iter()
        .map(|p| serde_json::from_str::<Value>(p).unwrap())
        .collect();
    // Must NEVER fabricate finish_reason == "stop" on unexpected EOF.
    assert!(
        parsed
            .iter()
            .all(|c| c["choices"][0]["finish_reason"] != "stop")
    );
    let last = parsed.last().unwrap();
    assert_eq!(last["error"]["type"], "stream_eof");
}

#[test]
fn test_chat_sse_propagates_cached_tokens_and_return_token_ids() {
    let parser = OutputStreamParser::new(ParserFamily::Qwen, false, true, false);
    let mut driver = ChatSseDriver::new(
        "chatcmpl-studio".to_string(),
        "qwen4".to_string(),
        1_700_000_003,
        true,
        512,
        parser,
    )
    .with_return_token_ids(true);

    let mut payloads = Vec::new();
    // Token 1 is buffered inside "<th" prefix; token 2 completes "<think>ok" and flushes both IDs.
    payloads.extend(driver.push_token_full("<th", None, 512, 480, 1, None, Some(101)));
    payloads.extend(driver.push_token_full("ink>ok</think>", None, 512, 480, 2, None, Some(102)));
    payloads.extend(driver.push_token_full(
        "hi",
        Some(FinishReason::Stop),
        512,
        480,
        3,
        None,
        Some(103),
    ));

    let chunks: Vec<Value> = payloads
        .iter()
        .map(|p| serde_json::from_str::<Value>(p).unwrap())
        .collect();
    let collected_ids: Vec<i64> = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["token_ids"].as_array())
        .flat_map(|arr| arr.iter().filter_map(Value::as_i64))
        .collect();
    assert_eq!(collected_ids, vec![101, 102, 103]);

    let last = chunks.last().unwrap();
    assert_eq!(last["usage"]["prompt_tokens"], 512);
    assert_eq!(last["usage"]["prompt_tokens_details"]["cached_tokens"], 480);
    assert_eq!(last["usage"]["completion_tokens"], 3);
    assert_eq!(last["usage"]["total_tokens"], 515);
}

#[test]
fn test_completions_logprobs_schema_includes_top_logprobs_and_text_offset() {
    use onecat_engine::{TokenLogprobInfo, TokenOutput};

    use crate::openai_types::{
        CompletionLogprobsParam, CompletionRequest, build_completion_logprobs,
        format_completion_token_logprob_with, format_completion_top_logprobs_with,
    };

    // Verify OpenAI integer `"logprobs": 3` AND legacy `"logprobs": true, "top_logprobs": 2`.
    let req_int: CompletionRequest = serde_json::from_value(json!({
        "model": "qwen4",
        "prompt": "Hello",
        "logprobs": 3
    }))
    .unwrap();
    assert_eq!(req_int.logprobs, Some(CompletionLogprobsParam::Count(3)));
    assert_eq!(
        req_int.logprobs.unwrap().resolve(req_int.top_logprobs),
        (Some(true), Some(3))
    );

    let req_bool: CompletionRequest = serde_json::from_value(json!({
        "model": "qwen4",
        "prompt": "Hello",
        "logprobs": true,
        "top_logprobs": 2
    }))
    .unwrap();
    assert_eq!(req_bool.logprobs, Some(CompletionLogprobsParam::Bool(true)));
    assert_eq!(
        req_bool.logprobs.unwrap().resolve(req_bool.top_logprobs),
        (Some(true), Some(2))
    );

    // Pre-tokenized integer array prompt (standard OpenAI / vLLM `/v1/completions`)
    let req_ids: CompletionRequest = serde_json::from_value(json!({
        "model": "qwen4",
        "prompt": [151644, 872, 198],
        "logprobs": 5
    }))
    .unwrap();
    assert_eq!(
        req_ids.prompt.resolve_all().unwrap(),
        vec![crate::openai_types::ResolvedPrompt::TokenIds(vec![
            151644, 872, 198
        ])]
    );

    let decode = |tid: i32| match tid {
        1 => " world".to_string(),
        2 => " there".to_string(),
        3 => "!".to_string(),
        4 => ".".to_string(),
        _ => format!("<{tid}>"),
    };

    let lp1 = TokenLogprobInfo {
        logprob: -0.125,
        top_logprobs: vec![(1, -0.125), (2, -2.5)],
    };
    let lp2 = TokenLogprobInfo {
        logprob: -0.25,
        top_logprobs: vec![(3, -0.25), (4, -1.75)],
    };

    // Non-streaming `/v1/completions` aggregated logprobs schema
    let top_maps = vec![
        format_completion_top_logprobs_with(&lp1, decode),
        format_completion_top_logprobs_with(&lp2, decode),
    ];
    let agg = build_completion_logprobs(
        &[" world".to_string(), "!".to_string()],
        &[-0.125, -0.25],
        &top_maps,
        &[0, 6],
    )
    .unwrap();
    assert_eq!(agg["text_offset"], json!([0, 6]));
    assert_eq!(agg["tokens"], json!([" world", "!"]));
    assert_eq!(agg["token_logprobs"], json!([-0.125, -0.25]));
    assert_eq!(
        agg["top_logprobs"],
        json!([
            { " world": -0.125, " there": -2.5 },
            { "!": -0.25, ".": -1.75 }
        ])
    );

    // Duplicate decoded strings (e.g. multiple split-UTF8 byte tokens decoding to U+FFFD)
    // must keep the highest logprob rather than being clobbered by a lower-ranked token.
    let lp_dup = TokenLogprobInfo {
        logprob: -0.001,
        top_logprobs: vec![(10, -0.001), (11, -18.5)],
    };
    let dup_map = format_completion_top_logprobs_with(&lp_dup, |_| "\u{fffd}".to_string());
    assert!((dup_map["\u{fffd}"].as_f64().unwrap() - (-0.001)).abs() < 1e-6);

    // Streaming `/v1/completions` SSE chunk schema
    let tok = TokenOutput {
        token_id: 3,
        text_delta: "!".to_string(),
        finish_reason: None,
        prompt_tokens: 1,
        cached_tokens: 0,
        completion_tokens: 2,
        logprob_info: Some(lp2),
        matched_stop: None,
    };
    let sse_lp = format_completion_token_logprob_with(&tok, 6, decode).unwrap();
    assert_eq!(sse_lp["text_offset"], json!([6]));
    assert_eq!(sse_lp["tokens"], json!(["!"]));
    assert_eq!(sse_lp["token_logprobs"], json!([-0.25]));
    assert_eq!(sse_lp["top_logprobs"], json!([{ "!": -0.25, ".": -1.75 }]));

    // Empty `text_delta` (e.g. partial multi-byte UTF-8 fragment or special token) must fall back
    // to `decode_token(tok.token_id)` rather than emitting `""`.
    let partial_tok = TokenOutput {
        token_id: 1,
        text_delta: String::new(),
        finish_reason: None,
        prompt_tokens: 1,
        cached_tokens: 0,
        completion_tokens: 3,
        logprob_info: Some(lp1),
        matched_stop: None,
    };
    let partial_lp = format_completion_token_logprob_with(&partial_tok, 7, decode).unwrap();
    assert_eq!(partial_lp["tokens"], json!([" world"]));
}

#[test]
fn test_chat_sse_length_drops_unclosed_tool_call_and_keeps_closed_call() {
    let parser = OutputStreamParser::new(ParserFamily::Qwen4, false, true, true);
    let mut driver = ChatSseDriver::new(
        "chatcmpl-len".to_string(),
        "qwen4".to_string(),
        1_700_000_004,
        false,
        16,
        parser,
    );
    let mut payloads = Vec::new();
    for (txt, fr, ct) in [
        ("Checking.\n<tool_call>\n", None, 1),
        ("<function=get_order_details>\n", None, 2),
        ("<parameter=order_id>\n#W123", Some(FinishReason::Length), 3),
    ] {
        payloads.extend(driver.push_token(txt, fr, 16, ct));
    }
    let chunks: Vec<Value> = payloads
        .iter()
        .map(|p| serde_json::from_str::<Value>(p).unwrap())
        .collect();
    assert!(
        chunks
            .iter()
            .all(|c| c["choices"][0]["delta"].get("tool_calls").is_none())
    );
    assert_eq!(
        chunks.last().unwrap()["choices"][0]["finish_reason"],
        "length"
    );

    // Cleanly closed 1st call is emitted while trailing truncated 2nd call is dropped.
    let parser2 = OutputStreamParser::new(ParserFamily::Qwen4, false, true, true);
    let mut driver2 = ChatSseDriver::new(
        "chatcmpl-len2".to_string(),
        "qwen4".to_string(),
        1_700_000_005,
        false,
        16,
        parser2,
    );
    let mut payloads2 = Vec::new();
    payloads2.extend(driver2.push_token(
        "<tool_call>\n<function=lookup>\n<parameter=id>\n1\n</parameter>\n</function>\n</tool_call>",
        None,
        16,
        1,
    ));
    payloads2.extend(driver2.push_token(
        "\n<tool_call>\n<function=get_order_details>\n<parameter=order_id>\n#W123",
        Some(FinishReason::Length),
        16,
        2,
    ));
    let chunks2: Vec<Value> = payloads2
        .iter()
        .map(|p| serde_json::from_str::<Value>(p).unwrap())
        .collect();
    let names: Vec<&str> = chunks2
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["tool_calls"].as_array())
        .flat_map(|arr| arr.iter())
        .filter_map(|tc| tc["function"]["name"].as_str())
        .collect();
    assert_eq!(names, vec!["lookup"]);
    assert_eq!(
        chunks2.last().unwrap()["choices"][0]["finish_reason"],
        "length"
    );
}

#[test]
fn test_rsi0013_unmatched_stop_holdback_preserves_completion_labels_and_offsets() {
    use onecat_engine::{TokenLogprobInfo, TokenOutput};

    use crate::openai_multi_stream::{
        CompletionOffsetTracker, format_completion_token_logprob_tracked_with,
    };
    use crate::openai_types::format_completion_token_logprob_with;

    let decode_raw = |tid: i32| match tid {
        12095 => " Paris".to_string(),
        13 => ".".to_string(),
        15920 => " Which".to_string(),
        315 => " of".to_string(),
        279 => " the".to_string(),
        2701 => " following".to_string(),
        _ => format!("<{tid}>"),
    };
    let decode_slice = |ids: &[i32]| ids.iter().map(|&id| decode_raw(id)).collect::<String>();

    let ids = [12095, 13, 15920, 315, 279, 2701];
    let logprobs = [-0.69_f32, -0.77, -1.80, -0.09, -0.01, -0.001];

    // Compare baseline, multi-token prefix holdback, tail holdback on Length, and sub-token holdback.
    let scenarios: &[(&str, [&str; 6], Option<FinishReason>)] = &[
        (
            "base",
            [" Paris", ".", " Which", " of", " the", " following"],
            Some(FinishReason::Length),
        ),
        (
            "hold",
            ["", "", "", " Paris. Which of", " the", " following"],
            Some(FinishReason::Length),
        ),
        (
            "tail",
            [" Paris", ".", " Which", "", "", " of the following"],
            Some(FinishReason::Length),
        ),
        (
            "subtoken_hold",
            [" Pa", "ris.", " Which", " of", " the", " following"],
            Some(FinishReason::Length),
        ),
    ];

    for &(name, deltas, last_fr) in scenarios {
        let mut tracker = CompletionOffsetTracker::new();
        let mut tokens = Vec::new();
        let mut offsets = Vec::new();
        let mut tops = Vec::new();
        let mut text = String::new();
        for (i, ((&tid, &lp), &delta)) in ids.iter().zip(&logprobs).zip(&deltas).enumerate() {
            let tok = TokenOutput {
                token_id: tid,
                text_delta: delta.to_string(),
                finish_reason: last_fr.filter(|_| i + 1 == ids.len()),
                prompt_tokens: 5,
                cached_tokens: 0,
                completion_tokens: i + 1,
                logprob_info: Some(TokenLogprobInfo {
                    logprob: lp,
                    top_logprobs: vec![(tid, lp)],
                }),
                matched_stop: None,
            };
            text.push_str(&tok.text_delta);
            let chunk_lp = format_completion_token_logprob_tracked_with(
                &tok,
                &mut tracker,
                decode_raw,
                decode_slice,
            )
            .unwrap();
            tokens.push(chunk_lp["tokens"][0].as_str().unwrap().to_string());
            offsets.push(chunk_lp["text_offset"][0].as_u64().unwrap());
            let top_key = chunk_lp["top_logprobs"][0]
                .as_object()
                .unwrap()
                .keys()
                .next()
                .unwrap()
                .clone();
            tops.push(top_key);
        }
        assert_eq!(text, " Paris. Which of the following", "scenario {name}");
        assert_eq!(
            tokens,
            vec![" Paris", ".", " Which", " of", " the", " following"],
            "scenario {name}"
        );
        assert_eq!(offsets, vec![0, 6, 7, 13, 16, 20], "scenario {name}");
        assert_eq!(tokens, tops, "scenario {name}");
    }

    // Direct helper must also use decoded token label rather than flushed multi-token text_delta.
    let flushed = TokenOutput {
        token_id: 315,
        text_delta: " Paris. Which of".to_string(),
        finish_reason: None,
        prompt_tokens: 5,
        cached_tokens: 0,
        completion_tokens: 4,
        logprob_info: Some(TokenLogprobInfo {
            logprob: -0.09,
            top_logprobs: vec![(315, -0.09)],
        }),
        matched_stop: None,
    };
    let lp_val = format_completion_token_logprob_with(&flushed, 13, decode_raw).unwrap();
    assert_eq!(lp_val["tokens"], json!([" of"]));
    assert_eq!(lp_val["text_offset"], json!([13]));
}

#[test]
fn test_rsi0013_unmatched_stop_preserves_chat_emoji_cjk_and_eos_flush_bytes() {
    use onecat_engine::{TokenLogprobInfo, TokenOutput};

    use crate::openai_multi_stream::CompletionOffsetTracker;
    use crate::openai_types::format_chat_token_logprob_with;

    // 1. Emoji sequence with unmatched cross-token stop "🚀🧊❌" flushing "🚀🧊🍋" on token 3.
    let emoji_decode = |tid: i32| match tid {
        1 => ("🦊".to_string(), Some("🦊".as_bytes().to_vec())),
        2 => ("🚀".to_string(), Some("🚀".as_bytes().to_vec())),
        3 => ("🧊".to_string(), Some("🧊".as_bytes().to_vec())),
        4 => ("🍋".to_string(), Some("🍋".as_bytes().to_vec())),
        5 => ("<|im_end|>".to_string(), None),
        _ => (String::new(), Some(Vec::new())),
    };
    let emoji_steps = [
        (1, "🦊", None),
        (2, "", None),
        (3, "", None),
        (4, "🚀🧊🍋", None),
        (5, "", Some(FinishReason::Stop)),
    ];
    let parser = OutputStreamParser::new(ParserFamily::Qwen, false, false, false);
    let mut driver = ChatSseDriver::new(
        "chatcmpl-emoji".to_string(),
        "qwen2.5".to_string(),
        1_700_000_010,
        true,
        46,
        parser,
    );
    let mut payloads = Vec::new();
    for (idx, (tid, delta, fr)) in emoji_steps.into_iter().enumerate() {
        let tok = TokenOutput {
            token_id: tid,
            text_delta: delta.to_string(),
            finish_reason: fr,
            prompt_tokens: 46,
            cached_tokens: 0,
            completion_tokens: idx + 1,
            logprob_info: Some(TokenLogprobInfo {
                logprob: -0.01 * (idx as f32 + 1.0),
                top_logprobs: vec![(tid, -0.01 * (idx as f32 + 1.0))],
            }),
            matched_stop: None,
        };
        let lp = format_chat_token_logprob_with(&tok, emoji_decode);
        payloads.extend(driver.push_token_full(
            &tok.text_delta,
            tok.finish_reason,
            tok.prompt_tokens,
            0,
            tok.completion_tokens,
            lp,
            Some(tok.token_id),
        ));
    }
    let chunks: Vec<Value> = payloads
        .iter()
        .map(|p| serde_json::from_str::<Value>(p).unwrap())
        .collect();
    let content: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(content, "🦊🚀🧊🍋");
    let lp_entries: Vec<&Value> = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["logprobs"]["content"].as_array())
        .flat_map(|a| a.iter())
        .collect();
    let lp_tokens: Vec<&str> = lp_entries
        .iter()
        .map(|e| e["token"].as_str().unwrap())
        .collect();
    assert_eq!(lp_tokens, vec!["🦊", "🚀", "🧊", "🍋", "<|im_end|>"]);
    assert_eq!(
        lp_entries[3]["bytes"],
        json!("🍋".as_bytes().to_vec()),
        "4th emoji bytes must be 🍋 only, never 🚀🧊🍋"
    );
    assert_eq!(lp_entries[3]["top_logprobs"][0]["token"], "🍋");

    // 2. Chinese + multi-codepoint emoji with unmatched stop "🌧️青山XX".
    let utf_decode = |tid: i32| match tid {
        10 => "春".to_string(),
        11 => "雨".to_string(),
        12 => "🌧".to_string(),
        13 => "\u{fe0f}".to_string(),
        14 => "青山".to_string(),
        15 => "🦊".to_string(),
        _ => String::new(),
    };
    let utf_slice = |ids: &[i32]| ids.iter().map(|&id| utf_decode(id)).collect::<String>();
    let utf_steps = [
        (10, "春"),
        (11, "雨"),
        (12, ""),
        (13, ""),
        (14, ""),
        (15, "🌧\u{fe0f}青山🦊"),
    ];
    let mut tracker = CompletionOffsetTracker::new();
    let mut utf_offsets = Vec::new();
    let mut utf_labels = Vec::new();
    for (i, (tid, delta)) in utf_steps.into_iter().enumerate() {
        let tok = TokenOutput {
            token_id: tid,
            text_delta: delta.to_string(),
            finish_reason: None,
            prompt_tokens: 10,
            cached_tokens: 0,
            completion_tokens: i + 1,
            logprob_info: Some(TokenLogprobInfo {
                logprob: -0.05,
                top_logprobs: vec![(tid, -0.05)],
            }),
            matched_stop: None,
        };
        let chat_lp = format_chat_token_logprob_with(&tok, |id| {
            let s = utf_decode(id);
            let b = s.as_bytes().to_vec();
            (s, Some(b))
        })
        .unwrap();
        let (lbl, off) = tracker.next_token_label_and_offset(&tok, utf_decode, utf_slice);
        assert_eq!(chat_lp["token"], lbl);
        assert_eq!(chat_lp["bytes"], json!(lbl.as_bytes().to_vec()));
        utf_labels.push(lbl);
        utf_offsets.push(off);
    }
    assert_eq!(utf_labels, vec!["春", "雨", "🌧", "\u{fe0f}", "青山", "🦊"]);
    assert_eq!(utf_offsets, vec![0, 1, 2, 3, 4, 6]);

    // 3. EOS flushing held-back stop prefix ("99-OMEGA") must still label EOS as "<|im_end|>"
    //    with `bytes: null` to distinguish special stop tokens from visible text (RSI-0089).
    let eos_tok = TokenOutput {
        token_id: 5,
        text_delta: "99-OMEGA".to_string(),
        finish_reason: Some(FinishReason::Stop),
        prompt_tokens: 10,
        cached_tokens: 0,
        completion_tokens: 13,
        logprob_info: Some(TokenLogprobInfo {
            logprob: -0.0001,
            top_logprobs: vec![(5, -0.0001)],
        }),
        matched_stop: None,
    };
    let eos_lp = format_chat_token_logprob_with(&eos_tok, emoji_decode).unwrap();
    assert_eq!(eos_lp["token"], "<|im_end|>");
    assert!(eos_lp["bytes"].is_null());
}

#[test]
fn test_rsi0013_matched_stop_truncation_and_split_utf8_offsets() {
    use onecat_engine::{TokenLogprobInfo, TokenOutput};

    use crate::openai_multi_stream::CompletionOffsetTracker;

    // Matched sub-token stop "ris. Wh" truncates emitted text to " Pa", while per-token
    // labels and offsets stay true to the sampled tokens.
    let decode_raw = |tid: i32| match tid {
        12095 => " Paris".to_string(),
        13 => ".".to_string(),
        15920 => " Which".to_string(),
        // Split-UTF8 4-byte emoji 🦊 across two BPE tokens:
        201 => "\u{FFFD}".to_string(),
        202 => "\u{FFFD}\u{FFFD}".to_string(),
        203 => "!".to_string(),
        _ => String::new(),
    };
    let decode_slice = |ids: &[i32]| match ids {
        [201] => "\u{FFFD}".to_string(),
        [201, 202] => "🦊".to_string(),
        other => other.iter().map(|&id| decode_raw(id)).collect(),
    };

    let mut matched_tracker = CompletionOffsetTracker::new();
    let mut emitted_text = String::new();
    let mut labels = Vec::new();
    let mut offsets = Vec::new();
    let matched_steps = [
        (12095, " Pa", None, None),
        (13, "", None, None),
        (15920, "", Some(FinishReason::Stop), Some("ris. Wh")),
    ];
    for (i, (tid, delta, fr, matched)) in matched_steps.into_iter().enumerate() {
        let tok = TokenOutput {
            token_id: tid,
            text_delta: delta.to_string(),
            finish_reason: fr,
            prompt_tokens: 5,
            cached_tokens: 0,
            completion_tokens: i + 1,
            logprob_info: Some(TokenLogprobInfo {
                logprob: -0.5,
                top_logprobs: vec![(tid, -0.5)],
            }),
            matched_stop: matched.map(str::to_string),
        };
        emitted_text.push_str(&tok.text_delta);
        let (lbl, off) =
            matched_tracker.next_token_label_and_offset(&tok, decode_raw, decode_slice);
        labels.push(lbl);
        offsets.push(off);
    }
    assert_eq!(emitted_text, " Pa");
    assert_eq!(labels, vec![" Paris", ".", " Which"]);
    assert_eq!(offsets, vec![0, 6, 7]);

    // Split-UTF8 BPE sequence [201, 202] ("🦊") + [203] ("!") with unmatched stop holdback:
    // offsets must track the 1-char emoji cleanly ([0, 0, 1]) instead of counting U+FFFD chars.
    let mut utf8_tracker = CompletionOffsetTracker::new();
    let mut split_offsets = Vec::new();
    for (i, (tid, delta)) in [(201, ""), (202, ""), (203, "🦊!")].into_iter().enumerate() {
        let tok = TokenOutput {
            token_id: tid,
            text_delta: delta.to_string(),
            finish_reason: None,
            prompt_tokens: 1,
            cached_tokens: 0,
            completion_tokens: i + 1,
            logprob_info: Some(TokenLogprobInfo {
                logprob: -0.1,
                top_logprobs: vec![(tid, -0.1)],
            }),
            matched_stop: None,
        };
        let (_lbl, off) = utf8_tracker.next_token_label_and_offset(&tok, decode_raw, decode_slice);
        split_offsets.push(off);
    }
    assert_eq!(split_offsets, vec![0, 0, 1]);
}

#[test]
fn chat_sse_continuous_usage_stats_emits_cumulative_usage_every_chunk() {
    let parser = OutputStreamParser::new(ParserFamily::Qwen, false, false, false);
    let mut driver = ChatSseDriver::new(
        "chatcmpl-cont".to_string(),
        "deepseek-v4.1-flash".to_string(),
        123,
        true,
        16384,
        parser,
    )
    .with_continuous_usage_stats(true);

    let f1 = driver.push_token_full("Hello", None, 16384, 128, 1, None, None);
    let f2 = driver.push_token_full(" world", None, 16384, 128, 2, None, None);
    let f3 = driver.push_token_full("!", Some(FinishReason::Stop), 16384, 128, 3, None, None);

    assert_eq!(f1.len(), 1);
    assert_eq!(f2.len(), 1);
    assert_eq!(f3.len(), 2);
    let c1: Value = serde_json::from_str(&f1[0]).unwrap();
    let c2: Value = serde_json::from_str(&f2[0]).unwrap();
    let c3: Value = serde_json::from_str(&f3[0]).unwrap();
    let cf: Value = serde_json::from_str(&f3[1]).unwrap();
    assert_eq!(c1["usage"]["prompt_tokens"], 16384);
    assert_eq!(c1["usage"]["completion_tokens"], 1);
    assert_eq!(c1["usage"]["prompt_tokens_details"]["cached_tokens"], 128);
    assert_eq!(c2["usage"]["completion_tokens"], 2);
    assert_eq!(c3["usage"]["completion_tokens"], 3);
    assert_eq!(cf["usage"]["completion_tokens"], 3);
    assert_eq!(cf["choices"][0]["finish_reason"], "stop");
}

#[test]
fn test_chat_sse_driver_created_timestamps_advance_per_chunk() {
    // Regression test for issue #1948: `created` must not be frozen at request
    // start. The first chunk carries the request-start timestamp; every later
    // chunk is stamped at emission time. Here we anchor the request-start
    // timestamp 100s in the past — a frozen driver would keep emitting the
    // stale value forever.
    let parser = OutputStreamParser::new(ParserFamily::Qwen, false, false, false);
    let mut driver = ChatSseDriver::new(
        "chatcmpl-tsp".to_string(),
        "qwen4".to_string(),
        unix_now().saturating_sub(100),
        true,
        4,
        parser,
    );

    let mut payloads = Vec::new();
    for (txt, ct) in [("Hel", 1), ("lo ", 2), ("wor", 3)] {
        payloads.extend(driver.push_token(txt, None, 4, ct));
    }
    payloads.extend(driver.push_token("ld", Some(FinishReason::Stop), 4, 4));

    let chunks: Vec<Value> = payloads
        .iter()
        .map(|p| serde_json::from_str::<Value>(p).unwrap())
        .collect();
    assert!(
        chunks.len() >= 4,
        "expected >=4 chunks, got {}",
        chunks.len()
    );

    let first = chunks[0]["created"].as_u64().unwrap();
    let last = chunks[chunks.len() - 1]["created"].as_u64().unwrap();
    assert_eq!(
        first,
        unix_now().saturating_sub(100),
        "first chunk must carry the request-start created"
    );
    assert!(
        last >= unix_now().saturating_sub(100),
        "last chunk timestamp must be fresh"
    );
    // With a 100s-stale anchor, a per-chunk stamp must beat the stale anchor by
    // a wide margin — this is the property that #1948 broke.
    assert!(
        last > first + 50,
        "per-chunk created must advance (first={first}, last={last})"
    );
}
