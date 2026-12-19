// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Regression tests for RSI-0029 (embedded close tags),
// RSI-0014 (stop/EOF truncated tool calls), and RSI-0024 (disabled tool parsing).

use onecat_engine::FinishReason;
use serde_json::{Value, json};

use crate::anthropic_stream::AnthropicStreamDriver;
use crate::openai_stream::ChatSseDriver;
use crate::responses_stream::ResponsesStreamDriver;

use super::{
    OutputStreamParser, ParsedEvent, ParserFamily, ToolParamSchemaIndex, parse_complete,
    parse_complete_with_finish, parse_complete_with_finish_and_tools,
    parse_complete_with_finish_stop_and_tools,
};

fn split_1byte_utf8(input: &str) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut pending = Vec::with_capacity(4);
    for &b in input.as_bytes() {
        pending.push(b);
        if let Ok(s) = std::str::from_utf8(&pending) {
            chunks.push(s.to_string());
            pending.clear();
        }
    }
    assert!(pending.is_empty());
    chunks
}

fn collect_stream(
    family: ParserFamily,
    chunks: &[String],
    parse_tools: bool,
    finish: FinishReason,
    matched_stop: Option<&str>,
) -> (String, Vec<(String, String)>, bool) {
    let mut parser = OutputStreamParser::new(family, false, false, parse_tools);
    let mut events = Vec::new();
    for ch in chunks {
        events.extend(parser.push(ch));
    }
    events.extend(parser.finish_with_stop(finish, matched_stop));

    let mut content = String::new();
    let mut calls: Vec<(String, String, bool)> = Vec::new();
    for ev in events {
        match ev {
            ParsedEvent::Content(c) => content.push_str(&c),
            ParsedEvent::ToolStart { index, name, .. } => {
                while calls.len() <= index {
                    calls.push((String::new(), String::new(), false));
                }
                calls[index].0 = name;
            }
            ParsedEvent::ToolArgsDelta { index, delta } => {
                calls[index].1.push_str(&delta);
            }
            ParsedEvent::ToolComplete { index } => {
                if let Some(slot) = calls.get_mut(index) {
                    slot.2 = true;
                }
            }
            ParsedEvent::Reasoning(_) => {}
        }
    }
    let completed = calls
        .into_iter()
        .filter_map(|(n, a, done)| done.then_some((n, a)))
        .collect();
    (content, completed, parser.had_truncated_tool_call())
}

#[test]
fn rsi_0029_hermes_json_embedded_close_tags_and_escapes_1byte_parity() {
    let payloads = [
        "left</tool_call>right",
        "left<tool_call>right",
        "record: <tool_call>READ</tool_call> end",
        "\"a\" \\ </tool_call> Ω",
        "path\\",
        "path\\\"</tool_call>",
        "</tool_call>",
        "left</tool_call",
        "X</tool_call>Y</tool_call>Z",
        "line 1\n```xml\n</tool_call>\n```\nline 2",
        "{\"a\":\"</tool_call>\"}",
        "if (q) { return \"}\"; } </tool_call>",
        "样本-A🌞</tool_call>β",
    ];

    for key_val in payloads {
        let args_obj = json!({ "key": key_val });
        let args_json = serde_json::to_string(&args_obj).expect("serialize args");
        let raw = format!(
            "<tool_call>\n{{\"name\": \"Lookup\", \"arguments\": {args_json}}}\n</tool_call>"
        );

        let parsed = parse_complete(ParserFamily::Qwen, &raw, false, false, true);
        assert!(
            parsed.content.is_empty(),
            "leaked for {key_val:?}: {:?}",
            parsed.content
        );
        assert_eq!(parsed.tool_calls.len(), 1, "payload={key_val:?}");
        assert_eq!(parsed.tool_calls[0].name, "Lookup");
        let got: Value = serde_json::from_str(&parsed.tool_calls[0].arguments).expect("valid json");
        assert_eq!(got, args_obj, "non-stream mismatch for {key_val:?}");

        let one_byte = split_1byte_utf8(&raw);
        let (stream_content, stream_calls, truncated) = collect_stream(
            ParserFamily::Qwen,
            &one_byte,
            true,
            FinishReason::Stop,
            None,
        );
        assert!(!truncated);
        assert!(stream_content.is_empty(), "stream leak for {key_val:?}");
        assert_eq!(stream_calls.len(), 1, "stream count for {key_val:?}");
        assert_eq!(stream_calls[0].0, "Lookup");
        let got_stream: Value = serde_json::from_str(&stream_calls[0].1).expect("stream json");
        assert_eq!(got_stream, args_obj, "1-byte mismatch for {key_val:?}");
    }
}

#[test]
fn rsi_0029_nested_stringified_and_consecutive_calls_with_close_tags() {
    // 1. Deeply nested object/array containing multiple `</tool_call>` values.
    let nested_args = json!({
        "outer": {
            "arr": [
                { "k": "a</tool_call>b" },
                { "k": "c\\\"</tool_call>d\\\\" }
            ],
            "tag": "</tool_call>"
        }
    });
    let nested_raw = format!(
        "<tool_call>\n{{\"name\":\"Lookup\",\"arguments\":{}}}\n</tool_call>",
        serde_json::to_string(&nested_args).expect("nested json")
    );
    let (content, calls, truncated) = collect_stream(
        ParserFamily::Qwen,
        &split_1byte_utf8(&nested_raw),
        true,
        FinishReason::Stop,
        None,
    );
    assert!(!truncated);
    assert!(content.is_empty());
    assert_eq!(calls.len(), 1);
    assert_eq!(
        serde_json::from_str::<Value>(&calls[0].1).expect("valid"),
        nested_args
    );

    // 2. Stringified JSON `arguments` containing `</tool_call>`.
    let str_args = serde_json::to_string(&json!({ "key": "left</tool_call>right" })).expect("s");
    let str_call = format!(
        "<tool_call>\n{{\"name\":\"Lookup\",\"arguments\":{}}}\n</tool_call>",
        serde_json::to_string(&str_args).expect("quoted")
    );
    let (_, scalls, strunc) = collect_stream(
        ParserFamily::Qwen,
        &split_1byte_utf8(&str_call),
        true,
        FinishReason::Stop,
        None,
    );
    assert!(!strunc);
    assert_eq!(scalls.len(), 1);
    assert_eq!(
        serde_json::from_str::<Value>(&scalls[0].1).expect("valid"),
        json!({ "key": "left</tool_call>right" })
    );

    // 3. Two consecutive tool calls both containing `</tool_call>` inside strings.
    let two_calls = concat!(
        "<tool_call>\n{\"name\":\"Lookup\",\"arguments\":{\"key\":\"first</tool_call>one\"}}\n</tool_call>\n",
        "<tool_call>\n{\"name\":\"Lookup\",\"arguments\":{\"key\":\"second</tool_call>two\"}}\n</tool_call>",
    );
    let (t2, c2, tr2) = collect_stream(
        ParserFamily::Qwen,
        &split_1byte_utf8(two_calls),
        true,
        FinishReason::Stop,
        None,
    );
    assert!(!tr2);
    assert_eq!(t2, "\n");
    assert_eq!(c2.len(), 2);
    assert_eq!(
        serde_json::from_str::<Value>(&c2[0].1).expect("c0"),
        json!({ "key": "first</tool_call>one" })
    );
    assert_eq!(
        serde_json::from_str::<Value>(&c2[1].1).expect("c1"),
        json!({ "key": "second</tool_call>two" })
    );

    // 4. Malformed unclosed string literal with `</tool_call>` on EOF must NOT emit broken call.
    let unclosed =
        "<tool_call>\n{\"name\":\"Lookup\",\"arguments\":{\"key\":\"unclosed</tool_call>";
    let (tu, cu, tru) = collect_stream(
        ParserFamily::Qwen,
        &split_1byte_utf8(unclosed),
        true,
        FinishReason::Stop,
        None,
    );
    assert!(tru);
    assert!(tu.is_empty());
    assert!(cu.is_empty());
}

#[test]
fn rsi_0029_xml_gemma4_inkling2_and_three_api_sse_drivers() {
    // 1. Qwen4 XML parameter containing `</tool_call>` and `</function>` with RSI-0010 schema.
    let xml_raw = concat!(
        "<tool_call>\n<function=Lookup>\n<parameter=key>\n",
        "left</tool_call></function>right\n",
        "</parameter>\n</function>\n</tool_call>",
    );
    let tools = [json!({
        "type": "function",
        "function": {
            "name": "Lookup",
            "parameters": {
                "type": "object",
                "properties": { "key": { "type": "string" } },
                "required": ["key"]
            }
        }
    })];
    let schemas = ToolParamSchemaIndex::from_raw_tools(Some(&tools));
    let parsed_xml = parse_complete_with_finish_and_tools(
        ParserFamily::Qwen4,
        xml_raw,
        false,
        false,
        true,
        FinishReason::Stop,
        schemas,
    );
    assert!(parsed_xml.content.is_empty());
    assert_eq!(parsed_xml.tool_calls.len(), 1);
    assert_eq!(
        serde_json::from_str::<Value>(&parsed_xml.tool_calls[0].arguments).expect("xml json"),
        json!({ "key": "left</tool_call></function>right" })
    );

    // 2. Gemma4 `<tool_call|>` inside `<|"|>...<|"|>` string (1-byte chunks).
    let g4_raw = "<|tool_call>call:Lookup{key:<|\"|>left<tool_call|>right<|\"|>}<tool_call|>";
    let (g4_txt, g4_calls, _) = collect_stream(
        ParserFamily::Gemma4,
        &split_1byte_utf8(g4_raw),
        true,
        FinishReason::Stop,
        None,
    );
    assert!(g4_txt.is_empty());
    assert_eq!(g4_calls.len(), 1);
    assert_eq!(
        serde_json::from_str::<Value>(&g4_calls[0].1).expect("g4 json"),
        json!({ "key": "left<tool_call|>right" })
    );

    // 3. Inkling2 `<|end_message|>` inside JSON string (1-byte chunks).
    let ink_raw = "<|message_model|>Lookup<|content_invoke_tool_json|>{\"name\":\"Lookup\",\"args\":{\"key\":\"left<|end_message|>right\"}}<|end_message|>";
    let (ink_txt, ink_calls, _) = collect_stream(
        ParserFamily::Inkling2,
        &split_1byte_utf8(ink_raw),
        true,
        FinishReason::Stop,
        None,
    );
    assert!(ink_txt.is_empty());
    assert_eq!(ink_calls.len(), 1);
    assert_eq!(
        serde_json::from_str::<Value>(&ink_calls[0].1).expect("ink json"),
        json!({ "key": "left<|end_message|>right" })
    );

    // 4. All 3 API SSE drivers on 1-byte chunks for the exact RSI-0029 reproducer.
    let raw = "<tool_call>\n{\"name\": \"Lookup\", \"arguments\": {\"key\": \"left</tool_call>right\"}}\n</tool_call>";
    let chunks = split_1byte_utf8(raw);
    let total = chunks.len();
    let expected = json!({ "key": "left</tool_call>right" });

    let mut chat = ChatSseDriver::new(
        "chatcmpl-29".to_string(),
        "m".to_string(),
        1,
        false,
        8,
        OutputStreamParser::new(ParserFamily::Qwen, false, false, true),
    );
    let mut chat_text = String::new();
    let mut chat_args = String::new();
    let mut chat_finish = String::new();
    for (idx, ch) in chunks.iter().enumerate() {
        let fr = (idx + 1 == total).then_some(FinishReason::Stop);
        for payload in chat.push_token(ch, fr, 8, idx + 1) {
            let v: Value = serde_json::from_str(&payload).expect("chat json");
            let c0 = &v["choices"][0];
            if let Some(s) = c0["delta"]["content"].as_str() {
                chat_text.push_str(s);
            }
            if let Some(arr) = c0["delta"]["tool_calls"].as_array() {
                for tc in arr {
                    if let Some(a) = tc["function"]["arguments"].as_str() {
                        chat_args.push_str(a);
                    }
                }
            }
            if let Some(f) = c0["finish_reason"].as_str() {
                chat_finish = f.to_string();
            }
        }
    }
    assert!(chat_text.is_empty());
    assert_eq!(chat_finish, "tool_calls");
    assert_eq!(
        serde_json::from_str::<Value>(&chat_args).expect("a"),
        expected
    );

    let mut anth = AnthropicStreamDriver::new(
        "msg_29".to_string(),
        "m".to_string(),
        8,
        OutputStreamParser::new(ParserFamily::Qwen, false, false, true),
    );
    let mut anth_evs = anth.ensure_started();
    for (idx, ch) in chunks.iter().enumerate() {
        let fr = (idx + 1 == total).then_some(FinishReason::Stop);
        anth_evs.extend(anth.push_token(ch, fr, 8, idx + 1));
    }
    let mut anth_text = String::new();
    let mut anth_args = String::new();
    let mut anth_stop = String::new();
    for (ev, data) in &anth_evs {
        let v: Value = serde_json::from_str(data).expect("anth json");
        if *ev == "content_block_delta" {
            if let Some(t) = v["delta"]["text"].as_str() {
                anth_text.push_str(t);
            }
            if let Some(pj) = v["delta"]["partial_json"].as_str() {
                anth_args.push_str(pj);
            }
        } else if *ev == "message_delta" {
            anth_stop = v["delta"]["stop_reason"].as_str().unwrap_or("").to_string();
        }
    }
    assert!(anth_text.is_empty());
    assert_eq!(anth_stop, "tool_use");
    assert_eq!(
        serde_json::from_str::<Value>(&anth_args).expect("a"),
        expected
    );

    let mut resp = ResponsesStreamDriver::new(
        "resp_29".to_string(),
        "m".to_string(),
        1,
        8,
        OutputStreamParser::new(ParserFamily::Qwen, false, false, true),
    );
    let mut resp_evs = resp.ensure_started();
    for (idx, ch) in chunks.iter().enumerate() {
        let fr = (idx + 1 == total).then_some(FinishReason::Stop);
        resp_evs.extend(resp.push_token(ch, fr, 8, idx + 1));
    }
    let last: Value = serde_json::from_str(&resp_evs.last().expect("done").1).expect("last");
    assert_eq!(last["response"]["status"], "completed");
    assert_eq!(last["response"]["output_text"], "");
    let fc = &last["response"]["output"][0];
    assert_eq!(fc["type"], "function_call");
    assert_eq!(fc["name"], "Lookup");
    assert_eq!(
        serde_json::from_str::<Value>(fc["arguments"].as_str().expect("args")).expect("a"),
        expected
    );
}

#[test]
fn rsi_0014_stop_sequence_truncating_json_drops_broken_call_and_preserves_prior() {
    let mid_break =
        "<tool_call>\n{\"name\": \"Lookup\", \"arguments\": {\"ticket\": \"NIMBUS-28947";
    let right_brace = "<tool_call>\n{\"name\": \"Lookup\", \"arguments\": {\"ticket\": \"NIMBUS-28947-BREAK-END-633129\"";

    for (raw, stop_seq) in [(mid_break, "-BREAK-"), (right_brace, "}")] {
        // 1. Explicit `matched_stop` via non-streaming helper.
        let p_stop = parse_complete_with_finish_stop_and_tools(
            ParserFamily::Qwen,
            raw,
            false,
            false,
            true,
            FinishReason::Stop,
            Some(stop_seq),
            None,
        );
        assert!(p_stop.tool_calls.is_empty(), "leaked call on {stop_seq}");
        assert!(p_stop.content.is_empty(), "leaked raw frame on {stop_seq}");

        // 2. Even without `matched_stop` (natural Stop EOF), broken unclosed JSON MUST drop.
        let p_eof = parse_complete_with_finish(
            ParserFamily::Qwen,
            raw,
            false,
            false,
            true,
            FinishReason::Stop,
        );
        assert!(p_eof.tool_calls.is_empty());
        assert!(p_eof.content.is_empty());

        // 3. 1-byte streaming never emits ToolStart/ToolArgsDelta/ToolComplete.
        let chunks = split_1byte_utf8(raw);
        let (sc, calls, truncated) = collect_stream(
            ParserFamily::Qwen,
            &chunks,
            true,
            FinishReason::Stop,
            Some(stop_seq),
        );
        assert!(truncated);
        assert!(sc.is_empty());
        assert!(calls.is_empty());
    }

    // 4. Cleanly closed 1st call MUST be kept while trailing stop-truncated 2nd call is dropped.
    let keep_first_cases = [
        (
            ParserFamily::Qwen,
            concat!(
                "<tool_call>\n{\"name\":\"Lookup\",\"arguments\":{\"ticket\":\"OK-1\"}}\n</tool_call>\n",
                "<tool_call>\n{\"name\":\"Lookup\",\"arguments\":{\"ticket\":\"NIMBUS-28947",
            ),
        ),
        (
            ParserFamily::Qwen4,
            concat!(
                "<tool_call>\n<function=Lookup>\n<parameter=ticket>\nOK-1\n</parameter>\n</function>\n</tool_call>\n",
                "<tool_call>\n<function=Lookup>\n<parameter=ticket>\nNIMBUS-28947",
            ),
        ),
        (
            ParserFamily::DeepSeekV41,
            concat!(
                "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"Lookup\">\n",
                "<｜DSML｜ parameter name=\"ticket\" string=\"true\">OK-1</｜DSML｜ parameter>\n",
                "</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"Lookup\">\n",
                "<｜DSML｜ parameter name=\"ticket\" string=\"true\">NIMBUS-28947",
            ),
        ),
        (
            ParserFamily::Gemma4,
            concat!(
                "<|tool_call>call:Lookup{ticket:<|\"|>OK-1<|\"|>}<tool_call|>",
                "<|tool_call>call:Lookup{ticket:<|\"|>NIMBUS-28947",
            ),
        ),
        (
            ParserFamily::Inkling2,
            concat!(
                "<|message_model|>Lookup<|content_invoke_tool_json|>{\"name\":\"Lookup\",\"args\":{\"ticket\":\"OK-1\"}}<|end_message|>",
                "<|message_model|>Lookup<|content_invoke_tool_json|>{\"name\":\"Lookup\",\"args\":{\"ticket\":\"NIMBUS-28947",
            ),
        ),
    ];

    for (fam, raw) in keep_first_cases {
        for matched in [Some("-BREAK-"), None] {
            let (content, calls, truncated) = collect_stream(
                fam,
                &split_1byte_utf8(raw),
                true,
                FinishReason::Stop,
                matched,
            );
            assert!(
                truncated,
                "family={} matched={matched:?} not truncated",
                fam.as_str()
            );
            assert!(
                !content.contains("NIMBUS-28947"),
                "family={} leaked truncated fragment: {content:?}",
                fam.as_str()
            );
            assert_eq!(
                calls.len(),
                1,
                "family={} matched={matched:?}",
                fam.as_str()
            );
            assert_eq!(calls[0].0, "Lookup");
            assert_eq!(
                serde_json::from_str::<Value>(&calls[0].1).expect("valid"),
                json!({ "ticket": "OK-1" })
            );
        }
    }

    // 5. Stop sequence hitting BEFORE `</tool_call>` drops the unclosed frame even when outer `{}` closed.
    let unclosed_frame = "<tool_call>\n{\"name\":\"Lookup\",\"arguments\":{\"ticket\":\"OK-1\"}}";
    let p_unclosed = parse_complete_with_finish_stop_and_tools(
        ParserFamily::Qwen,
        unclosed_frame,
        false,
        false,
        true,
        FinishReason::Stop,
        Some("</tool_call>"),
        None,
    );
    assert!(p_unclosed.tool_calls.is_empty());

    // 6. Malformed JSON even inside a closed `</tool_call>` MUST NOT emit an executable tool call.
    let bad_closed =
        "<tool_call>\n{\"name\":\"Lookup\",\"arguments\":{\"ticket\":bad}}\n</tool_call>";
    let p_bad = parse_complete(ParserFamily::Qwen, bad_closed, false, false, true);
    assert!(p_bad.tool_calls.is_empty());

    // 7. Wire precision (>64-bit integer) preserved in Hermes JSON calls alongside RSI-0010.
    let big_raw = "<tool_call>\n{\"name\":\"Lookup\",\"arguments\":{\"big\":123456789012345678901}}\n</tool_call>";
    let p_big = parse_complete(ParserFamily::Qwen, big_raw, false, false, true);
    assert_eq!(p_big.tool_calls.len(), 1);
    assert_eq!(
        p_big.tool_calls[0].arguments,
        "{\"big\":123456789012345678901}"
    );
}

#[test]
fn rsi_0024_parse_tools_disabled_never_emits_structured_calls_or_strips_user_xml() {
    // 1. Explicit user-requested XML examples stay untouched in plain text when `parse_tools=false`.
    let xml_example = "Example:\n<tool_call>\n{\"name\":\"Lookup\",\"arguments\":{\"ticket\":\"EAGLE-5733\"}}\n</tool_call>";
    for fam in [
        ParserFamily::Qwen,
        ParserFamily::Qwen4,
        ParserFamily::DeepSeekV41,
        ParserFamily::DeepSeekV32,
        ParserFamily::Gemma4,
        ParserFamily::Generic,
    ] {
        let p = parse_complete(fam, xml_example, false, false, false);
        assert!(p.tool_calls.is_empty(), "family={}", fam.as_str());
        assert_eq!(p.content, xml_example, "family={}", fam.as_str());
    }

    // 2. Inkling2 with `parse_tools=false` still unwraps `<|content_text|>` but NEVER emits tool calls.
    let ink_text = "<|message_model|><|content_text|>NO_ACCESS<|end_message|>";
    let p_ink_txt = parse_complete(ParserFamily::Inkling2, ink_text, false, false, false);
    assert!(p_ink_txt.tool_calls.is_empty());
    assert_eq!(p_ink_txt.content, "NO_ACCESS");

    let ink_call = "<|message_model|>Lookup<|content_invoke_tool_json|>{\"name\":\"Lookup\",\"args\":{\"ticket\":\"EAGLE-5733\"}}<|end_message|>";
    let p_ink_no = parse_complete(ParserFamily::Inkling2, ink_call, false, false, false);
    assert!(
        p_ink_no.tool_calls.is_empty(),
        "Inkling2 must not emit structured tool_calls when parse_tools=false"
    );
}

#[test]
fn rsi_0033_qwen4_disabled_thinking_strips_orphan_leading_close_tag_with_api_parity() {
    // Exact RSI-0033 token sequence: `[("</think>", 248069), ("RE", 762), ("TRY", 25365),
    // ("-", 12), ("2", 17), ("", 248046 + Stop)]`.
    let steps = [
        ("</think>", Some(248_069), None, 1),
        ("RE", Some(762), None, 2),
        ("TRY", Some(25_365), None, 3),
        ("-", Some(12), None, 4),
        ("2", Some(17), None, 5),
        ("", Some(248_046), Some(FinishReason::Stop), 6),
    ];

    // 1. OpenAI Chat SSE with `return_token_ids=true` suppresses `</think>` at frame 0 while
    //    preserving every raw generated token_id in exact order and total count == 6.
    let parser = OutputStreamParser::new(ParserFamily::Qwen4, false, false, false);
    let mut chat = ChatSseDriver::new(
        "chatcmpl-rsi33".to_string(),
        "qwen4".to_string(),
        1_700_000_033,
        true,
        2047,
        parser,
    )
    .with_return_token_ids(true);
    let mut payloads = Vec::new();
    for (txt, tid, fr, ct) in steps {
        payloads.extend(chat.push_token_full(txt, fr, 2047, 0, ct, None, tid));
    }
    let chunks: Vec<Value> = payloads
        .iter()
        .map(|p| serde_json::from_str::<Value>(p).expect("sse json"))
        .collect();
    let first_content = chunks
        .iter()
        .find_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .expect("first content delta");
    assert_eq!(first_content, "RE");
    let streamed_content: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(streamed_content, "RETRY-2");
    assert!(
        chunks
            .iter()
            .all(|c| c["choices"][0]["delta"].get("reasoning_content").is_none())
    );
    let all_token_ids: Vec<i64> = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["token_ids"].as_array())
        .flat_map(|arr| arr.iter())
        .filter_map(Value::as_i64)
        .collect();
    assert_eq!(all_token_ids, vec![248_069, 762, 25_365, 12, 17, 248_046]);
    let finish_chunk = &chunks[chunks.len() - 2];
    assert_eq!(finish_chunk["choices"][0]["finish_reason"], "stop");
    assert!(finish_chunk["usage"].is_null());
    let usage_chunk = chunks.last().expect("standalone usage chunk");
    assert_eq!(usage_chunk["choices"], serde_json::json!([]));
    assert_eq!(usage_chunk["usage"]["completion_tokens"], 6);

    // 2. Non-streaming `parse_complete` matches exact streamed content with `reasoning == None`.
    let non_stream = parse_complete(ParserFamily::Qwen4, "</think>RETRY-2", false, false, false);
    assert_eq!(non_stream.reasoning, None);
    assert_eq!(non_stream.content, "RETRY-2");

    // 3. Anthropic Messages SSE and OpenAI Responses SSE also emit clean `"RETRY-2"`.
    let mut anth = AnthropicStreamDriver::new(
        "msg-rsi33".to_string(),
        "qwen4".to_string(),
        2047,
        OutputStreamParser::new(ParserFamily::Qwen4, false, false, false),
    );
    let mut anth_evs = Vec::new();
    for (txt, _, fr, ct) in steps {
        anth_evs.extend(anth.push_token(txt, fr, 2047, ct));
    }
    let anth_text: String = anth_evs
        .iter()
        .filter(|(ev, _)| *ev == "content_block_delta")
        .filter_map(|(_, d)| serde_json::from_str::<Value>(d).ok())
        .filter_map(|v| v["delta"]["text"].as_str().map(str::to_string))
        .collect();
    assert_eq!(anth_text, "RETRY-2");

    let mut resp = ResponsesStreamDriver::new(
        "resp-rsi33".to_string(),
        "qwen4".to_string(),
        1_700_000_033,
        2047,
        OutputStreamParser::new(ParserFamily::Qwen4, false, false, false),
    );
    let mut resp_evs = resp.ensure_started();
    for (txt, _, fr, ct) in steps {
        resp_evs.extend(resp.push_token(txt, fr, 2047, ct));
    }
    let resp_text: String = resp_evs
        .iter()
        .filter(|(ev, _)| *ev == "response.output_text.delta")
        .filter_map(|(_, d)| serde_json::from_str::<Value>(d).ok())
        .filter_map(|v| v["delta"].as_str().map(str::to_string))
        .collect();
    assert_eq!(resp_text, "RETRY-2");

    // 4. Orphan leading `</think>` before a Qwen4 XML tool call still parses the call cleanly.
    let tool_raw = concat!(
        "</think><tool_call>\n<function=Lookup>\n",
        "<parameter=key>\nALPHA\n</parameter>\n",
        "</function>\n</tool_call>",
    );
    let p_tool = parse_complete(ParserFamily::Qwen4, tool_raw, false, false, true);
    assert!(p_tool.content.is_empty());
    assert_eq!(p_tool.tool_calls.len(), 1);
    assert_eq!(p_tool.tool_calls[0].name, "Lookup");
    assert_eq!(
        serde_json::from_str::<Value>(&p_tool.tool_calls[0].arguments).expect("tool json"),
        json!({"key": "ALPHA"})
    );

    // 5. Explicit literal `</think>`, mid-content tags, and fenced code blocks are preserved.
    for literal in [
        "</think>",
        "marker </think> inside prose",
        "```xml\n</think>\n```",
    ] {
        let p = parse_complete(ParserFamily::Qwen4, literal, false, false, false);
        assert_eq!(p.content, literal);
        assert_eq!(p.reasoning, None);

        let (streamed, _, _) = collect_stream(
            ParserFamily::Qwen4,
            &split_1byte_utf8(literal),
            false,
            FinishReason::Stop,
            None,
        );
        assert_eq!(streamed, literal);
    }
}
