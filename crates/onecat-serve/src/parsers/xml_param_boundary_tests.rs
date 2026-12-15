// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Regression tests for RSI-0047: literal `</parameter>` and XML-like
// payloads inside Qwen4 XML tool-call parameters (parser, streaming SSE drivers, grammar,
// strict schema enforcement, and SingleToolStopMask).

use std::sync::Arc;

use onecat_engine::FinishReason;
use onecat_engine::request::TokenMaskProvider;
use serde_json::{Value, json};

use crate::anthropic_stream::AnthropicStreamDriver;
use crate::grammar::{SingleToolStopMask, ToolChoice, ToolGrammarOptions, compile_tool_grammar};
use crate::openai_stream::ChatSseDriver;
use crate::responses_stream::ResponsesStreamDriver;

use super::{
    OutputStreamParser, ParsedEvent, ParserFamily, ToolParamSchemaIndex,
    parse_complete_with_finish_and_tools,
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

fn single_key_tool(key_schema: Value, strict: bool) -> Vec<Value> {
    vec![json!({
        "type": "function",
        "function": {
            "name": "Lookup",
            "strict": strict,
            "parameters": {
                "type": "object",
                "properties": { "key": key_schema },
                "required": ["key"],
                "additionalProperties": false
            }
        }
    })]
}

fn wrap_qwen4_xml(func: &str, params: &[(&str, &str)]) -> String {
    let mut s = format!("<tool_call>\n<function={func}>\n");
    for (k, v) in params {
        s.push_str(&format!("<parameter={k}>\n{v}\n</parameter>\n"));
    }
    s.push_str("</function>\n</tool_call>");
    s
}

fn run_1byte_stream(
    raw: &str,
    schemas: Option<Arc<ToolParamSchemaIndex>>,
) -> (String, Vec<(String, String)>, bool) {
    let mut parser =
        OutputStreamParser::with_tool_schemas(ParserFamily::Qwen4, false, false, true, schemas);
    let mut events = Vec::new();
    for ch in split_1byte_utf8(raw) {
        events.extend(parser.push(&ch));
    }
    events.extend(parser.finish_with_reason(FinishReason::Stop));

    let mut content = String::new();
    let mut calls: Vec<(String, String)> = Vec::new();
    for ev in events {
        match ev {
            ParsedEvent::Content(c) => content.push_str(&c),
            ParsedEvent::ToolStart { index, name, .. } => {
                while calls.len() <= index {
                    calls.push((String::new(), String::new()));
                }
                calls[index].0 = name;
            }
            ParsedEvent::ToolArgsDelta { index, delta } => {
                calls[index].1.push_str(&delta);
            }
            ParsedEvent::Reasoning(_) | ParsedEvent::ToolComplete { .. } => {}
        }
    }
    (content, calls, parser.had_truncated_tool_call())
}

#[test]
fn rsi_0047_xml_param_literal_close_tags_nonstream_and_1byte_parity() {
    let payloads = [
        "left</parameter>right",
        "left\n</parameter>\nright",
        "左</parameter>右",
        "左\n</parameter>\n右",
        "left</parameter>",
        "</parameter>",
        "a</parameter>b</parameter>c",
        "left</ parameter>right",
        "left</tool_call>right",
        "left</title>right",
        "left</function>right",
        "left<parameter=key>right",
        "left</parameter>right</tool_call>",
        "left</parameter>\n<parameter=bogus>right",
        "prefix\n</parameter>\n</function>still_value\nsuffix",
    ];

    for val in payloads {
        let tools = single_key_tool(json!({ "type": "string", "enum": [val] }), true);
        let schemas = ToolParamSchemaIndex::from_raw_tools(Some(&tools));
        let raw = wrap_qwen4_xml("Lookup", &[("key", val)]);
        let expected = json!({ "key": val });

        let parsed = parse_complete_with_finish_and_tools(
            ParserFamily::Qwen4,
            &raw,
            false,
            false,
            true,
            FinishReason::Stop,
            schemas.clone(),
        );
        assert!(
            parsed.content.is_empty(),
            "non-stream content leaked for {val:?}: {:?}",
            parsed.content
        );
        assert_eq!(parsed.tool_calls.len(), 1, "non-stream count for {val:?}");
        assert_eq!(parsed.tool_calls[0].name, "Lookup");
        assert_eq!(
            serde_json::from_str::<Value>(&parsed.tool_calls[0].arguments).expect("valid json"),
            expected,
            "non-stream value mismatch for {val:?}"
        );

        let (scontent, scalls, trunc) = run_1byte_stream(&raw, schemas);
        assert!(!trunc, "unexpected truncation for {val:?}");
        assert!(
            scontent.is_empty(),
            "1-byte stream content leaked for {val:?}: {scontent:?}"
        );
        assert_eq!(scalls.len(), 1, "1-byte stream count for {val:?}");
        assert_eq!(scalls[0].0, "Lookup");
        assert_eq!(
            serde_json::from_str::<Value>(&scalls[0].1).expect("stream json"),
            expected,
            "1-byte stream value mismatch for {val:?}"
        );
    }
}

#[test]
fn rsi_0047_multi_param_multi_function_and_consecutive_calls() {
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "Multi",
            "strict": true,
            "parameters": {
                "type": "object",
                "properties": {
                    "a": { "type": "string" },
                    "b": { "type": "string" }
                },
                "required": ["a", "b"],
                "additionalProperties": false
            }
        }
    })];
    let schemas = ToolParamSchemaIndex::from_raw_tools(Some(&tools));

    // 1. Adjacent parameters where both contain literal `</parameter>`.
    let multi = wrap_qwen4_xml(
        "Multi",
        &[
            ("a", "left</parameter>right"),
            ("b", "foo\n</parameter>\nbar"),
        ],
    );
    let (txt, calls, trunc) = run_1byte_stream(&multi, schemas.clone());
    assert!(!trunc);
    assert!(txt.is_empty());
    assert_eq!(calls.len(), 1);
    assert_eq!(
        serde_json::from_str::<Value>(&calls[0].1).expect("json"),
        json!({ "a": "left</parameter>right", "b": "foo\n</parameter>\nbar" })
    );

    // 2. Two `<function=...>` blocks inside ONE `<tool_call>...</tool_call>` wrapper.
    let two_fns = concat!(
        "<tool_call>\n",
        "<function=Multi>\n<parameter=a>\n左</parameter>右\n</parameter>\n<parameter=b>\n1</parameter>2\n</parameter>\n</function>\n",
        "<function=Multi>\n<parameter=a>\nx\n</parameter>\n</parameter>\n<parameter=b>\n</parameter>\n</parameter>\n</function>\n",
        "</tool_call>",
    );
    let (txt2, calls2, trunc2) = run_1byte_stream(two_fns, schemas);
    assert!(!trunc2);
    assert!(txt2.is_empty());
    assert_eq!(calls2.len(), 2);
    assert_eq!(
        serde_json::from_str::<Value>(&calls2[0].1).expect("c0"),
        json!({ "a": "左</parameter>右", "b": "1</parameter>2" })
    );
    assert_eq!(
        serde_json::from_str::<Value>(&calls2[1].1).expect("c1"),
        json!({ "a": "x\n</parameter>", "b": "</parameter>" })
    );
}

#[test]
fn rsi_0047_three_api_sse_drivers_exact_1byte_delivery() {
    let target = "left</parameter>right";
    let tools = single_key_tool(json!({ "type": "string", "enum": [target] }), true);
    let schemas = ToolParamSchemaIndex::from_raw_tools(Some(&tools));
    let raw = wrap_qwen4_xml("Lookup", &[("key", target)]);
    let chunks = split_1byte_utf8(&raw);
    let total = chunks.len();
    let expected = json!({ "key": target });

    // 1. OpenAI Chat SSE
    let mut chat = ChatSseDriver::new(
        "chatcmpl-47".to_string(),
        "qwen4".to_string(),
        1,
        false,
        16,
        OutputStreamParser::with_tool_schemas(
            ParserFamily::Qwen4,
            false,
            false,
            true,
            schemas.clone(),
        ),
    );
    let mut chat_text = String::new();
    let mut chat_args = String::new();
    let mut chat_finish = String::new();
    for (idx, ch) in chunks.iter().enumerate() {
        let fr = (idx + 1 == total).then_some(FinishReason::Stop);
        for payload in chat.push_token(ch, fr, 16, idx + 1) {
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
    assert_eq!(serde_json::from_str::<Value>(&chat_args).unwrap(), expected);

    // 2. Anthropic Messages SSE
    let mut anth = AnthropicStreamDriver::new(
        "msg_47".to_string(),
        "qwen4".to_string(),
        16,
        OutputStreamParser::with_tool_schemas(
            ParserFamily::Qwen4,
            false,
            false,
            true,
            schemas.clone(),
        ),
    );
    let mut anth_evs = anth.ensure_started();
    for (idx, ch) in chunks.iter().enumerate() {
        let fr = (idx + 1 == total).then_some(FinishReason::Stop);
        anth_evs.extend(anth.push_token(ch, fr, 16, idx + 1));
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
    assert_eq!(serde_json::from_str::<Value>(&anth_args).unwrap(), expected);

    // 3. OpenAI Responses SSE
    let mut resp = ResponsesStreamDriver::new(
        "resp_47".to_string(),
        "qwen4".to_string(),
        1,
        16,
        OutputStreamParser::with_tool_schemas(ParserFamily::Qwen4, false, false, true, schemas),
    );
    let mut resp_evs = resp.ensure_started();
    for (idx, ch) in chunks.iter().enumerate() {
        let fr = (idx + 1 == total).then_some(FinishReason::Stop);
        resp_evs.extend(resp.push_token(ch, fr, 16, idx + 1));
    }
    let last: Value = serde_json::from_str(&resp_evs.last().expect("done").1).expect("last");
    assert_eq!(last["response"]["status"], "completed");
    assert_eq!(last["response"]["output_text"], "");
    let fc = &last["response"]["output"][0];
    assert_eq!(fc["type"], "function_call");
    assert_eq!(fc["name"], "Lookup");
    assert_eq!(
        serde_json::from_str::<Value>(fc["arguments"].as_str().expect("args")).unwrap(),
        expected
    );
}

#[test]
fn rsi_0047_strict_schema_rejects_truncated_value_and_grammar_roundtrips_or_fails_closed() {
    // 1. Defense-in-depth: strict tool schema rejects corrupted/truncated arguments instead of
    //    silently emitting `{"key":"left"}` for `enum: ["left</parameter>right"]`.
    let tools = single_key_tool(
        json!({ "type": "string", "enum": ["left</parameter>right"] }),
        true,
    );
    let schemas = ToolParamSchemaIndex::from_raw_tools(Some(&tools));
    let corrupted = wrap_qwen4_xml("Lookup", &[("key", "left")]);
    let parsed_bad = parse_complete_with_finish_and_tools(
        ParserFamily::Qwen4,
        &corrupted,
        false,
        false,
        true,
        FinishReason::Stop,
        schemas,
    );
    assert!(
        parsed_bad.tool_calls.is_empty(),
        "strict schema must refuse emitting truncated value"
    );

    // 2. Grammar compilation accepts lossless XML literals (enum & pattern) and round-trips them.
    let q4_opts = ToolGrammarOptions {
        family: ParserFamily::Qwen4,
        parallel_tool_calls: false,
        allow_optional_think: false,
    };
    for lit in [
        "left</parameter>right",
        "left\n</parameter>\nright",
        "左</parameter>右",
        "</parameter>",
        "left</tool_call>right",
        "left</function>right",
    ] {
        let t = single_key_tool(json!({ "type": "string", "enum": [lit] }), true);
        let c = compile_tool_grammar(Some(&t), &ToolChoice::Named("Lookup".to_string()), q4_opts)
            .expect("lossless literal must compile")
            .expect("constraint");
        let wire = wrap_qwen4_xml("Lookup", &[("key", lit)]);
        assert!(
            c.validate(&wire).is_ok(),
            "grammar must validate wire XML for {lit:?}"
        );
    }

    let pat_tools = single_key_tool(
        json!({ "type": "string", "pattern": "^left</parameter>right$" }),
        true,
    );
    let pat_c = compile_tool_grammar(
        Some(&pat_tools),
        &ToolChoice::Named("Lookup".to_string()),
        q4_opts,
    )
    .expect("lossless pattern must compile")
    .expect("constraint");
    assert!(
        pat_c
            .validate(&wrap_qwen4_xml(
                "Lookup",
                &[("key", "left</parameter>right")]
            ))
            .is_ok()
    );

    // 3. Truly ambiguous XML frame-closing sequences fail closed at grammar compile time.
    for unrepresentable in [
        json!({ "type": "string", "enum": ["left</parameter>\n</function>\n</tool_call>right"] }),
        json!({ "type": "string", "enum": ["left</parameter>\n<parameter=key>right"] }),
        json!({ "type": "string", "enum": ["left</parameter>\n</function>"] }),
        json!({ "type": "string", "pattern": "^left</parameter>\n<parameter=key>right$" }),
    ] {
        let t = single_key_tool(unrepresentable.clone(), true);
        assert!(
            compile_tool_grammar(Some(&t), &ToolChoice::Named("Lookup".to_string()), q4_opts)
                .is_err(),
            "unrepresentable XML frame injection must fail closed: {unrepresentable}"
        );
    }

    // 4. SingleToolStopMask must not force EOS on embedded `</parameter>` + `</tool_call>`.
    let vocab = Arc::new(vec![
        "<tool_call>".to_string(),
        "</tool_call>".to_string(),
        "<|im_end|>".to_string(),
    ]);
    let mask = SingleToolStopMask::new(ParserFamily::Qwen4, vec![2], vocab, false);
    let mid = "<tool_call>\n<function=Lookup>\n<parameter=key>\nleft</parameter>right</tool_call>";
    assert!(
        !mask.has_closed_tool_call(mid),
        "embedded </parameter> + </tool_call> inside open parameter must not close frame"
    );
    assert!(mask.allowed_token_bitmask(mid, 3).is_none());
    let done = format!("{mid}\n</parameter>\n</function>\n</tool_call>");
    assert!(mask.has_closed_tool_call(&done));
    assert!(mask.allowed_token_bitmask(&done, 3).is_some());
}
