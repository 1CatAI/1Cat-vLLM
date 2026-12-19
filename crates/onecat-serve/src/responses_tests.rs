// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Unit tests for OpenAI Responses API input coalescing, reasoning items & incomplete responses.

use super::*;
use crate::parsers::{ParserFamily, parse_complete, parse_complete_with_finish_and_tools};

#[test]
fn test_responses_input_items_and_non_streaming_serialization() {
    let req: ResponsesRequest = serde_json::from_value(json!({
        "model": "qwen4",
        "instructions": "Be helpful.",
        "input": [
            { "role": "user", "content": "Check weather" },
            { "type": "function_call", "call_id": "call_1", "name": "weather", "arguments": "{\"city\":\"NYC\"}" },
            { "type": "function_call_output", "call_id": "call_1", "output": "Sunny 20C" }
        ],
        "tools": [
            { "type": "function", "name": "weather", "parameters": { "type": "object" } }
        ]
    }))
    .unwrap();

    let msgs = responses_input_to_messages(req.instructions.as_deref(), req.input);
    assert_eq!(msgs.len(), 4);
    assert_eq!(msgs[0].role, "system");
    assert_eq!(
        msgs[2].tool_calls.as_ref().unwrap()[0].function.name,
        "weather"
    );
    assert_eq!(msgs[3].role, "tool");
    assert_eq!(msgs[3].tool_call_id.as_deref(), Some("call_1"));
    assert_eq!(msgs[3].name.as_deref(), Some("weather"));

    let norm = normalize_responses_tools(req.tools.as_deref().unwrap());
    assert_eq!(norm[0]["function"]["name"], "weather");

    let parsed = parse_complete(
        ParserFamily::Qwen,
        "<think>easy</think>\n\nIt is sunny in NYC.",
        false,
        true,
        true,
    );
    let resp = build_responses_body(
        "resp_1".to_string(),
        "qwen4".to_string(),
        1_700_000_000,
        FinishReason::Stop,
        parsed,
        20,
        10,
    );
    let v = serde_json::to_value(&resp).unwrap();
    assert_eq!(v["object"], "response");
    assert_eq!(v["status"], "completed");
    assert!(v.get("incomplete_details").is_none());
    assert_eq!(v["output_text"], "It is sunny in NYC.");
    assert_eq!(v["output"].as_array().unwrap().len(), 2);
}

#[test]
fn test_responses_reasoning_coalescing_and_incomplete_length_details() {
    let req: ResponsesRequest = serde_json::from_value(json!({
        "model": "qwen4",
        "input": [
            { "role": "user", "content": "Check NYC and Tokyo" },
            {
                "type": "reasoning",
                "summary": [{ "type": "summary_text", "text": "Need both cities." }],
                "content": [{ "type": "reasoning_text", "text": "Look up NYC and Tokyo." }]
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [{ "type": "output_text", "text": "Checking now." }]
            },
            { "type": "function_call", "call_id": "c1", "name": "weather", "arguments": "{\"city\":\"NYC\"}" },
            { "type": "function_call", "call_id": "c2", "name": "weather", "arguments": "{\"city\":\"Tokyo\"}" },
            { "type": "function_call_output", "call_id": "c1", "output": "20C" },
            { "type": "function_call_output", "call_id": "c2", "output": "22C" }
        ]
    }))
    .unwrap();

    let msgs = responses_input_to_messages(None, req.input);
    // Consecutive reasoning + assistant message + two function_calls coalesce into ONE assistant turn.
    assert_eq!(msgs.len(), 4);
    assert_eq!(msgs[0].role, "user");
    assert_eq!(msgs[1].role, "assistant");
    assert_eq!(
        msgs[1].reasoning_content.as_deref(),
        Some("Look up NYC and Tokyo.")
    );
    assert_eq!(msgs[1].content, "Checking now.");
    let tcs = msgs[1].tool_calls.as_ref().unwrap();
    assert_eq!(tcs.len(), 2);
    assert_eq!(tcs[0].id, "c1");
    assert_eq!(tcs[1].id, "c2");
    assert_eq!(msgs[2].role, "tool");
    assert_eq!(msgs[3].role, "tool");

    // Non-streaming FinishReason::Length sets status="incomplete" + incomplete_details.
    let parsed = parse_complete(ParserFamily::Qwen, "cut off", false, false, false);
    let resp = build_responses_body(
        "resp_len".to_string(),
        "qwen4".to_string(),
        1_700_000_000,
        FinishReason::Length,
        parsed,
        10,
        5,
    );
    let v = serde_json::to_value(&resp).unwrap();
    assert_eq!(v["status"], "incomplete");
    assert_eq!(v["incomplete_details"]["reason"], "max_output_tokens");
}

#[test]
fn test_responses_tool_choice_parallel_false_and_1byte_streaming() {
    let req: ResponsesRequest = serde_json::from_value(json!({
        "model": "qwen4",
        "input": "Check weather",
        "tools": [{
            "type": "function",
            "name": "weather",
            "parameters": {
                "type": "object",
                "properties": { "city": { "type": "string" } },
                "required": ["city"],
                "additionalProperties": false
            }
        }],
        "tool_choice": { "type": "function", "name": "weather" },
        "parallel_tool_calls": false
    }))
    .unwrap();

    assert_eq!(req.parallel_tool_calls, Some(false));
    let choice = parse_openai_tool_choice(req.tool_choice.as_ref()).unwrap();
    assert_eq!(choice, ToolChoice::Named("weather".to_string()));
    let norm = normalize_responses_tools(req.tools.as_deref().unwrap());
    let c = compile_tool_grammar(
        Some(&norm),
        &choice,
        ToolGrammarOptions {
            family: ParserFamily::Qwen,
            parallel_tool_calls: false,
            allow_optional_think: false,
        },
    )
    .unwrap()
    .unwrap();
    let call = concat!(
        "<tool_call>\n",
        "{\"name\": \"weather\", \"arguments\": {\"city\":\"NYC\"}}\n",
        "</tool_call>",
    );
    assert!(c.validate(call).is_ok());
    assert!(c.validate(&format!("{call}\n{call}")).is_err());

    // 1-char split through ResponsesStreamDriver with <think> + tool call.
    let full = format!("<think>ok</think>\n\n{call}");
    let mut driver = ResponsesStreamDriver::new(
        "resp_1b".to_string(),
        "qwen4".to_string(),
        1_700_000_000,
        10,
        OutputStreamParser::new(ParserFamily::Qwen, false, true, true),
    );
    let mut events = driver.ensure_started();
    let chars: Vec<char> = full.chars().collect();
    for (i, ch) in chars.iter().enumerate() {
        let fr = (i + 1 == chars.len()).then_some(FinishReason::Stop);
        events.extend(driver.push_token(&ch.to_string(), fr, 10, i + 1));
    }
    let done: Value = serde_json::from_str(&events.last().unwrap().1).unwrap();
    let items = done["response"]["output"].as_array().unwrap();
    assert_eq!(items.len(), 2);
    assert_eq!(items[0]["type"], "reasoning");
    assert_eq!(items[1]["type"], "function_call");
    assert_eq!(items[1]["name"], "weather");
}

#[test]
fn test_rsi0015_incomplete_message_status_sync_and_sse_on_budget_and_timeout() {
    // 1. Non-streaming FinishReason::Length marks truncated message incomplete (RSI-0015).
    let truncated_json = parse_complete(
        ParserFamily::Qwen,
        r#"{"ticket":"NIMBUS"#,
        false,
        false,
        false,
    );
    let sync_body = build_responses_body(
        "resp_len_msg".to_string(),
        "qwen25".to_string(),
        1_700_000_010,
        FinishReason::Length,
        truncated_json,
        32,
        6,
    );
    let sync_val = serde_json::to_value(&sync_body).unwrap();
    assert_eq!(sync_val["status"], "incomplete");
    assert_eq!(
        sync_val["incomplete_details"]["reason"],
        "max_output_tokens"
    );
    assert_eq!(sync_val["output"][0]["type"], "message");
    assert_eq!(sync_val["output"][0]["status"], "incomplete");

    // 2. Non-streaming reasoning (completed) + truncated message (incomplete).
    let with_think = parse_complete(
        ParserFamily::Qwen,
        "<think>plan</think>\n{\"ticket\":\"NIMBUS",
        false,
        true,
        false,
    );
    let think_body = build_responses_body(
        "resp_len_think".to_string(),
        "qwen25".to_string(),
        1_700_000_011,
        FinishReason::Length,
        with_think,
        32,
        10,
    );
    let think_val = serde_json::to_value(&think_body).unwrap();
    assert_eq!(think_val["output"][0]["type"], "reasoning");
    assert_eq!(think_val["output"][0]["status"], "completed");
    assert_eq!(think_val["output"][1]["type"], "message");
    assert_eq!(think_val["output"][1]["status"], "incomplete");

    // 3. Non-streaming reasoning-only truncation marks reasoning incomplete.
    let think_only = parse_complete(
        ParserFamily::Qwen,
        "<think>still thinking",
        false,
        true,
        false,
    );
    let think_only_body = build_responses_body(
        "resp_len_think_only".to_string(),
        "qwen25".to_string(),
        1_700_000_012,
        FinishReason::Length,
        think_only,
        32,
        6,
    );
    let think_only_val = serde_json::to_value(&think_only_body).unwrap();
    assert_eq!(think_only_val["output"][0]["type"], "reasoning");
    assert_eq!(think_only_val["output"][0]["status"], "incomplete");

    // 4. Non-streaming completed tool call preserved as completed even on Length.
    let done_tool = parse_complete_with_finish_and_tools(
        ParserFamily::Qwen,
        "<tool_call>{\"name\":\"ping\",\"arguments\":{}}</tool_call><tool_call>{\"name\":\"cut",
        false,
        false,
        true,
        FinishReason::Length,
        None,
    );
    let tool_body = build_responses_body(
        "resp_len_tool".to_string(),
        "qwen25".to_string(),
        1_700_000_013,
        FinishReason::Length,
        done_tool,
        32,
        16,
    );
    let tool_val = serde_json::to_value(&tool_body).unwrap();
    assert_eq!(tool_val["status"], "incomplete");
    assert_eq!(tool_val["output"][0]["type"], "function_call");
    assert_eq!(tool_val["output"][0]["status"], "completed");

    // 5. SSE FinishReason::Length: output_item.done AND response.incomplete both mark active
    //    message incomplete while keeping earlier completed reasoning as completed.
    let mut len_driver = ResponsesStreamDriver::new(
        "resp_sse_len".to_string(),
        "qwen25".to_string(),
        1_700_000_014,
        32,
        OutputStreamParser::new(ParserFamily::Qwen, false, true, false),
    );
    let mut len_evs = len_driver.ensure_started();
    len_evs.extend(len_driver.push_token("<think>ok</think>\n", None, 32, 3));
    len_evs.extend(len_driver.push_token(
        r#"{"ticket":"NIMBUS"#,
        Some(FinishReason::Length),
        32,
        6,
    ));
    let item_dones: Vec<Value> = len_evs
        .iter()
        .filter(|(k, _)| *k == "response.output_item.done")
        .map(|(_, d)| serde_json::from_str::<Value>(d).unwrap())
        .collect();
    assert_eq!(item_dones.len(), 2);
    assert_eq!(item_dones[0]["item"]["type"], "reasoning");
    assert_eq!(item_dones[0]["item"]["status"], "completed");
    assert_eq!(item_dones[1]["item"]["type"], "message");
    assert_eq!(item_dones[1]["item"]["status"], "incomplete");
    let final_inc: Value = serde_json::from_str(&len_evs.last().unwrap().1).unwrap();
    assert_eq!(final_inc["type"], "response.incomplete");
    assert_eq!(final_inc["response"]["status"], "incomplete");
    assert_eq!(
        final_inc["response"]["incomplete_details"]["reason"],
        "max_output_tokens"
    );
    assert_eq!(final_inc["response"]["output"][0]["status"], "completed");
    assert_eq!(final_inc["response"]["output"][1]["status"], "incomplete");

    // 6. SSE timeout_error: interrupted active message is incomplete in BOTH output_item.done
    //    and final response.failed output while outer status/error stay failed/timeout_error.
    let mut to_driver = ResponsesStreamDriver::new(
        "resp_sse_timeout".to_string(),
        "qwen25".to_string(),
        1_700_000_015,
        24,
        OutputStreamParser::new(ParserFamily::Qwen, false, true, false),
    );
    let mut to_evs = to_driver.ensure_started();
    to_evs.extend(to_driver.push_token("<think>plan</think>\n1, 2, 3, ", None, 24, 8));
    to_evs.extend(to_driver.finish_error("timeout_error", "request exceeded configured timeout"));
    let to_dones: Vec<Value> = to_evs
        .iter()
        .filter(|(k, _)| *k == "response.output_item.done")
        .map(|(_, d)| serde_json::from_str::<Value>(d).unwrap())
        .collect();
    assert_eq!(to_dones.len(), 2);
    assert_eq!(to_dones[0]["item"]["type"], "reasoning");
    assert_eq!(to_dones[0]["item"]["status"], "completed");
    assert_eq!(to_dones[1]["item"]["type"], "message");
    assert_eq!(to_dones[1]["item"]["status"], "incomplete");
    let failed: Value = serde_json::from_str(&to_evs.last().unwrap().1).unwrap();
    assert_eq!(failed["type"], "response.failed");
    assert_eq!(failed["response"]["status"], "failed");
    assert_eq!(failed["response"]["error"]["code"], "timeout_error");
    assert_eq!(failed["response"]["output"][0]["status"], "completed");
    assert_eq!(failed["response"]["output"][1]["status"], "incomplete");
}

#[test]
fn test_rsi0023_previous_response_id_continuation_isolation_and_bounds() {
    use std::time::{Duration, Instant};

    use axum::http::{HeaderMap, HeaderValue};

    use crate::chat_template::TemplateMessage;
    use crate::responses::responses_store::{
        ResponseStoreCommit, ResponsesStore, assistant_message_from_parsed, derive_response_scope,
        resolve_responses_conversation,
    };

    let store = ResponsesStore::new(2, 4096, 2048, Duration::from_secs(60));
    let mut hdr_a = HeaderMap::new();
    hdr_a.insert("authorization", HeaderValue::from_static("Bearer tenant-a"));
    let mut hdr_b = HeaderMap::new();
    hdr_b.insert("authorization", HeaderValue::from_static("Bearer tenant-b"));

    let scope_a = derive_response_scope(1, 100, "rsi-qwen", &hdr_a, Some("alice"));
    let scope_a_bob = derive_response_scope(1, 100, "rsi-qwen", &hdr_a, Some("bob"));
    let scope_b = derive_response_scope(1, 100, "rsi-qwen", &hdr_b, Some("alice"));
    let scope_srv2 = derive_response_scope(2, 100, "rsi-qwen", &hdr_a, Some("alice"));
    assert_ne!(scope_a, scope_a_bob);
    assert_ne!(scope_a, scope_b);
    assert_ne!(scope_a, scope_srv2);

    // Turn 1 with instructions + store=true.
    let turn1 = resolve_responses_conversation(
        &store,
        &scope_a,
        None,
        Some("Turn 1 system prompt"),
        ResponseInput::Text("Remember MEADOW628319 and reply OK.".to_string()),
        true,
    )
    .unwrap();
    assert_eq!(turn1.previous_response_id, None);
    assert_eq!(turn1.prompt_messages.len(), 2);
    assert_eq!(turn1.prompt_messages[0].role, "system");
    // Per-request instructions are NOT persisted into storable_turns.
    assert_eq!(turn1.storable_turns.len(), 1);
    let parsed_t1 = parse_complete(ParserFamily::Qwen, "OK", false, false, false);
    ResponseStoreCommit::new(scope_a.clone(), "resp_t1".to_string(), turn1.storable_turns)
        .commit_into(&store, assistant_message_from_parsed(&parsed_t1))
        .unwrap();

    // Turn 2 with valid previous_response_id reconstructs exact [user, assistant, user] history.
    let turn2 = resolve_responses_conversation(
        &store,
        &scope_a,
        Some("resp_t1"),
        None,
        ResponseInput::Text("What is the label?".to_string()),
        true,
    )
    .unwrap();
    assert_eq!(turn2.previous_response_id.as_deref(), Some("resp_t1"));
    assert_eq!(turn2.prompt_messages.len(), 3);
    assert_eq!(turn2.prompt_messages[0].role, "user");
    assert!(turn2.prompt_messages[0].content.contains("MEADOW628319"));
    assert_eq!(turn2.prompt_messages[1].role, "assistant");
    assert_eq!(turn2.prompt_messages[1].content, "OK");
    assert_eq!(turn2.prompt_messages[2].role, "user");
    assert_eq!(turn2.prompt_messages[2].content, "What is the label?");

    // Streaming driver commits Turn 2 assistant message cleanly and echoes previous_response_id.
    let mut sse = ResponsesStreamDriver::new(
        "resp_t2".to_string(),
        "rsi-qwen".to_string(),
        1_700_000_020,
        40,
        OutputStreamParser::new(ParserFamily::Qwen, false, false, false),
    )
    .with_previous_response_id(turn2.previous_response_id.clone());
    let evs = sse.push_token("MEADOW628319", Some(FinishReason::Stop), 40, 4);
    let done: Value = serde_json::from_str(&evs.last().unwrap().1).unwrap();
    assert_eq!(done["response"]["previous_response_id"], "resp_t1");
    ResponseStoreCommit::new(scope_a.clone(), "resp_t2".to_string(), turn2.storable_turns)
        .commit_into(&store, sse.to_assistant_message())
        .unwrap();

    // Turn 3 chains off streaming Turn 2 and preserves full 2-turn context.
    let turn3 = resolve_responses_conversation(
        &store,
        &scope_a,
        Some("resp_t2"),
        None,
        ResponseInput::Text("Confirm.".to_string()),
        false,
    )
    .unwrap();
    assert_eq!(turn3.prompt_messages.len(), 5);
    assert_eq!(turn3.prompt_messages[3].content, "MEADOW628319");
    assert!(turn3.storable_turns.is_empty());

    // Invalid, empty, and cross-tenant/cross-user previous_response_id all fail closed.
    assert!(
        resolve_responses_conversation(
            &store,
            &scope_a,
            Some("resp_nosuch_rsi_12345678"),
            None,
            ResponseInput::Text("hi".to_string()),
            false,
        )
        .is_err()
    );
    assert!(
        resolve_responses_conversation(
            &store,
            &scope_a,
            Some("   "),
            None,
            ResponseInput::Text("hi".to_string()),
            false,
        )
        .is_err()
    );
    assert!(store.get(&scope_a_bob, "resp_t1").is_none());
    assert!(store.get(&scope_b, "resp_t1").is_none());
    assert!(store.get(&scope_srv2, "resp_t1").is_none());

    // Tool call in Turn 1 seeds tool name for function_call_output in Turn 2.
    let tool_store = ResponsesStore::new(4, 8192, 4096, Duration::from_secs(60));
    let t_tool1 = resolve_responses_conversation(
        &tool_store,
        &scope_a,
        None,
        None,
        ResponseInput::Text("Lookup Paris".to_string()),
        true,
    )
    .unwrap();
    let parsed_tc = parse_complete(
        ParserFamily::Qwen,
        r#"<tool_call>{"name":"Lookup","arguments":{"city":"Paris"}}</tool_call>"#,
        false,
        false,
        true,
    );
    let call_id = parsed_tc.tool_calls[0].id.clone();
    ResponseStoreCommit::new(
        scope_a.clone(),
        "resp_tc1".to_string(),
        t_tool1.storable_turns,
    )
    .commit_into(&tool_store, assistant_message_from_parsed(&parsed_tc))
    .unwrap();
    let t_tool2 = resolve_responses_conversation(
        &tool_store,
        &scope_a,
        Some("resp_tc1"),
        None,
        ResponseInput::Items(vec![json!({
            "type": "function_call_output",
            "call_id": call_id,
            "output": "VIOLET"
        })]),
        true,
    )
    .unwrap();
    assert_eq!(t_tool2.prompt_messages.len(), 3);
    assert_eq!(t_tool2.prompt_messages[2].role, "tool");
    assert_eq!(t_tool2.prompt_messages[2].name.as_deref(), Some("Lookup"));

    // LRU cap evicts oldest entry, oversized entry is skipped, and TTL expires old entries.
    let now = Instant::now();
    assert!(store.insert_at(
        scope_a.clone(),
        "resp_t3".to_string(),
        vec![TemplateMessage::simple("user", "third")],
        now,
    ));
    assert_eq!(store.len(), 2);
    assert!(!store.insert_at(
        scope_a.clone(),
        "resp_huge".to_string(),
        vec![TemplateMessage::simple("user", "x".repeat(3000))],
        now,
    ));
    assert!(
        store
            .get_at(&scope_a, "resp_t3", now + Duration::from_secs(61))
            .is_none()
    );

    // ResponsesRequest deserializes previous_response_id, store, and user.
    let req: ResponsesRequest = serde_json::from_value(json!({
        "model": "qwen25",
        "input": "Follow up",
        "previous_response_id": "resp_abc",
        "store": false,
        "user": "alice"
    }))
    .unwrap();
    assert_eq!(req.previous_response_id.as_deref(), Some("resp_abc"));
    assert_eq!(req.store, Some(false));
    assert_eq!(req.user.as_deref(), Some("alice"));
}

#[test]
fn test_rsi0026_responses_rejects_malformed_text_blocks_and_preserves_valid() {
    let bad_inputs = [
        json!([{"role": "user", "content": [{"type": "input_text", "text": "SUN"}, {"type": "input_text"}]}]),
        json!([{"role": "user", "content": [{"type": "input_text", "text": "SUN"}, {"type": "input_text", "text": null}]}]),
        json!([{"role": "user", "content": [{"type": "input_text", "text": "SUN"}, {"type": "input_text", "text": 42}]}]),
        json!([{"role": "user", "content": [{"type": "input_text", "text": "SUN"}, {"type": "input_text", "text": {"v": "FROST"}}]}]),
        json!([{"role": "user", "content": [{"type": "input_text", "text": "SUN"}, {"type": "input_text", "text": ["FROST"]}]}]),
        json!([{"role": "assistant", "content": [{"type": "output_text", "text": ["bad"]}]}]),
        json!([{"type": "function_call_output", "call_id": "c1", "output": [{"type": "text"}]}]),
    ];
    for bad in bad_inputs {
        let req: ResponsesRequest = serde_json::from_value(json!({
            "model": "qwen25",
            "stream": true,
            "input": bad
        }))
        .unwrap();
        assert!(try_responses_input_to_messages(None, req.input).is_err());
    }

    // Valid empty string, plain string, multi-block, and tool call without text succeed.
    let ok_req: ResponsesRequest = serde_json::from_value(json!({
        "model": "qwen25",
        "input": [
            {"role": "user", "content": [{"type": "input_text", "text": ""}, {"type": "input_text", "text": "FROST"}]},
            {"type": "function_call", "call_id": "c1", "name": "Lookup", "arguments": "{\"city\":\"Paris\"}"},
            {"type": "function_call_output", "call_id": "c1", "output": ""}
        ]
    }))
    .unwrap();
    let msgs = try_responses_input_to_messages(None, ok_req.input).unwrap();
    assert_eq!(msgs.len(), 3);
    assert_eq!(msgs[0].content, "FROST");
    assert_eq!(msgs[1].tool_calls.as_ref().unwrap().len(), 1);
    assert_eq!(msgs[2].content, "");
}

#[tokio::test]
async fn test_rsi0011_responses_nonstream_eof_503_stop_ok_and_client_cancel() {
    use axum::body::to_bytes;
    use futures::FutureExt;
    use onecat_engine::{CancellationToken, TokenOutput};
    use tokio::sync::mpsc;

    use crate::metrics::ServeMetrics;

    let make_tok = |text: &str, fr: Option<FinishReason>, ct: usize| TokenOutput {
        token_id: 1,
        text_delta: text.to_string(),
        finish_reason: fr,
        prompt_tokens: 10,
        cached_tokens: 0,
        completion_tokens: ct,
        logprob_info: None,
        matched_stop: None,
        telemetry: None,
    };
    let span = ActiveRequestSpan::disabled();
    let timeout = (Duration::from_secs(5), 5);

    // 1. 0-token EOF and partial-token EOF both return HTTP 503 stream_eof (never stored/200).
    for (label, toks) in [
        ("zero_tok_eof", Vec::new()),
        ("partial_eof", vec![make_tok("Q", None, 1)]),
    ] {
        let metrics = Arc::new(ServeMetrics::new());
        let (tx, rx) = mpsc::unbounded_channel();
        for t in toks {
            tx.send(t).unwrap();
        }
        drop(tx);
        let guard = metrics.start_request(EndpointKind::Responses);
        let h = GenerationHandle::from_channel(1, rx, CancellationToken::new());
        let res = collect_responses_nonstream(h, guard, &span, 10, Instant::now(), timeout).await;
        let Err(resp) = res else {
            panic!("{label}: expected 503 stream_eof");
        };
        let resp = *resp;
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE, "{label}");
        let body = to_bytes(resp.into_body(), 4096).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error"]["type"], "stream_eof", "{label}");
        assert_eq!(v["error"]["code"], 503, "{label}");
        assert_eq!(metrics.requests_ok(), 0);
        assert_eq!(metrics.requests_err(), 1);
        assert_eq!(metrics.active_requests(), 0);
    }

    // 2. Normal Stop completes with Ok and FinishReason::Stop.
    let ok_metrics = Arc::new(ServeMetrics::new());
    let (tx, rx) = mpsc::unbounded_channel();
    tx.send(make_tok("QZ1F1R", Some(FinishReason::Stop), 2))
        .unwrap();
    drop(tx);
    let guard = ok_metrics.start_request(EndpointKind::Responses);
    let h = GenerationHandle::from_channel(2, rx, CancellationToken::new());
    let res = collect_responses_nonstream(h, guard, &span, 10, Instant::now(), timeout).await;
    let Ok((guard, out)) = res else {
        panic!("expected normal Stop to succeed");
    };
    assert_eq!(out.full_text, "QZ1F1R");
    assert_eq!(out.finish, FinishReason::Stop);
    guard.finish_ok();
    assert_eq!(ok_metrics.requests_ok(), 1);
    assert_eq!(ok_metrics.requests_err(), 0);

    // 3. Client active cancel drops non-streaming future mid-stream -> cancels token & errors.
    let cancel_metrics = Arc::new(ServeMetrics::new());
    let cancel = CancellationToken::new();
    let (tx, rx) = mpsc::unbounded_channel();
    tx.send(make_tok("Q", None, 1)).unwrap();
    let guard = cancel_metrics.start_request(EndpointKind::Responses);
    let mut fut = Box::pin(collect_responses_nonstream(
        GenerationHandle::from_channel(3, rx, cancel.clone()),
        guard,
        &span,
        10,
        Instant::now(),
        timeout,
    ));
    assert!(fut.as_mut().now_or_never().is_none());
    assert!(!cancel.is_cancelled());
    drop(fut);
    drop(tx);
    assert!(cancel.is_cancelled());
    assert_eq!(cancel_metrics.requests_ok(), 0);
    assert_eq!(cancel_metrics.requests_err(), 1);
    assert_eq!(cancel_metrics.active_requests(), 0);
}

#[test]
fn test_responses_mistral5_implicit_close_reasoning_fallback() {
    // Implicit-close fallback activates for Mistral 5 when `[/THINK]` appears without `[THINK]`.
    assert!(resolve_responses_implicit_thinking(
        ParserFamily::Mistral5,
        false,
        true,
        "step 1: compute[/THINK]\nFinal answer: 42"
    ));
    assert!(!resolve_responses_implicit_thinking(
        ParserFamily::Mistral5,
        false,
        true,
        "[THINK]step 1[/THINK]\nFinal answer: 42"
    ));
    assert!(!resolve_responses_implicit_thinking(
        ParserFamily::Mistral5,
        false,
        false,
        "step 1[/THINK]\nFinal answer: 42"
    ));
    // Verify end-to-end non-streaming Responses parsing separates reasoning and content.
    let full_text = "step 1: compute[/THINK]\nFinal answer: 42";
    let eff = resolve_responses_implicit_thinking(ParserFamily::Mistral5, false, true, full_text);
    let mut parser =
        OutputStreamParser::with_tool_schemas(ParserFamily::Mistral5, eff, true, true, None);
    let mut events = parser.push(full_text);
    events.extend(parser.finish_with_stop(FinishReason::Stop, None));
    let parsed = collect_parsed_events(ParserFamily::Mistral5, events);
    assert_eq!(parsed.reasoning.as_deref(), Some("step 1: compute"));
    assert_eq!(parsed.content, "Final answer: 42");
    let body = build_responses_body(
        "resp_m5".to_string(),
        "mistral5".to_string(),
        1_700_000_000,
        FinishReason::Stop,
        parsed,
        16,
        12,
    );
    let v = serde_json::to_value(&body).unwrap();
    assert_eq!(v["output_text"], "Final answer: 42");
    assert_eq!(v["output"][0]["type"], "reasoning");
    assert_eq!(v["output"][0]["content"][0]["text"], "step 1: compute");
}
