// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Unit tests for OpenAI Responses API SSE driver.

use super::*;
use crate::parsers::ParserFamily;

#[test]
fn opening_events_include_the_same_response_metadata() {
    let parser = OutputStreamParser::new(ParserFamily::Qwen, false, false, false);
    let mut driver = ResponsesStreamDriver::new(
        "resp_start".into(),
        "served-model".into(),
        1_700_000_000,
        10,
        parser,
    );
    let events = driver.ensure_started();
    assert_eq!(events.len(), 2);
    let kinds = ["response.created", "response.in_progress"];
    for (seq, kind) in kinds.iter().enumerate() {
        let (name, data) = &events[seq];
        let event: Value = serde_json::from_str(data).unwrap();
        assert_eq!(name, kind);
        assert_eq!(event["type"], *kind);
        assert_eq!(event["sequence_number"], seq);
        let response = &event["response"];
        assert_eq!(response["id"], "resp_start");
        assert_eq!(response["created_at"], 1_700_000_000);
        assert_eq!(response["model"], "served-model");
        assert_eq!(response["status"], "in_progress");
        assert_eq!(response["output"], json!([]));
    }
    assert!(driver.ensure_started().is_empty());
}

#[test]
fn test_responses_sse_reasoning_text_and_tool_call() {
    let parser = OutputStreamParser::new(ParserFamily::Qwen, false, true, true);
    let mut driver = ResponsesStreamDriver::new(
        "resp_123".to_string(),
        "qwen4".to_string(),
        1_700_000_000,
        10,
        parser,
    );
    let mut events = driver.ensure_started();
    events.extend(driver.push_token("<think>check</think>\n\nHello ", None, 10, 1));
    events.extend(driver.push_token(
        "world!<tool_call>{\"name\":\"ping\",\"arguments\":{\"v\":1}}</tool_call>",
        Some(FinishReason::Stop),
        10,
        2,
    ));

    let names: Vec<&str> = events.iter().map(|(n, _)| *n).collect();
    assert_eq!(names[0], "response.created");
    assert!(names.contains(&"response.reasoning_text.delta"));
    assert!(names.contains(&"response.output_text.delta"));
    assert!(names.contains(&"response.function_call_arguments.delta"));
    assert_eq!(*names.last().unwrap(), "response.completed");

    let completed: Value = serde_json::from_str(&events.last().unwrap().1).unwrap();
    assert_eq!(completed["response"]["output_text"], "Hello world!");
    assert_eq!(completed["response"]["output"].as_array().unwrap().len(), 3);
    assert_eq!(completed["response"]["usage"]["total_tokens"], 12);
    assert_eq!(
        completed["response"]["usage"]["input_tokens_details"]["cached_tokens"],
        0
    );
}

#[test]
fn test_responses_sse_propagates_cached_tokens() {
    let parser = OutputStreamParser::new(ParserFamily::Qwen, false, false, false);
    let mut driver = ResponsesStreamDriver::new(
        "resp_cache".to_string(),
        "qwen4".to_string(),
        1_700_000_002,
        256,
        parser,
    );
    let events = driver.push_token_with_cache("ok", Some(FinishReason::Stop), 256, 224, 1);
    let completed: Value = serde_json::from_str(&events.last().unwrap().1).unwrap();
    assert_eq!(
        completed["response"]["usage"]["input_tokens_details"]["cached_tokens"],
        224
    );
}

#[test]
fn test_responses_sse_eof_emits_failed_not_completed() {
    let parser = OutputStreamParser::new(ParserFamily::Qwen, false, false, false);
    let mut driver = ResponsesStreamDriver::new(
        "resp_eof".to_string(),
        "qwen4".to_string(),
        1_700_000_001,
        8,
        parser,
    );
    let _ = driver.push_token("partial", None, 8, 1);
    let eof = driver.finish_eof();
    assert_eq!(eof.last().unwrap().0, "response.failed");
    assert!(eof.iter().all(|(n, _)| *n != "response.completed"));
    let failed: Value = serde_json::from_str(&eof.last().unwrap().1).unwrap();
    assert_eq!(failed["response"]["status"], "failed");
    assert_eq!(failed["response"]["error"]["code"], "stream_eof");
}

#[test]
fn test_responses_sse_length_emits_response_incomplete_with_details() {
    let parser = OutputStreamParser::new(ParserFamily::Qwen, false, false, false);
    let mut driver = ResponsesStreamDriver::new(
        "resp_len".to_string(),
        "qwen4".to_string(),
        1_700_000_003,
        12,
        parser,
    );
    let events = driver.push_token("truncated", Some(FinishReason::Length), 12, 4);
    assert_eq!(events.last().unwrap().0, "response.incomplete");
    assert!(events.iter().all(|(n, _)| *n != "response.completed"));
    let inc: Value = serde_json::from_str(&events.last().unwrap().1).unwrap();
    assert_eq!(inc["type"], "response.incomplete");
    assert_eq!(inc["response"]["status"], "incomplete");
    assert_eq!(
        inc["response"]["incomplete_details"]["reason"],
        "max_output_tokens"
    );
}

#[test]
fn test_responses_sse_length_drops_unclosed_tool_call() {
    let parser = OutputStreamParser::new(ParserFamily::Qwen4, false, true, true);
    let mut driver = ResponsesStreamDriver::new(
        "resp_len_tc".to_string(),
        "qwen4".to_string(),
        1_700_000_004,
        12,
        parser,
    );
    let mut events = driver.ensure_started();
    events.extend(driver.push_token(
        "<tool_call><function=get_order_details><parameter=order_id>\n#W123",
        Some(FinishReason::Length),
        12,
        4,
    ));
    let inc: Value = serde_json::from_str(&events.last().unwrap().1).unwrap();
    assert_eq!(inc["type"], "response.incomplete");
    assert_eq!(inc["response"]["status"], "incomplete");
    assert_eq!(
        inc["response"]["incomplete_details"]["reason"],
        "max_output_tokens"
    );
    assert!(
        inc["response"]["output"]
            .as_array()
            .unwrap()
            .iter()
            .all(|item| item["status"] != "completed")
    );
}

#[test]
fn test_rsi0014_responses_sse_stop_truncated_tool_call_is_incomplete() {
    let parser = OutputStreamParser::new(ParserFamily::Qwen, false, false, true);
    let mut driver = ResponsesStreamDriver::new(
        "resp_stop_tc".to_string(),
        "qwen".to_string(),
        1_700_000_005,
        12,
        parser,
    );
    let mut events = driver.ensure_started();
    events.extend(driver.push_token_with_stop(
        "<tool_call>{\"name\":\"Lookup\",\"arguments\":{\"key\":\"abc",
        Some(FinishReason::Stop),
        Some("-BREAK-"),
        12,
        0,
        5,
    ));
    let last = events.last().unwrap();
    assert_eq!(last.0, "response.incomplete");
    let inc: Value = serde_json::from_str(&last.1).unwrap();
    assert_eq!(inc["response"]["status"], "incomplete");
    assert_eq!(
        inc["response"]["incomplete_details"]["reason"],
        "stop_sequence"
    );
    assert!(
        inc["response"]["output"]
            .as_array()
            .unwrap()
            .iter()
            .all(|item| item["status"] != "completed")
    );
}

#[test]
fn test_rsi0046_sse_post_gen_store_overflow_emits_failed_and_preserves_parent() {
    use axum::http::HeaderMap;

    use crate::responses::ResponseInput;
    use crate::responses::responses_store::{
        derive_response_scope, resolve_responses_conversation,
    };

    let store = ResponsesStore::new(8, 8192, 1024, Duration::from_secs(60));
    let scope = derive_response_scope(9, 2000, "rsi-q4", &HeaderMap::new(), Some("s1"));

    // 1. Streaming parent within cap: emits response.completed with store=true and is stored.
    let parent_conv = resolve_responses_conversation(
        &store,
        &scope,
        None,
        None,
        ResponseInput::Text("P".repeat(400)),
        true,
    )
    .unwrap();
    let mut parent_drv = ResponsesStreamDriver::new(
        "resp_sse_parent".to_string(),
        "rsi-q4".to_string(),
        1_700_000_100,
        64,
        OutputStreamParser::new(ParserFamily::Qwen4, false, false, false),
    )
    .with_store(true);
    let mut evs = parent_drv.push_delta_only("RUBY79", None, 64, 0, 6);
    let (term, ok) = finalize_responses_stream_turn(
        &mut parent_drv,
        FinishReason::Stop,
        Some(
            ResponseStoreCommit::new(
                scope.clone(),
                "resp_sse_parent".to_string(),
                parent_conv.storable_turns,
            )
            .with_items(parent_conv.storable_items),
        ),
        &store,
    );
    evs.extend(term);
    assert!(ok);
    assert_eq!(evs.last().unwrap().0, "response.completed");
    let comp: Value = serde_json::from_str(&evs.last().unwrap().1).unwrap();
    assert_eq!(comp["response"]["status"], "completed");
    assert_eq!(comp["response"]["store"], true);
    assert!(store.get(&scope, "resp_sse_parent").is_some());

    // 2. Streaming child whose input fits pre-flight (<1024B) but whose generated output pushes
    //    total stored bytes > 1024B -> MUST emit `response.failed` with
    //    `code="response_store_limit_exceeded"` and `store=false`, NEVER `response.completed`,
    //    and leave `resp_sse_parent` intact.
    let child_conv = resolve_responses_conversation(
        &store,
        &scope,
        Some("resp_sse_parent"),
        None,
        ResponseInput::Text("C".repeat(150)),
        true,
    )
    .unwrap();
    assert!(
        store
            .validate_preflight_capacity(&child_conv.storable_turns, &child_conv.storable_items)
            .is_ok()
    );
    let mut child_drv = ResponsesStreamDriver::new(
        "resp_sse_over".to_string(),
        "rsi-q4".to_string(),
        1_700_000_101,
        128,
        OutputStreamParser::new(ParserFamily::Qwen4, false, false, false),
    )
    .with_previous_response_id(Some("resp_sse_parent".to_string()))
    .with_store(true);
    let mut child_evs = child_drv.push_delta_only(&"X".repeat(300), None, 128, 64, 80);
    let (child_term, child_ok) = finalize_responses_stream_turn(
        &mut child_drv,
        FinishReason::Stop,
        Some(
            ResponseStoreCommit::new(
                scope.clone(),
                "resp_sse_over".to_string(),
                child_conv.storable_turns,
            )
            .with_items(child_conv.storable_items),
        ),
        &store,
    );
    child_evs.extend(child_term);
    assert!(!child_ok);
    assert!(child_evs.iter().all(|(k, _)| *k != "response.completed"));
    assert_eq!(child_evs.last().unwrap().0, "response.failed");
    let failed: Value = serde_json::from_str(&child_evs.last().unwrap().1).unwrap();
    assert_eq!(failed["response"]["status"], "failed");
    assert_eq!(failed["response"]["store"], false);
    assert_eq!(
        failed["response"]["error"]["code"],
        "response_store_limit_exceeded"
    );
    assert_eq!(
        failed["response"]["previous_response_id"],
        "resp_sse_parent"
    );
    assert!(store.get(&scope, "resp_sse_over").is_none());
    assert!(store.get(&scope, "resp_sse_parent").is_some());

    // 3. Streaming with store=false above cap completes normally with store=false and saves nothing.
    let mut ns_drv = ResponsesStreamDriver::new(
        "resp_sse_nostore".to_string(),
        "rsi-q4".to_string(),
        1_700_000_102,
        256,
        OutputStreamParser::new(ParserFamily::Qwen4, false, false, false),
    )
    .with_store(false);
    let _ = ns_drv.push_delta_only(&"Y".repeat(1200), None, 256, 0, 200);
    let (ns_term, ns_ok) =
        finalize_responses_stream_turn(&mut ns_drv, FinishReason::Stop, None, &store);
    assert!(ns_ok);
    assert_eq!(ns_term.last().unwrap().0, "response.completed");
    let ns_done: Value = serde_json::from_str(&ns_term.last().unwrap().1).unwrap();
    assert_eq!(ns_done["response"]["store"], false);
    assert!(store.get(&scope, "resp_sse_nostore").is_none());

    // 4. Early client disconnect drops ResponseStoreCommit without finalizing -> never stored.
    let cut_conv = resolve_responses_conversation(
        &store,
        &scope,
        Some("resp_sse_parent"),
        None,
        ResponseInput::Text("Cut early".to_string()),
        true,
    )
    .unwrap();
    let cut_commit = ResponseStoreCommit::new(
        scope.clone(),
        "resp_sse_cut".to_string(),
        cut_conv.storable_turns,
    );
    drop(cut_commit);
    assert!(store.get(&scope, "resp_sse_cut").is_none());
    assert!(store.get(&scope, "resp_sse_parent").is_some());
}

#[tokio::test]
async fn test_rsi0065_capacity_exceeded_surfaces_explicit_errors_never_length_or_200() {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use axum::body::to_bytes;
    use axum::http::StatusCode;
    use onecat_engine::{CancellationToken, GenerationHandle, TokenOutput};
    use tokio::sync::mpsc;

    use crate::anthropic::collect_anthropic_nonstream;
    use crate::anthropic_stream::AnthropicStreamDriver;
    use crate::metrics::{EndpointKind, ServeMetrics};
    use crate::openai_stream::ChatSseDriver;
    use crate::otel::ActiveRequestSpan;
    use crate::responses::collect_responses_nonstream;
    use crate::responses::responses_store::{ResponseStoreCommit, ResponsesStore};

    // 1. Chat SSE & Anthropic SSE emit structured kv_capacity_exceeded errors (never finish_reason="length").
    let mut chat_sse = ChatSseDriver::new(
        "chatcmpl-cap".to_string(),
        "qwen".to_string(),
        1_700_000_200,
        true,
        65_536,
        OutputStreamParser::new(ParserFamily::Qwen, false, false, false),
    );
    let chat_frames = chat_sse.push_token("", Some(FinishReason::CapacityExceeded), 65_536, 0);
    let chat_err: Value = serde_json::from_str(chat_frames.last().unwrap()).unwrap();
    assert_eq!(chat_err["error"]["type"], "kv_capacity_exceeded");

    let mut anth_sse = AnthropicStreamDriver::new(
        "msg_cap".to_string(),
        "qwen".to_string(),
        65_536,
        OutputStreamParser::new(ParserFamily::Qwen, false, false, false),
    );
    let anth_evs = anth_sse.push_token("", Some(FinishReason::CapacityExceeded), 65_536, 0);
    assert_eq!(anth_evs.last().unwrap().0, "error");
    let anth_err: Value = serde_json::from_str(&anth_evs.last().unwrap().1).unwrap();
    assert_eq!(anth_err["error"]["type"], "kv_capacity_exceeded");

    // 2. Responses SSE emits response.failed (store=false) and never persists into ResponsesStore.
    let store = ResponsesStore::new(4, 16_384, 8_192, Duration::from_secs(60));
    let mut resp_sse = ResponsesStreamDriver::new(
        "resp_cap".to_string(),
        "qwen".to_string(),
        1_700_000_201,
        65_536,
        OutputStreamParser::new(ParserFamily::Qwen, false, false, false),
    )
    .with_store(true);
    let commit = ResponseStoreCommit::new("s".to_string(), "resp_cap".to_string(), Vec::new());
    let (resp_evs, ok) = finalize_responses_stream_turn(
        &mut resp_sse,
        FinishReason::CapacityExceeded,
        Some(commit),
        &store,
    );
    assert!(!ok);
    assert_eq!(resp_evs.last().unwrap().0, "response.failed");
    let failed: Value = serde_json::from_str(&resp_evs.last().unwrap().1).unwrap();
    assert_eq!(failed["response"]["error"]["code"], "kv_capacity_exceeded");
    assert_eq!(failed["response"]["store"], false);
    assert!(store.get("s", "resp_cap").is_none());

    // 3. Non-streaming Responses & Anthropic collectors return HTTP 503 kv_capacity_exceeded.
    let cap_tok = || TokenOutput {
        token_id: -1,
        text_delta: String::new(),
        finish_reason: Some(FinishReason::CapacityExceeded),
        prompt_tokens: 65_536,
        cached_tokens: 0,
        completion_tokens: 0,
        logprob_info: None,
        matched_stop: None,
        telemetry: None,
    };
    let span = ActiveRequestSpan::disabled();
    let timeout = (Duration::from_secs(5), 5);
    let m1 = Arc::new(ServeMetrics::new());
    let (tx1, rx1) = mpsc::unbounded_channel();
    tx1.send(cap_tok()).unwrap();
    let err1 = *collect_responses_nonstream(
        GenerationHandle::from_channel(1, rx1, CancellationToken::new()),
        m1.start_request(EndpointKind::Responses),
        &span,
        65_536,
        Instant::now(),
        timeout,
    )
    .await
    .err()
    .expect("CapacityExceeded must fail non-streaming Responses");
    assert_eq!(err1.status(), StatusCode::SERVICE_UNAVAILABLE);
    let b1: Value =
        serde_json::from_slice(&to_bytes(err1.into_body(), 4096).await.unwrap()).unwrap();
    assert_eq!(b1["error"]["type"], "kv_capacity_exceeded");

    let m2 = Arc::new(ServeMetrics::new());
    let (tx2, rx2) = mpsc::unbounded_channel();
    tx2.send(cap_tok()).unwrap();
    let err2 = *collect_anthropic_nonstream(
        GenerationHandle::from_channel(2, rx2, CancellationToken::new()),
        m2.start_request(EndpointKind::AnthropicMessages),
        &span,
        65_536,
        Instant::now(),
        timeout,
    )
    .await
    .err()
    .expect("CapacityExceeded must fail non-streaming Anthropic");
    assert_eq!(err2.status(), StatusCode::SERVICE_UNAVAILABLE);
    let b2: Value =
        serde_json::from_slice(&to_bytes(err2.into_body(), 4096).await.unwrap()).unwrap();
    assert_eq!(b2["error"]["type"], "kv_capacity_exceeded");

    // 4. FinishReason::InternalError (e.g., PD transport failure) must report server_error / HTTP 502,
    //    NEVER kv_capacity_exceeded ("insufficient GPU KV cache capacity").
    let mut chat_int = ChatSseDriver::new(
        "chatcmpl-int".to_string(),
        "qwen".to_string(),
        1_700_000_202,
        true,
        128,
        OutputStreamParser::new(ParserFamily::Qwen, false, false, false),
    );
    let chat_int_frames = chat_int.push_token("", Some(FinishReason::InternalError), 128, 0);
    let chat_int_err: Value = serde_json::from_str(chat_int_frames.last().unwrap()).unwrap();
    assert_eq!(chat_int_err["error"]["type"], "server_error");

    let mut anth_int = AnthropicStreamDriver::new(
        "msg_int".to_string(),
        "qwen".to_string(),
        128,
        OutputStreamParser::new(ParserFamily::Qwen, false, false, false),
    );
    let anth_int_evs = anth_int.push_token("", Some(FinishReason::InternalError), 128, 0);
    let anth_int_err: Value = serde_json::from_str(&anth_int_evs.last().unwrap().1).unwrap();
    assert_eq!(anth_int_err["error"]["type"], "server_error");

    let int_tok = TokenOutput {
        token_id: -1,
        text_delta: String::new(),
        finish_reason: Some(FinishReason::InternalError),
        prompt_tokens: 128,
        cached_tokens: 0,
        completion_tokens: 0,
        logprob_info: None,
        matched_stop: None,
        telemetry: None,
    };
    let m3 = Arc::new(ServeMetrics::new());
    let (tx3, rx3) = mpsc::unbounded_channel();
    tx3.send(int_tok).unwrap();
    let err3 = *collect_responses_nonstream(
        GenerationHandle::from_channel(3, rx3, CancellationToken::new()),
        m3.start_request(EndpointKind::Responses),
        &span,
        128,
        Instant::now(),
        timeout,
    )
    .await
    .err()
    .expect("InternalError must fail non-streaming Responses");
    assert_eq!(err3.status(), StatusCode::BAD_GATEWAY);
    let b3: Value =
        serde_json::from_slice(&to_bytes(err3.into_body(), 4096).await.unwrap()).unwrap();
    assert_eq!(b3["error"]["type"], "server_error");
}

#[test]
fn test_rsi0067_and_rsi0068_responses_strict_function_call_and_output_validation() {
    use crate::chat_template::{
        TemplateFunctionCall, TemplateMessage, TemplateToolCall,
        validate_tool_result_references_with_mode,
    };
    use crate::responses::ResponseInput;
    use crate::responses::responses_store::{
        ResponsesStore, resolve_responses_conversation, try_responses_input_to_messages,
    };
    use std::time::{Duration, Instant};

    // RSI-0067: missing/null/non-string/blank call_id, name, or missing/null/invalid arguments fail
    // closed with input[idx] diagnostics instead of fabricating call_0 / "" / {}.
    let bad_calls = [
        (
            "omitted_call_id",
            json!({"type": "function_call", "name": "read_fixture", "arguments": "{}"}),
        ),
        (
            "null_call_id",
            json!({"type": "function_call", "call_id": null, "name": "read_fixture", "arguments": "{}"}),
        ),
        (
            "int_call_id",
            json!({"type": "function_call", "call_id": 123, "name": "read_fixture", "arguments": "{}"}),
        ),
        (
            "blank_call_id",
            json!({"type": "function_call", "call_id": "  ", "name": "read_fixture", "arguments": "{}"}),
        ),
        (
            "omitted_name",
            json!({"type": "function_call", "call_id": "call_0", "arguments": "{}"}),
        ),
        (
            "null_name",
            json!({"type": "function_call", "call_id": "call_0", "name": null, "arguments": "{}"}),
        ),
        (
            "blank_name",
            json!({"type": "function_call", "call_id": "call_0", "name": "", "arguments": "{}"}),
        ),
        (
            "int_name",
            json!({"type": "function_call", "call_id": "call_0", "name": 7, "arguments": "{}"}),
        ),
        (
            "omitted_args",
            json!({"type": "function_call", "call_id": "call_0", "name": "read_fixture"}),
        ),
        (
            "null_args",
            json!({"type": "function_call", "call_id": "call_0", "name": "read_fixture", "arguments": null}),
        ),
        (
            "int_args",
            json!({"type": "function_call", "call_id": "call_0", "name": "read_fixture", "arguments": 9}),
        ),
    ];
    for (label, call_item) in bad_calls {
        let err = try_responses_input_to_messages(
            None,
            ResponseInput::Items(vec![
                json!({"role": "user", "content": "Read build.txt"}),
                call_item,
                json!({"type": "function_call_output", "call_id": "call_0", "output": "IRIS427"}),
            ]),
        )
        .unwrap_err();
        assert!(
            err.contains("input[1]"),
            "{label}: expected input[1] in '{err}'"
        );
    }

    // Explicit call_0, JSON object arguments, and out-of-order parallel tool results remain valid.
    let ok_parallel = try_responses_input_to_messages(
        None,
        ResponseInput::Items(vec![
            json!({"role": "user", "content": "Check both"}),
            json!({"type": "function_call", "call_id": "call_0", "name": "lookup", "arguments": "{\"k\":\"a\"}"}),
            json!({"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": {"k": "b"}}),
            json!({"type": "function_call_output", "call_id": "call_1", "output": "COPPER"}),
            json!({"type": "function_call_output", "call_id": "call_0", "output": "VIOLET"}),
        ]),
    )
    .unwrap();
    assert!(validate_tool_result_references_with_mode(&ok_parallel, false).is_ok());

    // RSI-0068: missing/null/non-string/non-array output on function_call_output fails closed
    // before generation or store persistence; explicit "" and content blocks remain valid.
    let store = ResponsesStore::new(8, 16_384, 8_192, Duration::from_secs(60));
    let scope = "rsi0068-scope".to_string();
    let parent_turns = vec![
        TemplateMessage::simple("user", "Read build.txt"),
        TemplateMessage {
            role: "assistant".to_string(),
            content: String::new(),
            name: None,
            tool_call_id: None,
            tool_calls: Some(vec![TemplateToolCall {
                id: "call_live_1".to_string(),
                kind: "function".to_string(),
                function: TemplateFunctionCall {
                    name: "read_fixture".to_string(),
                    arguments: json!({"path": "build.txt"}),
                },
            }]),
            reasoning_content: None,
            images: Vec::new(),
            media: Vec::new(),
            response_items: Vec::new(),
        },
    ];
    assert!(store.insert_at(
        scope.clone(),
        "resp_parent".to_string(),
        parent_turns,
        Instant::now()
    ));

    for (label, bad_out) in [
        (
            "missing_output",
            json!({"type": "function_call_output", "call_id": "call_live_1"}),
        ),
        (
            "null_output",
            json!({"type": "function_call_output", "call_id": "call_live_1", "output": null}),
        ),
        (
            "int_output",
            json!({"type": "function_call_output", "call_id": "call_live_1", "output": 42}),
        ),
        (
            "obj_output",
            json!({"type": "function_call_output", "call_id": "call_live_1", "output": {"v": 1}}),
        ),
    ] {
        let err = resolve_responses_conversation(
            &store,
            &scope,
            Some("resp_parent"),
            None,
            ResponseInput::Items(vec![bad_out]),
            true,
        )
        .err()
        .unwrap_or_else(|| panic!("{label}: expected error"));
        assert!(
            err.contains("input[0]"),
            "{label}: expected input[0] in '{err}'"
        );
        assert!(
            err.contains("output"),
            "{label}: expected output in '{err}'"
        );
    }
    assert_eq!(store.len(), 1, "rejected outputs must never pollute store");

    for (label, ok_out, expected) in [
        ("explicit_empty", json!(""), ""),
        (
            "text_block",
            json!([{"type": "input_text", "text": "IRIS427"}]),
            "IRIS427",
        ),
    ] {
        let conv = resolve_responses_conversation(
            &store,
            &scope,
            Some("resp_parent"),
            None,
            ResponseInput::Items(vec![json!({
                "type": "function_call_output",
                "call_id": "call_live_1",
                "output": ok_out
            })]),
            true,
        )
        .unwrap_or_else(|e| panic!("{label}: unexpected error: {e}"));
        assert!(validate_tool_result_references_with_mode(&conv.prompt_messages, true).is_ok());
        assert_eq!(conv.prompt_messages.last().unwrap().content, expected);
    }
}
