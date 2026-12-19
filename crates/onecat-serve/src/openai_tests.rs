// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Unit tests for OpenAI endpoint request helpers & tool-choice compilation.

use onecat_engine::GenerationHandle;
use serde_json::{Value, json};

use super::*;
use crate::grammar::{
    ToolChoice, ToolGrammarOptions, compile_tool_grammar, parse_openai_tool_choice,
};
use crate::openai_multi_stream::reindex_sse_chunk;
use crate::parsers::ParserFamily;

#[test]
fn test_openai_tool_choice_parallel_false_and_n_seed_derivation() {
    let req: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "qwen4",
        "messages": [{ "role": "user", "content": "Weather in Tokyo" }],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": { "city": { "type": "string" } },
                    "required": ["city"]
                }
            }
        }],
        "tool_choice": { "type": "function", "function": { "name": "get_weather" } },
        "parallel_tool_calls": false,
        "n": 3,
        "seed": 100
    }))
    .unwrap();

    assert_eq!(req.parallel_tool_calls, Some(false));
    assert_eq!(
        derive_choice_seeds(req.seed, req.n.unwrap()),
        vec![100, 101, 102]
    );
    let random_a = derive_choice_seeds(None, 2);
    let random_b = derive_choice_seeds(None, 2);
    assert_eq!(random_a.len(), 2);
    assert_eq!(random_a[1], random_a[0].wrapping_add(1));
    assert_eq!(random_b.len(), 2);
    assert_eq!(random_b[1], random_b[0].wrapping_add(1));
    assert_ne!(
        random_a[0], random_b[0],
        "omitted seed must generate fresh entropy across requests"
    );

    let choice = parse_openai_tool_choice(req.tool_choice.as_ref()).unwrap();
    assert_eq!(choice, ToolChoice::Named("get_weather".to_string()));
    let opts = ToolGrammarOptions {
        family: ParserFamily::Qwen,
        parallel_tool_calls: false,
        allow_optional_think: false,
    };
    let c = compile_tool_grammar(req.tools.as_deref(), &choice, opts)
        .unwrap()
        .unwrap();
    let ok_call = concat!(
        "<tool_call>\n",
        "{\"name\": \"get_weather\", \"arguments\": {\"city\":\"Tokyo\"}}\n",
        "</tool_call>",
    );
    assert!(c.validate(ok_call).is_ok());

    let reindexed = reindex_sse_chunk(
        json!({"choices":[{"index":0,"delta":{"content":"hi"}}]}).to_string(),
        2,
    );
    let parsed: Value = serde_json::from_str(&reindexed).unwrap();
    assert_eq!(parsed["choices"][0]["index"], 2);
}

#[test]
fn test_completions_prompt_input_batch_lists_and_rejections() {
    use crate::openai_types::ResolvedPrompt;

    // 1. Multi-string prompt array preserves all items in exact order (no silent truncation).
    let req_strs: CompletionRequest = serde_json::from_value(json!({
        "model": "qwen2.5",
        "prompt": [
            "The capital of France is",
            "The capital of China is",
            "The capital of Japan is"
        ],
        "stream_options": { "include_usage": true }
    }))
    .unwrap();
    assert!(req_strs.stream_options.is_some_and(|o| o.include_usage));
    assert_eq!(
        req_strs.prompt.resolve_all().unwrap(),
        vec![
            ResolvedPrompt::Text("The capital of France is".to_string()),
            ResolvedPrompt::Text("The capital of China is".to_string()),
            ResolvedPrompt::Text("The capital of Japan is".to_string()),
        ]
    );

    // 2. Multi-sequence 2D token ID array preserves all sequences of varying lengths in exact order.
    let req_tok2d: CompletionRequest = serde_json::from_value(json!({
        "model": "qwen2.5",
        "prompt": [[10, 20], [30, 40, 50, 60], [70]]
    }))
    .unwrap();
    assert_eq!(
        req_tok2d.prompt.resolve_all().unwrap(),
        vec![
            ResolvedPrompt::TokenIds(vec![10, 20]),
            ResolvedPrompt::TokenIds(vec![30, 40, 50, 60]),
            ResolvedPrompt::TokenIds(vec![70]),
        ]
    );

    // 3. Empty prompt array and empty inner token ID array are explicitly rejected.
    let req_empty: CompletionRequest =
        serde_json::from_value(json!({"model": "m", "prompt": []})).unwrap();
    assert!(req_empty.prompt.resolve_all().is_err());

    let req_empty_inner: CompletionRequest =
        serde_json::from_value(json!({"model": "m", "prompt": [[1, 2], []]})).unwrap();
    assert!(req_empty_inner.prompt.resolve_all().is_err());

    // 4. Unsupported JSON shapes (mixed array, null, integer, object, 3D array) fail deserialization.
    for bad in [
        json!(null),
        json!(42),
        json!({"text": "hi"}),
        json!(["ok", 123]),
        json!([[1, "bad"]]),
        json!([[[1, 2]]]),
    ] {
        let parsed: Result<CompletionRequest, _> =
            serde_json::from_value(json!({"model": "m", "prompt": bad}));
        assert!(parsed.is_err(), "unsupported prompt shape {bad} must fail");
    }
}

fn make_test_token(
    token_id: i32,
    text_delta: &str,
    finish_reason: Option<FinishReason>,
    completion_tokens: usize,
) -> onecat_engine::TokenOutput {
    onecat_engine::TokenOutput {
        token_id,
        text_delta: text_delta.to_string(),
        finish_reason,
        prompt_tokens: 12,
        cached_tokens: 0,
        completion_tokens,
        logprob_info: None,
        matched_stop: None,
        telemetry: None,
    }
}

#[tokio::test]
async fn test_rsi0011_collect_chat_and_completion_eof_vs_stop() {
    use onecat_engine::CancellationToken;
    use tokio::sync::mpsc;

    use crate::metrics::ServeMetrics;

    let metrics = Arc::new(ServeMetrics::new());

    // 1. Zero-token closed channel must yield finish == None (never fabricated Stop).
    let (tx, rx) = mpsc::unbounded_channel();
    drop(tx);
    let chat_zero = collect_chat_handle_with(
        GenerationHandle::from_channel(1, rx, CancellationToken::new()),
        Arc::clone(&metrics),
        false,
        false,
        Instant::now(),
        |_| (String::new(), None),
    )
    .await;
    assert_eq!(chat_zero.finish, None);
    assert!(chat_zero.full_text.is_empty());
    assert_eq!(chat_zero.completion_tokens, 0);

    let (tx, rx) = mpsc::unbounded_channel();
    drop(tx);
    let comp_zero = collect_completion_handle_with(
        GenerationHandle::from_channel(2, rx, CancellationToken::new()),
        Arc::clone(&metrics),
        false,
        false,
        0,
        Instant::now(),
        |_| String::new(),
        |_| String::new(),
    )
    .await;
    assert_eq!(comp_zero.finish, None);
    assert!(comp_zero.full_text.is_empty());
    assert_eq!(comp_zero.completion_tokens, 0);

    // 2. Partial-token then closed channel must yield finish == None (never Stop).
    let (tx, rx) = mpsc::unbounded_channel();
    tx.send(make_test_token(42, "Q", None, 1)).unwrap();
    drop(tx);
    let chat_partial = collect_chat_handle_with(
        GenerationHandle::from_channel(3, rx, CancellationToken::new()),
        Arc::clone(&metrics),
        false,
        false,
        Instant::now(),
        |_| (String::new(), None),
    )
    .await;
    assert_eq!(chat_partial.finish, None);
    assert_eq!(chat_partial.full_text, "Q");
    assert_eq!(chat_partial.completion_tokens, 1);

    let (tx, rx) = mpsc::unbounded_channel();
    tx.send(make_test_token(42, "Q", None, 1)).unwrap();
    drop(tx);
    let comp_partial = collect_completion_handle_with(
        GenerationHandle::from_channel(4, rx, CancellationToken::new()),
        Arc::clone(&metrics),
        false,
        false,
        0,
        Instant::now(),
        |_| String::new(),
        |_| String::new(),
    )
    .await;
    assert_eq!(comp_partial.finish, None);
    assert_eq!(comp_partial.full_text, "Q");
    assert_eq!(comp_partial.completion_tokens, 1);

    // 3. Normal short reply + legal EOS (and immediate legal EOS) still return Some(Stop).
    let (tx, rx) = mpsc::unbounded_channel();
    tx.send(make_test_token(42, "QZ1F0R", None, 1)).unwrap();
    tx.send(make_test_token(63, "", Some(FinishReason::Stop), 2))
        .unwrap();
    drop(tx);
    let chat_stop = collect_chat_handle_with(
        GenerationHandle::from_channel(5, rx, CancellationToken::new()),
        Arc::clone(&metrics),
        false,
        false,
        Instant::now(),
        |_| (String::new(), None),
    )
    .await;
    assert_eq!(chat_stop.finish, Some(FinishReason::Stop));
    assert_eq!(chat_stop.full_text, "QZ1F0R");
    assert_eq!(chat_stop.completion_tokens, 2);

    let (tx, rx) = mpsc::unbounded_channel();
    tx.send(make_test_token(63, "", Some(FinishReason::Stop), 1))
        .unwrap();
    drop(tx);
    let comp_eos = collect_completion_handle_with(
        GenerationHandle::from_channel(6, rx, CancellationToken::new()),
        Arc::clone(&metrics),
        false,
        false,
        0,
        Instant::now(),
        |_| String::new(),
        |_| String::new(),
    )
    .await;
    assert_eq!(comp_eos.finish, Some(FinishReason::Stop));
    assert_eq!(comp_eos.completion_tokens, 1);
}

#[tokio::test]
async fn test_rsi0011_nonstream_multi_choice_anthropic_eof_503_and_client_cancel() {
    use std::time::Duration;

    use axum::body::to_bytes;
    use futures::FutureExt;
    use onecat_engine::CancellationToken;
    use tokio::sync::mpsc;

    use crate::anthropic::collect_anthropic_nonstream;
    use crate::metrics::ServeMetrics;

    // 1. Multi-choice (n=3) chat where choice 1 hits partial EOF fails closed with HTTP 503.
    let metrics = Arc::new(ServeMetrics::new());
    let mut handles = Vec::new();
    for (id, toks) in [
        (
            10,
            vec![make_test_token(1, "QZ1F0R", Some(FinishReason::Stop), 2)],
        ),
        (11, vec![make_test_token(2, "Q", None, 1)]),
        (
            12,
            vec![make_test_token(3, "QZ1F2R", Some(FinishReason::Stop), 2)],
        ),
    ] {
        let (tx, rx) = mpsc::unbounded_channel();
        for t in toks {
            tx.send(t).unwrap();
        }
        drop(tx);
        let h = GenerationHandle::from_channel(id, rx, CancellationToken::new());
        handles.push(h);
    }
    let collected = join_all(handles.into_iter().map(|h| {
        collect_chat_handle_with(
            h,
            Arc::clone(&metrics),
            false,
            false,
            Instant::now(),
            |_| (String::new(), None),
        )
    }))
    .await;
    assert!(collected.iter().any(|c| c.finish.is_none()));
    let total_completion: usize = collected.iter().map(|c| c.completion_tokens).sum();
    assert_eq!(total_completion, 5);

    let guard = metrics.start_request(EndpointKind::ChatCompletions);
    let span = ActiveRequestSpan::disabled();
    let resp = openai_stream_eof_error(guard, &span, 12, total_completion);
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body = to_bytes(resp.into_body(), 4096).await.unwrap();
    let err_json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(err_json["error"]["type"], "stream_eof");
    assert_eq!(err_json["error"]["code"], 503);
    assert_eq!(
        err_json["error"]["message"],
        "generation ended unexpectedly before completion"
    );
    assert_eq!(metrics.requests_ok(), 0);
    assert_eq!(metrics.requests_err(), 1);
    assert_eq!(metrics.active_requests(), 0);

    // 2. Multi-choice (n=2) completions where choice 0 hits 0-token EOF detects EOF.
    let mut comp_handles = Vec::new();
    for (id, toks) in [
        (13, Vec::new()),
        (
            14,
            vec![make_test_token(4, "QZ1F4R", Some(FinishReason::Stop), 1)],
        ),
    ] {
        let (tx, rx) = mpsc::unbounded_channel();
        for t in toks {
            tx.send(t).unwrap();
        }
        drop(tx);
        let h = GenerationHandle::from_channel(id, rx, CancellationToken::new());
        comp_handles.push(h);
    }
    let comp_collected = join_all(comp_handles.into_iter().map(|h| {
        collect_completion_handle_with(
            h,
            Arc::clone(&metrics),
            false,
            false,
            0,
            Instant::now(),
            |_| String::new(),
            |_| String::new(),
        )
    }))
    .await;
    assert_eq!(comp_collected[0].finish, None);
    assert_eq!(comp_collected[1].finish, Some(FinishReason::Stop));
    assert!(comp_collected.iter().any(|c| c.finish.is_none()));

    // 3. Anthropic non-streaming: 0-token EOF and partial EOF -> 503 stream_eof; Stop -> Ok.
    let timeout = (Duration::from_secs(5), 5);
    for (label, toks) in [
        ("zero_tok_eof", Vec::new()),
        ("partial_eof", vec![make_test_token(1, "Q", None, 1)]),
    ] {
        let anth_metrics = Arc::new(ServeMetrics::new());
        let (tx, rx) = mpsc::unbounded_channel();
        for t in toks {
            tx.send(t).unwrap();
        }
        drop(tx);
        let guard = anth_metrics.start_request(EndpointKind::AnthropicMessages);
        let h = GenerationHandle::from_channel(20, rx, CancellationToken::new());
        let res = collect_anthropic_nonstream(h, guard, &span, 12, Instant::now(), timeout).await;
        let Err(resp) = res else {
            panic!("{label}: expected 503 stream_eof");
        };
        let resp = *resp;
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE, "{label}");
        let body = to_bytes(resp.into_body(), 4096).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["type"], "error", "{label}");
        assert_eq!(v["error"]["type"], "stream_eof", "{label}");
        assert_eq!(anth_metrics.requests_ok(), 0);
        assert_eq!(anth_metrics.requests_err(), 1);
    }

    let anth_ok_metrics = Arc::new(ServeMetrics::new());
    let (tx, rx) = mpsc::unbounded_channel();
    tx.send(make_test_token(1, "QZ1F3R", Some(FinishReason::Stop), 2))
        .unwrap();
    drop(tx);
    let guard = anth_ok_metrics.start_request(EndpointKind::AnthropicMessages);
    let h = GenerationHandle::from_channel(21, rx, CancellationToken::new());
    let res = collect_anthropic_nonstream(h, guard, &span, 12, Instant::now(), timeout).await;
    let Ok((guard, out)) = res else {
        panic!("expected normal Stop to succeed");
    };
    assert_eq!(out.full_text, "QZ1F3R");
    assert_eq!(out.finish, FinishReason::Stop);
    guard.finish_ok();
    assert_eq!(anth_ok_metrics.requests_ok(), 1);
    assert_eq!(anth_ok_metrics.requests_err(), 0);

    // 4. Client active cancel drops non-streaming future mid-generation -> cancels token & errors.
    let cancel_metrics = Arc::new(ServeMetrics::new());
    let cancel = CancellationToken::new();
    let (tx, rx) = mpsc::unbounded_channel();
    tx.send(make_test_token(7, "Q", None, 1)).unwrap();
    let guard = cancel_metrics.start_request(EndpointKind::ChatCompletions);
    let mut fut = Box::pin(collect_chat_handle_with(
        GenerationHandle::from_channel(30, rx, cancel.clone()),
        Arc::clone(&cancel_metrics),
        false,
        false,
        Instant::now(),
        |_| (String::new(), None),
    ));
    assert!(fut.as_mut().now_or_never().is_none());
    assert!(!cancel.is_cancelled());
    drop(fut);
    drop(guard);
    drop(tx);
    assert!(cancel.is_cancelled());
    assert_eq!(cancel_metrics.requests_ok(), 0);
    assert_eq!(cancel_metrics.requests_err(), 1);
    assert_eq!(cancel_metrics.active_requests(), 0);
}

#[test]
fn test_rsi0042_tokenize_chat_parity_and_stable_prefix_across_tool_choices() {
    use crate::chat_template::{ChatTemplateRenderer, TemplateFamily};

    let renderer =
        ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::QwenChatMl);
    let tools = json!([{
        "type": "function",
        "function": {
            "name": "Lookup",
            "description": "Retrieve an archive label for a job.",
            "parameters": {
                "type": "object",
                "properties": { "code": { "type": "string" } },
                "required": ["code"],
                "additionalProperties": false
            }
        }
    }]);

    let run_pair = |payload: Value| -> (String, String, PreparedChatPrompt) {
        let chat_req: ChatCompletionRequest = serde_json::from_value(payload.clone()).unwrap();
        let tok_req: TokenizeRequest = serde_json::from_value(payload).unwrap();

        let p_chat = prepare_chat_prompt(
            &renderer,
            ParserFamily::Qwen,
            ChatPromptInput {
                messages: chat_req.messages,
                tools: chat_req.tools,
                tool_choice: chat_req.tool_choice,
                parallel_tool_calls: chat_req.parallel_tool_calls,
                response_format: chat_req.response_format,
                enable_thinking: chat_req.enable_thinking,
                reasoning_effort: chat_req.reasoning_effort,
                chat_template_kwargs: chat_req.chat_template_kwargs,
                add_generation_prompt: true,
                min_pixels: chat_req.min_pixels,
                max_pixels: chat_req.max_pixels,
            },
        )
        .unwrap();
        let p_tok = prepare_chat_prompt(
            &renderer,
            ParserFamily::Qwen,
            ChatPromptInput {
                messages: tok_req.messages.unwrap(),
                tools: tok_req.tools,
                tool_choice: tok_req.tool_choice,
                parallel_tool_calls: tok_req.parallel_tool_calls,
                response_format: tok_req.response_format,
                enable_thinking: tok_req.enable_thinking,
                reasoning_effort: tok_req.reasoning_effort,
                chat_template_kwargs: tok_req.chat_template_kwargs,
                add_generation_prompt: tok_req.add_generation_prompt.unwrap_or(true),
                min_pixels: tok_req.min_pixels,
                max_pixels: tok_req.max_pixels,
            },
        )
        .unwrap();
        assert_eq!(p_chat.rendered.text, p_tok.rendered.text);
        (p_chat.rendered.text.clone(), p_tok.rendered.text, p_chat)
    };

    // 1. Test both without and with an explicit system prompt across all tool policies.
    for messages in [
        json!([{"role": "user", "content": "Archive ledger row 1 .. row 5000. Lookup code 905443."}]),
        json!([
            {"role": "system", "content": "You are an archival clerk."},
            {"role": "user", "content": "Archive ledger row 1 .. row 5000. Lookup code 905443."}
        ]),
    ] {
        let (auto_txt, _, auto_p) = run_pair(json!({
            "model": "rsi-qwen",
            "chat_template_kwargs": {"enable_thinking": false},
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto"
        }));
        let (default_txt, _, _) = run_pair(json!({
            "model": "rsi-qwen",
            "chat_template_kwargs": {"enable_thinking": false},
            "messages": messages,
            "tools": tools
        }));
        let (req_txt, _, req_p) = run_pair(json!({
            "model": "rsi-qwen",
            "chat_template_kwargs": {"enable_thinking": false},
            "messages": messages,
            "tools": tools,
            "tool_choice": "required"
        }));
        let (named_txt, _, named_p) = run_pair(json!({
            "model": "rsi-qwen",
            "chat_template_kwargs": {"enable_thinking": false},
            "messages": messages,
            "tools": tools,
            "tool_choice": {"type": "function", "function": {"name": "Lookup"}}
        }));
        let (single_txt, _, single_p) = run_pair(json!({
            "model": "rsi-qwen",
            "chat_template_kwargs": {"enable_thinking": false},
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "parallel_tool_calls": false
        }));
        let (none_txt, _, none_p) = run_pair(json!({
            "model": "rsi-qwen",
            "chat_template_kwargs": {"enable_thinking": false},
            "messages": messages,
            "tools": tools,
            "tool_choice": "none"
        }));
        let (bare_txt, _, _) = run_pair(json!({
            "model": "rsi-qwen",
            "chat_template_kwargs": {"enable_thinking": false},
            "messages": messages
        }));

        // All active tool policies share the EXACT same prompt prefix (zero prefix-cache miss!).
        assert_eq!(auto_txt, default_txt);
        assert_eq!(auto_txt, req_txt);
        assert_eq!(auto_txt, named_txt);
        assert_eq!(auto_txt, single_txt);
        assert!(req_p.tool_constraint.is_some());
        assert!(named_p.tool_constraint.is_some());
        assert!(auto_p.tool_constraint.is_none());
        assert!(!single_p.parallel_tool_calls);

        // `tool_choice: "none"` still omits tool declarations and disables tool parsing,
        // and matches `/tokenize` bit-for-bit.
        assert!(!none_txt.contains("<tools>"));
        assert!(!none_p.parse_tools);
        assert!(!bare_txt.contains("<tools>"));
    }

    // 2. Multi-turn prefix cache stability: Turn 1 (`tool_choice: "required"`) -> Turn 2
    //    (`tool_choice: "auto"` with assistant tool_call + tool result appended) shares 100%
    //    of the Turn 1 prompt prefix right up to `<|im_start|>assistant\n`!
    let long_ledger = "Build ledger row unit revision ok\n".repeat(400);
    let (turn1_txt, _, _) = run_pair(json!({
        "model": "rsi-qwen",
        "chat_template_kwargs": {"enable_thinking": false},
        "messages": [{"role": "user", "content": long_ledger}],
        "tools": tools,
        "tool_choice": "required"
    }));
    let (turn2_txt, _, _) = run_pair(json!({
        "model": "rsi-qwen",
        "chat_template_kwargs": {"enable_thinking": false},
        "messages": [
            {"role": "user", "content": long_ledger},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "Lookup", "arguments": "{\"code\":\"905443\"}"}}
            ]},
            {"role": "tool", "tool_call_id": "call_1", "content": "LABEL-905443"}
        ],
        "tools": tools,
        "tool_choice": "auto"
    }));
    let turn1_prefix = turn1_txt
        .strip_suffix("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        .unwrap();
    assert!(
        turn2_txt.starts_with(turn1_prefix),
        "Turn 2 (`auto`) must preserve 100% of Turn 1 (`required`) prefix!"
    );

    // 3. Bare prompt tokenization deserialization remains intact, and invalid tool_choice
    //    fails closed on `/tokenize` just like `/v1/chat/completions`.
    let raw_tok: TokenizeRequest =
        serde_json::from_value(json!({"model": "rsi-qwen", "prompt": "plain text"})).unwrap();
    assert_eq!(raw_tok.prompt.as_deref(), Some("plain text"));
    assert!(raw_tok.messages.is_none());

    let bad_tok: TokenizeRequest = serde_json::from_value(json!({
        "model": "rsi-qwen",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": tools,
        "tool_choice": {"type": "function", "function": {"name": "DoesNotExist"}}
    }))
    .unwrap();
    assert!(
        prepare_chat_prompt(
            &renderer,
            ParserFamily::Qwen,
            ChatPromptInput {
                messages: bad_tok.messages.unwrap(),
                tools: bad_tok.tools,
                tool_choice: bad_tok.tool_choice,
                parallel_tool_calls: bad_tok.parallel_tool_calls,
                response_format: bad_tok.response_format,
                enable_thinking: bad_tok.enable_thinking,
                reasoning_effort: bad_tok.reasoning_effort,
                chat_template_kwargs: bad_tok.chat_template_kwargs,
                add_generation_prompt: true,
                min_pixels: bad_tok.min_pixels,
                max_pixels: bad_tok.max_pixels,
            },
        )
        .is_err()
    );
}

#[test]
fn issue_1925_default_chat_template_kwargs_merges_with_request_precedence() {
    use crate::openai::openai_prompt::{
        apply_default_kwargs_for_responses, merge_chat_template_kwargs,
    };
    let defs: serde_json::Map<String, Value> = serde_json::from_value(json!({
        "enable_thinking": true,
        "reasoning_effort": "medium",
        "custom_flag": 42
    }))
    .unwrap();

    // 1. Omitted request kwargs inherits all server defaults.
    let m1 = merge_chat_template_kwargs(Some(&defs), None, false, false).unwrap();
    assert_eq!(m1["reasoning_effort"], "medium");
    assert_eq!(m1["enable_thinking"], true);
    assert_eq!(m1["custom_flag"], 42);

    // 2. Per-request kwargs overrides matching keys while preserving others.
    let req_kw: serde_json::Map<String, Value> =
        serde_json::from_value(json!({"reasoning_effort": "low"})).unwrap();
    let m2 = merge_chat_template_kwargs(Some(&defs), Some(req_kw), false, false).unwrap();
    assert_eq!(m2["reasoning_effort"], "low");
    assert_eq!(m2["enable_thinking"], true);
    assert_eq!(m2["custom_flag"], 42);

    // 3. Explicit top-level `enable_thinking` / `reasoning_effort` suppress conflicting defaults.
    let m3 = merge_chat_template_kwargs(Some(&defs), None, true, true).unwrap();
    assert!(!m3.contains_key("enable_thinking"));
    assert!(!m3.contains_key("reasoning_effort"));
    assert_eq!(m3["custom_flag"], 42);

    // 4. Responses helper applies default `enable_thinking` when omitted and preserves explicit override.
    let (et_def, extra_def) = apply_default_kwargs_for_responses(Some(&defs), None, false);
    assert_eq!(et_def, Some(true));
    assert_eq!(extra_def.unwrap()["reasoning_effort"], "medium");
    let (et_exp, extra_exp) = apply_default_kwargs_for_responses(Some(&defs), Some(false), true);
    assert_eq!(et_exp, Some(false));
    assert!(!extra_exp.unwrap().contains_key("reasoning_effort"));
}

#[test]
fn issue_1944_chat_sse_emits_per_request_timings_and_spec_decode_metrics() {
    let parser = OutputStreamParser::new(ParserFamily::Qwen, false, false, false);
    let mut driver = ChatSseDriver::new(
        "chatcmpl-1944".to_string(),
        "qwen4".to_string(),
        123,
        true,
        35,
        parser,
    );
    let _ = driver.push_token_full("1, 2", None, 35, 32, 2, None, None);
    driver.set_request_telemetry(onecat_engine::RequestTelemetry {
        queue_s: 0.002,
        prefill_s: 0.045,
        decode_s: 0.250,
        inference_s: 0.295,
        ttft_s: 0.047,
        num_spec_steps: 28,
        num_draft_tokens: 112,
        num_accepted_draft_tokens: 71,
    });
    let fin = driver.push_token_full(", 3", Some(FinishReason::Stop), 35, 32, 100, None, None);
    let usage_chunk: Value = serde_json::from_str(fin.last().unwrap()).unwrap();
    assert_eq!(usage_chunk["usage"]["prompt_tokens"], 35);
    assert_eq!(usage_chunk["usage"]["completion_tokens"], 100);
    assert!(
        (usage_chunk["usage"]["timings"]["prefill_s"]
            .as_f64()
            .unwrap()
            - 0.045)
            .abs()
            < 1e-9
    );
    assert!(
        (usage_chunk["usage"]["timings"]["decode_s"]
            .as_f64()
            .unwrap()
            - 0.250)
            .abs()
            < 1e-9
    );
    assert!((usage_chunk["usage"]["timings"]["ttft_s"].as_f64().unwrap() - 0.047).abs() < 1e-9);
    assert_eq!(
        usage_chunk["metrics"]["speculative_decoding"]["num_spec_steps"],
        28
    );
    assert_eq!(
        usage_chunk["metrics"]["speculative_decoding"]["num_draft_tokens"],
        112
    );
    assert_eq!(
        usage_chunk["metrics"]["speculative_decoding"]["num_accepted_draft_tokens"],
        71
    );

    // Non-speculative request omits `metrics` while still including `usage.timings`.
    let mut no_spec = ChatSseDriver::new(
        "chatcmpl-1944-nospec".to_string(),
        "qwen4".to_string(),
        124,
        true,
        16,
        OutputStreamParser::new(ParserFamily::Qwen, false, false, false),
    );
    no_spec.set_request_telemetry(onecat_engine::RequestTelemetry {
        queue_s: 0.0,
        prefill_s: 0.01,
        decode_s: 0.05,
        inference_s: 0.06,
        ttft_s: 0.01,
        num_spec_steps: 0,
        num_draft_tokens: 0,
        num_accepted_draft_tokens: 0,
    });
    let fin2 = no_spec.push_token_full("ok", Some(FinishReason::Stop), 16, 0, 1, None, None);
    let u2: Value = serde_json::from_str(fin2.last().unwrap()).unwrap();
    assert!(u2["usage"]["timings"]["prefill_s"].is_number());
    assert!(u2.get("metrics").is_none());
}
