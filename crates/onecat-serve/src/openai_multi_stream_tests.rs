// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Unit tests for multi-choice SSE fan-in, cancellation, usage & terminal error framing.

use axum::body::to_bytes;

use super::*;
use crate::metrics::EndpointKind;

async fn collect_sse_data_lines(resp: Response) -> Vec<String> {
    let body = to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
    let text = String::from_utf8(body.to_vec()).unwrap();
    text.lines()
        .filter_map(|l| l.strip_prefix("data: ").map(str::to_string))
        .collect()
}

#[tokio::test]
async fn test_multi_sse_disconnect_cancels_all_workers_and_counts_single_error() {
    let metrics = Arc::new(ServeMetrics::new());
    let guard = metrics.start_request(EndpointKind::ChatCompletions);
    let (_tx, rx) = mpsc::unbounded_channel::<MultiSseMsg>();
    let (cancel_tx, mut cancel_rx1) = watch::channel(false);
    let mut cancel_rx2 = cancel_rx1.clone();

    let resp = unfold_multi_sse(
        rx,
        MultiSseCancelGuard(cancel_tx),
        guard,
        10,
        1,
        Instant::now(),
        ActiveRequestSpan::disabled(),
        None,
    );
    assert!(!*cancel_rx1.borrow());
    assert!(!*cancel_rx2.borrow());

    // Dropping the HTTP response simulates immediate client disconnect.
    drop(resp);

    let w1 = tokio::time::timeout(Duration::from_secs(1), cancel_rx1.wait_for(|&c| c)).await;
    let w2 = tokio::time::timeout(Duration::from_secs(1), cancel_rx2.wait_for(|&c| c)).await;
    assert!(w1.is_ok() && *w1.unwrap().unwrap());
    assert!(w2.is_ok() && *w2.unwrap().unwrap());
    assert_eq!(metrics.requests_ok(), 0);
    assert_eq!(metrics.requests_err(), 1);
    assert_eq!(metrics.active_requests(), 0);
}

#[tokio::test]
async fn test_multi_completion_sse_aggregates_prompt_cached_and_completion_usage() {
    let metrics = Arc::new(ServeMetrics::new());
    let guard = metrics.start_request(EndpointKind::Completions);
    let (tx, rx) = mpsc::unbounded_channel::<MultiSseMsg>();
    let (cancel_tx, _cancel_rx) = watch::channel(false);

    // Simulate 3 prompts (lengths 4, 7, 10 => total 21) with per-prompt cached [0, 4, 8] => 12
    // and completion tokens [3, 5, 2] => 10.
    for (idx, (text, comp, cached)) in [(" Paris", 3, 0), (" Beijing", 5, 4), (" Tokyo", 2, 8)]
        .into_iter()
        .enumerate()
    {
        let chunk = CompletionResponse {
            id: "cmpl-test".to_string(),
            object: "text_completion",
            created: 1,
            model: "qwen".to_string(),
            choices: vec![CompletionChoice {
                text: text.to_string(),
                index: idx,
                logprobs: None,
                token_ids: None,
                finish_reason: Some("stop"),
            }],
            usage: None,
        };
        tx.send(MultiSseMsg::Payload(serde_json::to_string(&chunk).unwrap()))
            .unwrap();
        tx.send(MultiSseMsg::Done {
            choice_idx: idx,
            prompt_idx: idx,
            completion_tokens: comp,
            cached_tokens: cached,
            error: None,
        })
        .unwrap();
    }
    drop(tx);

    let resp = unfold_multi_sse(
        rx,
        MultiSseCancelGuard(cancel_tx),
        guard,
        21,
        3,
        Instant::now(),
        ActiveRequestSpan::disabled(),
        Some(MultiUsageMeta {
            req_id: "cmpl-test".to_string(),
            model: "qwen".to_string(),
            created: 1,
            is_completion: true,
        }),
    );
    let data_lines = collect_sse_data_lines(resp).await;
    assert_eq!(data_lines.len(), 5);
    assert_eq!(data_lines[4], "[DONE]");
    for (i, line) in data_lines.iter().enumerate().take(3) {
        let v: Value = serde_json::from_str(line).unwrap();
        assert_eq!(v["choices"][0]["index"], i);
    }
    let usage_ev: Value = serde_json::from_str(&data_lines[3]).unwrap();
    assert_eq!(usage_ev["object"], "text_completion");
    assert_eq!(usage_ev["usage"]["prompt_tokens"], 21);
    assert_eq!(usage_ev["usage"]["completion_tokens"], 10);
    assert_eq!(usage_ev["usage"]["total_tokens"], 31);
    assert_eq!(
        usage_ev["usage"]["prompt_tokens_details"]["cached_tokens"],
        12
    );
}

#[tokio::test]
async fn test_rsi0016_multi_choice_timeout_single_indexed_error_after_content_and_usage() {
    let metrics = Arc::new(ServeMetrics::new());
    let guard = metrics.start_request(EndpointKind::Completions);
    let (tx, rx) = mpsc::unbounded_channel::<MultiSseMsg>();
    let (cancel_tx, _cancel_rx) = watch::channel(false);

    let make_chunk = |idx: usize, text: &str, tid: i32, finish: Option<&'static str>| {
        serde_json::to_string(&CompletionResponse {
            id: "cmpl-mix".to_string(),
            object: "text_completion",
            created: 42,
            model: "qwen".to_string(),
            choices: vec![CompletionChoice {
                text: text.to_string(),
                index: idx,
                logprobs: None,
                token_ids: Some(vec![tid]),
                finish_reason: finish,
            }],
            usage: None,
        })
        .unwrap()
    };

    // Short choice 0 finishes cleanly with finish_reason="stop".
    tx.send(MultiSseMsg::Payload(make_chunk(0, "", 10, Some("stop"))))
        .unwrap();
    tx.send(MultiSseMsg::Done {
        choice_idx: 0,
        prompt_idx: 0,
        completion_tokens: 1,
        cached_tokens: 0,
        error: None,
    })
    .unwrap();

    // Choice 2 times out first (out of order) after 1 token.
    tx.send(MultiSseMsg::Payload(make_chunk(2, "1", 21, None)))
        .unwrap();
    tx.send(MultiSseMsg::Done {
        choice_idx: 2,
        prompt_idx: 2,
        completion_tokens: 1,
        cached_tokens: 16,
        error: Some(MultiChoiceError::TIMEOUT),
    })
    .unwrap();

    // Choice 1 still delivers one last buffered token AFTER choice 2 already sent Done(TIMEOUT),
    // mimicking the exact RSI-0016 scheduling race where content previously leaked after an error!
    tx.send(MultiSseMsg::Payload(make_chunk(1, "6", 31, None)))
        .unwrap();
    tx.send(MultiSseMsg::Done {
        choice_idx: 1,
        prompt_idx: 1,
        completion_tokens: 1,
        cached_tokens: 32,
        error: Some(MultiChoiceError::TIMEOUT),
    })
    .unwrap();
    drop(tx);

    let resp = unfold_multi_sse(
        rx,
        MultiSseCancelGuard(cancel_tx),
        guard,
        100,
        3,
        Instant::now(),
        ActiveRequestSpan::disabled(),
        Some(MultiUsageMeta {
            req_id: "cmpl-mix".to_string(),
            model: "qwen".to_string(),
            created: 42,
            is_completion: true,
        }),
    );
    let mut lines = collect_sse_data_lines(resp).await;
    assert_eq!(lines.pop().as_deref(), Some("[DONE]"));
    let events: Vec<Value> = lines
        .iter()
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .collect();

    // Exactly 1 usage event, exactly 1 error event, and error MUST be the final non-[DONE] event!
    let usage_events: Vec<(usize, &Value)> = events
        .iter()
        .enumerate()
        .filter(|(_, e)| e.get("usage").is_some())
        .collect();
    assert_eq!(usage_events.len(), 1);
    let err_events: Vec<(usize, &Value)> = events
        .iter()
        .enumerate()
        .filter(|(_, e)| e.get("error").is_some())
        .collect();
    assert_eq!(err_events.len(), 1);
    let (err_pos, err_ev) = err_events[0];
    assert_eq!(err_pos, events.len() - 1, "error frame must be terminal");
    assert_eq!(
        usage_events[0].0,
        err_pos - 1,
        "usage must precede terminal error"
    );
    assert_eq!(err_ev["error"]["type"], "timeout_error");
    assert_eq!(err_ev["error"]["failed_indices"], json!([1, 2]));

    // Zero choices after the error frame, succeeded choice 0 retained, token_ids == usage.completion_tokens.
    let choices_after_err: Vec<&Value> = events[err_pos + 1..]
        .iter()
        .filter_map(|e| e["choices"].as_array())
        .flatten()
        .collect();
    assert!(choices_after_err.is_empty());

    let all_choices: Vec<&Value> = events
        .iter()
        .filter_map(|e| e["choices"].as_array())
        .flatten()
        .collect();
    assert!(
        all_choices
            .iter()
            .any(|c| c["index"] == 0 && c["finish_reason"] == "stop")
    );
    let total_token_ids: usize = all_choices
        .iter()
        .filter_map(|c| c["token_ids"].as_array())
        .map(Vec::len)
        .sum();
    assert_eq!(total_token_ids, 3);
    assert_eq!(usage_events[0].1["usage"]["completion_tokens"], 3);
    assert_eq!(
        usage_events[0].1["usage"]["prompt_tokens_details"]["cached_tokens"],
        48
    );
    assert_eq!(metrics.requests_err(), 1);
    assert_eq!(metrics.requests_ok(), 0);
    assert_eq!(metrics.active_requests(), 0);
}

#[tokio::test]
async fn test_rsi0016_multi_chat_truncated_flush_retains_token_ids_and_single_error() {
    let metrics = Arc::new(ServeMetrics::new());
    let guard = metrics.start_request(EndpointKind::ChatCompletions);
    let (tx, rx) = mpsc::unbounded_channel::<MultiSseMsg>();
    let (cancel_tx, _cancel_rx) = watch::channel(false);

    // Choice 0 completes normally; choice 1 buffers a partial "<th" token and times out.
    let mut d0 = ChatSseDriver::new(
        "chatcmpl-mix".to_string(),
        "qwen".to_string(),
        7,
        false,
        12,
        OutputStreamParser::new(ParserFamily::Qwen, false, true, false),
    )
    .with_return_token_ids(true);
    for p in d0.push_token_full("ok", Some(FinishReason::Stop), 12, 0, 1, None, Some(100)) {
        tx.send(MultiSseMsg::Payload(reindex_sse_chunk(p, 0)))
            .unwrap();
    }
    tx.send(MultiSseMsg::Done {
        choice_idx: 0,
        prompt_idx: 0,
        completion_tokens: 1,
        cached_tokens: 0,
        error: None,
    })
    .unwrap();

    let mut d1 = ChatSseDriver::new(
        "chatcmpl-mix".to_string(),
        "qwen".to_string(),
        7,
        false,
        12,
        OutputStreamParser::new(ParserFamily::Qwen, false, true, false),
    )
    .with_return_token_ids(true);
    for p in d1.push_token_full("<th", None, 12, 0, 1, None, Some(201)) {
        tx.send(MultiSseMsg::Payload(reindex_sse_chunk(p, 1)))
            .unwrap();
    }
    for p in d1.finish_truncated_frames() {
        let v: Value = serde_json::from_str(&p).unwrap();
        assert!(
            v.get("error").is_none(),
            "worker flush must not emit error frame"
        );
        tx.send(MultiSseMsg::Payload(reindex_sse_chunk(p, 1)))
            .unwrap();
    }
    tx.send(MultiSseMsg::Done {
        choice_idx: 1,
        prompt_idx: 0,
        completion_tokens: 1,
        cached_tokens: 0,
        error: Some(MultiChoiceError::TIMEOUT),
    })
    .unwrap();
    drop(tx);

    let resp = unfold_multi_sse(
        rx,
        MultiSseCancelGuard(cancel_tx),
        guard,
        12,
        1,
        Instant::now(),
        ActiveRequestSpan::disabled(),
        Some(MultiUsageMeta {
            req_id: "chatcmpl-mix".to_string(),
            model: "qwen".to_string(),
            created: 7,
            is_completion: false,
        }),
    );
    let mut lines = collect_sse_data_lines(resp).await;
    assert_eq!(lines.pop().as_deref(), Some("[DONE]"));
    let events: Vec<Value> = lines
        .iter()
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .collect();

    let err_events: Vec<&Value> = events.iter().filter(|e| e.get("error").is_some()).collect();
    assert_eq!(err_events.len(), 1);
    assert_eq!(events.last().unwrap(), err_events[0]);
    assert_eq!(err_events[0]["error"]["type"], "timeout_error");
    assert_eq!(err_events[0]["error"]["failed_indices"], json!([1]));

    // Both token_ids [100, 201] preserved with exact choice indices.
    let ids_by_choice: Vec<(u64, i64)> = events
        .iter()
        .filter_map(|e| e["choices"].as_array())
        .flatten()
        .flat_map(|c| {
            let idx = c["index"].as_u64().unwrap();
            c["token_ids"]
                .as_array()
                .into_iter()
                .flatten()
                .map(move |t| (idx, t.as_i64().unwrap()))
        })
        .collect();
    assert_eq!(ids_by_choice, vec![(0, 100), (1, 201)]);
}

#[test]
fn test_rsi0016_error_payload_sorts_dedups_and_prioritizes_timeout() {
    let mut mixed = vec![
        (4, MultiChoiceError::STREAM_EOF),
        (1, MultiChoiceError::TIMEOUT),
        (4, MultiChoiceError::STREAM_EOF),
        (0, MultiChoiceError::STREAM_EOF),
    ];
    let payload: Value =
        serde_json::from_str(&build_multi_error_payload(&mut mixed).unwrap()).unwrap();
    assert_eq!(payload["error"]["type"], "timeout_error");
    assert_eq!(payload["error"]["failed_indices"], json!([0, 1, 4]));

    let mut eof_only = vec![
        (2, MultiChoiceError::STREAM_EOF),
        (0, MultiChoiceError::STREAM_EOF),
    ];
    let eof_payload: Value =
        serde_json::from_str(&build_multi_error_payload(&mut eof_only).unwrap()).unwrap();
    assert_eq!(eof_payload["error"]["type"], "stream_eof");
    assert_eq!(eof_payload["error"]["failed_indices"], json!([0, 2]));

    let mut empty = Vec::new();
    assert!(build_multi_error_payload(&mut empty).is_none());
}
