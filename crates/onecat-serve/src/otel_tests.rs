// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Unit tests for OpenTelemetry (OTLP/HTTP JSON) request tracing.

use super::*;

#[test]
fn test_w3c_traceparent_parse_and_propagation() {
    let valid = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";
    let (tid, pid, flags) = parse_traceparent(valid).unwrap();
    assert_eq!(tid, "4bf92f3577b34da6a3ce929d0e0e4736");
    assert_eq!(pid, "00f067aa0ba902b7");
    assert_eq!(flags, 1);

    let mut headers = HeaderMap::new();
    headers.insert(TRACEPARENT.clone(), HeaderValue::from_static(valid));
    let ctx = TraceContext::from_headers(&headers);
    assert_eq!(ctx.trace_id, tid);
    assert_eq!(ctx.parent_span_id.as_deref(), Some("00f067aa0ba902b7"));
    assert_eq!(ctx.span_id.len(), 16);
    assert_ne!(ctx.span_id, "00f067aa0ba902b7");
    assert_eq!(ctx.trace_flags, 1);

    let out_tp = ctx.to_traceparent();
    let (out_tid, out_sid, out_flags) = parse_traceparent(&out_tp).unwrap();
    assert_eq!(out_tid, tid);
    assert_eq!(out_sid, ctx.span_id);
    assert_eq!(out_flags, 1);

    // Invalid traceparent inputs are rejected cleanly and produce fresh IDs.
    for bad in [
        "ff-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
        "00-00000000000000000000000000000000-00f067aa0ba902b7-01",
        "00-4bf92f3577b34da6a3ce929d0e0e4736-0000000000000000-01",
        "00-4BF92F3577B34DA6A3CE929D0E0E4736-00f067aa0ba902b7-01",
        "00-short-00f067aa0ba902b7-01",
        "not-a-traceparent",
    ] {
        assert!(
            parse_traceparent(bad).is_none(),
            "expected reject for {bad}"
        );
    }

    let fresh = TraceContext::from_headers(&HeaderMap::new());
    assert_eq!(fresh.trace_id.len(), 32);
    assert_eq!(fresh.span_id.len(), 16);
    assert!(fresh.parent_span_id.is_none());
    assert!(parse_traceparent(&fresh.to_traceparent()).is_some());
}

#[test]
fn test_request_span_recorder_and_otlp_json_schema() {
    let mut headers = HeaderMap::new();
    headers.insert(
        TRACEPARENT.clone(),
        HeaderValue::from_static("00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"),
    );
    let ctx = TraceContext::from_headers(&headers);
    let mut rec = RequestSpanRecorder::start(
        ctx.clone(),
        "POST /v1/chat/completions",
        "POST",
        "/v1/chat/completions",
        "req-42",
    );
    rec.record_queued(Duration::from_micros(120));
    rec.record_tokenize(Duration::from_micros(85));
    rec.record_vision_decode(Duration::from_micros(450));
    rec.record_prefill(Duration::from_micros(2300));
    rec.record_decode(Duration::from_micros(7900));
    rec.record_decode_spec(Duration::from_micros(8100));
    rec.record_hicache_dma(Duration::from_micros(95));
    rec.record_tokens(128, 64);
    rec.set_status_code(200);
    let span = rec.finish();

    assert_eq!(span.queued_us, 120);
    assert_eq!(span.tokenize_us, 85);
    assert_eq!(span.vision_decode_us, 450);
    assert_eq!(span.prefill_us, 2300);
    assert_eq!(span.decode_us, 7900);
    assert_eq!(span.decode_spec_us, 8100);
    assert_eq!(span.hicache_dma_us, 95);
    assert_eq!(span.prompt_tokens, 128);
    assert_eq!(span.completion_tokens, 64);
    assert_eq!(span.status_code, 200);
    assert!(span.end_time_unix_nano >= span.start_time_unix_nano);

    let otlp = encode_otlp_resource_spans("onecat-test", &[span]);
    let rs = otlp["resourceSpans"].as_array().unwrap();
    assert_eq!(rs.len(), 1);
    assert_eq!(
        rs[0]["resource"]["attributes"][0]["value"]["stringValue"],
        "onecat-test"
    );
    assert_eq!(
        rs[0]["scopeSpans"][0]["scope"]["version"],
        env!("CARGO_PKG_VERSION")
    );
    let spans = rs[0]["scopeSpans"][0]["spans"].as_array().unwrap();
    assert_eq!(spans.len(), 1);
    assert_eq!(spans[0]["traceId"], "0af7651916cd43dd8448eb211c80319c");
    assert_eq!(spans[0]["spanId"], ctx.span_id);
    assert_eq!(spans[0]["parentSpanId"], "b7ad6b7169203331");
    assert_eq!(spans[0]["kind"], 2);
    assert_eq!(spans[0]["status"]["code"], 1);

    let attrs = spans[0]["attributes"].as_array().unwrap();
    let find_int = |k: &str| -> &str {
        let attr = attrs.iter().find(|a| a["key"] == k).unwrap();
        attr["value"]["intValue"].as_str().unwrap()
    };
    assert_eq!(find_int("onecat.stage.queued_us"), "120");
    assert_eq!(find_int("onecat.stage.tokenize_us"), "85");
    assert_eq!(find_int("onecat.stage.vision_decode_us"), "450");
    assert_eq!(find_int("onecat.stage.prefill_us"), "2300");
    assert_eq!(find_int("onecat.stage.decode_us"), "7900");
    assert_eq!(find_int("onecat.stage.decode_spec_us"), "8100");
    assert_eq!(find_int("onecat.stage.hicache_dma_us"), "95");
    assert_eq!(find_int("gen_ai.usage.input_tokens"), "128");
    assert_eq!(find_int("gen_ai.usage.output_tokens"), "64");
    assert_eq!(find_int("http.status_code"), "200");
}

#[test]
fn test_disabled_exporter_and_bounded_backpressure_never_panics() {
    let disabled = OtelExporter::disabled();
    assert!(!disabled.is_enabled());
    let ctx = TraceContext::from_headers(&HeaderMap::new());
    let span = RequestSpanRecorder::start(ctx, "GET /health", "GET", "/health", "req-0").finish();
    assert!(!disabled.record_span(span.clone()));
    assert_eq!(disabled.enqueued_spans(), 0);
    assert_eq!(disabled.dropped_spans(), 0);

    // Bounded channel capacity 4: 10 rapid sends enqueue 4 and cleanly drop 6 with zero panic.
    let (exp, mut rx) = OtelExporter::with_channel(4);
    assert!(exp.is_enabled());
    let mut ok_count = 0usize;
    for _ in 0..10 {
        if exp.record_span(span.clone()) {
            ok_count += 1;
        }
    }
    assert_eq!(ok_count, 4);
    assert_eq!(exp.enqueued_spans(), 4);
    assert_eq!(exp.dropped_spans(), 6);

    let mut drained = 0usize;
    while rx.try_recv().is_ok() {
        drained += 1;
    }
    assert_eq!(drained, 4);
}
