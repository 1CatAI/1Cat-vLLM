// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Unit tests for ops middleware (auth, 429 backpressure, graceful drain).

use axum::routing::{get, post};
use tokio::sync::Barrier;
use tower::ServiceExt;

use super::*;

fn test_app(cfg: ServeOpsConfig) -> (Router, Arc<OpsState>) {
    let metrics = Arc::new(ServeMetrics::new());
    let ops = Arc::new(OpsState::new(cfg, metrics));
    let ops_ready = Arc::clone(&ops);
    let ops_sleep = Arc::clone(&ops);
    let ops_wake = Arc::clone(&ops);
    let ops_status = Arc::clone(&ops);
    let router = Router::new()
        .route("/health", get(|| async { (StatusCode::OK, "ok") }))
        .route(
            "/ready",
            get(move || {
                let o = Arc::clone(&ops_ready);
                async move { ready_response(&o, "test-model") }
            }),
        )
        .route("/metrics", get(|| async { (StatusCode::OK, "metrics") }))
        .route("/v1/1cat/status", get(|| async { StatusCode::OK }))
        .route("/v1/sm70/acceleration", get(|| async { StatusCode::OK }))
        .route(
            "/v1/chat/completions",
            post(|| async { (StatusCode::OK, Json(json!({"ok": true}))) }),
        )
        .route(
            "/v1/completions",
            post(|| async { (StatusCode::OK, Json(json!({"ok": true}))) }),
        )
        .route(
            "/v1/embeddings",
            post(|| async { (StatusCode::OK, Json(json!({"ok": true}))) }),
        )
        .route(
            "/v1/responses",
            post(|| async { (StatusCode::OK, Json(json!({"ok": true}))) }),
        )
        .route(
            "/v1/messages",
            post(|| async { (StatusCode::OK, Json(json!({"ok": true}))) }),
        )
        .route(
            "/tokenize",
            post(|| async { (StatusCode::OK, Json(json!({"ok": true}))) }),
        )
        .route(
            "/v1/sleep",
            post(move || {
                let o = Arc::clone(&ops_sleep);
                async move {
                    o.set_sleeping(true);
                    (
                        StatusCode::OK,
                        Json(json!({"sleeping": true, "freed_vram_mb": 4096.0, "remaining_vram_mb": 128.0})),
                    )
                }
            }),
        )
        .route(
            "/v1/wake",
            post(move || {
                let o = Arc::clone(&ops_wake);
                async move {
                    o.set_sleeping(false);
                    (
                        StatusCode::OK,
                        Json(json!({"sleeping": false, "wake_s": 1.25})),
                    )
                }
            }),
        )
        .route(
            "/v1/sleep_status",
            get(move || {
                let o = Arc::clone(&ops_status);
                async move { (StatusCode::OK, Json(json!({"sleeping": o.is_sleeping()}))) }
            }),
        );
    (apply_ops_layers(router, Arc::clone(&ops)), ops)
}

#[tokio::test]
async fn test_bearer_and_x_api_key_auth_and_health_bypass() {
    let cfg = ServeOpsConfig {
        api_key: Some("sk-secret-1cat".to_string()),
        ..Default::default()
    };
    let (app, ops) = test_app(cfg);

    // /health, /ready, /metrics bypass auth cleanly
    for path in ["/health", "/ready", "/metrics"] {
        let resp = app
            .clone()
            .oneshot(Request::builder().uri(path).body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "path={path}");
        assert!(resp.headers().contains_key(&X_REQUEST_ID));
    }

    // Missing auth -> 401 + metric incremented
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    assert_eq!(ops.metrics.auth_failed(), 1);

    // Wrong key -> 401
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::AUTHORIZATION, "Bearer wrong-key")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    assert_eq!(ops.metrics.auth_failed(), 2);

    // Valid Authorization: Bearer -> 200
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::AUTHORIZATION, "Bearer sk-secret-1cat")
                .header(&X_REQUEST_ID, "trace-abc-123")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers().get(&X_REQUEST_ID).unwrap(),
        &HeaderValue::from_static("trace-abc-123")
    );

    // Valid x-api-key (Anthropic style) -> 200
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("x-api-key", "sk-secret-1cat")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
}

#[tokio::test]
async fn status_probes_require_auth_but_never_reserve_an_inference_slot() {
    let (app, ops) = test_app(ServeOpsConfig {
        api_key: Some("test-key".into()),
        max_queue_depth: 1,
        ..Default::default()
    });
    for path in ["/v1/1cat/status", "/v1/sm70/acceleration"] {
        let req = |key| {
            Request::builder()
                .uri(path)
                .header("x-api-key", key)
                .body(Body::empty())
                .unwrap()
        };
        let res = app.clone().oneshot(req("wrong")).await.unwrap();
        assert_eq!(res.status(), StatusCode::UNAUTHORIZED);
        let res = app.clone().oneshot(req("test-key")).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        assert_eq!(ops.inflight(), 0);
        let slot = ops.try_acquire_slot().unwrap();
        let res = app.clone().oneshot(req("test-key")).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        assert_eq!(ops.inflight(), 1);
        drop(slot);
    }
}

#[tokio::test]
async fn test_queue_backpressure_429_and_inflight_raii() {
    let cfg = ServeOpsConfig {
        max_queue_depth: 1,
        ..Default::default()
    };
    let metrics = Arc::new(ServeMetrics::new());
    let ops = Arc::new(OpsState::new(cfg, metrics));
    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));

    let e_clone = Arc::clone(&entered);
    let r_clone = Arc::clone(&release);
    let router = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let e = Arc::clone(&e_clone);
            let r = Arc::clone(&r_clone);
            async move {
                e.wait().await;
                r.wait().await;
                (StatusCode::OK, "done")
            }
        }),
    );
    let app = apply_ops_layers(router, Arc::clone(&ops));

    let app1 = app.clone();
    let req1_task = tokio::spawn(async move {
        let resp = app1
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        // Consume body so GuardedBody releases the slot cleanly.
        let _ = axum::body::to_bytes(resp.into_body(), 1024).await.unwrap();
    });

    // Wait until request 1 holds the sole slot.
    entered.wait().await;
    assert_eq!(ops.inflight(), 1);

    // Request 2 hits max_queue_depth -> immediate 429 + Retry-After: 1!
    let resp2 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp2.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        resp2.headers().get(header::RETRY_AFTER).unwrap(),
        &HeaderValue::from_static("1")
    );
    assert_eq!(ops.metrics.rejected_429(), 1);

    // Release request 1 -> inflight drops back to 0!
    release.wait().await;
    req1_task.await.unwrap();
    assert_eq!(ops.inflight(), 0);
}

#[tokio::test]
async fn test_ready_draining_503_and_request_id_generation() {
    let (app, ops) = test_app(ServeOpsConfig::default());

    let r_ok = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/ready")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_ok.status(), StatusCode::OK);
    let generated_id = r_ok
        .headers()
        .get(&X_REQUEST_ID)
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();
    assert!(generated_id.starts_with("req-"));

    // Flip drain state: /ready returns 503 and new inference requests return 503!
    ops.begin_drain();
    let r_drain = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/ready")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_drain.status(), StatusCode::SERVICE_UNAVAILABLE);

    let r_infer = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_infer.status(), StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test]
async fn test_sleep_wake_lifecycle_auth_and_503_gating() {
    let cfg = ServeOpsConfig {
        api_key: Some("sk-sleep-key".to_string()),
        ..Default::default()
    };
    let (app, ops) = test_app(cfg);

    // Sleep control endpoints enforce API key auth when enabled.
    for (method, path) in [
        ("POST", "/v1/sleep"),
        ("POST", "/v1/wake"),
        ("GET", "/v1/sleep_status"),
    ] {
        let unauth = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(method)
                    .uri(path)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED, "path={path}");
    }

    // Authenticated POST /v1/sleep succeeds and transitions server to sleeping state.
    let sleep_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/sleep")
                .header(header::AUTHORIZATION, "Bearer sk-sleep-key")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(sleep_resp.status(), StatusCode::OK);
    assert!(ops.is_sleeping());

    // /ready returns 503 with status=sleeping while sleeping.
    let ready_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/ready")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(ready_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    let ready_body = axum::body::to_bytes(ready_resp.into_body(), 4096)
        .await
        .unwrap();
    let ready_json: serde_json::Value = serde_json::from_slice(&ready_body).unwrap();
    assert_eq!(ready_json["status"], "sleeping");
    assert_eq!(ready_json["sleeping"], true);

    // All inference endpoints return 503 + Retry-After while sleeping.
    for path in [
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/embeddings",
        "/v1/responses",
        "/v1/messages",
        "/tokenize",
    ] {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(path)
                    .header(header::AUTHORIZATION, "Bearer sk-sleep-key")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::SERVICE_UNAVAILABLE,
            "expected 503 for sleeping inference path={path}"
        );
        assert_eq!(
            resp.headers().get(header::RETRY_AFTER).unwrap(),
            &HeaderValue::from_static("5")
        );
    }

    // GET /v1/sleep_status remains accessible and reports {"sleeping": true}.
    let status_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/v1/sleep_status")
                .header("x-api-key", "sk-sleep-key")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(status_resp.status(), StatusCode::OK);
    let status_body = axum::body::to_bytes(status_resp.into_body(), 1024)
        .await
        .unwrap();
    let status_json: serde_json::Value = serde_json::from_slice(&status_body).unwrap();
    assert_eq!(status_json["sleeping"], true);

    // POST /v1/wake remains accessible while sleeping and restores 200 on /ready + inference.
    let wake_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/wake")
                .header(header::AUTHORIZATION, "Bearer sk-sleep-key")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(wake_resp.status(), StatusCode::OK);
    assert!(!ops.is_sleeping());

    let ready_after = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/ready")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(ready_after.status(), StatusCode::OK);

    let infer_after = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::AUTHORIZATION, "Bearer sk-sleep-key")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(infer_after.status(), StatusCode::OK);
}

#[tokio::test]
async fn test_w3c_traceparent_x_trace_id_and_otel_span_export() {
    use crate::otel::{encode_otlp_resource_spans, parse_traceparent};

    let metrics = Arc::new(ServeMetrics::new());
    let (exporter, mut rx) = OtelExporter::with_channel(2);
    let ops = Arc::new(OpsState::with_otel(
        ServeOpsConfig::default(),
        metrics,
        exporter,
    ));
    let router = Router::new().route(
        "/v1/chat/completions",
        post(|| async { (StatusCode::OK, Json(json!({"ok": true}))) }),
    );
    let app = apply_ops_layers(router, Arc::clone(&ops));

    let incoming_tp = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(&TRACEPARENT, incoming_tp)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // Response echoes x-trace-id and valid W3C traceparent preserving trace_id.
    let x_tid = resp
        .headers()
        .get(&X_TRACE_ID)
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();
    assert_eq!(x_tid, "4bf92f3577b34da6a3ce929d0e0e4736");
    let out_tp = resp.headers().get(&TRACEPARENT).unwrap().to_str().unwrap();
    let (out_tid, out_sid, out_flags) = parse_traceparent(out_tp).unwrap();
    assert_eq!(out_tid, x_tid);
    assert_ne!(out_sid, "00f067aa0ba902b7");
    assert_eq!(out_flags, 1);

    // Second request without traceparent generates fresh W3C traceparent + x-trace-id.
    let resp2 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp2.status(), StatusCode::OK);
    let fresh_tid = resp2.headers().get(&X_TRACE_ID).unwrap().to_str().unwrap();
    assert_eq!(fresh_tid.len(), 32);
    assert_ne!(fresh_tid, x_tid);

    // Third request overflows bounded capacity=2 channel cleanly without panicking.
    let resp3 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp3.status(), StatusCode::OK);
    assert_eq!(ops.otel.enqueued_spans(), 2);
    assert_eq!(ops.otel.dropped_spans(), 1);

    // Verify first captured span serializes cleanly as valid OTLP JSON.
    let span1 = rx.try_recv().unwrap();
    assert_eq!(span1.trace_id, x_tid);
    assert_eq!(span1.parent_span_id.as_deref(), Some("00f067aa0ba902b7"));
    assert_eq!(span1.status_code, 200);
    let otlp = encode_otlp_resource_spans("onecat-serve-test", &[span1]);
    assert_eq!(
        otlp["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["traceId"],
        "4bf92f3577b34da6a3ce929d0e0e4736"
    );
}

#[tokio::test]
async fn test_sse_otel_span_deferred_until_stream_completion_with_stage_timings() {
    use std::convert::Infallible;

    use axum::Extension;
    use axum::response::sse::{Event, Sse};

    let metrics = Arc::new(ServeMetrics::new());
    let (exporter, mut rx) = OtelExporter::with_channel(4);
    let ops = Arc::new(OpsState::with_otel(
        ServeOpsConfig::default(),
        metrics,
        exporter,
    ));
    let router = Router::new().route(
        "/v1/chat/completions",
        post(
            |ext_span: Option<Extension<ActiveRequestSpan>>| async move {
                let span = ext_span.map_or_else(ActiveRequestSpan::disabled, |Extension(s)| s);
                span.record_tokenize(Duration::from_micros(350));
                span.record_vision_decode(Duration::from_micros(900));
                let s = stream::unfold((0usize, span), |(step, span)| async move {
                    match step {
                        0 => {
                            span.record_prefill(Duration::from_micros(1500));
                            span.record_tokens(42, 1);
                            Some((
                                Ok::<Event, Infallible>(Event::default().data("tok1")),
                                (1, span),
                            ))
                        }
                        1 => {
                            span.record_decode(Duration::from_micros(2200));
                            span.record_tokens(42, 2);
                            Some((
                                Ok::<Event, Infallible>(Event::default().data("[DONE]")),
                                (2, span),
                            ))
                        }
                        _ => None,
                    }
                });
                Sse::new(s).into_response()
            },
        ),
    );
    let app = apply_ops_layers(router, Arc::clone(&ops));

    let resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    // SSE span MUST NOT close before the stream actually finishes!
    assert_eq!(ops.otel.enqueued_spans(), 0);
    assert!(rx.try_recv().is_err());

    let body = axum::body::to_bytes(resp.into_body(), 4096).await.unwrap();
    let body_str = String::from_utf8(body.to_vec()).unwrap();
    assert!(body_str.contains("tok1") && body_str.contains("[DONE]"));

    assert_eq!(ops.otel.enqueued_spans(), 1);
    let span = rx.try_recv().unwrap();
    assert_eq!(span.tokenize_us, 350);
    assert_eq!(span.vision_decode_us, 900);
    assert_eq!(span.prefill_us, 1500);
    assert_eq!(span.decode_us, 2200);
    assert_eq!(span.prompt_tokens, 42);
    assert_eq!(span.completion_tokens, 2);
    assert_eq!(span.status_code, 200);
}

#[tokio::test]
async fn cors_preflight_bypasses_auth_and_attaches_headers() {
    let ops = Arc::new(OpsState::new(
        ServeOpsConfig {
            api_key: Some("secret-key".to_string()),
            ..ServeOpsConfig::default()
        },
        Arc::new(ServeMetrics::new()),
    ));
    let router = Router::new().route("/v1/chat/completions", post(|| async { StatusCode::OK }));
    let app = apply_ops_layers(router, Arc::clone(&ops));

    let preflight = app
        .clone()
        .oneshot(
            Request::builder()
                .method("OPTIONS")
                .uri("/v1/chat/completions")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(preflight.status(), StatusCode::NO_CONTENT);
    assert_eq!(
        preflight
            .headers()
            .get("access-control-allow-origin")
            .unwrap(),
        "*"
    );
    assert!(
        preflight
            .headers()
            .get("access-control-allow-headers")
            .unwrap()
            .to_str()
            .unwrap()
            .contains("Anthropic-Version")
    );

    let authed = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer secret-key")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(authed.status(), StatusCode::OK);
    assert_eq!(
        authed.headers().get("access-control-allow-origin").unwrap(),
        "*"
    );
}

#[tokio::test]
async fn force_shutdown_terminates_hung_sse_and_empty_api_key_disables_auth() {
    use std::convert::Infallible;

    use axum::response::sse::{Event, Sse};

    let ops = Arc::new(OpsState::new(
        ServeOpsConfig {
            api_key: Some("   ".to_string()),
            drain_timeout_secs: 0,
            ..ServeOpsConfig::default()
        },
        Arc::new(ServeMetrics::new()),
    ));
    assert!(ops.config.api_key.is_none());

    let router = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            let hung = futures::stream::pending::<Result<Event, Infallible>>();
            Sse::new(hung).into_response()
        }),
    );
    let app = apply_ops_layers(router, Arc::clone(&ops));

    let resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(ops.inflight(), 1);

    ops.begin_drain();
    ops.wait_for_drain().await;

    let body = tokio::time::timeout(
        Duration::from_secs(2),
        axum::body::to_bytes(resp.into_body(), 1024),
    )
    .await
    .expect("hung SSE stream must terminate on forced shutdown")
    .unwrap();
    assert!(body.is_empty());
    assert_eq!(ops.inflight(), 0);
}
