// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — HTTP/SSE streaming proxy handlers for the Prefix-Aware DP Router.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{HeaderName, HeaderValue, Method, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures::future::join_all;
use futures::stream::{self, StreamExt};
use serde_json::{Value, json};
use tokio::time::MissedTickBehavior;
use tracing::{debug, warn};
use uuid::Uuid;

use crate::openai_types::openai_error;
use crate::ops_middleware::{X_REQUEST_ID, validate_api_key_headers};
use crate::router::{
    PrefixAwareRouter, RADIX_DIGEST_HEARTBEAT_MS, RadixDigestResponse, WorkerInflightGuard,
    WorkerTelemetry, add_worker_handler, delete_worker_handler, list_workers_handler,
    parse_worker_status_json,
};

static X_ONECAT_WORKER: HeaderName = HeaderName::from_static("x-onecat-worker");
const RADIX_DIGEST_POLL_TIMEOUT_MS: u64 = 400;

/// Polls `GET /v1/radix_digest` and `GET /v1/1cat/status` concurrently across all healthy active
/// backend workers, refreshing authoritative L1+L2 `hot_hashes` and live KV/queue telemetry.
pub async fn poll_radix_digests_once(state: &PrefixAwareRouter) {
    let api_key = state.config().api_key.as_deref();
    let snapshot = state.workers();
    let futs = snapshot
        .into_iter()
        .filter(|w| w.is_healthy() && !w.is_draining())
        .map(|w| {
            let worker_url = w.url.clone();
            let digest_url = format!("{}/v1/radix_digest", w.url);
            let status_url = format!("{}/v1/1cat/status", w.url);
            let mut digest_rb = state
                .client()
                .get(&digest_url)
                .timeout(Duration::from_millis(RADIX_DIGEST_POLL_TIMEOUT_MS));
            let mut status_rb = state
                .client()
                .get(&status_url)
                .timeout(Duration::from_millis(RADIX_DIGEST_POLL_TIMEOUT_MS));
            if let Some(k) = api_key {
                digest_rb = digest_rb.bearer_auth(k);
                status_rb = status_rb.bearer_auth(k);
            }
            async move {
                let digest_fut = async move {
                    let resp = match digest_rb.send().await {
                        Ok(r) => r,
                        Err(e) => {
                            warn!(worker = %digest_url, error = %e, "radix_digest poll request failed");
                            return None;
                        }
                    };
                    if !resp.status().is_success() {
                        warn!(
                            worker = %digest_url,
                            status = resp.status().as_u16(),
                            "radix_digest poll returned non-2xx status"
                        );
                        return None;
                    }
                    match resp.json::<RadixDigestResponse>().await {
                        Ok(digest) => Some(digest),
                        Err(e) => {
                            warn!(worker = %digest_url, error = %e, "radix_digest poll returned invalid JSON");
                            None
                        }
                    }
                };
                let status_fut = async move {
                    let resp = match status_rb.send().await {
                        Ok(r) if r.status().is_success() => r,
                        Ok(r) => {
                            debug!(
                                worker = %status_url,
                                status = r.status().as_u16(),
                                "worker status telemetry unavailable; keeping previous telemetry"
                            );
                            return None;
                        }
                        Err(e) => {
                            debug!(
                                worker = %status_url,
                                error = %e,
                                "worker status telemetry poll failed; keeping previous telemetry"
                            );
                            return None;
                        }
                    };
                    match resp.json::<Value>().await {
                        Ok(val) => parse_worker_status_json(&val),
                        Err(e) => {
                            debug!(worker = %status_url, error = %e, "worker status telemetry invalid JSON");
                            None
                        }
                    }
                };
                let (digest, telemetry): (Option<RadixDigestResponse>, Option<WorkerTelemetry>) =
                    tokio::join!(digest_fut, status_fut);
                (worker_url, digest, telemetry)
            }
        });
    for (worker_url, digest, telemetry) in join_all(futs).await {
        if let Some(d) = digest {
            state.apply_worker_radix_digest_by_url(&worker_url, d);
        }
        if let Some(t) = telemetry {
            state.update_worker_telemetry_by_url(&worker_url, t);
        }
    }
}

/// Spawns the background 500ms heartbeat task polling `GET /v1/radix_digest` on healthy workers.
pub fn spawn_radix_digest_heartbeat(state: Arc<PrefixAwareRouter>) -> tokio::task::JoinHandle<()> {
    spawn_radix_digest_heartbeat_with_interval(
        state,
        Duration::from_millis(RADIX_DIGEST_HEARTBEAT_MS),
    )
}

/// Spawns the radix digest heartbeat task with an explicit polling interval (for tests/tuning).
pub fn spawn_radix_digest_heartbeat_with_interval(
    state: Arc<PrefixAwareRouter>,
    interval: Duration,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(interval.max(Duration::from_millis(10)));
        tick.set_missed_tick_behavior(MissedTickBehavior::Skip);
        loop {
            tick.tick().await;
            if state.is_draining() {
                break;
            }
            poll_radix_digests_once(&state).await;
        }
    })
}

/// Builds the Axum HTTP router for `onecat router`.
pub fn build_dp_router(state: Arc<PrefixAwareRouter>) -> Router {
    let max_body = state.config().max_body_bytes.max(1024);
    Router::new()
        .route("/health", get(router_health_handler))
        .route("/ready", get(router_ready_handler))
        .route("/metrics", get(router_metrics_handler))
        .route("/v1/radix_digest", get(router_radix_digest_handler))
        .route(
            "/v1/router/workers",
            get(list_workers_handler)
                .post(add_worker_handler)
                .delete(delete_worker_handler),
        )
        .route("/v1/models", get(proxy_models_handler))
        .route("/v1/chat/completions", post(proxy_inference_handler))
        .route("/v1/completions", post(proxy_inference_handler))
        .route("/v1/embeddings", post(proxy_embeddings_handler))
        .route("/v1/responses", post(proxy_inference_handler))
        .route("/v1/messages", post(proxy_inference_handler))
        .route("/v1/messages/count_tokens", post(proxy_tokenize_handler))
        .route("/tokenize", post(proxy_tokenize_handler))
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            router_auth_and_req_id_middleware,
        ))
        .layer(DefaultBodyLimit::max(max_body))
        .with_state(state)
}

async fn router_auth_and_req_id_middleware(
    State(state): State<Arc<PrefixAwareRouter>>,
    mut req: Request,
    next: Next,
) -> Response {
    let path = req.uri().path().to_string();
    let req_id = req
        .headers()
        .get(&X_REQUEST_ID)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty() && s.len() <= 128)
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| format!("rtr-{}", Uuid::new_v4().simple()));
    if let Ok(hv) = HeaderValue::from_str(&req_id) {
        req.headers_mut().insert(X_REQUEST_ID.clone(), hv);
    }

    let exempt = matches!(
        path.as_str(),
        "/health" | "/ready" | "/metrics" | "/v1/radix_digest"
    );
    if path == "/v1/router/workers"
        && matches!(*req.method(), Method::POST | Method::DELETE)
        && state.config().api_key.is_none()
    {
        let mut resp = openai_error(
            StatusCode::FORBIDDEN,
            "permission_error",
            "Worker changes require a configured router API key",
        );
        if let Ok(hv) = HeaderValue::from_str(&req_id) {
            resp.headers_mut().insert(X_REQUEST_ID.clone(), hv);
        }
        return resp;
    }
    if !exempt
        && let Some(ref expected) = state.config().api_key
        && !validate_api_key_headers(req.headers(), expected)
    {
        let mut resp = openai_error(
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            "Invalid or missing API key",
        );
        resp.headers_mut()
            .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
        if let Ok(hv) = HeaderValue::from_str(&req_id) {
            resp.headers_mut().insert(X_REQUEST_ID.clone(), hv);
        }
        return resp;
    }

    let mut resp = next.run(req).await;
    if let Ok(hv) = HeaderValue::from_str(&req_id) {
        resp.headers_mut().insert(X_REQUEST_ID.clone(), hv);
    }
    resp
}

async fn router_health_handler(State(state): State<Arc<PrefixAwareRouter>>) -> Json<Value> {
    let worker_list: Vec<Value> = state
        .workers()
        .iter()
        .map(|w| {
            json!({
                "url": w.url,
                "healthy": w.is_healthy(),
                "draining": w.is_draining(),
                "in_flight": w.in_flight(),
                "kv_usage_ratio": w.kv_usage_ratio(),
                "waiting_requests": w.waiting_requests(),
                "running_requests": w.running_requests(),
                "total_routed": w.total_routed(),
                "prefix_hits": w.prefix_hits(),
                "l1_blocks": w.l1_blocks(),
                "l2_blocks": w.l2_blocks(),
                "digest_active": w.has_authoritative_digest(),
            })
        })
        .collect();
    Json(json!({
        "status": if state.healthy_worker_count() > 0 { "ok" } else { "degraded" },
        "healthy_workers": state.healthy_worker_count(),
        "total_workers": state.worker_count(),
        "balance_threshold": state.config().balance_threshold,
        "hash_kind": state.hash_kind(),
        "workers": worker_list,
    }))
}

async fn router_radix_digest_handler(State(state): State<Arc<PrefixAwareRouter>>) -> Json<Value> {
    let workers: Vec<RadixDigestResponse> = state
        .workers()
        .iter()
        .map(|w| w.digest_snapshot())
        .collect();
    Json(json!({ "workers": workers }))
}

async fn router_ready_handler(State(state): State<Arc<PrefixAwareRouter>>) -> Response {
    let healthy = state.healthy_worker_count();
    let ready = !state.is_draining() && healthy > 0;
    let status = if ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (
        status,
        Json(json!({
            "status": if ready { "ready" } else { "not_ready" },
            "ready": ready,
            "healthy_workers": healthy,
            "total_workers": state.worker_count(),
        })),
    )
        .into_response()
}

async fn router_metrics_handler(State(state): State<Arc<PrefixAwareRouter>>) -> Response {
    let body = state.render_prometheus();
    let mut resp = (StatusCode::OK, body).into_response();
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
    );
    resp
}

async fn proxy_models_handler(
    State(state): State<Arc<PrefixAwareRouter>>,
    req: Request,
) -> Response {
    let path_q = req
        .uri()
        .path_and_query()
        .map(|pq| pq.as_str().to_string())
        .unwrap_or_else(|| "/v1/models".to_string());
    let auth_hdr = req.headers().get(header::AUTHORIZATION).cloned();
    let api_key_hdr = req.headers().get("x-api-key").cloned();
    let req_id_hdr = req.headers().get(&X_REQUEST_ID).cloned();

    for w in state.workers() {
        if !w.is_healthy() || w.is_draining() {
            continue;
        }
        let target = format!("{}{}", w.url, path_q);
        let mut rb = state
            .client()
            .request(Method::GET, &target)
            .timeout(Duration::from_secs(10));
        if let Some(ref a) = auth_hdr {
            rb = rb.header(header::AUTHORIZATION, a.clone());
        } else if api_key_hdr.is_none()
            && let Some(ref k) = state.config().api_key
        {
            rb = rb.bearer_auth(k);
        }
        if let Some(ref ak) = api_key_hdr {
            rb = rb.header("x-api-key", ak.clone());
        }
        if let Some(ref rid) = req_id_hdr {
            rb = rb.header(X_REQUEST_ID.clone(), rid.clone());
        }
        if let Ok(upstream) = rb.send().await {
            let status = upstream.status();
            let content_type = upstream.headers().get(header::CONTENT_TYPE).cloned();
            if let Ok(bytes) = upstream.bytes().await {
                let mut resp = (status, bytes).into_response();
                if let Some(ct) = content_type {
                    resp.headers_mut().insert(header::CONTENT_TYPE, ct);
                }
                if let Ok(hv) = HeaderValue::from_str(&w.url) {
                    resp.headers_mut().insert(X_ONECAT_WORKER.clone(), hv);
                }
                return resp;
            }
        } else {
            state.record_probe_for_worker(&w, false, false);
        }
    }
    state.record_rejected_503();
    openai_error(
        StatusCode::SERVICE_UNAVAILABLE,
        "service_unavailable",
        "No healthy backend workers available",
    )
}

async fn proxy_tokenize_handler(
    State(state): State<Arc<PrefixAwareRouter>>,
    req: Request,
) -> Response {
    proxy_post_with_affinity(state, req, false).await
}

async fn proxy_embeddings_handler(
    State(state): State<Arc<PrefixAwareRouter>>,
    req: Request,
) -> Response {
    proxy_post_with_affinity(state, req, false).await
}

async fn proxy_inference_handler(
    State(state): State<Arc<PrefixAwareRouter>>,
    req: Request,
) -> Response {
    proxy_post_with_affinity(state, req, true).await
}

async fn proxy_post_with_affinity(
    state: Arc<PrefixAwareRouter>,
    req: Request,
    use_prefix_affinity: bool,
) -> Response {
    state.requests_total().fetch_add(1, Ordering::Relaxed);
    let path_q = req
        .uri()
        .path_and_query()
        .map(|pq| pq.as_str().to_string())
        .unwrap_or_else(|| "/v1/chat/completions".to_string());
    let headers = req.headers().clone();
    let max_body = state.config().max_body_bytes.max(1024);
    let body_bytes: Bytes = match axum::body::to_bytes(req.into_body(), max_body).await {
        Ok(b) => b,
        Err(e) => {
            return openai_error(
                StatusCode::PAYLOAD_TOO_LARGE,
                "invalid_request_error",
                format!("failed to read request body: {e}"),
            );
        }
    };

    let chunks = if use_prefix_affinity {
        state.extract_request_hashes(&body_bytes)
    } else {
        Vec::new()
    };

    let mut excluded_urls: Vec<String> = Vec::new();
    let max_attempts = state.worker_count().clamp(1, 3);
    let timeout = Duration::from_secs(state.config().request_timeout_secs.max(1));

    for _attempt in 0..max_attempts {
        let Some(selected) = state.select_worker_excluding_urls(&chunks, &excluded_urls) else {
            break;
        };
        let target = format!("{}{}", selected.guard.worker_url(), path_q);
        let mut rb = state
            .client()
            .post(&target)
            .header(header::CONTENT_TYPE, "application/json")
            .body(body_bytes.clone());
        let api_key_hdr = headers.get("x-api-key");
        if let Some(auth) = headers.get(header::AUTHORIZATION) {
            rb = rb.header(header::AUTHORIZATION, auth.clone());
        } else if api_key_hdr.is_none()
            && let Some(ref k) = state.config().api_key
        {
            rb = rb.bearer_auth(k);
        }
        if let Some(ak) = api_key_hdr {
            rb = rb.header("x-api-key", ak.clone());
        }
        if let Some(rid) = headers.get(&X_REQUEST_ID) {
            rb = rb.header(X_REQUEST_ID.clone(), rid.clone());
        }

        match tokio::time::timeout(timeout, rb.send()).await {
            Ok(Ok(upstream)) => {
                if upstream.status() == StatusCode::SERVICE_UNAVAILABLE {
                    state.record_probe_for_worker(selected.guard.worker_slot(), false, true);
                    excluded_urls.push(selected.guard.worker_url().to_string());
                    continue;
                }
                if use_prefix_affinity && upstream.status().is_success() {
                    selected.commit_prefix(&chunks);
                }
                return stream_upstream_response(
                    upstream,
                    selected.guard,
                    state.subscribe_force_shutdown(),
                );
            }
            Ok(Err(e)) => {
                warn!(
                    worker = selected.guard.worker_url(),
                    error = %e,
                    "upstream worker request failed; failing over if healthy peer exists"
                );
                state.record_probe_for_worker(selected.guard.worker_slot(), false, false);
                excluded_urls.push(selected.guard.worker_url().to_string());
            }
            Err(_) => {
                return openai_error(
                    StatusCode::GATEWAY_TIMEOUT,
                    "timeout_error",
                    format!(
                        "upstream worker timed out after {}s",
                        state.config().request_timeout_secs
                    ),
                );
            }
        }
    }

    state.record_rejected_503();
    openai_error(
        StatusCode::SERVICE_UNAVAILABLE,
        "service_unavailable",
        "No healthy backend workers available",
    )
}

fn stream_upstream_response(
    upstream: reqwest::Response,
    guard: WorkerInflightGuard,
    force_rx: tokio::sync::watch::Receiver<bool>,
) -> Response {
    let status = upstream.status();
    let content_type = upstream.headers().get(header::CONTENT_TYPE).cloned();
    let cache_control = upstream.headers().get(header::CACHE_CONTROL).cloned();
    let worker_url = guard.worker_url().to_string();

    let byte_stream = Box::pin(upstream.bytes_stream());
    let guarded = stream::unfold(
        (byte_stream, Some(guard), force_rx),
        |(mut s, g, mut rx)| async move {
            if *rx.borrow() {
                drop(s);
                drop(g);
                return None;
            }
            tokio::select! {
                biased;
                _ = crate::ops_middleware::wait_for_force_shutdown(&mut rx) => {
                    drop(s);
                    drop(g);
                    None
                }
                item = s.next() => match item {
                    Some(Ok(chunk)) => Some((Ok::<Bytes, std::io::Error>(chunk), (s, g, rx))),
                    Some(Err(e)) => Some((Err(std::io::Error::other(e.to_string())), (s, g, rx))),
                    None => {
                        drop(g);
                        None
                    }
                }
            }
        },
    );

    let mut builder = Response::builder().status(status);
    if let Some(ct) = content_type {
        builder = builder.header(header::CONTENT_TYPE, ct);
    }
    if let Some(cc) = cache_control {
        builder = builder.header(header::CACHE_CONTROL, cc);
    }
    if let Ok(hv) = HeaderValue::from_str(&worker_url) {
        builder = builder.header(X_ONECAT_WORKER.clone(), hv);
    }
    builder
        .body(Body::from_stream(guarded))
        .unwrap_or_else(|_| StatusCode::BAD_GATEWAY.into_response())
}
