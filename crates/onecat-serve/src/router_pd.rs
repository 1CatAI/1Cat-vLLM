// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Commercial Disaggregated PD API Router (`onecat router --prefill ... --decode ...`).
//
// Maintains independent prefix-aware & KV-load-aware Prefill and Decode pools with:
// - Background `/ready` health checks & 500ms `/v1/radix_digest` + `/v1/1cat/status` telemetry
// - Dual prefix-aware selection (`P` for Prefill cache hit + queue, `D` for Decode delta-KV hit + load)
// - Transparent `X-Onecat-Pd-Prefill` binding + SSE streaming + automatic Decode failover
// - Unified `/health`, `/ready`, `/metrics`, `/v1/1cat/status`, `/v1/models`, `/v1/messages/count_tokens`,
//   `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`, and `/tokenize`

use std::fmt::Write as _;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use anyhow::{Result, bail};
use axum::body::{Body, Bytes};
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{HeaderValue, Method, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures::future::join_all;
use futures::stream::{self, StreamExt};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tracing::{info, warn};
use uuid::Uuid;

use crate::openai_types::openai_error;
use crate::ops_middleware::{DEFAULT_DRAIN_TIMEOUT_SECS, X_REQUEST_ID, validate_api_key_headers};
use crate::pd_api::{X_ONECAT_PD_DECODE, X_ONECAT_PD_PREFILL};
use crate::router::{
    PrefixAwareRouter, RadixDigestResponse, RouterConfig, WorkerInflightGuard,
    spawn_radix_digest_heartbeat,
};

/// Dual-pool PD disaggregated router unifying `M` Prefill clusters and `N` Decode clusters.
pub struct PdDisaggRouter {
    prefill: Arc<PrefixAwareRouter>,
    decode: Arc<PrefixAwareRouter>,
    config: RouterConfig,
}

impl PdDisaggRouter {
    pub fn new(config: RouterConfig) -> Result<Arc<Self>> {
        if config.prefill_workers.is_empty() {
            bail!("PD router mode requires at least one --prefill worker URL");
        }
        if config.decode_workers.is_empty() {
            bail!("PD router mode requires at least one --decode worker URL");
        }
        let mut p_cfg = config.clone();
        p_cfg.workers = config.prefill_workers.clone();
        let mut d_cfg = config.clone();
        d_cfg.workers = config.decode_workers.clone();
        let prefill = PrefixAwareRouter::new(p_cfg)?;
        let decode = PrefixAwareRouter::new(d_cfg)?;
        Ok(Arc::new(Self {
            prefill,
            decode,
            config,
        }))
    }

    pub fn prefill_pool(&self) -> &Arc<PrefixAwareRouter> {
        &self.prefill
    }

    pub fn decode_pool(&self) -> &Arc<PrefixAwareRouter> {
        &self.decode
    }

    pub fn is_ready(&self) -> bool {
        !self.decode.is_draining()
            && !self.prefill.is_draining()
            && self.prefill.healthy_worker_count() > 0
            && self.decode.healthy_worker_count() > 0
    }
}

/// Builds the Axum HTTP app for disaggregated PD routing (`onecat router --prefill ... --decode ...`).
pub fn build_pd_router(state: Arc<PdDisaggRouter>) -> Router {
    let max_body = state.config.max_body_bytes.max(1024);
    Router::new()
        .route("/health", get(pd_router_health_handler))
        .route("/ready", get(pd_router_ready_handler))
        .route("/metrics", get(pd_router_metrics_handler))
        .route("/v1/1cat/status", get(pd_router_status_handler))
        .route("/v1/radix_digest", get(pd_router_digest_handler))
        .route("/v1/router/workers", get(pd_router_workers_handler))
        .route("/v1/models", get(pd_proxy_models_handler))
        .route("/v1/chat/completions", post(pd_proxy_inference_handler))
        .route("/v1/completions", post(pd_proxy_inference_handler))
        .route("/v1/responses", post(pd_proxy_inference_handler))
        .route("/v1/messages", post(pd_proxy_inference_handler))
        .route(
            "/v1/messages/count_tokens",
            post(pd_proxy_utility_post_handler),
        )
        .route("/v1/embeddings", post(pd_proxy_utility_post_handler))
        .route("/tokenize", post(pd_proxy_utility_post_handler))
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            pd_router_auth_middleware,
        ))
        .layer(DefaultBodyLimit::max(max_body))
        .with_state(state)
}

/// Launches the commercial disaggregated PD router with dual health/digest heartbeats & drain.
pub async fn serve_pd_router(config: RouterConfig) -> Result<()> {
    let state = PdDisaggRouter::new(config.clone())?;
    let interval = Duration::from_secs(config.health_interval_secs.max(1));

    let p_probe = Arc::clone(&state.prefill);
    let d_probe = Arc::clone(&state.decode);
    let probe_handle = tokio::spawn(async move {
        let mut tick = tokio::time::interval(interval);
        loop {
            tick.tick().await;
            tokio::join!(p_probe.probe_once(), d_probe.probe_once());
        }
    });
    let p_digest = spawn_radix_digest_heartbeat(Arc::clone(&state.prefill));
    let d_digest = spawn_radix_digest_heartbeat(Arc::clone(&state.decode));

    let app = build_pd_router(Arc::clone(&state));
    let listener = TcpListener::bind((config.host.as_str(), config.port)).await?;
    let addr = listener.local_addr()?;
    info!(
        %addr,
        prefill_workers = ?config.prefill_workers,
        decode_workers = ?config.decode_workers,
        hash_kind = state.decode.hash_kind(),
        version = env!("CARGO_PKG_VERSION"),
        "1Cat-vLLM PD-Disaggregated API Router listening"
    );
    println!(
        concat!(
            "[1Cat-vLLM ",
            env!("CARGO_PKG_VERSION"),
            " PD-ROUTER] listening on http://{} (prefill={}, decode={}, hash_kind={})"
        ),
        addr,
        config.prefill_workers.len(),
        config.decode_workers.len(),
        state.decode.hash_kind(),
    );

    let drain_state = Arc::clone(&state);
    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            crate::router::router_shutdown_signal().await;
            drain_state.prefill.set_draining(true);
            drain_state.decode.set_draining(true);
            info!("PD router draining; stopping accept loop");
            let deadline =
                tokio::time::Instant::now() + Duration::from_secs(DEFAULT_DRAIN_TIMEOUT_SECS);
            while drain_state.decode.total_in_flight() > 0 && tokio::time::Instant::now() < deadline
            {
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            if drain_state.decode.total_in_flight() > 0 {
                warn!(
                    remaining = drain_state.decode.total_in_flight(),
                    "PD router drain timeout elapsed; forcing active streams closed"
                );
                drain_state.decode.trigger_force_shutdown();
                drain_state.prefill.trigger_force_shutdown();
            }
        })
        .await?;
    probe_handle.abort();
    p_digest.abort();
    d_digest.abort();
    Ok(())
}

async fn pd_router_auth_middleware(
    State(state): State<Arc<PdDisaggRouter>>,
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
        .unwrap_or_else(|| format!("pdr-{}", Uuid::new_v4().simple()));
    if let Ok(hv) = HeaderValue::from_str(&req_id) {
        req.headers_mut().insert(X_REQUEST_ID.clone(), hv);
    }

    let exempt = matches!(
        path.as_str(),
        "/health" | "/ready" | "/metrics" | "/v1/radix_digest"
    );
    if !exempt
        && let Some(ref expected) = state.config.api_key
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

fn pool_health_json(pool: &PrefixAwareRouter) -> Value {
    let workers: Vec<Value> = pool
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
            })
        })
        .collect();
    json!({
        "healthy_workers": pool.healthy_worker_count(),
        "total_workers": pool.worker_count(),
        "workers": workers,
    })
}

async fn pd_router_health_handler(State(state): State<Arc<PdDisaggRouter>>) -> Json<Value> {
    Json(json!({
        "status": if state.is_ready() { "ok" } else { "degraded" },
        "mode": "pd_disaggregated",
        "hash_kind": state.decode.hash_kind(),
        "prefill": pool_health_json(&state.prefill),
        "decode": pool_health_json(&state.decode),
    }))
}

async fn pd_router_ready_handler(State(state): State<Arc<PdDisaggRouter>>) -> Response {
    let ready = state.is_ready();
    let code = if ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (
        code,
        Json(json!({
            "status": if ready { "ready" } else { "not_ready" },
            "ready": ready,
            "mode": "pd_disaggregated",
            "healthy_prefill": state.prefill.healthy_worker_count(),
            "total_prefill": state.prefill.worker_count(),
            "healthy_decode": state.decode.healthy_worker_count(),
            "total_decode": state.decode.worker_count(),
        })),
    )
        .into_response()
}

async fn pd_router_metrics_handler(State(state): State<Arc<PdDisaggRouter>>) -> Response {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "onecat_pd_router_prefill_healthy {}\n\
         onecat_pd_router_decode_healthy {}\n\
         onecat_pd_router_requests_total {}",
        state.prefill.healthy_worker_count(),
        state.decode.healthy_worker_count(),
        state.decode.requests_total().load(Ordering::Relaxed),
    );
    for (role, pool) in [("prefill", &state.prefill), ("decode", &state.decode)] {
        for w in pool.workers() {
            let _ = writeln!(
                out,
                "onecat_pd_router_worker_inflight{{role=\"{role}\",worker=\"{}\"}} {}\n\
                 onecat_pd_router_worker_routed_total{{role=\"{role}\",worker=\"{}\"}} {}\n\
                 onecat_pd_router_worker_prefix_hits_total{{role=\"{role}\",worker=\"{}\"}} {}\n\
                 onecat_pd_router_worker_kv_usage_ratio{{role=\"{role}\",worker=\"{}\"}} {:.4}",
                w.url,
                w.in_flight(),
                w.url,
                w.total_routed(),
                w.url,
                w.prefix_hits(),
                w.url,
                w.kv_usage_ratio(),
            );
        }
    }
    let mut resp = (StatusCode::OK, out).into_response();
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
    );
    resp
}

async fn pd_router_digest_handler(State(state): State<Arc<PdDisaggRouter>>) -> Json<Value> {
    let p: Vec<RadixDigestResponse> = state
        .prefill
        .workers()
        .iter()
        .map(|w| w.digest_snapshot())
        .collect();
    let d: Vec<RadixDigestResponse> = state
        .decode
        .workers()
        .iter()
        .map(|w| w.digest_snapshot())
        .collect();
    Json(json!({ "mode": "pd_disaggregated", "prefill": p, "decode": d }))
}

async fn pd_router_workers_handler(State(state): State<Arc<PdDisaggRouter>>) -> Json<Value> {
    Json(json!({
        "mode": "pd_disaggregated",
        "prefill": state.prefill.list_workers(),
        "decode": state.decode.list_workers(),
    }))
}

async fn fetch_pool_statuses(pool: &PrefixAwareRouter, api_key: Option<&str>) -> Vec<Value> {
    let futs = pool.workers().into_iter().map(|w| {
        let url = format!("{}/v1/1cat/status", w.url);
        let mut rb = pool.client().get(&url).timeout(Duration::from_secs(2));
        if let Some(k) = api_key {
            rb = rb.bearer_auth(k);
        }
        async move {
            let status = match rb.send().await {
                Ok(r) if r.status().is_success() => r.json::<Value>().await.ok(),
                _ => None,
            };
            json!({
                "url": w.url,
                "healthy": w.is_healthy(),
                "status": status,
            })
        }
    });
    join_all(futs).await
}

async fn pd_router_status_handler(State(state): State<Arc<PdDisaggRouter>>) -> Json<Value> {
    let api_key = state.config.api_key.as_deref();
    let (prefill, decode) = tokio::join!(
        fetch_pool_statuses(&state.prefill, api_key),
        fetch_pool_statuses(&state.decode, api_key)
    );
    Json(json!({
        "schema_version": "1cat-status/v1",
        "runtime": "1cat-vllm-v2-pd-router",
        "mode": "pd_disaggregated",
        "ready": state.is_ready(),
        "prefill": prefill,
        "decode": decode,
    }))
}

async fn pd_proxy_models_handler(
    State(state): State<Arc<PdDisaggRouter>>,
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

    for pool in [&state.decode, &state.prefill] {
        for w in pool.workers() {
            if !w.is_healthy() || w.is_draining() {
                continue;
            }
            let target = format!("{}{}", w.url, path_q);
            let mut rb = pool
                .client()
                .request(Method::GET, &target)
                .timeout(Duration::from_secs(10));
            if let Some(ref a) = auth_hdr {
                rb = rb.header(header::AUTHORIZATION, a.clone());
            } else if api_key_hdr.is_none()
                && let Some(ref k) = state.config.api_key
            {
                rb = rb.bearer_auth(k);
            }
            if let Some(ref ak) = api_key_hdr {
                rb = rb.header("x-api-key", ak.clone());
            }
            if let Some(ref rid) = req_id_hdr {
                rb = rb.header(X_REQUEST_ID.clone(), rid.clone());
            }
            if let Ok(up) = rb.send().await {
                let status = up.status();
                let ct = up.headers().get(header::CONTENT_TYPE).cloned();
                if let Ok(bytes) = up.bytes().await {
                    let mut resp = (status, bytes).into_response();
                    if let Some(ct_val) = ct {
                        resp.headers_mut().insert(header::CONTENT_TYPE, ct_val);
                    }
                    return resp;
                }
            }
        }
    }
    openai_error(
        StatusCode::SERVICE_UNAVAILABLE,
        "service_unavailable",
        "No healthy PD backend workers available",
    )
}

async fn pd_proxy_utility_post_handler(
    State(state): State<Arc<PdDisaggRouter>>,
    req: Request,
) -> Response {
    proxy_pd_post(state, req, false).await
}

async fn pd_proxy_inference_handler(
    State(state): State<Arc<PdDisaggRouter>>,
    req: Request,
) -> Response {
    proxy_pd_post(state, req, true).await
}

async fn proxy_pd_post(state: Arc<PdDisaggRouter>, req: Request, is_inference: bool) -> Response {
    state
        .decode
        .requests_total()
        .fetch_add(1, Ordering::Relaxed);
    let path_q = req
        .uri()
        .path_and_query()
        .map(|pq| pq.as_str().to_string())
        .unwrap_or_else(|| "/v1/chat/completions".to_string());
    let headers = req.headers().clone();
    let max_body = state.config.max_body_bytes.max(1024);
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

    let chunks = if is_inference {
        state.decode.extract_request_hashes(&body_bytes)
    } else {
        Vec::new()
    };

    let selected_prefill = if is_inference {
        match state.prefill.select_worker(&chunks, &[]) {
            Some(sel) => Some(sel),
            None => {
                state.prefill.record_rejected_503();
                return openai_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "service_unavailable",
                    "No healthy Prefill cluster available",
                );
            }
        }
    } else {
        None
    };

    let mut excluded_decode: Vec<String> = Vec::new();
    let max_attempts = state.decode.worker_count().clamp(1, 3);
    let timeout = Duration::from_secs(state.config.request_timeout_secs.max(1));

    for _ in 0..max_attempts {
        let Some(sel_decode) = state
            .decode
            .select_worker_excluding_urls(&chunks, &excluded_decode)
        else {
            break;
        };
        let target = format!("{}{}", sel_decode.guard.worker_url(), path_q);
        let mut rb = state
            .decode
            .client()
            .post(&target)
            .header(header::CONTENT_TYPE, "application/json")
            .body(body_bytes.clone());
        let prefill_url_opt = selected_prefill
            .as_ref()
            .map(|p| p.guard.worker_url().to_string());
        if let Some(ref p_url) = prefill_url_opt {
            rb = rb.header(X_ONECAT_PD_PREFILL.clone(), p_url.as_str());
        }
        let api_key_hdr = headers.get("x-api-key");
        if let Some(auth) = headers.get(header::AUTHORIZATION) {
            rb = rb.header(header::AUTHORIZATION, auth.clone());
        } else if api_key_hdr.is_none()
            && let Some(ref k) = state.config.api_key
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
                    state.decode.record_probe_for_worker(
                        sel_decode.guard.worker_slot(),
                        false,
                        true,
                    );
                    excluded_decode.push(sel_decode.guard.worker_url().to_string());
                    continue;
                }
                if is_inference && upstream.status().is_success() {
                    sel_decode.commit_prefix(&chunks);
                    if let Some(ref p) = selected_prefill {
                        p.commit_prefix(&chunks);
                    }
                }
                let prefill_url_hdr = selected_prefill
                    .as_ref()
                    .map(|p| p.guard.worker_url().to_string());
                drop(selected_prefill);
                return stream_pd_response(
                    upstream,
                    sel_decode.guard,
                    prefill_url_hdr,
                    state.decode.subscribe_force_shutdown(),
                );
            }
            Ok(Err(e)) => {
                warn!(
                    decode_worker = sel_decode.guard.worker_url(),
                    error = %e,
                    "PD Decode worker request failed; failing over if healthy peer exists"
                );
                state
                    .decode
                    .record_probe_for_worker(sel_decode.guard.worker_slot(), false, false);
                excluded_decode.push(sel_decode.guard.worker_url().to_string());
            }
            Err(_) => {
                return openai_error(
                    StatusCode::GATEWAY_TIMEOUT,
                    "timeout_error",
                    format!(
                        "PD Decode worker timed out after {}s",
                        state.config.request_timeout_secs
                    ),
                );
            }
        }
    }

    state.decode.record_rejected_503();
    openai_error(
        StatusCode::SERVICE_UNAVAILABLE,
        "service_unavailable",
        "No healthy Decode cluster available",
    )
}

fn stream_pd_response(
    upstream: reqwest::Response,
    decode_guard: WorkerInflightGuard,
    prefill_url: Option<String>,
    force_rx: tokio::sync::watch::Receiver<bool>,
) -> Response {
    let status = upstream.status();
    let content_type = upstream.headers().get(header::CONTENT_TYPE).cloned();
    let cache_control = upstream.headers().get(header::CACHE_CONTROL).cloned();
    let decode_url = decode_guard.worker_url().to_string();

    let byte_stream = Box::pin(upstream.bytes_stream());
    let guarded = stream::unfold(
        (byte_stream, Some(decode_guard), force_rx),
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
    if let Ok(hv) = HeaderValue::from_str(&decode_url) {
        builder = builder.header(X_ONECAT_PD_DECODE.clone(), hv);
    }
    if let Some(p_url) = prefill_url
        && let Ok(hv) = HeaderValue::from_str(&p_url)
    {
        builder = builder.header(X_ONECAT_PD_PREFILL.clone(), hv);
    }
    builder
        .body(Body::from_stream(guarded))
        .unwrap_or_else(|_| StatusCode::BAD_GATEWAY.into_response())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use tower::ServiceExt;

    #[tokio::test]
    async fn pd_router_tracks_dual_pools_and_readiness() {
        let cfg = RouterConfig {
            prefill_workers: vec!["http://127.0.0.1:18101".to_string()],
            decode_workers: vec!["http://127.0.0.1:18102".to_string()],
            ..RouterConfig::default()
        };
        let state = PdDisaggRouter::new(cfg).unwrap();
        assert!(state.is_ready());

        // Marking Prefill unhealthy flips /ready to 503 even when Decode is healthy!
        state.prefill_pool().set_worker_healthy(0, false);
        assert!(!state.is_ready());
        let app = build_pd_router(Arc::clone(&state));
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/ready")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);

        // Recovering Prefill restores 200 ready!
        state.prefill_pool().set_worker_healthy(0, true);
        let app2 = build_pd_router(Arc::clone(&state));
        let resp2 = app2
            .oneshot(
                Request::builder()
                    .uri("/ready")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp2.status(), StatusCode::OK);
    }
}
