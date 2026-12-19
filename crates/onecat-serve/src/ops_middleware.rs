// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Production ops middleware (Bearer/x-api-key auth, body limit, 429 backpressure,
// request timeout helpers, /ready graceful SIGTERM drain, X-Request-Id & structured tracing).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use axum::Json;
use axum::Router;
use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{HeaderName, HeaderValue, Method, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use futures::stream::{self, StreamExt};
use serde_json::json;
use tokio::sync::{Notify, watch};
use tracing::{info, warn};
use uuid::Uuid;

use crate::media_policy::MediaSecurityPolicy;
use crate::metrics::ServeMetrics;
use crate::openai_types::openai_error;
use crate::otel::{
    ActiveRequestSpan, OtelExporter, RequestSpanRecorder, SpanFinishGuard, TraceContext,
};

pub use crate::otel::{TRACEPARENT, X_TRACE_ID};

/// Header name for request correlation IDs.
pub static X_REQUEST_ID: HeaderName = HeaderName::from_static("x-request-id");
static X_API_KEY: HeaderName = HeaderName::from_static("x-api-key");

/// Default maximum HTTP request payload size (32 MiB).
pub const DEFAULT_MAX_BODY_BYTES: usize = 32 * 1024 * 1024;
/// Default maximum concurrent in-flight/queued requests before HTTP 429 rejection.
pub const DEFAULT_MAX_QUEUE_DEPTH: usize = 256;
/// Default per-request generation timeout (10 minutes).
pub const DEFAULT_REQUEST_TIMEOUT_SECS: u64 = 600;
/// Default graceful drain timeout on SIGTERM/SIGINT (30 seconds).
pub const DEFAULT_DRAIN_TIMEOUT_SECS: u64 = 30;

/// Production serving ops configuration (intentionally separate from `onecat-plan::EngineConfig`).
#[derive(Debug, Clone)]
pub struct ServeOpsConfig {
    pub api_key: Option<String>,
    pub max_body_bytes: usize,
    pub max_queue_depth: usize,
    pub request_timeout_secs: u64,
    pub drain_timeout_secs: u64,
    pub otel_endpoint: Option<String>,
    /// Optional ceiling when a client omits `max_tokens`. `None` uses full remaining context (`max_context - prompt_len`).
    pub default_max_tokens: Option<usize>,
    /// When `true`, force greedy sampling (`temperature=0.0`) when clients omit sampling params instead of reading `generation_config.json`.
    pub default_greedy: bool,
    /// Optional default Jinja chat-template kwargs merged under per-request `chat_template_kwargs` (request wins).
    pub default_chat_template_kwargs: Option<serde_json::Map<String, serde_json::Value>>,
    /// Value for `Access-Control-Allow-Origin` (`Some("*")` by default; `None` disables CORS headers).
    pub cors_allow_origin: Option<String>,
    /// SSRF & `file://` allowlist policy for multimodal media inputs.
    pub media_policy: MediaSecurityPolicy,
    /// Disaggregated PD Prefill peer base URLs used when serving with `--pd-role decode`.
    pub pd_prefill_peers: Vec<String>,
    /// Minimum prompt length (in tokens) to offload to remote Prefill in Decode mode (`0` = all).
    pub pd_min_prompt_tokens: usize,
}

impl Default for ServeOpsConfig {
    fn default() -> Self {
        Self {
            api_key: None,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            max_queue_depth: DEFAULT_MAX_QUEUE_DEPTH,
            request_timeout_secs: DEFAULT_REQUEST_TIMEOUT_SECS,
            drain_timeout_secs: DEFAULT_DRAIN_TIMEOUT_SECS,
            otel_endpoint: None,
            default_max_tokens: None,
            default_greedy: false,
            default_chat_template_kwargs: None,
            cors_allow_origin: Some("*".to_string()),
            media_policy: MediaSecurityPolicy::default(),
            pd_prefill_peers: Vec::new(),
            pd_min_prompt_tokens: 0,
        }
    }
}

/// Shared runtime liveness probe queried on `/ready` and inference admission.
pub type EngineAliveProbe = Arc<dyn Fn() -> bool + Send + Sync>;

/// Shared runtime ops state driving authentication, backpressure, timeouts, sleep, and graceful drain.
#[derive(Clone)]
pub struct OpsState {
    pub config: ServeOpsConfig,
    pub metrics: Arc<ServeMetrics>,
    pub otel: OtelExporter,
    draining: Arc<AtomicBool>,
    sleeping: Arc<AtomicBool>,
    engine_unavailable: Arc<AtomicBool>,
    engine_alive_probe: Option<EngineAliveProbe>,
    drain_notify: Arc<Notify>,
    force_shutdown_tx: Arc<watch::Sender<bool>>,
}

impl OpsState {
    pub fn new(config: ServeOpsConfig, metrics: Arc<ServeMetrics>) -> Self {
        let otel = OtelExporter::from_endpoint(config.otel_endpoint.clone());
        Self::with_otel(config, metrics, otel)
    }

    pub fn with_otel(
        mut config: ServeOpsConfig,
        metrics: Arc<ServeMetrics>,
        otel: OtelExporter,
    ) -> Self {
        config.api_key = config.api_key.filter(|s| !s.trim().is_empty());
        let (force_shutdown_tx, _) = watch::channel(false);
        Self {
            config,
            metrics,
            otel,
            draining: Arc::new(AtomicBool::new(false)),
            sleeping: Arc::new(AtomicBool::new(false)),
            engine_unavailable: Arc::new(AtomicBool::new(false)),
            engine_alive_probe: None,
            drain_notify: Arc::new(Notify::new()),
            force_shutdown_tx: Arc::new(force_shutdown_tx),
        }
    }

    pub fn with_engine_alive_probe(mut self, probe: EngineAliveProbe) -> Self {
        self.engine_alive_probe = Some(probe);
        self
    }

    pub fn set_engine_unavailable(&self, unavailable: bool) {
        self.engine_unavailable
            .store(unavailable, Ordering::Release);
    }

    pub fn is_engine_alive(&self) -> bool {
        !self.engine_unavailable.load(Ordering::Acquire)
            && self.engine_alive_probe.as_ref().is_none_or(|probe| probe())
    }

    pub fn subscribe_force_shutdown(&self) -> watch::Receiver<bool> {
        self.force_shutdown_tx.subscribe()
    }

    pub fn trigger_force_shutdown(&self) {
        let _ = self.force_shutdown_tx.send(true);
    }

    pub fn is_draining(&self) -> bool {
        self.draining.load(Ordering::Acquire)
    }

    pub fn is_sleeping(&self) -> bool {
        self.sleeping.load(Ordering::Acquire)
    }

    pub fn set_sleeping(&self, sleeping: bool) {
        self.sleeping.store(sleeping, Ordering::Release);
    }

    pub fn begin_drain(&self) {
        if !self.draining.swap(true, Ordering::AcqRel) {
            warn!(
                inflight = self.inflight(),
                drain_timeout_secs = self.config.drain_timeout_secs,
                "server entering graceful drain; /ready now returns 503"
            );
        }
    }

    pub fn inflight(&self) -> usize {
        self.metrics.inflight_requests()
    }

    pub fn request_timeout(&self) -> Duration {
        Duration::from_secs(self.config.request_timeout_secs.max(1))
    }

    pub fn drain_timeout(&self) -> Duration {
        Duration::from_secs(self.config.drain_timeout_secs)
    }

    /// Attempts to reserve an admission slot under `max_queue_depth`.
    /// Returns `None` when saturated (caller must reply HTTP 429).
    pub fn try_acquire_slot(&self) -> Option<InflightGuard> {
        let cap = self.config.max_queue_depth.max(1);
        if self.metrics.try_acquire_inflight(cap) {
            Some(InflightGuard {
                metrics: Arc::clone(&self.metrics),
                drain_notify: Arc::clone(&self.drain_notify),
            })
        } else {
            None
        }
    }

    /// Waits until all in-flight requests complete or `drain_timeout_secs` elapses.
    pub async fn wait_for_drain(&self) {
        let deadline = tokio::time::Instant::now() + self.drain_timeout();
        loop {
            let notified = self.drain_notify.notified();
            let remaining = self.inflight();
            if remaining == 0 {
                info!("graceful drain complete (0 in-flight requests)");
                return;
            }
            if tokio::time::timeout_at(deadline, notified).await.is_err() {
                warn!(
                    remaining = self.inflight(),
                    "graceful drain timeout elapsed; forcing shutdown of active streams"
                );
                self.trigger_force_shutdown();
                return;
            }
        }
    }
}

/// RAII admission guard that stays alive for the entire HTTP response (including SSE streams).
pub struct InflightGuard {
    metrics: Arc<ServeMetrics>,
    drain_notify: Arc<Notify>,
}

impl Drop for InflightGuard {
    fn drop(&mut self) {
        let remaining = self.metrics.release_inflight();
        if remaining == 0 {
            self.drain_notify.notify_waiters();
        }
    }
}

/// Applies the full production ops middleware stack to an Axum router:
/// 1. `DefaultBodyLimit` (configurable max payload bytes)
/// 2. `X-Request-Id` propagation/injection + structured `tracing` request log
/// 3. Bearer / `x-api-key` auth (bypassing `/health`, `/ready`, `/metrics`)
/// 4. Drain check (503) + atomic `max_queue_depth` backpressure (429 + `Retry-After: 1`)
pub fn apply_ops_layers(router: Router, ops: Arc<OpsState>) -> Router {
    let max_body = ops.config.max_body_bytes.max(1024);
    router
        .layer(middleware::from_fn_with_state(
            Arc::clone(&ops),
            ops_guard_middleware,
        ))
        .layer(DefaultBodyLimit::max(max_body))
}

/// Resolves the HTTP status code and status label for `/health`:
/// returns `(200, "ok")` while the engine loop is alive, or `(503, "unavailable")`
/// once the inference worker has exited or been marked unavailable.
pub fn health_status(ops: &OpsState) -> (StatusCode, &'static str) {
    if ops.is_engine_alive() {
        (StatusCode::OK, "ok")
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, "unavailable")
    }
}

/// Builds the `/ready` readiness probe response (`200 OK` normally, `503` while draining, unavailable, or sleeping).
pub fn ready_response(ops: &OpsState, model: &str) -> Response {
    let inflight = ops.inflight();
    let sleeping = ops.is_sleeping();
    if ops.is_draining() {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "status": "draining",
                "ready": false,
                "sleeping": sleeping,
                "model": model,
                "inflight": inflight
            })),
        )
            .into_response()
    } else if !ops.is_engine_alive() {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "status": "unavailable",
                "ready": false,
                "sleeping": sleeping,
                "model": model,
                "inflight": inflight
            })),
        )
            .into_response()
    } else if sleeping {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "status": "sleeping",
                "ready": false,
                "sleeping": true,
                "model": model,
                "inflight": inflight
            })),
        )
            .into_response()
    } else {
        (
            StatusCode::OK,
            Json(json!({
                "status": "ready",
                "ready": true,
                "sleeping": false,
                "model": model,
                "inflight": inflight
            })),
        )
            .into_response()
    }
}

/// Standard OpenAI-formatted `504 Gateway Timeout` response for expired generation requests.
pub fn gateway_timeout_error(timeout_secs: u64) -> Response {
    openai_error(
        StatusCode::GATEWAY_TIMEOUT,
        "timeout_error",
        format!("request exceeded configured timeout of {timeout_secs}s"),
    )
}

/// Waits for `SIGTERM` or `SIGINT`, flips `/ready` to `503`, and drains in-flight requests.
pub async fn shutdown_signal_with_drain(ops: Arc<OpsState>) {
    wait_for_os_signal().await;
    ops.begin_drain();
    ops.wait_for_drain().await;
}

async fn wait_for_os_signal() {
    #[cfg(unix)]
    {
        let mut sigterm =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                info!("received SIGINT");
            }
            _ = async {
                if let Some(ref mut s) = sigterm {
                    s.recv().await;
                } else {
                    std::future::pending::<()>().await;
                }
            } => {
                info!("received SIGTERM");
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
        info!("received shutdown signal");
    }
}

fn is_ops_exempt_path(path: &str) -> bool {
    matches!(path, "/health" | "/ready" | "/metrics" | "/v1/radix_digest")
}

fn is_sleep_control_path(path: &str) -> bool {
    matches!(path, "/v1/sleep" | "/v1/wake" | "/v1/sleep_status")
}

fn is_inference_path(path: &str) -> bool {
    matches!(
        path,
        "/v1/chat/completions"
            | "/v1/completions"
            | "/v1/embeddings"
            | "/v1/responses"
            | "/v1/messages"
            | "/tokenize"
    )
}

fn is_lora_control_path(path: &str) -> bool {
    matches!(path, "/v1/load_lora_adapter" | "/v1/unload_lora_adapter")
}

/// Constant-time byte comparison to avoid timing side-channels on API key checks.
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Validates `Authorization: Bearer <key>` or `x-api-key: <key>` against `expected`.
pub fn validate_api_key_headers(headers: &axum::http::HeaderMap, expected: &str) -> bool {
    if let Some(auth_val) = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
    {
        let trimmed = auth_val.trim();
        if let Some((scheme, token)) = trimmed.split_once(' ')
            && scheme.eq_ignore_ascii_case("bearer")
            && constant_time_eq(token.trim().as_bytes(), expected.as_bytes())
        {
            return true;
        }
    }
    if let Some(key_val) = headers.get(&X_API_KEY).and_then(|v| v.to_str().ok())
        && constant_time_eq(key_val.trim().as_bytes(), expected.as_bytes())
    {
        return true;
    }
    false
}

fn extract_or_generate_request_id(headers: &axum::http::HeaderMap) -> String {
    if let Some(raw) = headers.get(&X_REQUEST_ID).and_then(|v| v.to_str().ok()) {
        let trimmed = raw.trim();
        if !trimmed.is_empty()
            && trimmed.len() <= 128
            && trimmed.bytes().all(|b| b.is_ascii_graphic() || b == b' ')
        {
            return trimmed.to_string();
        }
    }
    format!("req-{}", Uuid::new_v4().simple())
}

fn attach_cors_headers(resp: &mut Response, allow_origin: Option<&str>) {
    let Some(origin) = allow_origin.map(str::trim).filter(|s| !s.is_empty()) else {
        return;
    };
    if let Ok(hv) = HeaderValue::from_str(origin) {
        resp.headers_mut()
            .insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, hv);
    }
    resp.headers_mut().insert(
        header::ACCESS_CONTROL_ALLOW_METHODS,
        HeaderValue::from_static("GET, POST, OPTIONS"),
    );
    resp.headers_mut().insert(
        header::ACCESS_CONTROL_ALLOW_HEADERS,
        HeaderValue::from_static(
            "Authorization, Content-Type, X-API-Key, Anthropic-Version, Anthropic-Beta, X-Request-Id",
        ),
    );
    resp.headers_mut().insert(
        header::ACCESS_CONTROL_EXPOSE_HEADERS,
        HeaderValue::from_static("X-Request-Id, X-Trace-Id, Traceparent"),
    );
}

fn attach_trace_headers(resp: &mut Response, req_id: &str, trace_ctx: &TraceContext) {
    if let Ok(hv) = HeaderValue::from_str(req_id) {
        resp.headers_mut().insert(X_REQUEST_ID.clone(), hv);
    }
    trace_ctx.attach_response_headers(resp);
}

fn finish_span(active_span: Option<ActiveRequestSpan>, status: u16) {
    if let Some(span) = active_span {
        span.finish_once(Some(status));
    }
}

fn is_sse_response(resp: &Response) -> bool {
    resp.headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.to_ascii_lowercase().starts_with("text/event-stream"))
}

pub(crate) async fn wait_for_force_shutdown(rx: &mut watch::Receiver<bool>) {
    if rx.wait_for(|&forced| forced).await.is_err() {
        std::future::pending::<()>().await;
    }
}

fn attach_response_guards(
    resp: Response,
    inflight: Option<InflightGuard>,
    span: Option<SpanFinishGuard>,
    force_rx: watch::Receiver<bool>,
) -> Response {
    if inflight.is_none() && span.is_none() {
        return resp;
    }
    let (parts, body) = resp.into_parts();
    let data_stream = Box::pin(body.into_data_stream());
    let guarded = stream::unfold(
        (data_stream, inflight, span, force_rx),
        |(mut s, ig, sg, mut rx)| async move {
            if *rx.borrow() {
                drop(s);
                drop(sg);
                drop(ig);
                return None;
            }
            tokio::select! {
                biased;
                _ = wait_for_force_shutdown(&mut rx) => {
                    drop(s);
                    drop(sg);
                    drop(ig);
                    None
                }
                item = s.next() => match item {
                    Some(chunk) => Some((chunk, (s, ig, sg, rx))),
                    None => {
                        drop(sg);
                        drop(ig);
                        None
                    }
                }
            }
        },
    );
    Response::from_parts(parts, Body::from_stream(guarded))
}

async fn ops_guard_middleware(
    State(ops): State<Arc<OpsState>>,
    mut req: Request,
    next: Next,
) -> Response {
    let start = Instant::now();
    let method = req.method().clone();
    let path = req.uri().path().to_string();
    let req_id = extract_or_generate_request_id(req.headers());
    let trace_ctx = TraceContext::from_headers(req.headers());
    if let Ok(hv) = HeaderValue::from_str(&req_id) {
        req.headers_mut().insert(X_REQUEST_ID.clone(), hv);
    }
    req.extensions_mut().insert(trace_ctx.clone());

    let active_span = if ops.otel.is_enabled() {
        let span = ActiveRequestSpan::new(
            RequestSpanRecorder::start(
                trace_ctx.clone(),
                format!("{method} {path}"),
                method.as_str(),
                path.as_str(),
                req_id.as_str(),
            ),
            ops.otel.clone(),
        );
        req.extensions_mut().insert(span.clone());
        Some(span)
    } else {
        None
    };

    let cors_origin = ops.config.cors_allow_origin.as_deref();

    // 0. CORS preflight (never requires auth or queue admission)
    if method == Method::OPTIONS && cors_origin.is_some() {
        let mut resp = StatusCode::NO_CONTENT.into_response();
        resp.headers_mut().insert(
            header::ACCESS_CONTROL_MAX_AGE,
            HeaderValue::from_static("600"),
        );
        attach_cors_headers(&mut resp, cors_origin);
        attach_trace_headers(&mut resp, &req_id, &trace_ctx);
        finish_span(active_span, StatusCode::NO_CONTENT.as_u16());
        return resp;
    }

    let exempt = is_ops_exempt_path(&path);

    // 1a. Mutating sleep/wake control endpoints require a configured `--api-key` (fail-closed).
    if matches!(path.as_str(), "/v1/sleep" | "/v1/wake")
        && method == Method::POST
        && ops.config.api_key.is_none()
    {
        let mut resp = openai_error(
            StatusCode::FORBIDDEN,
            "permission_error",
            "Sleep/wake control endpoints require a configured --api-key",
        );
        attach_cors_headers(&mut resp, cors_origin);
        attach_trace_headers(&mut resp, &req_id, &trace_ctx);
        finish_span(active_span, resp.status().as_u16());
        return resp;
    }

    // 1. Auth gate (skips /health, /ready, /metrics, /v1/radix_digest)
    if !exempt
        && let Some(ref expected) = ops.config.api_key
        && !validate_api_key_headers(req.headers(), expected)
    {
        ops.metrics.record_auth_failed();
        let mut resp = openai_error(
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            "Invalid or missing API key",
        );
        resp.headers_mut()
            .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
        attach_cors_headers(&mut resp, cors_origin);
        attach_trace_headers(&mut resp, &req_id, &trace_ctx);
        let status = resp.status().as_u16();
        finish_span(active_span, status);
        info!(
            request_id = %req_id,
            trace_id = %trace_ctx.trace_id,
            %method,
            %path,
            status,
            latency_ms = start.elapsed().as_millis() as u64,
            "http request rejected (unauthorized)"
        );
        return resp;
    }

    // 2. Graceful drain, sleep gate & atomic queue backpressure (skips exempt paths)
    // Authenticated Studio probes must observe the queue without occupying a slot.
    let status_probe = matches!(
        path.as_str(),
        "/v1/1cat/status"
            | "/v1/sm70/acceleration"
            | "/v1/internal/pd/handshake"
            | "/v1/internal/pd/send"
            | "/v1/internal/pd/release"
            | "/v1/internal/pd/status"
    );
    let inflight_guard = if exempt {
        None
    } else if ops.is_draining() {
        let mut resp = openai_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_draining",
            "Server is draining for shutdown; retry on another instance",
        );
        resp.headers_mut()
            .insert(header::RETRY_AFTER, HeaderValue::from_static("5"));
        attach_cors_headers(&mut resp, cors_origin);
        attach_trace_headers(&mut resp, &req_id, &trace_ctx);
        let status = resp.status().as_u16();
        finish_span(active_span, status);
        info!(
            request_id = %req_id,
            trace_id = %trace_ctx.trace_id,
            %method,
            %path,
            status,
            latency_ms = start.elapsed().as_millis() as u64,
            "http request rejected (draining)"
        );
        return resp;
    } else if status_probe || is_sleep_control_path(&path) {
        None
    } else if !ops.is_engine_alive() && (is_inference_path(&path) || is_lora_control_path(&path)) {
        let mut resp = openai_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "engine_unavailable",
            "Inference engine is unavailable after a fatal worker error; restart or route to a healthy instance",
        );
        resp.headers_mut()
            .insert(header::RETRY_AFTER, HeaderValue::from_static("5"));
        attach_cors_headers(&mut resp, cors_origin);
        attach_trace_headers(&mut resp, &req_id, &trace_ctx);
        let status = resp.status().as_u16();
        finish_span(active_span, status);
        info!(
            request_id = %req_id,
            trace_id = %trace_ctx.trace_id,
            %method,
            %path,
            status,
            latency_ms = start.elapsed().as_millis() as u64,
            "http request rejected (engine unavailable)"
        );
        return resp;
    } else if ops.is_sleeping() && is_inference_path(&path) {
        let mut resp = openai_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "engine_sleeping",
            "Engine is currently sleeping (GPU weights released); call POST /v1/wake to resume",
        );
        resp.headers_mut()
            .insert(header::RETRY_AFTER, HeaderValue::from_static("5"));
        attach_cors_headers(&mut resp, cors_origin);
        attach_trace_headers(&mut resp, &req_id, &trace_ctx);
        let status = resp.status().as_u16();
        finish_span(active_span, status);
        info!(
            request_id = %req_id,
            trace_id = %trace_ctx.trace_id,
            %method,
            %path,
            status,
            latency_ms = start.elapsed().as_millis() as u64,
            "http request rejected (sleeping)"
        );
        return resp;
    } else {
        match ops.try_acquire_slot() {
            Some(g) => Some(g),
            None => {
                ops.metrics.record_rejected_429();
                let mut resp = openai_error(
                    StatusCode::TOO_MANY_REQUESTS,
                    "rate_limit_exceeded",
                    format!(
                        "Server overloaded: max_queue_depth ({}) reached",
                        ops.config.max_queue_depth
                    ),
                );
                resp.headers_mut()
                    .insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
                attach_cors_headers(&mut resp, cors_origin);
                attach_trace_headers(&mut resp, &req_id, &trace_ctx);
                let status = resp.status().as_u16();
                finish_span(active_span, status);
                info!(
                    request_id = %req_id,
                    trace_id = %trace_ctx.trace_id,
                    %method,
                    %path,
                    status,
                    latency_ms = start.elapsed().as_millis() as u64,
                    "http request rejected (429 backpressure)"
                );
                return resp;
            }
        }
    };

    let mut force_rx = ops.subscribe_force_shutdown();
    let mut resp = tokio::select! {
        biased;
        _ = wait_for_force_shutdown(&mut force_rx) => {
            let mut r = openai_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "server_shutting_down",
                "Server forced shutdown after drain timeout elapsed",
            );
            attach_cors_headers(&mut r, cors_origin);
            attach_trace_headers(&mut r, &req_id, &trace_ctx);
            finish_span(active_span, r.status().as_u16());
            drop(inflight_guard);
            return r;
        }
        r = next.run(req) => r,
    };
    attach_cors_headers(&mut resp, cors_origin);
    attach_trace_headers(&mut resp, &req_id, &trace_ctx);
    let status = resp.status().as_u16();
    let span_guard = if is_sse_response(&resp) {
        active_span.map(|s| SpanFinishGuard::new(s, status))
    } else {
        finish_span(active_span, status);
        None
    };
    let resp = attach_response_guards(resp, inflight_guard, span_guard, force_rx);

    info!(
        request_id = %req_id,
        trace_id = %trace_ctx.trace_id,
        %method,
        %path,
        status,
        inflight = ops.inflight(),
        latency_ms = start.elapsed().as_millis() as u64,
        "http request"
    );
    resp
}

#[cfg(test)]
#[path = "ops_middleware_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "ops_middleware_fault_tests.rs"]
mod fault_tests;
