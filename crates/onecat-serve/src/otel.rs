// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.1.0 — Lightweight Zero-Overhead OpenTelemetry (OTLP/JSON) Request Tracing.
// Supports W3C `traceparent` propagation, `x-trace-id` echo, nanosecond-precision stage timings,
// and bounded non-blocking OTLP/HTTP JSON (`resourceSpans`) export. Disabled = zero allocations.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::http::{HeaderMap, HeaderName, HeaderValue};
use axum::response::Response;
use serde_json::{Map, Value, json};
use tokio::sync::mpsc;
use tracing::debug;
use uuid::Uuid;

/// Standard W3C Trace Context header (`00-<32hex trace_id>-<16hex span_id>-<2hex flags>`).
pub static TRACEPARENT: HeaderName = HeaderName::from_static("traceparent");
/// Response header exposing the active 32-hex W3C trace ID.
pub static X_TRACE_ID: HeaderName = HeaderName::from_static("x-trace-id");

/// Bounded non-blocking channel capacity for OTLP span export.
pub const OTEL_CHANNEL_CAPACITY: usize = 1024;
/// Default OTLP batch flush size.
pub const DEFAULT_OTEL_BATCH_SIZE: usize = 64;
/// Default OTLP batch flush interval in milliseconds.
pub const DEFAULT_OTEL_FLUSH_INTERVAL_MS: u64 = 500;

/// Configuration for lightweight OTLP/HTTP JSON tracing (`endpoint: None` = zero overhead).
#[derive(Debug, Clone)]
pub struct OtelConfig {
    pub endpoint: Option<String>,
    pub service_name: String,
    pub batch_size: usize,
    pub flush_interval_ms: u64,
}

impl Default for OtelConfig {
    fn default() -> Self {
        Self {
            endpoint: None,
            service_name: "onecat-vllm".to_string(),
            batch_size: DEFAULT_OTEL_BATCH_SIZE,
            flush_interval_ms: DEFAULT_OTEL_FLUSH_INTERVAL_MS,
        }
    }
}

/// Active W3C trace context propagated on an HTTP request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceContext {
    pub trace_id: String,
    pub parent_span_id: Option<String>,
    pub span_id: String,
    pub trace_flags: u8,
}

fn is_valid_hex_id(s: &str, expected_len: usize) -> bool {
    s.len() == expected_len
        && s.bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        && s.bytes().any(|b| b != b'0')
}

/// Parses a W3C `traceparent` header value into `(trace_id, parent_span_id, trace_flags)`.
pub fn parse_traceparent(raw: &str) -> Option<(String, String, u8)> {
    let trimmed = raw.trim();
    let mut parts = trimmed.split('-');
    let version = parts.next()?;
    let trace_id = parts.next()?;
    let parent_id = parts.next()?;
    let flags = parts.next()?;

    if version.len() != 2
        || !version
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        || version == "ff"
    {
        return None;
    }
    if version == "00" && parts.next().is_some() {
        return None;
    }
    if !is_valid_hex_id(trace_id, 32) || !is_valid_hex_id(parent_id, 16) {
        return None;
    }
    if flags.len() != 2
        || !flags
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    {
        return None;
    }
    let trace_flags = u8::from_str_radix(flags, 16).ok()?;
    Some((trace_id.to_string(), parent_id.to_string(), trace_flags))
}

fn generate_trace_id() -> String {
    Uuid::new_v4().simple().to_string()
}

fn generate_span_id() -> String {
    let bytes = *Uuid::new_v4().as_bytes();
    let hi = u64::from_be_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ])
    .max(1);
    format!("{hi:016x}")
}

impl TraceContext {
    /// Extracts incoming W3C `traceparent` if valid, otherwise generates a fresh trace context.
    pub fn from_headers(headers: &HeaderMap) -> Self {
        if let Some(raw) = headers.get(&TRACEPARENT).and_then(|v| v.to_str().ok())
            && let Some((trace_id, parent_span_id, trace_flags)) = parse_traceparent(raw)
        {
            return Self {
                trace_id,
                parent_span_id: Some(parent_span_id),
                span_id: generate_span_id(),
                trace_flags,
            };
        }
        Self {
            trace_id: generate_trace_id(),
            parent_span_id: None,
            span_id: generate_span_id(),
            trace_flags: 0x01,
        }
    }

    /// Formats the server span's outgoing W3C `traceparent` header value.
    pub fn to_traceparent(&self) -> String {
        format!(
            "00-{}-{}-{:02x}",
            self.trace_id, self.span_id, self.trace_flags
        )
    }

    /// Echoes W3C `traceparent` and attaches `x-trace-id` to an HTTP response.
    pub fn attach_response_headers(&self, resp: &mut Response) {
        if let Ok(hv) = HeaderValue::from_str(&self.to_traceparent()) {
            resp.headers_mut().insert(TRACEPARENT.clone(), hv);
        }
        if let Ok(hv) = HeaderValue::from_str(&self.trace_id) {
            resp.headers_mut().insert(X_TRACE_ID.clone(), hv);
        }
    }
}

/// Completed immutable request span with microsecond-exposed stage timings for OTLP export.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompletedSpan {
    pub trace_id: String,
    pub span_id: String,
    pub parent_span_id: Option<String>,
    pub name: String,
    pub method: String,
    pub path: String,
    pub request_id: String,
    pub start_time_unix_nano: u64,
    pub end_time_unix_nano: u64,
    pub queued_us: u64,
    pub tokenize_us: u64,
    pub vision_decode_us: u64,
    pub prefill_us: u64,
    pub decode_us: u64,
    pub decode_spec_us: u64,
    pub hicache_dma_us: u64,
    pub total_us: u64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub status_code: u16,
}

/// Nanosecond-precision per-request stage timing recorder.
#[derive(Debug, Clone)]
pub struct RequestSpanRecorder {
    ctx: TraceContext,
    name: String,
    method: String,
    path: String,
    request_id: String,
    start_unix_ns: u64,
    start_instant: Instant,
    queued_ns: u64,
    tokenize_ns: u64,
    vision_decode_ns: u64,
    prefill_ns: u64,
    decode_ns: u64,
    decode_spec_ns: u64,
    hicache_dma_ns: u64,
    prompt_tokens: u64,
    completion_tokens: u64,
    status_code: u16,
}

fn unix_now_nanos() -> u64 {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    u64::try_from(dur.as_nanos()).unwrap_or(u64::MAX)
}

#[inline]
fn ns_to_us(ns: u64) -> u64 {
    ns.div_ceil(1_000)
}

impl RequestSpanRecorder {
    pub fn start(
        ctx: TraceContext,
        name: impl Into<String>,
        method: impl Into<String>,
        path: impl Into<String>,
        request_id: impl Into<String>,
    ) -> Self {
        Self {
            ctx,
            name: name.into(),
            method: method.into(),
            path: path.into(),
            request_id: request_id.into(),
            start_unix_ns: unix_now_nanos(),
            start_instant: Instant::now(),
            queued_ns: 0,
            tokenize_ns: 0,
            vision_decode_ns: 0,
            prefill_ns: 0,
            decode_ns: 0,
            decode_spec_ns: 0,
            hicache_dma_ns: 0,
            prompt_tokens: 0,
            completion_tokens: 0,
            status_code: 200,
        }
    }

    pub fn record_queued(&mut self, duration: Duration) {
        self.queued_ns = self
            .queued_ns
            .saturating_add(u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX));
    }

    pub fn record_tokenize(&mut self, duration: Duration) {
        self.tokenize_ns = self
            .tokenize_ns
            .saturating_add(u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX));
    }

    pub fn record_vision_decode(&mut self, duration: Duration) {
        self.vision_decode_ns = self
            .vision_decode_ns
            .saturating_add(u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX));
    }

    pub fn record_prefill(&mut self, duration: Duration) {
        self.prefill_ns = self
            .prefill_ns
            .saturating_add(u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX));
    }

    pub fn record_decode(&mut self, duration: Duration) {
        self.decode_ns = self
            .decode_ns
            .saturating_add(u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX));
    }

    pub fn record_decode_spec(&mut self, duration: Duration) {
        self.decode_spec_ns = self
            .decode_spec_ns
            .saturating_add(u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX));
    }

    pub fn record_hicache_dma(&mut self, duration: Duration) {
        self.hicache_dma_ns = self
            .hicache_dma_ns
            .saturating_add(u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX));
    }

    pub fn record_tokens(&mut self, prompt_tokens: u64, completion_tokens: u64) {
        self.prompt_tokens = prompt_tokens;
        self.completion_tokens = completion_tokens;
    }

    pub fn set_status_code(&mut self, status_code: u16) {
        self.status_code = status_code;
    }

    pub fn finish(self) -> CompletedSpan {
        let elapsed_ns = u64::try_from(self.start_instant.elapsed().as_nanos()).unwrap_or(u64::MAX);
        CompletedSpan {
            trace_id: self.ctx.trace_id,
            span_id: self.ctx.span_id,
            parent_span_id: self.ctx.parent_span_id,
            name: self.name,
            method: self.method,
            path: self.path,
            request_id: self.request_id,
            start_time_unix_nano: self.start_unix_ns,
            end_time_unix_nano: self.start_unix_ns.saturating_add(elapsed_ns),
            queued_us: ns_to_us(self.queued_ns),
            tokenize_us: ns_to_us(self.tokenize_ns),
            vision_decode_us: ns_to_us(self.vision_decode_ns),
            prefill_us: ns_to_us(self.prefill_ns),
            decode_us: ns_to_us(self.decode_ns),
            decode_spec_us: ns_to_us(self.decode_spec_ns),
            hicache_dma_us: ns_to_us(self.hicache_dma_ns),
            total_us: ns_to_us(elapsed_ns),
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.completion_tokens,
            status_code: self.status_code,
        }
    }
}

struct ActiveRequestSpanInner {
    recorder: Mutex<Option<RequestSpanRecorder>>,
    exporter: OtelExporter,
}

/// Shared handle inserted into Axum request extensions when OTel is enabled (`None` = zero-cost).
#[derive(Clone, Default)]
pub struct ActiveRequestSpan {
    inner: Option<Arc<ActiveRequestSpanInner>>,
}

impl ActiveRequestSpan {
    pub fn disabled() -> Self {
        Self { inner: None }
    }

    pub fn new(recorder: RequestSpanRecorder, exporter: OtelExporter) -> Self {
        Self {
            inner: Some(Arc::new(ActiveRequestSpanInner {
                recorder: Mutex::new(Some(recorder)),
                exporter,
            })),
        }
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.inner.is_some()
    }

    fn with_recorder(&self, f: impl FnOnce(&mut RequestSpanRecorder)) {
        if let Some(ref inner) = self.inner
            && let Ok(mut guard) = inner.recorder.lock()
            && let Some(ref mut rec) = *guard
        {
            f(rec);
        }
    }

    pub fn record_tokenize(&self, duration: Duration) {
        self.with_recorder(|r| r.record_tokenize(duration));
    }

    pub fn record_vision_decode(&self, duration: Duration) {
        self.with_recorder(|r| r.record_vision_decode(duration));
    }

    pub fn record_prefill(&self, duration: Duration) {
        self.with_recorder(|r| r.record_prefill(duration));
    }

    pub fn record_decode(&self, duration: Duration) {
        self.with_recorder(|r| r.record_decode(duration));
    }

    pub fn record_tokens(&self, prompt_tokens: usize, completion_tokens: usize) {
        self.with_recorder(|r| r.record_tokens(prompt_tokens as u64, completion_tokens as u64));
    }

    pub fn finish_once(&self, status_code: Option<u16>) {
        let Some(ref inner) = self.inner else {
            return;
        };
        let completed = inner.recorder.lock().ok().and_then(|mut g| {
            let mut rec = g.take()?;
            if let Some(code) = status_code {
                rec.set_status_code(code);
            }
            Some(rec.finish())
        });
        if let Some(span) = completed {
            inner.exporter.record_span(span);
        }
    }
}

/// RAII guard attached to SSE response bodies so spans close only on stream completion/disconnect.
pub struct SpanFinishGuard {
    span: ActiveRequestSpan,
    status_code: u16,
}

impl SpanFinishGuard {
    pub fn new(span: ActiveRequestSpan, status_code: u16) -> Self {
        Self { span, status_code }
    }
}

impl Drop for SpanFinishGuard {
    fn drop(&mut self) {
        self.span.finish_once(Some(self.status_code));
    }
}

fn otlp_str_attr(key: &str, value: &str) -> Value {
    json!({ "key": key, "value": { "stringValue": value } })
}

fn otlp_int_attr(key: &str, value: u64) -> Value {
    json!({ "key": key, "value": { "intValue": value.to_string() } })
}

/// Serializes completed spans into a valid OTLP/HTTP JSON (`resourceSpans`) payload.
pub fn encode_otlp_resource_spans(service_name: &str, spans: &[CompletedSpan]) -> Value {
    let encoded_spans: Vec<Value> = spans
        .iter()
        .map(|s| {
            let mut obj = Map::new();
            obj.insert("traceId".to_string(), Value::String(s.trace_id.clone()));
            obj.insert("spanId".to_string(), Value::String(s.span_id.clone()));
            if let Some(ref parent) = s.parent_span_id {
                obj.insert("parentSpanId".to_string(), Value::String(parent.clone()));
            }
            obj.insert("name".to_string(), Value::String(s.name.clone()));
            // OTLP SpanKind: 2 = SPAN_KIND_SERVER
            obj.insert("kind".to_string(), json!(2));
            obj.insert(
                "startTimeUnixNano".to_string(),
                Value::String(s.start_time_unix_nano.to_string()),
            );
            obj.insert(
                "endTimeUnixNano".to_string(),
                Value::String(s.end_time_unix_nano.to_string()),
            );
            obj.insert(
                "attributes".to_string(),
                Value::Array(vec![
                    otlp_str_attr("http.method", &s.method),
                    otlp_str_attr("http.target", &s.path),
                    otlp_int_attr("http.status_code", u64::from(s.status_code)),
                    otlp_str_attr("onecat.request_id", &s.request_id),
                    otlp_int_attr("onecat.stage.queued_us", s.queued_us),
                    otlp_int_attr("onecat.stage.tokenize_us", s.tokenize_us),
                    otlp_int_attr("onecat.stage.vision_decode_us", s.vision_decode_us),
                    otlp_int_attr("onecat.stage.prefill_us", s.prefill_us),
                    otlp_int_attr("onecat.stage.decode_us", s.decode_us),
                    otlp_int_attr("onecat.stage.decode_spec_us", s.decode_spec_us),
                    otlp_int_attr("onecat.stage.hicache_dma_us", s.hicache_dma_us),
                    otlp_int_attr("onecat.stage.total_us", s.total_us),
                    otlp_int_attr("gen_ai.usage.input_tokens", s.prompt_tokens),
                    otlp_int_attr("gen_ai.usage.output_tokens", s.completion_tokens),
                ]),
            );
            let status_code = if s.status_code >= 500 { 2 } else { 1 };
            obj.insert("status".to_string(), json!({ "code": status_code }));
            Value::Object(obj)
        })
        .collect();

    json!({
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [
                        otlp_str_attr("service.name", service_name),
                    ]
                },
                "scopeSpans": [
                    {
                        "scope": {
                            "name": "onecat-serve",
                            "version": env!("CARGO_PKG_VERSION"),
                        },
                        "spans": encoded_spans,
                    }
                ]
            }
        ]
    })
}

struct OtelExporterInner {
    tx: mpsc::Sender<CompletedSpan>,
    dropped_spans: AtomicU64,
    enqueued_spans: AtomicU64,
}

/// Non-blocking bounded OTLP/HTTP JSON span exporter (`None` = disabled, zero allocations/tasks).
#[derive(Clone, Default)]
pub struct OtelExporter {
    inner: Option<Arc<OtelExporterInner>>,
}

impl OtelExporter {
    /// Creates a disabled no-op exporter (zero allocations, zero background task).
    pub fn disabled() -> Self {
        Self { inner: None }
    }

    /// Creates an exporter from an optional OTLP/HTTP JSON endpoint URL.
    pub fn from_endpoint(endpoint: Option<String>) -> Self {
        let endpoint = endpoint.filter(|s| !s.trim().is_empty());
        if endpoint.is_none() {
            return Self::disabled();
        }
        Self::new(OtelConfig {
            endpoint,
            ..Default::default()
        })
    }

    /// Creates an exporter from `OtelConfig`, spawning a background flush task only when enabled.
    pub fn new(config: OtelConfig) -> Self {
        let Some(endpoint) = config.endpoint.filter(|s| !s.trim().is_empty()) else {
            return Self::disabled();
        };
        let (tx, rx) = mpsc::channel::<CompletedSpan>(OTEL_CHANNEL_CAPACITY);
        let batch_size = config.batch_size.clamp(1, OTEL_CHANNEL_CAPACITY);
        let flush_interval = Duration::from_millis(config.flush_interval_ms.max(50));
        let service_name = config.service_name;

        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(run_otlp_export_loop(
                endpoint,
                service_name,
                batch_size,
                flush_interval,
                rx,
            ));
        }

        Self {
            inner: Some(Arc::new(OtelExporterInner {
                tx,
                dropped_spans: AtomicU64::new(0),
                enqueued_spans: AtomicU64::new(0),
            })),
        }
    }

    /// Creates a channel-backed exporter for deterministic testing without network I/O.
    pub fn with_channel(capacity: usize) -> (Self, mpsc::Receiver<CompletedSpan>) {
        let (tx, rx) = mpsc::channel::<CompletedSpan>(capacity.max(1));
        let exporter = Self {
            inner: Some(Arc::new(OtelExporterInner {
                tx,
                dropped_spans: AtomicU64::new(0),
                enqueued_spans: AtomicU64::new(0),
            })),
        };
        (exporter, rx)
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.inner.is_some()
    }

    /// Non-blocking bounded enqueue (`try_send`): never awaits, never panics, counts drops on full.
    pub fn record_span(&self, span: CompletedSpan) -> bool {
        let Some(ref inner) = self.inner else {
            return false;
        };
        match inner.tx.try_send(span) {
            Ok(()) => {
                inner.enqueued_spans.fetch_add(1, Ordering::Relaxed);
                true
            }
            Err(_) => {
                inner.dropped_spans.fetch_add(1, Ordering::Relaxed);
                false
            }
        }
    }

    pub fn dropped_spans(&self) -> u64 {
        self.inner
            .as_ref()
            .map_or(0, |i| i.dropped_spans.load(Ordering::Relaxed))
    }

    pub fn enqueued_spans(&self) -> u64 {
        self.inner
            .as_ref()
            .map_or(0, |i| i.enqueued_spans.load(Ordering::Relaxed))
    }
}

async fn run_otlp_export_loop(
    endpoint: String,
    service_name: String,
    batch_size: usize,
    flush_interval: Duration,
    mut rx: mpsc::Receiver<CompletedSpan>,
) {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(5))
        .build()
        .unwrap_or_default();
    let mut batch = Vec::with_capacity(batch_size);
    let mut ticker = tokio::time::interval(flush_interval);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    loop {
        tokio::select! {
            maybe_span = rx.recv() => {
                match maybe_span {
                    Some(span) => {
                        batch.push(span);
                        while batch.len() < batch_size {
                            let Ok(next) = rx.try_recv() else {
                                break;
                            };
                            batch.push(next);
                        }
                        if batch.len() >= batch_size {
                            flush_otlp_batch(&client, &endpoint, &service_name, &mut batch).await;
                        }
                    }
                    None => {
                        if !batch.is_empty() {
                            flush_otlp_batch(&client, &endpoint, &service_name, &mut batch).await;
                        }
                        break;
                    }
                }
            }
            _ = ticker.tick() => {
                if !batch.is_empty() {
                    flush_otlp_batch(&client, &endpoint, &service_name, &mut batch).await;
                }
            }
        }
    }
}

async fn flush_otlp_batch(
    client: &reqwest::Client,
    endpoint: &str,
    service_name: &str,
    batch: &mut Vec<CompletedSpan>,
) {
    let payload = encode_otlp_resource_spans(service_name, batch);
    batch.clear();
    if let Err(err) = client.post(endpoint).json(&payload).send().await {
        debug!(endpoint, error = %err, "otlp span batch export failed");
    }
}

#[cfg(test)]
#[path = "otel_tests.rs"]
mod tests;
