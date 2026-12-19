// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — KV-load-aware scoring, worker status telemetry parsing & hot-worker Admin API.

use std::fmt::Write as _;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use anyhow::Result;
use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::net::TcpListener;
use tracing::{info, warn};

use crate::json_extract::ApiJson;
use crate::openai_types::openai_error;
use crate::ops_middleware::DEFAULT_DRAIN_TIMEOUT_SECS;
use crate::router_proxy::{build_dp_router, spawn_radix_digest_heartbeat};

use super::{PrefixAwareRouter, RouterConfig, WorkerSlot, lock_read, lock_write};

/// KV cache occupancy threshold at which a worker incurs a strong spillover penalty (`>= 90%`).
pub const KV_PRESSURE_HIGH_WATERMARK: f64 = 0.90;
/// KV cache occupancy threshold where moderate pressure ramping starts (`75%`).
pub const KV_PRESSURE_ELEVATED_WATERMARK: f64 = 0.75;

/// Live KV-pressure and scheduler queue-depth telemetry polled from `/v1/1cat/status`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct WorkerTelemetry {
    pub kv_usage_ratio: f64,
    pub waiting_requests: usize,
    pub running_requests: usize,
}

/// Admin API snapshot for a single worker returned by `GET /v1/router/workers` and `POST`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkerAdminInfo {
    pub url: String,
    pub healthy: bool,
    pub inflight: usize,
    pub kv_usage_ratio: f64,
    pub waiting_requests: usize,
    pub running_requests: usize,
    pub radix_blocks: usize,
    pub total_requests: u64,
    pub prefix_hits: u64,
    pub draining: bool,
}

/// Result returned by `DELETE /v1/router/workers`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerRemoveOutcome {
    pub url: String,
    pub status: String,
    pub draining: bool,
    pub removed: bool,
    pub inflight: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkerAddError {
    InvalidUrl(String),
    Duplicate(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkerRemoveError {
    NotFound(String),
    LastWorker(String),
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct AddWorkerRequest {
    pub url: String,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct DeleteWorkerRequest {
    pub url: String,
    #[serde(default)]
    pub force: bool,
}

/// Normalizes and validates a worker base URL (`http://` or `https://` with non-empty host).
pub fn normalize_and_validate_worker_url(raw: &str) -> std::result::Result<String, String> {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return Err("worker url must not be empty".to_string());
    }
    if trimmed.chars().any(char::is_control) {
        return Err(format!(
            "worker url '{trimmed}' contains forbidden control characters"
        ));
    }
    let parsed =
        reqwest::Url::parse(trimmed).map_err(|e| format!("invalid worker url '{trimmed}': {e}"))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(format!(
            "unsupported worker url scheme '{}' (expected http:// or https://)",
            parsed.scheme()
        ));
    }
    if parsed.host_str().is_none_or(str::is_empty) {
        return Err(format!("worker url '{trimmed}' is missing a host"));
    }
    if !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.query().is_some()
        || parsed.fragment().is_some()
    {
        return Err("worker URL must not include credentials, query or fragment".into());
    }
    Ok(parsed.as_str().trim_end_matches('/').to_string())
}

/// Parses KV-pressure and queue-depth telemetry from a worker's `/v1/1cat/status` (or compatible
/// flat telemetry JSON), returning `None` if no recognized telemetry fields are present.
pub fn parse_worker_status_json(val: &Value) -> Option<WorkerTelemetry> {
    let kv_obj = val.get("kv");
    let req_obj = val.get("requests");

    let kv_ratio_opt = val
        .get("kv_cache_usage_ratio")
        .and_then(Value::as_f64)
        .or_else(|| val.get("kv_usage_ratio").and_then(Value::as_f64))
        .or_else(|| {
            kv_obj
                .and_then(|k| k.get("utilization"))
                .and_then(Value::as_f64)
        })
        .or_else(|| {
            let free = kv_obj
                .and_then(|k| k.get("blocks_free"))
                .or_else(|| val.get("kv_blocks_free"))
                .and_then(Value::as_u64)?;
            let total = kv_obj
                .and_then(|k| k.get("blocks_total"))
                .or_else(|| val.get("kv_blocks_total"))
                .and_then(Value::as_u64)?;
            if total > 0 {
                Some((total.saturating_sub(free) as f64) / (total as f64))
            } else {
                Some(0.0)
            }
        });

    let waiting_opt = val
        .get("waiting_requests")
        .or_else(|| val.get("waiting_reqs"))
        .or_else(|| req_obj.and_then(|r| r.get("waiting")))
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok());

    let running_opt = val
        .get("running_requests")
        .or_else(|| val.get("running_reqs"))
        .or_else(|| req_obj.and_then(|r| r.get("running")))
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok());

    if kv_ratio_opt.is_none() && waiting_opt.is_none() && running_opt.is_none() {
        return None;
    }

    let kv_usage_ratio = kv_ratio_opt
        .filter(|v| v.is_finite())
        .map_or(0.0, |v| v.clamp(0.0, 1.0));
    Some(WorkerTelemetry {
        kv_usage_ratio,
        waiting_requests: waiting_opt.unwrap_or(0),
        running_requests: running_opt.unwrap_or(0),
    })
}

/// Computes a deterministic fixed-point KV-load-aware prefix score (higher is better).
///
/// Maximizes RadixCache prefix hits while KV occupancy is healthy (`< 0.90`), gently prefers
/// lower queue depth / KV load on ties, and applies a strong spillover penalty once
/// `kv_usage_ratio >= KV_PRESSURE_HIGH_WATERMARK` (`0.90`) so traffic spills to under-loaded
/// replicas instead of triggering KV OOM preemption.
pub fn compute_kv_load_score(match_ratio: f64, effective_load: usize, kv_usage_ratio: f64) -> i64 {
    let kv = if kv_usage_ratio.is_finite() {
        kv_usage_ratio.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let ratio = if match_ratio.is_finite() {
        match_ratio.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let kv_penalty = if kv >= KV_PRESSURE_HIGH_WATERMARK {
        0.25 * KV_PRESSURE_ELEVATED_WATERMARK
            + 1.5 * (KV_PRESSURE_HIGH_WATERMARK - KV_PRESSURE_ELEVATED_WATERMARK)
            + 2.0
            + 10.0 * (kv - KV_PRESSURE_HIGH_WATERMARK)
    } else if kv > KV_PRESSURE_ELEVATED_WATERMARK {
        0.25 * KV_PRESSURE_ELEVATED_WATERMARK + 1.5 * (kv - KV_PRESSURE_ELEVATED_WATERMARK)
    } else {
        0.25 * kv
    };
    let load_penalty = 0.05 * (effective_load as f64);
    let score = ratio - load_penalty - kv_penalty;
    (score * 1_000_000.0).round() as i64
}

pub(crate) async fn list_workers_handler(
    State(state): State<Arc<PrefixAwareRouter>>,
) -> Json<Vec<WorkerAdminInfo>> {
    Json(state.list_workers())
}

pub(crate) async fn add_worker_handler(
    State(state): State<Arc<PrefixAwareRouter>>,
    ApiJson(req): ApiJson<AddWorkerRequest>,
) -> Response {
    match state.add_worker(&req.url) {
        Ok(info) => (StatusCode::CREATED, Json(info)).into_response(),
        Err(WorkerAddError::InvalidUrl(msg)) => {
            openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg)
        }
        Err(WorkerAddError::Duplicate(msg)) => {
            openai_error(StatusCode::CONFLICT, "conflict_error", msg)
        }
    }
}

pub(crate) async fn delete_worker_handler(
    State(state): State<Arc<PrefixAwareRouter>>,
    ApiJson(req): ApiJson<DeleteWorkerRequest>,
) -> Response {
    match state.remove_worker(&req.url, req.force) {
        Ok(outcome) => (StatusCode::OK, Json(outcome)).into_response(),
        Err(WorkerRemoveError::NotFound(msg)) => {
            openai_error(StatusCode::NOT_FOUND, "not_found", msg)
        }
        Err(WorkerRemoveError::LastWorker(msg)) => {
            openai_error(StatusCode::CONFLICT, "conflict_error", msg)
        }
    }
}

impl PrefixAwareRouter {
    pub fn list_workers(&self) -> Vec<WorkerAdminInfo> {
        lock_read(&self.workers)
            .iter()
            .map(|w| w.admin_info())
            .collect()
    }

    /// Hot-adds a validated `http(s)://` worker URL to the live pool (rejects duplicates).
    pub fn add_worker(
        &self,
        raw_url: &str,
    ) -> std::result::Result<WorkerAdminInfo, WorkerAddError> {
        let url = normalize_and_validate_worker_url(raw_url).map_err(WorkerAddError::InvalidUrl)?;
        let mut pool = lock_write(&self.workers);
        if pool.iter().any(|w| w.url == url) {
            return Err(WorkerAddError::Duplicate(format!(
                "worker '{url}' is already registered"
            )));
        }
        let slot = Arc::new(WorkerSlot::new(url.clone(), self.hash_kind));
        let info = slot.admin_info();
        pool.push(slot);
        info!(worker = %url, total_workers = pool.len(), "hot-added worker to DP router pool");
        Ok(info)
    }

    /// Drains and removes a worker URL from the live pool (immediate when idle, deferred on drop
    /// while in-flight requests finish). Refuses removing the last active worker unless `force`.
    pub fn remove_worker(
        &self,
        raw_url: &str,
        force: bool,
    ) -> std::result::Result<WorkerRemoveOutcome, WorkerRemoveError> {
        let url =
            normalize_and_validate_worker_url(raw_url).map_err(WorkerRemoveError::NotFound)?;
        let mut pool = lock_write(&self.workers);
        let Some(pos) = pool.iter().position(|w| w.url == url) else {
            return Err(WorkerRemoveError::NotFound(format!(
                "worker '{url}' not found in router pool"
            )));
        };
        let active_others = pool
            .iter()
            .enumerate()
            .filter(|(i, w)| *i != pos && !w.is_draining())
            .count();
        if !force && active_others == 0 {
            return Err(WorkerRemoveError::LastWorker(
                "cannot remove the last remaining active worker without force: true".to_string(),
            ));
        }
        let target = Arc::clone(&pool[pos]);
        target.draining.store(true, Ordering::SeqCst);
        let inflight = target.in_flight.load(Ordering::SeqCst);
        if inflight == 0 {
            pool.remove(pos);
            info!(worker = %url, remaining = pool.len(), "hot-removed idle worker from DP router pool");
            Ok(WorkerRemoveOutcome {
                url,
                status: "removed".to_string(),
                draining: true,
                removed: true,
                inflight: 0,
            })
        } else {
            info!(worker = %url, inflight, "marked worker draining; will auto-remove when idle");
            Ok(WorkerRemoveOutcome {
                url,
                status: "draining".to_string(),
                draining: true,
                removed: false,
                inflight,
            })
        }
    }

    pub fn render_prometheus(&self) -> String {
        let snapshot = self.workers();
        let healthy = snapshot
            .iter()
            .filter(|w| w.is_healthy() && !w.is_draining())
            .count();
        let mut out = String::with_capacity(1024);
        let _ = writeln!(
            out,
            "# HELP onecat_router_workers_healthy Number of healthy backend workers.\n\
             # TYPE onecat_router_workers_healthy gauge\n\
             onecat_router_workers_healthy {}\n\
             # HELP onecat_router_workers_total Total configured backend workers.\n\
             # TYPE onecat_router_workers_total gauge\n\
             onecat_router_workers_total {}\n\
             # HELP onecat_router_requests_total Total proxied inference requests.\n\
             # TYPE onecat_router_requests_total counter\n\
             onecat_router_requests_total {}\n\
             # HELP onecat_router_rejected_503_total Requests rejected with 503.\n\
             # TYPE onecat_router_rejected_503_total counter\n\
             onecat_router_rejected_503_total {}",
            healthy,
            snapshot.len(),
            self.requests_total.load(Ordering::Relaxed),
            self.rejected_503.load(Ordering::Relaxed),
        );
        for w in &snapshot {
            let _ = writeln!(
                out,
                "onecat_router_worker_inflight{{worker=\"{}\"}} {}\n\
                 onecat_router_worker_routed_total{{worker=\"{}\"}} {}\n\
                 onecat_router_worker_prefix_hits_total{{worker=\"{}\"}} {}\n\
                 onecat_router_worker_kv_usage_ratio{{worker=\"{}\"}} {:.4}\n\
                 onecat_router_worker_waiting_requests{{worker=\"{}\"}} {}\n\
                 onecat_router_worker_running_requests{{worker=\"{}\"}} {}",
                w.url,
                w.in_flight(),
                w.url,
                w.total_routed(),
                w.url,
                w.prefix_hits(),
                w.url,
                w.kv_usage_ratio(),
                w.url,
                w.waiting_requests(),
                w.url,
                w.running_requests(),
            );
        }
        out
    }

    pub(crate) async fn probe_once(&self) {
        let snapshot = self.workers();
        for w in snapshot {
            if w.is_draining() {
                continue;
            }
            let ready_url = format!("{}/ready", w.url);
            let res = self
                .client
                .get(&ready_url)
                .timeout(Duration::from_secs(3))
                .send()
                .await;
            match res {
                Ok(resp) if resp.status().is_success() => {
                    self.record_probe_for_worker(&w, true, false);
                }
                Ok(resp) if resp.status() == StatusCode::SERVICE_UNAVAILABLE => {
                    self.record_probe_for_worker(&w, false, true);
                }
                Ok(resp) if resp.status() == StatusCode::NOT_FOUND => {
                    let health_url = format!("{}/health", w.url);
                    let ok = self
                        .client
                        .get(&health_url)
                        .timeout(Duration::from_secs(3))
                        .send()
                        .await
                        .map(|r| r.status().is_success())
                        .unwrap_or(false);
                    self.record_probe_for_worker(&w, ok, false);
                }
                _ => self.record_probe_for_worker(&w, false, false),
            }
        }
    }
}

/// Launches the prefix-aware DP router with background health checks and graceful shutdown.
pub async fn serve_router(config: RouterConfig) -> Result<()> {
    if !config.prefill_workers.is_empty() || !config.decode_workers.is_empty() {
        return crate::router_pd::serve_pd_router(config).await;
    }
    let state = PrefixAwareRouter::new(config.clone())?;
    let probe_state = Arc::clone(&state);
    let interval = Duration::from_secs(config.health_interval_secs.max(1));
    let probe_handle = tokio::spawn(async move {
        let mut tick = tokio::time::interval(interval);
        loop {
            tick.tick().await;
            probe_state.probe_once().await;
        }
    });
    let digest_handle = spawn_radix_digest_heartbeat(Arc::clone(&state));

    let app = build_dp_router(Arc::clone(&state));
    let listener = TcpListener::bind((config.host.as_str(), config.port)).await?;
    let addr = listener.local_addr()?;
    info!(
        %addr,
        workers = ?config.workers,
        balance_threshold = config.balance_threshold,
        hash_kind = state.hash_kind(),
        version = env!("CARGO_PKG_VERSION"),
        "1Cat-vLLM Prefix-Aware DP Router listening"
    );
    println!(
        concat!(
            "[1Cat-vLLM ",
            env!("CARGO_PKG_VERSION"),
            " ROUTER] listening on http://{} (workers={}, balance_threshold={}, hash_kind={})"
        ),
        addr,
        config.workers.len(),
        config.balance_threshold,
        state.hash_kind(),
    );

    let drain_state = Arc::clone(&state);
    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            router_shutdown_signal().await;
            drain_state.draining.store(true, Ordering::Release);
            info!("router draining; stopping accept loop");
            let deadline =
                tokio::time::Instant::now() + Duration::from_secs(DEFAULT_DRAIN_TIMEOUT_SECS);
            while drain_state.total_in_flight() > 0 && tokio::time::Instant::now() < deadline {
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            if drain_state.total_in_flight() > 0 {
                warn!(
                    remaining = drain_state.total_in_flight(),
                    "router drain timeout elapsed; forcing active streams closed"
                );
                drain_state.trigger_force_shutdown();
            }
        })
        .await?;
    probe_handle.abort();
    digest_handle.abort();
    Ok(())
}

pub(crate) async fn router_shutdown_signal() {
    #[cfg(unix)]
    {
        let mut sigterm =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = async {
                if let Some(ref mut s) = sigterm {
                    s.recv().await;
                } else {
                    std::future::pending::<()>().await;
                }
            } => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}
