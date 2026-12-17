// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Internal PD Disaggregation Axum Endpoints & Header Routing Middleware.

use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use axum::extract::{Request, State};
use axum::http::{HeaderName, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use onecat_engine::{
    OnecatEngine, PdHandshakeRequest, PdPrefillRequest, PdReleaseRequest, PdRole, PdSendRequest,
    with_preferred_prefill_peer,
};
use serde_json::json;

use crate::ServeState;
use crate::json_extract::ApiJson;
use crate::openai_types::openai_error;
use crate::ops_middleware::ServeOpsConfig;
use crate::pd_client::HttpPdPrefillTransport;

/// Request/response header binding a Decode request to a specific Prefill cluster URL.
pub static X_ONECAT_PD_PREFILL: HeaderName = HeaderName::from_static("x-onecat-pd-prefill");
/// Response header reporting which Decode cluster served a disaggregated PD request.
pub static X_ONECAT_PD_DECODE: HeaderName = HeaderName::from_static("x-onecat-pd-decode");

/// Mounts `/v1/internal/pd/{handshake,prefill,send,release,status}` onto the Axum app.
pub(crate) fn pd_routes(state: ServeState) -> Router {
    Router::new()
        .route("/v1/internal/pd/handshake", post(pd_handshake_handler))
        .route("/v1/internal/pd/prefill", post(pd_prefill_handler))
        .route("/v1/internal/pd/send", post(pd_send_handler))
        .route("/v1/internal/pd/release", post(pd_release_handler))
        .route("/v1/internal/pd/status", get(pd_status_handler))
        .with_state(state)
}

/// Scopes `X-Onecat-Pd-Prefill` header (when provided by `onecat router --prefill ... --decode ...`)
/// into the request's Tokio task-local context so `OnecatEngine::submit*` targets the exact P peer.
pub(crate) async fn pd_peer_header_middleware(req: Request, next: Next) -> Response {
    let preferred = req
        .headers()
        .get(&X_ONECAT_PD_PREFILL)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    if let Some(peer_url) = preferred {
        with_preferred_prefill_peer(peer_url, next.run(req)).await
    } else {
        next.run(req).await
    }
}

/// Attaches the HTTP PD client to a `PdRole::Decode` engine and spawns background IB warm-connect.
pub(crate) fn attach_pd_client_if_configured(
    engine: &Arc<OnecatEngine>,
    ops: &ServeOpsConfig,
) -> Result<()> {
    if engine.pd_role() != PdRole::Decode || ops.pd_prefill_peers.is_empty() {
        return Ok(());
    }
    let transport = Arc::new(HttpPdPrefillTransport::new(
        ops.api_key.clone(),
        Duration::from_secs(ops.request_timeout_secs.max(60)),
    )?);
    let handle = tokio::runtime::Handle::current();
    engine.attach_pd_client(
        transport,
        ops.pd_prefill_peers.clone(),
        ops.pd_min_prompt_tokens,
        handle,
    )?;
    let orch = Arc::clone(engine.pd_orchestrator());
    tokio::spawn(async move {
        orch.warm_connect_all_peers().await;
    });
    Ok(())
}

async fn pd_handshake_handler(
    State(state): State<ServeState>,
    ApiJson(req): ApiJson<PdHandshakeRequest>,
) -> Response {
    match state.engine.pd_orchestrator().handle_handshake(req).await {
        Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
        Err(e) => openai_error(StatusCode::BAD_REQUEST, "pd_handshake_error", e.to_string()),
    }
}

async fn pd_prefill_handler(
    State(state): State<ServeState>,
    ApiJson(req): ApiJson<PdPrefillRequest>,
) -> Response {
    match state.engine.pd_orchestrator().handle_prefill(req).await {
        Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
        Err(e) => openai_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "pd_prefill_error",
            e.to_string(),
        ),
    }
}

async fn pd_send_handler(
    State(state): State<ServeState>,
    ApiJson(req): ApiJson<PdSendRequest>,
) -> Response {
    match state.engine.pd_orchestrator().handle_send(req).await {
        Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
        Err(e) => openai_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "pd_send_error",
            e.to_string(),
        ),
    }
}

async fn pd_release_handler(
    State(state): State<ServeState>,
    ApiJson(req): ApiJson<PdReleaseRequest>,
) -> Response {
    match state.engine.pd_orchestrator().handle_release(req).await {
        Ok(()) => (StatusCode::OK, Json(json!({ "released": true }))).into_response(),
        Err(e) => openai_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "pd_release_error",
            e.to_string(),
        ),
    }
}

async fn pd_status_handler(State(state): State<ServeState>) -> Response {
    (StatusCode::OK, Json(state.engine.pd_status())).into_response()
}
