// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Internal PD Disaggregation Axum Endpoints & Header Routing Middleware.

use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{HeaderMap, HeaderName, StatusCode, header};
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
use crate::pd_wire_bin::{
    PD_INTERNAL_MIN_MAX_BODY_BYTES, PD_PREFILL_BIN_CONTENT_TYPE, PD_PREFILL_BIN_MAGIC,
    decode_pd_prefill_bin,
};

/// Request/response header binding a Decode request to a specific Prefill cluster URL.
pub static X_ONECAT_PD_PREFILL: HeaderName = HeaderName::from_static("x-onecat-pd-prefill");
/// Response header reporting which Decode cluster served a disaggregated PD request.
pub static X_ONECAT_PD_DECODE: HeaderName = HeaderName::from_static("x-onecat-pd-decode");

/// Mounts `/v1/internal/pd/{handshake,prefill,send,release,status}` onto the Axum app.
pub(crate) fn pd_routes(state: ServeState) -> Router {
    let prefill_limit = state
        .ops
        .config
        .max_body_bytes
        .max(PD_INTERNAL_MIN_MAX_BODY_BYTES);
    let prefill_route = Router::new()
        .route("/v1/internal/pd/prefill", post(pd_prefill_handler))
        .layer(DefaultBodyLimit::max(prefill_limit));
    Router::new()
        .route("/v1/internal/pd/handshake", post(pd_handshake_handler))
        .merge(prefill_route)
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
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let is_bin = body.starts_with(PD_PREFILL_BIN_MAGIC)
        || headers
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|ct| {
                ct.starts_with(PD_PREFILL_BIN_CONTENT_TYPE)
                    || ct.starts_with("application/octet-stream")
            });
    let req = if is_bin {
        match decode_pd_prefill_bin(&body) {
            Ok(req) => req,
            Err(e) => {
                return openai_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    format!("invalid binary PD prefill payload: {e}"),
                );
            }
        }
    } else {
        match serde_json::from_slice::<PdPrefillRequest>(&body) {
            Ok(req) => req,
            Err(e) => {
                return openai_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    format!("invalid JSON PD prefill payload: {e}"),
                );
            }
        }
    };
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

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use tower::ServiceExt;

    use crate::metrics::ServeMetrics;
    use crate::ops_middleware::{OpsState, apply_ops_layers};

    #[tokio::test]
    async fn pd_prefill_route_body_limit_overrides_smaller_public_limit() {
        let public_limit = 64 * 1024;
        let ops = Arc::new(OpsState::new(
            ServeOpsConfig {
                max_body_bytes: public_limit,
                ..ServeOpsConfig::default()
            },
            Arc::new(ServeMetrics::new()),
        ));
        let prefill_limit = ops
            .config
            .max_body_bytes
            .max(PD_INTERNAL_MIN_MAX_BODY_BYTES);
        let prefill_route = Router::new()
            .route(
                "/v1/internal/pd/prefill",
                post(|body: Bytes| async move { (StatusCode::OK, body.len().to_string()) }),
            )
            .layer(DefaultBodyLimit::max(prefill_limit));
        let app = apply_ops_layers(
            Router::new()
                .route(
                    "/v1/chat/completions",
                    post(|body: Bytes| async move { (StatusCode::OK, body.len().to_string()) }),
                )
                .merge(prefill_route),
            ops,
        );

        let payload = vec![b'A'; 256 * 1024];

        let public_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .body(Body::from(payload.clone()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(public_resp.status(), StatusCode::PAYLOAD_TOO_LARGE);

        let pd_resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/internal/pd/prefill")
                    .header(header::CONTENT_TYPE, PD_PREFILL_BIN_CONTENT_TYPE)
                    .body(Body::from(payload))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(pd_resp.status(), StatusCode::OK);
    }
}
