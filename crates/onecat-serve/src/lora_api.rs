// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Dynamic Multi-Tenant LoRA HTTP API (/v1/load_lora_adapter, /v1/unload_lora_adapter).

use std::path::Path;
use std::sync::Arc;

use crate::json_extract::ApiJson;
use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};
use serde_json::json;
use tracing::info;

use crate::ServeState;
use crate::openai_types::openai_error;

/// Request payload for `POST /v1/load_lora_adapter` (vLLM-compatible schema).
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct LoadLoraAdapterRequest {
    pub lora_name: String,
    pub lora_path: String,
}

/// Request payload for `POST /v1/unload_lora_adapter` (vLLM-compatible schema).
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct UnloadLoraAdapterRequest {
    pub lora_name: String,
}

/// Maps engine LoRA errors to OpenAI-compatible HTTP status codes and error types.
pub(crate) fn map_lora_error(err_msg: &str) -> (StatusCode, &'static str) {
    if err_msg.contains("lora_unsupported:") {
        (StatusCode::NOT_IMPLEMENTED, "not_implemented_error")
    } else if err_msg.contains("lora_in_use:") {
        (StatusCode::CONFLICT, "conflict_error")
    } else {
        (StatusCode::BAD_REQUEST, "invalid_request_error")
    }
}

fn engine_lora_error(err: anyhow::Error) -> Response {
    let msg = format!("{err:#}");
    let (status, err_type) = map_lora_error(&msg);
    openai_error(status, err_type, msg)
}

pub(crate) fn validate_load_request(
    req: &LoadLoraAdapterRequest,
) -> Result<(String, String), &'static str> {
    let name = req.lora_name.trim();
    if name.is_empty() {
        return Err("lora_name must not be empty");
    }
    let path = req.lora_path.trim();
    if path.is_empty() {
        return Err("lora_path must not be empty");
    }
    Ok((name.to_string(), path.to_string()))
}

pub(crate) fn validate_unload_request(
    req: &UnloadLoraAdapterRequest,
) -> Result<String, &'static str> {
    let name = req.lora_name.trim();
    if name.is_empty() {
        return Err("lora_name must not be empty");
    }
    Ok(name.to_string())
}

pub(crate) fn resolve_requested_lora(
    state: &ServeState,
    requested_model: &str,
) -> Result<Option<onecat_engine::engine::LoraAdapter>, Box<Response>> {
    if requested_model.is_empty() || requested_model == state.served_name {
        return Ok(None);
    }
    state.engine.resolve_adapter(requested_model).map_err(|e| {
        Box::new(openai_error(
            StatusCode::NOT_FOUND,
            "model_not_found",
            e.to_string(),
        ))
    })
}

/// `POST /v1/load_lora_adapter` — Dynamically loads a LoRA adapter directory onto active GPUs.
pub async fn load_lora_adapter_handler(
    State(state): State<ServeState>,
    ApiJson(req): ApiJson<LoadLoraAdapterRequest>,
) -> Response {
    if state.ops.config.api_key.is_none() {
        return openai_error(
            StatusCode::FORBIDDEN,
            "permission_error",
            "Dynamic adapter changes require --api-key",
        );
    }
    let (name, path) = match validate_load_request(&req) {
        Ok(pair) => pair,
        Err(msg) => return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg),
    };
    if name == state.served_name {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("lora_name '{name}' must not match base served model name"),
        );
    }

    let engine = Arc::clone(&state.engine);
    match tokio::task::spawn_blocking(move || engine.load_lora_adapter(&name, Path::new(&path)))
        .await
    {
        Ok(Ok(info)) => {
            info!(
                lora_name = %info.name,
                slot_id = info.slot_id,
                rank = info.rank,
                alpha = info.alpha,
                "loaded dynamic LoRA adapter"
            );
            (
                StatusCode::OK,
                Json(json!({ "status": "ok", "adapter": info })),
            )
                .into_response()
        }
        Ok(Err(e)) => engine_lora_error(e),
        Err(e) => openai_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "lora_error",
            format!("load_lora_adapter task failed: {e}"),
        ),
    }
}

/// `POST /v1/unload_lora_adapter` — Dynamically unloads a resident LoRA adapter by name.
pub async fn unload_lora_adapter_handler(
    State(state): State<ServeState>,
    ApiJson(req): ApiJson<UnloadLoraAdapterRequest>,
) -> Response {
    if state.ops.config.api_key.is_none() {
        return openai_error(
            StatusCode::FORBIDDEN,
            "permission_error",
            "Dynamic adapter changes require --api-key",
        );
    }
    let name = match validate_unload_request(&req) {
        Ok(n) => n,
        Err(msg) => return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg),
    };

    let engine = Arc::clone(&state.engine);
    let target = name.clone();
    match tokio::task::spawn_blocking(move || engine.unload_lora_adapter(&target)).await {
        Ok(Ok(true)) => {
            info!(lora_name = %name, "unloaded dynamic LoRA adapter");
            (
                StatusCode::OK,
                Json(json!({ "status": "ok", "lora_name": name, "unloaded": true })),
            )
                .into_response()
        }
        Ok(Ok(false)) => openai_error(
            StatusCode::NOT_FOUND,
            "not_found_error",
            format!("LoRA adapter '{name}' is not loaded"),
        ),
        Ok(Err(e)) => engine_lora_error(e),
        Err(e) => openai_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "lora_error",
            format!("unload_lora_adapter task failed: {e}"),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lora_request_serde_and_validation() {
        let load: LoadLoraAdapterRequest = serde_json::from_value(json!({
            "lora_name": "sql-expert",
            "lora_path": "/models/loras/sql"
        }))
        .unwrap();
        assert_eq!(
            validate_load_request(&load).unwrap(),
            ("sql-expert".to_string(), "/models/loras/sql".to_string())
        );
        let bad_name = LoadLoraAdapterRequest {
            lora_name: "   ".to_string(),
            lora_path: "/models/loras/sql".to_string(),
        };
        let bad_path = LoadLoraAdapterRequest {
            lora_name: "sql-expert".to_string(),
            lora_path: String::new(),
        };
        assert!(validate_load_request(&bad_name).is_err());
        assert!(validate_load_request(&bad_path).is_err());

        let unload: UnloadLoraAdapterRequest =
            serde_json::from_value(json!({ "lora_name": " sql-expert " })).unwrap();
        assert_eq!(validate_unload_request(&unload).unwrap(), "sql-expert");
        let empty = UnloadLoraAdapterRequest {
            lora_name: " \t ".to_string(),
        };
        assert!(validate_unload_request(&empty).is_err());
    }

    #[test]
    fn lora_error_status_mapping_and_resolution() {
        assert_eq!(
            map_lora_error("lora_unsupported: model family does not enable LoRA BGMV"),
            (StatusCode::NOT_IMPLEMENTED, "not_implemented_error")
        );
        assert_eq!(
            map_lora_error("failed to unload: lora_in_use: 3 active requests"),
            (StatusCode::CONFLICT, "conflict_error")
        );
        assert_eq!(
            map_lora_error("missing adapter_config.json in directory"),
            (StatusCode::BAD_REQUEST, "invalid_request_error")
        );
    }
}
