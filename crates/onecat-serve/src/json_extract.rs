// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — JSON request-body extractor that reports rejections like the V1 API.

use axum::Json;
use axum::extract::{FromRequest, Request};
use axum::http::StatusCode;
use axum::response::Response;
use serde::de::DeserializeOwned;

use crate::anthropic::anthropic_error;
use crate::openai_types::openai_error;

/// Drop-in replacement for [`axum::Json`] in request position.
///
/// Axum rejects a syntactically valid body that does not match the target type with
/// `422 Unprocessable Entity`, a missing or non-JSON `Content-Type` with
/// `415 Unsupported Media Type`, and a malformed body with `400`, all as `text/plain`.
/// The V1 API answered every request-validation failure with `400 Bad Request` and a JSON
/// error object (`validation_exception_handler` in V1 `server_utils.py`). This extractor
/// restores that contract: JSON rejections become `400` with the OpenAI error object,
/// or the Anthropic error object on `/v1/messages*` paths. A body that exceeds the
/// configured body limit keeps `413`.
pub struct ApiJson<T>(pub T);

#[axum::async_trait]
impl<T, S> FromRequest<S> for ApiJson<T>
where
    T: DeserializeOwned,
    S: Send + Sync,
{
    type Rejection = Response;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        let anthropic = req.uri().path().starts_with("/v1/messages");
        match Json::<T>::from_request(req, state).await {
            Ok(Json(value)) => Ok(Self(value)),
            Err(rejection) => {
                let message = rejection.body_text();
                // A body over the configured `DefaultBodyLimit` is a transport limit, not a
                // validation failure, so keep axum's `413 Payload Too Large`.
                let status = if rejection.status() == StatusCode::PAYLOAD_TOO_LARGE {
                    StatusCode::PAYLOAD_TOO_LARGE
                } else {
                    StatusCode::BAD_REQUEST
                };
                let response = if anthropic {
                    anthropic_error(status, "invalid_request_error", message)
                } else {
                    openai_error(status, "invalid_request_error", message)
                };
                Err(response)
            }
        }
    }
}

#[cfg(test)]
#[path = "json_extract_tests.rs"]
mod tests;
