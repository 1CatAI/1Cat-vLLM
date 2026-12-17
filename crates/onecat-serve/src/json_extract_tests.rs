// SPDX-License-Identifier: Apache-2.0
// Unit tests for ApiJson request-body rejection mapping (no GPU required).

use axum::body::{Body, to_bytes};
use axum::extract::FromRequest;
use axum::http::{Request, StatusCode};
use axum::response::Response;
use serde::Deserialize;
use serde_json::Value;

use super::ApiJson;

#[derive(Debug, Deserialize)]
struct Probe {
    messages: Vec<String>,
    max_tokens: Option<usize>,
}

async fn extract(path: &str, content_type: Option<&str>, body: &str) -> Result<Probe, Response> {
    let mut builder = Request::builder().method("POST").uri(path);
    if let Some(ct) = content_type {
        builder = builder.header("content-type", ct);
    }
    let req = builder.body(Body::from(body.to_string())).unwrap();
    ApiJson::<Probe>::from_request(req, &())
        .await
        .map(|ApiJson(p)| p)
}

async fn body_json(resp: Response) -> Value {
    let bytes = to_bytes(resp.into_body(), 1 << 20).await.unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

#[tokio::test]
async fn valid_body_is_parsed() {
    let p = extract(
        "/v1/chat/completions",
        Some("application/json"),
        r#"{"messages":["hi"],"max_tokens":4}"#,
    )
    .await
    .unwrap();
    assert_eq!(p.messages, vec!["hi".to_string()]);
    assert_eq!(p.max_tokens, Some(4));
}

#[tokio::test]
async fn type_mismatch_returns_openai_400_json() {
    let resp = extract(
        "/v1/chat/completions",
        Some("application/json"),
        r#"{"messages":[],"max_tokens":-1}"#,
    )
    .await;
    let err = match resp {
        Ok(p) => panic!("negative max_tokens unexpectedly parsed: {p:?}"),
        Err(r) => r,
    };
    assert_eq!(err.status(), StatusCode::BAD_REQUEST);
    assert_eq!(err.headers()["content-type"], "application/json");
    let v = body_json(err).await;
    assert_eq!(v["error"]["type"], "invalid_request_error");
    assert_eq!(v["error"]["code"], 400);
    assert!(
        v["error"]["message"]
            .as_str()
            .unwrap()
            .contains("max_tokens")
    );
}

#[tokio::test]
async fn wrong_field_type_returns_openai_400_json() {
    let resp = extract(
        "/v1/completions",
        Some("application/json"),
        r#"{"messages":"x"}"#,
    )
    .await;
    let err = match resp {
        Ok(p) => panic!("string messages must be rejected: {p:?}"),
        Err(r) => r,
    };
    assert_eq!(err.status(), StatusCode::BAD_REQUEST);
    let v = body_json(err).await;
    assert_eq!(v["error"]["type"], "invalid_request_error");
}

#[tokio::test]
async fn malformed_json_returns_openai_400_json() {
    let resp = extract(
        "/v1/chat/completions",
        Some("application/json"),
        "{bad json",
    )
    .await;
    let err = match resp {
        Ok(p) => panic!("malformed JSON must be rejected: {p:?}"),
        Err(r) => r,
    };
    assert_eq!(err.status(), StatusCode::BAD_REQUEST);
    let v = body_json(err).await;
    assert_eq!(v["error"]["code"], 400);
}

#[tokio::test]
async fn missing_json_content_type_returns_openai_400_json() {
    let resp = extract("/v1/chat/completions", None, r#"{"messages":[]}"#).await;
    let err = match resp {
        Ok(p) => panic!("missing content-type must be rejected: {p:?}"),
        Err(r) => r,
    };
    assert_eq!(err.status(), StatusCode::BAD_REQUEST);
    let v = body_json(err).await;
    assert_eq!(v["error"]["type"], "invalid_request_error");
}

#[tokio::test]
async fn anthropic_paths_use_anthropic_error_shape() {
    for path in ["/v1/messages", "/v1/messages/count_tokens"] {
        let resp = extract(path, Some("application/json"), r#"{"messages":"x"}"#).await;
        let err = match resp {
            Ok(p) => panic!("wrong type must be rejected: {p:?}"),
            Err(r) => r,
        };
        assert_eq!(err.status(), StatusCode::BAD_REQUEST, "{path}");
        let v = body_json(err).await;
        assert_eq!(v["type"], "error", "{path}");
        assert_eq!(v["error"]["type"], "invalid_request_error", "{path}");
    }
}

/// Drives the extractor through a real axum route, the same way the API handlers use it.
async fn route_status(
    app: axum::Router,
    path: &str,
    content_type: Option<&str>,
    body: &str,
) -> (StatusCode, String) {
    use tower::ServiceExt;
    let mut builder = Request::builder().method("POST").uri(path);
    if let Some(ct) = content_type {
        builder = builder.header("content-type", ct);
    }
    let req = builder.body(Body::from(body.to_string())).unwrap();
    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), 1 << 20).await.unwrap();
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

#[tokio::test]
async fn route_with_api_json_rejects_bad_bodies_with_400_json() {
    use axum::routing::post;
    let app = axum::Router::new()
        .route(
            "/v1/chat/completions",
            post(|ApiJson(_p): ApiJson<Probe>| async { "ok" }),
        )
        .route(
            "/v1/messages",
            post(|ApiJson(_p): ApiJson<Probe>| async { "ok" }),
        );
    let (status, body) = route_status(
        app.clone(),
        "/v1/chat/completions",
        Some("application/json"),
        r#"{"messages":[],"max_tokens":-1}"#,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["error"]["type"], "invalid_request_error");

    let (status, _) = route_status(
        app.clone(),
        "/v1/chat/completions",
        Some("text/plain"),
        r#"{"messages":[]}"#,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    let (status, body) = route_status(
        app.clone(),
        "/v1/messages",
        Some("application/json"),
        r#"{"messages":"x"}"#,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["type"], "error");

    let (status, body) = route_status(
        app,
        "/v1/chat/completions",
        Some("application/json"),
        r#"{"messages":["hi"]}"#,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body, "ok");
}

#[tokio::test]
async fn baseline_axum_json_returns_422_415_and_plain_text() {
    use axum::Json;
    use axum::routing::post;
    let app = axum::Router::new().route(
        "/v1/chat/completions",
        post(|Json(_p): Json<Probe>| async { "ok" }),
    );
    let (status, body) = route_status(
        app.clone(),
        "/v1/chat/completions",
        Some("application/json"),
        r#"{"messages":[],"max_tokens":-1}"#,
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(serde_json::from_str::<Value>(&body).is_err());

    let (status, _) = route_status(
        app,
        "/v1/chat/completions",
        Some("text/plain"),
        r#"{"messages":[]}"#,
    )
    .await;
    assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
}

#[tokio::test]
async fn oversized_body_keeps_413_and_returns_json() {
    use axum::extract::DefaultBodyLimit;
    use axum::routing::post;
    let app = axum::Router::new()
        .route(
            "/v1/chat/completions",
            post(|ApiJson(_p): ApiJson<Probe>| async { "ok" }),
        )
        .layer(DefaultBodyLimit::max(16));
    let (status, body) = route_status(
        app,
        "/v1/chat/completions",
        Some("application/json"),
        r#"{"messages":["a body that is longer than sixteen bytes"]}"#,
    )
    .await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["error"]["code"], 413);
}
