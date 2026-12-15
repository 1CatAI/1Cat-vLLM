// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.1.0 — OpenAI-Compatible `POST /v1/embeddings` Handler & Types.

use std::sync::Arc;
use std::time::Instant;

use crate::json_extract::ApiJson;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json};
use base64::Engine as _;
use serde::{Deserialize, Serialize};

use crate::ServeState;
use crate::openai_types::openai_error;
use crate::otel::ActiveRequestSpan;

/// OpenAI `/v1/embeddings` polymorphic `input` field.
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
#[serde(untagged)]
pub enum EmbeddingInput {
    SingleString(String),
    BatchStrings(Vec<String>),
    SingleTokens(Vec<i32>),
    BatchTokens(Vec<Vec<i32>>),
}

/// Output encoding format requested by the client (`"float"` or `"base64"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EmbeddingEncodingFormat {
    #[default]
    Float,
    Base64,
}

impl EmbeddingEncodingFormat {
    pub fn parse(raw: Option<&str>) -> Result<Self, String> {
        match raw.map(str::trim) {
            None | Some("") | Some("float") => Ok(Self::Float),
            Some("base64") => Ok(Self::Base64),
            Some(other) => Err(format!(
                "unsupported encoding_format '{other}' (expected 'float' or 'base64')"
            )),
        }
    }
}

/// OpenAI-compatible `POST /v1/embeddings` request payload.
#[derive(Debug, Clone, Deserialize)]
pub struct EmbeddingsRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub input: EmbeddingInput,
    #[serde(default)]
    pub encoding_format: Option<String>,
    #[serde(default)]
    pub dimensions: Option<usize>,
    #[serde(default)]
    pub user: Option<String>,
}

/// Serialized embedding value in either JSON float array or IEEE-754 LE base64 format.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum EmbeddingVector {
    Float(Vec<f32>),
    Base64(String),
}

/// Single embedding item inside `EmbeddingsResponse::data`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EmbeddingDataItem {
    pub object: String,
    pub index: usize,
    pub embedding: EmbeddingVector,
}

/// Token usage summary returned by `POST /v1/embeddings`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EmbeddingUsage {
    pub prompt_tokens: usize,
    pub total_tokens: usize,
}

/// OpenAI-compatible `POST /v1/embeddings` response payload.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EmbeddingsResponse {
    pub object: String,
    pub data: Vec<EmbeddingDataItem>,
    pub model: String,
    pub usage: EmbeddingUsage,
}

/// Encodes an `f32` embedding vector as IEEE-754 little-endian standard base64.
pub fn encode_embedding_base64(values: &[f32]) -> String {
    let mut raw = Vec::with_capacity(values.len() * 4);
    for &v in values {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    base64::engine::general_purpose::STANDARD.encode(&raw)
}

/// Decodes an IEEE-754 little-endian standard base64 embedding string back to `Vec<f32>`.
pub fn decode_embedding_base64(encoded: &str) -> Result<Vec<f32>, String> {
    let raw = base64::engine::general_purpose::STANDARD
        .decode(encoded)
        .map_err(|e| format!("invalid base64 embedding: {e}"))?;
    if !raw.len().is_multiple_of(4) {
        return Err(format!(
            "decoded base64 embedding byte length {} is not a multiple of 4",
            raw.len()
        ));
    }
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect())
}

/// Normalized embedding request inputs after validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NormalizedEmbeddingInput {
    Texts(Vec<String>),
    TokenSeqs(Vec<Vec<i32>>),
}

/// Validated and normalized fields extracted from an `EmbeddingsRequest`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedEmbeddingsRequest {
    pub input: NormalizedEmbeddingInput,
    pub format: EmbeddingEncodingFormat,
    pub dimensions: Option<usize>,
    pub model: Option<String>,
}

/// Validates request fields and normalizes `EmbeddingInput` into batch texts or batch token IDs.
pub fn validate_and_normalize_request(
    req: EmbeddingsRequest,
) -> Result<ValidatedEmbeddingsRequest, String> {
    let format = EmbeddingEncodingFormat::parse(req.encoding_format.as_deref())?;
    if req.dimensions == Some(0) {
        return Err("dimensions must be >= 1".to_string());
    }
    let input = match req.input {
        EmbeddingInput::SingleString(s) => NormalizedEmbeddingInput::Texts(vec![s]),
        EmbeddingInput::BatchStrings(v) => {
            if v.is_empty() {
                return Err("input array must not be empty".to_string());
            }
            NormalizedEmbeddingInput::Texts(v)
        }
        EmbeddingInput::SingleTokens(ids) => NormalizedEmbeddingInput::TokenSeqs(vec![ids]),
        EmbeddingInput::BatchTokens(seqs) => {
            if seqs.is_empty() {
                return Err("input array must not be empty".to_string());
            }
            NormalizedEmbeddingInput::TokenSeqs(seqs)
        }
    };
    let _ = req.user;
    Ok(ValidatedEmbeddingsRequest {
        input,
        format,
        dimensions: req.dimensions,
        model: req.model,
    })
}

/// Assembles the exact OpenAI `/v1/embeddings` response from `(vector, prompt_tokens)` pairs.
pub fn build_embeddings_response(
    model: String,
    format: EmbeddingEncodingFormat,
    embeddings: Vec<(Vec<f32>, usize)>,
) -> EmbeddingsResponse {
    let mut prompt_tokens = 0usize;
    let mut data = Vec::with_capacity(embeddings.len());
    for (index, (vec, tokens)) in embeddings.into_iter().enumerate() {
        prompt_tokens = prompt_tokens.saturating_add(tokens);
        let embedding = match format {
            EmbeddingEncodingFormat::Float => EmbeddingVector::Float(vec),
            EmbeddingEncodingFormat::Base64 => {
                EmbeddingVector::Base64(encode_embedding_base64(&vec))
            }
        };
        data.push(EmbeddingDataItem {
            object: "embedding".to_string(),
            index,
            embedding,
        });
    }
    EmbeddingsResponse {
        object: "list".to_string(),
        data,
        model,
        usage: EmbeddingUsage {
            prompt_tokens,
            total_tokens: prompt_tokens,
        },
    }
}

/// Validates every embedding token sequence against `max_context` and `vocab_size` BEFORE
/// dispatching any item in the batch to GPU execution (no truncation, no partial results).
pub fn validate_embedding_token_sequences(
    token_seqs: &[Vec<i32>],
    max_context: usize,
    vocab_size: usize,
) -> Result<(), String> {
    let limit = max_context.max(1);
    for (idx, seq) in token_seqs.iter().enumerate() {
        if seq.len() > limit {
            return Err(format!(
                "embedding input[{idx}] length {} exceeds maximum context length {limit} tokens",
                seq.len()
            ));
        }
        if let Some(&bad) = seq
            .iter()
            .find(|&&tok| tok < 0 || (vocab_size > 0 && (tok as usize) >= vocab_size))
        {
            return Err(format!(
                "embedding input[{idx}] token id {bad} is out of range [0, {vocab_size})"
            ));
        }
    }
    Ok(())
}

/// Tokenizes text inputs (when needed) and validates EVERY sequence in the batch against
/// `max_context` and `vocab_size` prior to GPU embedding execution.
pub fn prepare_embedding_token_sequences_with<F>(
    input: NormalizedEmbeddingInput,
    max_context: usize,
    vocab_size: usize,
    mut encode: F,
) -> Result<Vec<Vec<i32>>, String>
where
    F: FnMut(&str) -> Result<Vec<i32>, String>,
{
    let token_seqs = match input {
        NormalizedEmbeddingInput::Texts(texts) => {
            let mut seqs = Vec::with_capacity(texts.len());
            for (idx, text) in texts.iter().enumerate() {
                let ids = encode(text)
                    .map_err(|e| format!("failed to tokenize embedding input[{idx}]: {e}"))?;
                seqs.push(ids);
            }
            seqs
        }
        NormalizedEmbeddingInput::TokenSeqs(seqs) => seqs,
    };
    validate_embedding_token_sequences(&token_seqs, max_context, vocab_size)?;
    Ok(token_seqs)
}

/// Maps engine embedding errors into OpenAI-compatible HTTP status codes and error types.
pub fn classify_embedding_error(msg: &str) -> (StatusCode, &'static str) {
    if msg.contains("embeddings_unsupported") {
        (StatusCode::NOT_IMPLEMENTED, "not_implemented_error")
    } else if msg.contains("sleeping") {
        (StatusCode::SERVICE_UNAVAILABLE, "engine_sleeping")
    } else if msg.contains("dimensions")
        || msg.contains("exceeds max_context")
        || msg.contains("exceeds maximum context")
        || msg.contains("out of range")
    {
        (StatusCode::BAD_REQUEST, "invalid_request_error")
    } else {
        (StatusCode::INTERNAL_SERVER_ERROR, "server_error")
    }
}

enum EmbedExecError {
    BadRequest(String),
    Engine(String),
}

/// Axum handler for `POST /v1/embeddings`.
pub async fn embeddings_handler(
    State(state): State<ServeState>,
    ext_span: Option<Extension<ActiveRequestSpan>>,
    ApiJson(req): ApiJson<EmbeddingsRequest>,
) -> Response {
    let span = ext_span.map_or_else(ActiveRequestSpan::disabled, |Extension(s)| s);
    let validated = match validate_and_normalize_request(req) {
        Ok(v) => v,
        Err(msg) => {
            state.metrics.record_error();
            return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
        }
    };
    let model = validated.model.unwrap_or_else(|| state.served_name.clone());
    let format = validated.format;
    let dimensions = validated.dimensions;
    let max_context = state.engine.plan().max_context;
    let vocab_size = state.engine.model_config().vocab_size;
    let normalized = validated.input;
    if let NormalizedEmbeddingInput::TokenSeqs(ref seqs) = normalized
        && let Err(msg) = validate_embedding_token_sequences(seqs, max_context, vocab_size)
    {
        state.metrics.record_error();
        return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
    }
    let engine = Arc::clone(&state.engine);

    let t_embed = Instant::now();
    let result = tokio::task::spawn_blocking(move || {
        let token_seqs =
            prepare_embedding_token_sequences_with(normalized, max_context, vocab_size, |t| {
                engine.encode_raw(t).map_err(|e| e.to_string())
            })
            .map_err(EmbedExecError::BadRequest)?;
        engine
            .embed_token_sequences(&token_seqs, dimensions)
            .map_err(|e| EmbedExecError::Engine(e.to_string()))
    })
    .await;

    match result {
        Ok(Ok(embeddings)) => {
            span.record_prefill(t_embed.elapsed());
            let resp = build_embeddings_response(model, format, embeddings);
            span.record_tokens(resp.usage.prompt_tokens, 0);
            state.metrics.record_tokens(resp.usage.prompt_tokens, 0);
            state.metrics.record_ok();
            (StatusCode::OK, Json(resp)).into_response()
        }
        Ok(Err(EmbedExecError::BadRequest(msg))) => {
            state.metrics.record_error();
            openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg)
        }
        Ok(Err(EmbedExecError::Engine(msg))) => {
            state.metrics.record_error();
            let (status, err_type) = classify_embedding_error(&msg);
            openai_error(status, err_type, msg)
        }
        Err(err) => {
            state.metrics.record_error();
            openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                format!("embedding task failed: {err}"),
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn l2_norm(v: &[f32]) -> f64 {
        v.iter()
            .map(|&x| {
                let f = f64::from(x);
                f * f
            })
            .sum::<f64>()
            .sqrt()
    }

    fn mock_embed_tokens(ids: &[i32], hidden_size: usize, dimensions: Option<usize>) -> Vec<f32> {
        let out_dim = dimensions.map_or(hidden_size, |d| d.min(hidden_size));
        let mut out = vec![0.0_f64; out_dim];
        let sentinel = [0_i32];
        let toks = if ids.is_empty() { &sentinel[..] } else { ids };
        for (pos, &tok) in toks.iter().enumerate() {
            for (d, slot) in out.iter_mut().enumerate() {
                let seed = ((tok as u64).wrapping_mul(31) ^ (pos as u64).wrapping_mul(17))
                    .wrapping_add((d as u64).wrapping_mul(131));
                let val = ((seed % 1000) as f64 / 500.0) - 1.0;
                *slot += val;
            }
        }
        let inv_n = 1.0 / (toks.len() as f64);
        let mut vec_f32: Vec<f32> = out.into_iter().map(|s| (s * inv_n) as f32).collect();
        let norm = l2_norm(&vec_f32);
        if norm > 1e-12 {
            for v in &mut vec_f32 {
                *v = (f64::from(*v) / norm) as f32;
            }
        }
        vec_f32
    }

    #[test]
    fn test_input_deserialization_string_batch_and_token_ids() {
        let r_str: EmbeddingsRequest =
            serde_json::from_str(r#"{"model":"m","input":"hello world"}"#).unwrap();
        assert_eq!(
            r_str.input,
            EmbeddingInput::SingleString("hello world".to_string())
        );

        let r_batch: EmbeddingsRequest =
            serde_json::from_str(r#"{"input":["alpha","beta"]}"#).unwrap();
        assert_eq!(
            r_batch.input,
            EmbeddingInput::BatchStrings(vec!["alpha".to_string(), "beta".to_string()])
        );

        let r_toks: EmbeddingsRequest = serde_json::from_str(r#"{"input":[10,20,30]}"#).unwrap();
        assert_eq!(r_toks.input, EmbeddingInput::SingleTokens(vec![10, 20, 30]));

        let r_btoks: EmbeddingsRequest =
            serde_json::from_str(r#"{"input":[[1,2],[3,4,5]]}"#).unwrap();
        assert_eq!(
            r_btoks.input,
            EmbeddingInput::BatchTokens(vec![vec![1, 2], vec![3, 4, 5]])
        );
    }

    #[test]
    fn test_matryoshka_dimensions_and_unit_l2_norm() {
        let req: EmbeddingsRequest = serde_json::from_str(
            r#"{"model":"qwen-embed","input":[[10,20,30],[40,50]],"dimensions":32}"#,
        )
        .unwrap();
        let validated = validate_and_normalize_request(req).unwrap();
        assert_eq!(validated.format, EmbeddingEncodingFormat::Float);
        assert_eq!(validated.dimensions, Some(32));

        let seqs = match validated.input {
            NormalizedEmbeddingInput::TokenSeqs(s) => s,
            NormalizedEmbeddingInput::Texts(_) => panic!("expected token seqs"),
        };
        let pairs: Vec<(Vec<f32>, usize)> = seqs
            .iter()
            .map(|ids| (mock_embed_tokens(ids, 128, validated.dimensions), ids.len()))
            .collect();
        let resp = build_embeddings_response(validated.model.unwrap(), validated.format, pairs);

        assert_eq!(resp.object, "list");
        assert_eq!(resp.model, "qwen-embed");
        assert_eq!(resp.usage.prompt_tokens, 5);
        assert_eq!(resp.usage.total_tokens, 5);
        assert_eq!(resp.data.len(), 2);

        for (i, item) in resp.data.iter().enumerate() {
            assert_eq!(item.object, "embedding");
            assert_eq!(item.index, i);
            match &item.embedding {
                EmbeddingVector::Float(v) => {
                    assert_eq!(v.len(), 32);
                    assert!((l2_norm(v) - 1.0).abs() < 1e-6);
                }
                EmbeddingVector::Base64(_) => panic!("expected float vector"),
            }
        }
    }

    #[test]
    fn test_base64_float32_roundtrip_and_openai_json_schema() {
        let req: EmbeddingsRequest = serde_json::from_str(
            r#"{"model":"b64-model","input":["one","two"],"encoding_format":"base64","dimensions":16}"#,
        )
        .unwrap();
        let validated = validate_and_normalize_request(req).unwrap();
        assert_eq!(validated.format, EmbeddingEncodingFormat::Base64);

        let texts = match validated.input {
            NormalizedEmbeddingInput::Texts(t) => t,
            NormalizedEmbeddingInput::TokenSeqs(_) => panic!("expected texts"),
        };
        let expected_vecs: Vec<Vec<f32>> = texts
            .iter()
            .map(|t| {
                let ids: Vec<i32> = t.bytes().map(i32::from).collect();
                mock_embed_tokens(&ids, 64, validated.dimensions)
            })
            .collect();
        let pairs: Vec<(Vec<f32>, usize)> = expected_vecs
            .iter()
            .zip(texts.iter())
            .map(|(v, t)| (v.clone(), t.len()))
            .collect();
        let resp = build_embeddings_response(validated.model.unwrap(), validated.format, pairs);

        let json_val = serde_json::to_value(&resp).unwrap();
        assert_eq!(json_val["object"], "list");
        assert_eq!(json_val["model"], "b64-model");
        assert_eq!(json_val["usage"]["prompt_tokens"], 6);
        assert_eq!(json_val["usage"]["total_tokens"], 6);

        for (i, expected) in expected_vecs.iter().enumerate() {
            let b64 = json_val["data"][i]["embedding"].as_str().unwrap();
            let decoded = decode_embedding_base64(b64).unwrap();
            assert_eq!(decoded.len(), 16);
            assert!((l2_norm(&decoded) - 1.0).abs() < 1e-6);
            for (a, b) in expected.iter().zip(decoded.iter()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }

    #[test]
    fn test_validation_rejects_empty_bad_format_and_zero_dim() {
        let empty: EmbeddingsRequest = serde_json::from_str(r#"{"input":[]}"#).unwrap();
        assert!(validate_and_normalize_request(empty).is_err());

        let bad_fmt: EmbeddingsRequest =
            serde_json::from_str(r#"{"input":"hi","encoding_format":"int8"}"#).unwrap();
        assert!(validate_and_normalize_request(bad_fmt).is_err());

        let zero_dim: EmbeddingsRequest =
            serde_json::from_str(r#"{"input":"hi","dimensions":0}"#).unwrap();
        assert!(validate_and_normalize_request(zero_dim).is_err());
    }

    #[tokio::test]
    async fn test_embedding_error_http_status_mapping_501_503_400() {
        assert_eq!(
            classify_embedding_error(
                "embeddings_unsupported: GPU hidden-state pooling not enabled for this model"
            ),
            (StatusCode::NOT_IMPLEMENTED, "not_implemented_error")
        );
        assert_eq!(
            classify_embedding_error("engine is currently sleeping (GPU weights released)"),
            (StatusCode::SERVICE_UNAVAILABLE, "engine_sleeping")
        );
        assert_eq!(
            classify_embedding_error("dimensions must be in 1..=2048 (got 4096)"),
            (StatusCode::BAD_REQUEST, "invalid_request_error")
        );
        assert_eq!(
            classify_embedding_error("unexpected cuda error"),
            (StatusCode::INTERNAL_SERVER_ERROR, "server_error")
        );

        let (status, err_type) =
            classify_embedding_error("embeddings_unsupported: runner does not support embeddings");
        let resp = openai_error(
            status,
            err_type,
            "embeddings_unsupported: runner does not support embeddings",
        );
        assert_eq!(resp.status(), StatusCode::NOT_IMPLEMENTED);
        let body = axum::body::to_bytes(resp.into_body(), 4096).await.unwrap();
        let val: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(val["error"]["code"], 501);
        assert_eq!(val["error"]["type"], "not_implemented_error");
        assert!(
            val["error"]["message"]
                .as_str()
                .unwrap()
                .contains("embeddings_unsupported")
        );
    }

    #[tokio::test]
    async fn test_rsi0032_embeddings_max_context_preflight_single_batch_and_mixed() {
        let word_encode = |text: &str| -> Result<Vec<i32>, String> {
            Ok(text
                .split_whitespace()
                .enumerate()
                .map(|(i, _)| (i % 100) as i32)
                .collect())
        };

        // 1. Exact max_context succeeds (4096 and 8192), while max_context + 1 fails cleanly.
        for limit in [4096usize, 8192usize] {
            let exact_toks = NormalizedEmbeddingInput::TokenSeqs(vec![vec![1; limit]]);
            let ok = prepare_embedding_token_sequences_with(exact_toks, limit, 1000, word_encode)
                .unwrap();
            assert_eq!(ok.len(), 1);
            assert_eq!(ok[0].len(), limit);

            let over_toks = NormalizedEmbeddingInput::TokenSeqs(vec![vec![1; limit + 1]]);
            let err = prepare_embedding_token_sequences_with(over_toks, limit, 1000, word_encode)
                .unwrap_err();
            assert!(err.contains(&(limit + 1).to_string()), "err={err}");
            assert!(err.contains(&limit.to_string()), "err={err}");
        }

        // 2. Mixed token batches with over-limit item at either end fail pre-flight with index/length/limit.
        for (seqs, bad_idx) in [
            ([vec![1; 17], vec![2; 8193]], 1usize),
            ([vec![2; 8193], vec![1; 17]], 0usize),
        ] {
            let err = validate_embedding_token_sequences(&seqs, 8192, 1000).unwrap_err();
            assert!(err.contains(&format!("input[{bad_idx}]")), "err={err}");
            assert!(err.contains("8193"), "err={err}");
            assert!(err.contains("8192"), "err={err}");
        }

        // 3. Single string & mixed string batches validate tokenized length before GPU dispatch.
        let exact_text = ["tok"; 16].join(" ");
        let over_text = ["tok"; 17].join(" ");
        let ok_str = prepare_embedding_token_sequences_with(
            NormalizedEmbeddingInput::Texts(vec![exact_text.clone()]),
            16,
            1000,
            word_encode,
        )
        .unwrap();
        assert_eq!(ok_str[0].len(), 16);

        let err_single = prepare_embedding_token_sequences_with(
            NormalizedEmbeddingInput::Texts(vec![over_text.clone()]),
            16,
            1000,
            word_encode,
        )
        .unwrap_err();
        assert!(err_single.contains("17") && err_single.contains("16"));

        for batch in [
            vec!["short".to_string(), over_text.clone()],
            vec![over_text, "short".to_string()],
        ] {
            let err = prepare_embedding_token_sequences_with(
                NormalizedEmbeddingInput::Texts(batch),
                16,
                1000,
                word_encode,
            )
            .unwrap_err();
            assert!(err.contains("17") && err.contains("16"), "err={err}");
        }

        // 4. Out-of-range token IDs (negative or >= vocab_size) are rejected with 400.
        assert!(validate_embedding_token_sequences(&[vec![0, -1, 5]], 64, 100).is_err());
        assert!(validate_embedding_token_sequences(&[vec![0, 100]], 64, 100).is_err());
        assert!(validate_embedding_token_sequences(&[vec![0, 99]], 64, 100).is_ok());

        // 5. Defense-in-depth error classification maps engine max_context errors to 400,
        //    while preserving genuine internal errors strictly as 500 server_error.
        assert_eq!(
            classify_embedding_error("embedding input length 8193 exceeds max_context 8192"),
            (StatusCode::BAD_REQUEST, "invalid_request_error")
        );
        assert_eq!(
            classify_embedding_error(
                "embedding input[1] length 4097 exceeds maximum context length 4096 tokens"
            ),
            (StatusCode::BAD_REQUEST, "invalid_request_error")
        );
        assert_eq!(
            classify_embedding_error("scheduler coordinator stopped while computing embeddings"),
            (StatusCode::INTERNAL_SERVER_ERROR, "server_error")
        );
        assert_eq!(
            classify_embedding_error("engine is unavailable"),
            (StatusCode::INTERNAL_SERVER_ERROR, "server_error")
        );

        let resp = openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "embedding input[1] length 8193 exceeds maximum context length 8192 tokens",
        );
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let body = axum::body::to_bytes(resp.into_body(), 4096).await.unwrap();
        let val: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(val["error"]["code"], 400);
        assert_eq!(val["error"]["type"], "invalid_request_error");
    }
}
